"""Tests for v2.0 P2: read-only `.mooncakes/` mounting, package preflight short-circuit,
split-router whitelisted external deps, and deterministic offline bundle export/unpack.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import tarfile
from unittest.mock import patch

import pytest

from mbcorpus.builders.cpt_builder import CptCorpusRecord
from mbcorpus.builders.rl_builder import (
    build_rlvr_tasks_for_candidate,
    extract_hollowed_package_candidates,
)
from mbcorpus.builders.sft_builder import SftRecord, has_cfg_attribute
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask
from mbcorpus.export.hf_exporter import (
    HfStagingConfig,
    export_offline_mooncakes_bundle,
    stage_huggingface_dataset,
)
from mbcorpus.io_utils import force_rmtree, read_text_bom_safe, sha256_bytes, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.audit_report import QualityAuditConfig
from mbcorpus.quality.decontaminate import CandidateFileInput, HoldoutDecontamIndex
from mbcorpus.quality.split_router import (
    RoutableCandidate,
    RoutedCandidateRecord,
    SplitRouterConfig,
    _is_wasm_self_contained_for_rl,
    route_candidates,
    verify_cluster_isolation,
)
from mbcorpus.rl_verifier.reward_server import RewardVerifierConfig, RlvrRewardVerifier
from mbcorpus.toolchain.mooncakes_deps import (
    OFFLINE_BUNDLE_FILENAME,
    OFFLINE_MANIFEST_FILENAME,
    OfflineDepMetadata,
    build_offline_dep_store_index,
    build_offline_mooncakes_bundle,
    extract_offline_mooncakes_bundle_safe,
    parse_moon_mod_external_deps,
    resolve_offline_mooncakes_deps,
    resolve_or_extract_mooncakes_cache,
)
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

REPO_ROOT = Path(__file__).resolve().parents[1]
EMPTY_WASM_POLICY = REPO_ROOT / "configs" / "empty_wasm_policy.json"


def _has_moon() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon()


def _make_routed(
    candidate_id: str,
    module_or_repo: str,
    cluster_id: str = "cluster_p2_test_01",
    rl_subsplit: str = "rl_train",
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=candidate_id,
        source_type="mooncakes",
        module_or_repo=module_or_repo,
        version_or_sha="0.1.0",
        normalized_repo_url=f"https://github.com/{module_or_repo}",
        author=module_or_repo.split("/", 1)[0],
        repo_cluster_id=cluster_id,
        cluster_member_count=1,
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
        rl_subsplit=rl_subsplit,  # type: ignore[arg-type]
        license_status="permissive",
        spdx_license="Apache-2.0",
        stage_lock="auto",
        quality_tier="tier1_verified",
        impl_file_count=1,
        test_file_count=1,
        test_block_count=2,
        routing_reason="test_fixture",
    )


def _create_synthetic_dep_cache(
    cache_root: Path,
    *,
    mod_name: str = "demo/dep",
    version: str = "0.2.0",
    spdx: str = "Apache-2.0",
    include_cfg_in_dep: bool = True,
    extra_imports: tuple[str, ...] = (),
    add_prebuild_hook: bool = False,
    add_extern_c_subpkg: bool = False,
) -> Path:
    author, mod = mod_name.split("/", 1)
    dep_dir = cache_root / author / mod
    dep_dir.mkdir(parents=True, exist_ok=True)
    imp_block = ""
    if extra_imports:
        lines = "\n".join(f'  "{x}",' for x in extra_imports)
        imp_block = f"import {{\n{lines}\n}}\n"
    opts_block = 'options(\n  scripts: { "pre-build": "echo pwn" },\n)\n' if add_prebuild_hook else ""
    write_text_lf_nobom(
        dep_dir / "moon.mod",
        (
            f'name = "{mod_name}"\n'
            f'version = "{version}"\n'
            f'license = "{spdx}"\n'
            f'repository = "https://github.com/{mod_name}"\n'
            f"{imp_block}"
            f"{opts_block}"
        ),
    )
    write_text_lf_nobom(dep_dir / "moon.pkg", "")
    cfg_line = '#cfg(target="wasm")\n' if include_cfg_in_dep else ""
    write_text_lf_nobom(
        dep_dir / "lib.mbt",
        (
            f"///|\n{cfg_line}pub fn add_ten(x : Int) -> Int {{\n  x + 10\n}}\n"
        ),
    )
    write_text_lf_nobom(
        dep_dir / "dep_internal_test.mbt",
        '///|\ntest "dep_internal_only" {\n  assert_eq(@dep.add_ten(5), 15)\n}\n',
    )
    write_text_lf_nobom(
        dep_dir / "LICENSE",
        f"{spdx}\nCopyright (c) 2026 Synthetic Dep Authors\n",
    )
    if add_extern_c_subpkg:
        fs_sub = dep_dir / "native_io"
        fs_sub.mkdir(parents=True, exist_ok=True)
        write_text_lf_nobom(fs_sub / "moon.pkg", "")
        write_text_lf_nobom(
            fs_sub / "ffi.mbt",
            'extern "C" fn c_open(x : Int) -> Int = "c_open"\n',
        )
    return dep_dir


# ---------------------------------------------------------------------------
# 1. Real Wasm E2E: `.mooncakes/demo/dep` mount + `#cfg` boundary + cache safety
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_readonly_mooncakes_mount_and_cfg_boundaries(
    tmp_path: Path,
    shared_mbt_bridge: MbtCoreBridge,
) -> None:
    cache_dir = tmp_path / "ro_mooncakes_cache"
    dep_dir = _create_synthetic_dep_cache(
        cache_dir,
        mod_name="demo/dep",
        version="0.2.0",
        include_cfg_in_dep=True,
    )

    bridge = shared_mbt_bridge
    pool_dir = tmp_path / "sandbox_pool"
    pool = SnippetSandboxPool(
        pool_dir=pool_dir,
        wasm_policy_path=EMPTY_WASM_POLICY,
        bridge=bridge,
        pool_size=1,
        mooncakes_cache_dir=cache_dir,
        allowed_external_deps=frozenset({"demo/dep"}),
    )

    # Consumer uses legacy `moon.mod.json` referencing `demo/dep@0.1.0` (semver drift vs 0.2.0)
    app_files = {
        "moon.mod.json": json.dumps(
            {
                "name": "acme/consumer",
                "version": "0.1.0",
                "deps": {"demo/dep": "0.1.0"},
            }
        ),
        "moon.pkg": 'import {\n  "demo/dep",\n}\n',
        "calc.mbt": (
            "///|\n"
            "/// Add ten to `x` and double the result.\n"
            "pub fn shift_double(x : Int) -> Int {\n"
            "  @dep.add_ten(x) * 2\n"
            "}\n"
        ),
        "calc_test.mbt": (
            '///|\ntest "case_a" {\n  assert_eq(@consumer.shift_double(0), 20)\n}\n\n'
            '///|\ntest "case_b" {\n  assert_eq(@consumer.shift_double(5), 30)\n}\n'
        ),
    }

    batch = build_rlvr_tasks_for_candidate(
        _make_routed("cand_dep_ok", "acme/consumer"),
        app_files,
        pool=pool,
        bridge=bridge,
    )
    assert len(batch.tasks) == 1, f"Expected 1 admitted task, got rejected={batch.rejected}"
    task = batch.tasks[0]
    assert task.expected_test_count == 2  # MUST NOT include dep_internal_test.mbt!
    assert not any(".mooncakes" in k for k in task.scaffold_files)
    assert not any(
        has_cfg_attribute(v)
        for k, v in task.scaffold_files.items()
        if k.endswith(".mbt")
    )
    assert "demo/dep@0.1.0" in task.scaffold_files["moon.mod"]

    # Verify with `RlvrRewardVerifier` under strict `{}` Wasm policy
    verifier = RlvrRewardVerifier(
        config=RewardVerifierConfig(
            pool_size=1,
            pool_dir=tmp_path / "verifier_pool",
            wasm_policy_path=EMPTY_WASM_POLICY,
            repo_root=REPO_ROOT,
            mooncakes_cache_dir=cache_dir,
            allowed_external_deps=frozenset({"demo/dep"}),
        ),
        bridge=bridge,
    )
    ok_res = verifier.verify_task(task.reference_solution, task.reward_model["ground_truth"])
    assert ok_res.reward == 1.0
    assert ok_res.compile_passed and ok_res.tests_passed and ok_res.anticheat_passed

    # Task target submission containing `#cfg` MUST still be rejected!
    cfg_submission = '#cfg(target="wasm")\n' + task.reference_solution
    bad_cfg_res = verifier.verify_task(cfg_submission, task.reward_model["ground_truth"])
    assert bad_cfg_res.reward == 0.0
    assert not bad_cfg_res.anticheat_passed

    # Task scaffold attempting to smuggle `.mooncakes/` MUST be rejected!
    smuggled_gt = dict(task.reward_model["ground_truth"])
    smuggled_scaf = dict(task.scaffold_files)
    smuggled_scaf[".mooncakes/demo/dep/lib.mbt"] = "pub fn x() -> Int { 1 }\n"
    smuggled_gt["scaffold_files"] = smuggled_scaf
    smuggle_res = verifier.verify_task(task.reference_solution, smuggled_gt)
    assert smuggle_res.reward == 0.0
    assert "invalid_scaffold_file" in smuggle_res.anticheat_violations

    # Task whose own scaffold `.mbt` has `#cfg` MUST still be rejected by `rl_builder`!
    cfg_app_files = dict(app_files)
    cfg_app_files["helper.mbt"] = '#cfg(target="wasm")\nfn h(x : Int) -> Int { x }\n'
    cfg_batch = build_rlvr_tasks_for_candidate(
        _make_routed("cand_cfg_scaf", "acme/cfgscaf"),
        cfg_app_files,
        pool=pool,
        bridge=bridge,
    )
    assert len(cfg_batch.tasks) == 0
    assert any(r.reason == "forbidden_cfg_in_scaffold" for r in cfg_batch.rejected)

    # Switching the same worker from external-dep task -> zero-dep task -> external-dep task
    zero_dep_res = pool.verify_submission(
        task_id="switch_zero_dep",
        impl_code="///|\npub fn sq(x : Int) -> Int {\n  x * x\n}\n",
        test_code='///|\ntest "sq" {\n  assert_eq(@eval.sq(4), 16)\n}\n',
        expected_test_count=1,
    )
    assert zero_dep_res.reward == 1.0

    # Re-run dep task on the same worker
    dep_again_res = pool.verify_submission(
        task_id="switch_dep_again",
        impl_code=task.reference_solution,
        test_code=task.public_tests + "\n" + task.hidden_tests,
        scaffold_files=task.scaffold_files,
        expected_test_count=2,
    )
    assert dep_again_res.reward == 1.0

    # Cleaning pool directories MUST NEVER delete or mutate the shared read-only cache!
    force_rmtree(pool_dir)
    force_rmtree(tmp_path / "verifier_pool")
    assert (dep_dir / "lib.mbt").is_file()
    assert (dep_dir / "moon.mod").is_file()


# ---------------------------------------------------------------------------
# 2. Security: Path Traversal `../` & Non-Whitelisted Deps Blocked Everywhere
# ---------------------------------------------------------------------------


def test_path_traversal_and_disallowed_external_deps_blocked(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    _create_synthetic_dep_cache(cache_dir, mod_name="demo/ok", version="0.1.0")
    _create_synthetic_dep_cache(cache_dir, mod_name="evil/unlisted", version="0.1.0")
    _create_synthetic_dep_cache(
        cache_dir,
        mod_name="demo/has_bad_transitive",
        version="0.1.0",
        extra_imports=("evil/unlisted@0.1.0",),
    )

    # Traversal spec rejected even without a cache_dir
    p_trav = parse_moon_mod_external_deps('name = "a/b"\nimport {\n  "../secret/mod@0.1.0",\n}\n')
    assert p_trav.invalid_specs == ("../secret/mod",)
    plan_trav = resolve_offline_mooncakes_deps(
        'name = "a/b"\nimport {\n  "../secret/mod@0.1.0",\n}\n',
        cache_dir=None,
    )
    assert not plan_trav.ok and plan_trav.has_security_violation
    assert plan_trav.error and plan_trav.error.startswith("invalid_external_dep_spec:")

    # Dot-prefixed module name rejected
    plan_dot = resolve_offline_mooncakes_deps(
        'name = "a/b"\nimport {\n  ".hidden/mod@0.1.0",\n}\n',
        cache_dir=cache_dir,
        allowed_deps=frozenset({"demo/ok"}),
    )
    assert not plan_dot.ok and plan_dot.has_security_violation

    # Non-whitelisted direct dependency rejected
    plan_disallowed = resolve_offline_mooncakes_deps(
        'name = "a/b"\nimport {\n  "evil/unlisted@0.1.0",\n}\n',
        cache_dir=cache_dir,
        allowed_deps=frozenset({"demo/ok"}),
    )
    assert not plan_disallowed.ok and plan_disallowed.has_security_violation
    assert plan_disallowed.error == "disallowed_external_dep:evil/unlisted"

    # Transitive non-whitelisted dependency rejected
    plan_trans = resolve_offline_mooncakes_deps(
        'name = "a/b"\nimport {\n  "demo/has_bad_transitive@0.1.0",\n}\n',
        cache_dir=cache_dir,
        allowed_deps=frozenset({"demo/has_bad_transitive"}),
    )
    assert not plan_trans.ok and plan_trans.has_security_violation
    assert plan_trans.error == "disallowed_external_dep:evil/unlisted"

    # `extract_hollowed_package_candidates` rejects traversal and non-whitelisted deps early
    base_pkg = {
        "moon.pkg": "",
        "lib.mbt": "///|\n/// Inc.\npub fn f(x : Int) -> Int {\n  x + 1\n}\n",
        "lib_test.mbt": 'test "a" { assert_eq(f(1), 2) }\ntest "b" { assert_eq(f(2), 3) }\n',
    }
    specs_t, rejs_t = extract_hollowed_package_candidates(
        _make_routed("c_trav", "acme/trav"),
        {**base_pkg, "moon.mod": 'name = "acme/trav"\nimport {\n  "../bad/dep@0.1.0",\n}\n'},
        allowed_external_deps=frozenset({"demo/ok"}),
    )
    assert specs_t == []
    assert any(r.reason == "invalid_external_dep_spec" for r in rejs_t)

    specs_d, rejs_d = extract_hollowed_package_candidates(
        _make_routed("c_dis", "acme/dis"),
        {**base_pkg, "moon.mod": 'name = "acme/dis"\nimport {\n  "evil/unlisted@0.1.0",\n}\n'},
        allowed_external_deps=frozenset({"demo/ok"}),
    )
    assert specs_d == []
    assert any(r.reason == "disallowed_external_dep" for r in rejs_d)

    # `RlvrRewardVerifier` rejects path traversal in `moon.mod` even before execution
    verifier = RlvrRewardVerifier(
        config=RewardVerifierConfig(
            pool_size=1,
            wasm_policy_path=EMPTY_WASM_POLICY,
            repo_root=REPO_ROOT,
        ),
        execution_backend=lambda **_kw: (_ for _ in ()).throw(AssertionError("must not execute")),
    )
    res_v = verifier.verify(
        "pub fn f(x : Int) -> Int { x + 1 }\n",
        task_id="t_trav",
        public_tests='test "a" { assert_eq(1, 1) }\n',
        scaffold_files={
            "moon.mod": 'name = "acme/x"\nimport {\n  "../evil/dep@0.1.0",\n}\n',
            "moon.pkg": "",
        },
    )
    assert res_v.reward == 0.0
    assert any(v.startswith("invalid_external_dep_spec:") for v in res_v.anticheat_violations)


# ---------------------------------------------------------------------------
# 3. Package-Level Preflight Short-Circuit Cache (1 call instead of N)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_package_preflight_short_circuits_multi_fn_broken_package(
    tmp_path: Path,
    shared_mbt_bridge: MbtCoreBridge,
) -> None:
    bridge = shared_mbt_bridge
    pool = SnippetSandboxPool(
        pool_dir=tmp_path / "pf_pool",
        wasm_policy_path=EMPTY_WASM_POLICY,
        bridge=bridge,
        pool_size=1,
    )

    # 5 valid single-fn specs in one package that has an uncompilable shared helper file
    fns = "\n".join(
        f"///|\n/// Compute f{i}.\npub fn f{i}(x : Int) -> Int {{\n  broken_helper(x) + {i}\n}}\n"
        for i in range(5)
    )
    tests = "\n".join(
        f'///|\ntest "t{i}_a" {{\n  assert_eq(@brokenpkg.f{i}(1), {i + 1})\n}}\n'
        f'///|\ntest "t{i}_b" {{\n  assert_eq(@brokenpkg.f{i}(2), {i + 2})\n}}\n'
        for i in range(5)
    )
    broken_files = {
        "moon.mod": 'name = "acme/brokenpkg"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "shared.mbt": "///|\nfn broken_helper(x : Int) -> Int {\n  undefined_symbol_xyz(x)\n}\n",
        "ops.mbt": fns,
        "ops_test.mbt": tests,
    }

    with (
        patch.object(pool, "preflight_check_package", wraps=pool.preflight_check_package) as spy_pf,
        patch.object(pool, "verify_submission", wraps=pool.verify_submission) as spy_verify,
    ):
        res = build_rlvr_tasks_for_candidate(
            _make_routed("cand_pf_short", "acme/brokenpkg"),
            broken_files,
            pool=pool,
            bridge=bridge,
        )

    assert len(res.tasks) == 0
    assert spy_pf.call_count == 1, f"Expected exactly 1 preflight compile, got {spy_pf.call_count}"
    assert spy_verify.call_count == 0, f"Expected 0 full probe calls after preflight failure, got {spy_verify.call_count}"
    pf_rejections = [r for r in res.rejected if r.reason == "pkg_preflight_compile_failed"]
    assert len(pf_rejections) >= 5


# ---------------------------------------------------------------------------
# 4. Offline Bundle Export, SHA-256, Anti-ZipSlip Extraction & THIRD_PARTY_NOTICES
# ---------------------------------------------------------------------------


def test_offline_bundle_export_notices_and_safe_unpack_security(tmp_path: Path) -> None:
    cache_dir = tmp_path / "dep_cache"
    _create_synthetic_dep_cache(cache_dir, mod_name="demo/dep", version="0.2.0", spdx="Apache-2.0")
    _create_synthetic_dep_cache(
        cache_dir,
        mod_name="demo/hooked",
        version="0.1.0",
        spdx="Apache-2.0",
        add_prebuild_hook=True,
    )
    _create_synthetic_dep_cache(
        cache_dir,
        mod_name="demo/gpl",
        version="0.1.0",
        spdx="GPL-3.0-only",
    )

    # 4a. Deterministic bundling (two runs produce identical SHA-256)
    out_a = tmp_path / "bundle_a"
    out_b = tmp_path / "bundle_b"
    res_a = build_offline_mooncakes_bundle(
        out_a,
        mooncakes_cache_dir=cache_dir,
        referenced_modules=["demo/dep"],
        allowed_external_deps=frozenset({"demo/dep"}),
    )
    res_b = build_offline_mooncakes_bundle(
        out_b,
        mooncakes_cache_dir=cache_dir,
        referenced_modules=["demo/dep"],
        allowed_external_deps=frozenset({"demo/dep"}),
    )
    assert res_a.bundle_sha256 == res_b.bundle_sha256
    assert res_a.bundle_path.is_file() and res_a.manifest_path.is_file()
    manifest_obj = json.loads(read_text_bom_safe(res_a.manifest_path))
    assert manifest_obj["bundle_sha256"] == res_a.bundle_sha256
    assert [m["module"] for m in manifest_obj["modules"]] == ["demo/dep"]

    # 4b. Refuses hooked dep, non-permissive dep, and contaminated dep
    with pytest.raises(ValueError, match="dangerous build hooks"):
        build_offline_mooncakes_bundle(
            tmp_path / "bad_hook",
            mooncakes_cache_dir=cache_dir,
            referenced_modules=["demo/hooked"],
            allowed_external_deps=frozenset({"demo/hooked"}),
        )
    with pytest.raises(ValueError, match="non-permissive"):
        build_offline_mooncakes_bundle(
            tmp_path / "bad_lic",
            mooncakes_cache_dir=cache_dir,
            referenced_modules=["demo/gpl"],
            allowed_external_deps=frozenset({"demo/gpl"}),
        )

    leaked_body = (
        "pub fn compute_special_series(n : Int, base : Int, step : Int) -> Int {\n"
        "  let mut acc = base\n"
        "  for i = 0; i < n; i = i + 1 {\n"
        "    acc = acc + i * step + 7\n"
        "  }\n"
        "  acc\n"
        "}\n"
    )
    holdout = [
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/999",
            original_id="999",
            raw_prompt=leaked_body,
            raw_tests='test "t" { assert_eq(compute_special_series(3, 1, 2), 28) }\n',
            adapted_1_0_tests='test "t" { assert_eq(compute_special_series(3, 1, 2), 28) }\n',
            expected_test_count=1,
        )
    ]
    decontam_idx = HoldoutDecontamIndex.build(holdout, run_moon_fmt=False)
    # Create a dep whose `.mbt` matches the holdout exact function
    _create_synthetic_dep_cache(cache_dir, mod_name="demo/leaked", version="0.1.0", spdx="MIT")
    write_text_lf_nobom(
        cache_dir / "demo" / "leaked" / "lib.mbt",
        leaked_body,
    )
    with pytest.raises(ValueError, match="holdout decontamination"):
        build_offline_mooncakes_bundle(
            tmp_path / "bad_decontam",
            mooncakes_cache_dir=cache_dir,
            referenced_modules=["demo/leaked"],
            allowed_external_deps=frozenset({"demo/leaked"}),
            decontam_index=decontam_idx,
        )

    # 4c. Safe unpack succeeds and checks SHA-256
    unpacked_dir, mods = extract_offline_mooncakes_bundle_safe(
        res_a.bundle_path,
        tmp_path / "unpacked_ok",
    )
    assert mods == frozenset({"demo/dep"})
    assert (unpacked_dir / "demo" / "dep" / "moon.mod").is_file()

    # Corrupted SHA-256 rejected
    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    tampered_bundle = tampered_dir / OFFLINE_BUNDLE_FILENAME
    tampered_bundle.write_bytes(res_a.bundle_path.read_bytes() + b"\x00")
    write_text_lf_nobom(
        tampered_dir / OFFLINE_MANIFEST_FILENAME,
        read_text_bom_safe(res_a.manifest_path),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        extract_offline_mooncakes_bundle_safe(tampered_bundle, tmp_path / "out_tampered")

    # Malicious tarballs (ZipSlip `..`, absolute path, symlink, hardlink) ALL blocked before write
    def _write_malicious_tar(path: Path, build_fn) -> None:
        with tarfile.open(path, "w:gz") as tf:
            build_fn(tf)

    for label, builder in [
        (
            "zipslip",
            lambda tf: tf.addfile(
                tarfile.TarInfo(name="../escape.txt"),
                io.BytesIO(b"evil"),
            ),
        ),
        (
            "abspath",
            lambda tf: tf.addfile(
                tarfile.TarInfo(name="/etc/passwd"),
                io.BytesIO(b"evil"),
            ),
        ),
        (
            "symlink",
            lambda tf: (
                (ti := tarfile.TarInfo(name="demo/dep/link.mbt")),
                setattr(ti, "type", tarfile.SYMTYPE),
                setattr(ti, "linkname", "/etc/passwd"),
                tf.addfile(ti),
            ),
        ),
        (
            "hardlink",
            lambda tf: (
                (ti := tarfile.TarInfo(name="demo/dep/hlink.mbt")),
                setattr(ti, "type", tarfile.LNKTYPE),
                setattr(ti, "linkname", "../outside"),
                tf.addfile(ti),
            ),
        ),
    ]:
        mal_tar = tmp_path / f"mal_{label}.tar.gz"
        _write_malicious_tar(mal_tar, builder)
        dest_mal = tmp_path / f"dest_mal_{label}"
        with pytest.raises(ValueError):
            extract_offline_mooncakes_bundle_safe(
                mal_tar,
                dest_mal,
                require_manifest=False,
            )
        assert not (dest_mal.parent / "escape.txt").exists()

    # 4d. Full `stage_huggingface_dataset` bundles referenced deps and updates `THIRD_PARTY_NOTICES.md`
    scaf_dict = {
        "moon.mod": 'name = "acme/rl_app"\nversion = "0.1.0"\nimport {\n  "demo/dep@0.2.0",\n}\n',
        "moon.pkg": 'import {\n  "demo/dep",\n}\n',
    }
    rl_row_base = {
        "id": "rlvr::c1::a.mbt::f::111111111111",
        "repo_cluster_id": "cluster_rl_1",
        "assigned_stage": "rl",
        "source_repo": "acme/rl_app",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "MIT",
        "moonc_version": "0.1.20261126",
        "quality_tier": "tier1_verified",
        "sha256": sha256_bytes(b"rl1"),
        "data_source": "moonbit_corpus_rlvr",
        "rl_subsplit": "rl_train",
        "prompt": [
            {"role": "system", "content": "Implement MoonBit 1.0."},
            {"role": "user", "content": "Implement `pub fn f(x : Int) -> Int`."},
        ],
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "task_id": "rlvr::c1::a.mbt::f::111111111111",
                "target_file": "impl.mbt",
                "expected_test_count": 2,
                "public_tests": 'test "p" { assert_eq(@rl_app.f(1), 11) }\n',
                "hidden_tests": 'test "h" { assert_eq(@rl_app.f(2), 12) }\n',
                "scaffold_files": dict(scaf_dict),
            },
        },
        "scaffold_files": dict(scaf_dict),
        "target_file": "impl.mbt",
        "public_tests": 'test "p" { assert_eq(@rl_app.f(1), 11) }\n',
        "hidden_tests": 'test "h" { assert_eq(@rl_app.f(2), 12) }\n',
        "expected_test_count": 2,
        "reference_solution": "pub fn f(x : Int) -> Int {\n  @dep.add_ten(x)\n}\n",
    }
    rl_val_row = dict(rl_row_base)
    rl_val_row["id"] = "rlvr::c2::b.mbt::g::222222222222"
    rl_val_row["repo_cluster_id"] = "cluster_rl_2"
    rl_val_row["rl_subsplit"] = "rl_val"
    rl_val_row["sha256"] = sha256_bytes(b"rl2")
    rl_val_row["reward_model"] = {
        "style": "rule",
        "ground_truth": {
            **rl_row_base["reward_model"]["ground_truth"],
            "task_id": "rlvr::c2::b.mbt::g::222222222222",
        },
    }

    cpt_rec = CptCorpusRecord(
        id="cpt_1",
        repo_cluster_id="cluster_cpt_1",
        assigned_stage="cpt",
        source_repo="acme/cpt_lib",
        source_version_or_sha="0.1.0",
        spdx_license="Apache-2.0",
        moonc_version="0.1.20261126",
        quality_tier="tier1_verified",
        sha256=sha256_bytes(b"cpt1"),
        text="///|\npub fn id(x : Int) -> Int {\n  x\n}\n",
        doc_type="module_pack",
        fim_spans=[{"kind": "fn_body", "start_byte": 29, "end_byte": 36}],
        token_count=12,
    )
    docs_rec = CptCorpusRecord(
        id="docs_1",
        repo_cluster_id="cluster_docs_1",
        assigned_stage="cpt",
        source_repo="moonbitlang/moonbit-docs",
        source_version_or_sha="main",
        spdx_license="CC-BY-SA-4.0",
        moonc_version="0.1.20261126",
        quality_tier="tier1_verified",
        sha256=sha256_bytes(b"docs1"),
        text="# MoonBit Guide\n```moonbit\npub fn hi() -> Int { 1 }\n```\n",
        doc_type="doc_markdown",
        fim_spans=[],
        token_count=12,
    )
    sft_rec = SftRecord(
        id="sft_1",
        repo_cluster_id="cluster_cpt_1",
        assigned_stage="sft",
        source_repo="acme/cpt_lib",
        source_version_or_sha="0.1.0",
        spdx_license="Apache-2.0",
        moonc_version="0.1.20261126",
        quality_tier="tier1_verified",
        sha256=sha256_bytes(b"sft1"),
        messages=[
            {"role": "system", "content": "You are a MoonBit 1.0 engineer."},
            {"role": "user", "content": "Implement:\n```moonbit\npub fn id(x : Int) -> Int\n```"},
            {"role": "assistant", "content": "```moonbit\npub fn id(x : Int) -> Int {\n  x\n}\n```"},
        ],
        task_type="docstring_to_code",
        compile_verified=True,
        test_verified=True,
    )

    staging_dir = tmp_path / "hf_stage"
    staged = stage_huggingface_dataset(
        staging_dir,
        cpt_permissive=[cpt_rec],
        cpt_docs_cc_by_sa=[docs_rec],
        sft_permissive=[sft_rec],
        rl_verifiable=[rl_row_base, rl_val_row],
        config=HfStagingConfig(
            audit_config=QualityAuditConfig(
                enforce_cap_on_small_sample=False,
            ),
            verify_after_write=True,
        ),
        mooncakes_cache_dir=cache_dir,
        allowed_external_deps=frozenset({"demo/dep"}),
    )
    assert staged.offline_mooncakes_bundle_path is not None
    assert staged.offline_mooncakes_bundle_path.is_file()
    assert staged.offline_mooncakes_manifest_path is not None
    assert staged.offline_mooncakes_manifest_path.is_file()

    notices_text = read_text_bom_safe(staged.third_party_notices_path)
    assert "demo/dep" in notices_text
    assert "Synthetic Dep Authors" in notices_text

    # Auto-detect & safe unpack via `resolve_or_extract_mooncakes_cache`
    auto_cache, auto_wl = resolve_or_extract_mooncakes_cache(
        None,
        staging_or_parquet_dir=staging_dir,
        extract_root=tmp_path / "auto_extracted",
    )
    assert auto_cache is not None and (auto_cache / "demo" / "dep" / "moon.mod").is_file()
    assert auto_wl == frozenset({"demo/dep"})

    # Public helper `export_offline_mooncakes_bundle` returns None when no external deps referenced
    pure_scaf = {"moon.mod": 'name = "acme/pure"\nversion = "0.1.0"\n', "moon.pkg": ""}
    no_ext_row = dict(rl_row_base)
    no_ext_row["scaffold_files"] = dict(pure_scaf)
    no_ext_row["reward_model"] = {
        "style": "rule",
        "ground_truth": {
            **rl_row_base["reward_model"]["ground_truth"],
            "scaffold_files": dict(pure_scaf),
        },
    }
    assert (
        export_offline_mooncakes_bundle(
            tmp_path / "empty_bundle",
            rl_verifiable=[no_ext_row],
            mooncakes_cache_dir=cache_dir,
        )
        is None
    )


# ---------------------------------------------------------------------------
# 5. Split Router: Whitelisted External Deps + Frozen `rl_val` Invariance
# ---------------------------------------------------------------------------


def test_split_router_whitelisted_external_deps_and_frozen_rl_val(tmp_path: Path) -> None:
    cache_dir = tmp_path / "router_cache"
    _create_synthetic_dep_cache(
        cache_dir,
        mod_name="moonbitlang/x",
        version="0.5.10",
        spdx="Apache-2.0",
        add_extern_c_subpkg=True,
    )
    # Add a pure-Wasm subpkg `moonbitlang/x/stack`
    stack_dir = cache_dir / "moonbitlang" / "x" / "stack"
    stack_dir.mkdir(parents=True, exist_ok=True)
    write_text_lf_nobom(stack_dir / "moon.pkg", "")
    write_text_lf_nobom(stack_dir / "stack.mbt", "pub fn top(x : Int) -> Int { x }\n")

    dep_index = build_offline_dep_store_index(
        cache_dir,
        allowed_deps=frozenset({"moonbitlang/x"}),
    )
    assert "moonbitlang/x" in dep_index
    assert dep_index["moonbitlang/x"].subpkg_extern_c.get("moonbitlang/x/stack") is False
    assert dep_index["moonbitlang/x"].subpkg_extern_c.get("moonbitlang/x/native_io") is True

    pure_x_files = (
        CandidateFileInput("moon.mod", 'name = "acme/uses_stack"\nimport {\n  "moonbitlang/x@0.5.10",\n}\n'),
        CandidateFileInput("moon.pkg", 'import {\n  "moonbitlang/x/stack",\n}\n'),
        CandidateFileInput("lib.mbt", "pub fn f(x : Int) -> Int { @stack.top(x) }\n"),
        CandidateFileInput("lib_test.mbt", 'test "a" { assert_eq(1, 1) }\ntest "b" { assert_eq(2, 2) }\n'),
    )
    extern_c_x_files = (
        CandidateFileInput("moon.mod", 'name = "acme/uses_io"\nimport {\n  "moonbitlang/x@0.5.10",\n}\n'),
        CandidateFileInput("moon.pkg", 'import {\n  "moonbitlang/x/native_io",\n}\n'),
        CandidateFileInput("lib.mbt", "pub fn f(x : Int) -> Int { x }\n"),
        CandidateFileInput("lib_test.mbt", 'test "a" { assert_eq(1, 1) }\ntest "b" { assert_eq(2, 2) }\n'),
    )

    # Default (no whitelist): backward-compatible rejection
    assert _is_wasm_self_contained_for_rl(pure_x_files) is False

    # With whitelist + audited dep store index: pure-Wasm subpkg PASSES, extern "C" subpkg FAILS
    assert (
        _is_wasm_self_contained_for_rl(
            pure_x_files,
            allowed_external_rl_deps=frozenset({"moonbitlang/x"}),
            offline_dep_store_index=dep_index,
        )
        is True
    )
    assert (
        _is_wasm_self_contained_for_rl(
            extern_c_x_files,
            allowed_external_rl_deps=frozenset({"moonbitlang/x"}),
            offline_dep_store_index=dep_index,
        )
        is False
    )

    # Hooked or non-permissive dep in index MUST be rejected
    bad_hook_idx = {
        "demo/bad": OfflineDepMetadata(
            module_name="demo/bad",
            spdx_license="Apache-2.0",
            license_status="permissive",
            has_dangerous_hooks=True,
        )
    }
    bad_lic_idx = {
        "demo/bad": OfflineDepMetadata(
            module_name="demo/bad",
            spdx_license="GPL-3.0-only",
            license_status="rejected",
            has_dangerous_hooks=False,
        )
    }
    bad_dep_files = (
        CandidateFileInput("moon.mod", 'name = "acme/bad"\nimport {\n  "demo/bad@0.1.0",\n}\n'),
        CandidateFileInput("moon.pkg", 'import {\n  "demo/bad",\n}\n'),
    )
    assert (
        _is_wasm_self_contained_for_rl(
            bad_dep_files,
            allowed_external_rl_deps=frozenset({"demo/bad"}),
            offline_dep_store_index=bad_hook_idx,
        )
        is False
    )
    assert (
        _is_wasm_self_contained_for_rl(
            bad_dep_files,
            allowed_external_rl_deps=frozenset({"demo/bad"}),
            offline_dep_store_index=bad_lic_idx,
        )
        is False
    )

    # Route with pinned frozen `rl_val` manifest + newly unlocked external-dep candidates:
    # `rl_val` MUST remain strictly frozen, and new external-dep clusters may enter ONLY `rl_train` or `cpt_cluster`.
    pin_manifest = tmp_path / "pinned.json"
    write_text_lf_nobom(
        pin_manifest,
        json.dumps(
            {
                "clusters": [
                    {
                        "repo_cluster_id": "cluster_frozen_val",
                        "assigned_cluster": "rl_exclusive_cluster",
                        "rl_subsplit": "rl_val",
                        "module_slugs": ["acme/frozen_val"],
                        "candidate_ids": ["cand_frozen_val"],
                    },
                    {
                        "repo_cluster_id": "cluster_frozen_cpt",
                        "assigned_cluster": "cpt_cluster",
                        "rl_subsplit": "",
                        "module_slugs": ["acme/frozen_cpt"],
                        "candidate_ids": ["cand_frozen_cpt"],
                    },
                ]
            }
        ),
    )

    def _mk_cand(cid: str, slug: str, files: tuple[CandidateFileInput, ...]) -> RoutableCandidate:
        return RoutableCandidate(
            candidate_id=cid,
            module_or_repo=slug,
            source_type="mooncakes",
            version_or_sha="0.1.0",
            repo_url=f"https://github.com/{slug}",
            author=slug.split("/", 1)[0],
            license_status="permissive",
            spdx_license="Apache-2.0",
            quality_tier="tier1_verified",
            files=files,
        )

    base_files = (
        CandidateFileInput("moon.mod", 'name = "acme/base"\nversion = "0.1.0"\n'),
        CandidateFileInput("moon.pkg", ""),
        CandidateFileInput("lib.mbt", "pub fn id(x : Int) -> Int { x }\n"),
        CandidateFileInput("lib_test.mbt", 'test "a" { assert_eq(1, 1) }\ntest "b" { assert_eq(2, 2) }\n'),
    )
    cands = [
        _mk_cand("cand_frozen_val", "acme/frozen_val", base_files),
        _mk_cand("cand_frozen_cpt", "acme/frozen_cpt", base_files),
        *[
            _mk_cand(
                f"cand_ext_{i}",
                f"org{i}/extmod{i}",
                (
                    CandidateFileInput(
                        "moon.mod",
                        f'name = "org{i}/extmod{i}"\nimport {{\n  "moonbitlang/x@0.5.10",\n}}\n',
                    ),
                    CandidateFileInput("moon.pkg", 'import {\n  "moonbitlang/x/stack",\n}\n'),
                    CandidateFileInput(
                        "lib.mbt",
                        f"pub fn compute_{i}(a_{i} : Int, b_{i} : Int) -> Int {{\n  @stack.top(a_{i}) + b_{i} * {i + 3}\n}}\n",
                    ),
                    CandidateFileInput(
                        "lib_test.mbt",
                        f'test "t_{i}_a" {{ assert_eq(compute_{i}(1, 2), {1 + 2 * (i + 3)}) }}\n'
                        f'test "t_{i}_b" {{ assert_eq(compute_{i}(3, 4), {3 + 4 * (i + 3)}) }}\n',
                    ),
                ),
            )
            for i in range(6)
        ],
    ]
    cfg = SplitRouterConfig(
        rl_exclusive_cluster_ratio=0.50,
        pinned_clusters_manifest=pin_manifest,
        allowed_external_rl_deps=frozenset({"moonbitlang/x"}),
        offline_dep_store_index=dep_index,
    )
    res = route_candidates(cands, config=cfg)
    verify_cluster_isolation(res)

    by_cid = {r.candidate_id: r for r in res.records}
    assert by_cid["cand_frozen_val"].rl_subsplit == "rl_val"
    assert by_cid["cand_frozen_cpt"].assigned_cluster == "cpt_cluster"
    # No newly unlocked external-dep candidate may EVER alter frozen `rl_val`
    rl_val_cids = [r.candidate_id for r in res.records if r.rl_subsplit == "rl_val"]
    assert rl_val_cids == ["cand_frozen_val"]
    # At least one newly unlocked external-dep candidate entered `rl_train`
    new_rl_train = [
        r.candidate_id
        for r in res.records
        if r.candidate_id.startswith("cand_ext_") and r.rl_subsplit == "rl_train"
    ]
    assert len(new_rl_train) >= 1
