"""Stage 5A verification tests for `rl_builder` (RLVR exclusive task builder & two-sided oracle gates)."""

from __future__ import annotations

from pathlib import Path
import polars as pl
import pyarrow.parquet as pq
import pytest

from mbcorpus.builders.rl_builder import (
    DEFAULT_TARGET_FILE,
    RLVR_DATA_SOURCE,
    RLVR_TASK_ARROW_SCHEMA,
    RlvrTaskRecord,
    build_rlvr_dataset,
    build_rlvr_prompt_messages,
    build_rlvr_tasks_for_candidate,
    default_constant_expr_for_type,
    extract_hollowed_package_candidates,
    qualify_blackbox_test_calls,
    run_two_sided_oracle_probes,
    split_public_and_hidden_tests,
    synthesize_abort_stub,
    synthesize_constant_stub,
    synthesize_hollowed_stub,
    validate_rl_exclusive_routing,
    write_rlvr_parquet,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon_toolchain()


def _make_routed_record(
    *,
    candidate_id: str = "cand_rl_01",
    module_or_repo: str = "acme/interval-math",
    version_or_sha: str = "0.2.0",
    repo_cluster_id: str = "cluster_a1b2c3d4e5f6",
    assigned_cluster: str = "rl_exclusive_cluster",
    allowed_stages: tuple[str, ...] = ("rl",),
    rl_subsplit: str = "rl_train",
    license_status: str = "permissive",
    spdx_license: str = "Apache-2.0",
    stage_lock: str = "auto",
    quality_tier: str = "tier1_verified",
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=candidate_id,
        source_type="mooncakes",
        module_or_repo=module_or_repo,
        version_or_sha=version_or_sha,
        normalized_repo_url=f"https://github.com/{module_or_repo}",
        author="acme",
        repo_cluster_id=repo_cluster_id,
        cluster_member_count=1,
        assigned_cluster=assigned_cluster,  # type: ignore[arg-type]
        allowed_stages=allowed_stages,
        rl_subsplit=rl_subsplit,  # type: ignore[arg-type]
        license_status=license_status,
        spdx_license=spdx_license,
        stage_lock=stage_lock,  # type: ignore[arg-type]
        quality_tier=quality_tier,
        impl_file_count=2,
        test_file_count=1,
        test_block_count=3,
        routing_reason=f"stratified_rl_exclusive_{rl_subsplit}",
    )


@pytest.fixture(scope="session")
def bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("MoonBit toolchain not installed")
    b = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def sandbox_pool(
    tmp_path_factory: pytest.TempPathFactory,
    bridge: MbtCoreBridge,
) -> SnippetSandboxPool:
    pool_dir = tmp_path_factory.mktemp("stage5_rl_pool")
    return SnippetSandboxPool(
        pool_dir=pool_dir,
        wasm_policy_path=WORKTREE_ROOT / "configs" / "empty_wasm_policy.json",
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=15.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
    )


# ===========================================================================
# Part 1: Pure-Logic & Contract Tests (Unconditional, Zero `moon` Dependency)
# ===========================================================================


def test_strict_rl_exclusive_isolation_gate_rejects_all_violations() -> None:
    valid_train = _make_routed_record(rl_subsplit="rl_train")
    valid_val_dict = _make_routed_record(
        candidate_id="cand_rl_val", rl_subsplit="rl_val"
    ).to_row_dict()

    out_train = validate_rl_exclusive_routing(valid_train)
    out_val = validate_rl_exclusive_routing(valid_val_dict)
    assert out_train["rl_subsplit"] == "rl_train"
    assert out_val["rl_subsplit"] == "rl_val"
    assert out_train["assigned_cluster"] == "rl_exclusive_cluster"
    assert out_train["allowed_stages"] == ["rl"]

    # 1. Reject `cpt_cluster`
    with pytest.raises(ValueError, match="assigned_cluster"):
        validate_rl_exclusive_routing(
            _make_routed_record(
                assigned_cluster="cpt_cluster",
                allowed_stages=("cpt", "sft"),
                rl_subsplit="",
            )
        )

    # 2. Reject wrong `allowed_stages` (including bare string `"rl"` or `["cpt", "rl"]`)
    with pytest.raises(ValueError, match="allowed_stages"):
        validate_rl_exclusive_routing(
            _make_routed_record(allowed_stages=("cpt", "rl"))
        )
    bad_str_stages = _make_routed_record().to_row_dict()
    bad_str_stages["allowed_stages"] = "rl"
    with pytest.raises(ValueError, match="allowed_stages"):
        validate_rl_exclusive_routing(bad_str_stages)

    # 3. Reject non-permissive licenses (`share_alike`, `copyleft`, `unknown`)
    for bad_lic in ("share_alike", "copyleft", "unknown"):
        with pytest.raises(ValueError, match="license_status"):
            validate_rl_exclusive_routing(_make_routed_record(license_status=bad_lic))

    # 4. Reject locked stages (`cpt_only`, `cpt_or_sft`, `docs_cc_by_sa`)
    for bad_lock in ("cpt_only", "cpt_or_sft", "docs_cc_by_sa"):
        with pytest.raises(ValueError, match="stage_lock"):
            validate_rl_exclusive_routing(_make_routed_record(stage_lock=bad_lock))

    # 5. Reject missing/invalid `rl_subsplit`
    for bad_sub in ("", "train", "cpt"):
        with pytest.raises(ValueError, match="rl_subsplit"):
            validate_rl_exclusive_routing(_make_routed_record(rl_subsplit=bad_sub))

    # 6. Reject contaminated or dangerous-hook dicts
    contam_row = _make_routed_record().to_row_dict()
    contam_row["contaminated"] = True
    with pytest.raises(ValueError, match="contaminated"):
        validate_rl_exclusive_routing(contam_row)


def test_default_and_secondary_constant_stub_synthesis_across_moonbit_types() -> None:
    assert default_constant_expr_for_type("Int") == "0"
    assert default_constant_expr_for_type("Int", variant="secondary") == "1"
    assert default_constant_expr_for_type("Int32") == "0"
    assert default_constant_expr_for_type("Int64") == "0L"
    assert default_constant_expr_for_type("UInt") == "0U"
    assert default_constant_expr_for_type("Float") == "0.0"
    assert default_constant_expr_for_type("Double") == "0.0"
    assert default_constant_expr_for_type("String") == '""'
    assert default_constant_expr_for_type("Bool") == "false"
    assert default_constant_expr_for_type("Bool", variant="secondary") == "true"
    assert default_constant_expr_for_type("Char") == "'a'"
    assert default_constant_expr_for_type("Array[Int]") == "[]"
    assert default_constant_expr_for_type("FixedArray[String]") == "[]"
    assert default_constant_expr_for_type("Option[Int]") == "None"
    assert default_constant_expr_for_type("Option[Int]", variant="secondary") == "Some(0)"
    assert default_constant_expr_for_type("String?") == "None"
    assert default_constant_expr_for_type("String?", variant="secondary") == 'Some("")'
    assert default_constant_expr_for_type("Unit") == "()"
    assert default_constant_expr_for_type("Unit", variant="secondary") is None
    assert default_constant_expr_for_type("(Int, Bool)") == "(0, false)"
    assert default_constant_expr_for_type("(Int, Bool)", variant="secondary") == "(1, true)"

    ref_code = (
        "///|\n"
        "fn secret_helper(x : Int) -> Int {\n"
        "  x * 42\n"
        "}\n\n"
        "///|\n"
        "/// Check threshold with labeled and optional args.\n"
        "pub fn check_all(\n"
        "  xs : Array[Int],\n"
        "  scale~ : Int = 2,\n"
        "  tag~inner_tag : String = \"ok\",\n"
        "  limit? : Int,\n"
        "  _unused : Bool\n"
        ") -> Bool {\n"
        "  ignore(inner_tag)\n"
        "  ignore(limit)\n"
        "  secret_helper(xs.length()) * scale > 0\n"
        "}\n"
    )

    abort_stub = synthesize_abort_stub(ref_code, bridge=None)
    assert "secret_helper" not in abort_stub
    assert 'abort("todo")' in abort_stub
    assert "ignore(xs)" in abort_stub
    assert "ignore(scale)" in abort_stub
    assert "ignore(inner_tag)" in abort_stub
    assert "ignore(limit)" in abort_stub
    assert "ignore(_unused)" not in abort_stub

    zero_stub = synthesize_constant_stub(ref_code, variant="zero", bridge=None)
    sec_stub = synthesize_constant_stub(ref_code, variant="secondary", bridge=None)
    assert zero_stub is not None
    assert sec_stub is not None
    assert "secret_helper" not in zero_stub
    assert "\n  false\n}" in zero_stub
    assert "\n  true\n}" in sec_stub


def test_blackbox_qualification_and_test_splitting_without_prompt_leakage() -> None:
    raw_wb_test = (
        '///|\n'
        'test "vis" {\n'
        '  // fib(10) inside comment must stay untouched\n'
        '  let msg = "fib(2) is 1"\n'
        '  ignore(msg)\n'
        '  assert_eq(fib(0, step=1), 0)\n'
        '}\n\n'
        '///|\n'
        'test "hid_secret_case" {\n'
        '  assert_eq(fib(7, step=1), 13)\n'
        '}\n'
    )
    qualified = qualify_blackbox_test_calls(
        raw_wb_test,
        pkg_short_name="num-pkg",
        exported_names=["fib", "step"],
    )
    assert "@num-pkg.fib(0, step=1)" in qualified
    assert "@num-pkg.fib(7, step=1)" in qualified
    # Labeled argument `step=1` and string literal `"fib(2) is 1"` must NOT be rewritten
    assert "@num-pkg.step=" not in qualified
    assert '"fib(2) is 1"' in qualified

    pub_t, hid_t, count_k = split_public_and_hidden_tests(qualified, bridge=None)
    assert count_k == 2
    assert 'test "vis"' in pub_t
    assert 'test "hid_secret_case"' in hid_t
    assert "hid_secret_case" not in pub_t

    # Single `test` block with >= 2 assertions splits into `test "public"` and `test "hidden"`
    single_block = (
        'test "combined" {\n'
        '  assert_eq(@eval.add(1, 2), 3)\n'
        '  assert_eq(@eval.add(10, 20), 30)\n'
        '  assert_eq(@eval.add(-5, 5), 0)\n'
        '}\n'
    )
    s_pub, s_hid, s_k = split_public_and_hidden_tests(single_block, bridge=None)
    assert s_k == 2
    assert 'test "public"' in s_pub
    assert 'test "hidden"' in s_hid
    assert "assert_eq(@eval.add(1, 2), 3)" in s_pub
    assert "assert_eq(@eval.add(-5, 5), 0)" in s_hid
    assert "assert_eq(@eval.add(-5, 5), 0)" not in s_pub

    # Verify hollowing + prompt generation never leaks `hidden_tests` or `reference_solution`
    routing = _make_routed_record(rl_subsplit="rl_val")
    files = {
        "moon.mod": 'name = "acme/num-pkg"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "types.mbt": "///|\npub(all) struct Cfg {\n  base : Int\n}\n",
        "fib.mbt": (
            "///|\n"
            "fn fast_loop(n : Int) -> Int {\n"
            "  if n <= 1 { n } else { fast_loop(n - 1) + fast_loop(n - 2) }\n"
            "}\n\n"
            "///|\n"
            "/// Compute Fibonacci with step.\n"
            "pub fn fib(n : Int, step~ : Int = 1) -> Int {\n"
            "  fast_loop(n) * step\n"
            "}\n"
        ),
        "fib_test.mbt": qualified,
    }
    specs, rejected = extract_hollowed_package_candidates(routing, files, bridge=None)
    assert not rejected
    assert len(specs) == 1
    sp = specs[0]
    assert sp.target_file == DEFAULT_TARGET_FILE
    assert sp.target_file not in sp.scaffold_files
    assert "fib.mbt" not in sp.scaffold_files
    assert "fib_test.mbt" not in sp.scaffold_files
    assert "types.mbt" in sp.scaffold_files
    assert "pub fn fib(n : Int, step~ : Int = 1) -> Int" in sp.hollowed_stub
    assert "fast_loop" not in sp.hollowed_stub

    prompt_msgs = build_rlvr_prompt_messages(
        module_name=sp.module_name,
        pkg_short_name=sp.pkg_short_name,
        target_file=sp.target_file,
        hollowed_stub=sp.hollowed_stub,
        public_tests=sp.public_tests,
        hidden_tests=sp.hidden_tests,
        reference_solution=sp.reference_solution,
        scaffold_files=sp.scaffold_files,
    )
    prompt_blob = "\n".join(m["content"] for m in prompt_msgs)
    assert "step~ : Int = 1" in prompt_blob
    assert 'test "vis"' in prompt_blob
    assert "hid_secret_case" not in prompt_blob
    assert "assert_eq(@num-pkg.fib(7, step=1), 13)" not in prompt_blob
    assert "fast_loop" not in prompt_blob

    # Dangerous `pre-build` hooks in package configs must be quarantined
    evil_files = dict(files)
    evil_files["moon.pkg.json"] = '{"pre-build": [{"command": "cmd /c calc"}]}\n'
    evil_specs, evil_rej = extract_hollowed_package_candidates(routing, evil_files, bridge=None)
    assert evil_specs == []
    assert any("quarantined_build_script" in r.reason for r in evil_rej)


def test_verl_compatible_schema_and_parquet_roundtrip(tmp_path: Path) -> None:
    scaffold = {
        "moon.mod": 'name = "acme/demo"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "types.mbt": "pub(all) struct Pair { a : Int; b : Int }\n",
    }
    pub_tests = '///|\ntest "pub" {\n  assert_eq(@demo.sum_pair({ a: 2, b: 3 }), 5)\n}\n'
    hid_tests = '///|\ntest "hid" {\n  assert_eq(@demo.sum_pair({ a: -4, b: 9 }), 5)\n}\n'
    ref_sol = "///|\npub fn sum_pair(p : Pair) -> Int {\n  p.a + p.b\n}\n"
    stub, _ = synthesize_hollowed_stub(ref_sol, bridge=None)
    prompt = build_rlvr_prompt_messages(
        module_name="acme/demo",
        pkg_short_name="demo",
        target_file="impl.mbt",
        hollowed_stub=stub,
        public_tests=pub_tests,
        hidden_tests=hid_tests,
        reference_solution=ref_sol,
        scaffold_files=scaffold,
    )
    rec = RlvrTaskRecord(
        id="rlvr::cand_01::sum.mbt::0123456789ab",
        repo_cluster_id="cluster_deadbeefcafe",
        assigned_stage="rl",
        source_repo="acme/demo",
        source_version_or_sha="0.1.0",
        spdx_license="MIT",
        moonc_version="v1.0.0-rc1+3c0520448",
        quality_tier="tier1_verified",
        sha256="a" * 64,
        data_source=RLVR_DATA_SOURCE,
        rl_subsplit="rl_val",
        prompt=prompt,
        reward_model={
            "style": "rule",
            "ground_truth": {
                "task_id": "rlvr::cand_01::sum.mbt::0123456789ab",
                "target_file": "impl.mbt",
                "expected_test_count": 2,
                "public_tests": pub_tests,
                "hidden_tests": hid_tests,
                "scaffold_files": dict(scaffold),
            },
        },
        scaffold_files=dict(scaffold),
        target_file="impl.mbt",
        public_tests=pub_tests,
        hidden_tests=hid_tests,
        expected_test_count=2,
        reference_solution=ref_sol,
    )

    row = rec.to_dict()
    expected_top_keys = {
        "id",
        "repo_cluster_id",
        "assigned_stage",
        "source_repo",
        "source_version_or_sha",
        "spdx_license",
        "moonc_version",
        "quality_tier",
        "sha256",
        "data_source",
        "rl_subsplit",
        "prompt",
        "reward_model",
        "scaffold_files",
        "target_file",
        "public_tests",
        "hidden_tests",
        "expected_test_count",
        "reference_solution",
    }
    assert set(row.keys()) == expected_top_keys
    assert row["assigned_stage"] == "rl"
    assert row["data_source"] == "moonbit_corpus_rlvr"
    assert row["rl_subsplit"] == "rl_val"
    assert row["reward_model"]["style"] == "rule"
    assert row["reward_model"]["ground_truth"] == {
        "task_id": rec.id,
        "target_file": "impl.mbt",
        "expected_test_count": 2,
        "public_tests": pub_tests,
        "hidden_tests": hid_tests,
        "scaffold_files": scaffold,
    }

    out_pq = write_rlvr_parquet([rec], tmp_path / "rl_verifiable.parquet")
    tbl = pq.read_table(out_pq)
    assert tbl.schema.equals(RLVR_TASK_ARROW_SCHEMA)
    df = pl.read_parquet(out_pq)
    assert df.height == 1
    assert df["id"][0] == rec.id
    assert df["rl_subsplit"][0] == "rl_val"
    assert df["expected_test_count"][0] == 2


# ===========================================================================
# Part 2: Live `SnippetSandboxPool` (`moonc v1.0.0-rc1` + `--wasm-policy`) Tests
# ===========================================================================


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_admits_genuine_rl_exclusive_packages_with_two_sided_probes(
    tmp_path: Path,
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    routing_train = _make_routed_record(
        candidate_id="cand_interval_01",
        module_or_repo="acme/interval-math",
        rl_subsplit="rl_train",
    )
    interval_pkg_files = {
        "moon.mod": 'name = "acme/interval-math"\nversion = "0.2.0"\n',
        "moon.pkg": "",
        "types.mbt": (
            "///|\n"
            "#derive(Eq)\n"
            "pub(all) struct Bounds {\n"
            "  lo : Int\n"
            "  hi : Int\n"
            "}\n\n"
            "///|\n"
            "#derive(Eq)\n"
            "pub suberror RangeError {\n"
            "  EmptySlice\n"
            "  InvalidBounds(Int, Int)\n"
            "}\n"
        ),
        "clamp_sum.mbt": (
            "///|\n"
            "fn clamp_one(v : Int, lo : Int, hi : Int) -> Int {\n"
            "  if v < lo {\n"
            "    lo\n"
            "  } else if v > hi {\n"
            "    hi\n"
            "  } else {\n"
            "    v\n"
            "  }\n"
            "}\n\n"
            "///|\n"
            "/// Clamp every integer into `[bounds.lo, bounds.hi]`, multiply by `scale`, and sum.\n"
            "pub fn clamped_scaled_sum(\n"
            "  xs : Array[Int],\n"
            "  bounds : Bounds,\n"
            "  scale~ : Int = 1\n"
            ") -> Int raise RangeError {\n"
            "  if bounds.lo > bounds.hi {\n"
            "    raise InvalidBounds(bounds.lo, bounds.hi)\n"
            "  }\n"
            "  if xs.is_empty() {\n"
            "    raise EmptySlice\n"
            "  }\n"
            "  let mut total = 0\n"
            "  for x in xs {\n"
            "    total += clamp_one(x, bounds.lo, bounds.hi) * scale\n"
            "  }\n"
            "  total\n"
            "}\n"
        ),
        "clamp_sum_test.mbt": (
            '///|\n'
            'test "basic_clamping" {\n'
            '  let b : @interval-math.Bounds = { lo: 0, hi: 10 }\n'
            '  assert_eq(@interval-math.clamped_scaled_sum([-5, 3, 15], b), 13)\n'
            '}\n\n'
            '///|\n'
            'test "scaled_negative_range" {\n'
            '  let b : @interval-math.Bounds = { lo: -4, hi: 4 }\n'
            '  assert_eq(@interval-math.clamped_scaled_sum([-10, 2, 9], b, scale=2), 4)\n'
            '}\n\n'
            '///|\n'
            'test "error_conditions" {\n'
            '  let bad : @interval-math.Bounds = { lo: 5, hi: 1 }\n'
            '  let r1 = try Ok(@interval-math.clamped_scaled_sum([1], bad)) catch { e => Err(e) }\n'
            '  assert_true(r1 is Err(_))\n'
            '  let ok_b : @interval-math.Bounds = { lo: 0, hi: 5 }\n'
            '  let r2 = try Ok(@interval-math.clamped_scaled_sum([], ok_b)) catch { e => Err(e) }\n'
            '  assert_true(r2 is Err(_))\n'
            '}\n'
        ),
    }

    # Candidate 2: Single `test` block with 4 assertions and NO docstring
    # (verifies assertion-level splitting, `>= 2 public I/O assertions` semantic gate,
    # and independent `hidden_tests` N2/N3 rejection of both `false` and `true` stubs!)
    routing_val = _make_routed_record(
        candidate_id="cand_palindrome_02",
        module_or_repo="acme/strcheck",
        repo_cluster_id="cluster_val_99887766",
        rl_subsplit="rl_val",
    )
    palindrome_pkg_files = {
        "moon.mod": 'name = "acme/strcheck"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "pal.mbt": (
            "///|\n"
            "pub fn is_strict_palindrome(s : String) -> Bool {\n"
            "  let chars = s.to_array()\n"
            "  let n = chars.length()\n"
            "  if n == 0 {\n"
            "    return false\n"
            "  }\n"
            "  for i in 0..<(n / 2) {\n"
            "    if chars[i] != chars[n - 1 - i] {\n"
            "      return false\n"
            "    }\n"
            "  }\n"
            "  true\n"
            "}\n"
        ),
        "pal_test.mbt": (
            '///|\n'
            'test "palindrome_cases" {\n'
            '  assert_eq(@strcheck.is_strict_palindrome("racecar"), true)\n'
            '  assert_eq(@strcheck.is_strict_palindrome("moonbit"), false)\n'
            '  assert_eq(@strcheck.is_strict_palindrome("level"), true)\n'
            '  assert_eq(@strcheck.is_strict_palindrome(""), false)\n'
            '}\n'
        ),
    }

    pq_out = tmp_path / "stage5_admitted.parquet"
    batch = build_rlvr_dataset(
        [
            (routing_train, interval_pkg_files),
            (routing_val, palindrome_pkg_files),
        ],
        pool=sandbox_pool,
        bridge=bridge,
        parquet_output_path=pq_out,
    )

    assert len(batch.rejected) == 0, f"Unexpected rejections: {batch.rejected}"
    assert len(batch.tasks) == 2
    assert pq_out.is_file()

    t_interval, t_pal = batch.tasks[0], batch.tasks[1]
    assert t_interval.rl_subsplit == "rl_train"
    assert t_interval.expected_test_count == 3
    assert "types.mbt" in t_interval.scaffold_files
    assert "clamp_sum.mbt" not in t_interval.scaffold_files
    assert "impl.mbt" not in t_interval.scaffold_files
    assert "error_conditions" in t_interval.hidden_tests
    assert "error_conditions" not in "\n".join(m["content"] for m in t_interval.prompt)

    assert t_pal.rl_subsplit == "rl_val"
    assert t_pal.expected_test_count == 2

    # Directly inspect the probe report to confirm Positive == 1.0 and N1/N2/N3 == 0.0
    probe = run_two_sided_oracle_probes(
        sandbox_pool,
        task_id="direct_probe_check",
        reference_solution=t_interval.reference_solution,
        public_tests=t_interval.public_tests,
        hidden_tests=t_interval.hidden_tests,
        scaffold_files=t_interval.scaffold_files,
        expected_test_count=t_interval.expected_test_count,
        bridge=bridge,
    )
    assert probe.passed is True
    assert probe.positive_result is not None and probe.positive_result.reward == 1.0
    assert probe.abort_probe_result is not None and probe.abort_probe_result.reward == 0.0
    assert probe.zero_probe_result is not None
    assert probe.zero_probe_result.compile_passed is True
    assert probe.zero_probe_result.reward == 0.0
    assert probe.secondary_probe_result is not None
    assert probe.secondary_probe_result.compile_passed is True
    assert probe.secondary_probe_result.reward == 0.0
    assert probe.public_abort_runtime_result is not None
    assert probe.public_abort_runtime_result.reward == 0.0
    assert probe.hidden_abort_runtime_result is not None
    assert probe.hidden_abort_runtime_result.reward == 0.0
    assert probe.hidden_zero_probe_result is not None
    assert probe.hidden_zero_probe_result.compile_passed is True
    assert probe.hidden_zero_probe_result.reward == 0.0
    assert probe.hidden_secondary_probe_result is not None
    assert probe.hidden_secondary_probe_result.compile_passed is True
    assert probe.hidden_secondary_probe_result.reward == 0.0


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_rejects_weak_tests_passed_by_constant_stubs_and_broken_refs(
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    # 1. Weak `Bool` package: tests ONLY check `true` cases!
    #    `false` stub fails (`0.0`), but secondary `true` stub gets `1.0` -> MUST REJECT!
    weak_bool_routing = _make_routed_record(
        candidate_id="cand_weak_bool",
        module_or_repo="acme/weakbool",
    )
    weak_bool_files = {
        "moon.mod": 'name = "acme/weakbool"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "even.mbt": (
            "///|\n"
            "/// Return whether `n` is a strictly positive even integer.\n"
            "pub fn is_positive_even(n : Int) -> Bool {\n"
            "  n > 0 && n % 2 == 0\n"
            "}\n"
        ),
        "even_test.mbt": (
            '///|\ntest "t1" {\n  assert_eq(@weakbool.is_positive_even(2), true)\n}\n\n'
            '///|\ntest "t2" {\n  assert_eq(@weakbool.is_positive_even(8), true)\n}\n'
        ),
    }
    res_weak_bool = build_rlvr_tasks_for_candidate(
        weak_bool_routing,
        weak_bool_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(res_weak_bool.tasks) == 0
    assert len(res_weak_bool.rejected) == 1
    assert res_weak_bool.rejected[0].reason == "weak_tests_passed_by_constant_stub"

    # 2. Weak `Int` package: tests ONLY check `f(...) == 0`!
    #    `0` default zero stub compiles and passes all tests -> MUST REJECT!
    weak_int_routing = _make_routed_record(
        candidate_id="cand_weak_int",
        module_or_repo="acme/weakint",
    )
    weak_int_files = {
        "moon.mod": 'name = "acme/weakint"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "sum.mbt": (
            "///|\n"
            "/// Return the sum of all integers in `xs`.\n"
            "pub fn sum_items(xs : Array[Int]) -> Int {\n"
            "  let mut acc = 0\n"
            "  for x in xs {\n"
            "    acc += x\n"
            "  }\n"
            "  acc\n"
            "}\n"
        ),
        "sum_test.mbt": (
            '///|\ntest "empty" {\n  assert_eq(@weakint.sum_items([]), 0)\n}\n\n'
            '///|\ntest "zeros" {\n  assert_eq(@weakint.sum_items([0, 0, 0]), 0)\n}\n'
        ),
    }
    res_weak_int = build_rlvr_tasks_for_candidate(
        weak_int_routing,
        weak_int_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(res_weak_int.tasks) == 0
    assert len(res_weak_int.rejected) == 1
    assert res_weak_int.rejected[0].reason == "weak_tests_passed_by_constant_stub"

    # 3. Broken reference package (fails Positive Probe) -> MUST REJECT as `positive_probe_failed`
    broken_routing = _make_routed_record(
        candidate_id="cand_broken_ref",
        module_or_repo="acme/broken",
    )
    broken_files = {
        "moon.mod": 'name = "acme/broken"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "buggy.mbt": (
            "///|\n"
            "/// Return twice `x`.\n"
            "pub fn double_val(x : Int) -> Int {\n"
            "  x + 1\n"
            "}\n"
        ),
        "buggy_test.mbt": (
            '///|\ntest "c1" {\n  assert_eq(@broken.double_val(3), 6)\n}\n\n'
            '///|\ntest "c2" {\n  assert_eq(@broken.double_val(5), 10)\n}\n'
        ),
    }
    res_broken = build_rlvr_tasks_for_candidate(
        broken_routing,
        broken_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(res_broken.tasks) == 0
    assert len(res_broken.rejected) == 1
    assert res_broken.rejected[0].reason == "positive_probe_failed"


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_all_synthesized_constant_stubs_compile_and_wbtest_upgrades_to_blackbox(
    tmp_path: Path,
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    # Verify synthesized constant stubs compile under `--deny-warn` across all required return types
    multi_sig_ref = (
        "///|\n"
        "pub fn f_int(x : Int) -> Int { x + 1 }\n"
        "pub fn f_i64(x : Int64) -> Int64 { x + 1L }\n"
        "pub fn f_uint(x : UInt) -> UInt { x + 1U }\n"
        "pub fn f_flt(x : Float) -> Float { x + 1.0 }\n"
        "pub fn f_dbl(x : Double) -> Double { x + 1.0 }\n"
        "pub fn f_str(s : String) -> String { s + \"!\" }\n"
        "pub fn f_bool(b : Bool) -> Bool { !b }\n"
        "pub fn f_char(_c : Char) -> Char { 'z' }\n"
        "pub fn f_arr(x : Int) -> Array[Int] { [x] }\n"
        "pub fn f_farr(x : Int) -> FixedArray[Int] { [x] }\n"
        "pub fn f_opt(x : Int) -> Option[Int] { Some(x) }\n"
        "pub fn f_qopt(s : String) -> String? { Some(s) }\n"
        "pub fn f_unit(xs : Array[Int]) -> Unit { xs.push(1) }\n"
    )
    zero_all = synthesize_constant_stub(multi_sig_ref, variant="zero", bridge=bridge)
    sec_all = synthesize_constant_stub(multi_sig_ref, variant="secondary", bridge=bridge)
    assert zero_all is not None
    assert sec_all is not None

    multi_test = (
        '///|\ntest "t_multi_1" {\n'
        '  assert_eq(@eval.f_int(1), 2)\n'
        '  assert_eq(@eval.f_i64(1L), 2L)\n'
        '  assert_eq(@eval.f_uint(1U), 2U)\n'
        '  assert_eq(@eval.f_str("hi"), "hi!")\n'
        '}\n\n'
        '///|\ntest "t_multi_2" {\n'
        '  assert_eq(@eval.f_bool(false), true)\n'
        '  assert_eq(@eval.f_char(\'a\'), \'z\')\n'
        '  assert_eq(@eval.f_arr(5), [5])\n'
        '  assert_eq(@eval.f_opt(7), Some(7))\n'
        '  assert_eq(@eval.f_qopt("x"), Some("x"))\n'
        '}\n'
    )
    ev_zero = sandbox_pool.verify_submission(
        task_id="all_types_zero",
        impl_code=zero_all,
        test_code=multi_test,
        test_filename="rl_eval_test.mbt",
        expected_test_count=2,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert ev_zero.compile_passed is True, f"Zero stub failed --deny-warn:\n{ev_zero.stderr}"
    assert ev_zero.tests_passed is False
    assert ev_zero.reward == 0.0

    ev_sec = sandbox_pool.verify_submission(
        task_id="all_types_sec",
        impl_code=sec_all,
        test_code=multi_test,
        test_filename="rl_eval_test.mbt",
        expected_test_count=2,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert ev_sec.compile_passed is True, f"Secondary stub failed --deny-warn:\n{ev_sec.stderr}"
    assert ev_sec.tests_passed is False
    assert ev_sec.reward == 0.0

    # Directory-on-disk input with UTF-8 BOM + unqualified `*_wbtest.mbt` upgraded to black-box
    pkg_dir = tmp_path / "bom_wb_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "moon.mod").write_bytes(b'\xef\xbb\xbfname = "acme/gcdpkg"\r\nversion = "0.1.0"\r\n')
    (pkg_dir / "moon.pkg").write_bytes(b"\xef\xbb\xbf\r\n")
    (pkg_dir / "gcd.mbt").write_bytes(
        b"\xef\xbb\xbf///|\r\n/// Compute the greatest common divisor of `a` and `b`.\r\n"
        b"pub fn gcd(a : Int, b : Int) -> Int {\r\n"
        b"  let mut x = if a < 0 { -a } else { a }\r\n"
        b"  let mut y = if b < 0 { -b } else { b }\r\n"
        b"  while y != 0 {\r\n"
        b"    let r = x % y\r\n"
        b"    x = y\r\n"
        b"    y = r\r\n"
        b"  }\r\n"
        b"  x\r\n"
        b"}\r\n"
    )
    (pkg_dir / "gcd_wbtest.mbt").write_bytes(
        b'\xef\xbb\xbftest "coprime" {\r\n  assert_eq(gcd(14, 15), 1)\r\n}\r\n'
        b'test "common_factor" {\r\n  assert_eq(gcd(48, 18), 6)\r\n}\r\n'
    )

    routing_dir = _make_routed_record(
        candidate_id="cand_dir_gcd",
        module_or_repo="acme/gcdpkg",
        rl_subsplit="rl_val",
    )
    dir_batch = build_rlvr_tasks_for_candidate(
        routing_dir,
        pkg_dir,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(dir_batch.tasks) == 1
    gcd_task = dir_batch.tasks[0]
    assert "@gcdpkg.gcd(" in gcd_task.public_tests
    assert "@gcdpkg.gcd(" in gcd_task.hidden_tests
    assert gcd_task.expected_test_count == 2



class _FakeNdarray:
    def __init__(self, items: list) -> None:
        self._items = list(items)

    def tolist(self) -> list:
        return list(self._items)

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous")


def test_audit_regressions_private_fn_attributes_pkg_json_imports_and_moonc_fallback() -> None:
    from mbcorpus.builders.rl_builder import (
        CandidateFileInput,
        detect_moonc_version,
        extract_hollowed_package_candidates,
        synthesize_hollowed_stub,
        validate_rl_exclusive_routing,
    )

    # 1. Stripping a `#deprecated` private helper must NOT leave dangling `#deprecated` before next `pub fn`!
    src = (
        '#deprecated("internal old")\n'
        "fn old_priv_helper(x : Int) -> Int {\n  x + 1\n}\n\n"
        "/// Public API.\n"
        "pub fn compute_next(n : Int) -> Int {\n  n * 2\n}\n"
    )
    stub, specs = synthesize_hollowed_stub(src, bridge=None, filename="lib.mbt")
    assert "#deprecated" not in stub
    assert "old_priv_helper" not in stub
    assert len(specs) == 1 and specs[0].name == "compute_next"

    # 2. Legacy `moon.pkg.json` imports are migrated into `scaffold_files["moon.pkg"]` and `cmd/` is excluded
    routed_row = {
        "candidate_id": "mc:acme/legacy_imp@0.1.0",
        "module_or_repo": "acme/legacy_imp",
        "version_or_sha": "0.1.0",
        "repo_cluster_id": "cluster_rl_999",
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": _FakeNdarray(["rl"]),
        "rl_subsplit": "rl_train",
        "license_status": "permissive",
        "spdx_license": "Apache-2.0",
        "stage_lock": "auto",
        "quality_tier": "tier1_verified",
    }
    validated = validate_rl_exclusive_routing(routed_row)
    assert validated["repo_cluster_id"] == "cluster_rl_999"

    files = (
        CandidateFileInput("moon.mod", 'name = "acme/legacy_imp"\nversion = "0.1.0"\n'),
        CandidateFileInput("moon.pkg.json", '{"import": ["moonbitlang/core/strconv"]}'),
        CandidateFileInput("lib.mbt", "/// Inc.\npub fn inc(x : Int) -> Int {\n  x + 1\n}\n"),
        CandidateFileInput(
            "lib_test.mbt",
            'test "a" {\n  assert_eq(inc(1), 2)\n}\ntest "b" {\n  assert_eq(inc(3), 4)\n}\n',
        ),
        CandidateFileInput("cmd/main/moon.pkg", 'options("is-main": true)\n'),
        CandidateFileInput("cmd/main/main.mbt", 'fn main {\n  println("hi")\n}\n'),
    )
    cands, _rej = extract_hollowed_package_candidates(routed_row, files, bridge=None)
    assert len(cands) == 1
    assert "moonbitlang/core/strconv" in cands[0].scaffold_files["moon.pkg"]
    assert not any(k.startswith("cmd/") for k in cands[0].scaffold_files)
    assert detect_moonc_version().startswith("v1.0.0")


def test_rc1_syntax_upgrade_sibling_subpkgs_and_multifile_broken_package_fast_fail_precheck() -> None:
    """Real-world regression test from pilot run:
    1. Trailing `} derive(...)` / `type ... derive(...)` is upgraded to prefix `#derive(...)`,
       `derive(Show)` is upgraded to `Debug` without duplicates, and `Array::new()` -> `Array(capacity=0)`.
    2. Sibling internal subpackages are preserved and module import prefixes rewritten when mounting `pkg_dir != ""`.
    3. When a multi-file package fails `moon check --deny-warn` at the package level,
       `build_rlvr_tasks_for_candidate` fast-fails sibling targets in 2 sandbox calls
       instead of repeating N*compile_timeout across all N files.
    """
    from mbcorpus.builders.rl_builder import (
        CandidateFileInput,
        _prune_unused_imports_from_scaffold,
        _upgrade_mbt_for_rc1,
    )
    from mbcorpus.toolchain.snippet_pool import SnippetEvalResult

    # `using @pkg { ... }` headers in black-box tests must NOT have inner names rewritten to `@pkg.fn`
    using_src = 'using @html_escape {\n  escape_text,\n}\ntest "t" {\n  assert_eq(escape_text("<"), "&lt;")\n}\n'
    q_using = qualify_blackbox_test_calls(
        using_src,
        pkg_short_name="html_escape",
        exported_names=["escape_text"],
    )
    assert "using @html_escape {\n  escape_text,\n}" in q_using
    assert "@html_escape.escape_text(\"<\"" in q_using

    pruned = _prune_unused_imports_from_scaffold(
        {"moon.mod": 'name = "a/b"\n', "moon.pkg": 'import {\n  "moonbitlang/core/test",\n}\n'},
        "Error: [0029] Unused package 'moonbitlang/core/test'\n",
    )
    assert pruned is not None and pruned["moon.pkg"] == ""

    assert _upgrade_mbt_for_rc1("pub struct A {\n  x : Int\n} derive(Show, Eq)") == (
        "#derive(Debug, Eq)\npub struct A {\n  x : Int\n}"
    )
    assert _upgrade_mbt_for_rc1("pub struct B {\n  x : Int\n} derive(Debug, Show, Eq)") == (
        "#derive(Debug, Eq)\npub struct B {\n  x : Int\n}"
    )
    assert _upgrade_mbt_for_rc1("pub fn f() -> Array[Int] {\n  let xs = Array::new()\n  xs\n}") == (
        "pub fn f() -> Array[Int] {\n  let xs = Array(capacity=0)\n  xs\n}"
    )

    # Sibling internal subpackage preserved when `pkg_dir == "analysis"` imports `"acme/tmm/core"`
    subpkg_row = {
        "candidate_id": "mc:acme/tmm@0.1.0",
        "module_or_repo": "acme/tmm",
        "version_or_sha": "0.1.0",
        "repo_cluster_id": "cluster_tmm",
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "rl_subsplit": "rl_train",
        "license_status": "permissive",
        "spdx_license": "Apache-2.0",
        "stage_lock": "auto",
        "quality_tier": "tier1_verified",
    }
    subpkg_files = (
        CandidateFileInput("moon.mod", 'name = "acme/tmm"\nversion = "0.1.0"\n'),
        CandidateFileInput("core/moon.pkg", ""),
        CandidateFileInput("core/math.mbt", "/// Double.\npub fn dbl(x : Int) -> Int {\n  x * 2\n}\n"),
        CandidateFileInput("analysis/moon.pkg", 'import {\n  "acme/tmm/core",\n}\n'),
        CandidateFileInput("analysis/calc.mbt", "/// Quad.\npub fn quad(x : Int) -> Int {\n  @core.dbl(@core.dbl(x))\n}\n"),
        CandidateFileInput(
            "analysis/calc_test.mbt",
            'test "c1" {\n  assert_eq(quad(2), 8)\n}\ntest "c2" {\n  assert_eq(quad(3), 12)\n}\n',
        ),
    )
    sub_specs, _ = extract_hollowed_package_candidates(subpkg_row, subpkg_files, bridge=None)
    analysis_specs = [s for s in sub_specs if s.source_rel_path == "analysis/calc.mbt"]
    assert len(analysis_specs) == 1
    assert '"acme/analysis/core"' in analysis_specs[0].scaffold_files["moon.pkg"]
    assert "core/math.mbt" in analysis_specs[0].scaffold_files

    class _CountingFailPool:
        bridge = None

        def __init__(self) -> None:
            self.calls = 0

        def verify_submission(self, **_kwargs: object) -> SnippetEvalResult:
            self.calls += 1
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=1,
                expected_test_count=0,
                executed_outline_count=0,
                reward=0.0,
                stderr="Error: [0020] unbound value in shared helper",
            )

    routed_row = {
        "candidate_id": "mc:broken/twenty_files@0.1.0",
        "module_or_repo": "broken/twenty_files",
        "version_or_sha": "0.1.0",
        "repo_cluster_id": "cluster_rl_broken20",
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "rl_subsplit": "rl_train",
        "license_status": "permissive",
        "spdx_license": "Apache-2.0",
        "stage_lock": "auto",
        "quality_tier": "tier1_verified",
    }
    many_files = [
        CandidateFileInput("moon.mod", 'name = "broken/twenty_files"\nversion = "0.1.0"\n'),
        CandidateFileInput(
            "suite_test.mbt",
            'test "t1" { assert_eq(1, 1) }\ntest "t2" { assert_eq(2, 2) }\n',
        ),
    ]
    for idx in range(15):
        many_files.append(
            CandidateFileInput(
                f"part_{idx:02d}.mbt",
                f"/// Part {idx}.\npub fn f_{idx}(x : Int) -> Int {{\n  x + {idx + 1}\n}}\n",
            )
        )

    fake_pool = _CountingFailPool()
    batch = build_rlvr_tasks_for_candidate(
        routed_row,
        many_files,
        pool=fake_pool,  # type: ignore[arg-type]
        bridge=None,
    )
    assert len(batch.tasks) == 0
    assert len(batch.rejected) == 15
    # 1st target positive probe + 1 package baseline check = 2 calls total (NOT 15+ calls!)
    assert fake_pool.calls == 2


# ---------------------------------------------------------------------------
# PR 5: `source = "src"` / `wasm-gc` Mounting, Independent Hidden Negative Probes,
# Single-`pub fn` Hollowing, Private Helper `--deny-warn` Guard, Prompt Slimming
# & RL Decontamination Closure
# ---------------------------------------------------------------------------


def test_pr5_source_src_and_wasm_gc_unit_resolution() -> None:
    from mbcorpus.builders.rl_builder import (
        _upgrade_mbt_for_rc1,
        extract_module_and_pkg_short_name,
    )
    from mbcorpus.toolchain.snippet_pool import resolve_sandbox_wasm_target

    src_mod = 'name = "hustcer/fbr"\nversion = "0.8.2"\nsource = "src"\n'
    assert extract_module_and_pkg_short_name(src_mod, "src") == ("hustcer/fbr", "fbr")
    assert extract_module_and_pkg_short_name(src_mod, "src/common") == ("hustcer/fbr", "common")
    assert extract_module_and_pkg_short_name(src_mod, "src/decode") == ("hustcer/fbr", "decode")

    # Root-layout repos must remain unchanged
    root_mod = 'name = "acme/calc"\nversion = "0.1.0"\n'
    assert extract_module_and_pkg_short_name(root_mod, "") == ("acme/calc", "calc")
    assert extract_module_and_pkg_short_name(root_mod, "analysis") == ("acme/calc", "analysis")

    # Wasm-only target resolver: supports `wasm-gc`, never permits `native`/`js`
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\npreferred_target = "wasm-gc"\n'}) == "wasm-gc"
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\nsupported_targets = "+wasm-gc"\n'}) == "wasm-gc"
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\npreferred_target = "native"\n'}) == "wasm"
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\n'}) == "wasm"

    # Multiline `StringBuilder::new(\n  size_hint=...)` upgrades cleanly to `capacity=`
    sb_legacy = "pub fn mk(n : Int) -> String {\n  let b = StringBuilder::new(\n    size_hint=n * 2,\n  )\n  b.to_string()\n}\n"
    sb_upgraded = _upgrade_mbt_for_rc1(sb_legacy)
    assert "size_hint=" not in sb_upgraded
    assert "StringBuilder(capacity=n * 2," in sb_upgraded


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_pr5_live_source_src_subpkg_and_wasm_gc_packages_pass_probes(
    tmp_path: Path,
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    from mbcorpus.rl_verifier.reward_server import RewardVerifierConfig, RlvrRewardVerifier

    # 1. `source = "src"` package with subpackage `src/common` (pub enum variants) and external `src/tests/`
    src_routing = _make_routed_record(
        candidate_id="cand_src_layout",
        module_or_repo="acme/srcpack",
        repo_cluster_id="cluster_srcpack",
    )
    src_files = {
        "moon.mod": 'name = "acme/srcpack"\nversion = "0.1.0"\nsource = "src"\n',
        "src/moon.pkg": 'import {\n  "acme/srcpack/common",\n}\n',
        "src/common/moon.pkg": "",
        "src/common/mode.mbt": (
            "///|\n"
            "#derive(Eq, Debug)\n"
            "pub(all) enum ScaleMode {\n"
            "  Double\n"
            "  Triple\n"
            "}\n\n"
            "///|\n"
            "/// Apply a `ScaleMode` multiplier to `x`.\n"
            "pub fn apply_mode(mode : ScaleMode, x : Int) -> Int {\n"
            "  match mode {\n"
            "    Double => x * 2\n"
            "    Triple => x * 3\n"
            "  }\n"
            "}\n"
        ),
        "src/common/mode_wbtest.mbt": (
            '///|\n'
            'test "double_case" {\n'
            '  assert_eq(apply_mode(Double, 5), 10)\n'
            '}\n\n'
            '///|\n'
            'test "triple_case" {\n'
            '  assert_eq(apply_mode(Triple, 4), 12)\n'
            '}\n'
        ),
        "src/api.mbt": (
            "///|\n"
            "/// Compute scaled offset using `@common.apply_mode`.\n"
            "pub fn scaled_offset(x : Int, triple : Bool) -> Int {\n"
            "  let m = if triple { @common.Triple } else { @common.Double }\n"
            "  @common.apply_mode(m, x) + 1\n"
            "}\n"
        ),
        "src/tests/moon.pkg": 'import {\n  "acme/srcpack",\n} for "test"\n',
        "src/tests/api_test.mbt": (
            '///|\n'
            'test "offset_double" {\n'
            '  assert_eq(@srcpack.scaled_offset(5, false), 11)\n'
            '}\n\n'
            '///|\n'
            'test "offset_triple" {\n'
            '  assert_eq(@srcpack.scaled_offset(4, true), 13)\n'
            '}\n'
        ),
    }
    src_batch = build_rlvr_tasks_for_candidate(
        src_routing,
        src_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    admitted_rels = {t.id for t in src_batch.tasks}
    assert any("src/api.mbt" in tid for tid in admitted_rels), f"Expected src/api.mbt admitted: {src_batch.rejected}"
    assert any("src/common/mode.mbt" in tid for tid in admitted_rels), f"Expected src/common/mode.mbt admitted: {src_batch.rejected}"
    api_task = next(t for t in src_batch.tasks if "src/api.mbt" in t.id)
    assert 'name = "acme/srcpack"' in api_task.scaffold_files["moon.mod"]
    assert "source =" not in api_task.scaffold_files["moon.mod"]
    assert "common/mode.mbt" in api_task.scaffold_files

    # 2. `preferred_target = "wasm-gc"` package builds AND verifies via `RlvrRewardVerifier`
    wgc_routing = _make_routed_record(
        candidate_id="cand_wasm_gc",
        module_or_repo="acme/wgcmath",
        repo_cluster_id="cluster_wgcmath",
    )
    wgc_files = {
        "moon.mod": 'name = "acme/wgcmath"\nversion = "0.1.0"\npreferred_target = "wasm-gc"\n',
        "moon.pkg": "",
        "math.mbt": (
            "///|\n"
            "/// Compute `a * a + b`.\n"
            "pub fn quad_step(a : Int, b : Int) -> Int {\n"
            "  let sb = StringBuilder::new(\n"
            "    size_hint=8,\n"
            "  )\n"
            "  ignore(sb.to_string())\n"
            "  a * a + b\n"
            "}\n"
        ),
        "math_test.mbt": (
            '///|\n'
            'test "t1" {\n'
            '  assert_eq(@wgcmath.quad_step(3, 2), 11)\n'
            '}\n\n'
            '///|\n'
            'test "t2" {\n'
            '  assert_eq(@wgcmath.quad_step(5, -4), 21)\n'
            '}\n'
        ),
    }
    wgc_batch = build_rlvr_tasks_for_candidate(
        wgc_routing,
        wgc_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(wgc_batch.tasks) == 1, f"Unexpected wasm-gc rejection: {wgc_batch.rejected}"
    wgc_task = wgc_batch.tasks[0]
    assert 'preferred_target = "wasm-gc"' in wgc_task.scaffold_files["moon.mod"]

    verifier = RlvrRewardVerifier(
        RewardVerifierConfig(pool_dir=tmp_path / "wgc_verifier_pool", pool_size=1),
        bridge=bridge,
    )
    gt = wgc_task.reward_model["ground_truth"]
    good_res = verifier.verify(
        solution_str=f"```moonbit\n{wgc_task.reference_solution}\n```",
        task_id=gt["task_id"],
        target_file=gt["target_file"],
        public_tests=gt["public_tests"],
        hidden_tests=gt["hidden_tests"],
        scaffold_files=gt["scaffold_files"],
        expected_test_count=gt["expected_test_count"],
    )
    assert good_res.reward == 1.0, f"wasm-gc verifier failed on reference: {good_res.stderr}"
    bad_res = verifier.verify(
        solution_str="```moonbit\npub fn quad_step(a : Int, b : Int) -> Int {\n  ignore(a)\n  ignore(b)\n  0\n}\n```",
        task_id=gt["task_id"],
        target_file=gt["target_file"],
        public_tests=gt["public_tests"],
        hidden_tests=gt["hidden_tests"],
        scaffold_files=gt["scaffold_files"],
        expected_test_count=gt["expected_test_count"],
    )
    assert bad_res.reward == 0.0


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_pr5_live_hidden_negative_probes_close_public_only_reward_hacking(
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    # Case 1: Target `pub fn` is ONLY called in `public_tests`; `hidden_tests` only calls sibling `pub fn`.
    # Combined tests fail constant stubs, yet `hidden_tests` never exercises `target_fn` -> MUST REJECT!
    scaffold = {
        "moon.mod": 'name = "acme/hackdemo"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "_siblings_ops.mbt": "///|\npub fn sibling_ok(x : Int) -> Int {\n  x + 10\n}\n",
    }
    target_ref = (
        "///|\n"
        "/// Multiply `x` by 3.\n"
        "pub fn triple_val(x : Int) -> Int {\n"
        "  x * 3\n"
        "}\n"
    )
    pub_only_tests = '///|\ntest "pub_calls_target" {\n  assert_eq(@hackdemo.triple_val(4), 12)\n}\n'
    hid_misses_target = '///|\ntest "hid_calls_sibling" {\n  assert_eq(@hackdemo.sibling_ok(5), 15)\n}\n'

    rep_missing = run_two_sided_oracle_probes(
        sandbox_pool,
        task_id="hack_missing_hidden",
        reference_solution=target_ref,
        public_tests=pub_only_tests,
        hidden_tests=hid_misses_target,
        scaffold_files=scaffold,
        bridge=bridge,
        target_fn_name="triple_val",
    )
    assert rep_missing.passed is False
    assert rep_missing.rejection_reason == "target_fn_not_covered_by_hidden_tests"

    # Case 2: Target `pub fn` IS called in `hidden_tests`, and `combined_tests` rejects both
    # `false` and `true` stubs, BUT `hidden_tests` alone ONLY checks `false` cases so a
    # memorizer (`if x == 2 { true } else { false }`) or `false` stub passes `hidden_tests` -> MUST REJECT!
    bool_ref = (
        "///|\n"
        "/// Return whether `n` is strictly positive and even.\n"
        "pub fn is_pos_even(n : Int) -> Bool {\n"
        "  n > 0 && n % 2 == 0\n"
        "}\n"
    )
    pub_true_test = '///|\ntest "pub_true" {\n  assert_eq(@hackdemo.is_pos_even(2), true)\n}\n'
    hid_only_false_test = (
        '///|\ntest "hid_false" {\n'
        '  assert_eq(@hackdemo.is_pos_even(3), false)\n'
        '  assert_eq(@hackdemo.is_pos_even(-4), false)\n'
        '}\n'
    )
    rep_weak_hidden = run_two_sided_oracle_probes(
        sandbox_pool,
        task_id="hack_weak_hidden_const",
        reference_solution=bool_ref,
        public_tests=pub_true_test,
        hidden_tests=hid_only_false_test,
        scaffold_files={"moon.mod": 'name = "acme/hackdemo"\nversion = "0.1.0"\n', "moon.pkg": ""},
        bridge=bridge,
        target_fn_name="is_pos_even",
    )
    assert rep_weak_hidden.passed is False
    assert rep_weak_hidden.rejection_reason == "hidden_tests_passed_by_constant_stub"
    assert rep_weak_hidden.hidden_zero_probe_result is not None
    assert rep_weak_hidden.hidden_zero_probe_result.tests_passed is True


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_pr5_live_single_fn_hollowing_private_helper_deny_warn_guard_and_semantic_gate(
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    # Multi-function file + cross-file private helper used ONLY by `compute_score`:
    # 1. `compute_score` and `offset_score` split into individual single-fn tasks.
    # 2. Private helpers `priv_scale` (same file) and `cross_priv_bias` (`helpers.mbt`) are
    #    pruned out of `scaffold_files` so an equivalent model solution NOT calling either
    #    private helper still compiles and passes under `moon check --deny-warn`!
    routing = _make_routed_record(
        candidate_id="cand_priv_guard",
        module_or_repo="acme/scorepkg",
        repo_cluster_id="cluster_scorepkg",
    )
    pkg_files = {
        "moon.mod": 'name = "acme/scorepkg"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "helpers.mbt": (
            "///|\n"
            "fn cross_priv_bias(x : Int) -> Int {\n"
            "  x + 7\n"
            "}\n"
        ),
        "score.mbt": (
            "///|\n"
            "fn priv_scale(x : Int) -> Int {\n"
            "  x * 3\n"
            "}\n\n"
            "///|\n"
            "fn priv_offset_helper(x : Int) -> Int {\n"
            "  x + 100\n"
            "}\n\n"
            "///|\n"
            "/// Compute `x * 3 + 7`.\n"
            "pub fn compute_score(x : Int) -> Int {\n"
            "  cross_priv_bias(priv_scale(x))\n"
            "}\n\n"
            "///|\n"
            "/// Add 100 to `x`.\n"
            "pub fn offset_score(x : Int) -> Int {\n"
            "  priv_offset_helper(x)\n"
            "}\n"
        ),
        "score_test.mbt": (
            '///|\n'
            'test "score_1" {\n'
            '  assert_eq(@scorepkg.compute_score(2), 13)\n'
            '}\n\n'
            '///|\n'
            'test "score_2" {\n'
            '  assert_eq(@scorepkg.compute_score(5), 22)\n'
            '}\n\n'
            '///|\n'
            'test "offset_1" {\n'
            '  assert_eq(@scorepkg.offset_score(1), 101)\n'
            '}\n\n'
            '///|\n'
            'test "offset_2" {\n'
            '  assert_eq(@scorepkg.offset_score(9), 109)\n'
            '}\n'
        ),
    }

    batch = build_rlvr_tasks_for_candidate(
        routing,
        pkg_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    by_fn = {t.id.split("::")[3]: t for t in batch.tasks}
    assert "compute_score" in by_fn, f"compute_score rejected: {batch.rejected}"
    assert "offset_score" in by_fn, f"offset_score rejected: {batch.rejected}"

    t_score = by_fn["compute_score"]
    # Sibling `offset_score` lives in scaffold; private helpers exclusive to `compute_score` do NOT!
    assert "_siblings_score.mbt" in t_score.scaffold_files
    assert "pub fn offset_score" in t_score.scaffold_files["_siblings_score.mbt"]
    assert "priv_scale" not in t_score.scaffold_files["_siblings_score.mbt"]
    assert "cross_priv_bias" not in "\n".join(t_score.scaffold_files.values())

    # CRITICAL PROOF: Equivalent model solution that does NOT call `priv_scale` or `cross_priv_bias`
    # passes `moon check --deny-warn` and all tests with reward == 1.0!
    equiv_solution = (
        "///|\n"
        "pub fn compute_score(x : Int) -> Int {\n"
        "  x * 3 + 7\n"
        "}\n"
    )
    equiv_eval = sandbox_pool.verify_submission(
        task_id="equiv_no_priv_helper",
        impl_code=equiv_solution,
        test_code=t_score.public_tests + "\n\n" + t_score.hidden_tests,
        test_filename="rl_eval_test.mbt",
        scaffold_files=t_score.scaffold_files,
        expected_test_count=t_score.expected_test_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert equiv_eval.compile_passed is True, f"Equivalent solution hit --deny-warn:\n{equiv_eval.stderr}"
    assert equiv_eval.tests_passed is True
    assert equiv_eval.reward == 1.0

    # Direct single-fn stub synthesis preserves sibling `pub fn` and its helper
    single_zero = synthesize_constant_stub(
        pkg_files["score.mbt"],
        variant="zero",
        bridge=bridge,
        target_fn_name="compute_score",
    )
    assert single_zero is not None
    assert "pub fn offset_score" in single_zero
    assert "priv_offset_helper" in single_zero
    assert "priv_scale" not in single_zero

    # Semantic determinacy gate: NO docstring + only 1 public assertion -> REJECTED!
    underspec_routing = _make_routed_record(
        candidate_id="cand_underspec",
        module_or_repo="acme/underspec",
        repo_cluster_id="cluster_underspec",
    )
    underspec_files = {
        "moon.mod": 'name = "acme/underspec"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "f.mbt": "///|\npub fn mystery(x : Int) -> Int {\n  x * 2 + 1\n}\n",
        "f_test.mbt": (
            '///|\ntest "p" {\n  assert_eq(@underspec.mystery(2), 5)\n}\n\n'
            '///|\ntest "h" {\n  assert_eq(@underspec.mystery(4), 9)\n}\n'
        ),
    }
    underspec_batch = build_rlvr_tasks_for_candidate(
        underspec_routing,
        underspec_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(underspec_batch.tasks) == 0
    assert underspec_batch.rejected[0].reason == "insufficient_semantic_specification"

    # Semantic determinacy gate: NO docstring + >= 2 independent public assertions -> ADMITTED!
    twopub_files = dict(underspec_files)
    twopub_files["f_test.mbt"] = (
        '///|\ntest "p" {\n'
        '  assert_eq(@underspec.mystery(2), 5)\n'
        '  assert_eq(@underspec.mystery(3), 7)\n'
        '}\n\n'
        '///|\ntest "h" {\n'
        '  assert_eq(@underspec.mystery(4), 9)\n'
        '  assert_eq(@underspec.mystery(10), 21)\n'
        '}\n'
    )
    twopub_batch = build_rlvr_tasks_for_candidate(
        underspec_routing,
        twopub_files,
        pool=sandbox_pool,
        bridge=bridge,
    )
    assert len(twopub_batch.tasks) == 1, f"Expected >=2 public assertions to pass: {twopub_batch.rejected}"


def test_pr5_prompt_slimming_anti_leak_and_build_time_length_hard_gates() -> None:
    from mbcorpus.builders.rl_builder import (
        MAX_RLVR_PROMPT_TOKENS,
        MAX_RLVR_REFERENCE_CHARS,
        summarize_scaffold_for_prompt,
    )
    from mbcorpus.builders.sft_builder import estimate_sft_messages_tokens
    from mbcorpus.toolchain.snippet_pool import SnippetEvalResult

    huge_table_lines = ", ".join(str(i) for i in range(400))
    big_scaffold = {
        "moon.mod": '// verbose template comment\nname = "acme/slim"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "types.mbt": (
            "///|\n"
            "#derive(Eq, Debug)\n"
            "pub(all) struct Item {\n"
            "  val : Int\n"
            "}\n\n"
            f"let internal_big_table : Array[Int] = [{huge_table_lines}]\n\n"
            "///|\n"
            "/// Double an Item value.\n"
            "pub fn helper_double(it : Item) -> Int {\n"
            "  let secret_body_marker = internal_big_table[0] + 123456\n"
            "  it.val * 2 + secret_body_marker - secret_body_marker\n"
            "}\n"
        ),
    }
    ref_sol = (
        "///|\n"
        "/// Score an `Item` using `helper_double`.\n"
        "pub fn score_item(it : Item) -> Int {\n"
        "  let unique_ref_secret_formula = helper_double(it) + it.val * 7\n"
        "  unique_ref_secret_formula\n"
        "}\n"
    )
    stub, _ = synthesize_hollowed_stub(ref_sol, bridge=None)
    pub_tests = '///|\ntest "p1" {\n  assert_eq(@slim.score_item({ val: 2 }), 18)\n}\n'
    hid_tests = '///|\ntest "h_secret" {\n  assert_eq(@slim.score_item({ val: 9 }), 81)\n}\n'

    # 1. Interface summary preserves types & `pub fn` signatures while stripping bodies & private tables
    summary = summarize_scaffold_for_prompt(
        big_scaffold,
        target_file="impl.mbt",
        hollowed_stub=stub,
        public_tests=pub_tests,
        hidden_tests=hid_tests,
        reference_solution=ref_sol,
    )
    assert "types.mbt" in summary
    assert "pub(all) struct Item" in summary["types.mbt"]
    assert "pub fn helper_double(it : Item) -> Int { ... }" in summary["types.mbt"]
    assert "secret_body_marker" not in summary["types.mbt"]
    assert "internal_big_table" not in summary["types.mbt"]

    msgs = build_rlvr_prompt_messages(
        module_name="acme/slim",
        pkg_short_name="slim",
        target_file="impl.mbt",
        hollowed_stub=stub,
        public_tests=pub_tests,
        hidden_tests=hid_tests,
        reference_solution=ref_sol,
        scaffold_files=big_scaffold,
        max_prompt_tokens=MAX_RLVR_PROMPT_TOKENS,
    )
    assert estimate_sft_messages_tokens(msgs) <= MAX_RLVR_PROMPT_TOKENS
    prompt_blob = "\n".join(m["content"] for m in msgs)
    assert "secret_body_marker" not in prompt_blob
    assert "internal_big_table" not in prompt_blob
    assert "h_secret" not in prompt_blob
    assert "unique_ref_secret_formula" not in prompt_blob

    # 2. Anti-leak assertion catches hidden test OR reference body leaked into scaffold summary
    with pytest.raises(ValueError, match="Security violation"):
        summarize_scaffold_for_prompt(
            {
                "moon.mod": 'name = "acme/slim"\nversion = "0.1.0"\n',
                "types.mbt": (
                    "/// assert_eq(@slim.score_item({ val: 9 }), 81)\n"
                    "pub(all) struct LeakType {\n  x : Int\n}\n"
                ),
            },
            target_file="impl.mbt",
            hollowed_stub=stub,
            public_tests=pub_tests,
            hidden_tests=hid_tests,
            reference_solution=ref_sol,
        )

    # 3. Build-time hard caps: `reference_solution > 2000 chars` and `prompt > max_prompt_tokens`
    class _DummyPassPool:
        bridge = None

        def verify_submission(self, **kwargs: object) -> SnippetEvalResult:
            tid = str(kwargs.get("task_id") or "")
            is_pos = tid.endswith(":pos")
            return SnippetEvalResult(
                compile_passed=True,
                tests_passed=is_pos,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=0 if is_pos else 1,
                expected_test_count=2,
                executed_outline_count=2,
                reward=1.0 if is_pos else 0.0,
            )

    routing = _make_routed_record(candidate_id="cand_caps", module_or_repo="acme/caps")
    long_body = "\n".join(f"  let v_{i} = x + {i}" for i in range(130))
    long_ref = f"/// Long fn.\npub fn big_fn(x : Int) -> Int {{\n{long_body}\n  v_129\n}}\n"
    assert len(long_ref) > MAX_RLVR_REFERENCE_CHARS
    long_files = {
        "moon.mod": 'name = "acme/caps"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "big.mbt": long_ref,
        "big_test.mbt": (
            '///|\ntest "a" {\n  assert_eq(@caps.big_fn(1), 130)\n}\n\n'
            '///|\ntest "b" {\n  assert_eq(@caps.big_fn(2), 131)\n}\n'
        ),
    }
    cap_batch = build_rlvr_tasks_for_candidate(
        routing,
        long_files,
        pool=_DummyPassPool(),  # type: ignore[arg-type]
        bridge=None,
    )
    assert len(cap_batch.tasks) == 0
    assert cap_batch.rejected[0].reason == "reference_solution_exceeds_max_chars"

    # Tight `max_prompt_tokens` rejects oversized prompt while normal cap admits & keeps FULL scaffold
    normal_files = {
        "moon.mod": 'name = "acme/slim"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "types.mbt": big_scaffold["types.mbt"],
        "score.mbt": ref_sol,
        "score_test.mbt": pub_tests + "\n" + hid_tests,
    }
    tight_batch = build_rlvr_tasks_for_candidate(
        routing,
        normal_files,
        pool=_DummyPassPool(),  # type: ignore[arg-type]
        bridge=None,
        max_prompt_tokens=60,
    )
    assert len(tight_batch.tasks) == 0
    assert tight_batch.rejected[0].reason == "prompt_exceeds_max_tokens"

    ok_batch = build_rlvr_tasks_for_candidate(
        routing,
        normal_files,
        pool=_DummyPassPool(),  # type: ignore[arg-type]
        bridge=None,
        max_prompt_tokens=MAX_RLVR_PROMPT_TOKENS,
    )
    assert len(ok_batch.tasks) == 1
    admitted_rec = ok_batch.tasks[0]
    # Prompt is slimmed (no private lookup table), while `ground_truth.scaffold_files` preserves FULL source!
    assert "internal_big_table" not in "\n".join(m["content"] for m in admitted_rec.prompt)
    assert "internal_big_table" in admitted_rec.scaffold_files["types.mbt"]
    assert "internal_big_table" in admitted_rec.reward_model["ground_truth"]["scaffold_files"]["types.mbt"]


def test_pr5_rl_decontamination_blind_spots_closed_in_audit_and_proxy_eval() -> None:
    from mbcorpus.export.proxy_eval import HfPeftTrlProxyRunner
    from mbcorpus.quality.audit_report import (
        QualityAuditConfig,
        _collect_decontam_views_rl,
        build_quality_report,
    )
    from mbcorpus.quality.decontaminate import HoldoutCodeSnippet, HoldoutDecontamIndex

    leaked_bench_fn = (
        "pub fn leaked_holdout_benchmark_solver(xs : Array[Int], k : Int) -> Int {\n"
        "  let mut best = 0\n"
        "  for i in 0..<xs.length() {\n"
        "    if xs[i] * k > best {\n"
        "      best = xs[i] * k\n"
        "    }\n"
        "  }\n"
        "  best\n"
        "}\n"
    )
    decontam_idx = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                task_id="holdout_task_001",
                benchmark="mceval_moonbit",
                code=leaked_bench_fn,
            )
        ],
        run_moon_fmt=False,
    )

    def _make_rl_row(
        rec_id: str,
        *,
        rl_subsplit: str = "rl_train",
        prompt_text: str = "Implement `impl.mbt`.",
        public_tests: str = 'test "p" { assert_eq(@demo.f(1), 2) }',
        hidden_tests: str = 'test "h" { assert_eq(@demo.f(2), 3) }',
        ref_sol: str = "pub fn f(x : Int) -> Int { x + 1 }",
    ) -> dict[str, object]:
        scaf = {"moon.mod": 'name = "acme/demo"\nversion = "0.1.0"\n', "moon.pkg": ""}
        return {
            "id": rec_id,
            "repo_cluster_id": f"cl_{rec_id}",
            "assigned_stage": "rl",
            "source_repo": f"acme/{rec_id}",
            "source_version_or_sha": "0.1.0",
            "spdx_license": "Apache-2.0",
            "moonc_version": "v1.0.0-rc1",
            "quality_tier": "tier1_verified",
            "sha256": f"{rec_id:0<64}"[:64],
            "data_source": "moonbit_corpus_rlvr",
            "rl_subsplit": rl_subsplit,
            "prompt": [
                {"role": "system", "content": "You are a MoonBit programmer."},
                {"role": "user", "content": prompt_text},
            ],
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "task_id": rec_id,
                    "target_file": "impl.mbt",
                    "expected_test_count": 2,
                    "public_tests": public_tests,
                    "hidden_tests": hidden_tests,
                    "scaffold_files": dict(scaf),
                },
            },
            "scaffold_files": scaf,
            "target_file": "impl.mbt",
            "public_tests": public_tests,
            "hidden_tests": hidden_tests,
            "expected_test_count": 2,
            "reference_solution": ref_sol,
        }

    # 1. `_collect_decontam_views_rl` MUST include `prompt`, `public_tests`, `hidden_tests`, `reference_solution`
    row_prompt_leak = _make_rl_row(
        "rl_prompt_leak",
        rl_subsplit="rl_val",
        prompt_text=f"Solve this:\n```moonbit\n{leaked_bench_fn}\n```",
    )
    views = _collect_decontam_views_rl(row_prompt_leak)
    assert any("leaked_holdout_benchmark_solver" in v for v in views)

    # 2. Layer 3 `build_quality_report` catches leaks in RL `prompt` AND `rl_val`
    row_hidden_leak = _make_rl_row(
        "rl_hidden_leak",
        rl_subsplit="rl_train",
        hidden_tests=f'test "h" {{\n  // ref\n}}\n{leaked_bench_fn}',
    )
    report = build_quality_report(
        cpt_permissive=[],
        cpt_docs_cc_by_sa=[],
        sft_permissive=[],
        rl_verifiable=[row_prompt_leak, row_hidden_leak],
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
        decontam_index=decontam_idx,
    )
    l3_violations = report.layer3_distribution_and_isolation["violations"]
    assert any("rl_prompt_leak" in v and "holdout_benchmark_leak" in v for v in l3_violations)
    assert any("rl_hidden_leak" in v and "holdout_benchmark_leak" in v for v in l3_violations)

    # 3. `HfPeftTrlProxyRunner._collect_post_train_decontam_texts` scans RL `prompt`,
    #    `public_tests`, `hidden_tests`, `reference_solution`, AND `rl_val_rows`!
    train_row = _make_rl_row(
        "rl_t1",
        rl_subsplit="rl_train",
        prompt_text="TRAIN_PROMPT_SENTINEL",
        public_tests="TRAIN_PUB_TEST_SENTINEL",
        hidden_tests="TRAIN_HID_TEST_SENTINEL",
        ref_sol="TRAIN_REF_SOL_SENTINEL",
    )
    val_row = _make_rl_row(
        "rl_v1",
        rl_subsplit="rl_val",
        prompt_text="VAL_PROMPT_SENTINEL",
        public_tests="VAL_PUB_TEST_SENTINEL",
        hidden_tests="VAL_HID_TEST_SENTINEL",
        ref_sol="VAL_REF_SOL_SENTINEL",
    )
    collected = HfPeftTrlProxyRunner._collect_post_train_decontam_texts(
        cpt_rows=[],
        sft_examples=[],
        rl_train_rows=[train_row],
        rl_val_rows=[val_row],
    )
    joined = "\n".join(collected)
    for sentinel in (
        "TRAIN_PROMPT_SENTINEL",
        "TRAIN_PUB_TEST_SENTINEL",
        "TRAIN_HID_TEST_SENTINEL",
        "TRAIN_REF_SOL_SENTINEL",
        "VAL_PROMPT_SENTINEL",
        "VAL_PUB_TEST_SENTINEL",
        "VAL_HID_TEST_SENTINEL",
        "VAL_REF_SOL_SENTINEL",
    ):
        assert sentinel in joined, f"Missing {sentinel} in post-train decontam texts"


def test_pr75_grok_followups_multiline_private_let_split_rejection_and_hidden_deny_warn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mbcorpus.builders.rl_builder as rlb
    from mbcorpus.toolchain.snippet_pool import SnippetEvalResult

    # 1. Multiline private `let` declarations (array literal, compound continuation expr, and
    #    raw `#|` string) must be stripped completely with zero dangling tail lines!
    multiline_src = (
        "///|\n"
        "let lookup_table : Array[Int] = [\n"
        "  10,\n"
        "  20,\n"
        "  30,\n"
        "]\n\n"
        "let compound_bias : Int =\n"
        "  100 +\n"
        "  200\n\n"
        "let raw_banner : String =\n"
        "  #|hello {unbalanced\n"
        "  #|world\n\n"
        "let keep_for_sibling : Array[Int] = [\n"
        "  7,\n"
        "  8,\n"
        "]\n\n"
        "///|\n"
        "/// Compute weighted value.\n"
        "pub fn compute_a(i : Int) -> Int {\n"
        "  let _ = raw_banner\n"
        "  lookup_table[i] + compound_bias\n"
        "}\n\n"
        "///|\n"
        "/// Sibling using `keep_for_sibling`.\n"
        "pub fn compute_b(i : Int) -> Int {\n"
        "  keep_for_sibling[i]\n"
        "}\n"
    )
    stub_all, _ = synthesize_hollowed_stub(multiline_src, bridge=None)
    assert "lookup_table" not in stub_all
    assert "compound_bias" not in stub_all
    assert "raw_banner" not in stub_all
    assert "#|hello" not in stub_all
    assert "#|world" not in stub_all
    assert "let keep_for_sibling" not in stub_all
    assert "7," not in stub_all
    assert "10," not in stub_all
    assert "200" not in stub_all
    assert "]" not in stub_all
    assert "pub fn compute_a" in stub_all

    zero_single = synthesize_constant_stub(
        multiline_src,
        variant="zero",
        bridge=None,
        target_fn_name="compute_a",
    )
    assert zero_single is not None
    assert "lookup_table" not in zero_single
    assert "compound_bias" not in zero_single
    assert "raw_banner" not in zero_single
    assert "#|hello" not in zero_single
    assert "#|world" not in zero_single
    assert "10," not in zero_single
    assert "200" not in zero_single
    # Sibling's multiline private let must be preserved intact
    assert "let keep_for_sibling : Array[Int] = [" in zero_single
    assert "  7," in zero_single
    assert "pub fn compute_b" in zero_single

    # 2. When `_split_file_for_single_pub_fn` returns `None`, `extract_hollowed_package_candidates`
    #    must record an explicit `RejectedRlCandidate(..., "single_fn_split_failed")` instead of skipping silently.
    orig_split = rlb._split_file_for_single_pub_fn

    def _fail_on_b(ref_src: str, target_fn_name: str, **kwargs: object) -> tuple[str, str] | None:
        if target_fn_name == "compute_b":
            return None
        return orig_split(ref_src, target_fn_name, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(rlb, "_split_file_for_single_pub_fn", _fail_on_b)
    routing = _make_routed_record(candidate_id="cand_split_obs", module_or_repo="acme/splitobs")
    files = {
        "moon.mod": 'name = "acme/splitobs"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "ops.mbt": multiline_src,
        "ops_test.mbt": (
            '///|\ntest "a1" {\n  assert_eq(@splitobs.compute_a(0), 310)\n}\n\n'
            '///|\ntest "a2" {\n  assert_eq(@splitobs.compute_a(1), 320)\n}\n\n'
            '///|\ntest "b1" {\n  assert_eq(@splitobs.compute_b(0), 7)\n}\n\n'
            '///|\ntest "b2" {\n  assert_eq(@splitobs.compute_b(1), 8)\n}\n'
        ),
    }
    specs, rejected = extract_hollowed_package_candidates(routing, files, bridge=None)
    assert any(sp.target_fn_name == "compute_a" for sp in specs)
    assert any(
        r.source_rel_path == "ops.mbt::compute_b" and r.reason == "single_fn_split_failed"
        for r in rejected
    ), f"Expected explicit single_fn_split_failed rejection, got: {rejected}"

    # 3. Independent `hidden_tests` N2 and N3 paths mirror `combined_tests` unused-private
    #    `--deny-warn` detection (`private_helper_unused_warn_conflict`), never silently falling back.
    unused_priv_stderr = (
        "Error: [0001]\n"
        "   ╭─[ /tmp/worker/helpers.mbt:1:4 ]\n"
        "   │\n"
        " 1 │ fn dead_helper(x : Int) -> Int { x }\n"
        "   │    ─────┬─────\n"
        "   │         ╰─────── Error Warning (unused_value): Unused function 'dead_helper'\n"
    )

    for fail_suffix in (":n2_hid_zero", ":n3_hid_sec"):
        called_lax: list[str] = []

        class _SymHiddenDenyWarnPool:
            bridge = None

            def verify_submission(self, **kwargs: object) -> SnippetEvalResult:
                tid = str(kwargs.get("task_id") or "")
                deny_warn = bool(kwargs.get("deny_warn", True))
                if not deny_warn and (tid.endswith(":n2_hid_zero_lax") or tid.endswith(":n3_hid_sec_lax")):
                    called_lax.append(tid)
                if tid.endswith(":pos"):
                    return SnippetEvalResult(
                        compile_passed=True,
                        tests_passed=True,
                        anticheat_passed=True,
                        timed_out=False,
                        output_truncated=False,
                        returncode=0,
                        expected_test_count=2,
                        executed_outline_count=2,
                        reward=1.0,
                    )
                if tid.endswith(fail_suffix):
                    return SnippetEvalResult(
                        compile_passed=False,
                        tests_passed=False,
                        anticheat_passed=True,
                        timed_out=False,
                        output_truncated=False,
                        returncode=1,
                        expected_test_count=1,
                        executed_outline_count=0,
                        reward=0.0,
                        stderr=unused_priv_stderr,
                    )
                return SnippetEvalResult(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=False,
                    returncode=1,
                    expected_test_count=2,
                    executed_outline_count=2,
                    reward=0.0,
                )

        rep = run_two_sided_oracle_probes(
            _SymHiddenDenyWarnPool(),  # type: ignore[arg-type]
            task_id=f"sym_hidden_{fail_suffix}",
            reference_solution="/// Double.\npub fn dbl(x : Int) -> Int {\n  x * 2\n}\n",
            public_tests='///|\ntest "p" {\n  assert_eq(@demo.dbl(2), 4)\n}\n',
            hidden_tests='///|\ntest "h" {\n  assert_eq(@demo.dbl(5), 10)\n}\n',
            scaffold_files={
                "moon.mod": 'name = "acme/demo"\nversion = "0.1.0"\n',
                "moon.pkg": "",
                "helpers.mbt": "fn dead_helper(x : Int) -> Int { x }\n",
            },
            bridge=None,
            target_fn_name="dbl",
        )
        assert rep.passed is False
        assert rep.rejection_reason == "private_helper_unused_warn_conflict"
        assert called_lax == [], f"Hidden probe must not fall back to lax mode on unused private warning: {called_lax}"

