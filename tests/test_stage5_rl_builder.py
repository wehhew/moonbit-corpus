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

    # Candidate 2: Single `test` block with 3 assertions (tests assertion-level splitting!)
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
        b"\xef\xbb\xbf///|\r\npub fn gcd(a : Int, b : Int) -> Int {\r\n"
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

