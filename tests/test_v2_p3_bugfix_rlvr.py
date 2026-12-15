"""Unit and real-Wasm end-to-end tests for v2.0 P3: SWE-smith Bug-Fix RLVR + perf opts."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mbcorpus.builders.rl_builder import (
    RLVR_BUGFIX_DATA_SOURCE,
    RLVR_DATA_SOURCE,
    HollowedPackageSpec,
    RlvrTaskRecord,
    _assert_no_bugfix_prompt_leakage,
    _extract_sanitized_public_failure_summary,
    _sanitize_rl_moon_mod,
    build_bugfix_task_from_failed_candidate,
    build_rlvr_bugfix_prompt_messages,
    build_rlvr_bugfix_tasks_for_candidate,
    build_rlvr_tasks_for_candidate,
    compose_two_logic_bugs,
    extract_hollowed_package_candidates,
    run_two_sided_bugfix_oracle_probes,
    run_two_sided_oracle_probes,
)
from mbcorpus.export.hf_exporter import coerce_rl_record_for_hf
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.quality.audit_report import build_quality_report
from mbcorpus.rl_verifier.reward_server import RewardVerifierConfig, RlvrRewardVerifier, compute_score
from mbcorpus.toolchain.mooncakes_deps import (
    audit_dep_dir_hooks_and_extern_c,
    find_cached_dep_dir,
)
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool


_RICH_PKG_FILES: dict[str, str] = {
    "moon.mod": 'name = "demo/bugfix"\nversion = "0.1.0"\n',
    "moon.pkg": "",
    "score.mbt": (
        "///|\n"
        "/// Compute a bounded score from an array of integers.\n"
        "pub fn bounded_score(xs : Array[Int], limit : Int, bonus : Bool) -> Int {\n"
        "  let mut acc = 0\n"
        "  let mut active = true\n"
        "  for x in xs {\n"
        "    if x < limit && active {\n"
        "      acc = acc + x\n"
        "    } else {\n"
        "      active = false\n"
        "      break\n"
        "    }\n"
        "  }\n"
        "  if bonus {\n"
        "    acc + 5\n"
        "  } else {\n"
        "    acc\n"
        "  }\n"
        "}\n"
    ),
    "score_test.mbt": (
        'test "pub_basic_bonus" {\n'
        "  assert_eq(@bugfix.bounded_score([2, 3, 4], 10, true), 14)\n"
        "  assert_eq(@bugfix.bounded_score([2, 10, 4], 10, false), 2)\n"
        "}\n\n"
        'test "pub_empty_and_zero" {\n'
        "  assert_eq(@bugfix.bounded_score([], 5, false), 0)\n"
        "  assert_eq(@bugfix.bounded_score([1, 2], 5, false), 3)\n"
        "}\n\n"
        'test "hid_secret_boundary_alpha" {\n'
        "  assert_eq(@bugfix.bounded_score([4, 5, 6], 5, true), 9)\n"
        "  assert_eq(@bugfix.bounded_score([1, 2, 3], 4, false), 6)\n"
        "}\n\n"
        'test "hid_secret_stop_beta" {\n'
        "  assert_eq(@bugfix.bounded_score([3, 7, 1], 7, true), 8)\n"
        "  assert_eq(@bugfix.bounded_score([9, 1], 5, false), 0)\n"
        "}\n"
    ),
}


def _make_routing(
    *,
    candidate_id: str = "demo/bugfix",
    cluster_id: str = "cluster_p3_demo",
    rl_subsplit: str = "rl_train",
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "repo_cluster_id": cluster_id,
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "license_status": "permissive",
        "stage_lock": "auto",
        "rl_subsplit": rl_subsplit,
        "source_repo": f"https://github.com/{candidate_id}",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "quality_tier": "tier1_verified",
    }


@pytest.fixture(scope="module")
def live_bridge() -> MbtCoreBridge:
    return MbtCoreBridge()


@pytest.fixture(scope="module")
def live_pool(tmp_path_factory: pytest.TempPathFactory, live_bridge: MbtCoreBridge) -> SnippetSandboxPool:
    pool = SnippetSandboxPool(
        tmp_path_factory.mktemp("p3_pool"),
        pool_size=1,
        bridge=live_bridge,
        test_timeout_sec=30.0,
    )
    yield pool


def test_mbt_core_mutate_logic_bug_all_categories_and_compose_two(
    live_bridge: MbtCoreBridge,
) -> None:
    src = _RICH_PKG_FILES["score.mbt"]
    seen_kinds: set[str] = set()
    for seed in range(16):
        res = live_bridge.mutate_logic_bug(src, seed=seed)
        assert res is not None
        assert res["mutated_source"] != src
        assert "#cfg" not in res["mutated_source"]
        assert "abort(" not in res["mutated_source"]
        assert "assert_eq!(" not in res["mutated_source"]
        assert "pub fn bounded_score(xs : Array[Int], limit : Int, bonus : Bool) -> Int {" in res["mutated_source"]
        seen_kinds.add(res["mutation_kind"])

    expected_cats = {
        "comparison_boundary_flip",
        "boolean_op_flip",
        "bool_literal_flip",
        "arithmetic_sign_flip",
        "int_literal_off_by_one",
        "loop_control_flip",
        "cond_negate",
    }
    assert expected_cats.issubset(seen_kinds)

    comp = compose_two_logic_bugs(src, bridge=live_bridge, seed=0)
    assert comp is not None
    assert comp.num_bugs == 2
    assert comp.mutation_kind.startswith("composite_2bug:")
    assert comp.buggy_code != src
    assert len(comp.mutated_lines) == 2
    assert comp.mutated_lines[0] != comp.mutated_lines[1]


def test_real_wasm_bugfix_two_sided_oracle_coexistence_and_audit(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
    live_pool: SnippetSandboxPool,
) -> None:
    routing = _make_routing(candidate_id="demo/bugfix", cluster_id="cluster_p3_coexist", rl_subsplit="rl_train")
    mutations: dict[str, str] = {}
    batch = build_rlvr_tasks_for_candidate(
        routing,
        _RICH_PKG_FILES,
        pool=live_pool,
        bridge=live_bridge,
        max_tasks_per_candidate=2,
        enable_bugfix_tasks=True,
        max_bugfix_tasks_per_candidate=2,
        enable_two_bug_composition=True,
        out_bugfix_mutations=mutations,
    )

    impl_tasks = [t for t in batch.tasks if t.data_source == RLVR_DATA_SOURCE]
    bf_tasks = [t for t in batch.tasks if t.data_source == RLVR_BUGFIX_DATA_SOURCE]
    assert len(impl_tasks) >= 1
    assert len(bf_tasks) >= 1

    # Redline 3: distinct sha256 and id even for the exact same function
    all_shas = [t.sha256 for t in batch.tasks]
    all_ids = [t.id for t in batch.tasks]
    assert len(all_shas) == len(set(all_shas))
    assert len(all_ids) == len(set(all_ids))

    # Static QA Layer 1-4 audit must pass with 0 violations and 0 duplicate_sha256
    report = build_quality_report(rl_verifiable=batch.tasks)
    assert report.passed_static_gates is True
    assert report.violations == ()
    assert report.layer1_toolchain_truth["rl_verifiable"]["bugfix_task_count"] == len(bf_tasks)
    assert (
        report.layer3_distribution_and_isolation["dedup_and_isolation"]["exact_sha256_duplicates_by_config"]["rl_verifiable"]
        == 0
    )

    # Zero scorer changes: RlvrRewardVerifier scores reference==1.0 and buggy==0.0 under empty `{}` Wasm policy
    verifier = RlvrRewardVerifier(
        RewardVerifierConfig(pool_dir=tmp_path / "verifier_pool", pool_size=1),
        bridge=live_bridge,
    )
    for bf in bf_tasks:
        user_msg = bf.prompt[1]["content"]
        assert "hid_secret_boundary_alpha" not in user_msg
        assert "hid_secret_stop_beta" not in user_msg
        assert bf.reference_solution.strip() not in user_msg

        # Extract the buggy implementation from the prompt and verify reward == 0.0
        marker = "### Buggy Implementation (`impl.mbt`)\n```moonbit\n"
        assert marker in user_msg
        buggy_block = user_msg.split(marker, 1)[1].split("\n```", 1)[0]

        gt = bf.reward_model["ground_truth"]
        score_ref = compute_score(
            data_source=bf.data_source,
            solution_str=f"```moonbit\n{bf.reference_solution}\n```",
            ground_truth=gt,
            verifier=verifier,
        )
        score_buggy = compute_score(
            data_source=bf.data_source,
            solution_str=f"```moonbit\n{buggy_block}\n```",
            ground_truth=gt,
            verifier=verifier,
        )
        assert score_ref == 1.0
        assert score_buggy == 0.0


def test_redline1_rl_val_strictly_forbids_bugfix_everywhere(
    live_bridge: MbtCoreBridge,
    live_pool: SnippetSandboxPool,
) -> None:
    val_routing = _make_routing(candidate_id="demo/bugfix_val", cluster_id="cluster_p3_val", rl_subsplit="rl_val")

    # 1. Standalone bugfix builder returns 0 tasks on rl_val
    bf_only = build_rlvr_bugfix_tasks_for_candidate(
        val_routing,
        _RICH_PKG_FILES,
        pool=live_pool,
        bridge=live_bridge,
        max_bugfix_tasks_per_candidate=3,
    )
    assert len(bf_only.tasks) == 0

    # 2. Combined builder with enable_bugfix_tasks=True produces ONLY implement tasks on rl_val
    combined = build_rlvr_tasks_for_candidate(
        val_routing,
        _RICH_PKG_FILES,
        pool=live_pool,
        bridge=live_bridge,
        max_tasks_per_candidate=2,
        enable_bugfix_tasks=True,
        max_bugfix_tasks_per_candidate=3,
    )
    assert len(combined.tasks) >= 1
    assert all(t.data_source == RLVR_DATA_SOURCE for t in combined.tasks)

    # 3. On-policy hook rejects rl_val explicitly
    specs, _ = extract_hollowed_package_candidates(val_routing, _RICH_PKG_FILES, bridge=live_bridge)
    assert specs
    rec, rej = build_bugfix_task_from_failed_candidate(
        specs[0],
        specs[0].reference_solution.replace("x < limit", "x <= limit"),
        routing=val_routing,
        pool=live_pool,
        bridge=live_bridge,
    )
    assert rec is None
    assert rej is not None
    assert rej.reason == "bugfix_forbidden_in_rl_val"

    # 4. RlvrTaskRecord.validate(), audit_report, and hf_exporter all reject forced rl_val bugfix
    sample_impl = combined.tasks[0]
    bad_rec = replace(sample_impl, data_source=RLVR_BUGFIX_DATA_SOURCE)
    with pytest.raises(ValueError, match="rl_val"):
        bad_rec.validate()

    bad_dict = dict(sample_impl.to_dict())
    bad_dict["data_source"] = RLVR_BUGFIX_DATA_SOURCE
    audit_rep = build_quality_report(rl_verifiable=[bad_dict])
    assert audit_rep.passed_static_gates is False
    assert any("bugfix_task_in_rl_val" in v for v in audit_rep.violations)

    with pytest.raises(ValueError, match="rl_train"):
        coerce_rl_record_for_hf(bad_dict)


def test_bugfix_zero_leak_failure_excerpt_and_prompt_guard(live_bridge: MbtCoreBridge) -> None:
    ref = _RICH_PKG_FILES["score.mbt"]
    buggy = ref.replace("x < limit", "x <= limit")
    pub_tests = 'test "pub_one" {\n  assert_eq(@bugfix.bounded_score([2, 3], 10, false), 5)\n}\n'
    hid_tests = (
        'test "hid_unique_oracle_name" {\n'
        "  assert_eq(@bugfix.bounded_score([4, 5, 6], 5, true), 9)\n"
        "}\n"
    )

    # Path scrubbing + hidden title/line scrubbing in public failure summary
    raw_stderr = (
        r"FAILED F:\secret\wdir\rl_eval_test.mbt:2 test pub_one failed: expect 5 got 10"
        "\n"
        "should never keep hid_unique_oracle_name in excerpt\n"
        "assert_eq(@bugfix.bounded_score([4, 5, 6], 5, true), 9)\n"
    )
    summary = _extract_sanitized_public_failure_summary(
        public_stdout="",
        public_stderr=raw_stderr,
        hidden_tests=hid_tests,
        public_tests=pub_tests,
    )
    assert "<sandbox>" in summary
    assert r"F:\secret" not in summary
    assert "hid_unique_oracle_name" not in summary
    assert "[4, 5, 6]" not in summary

    # Clean prompt succeeds
    msgs = build_rlvr_bugfix_prompt_messages(
        module_name="demo/bugfix",
        pkg_short_name="bugfix",
        target_file="impl.mbt",
        buggy_code=buggy,
        public_tests=pub_tests,
        hidden_tests=hid_tests,
        reference_solution=ref,
        scaffold_files={"moon.mod": _RICH_PKG_FILES["moon.mod"]},
        public_failure_summary=summary,
        bridge=live_bridge,
    )
    assert len(msgs) == 2

    # Leakage checks catch hidden title, verbatim reference, #cfg, and legacy bang
    with pytest.raises(ValueError, match="hidden test title"):
        _assert_no_bugfix_prompt_leakage(
            f"{buggy}\nhid_unique_oracle_name\n",
            buggy_code=buggy,
            reference_solution=ref,
            public_tests=pub_tests,
            hidden_tests=hid_tests,
            bridge=live_bridge,
        )
    with pytest.raises(ValueError, match="reference_solution"):
        _assert_no_bugfix_prompt_leakage(
            f"{buggy}\n{ref}\n",
            buggy_code=buggy,
            reference_solution=ref,
            public_tests=pub_tests,
            hidden_tests=hid_tests,
            bridge=live_bridge,
        )
    with pytest.raises(ValueError, match="#cfg"):
        _assert_no_bugfix_prompt_leakage(
            f'#cfg(target="wasm")\n{buggy}\n',
            buggy_code=buggy,
            reference_solution=ref,
            public_tests=pub_tests,
            hidden_tests=hid_tests,
            bridge=live_bridge,
        )
    with pytest.raises(ValueError, match="legacy bang"):
        _assert_no_bugfix_prompt_leakage(
            f"{buggy}\nassert_eq!(1, 1)\n",
            buggy_code=buggy,
            reference_solution=ref,
            public_tests=pub_tests,
            hidden_tests=hid_tests,
            bridge=live_bridge,
        )


def test_self_rewrite_hook_and_constant_stub_rejection_rescue(
    live_bridge: MbtCoreBridge,
    live_pool: SnippetSandboxPool,
) -> None:
    # 1. On-policy self-rewrite hook rejects:
    #    (a) buggy code that fails ONLY public_tests while passing hidden_tests
    #    (b) buggy code with abort()
    #    (c) buggy code with syntax error
    #    and accepts genuine two-sided failing logic bug.
    routing = _make_routing(candidate_id="demo/hook", cluster_id="cluster_p3_hook", rl_subsplit="rl_train")
    specs, _ = extract_hollowed_package_candidates(routing, _RICH_PKG_FILES, bridge=live_bridge)
    assert specs
    hspec = specs[0]

    # Fails anticheat (abort)
    rec_abort, rej_abort = build_bugfix_task_from_failed_candidate(
        hspec,
        'pub fn bounded_score(xs : Array[Int], limit : Int, bonus : Bool) -> Int { ignore(xs); ignore(limit); ignore(bonus); abort("x") }\n',
        routing=routing,
        pool=live_pool,
        bridge=live_bridge,
    )
    assert rec_abort is None and rej_abort is not None
    assert "anticheat" in rej_abort.reason

    # Fails compile (syntax/type error)
    rec_syn, rej_syn = build_bugfix_task_from_failed_candidate(
        hspec,
        "pub fn bounded_score(xs : Array[Int], limit : Int, bonus : Bool) -> Int { \"wrong_type\" }\n",
        routing=routing,
        pool=live_pool,
        bridge=live_bridge,
    )
    assert rec_syn is None and rej_syn is not None
    assert "buggy_compile_failed" in rej_syn.reason

    # Valid logic bug (arithmetic sign flip: acc - x instead of acc + x) fails BOTH public and hidden
    good_buggy = hspec.reference_solution.replace("acc = acc + x", "acc = acc - x")
    rec_ok, rej_ok = build_bugfix_task_from_failed_candidate(
        hspec,
        good_buggy,
        routing=routing,
        pool=live_pool,
        bridge=live_bridge,
        mutation_category="lm_rewrite_sign_error",
    )
    assert rej_ok is None and rec_ok is not None
    assert rec_ok.data_source == RLVR_BUGFIX_DATA_SOURCE

    # 2. Constant-stub rejection rescue:
    #    A function whose public+hidden tests all expect `0` on one side or returns a constant-stub-weak
    #    type (e.g. a Bool fn where tests check `true` on one split so constant stub `true` passes hidden_tests,
    #    triggering `hidden_tests_passed_by_constant_stub`, yet flipping the logic bug fails BOTH splits!).
    rescue_files: dict[str, str] = {
        "moon.mod": 'name = "demo/rescue"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "pred.mbt": (
            "///|\n"
            "/// Check whether a positive value lies strictly inside (lo, hi).\n"
            "pub fn in_open_range(x : Int, lo : Int, hi : Int) -> Bool {\n"
            "  if x > lo && x < hi {\n"
            "    true\n"
            "  } else {\n"
            "    false\n"
            "  }\n"
            "}\n"
        ),
        "pred_test.mbt": (
            'test "pub_mixed" {\n'
            "  assert_eq(@rescue.in_open_range(5, 1, 10), true)\n"
            "  assert_eq(@rescue.in_open_range(1, 1, 10), false)\n"
            "}\n\n"
            'test "hid_all_true_weak_for_const_stub" {\n'
            "  assert_eq(@rescue.in_open_range(3, 1, 10), true)\n"
            "  assert_eq(@rescue.in_open_range(7, 2, 9), true)\n"
            "}\n"
        ),
    }
    rescue_routing = _make_routing(candidate_id="demo/rescue", cluster_id="cluster_p3_rescue", rl_subsplit="rl_train")
    # Without bugfix: rejected by hidden_tests_passed_by_constant_stub (since secondary stub `true` passes hidden_tests!)
    no_bf = build_rlvr_tasks_for_candidate(
        rescue_routing,
        rescue_files,
        pool=live_pool,
        bridge=live_bridge,
        enable_bugfix_tasks=False,
    )
    assert len(no_bf.tasks) == 0
    assert any(
        r.reason in {"hidden_tests_passed_by_constant_stub", "weak_tests_passed_by_constant_stub"}
        for r in no_bf.rejected
    )

    # With enable_bugfix_tasks=True: rescued into a verified Bug-Fix task (e.g. `cond` / `&&` / `<` flip fails both!)
    with_bf = build_rlvr_tasks_for_candidate(
        rescue_routing,
        rescue_files,
        pool=live_pool,
        bridge=live_bridge,
        enable_bugfix_tasks=True,
        max_bugfix_tasks_per_candidate=2,
    )
    assert len(with_bf.tasks) >= 1
    assert all(t.data_source == RLVR_BUGFIX_DATA_SOURCE for t in with_bf.tasks)

    # Verify the rescued task directly through two-sided bugfix probe
    probe_chk = run_two_sided_bugfix_oracle_probes(
        live_pool,
        task_id="rescue_direct",
        reference_solution=rescue_files["pred.mbt"],
        buggy_code=rescue_files["pred.mbt"].replace("x > lo && x < hi", "x >= lo && x < hi"),
        public_tests='test "p1" {\n  assert_eq(@rescue.in_open_range(1, 1, 10), false)\n}\n',
        hidden_tests='test "h1" {\n  assert_eq(@rescue.in_open_range(3, 1, 10), true)\n}\n',
        scaffold_files={"moon.mod": rescue_files["moon.mod"], "moon.pkg": ""},
        bridge=live_bridge,
    )
    # `x >= lo` still passes hidden_tests (`3 >= 1 && 3 < 10 == true`), so probe MUST reject it!
    assert probe_chk.passed is False
    assert probe_chk.rejection_reason == "buggy_passed_hidden_tests"


def test_mooncakes_deps_scandir_fast_lookup_and_batched_bridge_audit(tmp_path: Path) -> None:
    # 1. Layout-2 flat cache with many unrelated folders + multiple semver versions + case-insensitive fallback
    cache = tmp_path / "mooncakes_flat"
    cache.mkdir()
    for i in range(40):
        (cache / f"other__pkg{i}__0.1.0").mkdir()
    v1 = cache / "moonbitlang__x__0.4.12"
    v2 = cache / "moonbitlang__x__0.4.41"
    v1.mkdir()
    v2.mkdir()
    (v1 / "moon.mod").write_text('name = "moonbitlang/x"\nversion = "0.4.12"\n', encoding="utf-8")
    (v2 / "moon.mod").write_text('name = "moonbitlang/x"\nversion = "0.4.41"\n', encoding="utf-8")

    found_latest = find_cached_dep_dir(cache, "moonbitlang/x")
    assert found_latest == v2.resolve()
    found_exact = find_cached_dep_dir(cache, "moonbitlang/x", "0.4.12")
    assert found_exact == v1.resolve()
    assert find_cached_dep_dir(cache, "nonexistent/pkg") is None

    # 2. audit_dep_dir_hooks_and_extern_c batches all moon.mod / moon.pkg checks in ONE execute_batch call
    dep_dir = tmp_path / "dep_multi_pkg"
    (dep_dir / "sub1").mkdir(parents=True)
    (dep_dir / "sub2").mkdir(parents=True)
    (dep_dir / "moon.mod").write_text('name = "acme/multi"\nversion = "0.1.0"\n', encoding="utf-8")
    (dep_dir / "moon.pkg").write_text("", encoding="utf-8")
    (dep_dir / "sub1" / "moon.pkg").write_text("", encoding="utf-8")
    (dep_dir / "sub2" / "moon.pkg").write_text("", encoding="utf-8")
    (dep_dir / "sub1" / "a.mbt").write_text("pub fn f() -> Int { 1 }\n", encoding="utf-8")

    class _SpyBatchBridge:
        def __init__(self) -> None:
            self.batch_calls: list[list[dict[str, Any]]] = []

        def execute_batch(self, requests: list[dict[str, Any]], timeout_sec: float = 30.0) -> list[dict[str, Any]]:
            _ = timeout_sec
            self.batch_calls.append(list(requests))
            return [
                {"id": r["id"], "ok": True, "result": {"has_dangerous_hooks": False, "dangerous_reasons": []}}
                for r in requests
            ]

    spy = _SpyBatchBridge()
    has_hooks, any_ext, sub_map, reason = audit_dep_dir_hooks_and_extern_c(
        dep_dir,
        "acme/multi",
        bridge=spy,  # type: ignore[arg-type]
    )
    assert has_hooks is False
    assert any_ext is False
    assert reason == ""
    assert sub_map.get("acme/multi/sub1") is False
    assert len(spy.batch_calls) == 1
    assert len(spy.batch_calls[0]) == 4
    ops = [r["op"] for r in spy.batch_calls[0]]
    assert ops.count("inspect_mod") == 1
    assert ops.count("inspect_pkg") == 3


def test_config_guard_multiline_moon_mod_sanitize_and_probe_alignment(
    live_bridge: MbtCoreBridge,
    live_pool: SnippetSandboxPool,
) -> None:
    warc_like_mod = (
        'name = "XinOrigin/codec"\n'
        'version = "0.8.3"\n'
        'source = "src"\n'
        'preferred_target = "wasm-gc"\n'
        'supported_targets = [ "wasm", "wasm-gc", "js", "native" ]\n'
        'readme = "README.mbt.md"\n'
        'repository = "https://github.com/XinOrigin/moon-warc"\n'
        'license = "Apache-2.0"\n'
        "keywords = [\n"
        '  "warc",\n'
        '  "zip",\n'
        "]\n"
        'description = "Pure-MoonBit WARC codec"\n'
        "import {\n"
        '  "moonbitlang/x@0.4.41",\n'
        "}\n"
    )
    rep = live_bridge.inspect_mod("moon.mod", warc_like_mod)
    assert rep["has_dangerous_hooks"] is False
    assert rep["parse_errors"] == []
    assert rep["supported_targets"] == "wasm,wasm-gc,js,native"

    # Malformed non-string element in supported_targets must still emit parse_errors
    bad_mod = 'name = "demo/bad"\nsupported_targets = [ "wasm", 123 ]\n'
    bad_rep = live_bridge.inspect_mod("moon.mod", bad_mod)
    assert len(bad_rep["parse_errors"]) > 0

    # `_sanitize_rl_moon_mod` strips non-compilation metadata (including legacy homepage)
    sanitized = _sanitize_rl_moon_mod(warc_like_mod + 'homepage = "https://example.com"\n')
    sanitized_rep = live_bridge.inspect_mod("moon.mod", sanitized)
    assert sanitized_rep["parse_errors"] == []
    assert 'name = "XinOrigin/codec"' in sanitized
    assert 'version = "0.8.3"' in sanitized
    assert 'source = "src"' in sanitized
    assert 'preferred_target = "wasm-gc"' in sanitized
    assert '"moonbitlang/x@0.4.41"' in sanitized
    for stripped_key in (
        "supported_targets",
        "keywords",
        "description",
        "readme",
        "homepage",
        "repository",
    ):
        assert stripped_key not in sanitized

    # Stage 5 oracle probes align with RlvrRewardVerifier by rejecting malformed moon.mod upfront
    impl_probe = run_two_sided_oracle_probes(
        live_pool,
        task_id="bad_mod_impl",
        reference_solution=_RICH_PKG_FILES["score.mbt"],
        public_tests='test "p" { assert_eq(1, 1) }\n',
        hidden_tests='test "h" { assert_eq(2, 2) }\n',
        scaffold_files={"moon.mod": bad_mod, "moon.pkg": ""},
        bridge=live_bridge,
    )
    assert impl_probe.passed is False
    assert impl_probe.rejection_reason == "invalid_scaffold_moon_mod"

    bf_probe = run_two_sided_bugfix_oracle_probes(
        live_pool,
        task_id="bad_mod_bf",
        reference_solution=_RICH_PKG_FILES["score.mbt"],
        buggy_code=_RICH_PKG_FILES["score.mbt"].replace("x < limit", "x <= limit"),
        public_tests='test "p" { assert_eq(1, 1) }\n',
        hidden_tests='test "h" { assert_eq(2, 2) }\n',
        scaffold_files={"moon.mod": bad_mod, "moon.pkg": ""},
        bridge=live_bridge,
    )
    assert bf_probe.passed is False
    assert bf_probe.rejection_reason == "invalid_scaffold_moon_mod"


def test_two_bug_composition_triggers_cleanly_at_cap_3(
    live_bridge: MbtCoreBridge,
    live_pool: SnippetSandboxPool,
) -> None:
    multi_fn_files: dict[str, str] = {
        "moon.mod": 'name = "demo/cap3"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "calc.mbt": (
            "///|\n"
            "/// Compute bounded sum A with threshold.\n"
            "pub fn score_a(xs : Array[Int], limit : Int, bonus : Bool) -> Int {\n"
            "  let mut acc = 0\n"
            "  for x in xs {\n"
            "    if x < limit {\n"
            "      acc = acc + x\n"
            "    }\n"
            "  }\n"
            "  if bonus {\n"
            "    acc + 5\n"
            "  } else {\n"
            "    acc\n"
            "  }\n"
            "}\n\n"
            "///|\n"
            "/// Compute bounded sum B with threshold and flag.\n"
            "pub fn score_b(xs : Array[Int], limit : Int, bonus : Bool) -> Int {\n"
            "  let mut acc = 1\n"
            "  for x in xs {\n"
            "    if x > limit {\n"
            "      acc = acc + x\n"
            "    }\n"
            "  }\n"
            "  if bonus {\n"
            "    acc + 3\n"
            "  } else {\n"
            "    acc\n"
            "  }\n"
            "}\n\n"
            "///|\n"
            "/// Compute bounded sum C with threshold and multiplier.\n"
            "pub fn score_c(xs : Array[Int], limit : Int, extra : Bool) -> Int {\n"
            "  let mut acc = 2\n"
            "  for x in xs {\n"
            "    if x <= limit {\n"
            "      acc = acc + x\n"
            "    }\n"
            "  }\n"
            "  if extra {\n"
            "    acc + 7\n"
            "  } else {\n"
            "    acc\n"
            "  }\n"
            "}\n"
        ),
        "calc_test.mbt": (
            'test "pub_a" {\n'
            "  assert_eq(@cap3.score_a([2, 3, 10], 5, true), 10)\n"
            "  assert_eq(@cap3.score_a([1, 4], 4, false), 1)\n"
            "}\n\n"
            'test "hid_a" {\n'
            "  assert_eq(@cap3.score_a([1, 2, 5], 5, true), 8)\n"
            "  assert_eq(@cap3.score_a([3, 6], 4, false), 3)\n"
            "}\n\n"
            'test "pub_b" {\n'
            "  assert_eq(@cap3.score_b([2, 6, 8], 5, true), 18)\n"
            "  assert_eq(@cap3.score_b([1, 5], 5, false), 1)\n"
            "}\n\n"
            'test "hid_b" {\n'
            "  assert_eq(@cap3.score_b([5, 7, 9], 5, true), 20)\n"
            "  assert_eq(@cap3.score_b([3, 4], 5, false), 1)\n"
            "}\n\n"
            'test "pub_c" {\n'
            "  assert_eq(@cap3.score_c([2, 5, 9], 5, true), 16)\n"
            "  assert_eq(@cap3.score_c([1, 6], 5, false), 3)\n"
            "}\n\n"
            'test "hid_c" {\n'
            "  assert_eq(@cap3.score_c([3, 5, 8], 5, true), 17)\n"
            "  assert_eq(@cap3.score_c([4, 7], 5, false), 6)\n"
            "}\n"
        ),
    }
    routing = _make_routing(candidate_id="demo/cap3", cluster_id="cluster_p3_cap3", rl_subsplit="rl_train")
    muts: dict[str, str] = {}
    batch = build_rlvr_bugfix_tasks_for_candidate(
        routing,
        multi_fn_files,
        pool=live_pool,
        bridge=live_bridge,
        max_bugfix_tasks_per_candidate=3,
        enable_two_bug_composition=True,
        out_task_mutations=muts,
    )
    assert len(batch.tasks) == 3
    two_bug_muts = [m for m in muts.values() if m.startswith("composite_2bug:")]
    assert len(two_bug_muts) >= 1

