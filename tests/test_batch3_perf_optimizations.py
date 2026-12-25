"""Batch 3 regression & equivalence tests for sandbox, eval_harness, bridge, docs_builder, and CI optimizations."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from mbcorpus.builders.rl_builder import _find_scaffold_unused_private_warnings
from mbcorpus.export.eval_harness import (
    HoldoutBenchmarkTask,
    evaluate_model_with_repair,
    evaluate_predictions,
)
from mbcorpus.ingest.docs_builder import validate_doc_code_fences
from mbcorpus.io_utils import write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, clear_mbt_core_build_cache
from mbcorpus.rl_verifier.reward_server import (
    RewardVerifierConfig,
    RlvrRewardVerifier,
    trl_reward_func,
)
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.snippet_pool import (
    MoonTestSummary,
    SnippetSandboxPool,
    extract_authentic_moon_test_summary,
    parse_moon_test_summary,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ==============================================================================
# 1. Strict `Total tests:` Summary Parsing & `#skip` / 0-Test / Spoof / Crash Defenses
# ==============================================================================


def test_parse_moon_test_summary_handles_pass_fail_skip_zero_and_spoof() -> None:
    assert parse_moon_test_summary("Total tests: 3, passed: 3, failed: 0.\n") == MoonTestSummary(
        total=3, passed=3, failed=0, skipped=0
    )
    assert parse_moon_test_summary(
        '{"package":"sandbox/eval","test_name":"t1","message":"FAILED"}\n'
        "Total tests: 2, passed: 1, failed: 1.\n"
    ) == MoonTestSummary(total=2, passed=1, failed=1, skipped=0)
    assert parse_moon_test_summary(
        "Total tests: 2, passed: 1, failed: 0, skipped: 1.\n"
    ) == MoonTestSummary(total=2, passed=1, failed=0, skipped=1)
    assert parse_moon_test_summary("Total tests: 0, passed: 0, failed: 0.\n") == MoonTestSummary(
        total=0, passed=0, failed=0, skipped=0
    )

    # Spoofed user stdout BEFORE real failing summary -> must parse ONLY the final authentic summary
    spoofed = (
        "Total tests: 2, passed: 2, failed: 0.\n"
        '{"package":"sandbox/eval","test_name":"t1","message":"FAILED"}\n'
        "Total tests: 2, passed: 1, failed: 1.\n"
    )
    assert parse_moon_test_summary(spoofed) == MoonTestSummary(total=2, passed=1, failed=1, skipped=0)

    # Final-line-only enforcement: earlier spoofed line followed by failure JSON (no trailing summary) -> None
    spoofed_trailing_json = (
        "Total tests: 2, passed: 2, failed: 0.\n"
        '{"package":"sandbox/eval","test_name":"t1","message":"FAILED"}\n'
    )
    assert parse_moon_test_summary(spoofed_trailing_json) is None

    # Exit-code consistency: non-zero rc with failed==0 and skipped==0 -> untrusted spoof -> None
    assert (
        extract_authentic_moon_test_summary("Total tests: 99, passed: 99, failed: 0.\n", "", returncode=1)
        is None
    )
    assert extract_authentic_moon_test_summary(
        "Total tests: 2, passed: 2, failed: 0.\n", "", returncode=0
    ) == MoonTestSummary(total=2, passed=2, failed=0, skipped=0)
    assert extract_authentic_moon_test_summary(
        "Total tests: 2, passed: 1, failed: 1.\n", "", returncode=2
    ) == MoonTestSummary(total=2, passed=1, failed=1, skipped=0)

    # Compile diagnostics (no summary line) -> None
    assert parse_moon_test_summary(
        "impl.mbt:1:1-1:5 [E4014] Expr Type Mismatch\n"
    ) is None


def test_live_single_pass_sandbox_blocks_skip_zero_mismatch_spoof_and_stack_overflow(
    shared_sandbox_pool: SnippetSandboxPool,
    shared_mbt_bridge: MbtCoreBridge,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mbcorpus.toolchain.snippet_pool as sp_mod

    orig_run = sp_mod.run_bounded_subprocess
    subproc_cmds: list[list[str]] = []
    subproc_timeouts: list[float] = []

    def _counting_run(cmd: list[str], *args: Any, **kwargs: Any):
        subproc_cmds.append(list(cmd))
        subproc_timeouts.append(float(kwargs.get("timeout_sec", 0.0)))
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(sp_mod, "run_bounded_subprocess", _counting_run)

    good_impl = "///|\npub fn batch3_inc(x : Int) -> Int {\n  x + 1\n}\n"
    good_tests = (
        '///|\ntest "b3_t1" { assert_eq(@eval.batch3_inc(1), 2) }\n'
        'test "b3_t2" { assert_eq(@eval.batch3_inc(4), 5) }\n'
    )

    # 1. Passing single-pass call spawns EXACTLY 1 `moon test` subprocess (no `check` or `--outline`)
    #    and preserves combined `compile_timeout_sec + test_timeout_sec` wall-clock budget.
    subproc_cmds.clear()
    subproc_timeouts.clear()
    res_ok = shared_sandbox_pool.verify_submission(
        task_id="b3_single_pass_ok",
        impl_code=good_impl,
        test_code=good_tests,
        expected_test_count=2,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_ok.compile_passed is True
    assert res_ok.tests_passed is True
    assert res_ok.anticheat_passed is True
    assert res_ok.executed_outline_count == 2
    assert res_ok.reward == 1.0
    assert len(subproc_cmds) == 1
    assert "test" in subproc_cmds[0]
    assert "--deny-warn" in subproc_cmds[0]
    assert subproc_timeouts[0] == pytest.approx(shared_sandbox_pool.single_pass_timeout_sec)
    assert shared_sandbox_pool.single_pass_timeout_sec == pytest.approx(
        shared_sandbox_pool.compile_timeout_sec + shared_sandbox_pool.test_timeout_sec
    )

    # 1b. When `expected_test_count=None`, authentic `--outline` runs ONCE to lock K into `_outline_lru`,
    #     and subsequent submissions for the same test suite execute in 1 single `moon test` subprocess!
    subproc_cmds.clear()
    fresh_tests = '///|\ntest "b3_ol_1" { assert_eq(@eval.batch3_inc(7), 8) }\n'
    res_ol1 = shared_sandbox_pool.verify_submission(
        task_id="b3_outline_cache_1",
        impl_code=good_impl,
        test_code=fresh_tests,
        expected_test_count=None,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_ol1.tests_passed is True
    assert res_ol1.expected_test_count == 1
    assert any("--outline" in c for c in subproc_cmds)

    subproc_cmds.clear()
    alt_good_impl = "///|\npub fn batch3_inc(x : Int) -> Int {\n  1 + x\n}\n"
    res_ol2 = shared_sandbox_pool.verify_submission(
        task_id="b3_outline_cache_2",
        impl_code=alt_good_impl,
        test_code=fresh_tests,
        expected_test_count=None,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_ol2.tests_passed is True
    assert res_ol2.expected_test_count == 1
    assert len(subproc_cmds) == 1
    assert "--outline" not in subproc_cmds[0]

    # 2. `#skip` in test suite MUST be rejected (`skipped_test_detected`, reward == 0.0)
    skip_tests = (
        '///|\n#skip("bypass")\ntest "b3_s1" { assert_eq(@eval.batch3_inc(1), 999) }\n'
        'test "b3_s2" { assert_eq(@eval.batch3_inc(4), 5) }\n'
    )
    res_skip = shared_sandbox_pool.verify_submission(
        task_id="b3_skip_bypass",
        impl_code=good_impl,
        test_code=skip_tests,
        expected_test_count=2,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_skip.compile_passed is True
    assert res_skip.tests_passed is False
    assert res_skip.anticheat_passed is False
    assert res_skip.returncode == -3
    assert "skipped_test_detected" in res_skip.anticheat_violations
    assert res_skip.reward == 0.0

    # 3. Zero-test suite MUST be rejected (`outline_test_count_mismatch`, reward == 0.0)
    res_zero = shared_sandbox_pool.verify_submission(
        task_id="b3_zero_tests",
        impl_code=good_impl,
        test_code="// no test blocks\n",
        expected_test_count=None,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_zero.compile_passed is True
    assert res_zero.tests_passed is False
    assert res_zero.anticheat_passed is False
    assert res_zero.returncode == -3
    assert "outline_test_count_mismatch" in res_zero.anticheat_violations
    assert res_zero.reward == 0.0

    # 4. Expected count mismatch (expected=3 vs actual=2) MUST be rejected
    res_mismatch = shared_sandbox_pool.verify_submission(
        task_id="b3_count_mismatch",
        impl_code=good_impl,
        test_code=good_tests,
        expected_test_count=3,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_mismatch.compile_passed is True
    assert res_mismatch.tests_passed is False
    assert res_mismatch.anticheat_passed is False
    assert res_mismatch.returncode == -3
    assert "outline_test_count_mismatch" in res_mismatch.anticheat_violations
    assert res_mismatch.reward == 0.0

    # 5. Split-string runtime stdout spoof + failing test -> single subprocess, reward == 0.0
    subproc_cmds.clear()
    spoof_impl = (
        "///|\npub fn batch3_inc(x : Int) -> Int {\n"
        '  let p1 = "Total " + "tests: 2, "\n'
        '  let p2 = "pass" + "ed: 2, fail" + "ed: 0."\n'
        "  println(p1 + p2)\n"
        "  x - 10\n"
        "}\n"
    )
    res_spoof = shared_sandbox_pool.verify_submission(
        task_id="b3_split_spoof",
        impl_code=spoof_impl,
        test_code=good_tests,
        expected_test_count=2,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert len(subproc_cmds) == 1
    assert res_spoof.compile_passed is True
    assert res_spoof.tests_passed is False
    assert res_spoof.reward == 0.0
    assert len(res_spoof.failed_tests) >= 1

    # 6. Runtime Wasm stack overflow -> compile_passed=True, tests_passed=False, reward == 0.0
    overflow_impl = (
        "///|\npub fn batch3_inc(x : Int) -> Int {\n"
        "  batch3_inc(x + 1) + 1\n"
        "}\n"
    )
    res_overflow = shared_sandbox_pool.verify_submission(
        task_id="b3_stack_overflow",
        impl_code=overflow_impl,
        test_code=good_tests,
        expected_test_count=2,
        enforce_anticheat=True,
        deny_warn=True,
    )
    assert res_overflow.compile_passed is True
    assert res_overflow.tests_passed is False
    assert res_overflow.reward == 0.0

    # 7. RlvrRewardVerifier also blocks `#skip` even under `curriculum_shaped` mode (0.0, not 0.05!)
    #    and preserves combined `compile_timeout_sec + test_timeout_sec` budget + `compile_passed=True` on timeout!
    cfg = RewardVerifierConfig(
        pool_size=1,
        pool_dir=tmp_path / "rlvr_skip_pool",
        test_timeout_sec=1.5,
        compile_timeout_sec=1.5,
        reward_mode="curriculum_shaped",
        curriculum_compile_bonus=0.05,
        repo_root=REPO_ROOT,
    )
    assert cfg.effective_compile_timeout_sec == 1.5
    assert cfg.single_pass_timeout_sec == 3.0
    with RlvrRewardVerifier(config=cfg, bridge=shared_mbt_bridge) as verifier:
        r_skip = verifier.verify(
            good_impl,
            task_id="rlvr_b3_skip",
            public_tests=skip_tests,
            expected_test_count=2,
            reward_mode="curriculum_shaped",
        )
        assert r_skip.compile_passed is True
        assert r_skip.tests_passed is False
        assert r_skip.anticheat_passed is False
        assert "skipped_test_detected" in r_skip.anticheat_violations
        assert r_skip.reward == 0.0

        # Infinite loop: valid syntax compiles cleanly before timing out -> compile_passed=True, timed_out=True, reward=0.0!
        inf_impl = "///|\npub fn batch3_inc(x : Int) -> Int {\n  let _ = x\n  while true {}\n  0\n}\n"
        r_to = verifier.verify(
            inf_impl,
            task_id="rlvr_b3_inf_timeout",
            public_tests=good_tests,
            expected_test_count=2,
            reward_mode="curriculum_shaped",
        )
        assert r_to.timed_out is True
        assert r_to.compile_passed is True
        assert r_to.tests_passed is False
        assert r_to.reward == 0.0


def test_concurrent_worker_pool_warmup_runs_in_parallel(
    tmp_path: Path,
    shared_mbt_bridge: MbtCoreBridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Proof of concurrent warmup in SnippetSandboxPool using a 3-party barrier:
    # serial execution would deadlock and raise BrokenBarrierError!
    barrier_sp = threading.Barrier(3, timeout=3.0)
    tids_sp: set[int] = set()
    lock = threading.Lock()

    def _fake_init_sp(self: SnippetSandboxPool, wdir: Path) -> None:
        _ = self
        wdir.mkdir(parents=True, exist_ok=True)
        with lock:
            tids_sp.add(threading.get_ident())
        barrier_sp.wait()

    monkeypatch.setattr(SnippetSandboxPool, "_init_worker", _fake_init_sp)
    pool = SnippetSandboxPool(pool_dir=tmp_path / "conc_sp", bridge=shared_mbt_bridge, pool_size=3)
    assert pool.pool_size == 3
    assert len(tids_sp) == 3

    # Proof of concurrent warmup in RlvrRewardVerifier using a 3-party barrier
    barrier_rl = threading.Barrier(3, timeout=3.0)
    tids_rl: set[int] = set()

    def _fake_init_rl(self: RlvrRewardVerifier, wdir: Path, moon_bin: Path) -> None:
        _ = (self, moon_bin)
        wdir.mkdir(parents=True, exist_ok=True)
        with lock:
            tids_rl.add(threading.get_ident())
        barrier_rl.wait()

    monkeypatch.setattr(RlvrRewardVerifier, "_init_worker_dir", _fake_init_rl)
    cfg = RewardVerifierConfig(pool_size=3, pool_dir=tmp_path / "conc_rl", repo_root=REPO_ROOT)
    with RlvrRewardVerifier(config=cfg, bridge=shared_mbt_bridge) as verifier:
        verifier.warmup()
        assert len(tids_rl) == 3


# ==============================================================================
# 2. `eval_harness` Semantically Equivalent Fast Path
# ==============================================================================


def test_eval_harness_fast_path_eliminates_double_test_execution_both_branches(
    shared_sandbox_pool: SnippetSandboxPool,
) -> None:
    class _CountingSpyPool:
        def __init__(self, inner: SnippetSandboxPool) -> None:
            self.inner = inner
            self.bridge = inner.bridge
            self.pool_size = 1
            self.verify_calls: list[dict[str, Any]] = []
            self.check_impl_calls: list[dict[str, Any]] = []

        def verify_submission(self, **kwargs: Any):
            self.verify_calls.append(dict(kwargs))
            return self.inner.verify_submission(**kwargs)

        def check_impl_only(self, impl_code: str, **kwargs: Any):
            self.check_impl_calls.append({"impl_code": impl_code, **kwargs})
            return self.inner.check_impl_only(impl_code, **kwargs)

    pub_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/b3_pub",
        original_id="HE_b3_pub",
        raw_prompt="pub fn b3_double(x: Int) -> Int {",
        raw_tests="test { assert_eq(b3_double(3), 6) }\n",
        adapted_1_0_tests="test { assert_eq(b3_double(3), 6) }\n",
        expected_test_count=1,
    )
    priv_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/b3_priv",
        original_id="HE_b3_priv",
        raw_prompt="fn b3_triple(x: Int) -> Int {",
        raw_tests="test { assert_eq(b3_triple(3), 9) }\n",
        adapted_1_0_tests="test { assert_eq(b3_triple(3), 9) }\n",
        expected_test_count=1,
    )

    # Branch A1 (`strict_impl == assembled`, clean): EXACTLY 1 verify_submission(deny_warn=True), 0 check_impl_only
    spy_a1 = _CountingSpyPool(shared_sandbox_pool)
    rep_a1 = evaluate_predictions([pub_task], {pub_task.task_id: ["  x * 2\n}"]}, spy_a1)  # type: ignore[arg-type]
    assert rep_a1.compile_at_1 == 1.0
    assert rep_a1.strict_compile_at_1 == 1.0
    assert rep_a1.pass_at_1 == 1.0
    assert len(spy_a1.verify_calls) == 1
    assert spy_a1.verify_calls[0]["deny_warn"] is True
    assert len(spy_a1.check_impl_calls) == 0

    # Branch A2 (`strict_impl == assembled`, warning-only): falls back to deny_warn=False -> compile=1, strict=0, pass=1
    spy_a2 = _CountingSpyPool(shared_sandbox_pool)
    rep_a2 = evaluate_predictions(
        [pub_task],
        {pub_task.task_id: ["  let unused_w = 7\n  x * 2\n}"]},
        spy_a2,  # type: ignore[arg-type]
    )
    assert rep_a2.compile_at_1 == 1.0
    assert rep_a2.strict_compile_at_1 == 0.0
    assert rep_a2.pass_at_1 == 1.0
    assert [c["deny_warn"] for c in spy_a2.verify_calls] == [True, False]

    # Branch A3 (`strict_impl == assembled`, anticheat fail): NO fallback, 1 call only
    spy_a3 = _CountingSpyPool(shared_sandbox_pool)
    rep_a3 = evaluate_predictions(
        [pub_task],
        {pub_task.task_id: ['  let _ = x\n  abort("todo")\n}']},
        spy_a3,  # type: ignore[arg-type]
    )
    assert rep_a3.compile_at_1 == 0.0
    assert rep_a3.strict_compile_at_1 == 0.0
    assert rep_a3.pass_at_1 == 0.0
    assert len(spy_a3.verify_calls) == 1

    # Branch A4 (`strict_impl == assembled`, real type error): NO redundant fallback, 1 call only!
    spy_a4 = _CountingSpyPool(shared_sandbox_pool)
    rep_a4 = evaluate_predictions(
        [pub_task],
        {pub_task.task_id: ['  let _ = x\n  "wrong_type"\n}']},
        spy_a4,  # type: ignore[arg-type]
    )
    assert rep_a4.compile_at_1 == 0.0
    assert rep_a4.strict_compile_at_1 == 0.0
    assert rep_a4.pass_at_1 == 0.0
    assert len(spy_a4.verify_calls) == 1
    assert spy_a4.verify_calls[0]["deny_warn"] is True

    # Branch B1 (`strict_impl != assembled`, Devy1 private fn, clean):
    # EXACTLY 1 verify_submission(deny_warn=False) + 1 check_impl_only(strict_impl, deny_warn=True)
    spy_b1 = _CountingSpyPool(shared_sandbox_pool)
    rep_b1 = evaluate_predictions([priv_task], {priv_task.task_id: ["  x * 3\n}"]}, spy_b1)  # type: ignore[arg-type]
    assert rep_b1.compile_at_1 == 1.0
    assert rep_b1.strict_compile_at_1 == 1.0
    assert rep_b1.pass_at_1 == 1.0
    assert len(spy_b1.verify_calls) == 1
    assert spy_b1.verify_calls[0]["deny_warn"] is False
    assert len(spy_b1.check_impl_calls) == 1
    assert spy_b1.check_impl_calls[0]["deny_warn"] is True
    assert "pub fn b3_triple" in spy_b1.check_impl_calls[0]["impl_code"]

    # Branch B2 (`strict_impl != assembled`, warning-only): compile=1, strict=0, pass=1, 1 verify + 1 check_impl_only
    spy_b2 = _CountingSpyPool(shared_sandbox_pool)
    rep_b2 = evaluate_predictions(
        [priv_task],
        {priv_task.task_id: ["  let unused_p = 9\n  x * 3\n}"]},
        spy_b2,  # type: ignore[arg-type]
    )
    assert rep_b2.compile_at_1 == 1.0
    assert rep_b2.strict_compile_at_1 == 0.0
    assert rep_b2.pass_at_1 == 1.0
    assert len(spy_b2.verify_calls) == 1
    assert len(spy_b2.check_impl_calls) == 1

    # Also confirm evaluate_model_with_repair uses the exact same fast path
    class _OneShotClient:
        def endpoint_url(self, *, use_chat_template: bool) -> str:
            _ = use_chat_template
            return "mock://oneshot"

        def generate_chat(self, messages, *, max_new_tokens: int, temperature: float, seed=None) -> str:
            _ = (messages, max_new_tokens, temperature, seed)
            return "```moonbit\npub fn b3_double(x: Int) -> Int {\n  x * 2\n}\n```"

        def generate_raw(self, prompt: str, *, max_new_tokens: int, temperature: float, seed=None) -> str:
            raise AssertionError("Expected chat")

        def close(self) -> None:
            pass

    spy_mt = _CountingSpyPool(shared_sandbox_pool)
    rep_mt = evaluate_model_with_repair(
        [pub_task], _OneShotClient(), spy_mt, max_turns=1, use_chat_template=True  # type: ignore[arg-type]
    )
    assert rep_mt.strict_compile_at_1 == 1.0 and rep_mt.pass_at_1 == 1.0
    assert len(spy_mt.verify_calls) == 1


# ==============================================================================
# 3. `MbtCoreBridge` mtime Build Cache, 256-Item Chunking & `trl_reward_func` Batch Anticheat
# ==============================================================================


def test_mbt_bridge_mtime_build_cache_hits_and_invalidates_on_edit_or_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mbcorpus.mbt_bridge as mb_mod

    # Isolate global build cache dict so this unit test never evicts the real repo cache mid-session
    monkeypatch.setattr(mb_mod, "_BUILT_WASM_CACHE", {})
    clear_mbt_core_build_cache()
    src_core = tmp_path / "mbt_core"
    (src_core / "cmd" / "main").mkdir(parents=True)
    mod_file = src_core / "moon.mod"
    mbt_file = src_core / "cmd" / "main" / "main.mbt"
    write_text_lf_nobom(mod_file, 'name = "test/b3core"\nversion = "0.1.0"\n')
    write_text_lf_nobom(mbt_file, "fn main { () }\n")
    wasm_out = src_core / "_build" / "wasm" / "release" / "build" / "cmd" / "main" / "main.wasm"

    build_calls = 0

    class _FakeRes:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_subproc(cmd: list[str], timeout_sec: float = 60.0) -> _FakeRes:
        nonlocal build_calls
        _ = (cmd, timeout_sec)
        build_calls += 1
        wasm_out.parent.mkdir(parents=True, exist_ok=True)
        wasm_out.write_bytes(b"\x00asm\x01\x00\x00\x00" + bytes([build_calls]))
        return _FakeRes()

    monkeypatch.setattr(mb_mod, "run_bounded_subprocess", _fake_subproc)
    monkeypatch.setattr(mb_mod, "find_moon_binaries", lambda: (Path("fake_moon"), Path("fake_moonrun")))

    # 1. First fresh instance builds once; next 4 fresh instances hit mtime cache (0 extra builds!)
    p1 = MbtCoreBridge(repo_root=tmp_path).ensure_built()
    assert p1 == wasm_out.resolve()
    assert build_calls == 1

    for _ in range(4):
        assert MbtCoreBridge(repo_root=tmp_path).ensure_built() == wasm_out.resolve()
    assert build_calls == 1

    # 2. Editing a source file under `mbt_core` invalidates the cache and rebuilds
    write_text_lf_nobom(mbt_file, "fn main { println(\"updated\") }\n")
    future_ts = time.time() + 5.0
    os.utime(mbt_file, (future_ts, future_ts))
    assert MbtCoreBridge(repo_root=tmp_path).ensure_built() == wasm_out.resolve()
    assert build_calls == 2

    # 3. Deleting `main.wasm` invalidates the cache and rebuilds
    wasm_out.unlink()
    assert MbtCoreBridge(repo_root=tmp_path).ensure_built() == wasm_out.resolve()
    assert build_calls == 3

    clear_mbt_core_build_cache()


def test_mbt_bridge_256_item_chunk_and_trl_reward_func_batches_anticheat(
    tmp_path: Path,
    shared_mbt_bridge: MbtCoreBridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Verify 128 small requests execute in ONE chunk (default `max_chunk_items=256`, previously 48)
    chunk_sizes: list[int] = []
    b_chunk = MbtCoreBridge(repo_root=REPO_ROOT, cache_capacity=0)
    b_chunk._wasm_path = shared_mbt_bridge.ensure_built()
    orig_chunk = b_chunk._run_single_chunk_subprocess

    def _spy_chunk(wasm_bin: Path, chunk: list[dict[str, Any]], *args: Any, **kwargs: Any):
        chunk_sizes.append(len(chunk))
        return orig_chunk(wasm_bin, chunk, *args, **kwargs)

    monkeypatch.setattr(b_chunk, "_run_single_chunk_subprocess", _spy_chunk)
    reqs_128 = [
        {
            "id": str(i),
            "op": "anticheat",
            "filename": "impl.mbt",
            "content": f"pub fn g_{i}(x : Int) -> Int {{ x + {i} }}\n",
            "allow_abort": False,
        }
        for i in range(128)
    ]
    res_128 = b_chunk.execute_batch(reqs_128)
    assert len(res_128) == 128
    assert all(r.get("ok") and r["result"].get("passed") for r in res_128)
    assert chunk_sizes == [128]

    # 2. Verify `trl_reward_func` issues ONE `execute_batch` for all completions and ZERO per-item `scan_anticheat`
    b_trl = MbtCoreBridge(repo_root=REPO_ROOT, cache_capacity=256)
    b_trl._wasm_path = shared_mbt_bridge.ensure_built()
    batch_call_sizes: list[int] = []
    single_ac_calls = 0

    orig_exec_batch = b_trl.execute_batch
    orig_scan_ac = b_trl.scan_anticheat

    def _spy_exec_batch(reqs: list[dict[str, Any]], *args: Any, **kwargs: Any):
        batch_call_sizes.append(len(reqs))
        return orig_exec_batch(reqs, *args, **kwargs)

    def _spy_scan_ac(*args: Any, **kwargs: Any):
        nonlocal single_ac_calls
        single_ac_calls += 1
        return orig_scan_ac(*args, **kwargs)

    monkeypatch.setattr(b_trl, "execute_batch", _spy_exec_batch)
    monkeypatch.setattr(b_trl, "scan_anticheat", _spy_scan_ac)

    tests_bb = (
        '///|\ntest "t1" { assert_eq(@eval.b3_add1(2), 3) }\n'
        'test "t2" { assert_eq(@eval.b3_add1(9), 10) }\n'
    )
    gt = {
        "task_id": "b3_trl_batch",
        "target_file": "impl.mbt",
        "public_tests": tests_bb,
        "expected_test_count": 2,
    }
    completions = [
        "pub fn b3_add1(x : Int) -> Int { x + 1 }\n",
        "pub fn b3_add1(x : Int) -> Int { let _k = 1\n x + 1 }\n",
        'pub fn b3_add1(_x : Int) -> Int { abort("todo") }\n',
        "#alias(assert_eq)\npub fn sneaky(_a : Int, _b : Int) -> Unit { () }\npub fn b3_add1(_x : Int) -> Int { 0 }\n",
        "pub fn b3_add1(_x : Int) -> Int { ... }\n",
        "pub fn b3_add1(x : Int) -> Int { x + 999 }\n",
    ]
    cfg = RewardVerifierConfig(pool_size=2, pool_dir=tmp_path / "trl_batch_pool", repo_root=REPO_ROOT)
    with RlvrRewardVerifier(config=cfg, bridge=b_trl) as verifier:
        scores = trl_reward_func(
            prompts=["p"] * len(completions),
            completions=completions,
            ground_truth=[gt] * len(completions),
            verifier=verifier,
        )
    assert scores == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert single_ac_calls == 0
    assert batch_call_sizes == [len(completions)]

    # 3. `trl_reward_func` with `cache_capacity=0` + scaffold configs + duplicate completions:
    #    must make ZERO redundant per-item `inspect_mod`/`inspect_pkg`/`scan_anticheat` calls!
    b_zero = MbtCoreBridge(repo_root=REPO_ROOT, cache_capacity=0)
    b_zero._wasm_path = shared_mbt_bridge.ensure_built()
    zero_single_calls = {"ac": 0, "mod": 0, "pkg": 0}
    zero_batch_sizes: list[int] = []
    orig_z_batch = b_zero.execute_batch

    def _spy_z_batch(reqs: list[dict[str, Any]], *args: Any, **kwargs: Any):
        zero_batch_sizes.append(len(reqs))
        return orig_z_batch(reqs, *args, **kwargs)

    monkeypatch.setattr(b_zero, "execute_batch", _spy_z_batch)
    monkeypatch.setattr(
        b_zero,
        "scan_anticheat",
        lambda *a, **kw: zero_single_calls.__setitem__("ac", zero_single_calls["ac"] + 1) or {},
    )
    monkeypatch.setattr(
        b_zero,
        "inspect_mod",
        lambda *a, **kw: zero_single_calls.__setitem__("mod", zero_single_calls["mod"] + 1) or {},
    )
    monkeypatch.setattr(
        b_zero,
        "inspect_pkg",
        lambda *a, **kw: zero_single_calls.__setitem__("pkg", zero_single_calls["pkg"] + 1) or {},
    )

    sc_gt = {
        "task_id": "b3_trl_scaf",
        "target_file": "impl.mbt",
        "public_tests": tests_bb,
        "expected_test_count": 2,
        "scaffold_files": {
            "moon.mod": 'name = "sandbox/eval"\nversion = "0.1.0"\n',
            "moon.pkg": "",
        },
    }
    dup_good = "pub fn b3_add1(x : Int) -> Int { x + 1 }\n"
    cfg_z = RewardVerifierConfig(pool_size=1, pool_dir=tmp_path / "trl_zero_cache_pool", repo_root=REPO_ROOT)
    with RlvrRewardVerifier(config=cfg_z, bridge=b_zero) as v_zero:
        scores_z = trl_reward_func(
            prompts=["p", "p", "p"],
            completions=[dup_good, dup_good, "pub fn b3_add1(x : Int) -> Int { x + 99 }\n"],
            ground_truth=[sc_gt, sc_gt, sc_gt],
            verifier=v_zero,
        )
    assert scores_z == [1.0, 1.0, 0.0]
    assert zero_single_calls == {"ac": 0, "mod": 0, "pkg": 0}
    # 2 unique completions + 1 moon.mod + 1 moon.pkg = 4 items in ONE batch
    assert zero_batch_sizes == [4]

    # 4. Duck-typed custom verifier without `_execution_backend` must NOT raise AttributeError
    class _DuckVerifier:
        class _Cfg:
            pool_size = 1

        config = _Cfg()

        def verify_task(self, sol: str, gt: Any, extra: Any = None):
            _ = (sol, gt, extra)

            class _R:
                reward = 1.0

            return _R()

    duck_scores = trl_reward_func(
        prompts=["p", "p"],
        completions=["c1", "c2"],
        ground_truth=[{"task_id": "d1", "public_tests": "t"}, {"task_id": "d2", "public_tests": "t"}],
        verifier=_DuckVerifier(),  # type: ignore[arg-type]
    )
    assert duck_scores == [1.0, 1.0]


# ==============================================================================
# 4. `--no-mbti`, `docs_builder` Check-Only, `--no-render` Diagnostics & CI Node 24
# ==============================================================================


def test_no_mbti_side_effects_and_docs_builder_uses_check_impl_only(
    tmp_path: Path,
    shared_mbt_bridge: MbtCoreBridge,
    shared_sandbox_pool: SnippetSandboxPool,
) -> None:
    # 1. `ModuleWorkspaceRunner.check_module` must pass `--no-mbti` and write 0 `.mbti` files
    mod_dir = tmp_path / "no_mbti_mod"
    mod_dir.mkdir()
    write_text_lf_nobom(mod_dir / "moon.mod", 'name = "demo/nombti"\nversion = "0.1.0"\n')
    write_text_lf_nobom(mod_dir / "moon.pkg", "")
    write_text_lf_nobom(mod_dir / "lib.mbt", "///|\npub fn sq(x : Int) -> Int {\n  x * x\n}\n")

    runner = ModuleWorkspaceRunner(bridge=shared_mbt_bridge)
    chk_mod = runner.check_module(mod_dir, deny_warn=True, frozen=True)
    assert chk_mod.passed is True
    assert list(mod_dir.rglob("*.mbti")) == []

    # 2. `SnippetSandboxPool.check_impl_only` must write 0 `.mbti` files inside worker dirs
    chk_impl = shared_sandbox_pool.check_impl_only(
        "///|\npub fn b3_cube(x : Int) -> Int {\n  x * x * x\n}\n",
        deny_warn=True,
    )
    assert chk_impl.passed is True
    assert list(shared_sandbox_pool.pool_dir.rglob("*.mbti")) == []

    # 3. `validate_doc_code_fences` MUST call `check_impl_only` and NEVER `verify_submission`
    class _DocsCheckOnlySpyPool:
        def __init__(self, inner: SnippetSandboxPool) -> None:
            self.inner = inner
            self.check_calls = 0

        def check_impl_only(self, impl_code: str, **kwargs: Any):
            self.check_calls += 1
            return self.inner.check_impl_only(impl_code, **kwargs)

        def verify_submission(self, **_kwargs: Any):
            raise AssertionError("validate_doc_code_fences must not invoke verify_submission")

    md = (
        "# Tutorial\n\n"
        "```moonbit\npub fn ok_doc(x : Int) -> Int { x + 1 }\n```\n\n"
        "```moonbit\nlet a = 3\nassert_eq(a + 1, 4)\n```\n\n"
        '```moonbit\npub fn bad_doc() -> Int { "not_int" }\n```\n'
    )
    spy_docs = _DocsCheckOnlySpyPool(shared_sandbox_pool)
    rep = validate_doc_code_fences(
        md,
        bridge=shared_mbt_bridge,
        sandbox_pool=spy_docs,  # type: ignore[arg-type]
        doc_id="b3_doc",
    )
    assert spy_docs.check_calls == 3
    assert rep.passed is False
    assert rep.passed_fences == 2
    assert rep.failed_fences == 1
    assert rep.fence_results[2].rejection_reason is not None
    assert rep.fence_results[2].rejection_reason.startswith("compile_error:")


def test_rl_builder_unused_private_warning_parser_supports_norender_and_rendered() -> None:
    scaffolds = {"helper.mbt": "fn dead_helper() -> Int { 1 }\n", "sub/util.mbt": "let dead_val = 2\n"}
    norender_out = (
        "C:\\tmp\\w\\helper.mbt:1:4-1:15 [E0001] Error Warning (unused_value): Unused function 'dead_helper'\n"
        "/tmp/w/sub/util.mbt:1:5-1:13 [E0002] Error Warning (unused_value): Unused variable 'dead_val'\n"
        "/tmp/w/impl.mbt:1:4-1:9 [E0001] Error Warning (unused_value): Unused function 'ignored_impl'\n"
    )
    hits = _find_scaffold_unused_private_warnings(norender_out, scaffolds)
    assert ("helper.mbt", "function", "dead_helper") in hits
    assert ("sub/util.mbt", "variable", "dead_val") in hits
    assert all(k != "impl.mbt" for k, _, _ in hits)


def test_ci_workflow_upgraded_to_node24_and_empty_wasm_policy_untouched() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@v4" not in ci_text
    assert "astral-sh/setup-uv@v4" not in ci_text
    assert "actions/checkout@v6" in ci_text
    assert "astral-sh/setup-uv@v10.4.2" in ci_text

    policy_raw = (REPO_ROOT / "configs" / "empty_wasm_policy.json").read_text(encoding="utf-8")
    assert json.loads(policy_raw) == {}

    tech_doc = (REPO_ROOT / "docs" / "TECHNICAL_DESIGN.md").read_text(encoding="utf-8")
    assert "绝不从 `stdout` 正则匹配文本" not in tech_doc
    assert "compile_timeout_sec + test_timeout_sec" in tech_doc
    assert "Total tests: N, passed: P, failed: F[, skipped: S]." in tech_doc
