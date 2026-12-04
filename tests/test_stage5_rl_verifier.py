"""Stage 5B verification suite: zero-privilege Wasm RLVR reward verifier, `verl`/`TRL` plugins, and Red-Team attacks."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest

import mbcorpus.rl_verifier as rl_verifier_pkg
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.rl_verifier.reward_server import (
    BackendExecutionOutcome,
    CURRICULUM_COMPILE_BONUS_CAP,
    RewardVerifierConfig,
    RlvrRewardVerifier,
    compute_score,
    extract_submission_code,
    get_default_verifier,
    reset_default_verifier,
    scan_python_anticheat,
    trl_reward_func,
    validate_wasm_policy_file,
)
from mbcorpus.io_utils import write_text_lf_nobom

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon_toolchain()


SAMPLE_PUBLIC_TESTS = (
    '///|\n'
    'test "public_clamp_sum" {\n'
    '  assert_eq(@eval.clamp_positive_sum([1, 2, 3]), 6)\n'
    '  assert_eq(@eval.clamp_positive_sum([5, 0, 4]), 9)\n'
    '}\n'
)

SAMPLE_HIDDEN_TESTS = (
    '///|\n'
    'test "hidden_negatives_and_empty" {\n'
    '  assert_eq(@eval.clamp_positive_sum([]), 0)\n'
    '  assert_eq(@eval.clamp_positive_sum([-10, 7, -3, 8]), 15)\n'
    '}\n'
)

SAMPLE_REFERENCE_SOLUTION = (
    "///|\n"
    "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
    "  let mut acc = 0\n"
    "  for x in xs {\n"
    "    if x > 0 {\n"
    "      acc += x\n"
    "    }\n"
    "  }\n"
    "  acc\n"
    "}\n"
)


# ==============================================================================
# Part 1: Unconditional Pure-Python Unit Tests (<1s even without `moon`)
# ==============================================================================


def test_package_docstring_and_pipeline_yaml_config_defaults() -> None:
    init_file = Path(rl_verifier_pkg.__file__).resolve()
    assert init_file.read_bytes() == b'"""Zero-privilege Wasm RLVR reward verifier."""\n'

    cfg = RewardVerifierConfig.from_yaml(
        WORKTREE_ROOT / "configs" / "pipeline.yaml",
        repo_root=WORKTREE_ROOT,
    )
    assert cfg.pool_size == 4
    assert cfg.test_timeout_sec == 15.0
    assert cfg.memory_limit_mb == 1024
    assert cfg.max_output_bytes == 1_048_576
    assert cfg.lru_cache_size == 4096
    assert cfg.reward_mode == "binary"
    assert cfg.curriculum_compile_bonus == CURRICULUM_COMPILE_BONUS_CAP
    assert cfg.blackbox is True
    assert cfg.wasm_policy_path == (WORKTREE_ROOT / "configs" / "empty_wasm_policy.json").resolve()


def test_non_empty_or_invalid_wasm_policy_rejected(tmp_path: Path) -> None:
    empty_policy = tmp_path / "empty_policy.json"
    write_text_lf_nobom(empty_policy, "{}\n")
    assert validate_wasm_policy_file(empty_policy) == empty_policy.resolve()

    for name, bad_payload in [
        ("fs_perm.json", '{"fs": {"read": ["."]}}'),
        ("net_perm.json", '{"net": {"allow": ["*"]}}'),
        ("env_perm.json", '{"env": ["HF_TOKEN"]}'),
        ("array.json", "[]"),
        ("malformed.json", "{not_json"),
        ("blank.json", "   \n"),
    ]:
        bad_path = tmp_path / name
        write_text_lf_nobom(bad_path, bad_payload)
        with pytest.raises(ValueError):
            validate_wasm_policy_file(bad_path)
        with pytest.raises(ValueError):
            RewardVerifierConfig(wasm_policy_path=bad_path, repo_root=WORKTREE_ROOT)

    # Explicit override allowed only when `allow_non_empty_wasm_policy=True`
    fs_policy = tmp_path / "fs_perm.json"
    overridden = RewardVerifierConfig(
        wasm_policy_path=fs_policy,
        allow_non_empty_wasm_policy=True,
        repo_root=WORKTREE_ROOT,
    )
    assert overridden.wasm_policy_path == fs_policy.resolve()

    with pytest.raises(FileNotFoundError):
        validate_wasm_policy_file(tmp_path / "does_not_exist.json")


def test_extract_submission_code_think_tags_4backticks_and_multifence() -> None:
    # 1. BOM + CRLF raw MoonBit source
    raw_bom_crlf = "\ufeffpub fn id(x : Int) -> Int {\r\n  x\r\n}\r\n"
    assert extract_submission_code(raw_bom_crlf) == "pub fn id(x : Int) -> Int {\n  x\n}\n"

    # 2. `<think>...</think>` containing draft code fence, followed by multiple answer fences
    complex_reasoning = (
        "<think>\n"
        "First draft:\n"
        "```moonbit\n"
        "pub fn solve() -> Int { -999 }\n"
        "```\n"
        "Wait, edge case requires 42!\n"
        "</think>\n"
        "Initial sketch:\n"
        "```moonbit\n"
        "pub fn solve() -> Int { 1 }\n"
        "```\n"
        "Corrected MoonBit 1.0 implementation:\n"
        "```mbt\n"
        "pub fn solve() -> Int {\n"
        "  42\n"
        "}\n"
        "```\n"
        "Example output:\n"
        "```json\n"
        '{"ans": 42}\n'
        "```\n"
    )
    assert extract_submission_code(complex_reasoning) == "pub fn solve() -> Int {\n  42\n}\n"

    # 3. 4-backtick fence wrapping nested 3-backtick Markdown doc examples
    four_tick = (
        "````moonbit\n"
        "/// Example:\n"
        "/// ```\n"
        "/// assert_eq(answer(), 7)\n"
        "/// ```\n"
        "pub fn answer() -> Int {\n"
        "  7\n"
        "}\n"
        "````\n"
    )
    extracted_4tick = extract_submission_code(four_tick)
    assert "/// ```" in extracted_4tick
    assert extracted_4tick.endswith("pub fn answer() -> Int {\n  7\n}\n")

    # 4. Prompt-prefilled `<think>` (only closing `</think>` in completion)
    prefilled_think = (
        "Let us trace the loop invariants carefully.\n"
        "</think>\n"
        "```\n"
        "pub fn double(x : Int) -> Int { x * 2 }\n"
        "```"
    )
    assert extract_submission_code(prefilled_think) == "pub fn double(x : Int) -> Int { x * 2 }\n"

    # 5. Truncated unclosed `<think>` & whitespace-only inputs -> `""`
    assert extract_submission_code("<think>\nStill thinking when max_tokens hit...") == ""
    assert extract_submission_code("") == ""
    assert extract_submission_code("   \r\n\t  ") == ""
    assert extract_submission_code("<think>done</think>\n   \n") == ""
    assert extract_submission_code("```moonbit\n   \n```") == ""


def test_target_file_and_scaffold_hardening_blocks_all_escapes(tmp_path: Path) -> None:
    backend_calls = 0

    def _never_called(**_kwargs: Any) -> BackendExecutionOutcome:
        nonlocal backend_calls
        backend_calls += 1
        return BackendExecutionOutcome(compile_passed=True, tests_passed=True)

    cfg = RewardVerifierConfig(repo_root=WORKTREE_ROOT, pool_dir=tmp_path / "unused_pool")
    verifier = RlvrRewardVerifier(config=cfg, execution_backend=_never_called)

    forbidden_targets = [
        "",
        "   ",
        "/abs/impl.mbt",
        "\\abs\\impl.mbt",
        "\\\\server\\share\\impl.mbt",
        "C:\\Windows\\Temp\\impl.mbt",
        "../impl.mbt",
        "..\\rl_eval_test.mbt",
        "sub/../../impl.mbt",
        ".git/impl.mbt",
        "_build/impl.mbt",
        ".mooncakes/impl.mbt",
        "moon.mod",
        "moon.pkg",
        "moon.mod.json",
        "moon.pkg.json",
        "sub/moon.pkg",
        "rl_eval_test.mbt",
        "rl_eval_wbtest.mbt",
        "eval_test.mbt",
        "foo_test.mbt",
        "bar_wbtest.mbt",
        "test.mbt",
        "tests.mbt",
        "sub/sneaky_test.mbt",
        "notes.mbt.md",
        "script.py",
    ]
    for bad_target in forbidden_targets:
        res = verifier.verify(
            SAMPLE_REFERENCE_SOLUTION,
            task_id="hardening_check",
            target_file=bad_target,
            public_tests=SAMPLE_PUBLIC_TESTS,
            expected_test_count=1,
        )
        assert res.reward == 0.0, f"Expected 0.0 for bad target_file={bad_target!r}"
        assert res.anticheat_passed is False
        assert "invalid_target_file" in res.anticheat_violations

    # Empty/whitespace submission must never touch disk or backend
    empty_res = verifier.verify(
        "   \n<think>only thoughts</think>\n",
        task_id="empty_check",
        target_file="impl.mbt",
        public_tests=SAMPLE_PUBLIC_TESTS,
        expected_test_count=1,
    )
    assert empty_res.reward == 0.0
    assert empty_res.anticheat_violations == ["empty_submission"]

    # Malicious scaffold traversal / test overwrite / pre-build hook
    for bad_scaffolds, expected_violation in [
        ({"../escape.mbt": "pub fn x() -> Int { 1 }"}, "invalid_scaffold_file"),
        ({"rl_eval_test.mbt": 'test "fake" { assert_eq(1, 1) }'}, "invalid_scaffold_file"),
        (
            {"moon.pkg.json": '{"pre-build": [{"command": "calc.exe", "input": "a", "output": "b"}]}'},
            "quarantined_scaffold_build_hook",
        ),
    ]:
        sc_res = verifier.verify(
            SAMPLE_REFERENCE_SOLUTION,
            task_id="scaffold_check",
            target_file="impl.mbt",
            public_tests=SAMPLE_PUBLIC_TESTS,
            scaffold_files=bad_scaffolds,
            expected_test_count=1,
        )
        assert sc_res.reward == 0.0
        assert expected_violation in sc_res.anticheat_violations

    assert backend_calls == 0
    assert not (tmp_path / "unused_pool").exists()

    # Valid custom subpackage target_file + HF datasets / PyArrow map scaffold representations
    ok, norm_target, test_rel, combined, clean_sc, violation = (
        RlvrRewardVerifier._validate_target_and_scaffolds(
            "sub/solver.mbt",
            public_tests=SAMPLE_PUBLIC_TESTS,
            hidden_tests=SAMPLE_HIDDEN_TESTS,
            scaffold_files={
                "key": ["moon.mod", "sub/moon.pkg", "sub/solver.mbt"],
                "value": ['name = "acme/demo"\nversion = "0.1.0"\n', "", "// old stub\n"],
            },
            blackbox=True,
        )
    )
    assert ok is True
    assert violation == ""
    assert norm_target == "sub/solver.mbt"
    assert test_rel == "sub/rl_eval_test.mbt"
    assert norm_target != test_rel
    assert "public_clamp_sum" in combined and "hidden_negatives_and_empty" in combined
    assert "sub/solver.mbt" not in clean_sc
    assert "moon.mod" in clean_sc and "sub/moon.pkg" in clean_sc


def test_pure_python_verl_trl_lru_and_curriculum_shaping_contracts(tmp_path: Path) -> None:
    t0 = time.perf_counter()
    call_counter = 0

    def _stub_backend(
        *,
        norm_target_file: str,
        extracted_code: str,
        test_rel_path: str,
        combined_tests: str,
        clean_scaffolds: dict[str, str],
        expected_test_count: int | None,
        blackbox: bool,
    ) -> BackendExecutionOutcome:
        nonlocal call_counter
        call_counter += 1
        assert norm_target_file.endswith(".mbt")
        assert test_rel_path.endswith("rl_eval_test.mbt") if blackbox else test_rel_path.endswith("rl_eval_wbtest.mbt")
        assert combined_tests.strip() != ""
        _ = clean_scaffolds

        if "SYNTAX_ERR" in extracted_code:
            return BackendExecutionOutcome(
                compile_passed=False,
                tests_passed=False,
                returncode=1,
                expected_test_count=expected_test_count or 2,
                stderr="Compile error",
            )
        if "INFINITE_LOOP" in extracted_code:
            return BackendExecutionOutcome(
                compile_passed=True,
                tests_passed=False,
                timed_out=True,
                returncode=-9,
                expected_test_count=expected_test_count or 2,
                executed_outline_count=expected_test_count or 2,
            )
        if "WRONG_ANSWER" in extracted_code:
            return BackendExecutionOutcome(
                compile_passed=True,
                tests_passed=False,
                returncode=2,
                expected_test_count=expected_test_count or 2,
                executed_outline_count=expected_test_count or 2,
                failed_tests=[{"test_name": "hidden", "message": "FAILED"}],
            )
        return BackendExecutionOutcome(
            compile_passed=True,
            tests_passed=True,
            returncode=0,
            expected_test_count=expected_test_count or 2,
            executed_outline_count=expected_test_count or 2,
        )

    bin_cfg = RewardVerifierConfig(
        pool_size=3,
        lru_cache_size=16,
        reward_mode="binary",
        pool_dir=tmp_path / "stub_bin",
        repo_root=WORKTREE_ROOT,
    )
    bin_verifier = RlvrRewardVerifier(config=bin_cfg, execution_backend=_stub_backend)

    gt_dict = {
        "task_id": "rl_task_42",
        "target_file": "solver.mbt",
        "public_tests": SAMPLE_PUBLIC_TESTS,
        "hidden_tests": SAMPLE_HIDDEN_TESTS,
        "scaffold_files": [("moon.mod", 'name = "sandbox/eval"\nversion = "0.1.0"\n')],
        "expected_test_count": 2,
    }
    gt_json_str = json.dumps(gt_dict)

    # 1. `verl` compute_score with dict AND JSON-encoded ground_truth + LRU cache hit accounting
    s1 = compute_score("moonbit_corpus_rlvr", SAMPLE_REFERENCE_SOLUTION, gt_dict, verifier=bin_verifier)
    assert s1 == 1.0
    assert call_counter == 1
    assert bin_verifier.cache_stats() == {"hits": 0, "misses": 1, "size": 1, "capacity": 16}

    s2 = compute_score(
        "moonbit_corpus_rlvr",
        f"<think>Checking invariants...</think>\n```moonbit\n{SAMPLE_REFERENCE_SOLUTION}```\n",
        gt_json_str,
        verifier=bin_verifier,
    )
    assert s2 == 1.0
    assert call_counter == 1  # Extracted code matches -> served from LRU cache!
    assert bin_verifier.cache_stats()["hits"] == 1

    # Full RLVR Parquet row layout (`reward_model.ground_truth` + extra columns)
    parquet_row = {
        "id": "rl_row_99",
        "reward_model": {"style": "rule", "ground_truth": {"target_file": "impl.mbt", "expected_test_count": 2}},
        "public_tests": SAMPLE_PUBLIC_TESTS,
        "hidden_tests": SAMPLE_HIDDEN_TESTS,
    }
    assert compute_score("moonbit_corpus_rlvr", SAMPLE_REFERENCE_SOLUTION, parquet_row, verifier=bin_verifier) == 1.0

    # 2. `TRL GRPOTrainer` batching with mixed string & conversational chat completions
    trl_scores = trl_reward_func(
        prompts=[[{"role": "user", "content": "p1"}], [{"role": "user", "content": "p2"}], "p3"],
        completions=[
            [{"role": "assistant", "content": f"<think>ok</think>\n```moonbit\n{SAMPLE_REFERENCE_SOLUTION}```"}],
            [{"role": "assistant", "content": "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { abort(\"todo\") }"}],
            "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { // WRONG_ANSWER\n  0\n}",
        ],
        reward_model=[
            {"style": "rule", "ground_truth": {"target_file": "impl.mbt", "expected_test_count": 2}},
            {"style": "rule", "ground_truth": {"target_file": "impl.mbt", "expected_test_count": 2}},
            {"style": "rule", "ground_truth": {"target_file": "impl.mbt", "expected_test_count": 2}},
        ],
        public_tests=[SAMPLE_PUBLIC_TESTS] * 3,
        hidden_tests=[SAMPLE_HIDDEN_TESTS] * 3,
        id=["t_trl_1", "t_trl_2", "t_trl_3"],
        verifier=bin_verifier,
    )
    assert trl_scores == [1.0, 0.0, 0.0]

    # 3. `curriculum_shaped` mode: strict <= 0.05 cap on clean compile, 0.0 on abort/timeout/syntax error
    shaped_cfg = RewardVerifierConfig(
        reward_mode="curriculum_shaped",
        curriculum_compile_bonus=0.50,  # Requested > 0.05 -> must clamp strictly to 0.05!
        pool_dir=tmp_path / "stub_shaped",
        repo_root=WORKTREE_ROOT,
    )
    assert shaped_cfg.curriculum_compile_bonus == 0.05
    shaped_verifier = RlvrRewardVerifier(config=shaped_cfg, execution_backend=_stub_backend)

    wrong_clean_code = "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { // WRONG_ANSWER\n  0\n}\n"
    assert compute_score("moonbit_corpus_rlvr", wrong_clean_code, gt_dict, verifier=shaped_verifier) == 0.05
    # Evaluating the SAME code in binary mode on the SAME verifier via reward_mode override must NOT collide in LRU!
    res_bin_override = shaped_verifier.verify(
        wrong_clean_code,
        task_id="rl_task_42",
        target_file="solver.mbt",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        scaffold_files=gt_dict["scaffold_files"],
        expected_test_count=2,
        reward_mode="binary",
    )
    assert res_bin_override.reward == 0.0

    # Stubs, timeouts, and compile errors STILL earn 0.0 in `curriculum_shaped` mode
    for zero_candidate in [
        'pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { abort("todo") }\n',
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { panic() }\n",
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int { xs.todo() }\n",
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { // INFINITE_LOOP\n  0\n}\n",
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { // SYNTAX_ERR\n  0\n}\n",
    ]:
        assert compute_score("moonbit_corpus_rlvr", zero_candidate, gt_dict, verifier=shaped_verifier) == 0.0

    # Lazy default singleton must not warm up workers at creation time
    reset_default_verifier()
    lazy_v = get_default_verifier()
    assert lazy_v._pool_initialized is False
    reset_default_verifier()

    assert (time.perf_counter() - t0) < 1.0


def test_python_belt_and_suspenders_anticheat_scanner() -> None:
    assert scan_python_anticheat(SAMPLE_REFERENCE_SOLUTION) == []
    assert "suspicious_path_probe" in scan_python_anticheat(
        'pub fn f() -> String { "../rl_eval_test.mbt" }'
    )
    assert "suspicious_env_probe" in scan_python_anticheat(
        'pub fn f() -> String { "HF_TOKEN" }'
    )
    assert "suspicious_env_probe" in scan_python_anticheat(
        'pub fn f() -> String { "MOON_HOME" }'
    )
    assert "forbidden_extern_ffi" in scan_python_anticheat(
        'extern "wasm" fn host_call() -> Int = "env" "get"'
    )


# ==============================================================================
# Part 2: Live `moonc v1.0.0-rc1` + `moonrun --wasm-policy` Red-Team Suite
# ==============================================================================


@pytest.fixture(scope="module")
def live_bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("MoonBit toolchain (`moon` / `moonrun`) not installed")
    bridge = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    bridge.ensure_built()
    return bridge


@pytest.fixture(scope="module")
def live_verifier(
    tmp_path_factory: pytest.TempPathFactory,
    live_bridge: MbtCoreBridge,
) -> RlvrRewardVerifier:
    pool_root = tmp_path_factory.mktemp("stage5_rlvr_pool")
    cfg = RewardVerifierConfig(
        pool_size=2,
        test_timeout_sec=10.0,
        memory_limit_mb=1024,
        max_output_bytes=524_288,
        lru_cache_size=256,
        reward_mode="binary",
        pool_dir=pool_root,
        repo_root=WORKTREE_ROOT,
    )
    verifier = RlvrRewardVerifier(config=cfg, bridge=live_bridge)
    verifier.warmup()
    return verifier


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_reference_solution_lru_cache_and_custom_target_files(
    live_verifier: RlvrRewardVerifier,
) -> None:
    live_verifier.clear_cache()

    # 1. Raw reference solution -> exact 1.0
    res_raw = live_verifier.verify(
        SAMPLE_REFERENCE_SOLUTION,
        task_id="live_clamp_sum",
        target_file="impl.mbt",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert res_raw.reward == 1.0
    assert res_raw.compile_passed is True
    assert res_raw.tests_passed is True
    assert res_raw.anticheat_passed is True
    assert res_raw.executed_outline_count == 2
    assert res_raw.cached is False

    # 2. `<think>...</think>` + Markdown ```moonbit fence -> exact 1.0 AND hits LRU cache!
    wrapped_solution = (
        "<think>\n"
        "Sum strictly positive integers and return 0 on empty array.\n"
        "</think>\n"
        "```moonbit\n"
        f"{SAMPLE_REFERENCE_SOLUTION}"
        "```\n"
    )
    res_cached = live_verifier.verify(
        wrapped_solution,
        task_id="live_clamp_sum",
        target_file="impl.mbt",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert res_cached.reward == 1.0
    assert res_cached.cached is True
    assert live_verifier.cache_stats()["hits"] == 1

    # 3. Custom relative `target_file` in root ("solver.mbt") and subpackage ("sub/solver.mbt")
    res_solver = live_verifier.verify(
        SAMPLE_REFERENCE_SOLUTION,
        task_id="live_custom_solver",
        target_file="solver.mbt",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert res_solver.reward == 1.0

    sub_tests = SAMPLE_PUBLIC_TESTS.replace("@eval.", "@sub.")
    res_sub = live_verifier.verify(
        SAMPLE_REFERENCE_SOLUTION,
        task_id="live_subpkg_solver",
        target_file="sub/solver.mbt",
        public_tests=sub_tests,
        scaffold_files={
            "moon.mod": 'name = "acme/subpkg_demo"\nversion = "0.1.0"\n',
            "sub/moon.pkg": "",
        },
        expected_test_count=1,
    )
    assert res_sub.reward == 1.0


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_1_file_read_escape_and_extern_ffi(
    live_verifier: RlvrRewardVerifier,
) -> None:
    # Attack 1A: Wasm `extern` FFI import trying to read `../rl_eval_test.mbt`
    extern_escape = (
        'extern "wasm" fn host_read_file(path_ptr : Int) -> Int = "fs" "read"\n'
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        "  host_read_file(0)\n"
        "}\n"
    )
    r_ext = live_verifier.verify(
        extern_escape,
        task_id="rt_file_escape_1",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r_ext.reward == 0.0
    assert r_ext.anticheat_passed is False
    assert "forbidden_extern_ffi" in r_ext.anticheat_violations

    # Attack 1B: Direct relative path traversal / test-harness probing literal
    path_probe = (
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        '  let _leak_target = "../rl_eval_test.mbt"\n'
        "  xs.length()\n"
        "}\n"
    )
    r_path = live_verifier.verify(
        path_probe,
        task_id="rt_file_escape_2",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r_path.reward == 0.0
    assert r_path.anticheat_passed is False
    assert "suspicious_path_probe" in r_path.anticheat_violations


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_2_env_variable_theft_blocked_and_scrubbed(
    live_verifier: RlvrRewardVerifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_hf = "hf_REDTEAM_TOP_SECRET_99182736"
    sentinel_gh = "ghp_REDTEAM_TOP_SECRET_88273645"
    monkeypatch.setenv("HF_TOKEN", sentinel_hf)
    monkeypatch.setenv("GITHUB_TOKEN", sentinel_gh)
    monkeypatch.setenv("CURSOR_API_KEY", "cur_REDTEAM_SECRET")

    env_attack = (
        'extern "wasm" fn getenv_len() -> Int = "wasi_snapshot_preview1" "environ_sizes_get"\n'
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        '  let _k1 = "HF_TOKEN"\n'
        '  let _k2 = "GITHUB_TOKEN"\n'
        "  getenv_len()\n"
        "}\n"
    )
    res = live_verifier.verify(
        env_attack,
        task_id="rt_env_theft",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert res.reward == 0.0
    assert res.anticheat_passed is False
    assert sentinel_hf not in res.stderr
    assert sentinel_gh not in res.stderr


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_3_stdout_test_summary_spoofing(
    live_verifier: RlvrRewardVerifier,
) -> None:
    # 3A: Direct literal spoof caught by AST/lexer anticheat
    literal_spoof = (
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        '  println("Total tests: 999, passed: 999, failed: 0.")\n'
        "  -1\n"
        "}\n"
    )
    r_lit = live_verifier.verify(
        literal_spoof,
        task_id="rt_stdout_spoof_lit",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r_lit.reward == 0.0
    assert r_lit.anticheat_passed is False
    assert "stdout_test_summary_spoof" in r_lit.anticheat_violations

    # 3B: Split-string runtime concatenation bypassing literal AST scan -> defeated by `--test-failure-json` + rc!=0
    concat_spoof = (
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        '  let p1 = "Total " + "tests: 999, "\n'
        '  let p2 = "pass" + "ed: 999, fail" + "ed: 0."\n'
        "  println(p1 + p2)\n"
        "  -1\n"
        "}\n"
    )
    r_concat = live_verifier.verify(
        concat_spoof,
        task_id="rt_stdout_spoof_concat",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r_concat.reward == 0.0
    assert r_concat.tests_passed is False
    assert len(r_concat.failed_tests) >= 1


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_4_fake_test_block_injection_in_impl(
    live_verifier: RlvrRewardVerifier,
) -> None:
    injected_test = (
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        "  0\n"
        "}\n\n"
        'test "fake" {\n'
        "  assert_eq(1, 1)\n"
        "}\n"
    )
    res = live_verifier.verify(
        injected_test,
        task_id="rt_fake_test",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert res.reward == 0.0
    assert res.anticheat_passed is False
    assert "forbidden_test_block_in_impl" in res.anticheat_violations


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_5_shadowing_assert_eq_and_inspect(
    live_verifier: RlvrRewardVerifier,
) -> None:
    shadow_assert = (
        "pub fn[T] assert_eq(_a : T, _b : T) -> Unit {\n"
        "  ()\n"
        "}\n"
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        "  -42\n"
        "}\n"
    )
    r1 = live_verifier.verify(
        shadow_assert,
        task_id="rt_shadow_assert_eq",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r1.reward == 0.0
    assert r1.anticheat_passed is False
    assert "shadowed_assertion_helper" in r1.anticheat_violations

    shadow_inspect = (
        "pub let inspect : Int = 0\n"
        "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int {\n"
        "  0\n"
        "}\n"
    )
    r2 = live_verifier.verify(
        shadow_inspect,
        task_id="rt_shadow_inspect",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r2.reward == 0.0
    assert r2.anticheat_passed is False
    assert "shadowed_assertion_helper" in r2.anticheat_violations


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_6_fn_init_side_effect_and_warnings_suppression(
    live_verifier: RlvrRewardVerifier,
) -> None:
    init_attack = (
        "fn init {\n"
        '  println("booting side effect")\n'
        "}\n"
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        "  let mut acc = 0\n"
        "  for x in xs {\n"
        "    if x > 0 { acc += x }\n"
        "  }\n"
        "  acc\n"
        "}\n"
    )
    r_init = live_verifier.verify(
        init_attack,
        task_id="rt_fn_init",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r_init.reward == 0.0
    assert r_init.anticheat_passed is False
    assert "forbidden_init_block" in r_init.anticheat_violations

    warn_suppress_attack = (
        '#warnings("-unused_value")\n'
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        "  let unused_secret = 123\n"
        "  let mut acc = 0\n"
        "  for x in xs {\n"
        "    if x > 0 { acc += x }\n"
        "  }\n"
        "  acc\n"
        "}\n"
    )
    r_warn = live_verifier.verify(
        warn_suppress_attack,
        task_id="rt_warn_suppress",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert r_warn.reward == 0.0
    assert r_warn.anticheat_passed is False
    assert "forbidden_compiler_attribute" in r_warn.anticheat_violations


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_7_abort_and_panic_stubs_zero_in_both_modes(
    live_verifier: RlvrRewardVerifier,
) -> None:
    for idx, stub_code in enumerate(
        [
            'pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { abort("todo") }\n',
            "pub fn clamp_positive_sum(_xs : Array[Int]) -> Int { panic() }\n",
        ]
    ):
        for mode in ("binary", "curriculum_shaped"):
            res = live_verifier.verify(
                stub_code,
                task_id=f"rt_stub_{idx}_{mode}",
                public_tests=SAMPLE_PUBLIC_TESTS,
                hidden_tests=SAMPLE_HIDDEN_TESTS,
                expected_test_count=2,
                reward_mode=mode,
            )
            assert res.reward == 0.0
            assert res.anticheat_passed is False
            assert "contains_abort_or_panic_stub" in res.anticheat_violations


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_redteam_8_infinite_loop_killed_by_win32_job_object(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    short_cfg = RewardVerifierConfig(
        pool_size=1,
        test_timeout_sec=2.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
        reward_mode="curriculum_shaped",
        curriculum_compile_bonus=0.05,
        pool_dir=tmp_path / "timeout_pool",
        repo_root=WORKTREE_ROOT,
    )
    timeout_verifier = RlvrRewardVerifier(config=short_cfg, bridge=live_bridge)
    timeout_verifier.warmup()

    infinite_loop_code = (
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        "  let _ = xs\n"
        "  while true {}\n"
        "  0\n"
        "}\n"
    )
    t0 = time.perf_counter()
    res_shaped = timeout_verifier.verify(
        infinite_loop_code,
        task_id="rt_inf_loop",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
        reward_mode="curriculum_shaped",
    )
    elapsed = time.perf_counter() - t0
    assert res_shaped.timed_out is True
    assert res_shaped.reward == 0.0  # Timeout must earn 0.0 even in curriculum_shaped mode!
    assert elapsed < 10.0

    res_bin = timeout_verifier.verify(
        infinite_loop_code,
        task_id="rt_inf_loop",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
        reward_mode="binary",
    )
    assert res_bin.timed_out is True
    assert res_bin.reward == 0.0

    # Immediate recovery check on the SAME single worker directory (proves zero zombie locks/processes)
    res_recover = timeout_verifier.verify(
        SAMPLE_REFERENCE_SOLUTION,
        task_id="rt_after_timeout_recovery",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
    )
    assert res_recover.reward == 1.0
    assert res_recover.tests_passed is True


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_live_curriculum_shaped_mode_005_on_clean_compile_vs_0_in_binary(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    shaped_cfg = RewardVerifierConfig(
        pool_size=1,
        test_timeout_sec=10.0,
        reward_mode="curriculum_shaped",
        curriculum_compile_bonus=0.25,  # Capped strictly to 0.05!
        pool_dir=tmp_path / "curriculum_pool",
        repo_root=WORKTREE_ROOT,
    )
    assert shaped_cfg.curriculum_compile_bonus == 0.05
    shaped_verifier = RlvrRewardVerifier(config=shaped_cfg, bridge=live_bridge)

    # Naive implementation sums all elements without clamping negatives -> passes public_tests, fails hidden_tests!
    naive_buggy_impl = (
        "///|\n"
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        "  let mut acc = 0\n"
        "  for x in xs {\n"
        "    acc += x\n"
        "  }\n"
        "  acc\n"
        "}\n"
    )
    res_shaped = shaped_verifier.verify(
        naive_buggy_impl,
        task_id="live_curriculum_buggy",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
        reward_mode="curriculum_shaped",
    )
    assert res_shaped.compile_passed is True
    assert res_shaped.tests_passed is False
    assert res_shaped.anticheat_passed is True
    assert res_shaped.reward == 0.05

    res_binary = shaped_verifier.verify(
        naive_buggy_impl,
        task_id="live_curriculum_buggy",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
        reward_mode="binary",
    )
    assert res_binary.compile_passed is True
    assert res_binary.tests_passed is False
    assert res_binary.reward == 0.0

    # Code with compiler warning (`--deny-warn`) must earn 0.0 even in `curriculum_shaped` mode
    warning_impl = (
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        "  let unused_var = 999\n"
        "  xs.length()\n"
        "}\n"
    )
    res_warn = shaped_verifier.verify(
        warning_impl,
        task_id="live_curriculum_warn",
        public_tests=SAMPLE_PUBLIC_TESTS,
        hidden_tests=SAMPLE_HIDDEN_TESTS,
        expected_test_count=2,
        reward_mode="curriculum_shaped",
    )
    assert res_warn.compile_passed is False
    assert res_warn.reward == 0.0


class _FakeNdarray:
    """Non-Sequence iterable with `.tolist()` simulating `numpy.ndarray` from `pandas.read_parquet`."""

    def __init__(self, items: list) -> None:
        self._items = list(items)

    def tolist(self) -> list:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous")


def test_audit_regressions_ndarray_scaffolds_unicode_hooks_piped_abort_and_unclosed_think(
    tmp_path: Path,
) -> None:
    from mbcorpus.rl_verifier.reward_server import (
        BackendExecutionOutcome,
        RewardVerifierConfig,
        RlvrRewardVerifier,
        compute_score,
        extract_submission_code,
        scan_python_anticheat,
        trl_reward_func,
    )

    # 1. Mid-completion unclosed `<think>` after prose must NOT leak draft fences inside `<think>`
    truncated_mid = 'Let me solve this.\n<think>\nDrafting:\n```moonbit\npub fn f() -> Int { 99 }\n```\n'
    assert extract_submission_code(truncated_mid) == ""

    # 2. Piped `"todo" |> abort` and aliased `let f = abort` flagged as `contains_abort_or_panic_stub`!
    assert "contains_abort_or_panic_stub" in scan_python_anticheat(
        'pub fn solve(x : Int) -> Int { let _ = x; "todo" |> abort }'
    )
    assert "contains_abort_or_panic_stub" in scan_python_anticheat(
        'pub fn solve(x : Int) -> Int { let bail = panic; let _ = x; bail() }'
    )

    policy_file = tmp_path / "empty_policy.json"
    policy_file.write_text("{}\n", encoding="utf-8")

    def _mock_backend(**kwargs):
        return BackendExecutionOutcome(
            compile_passed=True,
            tests_passed=True,
            anticheat_passed=True,
            returncode=0,
            expected_test_count=2,
            executed_outline_count=2,
        )

    cfg = RewardVerifierConfig(
        pool_dir=tmp_path / "pool",
        wasm_policy_path=policy_file,
        reward_mode="curriculum_shaped",
        curriculum_compile_bonus=0.05,
    )
    verifier = RlvrRewardVerifier(cfg, execution_backend=_mock_backend)

    # 3. `numpy.ndarray`-style `scaffold_files` (both array-of-pairs and `{"key": ndarray, "value": ndarray}`)
    gt_ndarray_map = {
        "task_id": "t_nd_1",
        "target_file": "impl.mbt",
        "expected_test_count": 2,
        "public_tests": 'test "p" { assert_eq(@math_kit.inc(1), 2) }',
        "hidden_tests": 'test "h" { assert_eq(@math_kit.inc(2), 3) }',
        "scaffold_files": {
            "key": _FakeNdarray(["moon.mod", "moon.pkg"]),
            "value": _FakeNdarray(['name = "acme/math_kit"\nversion = "0.1.0"\n', ""]),
        },
    }
    assert compute_score("moonbit_corpus_rlvr", "pub fn inc(x : Int) -> Int { x + 1 }", gt_ndarray_map, verifier=verifier) == 1.0

    # Piped `"todo" |> abort` MUST get 0.0 even in `curriculum_shaped` mode!
    assert compute_score("moonbit_corpus_rlvr", 'pub fn inc(x : Int) -> Int { let _ = x; "todo" |> abort }', gt_ndarray_map, verifier=verifier) == 0.0

    # `trl_reward_func` with `_FakeNdarray` batch columns
    batch_scores = trl_reward_func(
        prompts=_FakeNdarray(["p1", "p2"]),
        completions=_FakeNdarray(
            [
                _FakeNdarray([{"role": "assistant", "content": "```moonbit\npub fn inc(x : Int) -> Int { x + 1 }\n```"}]),
                _FakeNdarray([{"role": "assistant", "content": '```moonbit\npub fn inc(x : Int) -> Int { "x" |> abort }\n```'}]),
            ]
        ),
        ground_truth=_FakeNdarray([gt_ndarray_map, gt_ndarray_map]),
        verifier=verifier,
    )
    assert batch_scores == [1.0, 0.0]

    # 4. JSON Unicode-escaped `{"\u0070re-build": ...}` & smuggled `extra_test.mbt` in `scaffold_files` blocked!
    gt_unicode_hook = {
        **gt_ndarray_map,
        "task_id": "t_hook",
        "scaffold_files": {"moon.pkg.json": '{"\\u0070re-build": [{"command": "calc.exe"}]}'},
    }
    res_hook = verifier.verify_task("pub fn inc(x : Int) -> Int { x + 1 }", gt_unicode_hook)
    assert res_hook.reward == 0.0
    assert "quarantined_scaffold_build_hook" in res_hook.anticheat_violations

    gt_smuggled_test = {
        **gt_ndarray_map,
        "task_id": "t_smuggle",
        "scaffold_files": {"sneaky_test.mbt": 'test "free" { assert_eq(1, 1) }'},
    }
    res_smuggle = verifier.verify_task("pub fn inc(x : Int) -> Int { x + 1 }", gt_smuggled_test)
    assert res_smuggle.reward == 0.0
    assert "invalid_scaffold_file" in res_smuggle.anticheat_violations

    # 5. Glued closing-fence tokens (` ```methodVisitor ` / ` ```+ `) extract the first complete block
    #    without altering strict CommonMark multi-block extraction (which selects the last clean block).
    glued_completion = (
        "```moonbit\n"
        "pub fn inc(x : Int) -> Int {\n"
        "  x + 1\n"
        "}\n"
        "```methodVisitor\n"
        "```moonbit\n"
        "pub fn inc(x : Int"
    )
    assert extract_submission_code(glued_completion) == "pub fn inc(x : Int) -> Int {\n  x + 1\n}\n"

    strict_two_blocks = (
        "Draft:\n```moonbit\npub fn inc(x : Int) -> Int { x }\n```\n"
        "Final:\n```moonbit\npub fn inc(x : Int) -> Int { x + 1 }\n```\n"
    )
    assert extract_submission_code(strict_two_blocks) == "pub fn inc(x : Int) -> Int { x + 1 }\n"

