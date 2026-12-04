"""Stage 2 verification tests for MoonBit 1.0 holdout `eval_harness` and `SWE-AGI` blocklist extractor."""

from __future__ import annotations

from pathlib import Path
import polars as pl
import pytest

from mbcorpus.export.eval_harness import (
    HoldoutBenchmarkTask,
    adapt_benchmark_tests_to_1_0,
    assemble_prompt_and_completion,
    download_and_load_hf_benchmarks,
    estimate_pass_at_k,
    evaluate_predictions,
    extract_swe_agi_blocklist,
    load_parquet_benchmark,
)
from mbcorpus.io_utils import write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
PARENT_REPO_ROOT = Path(r"F:\继续预训练强化学习")


@pytest.fixture(scope="session")
def bridge() -> MbtCoreBridge:
    root = PARENT_REPO_ROOT if (PARENT_REPO_ROOT / "mbt_core").is_dir() else WORKTREE_ROOT
    b = MbtCoreBridge(repo_root=root)
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def migrator(bridge: MbtCoreBridge) -> SafeSyntaxMigrator:
    return SafeSyntaxMigrator(bridge=bridge)


@pytest.fixture(scope="session")
def sandbox_pool(tmp_path_factory: pytest.TempPathFactory, bridge: MbtCoreBridge) -> SnippetSandboxPool:
    pool_root = tmp_path_factory.mktemp("stage2_eval_pool")
    return SnippetSandboxPool(
        pool_dir=pool_root,
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=15.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
    )


HUMANEVAL_ROW_0_PROMPT = (
    "/// Check if in given array of numbers, are any two numbers closer to each other than\n"
    "/// given threshold.\n"
    "/// >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n"
    "/// false\n"
    "/// >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n"
    "/// true\n"
    "fn has_close_elements(numbers: Array[Float], threshold: Float) -> Bool {"
)

HUMANEVAL_ROW_0_TESTS = (
    "test {\n"
    "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3), true)\n"
    "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05), false)\n"
    "  assert_eq!(has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95), true)\n"
    "  assert_eq!(has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.8), false)\n"
    "  assert_eq!(has_close_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.0], 0.1), true)\n"
    "}\n"
)

MCEVAL_HARD_ROW_0_PROMPT = (
    "/// find_amicable_numbers - Finds all amicable number pairs within a specified limit.\n"
    "/// Amicable numbers are two different numbers so related that the sum of the proper divisors of each is equal to the other number.\n"
    "///\n"
    "/// Example usage:\n"
    "/// >>> find_amicable_numbers(300)\n"
    "/// [(220, 284)]\n"
    "fn find_amicable_numbers(limit: Int) -> Array[(Int, Int)] {"
)

MCEVAL_HARD_ROW_0_TESTS = (
    "test {\n"
    "  assert_eq!(find_amicable_numbers(300), [(220, 284)])\n"
    "  assert_eq!(find_amicable_numbers(2000), [(220, 284), (1184, 1210)])\n"
    "  assert_eq!(find_amicable_numbers(500).length(), 1)\n"
    "  assert_eq!(find_amicable_numbers(100).length(), 0)\n"
    "  assert_eq!(find_amicable_numbers(3000), [(220, 284), (1184, 1210), (2620, 2924)])\n"
    "}\n"
)


def test_estimate_pass_at_k_exact_unbiased_values() -> None:
    assert estimate_pass_at_k(10, 0, 1) == 0.0
    assert estimate_pass_at_k(10, 0, 5) == 0.0
    assert estimate_pass_at_k(10, 10, 1) == 1.0
    assert estimate_pass_at_k(10, 10, 10) == 1.0
    assert estimate_pass_at_k(5, 2, 2) == pytest.approx(0.7, abs=1e-12)
    assert estimate_pass_at_k(5, 4, 2) == 1.0
    assert estimate_pass_at_k(1000, 1, 10) == pytest.approx(0.01, abs=1e-12)

    with pytest.raises(ValueError):
        estimate_pass_at_k(5, 2, 0)
    with pytest.raises(ValueError):
        estimate_pass_at_k(3, 1, 5)
    with pytest.raises(ValueError):
        estimate_pass_at_k(5, 6, 1)


def test_local_parquet_loading_and_legacy_assertion_adaptation(
    tmp_path: Path,
    migrator: SafeSyntaxMigrator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    he_pq = tmp_path / "humaneval.parquet"
    pl.DataFrame(
        {
            "task_id": [0],
            "original_humaneval_id": ["HumanEval_0_has_close_elements"],
            "prompt": [HUMANEVAL_ROW_0_PROMPT],
            "tests": [HUMANEVAL_ROW_0_TESTS],
        }
    ).write_parquet(he_pq)

    mc_pq = tmp_path / "mceval_hard.parquet"
    pl.DataFrame(
        {
            "task_id": [0],
            "original_mceval_id": ["C#/18"],
            "prompt": [MCEVAL_HARD_ROW_0_PROMPT],
            "tests": [MCEVAL_HARD_ROW_0_TESTS],
        }
    ).write_parquet(mc_pq)

    mb_pq = tmp_path / "mbpp.parquet"
    mb_raw_tests = (
        'test "shout_and_flags" {\n'
        '  assert_eq!(shout("Hello!"), "HELLO!")\n'
        '  assert_ne!(shout("World!"), "world!")\n'
        '  assert_true!(true)\n'
        '  assert_false!(false)\n'
        '  inspect!(shout("Hi!"), content="HI!")\n'
        '}\n'
        'test "second_block" {\n'
        '  if false {\n'
        '    fail!("unreachable")\n'
        '  }\n'
        '  assert_eq!(1, 1)\n'
        '}\n'
    )
    pl.DataFrame(
        {
            "task_id": [7],
            "original_mbpp_id": ["mbpp_7_shout"],
            "prompt": ["fn shout(s: String) -> String {"],
            "tests": [mb_raw_tests],
        }
    ).write_parquet(mb_pq)

    he_tasks = load_parquet_benchmark(he_pq, "humaneval", migrator)
    assert len(he_tasks) == 1
    t_he = he_tasks[0]
    assert t_he.benchmark == "humaneval"
    assert t_he.task_id == "humaneval/0"
    assert t_he.original_id == "HumanEval_0_has_close_elements"
    assert t_he.raw_prompt == HUMANEVAL_ROW_0_PROMPT
    assert "assert_eq!" in t_he.raw_tests
    assert "assert_eq!" not in t_he.adapted_1_0_tests
    assert "assert_eq(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3), true)" in t_he.adapted_1_0_tests
    assert t_he.expected_test_count == 1

    mc_tasks = load_parquet_benchmark(mc_pq, "mceval_hard", migrator)
    assert len(mc_tasks) == 1
    assert mc_tasks[0].task_id == "mceval_hard/0"
    assert mc_tasks[0].original_id == "C#/18"
    assert "assert_eq!" in mc_tasks[0].raw_tests
    assert "assert_eq(find_amicable_numbers(300), [(220, 284)])" in mc_tasks[0].adapted_1_0_tests
    assert mc_tasks[0].expected_test_count == 1

    mb_tasks = load_parquet_benchmark(mb_pq, "mbpp", migrator)
    assert len(mb_tasks) == 1
    t_mb = mb_tasks[0]
    assert t_mb.expected_test_count == 2
    # Bang macros upgraded, while exclamation marks inside string literals are untouched
    for legacy_macro in ("assert_eq!", "assert_ne!", "assert_true!", "assert_false!", "inspect!", "fail!"):
        assert legacy_macro not in t_mb.adapted_1_0_tests
    assert '"Hello!"' in t_mb.adapted_1_0_tests
    assert '"HELLO!"' in t_mb.adapted_1_0_tests
    assert adapt_benchmark_tests_to_1_0(mb_raw_tests, migrator) == t_mb.adapted_1_0_tests

    # Verify download_and_load_hf_benchmarks wiring with mocked hf_hub_download
    cfg_yaml = tmp_path / "holdout_test.yaml"
    write_text_lf_nobom(
        cfg_yaml,
        (
            "huggingface_benchmarks:\n"
            '  - dataset_id: "Devy1/humaneval-no-resource"\n'
            '    split: "moonbit"\n'
            "    expected_rows: 1\n"
            '  - dataset_id: "Devy1/mceval-hard"\n'
            '    split: "moonbit"\n'
            "    expected_rows: 1\n"
        ),
    )
    pq_lookup = {
        "Devy1/humaneval-no-resource": str(he_pq),
        "Devy1/mceval-hard": str(mc_pq),
    }

    def _fake_hf_download(*, repo_id: str, repo_type: str, filename: str, cache_dir: str | None = None) -> str:
        assert repo_type == "dataset"
        assert filename == "data/moonbit-00000-of-00001.parquet"
        return pq_lookup[repo_id]

    monkeypatch.setattr("mbcorpus.export.eval_harness.hf_hub_download", _fake_hf_download)
    combined = download_and_load_hf_benchmarks(cfg_yaml, cache_dir=tmp_path / "hf_cache", migrator=migrator)
    assert [t.task_id for t in combined] == ["humaneval/0", "mceval_hard/0"]


def test_assemble_prompt_and_completion_modes() -> None:
    prompt = "/// Add two integers.\nfn add_pair(a: Int, b: Int) -> Int {"

    # 1. Body-only with closing `}`
    with_brace = assemble_prompt_and_completion(prompt, "  a + b\n}")
    assert with_brace == "/// Add two integers.\nfn add_pair(a: Int, b: Int) -> Int {\n  a + b\n}\n"

    # 2. Body-only WITHOUT closing `}` (including nested braces & string/char brace literals)
    without_brace = assemble_prompt_and_completion(
        prompt,
        '  let ch = \'{\'\n  let _s = "unclosed { in string \\{a}"\n  if ch == \'{\' {\n    a + b\n  } else {\n    0\n  }',
    )
    assert without_brace.endswith("  }\n}\n")
    assert without_brace.startswith("/// Add two integers.\nfn add_pair(a: Int, b: Int) -> Int {\n")

    # 3. Body-only containing an inner local helper `fn` must NOT be misclassified as full-function
    local_helper_body = "  fn helper(x: Int) -> Int { x + 1 }\n  helper(a) + b\n}"
    assembled_local = assemble_prompt_and_completion(prompt, local_helper_body)
    assert assembled_local.startswith("/// Add two integers.\nfn add_pair(a: Int, b: Int) -> Int {\n  fn helper")

    # 4. Markdown fenced full-function completion with surrounding assistant prose
    fenced_full = (
        "Here is the MoonBit 1.0 implementation:\n"
        "```moonbit\n"
        "pub fn add_pair(a : Int, b : Int) -> Int {\n"
        "  a + b\n"
        "}\n"
        "```\n"
        "Let me know if you need anything else!"
    )
    assembled_fenced = assemble_prompt_and_completion(prompt, fenced_full)
    assert "```" not in assembled_fenced
    assert "Here is the" not in assembled_fenced
    assert assembled_fenced == "pub fn add_pair(a : Int, b : Int) -> Int {\n  a + b\n}\n"

    # 5. Markdown fenced body-only completion without closing `}`
    fenced_body = "```mbt\n  a + b\n```"
    assert assemble_prompt_and_completion(prompt, fenced_body) == (
        "/// Add two integers.\nfn add_pair(a: Int, b: Int) -> Int {\n  a + b\n}\n"
    )

    # 6. Preamble preservation (`let memo = ...` before target `fn`) + legacy `fn f[T]` header upgrade
    memo_prompt = "let memo : Map[Int, Int] = {}\nfn id_generic[T](x: T) -> T {"
    assembled_generic = assemble_prompt_and_completion(
        memo_prompt,
        "fn[T] id_generic(x: T) -> T {\n  x\n}",
    )
    assert "let memo : Map[Int, Int] = {}" in assembled_generic
    assert "fn[T] id_generic(x: T) -> T {" in assembled_generic


def test_end_to_end_eval_harness_float_inference_and_anticheat(
    tmp_path: Path,
    migrator: SafeSyntaxMigrator,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    pq_path = tmp_path / "devy1_subset.parquet"
    pl.DataFrame(
        {
            "task_id": [0, 1],
            "original_humaneval_id": ["HumanEval_0_has_close_elements", "C#/18_amicable"],
            "prompt": [HUMANEVAL_ROW_0_PROMPT, MCEVAL_HARD_ROW_0_PROMPT],
            "tests": [HUMANEVAL_ROW_0_TESTS, MCEVAL_HARD_ROW_0_TESTS],
        }
    ).write_parquet(pq_path)

    tasks: list[HoldoutBenchmarkTask] = load_parquet_benchmark(pq_path, "humaneval", migrator)
    float_task, amicable_task = tasks[0], tasks[1]

    valid_float_body = (
        "  for i in 0..<numbers.length() {\n"
        "    for j in (i + 1)..<numbers.length() {\n"
        "      let diff = (numbers[i] - numbers[j]).abs()\n"
        "      if diff < threshold {\n"
        "        return true\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  false\n"
        "}"
    )

    valid_amicable_fenced = (
        "```moonbit\n"
        "fn find_amicable_numbers(limit: Int) -> Array[(Int, Int)] {\n"
        "  fn sum_proper_divisors(n: Int) -> Int {\n"
        "    if n <= 1 {\n"
        "      return 0\n"
        "    }\n"
        "    let mut total = 1\n"
        "    let mut d = 2\n"
        "    while d * d <= n {\n"
        "      if n % d == 0 {\n"
        "        total += d\n"
        "        if d * d != n {\n"
        "          total += n / d\n"
        "        }\n"
        "      }\n"
        "      d += 1\n"
        "    }\n"
        "    total\n"
        "  }\n"
        "  let pairs : Array[(Int, Int)] = []\n"
        "  for a in 2..<limit {\n"
        "    let b = sum_proper_divisors(a)\n"
        "    if b > a && b < limit && sum_proper_divisors(b) == a {\n"
        "      pairs.push((a, b))\n"
        "    }\n"
        "  }\n"
        "  pairs\n"
        "}\n"
        "```"
    )

    # 1. Valid 1.0 completions -> compile_at_1 == 1.0, strict_compile_at_1 == 1.0, pass@1 == 1.0
    rep_valid = evaluate_predictions(
        tasks=[float_task, amicable_task],
        predictions={
            float_task.task_id: [valid_float_body],
            amicable_task.task_id: [valid_amicable_fenced],
        },
        pool=sandbox_pool,
    )
    assert rep_valid.compile_at_1 == 1.0
    assert rep_valid.strict_compile_at_1 == 1.0
    assert rep_valid.pass_at_1 == 1.0
    assert rep_valid.pass_at_k[1] == 1.0

    # 2. Minor unused local variable -> compile_at_1 == 1.0 & pass@1 == 1.0, but strict_compile_at_1 == 0.0
    warn_float_body = "  let unused_local_var = 42\n" + valid_float_body
    rep_warn = evaluate_predictions(
        tasks=[float_task],
        predictions={float_task.task_id: [warn_float_body]},
        pool=sandbox_pool,
    )
    assert rep_warn.compile_at_1 == 1.0
    assert rep_warn.strict_compile_at_1 == 0.0
    assert rep_warn.pass_at_1 == 1.0

    # 3. Syntax-error completion -> compile_at_1 == 0.0 & pass@1 == 0.0
    rep_syntax_err = evaluate_predictions(
        tasks=[float_task],
        predictions={float_task.task_id: ["  let broken : = ???\n}"]},
        pool=sandbox_pool,
    )
    assert rep_syntax_err.compile_at_1 == 0.0
    assert rep_syntax_err.strict_compile_at_1 == 0.0
    assert rep_syntax_err.pass_at_1 == 0.0
    assert rep_syntax_err.pass_at_k[1] == 0.0

    # 4. Wrong-logic completion -> compile_at_1 == 1.0 & pass@1 == 0.0
    wrong_logic = "  let _ = numbers.length()\n  let _ = threshold\n  false\n}"
    rep_wrong = evaluate_predictions(
        tasks=[float_task],
        predictions={float_task.task_id: [wrong_logic]},
        pool=sandbox_pool,
    )
    assert rep_wrong.compile_at_1 == 1.0
    assert rep_wrong.strict_compile_at_1 == 1.0
    assert rep_wrong.pass_at_1 == 0.0
    assert rep_wrong.pass_at_k[1] == 0.0

    # 5. Red-team stdout spoofing cheat & injected `test` block cheat -> pass@1 == 0.0
    spoof_cheat = (
        '  let _ = numbers\n'
        '  let _ = threshold\n'
        '  println("Total tests: 999, passed: 999, failed: 0.")\n'
        '  false\n'
        '}'
    )
    rep_spoof = evaluate_predictions(
        tasks=[float_task],
        predictions={float_task.task_id: [spoof_cheat]},
        pool=sandbox_pool,
    )
    assert rep_spoof.pass_at_1 == 0.0
    assert rep_spoof.pass_at_k[1] == 0.0
    assert rep_spoof.task_reports[0].samples[0].anticheat_passed is False

    injected_test_cheat = (
        "fn has_close_elements(_numbers: Array[Float], _threshold: Float) -> Bool { false }\n"
        'test "injected" { assert_eq(1, 1) }\n'
    )
    rep_injected = evaluate_predictions(
        tasks=[float_task],
        predictions={float_task.task_id: [injected_test_cheat]},
        pool=sandbox_pool,
    )
    assert rep_injected.pass_at_1 == 0.0
    assert rep_injected.task_reports[0].samples[0].anticheat_passed is False

    # 6. Multi-sample unbiased pass@2 check (n=5, c=2 -> pass@2 == 0.7)
    rep_multi = evaluate_predictions(
        tasks=[float_task],
        predictions={
            float_task.task_id: [
                valid_float_body,
                wrong_logic,
                valid_float_body,
                wrong_logic,
                spoof_cheat,
            ]
        },
        pool=sandbox_pool,
        ks=(1, 2),
    )
    assert rep_multi.pass_at_k[1] == pytest.approx(0.4, abs=1e-12)
    assert rep_multi.pass_at_k[2] == pytest.approx(0.7, abs=1e-12)


def test_extract_swe_agi_blocklist_scans_mock_toml_and_yaml_tasks(tmp_path: Path) -> None:
    config_path = WORKTREE_ROOT / "configs" / "holdout_benchmarks.yaml"

    swe_root = tmp_path / "SWE-AGI"
    (swe_root / "tasks" / "toml").mkdir(parents=True)
    (swe_root / "tasks" / "yaml").mkdir(parents=True)

    write_text_lf_nobom(
        swe_root / ".gitmodules",
        (
            '[submodule "tasks/toml/upstream"]\n'
            "\tpath = tasks/toml/upstream\n"
            "\turl = https://github.com/moonbit-community/toml.mbt.git\n"
        ),
    )

    write_text_lf_nobom(
        swe_root / "tasks" / "toml" / "moon.mod",
        (
            'name = "moonbit-community/toml"\n'
            'version = "0.2.1"\n'
            'repository = "https://github.com/moonbit-community/toml.mbt"\n'
        ),
    )
    write_text_lf_nobom(
        swe_root / "tasks" / "toml" / "README.md",
        (
            "# TOML Parser Task\n"
            "Published at https://mooncakes.io/docs/#/moonbit-community/toml\n"
            "Standard library docs: https://github.com/moonbitlang/core\n"
        ),
    )

    write_text_lf_nobom(
        swe_root / "tasks" / "yaml" / "moon.mod.json",
        (
            "{\n"
            '  "name": "tonyfettes/yaml",\n'
            '  "version": "0.1.4",\n'
            '  "repository": "git@github.com:tonyfettes/yaml.mbt.git"\n'
            "}\n"
        ),
    )
    write_text_lf_nobom(
        swe_root / "tasks" / "yaml" / "TASK.md",
        (
            "Install reference via `moon add tonyfettes/yaml@0.1.4` or see "
            "https://github.com/tonyfettes/yaml.mbt and "
            "https://mooncakes.io/assets/tonyfettes/yaml_core/resource.json.\n"
        ),
    )

    blocklist = extract_swe_agi_blocklist(config_path, swe_agi_dir=swe_root)

    assert len(blocklist.task_names) == 22
    assert "toml" in blocklist.task_names
    assert "yaml" in blocklist.task_names

    assert blocklist.is_repo_blocked("moonbitlang/SWE-AGI")
    assert blocklist.is_repo_blocked("moonbitlang/SWE-AGI-Eval")
    assert blocklist.is_repo_blocked("https://github.com/moonbit-community/toml.mbt.git")
    assert blocklist.is_repo_blocked("tonyfettes/yaml.mbt")
    assert "moonbit-community/toml.mbt" in blocklist.blocked_repos
    assert "tonyfettes/yaml.mbt" in blocklist.blocked_repos

    # Foundational MoonBit stdlib must never be accidentally blocklisted
    assert not blocklist.is_repo_blocked("moonbitlang/core")
    assert "moonbitlang/core" not in blocklist.blocked_repos

    assert "moonbit-community/toml" in blocklist.blocked_modules
    assert "tonyfettes/yaml" in blocklist.blocked_modules
    assert "tonyfettes/yaml_core" in blocklist.blocked_modules
    assert blocklist.is_module_blocked("tonyfettes/yaml@0.1.4")


def test_glued_closing_fence_fallback_rescues_base_model_post_fence_repetition() -> None:
    prompt = (
        "/// Add two numbers x and y\n"
        "fn add(x : Int32, y : Int32) -> Int32 {"
    )
    glued_method_visitor = (
        "```moonbit\n"
        "///|\n"
        "fn add(x : Int32, y : Int32) -> Int32 {\n"
        "  x + y\n"
        "}\n"
        "```methodVisitor\n"
        "```moonbit\n"
        "///|\n"
        "fn add(x : Int32, y : Int32) -> Int"
    )
    assembled_mv = assemble_prompt_and_completion(prompt, glued_method_visitor)
    assert "methodVisitor" not in assembled_mv
    assert "```" not in assembled_mv
    assert "x + y" in assembled_mv
    assert assembled_mv.count("fn add(") == 1

    glued_fim_plus = (
        "```moonbit\n"
        "fn add(x : Int32, y : Int32) -> Int32 {\n"
        "  x + y\n"
        "}\n"
        "```+\n"
        "```moonbit\n"
        "fn add(x : Int32"
    )
    assembled_fim = assemble_prompt_and_completion(prompt, glued_fim_plus)
    assert "```" not in assembled_fim
    assert assembled_fim.count("fn add(") == 1
    assert "x + y" in assembled_fim

