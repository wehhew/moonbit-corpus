"""Comprehensive unit and adversarial regression tests for Stage 2B (Wave 3, Issue #7):
3-layer holdout decontaminator (`decontaminate.py`) and disjoint cluster router (`split_router.py`).
"""

from __future__ import annotations

from pathlib import Path
import random

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mbcorpus.export.eval_harness import HoldoutBenchmarkTask
from mbcorpus.quality.decontaminate import (
    CandidateFileInput,
    HoldoutCodeSnippet,
    HoldoutDecontamIndex,
    batch_moon_fmt_snippets,
    extract_alpha_kgrams,
    extract_test_io_fingerprints,
    load_candidate_from_directory,
    load_decontam_policy,
)
from mbcorpus.quality.split_router import (
    CLUSTER_ROUTING_ARROW_SCHEMA,
    RoutableCandidate,
    SplitRouterConfig,
    build_routable_candidate_from_dir,
    decontaminate_and_route,
    load_split_router_config,
    route_candidates,
    verify_cluster_isolation,
)


def _sample_holdout_tasks() -> list[HoldoutBenchmarkTask]:
    return [
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/0",
            original_id="HumanEval_0_has_close_elements",
            raw_prompt=(
                "/// Check if in given array of numbers, are any two numbers closer to each other than\n"
                "/// given threshold.\n"
                "/// >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n"
                "/// true\n"
                "fn has_close_elements(numbers: Array[Float], threshold: Float) -> Bool {\n"
            ),
            raw_tests=(
                "test {\n"
                "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3), true)\n"
                "  assert_eq!(has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95), true)\n"
                "}\n"
            ),
            adapted_1_0_tests=(
                "test {\n"
                "  assert_eq(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3), true)\n"
                "  assert_eq(has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95), true)\n"
                "}\n"
            ),
            expected_test_count=1,
        ),
        # Realistic low-entropy assertions (`[1, 2, 3] -> false`, `"abc" -> 3`) that must rely on
        # suite overlap rather than poisoning clean stdlib unit tests!
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/3",
            original_id="HumanEval_3_below_zero",
            raw_prompt="/// Detect whether bank balance drops below zero.\nfn below_zero(ops: Array[Int]) -> Bool {\n",
            raw_tests=(
                "test {\n"
                "  assert_eq!(below_zero([1, 2, 3]), false)\n"
                "  assert_eq!(below_zero([1, 2, -4, 5]), true)\n"
                "  assert_eq!(below_zero([1, -1, 2, -2, 5, -5, 4, -5]), true)\n"
                "}\n"
            ),
            adapted_1_0_tests=(
                "test {\n"
                "  assert_eq(below_zero([1, 2, 3]), false)\n"
                "  assert_eq(below_zero([1, 2, -4, 5]), true)\n"
                "  assert_eq(below_zero([1, -1, 2, -2, 5, -5, 4, -5]), true)\n"
                "}\n"
            ),
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/23",
            original_id="HumanEval_23_strlen",
            raw_prompt=(
                "/// Return length of given string.\n"
                '/// >>> strlen("")\n/// 0\n'
                '/// >>> strlen("abc")\n/// 3\n'
                "fn strlen(s: String) -> Int {\n"
            ),
            raw_tests=(
                'test {\n  assert_eq!(strlen(""), 0)\n  assert_eq!(strlen("x"), 1)\n  assert_eq!(strlen("asdasnakj"), 9)\n}\n'
            ),
            adapted_1_0_tests=(
                'test {\n  assert_eq(strlen(""), 0)\n  assert_eq(strlen("x"), 1)\n  assert_eq(strlen("asdasnakj"), 9)\n}\n'
            ),
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/0",
            original_id="mbpp_3_is_not_prime",
            raw_prompt=(
                "/// Write a MoonBit function to identify non-prime numbers.\n"
                "fn is_not_prime(n: Int) -> Bool {\n"
            ),
            raw_tests=(
                "test {\n"
                "  assert_eq!(is_not_prime(2), false)\n"
                "  assert_eq!(is_not_prime(10), true)\n"
                "  assert_eq!(is_not_prime(35), true)\n"
                "  assert_eq!(is_not_prime(37), false)\n"
                "}\n"
            ),
            adapted_1_0_tests=(
                "test {\n"
                "  assert_eq(is_not_prime(2), false)\n"
                "  assert_eq(is_not_prime(10), true)\n"
                "  assert_eq(is_not_prime(35), true)\n"
                "  assert_eq(is_not_prime(37), false)\n"
                "}\n"
            ),
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/22",
            original_id="mbpp_22_bell_number",
            raw_prompt="/// Compute the n-th Bell number.\nfn bell_number(n: Int) -> Int {\n",
            raw_tests="test {\n  assert_eq!(bell_number(2), 2)\n  assert_eq!(bell_number(10), 115975)\n}\n",
            adapted_1_0_tests="test {\n  assert_eq(bell_number(2), 2)\n  assert_eq(bell_number(10), 115975)\n}\n",
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mceval_hard",
            task_id="mceval_hard/0",
            original_id="C#/18",
            raw_prompt=(
                "/// Finds all amicable number pairs within a specified limit where the sum of proper\n"
                "/// divisors of each number equals the other number.\n"
                "/// >>> find_amicable_numbers(300)\n"
                "/// [(220, 284)]\n"
                "fn find_amicable_numbers[T](limit: Int) -> Array[(Int, Int)] {\n"
            ),
            raw_tests=(
                "test {\n"
                "  assert_eq!(find_amicable_numbers(300), [(220, 284)])\n"
                "  assert_eq!(find_amicable_numbers(2000), [(220, 284), (1184, 1210)])\n"
                "}\n"
            ),
            adapted_1_0_tests=(
                "test {\n"
                "  assert_eq(find_amicable_numbers(300), [(220, 284)])\n"
                "  assert_eq(find_amicable_numbers(2000), [(220, 284), (1184, 1210)])\n"
                "}\n"
            ),
            expected_test_count=1,
        ),
    ]


def _sample_extra_holdout_snippets() -> list[HoldoutCodeSnippet]:
    return [
        HoldoutCodeSnippet(
            task_id="swe_agi/cdcl/solver.mbt",
            benchmark="swe_agi",
            code=(
                "pub struct ClauseDb {\n"
                "  clauses : Array[Array[Int]]\n"
                "  watches : Array[Int]\n"
                "}\n\n"
                "pub fn propagate_unit_clause(db : ClauseDb, content : String, default : Int) -> Int {\n"
                "  let mut idx = 0\n"
                "  while idx < db.clauses.length() {\n"
                "    let clause = db.clauses[idx]\n"
                "    if clause.length() == 1 && content.length() > default {\n"
                "      return 0\n"
                "    }\n"
                "    idx = idx + 1\n"
                "  }\n"
                "  -1\n"
                "}\n"
            ),
        ),
        HoldoutCodeSnippet(
            task_id="swe_agi/ini/inspect_suite_test.mbt",
            benchmark="swe_agi",
            code="",
            tests=(
                "test {\n"
                '  inspect(is_flag_set(2), content="false")\n'
                '  inspect(is_flag_set(8), content="true")\n'
                '  inspect(is_flag_set(11), content="true")\n'
                '  inspect(is_flag_set(12), content="false")\n'
                "}\n"
            ),
        ),
    ]


def test_layer1_blocklist_blocks_swe_agi_upstreams_with_explicit_policy_and_spares_stdlib(
    tmp_path: Path,
) -> None:
    swe_dir = tmp_path / "SWE-AGI"
    toml_task = swe_dir / "tasks" / "toml"
    toml_task.mkdir(parents=True)
    (toml_task / "moon.mod").write_text(
        'name = "upstream_author/toml_parser"\nrepository = "https://github.com/upstream_author/mbt-toml.git"\n',
        encoding="utf-8",
    )
    (toml_task / "README.md").write_text(
        "Uses https://github.com/moonbitlang/core and moon add upstream_author/toml_helper@0.2.0\n",
        encoding="utf-8",
    )

    # Even when an explicit `policy` without `swe_agi_dir` is passed, `HoldoutDecontamIndex.build(..., swe_agi_dir=...)`
    # must still merge `swe_agi_dir` upstream blocklists!
    base_policy = load_decontam_policy()
    index = HoldoutDecontamIndex.build(policy=base_policy, swe_agi_dir=swe_dir, run_moon_fmt=False)

    assert index.check_metadata_blocklist(repo_url="git@github.com:upstream_author/mbt-toml.git")
    assert index.check_metadata_blocklist(module_name="upstream_author/toml_parser/subpkg")
    assert index.check_metadata_blocklist(module_name="upstream_author/toml_helper")
    assert index.check_metadata_blocklist(repo_url="https://github.com/moonbitlang/SWE-AGI")
    assert index.check_metadata_blocklist(module_name="moonbitlang/SWE-AGI")
    assert index.check_metadata_blocklist(repo_url="https://github.com/moonbitlang/moonbit-textbook")
    assert index.check_metadata_blocklist(module_name="someone/moonbit-leetcode-100")
    assert index.check_metadata_blocklist(rel_path="bench/humaneval_solutions.mbt")

    assert index.check_metadata_blocklist(
        module_name="moonbitlang/core",
        repo_url="https://github.com/moonbitlang/core.git",
        rel_path="array/array.mbt",
    ) == []


def test_100_percent_recall_across_adversarial_renaming_pipes_parenthesized_snapshots_and_let_bindings() -> None:
    tasks = _sample_holdout_tasks()
    extras = _sample_extra_holdout_snippets()
    index = HoldoutDecontamIndex.build(tasks, extra_snippets=extras, run_moon_fmt=True)

    # Verify Int/Int32, trailing-dot floats `1.`, hyphenated `@org-name/pkg-name.fn`, `content`/`default`
    # parameter Alpha-renaming, and statement-leading `-1` after `}` all produce identical 15-grams!
    kg_orig = extract_alpha_kgrams(
        "pub fn parse_cfg(content : String, default : Int) -> Float {\n"
        "  if @my-org/str-kit.check(content) { 1.0 } else { 2.5 }\n"
        "}"
    )
    kg_renamed = extract_alpha_kgrams(
        "pub fn read_data(src : String, fallback : Int32) -> Float32 {\n"
        "  /* block comment */ if check(src) { 1. } else { 2.50 }\n"
        "}"
    )
    assert kg_orig == kg_renamed and len(kg_orig) > 0

    injected_leaks: list[tuple[str, str, str]] = [
        # 1. Alpha-renaming INCLUDING `content` & `default` parameters + trailing `-1` after `}` + helper above!
        (
            "swe_agi/cdcl/solver.mbt",
            "src/sat_engine.mbt",
            (
                "pub fn pre_helper(x : Int, y : Int) -> Int { x + y }\n\n"
                "pub struct FormulaStore {\n"
                "  rows : Array[Array[Int32]]\n"
                "  ptrs : Array[Int32]\n"
                "}\n\n"
                "pub fn step_unit_prop(store : FormulaStore, raw_input : String, fallback_limit : Int32) -> Int32 {\n"
                "  let mut cursor = 0\n"
                "  while cursor < store.rows.length() {\n"
                "    let row = store.rows[cursor]\n"
                "    if row.length() == 1 && raw_input.length() > fallback_limit {\n"
                "      return 0\n"
                "    }\n"
                "    cursor = cursor + 1\n"
                "  }\n"
                "  -1\n"
                "}\n"
            ),
        ),
        # 2. `moon fmt` canonical parenthesized `#|` snapshot (`content=(\n #|...\n)`)
        (
            "mceval_hard/0",
            "src/amicable_fmt.mbt",
            (
                "pub fn calc_friendly_pairs(bound : Int32) -> Array[(Int32, Int32)] {\n"
                "  []\n"
                "}\n"
                "test {\n"
                "  inspect(\n"
                "    calc_friendly_pairs(300),\n"
                "    content=(\n"
                "      #|[(220, 284)]\n"
                "    ),\n"
                "  )\n"
                "}\n"
            ),
        ),
        # 3. `$|` multiline interpolated string + `|>` pipe operator into `inspect`
        (
            "mbpp/22",
            "src/pipe_inspect.mbt",
            (
                "pub fn count_set_partitions(k : Int) -> Int { k }\n"
                "test {\n"
                "  count_set_partitions(10) |> inspect(content=\n"
                "    $|115975\n"
                "  )\n"
                "}\n"
            ),
        ),
        # 4. Flipped Yoda `assert_eq(expected, fn(x))` + `msg=` labeled arg
        (
            "mbpp/22",
            "src/yoda_assert.mbt",
            (
                "pub fn bell_calc(k : Int) -> Int { k }\n"
                'test { assert_eq(msg="bell 10", 115975, bell_calc(10)) }\n'
            ),
        ),
        # 5. Two-line `let actual = fn(x); assert_eq(actual, expected)`
        (
            "mbpp/22",
            "src/let_bound_assert.mbt",
            (
                "pub fn bell_v2(k : Int) -> Int { k }\n"
                "test {\n"
                "  let actual = bell_v2(10)\n"
                "  assert_eq(actual, 115975)\n"
                "}\n"
            ),
        ),
        # 6. `|>` piped `assert_false` / `assert_true` suite on low-entropy individual assertions
        (
            "mbpp/0",
            "src/prime_pipe.mbt",
            (
                "pub fn check_composite_num(v : Int) -> Bool { v > 3 }\n"
                "test {\n"
                "  check_composite_num(2) |> assert_false\n"
                "  check_composite_num(10) |> assert_true\n"
                "  check_composite_num(35) |> assert_true\n"
                "}\n"
            ),
        ),
        # 7. Holdout `inspect(..., content="true"/"false")` suite rewritten as `assert_eq(..., true/false)` (alias group dedup!)
        (
            "swe_agi/ini/inspect_suite_test.mbt",
            "src/ini_rewrite.mbt",
            (
                "pub fn flag_active(v : Int) -> Bool { v > 5 }\n"
                "test {\n"
                "  assert_eq(flag_active(2), false)\n"
                "  assert_eq(flag_active(8), true)\n"
                "  assert_eq(flag_active(11), true)\n"
                "  assert_eq(flag_active(12), false)\n"
                "}\n"
            ),
        ),
        # 8. Multi-function file where leaked docstring + renamed function is SECOND (below an unrelated helper)
        (
            "humaneval/0",
            "src/second_fn_docstring.mbt",
            (
                "fn small_helper(x : Int) -> Int { x + 1 }\n\n"
                "/// Check if in given array of numbers, are any two numbers closer to each other than\n"
                "/// given threshold.\n"
                "pub fn pair_within_tol(xs : Array[Float], tol : Float) -> Bool {\n"
                "  xs.length() > 99\n"
                "}\n"
            ),
        ),
        # 9. Markdown 4-backtick outer fence containing an inner ``` line + MyST `{code-block}` + `~~~moonbit`
        (
            "mbpp/22",
            "docs/myst_and_4tick.md",
            (
                "# Advanced Notes\n\n"
                "````moonbit\n"
                '// Embedded markdown note with\n'
                "// ```\n"
                'test { inspect(my_bell(10), content="115975") }\n'
                "````\n"
            ),
        ),
        (
            "mceval_hard/0",
            "docs/myst_directive.md",
            (
                ":::{code-block} moonbit\n"
                "test { assert_eq(friendly(300), [(220, 284)]) }\n"
                ":::\n"
            ),
        ),
        (
            "mbpp/22",
            "docs/tilde_fence.md",
            (
                "~~~moonbit\n"
                "test { assert_eq(tilde_bell(10), 115975) }\n"
                "~~~\n"
            ),
        ),
    ]

    for expected_task_id, rel_path, leak_content in injected_leaks:
        hits = index.audit_code_text(leak_content, rel_path=rel_path)
        matched_ids = {tid for h in hits for tid in h.matched_benchmark_ids}
        assert expected_task_id in matched_ids, (
            f"Expected leak of {expected_task_id} in {rel_path} to be caught, got hits={hits}"
        )


def test_zero_false_positives_on_stdlib_tests_fenceless_markdown_and_mbt_core() -> None:
    tasks = _sample_holdout_tasks()
    extras = _sample_extra_holdout_snippets()
    index = HoldoutDecontamIndex.build(tasks, extra_snippets=extras, run_moon_fmt=False)

    # Signed numbers preserve minus sign (`-10` != `10`)
    neg_fps = extract_test_io_fingerprints("test { assert_eq(f(-10), -115975) }")
    assert ("I:-10", "I:-115975") in neg_fps
    assert index.audit_code_text("test { assert_eq(f(-10), -115975) }") == []

    # Clean `moonbitlang/core`-style string & array unit tests (`"abc".length() == 3`, `[1, 2, 3].rev()`, `sum([1, 2, 3])`)
    # MUST NOT collide with `humaneval/3` (`below_zero([1, 2, 3]) == false`) or `humaneval/23` (`strlen("abc") == 3`)!
    clean_stdlib_tests = (
        "pub fn is_all_positive(xs : Array[Int]) -> Bool {\n"
        "  for x in xs {\n"
        "    if x <= 0 { return false }\n"
        "  }\n"
        "  true\n"
        "}\n"
        "test {\n"
        '  inspect("abc".length(), content="3")\n'
        "  assert_eq([1, 2, 3].rev(), [3, 2, 1])\n"
        "  assert_eq([1, 2, 3].fold(init=0, fn(a, b) { a + b }), 6)\n"
        "  assert_eq(is_all_positive([1, 2, 3]), false)\n"
        "}\n"
    )
    assert index.audit_code_text(clean_stdlib_tests, rel_path="core_array_test.mbt") == []

    # Fence-less Markdown prose mentioning problem words must NOT be lexed as MoonBit code
    prose_md = (
        "# Project Overview\n\n"
        "Check if in given array of numbers, are any two numbers closer to each other than\n"
        "given threshold, without any MoonBit code fences.\n"
    )
    assert index.audit_code_text(prose_md, rel_path="README.md") == []

    # Real `mbt_core/` MoonBit 1.0 repository source & tests -> 0 false positives
    repo_root = Path(__file__).resolve().parents[1]
    mbt_core_cand = load_candidate_from_directory(
        repo_root / "mbt_core",
        candidate_id="local:mbt_core",
        module_name="mbcorpus/mbt_core",
    )
    res = index.audit_candidate(mbt_core_cand)
    assert not res.contaminated, f"False positive on clean mbt_core/: {res.hits}"


def test_batch_moon_fmt_handles_unclosed_prompt_headers_method_generics_and_legacy_macros() -> None:
    raw = [
        "fn Box::map_val[T](self : Self, x : T) -> T {\n",
        "test {\n  assert_eq!(1 + 1, 2)\n}\n",
    ]
    formatted = batch_moon_fmt_snippets(raw)
    assert len(formatted) == 2
    assert "fn[T] Box::map_val" in formatted[0]
    assert "__mbcorpus_holdout_fmt_stub__" not in formatted[0]
    assert "assert_eq(" in formatted[1]
    assert "assert_eq!(" not in formatted[1]


def _make_distinct_module_files(
    mod_idx: int,
    num_test_blocks: int = 4,
    *,
    parameterized_tests: bool = False,
) -> tuple[CandidateFileInput, ...]:
    impl_lines = [
        f"pub struct Engine_{mod_idx} {{",
        f"  factor_{mod_idx} : Int",
        f"  bias_{mod_idx} : Int",
        "}",
        "",
        f"pub fn run_engine_{mod_idx}(eng : Engine_{mod_idx}, input_{mod_idx} : Int) -> Int {{",
        f"  let step_a_{mod_idx} = input_{mod_idx} * eng.factor_{mod_idx} + {mod_idx * 17 + 3}",
        f"  let step_b_{mod_idx} = step_a_{mod_idx} ^ {mod_idx * 31 + 7}",
        f"  step_b_{mod_idx} + eng.bias_{mod_idx}",
        "}",
    ]
    test_lines: list[str] = []
    for b in range(num_test_blocks):
        header = (
            f'test "case \\"{mod_idx}\\" {b}" (t : @test.T) {{'
            if parameterized_tests
            else f'test "case_{mod_idx}_{b}" {{'
        )
        test_lines.append(
            f"{header}\n"
            f"  let e = Engine_{{ factor_{mod_idx}: {b + 2}, bias_{mod_idx}: {mod_idx} }}\n"
            f"  assert_eq(run_engine_{mod_idx}(e, {b * 5 + 1}), {b * 5 + 1})\n"
            "}"
        )
    return (
        CandidateFileInput(rel_path="engine.mbt", content="\n".join(impl_lines) + "\n"),
        CandidateFileInput(rel_path="engine_test.mbt", content="\n".join(test_lines) + "\n"),
    )


def test_split_router_clustering_placeholder_urls_org_isolation_and_parquet_schema(
    tmp_path: Path,
) -> None:
    cfg = load_split_router_config()

    core_files = _make_distinct_module_files(900, num_test_blocks=6)
    monorepo_sub1 = RoutableCandidate(
        candidate_id="mc:acme/pkg_alpha@0.1.0",
        module_or_repo="acme/pkg_alpha",
        repo_url="https://github.com/AcmeOrg/MonoWorkspace.git",
        files=_make_distinct_module_files(901, num_test_blocks=4, parameterized_tests=True),
    )
    monorepo_sub2 = RoutableCandidate(
        candidate_id="mc:acme/pkg_beta@0.1.0",
        module_or_repo="acme/pkg_beta",
        repo_url="git@github.com:acmeorg/monoworkspace",
        files=_make_distinct_module_files(902, num_test_blocks=4),
    )
    nested_root = RoutableCandidate(
        candidate_id="mc:zen/lexer@0.2.0",
        module_or_repo="zen/lexer",
        repo_url="none",  # Placeholder `repo_url` must NOT merge with other `"none"` packages!
        files=_make_distinct_module_files(903, num_test_blocks=3),
    )
    nested_sub = RoutableCandidate(
        candidate_id="mc:zen/lexer/runtime@0.2.0",
        module_or_repo="zen/lexer/runtime",
        repo_url="N/A",
        files=_make_distinct_module_files(904, num_test_blocks=1),
    )
    other_placeholder_pkg = RoutableCandidate(
        candidate_id="mc:other_author/independent@0.1.0",
        module_or_repo="other_author/independent",
        repo_url="none",
        files=_make_distinct_module_files(905, num_test_blocks=4),
    )

    dsa_orig_files = _make_distinct_module_files(910, num_test_blocks=5)
    dsa_orig = RoutableCandidate(
        candidate_id="mc:alice/dsa_kit@1.0.0",
        module_or_repo="alice/dsa_kit",
        repo_url="https://github.com/alice/dsa_kit",
        files=dsa_orig_files,
    )
    dsa_fork = RoutableCandidate(
        candidate_id="mc:bob/dsa_kit_fork@1.0.1",
        module_or_repo="bob/dsa_kit_fork",
        repo_url="https://github.com/bob/dsa_kit_fork",
        files=dsa_orig_files,
    )

    stdlib_core = RoutableCandidate(
        candidate_id="gh:moonbitlang/core@abc123",
        source_type="official_repo",
        module_or_repo="moonbitlang/core",
        repo_url="https://github.com/moonbitlang/core.git",
        files=core_files,
    )
    stdlib_core_fork = RoutableCandidate(
        candidate_id="mc:forker/my_core_copy@0.1.0",
        module_or_repo="forker/my_core_copy",
        files=core_files,
    )
    # `moonbitlang/openseek` has `stage_lock="auto"` and MUST NOT be merged into `moonbitlang/core`!
    official_openseek = RoutableCandidate(
        candidate_id="gh:moonbitlang/openseek@111222",
        source_type="official_repo",
        module_or_repo="moonbitlang/openseek",
        repo_url="https://github.com/moonbitlang/openseek.git",
        files=_make_distinct_module_files(915, num_test_blocks=6),
    )
    agent_guide = RoutableCandidate(
        candidate_id="gh:moonbitlang/moonbit-agent-guide@def456",
        source_type="official_repo",
        module_or_repo="moonbitlang/moonbit-agent-guide",
        repo_url="https://github.com/moonbitlang/moonbit-agent-guide.git",
        files=_make_distinct_module_files(920, num_test_blocks=5),
    )
    docs_cc_by_sa = RoutableCandidate(
        candidate_id="docs:moonbitlang/moonbit-docs@789abc",
        source_type="official_docs",
        module_or_repo="moonbitlang/moonbit-docs",
        repo_url="https://github.com/moonbitlang/moonbit-docs.git",
        license_status="share_alike",
        spdx_license="CC-BY-SA-4.0",
        files=(),
    )

    # 45 additional third-party packages + 5 above (`monorepo`, `nested`, `other_placeholder`, `dsa`, `openseek`) = 50 RL-eligible clusters
    third_party_pool = [
        RoutableCandidate(
            candidate_id=f"mc:dev{i}/lib_{i}@0.1.0",
            module_or_repo=f"dev{i}/lib_{i}",
            repo_url=f"https://github.com/dev{i}/lib_{i}",
            files=_make_distinct_module_files(
                i,
                num_test_blocks=(3 if i % 3 == 0 else (8 if i % 3 == 1 else 18)),
            ),
        )
        for i in range(1, 46)
    ]

    all_cands = [
        monorepo_sub1,
        monorepo_sub2,
        nested_root,
        nested_sub,
        other_placeholder_pkg,
        dsa_orig,
        dsa_fork,
        stdlib_core,
        stdlib_core_fork,
        official_openseek,
        agent_guide,
        docs_cc_by_sa,
        *third_party_pool,
    ]

    parquet_path = tmp_path / "manifests" / "cluster_routing.parquet"
    summary_path = tmp_path / "reports" / "routing_summary.json"
    res = route_candidates(
        all_cands,
        config=cfg,
        parquet_output_path=parquet_path,
        summary_json_path=summary_path,
    )

    by_id = {r.candidate_id: r for r in res.records}

    # Parameterized `test "case \"901\" 0" (t : @test.T) {` counted all 4 test blocks!
    assert by_id["mc:acme/pkg_alpha@0.1.0"].test_block_count == 4

    # Placeholder `repo_url="none"` / `"N/A"` normalized to `""` and did NOT merge unrelated authors
    assert by_id["mc:zen/lexer@0.2.0"].normalized_repo_url == ""
    assert (
        by_id["mc:zen/lexer@0.2.0"].repo_cluster_id
        != by_id["mc:other_author/independent@0.1.0"].repo_cluster_id
    )

    # `moonbitlang/openseek` (`auto`) stayed separate from `moonbitlang/core` (`cpt_only`)
    assert (
        by_id["gh:moonbitlang/openseek@111222"].repo_cluster_id
        != by_id["gh:moonbitlang/core@abc123"].repo_cluster_id
    )
    assert by_id["gh:moonbitlang/openseek@111222"].stage_lock == "auto"

    # Monorepo URL union, nested prefix union, and MinHash fork union
    assert by_id["mc:acme/pkg_alpha@0.1.0"].repo_cluster_id == by_id["mc:acme/pkg_beta@0.1.0"].repo_cluster_id
    assert by_id["mc:zen/lexer@0.2.0"].repo_cluster_id == by_id["mc:zen/lexer/runtime@0.2.0"].repo_cluster_id
    assert by_id["mc:alice/dsa_kit@1.0.0"].repo_cluster_id == by_id["mc:bob/dsa_kit_fork@1.0.1"].repo_cluster_id

    # `moonbitlang/core` + its fork locked to `cpt_only`
    assert by_id["gh:moonbitlang/core@abc123"].repo_cluster_id == by_id["mc:forker/my_core_copy@0.1.0"].repo_cluster_id
    assert by_id["mc:forker/my_core_copy@0.1.0"].allowed_stages == ("cpt",)

    # Stratified 18% RL cluster selection across 50 eligible clusters
    assert res.eligible_rl_cluster_count == 50
    assert len(res.rl_cluster_ids) == 9
    assert len(res.rl_val_cluster_ids) == 1
    assert len(res.rl_train_cluster_ids) == 8
    assert set(res.cpt_cluster_ids) & set(res.rl_cluster_ids) == set()

    # Shuffled order-independence check
    shuffled = list(all_cands)
    random.Random(2026).shuffle(shuffled)
    assert route_candidates(shuffled, config=cfg).records == res.records

    arrow_tbl = pq.read_table(parquet_path)
    assert arrow_tbl.schema.equals(CLUSTER_ROUTING_ARROW_SCHEMA)
    assert verify_cluster_isolation(parquet_path)["cpt_rl_intersection_count"] == 0


@pytest.mark.parametrize("cluster_count", [0, 1, 2, 3, 100])
def test_split_router_small_and_large_pool_boundary_sizes(tmp_path: Path, cluster_count: int) -> None:
    cands = [
        RoutableCandidate(
            candidate_id=f"mc:u{i}/p{i}@0.1.0",
            module_or_repo=f"u{i}/p{i}",
            files=_make_distinct_module_files(500 + i, num_test_blocks=4),
        )
        for i in range(cluster_count)
    ]
    pq_out = tmp_path / f"routing_{cluster_count}.parquet"
    sum_out = tmp_path / f"summary_{cluster_count}.json"
    res = route_candidates(
        cands,
        config=SplitRouterConfig(rl_exclusive_cluster_ratio=0.60 if cluster_count == 1 else 0.18),
        parquet_output_path=pq_out,
        summary_json_path=sum_out,
    )
    assert pq_out.is_file()
    assert sum_out.is_file()
    stats = verify_cluster_isolation(pq_out)
    assert stats["cpt_rl_intersection_count"] == 0
    if cluster_count >= 1:
        # `cpt_cluster` must NEVER be starved to 0 even when `cluster_count == 1` and `ratio == 0.60`
        assert len(res.cpt_cluster_ids) >= 1
    if cluster_count == 100:
        assert 15 <= len(res.rl_cluster_ids) <= 20


def test_decontaminate_and_route_handles_custom_blocklist_gutted_mbt_packages_and_docs(
    tmp_path: Path,
) -> None:
    tasks = _sample_holdout_tasks()
    index = HoldoutDecontamIndex.build(tasks, run_moon_fmt=False)

    # Verify `build_routable_candidate_from_dir` scans `.md` / `.mbt.md` files too!
    lit_dir = tmp_path / "lit_pkg"
    lit_dir.mkdir()
    (lit_dir / "clean.mbt").write_text("pub fn ok_fn(x : Int) -> Int { x + 1 }\n", encoding="utf-8")
    (lit_dir / "README.mbt.md").write_text(
        '```moonbit\ntest { inspect(leaked_bell(10), content="115975") }\n```\n',
        encoding="utf-8",
    )
    dir_cand = build_routable_candidate_from_dir(
        lit_dir,
        candidate_id="mc:lit/pkg@0.1.0",
        module_or_repo="lit/pkg",
    )
    assert any(f.rel_path == "README.mbt.md" for f in dir_cand.files)

    candidates = [
        # 1. `source_type="custom"` hitting Layer-1 blocklist via `module_or_repo` (`repo_url=""`)
        RoutableCandidate(
            candidate_id="custom:swe_agi_leak",
            source_type="custom",
            module_or_repo="moonbitlang/SWE-AGI",
            files=_make_distinct_module_files(1, num_test_blocks=4),
        ),
        # 2. Gutted code package: ONLY `.mbt` file is contaminated while `README.md` is clean -> MUST be quarantined!
        RoutableCandidate(
            candidate_id="mc:gutted/zero_mbt_left@0.1.0",
            module_or_repo="gutted/zero_mbt_left",
            files=(
                CandidateFileInput(rel_path="README.md", content="# Utility Docs\n"),
                CandidateFileInput(
                    rel_path="only_code.mbt",
                    content='test { inspect(leaked_bell(10), content="115975") }\n',
                ),
            ),
        ),
        # 3. `official_docs` with `files=()` and `.md`-only clean docs -> MUST survive into `cpt_cluster`!
        RoutableCandidate(
            candidate_id="docs:empty_manifest@sha1",
            source_type="official_docs",
            module_or_repo="moonbitlang/moonbit-docs",
            license_status="share_alike",
            spdx_license="CC-BY-SA-4.0",
            files=(),
        ),
        RoutableCandidate(
            candidate_id="docs:md_only@sha2",
            source_type="official_docs",
            module_or_repo="moonbitlang/moonbit-docs",
            license_status="share_alike",
            spdx_license="CC-BY-SA-4.0",
            files=(CandidateFileInput(rel_path="tour.md", content="# Clean Tour\n"),),
        ),
        # 4. Directory-loaded candidate with clean.mbt + dirty README.mbt.md -> README.mbt.md stripped, clean.mbt survives
        dir_cand,
        *[
            RoutableCandidate(
                candidate_id=f"mc:clean/pkg_{i}@0.1.0",
                module_or_repo=f"clean/pkg_{i}",
                files=_make_distinct_module_files(20 + i, num_test_blocks=4),
            )
            for i in range(6)
        ],
    ]

    pq_out = tmp_path / "manifests" / "cluster_routing.parquet"
    d_results, r_result = decontaminate_and_route(
        candidates,
        index,
        quarantine_whole_package_on_file_hit=False,
        parquet_output_path=pq_out,
    )
    routed_ids = {r.candidate_id for r in r_result.records}
    excluded_ids = {e.candidate_id for e in r_result.excluded}

    assert "custom:swe_agi_leak" in excluded_ids
    assert "mc:gutted/zero_mbt_left@0.1.0" in excluded_ids
    assert "custom:swe_agi_leak" not in routed_ids
    assert "mc:gutted/zero_mbt_left@0.1.0" not in routed_ids

    assert "docs:empty_manifest@sha1" in routed_ids
    assert "docs:md_only@sha2" in routed_ids
    assert "mc:lit/pkg@0.1.0" in routed_ids

    d_lit = next(d for d in d_results if d.candidate_id == "mc:lit/pkg@0.1.0")
    assert d_lit.contaminated_rel_paths == ("README.mbt.md",)
    assert [f.rel_path for f in d_lit.clean_files] == ["clean.mbt"]


def test_verify_cluster_isolation_catches_tampered_overlap_rejected_license_and_docs_stage_leaks() -> None:
    base_row = {
        "candidate_id": "c1",
        "source_type": "mooncakes",
        "module_or_repo": "a/b",
        "version_or_sha": "0.1.0",
        "normalized_repo_url": "",
        "author": "a",
        "repo_cluster_id": "cluster_shared123456",
        "cluster_member_count": 2,
        "assigned_cluster": "cpt_cluster",
        "allowed_stages": ["cpt", "sft"],
        "rl_subsplit": "",
        "license_status": "permissive",
        "spdx_license": "MIT",
        "stage_lock": "auto",
        "quality_tier": "tier1_verified",
        "impl_file_count": 1,
        "test_file_count": 1,
        "test_block_count": 3,
        "routing_reason": "test",
    }
    rl_leak_row = {
        **base_row,
        "candidate_id": "c2",
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "rl_subsplit": "rl_train",
    }
    with pytest.raises(AssertionError, match="Split-brain cluster|NOT disjoint"):
        verify_cluster_isolation(
            pa.Table.from_pylist([base_row, rl_leak_row], schema=CLUSTER_ROUTING_ARROW_SCHEMA)
        )

    # Tampered `rejected_spdx` inside `cpt_cluster` must raise AssertionError
    with pytest.raises(AssertionError, match="Ineligible license_status"):
        verify_cluster_isolation(
            pa.Table.from_pylist(
                [{**base_row, "license_status": "rejected_spdx", "spdx_license": "GPL-3.0-only"}],
                schema=CLUSTER_ROUTING_ARROW_SCHEMA,
            )
        )

    # Tampered `docs_cc_by_sa` lock allowing `sft` even if marked `permissive` must raise AssertionError
    with pytest.raises(AssertionError, match="docs_cc_by_sa"):
        verify_cluster_isolation(
            pa.Table.from_pylist(
                [{**base_row, "stage_lock": "docs_cc_by_sa", "allowed_stages": ["cpt", "sft"]}],
                schema=CLUSTER_ROUTING_ARROW_SCHEMA,
            )
        )


def test_utf16_surrogates_and_low_entropy_array_literals_do_not_crash_or_false_positive() -> None:
    """Real-world regression test from pilot run:
    1. UTF-16 lone surrogates (`\\udc00`, `\\u{d800}`) in `moonbitlang/core` string tests must
       never raise `UnicodeEncodeError` in `_canonicalize_window` or `_collect_literal_atoms`.
    2. Low-entropy `[0, 0, 0, 0, 0, 0, 0, 0]`, `[1, 2, 3, 4, 5, 6, 7, 8]`, `("abcd", "abcd")`,
       and trivial 2-assertion `(0, 0)` + `(1, 1)` in holdout tests must NOT poison stdlib repos.
    """
    low_entropy_holdouts = [
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/zeros_and_seq",
            original_id="mbpp_zeros",
            raw_prompt="/// Check array helper.\nfn arr_helper(xs: Array[Int]) -> Array[Int] {\n",
            raw_tests=(
                "test {\n"
                "  assert_eq(arr_helper([0, 0, 0, 0, 0, 0, 0, 0]), [1, 2, 3, 4, 5, 6, 7, 8])\n"
                '  assert_eq("abcd", "abcd")\n'
                "}\n"
            ),
            adapted_1_0_tests=(
                "test {\n"
                "  assert_eq(arr_helper([0, 0, 0, 0, 0, 0, 0, 0]), [1, 2, 3, 4, 5, 6, 7, 8])\n"
                '  assert_eq("abcd", "abcd")\n'
                "}\n"
            ),
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/tiny_two_assert",
            original_id="mbpp_tiny",
            raw_prompt="/// Identity on bits.\nfn bit_id(x: Int) -> Int {\n",
            raw_tests="test {\n  assert_eq(bit_id(0), 0)\n  assert_eq(bit_id(1), 1)\n}\n",
            adapted_1_0_tests="test {\n  assert_eq(bit_id(0), 0)\n  assert_eq(bit_id(1), 1)\n}\n",
            expected_test_count=1,
        ),
    ]
    index = HoldoutDecontamIndex.build(low_entropy_holdouts, run_moon_fmt=False)

    surrogate_and_stdlib_src = (
        'test "utf16 lone surrogates and arrays" {\n'
        '  let lone_low = "\\udc00\\udc00_padding_longer_than_twenty_four_chars"\n'
        '  let lone_high = "\\u{d800}"\n'
        '  let paired = "\\ud83d\\ude00"\n'
        "  let zeros = [0, 0, 0, 0, 0, 0, 0, 0]\n"
        "  let seq = [1, 2, 3, 4, 5, 6, 7, 8]\n"
        "  let six = [1, 2, 3, 4, 5, 6]\n"
        "  assert_eq(six, [1, 2, 3, 4, 5, 6])\n"
        '  assert_eq("abcd", "abcd")\n'
        "  assert_eq(zeros[0], 0)\n"
        "  assert_eq(seq[0], 1)\n"
        "  ignore((lone_low, lone_high, paired))\n"
        "}\n"
    )
    assert index.audit_code_text(surrogate_and_stdlib_src, rel_path="string/surrogate_test.mbt") == []

    # Direct raw Python lone surrogate string (>128 chars) must also never crash
    raw_surrogate = 'test {\n  let s = "' + ("\udc00" + "x" * 140) + '"\n  assert_eq(s.length(), 141)\n}\n'
    assert index.audit_code_text(raw_surrogate, rel_path="string/raw_surr.mbt") == []


def test_router_excludes_external_deps_native_targets_and_c_ffi_from_rl_exclusive_cluster() -> None:
    """External mooncakes deps, native-only targets, and C FFI modules cannot execute inside
    zero-privilege `--frozen --target wasm` `SnippetSandboxPool` and must route to `cpt_cluster`,
    while commented-out `// import { ... }` in `moon new` template `moon.mod` remains RL-eligible.
    """
    ext_dep_cand = RoutableCandidate(
        candidate_id="mc:acme/with_ext_dep@0.1.0",
        module_or_repo="acme/with_ext_dep",
        repo_url="https://github.com/acme/with_ext_dep",
        files=(
            CandidateFileInput(
                "moon.mod",
                'name = "acme/with_ext_dep"\nversion = "0.1.0"\nimport {\n  "moonbitlang/x@0.4.6",\n}\n',
            ),
            *_make_distinct_module_files(961, num_test_blocks=6),
        ),
    )
    native_cand = RoutableCandidate(
        candidate_id="mc:acme/native_only@0.1.0",
        module_or_repo="acme/native_only",
        repo_url="https://github.com/acme/native_only",
        files=(
            CandidateFileInput(
                "moon.mod",
                'name = "acme/native_only"\nversion = "0.1.0"\npreferred_target = "native"\n',
            ),
            *_make_distinct_module_files(962, num_test_blocks=6),
        ),
    )
    c_ffi_cand = RoutableCandidate(
        candidate_id="mc:acme/c_ffi@0.1.0",
        module_or_repo="acme/c_ffi",
        repo_url="https://github.com/acme/c_ffi",
        files=(
            CandidateFileInput("ffi.mbt", 'extern "C" fn c_abs(x : Int) -> Int = "abs"\n'),
            *_make_distinct_module_files(963, num_test_blocks=6),
        ),
    )
    pure_wasm_a = RoutableCandidate(
        candidate_id="mc:acme/pure_wasm_a@0.1.0",
        module_or_repo="acme/pure_wasm_a",
        repo_url="https://github.com/acme/pure_wasm_a",
        files=(
            CandidateFileInput(
                "moon.mod",
                '// import {\n//   "moonbitlang/x@0.4.6",\n// }\nname = "acme/pure_wasm_a"\nversion = "0.1.0"\npreferred_target = "wasm-gc"\n',
            ),
            *_make_distinct_module_files(964, num_test_blocks=6),
        ),
    )
    pure_wasm_b = RoutableCandidate(
        candidate_id="mc:acme/pure_wasm_b@0.1.0",
        module_or_repo="acme/pure_wasm_b",
        repo_url="https://github.com/acme/pure_wasm_b",
        files=_make_distinct_module_files(965, num_test_blocks=6),
    )

    res = route_candidates([ext_dep_cand, native_cand, c_ffi_cand, pure_wasm_a, pure_wasm_b])
    by_id = {r.candidate_id: r for r in res.records}
    for non_wasm_id in ("mc:acme/with_ext_dep@0.1.0", "mc:acme/native_only@0.1.0", "mc:acme/c_ffi@0.1.0"):
        assert by_id[non_wasm_id].assigned_cluster == "cpt_cluster"
        assert by_id[non_wasm_id].routing_reason == "non_wasm_or_external_deps_for_rl"
    assert res.eligible_rl_cluster_count == 2
    assert len(res.rl_cluster_ids) >= 1


