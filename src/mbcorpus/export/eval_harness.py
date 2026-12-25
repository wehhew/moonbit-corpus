"""MoonBit 1.0 holdout benchmark adapter (`eval_harness`) and `SWE-AGI` source blocklist extractor."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable
from urllib.parse import urlparse

import httpx
from huggingface_hub import hf_hub_download
import polars as pl
from scipy.stats import binomtest
import yaml

from mbcorpus.io_utils import (
    iter_project_files,
    read_jsonl,
    read_text_bom_safe,
    write_jsonl,
    write_text_lf_nobom,
)
from mbcorpus.rl_verifier.reward_server import (
    _FENCE_OPEN_LINE_RE,
    _INLINE_FENCE_RE,
    _scan_commonmark_fences,
    strip_thinking_blocks,
)
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import (
    CompilerDiagnostic,
    ImplCheckResult,
    SnippetEvalResult,
    SnippetSandboxPool,
)

CanonicalBenchmark = Literal["humaneval", "mbpp", "mceval_hard"]

_BENCHMARK_ALIASES: dict[str, CanonicalBenchmark] = {
    "humaneval": "humaneval",
    "humaneval-no-resource": "humaneval",
    "devy1/humaneval-no-resource": "humaneval",
    "humaneval_moonbit": "humaneval",
    "mbpp": "mbpp",
    "mbpp-no-resource": "mbpp",
    "devy1/mbpp-no-resource": "mbpp",
    "mbpp_moonbit": "mbpp",
    "mceval_hard": "mceval_hard",
    "mceval-hard": "mceval_hard",
    "devy1/mceval-hard": "mceval_hard",
    "mceval_hard_moonbit": "mceval_hard",
}

_ORIGINAL_ID_COLUMNS: tuple[str, ...] = (
    "original_id",
    "original_humaneval_id",
    "original_mbpp_id",
    "original_mceval_id",
)

# Standard MoonBit core/tooling repos & modules that must never be accidentally blocklisted
# if referenced in documentation links or standard library imports inside a benchmark task.
_PROTECTED_FOUNDATION_REPOS: frozenset[str] = frozenset(
    {
        "moonbitlang/core",
        "moonbitlang/moonbit-docs",
        "moonbitlang/moon",
        "moonbitlang/moonc",
        "moonbitlang/x",
        "moonbitlang/async",
        "moonbitlang/parser",
        "moonbitlang/lexer",
    }
)

_PROTECTED_FOUNDATION_MODULES: frozenset[str] = frozenset(
    {
        "moonbitlang/core",
        "moonbitlang/x",
        "moonbitlang/async",
        "moonbitlang/parser",
        "moonbitlang/lexer",
        "moonbitlang/moon_config",
        "moonbitlang/quickcheck",
    }
)

_RESERVED_GITHUB_OWNERS: frozenset[str] = frozenset(
    {
        "orgs",
        "topics",
        "settings",
        "sponsors",
        "features",
        "actions",
        "marketplace",
        "about",
        "pricing",
        "login",
        "join",
    }
)

_RESERVED_MOONCAKES_PREFIXES: frozenset[str] = frozenset(
    {
        "docs",
        "assets",
        "user",
        "api",
        "git",
        "search",
        "packages",
    }
)

_LEGACY_GENERIC_FN_RE = re.compile(
    r"^(\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?)fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\n\]]+\])\s*\(",
    re.MULTILINE,
)

_TOP_FN_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:async[ \t]+)?fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)

_TOP_DECL_KEY_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?"
    r"(?:(let)(?:[ \t]+mut)?|(const)|(struct)|(enum)|(type!?)|(suberror)|(trait)|(?:async[ \t]+)?(fn)(?:[ \t]*\[[^\n\]]+\])?)"
    r"[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)

EVAL_SYSTEM_PROMPT: str = (
    "You are an expert MoonBit 1.0 engineer. Return valid MoonBit 1.0 code only."
)

_GITHUB_HTTPS_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
)
_GITHUB_SSH_RE = re.compile(
    r"git@github\.com:([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)"
)
_MOONCAKES_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.|download\.)?mooncakes\.io/(?:docs/#/|assets/|user/)?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
)
_MOON_ADD_RE = re.compile(
    r"\bmoon\s+add\s+([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:@[^\s`'\"),\]]+)?"
)
_MOON_MOD_ASSIGN_RE = re.compile(
    r'^[ \t]*([A-Za-z0-9_-]+)[ \t]*=[ \t]*"([^"\n]+)"',
    re.MULTILINE,
)


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def normalize_benchmark_name(benchmark_name: str) -> CanonicalBenchmark:
    key = benchmark_name.strip().lower()
    if key in _BENCHMARK_ALIASES:
        return _BENCHMARK_ALIASES[key]
    raise ValueError(
        f"Unsupported holdout benchmark name {benchmark_name!r}; "
        "expected one of 'humaneval', 'mbpp', or 'mceval_hard'."
    )


@dataclass(frozen=True)
class HoldoutBenchmarkTask:
    """Single holdout evaluation item preserving both raw pre-1.0 text and adapted MoonBit 1.0 tests."""

    benchmark: CanonicalBenchmark
    task_id: str
    original_id: str
    raw_prompt: str
    raw_tests: str
    adapted_1_0_tests: str
    expected_test_count: int


@dataclass(frozen=True)
class SampleEvalRecord:
    """Per-sample compiler, anticheat, and unit-test verification outcome."""

    sample_index: int
    assembled_code: str
    compile_passed: bool
    strict_compile_passed: bool
    tests_passed: bool
    anticheat_passed: bool
    timed_out: bool
    anticheat_violations: list[str] = field(default_factory=list)
    stderr: str = ""
    turns_used: int = 1
    turn1_compile_passed: bool | None = None
    repaired_compile_passed: bool = False
    turn_diagnostics: list[str] = field(default_factory=list)
    raw_completion: str = ""


@dataclass(frozen=True)
class TaskEvalReport:
    """Aggregated evaluation metrics for a single holdout task across `num_samples` completions."""

    benchmark: CanonicalBenchmark
    task_id: str
    original_id: str
    num_samples: int
    num_compiled: int
    num_strict_compiled: int
    num_passed: int
    compile_at_1: float
    strict_compile_at_1: float
    pass_at_1: float
    pass_at_k: dict[int, float]
    samples: list[SampleEvalRecord] = field(default_factory=list)


@dataclass(frozen=True)
class BenchmarkEvalSummary:
    """Per-benchmark aggregate metrics."""

    benchmark: CanonicalBenchmark
    total_tasks: int
    compile_at_1: float
    strict_compile_at_1: float
    pass_at_1: float
    pass_at_k: dict[int, float]


@dataclass(frozen=True)
class HoldoutEvalReport:
    """Complete evaluation report across one or more MoonBit 1.0 holdout benchmarks."""

    total_tasks: int
    compile_at_1: float
    strict_compile_at_1: float
    pass_at_1: float
    pass_at_k: dict[int, float]
    by_benchmark: dict[str, BenchmarkEvalSummary] = field(default_factory=dict)
    task_reports: list[TaskEvalReport] = field(default_factory=list)

    def multi_turn_summary(self) -> dict[str, Any]:
        all_samples = [s for tr in self.task_reports for s in tr.samples]
        if not all_samples:
            return {
                "total_samples": 0,
                "max_turns_observed": 0,
                "avg_turns_used": 0.0,
                "turn1_compile_at_1": 0.0,
                "turn1_compile_failures": 0,
                "repaired_compile_count": 0,
                "repair_compile_recovery_rate": 0.0,
                "repaired_pass_count": 0,
                "repair_pass_recovery_rate": 0.0,
            }
        total_samples = len(all_samples)
        max_turns_obs = max(s.turns_used for s in all_samples)
        avg_turns = sum(s.turns_used for s in all_samples) / total_samples
        t1_pass = [
            s.compile_passed if s.turn1_compile_passed is None else bool(s.turn1_compile_passed)
            for s in all_samples
        ]
        t1_compile_rate = sum(1 for ok in t1_pass if ok) / total_samples
        t1_failures = [s for s, ok in zip(all_samples, t1_pass) if not ok]
        n_fail = len(t1_failures)
        repaired_compile = sum(1 for s in t1_failures if s.compile_passed)
        repaired_pass = sum(1 for s in t1_failures if s.tests_passed)
        return {
            "total_samples": total_samples,
            "max_turns_observed": max_turns_obs,
            "avg_turns_used": avg_turns,
            "turn1_compile_at_1": t1_compile_rate,
            "turn1_compile_failures": n_fail,
            "repaired_compile_count": repaired_compile,
            "repair_compile_recovery_rate": (repaired_compile / n_fail) if n_fail else 0.0,
            "repaired_pass_count": repaired_pass,
            "repair_pass_recovery_rate": (repaired_pass / n_fail) if n_fail else 0.0,
        }

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "total_tasks": self.total_tasks,
            "compile_at_1": self.compile_at_1,
            "strict_compile_at_1": self.strict_compile_at_1,
            "pass_at_1": self.pass_at_1,
            "pass_at_k": {f"pass@{k}": v for k, v in sorted(self.pass_at_k.items())},
            "by_benchmark": {
                bname: {
                    "benchmark": summary.benchmark,
                    "total_tasks": summary.total_tasks,
                    "compile_at_1": summary.compile_at_1,
                    "strict_compile_at_1": summary.strict_compile_at_1,
                    "pass_at_1": summary.pass_at_1,
                    "pass_at_k": {f"pass@{k}": v for k, v in sorted(summary.pass_at_k.items())},
                }
                for bname, summary in sorted(self.by_benchmark.items())
            },
        }
        all_samples = [s for tr in self.task_reports for s in tr.samples]
        if any(s.turns_used > 1 or s.turn1_compile_passed is not None for s in all_samples):
            payload["multi_turn_stats"] = self.multi_turn_summary()
        return payload


@dataclass(frozen=True)
class SweAgiBlocklist:
    """Upstream GitHub repositories and `mooncakes.io` modules excluded due to `SWE-AGI` holdout."""

    blocked_repos: list[str]
    blocked_modules: list[str]
    task_names: list[str]

    def is_repo_blocked(self, repo_or_url: str) -> bool:
        norm = _normalize_github_repo(repo_or_url)
        target = (norm or repo_or_url.strip().strip("/")).lower()
        return any(r.lower() == target for r in self.blocked_repos)

    def is_module_blocked(self, module_spec: str) -> bool:
        base = module_spec.strip().split("@", 1)[0].strip("/")
        target = base.lower()
        return any(m.lower() == target for m in self.blocked_modules)


def _upgrade_legacy_generic_fn_headers(code: str) -> str:
    """Upgrade pre-1.0 `fn name[T](...)` headers in benchmark prompts/tests to 1.0 `fn[T] name(...)`."""
    return _LEGACY_GENERIC_FN_RE.sub(r"\1fn\3 \2(", code)


def _count_top_level_test_blocks_fallback(test_code: str) -> int:
    count = len(re.findall(r"(?m)^[ \t]*test(?:\s+\"[^\"]*\"|\s*\{)", test_code))
    return max(1, count)


def adapt_benchmark_tests_to_1_0(raw_tests: str, migrator: SafeSyntaxMigrator) -> str:
    """Upgrade legacy pre-1.0 assertion macros (`assert_eq!`, `inspect!`, `fail!`, etc.) to MoonBit 1.0.

    Preserves string literals containing `!` intact via the native MoonBit lexer in `mbt_core`.
    """
    clean = _normalize_lf(raw_tests)
    migrated, _, _ = migrator.migrate_source_text(clean)
    upgraded = _upgrade_legacy_generic_fn_headers(migrated).rstrip()
    return upgraded + "\n" if upgraded else ""


def load_parquet_benchmark(
    parquet_path: Path,
    benchmark_name: str,
    migrator: SafeSyntaxMigrator | None = None,
) -> list[HoldoutBenchmarkTask]:
    """Load a holdout benchmark Parquet shard and adapt all test suites to MoonBit 1.0."""
    canonical = normalize_benchmark_name(benchmark_name)
    mig = migrator or SafeSyntaxMigrator()
    df = pl.read_parquet(parquet_path)

    rows = list(df.iter_rows(named=True))
    if not rows:
        return []

    raw_tests_list = [_normalize_lf(str(r["tests"])) for r in rows]

    # Batch-migrate assertions and count AST `TopTest` entries in two fast Wasm batch calls.
    mig_requests = [
        {"id": str(i), "op": "migrate_assertions", "content": raw_t}
        for i, raw_t in enumerate(raw_tests_list)
    ]
    mig_responses = mig.bridge.execute_batch(mig_requests, timeout_sec=60.0)
    adapted_list: list[str] = []
    for i, resp in enumerate(mig_responses):
        if not resp.get("ok"):
            raise RuntimeError(f"Failed to migrate benchmark test row {i}: {resp.get('error')}")
        mig_src = str(resp["result"]["migrated_source"])
        upgraded = _upgrade_legacy_generic_fn_headers(mig_src).rstrip()
        adapted_list.append(upgraded + "\n" if upgraded else "")

    ana_requests = [
        {"id": str(i), "op": "analyze_source", "filename": f"{canonical}_{i}_wbtest.mbt", "content": ad_t}
        for i, ad_t in enumerate(adapted_list)
    ]
    ana_responses = mig.bridge.execute_batch(ana_requests, timeout_sec=60.0)
    test_counts: list[int] = []
    for i, resp in enumerate(ana_responses):
        if resp.get("ok"):
            syms = resp["result"].get("symbols", [])
            cnt = sum(1 for s in syms if isinstance(s, dict) and s.get("kind") == "test")
            test_counts.append(cnt if cnt > 0 else _count_top_level_test_blocks_fallback(adapted_list[i]))
        else:
            test_counts.append(_count_top_level_test_blocks_fallback(adapted_list[i]))

    tasks: list[HoldoutBenchmarkTask] = []
    for idx, row in enumerate(rows):
        raw_tid = row.get("task_id", idx)
        raw_tid_str = str(raw_tid).strip()
        if raw_tid_str.startswith(f"{canonical}/"):
            full_task_id = raw_tid_str
        else:
            full_task_id = f"{canonical}/{raw_tid_str}"

        orig_id = ""
        for col in _ORIGINAL_ID_COLUMNS:
            val = row.get(col)
            if val is not None and str(val).strip():
                orig_id = str(val).strip()
                break
        if not orig_id:
            orig_id = raw_tid_str

        raw_prompt = _normalize_lf(str(row["prompt"]))
        tasks.append(
            HoldoutBenchmarkTask(
                benchmark=canonical,
                task_id=full_task_id,
                original_id=orig_id,
                raw_prompt=raw_prompt,
                raw_tests=raw_tests_list[idx],
                adapted_1_0_tests=adapted_list[idx],
                expected_test_count=test_counts[idx],
            )
        )

    return tasks


def download_and_load_hf_benchmarks(
    config_path: Path,
    cache_dir: Path | None = None,
    migrator: SafeSyntaxMigrator | None = None,
) -> list[HoldoutBenchmarkTask]:
    """Download all locked Hugging Face holdout Parquets defined in `holdout_benchmarks.yaml` and adapt to 1.0."""
    cfg = yaml.safe_load(read_text_bom_safe(config_path)) or {}
    mig = migrator or SafeSyntaxMigrator()
    entries = cfg.get("huggingface_benchmarks", [])
    if not isinstance(entries, list):
        raise ValueError(f"Invalid `huggingface_benchmarks` section in {config_path}")

    all_tasks: list[HoldoutBenchmarkTask] = []
    cache_str = str(cache_dir.resolve()) if cache_dir is not None else None

    for entry in entries:
        dataset_id = str(entry["dataset_id"])
        split = str(entry.get("split", "moonbit"))
        filename = str(entry.get("filename", f"data/{split}-00000-of-00001.parquet"))
        pq_file = hf_hub_download(
            repo_id=dataset_id,
            repo_type="dataset",
            filename=filename,
            cache_dir=cache_str,
        )
        bname = normalize_benchmark_name(dataset_id)
        loaded = load_parquet_benchmark(Path(pq_file), bname, mig)
        expected_rows = entry.get("expected_rows")
        if expected_rows is not None and len(loaded) != int(expected_rows):
            raise ValueError(
                f"Expected {expected_rows} rows for {dataset_id}, got {len(loaded)}"
            )
        all_tasks.extend(loaded)

    return all_tasks


def _strip_markdown_code_fences(completion: str, target_fn_name: str | None = None) -> str:
    """Strip `<think>` blocks and extract MoonBit code via unified CommonMark fence scanning.

    Delegates `<think>` stripping to `reward_server.strip_thinking_blocks` (unclosed `<think>` -> `""`)
    and fence scanning to `reward_server._scan_commonmark_fences` (preserving the `glued[:1]`
    first-block rescue for degenerate base-model repetition loops). For strict CommonMark multi-block
    outputs, picks the **last** MoonBit/unlabeled candidate declaring `target_fn_name`, else falls
    back to the **last** explicit MoonBit block, unlabeled block, or non-empty block.
    """
    cleaned = strip_thinking_blocks(completion)
    if not cleaned:
        return ""

    blocks = _scan_commonmark_fences(cleaned)
    if blocks:
        mbt_or_unlabeled = [
            (lang, body)
            for lang, body in blocks
            if lang in ("", "moonbit", "mbt", "moon") and body.strip()
        ]
        if target_fn_name and mbt_or_unlabeled:
            fn_pat = re.compile(
                rf"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:async[ \t]+)?fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+{re.escape(target_fn_name)}\b"
            )
            matching = [body for _, body in mbt_or_unlabeled if fn_pat.search(body)]
            if matching:
                return matching[-1]

        explicit_mbt = [
            body for lang, body in blocks if lang in ("moonbit", "mbt", "moon") and body.strip()
        ]
        if explicit_mbt:
            return explicit_mbt[-1]
        unlabeled = [body for lang, body in blocks if lang == "" and body.strip()]
        if unlabeled:
            return unlabeled[-1]
        non_empty = [body for _, body in blocks if body.strip()]
        return non_empty[-1] if non_empty else ""

    m_inline = _INLINE_FENCE_RE.match(cleaned)
    if m_inline:
        return m_inline.group(2)

    # Rescue an unclosed opening fence (e.g. generation truncated at max_new_tokens).
    lines = cleaned.split("\n")
    for idx, line in enumerate(lines):
        m_open = _FENCE_OPEN_LINE_RE.match(line)
        if m_open and idx + 1 < len(lines):
            marker = m_open.group(1)
            body = "\n".join(lines[idx + 1 :])
            rbody = body.rstrip()
            if rbody.endswith(marker):
                body = rbody[: -len(marker)]
            return body

    return cleaned


def _lexical_brace_delta(source: str) -> int:
    """Compute net `{` minus `}` outside MoonBit comments, char literals, and string literals.

    Handles `//` comments, `#|` raw multiline strings, `'{'` / `'}'` char literals,
    and `"..."` / `$|...` strings with `\\{...}` interpolation expressions.
    """
    delta = 0
    interp_return_stack: list[tuple[int, str]] = []
    i = 0
    n = len(source)
    mode = "code"  # "code" | "line_comment" | "dquote" | "interp_line" | "squote"

    while i < n:
        ch = source[i]

        if mode == "line_comment":
            if ch == "\n":
                mode = "code"
            i += 1
            continue

        if mode == "squote":
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("'", "\n"):
                mode = "code"
            i += 1
            continue

        if mode in ("dquote", "interp_line"):
            if ch == "\\" and i + 1 < n:
                nxt = source[i + 1]
                if nxt == "{":
                    delta += 1
                    interp_return_stack.append((delta - 1, mode))
                    mode = "code"
                    i += 2
                    continue
                i += 2
                continue
            if mode == "dquote" and (ch == '"' or ch == "\n"):
                mode = "code"
            elif mode == "interp_line" and ch == "\n":
                mode = "code"
            i += 1
            continue

        # mode == "code"
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            mode = "line_comment"
            i += 2
            continue

        if ch == "#" and i + 1 < n and source[i + 1] == "|":
            mode = "line_comment"
            i += 2
            continue

        if ch == "$" and i + 1 < n and source[i + 1] == "|":
            mode = "interp_line"
            i += 2
            continue

        if ch == '"':
            mode = "dquote"
            i += 1
            continue

        if ch == "'":
            mode = "squote"
            i += 1
            continue

        if ch == "{":
            delta += 1
        elif ch == "}":
            delta -= 1
            if interp_return_stack and delta == interp_return_stack[-1][0]:
                _, prev_mode = interp_return_stack.pop()
                mode = prev_mode

        i += 1

    return delta


def _extract_prompt_target_fn_and_preamble(prompt: str) -> tuple[str | None, str]:
    """Return `(target_fn_name, non_comment_preamble_before_target_fn)` from a benchmark prompt."""
    matches = list(_TOP_FN_DECL_RE.finditer(prompt))
    if not matches:
        return None, ""
    last_match = matches[-1]
    fn_name = last_match.group(1)
    prefix = prompt[: last_match.start()]
    preamble_lines = [
        ln
        for ln in prefix.splitlines()
        if ln.strip() and not ln.lstrip().startswith("//")
    ]
    preamble = ("\n".join(preamble_lines) + "\n") if preamble_lines else ""
    return fn_name, preamble


def _extract_top_level_decl_key(line: str) -> tuple[str, str] | None:
    """Return normalized `(kind_group, symbol_name)` for a top-level MoonBit declaration line."""
    m = _TOP_DECL_KEY_RE.match(line)
    if not m:
        return None
    sym = m.group(9)
    if m.group(1) or m.group(2):
        return ("val", sym)
    if m.group(8):
        return ("fn", sym)
    return ("type", sym)


def _collect_top_level_decl_keys(source: str) -> set[tuple[str, str]]:
    """Collect all top-level (brace-depth 0) declaration keys from MoonBit source."""
    keys: set[tuple[str, str]] = set()
    depth = 0
    for line in source.splitlines():
        if depth == 0:
            decl_key = _extract_top_level_decl_key(line)
            if decl_key is not None:
                keys.add(decl_key)
        depth = max(0, depth + _lexical_brace_delta(line))
    return keys


def _missing_preamble_lines(preamble: str, body: str) -> str:
    """Return only preamble lines not already declared in `body` (guards `mceval_hard/196` `let memo`)."""
    if not preamble.strip():
        return ""
    norm_body = re.sub(r"\s+", " ", body)
    declared_top = _collect_top_level_decl_keys(body)
    missing: list[str] = []
    for ln in preamble.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s in body:
            continue
        if re.sub(r"\s+", " ", s) in norm_body:
            continue
        decl_key = _extract_top_level_decl_key(ln)
        if decl_key is not None and decl_key in declared_top:
            continue
        missing.append(ln)
    return ("\n".join(missing) + "\n") if missing else ""


def assemble_prompt_and_completion(prompt: str, completion: str) -> str:
    """Assemble a benchmark `prompt` and model `completion` into a standalone MoonBit 1.0 source file.

    Handles:
    1. `<think>...</think>` stripping (unclosed `<think>` -> `""`) and CommonMark code fences.
    2. Legacy generic prompt headers (`fn f[T](...)` -> `fn[T] f(...)` on the benchmark prompt only).
    3. Full-function completions (model repeats `fn <target_name>... { ... }`) vs body-only completions
       (with or without the trailing `}` closing the prompt's function signature), without duplicating
       non-comment top-level preambles (such as `mceval_hard/196`'s `let memo : Map[...] = {}`).
    """
    upgraded_prompt = _upgrade_legacy_generic_fn_headers(_normalize_lf(prompt)).rstrip()
    target_fn, preamble = _extract_prompt_target_fn_and_preamble(upgraded_prompt)
    clean_comp = _strip_markdown_code_fences(completion, target_fn_name=target_fn)
    if not clean_comp.strip():
        return ""

    is_full_fn = False
    if target_fn:
        redecl_pat = re.compile(
            rf"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:async[ \t]+)?fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+{re.escape(target_fn)}\b"
        )
        if redecl_pat.search(clean_comp):
            is_full_fn = True
    elif not upgraded_prompt.endswith("{"):
        is_full_fn = True

    if is_full_fn:
        body = clean_comp.strip("\n")
        missing_pre = _missing_preamble_lines(preamble, body)
        if missing_pre:
            return f"{missing_pre}{body}\n"
        return f"{body}\n"

    # Body-only completion attached to `upgraded_prompt`
    prompt_delta = _lexical_brace_delta(upgraded_prompt)
    comp_delta = _lexical_brace_delta(clean_comp)
    comp_body = clean_comp.rstrip()

    if upgraded_prompt.endswith("{") and prompt_delta > 0 and comp_delta == 0:
        closing = "\n".join("}" for _ in range(prompt_delta))
        if comp_body:
            return f"{upgraded_prompt}\n{comp_body}\n{closing}\n"
        return f"{upgraded_prompt}\n{closing}\n"

    if comp_body:
        return f"{upgraded_prompt}\n{comp_body}\n"
    return f"{upgraded_prompt}\n"


def _promote_entry_to_pub_for_strict_check(assembled_code: str, target_fn: str | None) -> str:
    """Promote private benchmark entry `fn <target_fn>` to `pub fn` when checking `--deny-warn`.

    Devy1 prompts omit `pub` on the target signature (`fn has_close_elements(...)`), which causes
    `moon check --deny-warn` to emit `Unused function '<target_fn>'` during non-test compilation even
    when `eval_wbtest.mbt` calls it. Promoting only the prompt's entry function avoids false negatives
    while still catching genuine warnings (such as unused local variables) inside the completion.
    """
    if not target_fn:
        return assembled_code
    pat = re.compile(
        rf"(?m)^([ \t]*)((?:async[ \t]+)?fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+{re.escape(target_fn)}\b)"
    )
    return pat.sub(r"\1pub \2", assembled_code, count=1)


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """Compute the exact numerically-stable unbiased `pass@k` estimator (Chen et al., 2021).

    Formula: `1.0 - prod(1.0 - k / i for i in range(n - c + 1, n + 1))` if `n - c >= k` else `1.0`.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if num_samples < 0 or num_correct < 0 or num_correct > num_samples:
        raise ValueError(
            f"Invalid sample counts: num_samples={num_samples}, num_correct={num_correct}"
        )
    if num_samples < k:
        raise ValueError(
            f"num_samples ({num_samples}) must be >= k ({k}) to compute unbiased pass@{k}"
        )
    if num_correct == 0:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    prod_fail = math.prod(
        1.0 - (k / i) for i in range(num_samples - num_correct + 1, num_samples + 1)
    )
    return float(1.0 - prod_fail)


def _normalize_predictions_map(
    tasks: Sequence[HoldoutBenchmarkTask],
    predictions: Mapping[str, Sequence[str] | str] | Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Normalize dict or JSONL-record predictions into `{task.task_id: [completion, ...]}`."""
    raw_map: dict[str, list[str]] = {}

    if isinstance(predictions, Mapping):
        for key, val in predictions.items():
            k_str = str(key).strip()
            if isinstance(val, str):
                raw_map[k_str] = [val]
            else:
                raw_map[k_str] = [str(item) for item in val]
    else:
        for rec in predictions:
            tid_val = rec.get("task_id") if "task_id" in rec else rec.get("original_id")
            if tid_val is None:
                raise ValueError(f"Prediction record missing 'task_id': {rec!r}")
            b_val = rec.get("benchmark")
            k_str = str(tid_val).strip()
            if b_val and "/" not in k_str:
                k_str = f"{normalize_benchmark_name(str(b_val))}/{k_str}"

            bucket = raw_map.setdefault(k_str, [])
            if "completions" in rec and isinstance(rec["completions"], Sequence) and not isinstance(rec["completions"], str):
                bucket.extend(str(c) for c in rec["completions"])
            elif "samples" in rec and isinstance(rec["samples"], Sequence) and not isinstance(rec["samples"], str):
                bucket.extend(str(c) for c in rec["samples"])
            else:
                for field_name in ("completion", "prediction", "response", "solution", "code"):
                    if field_name in rec and rec[field_name] is not None:
                        bucket.append(str(rec[field_name]))
                        break

    benchmarks_present = {t.benchmark for t in tasks}
    single_benchmark = len(benchmarks_present) == 1

    resolved: dict[str, list[str]] = {}
    for task in tasks:
        short_id = task.task_id.split("/", 1)[1] if "/" in task.task_id else task.task_id
        if task.task_id in raw_map:
            resolved[task.task_id] = raw_map[task.task_id]
        elif task.original_id in raw_map:
            resolved[task.task_id] = raw_map[task.original_id]
        elif single_benchmark and short_id in raw_map:
            resolved[task.task_id] = raw_map[short_id]
        else:
            resolved[task.task_id] = []

    return resolved


def load_predictions_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    """Load prediction records from a UTF-8 JSONL file."""
    return read_jsonl(path)


_HARD_COMPILE_ERROR_DIAG_RE = re.compile(
    r"(?m)^[^\r\n]+:\d+:\d+(?:-\d+:\d+)?[ \t]+\[E?[1-9]\d{3,}\][ \t]+(?!Error[ \t]+Warning\b|Warning\b)"
)


def _is_definitely_hard_compile_error(stderr: str) -> bool:
    """Return True only when `--no-render` diagnostics contain a real non-warning error (`[E1000+]`).

    Conservative fail-safe: returns False for warning-only failures (`[E0xxx] Error Warning (...)`)
    or unrecognized/empty diagnostic formats so `_verify_assembled_and_strict` safely falls back
    to `deny_warn=False`.
    """
    return bool(stderr and _HARD_COMPILE_ERROR_DIAG_RE.search(stderr))


def _verify_assembled_and_strict(
    task: HoldoutBenchmarkTask,
    target_fn: str | None,
    assembled: str,
    pool: SnippetSandboxPool,
) -> tuple[SnippetEvalResult, bool]:
    """Semantically equivalent fast path for `(compile@1, strict_compile@1, pass@k)`.

    - When `strict_impl == assembled` (entry is already `pub` or no target fn), try
      `deny_warn=True` first so clean completions AND hard compile errors finish in a
      single `moon test` run; only fall back to `deny_warn=False` when compilation failed
      without a confirmed hard non-warning error (e.g. warning-only failure).
    - When `strict_impl != assembled` (Devy1 private `fn` promoted to `pub fn`), run
      functional `verify_submission(..., deny_warn=False)` once, and if it compiles,
      run a single `check_impl_only(strict_impl, deny_warn=True)` (`moon check --no-mbti
      --deny-warn`) instead of a redundant second full `moon test`.
    """
    strict_impl = _promote_entry_to_pub_for_strict_check(assembled, target_fn)
    if strict_impl == assembled:
        ev_strict = pool.verify_submission(
            task_id=task.task_id,
            impl_code=assembled,
            test_code=task.adapted_1_0_tests,
            test_filename="eval_wbtest.mbt",
            expected_test_count=task.expected_test_count,
            enforce_anticheat=True,
            deny_warn=True,
        )
        if ev_strict.compile_passed:
            return ev_strict, True
        if (
            not ev_strict.anticheat_passed
            or ev_strict.timed_out
            or ev_strict.output_truncated
            or _is_definitely_hard_compile_error(ev_strict.stderr)
        ):
            return ev_strict, False
        ev = pool.verify_submission(
            task_id=task.task_id,
            impl_code=assembled,
            test_code=task.adapted_1_0_tests,
            test_filename="eval_wbtest.mbt",
            expected_test_count=task.expected_test_count,
            enforce_anticheat=True,
            deny_warn=False,
        )
        return ev, False

    ev = pool.verify_submission(
        task_id=task.task_id,
        impl_code=assembled,
        test_code=task.adapted_1_0_tests,
        test_filename="eval_wbtest.mbt",
        expected_test_count=task.expected_test_count,
        enforce_anticheat=True,
        deny_warn=False,
    )
    strict_ok = False
    if ev.compile_passed:
        check_impl_fn = getattr(pool, "check_impl_only", None)
        if callable(check_impl_fn):
            strict_ok = bool(check_impl_fn(strict_impl, deny_warn=True).passed)
        else:
            ev_strict = pool.verify_submission(
                task_id=f"{task.task_id}:strict",
                impl_code=strict_impl,
                test_code=task.adapted_1_0_tests,
                test_filename="eval_wbtest.mbt",
                expected_test_count=task.expected_test_count,
                enforce_anticheat=False,
                deny_warn=True,
            )
            strict_ok = ev_strict.compile_passed
    return ev, strict_ok


def evaluate_predictions(
    tasks: Sequence[HoldoutBenchmarkTask],
    predictions: Mapping[str, Sequence[str] | str] | Sequence[Mapping[str, Any]],
    pool: SnippetSandboxPool,
    *,
    ks: Sequence[int] = (1,),
) -> HoldoutEvalReport:
    """Evaluate generated completions on MoonBit 1.0 holdout tasks inside `SnippetSandboxPool`.

    Enforces `enforce_anticheat=True` on `impl.mbt` (blocking `println("Total tests: 999...")`,
    injected `test` blocks, `abort("todo")` stubs, and `extern` FFI) while mounting `adapted_1_0_tests`
    as `eval_wbtest.mbt` (`deny_warn=False` for functional `compile@1` and `pass@k`, plus a separate
    `--deny-warn` check for `strict_compile@1`).
    """
    k_values = sorted({int(k) for k in ks})
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError(f"ks must contain positive integers, got {ks!r}")

    pred_by_task = _normalize_predictions_map(tasks, predictions)

    def _eval_single_task(task: HoldoutBenchmarkTask) -> TaskEvalReport:
        raw_samples = pred_by_task.get(task.task_id, [])
        target_fn, _ = _extract_prompt_target_fn_and_preamble(
            _upgrade_legacy_generic_fn_headers(task.raw_prompt)
        )

        sample_records: list[SampleEvalRecord] = []
        num_compiled = 0
        num_strict_compiled = 0
        num_passed = 0

        for s_idx, raw_comp in enumerate(raw_samples):
            assembled = assemble_prompt_and_completion(task.raw_prompt, raw_comp)
            ev, strict_ok = _verify_assembled_and_strict(task, target_fn, assembled, pool)

            if ev.compile_passed:
                num_compiled += 1
            if strict_ok:
                num_strict_compiled += 1
            if ev.tests_passed and ev.anticheat_passed:
                num_passed += 1

            sample_records.append(
                SampleEvalRecord(
                    sample_index=s_idx,
                    assembled_code=assembled,
                    compile_passed=ev.compile_passed,
                    strict_compile_passed=strict_ok,
                    tests_passed=bool(ev.tests_passed and ev.anticheat_passed),
                    anticheat_passed=ev.anticheat_passed,
                    timed_out=ev.timed_out,
                    anticheat_violations=list(ev.anticheat_violations),
                    stderr=ev.stderr,
                    turns_used=1,
                    turn1_compile_passed=ev.compile_passed,
                    repaired_compile_passed=False,
                    raw_completion=raw_comp,
                )
            )

        n_samples = len(sample_records)
        if n_samples == 0:
            c_at_1 = 0.0
            sc_at_1 = 0.0
            p_at_k = {k: 0.0 for k in k_values}
            p_at_1 = 0.0
        else:
            c_at_1 = num_compiled / n_samples
            sc_at_1 = num_strict_compiled / n_samples
            p_at_k = {
                k: estimate_pass_at_k(n_samples, num_passed, k)
                for k in k_values
            }
            p_at_1 = p_at_k.get(1, estimate_pass_at_k(n_samples, num_passed, 1))

        return TaskEvalReport(
            benchmark=task.benchmark,
            task_id=task.task_id,
            original_id=task.original_id,
            num_samples=n_samples,
            num_compiled=num_compiled,
            num_strict_compiled=num_strict_compiled,
            num_passed=num_passed,
            compile_at_1=c_at_1,
            strict_compile_at_1=sc_at_1,
            pass_at_1=p_at_1,
            pass_at_k=p_at_k,
            samples=sample_records,
        )

    pool_workers = max(1, int(getattr(pool, "pool_size", 1)))
    if pool_workers > 1 and len(tasks) > 1:
        bridge_obj = getattr(pool, "bridge", None)
        if bridge_obj is not None and hasattr(bridge_obj, "ensure_built"):
            bridge_obj.ensure_built()
        with ThreadPoolExecutor(max_workers=min(pool_workers, len(tasks))) as executor:
            task_reports = list(executor.map(_eval_single_task, tasks))
    else:
        task_reports = [_eval_single_task(task) for task in tasks]

    def _summarize(subset: Sequence[TaskEvalReport]) -> tuple[float, float, float, dict[int, float]]:
        if not subset:
            return 0.0, 0.0, 0.0, {k: 0.0 for k in k_values}
        denom = len(subset)
        mean_c1 = sum(r.compile_at_1 for r in subset) / denom
        mean_sc1 = sum(r.strict_compile_at_1 for r in subset) / denom
        mean_p1 = sum(r.pass_at_1 for r in subset) / denom
        mean_pk = {
            k: sum(r.pass_at_k[k] for r in subset) / denom
            for k in k_values
        }
        return mean_c1, mean_sc1, mean_p1, mean_pk

    overall_c1, overall_sc1, overall_p1, overall_pk = _summarize(task_reports)
    by_bench: dict[str, BenchmarkEvalSummary] = {}
    for bname in sorted({r.benchmark for r in task_reports}):
        b_subset = [r for r in task_reports if r.benchmark == bname]
        bc1, bsc1, bp1, bpk = _summarize(b_subset)
        by_bench[bname] = BenchmarkEvalSummary(
            benchmark=bname,
            total_tasks=len(b_subset),
            compile_at_1=bc1,
            strict_compile_at_1=bsc1,
            pass_at_1=bp1,
            pass_at_k=bpk,
        )

    return HoldoutEvalReport(
        total_tasks=len(task_reports),
        compile_at_1=overall_c1,
        strict_compile_at_1=overall_sc1,
        pass_at_1=overall_p1,
        pass_at_k=overall_pk,
        by_benchmark=by_bench,
        task_reports=task_reports,
    )


def _normalize_github_repo(raw: str) -> str | None:
    """Extract canonical `owner/repo` from a GitHub URL or `owner/repo` string."""
    s = raw.strip().strip("\"'`<>()[]{},;")
    if not s:
        return None

    for regex in (_GITHUB_HTTPS_RE, _GITHUB_SSH_RE):
        m = regex.search(s)
        if m:
            owner = m.group(1).strip(".")
            repo = m.group(2).rstrip(".")
            if repo.lower().endswith(".git"):
                repo = repo[:-4]
            if (
                owner
                and repo
                and owner.lower() not in _RESERVED_GITHUB_OWNERS
            ):
                return f"{owner}/{repo}"
            return None

    if "://" not in s and ":" not in s and s.count("/") == 1:
        owner, repo = s.split("/", 1)
        owner = owner.strip(".")
        repo = repo.rstrip(".")
        if repo.lower().endswith(".git"):
            repo = repo[:-4]
        if (
            owner
            and repo
            and re.fullmatch(r"[A-Za-z0-9_.-]+", owner)
            and re.fullmatch(r"[A-Za-z0-9_.-]+", repo)
            and owner.lower() not in _RESERVED_GITHUB_OWNERS
        ):
            return f"{owner}/{repo}"

    return None


def _normalize_mooncakes_module(raw: str) -> str | None:
    """Validate and normalize an `author/module` mooncakes.io identifier."""
    s = raw.strip().strip("\"'`<>()[]{},;").split("@", 1)[0].strip("/")
    if s.count("/") != 1:
        return None
    author, mod = s.split("/", 1)
    mod = mod.rstrip(".")
    if not (
        author
        and mod
        and re.fullmatch(r"[A-Za-z0-9_.-]+", author)
        and re.fullmatch(r"[A-Za-z0-9_.-]+", mod)
    ):
        return None
    if author.lower() in _RESERVED_MOONCAKES_PREFIXES:
        return None
    return f"{author}/{mod}"


def _extract_from_moon_mod_text(
    filename: str,
    content: str,
) -> tuple[list[str], list[str]]:
    """Extract `(repos, modules)` from `moon.mod` or `moon.mod.json` text."""
    repos: list[str] = []
    modules: list[str] = []

    if filename.lower().endswith(".json"):
        try:
            obj = json.loads(content)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            mod_name = obj.get("name")
            if isinstance(mod_name, str):
                norm_mod = _normalize_mooncakes_module(mod_name)
                if norm_mod:
                    modules.append(norm_mod)
            repo_val = obj.get("repository")
            if isinstance(repo_val, str):
                norm_repo = _normalize_github_repo(repo_val)
                if norm_repo:
                    repos.append(norm_repo)
    else:
        for key, val in _MOON_MOD_ASSIGN_RE.findall(content):
            k_low = key.lower()
            if k_low == "name":
                norm_mod = _normalize_mooncakes_module(val)
                if norm_mod:
                    modules.append(norm_mod)
            elif k_low == "repository":
                norm_repo = _normalize_github_repo(val)
                if norm_repo:
                    repos.append(norm_repo)

    return repos, modules


def _extract_from_free_text(content: str) -> tuple[list[str], list[str]]:
    """Extract GitHub repos and mooncakes.io module names from Markdown or `.gitmodules` text."""
    repos: list[str] = []
    modules: list[str] = []

    for m in _GITHUB_HTTPS_RE.finditer(content):
        norm_repo = _normalize_github_repo(m.group(0))
        if norm_repo:
            repos.append(norm_repo)
    for m in _GITHUB_SSH_RE.finditer(content):
        norm_repo = _normalize_github_repo(m.group(0))
        if norm_repo:
            repos.append(norm_repo)

    for m in _MOONCAKES_URL_RE.finditer(content):
        norm_mod = _normalize_mooncakes_module(m.group(1))
        if norm_mod:
            modules.append(norm_mod)
    for m in _MOON_ADD_RE.finditer(content):
        norm_mod = _normalize_mooncakes_module(m.group(1))
        if norm_mod:
            modules.append(norm_mod)

    return repos, modules


def extract_swe_agi_blocklist(
    config_path: Path,
    swe_agi_dir: Path | None = None,
) -> SweAgiBlocklist:
    """Extract upstream GitHub repositories and `mooncakes.io` modules to exclude for `SWE-AGI`.

    Reads `swe_agi_holdout` from `configs/holdout_benchmarks.yaml` and, when `swe_agi_dir` is
    provided, scans `.gitmodules` and `tasks/<task_name>/` (`moon.mod`, `moon.mod.json`,
    `README.md`, `TASK.md`, `.gitmodules`) for upstream repository URLs and module names.
    """
    cfg = yaml.safe_load(read_text_bom_safe(config_path)) or {}
    swe_cfg = cfg.get("swe_agi_holdout", {}) or {}

    repo_seen_lower: dict[str, str] = {}
    mod_seen_lower: dict[str, str] = {}
    task_seen: list[str] = []
    task_seen_set: set[str] = set()

    def _add_repo(candidate: str, *, allow_self_holdout: bool = False) -> None:
        norm = _normalize_github_repo(candidate)
        if not norm:
            return
        low = norm.lower()
        if not allow_self_holdout and low in _PROTECTED_FOUNDATION_REPOS:
            return
        if low not in repo_seen_lower:
            repo_seen_lower[low] = norm

    def _add_module(candidate: str) -> None:
        norm = _normalize_mooncakes_module(candidate)
        if not norm:
            return
        low = norm.lower()
        if low in _PROTECTED_FOUNDATION_MODULES:
            return
        if low not in mod_seen_lower:
            mod_seen_lower[low] = norm

    def _add_task(tname: str) -> None:
        clean = tname.strip()
        if clean and clean not in task_seen_set:
            task_seen_set.add(clean)
            task_seen.append(clean)

    for key in ("repo", "eval_repo"):
        val = swe_cfg.get(key)
        if isinstance(val, str) and val.strip():
            _add_repo(val, allow_self_holdout=True)

    for extra_repo in swe_cfg.get("upstream_repos", []) or []:
        if isinstance(extra_repo, str):
            _add_repo(extra_repo)

    for extra_mod in swe_cfg.get("upstream_modules", []) or []:
        if isinstance(extra_mod, str):
            _add_module(extra_mod)

    for t in swe_cfg.get("tasks", []) or []:
        if isinstance(t, str):
            _add_task(t)

    if swe_agi_dir is not None and swe_agi_dir.is_dir():
        root = swe_agi_dir.resolve()
        root_gitmodules = root / ".gitmodules"
        if root_gitmodules.is_file():
            r_list, m_list = _extract_from_free_text(read_text_bom_safe(root_gitmodules))
            for r in r_list:
                _add_repo(r)
            for m in m_list:
                _add_module(m)

        tasks_root = root / "tasks"
        if tasks_root.is_dir():
            for child in sorted(tasks_root.iterdir(), key=lambda p: p.name):
                if child.is_dir() and not child.name.startswith("."):
                    _add_task(child.name)

            target_filenames_lower = {
                "moon.mod",
                "moon.mod.json",
                "readme.md",
                "readme.mbt.md",
                "task.md",
                ".gitmodules",
            }
            for tname in task_seen:
                tdir = tasks_root / tname
                if not tdir.is_dir():
                    continue
                for fpath in iter_project_files(tdir):
                    fname_low = fpath.name.lower()
                    if fname_low not in target_filenames_lower:
                        continue
                    text = read_text_bom_safe(fpath)
                    if fname_low in ("moon.mod", "moon.mod.json"):
                        r_list, m_list = _extract_from_moon_mod_text(fpath.name, text)
                        for r in r_list:
                            _add_repo(r)
                        for m in m_list:
                            _add_module(m)
                    r_free, m_free = _extract_from_free_text(text)
                    for r in r_free:
                        _add_repo(r)
                    for m in m_free:
                        _add_module(m)

    return SweAgiBlocklist(
        blocked_repos=sorted(repo_seen_lower.values(), key=str.lower),
        blocked_modules=sorted(mod_seen_lower.values(), key=str.lower),
        task_names=task_seen,
    )


# ---------------------------------------------------------------------------
# Protocol Metadata, Paired McNemar Exact Test, HTTP Clients & Zero-Leak Eval
# ---------------------------------------------------------------------------

EvalProvider = Literal["openai", "ollama", "jsonl"]
ChatTemplateMode = Literal["auto", "true", "false"]
RawPromptStyle = Literal["completion", "fallback_chat"]

_HOST_PATH_SANITIZE_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s:\"']+|/(?:tmp|var|home|Users|root|opt|mnt|workspace|content)[^\s:\"']*)[/\\]([^/\\\s:\"']+\.mbt)"
)


@dataclass(frozen=True)
class EvalProtocolMetadata:
    """Explicit evaluation protocol fields emitted into every JSON and Markdown report."""

    model: str
    max_new_tokens: int
    max_turns: int
    num_samples: int
    temperature: float
    chat_template: bool
    thinking_enabled: bool
    provider: str = "jsonl"
    chat_template_mode: str = "auto"
    reasoning_budget: str | int | None = None
    endpoint: str = ""
    raw_prompt_style: str = "completion"

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "max_new_tokens": int(self.max_new_tokens),
            "max_turns": int(self.max_turns),
            "num_samples": int(self.num_samples),
            "temperature": float(self.temperature),
            "chat_template": bool(self.chat_template),
            "thinking_enabled": bool(self.thinking_enabled),
            "provider": self.provider,
            "chat_template_mode": self.chat_template_mode,
            "reasoning_budget": self.reasoning_budget,
            "endpoint": self.endpoint,
            "raw_prompt_style": self.raw_prompt_style,
        }


def parse_reasoning_budget(raw: str | int | None) -> tuple[bool, str | int | None]:
    """Parse `--reasoning-budget` into `(thinking_enabled, normalized_budget)`."""
    if raw is None:
        return False, None
    if isinstance(raw, bool):
        return bool(raw), ("enabled" if raw else 0)
    if isinstance(raw, int):
        if raw > 0:
            return True, raw
        return False, 0
    s = str(raw).strip().lower()
    if not s:
        return False, None
    if s in ("0", "off", "none", "false", "disabled"):
        return False, 0
    if s in ("minimal", "low", "medium", "high", "xhigh"):
        return True, s
    if s in ("on", "true", "enabled"):
        return True, "enabled"
    if s.isdigit():
        val = int(s)
        return (val > 0), val
    raise ValueError(
        f"Unsupported --reasoning-budget value {raw!r}; expected positive integer, "
        "'0'/'off'/'none', or effort ('low', 'medium', 'high')."
    )


def resolve_use_chat_template(mode: str, *, provider: str) -> bool:
    """Resolve `--use-chat-template auto|true|false` into an explicit boolean."""
    norm = str(mode).strip().lower()
    if norm == "true":
        return True
    if norm == "false":
        return False
    if norm == "auto":
        return provider != "jsonl"
    raise ValueError(
        f"Unsupported --use-chat-template value {mode!r}; expected 'auto', 'true', or 'false'."
    )


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _extract_openai_message_text(message_obj: Mapping[str, Any]) -> str:
    content = message_obj.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "".join(parts)
    return ""


def _resolve_openai_endpoint(base_url: str, *, use_chat_template: bool) -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        base = "https://api.openai.com/v1"
    if use_chat_template:
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/completions"):
            return base[: -len("/completions")] + "/chat/completions"
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    if base.endswith("/chat/completions"):
        return base[: -len("/chat/completions")] + "/completions"
    if base.endswith("/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/completions"
    return f"{base}/v1/completions"


def _resolve_ollama_endpoint(base_url: str, *, use_chat_template: bool) -> str:
    base = base_url.strip().rstrip("/")
    if not base:
        base = "http://127.0.0.1:11434"
    for suffix in ("/api/chat", "/api/generate"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return f"{base}/api/chat" if use_chat_template else f"{base}/api/generate"


@runtime_checkable
class EvalModelClient(Protocol):
    """Minimal generation protocol shared across OpenAI-compatible, Ollama, and mock eval clients."""

    def endpoint_url(self, *, use_chat_template: bool) -> str:
        ...

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        ...

    def generate_raw(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        ...

    def close(self) -> None:
        ...


class OpenAICompatibleEvalClient:
    """HTTP client supporting OpenAI-compatible `/v1/chat/completions` and raw `/v1/completions`."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_budget: str | int | None = None,
        enable_thinking: bool | None = None,
        stop: Sequence[str] | None = None,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.strip() or "https://api.openai.com/v1"
        self._api_key = (api_key if api_key is not None else os.environ.get(api_key_env, "")).strip()
        self.thinking_enabled, self.reasoning_budget = parse_reasoning_budget(reasoning_budget)
        if enable_thinking is not None:
            self._explicit_enable_thinking: bool | None = bool(enable_thinking)
        elif reasoning_budget is not None and str(reasoning_budget).strip() != "":
            self._explicit_enable_thinking = bool(self.thinking_enabled)
        else:
            self._explicit_enable_thinking = None
        self.stop: tuple[str, ...] = tuple(str(s) for s in (stop or ()) if str(s))
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            trust_env = not _is_loopback_url(self.base_url)
            self._client = httpx.Client(
                timeout=self.timeout_sec,
                trust_env=trust_env,
                transport=transport,
            )

    def endpoint_url(self, *, use_chat_template: bool) -> str:
        return _resolve_openai_endpoint(self.base_url, use_chat_template=use_chat_template)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _post_json(self, url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(url, json=dict(payload), headers=self._headers())
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict):
                    raise RuntimeError(f"Expected JSON object from {url}, got {type(data).__name__}")
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise RuntimeError(f"HTTP request to {url} failed after {self.max_retries} attempts: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                body_preview = (exc.response.text or "")[:400]
                raise RuntimeError(
                    f"HTTP {exc.response.status_code} from {url}: {body_preview}"
                ) from exc
        raise RuntimeError(f"HTTP request to {url} failed: {last_err}")

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        url = self.endpoint_url(use_chat_template=True)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in messages
            ],
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if self.stop:
            payload["stop"] = list(self.stop)
        if isinstance(self.reasoning_budget, str) and self.reasoning_budget in (
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
        ):
            payload["reasoning_effort"] = self.reasoning_budget
        elif isinstance(self.reasoning_budget, int) and self.reasoning_budget > 0:
            payload["reasoning"] = {"max_tokens": int(self.reasoning_budget)}
        if self._explicit_enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self._explicit_enable_thinking}

        try:
            data = self._post_json(url, payload)
        except RuntimeError as exc:
            err_text = str(exc)
            if (
                "chat_template_kwargs" in payload
                and "HTTP 400" in err_text
                and (
                    "chat_template_kwargs" in err_text
                    or "Unrecognized request argument" in err_text
                    or "Extra inputs are not permitted" in err_text
                )
            ):
                fallback_payload = dict(payload)
                fallback_payload.pop("chat_template_kwargs", None)
                data = self._post_json(url, fallback_payload)
            else:
                raise
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            return ""
        msg = choices[0].get("message")
        if isinstance(msg, Mapping):
            return _extract_openai_message_text(msg)
        return str(choices[0].get("text") or "")

    def generate_raw(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        url = self.endpoint_url(use_chat_template=False)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if self.stop:
            payload["stop"] = list(self.stop)

        data = self._post_json(url, payload)
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            return ""
        return str(choices[0].get("text") or "")

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class OllamaEvalClient:
    """HTTP client supporting Ollama `/api/chat` and raw `/api/generate` (`raw: true`)."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        reasoning_budget: str | int | None = None,
        timeout_sec: float = 120.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.strip() or "http://127.0.0.1:11434"
        self.thinking_enabled, self.reasoning_budget = parse_reasoning_budget(reasoning_budget)
        self.timeout_sec = float(timeout_sec)
        self.max_retries = max(1, int(max_retries))
        self._owns_client = client is None
        if client is not None:
            self._client = client
        else:
            trust_env = not _is_loopback_url(self.base_url)
            self._client = httpx.Client(
                timeout=self.timeout_sec,
                trust_env=trust_env,
                transport=transport,
            )

    def endpoint_url(self, *, use_chat_template: bool) -> str:
        return _resolve_ollama_endpoint(self.base_url, use_chat_template=use_chat_template)

    def _post_json(self, url: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(
                    url,
                    json=dict(payload),
                    headers={"Content-Type": "application/json"},
                )
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                resp.raise_for_status()
                data = resp.json()
                if not isinstance(data, dict):
                    raise RuntimeError(f"Expected JSON object from {url}, got {type(data).__name__}")
                return data
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    continue
                raise RuntimeError(f"Ollama request to {url} failed after {self.max_retries} attempts: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                body_preview = (exc.response.text or "")[:400]
                raise RuntimeError(
                    f"Ollama HTTP {exc.response.status_code} from {url}: {body_preview}"
                ) from exc
        raise RuntimeError(f"Ollama request to {url} failed: {last_err}")

    def _build_options(
        self,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "num_predict": int(max_new_tokens),
            "temperature": float(temperature),
        }
        if seed is not None:
            opts["seed"] = int(seed)
        return opts

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        url = self.endpoint_url(use_chat_template=True)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in messages
            ],
            "stream": False,
            "options": self._build_options(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed,
            ),
        }
        if self.reasoning_budget is not None:
            payload["think"] = bool(self.thinking_enabled)
        data = self._post_json(url, payload)
        msg = data.get("message")
        if isinstance(msg, Mapping):
            return str(msg.get("content") or "")
        return str(data.get("response") or "")

    def generate_raw(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        seed: int | None = None,
    ) -> str:
        url = self.endpoint_url(use_chat_template=False)
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "raw": True,
            "stream": False,
            "options": self._build_options(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed,
            ),
        }
        if self.reasoning_budget is not None:
            payload["think"] = bool(self.thinking_enabled)
        data = self._post_json(url, payload)
        return str(data.get("response") or "")

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def render_fallback_chat_prompt(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Deterministic `### Role:` prompt format matching `proxy_eval.py:1659-1662`."""
    chunks = [
        f"### {str(m.get('role', 'user')).strip().capitalize()}:\n{str(m.get('content', ''))}"
        for m in messages
    ]
    if add_generation_prompt:
        chunks.append("### Assistant:\n")
    return "\n\n".join(chunks)


def build_holdout_turn1_messages(task: HoldoutBenchmarkTask) -> list[dict[str, str]]:
    """Construct Turn-1 chat messages aligned with `proxy_eval.py:1688-1699`."""
    user_msg = (
        "Complete the following MoonBit 1.0 function cleanly with zero compiler warnings:\n\n"
        f"```moonbit\n{task.raw_prompt}\n```"
    )
    return [
        {"role": "system", "content": EVAL_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def build_holdout_raw_prompt(
    task: HoldoutBenchmarkTask,
    *,
    raw_prompt_style: RawPromptStyle = "completion",
) -> str:
    """Build Turn-1 raw completion prompt (`completion` or `fallback_chat`)."""
    if raw_prompt_style == "fallback_chat":
        return render_fallback_chat_prompt(
            build_holdout_turn1_messages(task),
            add_generation_prompt=True,
        )
    return task.raw_prompt


def build_repair_user_message(diag_text: str) -> str:
    """Build a zero-leak compiler-error repair prompt containing `moon check` diagnostics only."""
    return (
        "Your previous MoonBit 1.0 code failed `moon check` with the following compiler error(s):\n\n"
        f"```text\n{diag_text.strip()}\n```\n\n"
        "Fix all compiler errors and return the complete, corrected MoonBit 1.0 implementation "
        "inside a single ```moonbit code block."
    )


def build_raw_repair_prompt(
    raw_task_prompt: str,
    previous_assembled_code: str,
    diag_text: str,
    *,
    raw_prompt_style: RawPromptStyle = "completion",
) -> str:
    """Build a raw-endpoint multi-turn repair prompt with zero test leakage."""
    prev_block = previous_assembled_code.rstrip()
    if raw_prompt_style == "fallback_chat":
        msgs = [
            {"role": "system", "content": EVAL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Complete the following MoonBit 1.0 function cleanly with zero compiler warnings:\n\n"
                    f"```moonbit\n{raw_task_prompt}\n```"
                ),
            },
            {"role": "assistant", "content": f"```moonbit\n{prev_block}\n```"},
            {"role": "user", "content": build_repair_user_message(diag_text)},
        ]
        return render_fallback_chat_prompt(msgs, add_generation_prompt=True)

    return (
        f"// Original specification:\n{raw_task_prompt}\n\n"
        f"// Previous attempt failed `moon check`:\n```moonbit\n{prev_block}\n```\n\n"
        f"// Compiler errors:\n{diag_text.strip()}\n\n"
        "// Corrected MoonBit 1.0 implementation:\n"
    )


def _format_zero_leak_diagnostics(
    error_diags: Sequence[CompilerDiagnostic],
    chk: ImplCheckResult,
    *,
    max_diags: int = 8,
    max_chars: int = 2000,
) -> str:
    if error_diags:
        parts = [d.format_for_prompt() for d in error_diags[:max_diags]]
        rendered = "\n\n".join(parts)
    else:
        raw_clean = _HOST_PATH_SANITIZE_RE.sub(r"\1", _normalize_lf(chk.raw_output).strip())
        if chk.timed_out:
            rendered = "ERROR impl.mbt:1:1: `moon check` timed out."
        elif raw_clean:
            rendered = raw_clean
        else:
            rendered = f"ERROR impl.mbt:1:1: `moon check` failed with exit code {chk.returncode}."

    if len(rendered) > max_chars:
        rendered = rendered[: max_chars - 16].rstrip() + "\n... [truncated]"
    return rendered


def _assert_zero_leak_diagnostics(diag_text: str) -> None:
    low = diag_text.lower()
    if "eval_wbtest" in low or "eval_test" in low:
        raise RuntimeError(
            "Zero-leak invariant violated: repair diagnostics referenced test file."
        )


def _evaluate_assembled_sample_final(
    task: HoldoutBenchmarkTask,
    target_fn: str | None,
    assembled: str,
    pool: SnippetSandboxPool,
    *,
    sample_index: int,
    raw_completion: str,
    turns_used: int,
    turn1_compile_passed: bool | None,
    turn_diagnostics: list[str],
) -> SampleEvalRecord:
    """Run official final `verify_submission` (`eval_wbtest.mbt` + anticheat + strict check)."""
    ev, strict_ok = _verify_assembled_and_strict(task, target_fn, assembled, pool)

    resolved_t1 = ev.compile_passed if turn1_compile_passed is None else bool(turn1_compile_passed)
    repaired_compile = bool((not resolved_t1) and ev.compile_passed)
    return SampleEvalRecord(
        sample_index=sample_index,
        assembled_code=assembled,
        compile_passed=ev.compile_passed,
        strict_compile_passed=strict_ok,
        tests_passed=bool(ev.tests_passed and ev.anticheat_passed),
        anticheat_passed=ev.anticheat_passed,
        timed_out=ev.timed_out,
        anticheat_violations=list(ev.anticheat_violations),
        stderr=ev.stderr,
        turns_used=turns_used,
        turn1_compile_passed=resolved_t1,
        repaired_compile_passed=repaired_compile,
        turn_diagnostics=list(turn_diagnostics),
        raw_completion=raw_completion,
    )


def _aggregate_task_reports(
    task_reports: Sequence[TaskEvalReport],
    k_values: Sequence[int],
) -> HoldoutEvalReport:
    def _summarize(subset: Sequence[TaskEvalReport]) -> tuple[float, float, float, dict[int, float]]:
        if not subset:
            return 0.0, 0.0, 0.0, {k: 0.0 for k in k_values}
        denom = len(subset)
        mean_c1 = sum(r.compile_at_1 for r in subset) / denom
        mean_sc1 = sum(r.strict_compile_at_1 for r in subset) / denom
        mean_p1 = sum(r.pass_at_1 for r in subset) / denom
        mean_pk = {
            k: sum(r.pass_at_k[k] for r in subset) / denom
            for k in k_values
        }
        return mean_c1, mean_sc1, mean_p1, mean_pk

    overall_c1, overall_sc1, overall_p1, overall_pk = _summarize(task_reports)
    by_bench: dict[str, BenchmarkEvalSummary] = {}
    for bname in sorted({r.benchmark for r in task_reports}):
        b_subset = [r for r in task_reports if r.benchmark == bname]
        bc1, bsc1, bp1, bpk = _summarize(b_subset)
        by_bench[bname] = BenchmarkEvalSummary(
            benchmark=bname,
            total_tasks=len(b_subset),
            compile_at_1=bc1,
            strict_compile_at_1=bsc1,
            pass_at_1=bp1,
            pass_at_k=bpk,
        )

    return HoldoutEvalReport(
        total_tasks=len(task_reports),
        compile_at_1=overall_c1,
        strict_compile_at_1=overall_sc1,
        pass_at_1=overall_p1,
        pass_at_k=overall_pk,
        by_benchmark=by_bench,
        task_reports=list(task_reports),
    )


def evaluate_model_with_repair(
    tasks: Sequence[HoldoutBenchmarkTask],
    client: EvalModelClient,
    pool: SnippetSandboxPool,
    *,
    max_turns: int = 1,
    max_new_tokens: int = 512,
    use_chat_template: bool = True,
    raw_prompt_style: RawPromptStyle = "completion",
    num_samples: int = 1,
    temperature: float = 0.0,
    ks: Sequence[int] = (1,),
    seed: int | None = None,
    concurrency: int = 1,
) -> HoldoutEvalReport:
    """Evaluate a live LLM client on MoonBit 1.0 holdouts with optional zero-leak multi-turn repair.

    Zero-leak guarantees during repair turns (`1 .. max_turns`):
    1. Promotes private benchmark entry `fn` via `_promote_entry_to_pub_for_strict_check` before
       calling `pool.check_impl_only(..., deny_warn=False)`.
    2. Never mounts `eval_wbtest.mbt` / `eval_test.mbt`, never runs `moon test`, and never feeds
       test/assertion output into repair turns.
    3. Triggers subsequent repair turns ONLY on `level == "error"` compiler diagnostics (or empty /
       unclosed `<think>` / non-JSON compiler failure), never on warnings.
    4. Always re-assembles against the original `task.raw_prompt` with top-level preamble
       deduplication (`_missing_preamble_lines`) so preambles like `mceval_hard/196`'s `let memo`
       are never duplicated across turns.
    5. Final scoring (`compile@1`, `strict_compile@1`, `pass@k`) always goes through
       `pool.verify_submission`.
    """
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    k_values = sorted({int(k) for k in ks})
    if not k_values or any(k < 1 for k in k_values):
        raise ValueError(f"ks must contain positive integers, got {ks!r}")
    if any(k > num_samples for k in k_values):
        raise ValueError(f"All k in ks={k_values} must be <= num_samples={num_samples}")

    def _run_single_task(task: HoldoutBenchmarkTask) -> TaskEvalReport:
        upgraded_prompt = _upgrade_legacy_generic_fn_headers(_normalize_lf(task.raw_prompt))
        target_fn, _ = _extract_prompt_target_fn_and_preamble(upgraded_prompt)

        sample_records: list[SampleEvalRecord] = []
        num_compiled = 0
        num_strict_compiled = 0
        num_passed = 0

        for s_idx in range(num_samples):
            sample_seed = (
                seed + s_idx
                if (seed is not None and num_samples > 1 and temperature > 0.0)
                else seed
            )
            messages: list[dict[str, str]] = []
            if use_chat_template:
                messages = build_holdout_turn1_messages(task)
                raw_comp = client.generate_chat(
                    messages,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=sample_seed,
                )
            else:
                raw_prompt = build_holdout_raw_prompt(task, raw_prompt_style=raw_prompt_style)
                raw_comp = client.generate_raw(
                    raw_prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=sample_seed,
                )

            assembled = assemble_prompt_and_completion(task.raw_prompt, raw_comp)
            turns_used = 1
            turn1_compile_ok: bool | None = None
            turn_diags: list[str] = []

            if max_turns > 1:
                for turn_idx in range(1, max_turns + 1):
                    if not assembled.strip():
                        needs_repair = True
                        diag_text = (
                            "ERROR impl.mbt:1:1: Empty output or unclosed <think> block; "
                            "no MoonBit 1.0 implementation produced."
                        )
                    else:
                        check_code = _promote_entry_to_pub_for_strict_check(assembled, target_fn)
                        chk = pool.check_impl_only(check_code, deny_warn=False)
                        error_diags = [d for d in chk.diagnostics if d.level.lower() == "error"]
                        needs_repair = bool(error_diags) or ((not chk.passed) and (not chk.diagnostics))
                        diag_text = (
                            _format_zero_leak_diagnostics(error_diags, chk) if needs_repair else ""
                        )

                    if turn_idx == 1:
                        turn1_compile_ok = not needs_repair

                    if not needs_repair or turn_idx >= max_turns:
                        if needs_repair and diag_text:
                            _assert_zero_leak_diagnostics(diag_text)
                            turn_diags.append(diag_text)
                        break

                    _assert_zero_leak_diagnostics(diag_text)
                    turn_diags.append(diag_text)

                    if use_chat_template:
                        assistant_turn = (
                            f"```moonbit\n{assembled.rstrip()}\n```"
                            if assembled.strip()
                            else raw_comp
                        )
                        messages.append({"role": "assistant", "content": assistant_turn})
                        messages.append({"role": "user", "content": build_repair_user_message(diag_text)})
                        raw_comp = client.generate_chat(
                            messages,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            seed=sample_seed,
                        )
                    else:
                        repair_prompt = build_raw_repair_prompt(
                            task.raw_prompt,
                            assembled,
                            diag_text,
                            raw_prompt_style=raw_prompt_style,
                        )
                        raw_comp = client.generate_raw(
                            repair_prompt,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            seed=sample_seed,
                        )

                    assembled = assemble_prompt_and_completion(task.raw_prompt, raw_comp)
                    turns_used = turn_idx + 1

            rec = _evaluate_assembled_sample_final(
                task,
                target_fn,
                assembled,
                pool,
                sample_index=s_idx,
                raw_completion=raw_comp,
                turns_used=turns_used,
                turn1_compile_passed=turn1_compile_ok,
                turn_diagnostics=turn_diags,
            )
            if rec.compile_passed:
                num_compiled += 1
            if rec.strict_compile_passed:
                num_strict_compiled += 1
            if rec.tests_passed:
                num_passed += 1
            sample_records.append(rec)

        n_samples = len(sample_records)
        c_at_1 = num_compiled / n_samples
        sc_at_1 = num_strict_compiled / n_samples
        p_at_k = {k: estimate_pass_at_k(n_samples, num_passed, k) for k in k_values}
        p_at_1 = p_at_k.get(1, estimate_pass_at_k(n_samples, num_passed, 1))
        return TaskEvalReport(
            benchmark=task.benchmark,
            task_id=task.task_id,
            original_id=task.original_id,
            num_samples=n_samples,
            num_compiled=num_compiled,
            num_strict_compiled=num_strict_compiled,
            num_passed=num_passed,
            compile_at_1=c_at_1,
            strict_compile_at_1=sc_at_1,
            pass_at_1=p_at_1,
            pass_at_k=p_at_k,
            samples=sample_records,
        )

    workers = max(1, int(concurrency))
    if workers > 1 and len(tasks) > 1:
        bridge_obj = getattr(pool, "bridge", None)
        if bridge_obj is not None and hasattr(bridge_obj, "ensure_built"):
            bridge_obj.ensure_built()
        with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as executor:
            task_reports = list(executor.map(_run_single_task, tasks))
    else:
        task_reports = [_run_single_task(task) for task in tasks]

    return _aggregate_task_reports(task_reports, k_values)


# ---------------------------------------------------------------------------
# Paired Exact McNemar Significance Test (scipy.stats.binomtest)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkMcNemarSummary:
    """Paired McNemar exact two-sided test metrics for a single benchmark or overall split."""

    label: str
    total_paired_tasks: int
    n11_both_pass: int
    n10_a_only: int
    n01_b_only: int
    n00_both_fail: int
    a_pass_count: int
    b_pass_count: int
    a_pass_rate: float
    b_pass_rate: float
    delta_pass_rate: float
    net_gain_tasks: int
    discordant_pairs: int
    exact_p_value: float
    significant_0_05: bool
    significant_0_01: bool
    a_mean_pass_at_1: float | None = None
    b_mean_pass_at_1: float | None = None
    delta_mean_pass_at_1: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "total_paired_tasks": self.total_paired_tasks,
            "n11_both_pass": self.n11_both_pass,
            "n10_a_only": self.n10_a_only,
            "n01_b_only": self.n01_b_only,
            "n00_both_fail": self.n00_both_fail,
            "a_pass_count": self.a_pass_count,
            "b_pass_count": self.b_pass_count,
            "a_pass_rate": self.a_pass_rate,
            "b_pass_rate": self.b_pass_rate,
            "delta_pass_rate": self.delta_pass_rate,
            "net_gain_tasks": self.net_gain_tasks,
            "discordant_pairs": self.discordant_pairs,
            "exact_p_value": self.exact_p_value,
            "significant_0_05": self.significant_0_05,
            "significant_0_01": self.significant_0_01,
        }
        if self.a_mean_pass_at_1 is not None and self.b_mean_pass_at_1 is not None:
            payload["a_mean_pass_at_1"] = self.a_mean_pass_at_1
            payload["b_mean_pass_at_1"] = self.b_mean_pass_at_1
            payload["delta_mean_pass_at_1"] = self.delta_mean_pass_at_1
        return payload


@dataclass(frozen=True)
class PairedMcNemarResult:
    """Complete paired McNemar exact test report comparing baseline A vs candidate B."""

    label_a: str
    label_b: str
    overall: BenchmarkMcNemarSummary
    by_benchmark: dict[str, BenchmarkMcNemarSummary] = field(default_factory=dict)
    missing_in_a: int = 0
    missing_in_b: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "label_a": self.label_a,
            "label_b": self.label_b,
            "missing_in_a": self.missing_in_a,
            "missing_in_b": self.missing_in_b,
            "overall": self.overall.to_dict(),
            "by_benchmark": {
                bname: summary.to_dict()
                for bname, summary in sorted(self.by_benchmark.items())
            },
        }


def _compute_mcnemar_summary(
    label: str,
    task_ids: Sequence[str],
    outcomes_a: Mapping[str, bool],
    outcomes_b: Mapping[str, bool],
    *,
    scores_a: Mapping[str, float] | None = None,
    scores_b: Mapping[str, float] | None = None,
) -> BenchmarkMcNemarSummary:
    n11 = 0
    n10 = 0
    n01 = 0
    n00 = 0
    for tid in task_ids:
        a_ok = bool(outcomes_a[tid])
        b_ok = bool(outcomes_b[tid])
        if a_ok and b_ok:
            n11 += 1
        elif a_ok and not b_ok:
            n10 += 1
        elif not a_ok and b_ok:
            n01 += 1
        else:
            n00 += 1

    total = len(task_ids)
    a_pass = n11 + n10
    b_pass = n11 + n01
    a_rate = (a_pass / total) if total else 0.0
    b_rate = (b_pass / total) if total else 0.0
    discordant = n01 + n10
    if discordant == 0:
        exact_p = 1.0
    else:
        exact_p = float(binomtest(min(n01, n10), discordant, p=0.5, alternative="two-sided").pvalue)

    a_mean_p1: float | None = None
    b_mean_p1: float | None = None
    delta_mean_p1: float | None = None
    if scores_a is not None and scores_b is not None and total > 0:
        if all(tid in scores_a and tid in scores_b for tid in task_ids):
            a_mean_p1 = sum(float(scores_a[tid]) for tid in task_ids) / total
            b_mean_p1 = sum(float(scores_b[tid]) for tid in task_ids) / total
            delta_mean_p1 = b_mean_p1 - a_mean_p1

    return BenchmarkMcNemarSummary(
        label=label,
        total_paired_tasks=total,
        n11_both_pass=n11,
        n10_a_only=n10,
        n01_b_only=n01,
        n00_both_fail=n00,
        a_pass_count=a_pass,
        b_pass_count=b_pass,
        a_pass_rate=a_rate,
        b_pass_rate=b_rate,
        delta_pass_rate=b_rate - a_rate,
        net_gain_tasks=n01 - n10,
        discordant_pairs=discordant,
        exact_p_value=exact_p,
        significant_0_05=exact_p < 0.05,
        significant_0_01=exact_p < 0.01,
        a_mean_pass_at_1=a_mean_p1,
        b_mean_pass_at_1=b_mean_p1,
        delta_mean_pass_at_1=delta_mean_p1,
    )


def _infer_benchmark_from_task_id(task_id: str) -> str | None:
    if "/" not in task_id:
        return None
    prefix = task_id.split("/", 1)[0].strip()
    try:
        return normalize_benchmark_name(prefix)
    except ValueError:
        return prefix or None


def paired_mcnemar_test(
    outcomes_a: Mapping[str, bool],
    outcomes_b: Mapping[str, bool],
    *,
    benchmark_by_task: Mapping[str, str] | None = None,
    scores_a: Mapping[str, float] | None = None,
    scores_b: Mapping[str, float] | None = None,
    label_a: str = "A",
    label_b: str = "B",
    strict_alignment: bool = False,
) -> PairedMcNemarResult:
    """Compute exact two-sided paired McNemar significance between binary per-task outcomes A & B."""
    keys_a = set(outcomes_a.keys())
    keys_b = set(outcomes_b.keys())
    common = sorted(keys_a & keys_b)
    missing_in_a = len(keys_b - keys_a)
    missing_in_b = len(keys_a - keys_b)

    if strict_alignment and (missing_in_a > 0 or missing_in_b > 0):
        raise ValueError(
            f"Task ID mismatch in strict paired McNemar: missing_in_a={missing_in_a}, missing_in_b={missing_in_b}"
        )
    if not common:
        raise ValueError("No overlapping task_ids found between outcome sets A and B.")

    overall = _compute_mcnemar_summary(
        "overall",
        common,
        outcomes_a,
        outcomes_b,
        scores_a=scores_a,
        scores_b=scores_b,
    )

    bench_groups: dict[str, list[str]] = {}
    for tid in common:
        bname = (benchmark_by_task or {}).get(tid) or _infer_benchmark_from_task_id(tid)
        if bname:
            bench_groups.setdefault(bname, []).append(tid)

    by_benchmark = {
        bname: _compute_mcnemar_summary(
            bname,
            tids,
            outcomes_a,
            outcomes_b,
            scores_a=scores_a,
            scores_b=scores_b,
        )
        for bname, tids in sorted(bench_groups.items())
    }

    return PairedMcNemarResult(
        label_a=label_a,
        label_b=label_b,
        overall=overall,
        by_benchmark=by_benchmark,
        missing_in_a=missing_in_a,
        missing_in_b=missing_in_b,
    )


def paired_mcnemar_from_reports(
    report_a: HoldoutEvalReport,
    report_b: HoldoutEvalReport,
    *,
    label_a: str = "A",
    label_b: str = "B",
    strict_alignment: bool = False,
) -> PairedMcNemarResult:
    """Run exact paired McNemar test directly on two `HoldoutEvalReport` objects."""
    outcomes_a = {r.task_id: bool(r.pass_at_1 >= 0.5) for r in report_a.task_reports}
    outcomes_b = {r.task_id: bool(r.pass_at_1 >= 0.5) for r in report_b.task_reports}
    scores_a = {r.task_id: float(r.pass_at_1) for r in report_a.task_reports}
    scores_b = {r.task_id: float(r.pass_at_1) for r in report_b.task_reports}
    bmap = {r.task_id: r.benchmark for r in report_a.task_reports}
    for r in report_b.task_reports:
        bmap.setdefault(r.task_id, r.benchmark)
    return paired_mcnemar_test(
        outcomes_a,
        outcomes_b,
        benchmark_by_task=bmap,
        scores_a=scores_a,
        scores_b=scores_b,
        label_a=label_a,
        label_b=label_b,
        strict_alignment=strict_alignment,
    )


def _extract_outcomes_from_jsonl_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, bool], dict[str, float], dict[str, str], bool]:
    outcomes: dict[str, bool] = {}
    scores: dict[str, float] = {}
    bmap: dict[str, str] = {}
    all_have_outcomes = bool(rows)

    for rec in rows:
        tid_val = rec.get("task_id") if "task_id" in rec else rec.get("original_id")
        if tid_val is None:
            raise ValueError(f"Prediction record missing 'task_id': {rec!r}")
        tid = str(tid_val).strip()
        b_val = rec.get("benchmark")
        if b_val and "/" not in tid:
            tid = f"{normalize_benchmark_name(str(b_val))}/{tid}"
        if b_val:
            try:
                bmap[tid] = normalize_benchmark_name(str(b_val))
            except ValueError:
                bmap[tid] = str(b_val).strip()
        else:
            inferred = _infer_benchmark_from_task_id(tid)
            if inferred:
                bmap[tid] = inferred

        if "passed" in rec and rec["passed"] is not None:
            passed_bool = bool(rec["passed"])
            p1 = float(rec["pass_at_1"]) if rec.get("pass_at_1") is not None else (1.0 if passed_bool else 0.0)
            outcomes[tid] = passed_bool
            scores[tid] = p1
        elif "tests_passed" in rec and rec["tests_passed"] is not None:
            passed_bool = bool(rec["tests_passed"])
            p1 = float(rec["pass_at_1"]) if rec.get("pass_at_1") is not None else (1.0 if passed_bool else 0.0)
            outcomes[tid] = passed_bool
            scores[tid] = p1
        elif "pass_at_1" in rec and rec["pass_at_1"] is not None:
            p1 = float(rec["pass_at_1"])
            outcomes[tid] = p1 >= 0.5
            scores[tid] = p1
        elif isinstance(rec.get("samples"), list) and rec["samples"] and isinstance(rec["samples"][0], Mapping) and "tests_passed" in rec["samples"][0]:
            s_list = rec["samples"]
            p1 = sum(1 for s in s_list if bool(s.get("tests_passed"))) / len(s_list)
            outcomes[tid] = p1 >= 0.5
            scores[tid] = p1
        else:
            all_have_outcomes = False

    return outcomes, scores, bmap, all_have_outcomes


def paired_mcnemar_from_jsonl(
    path_a: Path,
    path_b: Path,
    *,
    tasks: Sequence[HoldoutBenchmarkTask] | None = None,
    pool: SnippetSandboxPool | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    strict_alignment: bool = False,
) -> PairedMcNemarResult:
    """Compute exact paired McNemar significance from two per-task `predictions.jsonl` files.

    If either JSONL lacks precomputed `passed`/`tests_passed`/`pass_at_1` fields (for example raw
    `proxy_eval.py` stage prediction files), automatically evaluates it when `tasks` and `pool`
    are provided.
    """
    rows_a = load_predictions_jsonl(path_a)
    rows_b = load_predictions_jsonl(path_b)
    out_a, sc_a, bmap_a, ok_a = _extract_outcomes_from_jsonl_rows(rows_a)
    out_b, sc_b, bmap_b, ok_b = _extract_outcomes_from_jsonl_rows(rows_b)

    if not ok_a:
        if tasks is None or pool is None:
            raise ValueError(
                f"{path_a} lacks precomputed per-task pass/fail outcomes; "
                "provide holdout tasks and a SnippetSandboxPool to evaluate raw predictions."
            )
        rep_a = evaluate_predictions(tasks, rows_a, pool, ks=(1,))
        out_a = {r.task_id: bool(r.pass_at_1 >= 0.5) for r in rep_a.task_reports}
        sc_a = {r.task_id: float(r.pass_at_1) for r in rep_a.task_reports}
        bmap_a = {r.task_id: r.benchmark for r in rep_a.task_reports}

    if not ok_b:
        if tasks is None or pool is None:
            raise ValueError(
                f"{path_b} lacks precomputed per-task pass/fail outcomes; "
                "provide holdout tasks and a SnippetSandboxPool to evaluate raw predictions."
            )
        rep_b = evaluate_predictions(tasks, rows_b, pool, ks=(1,))
        out_b = {r.task_id: bool(r.pass_at_1 >= 0.5) for r in rep_b.task_reports}
        sc_b = {r.task_id: float(r.pass_at_1) for r in rep_b.task_reports}
        bmap_b = {r.task_id: r.benchmark for r in rep_b.task_reports}

    merged_bmap = dict(bmap_a)
    merged_bmap.update(bmap_b)
    return paired_mcnemar_test(
        out_a,
        out_b,
        benchmark_by_task=merged_bmap,
        scores_a=sc_a,
        scores_b=sc_b,
        label_a=label_a or path_a.name,
        label_b=label_b or path_b.name,
        strict_alignment=strict_alignment,
    )


def write_eval_predictions_jsonl(
    report: HoldoutEvalReport,
    output_path: Path,
) -> Path:
    """Write per-task multi-sample predictions & outcomes to UTF-8 LF JSONL."""
    rows: list[dict[str, Any]] = []
    for tr in report.task_reports:
        completions = [
            s.raw_completion if s.raw_completion else s.assembled_code
            for s in tr.samples
        ]
        row: dict[str, Any] = {
            "task_id": tr.task_id,
            "benchmark": tr.benchmark,
            "original_id": tr.original_id,
            "prediction": completions[0] if completions else "",
            "completions": completions,
            "num_samples": tr.num_samples,
            "num_compiled": tr.num_compiled,
            "num_strict_compiled": tr.num_strict_compiled,
            "num_passed": tr.num_passed,
            "compile_passed": bool(tr.compile_at_1 >= 0.5),
            "strict_compile_passed": bool(tr.strict_compile_at_1 >= 0.5),
            "passed": bool(tr.pass_at_1 >= 0.5),
            "any_passed": bool(tr.num_passed > 0),
            "pass_at_1": float(tr.pass_at_1),
            "turns_used": [s.turns_used for s in tr.samples],
            "samples": [
                {
                    "sample_index": s.sample_index,
                    "compile_passed": s.compile_passed,
                    "strict_compile_passed": s.strict_compile_passed,
                    "tests_passed": s.tests_passed,
                    "anticheat_passed": s.anticheat_passed,
                    "timed_out": s.timed_out,
                    "turns_used": s.turns_used,
                    "turn1_compile_passed": s.turn1_compile_passed,
                    "repaired_compile_passed": s.repaired_compile_passed,
                }
                for s in tr.samples
            ],
        }
        rows.append(row)
    write_jsonl(output_path, rows)
    return output_path


def render_mcnemar_markdown(result: PairedMcNemarResult) -> str:
    """Render a paired McNemar exact test summary as Markdown."""
    lines: list[str] = [
        f"## Paired Exact McNemar Test (`{result.label_a}` vs `{result.label_b}`)",
        "",
        "| Split | Paired N | A Pass | B Pass | Delta (B-A) | n11 | n10 (A only) | n01 (B only) | n00 | Exact p-value | Sig (p<0.05) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    rows = [result.overall] + [result.by_benchmark[k] for k in sorted(result.by_benchmark)]
    for item in rows:
        sig_str = "yes" if item.significant_0_05 else "no"
        lines.append(
            f"| `{item.label}` | {item.total_paired_tasks} | "
            f"{item.a_pass_rate * 100:.2f}% ({item.a_pass_count}) | "
            f"{item.b_pass_rate * 100:.2f}% ({item.b_pass_count}) | "
            f"{item.delta_pass_rate * 100:+.2f}pp ({item.net_gain_tasks:+d}) | "
            f"{item.n11_both_pass} | {item.n10_a_only} | {item.n01_b_only} | {item.n00_both_fail} | "
            f"{item.exact_p_value:.6g} | {sig_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_eval_bench_markdown(
    report: HoldoutEvalReport,
    protocol: EvalProtocolMetadata,
    *,
    mcnemar: PairedMcNemarResult | None = None,
) -> str:
    """Render full `mbcorpus eval-bench` Markdown report including mandatory protocol metadata."""
    k_sorted = sorted(report.pass_at_k.keys())
    extra_ks = [k for k in k_sorted if k != 1]
    extra_hdr = "".join(f" pass@{k} |" for k in extra_ks)
    extra_sep = "".join(" ---: |" for _ in extra_ks)

    lines: list[str] = [
        "# MoonBit 1.0 Holdout Benchmark Evaluation (`eval-bench`)",
        "",
        "## Evaluation Protocol",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| `model` | `{protocol.model}` |",
        f"| `max_new_tokens` | `{protocol.max_new_tokens}` |",
        f"| `max_turns` | `{protocol.max_turns}` |",
        f"| `num_samples` | `{protocol.num_samples}` |",
        f"| `temperature` | `{protocol.temperature}` |",
        f"| `chat_template` | `{protocol.chat_template}` (`mode={protocol.chat_template_mode}`) |",
        f"| `thinking_enabled` | `{protocol.thinking_enabled}` (`budget={protocol.reasoning_budget}`) |",
        f"| `provider` | `{protocol.provider}` |",
    ]
    if protocol.endpoint:
        lines.append(f"| `endpoint` | `{protocol.endpoint}` |")
    lines.extend(
        [
            "",
            "## Holdout Results",
            "",
            f"| Benchmark | Tasks | compile@1 | strict_compile@1 | pass@1 |{extra_hdr}",
            f"| :--- | ---: | ---: | ---: | ---: |{extra_sep}",
        ]
    )

    overall_extra = "".join(f" {report.pass_at_k[k] * 100:.2f}% |" for k in extra_ks)
    lines.append(
        f"| **overall** | **{report.total_tasks}** | "
        f"**{report.compile_at_1 * 100:.2f}%** | "
        f"**{report.strict_compile_at_1 * 100:.2f}%** | "
        f"**{report.pass_at_1 * 100:.2f}%** |{overall_extra}"
    )
    for bname in sorted(report.by_benchmark):
        s = report.by_benchmark[bname]
        b_extra = "".join(f" {s.pass_at_k[k] * 100:.2f}% |" for k in extra_ks)
        lines.append(
            f"| `{bname}` | {s.total_tasks} | "
            f"{s.compile_at_1 * 100:.2f}% | "
            f"{s.strict_compile_at_1 * 100:.2f}% | "
            f"{s.pass_at_1 * 100:.2f}% |{b_extra}"
        )

    if protocol.max_turns > 1:
        mt = report.multi_turn_summary()
        lines.extend(
            [
                "",
                "## Zero-Leak Multi-Turn Repair Summary",
                "",
                "| Metric | Value |",
                "| :--- | ---: |",
                f"| `turn1_compile_at_1` | {mt['turn1_compile_at_1'] * 100:.2f}% |",
                f"| `turn1_compile_failures` | {mt['turn1_compile_failures']} |",
                f"| `repaired_compile_count` | {mt['repaired_compile_count']} |",
                f"| `repair_compile_recovery_rate` | {mt['repair_compile_recovery_rate'] * 100:.2f}% |",
                f"| `repaired_pass_count` | {mt['repaired_pass_count']} |",
                f"| `repair_pass_recovery_rate` | {mt['repair_pass_recovery_rate'] * 100:.2f}% |",
                f"| `avg_turns_used` | {mt['avg_turns_used']:.2f} |",
            ]
        )

    if mcnemar is not None:
        lines.extend(["", render_mcnemar_markdown(mcnemar).rstrip()])

    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class EvalBenchRunResult:
    """Bundled output of `run_eval_bench` including protocol metadata, metrics, and artifact paths."""

    protocol: EvalProtocolMetadata
    report: HoldoutEvalReport
    mcnemar: PairedMcNemarResult | None = None
    json_report_path: Path | None = None
    markdown_report_path: Path | None = None
    predictions_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "protocol": self.protocol.to_dict(),
            "metrics": self.report.to_dict(),
        }
        if self.mcnemar is not None:
            payload["mcnemar"] = self.mcnemar.to_dict()
        if self.json_report_path is not None:
            payload["json_report"] = str(self.json_report_path)
        if self.markdown_report_path is not None:
            payload["markdown_report"] = str(self.markdown_report_path)
        if self.predictions_path is not None:
            payload["predictions_jsonl"] = str(self.predictions_path)
        return payload


def run_eval_bench(
    tasks: Sequence[HoldoutBenchmarkTask],
    pool: SnippetSandboxPool,
    *,
    provider: EvalProvider = "openai",
    model: str = "",
    base_url: str = "",
    api_key: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    predictions_jsonl: Path | None = None,
    max_turns: int = 1,
    max_new_tokens: int = 512,
    use_chat_template: ChatTemplateMode = "auto",
    raw_prompt_style: RawPromptStyle = "completion",
    reasoning_budget: str | int | None = None,
    num_samples: int = 1,
    temperature: float = 0.0,
    ks: Sequence[int] = (1,),
    seed: int | None = None,
    concurrency: int = 1,
    timeout_sec: float = 120.0,
    output_dir: Path | None = None,
    compare_baseline_jsonl: Path | None = None,
    client: EvalModelClient | None = None,
) -> EvalBenchRunResult:
    """Run unified MoonBit 1.0 holdout evaluation across OpenAI-compatible APIs, Ollama, or JSONL."""
    resolved_provider: EvalProvider = "jsonl" if predictions_jsonl is not None else provider
    chat_enabled = resolve_use_chat_template(use_chat_template, provider=resolved_provider)
    thinking_enabled, norm_budget = parse_reasoning_budget(reasoning_budget)

    if resolved_provider == "jsonl":
        if predictions_jsonl is None:
            raise ValueError("predictions_jsonl is required when provider='jsonl'.")
        if max_turns > 1:
            raise ValueError(
                "Cannot run --max-turns > 1 with static --predictions-jsonl; "
                "use provider 'openai' or 'ollama'."
            )
        raw_rows = load_predictions_jsonl(predictions_jsonl)
        pred_map = _normalize_predictions_map(tasks, raw_rows)
        observed_samples = max((len(v) for v in pred_map.values()), default=0)
        effective_num_samples = max(num_samples, observed_samples) if observed_samples > 0 else num_samples
        report = evaluate_predictions(tasks, raw_rows, pool, ks=ks)
        protocol = EvalProtocolMetadata(
            model=model.strip() or f"jsonl:{predictions_jsonl.name}",
            max_new_tokens=max_new_tokens,
            max_turns=1,
            num_samples=effective_num_samples,
            temperature=temperature,
            chat_template=chat_enabled,
            thinking_enabled=thinking_enabled,
            provider="jsonl",
            chat_template_mode=str(use_chat_template),
            reasoning_budget=norm_budget,
            endpoint=str(predictions_jsonl),
            raw_prompt_style=raw_prompt_style,
        )
    else:
        if not model.strip() and client is None:
            raise ValueError(f"--model is required when provider={resolved_provider!r}.")
        owns_client = client is None
        active_client: EvalModelClient
        if client is not None:
            active_client = client
        elif resolved_provider == "openai":
            active_client = OpenAICompatibleEvalClient(
                model=model.strip(),
                base_url=base_url or "https://api.openai.com/v1",
                api_key=api_key,
                api_key_env=api_key_env,
                reasoning_budget=reasoning_budget,
                timeout_sec=timeout_sec,
            )
        elif resolved_provider == "ollama":
            active_client = OllamaEvalClient(
                model=model.strip(),
                base_url=base_url or "http://127.0.0.1:11434",
                reasoning_budget=reasoning_budget,
                timeout_sec=timeout_sec,
            )
        else:
            raise ValueError(f"Unsupported provider: {resolved_provider!r}")

        try:
            endpoint_str = active_client.endpoint_url(use_chat_template=chat_enabled)
            report = evaluate_model_with_repair(
                tasks,
                active_client,
                pool,
                max_turns=max_turns,
                max_new_tokens=max_new_tokens,
                use_chat_template=chat_enabled,
                raw_prompt_style=raw_prompt_style,
                num_samples=num_samples,
                temperature=temperature,
                ks=ks,
                seed=seed,
                concurrency=concurrency,
            )
        finally:
            if owns_client:
                active_client.close()

        protocol = EvalProtocolMetadata(
            model=model.strip() or getattr(active_client, "model", "custom"),
            max_new_tokens=max_new_tokens,
            max_turns=max_turns,
            num_samples=num_samples,
            temperature=temperature,
            chat_template=chat_enabled,
            thinking_enabled=thinking_enabled,
            provider=resolved_provider,
            chat_template_mode=str(use_chat_template),
            reasoning_budget=norm_budget,
            endpoint=endpoint_str,
            raw_prompt_style=raw_prompt_style,
        )

    mcnemar_res: PairedMcNemarResult | None = None
    json_path: Path | None = None
    md_path: Path | None = None
    pred_path: Path | None = None

    if output_dir is not None:
        out_root = output_dir.resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        pred_path = write_eval_predictions_jsonl(report, out_root / "predictions.jsonl")

    if compare_baseline_jsonl is not None:
        if pred_path is not None:
            mcnemar_res = paired_mcnemar_from_jsonl(
                compare_baseline_jsonl,
                pred_path,
                tasks=tasks,
                pool=pool,
                label_a=compare_baseline_jsonl.name,
                label_b=protocol.model,
            )
        else:
            base_rows = load_predictions_jsonl(compare_baseline_jsonl)
            out_a, sc_a, bmap_a, ok_a = _extract_outcomes_from_jsonl_rows(base_rows)
            if not ok_a:
                rep_a = evaluate_predictions(tasks, base_rows, pool, ks=(1,))
                mcnemar_res = paired_mcnemar_from_reports(
                    rep_a,
                    report,
                    label_a=compare_baseline_jsonl.name,
                    label_b=protocol.model,
                )
            else:
                out_b = {r.task_id: bool(r.pass_at_1 >= 0.5) for r in report.task_reports}
                sc_b = {r.task_id: float(r.pass_at_1) for r in report.task_reports}
                bmap = dict(bmap_a)
                for r in report.task_reports:
                    bmap.setdefault(r.task_id, r.benchmark)
                mcnemar_res = paired_mcnemar_test(
                    out_a,
                    out_b,
                    benchmark_by_task=bmap,
                    scores_a=sc_a,
                    scores_b=sc_b,
                    label_a=compare_baseline_jsonl.name,
                    label_b=protocol.model,
                )

    result = EvalBenchRunResult(
        protocol=protocol,
        report=report,
        mcnemar=mcnemar_res,
        json_report_path=json_path,
        markdown_report_path=md_path,
        predictions_path=pred_path,
    )

    if output_dir is not None:
        out_root = output_dir.resolve()
        json_path = out_root / "eval_report.json"
        md_path = out_root / "eval_report.md"
        result = EvalBenchRunResult(
            protocol=protocol,
            report=report,
            mcnemar=mcnemar_res,
            json_report_path=json_path,
            markdown_report_path=md_path,
            predictions_path=pred_path,
        )
        write_text_lf_nobom(
            json_path,
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )
        write_text_lf_nobom(
            md_path,
            render_eval_bench_markdown(report, protocol, mcnemar=mcnemar_res),
        )

    return result
