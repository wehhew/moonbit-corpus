"""MoonBit 1.0 holdout benchmark adapter (`eval_harness`) and `SWE-AGI` source blocklist extractor."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from huggingface_hub import hf_hub_download
import polars as pl
import yaml

from mbcorpus.io_utils import iter_project_files, read_jsonl, read_text_bom_safe
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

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

_FENCED_BLOCK_LINE_RE = re.compile(
    r"^[ \t]*```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_FENCED_BLOCK_GLUED_CLOSE_RE = re.compile(
    r"^[ \t]*```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)^[ \t]*```[^\n]*$",
    re.MULTILINE | re.DOTALL,
)

_FENCED_WHOLE_RE = re.compile(
    r"^\s*```([A-Za-z0-9_+-]*)[ \t]*\n?(.*?)\n?```\s*$",
    re.DOTALL,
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

    def to_dict(self) -> dict[str, Any]:
        return {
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
    """Extract raw MoonBit source code if `completion` contains Markdown triple-backtick fences."""
    norm = _normalize_lf(completion)

    blocks = _FENCED_BLOCK_LINE_RE.findall(norm)
    if not blocks:
        glued = _FENCED_BLOCK_GLUED_CLOSE_RE.findall(norm)
        if glued:
            blocks = glued[:1]
    if blocks:
        mbt_blocks = [
            body for lang, body in blocks if lang.strip().lower() in ("", "moonbit", "mbt")
        ]
        candidates = mbt_blocks if mbt_blocks else [body for _, body in blocks]
        if target_fn_name and len(candidates) > 1:
            fn_pat = re.compile(
                rf"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:async[ \t]+)?fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+{re.escape(target_fn_name)}\b"
            )
            for cand in candidates:
                if fn_pat.search(cand):
                    return cand
        return candidates[0]

    m_whole = _FENCED_WHOLE_RE.match(norm)
    if m_whole:
        return m_whole.group(2)

    stripped_lead = norm.lstrip()
    if stripped_lead.startswith("```"):
        first_nl = stripped_lead.find("\n")
        if first_nl != -1:
            body = stripped_lead[first_nl + 1 :]
            if body.rstrip().endswith("```"):
                body = body.rstrip()[:-3]
            return body

    return norm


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


def assemble_prompt_and_completion(prompt: str, completion: str) -> str:
    """Assemble a benchmark `prompt` and model `completion` into a standalone MoonBit 1.0 source file.

    Handles:
    1. Markdown code fences (` ```moonbit ... ``` `, ` ```mbt ... ``` `, ` ``` ... ``` `) with optional prose.
    2. Legacy generic prompt headers (`fn f[T](...)` -> `fn[T] f(...)` on the benchmark prompt only).
    3. Full-function completions (model repeats `fn <target_name>... { ... }`) vs body-only completions
       (with or without the trailing `}` closing the prompt's function signature).
    """
    upgraded_prompt = _upgrade_legacy_generic_fn_headers(_normalize_lf(prompt)).rstrip()
    target_fn, preamble = _extract_prompt_target_fn_and_preamble(upgraded_prompt)
    clean_comp = _strip_markdown_code_fences(completion, target_fn_name=target_fn)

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
        if preamble and preamble.strip() not in body:
            return f"{preamble}{body}\n"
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
                strict_impl = _promote_entry_to_pub_for_strict_check(assembled, target_fn)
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
