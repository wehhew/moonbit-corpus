"""Stage 6 Five-Layer Quality Assurance auditor and deterministic spot-check sampler.

Implements the complete 5-layer quality verification pipeline defined in
`docs/QUALITY_ASSURANCE.md` §2 and `docs/TECHNICAL_DESIGN.md` §5 Stage 6:
  - Layer 1 (`layer1_toolchain_truth`): CPT `quality_tier` breakdown & zero legacy `f!(...)`
    bang calls in code packs and checked Markdown fences; SFT 100% `compile_verified` and
    100% test-bearing `test_verified`; RLVR task structural & test-count completeness.
  - Layer 2 (`layer2_heuristic_hygiene`): Upstream filter summary recording plus post-export
    CPT verification of `0` `deprecated.mbt` file headers, `0` unindented `#deprecated`
    blocks, `0` code lines `> 1000` chars (excluding Markdown prose), and `0` raw
    `inspect(..., content=...)` snapshot literals `> 1024` bytes.
  - Layer 3 (`layer3_distribution_and_isolation`): Exact `cpt_permissive` `repo_cluster_id`
    token-share anti-dominance cap (`<= 8%`), 19-feature MoonBit 1.0 core syntax coverage
    matrix across CPT + SFT + RLVR (including RC3/GA `extend_trait`, `defer_errdefer`,
    `declare_ffi`, and `proof_contract` monitoring), exact `sha256` deduplication assertions, global
    cross-stage `(CPT | SFT) & RL == 0` cluster disjointness, `rl_train` vs `rl_val` ID
    disjointness, and optional `HoldoutDecontamIndex` zero-leakage verification.
  - Layer 4 (`layer4_antipattern_and_spot_check`): SFT prompt & completion anti-pattern
    scanning (`double_option_antipattern`, `legacy_bang_or_try_call`,
    `erased_mbti_signature_in_prompt`, `internal_exposure`) and deterministic seeded
    stratified Markdown spot-check rendering (`spot_check_samples.md`).
  - Layer 5 (`layer5_proxy_validation`): Records `"pending_gpu_ablation"` when no GPU
    proxy ablation report is provided, or `"passed"` / `"failed"` based on `passed_all_gates`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from mbcorpus.builders.cpt_builder import (
    CptCorpusRecord,
    count_legacy_bang_calls,
)
from mbcorpus.mbt_bridge import detect_live_moonc_version
from mbcorpus.builders.rl_builder import (
    RLVR_BUGFIX_DATA_SOURCE,
    RLVR_DATA_SOURCE,
    VALID_RLVR_DATA_SOURCES,
    RlvrTaskRecord,
)
from mbcorpus.builders.sft_builder import (
    DEFAULT_MAX_SFT_TOKENS,
    SftRecord,
    TEST_VERIFIED_REQUIRED_SFT_TASK_TYPES,
    VALID_SFT_TASK_TYPES,
    _DEPRECATED_CONFIG_SYNTAX_RE,
    _assistant_mbt_preserves_param_names,
    _infer_config_migration_target_filename,
    _strip_comments_and_strings_keep_layout,
    _validate_moon_mod_import_entries,
    estimate_sft_messages_tokens,
    extract_mbti_code_blocks,
    extract_moonbit_code_blocks,
    has_cfg_attribute,
    has_double_option_antipattern,
    has_legacy_bang_call,
    is_mechanical_getter_sft_record,
    is_multiturn_compiler_repair,
    signature_preserves_parameter_names,
)
from mbcorpus.ingest.docs_builder import extract_moonbit_fences
from mbcorpus.io_utils import read_text_bom_safe, write_text_lf_nobom
from mbcorpus.quality.decontaminate import HoldoutDecontamIndex
from mbcorpus.quality.heuristics import (
    _extract_snapshot_literals_in_test_body,
    _read_multiline_pipe_literal,
    _skip_char_literal,
    _skip_string_literal,
    is_deprecated_mbt_filename,
)
from mbcorpus.rl_verifier.reward_server import _coerce_scaffold_files
from mbcorpus.toolchain.config_migrator import has_dangerous_config_hooks

CORE_SYNTAX_FEATURES: tuple[str, ...] = (
    "struct",
    "enum",
    "type_newtype",
    "trait_impl",
    "pub_using",
    "mbti_interface",
    "suberror_raise",
    "try_catch",
    "match_is_guard",
    "for_in_loop",
    "labeled_optional_params",
    "test_inspect_quickcheck",
    "async_fn",
    "view_types",
    "lexmatch",
    "extend_trait",
    "defer_errdefer",
    "declare_ffi",
    "proof_contract",
)

_FILE_SEGMENT_HEADER_RE = re.compile(
    r"^// === File: (?P<label>[^=\n]+?) ===\n",
    re.MULTILINE,
)
_BLOCK_RANGE_SUFFIX_RE = re.compile(r"\s+\[blocks\s+\d+-\d+\]$")
_UNINDENTED_DEPRECATED_RE = re.compile(
    r"^(?:#deprecated\b|@alert[ \t]+deprecated\b)"
)
_TOP_TEST_DECL_RE = re.compile(
    r'(?m)^[ \t]*(?:async[ \t]+)?test(?:[ \t]+"[^"\n]*")?(?:[ \t]*\([^)\n]*\))?[ \t]*\{'
)
_INTERNAL_EXPOSURE_RE = re.compile(
    r"(?:@(?:[A-Za-z0-9_-]+/)*internal(?:/[A-Za-z0-9_-]+)*\b|\binternal/[A-Za-z0-9_/-]+)"
)
_FENCED_BLOCK_ANY_RE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^\n]*)\n(?P<body>.*?)\n[ \t]*(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_TARGET_SIG_SECTION_RE = re.compile(
    r"### Target Signature\s*\n(?P<fence>`{3,}|~{3,})(?:moonbit|mbt)?[ \t]*\n(?P<body>.*?)\n(?P=fence)",
    re.DOTALL,
)
_CONTEXT_DECL_SECTION_RE = re.compile(
    r"### Context Declarations\s*\n(?P<fence>`{3,}|~{3,})(?:moonbit|mbt)?[ \t]*\n(?P<body>.*?)\n(?P=fence)",
    re.DOTALL,
)
_BROKEN_CODE_SECTION_RE = re.compile(
    r"### Broken Code\s*\n(?P<fence>`{3,}|~{3,})[^\n]*\n.*?\n(?P=fence)",
    re.DOTALL,
)
_BUGGY_CODE_SECTION_RE = re.compile(
    r"### Buggy Code\s*\n(?P<fence>`{3,}|~{3,})[^\n]*\n.*?\n(?P=fence)",
    re.DOTALL,
)
_MBTI_INTERFACE_HEADER_RE = re.compile(
    r"(?m)^(?:// Generated using `moon info`|package \"[^\n\"]+\"|// (?:Values|Errors|Types and methods|Type aliases|Traits)\s*$)"
)

# MoonBit 1.0 core syntax feature patterns (applied on comment-and-string-scrubbed code)
_SYNTAX_STRUCT_RE = re.compile(r"\bstruct\b")
_SYNTAX_ENUM_RE = re.compile(r"\benum\b")
_SYNTAX_NEWTYPE_RE = re.compile(
    r"(?m)^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:priv[ \t]+)?(?:extern[ \t]+)?type\b(?!alias)"
)
_SYNTAX_TRAIT_IMPL_RE = re.compile(r"\b(?:trait|impl)\b")
_SYNTAX_PUB_USING_RE = re.compile(
    r"(?:\bpub(?:\([^)\n]*\))?[ \t]+using\b|\busing[ \t]+@[A-Za-z0-9_/-]+)"
)
_SYNTAX_SUBERROR_RAISE_RE = re.compile(r"\b(?:suberror|raise|noraise)\b")
_SYNTAX_TRY_CATCH_RE = re.compile(r"(?:\btry[ \t]*\?|\btry\b|\bcatch\b)")
_SYNTAX_MATCH_IS_GUARD_RE = re.compile(r"\b(?:match|is|guard)\b")
_SYNTAX_FOR_IN_LOOP_RE = re.compile(r"(?:\bfor\b[^\n{;]*\bin\b|\bloop\b)")
_SYNTAX_LABELED_OPT_PARAMS_RE = re.compile(
    r"(?:\b(?!try\b)[a-z_][A-Za-z0-9_]*~|\b(?!try\b)[a-z_][A-Za-z0-9_]*\?[ \t]*:(?![ \t]*:))"
)
_SYNTAX_TEST_INSPECT_QC_SCUBBED_RE = re.compile(
    r'(?:\btest(?:[ \t]+"|[ \t]*\{)|\b(?:inspect|json_inspect|debug_inspect)[ \t]*\(|@[A-Za-z0-9_/-]*quickcheck\b|\bquickcheck\b)'
)
_SYNTAX_ASYNC_FN_RE = re.compile(
    r"(?:\basync[ \t]+(?:fn|test)\b|@[A-Za-z0-9_/-]*async\b)"
)
_SYNTAX_VIEW_TYPES_RE = re.compile(r"\b(?:StringView|BytesView|ArrayView|MutArrayView)\b")
_SYNTAX_LEXMATCH_RE = re.compile(r"\b(?:lexmatch|lexscan)\b")
_SYNTAX_EXTEND_TRAIT_RE = re.compile(
    r"\bextend\s+[A-Za-z_@][A-Za-z0-9_./@-]*\s+with\b"
)
_SYNTAX_DEFER_ERRDEFER_RE = re.compile(r"(?<!\.)\b(?:defer|errdefer)\b")
_SYNTAX_DECLARE_FFI_RE = re.compile(
    r"(?:\bdeclare\s+(?:pub(?:\([^)\n]*\))?\s+|priv\s+|async\s+)*(?:fn|let|const|type|struct|enum|suberror|enumview|extenum|trait|impl)\b"
    r"|\bextern\s+(?:\"[^\n\"]*\"\s+)?(?:pub(?:\([^)\n]*\))?\s+|priv\s+|async\s+)*(?:fn|type)\b"
    r"|^[ \t]*#external\b)",
    re.MULTILINE,
)
_SYNTAX_PROOF_CONTRACT_RE = re.compile(
    r"(?:\b(?:proof_assert|proof_let)\b"
    r"|\bwhere\s*\{(?:[^{}]|\{[^{}]*\})*\bproof_[a-z_]+\s*:"
    r"|^[ \t]*#proof_[a-z_]+\b"
    r"|[\u2200\u2203\u2192])",
    re.MULTILINE,
)


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _to_python_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes, bytearray, Mapping)):
        converted = val.tolist()
        if isinstance(converted, list):
            return converted
    if isinstance(val, Iterable) and not isinstance(val, (str, bytes, bytearray, Mapping)):
        return list(val)
    return []


@dataclass(frozen=True)
class QualityAuditConfig:
    """Configuration thresholds for the 5-layer quality assurance audit."""

    max_single_cluster_token_share: float = 0.08
    enforce_cap_on_small_sample: bool = True
    max_single_line_chars: int = 1000
    max_snapshot_literal_bytes: int = 1024
    spot_check_sample_per_group: int = 20
    spot_check_seed: int = 20261202

    def __post_init__(self) -> None:
        if not (0.0 < self.max_single_cluster_token_share <= 1.0):
            raise ValueError(
                f"max_single_cluster_token_share must be in (0, 1], got {self.max_single_cluster_token_share}"
            )
        if self.max_single_line_chars < 1:
            raise ValueError(
                f"max_single_line_chars must be >= 1, got {self.max_single_line_chars}"
            )
        if self.max_snapshot_literal_bytes < 1:
            raise ValueError(
                f"max_snapshot_literal_bytes must be >= 1, got {self.max_snapshot_literal_bytes}"
            )
        if self.spot_check_sample_per_group < 1:
            raise ValueError(
                f"spot_check_sample_per_group must be >= 1, got {self.spot_check_sample_per_group}"
            )


@dataclass(frozen=True)
class QualityAuditReport:
    """Structured 5-Layer Quality Assurance report persisted as `quality_report.json`."""

    passed_static_gates: bool
    violations: tuple[str, ...]
    moonc_version: str
    record_counts: dict[str, Any]
    layer1_toolchain_truth: dict[str, Any]
    layer2_heuristic_hygiene: dict[str, Any]
    layer3_distribution_and_isolation: dict[str, Any]
    layer4_antipattern_and_spot_check: dict[str, Any]
    layer5_proxy_validation: dict[str, Any]
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.passed_static_gates

    @property
    def ready_for_public_release(self) -> bool:
        return (
            self.passed_static_gates
            and self.layer5_proxy_validation.get("status") == "passed"
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "passed_static_gates": bool(self.passed_static_gates),
            "ready_for_public_release": bool(self.ready_for_public_release),
            "violation_count": len(self.violations),
            "violations": list(self.violations),
            "moonc_version": self.moonc_version,
            "record_counts": dict(self.record_counts),
            "layer1_toolchain_truth": dict(self.layer1_toolchain_truth),
            "layer2_heuristic_hygiene": dict(self.layer2_heuristic_hygiene),
            "layer3_distribution_and_isolation": dict(self.layer3_distribution_and_isolation),
            "layer4_antipattern_and_spot_check": dict(self.layer4_antipattern_and_spot_check),
            "layer5_proxy_validation": dict(self.layer5_proxy_validation),
        }
        if self.extra_metadata:
            payload["extra_metadata"] = dict(self.extra_metadata)
        return payload


def _coerce_records_to_dicts(
    raw_input: (
        Sequence[CptCorpusRecord | SftRecord | RlvrTaskRecord | Mapping[str, Any]]
        | pa.Table
        | pl.DataFrame
        | Path
        | None
    ),
) -> list[dict[str, Any]]:
    """Normalize dataclass records, dicts, PyArrow Tables, Polars DataFrames, or Parquet Paths."""
    if raw_input is None:
        return []
    if isinstance(raw_input, Path):
        resolved = raw_input.resolve()
        if resolved.is_file():
            return pq.read_table(resolved).to_pylist()
        if resolved.is_dir():
            shards = sorted(resolved.glob("*.parquet"))
            if not shards:
                raise FileNotFoundError(
                    f"No Parquet shards (*.parquet) found in directory: {resolved}"
                )
            rows: list[dict[str, Any]] = []
            for shard in shards:
                rows.extend(pq.read_table(shard).to_pylist())
            return rows
        raise FileNotFoundError(f"Audit input path does not exist: {resolved}")
    if isinstance(raw_input, pa.Table):
        return raw_input.to_pylist()
    if isinstance(raw_input, pl.DataFrame):
        return raw_input.to_dicts()
    if isinstance(raw_input, Sequence) and not isinstance(raw_input, (str, bytes, bytearray)):
        out: list[dict[str, Any]] = []
        for item in raw_input:
            if hasattr(item, "to_dict") and callable(item.to_dict):
                out.append(dict(item.to_dict()))
            elif isinstance(item, Mapping):
                out.append(dict(item))
            else:
                raise TypeError(f"Unsupported record item type: {type(item)!r}")
        return out
    raise TypeError(f"Unsupported corpus input container: {type(raw_input)!r}")


def _parse_cpt_module_pack_segments(text: str) -> list[tuple[str, str]]:
    """Split a CPT `module_pack` text into `(rel_path, segment_content)` pairs.

    If `text` has no `// === File: ... ===` markers, returns `[("pack.mbt", text)]`.
    """
    norm = _normalize_lf(text)
    matches = list(_FILE_SEGMENT_HEADER_RE.finditer(norm))
    if not matches:
        return [("pack.mbt", norm)]

    segments: list[tuple[str, str]] = []
    for idx, m in enumerate(matches):
        raw_label = m.group("label").strip()
        rel_path = _BLOCK_RANGE_SUFFIX_RE.sub("", raw_label).strip()
        seg_start = m.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(norm)
        seg_body = norm[seg_start:seg_end]
        if seg_body.endswith("\n\n") and idx + 1 < len(matches):
            seg_body = seg_body[:-1]
        segments.append((rel_path, seg_body))
    return segments


def _count_unindented_deprecated_attrs(code: str) -> int:
    """Count top-level unindented `#deprecated` / `@alert deprecated` attributes outside
    string literals, `#|`/`$|` multiline literals, char literals, and comments.
    """
    norm = _normalize_lf(code)
    n = len(norm)
    i = 0
    at_line_start = True
    count = 0

    while i < n:
        ch = norm[i]
        if ch == "\n":
            at_line_start = True
            i += 1
            continue

        if at_line_start:
            if _UNINDENTED_DEPRECATED_RE.match(norm, i):
                count += 1
                nl = norm.find("\n", i)
                if nl == -1:
                    break
                i = nl + 1
                at_line_start = True
                continue
            at_line_start = False

        if ch == "/" and i + 1 < n and norm[i + 1] == "/":
            nl = norm.find("\n", i + 2)
            if nl == -1:
                break
            i = nl + 1
            at_line_start = True
            continue
        if ch == "/" and i + 1 < n and norm[i + 1] == "*":
            end_c = norm.find("*/", i + 2)
            if end_c == -1:
                break
            i = end_c + 2
            continue
        if ch in ("#", "$") and i + 1 < n and norm[i + 1] == "|":
            _, i = _read_multiline_pipe_literal(norm, i)
            continue
        if ch == "b" and i + 1 < n and norm[i + 1] in ('"', "'"):
            i += 1
            ch = norm[i]
        if ch == '"':
            _, i = _skip_string_literal(norm, i)
            continue
        if ch == "'":
            end_c = _skip_char_literal(norm, i)
            i = end_c if end_c > i + 1 else i + 1
            continue

        i += 1

    return count


def _extract_checked_markdown_fences(markdown_text: str) -> list[str]:
    """Return all non-`nocheck` MoonBit code fence bodies in `markdown_text`."""
    checked: list[str] = []
    for _start_ln, info_str, code in extract_moonbit_fences(markdown_text):
        info_tokens = {tok.lower() for tok in info_str.split()[1:]}
        if "nocheck" in info_tokens or "no-check" in info_tokens:
            continue
        if code.strip():
            checked.append(code)
    return checked


def _extract_fenced_blocks_by_lang(
    markdown_text: str,
    allowed_langs: frozenset[str],
) -> list[str]:
    norm = _normalize_lf(markdown_text)
    blocks: list[str] = []
    for m in _FENCED_BLOCK_ANY_RE.finditer(norm):
        info = (m.group("info") or "").strip()
        lang = info.split()[0].lower() if info else ""
        if lang in allowed_langs:
            body = m.group("body").strip()
            if body:
                blocks.append(body + "\n")
    return blocks


def _count_syntax_features_in_code_views(
    mbt_views: Sequence[str],
    mbti_views: Sequence[str],
) -> dict[str, int]:
    """Count occurrences of all 19 MoonBit 1.0 core syntax features across a document's code views."""
    counts: dict[str, int] = {feat: 0 for feat in CORE_SYNTAX_FEATURES}
    if mbti_views:
        counts["mbti_interface"] += len(mbti_views)

    for raw_code in (*mbt_views, *mbti_views):
        if not raw_code.strip():
            continue
        norm = _normalize_lf(raw_code)
        scrubbed = _strip_comments_and_strings_keep_layout(norm)

        counts["struct"] += len(_SYNTAX_STRUCT_RE.findall(scrubbed))
        counts["enum"] += len(_SYNTAX_ENUM_RE.findall(scrubbed))
        counts["type_newtype"] += len(_SYNTAX_NEWTYPE_RE.findall(scrubbed))
        counts["trait_impl"] += len(_SYNTAX_TRAIT_IMPL_RE.findall(scrubbed))
        counts["pub_using"] += len(_SYNTAX_PUB_USING_RE.findall(scrubbed))
        counts["suberror_raise"] += len(_SYNTAX_SUBERROR_RAISE_RE.findall(scrubbed))
        counts["try_catch"] += len(_SYNTAX_TRY_CATCH_RE.findall(scrubbed))
        counts["match_is_guard"] += len(_SYNTAX_MATCH_IS_GUARD_RE.findall(scrubbed))
        counts["for_in_loop"] += len(_SYNTAX_FOR_IN_LOOP_RE.findall(scrubbed))
        counts["labeled_optional_params"] += len(_SYNTAX_LABELED_OPT_PARAMS_RE.findall(scrubbed))
        counts["test_inspect_quickcheck"] += len(
            _SYNTAX_TEST_INSPECT_QC_SCUBBED_RE.findall(scrubbed)
        )
        counts["async_fn"] += len(_SYNTAX_ASYNC_FN_RE.findall(scrubbed))
        counts["view_types"] += len(_SYNTAX_VIEW_TYPES_RE.findall(scrubbed))
        counts["lexmatch"] += len(_SYNTAX_LEXMATCH_RE.findall(scrubbed))
        counts["extend_trait"] += len(_SYNTAX_EXTEND_TRAIT_RE.findall(scrubbed))
        counts["defer_errdefer"] += len(_SYNTAX_DEFER_ERRDEFER_RE.findall(scrubbed))
        counts["declare_ffi"] += len(_SYNTAX_DECLARE_FFI_RE.findall(scrubbed))
        counts["proof_contract"] += len(_SYNTAX_PROOF_CONTRACT_RE.findall(scrubbed))

    for raw_code in mbt_views:
        if _MBTI_INTERFACE_HEADER_RE.search(raw_code):
            counts["mbti_interface"] += 1

    return counts


def _collect_doc_code_views_cpt(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    doc_type = str(row.get("doc_type") or "module_pack")
    text = _normalize_lf(str(row.get("text") or ""))
    if doc_type == "module_pack":
        mbt_views: list[str] = []
        mbti_views: list[str] = []
        for rel_path, seg_body in _parse_cpt_module_pack_segments(text):
            low = rel_path.lower()
            if low.endswith(".mbti"):
                mbti_views.append(seg_body)
            elif low.endswith(".mbt"):
                mbt_views.append(seg_body)
        return mbt_views, mbti_views

    mbt_fences = [code for _, _, code in extract_moonbit_fences(text) if code.strip()]
    mbti_fences = _extract_fenced_blocks_by_lang(text, frozenset({"mbti"}))
    return mbt_fences, mbti_fences


def _collect_syntax_views_sft(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Collect SFT code views for the Layer 3 syntax coverage matrix.

    For multi-turn `compiler_repair` (`len(messages) >= 5`), counts ONLY the final
    repaired `assistant` turn (`messages[-1]`) so intermediate broken turns and
    compiler diagnostic echoes do not skew syntax coverage metrics.
    """
    msgs = [m for m in _to_python_list(row.get("messages")) if isinstance(m, Mapping)]
    task_type = str(row.get("task_type") or "")
    mbt_views: list[str] = []
    mbti_views: list[str] = []

    if task_type == "config_migration":
        # `moon.mod` / `moon.pkg` DSL files are audited for security & holdout decontam
        # without distorting `.mbt` source syntax feature coverage counts.
        return [], []

    if is_multiturn_compiler_repair(task_type, msgs):
        final_msg = msgs[-1]
        if str(final_msg.get("role") or "") == "assistant":
            content = _normalize_lf(str(final_msg.get("content") or ""))
            blocks = extract_moonbit_code_blocks(content)
            if blocks:
                mbt_views.extend(blocks)
            elif content.strip():
                mbt_views.append(content)
        return mbt_views, mbti_views

    for msg in msgs:
        role = str(msg.get("role") or "")
        content = _normalize_lf(str(msg.get("content") or ""))
        if role == "assistant":
            blocks = extract_moonbit_code_blocks(content)
            if blocks:
                mbt_views.extend(blocks)
            elif content.strip():
                mbt_views.append(content)
        elif role == "user":
            mbti_views.extend(_extract_fenced_blocks_by_lang(content, frozenset({"mbti"})))
            if task_type == "compiler_repair":
                without_broken = _BROKEN_CODE_SECTION_RE.sub("", content)
                mbt_views.extend(
                    _extract_fenced_blocks_by_lang(without_broken, frozenset({"moonbit", "mbt"}))
                )
            elif task_type == "semantic_bugfix":
                without_buggy = _BUGGY_CODE_SECTION_RE.sub("", content)
                mbt_views.extend(
                    _extract_fenced_blocks_by_lang(without_buggy, frozenset({"moonbit", "mbt"}))
                )
            else:
                mbt_views.extend(
                    _extract_fenced_blocks_by_lang(content, frozenset({"moonbit", "mbt"}))
                )

    return mbt_views, mbti_views


def _collect_decontam_views_sft(row: Mapping[str, Any]) -> list[str]:
    """Collect ALL SFT text and code views across EVERY `user` and `assistant` turn
    for Layer 3 HoldoutDecontamIndex screening (NEVER stripping `### Broken Code`).
    """
    msgs = [m for m in _to_python_list(row.get("messages")) if isinstance(m, Mapping)]
    views: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        cleaned = _normalize_lf(text).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            views.append(cleaned + "\n")

    for msg in msgs:
        role = str(msg.get("role") or "")
        if role not in ("user", "assistant"):
            continue
        content = _normalize_lf(str(msg.get("content") or ""))
        if not content.strip():
            continue
        for blk in extract_moonbit_code_blocks(content):
            _add(blk)
        for m in _FENCED_BLOCK_ANY_RE.finditer(content):
            _add(m.group("body"))
        _add(content)

    return views


_collect_doc_code_views_sft = _collect_syntax_views_sft


def _collect_doc_code_views_rl(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    mbt_views: list[str] = []
    mbti_views: list[str] = []
    for key in ("reference_solution", "public_tests", "hidden_tests"):
        val = _normalize_lf(str(row.get(key) or ""))
        if val.strip():
            mbt_views.append(val)

    try:
        scaffolds = _coerce_scaffold_files(row.get("scaffold_files"))
    except ValueError:
        scaffolds = {}
    for rel_p, body in sorted(scaffolds.items()):
        low = rel_p.lower()
        if low.endswith(".mbti"):
            mbti_views.append(_normalize_lf(body))
        elif low.endswith(".mbt"):
            mbt_views.append(_normalize_lf(body))

    return mbt_views, mbti_views


def _collect_decontam_views_rl(row: Mapping[str, Any]) -> list[str]:
    """Collect ALL decontam views from an RL row (`rl_train` or `rl_val`):
    `prompt` (all turns + fenced blocks), `public_tests`, `hidden_tests`,
    `reference_solution`, `scaffold_files`, and `reward_model.ground_truth`.
    """
    views: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        norm = _normalize_lf(val)
        if norm.strip() and norm not in seen:
            seen.add(norm)
            views.append(norm)

    raw_prompt = row.get("prompt")
    if isinstance(raw_prompt, str):
        for blk in extract_moonbit_code_blocks(raw_prompt):
            _add(blk)
        for m in _FENCED_BLOCK_ANY_RE.finditer(raw_prompt):
            _add(m.group("body"))
        _add(raw_prompt)
    else:
        for msg in _to_python_list(raw_prompt):
            if not isinstance(msg, Mapping):
                continue
            content = str(msg.get("content") or "")
            if not content.strip():
                continue
            for blk in extract_moonbit_code_blocks(content):
                _add(blk)
            for m in _FENCED_BLOCK_ANY_RE.finditer(content):
                _add(m.group("body"))
            _add(content)

    for key in ("reference_solution", "public_tests", "hidden_tests"):
        val = str(row.get(key) or "")
        if val.strip():
            _add(val)

    rm = row.get("reward_model")
    if isinstance(rm, Mapping):
        gt = rm.get("ground_truth")
        if isinstance(gt, Mapping):
            for key in ("public_tests", "hidden_tests"):
                val = str(gt.get(key) or "")
                if val.strip():
                    _add(val)
            try:
                gt_scaffolds = _coerce_scaffold_files(gt.get("scaffold_files"))
            except ValueError:
                gt_scaffolds = {}
            for rel_p, body in sorted(gt_scaffolds.items()):
                if rel_p.lower().endswith((".mbt", ".mbti")):
                    _add(body)

    try:
        scaffolds = _coerce_scaffold_files(row.get("scaffold_files"))
    except ValueError:
        scaffolds = {}
    for rel_p, body in sorted(scaffolds.items()):
        if rel_p.lower().endswith((".mbt", ".mbti")):
            _add(body)

    return views


def _audit_sft_record_layer4(row: Mapping[str, Any]) -> dict[str, list[str]]:
    """Inspect a single SFT record's prompt and assistant code blocks for Gate 4 antipatterns."""
    rec_id = str(row.get("id") or "<unknown>")
    task_type = str(row.get("task_type") or "")
    msgs = [m for m in _to_python_list(row.get("messages")) if isinstance(m, Mapping)]

    issues: dict[str, list[str]] = {
        "double_option_antipattern": [],
        "legacy_bang_or_try_call": [],
        "erased_mbti_signature_in_prompt": [],
        "internal_exposure": [],
        "forbidden_cfg_attribute": [],
        "invalid_config_migration": [],
    }

    user_texts = [
        _normalize_lf(str(m.get("content") or ""))
        for m in msgs
        if str(m.get("role") or "") == "user"
    ]
    assistant_texts = [
        _normalize_lf(str(m.get("content") or ""))
        for m in msgs
        if str(m.get("role") or "") == "assistant"
    ]

    multiturn_repair = is_multiturn_compiler_repair(task_type, msgs)
    combined_user = "\n\n".join(user_texts)
    # For multi-turn `compiler_repair` (`len(messages) >= 5`), exempt diagnostic echo turns
    # (`user[1:]`) from `double_option` / `internal_exposure` false positives while still
    # strictly auditing the initial task specification (`user[0]`).
    user_for_antipattern = user_texts[0] if (multiturn_repair and user_texts) else combined_user

    # 1. Inspect SFT user prompt (excluding `compiler_repair` Broken Code, `semantic_bugfix` Buggy Code, and `.mbti` interface fences)
    if combined_user.strip():
        if task_type == "compiler_repair":
            prompt_to_scan = _BROKEN_CODE_SECTION_RE.sub("", user_for_antipattern)
        elif task_type == "semantic_bugfix":
            prompt_to_scan = _BUGGY_CODE_SECTION_RE.sub("", user_for_antipattern)
        else:
            prompt_to_scan = user_for_antipattern
        sig_match = _TARGET_SIG_SECTION_RE.search(prompt_to_scan)
        ctx_match = _CONTEXT_DECL_SECTION_RE.search(prompt_to_scan)
        mbt_prompt_blocks = _extract_fenced_blocks_by_lang(
            prompt_to_scan, frozenset({"moonbit", "mbt"})
        )

        # If prompt has no MoonBit fences (e.g. raw inline signature in `docstring_to_code`),
        # strip foreign-language code fences (`rust`/`python`/etc.) before scanning inline text.
        snippets_for_antipattern: list[str] = list(mbt_prompt_blocks)
        if sig_match:
            snippets_for_antipattern.append(sig_match.group("body"))
        if ctx_match:
            snippets_for_antipattern.append(ctx_match.group("body"))
        mbti_prompt_blocks = (
            extract_mbti_code_blocks(user_for_antipattern)
            if task_type == "mbti_to_impl"
            else []
        )
        if mbti_prompt_blocks:
            snippets_for_antipattern.extend(mbti_prompt_blocks)
        if not snippets_for_antipattern and task_type not in (
            "compiler_repair",
            "verified_translation",
            "code_to_test",
            "semantic_bugfix",
            "mbti_to_impl",
            "config_migration",
        ):
            unfenced_prompt = _FENCED_BLOCK_ANY_RE.sub("", prompt_to_scan)
            if unfenced_prompt.strip():
                snippets_for_antipattern.append(unfenced_prompt)

        for snip in snippets_for_antipattern:
            if has_double_option_antipattern(snip):
                if rec_id not in issues["double_option_antipattern"]:
                    issues["double_option_antipattern"].append(rec_id)
            if task_type != "compiler_repair" and has_legacy_bang_call(snip):
                if rec_id not in issues["legacy_bang_or_try_call"]:
                    issues["legacy_bang_or_try_call"].append(rec_id)
            scrubbed_snip = _strip_comments_and_strings_keep_layout(snip)
            if _INTERNAL_EXPOSURE_RE.search(scrubbed_snip):
                if rec_id not in issues["internal_exposure"]:
                    issues["internal_exposure"].append(rec_id)

        # Hard-ban `#cfg(...)` across ALL SFT prompt MoonBit / `.mbti` sections (including Context Declarations,
        # Target Signature, and `compiler_repair` Broken Code) without touching CPT records.
        cfg_prompt_snips: list[str] = list(
            _extract_fenced_blocks_by_lang(combined_user, frozenset({"moonbit", "mbt", "mbti"}))
        )
        full_sig_match = _TARGET_SIG_SECTION_RE.search(combined_user)
        full_ctx_match = _CONTEXT_DECL_SECTION_RE.search(combined_user)
        if full_sig_match:
            cfg_prompt_snips.append(full_sig_match.group("body"))
        if full_ctx_match:
            cfg_prompt_snips.append(full_ctx_match.group("body"))
        if not cfg_prompt_snips and task_type not in ("verified_translation", "config_migration"):
            unfenced_all = _FENCED_BLOCK_ANY_RE.sub("", combined_user)
            if unfenced_all.strip():
                cfg_prompt_snips.append(unfenced_all)
        if any(has_cfg_attribute(snip) for snip in cfg_prompt_snips):
            if rec_id not in issues["forbidden_cfg_attribute"]:
                issues["forbidden_cfg_attribute"].append(rec_id)

        if task_type == "docstring_to_code":
            target_sig_candidates: list[str] = []
            if sig_match:
                target_sig_candidates.append(sig_match.group("body"))
            else:
                ctx_text = ctx_match.group("body").strip() if ctx_match else ""
                for blk in mbt_prompt_blocks:
                    if ctx_text and blk.strip() == ctx_text:
                        continue
                    if "fn" in _strip_comments_and_strings_keep_layout(blk):
                        target_sig_candidates.append(blk)
                if not target_sig_candidates and "fn " in prompt_to_scan:
                    target_sig_candidates.append(prompt_to_scan)

            if not target_sig_candidates or any(
                not signature_preserves_parameter_names(sig_cand)
                for sig_cand in target_sig_candidates
            ):
                issues["erased_mbti_signature_in_prompt"].append(rec_id)
        elif task_type == "mbti_to_impl":
            # Contract boundary: canonical parameter-erased signatures inside ```mbti fences
            # are expected for `mbti_to_impl`, while the ```mbti fence MUST be present and any
            # explicit ```moonbit Target Signature section must still preserve parameter names.
            if not mbti_prompt_blocks or (
                sig_match is not None
                and not signature_preserves_parameter_names(sig_match.group("body"))
            ):
                issues["erased_mbti_signature_in_prompt"].append(rec_id)

    # 2. Inspect SFT assistant code blocks.
    # For multi-turn `compiler_repair` (`len(messages) >= 5`), intermediate assistant turns
    # intentionally carry real compiler failures; Gate 4 antipatterns apply ONLY to `messages[-1]`
    # (while `#cfg(...)` remains banned across all assistant turns).
    if multiturn_repair:
        final_asst_text = (
            _normalize_lf(str(msgs[-1].get("content") or ""))
            if str(msgs[-1].get("role") or "") == "assistant"
            else (assistant_texts[-1] if assistant_texts else "")
        )
        checked_assistant_texts = [final_asst_text] if final_asst_text.strip() else []
        for prev_atxt in assistant_texts[:-1]:
            prev_blocks = extract_moonbit_code_blocks(prev_atxt) or (
                [prev_atxt] if prev_atxt.strip() else []
            )
            if any(has_cfg_attribute(blk) for blk in prev_blocks):
                if rec_id not in issues["forbidden_cfg_attribute"]:
                    issues["forbidden_cfg_attribute"].append(rec_id)
    else:
        checked_assistant_texts = assistant_texts

    assistant_blocks: list[str] = []
    fenced_assistant_blocks: list[str] = []
    for atxt in checked_assistant_texts:
        extracted = extract_moonbit_code_blocks(atxt)
        if extracted:
            fenced_assistant_blocks.extend(extracted)
            assistant_blocks.extend(extracted)
        elif atxt.strip():
            assistant_blocks.append(atxt)

    if task_type == "mbti_to_impl" and not fenced_assistant_blocks:
        if rec_id not in issues["erased_mbti_signature_in_prompt"]:
            issues["erased_mbti_signature_in_prompt"].append(rec_id)
    elif task_type == "config_migration":
        joined_asst = "\n".join(checked_assistant_texts)
        has_json_asst_fence = bool(
            _extract_fenced_blocks_by_lang(joined_asst, frozenset({"json", "jsonc"}))
        )
        if not fenced_assistant_blocks or has_json_asst_fence:
            if rec_id not in issues["invalid_config_migration"]:
                issues["invalid_config_migration"].append(rec_id)

    for code_blk in assistant_blocks:
        if has_double_option_antipattern(code_blk):
            if rec_id not in issues["double_option_antipattern"]:
                issues["double_option_antipattern"].append(rec_id)
        if has_legacy_bang_call(code_blk):
            if rec_id not in issues["legacy_bang_or_try_call"]:
                issues["legacy_bang_or_try_call"].append(rec_id)
        scrubbed_blk = _strip_comments_and_strings_keep_layout(code_blk)
        if _INTERNAL_EXPOSURE_RE.search(scrubbed_blk):
            if rec_id not in issues["internal_exposure"]:
                issues["internal_exposure"].append(rec_id)
        if has_cfg_attribute(code_blk):
            if rec_id not in issues["forbidden_cfg_attribute"]:
                issues["forbidden_cfg_attribute"].append(rec_id)
        if task_type == "mbti_to_impl":
            if not _assistant_mbt_preserves_param_names(code_blk, bridge=None):
                if rec_id not in issues["erased_mbti_signature_in_prompt"]:
                    issues["erased_mbti_signature_in_prompt"].append(rec_id)
        elif task_type == "config_migration":
            target_cfg = _infer_config_migration_target_filename(
                combined_user, "\n".join(checked_assistant_texts)
            )
            norm_cfg = _normalize_lf(code_blk).strip()
            mod_imports_ok = (
                _validate_moon_mod_import_entries(norm_cfg)[0]
                if target_cfg == "moon.mod"
                else True
            )
            if (
                target_cfg not in ("moon.mod", "moon.pkg")
                or not norm_cfg
                or norm_cfg.startswith("{")
                or _DEPRECATED_CONFIG_SYNTAX_RE.search(norm_cfg)
                or has_dangerous_config_hooks(target_cfg, norm_cfg)
                or not mod_imports_ok
            ):
                if rec_id not in issues["invalid_config_migration"]:
                    issues["invalid_config_migration"].append(rec_id)

    return issues


def _audit_rl_record_layer4(row: Mapping[str, Any]) -> dict[str, list[str]]:
    """Inspect a single RLVR record (`reference_solution`, tests, scaffolds, and user prompt) for `#cfg(...)`."""
    rec_id = str(row.get("id") or "<unknown>")
    issues: dict[str, list[str]] = {"forbidden_cfg_attribute": []}

    code_surfaces: list[str] = []
    for key in ("reference_solution", "public_tests", "hidden_tests"):
        val = _normalize_lf(str(row.get(key) or ""))
        if val.strip():
            code_surfaces.append(val)

    try:
        scaffolds = _coerce_scaffold_files(row.get("scaffold_files"))
    except ValueError:
        scaffolds = {}
    for rel_p, body in sorted(scaffolds.items()):
        if rel_p.lower().endswith(".mbt"):
            code_surfaces.append(_normalize_lf(body))

    for msg in _to_python_list(row.get("prompt")):
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "")
        if role != "user":
            continue
        content = _normalize_lf(str(msg.get("content") or ""))
        fenced = _extract_fenced_blocks_by_lang(content, frozenset({"moonbit", "mbt"}))
        if fenced:
            code_surfaces.extend(fenced)
        else:
            unfenced = _FENCED_BLOCK_ANY_RE.sub("", content)
            if unfenced.strip():
                code_surfaces.append(unfenced)

    if any(has_cfg_attribute(surface) for surface in code_surfaces):
        issues["forbidden_cfg_attribute"].append(rec_id)

    return issues


def build_quality_report(
    *,
    cpt_permissive: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    cpt_docs_cc_by_sa: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    sft_permissive: (
        Sequence[SftRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    rl_verifiable: (
        Sequence[RlvrTaskRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    config: QualityAuditConfig | None = None,
    upstream_filter_summary: Mapping[str, Any] | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    proxy_report: Mapping[str, Any] | None = None,
    moonc_version: str | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> QualityAuditReport:
    """Execute the full 5-Layer Quality Assurance audit across all 4 corpus configurations."""
    cfg = config or QualityAuditConfig()
    cpt_perm_rows = _coerce_records_to_dicts(cpt_permissive)
    cpt_docs_rows = _coerce_records_to_dicts(cpt_docs_cc_by_sa)
    sft_rows = _coerce_records_to_dicts(sft_permissive)
    rl_rows = _coerce_records_to_dicts(rl_verifiable)

    resolved_moonc = moonc_version or ""
    if not resolved_moonc:
        for group in (cpt_perm_rows, sft_rows, rl_rows, cpt_docs_rows):
            for r in group:
                mv = str(r.get("moonc_version") or "").strip()
                if mv:
                    resolved_moonc = mv
                    break
            if resolved_moonc:
                break
    if not resolved_moonc:
        resolved_moonc = detect_live_moonc_version()

    violations: list[str] = []

    # =========================================================================
    # Layer 1: Toolchain Truth (`layer1_toolchain_truth`)
    # =========================================================================
    l1_violations: list[str] = []

    def _summarize_cpt_partition(
        rows: Sequence[Mapping[str, Any]],
        partition_label: str,
    ) -> tuple[dict[str, Any], int]:
        tier_counts: Counter[str] = Counter()
        doc_type_counts: Counter[str] = Counter()
        bang_violations = 0
        total_tok = 0

        for idx, r in enumerate(rows):
            rec_id = str(r.get("id") or f"{partition_label}[{idx}]")
            stage = str(r.get("assigned_stage") or "")
            if stage != "cpt":
                l1_violations.append(
                    f"layer1:{partition_label}:invalid_assigned_stage:{rec_id}:{stage!r}"
                )
            tier = str(r.get("quality_tier") or "")
            tier_counts[tier] += 1
            if tier not in ("tier1_verified", "tier2_migrated"):
                l1_violations.append(
                    f"layer1:{partition_label}:invalid_quality_tier:{rec_id}:{tier!r}"
                )
            dtype = str(r.get("doc_type") or "")
            doc_type_counts[dtype] += 1
            if dtype not in ("module_pack", "literate_mbt_md", "doc_markdown"):
                l1_violations.append(
                    f"layer1:{partition_label}:invalid_doc_type:{rec_id}:{dtype!r}"
                )
            total_tok += int(r.get("token_count") or 0)

            text = _normalize_lf(str(r.get("text") or ""))
            if dtype == "module_pack":
                for rel_p, seg_body in _parse_cpt_module_pack_segments(text):
                    if rel_p.lower().endswith(".mbt"):
                        cnt = count_legacy_bang_calls(seg_body)
                        if cnt > 0:
                            bang_violations += cnt
                            l1_violations.append(
                                f"layer1:{partition_label}:legacy_bang_in_pack:{rec_id}:{rel_p}:{cnt}"
                            )
            else:
                for f_idx, fence_code in enumerate(_extract_checked_markdown_fences(text)):
                    cnt = count_legacy_bang_calls(fence_code)
                    if cnt > 0:
                        bang_violations += cnt
                        l1_violations.append(
                            f"layer1:{partition_label}:legacy_bang_in_fence:{rec_id}:fence_{f_idx}:{cnt}"
                        )

        summary = {
            "record_count": len(rows),
            "total_tokens": total_tok,
            "quality_tier_counts": {
                "tier1_verified": int(tier_counts.get("tier1_verified", 0)),
                "tier2_migrated": int(tier_counts.get("tier2_migrated", 0)),
                **{
                    k: int(v)
                    for k, v in sorted(tier_counts.items())
                    if k not in ("tier1_verified", "tier2_migrated")
                },
            },
            "doc_type_counts": dict(sorted(doc_type_counts.items())),
            "legacy_bang_violation_count": bang_violations,
        }
        return summary, bang_violations

    cpt_perm_l1, perm_bangs = _summarize_cpt_partition(cpt_perm_rows, "cpt_permissive")
    cpt_docs_l1, docs_bangs = _summarize_cpt_partition(cpt_docs_rows, "cpt_docs_cc_by_sa")
    total_cpt_bang_violations = perm_bangs + docs_bangs

    # SFT Layer 1 verification
    sft_task_counts: Counter[str] = Counter()
    sft_compile_ok_count = 0
    sft_test_bearing_count = 0
    sft_test_bearing_ok_count = 0
    sft_total_test_verified_count = 0
    sft_legacy_bang_violations = 0
    sft_multiturn_count = 0
    sft_mechanical_getter_count = 0
    sft_over_max_tokens_count = 0
    sft_max_estimated_tokens = 0

    for idx, r in enumerate(sft_rows):
        rec_id = str(r.get("id") or f"sft_permissive[{idx}]")
        stage = str(r.get("assigned_stage") or "")
        if stage != "sft":
            l1_violations.append(f"layer1:sft_permissive:invalid_assigned_stage:{rec_id}:{stage!r}")

        task_type = str(r.get("task_type") or "")
        sft_task_counts[task_type] += 1
        if task_type not in VALID_SFT_TASK_TYPES:
            l1_violations.append(f"layer1:sft_permissive:invalid_task_type:{rec_id}:{task_type!r}")

        if r.get("compile_verified") is True:
            sft_compile_ok_count += 1
        else:
            l1_violations.append(f"layer1:sft_permissive:compile_unverified:{rec_id}")

        if r.get("test_verified") is True:
            sft_total_test_verified_count += 1

        msgs = [m for m in _to_python_list(r.get("messages")) if isinstance(m, Mapping)]
        est_tok = estimate_sft_messages_tokens(msgs)
        if est_tok > sft_max_estimated_tokens:
            sft_max_estimated_tokens = est_tok
        if est_tok > DEFAULT_MAX_SFT_TOKENS:
            sft_over_max_tokens_count += 1
        if is_mechanical_getter_sft_record(r):
            sft_mechanical_getter_count += 1

        multiturn_repair = is_multiturn_compiler_repair(task_type, msgs)
        if multiturn_repair:
            sft_multiturn_count += 1
            if str(msgs[-1].get("role") or "") != "assistant":
                l1_violations.append(
                    f"layer1:sft_permissive:missing_final_assistant_turn:{rec_id}"
                )
            checked_assistant_msgs = (
                [msgs[-1]] if str(msgs[-1].get("role") or "") == "assistant" else []
            )
        else:
            checked_assistant_msgs = [
                m for m in msgs if str(m.get("role") or "") == "assistant"
            ]

        assistant_blocks: list[str] = []
        for m in checked_assistant_msgs:
            atxt = _normalize_lf(str(m.get("content") or ""))
            blks = extract_moonbit_code_blocks(atxt)
            if blks:
                assistant_blocks.extend(blks)
            elif atxt.strip():
                assistant_blocks.append(atxt)

        if not assistant_blocks:
            l1_violations.append(f"layer1:sft_permissive:missing_assistant_code_block:{rec_id}")

        has_inline_tests = any(
            bool(_TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(blk)))
            for blk in assistant_blocks
        )
        is_test_bearing = (task_type in TEST_VERIFIED_REQUIRED_SFT_TASK_TYPES) or has_inline_tests
        if is_test_bearing:
            sft_test_bearing_count += 1
            if r.get("test_verified") is True:
                sft_test_bearing_ok_count += 1
            else:
                l1_violations.append(f"layer1:sft_permissive:test_bearing_unverified:{rec_id}")

        for blk in assistant_blocks:
            b_cnt = count_legacy_bang_calls(blk)
            if b_cnt > 0:
                sft_legacy_bang_violations += b_cnt
                l1_violations.append(
                    f"layer1:sft_permissive:legacy_bang_in_assistant:{rec_id}:{b_cnt}"
                )

    sft_compile_rate = (sft_compile_ok_count / len(sft_rows)) if sft_rows else 1.0
    sft_test_rate = (
        (sft_test_bearing_ok_count / sft_test_bearing_count)
        if sft_test_bearing_count > 0
        else 1.0
    )
    sft_mechanical_getter_share = (
        (sft_mechanical_getter_count / len(sft_rows)) if sft_rows else 0.0
    )
    sft_total_test_verified_share = (
        (sft_total_test_verified_count / len(sft_rows)) if sft_rows else 0.0
    )

    # RLVR Layer 1 verification
    rl_train_rows: list[dict[str, Any]] = []
    rl_val_rows: list[dict[str, Any]] = []
    rl_valid_count = 0
    rl_bugfix_count = 0

    for idx, r in enumerate(rl_rows):
        rec_id = str(r.get("id") or f"rl_verifiable[{idx}]")
        subsplit = str(r.get("rl_subsplit") or "")
        if subsplit == "rl_train":
            rl_train_rows.append(r)
        elif subsplit == "rl_val":
            rl_val_rows.append(r)
        else:
            l1_violations.append(
                f"layer1:rl_verifiable:invalid_rl_subsplit:{rec_id}:{subsplit!r}"
            )

        row_ok = True
        data_src = str(r.get("data_source") or RLVR_DATA_SOURCE)
        if data_src not in VALID_RLVR_DATA_SOURCES:
            row_ok = False
            l1_violations.append(
                f"layer1:rl_verifiable:invalid_data_source:{rec_id}:{data_src!r}"
            )
        if data_src == RLVR_BUGFIX_DATA_SOURCE:
            rl_bugfix_count += 1
            if subsplit != "rl_train":
                row_ok = False
                l1_violations.append(
                    f"layer1:rl_verifiable:bugfix_task_in_rl_val:{rec_id}:{subsplit!r}"
                )

        stage = str(r.get("assigned_stage") or "")
        if stage != "rl":
            row_ok = False
            l1_violations.append(f"layer1:rl_verifiable:invalid_assigned_stage:{rec_id}:{stage!r}")

        exp_tests = int(r.get("expected_test_count") or 0)
        if exp_tests < 1:
            row_ok = False
            l1_violations.append(
                f"layer1:rl_verifiable:invalid_expected_test_count:{rec_id}:{exp_tests}"
            )

        ref_sol = str(r.get("reference_solution") or "").strip()
        if not ref_sol:
            row_ok = False
            l1_violations.append(f"layer1:rl_verifiable:empty_reference_solution:{rec_id}")

        pub_t = str(r.get("public_tests") or "").strip()
        hid_t = str(r.get("hidden_tests") or "").strip()
        if not pub_t and not hid_t:
            row_ok = False
            l1_violations.append(f"layer1:rl_verifiable:empty_tests:{rec_id}")

        rl_bang_cnt = (
            count_legacy_bang_calls(ref_sol)
            + count_legacy_bang_calls(pub_t)
            + count_legacy_bang_calls(hid_t)
        )
        if rl_bang_cnt > 0:
            row_ok = False
            total_cpt_bang_violations += rl_bang_cnt
            l1_violations.append(f"layer1:rl_verifiable:legacy_bang_call:{rec_id}:{rl_bang_cnt}")

        if row_ok and subsplit in ("rl_train", "rl_val"):
            rl_valid_count += 1

    if not cpt_perm_rows and not cpt_docs_rows and not sft_rows and not rl_rows:
        l1_violations.append("layer1:empty_corpus:zero_total_records")

    layer1_summary: dict[str, Any] = {
        "passed": len(l1_violations) == 0,
        "cpt_permissive": cpt_perm_l1,
        "cpt_docs_cc_by_sa": cpt_docs_l1,
        "legacy_bang_violation_count": total_cpt_bang_violations,
        "sft_permissive": {
            "record_count": len(sft_rows),
            "multiturn_record_count": sft_multiturn_count,
            "task_type_counts": dict(sorted(sft_task_counts.items())),
            "compile_verified_count": sft_compile_ok_count,
            "compile_verified_rate": sft_compile_rate,
            "test_bearing_count": sft_test_bearing_count,
            "test_verified_count": sft_test_bearing_ok_count,
            "test_verified_rate": sft_test_rate,
            "total_test_verified_count": sft_total_test_verified_count,
            "total_test_verified_share": sft_total_test_verified_share,
            "legacy_bang_violation_count": sft_legacy_bang_violations,
            "mechanical_getter_count": sft_mechanical_getter_count,
            "mechanical_getter_share": sft_mechanical_getter_share,
            "over_4096_tokens_count": sft_over_max_tokens_count,
            "max_estimated_tokens": sft_max_estimated_tokens,
            "upstream_mbti_trimmed_count": int(
                (upstream_filter_summary or {}).get("sft_mbti_trimmed_count", 0)
            ),
            "upstream_dropped_over_max_tokens_count": int(
                (upstream_filter_summary or {}).get("sft_dropped_over_max_tokens_count", 0)
            ),
            "upstream_mechanical_getter_downsampled_count": int(
                (upstream_filter_summary or {}).get("sft_mechanical_getter_downsampled_count", 0)
            ),
        },
        "rl_verifiable": {
            "total_tasks": len(rl_rows),
            "rl_train_count": len(rl_train_rows),
            "rl_val_count": len(rl_val_rows),
            "bugfix_task_count": rl_bugfix_count,
            "valid_task_count": rl_valid_count,
            "valid_task_rate": (rl_valid_count / len(rl_rows)) if rl_rows else 1.0,
        },
        "violations": list(l1_violations),
    }
    violations.extend(l1_violations)

    # =========================================================================
    # Layer 2: Heuristic Hygiene (`layer2_heuristic_hygiene`)
    # =========================================================================
    l2_violations: list[str] = []
    deprecated_file_header_count = 0
    unindented_deprecated_block_count = 0
    oversized_code_line_count = 0
    oversized_snapshot_literal_count = 0

    for part_name, part_rows in (
        ("cpt_permissive", cpt_perm_rows),
        ("cpt_docs_cc_by_sa", cpt_docs_rows),
    ):
        for idx, r in enumerate(part_rows):
            rec_id = str(r.get("id") or f"{part_name}[{idx}]")
            dtype = str(r.get("doc_type") or "module_pack")
            text = _normalize_lf(str(r.get("text") or ""))

            if dtype == "module_pack":
                for rel_p, seg_body in _parse_cpt_module_pack_segments(text):
                    if is_deprecated_mbt_filename(rel_p):
                        deprecated_file_header_count += 1
                        l2_violations.append(
                            f"layer2:{part_name}:deprecated_file_header:{rec_id}:{rel_p}"
                        )
                    for ln in seg_body.splitlines():
                        if len(ln) > cfg.max_single_line_chars:
                            oversized_code_line_count += 1
                            l2_violations.append(
                                f"layer2:{part_name}:oversized_code_line:{rec_id}:{rel_p}:len={len(ln)}"
                            )
                            break
                    if rel_p.lower().endswith(".mbt"):
                        dep_cnt = _count_unindented_deprecated_attrs(seg_body)
                        if dep_cnt > 0:
                            unindented_deprecated_block_count += dep_cnt
                            l2_violations.append(
                                f"layer2:{part_name}:unindented_deprecated_attr:{rec_id}:{rel_p}:{dep_cnt}"
                            )
                        snap_sizes = _extract_snapshot_literals_in_test_body(seg_body)
                        over_snaps = [
                            sz for sz in snap_sizes if sz > cfg.max_snapshot_literal_bytes
                        ]
                        if over_snaps:
                            oversized_snapshot_literal_count += len(over_snaps)
                            l2_violations.append(
                                f"layer2:{part_name}:oversized_snapshot_literal:{rec_id}:{rel_p}:max={max(over_snaps)}"
                            )
            else:
                # Markdown / `.mbt.md`: inspect MoonBit code fences ONLY (excluding Markdown prose)
                for f_idx, (_start_ln, info_str, fence_code) in enumerate(
                    extract_moonbit_fences(text)
                ):
                    for ln in fence_code.splitlines():
                        if len(ln) > cfg.max_single_line_chars:
                            oversized_code_line_count += 1
                            l2_violations.append(
                                f"layer2:{part_name}:oversized_fence_code_line:{rec_id}:fence_{f_idx}:len={len(ln)}"
                            )
                            break
                    info_tokens = {tok.lower() for tok in info_str.split()[1:]}
                    if "nocheck" in info_tokens or "no-check" in info_tokens:
                        continue
                    dep_cnt = _count_unindented_deprecated_attrs(fence_code)
                    if dep_cnt > 0:
                        unindented_deprecated_block_count += dep_cnt
                        l2_violations.append(
                            f"layer2:{part_name}:unindented_deprecated_attr_in_fence:{rec_id}:fence_{f_idx}:{dep_cnt}"
                        )
                    snap_sizes = _extract_snapshot_literals_in_test_body(fence_code)
                    over_snaps = [
                        sz for sz in snap_sizes if sz > cfg.max_snapshot_literal_bytes
                    ]
                    if over_snaps:
                        oversized_snapshot_literal_count += len(over_snaps)
                        l2_violations.append(
                            f"layer2:{part_name}:oversized_snapshot_literal_in_fence:{rec_id}:fence_{f_idx}:max={max(over_snaps)}"
                        )

    layer2_summary: dict[str, Any] = {
        "passed": len(l2_violations) == 0,
        "upstream_filter_summary": (
            dict(upstream_filter_summary) if upstream_filter_summary is not None else {}
        ),
        "deprecated_file_header_count": deprecated_file_header_count,
        "unindented_deprecated_block_count": unindented_deprecated_block_count,
        "oversized_code_line_count": oversized_code_line_count,
        "oversized_snapshot_literal_count": oversized_snapshot_literal_count,
        "thresholds": {
            "max_single_line_chars": cfg.max_single_line_chars,
            "max_snapshot_literal_bytes": cfg.max_snapshot_literal_bytes,
        },
        "violations": list(l2_violations),
    }
    violations.extend(l2_violations)

    # =========================================================================
    # Layer 3: Distribution, Syntax Matrix, Dedup & Isolation (`layer3_distribution_and_isolation`)
    # =========================================================================
    l3_violations: list[str] = []

    # 3.1 Anti-Dominance Cap on `cpt_permissive`
    cluster_tokens: dict[str, int] = defaultdict(int)
    total_perm_tokens = 0
    for idx, r in enumerate(cpt_perm_rows):
        cid = str(r.get("repo_cluster_id") or "").strip()
        tok = int(r.get("token_count") or 0)
        if not cid:
            l3_violations.append(f"layer3:cpt_permissive:missing_repo_cluster_id:row_{idx}")
        if tok <= 0:
            l3_violations.append(
                f"layer3:cpt_permissive:non_positive_token_count:{r.get('id', idx)}:{tok}"
            )
        cluster_tokens[cid] += max(0, tok)
        total_perm_tokens += max(0, tok)

    cluster_shares: dict[str, float] = {}
    if total_perm_tokens > 0:
        cluster_shares = {
            cid: c_tok / total_perm_tokens
            for cid, c_tok in sorted(cluster_tokens.items())
            if cid
        }
    elif cpt_perm_rows:
        l3_violations.append("layer3:cpt_permissive:zero_total_tokens")

    max_cluster_share = max(cluster_shares.values(), default=0.0)
    dominant_cluster_id = (
        max(cluster_shares.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if cluster_shares
        else ""
    )
    min_clusters_for_cap = math.ceil(1.0 / cfg.max_single_cluster_token_share)
    cap_enforced = bool(cpt_perm_rows) and (
        cfg.enforce_cap_on_small_sample or len(cluster_shares) >= min_clusters_for_cap
    )
    if cap_enforced and max_cluster_share > cfg.max_single_cluster_token_share + 1e-9:
        l3_violations.append(
            f"layer3:cpt_permissive:cluster_token_cap_exceeded:"
            f"{dominant_cluster_id}:{max_cluster_share:.6f}>{cfg.max_single_cluster_token_share:.6f}"
        )

    # 3.2 MoonBit 1.0 Core Syntax Coverage Matrix across CPT + SFT + RLVR
    doc_feature_hits: dict[str, int] = {feat: 0 for feat in CORE_SYNTAX_FEATURES}
    occ_feature_hits: dict[str, int] = {feat: 0 for feat in CORE_SYNTAX_FEATURES}
    total_audited_docs = (
        len(cpt_perm_rows) + len(cpt_docs_rows) + len(sft_rows) + len(rl_rows)
    )

    def _accumulate_syntax(mbt_views: Sequence[str], mbti_views: Sequence[str]) -> None:
        per_doc = _count_syntax_features_in_code_views(mbt_views, mbti_views)
        for feat in CORE_SYNTAX_FEATURES:
            cnt = per_doc[feat]
            if cnt > 0:
                doc_feature_hits[feat] += 1
                occ_feature_hits[feat] += cnt

    for r in cpt_perm_rows:
        _accumulate_syntax(*_collect_doc_code_views_cpt(r))
    for r in cpt_docs_rows:
        _accumulate_syntax(*_collect_doc_code_views_cpt(r))
    for r in sft_rows:
        _accumulate_syntax(*_collect_syntax_views_sft(r))
    for r in rl_rows:
        _accumulate_syntax(*_collect_doc_code_views_rl(r))

    syntax_coverage_matrix: dict[str, dict[str, Any]] = {
        feat: {
            "doc_count": doc_feature_hits[feat],
            "doc_share": (
                doc_feature_hits[feat] / total_audited_docs
                if total_audited_docs > 0
                else 0.0
            ),
            "occurrence_count": occ_feature_hits[feat],
        }
        for feat in CORE_SYNTAX_FEATURES
    }

    # 3.3 Exact SHA-256 & ID Deduplication within each config
    sha256_duplicates_by_config: dict[str, int] = {}
    id_duplicates_by_config: dict[str, int] = {}
    for cfg_name, cfg_rows in (
        ("cpt_permissive", cpt_perm_rows),
        ("cpt_docs_cc_by_sa", cpt_docs_rows),
        ("sft_permissive", sft_rows),
        ("rl_verifiable", rl_rows),
    ):
        seen_shas: set[str] = set()
        seen_ids: set[str] = set()
        dup_sha_cnt = 0
        dup_id_cnt = 0
        for idx, r in enumerate(cfg_rows):
            rid = str(r.get("id") or "").strip()
            rsha = str(r.get("sha256") or "").strip()
            if not rid:
                l3_violations.append(f"layer3:{cfg_name}:empty_record_id:row_{idx}")
            elif rid in seen_ids:
                dup_id_cnt += 1
                l3_violations.append(f"layer3:{cfg_name}:duplicate_record_id:{rid}")
            else:
                seen_ids.add(rid)

            if not rsha:
                l3_violations.append(f"layer3:{cfg_name}:empty_sha256:{rid or idx}")
            elif rsha in seen_shas:
                dup_sha_cnt += 1
                l3_violations.append(f"layer3:{cfg_name}:duplicate_sha256:{rid or idx}:{rsha[:16]}")
            else:
                seen_shas.add(rsha)

        sha256_duplicates_by_config[cfg_name] = dup_sha_cnt
        id_duplicates_by_config[cfg_name] = dup_id_cnt

    # 3.4 Global Cross-Stage Cluster Disjointness & RL Train/Val ID Disjointness
    def _collect_clusters(rows: Sequence[Mapping[str, Any]], cfg_label: str) -> set[str]:
        out: set[str] = set()
        for idx, r in enumerate(rows):
            cid = str(r.get("repo_cluster_id") or "").strip()
            if not cid:
                if cfg_label != "cpt_permissive":  # already logged for cpt_permissive above
                    l3_violations.append(f"layer3:{cfg_label}:missing_repo_cluster_id:row_{idx}")
            else:
                out.add(cid)
        return out

    cpt_perm_clusters = _collect_clusters(cpt_perm_rows, "cpt_permissive")
    cpt_docs_clusters = _collect_clusters(cpt_docs_rows, "cpt_docs_cc_by_sa")
    cpt_clusters = cpt_perm_clusters | cpt_docs_clusters
    sft_clusters = _collect_clusters(sft_rows, "sft_permissive")
    rl_clusters = _collect_clusters(rl_rows, "rl_verifiable")

    cpt_rl_overlap = sorted(cpt_clusters & rl_clusters)
    sft_rl_overlap = sorted(sft_clusters & rl_clusters)
    cross_stage_cluster_overlap = sorted((cpt_clusters | sft_clusters) & rl_clusters)
    if cross_stage_cluster_overlap:
        l3_violations.append(
            f"layer3:cross_stage_cluster_overlap:{','.join(cross_stage_cluster_overlap)}"
        )

    rl_train_ids = {
        str(r.get("id") or "").strip()
        for r in rl_train_rows
        if str(r.get("id") or "").strip()
    }
    rl_val_ids = {
        str(r.get("id") or "").strip()
        for r in rl_val_rows
        if str(r.get("id") or "").strip()
    }
    rl_train_val_id_overlap = sorted(rl_train_ids & rl_val_ids)
    if rl_train_val_id_overlap:
        l3_violations.append(
            f"layer3:rl_train_val_id_overlap:{','.join(rl_train_val_id_overlap)}"
        )

    # 3.5 Optional HoldoutDecontamIndex Zero-Leakage Check
    holdout_leaked_ids: list[str] = []
    if decontam_index is not None:
        for cfg_name, cfg_rows in (
            ("cpt_permissive", cpt_perm_rows),
            ("cpt_docs_cc_by_sa", cpt_docs_rows),
            ("sft_permissive", sft_rows),
            ("rl_verifiable", rl_rows),
        ):
            for idx, r in enumerate(cfg_rows):
                rid = str(r.get("id") or f"{cfg_name}[{idx}]")
                src_repo = str(r.get("source_repo") or "")
                hits = decontam_index.check_metadata_blocklist(
                    module_name=src_repo,
                    repo_url=src_repo if src_repo.startswith(("http://", "https://")) else "",
                )
                if not hits:
                    if cfg_name in ("cpt_permissive", "cpt_docs_cc_by_sa"):
                        dtype = str(r.get("doc_type") or "module_pack")
                        rel_ext = "doc.md" if dtype != "module_pack" else "pack.mbt"
                        hits = decontam_index.audit_code_text(
                            str(r.get("text") or ""), rel_path=rel_ext
                        )
                    elif cfg_name == "sft_permissive":
                        decontam_views = _collect_decontam_views_sft(r)
                        for b_i, code_v in enumerate(decontam_views):
                            hits = decontam_index.audit_code_text(
                                code_v, rel_path=f"sft_{b_i}.mbt"
                            )
                            if hits:
                                break
                    else:
                        rl_decontam_views = _collect_decontam_views_rl(r)
                        for b_i, code_v in enumerate(rl_decontam_views):
                            hits = decontam_index.audit_code_text(
                                code_v, rel_path=f"rl_{b_i}.mbt"
                            )
                            if hits:
                                break

                if hits:
                    holdout_leaked_ids.append(f"{cfg_name}:{rid}")
                    l3_violations.append(
                        f"layer3:{cfg_name}:holdout_benchmark_leak:{rid}:{hits[0].reason}"
                    )

    layer3_summary: dict[str, Any] = {
        "passed": len(l3_violations) == 0,
        "anti_dominance_cap": {
            "max_allowed_cluster_share": cfg.max_single_cluster_token_share,
            "enforce_cap_on_small_sample": cfg.enforce_cap_on_small_sample,
            "cap_enforced": cap_enforced,
            "active_cluster_count": len(cluster_shares),
            "total_tokens": total_perm_tokens,
            "max_cluster_share": max_cluster_share,
            "dominant_cluster_id": dominant_cluster_id,
            "cluster_token_shares": cluster_shares,
        },
        "total_audited_docs": total_audited_docs,
        "syntax_coverage_matrix": syntax_coverage_matrix,
        "dedup_and_isolation": {
            "exact_sha256_duplicates_by_config": sha256_duplicates_by_config,
            "total_sha256_duplicates": sum(sha256_duplicates_by_config.values()),
            "duplicate_ids_by_config": id_duplicates_by_config,
            "cpt_cluster_count": len(cpt_clusters),
            "sft_cluster_count": len(sft_clusters),
            "rl_cluster_count": len(rl_clusters),
            "cpt_rl_cluster_overlap": cpt_rl_overlap,
            "sft_rl_cluster_overlap": sft_rl_overlap,
            "cross_stage_cluster_overlap": cross_stage_cluster_overlap,
            "rl_train_val_id_overlap": rl_train_val_id_overlap,
            "holdout_decontam_checked": decontam_index is not None,
            "holdout_leak_count": len(holdout_leaked_ids),
            "holdout_leaked_ids": holdout_leaked_ids,
        },
        "violations": list(l3_violations),
    }
    violations.extend(l3_violations)

    # =========================================================================
    # Layer 4: 1.0 Antipattern Scan & Spot Check (`layer4_antipattern_and_spot_check`)
    # =========================================================================
    l4_violations: list[str] = []
    agg_l4: dict[str, list[str]] = {
        "double_option_antipattern": [],
        "legacy_bang_or_try_call": [],
        "erased_mbti_signature_in_prompt": [],
        "internal_exposure": [],
        "forbidden_cfg_attribute": [],
        "invalid_config_migration": [],
    }

    for r in sft_rows:
        rec_issues = _audit_sft_record_layer4(r)
        for cat, bad_ids in rec_issues.items():
            for bid in bad_ids:
                agg_l4[cat].append(bid)
                l4_violations.append(f"layer4:sft_permissive:{cat}:{bid}")

    for r in rl_rows:
        rec_issues = _audit_rl_record_layer4(r)
        for cat, bad_ids in rec_issues.items():
            for bid in bad_ids:
                agg_l4[cat].append(bid)
                l4_violations.append(f"layer4:rl_verifiable:{cat}:{bid}")

    total_antipattern_violations = sum(len(v) for v in agg_l4.values())
    layer4_summary: dict[str, Any] = {
        "passed": len(l4_violations) == 0,
        "audited_sft_records": len(sft_rows),
        "audited_rl_records": len(rl_rows),
        "total_antipattern_violations": total_antipattern_violations,
        "antipattern_counts": {k: len(v) for k, v in agg_l4.items()},
        "antipattern_violating_ids": agg_l4,
        "spot_check_config": {
            "sample_per_group": cfg.spot_check_sample_per_group,
            "seed": cfg.spot_check_seed,
        },
        "violations": list(l4_violations),
    }
    violations.extend(l4_violations)

    # =========================================================================
    # Layer 5: Small-Model Proxy Validation (`layer5_proxy_validation`)
    # =========================================================================
    if proxy_report is None:
        layer5_summary: dict[str, Any] = {
            "status": "pending_gpu_ablation",
            "passed_all_gates": None,
            "details": None,
        }
    else:
        raw_gate = proxy_report.get("passed_all_gates")
        if raw_gate is None:
            raw_gate = proxy_report.get("passed")
        if not isinstance(raw_gate, bool):
            raise ValueError(
                "proxy_report must contain a boolean 'passed_all_gates' or 'passed' field"
            )
        passed_proxy = bool(raw_gate)
        layer5_summary = {
            "status": "passed" if passed_proxy else "failed",
            "passed_all_gates": passed_proxy,
            "details": dict(proxy_report),
        }

    record_counts = {
        "cpt_permissive": len(cpt_perm_rows),
        "cpt_docs_cc_by_sa": len(cpt_docs_rows),
        "sft_permissive": len(sft_rows),
        "rl_verifiable": {
            "total": len(rl_rows),
            "train": len(rl_train_rows),
            "validation": len(rl_val_rows),
        },
        "total_records": (
            len(cpt_perm_rows) + len(cpt_docs_rows) + len(sft_rows) + len(rl_rows)
        ),
    }

    return QualityAuditReport(
        passed_static_gates=(len(violations) == 0),
        violations=tuple(violations),
        moonc_version=resolved_moonc,
        record_counts=record_counts,
        layer1_toolchain_truth=layer1_summary,
        layer2_heuristic_hygiene=layer2_summary,
        layer3_distribution_and_isolation=layer3_summary,
        layer4_antipattern_and_spot_check=layer4_summary,
        layer5_proxy_validation=layer5_summary,
        extra_metadata=dict(extra_metadata) if extra_metadata is not None else {},
    )


def write_quality_report(output_path: Path, report: QualityAuditReport) -> Path:
    """Persist `QualityAuditReport` as UTF-8 (no BOM) LF-normalized JSON."""
    resolved = Path(output_path).resolve()
    payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n"
    write_text_lf_nobom(resolved, payload)
    return resolved


def _safe_markdown_fence(text: str, lang: str = "moonbit") -> str:
    norm = _normalize_lf(text).rstrip("\n")
    max_ticks = 2
    for m in re.finditer(r"`+", norm):
        max_ticks = max(max_ticks, len(m.group(0)))
    ticks = "`" * max(3, max_ticks + 1)
    return f"{ticks}{lang}\n{norm}\n{ticks}"


def _truncate_preview(text: str, max_chars: int = 2400) -> str:
    norm = _normalize_lf(text).strip("\n")
    if len(norm) <= max_chars:
        return norm
    return norm[:max_chars].rstrip() + f"\n// ... [truncated at {max_chars} chars for spot check]"


def _deterministic_sample(
    rows: Sequence[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda r: (str(r.get("id") or ""), str(r.get("sha256") or "")),
    )
    if len(ordered) <= k:
        return ordered
    sampled = rng.sample(ordered, k)
    sampled.sort(key=lambda r: (str(r.get("id") or ""), str(r.get("sha256") or "")))
    return sampled


def _stratified_two_way_sample(
    primary: Sequence[dict[str, Any]],
    secondary: Sequence[dict[str, Any]],
    k: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if not secondary:
        return _deterministic_sample(primary, k, rng)
    if not primary:
        return _deterministic_sample(secondary, k, rng)
    total = len(primary) + len(secondary)
    if total <= k:
        return _deterministic_sample([*primary, *secondary], k, rng)

    sec_quota = max(1, min(len(secondary), round(k * (len(secondary) / total))))
    pri_quota = max(1, min(len(primary), k - sec_quota))
    while pri_quota + sec_quota > k:
        if pri_quota >= sec_quota and pri_quota > 1:
            pri_quota -= 1
        elif sec_quota > 1:
            sec_quota -= 1
        else:
            break

    picked_pri = _deterministic_sample(primary, pri_quota, rng)
    picked_sec = _deterministic_sample(secondary, sec_quota, rng)
    return picked_pri + picked_sec


def generate_spot_check_markdown(
    *,
    cpt_permissive: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    cpt_docs_cc_by_sa: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    sft_permissive: (
        Sequence[SftRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    rl_verifiable: (
        Sequence[RlvrTaskRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    sample_per_group: int = 20,
    seed: int = 20261202,
    max_preview_chars: int = 2400,
) -> str:
    """Render deterministic seeded stratified spot-check samples into Markdown.

    Samples up to `sample_per_group` CPT documents, up to `sample_per_group` records per
    SFT `task_type`, and up to `sample_per_group` RLVR tasks (`rl_train` + `rl_val`).
    """
    if sample_per_group < 1:
        raise ValueError(f"sample_per_group must be >= 1, got {sample_per_group}")

    rng = random.Random(seed)
    cpt_perm_rows = [
        {**r, "_config": "cpt_permissive"} for r in _coerce_records_to_dicts(cpt_permissive)
    ]
    cpt_docs_rows = [
        {**r, "_config": "cpt_docs_cc_by_sa"} for r in _coerce_records_to_dicts(cpt_docs_cc_by_sa)
    ]
    sft_rows = _coerce_records_to_dicts(sft_permissive)
    rl_rows = _coerce_records_to_dicts(rl_verifiable)

    sampled_cpt = _stratified_two_way_sample(
        cpt_perm_rows, cpt_docs_rows, sample_per_group, rng
    )

    sft_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sft_rows:
        sft_by_task[str(r.get("task_type") or "unknown")].append(r)

    canonical_sft_order = list(VALID_SFT_TASK_TYPES)
    ordered_task_types = [t for t in canonical_sft_order if t in sft_by_task] + sorted(
        t for t in sft_by_task if t not in canonical_sft_order
    )
    sampled_sft_by_task: dict[str, list[dict[str, Any]]] = {
        t_type: _deterministic_sample(sft_by_task[t_type], sample_per_group, rng)
        for t_type in ordered_task_types
    }

    rl_train = [r for r in rl_rows if str(r.get("rl_subsplit") or "") == "rl_train"]
    rl_val = [r for r in rl_rows if str(r.get("rl_subsplit") or "") == "rl_val"]
    sampled_rl = _stratified_two_way_sample(rl_train, rl_val, sample_per_group, rng)

    lines: list[str] = [
        "# MoonBit Corpus Human-in-the-Loop Spot-Check Samples",
        "",
        f"- **Random Seed**: `{seed}`",
        f"- **Max Samples per Stratum**: `{sample_per_group}`",
        "",
        "## Sampling Overview",
        "",
        "| Stratum | Total Records | Sampled Records |",
        "| :--- | ---: | ---: |",
        f"| `cpt` (`cpt_permissive` + `cpt_docs_cc_by_sa`) | {len(cpt_perm_rows) + len(cpt_docs_rows)} | {len(sampled_cpt)} |",
    ]
    for t_type in ordered_task_types:
        lines.append(
            f"| `sft_permissive` :: `{t_type}` | {len(sft_by_task[t_type])} | {len(sampled_sft_by_task[t_type])} |"
        )
    lines.append(
        f"| `rl_verifiable` (`rl_train` + `rl_val`) | {len(rl_rows)} | {len(sampled_rl)} |"
    )

    # 1. CPT Section
    lines.extend(["", "---", "", "## 1. CPT Corpus Samples", ""])
    if not sampled_cpt:
        lines.append("_No CPT records available._")
    for idx, r in enumerate(sampled_cpt, start=1):
        fim_cnt = len(_to_python_list(r.get("fim_spans")))
        dtype = str(r.get("doc_type") or "module_pack")
        fence_lang = "markdown" if dtype != "module_pack" else "moonbit"
        lines.extend(
            [
                f"### CPT Sample {idx}: `{r.get('id')}`",
                "",
                f"- **Config**: `{r.get('_config')}` | **Doc Type**: `{dtype}` | **Tier**: `{r.get('quality_tier')}`",
                f"- **Cluster**: `{r.get('repo_cluster_id')}` | **Source**: `{r.get('source_repo')}` (`{r.get('spdx_license')}`)",
                f"- **Token Count**: `{r.get('token_count')}` | **FIM Spans**: `{fim_cnt}`",
                "",
                _safe_markdown_fence(
                    _truncate_preview(str(r.get("text") or ""), max_preview_chars),
                    lang=fence_lang,
                ),
                "",
            ]
        )

    # 2. SFT Section
    lines.extend(["---", "", "## 2. SFT Instruction Samples", ""])
    if not ordered_task_types:
        lines.extend(["_No SFT records available._", ""])
    for t_type in ordered_task_types:
        lines.extend([f"### Task Type: `{t_type}`", ""])
        for idx, r in enumerate(sampled_sft_by_task[t_type], start=1):
            lines.extend(
                [
                    f"#### SFT `{t_type}` Sample {idx}: `{r.get('id')}`",
                    "",
                    f"- **Cluster**: `{r.get('repo_cluster_id')}` | **Source**: `{r.get('source_repo')}` (`{r.get('spdx_license')}`)",
                    f"- **Compile Verified**: `{r.get('compile_verified')}` | **Test Verified**: `{r.get('test_verified')}`",
                    "",
                ]
            )
            for msg in _to_python_list(r.get("messages")):
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "unknown").upper()
                body = _truncate_preview(str(msg.get("content") or ""), max_preview_chars)
                lines.extend(
                    [
                        f"**[{role}]**",
                        "",
                        _safe_markdown_fence(body, lang="markdown"),
                        "",
                    ]
                )

    # 3. RLVR Section
    lines.extend(["---", "", "## 3. RLVR Verifiable Task Samples", ""])
    if not sampled_rl:
        lines.extend(["_No RLVR tasks available._", ""])
    for idx, r in enumerate(sampled_rl, start=1):
        prompt_msgs = _to_python_list(r.get("prompt"))
        user_prompt = "\n\n".join(
            str(m.get("content") or "")
            for m in prompt_msgs
            if isinstance(m, Mapping) and str(m.get("role") or "") == "user"
        )
        lines.extend(
            [
                f"### RLVR Sample {idx}: `{r.get('id')}`",
                "",
                f"- **Subsplit**: `{r.get('rl_subsplit')}` | **Cluster**: `{r.get('repo_cluster_id')}`",
                f"- **Source**: `{r.get('source_repo')}` (`{r.get('spdx_license')}`) | **Target File**: `{r.get('target_file')}` | **Expected Tests**: `{r.get('expected_test_count')}`",
                "",
                "**Prompt (User)**:",
                "",
                _safe_markdown_fence(
                    _truncate_preview(user_prompt, max_preview_chars), lang="markdown"
                ),
                "",
                "**Public Tests**:",
                "",
                _safe_markdown_fence(
                    _truncate_preview(str(r.get("public_tests") or ""), max_preview_chars),
                    lang="moonbit",
                ),
                "",
                "**Hidden Tests**:",
                "",
                _safe_markdown_fence(
                    _truncate_preview(str(r.get("hidden_tests") or ""), max_preview_chars),
                    lang="moonbit",
                ),
                "",
                "**Reference Solution**:",
                "",
                _safe_markdown_fence(
                    _truncate_preview(str(r.get("reference_solution") or ""), max_preview_chars),
                    lang="moonbit",
                ),
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def write_spot_check_markdown(
    output_path: Path,
    *,
    cpt_permissive: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    cpt_docs_cc_by_sa: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    sft_permissive: (
        Sequence[SftRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    rl_verifiable: (
        Sequence[RlvrTaskRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    sample_per_group: int = 20,
    seed: int = 20261202,
    max_preview_chars: int = 2400,
) -> Path:
    """Generate and persist `spot_check_samples.md` using UTF-8 without BOM and LF line endings."""
    resolved = Path(output_path).resolve()
    markdown = generate_spot_check_markdown(
        cpt_permissive=cpt_permissive,
        cpt_docs_cc_by_sa=cpt_docs_cc_by_sa,
        sft_permissive=sft_permissive,
        rl_verifiable=rl_verifiable,
        sample_per_group=sample_per_group,
        seed=seed,
        max_preview_chars=max_preview_chars,
    )
    write_text_lf_nobom(resolved, markdown)
    return resolved


def audit_corpus_directory(
    parquet_dir: Path,
    output_dir: Path,
    *,
    seed: int = 20261202,
    config: QualityAuditConfig | None = None,
    proxy_report_path: Path | None = None,
) -> QualityAuditReport:
    """Audit a 4-config Parquet staging/corpus directory and write `quality_report.json`
    + `spot_check_samples.md` into `output_dir`.
    """
    from dataclasses import replace as _dc_replace

    root = Path(parquet_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus Parquet directory does not exist: {root}")

    base_cfg = config or QualityAuditConfig()
    active_cfg = _dc_replace(base_cfg, spot_check_seed=int(seed))

    cpt_perm_dir = root / "cpt_permissive"
    cpt_docs_dir = root / "cpt_docs_cc_by_sa"
    sft_dir = root / "sft_permissive"
    rl_dir = root / "rl_verifiable"

    for req_dir in (cpt_perm_dir, sft_dir, rl_dir):
        if not req_dir.is_dir():
            raise FileNotFoundError(f"Missing required config subdirectory in {root}: {req_dir.name}")

    cpt_docs_arg: Path | tuple[()] = (
        cpt_docs_dir
        if (cpt_docs_dir.is_dir() and any(cpt_docs_dir.glob("*.parquet")))
        else ()
    )

    loaded_proxy: Mapping[str, Any] | None = None
    if proxy_report_path is not None:
        pr_path = Path(proxy_report_path).resolve()
        loaded_proxy = json.loads(read_text_bom_safe(pr_path))

    report = build_quality_report(
        cpt_permissive=cpt_perm_dir,
        cpt_docs_cc_by_sa=cpt_docs_arg,
        sft_permissive=sft_dir,
        rl_verifiable=rl_dir,
        config=active_cfg,
        proxy_report=loaded_proxy,
    )

    out_resolved = Path(output_dir).resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)
    write_quality_report(out_resolved / "quality_report.json", report)
    write_spot_check_markdown(
        out_resolved / "spot_check_samples.md",
        cpt_permissive=cpt_perm_dir,
        cpt_docs_cc_by_sa=cpt_docs_arg,
        sft_permissive=sft_dir,
        rl_verifiable=rl_dir,
        sample_per_group=active_cfg.spot_check_sample_per_group,
        seed=active_cfg.spot_check_seed,
    )
    return report


__all__ = [
    "CORE_SYNTAX_FEATURES",
    "QualityAuditConfig",
    "QualityAuditReport",
    "audit_corpus_directory",
    "build_quality_report",
    "generate_spot_check_markdown",
    "write_quality_report",
    "write_spot_check_markdown",
]
