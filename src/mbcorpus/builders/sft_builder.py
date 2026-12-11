"""Stage 4 SFT dataset builder (`sft_permissive`) for MoonBit 1.0 RC1.

Implements three compiler- and test-verified Supervised Fine-Tuning pipelines gated by
strict repository-cluster isolation (`cpt_cluster` only) and permissive license checks:
  1. `docstring_to_code` — Parameter-preserving `.mbt` source signatures + docstrings
     (with optional sibling type context & target-pruned `.mbti` context) -> zero-warning
     MoonBit 1.0 implementations (`moon check --deny-warn`).
  2. `compiler_repair` — Real pre-1.0 migration failures (`assert_eq!`, `inspect!`,
     `fn foo[T](...)`) and controlled error mutations (`MbtCoreBridge.mutate_error` +
     LLM hallucination mutators such as missing `raise`, Rust primitive types `i32`, and
     legacy generic order) paired with real `moonc --output-json` diagnostics -> repaired
     zero-warning MoonBit 1.0 code.
  3. `verified_translation` — Pluggable `TranslationProvider` protocol + concrete
     `OpenAICompatibleTranslator` (`httpx.Client`), HoldoutDecontamIndex screening,
     Gate 4 antipattern guard, and zero-privilege `SnippetSandboxPool` unit-test gating.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from typing import Any, Callable, Iterable, Literal, Mapping, Protocol, Sequence, runtime_checkable

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.builders.cpt_builder import estimate_code_tokens
from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.decontaminate import CandidateFileInput, HoldoutDecontamIndex
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.snippet_pool import (
    CompilerDiagnostic,
    ImplCheckResult,
    SnippetEvalResult,
    SnippetSandboxPool,
    parse_moonc_json_diagnostics,
)
from mbcorpus.toolchain.win_job import run_bounded_subprocess

SftTaskType = Literal["docstring_to_code", "compiler_repair", "verified_translation"]

DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")
DEFAULT_MOONC_VERSION: str = "v1.0.0-rc1+3c0520448"
DEFAULT_MAX_SFT_TOKENS: int = 4096
DEFAULT_MAX_MBTI_TOKENS: int = 512
DEFAULT_MECHANICAL_GETTER_MAX_LINES: int = 4
DEFAULT_MECHANICAL_GETTER_MAX_RATIO: float = 0.15

SYSTEM_PROMPT_DOCSTRING_TO_CODE: str = (
    "You are an expert MoonBit 1.0 software engineer. Implement the requested MoonBit "
    "function or method cleanly so that it compiles with zero warnings under `moon check --deny-warn`. "
    "Preserve exact parameter names, labeled/optional parameter modifiers, and error specifications."
)

SYSTEM_PROMPT_COMPILER_REPAIR: str = (
    "You are an expert MoonBit 1.0 compiler diagnostics and code repair assistant. "
    "Fix all compiler errors and warnings in the given MoonBit snippet according to the "
    "`moonc` diagnostics, returning idiomatic zero-warning MoonBit 1.0 code."
)

SYSTEM_PROMPT_VERIFIED_TRANSLATION: str = (
    "You are an expert polyglot and MoonBit 1.0 engineer. Translate the given source "
    "program into idiomatic, self-contained MoonBit 1.0 code that compiles with zero "
    "warnings and passes comprehensive unit tests."
)

SFT_PERMISSIVE_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("repo_cluster_id", pa.string(), nullable=False),
        pa.field("assigned_stage", pa.string(), nullable=False),
        pa.field("source_repo", pa.string(), nullable=False),
        pa.field("source_version_or_sha", pa.string(), nullable=False),
        pa.field("spdx_license", pa.string(), nullable=False),
        pa.field("moonc_version", pa.string(), nullable=False),
        pa.field("quality_tier", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field(
            "messages",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string(), nullable=False),
                        pa.field("content", pa.string(), nullable=False),
                    ]
                )
            ),
            nullable=False,
        ),
        pa.field("task_type", pa.string(), nullable=False),
        pa.field("compile_verified", pa.bool_(), nullable=False),
        pa.field("test_verified", pa.bool_(), nullable=False),
    ]
)

# Gate 4 anti-pattern guard: `a? : Int?` or `a? : Option[Int]` double-Option parameter misuse.
_DOUBLE_OPTION_SIMPLE_RE = re.compile(
    r"\b[a-z_][A-Za-z0-9_]*\?\s*:\s*(?:(?:@[A-Za-z0-9_/-]+\.)?Option\s*\[|[A-Za-z0-9_.@/]+\?)"
)
_DOUBLE_OPTION_COMPLEX_RE = re.compile(
    r"\b[a-z_][A-Za-z0-9_]*\?\s*:\s*[A-Za-z0-9_.@/\[\], ()]+?\?(?=\s*[,)=])"
)

_KEYWORDS_NOT_BANG_CALL: frozenset[str] = frozenset(
    {
        "if",
        "else",
        "while",
        "for",
        "in",
        "loop",
        "match",
        "is",
        "guard",
        "return",
        "raise",
        "let",
        "const",
        "mut",
        "pub",
        "priv",
        "fn",
        "async",
        "test",
        "try",
        "catch",
        "and",
        "or",
        "not",
    }
)

_LEGACY_BANG_CALL_RE = re.compile(r"\b([a-z_][A-Za-z0-9_]*)[!?]\s*\(")
_LEGACY_ASSERT_MACRO_RE = re.compile(
    r"\b(assert_eq|assert_ne|assert_true|assert_false|inspect|fail)!\s*\("
)
_LEGACY_GENERIC_HEADER_RE = re.compile(
    r"^(\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:async\s+)?)fn\s+"
    r"((?:[A-Z][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?\s*::\s*)?[A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\n\]]+\])\s*\(",
    re.MULTILINE,
)
_MODERN_GENERIC_HEADER_RE = re.compile(
    r"^(\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:async\s+)?)fn\s*(\[[^\n\]]+\])\s+"
    r"((?:[A-Z][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?\s*::\s*)?[a-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)
_INTERNAL_PACKAGE_TYPE_RE = re.compile(
    r"(?:@[A-Za-z0-9_-]*/?internal\b|\binternal/[A-Za-z0-9_/-]+)"
)
_ABORT_OR_TODO_STUB_RE = re.compile(
    r"(?:\b(?:abort|panic)!?\s*\(|\.\s*todo\s*\()"
)
_TOP_TEST_DECL_RE = re.compile(
    r'(?m)^[ \t]*(?:async[ \t]+)?test(?:[ \t]+"(?:\\.|[^"\\\n])*")?(?:[ \t]*\([^)\n]*\))?[ \t]*\{'
)
_FENCED_BLOCK_RE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*(?P<lang>[A-Za-z0-9_-]*)[ \t]*\n(?P<body>.*?)\n[ \t]*(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_CONTEXT_SECTION_RE = re.compile(
    r"### Context Declarations\s*\n```(?:moonbit|mbt)\n(.*?)\n```",
    re.DOTALL,
)
_TARGET_SIG_SECTION_RE = re.compile(
    r"### Target Signature\s*\n```(?:moonbit|mbt)\n(.*?)\n```",
    re.DOTALL,
)
_MOONC_VER_LINE_RE = re.compile(r"(?m)^moonc\s+(\S+)")

_RUST_PRIMITIVE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(:\s*)Int64\b"), r"\1i64"),
    (re.compile(r"(:\s*)UInt64\b"), r"\1u64"),
    (re.compile(r"(:\s*)Int\b"), r"\1i32"),
    (re.compile(r"(:\s*)UInt\b"), r"\1u32"),
    (re.compile(r"(:\s*)Double\b"), r"\1f64"),
    (re.compile(r"(:\s*)Float\b"), r"\1f32"),
    (re.compile(r"(:\s*)Bool\b"), r"\1bool"),
    (re.compile(r"(->\s*)Int\b"), r"\1i32"),
    (re.compile(r"(->\s*)Bool\b"), r"\1bool"),
)


@dataclass(frozen=True)
class SftRecord:
    """Canonical Stage 4 `sft_permissive` training sample matching `TECHNICAL_DESIGN.md` §4."""

    id: str
    repo_cluster_id: str
    assigned_stage: Literal["sft"]
    source_repo: str
    source_version_or_sha: str
    spdx_license: str
    moonc_version: str
    quality_tier: str
    sha256: str
    messages: list[dict[str, str]]
    task_type: SftTaskType
    compile_verified: bool
    test_verified: bool

    def __post_init__(self) -> None:
        if self.assigned_stage != "sft":
            raise ValueError(f"SftRecord.assigned_stage must be 'sft', got {self.assigned_stage!r}")
        if self.task_type not in ("docstring_to_code", "compiler_repair", "verified_translation"):
            raise ValueError(f"Invalid SftRecord.task_type: {self.task_type!r}")
        if not self.compile_verified:
            raise ValueError(f"SftRecord {self.id!r} must have compile_verified=True")
        if self.task_type == "verified_translation" and not self.test_verified:
            raise ValueError(f"verified_translation SftRecord {self.id!r} must have test_verified=True")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "repo_cluster_id": self.repo_cluster_id,
            "assigned_stage": self.assigned_stage,
            "source_repo": self.source_repo,
            "source_version_or_sha": self.source_version_or_sha,
            "spdx_license": self.spdx_license,
            "moonc_version": self.moonc_version,
            "quality_tier": self.quality_tier,
            "sha256": self.sha256,
            "messages": [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in self.messages
            ],
            "task_type": self.task_type,
            "compile_verified": bool(self.compile_verified),
            "test_verified": bool(self.test_verified),
        }


@dataclass(frozen=True)
class SftAntipatternScan:
    """Gate 4 anti-pattern & pre-1.0 syntax scan verdict for SFT signatures and completions."""

    passed: bool
    has_double_option_antipattern: bool
    has_legacy_bang_call: bool
    has_internal_type_exposure: bool
    has_abort_or_panic_stub: bool
    has_parse_error: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class SftCandidateInput:
    """Bundled routed candidate metadata and source files/directory for Stage 4 SFT building."""

    routing: RoutedCandidateRecord | Mapping[str, Any]
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path


@dataclass(frozen=True)
class SynthesizedTranslationSpec:
    """Specification for cross-language -> MoonBit 1.0 verified translation synthesis."""

    spec_id: str
    source_language: str
    source_code: str
    problem_description: str = ""
    target_signature_hint: str = ""
    reference_test_code: str = ""
    whitebox_tests: bool = True
    repo_cluster_id: str = "cluster_synth_translation"
    source_repo: str = "synthetic/verified_translation"
    source_version_or_sha: str = "v1"
    spdx_license: str = "Apache-2.0"
    license_status: str = "permissive"
    assigned_cluster: str = "cpt_cluster"
    allowed_stages: tuple[str, ...] = ("cpt", "sft")
    quality_tier: str = "tier1_verified"


@dataclass(frozen=True)
class CandidateTranslation:
    """Candidate MoonBit 1.0 implementation and unit test suite returned by a `TranslationProvider`."""

    impl_code: str
    test_code: str
    explanation: str = ""


@runtime_checkable
class TranslationProvider(Protocol):
    """Pluggable cross-language translation backend protocol."""

    def translate(self, problem: SynthesizedTranslationSpec) -> CandidateTranslation:
        """Translate `problem` into MoonBit 1.0 `impl_code` + `test_code`."""
        ...


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def detect_moonc_version(sources_yaml: Path | None = None) -> str:
    """Detect active `moonc` version string or fall back to `configs/sources.yaml`."""
    try:
        moon_bin, _ = find_moon_binaries()
        res = run_bounded_subprocess([str(moon_bin), "version", "--all"], timeout_sec=5.0)
        if res.returncode == 0:
            m = _MOONC_VER_LINE_RE.search(res.stdout)
            if m:
                return m.group(1).strip()
    except (FileNotFoundError, OSError):
        pass

    cfg_path = sources_yaml or DEFAULT_SOURCES_CONFIG
    if cfg_path.is_file():
        cfg = yaml.safe_load(read_text_bom_safe(cfg_path)) or {}
        tc = cfg.get("toolchain") or {}
        ver = str(tc.get("moonc_version") or "").strip()
        if ver:
            return ver
    return DEFAULT_MOONC_VERSION


def validate_sft_routing_gate(
    routed: RoutedCandidateRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce hard Stage 4 split-isolation and permissive-license boundaries.

    Raises `ValueError` immediately if:
      - `assigned_cluster != "cpt_cluster"` (blocks `rl_exclusive_cluster` 100%),
      - `"sft" not in allowed_stages` (blocks `cpt_only` stdlib and `docs_cc_by_sa`),
      - `license_status != "permissive"` (blocks `share_alike` CC-BY-SA-4.0, copyleft, etc.),
      - `stage_lock` is `"cpt_only"` or `"docs_cc_by_sa"`, or
      - candidate is marked contaminated or quarantined.
    """
    if isinstance(routed, RoutedCandidateRecord):
        row = routed.to_row_dict()
    elif isinstance(routed, Mapping):
        row = dict(routed)
    else:
        raise TypeError(
            f"Expected RoutedCandidateRecord or Mapping from cluster_routing.parquet, got {type(routed)!r}"
        )

    cand_id = str(row.get("candidate_id") or row.get("module_or_repo") or "<unknown>")
    assigned_cluster = str(row.get("assigned_cluster") or "")
    raw_stages = row.get("allowed_stages")
    if raw_stages is None:
        allowed_stages: tuple[str, ...] = ()
    elif hasattr(raw_stages, "tolist") and not isinstance(raw_stages, (str, bytes, Mapping)):
        allowed_stages = tuple(str(s) for s in raw_stages.tolist())
    elif isinstance(raw_stages, Iterable) and not isinstance(raw_stages, (str, bytes, Mapping)):
        allowed_stages = tuple(str(s) for s in raw_stages)
    else:
        allowed_stages = ()

    license_status = str(row.get("license_status") or "")
    spdx_license = str(row.get("spdx_license") or "").strip()
    stage_lock = str(row.get("stage_lock") or "")
    repo_cluster_id = str(row.get("repo_cluster_id") or "").strip()

    if row.get("contaminated") or row.get("decontam_clean") is False:
        raise ValueError(f"SFT gate rejected contaminated candidate {cand_id!r}")
    if row.get("has_dangerous_hooks"):
        raise ValueError(f"SFT gate rejected quarantined build-script candidate {cand_id!r}")
    if row.get("license_ok") is False:
        raise ValueError(f"SFT gate rejected license-disallowed candidate {cand_id!r}")

    if assigned_cluster != "cpt_cluster":
        raise ValueError(
            f"SFT split-isolation violation for candidate {cand_id!r}: "
            f"assigned_cluster={assigned_cluster!r} (must be 'cpt_cluster'; "
            f"'rl_exclusive_cluster' is 100% barred from SFT)"
        )

    if "sft" not in allowed_stages:
        raise ValueError(
            f"SFT stage-lock violation for candidate {cand_id!r}: "
            f"'sft' not in allowed_stages={list(allowed_stages)!r} (stage_lock={stage_lock!r})"
        )

    if "rl" in allowed_stages:
        raise ValueError(
            f"SFT split-isolation violation for candidate {cand_id!r}: "
            f"forbidden 'rl' stage found in allowed_stages={list(allowed_stages)!r}"
        )

    if stage_lock in ("cpt_only", "docs_cc_by_sa"):
        raise ValueError(
            f"SFT stage-lock violation for candidate {cand_id!r}: "
            f"stage_lock={stage_lock!r} is forbidden in Stage 4 SFT"
        )

    if license_status != "permissive":
        raise ValueError(
            f"SFT license violation for candidate {cand_id!r}: "
            f"license_status={license_status!r} (spdx={spdx_license!r}; "
            f"sft_permissive admits ONLY 'permissive' licenses)"
        )

    if not spdx_license or spdx_license.upper() in ("UNKNOWN", "NONE", "NOASSERTION"):
        raise ValueError(
            f"SFT license violation for candidate {cand_id!r}: "
            f"missing or unverified spdx_license={spdx_license!r}"
        )

    if "CC-BY-SA" in spdx_license.upper():
        raise ValueError(
            f"SFT license violation for candidate {cand_id!r}: "
            f"ShareAlike SPDX {spdx_license!r} is forbidden in sft_permissive"
        )

    if not repo_cluster_id:
        raise ValueError(f"SFT candidate {cand_id!r} is missing non-empty repo_cluster_id")

    source_repo = str(
        row.get("module_or_repo") or row.get("normalized_repo_url") or row.get("source_repo") or cand_id
    ).strip()
    version_or_sha = str(
        row.get("version_or_sha") or row.get("source_version_or_sha") or "unknown"
    ).strip()
    quality_tier = str(row.get("quality_tier") or "tier1_verified").strip()

    return {
        "candidate_id": cand_id,
        "repo_cluster_id": repo_cluster_id,
        "source_repo": source_repo,
        "source_version_or_sha": version_or_sha,
        "spdx_license": spdx_license,
        "quality_tier": quality_tier,
        "assigned_cluster": assigned_cluster,
        "allowed_stages": allowed_stages,
        "license_status": license_status,
    }


def _strip_comments_and_strings_keep_layout(source: str) -> str:
    """Replace comments, strings, and char literals with spaces so regex checks never
    false-positive on docstrings or string contents while keeping code tokens intact.
    """
    text = _normalize_lf(source)
    n = len(text)
    out: list[str] = []
    i = 0
    while i < n:
        ch = text[i]
        # Line comments (`//`, `///`, `///|`) and multiline `#|` / `$|` strings
        if (ch == "/" and i + 1 < n and text[i + 1] == "/") or (
            ch in "#$" and i + 1 < n and text[i + 1] == "|"
        ):
            nl = text.find("\n", i)
            if nl == -1:
                out.append(" " * (n - i))
                break
            out.append(" " * (nl - i) + "\n")
            i = nl + 1
            continue
        # Block comments `/* ... */`
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            stop = n if end == -1 else end + 2
            for k in range(i, stop):
                out.append("\n" if text[k] == "\n" else " ")
            i = stop
            continue
        # Double-quoted string literal
        if ch == '"':
            out.append('"')
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                out.append("\n" if text[i] == "\n" else " ")
                i += 1
            if i < n:
                out.append('"')
                i += 1
            continue
        # Char literal
        if ch == "'":
            out.append("'")
            i += 1
            while i < n and text[i] != "'" and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                out.append(" ")
                i += 1
            if i < n and text[i] == "'":
                out.append("'")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def has_double_option_antipattern(code_or_sig: str) -> bool:
    """Return `True` if `code_or_sig` contains MoonBit's `a? : Int?` / `a? : Option[T]` antipattern."""
    scrubbed = _strip_comments_and_strings_keep_layout(code_or_sig)
    return bool(
        _DOUBLE_OPTION_SIMPLE_RE.search(scrubbed)
        or _DOUBLE_OPTION_COMPLEX_RE.search(scrubbed)
    )


def has_legacy_bang_call(code_or_sig: str) -> bool:
    """Return `True` if `code_or_sig` contains any pre-1.0 `f!(...)` call or assertion macro."""
    scrubbed = _strip_comments_and_strings_keep_layout(code_or_sig)
    for m in _LEGACY_BANG_CALL_RE.finditer(scrubbed):
        ident = m.group(1)
        if ident not in _KEYWORDS_NOT_BANG_CALL:
            return True
    return False


_FORBIDDEN_COMPILER_ATTR_RE = re.compile(
    r"#\s*(?:warnings\b|coverage\s*\.\s*skip\b|cfg\b)"
)
_CFG_ATTR_RE = re.compile(r"#\s*cfg\b")


def has_cfg_attribute(code_or_sig: str) -> bool:
    """Return `True` if `code_or_sig` contains any `#cfg(...)` attribute outside comments/strings."""
    scrubbed = _strip_comments_and_strings_keep_layout(code_or_sig)
    return bool(_CFG_ATTR_RE.search(scrubbed))


def scan_sft_antipatterns(
    code: str,
    *,
    filename: str = "impl.mbt",
    bridge: MbtCoreBridge | None = None,
    allow_tests: bool = False,
    allow_abort: bool = False,
    check_internal_exposure: bool = False,
) -> SftAntipatternScan:
    """Run Gate 4 anti-pattern & static safety checks via `MbtCoreBridge` + deterministic guards."""
    norm = _normalize_lf(code)
    scrubbed = _strip_comments_and_strings_keep_layout(norm)

    double_opt = has_double_option_antipattern(norm)
    legacy_bang = has_legacy_bang_call(norm)
    internal_exp = bool(_INTERNAL_PACKAGE_TYPE_RE.search(scrubbed)) if check_internal_exposure else False
    abort_stub = bool(_ABORT_OR_TODO_STUB_RE.search(scrubbed))
    parse_err = False
    violations: list[str] = []

    anticheat_checked = False
    if bridge is not None:
        try:
            ac = bridge.scan_anticheat(filename, norm, allow_abort=allow_abort)
            anticheat_checked = True
            if ac.get("has_double_option_antipattern"):
                double_opt = True
            if ac.get("has_parse_error"):
                parse_err = True
            if ac.get("has_abort_or_panic_stub"):
                abort_stub = True
            for v in ac.get("violations", []):
                if allow_tests and v in ("forbidden_test_block_in_impl", "shadowed_assertion_helper"):
                    continue
                if v not in violations:
                    violations.append(str(v))

            ana = bridge.analyze_source(filename, norm)
            if ana.get("has_parse_error"):
                parse_err = True
            if int((ana.get("feature_counts") or {}).get("legacy_bang_call", 0)) > 0:
                legacy_bang = True
        except (FileNotFoundError, RuntimeError):
            pass

    if not anticheat_checked:
        if not allow_tests and _TOP_TEST_DECL_RE.search(scrubbed):
            violations.append("forbidden_test_block_in_impl")
        if re.search(r"(?m)^\s*(?:pub\s+)?extern\b", scrubbed):
            violations.append("forbidden_extern_ffi")
        if _FORBIDDEN_COMPILER_ATTR_RE.search(scrubbed):
            violations.append("forbidden_compiler_attribute")
    elif _FORBIDDEN_COMPILER_ATTR_RE.search(scrubbed) and "forbidden_compiler_attribute" not in violations:
        violations.append("forbidden_compiler_attribute")

    if parse_err and "parse_or_lexical_error" not in violations:
        violations.append("parse_or_lexical_error")
    if double_opt and "double_option_antipattern" not in violations:
        violations.append("double_option_antipattern")
    if legacy_bang and "legacy_bang_call" not in violations:
        violations.append("legacy_bang_call")
    if internal_exp and "internal_package_type_exposure" not in violations:
        violations.append("internal_package_type_exposure")
    if not allow_abort and abort_stub and "contains_abort_or_panic_stub" not in violations:
        violations.append("contains_abort_or_panic_stub")

    return SftAntipatternScan(
        passed=(len(violations) == 0),
        has_double_option_antipattern=double_opt,
        has_legacy_bang_call=legacy_bang,
        has_internal_type_exposure=internal_exp,
        has_abort_or_panic_stub=abort_stub,
        has_parse_error=parse_err,
        violations=tuple(violations),
    )


def extract_moonbit_code_blocks(markdown_text: str) -> list[str]:
    """Extract all fenced ```moonbit / ```mbt code blocks (or unlabeled fences when sole code block)."""
    norm = _normalize_lf(markdown_text)
    explicit: list[str] = []
    unlabeled: list[str] = []
    for m in _FENCED_BLOCK_RE.finditer(norm):
        lang = (m.group("lang") or "").strip().lower()
        body = m.group("body")
        if lang in ("moonbit", "mbt"):
            explicit.append(body.rstrip() + "\n")
        elif lang == "":
            unlabeled.append(body.rstrip() + "\n")
    return explicit if explicit else unlabeled


def signature_preserves_parameter_names(signature: str) -> bool:
    """Verify that a MoonBit function/method signature preserves explicit parameter names
    and is NOT a parameter-erased `.mbti` signature (such as `fn foo(Int, String) -> Int`).
    """
    scrubbed = _strip_comments_and_strings_keep_layout(signature).strip()
    if "fn" not in scrubbed:
        return False

    # Locate the parameter list `(...)` after `fn[...]` and function/method name
    # (including generic receiver types like `Box[T]::unbox` or `Map[K, V]::get`)
    fn_match = re.search(
        r"\bfn(?:\s*\[[^\]]*\])?\s+(?:[A-Z][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?\s*::\s*)?[a-z_][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?\s*\(",
        scrubbed,
    )
    if fn_match is None:
        return False

    open_paren = fn_match.end() - 1
    depth = 0
    close_paren = -1
    for idx in range(open_paren, len(scrubbed)):
        ch = scrubbed[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                close_paren = idx
                break
    if close_paren == -1:
        return False

    inner = scrubbed[open_paren + 1 : close_paren].strip()
    if not inner:
        return True  # Zero-argument function `fn foo() -> T`

    # Split top-level parameters respecting nested `()`, `[]`, `{}`
    params: list[str] = []
    cur: list[str] = []
    d_par = d_brk = d_brc = 0
    for ch in inner:
        if ch == "(":
            d_par += 1
        elif ch == ")" and d_par > 0:
            d_par -= 1
        elif ch == "[":
            d_brk += 1
        elif ch == "]" and d_brk > 0:
            d_brk -= 1
        elif ch == "{":
            d_brc += 1
        elif ch == "}" and d_brc > 0:
            d_brc -= 1
        elif ch == "," and d_par == 0 and d_brk == 0 and d_brc == 0:
            piece = "".join(cur).strip()
            if piece:
                params.append(piece)
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        params.append(tail)

    for p in params:
        if p == "self":
            continue
        # Find top-level `:` separating parameter binder from type annotation
        colon_idx = -1
        dp = db = dc = 0
        for idx, ch in enumerate(p):
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif ch == "{":
                dc += 1
            elif ch == "}" and dc > 0:
                dc -= 1
            elif ch == ":" and dp == 0 and db == 0 and dc == 0:
                colon_idx = idx
                break

        if colon_idx == -1:
            # `.mbti` nameless positional parameter like `Int` or `(Int, Int)` has no top-level `:`
            return False

        binder = p[:colon_idx].strip()
        if not binder:
            return False
        # Strip valid MoonBit parameter modifiers (`mut`, trailing `~` or `?`)
        if binder.startswith("mut "):
            binder = binder[4:].strip()
        binder_clean = binder.rstrip("~?").strip()
        if not binder_clean:
            return False
        # Must begin with lowercase/underscore identifier (or tuple destructuring), never uppercase Type
        if binder_clean[0].isupper():
            return False
        if not (
            re.match(r"^[a-z_][A-Za-z0-9_]*$", binder_clean)
            or (binder_clean.startswith("(") and binder_clean.endswith(")"))
        ):
            return False

    return True


_SIG_CALLEE_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:async\s+)?fn(?:\s*\[[^\]]*\])?\s+"
    r"(?:([A-Z][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*::\s*)?([a-z_][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)


def prune_mbti_for_target(
    mbti_text: str,
    target_name: str,
    *,
    target_signature: str = "",
) -> str:
    """Remove `target_name`'s parameter-erased declaration from `.mbti` text (including
    generic methods like `pub fn[T] Box[T]::unbox(...)` or `pub fn Box::unbox[U](...)`)
    so `.mbti` can safely serve as read-only package interface context without leaking
    erased target signatures.
    """
    norm = _normalize_lf(mbti_text)
    if not norm.strip():
        return ""

    recv_type = ""
    short_name = ""
    if target_signature.strip():
        m_sig = _SIG_CALLEE_RE.search(target_signature)
        if m_sig:
            recv_type = (m_sig.group(1) or "").strip()
            short_name = m_sig.group(2).strip()

    cleaned_target = re.sub(r"^\s*\[[^\]]*\]\s*", "", target_name.strip())
    if not short_name:
        if "::" in cleaned_target:
            raw_recv, raw_m = cleaned_target.split("::", 1)
            recv_type = re.sub(r"\[[^\]]*\]", "", raw_recv).strip()
            short_name = re.sub(r"\[[^\]]*\]", "", raw_m).strip()
        else:
            short_name = re.sub(r"\[[^\]]*\]", "", cleaned_target).strip()

    if not short_name:
        return norm.strip() + "\n"

    escaped_short = re.escape(short_name)
    if recv_type:
        escaped_recv = re.escape(recv_type)
        fn_decl_re = re.compile(
            rf"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn(?:\s*\[[^\]]*\])?\s+"
            rf"{escaped_recv}(?:\s*\[[^\]]*\])?\s*::\s*{escaped_short}(?:\s*\[[^\]]*\])?\s*\("
        )
    else:
        fn_decl_re = re.compile(
            rf"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn(?:\s*\[[^\]]*\])?\s+"
            rf"{escaped_short}(?:\s*\[[^\]]*\])?\s*\("
        )

    lines = norm.splitlines()
    kept: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        if fn_decl_re.match(ln):
            # Skip multiline `.mbti` function signature until parentheses balance
            depth = ln.count("(") - ln.count(")")
            i += 1
            while i < n and depth > 0:
                depth += lines[i].count("(") - lines[i].count(")")
                i += 1
            continue
        kept.append(ln)
        i += 1

    out = "\n".join(kept).strip()
    return (out + "\n") if out else ""


_BUILTIN_MBTI_TYPES: frozenset[str] = frozenset(
    {
        "Int",
        "Int64",
        "UInt",
        "UInt64",
        "Double",
        "Float",
        "Bool",
        "String",
        "Char",
        "Unit",
        "Byte",
        "Bytes",
        "Array",
        "FixedArray",
        "Option",
        "Result",
        "Error",
        "Map",
        "Set",
        "Iter",
        "Show",
        "Eq",
        "Compare",
        "Hash",
        "Default",
        "Some",
        "None",
        "Ok",
        "Err",
        "Self",
    }
)

_MBTI_TYPE_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:extern\s+)?"
    r"(?:struct|enum|suberror|typealias|type|trait)\s+([A-Z][A-Za-z0-9_]*)\b"
)
_MBTI_IMPL_DECL_RE = re.compile(
    r"^\s*impl\b.*?\b([A-Z][A-Za-z0-9_]*)\b(?:\s+for\s+([A-Z][A-Za-z0-9_]*))?"
)
_CONTROL_FLOW_OR_LOCAL_RE = re.compile(
    r"\b(?:if|else|match|for|while|loop|guard|try|catch|raise|let|return)\b"
)


def estimate_sft_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate total token count across all turns of an SFT chat sample (with framing overhead)."""
    total = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        content = str(msg.get("content") or "")
        total += estimate_code_tokens(content) + 4
    return total


def is_multiturn_compiler_repair(
    task_type: str,
    messages: Sequence[Mapping[str, Any]],
) -> bool:
    """Return `True` for multi-turn `compiler_repair` trajectories (`len(messages) >= 5`)."""
    return task_type == "compiler_repair" and len(messages) >= 5


def _parse_mbti_top_level_blocks(mbti_text: str) -> tuple[list[str], list[tuple[str, set[str], set[str], bool]]]:
    """Parse `.mbti` text into `(package_headers, [(block_text, declared_names, ref_types, is_type_decl)])`."""
    headers: list[str] = []
    blocks: list[tuple[str, set[str], set[str], bool]] = []
    lines = _normalize_lf(mbti_text).splitlines()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        stripped = ln.strip()
        if not stripped or stripped.startswith("//"):
            i += 1
            continue
        if stripped.startswith('package "') or stripped.startswith("import "):
            headers.append(ln)
            i += 1
            continue
        block_lines = [ln]
        brc_depth = ln.count("{") - ln.count("}")
        par_depth = ln.count("(") - ln.count(")")
        i += 1
        while i < n and (brc_depth > 0 or par_depth > 0):
            nxt = lines[i]
            block_lines.append(nxt)
            brc_depth += nxt.count("{") - nxt.count("}")
            par_depth += nxt.count("(") - nxt.count(")")
            i += 1
        block_txt = "\n".join(block_lines).strip()
        if not block_txt:
            continue
        first_line = block_lines[0]
        declared: set[str] = set()
        is_type_decl = False
        m_ty = _MBTI_TYPE_DECL_RE.match(first_line)
        if m_ty:
            declared.add(m_ty.group(1))
            is_type_decl = True
        else:
            m_fn = _SIG_CALLEE_RE.match(first_line)
            if m_fn:
                recv = (m_fn.group(1) or "").strip()
                fname = (m_fn.group(2) or "").strip()
                if recv:
                    declared.add(recv)
                if fname:
                    declared.add(fname)
                if recv and fname:
                    declared.add(f"{recv}::{fname}")
            else:
                m_impl = _MBTI_IMPL_DECL_RE.match(first_line)
                if m_impl:
                    if m_impl.group(1):
                        declared.add(m_impl.group(1))
                    if m_impl.group(2):
                        declared.add(m_impl.group(2))
        ref_types = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", block_txt)) - _BUILTIN_MBTI_TYPES
        blocks.append((block_txt, declared, ref_types, is_type_decl))
    return headers, blocks


def trim_mbti_to_referenced_symbols(
    mbti_text: str,
    target_name: str,
    *,
    target_signature: str = "",
    reference_code: str = "",
    max_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
) -> str:
    """Prune target's parameter-erased signature from `.mbti`, retain only symbols referenced by
    `target_signature` + `reference_code` (with 1-hop transitive type dependencies), and bound
    the rendered `.mbti` snippet to `<= max_tokens`.
    """
    pruned = prune_mbti_for_target(mbti_text, target_name, target_signature=target_signature)
    if not pruned.strip() or max_tokens <= 0:
        return ""

    headers, blocks = _parse_mbti_top_level_blocks(pruned)
    if not blocks:
        return ""

    ref_surface = _strip_comments_and_strings_keep_layout(
        f"{target_signature}\n{reference_code}"
    )
    seed_types = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", ref_surface)) - _BUILTIN_MBTI_TYPES
    seed_values = set(re.findall(r"\b[a-z_][A-Za-z0-9_]*\b", ref_surface))
    seed_all = seed_types | seed_values

    selected_indices: set[int] = set()
    transitive_types: set[str] = set()
    for idx, (_blk, declared, ref_types, _is_ty) in enumerate(blocks):
        if declared & seed_all:
            selected_indices.add(idx)
            transitive_types.update(ref_types)

    # 1-hop transitive type closure so referenced structs/enums carry their field/variant types
    for idx, (_blk, declared, _ref_types, is_ty) in enumerate(blocks):
        if idx in selected_indices:
            continue
        if is_ty and (declared & transitive_types):
            selected_indices.add(idx)

    if not selected_indices:
        return ""

    header_prefix = "\n".join(headers).strip()
    kept_blocks: list[str] = []
    for idx in sorted(selected_indices):
        cand_blocks = [*kept_blocks, blocks[idx][0]]
        body = "\n\n".join(cand_blocks)
        rendered = f"{header_prefix}\n\n{body}\n" if header_prefix else f"{body}\n"
        if estimate_code_tokens(rendered) <= max_tokens:
            kept_blocks.append(blocks[idx][0])
        elif not kept_blocks:
            # First referenced declaration alone already exceeds budget; skip `.mbti` cleanly
            return ""
        else:
            break

    if not kept_blocks:
        return ""
    body = "\n\n".join(kept_blocks)
    return f"{header_prefix}\n\n{body}\n" if header_prefix else f"{body}\n"


def is_mechanical_getter_code(
    code: str,
    *,
    max_lines: int = DEFAULT_MECHANICAL_GETTER_MAX_LINES,
) -> bool:
    """Return `True` if `code` is a short (`<= max_lines` non-empty code lines) single-expression
    mechanical getter/accessor with no control flow, loops, error handling, or local bindings.
    """
    norm = _normalize_lf(code)
    code_lines = [
        ln
        for ln in norm.splitlines()
        if ln.strip() and not ln.lstrip().startswith("//")
    ]
    if not code_lines or len(code_lines) > max_lines:
        return False

    scrubbed = _strip_comments_and_strings_keep_layout(norm)
    open_brace = scrubbed.find("{")
    close_brace = scrubbed.rfind("}")
    if open_brace == -1 or close_brace <= open_brace:
        return False

    body_scrubbed = scrubbed[open_brace + 1 : close_brace]
    body_lines = [ln.strip() for ln in body_scrubbed.splitlines() if ln.strip()]
    if len(body_lines) != 1:
        return False
    if _CONTROL_FLOW_OR_LOCAL_RE.search(body_scrubbed):
        return False
    if ";" in body_lines[0]:
        return False
    return True


def is_mechanical_getter_sft_record(
    record: SftRecord | Mapping[str, Any],
    *,
    max_lines: int = DEFAULT_MECHANICAL_GETTER_MAX_LINES,
) -> bool:
    """Return `True` if an SFT `docstring_to_code` record implements a `<= max_lines` mechanical getter."""
    row = record.to_dict() if isinstance(record, SftRecord) else record
    if str(row.get("task_type") or "") != "docstring_to_code":
        return False
    raw_msgs = row.get("messages") or []
    assistant_msgs = [
        str(m.get("content") or "")
        for m in raw_msgs
        if isinstance(m, Mapping) and str(m.get("role") or "") == "assistant"
    ]
    if not assistant_msgs:
        return False
    blocks = extract_moonbit_code_blocks(assistant_msgs[-1])
    if len(blocks) != 1:
        return False
    return is_mechanical_getter_code(blocks[0], max_lines=max_lines)


def downsample_mechanical_getters(
    records: Sequence[SftRecord],
    *,
    max_ratio: float = DEFAULT_MECHANICAL_GETTER_MAX_RATIO,
    max_lines: int = DEFAULT_MECHANICAL_GETTER_MAX_LINES,
    seed: int = 20261202,
) -> tuple[list[SftRecord], dict[str, int]]:
    """Deterministically downsample `<= max_lines` mechanical getters so their share of the
    final SFT dataset never exceeds `max_ratio` (default `<= 15%`).
    """
    if not (0.0 <= max_ratio <= 1.0):
        raise ValueError(f"max_ratio must be in [0.0, 1.0], got {max_ratio}")

    getter_indices: list[int] = []
    non_getter_count = 0
    for idx, rec in enumerate(records):
        if is_mechanical_getter_sft_record(rec, max_lines=max_lines):
            getter_indices.append(idx)
        else:
            non_getter_count += 1

    total_getters = len(getter_indices)
    if total_getters == 0 or max_ratio >= 1.0:
        return list(records), {
            "mechanical_getter_total_before": total_getters,
            "mechanical_getter_kept": total_getters,
            "mechanical_getter_downsampled_count": 0,
        }

    if max_ratio <= 0.0:
        max_keep = 0
    elif non_getter_count == 0:
        max_keep = 1
    else:
        max_keep = int(math.floor((max_ratio / (1.0 - max_ratio)) * non_getter_count + 1e-12))

    if total_getters <= max_keep:
        return list(records), {
            "mechanical_getter_total_before": total_getters,
            "mechanical_getter_kept": total_getters,
            "mechanical_getter_downsampled_count": 0,
        }

    ordered_getter_indices = sorted(
        getter_indices,
        key=lambda i: (records[i].id, records[i].sha256),
    )
    rng = random.Random(seed)
    kept_set = set(rng.sample(ordered_getter_indices, max_keep)) if max_keep > 0 else set()
    getter_set = set(getter_indices)
    filtered = [
        rec for idx, rec in enumerate(records) if idx not in getter_set or idx in kept_set
    ]
    return filtered, {
        "mechanical_getter_total_before": total_getters,
        "mechanical_getter_kept": len(kept_set),
        "mechanical_getter_downsampled_count": total_getters - len(kept_set),
    }


def _find_matching_brace_char_span(text: str, open_brace_idx: int) -> int:
    """Given index of `{` in `text`, return index right after matching `}` (or `-1`)."""
    n = len(text)
    depth = 0
    i = open_brace_idx
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch in "#$" and i + 1 < n and text[i + 1] == "|":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            i += 1
            continue
        if ch == "'":
            i += 1
            while i < n and text[i] != "'" and text[i] != "\n":
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def analyze_source_fallback(filename: str, content: str) -> dict[str, Any]:
    """Pure-Python MoonBit 1.0 top-level declaration & docstring analyzer used when
    `moonrun` / `MbtCoreBridge` is unavailable (e.g., offline mock CI runners).
    """
    norm = _normalize_lf(content)
    lines = norm.split("\n")
    total_lines = len(lines)

    char_to_byte: list[int] = [0]
    acc_b = 0
    for ch in norm:
        acc_b += len(ch.encode("utf-8"))
        char_to_byte.append(acc_b)
    total_bytes = acc_b

    line_start_char: list[int] = []
    c_pos = 0
    for idx, ln in enumerate(lines):
        line_start_char.append(c_pos)
        c_pos += len(ln) + (1 if idx + 1 < total_lines else 0)

    symbols: list[dict[str, Any]] = []
    fim_spans: list[dict[str, Any]] = []

    top_decl_re = re.compile(
        r"^(?P<vis>pub(?:\([^)]*\))?\s+|priv\s+)?(?P<async>async\s+)?"
        r"(?P<kw>fn|struct|enum|suberror|type|trait)\b(?P<rest>.*)$"
    )

    i = 0
    while i < total_lines:
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("//"):
            i += 1
            continue

        # Collect contiguous preceding docstrings and `#attribute` lines
        attr_start_line = i
        while attr_start_line > 0 and lines[attr_start_line - 1].strip().startswith("#"):
            attr_start_line -= 1
        doc_start_line = attr_start_line
        while doc_start_line > 0 and lines[doc_start_line - 1].lstrip().startswith("///"):
            doc_start_line -= 1

        doc_lines: list[str] = []
        for dl in lines[doc_start_line:attr_start_line]:
            t = dl.lstrip()
            if t.startswith("///|"):
                rest_d = t[4:].lstrip(" \t")
                if rest_d:
                    doc_lines.append(rest_d)
            elif t.startswith("///"):
                doc_lines.append(t[3:].lstrip(" "))
        docstring = "\n".join(doc_lines).strip()
        attrs_text = "\n".join(lines[attr_start_line:i])
        is_deprecated = "deprecated" in attrs_text

        m = top_decl_re.match(stripped)
        if m is None:
            i += 1
            continue

        kw = m.group("kw")
        is_pub = bool((m.group("vis") or "").strip().startswith("pub"))
        is_async = bool(m.group("async"))
        decl_char_start = line_start_char[attr_start_line]

        # Find opening `{` of this top-level declaration at top-level paren/bracket depth
        dp = db = 0
        open_brace_char = -1
        scan_c = line_start_char[i]
        while scan_c < len(norm):
            ch = norm[scan_c]
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif ch == "{" and dp == 0 and db == 0:
                open_brace_char = scan_c
                break
            elif ch == "\n" and kw == "type" and dp == 0 and db == 0:
                break
            scan_c += 1

        if open_brace_char == -1:
            end_char = line_start_char[i] + len(lines[i])
            sig = norm[line_start_char[i] : end_char].strip()
            name_m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)", m.group("rest"))
            sym_name = name_m.group(1) if name_m else kw
            symbols.append(
                {
                    "kind": kw,
                    "name": sym_name,
                    "is_pub": is_pub,
                    "is_async": is_async,
                    "has_raise": False,
                    "is_deprecated": is_deprecated,
                    "signature": sig,
                    "docstring": docstring,
                    "start_line": attr_start_line + 1,
                    "end_line": i + 1,
                    "decl_start_byte": char_to_byte[decl_char_start],
                    "decl_end_byte": char_to_byte[end_char],
                    "body_start_byte": -1,
                    "body_end_byte": -1,
                }
            )
            i += 1
            continue

        close_brace_char = _find_matching_brace_char_span(norm, open_brace_char)
        if close_brace_char == -1:
            return {
                "filename": filename,
                "total_bytes": total_bytes,
                "total_lines": total_lines,
                "has_parse_error": True,
                "parse_error_count": 1,
                "lexical_error_count": 0,
                "blocks": [],
                "symbols": symbols,
                "fim_spans": fim_spans,
                "feature_counts": {},
            }

        sig = norm[line_start_char[i] : open_brace_char].strip()
        end_line_idx = norm[:close_brace_char].count("\n")

        if kw == "fn":
            fn_name_m = re.search(
                r"\bfn(?:\s*\[[^\]]*\])?\s+((?:[A-Z][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?\s*::\s*)?[a-z_][A-Za-z0-9_]*)",
                sig,
            )
            full_name = fn_name_m.group(1).replace(" ", "") if fn_name_m else "unknown_fn"
            sym_kind = "method" if "::" in full_name else "fn"
            has_raise = bool(re.search(r"\braise\b", sig)) and not bool(re.search(r"\bnoraise\b", sig))
            body_c0 = open_brace_char + 1
            body_c1 = max(body_c0, close_brace_char - 1)
            bs_b = char_to_byte[body_c0]
            be_b = char_to_byte[body_c1]
            if be_b > bs_b:
                fim_spans.append(
                    {
                        "kind": "fn_body",
                        "name": full_name,
                        "start_byte": bs_b,
                        "end_byte": be_b,
                    }
                )
        else:
            ty_m = re.search(r"\b([A-Z][A-Za-z0-9_]*)", sig)
            full_name = ty_m.group(1) if ty_m else kw
            sym_kind = kw
            has_raise = False
            bs_b = -1
            be_b = -1

        symbols.append(
            {
                "kind": sym_kind,
                "name": full_name,
                "is_pub": is_pub,
                "is_async": is_async,
                "has_raise": has_raise,
                "is_deprecated": is_deprecated,
                "signature": sig,
                "docstring": docstring,
                "start_line": attr_start_line + 1,
                "end_line": end_line_idx + 1,
                "decl_start_byte": char_to_byte[decl_char_start],
                "decl_end_byte": char_to_byte[close_brace_char],
                "body_start_byte": bs_b,
                "body_end_byte": be_b,
            }
        )
        i = end_line_idx + 1

    feature_counts: dict[str, int] = {}
    if has_legacy_bang_call(norm):
        feature_counts["legacy_bang_call"] = 1

    return {
        "filename": filename,
        "total_bytes": total_bytes,
        "total_lines": total_lines,
        "has_parse_error": False,
        "parse_error_count": 0,
        "lexical_error_count": 0,
        "blocks": [],
        "symbols": symbols,
        "fim_spans": fim_spans,
        "feature_counts": feature_counts,
    }


def _batch_analyze_sources(
    files: Sequence[tuple[str, str]],
    *,
    bridge: MbtCoreBridge | None,
) -> list[dict[str, Any]]:
    """Batch-analyze `.mbt` files via `MbtCoreBridge.execute_batch` with pure-Python fallback."""
    if not files:
        return []

    if bridge is not None:
        try:
            reqs = [
                {"id": str(idx), "op": "analyze_source", "filename": rel, "content": txt}
                for idx, (rel, txt) in enumerate(files)
            ]
            resps = bridge.execute_batch(reqs)
            by_id = {str(r.get("id")): r for r in resps}
            out: list[dict[str, Any]] = []
            for idx, (rel, txt) in enumerate(files):
                r = by_id.get(str(idx))
                if r and r.get("ok") and isinstance(r.get("result"), dict):
                    out.append(r["result"])
                else:
                    out.append(analyze_source_fallback(rel, txt))
            return out
        except (FileNotFoundError, RuntimeError):
            pass

    return [analyze_source_fallback(rel, txt) for rel, txt in files]


_parse_moonc_json_diagnostics = parse_moonc_json_diagnostics


def _run_pool_moon_check(
    pool: SnippetSandboxPool,
    impl_code: str,
    *,
    context_code: str = "",
    deny_warn: bool = True,
    run_tests_if_present: bool = False,
) -> tuple[bool, bool, list[CompilerDiagnostic], str]:
    """Run `moon check --frozen --target wasm --output-json` (and optional zero-privilege
    `moon test --wasm-policy` when `impl_code` contains `test` blocks) inside a warm worker.
    """
    has_tests = bool(_TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(impl_code)))
    check_mock = getattr(pool, "check_snippet", None)
    if callable(check_mock):
        mock_res = check_mock(
            impl_code,
            context_code=context_code,
            deny_warn=deny_warn,
            run_tests_if_present=run_tests_if_present,
        )
        if len(mock_res) == 4:
            return mock_res
        ok_m, diags_m, out_m = mock_res
        return bool(ok_m), bool(ok_m and run_tests_if_present and has_tests), diags_m, out_m

    chk: ImplCheckResult = pool.check_impl_only(
        impl_code,
        context_code=context_code,
        deny_warn=deny_warn,
    )
    diags = list(chk.diagnostics)
    combined = chk.raw_output
    if not chk.passed or not (run_tests_if_present and has_tests):
        return chk.passed, False, diags, combined

    wdir = pool._workers.get()
    try:
        pool._clean_worker_sources(wdir)
        if context_code.strip():
            write_text_lf_nobom(wdir / "context.mbt", _normalize_lf(context_code))
        write_text_lf_nobom(wdir / "impl.mbt", _normalize_lf(impl_code))

        outline_count = pool.count_outline_tests(wdir)
        if outline_count <= 0:
            return True, False, diags, combined

        tst = run_bounded_subprocess(
            [
                str(pool.moon_bin),
                "-C",
                str(wdir),
                "test",
                "--frozen",
                "--no-render",
                "--test-failure-json",
                "--target",
                "wasm",
                "--wasm-policy",
                str(pool.wasm_policy_path),
            ],
            timeout_sec=pool.test_timeout_sec,
            memory_limit_mb=pool.memory_limit_mb,
            max_output_bytes=pool.max_output_bytes,
            scrub_sensitive_env=True,
        )
        tst_combined = f"{tst.stdout}\n{tst.stderr}"
        failures = pool._parse_failure_json(tst_combined)
        tests_ok = (
            tst.returncode == 0
            and not tst.timed_out
            and not tst.output_truncated
            and len(failures) == 0
        )
        return True, tests_ok, diags, f"{combined}\n{tst_combined}"
    finally:
        pool._workers.put(wdir)


def _format_with_pool_safe(pool: SnippetSandboxPool | None, code: str) -> str:
    norm = _normalize_lf(code).strip() + "\n"
    if pool is None:
        return norm
    fmt_fn = getattr(pool, "format_code", None)
    if callable(fmt_fn):
        formatted = _normalize_lf(str(fmt_fn(norm))).strip()
        if formatted:
            return formatted + "\n"
    return norm


def _make_sft_record(
    *,
    task_type: SftTaskType,
    provenance: Mapping[str, Any],
    moonc_version: str,
    messages: list[dict[str, str]],
    compile_verified: bool,
    test_verified: bool,
    quality_tier_override: str | None = None,
    id_salt: str = "",
) -> SftRecord:
    canonical_msgs = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    content_sha = sha256_bytes(canonical_msgs)
    id_basis = f"{task_type}:{provenance['repo_cluster_id']}:{provenance['source_repo']}:{id_salt}:{content_sha}".encode(
        "utf-8"
    )
    rec_id = f"sft_{task_type}_{sha256_bytes(id_basis)[:16]}"
    return SftRecord(
        id=rec_id,
        repo_cluster_id=str(provenance["repo_cluster_id"]),
        assigned_stage="sft",
        source_repo=str(provenance["source_repo"]),
        source_version_or_sha=str(provenance["source_version_or_sha"]),
        spdx_license=str(provenance["spdx_license"]),
        moonc_version=moonc_version,
        quality_tier=quality_tier_override or str(provenance["quality_tier"]),
        sha256=content_sha,
        messages=messages,
        task_type=task_type,
        compile_verified=compile_verified,
        test_verified=test_verified,
    )


def _coerce_candidate_files(
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    *,
    bridge: MbtCoreBridge | None = None,
) -> list[CandidateFileInput]:
    if isinstance(files, Path):
        mod_dir = files.resolve()
        # Static pre-build hook safety check before inspecting directory contents
        for cfg_path in iter_project_files(
            mod_dir, filenames=("moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json")
        ):
            cfg_txt = read_text_bom_safe(cfg_path)
            if "pre-build" in cfg_txt or "postadd" in cfg_txt or "moonbit-unstable-prebuild" in cfg_txt:
                raise ValueError(f"Quarantined dangerous build hook in {cfg_path}")
            if bridge is not None and cfg_path.name in ("moon.mod", "moon.mod.json"):
                try:
                    rep = bridge.inspect_mod(cfg_path.name, cfg_txt)
                    if rep.get("has_dangerous_hooks"):
                        raise ValueError(f"Quarantined dangerous module config in {cfg_path}")
                except (FileNotFoundError, RuntimeError):
                    pass
        loaded: list[CandidateFileInput] = []
        for fp in iter_project_files(mod_dir, suffixes=(".mbt", ".mbti")):
            loaded.append(
                CandidateFileInput(
                    rel_path=fp.relative_to(mod_dir).as_posix(),
                    content=read_text_bom_safe(fp),
                )
            )
        return loaded

    if isinstance(files, Mapping):
        return [
            CandidateFileInput(rel_path=str(k).replace("\\", "/"), content=_normalize_lf(str(v)))
            for k, v in sorted(files.items(), key=lambda kv: str(kv[0]))
        ]

    return [
        f
        if isinstance(f, CandidateFileInput)
        else CandidateFileInput(rel_path=str(f["rel_path"]), content=_normalize_lf(str(f["content"])))
        for f in files
    ]


def _is_test_or_deprecated_path(rel_path: str) -> bool:
    fname = rel_path.rsplit("/", 1)[-1].lower()
    return (
        fname.endswith(("_test.mbt", "_wbtest.mbt", "_bench.mbt"))
        or fname in ("test.mbt", "tests.mbt", "deprecated.mbt")
    )


def _promote_private_fn_header(code: str) -> str:
    """Promote top-level private `fn` / `async fn` to `pub fn` / `pub async fn` so single-function
    assistant snippets compile under `moon check --deny-warn` with zero unused-entry warnings.
    """
    return re.sub(
        r"^(\s*)(?:priv\s+)?((?:async\s+)?fn\b)",
        r"\1pub \2",
        code,
        count=1,
        flags=re.MULTILINE,
    )


def _upgrade_context_types_to_pub_all(context_code: str) -> str:
    """Upgrade `pub struct|enum|suberror` in read-only context declarations to `pub(all)` when
    sibling variants/fields are not all constructed by a single extracted target function.
    """
    return re.sub(
        r"(?m)^(\s*)pub\s+(struct|enum|suberror)\b",
        r"\1pub(all) \2",
        context_code,
    )


def _collect_sibling_context_declarations(
    src_bytes: bytes,
    symbols: Sequence[Mapping[str, Any]],
    target_sym: Mapping[str, Any],
    decl_code: str,
) -> str:
    """Extract sibling `struct`/`enum`/`suberror`/`type`/`trait` declarations from the same
    `.mbt` file that are referenced by `decl_code`.
    """
    ident_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", decl_code))
    chunks: list[str] = []
    for sym in symbols:
        if sym is target_sym:
            continue
        kind = str(sym.get("kind") or "")
        if kind not in ("struct", "enum", "suberror", "type", "trait"):
            continue
        ds = int(sym.get("decl_start_byte", -1))
        de = int(sym.get("decl_end_byte", -1))
        if ds < 0 or de <= ds or de > len(src_bytes):
            continue
        raw_sym_decl = src_bytes[ds:de].decode("utf-8", errors="replace").strip()
        sym_idents = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", raw_sym_decl))
        sym_name = str(sym.get("name") or "")
        if sym_name in ident_tokens or bool(sym_idents & ident_tokens):
            if not sym.get("is_pub", False):
                raw_sym_decl = re.sub(
                    r"^(\s*)(?:priv\s+)?(struct|enum|suberror|type|trait)\b",
                    r"\1pub(all) \2",
                    raw_sym_decl,
                    count=1,
                )
            chunks.append(f"///|\n{raw_sym_decl}")
    return ("\n\n".join(chunks) + "\n") if chunks else ""


def _synthesize_structured_spec(
    *,
    name: str,
    signature: str,
    docstring: str,
) -> str:
    doc = docstring.strip()
    if doc:
        return doc
    has_err = "raise" in signature and "noraise" not in signature
    err_clause = " Propagate declared errors with `raise` when preconditions fail." if has_err else ""
    return (
        f"Implement `{name}` matching the exact MoonBit 1.0 signature below.{err_clause}"
    )


def build_docstring_to_code_pairs(
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any],
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    min_docstring_chars: int = 8,
    synthesize_spec_when_undocumented: bool = False,
    promote_private_to_pub: bool = True,
    include_pruned_mbti_context: bool = True,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    max_mbti_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
    always_prune_unreferenced_mbti: bool = False,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline A (`docstring_to_code`): Build zero-warning compiler-verified SFT pairs
    preserving exact `.mbt` positional, labeled, optional, and `raise`/`noraise` signatures.
    """
    provenance = validate_sft_routing_gate(routed_candidate)
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()
    cand_files = _coerce_candidate_files(files, bridge=active_bridge)

    if decontam_index is not None:
        meta_hits = decontam_index.check_metadata_blocklist(
            module_name=provenance["source_repo"],
        )
        if meta_hits:
            return []

    dir_to_mbti: dict[str, str] = {}
    mbt_inputs: list[tuple[str, str]] = []
    for cf in cand_files:
        rel = cf.rel_path.replace("\\", "/")
        low = rel.lower()
        if low.endswith(".mbti"):
            pkg_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
            dir_to_mbti[pkg_dir] = _normalize_lf(cf.content)
        elif low.endswith(".mbt") and not _is_test_or_deprecated_path(rel):
            if decontam_index is not None and decontam_index.audit_code_text(cf.content, rel_path=rel):
                continue
            mbt_inputs.append((rel, _normalize_lf(cf.content)))

    analyses = _batch_analyze_sources(mbt_inputs, bridge=active_bridge)
    records: list[SftRecord] = []
    seen_hashes: set[str] = set()

    for (rel_path, src_text), ana in zip(mbt_inputs, analyses):
        if ana.get("has_parse_error"):
            continue
        src_bytes = src_text.encode("utf-8")
        symbols = list(ana.get("symbols") or [])
        pkg_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
        pkg_mbti = dir_to_mbti.get(pkg_dir, "")

        for sym in symbols:
            kind = str(sym.get("kind") or "")
            if kind not in ("fn", "method"):
                continue
            if sym.get("is_deprecated", False):
                continue
            sym_name = str(sym.get("name") or "")
            if sym_name in ("init", "main", ""):
                continue

            bs = int(sym.get("body_start_byte", -1))
            be = int(sym.get("body_end_byte", -1))
            ds = int(sym.get("decl_start_byte", -1))
            de = int(sym.get("decl_end_byte", -1))
            if bs < 0 or be <= bs or ds < 0 or de <= ds or de > len(src_bytes):
                continue

            body_text = src_bytes[bs:be].decode("utf-8", errors="replace").strip()
            if not body_text or body_text in ("()", "{}"):
                continue

            docstring = str(sym.get("docstring") or "").strip()
            if len(docstring) < min_docstring_chars and not synthesize_spec_when_undocumented:
                continue

            raw_sig = _normalize_lf(str(sym.get("signature") or "")).strip()
            raw_decl = _normalize_lf(src_bytes[ds:de].decode("utf-8", errors="replace")).strip()
            if not raw_sig or not raw_decl:
                continue

            is_pub = bool(sym.get("is_pub", False))
            if not is_pub:
                if not promote_private_to_pub:
                    continue
                target_sig = _promote_private_fn_header(raw_sig)
                target_decl = _promote_private_fn_header(raw_decl)
            else:
                target_sig = raw_sig
                target_decl = raw_decl

            # Enforce CRITICAL PARAMETER-PRESERVATION RULE (never nameless `.mbti` style!)
            if not signature_preserves_parameter_names(target_sig):
                continue

            # Gate 4 check on target signature & implementation BEFORE compilation
            sig_scan = scan_sft_antipatterns(
                f"{target_sig} {{\n  abort(\"stub\")\n}}\n",
                filename=rel_path,
                bridge=active_bridge,
                allow_abort=True,
                check_internal_exposure=True,
            )
            if (
                sig_scan.has_double_option_antipattern
                or sig_scan.has_legacy_bang_call
                or sig_scan.has_internal_type_exposure
            ):
                continue

            assistant_code = _format_with_pool_safe(pool, f"///|\n{target_decl}\n")
            impl_scan = scan_sft_antipatterns(
                assistant_code,
                filename="impl.mbt",
                bridge=active_bridge,
                allow_tests=False,
                allow_abort=False,
                check_internal_exposure=True,
            )
            if not impl_scan.passed:
                continue

            # Re-extract clean formatted header if `moon fmt` wrapped lines, keeping exact parameter names
            context_code = _collect_sibling_context_declarations(src_bytes, symbols, sym, target_decl)
            if context_code:
                ctx_scan = scan_sft_antipatterns(
                    context_code,
                    filename="context.mbt",
                    bridge=active_bridge,
                    allow_tests=False,
                    allow_abort=False,
                )
                if not ctx_scan.passed:
                    continue

            compile_ok, _, _, _ = _run_pool_moon_check(
                pool,
                assistant_code,
                context_code=context_code,
                deny_warn=True,
            )
            if not compile_ok and context_code:
                upgraded_ctx = _upgrade_context_types_to_pub_all(context_code)
                if upgraded_ctx != context_code:
                    compile_ok, _, _, _ = _run_pool_moon_check(
                        pool,
                        assistant_code,
                        context_code=upgraded_ctx,
                        deny_warn=True,
                    )
                    if compile_ok:
                        context_code = upgraded_ctx

            if not compile_ok:
                continue

            spec_text = _synthesize_structured_spec(
                name=sym_name,
                signature=target_sig,
                docstring=docstring,
            )

            base_prompt_sections: list[str] = [
                "### Specification\n" + spec_text,
            ]
            if context_code.strip():
                base_prompt_sections.append(
                    f"### Context Declarations\n```moonbit\n{context_code.strip()}\n```"
                )
            sig_section = f"### Target Signature\n```moonbit\n{target_sig}\n```"
            assistant_content = f"```moonbit\n{assistant_code.strip()}\n```"

            mbti_section = ""
            if include_pruned_mbti_context and pkg_mbti.strip():
                pruned_mbti = prune_mbti_for_target(
                    pkg_mbti,
                    sym_name,
                    target_signature=target_sig,
                )
                if pruned_mbti.strip():
                    full_candidate_user = "\n\n".join(
                        [
                            *base_prompt_sections,
                            f"### Package Interface (.mbti)\n```mbti\n{pruned_mbti.strip()}\n```",
                            sig_section,
                        ]
                    )
                    full_candidate_tokens = estimate_sft_messages_tokens(
                        [
                            {"role": "system", "content": SYSTEM_PROMPT_DOCSTRING_TO_CODE},
                            {"role": "user", "content": full_candidate_user},
                            {"role": "assistant", "content": assistant_content},
                        ]
                    )
                    needs_trim = (
                        always_prune_unreferenced_mbti
                        or estimate_code_tokens(pruned_mbti) > max_mbti_tokens
                        or full_candidate_tokens > max_sft_tokens
                    )
                    if needs_trim:
                        base_tokens = estimate_sft_messages_tokens(
                            [
                                {"role": "system", "content": SYSTEM_PROMPT_DOCSTRING_TO_CODE},
                                {"role": "user", "content": "\n\n".join([*base_prompt_sections, sig_section])},
                                {"role": "assistant", "content": assistant_content},
                            ]
                        )
                        mbti_budget = min(max_mbti_tokens, max(0, max_sft_tokens - base_tokens - 16))
                        trimmed_mbti = trim_mbti_to_referenced_symbols(
                            pkg_mbti,
                            sym_name,
                            target_signature=target_sig,
                            reference_code=f"{context_code}\n{assistant_code}",
                            max_tokens=mbti_budget,
                        )
                        if trimmed_mbti != pruned_mbti and stats is not None:
                            stats["mbti_trimmed_count"] = stats.get("mbti_trimmed_count", 0) + 1
                        if trimmed_mbti.strip():
                            mbti_section = (
                                f"### Package Interface (.mbti)\n```mbti\n{trimmed_mbti.strip()}\n```"
                            )
                    else:
                        mbti_section = (
                            f"### Package Interface (.mbti)\n```mbti\n{pruned_mbti.strip()}\n```"
                        )

            prompt_sections = list(base_prompt_sections)
            if mbti_section:
                prompt_sections.append(mbti_section)
            prompt_sections.append(sig_section)

            user_content = "\n\n".join(prompt_sections)
            prompt_mbt_blocks = extract_moonbit_code_blocks(user_content)
            if any(
                has_legacy_bang_call(blk)
                or has_double_option_antipattern(blk)
                or has_cfg_attribute(blk)
                for blk in prompt_mbt_blocks
            ):
                continue
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_DOCSTRING_TO_CODE},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": assistant_content},
            ]
            if estimate_sft_messages_tokens(messages) > max_sft_tokens:
                if stats is not None:
                    stats["dropped_over_max_tokens_count"] = (
                        stats.get("dropped_over_max_tokens_count", 0) + 1
                    )
                continue
            rec = _make_sft_record(
                task_type="docstring_to_code",
                provenance=provenance,
                moonc_version=active_moonc,
                messages=messages,
                compile_verified=True,
                test_verified=False,
                id_salt=f"{rel_path}:{sym_name}",
            )
            if rec.sha256 not in seen_hashes:
                seen_hashes.add(rec.sha256)
                records.append(rec)

    return records


def _migrate_legacy_snippet_to_1_0(
    raw_code: str,
    *,
    bridge: MbtCoreBridge | None,
) -> tuple[str, bool]:
    """Upgrade pre-1.0 generic function headers `fn foo[T](...)` and assertion macros `assert_eq!(...)`."""
    norm = _normalize_lf(raw_code)
    step1 = _LEGACY_GENERIC_HEADER_RE.sub(r"\1fn\3 \2(", norm)
    changed = step1 != norm

    step2 = step1
    if bridge is not None:
        try:
            mig = bridge.migrate_assertions(step1)
            if mig.get("changed"):
                step2 = str(mig["migrated_source"])
                changed = True
        except (FileNotFoundError, RuntimeError):
            step2_sub = _LEGACY_ASSERT_MACRO_RE.sub(r"\1(", step1)
            if step2_sub != step1:
                step2 = step2_sub
                changed = True
    else:
        step2_sub = _LEGACY_ASSERT_MACRO_RE.sub(r"\1(", step1)
        if step2_sub != step1:
            step2 = step2_sub
            changed = True

    return step2, changed


def inject_llm_hallucination_mutations(clean_code: str) -> list[tuple[str, str]]:
    """Deterministically inject high-frequency LLM MoonBit 1.0 hallucinations:
      1. `missing_raise_in_signature` — omits `raise ErrorType` / `raise` when body `raise`s;
      2. `rust_primitive_type` — uses lowercase Rust primitive types (`i32`, `i64`, `f64`, `bool`);
      3. `legacy_generic_fn_order` — places `[T]` after function name (`fn foo[T](...)`).
    """
    norm = _normalize_lf(clean_code)
    mutations: list[tuple[str, str]] = []

    # 1. Missing `raise` in function signature when body contains `raise ...`
    sig_raise_re = re.compile(
        r"(->\s*[^\n{]+?)\s+raise(?:\s+[A-Za-z0-9_.@\[\]]+)?(\s*\{)"
    )
    if re.search(r"\braise\s+[A-Za-z_]", norm) and sig_raise_re.search(norm):
        mut_no_raise = sig_raise_re.sub(r"\1\2", norm, count=1)
        if mut_no_raise != norm:
            mutations.append((mut_no_raise, "missing_raise_in_signature"))

    # 2. Rust-style lowercase primitive type (`let mut x : i32 = ...` or parameter `: i32`)
    let_mut_untyped_re = re.compile(r"(\blet\s+mut\s+[a-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+\b)")
    if let_mut_untyped_re.search(norm):
        mut_rust_let = let_mut_untyped_re.sub(r"\1 : i32 = \2", norm, count=1)
        if mut_rust_let != norm:
            mutations.append((mut_rust_let, "rust_primitive_type"))
    else:
        for pat, repl in _RUST_PRIMITIVE_SUBS:
            if pat.search(norm):
                mut_rust_ty = pat.sub(repl, norm, count=1)
                if mut_rust_ty != norm:
                    mutations.append((mut_rust_ty, "rust_primitive_type"))
                    break

    # 3. Legacy / Rust-style generic parameter order `fn foo[T](...)` instead of `fn[T] foo(...)`
    if _MODERN_GENERIC_HEADER_RE.search(norm):
        mut_gen = _MODERN_GENERIC_HEADER_RE.sub(r"\1fn \3\2(", norm, count=1)
        if mut_gen != norm:
            mutations.append((mut_gen, "legacy_generic_fn_order"))

    return mutations


_MUTATION_KIND_PRIORITY: dict[str, int] = {
    "return_type_mismatch": 0,
    "param_type_mismatch": 1,
    "missing_mut_modifier": 2,
    "missing_raise_or_try": 3,
    "missing_raise_in_signature": 3,
    "wrong_method_name": 4,
    "wrong_arity_call": 5,
    "non_exhaustive_match": 6,
    "invalid_fn_visibility": 7,
    "rust_primitive_type": 8,
    "legacy_generic_fn_order": 9,
    "legacy_bang_assertion": 10,
    "invalid_return_fat_arrow": 11,
}
_SYNTAX_E3002_MUTATION_KINDS: frozenset[str] = frozenset(
    {"invalid_return_fat_arrow", "legacy_bang_assertion", "legacy_generic_fn_order"}
)

_PY_FALLBACK_TYPE_SWAP: dict[str, str] = {
    "Int": "String",
    "Int64": "String",
    "UInt": "String",
    "Double": "String",
    "Bool": "Int",
    "String": "Int",
    "Char": "Int",
    "Unit": "Int",
}
_PY_FALLBACK_METHOD_SWAP: dict[str, str] = {
    "length": "len",
    "push": "append",
    "is_empty": "empty",
    "to_string": "str",
    "contains": "includes",
    "substring": "slice",
    "iter": "items",
    "get": "at",
    "unwrap_or": "get_or",
}


def _mutate_via_bridge_or_fallback(
    clean_code: str,
    *,
    bridge: MbtCoreBridge | None,
    max_seeds: int = 9,
) -> list[tuple[str, str]]:
    """Collect diverse controlled mutations from `MbtCoreBridge.mutate_error` (with Python fallback)."""
    norm = _normalize_lf(clean_code)
    seen_srcs: set[str] = set()
    out: list[tuple[str, str]] = []

    if bridge is not None:
        try:
            reqs = [
                {"id": str(s), "op": "mutate_error", "content": norm, "seed": s}
                for s in range(max(1, max_seeds))
            ]
            resps = bridge.execute_batch(reqs)
            for r in resps:
                if not r.get("ok"):
                    continue
                res_payload = r.get("result")
                if (
                    isinstance(res_payload, list)
                    and len(res_payload) == 1
                    and isinstance(res_payload[0], Mapping)
                ):
                    res_payload = res_payload[0]
                if isinstance(res_payload, Mapping):
                    msrc = str(res_payload.get("mutated_source") or "")
                    mkind = str(res_payload.get("mutation_kind") or "mbt_core_mutation")
                    if msrc and msrc != norm and msrc not in seen_srcs:
                        seen_srcs.add(msrc)
                        out.append((msrc, mkind))
            return out
        except (FileNotFoundError, RuntimeError):
            pass

    def _add(msrc: str, mkind: str) -> None:
        if msrc and msrc != norm and msrc not in seen_srcs:
            seen_srcs.add(msrc)
            out.append((msrc, mkind))

    # Pure-Python fallback mirroring `mbt_core/mutator/mutator.mbt` semantic priority order
    m_ret = re.search(
        r"(->\s*)(Int64|UInt|Double|String|Bool|Char|Unit|Int)(\s*(?:\{|raise\b|noraise\b|\?))",
        norm,
    )
    if m_ret and m_ret.group(2) in _PY_FALLBACK_TYPE_SWAP:
        bad_ty = _PY_FALLBACK_TYPE_SWAP[m_ret.group(2)]
        _add(
            norm[: m_ret.start(2)] + bad_ty + norm[m_ret.end(2) :],
            "return_type_mismatch",
        )

    m_param = re.search(
        r"(\b[a-z_][A-Za-z0-9_]*[~?]?\s*:\s*)(Int64|UInt|Double|String|Bool|Char|Int)(\s*[,)=])",
        norm,
    )
    if m_param and m_param.group(2) in _PY_FALLBACK_TYPE_SWAP:
        bad_ty = _PY_FALLBACK_TYPE_SWAP[m_param.group(2)]
        _add(
            norm[: m_param.start(2)] + bad_ty + norm[m_param.end(2) :],
            "param_type_mismatch",
        )

    if re.search(r"\blet\s+mut\s+", norm):
        _add(re.sub(r"\blet\s+mut\s+", "let ", norm, count=1), "missing_mut_modifier")

    m_try = re.search(r"\btry[?!]", norm)
    if m_try:
        _add(norm[: m_try.start()] + norm[m_try.end() :], "missing_raise_or_try")

    m_meth = re.search(r"\.([a-z_][A-Za-z0-9_]*)\s*\(", norm)
    if m_meth:
        meth_name = m_meth.group(1)
        bad_meth = _PY_FALLBACK_METHOD_SWAP.get(meth_name, f"{meth_name}_missing")
        _add(
            norm[: m_meth.start(1)] + bad_meth + norm[m_meth.end(1) :],
            "wrong_method_name",
        )

    m_pub_fn = re.search(r"(?m)^(\s*)pub(\s+(?:async\s+)?fn\b)", norm)
    if m_pub_fn:
        _add(
            norm[: m_pub_fn.start()] + m_pub_fn.group(1) + "pub(all)" + m_pub_fn.group(2) + norm[m_pub_fn.end() :],
            "invalid_fn_visibility",
        )

    if re.search(r"\b(assert_eq|inspect)\s*\(", norm):
        _add(re.sub(r"\b(assert_eq|inspect)\s*\(", r"\1!(", norm, count=1), "legacy_bang_assertion")

    if "->" in norm:
        _add(norm.replace("->", "=>", 1), "invalid_return_fat_arrow")

    return out


def _verify_clean_impl_with_readonly_tests(
    *,
    rel_path: str,
    clean_code: str,
    readonly_test_files: Sequence[CandidateFileInput],
    pool: SnippetSandboxPool,
    package_dir: Path | None = None,
    module_runner: ModuleWorkspaceRunner | None = None,
    bridge: MbtCoreBridge | None = None,
) -> bool:
    """Verify `clean_code` against read-only package tests (`*_test.mbt` / `*_wbtest.mbt`)
    without mutating or leaking any test file into the SFT prompt or single-file source list.
    """
    if not readonly_test_files:
        return False

    # Path 1: Full isolated package copy via `ModuleWorkspaceRunner.test_module`
    if package_dir is not None and package_dir.is_dir():
        runner = module_runner
        if runner is None and not callable(getattr(pool, "check_snippet", None)):
            try:
                runner = ModuleWorkspaceRunner(bridge=bridge, timeout_sec=30.0)
            except FileNotFoundError:
                runner = None
        if runner is not None:
            with tempfile.TemporaryDirectory(prefix="mbcorpus_sft_pkgtest_") as tmp_dir:
                copy_dir = Path(tmp_dir) / "mod"
                shutil.copytree(
                    package_dir,
                    copy_dir,
                    ignore=shutil.ignore_patterns("_build", "target", ".git"),
                    dirs_exist_ok=True,
                )
                target_fp = (copy_dir / rel_path).resolve()
                try:
                    target_fp.relative_to(copy_dir.resolve())
                except ValueError:
                    return False
                if _is_test_or_deprecated_path(rel_path):
                    return False
                target_fp.parent.mkdir(parents=True, exist_ok=True)
                write_text_lf_nobom(target_fp, clean_code)
                res = runner.test_module(copy_dir)
                return bool(res.passed and not res.quarantined and res.total_tests >= 1 and res.failed_tests == 0)

    # Path 2: Single-package read-only test verification via `SnippetSandboxPool.verify_submission`
    pkg_dir_rel = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
    same_pkg_wb: list[str] = []
    same_pkg_bb: list[str] = []
    for tf in readonly_test_files:
        trel = tf.rel_path.replace("\\", "/")
        tdir = trel.rsplit("/", 1)[0] if "/" in trel else ""
        if tdir != pkg_dir_rel:
            continue
        tlow = trel.lower()
        if tlow.endswith("_wbtest.mbt"):
            same_pkg_wb.append(_normalize_lf(tf.content))
        elif tlow.endswith("_test.mbt"):
            same_pkg_bb.append(_normalize_lf(tf.content))

    verify_fn = getattr(pool, "verify_submission", None)
    if not callable(verify_fn):
        return False

    for fname, chunks in (("eval_wbtest.mbt", same_pkg_wb), ("eval_test.mbt", same_pkg_bb)):
        if not chunks:
            continue
        combined_tests = "\n\n".join(c.strip() for c in chunks if c.strip()) + "\n"
        if not combined_tests.strip():
            continue
        ev: SnippetEvalResult = verify_fn(
            task_id=f"sft_rotest:{rel_path}:{fname}",
            impl_code=clean_code,
            test_code=combined_tests,
            test_filename=fname,
            enforce_anticheat=True,
            deny_warn=False,
        )
        if ev.anticheat_passed and ev.compile_passed and ev.tests_passed and ev.executed_outline_count >= 1:
            return True

    return False


def _order_balanced_mutation_candidates(
    candidates: Sequence[tuple[str, str]],
    category_counts: Counter[str],
) -> list[tuple[str, str]]:
    """Order mutation candidates to maximize diversity across error categories and deprioritize `[E3002]`."""
    per_kind_seen: dict[str, int] = {}
    ranked: list[tuple[tuple[int, int, int, int], str, str]] = []
    for orig_idx, (m_src, m_kind) in enumerate(candidates):
        dup_rank = per_kind_seen.get(m_kind, 0)
        per_kind_seen[m_kind] = dup_rank + 1
        is_syntax_e3002 = 1 if m_kind in _SYNTAX_E3002_MUTATION_KINDS else 0
        prio = _MUTATION_KIND_PRIORITY.get(m_kind, 50)
        key = (is_syntax_e3002, dup_rank, category_counts.get(m_kind, 0), prio * 100 + orig_idx)
        ranked.append((key, m_src, m_kind))
    ranked.sort(key=lambda item: item[0])
    return [(m_src, m_kind) for _, m_src, m_kind in ranked]


def _build_repair_messages(
    broken_code: str,
    diagnostics: Sequence[CompilerDiagnostic],
    repaired_code: str,
) -> list[dict[str, str]]:
    diag_block = "\n\n".join(d.format_for_prompt() for d in diagnostics[:6])
    user_content = (
        "Fix the following MoonBit code so that it compiles with zero errors and zero warnings "
        "under MoonBit 1.0 (`moon check --deny-warn`).\n\n"
        f"### Broken Code\n```moonbit\n{broken_code.strip()}\n```\n\n"
        f"### Compiler Diagnostics (`moonc`)\n```text\n{diag_block.strip()}\n```"
    )
    assistant_content = f"```moonbit\n{repaired_code.strip()}\n```"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_COMPILER_REPAIR},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]


def build_compiler_repair_pairs(
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any],
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_mutations_per_file: int = 4,
    readonly_test_files: Sequence[CandidateFileInput] | Mapping[str, str] | None = None,
    package_dir: Path | None = None,
    module_runner: ModuleWorkspaceRunner | None = None,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline B (`compiler_repair`): Generate `(broken MoonBit + real moonc diagnostic -> clean 1.0)`
    pairs from both real pre-1.0 migrations and category-balanced AST/hallucination error mutations.

    Test files (`*_test.mbt` / `*_wbtest.mbt` / `*_bench.mbt`) are strictly excluded from the
    single-file source list and may only be supplied via the independent read-only `readonly_test_files`
    field for out-of-band `test_verified=True` verification.
    """
    provenance = validate_sft_routing_gate(routed_candidate)
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()
    cand_files = _coerce_candidate_files(files, bridge=active_bridge)
    ro_tests: list[CandidateFileInput] = (
        _coerce_candidate_files(readonly_test_files, bridge=None)
        if readonly_test_files is not None
        else []
    )

    if decontam_index is not None:
        if decontam_index.check_metadata_blocklist(module_name=provenance["source_repo"]):
            return []

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()
    category_counts: Counter[str] = Counter()

    for cf in cand_files:
        rel = cf.rel_path.replace("\\", "/")
        if not rel.lower().endswith(".mbt") or _is_test_or_deprecated_path(rel):
            continue
        raw_code = _normalize_lf(cf.content)
        if not raw_code.strip():
            continue
        if has_cfg_attribute(raw_code):
            continue
        if decontam_index is not None and decontam_index.audit_code_text(raw_code, rel_path=rel):
            continue

        clean_1_0_code: str | None = None
        clean_1_0_test_verified: bool = False
        has_legacy_syntax = bool(
            _LEGACY_ASSERT_MACRO_RE.search(raw_code) or _LEGACY_GENERIC_HEADER_RE.search(raw_code)
        )

        # Source 1: Real pre-1.0 legacy migration pair (`assert_eq!`, `inspect!`, `fn foo[T](...)`)
        if has_legacy_syntax:
            broken_ok, _, broken_diags, _ = _run_pool_moon_check(pool, raw_code, deny_warn=False)
            err_diags = [d for d in broken_diags if d.level.lower() == "error"] or broken_diags
            if not broken_ok and err_diags and any(d.message for d in err_diags):
                migrated, changed = _migrate_legacy_snippet_to_1_0(raw_code, bridge=active_bridge)
                if changed:
                    repaired = _format_with_pool_safe(pool, migrated)
                    has_tests = bool(
                        _TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(repaired))
                    )
                    scan = scan_sft_antipatterns(
                        repaired,
                        filename="impl.mbt",
                        bridge=active_bridge,
                        allow_tests=has_tests,
                        allow_abort=False,
                    )
                    if scan.passed:
                        rep_ok, rep_tests_ok, _, _ = _run_pool_moon_check(
                            pool,
                            repaired,
                            deny_warn=True,
                            run_tests_if_present=has_tests,
                        )
                        if rep_ok and (not has_tests or rep_tests_ok):
                            clean_1_0_code = repaired
                            clean_1_0_test_verified = bool(has_tests and rep_tests_ok)
                            if not clean_1_0_test_verified and ro_tests:
                                clean_1_0_test_verified = _verify_clean_impl_with_readonly_tests(
                                    rel_path=rel,
                                    clean_code=repaired,
                                    readonly_test_files=ro_tests,
                                    pool=pool,
                                    package_dir=package_dir,
                                    module_runner=module_runner,
                                    bridge=active_bridge,
                                )
                            msgs = _build_repair_messages(raw_code, err_diags, repaired)
                            if estimate_sft_messages_tokens(msgs) <= max_sft_tokens:
                                rec = _make_sft_record(
                                    task_type="compiler_repair",
                                    provenance=provenance,
                                    moonc_version=active_moonc,
                                    messages=msgs,
                                    compile_verified=True,
                                    test_verified=clean_1_0_test_verified,
                                    quality_tier_override="tier2_migrated",
                                    id_salt=f"legacy:{rel}",
                                )
                                if rec.sha256 not in seen_hashes:
                                    seen_hashes.add(rec.sha256)
                                    records.append(rec)
                            elif stats is not None:
                                stats["dropped_over_max_tokens_count"] = (
                                    stats.get("dropped_over_max_tokens_count", 0) + 1
                                )
        else:
            formatted_clean = _format_with_pool_safe(pool, raw_code)
            has_tests = bool(
                _TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(formatted_clean))
            )
            scan = scan_sft_antipatterns(
                formatted_clean,
                filename="impl.mbt",
                bridge=active_bridge,
                allow_tests=has_tests,
                allow_abort=False,
            )
            if scan.passed:
                clean_ok, clean_tests_ok, _, _ = _run_pool_moon_check(
                    pool,
                    formatted_clean,
                    deny_warn=True,
                    run_tests_if_present=has_tests,
                )
                if clean_ok and (not has_tests or clean_tests_ok):
                    clean_1_0_code = formatted_clean
                    clean_1_0_test_verified = bool(has_tests and clean_tests_ok)
                    if not clean_1_0_test_verified and ro_tests:
                        clean_1_0_test_verified = _verify_clean_impl_with_readonly_tests(
                            rel_path=rel,
                            clean_code=formatted_clean,
                            readonly_test_files=ro_tests,
                            pool=pool,
                            package_dir=package_dir,
                            module_runner=module_runner,
                            bridge=active_bridge,
                        )

        if clean_1_0_code is None:
            continue

        # Source 2: Category-balanced error mutations (`MbtCoreBridge.mutate_error` + LLM hallucinations)
        raw_candidates: list[tuple[str, str]] = []
        seen_mut_code: set[str] = set()
        for m_src, m_kind in (
            *_mutate_via_bridge_or_fallback(
                clean_1_0_code,
                bridge=active_bridge,
                max_seeds=max(9, max_mutations_per_file * 2),
            ),
            *inject_llm_hallucination_mutations(clean_1_0_code),
        ):
            if m_src != clean_1_0_code and m_src not in seen_mut_code:
                seen_mut_code.add(m_src)
                raw_candidates.append((m_src, m_kind))

        candidate_mutations = _order_balanced_mutation_candidates(raw_candidates, category_counts)

        emitted_for_file = 0
        for mut_idx, (mut_code, mut_kind) in enumerate(candidate_mutations):
            if emitted_for_file >= max_mutations_per_file:
                break
            if has_double_option_antipattern(mut_code):
                continue
            mut_ok, _, mut_diags, _ = _run_pool_moon_check(pool, mut_code, deny_warn=False)
            err_mut_diags = [d for d in mut_diags if d.level.lower() == "error"] or mut_diags
            if mut_ok or not err_mut_diags or not any(d.message for d in err_mut_diags):
                continue

            msgs = _build_repair_messages(mut_code, err_mut_diags, clean_1_0_code)
            if estimate_sft_messages_tokens(msgs) > max_sft_tokens:
                if stats is not None:
                    stats["dropped_over_max_tokens_count"] = (
                        stats.get("dropped_over_max_tokens_count", 0) + 1
                    )
                continue
            rec = _make_sft_record(
                task_type="compiler_repair",
                provenance=provenance,
                moonc_version=active_moonc,
                messages=msgs,
                compile_verified=True,
                test_verified=clean_1_0_test_verified,
                id_salt=f"mut:{rel}:{mut_kind}:{mut_idx}",
            )
            if rec.sha256 not in seen_hashes:
                seen_hashes.add(rec.sha256)
                records.append(rec)
                category_counts[mut_kind] += 1
                emitted_for_file += 1

    return records


def _split_impl_and_tests_from_single_block(code: str) -> tuple[str, str]:
    """If an LLM returns both `pub fn ...` and `test "..." { ... }` in a single MoonBit block,
    cleanly separate top-level `test` blocks into `test_code` and implementation into `impl_code`.
    """
    norm = _normalize_lf(code)
    m = _TOP_TEST_DECL_RE.search(norm)
    if m is None:
        return norm.strip() + "\n", ""

    # Walk back across any preceding `///` / `///|` docstring belonging to the first `test` block
    split_idx = m.start()
    prefix_lines = norm[:split_idx].splitlines()
    while prefix_lines and prefix_lines[-1].lstrip().startswith("///"):
        prefix_lines.pop()
    impl_part = "\n".join(prefix_lines).strip()
    test_start_line = len(prefix_lines)
    all_lines = norm.splitlines()
    test_part = "\n".join(all_lines[test_start_line:]).strip()
    return (impl_part + "\n" if impl_part else ""), (test_part + "\n" if test_part else "")


def _parse_translation_llm_content(raw_content: str) -> CandidateTranslation:
    """Parse OpenAI-compatible chat completion content (JSON object or fenced MoonBit blocks)."""
    text = _normalize_lf(raw_content).strip()
    if not text:
        return CandidateTranslation(impl_code="", test_code="", explanation="")

    # 1. Try JSON object (direct or inside ```json fence)
    json_candidates = [text]
    for m in _FENCED_BLOCK_RE.finditer(text):
        if (m.group("lang") or "").strip().lower() == "json":
            json_candidates.insert(0, m.group("body").strip())

    for jc in json_candidates:
        if jc.startswith("{") and jc.endswith("}"):
            try:
                obj = json.loads(jc)
                if isinstance(obj, Mapping) and ("impl_code" in obj or "code" in obj):
                    impl_c = str(obj.get("impl_code") or obj.get("code") or "")
                    test_c = str(obj.get("test_code") or obj.get("tests") or "")
                    expl = str(obj.get("explanation") or "")
                    if impl_c and not test_c:
                        impl_c, test_c = _split_impl_and_tests_from_single_block(impl_c)
                    return CandidateTranslation(
                        impl_code=impl_c,
                        test_code=test_c,
                        explanation=expl,
                    )
            except json.JSONDecodeError:
                pass

    # 2. Parse fenced ```moonbit blocks
    blocks = extract_moonbit_code_blocks(text)
    prose = _FENCED_BLOCK_RE.sub("", text).strip()
    if len(blocks) >= 2:
        impl_parts = [b for b in blocks if not _TOP_TEST_DECL_RE.search(b)]
        test_parts = [b for b in blocks if _TOP_TEST_DECL_RE.search(b)]
        if impl_parts and test_parts:
            return CandidateTranslation(
                impl_code="\n\n".join(p.strip() for p in impl_parts) + "\n",
                test_code="\n\n".join(p.strip() for p in test_parts) + "\n",
                explanation=prose,
            )
        return CandidateTranslation(
            impl_code=blocks[0],
            test_code=blocks[1],
            explanation=prose,
        )
    if len(blocks) == 1:
        impl_c, test_c = _split_impl_and_tests_from_single_block(blocks[0])
        return CandidateTranslation(impl_code=impl_c, test_code=test_c, explanation=prose)

    return CandidateTranslation(impl_code=text, test_code="", explanation="")


class OpenAICompatibleTranslator:
    """Concrete `TranslationProvider` backed by `httpx.Client` against any OpenAI-compatible
    `/v1/chat/completions` endpoint (OpenAI, vLLM, SGLang, DeepSeek, Qwen, etc.).
    """

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        timeout_sec: float = 60.0,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.timeout_sec = timeout_sec
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._external_client = client

    def _build_request_messages(self, problem: SynthesizedTranslationSpec) -> list[dict[str, str]]:
        sys_msg = (
            "Translate the provided source code into idiomatic MoonBit 1.0 RC1. "
            "Respond with a JSON object containing keys `impl_code`, `test_code`, and `explanation`. "
            "Rules: (1) Use `pub fn` in `impl_code` with explicit parameter names; "
            "(2) NEVER use pre-1.0 `assert_eq!(...)` or `inspect!(...)` bang calls — use `assert_eq(...)` / `inspect(...)`; "
            "(3) NEVER write double-Option parameters like `x? : Int?` or `x? : Option[Int]` — write `x? : Int`; "
            "(4) Put all `test \"...\" { ... }` blocks strictly inside `test_code`, never inside `impl_code`."
        )
        parts: list[str] = []
        if problem.problem_description.strip():
            parts.append(f"### Problem Description\n{problem.problem_description.strip()}")
        parts.append(
            f"### Source Code ({problem.source_language})\n"
            f"```{problem.source_language.lower()}\n{problem.source_code.strip()}\n```"
        )
        if problem.target_signature_hint.strip():
            parts.append(
                f"### Required MoonBit 1.0 Signature\n```moonbit\n{problem.target_signature_hint.strip()}\n```"
            )
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    def translate(self, problem: SynthesizedTranslationSpec) -> CandidateTranslation:
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._build_request_messages(problem),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        if self._external_client is not None:
            resp = self._external_client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        else:
            with httpx.Client(timeout=self.timeout_sec, follow_redirects=True) as http_client:
                resp = http_client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAICompatibleTranslator received empty choices for {problem.spec_id!r}")
        msg = choices[0].get("message") or {}
        content = str(msg.get("content") or "")
        return _parse_translation_llm_content(content)


def _sanitize_explanation_prose(explanation: str) -> str:
    """Strip any stray fenced code blocks from explanation prose so only the verified
    `impl_code` block appears as a fenced MoonBit block in the assistant response.
    """
    cleaned = _FENCED_BLOCK_RE.sub("", _normalize_lf(explanation)).strip()
    return cleaned


def build_verified_translation_pairs(
    specs: Sequence[SynthesizedTranslationSpec],
    provider: TranslationProvider,
    *,
    pool: SnippetSandboxPool,
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any] | None = None,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_attempts_per_spec: int = 1,
) -> list[SftRecord]:
    """Pipeline C (`verified_translation`): Translate cross-language specs via `provider` and
    strictly gate admission on HoldoutDecontamIndex, Gate 4 antipattern checks, zero-warning
    `moon check --deny-warn`, and zero-privilege `moon test --wasm-policy` execution.
    """
    base_prov = validate_sft_routing_gate(routed_candidate) if routed_candidate is not None else None
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()

    for spec in specs:
        spec_prov = base_prov or validate_sft_routing_gate(
            {
                "candidate_id": spec.spec_id,
                "repo_cluster_id": spec.repo_cluster_id,
                "module_or_repo": spec.source_repo,
                "version_or_sha": spec.source_version_or_sha,
                "spdx_license": spec.spdx_license,
                "license_status": spec.license_status,
                "assigned_cluster": spec.assigned_cluster,
                "allowed_stages": list(spec.allowed_stages),
                "quality_tier": spec.quality_tier,
            }
        )

        if spec.target_signature_hint.strip():
            if has_double_option_antipattern(spec.target_signature_hint) or has_legacy_bang_call(
                spec.target_signature_hint
            ):
                continue

        if decontam_index is not None:
            if decontam_index.audit_code_text(spec.source_code, rel_path=f"{spec.spec_id}.mbt"):
                continue

        attempts = max(1, max_attempts_per_spec)
        for attempt_idx in range(attempts):
            cand = provider.translate(spec)
            raw_impl = _normalize_lf(cand.impl_code).strip()
            raw_cand_tests = _normalize_lf(cand.test_code).strip()
            ref_tests = _normalize_lf(spec.reference_test_code).strip()

            if ref_tests and raw_cand_tests:
                combined_tests = f"{ref_tests}\n\n{raw_cand_tests}\n"
            elif ref_tests:
                combined_tests = f"{ref_tests}\n"
            else:
                combined_tests = f"{raw_cand_tests}\n" if raw_cand_tests else ""

            if not raw_impl or not combined_tests.strip():
                continue

            if decontam_index is not None:
                if decontam_index.audit_code_text(raw_impl, rel_path="impl.mbt"):
                    continue
                if decontam_index.audit_code_text(combined_tests, rel_path="eval_wbtest.mbt"):
                    continue

            fmt_impl = _format_with_pool_safe(pool, raw_impl)
            fmt_tests = _format_with_pool_safe(pool, combined_tests)

            impl_scan = scan_sft_antipatterns(
                fmt_impl,
                filename="impl.mbt",
                bridge=active_bridge,
                allow_tests=False,
                allow_abort=False,
                check_internal_exposure=True,
            )
            if not impl_scan.passed:
                continue

            test_scan = scan_sft_antipatterns(
                fmt_tests,
                filename="eval_wbtest.mbt",
                bridge=active_bridge,
                allow_tests=True,
                allow_abort=True,
            )
            if test_scan.has_double_option_antipattern or test_scan.has_legacy_bang_call or test_scan.has_parse_error:
                continue

            test_fname = "eval_wbtest.mbt" if spec.whitebox_tests else "eval_test.mbt"
            ev: SnippetEvalResult = pool.verify_submission(
                task_id=f"{spec.spec_id}_{attempt_idx}",
                impl_code=fmt_impl,
                test_code=fmt_tests,
                test_filename=test_fname,
                enforce_anticheat=True,
                deny_warn=True,
            )
            if not (
                ev.anticheat_passed
                and ev.compile_passed
                and ev.tests_passed
                and ev.executed_outline_count >= 1
            ):
                continue

            user_parts: list[str] = [
                f"Translate the following {spec.source_language} code into idiomatic, zero-warning MoonBit 1.0."
            ]
            if spec.problem_description.strip():
                user_parts.append(f"### Problem Description\n{spec.problem_description.strip()}")
            user_parts.append(
                f"### Source Code ({spec.source_language})\n"
                f"```{spec.source_language.lower()}\n{spec.source_code.strip()}\n```"
            )
            if spec.target_signature_hint.strip():
                user_parts.append(
                    f"### Target Signature\n```moonbit\n{spec.target_signature_hint.strip()}\n```"
                )

            clean_expl = _sanitize_explanation_prose(cand.explanation)
            if clean_expl:
                assistant_content = f"{clean_expl}\n\n```moonbit\n{fmt_impl.strip()}\n```"
            else:
                assistant_content = f"```moonbit\n{fmt_impl.strip()}\n```"

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_VERIFIED_TRANSLATION},
                {"role": "user", "content": "\n\n".join(user_parts)},
                {"role": "assistant", "content": assistant_content},
            ]
            rec = _make_sft_record(
                task_type="verified_translation",
                provenance=spec_prov,
                moonc_version=active_moonc,
                messages=messages,
                compile_verified=True,
                test_verified=True,
                id_salt=spec.spec_id,
            )
            if rec.sha256 not in seen_hashes:
                seen_hashes.add(rec.sha256)
                records.append(rec)
            break

    return records


def verify_sft_records(
    records: Sequence[SftRecord | Mapping[str, Any]],
    pool: SnippetSandboxPool,
    *,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Audit every admitted SFT record:
      1. Schema & provenance completeness (`assigned_stage == "sft"`, `compile_verified == True`,
         `verified_translation -> test_verified == True`),
      2. Zero `a? : T?` / `a? : Option[T]` double-Option antipatterns in prompt signatures AND
         assistant code blocks,
      3. Zero pre-1.0 `f!(...)` bang calls across all assistant MoonBit blocks, and
      4. 100% zero-warning compilation (`moon check --frozen --target wasm --deny-warn`) of
         every fenced ```moonbit block in assistant messages.

    Raises `AssertionError` immediately on any violation.
    """
    active_bridge = getattr(pool, "bridge", None)
    required_keys = {f.name for f in SFT_PERMISSIVE_ARROW_SCHEMA}
    task_counts: dict[str, int] = {
        "docstring_to_code": 0,
        "compiler_repair": 0,
        "verified_translation": 0,
    }

    def _verify_one(idx_item: tuple[int, SftRecord | Mapping[str, Any]]) -> tuple[str, int]:
        idx, item = idx_item
        row = item.to_dict() if isinstance(item, SftRecord) else dict(item)
        missing = required_keys - set(row.keys())
        if missing:
            raise AssertionError(f"Record #{idx} missing required SFT schema keys: {sorted(missing)}")

        rec_id = str(row["id"])
        task_type = str(row["task_type"])
        if row["assigned_stage"] != "sft":
            raise AssertionError(f"Record {rec_id} has invalid assigned_stage={row['assigned_stage']!r}")
        if task_type not in task_counts:
            raise AssertionError(f"Record {rec_id} has unknown task_type={task_type!r}")
        if row["compile_verified"] is not True:
            raise AssertionError(f"Record {rec_id} does not have compile_verified=True")
        if task_type == "verified_translation" and row["test_verified"] is not True:
            raise AssertionError(f"verified_translation record {rec_id} does not have test_verified=True")
        if "CC-BY-SA" in str(row["spdx_license"]).upper():
            raise AssertionError(f"Record {rec_id} leaked ShareAlike license {row['spdx_license']!r}")

        raw_msgs = row["messages"]
        if hasattr(raw_msgs, "tolist") and not isinstance(raw_msgs, (str, bytes, Mapping)):
            msgs = [dict(m) if isinstance(m, Mapping) else m for m in raw_msgs.tolist()]
        elif isinstance(raw_msgs, Iterable) and not isinstance(raw_msgs, (str, bytes, Mapping)):
            msgs = [dict(m) if isinstance(m, Mapping) else m for m in raw_msgs]
        else:
            msgs = []
        if len(msgs) < 2:
            raise AssertionError(f"Record {rec_id} must contain at least user and assistant messages")

        user_texts = [str(m.get("content") or "") for m in msgs if m.get("role") == "user"]
        assistant_texts = [str(m.get("content") or "") for m in msgs if m.get("role") == "assistant"]
        if not user_texts or not assistant_texts:
            raise AssertionError(f"Record {rec_id} missing user or assistant role content")

        multiturn_repair = is_multiturn_compiler_repair(task_type, msgs)
        if multiturn_repair and str(msgs[-1].get("role") or "") != "assistant":
            raise AssertionError(
                f"Multi-turn compiler_repair record {rec_id} must end with an assistant turn"
            )

        combined_user = "\n".join(user_texts)
        primary_user = user_texts[0] if multiturn_repair else combined_user
        context_match = _CONTEXT_SECTION_RE.search(primary_user)
        context_code = context_match.group(1) if context_match else ""

        sig_match = _TARGET_SIG_SECTION_RE.search(primary_user)
        if sig_match:
            sig_txt = sig_match.group(1)
            if has_double_option_antipattern(sig_txt):
                raise AssertionError(
                    f"Record {rec_id} prompt Target Signature contains double-Option antipattern: {sig_txt!r}"
                )
            if has_legacy_bang_call(sig_txt):
                raise AssertionError(
                    f"Record {rec_id} prompt Target Signature contains legacy bang syntax: {sig_txt!r}"
                )
            if has_cfg_attribute(sig_txt):
                raise AssertionError(
                    f"Record {rec_id} prompt Target Signature contains forbidden #cfg attribute: {sig_txt!r}"
                )
            if task_type == "docstring_to_code" and not signature_preserves_parameter_names(sig_txt):
                raise AssertionError(
                    f"Record {rec_id} prompt Target Signature erased parameter names: {sig_txt!r}"
                )

        if context_code:
            if (
                has_double_option_antipattern(context_code)
                or has_legacy_bang_call(context_code)
                or has_cfg_attribute(context_code)
            ):
                raise AssertionError(f"Record {rec_id} Context Declarations contain banned syntax")

        for u_blk in extract_moonbit_code_blocks(combined_user):
            if has_cfg_attribute(u_blk):
                raise AssertionError(
                    f"Record {rec_id} user prompt MoonBit block contains forbidden #cfg attribute"
                )

        # For multi-turn `compiler_repair` (`len(messages) >= 5`), intermediate assistant turns
        # intentionally carry real compiler errors; only the final assistant turn (`messages[-1]`)
        # is verified for zero-warning compilation, Gate 4 antipatterns, and test alignment.
        checked_assistant_texts = [str(msgs[-1].get("content") or "")] if multiturn_repair else assistant_texts
        if multiturn_repair:
            for prev_atxt in assistant_texts[:-1]:
                for prev_blk in extract_moonbit_code_blocks(prev_atxt):
                    if has_cfg_attribute(prev_blk):
                        raise AssertionError(
                            f"Record {rec_id} intermediate assistant block contains forbidden #cfg attribute"
                        )

        assistant_blocks: list[str] = []
        for atxt in checked_assistant_texts:
            assistant_blocks.extend(extract_moonbit_code_blocks(atxt))
        if not assistant_blocks:
            raise AssertionError(f"Record {rec_id} assistant message contains 0 fenced MoonBit blocks")

        allow_tests_in_block = task_type == "compiler_repair"
        for b_idx, code_block in enumerate(assistant_blocks):
            scan = scan_sft_antipatterns(
                code_block,
                filename="impl.mbt",
                bridge=active_bridge,
                allow_tests=allow_tests_in_block,
                allow_abort=False,
            )
            if scan.has_double_option_antipattern:
                raise AssertionError(
                    f"Record {rec_id} block #{b_idx} contains double-Option antipattern (`a? : T?`)"
                )
            if scan.has_legacy_bang_call:
                raise AssertionError(
                    f"Record {rec_id} block #{b_idx} contains legacy bang call (`f!(...)`)"
                )
            if not scan.passed:
                raise AssertionError(
                    f"Record {rec_id} block #{b_idx} failed Gate 4 scan: {list(scan.violations)}"
                )

            block_has_tests = bool(
                _TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(code_block))
            )
            if block_has_tests and row["test_verified"] is not True:
                raise AssertionError(
                    f"Test-bearing SFT record {rec_id} block #{b_idx} must have test_verified=True"
                )

            ok, tests_ok, diags, raw_out = _run_pool_moon_check(
                pool,
                code_block,
                context_code=context_code,
                deny_warn=True,
                run_tests_if_present=block_has_tests,
            )
            if not ok:
                diag_summary = "; ".join(d.format_for_prompt() for d in diags) or raw_out.strip()
                raise AssertionError(
                    f"Record {rec_id} block #{b_idx} failed zero-warning `moon check --deny-warn`: {diag_summary}"
                )
            if block_has_tests and not tests_ok:
                raise AssertionError(
                    f"Test-bearing SFT record {rec_id} block #{b_idx} failed `moon test`: {raw_out.strip()}"
                )

        return task_type, len(assistant_blocks)

    total_blocks = 0
    indexed_records = list(enumerate(records))
    if max_workers > 1 and len(indexed_records) >= 8:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(indexed_records))) as ex:
            for t_type, n_blocks in ex.map(_verify_one, indexed_records):
                task_counts[t_type] += 1
                total_blocks += n_blocks
    else:
        for pair in indexed_records:
            t_type, n_blocks = _verify_one(pair)
            task_counts[t_type] += 1
            total_blocks += n_blocks

    return {
        "total_records": len(records),
        "verified_records": len(records),
        "total_code_blocks": total_blocks,
        "zero_warning_compile_rate": 1.0 if records else 1.0,
        "legacy_bang_count": 0,
        "double_option_count": 0,
        "task_type_counts": task_counts,
    }


def records_to_arrow_table(records: Sequence[SftRecord | Mapping[str, Any]]) -> pa.Table:
    """Convert `SftRecord` items into a strictly typed `pyarrow.Table` matching `SFT_PERMISSIVE_ARROW_SCHEMA`."""
    if not records:
        empty_cols = {
            f.name: pa.array([], type=f.type) for f in SFT_PERMISSIVE_ARROW_SCHEMA
        }
        return pa.Table.from_pydict(empty_cols, schema=SFT_PERMISSIVE_ARROW_SCHEMA)
    rows = [r.to_dict() if isinstance(r, SftRecord) else dict(r) for r in records]
    return pa.Table.from_pylist(rows, schema=SFT_PERMISSIVE_ARROW_SCHEMA)


def write_sft_parquet(
    records: Sequence[SftRecord | Mapping[str, Any]],
    output_path: Path,
) -> Path:
    """Write `sft_permissive` records to a Zstd-compressed Parquet file."""
    out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    table = records_to_arrow_table(records)
    pq.write_table(table, out, compression="zstd")
    return out


def build_sft_dataset(
    candidates: Sequence[SftCandidateInput],
    *,
    pool: SnippetSandboxPool,
    translation_specs: Sequence[SynthesizedTranslationSpec] = (),
    translation_provider: TranslationProvider | None = None,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    parquet_output_path: Path | None = None,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    max_mbti_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
    max_mechanical_getter_ratio: float = DEFAULT_MECHANICAL_GETTER_MAX_RATIO,
    mechanical_getter_max_lines: int = DEFAULT_MECHANICAL_GETTER_MAX_LINES,
    seed: int = 20261202,
    stats_out: dict[str, int] | None = None,
) -> list[SftRecord]:
    """End-to-end Stage 4 orchestrator combining `docstring_to_code`, `compiler_repair`,
    and optional `verified_translation`, followed by mechanical getter ratio capping,
    `verify_sft_records`, and Zstd Parquet export.
    """
    active_moonc = moonc_version or detect_moonc_version()
    all_records: list[SftRecord] = []
    seen_sha: set[str] = set()
    hygiene_stats: dict[str, int] = {
        "mbti_trimmed_count": 0,
        "dropped_over_max_tokens_count": 0,
    }

    for item in candidates:
        doc_recs = build_docstring_to_code_pairs(
            item.routing,
            item.files,
            pool=pool,
            bridge=bridge,
            decontam_index=decontam_index,
            moonc_version=active_moonc,
            max_sft_tokens=max_sft_tokens,
            max_mbti_tokens=max_mbti_tokens,
            stats=hygiene_stats,
        )
        rep_recs = build_compiler_repair_pairs(
            item.routing,
            item.files,
            pool=pool,
            bridge=bridge,
            decontam_index=decontam_index,
            moonc_version=active_moonc,
            max_sft_tokens=max_sft_tokens,
            stats=hygiene_stats,
        )
        for r in (*doc_recs, *rep_recs):
            if r.sha256 not in seen_sha:
                seen_sha.add(r.sha256)
                all_records.append(r)

    if translation_specs and translation_provider is not None:
        trans_recs = build_verified_translation_pairs(
            translation_specs,
            translation_provider,
            pool=pool,
            bridge=bridge,
            decontam_index=decontam_index,
            moonc_version=active_moonc,
        )
        for r in trans_recs:
            if r.sha256 not in seen_sha:
                seen_sha.add(r.sha256)
                all_records.append(r)

    all_records, getter_stats = downsample_mechanical_getters(
        all_records,
        max_ratio=max_mechanical_getter_ratio,
        max_lines=mechanical_getter_max_lines,
        seed=seed,
    )
    hygiene_stats.update(getter_stats)
    if stats_out is not None:
        stats_out.update(hygiene_stats)

    summary = verify_sft_records(all_records, pool)

    if parquet_output_path is not None:
        out_pq = write_sft_parquet(all_records, parquet_output_path)
        manifest = {
            "stage": "sft",
            "moonc_version": active_moonc,
            "total_records": summary["total_records"],
            "total_code_blocks": summary["total_code_blocks"],
            "zero_warning_compile_rate": summary["zero_warning_compile_rate"],
            "task_type_counts": summary["task_type_counts"],
            "sft_hygiene_stats": dict(hygiene_stats),
            "repo_cluster_ids": sorted({r.repo_cluster_id for r in all_records}),
        }
        write_text_lf_nobom(
            out_pq.parent / "sft_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        )

    return all_records
