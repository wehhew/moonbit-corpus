"""Stage 4 SFT dataset builder (`sft_permissive`) for MoonBit 1.0.

Implements seven compiler- and test-verified Supervised Fine-Tuning pipelines gated by
strict repository-cluster isolation (`cpt_cluster` only, disjoint from `rl_exclusive_clusters`)
and permissive license checks:
  1. `docstring_to_code` — Parameter-preserving `.mbt` source signatures + docstrings
     (with optional same-package sibling type context & target-pruned `.mbti` context) ->
     zero-warning MoonBit 1.0 implementations (`moon check --deny-warn`).
  2. `compiler_repair` — Real pre-1.0 migration failures (`assert_eq!`, `inspect!`,
     `fn foo[T](...)`) and controlled error mutations (`MbtCoreBridge.mutate_error` +
     LLM hallucination mutators such as missing `raise`, Rust primitive types `i32`, and
     legacy generic order) paired with real `moonc --output-json` diagnostics -> repaired
     zero-warning MoonBit 1.0 code.
  3. `verified_translation` — Pluggable `TranslationProvider` protocol + concrete
     `OpenAICompatibleTranslator` (`httpx.Client`), HoldoutDecontamIndex screening,
     Gate 4 antipattern guard, and mandatory zero-privilege `SnippetSandboxPool` unit-test
     gating (`test_verified=True`).
  4. `code_to_test` — Real package implementations paired with isolated `*_test.mbt` /
     `*_wbtest.mbt` snapshot tests under zero-warning compile and zero-privilege Wasm test
     execution (`test_verified=True`).
  5. `semantic_bugfix` — Two-sided oracle semantic bug-fix pairs strictly from `cpt_cluster`
     via `MbtCoreBridge.mutate_logic_bug` (buggy code compiles & fails tests; reference
     compiles zero-warning & passes tests, `test_verified=True`).
  6. `mbti_to_impl` — `.mbti` package interface-driven implementation pairs (canonical
     parameter-erased `.mbti` inside ```` ```mbti ```` fence -> parameter-named,
     zero-warning MoonBit 1.0 `.mbt` implementation).
  7. `config_migration` — Legacy `moon.mod.json` / `moon.pkg.json` (including JSONC) ->
     zero-warning MoonBit 1.0 `moon.mod` / `moon.pkg` DSL migration pairs verified via
     `config_guard` + `moonbitlang/moon_config` + `moon check --deny-warn`.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
from typing import Any, Iterable, Literal, Mapping, Protocol, Sequence, runtime_checkable

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from mbcorpus._resources import get_config_path
from mbcorpus.builders.cpt_builder import estimate_code_tokens
from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import (
    MbtCoreBridge,
    detect_live_moonc_version,
)
from mbcorpus.quality.decontaminate import CandidateFileInput, HoldoutDecontamIndex
from mbcorpus.quality.heuristics import _extract_snapshot_literals_in_test_body
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.config_migrator import (
    has_dangerous_config_hooks,
    load_json_lenient,
    migrate_moon_mod_json_text,
    migrate_moon_pkg_json_text,
    parse_supported_targets_expr,
)
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.snippet_pool import (
    CompilerDiagnostic,
    ImplCheckResult,
    SnippetEvalResult,
    SnippetSandboxPool,
    parse_moonc_json_diagnostics,
)
from mbcorpus.toolchain.syntax_upgrader import (
    MOONBIT_1_0_BUILTIN_TYPES,
    MOONBIT_1_0_KEYWORDS,
)
from mbcorpus.toolchain.win_job import run_bounded_subprocess

VALID_SFT_TASK_TYPES: tuple[str, ...] = (
    "docstring_to_code",
    "compiler_repair",
    "verified_translation",
    "code_to_test",
    "semantic_bugfix",
    "mbti_to_impl",
    "config_migration",
)
TEST_VERIFIED_REQUIRED_SFT_TASK_TYPES: tuple[str, ...] = (
    "verified_translation",
    "code_to_test",
    "semantic_bugfix",
)
SftTaskType = Literal[
    "docstring_to_code",
    "compiler_repair",
    "verified_translation",
    "code_to_test",
    "semantic_bugfix",
    "mbti_to_impl",
    "config_migration",
]

DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")
DEFAULT_MAX_SFT_TOKENS: int = 4096
DEFAULT_MAX_MBTI_TOKENS: int = 512
DEFAULT_MAX_CONTEXT_TOKENS: int = 768
DEFAULT_MAX_SNAPSHOT_BYTES: int = 1024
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

SYSTEM_PROMPT_CODE_TO_TEST: str = (
    "You are an expert MoonBit 1.0 testing engineer. Write concise, idiomatic MoonBit 1.0 "
    "`test \"...\" { ... }` unit tests (using `assert_eq` / `inspect` without legacy `!`) "
    "that compile with zero warnings and pass against the given implementation."
)

SYSTEM_PROMPT_SEMANTIC_BUGFIX: str = (
    "You are an expert MoonBit 1.0 debugging engineer. Identify and fix the semantic logic "
    "bug in code that compiles cleanly but fails unit tests, returning zero-warning MoonBit 1.0 "
    "code that preserves the intended contract and passes all tests."
)

SYSTEM_PROMPT_MBTI_TO_IMPL: str = (
    "You are an expert MoonBit 1.0 software engineer. Given a MoonBit `.mbti` package interface "
    "declaration, write the clean, idiomatic MoonBit 1.0 `.mbt` implementation with explicit "
    "descriptive parameter names so that it satisfies the interface and compiles with zero warnings "
    "under `moon check --deny-warn`."
)

SYSTEM_PROMPT_CONFIG_MIGRATION: str = (
    "You are an expert MoonBit 1.0 build configuration engineer. Migrate legacy JSON/JSONC "
    "`moon.mod.json` or `moon.pkg.json` configuration files to modern, zero-warning MoonBit 1.0 "
    "`moon.mod` or `moon.pkg` DSL syntax without dropping any configuration fields."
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

_KEYWORDS_NOT_BANG_CALL: frozenset[str] = MOONBIT_1_0_KEYWORDS | frozenset({"or", "not"})

_LEGACY_BANG_CALL_RE = re.compile(r"\b([a-z_][A-Za-z0-9_]*)[!?]\s*\(")
_LEGACY_ASSERT_MACRO_RE = re.compile(
    r"\b(assert_eq|assert_not_eq|assert_ne|assert_true|assert_false|inspect|json_inspect|debug_inspect|fail)!\s*\("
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
    r"(?:\b(?:abort|panic)\s*[!(]"
    r"|(?:\.\s*todo|\btodo)\s*[!(]"
    r"|@[A-Za-z0-9_/-]+\s*\.\s*todo\b"
    r"|(?<!\.)\.\.\.(?!\.)"
    r"|\bdeclare\s+(?:pub(?:\([^)]*\))?\s+)?(?:fn|let|const|impl)\b"
    r"|\|>\s*(?:@[A-Za-z0-9_/-]+\.)?(?:abort|panic|todo)\b"
    r"|(?<![.\w])(?:@[A-Za-z0-9_/-]+\.)?(?:abort|panic)\b(?!\s*[:~=]))"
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
    (re.compile(r"(:\s*)Int32\b"), r"\1i32"),
    (re.compile(r"(:\s*)UInt32\b"), r"\1u32"),
    (re.compile(r"(:\s*)Int16\b"), r"\1i16"),
    (re.compile(r"(:\s*)UInt16\b"), r"\1u16"),
    (re.compile(r"(:\s*)Int8\b"), r"\1i8"),
    (re.compile(r"(:\s*)UInt8\b"), r"\1u8"),
    (re.compile(r"(:\s*)Byte\b"), r"\1u8"),
    (re.compile(r"(:\s*)Int\b"), r"\1i32"),
    (re.compile(r"(:\s*)UInt\b"), r"\1u32"),
    (re.compile(r"(:\s*)Float64\b"), r"\1f64"),
    (re.compile(r"(:\s*)Double\b"), r"\1f64"),
    (re.compile(r"(:\s*)Float32\b"), r"\1f32"),
    (re.compile(r"(:\s*)Float\b"), r"\1f32"),
    (re.compile(r"(:\s*)Bool\b"), r"\1bool"),
    (re.compile(r"(->\s*)Int64\b"), r"\1i64"),
    (re.compile(r"(->\s*)UInt64\b"), r"\1u64"),
    (re.compile(r"(->\s*)Int32\b"), r"\1i32"),
    (re.compile(r"(->\s*)UInt32\b"), r"\1u32"),
    (re.compile(r"(->\s*)Int16\b"), r"\1i16"),
    (re.compile(r"(->\s*)UInt16\b"), r"\1u16"),
    (re.compile(r"(->\s*)Int8\b"), r"\1i8"),
    (re.compile(r"(->\s*)UInt8\b"), r"\1u8"),
    (re.compile(r"(->\s*)Byte\b"), r"\1u8"),
    (re.compile(r"(->\s*)Float64\b"), r"\1f64"),
    (re.compile(r"(->\s*)Double\b"), r"\1f64"),
    (re.compile(r"(->\s*)Float32\b"), r"\1f32"),
    (re.compile(r"(->\s*)Float\b"), r"\1f32"),
    (re.compile(r"(->\s*)Int\b"), r"\1i32"),
    (re.compile(r"(->\s*)UInt\b"), r"\1u32"),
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
        if self.task_type not in VALID_SFT_TASK_TYPES:
            raise ValueError(f"Invalid SftRecord.task_type: {self.task_type!r}")
        if not self.compile_verified:
            raise ValueError(f"SftRecord {self.id!r} must have compile_verified=True")
        if self.task_type in TEST_VERIFIED_REQUIRED_SFT_TASK_TYPES and not self.test_verified:
            raise ValueError(f"{self.task_type} SftRecord {self.id!r} must have test_verified=True")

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
    return detect_live_moonc_version(sources_yaml=sources_yaml)


def validate_sft_routing_gate(
    routed: RoutedCandidateRecord | Mapping[str, Any],
    *,
    rl_exclusive_clusters: Iterable[str] | None = None,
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
    if rl_exclusive_clusters is not None:
        rl_set = {str(c).strip() for c in rl_exclusive_clusters if str(c).strip()}
        if repo_cluster_id in rl_set:
            raise ValueError(
                f"SFT split-isolation violation for candidate {cand_id!r}: "
                f"repo_cluster_id={repo_cluster_id!r} intersects rl_exclusive_clusters"
            )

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
        if re.search(r"(?m)^\s*(?:pub\s+)?extern\b", scrubbed) or re.search(
            r"#\s*external\b", scrubbed
        ):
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


_BUILTIN_MBTI_TYPES: frozenset[str] = MOONBIT_1_0_BUILTIN_TYPES

_MBTI_TYPE_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:extern\s+)?"
    r"(?:struct|enum|suberror|typealias|type|trait|enumview|extenum)\s+([A-Z][A-Za-z0-9_]*)\b"
)
_MBTI_VAL_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const|let)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_MBTI_IMPL_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?impl\b"
)
_CONTROL_FLOW_OR_LOCAL_RE = re.compile(
    r"\b(?:if|else|match|for|while|loop|guard|try|catch|raise|let|return)\b"
)


def _strip_leading_bracket_group(text: str) -> str:
    """Strip a balanced leading `[...]` generic parameter block (supporting nested brackets)."""
    s = text.lstrip()
    if not s.startswith("["):
        return s
    depth = 0
    for idx, ch in enumerate(s):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return s[idx + 1 :].lstrip()
    return s


def _extract_base_type_ident(raw_type: str) -> str:
    """Normalize `@pkg.Box[T]` / `Show` / `Box[Int]` -> base uppercase identifier `Box` / `Show`."""
    cleaned = _strip_leading_bracket_group(raw_type.strip())
    cleaned = re.sub(r"^@[A-Za-z0-9_./-]+\.", "", cleaned).strip()
    m = re.match(r"([A-Z][A-Za-z0-9_]*)", cleaned)
    return m.group(1) if m else ""


def _parse_mbti_impl_header(first_line: str) -> tuple[str, str] | None:
    """Parse a MoonBit `.mbti` `impl` / `pub impl` declaration line into `(trait_short, self_type_base)`.

    Handles:
      - `pub impl[T : Show] Show for Box[T]` -> `("Show", "Box")`
      - `pub impl[T : @builtin.Eq] @builtin.Eq for Array[T]` -> `("Eq", "Array")`
      - `impl Show for Point` -> `("Show", "Point")`
      - `pub impl Default for Config` -> `("Default", "Config")`
    """
    m = _MBTI_IMPL_DECL_RE.match(first_line)
    if not m:
        return None
    rest = _strip_leading_bracket_group(first_line[m.end() :])
    if not rest:
        return None
    # Split `<Trait>[...] for <SelfType>[...]` at top-level `for` outside brackets/parens
    depth = 0
    for_idx = -1
    i = 0
    n = len(rest)
    while i < n:
        ch = rest[i]
        if ch in "[(":
            depth += 1
        elif ch in "])" and depth > 0:
            depth -= 1
        elif (
            depth == 0
            and rest.startswith("for", i)
            and (i == 0 or not (rest[i - 1].isalnum() or rest[i - 1] == "_"))
            and (i + 3 == n or not (rest[i + 3].isalnum() or rest[i + 3] == "_"))
        ):
            for_idx = i
            break
        i += 1
    if for_idx == -1:
        single = _extract_base_type_ident(rest)
        return ("", single) if single else None
    trait_short = _extract_base_type_ident(rest[:for_idx])
    self_base = _extract_base_type_ident(rest[for_idx + 3 :])
    if not trait_short or not self_base:
        return None
    return trait_short, self_base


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
        if stripped.startswith('package "'):
            headers.append(ln)
            i += 1
            continue
        if re.match(r"^import(?:\s|\(|$)", stripped):
            imp_lines = [ln]
            brc_depth = ln.count("{") - ln.count("}")
            par_depth = ln.count("(") - ln.count(")")
            i += 1
            while i < n and (brc_depth > 0 or par_depth > 0):
                nxt = lines[i]
                imp_lines.append(nxt)
                brc_depth += nxt.count("{") - nxt.count("}")
                par_depth += nxt.count("(") - nxt.count(")")
                i += 1
            headers.append("\n".join(imp_lines))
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
                m_val = _MBTI_VAL_DECL_RE.match(first_line)
                if m_val:
                    declared.add(m_val.group(1))
                else:
                    parsed_impl = _parse_mbti_impl_header(first_line)
                    if parsed_impl is not None:
                        tr_name, self_ty = parsed_impl
                        if tr_name:
                            declared.add(tr_name)
                        if self_ty:
                            declared.add(self_ty)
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
    """Return `True` if an SFT `docstring_to_code` or `mbti_to_impl` record implements a `<= max_lines` mechanical getter."""
    row = record.to_dict() if isinstance(record, SftRecord) else record
    if str(row.get("task_type") or "") not in ("docstring_to_code", "mbti_to_impl"):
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

        # Find opening `{` of this top-level declaration at top-level paren/bracket depth,
        # skipping string/char literals and breaking cleanly on brace-less declarations
        # (such as `pub type Alias = ...`, `pub struct Wrapper(Int)`, or `pub suberror EmptyErr`).
        dp = db = 0
        open_brace_char = -1
        scan_c = line_start_char[i]
        in_str = False
        in_chr = False
        while scan_c < len(norm):
            ch = norm[scan_c]
            if in_str:
                if ch == "\\" and scan_c + 1 < len(norm):
                    scan_c += 2
                    continue
                if ch == '"':
                    in_str = False
                scan_c += 1
                continue
            if in_chr:
                if ch == "\\" and scan_c + 1 < len(norm):
                    scan_c += 2
                    continue
                if ch == "'" or ch == "\n":
                    in_chr = False
                scan_c += 1
                continue
            if ch == '"':
                in_str = True
                scan_c += 1
                continue
            if ch == "'":
                in_chr = True
                scan_c += 1
                continue
            if ch == "/" and scan_c + 1 < len(norm) and norm[scan_c + 1] == "/":
                nl = norm.find("\n", scan_c + 2)
                scan_c = len(norm) if nl == -1 else nl
                continue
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
            elif ch == "\n" and kw in ("type", "struct", "suberror") and dp == 0 and db == 0:
                # Only continue onto the next line if the next non-blank line begins with `{`
                peek = scan_c + 1
                while peek < len(norm) and norm[peek] in " \t\n":
                    peek += 1
                if peek >= len(norm) or norm[peek] != "{":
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
            if has_dangerous_config_hooks(cfg_path.name, cfg_txt):
                raise ValueError(f"Quarantined dangerous build hook in {cfg_path}")
            if bridge is not None:
                try:
                    rep = (
                        bridge.inspect_mod(cfg_path.name, cfg_txt)
                        if cfg_path.name in ("moon.mod", "moon.mod.json")
                        else bridge.inspect_pkg(cfg_path.name, cfg_txt)
                    )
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


_CONTEXT_TYPE_KINDS: frozenset[str] = frozenset(
    {"struct", "enum", "suberror", "type", "trait"}
)


def _preceding_attrs_have_cfg(src_bytes: bytes, decl_start_byte: int) -> bool:
    """Return True if contiguous `#attribute` lines immediately preceding `decl_start_byte`
    contain `#cfg(...)` (defends against AST spans that start after leading attributes).
    """
    if decl_start_byte <= 0:
        return False
    prefix = _normalize_lf(src_bytes[:decl_start_byte].decode("utf-8", errors="replace"))
    lines = prefix.split("\n")
    if lines:
        lines.pop()
    attr_lines: list[str] = []
    for ln in reversed(lines):
        s = ln.strip()
        if not s or s.startswith("///|"):
            break
        if s.startswith("#"):
            attr_lines.append(s)
        elif s.startswith("///"):
            continue
        else:
            break
    if not attr_lines:
        return False
    return has_cfg_attribute("\n".join(reversed(attr_lines)))


def _promote_context_type_decl(raw_sym_decl: str, *, is_pub: bool) -> str:
    """Ensure sibling context type declarations are visible inside standalone `context.mbt`."""
    if is_pub:
        return raw_sym_decl
    promoted = re.sub(
        r"^(\s*)(?:priv\s+)?(struct|enum|suberror)\b",
        r"\1pub(all) \2",
        raw_sym_decl,
        count=1,
    )
    if promoted != raw_sym_decl:
        return promoted
    return re.sub(
        r"^(\s*)(?:priv\s+)?(type|trait)\b",
        r"\1pub \2",
        raw_sym_decl,
        count=1,
    )


def _is_clean_context_decl(decl_text: str) -> bool:
    if not decl_text.strip():
        return False
    if has_cfg_attribute(decl_text) or has_double_option_antipattern(decl_text) or has_legacy_bang_call(decl_text):
        return False
    scrubbed = _strip_comments_and_strings_keep_layout(decl_text)
    if _INTERNAL_PACKAGE_TYPE_RE.search(scrubbed):
        return False
    if _ABORT_OR_TODO_STUB_RE.search(scrubbed):
        return False
    return True


def _collect_sibling_context_declarations(
    src_bytes: bytes,
    symbols: Sequence[Mapping[str, Any]],
    target_sym: Mapping[str, Any],
    decl_code: str,
) -> str:
    """Extract sibling `struct`/`enum`/`suberror`/`type`/`trait` declarations from
    the same `.mbt` file that are referenced by `decl_code`.
    """
    ident_tokens = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", decl_code))
    chunks: list[str] = []
    for sym in symbols:
        if sym is target_sym:
            continue
        kind = str(sym.get("kind") or "")
        if kind not in _CONTEXT_TYPE_KINDS:
            continue
        ds = int(sym.get("decl_start_byte", -1))
        de = int(sym.get("decl_end_byte", -1))
        if ds < 0 or de <= ds or de > len(src_bytes):
            continue
        if _preceding_attrs_have_cfg(src_bytes, ds):
            continue
        raw_sym_decl = _normalize_lf(src_bytes[ds:de].decode("utf-8", errors="replace")).strip()
        sym_idents = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", raw_sym_decl))
        sym_name = str(sym.get("name") or "")
        if sym_name in ident_tokens or bool(sym_idents & ident_tokens):
            raw_sym_decl = _promote_context_type_decl(raw_sym_decl, is_pub=bool(sym.get("is_pub", False)))
            chunks.append(f"///|\n{raw_sym_decl}")
    return ("\n\n".join(chunks) + "\n") if chunks else ""


def _collect_package_context_declarations(
    pkg_file_entries: Sequence[tuple[str, bytes, Sequence[Mapping[str, Any]]]] | None,
    current_rel_path: str,
    src_bytes: bytes,
    symbols: Sequence[Mapping[str, Any]],
    target_sym: Mapping[str, Any] | None,
    decl_code: str,
    *,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> str:
    """Resolve same-file AND same-package sibling type declarations (1-hop transitive closure)
    so functions/files from multi-file packages compile cleanly in standalone `check_impl_only`.
    """
    base_ctx = (
        _collect_sibling_context_declarations(src_bytes, symbols, target_sym, decl_code)
        if target_sym is not None
        else ""
    )
    if not pkg_file_entries:
        return base_ctx

    chunks: list[str] = [base_ctx.strip()] if base_ctx.strip() else []
    declared_names: set[str] = set()
    if target_sym is None:
        for sym in symbols:
            if str(sym.get("kind") or "") in _CONTEXT_TYPE_KINDS:
                sname = str(sym.get("name") or "").strip()
                if sname:
                    declared_names.add(sname)
    else:
        for sym in symbols:
            if sym is target_sym:
                continue
            if str(sym.get("kind") or "") in _CONTEXT_TYPE_KINDS:
                sname = str(sym.get("name") or "").strip()
                if sname and sname in decl_code:
                    declared_names.add(sname)

    # Also treat capitalized declarations already present in base_ctx as satisfied
    for m_decl in re.finditer(
        r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:extern\s+)?"
        r"(?:struct|enum|suberror|type|trait)\s+([A-Z][A-Za-z0-9_]*)\b",
        base_ctx,
    ):
        declared_names.add(m_decl.group(1))

    scrubbed_seed = _strip_comments_and_strings_keep_layout(f"{decl_code}\n{base_ctx}")
    needed_types = (
        set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", scrubbed_seed))
        - _BUILTIN_MBTI_TYPES
        - declared_names
    )
    if not needed_types:
        return base_ctx

    pkg_dir = current_rel_path.rsplit("/", 1)[0] if "/" in current_rel_path else ""
    candidates: list[tuple[str, str, set[str]]] = []
    for rel_p, f_bytes, f_syms in pkg_file_entries:
        if rel_p == current_rel_path:
            continue
        other_dir = rel_p.rsplit("/", 1)[0] if "/" in rel_p else ""
        if other_dir != pkg_dir:
            continue
        for sym in f_syms:
            kind = str(sym.get("kind") or "")
            if kind not in _CONTEXT_TYPE_KINDS:
                continue
            if sym.get("is_deprecated", False):
                continue
            sname = str(sym.get("name") or "").strip()
            if not sname or sname in declared_names:
                continue
            ds = int(sym.get("decl_start_byte", -1))
            de = int(sym.get("decl_end_byte", -1))
            if ds < 0 or de <= ds or de > len(f_bytes):
                continue
            if _preceding_attrs_have_cfg(f_bytes, ds):
                continue
            raw_decl = _normalize_lf(f_bytes[ds:de].decode("utf-8", errors="replace")).strip()
            if not _is_clean_context_decl(raw_decl):
                continue
            promoted = _promote_context_type_decl(raw_decl, is_pub=bool(sym.get("is_pub", False)))
            ref_types = (
                set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", _strip_comments_and_strings_keep_layout(promoted)))
                - _BUILTIN_MBTI_TYPES
                - {sname}
            )
            candidates.append((sname, f"///|\n{promoted}", ref_types))

    added_names: set[str] = set()
    frontier = set(needed_types)
    for _hop in range(2):
        next_frontier: set[str] = set()
        for sname, chunk_txt, ref_types in candidates:
            if sname in added_names or sname not in frontier:
                continue
            trial = "\n\n".join([*chunks, chunk_txt]) + "\n"
            if estimate_code_tokens(trial) > max_context_tokens:
                continue
            chunks.append(chunk_txt)
            added_names.add(sname)
            declared_names.add(sname)
            next_frontier.update(ref_types - declared_names)
        frontier = next_frontier
        if not frontier:
            break

    return ("\n\n".join(chunks) + "\n") if chunks else ""


def _collect_package_test_context(
    pkg_file_entries: Sequence[tuple[str, bytes, Sequence[Mapping[str, Any]]]],
    pkg_dir: str,
    test_code: str,
    *,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> tuple[str, list[str]]:
    """Collect minimal standalone implementation + type context referenced by `test_code`."""
    scrubbed_test = _strip_comments_and_strings_keep_layout(test_code)
    test_idents = set(re.findall(r"\b[a-z_][A-Za-z0-9_]*\b", scrubbed_test))
    if not test_idents:
        return "", []

    matched_fns: list[tuple[str, str, str, bytes, Sequence[Mapping[str, Any]], Mapping[str, Any]]] = []
    seen_fn_keys: set[tuple[str, str]] = set()
    for rel_p, f_bytes, f_syms in pkg_file_entries:
        other_dir = rel_p.rsplit("/", 1)[0] if "/" in rel_p else ""
        if other_dir != pkg_dir:
            continue
        for sym in f_syms:
            kind = str(sym.get("kind") or "")
            if kind not in ("fn", "method"):
                continue
            if sym.get("is_deprecated", False):
                continue
            sym_name = str(sym.get("name") or "").strip()
            if sym_name in ("", "init", "main"):
                continue
            short = re.sub(r"^\s*\[[^\]]*\]\s*", "", sym_name)
            if "::" in short:
                short = short.split("::", 1)[1]
            short = re.sub(r"\[[^\]]*\]", "", short).strip()
            if not short or short not in test_idents:
                continue
            ds = int(sym.get("decl_start_byte", -1))
            de = int(sym.get("decl_end_byte", -1))
            if ds < 0 or de <= ds or de > len(f_bytes):
                continue
            raw_decl = _normalize_lf(f_bytes[ds:de].decode("utf-8", errors="replace")).strip()
            if not _is_clean_context_decl(raw_decl):
                continue
            if not bool(sym.get("is_pub", False)):
                raw_decl = _promote_private_fn_header(raw_decl)
            key = (rel_p, sym_name)
            if key not in seen_fn_keys:
                seen_fn_keys.add(key)
                matched_fns.append((rel_p, sym_name, raw_decl, f_bytes, f_syms, sym))

    if not matched_fns:
        return "", []

    fn_chunks: list[str] = []
    fn_names: list[str] = []
    type_chunks: list[str] = []
    seen_type_chunks: set[str] = set()
    for rel_p, sym_name, raw_decl, f_bytes, f_syms, sym in matched_fns:
        t_ctx = _collect_package_context_declarations(
            pkg_file_entries,
            rel_p,
            f_bytes,
            f_syms,
            sym,
            raw_decl,
            max_context_tokens=max_context_tokens,
        )
        new_fn_chunk = f"///|\n{raw_decl}"
        extra_types: list[str] = []
        if t_ctx.strip():
            for blk in t_ctx.strip().split("\n\n///|\n"):
                clean_blk = blk.strip()
                if clean_blk.startswith("///|"):
                    norm_blk = clean_blk
                else:
                    norm_blk = f"///|\n{clean_blk}"
                if norm_blk not in seen_type_chunks:
                    extra_types.append(norm_blk)
        trial = "\n\n".join([*type_chunks, *extra_types, *fn_chunks, new_fn_chunk]) + "\n"
        if estimate_code_tokens(trial) > max_context_tokens:
            if not fn_chunks:
                return "", []
            break
        for tb in extra_types:
            seen_type_chunks.add(tb)
            type_chunks.append(tb)
        fn_chunks.append(new_fn_chunk)
        fn_names.append(sym_name)

    combined = "\n\n".join([*type_chunks, *fn_chunks]).strip()
    return (combined + "\n") if combined else "", fn_names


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
    rl_exclusive_clusters: Iterable[str] | None = None,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline A (`docstring_to_code`): Build zero-warning compiler-verified SFT pairs
    preserving exact `.mbt` positional, labeled, optional, and `raise`/`noraise` signatures.
    """
    provenance = validate_sft_routing_gate(
        routed_candidate,
        rl_exclusive_clusters=rl_exclusive_clusters,
    )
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
    pkg_file_entries: list[tuple[str, bytes, list[dict[str, Any]]]] = [
        (rel_p, src_t.encode("utf-8"), list(ana.get("symbols") or []))
        for (rel_p, src_t), ana in zip(mbt_inputs, analyses)
        if not ana.get("has_parse_error")
    ]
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
            if has_cfg_attribute(raw_decl) or has_cfg_attribute(raw_sig) or _preceding_attrs_have_cfg(src_bytes, ds):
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
            context_code = _collect_package_context_declarations(
                pkg_file_entries,
                rel_path,
                src_bytes,
                symbols,
                sym,
                target_decl,
            )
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
    "Int8": "String",
    "Int16": "String",
    "Int32": "String",
    "Int64": "String",
    "UInt": "String",
    "UInt8": "String",
    "UInt16": "String",
    "UInt32": "String",
    "UInt64": "String",
    "Float": "String",
    "Float32": "String",
    "Float64": "String",
    "Double": "String",
    "Byte": "String",
    "BigInt": "String",
    "Bool": "Int",
    "String": "Int",
    "StringView": "Int",
    "StringBuilder": "Int",
    "Char": "Int",
    "Bytes": "Int",
    "BytesView": "Int",
    "Unit": "Int",
}
_PY_FALLBACK_TYPE_ALT: str = "|".join(
    sorted(_PY_FALLBACK_TYPE_SWAP.keys(), key=len, reverse=True)
)
_PY_FALLBACK_PARAM_TYPE_ALT: str = "|".join(
    sorted((k for k in _PY_FALLBACK_TYPE_SWAP if k != "Unit"), key=len, reverse=True)
)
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
        rf"(->\s*)({_PY_FALLBACK_TYPE_ALT})(\s*(?:\{{|raise\b|noraise\b|\?))",
        norm,
    )
    if m_ret and m_ret.group(2) in _PY_FALLBACK_TYPE_SWAP:
        bad_ty = _PY_FALLBACK_TYPE_SWAP[m_ret.group(2)]
        _add(
            norm[: m_ret.start(2)] + bad_ty + norm[m_ret.end(2) :],
            "return_type_mismatch",
        )

    m_param = re.search(
        rf"(\b[a-z_][A-Za-z0-9_]*[~?]?\s*:\s*)({_PY_FALLBACK_PARAM_TYPE_ALT})(\s*[,)=])",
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


def _sanitize_failure_text(raw_text: str, *, reference_code: str = "", max_chars: int = 600) -> str:
    """Strip host paths and ensure failure summary never echoes the reference implementation."""
    text = _normalize_lf(raw_text).strip()
    if not text:
        return ""
    # Replace Unix/Windows absolute temp paths with neutral workspace token
    text = re.sub(r"(?:[A-Za-z]:\\|/)[^\s:\"'`]*?(?:mbcorpus_[^\s:\"'`/\\]*[/\\])+", "<workspace>/", text)
    text = re.sub(r"(?:[A-Za-z]:\\Users\\[^\s:\"'`]+|/home/[^\s:\"'`]+|/tmp/[^\s:\"'`]+)", "<workspace>", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    compact = "\n".join(lines[:12])
    if len(compact) > max_chars:
        compact = compact[: max_chars - 3].rstrip() + "..."
    # Drop lines verbatim reproducing non-trivial lines of the reference solution body
    if reference_code.strip():
        ref_lines = {
            ln.strip()
            for ln in reference_code.splitlines()
            if len(ln.strip()) >= 18 and not ln.strip().startswith(("///", "//"))
        }
        filtered = [ln for ln in compact.splitlines() if ln.strip() not in ref_lines]
        compact = "\n".join(filtered).strip()
    return compact


def _format_failure_summary_from_eval(
    *,
    failed_tests: Sequence[Mapping[str, Any]],
    raw_stderr: str = "",
    reference_code: str = "",
) -> str:
    parts: list[str] = []
    for obj in failed_tests[:4]:
        tname = str(obj.get("test_name") or obj.get("name") or "").strip()
        msg = str(obj.get("message") or obj.get("error") or "").strip()
        if tname and msg:
            parts.append(f"- Test `{tname}` failed: {msg}")
        elif tname:
            parts.append(f"- Test `{tname}` failed.")
        elif msg:
            parts.append(f"- Assertion failed: {msg}")
    if not parts and raw_stderr.strip():
        parts.append(raw_stderr.strip())
    return _sanitize_failure_text("\n".join(parts), reference_code=reference_code)


def _verify_impl_with_readonly_tests_detailed(
    *,
    rel_path: str,
    candidate_code: str,
    readonly_test_files: Sequence[CandidateFileInput],
    pool: SnippetSandboxPool,
    package_dir: Path | None = None,
    module_runner: ModuleWorkspaceRunner | None = None,
    bridge: MbtCoreBridge | None = None,
    reference_code: str = "",
    splice_span: tuple[int, int] | None = None,
    original_file_text: str | None = None,
    deny_warn: bool = False,
) -> tuple[bool, bool, int, str]:
    """Run candidate code against read-only package tests.

    Returns `(compile_passed, tests_passed, executed_tests, sanitized_failure_summary)`.
    When `splice_span` and `original_file_text` are provided alongside `package_dir`, splices
    only that declaration into the isolated copy while leaving all test files untouched.
    """
    if not readonly_test_files:
        return False, False, 0, ""

    # Path 1: Full isolated package copy via `ModuleWorkspaceRunner`
    if package_dir is not None and package_dir.is_dir():
        runner = module_runner
        if runner is None and not callable(getattr(pool, "check_snippet", None)):
            try:
                runner = ModuleWorkspaceRunner(bridge=bridge, timeout_sec=30.0)
            except FileNotFoundError:
                runner = None
        if runner is not None:
            if _is_test_or_deprecated_path(rel_path):
                return False, False, 0, ""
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
                    return False, False, 0, ""
                target_fp.parent.mkdir(parents=True, exist_ok=True)
                if splice_span is not None and original_file_text is not None:
                    orig_b = original_file_text.encode("utf-8")
                    ds, de = splice_span
                    if ds < 0 or de <= ds or de > len(orig_b):
                        return False, False, 0, ""
                    spliced = orig_b[:ds] + candidate_code.strip().encode("utf-8") + orig_b[de:]
                    write_text_lf_nobom(target_fp, _normalize_lf(spliced.decode("utf-8", errors="replace")))
                else:
                    write_text_lf_nobom(target_fp, candidate_code)
                chk_res = runner.check_module(copy_dir, deny_warn=deny_warn)
                if chk_res.quarantined or not chk_res.passed:
                    return False, False, 0, ""
                res = runner.test_module(copy_dir)
                if res.quarantined or res.total_tests < 1:
                    return True, False, int(res.total_tests), ""
                if res.passed and res.failed_tests == 0:
                    return True, True, int(res.total_tests), ""
                fail_objs = runner._parse_json_diagnostics(res.raw_output)
                fail_objs = [
                    o for o in fail_objs if "message" in o and ("package" in o or "test_name" in o)
                ]
                summary = _format_failure_summary_from_eval(
                    failed_tests=fail_objs,
                    raw_stderr="" if fail_objs else res.raw_output,
                    reference_code=reference_code,
                )
                return True, False, int(res.total_tests), summary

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
        return False, False, 0, ""

    saw_compiled_failure: tuple[bool, bool, int, str] | None = None
    for fname, chunks in (("eval_wbtest.mbt", same_pkg_wb), ("eval_test.mbt", same_pkg_bb)):
        if not chunks:
            continue
        combined_tests = "\n\n".join(c.strip() for c in chunks if c.strip()) + "\n"
        if not combined_tests.strip():
            continue
        ev: SnippetEvalResult = verify_fn(
            task_id=f"sft_rotest:{rel_path}:{fname}",
            impl_code=candidate_code,
            test_code=combined_tests,
            test_filename=fname,
            enforce_anticheat=True,
            deny_warn=deny_warn,
        )
        if not ev.anticheat_passed or not ev.compile_passed:
            continue
        if ev.tests_passed and ev.executed_outline_count >= 1:
            return True, True, int(ev.executed_outline_count), ""
        if ev.executed_outline_count >= 1 and saw_compiled_failure is None:
            summary = _format_failure_summary_from_eval(
                failed_tests=ev.failed_tests,
                raw_stderr=ev.stderr,
                reference_code=reference_code,
            )
            saw_compiled_failure = (True, False, int(ev.executed_outline_count), summary)

    if saw_compiled_failure is not None:
        return saw_compiled_failure
    return False, False, 0, ""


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
    compile_ok, tests_ok, executed, _ = _verify_impl_with_readonly_tests_detailed(
        rel_path=rel_path,
        candidate_code=clean_code,
        readonly_test_files=readonly_test_files,
        pool=pool,
        package_dir=package_dir,
        module_runner=module_runner,
        bridge=bridge,
        deny_warn=False,
    )
    return bool(compile_ok and tests_ok and executed >= 1)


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
    *,
    context_code: str = "",
) -> list[dict[str, str]]:
    diag_block = "\n\n".join(d.format_for_prompt() for d in diagnostics[:6])
    sections = [
        "Fix the following MoonBit code so that it compiles with zero errors and zero warnings "
        "under MoonBit 1.0 (`moon check --deny-warn`)."
    ]
    if context_code.strip():
        sections.append(f"### Context Declarations\n```moonbit\n{context_code.strip()}\n```")
    sections.append(f"### Broken Code\n```moonbit\n{broken_code.strip()}\n```")
    sections.append(f"### Compiler Diagnostics (`moonc`)\n```text\n{diag_block.strip()}\n```")
    assistant_content = f"```moonbit\n{repaired_code.strip()}\n```"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_COMPILER_REPAIR},
        {"role": "user", "content": "\n\n".join(sections)},
        {"role": "assistant", "content": assistant_content},
    ]


def _emit_repair_mutations_for_unit(
    *,
    clean_code: str,
    context_code: str,
    test_verified: bool,
    provenance: Mapping[str, Any],
    active_moonc: str,
    active_bridge: MbtCoreBridge | None,
    pool: SnippetSandboxPool,
    max_mutations: int,
    max_sft_tokens: int,
    category_counts: Counter[str],
    seen_hashes: set[str],
    records: list[SftRecord],
    salt_prefix: str,
    stats: dict[str, int] | None = None,
) -> int:
    raw_candidates: list[tuple[str, str]] = []
    seen_mut_code: set[str] = set()
    for m_src, m_kind in (
        *_mutate_via_bridge_or_fallback(
            clean_code,
            bridge=active_bridge,
            max_seeds=max(9, max_mutations * 2),
        ),
        *inject_llm_hallucination_mutations(clean_code),
    ):
        if m_src != clean_code and m_src not in seen_mut_code:
            seen_mut_code.add(m_src)
            raw_candidates.append((m_src, m_kind))

    candidate_mutations = _order_balanced_mutation_candidates(raw_candidates, category_counts)
    emitted = 0
    for mut_idx, (mut_code, mut_kind) in enumerate(candidate_mutations):
        if emitted >= max_mutations:
            break
        if has_double_option_antipattern(mut_code) or has_cfg_attribute(mut_code):
            continue
        mut_ok, _, mut_diags, _ = _run_pool_moon_check(
            pool,
            mut_code,
            context_code=context_code,
            deny_warn=False,
        )
        err_mut_diags = [d for d in mut_diags if d.level.lower() == "error"] or mut_diags
        if mut_ok or not err_mut_diags or not any(d.message for d in err_mut_diags):
            continue

        msgs = _build_repair_messages(
            mut_code,
            err_mut_diags,
            clean_code,
            context_code=context_code,
        )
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
            test_verified=test_verified,
            id_salt=f"{salt_prefix}:{mut_kind}:{mut_idx}",
        )
        if rec.sha256 not in seen_hashes:
            seen_hashes.add(rec.sha256)
            records.append(rec)
            category_counts[mut_kind] += 1
            emitted += 1
    return emitted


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
    rl_exclusive_clusters: Iterable[str] | None = None,
    enable_fn_fallback: bool = True,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline B (`compiler_repair`): Generate `(broken MoonBit + real moonc diagnostic -> clean 1.0)`
    pairs from both real pre-1.0 migrations and category-balanced AST/hallucination error mutations.

    Test files (`*_test.mbt` / `*_wbtest.mbt` / `*_bench.mbt`) are strictly excluded from the
    single-file source list and may only be supplied via the independent read-only `readonly_test_files`
    field for out-of-band `test_verified=True` verification.
    """
    provenance = validate_sft_routing_gate(
        routed_candidate,
        rl_exclusive_clusters=rl_exclusive_clusters,
    )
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

    mbt_inputs: list[tuple[str, str]] = []
    for cf in cand_files:
        rel = cf.rel_path.replace("\\", "/")
        if not rel.lower().endswith(".mbt") or _is_test_or_deprecated_path(rel):
            continue
        raw_code = _normalize_lf(cf.content)
        if not raw_code.strip():
            continue
        if decontam_index is not None and decontam_index.audit_code_text(raw_code, rel_path=rel):
            continue
        mbt_inputs.append((rel, raw_code))

    if not mbt_inputs:
        return []

    analyses = _batch_analyze_sources(mbt_inputs, bridge=active_bridge)
    pkg_file_entries: list[tuple[str, bytes, list[dict[str, Any]]]] = [
        (rel_p, src_t.encode("utf-8"), list(ana.get("symbols") or []))
        for (rel_p, src_t), ana in zip(mbt_inputs, analyses)
        if not ana.get("has_parse_error") and not has_cfg_attribute(src_t)
    ]

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()
    category_counts: Counter[str] = Counter()

    for (rel, raw_code), ana in zip(mbt_inputs, analyses):
        src_bytes = raw_code.encode("utf-8")
        symbols = list(ana.get("symbols") or [])
        file_has_cfg = has_cfg_attribute(raw_code)
        clean_1_0_code: str | None = None
        clean_1_0_ctx: str = ""
        clean_1_0_test_verified: bool = False
        emitted_for_file = 0

        if not file_has_cfg:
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
                    if not clean_ok and not has_tests and pkg_file_entries:
                        pkg_ctx = _collect_package_context_declarations(
                            pkg_file_entries,
                            rel,
                            src_bytes,
                            symbols,
                            None,
                            formatted_clean,
                        )
                        if pkg_ctx and _is_clean_context_decl(pkg_ctx):
                            ctx_ok, _, _, _ = _run_pool_moon_check(
                                pool,
                                formatted_clean,
                                context_code=pkg_ctx,
                                deny_warn=True,
                            )
                            if ctx_ok:
                                clean_ok = True
                                clean_1_0_ctx = pkg_ctx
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

        if clean_1_0_code is not None:
            emitted_for_file += _emit_repair_mutations_for_unit(
                clean_code=clean_1_0_code,
                context_code=clean_1_0_ctx,
                test_verified=clean_1_0_test_verified,
                provenance=provenance,
                active_moonc=active_moonc,
                active_bridge=active_bridge,
                pool=pool,
                max_mutations=max_mutations_per_file,
                max_sft_tokens=max_sft_tokens,
                category_counts=category_counts,
                seen_hashes=seen_hashes,
                records=records,
                salt_prefix=f"mut:{rel}",
                stats=stats,
            )

        # Fallback: rescue clean, standalone `#cfg`-free top-level functions inside files that
        # failed whole-file checks (e.g., partial `#cfg`, external `@pkg` imports in another fn,
        # cross-file helpers, or oversized `.mbt` files exceeding `max_sft_tokens`).
        if enable_fn_fallback and emitted_for_file == 0 and not ana.get("has_parse_error"):
            remaining = max_mutations_per_file
            for sym in symbols:
                if remaining <= 0:
                    break
                if str(sym.get("kind") or "") not in ("fn", "method"):
                    continue
                if sym.get("is_deprecated", False):
                    continue
                sym_name = str(sym.get("name") or "")
                if sym_name in ("", "init", "main"):
                    continue
                ds = int(sym.get("decl_start_byte", -1))
                de = int(sym.get("decl_end_byte", -1))
                if ds < 0 or de <= ds or de > len(src_bytes):
                    continue
                raw_decl = _normalize_lf(src_bytes[ds:de].decode("utf-8", errors="replace")).strip()
                if not raw_decl or has_cfg_attribute(raw_decl) or _preceding_attrs_have_cfg(src_bytes, ds):
                    continue
                target_decl = raw_decl if bool(sym.get("is_pub", False)) else _promote_private_fn_header(raw_decl)
                fmt_fn = _format_with_pool_safe(pool, f"///|\n{target_decl}\n")
                fn_scan = scan_sft_antipatterns(
                    fmt_fn,
                    filename="impl.mbt",
                    bridge=active_bridge,
                    allow_tests=False,
                    allow_abort=False,
                    check_internal_exposure=True,
                )
                if not fn_scan.passed:
                    continue
                fn_ctx = _collect_package_context_declarations(
                    pkg_file_entries,
                    rel,
                    src_bytes,
                    symbols,
                    sym,
                    target_decl,
                )
                if fn_ctx:
                    ctx_scan = scan_sft_antipatterns(
                        fn_ctx,
                        filename="context.mbt",
                        bridge=active_bridge,
                        allow_tests=False,
                        allow_abort=False,
                    )
                    if not ctx_scan.passed:
                        continue
                fn_ok, _, _, _ = _run_pool_moon_check(
                    pool,
                    fmt_fn,
                    context_code=fn_ctx,
                    deny_warn=True,
                )
                if not fn_ok and fn_ctx:
                    upgraded = _upgrade_context_types_to_pub_all(fn_ctx)
                    if upgraded != fn_ctx:
                        fn_ok, _, _, _ = _run_pool_moon_check(
                            pool,
                            fmt_fn,
                            context_code=upgraded,
                            deny_warn=True,
                        )
                        if fn_ok:
                            fn_ctx = upgraded
                if not fn_ok:
                    continue
                emitted_fn = _emit_repair_mutations_for_unit(
                    clean_code=fmt_fn,
                    context_code=fn_ctx,
                    test_verified=False,
                    provenance=provenance,
                    active_moonc=active_moonc,
                    active_bridge=active_bridge,
                    pool=pool,
                    max_mutations=min(2, remaining),
                    max_sft_tokens=max_sft_tokens,
                    category_counts=category_counts,
                    seen_hashes=seen_hashes,
                    records=records,
                    salt_prefix=f"mutfn:{rel}:{sym_name}",
                    stats=stats,
                )
                remaining -= emitted_fn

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


_QUALIFIED_PKG_CALL_RE = re.compile(r"@[A-Za-z_][A-Za-z0-9_/-]*\.")


def _extract_top_level_test_blocks(test_source: str) -> list[str]:
    """Extract clean top-level `test "..." { ... }` blocks from a MoonBit test file."""
    norm = _normalize_lf(test_source)
    scrubbed = _strip_comments_and_strings_keep_layout(norm)
    lines = norm.splitlines()
    blocks: list[str] = []
    for m in _TOP_TEST_DECL_RE.finditer(scrubbed):
        start_pos = m.start()
        open_brace = m.end() - 1
        close_end = _find_matching_brace_char_span(norm, open_brace)
        if close_end <= open_brace:
            continue
        # Walk back to include contiguous preceding `#attribute` lines and `///` doc comments
        line_idx = norm[:start_pos].count("\n")
        attr_start = line_idx
        while attr_start > 0 and lines[attr_start - 1].lstrip().startswith("#"):
            attr_start -= 1
        doc_start = attr_start
        while doc_start > 0 and lines[doc_start - 1].lstrip().startswith("///"):
            doc_start -= 1
        if doc_start < line_idx:
            prefix = "\n".join(lines[doc_start:line_idx]) + "\n"
        else:
            prefix = ""
        blk = (prefix + norm[start_pos:close_end]).strip()
        if blk:
            blocks.append(blk + "\n")
    return blocks


def _build_code_to_test_messages(
    impl_context: str,
    test_code: str,
    *,
    target_names: Sequence[str] = (),
) -> list[dict[str, str]]:
    intro = (
        "Write concise, idiomatic MoonBit 1.0 unit tests (`test \"...\" { ... }`) "
        "using `assert_eq` / `inspect` (without legacy `!`) that compile with zero warnings "
        "and pass against the implementation below."
    )
    if target_names:
        listed = ", ".join(f"`{n}`" for n in target_names[:6])
        intro += f" Focus on exercising: {listed}."
    user_content = (
        f"{intro}\n\n"
        f"### Context Declarations\n```moonbit\n{impl_context.strip()}\n```"
    )
    assistant_content = f"```moonbit\n{test_code.strip()}\n```"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_CODE_TO_TEST},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]


def build_code_to_test_pairs(
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any],
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    readonly_test_files: Sequence[CandidateFileInput] | Mapping[str, str],
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    max_snapshot_bytes: int = DEFAULT_MAX_SNAPSHOT_BYTES,
    max_pairs_per_module: int = 16,
    rl_exclusive_clusters: Iterable[str] | None = None,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline D (`code_to_test`): Pair real `*_wbtest.mbt` / unqualified `*_test.mbt`
    blocks with their minimal standalone same-package implementation + type context.

    Strictly restricted to `cpt_cluster` (`(CPT ∪ SFT) ∩ RL = ∅`), screens both Prompt and
    Assistant sides through `HoldoutDecontamIndex`, rejects `#cfg` and snapshots exceeding
    `max_snapshot_bytes`, and gates admission on zero-warning compile + zero-privilege Wasm
    `moon test` execution (`compile_verified=True`, `test_verified=True`).
    """
    provenance = validate_sft_routing_gate(
        routed_candidate,
        rl_exclusive_clusters=rl_exclusive_clusters,
    )
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()
    cand_files = _coerce_candidate_files(files, bridge=active_bridge)
    ro_tests = _coerce_candidate_files(readonly_test_files, bridge=None)

    if not ro_tests:
        return []
    if decontam_index is not None:
        if decontam_index.check_metadata_blocklist(module_name=provenance["source_repo"]):
            return []

    mbt_inputs: list[tuple[str, str]] = []
    for cf in cand_files:
        rel = cf.rel_path.replace("\\", "/")
        if not rel.lower().endswith(".mbt") or _is_test_or_deprecated_path(rel):
            continue
        norm_c = _normalize_lf(cf.content)
        if not norm_c.strip() or has_cfg_attribute(norm_c):
            continue
        if decontam_index is not None and decontam_index.audit_code_text(norm_c, rel_path=rel):
            continue
        mbt_inputs.append((rel, norm_c))

    if not mbt_inputs:
        return []

    analyses = _batch_analyze_sources(mbt_inputs, bridge=active_bridge)
    pkg_file_entries: list[tuple[str, bytes, list[dict[str, Any]]]] = [
        (rel_p, src_t.encode("utf-8"), list(ana.get("symbols") or []))
        for (rel_p, src_t), ana in zip(mbt_inputs, analyses)
        if not ana.get("has_parse_error")
    ]
    if not pkg_file_entries:
        return []

    # Prefer white-box `*_wbtest.mbt` tests before unqualified `*_test.mbt`
    ordered_tests = sorted(
        ro_tests,
        key=lambda tf: (
            0 if tf.rel_path.lower().endswith("_wbtest.mbt") else 1,
            tf.rel_path.replace("\\", "/"),
        ),
    )

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()
    for tf in ordered_tests:
        if len(records) >= max_pairs_per_module:
            break
        trel = tf.rel_path.replace("\\", "/")
        tlow = trel.lower()
        if not tlow.endswith(("_wbtest.mbt", "_test.mbt")):
            continue
        raw_tfile = _normalize_lf(tf.content)
        if not raw_tfile.strip():
            continue
        if decontam_index is not None and decontam_index.audit_code_text(raw_tfile, rel_path=trel):
            continue
        pkg_dir = trel.rsplit("/", 1)[0] if "/" in trel else ""

        for blk_idx, raw_blk in enumerate(_extract_top_level_test_blocks(raw_tfile)):
            if len(records) >= max_pairs_per_module:
                break
            if has_cfg_attribute(raw_blk) or has_legacy_bang_call(raw_blk) or has_double_option_antipattern(raw_blk):
                continue
            scrubbed_blk = _strip_comments_and_strings_keep_layout(raw_blk)
            if _QUALIFIED_PKG_CALL_RE.search(scrubbed_blk):
                continue
            if _INTERNAL_PACKAGE_TYPE_RE.search(scrubbed_blk):
                continue
            snap_sizes = _extract_snapshot_literals_in_test_body(raw_blk)
            if any(sz > max_snapshot_bytes for sz in snap_sizes):
                continue
            if decontam_index is not None and decontam_index.audit_code_text(raw_blk, rel_path=trel):
                continue

            fmt_test = _format_with_pool_safe(pool, raw_blk)
            t_scan = scan_sft_antipatterns(
                fmt_test,
                filename="eval_wbtest.mbt",
                bridge=active_bridge,
                allow_tests=True,
                allow_abort=False,
                check_internal_exposure=True,
            )
            if not t_scan.passed:
                continue

            impl_context, target_names = _collect_package_test_context(
                pkg_file_entries,
                pkg_dir,
                fmt_test,
                max_context_tokens=max_context_tokens,
            )
            if not impl_context.strip():
                continue
            if decontam_index is not None and decontam_index.audit_code_text(impl_context, rel_path="context.mbt"):
                continue

            ctx_scan = scan_sft_antipatterns(
                impl_context,
                filename="context.mbt",
                bridge=active_bridge,
                allow_tests=False,
                allow_abort=False,
                check_internal_exposure=True,
            )
            if not ctx_scan.passed:
                continue

            compile_ok, tests_ok, _, _ = _run_pool_moon_check(
                pool,
                fmt_test,
                context_code=impl_context,
                deny_warn=True,
                run_tests_if_present=True,
            )
            if not (compile_ok and tests_ok):
                continue

            msgs = _build_code_to_test_messages(
                impl_context,
                fmt_test,
                target_names=target_names,
            )
            if estimate_sft_messages_tokens(msgs) > max_sft_tokens:
                if stats is not None:
                    stats["dropped_over_max_tokens_count"] = (
                        stats.get("dropped_over_max_tokens_count", 0) + 1
                    )
                continue

            rec = _make_sft_record(
                task_type="code_to_test",
                provenance=provenance,
                moonc_version=active_moonc,
                messages=msgs,
                compile_verified=True,
                test_verified=True,
                id_salt=f"c2t:{trel}:{blk_idx}",
            )
            if rec.sha256 not in seen_hashes:
                seen_hashes.add(rec.sha256)
                records.append(rec)

    return records


def _mutate_logic_bug_via_bridge_or_fallback(
    clean_code: str,
    *,
    bridge: MbtCoreBridge | None,
    max_seeds: int = 12,
) -> list[tuple[str, str]]:
    """Collect semantic logic-bug mutations via `MbtCoreBridge.mutate_logic_bug`
    (with deterministic pure-Python fallback strictly when `bridge` is unavailable).
    Always excludes `legacy_bang_assertion` and `#cfg`.
    """
    norm = _normalize_lf(clean_code)
    seen: set[str] = set()
    out: list[tuple[str, str]] = []

    def _add(msrc: str, mkind: str) -> None:
        clean_m = _normalize_lf(msrc)
        if not clean_m or clean_m == norm or clean_m in seen:
            return
        if mkind == "legacy_bang_assertion":
            return
        if has_cfg_attribute(clean_m) or has_legacy_bang_call(clean_m) or has_double_option_antipattern(clean_m):
            return
        seen.add(clean_m)
        out.append((clean_m, mkind))

    if bridge is not None:
        try:
            reqs = [
                {"id": str(s), "op": "mutate_logic_bug", "content": norm, "seed": s}
                for s in range(max(1, max_seeds))
            ]
            resps = bridge.execute_batch(reqs)
            for r in resps:
                if not r.get("ok"):
                    continue
                payload = r.get("result")
                if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], Mapping):
                    payload = payload[0]
                if isinstance(payload, Mapping):
                    _add(
                        str(payload.get("mutated_source") or ""),
                        str(payload.get("mutation_kind") or "logic_bug_mutation"),
                    )
            return out
        except (FileNotFoundError, RuntimeError):
            pass

    # Pure-Python fallback mirroring `mbt_core/mutator/mutator.mbt:inject_logic_bug`
    body_open = norm.find("{")
    if body_open == -1:
        return out
    head = norm[: body_open + 1]
    body = norm[body_open + 1 :]
    swaps: tuple[tuple[str, str, str], ...] = (
        (r"(?<![=!<>])<=(?!=)", "<", "comparison_boundary_flip"),
        (r"(?<![=!<>])<(?![=<-])", "<=", "comparison_boundary_flip"),
        (r"(?<![=!<>])>=(?!=)", ">", "comparison_boundary_flip"),
        (r"(?<![=!<>])>(?![=>-])", ">=", "comparison_boundary_flip"),
        (r"==", "!=", "comparison_boundary_flip"),
        (r"!=", "==", "comparison_boundary_flip"),
        (r"&&", "||", "boolean_op_flip"),
        (r"\|\|", "&&", "boolean_op_flip"),
        (r"\btrue\b", "false", "bool_literal_flip"),
        (r"\bfalse\b", "true", "bool_literal_flip"),
        (r"(?<=[A-Za-z0-9_)\]])\s+\+\s+(?=[A-Za-z0-9_(])", " - ", "arithmetic_sign_flip"),
        (r"(?<=[A-Za-z0-9_)\]])\s+-\s+(?=[A-Za-z0-9_(])", " + ", "arithmetic_sign_flip"),
    )
    for pat, repl, mkind in swaps:
        mut_body, count = re.subn(pat, repl, body, count=1)
        if count > 0:
            _add(head + mut_body, mkind)
    return out


def _build_semantic_bugfix_messages(
    buggy_code: str,
    repaired_code: str,
    *,
    failure_summary: str,
    context_code: str = "",
) -> list[dict[str, str]]:
    obs = (
        failure_summary.strip()
        if failure_summary.strip()
        else "The implementation compiles cleanly, but one or more unit test assertions fail."
    )
    sections = [
        "The following MoonBit 1.0 implementation compiles cleanly but fails unit tests due to a "
        "semantic logic bug. Identify and fix the bug, returning zero-warning MoonBit 1.0 code.",
        f"### Observed Failure / Contract\n{obs}",
    ]
    if context_code.strip():
        sections.append(f"### Context Declarations\n```moonbit\n{context_code.strip()}\n```")
    sections.append(f"### Buggy Code\n```moonbit\n{buggy_code.strip()}\n```")
    assistant_content = f"```moonbit\n{repaired_code.strip()}\n```"
    return [
        {"role": "system", "content": SYSTEM_PROMPT_SEMANTIC_BUGFIX},
        {"role": "user", "content": "\n\n".join(sections)},
        {"role": "assistant", "content": assistant_content},
    ]


def build_semantic_bugfix_pairs(
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any],
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    readonly_test_files: Sequence[CandidateFileInput] | Mapping[str, str],
    *,
    pool: SnippetSandboxPool,
    rl_exclusive_clusters: Iterable[str] | None = None,
    package_dir: Path | None = None,
    module_runner: ModuleWorkspaceRunner | None = None,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_bugs_per_file: int = 2,
    max_seeds_per_file: int = 12,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline E (`semantic_bugfix`): Inject semantic logic bugs (`mbt_core.mutate_logic_bug`,
    never `legacy_bang_assertion`) into `cpt_cluster` modules ONLY and enforce two-sided
    oracle verification:
      1. Buggy code compiles cleanly AND fails read-only original package `moon test`;
      2. Repaired reference code compiles with zero warnings AND passes read-only `moon test`.

    Hard-asserts `(CPT ∪ SFT) ∩ RL = ∅` via `validate_sft_routing_gate(..., rl_exclusive_clusters=...)`.
    """
    provenance = validate_sft_routing_gate(
        routed_candidate,
        rl_exclusive_clusters=rl_exclusive_clusters,
    )
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()
    cand_files = _coerce_candidate_files(files, bridge=active_bridge)
    ro_tests = _coerce_candidate_files(readonly_test_files, bridge=None)

    if not ro_tests:
        return []
    if decontam_index is not None:
        if decontam_index.check_metadata_blocklist(module_name=provenance["source_repo"]):
            return []

    mbt_inputs: list[tuple[str, str]] = []
    for cf in cand_files:
        rel = cf.rel_path.replace("\\", "/")
        if not rel.lower().endswith(".mbt") or _is_test_or_deprecated_path(rel):
            continue
        raw_code = _normalize_lf(cf.content)
        if not raw_code.strip() or has_cfg_attribute(raw_code):
            continue
        if decontam_index is not None and decontam_index.audit_code_text(raw_code, rel_path=rel):
            continue
        mbt_inputs.append((rel, raw_code))

    if not mbt_inputs:
        return []

    analyses = _batch_analyze_sources(mbt_inputs, bridge=active_bridge)
    pkg_file_entries: list[tuple[str, bytes, list[dict[str, Any]]]] = [
        (rel_p, src_t.encode("utf-8"), list(ana.get("symbols") or []))
        for (rel_p, src_t), ana in zip(mbt_inputs, analyses)
        if not ana.get("has_parse_error")
    ]

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()

    for (rel, raw_code), ana in zip(mbt_inputs, analyses):
        if ana.get("has_parse_error"):
            continue
        src_bytes = raw_code.encode("utf-8")
        symbols = list(ana.get("symbols") or [])

        # Skip files with inline `test` blocks so `semantic_bugfix` assistant completions stay pure impl
        if _TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(raw_code)):
            continue

        formatted_clean = _format_with_pool_safe(pool, raw_code)
        clean_scan = scan_sft_antipatterns(
            formatted_clean,
            filename="impl.mbt",
            bridge=active_bridge,
            allow_tests=False,
            allow_abort=False,
            check_internal_exposure=True,
        )
        if not clean_scan.passed:
            continue

        clean_ctx = ""
        clean_ok, _, _, _ = _run_pool_moon_check(pool, formatted_clean, deny_warn=True)
        if not clean_ok and pkg_file_entries:
            pkg_ctx = _collect_package_context_declarations(
                pkg_file_entries,
                rel,
                src_bytes,
                symbols,
                None,
                formatted_clean,
            )
            if pkg_ctx and _is_clean_context_decl(pkg_ctx):
                ctx_ok, _, _, _ = _run_pool_moon_check(
                    pool,
                    formatted_clean,
                    context_code=pkg_ctx,
                    deny_warn=True,
                )
                if ctx_ok:
                    clean_ok = True
                    clean_ctx = pkg_ctx
        if not clean_ok:
            continue

        ref_comp_ok, ref_tests_ok, ref_exec, _ = _verify_impl_with_readonly_tests_detailed(
            rel_path=rel,
            candidate_code=formatted_clean,
            readonly_test_files=ro_tests,
            pool=pool,
            package_dir=package_dir,
            module_runner=module_runner,
            bridge=active_bridge,
            reference_code=formatted_clean,
            deny_warn=False,
        )
        if not (ref_comp_ok and ref_tests_ok and ref_exec >= 1):
            continue

        emitted = 0
        for mut_idx, (buggy_code, mut_kind) in enumerate(
            _mutate_logic_bug_via_bridge_or_fallback(
                formatted_clean,
                bridge=active_bridge,
                max_seeds=max_seeds_per_file,
            )
        ):
            if emitted >= max_bugs_per_file:
                break
            bug_scan = scan_sft_antipatterns(
                buggy_code,
                filename="impl.mbt",
                bridge=active_bridge,
                allow_tests=False,
                allow_abort=False,
                check_internal_exposure=True,
            )
            if not bug_scan.passed:
                continue

            bug_standalone_ok, _, _, _ = _run_pool_moon_check(
                pool,
                buggy_code,
                context_code=clean_ctx,
                deny_warn=False,
            )
            if not bug_standalone_ok:
                continue

            b_comp_ok, b_tests_ok, b_exec, fail_summary = _verify_impl_with_readonly_tests_detailed(
                rel_path=rel,
                candidate_code=buggy_code,
                readonly_test_files=ro_tests,
                pool=pool,
                package_dir=package_dir,
                module_runner=module_runner,
                bridge=active_bridge,
                reference_code=formatted_clean,
                deny_warn=False,
            )
            # Must compile cleanly AND fail at least one real unit test
            if not (b_comp_ok and not b_tests_ok and b_exec >= 1):
                continue

            msgs = _build_semantic_bugfix_messages(
                buggy_code,
                formatted_clean,
                failure_summary=fail_summary,
                context_code=clean_ctx,
            )
            if estimate_sft_messages_tokens(msgs) > max_sft_tokens:
                if stats is not None:
                    stats["dropped_over_max_tokens_count"] = (
                        stats.get("dropped_over_max_tokens_count", 0) + 1
                    )
                continue

            if decontam_index is not None:
                decontam_hit = False
                for m_idx, msg in enumerate(msgs):
                    if msg["role"] in ("user", "assistant") and decontam_index.audit_code_text(
                        msg["content"], rel_path=f"sbf_{m_idx}.mbt"
                    ):
                        decontam_hit = True
                        break
                if decontam_hit:
                    continue

            rec = _make_sft_record(
                task_type="semantic_bugfix",
                provenance=provenance,
                moonc_version=active_moonc,
                messages=msgs,
                compile_verified=True,
                test_verified=True,
                id_salt=f"bugfix:{rel}:{mut_kind}:{mut_idx}",
            )
            if rec.sha256 not in seen_hashes:
                seen_hashes.add(rec.sha256)
                records.append(rec)
                emitted += 1

    return records


_MBTI_FENCE_RE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}|~{3,})[ \t]*mbti[ \t]*\n(?P<body>.*?)\n[ \t]*(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
_MIGRATED_CONFIG_HEADER_RE = re.compile(
    r"###\s+Migrated\s+`?(moon\.(?:mod|pkg))`?",
    re.IGNORECASE,
)
_LEGACY_CONFIG_HEADER_RE = re.compile(
    r"(moon\.(?:mod|pkg))\.json",
    re.IGNORECASE,
)
_SUPPORTED_TARGETS_ASSIGN_RE = re.compile(
    r'(?m)^\s*supported_targets\s*=\s*"([^"]+)"'
)
_SOURCE_DIR_ASSIGN_RE = re.compile(r'(?m)^\s*source\s*=\s*"([^"]+)"')
_IMPORT_BLOCK_DSL_RE = re.compile(
    r'(?ms)^[ \t]*import\s*\{(?P<body>.*?)\}(?P<suffix>[ \t]*for[ \t]*"(?:test|wbtest)")?[ \t]*\n?'
)
_DEPRECATED_CONFIG_SYNTAX_RE = re.compile(
    r'(?:\boptions\s*\(\s*"is-main"|^\s*import\s+"(?:test|wbtest)"\s*\{|^\s*supported_targets\s*=\s*\[)',
    re.MULTILINE,
)

_MIGRATABLE_MOON_MOD_JSON_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "version",
        "readme",
        "repository",
        "license",
        "description",
        "source",
        "preferred-target",
        "preferred_target",
        "supported-targets",
        "supported_targets",
        "keywords",
        "deps",
    }
)
_MIGRATABLE_MOON_PKG_JSON_KEYS: frozenset[str] = frozenset(
    {
        "import",
        "test-import",
        "wbtest-import",
        "is-main",
        "is_main",
        "supported-targets",
        "supported_targets",
    }
)


def extract_mbti_code_blocks(markdown_text: str) -> list[str]:
    """Extract all fenced ```mbti interface blocks from `markdown_text`."""
    norm = _normalize_lf(markdown_text)
    return [m.group("body").rstrip() + "\n" for m in _MBTI_FENCE_RE.finditer(norm) if m.group("body").strip()]


def _normalize_symbol_callee(sym_name: str) -> tuple[str, str]:
    cleaned = re.sub(r"^\s*\[[^\]]*\]\s*", "", sym_name.strip())
    if "::" in cleaned:
        raw_recv, raw_short = cleaned.split("::", 1)
        recv = re.sub(r"\[[^\]]*\]", "", raw_recv).strip()
        short = re.sub(r"\[[^\]]*\]", "", raw_short).strip()
        return recv, short
    return "", re.sub(r"\[[^\]]*\]", "", cleaned).strip()


def _filter_mbti_headers_for_body(headers: Sequence[str], body: str) -> str:
    """Keep `package "..."` headers unconditionally and retain `import { ... }` / `import(...)`
    blocks only when at least one `@pkg.` package alias is referenced in `body`.
    """
    if not headers:
        return ""
    used_aliases = set(re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\.", body))
    kept: list[str] = []
    for hdr in headers:
        stripped = hdr.strip()
        if stripped.startswith('package "'):
            kept.append(hdr.rstrip())
            continue
        if re.match(r"^import(?:\s|\(|$)", stripped):
            if not used_aliases:
                continue
            # Filter individual quoted import lines inside balanced `import { ... }` when possible
            hdr_lines = hdr.splitlines()
            if len(hdr_lines) >= 3 and hdr_lines[0].strip().startswith("import") and hdr_lines[-1].strip() in ("}", ")"):
                inner_kept: list[str] = []
                for imp_ln in hdr_lines[1:-1]:
                    m_imp = re.search(r'"([^"]+)"(?:\s+(?:as\s+)?@?([A-Za-z_][A-Za-z0-9_]*))?', imp_ln)
                    if not m_imp:
                        continue
                    pkg_path = m_imp.group(1)
                    alias = (m_imp.group(2) or pkg_path.rsplit("/", 1)[-1]).strip()
                    if alias in used_aliases:
                        inner_kept.append(imp_ln)
                if inner_kept:
                    kept.append("\n".join([hdr_lines[0], *inner_kept, hdr_lines[-1]]))
            else:
                kept.append(hdr.rstrip())
        else:
            kept.append(hdr.rstrip())
    return "\n\n".join(kept).strip()


def _slice_mbti_for_mbt_file(
    mbti_text: str,
    *,
    pub_fn_keys: set[str],
    pub_type_names: set[str],
    has_trait_impl: bool = False,
    pub_val_names: set[str] | None = None,
    pub_trait_impls: set[tuple[str, str]] | None = None,
    require_complete_match: bool = False,
    max_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
) -> tuple[str, int]:
    """Slice a package `.mbti` file to the exact declarations implemented by a single `.mbt` file
    plus 1-hop transitive type dependencies, bounded by `max_tokens`.

    When `pub_trait_impls` is provided (set of `(trait_short, self_type_base)` pairs), `pub impl`
    declarations are matched with exact trait+type precision so sibling-file trait impls on the
    same type are neither leaked nor dropped. When `require_complete_match=True`, every requested
    public function/method, public value (`pub const`/`pub let`), and public trait impl must be
    present in the sliced `.mbti` (preventing stale `.mbti` files from producing mismatched pairs).

    Returns `(rendered_mbti, matched_fn_block_count)`.
    """
    headers, blocks = _parse_mbti_top_level_blocks(mbti_text)
    if not blocks or max_tokens <= 0:
        return "", 0

    req_vals = pub_val_names or set()
    selected_indices: set[int] = set()
    matched_fn_keys: set[str] = set()
    matched_val_names: set[str] = set()
    matched_trait_impls: set[tuple[str, str]] = set()
    matched_fn_blocks = 0
    transitive_types: set[str] = set()

    for idx, (blk_txt, declared, ref_types, is_type_decl) in enumerate(blocks):
        first_line = blk_txt.splitlines()[0] if blk_txt else ""
        if is_type_decl:
            if declared & pub_type_names:
                selected_indices.add(idx)
                transitive_types.update(ref_types)
            continue

        m_fn = _SIG_CALLEE_RE.match(first_line)
        if m_fn:
            recv = (m_fn.group(1) or "").strip()
            short = (m_fn.group(2) or "").strip()
            fn_key = f"{recv}::{short}" if recv else short
            if fn_key in pub_fn_keys:
                selected_indices.add(idx)
                matched_fn_keys.add(fn_key)
                matched_fn_blocks += 1
                transitive_types.update(ref_types)
            continue

        m_val = _MBTI_VAL_DECL_RE.match(first_line)
        if m_val:
            vname = m_val.group(1).strip()
            if vname in req_vals:
                selected_indices.add(idx)
                matched_val_names.add(vname)
                transitive_types.update(ref_types)
            continue

        parsed_impl = _parse_mbti_impl_header(first_line)
        if parsed_impl is not None:
            tr_short, self_base = parsed_impl
            if pub_trait_impls is not None:
                if (tr_short, self_base) in pub_trait_impls:
                    selected_indices.add(idx)
                    matched_trait_impls.add((tr_short, self_base))
                    transitive_types.update(ref_types)
            elif has_trait_impl:
                target_ty = self_base or tr_short
                if target_ty and target_ty in pub_type_names:
                    selected_indices.add(idx)
                    transitive_types.update(ref_types)

    if matched_fn_blocks == 0:
        return "", 0
    if require_complete_match:
        if matched_fn_keys != pub_fn_keys:
            return "", 0
        if req_vals and matched_val_names != req_vals:
            return "", 0
        if pub_trait_impls is not None and matched_trait_impls != pub_trait_impls:
            return "", 0

    # Add 1-hop referenced type declarations from the same `.mbti` so the interface is self-contained
    for idx, (_blk_txt, declared, _ref_types, is_type_decl) in enumerate(blocks):
        if idx in selected_indices:
            continue
        if is_type_decl and (declared & transitive_types):
            selected_indices.add(idx)

    selected_ordered = sorted(selected_indices)
    body = "\n\n".join(blocks[i][0] for i in selected_ordered)
    header_prefix = _filter_mbti_headers_for_body(headers, body)
    rendered = f"{header_prefix}\n\n{body}\n" if header_prefix else f"{body}\n"
    if estimate_code_tokens(rendered) > max_tokens:
        return "", 0
    return rendered, matched_fn_blocks


def _assistant_mbt_preserves_param_names(
    code: str,
    *,
    bridge: MbtCoreBridge | None,
) -> bool:
    ana = _batch_analyze_sources([("impl.mbt", code)], bridge=bridge)[0]
    if ana.get("has_parse_error"):
        return False
    fn_syms = [
        s
        for s in (ana.get("symbols") or ())
        if isinstance(s, Mapping) and str(s.get("kind") or "") in ("fn", "method")
    ]
    if not fn_syms:
        return False
    for sym in fn_syms:
        sig = _normalize_lf(str(sym.get("signature") or "")).strip()
        if not sig or not signature_preserves_parameter_names(sig):
            return False
    return True


def build_mbti_to_impl_pairs(
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any],
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    max_mbti_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
    min_code_lines: int = 5,
    rl_exclusive_clusters: Iterable[str] | None = None,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline F (`mbti_to_impl`): Build `.mbti` interface-driven implementation SFT pairs.

    Pairs each clean, non-test `.mbt` implementation file with its exact matching slice of the
    sibling `.mbti` package interface (rendered strictly inside a ```` ```mbti ```` fence),
    enforcing zero-warning `moon check --deny-warn`, explicit parameter names in the `.mbt`
    assistant implementation, Gate 4 antipattern hygiene, and strict `cpt_cluster` isolation.
    """
    provenance = validate_sft_routing_gate(
        routed_candidate,
        rl_exclusive_clusters=rl_exclusive_clusters,
    )
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()
    cand_files = _coerce_candidate_files(files, bridge=active_bridge)

    if decontam_index is not None:
        if decontam_index.check_metadata_blocklist(module_name=provenance["source_repo"]):
            return []

    dir_to_mbti: dict[str, str] = {}
    mbt_inputs: list[tuple[str, str]] = []
    for cf in cand_files:
        rel = cf.rel_path.replace("\\", "/")
        low = rel.lower()
        if low.endswith(".mbti"):
            pkg_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if pkg_dir not in dir_to_mbti or low.endswith("pkg.generated.mbti"):
                dir_to_mbti[pkg_dir] = _normalize_lf(cf.content)
        elif low.endswith(".mbt") and not _is_test_or_deprecated_path(rel):
            if decontam_index is not None and decontam_index.audit_code_text(cf.content, rel_path=rel):
                continue
            mbt_inputs.append((rel, _normalize_lf(cf.content)))

    if not dir_to_mbti or not mbt_inputs:
        return []

    analyses = _batch_analyze_sources(mbt_inputs, bridge=active_bridge)
    pkg_file_entries: list[tuple[str, bytes, list[dict[str, Any]]]] = [
        (rel_p, src_t.encode("utf-8"), list(ana.get("symbols") or []))
        for (rel_p, src_t), ana in zip(mbt_inputs, analyses)
        if not ana.get("has_parse_error")
    ]

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()

    for (rel_path, src_text), ana in zip(mbt_inputs, analyses):
        if ana.get("has_parse_error"):
            continue
        pkg_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
        pkg_mbti = dir_to_mbti.get(pkg_dir, "")
        if not pkg_mbti.strip():
            continue

        if has_cfg_attribute(src_text):
            continue
        if _TOP_TEST_DECL_RE.search(_strip_comments_and_strings_keep_layout(src_text)):
            continue

        symbols = list(ana.get("symbols") or [])
        pub_fn_keys: set[str] = set()
        pub_type_names: set[str] = set()
        pub_val_names: set[str] = set()
        pub_trait_impls: set[tuple[str, str]] = set()
        has_deprecated_or_erased_fn = False
        src_bytes_raw = src_text.encode("utf-8")

        for sym in symbols:
            kind = str(sym.get("kind") or "")
            if sym.get("is_deprecated", False):
                has_deprecated_or_erased_fn = True
                break
            if kind in ("fn", "method"):
                sig = _normalize_lf(str(sym.get("signature") or "")).strip()
                if not sig or not signature_preserves_parameter_names(sig):
                    has_deprecated_or_erased_fn = True
                    break
                if bool(sym.get("is_pub", False)):
                    recv, short = _normalize_symbol_callee(str(sym.get("name") or ""))
                    if short and short not in ("init", "main"):
                        pub_fn_keys.add(f"{recv}::{short}" if recv else short)
            elif kind in _CONTEXT_TYPE_KINDS and bool(sym.get("is_pub", False)):
                tname = str(sym.get("name") or "").strip()
                if tname:
                    pub_type_names.add(tname)
                    # Capture `derive(Show, Eq, ...)` on public types so `.mbti` `pub impl`s stay aligned
                    d0 = int(sym.get("decl_start_byte", -1))
                    d1 = int(sym.get("decl_end_byte", -1))
                    if 0 <= d0 < d1 <= len(src_bytes_raw):
                        decl_seg = src_bytes_raw[d0:d1].decode("utf-8", errors="ignore")
                        m_drv = re.search(r"\bderive\s*\(([^)]*)\)", decl_seg)
                        if m_drv:
                            for raw_tr in m_drv.group(1).split(","):
                                tr_short = _extract_base_type_ident(raw_tr)
                                if tr_short:
                                    pub_trait_impls.add((tr_short, tname))
            elif kind in ("const", "let") and bool(sym.get("is_pub", False)):
                vname = str(sym.get("name") or "").strip()
                if vname:
                    pub_val_names.add(vname)
            elif kind in ("trait_impl", "extend") and bool(sym.get("is_pub", True)):
                tr_short = _extract_base_type_ident(str(sym.get("trait_name") or ""))
                self_base = _extract_base_type_ident(
                    str(sym.get("self_type") or sym.get("owner_type") or "")
                )
                if not (tr_short and self_base):
                    parsed_sig_impl = _parse_mbti_impl_header(str(sym.get("signature") or ""))
                    if parsed_sig_impl is not None:
                        tr_short, self_base = parsed_sig_impl
                if tr_short and self_base:
                    pub_trait_impls.add((tr_short, self_base))

        if has_deprecated_or_erased_fn or not pub_fn_keys:
            continue

        formatted_impl = _format_with_pool_safe(pool, src_text)
        code_lines = [
            ln for ln in formatted_impl.splitlines() if ln.strip() and not ln.lstrip().startswith("//")
        ]
        if len(code_lines) < min_code_lines:
            continue

        impl_scan = scan_sft_antipatterns(
            formatted_impl,
            filename=rel_path,
            bridge=active_bridge,
            allow_tests=False,
            allow_abort=False,
            check_internal_exposure=True,
        )
        if not impl_scan.passed:
            continue

        matched_mbti, matched_fn_count = _slice_mbti_for_mbt_file(
            pkg_mbti,
            pub_fn_keys=pub_fn_keys,
            pub_type_names=pub_type_names,
            has_trait_impl=bool(pub_trait_impls),
            pub_val_names=pub_val_names,
            pub_trait_impls=pub_trait_impls,
            require_complete_match=True,
            max_tokens=max_mbti_tokens,
        )
        if matched_fn_count < 1 or not matched_mbti.strip():
            continue

        if (
            has_double_option_antipattern(matched_mbti)
            or has_legacy_bang_call(matched_mbti)
            or has_cfg_attribute(matched_mbti)
            or _INTERNAL_PACKAGE_TYPE_RE.search(_strip_comments_and_strings_keep_layout(matched_mbti))
        ):
            continue

        src_bytes = src_text.encode("utf-8")
        context_code = _collect_package_context_declarations(
            pkg_file_entries,
            rel_path,
            src_bytes,
            symbols,
            None,
            formatted_impl,
        )
        if context_code:
            ctx_scan = scan_sft_antipatterns(
                context_code,
                filename="context.mbt",
                bridge=active_bridge,
                allow_tests=False,
                allow_abort=False,
                check_internal_exposure=True,
            )
            if not ctx_scan.passed:
                context_code = ""

        compile_ok, _, _, _ = _run_pool_moon_check(
            pool,
            formatted_impl,
            context_code=context_code,
            deny_warn=True,
        )
        if not compile_ok and context_code:
            upgraded_ctx = _upgrade_context_types_to_pub_all(context_code)
            if upgraded_ctx != context_code:
                compile_ok, _, _, _ = _run_pool_moon_check(
                    pool,
                    formatted_impl,
                    context_code=upgraded_ctx,
                    deny_warn=True,
                )
                if compile_ok:
                    context_code = upgraded_ctx
        if not compile_ok:
            continue

        prompt_sections: list[str] = [
            "### Task\nImplement the MoonBit 1.0 source file satisfying the `.mbti` package interface below. "
            "Use clear, descriptive parameter names in all function/method definitions and ensure the "
            "implementation compiles with zero warnings under `moon check --deny-warn`."
        ]
        if context_code.strip():
            prompt_sections.append(
                f"### Context Declarations\n```moonbit\n{context_code.strip()}\n```"
            )
        prompt_sections.append(
            f"### Package Interface (.mbti)\n```mbti\n{matched_mbti.strip()}\n```"
        )
        user_content = "\n\n".join(prompt_sections)
        assistant_content = f"```moonbit\n{formatted_impl.strip()}\n```"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_MBTI_TO_IMPL},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
        if estimate_sft_messages_tokens(messages) > max_sft_tokens:
            if stats is not None:
                stats["dropped_over_max_tokens_count"] = (
                    stats.get("dropped_over_max_tokens_count", 0) + 1
                )
            continue

        if decontam_index is not None:
            if any(
                decontam_index.audit_code_text(m["content"], rel_path=f"mbti_{i}.mbt")
                for i, m in enumerate(messages)
                if m["role"] in ("user", "assistant")
            ):
                continue

        rec = _make_sft_record(
            task_type="mbti_to_impl",
            provenance=provenance,
            moonc_version=active_moonc,
            messages=messages,
            compile_verified=True,
            test_verified=False,
            id_salt=f"mbti:{rel_path}",
        )
        if rec.sha256 not in seen_hashes:
            seen_hashes.add(rec.sha256)
            records.append(rec)

    return records


_MOON_MOD_VERSIONED_DEP_RE = re.compile(
    r"^[A-Za-z0-9_][A-Za-z0-9_-]*/[A-Za-z0-9_][A-Za-z0-9_-]*@[0-9][A-Za-z0-9._+-]*$"
)


def _validate_moon_mod_import_entries(cfg_text: str) -> tuple[bool, str]:
    """Verify every `import { ... }` entry in a MoonBit 1.0 `moon.mod` is a valid versioned
    registry dependency (`owner/module@version`). MoonBit 1.0 rejects local paths (`./sub`)
    and unversioned module names in `moon.mod` `import { ... }` (local deps require `moon.work`).
    """
    norm = _normalize_lf(cfg_text)
    for match in _IMPORT_BLOCK_DSL_RE.finditer(norm):
        if match.group("suffix"):
            return False, "moon_mod_import_for_test_forbidden"
        body = match.group("body")
        for raw_ln in body.splitlines():
            ln = re.sub(r"//.*$", "", raw_ln).strip().rstrip(",").strip()
            if not ln:
                continue
            m_q = re.match(r'^"([^"]+)"$', ln)
            if not m_q:
                return False, f"invalid_moon_mod_import_entry:{ln}"
            spec = m_q.group(1).strip()
            if not _MOON_MOD_VERSIONED_DEP_RE.match(spec):
                return False, f"unversioned_or_local_moon_mod_dep:{spec}"
    return True, ""


def _strip_non_core_imports_for_isolated_check(target_filename: str, cfg_text: str) -> str:
    """For isolated offline `moon check --frozen` validation of a migrated `moon.mod` or
    `moon.pkg` (whose full syntax was already validated by `moonbitlang/moon_config`),
    strip external non-core `import { ... }` entries that are not mounted in the temp workspace.
    """
    norm = _normalize_lf(cfg_text)
    if target_filename == "moon.mod":
        return _IMPORT_BLOCK_DSL_RE.sub("", norm)

    def _filter_pkg_block(match: re.Match[str]) -> str:
        body = match.group("body")
        suffix = match.group("suffix") or ""
        kept_lines = [
            ln
            for ln in body.splitlines()
            if '"moonbitlang/core/' in ln
        ]
        if not kept_lines:
            return ""
        return "import {\n" + "\n".join(kept_lines) + "\n}" + suffix + "\n"

    return _IMPORT_BLOCK_DSL_RE.sub(_filter_pkg_block, norm)


def _select_config_check_target(cfg_text: str) -> str:
    m_supp = _SUPPORTED_TARGETS_ASSIGN_RE.search(cfg_text)
    if m_supp:
        enabled, is_explicit = parse_supported_targets_expr(m_supp.group(1))
        if is_explicit and enabled:
            if "wasm" in enabled:
                return "wasm"
            for pref in ("wasm-gc", "js", "native"):
                if pref in enabled:
                    return pref
            return enabled[0]
    return "wasm"


def _verify_migrated_config_with_toolchain(
    target_filename: str,
    migrated_text: str,
    *,
    pool: SnippetSandboxPool | Any,
    bridge: MbtCoreBridge | None = None,
) -> tuple[bool, str]:
    """Verify a migrated MoonBit 1.0 `moon.mod` or `moon.pkg` via:
      1. Static `config_guard` security & 1.0 DSL syntax checks (zero hooks, zero raw JSON,
         zero legacy directives, versioned-only `moon.mod` registry deps),
      2. Official `moonbitlang/moon_config` parser via `MbtCoreBridge.inspect_mod` / `inspect_pkg`, and
      3. Live `moon check --frozen --no-mbti --deny-warn` in an ephemeral workspace (or `pool.check_config_snippet` hook).
    """
    if target_filename not in ("moon.mod", "moon.pkg"):
        return False, f"invalid_target_config_filename:{target_filename}"

    norm = _normalize_lf(migrated_text).strip()
    if not norm:
        return False, "empty_migrated_config"
    if norm.startswith("{"):
        return False, "legacy_json_output_not_migrated"
    if _DEPRECATED_CONFIG_SYNTAX_RE.search(norm):
        return False, "deprecated_config_directive"
    if has_dangerous_config_hooks(target_filename, norm):
        return False, "dangerous_config_hook"
    if has_cfg_attribute(norm) or has_legacy_bang_call(norm) or has_double_option_antipattern(norm):
        return False, "banned_syntax_in_config"
    if target_filename == "moon.mod":
        ok_imp, err_imp = _validate_moon_mod_import_entries(norm)
        if not ok_imp:
            return False, err_imp

    bridge_checked = False
    if bridge is not None:
        try:
            rep = (
                bridge.inspect_mod("moon.mod", norm + "\n")
                if target_filename == "moon.mod"
                else bridge.inspect_pkg("moon.pkg", norm + "\n")
            )
            bridge_checked = True
            if rep.get("has_dangerous_hooks"):
                return False, f"bridge_dangerous_hooks:{rep.get('dangerous_reasons')}"
            if rep.get("is_legacy_json"):
                return False, "bridge_reported_legacy_json"
            if rep.get("parse_errors"):
                return False, f"bridge_parse_errors:{rep.get('parse_errors')}"
        except (FileNotFoundError, RuntimeError):
            pass

    check_cfg_mock = getattr(pool, "check_config_snippet", None)
    if callable(check_cfg_mock):
        res_mock = check_cfg_mock(target_filename, norm + "\n")
        if isinstance(res_mock, tuple):
            return bool(res_mock[0]), str(res_mock[1] if len(res_mock) > 1 else "")
        return bool(res_mock), "" if res_mock else "mock_config_check_failed"

    moon_bin = getattr(pool, "moon_bin", None)
    if moon_bin is not None and Path(moon_bin).is_file():
        chosen_target = _select_config_check_target(norm)
        isolated_cfg = _strip_non_core_imports_for_isolated_check(target_filename, norm + "\n")
        with tempfile.TemporaryDirectory(prefix="mbcorpus_cfg_sft_") as tmp_dir:
            root = Path(tmp_dir)
            if target_filename == "moon.mod":
                write_text_lf_nobom(root / "moon.mod", isolated_cfg.strip() + "\n")
                pkg_root = root
                m_src = _SOURCE_DIR_ASSIGN_RE.search(isolated_cfg)
                if m_src:
                    raw_sub = m_src.group(1).strip().replace("\\", "/").lstrip("/")
                    sub_parts = [pt for pt in raw_sub.split("/") if pt and pt != "."]
                    if ".." in sub_parts:
                        return False, "unsafe_source_path"
                    if sub_parts:
                        pkg_root = (root / Path(*sub_parts)).resolve()
                        if root.resolve() not in pkg_root.parents:
                            return False, "unsafe_source_path"
                write_text_lf_nobom(pkg_root / "moon.pkg", "\n")
                write_text_lf_nobom(pkg_root / "lib.mbt", "pub fn ok() -> Int {\n  1\n}\n")
            else:
                write_text_lf_nobom(
                    root / "moon.mod",
                    'name = "mbcorpus/cfgcheck"\nversion = "0.1.0"\n',
                )
                write_text_lf_nobom(root / "moon.pkg", isolated_cfg.strip() + "\n" if isolated_cfg.strip() else "\n")
                is_exec = 'pkgtype(kind: "executable")' in isolated_cfg
                if is_exec:
                    write_text_lf_nobom(root / "main.mbt", "fn main {\n  ()\n}\n")
                else:
                    write_text_lf_nobom(root / "lib.mbt", "pub fn ok() -> Int {\n  1\n}\n")

            chk = run_bounded_subprocess(
                [
                    str(moon_bin),
                    "-C",
                    str(root),
                    "check",
                    "--frozen",
                    "--no-mbti",
                    "--deny-warn",
                    "--warn-list",
                    "-unused_package",
                    "--target",
                    chosen_target,
                ],
                timeout_sec=float(getattr(pool, "compile_timeout_sec", 20.0)),
                memory_limit_mb=int(getattr(pool, "memory_limit_mb", 1024)),
                max_output_bytes=int(getattr(pool, "max_output_bytes", 1024 * 1024)),
                scrub_sensitive_env=True,
            )
            if chk.returncode != 0 or chk.timed_out:
                err_txt = (chk.stderr or chk.stdout or "moon_check_failed").strip()
                return False, err_txt[:300]
        return True, ""

    if bridge_checked:
        return True, ""
    return False, "no_config_verifier_available"


def _coerce_legacy_config_files(
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
) -> list[CandidateFileInput]:
    if isinstance(files, Path):
        mod_dir = files.resolve()
        out: list[CandidateFileInput] = []
        for fp in iter_project_files(mod_dir, filenames=("moon.mod.json", "moon.pkg.json")):
            out.append(
                CandidateFileInput(
                    rel_path=fp.relative_to(mod_dir).as_posix(),
                    content=_normalize_lf(read_text_bom_safe(fp)),
                )
            )
        return out
    if isinstance(files, Mapping):
        return [
            CandidateFileInput(rel_path=str(k).replace("\\", "/"), content=_normalize_lf(str(v)))
            for k, v in sorted(files.items(), key=lambda kv: str(kv[0]))
            if str(k).replace("\\", "/").rsplit("/", 1)[-1].lower() in ("moon.mod.json", "moon.pkg.json")
        ]
    out_seq: list[CandidateFileInput] = []
    for item in files:
        cf = (
            item
            if isinstance(item, CandidateFileInput)
            else CandidateFileInput(rel_path=str(item["rel_path"]), content=_normalize_lf(str(item["content"])))
        )
        fname = cf.rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
        if fname in ("moon.mod.json", "moon.pkg.json"):
            out_seq.append(cf)
    return out_seq


def _infer_config_migration_target_filename(user_text: str, assistant_text: str) -> str:
    m_asst = _MIGRATED_CONFIG_HEADER_RE.search(assistant_text)
    if m_asst:
        return m_asst.group(1).lower()
    m_usr = _LEGACY_CONFIG_HEADER_RE.search(user_text)
    if m_usr:
        return m_usr.group(1).lower()
    return ""


def build_config_migration_pairs(
    routed_candidate: RoutedCandidateRecord | Mapping[str, Any],
    files: Sequence[CandidateFileInput] | Mapping[str, str] | Path,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    rl_exclusive_clusters: Iterable[str] | None = None,
    stats: dict[str, int] | None = None,
) -> list[SftRecord]:
    """Pipeline G (`config_migration`): Build `moon.mod.json` / `moon.pkg.json` -> MoonBit 1.0
    `moon.mod` / `moon.pkg` configuration migration SFT pairs.

    Enforces:
      - Strict `cpt_cluster` + permissive license routing gate,
      - Zero dangerous build hooks (`pre-build`, `rule`, `dev_build`, `scripts`, `native-stub`,
        `cc*`, `link.native`, `foreign_library`) on both input JSON and migrated DSL,
      - Strict semantic fidelity (skips configs containing unsupported/untranslated keys so
        no user field is ever silently dropped),
      - Official `moonbitlang/moon_config` parsing + live `moon check --frozen --no-mbti --deny-warn`.
    """
    provenance = validate_sft_routing_gate(
        routed_candidate,
        rl_exclusive_clusters=rl_exclusive_clusters,
    )
    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()

    if decontam_index is not None:
        if decontam_index.check_metadata_blocklist(module_name=provenance["source_repo"]):
            return []

    cfg_files = _coerce_legacy_config_files(files)
    if not cfg_files:
        return []

    records: list[SftRecord] = []
    seen_hashes: set[str] = set()

    for cf in cfg_files:
        rel_posix = cf.rel_path.replace("\\", "/")
        src_fname = rel_posix.rsplit("/", 1)[-1].lower()
        raw_json = _normalize_lf(cf.content).strip()
        if not raw_json:
            continue
        if has_dangerous_config_hooks(src_fname, raw_json):
            continue

        try:
            parsed = load_json_lenient(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, Mapping) or not parsed:
            continue

        raw_keys = {str(k) for k in parsed.keys()}
        if src_fname == "moon.mod.json":
            if not raw_keys.issubset(_MIGRATABLE_MOON_MOD_JSON_KEYS):
                continue
            mod_name = parsed.get("name")
            if not isinstance(mod_name, str) or not mod_name.strip():
                continue
            if len(raw_keys - {"name"}) < 1:
                continue
            # Local path deps (`{"path": ...}`) and wildcard/unversioned deps cannot be represented
            # losslessly in MoonBit 1.0 `moon.mod` (local deps require `moon.work`); skip cleanly.
            raw_deps = parsed.get("deps")
            if raw_deps is not None:
                if not isinstance(raw_deps, Mapping):
                    continue
                unsupported_dep = False
                for dep_k, dep_v in raw_deps.items():
                    d_name = str(dep_k).strip()
                    if d_name == "moonbitlang/core":
                        continue
                    if isinstance(dep_v, str):
                        ver_s = dep_v.strip()
                        if not ver_s or ver_s == "*" or not _MOON_MOD_VERSIONED_DEP_RE.match(f"{d_name}@{ver_s}"):
                            unsupported_dep = True
                            break
                    elif isinstance(dep_v, Mapping):
                        if dep_v.get("path"):
                            unsupported_dep = True
                            break
                        ver_s = str(dep_v.get("version") or "").strip()
                        if not ver_s or ver_s == "*" or not _MOON_MOD_VERSIONED_DEP_RE.match(f"{d_name}@{ver_s}"):
                            unsupported_dep = True
                            break
                    else:
                        unsupported_dep = True
                        break
                if unsupported_dep:
                    continue
            target_fname = "moon.mod"
            try:
                migrated = migrate_moon_mod_json_text(raw_json)
            except (ValueError, json.JSONDecodeError):
                continue
        elif src_fname == "moon.pkg.json":
            if not raw_keys.issubset(_MIGRATABLE_MOON_PKG_JSON_KEYS):
                continue
            target_fname = "moon.pkg"
            try:
                migrated = migrate_moon_pkg_json_text(raw_json)
            except (ValueError, json.JSONDecodeError):
                continue
        else:
            continue

        migrated_clean = _normalize_lf(migrated).strip()
        if not migrated_clean:
            continue
        if _INTERNAL_PACKAGE_TYPE_RE.search(_strip_comments_and_strings_keep_layout(migrated_clean)):
            continue

        ok, _err = _verify_migrated_config_with_toolchain(
            target_fname,
            migrated_clean + "\n",
            pool=pool,
            bridge=active_bridge,
        )
        if not ok:
            continue

        user_content = (
            f"Migrate the legacy `{src_fname}` configuration below to valid, zero-warning "
            f"MoonBit 1.0 `{target_fname}` syntax.\n\n"
            f"### Legacy Config (`{src_fname}`)\n"
            f"```json\n{raw_json}\n```"
        )
        assistant_content = (
            f"### Migrated `{target_fname}`\n"
            f"```moonbit\n{migrated_clean}\n```"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_CONFIG_MIGRATION},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
        if estimate_sft_messages_tokens(messages) > max_sft_tokens:
            if stats is not None:
                stats["dropped_over_max_tokens_count"] = (
                    stats.get("dropped_over_max_tokens_count", 0) + 1
                )
            continue

        if decontam_index is not None:
            if any(
                decontam_index.audit_code_text(m["content"], rel_path=f"cfg_{i}.mbt")
                for i, m in enumerate(messages)
                if m["role"] in ("user", "assistant")
            ):
                continue

        rec = _make_sft_record(
            task_type="config_migration",
            provenance=provenance,
            moonc_version=active_moonc,
            messages=messages,
            compile_verified=True,
            test_verified=False,
            id_salt=f"cfgmig:{rel_posix}",
        )
        if rec.sha256 not in seen_hashes:
            seen_hashes.add(rec.sha256)
            records.append(rec)

    return records


def verify_sft_records(
    records: Sequence[SftRecord | Mapping[str, Any]],
    pool: SnippetSandboxPool,
    *,
    max_workers: int = 1,
) -> dict[str, Any]:
    """Audit every admitted SFT record:
      1. Schema & provenance completeness (`assigned_stage == "sft"`, `compile_verified == True`,
         `verified_translation` / `code_to_test` / `semantic_bugfix -> test_verified == True`),
      2. Zero `a? : T?` / `a? : Option[T]` double-Option antipatterns in prompt signatures AND
         assistant code blocks,
      3. Zero pre-1.0 `f!(...)` bang calls across all assistant MoonBit blocks, and
      4. 100% zero-warning compilation (`moon check --frozen --target wasm --deny-warn`) of
         every fenced ```moonbit block in assistant messages (or `config_guard` + `moon_config`
         + `moon check --deny-warn` verification for `config_migration` records).

    Raises `AssertionError` immediately on any violation.
    """
    active_bridge = getattr(pool, "bridge", None)
    required_keys = {f.name for f in SFT_PERMISSIVE_ARROW_SCHEMA}
    task_counts: dict[str, int] = {t: 0 for t in VALID_SFT_TASK_TYPES}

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
        if task_type in TEST_VERIFIED_REQUIRED_SFT_TASK_TYPES and row["test_verified"] is not True:
            raise AssertionError(f"{task_type} record {rec_id} does not have test_verified=True")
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

        if task_type == "mbti_to_impl":
            mbti_blocks = extract_mbti_code_blocks(primary_user)
            if not mbti_blocks:
                raise AssertionError(
                    f"mbti_to_impl record {rec_id} user prompt missing fenced ```mbti block"
                )
            for mb_blk in mbti_blocks:
                if (
                    has_double_option_antipattern(mb_blk)
                    or has_legacy_bang_call(mb_blk)
                    or has_cfg_attribute(mb_blk)
                ):
                    raise AssertionError(
                        f"mbti_to_impl record {rec_id} prompt .mbti block contains banned syntax"
                    )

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
            if task_type in ("docstring_to_code", "mbti_to_impl") and not signature_preserves_parameter_names(sig_txt):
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

        if task_type == "config_migration":
            target_cfg_name = _infer_config_migration_target_filename(
                combined_user, "\n".join(checked_assistant_texts)
            )
            if target_cfg_name not in ("moon.mod", "moon.pkg"):
                raise AssertionError(
                    f"config_migration record {rec_id} missing target config name ('moon.mod' or 'moon.pkg')"
                )
            for b_idx, cfg_block in enumerate(assistant_blocks):
                ok_cfg, err_cfg = _verify_migrated_config_with_toolchain(
                    target_cfg_name,
                    cfg_block,
                    pool=pool,
                    bridge=active_bridge,
                )
                if not ok_cfg:
                    raise AssertionError(
                        f"config_migration record {rec_id} block #{b_idx} failed verification: {err_cfg}"
                    )
            return task_type, len(assistant_blocks)

        allow_tests_in_block = task_type in ("compiler_repair", "code_to_test")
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
            if task_type == "mbti_to_impl" and not _assistant_mbt_preserves_param_names(
                code_block, bridge=active_bridge
            ):
                raise AssertionError(
                    f"mbti_to_impl record {rec_id} block #{b_idx} assistant implementation must preserve explicit parameter names"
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
        "zero_warning_compile_rate": 1.0,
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
    synthesize_spec_when_undocumented: bool = False,
    enable_code_to_test: bool = False,
    enable_semantic_bugfix: bool = False,
    enable_mbti_to_impl: bool = False,
    enable_config_migration: bool = False,
    max_bugs_per_file: int = 2,
    rl_exclusive_clusters: Iterable[str] | None = None,
    seed: int = 20261202,
    stats_out: dict[str, int] | None = None,
) -> list[SftRecord]:
    """End-to-end Stage 4 orchestrator combining `docstring_to_code`, `compiler_repair`,
    optional `verified_translation`, optional `code_to_test`, optional `semantic_bugfix`,
    optional `mbti_to_impl`, and optional `config_migration`, followed by mechanical getter
    ratio capping, `verify_sft_records`, and Zstd Parquet export.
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
            synthesize_spec_when_undocumented=synthesize_spec_when_undocumented,
            max_sft_tokens=max_sft_tokens,
            max_mbti_tokens=max_mbti_tokens,
            rl_exclusive_clusters=rl_exclusive_clusters,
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
            rl_exclusive_clusters=rl_exclusive_clusters,
            stats=hygiene_stats,
        )
        extra_recs: list[SftRecord] = []
        if enable_mbti_to_impl:
            extra_recs.extend(
                build_mbti_to_impl_pairs(
                    item.routing,
                    item.files,
                    pool=pool,
                    bridge=bridge,
                    decontam_index=decontam_index,
                    moonc_version=active_moonc,
                    max_sft_tokens=max_sft_tokens,
                    max_mbti_tokens=max_mbti_tokens,
                    rl_exclusive_clusters=rl_exclusive_clusters,
                    stats=hygiene_stats,
                )
            )
        if enable_config_migration:
            extra_recs.extend(
                build_config_migration_pairs(
                    item.routing,
                    item.files,
                    pool=pool,
                    bridge=bridge,
                    decontam_index=decontam_index,
                    moonc_version=active_moonc,
                    max_sft_tokens=max_sft_tokens,
                    rl_exclusive_clusters=rl_exclusive_clusters,
                    stats=hygiene_stats,
                )
            )
        if enable_code_to_test or enable_semantic_bugfix:
            all_cf = _coerce_candidate_files(item.files, bridge=bridge)
            impl_cf = [cf for cf in all_cf if not cf.rel_path.lower().endswith(("_test.mbt", "_wbtest.mbt"))]
            test_cf = [cf for cf in all_cf if cf.rel_path.lower().endswith(("_test.mbt", "_wbtest.mbt"))]
            pkg_dir = item.files if isinstance(item.files, Path) else None
            if enable_code_to_test and test_cf:
                extra_recs.extend(
                    build_code_to_test_pairs(
                        item.routing,
                        impl_cf,
                        test_cf,
                        pool=pool,
                        bridge=bridge,
                        decontam_index=decontam_index,
                        moonc_version=active_moonc,
                        max_sft_tokens=max_sft_tokens,
                        rl_exclusive_clusters=rl_exclusive_clusters,
                        stats=hygiene_stats,
                    )
                )
            if enable_semantic_bugfix and test_cf:
                extra_recs.extend(
                    build_semantic_bugfix_pairs(
                        item.routing,
                        impl_cf,
                        test_cf,
                        pool=pool,
                        rl_exclusive_clusters=rl_exclusive_clusters,
                        package_dir=pkg_dir,
                        bridge=bridge,
                        decontam_index=decontam_index,
                        moonc_version=active_moonc,
                        max_bugs_per_file=max_bugs_per_file,
                        max_sft_tokens=max_sft_tokens,
                        stats=hygiene_stats,
                    )
                )
        for r in (*doc_recs, *rep_recs, *extra_recs):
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
