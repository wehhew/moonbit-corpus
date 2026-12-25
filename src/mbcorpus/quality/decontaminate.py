"""Three-layer holdout benchmark decontaminator for MoonBit 1.0 training corpora.

Enforces three complementary decontamination barriers before any candidate enters
CPT, SFT, or RLVR splits:
  1. Upstream repository, `mooncakes.io` module, and path pattern blocklist
     (covering `SWE-AGI`, `SWE-AGI-Eval`, all 22 `SWE-AGI` upstream packages,
     `explicitly_excluded_repos`, and benchmark name patterns).
  2. `moon fmt`-normalized, window-local Alpha-renamed 15-token k-gram overlap
     (plus 15-word normalized problem-statement docstring shingle overlap),
     immune to arbitrary identifier/type renaming (`content`, `default`, etc.),
     formatting differences, `Int` vs `Int32` canonicalization, and surrounding
     helper functions.
  3. Assertion-macro-agnostic test I/O constant literal tuple fingerprinting
     (bridging `assert_eq`, `assert_eq!`, `assert_true`, `assert_false`,
     `inspect(..., content=...)`, parenthesized `#|` / `$|` multiline snapshots,
     `|>` piped assertions, flipped `assert_eq(expected, fn(x))`, `let` bindings,
     and `/// >>>` doctests with high-specificity single-assertion + logical
     multi-assertion suite matching).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.export.eval_harness import (
    HoldoutBenchmarkTask,
    SweAgiBlocklist,
    extract_swe_agi_blocklist,
)
from mbcorpus.ingest.docs_builder import extract_moonbit_fences
from mbcorpus.ingest.github_repos import normalize_github_url
from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.win_job import run_bounded_subprocess

DEFAULT_HOLDOUT_CONFIG: Path = get_config_path("holdout_benchmarks.yaml")
DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")

DecontamReasonKind = Literal[
    "blocked_repo",
    "blocked_module",
    "blocked_name_pattern",
    "alpha_kgram_overlap",
    "docstring_shingle_overlap",
    "test_io_fingerprint",
]

_PROTECTED_STDLIB_SLUGS: frozenset[str] = frozenset(
    {
        "moonbitlang/core",
        "moonbitlang/moonbit-docs",
        "moonbitlang/moon",
        "moonbitlang/moonc",
        "moonbitlang/x",
        "moonbitlang/async",
        "moonbitlang/parser",
        "moonbitlang/lexer",
        "moonbitlang/moon_config",
        "moonbitlang/quickcheck",
    }
)

_CANONICAL_TYPE_ALIASES: dict[str, str] = {
    "Int": "Int",
    "Int32": "Int",
    "Int16": "Int16",
    "Int64": "Int64",
    "UInt": "UInt",
    "UInt32": "UInt",
    "UInt16": "UInt16",
    "UInt64": "UInt64",
    "Float": "Float",
    "Float32": "Float",
    "Double": "Double",
    "Float64": "Double",
    "Bool": "Bool",
    "Char": "Char",
    "Byte": "Byte",
    "Bytes": "Bytes",
    "BytesView": "BytesView",
    "String": "String",
    "StringView": "StringView",
    "Array": "Array",
    "ArrayView": "ArrayView",
    "FixedArray": "FixedArray",
    "ReadOnlyArray": "ReadOnlyArray",
    "Map": "Map",
    "Iter": "Iter",
    "Iter2": "Iter2",
    "Option": "Option",
    "Result": "Result",
    "Unit": "Unit",
    "Error": "Error",
    "Json": "Json",
    "BigInt": "BigInt",
    "Some": "Some",
    "None": "None",
    "Ok": "Ok",
    "Err": "Err",
}

_MOONBIT_KEYWORDS: frozenset[str] = frozenset(
    {
        "fn",
        "pub",
        "priv",
        "let",
        "const",
        "mut",
        "if",
        "else",
        "match",
        "is",
        "guard",
        "for",
        "in",
        "while",
        "loop",
        "break",
        "continue",
        "return",
        "raise",
        "noraise",
        "suberror",
        "try",
        "catch",
        "struct",
        "enum",
        "type",
        "typealias",
        "trait",
        "traitalias",
        "impl",
        "with",
        "using",
        "async",
        "test",
        "extern",
        "derive",
        "as",
        "true",
        "false",
    }
)

# Only preserve genuine test/runtime intrinsics; ordinary identifier names such as
# `content` or `default` MUST remain Alpha-renamable in 15-token k-grams.
_PRESERVED_LIDENTS: frozenset[str] = frozenset(
    {
        "assert_eq",
        "assert_not_eq",
        "assert_ne",
        "assert_true",
        "assert_false",
        "inspect",
        "json_inspect",
        "debug_inspect",
        "abort",
        "panic",
        "fail",
        "println",
        "ignore",
        "not",
    }
)

_BODY_SIGNAL_TOKENS: frozenset[str] = frozenset(
    {
        "let",
        "const",
        "mut",
        "if",
        "else",
        "match",
        "is",
        "guard",
        "for",
        "in",
        "while",
        "loop",
        "break",
        "continue",
        "return",
        "raise",
        "try",
        "catch",
        "assert_eq",
        "assert_not_eq",
        "assert_ne",
        "assert_true",
        "assert_false",
        "inspect",
        "json_inspect",
        "debug_inspect",
        "+",
        "-",
        "*",
        "/",
        "%",
        "==",
        "!=",
        "<=",
        ">=",
        "<",
        ">",
        "&&",
        "||",
        "|>",
        "..",
        "..=",
        "..<",
        "+=",
        "-=",
        "*=",
        "/=",
        "=>",
    }
)

_ASSERT_MACROS: frozenset[str] = frozenset(
    {
        "assert_eq",
        "assert_not_eq",
        "assert_ne",
        "assert_true",
        "assert_false",
        "inspect",
        "json_inspect",
        "debug_inspect",
    }
)

_IGNORED_ASSERT_LABELS: frozenset[str] = frozenset(
    {
        "msg",
        "loc",
        "args_loc",
        "label",
    }
)

_ROUND_COMMON_INTS: frozenset[int] = frozenset(
    {
        100,
        128,
        200,
        255,
        256,
        500,
        512,
        1000,
        1024,
        2000,
        2048,
        4096,
        8192,
        10000,
        16384,
        32768,
        65535,
        65536,
        100000,
        1000000,
    }
)

_TRIVIAL_STRINGS_LOWER: frozenset[str] = frozenset(
    {
        "",
        "true",
        "false",
        "ok",
        "err",
        "none",
        "some",
        "null",
        "todo",
        "[]",
        "{}",
        "()",
    }
)

# Short generic test strings that frequently appear in standard-library unit tests
# (e.g. `"abc".length() == 3`) and must NOT trigger single-assertion hits on their own.
_COMMON_PLACEHOLDER_STRINGS_LOWER: frozenset[str] = frozenset(
    {
        *_TRIVIAL_STRINGS_LOWER,
        "a",
        "b",
        "c",
        "ab",
        "ba",
        "abc",
        "cba",
        "abcd",
        "dcba",
        "abcde",
        "abcdef",
        "aaa",
        "aaaa",
        "aba",
        "xyz",
        "foo",
        "bar",
        "baz",
        "hello",
        "world",
        "hello world",
        "hello, world!",
        "test",
        "str",
        "string",
        "123",
        "1234",
        "12345",
        "123456",
        "0",
        "1",
        "-1",
    }
)

_MULTI_CHAR_OPS: tuple[str, ...] = (
    "..=",
    "..<",
    "...",
    "->",
    "=>",
    "|>",
    "==",
    "!=",
    "<=",
    ">=",
    "&&",
    "||",
    "<<",
    ">>",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "::",
    "..",
)

_TILDE_FENCE_OPEN_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>~{3,})(?P<info>.*)$")

_FOLLOWING_FN_NAME_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:async\s+)?fn(?:\s*\[[^\n\]]+\])?\s+"
    r"(?:[A-Z][A-Za-z0-9_]*\s*::\s*)?([a-z_][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)

_LEGACY_GENERIC_HEADER_RE = re.compile(
    r"^(\s*(?:pub(?:\([^)]*\))?\s+)?(?:priv\s+)?(?:async\s+)?)fn\s+"
    r"((?:[A-Z][A-Za-z0-9_]*\s*::\s*)?[A-Za-z_][A-Za-z0-9_]*)\s*(\[[^\n\]]+\])\s*\(",
    re.MULTILINE,
)

_NON_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".markdown",
        ".rst",
        ".txt",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".lock",
    }
)

_HOLD_STUB_SENTINEL = "__mbcorpus_holdout_fmt_stub__"


@dataclass(frozen=True)
class LexToken:
    """Classified MoonBit 1.0 token for alpha-normalization and literal extraction."""

    kind: Literal[
        "KW",
        "TYPE",
        "LIDENT",
        "UIDENT",
        "OP",
        "PUNCT",
        "INT",
        "FLOAT",
        "STR",
        "CHAR",
        "BOOL",
    ]
    value: str


@dataclass(frozen=True)
class DecontamPolicy:
    """Configured decontamination thresholds and blocklists."""

    kgram_size: int = 15
    docstring_shingle_words: int = 15
    extract_test_io_fingerprints: bool = True
    repo_name_block_patterns: tuple[str, ...] = (
        r"(?i)humaneval",
        r"(?i)mbpp",
        r"(?i)mceval",
        r"(?i)swe-agi",
        r"(?i)leetcode",
    )
    blocked_github_repos: frozenset[str] = field(default_factory=frozenset)
    blocked_mooncakes_modules: frozenset[str] = field(default_factory=frozenset)
    swe_agi_task_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class HoldoutCodeSnippet:
    """Supplemental holdout code/tests item (e.g., `SWE-AGI` `.mbt` file or reference solution)."""

    task_id: str
    benchmark: str
    code: str
    tests: str = ""


@dataclass(frozen=True)
class CandidateFileInput:
    """Single file inside a candidate module or repository."""

    rel_path: str
    content: str


@dataclass(frozen=True)
class CandidatePackageInput:
    """Candidate MoonBit module, repository, or documentation item to audit for contamination."""

    candidate_id: str
    module_name: str = ""
    repo_url: str = ""
    files: tuple[CandidateFileInput, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DecontamHit:
    """Detailed audit evidence for a single contamination match."""

    reason: DecontamReasonKind
    matched_benchmark_ids: tuple[str, ...]
    candidate_rel_path: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "matched_benchmark_ids": list(self.matched_benchmark_ids),
            "candidate_rel_path": self.candidate_rel_path,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class CandidateDecontamResult:
    """Decontamination verdict for a single candidate package or file."""

    candidate_id: str
    contaminated: bool
    hits: tuple[DecontamHit, ...] = ()
    clean_files: tuple[CandidateFileInput, ...] = ()
    contaminated_rel_paths: tuple[str, ...] = ()

    @property
    def matched_benchmark_ids(self) -> list[str]:
        seen: set[str] = set()
        for h in self.hits:
            seen.update(h.matched_benchmark_ids)
        return sorted(seen)

    @property
    def reasons(self) -> list[DecontamReasonKind]:
        seen: list[DecontamReasonKind] = []
        for h in self.hits:
            if h.reason not in seen:
                seen.append(h.reason)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "contaminated": self.contaminated,
            "reasons": self.reasons,
            "matched_benchmark_ids": self.matched_benchmark_ids,
            "contaminated_rel_paths": list(self.contaminated_rel_paths),
            "clean_file_count": len(self.clean_files),
            "hits": [h.to_dict() for h in self.hits],
        }


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _extract_github_slug(repo_or_url: str) -> str:
    norm = normalize_github_url(repo_or_url)
    prefix = "https://github.com/"
    if norm.startswith(prefix):
        slug = norm[len(prefix) :].strip("/")
        if slug.count("/") == 1:
            return slug.lower()
    raw = repo_or_url.strip().strip("/").lower()
    if raw.endswith(".git"):
        raw = raw[:-4]
    if "://" not in raw and raw.count("/") == 1:
        return raw
    return ""


def _normalize_module_slug(module_name: str) -> str:
    return module_name.strip().split("@", 1)[0].strip("/").lower()


def _merge_swe_agi_into_policy(policy: DecontamPolicy, swe_agi_dir: Path) -> DecontamPolicy:
    swe_block: SweAgiBlocklist = extract_swe_agi_blocklist(
        DEFAULT_HOLDOUT_CONFIG,
        swe_agi_dir=swe_agi_dir,
    )
    repos = set(policy.blocked_github_repos)
    mods = set(policy.blocked_mooncakes_modules)
    for r in swe_block.blocked_repos:
        slug = _extract_github_slug(r)
        if slug and (slug not in _PROTECTED_STDLIB_SLUGS or slug in ("moonbitlang/swe-agi", "moonbitlang/swe-agi-eval")):
            repos.add(slug)
    for m in swe_block.blocked_modules:
        mslug = _normalize_module_slug(m)
        if mslug and mslug not in _PROTECTED_STDLIB_SLUGS:
            mods.add(mslug)
    tasks = list(policy.swe_agi_task_names)
    for t in swe_block.task_names:
        if t not in tasks:
            tasks.append(t)
    return replace(
        policy,
        blocked_github_repos=frozenset(repos),
        blocked_mooncakes_modules=frozenset(mods),
        swe_agi_task_names=tuple(tasks),
    )


def load_decontam_policy(
    holdout_yaml: Path | None = None,
    sources_yaml: Path | None = None,
    swe_agi_dir: Path | None = None,
) -> DecontamPolicy:
    """Load `DecontamPolicy` from `configs/holdout_benchmarks.yaml`, `configs/sources.yaml`,
    and optional local `SWE-AGI` checkout directory.
    """
    h_path = holdout_yaml or DEFAULT_HOLDOUT_CONFIG
    s_path = sources_yaml or DEFAULT_SOURCES_CONFIG

    h_cfg: dict[str, Any] = {}
    if h_path.is_file():
        h_cfg = yaml.safe_load(read_text_bom_safe(h_path)) or {}

    decontam_cfg = h_cfg.get("decontamination") or {}
    kgram_size = int(decontam_cfg.get("normalized_token_kgram", 15))
    extract_io = bool(decontam_cfg.get("extract_test_io_fingerprints", True))
    raw_patterns = decontam_cfg.get("repo_name_block_patterns")
    if isinstance(raw_patterns, list) and raw_patterns:
        patterns = tuple(str(p) for p in raw_patterns if str(p).strip())
    else:
        patterns = (
            r"(?i)humaneval",
            r"(?i)mbpp",
            r"(?i)mceval",
            r"(?i)swe-agi",
            r"(?i)leetcode",
        )

    blocked_repos: set[str] = set()
    blocked_modules: set[str] = set()
    swe_tasks: tuple[str, ...] = ()

    if h_path.is_file():
        swe_block: SweAgiBlocklist = extract_swe_agi_blocklist(h_path, swe_agi_dir=swe_agi_dir)
        for r in swe_block.blocked_repos:
            slug = _extract_github_slug(r)
            if slug and slug not in _PROTECTED_STDLIB_SLUGS:
                blocked_repos.add(slug)
            elif slug in ("moonbitlang/swe-agi", "moonbitlang/swe-agi-eval"):
                blocked_repos.add(slug)
        for m in swe_block.blocked_modules:
            mslug = _normalize_module_slug(m)
            if mslug and mslug not in _PROTECTED_STDLIB_SLUGS:
                blocked_modules.add(mslug)
        swe_tasks = tuple(swe_block.task_names)

    if s_path.is_file():
        s_cfg = yaml.safe_load(read_text_bom_safe(s_path)) or {}
        for item in s_cfg.get("explicitly_excluded_repos") or []:
            if isinstance(item, Mapping):
                slug = _extract_github_slug(str(item.get("repo") or ""))
                if slug and slug not in _PROTECTED_STDLIB_SLUGS:
                    blocked_repos.add(slug)

    return DecontamPolicy(
        kgram_size=kgram_size,
        docstring_shingle_words=max(12, kgram_size),
        extract_test_io_fingerprints=extract_io,
        repo_name_block_patterns=patterns,
        blocked_github_repos=frozenset(blocked_repos),
        blocked_mooncakes_modules=frozenset(blocked_modules),
        swe_agi_task_names=swe_tasks,
    )


def _canonicalize_int_text(raw_digits: str) -> str:
    clean = raw_digits.replace("_", "").rstrip("LlUuNn")
    if not clean:
        return "0"
    sign = ""
    if clean[0] in "+-":
        if clean[0] == "-":
            sign = "-"
        clean = clean[1:]
    try:
        val = int(clean, 0)
    except ValueError:
        return sign + clean
    if val == 0:
        return "0"
    return f"{sign}{val}"


def _canonicalize_float_text(raw_num: str) -> str:
    clean = raw_num.replace("_", "").rstrip("Ff")
    try:
        val = float(clean)
    except ValueError:
        return clean
    if math.isnan(val) or math.isinf(val):
        return clean
    if val == 0.0:
        return "0"
    return f"{val:.12g}"


def _skip_interpolation_expr(text: str, start_idx: int) -> int:
    r"""Advance past `\{ ... }` starting right after `\{`, skipping nested braces, strings,
    char literals, and comments.
    """
    n = len(text)
    i = start_idx
    depth = 1
    while i < n and depth > 0:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if c == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            i += 1
            continue
        if c == "'":
            j = i + 1
            while j < n and j - i <= 12 and text[j] != "\n":
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "'":
                    j += 1
                    break
                j += 1
            i = j
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1
    return i


def _decode_escaped_segment(text: str, start_idx: int, *, stop_on_quote: bool) -> tuple[str, int]:
    """Decode a MoonBit string or `$|` interpolated line segment."""
    n = len(text)
    i = start_idx
    buf: list[str] = []
    simple_escapes = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "b": "\b",
        "f": "\f",
        '"': '"',
        "'": "'",
        "\\": "\\",
        "0": "\0",
    }

    while i < n:
        c = text[i]
        if stop_on_quote and c == '"':
            i += 1
            break
        if not stop_on_quote and c == "\n":
            break
        if c == "\\":
            if i + 1 < n and text[i + 1] == "{":
                buf.append("{}")
                i = _skip_interpolation_expr(text, i + 2)
                continue
            if i + 1 < n:
                esc = text[i + 1]
                if esc in simple_escapes:
                    buf.append(simple_escapes[esc])
                    i += 2
                    continue
                if esc == "x" and i + 3 < n and all(ch in "0123456789abcdefABCDEF" for ch in text[i + 2 : i + 4]):
                    buf.append(chr(int(text[i + 2 : i + 4], 16)))
                    i += 4
                    continue
                if esc == "o" and i + 4 < n and all(ch in "01234567" for ch in text[i + 2 : i + 5]):
                    buf.append(chr(int(text[i + 2 : i + 5], 8)))
                    i += 5
                    continue
                if esc == "u":
                    if i + 2 < n and text[i + 2] == "{":
                        rb = text.find("}", i + 3)
                        if rb != -1 and 1 <= rb - (i + 3) <= 6:
                            hex_str = text[i + 3 : rb]
                            if all(ch in "0123456789abcdefABCDEF" for ch in hex_str):
                                cp = int(hex_str, 16)
                                if 0 <= cp <= 0x10FFFF:
                                    if 0xD800 <= cp <= 0xDFFF:
                                        buf.append(f"\\u{{{cp:04x}}}")
                                    else:
                                        buf.append(chr(cp))
                                    i = rb + 1
                                    continue
                    elif i + 5 < n and all(ch in "0123456789abcdefABCDEF" for ch in text[i + 2 : i + 6]):
                        cp4 = int(text[i + 2 : i + 6], 16)
                        if 0xD800 <= cp4 <= 0xDBFF and i + 11 < n and text[i + 6 : i + 8] == "\\u":
                            low_hex = text[i + 8 : i + 12]
                            if all(ch in "0123456789abcdefABCDEF" for ch in low_hex):
                                low_cp = int(low_hex, 16)
                                if 0xDC00 <= low_cp <= 0xDFFF:
                                    scalar = 0x10000 + ((cp4 - 0xD800) << 10) + (low_cp - 0xDC00)
                                    buf.append(chr(scalar))
                                    i += 12
                                    continue
                        if 0xD800 <= cp4 <= 0xDFFF:
                            buf.append(f"\\u{{{cp4:04x}}}")
                        else:
                            buf.append(chr(cp4))
                        i += 6
                        continue
                buf.append(f"\\{esc}")
                i += 2
                continue
            i += 1
            continue
        buf.append(c)
        i += 1

    return "".join(buf), i


def tokenize_moonbit_for_decontam(source: str) -> list[LexToken]:
    """Lex MoonBit 1.0 (or pre-1.0) code into normalized tokens for k-gram & I/O analysis.

    - Strips line comments (`//`, `///`, `///|`) and block comments (`/* ... */`).
    - Normalizes legacy macro calls `assert_eq!(...)` -> `assert_eq(...)` and generic
      headers `fn [Type::]name[T](...)` -> `fn[T] [Type::]name(...)`.
    - Canonicalizes `Int32` <-> `Int`, `UInt32` <-> `UInt`, `Float32` <-> `Float`,
      `Float64` <-> `Double` so `moon fmt`-formatted code and raw unformatted code
      produce identical token streams.
    - Supports `#|` raw multiline strings (preserving exact post-`#|` spaces), `$|`
      interpolated multiline strings, trailing-dot floats (`1.`, `0.`), hyphenated
      package qualifiers (`@org-name/pkg-name.fn`), and statement-aware unary `-`.
    """
    text = _normalize_lf(source)
    n = len(text)
    i = 0
    raw_items: list[tuple[LexToken, bool]] = []  # (token, preceded_by_stmt_break)
    had_stmt_break = True

    while i < n:
        ch = text[i]

        if ch in " \t\r":
            i += 1
            continue

        if ch in "\n;":
            had_stmt_break = True
            i += 1
            continue

        # Line comments (`//`, `///`, `///|`)
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            had_stmt_break = True
            i = n if nl == -1 else nl + 1
            continue

        # Block comments (`/* ... */`)
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end_c = text.find("*/", i + 2)
            if end_c == -1:
                break
            if "\n" in text[i + 2 : end_c]:
                had_stmt_break = True
            i = end_c + 2
            continue

        # Multiline `#|` raw string or `$|` interpolated string (preserving exact content after `|`)
        if ch in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            ml_lines: list[str] = []
            while i < n:
                prefix_ch = text[i]
                nl = text.find("\n", i + 2)
                seg_end = n if nl == -1 else nl
                if prefix_ch == "#":
                    ml_lines.append(text[i + 2 : seg_end])
                else:
                    decoded_line, _ = _decode_escaped_segment(
                        text[i + 2 : seg_end], 0, stop_on_quote=False
                    )
                    ml_lines.append(decoded_line)
                if nl == -1:
                    i = n
                    break
                next_i = nl + 1
                while next_i < n and text[next_i] in " \t":
                    next_i += 1
                if next_i + 1 < n and text[next_i] in ("#", "$") and text[next_i + 1] == "|":
                    i = next_i
                else:
                    i = nl + 1
                    break
            raw_items.append((LexToken("STR", "\n".join(ml_lines)), had_stmt_break))
            had_stmt_break = True
            continue

        # Attribute lines like `#derive(...)` or `#deprecated(...)`
        if ch == "#" and i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "["):
            nl = text.find("\n", i + 1)
            had_stmt_break = True
            i = n if nl == -1 else nl + 1
            continue

        # Byte string or byte literal (`b"..."` / `b'...'`)
        if ch == "b" and i + 1 < n and text[i + 1] in ('"', "'"):
            i += 1
            ch = text[i]

        # Double-quoted string literal
        if ch == '"':
            decoded_str, next_idx = _decode_escaped_segment(text, i + 1, stop_on_quote=True)
            raw_items.append((LexToken("STR", decoded_str), had_stmt_break))
            had_stmt_break = False
            i = next_idx
            continue

        # Character literal `'a'` or `'\n'`
        if ch == "'":
            j = i + 1
            buf_c: list[str] = []
            closed = False
            while j < n and j - i <= 12:
                if text[j] == "\\" and j + 1 < n:
                    buf_c.append(text[j : j + 2])
                    j += 2
                    continue
                if text[j] == "'":
                    closed = True
                    j += 1
                    break
                if text[j] == "\n":
                    break
                buf_c.append(text[j])
                j += 1
            if closed:
                raw_items.append((LexToken("CHAR", "".join(buf_c)), had_stmt_break))
                had_stmt_break = False
                i = j
                continue
            raw_items.append((LexToken("PUNCT", "'"), had_stmt_break))
            had_stmt_break = False
            i += 1
            continue

        # Numeric literal (hex/bin/oct/dec int or float, including trailing-dot `1.` / `0.`)
        if ch.isdigit():
            j = i
            is_float = False
            if ch == "0" and j + 1 < n and text[j + 1] in "xXbBoO":
                j += 2
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
            else:
                while j < n and (text[j].isdigit() or text[j] == "_"):
                    j += 1
                if j < n and text[j] == ".":
                    after_dot = text[j + 1] if j + 1 < n else ""
                    # `1..10` range (`..`) and `1.to_string()` method calls stay INT; `1.`, `1.0`, `1.e-5` are FLOAT
                    is_range_dot = after_dot == "."
                    is_method_dot = (
                        bool(after_dot)
                        and (after_dot.isalpha() or after_dot == "_")
                        and after_dot not in "eEfF"
                    )
                    if not is_range_dot and not is_method_dot:
                        is_float = True
                        j += 1
                        while j < n and (text[j].isdigit() or text[j] == "_"):
                            j += 1
                if j < n and text[j] in "eE":
                    k = j + 1
                    if k < n and text[k] in "+-":
                        k += 1
                    if k < n and text[k].isdigit():
                        is_float = True
                        j = k + 1
                        while j < n and (text[j].isdigit() or text[j] == "_"):
                            j += 1
                while j < n and text[j] in "LlUuNnFf":
                    if text[j] in "Ff":
                        is_float = True
                    j += 1
            lit = text[i:j]
            tok_num = (
                LexToken("FLOAT", _canonicalize_float_text(lit))
                if is_float
                else LexToken("INT", _canonicalize_int_text(lit))
            )
            raw_items.append((tok_num, had_stmt_break))
            had_stmt_break = False
            i = j
            continue

        # Package qualifier `@org-name/pkg-name.symbol` -> strip qualifier so `@pkg.fn` == `fn`
        if ch == "@" and i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "_"):
            j = i + 1
            while j < n:
                cj = text[j]
                if cj.isalnum() or cj in "_/":
                    j += 1
                elif cj == "-" and j + 1 < n and (text[j + 1].isalnum() or text[j + 1] == "_"):
                    j += 1
                else:
                    break
            if j < n and text[j] == ".":
                i = j + 1
                continue
            i = j
            continue

        # Identifiers / Keywords / Builtin Types
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            ident = text[i:j]

            # Upgrade legacy `macro!(...)` -> `macro(...)`
            k = j
            while k < n and text[k] in " \t":
                k += 1
            if k < n and text[k] == "!":
                m = k + 1
                while m < n and text[m] in " \t":
                    m += 1
                if m < n and text[m] == "(":
                    j = k + 1

            if ident in ("true", "false"):
                tok_id = LexToken("BOOL", ident)
            elif ident in _MOONBIT_KEYWORDS:
                tok_id = LexToken("KW", ident)
            elif ident in _CANONICAL_TYPE_ALIASES:
                tok_id = LexToken("TYPE", _CANONICAL_TYPE_ALIASES[ident])
            elif ident[0].isupper():
                tok_id = LexToken("UIDENT", ident)
            else:
                tok_id = LexToken("LIDENT", ident)

            raw_items.append((tok_id, had_stmt_break))
            had_stmt_break = False
            i = j
            continue

        # Multi-character operators
        matched_op: str | None = None
        for op in _MULTI_CHAR_OPS:
            if text.startswith(op, i):
                matched_op = op
                break
        if matched_op is not None:
            raw_items.append((LexToken("OP", matched_op), had_stmt_break))
            had_stmt_break = False
            i += len(matched_op)
            continue

        # Single-character operators and punctuation
        if ch in "+-*/%=<>!&|^":
            raw_items.append((LexToken("OP", ch), had_stmt_break))
        else:
            raw_items.append((LexToken("PUNCT", ch), had_stmt_break))
        had_stmt_break = False
        i += 1

    # Post-pass:
    #  1) Canonicalize legacy generic headers `fn [Type::]name[T](` -> `fn[T] [Type::]name(`
    #  2) Merge unary `-` onto numeric literals (including statement-leading `-1` after `}` or `)`)
    normalized: list[LexToken] = []
    idx = 0
    total = len(raw_items)
    while idx < total:
        tok, stmt_break = raw_items[idx]
        if tok.kind == "KW" and tok.value == "fn":
            # Match either `fn LIDENT [` or `fn (UIDENT|TYPE) :: LIDENT [`
            fn_target_end = -1
            if (
                idx + 2 < total
                and raw_items[idx + 1][0].kind == "LIDENT"
                and raw_items[idx + 2][0].value == "["
            ):
                fn_target_end = idx + 2
            elif (
                idx + 4 < total
                and raw_items[idx + 1][0].kind in ("UIDENT", "TYPE")
                and raw_items[idx + 2][0].value == "::"
                and raw_items[idx + 3][0].kind == "LIDENT"
                and raw_items[idx + 4][0].value == "["
            ):
                fn_target_end = idx + 4

            if fn_target_end != -1:
                b_depth = 1
                end_b = fn_target_end + 1
                while end_b < total and b_depth > 0:
                    if raw_items[end_b][0].value == "[":
                        b_depth += 1
                    elif raw_items[end_b][0].value == "]":
                        b_depth -= 1
                    end_b += 1
                if b_depth == 0 and end_b < total and raw_items[end_b][0].value == "(":
                    normalized.append(tok)
                    normalized.extend(t for t, _ in raw_items[fn_target_end:end_b])
                    normalized.extend(t for t, _ in raw_items[idx + 1 : fn_target_end])
                    idx = end_b
                    continue

        if (
            tok.kind == "OP"
            and tok.value == "-"
            and idx + 1 < total
            and raw_items[idx + 1][0].kind in ("INT", "FLOAT")
            and not raw_items[idx + 1][1]
        ):
            prev = normalized[-1] if normalized else None
            is_unary = (
                prev is None
                or stmt_break
                or (prev.kind == "PUNCT" and prev.value in ("(", "[", "{", ",", ":", "?"))
                or (prev.kind == "OP")
                or (prev.kind == "KW" and prev.value in ("return", "let", "const", "if", "else", "raise"))
            )
            if is_unary:
                nxt = raw_items[idx + 1][0]
                neg_val = (
                    nxt.value
                    if nxt.value in ("0", "-0") or nxt.value.startswith("-")
                    else f"-{nxt.value}"
                )
                normalized.append(LexToken(nxt.kind, neg_val))
                idx += 2
                continue

        normalized.append(tok)
        idx += 1

    return normalized


_ALGO_FLOW_KEYWORDS: frozenset[str] = frozenset(
    {
        "let",
        "const",
        "mut",
        "if",
        "else",
        "match",
        "is",
        "guard",
        "for",
        "in",
        "while",
        "loop",
        "break",
        "continue",
        "return",
        "raise",
        "try",
        "catch",
    }
)


def _is_informative_window(window: Sequence[LexToken]) -> bool:
    """Filter out zero-specificity windows such as bare generic function signatures
    (`pub fn f(a : Int, b : Int) -> Int {`), pure small-integer array literals
    (`[0, 0, 0, 0, 0, 0, 0, 0]` / `[1, 2, 3, 4, 5, 6, 7, 8]`), or low-entropy
    assertion boilerplate (`assert_eq(f(""), false)`) that belongs to Layer 3 suite matching.
    """
    non_punct = sum(1 for tok in window if tok.kind != "PUNCT")
    if non_punct < 7:
        return False

    has_algo_flow = any(tok.kind == "KW" and tok.value in _ALGO_FLOW_KEYWORDS for tok in window)
    assert_count = sum(
        1 for tok in window if tok.kind == "LIDENT" and tok.value in _ASSERT_MACROS
    )

    # Pure literal tables / constant arrays with < 2 identifier/keyword/operator tokens
    # (e.g. `[0, 0, 0, 0, 0, 0, 0, 0]` or `[1, 2, 3, 4, 5, 6, 7, 8]`) are NOT algorithmic k-grams
    # unless they embed a high-entropy constant (`|n| >= 1000` non-round int or long string).
    structural_tokens = sum(
        1 for tok in window if tok.kind in ("LIDENT", "UIDENT", "KW", "OP")
    )
    if not has_algo_flow and structural_tokens < 2:
        has_rare_constant = False
        for tok in window:
            if tok.kind == "STR" and len(tok.value.strip()) >= 12:
                has_rare_constant = True
                break
            if tok.kind == "INT":
                try:
                    iv = abs(int(tok.value))
                    if iv >= 1000 and iv not in _ROUND_COMMON_INTS:
                        has_rare_constant = True
                        break
                except ValueError:
                    pass
        if not has_rare_constant:
            return False

    # Assertion-dominated windows without real branching/looping control flow (`if`/`while`/`for`/`match`)
    # must carry high-specificity literals; otherwise Layer 3 `test_io_fingerprint` suite matching handles them.
    has_branch_or_loop = any(
        tok.kind == "KW"
        and tok.value in ("if", "else", "match", "is", "guard", "for", "in", "while", "loop", "return")
        for tok in window
    )
    if assert_count > 0 and not has_branch_or_loop:
        if not is_high_specificity_io_tuple(_collect_literal_atoms(window)):
            return False

    for tok in window:
        if tok.kind in ("INT", "FLOAT", "STR", "CHAR", "BOOL"):
            return True
        if tok.kind in ("KW", "OP", "LIDENT") and tok.value in _BODY_SIGNAL_TOKENS:
            return True
    return False


def _canonicalize_window(window: Sequence[LexToken]) -> str:
    """Apply window-local Alpha-renaming so arbitrary identifier/type renaming maps to
    identical canonical k-grams regardless of position inside a file.
    """
    lident_map: dict[str, str] = {}
    uident_map: dict[str, str] = {}
    parts: list[str] = []

    for tok in window:
        if tok.kind == "LIDENT":
            if tok.value in _PRESERVED_LIDENTS:
                parts.append(tok.value)
            else:
                mapped = lident_map.get(tok.value)
                if mapped is None:
                    mapped = f"$v{len(lident_map)}"
                    lident_map[tok.value] = mapped
                parts.append(mapped)
        elif tok.kind == "UIDENT":
            mapped_t = uident_map.get(tok.value)
            if mapped_t is None:
                mapped_t = f"$T{len(uident_map)}"
                uident_map[tok.value] = mapped_t
            parts.append(mapped_t)
        elif tok.kind == "INT":
            parts.append(f"I:{tok.value}")
        elif tok.kind == "FLOAT":
            parts.append(f"F:{tok.value}")
        elif tok.kind == "STR":
            if len(tok.value) > 24:
                s_hash = hashlib.sha256(
                    tok.value.encode("utf-8", errors="surrogatepass")
                ).hexdigest()[:12]
                parts.append(f"S:{s_hash}")
            else:
                parts.append(f"S:{tok.value}")
        elif tok.kind == "CHAR":
            parts.append(f"C:{tok.value}")
        elif tok.kind == "BOOL":
            parts.append(f"B:{tok.value}")
        else:
            parts.append(tok.value)

    return " ".join(parts)


def _extract_alpha_kgrams_from_tokens(
    tokens: Sequence[LexToken],
    k: int = 15,
    *,
    filter_generic_signatures: bool = True,
) -> set[str]:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(tokens) < k:
        return set()
    out: set[str] = set()
    for start in range(len(tokens) - k + 1):
        win = tokens[start : start + k]
        if filter_generic_signatures and not _is_informative_window(win):
            continue
        out.add(_canonicalize_window(win))
    return out


def _extract_alpha_kgrams_with_prefixes_from_tokens(
    tokens: Sequence[LexToken],
    k: int = 15,
    prefix_len: int = 4,
    *,
    filter_generic_signatures: bool = True,
) -> tuple[set[str], set[str]]:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(tokens) < k:
        return set(), set()
    plen = min(max(1, prefix_len), k)
    out: set[str] = set()
    prefixes: set[str] = set()
    for start in range(len(tokens) - k + 1):
        win = tokens[start : start + k]
        if filter_generic_signatures and not _is_informative_window(win):
            continue
        out.add(_canonicalize_window(win))
        prefixes.add(_canonicalize_window(win[:plen]))
    return out, prefixes


def extract_alpha_kgrams(
    source: str,
    k: int = 15,
    *,
    filter_generic_signatures: bool = True,
) -> set[str]:
    """Extract window-local Alpha-normalized `k`-token k-grams from MoonBit code."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    tokens = tokenize_moonbit_for_decontam(source)
    return _extract_alpha_kgrams_from_tokens(
        tokens,
        k=k,
        filter_generic_signatures=filter_generic_signatures,
    )


def extract_docstring_shingles(source: str, shingle_words: int = 15) -> set[str]:
    """Extract normalized multi-word docstring shingles from `///` comment blocks.

    Pairs each contiguous `///` block with its immediately following `fn` or
    `Type::method` declaration so function-name references inside any block in a
    multi-function file are replaced with `$fn`.
    """
    lines = _normalize_lf(source).splitlines()
    blocks: list[tuple[list[str], str]] = []
    cur: list[str] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("///"):
            body = stripped[3:].lstrip("|").strip()
            if body and not body.startswith(">>>"):
                cur.append(body)
        else:
            if cur:
                lookahead = "\n".join(lines[idx : min(len(lines), idx + 4)])
                m_fn = _FOLLOWING_FN_NAME_RE.search(lookahead)
                fn_name = m_fn.group(1).lower() if m_fn else ""
                blocks.append((cur, fn_name))
                cur = []
    if cur:
        blocks.append((cur, ""))

    shingles: set[str] = set()
    for blk_lines, fn_name in blocks:
        prose = " ".join(blk_lines).lower()
        words = re.findall(r"[a-z0-9_]+", prose)
        if fn_name:
            words = ["$fn" if w == fn_name else w for w in words]
        if len(words) < shingle_words:
            continue
        for idx in range(len(words) - shingle_words + 1):
            shingles.add(" ".join(words[idx : idx + shingle_words]))
    return shingles


def _collect_literal_atoms(tokens: Sequence[LexToken]) -> list[str]:
    atoms: list[str] = []
    for tok in tokens:
        if tok.kind == "INT":
            atoms.append(f"I:{tok.value}")
        elif tok.kind == "FLOAT":
            atoms.append(f"F:{tok.value}")
        elif tok.kind == "BOOL":
            atoms.append(f"B:{tok.value}")
        elif tok.kind == "CHAR":
            atoms.append(f"C:{tok.value}")
        elif tok.kind == "STR":
            if len(tok.value) <= 128:
                atoms.append(f"S:{tok.value}")
            else:
                digest = hashlib.sha256(
                    tok.value.encode("utf-8", errors="surrogatepass")
                ).hexdigest()[:16]
                atoms.append(f"SH:{digest}")
    return atoms


def _split_top_level_call_args(tokens: Sequence[LexToken]) -> list[list[LexToken]]:
    args: list[list[LexToken]] = []
    cur: list[LexToken] = []
    depth = 0
    for tok in tokens:
        if tok.kind == "PUNCT" and tok.value in ("(", "[", "{"):
            depth += 1
            cur.append(tok)
        elif tok.kind == "PUNCT" and tok.value in (")", "]", "}"):
            if depth > 0:
                depth -= 1
            cur.append(tok)
        elif tok.kind == "PUNCT" and tok.value == "," and depth == 0:
            args.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        args.append(cur)
    return args


def _strip_arg_label(arg_tokens: Sequence[LexToken]) -> tuple[str | None, list[LexToken]]:
    if (
        len(arg_tokens) >= 2
        and arg_tokens[0].kind in ("LIDENT", "KW")
        and arg_tokens[1].kind == "OP"
        and arg_tokens[1].value == "="
    ):
        return arg_tokens[0].value, list(arg_tokens[2:])
    return None, list(arg_tokens)


def _strip_outer_parens(tokens: Sequence[LexToken]) -> list[LexToken]:
    cur = list(tokens)
    while (
        len(cur) >= 2
        and cur[0].kind == "PUNCT"
        and cur[0].value == "("
        and cur[-1].kind == "PUNCT"
        and cur[-1].value == ")"
    ):
        depth = 0
        closes_at_end_only = True
        for idx, t in enumerate(cur):
            if t.kind == "PUNCT" and t.value == "(":
                depth += 1
            elif t.kind == "PUNCT" and t.value == ")":
                depth -= 1
                if depth == 0 and idx < len(cur) - 1:
                    closes_at_end_only = False
                    break
        if closes_at_end_only and depth == 0:
            cur = cur[1:-1]
        else:
            break
    return cur


def _expand_let_bindings(
    expr_tokens: Sequence[LexToken],
    let_bindings: Mapping[str, list[LexToken]],
) -> list[LexToken]:
    unwrapped = _strip_outer_parens(expr_tokens)
    if len(unwrapped) == 1 and unwrapped[0].kind == "LIDENT" and unwrapped[0].value in let_bindings:
        return list(let_bindings[unwrapped[0].value])
    # Also expand e.g. `actual.length()` or `!actual` when `actual` was bound via `let`
    out: list[LexToken] = []
    for idx, t in enumerate(expr_tokens):
        prev_is_dot = idx > 0 and expr_tokens[idx - 1].value == "."
        if not prev_is_dot and t.kind == "LIDENT" and t.value in let_bindings:
            out.extend(let_bindings[t.value])
        else:
            out.append(t)
    return out


def _has_call_or_user_ident(tokens: Sequence[LexToken]) -> bool:
    for t in tokens:
        if t.kind in ("LIDENT", "UIDENT") and t.value not in _PRESERVED_LIDENTS:
            return True
    return False


def _order_call_then_expected_lits(
    lhs_toks: Sequence[LexToken],
    rhs_toks: Sequence[LexToken],
) -> list[str]:
    """Canonicalize `assert_eq(expected, fn(input))` and `assert_eq(fn(input), expected)`
    so call/input literals always precede pure expected-value literals.
    """
    lhs_has_call = _has_call_or_user_ident(lhs_toks)
    rhs_has_call = _has_call_or_user_ident(rhs_toks)
    lhs_lits = _collect_literal_atoms(lhs_toks)
    rhs_lits = _collect_literal_atoms(rhs_toks)
    if rhs_has_call and not lhs_has_call:
        return rhs_lits + lhs_lits
    return lhs_lits + rhs_lits


def _extract_piped_lhs_expr(tokens: Sequence[LexToken], pipe_idx: int) -> list[LexToken]:
    """Extract `<lhs_expr>` immediately preceding `|>` at `pipe_idx`."""
    j = pipe_idx - 1
    p_depth = 0
    b_depth = 0
    while j >= 0:
        t = tokens[j]
        if t.kind == "PUNCT" and t.value == ")":
            p_depth += 1
        elif t.kind == "PUNCT" and t.value == "(":
            if p_depth == 0:
                break
            p_depth -= 1
        elif t.kind == "PUNCT" and t.value == "]":
            b_depth += 1
        elif t.kind == "PUNCT" and t.value == "[":
            if b_depth == 0:
                break
            b_depth -= 1
        elif p_depth == 0 and b_depth == 0:
            if t.kind == "PUNCT" and t.value in ("{", "}", ","):
                break
            if t.kind == "KW" and t.value in ("test", "fn", "let", "const", "mut", "return", "if", "else", "while", "for"):
                break
            if t.kind == "OP" and t.value == "=":
                break
            if t.kind == "LIDENT" and t.value in _ASSERT_MACROS:
                break
        j -= 1
    return list(tokens[j + 1 : pipe_idx])


def _consume_let_rhs(tokens: Sequence[LexToken], start_idx: int) -> tuple[list[LexToken], int]:
    """Consume a simple single-statement `let x = <rhs>` expression up to the next statement start."""
    n = len(tokens)
    k = start_idx
    depth = 0
    while k < n:
        t = tokens[k]
        if t.kind == "PUNCT" and t.value in ("(", "[", "{"):
            depth += 1
            k += 1
            continue
        if t.kind == "PUNCT" and t.value in (")", "]", "}"):
            if depth == 0:
                break
            depth -= 1
            k += 1
            continue
        if depth == 0 and k > start_idx:
            prev = tokens[k - 1]
            prev_can_end_expr = (
                prev.kind in ("INT", "FLOAT", "STR", "CHAR", "BOOL", "LIDENT", "UIDENT")
                or (prev.kind == "PUNCT" and prev.value in (")", "]", "}"))
            )
            cur_continues_expr = (
                (t.kind == "PUNCT" and t.value in ("(", "[", "."))
                or t.kind == "OP"
            )
            if prev_can_end_expr and not cur_continues_expr:
                break
            if t.kind == "KW" and t.value in ("let", "const", "test", "fn", "pub", "if", "while", "for", "return"):
                break
        k += 1
    return list(tokens[start_idx:k]), k


def _extract_test_io_assertion_groups_from_tokens(
    tokens: Sequence[LexToken],
    source: str,
) -> list[tuple[tuple[str, ...], ...]]:
    """Internal token-reusing implementation of `extract_test_io_assertion_groups`."""
    groups: list[tuple[tuple[str, ...], ...]] = []

    def _emit_group(candidates: Iterable[Sequence[str]]) -> None:
        uniq: list[tuple[str, ...]] = []
        seen_local: set[tuple[str, ...]] = set()
        for cand in candidates:
            tup = tuple(cand)
            if len(tup) >= 2 and tup not in seen_local:
                seen_local.add(tup)
                uniq.append(tup)
        if uniq:
            groups.append(tuple(uniq))

    n = len(tokens)
    let_bindings: dict[str, list[LexToken]] = {}
    i = 0

    while i < n:
        tok = tokens[i]

        # Reset local `let` map at top-level `test` / `fn` boundaries
        if tok.kind == "KW" and tok.value in ("test", "fn"):
            let_bindings.clear()
            i += 1
            continue

        # Record simple `let [mut] <ident> [: Type] = <rhs>` bindings for two-line assertions
        if tok.kind == "KW" and tok.value in ("let", "const"):
            j = i + 1
            if j < n and tokens[j].kind == "KW" and tokens[j].value == "mut":
                j += 1
            if j < n and tokens[j].kind == "LIDENT":
                var_name = tokens[j].value
                eq_idx = j + 1
                t_depth = 0
                while eq_idx < n and eq_idx - j <= 16:
                    if tokens[eq_idx].kind == "PUNCT" and tokens[eq_idx].value == "[":
                        t_depth += 1
                    elif tokens[eq_idx].kind == "PUNCT" and tokens[eq_idx].value == "]":
                        t_depth = max(0, t_depth - 1)
                    elif t_depth == 0 and tokens[eq_idx].kind == "OP" and tokens[eq_idx].value == "=":
                        break
                    elif t_depth == 0 and tokens[eq_idx].kind == "PUNCT" and tokens[eq_idx].value in ("{", ";"):
                        eq_idx = n
                        break
                    eq_idx += 1
                if eq_idx < n and tokens[eq_idx].kind == "OP" and tokens[eq_idx].value == "=":
                    rhs_toks, next_pos = _consume_let_rhs(tokens, eq_idx + 1)
                    if rhs_toks:
                        let_bindings[var_name] = rhs_toks
                    i = max(i + 1, next_pos)
                    continue

        if tok.kind == "LIDENT" and tok.value in _ASSERT_MACROS:
            macro = tok.value
            piped_lhs: list[LexToken] = []
            if i >= 2 and tokens[i - 1].kind == "OP" and tokens[i - 1].value == "|>":
                piped_lhs = _extract_piped_lhs_expr(tokens, i - 1)

            has_call_parens = (
                i + 1 < n and tokens[i + 1].kind == "PUNCT" and tokens[i + 1].value == "("
            )
            if has_call_parens:
                depth = 1
                k = i + 2
                while k < n and depth > 0:
                    if tokens[k].kind == "PUNCT" and tokens[k].value == "(":
                        depth += 1
                    elif tokens[k].kind == "PUNCT" and tokens[k].value == ")":
                        depth -= 1
                    k += 1
                inner = tokens[i + 2 : max(i + 2, k - 1)]
                raw_args = _split_top_level_call_args(inner) if inner else []
                next_i = k
            elif piped_lhs and macro in (
                "assert_true",
                "assert_false",
                "inspect",
                "json_inspect",
                "debug_inspect",
            ):
                raw_args = []
                next_i = i + 1
            else:
                i += 1
                continue

            positional_args: list[list[LexToken]] = []
            labeled_args: dict[str, list[LexToken]] = {}
            if piped_lhs:
                positional_args.append(piped_lhs)

            for r_arg in raw_args:
                lbl, val_toks = _strip_arg_label(r_arg)
                if lbl is None:
                    positional_args.append(val_toks)
                elif lbl not in _IGNORED_ASSERT_LABELS:
                    labeled_args[lbl] = val_toks

            if macro in ("assert_eq", "assert_not_eq", "assert_ne") and len(positional_args) >= 2:
                lhs_exp = _expand_let_bindings(positional_args[0], let_bindings)
                rhs_exp = _expand_let_bindings(positional_args[1], let_bindings)
                _emit_group([_order_call_then_expected_lits(lhs_exp, rhs_exp)])
            elif macro in ("assert_true", "assert_false") and len(positional_args) >= 1:
                expr_toks = _strip_outer_parens(_expand_let_bindings(positional_args[0], let_bindings))
                expected_bool = "B:true" if macro == "assert_true" else "B:false"
                if expr_toks and expr_toks[0].kind == "OP" and expr_toks[0].value == "!":
                    expected_bool = "B:false" if expected_bool == "B:true" else "B:true"
                    expr_toks = _strip_outer_parens(expr_toks[1:])
                elif (
                    len(expr_toks) >= 2
                    and expr_toks[0].kind == "LIDENT"
                    and expr_toks[0].value == "not"
                    and expr_toks[1].value == "("
                ):
                    expected_bool = "B:false" if expected_bool == "B:true" else "B:true"

                eq_split_idx = -1
                eq_op = ""
                p_depth = 0
                for idx_e, et in enumerate(expr_toks):
                    if et.kind == "PUNCT" and et.value in ("(", "[", "{"):
                        p_depth += 1
                    elif et.kind == "PUNCT" and et.value in (")", "]", "}"):
                        p_depth = max(0, p_depth - 1)
                    elif p_depth == 0 and et.kind == "OP" and et.value in ("==", "!="):
                        eq_split_idx = idx_e
                        eq_op = et.value
                        break

                if eq_split_idx != -1 and not (eq_op == "!=" and expected_bool == "B:false"):
                    lhs_e = _expand_let_bindings(expr_toks[:eq_split_idx], let_bindings)
                    rhs_e = _expand_let_bindings(expr_toks[eq_split_idx + 1 :], let_bindings)
                    _emit_group([_order_call_then_expected_lits(lhs_e, rhs_e)])
                else:
                    in_lits = _collect_literal_atoms(expr_toks)
                    if in_lits:
                        _emit_group([[*in_lits, expected_bool]])
            elif macro in ("inspect", "json_inspect", "debug_inspect") and len(positional_args) >= 1:
                target_exp = _expand_let_bindings(positional_args[0], let_bindings)
                in_lits = _collect_literal_atoms(target_exp)
                content_toks = labeled_args.get("content")
                if content_toks is None and len(positional_args) >= 2:
                    content_toks = positional_args[1]
                if content_toks is not None:
                    unwrapped_content = _strip_outer_parens(content_toks)
                    out_lits = _collect_literal_atoms(unwrapped_content)
                    aliases: list[list[str]] = [in_lits + out_lits]
                    if len(unwrapped_content) == 1 and unwrapped_content[0].kind == "STR":
                        parsed_inner = _collect_literal_atoms(
                            tokenize_moonbit_for_decontam(unwrapped_content[0].value)
                        )
                        if parsed_inner:
                            aliases.append(in_lits + parsed_inner)
                    _emit_group(aliases)

            i = next_i
            continue

        i += 1

    # Also extract `/// >>> call(...)\n/// expected` doctest pairs from docstrings
    if ">>>" in source:
        lines = _normalize_lf(source).splitlines()
        ln_idx = 0
        while ln_idx < len(lines):
            s = lines[ln_idx].strip()
            if s.startswith("///"):
                body = s[3:].lstrip("|").strip()
                if body.startswith(">>>"):
                    call_expr = body[3:].strip()
                    if ln_idx + 1 < len(lines):
                        nxt = lines[ln_idx + 1].strip()
                        if nxt.startswith("///"):
                            exp_expr = nxt[3:].lstrip("|").strip()
                            if exp_expr and not exp_expr.startswith(">>>"):
                                in_lits = _collect_literal_atoms(tokenize_moonbit_for_decontam(call_expr))
                                out_lits = _collect_literal_atoms(tokenize_moonbit_for_decontam(exp_expr))
                                _emit_group([in_lits + out_lits])
                                ln_idx += 2
                                continue
            ln_idx += 1

    return groups


def extract_test_io_assertion_groups(source: str) -> list[tuple[tuple[str, ...], ...]]:
    """Extract logical test assertions, where each assertion returns one or more equivalent
    constant literal tuple aliases (e.g. `inspect(f(2), content="false")` emits ONE group
    containing both `('I:2', 'S:false')` and `('I:2', 'B:false')` so multi-assertion suite
    sizes are never double-counted).
    """
    tokens = tokenize_moonbit_for_decontam(source)
    return _extract_test_io_assertion_groups_from_tokens(tokens, source)


def _extract_test_io_fingerprints_from_tokens(
    tokens: Sequence[LexToken],
    source: str,
) -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for grp in _extract_test_io_assertion_groups_from_tokens(tokens, source):
        for tup in grp:
            if tup not in seen:
                seen.add(tup)
                out.append(tup)
    return out


def extract_test_io_fingerprints(source: str) -> list[tuple[str, ...]]:
    """Flatten unique test I/O constant literal tuples across all extracted assertion groups."""
    out: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for grp in extract_test_io_assertion_groups(source):
        for tup in grp:
            if tup not in seen:
                seen.add(tup)
                out.append(tup)
    return out


def is_high_specificity_io_tuple(io_tuple: Sequence[str]) -> bool:
    """Return True only when a single test I/O constant tuple carries genuine literal
    entropy, avoiding false positives on common small-int/placeholder stdlib unit tests
    (such as `"abc".length() == 3` or `[1, 2, 3].rev() == [3, 2, 1]`).
    """
    if len(io_tuple) < 2:
        return False

    non_placeholder_strings = 0
    distinctive_atoms = 0
    medium_ints = 0

    for atom in io_tuple:
        if atom.startswith("SH:"):
            return True
        if atom.startswith("S:"):
            s_val = atom[2:].strip()
            s_low = s_val.lower()
            if s_low in _COMMON_PLACEHOLDER_STRINGS_LOWER:
                continue
            if len(s_val) >= 8:
                return True
            if len(s_val) >= 4:
                non_placeholder_strings += 1
                distinctive_atoms += 1
            elif len(s_val) >= 2:
                distinctive_atoms += 1
        elif atom.startswith("I:"):
            try:
                ival = abs(int(atom[2:]))
            except ValueError:
                continue
            if ival >= 100 and ival not in _ROUND_COMMON_INTS:
                return True
            if ival >= 13 and ival not in _ROUND_COMMON_INTS:
                medium_ints += 1
                distinctive_atoms += 1
        elif atom.startswith("F:"):
            f_txt = atom[2:].lstrip("-")
            if "." in f_txt:
                frac = f_txt.split(".", 1)[1]
                if frac not in ("0", "5", "25", "75", "1", "2"):
                    return True
                distinctive_atoms += 1

    # e.g. `("1234", "cege")` (non-placeholder 4+ char output paired with another distinct literal)
    if non_placeholder_strings >= 1 and len(io_tuple) >= 2:
        distinct_non_trivial_strings = {
            a[2:].strip().lower()
            for a in io_tuple
            if a.startswith("S:") and a[2:].strip().lower() not in _TRIVIAL_STRINGS_LOWER
        }
        has_second_distinct_string_or_med_int = (
            len(distinct_non_trivial_strings) >= 2 or medium_ints >= 1
        )
        if has_second_distinct_string_or_med_int:
            return True

    if len(io_tuple) >= 8 and (medium_ints >= 1 or (distinctive_atoms >= 1 and len(set(io_tuple)) >= 6)):
        return True

    return len(io_tuple) >= 4 and distinctive_atoms >= 3


def _tuple_has_suite_signal(io_tuple: Sequence[str]) -> bool:
    """Return True when an assertion tuple has enough signal beyond ultra-common `{0, 1, -1, 2, bool, placeholder}`
    to anchor a tiny 2-assertion `suite_match(2/2)` or `suite_match(2/3)` without birthday-paradox collisions.
    """
    for atom in io_tuple:
        if atom.startswith(("SH:", "F:", "C:")):
            return True
        if atom.startswith("S:"):
            s_low = atom[2:].strip().lower()
            if s_low not in _COMMON_PLACEHOLDER_STRINGS_LOWER:
                return True
        elif atom.startswith("I:"):
            try:
                if abs(int(atom[2:])) >= 3:
                    return True
            except ValueError:
                pass
    return False


def _close_unbalanced_braces_for_fmt(snippet: str) -> tuple[str, bool]:
    """Close unclosed top-level `{` in benchmark prompt stubs so `moon fmt` can parse & format them."""
    tokens = tokenize_moonbit_for_decontam(snippet)
    depth = 0
    for tok in tokens:
        if tok.kind == "PUNCT" and tok.value == "{":
            depth += 1
        elif tok.kind == "PUNCT" and tok.value == "}":
            depth = max(0, depth - 1)
    if depth <= 0:
        return snippet, False
    closing = f'\n  ignore("{_HOLD_STUB_SENTINEL}")\n' + ("}\n" * depth)
    return snippet.rstrip() + closing, True


def _strip_fmt_stub(formatted: str) -> str:
    if _HOLD_STUB_SENTINEL not in formatted:
        return formatted
    lines = formatted.splitlines()
    cut_idx = -1
    for idx, ln in enumerate(lines):
        if _HOLD_STUB_SENTINEL in ln:
            cut_idx = idx
            break
    if cut_idx == -1:
        return formatted
    return "\n".join(lines[:cut_idx]).rstrip() + "\n"


def batch_moon_fmt_snippets(
    snippets: Sequence[str],
    *,
    bridge: MbtCoreBridge | None = None,
    timeout_sec: float = 30.0,
) -> list[str]:
    """Format a batch of MoonBit snippets in a single `mbt_core` batch migration +
    single `moon -C <tmpdir> fmt` invocation.
    """
    if not snippets:
        return []

    norm_list = [
        _LEGACY_GENERIC_HEADER_RE.sub(r"\1fn\3 \2(", _normalize_lf(raw))
        for raw in snippets
    ]

    migrated_list = list(norm_list)
    try:
        active_bridge = bridge or MbtCoreBridge()
        reqs = [
            {"id": str(idx), "op": "migrate_assertions", "content": txt}
            for idx, txt in enumerate(norm_list)
        ]
        resps = active_bridge.execute_batch(reqs, timeout_sec=timeout_sec)
        by_id = {str(r.get("id")): r for r in resps}
        for idx in range(len(norm_list)):
            resp = by_id.get(str(idx))
            if resp and resp.get("ok") and isinstance(resp.get("result"), Mapping):
                mig_src = resp["result"].get("migrated_source")
                if isinstance(mig_src, str):
                    migrated_list[idx] = mig_src
    except (FileNotFoundError, RuntimeError):
        migrated_list = [
            re.sub(
                r"\b(assert_eq|assert_not_eq|assert_ne|assert_true|assert_false|inspect|json_inspect|debug_inspect|fail)!\s*\(",
                r"\1(",
                txt,
            )
            for txt in norm_list
        ]

    prepared: list[tuple[str, str, bool]] = []
    for migrated in migrated_list:
        wrapped, had_stub = _close_unbalanced_braces_for_fmt(migrated)
        prepared.append((migrated, wrapped, had_stub))

    try:
        moon_bin, _ = find_moon_binaries()
    except FileNotFoundError:
        return [p[0] for p in prepared]

    with tempfile.TemporaryDirectory(prefix="mbcorpus_decontam_fmt_") as tmpdir:
        root = Path(tmpdir)
        write_text_lf_nobom(root / "moon.mod", 'name = "mbcorpus/holdout_fmt"\nversion = "0.1.0"\n')
        write_text_lf_nobom(root / "moon.pkg", "")
        paths: list[Path] = []
        for idx, (_, wrapped, _) in enumerate(prepared):
            fpath = root / f"item_{idx:05d}.mbt"
            write_text_lf_nobom(fpath, wrapped)
            paths.append(fpath)

        run_bounded_subprocess(
            [str(moon_bin), "-C", str(root), "fmt"],
            timeout_sec=timeout_sec,
            scrub_sensitive_env=True,
        )

        results: list[str] = []
        for (fallback, _, had_stub), fpath in zip(prepared, paths):
            if not fpath.is_file():
                results.append(fallback)
                continue
            formatted = read_text_bom_safe(fpath)
            if had_stub:
                formatted = _strip_fmt_stub(formatted)
            results.append(formatted if formatted.strip() else fallback)
        return results


def _extract_tilde_moonbit_fences(markdown_text: str) -> list[str]:
    lines = _normalize_lf(markdown_text).splitlines()
    blocks: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        m = _TILDE_FENCE_OPEN_RE.match(lines[i])
        if not m:
            i += 1
            continue
        indent = m.group("indent")
        fence_len = len(m.group("fence"))
        info = m.group("info").strip()
        toks = info.split()
        close_re = re.compile(rf"^[ \t]*~{{{fence_len},}}[ \t]*$")
        j = i + 1
        while j < n and not close_re.match(lines[j]):
            j += 1
        if j >= n:
            break
        if toks and toks[0].lower() in ("moonbit", "mbt"):
            body = "\n".join(
                ln[len(indent) :] if indent and ln.startswith(indent) else ln
                for ln in lines[i + 1 : j]
            )
            if body.strip():
                blocks.append(body + "\n")
        i = j + 1
    return blocks


def _extract_code_views_from_candidate_file(rel_path: str, content: str) -> list[str]:
    """Extract MoonBit code views to audit from `.mbt`/`.mbti` or Markdown fences
    (supporting matched-length backticks, `~~~moonbit`, and MyST `{code-block}` directives).
    """
    low = rel_path.lower()
    norm = _normalize_lf(content)
    if low.endswith((".mbt", ".mbti")):
        return [norm]
    if low.endswith((".md", ".markdown")):
        blocks = [code for _, _, code in extract_moonbit_fences(norm) if code.strip()]
        blocks.extend(_extract_tilde_moonbit_fences(norm))
        return blocks
    return []


def _canonicalize_window_slice(tokens: Sequence[LexToken], start: int, length: int) -> str:
    """Apply window-local Alpha-renaming to `tokens[start : start + length]` without copying the slice."""
    lident_map: dict[str, str] = {}
    uident_map: dict[str, str] = {}
    parts: list[str] = []

    for idx in range(start, start + length):
        tok = tokens[idx]
        if tok.kind == "LIDENT":
            if tok.value in _PRESERVED_LIDENTS:
                parts.append(tok.value)
            else:
                mapped = lident_map.get(tok.value)
                if mapped is None:
                    mapped = f"$v{len(lident_map)}"
                    lident_map[tok.value] = mapped
                parts.append(mapped)
        elif tok.kind == "UIDENT":
            mapped_t = uident_map.get(tok.value)
            if mapped_t is None:
                mapped_t = f"$T{len(uident_map)}"
                uident_map[tok.value] = mapped_t
            parts.append(mapped_t)
        elif tok.kind == "INT":
            parts.append(f"I:{tok.value}")
        elif tok.kind == "FLOAT":
            parts.append(f"F:{tok.value}")
        elif tok.kind == "STR":
            if len(tok.value) > 24:
                s_hash = hashlib.sha256(
                    tok.value.encode("utf-8", errors="surrogatepass")
                ).hexdigest()[:12]
                parts.append(f"S:{s_hash}")
            else:
                parts.append(f"S:{tok.value}")
        elif tok.kind == "CHAR":
            parts.append(f"C:{tok.value}")
        elif tok.kind == "BOOL":
            parts.append(f"B:{tok.value}")
        else:
            parts.append(tok.value)

    return " ".join(parts)


class HoldoutDecontamIndex:
    """Compiled three-layer decontamination index over all locked holdout benchmarks."""

    def __init__(self, policy: DecontamPolicy) -> None:
        self.policy = policy
        self._compiled_name_patterns: list[re.Pattern[str]] = [
            re.compile(pat) for pat in policy.repo_name_block_patterns
        ]
        self.alpha_kgram_to_tasks: dict[str, set[str]] = defaultdict(set)
        self._alpha_prefix_len: int = min(4, max(1, policy.kgram_size))
        self._alpha_prefix_set: set[str] = set()
        self._alpha_prefix_indexed_kgram_count: int = 0
        self.doc_shingle_to_tasks: dict[str, set[str]] = defaultdict(set)
        self.high_spec_io_to_tasks: dict[tuple[str, ...], set[str]] = defaultdict(set)
        # Logical assertion groups per task: each group is a frozenset of equivalent alias tuples
        self.task_io_suites: dict[str, tuple[frozenset[tuple[str, ...]], ...]] = {}
        self.any_io_to_tasks: dict[tuple[str, ...], set[str]] = defaultdict(set)
        self.indexed_task_ids: set[str] = set()

    @classmethod
    def build(
        cls,
        tasks: Sequence[HoldoutBenchmarkTask] = (),
        *,
        policy: DecontamPolicy | None = None,
        extra_snippets: Sequence[HoldoutCodeSnippet] = (),
        swe_agi_dir: Path | None = None,
        run_moon_fmt: bool = True,
    ) -> HoldoutDecontamIndex:
        """Build a `HoldoutDecontamIndex` from `Devy1` holdout tasks, optional extra holdout
        snippets, and optional `SWE-AGI` task directories.
        """
        if policy is None:
            active_policy = load_decontam_policy(swe_agi_dir=swe_agi_dir)
        elif swe_agi_dir is not None and swe_agi_dir.is_dir():
            active_policy = _merge_swe_agi_into_policy(policy, swe_agi_dir)
        else:
            active_policy = policy

        index = cls(active_policy)

        raw_items: list[tuple[str, str, str]] = []
        for t in tasks:
            combined_tests = f"{t.raw_tests}\n{t.adapted_1_0_tests}"
            raw_items.append((t.task_id, t.raw_prompt, combined_tests))

        for s in extra_snippets:
            raw_items.append((s.task_id, s.code, s.tests))

        if swe_agi_dir is not None and swe_agi_dir.is_dir():
            tasks_root = swe_agi_dir.resolve() / "tasks"
            if tasks_root.is_dir():
                for child in sorted(tasks_root.iterdir(), key=lambda p: p.name):
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    for mbt_file in iter_project_files(child, suffixes=(".mbt",)):
                        rel = mbt_file.relative_to(tasks_root).as_posix()
                        txt = read_text_bom_safe(mbt_file)
                        is_test = mbt_file.name.endswith(("_test.mbt", "_wbtest.mbt")) or mbt_file.name in (
                            "test.mbt",
                            "tests.mbt",
                        )
                        raw_items.append(
                            (
                                f"swe_agi/{rel}",
                                "" if is_test else txt,
                                txt if is_test else "",
                            )
                        )

        fmt_prompts: list[str] = []
        fmt_tests: list[str] = []
        if run_moon_fmt and raw_items:
            fmt_prompts = batch_moon_fmt_snippets([it[1] for it in raw_items if it[1].strip()])
            fmt_tests = batch_moon_fmt_snippets([it[2] for it in raw_items if it[2].strip()])

        fp_iter = iter(fmt_prompts)
        ft_iter = iter(fmt_tests)

        for task_id, code_text, test_text in raw_items:
            index.indexed_task_ids.add(task_id)
            code_variants = [code_text] if code_text.strip() else []
            test_variants = [test_text] if test_text.strip() else []
            if run_moon_fmt:
                if code_text.strip():
                    code_variants.append(next(fp_iter))
                if test_text.strip():
                    test_variants.append(next(ft_iter))

            for cv in code_variants:
                cv_toks = tokenize_moonbit_for_decontam(cv)
                cv_kgs, cv_prefs = _extract_alpha_kgrams_with_prefixes_from_tokens(
                    cv_toks,
                    k=active_policy.kgram_size,
                    prefix_len=index._alpha_prefix_len,
                )
                for kg in cv_kgs:
                    index.alpha_kgram_to_tasks[kg].add(task_id)
                index._alpha_prefix_set.update(cv_prefs)
                for ds in extract_docstring_shingles(cv, shingle_words=active_policy.docstring_shingle_words):
                    index.doc_shingle_to_tasks[ds].add(task_id)

            for tv in test_variants:
                tv_toks = tokenize_moonbit_for_decontam(tv)
                tv_kgs, tv_prefs = _extract_alpha_kgrams_with_prefixes_from_tokens(
                    tv_toks,
                    k=active_policy.kgram_size,
                    prefix_len=index._alpha_prefix_len,
                )
                for kg in tv_kgs:
                    index.alpha_kgram_to_tasks[kg].add(task_id)
                index._alpha_prefix_set.update(tv_prefs)

            if active_policy.extract_test_io_fingerprints:
                merged_groups: list[set[tuple[str, ...]]] = [
                    set(g) for g in index.task_io_suites.get(task_id, ())
                ]
                for text_src in (*test_variants, *code_variants):
                    for grp in extract_test_io_assertion_groups(text_src):
                        grp_set = set(grp)
                        for tup in grp_set:
                            index.any_io_to_tasks[tup].add(task_id)
                            if is_high_specificity_io_tuple(tup):
                                index.high_spec_io_to_tasks[tup].add(task_id)
                        # Merge overlapping alias groups (e.g. raw vs `moon fmt` of same assertion)
                        overlapping = [existing for existing in merged_groups if existing & grp_set]
                        if overlapping:
                            primary = overlapping[0]
                            primary.update(grp_set)
                            for extra_existing in overlapping[1:]:
                                primary.update(extra_existing)
                                merged_groups.remove(extra_existing)
                        else:
                            merged_groups.append(grp_set)

                if merged_groups:
                    index.task_io_suites[task_id] = tuple(frozenset(g) for g in merged_groups)

        index._alpha_prefix_indexed_kgram_count = len(index.alpha_kgram_to_tasks)
        return index

    def check_metadata_blocklist(
        self,
        *,
        module_name: str = "",
        repo_url: str = "",
        rel_path: str = "",
    ) -> list[DecontamHit]:
        """Layer 1: Check repository URL, module name, and path against holdout blocklists."""
        hits: list[DecontamHit] = []

        repo_slug = _extract_github_slug(repo_url)
        if repo_slug and repo_slug in self.policy.blocked_github_repos:
            hits.append(
                DecontamHit(
                    reason="blocked_repo",
                    matched_benchmark_ids=(f"repo:{repo_slug}",),
                    candidate_rel_path=rel_path,
                    detail=f"Repository '{repo_slug}' is in the locked holdout/excluded blocklist.",
                )
            )

        mod_slug = _normalize_module_slug(module_name)
        if mod_slug:
            parts = [p for p in mod_slug.split("/") if p]
            root_mod = "/".join(parts[:2]) if len(parts) >= 2 else mod_slug
            if root_mod in self.policy.blocked_github_repos:
                hits.append(
                    DecontamHit(
                        reason="blocked_repo",
                        matched_benchmark_ids=(f"repo:{root_mod}",),
                        candidate_rel_path=rel_path,
                        detail=f"Identifier '{module_name}' matches a blocked holdout/excluded repository.",
                    )
                )
            elif mod_slug in self.policy.blocked_mooncakes_modules or root_mod in self.policy.blocked_mooncakes_modules:
                hits.append(
                    DecontamHit(
                        reason="blocked_module",
                        matched_benchmark_ids=(f"module:{root_mod}",),
                        candidate_rel_path=rel_path,
                        detail=f"Module '{module_name}' matches a blocked SWE-AGI upstream package.",
                    )
                )

        is_protected_stdlib = (
            repo_slug in _PROTECTED_STDLIB_SLUGS or mod_slug in _PROTECTED_STDLIB_SLUGS
        )
        targets_to_match = [rel_path] if is_protected_stdlib else [repo_url, module_name, rel_path]
        for target in targets_to_match:
            if not target:
                continue
            for pat in self._compiled_name_patterns:
                if pat.search(target):
                    hits.append(
                        DecontamHit(
                            reason="blocked_name_pattern",
                            matched_benchmark_ids=(f"pattern:{pat.pattern}",),
                            candidate_rel_path=rel_path,
                            detail=f"Identifier '{target}' matched holdout block pattern '{pat.pattern}'.",
                        )
                    )
                    break

        return hits

    def audit_code_text(self, content: str, *, rel_path: str = "snippet.mbt") -> list[DecontamHit]:
        """Layers 2 & 3: Check a single file's content against 15-gram, docstring, and test I/O indexes."""
        hits: list[DecontamHit] = []
        views = _extract_code_views_from_candidate_file(rel_path, content)
        if not views and content.strip():
            suffix_low = Path(rel_path).suffix.lower()
            if suffix_low not in _NON_CODE_EXTENSIONS:
                views = [_normalize_lf(content)]

        if not views:
            return hits

        kgram_matched_tasks: set[str] = set()
        sample_kgram = ""
        doc_matched_tasks: set[str] = set()
        sample_doc = ""
        io_matched_tasks: set[str] = set()
        sample_io = ""

        candidate_io_tuples: set[tuple[str, ...]] = set()
        k_size = self.policy.kgram_size
        plen = self._alpha_prefix_len
        use_prefix_filter = (
            bool(self._alpha_prefix_set)
            and len(self.alpha_kgram_to_tasks) == self._alpha_prefix_indexed_kgram_count
        )
        prefix_set = self._alpha_prefix_set
        alpha_map = self.alpha_kgram_to_tasks
        check_kgrams = bool(alpha_map)
        check_docs = bool(self.doc_shingle_to_tasks)
        check_io = bool(
            self.policy.extract_test_io_fingerprints
            and (self.high_spec_io_to_tasks or self.any_io_to_tasks)
        )

        for view in views:
            tokens = tokenize_moonbit_for_decontam(view) if (check_kgrams or check_io) else ()

            if check_kgrams and len(tokens) >= k_size:
                if use_prefix_filter:
                    for start in range(len(tokens) - k_size + 1):
                        if _canonicalize_window_slice(tokens, start, plen) not in prefix_set:
                            continue
                        win = tokens[start : start + k_size]
                        if not _is_informative_window(win):
                            continue
                        kg = _canonicalize_window(win)
                        tset = alpha_map.get(kg)
                        if tset:
                            kgram_matched_tasks.update(tset)
                            if not sample_kgram:
                                sample_kgram = kg
                else:
                    for kg in _extract_alpha_kgrams_from_tokens(tokens, k=k_size):
                        tset = alpha_map.get(kg)
                        if tset:
                            kgram_matched_tasks.update(tset)
                            if not sample_kgram:
                                sample_kgram = kg

            if check_docs and "///" in view:
                for ds in extract_docstring_shingles(
                    view, shingle_words=self.policy.docstring_shingle_words
                ):
                    tset_d = self.doc_shingle_to_tasks.get(ds)
                    if tset_d:
                        doc_matched_tasks.update(tset_d)
                        if not sample_doc:
                            sample_doc = ds

            if check_io:
                for tup in _extract_test_io_fingerprints_from_tokens(tokens, view):
                    candidate_io_tuples.add(tup)

        if kgram_matched_tasks:
            hits.append(
                DecontamHit(
                    reason="alpha_kgram_overlap",
                    matched_benchmark_ids=tuple(sorted(kgram_matched_tasks)),
                    candidate_rel_path=rel_path,
                    detail=f"Matched {self.policy.kgram_size}-token alpha-normalized k-gram: '{sample_kgram[:96]}'",
                )
            )

        if doc_matched_tasks:
            hits.append(
                DecontamHit(
                    reason="docstring_shingle_overlap",
                    matched_benchmark_ids=tuple(sorted(doc_matched_tasks)),
                    candidate_rel_path=rel_path,
                    detail=f"Matched holdout docstring shingle: '{sample_doc[:96]}'",
                )
            )

        if self.policy.extract_test_io_fingerprints and candidate_io_tuples:
            # 3a: High-specificity single assertion tuple match
            for tup in candidate_io_tuples:
                hi_tasks = self.high_spec_io_to_tasks.get(tup)
                if hi_tasks:
                    io_matched_tasks.update(hi_tasks)
                    if not sample_io:
                        sample_io = repr(tup)

            # 3b: Logical multi-assertion suite match (alias-aware per assertion group!)
            candidate_task_candidates: set[str] = set()
            for tup in candidate_io_tuples:
                candidate_task_candidates_set = self.any_io_to_tasks.get(tup)
                if candidate_task_candidates_set:
                    candidate_task_candidates.update(candidate_task_candidates_set)

            for tid in candidate_task_candidates:
                suite_groups = self.task_io_suites.get(tid, ())
                suite_len = len(suite_groups)
                if suite_len >= 2:
                    matched_groups = 0
                    signal_groups = 0
                    for alias_group in suite_groups:
                        overlap = alias_group & candidate_io_tuples
                        if overlap:
                            matched_groups += 1
                            if any(_tuple_has_suite_signal(t) for t in overlap):
                                signal_groups += 1
                    required = min(suite_len, max(2, math.ceil(0.6 * suite_len)))
                    # Prevent birthday-paradox `suite_match(2/2)` / `suite_match(2/3)` false positives
                    # when a large module happens to contain two trivial `(0, 0)` / `(1, true)` checks.
                    if matched_groups >= required and (matched_groups >= 3 or signal_groups >= 1):
                        io_matched_tasks.add(tid)
                        if not sample_io:
                            sample_io = f"suite_match({matched_groups}/{suite_len})"

            if io_matched_tasks:
                hits.append(
                    DecontamHit(
                        reason="test_io_fingerprint",
                        matched_benchmark_ids=tuple(sorted(io_matched_tasks)),
                        candidate_rel_path=rel_path,
                        detail=f"Matched holdout test I/O constant fingerprint: {sample_io[:96]}",
                    )
                )

        return hits

    def audit_candidate(
        self,
        candidate: CandidatePackageInput,
        *,
        quarantine_whole_package_on_file_hit: bool = False,
    ) -> CandidateDecontamResult:
        """Audit a candidate package across all three layers."""
        pkg_hits = self.check_metadata_blocklist(
            module_name=candidate.module_name,
            repo_url=candidate.repo_url,
        )
        if pkg_hits:
            return CandidateDecontamResult(
                candidate_id=candidate.candidate_id,
                contaminated=True,
                hits=tuple(pkg_hits),
                clean_files=(),
                contaminated_rel_paths=tuple(f.rel_path for f in candidate.files),
            )

        all_hits: list[DecontamHit] = []
        clean_files: list[CandidateFileInput] = []
        dirty_paths: list[str] = []

        for f in candidate.files:
            f_hits = self.check_metadata_blocklist(rel_path=f.rel_path)
            f_hits.extend(self.audit_code_text(f.content, rel_path=f.rel_path))
            if f_hits:
                all_hits.extend(f_hits)
                dirty_paths.append(f.rel_path)
            else:
                clean_files.append(f)

        if all_hits and quarantine_whole_package_on_file_hit:
            return CandidateDecontamResult(
                candidate_id=candidate.candidate_id,
                contaminated=True,
                hits=tuple(all_hits),
                clean_files=(),
                contaminated_rel_paths=tuple(f.rel_path for f in candidate.files),
            )

        return CandidateDecontamResult(
            candidate_id=candidate.candidate_id,
            contaminated=bool(all_hits),
            hits=tuple(all_hits),
            clean_files=tuple(clean_files),
            contaminated_rel_paths=tuple(dirty_paths),
        )


_DECONTAM_WORKER_INDEX: HoldoutDecontamIndex | None = None
_DECONTAM_WORKER_QUARANTINE_WHOLE: bool = False


def _init_decontam_worker(
    index: HoldoutDecontamIndex,
    quarantine_whole_package_on_file_hit: bool,
) -> None:
    global _DECONTAM_WORKER_INDEX, _DECONTAM_WORKER_QUARANTINE_WHOLE
    _DECONTAM_WORKER_INDEX = index
    _DECONTAM_WORKER_QUARANTINE_WHOLE = quarantine_whole_package_on_file_hit


def _run_decontam_worker(
    item: tuple[int, CandidatePackageInput],
) -> tuple[int, CandidateDecontamResult]:
    idx, cand = item
    assert _DECONTAM_WORKER_INDEX is not None
    res = _DECONTAM_WORKER_INDEX.audit_candidate(
        cand,
        quarantine_whole_package_on_file_hit=_DECONTAM_WORKER_QUARANTINE_WHOLE,
    )
    return idx, res


def decontaminate_candidates(
    candidates: Sequence[CandidatePackageInput],
    index: HoldoutDecontamIndex,
    *,
    quarantine_whole_package_on_file_hit: bool = False,
    report_path: Path | None = None,
    max_workers: int = 1,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[CandidateDecontamResult]:
    """Run three-layer holdout decontamination over a batch of candidates and optionally
    persist a deterministic UTF-8 (no BOM, LF) JSON audit report.
    """
    total = len(candidates)
    if max_workers > 1 and total >= 8:
        worker_count = min(max_workers, total)
        ordered: list[CandidateDecontamResult | None] = [None] * total
        in_flight_limit = max(worker_count * 2, 8)
        done_cnt = 0
        next_idx = 0
        pending: set[Any] = set()
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_decontam_worker,
            initargs=(index, quarantine_whole_package_on_file_hit),
        ) as ex:
            while next_idx < total and len(pending) < in_flight_limit:
                pending.add(ex.submit(_run_decontam_worker, (next_idx, candidates[next_idx])))
                next_idx += 1
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in completed:
                    r_idx, r_val = fut.result()
                    ordered[r_idx] = r_val
                    done_cnt += 1
                    if progress_callback is not None:
                        progress_callback(done_cnt, total)
                    if next_idx < total:
                        pending.add(ex.submit(_run_decontam_worker, (next_idx, candidates[next_idx])))
                        next_idx += 1
        results = [r for r in ordered if r is not None]
    else:
        results = []
        for idx, cand in enumerate(candidates, start=1):
            results.append(
                index.audit_candidate(
                    cand,
                    quarantine_whole_package_on_file_hit=quarantine_whole_package_on_file_hit,
                )
            )
            if progress_callback is not None:
                progress_callback(idx, total)

    if report_path is not None:
        reason_counts: dict[str, int] = defaultdict(int)
        for r in results:
            for reason in r.reasons:
                reason_counts[reason] += 1
        payload = {
            "kgram_size": index.policy.kgram_size,
            "indexed_holdout_tasks": len(index.indexed_task_ids),
            "indexed_alpha_kgrams": len(index.alpha_kgram_to_tasks),
            "indexed_high_spec_io_tuples": len(index.high_spec_io_to_tasks),
            "blocked_github_repos": sorted(index.policy.blocked_github_repos),
            "blocked_mooncakes_modules": sorted(index.policy.blocked_mooncakes_modules),
            "total_candidates": len(results),
            "contaminated_candidates": sum(1 for r in results if r.contaminated),
            "clean_candidates": sum(1 for r in results if not r.contaminated),
            "reason_counts": dict(sorted(reason_counts.items())),
            "results": [r.to_dict() for r in results],
        }
        write_text_lf_nobom(
            report_path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )

    return results


def load_candidate_from_directory(
    root_dir: Path,
    *,
    candidate_id: str,
    module_name: str = "",
    repo_url: str = "",
    metadata: Mapping[str, Any] | None = None,
) -> CandidatePackageInput:
    """Scan `.mbt`, `.mbti`, and `.md` files in a module/repo directory (excluding `.mooncakes`/`_build`)."""
    base = root_dir.resolve()
    files: list[CandidateFileInput] = []
    for fpath in iter_project_files(base, suffixes=(".mbt", ".mbti", ".md")):
        rel = fpath.relative_to(base).as_posix()
        files.append(CandidateFileInput(rel_path=rel, content=read_text_bom_safe(fpath)))
    return CandidatePackageInput(
        candidate_id=candidate_id,
        module_name=module_name,
        repo_url=repo_url,
        files=tuple(files),
        metadata=dict(metadata or {}),
    )
