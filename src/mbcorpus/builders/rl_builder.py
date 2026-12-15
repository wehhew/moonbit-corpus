"""Stage 5A RLVR exclusive task builder and two-sided oracle gate (`rl_builder`).

Builds verifiable reinforcement learning (`rl_verifiable`) tasks strictly from
`rl_exclusive_cluster` candidates routed by `split_router`:
  1. Hard-asserts `assigned_cluster == "rl_exclusive_cluster"`, `allowed_stages == ["rl"]`,
     `license_status == "permissive"`, unlocked `stage_lock`, and valid `rl_subsplit`.
  2. Inspects MoonBit 1.0 packages via `MbtCoreBridge.analyze_source` + `scan_anticheat`
     to hollow target `pub fn` implementations (preserving source-level parameter names,
     labeled/optional parameters, return types, docstrings, and `raise` clauses) while
     isolating `scaffold_files` (`moon.mod`, `moon.pkg`, non-target helper `.mbt` files).
  3. Upgrades and splits black-box `TopTest` suites (`rl_eval_test.mbt`) into visible
     `public_tests` and held-out `hidden_tests` (`K >= 2` locked via `moon test --outline`),
     guaranteeing zero leakage of `hidden_tests` or `reference_solution` into `prompt`.
  4. Enforces a mandatory Two-Sided Oracle Probe Gate inside `SnippetSandboxPool`
     (`--target wasm --wasm-policy configs/empty_wasm_policy.json`, `enforce_anticheat=True`,
     `deny_warn=True`):
       - Positive Probe: `reference_solution` must score `1.0`.
       - Probe N1 (`abort_stub`): `abort("todo")` bodies must score `0.0` (anticheat & runtime).
       - Probe N2 (`default_zero_stub`): compilable type-matched zero-constant return stubs
         with `ignore(param)` must compile and score `0.0` (rejecting weak tests).
       - Probe N3 (`secondary_constant_stub`): secondary constant stubs (e.g. `true` in addition
         to `false` for `Bool`, `1` in addition to `0` for `Int`) must also score `0.0` so no
         single constant return can solve an admitted RLVR task.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import shutil
from typing import Any, Iterable, Literal, Mapping, Sequence

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)
from mbcorpus._resources import get_config_path
from mbcorpus.builders.sft_builder import (
    _FORBIDDEN_COMPILER_ATTR_RE,
    _strip_comments_and_strings_keep_layout,
    estimate_code_tokens,
    estimate_sft_messages_tokens,
    has_cfg_attribute,
    has_legacy_bang_call,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.decontaminate import CandidateFileInput
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.mooncakes_deps import (
    is_safe_dep_module_name,
    parse_moon_mod_external_deps,
)
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult, SnippetSandboxPool
from mbcorpus.toolchain.win_job import run_bounded_subprocess

RLVR_DATA_SOURCE: str = "moonbit_corpus_rlvr"
RLVR_BUGFIX_DATA_SOURCE: str = "moonbit_corpus_rlvr_bugfix"
VALID_RLVR_DATA_SOURCES: frozenset[str] = frozenset(
    {RLVR_DATA_SOURCE, RLVR_BUGFIX_DATA_SOURCE}
)
RLVR_EVAL_TEST_FILENAME: str = "rl_eval_test.mbt"
DEFAULT_TARGET_FILE: str = "impl.mbt"
DEFAULT_MOONC_VERSION: str = "v1.0.0-rc1+3c0520448"
DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")
DEFAULT_SANDBOX_MOD: str = 'name = "sandbox/eval"\nversion = "0.1.0"\n'
MAX_RLVR_PROMPT_TOKENS: int = 3072
MAX_RLVR_REFERENCE_CHARS: int = 2000
MIN_PUBLIC_IO_ASSERTIONS: int = 2

RLVR_SYSTEM_PROMPT: str = (
    "You are an expert MoonBit 1.0 systems programmer. Implement the requested MoonBit 1.0 "
    "target file so that it compiles cleanly with zero warnings under `moon check --deny-warn` "
    "and passes all public and hidden black-box unit tests. Preserve exact function names, "
    "parameter labels, types, and error declarations. Do NOT include `test` blocks, `fn main`, "
    "`fn init`, `extern` FFI declarations, compiler warning suppressions, or `abort`/`panic` stubs."
)

RLVR_BUGFIX_SYSTEM_PROMPT: str = (
    "You are an expert MoonBit 1.0 systems programmer and debugger. The provided MoonBit 1.0 "
    "target file compiles but contains one or more logic bugs that cause unit tests to fail. "
    "Diagnose and fix the logic bug(s) so that the file compiles cleanly with zero warnings "
    "under `moon check --deny-warn` and passes all public and hidden black-box unit tests. "
    "Preserve exact public function signatures, parameter labels, types, and error declarations. "
    "Do NOT include `test` blocks, `fn main`, `fn init`, `extern` FFI declarations, "
    "conditional-compilation or compiler warning-suppression attributes, legacy bang-suffix "
    "assertion calls, or `abort`/`panic` stubs."
)

_CONSTANT_STUB_RESCUE_REASONS: frozenset[str] = frozenset(
    {
        "unverifiable_constant_stub",
        "weak_tests_passed_by_constant_stub",
        "hidden_tests_passed_by_constant_stub",
    }
)

_FORBIDDEN_STAGE_LOCKS: frozenset[str] = frozenset(
    {"cpt_only", "cpt_or_sft", "docs_cc_by_sa"}
)
_VALID_RL_SUBSPLITS: frozenset[str] = frozenset({"rl_train", "rl_val"})

_PRELUDE_AND_ASSERTION_NAMES: frozenset[str] = frozenset(
    {
        "assert_eq",
        "assert_ne",
        "assert_true",
        "assert_false",
        "inspect",
        "json_inspect",
        "fail",
        "abort",
        "panic",
        "ignore",
        "println",
        "print",
        "not",
        "physical_equal",
        "Some",
        "None",
        "Ok",
        "Err",
        "Int",
        "Int16",
        "Int32",
        "Int64",
        "UInt",
        "UInt16",
        "UInt64",
        "Float",
        "Double",
        "Bool",
        "Char",
        "Byte",
        "Bytes",
        "String",
        "StringView",
        "BytesView",
        "Array",
        "ArrayView",
        "FixedArray",
        "ReadOnlyArray",
        "Map",
        "Option",
        "Result",
        "Unit",
        "Error",
        "Failure",
        "Json",
        "Show",
        "Eq",
        "Compare",
        "Hash",
        "Default",
    }
)

_MOONBIT_KEYWORDS: frozenset[str] = frozenset(
    {
        "fn",
        "pub",
        "priv",
        "let",
        "const",
        "mut",
        "struct",
        "enum",
        "type",
        "suberror",
        "trait",
        "impl",
        "for",
        "in",
        "while",
        "loop",
        "break",
        "continue",
        "return",
        "if",
        "else",
        "match",
        "is",
        "guard",
        "try",
        "catch",
        "raise",
        "noraise",
        "async",
        "test",
        "using",
        "with",
        "as",
        "true",
        "false",
        "extern",
    }
)

_MOON_MOD_NAME_RE = re.compile(r'(?m)^[ \t]*name[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOON_MOD_JSON_NAME_RE = re.compile(r'"name"\s*:\s*"([^"\r\n]+)"')
_MOON_MOD_SOURCE_RE = re.compile(r'(?m)^[ \t]*source[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOON_MOD_JSON_SOURCE_RE = re.compile(r'"source"\s*:\s*"([^"\r\n]+)"')
_MOON_MOD_PREFERRED_TARGET_RE = re.compile(
    r'(?m)^[ \t]*preferred[_-]target[ \t]*=[ \t]*"([^"\r\n]+)"'
)
_MOON_MOD_JSON_PREFERRED_TARGET_RE = re.compile(
    r'"preferred[_-]target"\s*:\s*"([^"\r\n]+)"'
)
_PUB_CONST_OR_LET_RE = re.compile(
    r"(?m)^[ \t]*pub(?:\([^)\n]*\))?[ \t]+(?:const|let)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_DANGEROUS_HOOK_RE = re.compile(
    r"(?i)(?:\bpre[-_]?build\b|\bpost[-_]?add\b|--moonbit-unstable-prebuild)"
)
_ASSERTION_STMT_START_RE = re.compile(
    r"^[ \t]*(?:assert_eq|assert_ne|assert_not_eq|assert_true|assert_false|inspect|json_inspect)\s*\("
)
_ABORT_OR_PANIC_RE = re.compile(r"\b(?:abort|panic)\s*[!(]|\.\s*todo\s*\(")

RLVR_TASK_ARROW_SCHEMA = pa.schema(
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
        pa.field("data_source", pa.string(), nullable=False),
        pa.field("rl_subsplit", pa.string(), nullable=False),
        pa.field(
            "prompt",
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
        pa.field(
            "reward_model",
            pa.struct(
                [
                    pa.field("style", pa.string(), nullable=False),
                    pa.field(
                        "ground_truth",
                        pa.struct(
                            [
                                pa.field("task_id", pa.string(), nullable=False),
                                pa.field("target_file", pa.string(), nullable=False),
                                pa.field("expected_test_count", pa.int32(), nullable=False),
                                pa.field("public_tests", pa.string(), nullable=False),
                                pa.field("hidden_tests", pa.string(), nullable=False),
                                pa.field(
                                    "scaffold_files",
                                    pa.map_(pa.string(), pa.string()),
                                    nullable=False,
                                ),
                            ]
                        ),
                        nullable=False,
                    ),
                ]
            ),
            nullable=False,
        ),
        pa.field("scaffold_files", pa.map_(pa.string(), pa.string()), nullable=False),
        pa.field("target_file", pa.string(), nullable=False),
        pa.field("public_tests", pa.string(), nullable=False),
        pa.field("hidden_tests", pa.string(), nullable=False),
        pa.field("expected_test_count", pa.int32(), nullable=False),
        pa.field("reference_solution", pa.string(), nullable=False),
    ]
)

_CACHED_MOONC_VERSION: str | None = None


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


_TOP_TYPE_DECL_START_RE = re.compile(
    r"(?m)^([ \t]*)(?:pub(?:\([^)\n]*\))?[ \t]+|priv[ \t]+)?(?:struct|enum|suberror|type)\b"
)


def _normalize_derive_trait_list(raw_traits: str) -> str:
    """Normalize derive trait list for MoonBit 1.0 RC1 (`Show` -> `Debug` without duplicates)."""
    traits = [t.strip() for t in raw_traits.split(",") if t.strip()]
    has_explicit_debug = any(t in ("Debug", "@debug.Debug") for t in traits)
    out: list[str] = []
    for tr in traits:
        mapped = "Debug" if tr == "Show" else tr
        if mapped == "Debug" and has_explicit_debug and tr == "Show":
            continue
        if mapped not in out:
            out.append(mapped)
    return ", ".join(out)


def _upgrade_mbt_for_rc1(source: str) -> str:
    """Upgrade common MoonBit pre-1.0 / 0.9 deprecations to zero-warning MoonBit 1.0 RC1 syntax:
    1. `derive(Show)` / `#derive(Show)` -> `Debug` (`[0027] derive(Show) is deprecated`).
    2. Trailing `} derive(...)` / `type ... derive(...)` -> prefix `#derive(...)` (`[0027]`).
    3. `Array::new()` -> `Array(capacity=0)`, `Array::new(capacity=...)` -> `Array(capacity=...)`,
       `StringBuilder::new(` -> `StringBuilder(` (`[0020]`), and legacy `assert_eq!(...)` -> `assert_eq(...)`.
    """
    src = _normalize_lf(source)

    # 1. Upgrade `Show` -> `Debug` inside any `#derive(...)` or `derive(...)` clause
    src = re.sub(
        r"(#?\bderive[ \t]*)\(([^()\n]*)\)",
        lambda m: f"{m.group(1)}({_normalize_derive_trait_list(m.group(2))})",
        src,
    )

    # 2. Rewrite trailing `} derive(...)` / single-line `... derive(...)` on top-level type decls
    if "derive" in src:
        pieces: list[str] = []
        cursor = 0
        n = len(src)
        for m in _TOP_TYPE_DECL_START_RE.finditer(src):
            if m.start() < cursor:
                continue
            line_start = m.start()
            indent = m.group(1)
            decl_nl = src.find("\n", line_start)
            if decl_nl == -1:
                decl_nl = n

            # Locate `{` on the declaration header line (outside comments/strings)
            header_slice = src[m.end() : decl_nl]
            header_code = header_slice.split("//", 1)[0]
            rel_brace = header_code.find("{")
            if rel_brace != -1:
                open_b = m.end() + rel_brace
                close_b = _find_matching_delim(src, open_b, "{", "}")
                if close_b != -1:
                    close_nl = src.find("\n", close_b + 1)
                    if close_nl == -1:
                        close_nl = n
                    tail_after_brace = src[close_b + 1 : close_nl]
                    m_tr = re.match(
                        r"^([ \t]*derive[ \t]*\(([^()\n]*)\))([ \t]*(?://.*)?)$",
                        tail_after_brace,
                    )
                    if m_tr:
                        norm_tr = _normalize_derive_trait_list(m_tr.group(2))
                        trailing_comment = m_tr.group(3)
                        pieces.append(src[cursor:line_start])
                        pieces.append(
                            f"{indent}#derive({norm_tr})\n{src[line_start : close_b + 1]}{trailing_comment}"
                        )
                        cursor = close_nl
                        continue
            else:
                decl_line = src[line_start:decl_nl]
                code_part, sep_c, comment_part = decl_line.partition("//")
                m_sl = re.search(r"[ \t]+derive[ \t]*\(([^()\n]*)\)[ \t]*$", code_part)
                if m_sl:
                    norm_tr = _normalize_derive_trait_list(m_sl.group(1))
                    clean_decl = code_part[: m_sl.start()].rstrip()
                    if sep_c:
                        clean_decl = f"{clean_decl}  //{comment_part}"
                    pieces.append(src[cursor:line_start])
                    pieces.append(f"{indent}#derive({norm_tr})\n{clean_decl}")
                    cursor = decl_nl
                    continue

        if cursor > 0:
            pieces.append(src[cursor:])
            src = "".join(pieces)

    # 3. Upgrade 1.0 RC1 deprecated stdlib constructors & legacy assertion bang macros
    src = re.sub(r"\bArray::new[ \t]*\([ \t]*\)", "Array(capacity=0)", src)
    src = re.sub(r"\bArray::new[ \t]*\(\s*capacity[ \t]*=", "Array(capacity=", src)
    src = re.sub(r"\bArray::new[ \t]*\(\s*size_hint[ \t]*=", "Array(capacity=", src)
    src = re.sub(
        r"\bStringBuilder::new[ \t]*\(\s*size_hint[ \t]*=",
        "StringBuilder(capacity=",
        src,
    )
    src = re.sub(r"\bStringBuilder::new[ \t]*\(", "StringBuilder(", src)
    src = re.sub(
        r"\bStringBuilder[ \t]*\(\s*size_hint[ \t]*=",
        "StringBuilder(capacity=",
        src,
    )
    src = re.sub(
        r"\b(assert_eq|assert_not_eq|assert_true|assert_false|inspect)![ \t]*\(",
        r"\1(",
        src,
    )
    return src


_upgrade_deprecated_derive_debug = _upgrade_mbt_for_rc1


def _load_json_lenient(raw_text: str) -> Any:
    """Parse JSON while tolerating legacy single-line `//` comments and trailing commas."""
    import json

    norm = _normalize_lf(raw_text).strip()
    if not norm:
        return None
    try:
        return json.loads(norm)
    except json.JSONDecodeError:
        pass
    # Strip `//` comments outside string literals, then trailing commas before `}` / `]`
    cleaned_chars: list[str] = []
    in_str = False
    escaped = False
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if in_str:
            cleaned_chars.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            cleaned_chars.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and norm[i + 1] == "/":
            nl = norm.find("\n", i + 2)
            i = n if nl == -1 else nl
            continue
        cleaned_chars.append(ch)
        i += 1
    no_comments = "".join(cleaned_chars)
    no_trailing = re.sub(r",([ \t\r\n]*[}\]])", r"\1", no_comments)
    try:
        return json.loads(no_trailing)
    except json.JSONDecodeError:
        return None


_RL_MOON_MOD_STRIP_META_KEYS: str = (
    r"exclude|keywords|description|readme|homepage|repository|"
    r"supported_targets|supported-targets"
)


def _sanitize_rl_moon_mod(
    mod_text: str,
    *,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
) -> str:
    """Sanitize `moon.mod` for MoonBit 1.0 RC1 RLVR sandboxes:
    - Strip metadata fields irrelevant to Wasm compilation (`keywords`, `description`,
      `readme`, `homepage`, `repository`, `supported_targets`/`supported-targets`,
      `exclude`, `max_line_width`) in either string or single/multi-line array form.
    - Drop empty `options( )` blocks left behind after stripping.
    - Preserve clean `name`, `version`, `source`, `preferred_target`, and whitelisted
      `import { ... }` external registry dependency blocks intact.
    """
    _ = allowed_external_deps
    cleaned = _normalize_lf(mod_text)
    cleaned = re.sub(
        rf'(?ms)^[ \t]*"?(?:{_RL_MOON_MOD_STRIP_META_KEYS})"?[ \t]*[:=][ \t]*\[[^\]]*\][ \t]*,?[ \t]*\n?',
        "",
        cleaned,
    )
    cleaned = re.sub(
        rf'(?m)^[ \t]*"?(?:{_RL_MOON_MOD_STRIP_META_KEYS})"?[ \t]*[:=][ \t]*"(?:\\.|[^"\\\r\n])*"[ \t]*,?[ \t]*\n?',
        "",
        cleaned,
    )
    cleaned = re.sub(
        r'(?m)^[ \t]*"?max_line_width"?[ \t]*[:=][ \t]*[^\r\n,)]+[ \t]*,?[ \t]*\n?',
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?ms)^[ \t]*options\([ \t\r\n,]*\)[ \t]*\n?", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return (cleaned + "\n") if cleaned else ""


def _validate_scaffold_moon_mod_with_bridge(
    clean_scaffold: Mapping[str, str],
    bridge: MbtCoreBridge | None,
) -> str | None:
    """Align Stage 5 construction with `RlvrRewardVerifier` by validating scaffold `moon.mod`
    via `bridge.inspect_mod` (`has_dangerous_hooks == False` and `parse_errors == []`).
    """
    if bridge is None or not hasattr(bridge, "inspect_mod"):
        return None
    for sc_rel, sc_content in clean_scaffold.items():
        sc_name = sc_rel.rsplit("/", 1)[-1].lower()
        if sc_name not in ("moon.mod", "moon.mod.json"):
            continue
        rep = bridge.inspect_mod(sc_name, sc_content)
        if not isinstance(rep, Mapping):
            return "invalid_scaffold_moon_mod"
        if (
            rep.get("has_dangerous_hooks")
            or rep.get("dangerous_reasons")
            or rep.get("has_prebuild")
            or rep.get("quarantine_reasons")
        ):
            return "quarantined_scaffold_build_hook"
        if rep.get("parse_errors"):
            return "invalid_scaffold_moon_mod"
    return None


def _migrate_moon_mod_json(
    mod_json_text: str,
    *,
    fallback_slug: str = "rlpkg/eval",
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
) -> str:
    """Convert a legacy `moon.mod.json` manifest into clean MoonBit 1.0 `moon.mod` DSL in memory."""
    obj = _load_json_lenient(mod_json_text)
    if isinstance(obj, Mapping):
        raw_name = str(obj.get("name") or "").strip()
        if raw_name and "/" in raw_name:
            eff_name = raw_name
        elif raw_name:
            eff_name = f"rlpkg/{raw_name}"
        else:
            eff_name = fallback_slug if "/" in fallback_slug else f"rlpkg/{fallback_slug or 'eval'}"
        ver = str(obj.get("version") or "0.1.0").strip() or "0.1.0"
        lines: list[str] = [f'name = "{eff_name}"', f'version = "{ver}"']

        raw_src = str(obj.get("source") or "").strip().replace("\\", "/")
        while raw_src.startswith("./"):
            raw_src = raw_src[2:]
        raw_src = raw_src.strip("/")
        if raw_src and raw_src != ".":
            lines.append(f'source = "{raw_src}"')

        pref_t = str(obj.get("preferred-target") or obj.get("preferred_target") or "").strip()
        if pref_t:
            lines.append(f'preferred_target = "{pref_t}"')

        raw_deps = obj.get("deps")
        if isinstance(raw_deps, Mapping) and raw_deps:
            dep_items: list[str] = []
            for dep_name, dep_val in sorted(raw_deps.items()):
                d_str = str(dep_name).strip()
                if not d_str or d_str == "moonbitlang/core":
                    continue
                if isinstance(dep_val, str) and dep_val.strip():
                    dep_items.append(f'  "{d_str}@{dep_val.strip()}",')
                elif isinstance(dep_val, Mapping):
                    d_path = str(dep_val.get("path") or "").strip()
                    d_ver = str(dep_val.get("version") or "").strip()
                    if d_path and not d_ver:
                        # Preserve local path spec so fail-closed validator rejects traversal/unversioned paths.
                        dep_items.append(f'  "{d_path}",')
                    elif d_ver:
                        dep_items.append(f'  "{d_str}@{d_ver}",')
                    else:
                        dep_items.append(f'  "{d_str}@0.0.0",')
            if dep_items:
                lines.append("import {\n" + "\n".join(dep_items) + "\n}")
        return _sanitize_rl_moon_mod(
            "\n".join(lines) + "\n",
            allowed_external_deps=allowed_external_deps,
        )

    # Regex fallback for severely malformed `moon.mod.json`
    mod_name_j, short = extract_module_and_pkg_short_name(mod_json_text)
    eff_name = mod_name_j if "/" in mod_name_j else f"rlpkg/{short}"
    mod_lines = [f'name = "{eff_name}"', 'version = "0.1.0"']
    src_j = _extract_moon_mod_source_dir(mod_json_text)
    if src_j:
        mod_lines.append(f'source = "{src_j}"')
    m_pt = _MOON_MOD_JSON_PREFERRED_TARGET_RE.search(mod_json_text)
    if m_pt:
        mod_lines.append(f'preferred_target = "{m_pt.group(1).strip()}"')
    return _sanitize_rl_moon_mod("\n".join(mod_lines) + "\n")


def _format_pkg_import_entries(raw_imports: Any) -> list[str]:
    if not isinstance(raw_imports, list) or not raw_imports:
        return []
    items: list[str] = []
    for entry in raw_imports:
        if isinstance(entry, str) and entry.strip():
            items.append(f'  "{entry.strip()}",')
        elif isinstance(entry, Mapping) and isinstance(entry.get("path"), str):
            p = entry["path"].strip()
            alias = str(entry.get("alias") or "").strip().lstrip("@")
            if p and alias:
                # MoonBit 1.0 `moon.pkg` alias syntax is `"pkg/path" @alias,` (no `as` keyword).
                items.append(f'  "{p}" @{alias},')
            elif p:
                items.append(f'  "{p}",')
    return items


def _migrate_moon_pkg_json_imports(pkg_json_text: str) -> str:
    """Convert legacy `moon.pkg.json` (`import`, `test-import`, `wbtest-import`) into MoonBit 1.0 `moon.pkg`."""
    obj = _load_json_lenient(pkg_json_text)
    if not isinstance(obj, Mapping):
        return ""
    blocks: list[str] = []
    main_items = _format_pkg_import_entries(obj.get("import"))
    if main_items:
        blocks.append("import {\n" + "\n".join(main_items) + "\n}")
    test_items = _format_pkg_import_entries(obj.get("test-import"))
    if test_items:
        blocks.append('import {\n' + "\n".join(test_items) + '\n} for "test"')
    wbtest_items = _format_pkg_import_entries(obj.get("wbtest-import"))
    if wbtest_items:
        blocks.append('import {\n' + "\n".join(wbtest_items) + '\n} for "wbtest"')
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def _load_configured_moonc_version() -> str:
    if DEFAULT_SOURCES_CONFIG.is_file():
        import yaml

        cfg = yaml.safe_load(read_text_bom_safe(DEFAULT_SOURCES_CONFIG)) or {}
        tc = cfg.get("toolchain") or {}
        ver = str(tc.get("moonc_version") or "").strip()
        if ver:
            return ver
    return DEFAULT_MOONC_VERSION


def detect_moonc_version(fallback: str | None = None) -> str:
    """Query `moonc -v` once for provenance metadata, falling back to `configs/sources.yaml`."""
    global _CACHED_MOONC_VERSION
    if _CACHED_MOONC_VERSION:
        return _CACHED_MOONC_VERSION

    effective_fallback = fallback or _load_configured_moonc_version()
    try:
        moon_bin, _ = find_moon_binaries()
    except FileNotFoundError:
        return effective_fallback

    moonc_str = shutil.which("moonc")
    moonc_bin = (
        Path(moonc_str)
        if moonc_str
        else (
            moon_bin.parent
            / ("moonc.exe" if (moon_bin.parent / "moonc.exe").exists() else "moonc")
        )
    )
    if moonc_bin.exists():
        res = run_bounded_subprocess([str(moonc_bin), "-v"], timeout_sec=5.0)
        if res.returncode == 0 and res.stdout.strip():
            ver = res.stdout.strip().splitlines()[0].strip()
            if ver.startswith("moonc "):
                ver = ver[len("moonc ") :].strip()
            ver = ver.split(" (", 1)[0].strip()
            if ver:
                _CACHED_MOONC_VERSION = ver
                return ver
    return effective_fallback


@dataclass(frozen=True)
class PubFnSpec:
    """Source-level public function, method, or trait impl specification."""

    name: str
    signature: str
    docstring: str
    params: tuple[str, ...]
    generic_params: tuple[str, ...]
    return_type: str
    has_raise: bool
    error_type: str
    decl_start_byte: int
    decl_end_byte: int
    body_start_byte: int
    body_end_byte: int
    kind: Literal["fn", "method", "trait_impl"] = "fn"
    owner_type: str = ""
    trait_name: str = ""
    method_name: str = ""


@dataclass(frozen=True)
class _LocalTypeInfo:
    """Lightweight descriptor of a package-local `struct`, `tuple_struct`, `enum`, `suberror`, or `type`."""

    kind: Literal["struct", "tuple_struct", "enum", "suberror", "type", "type_alias"]
    name: str
    is_pub: bool
    generic_params: tuple[str, ...]
    variants: tuple[tuple[str, tuple[str, ...]], ...] = ()
    fields: tuple[tuple[str, str], ...] = ()
    tuple_fields: tuple[str, ...] = ()
    underlying_type: str = ""


@dataclass(frozen=True)
class HollowedPackageSpec:
    """Prepared candidate task extracted from a clean MoonBit 1.0 package prior to oracle probing."""

    pkg_short_name: str
    module_name: str
    target_file: str
    source_rel_path: str
    reference_solution: str
    hollowed_stub: str
    pub_functions: tuple[PubFnSpec, ...]
    scaffold_files: dict[str, str]
    public_tests: str
    hidden_tests: str
    combined_eval_tests: str
    estimated_test_count: int
    target_fn_name: str = ""
    target_fn_names: tuple[str, ...] = ()
    target_kind: str = "fn"
    is_fallback_multi_fn: bool = False


@dataclass(frozen=True)
class TwoSidedProbeReport:
    """Detailed verification report from `run_two_sided_oracle_probes`."""

    passed: bool
    rejection_reason: str
    expected_test_count: int
    positive_result: SnippetEvalResult | None = None
    abort_probe_result: SnippetEvalResult | None = None
    abort_runtime_result: SnippetEvalResult | None = None
    zero_constant_stub: str = ""
    zero_probe_result: SnippetEvalResult | None = None
    secondary_constant_stub: str = ""
    secondary_probe_result: SnippetEvalResult | None = None
    public_abort_runtime_result: SnippetEvalResult | None = None
    hidden_abort_runtime_result: SnippetEvalResult | None = None
    hidden_zero_probe_result: SnippetEvalResult | None = None
    hidden_secondary_probe_result: SnippetEvalResult | None = None


@dataclass(frozen=True)
class RejectedRlCandidate:
    """Audit record for a candidate or file rejected by Stage 5A structural or probe gates."""

    candidate_id: str
    source_rel_path: str
    reason: str
    details: str = ""


@dataclass(frozen=True)
class RlvrTaskRecord:
    """Admitted Stage 5A RLVR task record matching `verl` and `docs/TECHNICAL_DESIGN.md` §4.1-4.2."""

    # 9 Common provenance fields (§4.1)
    id: str
    repo_cluster_id: str
    assigned_stage: Literal["rl"]
    source_repo: str
    source_version_or_sha: str
    spdx_license: str
    moonc_version: str
    quality_tier: str
    sha256: str

    # Stage 5 exclusive fields (§4.2)
    data_source: str
    rl_subsplit: Literal["rl_train", "rl_val"]
    prompt: list[dict[str, str]]
    reward_model: dict[str, Any]
    scaffold_files: dict[str, str]
    target_file: str
    public_tests: str
    hidden_tests: str
    expected_test_count: int
    reference_solution: str

    def validate(self) -> None:
        """Verify all schema, provenance, and anti-leakage invariants on this record."""
        if not self.id:
            raise ValueError("RlvrTaskRecord.id must be non-empty")
        if not self.repo_cluster_id:
            raise ValueError("RlvrTaskRecord.repo_cluster_id must be non-empty")
        if self.assigned_stage != "rl":
            raise ValueError(
                f"RlvrTaskRecord.assigned_stage must be 'rl', got {self.assigned_stage!r}"
            )
        if self.data_source not in VALID_RLVR_DATA_SOURCES:
            raise ValueError(
                f"RlvrTaskRecord.data_source must be in {sorted(VALID_RLVR_DATA_SOURCES)!r}, "
                f"got {self.data_source!r}"
            )
        if self.rl_subsplit not in _VALID_RL_SUBSPLITS:
            raise ValueError(
                f"RlvrTaskRecord.rl_subsplit must be 'rl_train' or 'rl_val', got {self.rl_subsplit!r}"
            )
        if self.data_source == RLVR_BUGFIX_DATA_SOURCE and self.rl_subsplit != "rl_train":
            raise ValueError(
                "Bug-fix RLVR tasks are strictly forbidden in 'rl_val' to preserve val_ppl comparability."
            )
        if not self.source_repo:
            raise ValueError("RlvrTaskRecord.source_repo must be non-empty")
        if not self.spdx_license:
            raise ValueError("RlvrTaskRecord.spdx_license must be non-empty")
        if len(self.sha256) != 64:
            raise ValueError(f"RlvrTaskRecord.sha256 must be 64-char hex, got {self.sha256!r}")
        if self.expected_test_count < 2:
            raise ValueError(
                f"RlvrTaskRecord.expected_test_count must be >= 2, got {self.expected_test_count}"
            )
        if not self.public_tests.strip() or not self.hidden_tests.strip():
            raise ValueError("Both public_tests and hidden_tests must be non-empty")
        if not self.reference_solution.strip():
            raise ValueError("reference_solution must be non-empty")
        if self.target_file in self.scaffold_files:
            raise ValueError(
                f"target_file {self.target_file!r} must not be duplicated inside scaffold_files"
            )
        for sf_key in self.scaffold_files:
            if _is_test_mbt_path(sf_key):
                raise ValueError(
                    f"Test file {sf_key!r} must not appear inside scaffold_files"
                )
        if not isinstance(self.prompt, list) or len(self.prompt) < 2:
            raise ValueError("prompt must be a list of at least [system, user] messages")
        joined_prompt = "\n".join(str(m.get("content", "")) for m in self.prompt)
        if self.hidden_tests.strip() in joined_prompt:
            raise ValueError("Prompt leaked hidden_tests!")
        if self.reference_solution.strip() in joined_prompt:
            raise ValueError("Prompt leaked reference_solution!")

        rm = self.reward_model
        if rm.get("style") != "rule":
            raise ValueError(f"reward_model.style must be 'rule', got {rm.get('style')!r}")
        gt = rm.get("ground_truth")
        if not isinstance(gt, Mapping):
            raise ValueError("reward_model.ground_truth must be a mapping")
        expected_gt_keys = {
            "task_id",
            "target_file",
            "expected_test_count",
            "public_tests",
            "hidden_tests",
            "scaffold_files",
        }
        if set(gt.keys()) != expected_gt_keys:
            raise ValueError(
                f"reward_model.ground_truth keys mismatch: expected {expected_gt_keys}, got {set(gt.keys())}"
            )
        if gt["task_id"] != self.id:
            raise ValueError("reward_model.ground_truth.task_id must equal record id")
        if gt["target_file"] != self.target_file:
            raise ValueError("reward_model.ground_truth.target_file must equal target_file")
        if int(gt["expected_test_count"]) != self.expected_test_count:
            raise ValueError(
                "reward_model.ground_truth.expected_test_count must equal expected_test_count"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the exact `verl`-compatible dictionary schema."""
        self.validate()
        scaffold_copy = dict(self.scaffold_files)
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
            "data_source": self.data_source,
            "rl_subsplit": self.rl_subsplit,
            "prompt": [{"role": str(m["role"]), "content": str(m["content"])} for m in self.prompt],
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "task_id": self.id,
                    "target_file": self.target_file,
                    "expected_test_count": int(self.expected_test_count),
                    "public_tests": self.public_tests,
                    "hidden_tests": self.hidden_tests,
                    "scaffold_files": dict(scaffold_copy),
                },
            },
            "scaffold_files": scaffold_copy,
            "target_file": self.target_file,
            "public_tests": self.public_tests,
            "hidden_tests": self.hidden_tests,
            "expected_test_count": int(self.expected_test_count),
            "reference_solution": self.reference_solution,
        }


@dataclass(frozen=True)
class RlBuildBatchResult:
    """Result of Stage 5A task generation across one or more `rl_exclusive_cluster` candidates."""

    tasks: tuple[RlvrTaskRecord, ...]
    rejected: tuple[RejectedRlCandidate, ...]

    def to_arrow_table(self) -> pa.Table:
        if not self.tasks:
            empty_cols = {
                f.name: pa.array([], type=f.type) for f in RLVR_TASK_ARROW_SCHEMA
            }
            return pa.Table.from_pydict(empty_cols, schema=RLVR_TASK_ARROW_SCHEMA)
        rows = [t.to_dict() for t in self.tasks]
        return pa.Table.from_pylist(rows, schema=RLVR_TASK_ARROW_SCHEMA)

    def to_polars(self) -> pl.DataFrame:
        return pl.from_arrow(self.to_arrow_table())


# ---------------------------------------------------------------------------
# 1. Strict `rl_exclusive_cluster` Isolation Gate
# ---------------------------------------------------------------------------


def validate_rl_exclusive_routing(
    routing: RoutedCandidateRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Hard-assert that `routing` belongs strictly to `rl_exclusive_cluster` (`["rl"]` only).

    Raises `ValueError` immediately on any cluster, stage, license, subsplit, or stage-lock
    boundary violation so `cpt_cluster` / `sft` / `CC-BY-SA-4.0` candidates can never enter RLVR.
    """
    if isinstance(routing, RoutedCandidateRecord):
        row: dict[str, Any] = routing.to_row_dict()
    elif isinstance(routing, Mapping):
        row = dict(routing)
    else:
        raise TypeError(
            f"Expected RoutedCandidateRecord or Mapping, got {type(routing)!r}"
        )

    candidate_id = str(row.get("candidate_id") or "").strip()
    if not candidate_id:
        raise ValueError("Routing record is missing non-empty 'candidate_id'")

    if row.get("contaminated"):
        raise ValueError(
            f"Candidate {candidate_id!r} is marked contaminated and cannot enter RLVR"
        )
    if row.get("has_dangerous_hooks"):
        raise ValueError(
            f"Candidate {candidate_id!r} has dangerous build hooks and cannot enter RLVR"
        )

    assigned_cluster = str(row.get("assigned_cluster") or "").strip()
    if assigned_cluster != "rl_exclusive_cluster":
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: assigned_cluster must be "
            f"'rl_exclusive_cluster', got {assigned_cluster!r}"
        )

    raw_stages = row.get("allowed_stages")
    if raw_stages is None or isinstance(raw_stages, (str, bytes, Mapping)):
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: allowed_stages must be a sequence "
            f"equal to ['rl'], got {raw_stages!r}"
        )
    if hasattr(raw_stages, "tolist"):
        stages_list = [str(s) for s in raw_stages.tolist()]
    elif isinstance(raw_stages, Iterable):
        stages_list = [str(s) for s in raw_stages]
    else:
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: allowed_stages must be a sequence "
            f"equal to ['rl'], got {raw_stages!r}"
        )
    if stages_list != ["rl"]:
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: allowed_stages must be ['rl'], "
            f"got {stages_list!r}"
        )

    license_status = str(row.get("license_status") or "").strip()
    if license_status != "permissive":
        raise ValueError(
            f"RL license violation for {candidate_id!r}: license_status must be 'permissive', "
            f"got {license_status!r}"
        )

    stage_lock = str(row.get("stage_lock") or "").strip()
    if stage_lock in _FORBIDDEN_STAGE_LOCKS:
        raise ValueError(
            f"RL stage-lock violation for {candidate_id!r}: forbidden stage_lock={stage_lock!r}"
        )
    if stage_lock not in ("", "auto"):
        raise ValueError(
            f"RL stage-lock violation for {candidate_id!r}: unrecognized stage_lock={stage_lock!r}"
        )

    rl_subsplit = str(row.get("rl_subsplit") or "").strip()
    if rl_subsplit not in _VALID_RL_SUBSPLITS:
        raise ValueError(
            f"RL subsplit violation for {candidate_id!r}: rl_subsplit must be 'rl_train' or "
            f"'rl_val', got {rl_subsplit!r}"
        )

    repo_cluster_id = str(row.get("repo_cluster_id") or "").strip()
    if not repo_cluster_id:
        raise ValueError(
            f"Routing record for {candidate_id!r} is missing non-empty 'repo_cluster_id'"
        )

    spdx_license = str(row.get("spdx_license") or "").strip()
    if not spdx_license:
        raise ValueError(
            f"Routing record for {candidate_id!r} is missing verified 'spdx_license'"
        )

    source_repo = str(
        row.get("module_or_repo")
        or row.get("source_repo")
        or row.get("normalized_repo_url")
        or ""
    ).strip()
    if not source_repo:
        raise ValueError(
            f"Routing record for {candidate_id!r} is missing 'module_or_repo' / 'source_repo'"
        )

    version_or_sha = str(
        row.get("version_or_sha") or row.get("source_version_or_sha") or "0.1.0"
    ).strip()
    quality_tier = str(row.get("quality_tier") or "tier1_verified").strip()

    return {
        "candidate_id": candidate_id,
        "repo_cluster_id": repo_cluster_id,
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "rl_subsplit": rl_subsplit,
        "license_status": "permissive",
        "spdx_license": spdx_license,
        "stage_lock": stage_lock or "auto",
        "source_repo": source_repo,
        "source_version_or_sha": version_or_sha,
        "quality_tier": quality_tier,
    }


# ---------------------------------------------------------------------------
# 2. MoonBit 1.0 Lexical Helpers, Signature Parsing & Constant Stub Synthesis
# ---------------------------------------------------------------------------


def _is_test_mbt_path(rel_path: str) -> bool:
    fname = rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return fname.endswith(("_test.mbt", "_wbtest.mbt")) or fname in (
        "test.mbt",
        "tests.mbt",
        RLVR_EVAL_TEST_FILENAME.lower(),
    )


def _is_blackbox_test_mbt_path(rel_path: str) -> bool:
    fname = rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return fname.endswith("_test.mbt") or fname in ("test.mbt", "tests.mbt")


def _split_top_level_delimited(text: str, sep: str = ",") -> list[str]:
    """Split `text` on `sep` at bracket/paren/brace depth 0 outside string/char literals."""
    parts: list[str] = []
    cur: list[str] = []
    dp = db = dc = 0
    in_str = False
    in_chr = False
    escaped = False
    i = 0
    n = len(text)
    sep_len = len(sep)

    while i < n:
        ch = text[i]
        if in_str:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch in ("'", "\n"):
                in_chr = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            cur.append(ch)
            i += 1
            continue
        if ch == "'":
            in_chr = True
            cur.append(ch)
            i += 1
            continue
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
        elif dp == 0 and db == 0 and dc == 0 and text.startswith(sep, i):
            parts.append("".join(cur).strip())
            cur = []
            i += sep_len
            continue

        cur.append(ch)
        i += 1

    tail = "".join(cur).strip()
    if tail or parts:
        parts.append(tail)
    return [p for p in parts if p]


def _find_matching_delim(
    text: str, open_idx: int, open_ch: str, close_ch: str
) -> int:
    """Find the index of `close_ch` matching `text[open_idx] == open_ch` outside strings/comments."""
    depth = 0
    in_str = False
    in_chr = False
    in_line_comment = False
    interp_stack: list[int] = []
    i = open_idx
    n = len(text)

    while i < n:
        ch = text[i]
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("'", "\n"):
                in_chr = False
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                if text[i + 1] == "{":
                    if open_ch == "{":
                        depth += 1
                        interp_stack.append(depth - 1)
                    else:
                        interp_stack.append(-1)
                    in_str = False
                    i += 2
                    continue
                i += 2
                continue
            if ch in ('"', "\n"):
                in_str = False
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            in_line_comment = True
            i += 2
            continue
        if ch in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            in_line_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'":
            in_chr = True
            i += 1
            continue

        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if open_ch == "{" and interp_stack and depth == interp_stack[-1]:
                interp_stack.pop()
                in_str = True
                i += 1
                continue
            if depth == 0:
                return i
        elif ch == "}" and interp_stack and interp_stack[-1] == -1:
            interp_stack.pop()
            in_str = True
        i += 1

    return -1


def _extract_param_binder_name(param_chunk: str) -> str | None:
    """Extract the local MoonBit variable name bound by a single parameter declaration."""
    s = param_chunk.strip()
    if not s:
        return None

    # Isolate binder before first top-level `:` (ignoring `::`) or `=`
    dp = db = dc = 0
    in_str = False
    escaped = False
    cut = len(s)
    i = 0
    while i < len(s):
        ch = s[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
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
        elif dp == 0 and db == 0 and dc == 0:
            if ch == ":" and not (i + 1 < len(s) and s[i + 1] == ":") and not (i > 0 and s[i - 1] == ":"):
                cut = i
                break
            if ch == "=":
                cut = i
                break
        i += 1

    binder = s[:cut].strip()
    if binder.startswith("mut ") or binder.startswith("mut\t"):
        binder = binder[3:].strip()

    # Handle `label~inner`, `label~`, `opt?inner`, `opt?`
    for marker in ("~", "?"):
        if marker in binder:
            left, right = binder.split(marker, 1)
            local = right.strip() if right.strip() else left.strip()
            binder = local
            break

    if not binder or binder == "_" or binder.startswith("_"):
        return None
    if re.match(r"^[A-Za-z][A-Za-z0-9_]*$", binder):
        return binder
    return None


def _parse_generic_param_names(bracket_content: str) -> tuple[str, ...]:
    names: list[str] = []
    for item in _split_top_level_delimited(bracket_content, ","):
        head = item.split(":", 1)[0].strip()
        if re.match(r"^[A-Z][A-Za-z0-9_]*$", head):
            names.append(head)
    return tuple(names)


_HOLLOWABLE_SYMBOL_KINDS: tuple[str, ...] = ("fn", "method", "trait_impl")

# Return-type & error-effect inference table for MoonBit core/stdlib trait methods
# whose `impl Trait for Type with method(...)` header omits `-> Ret`.
_CORE_TRAIT_METHOD_SIGNATURES: dict[tuple[str, str], tuple[str, bool, str]] = {
    ("Eq", "equal"): ("Bool", False, ""),
    ("Eq", "op_equal"): ("Bool", False, ""),
    ("Compare", "compare"): ("Int", False, ""),
    ("Hash", "hash_combine"): ("Unit", False, ""),
    ("Hash", "hash"): ("Int", False, ""),
    ("Show", "output"): ("Unit", False, ""),
    ("Show", "to_string"): ("String", False, ""),
    ("Add", "add"): ("Self", False, ""),
    ("Add", "op_add"): ("Self", False, ""),
    ("Sub", "sub"): ("Self", False, ""),
    ("Sub", "op_sub"): ("Self", False, ""),
    ("Mul", "mul"): ("Self", False, ""),
    ("Mul", "op_mul"): ("Self", False, ""),
    ("Div", "div"): ("Self", False, ""),
    ("Div", "op_div"): ("Self", False, ""),
    ("Mod", "mod"): ("Self", False, ""),
    ("Mod", "op_mod"): ("Self", False, ""),
    ("Neg", "neg"): ("Self", False, ""),
    ("Neg", "op_neg"): ("Self", False, ""),
    ("BitAnd", "land"): ("Self", False, ""),
    ("BitOr", "lor"): ("Self", False, ""),
    ("BitXor", "lxor"): ("Self", False, ""),
    ("Shl", "shl"): ("Self", False, ""),
    ("Shr", "shr"): ("Self", False, ""),
    ("Default", "default"): ("Self", False, ""),
    ("ToJson", "to_json"): ("Json", False, ""),
    ("FromJson", "from_json"): ("Self", True, "@json.JsonDecodeError"),
}


def _parse_return_and_raise_tail(tail: str) -> tuple[str, bool, str, bool]:
    """Parse `(ret_type, has_raise, error_type, has_explicit_arrow)` from signature tail after `)`."""
    dp = db = 0
    arrow_idx = -1
    for idx in range(len(tail) - 1):
        ch = tail[idx]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif dp == 0 and db == 0 and tail[idx : idx + 2] == "->":
            arrow_idx = idx
            break

    has_raise = False
    error_type = ""
    if arrow_idx == -1:
        ret_type = "Unit"
        effect_zone = tail
    else:
        effect_zone = tail[arrow_idx + 2 :].strip()
        ret_type = effect_zone

    for m in re.finditer(r"\b(raise|noraise)\b", effect_zone):
        prefix = effect_zone[: m.start()]
        if prefix.count("(") == prefix.count(")") and prefix.count("[") == prefix.count("]"):
            if arrow_idx != -1:
                ret_type = prefix.strip() or "Unit"
            if m.group(1) == "raise":
                has_raise = True
                error_type = effect_zone[m.end() :].strip()
            break

    return ret_type or "Unit", has_raise, error_type, arrow_idx != -1


def _parse_local_traits_from_sources(
    sources: Iterable[str],
) -> dict[tuple[str, str], tuple[str, bool, str]]:
    """Extract `(trait_name, method_name) -> (return_type, has_raise, error_type)` from local `trait` blocks."""
    registry: dict[tuple[str, str], tuple[str, bool, str]] = {}
    trait_re = re.compile(
        r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+|priv[ \t]+)?trait[ \t]+([A-Z][A-Za-z0-9_]*)\b"
    )
    method_re = re.compile(
        r"^[ \t]*(?:async[ \t]+)?([a-z_][A-Za-z0-9_]*)[ \t]*(?:\[[^\]]*\][ \t]*)?\("
    )
    for raw_src in sources:
        src = _normalize_lf(raw_src)
        for m in trait_re.finditer(src):
            tr_name = m.group(1)
            line_end = src.find("\n", m.end())
            if line_end == -1:
                line_end = len(src)
            brace_pos = src.find("{", m.end(), line_end + 1)
            if brace_pos == -1:
                continue
            close_brace = _find_matching_delim(src, brace_pos, "{", "}")
            if close_brace == -1:
                continue
            body = src[brace_pos + 1 : close_brace]
            for raw_ln in body.splitlines():
                ln = raw_ln.split("//", 1)[0].strip()
                if not ln:
                    continue
                mm = method_re.match(ln)
                if not mm:
                    continue
                mname = mm.group(1)
                open_p = mm.end() - 1
                close_p = _find_matching_delim(ln, open_p, "(", ")")
                if close_p == -1:
                    continue
                tail = ln[close_p + 1 :].strip()
                ret_ty, has_r, err_ty, _has_arr = _parse_return_and_raise_tail(tail)
                registry[(tr_name, mname)] = (ret_ty, has_r, err_ty)
    return registry


def _extract_owner_type_from_method_params(raw_params: str, owner_base: str) -> str:
    """Recover parameterized receiver type (e.g. `Stack[T]`) from `self : Stack[T]` when present."""
    if not owner_base:
        return ""
    for chunk in _split_top_level_delimited(raw_params, ","):
        if ":" not in chunk:
            continue
        left, right = chunk.split(":", 1)
        b = left.strip().lstrip("mut").strip()
        if b in ("self", "_self"):
            rhs = right.split("=", 1)[0].strip()
            if rhs.startswith(owner_base) and (
                rhs == owner_base or rhs[len(owner_base) : len(owner_base) + 1] == "["
            ):
                return rhs
    return owner_base


def parse_pub_fn_signature(
    signature: str,
    *,
    name_hint: str = "",
    docstring: str = "",
    decl_start_byte: int = 0,
    decl_end_byte: int = 0,
    body_start_byte: int = 0,
    body_end_byte: int = 0,
    owner_type_hint: str = "",
) -> PubFnSpec:
    """Parse a source-level MoonBit 1.0 `pub fn` / `Type::method` / `Type[T]::method` header."""
    sig = _normalize_lf(signature).strip()
    if sig.endswith("{"):
        sig = sig[:-1].rstrip()

    fn_match = re.search(r"\bfn\b", sig)
    if not fn_match:
        raise ValueError(f"Invalid MoonBit function signature (missing 'fn'): {signature!r}")

    pos = fn_match.end()
    n = len(sig)
    while pos < n and sig[pos].isspace():
        pos += 1

    generic_params: tuple[str, ...] = ()
    if pos < n and sig[pos] == "[":
        close_b = _find_matching_delim(sig, pos, "[", "]")
        if close_b != -1:
            generic_params = _parse_generic_param_names(sig[pos + 1 : close_b])
            pos = close_b + 1

    while pos < n and sig[pos].isspace():
        pos += 1

    # Scan function name OR receiver type (`Type::method`, `Type[T]::method`, `@pkg.Type[T]::method`)
    head_start = pos
    while pos < n and sig[pos] not in ("(", "["):
        if sig[pos : pos + 2] == "::":
            break
        pos += 1
    head_ident = sig[head_start:pos].strip()

    owner_type = ""
    owner_type_expr = ""
    method_name = ""
    parsed_name = ""

    # Case 1: Parameterized receiver `Type[T]::method(...)` or legacy generic fn `foo[T](...)`
    if pos < n and sig[pos] == "[":
        close_b2 = _find_matching_delim(sig, pos, "[", "]")
        if close_b2 != -1:
            bracket_inner = sig[pos + 1 : close_b2]
            extra_gp = _parse_generic_param_names(bracket_inner)
            generic_params = tuple(dict.fromkeys((*generic_params, *extra_gp)))
            after_b2 = close_b2 + 1
            while after_b2 < n and sig[after_b2].isspace():
                after_b2 += 1
            if sig[after_b2 : after_b2 + 2] == "::":
                # Parameterized receiver `Type[T]::method`
                owner_type = head_ident
                owner_type_expr = f"{head_ident}[{bracket_inner.strip()}]"
                pos = after_b2 + 2
                while pos < n and sig[pos].isspace():
                    pos += 1
                m_start = pos
                while pos < n and sig[pos] not in ("(", "["):
                    pos += 1
                method_name = sig[m_start:pos].strip()
                parsed_name = f"{owner_type}::{method_name}" if owner_type and method_name else (name_hint or head_ident)
                # Optional method-level generics `Type[T]::method[U](...)`
                if pos < n and sig[pos] == "[":
                    close_b3 = _find_matching_delim(sig, pos, "[", "]")
                    if close_b3 != -1:
                        m_gp = _parse_generic_param_names(sig[pos + 1 : close_b3])
                        generic_params = tuple(dict.fromkeys((*generic_params, *m_gp)))
                        pos = close_b3 + 1
                        while pos < n and sig[pos].isspace():
                            pos += 1
            else:
                parsed_name = head_ident or name_hint
                pos = after_b2
    elif sig[pos : pos + 2] == "::":
        # Non-parameterized receiver `Type::method(...)` or `pub fn[T] Type::method(...)`
        owner_type = head_ident
        owner_type_expr = head_ident
        pos += 2
        while pos < n and sig[pos].isspace():
            pos += 1
        m_start = pos
        while pos < n and sig[pos] not in ("(", "["):
            pos += 1
        method_name = sig[m_start:pos].strip()
        parsed_name = f"{owner_type}::{method_name}" if owner_type and method_name else (name_hint or head_ident)
        if pos < n and sig[pos] == "[":
            close_b3 = _find_matching_delim(sig, pos, "[", "]")
            if close_b3 != -1:
                m_gp = _parse_generic_param_names(sig[pos + 1 : close_b3])
                generic_params = tuple(dict.fromkeys((*generic_params, *m_gp)))
                pos = close_b3 + 1
                while pos < n and sig[pos].isspace():
                    pos += 1
    else:
        parsed_name = head_ident or name_hint

    if not owner_type and owner_type_hint:
        owner_type = owner_type_hint.strip()
        owner_type_expr = owner_type
    if not owner_type and "::" in parsed_name:
        o_part, m_part = parsed_name.rsplit("::", 1)
        owner_type = o_part.strip()
        owner_type_expr = owner_type
        method_name = m_part.strip()

    params: list[str] = []
    raw_params = ""
    tail = ""
    if pos < n and sig[pos] == "(":
        close_p = _find_matching_delim(sig, pos, "(", ")")
        if close_p != -1:
            raw_params = sig[pos + 1 : close_p]
            for chunk in _split_top_level_delimited(raw_params, ","):
                p_name = _extract_param_binder_name(chunk)
                if p_name is not None:
                    params.append(p_name)
            tail = sig[close_p + 1 :].strip()

    if owner_type and "[" not in owner_type_expr and raw_params:
        owner_type_expr = _extract_owner_type_from_method_params(raw_params, owner_type)

    ret_type, has_raise, error_type, _has_arrow = _parse_return_and_raise_tail(tail)
    eff_kind: Literal["fn", "method", "trait_impl"] = "method" if (owner_type or "::" in parsed_name) else "fn"
    eff_method = method_name or (parsed_name.rsplit("::", 1)[-1] if eff_kind == "method" else parsed_name)
    if name_hint and "::" in name_hint and "::" not in parsed_name:
        parsed_name = name_hint

    return PubFnSpec(
        name=parsed_name,
        signature=sig,
        docstring=docstring,
        params=tuple(params),
        generic_params=generic_params,
        return_type=ret_type or "Unit",
        has_raise=has_raise,
        error_type=error_type,
        decl_start_byte=decl_start_byte,
        decl_end_byte=decl_end_byte,
        body_start_byte=body_start_byte,
        body_end_byte=body_end_byte,
        kind=eff_kind,
        owner_type=owner_type_expr or owner_type,
        method_name=eff_method,
    )


def parse_pub_impl_signature(
    signature: str,
    *,
    name_hint: str = "",
    docstring: str = "",
    decl_start_byte: int = 0,
    decl_end_byte: int = 0,
    body_start_byte: int = 0,
    body_end_byte: int = 0,
    trait_name_hint: str = "",
    self_type_hint: str = "",
    method_name_hint: str = "",
    local_traits: Mapping[tuple[str, str], tuple[str, bool, str]] | None = None,
) -> PubFnSpec:
    """Parse a MoonBit 1.0 `pub impl[T] Trait for SelfType with method(...)` header.

    When `-> Ret` is omitted (standard for `Eq`, `Compare`, `Show`, `Add`, `Default`, `ToJson`,
    `FromJson`, etc.), resolves the return type via `local_traits` first and then
    `_CORE_TRAIT_METHOD_SIGNATURES` so constant-stub synthesis never misclassifies as `Unit`.
    """
    sig = _normalize_lf(signature).strip()
    if sig.endswith("{"):
        sig = sig[:-1].rstrip()

    impl_match = re.search(r"\bimpl\b", sig)
    if not impl_match:
        raise ValueError(f"Invalid MoonBit trait impl signature (missing 'impl'): {signature!r}")

    pos = impl_match.end()
    n = len(sig)
    while pos < n and sig[pos].isspace():
        pos += 1

    generic_params: tuple[str, ...] = ()
    if pos < n and sig[pos] == "[":
        close_b = _find_matching_delim(sig, pos, "[", "]")
        if close_b != -1:
            generic_params = _parse_generic_param_names(sig[pos + 1 : close_b])
            pos = close_b + 1

    rest = sig[pos:].strip()
    # Locate top-level `with` separating `Trait [for SelfType]` from `[fn] method(...)`
    with_idx = -1
    dp = db = 0
    for m in re.finditer(r"\bwith\b", rest):
        prefix = rest[: m.start()]
        if prefix.count("(") == prefix.count(")") and prefix.count("[") == prefix.count("]"):
            with_idx = m.start()
            break
    if with_idx == -1:
        raise ValueError(f"Invalid MoonBit trait impl signature (missing 'with'): {signature!r}")

    header_left = rest[:with_idx].strip()
    header_right = rest[with_idx + len("with") :].strip()

    # Split `header_left` on top-level `for` -> `(trait_name, self_type)`
    parsed_trait = ""
    parsed_self = ""
    for_idx = -1
    for m in re.finditer(r"\bfor\b", header_left):
        prefix = header_left[: m.start()]
        if prefix.count("(") == prefix.count(")") and prefix.count("[") == prefix.count("]"):
            for_idx = m.start()
            break
    if for_idx != -1:
        parsed_trait = header_left[:for_idx].strip()
        parsed_self = header_left[for_idx + len("for") :].strip()
    else:
        parsed_trait = header_left

    trait_name = trait_name_hint.strip() or parsed_trait
    self_type = self_type_hint.strip() or parsed_self

    # Optional `fn` keyword right after `with` (e.g. `with fn equal(...)`)
    if re.match(r"^fn\b", header_right):
        header_right = header_right[2:].strip()

    rpos = 0
    rn = len(header_right)
    m_start = rpos
    while rpos < rn and header_right[rpos] not in ("(", "["):
        rpos += 1
    parsed_method = header_right[m_start:rpos].strip()
    method_name = method_name_hint.strip() or parsed_method

    if rpos < rn and header_right[rpos] == "[":
        close_mb = _find_matching_delim(header_right, rpos, "[", "]")
        if close_mb != -1:
            m_gp = _parse_generic_param_names(header_right[rpos + 1 : close_mb])
            generic_params = tuple(dict.fromkeys((*generic_params, *m_gp)))
            rpos = close_mb + 1
            while rpos < rn and header_right[rpos].isspace():
                rpos += 1

    params: list[str] = []
    tail = ""
    if rpos < rn and header_right[rpos] == "(":
        close_p = _find_matching_delim(header_right, rpos, "(", ")")
        if close_p != -1:
            raw_params = header_right[rpos + 1 : close_p]
            for chunk in _split_top_level_delimited(raw_params, ","):
                p_name = _extract_param_binder_name(chunk)
                if p_name is not None:
                    params.append(p_name)
            tail = header_right[close_p + 1 :].strip()

    ret_type, has_raise, error_type, has_arrow = _parse_return_and_raise_tail(tail)
    if not has_arrow:
        short_trait = trait_name.rsplit(".", 1)[-1].split("[", 1)[0].strip()
        inferred: tuple[str, bool, str] | None = None
        if local_traits and (short_trait, method_name) in local_traits:
            inferred = local_traits[(short_trait, method_name)]
        elif (short_trait, method_name) in _CORE_TRAIT_METHOD_SIGNATURES:
            inferred = _CORE_TRAIT_METHOD_SIGNATURES[(short_trait, method_name)]
        if inferred is not None:
            ret_type, inf_raise, inf_err = inferred
            if not has_raise and inf_raise:
                has_raise = True
                error_type = inf_err

    full_name = name_hint.strip() or (
        f"{trait_name}::{self_type}::{method_name}"
        if self_type
        else f"{trait_name}::{method_name}"
    )

    return PubFnSpec(
        name=full_name,
        signature=sig,
        docstring=docstring,
        params=tuple(params),
        generic_params=generic_params,
        return_type=ret_type or "Unit",
        has_raise=has_raise,
        error_type=error_type,
        decl_start_byte=decl_start_byte,
        decl_end_byte=decl_end_byte,
        body_start_byte=body_start_byte,
        body_end_byte=body_end_byte,
        kind="trait_impl",
        owner_type=self_type,
        trait_name=trait_name,
        method_name=method_name,
    )


def _strip_outer_grouping_parens(type_str: str) -> str:
    s = type_str.strip()
    while s.startswith("(") and s.endswith(")"):
        if _find_matching_delim(s, 0, "(", ")") != len(s) - 1:
            break
        inner = s[1:-1].strip()
        # If there is a top-level comma, `(A, B)` is a tuple, not grouping parens!
        if len(_split_top_level_delimited(inner, ",")) > 1:
            break
        if not inner:
            return "Unit"
        s = inner
    return s


def _parse_local_types_from_sources(sources: Iterable[str]) -> dict[str, _LocalTypeInfo]:
    """Extract lightweight `struct`, `tuple_struct`, `enum`, `suberror`, and `type` descriptors."""
    registry: dict[str, _LocalTypeInfo] = {}
    decl_re = re.compile(
        r"(?m)^[ \t]*(pub(?:\([^)]*\))?[ \t]+|priv[ \t]+)?(struct|enum|suberror|type)[ \t]+"
        r"([A-Z][A-Za-z0-9_]*)(?:[ \t]*\[([^\n\]]+)\])?"
    )
    for raw_src in sources:
        src = _normalize_lf(raw_src)
        for m in decl_re.finditer(src):
            vis_str = (m.group(1) or "").strip()
            is_pub = vis_str.startswith("pub")
            kind: Any = m.group(2)
            tname = m.group(3)
            gp = _parse_generic_param_names(m.group(4) or "")
            rest_pos = m.end()
            line_end = src.find("\n", rest_pos)
            if line_end == -1:
                line_end = len(src)
            line_tail = src[rest_pos:line_end].split("//", 1)[0].strip()
            brace_pos = src.find("{", rest_pos)

            # Tuple struct: `struct Foo(Int)` / `pub(all) struct Pair[T](T, Int)`
            if kind == "struct" and line_tail.startswith("("):
                open_p = src.find("(", rest_pos, line_end)
                close_p = _find_matching_delim(src, open_p, "(", ")") if open_p != -1 else -1
                if close_p != -1:
                    raw_targs = _split_top_level_delimited(src[open_p + 1 : close_p], ",")
                    t_fields: list[str] = []
                    for targ in raw_targs:
                        cleaned_arg = re.sub(
                            r"^(?:pub(?:\([^)]*\))?[ \t]+|priv[ \t]+|mut[ \t]+)+",
                            "",
                            targ.strip(),
                        ).strip()
                        if cleaned_arg:
                            t_fields.append(cleaned_arg)
                    registry[tname] = _LocalTypeInfo(
                        kind="tuple_struct",
                        name=tname,
                        is_pub=is_pub,
                        generic_params=gp,
                        tuple_fields=tuple(t_fields),
                    )
                    continue

            if kind == "type" and (brace_pos == -1 or brace_pos > line_end):
                underlying = line_tail
                if underlying.startswith("="):
                    alias_target = underlying[1:].strip()
                    registry[tname] = _LocalTypeInfo(
                        kind="type_alias",
                        name=tname,
                        is_pub=is_pub,
                        generic_params=gp,
                        underlying_type=alias_target,
                    )
                else:
                    registry[tname] = _LocalTypeInfo(
                        kind="type",
                        name=tname,
                        is_pub=is_pub,
                        generic_params=gp,
                        underlying_type=underlying,
                    )
                continue

            if brace_pos == -1 or brace_pos > line_end + 20:
                if kind == "suberror":
                    payload = line_tail
                    if payload.startswith("(") and payload.endswith(")"):
                        inner_args = tuple(
                            a.split(":", 1)[-1].strip()
                            for a in _split_top_level_delimited(payload[1:-1], ",")
                            if a.strip()
                        )
                        variants = ((tname, inner_args),)
                    else:
                        variants = ((tname, (payload,) if payload else ()),)
                    registry[tname] = _LocalTypeInfo(
                        kind="suberror",
                        name=tname,
                        is_pub=is_pub,
                        generic_params=gp,
                        variants=variants,
                    )
                continue

            close_brace = _find_matching_delim(src, brace_pos, "{", "}")
            if close_brace == -1:
                continue
            body = src[brace_pos + 1 : close_brace]

            if kind == "struct":
                fields: list[tuple[str, str]] = []
                for raw_ln in re.split(r"[\n;]", body):
                    ln = raw_ln.split("//", 1)[0].strip()
                    if not ln or ":" not in ln:
                        continue
                    f_left, f_right = ln.split(":", 1)
                    f_left_toks = f_left.strip().split()
                    fname = f_left_toks[-1] if f_left_toks else ""
                    ftype = f_right.split("=", 1)[0].strip().rstrip(",")
                    if re.match(r"^[a-z_][A-Za-z0-9_]*$", fname) and ftype:
                        fields.append((fname, ftype))
                registry[tname] = _LocalTypeInfo(
                    kind="struct",
                    name=tname,
                    is_pub=is_pub,
                    generic_params=gp,
                    fields=tuple(fields),
                )
            elif kind in ("enum", "suberror"):
                variants_list: list[tuple[str, tuple[str, ...]]] = []
                for raw_ln in re.split(r"[\n;]", body):
                    ln = raw_ln.split("//", 1)[0].strip().rstrip(",")
                    if not ln:
                        continue
                    vm = re.match(r"^([A-Z][A-Za-z0-9_]*)(.*)$", ln)
                    if not vm:
                        continue
                    vname = vm.group(1)
                    vrest = vm.group(2).strip()
                    if not vrest or vrest.startswith("="):
                        variants_list.append((vname, ()))
                    elif vrest.startswith("("):
                        close_vp = _find_matching_delim(vrest, 0, "(", ")")
                        if close_vp != -1:
                            raw_args = _split_top_level_delimited(vrest[1:close_vp], ",")
                            arg_types: list[str] = []
                            labeled = False
                            for a in raw_args:
                                if "~" in a and ":" in a:
                                    labeled = True
                                    break
                                arg_types.append(a.split(":", 1)[-1].strip())
                            if not labeled:
                                variants_list.append((vname, tuple(arg_types)))
                registry[tname] = _LocalTypeInfo(
                    kind=kind,
                    name=tname,
                    is_pub=is_pub,
                    generic_params=gp,
                    variants=tuple(variants_list),
                )

    return registry


def _substitute_type_params(type_expr: str, subst: Mapping[str, str]) -> str:
    if not subst or not type_expr:
        return type_expr
    pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in subst) + r")\b")
    return pat.sub(lambda m: subst[m.group(1)], type_expr)


def default_constant_expr_for_type(
    return_type: str,
    *,
    variant: Literal["zero", "secondary"] = "zero",
    generic_params: Iterable[str] = (),
    local_types: Mapping[str, _LocalTypeInfo] | None = None,
    self_type: str = "",
    _depth: int = 0,
) -> str | None:
    """Synthesize a compilable MoonBit 1.0 constant literal for `return_type`.

    Supports `Self` resolution via `self_type`, generic local type substitution, tuple structs,
    `pub(all) struct`, `pub(open) enum`, type aliases, and both primary zero-values (`zero`)
    and distinct secondary values (`secondary`).
    """
    if _depth > 6:
        return None

    gp_set = set(generic_params)
    t = _strip_outer_grouping_parens(return_type)

    # Resolve `Self` using owner/receiver `self_type` (both bare `Self` and nested `Self?`, `Array[Self]`)
    if self_type and re.search(r"\bSelf\b", t):
        resolved_t = re.sub(r"\bSelf\b", lambda _m: self_type.strip(), t)
        if resolved_t != t:
            return default_constant_expr_for_type(
                resolved_t,
                variant=variant,
                generic_params=gp_set,
                local_types=local_types,
                self_type="",
                _depth=_depth + 1,
            )

    if t in ("", "Unit", "()"):
        return "()" if variant == "zero" else None

    # Postfix `T?` sugar for `Option[T]`
    if t.endswith("?"):
        inner = t[:-1].strip()
        if variant == "zero":
            return "None"
        inner_zero = default_constant_expr_for_type(
            inner,
            variant="zero",
            generic_params=gp_set,
            local_types=local_types,
            self_type=self_type,
            _depth=_depth + 1,
        )
        return f"Some({inner_zero})" if inner_zero is not None else None

    # Tuple `(T1, T2, ...)`
    if t.startswith("(") and t.endswith(")"):
        elems = _split_top_level_delimited(t[1:-1], ",")
        if len(elems) >= 2:
            if variant == "zero":
                z_items: list[str] = []
                for el in elems:
                    zv = default_constant_expr_for_type(
                        el,
                        variant="zero",
                        generic_params=gp_set,
                        local_types=local_types,
                        self_type=self_type,
                        _depth=_depth + 1,
                    )
                    if zv is None:
                        return None
                    z_items.append(zv)
                return f"({', '.join(z_items)})"

            s_items: list[str] = []
            changed = False
            for el in elems:
                sv = default_constant_expr_for_type(
                    el,
                    variant="secondary",
                    generic_params=gp_set,
                    local_types=local_types,
                    self_type=self_type,
                    _depth=_depth + 1,
                )
                if sv is not None:
                    s_items.append(sv)
                    changed = True
                else:
                    zv = default_constant_expr_for_type(
                        el,
                        variant="zero",
                        generic_params=gp_set,
                        local_types=local_types,
                        self_type=self_type,
                        _depth=_depth + 1,
                    )
                    if zv is None:
                        return None
                    s_items.append(zv)
            return f"({', '.join(s_items)})" if changed else None

    # Bare uninstantiated generic type variable (e.g. `T`) has no closed-form constant
    if t in gp_set:
        return None

    primitives: dict[str, tuple[str, str | None]] = {
        "Int": ("0", "1"),
        "Int32": ("0", "1"),
        "@int.T": ("0", "1"),
        "Int64": ("0L", "1L"),
        "@int64.T": ("0L", "1L"),
        "Int16": ("(0 : Int16)", "(1 : Int16)"),
        "UInt": ("0U", "1U"),
        "@uint.T": ("0U", "1U"),
        "UInt64": ("0UL", "1UL"),
        "@uint64.T": ("0UL", "1UL"),
        "UInt16": ("(0 : UInt16)", "(1 : UInt16)"),
        "Float": ("0.0", "1.0"),
        "@float.T": ("0.0", "1.0"),
        "Double": ("0.0", "1.0"),
        "@double.T": ("0.0", "1.0"),
        "Bool": ("false", "true"),
        "String": ('""', '"a"'),
        "StringView": ('""[:]', '"a"[:]'),
        "@string.View": ('""[:]', '"a"[:]'),
        "Char": ("'a'", "'b'"),
        "Byte": ("b'\\x00'", "b'\\x01'"),
        "Bytes": ('b""', 'b"a"'),
        "Json": ("Json::null()", "Json::boolean(true)"),
        "@json.Json": ("Json::null()", "Json::boolean(true)"),
    }
    if t in primitives:
        z_expr, s_expr = primitives[t]
        return z_expr if variant == "zero" else s_expr

    # Parametric containers `Container[...]`
    brack_idx = t.find("[")
    if brack_idx != -1 and t.endswith("]"):
        base = t[:brack_idx].strip()
        inner_raw = t[brack_idx + 1 : -1].strip()
        type_args = _split_top_level_delimited(inner_raw, ",")

        if base in ("Option", "@option.T") and len(type_args) == 1:
            if variant == "zero":
                return "None"
            iz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            return f"Some({iz})" if iz is not None else None

        if base in ("Array", "FixedArray", "ReadOnlyArray") and len(type_args) == 1:
            if variant == "zero":
                return "[]"
            iz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            return f"[{iz}]" if iz is not None else None

        if base == "ArrayView" and len(type_args) == 1:
            if variant == "zero":
                return "[][:]"
            iz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            return f"[{iz}][:]" if iz is not None else None

        if base in ("Map", "@map.T") and len(type_args) == 2:
            if variant == "zero":
                return "{}"
            kz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            vz = default_constant_expr_for_type(
                type_args[1],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            return f"{{ {kz}: {vz} }}" if (kz is not None and vz is not None) else None

        if base == "Result" and len(type_args) == 2:
            ok_z = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            err_z = default_constant_expr_for_type(
                type_args[1],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            if variant == "zero":
                if ok_z is not None:
                    return f"Ok({ok_z})"
                if err_z is not None:
                    return f"Err({err_z})"
                return None
            ok_s = default_constant_expr_for_type(
                type_args[0],
                variant="secondary",
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            if ok_s is not None:
                return f"Ok({ok_s})"
            if ok_z is not None and err_z is not None:
                return f"Err({err_z})"
            return None
    else:
        base = t
        type_args = []

    # Package-local `struct` / `tuple_struct` / `enum` / `suberror` / `type` / `type_alias` lookup
    short_base = base.rsplit(".", 1)[-1]
    if local_types and short_base in local_types:
        tinfo = local_types[short_base]
        subst_map: dict[str, str] = {}
        if tinfo.generic_params:
            if type_args and len(type_args) == len(tinfo.generic_params):
                subst_map = dict(zip(tinfo.generic_params, type_args))
            elif not type_args:
                # Uninstantiated generic local type without args: treat its params as opaque
                gp_set = gp_set | set(tinfo.generic_params)
            else:
                return None

        if tinfo.kind == "type_alias" and tinfo.underlying_type:
            sub_u = _substitute_type_params(tinfo.underlying_type, subst_map)
            return default_constant_expr_for_type(
                sub_u,
                variant=variant,
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )

        if tinfo.kind == "type" and tinfo.underlying_type:
            sub_u = _substitute_type_params(tinfo.underlying_type, subst_map)
            inner_c = default_constant_expr_for_type(
                sub_u,
                variant=variant,
                generic_params=gp_set,
                local_types=local_types,
                self_type=self_type,
                _depth=_depth + 1,
            )
            return f"{short_base}({inner_c})" if inner_c is not None else None

        if tinfo.kind == "tuple_struct":
            if not tinfo.tuple_fields:
                return f"{short_base}()" if variant == "zero" else None
            t_vals: list[str] = []
            any_sec = False
            for raw_ft in tinfo.tuple_fields:
                ft = _substitute_type_params(raw_ft, subst_map)
                fv = default_constant_expr_for_type(
                    ft,
                    variant=variant,
                    generic_params=gp_set,
                    local_types=local_types,
                    self_type=self_type,
                    _depth=_depth + 1,
                )
                if fv is not None and variant == "secondary":
                    any_sec = True
                elif fv is None and variant == "secondary":
                    fv = default_constant_expr_for_type(
                        ft,
                        variant="zero",
                        generic_params=gp_set,
                        local_types=local_types,
                        self_type=self_type,
                        _depth=_depth + 1,
                    )
                if fv is None:
                    return None
                t_vals.append(fv)
            if variant == "secondary" and not any_sec:
                return None
            return f"{short_base}({', '.join(t_vals)})"

        if tinfo.kind == "struct":
            if not tinfo.fields:
                return f"{short_base}::{{  }}" if variant == "zero" else None
            field_assigns: list[str] = []
            any_sec = False
            for fname, raw_ft in tinfo.fields:
                ft = _substitute_type_params(raw_ft, subst_map)
                fv = default_constant_expr_for_type(
                    ft,
                    variant=variant,
                    generic_params=gp_set,
                    local_types=local_types,
                    self_type=self_type,
                    _depth=_depth + 1,
                )
                if fv is not None and variant == "secondary":
                    any_sec = True
                elif fv is None and variant == "secondary":
                    fv = default_constant_expr_for_type(
                        ft,
                        variant="zero",
                        generic_params=gp_set,
                        local_types=local_types,
                        self_type=self_type,
                        _depth=_depth + 1,
                    )
                if fv is None:
                    return None
                field_assigns.append(f"{fname}: {fv}")
            if variant == "secondary" and not any_sec:
                return None
            return "{ " + ", ".join(field_assigns) + " }"

        if tinfo.kind in ("enum", "suberror") and tinfo.variants:
            built_variants: list[str] = []
            for vname, vargs in tinfo.variants:
                if not vargs:
                    built_variants.append(vname)
                else:
                    arg_exprs: list[str] = []
                    ok = True
                    for raw_at in vargs:
                        at = _substitute_type_params(raw_at, subst_map)
                        ae = default_constant_expr_for_type(
                            at,
                            variant="zero",
                            generic_params=gp_set,
                            local_types=local_types,
                            self_type=self_type,
                            _depth=_depth + 1,
                        )
                        if ae is None:
                            ok = False
                            break
                        arg_exprs.append(ae)
                    if ok:
                        built_variants.append(f"{vname}({', '.join(arg_exprs)})")
            if built_variants:
                if variant == "zero":
                    return built_variants[0]
                if len(built_variants) >= 2:
                    return built_variants[1]

    return None


def _build_unreachable_raise_lines(
    error_type: str,
    local_types: Mapping[str, _LocalTypeInfo],
    *,
    params: Sequence[str] = (),
) -> list[str]:
    """Synthesize a warning-free unreachable `raise` guard for `pub fn ... raise <Err>` stubs."""
    err_raw = error_type.strip()
    err_clean = err_raw.rsplit(".", 1)[-1]
    raise_exprs: list[str] = []

    if err_clean == "JsonDecodeError":
        path_expr = params[1] if len(params) >= 2 else "@json.JsonPath::Root"
        ctor = err_raw if "." in err_raw else "@json.JsonDecodeError"
        raise_exprs.append(f'raise {ctor}(({path_expr}, "probe"))')
    elif err_clean and err_clean in local_types:
        tinfo = local_types[err_clean]
        for vname, vargs in tinfo.variants:
            if not vargs:
                raise_exprs.append(f"raise {vname}")
            else:
                v_vals = [
                    default_constant_expr_for_type(at, variant="zero", local_types=local_types)
                    for at in vargs
                ]
                if all(v is not None for v in v_vals):
                    raise_exprs.append(
                        f"raise {vname}({', '.join(v for v in v_vals if v is not None)})"
                    )

    if not raise_exprs and not err_clean:
        raise_exprs.append('fail("probe")')

    if not raise_exprs:
        return []

    lines = [
        "  let mut _probe_never = false",
        "  _probe_never = _probe_never && true",
    ]
    for idx, rexpr in enumerate(raise_exprs):
        kw = "if" if idx == 0 else "} else if"
        lines.append(f"  {kw} _probe_never {{")
        lines.append(f"    {rexpr}")
    lines.append("  }")
    return lines


# ---------------------------------------------------------------------------
# 3. Source Analysis (Native `MbtCoreBridge` + Pure-Python Fallback)
# ---------------------------------------------------------------------------


def _scan_symbols_fallback(source: str) -> list[dict[str, Any]]:
    """Pure-Python MoonBit 1.0 top-level `fn`, `impl`, and `test` byte-span scanner for `moon`-free tests."""
    norm = _normalize_lf(source)
    # Build codepoint -> UTF-8 byte offset table
    cp_to_u8 = [0]
    acc = 0
    for ch in norm:
        acc += len(ch.encode("utf-8"))
        cp_to_u8.append(acc)

    symbols: list[dict[str, Any]] = []
    fn_pat = re.compile(
        r"(?m)^([ \t]*)(pub(?:\([^)]*\))?[ \t]+)?(async[ \t]+)?fn\b"
    )
    impl_pat = re.compile(
        r"(?m)^([ \t]*)(pub(?:\([^)]*\))?[ \t]+)?impl\b"
    )
    test_pat = re.compile(
        r'(?m)^([ \t]*)(?:async[ \t]+)?test(?:[ \t]+"((?:\\.|[^"\\\n])*)")?(?:[ \t]*\([^)\n]*\))?[ \t]*\{'
    )

    pos = 0
    n = len(norm)
    while pos < n:
        mf = fn_pat.search(norm, pos)
        mi = impl_pat.search(norm, pos)
        mt = test_pat.search(norm, pos)
        candidates = [m for m in (mf, mi, mt) if m is not None]
        if not candidates:
            break
        m = min(candidates, key=lambda x: x.start())
        if m is mt:
            open_b = norm.find("{", m.start(), m.end())
            close_b = _find_matching_delim(norm, open_b, "{", "}")
            if close_b == -1:
                pos = m.end()
                continue
            tname = m.group(2) if m.group(2) is not None else "<anonymous_test>"
            ds = cp_to_u8[m.start()]
            de = cp_to_u8[close_b + 1]
            bs = cp_to_u8[open_b + 1]
            be = cp_to_u8[close_b]
            symbols.append(
                {
                    "kind": "test",
                    "name": tname,
                    "is_pub": False,
                    "is_async": False,
                    "has_raise": False,
                    "is_deprecated": False,
                    "signature": f'test "{tname}"',
                    "docstring": "",
                    "decl_start_byte": ds,
                    "decl_end_byte": de,
                    "body_start_byte": bs,
                    "body_end_byte": be,
                    "owner_type": "",
                    "trait_name": "",
                    "self_type": "",
                    "method_name": "",
                }
            )
            pos = close_b + 1
            continue

        # Top-level function (`mf`) or trait impl (`mi`) match: require column == 0
        if m.group(1):
            pos = m.end()
            continue

        # Scan forward to find header's opening `{` outside parens/brackets
        scan_i = m.start()
        dp = db = 0
        open_brace = -1
        while scan_i < n:
            ch = norm[scan_i]
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif dp == 0 and db == 0 and ch == "{":
                open_brace = scan_i
                break
            elif dp == 0 and db == 0 and ch == "=" and scan_i + 1 < n and norm[scan_i + 1] != ">":
                # extern fn `= "..."` stub
                break
            scan_i += 1

        if open_brace == -1:
            pos = m.end()
            continue
        close_brace = _find_matching_delim(norm, open_brace, "{", "}")
        if close_brace == -1:
            pos = m.end()
            continue

        sig_text = norm[m.start() : open_brace].strip()
        # Collect preceding `///` doc lines
        prefix_lines = norm[: m.start()].splitlines()
        doc_lines: list[str] = []
        for pln in reversed(prefix_lines):
            st = pln.strip()
            if st.startswith("///|"):
                rest = st[4:].strip()
                if rest:
                    doc_lines.append(rest)
                break
            if st.startswith("///"):
                doc_lines.append(st[3:].lstrip(" "))
            else:
                break
        doc_lines.reverse()

        is_pub = bool(m.group(2))
        if m is mi:
            try:
                spec = parse_pub_impl_signature(sig_text)
            except ValueError:
                pos = close_brace + 1
                continue
            symbols.append(
                {
                    "kind": "trait_impl",
                    "name": spec.name,
                    "is_pub": is_pub,
                    "is_async": False,
                    "has_raise": spec.has_raise,
                    "is_deprecated": False,
                    "signature": sig_text,
                    "docstring": "\n".join(doc_lines).strip(),
                    "decl_start_byte": cp_to_u8[m.start()],
                    "decl_end_byte": cp_to_u8[close_brace + 1],
                    "body_start_byte": cp_to_u8[open_brace + 1],
                    "body_end_byte": cp_to_u8[close_brace],
                    "owner_type": spec.owner_type,
                    "trait_name": spec.trait_name,
                    "self_type": spec.owner_type,
                    "method_name": spec.method_name,
                }
            )
            pos = close_brace + 1
            continue

        spec = parse_pub_fn_signature(sig_text)
        symbols.append(
            {
                "kind": spec.kind,
                "name": spec.name,
                "is_pub": is_pub,
                "is_async": bool(m.group(3)),
                "has_raise": spec.has_raise,
                "is_deprecated": False,
                "signature": sig_text,
                "docstring": "\n".join(doc_lines).strip(),
                "decl_start_byte": cp_to_u8[m.start()],
                "decl_end_byte": cp_to_u8[close_brace + 1],
                "body_start_byte": cp_to_u8[open_brace + 1],
                "body_end_byte": cp_to_u8[close_brace],
                "owner_type": spec.owner_type,
                "trait_name": "",
                "self_type": spec.owner_type,
                "method_name": spec.method_name if spec.kind == "method" else "",
            }
        )
        pos = close_brace + 1

    return symbols


def _analyze_mbt_source(
    filename: str,
    source: str,
    bridge: MbtCoreBridge | None = None,
) -> dict[str, Any]:
    norm = _normalize_lf(source)
    if bridge is not None:
        return bridge.analyze_source(filename, norm)
    return {
        "filename": filename,
        "has_parse_error": False,
        "symbols": _scan_symbols_fallback(norm),
    }


def _expand_private_decl_start_with_comments(src_bytes: bytes, decl_start: int) -> int:
    """Include immediately preceding `///` / `//` comment and `#attribute` / `@alert` lines
    attached to a stripped private `fn` so dangling attributes never attach to the next `pub fn`.
    """
    prefix = src_bytes[:decl_start].decode("utf-8", errors="replace")
    lines = prefix.split("\n")
    keep_count = len(lines) - 1
    while keep_count > 0:
        cand = lines[keep_count - 1].strip()
        if cand.startswith("//") or cand.startswith("#") or cand.startswith("@alert"):
            keep_count -= 1
        else:
            break
    kept_text = "\n".join(lines[:keep_count])
    if kept_text:
        return len((kept_text + "\n").encode("utf-8"))
    return 0


_TOP_PRIVATE_LET_OR_CONST_RE = re.compile(
    r"(?m)^(?:let[ \t]+(?:mut[ \t]+)?|const[ \t]+)([A-Za-z_][A-Za-z0-9_]*)\b"
)


_CONTINUATION_TAIL_RE = re.compile(r"(?:=|->|=>|::|\|>|[+\-*/%&|^,.:\[])$")


def _line_has_continuation_after_newline(norm: str, nl_idx: int, decl_start: int) -> bool:
    """Return `True` if a top-level `let`/`const` expression continues past newline `nl_idx`."""
    n = len(norm)
    line_start = norm.rfind("\n", decl_start, nl_idx)
    line_start = decl_start if line_start == -1 else line_start + 1
    code_tail = norm[line_start:nl_idx].split("//", 1)[0].rstrip()
    if code_tail and _CONTINUATION_TAIL_RE.search(code_tail):
        return True
    if nl_idx + 1 >= n:
        return False
    next_nl = norm.find("\n", nl_idx + 1)
    next_line = norm[nl_idx + 1 : (n if next_nl == -1 else next_nl)]
    next_stripped = next_line.strip()
    if not next_stripped or next_stripped.startswith("//"):
        return False
    return next_line[0] in (" ", "\t")


def _find_top_level_private_let_spans(
    norm: str,
    *,
    excluded_byte_ranges: Sequence[tuple[int, int]] = (),
) -> list[tuple[str, int, int]]:
    """Locate byte spans `(ident_name, start_byte, end_byte)` for top-level private `let`/`const`."""
    src_bytes = norm.encode("utf-8")
    cp_to_u8: list[int] = [0] * (len(norm) + 1)
    acc = 0
    for idx_ch, ch in enumerate(norm):
        acc += len(ch.encode("utf-8"))
        cp_to_u8[idx_ch + 1] = acc

    spans: list[tuple[str, int, int]] = []
    n = len(norm)
    for m in _TOP_PRIVATE_LET_OR_CONST_RE.finditer(norm):
        s_byte = cp_to_u8[m.start()]
        if any(rs <= s_byte < re_ for rs, re_ in excluded_byte_ranges):
            continue
        ident = m.group(1)
        # Scan forward until balanced delimiters and any multiline continuation end at newline
        dp = db = dc = 0
        in_str = False
        in_chr = False
        escaped = False
        in_comment = False
        in_raw_line = False
        j = m.start()
        end_cp = n
        while j < n:
            ch = norm[j]
            if in_comment:
                if ch == "\n":
                    in_comment = False
                    if dp == 0 and db == 0 and dc == 0 and not _line_has_continuation_after_newline(norm, j, m.start()):
                        end_cp = j + 1
                        break
                j += 1
                continue
            if in_raw_line:
                if ch == "\n":
                    in_raw_line = False
                    if dp == 0 and db == 0 and dc == 0 and not _line_has_continuation_after_newline(norm, j, m.start()):
                        end_cp = j + 1
                        break
                j += 1
                continue
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                j += 1
                continue
            if in_chr:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == "'":
                    in_chr = False
                j += 1
                continue
            if ch == "/" and j + 1 < n and norm[j + 1] == "/":
                in_comment = True
                j += 2
                continue
            if ch in ("#", "$") and j + 1 < n and norm[j + 1] == "|":
                in_raw_line = True
                j += 2
                continue
            if ch == '"':
                in_str = True
            elif ch == "'":
                in_chr = True
            elif ch == "(":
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
            elif ch == "\n" and dp == 0 and db == 0 and dc == 0:
                if not _line_has_continuation_after_newline(norm, j, m.start()):
                    end_cp = j + 1
                    break
            j += 1

        e_byte = cp_to_u8[end_cp]
        sc = _expand_private_decl_start_with_comments(src_bytes, s_byte)
        for rs, re_ in excluded_byte_ranges:
            if rs < re_ <= s_byte:
                sc = max(sc, re_)
        spans.append((ident, sc, e_byte))
    return spans


def _split_file_for_target_fns(
    ref_src: str,
    target_fn_names: Sequence[str],
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
) -> tuple[str, str] | None:
    """Split a multi-symbol file into `(target_ref_src, sibling_scaffold_src)`.

    Supports isolating either a single target (`len(target_fn_names) == 1`) or a cohesive group
    (`2..5` related `pub fn` / `method` / `trait_impl` targets). Moves sibling `pub` symbols,
    type declarations, non-`pub` `trait_impl` blocks, and private helpers reachable from siblings
    into `sibling_scaffold_src`, while moving the target symbol(s) and any exclusively-used
    private helpers/lets into `target_ref_src`.
    """
    target_set = {str(n).strip() for n in target_fn_names if str(n).strip()}
    if not target_set:
        return None
    norm = _normalize_lf(ref_src)
    ana = _analyze_mbt_source(filename, norm, bridge=bridge)
    if ana.get("has_parse_error"):
        return None

    src_bytes = norm.encode("utf-8")
    fn_syms = sorted(
        [
            s
            for s in ana.get("symbols", [])
            if isinstance(s, Mapping)
            and s.get("kind") in _HOLLOWABLE_SYMBOL_KINDS
            and int(s.get("decl_start_byte", -1)) >= 0
            and int(s.get("decl_end_byte", -1)) > int(s.get("decl_start_byte", -1))
        ],
        key=lambda s: int(s["decl_start_byte"]),
    )

    sym_spans: list[tuple[Mapping[str, Any], int, int]] = []
    prev_end = 0
    for sym in fn_syms:
        ds = int(sym["decl_start_byte"])
        de = int(sym["decl_end_byte"])
        sc = max(prev_end, _expand_private_decl_start_with_comments(src_bytes, ds))
        ec = de + (1 if de < len(src_bytes) and src_bytes[de : de + 1] == b"\n" else 0)
        sym_spans.append((sym, sc, ec))
        prev_end = ec

    target_entries: list[tuple[Mapping[str, Any], int, int]] = []
    priv_fn_entries: list[tuple[str, int, int, str]] = []
    fn_byte_ranges: list[tuple[int, int]] = []
    matched_names: set[str] = set()
    for sym, sc, ec in sym_spans:
        fn_byte_ranges.append((sc, ec))
        sname = str(sym.get("name") or "")
        skind = str(sym.get("kind") or "")
        if sym.get("is_pub", False):
            if sname in target_set and int(sym.get("body_start_byte", -1)) >= 0:
                target_entries.append((sym, sc, ec))
                matched_names.add(sname)
        else:
            # Hard invariant: non-`pub` `trait_impl` blocks are NEVER treated as removable private
            # helpers; they remain intact in `sibling_scaffold_src`.
            if skind == "trait_impl":
                continue
            short_n = sname.rsplit("::", 1)[-1]
            if short_n:
                priv_fn_entries.append((short_n, sc, ec, src_bytes[sc:ec].decode("utf-8")))

    if not target_entries or len(matched_names) != len(target_set):
        return None

    target_entries.sort(key=lambda x: x[1])
    target_raw_parts = [src_bytes[t_sc:t_ec].decode("utf-8") for _sym, t_sc, t_ec in target_entries]
    target_raw_joined = "\n\n".join(p.strip() for p in target_raw_parts if p.strip())

    priv_let_spans = _find_top_level_private_let_spans(norm, excluded_byte_ranges=fn_byte_ranges)
    priv_items: list[tuple[str, int, int, str]] = list(priv_fn_entries)
    for lname, lsc, lec in priv_let_spans:
        priv_items.append((lname, lsc, lec, src_bytes[lsc:lec].decode("utf-8")))
    priv_items.sort(key=lambda x: x[1])

    # Build sibling-only base (types + sibling pub symbols + non-pub impls, excluding targets & privates)
    base_cuts: list[tuple[int, int]] = [(t_sc, t_ec) for _s, t_sc, t_ec in target_entries] + [
        (sc, ec) for _, sc, ec, _ in priv_items
    ]
    sib_base = bytearray(src_bytes)
    for sc, ec in sorted(base_cuts, key=lambda x: x[0], reverse=True):
        sib_base[sc:ec] = b""
    sib_scan_text = _strip_comments_and_strings_keep_layout(sib_base.decode("utf-8"))

    # Fixed-point reachability from sibling code
    kept_in_sibling: set[int] = set()
    changed = True
    while changed:
        changed = False
        for idx_p, (pname, _psc, _pec, ptext) in enumerate(priv_items):
            if idx_p in kept_in_sibling:
                continue
            if re.search(rf"\b{re.escape(pname)}\b", sib_scan_text):
                kept_in_sibling.add(idx_p)
                sib_scan_text += "\n" + _strip_comments_and_strings_keep_layout(ptext)
                changed = True

    # Fixed-point reachability from target symbols among remaining private items
    tgt_scan_text = _strip_comments_and_strings_keep_layout(target_raw_joined)
    moved_to_target: set[int] = set()
    changed = True
    while changed:
        changed = False
        for idx_p, (pname, _psc, _pec, ptext) in enumerate(priv_items):
            if idx_p in kept_in_sibling or idx_p in moved_to_target:
                continue
            if re.search(rf"\b{re.escape(pname)}\b", tgt_scan_text):
                moved_to_target.add(idx_p)
                tgt_scan_text += "\n" + _strip_comments_and_strings_keep_layout(ptext)
                changed = True

    # Cut targets + every private helper NOT needed by sibling code out of sibling_scaffold_src
    sib_cuts: list[tuple[int, int]] = [(t_sc, t_ec) for _s, t_sc, t_ec in target_entries]
    for idx_p, (_pname, psc, pec, _ptext) in enumerate(priv_items):
        if idx_p not in kept_in_sibling:
            sib_cuts.append((psc, pec))

    sib_out = bytearray(src_bytes)
    for sc, ec in sorted(sib_cuts, key=lambda x: x[0], reverse=True):
        sib_out[sc:ec] = b""
    sibling_scaffold_src = re.sub(r"\n{3,}", "\n\n", sib_out.decode("utf-8")).strip()
    if sibling_scaffold_src:
        sibling_scaffold_src += "\n"

    # Assemble target_ref_src preserving original source order of exclusive helpers + targets
    ordered_chunks: list[tuple[int, str]] = []
    for idx_p in sorted(moved_to_target):
        p_txt = priv_items[idx_p][3].strip()
        if p_txt:
            ordered_chunks.append((priv_items[idx_p][1], p_txt))
    for _sym, t_sc, t_ec in target_entries:
        t_txt = src_bytes[t_sc:t_ec].decode("utf-8").strip()
        if t_txt:
            ordered_chunks.append((t_sc, t_txt))
    ordered_chunks.sort(key=lambda x: x[0])
    target_ref_src = "\n\n".join(txt for _pos, txt in ordered_chunks).strip() + "\n"

    if not target_ref_src.strip():
        return None
    if len(target_set) == 1 and not sibling_scaffold_src.strip():
        return None
    return target_ref_src, sibling_scaffold_src


def _split_file_for_single_pub_fn(
    ref_src: str,
    target_fn_name: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
) -> tuple[str, str] | None:
    """Split a multi-`pub fn`/`method`/`trait_impl` file into `(target_ref_src, sibling_scaffold_src)`."""
    return _split_file_for_target_fns(
        ref_src,
        [target_fn_name],
        bridge=bridge,
        filename=filename,
    )


def _rewrite_pub_fn_bodies(
    reference_solution: str,
    body_builder: Any,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
    strip_private_lets: bool = True,
    target_fn_name: str | None = None,
    target_fn_names: Sequence[str] | None = None,
    local_traits: Mapping[tuple[str, str], tuple[str, bool, str]] | None = None,
) -> tuple[str, list[PubFnSpec]] | None:
    """Replace `pub fn` / `method` / `pub impl` bodies via `body_builder(PubFnSpec) -> str | None`.

    When `target_fn_name` and `target_fn_names` are both `None`, rewrites every public hollowable
    symbol in `reference_solution` and strips private `fn`/`let` helpers (never stripping non-`pub`
    `trait_impl` blocks). When targeted, rewrites ONLY matching symbol(s) and retains private
    helpers/lets still referenced by kept sibling symbols or non-`pub` `trait_impl` blocks.
    """
    norm = _normalize_lf(reference_solution)
    ana = _analyze_mbt_source(filename, norm, bridge=bridge)
    if ana.get("has_parse_error"):
        return None

    target_set: set[str] | None = None
    if target_fn_names is not None:
        cleaned_ts = {str(n).strip() for n in target_fn_names if str(n).strip()}
        if cleaned_ts:
            target_set = cleaned_ts
    elif target_fn_name is not None:
        target_set = {target_fn_name}

    src_bytes = norm.encode("utf-8")
    fn_syms = [
        s
        for s in ana.get("symbols", [])
        if isinstance(s, Mapping) and s.get("kind") in _HOLLOWABLE_SYMBOL_KINDS
    ]

    kept_sibling_text_parts: list[str] = []
    for sym in fn_syms:
        skind = str(sym.get("kind") or "")
        is_pub = bool(sym.get("is_pub", False))
        sname = str(sym.get("name") or "")
        ds = int(sym["decl_start_byte"])
        de = int(sym["decl_end_byte"])
        if not (0 <= ds < de <= len(src_bytes)):
            continue
        # Non-`pub` `trait_impl` is ALWAYS kept intact, and sibling `pub` symbols are kept in targeted mode.
        if (not is_pub and skind == "trait_impl") or (
            target_set is not None and is_pub and sname not in target_set
        ):
            kept_sibling_text_parts.append(
                _strip_comments_and_strings_keep_layout(src_bytes[ds:de].decode("utf-8"))
            )

    kept_priv_fn_indices: set[int] = set()
    kept_sibling_scan = "\n".join(kept_sibling_text_parts)
    if kept_sibling_scan:
        changed = True
        while changed:
            changed = False
            for idx_s, sym in enumerate(fn_syms):
                if sym.get("is_pub", False) or sym.get("kind") == "trait_impl" or idx_s in kept_priv_fn_indices:
                    continue
                sname = str(sym.get("name") or "").rsplit("::", 1)[-1]
                ds = int(sym["decl_start_byte"])
                de = int(sym["decl_end_byte"])
                if sname and 0 <= ds < de <= len(src_bytes) and re.search(rf"\b{re.escape(sname)}\b", kept_sibling_scan):
                    kept_priv_fn_indices.add(idx_s)
                    kept_sibling_scan += "\n" + _strip_comments_and_strings_keep_layout(
                        src_bytes[ds:de].decode("utf-8")
                    )
                    changed = True

    edits: list[tuple[int, int, bytes]] = []
    pub_specs: list[PubFnSpec] = []
    fn_byte_ranges: list[tuple[int, int]] = []

    for idx_s, sym in enumerate(fn_syms):
        ds = int(sym["decl_start_byte"])
        de = int(sym["decl_end_byte"])
        bs = int(sym.get("body_start_byte", -1))
        be = int(sym.get("body_end_byte", -1))
        if ds < 0 or de <= ds:
            continue
        fn_byte_ranges.append((ds, de))
        skind = str(sym.get("kind") or "fn")

        if not sym.get("is_pub", False):
            # Hard invariant: never delete non-`pub` `trait_impl` blocks
            if skind == "trait_impl" or idx_s in kept_priv_fn_indices:
                continue
            # Strip private helper functions so neither prompt nor constant stubs retain them
            start_cut = _expand_private_decl_start_with_comments(src_bytes, ds)
            end_cut = de + (1 if de < len(src_bytes) and src_bytes[de : de + 1] == b"\n" else 0)
            edits.append((start_cut, end_cut, b""))
            continue

        sname = str(sym.get("name") or "")
        if target_set is not None and sname not in target_set:
            # Leave sibling `pub` symbol intact in targeted rewrite mode
            continue

        if bs < 0:
            # `extern` declaration stub without MoonBit body
            return None

        if skind == "trait_impl":
            spec = parse_pub_impl_signature(
                str(sym["signature"]),
                name_hint=sname,
                docstring=str(sym.get("docstring") or ""),
                decl_start_byte=ds,
                decl_end_byte=de,
                body_start_byte=bs,
                body_end_byte=be,
                trait_name_hint=str(sym.get("trait_name") or ""),
                self_type_hint=str(sym.get("self_type") or sym.get("owner_type") or ""),
                method_name_hint=str(sym.get("method_name") or ""),
                local_traits=local_traits,
            )
        else:
            spec = parse_pub_fn_signature(
                str(sym["signature"]),
                name_hint=sname,
                docstring=str(sym.get("docstring") or ""),
                decl_start_byte=ds,
                decl_end_byte=de,
                body_start_byte=bs,
                body_end_byte=be,
                owner_type_hint=str(sym.get("owner_type") or ""),
            )
        new_body = body_builder(spec)
        if new_body is None:
            return None
        pub_specs.append(spec)
        replacement = f"{spec.signature} {{\n{new_body.rstrip()}\n}}".encode("utf-8")
        edits.append((ds, de, replacement))

    if not pub_specs:
        return None

    if strip_private_lets:
        priv_let_spans = _find_top_level_private_let_spans(
            norm,
            excluded_byte_ranges=fn_byte_ranges,
        )
        kept_let_indices: set[int] = set()
        if kept_sibling_scan:
            sib_let_scan = kept_sibling_scan
            changed = True
            while changed:
                changed = False
                for idx_l, (lname, lsc, lec) in enumerate(priv_let_spans):
                    if idx_l in kept_let_indices:
                        continue
                    if re.search(rf"\b{re.escape(lname)}\b", sib_let_scan):
                        kept_let_indices.add(idx_l)
                        sib_let_scan += "\n" + _strip_comments_and_strings_keep_layout(
                            src_bytes[lsc:lec].decode("utf-8")
                        )
                        changed = True

        for idx_l, (_lname, lsc, lec) in enumerate(priv_let_spans):
            if idx_l in kept_let_indices:
                continue
            edits.append((lsc, lec, b""))

    # Apply non-overlapping edits from right to left over `src_bytes`
    edits_sorted = sorted(edits, key=lambda x: (x[0], x[1]))
    merged_edits: list[tuple[int, int, bytes]] = []
    for s_idx, e_idx, rep in edits_sorted:
        if merged_edits and s_idx < merged_edits[-1][1]:
            prev_s, prev_e, prev_rep = merged_edits[-1]
            if prev_rep == b"" and rep == b"":
                merged_edits[-1] = (prev_s, max(prev_e, e_idx), b"")
                continue
            if rep == b"" and e_idx > prev_e:
                s_idx = prev_e
            else:
                continue
        merged_edits.append((s_idx, e_idx, rep))

    out = bytearray(src_bytes)
    for s_idx, e_idx, rep in reversed(merged_edits):
        out[s_idx:e_idx] = rep

    rewritten = re.sub(r"\n{3,}", "\n\n", out.decode("utf-8")).strip() + "\n"
    return rewritten, pub_specs


def synthesize_hollowed_stub(
    reference_solution: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
    target_fn_name: str | None = None,
    target_fn_names: Sequence[str] | None = None,
    scaffold_files: Mapping[str, str] | None = None,
) -> tuple[str, tuple[PubFnSpec, ...]]:
    """Build the prompt-facing hollowed target stub (preserving `pub` types, docstrings, and signatures)."""
    extra_sources = [v for k, v in (scaffold_files or {}).items() if k.endswith(".mbt")]
    local_traits = _parse_local_traits_from_sources([reference_solution, *extra_sources])
    res = _rewrite_pub_fn_bodies(
        reference_solution,
        lambda _spec: "  // TODO: implement",
        bridge=bridge,
        filename=filename,
        strip_private_lets=True,
        target_fn_name=target_fn_name,
        target_fn_names=target_fn_names,
        local_traits=local_traits,
    )
    if res is None:
        raise ValueError(f"Could not extract any clean `pub fn` / `pub impl` from {filename!r}")
    stub, specs = res
    return stub, tuple(specs)


def synthesize_abort_stub(
    reference_solution: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
    target_fn_name: str | None = None,
    target_fn_names: Sequence[str] | None = None,
    scaffold_files: Mapping[str, str] | None = None,
) -> str:
    """Synthesize Negative Probe N1 (`abort_stub`) replacing target bodies with `abort("todo")`."""
    extra_sources = [v for k, v in (scaffold_files or {}).items() if k.endswith(".mbt")]
    local_traits = _parse_local_traits_from_sources([reference_solution, *extra_sources])

    def _build_abort(spec: PubFnSpec) -> str:
        lines = [f"  ignore({p})" for p in spec.params]
        lines.append('  abort("todo")')
        return "\n".join(lines)

    res = _rewrite_pub_fn_bodies(
        reference_solution,
        _build_abort,
        bridge=bridge,
        filename=filename,
        strip_private_lets=True,
        target_fn_name=target_fn_name,
        target_fn_names=target_fn_names,
        local_traits=local_traits,
    )
    if res is None:
        raise ValueError(f"Could not synthesize abort stub for {filename!r}")
    return res[0]


def synthesize_constant_stub(
    reference_solution: str,
    *,
    variant: Literal["zero", "secondary"] = "zero",
    bridge: MbtCoreBridge | None = None,
    scaffold_files: Mapping[str, str] | None = None,
    filename: str = DEFAULT_TARGET_FILE,
    target_fn_name: str | None = None,
    target_fn_names: Sequence[str] | None = None,
) -> str | None:
    """Synthesize compilable Negative Probe N2 (`variant="zero"`) or N3 (`variant="secondary"`).

    Emits `ignore(param)` for every named parameter and unreachable `raise` guards when needed
    so the stub compiles cleanly under `moon check --deny-warn` and exercises the test assertions.
    """
    extra_sources = [v for k, v in (scaffold_files or {}).items() if k.endswith(".mbt")]
    all_sources = [reference_solution, *extra_sources]
    local_types = _parse_local_types_from_sources(all_sources)
    local_traits = _parse_local_traits_from_sources(all_sources)
    any_secondary_diff = False

    def _build_const(spec: PubFnSpec) -> str | None:
        nonlocal any_secondary_diff
        z_expr = default_constant_expr_for_type(
            spec.return_type,
            variant="zero",
            generic_params=spec.generic_params,
            local_types=local_types,
            self_type=spec.owner_type,
        )
        if variant == "zero":
            chosen = z_expr
        else:
            s_expr = default_constant_expr_for_type(
                spec.return_type,
                variant="secondary",
                generic_params=spec.generic_params,
                local_types=local_types,
                self_type=spec.owner_type,
            )
            if s_expr is not None and s_expr != z_expr:
                any_secondary_diff = True
                chosen = s_expr
            else:
                chosen = z_expr

        if chosen is None:
            return None

        lines = [f"  ignore({p})" for p in spec.params]
        if spec.has_raise:
            lines.extend(
                _build_unreachable_raise_lines(
                    spec.error_type,
                    local_types,
                    params=spec.params,
                )
            )
        lines.append(f"  {chosen}")
        return "\n".join(lines)

    res = _rewrite_pub_fn_bodies(
        reference_solution,
        _build_const,
        bridge=bridge,
        filename=filename,
        strip_private_lets=True,
        target_fn_name=target_fn_name,
        target_fn_names=target_fn_names,
        local_traits=local_traits,
    )
    if res is None:
        return None
    if variant == "secondary" and not any_secondary_diff:
        return None
    return res[0]


# ---------------------------------------------------------------------------
# 4. Black-Box Test Qualification & Deterministic Public / Hidden Splitting
# ---------------------------------------------------------------------------


def _extract_moon_mod_source_dir(moon_mod_content: str) -> str:
    """Extract normalized `source = "..."` directory from `moon.mod(.json)`, or `""` for root."""
    norm = _normalize_lf(moon_mod_content)
    m = _MOON_MOD_SOURCE_RE.search(norm) or _MOON_MOD_JSON_SOURCE_RE.search(norm)
    if not m:
        return ""
    raw = m.group(1).strip().replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    raw = raw.strip("/")
    return "" if raw in ("", ".") else raw


def _logical_pkg_rel_dir(pkg_rel_dir: str, mod_source_dir: str) -> str:
    """Resolve logical MoonBit package subpath after stripping `moon.mod`'s `source` root."""
    rel_clean = pkg_rel_dir.strip().replace("\\", "/").strip("/")
    src_clean = mod_source_dir.strip().replace("\\", "/").strip("/")
    if not src_clean:
        return rel_clean
    if rel_clean == src_clean:
        return ""
    if rel_clean.startswith(src_clean + "/"):
        return rel_clean[len(src_clean) + 1 :]
    return rel_clean


def extract_module_and_pkg_short_name(
    moon_mod_content: str,
    pkg_rel_dir: str = "",
    *,
    mod_source_dir: str | None = None,
) -> tuple[str, str]:
    """Derive `(module_name, pkg_short_name)` from `moon.mod` and optional relative package path.

    Properly accounts for `moon.mod`'s `source = "src"` (or other non-root source directories)
    so `pkg_rel_dir == "src"` maps to the root module name rather than `"src"`.
    """
    norm = _normalize_lf(moon_mod_content)
    m = _MOON_MOD_NAME_RE.search(norm) or _MOON_MOD_JSON_NAME_RE.search(norm)
    mod_name = m.group(1).strip() if m else "sandbox/eval"
    eff_src = (
        _extract_moon_mod_source_dir(norm)
        if mod_source_dir is None
        else mod_source_dir.strip().replace("\\", "/").strip("/")
    )
    logical_rel = _logical_pkg_rel_dir(pkg_rel_dir, eff_src)
    full_import = f"{mod_name}/{logical_rel}" if logical_rel else mod_name
    pkg_short = full_import.rsplit("/", 1)[-1].strip() or "eval"
    return mod_name, pkg_short


def qualify_blackbox_test_calls(
    test_source: str,
    *,
    pkg_short_name: str,
    exported_names: Iterable[str],
) -> str:
    """Upgrade unqualified calls/references to `exported_names` into `@<pkg_short_name>.<name>`.

    Lexically preserves string literals (while descending into `\\{...}` interpolations),
    character literals, comments, already-qualified `@pkg.name`, method calls `obj.name`,
    labeled call arguments `name=val`, and local `let`/`fn` binders.
    """
    targets = {
        n.split("::", 1)[0] if "::" in n else n
        for n in exported_names
        if n and n not in _PRELUDE_AND_ASSERTION_NAMES and n not in _MOONBIT_KEYWORDS
    }
    if not targets or not pkg_short_name:
        return _normalize_lf(test_source)

    src = _normalize_lf(test_source)
    out: list[str] = []
    interp_depths: list[int] = []
    brace_depth = 0
    using_clause_pending = False
    using_brace_depth: int | None = None
    mode = "code"  # "code" | "comment" | "str" | "interp_line" | "chr"
    prev_word = ""
    prev_sig_char = ""
    i = 0
    n = len(src)

    while i < n:
        ch = src[i]

        if mode == "comment":
            out.append(ch)
            if ch == "\n":
                mode = "code"
            i += 1
            continue

        if mode == "chr":
            if ch == "\\" and i + 1 < n:
                out.append(src[i : i + 2])
                i += 2
                continue
            out.append(ch)
            if ch in ("'", "\n"):
                mode = "code"
            i += 1
            continue

        if mode in ("str", "interp_line"):
            if ch == "\\" and i + 1 < n:
                if src[i + 1] == "{":
                    out.append("\\{")
                    brace_depth += 1
                    interp_depths.append((brace_depth - 1, mode))  # type: ignore[arg-type]
                    mode = "code"
                    prev_sig_char = "{"
                    prev_word = ""
                    i += 2
                    continue
                out.append(src[i : i + 2])
                i += 2
                continue
            out.append(ch)
            if mode == "str" and ch in ('"', "\n"):
                mode = "code"
                prev_sig_char = '"'
            elif mode == "interp_line" and ch == "\n":
                mode = "code"
            i += 1
            continue

        # mode == "code"
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out.append("//")
            mode = "comment"
            i += 2
            continue
        if ch == "#" and i + 1 < n and src[i + 1] == "|":
            out.append("#|")
            mode = "comment"
            i += 2
            continue
        if ch == "$" and i + 1 < n and src[i + 1] == "|":
            out.append("$|")
            mode = "interp_line"
            i += 2
            continue
        if ch == '"':
            out.append('"')
            mode = "str"
            i += 1
            continue
        if ch == "'":
            out.append("'")
            mode = "chr"
            i += 1
            continue

        if ch == "{":
            if using_clause_pending and using_brace_depth is None:
                using_brace_depth = brace_depth
                using_clause_pending = False
            brace_depth += 1
            out.append(ch)
            prev_sig_char = ch
            prev_word = ""
            i += 1
            continue
        if ch == "}":
            brace_depth -= 1
            if using_brace_depth is not None and brace_depth == using_brace_depth:
                using_brace_depth = None
            out.append(ch)
            prev_sig_char = ch
            prev_word = ""
            if interp_depths and brace_depth == interp_depths[-1][0]:  # type: ignore[index]
                _, ret_mode = interp_depths.pop()  # type: ignore[misc]
                mode = ret_mode
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "-")):
                # Hyphens only allowed after `@` package aliases (`@my-pkg.fn`)
                if src[j] == "-" and prev_sig_char != "@":
                    break
                j += 1
            ident = src[i:j]

            if ident == "using" and prev_sig_char not in (".", "@"):
                using_clause_pending = True

            # Lookahead past whitespace on same line to detect labeled arg `ident=` or `ident~`
            k = j
            while k < n and src[k] in (" ", "\t"):
                k += 1
            next_ch = src[k] if k < n else ""
            next_two = src[k : k + 2] if k + 1 < n else ""
            is_labeled_kwarg = (next_ch == "~") or (
                next_ch == "=" and next_two != "==" and prev_sig_char in ("(", ",")
            )
            is_decl_binder = prev_word in ("let", "mut", "fn", "for", "struct", "enum", "type")
            is_member_or_alias = prev_sig_char in (".", "@") or (
                i >= 2 and src[i - 2 : i] == "::"
            )
            in_using_decl = using_clause_pending or (using_brace_depth is not None)

            if (
                ident in targets
                and not is_member_or_alias
                and not is_decl_binder
                and not is_labeled_kwarg
                and not in_using_decl
            ):
                out.append(f"@{pkg_short_name}.{ident}")
            else:
                out.append(ident)

            prev_word = ident
            prev_sig_char = ident[-1]
            i = j
            continue

        out.append(ch)
        if not ch.isspace():
            prev_sig_char = ch
            if ch not in ("_",):
                prev_word = ""
        i += 1

    return "".join(out)


def _split_balanced_statements(body_text: str) -> list[str]:
    """Group lines inside a single `test { ... }` block into balanced top-level statements."""
    stmts: list[str] = []
    cur: list[str] = []
    dp = db = dc = 0
    in_str = False
    escaped = False

    for raw_ln in _normalize_lf(body_text).splitlines():
        stripped = raw_ln.strip()
        if not stripped and not cur:
            continue
        cur.append(raw_ln)
        code_part = raw_ln.split("//", 1)[0]
        for ch in code_part:
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "(":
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

        if dp == 0 and db == 0 and dc == 0 and not in_str:
            joined = "\n".join(cur).strip("\n")
            if joined.strip() and not joined.strip().startswith("//"):
                stmts.append(joined)
            cur = []

    if cur:
        tail = "\n".join(cur).strip("\n")
        if tail.strip():
            stmts.append(tail)
    return stmts


def extract_top_test_blocks(
    test_source: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = RLVR_EVAL_TEST_FILENAME,
) -> list[tuple[str, str]]:
    """Return `[(full_test_decl, inner_body), ...]` for all `TopTest` blocks in `test_source`."""
    norm = _normalize_lf(test_source)
    ana = _analyze_mbt_source(filename, norm, bridge=bridge)
    if ana.get("has_parse_error"):
        return []
    src_bytes = norm.encode("utf-8")
    blocks: list[tuple[str, str]] = []
    for sym in ana.get("symbols", []):
        if isinstance(sym, Mapping) and sym.get("kind") == "test":
            ds = int(sym["decl_start_byte"])
            de = int(sym["decl_end_byte"])
            bs = int(sym.get("body_start_byte", -1))
            be = int(sym.get("body_end_byte", -1))
            if 0 <= ds < de <= len(src_bytes):
                decl_str = src_bytes[ds:de].decode("utf-8").strip()
                body_str = (
                    src_bytes[bs:be].decode("utf-8")
                    if 0 <= bs <= be <= len(src_bytes)
                    else ""
                )
                blocks.append((decl_str, body_str))
    return blocks


def _format_test_block_list(blocks: Sequence[str]) -> str:
    formatted: list[str] = []
    for blk in blocks:
        b = blk.strip()
        if not b:
            continue
        if not b.startswith("///|"):
            b = f"///|\n{b}"
        formatted.append(b)
    return "\n\n".join(formatted) + "\n" if formatted else ""


def has_valid_docstring(pub_specs: Sequence[PubFnSpec]) -> bool:
    """Return `True` iff every target `pub fn` carries a non-trivial docstring (not just `///|`)."""
    if not pub_specs:
        return False
    for sp in pub_specs:
        doc = str(sp.docstring or "").strip()
        if len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", doc)) < 3:
            return False
    return True


def count_independent_io_assertions(
    test_source: str,
    *,
    bridge: MbtCoreBridge | None = None,
) -> int:
    """Count distinct I/O assertion statements across all `TopTest` blocks in `test_source`."""
    blocks = extract_top_test_blocks(test_source, bridge=bridge)
    bodies: list[str] = []
    for decl, body in blocks:
        if body:
            bodies.append(body)
        else:
            open_b = decl.find("{")
            close_b = _find_matching_delim(decl, open_b, "{", "}") if open_b != -1 else -1
            if open_b != -1 and close_b != -1:
                bodies.append(decl[open_b + 1 : close_b])

    unique_keys: set[str] = set()
    for body in bodies:
        stmts = _split_balanced_statements(body)
        prev_setup = ""
        for st in stmts:
            norm_st = re.sub(r"\s+", " ", st.strip())
            if _ASSERTION_STMT_START_RE.match(st):
                # Pair assertion with immediately preceding `let` setup when present so
                # `let r = f(1); assert_eq(r, 2)` and `let r = f(3); assert_eq(r, 4)` are distinct.
                key = f"{prev_setup} || {norm_st}" if prev_setup else norm_st
                unique_keys.add(key)
            elif norm_st.startswith("let "):
                prev_setup = norm_st
    return len(unique_keys)


def split_public_and_hidden_tests(
    test_source_or_blocks: str | Sequence[str | tuple[str, str]],
    *,
    bridge: MbtCoreBridge | None = None,
) -> tuple[str, str, int]:
    """Deterministically split `TopTest` blocks into non-empty `(public_tests, hidden_tests, K)` (`K >= 2`).

    - When `>= 2` distinct `TopTest` blocks exist, assigns `max(2, len // 3)` visible blocks
      when `len >= 4` (or `1` when `len in (2, 3)`) to `public_tests` and the remaining blocks
      to held-out `hidden_tests`.
    - When a single `TopTest` block contains `>= 2` standalone assertion statements, splits
      the assertions into `test "public" { ... }` and `test "hidden" { ... }` ($K = 2$),
      assigning `max(2, n // 3)` public assertions when `n >= 4` (or `1` when `n in (2, 3)`).
    - Raises `ValueError` if fewer than 2 testable cases exist.
    """
    if isinstance(test_source_or_blocks, str):
        extracted = extract_top_test_blocks(test_source_or_blocks, bridge=bridge)
    else:
        extracted = []
        for raw_b in test_source_or_blocks:
            if isinstance(raw_b, tuple) and len(raw_b) == 2:
                d_str, b_str = str(raw_b[0]).strip(), str(raw_b[1])
                if d_str:
                    extracted.append((d_str, b_str))
            else:
                raw_s = str(raw_b)
                sub = extract_top_test_blocks(raw_s, bridge=bridge)
                if sub:
                    extracted.extend(sub)
                elif raw_s.strip():
                    extracted.append((raw_s.strip(), ""))

    # Deduplicate exact duplicate test blocks while preserving deterministic source order
    unique_blocks: list[tuple[str, str]] = []
    seen_decls: set[str] = set()
    for decl, body in extracted:
        norm_decl = decl.strip()
        if norm_decl and norm_decl not in seen_decls:
            seen_decls.add(norm_decl)
            unique_blocks.append((norm_decl, body))

    if len(unique_blocks) >= 2:
        total = len(unique_blocks)
        min_pub = 2 if total >= 4 else 1
        n_pub = max(min_pub, min(total - 1, max(min_pub, total // 3)))
        pub_decls = [d for d, _ in unique_blocks[:n_pub]]
        hid_decls = [d for d, _ in unique_blocks[n_pub:]]
        return (
            _format_test_block_list(pub_decls),
            _format_test_block_list(hid_decls),
            total,
        )

    if len(unique_blocks) == 1:
        only_decl, only_body = unique_blocks[0]
        if not only_body:
            open_b = only_decl.find("{")
            close_b = _find_matching_delim(only_decl, open_b, "{", "}") if open_b != -1 else -1
            if open_b != -1 and close_b != -1:
                only_body = only_decl[open_b + 1 : close_b]

        stmts = _split_balanced_statements(only_body)
        # Deduplicate identical standalone assertion statements so hidden_tests never duplicates public_tests
        dedup_assertions: list[str] = []
        setup_stmts: list[str] = []
        seen_asserts: set[str] = set()
        all_setup_then_assert = True
        saw_assert = False

        for st in stmts:
            if _ASSERTION_STMT_START_RE.match(st):
                saw_assert = True
                key = st.strip()
                if key not in seen_asserts:
                    seen_asserts.add(key)
                    dedup_assertions.append(st)
            else:
                if saw_assert or re.search(r"\bmut\b", st):
                    all_setup_then_assert = False
                setup_stmts.append(st)

        if all_setup_then_assert and len(dedup_assertions) >= 2:
            def _indent_stmt(stmt: str) -> str:
                s_lines = stmt.splitlines()
                if not s_lines:
                    return ""
                first = "  " + s_lines[0].lstrip()
                rest = [("  " + ln if not ln.startswith("  ") and ln.strip() else ln) for ln in s_lines[1:]]
                return "\n".join([first, *rest])

            min_pub_a = 2 if len(dedup_assertions) >= 4 else 1
            n_pub_a = max(min_pub_a, min(len(dedup_assertions) - 1, max(min_pub_a, len(dedup_assertions) // 3)))
            pub_lines = [_indent_stmt(s) for s in [*setup_stmts, *dedup_assertions[:n_pub_a]]]
            hid_lines = [_indent_stmt(s) for s in [*setup_stmts, *dedup_assertions[n_pub_a:]]]
            pub_blk = '///|\ntest "public" {\n' + "\n".join(pub_lines) + "\n}\n"
            hid_blk = '///|\ntest "hidden" {\n' + "\n".join(hid_lines) + "\n}\n"
            return pub_blk, hid_blk, 2

    raise ValueError(
        "Insufficient black-box tests for RLVR task: requires >= 2 TopTest blocks "
        "or >= 2 standalone assertions."
    )


# ---------------------------------------------------------------------------
# 5. Prompt Construction, Interface Slimming & Anti-Leakage Verification
# ---------------------------------------------------------------------------

_TOP_TYPE_OR_TRAIT_START_RE = re.compile(
    r"(?m)^([ \t]*)(pub(?:\([^)\n]*\))?[ \t]+|priv[ \t]+)?(struct|enum|suberror|type|trait)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_PUB_CONST_LET_LINE_RE = re.compile(
    r"(?m)^[ \t]*pub(?:\([^)\n]*\))?[ \t]+(?:const|let)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b[^\n]*"
)


def _condense_config_for_prompt(rel_path: str, content: str) -> str:
    """Return a compact, comment-stripped version of `moon.mod` / `moon.pkg` for RL prompts."""
    norm = _normalize_lf(content)
    fname = rel_path.rsplit("/", 1)[-1]
    if fname == "moon.mod":
        kept: list[str] = []
        in_import = False
        for ln in norm.splitlines():
            st = ln.strip()
            if not st or st.startswith("//"):
                continue
            if st.startswith(("name ", "name=", "version ", "version=", "preferred_target", "preferred-target", "supported_targets", "supported-targets")):
                kept.append(ln.rstrip())
            elif st.startswith("import") and "{" in st:
                in_import = True
                kept.append(ln.rstrip())
                if "}" in st:
                    in_import = False
            elif in_import:
                kept.append(ln.rstrip())
                if "}" in st:
                    in_import = False
        return "\n".join(kept).strip()
    # moon.pkg: drop pure comments & extra blank lines
    pkg_lines = [ln.rstrip() for ln in norm.splitlines() if ln.strip() and not ln.strip().startswith("//")]
    return "\n".join(pkg_lines).strip()


def _extract_type_and_trait_declarations(
    norm: str,
    *,
    referenced_idents: set[str] | None = None,
) -> list[tuple[str, bool, str]]:
    """Extract `(name, is_pub, decl_text)` for top-level `struct`/`enum`/`suberror`/`type`/`trait`."""
    decls: list[tuple[str, bool, str]] = []
    n = len(norm)
    cursor = 0
    for m in _TOP_TYPE_OR_TRAIT_START_RE.finditer(norm):
        if m.start() < cursor:
            continue
        vis = (m.group(2) or "").strip()
        is_pub = vis.startswith("pub")
        name = m.group(4)
        if not is_pub and (referenced_idents is None or name not in referenced_idents):
            continue

        line_start = m.start()
        # Include immediately preceding `#derive(...)` / `///` doc lines (at most 2 doc lines)
        prefix_lines = norm[:line_start].splitlines()
        header_lines: list[str] = []
        doc_budget = 2
        for pln in reversed(prefix_lines):
            st = pln.strip()
            if st.startswith("#derive"):
                header_lines.append(pln.rstrip())
            elif st.startswith("///") and not st.startswith("///|") and doc_budget > 0:
                header_lines.append(pln.rstrip())
                doc_budget -= 1
            else:
                break
        header_lines.reverse()

        decl_nl = norm.find("\n", line_start)
        if decl_nl == -1:
            decl_nl = n
        header_slice = norm[m.end() : decl_nl]
        header_code = header_slice.split("//", 1)[0]
        rel_brace = header_code.find("{")
        if rel_brace != -1:
            open_b = m.end() + rel_brace
            close_b = _find_matching_delim(norm, open_b, "{", "}")
            if close_b != -1:
                body_decl = norm[line_start : close_b + 1].rstrip()
                cursor = close_b + 1
            else:
                body_decl = norm[line_start:decl_nl].rstrip()
                cursor = decl_nl
        else:
            body_decl = norm[line_start:decl_nl].rstrip()
            cursor = decl_nl

        full_decl = "\n".join([*header_lines, body_decl]).strip()
        decls.append((name, is_pub, full_decl))
    return decls


def _summarize_mbt_file_interface(
    rel_path: str,
    content: str,
    *,
    bridge: MbtCoreBridge | None = None,
    referenced_idents: set[str] | None = None,
    only_referenced_fns: bool = False,
) -> tuple[str, set[str]]:
    """Convert a `.mbt` scaffold file into an interface-only summary (ZERO function bodies)."""
    norm = _normalize_lf(content)
    ana = _analyze_mbt_source(rel_path, norm, bridge=bridge)
    declared_names: set[str] = set()
    parts: list[str] = []

    # 1. Public types/traits + referenced local types
    for tname, _is_pub, decl_text in _extract_type_and_trait_declarations(
        norm, referenced_idents=referenced_idents
    ):
        declared_names.add(tname)
        parts.append(decl_text)

    # 2. Compact public const / let headers (never dump giant lookup tables)
    for m in _PUB_CONST_LET_LINE_RE.finditer(norm):
        cname = m.group(1)
        declared_names.add(cname)
        line = m.group(0).strip()
        if len(line) > 96 or (line.count("[") > line.count("]")) or (line.count("{") > line.count("}")):
            eq_idx = line.find("=")
            if eq_idx != -1:
                line = line[: eq_idx + 1].rstrip() + " ..."
        parts.append(line)

    # 3. Public `fn` / `method` / `trait_impl` signatures ONLY (bodies elided)
    for sym in ana.get("symbols", []):
        if not isinstance(sym, Mapping):
            continue
        if sym.get("kind") not in _HOLLOWABLE_SYMBOL_KINDS or not sym.get("is_pub"):
            continue
        sname = str(sym.get("name") or "")
        short_n = str(sym.get("method_name") or "").strip() or sname.rsplit("::", 1)[-1]
        owner_raw = str(sym.get("self_type") or sym.get("owner_type") or "").strip()
        if not owner_raw and "::" in sname:
            owner_raw = sname.split("::", 1)[0]
        owner_n = owner_raw.split("[", 1)[0].rsplit(".", 1)[-1].strip()
        trait_n = str(sym.get("trait_name") or "").split("[", 1)[0].rsplit(".", 1)[-1].strip()
        if sname:
            declared_names.add(sname)
            declared_names.add(short_n)
            if owner_n:
                declared_names.add(owner_n)
            if trait_n:
                declared_names.add(trait_n)
        if only_referenced_fns and referenced_idents is not None:
            if (
                short_n not in referenced_idents
                and sname not in referenced_idents
                and owner_n not in referenced_idents
                and trait_n not in referenced_idents
            ):
                continue
        sig = str(sym.get("signature") or "").strip()
        if not sig:
            continue
        doc = str(sym.get("docstring") or "").strip()
        first_doc = doc.splitlines()[0].strip() if doc else ""
        if first_doc and len(first_doc) <= 100:
            parts.append(f"/// {first_doc}\n{sig} {{ ... }}")
        else:
            parts.append(f"{sig} {{ ... }}")

    return "\n\n".join(parts).strip(), declared_names


def _assert_no_rlvr_prompt_leakage(
    text_to_check: str,
    *,
    hidden_tests: str,
    reference_solution: str,
    hollowed_stub: str,
    public_tests: str,
    bridge: MbtCoreBridge | None = None,
    context_label: str = "RLVR prompt",
) -> None:
    """Assert zero leakage of `hidden_tests` or `reference_solution` into `text_to_check`."""
    if hidden_tests.strip() and hidden_tests.strip() in text_to_check:
        raise ValueError(f"Security violation: hidden_tests leaked into {context_label}!")

    pub_norm = _normalize_lf(public_tests)
    for hid_decl, hid_body in extract_top_test_blocks(hidden_tests, bridge=bridge):
        if hid_decl.strip() and hid_decl.strip() in text_to_check:
            raise ValueError(
                f"Security violation: hidden TopTest block leaked into {context_label}!"
            )
        body_to_scan = hid_body
        if not body_to_scan:
            open_b = hid_decl.find("{")
            close_b = _find_matching_delim(hid_decl, open_b, "{", "}") if open_b != -1 else -1
            if open_b != -1 and close_b != -1:
                body_to_scan = hid_decl[open_b + 1 : close_b]
        for st in _split_balanced_statements(body_to_scan):
            st_clean = st.strip()
            if (
                _ASSERTION_STMT_START_RE.match(st_clean)
                and len(st_clean) >= 18
                and st_clean not in pub_norm
                and st_clean in text_to_check
            ):
                raise ValueError(
                    f"Security violation: hidden assertion leaked into {context_label}!"
                )

    if reference_solution.strip() and reference_solution.strip() in text_to_check:
        raise ValueError(f"Security violation: reference_solution leaked into {context_label}!")

    if reference_solution.strip():
        norm_ref = _normalize_lf(reference_solution)
        ref_bytes = norm_ref.encode("utf-8")
        ana = _analyze_mbt_source(DEFAULT_TARGET_FILE, norm_ref, bridge=bridge)
        for sym in ana.get("symbols", []):
            if not isinstance(sym, Mapping) or sym.get("kind") not in _HOLLOWABLE_SYMBOL_KINDS or not sym.get("is_pub"):
                continue
            bs = int(sym.get("body_start_byte", -1))
            be = int(sym.get("body_end_byte", -1))
            if 0 <= bs < be <= len(ref_bytes):
                body_str = ref_bytes[bs:be].decode("utf-8").strip()
                if (
                    len(body_str) >= 24
                    and body_str not in hollowed_stub
                    and body_str not in pub_norm
                    and body_str in text_to_check
                ):
                    raise ValueError(
                        f"Security violation: reference_solution function body leaked into {context_label}!"
                    )


def summarize_scaffold_for_prompt(
    scaffold_files: Mapping[str, str],
    *,
    target_file: str,
    hollowed_stub: str,
    public_tests: str,
    hidden_tests: str = "",
    reference_solution: str = "",
    bridge: MbtCoreBridge | None = None,
    max_tokens: int | None = None,
) -> dict[str, str]:
    """Build a slim interface-only summary of `scaffold_files` for RLVR prompts.

    Replaces raw `.mbt` scaffold source dumps with concise type declarations and hollowed
    `pub fn` signatures while prioritizing symbols referenced by `hollowed_stub` / `public_tests`.
    Full unmodified `scaffold_files` remain preserved in `ground_truth.scaffold_files`.
    Runs mandatory anti-leak assertions to guarantee zero `hidden_tests`/`reference_solution` leak.
    """
    ref_idents = set(
        re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", f"{hollowed_stub}\n{public_tests}")
    )
    ref_pkg_aliases = set(
        re.findall(r"@([A-Za-z_][A-Za-z0-9_-]*)\.", f"{hollowed_stub}\n{public_tests}")
    )

    configs: list[tuple[str, str]] = []
    tier1_mbt: list[tuple[str, str, str]] = []  # (rel, full_summary, compact_summary)
    tier2_mbt: list[tuple[str, str, str]] = []
    tier3_mbt: list[tuple[str, str, str]] = []

    for rel, raw_body in sorted(scaffold_files.items()):
        if rel == target_file or _is_test_mbt_path(rel) or not str(raw_body).strip():
            continue
        if rel in ("moon.mod", "moon.pkg"):
            condensed = _condense_config_for_prompt(rel, raw_body)
            if condensed:
                configs.append((rel, condensed))
            continue
        if not rel.endswith(".mbt"):
            continue

        summary, decl_names = _summarize_mbt_file_interface(
            rel,
            raw_body,
            bridge=bridge,
            referenced_idents=ref_idents,
            only_referenced_fns=False,
        )
        if not summary:
            continue

        compact_summary, _ = _summarize_mbt_file_interface(
            rel,
            raw_body,
            bridge=bridge,
            referenced_idents=ref_idents,
            only_referenced_fns=True,
        )

        is_same_pkg = "/" not in rel
        pkg_alias = rel.rsplit("/", 2)[-2] if "/" in rel else ""
        is_referenced = bool(decl_names & ref_idents) or (
            pkg_alias != "" and pkg_alias in ref_pkg_aliases
        )
        if is_referenced or (is_same_pkg and rel.startswith("_siblings_")):
            tier1_mbt.append((rel, summary, compact_summary))
        elif is_same_pkg:
            tier2_mbt.append((rel, summary, compact_summary))
        else:
            tier3_mbt.append((rel, summary, compact_summary))

    selected: dict[str, str] = {}
    used_tokens = 0

    def _entry_tokens(rel: str, text: str) -> int:
        return estimate_code_tokens(f"`{rel}`:\n```moonbit\n{text}\n```") + 4

    for rel, text in configs:
        tok = _entry_tokens(rel, text)
        if max_tokens is None or used_tokens + tok <= max_tokens:
            selected[rel] = text
            used_tokens += tok

    for tier in (tier1_mbt, tier2_mbt, tier3_mbt):
        for rel, full_sum, compact_sum in tier:
            tok_full = _entry_tokens(rel, full_sum)
            if max_tokens is None or used_tokens + tok_full <= max_tokens:
                selected[rel] = full_sum
                used_tokens += tok_full
            elif compact_sum:
                tok_comp = _entry_tokens(rel, compact_sum)
                if used_tokens + tok_comp <= max_tokens:
                    selected[rel] = compact_sum
                    used_tokens += tok_comp

    summary_blob = "\n\n".join(selected.values())
    _assert_no_rlvr_prompt_leakage(
        summary_blob,
        hidden_tests=hidden_tests,
        reference_solution=reference_solution,
        hollowed_stub=hollowed_stub,
        public_tests=public_tests,
        bridge=bridge,
        context_label="RLVR scaffold interface summary",
    )
    return selected


def build_rlvr_prompt_messages(
    *,
    module_name: str,
    pkg_short_name: str,
    target_file: str,
    hollowed_stub: str,
    public_tests: str,
    hidden_tests: str,
    reference_solution: str,
    scaffold_files: Mapping[str, str],
    bridge: MbtCoreBridge | None = None,
    max_prompt_tokens: int | None = None,
    summarize_scaffold: bool = True,
) -> list[dict[str, str]]:
    """Construct `[{"role": "system", ...}, {"role": "user", ...}]` and assert zero leakage."""
    header_sec = (
        f"Implement `{target_file}` for MoonBit 1.0 package `{module_name}` "
        f"(black-box test alias `@{pkg_short_name}`)."
    )
    target_sec = (
        f"### Target Interface (`{target_file}`)\n"
        f"```moonbit\n{hollowed_stub.strip()}\n```"
    )
    public_sec = (
        "### Public Black-Box Tests\n"
        f"```moonbit\n{public_tests.strip()}\n```"
    )
    footer_sec = (
        f"Return the complete MoonBit 1.0 source code for `{target_file}` inside a single "
        "```moonbit ... ``` block."
    )

    base_tokens = estimate_sft_messages_tokens(
        [
            {"role": "system", "content": RLVR_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join([header_sec, target_sec, public_sec, footer_sec])},
        ]
    )
    effective_cap = max_prompt_tokens if max_prompt_tokens is not None else MAX_RLVR_PROMPT_TOKENS
    scaffold_budget = max(0, effective_cap - base_tokens - 24)

    if summarize_scaffold:
        helper_map = summarize_scaffold_for_prompt(
            scaffold_files,
            target_file=target_file,
            hollowed_stub=hollowed_stub,
            public_tests=public_tests,
            hidden_tests=hidden_tests,
            reference_solution=reference_solution,
            bridge=bridge,
            max_tokens=scaffold_budget,
        )
        helper_entries = [(rel, body) for rel, body in helper_map.items() if body.strip()]
    else:
        helper_entries = [
            (rel, content.strip())
            for rel, content in sorted(scaffold_files.items())
            if rel != target_file
            and not _is_test_mbt_path(rel)
            and content.strip()
            and (rel.endswith(".mbt") or rel in ("moon.mod", "moon.pkg"))
        ]

    sections: list[str] = [header_sec]
    if helper_entries:
        ctx_parts: list[str] = ["### Workspace Interface Summary"]
        for rel, content in helper_entries:
            lang = "moonbit" if rel.endswith(".mbt") else "text"
            ctx_parts.append(f"`{rel}`:\n```{lang}\n{content}\n```")
        sections.append("\n\n".join(ctx_parts))

    sections.extend([target_sec, public_sec, footer_sec])
    user_content = "\n\n".join(sections)
    messages = [
        {"role": "system", "content": RLVR_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    full_prompt_text = RLVR_SYSTEM_PROMPT + "\n" + user_content
    _assert_no_rlvr_prompt_leakage(
        full_prompt_text,
        hidden_tests=hidden_tests,
        reference_solution=reference_solution,
        hollowed_stub=hollowed_stub,
        public_tests=public_tests,
        bridge=bridge,
        context_label="RLVR prompt",
    )

    if max_prompt_tokens is not None:
        total_toks = estimate_sft_messages_tokens(messages)
        if total_toks > max_prompt_tokens:
            raise ValueError(
                f"RLVR prompt exceeds max_prompt_tokens ({total_toks} > {max_prompt_tokens})"
            )

    return messages


_TEST_TITLE_RE = re.compile(r'\btest\s+"([^"]{2,})"')
_ABS_PATH_SANITIZE_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s:\"'`]+|/(?:tmp|var|home|Users|content|root|dev)[^\s:\"'`]+)"
)


@dataclass(frozen=True, slots=True)
class LogicBugMutation:
    """Deterministic logic-bug mutation produced by `mbt_core.inject_logic_bug` (1-bug or 2-bug)."""

    buggy_code: str
    mutation_kind: str
    mutated_lines: tuple[int, ...]
    num_bugs: int = 1


@dataclass(frozen=True, slots=True)
class BugFixProbeReport:
    """Outcome of the two-sided oracle gate for a Bug-Fix RLVR candidate."""

    passed: bool
    rejection_reason: str
    expected_test_count: int = 0
    positive_result: SnippetEvalResult | None = None
    buggy_compile_passed: bool = False
    buggy_public_result: SnippetEvalResult | None = None
    buggy_hidden_result: SnippetEvalResult | None = None
    public_failure_summary: str = ""


def _extract_hidden_test_titles(hidden_tests: str, public_tests: str) -> set[str]:
    pub_titles = {m.group(1).strip() for m in _TEST_TITLE_RE.finditer(public_tests) if m.group(1).strip()}
    hid_titles = {m.group(1).strip() for m in _TEST_TITLE_RE.finditer(hidden_tests) if m.group(1).strip()}
    return {t for t in (hid_titles - pub_titles) if len(t) >= 3}


def _extract_sanitized_public_failure_summary(
    *,
    public_stdout: str,
    public_stderr: str,
    hidden_tests: str,
    public_tests: str,
    max_chars: int = 600,
) -> str:
    """Extract a concise, path-scrubbed failure excerpt strictly from `public_tests` output."""
    combined = "\n".join(part for part in (public_stderr, public_stdout) if part and part.strip())
    if not combined.strip():
        return ""

    hidden_titles = _extract_hidden_test_titles(hidden_tests, public_tests)
    pub_norm = _normalize_lf(public_tests)
    hidden_lines = {
        ln.strip()
        for ln in _normalize_lf(hidden_tests).splitlines()
        if len(ln.strip()) >= 18 and ln.strip() not in pub_norm
    }

    interesting: list[str] = []
    fallback_lines: list[str] = []
    for raw_ln in _normalize_lf(combined).splitlines():
        cleaned = _ABS_PATH_SANITIZE_RE.sub("<sandbox>", raw_ln).strip()
        if not cleaned:
            continue
        if has_cfg_attribute(cleaned) or has_legacy_bang_call(cleaned):
            continue
        if any(ht in cleaned for ht in hidden_titles):
            continue
        if any(hl in cleaned for hl in hidden_lines):
            continue
        fallback_lines.append(cleaned)
        lower = cleaned.lower()
        if any(
            kw in lower
            for kw in (
                "fail",
                "error",
                "expect",
                "actual",
                "assert",
                "diff",
                "left:",
                "right:",
                "panic",
                "abort",
                "raised",
            )
        ):
            interesting.append(cleaned)

    chosen = interesting[:10] if interesting else fallback_lines[:6]
    summary = "\n".join(chosen).strip()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3].rstrip() + "..."
    return summary


def _assert_no_bugfix_prompt_leakage(
    text_to_check: str,
    *,
    buggy_code: str,
    reference_solution: str,
    public_tests: str,
    hidden_tests: str,
    bridge: MbtCoreBridge | None = None,
    context_label: str = "RLVR bugfix prompt",
) -> None:
    """Assert zero hidden-test, verbatim-reference, `#cfg`, or legacy-bang leakage in Bug-Fix prompts.

    Unlike `_assert_no_rlvr_prompt_leakage` (which forbids reference bodies because the prompt holds
    only a hollowed stub), Bug-Fix prompts intentionally include `buggy_code` (>90% lexical overlap
    with `reference_solution`). This dedicated guard therefore:
      1. Forbids any `hidden_tests` block, hidden-only test title, or hidden-only assertion line.
      2. Forbids verbatim `reference_solution` and enforces `buggy_code != reference_solution`.
      3. Forbids `#cfg(...)` attributes and legacy `f!(...)` bang calls anywhere in the prompt.
    """
    norm_text = _normalize_lf(text_to_check)
    norm_ref = _normalize_lf(reference_solution).strip()
    norm_buggy = _normalize_lf(buggy_code).strip()
    norm_hid = _normalize_lf(hidden_tests).strip()
    norm_pub = _normalize_lf(public_tests)

    if not norm_buggy or norm_buggy == norm_ref:
        raise ValueError(f"Security violation: buggy_code is empty or identical to reference_solution in {context_label}!")

    if has_cfg_attribute(norm_text):
        raise ValueError(f"Security violation: forbidden #cfg attribute detected in {context_label}!")

    if has_legacy_bang_call(norm_text):
        raise ValueError(f"Security violation: legacy bang call detected in {context_label}!")

    if norm_hid and norm_hid in norm_text:
        raise ValueError(f"Security violation: hidden_tests leaked into {context_label}!")

    for hid_title in _extract_hidden_test_titles(hidden_tests, public_tests):
        if hid_title in norm_text:
            raise ValueError(
                f"Security violation: hidden test title {hid_title!r} leaked into {context_label}!"
            )

    for hid_decl, hid_body in extract_top_test_blocks(hidden_tests, bridge=bridge):
        if hid_decl.strip() and hid_decl.strip() in norm_text:
            raise ValueError(
                f"Security violation: hidden TopTest block leaked into {context_label}!"
            )
        body_to_scan = hid_body
        if not body_to_scan:
            open_b = hid_decl.find("{")
            close_b = _find_matching_delim(hid_decl, open_b, "{", "}") if open_b != -1 else -1
            if open_b != -1 and close_b != -1:
                body_to_scan = hid_decl[open_b + 1 : close_b]
        for st in _split_balanced_statements(body_to_scan):
            st_clean = st.strip()
            if (
                _ASSERTION_STMT_START_RE.match(st_clean)
                and len(st_clean) >= 18
                and st_clean not in norm_pub
                and st_clean not in norm_buggy
                and st_clean in norm_text
            ):
                raise ValueError(
                    f"Security violation: hidden assertion leaked into {context_label}!"
                )

    if norm_ref and norm_ref in norm_text:
        raise ValueError(
            f"Security violation: verbatim reference_solution leaked into {context_label}!"
        )


def build_rlvr_bugfix_prompt_messages(
    *,
    module_name: str,
    pkg_short_name: str,
    target_file: str,
    buggy_code: str,
    public_tests: str,
    hidden_tests: str,
    reference_solution: str,
    scaffold_files: Mapping[str, str] | None = None,
    public_failure_summary: str = "",
    bridge: MbtCoreBridge | None = None,
    max_prompt_tokens: int | None = None,
    summarize_scaffold: bool = True,
) -> list[dict[str, str]]:
    """Construct Bug-Fix RLVR `[system, user]` prompt messages with strict anti-leakage checks."""
    norm_buggy = _normalize_lf(buggy_code).strip()
    header_sec = (
        f"Fix the logic bug(s) in `{target_file}` for MoonBit 1.0 package `{module_name}` "
        f"(black-box test alias `@{pkg_short_name}`)."
    )
    buggy_sec = (
        f"### Buggy Implementation (`{target_file}`)\n"
        f"```moonbit\n{norm_buggy}\n```"
    )
    public_sec = (
        "### Public Black-Box Tests\n"
        f"```moonbit\n{public_tests.strip()}\n```"
    )
    failure_sec = (
        "### Observed Public Test Failure\n"
        f"```text\n{public_failure_summary.strip()}\n```"
        if public_failure_summary.strip()
        else ""
    )
    footer_sec = (
        f"Return the complete fixed MoonBit 1.0 source code for `{target_file}` inside a single "
        "```moonbit ... ``` block."
    )

    core_parts = [header_sec, buggy_sec, public_sec]
    if failure_sec:
        core_parts.append(failure_sec)
    core_parts.append(footer_sec)

    base_tokens = estimate_sft_messages_tokens(
        [
            {"role": "system", "content": RLVR_BUGFIX_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(core_parts)},
        ]
    )
    effective_cap = max_prompt_tokens if max_prompt_tokens is not None else MAX_RLVR_PROMPT_TOKENS
    if max_prompt_tokens is not None and base_tokens > max_prompt_tokens and failure_sec:
        failure_sec = ""
        core_parts = [header_sec, buggy_sec, public_sec, footer_sec]
        base_tokens = estimate_sft_messages_tokens(
            [
                {"role": "system", "content": RLVR_BUGFIX_SYSTEM_PROMPT},
                {"role": "user", "content": "\n\n".join(core_parts)},
            ]
        )

    scaffold_budget = max(0, effective_cap - base_tokens - 24)
    scaf_map = scaffold_files or {}
    if summarize_scaffold and scaf_map:
        helper_map = summarize_scaffold_for_prompt(
            scaf_map,
            target_file=target_file,
            hollowed_stub=norm_buggy,
            public_tests=public_tests,
            hidden_tests=hidden_tests,
            reference_solution=reference_solution,
            bridge=bridge,
            max_tokens=scaffold_budget,
        )
        helper_entries = [(rel, body) for rel, body in helper_map.items() if body.strip()]
    else:
        helper_entries = [
            (rel, content.strip())
            for rel, content in sorted(scaf_map.items())
            if rel != target_file
            and not _is_test_mbt_path(rel)
            and content.strip()
            and (rel.endswith(".mbt") or rel in ("moon.mod", "moon.pkg"))
        ]

    sections: list[str] = [header_sec]
    if helper_entries:
        ctx_parts: list[str] = ["### Workspace Interface Summary"]
        for rel, content in helper_entries:
            lang = "moonbit" if rel.endswith(".mbt") else "text"
            ctx_parts.append(f"`{rel}`:\n```{lang}\n{content}\n```")
        sections.append("\n\n".join(ctx_parts))

    sections.extend([buggy_sec, public_sec])
    if failure_sec:
        sections.append(failure_sec)
    sections.append(footer_sec)
    user_content = "\n\n".join(sections)
    messages = [
        {"role": "system", "content": RLVR_BUGFIX_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    full_prompt_text = RLVR_BUGFIX_SYSTEM_PROMPT + "\n" + user_content
    _assert_no_bugfix_prompt_leakage(
        full_prompt_text,
        buggy_code=norm_buggy,
        reference_solution=reference_solution,
        public_tests=public_tests,
        hidden_tests=hidden_tests,
        bridge=bridge,
        context_label="RLVR bugfix prompt",
    )

    if max_prompt_tokens is not None:
        total_toks = estimate_sft_messages_tokens(messages)
        if total_toks > max_prompt_tokens:
            raise ValueError(
                f"RLVR bugfix prompt exceeds max_prompt_tokens ({total_toks} > {max_prompt_tokens})"
            )

    return messages


def compose_two_logic_bugs(
    source: str,
    *,
    bridge: MbtCoreBridge,
    seed: int = 0,
    max_second_attempts: int = 10,
) -> LogicBugMutation | None:
    """SWE-smith `same_file` style 2-bug composition: sequentially inject 2 non-cancelling logic bugs.

    Prefers a second mutation on a distinct line (`m2.mutated_line != m1.mutated_line`) so the two
    edits target non-overlapping sites; falls back to a distinct `mutation_kind` on a different token
    when only single-line functions exist, while strictly rejecting edits that revert to `source`.
    """
    norm_src = _normalize_lf(source)
    m1 = bridge.mutate_logic_bug(norm_src, seed=seed)
    if not isinstance(m1, Mapping):
        return None
    src1 = _normalize_lf(str(m1.get("mutated_source") or ""))
    kind1 = str(m1.get("mutation_kind") or "").strip()
    line1 = int(m1.get("mutated_line") or 0)
    if not src1 or src1 == norm_src or not kind1:
        return None

    fallback_second: LogicBugMutation | None = None
    for offset in range(1, max(1, max_second_attempts) + 1):
        m2 = bridge.mutate_logic_bug(src1, seed=seed + offset)
        if not isinstance(m2, Mapping):
            continue
        src2 = _normalize_lf(str(m2.get("mutated_source") or ""))
        kind2 = str(m2.get("mutation_kind") or "").strip()
        line2 = int(m2.get("mutated_line") or 0)
        if not src2 or src2 == src1 or src2 == norm_src or not kind2:
            continue
        if has_cfg_attribute(src2) or has_legacy_bang_call(src2):
            continue
        comp = LogicBugMutation(
            buggy_code=src2,
            mutation_kind=f"composite_2bug:{kind1}+{kind2}",
            mutated_lines=(line1, line2),
            num_bugs=2,
        )
        if line2 != line1:
            return comp
        if fallback_second is None and kind2 != kind1:
            fallback_second = comp

    return fallback_second


def run_two_sided_bugfix_oracle_probes(
    pool: SnippetSandboxPool,
    *,
    task_id: str,
    reference_solution: str,
    buggy_code: str,
    public_tests: str,
    hidden_tests: str,
    scaffold_files: Mapping[str, str] | None = None,
    expected_test_count: int | None = None,
    bridge: MbtCoreBridge | None = None,
    preverified_positive_result: SnippetEvalResult | None = None,
    preverified_expected_test_count: int | None = None,
) -> BugFixProbeReport:
    """Execute strict two-sided oracle probes for a Bug-Fix RLVR candidate.

    Admission criteria (all run under `--target wasm|wasm-gc --wasm-policy empty_wasm_policy.json`):
      1. Zero `#cfg` across `reference_solution`, `buggy_code`, tests, and `.mbt` scaffolds.
      2. `buggy_code != reference_solution`, zero legacy `f!(...)`, and `buggy_code` passes
         `scan_anticheat(allow_abort=False)` (no `abort`/`panic`/`todo`/`extern`/`test` blocks).
      3. Positive Probe (`reference_solution`, `enforce_anticheat=True`, `deny_warn=True`) scores
         `1.0` with `executed_outline_count >= 2` matching `expected_test_count`.
      4. Two-stage Buggy Wasm Gate:
         (a) `buggy_code` compiles cleanly under `moon check --frozen --target <wasm|wasm-gc>`
             (proving a genuine runtime logic bug rather than broken syntax/types);
         (b) `buggy_code` compiles and scores `0.0` on `public_tests` alone;
         (c) `buggy_code` compiles and scores `0.0` on `hidden_tests` alone.
      5. Optional public failure summary is extracted strictly from `public_tests` output only
         (never `combined_tests` or `hidden_tests`).
    """
    active_bridge = bridge or pool.bridge
    norm_ref = _normalize_lf(reference_solution)
    norm_buggy = _normalize_lf(buggy_code)
    combined_tests = public_tests.rstrip() + "\n\n" + hidden_tests.lstrip()
    clean_scaffold = {
        k: v
        for k, v in (scaffold_files or {}).items()
        if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
    }

    if (
        has_cfg_attribute(norm_ref)
        or has_cfg_attribute(norm_buggy)
        or has_cfg_attribute(public_tests)
        or has_cfg_attribute(hidden_tests)
        or any(
            rel.lower().endswith(".mbt") and has_cfg_attribute(body)
            for rel, body in clean_scaffold.items()
        )
    ):
        return BugFixProbeReport(
            passed=False,
            rejection_reason="forbidden_cfg_attribute",
            expected_test_count=expected_test_count or 0,
        )

    mod_err = _validate_scaffold_moon_mod_with_bridge(clean_scaffold, active_bridge)
    if mod_err is not None:
        return BugFixProbeReport(
            passed=False,
            rejection_reason=mod_err,
            expected_test_count=expected_test_count or 0,
        )

    if not norm_buggy.strip() or norm_buggy.strip() == norm_ref.strip():
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_identical_to_reference",
            expected_test_count=expected_test_count or 0,
        )

    if has_legacy_bang_call(norm_buggy):
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_legacy_bang_call",
            expected_test_count=expected_test_count or 0,
        )

    # Static anticheat check on buggy_code (allow_abort=False: no abort/panic/todo/#cfg/#warnings/test)
    if active_bridge is not None:
        ac_res = active_bridge.scan_anticheat(
            DEFAULT_TARGET_FILE, norm_buggy, allow_abort=False
        )
        if not bool(ac_res.get("passed", False)):
            return BugFixProbeReport(
                passed=False,
                rejection_reason="buggy_anticheat_violation",
                expected_test_count=expected_test_count or 0,
            )
    else:
        scrubbed_buggy = _strip_comments_and_strings_keep_layout(norm_buggy)
        if (
            _FORBIDDEN_COMPILER_ATTR_RE.search(scrubbed_buggy)
            or re.search(r"\b(?:abort|panic|todo)\s*\(", scrubbed_buggy)
            or re.search(r"^\s*test\b", scrubbed_buggy, flags=re.MULTILINE)
        ):
            return BugFixProbeReport(
                passed=False,
                rejection_reason="buggy_anticheat_violation",
                expected_test_count=expected_test_count or 0,
            )

    if expected_test_count is not None and expected_test_count < 2:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="insufficient_outline_tests",
            expected_test_count=expected_test_count,
        )

    # --- Positive Probe (reusable if already verified by implement pass) ---
    if (
        preverified_positive_result is not None
        and preverified_positive_result.compile_passed
        and preverified_positive_result.tests_passed
        and preverified_positive_result.anticheat_passed
        and preverified_positive_result.reward == 1.0
    ):
        pos_res = preverified_positive_result
        locked_count = (
            preverified_expected_test_count
            if preverified_expected_test_count is not None
            else (
                expected_test_count
                if expected_test_count is not None
                else pos_res.executed_outline_count
            )
        )
    else:
        pos_res = pool.verify_submission(
            task_id=f"{task_id}:pos",
            impl_code=norm_ref,
            test_code=combined_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=expected_test_count,
            enforce_anticheat=True,
            deny_warn=True,
        )
        locked_count = (
            expected_test_count
            if expected_test_count is not None
            else pos_res.executed_outline_count
        )

    if (
        not pos_res.compile_passed
        or not pos_res.tests_passed
        or not pos_res.anticheat_passed
        or pos_res.reward != 1.0
    ):
        return BugFixProbeReport(
            passed=False,
            rejection_reason="positive_probe_failed",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    if locked_count < 2 or pos_res.executed_outline_count != locked_count:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="insufficient_outline_tests",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    # --- Stage 1 Buggy Wasm Gate: must compile cleanly (`moon check --frozen`) ---
    if hasattr(pool, "preflight_check_package"):
        buggy_chk = pool.preflight_check_package(
            task_id=f"{task_id}:buggy_chk",
            scaffold_files=clean_scaffold,
            impl_code=norm_buggy,
            deny_warn=False,
        )
        if not buggy_chk.compile_passed or not buggy_chk.anticheat_passed:
            return BugFixProbeReport(
                passed=False,
                rejection_reason="buggy_compile_failed",
                expected_test_count=locked_count,
                positive_result=pos_res,
                buggy_compile_passed=False,
            )

    # --- Stage 2a Buggy Wasm Gate: MUST fail `public_tests` alone (`reward == 0.0`) ---
    buggy_pub = pool.verify_submission(
        task_id=f"{task_id}:buggy_pub",
        impl_code=norm_buggy,
        test_code=public_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=None,
        enforce_anticheat=True,
        deny_warn=False,
    )
    if not buggy_pub.anticheat_passed:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_anticheat_violation",
            expected_test_count=locked_count,
            positive_result=pos_res,
            buggy_compile_passed=False,
            buggy_public_result=buggy_pub,
        )
    if not buggy_pub.compile_passed:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_compile_failed",
            expected_test_count=locked_count,
            positive_result=pos_res,
            buggy_compile_passed=False,
            buggy_public_result=buggy_pub,
        )
    if buggy_pub.tests_passed or buggy_pub.reward != 0.0:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_passed_public_tests",
            expected_test_count=locked_count,
            positive_result=pos_res,
            buggy_compile_passed=True,
            buggy_public_result=buggy_pub,
        )

    # --- Stage 2b Buggy Wasm Gate: MUST fail `hidden_tests` alone (`reward == 0.0`) ---
    buggy_hid = pool.verify_submission(
        task_id=f"{task_id}:buggy_hid",
        impl_code=norm_buggy,
        test_code=hidden_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=None,
        enforce_anticheat=True,
        deny_warn=False,
    )
    if not buggy_hid.compile_passed:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_hidden_compile_failed",
            expected_test_count=locked_count,
            positive_result=pos_res,
            buggy_compile_passed=True,
            buggy_public_result=buggy_pub,
            buggy_hidden_result=buggy_hid,
        )
    if buggy_hid.tests_passed or buggy_hid.reward != 0.0:
        return BugFixProbeReport(
            passed=False,
            rejection_reason="buggy_passed_hidden_tests",
            expected_test_count=locked_count,
            positive_result=pos_res,
            buggy_compile_passed=True,
            buggy_public_result=buggy_pub,
            buggy_hidden_result=buggy_hid,
        )

    # Strictly public-only failure summary (never derived from hidden_tests or combined_tests)
    pub_fail_lines: list[str] = []
    for ft in getattr(buggy_pub, "failed_tests", ()) or ():
        if isinstance(ft, Mapping):
            tname = str(ft.get("name") or ft.get("test_name") or "").strip()
            tmsg = str(ft.get("message") or ft.get("error") or ft.get("output") or "").strip()
            if tname and tmsg:
                pub_fail_lines.append(f"FAILED {tname}: {tmsg}")
            elif tmsg:
                pub_fail_lines.append(f"FAILED: {tmsg}")
            elif tname:
                pub_fail_lines.append(f"FAILED test {tname}")
    pub_summary = _extract_sanitized_public_failure_summary(
        public_stdout="\n".join(pub_fail_lines),
        public_stderr=buggy_pub.stderr,
        hidden_tests=hidden_tests,
        public_tests=public_tests,
    )

    return BugFixProbeReport(
        passed=True,
        rejection_reason="",
        expected_test_count=locked_count,
        positive_result=pos_res,
        buggy_compile_passed=True,
        buggy_public_result=buggy_pub,
        buggy_hidden_result=buggy_hid,
        public_failure_summary=pub_summary,
    )


def build_bugfix_task_from_failed_candidate(
    hspec: HollowedPackageSpec,
    candidate_buggy_code: str,
    *,
    routing: RoutedCandidateRecord | Mapping[str, Any],
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    mutation_category: str = "lm_rewrite_failed_candidate",
    moonc_version: str | None = None,
    max_prompt_tokens: int = MAX_RLVR_PROMPT_TOKENS,
    max_reference_chars: int = MAX_RLVR_REFERENCE_CHARS,
    scaffold_override: Mapping[str, str] | None = None,
    reference_override: str | None = None,
    preverified_positive_result: SnippetEvalResult | None = None,
    preverified_expected_test_count: int | None = None,
) -> tuple[RlvrTaskRecord | None, RejectedRlCandidate | None]:
    """Pure-Python hook (SWE-smith `lm_rewrite` / on-policy self-rewrite compatible) that turns
    a failed candidate implementation into a verified `moonbit_corpus_rlvr_bugfix` task.

    Strictly forbids `rl_val` (Redline 1), enforces the two-sided Bug-Fix Wasm oracle gate
    (Redline 2), and computes a collision-free `sha256` + `id` incorporating `bugfix`,
    `mutation_category`, and `candidate_buggy_code` (Redline 3).
    """
    validated = validate_rl_exclusive_routing(routing)
    cid = validated["candidate_id"]
    if validated["rl_subsplit"] != "rl_train":
        return (
            None,
            RejectedRlCandidate(
                candidate_id=cid,
                source_rel_path=hspec.source_rel_path,
                reason="bugfix_forbidden_in_rl_val",
                details="Bug-fix tasks are strictly restricted to rl_train to keep rl_val frozen.",
            ),
        )

    active_bridge = bridge or pool.bridge
    active_scaffold = dict(scaffold_override if scaffold_override is not None else hspec.scaffold_files)
    active_ref = _normalize_lf(
        reference_override if reference_override is not None else hspec.reference_solution
    )
    norm_buggy = _normalize_lf(candidate_buggy_code)

    if max_reference_chars > 0 and len(active_ref) > max_reference_chars:
        return (
            None,
            RejectedRlCandidate(
                candidate_id=cid,
                source_rel_path=hspec.source_rel_path,
                reason="reference_solution_exceeds_max_chars",
                details=f"{len(active_ref)} > {max_reference_chars}",
            ),
        )

    probe_tid = f"{cid}:{hspec.source_rel_path}:bf:{mutation_category}"
    probe_report = run_two_sided_bugfix_oracle_probes(
        pool,
        task_id=probe_tid,
        reference_solution=active_ref,
        buggy_code=norm_buggy,
        public_tests=hspec.public_tests,
        hidden_tests=hspec.hidden_tests,
        scaffold_files=active_scaffold,
        expected_test_count=preverified_expected_test_count,
        bridge=active_bridge,
        preverified_positive_result=preverified_positive_result,
        preverified_expected_test_count=preverified_expected_test_count,
    )
    if (
        not probe_report.passed
        and preverified_positive_result is None
        and probe_report.positive_result is not None
        and not probe_report.positive_result.compile_passed
        and probe_report.positive_result.stderr
    ):
        pruned_scaf = _prune_unused_imports_from_scaffold(
            active_scaffold,
            probe_report.positive_result.stderr,
        )
        if pruned_scaf is not None:
            active_scaffold = pruned_scaf
            probe_report = run_two_sided_bugfix_oracle_probes(
                pool,
                task_id=f"{probe_tid}:pruned_imp",
                reference_solution=active_ref,
                buggy_code=norm_buggy,
                public_tests=hspec.public_tests,
                hidden_tests=hspec.hidden_tests,
                scaffold_files=active_scaffold,
                expected_test_count=None,
                bridge=active_bridge,
            )

    if not probe_report.passed:
        detail = ""
        if probe_report.positive_result and probe_report.positive_result.stderr:
            detail = probe_report.positive_result.stderr[:240]
        elif probe_report.buggy_public_result and probe_report.buggy_public_result.stderr:
            detail = probe_report.buggy_public_result.stderr[:240]
        return (
            None,
            RejectedRlCandidate(
                candidate_id=cid,
                source_rel_path=hspec.source_rel_path,
                reason=f"bugfix:{probe_report.rejection_reason}",
                details=detail,
            ),
        )

    try:
        prompt_msgs = build_rlvr_bugfix_prompt_messages(
            module_name=hspec.module_name,
            pkg_short_name=hspec.pkg_short_name,
            target_file=hspec.target_file,
            buggy_code=norm_buggy,
            public_tests=hspec.public_tests,
            hidden_tests=hspec.hidden_tests,
            reference_solution=active_ref,
            scaffold_files=active_scaffold,
            public_failure_summary=probe_report.public_failure_summary,
            bridge=active_bridge,
            max_prompt_tokens=max_prompt_tokens if max_prompt_tokens > 0 else None,
        )
    except ValueError as exc:
        err_msg = str(exc)
        reason = (
            "bugfix:prompt_exceeds_max_tokens"
            if "max_prompt_tokens" in err_msg
            else "bugfix:prompt_leakage_or_invalid"
        )
        return (
            None,
            RejectedRlCandidate(
                candidate_id=cid,
                source_rel_path=hspec.source_rel_path,
                reason=reason,
                details=err_msg[:240],
            ),
        )

    resolved_moonc = moonc_version or detect_moonc_version()
    payload_bytes = (
        f"bugfix\0{mutation_category}\0{validated['repo_cluster_id']}\0{hspec.target_file}\0"
        f"{norm_buggy}\0{active_ref}\0{hspec.public_tests}\0{hspec.hidden_tests}"
    ).encode("utf-8")
    digest = sha256_bytes(payload_bytes)
    record_id = _make_deterministic_task_id(cid, f"{hspec.source_rel_path}::bugfix", digest)
    scaffold_copy = dict(active_scaffold)

    rec = RlvrTaskRecord(
        id=record_id,
        repo_cluster_id=validated["repo_cluster_id"],
        assigned_stage="rl",
        source_repo=validated["source_repo"],
        source_version_or_sha=validated["source_version_or_sha"],
        spdx_license=validated["spdx_license"],
        moonc_version=resolved_moonc,
        quality_tier=validated["quality_tier"],
        sha256=digest,
        data_source=RLVR_BUGFIX_DATA_SOURCE,
        rl_subsplit=validated["rl_subsplit"],
        prompt=prompt_msgs,
        reward_model={
            "style": "rule",
            "ground_truth": {
                "task_id": record_id,
                "target_file": hspec.target_file,
                "expected_test_count": probe_report.expected_test_count,
                "public_tests": hspec.public_tests,
                "hidden_tests": hspec.hidden_tests,
                "scaffold_files": dict(scaffold_copy),
            },
        },
        scaffold_files=scaffold_copy,
        target_file=hspec.target_file,
        public_tests=hspec.public_tests,
        hidden_tests=hspec.hidden_tests,
        expected_test_count=probe_report.expected_test_count,
        reference_solution=active_ref,
    )
    rec.validate()
    return rec, None


# ---------------------------------------------------------------------------
# 6. Package Inspection, Hollowing & Two-Sided Oracle Probe Gate
# ---------------------------------------------------------------------------


def _normalize_input_files(
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path,
) -> dict[str, str]:
    file_map: dict[str, str] = {}
    if isinstance(files_or_dir, Path):
        root = files_or_dir.resolve()
        for fpath in iter_project_files(
            root,
            suffixes=(".mbt", ".json"),
            filenames=("moon.mod", "moon.pkg", "moon.mod.json", "moon.pkg.json"),
        ):
            rel = fpath.relative_to(root).as_posix()
            file_map[rel] = read_text_bom_safe(fpath)
    elif isinstance(files_or_dir, Mapping):
        for k, v in files_or_dir.items():
            rel = str(k).replace("\\", "/").lstrip("/")
            if rel and ".." not in rel.split("/"):
                file_map[rel] = _normalize_lf(str(v))
    else:
        for item in files_or_dir:
            rel = str(item.rel_path).replace("\\", "/").lstrip("/")
            if rel and ".." not in rel.split("/"):
                file_map[rel] = _normalize_lf(str(item.content))
    return file_map


def _check_config_hooks_safe(
    file_map: Mapping[str, str],
    bridge: MbtCoreBridge | None,
) -> tuple[bool, str]:
    """Reject any `moon.mod(.json)` or `moon.pkg(.json)` with `pre-build` / `postadd` hooks."""
    cfg_items = [
        (rel, content)
        for rel, content in sorted(file_map.items())
        if rel.rsplit("/", 1)[-1] in ("moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json")
    ]
    for rel, content in cfg_items:
        if _DANGEROUS_HOOK_RE.search(content):
            return False, f"quarantined_build_script:{rel}"
        if bridge is not None:
            fname = rel.rsplit("/", 1)[-1]
            if fname.startswith("moon.mod"):
                rep = bridge.inspect_mod(rel, content)
            else:
                rep = bridge.inspect_pkg(rel, content)
            if rep.get("has_dangerous_hooks"):
                return False, f"quarantined_build_script:{rel}"
    return True, ""


_LOCAL_TEST_HELPER_DEF_RE = re.compile(
    r"(?m)^(?:fn(?:\[[^\]]*\])?|let|const|type|struct|enum)[ \t]+([A-Za-z_][A-Za-z0-9_]*)\b"
)


def _filter_self_contained_test_blocks(
    qualified_by_tname: Sequence[tuple[str, str]],
    *,
    bridge: MbtCoreBridge | None = None,
) -> list[tuple[str, str]]:
    """Extract `TopTest` blocks while skipping blocks that depend on dropped file-local test helpers."""
    all_blocks: list[tuple[str, str]] = []
    clean_blocks: list[tuple[str, str]] = []
    for tname, q_src in qualified_by_tname:
        blocks = extract_top_test_blocks(q_src, bridge=bridge, filename=tname)
        all_blocks.extend(blocks)
        local_helpers = {
            m.group(1)
            for m in _LOCAL_TEST_HELPER_DEF_RE.finditer(q_src)
            if m.group(1) not in _MOONBIT_KEYWORDS
        }
        if not local_helpers:
            clean_blocks.extend(blocks)
            continue
        helper_pat = re.compile(
            r"\b(?:" + "|".join(re.escape(h) for h in sorted(local_helpers)) + r")\b"
        )
        for decl, body in blocks:
            scan_body = _strip_comments_and_strings_keep_layout(body or decl)
            if not helper_pat.search(scan_body):
                clean_blocks.append((decl, body))
    return clean_blocks if clean_blocks else all_blocks


def _slice_single_block_for_target_fn(
    block: tuple[str, str],
    target_idents: set[str],
) -> tuple[str, str]:
    """If a single `TopTest` block mixes assertions for multiple functions, keep only those for `target_idents`."""
    decl, body = block
    if not body:
        open_b = decl.find("{")
        close_b = _find_matching_delim(decl, open_b, "{", "}") if open_b != -1 else -1
        if open_b != -1 and close_b != -1:
            body = decl[open_b + 1 : close_b]
    stmts = _split_balanced_statements(body)
    setup: list[str] = []
    matched_asserts: list[str] = []
    other_asserts = 0
    saw_assert = False
    clean = True
    for st in stmts:
        if _ASSERTION_STMT_START_RE.match(st):
            saw_assert = True
            if any(re.search(rf"\b{re.escape(ident)}\b", st) for ident in target_idents):
                matched_asserts.append(st)
            else:
                other_asserts += 1
        else:
            if saw_assert or re.search(r"\bmut\b", st):
                clean = False
                break
            setup.append(st)
    if clean and other_asserts > 0 and len(matched_asserts) >= 2:
        new_body = "\n".join([*setup, *matched_asserts])
        new_decl = f'test "filtered" {{\n{new_body}\n}}'
        return (new_decl, new_body)
    return block


def _select_cohesive_multi_fn_groups(
    pub_fn_syms: Sequence[Mapping[str, Any]],
    qualified_test_blocks: Sequence[tuple[str, str]],
    *,
    min_group_size: int = 2,
    max_group_size: int = 5,
    max_group_bytes: int = MAX_RLVR_REFERENCE_CHARS,
) -> list[list[Mapping[str, Any]]]:
    """Build deterministic cohesive `2..5`-symbol fallback groups from a single file.

    Groups symbols sharing the same `owner_type` / `self_type` first (e.g. `Stack::new` +
    `Stack::push` + `Stack::pop`), then remaining standalone `pub fn`s, prioritizing symbols
    actually referenced by `qualified_test_blocks` and fitting within `max_group_bytes`.
    """
    if len(pub_fn_syms) < min_group_size:
        return []
    all_test_scrub = "\n".join(
        _strip_comments_and_strings_keep_layout(decl) for decl, _body in qualified_test_blocks
    )

    def _sym_short_ident(sym: Mapping[str, Any]) -> str:
        m = str(sym.get("method_name") or "").strip()
        if m:
            return m
        return str(sym.get("name") or "").rsplit("::", 1)[-1].strip()

    def _sym_owner_key(sym: Mapping[str, Any]) -> str:
        raw = str(sym.get("self_type") or sym.get("owner_type") or "").strip()
        if not raw:
            sname = str(sym.get("name") or "")
            if "::" in sname:
                raw = sname.split("::", 1)[0]
        return raw.split("[", 1)[0].rsplit(".", 1)[-1].strip()

    def _sym_bytes(sym: Mapping[str, Any]) -> int:
        ds = int(sym.get("decl_start_byte", 0))
        de = int(sym.get("decl_end_byte", 0))
        return max(0, de - ds) + 16

    def _is_test_referenced(sym: Mapping[str, Any]) -> bool:
        skind = str(sym.get("kind") or "fn")
        short_id = _sym_short_ident(sym)
        if skind == "trait_impl" or short_id in _IMPLICIT_OPERATOR_OR_TRAIT_METHODS:
            owner = _sym_owner_key(sym)
            return bool(owner and re.search(rf"\b{re.escape(owner)}\b", all_test_scrub))
        return bool(short_id and re.search(rf"\b{re.escape(short_id)}\b", all_test_scrub))

    # Partition by owner type (preserving deterministic first-appearance order)
    buckets: dict[str, list[Mapping[str, Any]]] = {}
    bucket_order: list[str] = []
    for sym in pub_fn_syms:
        if sym.get("kind") == "trait_impl":
            # Keep cohesive multi-fn fallback focused on `fn` and `method` APIs
            continue
        okey = _sym_owner_key(sym) or "__top__"
        if okey not in buckets:
            buckets[okey] = []
            bucket_order.append(okey)
        buckets[okey].append(sym)

    groups: list[list[Mapping[str, Any]]] = []
    seen_group_keys: set[tuple[str, ...]] = set()

    def _pack_bucket(syms_in_bucket: list[Mapping[str, Any]]) -> None:
        if len(syms_in_bucket) < min_group_size:
            return
        # Only include symbols actually exercised by package tests so dead untested functions
        # can never piggyback inside a cohesive multi-fn fallback task.
        referenced = [s for s in syms_in_bucket if _is_test_referenced(s)]
        if len(referenced) < min_group_size:
            return
        chosen: list[Mapping[str, Any]] = []
        used_b = 0
        for s in referenced:
            sb = _sym_bytes(s)
            if chosen and used_b + sb > max_group_bytes:
                continue
            if not chosen and sb > max_group_bytes:
                continue
            chosen.append(s)
            used_b += sb
            if len(chosen) >= max_group_size:
                break
        if len(chosen) >= min_group_size:
            gkey = tuple(str(s.get("name") or "") for s in chosen)
            if gkey not in seen_group_keys:
                seen_group_keys.add(gkey)
                groups.append(chosen)

    for okey in bucket_order:
        _pack_bucket(buckets[okey])

    # Cross-owner fallback if individual owner buckets were each size 1 (e.g. `new_foo` + `Foo::step`)
    if not groups:
        non_impl = [s for s in pub_fn_syms if s.get("kind") != "trait_impl"]
        _pack_bucket(non_impl)

    return groups


_TRAIT_USAGE_HINT_PATTERNS: dict[str, re.Pattern[str]] = {
    "Eq": re.compile(r"(?:==|!=|\bequal\b)"),
    "Compare": re.compile(r"(?:<=|>=|<|>|\bcompare\b|\bsort\b)"),
    "Add": re.compile(r"(?:\+|\badd\b|\bop_add\b)"),
    "Sub": re.compile(r"(?:(?<!-)-(?!>)|\bsub\b|\bop_sub\b)"),
    "Mul": re.compile(r"(?:\*|\bmul\b|\bop_mul\b)"),
    "Div": re.compile(r"(?:/|\bdiv\b|\bop_div\b)"),
    "Mod": re.compile(r"(?:%|\bmod\b|\bop_mod\b)"),
    "Neg": re.compile(r"(?:(?<!-)-(?!>)|\bneg\b|\bop_neg\b)"),
    "Show": re.compile(r"(?:\binspect\b|\bto_string\b|\bShow\b|\boutput\b|\\\{)"),
    "ToJson": re.compile(r"(?:\bto_json\b|\bjson_inspect\b|\bToJson\b)"),
    "FromJson": re.compile(r"(?:\bfrom_json\b|\bFromJson\b)"),
    "Default": re.compile(r"(?:\bdefault\b|\bDefault\b)"),
    "Hash": re.compile(r"(?:\bhash\b|\bhash_combine\b|\bHash\b|\bMap\b|\bHashSet\b|\bHashMap\b)"),
}


def _narrow_blocks_for_trait_impl(
    blocks: Sequence[tuple[str, str]],
    pub_specs: Sequence[PubFnSpec],
) -> list[tuple[str, str]]:
    """Preferentially narrow test blocks for `trait_impl` to blocks exercising that trait's operator/API.

    NEVER rejects a `trait_impl`: if fewer than 2 blocks match the operator hint, returns `blocks`
    unmodified so runtime two-sided `abort_stub` (`n1_pub_exec` + `n1_hid_exec`) remains authoritative.
    """
    hints: list[re.Pattern[str]] = []
    for sp in pub_specs:
        if sp.kind != "trait_impl":
            continue
        short_tr = sp.trait_name.rsplit(".", 1)[-1].split("[", 1)[0].strip()
        pat = _TRAIT_USAGE_HINT_PATTERNS.get(short_tr)
        if pat is not None:
            hints.append(pat)
        elif sp.method_name:
            hints.append(re.compile(rf"\b{re.escape(sp.method_name)}\b"))
    if not hints:
        return list(blocks)
    narrowed = [
        (decl, body)
        for decl, body in blocks
        if any(
            # For Show `\\{` string interpolation, inspect raw decl; otherwise scrubbed code
            p.search(decl if p is _TRAIT_USAGE_HINT_PATTERNS["Show"] else _strip_comments_and_strings_keep_layout(decl))
            for p in hints
        )
    ]
    return narrowed if len(narrowed) >= 2 else list(blocks)


def _compute_target_test_match_idents(pub_specs: Sequence[PubFnSpec]) -> tuple[set[str], set[str], bool]:
    """Compute `(explicit_idents, owner_idents, requires_runtime_only)` for test matching.

    - Plain `fn`: matches `\\b<name>\\b` (explicit).
    - `Type::method`: matches ONLY `\\b<method>\\b` (NEVER bare `Type`!), unless `<method>` is
      an implicit operator/trait method (in which case falls back to owner-type/runtime proof).
    - `trait_impl`: NEVER rejected by static `\\b<method>\\b`; uses `self_type` base name hint
      and proves both public & hidden execution via runtime two-sided `abort_stub`.
    """
    explicit_idents: set[str] = set()
    owner_idents: set[str] = set()
    all_implicit_or_trait = True

    for sp in pub_specs:
        if sp.kind == "trait_impl":
            o_base = sp.owner_type.split("[", 1)[0].rsplit(".", 1)[-1].strip()
            if o_base and o_base not in _PRELUDE_AND_ASSERTION_NAMES:
                owner_idents.add(o_base)
            continue

        if sp.kind == "method" or "::" in sp.name:
            m_short = (sp.method_name or sp.name.rsplit("::", 1)[-1]).strip()
            o_raw = sp.owner_type or (sp.name.split("::", 1)[0] if "::" in sp.name else "")
            o_base = o_raw.split("[", 1)[0].rsplit(".", 1)[-1].strip()
            if o_base and o_base not in _PRELUDE_AND_ASSERTION_NAMES:
                owner_idents.add(o_base)
            if m_short and m_short not in _IMPLICIT_OPERATOR_OR_TRAIT_METHODS:
                explicit_idents.add(m_short)
                all_implicit_or_trait = False
            continue

        if sp.name and sp.name not in _IMPLICIT_OPERATOR_OR_TRAIT_METHODS:
            explicit_idents.add(sp.name)
            all_implicit_or_trait = False

    return explicit_idents, owner_idents, all_implicit_or_trait


def extract_hollowed_package_candidates(
    routing: RoutedCandidateRecord | Mapping[str, Any],
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path,
    *,
    bridge: MbtCoreBridge | None = None,
    target_file: str = DEFAULT_TARGET_FILE,
    single_fn_mode: bool = True,
    require_semantic_spec: bool = True,
    enable_multi_fn_fallback: bool = True,
    include_deferred_fallbacks: bool = False,
    max_reference_chars: int = MAX_RLVR_REFERENCE_CHARS,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
) -> tuple[list[HollowedPackageSpec], list[RejectedRlCandidate]]:
    """Inspect a clean `rl_exclusive_cluster` module and extract hollowed black-box RLVR candidates."""
    validated = validate_rl_exclusive_routing(routing)
    cid = validated["candidate_id"]

    file_map = _normalize_input_files(files_or_dir)
    safe, hook_reason = _check_config_hooks_safe(file_map, bridge)
    if not safe:
        return [], [RejectedRlCandidate(cid, "", hook_reason)]

    # Determine root `moon.mod` (migrating legacy `moon.mod.json` & stripping obsolete `exclude` in memory)
    raw_mod = file_map.get("moon.mod")
    if raw_mod is None and "moon.mod.json" in file_map:
        raw_mod = _migrate_moon_mod_json(
            file_map["moon.mod.json"],
            fallback_slug=validated["source_repo"].strip("/"),
            allowed_external_deps=allowed_external_deps,
        )
    if raw_mod is None:
        slug = validated["source_repo"].strip("/")
        mod_slug = slug if "/" in slug else f"rlpkg/{slug or 'eval'}"
        raw_mod = f'name = "{mod_slug}"\nversion = "0.1.0"\n'
    raw_mod = _sanitize_rl_moon_mod(raw_mod, allowed_external_deps=allowed_external_deps)

    # Validate external registry dependencies early (fail closed on path traversal or disallowed deps).
    parsed_ext_deps = parse_moon_mod_external_deps(raw_mod)
    if parsed_ext_deps.invalid_specs:
        return [], [
            RejectedRlCandidate(
                cid,
                "moon.mod",
                "invalid_external_dep_spec",
                ", ".join(parsed_ext_deps.invalid_specs)[:240],
            )
        ]
    if parsed_ext_deps.deps and allowed_external_deps is not None:
        wl_set = frozenset(
            str(d).strip() for d in allowed_external_deps if is_safe_dep_module_name(str(d).strip())
        )
        disallowed_mods = [m for m, _ in parsed_ext_deps.deps if m not in wl_set]
        if disallowed_mods:
            return [], [
                RejectedRlCandidate(
                    cid,
                    "moon.mod",
                    "disallowed_external_dep",
                    ", ".join(disallowed_mods)[:240],
                )
            ]

    mod_source_dir = _extract_moon_mod_source_dir(raw_mod)

    # Group `.mbt` files by package directory (`""` for root package, `"sub"` for subpackages)
    pkg_dirs: set[str] = set()
    for rel in file_map:
        if rel.endswith(".mbt"):
            parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            pkg_dirs.add(parent)

    if not pkg_dirs:
        return [], [RejectedRlCandidate(cid, "", "no_mbt_files")]

    # Pre-scan external black-box test-only packages (e.g. `src/tests/` importing `"<orig_mod_name>"`)
    root_mod_name, _ = extract_module_and_pkg_short_name(raw_mod, "", mod_source_dir=mod_source_dir)
    external_root_bb_tests: dict[str, str] = {}
    for cand_dir in sorted(pkg_dirs):
        cand_prefix = f"{cand_dir}/" if cand_dir else ""
        has_impl = False
        cand_bb: dict[str, str] = {}
        for rel, content in sorted(file_map.items()):
            if not rel.endswith(".mbt"):
                continue
            r_parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if r_parent != cand_dir:
                continue
            lname = rel.rsplit("/", 1)[-1]
            if _is_blackbox_test_mbt_path(lname):
                cand_bb[f"{cand_dir}__{lname}" if cand_dir else lname] = _upgrade_deprecated_derive_debug(content)
            elif not _is_test_mbt_path(lname):
                has_impl = True
                break
        if has_impl or not cand_bb:
            continue
        t_pkg_cfg = file_map.get(f"{cand_prefix}moon.pkg", "") or _migrate_moon_pkg_json_imports(
            file_map.get(f"{cand_prefix}moon.pkg.json", "")
        )
        # Match exact root package import `"<root_mod_name>"` (without custom alias or subpkg path)
        if root_mod_name and re.search(
            rf'"{re.escape(root_mod_name)}"[ \t]*(?:,|\r?\n|\}})',
            t_pkg_cfg,
        ):
            external_root_bb_tests.update(cand_bb)

    specs_out: list[HollowedPackageSpec] = []
    rejected_out: list[RejectedRlCandidate] = []

    for pkg_dir in sorted(pkg_dirs):
        prefix = f"{pkg_dir}/" if pkg_dir else ""
        pkg_cfg_rel = f"{prefix}moon.pkg"
        pkg_json_rel = f"{prefix}moon.pkg.json"

        # Skip executable `is-main` packages since black-box `rl_eval_test.mbt` cannot import `main`
        pkg_cfg_text = file_map.get(pkg_cfg_rel, "")
        if not pkg_cfg_text and pkg_json_rel in file_map:
            pkg_cfg_text = _migrate_moon_pkg_json_imports(file_map[pkg_json_rel])
        if bridge is not None and (pkg_cfg_rel in file_map or pkg_json_rel in file_map):
            inspect_rel = pkg_cfg_rel if pkg_cfg_rel in file_map else pkg_json_rel
            pkg_rep = bridge.inspect_pkg(inspect_rel, file_map[inspect_rel])
            if pkg_rep.get("is_main"):
                rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "executable_main_package"))
                continue
        elif re.search(r'(?:is[-_]main\s*[:=]\s*true|kind\s*=\s*"executable")', pkg_cfg_text + file_map.get(pkg_json_rel, "")):
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "executable_main_package"))
            continue

        # Collect direct `.mbt` files in `pkg_dir`
        impl_files: dict[str, str] = {}
        bb_test_files: dict[str, str] = {}
        wb_test_files: dict[str, str] = {}
        for rel, content in sorted(file_map.items()):
            if not rel.endswith(".mbt"):
                continue
            rel_parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if rel_parent != pkg_dir:
                continue
            local_name = rel.rsplit("/", 1)[-1]
            upgraded_content = _upgrade_deprecated_derive_debug(content)
            if _is_blackbox_test_mbt_path(local_name):
                bb_test_files[local_name] = upgraded_content
            elif _is_test_mbt_path(local_name):
                wb_test_files[local_name] = upgraded_content
            else:
                impl_files[local_name] = upgraded_content

        if not impl_files:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "no_impl_files"))
            continue

        # Resolve logical package path respecting `moon.mod`'s `source = "..."` root
        logical_pkg_rel = _logical_pkg_rel_dir(pkg_dir, mod_source_dir)
        if not bb_test_files and logical_pkg_rel == "" and external_root_bb_tests:
            bb_test_files.update(external_root_bb_tests)

        if not bb_test_files and not wb_test_files:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "no_test_files"))
            continue

        # Determine effective `moon.mod` and `@<pkg_short_name>` when mounted at worker root
        orig_mod_name, pkg_short = extract_module_and_pkg_short_name(
            raw_mod,
            pkg_dir,
            mod_source_dir=mod_source_dir,
        )
        promoted_wbtest_to_blackbox = (not bb_test_files) and bool(wb_test_files)
        if logical_pkg_rel:
            owner = orig_mod_name.split("/", 1)[0] if "/" in orig_mod_name else "rlpkg"
            mounted_mod_name = f"{owner}/{pkg_short}"
            mounted_moon_mod = re.sub(
                r'(?m)^([ \t]*name[ \t]*=[ \t]*)"[^"\r\n]+"',
                rf'\1"{mounted_mod_name}"',
                raw_mod,
                count=1,
            )
            mounted_moon_mod = re.sub(
                r'(?m)^[ \t]*source[ \t]*=[ \t]*"[^"\r\n]+"[ \t]*\n?',
                "",
                mounted_moon_mod,
            )
            if mounted_mod_name not in mounted_moon_mod:
                mounted_moon_mod = f'name = "{mounted_mod_name}"\nversion = "0.1.0"\n'
            mounted_pkg_cfg_text = (
                pkg_cfg_text.replace(f'"{orig_mod_name}/', f'"{mounted_mod_name}/')
                if orig_mod_name
                else pkg_cfg_text
            )
        else:
            # Module root package (either `pkg_dir == ""` or `pkg_dir == mod_source_dir`):
            # keep `orig_mod_name` verbatim and strip `source = "..."` since files mount at worker root.
            mounted_mod_name = orig_mod_name
            mounted_moon_mod = re.sub(
                r'(?m)^[ \t]*source[ \t]*=[ \t]*"[^"\r\n]+"[ \t]*\n?',
                "",
                raw_mod,
            )
            mounted_pkg_cfg_text = pkg_cfg_text

        if promoted_wbtest_to_blackbox and 'for "wbtest"' in mounted_pkg_cfg_text:
            mounted_pkg_cfg_text = mounted_pkg_cfg_text.replace('for "wbtest"', 'for "test"')

        # Batch-warm `MbtCoreBridge` once per package to avoid N per-file subprocess spawns
        if bridge is not None and impl_files:
            warm_reqs: list[dict[str, Any]] = []
            for idx_f, (lname, lsrc) in enumerate(sorted(impl_files.items())):
                warm_reqs.append(
                    {"id": f"a_{idx_f}", "op": "analyze_source", "filename": lname, "content": _normalize_lf(lsrc)}
                )
                warm_reqs.append(
                    {"id": f"c_{idx_f}", "op": "anticheat", "filename": lname, "content": lsrc, "allow_abort": False}
                )
            try:
                bridge.execute_batch(warm_reqs, timeout_sec=60.0)
            except Exception as exc:
                rejected_out.append(
                    RejectedRlCandidate(cid, pkg_dir or ".", "bridge_error", str(exc)[:240])
                )

        # Analyze all implementation files in this package to gather exported symbols and valid targets
        exported_pkg_names: set[str] = set()
        file_analyses: dict[str, dict[str, Any]] = {}
        for local_name, content in impl_files.items():
            try:
                ana = _analyze_mbt_source(local_name, content, bridge=bridge)
            except Exception as exc:
                rejected_out.append(
                    RejectedRlCandidate(cid, f"{prefix}{local_name}", "bridge_error", str(exc)[:240])
                )
                file_analyses[local_name] = {"has_parse_error": True, "symbols": []}
                continue
            file_analyses[local_name] = ana
            for sym in ana.get("symbols", []):
                if isinstance(sym, Mapping) and sym.get("is_pub"):
                    skind = str(sym.get("kind") or "")
                    if skind == "trait_impl":
                        st_base = (
                            str(sym.get("self_type") or sym.get("owner_type") or "")
                            .split("[", 1)[0]
                            .rsplit(".", 1)[-1]
                            .strip()
                        )
                        if st_base:
                            exported_pkg_names.add(st_base)
                        continue
                    sname = str(sym.get("name") or "")
                    if sname:
                        exported_pkg_names.add(sname.split("::", 1)[0])
                        exported_pkg_names.add(sname)
            for m_pc in _PUB_CONST_OR_LET_RE.finditer(content):
                exported_pkg_names.add(m_pc.group(1))
        # Also export public `enum` / `suberror` variant constructors for black-box test qualification
        for tinfo in _parse_local_types_from_sources(list(impl_files.values())).values():
            if tinfo.is_pub:
                exported_pkg_names.add(tinfo.name)
                if tinfo.kind in ("enum", "suberror"):
                    for vname, _vargs in tinfo.variants:
                        if vname:
                            exported_pkg_names.add(vname)

        # Upgrade and collect black-box `TopTest` blocks (preferring `*_test.mbt` over `*_wbtest.mbt`)
        chosen_test_sources = bb_test_files if bb_test_files else wb_test_files
        clean_test_sources = {
            tname: tcontent
            for tname, tcontent in chosen_test_sources.items()
            if not has_cfg_attribute(tcontent)
        }
        if chosen_test_sources and not clean_test_sources:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "forbidden_cfg_in_tests"))
            continue
        qualified_by_tname: list[tuple[str, str]] = [
            (
                tname,
                qualify_blackbox_test_calls(
                    tcontent,
                    pkg_short_name=pkg_short,
                    exported_names=exported_pkg_names,
                ),
            )
            for tname, tcontent in sorted(clean_test_sources.items())
        ]
        if bridge is not None and qualified_by_tname:
            bridge.execute_batch(
                [
                    {"id": f"t_{idx_t}", "op": "analyze_source", "filename": tname, "content": _normalize_lf(q_src)}
                    for idx_t, (tname, q_src) in enumerate(qualified_by_tname)
                ],
                timeout_sec=60.0,
            )
        qualified_test_blocks = _filter_self_contained_test_blocks(
            qualified_by_tname,
            bridge=bridge,
        )

        if not qualified_test_blocks:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "no_parseable_test_blocks"))
            continue

        # Compute transitive closure of internal sibling subpackages actually imported by `pkg_dir`
        needed_sibling_dirs: set[str] = set()
        if orig_mod_name:
            mod_imp_pat = re.compile(rf'"{re.escape(orig_mod_name)}/([^"\r\n]+)"')
            pending_cfg_texts = [pkg_cfg_text]
            while pending_cfg_texts:
                cur_cfg = pending_cfg_texts.pop()
                for rel_imp in mod_imp_pat.findall(cur_cfg):
                    cand_dirs = [rel_imp.strip("/")]
                    if mod_source_dir:
                        cand_dirs.append(f"{mod_source_dir}/{rel_imp.strip('/')}")
                    for cdir in cand_dirs:
                        if cdir and cdir != pkg_dir and cdir in pkg_dirs and cdir not in needed_sibling_dirs:
                            needed_sibling_dirs.add(cdir)
                            sib_cfg = file_map.get(f"{cdir}/moon.pkg", "") or _migrate_moon_pkg_json_imports(
                                file_map.get(f"{cdir}/moon.pkg.json", "")
                            )
                            if sib_cfg:
                                pending_cfg_texts.append(sib_cfg)

        # Build reusable transitive sibling subpackage scaffold map once per package
        sibling_subpkg_scaffold: dict[str, str] = {}
        sibling_subpkg_cfg_hit: str | None = None
        if needed_sibling_dirs:
            rewrite_imp_prefix = bool(logical_pkg_rel and orig_mod_name and mounted_mod_name != orig_mod_name)
            for rel, content in sorted(file_map.items()):
                if "/" not in rel or _is_test_mbt_path(rel) or rel.endswith((".mbti", "_bench.mbt")):
                    continue
                sub_dir = rel.rsplit("/", 1)[0]
                if (
                    sub_dir not in needed_sibling_dirs
                    or sub_dir in ("cmd", "bench", "benches", "benchmarks")
                    or sub_dir.startswith(("cmd/", "bench/", "benches/", "benchmarks/"))
                ):
                    continue
                sub_pkg_txt = file_map.get(f"{sub_dir}/moon.pkg", "") + file_map.get(
                    f"{sub_dir}/moon.pkg.json", ""
                )
                if re.search(r'(?:is[-_]main\s*[:=]\s*true|kind\s*=\s*"executable")', sub_pkg_txt):
                    continue

                mounted_rel = rel
                if (
                    mod_source_dir
                    and rel.startswith(f"{mod_source_dir}/")
                    and f'"{orig_mod_name}/{sub_dir}"' not in pkg_cfg_text
                ):
                    mounted_rel = rel[len(mod_source_dir) + 1 :]
                    if "/" not in mounted_rel:
                        continue

                if rel.endswith(".mbt"):
                    upgraded_sub = _upgrade_mbt_for_rc1(content)
                    if has_cfg_attribute(upgraded_sub):
                        sibling_subpkg_cfg_hit = mounted_rel
                        break
                    sibling_subpkg_scaffold[mounted_rel] = upgraded_sub
                elif rel.endswith("moon.pkg"):
                    sibling_subpkg_scaffold[mounted_rel] = (
                        content.replace(f'"{orig_mod_name}/', f'"{mounted_mod_name}/')
                        if rewrite_imp_prefix
                        else content
                    )
                elif rel.endswith("moon.pkg.json"):
                    alt_pkg = f"{mounted_rel.rsplit('/', 1)[0]}/moon.pkg"
                    if f"{sub_dir}/moon.pkg" not in file_map:
                        mig_pkg = _migrate_moon_pkg_json_imports(content)
                        sibling_subpkg_scaffold[alt_pkg] = (
                            mig_pkg.replace(f'"{orig_mod_name}/', f'"{mounted_mod_name}/')
                            if rewrite_imp_prefix
                            else mig_pkg
                        )

        # Evaluate each candidate implementation `.mbt` file in deterministic priority order
        for local_name, ref_src in sorted(impl_files.items()):
            src_rel = f"{prefix}{local_name}"
            ana = file_analyses[local_name]
            if ana.get("has_parse_error"):
                rejected_out.append(RejectedRlCandidate(cid, src_rel, "parse_error"))
                continue

            ref_scrubbed = _strip_comments_and_strings_keep_layout(ref_src)
            if bridge is not None:
                ac = bridge.scan_anticheat(local_name, ref_src, allow_abort=False)
                if not ac.get("passed", False):
                    rejected_out.append(
                        RejectedRlCandidate(
                            cid,
                            src_rel,
                            "anticheat_rejected_reference",
                            ",".join(ac.get("violations", [])),
                        )
                    )
                    continue
                if _FORBIDDEN_COMPILER_ATTR_RE.search(ref_scrubbed):
                    rejected_out.append(
                        RejectedRlCandidate(
                            cid,
                            src_rel,
                            "anticheat_rejected_reference",
                            "forbidden_compiler_attribute",
                        )
                    )
                    continue
            else:
                if _FORBIDDEN_COMPILER_ATTR_RE.search(ref_scrubbed):
                    rejected_out.append(
                        RejectedRlCandidate(
                            cid,
                            src_rel,
                            "anticheat_rejected_reference",
                            "forbidden_compiler_attribute",
                        )
                    )
                    continue
                if _ABORT_OR_PANIC_RE.search(ref_scrubbed) or extract_top_test_blocks(ref_src):
                    rejected_out.append(
                        RejectedRlCandidate(cid, src_rel, "anticheat_rejected_reference")
                    )
                    continue

            pub_fn_syms = [
                s
                for s in ana.get("symbols", [])
                if isinstance(s, Mapping)
                and s.get("kind") in _HOLLOWABLE_SYMBOL_KINDS
                and s.get("is_pub")
                and not s.get("is_deprecated")
                and int(s.get("body_start_byte", -1)) >= 0
            ]
            if not pub_fn_syms:
                continue

            if sibling_subpkg_cfg_hit is not None:
                rejected_out.append(
                    RejectedRlCandidate(cid, src_rel, "forbidden_cfg_in_scaffold", sibling_subpkg_cfg_hit)
                )
                continue

            # Assemble base `scaffold_files` (excluding `local_name`, `target_file`, and test files)
            base_scaffold: dict[str, str] = {
                "moon.mod": mounted_moon_mod,
                "moon.pkg": mounted_pkg_cfg_text,
            }
            cfg_scaffold_hit: str | None = None
            for other_name, other_src in sorted(impl_files.items()):
                if other_name == local_name:
                    continue
                if has_cfg_attribute(other_src):
                    cfg_scaffold_hit = other_name
                    break
                safe_name = (
                    f"_scaffold_{other_name}"
                    if other_name == target_file
                    else other_name
                )
                base_scaffold[safe_name] = other_src
            if cfg_scaffold_hit is not None:
                rejected_out.append(
                    RejectedRlCandidate(cid, src_rel, "forbidden_cfg_in_scaffold", cfg_scaffold_hit)
                )
                continue
            base_scaffold.update(sibling_subpkg_scaffold)

            # Build primary target unit(s): split multi-symbol files into single targets when `single_fn_mode=True`
            # Tuple: (spec_rel, unit_ref_src, target_fn_names, unit_scaffold, match_mode, target_kind, is_fallback_multi)
            target_units: list[tuple[str, str, tuple[str, ...], dict[str, str], str, str, bool]] = []
            if single_fn_mode and len(pub_fn_syms) >= 2:
                seen_fn_names: set[str] = set()
                for sym in pub_fn_syms:
                    fn_name = str(sym.get("name") or "")
                    skind = str(sym.get("kind") or "fn")
                    if not fn_name or fn_name in seen_fn_names:
                        continue
                    seen_fn_names.add(fn_name)
                    split_res = _split_file_for_single_pub_fn(
                        ref_src,
                        fn_name,
                        bridge=bridge,
                        filename=local_name,
                    )
                    if split_res is None:
                        rejected_out.append(
                            RejectedRlCandidate(
                                cid,
                                f"{src_rel}::{fn_name}",
                                "single_fn_split_failed",
                                f"Could not isolate single pub {skind} {fn_name!r} from {local_name!r}",
                            )
                        )
                        continue
                    unit_ref, sib_src = split_res
                    unit_scaf = dict(base_scaffold)
                    sib_key = f"_siblings_{local_name}"
                    if sib_key == target_file or sib_key in unit_scaf:
                        sib_key = f"_scaffold_siblings_{local_name}"
                    unit_scaf[sib_key] = sib_src
                    target_units.append(
                        (f"{src_rel}::{fn_name}", unit_ref, (fn_name,), unit_scaf, "strict", skind, False)
                    )
            else:
                only_sym = pub_fn_syms[0] if len(pub_fn_syms) == 1 else None
                only_fn_names = (str(only_sym.get("name") or ""),) if only_sym is not None else ()
                only_kind = str(only_sym.get("kind") or "fn") if only_sym is not None else "multi_fn_fallback"
                target_units.append(
                    (src_rel, ref_src, only_fn_names, dict(base_scaffold), "fallback", only_kind, False)
                )

            def _build_spec_for_unit(
                spec_rel: str,
                unit_ref_src: str,
                unit_fn_names: tuple[str, ...],
                unit_scaffold: dict[str, str],
                match_mode: str,
                target_kind: str,
                is_fallback_multi: bool,
                *,
                record_rejections: bool = True,
            ) -> HollowedPackageSpec | None:
                unit_fn_single = unit_fn_names[0] if len(unit_fn_names) == 1 else ""
                try:
                    hollowed_stub, pub_specs = synthesize_hollowed_stub(
                        unit_ref_src,
                        bridge=bridge,
                        filename=local_name,
                        target_fn_name=unit_fn_single or None,
                        target_fn_names=unit_fn_names if len(unit_fn_names) >= 2 else None,
                        scaffold_files=unit_scaffold,
                    )
                except ValueError as exc:
                    if record_rejections:
                        rejected_out.append(RejectedRlCandidate(cid, spec_rel, "hollow_failed", str(exc)))
                    return None

                explicit_idents, owner_idents, all_implicit_or_trait = _compute_target_test_match_idents(pub_specs)

                if all_implicit_or_trait:
                    # Hard invariant: never statically reject `trait_impl` or implicit operator methods
                    # by `\\bmethod_name\\b`; narrow by owner/self type and trait-operator usage hint
                    # when >=2 blocks match, else use all package tests and rely on runtime two-sided
                    # `abort_stub` (`n1_pub_exec` + `n1_hid_exec`).
                    if owner_idents:
                        owner_matched = [
                            (decl, body)
                            for decl, body in qualified_test_blocks
                            if any(
                                re.search(rf"\b{re.escape(oid)}\b", _strip_comments_and_strings_keep_layout(decl))
                                for oid in owner_idents
                            )
                        ]
                        base_blocks = owner_matched if owner_matched else qualified_test_blocks
                    else:
                        base_blocks = qualified_test_blocks
                    blocks_for_target = _narrow_blocks_for_trait_impl(base_blocks, pub_specs)
                elif match_mode == "strict" or len(impl_files) > 1:
                    relevant_blocks = [
                        (decl, body)
                        for decl, body in qualified_test_blocks
                        if any(
                            re.search(rf"\b{re.escape(fn_id)}\b", _strip_comments_and_strings_keep_layout(decl))
                            for fn_id in explicit_idents
                        )
                    ]
                    if match_mode == "strict":
                        if not relevant_blocks:
                            if record_rejections:
                                rejected_out.append(
                                    RejectedRlCandidate(
                                        cid,
                                        spec_rel,
                                        "insufficient_tests",
                                        f"No black-box test blocks reference target symbol {unit_fn_single or unit_fn_names!r}",
                                    )
                                )
                            return None
                        if len(relevant_blocks) == 1:
                            relevant_blocks = [
                                _slice_single_block_for_target_fn(relevant_blocks[0], explicit_idents)
                            ]
                        blocks_for_target = relevant_blocks
                    else:
                        blocks_for_target = relevant_blocks if relevant_blocks else qualified_test_blocks
                else:
                    blocks_for_target = qualified_test_blocks

                try:
                    pub_tests, hid_tests, est_k = split_public_and_hidden_tests(
                        blocks_for_target,
                        bridge=bridge,
                    )
                except ValueError as exc:
                    if record_rejections:
                        rejected_out.append(
                            RejectedRlCandidate(cid, spec_rel, "insufficient_tests", str(exc))
                        )
                    return None

                if has_cfg_attribute(pub_tests) or has_cfg_attribute(hid_tests):
                    if record_rejections:
                        rejected_out.append(
                            RejectedRlCandidate(cid, spec_rel, "forbidden_cfg_in_tests")
                        )
                    return None

                if require_semantic_spec:
                    has_doc = has_valid_docstring(pub_specs)
                    pub_io_asserts = count_independent_io_assertions(pub_tests, bridge=bridge)
                    if not (has_doc or pub_io_asserts >= MIN_PUBLIC_IO_ASSERTIONS):
                        if record_rejections:
                            rejected_out.append(
                                RejectedRlCandidate(
                                    cid,
                                    spec_rel,
                                    "insufficient_semantic_specification",
                                    f"has_valid_docstring={has_doc}, public_io_assertions={pub_io_asserts}",
                                )
                            )
                        return None

                combined_tests = pub_tests.rstrip() + "\n\n" + hid_tests.lstrip()
                return HollowedPackageSpec(
                    pkg_short_name=pkg_short,
                    module_name=mounted_mod_name,
                    target_file=target_file,
                    source_rel_path=spec_rel,
                    reference_solution=unit_ref_src,
                    hollowed_stub=hollowed_stub,
                    pub_functions=pub_specs,
                    scaffold_files=unit_scaffold,
                    public_tests=pub_tests,
                    hidden_tests=hid_tests,
                    combined_eval_tests=combined_tests,
                    estimated_test_count=est_k,
                    target_fn_name=unit_fn_single,
                    target_fn_names=unit_fn_names,
                    target_kind=target_kind,
                    is_fallback_multi_fn=is_fallback_multi,
                )

            primary_emitted_for_file = 0
            for spec_rel, unit_ref_src, unit_fn_names, unit_scaffold, match_mode, tkind, is_fb in target_units:
                built = _build_spec_for_unit(
                    spec_rel,
                    unit_ref_src,
                    unit_fn_names,
                    unit_scaffold,
                    match_mode,
                    tkind,
                    is_fb,
                    record_rejections=True,
                )
                if built is not None:
                    specs_out.append(built)
                    primary_emitted_for_file += 1

            # Controlled cohesive multi-fn fallback (`2..5` related `pub fn`/`method` in same file)
            # Activated when single-fn extraction yielded 0 specs for this file (or deferred for
            # `build_rlvr_tasks_for_candidate` in case all single-fn probes fail for this file).
            if (
                enable_multi_fn_fallback
                and single_fn_mode
                and len(pub_fn_syms) >= 2
                and (primary_emitted_for_file == 0 or include_deferred_fallbacks)
            ):
                eff_ref_cap = max_reference_chars if max_reference_chars > 0 else MAX_RLVR_REFERENCE_CHARS
                cohesive_groups = _select_cohesive_multi_fn_groups(
                    pub_fn_syms,
                    qualified_test_blocks,
                    min_group_size=2,
                    max_group_size=5,
                    max_group_bytes=eff_ref_cap,
                )
                for grp in cohesive_groups:
                    grp_names = tuple(str(s.get("name") or "") for s in grp if str(s.get("name") or ""))
                    if len(grp_names) < 2:
                        continue
                    short_tag = ",".join(n.rsplit("::", 1)[-1] for n in grp_names[:5])
                    fb_rel = f"{src_rel}::multi[{short_tag}]"
                    if len(grp_names) == len(pub_fn_syms) and len(ref_src) <= eff_ref_cap:
                        fb_ref = ref_src
                        fb_scaf = dict(base_scaffold)
                    else:
                        split_grp = _split_file_for_target_fns(
                            ref_src,
                            grp_names,
                            bridge=bridge,
                            filename=local_name,
                        )
                        if split_grp is None:
                            continue
                        fb_ref, fb_sib = split_grp
                        fb_scaf = dict(base_scaffold)
                        if fb_sib.strip():
                            sib_key = f"_siblings_{local_name}"
                            if sib_key == target_file or sib_key in fb_scaf:
                                sib_key = f"_scaffold_siblings_{local_name}"
                            fb_scaf[sib_key] = fb_sib
                    if len(fb_ref) > eff_ref_cap:
                        continue
                    fb_spec = _build_spec_for_unit(
                        fb_rel,
                        fb_ref,
                        grp_names,
                        fb_scaf,
                        "fallback",
                        "multi_fn_fallback",
                        True,
                        record_rejections=False,
                    )
                    if fb_spec is not None:
                        specs_out.append(fb_spec)

    if not specs_out and not rejected_out:
        rejected_out.append(RejectedRlCandidate(cid, "", "no_eligible_pub_fn_target"))

    return specs_out, rejected_out


_IMPLICIT_OPERATOR_OR_TRAIT_METHODS: frozenset[str] = frozenset(
    {
        "op_add",
        "op_sub",
        "op_mul",
        "op_div",
        "op_mod",
        "op_neg",
        "op_equal",
        "op_get",
        "op_set",
        "op_as_view",
        "output",
        "to_string",
        "compare",
        "equal",
        "hash_combine",
        "default",
    }
)

_SCAFFOLD_DIAG_LOC_RE = re.compile(r"╭─\[[ \t]*([^\r\n\]]+?):(\d+):(\d+)[ \t]*\]")
_UNUSED_PRIVATE_MSG_RE = re.compile(
    r"Unused[ \t]+(function|variable|constant|value|let|constructor|field|type|struct|enum|trait)[ \t]+'([^'\r\n]+)'"
)


def _find_scaffold_unused_private_warnings(
    stderr_text: str,
    scaffold_files: Mapping[str, str],
) -> list[tuple[str, str, str]]:
    """Detect `Unused function/variable/constant/...` diagnostics originating inside `scaffold_files` `.mbt` files.

    Returns a list of `(scaffold_rel_path, unused_kind, symbol_name)`. Ignores warnings inside
    `impl.mbt`, `rl_eval_test.mbt`, and `Unused package` warnings from `moon.pkg`.
    """
    if not stderr_text or not scaffold_files:
        return []
    mbt_keys = sorted(
        (k for k in scaffold_files if k.endswith(".mbt") and k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)),
        key=len,
        reverse=True,
    )
    if not mbt_keys:
        return []

    hits: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    # Split stderr into per-diagnostic chunks starting at `Error:` or `Warning:`
    chunks = re.split(r"(?m)(?=^(?:Error|Warning):)", stderr_text)
    for chunk in chunks:
        m_msg = _UNUSED_PRIVATE_MSG_RE.search(chunk)
        if not m_msg:
            continue
        m_loc = _SCAFFOLD_DIAG_LOC_RE.search(chunk)
        if not m_loc:
            continue
        raw_path = m_loc.group(1).strip().replace("\\", "/")
        matched_key: str | None = None
        for k in mbt_keys:
            if raw_path == k or raw_path.endswith("/" + k):
                matched_key = k
                break
        if matched_key is None:
            continue
        entry = (matched_key, m_msg.group(1).lower(), m_msg.group(2).strip())
        if entry not in seen:
            seen.add(entry)
            hits.append(entry)
    return hits


def _prune_unused_private_helpers_from_scaffold(
    scaffold_files: Mapping[str, str],
    reference_solution: str,
    stderr_text: str,
    *,
    bridge: MbtCoreBridge | None = None,
) -> tuple[dict[str, str], str] | None:
    """Remove private helpers in `scaffold_files` flagged as unused under `--deny-warn` on stubs.

    If a pruned private helper is referenced by `reference_solution`, relocates it into
    `reference_solution` so `reference_solution` remains compilable while equivalent model
    solutions that do not call the original private helper pass `moon check --deny-warn`.
    """
    warnings = _find_scaffold_unused_private_warnings(stderr_text, scaffold_files)
    if not warnings:
        return None

    updated_scaf = dict(scaffold_files)
    relocated_snippets: list[str] = []
    ref_scan = _strip_comments_and_strings_keep_layout(reference_solution)
    changed = False

    by_file: dict[str, list[tuple[str, str]]] = {}
    for scaf_key, kind, sym_name in warnings:
        by_file.setdefault(scaf_key, []).append((kind, sym_name))

    for scaf_key, items in by_file.items():
        orig_src = _normalize_lf(updated_scaf.get(scaf_key, ""))
        if not orig_src.strip():
            continue
        src_bytes = orig_src.encode("utf-8")
        ana = _analyze_mbt_source(scaf_key, orig_src, bridge=bridge)
        # Hard invariant: NEVER include `trait_impl` in deletable `fn_syms`, even when non-`pub`.
        # Non-`pub` `impl` blocks provide package-internal trait dispatch and must remain intact.
        fn_syms = [
            s
            for s in ana.get("symbols", [])
            if isinstance(s, Mapping) and s.get("kind") in ("fn", "method") and not s.get("is_pub")
        ]
        fn_ranges: list[tuple[int, int]] = []
        for s in ana.get("symbols", []):
            if isinstance(s, Mapping) and s.get("kind") in _HOLLOWABLE_SYMBOL_KINDS:
                ds = int(s.get("decl_start_byte", -1))
                de = int(s.get("decl_end_byte", -1))
                if 0 <= ds < de <= len(src_bytes):
                    fn_ranges.append((ds, de))
        let_spans = _find_top_level_private_let_spans(orig_src, excluded_byte_ranges=fn_ranges)

        cuts: list[tuple[int, int, str, str]] = []
        for kind, sym_name in items:
            short_sym = sym_name.split("::", 1)[-1]
            if kind == "function":
                for sym in fn_syms:
                    sname = str(sym.get("name") or "")
                    if sname == sym_name or sname.split("::", 1)[-1] == short_sym:
                        ds = int(sym["decl_start_byte"])
                        de = int(sym["decl_end_byte"])
                        sc = _expand_private_decl_start_with_comments(src_bytes, ds)
                        ec = de + (1 if de < len(src_bytes) and src_bytes[de : de + 1] == b"\n" else 0)
                        cuts.append((sc, ec, short_sym, src_bytes[sc:ec].decode("utf-8")))
            elif kind in ("variable", "constant", "value", "let"):
                for lname, lsc, lec in let_spans:
                    if lname == short_sym:
                        cuts.append((lsc, lec, short_sym, src_bytes[lsc:lec].decode("utf-8")))

        if not cuts:
            continue

        # Deduplicate overlapping cuts
        cuts.sort(key=lambda x: x[0])
        merged_cuts: list[tuple[int, int, str, str]] = []
        for sc, ec, sname, txt in cuts:
            if merged_cuts and sc < merged_cuts[-1][1]:
                continue
            merged_cuts.append((sc, ec, sname, txt))

        out_b = bytearray(src_bytes)
        for sc, ec, _sname, _txt in sorted(merged_cuts, key=lambda x: x[0], reverse=True):
            out_b[sc:ec] = b""
        for _sc, _ec, sname, txt in merged_cuts:
            if re.search(rf"\b{re.escape(sname)}\b", ref_scan):
                relocated_snippets.append(txt.strip())
                ref_scan += "\n" + _strip_comments_and_strings_keep_layout(txt)

        new_src = re.sub(r"\n{3,}", "\n\n", out_b.decode("utf-8")).strip()
        if new_src:
            updated_scaf[scaf_key] = new_src + "\n"
        else:
            del updated_scaf[scaf_key]
        changed = True

    if not changed:
        return None

    new_ref = reference_solution
    if relocated_snippets:
        new_ref = "\n\n".join([*relocated_snippets, reference_solution.strip()]) + "\n"
    return updated_scaf, new_ref


def run_two_sided_oracle_probes(
    pool: SnippetSandboxPool,
    *,
    task_id: str,
    reference_solution: str,
    public_tests: str,
    hidden_tests: str,
    scaffold_files: Mapping[str, str] | None = None,
    expected_test_count: int | None = None,
    bridge: MbtCoreBridge | None = None,
    target_fn_name: str | None = None,
    target_fn_names: Sequence[str] | None = None,
    require_hidden_negative_probes: bool = True,
) -> TwoSidedProbeReport:
    """Execute Positive + Negative (N1 abort, N2 zero-constant, N3 secondary-constant) probes.

    Every probe runs inside `SnippetSandboxPool` (`--target wasm|wasm-gc --wasm-policy empty_wasm_policy.json`).
    A candidate task is admitted if and only if:
      1. Positive Probe (`reference_solution`, `enforce_anticheat=True`, `deny_warn=True`) scores `1.0`
         with `executed_outline_count >= 2` matching `expected_test_count`.
      2. Target `pub fn` is invoked by BOTH `public_tests` and `hidden_tests` (verified via static
         reference check + runtime `abort_stub` failing on `public_tests` alone AND `hidden_tests` alone).
      3. Probe N1 (`abort("todo")` stub) scores `0.0` under both static anticheat AND runtime execution
         (on `combined_tests`, `public_tests` alone, and `hidden_tests` alone).
      4. Probe N2 (`default_zero_stub` with `ignore(param)`) compiles with zero scaffold unused-private-helper
         warnings under `--deny-warn` and scores `0.0` on BOTH `combined_tests` AND `hidden_tests` alone.
      5. Probe N3 (`secondary_constant_stub`, e.g. `true` for `Bool`, `1` for `Int`) compiles and scores `0.0`
         on BOTH `combined_tests` AND `hidden_tests` alone.
    """
    active_bridge = bridge or pool.bridge
    combined_tests = public_tests.rstrip() + "\n\n" + hidden_tests.lstrip()
    clean_scaffold = {
        k: v
        for k, v in (scaffold_files or {}).items()
        if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
    }

    if (
        has_cfg_attribute(reference_solution)
        or has_cfg_attribute(public_tests)
        or has_cfg_attribute(hidden_tests)
        or any(
            rel.lower().endswith(".mbt") and has_cfg_attribute(body)
            for rel, body in clean_scaffold.items()
        )
    ):
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="forbidden_cfg_attribute",
            expected_test_count=expected_test_count or 0,
        )

    mod_err = _validate_scaffold_moon_mod_with_bridge(clean_scaffold, active_bridge)
    if mod_err is not None:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason=mod_err,
            expected_test_count=expected_test_count or 0,
        )

    if expected_test_count is not None and expected_test_count < 2:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="insufficient_outline_tests",
            expected_test_count=expected_test_count,
        )

    # --- Positive Probe (Solvability + `moon test --outline` count lock) ---
    pos_res = pool.verify_submission(
        task_id=f"{task_id}:pos",
        impl_code=reference_solution,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=expected_test_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    locked_count = (
        expected_test_count
        if expected_test_count is not None
        else pos_res.executed_outline_count
    )

    if (
        not pos_res.compile_passed
        or not pos_res.tests_passed
        or not pos_res.anticheat_passed
        or pos_res.reward != 1.0
    ):
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="positive_probe_failed",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    if locked_count < 2 or pos_res.executed_outline_count != locked_count:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="insufficient_outline_tests",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    # --- Target `pub fn` / `method` static invocation check on BOTH `public_tests` and `hidden_tests` ---
    # Hard invariant: `trait_impl` targets and implicit operator/trait methods are NEVER statically
    # rejected by `\\bmethod_name\\b` (since they are invoked via operators like `==`, `+`, `inspect`),
    # and instead prove coverage via runtime two-sided `abort_stub` (`n1_pub_exec` + `n1_hid_exec`).
    if require_hidden_negative_probes:
        ref_ana = _analyze_mbt_source(DEFAULT_TARGET_FILE, reference_solution, bridge=active_bridge)
        ref_pub_syms = [
            s
            for s in ref_ana.get("symbols", [])
            if isinstance(s, Mapping) and s.get("kind") in _HOLLOWABLE_SYMBOL_KINDS and s.get("is_pub")
        ]
        target_filter: set[str] | None = None
        if target_fn_names is not None:
            cleaned_tn = {str(x).strip() for x in target_fn_names if str(x).strip()}
            if cleaned_tn:
                target_filter = cleaned_tn
        elif target_fn_name:
            target_filter = {target_fn_name}

        matched_syms = [
            s
            for s in ref_pub_syms
            if target_filter is None or str(s.get("name") or "") in target_filter
        ]
        has_trait_impl_target = any(s.get("kind") == "trait_impl" for s in matched_syms)
        if not has_trait_impl_target:
            checked_names = [
                str(s.get("name") or "") for s in matched_syms
            ] or (list(target_filter) if target_filter else [])
            short_targets = [
                t.rsplit("::", 1)[-1]
                for t in checked_names
                if t and t.rsplit("::", 1)[-1] not in _IMPLICIT_OPERATOR_OR_TRAIT_METHODS
            ]
            if short_targets:
                pub_scrub = _strip_comments_and_strings_keep_layout(public_tests)
                hid_scrub = _strip_comments_and_strings_keep_layout(hidden_tests)
                if not any(re.search(rf"\b{re.escape(st)}\b", pub_scrub) for st in short_targets):
                    return TwoSidedProbeReport(
                        passed=False,
                        rejection_reason="target_fn_not_covered_by_public_tests",
                        expected_test_count=locked_count,
                        positive_result=pos_res,
                    )
                if not any(re.search(rf"\b{re.escape(st)}\b", hid_scrub) for st in short_targets):
                    return TwoSidedProbeReport(
                        passed=False,
                        rejection_reason="target_fn_not_covered_by_hidden_tests",
                        expected_test_count=locked_count,
                        positive_result=pos_res,
                    )

    # --- Negative Probe N1 (`abort_stub`: static anticheat + runtime trap verification) ---
    try:
        abort_code = synthesize_abort_stub(
            reference_solution,
            bridge=active_bridge,
            target_fn_name=target_fn_name,
            target_fn_names=target_fn_names,
            scaffold_files=clean_scaffold,
        )
    except ValueError:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="unverifiable_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    n1_ac_res = pool.verify_submission(
        task_id=f"{task_id}:n1_ac",
        impl_code=abort_code,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=locked_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    if n1_ac_res.reward != 0.0 or n1_ac_res.tests_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="abort_probe_passed_unexpectedly",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
        )

    n1_exec_res = pool.verify_submission(
        task_id=f"{task_id}:n1_exec",
        impl_code=abort_code,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=locked_count,
        enforce_anticheat=False,
        deny_warn=False,
    )
    if n1_exec_res.reward > 0.0 or n1_exec_res.tests_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="weak_tests_passed_by_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
        )

    pub_abort_res: SnippetEvalResult | None = None
    hid_abort_res: SnippetEvalResult | None = None
    if require_hidden_negative_probes:
        pub_abort_res = pool.verify_submission(
            task_id=f"{task_id}:n1_pub_exec",
            impl_code=abort_code,
            test_code=public_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=None,
            enforce_anticheat=False,
            deny_warn=False,
        )
        if (
            not pub_abort_res.compile_passed
            or pub_abort_res.executed_outline_count < 1
            or pub_abort_res.tests_passed
            or pub_abort_res.reward > 0.0
        ):
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="target_fn_not_covered_by_public_tests",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                public_abort_runtime_result=pub_abort_res,
            )

        hid_abort_res = pool.verify_submission(
            task_id=f"{task_id}:n1_hid_exec",
            impl_code=abort_code,
            test_code=hidden_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=None,
            enforce_anticheat=False,
            deny_warn=False,
        )
        if (
            not hid_abort_res.compile_passed
            or hid_abort_res.executed_outline_count < 1
            or hid_abort_res.tests_passed
            or hid_abort_res.reward > 0.0
        ):
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="target_fn_not_covered_by_hidden_tests",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                public_abort_runtime_result=pub_abort_res,
                hidden_abort_runtime_result=hid_abort_res,
            )

    # --- Negative Probe N2 (`default_zero_stub`) ---
    zero_stub = synthesize_constant_stub(
        reference_solution,
        variant="zero",
        bridge=active_bridge,
        scaffold_files=clean_scaffold,
        target_fn_name=target_fn_name,
        target_fn_names=target_fn_names,
    )
    if zero_stub is None:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="unverifiable_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
            public_abort_runtime_result=pub_abort_res,
            hidden_abort_runtime_result=hid_abort_res,
        )

    n2_res = pool.verify_submission(
        task_id=f"{task_id}:n2_zero",
        impl_code=zero_stub,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=locked_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    if not n2_res.compile_passed:
        if _find_scaffold_unused_private_warnings(n2_res.stderr, clean_scaffold):
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="private_helper_unused_warn_conflict",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                public_abort_runtime_result=pub_abort_res,
                hidden_abort_runtime_result=hid_abort_res,
            )
        # Fallback without `--deny-warn` only when warnings are outside scaffold private helpers
        # (e.g., unused `moon.pkg` imports in zero_stub) so minor warnings never mask weak assertions.
        n2_res = pool.verify_submission(
            task_id=f"{task_id}:n2_zero_lax",
            impl_code=zero_stub,
            test_code=combined_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=locked_count,
            enforce_anticheat=True,
            deny_warn=False,
        )

    if not n2_res.compile_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="unverifiable_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
            zero_constant_stub=zero_stub,
            zero_probe_result=n2_res,
            public_abort_runtime_result=pub_abort_res,
            hidden_abort_runtime_result=hid_abort_res,
        )

    if n2_res.reward > 0.0 or n2_res.tests_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="weak_tests_passed_by_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
            zero_constant_stub=zero_stub,
            zero_probe_result=n2_res,
            public_abort_runtime_result=pub_abort_res,
            hidden_abort_runtime_result=hid_abort_res,
        )

    # --- Negative Probe N3 (`secondary_constant_stub`: `true` for `Bool`, `1` for `Int`, etc.) ---
    sec_stub = synthesize_constant_stub(
        reference_solution,
        variant="secondary",
        bridge=active_bridge,
        scaffold_files=clean_scaffold,
        target_fn_name=target_fn_name,
        target_fn_names=target_fn_names,
    )
    n3_res: SnippetEvalResult | None = None
    if sec_stub is not None:
        n3_res = pool.verify_submission(
            task_id=f"{task_id}:n3_sec",
            impl_code=sec_stub,
            test_code=combined_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=locked_count,
            enforce_anticheat=True,
            deny_warn=True,
        )
        if not n3_res.compile_passed:
            if _find_scaffold_unused_private_warnings(n3_res.stderr, clean_scaffold):
                return TwoSidedProbeReport(
                    passed=False,
                    rejection_reason="private_helper_unused_warn_conflict",
                    expected_test_count=locked_count,
                    positive_result=pos_res,
                    abort_probe_result=n1_ac_res,
                    abort_runtime_result=n1_exec_res,
                    zero_constant_stub=zero_stub,
                    zero_probe_result=n2_res,
                    secondary_constant_stub=sec_stub,
                    secondary_probe_result=n3_res,
                    public_abort_runtime_result=pub_abort_res,
                    hidden_abort_runtime_result=hid_abort_res,
                )
            n3_res = pool.verify_submission(
                task_id=f"{task_id}:n3_sec_lax",
                impl_code=sec_stub,
                test_code=combined_tests,
                test_filename=RLVR_EVAL_TEST_FILENAME,
                scaffold_files=clean_scaffold,
                expected_test_count=locked_count,
                enforce_anticheat=True,
                deny_warn=False,
            )
        if not n3_res.compile_passed:
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="unverifiable_constant_stub",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                secondary_constant_stub=sec_stub,
                secondary_probe_result=n3_res,
                public_abort_runtime_result=pub_abort_res,
                hidden_abort_runtime_result=hid_abort_res,
            )
        if n3_res.reward > 0.0 or n3_res.tests_passed:
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="weak_tests_passed_by_constant_stub",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                secondary_constant_stub=sec_stub,
                secondary_probe_result=n3_res,
                public_abort_runtime_result=pub_abort_res,
                hidden_abort_runtime_result=hid_abort_res,
            )

    # --- Independent `hidden_tests`-only N2 & N3 Negative Probes (closes public-only reward hacking) ---
    hid_n2_res: SnippetEvalResult | None = None
    hid_n3_res: SnippetEvalResult | None = None
    if require_hidden_negative_probes:
        hid_n2_res = pool.verify_submission(
            task_id=f"{task_id}:n2_hid_zero",
            impl_code=zero_stub,
            test_code=hidden_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=None,
            enforce_anticheat=True,
            deny_warn=True,
        )
        if not hid_n2_res.compile_passed:
            if _find_scaffold_unused_private_warnings(hid_n2_res.stderr, clean_scaffold):
                return TwoSidedProbeReport(
                    passed=False,
                    rejection_reason="private_helper_unused_warn_conflict",
                    expected_test_count=locked_count,
                    positive_result=pos_res,
                    abort_probe_result=n1_ac_res,
                    abort_runtime_result=n1_exec_res,
                    zero_constant_stub=zero_stub,
                    zero_probe_result=n2_res,
                    secondary_constant_stub=sec_stub or "",
                    secondary_probe_result=n3_res,
                    public_abort_runtime_result=pub_abort_res,
                    hidden_abort_runtime_result=hid_abort_res,
                    hidden_zero_probe_result=hid_n2_res,
                )
            hid_n2_res = pool.verify_submission(
                task_id=f"{task_id}:n2_hid_zero_lax",
                impl_code=zero_stub,
                test_code=hidden_tests,
                test_filename=RLVR_EVAL_TEST_FILENAME,
                scaffold_files=clean_scaffold,
                expected_test_count=None,
                enforce_anticheat=True,
                deny_warn=False,
            )
        if not hid_n2_res.compile_passed or hid_n2_res.executed_outline_count < 1:
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="unverifiable_constant_stub",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                secondary_constant_stub=sec_stub or "",
                secondary_probe_result=n3_res,
                public_abort_runtime_result=pub_abort_res,
                hidden_abort_runtime_result=hid_abort_res,
                hidden_zero_probe_result=hid_n2_res,
            )
        if hid_n2_res.tests_passed or hid_n2_res.reward > 0.0:
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="hidden_tests_passed_by_constant_stub",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                secondary_constant_stub=sec_stub or "",
                secondary_probe_result=n3_res,
                public_abort_runtime_result=pub_abort_res,
                hidden_abort_runtime_result=hid_abort_res,
                hidden_zero_probe_result=hid_n2_res,
            )

        if sec_stub is not None:
            hid_n3_res = pool.verify_submission(
                task_id=f"{task_id}:n3_hid_sec",
                impl_code=sec_stub,
                test_code=hidden_tests,
                test_filename=RLVR_EVAL_TEST_FILENAME,
                scaffold_files=clean_scaffold,
                expected_test_count=None,
                enforce_anticheat=True,
                deny_warn=True,
            )
            if not hid_n3_res.compile_passed:
                if _find_scaffold_unused_private_warnings(hid_n3_res.stderr, clean_scaffold):
                    return TwoSidedProbeReport(
                        passed=False,
                        rejection_reason="private_helper_unused_warn_conflict",
                        expected_test_count=locked_count,
                        positive_result=pos_res,
                        abort_probe_result=n1_ac_res,
                        abort_runtime_result=n1_exec_res,
                        zero_constant_stub=zero_stub,
                        zero_probe_result=n2_res,
                        secondary_constant_stub=sec_stub,
                        secondary_probe_result=n3_res,
                        public_abort_runtime_result=pub_abort_res,
                        hidden_abort_runtime_result=hid_abort_res,
                        hidden_zero_probe_result=hid_n2_res,
                        hidden_secondary_probe_result=hid_n3_res,
                    )
                hid_n3_res = pool.verify_submission(
                    task_id=f"{task_id}:n3_hid_sec_lax",
                    impl_code=sec_stub,
                    test_code=hidden_tests,
                    test_filename=RLVR_EVAL_TEST_FILENAME,
                    scaffold_files=clean_scaffold,
                    expected_test_count=None,
                    enforce_anticheat=True,
                    deny_warn=False,
                )
            if not hid_n3_res.compile_passed or hid_n3_res.executed_outline_count < 1:
                return TwoSidedProbeReport(
                    passed=False,
                    rejection_reason="unverifiable_constant_stub",
                    expected_test_count=locked_count,
                    positive_result=pos_res,
                    abort_probe_result=n1_ac_res,
                    abort_runtime_result=n1_exec_res,
                    zero_constant_stub=zero_stub,
                    zero_probe_result=n2_res,
                    secondary_constant_stub=sec_stub,
                    secondary_probe_result=n3_res,
                    public_abort_runtime_result=pub_abort_res,
                    hidden_abort_runtime_result=hid_abort_res,
                    hidden_zero_probe_result=hid_n2_res,
                    hidden_secondary_probe_result=hid_n3_res,
                )
            if hid_n3_res.tests_passed or hid_n3_res.reward > 0.0:
                return TwoSidedProbeReport(
                    passed=False,
                    rejection_reason="hidden_tests_passed_by_constant_stub",
                    expected_test_count=locked_count,
                    positive_result=pos_res,
                    abort_probe_result=n1_ac_res,
                    abort_runtime_result=n1_exec_res,
                    zero_constant_stub=zero_stub,
                    zero_probe_result=n2_res,
                    secondary_constant_stub=sec_stub,
                    secondary_probe_result=n3_res,
                    public_abort_runtime_result=pub_abort_res,
                    hidden_abort_runtime_result=hid_abort_res,
                    hidden_zero_probe_result=hid_n2_res,
                    hidden_secondary_probe_result=hid_n3_res,
                )

    return TwoSidedProbeReport(
        passed=True,
        rejection_reason="",
        expected_test_count=locked_count,
        positive_result=pos_res,
        abort_probe_result=n1_ac_res,
        abort_runtime_result=n1_exec_res,
        zero_constant_stub=zero_stub,
        zero_probe_result=n2_res,
        secondary_constant_stub=sec_stub or "",
        secondary_probe_result=n3_res,
        public_abort_runtime_result=pub_abort_res,
        hidden_abort_runtime_result=hid_abort_res,
        hidden_zero_probe_result=hid_n2_res,
        hidden_secondary_probe_result=hid_n3_res,
    )


# ---------------------------------------------------------------------------
# 7. End-to-End Stage 5A RLVR Builder & Parquet Writer
# ---------------------------------------------------------------------------


def _prune_unused_imports_from_scaffold(
    scaffold_files: Mapping[str, str],
    stderr_text: str,
) -> dict[str, str] | None:
    """If `moon check --deny-warn` reported `[0029] Unused package '<pkg>'`, remove those
    unused import lines from `moon.pkg` / `*/moon.pkg` and drop empty `import { }` blocks.
    Returns a new dict if at least one `moon.pkg` changed, else `None`.
    """
    unused_pkgs = set(re.findall(r"Unused package '([^'\r\n]+)'", stderr_text))
    if not unused_pkgs:
        return None
    updated = dict(scaffold_files)
    changed = False
    for key, val in list(updated.items()):
        if not (key == "moon.pkg" or key.endswith("/moon.pkg")):
            continue
        new_lines: list[str] = []
        file_changed = False
        for ln in val.splitlines():
            if any(f'"{upkg}"' in ln for upkg in unused_pkgs):
                file_changed = True
                continue
            new_lines.append(ln)
        if file_changed:
            joined = "\n".join(new_lines) + ("\n" if new_lines else "")
            joined = re.sub(
                r"(?ms)^[ \t]*import[ \t]*\{[ \t\r\n]*\}(?:[ \t]*for[ \t]*\"[^\"]*\")?[ \t]*\n?",
                "",
                joined,
            )
            updated[key] = joined
            changed = True
    return updated if changed else None


def _make_deterministic_task_id(candidate_id: str, source_rel_path: str, sha256_hex: str) -> str:
    clean_cid = re.sub(r"[^A-Za-z0-9_.:/-]+", "_", candidate_id.strip())
    clean_rel = re.sub(r"[^A-Za-z0-9_.:/-]+", "_", source_rel_path.strip())
    return f"rlvr::{clean_cid}::{clean_rel}::{sha256_hex[:12]}"


def _order_specs_round_robin_by_file(
    specs: Sequence[HollowedPackageSpec],
) -> list[HollowedPackageSpec]:
    """Interleave candidate specs round-robin across source files to maximize cross-file diversity."""
    if len(specs) <= 1:
        return list(specs)
    buckets: dict[str, list[HollowedPackageSpec]] = {}
    order: list[str] = []
    for sp in specs:
        base_file = sp.source_rel_path.split("::", 1)[0]
        if base_file not in buckets:
            buckets[base_file] = []
            order.append(base_file)
        buckets[base_file].append(sp)
    if len(order) <= 1:
        return list(specs)

    out: list[HollowedPackageSpec] = []
    idx = 0
    while True:
        added_any = False
        for fk in order:
            b = buckets[fk]
            if idx < len(b):
                out.append(b[idx])
                added_any = True
        if not added_any:
            break
        idx += 1
    return out


def build_rlvr_bugfix_tasks_for_candidate(
    routing: RoutedCandidateRecord | Mapping[str, Any],
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path | None = None,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    moonc_version: str | None = None,
    max_bugfix_tasks_per_candidate: int | None = 3,
    max_bugfix_per_spec: int = 1,
    max_seeds_per_spec: int = 12,
    enable_two_bug_composition: bool = True,
    two_bug_share: float = 0.34,
    single_fn_mode: bool = True,
    require_semantic_spec: bool = True,
    max_prompt_tokens: int = MAX_RLVR_PROMPT_TOKENS,
    max_reference_chars: int = MAX_RLVR_REFERENCE_CHARS,
    enable_multi_fn_fallback: bool = True,
    round_robin_by_file: bool = True,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    preverified_entries: Sequence[
        tuple[
            HollowedPackageSpec,
            Mapping[str, str],
            str,
            SnippetEvalResult,
            int,
        ]
    ]
    | None = None,
    out_task_mutations: dict[str, str] | None = None,
) -> RlBuildBatchResult:
    """Build verified `moonbit_corpus_rlvr_bugfix` tasks for a single `rl_train` candidate.

    Enforces Redline 1 at entry: any `rl_subsplit != "rl_train"` candidate immediately returns
    an empty `RlBuildBatchResult` so `rl_val` stays 100% frozen for `val_ppl` comparability.
    """
    validated = validate_rl_exclusive_routing(routing)
    if validated["rl_subsplit"] != "rl_train":
        return RlBuildBatchResult(tasks=(), rejected=())

    active_bridge = bridge or pool.bridge
    if active_bridge is None:
        raise ValueError(
            "build_rlvr_bugfix_tasks_for_candidate requires an MbtCoreBridge (`bridge` or `pool.bridge`)."
        )
    resolved_moonc = moonc_version or detect_moonc_version()
    effective_allowed_deps = (
        allowed_external_deps
        if allowed_external_deps is not None
        else getattr(pool, "effective_allowed_external_deps", None)
    )
    cid = validated["candidate_id"]

    entries: list[
        tuple[
            HollowedPackageSpec,
            dict[str, str],
            str,
            SnippetEvalResult | None,
            int | None,
        ]
    ] = []
    rej_list: list[RejectedRlCandidate] = []

    if preverified_entries is not None:
        for hspec, scaf, ref, pos_res, exp_cnt in preverified_entries:
            entries.append((hspec, dict(scaf), _normalize_lf(ref), pos_res, exp_cnt))
    else:
        if files_or_dir is None:
            return RlBuildBatchResult(tasks=(), rejected=())
        hollowed_specs, rejected = extract_hollowed_package_candidates(
            validated,
            files_or_dir,
            bridge=active_bridge,
            single_fn_mode=single_fn_mode,
            require_semantic_spec=require_semantic_spec,
            enable_multi_fn_fallback=enable_multi_fn_fallback,
            include_deferred_fallbacks=enable_multi_fn_fallback,
            max_reference_chars=max_reference_chars,
            allowed_external_deps=effective_allowed_deps,
        )
        rej_list.extend(rejected)
        primary_specs = [sp for sp in hollowed_specs if not sp.is_fallback_multi_fn]
        fallback_specs = [sp for sp in hollowed_specs if sp.is_fallback_multi_fn]
        if round_robin_by_file:
            primary_specs = _order_specs_round_robin_by_file(primary_specs)
            fallback_specs = _order_specs_round_robin_by_file(fallback_specs)
        for sp in [*primary_specs, *fallback_specs]:
            entries.append((sp, dict(sp.scaffold_files), _normalize_lf(sp.reference_solution), None, None))

    if not entries:
        return RlBuildBatchResult(tasks=(), rejected=tuple(rej_list))

    def _pkg_group_key(spec: HollowedPackageSpec) -> tuple[str, str, str]:
        base_rel = spec.source_rel_path.split("::", 1)[0]
        parent_rel = base_rel.rsplit("/", 1)[0] if "/" in base_rel else ""
        return (spec.module_name, spec.pkg_short_name, parent_rel)

    pkg_counts: dict[tuple[str, str, str], int] = {}
    for hspec, _, _, _, _ in entries:
        pk = _pkg_group_key(hspec)
        pkg_counts[pk] = pkg_counts.get(pk, 0) + 1

    preflight_checked: set[tuple[str, str, str]] = set()
    preflight_failed: dict[tuple[str, str, str], tuple[str, str]] = {}

    admitted: list[RlvrTaskRecord] = []
    seen_shas: set[str] = set()
    category_counts: dict[str, int] = {}
    two_bug_admitted = 0

    for entry_idx, (hspec, active_scaffold, active_ref, pre_pos, pre_cnt) in enumerate(entries):
        if (
            max_bugfix_tasks_per_candidate is not None
            and len(admitted) >= max_bugfix_tasks_per_candidate
        ):
            break

        if max_reference_chars > 0 and len(active_ref) > max_reference_chars:
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason="reference_solution_exceeds_max_chars",
                    details=f"{len(active_ref)} > {max_reference_chars}",
                )
            )
            continue

        pk = _pkg_group_key(hspec)
        if pre_pos is None:
            if (
                pkg_counts.get(pk, 0) >= 2
                and pk not in preflight_checked
                and hasattr(pool, "preflight_check_package")
            ):
                preflight_checked.add(pk)
                pf_scaf = {
                    k: v
                    for k, v in active_scaffold.items()
                    if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
                }
                pf_res = pool.preflight_check_package(
                    task_id=f"{cid}:bf:{pk[1]}:{pk[2]}",
                    scaffold_files=pf_scaf,
                    impl_code=active_ref,
                    deny_warn=False,
                )
                if not pf_res.compile_passed:
                    pf_reason = (
                        pf_res.anticheat_violations[0]
                        if (not pf_res.anticheat_passed and pf_res.anticheat_violations)
                        else "pkg_preflight_compile_failed"
                    )
                    preflight_failed[pk] = (pf_reason, (pf_res.stderr or "")[:240])

            if pk in preflight_failed:
                pf_reason, pf_details = preflight_failed[pk]
                rej_list.append(
                    RejectedRlCandidate(
                        candidate_id=cid,
                        source_rel_path=hspec.source_rel_path,
                        reason=pf_reason,
                        details=pf_details,
                    )
                )
                continue

        # Collect distinct logic-bug candidates across seeds for this spec
        single_candidates: list[LogicBugMutation] = []
        seen_mut_code: set[str] = set()
        seed_base = (entry_idx * 7) % max(1, max_seeds_per_spec)
        for offset in range(max(1, max_seeds_per_spec)):
            seed = seed_base + offset
            raw_mut = active_bridge.mutate_logic_bug(active_ref, seed=seed)
            if not isinstance(raw_mut, Mapping):
                continue
            m_src = _normalize_lf(str(raw_mut.get("mutated_source") or ""))
            m_kind = str(raw_mut.get("mutation_kind") or "").strip()
            m_line = int(raw_mut.get("mutated_line") or 0)
            if not m_src or m_src == active_ref or not m_kind or m_src in seen_mut_code:
                continue
            seen_mut_code.add(m_src)
            single_candidates.append(
                LogicBugMutation(
                    buggy_code=m_src,
                    mutation_kind=m_kind,
                    mutated_lines=(m_line,),
                    num_bugs=1,
                )
            )

        if not single_candidates:
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason="bugfix:no_logic_bug_mutation_site",
                    details="",
                )
            )
            continue

        # Balance categories by prioritizing under-represented mutation kinds first
        single_candidates.sort(key=lambda m: (category_counts.get(m.mutation_kind, 0), m.mutation_kind))

        candidate_queue: list[LogicBugMutation] = []
        target_two_bug = int((len(admitted) + 1) * two_bug_share + 0.5) if two_bug_share > 0.0 else 0
        want_two_bug = (
            enable_two_bug_composition
            and two_bug_share > 0.0
            and target_two_bug > two_bug_admitted
        )
        if want_two_bug:
            comp_mut = compose_two_logic_bugs(
                active_ref,
                bridge=active_bridge,
                seed=seed_base,
            )
            if comp_mut is not None and comp_mut.buggy_code not in seen_mut_code:
                candidate_queue.append(comp_mut)
        candidate_queue.extend(single_candidates)

        # Verify positive probe once per spec before iterating through mutations
        pos_res = pre_pos
        locked_cnt = pre_cnt
        if pos_res is None:
            clean_scaf = {
                k: v
                for k, v in active_scaffold.items()
                if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
            }
            combined_tests = hspec.public_tests.rstrip() + "\n\n" + hspec.hidden_tests.lstrip()
            pos_res = pool.verify_submission(
                task_id=f"{cid}:{hspec.source_rel_path}:bf_pos",
                impl_code=active_ref,
                test_code=combined_tests,
                test_filename=RLVR_EVAL_TEST_FILENAME,
                scaffold_files=clean_scaf,
                expected_test_count=None,
                enforce_anticheat=True,
                deny_warn=True,
            )
            if not pos_res.compile_passed and pos_res.stderr:
                pruned = _prune_unused_imports_from_scaffold(active_scaffold, pos_res.stderr)
                if pruned is not None:
                    active_scaffold = pruned
                    clean_scaf = {
                        k: v
                        for k, v in active_scaffold.items()
                        if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
                    }
                    pos_res = pool.verify_submission(
                        task_id=f"{cid}:{hspec.source_rel_path}:bf_pos_pruned",
                        impl_code=active_ref,
                        test_code=combined_tests,
                        test_filename=RLVR_EVAL_TEST_FILENAME,
                        scaffold_files=clean_scaf,
                        expected_test_count=None,
                        enforce_anticheat=True,
                        deny_warn=True,
                    )
            if (
                not pos_res.compile_passed
                or not pos_res.tests_passed
                or not pos_res.anticheat_passed
                or pos_res.reward != 1.0
                or pos_res.executed_outline_count < 2
            ):
                rej_list.append(
                    RejectedRlCandidate(
                        candidate_id=cid,
                        source_rel_path=hspec.source_rel_path,
                        reason="bugfix:positive_probe_failed",
                        details=(pos_res.stderr or "")[:240],
                    )
                )
                continue
            locked_cnt = pos_res.executed_outline_count

        spec_admitted = 0
        last_rej: RejectedRlCandidate | None = None
        for mut in candidate_queue:
            if spec_admitted >= max(1, max_bugfix_per_spec):
                break
            if (
                max_bugfix_tasks_per_candidate is not None
                and len(admitted) >= max_bugfix_tasks_per_candidate
            ):
                break
            rec, rej = build_bugfix_task_from_failed_candidate(
                hspec,
                mut.buggy_code,
                routing=validated,
                pool=pool,
                bridge=active_bridge,
                mutation_category=mut.mutation_kind,
                moonc_version=resolved_moonc,
                max_prompt_tokens=max_prompt_tokens,
                max_reference_chars=max_reference_chars,
                scaffold_override=active_scaffold,
                reference_override=active_ref,
                preverified_positive_result=pos_res,
                preverified_expected_test_count=locked_cnt,
            )
            if rec is not None:
                if rec.sha256 in seen_shas:
                    continue
                seen_shas.add(rec.sha256)
                admitted.append(rec)
                spec_admitted += 1
                if mut.num_bugs >= 2:
                    two_bug_admitted += 1
                base_cat = mut.mutation_kind
                category_counts[base_cat] = category_counts.get(base_cat, 0) + 1
                if out_task_mutations is not None:
                    out_task_mutations[rec.id] = mut.mutation_kind
            elif rej is not None:
                last_rej = rej

        if spec_admitted == 0 and last_rej is not None:
            rej_list.append(last_rej)

    return RlBuildBatchResult(tasks=tuple(admitted), rejected=tuple(rej_list))


def build_rlvr_tasks_for_candidate(
    routing: RoutedCandidateRecord | Mapping[str, Any],
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    moonc_version: str | None = None,
    max_tasks_per_candidate: int | None = None,
    single_fn_mode: bool = True,
    require_semantic_spec: bool = True,
    max_prompt_tokens: int = MAX_RLVR_PROMPT_TOKENS,
    max_reference_chars: int = MAX_RLVR_REFERENCE_CHARS,
    enable_multi_fn_fallback: bool = True,
    round_robin_by_file: bool = True,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    enable_bugfix_tasks: bool = False,
    max_bugfix_tasks_per_candidate: int = 0,
    enable_two_bug_composition: bool = True,
    out_bugfix_mutations: dict[str, str] | None = None,
) -> RlBuildBatchResult:
    """Build verified `RlvrTaskRecord`s from a single `rl_exclusive_cluster` candidate."""
    validated = validate_rl_exclusive_routing(routing)
    active_bridge = bridge or pool.bridge
    resolved_moonc = moonc_version or detect_moonc_version()
    effective_allowed_deps = (
        allowed_external_deps
        if allowed_external_deps is not None
        else getattr(pool, "effective_allowed_external_deps", None)
    )

    hollowed_specs, rejected = extract_hollowed_package_candidates(
        validated,
        files_or_dir,
        bridge=active_bridge,
        single_fn_mode=single_fn_mode,
        require_semantic_spec=require_semantic_spec,
        enable_multi_fn_fallback=enable_multi_fn_fallback,
        include_deferred_fallbacks=enable_multi_fn_fallback,
        max_reference_chars=max_reference_chars,
        allowed_external_deps=effective_allowed_deps,
    )

    admitted: list[RlvrTaskRecord] = []
    rej_list: list[RejectedRlCandidate] = list(rejected)
    cid = validated["candidate_id"]
    can_build_bugfix = enable_bugfix_tasks and validated["rl_subsplit"] == "rl_train"
    rescue_bugfix_entries: list[
        tuple[HollowedPackageSpec, dict[str, str], str, SnippetEvalResult, int]
    ] = []
    admitted_bugfix_entries: list[
        tuple[HollowedPackageSpec, dict[str, str], str, SnippetEvalResult, int]
    ] = []

    primary_specs = [sp for sp in hollowed_specs if not sp.is_fallback_multi_fn]
    fallback_specs = [sp for sp in hollowed_specs if sp.is_fallback_multi_fn]
    if round_robin_by_file:
        primary_specs = _order_specs_round_robin_by_file(primary_specs)
        fallback_specs = _order_specs_round_robin_by_file(fallback_specs)

    def _pkg_group_key(spec: HollowedPackageSpec) -> tuple[str, str, str]:
        base_rel = spec.source_rel_path.split("::", 1)[0]
        parent_rel = base_rel.rsplit("/", 1)[0] if "/" in base_rel else ""
        return (spec.module_name, spec.pkg_short_name, parent_rel)

    pkg_spec_counts: dict[tuple[str, str, str], int] = {}
    for sp in [*primary_specs, *fallback_specs]:
        pk = _pkg_group_key(sp)
        pkg_spec_counts[pk] = pkg_spec_counts.get(pk, 0) + 1

    preflight_checked_pkgs: set[tuple[str, str, str]] = set()
    preflight_failed_pkgs: dict[tuple[str, str, str], tuple[str, str]] = {}
    checked_pkg_impl_compile: set[tuple[str, str, str]] = set()
    failed_pkg_impl_compile: dict[tuple[str, str, str], str] = {}
    admitted_base_files: set[str] = set()

    def _probe_and_admit(hspec: HollowedPackageSpec) -> None:
        if max_reference_chars > 0 and len(hspec.reference_solution) > max_reference_chars:
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason="reference_solution_exceeds_max_chars",
                    details=f"{len(hspec.reference_solution)} > {max_reference_chars}",
                )
            )
            return

        pk = _pkg_group_key(hspec)
        # Upfront 1-shot package-level compilation preflight (`deny_warn=False`, zero test runs)
        # for multi-spec packages: eliminates N*positive_probe_failed on uncompilable packages.
        if (
            pkg_spec_counts.get(pk, 0) >= 2
            and pk not in preflight_checked_pkgs
            and hasattr(pool, "preflight_check_package")
        ):
            preflight_checked_pkgs.add(pk)
            pf_scaf = {
                k: v
                for k, v in hspec.scaffold_files.items()
                if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
            }
            pf_res = pool.preflight_check_package(
                task_id=f"{cid}:{pk[1]}:{pk[2]}",
                scaffold_files=pf_scaf,
                impl_code=hspec.reference_solution,
                deny_warn=False,
            )
            if not pf_res.compile_passed:
                pf_reason = (
                    pf_res.anticheat_violations[0]
                    if (not pf_res.anticheat_passed and pf_res.anticheat_violations)
                    else "pkg_preflight_compile_failed"
                )
                preflight_failed_pkgs[pk] = (pf_reason, (pf_res.stderr or "")[:240])

        if pk in preflight_failed_pkgs:
            pf_reason, pf_details = preflight_failed_pkgs[pk]
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason=pf_reason,
                    details=pf_details,
                )
            )
            return

        if pk in failed_pkg_impl_compile:
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason="positive_probe_failed",
                    details=failed_pkg_impl_compile[pk],
                )
            )
            return

        active_scaffold = dict(hspec.scaffold_files)
        active_ref = hspec.reference_solution
        probe_tid = f"{cid}:{hspec.source_rel_path}"
        target_fn_arg = hspec.target_fn_name or None
        target_fns_arg = hspec.target_fn_names if len(hspec.target_fn_names) >= 2 else None
        probe_report = run_two_sided_oracle_probes(
            pool,
            task_id=probe_tid,
            reference_solution=active_ref,
            public_tests=hspec.public_tests,
            hidden_tests=hspec.hidden_tests,
            scaffold_files=active_scaffold,
            expected_test_count=None,
            bridge=active_bridge,
            target_fn_name=target_fn_arg,
            target_fn_names=target_fns_arg,
            require_hidden_negative_probes=True,
        )
        if (
            not probe_report.passed
            and probe_report.positive_result is not None
            and not probe_report.positive_result.compile_passed
            and probe_report.positive_result.stderr
        ):
            pruned_scaf = _prune_unused_imports_from_scaffold(
                active_scaffold,
                probe_report.positive_result.stderr,
            )
            if pruned_scaf is not None:
                active_scaffold = pruned_scaf
                probe_report = run_two_sided_oracle_probes(
                    pool,
                    task_id=f"{probe_tid}:pruned_imp",
                    reference_solution=active_ref,
                    public_tests=hspec.public_tests,
                    hidden_tests=hspec.hidden_tests,
                    scaffold_files=active_scaffold,
                    expected_test_count=None,
                    bridge=active_bridge,
                    target_fn_name=target_fn_arg,
                    target_fn_names=target_fns_arg,
                    require_hidden_negative_probes=True,
                )

        # Auto-prune unused private helpers in `scaffold_files` exposed by `--deny-warn` on stubs
        for prune_round in range(3):
            if probe_report.passed or probe_report.rejection_reason != "private_helper_unused_warn_conflict":
                break
            conflict_stderr = ""
            for cand_res in (
                probe_report.zero_probe_result,
                probe_report.secondary_probe_result,
                probe_report.hidden_zero_probe_result,
                probe_report.hidden_secondary_probe_result,
            ):
                if cand_res and cand_res.stderr and _find_scaffold_unused_private_warnings(
                    cand_res.stderr, active_scaffold
                ):
                    conflict_stderr = cand_res.stderr
                    break
            if not conflict_stderr:
                for cand_res in (
                    probe_report.zero_probe_result,
                    probe_report.secondary_probe_result,
                    probe_report.hidden_zero_probe_result,
                    probe_report.hidden_secondary_probe_result,
                ):
                    if cand_res and cand_res.stderr:
                        conflict_stderr = cand_res.stderr
                        break
            pruned_pair = _prune_unused_private_helpers_from_scaffold(
                active_scaffold,
                active_ref,
                conflict_stderr,
                bridge=active_bridge,
            )
            if pruned_pair is None:
                break
            active_scaffold, active_ref = pruned_pair
            probe_report = run_two_sided_oracle_probes(
                pool,
                task_id=f"{probe_tid}:pruned_priv_{prune_round}",
                reference_solution=active_ref,
                public_tests=hspec.public_tests,
                hidden_tests=hspec.hidden_tests,
                scaffold_files=active_scaffold,
                expected_test_count=None,
                bridge=active_bridge,
                target_fn_name=target_fn_arg,
                target_fn_names=target_fns_arg,
                require_hidden_negative_probes=True,
            )

        if not probe_report.passed:
            # Bonus rescue queue: specs that passed positive_probe cleanly but were blocked only
            # by constant-stub unverifiability / weak constant-stub checks can be rescued as
            # Bug-Fix RLVR tasks on `rl_train` (Redline 2).
            if (
                can_build_bugfix
                and probe_report.rejection_reason in _CONSTANT_STUB_RESCUE_REASONS
                and probe_report.positive_result is not None
                and probe_report.positive_result.compile_passed
                and probe_report.positive_result.tests_passed
                and probe_report.positive_result.anticheat_passed
                and probe_report.positive_result.reward == 1.0
                and probe_report.expected_test_count >= 2
            ):
                rescue_bugfix_entries.append(
                    (
                        hspec,
                        dict(active_scaffold),
                        active_ref,
                        probe_report.positive_result,
                        probe_report.expected_test_count,
                    )
                )

            stderr_detail = ""
            if probe_report.positive_result and probe_report.positive_result.stderr:
                stderr_detail = probe_report.positive_result.stderr[:240]
            elif probe_report.zero_probe_result and probe_report.zero_probe_result.stderr:
                stderr_detail = probe_report.zero_probe_result.stderr[:240]
            elif probe_report.hidden_zero_probe_result and probe_report.hidden_zero_probe_result.stderr:
                stderr_detail = probe_report.hidden_zero_probe_result.stderr[:240]
            elif probe_report.hidden_secondary_probe_result and probe_report.hidden_secondary_probe_result.stderr:
                stderr_detail = probe_report.hidden_secondary_probe_result.stderr[:240]

            # Fast-fail remaining sibling targets in a multi-file package if the unhollowed
            # package implementation itself fails `moon check --deny-warn` (avoids N*compile_timeout).
            if (
                pkg_spec_counts.get(pk, 0) >= 2
                and pk not in checked_pkg_impl_compile
                and probe_report.positive_result is not None
                and not probe_report.positive_result.compile_passed
            ):
                checked_pkg_impl_compile.add(pk)
                clean_scaf = {
                    k: v
                    for k, v in active_scaffold.items()
                    if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
                }
                pkg_base_res = pool.verify_submission(
                    task_id=f"{cid}:{pk[1]}:pkg_impl_baseline",
                    impl_code=active_ref,
                    test_code='test "pkg_impl_baseline_noop" { () }\n',
                    test_filename=RLVR_EVAL_TEST_FILENAME,
                    scaffold_files=clean_scaf,
                    expected_test_count=None,
                    enforce_anticheat=False,
                    deny_warn=True,
                )
                if not pkg_base_res.compile_passed:
                    failed_pkg_impl_compile[pk] = (pkg_base_res.stderr or stderr_detail)[:240]

            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason=probe_report.rejection_reason,
                    details=stderr_detail,
                )
            )
            return

        if max_reference_chars > 0 and len(active_ref) > max_reference_chars:
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason="reference_solution_exceeds_max_chars",
                    details=f"{len(active_ref)} > {max_reference_chars}",
                )
            )
            return

        try:
            prompt_msgs = build_rlvr_prompt_messages(
                module_name=hspec.module_name,
                pkg_short_name=hspec.pkg_short_name,
                target_file=hspec.target_file,
                hollowed_stub=hspec.hollowed_stub,
                public_tests=hspec.public_tests,
                hidden_tests=hspec.hidden_tests,
                reference_solution=active_ref,
                scaffold_files=active_scaffold,
                bridge=active_bridge,
                max_prompt_tokens=max_prompt_tokens if max_prompt_tokens > 0 else None,
            )
        except ValueError as exc:
            err_msg = str(exc)
            if "max_prompt_tokens" in err_msg:
                rej_list.append(
                    RejectedRlCandidate(
                        candidate_id=cid,
                        source_rel_path=hspec.source_rel_path,
                        reason="prompt_exceeds_max_tokens",
                        details=err_msg[:240],
                    )
                )
                return
            raise

        payload_bytes = (
            f"{validated['repo_cluster_id']}\0{hspec.target_file}\0"
            f"{active_ref}\0{hspec.public_tests}\0{hspec.hidden_tests}"
        ).encode("utf-8")
        digest = sha256_bytes(payload_bytes)
        record_id = _make_deterministic_task_id(cid, hspec.source_rel_path, digest)
        scaffold_copy = dict(active_scaffold)

        rec = RlvrTaskRecord(
            id=record_id,
            repo_cluster_id=validated["repo_cluster_id"],
            assigned_stage="rl",
            source_repo=validated["source_repo"],
            source_version_or_sha=validated["source_version_or_sha"],
            spdx_license=validated["spdx_license"],
            moonc_version=resolved_moonc,
            quality_tier=validated["quality_tier"],
            sha256=digest,
            data_source=RLVR_DATA_SOURCE,
            rl_subsplit=validated["rl_subsplit"],
            prompt=prompt_msgs,
            reward_model={
                "style": "rule",
                "ground_truth": {
                    "task_id": record_id,
                    "target_file": hspec.target_file,
                    "expected_test_count": probe_report.expected_test_count,
                    "public_tests": hspec.public_tests,
                    "hidden_tests": hspec.hidden_tests,
                    "scaffold_files": dict(scaffold_copy),
                },
            },
            scaffold_files=scaffold_copy,
            target_file=hspec.target_file,
            public_tests=hspec.public_tests,
            hidden_tests=hspec.hidden_tests,
            expected_test_count=probe_report.expected_test_count,
            reference_solution=active_ref,
        )
        rec.validate()
        admitted.append(rec)
        admitted_base_files.add(hspec.source_rel_path.split("::", 1)[0])
        if can_build_bugfix and probe_report.positive_result is not None:
            admitted_bugfix_entries.append(
                (
                    hspec,
                    dict(active_scaffold),
                    active_ref,
                    probe_report.positive_result,
                    probe_report.expected_test_count,
                )
            )

    # Pass 1: Single-symbol primary specs (round-robin across files for maximum diversity)
    for hspec in primary_specs:
        if max_tasks_per_candidate is not None and len(admitted) >= max_tasks_per_candidate:
            break
        _probe_and_admit(hspec)

    # Pass 2: Controlled cohesive multi-fn fallback ONLY for files that yielded 0 single-fn tasks
    if enable_multi_fn_fallback and fallback_specs:
        for fb_spec in fallback_specs:
            if max_tasks_per_candidate is not None and len(admitted) >= max_tasks_per_candidate:
                break
            fb_base = fb_spec.source_rel_path.split("::", 1)[0]
            if fb_base in admitted_base_files:
                continue
            _probe_and_admit(fb_spec)

    # Pass 3 (optional, strictly `rl_train` only): Bug-Fix RLVR generation prioritizing
    # constant-stub rescued specs first, then already-verified admitted specs.
    if can_build_bugfix and active_bridge is not None:
        combined_bf_entries = [*rescue_bugfix_entries, *admitted_bugfix_entries]
        if combined_bf_entries:
            bf_cap = (
                max_bugfix_tasks_per_candidate
                if max_bugfix_tasks_per_candidate > 0
                else (max_tasks_per_candidate if max_tasks_per_candidate is not None else 3)
            )
            bf_res = build_rlvr_bugfix_tasks_for_candidate(
                validated,
                None,
                pool=pool,
                bridge=active_bridge,
                moonc_version=resolved_moonc,
                max_bugfix_tasks_per_candidate=bf_cap,
                enable_two_bug_composition=enable_two_bug_composition,
                max_prompt_tokens=max_prompt_tokens,
                max_reference_chars=max_reference_chars,
                allowed_external_deps=effective_allowed_deps,
                preverified_entries=combined_bf_entries,
                out_task_mutations=out_bugfix_mutations,
            )
            existing_shas = {t.sha256 for t in admitted}
            existing_ids = {t.id for t in admitted}
            for bf_task in bf_res.tasks:
                if bf_task.sha256 not in existing_shas and bf_task.id not in existing_ids:
                    existing_shas.add(bf_task.sha256)
                    existing_ids.add(bf_task.id)
                    admitted.append(bf_task)
            rej_list.extend(bf_res.rejected)

    return RlBuildBatchResult(tasks=tuple(admitted), rejected=tuple(rej_list))


def build_rlvr_dataset(
    candidates: Sequence[
        tuple[
            RoutedCandidateRecord | Mapping[str, Any],
            Mapping[str, str] | Sequence[CandidateFileInput] | Path,
        ]
    ],
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    moonc_version: str | None = None,
    max_tasks_per_candidate: int | None = None,
    parquet_output_path: Path | None = None,
    single_fn_mode: bool = True,
    require_semantic_spec: bool = True,
    max_prompt_tokens: int = MAX_RLVR_PROMPT_TOKENS,
    max_reference_chars: int = MAX_RLVR_REFERENCE_CHARS,
    enable_multi_fn_fallback: bool = True,
    round_robin_by_file: bool = True,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    enable_bugfix_tasks: bool = False,
    max_bugfix_tasks_per_candidate: int = 0,
    enable_two_bug_composition: bool = True,
    out_bugfix_mutations: dict[str, str] | None = None,
) -> RlBuildBatchResult:
    """Build Stage 5A RLVR dataset across a sequence of `(routing_record, package_files)` pairs."""
    # Pre-validate ALL routing records upfront so any isolation breach fails fast
    for routing, _ in candidates:
        validate_rl_exclusive_routing(routing)

    resolved_moonc = moonc_version or detect_moonc_version()
    all_tasks: list[RlvrTaskRecord] = []
    all_rejected: list[RejectedRlCandidate] = []
    seen_ids: set[str] = set()
    seen_shas: set[str] = set()

    for routing, files_or_dir in candidates:
        sub_res = build_rlvr_tasks_for_candidate(
            routing,
            files_or_dir,
            pool=pool,
            bridge=bridge,
            moonc_version=resolved_moonc,
            max_tasks_per_candidate=max_tasks_per_candidate,
            single_fn_mode=single_fn_mode,
            require_semantic_spec=require_semantic_spec,
            max_prompt_tokens=max_prompt_tokens,
            max_reference_chars=max_reference_chars,
            enable_multi_fn_fallback=enable_multi_fn_fallback,
            round_robin_by_file=round_robin_by_file,
            allowed_external_deps=allowed_external_deps,
            enable_bugfix_tasks=enable_bugfix_tasks,
            max_bugfix_tasks_per_candidate=max_bugfix_tasks_per_candidate,
            enable_two_bug_composition=enable_two_bug_composition,
            out_bugfix_mutations=out_bugfix_mutations,
        )
        for task in sub_res.tasks:
            if task.id not in seen_ids and task.sha256 not in seen_shas:
                seen_ids.add(task.id)
                seen_shas.add(task.sha256)
                all_tasks.append(task)
        all_rejected.extend(sub_res.rejected)

    batch = RlBuildBatchResult(tasks=tuple(all_tasks), rejected=tuple(all_rejected))
    if parquet_output_path is not None:
        write_rlvr_parquet(batch.tasks, parquet_output_path)
    return batch


def write_rlvr_parquet(tasks: Sequence[RlvrTaskRecord], output_path: Path) -> Path:
    """Persist verified `RlvrTaskRecord`s as a Zstd-compressed Parquet file."""
    out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    batch = RlBuildBatchResult(tasks=tuple(tasks), rejected=())
    table = batch.to_arrow_table()
    pq.write_table(table, out, compression="zstd")
    return out
