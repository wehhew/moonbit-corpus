"""Shared MoonBit 1.0 RC3/GA language tables and deterministic source syntax upgrader.

Provides:
  1. Single-source-of-truth MoonBit 1.0 keyword, multi-character operator, builtin type,
     and legacy assertion macro tables (synced with `moonbitlang/lexer@0.4.6` and
     `moonbitlang/parser@0.4.11`).
  2. Comment-, string-, `#|`/`$|` multiline-literal-, and char-literal-safe deterministic
     1.0 syntax upgrade rules shared across `rl_builder.py`, `cpt_builder.py` Tier 2, and
     `SafeSyntaxMigrator` (`migrator.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import re


# Complete MoonBit 1.0 RC3/GA keyword set (existing + 16 1.0 keywords + proof/import keywords)
MOONBIT_1_0_KEYWORDS: frozenset[str] = frozenset(
    {
        "fn",
        "pub",
        "priv",
        "readonly",
        "let",
        "var",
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
        "throw",
        "suberror",
        "try",
        "catch",
        "defer",
        "errdefer",
        "struct",
        "enum",
        "enumview",
        "extenum",
        "type",
        "typealias",
        "trait",
        "traitalias",
        "impl",
        "extend",
        "with",
        "using",
        "import",
        "package",
        "declare",
        "async",
        "nocancel",
        "nobreak",
        "test",
        "extern",
        "derive",
        "as",
        "and",
        "letrec",
        "where",
        "lexmatch",
        "lexscan",
        "proof_assert",
        "proof_let",
        "true",
        "false",
    }
)

# Strictly ordered longest-prefix-first so `..<=` is matched before `..<` and `..`,
# and `>=..` is matched before `>=`.
MOONBIT_1_0_MULTI_CHAR_OPS: tuple[str, ...] = (
    "..<=",
    ">=..",
    "..=",
    "..<",
    "...",
    ">..",
    "->",
    "=>",
    "|>",
    "<|",
    "<+",
    "<?",
    "=~",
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

# Complete MoonBit 1.0 explicit bit-width numeric types, core stdlib types, and core traits.
MOONBIT_1_0_BUILTIN_TYPES: frozenset[str] = frozenset(
    {
        "Int",
        "Int8",
        "Int16",
        "Int32",
        "Int64",
        "UInt",
        "UInt8",
        "UInt16",
        "UInt32",
        "UInt64",
        "Float",
        "Float32",
        "Float64",
        "Double",
        "Bool",
        "Char",
        "Unit",
        "Byte",
        "Bytes",
        "BigInt",
        "String",
        "StringView",
        "BytesView",
        "StringBuilder",
        "Array",
        "ArrayView",
        "MutArrayView",
        "FixedArray",
        "ReadOnlyArray",
        "Map",
        "Set",
        "Iter",
        "Iter2",
        "Option",
        "Result",
        "Error",
        "Json",
        "Ref",
        "Debug",
        "Show",
        "Eq",
        "Compare",
        "Hash",
        "Default",
        "ToJson",
        "FromJson",
        "Logger",
        "Some",
        "None",
        "Ok",
        "Err",
        "Self",
    }
)

MOONBIT_LEGACY_ASSERTION_MACROS: frozenset[str] = frozenset(
    {
        "assert_eq",
        "assert_not_eq",
        "assert_ne",
        "assert_true",
        "assert_false",
        "inspect",
        "json_inspect",
        "debug_inspect",
        "fail",
    }
)

_TOP_TYPE_DECL_START_RE = re.compile(
    r"(?m)^([ \t]*)(?:pub(?:\([^)\n]*\))?[ \t]+|priv[ \t]+)?(?:struct|enum|suberror|type)\b"
)

_LEGACY_ASSERT_BANG_RE = re.compile(
    r"\b(assert_eq|assert_not_eq|assert_ne|assert_true|assert_false|inspect|json_inspect|debug_inspect|fail)![ \t]*\("
)

_BYTES_NEW_CALL_RE = re.compile(r"(?<!\.)\bBytes::new[ \t]*\(")


@dataclass(frozen=True)
class SyntaxUpgradeResult:
    """Result of deterministic MoonBit pre-1.0 -> 1.0 source upgrading."""

    upgraded_source: str
    changed: bool
    applied_rules: tuple[str, ...] = ()
    replaced_macros: tuple[str, ...] = ()
    upgraded_derive_show: bool = False


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _scan_double_quoted_string_end(text: str, start_idx: int) -> int:
    """Return index immediately after closing `"` starting at `start_idx` (which points to `"`).

    Handles `\\` escapes and MoonBit `\\{ ... }` interpolations containing nested strings/braces.
    """
    n = len(text)
    i = start_idx + 1
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            if text[i + 1] == "{":
                i += 2
                depth = 1
                while i < n and depth > 0:
                    c = text[i]
                    if c == "/" and i + 1 < n and text[i + 1] == "/":
                        nl = text.find("\n", i + 2)
                        i = n if nl == -1 else nl + 1
                        continue
                    if c == "/" and i + 1 < n and text[i + 1] == "*":
                        end_c = text.find("*/", i + 2)
                        i = n if end_c == -1 else end_c + 2
                        continue
                    if c == '"':
                        i = _scan_double_quoted_string_end(text, i)
                        continue
                    if c == "'":
                        i = _scan_char_literal_end(text, i)
                        continue
                    if c == "{":
                        depth += 1
                    elif c == "}":
                        depth -= 1
                    i += 1
                continue
            i += 2
            continue
        if ch == '"':
            return i + 1
        if ch == "\n":
            return i
        i += 1
    return n


def _scan_char_literal_end(text: str, start_idx: int) -> int:
    """Return index immediately after closing `'` starting at `start_idx` (which points to `'`)."""
    n = len(text)
    i = start_idx + 1
    while i < n and text[i] != "\n":
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text[i] == "'":
            return i + 1
        i += 1
    return min(start_idx + 1, n)


def _mask_non_code_segments(source: str) -> tuple[str, list[str], str]:
    """Replace comments, strings, `#|`/`$|` multiline strings, and char literals with unique
    placeholders while preserving exact newline structure for line-anchored transforms.
    """
    sentinel = "\ue000MBPH"
    while sentinel in source:
        sentinel += "_"

    saved: list[str] = []
    out: list[str] = []
    n = len(source)
    i = 0

    def _emit_placeholder(raw_seg: str) -> None:
        idx = len(saved)
        saved.append(raw_seg)
        out.append(f"{sentinel}{idx}\ue001")

    while i < n:
        ch = source[i]
        # Line comments (`//`, `///`, `///|`) and multiline `#|` / `$|` strings (stop before `\n`)
        if (ch == "/" and i + 1 < n and source[i + 1] == "/") or (
            ch in ("#", "$") and i + 1 < n and source[i + 1] == "|"
        ):
            nl = source.find("\n", i + 2)
            end = n if nl == -1 else nl
            _emit_placeholder(source[i:end])
            i = end
            continue

        # Block comments `/* ... */`
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            end_c = source.find("*/", i + 2)
            end = n if end_c == -1 else end_c + 2
            _emit_placeholder(source[i:end])
            i = end
            continue

        # Byte-prefixed string/char literals `b"..."` / `b'...'`
        if ch == "b" and i + 1 < n and source[i + 1] in ('"', "'"):
            if source[i + 1] == '"':
                end = _scan_double_quoted_string_end(source, i + 1)
            else:
                end = _scan_char_literal_end(source, i + 1)
            _emit_placeholder(source[i:end])
            i = end
            continue

        # Double-quoted string literal
        if ch == '"':
            end = _scan_double_quoted_string_end(source, i)
            _emit_placeholder(source[i:end])
            i = end
            continue

        # Char literal
        if ch == "'":
            end = _scan_char_literal_end(source, i)
            if end > i + 1:
                _emit_placeholder(source[i:end])
                i = end
                continue

        out.append(ch)
        i += 1

    return "".join(out), saved, sentinel


def _unmask_non_code_segments(masked: str, saved: list[str], sentinel: str) -> str:
    if not saved:
        return masked
    pat = re.compile(re.escape(sentinel) + r"(\d+)\ue001")
    return pat.sub(lambda m: saved[int(m.group(1))], masked)


def _find_matching_brace_masked(text: str, open_idx: int) -> int:
    """Locate matching `}` for `text[open_idx] == '{'` on already-masked code."""
    depth = 0
    n = len(text)
    for i in range(open_idx, n):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def normalize_derive_trait_list(
    raw_traits: str,
    *,
    upgrade_show_to_debug: bool = True,
) -> str:
    """Normalize a MoonBit `derive(...)` trait list (optionally upgrading `Show` -> `Debug`
    without duplicating `Debug` / `@debug.Debug`).
    """
    traits = [t.strip() for t in raw_traits.split(",") if t.strip()]
    has_explicit_debug = any(t in ("Debug", "@debug.Debug") for t in traits)
    out: list[str] = []
    for tr in traits:
        if upgrade_show_to_debug and tr == "Show":
            mapped = "Debug"
            if has_explicit_debug:
                continue
        else:
            mapped = tr
        if mapped not in out:
            out.append(mapped)
    return ", ".join(out)


def _rewrite_bytes_new_calls_masked(masked: str) -> tuple[str, bool]:
    """Upgrade single-argument `Bytes::new(len)` -> `Bytes::make(len, b'\\x00')` on masked code."""
    pieces: list[str] = []
    cursor = 0
    changed = False
    n = len(masked)

    for m in _BYTES_NEW_CALL_RE.finditer(masked):
        if m.start() < cursor:
            continue
        open_p = m.end() - 1
        p_dep = 0
        b_dep = 0
        c_dep = 0
        close_p = -1
        has_top_comma = False
        for i in range(open_p, n):
            ch = masked[i]
            if ch == "(":
                p_dep += 1
            elif ch == ")":
                p_dep -= 1
                if p_dep == 0:
                    close_p = i
                    break
            elif ch == "[":
                b_dep += 1
            elif ch == "]" and b_dep > 0:
                b_dep -= 1
            elif ch == "{":
                c_dep += 1
            elif ch == "}" and c_dep > 0:
                c_dep -= 1
            elif ch == "," and p_dep == 1 and b_dep == 0 and c_dep == 0:
                has_top_comma = True
        if close_p == -1 or has_top_comma:
            continue
        arg = masked[open_p + 1 : close_p].strip()
        if not arg:
            continue
        pieces.append(masked[cursor : m.start()])
        pieces.append(f"Bytes::make({arg}, b'\\x00')")
        cursor = close_p + 1
        changed = True

    if not changed:
        return masked, False
    pieces.append(masked[cursor:])
    return "".join(pieces), True


def upgrade_mbt_source_with_report(
    source: str,
    *,
    upgrade_derive_show: bool = True,
    upgrade_legacy_assertions: bool = True,
) -> SyntaxUpgradeResult:
    """Apply deterministic MoonBit pre-1.0 -> 1.0 syntax upgrades safely outside comments/strings:

    1. Trailing `} derive(...)` and single-line `type/struct/enum/suberror ... derive(...)` ->
       prefix `#derive(...)` (`[0027]`).
    2. Optional `Show` -> `Debug` inside `#derive(...)` / `derive(...)` (`[0027]`, deduplicated
       when `Debug` or `@debug.Debug` is already present).
    3. Deprecated MoonBit 1.0 stdlib constructors (`[0020]`):
       - `Array::new()` -> `Array(capacity=0)`
       - `Array::new(capacity=...)` / `Array::new(size_hint=...)` -> `Array(capacity=...)`
       - `StringBuilder::new(size_hint=...)` / `StringBuilder(size_hint=...)` ->
         `StringBuilder(capacity=...)`
       - `StringBuilder::new(...)` -> `StringBuilder(...)`
       - `Map::new()` -> `Map([])`, `Map::new(capacity=...)` -> `Map([], capacity=...)`
       - `HashMap::new(...)` -> `HashMap([], ...)` (preserving `@hashmap.` if present)
       - `HashSet::new(...)` -> `HashSet([], ...)` (preserving `@hashset.` if present)
       - `Set::new(...)` -> `Set([], ...)` (preserving `@set.` if present)
       - `Bytes::new(len)` -> `Bytes::make(len, b'\\x00')`
    4. Optional legacy assertion bang macros (`assert_eq!`, `assert_not_eq!`, `assert_ne!`,
       `assert_true!`, `assert_false!`, `inspect!`, `json_inspect!`, `debug_inspect!`, `fail!`).
    """
    norm = _normalize_lf(source)
    masked, saved, sentinel = _mask_non_code_segments(norm)
    ph_tail_re = re.escape(sentinel) + r"\d+\ue001"

    applied: list[str] = []
    replaced_macros: list[str] = []
    upgraded_derive_show = False

    def _record(rule: str) -> None:
        if rule not in applied:
            applied.append(rule)

    # 1. Upgrade `Show` -> `Debug` inside any `#derive(...)` or `derive(...)` clause
    if upgrade_derive_show and "derive" in masked:
        def _sub_derive_show(m: re.Match[str]) -> str:
            nonlocal upgraded_derive_show
            raw_list = m.group(2)
            if not re.fullmatch(r"[A-Za-z0-9_@.,:\s]+", raw_list):
                return m.group(0)
            norm_list = normalize_derive_trait_list(raw_list, upgrade_show_to_debug=True)
            if norm_list != normalize_derive_trait_list(raw_list, upgrade_show_to_debug=False):
                upgraded_derive_show = True
                _record("derive_show_to_debug")
                return f"{m.group(1)}({norm_list})"
            return m.group(0)

        masked = re.sub(
            r"(#?\bderive[ \t]*)\(([^()]*)\)",
            _sub_derive_show,
            masked,
        )

    # 2. Rewrite trailing `} derive(...)` / single-line `... derive(...)` on top-level type decls
    if "derive" in masked:
        pieces: list[str] = []
        cursor = 0
        n = len(masked)
        trailing_derive_re = re.compile(
            rf"([ \t]*derive[ \t]*\(([^()]*)\))((?:[ \t]*(?:{ph_tail_re})|[ \t])*)(?=\n|$)"
        )
        single_line_split_re = re.compile(
            rf"^(?P<code>.*?)(?P<trailing>(?:[ \t]*(?:{ph_tail_re}))*[ \t]*)$"
        )
        for m in _TOP_TYPE_DECL_START_RE.finditer(masked):
            if m.start() < cursor:
                continue
            line_start = m.start()
            indent = m.group(1)
            decl_nl = masked.find("\n", line_start)
            if decl_nl == -1:
                decl_nl = n

            header_slice = masked[m.end() : decl_nl]
            rel_brace = header_slice.find("{")
            if rel_brace != -1:
                open_b = m.end() + rel_brace
                close_b = _find_matching_brace_masked(masked, open_b)
                if close_b != -1:
                    m_tr = trailing_derive_re.match(masked, close_b + 1)
                    if m_tr:
                        raw_tr = m_tr.group(2)
                        norm_tr = normalize_derive_trait_list(
                            raw_tr,
                            upgrade_show_to_debug=upgrade_derive_show,
                        )
                        if upgrade_derive_show and norm_tr != normalize_derive_trait_list(
                            raw_tr, upgrade_show_to_debug=False
                        ):
                            upgraded_derive_show = True
                        trailing_comment = m_tr.group(3)
                        pieces.append(masked[cursor:line_start])
                        pieces.append(
                            f"{indent}#derive({norm_tr})\n{masked[line_start : close_b + 1]}{trailing_comment}"
                        )
                        cursor = m_tr.end()
                        _record("trailing_derive_to_attr")
                        continue
            else:
                decl_line = masked[line_start:decl_nl]
                m_split = single_line_split_re.match(decl_line)
                code_part = m_split.group("code") if m_split else decl_line
                trailing_part = m_split.group("trailing") if m_split else ""
                m_sl = re.search(r"[ \t]+derive[ \t]*\(([^()\n]*)\)[ \t]*$", code_part)
                if m_sl:
                    raw_tr = m_sl.group(1)
                    norm_tr = normalize_derive_trait_list(
                        raw_tr,
                        upgrade_show_to_debug=upgrade_derive_show,
                    )
                    if upgrade_derive_show and norm_tr != normalize_derive_trait_list(
                        raw_tr, upgrade_show_to_debug=False
                    ):
                        upgraded_derive_show = True
                    clean_decl = code_part[: m_sl.start()].rstrip()
                    if trailing_part.strip():
                        clean_decl = f"{clean_decl}  {trailing_part.strip()}"
                    pieces.append(masked[cursor:line_start])
                    pieces.append(f"{indent}#derive({norm_tr})\n{clean_decl}")
                    cursor = decl_nl
                    _record("trailing_derive_to_attr")
                    continue

        if cursor > 0:
            pieces.append(masked[cursor:])
            masked = "".join(pieces)

    # 3. Upgrade deprecated 1.0 stdlib constructors
    ctor_rules: tuple[tuple[str, str, str], ...] = (
        ("array_new", r"(?<!\.)\bArray::new[ \t]*\([ \t]*\)", "Array(capacity=0)"),
        (
            "array_new",
            r"(?<!\.)\bArray::new[ \t]*\(\s*(?:capacity|size_hint)[ \t]*=",
            "Array(capacity=",
        ),
        (
            "string_builder_new",
            r"(?<!\.)\bStringBuilder::new[ \t]*\(\s*size_hint[ \t]*=",
            "StringBuilder(capacity=",
        ),
        (
            "string_builder_new",
            r"(?<!\.)\bStringBuilder::new[ \t]*\(",
            "StringBuilder(",
        ),
        (
            "string_builder_size_hint",
            r"(?<!\.)\bStringBuilder[ \t]*\(\s*size_hint[ \t]*=",
            "StringBuilder(capacity=",
        ),
        ("map_new", r"(?<!\.)\bMap::new[ \t]*\([ \t]*\)", "Map([])"),
        (
            "map_new",
            r"(?<!\.)\bMap::new[ \t]*\(\s*capacity[ \t]*=",
            "Map([], capacity=",
        ),
        (
            "hashmap_new",
            r"(?:(?<!\.)|(?<=@hashmap\.))\bHashMap::new[ \t]*\([ \t]*\)",
            "HashMap([])",
        ),
        (
            "hashmap_new",
            r"(?:(?<!\.)|(?<=@hashmap\.))\bHashMap::new[ \t]*\(\s*capacity[ \t]*=",
            "HashMap([], capacity=",
        ),
        (
            "hashset_new",
            r"(?:(?<!\.)|(?<=@hashset\.))\bHashSet::new[ \t]*\([ \t]*\)",
            "HashSet([])",
        ),
        (
            "hashset_new",
            r"(?:(?<!\.)|(?<=@hashset\.))\bHashSet::new[ \t]*\(\s*capacity[ \t]*=",
            "HashSet([], capacity=",
        ),
        (
            "set_new",
            r"(?:(?<!\.)|(?<=@set\.))\bSet::new[ \t]*\([ \t]*\)",
            "Set([])",
        ),
        (
            "set_new",
            r"(?:(?<!\.)|(?<=@set\.))\bSet::new[ \t]*\(\s*capacity[ \t]*=",
            "Set([], capacity=",
        ),
    )
    for rule_name, pattern, repl in ctor_rules:
        updated, cnt = re.subn(pattern, repl, masked)
        if cnt > 0:
            masked = updated
            _record(rule_name)

    if "Bytes::new" in masked:
        masked, bytes_changed = _rewrite_bytes_new_calls_masked(masked)
        if bytes_changed:
            _record("bytes_new")

    # 4. Optional legacy assertion bang macros (`assert_eq!`, `assert_not_eq!`, `inspect!`, etc.)
    if upgrade_legacy_assertions and "!" in masked:
        def _sub_assert(m: re.Match[str]) -> str:
            name = m.group(1)
            replaced_macros.append(name)
            _record("legacy_assertion_bang")
            return f"{name}("

        masked = _LEGACY_ASSERT_BANG_RE.sub(_sub_assert, masked)

    restored = _unmask_non_code_segments(masked, saved, sentinel)
    return SyntaxUpgradeResult(
        upgraded_source=restored,
        changed=(restored != norm),
        applied_rules=tuple(applied),
        replaced_macros=tuple(replaced_macros),
        upgraded_derive_show=upgraded_derive_show,
    )


def upgrade_mbt_source_for_1_0(
    source: str,
    *,
    upgrade_derive_show: bool = True,
    upgrade_legacy_assertions: bool = True,
) -> str:
    """Return deterministically upgraded MoonBit 1.0 source text (comment/string safe)."""
    return upgrade_mbt_source_with_report(
        source,
        upgrade_derive_show=upgrade_derive_show,
        upgrade_legacy_assertions=upgrade_legacy_assertions,
    ).upgraded_source


__all__ = [
    "MOONBIT_1_0_BUILTIN_TYPES",
    "MOONBIT_1_0_KEYWORDS",
    "MOONBIT_1_0_MULTI_CHAR_OPS",
    "MOONBIT_LEGACY_ASSERTION_MACROS",
    "SyntaxUpgradeResult",
    "normalize_derive_trait_list",
    "upgrade_mbt_source_for_1_0",
    "upgrade_mbt_source_with_report",
]
