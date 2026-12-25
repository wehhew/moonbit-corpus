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
    upgraded_constructors: bool = False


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
        if (
            ch == "b"
            and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_"))
            and i + 1 < n
            and source[i + 1] in ('"', "'")
        ):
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


def _find_matching_delim_masked(
    text: str,
    open_idx: int,
    open_ch: str,
    close_ch: str,
) -> int:
    """Locate matching closing delimiter for `text[open_idx] == open_ch` on masked code."""
    depth = 0
    n = len(text)
    for i in range(open_idx, n):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


_LOCAL_TYPE_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+|priv[ \t]+|extern[ \t]+|declare[ \t]+)*"
    r"(?:struct|enum|enumview(?:[ \t]*\[[^\]\n]*\])?|extenum|suberror|type|typealias|trait|traitalias)"
    r"[ \t]+([A-Z][A-Za-z0-9_]*)\b"
)

_UPPER_IDENT_RE = re.compile(r"([A-Z][A-Za-z0-9_]*)\b")
_ALIAS_AS_TARGET_RE = re.compile(r"\bas[ \t]+([A-Z][A-Za-z0-9_]*)\b")


def _find_locally_declared_types_masked(
    masked: str,
    ph_re: re.Pattern[str] | None = None,
) -> set[str]:
    """Return top-level type/trait names declared in `masked` (to avoid rewriting shadowed user types).

    Handles `struct`, `enum`, `enumview` (including generic `enumview[T] Name` with type params
    before the name and multiline `[...]`), `extenum` (local `extenum Set` / `extenum Set += { ... }`
    without blocking foreign `extenum @pkg.Set += { ... }`), `suberror`, `type`, `trait`,
    `typealias`/`traitalias` (both `Alias = Target` and pre-1.0 `Target as Alias`), and masked
    comment placeholders before or between declaration keywords.
    """
    ws_ph = rf"(?:[ \t]|{ph_re.pattern})" if ph_re is not None else r"[ \t]"
    decl_prefix_re = re.compile(
        rf"(?m)^{ws_ph}*"
        rf"(?:(?:pub(?:\([^)\n]*\))?|priv|extern|declare){ws_ph}+)*"
        r"(?P<kw>struct|enum|enumview|extenum|suberror|type|typealias|trait|traitalias)\b"
    )
    names: set[str] = set()
    n = len(masked)

    def _skip_fwd(pos: int, *, allow_newline: bool) -> int:
        if ph_re is not None:
            return _skip_ws_and_placeholders_fwd(
                masked, pos, ph_re, allow_newline=allow_newline
            )
        ws = " \t\r\n" if allow_newline else " \t"
        while pos < n and masked[pos] in ws:
            pos += 1
        return pos

    for m in decl_prefix_re.finditer(masked):
        kw = m.group("kw")
        scan = _skip_fwd(m.end(), allow_newline=False)
        if kw == "enumview":
            if scan < n and masked[scan] == "[":
                close_br = _find_matching_delim_masked(masked, scan, "[", "]")
                if close_br == -1:
                    continue
                scan = _skip_fwd(close_br + 1, allow_newline=True)
            elif scan == m.end():
                continue
        elif scan == m.end():
            continue

        if kw in ("typealias", "traitalias"):
            nl = masked.find("\n", scan)
            line_tail = masked[scan : n if nl == -1 else nl]
            if ph_re is not None:
                line_tail = ph_re.sub(" ", line_tail)
            as_matches = _ALIAS_AS_TARGET_RE.findall(line_tail)
            if as_matches:
                names.update(as_matches)
            else:
                m_name = _UPPER_IDENT_RE.match(line_tail.lstrip(" \t"))
                if m_name:
                    names.add(m_name.group(1))
            continue

        m_name = _UPPER_IDENT_RE.match(masked, scan)
        if m_name:
            names.add(m_name.group(1))

    return names


def _skip_ws_and_placeholders_back(
    masked: str,
    pos: int,
    sentinel: str,
) -> int:
    """Move `pos` backwards past whitespace and masked comment placeholders."""
    while pos > 0:
        if masked[pos - 1] in " \t\r\n":
            pos -= 1
            continue
        if masked[pos - 1] == "\ue001":
            s_idx = masked.rfind(sentinel, 0, pos)
            if s_idx != -1 and masked[s_idx + len(sentinel) : pos - 1].isdigit():
                pos = s_idx
                continue
        break
    return pos


def _is_fn_decl_target_masked(
    masked: str,
    match_start: int,
    sentinel: str,
) -> bool:
    """Return True if `masked[match_start:]` is the name in a `fn ... Type::new(` declaration."""
    pos = _skip_ws_and_placeholders_back(masked, match_start, sentinel)
    # Handle generic parameter list `fn[T : Eq] Type::new(...)`
    if pos > 0 and masked[pos - 1] == "]":
        depth = 0
        j = pos - 1
        while j >= 0:
            if masked[j] == "]":
                depth += 1
            elif masked[j] == "[":
                depth -= 1
                if depth == 0:
                    pos = _skip_ws_and_placeholders_back(masked, j, sentinel)
                    break
            j -= 1
    if pos >= 2 and masked[pos - 2 : pos] == "fn":
        before = pos - 3
        if before < 0 or not (masked[before].isalnum() or masked[before] == "_"):
            return True
    return False


def _skip_ws_and_placeholders_fwd(
    masked: str,
    pos: int,
    ph_re: re.Pattern[str],
    *,
    allow_newline: bool = True,
) -> int:
    """Advance `pos` past whitespace and masked comment placeholders."""
    n = len(masked)
    ws = " \t\r\n" if allow_newline else " \t"
    while pos < n:
        if masked[pos] in ws:
            pos += 1
            continue
        m_ph = ph_re.match(masked, pos)
        if m_ph:
            pos = m_ph.end()
            continue
        break
    return pos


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


def _rewrite_bytes_new_calls_masked(
    masked: str,
    *,
    local_types: set[str],
    sentinel: str,
) -> tuple[str, bool]:
    """Upgrade single-argument `Bytes::new(len)` -> `Bytes::make(len, b'\\x00')` on masked code."""
    if "Bytes" in local_types:
        return masked, False

    pieces: list[str] = []
    cursor = 0
    changed = False
    n = len(masked)

    for m in _BYTES_NEW_CALL_RE.finditer(masked):
        if m.start() < cursor:
            continue
        if _is_fn_decl_target_masked(masked, m.start(), sentinel):
            continue
        open_p = m.end() - 1
        p_dep = 0
        b_dep = 0
        c_dep = 0
        close_p = -1
        top_commas: list[int] = []
        has_top_colon = False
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
            elif p_dep == 1 and b_dep == 0 and c_dep == 0:
                if ch == ",":
                    top_commas.append(i)
                elif ch == ":" and not (
                    (i + 1 < n and masked[i + 1] == ":") or (i > open_p and masked[i - 1] == ":")
                ):
                    has_top_colon = True
        if close_p == -1 or has_top_colon:
            continue
        # Allow a single argument with optional trailing comma (`Bytes::new(n,)`), skip >=2 args
        arg_parts: list[str] = []
        seg_start = open_p + 1
        for c_pos in top_commas:
            arg_parts.append(masked[seg_start:c_pos].strip())
            seg_start = c_pos + 1
        tail_part = masked[seg_start:close_p].strip()
        if tail_part:
            arg_parts.append(tail_part)
        if len(arg_parts) != 1 or not arg_parts[0]:
            continue
        arg = arg_parts[0]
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
    upgrade_constructors: bool = True,
) -> SyntaxUpgradeResult:
    """Apply deterministic MoonBit pre-1.0 -> 1.0 syntax upgrades safely outside comments/strings:

    1. Trailing `} derive(...)`, multiline/tuple type `derive(...)`, and single-line
       `type/struct/enum/suberror ... derive(...)` -> prefix `#derive(...)` (`[0027]`).
    2. Optional `Show` -> `Debug` inside `#derive(...)` / `derive(...)` (`[0027]`, deduplicated
       when `Debug` or `@debug.Debug` is already present).
    3. Deprecated MoonBit 1.0 stdlib constructors (`[0020]`) — skipping `fn ... Type::new(`
       declarations and locally shadowed custom types:
       - `Array::new()` -> `Array(capacity=0)`
       - `Array::new(capacity=...)` / `Array::new(size_hint=...)` / `size_hint~` / `capacity~`
       - `StringBuilder::new(size_hint=...)` / `StringBuilder(size_hint=...)` / `size_hint~` ->
         `StringBuilder(capacity=...)`
       - `StringBuilder::new(...)` -> `StringBuilder(...)`
       - `Map::new()` -> `Map([])`, `Map::new(capacity=...)` / `capacity~`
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
    ph_re = re.compile(ph_tail_re)

    applied: list[str] = []
    replaced_macros: list[str] = []
    upgraded_derive_show = False
    upgraded_constructors = False

    def _record(rule: str) -> None:
        if rule not in applied:
            applied.append(rule)

    def _clean_derive_traits(raw_list: str) -> str | None:
        cleaned = ph_re.sub(" ", raw_list)
        if not re.fullmatch(r"[A-Za-z0-9_@.,:\s]+", cleaned):
            return None
        return cleaned

    # 1. Upgrade `Show` -> `Debug` inside any `#derive(...)` or `derive(...)` clause
    if upgrade_derive_show and "derive" in masked:
        def _sub_derive_show(m: re.Match[str]) -> str:
            nonlocal upgraded_derive_show
            cleaned = _clean_derive_traits(m.group(2))
            if cleaned is None:
                return m.group(0)
            norm_list = normalize_derive_trait_list(cleaned, upgrade_show_to_debug=True)
            if norm_list != normalize_derive_trait_list(cleaned, upgrade_show_to_debug=False):
                upgraded_derive_show = True
                _record("derive_show_to_debug")
                return f"{m.group(1)}({norm_list})"
            return m.group(0)

        masked = re.sub(
            r"(#?\bderive[ \t]*)\(([^()]*)\)",
            _sub_derive_show,
            masked,
        )

    # 2. Rewrite trailing `derive(...)` on top-level type decls (single-line, multiline header,
    #    tuple struct, newline-separated `derive`, and comments between `}`/`)` and `derive`)
    if "derive" in masked:
        pieces: list[str] = []
        cursor = 0
        n = len(masked)
        trailing_derive_re = re.compile(
            rf"(?P<between>(?:[ \t\n]|{ph_tail_re})*)derive[ \t]*\((?P<traits>[^()]*)\)"
            rf"(?P<after>(?:[ \t]*(?:{ph_tail_re})|[ \t])*)(?=\n|$)"
        )
        single_line_split_re = re.compile(
            rf"^(?P<code>.*?)(?P<trailing>(?:[ \t]*(?:{ph_tail_re}))*[ \t]*)$"
        )
        ident_re = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

        for m in _TOP_TYPE_DECL_START_RE.finditer(masked):
            if m.start() < cursor:
                continue
            line_start = m.start()
            indent = m.group(1)
            decl_nl = masked.find("\n", line_start)
            if decl_nl == -1:
                decl_nl = n

            # Locate type name + optional generic `[...]` + optional `{...}` or `(...)` body
            scan = _skip_ws_and_placeholders_fwd(masked, m.end(), ph_re, allow_newline=False)
            m_name = ident_re.match(masked, scan)
            body_end = -1
            if m_name:
                scan = _skip_ws_and_placeholders_fwd(
                    masked, m_name.end(), ph_re, allow_newline=False
                )
                if scan < n and masked[scan] == "[":
                    close_br = _find_matching_delim_masked(masked, scan, "[", "]")
                    if close_br != -1:
                        scan = _skip_ws_and_placeholders_fwd(
                            masked, close_br + 1, ph_re, allow_newline=True
                        )
                if scan < n and masked[scan] == "{":
                    close_b = _find_matching_delim_masked(masked, scan, "{", "}")
                    if close_b != -1:
                        body_end = close_b + 1
                elif scan < n and masked[scan] == "(":
                    close_p = _find_matching_delim_masked(masked, scan, "(", ")")
                    if close_p != -1:
                        body_end = close_p + 1
                elif scan < n and masked[scan] == "=":
                    # Type alias `type Alias = ...`: never has trailing derive
                    continue

            if body_end != -1:
                m_tr = trailing_derive_re.match(masked, body_end)
                if m_tr:
                    cleaned_tr = _clean_derive_traits(m_tr.group("traits"))
                    if cleaned_tr is not None:
                        norm_tr = normalize_derive_trait_list(
                            cleaned_tr,
                            upgrade_show_to_debug=upgrade_derive_show,
                        )
                        if norm_tr:
                            if upgrade_derive_show and norm_tr != normalize_derive_trait_list(
                                cleaned_tr, upgrade_show_to_debug=False
                            ):
                                upgraded_derive_show = True
                                _record("derive_show_to_debug")
                            between = m_tr.group("between")
                            between_kept = between.rstrip(" \t\n") if sentinel in between else ""
                            after = m_tr.group("after")
                            pieces.append(masked[cursor:line_start])
                            pieces.append(
                                f"{indent}#derive({norm_tr})\n"
                                f"{masked[line_start:body_end]}{between_kept}{after}"
                            )
                            cursor = m_tr.end()
                            _record("trailing_derive_to_attr")
                            continue
            else:
                # Single-line bodyless declaration (e.g. `pub suberror Boom Int derive(Show)`)
                decl_line = masked[line_start:decl_nl]
                m_split = single_line_split_re.match(decl_line)
                code_part = m_split.group("code") if m_split else decl_line
                trailing_part = m_split.group("trailing") if m_split else ""
                m_sl = re.search(r"[ \t]+derive[ \t]*\(([^()\n]*)\)[ \t]*$", code_part)
                if m_sl:
                    cleaned_tr = _clean_derive_traits(m_sl.group(1))
                    if cleaned_tr is not None:
                        norm_tr = normalize_derive_trait_list(
                            cleaned_tr,
                            upgrade_show_to_debug=upgrade_derive_show,
                        )
                        if norm_tr:
                            if upgrade_derive_show and norm_tr != normalize_derive_trait_list(
                                cleaned_tr, upgrade_show_to_debug=False
                            ):
                                upgraded_derive_show = True
                                _record("derive_show_to_debug")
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

    # 3. Upgrade deprecated 1.0 stdlib constructors (never mutating `fn ... Type::new(` defs
    #    or locally declared user types with the same name)
    if upgrade_constructors:
        local_types = _find_locally_declared_types_masked(masked, ph_re)
        ctor_rules: tuple[tuple[str, str, str | None, str, str], ...] = (
            (
                "array_new",
                "Array",
                None,
                r"(?<!\.)\bArray::new[ \t]*\([ \t]*\)",
                "Array(capacity=0)",
            ),
            (
                "array_new",
                "Array",
                None,
                r"(?<!\.)\bArray::new[ \t]*\(\s*size_hint~(?=[ \t]*[,)])",
                "Array(capacity=size_hint",
            ),
            (
                "array_new",
                "Array",
                None,
                r"(?<!\.)\bArray::new[ \t]*\(\s*capacity~(?=[ \t]*[,)])",
                "Array(capacity~",
            ),
            (
                "array_new",
                "Array",
                None,
                r"(?<!\.)\bArray::new[ \t]*\(\s*(?:capacity|size_hint)[ \t]*=",
                "Array(capacity=",
            ),
            (
                "string_builder_new",
                "StringBuilder",
                None,
                r"(?<!\.)\bStringBuilder::new[ \t]*\(\s*size_hint~(?=[ \t]*[,)])",
                "StringBuilder(capacity=size_hint",
            ),
            (
                "string_builder_new",
                "StringBuilder",
                None,
                r"(?<!\.)\bStringBuilder::new[ \t]*\(\s*size_hint[ \t]*=",
                "StringBuilder(capacity=",
            ),
            (
                "string_builder_new",
                "StringBuilder",
                None,
                r"(?<!\.)\bStringBuilder::new[ \t]*\(",
                "StringBuilder(",
            ),
            (
                "string_builder_size_hint",
                "StringBuilder",
                None,
                r"(?<!\.)\bStringBuilder[ \t]*\(\s*size_hint~(?=[ \t]*[,)])",
                "StringBuilder(capacity=size_hint",
            ),
            (
                "string_builder_size_hint",
                "StringBuilder",
                None,
                r"(?<!\.)\bStringBuilder[ \t]*\(\s*size_hint[ \t]*=",
                "StringBuilder(capacity=",
            ),
            (
                "map_new",
                "Map",
                None,
                r"(?<!\.)\bMap::new[ \t]*\([ \t]*\)",
                "Map([])",
            ),
            (
                "map_new",
                "Map",
                None,
                r"(?<!\.)\bMap::new[ \t]*\(\s*capacity~(?=[ \t]*[,)])",
                "Map([], capacity~",
            ),
            (
                "map_new",
                "Map",
                None,
                r"(?<!\.)\bMap::new[ \t]*\(\s*capacity[ \t]*=",
                "Map([], capacity=",
            ),
            (
                "hashmap_new",
                "HashMap",
                "@hashmap.",
                r"(?:(?<!\.)|(?<=@hashmap\.))\bHashMap::new[ \t]*\([ \t]*\)",
                "HashMap([])",
            ),
            (
                "hashmap_new",
                "HashMap",
                "@hashmap.",
                r"(?:(?<!\.)|(?<=@hashmap\.))\bHashMap::new[ \t]*\(\s*capacity~(?=[ \t]*[,)])",
                "HashMap([], capacity~",
            ),
            (
                "hashmap_new",
                "HashMap",
                "@hashmap.",
                r"(?:(?<!\.)|(?<=@hashmap\.))\bHashMap::new[ \t]*\(\s*capacity[ \t]*=",
                "HashMap([], capacity=",
            ),
            (
                "hashset_new",
                "HashSet",
                "@hashset.",
                r"(?:(?<!\.)|(?<=@hashset\.))\bHashSet::new[ \t]*\([ \t]*\)",
                "HashSet([])",
            ),
            (
                "hashset_new",
                "HashSet",
                "@hashset.",
                r"(?:(?<!\.)|(?<=@hashset\.))\bHashSet::new[ \t]*\(\s*capacity~(?=[ \t]*[,)])",
                "HashSet([], capacity~",
            ),
            (
                "hashset_new",
                "HashSet",
                "@hashset.",
                r"(?:(?<!\.)|(?<=@hashset\.))\bHashSet::new[ \t]*\(\s*capacity[ \t]*=",
                "HashSet([], capacity=",
            ),
            (
                "set_new",
                "Set",
                "@set.",
                r"(?:(?<!\.)|(?<=@set\.))\bSet::new[ \t]*\([ \t]*\)",
                "Set([])",
            ),
            (
                "set_new",
                "Set",
                "@set.",
                r"(?:(?<!\.)|(?<=@set\.))\bSet::new[ \t]*\(\s*capacity~(?=[ \t]*[,)])",
                "Set([], capacity~",
            ),
            (
                "set_new",
                "Set",
                "@set.",
                r"(?:(?<!\.)|(?<=@set\.))\bSet::new[ \t]*\(\s*capacity[ \t]*=",
                "Set([], capacity=",
            ),
        )
        for rule_name, type_name, allow_pkg_prefix, pattern, repl in ctor_rules:
            rule_changed = False

            def _sub_ctor(
                m: re.Match[str],
                *,
                _src: str = masked,
                _tname: str = type_name,
                _pkg: str | None = allow_pkg_prefix,
                _repl: str = repl,
            ) -> str:
                nonlocal rule_changed
                is_qualified = bool(
                    _pkg is not None
                    and m.start() >= len(_pkg)
                    and _src[m.start() - len(_pkg) : m.start()] == _pkg
                )
                if not is_qualified:
                    if _tname in local_types:
                        return m.group(0)
                    if _is_fn_decl_target_masked(_src, m.start(), sentinel):
                        return m.group(0)
                rule_changed = True
                return _repl

            updated = re.sub(pattern, _sub_ctor, masked)
            if rule_changed:
                masked = updated
                upgraded_constructors = True
                _record(rule_name)

        if "Bytes::new" in masked:
            masked, bytes_changed = _rewrite_bytes_new_calls_masked(
                masked,
                local_types=local_types,
                sentinel=sentinel,
            )
            if bytes_changed:
                upgraded_constructors = True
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
        upgraded_constructors=upgraded_constructors,
    )


def upgrade_mbt_source_for_1_0(
    source: str,
    *,
    upgrade_derive_show: bool = True,
    upgrade_legacy_assertions: bool = True,
    upgrade_constructors: bool = True,
) -> str:
    """Return deterministically upgraded MoonBit 1.0 source text (comment/string safe)."""
    return upgrade_mbt_source_with_report(
        source,
        upgrade_derive_show=upgrade_derive_show,
        upgrade_legacy_assertions=upgrade_legacy_assertions,
        upgrade_constructors=upgrade_constructors,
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
