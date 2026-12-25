"""Unified MoonBit 1.0 config security guard, lenient JSONC parser, target expression parser,
and `moon.mod.json` / `moon.pkg.json` migrator (single source of truth across CPT, SFT, RLVR).
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

ALL_MOONBIT_TARGETS: tuple[str, ...] = ("wasm-gc", "wasm", "native", "js")
_KNOWN_TARGET_TOKENS: tuple[str, ...] = ("wasm-gc", "wasm", "native", "js", "llvm", "all")

# Single source of truth synced with `mbt_core/config_guard/config_guard.mbt`.
DANGEROUS_CONFIG_HOOK_KEYS: frozenset[str] = frozenset(
    {
        "pre-build",
        "pre_build",
        "prebuild",
        "post-build",
        "post_build",
        "postbuild",
        "postadd",
        "post-add",
        "post_add",
        "build-script",
        "build_script",
        "rule",
        "dev_build",
        "dev-build",
        "scripts",
        "bin-deps",
        "bin_deps",
        "native-stub",
        "native_stub",
        "cc",
        "cc-flags",
        "cc_flags",
        "cc-link-flags",
        "cc_link_flags",
        "compile-flags",
        "compile_flags",
        "link-flags",
        "link_flags",
        "stub-cc",
        "stub_cc",
        "stub-cc-flags",
        "stub_cc_flags",
        "stub-cc-link-flags",
        "stub_cc_link_flags",
    }
)

DANGEROUS_CONFIG_FLAG_SUBSTRINGS: tuple[str, ...] = (
    "--moonbit-unstable-prebuild",
    "pre-build",
)

_BENIGN_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "version",
        "description",
        "readme",
        "repository",
        "homepage",
        "license",
        "keywords",
        "source",
        "author",
        "authors",
    }
)


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def strip_comments_outside_strings(raw_text: str) -> str:
    """Strip `//` and `/* ... */` comments outside double-quoted strings, preserving line count."""
    norm = _normalize_lf(raw_text)
    n = len(norm)
    no_comments: list[str] = []
    i = 0
    in_str = False
    escaped = False

    while i < n:
        ch = norm[i]
        if in_str:
            no_comments.append(ch)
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
            no_comments.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and norm[i + 1] == "/":
            nl = norm.find("\n", i + 2)
            i = n if nl == -1 else nl
            continue
        if ch == "/" and i + 1 < n and norm[i + 1] == "*":
            end = norm.find("*/", i + 2)
            stop = n if end == -1 else end + 2
            for k in range(i, stop):
                if norm[k] == "\n":
                    no_comments.append("\n")
            i = stop
            continue
        no_comments.append(ch)
        i += 1

    return "".join(no_comments)


def strip_jsonc_comments_and_trailing_commas(raw_text: str) -> str:
    """Strip `//` and `/* ... */` comments and trailing commas before `}` / `]` outside strings."""
    stage1 = strip_comments_outside_strings(raw_text)
    m = len(stage1)
    out: list[str] = []
    j = 0
    in_str = False
    escaped = False

    while j < m:
        ch = stage1[j]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            j += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            j += 1
            continue
        if ch == ",":
            k = j + 1
            while k < m and stage1[k] in " \t\r\n":
                k += 1
            if k < m and stage1[k] in "}]":
                j += 1
                continue
        out.append(ch)
        j += 1

    return "".join(out)


def load_json_lenient(raw_text: str) -> Any:
    """Parse JSON or JSONC (`//` / `/* */` comments + trailing commas), raising `JSONDecodeError` if invalid."""
    norm = _normalize_lf(raw_text).strip()
    if not norm:
        raise json.JSONDecodeError("Empty JSON document", norm, 0)
    try:
        return json.loads(norm)
    except json.JSONDecodeError:
        cleaned = strip_jsonc_comments_and_trailing_commas(norm)
        return json.loads(cleaned)


def load_json_lenient_or_none(raw_text: str) -> Any | None:
    """Parse JSON or JSONC, returning `None` on empty or malformed input."""
    try:
        return load_json_lenient(raw_text)
    except json.JSONDecodeError:
        return None


def _is_suspicious_flag_str(text: str, *, context_key: str = "") -> bool:
    low = text.lower()
    if "--moonbit-unstable-prebuild" in low:
        return True
    last_seg = context_key.rsplit(".", 1)[-1].lower() if context_key else ""
    if last_seg in _BENIGN_METADATA_KEYS:
        return False
    return "pre-build" in low


def _decode_dsl_string(raw_inner: str) -> str:
    if "\\" not in raw_inner:
        return raw_inner
    try:
        return json.loads(f'"{raw_inner}"')
    except json.JSONDecodeError:
        return raw_inner


def _tokenize_config_dsl(text: str) -> list[tuple[str, str]]:
    """Tokenize MoonBit 1.0 `moon.mod` / `moon.pkg` DSL while skipping comments cleanly."""
    tokens: list[tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch == '"':
            j = i + 1
            escaped = False
            while j < n:
                cj = text[j]
                if escaped:
                    escaped = False
                elif cj == "\\":
                    escaped = True
                elif cj == '"':
                    break
                j += 1
            raw_inner = text[i + 1 : j]
            tokens.append(("STRING", _decode_dsl_string(raw_inner)))
            i = j + 1 if j < n else n
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == "{":
            tokens.append(("LBRACE", "{"))
            i += 1
            continue
        if ch == "}":
            tokens.append(("RBRACE", "}"))
            i += 1
            continue
        if ch == "[":
            tokens.append(("LBRACKET", "["))
            i += 1
            continue
        if ch == "]":
            tokens.append(("RBRACKET", "]"))
            i += 1
            continue
        if ch == ":":
            tokens.append(("COLON", ":"))
            i += 1
            continue
        if ch == "=":
            tokens.append(("EQ", "="))
            i += 1
            continue
        if ch == ",":
            tokens.append(("COMMA", ","))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_-"):
                j += 1
            tokens.append(("IDENT", text[i:j]))
            i = j
            continue
        tokens.append(("OTHER", ch))
        i += 1
    return tokens


def _find_matching_token(
    tokens: Sequence[tuple[str, str]],
    open_idx: int,
    open_kind: str,
    close_kind: str,
) -> int:
    depth = 0
    for idx in range(open_idx, len(tokens)):
        k = tokens[idx][0]
        if k == open_kind:
            depth += 1
        elif k == close_kind:
            depth -= 1
            if depth == 0:
                return idx
    return len(tokens)


def _scan_dsl_container_top_keys(
    tokens: Sequence[tuple[str, str]],
    start_idx: int,
    end_idx: int,
) -> list[tuple[str, int]]:
    """Return top-level `(key_lower, value_start_idx)` pairs inside `{ ... }` or `( ... )`."""
    pairs: list[tuple[str, int]] = []
    depth = 0
    i = start_idx + 1
    while i < end_idx:
        tk, tv = tokens[i]
        if tk in ("LPAREN", "LBRACE", "LBRACKET"):
            depth += 1
        elif tk in ("RPAREN", "RBRACE", "RBRACKET"):
            depth = max(0, depth - 1)
        elif (
            depth == 0
            and tk in ("IDENT", "STRING")
            and i + 1 < end_idx
            and tokens[i + 1][0] in ("COLON", "EQ")
        ):
            pairs.append((tv.lower(), i + 2))
        i += 1
    return pairs


def inspect_config_security(filename: str, content: str) -> list[str]:
    """Static security inspection for `moon.mod(.json)` / `moon.pkg(.json)` matching `mbt_core/config_guard`.

    Detects:
    - Build execution hooks: `pre-build`/`pre_build`/`prebuild`, `post-build`/`post_build`/`postbuild`,
      `postadd`/`post-add`/`post_add`, `build-script`/`build_script`, `rule(...)`, `dev_build(...)`,
      `scripts`, `bin-deps`/`bin_deps`, and `--moonbit-unstable-prebuild` / `pre-build` string flags.
    - Native C/FFI compilation risks: `pkgtype(kind: "foreign_library")`, `native-stub`, `cc`,
      `cc-flags`, `cc-link-flags`, `compile-flags`, `link-flags`, `stub-cc*`, and `link.native`
      (while allowing pure-Wasm `link.wasm` / `link.wasm-gc`).
    """
    reasons: list[str] = []
    norm = _normalize_lf(content)

    if filename.lower().endswith(".json"):
        try:
            parsed = load_json_lenient(norm)
        except json.JSONDecodeError as exc:
            return [f"{filename}: invalid_json:{exc}"]

        def _walk_json(val: Any, path: str) -> None:
            if isinstance(val, str):
                if _is_suspicious_flag_str(val, context_key=path):
                    reasons.append(f"{filename}: suspicious prebuild flag at {path}: {val!r}")
            elif isinstance(val, Mapping):
                for k, v in val.items():
                    kl = str(k).lower()
                    if kl in DANGEROUS_CONFIG_HOOK_KEYS:
                        reasons.append(f"{filename}: dangerous JSON hook key {k!r} at {path}")
                    if kl == "link" and isinstance(v, Mapping):
                        for lk in v:
                            if str(lk).lower() == "native":
                                reasons.append(
                                    f"{filename}: dangerous JSON native link target at {path}.{k}.{lk}"
                                )
                    elif kl == "pkgtype" and isinstance(v, Mapping):
                        if str(v.get("kind") or "").lower() == "foreign_library":
                            reasons.append(
                                f"{filename}: dangerous JSON pkgtype foreign_library at {path}.{k}"
                            )
                    _walk_json(v, f"{path}.{k}")
            elif isinstance(val, list):
                for item in val:
                    _walk_json(item, path)

        _walk_json(parsed, "root")
        return reasons

    tokens = _tokenize_config_dsl(norm)
    n = len(tokens)
    active_key = ""
    list_depth = 0
    for i, (tk, tv) in enumerate(tokens):
        next_is_assign = i + 1 < n and tokens[i + 1][0] in ("COLON", "EQ")
        next_is_call = i + 1 < n and tokens[i + 1][0] == "LPAREN"

        if tk in ("IDENT", "STRING") and next_is_assign:
            tl = tv.lower()
            active_key = tl
            if tl in DANGEROUS_CONFIG_HOOK_KEYS:
                reasons.append(f"{filename}: dangerous hook key {tv!r}")
            elif tl == "link" and i + 2 < n and tokens[i + 2][0] in ("LBRACE", "LPAREN"):
                open_k = tokens[i + 2][0]
                close_k = "RBRACE" if open_k == "LBRACE" else "RPAREN"
                close_idx = _find_matching_token(tokens, i + 2, open_k, close_k)
                for key_l, _ in _scan_dsl_container_top_keys(tokens, i + 2, close_idx):
                    if key_l == "native":
                        reasons.append(f"{filename}: dangerous native link target in link.native")
            elif tl == "pkgtype" and i + 2 < n and tokens[i + 2][0] in ("LBRACE", "LPAREN"):
                open_k = tokens[i + 2][0]
                close_k = "RBRACE" if open_k == "LBRACE" else "RPAREN"
                close_idx = _find_matching_token(tokens, i + 2, open_k, close_k)
                for key_l, val_idx in _scan_dsl_container_top_keys(tokens, i + 2, close_idx):
                    if (
                        key_l == "kind"
                        and val_idx < close_idx
                        and tokens[val_idx][0] == "STRING"
                        and tokens[val_idx][1].lower() == "foreign_library"
                    ):
                        reasons.append(f"{filename}: dangerous pkgtype foreign_library")
            continue

        if tk == "IDENT" and next_is_call:
            tl = tv.lower()
            active_key = tl
            if tl in DANGEROUS_CONFIG_HOOK_KEYS:
                reasons.append(f"{filename}: dangerous directive {tv!r}")
            elif tl == "pkgtype":
                close_idx = _find_matching_token(tokens, i + 1, "LPAREN", "RPAREN")
                for key_l, val_idx in _scan_dsl_container_top_keys(tokens, i + 1, close_idx):
                    if (
                        key_l == "kind"
                        and val_idx < close_idx
                        and tokens[val_idx][0] == "STRING"
                        and tokens[val_idx][1].lower() == "foreign_library"
                    ):
                        reasons.append(f"{filename}: dangerous pkgtype foreign_library")
            elif tl == "link":
                close_idx = _find_matching_token(tokens, i + 1, "LPAREN", "RPAREN")
                for key_l, _ in _scan_dsl_container_top_keys(tokens, i + 1, close_idx):
                    if key_l == "native":
                        reasons.append(f"{filename}: dangerous native link target in link.native")
            continue

        if tk == "LBRACKET":
            list_depth += 1
        elif tk == "RBRACKET":
            list_depth = max(0, list_depth - 1)
            if list_depth == 0:
                active_key = ""
        elif tk == "COMMA" and list_depth == 0:
            active_key = ""
        elif tk in ("RBRACE", "RPAREN"):
            active_key = ""
        elif tk == "STRING":
            if _is_suspicious_flag_str(tv, context_key=active_key):
                reasons.append(f"{filename}: suspicious flag string {tv!r}")
            if list_depth == 0:
                active_key = ""

    return reasons


def has_dangerous_config_hooks(filename: str, content: str) -> bool:
    """Return True iff `filename` / `content` contains dangerous build hooks or native C/FFI config."""
    return bool(inspect_config_security(filename, content))


def _scan_target_expr_tokens(raw_expr: str) -> list[tuple[str, str]]:
    """Parse MoonBit 1.0 target expressions such as `native`, `+wasm-gc+js`, `all-wasm`, `wasm,js`."""
    ops: list[tuple[str, str]] = []
    for chunk in re.split(r"[\s,]+", raw_expr.strip()):
        if not chunk:
            continue
        low = chunk.lower()
        pos = 0
        clen = len(low)
        while pos < clen:
            sign = ""
            if low[pos] in "+-":
                sign = low[pos]
                pos += 1
                if pos >= clen:
                    break
            matched_target: str | None = None
            for cand in _KNOWN_TARGET_TOKENS:
                if low.startswith(cand, pos):
                    end_pos = pos + len(cand)
                    if end_pos == clen or low[end_pos] in "+-":
                        matched_target = cand
                        pos = end_pos
                        break
            if matched_target is None:
                # Unknown token inside chunk: abort parsing this chunk cleanly
                break
            ops.append((sign, matched_target))
    return ops


def parse_supported_targets_expr(
    spec: str | Sequence[str] | None,
) -> tuple[list[str], bool]:
    """Resolve a MoonBit `supported_targets` string or array into `(enabled_targets, is_explicit)`.

    Handles:
    - Bare target names: `"native"`, `"js"`, `"wasm-gc"`, `"wasm"`, `"all"`
    - Signed expressions: `"+native+js"`, `"+wasm-gc"`, `"all-wasm-wasm-gc"`, `"-native"`
    - Comma/whitespace lists & arrays: `"wasm,wasm-gc,js,native"`, `["native", "js"]`
    - Never misclassifies `"+wasm-gc"` as supporting `"wasm"`.
    """
    if spec is None:
        return list(ALL_MOONBIT_TARGETS), False

    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            return list(ALL_MOONBIT_TARGETS), False
        ops = _scan_target_expr_tokens(raw)
    elif isinstance(spec, Sequence):
        ops = []
        for item in spec:
            if isinstance(item, str) and item.strip():
                ops.extend(_scan_target_expr_tokens(item))
    else:
        return list(ALL_MOONBIT_TARGETS), False

    if not ops:
        return list(ALL_MOONBIT_TARGETS), False

    first_sign, first_name = ops[0]
    if first_sign == "-" or first_name == "all":
        enabled: list[str] = list(ALL_MOONBIT_TARGETS)
    else:
        enabled = []

    for sign, name in ops:
        if name == "all":
            if sign == "-":
                enabled.clear()
            else:
                for t in ALL_MOONBIT_TARGETS:
                    if t not in enabled:
                        enabled.append(t)
        elif name in ALL_MOONBIT_TARGETS:
            if sign == "-":
                if name in enabled:
                    enabled.remove(name)
            else:
                if name not in enabled:
                    enabled.append(name)

    return enabled, True


def normalize_supported_targets_expr(raw: Any) -> str:
    """Normalize `supported-targets` / `supported_targets` (string or list) into a zero-warning
    MoonBit 1.0 target expression string (e.g. `["wasm", "js"]` -> `"+wasm+js"`).
    """
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return ""
        if "," in s or any(ch.isspace() for ch in s):
            ops = _scan_target_expr_tokens(s)
            if not ops:
                return ""
            parts: list[str] = []
            for sign, name in ops:
                parts.append(f"{sign or '+'}{name}")
            return "".join(parts)
        return s

    if isinstance(raw, (list, tuple)):
        parts_arr: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                continue
            ops = _scan_target_expr_tokens(item)
            for sign, name in ops:
                parts_arr.append(f"{sign or '+'}{name}")
        return "".join(parts_arr)

    return ""


def sanitize_moon_mod_text(mod_text: str) -> str:
    """Strip obsolete pre-1.0 `exclude` options from `moon.mod` (`exclude is no longer supported`)."""
    cleaned = re.sub(
        r'(?ms)^[ \t]*"?exclude"?[ \t]*[:=][ \t]*\[[^\]]*\][ \t]*,?[ \t]*\n?',
        "",
        _normalize_lf(mod_text),
    )
    cleaned = re.sub(r"(?ms)^[ \t]*options\([ \t\r\n]*\)[ \t]*\n?", "", cleaned)
    return cleaned


def migrate_moon_mod_json_text(json_text: str) -> str:
    """Convert legacy `moon.mod.json` (including JSONC) into zero-warning MoonBit 1.0 `moon.mod`."""
    obj = load_json_lenient(json_text)
    if not isinstance(obj, Mapping):
        raise ValueError("moon.mod.json root must be a JSON object")

    lines: list[str] = []
    for k in ("name", "version", "readme", "repository", "license", "description", "source"):
        val = obj.get(k)
        if isinstance(val, str) and val:
            lines.append(f"{k} = {json.dumps(val, ensure_ascii=False)}")

    pref_t = obj.get("preferred-target") or obj.get("preferred_target")
    if isinstance(pref_t, str) and pref_t.strip():
        lines.append(f"preferred_target = {json.dumps(pref_t.strip(), ensure_ascii=False)}")

    supp_raw = obj.get("supported-targets")
    if supp_raw is None:
        supp_raw = obj.get("supported_targets")
    supp_expr = normalize_supported_targets_expr(supp_raw)
    if supp_expr:
        lines.append(f"supported_targets = {json.dumps(supp_expr, ensure_ascii=False)}")

    kws = obj.get("keywords")
    if isinstance(kws, list) and all(isinstance(x, str) for x in kws):
        kw_str = ", ".join(json.dumps(x, ensure_ascii=False) for x in kws)
        lines.append(f"keywords = [ {kw_str} ]")

    deps = obj.get("deps")
    if isinstance(deps, Mapping) and deps:
        dep_lines: list[str] = []
        for dep_name, dep_ver in deps.items():
            d_str = str(dep_name).strip()
            if not d_str or d_str == "moonbitlang/core":
                continue
            if isinstance(dep_ver, str) and dep_ver.strip() and dep_ver.strip() != "*":
                dep_lines.append(f'  "{d_str}@{dep_ver.strip()}",')
            elif isinstance(dep_ver, Mapping):
                d_path = str(dep_ver.get("path") or "").strip()
                d_ver = str(dep_ver.get("version") or "").strip()
                if d_path and not d_ver:
                    dep_lines.append(f'  "{d_path}",')
                elif d_ver and d_ver != "*":
                    dep_lines.append(f'  "{d_str}@{d_ver}",')
                else:
                    dep_lines.append(f'  "{d_str}",')
            else:
                dep_lines.append(f'  "{d_str}",')
        if dep_lines:
            lines.append("import {\n" + "\n".join(dep_lines) + "\n}")

    return "\n".join(lines) + "\n"


def _format_pkg_import_entries(raw_items: Any) -> list[str]:
    if not isinstance(raw_items, list) or not raw_items:
        return []
    rendered: list[str] = []
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            rendered.append(f'  "{item.strip()}",')
        elif isinstance(item, Mapping) and isinstance(item.get("path"), str):
            p = item["path"].strip()
            alias = str(item.get("alias") or "").strip().lstrip("@")
            if p and alias:
                rendered.append(f'  "{p}" @{alias},')
            elif p:
                rendered.append(f'  "{p}",')
    return rendered


def migrate_moon_pkg_json_text(
    json_text: str,
    *,
    include_pkgtype: bool = True,
    include_supported_targets: bool = True,
    empty_return: str = "\n",
) -> str:
    """Convert legacy `moon.pkg.json` (including JSONC) into valid MoonBit 1.0 `moon.pkg` syntax.

    Uses MoonBit 1.0 `import { ... } for "test"` / `for "wbtest"`, `pkgtype(kind: "executable")`,
    and normalized string `supported_targets = "+wasm+js"` (zero deprecation warnings under `--deny-warn`).
    """
    obj = load_json_lenient(json_text)
    if not isinstance(obj, Mapping):
        raise ValueError("moon.pkg.json root must be a JSON object")

    sections: list[str] = []

    main_items = _format_pkg_import_entries(obj.get("import"))
    if main_items:
        sections.append("import {\n" + "\n".join(main_items) + "\n}")

    test_items = _format_pkg_import_entries(obj.get("test-import"))
    if test_items:
        sections.append('import {\n' + "\n".join(test_items) + '\n} for "test"')

    wbtest_items = _format_pkg_import_entries(obj.get("wbtest-import"))
    if wbtest_items:
        sections.append('import {\n' + "\n".join(wbtest_items) + '\n} for "wbtest"')

    if include_pkgtype and (obj.get("is-main") is True or obj.get("is_main") is True):
        sections.append('pkgtype(kind: "executable")')

    if include_supported_targets:
        supp_raw = obj.get("supported-targets")
        if supp_raw is None:
            supp_raw = obj.get("supported_targets")
        supp_expr = normalize_supported_targets_expr(supp_raw)
        if supp_expr:
            sections.append(f"supported_targets = {json.dumps(supp_expr, ensure_ascii=False)}")

    if not sections:
        return empty_return
    return "\n\n".join(sections) + "\n"


__all__ = [
    "ALL_MOONBIT_TARGETS",
    "DANGEROUS_CONFIG_FLAG_SUBSTRINGS",
    "DANGEROUS_CONFIG_HOOK_KEYS",
    "has_dangerous_config_hooks",
    "inspect_config_security",
    "load_json_lenient",
    "load_json_lenient_or_none",
    "migrate_moon_mod_json_text",
    "migrate_moon_pkg_json_text",
    "normalize_supported_targets_expr",
    "parse_supported_targets_expr",
    "sanitize_moon_mod_text",
    "strip_comments_outside_strings",
    "strip_jsonc_comments_and_trailing_commas",
]
