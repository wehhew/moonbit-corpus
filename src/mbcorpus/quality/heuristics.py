"""Gate 2 RefineCode-style heuristic filters for MoonBit 1.0 source files and modules.

Implements file-level and module-level anti-garbage gates before CPT/SFT packaging:
  1. Deprecated file rejection (`deprecated.mbt`, `*_deprecated.mbt`) and clean removal
     of `#deprecated` top-level `///|` blocks or individual declarations.
  2. Safe removal of enclosing `test` blocks whose `inspect(..., content=...)` snapshot
     literals exceed `max_snapshot_literal_bytes` (1,024 B), preserving 100% syntax
     validity and compilability without corrupting string literals.
  3. Size, line-length, auto-generated numeric/byte lookup table (`> 50%` literal ratio
     at `>= 40` tokens), and Gzip entropy (`< 0.12` at `>= 256` B) gates.
  4. Module-level `moon new` template detection (both effective business line count
     `< 30` and MinHash Jaccard `> 0.80` against canonical `moon new` scaffolds) and
     half-finished stub module rejection (`> 20%` `abort`/`panic` stub functions).
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

from datasketch import MinHash
import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.io_utils import iter_project_files, read_text_bom_safe
from mbcorpus.quality.decontaminate import CandidateFileInput

DEFAULT_PIPELINE_CONFIG: Path = get_config_path("pipeline.yaml")

_TEST_FILE_NAMES: frozenset[str] = frozenset({"test.mbt", "tests.mbt"})

_ENCODED_DATA_URI_RE = re.compile(
    r"data:[a-z0-9.+-]+/[a-z0-9.+-]+;base64,[A-Za-z0-9+/=]{128,}",
    re.IGNORECASE,
)
_ENCODED_LONG_HEX_RE = re.compile(r"(?:0x[0-9a-fA-F]{128,}|(?<![A-Za-z0-9_])[0-9a-fA-F]{256,}(?![A-Za-z0-9_]))")
_ENCODED_BASE64_BLOB_RE = re.compile(r'"([A-Za-z0-9+/]{256,}={0,2})"')
_ENCODED_HEX_ESCAPE_RUN_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){64,}")
_ENCODED_HEX_ESCAPE_UNIT_RE = re.compile(r"\\x[0-9a-fA-F]{2}")

# Match ONLY top-level (unindented, brace-depth-0) `#deprecated` / `@alert deprecated` attributes
# so indented variant/field attributes inside `enum` / `struct` / `trait` never delete the parent type!
_DEPRECATED_ATTR_RE = re.compile(
    r"^(?:#deprecated\b|@alert[ \t]+deprecated\b)"
)

_TOP_TEST_HEADER_RE = re.compile(
    r'^[ \t]*(?:async[ \t]+)?test(?:[ \t]+"(?:\\.|[^"\\\n])*")?(?:[ \t]*\([^)\n]*\))?[ \t]*\{',
    re.MULTILINE,
)

_TOP_FN_HEADER_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:priv[ \t]+)?(?:async[ \t]+)?"
    r"fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+"
    r"(?:[A-Z][A-Za-z0-9_]*[ \t]*::[ \t]*)?([a-z_][A-Za-z0-9_]*)\b",
    re.MULTILINE,
)

_TOP_DECL_START_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:priv[ \t]+)?(?:async[ \t]+)?"
    r"(?:fn|struct|enum|type|typealias|suberror|trait|traitalias|impl|let|const|extern|test)\b"
)

_INSPECT_CALL_RE = re.compile(
    r"(?:@[A-Za-z0-9_/-]+\.)?(?:debug_inspect|json_inspect|inspect)[!]?\s*\("
)

_CONTENT_ARG_RE = re.compile(r"\bcontent\s*=\s*")

_STUB_MESSAGE_RE = re.compile(
    r"\b(?:todo|unimplemented|not[ _-]+implemented|fixme|nyi|stub|placeholder)\b",
    re.IGNORECASE,
)

_CANONICAL_MOON_NEW_TEMPLATES: dict[str, str] = {
    "moon_new_1_0_cli": (
        'fn main {\n  println("Hello")\n}\n'
    ),
    "moon_new_hello_world_main": (
        'fn main {\n  println("Hello, world!")\n}\n'
    ),
    "moon_new_hello_lib": (
        'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
    ),
    "moon_new_hello_lib_and_main": (
        'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
        "fn main {\n  println(hello())\n}\n"
    ),
    "moon_new_fib_only": (
        "pub fn fib(n : Int) -> Int {\n"
        "  match n {\n"
        "    0 => 0\n"
        "    1 => 1\n"
        "    _ => fib(n - 1) + fib(n - 2)\n"
        "  }\n"
        "}\n"
    ),
    "moon_new_fib_and_main": (
        "pub fn fib(n : Int) -> Int {\n"
        "  match n {\n"
        "    0 => 0\n"
        "    1 => 1\n"
        "    _ => fib(n - 1) + fib(n - 2)\n"
        "  }\n"
        "}\n"
        "fn main {\n"
        "  println(fib(10))\n"
        "}\n"
    ),
    "moon_new_fib_and_hello": (
        "pub fn fib(n : Int) -> Int {\n"
        "  match n {\n"
        "    0 => 0\n"
        "    1 => 1\n"
        "    _ => fib(n - 1) + fib(n - 2)\n"
        "  }\n"
        "}\n"
        'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
    ),
    "moon_new_fib_and_hello_main": (
        "pub fn fib(n : Int) -> Int {\n"
        "  match n {\n"
        "    0 => 0\n"
        "    1 => 1\n"
        "    _ => fib(n - 1) + fib(n - 2)\n"
        "  }\n"
        "}\n"
        'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
        'fn main {\n  println(hello())\n}\n'
    ),
    "moon_new_fib_fib2_hello": (
        "pub fn fib(n : Int) -> Int {\n"
        "  match n {\n"
        "    0 => 0\n"
        "    1 => 1\n"
        "    _ => fib(n - 1) + fib(n - 2)\n"
        "  }\n"
        "}\n"
        "pub fn fib2(num : Int) -> Int {\n"
        "  fn aux(n, acc1, acc2) {\n"
        "    match n {\n"
        "      0 => acc1\n"
        "      1 => acc2\n"
        "      _ => aux(n - 1, acc2, acc1 + acc2)\n"
        "    }\n"
        "  }\n"
        "  aux(num, 0, 1)\n"
        "}\n"
        'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
    ),
    "moon_new_fib_fib2_hello_main": (
        "pub fn fib(n : Int) -> Int {\n"
        "  match n {\n"
        "    0 => 0\n"
        "    1 => 1\n"
        "    _ => fib(n - 1) + fib(n - 2)\n"
        "  }\n"
        "}\n"
        "pub fn fib2(num : Int) -> Int {\n"
        "  fn aux(n, acc1, acc2) {\n"
        "    match n {\n"
        "      0 => acc1\n"
        "      1 => acc2\n"
        "      _ => aux(n - 1, acc2, acc1 + acc2)\n"
        "    }\n"
        "  }\n"
        "  aux(num, 0, 1)\n"
        "}\n"
        'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
        "fn main {\n  println(hello())\n}\n"
    ),
}


@dataclass(frozen=True)
class HeuristicFilterConfig:
    """Gate 2 heuristic thresholds loaded from `configs/pipeline.yaml`."""

    min_non_template_lines: int = 30
    max_single_line_chars: int = 1000
    max_avg_line_chars: float = 200.0
    max_file_bytes: int = 102400
    min_gzip_ratio: float = 0.12
    min_gzip_check_bytes: int = 256
    max_numeric_literal_ratio: float = 0.50
    min_tokens_for_literal_ratio: int = 40
    max_snapshot_literal_bytes: int = 1024
    max_stub_fn_ratio: float = 0.20
    template_jaccard_threshold: float = 0.80
    minhash_num_perm: int = 128
    template_shingle_tokens: int = 3
    max_duplicate_line_ratio: float = 0.70
    min_lines_for_duplicate_line_check: int = 20
    enable_encoded_data_filter: bool = True
    giant_data_dump_min_bytes: int = 512_000
    giant_data_dump_min_rejected_ratio: float = 0.50
    giant_data_dump_max_bytes_per_fn: int = 32_768


@dataclass(frozen=True)
class FileHeuristicAudit:
    """Audit verdict and cleaned source text for a single MoonBit file."""

    rel_path: str
    accepted: bool
    reason: str = ""
    cleaned_content: str = ""
    raw_bytes_len: int = 0
    max_line_chars: int = 0
    avg_line_chars: float = 0.0
    gzip_ratio: float = 1.0
    numeric_literal_ratio: float = 0.0
    duplicate_line_ratio: float = 0.0
    token_count: int = 0
    stripped_deprecated_blocks: int = 0
    dropped_oversized_snapshot_tests: int = 0


@dataclass(frozen=True)
class ModuleHeuristicAudit:
    """Module-level heuristic audit verdict across all `.mbt` files in a module."""

    accepted: bool
    reason: str = ""
    non_template_business_lines: int = 0
    max_template_jaccard: float = 0.0
    matched_template_name: str = ""
    total_functions: int = 0
    stub_functions: int = 0
    stub_fn_ratio: float = 0.0
    accepted_files: tuple[FileHeuristicAudit, ...] = ()
    rejected_files: tuple[FileHeuristicAudit, ...] = ()


@dataclass(frozen=True)
class _HeuristicToken:
    kind: Literal["NUM", "BYTE", "STR", "CHAR", "IDENT", "OP", "BRACKET", "SEP"]
    value: str


def load_heuristic_filter_config(
    pipeline_yaml: Path | None = None,
) -> HeuristicFilterConfig:
    """Load `HeuristicFilterConfig` from `configs/pipeline.yaml` (`quality_filters`)."""
    cfg_path = pipeline_yaml or DEFAULT_PIPELINE_CONFIG
    raw_cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        raw_cfg = yaml.safe_load(read_text_bom_safe(cfg_path)) or {}

    qf = raw_cfg.get("quality_filters") or {}
    return HeuristicFilterConfig(
        min_non_template_lines=int(qf.get("min_non_template_lines", 30)),
        max_single_line_chars=int(qf.get("max_single_line_chars", 1000)),
        max_avg_line_chars=float(qf.get("max_avg_line_chars", 200.0)),
        max_file_bytes=int(qf.get("max_file_bytes", 102400)),
        min_gzip_ratio=float(qf.get("min_gzip_ratio", 0.12)),
        min_gzip_check_bytes=int(qf.get("min_gzip_check_bytes", 256)),
        max_numeric_literal_ratio=float(qf.get("max_numeric_literal_ratio", 0.50)),
        min_tokens_for_literal_ratio=int(qf.get("min_tokens_for_literal_ratio", 40)),
        max_snapshot_literal_bytes=int(qf.get("max_snapshot_literal_bytes", 1024)),
        max_stub_fn_ratio=float(qf.get("max_stub_fn_ratio", 0.20)),
        template_jaccard_threshold=float(qf.get("template_jaccard_threshold", 0.80)),
        minhash_num_perm=int(qf.get("minhash_num_perm", 128)),
        template_shingle_tokens=int(qf.get("template_shingle_tokens", 3)),
        max_duplicate_line_ratio=float(qf.get("max_duplicate_line_ratio", 0.70)),
        min_lines_for_duplicate_line_check=int(qf.get("min_lines_for_duplicate_line_check", 20)),
        enable_encoded_data_filter=bool(qf.get("enable_encoded_data_filter", True)),
        giant_data_dump_min_bytes=int(qf.get("giant_data_dump_min_bytes", 512_000)),
        giant_data_dump_min_rejected_ratio=float(qf.get("giant_data_dump_min_rejected_ratio", 0.50)),
        giant_data_dump_max_bytes_per_fn=int(qf.get("giant_data_dump_max_bytes_per_fn", 32_768)),
    )


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def is_test_mbt_file(rel_path: str) -> bool:
    """Return True if `rel_path` is a MoonBit blackbox or whitebox test source file."""
    fname = rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return fname.endswith(("_test.mbt", "_wbtest.mbt")) or fname in _TEST_FILE_NAMES


def is_mbti_file(rel_path: str) -> bool:
    """Return True if `rel_path` is a MoonBit interface (`.mbti`, e.g. `pkg.generated.mbti`) file.

    `.mbti` files are compiler-generated public interface summaries and are STRICTLY exempt
    from `autogen`, `encoded_data`, and `dupe_lines` garbage filtering.
    """
    return rel_path.replace("\\", "/").lower().endswith(".mbti")


def compute_duplicate_line_ratio(source: str) -> tuple[float, int]:
    """Compute `(duplicate_line_ratio, non_empty_line_count)` over stripped non-empty lines."""
    non_empty = [ln.strip() for ln in _normalize_lf(source).splitlines() if ln.strip()]
    total = len(non_empty)
    if total == 0:
        return 0.0, 0
    unique = len(set(non_empty))
    return (total - unique) / total, total


def has_encoded_data_blob(source: str) -> bool:
    """OpenCoder-style detector for embedded base64/hex/byte-escape encoded payloads in source."""
    text = _normalize_lf(source)
    if not text:
        return False
    if _ENCODED_DATA_URI_RE.search(text):
        return True
    if _ENCODED_LONG_HEX_RE.search(text):
        return True
    if _ENCODED_HEX_ESCAPE_RUN_RE.search(text):
        return True
    for m_b64 in _ENCODED_BASE64_BLOB_RE.finditer(text):
        blob = m_b64.group(1)
        has_upper = any("A" <= c <= "Z" for c in blob)
        has_lower = any("a" <= c <= "z" for c in blob)
        has_digit = any("0" <= c <= "9" for c in blob)
        if has_upper and has_lower and has_digit and len(set(blob)) >= 16:
            return True
    if len(text) >= 512:
        esc_count = len(_ENCODED_HEX_ESCAPE_UNIT_RE.findall(text))
        if (esc_count * 4) / len(text) >= 0.30:
            return True
    return False


def is_deprecated_mbt_filename(rel_path: str) -> bool:
    """Return True if `rel_path` is named `deprecated.mbt` or `*_deprecated.mbt`."""
    fname = rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return fname == "deprecated.mbt" or fname.endswith("_deprecated.mbt")


def _skip_string_literal(text: str, quote_idx: int) -> tuple[str, int]:
    """Advance past a MoonBit double-quoted string literal starting at `quote_idx` (`"`),
    including nested `\\{ ... }` interpolations. Returns `(decoded_approx, end_idx)`.
    """
    n = len(text)
    i = quote_idx + 1
    chars: list[str] = []
    simple = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\", "'": "'", "0": "\0"}

    while i < n:
        c = text[i]
        if c == '"':
            return "".join(chars), i + 1
        if c == "\\":
            if i + 1 < n and text[i + 1] == "{":
                # Skip interpolation expression with balanced braces
                i += 2
                depth = 1
                while i < n and depth > 0:
                    ic = text[i]
                    if ic == "/" and i + 1 < n and text[i + 1] == "/":
                        nl = text.find("\n", i + 2)
                        i = n if nl == -1 else nl + 1
                        continue
                    if ic == '"':
                        _, i = _skip_string_literal(text, i)
                        continue
                    if ic == "{":
                        depth += 1
                    elif ic == "}":
                        depth -= 1
                    i += 1
                chars.append("{}")
                continue
            if i + 1 < n:
                esc = text[i + 1]
                if esc in simple:
                    chars.append(simple[esc])
                    i += 2
                    continue
                if esc == "x" and i + 3 < n:
                    hex_part = text[i + 2 : i + 4]
                    if all(h in "0123456789abcdefABCDEF" for h in hex_part):
                        chars.append(chr(int(hex_part, 16)))
                        i += 4
                        continue
                if esc == "u" and i + 2 < n and text[i + 2] == "{":
                    rb = text.find("}", i + 3)
                    if rb != -1 and 1 <= rb - (i + 3) <= 6:
                        hex_part = text[i + 3 : rb]
                        if all(h in "0123456789abcdefABCDEF" for h in hex_part):
                            cp = int(hex_part, 16)
                            if 0 <= cp <= 0x10FFFF:
                                chars.append(chr(cp))
                                i = rb + 1
                                continue
                chars.append(esc)
                i += 2
                continue
            i += 1
            continue
        chars.append(c)
        i += 1
    return "".join(chars), n


def _skip_char_literal(text: str, quote_idx: int) -> int:
    n = len(text)
    j = quote_idx + 1
    while j < n and j - quote_idx <= 12:
        if text[j] == "\\" and j + 1 < n:
            j += 2
            continue
        if text[j] == "'":
            return j + 1
        if text[j] == "\n":
            return quote_idx + 1
        j += 1
    return quote_idx + 1


def _read_multiline_pipe_literal(text: str, start_idx: int) -> tuple[str, int]:
    """Read consecutive `#|...` / `$|...` lines starting at `start_idx` (`#` or `$`)."""
    n = len(text)
    i = start_idx
    lines: list[str] = []
    while i < n:
        nl = text.find("\n", i + 2)
        seg_end = n if nl == -1 else nl
        lines.append(text[i + 2 : seg_end])
        if nl == -1:
            i = n
            break
        probe = nl + 1
        while probe < n and text[probe] in " \t":
            probe += 1
        if probe + 1 < n and text[probe] in ("#", "$") and text[probe + 1] == "|":
            i = probe
        else:
            i = nl
            break
    return "\n".join(lines), i


def _find_matching_brace(text: str, open_brace_idx: int) -> int:
    """Find index just past the matching `}` for `{` at `open_brace_idx`, safely skipping
    MoonBit strings, `#|` / `$|` raw multiline strings, char literals, and comments.
    """
    n = len(text)
    assert open_brace_idx < n and text[open_brace_idx] == "{"
    i = open_brace_idx + 1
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
        if c in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            _, i = _read_multiline_pipe_literal(text, i)
            continue
        if c == "b" and i + 1 < n and text[i + 1] in ('"', "'"):
            i += 1
            c = text[i]
        if c == '"':
            _, i = _skip_string_literal(text, i)
            continue
        if c == "'":
            i = _skip_char_literal(text, i)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        i += 1

    return i


def _find_matching_paren(text: str, open_paren_idx: int) -> int:
    """Find index just past matching `)` for `(` at `open_paren_idx`, skipping strings/comments."""
    n = len(text)
    assert open_paren_idx < n and text[open_paren_idx] == "("
    i = open_paren_idx + 1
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
        if c in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            _, i = _read_multiline_pipe_literal(text, i)
            continue
        if c == "b" and i + 1 < n and text[i + 1] in ('"', "'"):
            i += 1
            c = text[i]
        if c == '"':
            _, i = _skip_string_literal(text, i)
            continue
        if c == "'":
            i = _skip_char_literal(text, i)
            continue
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        i += 1

    return i


def _extract_snapshot_literals_in_test_body(test_block_src: str) -> list[int]:
    """Return UTF-8 byte lengths of all `inspect(..., content=...)` snapshot literals
    inside `test_block_src`.
    """
    sizes: list[int] = []
    n = len(test_block_src)

    for m_call in _INSPECT_CALL_RE.finditer(test_block_src):
        open_paren = m_call.end() - 1
        if open_paren >= n or test_block_src[open_paren] != "(":
            continue
        close_paren = _find_matching_paren(test_block_src, open_paren)
        call_slice = test_block_src[open_paren + 1 : max(open_paren + 1, close_paren - 1)]

        for m_content in _CONTENT_ARG_RE.finditer(call_slice):
            pos = m_content.end()
            clen = len(call_slice)
            while pos < clen and call_slice[pos] in " \t\n":
                pos += 1
            if pos >= clen:
                continue

            if call_slice[pos] == '"':
                decoded, _ = _skip_string_literal(call_slice, pos)
                sizes.append(len(decoded.encode("utf-8")))
            elif call_slice[pos] in ("#", "$") and pos + 1 < clen and call_slice[pos + 1] == "|":
                decoded, _ = _read_multiline_pipe_literal(call_slice, pos)
                sizes.append(len(decoded.encode("utf-8")))
            elif call_slice[pos] == "(":
                inner_end = _find_matching_paren(call_slice, pos)
                inner = call_slice[pos + 1 : max(pos + 1, inner_end - 1)]
                ip = 0
                ilen = len(inner)
                while ip < ilen and inner[ip] in " \t\n":
                    ip += 1
                if ip < ilen and inner[ip] == '"':
                    decoded, _ = _skip_string_literal(inner, ip)
                    sizes.append(len(decoded.encode("utf-8")))
                elif ip + 1 < ilen and inner[ip] in ("#", "$") and inner[ip + 1] == "|":
                    decoded, _ = _read_multiline_pipe_literal(inner, ip)
                    sizes.append(len(decoded.encode("utf-8")))

    return sizes


def truncate_oversized_snapshots(
    source: str,
    max_snapshot_literal_bytes: int = 1024,
) -> tuple[str, int]:
    """Safely drop individual top-level `test` blocks containing `inspect(..., content=...)`
    snapshot literals larger than `max_snapshot_literal_bytes` UTF-8 bytes.

    Dropping the enclosing `test` block (along with its attached docstrings/attributes and
    dedicated `///|` separator if no other declaration shares that block) preserves 100%
    MoonBit syntax validity and compilability without breaking snapshot string semantics.

    Returns `(cleaned_source, dropped_test_block_count)`.
    """
    text = _normalize_lf(source)
    if not text or "inspect" not in text or "content" not in text:
        return text, 0

    n = len(text)
    line_starts: list[int] = [0]
    for idx, ch in enumerate(text):
        if ch == "\n" and idx + 1 <= n:
            line_starts.append(idx + 1)

    def char_to_line_idx(cpos: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= cpos:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(0, hi)

    lines = text.splitlines(keepends=True)
    drop_spans: list[tuple[int, int]] = []
    scan_cursor = 0

    for m_test in _TOP_TEST_HEADER_RE.finditer(text):
        if m_test.start() < scan_cursor:
            continue
        open_brace = m_test.end() - 1
        close_after = _find_matching_brace(text, open_brace)
        scan_cursor = close_after

        test_slice = text[m_test.start() : close_after]
        snap_sizes = _extract_snapshot_literals_in_test_body(test_slice)
        if not any(sz > max_snapshot_literal_bytes for sz in snap_sizes):
            continue

        # Expand upward to include attached `///` docstrings, `#...` attributes, and
        # an immediately preceding `///|` separator if nothing else follows in this block.
        start_line = char_to_line_idx(m_test.start())
        end_pos = close_after
        while end_pos < n and text[end_pos] in " \t":
            end_pos += 1
        if end_pos < n and text[end_pos] == "\n":
            end_pos += 1

        attach_line = start_line
        while attach_line > 0:
            prev_stripped = lines[attach_line - 1].strip()
            if (
                prev_stripped.startswith("///")
                and not prev_stripped.startswith("///|")
            ) or prev_stripped.startswith("#") or prev_stripped.startswith("@alert"):
                attach_line -= 1
            else:
                break

        # Include preceding `///|` separator line when this `test` was right at the top of
        # its `///|` block and the next non-blank line after `end_pos` is EOF or another `///|`.
        if attach_line > 0 and lines[attach_line - 1].lstrip().startswith("///|"):
            rest_after = text[end_pos:].lstrip(" \t\n")
            if not rest_after or rest_after.startswith("///|"):
                attach_line -= 1
                while end_pos < n and text[end_pos] == "\n":
                    end_pos += 1

        span_start = line_starts[attach_line]
        drop_spans.append((span_start, end_pos))

    if not drop_spans:
        return text, 0

    rebuilt: list[str] = []
    cursor = 0
    for s_idx, e_idx in drop_spans:
        if s_idx > cursor:
            rebuilt.append(text[cursor:s_idx])
        cursor = max(cursor, e_idx)
    if cursor < n:
        rebuilt.append(text[cursor:])

    cleaned = re.sub(r"\n{3,}", "\n\n", "".join(rebuilt)).lstrip("\n")
    if cleaned and not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned, len(drop_spans)


def _strip_single_deprecated_decls(block_text: str) -> tuple[str, int]:
    """Strip `#deprecated` top-level declarations inside `block_text`."""
    lines = block_text.splitlines(keepends=True)
    if not any(_DEPRECATED_ATTR_RE.match(ln) for ln in lines):
        return block_text, 0

    full = "".join(lines)
    n = len(full)
    line_offsets: list[int] = [0]
    acc = 0
    for ln in lines:
        acc += len(ln)
        line_offsets.append(acc)

    # Check if this is a standard single-declaration `///|` block: if so, and it contains a
    # top-level `#deprecated` attribute, count top-level decl starts in the block.
    decl_line_indices = [
        idx for idx, ln in enumerate(lines) if _TOP_DECL_START_RE.match(ln)
    ]
    has_top_dep = any(_DEPRECATED_ATTR_RE.match(ln) for ln in lines)
    if has_top_dep and len(decl_line_indices) <= 1:
        return "", 1

    # Multi-declaration block (e.g. file without `///|` separators): drop each deprecated decl.
    drop_ranges: list[tuple[int, int]] = []
    removed = 0
    i = 0
    num_lines = len(lines)
    while i < num_lines:
        if not _DEPRECATED_ATTR_RE.match(lines[i]):
            i += 1
            continue

        # Walk backward to capture attached docstrings / attributes
        start_ln = i
        while start_ln > 0:
            prev_s = lines[start_ln - 1].strip()
            if (
                (prev_s.startswith("///") and not prev_s.startswith("///|"))
                or prev_s.startswith("#")
                or prev_s.startswith("@alert")
            ):
                start_ln -= 1
            else:
                break

        # Walk forward past attributes/docstrings to find the declaration header & body
        decl_ln = i + 1
        while decl_ln < num_lines:
            cur_s = lines[decl_ln].strip()
            if not cur_s or cur_s.startswith("//") or cur_s.startswith("#") or cur_s.startswith("@alert"):
                decl_ln += 1
            else:
                break

        if decl_ln >= num_lines:
            drop_ranges.append((line_offsets[start_ln], n))
            removed += 1
            break

        decl_char_start = line_offsets[decl_ln]
        # Scan from decl_char_start to either `{ ... }` body end or newline if bodiless decl
        probe = decl_char_start
        end_char = line_offsets[decl_ln + 1]
        paren_depth = 0
        found_brace = False
        while probe < n:
            ch = full[probe]
            if ch == '"':
                _, probe = _skip_string_literal(full, probe)
                continue
            if ch == "'":
                probe = _skip_char_literal(full, probe)
                continue
            if ch == "/" and probe + 1 < n and full[probe + 1] == "/":
                nl = full.find("\n", probe + 2)
                probe = n if nl == -1 else nl + 1
                if paren_depth == 0:
                    end_char = probe
                    break
                continue
            if ch in "([":
                paren_depth += 1
            elif ch in ")]" and paren_depth > 0:
                paren_depth -= 1
            elif ch == "{" and paren_depth == 0:
                end_char = _find_matching_brace(full, probe)
                while end_char < n and full[end_char] in " \t":
                    end_char += 1
                if end_char < n and full[end_char] == "\n":
                    end_char += 1
                found_brace = True
                break
            elif ch == "\n" and paren_depth == 0:
                # Look ahead across blank/indented continuation lines (e.g. `) ->\n  Int {`) for `{`
                la = probe + 1
                while la < n and full[la] in " \t":
                    la += 1
                if la < n and (full[la] == "{" or full.startswith("->", la) or full.startswith("raise", la) or full.startswith("where", la)):
                    probe += 1
                    continue
                end_char = probe + 1
                break
            probe += 1

        if not found_brace and end_char < line_offsets[decl_ln + 1]:
            end_char = line_offsets[decl_ln + 1]

        while end_char < n and full[end_char] == "\n":
            end_char += 1

        drop_ranges.append((line_offsets[start_ln], end_char))
        removed += 1
        # Advance line cursor past `end_char`
        while i < num_lines and line_offsets[i] < end_char:
            i += 1

    if not drop_ranges:
        return block_text, 0

    out_parts: list[str] = []
    cur = 0
    for s_pos, e_pos in drop_ranges:
        if s_pos > cur:
            out_parts.append(full[cur:s_pos])
        cur = max(cur, e_pos)
    if cur < n:
        out_parts.append(full[cur:])
    return "".join(out_parts), removed


def strip_deprecated_blocks(source: str) -> tuple[str, int]:
    """Cleanly strip `#deprecated` top-level `///|` blocks (and standalone `#deprecated`
    declarations in files without `///|` separators) from MoonBit `.mbt` text.

    Returns `(cleaned_source, stripped_count)`.
    """
    text = _normalize_lf(source)
    if "deprecated" not in text:
        return text, 0

    # Split into `///|` top-level segments while keeping each `///|` header attached
    lines = text.splitlines(keepends=True)
    segments: list[str] = []
    cur_buf: list[str] = []
    for idx, ln in enumerate(lines):
        if idx > 0 and ln.lstrip(" \t").startswith("///|"):
            segments.append("".join(cur_buf))
            cur_buf = [ln]
        else:
            cur_buf.append(ln)
    if cur_buf:
        segments.append("".join(cur_buf))

    kept_segments: list[str] = []
    stripped_total = 0
    for seg in segments:
        cleaned_seg, count = _strip_single_deprecated_decls(seg)
        stripped_total += count
        if cleaned_seg.strip():
            kept_segments.append(cleaned_seg)

    if stripped_total == 0:
        return text, 0

    joined = "".join(kept_segments)
    joined = re.sub(r"\n{3,}", "\n\n", joined).lstrip("\n")
    if joined and not joined.endswith("\n"):
        joined += "\n"
    return joined, stripped_total


def _lex_for_heuristics(source: str, *, strip_pkg_qualifiers: bool = False) -> list[_HeuristicToken]:
    """Lightweight MoonBit 1.0 lexer for literal-density and template MinHash computation."""
    text = _normalize_lf(source)
    n = len(text)
    i = 0
    tokens: list[_HeuristicToken] = []
    prev_allows_unary_minus = True

    while i < n:
        ch = text[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            prev_allows_unary_minus = True
            i += 1
            continue
        if ch == ";":
            tokens.append(_HeuristicToken("SEP", ";"))
            prev_allows_unary_minus = True
            i += 1
            continue
        if ch == ",":
            tokens.append(_HeuristicToken("SEP", ","))
            prev_allows_unary_minus = True
            i += 1
            continue

        # Comments
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            prev_allows_unary_minus = True
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end_c = text.find("*/", i + 2)
            i = n if end_c == -1 else end_c + 2
            continue

        # Multiline `#|` or `$|` strings
        if ch in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            ml_val, i = _read_multiline_pipe_literal(text, i)
            tokens.append(_HeuristicToken("STR", ml_val))
            prev_allows_unary_minus = False
            continue

        # Attributes (`#derive(...)`, `#deprecated(...)`)
        if ch == "#" and i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "["):
            nl = text.find("\n", i + 1)
            prev_allows_unary_minus = True
            i = n if nl == -1 else nl + 1
            continue

        # Byte literal `b'...'` or byte string literal `b"..."`
        if ch == "b" and i + 1 < n and text[i + 1] in ('"', "'"):
            if text[i + 1] == "'":
                end_b = _skip_char_literal(text, i + 1)
                tokens.append(_HeuristicToken("BYTE", text[i:end_b]))
                i = end_b
            else:
                decoded_b, end_b = _skip_string_literal(text, i + 1)
                # Large embedded `b"\x00\x01..."` byte blobs represent N byte entries
                byte_units = max(1, len(decoded_b) // 2) if len(decoded_b) >= 16 else 1
                for _ in range(byte_units):
                    tokens.append(_HeuristicToken("BYTE", 'b"..."'))
                i = end_b
            prev_allows_unary_minus = False
            continue

        # String literal
        if ch == '"':
            decoded_s, i = _skip_string_literal(text, i)
            tokens.append(_HeuristicToken("STR", decoded_s))
            prev_allows_unary_minus = False
            continue

        # Char literal
        if ch == "'":
            end_c = _skip_char_literal(text, i)
            if end_c > i + 1:
                tokens.append(_HeuristicToken("CHAR", text[i:end_c]))
                prev_allows_unary_minus = False
                i = end_c
                continue

        # Negative numeric literal `-123` in value position (e.g. `[-1, -2, ...]`)
        if ch == "-" and prev_allows_unary_minus and i + 1 < n and text[i + 1].isdigit():
            j = i + 1
            if text[j] == "0" and j + 1 < n and text[j + 1] in "xXbBoO":
                j += 2
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
            else:
                while j < n and (text[j].isdigit() or text[j] == "_"):
                    j += 1
                if j < n and text[j] == "." and (j + 1 >= n or text[j + 1] != "."):
                    after = text[j + 1] if j + 1 < n else ""
                    if not (after and (after.isalpha() or after == "_") and after not in "eEfF"):
                        j += 1
                        while j < n and (text[j].isdigit() or text[j] == "_"):
                            j += 1
                if j < n and text[j] in "eE":
                    k = j + 1
                    if k < n and text[k] in "+-":
                        k += 1
                    if k < n and text[k].isdigit():
                        j = k + 1
                        while j < n and (text[j].isdigit() or text[j] == "_"):
                            j += 1
                while j < n and text[j] in "LlUuNnFf":
                    j += 1
            tokens.append(_HeuristicToken("NUM", text[i:j]))
            prev_allows_unary_minus = False
            i = j
            continue

        # Positive numeric literal
        if ch.isdigit():
            j = i
            if ch == "0" and j + 1 < n and text[j + 1] in "xXbBoO":
                j += 2
                while j < n and (text[j].isalnum() or text[j] == "_"):
                    j += 1
            else:
                while j < n and (text[j].isdigit() or text[j] == "_"):
                    j += 1
                if j < n and text[j] == "." and (j + 1 >= n or text[j + 1] != "."):
                    after = text[j + 1] if j + 1 < n else ""
                    if not (after and (after.isalpha() or after == "_") and after not in "eEfF"):
                        j += 1
                        while j < n and (text[j].isdigit() or text[j] == "_"):
                            j += 1
                if j < n and text[j] in "eE":
                    k = j + 1
                    if k < n and text[k] in "+-":
                        k += 1
                    if k < n and text[k].isdigit():
                        j = k + 1
                        while j < n and (text[j].isdigit() or text[j] == "_"):
                            j += 1
                while j < n and text[j] in "LlUuNnFf":
                    j += 1
            tokens.append(_HeuristicToken("NUM", text[i:j]))
            prev_allows_unary_minus = False
            i = j
            continue

        # Package qualifier `@pkg.fn`
        if ch == "@" and i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "_"):
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] in "_/-"):
                j += 1
            if strip_pkg_qualifiers and j < n and text[j] == ".":
                i = j + 1
                continue
            tokens.append(_HeuristicToken("IDENT", text[i:j]))
            prev_allows_unary_minus = False
            i = j
            continue

        # Identifier or keyword
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            ident = text[i:j]
            tokens.append(_HeuristicToken("IDENT", ident))
            prev_allows_unary_minus = ident in ("return", "raise", "if", "match", "while", "in")
            i = j
            continue

        if ch in "([{":
            tokens.append(_HeuristicToken("BRACKET", ch))
            prev_allows_unary_minus = True
            i += 1
            continue
        if ch in ")]}":
            tokens.append(_HeuristicToken("BRACKET", ch))
            prev_allows_unary_minus = False
            i += 1
            continue

        # Multi-character or single-character operator
        two = text[i : i + 2]
        if two in ("->", "=>", "|>", "==", "!=", "<=", ">=", "&&", "||", "::", ".."):
            tokens.append(_HeuristicToken("OP", two))
            prev_allows_unary_minus = True
            i += 2
            continue

        tokens.append(_HeuristicToken("OP", ch))
        prev_allows_unary_minus = ch in "=+-*/%&|^<>!:"
        i += 1

    return tokens


def compute_numeric_byte_literal_ratio(source: str) -> tuple[float, int]:
    """Compute `(literal_ratio, effective_token_count)` where `effective_token_count`
    excludes list/statement separators `,` and `;` so array lookup tables like
    `let lut = [0, 1, 2, ...]` are accurately scored by their non-separator tokens.
    """
    lexed = [t for t in _lex_for_heuristics(source) if t.kind != "SEP"]
    total = len(lexed)
    if total == 0:
        return 0.0, 0
    lit_count = sum(1 for t in lexed if t.kind in ("NUM", "BYTE"))
    return lit_count / total, total


def compute_gzip_ratio(raw_bytes: bytes) -> float:
    """Compute deterministic Gzip compression ratio `len(compressed) / len(raw_bytes)`."""
    if not raw_bytes:
        return 1.0
    compressed = gzip.compress(raw_bytes, compresslevel=6, mtime=0)
    return len(compressed) / len(raw_bytes)


def audit_source_file(
    rel_path: str,
    content: str,
    config: HeuristicFilterConfig | None = None,
) -> FileHeuristicAudit:
    """Run Gate 2 file-level heuristics on a single MoonBit `.mbt` file.

    Red-line exemptions:
      - `.mbti` interface files (including `pkg.generated.mbti`) are NEVER subjected to
        `autogen`, `encoded_data`, or `dupe_lines` filtering.
      - `*_test.mbt` / `*_wbtest.mbt` test files are NEVER downsampled or rejected for
        high assertion density (`dupe_lines`) or numeric test vectors (`numeric_literal_ratio`).
    """
    cfg = config or HeuristicFilterConfig()
    rel_posix = rel_path.replace("\\", "/").lstrip("/")
    is_test_file = is_test_mbt_file(rel_posix)

    if is_mbti_file(rel_posix):
        normalized_mbti = _normalize_lf(content)
        mbti_bytes = normalized_mbti.encode("utf-8")
        if not normalized_mbti.strip():
            return FileHeuristicAudit(
                rel_path=rel_posix,
                accepted=False,
                reason="empty_file",
            )
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=True,
            reason="",
            cleaned_content=normalized_mbti,
            raw_bytes_len=len(mbti_bytes),
        )

    if is_deprecated_mbt_filename(rel_posix):
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="deprecated_file",
        )

    normalized = _normalize_lf(content)
    if not normalized.strip():
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="empty_file",
        )

    raw_bytes = normalized.encode("utf-8")
    if len(raw_bytes) > cfg.max_file_bytes:
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="exceeds_max_file_bytes",
            raw_bytes_len=len(raw_bytes),
        )

    cleaned, stripped_dep = strip_deprecated_blocks(normalized)
    cleaned, dropped_snaps = truncate_oversized_snapshots(
        cleaned,
        max_snapshot_literal_bytes=cfg.max_snapshot_literal_bytes,
    )

    if not cleaned.strip():
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="empty_after_cleaning",
            raw_bytes_len=len(raw_bytes),
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    cleaned_bytes = cleaned.encode("utf-8")
    lines = cleaned.splitlines()
    max_line_chars = max((len(ln) for ln in lines), default=0)
    avg_line_chars = (sum(len(ln) for ln in lines) / len(lines)) if lines else 0.0

    if max_line_chars > cfg.max_single_line_chars:
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="exceeds_max_single_line_chars",
            cleaned_content=cleaned,
            raw_bytes_len=len(cleaned_bytes),
            max_line_chars=max_line_chars,
            avg_line_chars=avg_line_chars,
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    if avg_line_chars > cfg.max_avg_line_chars:
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="exceeds_max_avg_line_chars",
            cleaned_content=cleaned,
            raw_bytes_len=len(cleaned_bytes),
            max_line_chars=max_line_chars,
            avg_line_chars=avg_line_chars,
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    lit_ratio, tok_count = compute_numeric_byte_literal_ratio(cleaned)
    if (
        not is_test_file
        and tok_count >= cfg.min_tokens_for_literal_ratio
        and lit_ratio > cfg.max_numeric_literal_ratio
    ):
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="excessive_numeric_or_byte_literals",
            cleaned_content=cleaned,
            raw_bytes_len=len(cleaned_bytes),
            max_line_chars=max_line_chars,
            avg_line_chars=avg_line_chars,
            numeric_literal_ratio=lit_ratio,
            token_count=tok_count,
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    if cfg.enable_encoded_data_filter and not is_test_file and has_encoded_data_blob(cleaned):
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="encoded_data",
            cleaned_content=cleaned,
            raw_bytes_len=len(cleaned_bytes),
            max_line_chars=max_line_chars,
            avg_line_chars=avg_line_chars,
            numeric_literal_ratio=lit_ratio,
            token_count=tok_count,
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    gz_ratio = compute_gzip_ratio(cleaned_bytes)
    dupe_ratio, non_empty_lines = compute_duplicate_line_ratio(cleaned)
    if not is_test_file and len(cleaned_bytes) >= cfg.min_gzip_check_bytes and gz_ratio < cfg.min_gzip_ratio:
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="low_gzip_ratio",
            cleaned_content=cleaned,
            raw_bytes_len=len(cleaned_bytes),
            max_line_chars=max_line_chars,
            avg_line_chars=avg_line_chars,
            gzip_ratio=gz_ratio,
            numeric_literal_ratio=lit_ratio,
            duplicate_line_ratio=dupe_ratio,
            token_count=tok_count,
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    if (
        not is_test_file
        and non_empty_lines >= cfg.min_lines_for_duplicate_line_check
        and dupe_ratio > cfg.max_duplicate_line_ratio
    ):
        return FileHeuristicAudit(
            rel_path=rel_posix,
            accepted=False,
            reason="excessive_duplicate_lines",
            cleaned_content=cleaned,
            raw_bytes_len=len(cleaned_bytes),
            max_line_chars=max_line_chars,
            avg_line_chars=avg_line_chars,
            gzip_ratio=gz_ratio,
            numeric_literal_ratio=lit_ratio,
            duplicate_line_ratio=dupe_ratio,
            token_count=tok_count,
            stripped_deprecated_blocks=stripped_dep,
            dropped_oversized_snapshot_tests=dropped_snaps,
        )

    return FileHeuristicAudit(
        rel_path=rel_posix,
        accepted=True,
        reason="",
        cleaned_content=cleaned,
        raw_bytes_len=len(cleaned_bytes),
        max_line_chars=max_line_chars,
        avg_line_chars=avg_line_chars,
        gzip_ratio=gz_ratio,
        numeric_literal_ratio=lit_ratio,
        duplicate_line_ratio=dupe_ratio,
        token_count=tok_count,
        stripped_deprecated_blocks=stripped_dep,
        dropped_oversized_snapshot_tests=dropped_snaps,
    )


def _strip_inline_test_blocks(source: str) -> str:
    """Remove top-level `test { ... }` blocks when measuring non-test business logic."""
    text = _normalize_lf(source)
    if "test" not in text:
        return text

    spans: list[tuple[int, int]] = []
    cursor = 0
    for m in _TOP_TEST_HEADER_RE.finditer(text):
        if m.start() < cursor:
            continue
        open_b = m.end() - 1
        close_b = _find_matching_brace(text, open_b)
        cursor = close_b
        spans.append((m.start(), close_b))

    if not spans:
        return text

    parts: list[str] = []
    pos = 0
    for s_idx, e_idx in spans:
        if s_idx > pos:
            parts.append(text[pos:s_idx])
        pos = max(pos, e_idx)
    if pos < len(text):
        parts.append(text[pos:])
    return "".join(parts)


def count_effective_business_lines(source: str) -> int:
    """Count non-blank, non-comment business lines in a non-test MoonBit source string."""
    no_tests = _strip_inline_test_blocks(source)
    count = 0
    in_block_comment = False

    for raw_ln in no_tests.splitlines():
        s = raw_ln.strip()
        if not s:
            continue
        if in_block_comment:
            end_c = s.find("*/")
            if end_c == -1:
                continue
            in_block_comment = False
            s = s[end_c + 2 :].strip()
            if not s:
                continue
        while s.startswith("/*"):
            end_c = s.find("*/", 2)
            if end_c == -1:
                in_block_comment = True
                s = ""
                break
            s = s[end_c + 2 :].strip()
        if not s or s.startswith("//"):
            continue
        count += 1

    return count


def _build_template_minhash(
    source: str,
    *,
    num_perm: int = 128,
    shingle_tokens: int = 3,
) -> MinHash | None:
    toks = _lex_for_heuristics(source, strip_pkg_qualifiers=True)
    vals = [f"{t.kind}:{t.value}" for t in toks if t.kind != "SEP"]
    if not vals:
        return None
    k = max(1, min(shingle_tokens, len(vals)))
    shingles = {
        " ".join(vals[i : i + k]).encode("utf-8")
        for i in range(len(vals) - k + 1)
    }
    mh = MinHash(num_perm=num_perm, seed=1)
    for sh in sorted(shingles):
        mh.update(sh)
    return mh


def _is_stub_function_body(body_src: str) -> bool:
    """Return True if a function body `{ ... }` is an unfinished `abort`/`panic`/`todo` stub."""
    inner = body_src.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    if not inner:
        return False
    if inner == "...":
        return True

    toks = [t for t in _lex_for_heuristics(inner, strip_pkg_qualifiers=True) if t.kind != "SEP"]
    if not toks:
        return False

    n = len(toks)
    has_control_flow = any(
        t.kind == "IDENT" and t.value in ("if", "match", "guard", "for", "while", "loop")
        for t in toks
    )

    for idx, tok in enumerate(toks):
        if tok.kind != "IDENT":
            continue
        # `panic()` / `panic!()` / `todo()` is always an unimplemented stub
        if tok.value in ("panic", "todo"):
            if idx + 1 < n and (
                (toks[idx + 1].kind == "BRACKET" and toks[idx + 1].value == "(")
                or (toks[idx + 1].kind == "OP" and toks[idx + 1].value == "!")
            ):
                return True

        # `abort(...)` / `abort!(...)`: stub if message mentions todo/unimplemented/etc.,
        # OR if the function has no control flow and few tokens (pure `abort("...")` body).
        if tok.value == "abort":
            next_idx = idx + 1
            if next_idx < n and toks[next_idx].kind == "OP" and toks[next_idx].value == "!":
                next_idx += 1
            if next_idx < n and toks[next_idx].kind == "BRACKET" and toks[next_idx].value == "(":
                arg_str = toks[next_idx + 1].value if (next_idx + 1 < n and toks[next_idx + 1].kind == "STR") else ""
                if _STUB_MESSAGE_RE.search(arg_str):
                    return True
                if not has_control_flow and n <= 8:
                    return True

    return False


def count_functions_and_stubs(source: str) -> tuple[int, int]:
    """Count `(total_functions, stub_functions)` across top-level `fn` definitions."""
    text = _strip_inline_test_blocks(source)
    n = len(text)
    total_fns = 0
    stub_fns = 0
    cursor = 0

    for m_fn in _TOP_FN_HEADER_RE.finditer(text):
        if m_fn.start() < cursor:
            continue

        # Locate opening `{` of the function body (skipping params, return type, `raise` clause)
        probe = m_fn.end()
        paren_depth = 0
        brack_depth = 0
        body_open = -1

        while probe < n:
            c = text[probe]
            if c == "/" and probe + 1 < n and text[probe + 1] == "/":
                nl = text.find("\n", probe + 2)
                probe = n if nl == -1 else nl + 1
                continue
            if c == '"':
                _, probe = _skip_string_literal(text, probe)
                continue
            if c == "'":
                probe = _skip_char_literal(text, probe)
                continue
            if c == "(":
                paren_depth += 1
            elif c == ")" and paren_depth > 0:
                paren_depth -= 1
            elif c == "[":
                brack_depth += 1
            elif c == "]" and brack_depth > 0:
                brack_depth -= 1
            elif paren_depth == 0 and brack_depth == 0:
                if c == "{":
                    body_open = probe
                    break
                if c == "=" and probe + 1 < n and text[probe + 1] not in ("=", ">"):
                    # `extern` / stub `= "..."` declaration without `{ ... }` body
                    break
            probe += 1

        if body_open == -1:
            continue

        body_close = _find_matching_brace(text, body_open)
        cursor = body_close
        total_fns += 1
        if _is_stub_function_body(text[body_open:body_close]):
            stub_fns += 1

    return total_fns, stub_fns


def _coerce_file_pairs(
    files: Sequence[CandidateFileInput | tuple[str, str]] | Mapping[str, str],
) -> list[tuple[str, str]]:
    if isinstance(files, Mapping):
        return sorted((str(k), str(v)) for k, v in files.items())
    out: list[tuple[str, str]] = []
    for item in files:
        if isinstance(item, CandidateFileInput):
            out.append((item.rel_path, item.content))
        else:
            rel, content = item
            out.append((str(rel), str(content)))
    return sorted(out, key=lambda kv: kv[0])


def audit_module_heuristics(
    files: Sequence[CandidateFileInput | tuple[str, str]] | Mapping[str, str],
    config: HeuristicFilterConfig | None = None,
    *,
    allow_small_curated: bool = False,
) -> ModuleHeuristicAudit:
    """Run Gate 2 file-level and module-level heuristics across a MoonBit module's files."""
    cfg = config or HeuristicFilterConfig()
    pairs = _coerce_file_pairs(files)

    accepted_audits: list[FileHeuristicAudit] = []
    rejected_audits: list[FileHeuristicAudit] = []
    total_raw_mbt_bytes = 0
    raw_test_file_count = 0
    raw_inline_test_blocks = 0
    data_dump_rejected_bytes = 0
    _DATA_DUMP_REASONS = frozenset(
        {
            "exceeds_max_file_bytes",
            "excessive_numeric_or_byte_literals",
            "encoded_data",
            "low_gzip_ratio",
            "excessive_duplicate_lines",
            "exceeds_max_single_line_chars",
            "exceeds_max_avg_line_chars",
        }
    )

    for rel_path, raw_content in pairs:
        rel_posix = rel_path.replace("\\", "/").lstrip("/")
        if not rel_posix.lower().endswith(".mbt"):
            continue
        raw_b_len = len(_normalize_lf(raw_content).encode("utf-8"))
        total_raw_mbt_bytes += raw_b_len
        if is_test_mbt_file(rel_posix):
            raw_test_file_count += 1
        elif "test" in raw_content:
            raw_inline_test_blocks += len(_TOP_TEST_HEADER_RE.findall(_normalize_lf(raw_content)))
        f_audit = audit_source_file(rel_posix, raw_content, config=cfg)
        if f_audit.accepted:
            accepted_audits.append(f_audit)
        else:
            rejected_audits.append(f_audit)
            if f_audit.reason in _DATA_DUMP_REASONS:
                data_dump_rejected_bytes += raw_b_len

    non_test_audits = [a for a in accepted_audits if not is_test_mbt_file(a.rel_path)]
    is_zero_test_repo = (raw_test_file_count == 0 and raw_inline_test_blocks == 0)

    # Check 0: Giant zero-test constant / font-table dump repositories (e.g. `gmlewis/mbt-fonts-*`)
    if (
        is_zero_test_repo
        and cfg.giant_data_dump_min_bytes > 0
        and total_raw_mbt_bytes >= cfg.giant_data_dump_min_bytes
    ):
        rejected_data_ratio = data_dump_rejected_bytes / max(1, total_raw_mbt_bytes)
        acc_total_toks = sum(a.token_count for a in non_test_audits)
        acc_weighted_num = (
            sum(a.numeric_literal_ratio * a.token_count for a in non_test_audits) / acc_total_toks
            if acc_total_toks > 0
            else 0.0
        )
        acc_fns = sum(count_functions_and_stubs(a.cleaned_content)[0] for a in non_test_audits)
        bytes_per_fn = (
            total_raw_mbt_bytes / acc_fns if acc_fns > 0 else float(total_raw_mbt_bytes)
        )
        if (
            rejected_data_ratio >= cfg.giant_data_dump_min_rejected_ratio
            or acc_weighted_num > 0.35
            or bytes_per_fn > cfg.giant_data_dump_max_bytes_per_fn
        ):
            return ModuleHeuristicAudit(
                accepted=False,
                reason="giant_zero_test_data_table_dump",
                non_template_business_lines=0,
                total_functions=acc_fns,
                accepted_files=tuple(accepted_audits),
                rejected_files=tuple(rejected_audits),
            )

    if not accepted_audits:
        return ModuleHeuristicAudit(
            accepted=False,
            reason=(rejected_audits[0].reason if len(rejected_audits) == 1 else "no_valid_mbt_files"),
            accepted_files=(),
            rejected_files=tuple(rejected_audits),
        )

    combined_non_test = "\n".join(
        _strip_inline_test_blocks(a.cleaned_content) for a in non_test_audits
    )
    business_lines = sum(count_effective_business_lines(a.cleaned_content) for a in non_test_audits)

    total_fns = 0
    stub_fns = 0
    for a in non_test_audits:
        f_cnt, s_cnt = count_functions_and_stubs(a.cleaned_content)
        total_fns += f_cnt
        stub_fns += s_cnt
    stub_ratio = (stub_fns / total_fns) if total_fns > 0 else 0.0

    # Check 1: MinHash Jaccard similarity against canonical `moon new` scaffolds
    max_tpl_jaccard = 0.0
    matched_tpl = ""
    mod_mh = _build_template_minhash(
        combined_non_test,
        num_perm=cfg.minhash_num_perm,
        shingle_tokens=cfg.template_shingle_tokens,
    )
    if mod_mh is not None:
        for tpl_name, tpl_src in _CANONICAL_MOON_NEW_TEMPLATES.items():
            tpl_mh = _build_template_minhash(
                tpl_src,
                num_perm=cfg.minhash_num_perm,
                shingle_tokens=cfg.template_shingle_tokens,
            )
            if tpl_mh is None:
                continue
            jac = float(mod_mh.jaccard(tpl_mh))
            if jac > max_tpl_jaccard:
                max_tpl_jaccard = jac
                matched_tpl = tpl_name

    if max_tpl_jaccard > cfg.template_jaccard_threshold:
        return ModuleHeuristicAudit(
            accepted=False,
            reason="moon_new_template_clone",
            non_template_business_lines=business_lines,
            max_template_jaccard=max_tpl_jaccard,
            matched_template_name=matched_tpl,
            total_functions=total_fns,
            stub_functions=stub_fns,
            stub_fn_ratio=stub_ratio,
            accepted_files=tuple(accepted_audits),
            rejected_files=tuple(rejected_audits),
        )

    # Check 2: Stub-heavy half-finished modules (`> 20%` functions with `abort`/`panic` stubs)
    if total_fns > 0 and stub_ratio > cfg.max_stub_fn_ratio:
        return ModuleHeuristicAudit(
            accepted=False,
            reason="excessive_abort_stubs",
            non_template_business_lines=business_lines,
            max_template_jaccard=max_tpl_jaccard,
            matched_template_name=matched_tpl,
            total_functions=total_fns,
            stub_functions=stub_fns,
            stub_fn_ratio=stub_ratio,
            accepted_files=tuple(accepted_audits),
            rejected_files=tuple(rejected_audits),
        )

    # Check 3: Minimum effective non-template business lines (`< 30` unless `allow_small_curated`)
    if not allow_small_curated and business_lines < cfg.min_non_template_lines:
        return ModuleHeuristicAudit(
            accepted=False,
            reason="below_min_non_template_lines",
            non_template_business_lines=business_lines,
            max_template_jaccard=max_tpl_jaccard,
            matched_template_name=matched_tpl,
            total_functions=total_fns,
            stub_functions=stub_fns,
            stub_fn_ratio=stub_ratio,
            accepted_files=tuple(accepted_audits),
            rejected_files=tuple(rejected_audits),
        )

    return ModuleHeuristicAudit(
        accepted=True,
        reason="",
        non_template_business_lines=business_lines,
        max_template_jaccard=max_tpl_jaccard,
        matched_template_name=matched_tpl,
        total_functions=total_fns,
        stub_functions=stub_fns,
        stub_fn_ratio=stub_ratio,
        accepted_files=tuple(accepted_audits),
        rejected_files=tuple(rejected_audits),
    )


def audit_module_directory(
    module_dir: Path,
    config: HeuristicFilterConfig | None = None,
    *,
    allow_small_curated: bool = False,
) -> ModuleHeuristicAudit:
    """Convenience wrapper running `audit_module_heuristics` on an unpacked module directory."""
    mod_root = module_dir.resolve()
    pairs: list[tuple[str, str]] = []
    for fpath in iter_project_files(mod_root, suffixes=(".mbt",)):
        rel_posix = fpath.resolve().relative_to(mod_root).as_posix()
        pairs.append((rel_posix, read_text_bom_safe(fpath)))
    return audit_module_heuristics(
        pairs,
        config=config,
        allow_small_curated=allow_small_curated,
    )
