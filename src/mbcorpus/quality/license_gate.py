"""Compound SPDX expression evaluator, physical LICENSE/NOTICE verifier, and transitive dependency gate."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Iterable, Literal, Mapping

from license_expression import (
    AND,
    OR,
    ExpressionError,
    LicenseSymbol,
    LicenseWithExceptionSymbol,
    get_spdx_licensing,
)
import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)

SpdxCategory = Literal["permissive", "share_alike", "rejected"]

AuditStatus = Literal[
    "permissive",
    "share_alike",
    "quarantined_missing_license",
    "quarantined_unfilled_template",
    "quarantined_copyleft_dep",
    "rejected_contradiction",
    "rejected_spdx",
]

DEFAULT_LICENSES_CONFIG: Path = get_config_path("licenses.yaml")
HEADER_SCAN_LINES: int = 30

DEFAULT_COPYLEFT_TEXT_PATTERNS: tuple[str, ...] = (
    "GNU GENERAL PUBLIC LICENSE",
    "GNU AFFERO GENERAL PUBLIC LICENSE",
    "GNU LESSER GENERAL PUBLIC LICENSE",
    "GNU LIBRARY GENERAL PUBLIC LICENSE",
    "Mozilla Public License",
    "Creative Commons Attribution-ShareAlike",
)

_NON_PROSE_LICENSE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".mbt",
        ".mbti",
        ".mbtx",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".lock",
        ".wasm",
        ".wat",
        ".js",
        ".mjs",
        ".cjs",
        ".ts",
        ".py",
        ".rs",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".go",
        ".sh",
        ".ps1",
        ".bat",
        ".cmd",
    }
)

_LICENSE_FILENAME_RE = re.compile(
    r"^(?:LICENSE|LICENCE|COPYING|UNLICENSE)(?:$|[._-][A-Za-z0-9._-]+$)",
    re.IGNORECASE,
)
_NOTICE_FILENAME_RE = re.compile(
    r"^NOTICE(?:$|[._-][A-Za-z0-9._-]+$)",
    re.IGNORECASE,
)
_LICENSEREF_RE = re.compile(r"^LicenseRef-[A-Za-z0-9.-]+$")

_COPYRIGHT_START_RE = re.compile(
    r"^(?:Copyright\b|©|\([cC]\)\s*(?:19|20)\d{2}\b)",
    re.IGNORECASE,
)
_COPYRIGHT_YEAR_OR_SYMBOL_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}\b|(?:\([cC]\)|©)\s*\S+)",
)

# Explicit permissive grant phrases that accompany historical BSD / MIT / fdlibm / Apache
# "Copyright ... All rights reserved." lines (as opposed to standalone proprietary headers).
_PERMISSIVE_GRANT_COMPANION_RE = re.compile(
    r"(?:"
    r"redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms"
    r"|governed\s+by\s+a\s+bsd[- ]style\s+license"
    r"|\bbsd[- ](?:2|3)[- ]clause\b"
    r"|permission\s+is\s+hereby\s+granted,\s*free\s+of\s+charge"
    r"|permission\s+to\s+use,\s*copy,\s*modify,\s*and\s*(?:/or\s*)?distribute"
    r"|licensed\s+under\s+the\s+apache\s+license"
    r"|apache\s+license,?\s*version\s+2\.0"
    r"|mulan\s+permissive\s+software\s+license"
    r"|spdx-license-identifier:\s*(?:mit|apache-2\.0|bsd-[23]-clause|isc|0bsd|zlib|mulanpsl-2\.0)"
    r")",
    re.IGNORECASE | re.DOTALL,
)
_STANDALONE_ALL_RIGHTS_RESERVED_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:all\s+rights\s+reserved\.?)[ \t]*$"
)

_PLACEHOLDER_TOKEN_RE = re.compile(
    r"(\[\s*(?:yyyy|year|name[^\]]*|fullname|copyright[^\]]*|owner[^\]]*)\s*\]"
    r"|<\s*(?:yyyy|year|name[^>]*|copyright[^>]*|owner[^>]*|organization[^>]*)\s*>)",
    re.IGNORECASE,
)

_COMMENT_PREFIX_STRIP_RE = re.compile(r"^\s*(?://+\|?|/\*+|\*+)\s*")
_COMMENT_SUFFIX_STRIP_RE = re.compile(r"\s*\*+/\s*$")


@dataclass(frozen=True)
class LicensePolicy:
    """Immutable SPDX and text-level verification policy loaded from `configs/licenses.yaml`."""

    permissive_spdx: frozenset[str]
    share_alike_spdx: frozenset[str]
    copyleft_or_restricted_spdx: frozenset[str]
    unfilled_template_markers: tuple[str, ...] = ("Copyright [yyyy] [name of copyright owner]",)
    forbidden_notice_patterns: tuple[str, ...] = (
        "All rights reserved",
        "MoonBit Public Source License",
        "Attribution-NonCommercial",
        "GNU GENERAL PUBLIC LICENSE",
        "GNU AFFERO GENERAL PUBLIC LICENSE",
    )
    copyleft_text_patterns: tuple[str, ...] = DEFAULT_COPYLEFT_TEXT_PATTERNS

    @property
    def permissive_lower(self) -> frozenset[str]:
        return frozenset(s.lower() for s in self.permissive_spdx)

    @property
    def share_alike_lower(self) -> frozenset[str]:
        return frozenset(s.lower() for s in self.share_alike_spdx)

    @property
    def restricted_lower(self) -> frozenset[str]:
        return frozenset(s.lower() for s in self.copyleft_or_restricted_spdx)

    @property
    def all_configured_lower(self) -> frozenset[str]:
        return self.permissive_lower | self.share_alike_lower | self.restricted_lower


@dataclass
class ModuleLicenseAudit:
    """Audit decision and extracted attribution artifacts for a single MoonBit module."""

    module_name: str
    version: str = ""
    module_dir: str = ""
    declared_spdx: str = ""
    normalized_spdx: str = ""
    spdx_category: SpdxCategory = "rejected"
    status: AuditStatus = "rejected_spdx"
    reasons: list[str] = field(default_factory=list)
    deps: list[str] = field(default_factory=list)
    contamination_chain: list[str] = field(default_factory=list)
    license_files: list[str] = field(default_factory=list)
    notice_files: list[str] = field(default_factory=list)
    copyright_lines: list[str] = field(default_factory=list)
    license_text: str = ""
    notice_text: str = ""
    repository: str = ""
    trusted_official_override: bool = False

    @property
    def dependency_chain(self) -> list[str]:
        """Alias for `contamination_chain`."""
        return self.contamination_chain

    @property
    def is_permissive(self) -> bool:
        return self.status == "permissive"

    @property
    def is_accepted(self) -> bool:
        return self.status in ("permissive", "share_alike")

    def to_dict(self, *, include_full_texts: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "module_name": self.module_name,
            "version": self.version,
            "module_dir": self.module_dir,
            "declared_spdx": self.declared_spdx,
            "normalized_spdx": self.normalized_spdx,
            "spdx_category": self.spdx_category,
            "status": self.status,
            "accepted_permissive": self.status == "permissive",
            "reasons": list(self.reasons),
            "deps": list(self.deps),
            "contamination_chain": list(self.contamination_chain),
            "license_files": list(self.license_files),
            "notice_files": list(self.notice_files),
            "copyright_lines": list(self.copyright_lines),
            "has_license_text": bool(self.license_text.strip()),
            "has_notice_text": bool(self.notice_text.strip()),
            "license_sha256": sha256_bytes(self.license_text.encode("utf-8")) if self.license_text else "",
            "repository": self.repository,
            "trusted_official_override": self.trusted_official_override,
        }
        if include_full_texts:
            payload["license_text"] = self.license_text
            payload["notice_text"] = self.notice_text
        return payload


@lru_cache(maxsize=1)
def _spdx_licensing() -> Any:
    return get_spdx_licensing()


@lru_cache(maxsize=8)
def _load_cached_policy(resolved_path: Path) -> LicensePolicy:
    raw_yaml = read_text_bom_safe(resolved_path)
    data = yaml.safe_load(raw_yaml) or {}
    return LicensePolicy(
        permissive_spdx=frozenset(str(x).strip() for x in data.get("permissive_spdx", []) if str(x).strip()),
        share_alike_spdx=frozenset(str(x).strip() for x in data.get("share_alike_spdx", []) if str(x).strip()),
        copyleft_or_restricted_spdx=frozenset(
            str(x).strip() for x in data.get("copyleft_or_restricted_spdx", []) if str(x).strip()
        ),
        unfilled_template_markers=tuple(
            str(x).strip() for x in data.get("unfilled_template_markers", []) if str(x).strip()
        ),
        forbidden_notice_patterns=tuple(
            str(x).strip() for x in data.get("forbidden_notice_patterns", []) if str(x).strip()
        ),
        copyleft_text_patterns=tuple(
            str(x).strip()
            for x in data.get("copyleft_text_patterns", DEFAULT_COPYLEFT_TEXT_PATTERNS)
            if str(x).strip()
        ),
    )


def load_license_policy(config_path: Path | None = None) -> LicensePolicy:
    """Load SPDX allow/share-alike/deny sets and notice verification patterns from YAML."""
    target = (config_path or DEFAULT_LICENSES_CONFIG).resolve()
    return _load_cached_policy(target)


def _is_valid_leaf_symbol(node: LicenseSymbol | LicenseWithExceptionSymbol, policy: LicensePolicy) -> bool:
    rendered = str(node).strip()
    if not rendered:
        return False
    lowered = rendered.lower()
    if lowered in policy.all_configured_lower:
        return True
    if _LICENSEREF_RE.match(rendered):
        return True
    info = _spdx_licensing().validate(node)
    return not bool(info.errors)


def _eval_ast_node(node: Any, policy: LicensePolicy) -> SpdxCategory:
    if node is None:
        return "rejected"

    if isinstance(node, AND):
        child_results = [_eval_ast_node(arg, policy) for arg in node.args]
        if not child_results or any(r == "rejected" for r in child_results):
            return "rejected"
        if any(r == "share_alike" for r in child_results):
            return "share_alike"
        return "permissive"

    if isinstance(node, OR):
        child_results = [_eval_ast_node(arg, policy) for arg in node.args]
        if not child_results:
            return "rejected"
        if any(r == "permissive" for r in child_results):
            return "permissive"
        if any(r == "share_alike" for r in child_results):
            return "share_alike"
        return "rejected"

    if isinstance(node, (LicenseSymbol, LicenseWithExceptionSymbol)):
        rendered = str(node).strip()
        lowered = rendered.lower()
        if lowered in ("", "noassertion", "none"):
            return "rejected"
        if lowered in policy.permissive_lower:
            return "permissive"
        if lowered in policy.share_alike_lower:
            return "share_alike"
        return "rejected"

    return "rejected"


def _iter_leaf_symbols(node: Any) -> Iterable[LicenseSymbol | LicenseWithExceptionSymbol]:
    if isinstance(node, (AND, OR)):
        for arg in node.args:
            yield from _iter_leaf_symbols(arg)
    elif isinstance(node, (LicenseSymbol, LicenseWithExceptionSymbol)):
        yield node


def normalize_spdx_expression(spdx_expr: str | None, policy: LicensePolicy | None = None) -> str:
    """Return canonical rendered SPDX expression string, or `""` when empty/unparseable."""
    if spdx_expr is None:
        return ""
    raw = spdx_expr.strip()
    if not raw:
        return ""
    active_policy = policy or load_license_policy()
    try:
        parsed = _spdx_licensing().parse(raw, validate=False)
    except ExpressionError:
        return ""
    if parsed is None:
        return ""
    if not all(_is_valid_leaf_symbol(sym, active_policy) for sym in _iter_leaf_symbols(parsed)):
        return ""
    return str(parsed)


def evaluate_spdx_expression(
    spdx_expr: str | None,
    policy: LicensePolicy | None = None,
) -> SpdxCategory:
    """Recursively evaluate a single or compound SPDX license expression.

    Boolean evaluation semantics:
    - Leaf symbol (`LicenseSymbol` / `LicenseWithExceptionSymbol`): `"permissive"`, `"share_alike"`, or `"rejected"`.
    - `AND`: `"rejected"` if ANY child is `"rejected"`; else `"share_alike"` if ANY child is `"share_alike"`; else `"permissive"`.
    - `OR`: `"permissive"` if ANY child is `"permissive"`; else `"share_alike"` if ANY child is `"share_alike"`; else `"rejected"`.
    - Empty, `NOASSERTION`, `NONE`, or unparseable SPDX expressions -> `"rejected"`.
    """
    if spdx_expr is None:
        return "rejected"
    raw = spdx_expr.strip()
    if not raw or raw.upper() in ("NOASSERTION", "NONE"):
        return "rejected"

    active_policy = policy or load_license_policy()
    try:
        parsed = _spdx_licensing().parse(raw, validate=False)
    except ExpressionError:
        return "rejected"

    if parsed is None:
        return "rejected"

    # Reject malformed/non-SPDX tokens anywhere in the AST so e.g. `MIT OR bogus words` cannot slip through
    for leaf in _iter_leaf_symbols(parsed):
        if not _is_valid_leaf_symbol(leaf, active_policy):
            return "rejected"

    return _eval_ast_node(parsed, active_policy)


def _strip_line_comment_outside_strings(line: str) -> str:
    in_str = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str and ch == "/" and idx + 1 < len(line) and line[idx + 1] == "/":
            return line[:idx]
    return line


def _normalize_dep_id(dep: str) -> str:
    s = dep.strip()
    if "@" in s:
        name_part, _ = s.rsplit("@", 1)
        if name_part:
            return name_part.strip()
    return s


def _extract_moon_mod_metadata(module_dir: Path) -> dict[str, Any]:
    """Extract `name`, `version`, `license`, `repository`, and `deps` from `moon.mod` or `moon.mod.json`."""
    meta: dict[str, Any] = {
        "name": "",
        "version": "",
        "license": "",
        "repository": "",
        "deps": [],
    }
    mod_mbt = module_dir / "moon.mod"
    mod_json = module_dir / "moon.mod.json"

    if mod_mbt.is_file():
        content = read_text_bom_safe(mod_mbt)
        cleaned_lines = [_strip_line_comment_outside_strings(ln) for ln in content.splitlines()]
        cleaned = "\n".join(cleaned_lines)

        for key in ("name", "version", "license", "repository"):
            m = re.search(rf'(?m)^\s*{re.escape(key)}\s*=\s*"([^"]*)"', cleaned)
            if m:
                meta[key] = m.group(1).strip()

        deps: list[str] = []
        for imp_match in re.finditer(r"(?ms)^\s*import\s*\{([^}]*)\}", cleaned):
            body = imp_match.group(1)
            for item_match in re.finditer(r'"([^"]+)"', body):
                dep_id = _normalize_dep_id(item_match.group(1))
                if dep_id and dep_id not in deps:
                    deps.append(dep_id)

        for deps_match in re.finditer(r"(?ms)^\s*deps\s*=\s*\{([^}]*)\}", cleaned):
            body = deps_match.group(1)
            for kv_match in re.finditer(r'"([^"]+)"\s*:', body):
                dep_id = _normalize_dep_id(kv_match.group(1))
                if dep_id and dep_id not in deps:
                    deps.append(dep_id)

        meta["deps"] = deps
        return meta

    if mod_json.is_file():
        try:
            obj = json.loads(read_text_bom_safe(mod_json))
        except json.JSONDecodeError:
            return meta
        if isinstance(obj, dict):
            for key in ("name", "version", "license", "repository"):
                val = obj.get(key)
                if isinstance(val, str):
                    meta[key] = val.strip()
            raw_deps = obj.get("deps")
            if isinstance(raw_deps, dict):
                meta["deps"] = [
                    _normalize_dep_id(str(k))
                    for k in raw_deps.keys()
                    if _normalize_dep_id(str(k))
                ]
    return meta


def _is_license_file(path: Path) -> bool:
    if path.suffix.lower() in _NON_PROSE_LICENSE_SUFFIXES:
        return False
    return bool(_LICENSE_FILENAME_RE.match(path.name))


def _is_reuse_licenses_dir_file(rel_path: Path) -> bool:
    if len(rel_path.parts) == 2 and rel_path.parts[0].upper() in ("LICENSES", "LICENCES"):
        return rel_path.suffix.lower() not in _NON_PROSE_LICENSE_SUFFIXES
    return False


def _is_notice_file(path: Path) -> bool:
    if path.suffix.lower() in _NON_PROSE_LICENSE_SUFFIXES:
        return False
    return bool(_NOTICE_FILENAME_RE.match(path.name))


def _extract_top_header_comments(source_text: str, max_lines: int = HEADER_SCAN_LINES) -> list[str]:
    """Extract comment text from `//` and `/* ... */` comments within the first `max_lines` lines."""
    collected: list[str] = []
    in_block = False

    for raw_line in source_text.splitlines()[:max_lines]:
        i = 0
        n = len(raw_line)
        in_str = False
        escaped = False
        segments: list[str] = []

        while i < n:
            if in_block:
                end_idx = raw_line.find("*/", i)
                if end_idx == -1:
                    segments.append(raw_line[i:])
                    i = n
                else:
                    segments.append(raw_line[i:end_idx])
                    in_block = False
                    i = end_idx + 2
                continue

            ch = raw_line[i]
            if escaped:
                escaped = False
                i += 1
                continue
            if ch == "\\" and in_str:
                escaped = True
                i += 1
                continue
            if ch == '"':
                in_str = not in_str
                i += 1
                continue
            if not in_str and ch == "/" and i + 1 < n:
                nxt = raw_line[i + 1]
                if nxt == "/":
                    segments.append(raw_line[i + 2 :])
                    break
                if nxt == "*":
                    end_idx = raw_line.find("*/", i + 2)
                    if end_idx == -1:
                        segments.append(raw_line[i + 2 :])
                        in_block = True
                        break
                    segments.append(raw_line[i + 2 : end_idx])
                    i = end_idx + 2
                    continue
            i += 1

        for seg in segments:
            cleaned = _COMMENT_PREFIX_STRIP_RE.sub("", seg)
            cleaned = _COMMENT_SUFFIX_STRIP_RE.sub("", cleaned).strip()
            if cleaned:
                collected.append(cleaned)

    return collected


def _extract_valid_copyright_lines(
    lines: Iterable[str],
    unfilled_markers: tuple[str, ...],
) -> list[str]:
    unfilled_lower = tuple(m.lower() for m in unfilled_markers)
    out: list[str] = []
    seen: set[str] = set()

    for raw in lines:
        cleaned = _COMMENT_PREFIX_STRIP_RE.sub("", raw)
        cleaned = _COMMENT_SUFFIX_STRIP_RE.sub("", cleaned).strip()
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if any(marker in lowered for marker in unfilled_lower):
            continue
        if _PLACEHOLDER_TOKEN_RE.search(cleaned):
            continue
        if _COPYRIGHT_START_RE.match(cleaned) and _COPYRIGHT_YEAR_OR_SYMBOL_RE.search(cleaned):
            norm_key = " ".join(cleaned.split())
            if norm_key not in seen:
                seen.add(norm_key)
                out.append(norm_key)
    return out


def _is_benign_bsd_all_rights_reserved(text: str) -> bool:
    """Return True when `'All rights reserved'` appears solely as part of a historical
    BSD / fdlibm / permissive copyright line accompanied by an explicit permissive grant
    in the same document/header (e.g., Go, V8, FreeBSD, Sun fdlibm attributions in
    `moonbitlang/core`, `moonbitlang/x`, `moonbitlang/regexp`, and `gmlewis/base64`).
    """
    normalized_ws = " ".join(text.split())
    if not _PERMISSIVE_GRANT_COMPANION_RE.search(normalized_ws):
        return False
    # Reject if a standalone line literally asserts ONLY "All rights reserved." outside a Copyright line
    for raw_ln in text.splitlines():
        cleaned = _COMMENT_PREFIX_STRIP_RE.sub("", raw_ln)
        cleaned = _COMMENT_SUFFIX_STRIP_RE.sub("", cleaned).strip()
        if "all rights reserved" in cleaned.lower():
            if _STANDALONE_ALL_RIGHTS_RESERVED_LINE_RE.match(cleaned):
                return False
    return True


def _find_matching_patterns(text: str, patterns: Iterable[str]) -> list[str]:
    lowered = text.lower()
    hits: list[str] = []
    for pat in patterns:
        if pat and pat.lower() in lowered:
            if pat.lower() == "all rights reserved" and _is_benign_bsd_all_rights_reserved(text):
                continue
            hits.append(pat)
    return hits


def _has_copyleft_or_branch(spdx_expr: str, policy: LicensePolicy) -> bool:
    """Return True when `spdx_expr` is a permissive `OR` expression that explicitly includes a rejected branch."""
    raw = spdx_expr.strip()
    if not raw:
        return False
    try:
        parsed = _spdx_licensing().parse(raw, validate=False)
    except ExpressionError:
        return False
    if not isinstance(parsed, OR):
        return False
    return any(_eval_ast_node(leaf, policy) == "rejected" for leaf in _iter_leaf_symbols(parsed))


def audit_module_directory(
    module_dir: Path,
    *,
    module_name: str | None = None,
    version: str | None = None,
    declared_spdx: str | None = None,
    deps: Iterable[str] | None = None,
    repository: str | None = None,
    trusted_official_override: bool = False,
    policy: LicensePolicy | None = None,
) -> ModuleLicenseAudit:
    """Audit a MoonBit module directory's SPDX declaration, physical LICENSE/NOTICE files, and `.mbt` headers."""
    mod_root = module_dir.resolve()
    active_policy = policy or load_license_policy()
    mod_meta = _extract_moon_mod_metadata(mod_root)

    resolved_name = (module_name if module_name is not None else mod_meta["name"]) or mod_root.name
    resolved_version = version if version is not None else mod_meta["version"]
    resolved_spdx = (declared_spdx if declared_spdx is not None else mod_meta["license"]).strip()
    resolved_repo = repository if repository is not None else mod_meta["repository"]
    resolved_deps = (
        [_normalize_dep_id(d) for d in deps if _normalize_dep_id(d)]
        if deps is not None
        else list(mod_meta["deps"])
    )

    spdx_category = evaluate_spdx_expression(resolved_spdx, active_policy)
    normalized_spdx = normalize_spdx_expression(resolved_spdx, active_policy)

    all_license_entries: list[tuple[str, str, bool]] = []  # (rel_posix, text, is_module_level)
    all_notice_entries: list[tuple[str, str]] = []  # (rel_posix, text)
    source_header_entries: list[tuple[str, list[str]]] = []  # (rel_posix, comment_lines)

    for fpath in iter_project_files(mod_root):
        rel = fpath.relative_to(mod_root)
        rel_posix = rel.as_posix()
        is_root = len(rel.parts) == 1

        if _is_license_file(fpath) or _is_reuse_licenses_dir_file(rel):
            txt = read_text_bom_safe(fpath)
            is_mod_level = is_root or _is_reuse_licenses_dir_file(rel)
            all_license_entries.append((rel_posix, txt, is_mod_level))
        elif _is_notice_file(fpath):
            txt = read_text_bom_safe(fpath)
            all_notice_entries.append((rel_posix, txt))
        elif fpath.suffix.lower() in (".mbt", ".mbti", ".mbtx"):
            src_txt = read_text_bom_safe(fpath)
            hdr_comments = _extract_top_header_comments(src_txt, HEADER_SCAN_LINES)
            if hdr_comments:
                source_header_entries.append((rel_posix, hdr_comments))

    # Deterministic ordering: root-level license/notice files first, then lexicographical POSIX path
    all_license_entries.sort(key=lambda item: (0 if "/" not in item[0] else 1, item[0]))
    all_notice_entries.sort(key=lambda item: (0 if "/" not in item[0] else 1, item[0]))
    source_header_entries.sort(key=lambda item: item[0])

    module_license_entries = [
        (rel_p, txt) for rel_p, txt, is_mod_lvl in all_license_entries if is_mod_lvl and txt.strip()
    ]
    license_file_rels = [rel_p for rel_p, txt, _ in all_license_entries if txt.strip()]
    notice_file_rels = [rel_p for rel_p, txt in all_notice_entries if txt.strip()]

    license_text = "\n\n---\n\n".join(txt.strip() for _, txt in module_license_entries)
    if not license_text:
        license_text = "\n\n---\n\n".join(txt.strip() for _, txt, _ in all_license_entries if txt.strip())
    notice_text = "\n\n---\n\n".join(txt.strip() for _, txt in all_notice_entries if txt.strip())

    candidate_copyright_Pool: list[str] = []
    for _, txt, _ in all_license_entries:
        candidate_copyright_Pool.extend(txt.splitlines())
    for _, txt in all_notice_entries:
        candidate_copyright_Pool.extend(txt.splitlines())
    for _, hdr_lines in source_header_entries:
        candidate_copyright_Pool.extend(hdr_lines)

    copyright_lines = _extract_valid_copyright_lines(
        candidate_copyright_Pool,
        active_policy.unfilled_template_markers,
    )

    reasons: list[str] = []
    contradiction_reasons: list[str] = []

    # Patterns that ALWAYS contradict permissive declarations, plus patterns that contradict share-alike/open declarations
    strict_proprietary_patterns: tuple[str, ...] = (
        "All rights reserved",
        "MoonBit Public Source License",
        "Attribution-NonCommercial",
    )

    check_forbidden = spdx_category in ("permissive", "share_alike")
    check_copyleft_contradiction = spdx_category == "permissive"
    is_dual_with_copyleft = check_copyleft_contradiction and _has_copyleft_or_branch(
        resolved_spdx, active_policy
    )

    clean_permissive_license_entries: list[tuple[str, str]] = []
    if is_dual_with_copyleft:
        for rel_p, txt in module_license_entries:
            forb = _find_matching_patterns(txt, active_policy.forbidden_notice_patterns)
            copy_hits = _find_matching_patterns(txt, active_policy.copyleft_text_patterns)
            if not forb and not copy_hits:
                clean_permissive_license_entries.append((rel_p, txt))

    for rel_p, txt, _ in all_license_entries:
        # Proprietary / NC markers are ALWAYS forbidden even in dual-licensed repos
        for hit in _find_matching_patterns(txt, strict_proprietary_patterns):
            if check_forbidden or (resolved_spdx and resolved_spdx.upper() not in ("NOASSERTION", "NONE")):
                tag = f"forbidden_notice_in_license:{rel_p}:{hit}"
                if tag not in contradiction_reasons:
                    contradiction_reasons.append(tag)
            else:
                reasons.append(f"forbidden_notice_in_license:{rel_p}:{hit}")

        # In dual `MIT OR GPL` repos that ALSO ship a clean permissive LICENSE-MIT, allow the companion GPL file
        if is_dual_with_copyleft and clean_permissive_license_entries:
            continue

        if check_forbidden:
            for hit in _find_matching_patterns(txt, active_policy.forbidden_notice_patterns):
                tag = f"forbidden_notice_in_license:{rel_p}:{hit}"
                if tag not in contradiction_reasons:
                    contradiction_reasons.append(tag)

        if check_copyleft_contradiction:
            for hit in _find_matching_patterns(txt, active_policy.copyleft_text_patterns):
                tag = f"copyleft_text_in_permissive_license:{rel_p}:{hit}"
                if tag not in contradiction_reasons:
                    contradiction_reasons.append(tag)

    if is_dual_with_copyleft and clean_permissive_license_entries:
        license_text = "\n\n---\n\n".join(txt.strip() for _, txt in clean_permissive_license_entries)
        license_file_rels = [rel_p for rel_p, _ in clean_permissive_license_entries]

    for rel_p, txt in all_notice_entries:
        if check_forbidden:
            for hit in _find_matching_patterns(txt, active_policy.forbidden_notice_patterns):
                contradiction_reasons.append(f"forbidden_notice_in_notice:{rel_p}:{hit}")
        if check_copyleft_contradiction:
            for hit in _find_matching_patterns(txt, active_policy.copyleft_text_patterns):
                contradiction_reasons.append(f"copyleft_text_in_permissive_notice:{rel_p}:{hit}")

    for rel_p, hdr_lines in source_header_entries:
        joined_hdr = "\n".join(hdr_lines)
        if check_forbidden:
            for hit in _find_matching_patterns(joined_hdr, active_policy.forbidden_notice_patterns):
                contradiction_reasons.append(f"forbidden_notice_in_header:{rel_p}:{hit}")
        else:
            for hit in _find_matching_patterns(joined_hdr, strict_proprietary_patterns):
                if resolved_spdx and resolved_spdx.upper() not in ("NOASSERTION", "NONE"):
                    contradiction_reasons.append(f"proprietary_notice_in_header:{rel_p}:{hit}")
                else:
                    reasons.append(f"forbidden_notice_in_header:{rel_p}:{hit}")

        if check_copyleft_contradiction:
            for hit in _find_matching_patterns(joined_hdr, active_policy.copyleft_text_patterns):
                tag = f"copyleft_text_in_permissive_header:{rel_p}:{hit}"
                if tag not in contradiction_reasons:
                    contradiction_reasons.append(tag)

    if contradiction_reasons:
        return ModuleLicenseAudit(
            module_name=resolved_name,
            version=resolved_version,
            module_dir=mod_root.as_posix(),
            declared_spdx=resolved_spdx,
            normalized_spdx=normalized_spdx,
            spdx_category=spdx_category,
            status="rejected_contradiction",
            reasons=contradiction_reasons,
            deps=resolved_deps,
            license_files=license_file_rels,
            notice_files=notice_file_rels,
            copyright_lines=copyright_lines,
            license_text=license_text,
            notice_text=notice_text,
            repository=resolved_repo,
            trusted_official_override=trusted_official_override,
        )

    if spdx_category == "rejected":
        spdx_reason = f"rejected_spdx_expression:{resolved_spdx or '<empty>'}"
        reasons.insert(0, spdx_reason)
        return ModuleLicenseAudit(
            module_name=resolved_name,
            version=resolved_version,
            module_dir=mod_root.as_posix(),
            declared_spdx=resolved_spdx,
            normalized_spdx=normalized_spdx,
            spdx_category=spdx_category,
            status="rejected_spdx",
            reasons=reasons,
            deps=resolved_deps,
            license_files=license_file_rels,
            notice_files=notice_file_rels,
            copyright_lines=copyright_lines,
            license_text=license_text,
            notice_text=notice_text,
            repository=resolved_repo,
            trusted_official_override=trusted_official_override,
        )

    if not module_license_entries and not trusted_official_override:
        return ModuleLicenseAudit(
            module_name=resolved_name,
            version=resolved_version,
            module_dir=mod_root.as_posix(),
            declared_spdx=resolved_spdx,
            normalized_spdx=normalized_spdx,
            spdx_category=spdx_category,
            status="quarantined_missing_license",
            reasons=["missing_physical_license_file"],
            deps=resolved_deps,
            license_files=license_file_rels,
            notice_files=notice_file_rels,
            copyright_lines=copyright_lines,
            license_text=license_text,
            notice_text=notice_text,
            repository=resolved_repo,
            trusted_official_override=trusted_official_override,
        )

    is_placeholder_owner = resolved_name.strip().lower().startswith(("username/", "yourname/", "example/"))
    template_hits: list[str] = []
    non_template_license_exists = False
    for rel_p, txt in module_license_entries:
        normative_txt = txt
        if not is_placeholder_owner:
            m_end_terms = re.search(r"(?im)^[ \t]*END OF TERMS AND CONDITIONS[ \t]*$", txt)
            if m_end_terms:
                normative_txt = txt[: m_end_terms.start()]
        hits = _find_matching_patterns(normative_txt, active_policy.unfilled_template_markers)
        if hits:
            for h in hits:
                template_hits.append(f"unfilled_template_marker:{rel_p}:{h}")
        else:
            non_template_license_exists = True

    if template_hits and not trusted_official_override and not non_template_license_exists and not copyright_lines:
        return ModuleLicenseAudit(
            module_name=resolved_name,
            version=resolved_version,
            module_dir=mod_root.as_posix(),
            declared_spdx=resolved_spdx,
            normalized_spdx=normalized_spdx,
            spdx_category=spdx_category,
            status="quarantined_unfilled_template",
            reasons=template_hits,
            deps=resolved_deps,
            license_files=license_file_rels,
            notice_files=notice_file_rels,
            copyright_lines=copyright_lines,
            license_text=license_text,
            notice_text=notice_text,
            repository=resolved_repo,
            trusted_official_override=trusted_official_override,
        )

    final_status: AuditStatus = "permissive" if spdx_category == "permissive" else "share_alike"
    return ModuleLicenseAudit(
        module_name=resolved_name,
        version=resolved_version,
        module_dir=mod_root.as_posix(),
        declared_spdx=resolved_spdx,
        normalized_spdx=normalized_spdx,
        spdx_category=spdx_category,
        status=final_status,
        reasons=[],
        deps=resolved_deps,
        license_files=license_file_rels,
        notice_files=notice_file_rels,
        copyright_lines=copyright_lines,
        license_text=license_text,
        notice_text=notice_text,
        repository=resolved_repo,
        trusted_official_override=trusted_official_override,
    )


def _is_contaminating_dependency(audit: ModuleLicenseAudit, policy: LicensePolicy) -> bool:
    """Return True if `audit` represents a rejected, copyleft, or share-alike module that contaminates permissive dependents."""
    if audit.status.startswith("rejected"):
        return True
    if audit.status in ("share_alike", "quarantined_copyleft_dep"):
        return True
    if audit.spdx_category in ("rejected", "share_alike"):
        return True
    spdx_upper = audit.declared_spdx.strip().upper()
    if spdx_upper.startswith(("GPL", "AGPL", "LGPL", "MPL")):
        return evaluate_spdx_expression(audit.declared_spdx, policy) != "permissive"
    return False


def propagate_dependency_licenses(
    audits: Mapping[str, ModuleLicenseAudit],
    deps_graph: Mapping[str, Iterable[str]] | None = None,
    *,
    policy: LicensePolicy | None = None,
) -> dict[str, ModuleLicenseAudit]:
    """Propagate copyleft/rejected license contamination across the transitive module dependency graph.

    Handles arbitrary dependency cycles safely via deterministic BFS. Any locally `"permissive"` module
    that directly or transitively depends on a rejected/copyleft/non-permissive module is downgraded to
    `"quarantined_copyleft_dep"` with the exact shortest dependency chain recorded in `contamination_chain`.
    """
    active_policy = policy or load_license_policy()

    adjacency: dict[str, list[str]] = {}
    for mod_name, audit in audits.items():
        raw_deps = deps_graph[mod_name] if (deps_graph is not None and mod_name in deps_graph) else audit.deps
        normalized: list[str] = []
        seen_deps: set[str] = set()
        for d in raw_deps:
            cand = d.strip()
            if cand not in audits:
                cand = _normalize_dep_id(cand)
            if cand and cand not in seen_deps:
                seen_deps.add(cand)
                normalized.append(cand)
        adjacency[mod_name] = sorted(normalized)

    contaminating_sinks: set[str] = {
        mod_name
        for mod_name, audit in audits.items()
        if _is_contaminating_dependency(audit, active_policy)
    }

    updated: dict[str, ModuleLicenseAudit] = {}
    for mod_name, audit in audits.items():
        if audit.status != "permissive":
            updated[mod_name] = replace(
                audit,
                reasons=list(audit.reasons),
                deps=list(adjacency.get(mod_name, audit.deps)),
                contamination_chain=list(audit.contamination_chain),
            )
            continue

        visited: set[str] = {mod_name}
        queue: deque[tuple[str, tuple[str, ...]]] = deque([(mod_name, (mod_name,))])
        found_chain: list[str] | None = None

        while queue and found_chain is None:
            curr, chain = queue.popleft()
            for dep in adjacency.get(curr, ()):
                if dep not in audits or dep == mod_name:
                    continue
                next_chain = chain + (dep,)
                if dep in contaminating_sinks and audits[dep].status != "quarantined_copyleft_dep":
                    found_chain = list(next_chain)
                    break
                if dep not in visited:
                    visited.add(dep)
                    queue.append((dep, next_chain))

        # Fallback if a pre-flagged `quarantined_copyleft_dep` module was passed without its upstream sink in `audits`
        if found_chain is None:
            visited_fb: set[str] = {mod_name}
            queue_fb: deque[tuple[str, tuple[str, ...]]] = deque([(mod_name, (mod_name,))])
            while queue_fb and found_chain is None:
                curr, chain = queue_fb.popleft()
                for dep in adjacency.get(curr, ()):
                    if dep not in audits or dep == mod_name:
                        continue
                    next_chain = chain + (dep,)
                    if dep in contaminating_sinks:
                        tail = audits[dep].contamination_chain
                        if tail and tail[0] == dep:
                            found_chain = list(chain) + list(tail)
                        else:
                            found_chain = list(next_chain)
                        break
                    if dep not in visited_fb:
                        visited_fb.add(dep)
                        queue_fb.append((dep, next_chain))

        if found_chain is not None:
            sink_name = found_chain[-1]
            sink_audit = audits[sink_name]
            chain_str = " -> ".join(found_chain)
            reason = (
                f"contaminated_by_dependency:{chain_str} "
                f"(spdx={sink_audit.declared_spdx or '<none>'}, status={sink_audit.status})"
            )
            updated[mod_name] = replace(
                audit,
                status="quarantined_copyleft_dep",
                reasons=[*audit.reasons, reason],
                deps=list(adjacency.get(mod_name, audit.deps)),
                contamination_chain=found_chain,
            )
        else:
            updated[mod_name] = replace(
                audit,
                reasons=list(audit.reasons),
                deps=list(adjacency.get(mod_name, audit.deps)),
                contamination_chain=[],
            )

    return updated


def _fenced_text_block(text: str) -> str:
    max_ticks = 2
    for m in re.finditer(r"`+", text):
        max_ticks = max(max_ticks, len(m.group(0)))
    fence = "`" * max(3, max_ticks + 1)
    return f"{fence}text\n{text.strip()}\n{fence}"


def render_third_party_notices(
    audits: Iterable[ModuleLicenseAudit],
    *,
    include_share_alike: bool = True,
) -> str:
    """Deterministically format `THIRD_PARTY_NOTICES.md` for accepted modules sorted by module name."""
    accepted = [
        a
        for a in audits
        if a.status == "permissive" or (include_share_alike and a.status == "share_alike")
    ]
    accepted.sort(key=lambda a: (a.module_name, a.version))

    sections: list[str] = [
        "# Third-Party Licenses and Notices",
        "",
        "This document aggregates copyright attributions, Apache-2.0 `NOTICE` files, and license texts "
        "for third-party MoonBit modules verified and included in `moonbit-corpus`.",
    ]

    if not accepted:
        sections.extend(["", "_No third-party modules included._", ""])
        return "\n".join(sections)

    for audit in accepted:
        heading = f"## {audit.module_name}" + (f" ({audit.version})" if audit.version else "")
        spdx_label = audit.normalized_spdx or audit.declared_spdx or "UNKNOWN"
        sections.extend(
            [
                "",
                "---",
                "",
                heading,
                "",
                f"- **SPDX License**: `{spdx_label}`",
                f"- **Partition**: `{audit.status}`",
            ]
        )
        if audit.repository:
            sections.append(f"- **Repository**: {audit.repository}")

        if audit.copyright_lines:
            sections.extend(["", "### Copyright Notices", ""])
            for cline in audit.copyright_lines:
                sections.append(f"- {cline}")

        if audit.notice_text.strip():
            sections.extend(
                [
                    "",
                    "### NOTICE",
                    "",
                    _fenced_text_block(audit.notice_text),
                ]
            )

        if audit.license_text.strip():
            sections.extend(
                [
                    "",
                    "### License Text",
                    "",
                    _fenced_text_block(audit.license_text),
                ]
            )

    sections.append("")
    return "\n".join(sections)


def write_license_audit_report(
    path: Path,
    audits: Iterable[ModuleLicenseAudit],
) -> dict[str, Any]:
    """Write summary counts and per-module license audit decisions JSON via `write_text_lf_nobom`."""
    sorted_audits = sorted(audits, key=lambda a: (a.module_name, a.version))
    status_counter = Counter(a.status for a in sorted_audits)
    category_counter = Counter(a.spdx_category for a in sorted_audits)

    report: dict[str, Any] = {
        "total_modules": len(sorted_audits),
        "accepted_permissive_count": sum(1 for a in sorted_audits if a.status == "permissive"),
        "accepted_share_alike_count": sum(1 for a in sorted_audits if a.status == "share_alike"),
        "quarantined_count": sum(1 for a in sorted_audits if a.status.startswith("quarantined_")),
        "rejected_count": sum(1 for a in sorted_audits if a.status.startswith("rejected")),
        "status_counts": dict(sorted(status_counter.items())),
        "spdx_category_counts": dict(sorted(category_counter.items())),
        "modules": [a.to_dict(include_full_texts=False) for a in sorted_audits],
    }

    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    write_text_lf_nobom(path, payload)
    return report
