"""`moonbit-docs` `2024-07-04` dual git-history copyright gate, MyST `{literalinclude}` expander,
and MoonBit 1.0 code-fence validator.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
import textwrap
from typing import Any, Collection, Iterable, Mapping, Sequence

import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.ingest.github_repos import (
    get_head_sha,
    load_official_repo_specs,
    normalize_github_url,
    verify_not_shallow,
)
from mbcorpus.io_utils import (
    force_rmtree,
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool
from mbcorpus.toolchain.win_job import run_bounded_subprocess

PROSE_CC_BY_SA_CUTOFF_UTC: str = "2024-07-04T00:00:00Z"
PROSE_CC_BY_SA_CUTOFF_EPOCH: int = 1720051200

_SPHINX_MARKER_LINE_RE = re.compile(
    r"^\s*//(?!/)\s*(?:start|end)(?:\s*$|(?:(?:\s*:\s*|\s+)[\w./-]+(?:\s+[\w./-]+){0,4})\s*$)",
    re.IGNORECASE,
)
_BLAME_HEADER_HASH_RE = re.compile(r"^([0-9a-f]{40})\s+\d+\s+\d+(?:\s+\d+)?$")
_BLAME_AUTHOR_TIME_RE = re.compile(r"^author-time\s+(-?\d+)$")
_BLAME_COMMITTER_TIME_RE = re.compile(r"^committer-time\s+(-?\d+)$")

_FENCE_OPEN_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|:{3,})(?P<info>.*)$")
_DIRECTIVE_INFO_RE = re.compile(r"^\{\s*(?P<directive>[A-Za-z0-9_-]+)\s*\}(?P<arg>.*)$")
_COLON_OPTION_RE = re.compile(r"^[ \t]*:(?P<key>[A-Za-z0-9_-]+):(?P<val>.*)$")

_MOONBIT_LANG_ALIASES: frozenset[str] = frozenset({"moonbit", "mbt"})
_NOCHECK_FLAGS: frozenset[str] = frozenset({"nocheck", "no-check"})


def parse_cutoff_epoch(cutoff: str | int | None = None) -> int:
    """Convert an ISO-8601 UTC timestamp (or integer epoch) to Unix epoch seconds."""
    if cutoff is None:
        return PROSE_CC_BY_SA_CUTOFF_EPOCH
    if isinstance(cutoff, int):
        return cutoff
    s = cutoff.strip()
    if s.isdigit():
        return int(s)
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def strip_sphinx_region_markers(text: str) -> str:
    """Strip Sphinx `{literalinclude}` region marker comments (`// start ...` and `// end ...`)
    while preserving `///` MoonBit docstrings and ordinary code comments.
    """
    normalized = text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized:
        return ""
    trailing_nl = normalized.endswith("\n")
    kept = [
        line
        for line in normalized.splitlines()
        if not _SPHINX_MARKER_LINE_RE.match(line)
    ]
    if not kept:
        return ""
    out = "\n".join(kept)
    return out + ("\n" if trailing_nl else "")


@dataclass(frozen=True)
class DocCopyrightAudit:
    rel_path: str
    eligible_cc_by_sa: bool
    cutoff_epoch: int
    earliest_log_author_epoch: int | None = None
    earliest_log_committer_epoch: int | None = None
    earliest_blame_author_epoch: int | None = None
    earliest_blame_committer_epoch: int | None = None
    is_translation: bool = False
    mapped_source_rel_path: str | None = None
    source_audit_passed: bool | None = None
    rejection_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ApacheCodeExample:
    rel_path: str
    spdx_license: str
    content: str
    sha256: str
    has_parse_error: bool | None = None
    legacy_bang_count: int | None = None
    valid_1_0: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocFenceCheckResult:
    fence_index: int
    start_line: int
    info_string: str
    code: str
    skipped_nocheck: bool
    passed: bool
    has_parse_error: bool
    legacy_bang_count: int
    wrapped_as_test_body: bool = False
    compile_verified: bool | None = None
    used_cumulative_context: bool = False
    rejection_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocFenceValidationReport:
    passed: bool
    total_moonbit_fences: int
    checked_fences: int
    passed_fences: int
    failed_fences: int
    skipped_nocheck_fences: int
    fence_results: list[DocFenceCheckResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProcessedDocRecord:
    rel_path: str
    spdx_license: str
    source_sha: str
    expanded_markdown: str
    sha256: str
    copyright_audit: DocCopyrightAudit
    fence_report: DocFenceValidationReport

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocsBuildResult:
    head_sha: str
    cutoff_epoch: int
    accepted_prose_docs: list[ProcessedDocRecord]
    rejected_copyright_audits: list[DocCopyrightAudit]
    rejected_fence_docs: list[ProcessedDocRecord]
    apache2_examples: list[ApacheCodeExample]


def _normalize_repo_rel_posix(repo_dir: Path, path_or_rel: str | Path) -> str:
    p = Path(path_or_rel)
    if p.is_absolute():
        return p.resolve().relative_to(repo_dir.resolve()).as_posix()
    return p.as_posix().lstrip("/")


def resolve_translation_source_path(
    repo_dir: Path,
    rel_posix: str,
    *,
    docs_root: str = "next",
) -> str | None:
    """Map a Sphinx localized file under `<docs_root>/locales/<locale>/...` (either `.md` or
    `LC_MESSAGES/.../*.po`) back to its upstream English source path under `<docs_root>/`.
    """
    prefix = f"{docs_root.strip('/')}/locales/" if docs_root.strip("/") else "locales/"
    if not rel_posix.startswith(prefix):
        return None

    remainder = rel_posix[len(prefix) :]
    parts = [seg for seg in remainder.split("/") if seg]
    if len(parts) < 2:
        return None

    # Drop `<locale>` and optional Sphinx `LC_MESSAGES` directory
    sub_parts = parts[1:]
    if sub_parts and sub_parts[0] == "LC_MESSAGES":
        sub_parts = sub_parts[1:]
    if not sub_parts:
        return None

    sub_rel = "/".join(sub_parts)
    base_prefix = f"{docs_root.strip('/')}/" if docs_root.strip("/") else ""

    candidates: list[str] = []
    if sub_rel.endswith((".po", ".pot")):
        stem_rel = sub_rel.rsplit(".", 1)[0]
        # Note: sphinx-intl sometimes creates `<name>.md.po` or `<name>.po`
        if stem_rel.endswith((".md", ".mbt.md", ".rst")):
            candidates.append(f"{base_prefix}{stem_rel}")
        candidates.extend(
            [
                f"{base_prefix}{stem_rel}.md",
                f"{base_prefix}{stem_rel}.mbt.md",
                f"{base_prefix}{stem_rel}/index.md",
                f"{base_prefix}{stem_rel}.rst",
            ]
        )
    else:
        candidates.append(f"{base_prefix}{sub_rel}")
        if sub_rel.endswith(".md") and not sub_rel.endswith(".mbt.md"):
            candidates.append(f"{base_prefix}{sub_rel[:-3]}.mbt.md")

    for cand in candidates:
        if (repo_dir / cand).is_file():
            return cand
    return candidates[0] if candidates else None


def _check_log_creation_epochs(repo_dir: Path, rel_posix: str) -> tuple[list[int], list[int], str | None]:
    res = run_bounded_subprocess(
        [
            "git",
            "-C",
            str(repo_dir),
            "log",
            "--follow",
            "-M40%",
            "--diff-filter=A",
            "--format=%at:%ct",
            "--",
            rel_posix,
        ],
        timeout_sec=30.0,
    )
    if res.returncode != 0:
        return [], [], f"git_log_error:rc={res.returncode}"

    author_epochs: list[int] = []
    committer_epochs: list[int] = []
    for raw_line in res.stdout.splitlines():
        s = raw_line.strip()
        if not s or ":" not in s:
            continue
        at_str, ct_str = s.split(":", 1)
        try:
            author_epochs.append(int(at_str))
            committer_epochs.append(int(ct_str))
        except ValueError:
            return [], [], f"git_log_malformed_timestamp:{s!r}"
    return author_epochs, committer_epochs, None


def _check_blame_epochs(repo_dir: Path, rel_posix: str) -> tuple[list[int], list[int], bool, str | None]:
    res = run_bounded_subprocess(
        [
            "git",
            "-C",
            str(repo_dir),
            "blame",
            "-C",
            "-C",
            "-w",
            "--line-porcelain",
            "--",
            rel_posix,
        ],
        timeout_sec=60.0,
        max_output_bytes=16 * 1024 * 1024,
    )
    if res.returncode != 0:
        return [], [], False, f"git_blame_error:rc={res.returncode}"

    author_epochs: list[int] = []
    committer_epochs: list[int] = []
    has_uncommitted = False

    for line in res.stdout.splitlines():
        # Porcelain source content lines always begin with a literal TAB
        if line.startswith("\t"):
            continue
        m_hash = _BLAME_HEADER_HASH_RE.match(line)
        if m_hash and m_hash.group(1) == "0" * 40:
            has_uncommitted = True
            continue
        m_at = _BLAME_AUTHOR_TIME_RE.match(line)
        if m_at:
            author_epochs.append(int(m_at.group(1)))
            continue
        m_ct = _BLAME_COMMITTER_TIME_RE.match(line)
        if m_ct:
            committer_epochs.append(int(m_ct.group(1)))

    return author_epochs, committer_epochs, has_uncommitted, None


def audit_doc_file_copyright(
    repo_dir: Path,
    rel_path: str | Path,
    *,
    cutoff_epoch: int | str = PROSE_CC_BY_SA_CUTOFF_EPOCH,
    docs_root: str = "next",
    _skip_shallow_check: bool = False,
) -> DocCopyrightAudit:
    """Execute the mandatory dual `2024-07-04T00:00:00Z` copyright gate on a `moonbit-docs` file:

    0. Verify `repo_dir` is NOT a shallow clone (`verify_not_shallow`).
    1. Check 1: `git log --follow -M40% --diff-filter=A --format=%at:%ct -- <rel_path>` —
       earliest creation author/committer timestamp across rename history must exist and be `>= cutoff_epoch`.
    2. Check 2: `git blame -C -C -w --line-porcelain -- <rel_path>` —
       every blamed line's `author-time` and `committer-time` must be `>= cutoff_epoch` (and committed).
    3. Check 3: Translation files under `next/locales/<locale>/...` must ALSO have their mapped
       upstream English source file under `next/` pass Checks 1 & 2.
    """
    repo_resolved = repo_dir.resolve()
    if not _skip_shallow_check:
        verify_not_shallow(repo_resolved)

    cutoff_ts = parse_cutoff_epoch(cutoff_epoch)
    rel_posix = _normalize_repo_rel_posix(repo_resolved, rel_path)
    abs_target = repo_resolved / rel_posix

    if not abs_target.is_file():
        return DocCopyrightAudit(
            rel_path=rel_posix,
            eligible_cc_by_sa=False,
            cutoff_epoch=cutoff_ts,
            rejection_reasons=["file_not_found"],
        )

    reasons: list[str] = []

    log_ats, log_cts, log_err = _check_log_creation_epochs(repo_resolved, rel_posix)
    min_log_at = min(log_ats) if log_ats else None
    min_log_ct = min(log_cts) if log_cts else None
    if log_err is not None:
        reasons.append(log_err)
    elif not log_ats or not log_cts:
        reasons.append("git_log_creation_empty")
    else:
        if min_log_at is not None and min_log_at < cutoff_ts:
            reasons.append(f"creation_author_time_before_cutoff:{min_log_at}<{cutoff_ts}")
        if min_log_ct is not None and min_log_ct < cutoff_ts:
            reasons.append(f"creation_committer_time_before_cutoff:{min_log_ct}<{cutoff_ts}")

    blame_ats, blame_cts, has_uncommitted, blame_err = _check_blame_epochs(repo_resolved, rel_posix)
    min_blame_at = min(blame_ats) if blame_ats else None
    min_blame_ct = min(blame_cts) if blame_cts else None
    if blame_err is not None:
        reasons.append(blame_err)
    elif has_uncommitted:
        reasons.append("uncommitted_working_tree_lines")
    elif not blame_ats or not blame_cts:
        reasons.append("git_blame_empty")
    else:
        if min_blame_at is not None and min_blame_at < cutoff_ts:
            reasons.append(f"blame_author_time_before_cutoff:{min_blame_at}<{cutoff_ts}")
        if min_blame_ct is not None and min_blame_ct < cutoff_ts:
            reasons.append(f"blame_committer_time_before_cutoff:{min_blame_ct}<{cutoff_ts}")

    locales_prefix = f"{docs_root.strip('/')}/locales/" if docs_root.strip("/") else "locales/"
    is_translation = rel_posix.startswith(locales_prefix)
    mapped_src: str | None = None
    src_passed: bool | None = None

    if is_translation:
        mapped_src = resolve_translation_source_path(repo_resolved, rel_posix, docs_root=docs_root)
        if not mapped_src or not (repo_resolved / mapped_src).is_file():
            src_passed = False
            reasons.append("translation_source_missing")
        else:
            src_audit = audit_doc_file_copyright(
                repo_resolved,
                mapped_src,
                cutoff_epoch=cutoff_ts,
                docs_root=docs_root,
                _skip_shallow_check=True,
            )
            src_passed = src_audit.eligible_cc_by_sa
            if not src_audit.eligible_cc_by_sa:
                reasons.extend(f"translation_source:{r}" for r in src_audit.rejection_reasons)

    return DocCopyrightAudit(
        rel_path=rel_posix,
        eligible_cc_by_sa=(len(reasons) == 0),
        cutoff_epoch=cutoff_ts,
        earliest_log_author_epoch=min_log_at,
        earliest_log_committer_epoch=min_log_ct,
        earliest_blame_author_epoch=min_blame_at,
        earliest_blame_committer_epoch=min_blame_ct,
        is_translation=is_translation,
        mapped_source_rel_path=mapped_src,
        source_audit_passed=src_passed,
        rejection_reasons=reasons,
    )


def _parse_directive_options(body_lines: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Parse MyST `:key: value` or `--- ... ---` YAML frontmatter options from the top of a directive."""
    options: dict[str, Any] = {}
    idx = 0
    n = len(body_lines)

    if idx < n and body_lines[idx].strip() == "---":
        end_yaml = idx + 1
        while end_yaml < n and body_lines[end_yaml].strip() != "---":
            end_yaml += 1
        if end_yaml < n:
            yaml_block = "\n".join(body_lines[idx + 1 : end_yaml])
            loaded = yaml.safe_load(yaml_block)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    options[str(k).strip().lower()] = "" if v is None else v
            idx = end_yaml + 1
            return options, body_lines[idx:]

    while idx < n:
        m = _COLON_OPTION_RE.match(body_lines[idx])
        if not m:
            break
        key = m.group("key").strip().lower()
        val = m.group("val").strip()
        options[key] = val
        idx += 1

    return options, body_lines[idx:]


def _unquote_if_needed(pattern: str, haystack_lines: Sequence[str]) -> str:
    if len(pattern) >= 2 and pattern[0] == pattern[-1] and pattern[0] in ("'", '"'):
        if not any(pattern in ln for ln in haystack_lines):
            inner = pattern[1:-1]
            if any(inner in ln for ln in haystack_lines):
                return inner
    return pattern


def _select_sphinx_lines(lines: list[str], spec: str) -> list[str]:
    """Select 1-based line ranges matching Sphinx `:lines:` syntax (e.g. `1-5, 8, 10-`)."""
    total = len(lines)
    if total == 0 or not spec.strip():
        return lines

    selected_indices: list[int] = []
    for part in spec.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lhs, rhs = tok.split("-", 1)
            start_1 = int(lhs.strip()) if lhs.strip() else 1
            end_1 = int(rhs.strip()) if rhs.strip() else total
            lo = max(1, start_1)
            hi = min(total, end_1)
            for one_based in range(lo, hi + 1):
                selected_indices.append(one_based - 1)
        else:
            one_based = int(tok)
            if 1 <= one_based <= total:
                selected_indices.append(one_based - 1)

    return [lines[i] for i in selected_indices]


def _apply_dedent(lines: list[str], dedent_opt: Any) -> list[str]:
    if dedent_opt is None or dedent_opt is False:
        return lines
    joined = "\n".join(lines)
    if dedent_opt is True or str(dedent_opt).strip() == "":
        return textwrap.dedent(joined).splitlines()

    s = str(dedent_opt).strip()
    try:
        n_spaces = int(s)
    except ValueError:
        return textwrap.dedent(joined).splitlines()

    if n_spaces <= 0:
        return lines
    prefix_re = re.compile(rf"^ {{0,{n_spaces}}}")
    return [prefix_re.sub("", ln) for ln in lines]


def _canonical_fence_lang_from_tokens(tokens: Sequence[str], default_lang: str = "moonbit") -> str:
    lowered = [t.lower() for t in tokens if t]
    if not lowered:
        return default_lang
    head = lowered[0]
    rest = set(lowered[1:])
    if head in _MOONBIT_LANG_ALIASES:
        if rest & _NOCHECK_FLAGS:
            return "moonbit nocheck"
        return "moonbit"
    return " ".join(tokens)


def _safe_backtick_fence(code_lines: Sequence[str], min_len: int = 3) -> str:
    max_ticks = min_len - 1
    for ln in code_lines:
        for m in re.finditer(r"`+", ln):
            max_ticks = max(max_ticks, len(m.group(0)))
    return "`" * max(min_len, max_ticks + 1)


def _resolve_literalinclude_path(
    raw_target: str,
    *,
    docs_root: Path,
    doc_path: Path | None,
    allowed_root: Path,
) -> Path:
    rel_clean = raw_target.strip().strip("'\"")
    docs_root_resolved = docs_root.resolve()
    allowed_resolved = allowed_root.resolve()

    candidates: list[Path] = []
    if rel_clean.startswith("/"):
        stripped = rel_clean.lstrip("/")
        candidates.append(docs_root_resolved / stripped)
        if (docs_root_resolved / "next" / stripped).exists():
            candidates.append(docs_root_resolved / "next" / stripped)
    else:
        if doc_path is not None:
            candidates.append(doc_path.resolve().parent / rel_clean)
        candidates.append(docs_root_resolved / rel_clean)

    chosen = candidates[0]
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break

    resolved = chosen.resolve()
    if resolved != allowed_resolved and allowed_resolved not in resolved.parents:
        raise ValueError(
            f"Blocked path traversal in {{literalinclude}} {raw_target!r} -> {resolved} "
            f"(outside {allowed_resolved})"
        )
    return resolved


def _render_literalinclude(
    raw_target: str,
    options: dict[str, Any],
    *,
    indent: str,
    docs_root: Path,
    doc_path: Path | None,
    allowed_root: Path,
    strict: bool,
) -> list[str]:
    target_path = _resolve_literalinclude_path(
        raw_target,
        docs_root=docs_root,
        doc_path=doc_path,
        allowed_root=allowed_root,
    )
    if not target_path.is_file():
        if strict:
            raise FileNotFoundError(f"{{literalinclude}} target does not exist: {target_path}")
        return [f"{indent}<!-- unresolved literalinclude: {raw_target} -->"]

    src_text = read_text_bom_safe(target_path)
    lines = src_text.splitlines()

    if "start-after" in options and str(options["start-after"]) != "":
        pat = _unquote_if_needed(str(options["start-after"]), lines)
        start_idx = next((i for i, ln in enumerate(lines) if pat in ln), None)
        if start_idx is None:
            if strict:
                raise ValueError(f":start-after: {pat!r} not found in {target_path}")
        else:
            lines = lines[start_idx + 1 :]
    elif "start-at" in options and str(options["start-at"]) != "":
        pat = _unquote_if_needed(str(options["start-at"]), lines)
        start_idx = next((i for i, ln in enumerate(lines) if pat in ln), None)
        if start_idx is None:
            if strict:
                raise ValueError(f":start-at: {pat!r} not found in {target_path}")
        else:
            lines = lines[start_idx:]

    if "end-before" in options and str(options["end-before"]) != "":
        pat = _unquote_if_needed(str(options["end-before"]), lines)
        end_idx = next((i for i, ln in enumerate(lines) if pat in ln), None)
        if end_idx is None:
            if strict:
                raise ValueError(f":end-before: {pat!r} not found in {target_path}")
        else:
            lines = lines[:end_idx]
    elif "end-at" in options and str(options["end-at"]) != "":
        pat = _unquote_if_needed(str(options["end-at"]), lines)
        end_idx = next((i for i, ln in enumerate(lines) if pat in ln), None)
        if end_idx is None:
            if strict:
                raise ValueError(f":end-at: {pat!r} not found in {target_path}")
        else:
            lines = lines[: end_idx + 1]

    if "lines" in options and str(options["lines"]).strip():
        lines = _select_sphinx_lines(lines, str(options["lines"]))

    # Strip Sphinx // start ... and // end ... markers before dedenting
    cleaned_str = strip_sphinx_region_markers("\n".join(lines))
    lines = cleaned_str.splitlines() if cleaned_str else []

    if "dedent" in options:
        lines = _apply_dedent(lines, options["dedent"])

    # Trim leading/trailing completely blank lines for clean canonical fences
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    lang_raw = str(options.get("language", "")).strip()
    if lang_raw:
        fence_info = _canonical_fence_lang_from_tokens(lang_raw.split())
    elif target_path.suffix.lower() in (".mbt", ".mbti"):
        fence_info = "moonbit"
    elif target_path.suffix.lower() == ".json":
        fence_info = "json"
    elif target_path.suffix.lower() == ".toml":
        fence_info = "toml"
    else:
        fence_info = "moonbit"

    if str(options.get("class", "")).strip().lower() in _NOCHECK_FLAGS and fence_info == "moonbit":
        fence_info = "moonbit nocheck"

    fence_ticks = _safe_backtick_fence(lines)
    out = [f"{indent}{fence_ticks}{fence_info}"]
    for ln in lines:
        out.append(f"{indent}{ln}" if ln else "")
    out.append(f"{indent}{fence_ticks}")
    return out


def expand_myst_directives(
    markdown_text: str,
    docs_root: Path,
    doc_path: Path | None = None,
    *,
    repo_root: Path | None = None,
    strict: bool = True,
) -> str:
    """Expand Sphinx MyST `{literalinclude}` directives (both backtick ```` ``` ```` and colon `:::`)
    and normalize MoonBit code fences (`{code-block} moonbit|mbt`, `mbt check`, `moonbit check`, `mbt`)
    into canonical ```` ```moonbit ```` fences (preserving `moonbit nocheck` on `nocheck` blocks).
    """
    normalized = markdown_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    trailing_nl = normalized.endswith("\n")
    src_lines = normalized.splitlines()

    docs_root_resolved = docs_root.resolve()
    if repo_root is not None:
        allowed_root = repo_root.resolve()
    elif docs_root_resolved.name == "next":
        allowed_root = docs_root_resolved.parent
    else:
        allowed_root = docs_root_resolved

    out_lines: list[str] = []
    i = 0
    n = len(src_lines)

    while i < n:
        line = src_lines[i]
        m_open = _FENCE_OPEN_RE.match(line)
        if not m_open:
            out_lines.append(line)
            i += 1
            continue

        indent = m_open.group("indent")
        fence = m_open.group("fence")
        fence_char = fence[0]
        fence_len = len(fence)
        info_raw = m_open.group("info").strip()

        # Backtick inline code spans on a single line like ```foo``` are not fenced blocks
        if fence_char == "`" and "`" in info_raw:
            out_lines.append(line)
            i += 1
            continue

        m_dir = _DIRECTIVE_INFO_RE.match(info_raw)
        directive_name = m_dir.group("directive").lower() if m_dir else None
        directive_arg = m_dir.group("arg").strip() if m_dir else ""

        # If this is a colon block that is NOT one of the code directives we transform,
        # pass its opening line through so inner directives/fences inside `:::{note}` still expand!
        if fence_char == ":" and directive_name not in ("literalinclude", "code-block", "code", "sourcecode"):
            out_lines.append(line)
            i += 1
            continue

        # Find matching closing fence line
        close_re = re.compile(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")
        j = i + 1
        while j < n and not close_re.match(src_lines[j]):
            j += 1

        if j >= n:
            # Unclosed fence: preserve verbatim
            out_lines.extend(src_lines[i:])
            break

        raw_body = [
            ln[len(indent) :] if indent and ln.startswith(indent) else ln
            for ln in src_lines[i + 1 : j]
        ]

        if directive_name == "literalinclude":
            options, _ = _parse_directive_options(raw_body)
            out_lines.extend(
                _render_literalinclude(
                    directive_arg,
                    options,
                    indent=indent,
                    docs_root=docs_root_resolved,
                    doc_path=doc_path,
                    allowed_root=allowed_root,
                    strict=strict,
                )
            )
            i = j + 1
            continue

        if directive_name in ("code-block", "code", "sourcecode"):
            options, code_lines = _parse_directive_options(raw_body)
            if "dedent" in options:
                code_lines = _apply_dedent(code_lines, options["dedent"])
            arg_tokens = directive_arg.split()
            fence_info = _canonical_fence_lang_from_tokens(arg_tokens, default_lang="")
            if fence_info.startswith("moonbit"):
                cleaned_body = strip_sphinx_region_markers("\n".join(code_lines))
                code_lines = cleaned_body.splitlines() if cleaned_body else []
                if str(options.get("class", "")).strip().lower() in _NOCHECK_FLAGS:
                    fence_info = "moonbit nocheck"
            ticks = _safe_backtick_fence(code_lines, min_len=max(3, fence_len if fence_char == "`" else 3))
            out_lines.append(f"{indent}{ticks}{fence_info}")
            for cl in code_lines:
                out_lines.append(f"{indent}{cl}" if cl else "")
            out_lines.append(f"{indent}{ticks}")
            i = j + 1
            continue

        # Standard backtick code fence: normalize mbt / mbt check / moonbit check -> moonbit
        tokens = info_raw.split()
        if tokens and tokens[0].lower() in _MOONBIT_LANG_ALIASES:
            canon_info = _canonical_fence_lang_from_tokens(tokens)
            cleaned_body = strip_sphinx_region_markers("\n".join(raw_body))
            body_out = cleaned_body.splitlines() if cleaned_body else []
            ticks = _safe_backtick_fence(body_out, min_len=fence_len)
            out_lines.append(f"{indent}{ticks}{canon_info}")
            for cl in body_out:
                out_lines.append(f"{indent}{cl}" if cl else "")
            out_lines.append(f"{indent}{ticks}")
        else:
            out_lines.extend(src_lines[i : j + 1])

        i = j + 1

    rendered = "\n".join(out_lines)
    if trailing_nl and not rendered.endswith("\n"):
        rendered += "\n"
    return rendered


def extract_moonbit_fences(markdown_text: str) -> list[tuple[int, str, str]]:
    """Extract `(start_line_1based, info_string, code_body)` for all MoonBit code fences
    in `markdown_text`.
    """
    normalized = markdown_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.splitlines()
    fences: list[tuple[int, str, str]] = []

    i = 0
    n = len(lines)
    while i < n:
        m_open = _FENCE_OPEN_RE.match(lines[i])
        if not m_open:
            i += 1
            continue
        indent = m_open.group("indent")
        fence = m_open.group("fence")
        fence_char = fence[0]
        fence_len = len(fence)
        info_raw = m_open.group("info").strip()

        if fence_char == "`" and "`" in info_raw:
            i += 1
            continue

        m_dir = _DIRECTIVE_INFO_RE.match(info_raw)
        directive_name = m_dir.group("directive").lower() if m_dir else None
        if fence_char == ":" and directive_name not in ("code-block", "code", "sourcecode"):
            i += 1
            continue

        close_re = re.compile(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")
        j = i + 1
        while j < n and not close_re.match(lines[j]):
            j += 1
        if j >= n:
            break

        is_mbt = False
        effective_info = info_raw
        body_lines = [
            ln[len(indent) :] if indent and ln.startswith(indent) else ln
            for ln in lines[i + 1 : j]
        ]
        if directive_name in ("code-block", "code", "sourcecode"):
            arg = m_dir.group("arg").strip() if m_dir else ""
            toks = arg.split()
            if toks and toks[0].lower() in _MOONBIT_LANG_ALIASES:
                is_mbt = True
                opts, body_lines = _parse_directive_options(body_lines)
                effective_info = _canonical_fence_lang_from_tokens(toks)
                if str(opts.get("class", "")).strip().lower() in _NOCHECK_FLAGS:
                    effective_info = "moonbit nocheck"
        else:
            toks = info_raw.split()
            if toks and toks[0].lower() in _MOONBIT_LANG_ALIASES:
                is_mbt = True

        if is_mbt:
            code_str = "\n".join(body_lines)
            if code_str and not code_str.endswith("\n"):
                code_str += "\n"
            fences.append((i + 1, effective_info, code_str))

        i = j + 1

    return fences


_MISSING_CONTEXT_DIAG_RE = re.compile(
    r"(?i)(?:\bunbound\b|\bundefined\b|\bnot\s+found\b|\bnot\s+defined\b|\bnot\s+in\s+scope\b"
    r"|\bhas\s+no\s+(?:method|field)\b|\bdoes\s+not\s+implement\b"
    r"|\bno\s+record\s+definition\b|\bis\s+not\s+a\s+constructor\b|\bno\s+such\b"
    r"|\bcannot\s+find\b|\bunknown\s+(?:type|constructor|field|method|trait|label)\b"
    r"|\bconstructor\b.*\bnot\b|\btrait\b.*\bnot\b)"
)
_STMT_BINDING_RE = re.compile(r"\b(?:let|fn)\b")


def _is_potentially_missing_context_error(chk_or_eval: Any) -> bool:
    """Return True iff the compile failure mentions an unbound/undefined symbol, type, method,
    field, constructor, or trait impl that earlier fences in the same document could supply.
    Avoids wasting extra `moon check` invocations on self-contained type mismatches.
    """
    msgs: list[str] = []
    for diag in getattr(chk_or_eval, "error_diagnostics", None) or ():
        msg = str(getattr(diag, "message", "") or "").strip()
        if msg:
            msgs.append(msg)
    if not msgs:
        raw_txt = str(
            getattr(chk_or_eval, "raw_output", "")
            or getattr(chk_or_eval, "stderr", "")
            or ""
        ).strip()
        if not raw_txt:
            return True
        msgs.append(raw_txt)
    return any(_MISSING_CONTEXT_DIAG_RE.search(m) for m in msgs)


def _extract_non_test_symbol_names(ana: Mapping[str, Any]) -> set[str]:
    names: set[str] = set()
    for sym in ana.get("symbols") or ():
        if not isinstance(sym, Mapping):
            continue
        if str(sym.get("kind") or "") == "test":
            continue
        sname = str(sym.get("name") or "").strip()
        if sname:
            names.add(sname)
    return names


def _build_cumulative_top_context(
    accumulated_top_fences: Sequence[tuple[str, set[str]]],
    current_symbols: set[str],
) -> str:
    """Build chronological cumulative top-level context from earlier passing fences,
    dropping older fences whose top-level symbol names clash with the current fence or
    with a newer earlier fence (newest-wins deduplication).
    """
    if not accumulated_top_fences:
        return ""
    claimed = set(current_symbols)
    kept_rev: list[str] = []
    for prev_code, prev_syms in reversed(accumulated_top_fences):
        if prev_syms and (prev_syms & claimed):
            continue
        kept_rev.append(prev_code.rstrip())
        claimed.update(prev_syms)
    if not kept_rev:
        return ""
    kept_rev.reverse()
    return "\n\n".join(kept_rev) + "\n"


def validate_doc_code_fences(
    markdown_text: str,
    bridge: MbtCoreBridge,
    *,
    sandbox_pool: SnippetSandboxPool | None = None,
    doc_id: str = "doc",
    cumulative_context: bool = True,
) -> DocFenceValidationReport:
    """Validate all MoonBit code fences in a `.md` / `.mbt.md` document via `MbtCoreBridge.analyze_source`
    (`has_parse_error == False` and `legacy_bang_call == 0`), plus optional `SnippetSandboxPool`
    Wasm compile verification. Intentional error blocks marked `nocheck` are skipped/quarantined.

    When `cumulative_context=True` (default), multi-code-block tutorials where later fences
    reference types/functions/bindings defined in earlier passing fences are retried against
    conflict-free cumulative context from preceding fences in the same document.
    """
    raw_fences = extract_moonbit_fences(markdown_text)
    if not raw_fences:
        return DocFenceValidationReport(
            passed=True,
            total_moonbit_fences=0,
            checked_fences=0,
            passed_fences=0,
            failed_fences=0,
            skipped_nocheck_fences=0,
            fence_results=[],
        )

    batch_reqs: list[dict[str, Any]] = []
    pending_indices: list[int] = []
    pre_results: dict[int, DocFenceCheckResult] = {}

    for idx, (start_line, info_str, code) in enumerate(raw_fences):
        info_tokens = {t.lower() for t in info_str.split()[1:]}
        if info_tokens & _NOCHECK_FLAGS:
            pre_results[idx] = DocFenceCheckResult(
                fence_index=idx,
                start_line=start_line,
                info_string=info_str,
                code=code,
                skipped_nocheck=True,
                passed=True,
                has_parse_error=False,
                legacy_bang_count=0,
            )
            continue

        if not code.strip():
            pre_results[idx] = DocFenceCheckResult(
                fence_index=idx,
                start_line=start_line,
                info_string=info_str,
                code=code,
                skipped_nocheck=False,
                passed=True,
                has_parse_error=False,
                legacy_bang_count=0,
                compile_verified=(True if sandbox_pool is not None else None),
            )
            continue

        pending_indices.append(idx)
        batch_reqs.append(
            {
                "id": str(idx),
                "op": "analyze_source",
                "filename": f"{doc_id}_fence_{idx}.mbt",
                "content": code,
            }
        )

    raw_responses = bridge.execute_batch(batch_reqs) if batch_reqs else []
    ana_by_idx: dict[int, dict[str, Any]] = {}
    for resp in raw_responses:
        r_idx = int(resp["id"])
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core analyze_source failed on fence {r_idx}: {resp.get('error')}")
        ana_by_idx[r_idx] = resp["result"]

    # Statement-level snippets in `.mbt.md` / `mbt check` fences may require an implicit `test { ... }` wrapper
    wrap_candidates: list[dict[str, Any]] = []
    for idx in pending_indices:
        ana = ana_by_idx[idx]
        legacy_bang = int(ana.get("feature_counts", {}).get("legacy_bang_call", 0))
        lex_errs = int(ana.get("lexical_error_count", 0))
        if bool(ana.get("has_parse_error", True)) and lex_errs == 0 and legacy_bang == 0:
            _, _, code = raw_fences[idx]
            wrap_candidates.append(
                {
                    "id": str(idx),
                    "op": "analyze_source",
                    "filename": f"{doc_id}_fence_{idx}_wrapped.mbt",
                    "content": f"test {{\n{code}\n}}\n",
                }
            )

    wrapped_by_idx: dict[int, dict[str, Any]] = {}
    if wrap_candidates:
        for resp in bridge.execute_batch(wrap_candidates):
            r_idx = int(resp["id"])
            if resp.get("ok"):
                wrapped_by_idx[r_idx] = resp["result"]

    final_results: list[DocFenceCheckResult] = []
    checked_count = 0
    passed_count = 0
    failed_count = 0
    skipped_count = 0
    accumulated_top_fences: list[tuple[str, set[str]]] = []
    accumulated_stmt_fences: list[str] = []

    def _first_check_error(chk_res: Any) -> str:
        if getattr(chk_res, "error_diagnostics", None):
            msg = str(chk_res.error_diagnostics[0].message).splitlines()[0].strip()
            if msg:
                return msg
        raw_out = str(getattr(chk_res, "raw_output", "") or "")
        snippet_err = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
        return snippet_err[0] if snippet_err else "moon_check_failed"

    for idx, (start_line, info_str, code) in enumerate(raw_fences):
        if idx in pre_results:
            res_item = pre_results[idx]
            if res_item.skipped_nocheck:
                skipped_count += 1
            else:
                checked_count += 1
                passed_count += 1
            final_results.append(res_item)
            continue

        checked_count += 1
        ana = ana_by_idx[idx]
        legacy_bang = int(ana.get("feature_counts", {}).get("legacy_bang_call", 0))
        has_parse_err = bool(ana.get("has_parse_error", True))
        wrapped_test = False

        if has_parse_err and idx in wrapped_by_idx:
            w_ana = wrapped_by_idx[idx]
            w_bang = int(w_ana.get("feature_counts", {}).get("legacy_bang_call", 0))
            if not bool(w_ana.get("has_parse_error", True)) and w_bang == 0:
                has_parse_err = False
                legacy_bang = 0
                wrapped_test = True
                ana = w_ana

        reason: str | None = None
        if legacy_bang > 0:
            reason = f"legacy_bang_call:{legacy_bang}"
        elif has_parse_err:
            reason = "parse_error"

        compile_ok: bool | None = None
        used_cum_ctx = False
        cur_non_test_syms = _extract_non_test_symbol_names(ana) if not wrapped_test else set()

        if reason is None and sandbox_pool is not None:
            check_impl_fn = getattr(sandbox_pool, "check_impl_only", None)
            if callable(check_impl_fn):
                check_payload = (
                    f"test {{\n  ignore({{\n{code}\n  }})\n}}\n"
                    if wrapped_test
                    else code
                )
                chk_res = check_impl_fn(check_payload, deny_warn=False)
                compile_ok = bool(chk_res.passed)

                if (
                    not compile_ok
                    and cumulative_context
                    and _is_potentially_missing_context_error(chk_res)
                ):
                    cum_top_ctx = _build_cumulative_top_context(
                        accumulated_top_fences, cur_non_test_syms
                    )
                    if cum_top_ctx:
                        chk_cum = check_impl_fn(
                            check_payload,
                            context_code=cum_top_ctx,
                            deny_warn=False,
                        )
                        if bool(chk_cum.passed):
                            compile_ok = True
                            used_cum_ctx = True
                        else:
                            chk_res = chk_cum

                    if not compile_ok and wrapped_test and accumulated_stmt_fences:
                        merged_stmts = "\n".join(
                            [s.rstrip() for s in accumulated_stmt_fences] + [code.rstrip()]
                        )
                        merged_payload = f"test {{\n  ignore({{\n{merged_stmts}\n  }})\n}}\n"
                        chk_stmt = check_impl_fn(
                            merged_payload,
                            context_code=cum_top_ctx,
                            deny_warn=False,
                        )
                        if bool(chk_stmt.passed):
                            compile_ok = True
                            used_cum_ctx = True
                        else:
                            chk_res = chk_stmt

                if not compile_ok:
                    reason = f"compile_error:{_first_check_error(chk_res)}"
            else:
                if wrapped_test:
                    test_payload = f"test {{\n  ignore({{\n{code}\n  }})\n}}\n"
                elif int(ana.get("feature_counts", {}).get("test_block", 0)) > 0:
                    test_payload = code
                else:
                    test_payload = f'{code}\n\ntest "__doc_compile_probe" {{\n  ()\n}}\n'

                eval_res = sandbox_pool.verify_submission(
                    task_id=f"{doc_id}#fence{idx}",
                    impl_code="",
                    test_code=test_payload,
                    test_filename="doc_fence_wbtest.mbt",
                    enforce_anticheat=False,
                    deny_warn=False,
                )
                compile_ok = eval_res.compile_passed
                if (
                    not compile_ok
                    and cumulative_context
                    and _is_potentially_missing_context_error(eval_res)
                ):
                    cum_top_ctx = _build_cumulative_top_context(
                        accumulated_top_fences, cur_non_test_syms
                    )
                    if cum_top_ctx:
                        eval_cum = sandbox_pool.verify_submission(
                            task_id=f"{doc_id}#fence{idx}#ctx",
                            impl_code=cum_top_ctx,
                            test_code=test_payload,
                            test_filename="doc_fence_wbtest.mbt",
                            enforce_anticheat=False,
                            deny_warn=False,
                        )
                        if eval_cum.compile_passed:
                            compile_ok = True
                            used_cum_ctx = True
                        else:
                            eval_res = eval_cum
                    if not compile_ok and wrapped_test and accumulated_stmt_fences:
                        merged_stmts = "\n".join(
                            [s.rstrip() for s in accumulated_stmt_fences] + [code.rstrip()]
                        )
                        merged_payload = f"test {{\n  ignore({{\n{merged_stmts}\n  }})\n}}\n"
                        eval_stmt = sandbox_pool.verify_submission(
                            task_id=f"{doc_id}#fence{idx}#stmtctx",
                            impl_code=cum_top_ctx,
                            test_code=merged_payload,
                            test_filename="doc_fence_wbtest.mbt",
                            enforce_anticheat=False,
                            deny_warn=False,
                        )
                        if eval_stmt.compile_passed:
                            compile_ok = True
                            used_cum_ctx = True
                        else:
                            eval_res = eval_stmt

                if not compile_ok:
                    snippet_err = eval_res.stderr.strip().splitlines()
                    first_err = snippet_err[0] if snippet_err else "moon_check_failed"
                    reason = f"compile_error:{first_err}"

        fence_passed = reason is None
        if fence_passed:
            passed_count += 1
            if wrapped_test:
                # Only accumulate statement fences that introduce local bindings (`let`/`fn`) so
                # pure non-Unit expression snippets (e.g. `a + 5`) never poison later fences with
                # `moonc` Error [4139] ("value cannot be implicitly ignored").
                code_no_comments = re.sub(r"//[^\n]*", "", code)
                if _STMT_BINDING_RE.search(code_no_comments):
                    accumulated_stmt_fences.append(code)
            else:
                test_blk_cnt = int(ana.get("feature_counts", {}).get("test_block", 0))
                if test_blk_cnt == 0 or cur_non_test_syms:
                    accumulated_top_fences.append((code, cur_non_test_syms))
        else:
            failed_count += 1

        final_results.append(
            DocFenceCheckResult(
                fence_index=idx,
                start_line=start_line,
                info_string=info_str,
                code=code,
                skipped_nocheck=False,
                passed=fence_passed,
                has_parse_error=has_parse_err,
                legacy_bang_count=legacy_bang,
                wrapped_as_test_body=wrapped_test,
                compile_verified=compile_ok,
                used_cumulative_context=used_cum_ctx,
                rejection_reason=reason,
            )
        )

    return DocFenceValidationReport(
        passed=(failed_count == 0),
        total_moonbit_fences=len(raw_fences),
        checked_fences=checked_count,
        passed_fences=passed_count,
        failed_fences=failed_count,
        skipped_nocheck_fences=skipped_count,
        fence_results=final_results,
    )


def extract_apache2_code_examples(
    repo_dir: Path,
    *,
    apache2_dirs: Sequence[str] = ("next/sources", "next/example"),
    bridge: MbtCoreBridge | None = None,
) -> list[ApacheCodeExample]:
    """Extract standalone `Apache-2.0` code example files from `next/sources/` and `next/example/`,
    stripping Sphinx `// start ...` and `// end ...` region markers and optionally validating `.mbt` files.
    """
    repo_resolved = repo_dir.resolve()
    raw_items: list[tuple[str, Path, str]] = []

    for sub in apache2_dirs:
        sub_dir = repo_resolved / sub.strip("/")
        if not sub_dir.is_dir():
            continue
        for fpath in iter_project_files(
            sub_dir,
            suffixes=(".mbt", ".mbti"),
            filenames=("moon.mod", "moon.pkg", "moon.mod.json", "moon.pkg.json"),
        ):
            rel_posix = fpath.resolve().relative_to(repo_resolved).as_posix()
            text = read_text_bom_safe(fpath)
            if fpath.suffix.lower() in (".mbt", ".mbti"):
                text = strip_sphinx_region_markers(text)
            raw_items.append((rel_posix, fpath, text))

    ana_map: dict[str, dict[str, Any]] = {}
    if bridge is not None:
        mbt_reqs = [
            {"id": rel, "op": "analyze_source", "filename": rel, "content": txt}
            for rel, fp, txt in raw_items
            if fp.suffix.lower() == ".mbt"
        ]
        if mbt_reqs:
            for resp in bridge.execute_batch(mbt_reqs):
                if resp.get("ok"):
                    ana_map[str(resp["id"])] = resp["result"]

    examples: list[ApacheCodeExample] = []
    for rel_posix, fpath, cleaned_text in raw_items:
        digest = sha256_bytes(cleaned_text.encode("utf-8"))
        has_err: bool | None = None
        bang_cnt: int | None = None
        valid_1_0: bool | None = None
        if fpath.suffix.lower() == ".mbt" and rel_posix in ana_map:
            ana = ana_map[rel_posix]
            has_err = bool(ana.get("has_parse_error", True))
            bang_cnt = int(ana.get("feature_counts", {}).get("legacy_bang_call", 0))
            valid_1_0 = (not has_err) and (bang_cnt == 0)

        examples.append(
            ApacheCodeExample(
                rel_path=rel_posix,
                spdx_license="Apache-2.0",
                content=cleaned_text,
                sha256=digest,
                has_parse_error=has_err,
                legacy_bang_count=bang_cnt,
                valid_1_0=valid_1_0,
            )
        )

    return examples


def build_moonbit_docs_corpus(
    repo_dir: Path,
    bridge: MbtCoreBridge,
    *,
    docs_root_rel: str = "next",
    apache2_code_dirs: Sequence[str] = ("next/sources", "next/example"),
    cutoff_utc: str | int = PROSE_CC_BY_SA_CUTOFF_UTC,
    sandbox_pool: SnippetSandboxPool | None = None,
    strict_includes: bool = True,
) -> DocsBuildResult:
    """Audit, expand, and validate an entire `moonbit-docs` checkout:
    1. Enforce `verify_not_shallow(repo_dir)`.
    2. Extract standalone `Apache-2.0` code examples from `next/sources` and `next/example`.
    3. Gate every prose `.md` / `.mbt.md` (and `.po` translation) under `next/` against `2024-07-04T00:00:00Z`
       using `git log --follow -M40% --diff-filter=A` + `git blame -C -C -w --line-porcelain` + locale source mapping.
    4. Expand MyST `{literalinclude}` directives and validate all MoonBit 1.0 code fences.
    """
    repo_resolved = repo_dir.resolve()
    verify_not_shallow(repo_resolved)
    head_sha = get_head_sha(repo_resolved)
    cutoff_epoch = parse_cutoff_epoch(cutoff_utc)

    apache2_examples = extract_apache2_code_examples(
        repo_resolved,
        apache2_dirs=apache2_code_dirs,
        bridge=bridge,
    )

    docs_root_dir = repo_resolved / docs_root_rel.strip("/")
    apache_prefixes = tuple(f"{d.strip('/')}/" for d in apache2_code_dirs)

    accepted_prose: list[ProcessedDocRecord] = []
    rejected_copyright: list[DocCopyrightAudit] = []
    rejected_fences: list[ProcessedDocRecord] = []

    if not docs_root_dir.is_dir():
        return DocsBuildResult(
            head_sha=head_sha,
            cutoff_epoch=cutoff_epoch,
            accepted_prose_docs=accepted_prose,
            rejected_copyright_audits=rejected_copyright,
            rejected_fence_docs=rejected_fences,
            apache2_examples=apache2_examples,
        )

    for fpath in iter_project_files(docs_root_dir, suffixes=(".md", ".po")):
        rel_posix = fpath.resolve().relative_to(repo_resolved).as_posix()
        if any(rel_posix.startswith(pfx) for pfx in apache_prefixes):
            continue

        audit = audit_doc_file_copyright(
            repo_resolved,
            rel_posix,
            cutoff_epoch=cutoff_epoch,
            docs_root=docs_root_rel,
            _skip_shallow_check=True,
        )
        if not audit.eligible_cc_by_sa:
            rejected_copyright.append(audit)
            continue

        # `.po` catalogs are audited for translation compliance; prose documents are `.md` / `.mbt.md`
        if not rel_posix.endswith(".md"):
            continue

        raw_md = read_text_bom_safe(fpath)
        expanded_md = expand_myst_directives(
            raw_md,
            docs_root=docs_root_dir,
            doc_path=fpath,
            repo_root=repo_resolved,
            strict=strict_includes,
        )
        fence_report = validate_doc_code_fences(
            expanded_md,
            bridge=bridge,
            sandbox_pool=sandbox_pool,
            doc_id=rel_posix,
        )
        rec = ProcessedDocRecord(
            rel_path=rel_posix,
            spdx_license="CC-BY-SA-4.0",
            source_sha=head_sha,
            expanded_markdown=expanded_md,
            sha256=sha256_bytes(expanded_md.encode("utf-8")),
            copyright_audit=audit,
            fence_report=fence_report,
        )
        if fence_report.passed:
            accepted_prose.append(rec)
        else:
            rejected_fences.append(rec)

    return DocsBuildResult(
        head_sha=head_sha,
        cutoff_epoch=cutoff_epoch,
        accepted_prose_docs=accepted_prose,
        rejected_copyright_audits=rejected_copyright,
        rejected_fence_docs=rejected_fences,
        apache2_examples=apache2_examples,
    )


_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_]+")


def materialize_apache2_examples_workspace(
    apache2_examples: Sequence[ApacheCodeExample | Mapping[str, Any]],
    dest_dir: Path,
    *,
    clean_dest: bool = True,
) -> list[Path]:
    """Materialize extracted `moonbit-docs` `Apache-2.0` code examples (`next/sources`, `next/example`)
    into a clean local workspace of MoonBit modules ready for Stage 2/3/4 ingestion.

    - Real multi-file example modules containing `moon.mod` or `moon.mod.json` are preserved intact.
    - Standalone valid `.mbt` example files outside any `moon.mod` tree are wrapped into isolated
      single-file Apache-2.0 modules under `<dest_dir>/_standalone/` so `CptCorpusBuilder` and
      `sft_builder` can compile-verify each example independently without cross-file symbol clashes.
    - When `clean_dest=True` (default), clears previous materialized output before writing so
      deleted upstream examples never linger across runs.
    """
    dest_resolved = dest_dir.resolve()
    if clean_dest and dest_resolved.exists():
        force_rmtree(dest_resolved)
    dest_resolved.mkdir(parents=True, exist_ok=True)

    normalized_items: list[tuple[str, str, bool | None]] = []
    for item in apache2_examples:
        if isinstance(item, ApacheCodeExample):
            rel_raw = item.rel_path
            content = item.content
            valid_1_0 = item.valid_1_0
        elif isinstance(item, Mapping):
            rel_raw = str(item.get("rel_path") or "")
            content = str(item.get("content") or "")
            raw_v = item.get("valid_1_0")
            valid_1_0 = bool(raw_v) if raw_v is not None else None
        else:
            continue

        rel_clean = rel_raw.replace("\\", "/").lstrip("/")
        if not rel_clean or ".." in rel_clean.split("/"):
            raise ValueError(f"Blocked path traversal in apache2 example rel_path: {rel_raw!r}")
        out_fp = (dest_resolved / rel_clean).resolve()
        if dest_resolved not in out_fp.parents:
            raise ValueError(f"Blocked path traversal in apache2 example rel_path: {rel_raw!r}")
        write_text_lf_nobom(out_fp, content)
        normalized_items.append((rel_clean, content, valid_1_0))

    # Discover top-level real MoonBit modules inside the materialized tree
    manifest_parents = sorted(
        {
            fp.parent.resolve()
            for fp in iter_project_files(dest_resolved, filenames=("moon.mod", "moon.mod.json"))
            if "_standalone" not in fp.relative_to(dest_resolved).parts
        },
        key=lambda p: (len(p.parts), p.as_posix()),
    )
    real_modules: list[Path] = []
    for cand in manifest_parents:
        if not any(parent in cand.parents for parent in real_modules):
            real_modules.append(cand)

    # Wrap loose valid `.mbt` examples outside real modules into isolated standalone modules
    standalone_modules: list[Path] = []
    standalone_root = dest_resolved / "_standalone"
    for idx, (rel_clean, content, valid_1_0) in enumerate(
        sorted(normalized_items, key=lambda t: t[0])
    ):
        if not rel_clean.lower().endswith(".mbt"):
            continue
        if valid_1_0 is False:
            continue
        abs_fp = (dest_resolved / rel_clean).resolve()
        if any(mod_root in abs_fp.parents or abs_fp.parent == mod_root for mod_root in real_modules):
            continue
        stem = _SAFE_SLUG_RE.sub("_", Path(rel_clean).stem).strip("_") or "example"
        mod_slug = f"{idx:04d}_{stem[:40]}"
        mod_dir = standalone_root / mod_slug
        write_text_lf_nobom(
            mod_dir / "moon.mod",
            f'name = "moonbitlang/docs_example_{idx:04d}"\nversion = "0.1.0"\nlicense = "Apache-2.0"\n',
        )
        write_text_lf_nobom(mod_dir / "moon.pkg", "\n")
        write_text_lf_nobom(mod_dir / Path(rel_clean).name, content)
        standalone_modules.append(mod_dir.resolve())

    return [*real_modules, *standalone_modules]


_BADGE_HOST_PATTERN = (
    r"(?:img\.shields\.io|shields\.io|badgen\.net|codecov\.io|coveralls\.io|"
    r"travis-ci\.(?:org|com)|circleci\.com|badges\.gitter\.im|badge\.fury\.io|"
    r"github\.com/[^/\s)]+/[^/\s)]+/(?:actions/)?workflows/[^/\s)]+/badge\.svg|"
    r"mooncakes\.io/[^/\s)]*badge|[^/\s)]*badge\.svg)"
)
_MD_BADGE_TOKEN_RE = re.compile(
    rf"(?:\[\s*!\[[^\]]*\]\(\s*https?://[^\s)]*{_BADGE_HOST_PATTERN}[^\s)]*\s*\)\s*\]\([^)]*\)"
    rf"|!\[[^\]]*\]\(\s*https?://[^\s)]*{_BADGE_HOST_PATTERN}[^\s)]*\s*\))",
    re.IGNORECASE,
)
_MD_REF_BADGE_TOKEN_RE = re.compile(
    r"(?:\[\s*!\[[^\]]*\]\[[^\]]*(?:badge|shields|ci|build|coverage|license|version|status)[^\]]*\]\s*\]\[[^\]]*\]"
    r"|!\[[^\]]*\]\[[^\]]*(?:badge|shields|ci|build|coverage|license|version|status)[^\]]*\])",
    re.IGNORECASE,
)
_MD_BADGE_REF_DEF_RE = re.compile(
    rf"^[ \t]*\[[^\]]+\]:[ \t]*https?://[^\s]*{_BADGE_HOST_PATTERN}\S*[ \t]*$",
    re.IGNORECASE,
)
_HTML_BADGE_IMG_RE = re.compile(
    rf"<img\b[^>]*src=[\"']https?://[^\"']*{_BADGE_HOST_PATTERN}[^\"']*[\"'][^>]*>",
    re.IGNORECASE,
)
_HTML_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_HTML_TAG_STRIP_RE = re.compile(r"</?(?:p|div|a|span|center|br|img)\b[^>]*>", re.IGNORECASE)
_HTML_ENTITY_NBSP_RE = re.compile(r"&nbsp;", re.IGNORECASE)
_HTML_BLOCK_OPEN_RE = re.compile(r"^[ \t]*<(?P<tag>p|div|center)\b[^>]*>", re.IGNORECASE)

_PROSE_ALLOWED_ROOT_DOC_NAMES: frozenset[str] = frozenset(
    {
        "design.md",
        "design.mbt.md",
        "architecture.md",
        "architecture.mbt.md",
        "guide.md",
        "guide.mbt.md",
        "tutorial.md",
        "tutorial.mbt.md",
        "overview.md",
        "overview.mbt.md",
        "spec.md",
        "manual.md",
    }
)
_PROSE_EXCLUDED_DOC_STEMS: frozenset[str] = frozenset(
    {
        "changelog",
        "changes",
        "history",
        "license",
        "copying",
        "notice",
        "third_party_notices",
        "code_of_conduct",
        "security",
        "contributing",
        "authors",
        "contributors",
        "patents",
        "funding",
        "pull_request_template",
        "issue_template",
        "todo",
    }
)
_PROSE_EXCLUDED_DIR_PARTS: frozenset[str] = frozenset(
    {
        ".github",
        "fixtures",
        "testdata",
        "test_fixtures",
        "snapshots",
        "vendor",
    }
)


@dataclass(frozen=True)
class PermissiveRepoProseDoc:
    """Validated README / design-doc prose document extracted from a permissive MoonBit repository."""

    rel_path: str
    abs_path: str
    doc_type: str
    cleaned_markdown: str
    sha256: str
    prose_chars: int
    fence_report: DocFenceValidationReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "abs_path": self.abs_path,
            "doc_type": self.doc_type,
            "cleaned_markdown": self.cleaned_markdown,
            "sha256": self.sha256,
            "prose_chars": self.prose_chars,
            "fence_report": self.fence_report.to_dict(),
        }


def _is_badge_only_html_fragment(fragment: str) -> bool:
    has_html_badge = bool(_HTML_BADGE_IMG_RE.search(fragment))
    has_md_badge = bool(_MD_BADGE_TOKEN_RE.search(fragment) or _MD_REF_BADGE_TOKEN_RE.search(fragment))
    if not (has_html_badge or has_md_badge):
        return False
    without_badge_imgs = _HTML_BADGE_IMG_RE.sub("", fragment)
    # Never strip blocks that also include a non-badge image (e.g. a project logo)
    if _HTML_IMG_TAG_RE.search(without_badge_imgs):
        return False
    rem = _MD_BADGE_TOKEN_RE.sub("", without_badge_imgs)
    rem = _MD_REF_BADGE_TOKEN_RE.sub("", rem)
    rem = _HTML_TAG_STRIP_RE.sub("", rem)
    rem = _HTML_ENTITY_NBSP_RE.sub("", rem)
    return not rem.strip(" \t\r\n|·•-")


def _is_badge_only_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _MD_BADGE_REF_DEF_RE.match(stripped):
        return True
    # Markdown inline or reference badges (one or more separated by whitespace/pipes)
    rem_md = _MD_BADGE_TOKEN_RE.sub("", stripped)
    rem_md = _MD_REF_BADGE_TOKEN_RE.sub("", rem_md)
    if rem_md != stripped and not rem_md.strip(" \t|·•-"):
        return True
    # HTML badge-only lines (<p align="center"><a ...><img src="...shields.io..."></a></p>)
    if _HTML_BADGE_IMG_RE.search(stripped):
        return _is_badge_only_html_fragment(stripped)
    return False


def _match_multiline_html_badge_block_end(lines: Sequence[str], start_idx: int, max_lines: int = 30) -> int | None:
    """If `lines[start_idx]` opens a multi-line `<p>` / `<div>` / `<center>` block that contains
    ONLY badge images/links (and zero prose or non-badge images), return its inclusive closing
    line index; otherwise return `None`.
    """
    m_open = _HTML_BLOCK_OPEN_RE.match(lines[start_idx])
    if not m_open:
        return None
    tag = m_open.group("tag").lower()
    open_re = re.compile(rf"<{tag}\b[^>]*>", re.IGNORECASE)
    close_re = re.compile(rf"</{tag}\s*>", re.IGNORECASE)
    depth = len(open_re.findall(lines[start_idx])) - len(close_re.findall(lines[start_idx]))
    if depth <= 0:
        return None
    limit = min(len(lines), start_idx + max_lines)
    j = start_idx + 1
    while j < limit:
        if _FENCE_OPEN_RE.match(lines[j]):
            return None
        depth += len(open_re.findall(lines[j])) - len(close_re.findall(lines[j]))
        if depth <= 0:
            fragment = "\n".join(lines[start_idx : j + 1])
            return j if _is_badge_only_html_fragment(fragment) else None
        j += 1
    return None


def clean_repo_markdown_prose(raw_markdown: str) -> str:
    """Clean a permissive repository's Markdown prose for CPT ingestion:
    - Normalizes UTF-8 BOM / CRLF -> LF,
    - Removes CI/shields/coverage badge-only lines and multi-line HTML badge wrapper blocks outside code fences,
    - Normalizes MoonBit fences (`mbt`, `mbt check`, `moonbit check` -> `moonbit`, preserving `moonbit nocheck`)
      and strips Sphinx `// start` / `// end` region markers inside MoonBit fences,
    - Collapses excessive blank lines (3+ -> 2) outside code fences.
    """
    norm = raw_markdown.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.splitlines()
    out_lines: list[str] = []
    i = 0
    n = len(lines)
    blank_run = 0

    while i < n:
        line = lines[i]
        m_open = _FENCE_OPEN_RE.match(line)
        if m_open and not (m_open.group("fence")[0] == "`" and "`" in m_open.group("info")):
            indent = m_open.group("indent")
            fence = m_open.group("fence")
            fence_char = fence[0]
            fence_len = len(fence)
            info_raw = m_open.group("info").strip()
            if fence_char == ":":
                # Keep non-code colon containers verbatim
                if not _is_badge_only_line(line):
                    out_lines.append(line)
                    blank_run = 0
                i += 1
                continue

            close_re = re.compile(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$")
            j = i + 1
            while j < n and not close_re.match(lines[j]):
                j += 1
            if j >= n:
                out_lines.extend(lines[i:])
                break

            raw_body = [
                ln[len(indent) :] if indent and ln.startswith(indent) else ln
                for ln in lines[i + 1 : j]
            ]
            tokens = info_raw.split()
            if tokens and tokens[0].lower() in _MOONBIT_LANG_ALIASES:
                canon_info = _canonical_fence_lang_from_tokens(tokens)
                cleaned_body = strip_sphinx_region_markers("\n".join(raw_body))
                body_out = cleaned_body.splitlines() if cleaned_body else []
                ticks = _safe_backtick_fence(body_out, min_len=fence_len)
                out_lines.append(f"{indent}{ticks}{canon_info}")
                for cl in body_out:
                    out_lines.append(f"{indent}{cl}" if cl else "")
                out_lines.append(f"{indent}{ticks}")
            else:
                out_lines.extend(lines[i : j + 1])
            blank_run = 0
            i = j + 1
            continue

        badge_block_end = _match_multiline_html_badge_block_end(lines, i)
        if badge_block_end is not None:
            i = badge_block_end + 1
            continue

        if _is_badge_only_line(line):
            i += 1
            continue

        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                out_lines.append("")
        else:
            blank_run = 0
            out_lines.append(line.rstrip())
        i += 1

    rendered = "\n".join(out_lines).strip()
    return (rendered + "\n") if rendered else ""


def _count_non_fence_prose_chars(markdown_text: str) -> int:
    lines = markdown_text.splitlines()
    total = 0
    i = 0
    n = len(lines)
    while i < n:
        m_open = _FENCE_OPEN_RE.match(lines[i])
        if m_open and m_open.group("fence")[0] in ("`", "~") and "`" not in m_open.group("info"):
            fc = m_open.group("fence")[0]
            flen = len(m_open.group("fence"))
            close_re = re.compile(rf"^[ \t]*{re.escape(fc)}{{{flen},}}[ \t]*$")
            j = i + 1
            while j < n and not close_re.match(lines[j]):
                j += 1
            i = j + 1
            continue
        total += len(lines[i].strip())
        i += 1
    return total


def _is_eligible_repo_prose_rel_path(rel_posix: str) -> bool:
    rel_clean = rel_posix.replace("\\", "/").lstrip("/")
    if not rel_clean:
        return False
    parts = rel_clean.split("/")
    low_parts = [p.lower() for p in parts]
    if any(p in _PROSE_EXCLUDED_DIR_PARTS for p in low_parts[:-1]):
        return False

    fname = low_parts[-1]
    if not fname.endswith(".md"):
        return False

    stem = fname[:-7] if fname.endswith(".mbt.md") else fname[:-3]
    base_stem = stem.split(".", 1)[0]
    if base_stem in _PROSE_EXCLUDED_DOC_STEMS or stem in _PROSE_EXCLUDED_DOC_STEMS:
        return False

    if len(parts) == 1:
        return fname.startswith("readme") or fname in _PROSE_ALLOWED_ROOT_DOC_NAMES
    if low_parts[0] in ("docs", "doc"):
        return True
    # Nested sub-package README.mbt.md or README.md at depth 2 (e.g. `src/README.mbt.md`)
    if len(parts) == 2 and fname in ("readme.md", "readme.mbt.md"):
        return True
    return False


def extract_permissive_repo_prose_docs(
    repo_dir: Path,
    *,
    source_repo: str,
    repo_url: str = "",
    license_status: str = "permissive",
    spdx_license: str = "",
    assigned_cluster: str = "cpt_cluster",
    allowed_stages: Collection[str] | None = ("cpt",),
    dirty_rels: Collection[str] = (),
    excluded_urls: Iterable[str] | None = None,
    sources_yaml_path: Path | None = None,
    bridge: MbtCoreBridge | None = None,
    sandbox_pool: SnippetSandboxPool | None = None,
    min_prose_chars: int = 120,
    min_non_empty_lines: int = 4,
    max_file_bytes: int = 256 * 1024,
) -> tuple[list[PermissiveRepoProseDoc], dict[str, int]]:
    """Extract, clean, and 1.0-validate compliant `README.md`, `README.mbt.md`, and `docs/*.md`
    prose from a permissive `cpt_cluster` MoonBit repository while strictly enforcing
    `configs/sources.yaml`'s `explicitly_excluded_repos` blocklist and license/cluster boundaries.
    """
    rejections: Counter[str] = Counter()

    # 1. Hard compliance & split-isolation gates (fail closed)
    if license_status != "permissive":
        rejections["non_permissive_license"] += 1
        return [], dict(rejections)
    clean_spdx = spdx_license.strip()
    if (
        not clean_spdx
        or clean_spdx.upper() in ("UNKNOWN", "NONE", "NOASSERTION")
        or "CC-BY-SA" in clean_spdx.upper()
    ):
        rejections["invalid_or_share_alike_spdx"] += 1
        return [], dict(rejections)
    if assigned_cluster and assigned_cluster != "cpt_cluster":
        rejections["non_cpt_cluster"] += 1
        return [], dict(rejections)
    if allowed_stages is not None and "cpt" not in allowed_stages:
        rejections["cpt_not_allowed"] += 1
        return [], dict(rejections)

    eff_excluded: set[str] = set()
    if excluded_urls is not None:
        eff_excluded.update(
            norm for u in excluded_urls if (norm := normalize_github_url(str(u)))
        )
    cfg_path = sources_yaml_path if sources_yaml_path is not None else get_config_path("sources.yaml")
    if cfg_path.is_file():
        _, _, yaml_excluded = load_official_repo_specs(cfg_path)
        eff_excluded.update(yaml_excluded)

    for candidate_ref in (source_repo, repo_url):
        norm_ref = normalize_github_url(candidate_ref)
        if norm_ref and norm_ref in eff_excluded:
            rejections["explicitly_excluded_repo"] += 1
            return [], dict(rejections)

    repo_resolved = repo_dir.resolve()
    if not repo_resolved.is_dir():
        rejections["missing_repo_dir"] += 1
        return [], dict(rejections)

    dirty_norm = {p.replace("\\", "/").lstrip("/") for p in dirty_rels}
    accepted: list[PermissiveRepoProseDoc] = []

    for fpath in sorted(iter_project_files(repo_resolved, suffixes=(".mbt.md", ".md"))):
        try:
            rel_posix = fpath.resolve().relative_to(repo_resolved).as_posix()
        except Exception:
            continue
        if rel_posix in dirty_norm:
            rejections["contaminated_rel_path"] += 1
            continue
        if not _is_eligible_repo_prose_rel_path(rel_posix):
            continue
        try:
            if fpath.stat().st_size > max_file_bytes:
                rejections["oversized_markdown_file"] += 1
                continue
            raw_md = read_text_bom_safe(fpath)
        except OSError:
            rejections["read_error"] += 1
            continue

        cleaned_md = clean_repo_markdown_prose(raw_md)
        non_empty = [ln for ln in cleaned_md.splitlines() if ln.strip()]
        if len(non_empty) < min_non_empty_lines:
            rejections["trivial_or_short_readme"] += 1
            continue

        prose_chars = _count_non_fence_prose_chars(cleaned_md)
        is_literate = rel_posix.lower().endswith(".mbt.md")

        if bridge is not None:
            fence_report = validate_doc_code_fences(
                cleaned_md,
                bridge=bridge,
                sandbox_pool=sandbox_pool,
                doc_id=f"{source_repo}:{rel_posix}",
                cumulative_context=True,
            )
            if not fence_report.passed:
                rejections["failed_moonbit_fence_validation"] += 1
                continue
        else:
            fence_report = DocFenceValidationReport(
                passed=True,
                total_moonbit_fences=len(extract_moonbit_fences(cleaned_md)),
                checked_fences=0,
                passed_fences=0,
                failed_fences=0,
                skipped_nocheck_fences=0,
                fence_results=[],
            )

        if prose_chars < min_prose_chars and not (
            is_literate and fence_report.passed_fences >= 1 and len(cleaned_md.strip()) >= 160
        ):
            rejections["insufficient_prose_density"] += 1
            continue

        doc_type = "literate_mbt_md" if is_literate else "doc_markdown"
        accepted.append(
            PermissiveRepoProseDoc(
                rel_path=rel_posix,
                abs_path=str(fpath.resolve()),
                doc_type=doc_type,
                cleaned_markdown=cleaned_md,
                sha256=sha256_bytes(cleaned_md.encode("utf-8")),
                prose_chars=prose_chars,
                fence_report=fence_report,
            )
        )

    return accepted, dict(rejections)
