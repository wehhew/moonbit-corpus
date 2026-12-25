"""`moonbit-docs` `2024-07-04` dual git-history copyright gate, MyST `{literalinclude}` expander,
and MoonBit 1.0 code-fence validator.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
import textwrap
from typing import Any, Sequence

import yaml

from mbcorpus.ingest.github_repos import get_head_sha, verify_not_shallow
from mbcorpus.io_utils import iter_project_files, read_text_bom_safe, sha256_bytes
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


def validate_doc_code_fences(
    markdown_text: str,
    bridge: MbtCoreBridge,
    *,
    sandbox_pool: SnippetSandboxPool | None = None,
    doc_id: str = "doc",
) -> DocFenceValidationReport:
    """Validate all MoonBit code fences in a `.md` / `.mbt.md` document via `MbtCoreBridge.analyze_source`
    (`has_parse_error == False` and `legacy_bang_call == 0`), plus optional `SnippetSandboxPool`
    Wasm compile verification. Intentional error blocks marked `nocheck` are skipped/quarantined.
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
                if not compile_ok:
                    if chk_res.error_diagnostics:
                        first_err = chk_res.error_diagnostics[0].message.splitlines()[0].strip()
                    else:
                        snippet_err = [ln.strip() for ln in chk_res.raw_output.splitlines() if ln.strip()]
                        first_err = snippet_err[0] if snippet_err else "moon_check_failed"
                    reason = f"compile_error:{first_err or 'moon_check_failed'}"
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
                if not compile_ok:
                    snippet_err = eval_res.stderr.strip().splitlines()
                    first_err = snippet_err[0] if snippet_err else "moon_check_failed"
                    reason = f"compile_error:{first_err}"

        fence_passed = reason is None
        if fence_passed:
            passed_count += 1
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
