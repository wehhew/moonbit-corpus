"""Official GitHub repository synchronization, URL normalization, cross-source deduplication, and shallow-clone guard."""

from __future__ import annotations

import base64
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
import gzip
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import quote, urlparse

import yaml

from mbcorpus.io_utils import read_text_bom_safe, write_jsonl
from mbcorpus.toolchain.win_job import SubprocessResult, run_bounded_subprocess

_GITHUB_SCP_RE = re.compile(
    r"^(?:git\+)?(?:ssh://)?(?:[^@/\s]+@)?(?:www\.)?github\.com[:/]([^/\s]+)/([^/\s#?]+)(?:/.*)?$",
    re.IGNORECASE,
)
_BARE_OWNER_REPO_RE = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)$")
_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")


def _strip_git_suffix(segment: str) -> str:
    s = segment.strip().rstrip("/")
    if s.lower().endswith(".git"):
        s = s[:-4]
    return s.rstrip("/")


def normalize_github_url(url: str) -> str:
    """Normalize a GitHub repository URL or `<owner>/<repo>` slug into canonical
    lowercase `https://github.com/<owner>/<repo>` (stripping `.git` and trailing `/`).

    This enables deterministic deduplication between `configs/sources.yaml` official
    repositories and upstream `repository` URLs already ingested via `mooncakes.io`.
    """
    if not url:
        return ""
    raw = url.strip()
    if not raw:
        return ""

    # Strip query string and URL fragment first
    raw = raw.split("#", 1)[0].split("?", 1)[0].strip()
    if raw.lower().startswith("git+"):
        raw = raw[4:]
    raw = raw.rstrip("/")
    if not raw:
        return ""

    # Handle git@github.com:owner/repo(.git) or ssh://git@github.com/owner/repo
    if "://" not in raw:
        m_scp = _GITHUB_SCP_RE.match(raw)
        if m_scp:
            owner = m_scp.group(1).strip().lower()
            repo = _strip_git_suffix(m_scp.group(2)).lower()
            if owner and repo:
                return f"https://github.com/{owner}/{repo}"

        if raw.lower().startswith(("github.com/", "www.github.com/")):
            parts = [p for p in raw.split("/") if p]
            if len(parts) >= 3:
                owner = parts[1].lower()
                repo = _strip_git_suffix(parts[2]).lower()
                if owner and repo:
                    return f"https://github.com/{owner}/{repo}"
            return ""

        m_bare = _BARE_OWNER_REPO_RE.match(raw)
        if m_bare:
            owner = m_bare.group(1).lower()
            repo = _strip_git_suffix(m_bare.group(2)).lower()
            if owner and repo:
                return f"https://github.com/{owner}/{repo}"
        return raw.lower()

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    path_parts = [p for p in parsed.path.split("/") if p]
    if host == "github.com":
        if len(path_parts) < 2:
            return ""
        owner = path_parts[0].lower()
        repo = _strip_git_suffix(path_parts[1]).lower()
        if not owner or not repo:
            return ""
        return f"https://github.com/{owner}/{repo}"

    if not host:
        return ""
    cleaned_parts = [p.lower() for p in path_parts]
    if cleaned_parts:
        cleaned_parts[-1] = _strip_git_suffix(cleaned_parts[-1]).lower()
    cleaned_path = "/".join(p for p in cleaned_parts if p)
    scheme = "https" if parsed.scheme.lower() in ("http", "https", "git", "ssh") else parsed.scheme.lower()
    return f"{scheme}://{host}/{cleaned_path}".rstrip("/")


@dataclass(frozen=True)
class OfficialRepoSpec:
    repo: str
    url: str
    normalized_url: str
    spdx: str
    stage_lock: str
    is_docs: bool = False
    require_full_clone: bool = True
    prose_cc_by_sa_cutoff_utc: str | None = None
    apache2_code_dirs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SyncedRepoRecord:
    repo: str
    url: str
    normalized_url: str
    local_dir: str
    head_sha: str
    spdx: str
    stage_lock: str
    is_docs: bool
    is_shallow: bool
    skipped_duplicate: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _system_proxy_git_flags() -> list[str]:
    """Inherit OS system HTTP(S) proxy on Windows/macOS when `HTTP_PROXY`/`HTTPS_PROXY` are unset."""
    import os
    import urllib.request

    if any(os.environ.get(k) for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY")):
        return []
    proxies = urllib.request.getproxies()
    http_p = (proxies.get("http") or "").strip()
    https_p = (proxies.get("https") or http_p).strip()
    flags: list[str] = []
    if http_p:
        flags.extend(["-c", f"http.proxy={http_p}"])
    if https_p:
        flags.extend(["-c", f"https.proxy={https_p}"])
    return flags


def _run_git(
    repo_dir: Path | None,
    git_args: Sequence[str],
    *,
    timeout_sec: float = 120.0,
    memory_limit_mb: int = 2048,
) -> SubprocessResult:
    cmd = ["git"]
    if git_args and git_args[0] in ("clone", "fetch", "pull", "ls-remote"):
        cmd.extend(_system_proxy_git_flags())
    if repo_dir is not None:
        cmd.extend(["-C", str(repo_dir)])
    cmd.extend(git_args)
    return run_bounded_subprocess(
        cmd,
        timeout_sec=timeout_sec,
        memory_limit_mb=memory_limit_mb,
    )


def _has_shallow_marker(repo_dir: Path) -> bool:
    dot_git = repo_dir / ".git"
    if (dot_git / "shallow").exists():
        return True
    res_gitdir = _run_git(repo_dir, ["rev-parse", "--git-dir"], timeout_sec=15.0)
    if res_gitdir.returncode == 0:
        git_dir_raw = res_gitdir.stdout.strip()
        if git_dir_raw:
            git_dir = Path(git_dir_raw)
            if not git_dir.is_absolute():
                git_dir = (repo_dir / git_dir).resolve()
            if (git_dir / "shallow").exists():
                return True
    return False


def verify_not_shallow(repo_dir: Path, auto_unshallow: bool = False) -> None:
    """Ensure `repo_dir` is a full (non-shallow) Git repository.

    Raises `RuntimeError` if `.git/shallow` exists or `git rev-parse --is-shallow-repository`
    returns `"true"`, unless `auto_unshallow=True` succeeds in fetching full history.
    Mandatory before running copyright `git log --follow` / `git blame` audits on `moonbit-docs`.
    """
    repo_resolved = repo_dir.resolve()
    if not repo_resolved.exists():
        raise RuntimeError(f"Repository directory does not exist: {repo_resolved}")

    shallow_file_present = _has_shallow_marker(repo_resolved)
    rev_res = _run_git(repo_resolved, ["rev-parse", "--is-shallow-repository"], timeout_sec=15.0)
    if not shallow_file_present and rev_res.returncode != 0:
        raise RuntimeError(
            f"Directory is not a valid git repository ({repo_resolved}): {rev_res.stderr.strip()}"
        )

    is_shallow = shallow_file_present or (rev_res.stdout.strip().lower() == "true")
    if not is_shallow:
        return

    if not auto_unshallow:
        raise RuntimeError(
            f"Shallow git clone detected at {repo_resolved}; full commit history is mandatory "
            "for line-level copyright blame verification."
        )

    unshallow_res = _run_git(
        repo_resolved,
        ["fetch", "--unshallow", "--tags"],
        timeout_sec=600.0,
    )
    still_shallow_marker = _has_shallow_marker(repo_resolved)
    recheck_res = _run_git(repo_resolved, ["rev-parse", "--is-shallow-repository"], timeout_sec=15.0)
    still_shallow = (
        unshallow_res.returncode != 0
        or recheck_res.returncode != 0
        or still_shallow_marker
        or recheck_res.stdout.strip().lower() == "true"
    )
    if still_shallow:
        raise RuntimeError(
            f"Failed to unshallow git repository at {repo_resolved} "
            f"(rc={unshallow_res.returncode}): {unshallow_res.stderr.strip()}"
        )


def get_head_sha(repo_dir: Path) -> str:
    """Return the exact 40-character lowercase `HEAD` commit SHA of `repo_dir`."""
    res = _run_git(repo_dir.resolve(), ["rev-parse", "--verify", "HEAD"], timeout_sec=15.0)
    sha = res.stdout.strip().lower()
    if res.returncode != 0 or not _SHA40_RE.match(sha):
        raise RuntimeError(
            f"Failed to resolve HEAD commit SHA in {repo_dir} (rc={res.returncode}): {res.stderr.strip()}"
        )
    return sha


def load_official_repo_specs(
    sources_yaml_path: Path,
) -> tuple[list[OfficialRepoSpec], OfficialRepoSpec | None, set[str]]:
    """Parse `official_permissive_repos`, `official_docs`, and normalized `explicitly_excluded_repos`
    from `configs/sources.yaml`.
    """
    cfg = yaml.safe_load(read_text_bom_safe(sources_yaml_path)) or {}

    excluded_urls: set[str] = set()
    for item in cfg.get("explicitly_excluded_repos", []) or []:
        repo_slug = str(item.get("repo", "")).strip()
        if repo_slug:
            excluded_urls.add(normalize_github_url(repo_slug))
        raw_url = str(item.get("url", "")).strip()
        if raw_url:
            excluded_urls.add(normalize_github_url(raw_url))

    permissive_specs: list[OfficialRepoSpec] = []
    for entry in cfg.get("official_permissive_repos", []) or []:
        repo = str(entry["repo"]).strip()
        url = str(entry["url"]).strip()
        norm = normalize_github_url(url) or normalize_github_url(repo)
        if norm in excluded_urls:
            raise ValueError(f"Repository {repo!r} ({norm}) is listed in explicitly_excluded_repos")
        permissive_specs.append(
            OfficialRepoSpec(
                repo=repo,
                url=url,
                normalized_url=norm,
                spdx=str(entry.get("spdx", "Apache-2.0")).strip(),
                stage_lock=str(entry.get("stage_lock", "auto")).strip(),
                is_docs=False,
                require_full_clone=bool(entry.get("require_full_clone", False)),
            )
        )

    docs_cfg = cfg.get("official_docs")
    docs_spec: OfficialRepoSpec | None = None
    if isinstance(docs_cfg, dict) and docs_cfg.get("repo") and docs_cfg.get("url"):
        docs_repo = str(docs_cfg["repo"]).strip()
        docs_url = str(docs_cfg["url"]).strip()
        docs_norm = normalize_github_url(docs_url) or normalize_github_url(docs_repo)
        if docs_norm in excluded_urls:
            raise ValueError(f"Docs repository {docs_repo!r} ({docs_norm}) is in explicitly_excluded_repos")
        docs_spec = OfficialRepoSpec(
            repo=docs_repo,
            url=docs_url,
            normalized_url=docs_norm,
            spdx="CC-BY-SA-4.0 AND Apache-2.0",
            stage_lock="cpt_docs",
            is_docs=True,
            require_full_clone=bool(docs_cfg.get("require_full_clone", True)),
            prose_cc_by_sa_cutoff_utc=str(
                docs_cfg.get("prose_cc_by_sa_cutoff_utc", "2024-07-04T00:00:00Z")
            ),
            apache2_code_dirs=tuple(str(d) for d in (docs_cfg.get("apache2_code_dirs") or [])),
        )

    return permissive_specs, docs_spec, excluded_urls


def deduplicate_official_repos(
    specs: Sequence[OfficialRepoSpec],
    already_ingested_urls: Iterable[str],
) -> tuple[list[OfficialRepoSpec], list[OfficialRepoSpec]]:
    """Partition `specs` into `(repos_to_sync, skipped_duplicates)` against repositories
    already ingested from `mooncakes.io` (matched via `normalize_github_url`).
    """
    ingested_norm = {
        norm for u in already_ingested_urls if (norm := normalize_github_url(u))
    }
    to_sync: list[OfficialRepoSpec] = []
    duplicates: list[OfficialRepoSpec] = []
    for spec in specs:
        if not spec.is_docs and spec.normalized_url in ingested_norm:
            duplicates.append(spec)
        else:
            to_sync.append(spec)
    return to_sync, duplicates


def clone_or_update_repo(
    url: str,
    dest_dir: Path,
    *,
    require_full_clone: bool = True,
    fetch_updates: bool = True,
    timeout_sec: float = 600.0,
) -> str:
    """Clone `url` into `dest_dir` (or update if already cloned) and return exact `HEAD` SHA.

    Disables POSIX symlink creation (`core.symlinks=false`) and CRLF conversion (`core.autocrlf=false`)
    for deterministic cross-platform extraction on Windows.
    """
    dest_resolved = dest_dir.resolve()
    git_marker = dest_resolved / ".git"

    if git_marker.exists():
        if require_full_clone:
            verify_not_shallow(dest_resolved, auto_unshallow=True)
        if fetch_updates:
            rem_res = _run_git(dest_resolved, ["remote"], timeout_sec=15.0)
            remotes = {r.strip() for r in rem_res.stdout.splitlines() if r.strip()}
            if "origin" in remotes:
                fetch_res = _run_git(
                    dest_resolved,
                    ["fetch", "origin", "--tags", "--prune"],
                    timeout_sec=timeout_sec,
                )
                if fetch_res.returncode != 0:
                    raise RuntimeError(
                        f"git fetch failed for {dest_resolved} (rc={fetch_res.returncode}): "
                        f"{fetch_res.stderr.strip()}"
                    )
                _run_git(dest_resolved, ["merge", "--ff-only", "@{u}"], timeout_sec=120.0)
        if require_full_clone:
            verify_not_shallow(dest_resolved, auto_unshallow=False)
        return get_head_sha(dest_resolved)

    dest_resolved.parent.mkdir(parents=True, exist_ok=True)
    is_remote_http_or_ssh = url.strip().lower().startswith(("http://", "https://", "git://", "ssh://"))
    clone_args = [
        "clone",
        "-c",
        "core.symlinks=false",
        "-c",
        "core.autocrlf=false",
    ]
    if require_full_clone:
        clone_args.append("--no-single-branch")
    else:
        clone_args.append("--single-branch")
        if is_remote_http_or_ssh:
            clone_args.extend(["--depth", "1"])
    clone_args.extend([url, str(dest_resolved)])
    clone_res = _run_git(None, clone_args, timeout_sec=timeout_sec)
    if clone_res.returncode != 0:
        raise RuntimeError(
            f"git clone failed for {url!r} -> {dest_resolved} (rc={clone_res.returncode}): "
            f"{clone_res.stderr.strip()}"
        )

    if require_full_clone:
        verify_not_shallow(dest_resolved, auto_unshallow=True)
    return get_head_sha(dest_resolved)


def _repo_local_subdir_name(repo_slug: str) -> str:
    cleaned = repo_slug.strip().strip("/").replace("\\", "/")
    return cleaned.replace("/", "__")


def sync_official_repos(
    sources_yaml_path: Path,
    dest_root: Path,
    *,
    already_ingested_urls: Iterable[str] | None = None,
    include_permissive: bool = True,
    include_docs: bool = True,
    fetch_updates: bool = True,
    manifest_out: Path | None = None,
    timeout_sec: float = 600.0,
) -> list[SyncedRepoRecord]:
    """Synchronize official permissive repositories and `moonbit-docs` configured in
    `configs/sources.yaml`, deduplicating against `already_ingested_urls` and recording exact HEAD SHAs.
    """
    permissive_specs, docs_spec, _ = load_official_repo_specs(sources_yaml_path)
    dest_root_resolved = dest_root.resolve()
    dest_root_resolved.mkdir(parents=True, exist_ok=True)

    records: list[SyncedRepoRecord] = []

    if include_permissive:
        to_sync, duplicates = deduplicate_official_repos(
            permissive_specs,
            already_ingested_urls or (),
        )
        dup_set = {d.normalized_url for d in duplicates}
        for spec in permissive_specs:
            repo_dir = dest_root_resolved / _repo_local_subdir_name(spec.repo)
            if spec.normalized_url in dup_set:
                records.append(
                    SyncedRepoRecord(
                        repo=spec.repo,
                        url=spec.url,
                        normalized_url=spec.normalized_url,
                        local_dir=str(repo_dir),
                        head_sha="",
                        spdx=spec.spdx,
                        stage_lock=spec.stage_lock,
                        is_docs=False,
                        is_shallow=False,
                        skipped_duplicate=True,
                    )
                )
                continue

            head_sha = clone_or_update_repo(
                spec.url,
                repo_dir,
                require_full_clone=spec.require_full_clone,
                fetch_updates=fetch_updates,
                timeout_sec=timeout_sec,
            )
            is_shallow = _has_shallow_marker(repo_dir)
            records.append(
                SyncedRepoRecord(
                    repo=spec.repo,
                    url=spec.url,
                    normalized_url=spec.normalized_url,
                    local_dir=str(repo_dir),
                    head_sha=head_sha,
                    spdx=spec.spdx,
                    stage_lock=spec.stage_lock,
                    is_docs=False,
                    is_shallow=is_shallow,
                    skipped_duplicate=False,
                )
            )

    if include_docs and docs_spec is not None:
        docs_dir = dest_root_resolved / _repo_local_subdir_name(docs_spec.repo)
        # moonbit-docs MUST always be a full clone so git blame & --follow are 100% accurate
        head_sha = clone_or_update_repo(
            docs_spec.url,
            docs_dir,
            require_full_clone=True,
            fetch_updates=fetch_updates,
            timeout_sec=timeout_sec,
        )
        verify_not_shallow(docs_dir, auto_unshallow=False)
        records.append(
            SyncedRepoRecord(
                repo=docs_spec.repo,
                url=docs_spec.url,
                normalized_url=docs_spec.normalized_url,
                local_dir=str(docs_dir),
                head_sha=head_sha,
                spdx=docs_spec.spdx,
                stage_lock=docs_spec.stage_lock,
                is_docs=True,
                is_shallow=False,
                skipped_duplicate=False,
            )
        )

    if manifest_out is not None:
        write_jsonl(manifest_out, (r.to_dict() for r in records))

    return records


PERMISSIVE_GITHUB_SPDX: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "0BSD",
        "Unlicense",
        "CC0-1.0",
        "MIT-0",
        "Zlib",
        "BSL-1.0",
        "MulanPSL-2.0",
    }
)

GhApiRunner = Callable[[str, bool], Any]


def _default_gh_api_runner(endpoint: str, paginate: bool = False) -> Any:
    """Invoke `gh api` to query GitHub REST/Search endpoints using authenticated CLI credentials."""
    cmd = ["gh", "api"]
    if paginate:
        cmd.extend(["--paginate", "--slurp"])
    cmd.append(endpoint)
    last_err = ""
    for attempt in range(3):
        res = run_bounded_subprocess(
            cmd,
            timeout_sec=120.0,
            max_output_bytes=16 * 1024 * 1024,
            scrub_sensitive_env=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            parsed = json.loads(res.stdout)
            if paginate and isinstance(parsed, list):
                flattened: list[Any] = []
                for page in parsed:
                    if isinstance(page, list):
                        flattened.extend(page)
                    elif isinstance(page, dict):
                        flattened.append(page)
                return flattened
            return parsed
        last_err = f"rc={res.returncode}: {res.stderr.strip()}"
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"gh api failed for {endpoint!r} ({last_err})")


def _spec_from_github_repo_payload(
    item: Mapping[str, Any],
    *,
    allowed_spdx: frozenset[str],
    excluded_norm: set[str],
    seen_norm: set[str],
    min_stars: int = 0,
    stage_lock: str = "auto",
) -> OfficialRepoSpec | None:
    if not isinstance(item, Mapping):
        return None
    if item.get("archived") or item.get("fork") or item.get("disabled") or item.get("private"):
        return None
    if int(item.get("stargazers_count") or 0) < min_stars:
        return None
    full_name = str(item.get("full_name") or "").strip()
    if not full_name or "/" not in full_name:
        return None
    lic_obj = item.get("license")
    spdx = str(lic_obj.get("spdx_id") or "").strip() if isinstance(lic_obj, Mapping) else ""
    if spdx not in allowed_spdx:
        return None
    clone_url = str(item.get("clone_url") or f"https://github.com/{full_name}.git").strip()
    norm = normalize_github_url(clone_url) or normalize_github_url(full_name)
    if not norm or norm in excluded_norm or norm in seen_norm:
        return None
    seen_norm.add(norm)
    return OfficialRepoSpec(
        repo=full_name,
        url=clone_url,
        normalized_url=norm,
        spdx=spdx,
        stage_lock=stage_lock,
        is_docs=False,
        require_full_clone=False,
    )


def discover_org_permissive_repos(
    orgs: Sequence[str] = ("moonbitlang", "moonbit-community"),
    *,
    excluded_urls: Iterable[str] = (),
    already_ingested_urls: Iterable[str] = (),
    allowed_spdx: frozenset[str] = PERMISSIVE_GITHUB_SPDX,
    gh_runner: GhApiRunner | None = None,
) -> list[OfficialRepoSpec]:
    """Enumerate active, non-fork permissive repositories from official/community GitHub orgs.

    Automatically filters out archived/forked repos, non-permissive licenses, `excluded_urls`
    (such as `explicitly_excluded_repos` and `SWE-AGI` holdout repos), and any repository URL
    already ingested from `configs/sources.yaml` or `mooncakes.io`.
    """
    runner = gh_runner or _default_gh_api_runner
    excluded_norm = {
        norm for u in excluded_urls if (norm := normalize_github_url(u))
    }
    seen_norm = {
        norm for u in already_ingested_urls if (norm := normalize_github_url(u))
    }
    discovered: list[OfficialRepoSpec] = []
    for org in orgs:
        org_slug = org.strip()
        if not org_slug:
            continue
        payload = runner(f"orgs/{org_slug}/repos?type=public&per_page=100", True)
        if not isinstance(payload, list):
            continue
        for item in payload:
            spec = _spec_from_github_repo_payload(
                item,
                allowed_spdx=allowed_spdx,
                excluded_norm=excluded_norm,
                seen_norm=seen_norm,
                stage_lock="auto",
            )
            if spec is not None:
                discovered.append(spec)
    return discovered


def discover_community_github_repos(
    *,
    max_repos: int = 500,
    min_stars: int = 0,
    excluded_urls: Iterable[str] = (),
    already_ingested_urls: Iterable[str] = (),
    allowed_spdx: frozenset[str] = PERMISSIVE_GITHUB_SPDX,
    max_pages: int = 10,
    gh_runner: GhApiRunner | None = None,
) -> list[OfficialRepoSpec]:
    """Search GitHub for active, non-fork permissive MoonBit repositories not yet in `mooncakes.io`.

    Paginates `search/repositories?q=language:MoonBit+fork:false+archived:false&sort=stars&order=desc`
    up to `max_pages` (GitHub caps Search API at 1,000 results per query) and deduplicates via
    `normalize_github_url`. All discovered repositories still undergo physical `LICENSE` verification
    and holdout decontamination downstream.
    """
    if max_repos <= 0 or max_pages <= 0:
        return []
    runner = gh_runner or _default_gh_api_runner
    excluded_norm = {
        norm for u in excluded_urls if (norm := normalize_github_url(u))
    }
    seen_norm = {
        norm for u in already_ingested_urls if (norm := normalize_github_url(u))
    }
    discovered: list[OfficialRepoSpec] = []
    clamped_pages = min(max_pages, 10)
    for page in range(1, clamped_pages + 1):
        if len(discovered) >= max_repos:
            break
        endpoint = (
            "search/repositories"
            f"?q=language:MoonBit+fork:false+archived:false&sort=stars&order=desc&per_page=100&page={page}"
        )
        try:
            payload = runner(endpoint, False)
        except Exception:
            if discovered:
                break
            raise
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list) or not items:
            break
        for item in items:
            if len(discovered) >= max_repos:
                break
            spec = _spec_from_github_repo_payload(
                item,
                allowed_spdx=allowed_spdx,
                excluded_norm=excluded_norm,
                seen_norm=seen_norm,
                min_stars=min_stars,
                stage_lock="auto",
            )
            if spec is not None:
                discovered.append(spec)
        if len(items) < 100:
            break
    return discovered


DEFAULT_HOLDOUT_REPO_PATTERNS: tuple[str, ...] = (
    "(?i)humaneval",
    "(?i)mbpp",
    "(?i)mceval",
    "(?i)swe-agi",
    "(?i)leetcode",
)

DEFAULT_DEEP_DISCOVERY_ORGS: tuple[str, ...] = (
    "moonbitlang",
    "moonbit-community",
)

DEFAULT_CODE_SEARCH_QUERIES: tuple[str, ...] = (
    "filename:moon.mod",
    "filename:moon.pkg",
    "filename:moon.mod.json",
    "filename:moon.pkg.json",
)

# File-size byte buckets used when a GitHub Code Search query approaches the 1,000-result cap
# (e.g., `filename:moon.mod` has 5,600+ files across GitHub). Dense buckets subdivide recursively.
DEFAULT_CODE_SEARCH_SIZE_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 120),
    (121, 220),
    (221, 350),
    (351, 600),
    (601, 1200),
    (1201, 4096),
    (4097, 65536),
    (65537, 10_000_000),
)

DEFAULT_AWESOME_REPOS: tuple[str, ...] = (
    "moonbitlang/awesome-moonbit",
)

_UNVERIFIED_LICENSE_SPDX: frozenset[str] = frozenset({"", "NONE", "NOASSERTION"})

_NON_REPO_GITHUB_OWNERS: frozenset[str] = frozenset(
    {
        "about",
        "apps",
        "collections",
        "enterprise",
        "events",
        "explore",
        "features",
        "issues",
        "login",
        "marketplace",
        "notifications",
        "organizations",
        "orgs",
        "pricing",
        "pulls",
        "search",
        "security",
        "settings",
        "signup",
        "site",
        "sponsors",
        "stars",
        "topics",
        "trending",
        "users",
    }
)

_MARKDOWN_GITHUB_REPO_RE = re.compile(
    r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GhApiResponse:
    """Structured GitHub REST/Search API response carrying HTTP status and rate-limit headers."""

    status_code: int
    headers: dict[str, str]
    payload: Any


@dataclass(frozen=True)
class DeepDiscoveryResult:
    """Result bundle returned by `discover_community_github_repos_deep`."""

    permissive_repos: list[OfficialRepoSpec] = field(default_factory=list)
    needs_physical_license_check: list[OfficialRepoSpec] = field(default_factory=list)
    channel_counts: dict[str, int] = field(default_factory=dict)
    skipped_counts: dict[str, int] = field(default_factory=dict)
    queries_executed: int = 0
    subdivided_windows: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "permissive_repos": [asdict(s) for s in self.permissive_repos],
            "needs_physical_license_check": [asdict(s) for s in self.needs_physical_license_check],
            "channel_counts": dict(self.channel_counts),
            "skipped_counts": dict(self.skipped_counts),
            "queries_executed": self.queries_executed,
            "subdivided_windows": self.subdivided_windows,
            "errors": list(self.errors),
        }


def load_holdout_block_patterns(holdout_yaml_path: Path | None = None) -> tuple[str, ...]:
    """Load `decontamination.repo_name_block_patterns` from `configs/holdout_benchmarks.yaml`."""
    if holdout_yaml_path is None or not holdout_yaml_path.is_file():
        return DEFAULT_HOLDOUT_REPO_PATTERNS
    cfg = yaml.safe_load(read_text_bom_safe(holdout_yaml_path)) or {}
    decontam = cfg.get("decontamination")
    if isinstance(decontam, Mapping):
        raw_pats = decontam.get("repo_name_block_patterns")
        if isinstance(raw_pats, list):
            pats = tuple(str(p).strip() for p in raw_pats if str(p).strip())
            if pats:
                return pats
    return DEFAULT_HOLDOUT_REPO_PATTERNS


def load_dedup_index_urls(dedup_index_path: Path) -> tuple[set[str], set[str]]:
    """Read `(ingested_repo_urls, excluded_repo_urls)` from a `PrecheckIndex` `.json` or `.json.gz`."""
    src = Path(dedup_index_path)
    if not src.is_file():
        raise FileNotFoundError(f"Dedup index file not found: {src}")
    if src.suffix.lower() == ".gz":
        with gzip.open(src, "rb") as fh:
            raw = json.loads(fh.read().decode("utf-8"))
    else:
        raw = json.loads(read_text_bom_safe(src))

    ingested: set[str] = set()
    for field_name in ("ingested_repo_urls", "rl_repo_urls"):
        for u in raw.get(field_name) or []:
            norm = normalize_github_url(str(u))
            if norm:
                ingested.add(norm)

    excluded: set[str] = set()
    raw_excl = raw.get("excluded_repo_urls")
    if isinstance(raw_excl, Mapping):
        for u in raw_excl.keys():
            norm = normalize_github_url(str(u))
            if norm:
                excluded.add(norm)
    elif isinstance(raw_excl, list):
        for u in raw_excl:
            norm = normalize_github_url(str(u))
            if norm:
                excluded.add(norm)

    return ingested, excluded


def extract_github_repos_from_markdown(markdown_text: str) -> list[str]:
    """Extract unique `<owner>/<repo>` GitHub slugs referenced in Markdown text."""
    seen: set[str] = set()
    slugs: list[str] = []
    for match in _MARKDOWN_GITHUB_REPO_RE.finditer(markdown_text or ""):
        owner = match.group(1).strip()
        repo_raw = match.group(2).strip().rstrip(".,;:!?)'\"]}")
        repo = _strip_git_suffix(repo_raw)
        if not owner or not repo or owner in {".", ".."} or repo in {".", ".."}:
            continue
        if owner.lower() in _NON_REPO_GITHUB_OWNERS:
            continue
        if repo.lower() in {"issues", "pulls", "releases", "wiki", "actions", "blob", "tree"}:
            continue
        slug = f"{owner}/{repo}"
        norm = normalize_github_url(slug)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        slugs.append(slug)
    return slugs


def _add_months_first_day(d: date, months: int) -> date:
    zero_based = (d.year * 12 + (d.month - 1)) + months
    year, month_idx = divmod(zero_based, 12)
    return date(year, month_idx + 1, 1)


def generate_created_date_windows(
    start_date: date = date(2023, 1, 1),
    end_date: date | None = None,
    *,
    window_months: int = 3,
) -> list[tuple[date, date]]:
    """Build contiguous, non-overlapping inclusive `(start, end)` date windows for `created:` queries."""
    if window_months < 1:
        raise ValueError(f"window_months must be >= 1, got {window_months}")
    resolved_end = end_date or date.today()
    if start_date > resolved_end:
        return []
    windows: list[tuple[date, date]] = []
    cur = start_date
    while cur <= resolved_end:
        next_start = _add_months_first_day(cur, window_months)
        win_end = min(resolved_end, next_start - timedelta(days=1))
        windows.append((cur, win_end))
        cur = win_end + timedelta(days=1)
    return windows


def _parse_gh_api_http_response(raw_text: str) -> GhApiResponse:
    """Parse stdout from `gh api -i` (status line + HTTP headers + JSON body)."""
    text = raw_text.lstrip("\ufeff")
    status_code = 200
    headers: dict[str, str] = {}

    while text.startswith("HTTP/"):
        sep_idx = text.find("\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = text.find("\n\n")
            sep_len = 2
        if sep_idx == -1:
            header_block = text
            text = ""
        else:
            header_block = text[:sep_idx]
            text = text[sep_idx + sep_len :]

        lines = header_block.splitlines()
        if lines:
            parts = lines[0].strip().split()
            if len(parts) >= 2 and parts[1].isdigit():
                status_code = int(parts[1])
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

    body = text.strip()
    payload: Any = None
    if body:
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = body
    return GhApiResponse(status_code=status_code, headers=headers, payload=payload)


def _default_gh_api_with_headers(endpoint: str, paginate: bool = False) -> GhApiResponse:
    """Invoke `gh api` returning HTTP status + rate-limit headers for polite backoff."""
    if paginate:
        payload = _default_gh_api_runner(endpoint, True)
        return GhApiResponse(status_code=200, headers={}, payload=payload)

    res = run_bounded_subprocess(
        ["gh", "api", "-i", endpoint],
        timeout_sec=120.0,
        max_output_bytes=16 * 1024 * 1024,
        scrub_sensitive_env=False,
    )
    if res.stdout.strip().startswith("HTTP/"):
        parsed = _parse_gh_api_http_response(res.stdout)
        if res.returncode == 0 or parsed.status_code >= 400:
            return parsed
    if res.returncode == 0 and res.stdout.strip():
        return GhApiResponse(status_code=200, headers={}, payload=json.loads(res.stdout))

    err_msg = (res.stderr or res.stdout).strip()
    status_guess = 404 if "HTTP 404" in err_msg else (403 if "HTTP 403" in err_msg else (429 if "HTTP 429" in err_msg else 500))
    return GhApiResponse(status_code=status_guess, headers={}, payload={"message": err_msg})


def _is_rate_limit_signal(status_code: int, headers: Mapping[str, str], text: str) -> bool:
    if status_code == 429:
        return True
    low = text.lower()
    if status_code == 403 and (
        headers.get("x-ratelimit-remaining") == "0"
        or "retry-after" in headers
        or "rate limit" in low
        or "secondary rate" in low
        or "abuse detection" in low
    ):
        return True
    return "rate limit" in low or "retry-after" in low or "http 429" in low


def _compute_rate_limit_wait(
    headers: Mapping[str, str],
    *,
    attempt: int,
    now_epoch: float,
    max_wait_sec: float,
) -> float:
    retry_after = headers.get("retry-after")
    if retry_after:
        try:
            return min(max_wait_sec, max(1.0, float(retry_after) + 1.0))
        except ValueError:
            pass
    reset_raw = headers.get("x-ratelimit-reset")
    if reset_raw:
        try:
            delta = float(reset_raw) - now_epoch + 2.0
            if delta > 0:
                return min(max_wait_sec, max(1.0, delta))
        except ValueError:
            pass
    return min(max_wait_sec, 2.0 * (2**attempt))


def _matches_holdout_patterns(
    texts: Sequence[str],
    compiled_patterns: Sequence[re.Pattern[str]],
) -> bool:
    for text in texts:
        if not text:
            continue
        for pat in compiled_patterns:
            if pat.search(text):
                return True
    return False


def _encode_search_query(query: str) -> str:
    return quote(query.strip(), safe=":+.,-/").replace("%20", "+")


def discover_community_github_repos_deep(
    *,
    start_date: date = date(2023, 1, 1),
    end_date: date | None = None,
    window_months: int = 3,
    subdivide_threshold: int = 900,
    max_pages_per_window: int = 10,
    max_repos: int | None = None,
    min_stars: int = 0,
    orgs: Sequence[str] = DEFAULT_DEEP_DISCOVERY_ORGS,
    include_language_search: bool = True,
    include_topic_and_keyword_search: bool = True,
    include_code_search: bool = True,
    code_search_queries: Sequence[str] = DEFAULT_CODE_SEARCH_QUERIES,
    code_search_max_pages: int = 10,
    code_search_size_buckets: Sequence[tuple[int, int]] = DEFAULT_CODE_SEARCH_SIZE_BUCKETS,
    code_search_subdivide_threshold: int | None = None,
    include_awesome_repos: bool = True,
    awesome_repos: Sequence[str] = DEFAULT_AWESOME_REPOS,
    include_unverified_license: bool = True,
    verify_moon_mod_for_unverified: bool = True,
    excluded_urls: Iterable[str] = (),
    already_ingested_urls: Iterable[str] = (),
    dedup_index_path: Path | None = None,
    sources_yaml_path: Path | None = None,
    holdout_yaml_path: Path | None = None,
    holdout_block_patterns: Sequence[str] | None = None,
    allowed_spdx: frozenset[str] = PERMISSIVE_GITHUB_SPDX,
    max_retries: int = 4,
    max_rate_limit_wait_sec: float = 75.0,
    code_search_interval_sec: float = 0.0,
    gh_runner: GhApiRunner | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    now_fn: Callable[[], float] = time.time,
) -> DeepDiscoveryResult:
    """Multi-channel, time-windowed GitHub discovery for MoonBit repositories beyond the 1,000-result cap.

    Combines:
      1. Time-windowed `language:MoonBit fork:false archived:false created:YYYY-MM-DD..YYYY-MM-DD`
         with automatic binary subdivision whenever a window approaches GitHub's 1,000-result limit.
      2. Topic & keyword searches (`topic:moonbit`, `moonbit in:name,description`), also windowed.
      3. GitHub Code Search (`filename:moon.mod`, `filename:moon.pkg`, `filename:moon.mod.json`,
         `filename:moon.pkg.json`) with automatic `size:` bucketing and binary subdivision to
         break the 1,000-result Code Search cap and capture multi-language MoonBit 1.0 repos.
      4. Curated links extracted from `moonbitlang/awesome-moonbit` README.
      5. Official & community organization enumeration (`moonbitlang`, `moonbit-community`, ...).

    Hard gates enforced before admission:
      - Rejects archived, forked, disabled, and private repositories.
      - Rejects `explicitly_excluded_repos` (from `sources.yaml`, dedup index, and `excluded_urls`).
      - Rejects locked holdout benchmark patterns (`humaneval`, `mbpp`, `mceval`, `swe-agi`, `leetcode`).
      - Pre-deduplicates normalized URLs against `already_ingested_urls` and `dedup_index_path`.
      - Explicit non-permissive/copyleft SPDX IDs are ALWAYS rejected.
      - Active non-fork repos with `license` == `NOASSERTION`/`null` and a `moon.mod` or
        `moon.mod.json` can be routed into `needs_physical_license_check` for strict Stage-1
        physical `LICENSE`/`NOTICE` verification (never silently relaxed into `permissive_repos`).
    """
    if max_repos is not None and max_repos <= 0:
        return DeepDiscoveryResult()

    excluded_norm: set[str] = {
        norm for u in excluded_urls if (norm := normalize_github_url(u))
    }
    seen_norm: set[str] = {
        norm for u in already_ingested_urls if (norm := normalize_github_url(u))
    }

    if sources_yaml_path is not None and sources_yaml_path.is_file():
        _, _, yaml_excluded = load_official_repo_specs(sources_yaml_path)
        excluded_norm.update(yaml_excluded)

    if dedup_index_path is not None:
        idx_ingested, idx_excluded = load_dedup_index_urls(dedup_index_path)
        seen_norm.update(idx_ingested)
        excluded_norm.update(idx_excluded)

    raw_patterns = (
        tuple(holdout_block_patterns)
        if holdout_block_patterns is not None
        else load_holdout_block_patterns(holdout_yaml_path)
    )
    compiled_holdout_patterns = [re.compile(p) for p in raw_patterns if p]

    permissive_repos: list[OfficialRepoSpec] = []
    needs_physical_license_check: list[OfficialRepoSpec] = []
    channel_counts: dict[str, int] = {}
    skipped_counts: dict[str, int] = {}
    errors: list[str] = []
    queries_executed = 0
    subdivided_windows = 0
    code_search_calls = 0
    terminal_rejected_norm: set[str] = set()
    resolved_slug_cache: dict[str, Mapping[str, Any] | None] = {}
    moon_mod_exists_cache: dict[str, bool] = {}

    def _bump_skip(reason: str) -> None:
        skipped_counts[reason] = skipped_counts.get(reason, 0) + 1

    def _capacity_reached() -> bool:
        if max_repos is None:
            return False
        return (len(permissive_repos) + len(needs_physical_license_check)) >= max_repos

    def _call_api(endpoint: str, paginate: bool = False, *, allow_not_found: bool = False) -> Any:
        nonlocal queries_executed
        last_err = ""
        for attempt in range(max(1, max_retries)):
            queries_executed += 1
            try:
                if gh_runner is not None:
                    raw_out = gh_runner(endpoint, paginate)
                    if isinstance(raw_out, GhApiResponse):
                        resp = raw_out
                    else:
                        resp = GhApiResponse(status_code=200, headers={}, payload=raw_out)
                else:
                    resp = _default_gh_api_with_headers(endpoint, paginate)
            except Exception as exc:
                last_err = str(exc)
                if attempt + 1 < max_retries and _is_rate_limit_signal(403, {}, last_err):
                    wait = _compute_rate_limit_wait(
                        {},
                        attempt=attempt,
                        now_epoch=now_fn(),
                        max_wait_sec=max_rate_limit_wait_sec,
                    )
                    sleep_fn(wait)
                    continue
                if attempt + 1 < max_retries:
                    sleep_fn(min(max_rate_limit_wait_sec, 1.5 * (attempt + 1)))
                    continue
                raise

            headers_low = {k.lower(): str(v) for k, v in resp.headers.items()}
            if resp.status_code == 404 and allow_not_found:
                return None

            if 200 <= resp.status_code < 300:
                rem_raw = headers_low.get("x-ratelimit-remaining")
                if rem_raw is not None:
                    try:
                        if int(rem_raw) <= 1:
                            wait = _compute_rate_limit_wait(
                                headers_low,
                                attempt=attempt,
                                now_epoch=now_fn(),
                                max_wait_sec=max_rate_limit_wait_sec,
                            )
                            sleep_fn(wait)
                    except ValueError:
                        pass
                return resp.payload

            payload_text = (
                json.dumps(resp.payload, ensure_ascii=False)
                if isinstance(resp.payload, (dict, list))
                else str(resp.payload or "")
            )
            last_err = f"HTTP {resp.status_code}: {payload_text[:300]}"
            if _is_rate_limit_signal(resp.status_code, headers_low, payload_text) and attempt + 1 < max_retries:
                wait = _compute_rate_limit_wait(
                    headers_low,
                    attempt=attempt,
                    now_epoch=now_fn(),
                    max_wait_sec=max_rate_limit_wait_sec,
                )
                sleep_fn(wait)
                continue
            if resp.status_code >= 500 and attempt + 1 < max_retries:
                sleep_fn(min(max_rate_limit_wait_sec, 1.5 * (attempt + 1)))
                continue
            raise RuntimeError(f"GitHub API request failed for {endpoint!r} ({last_err})")

        raise RuntimeError(f"GitHub API request failed for {endpoint!r} ({last_err})")

    def _has_moon_manifest(full_name: str) -> bool:
        """Check whether `full_name` contains either a MoonBit 1.0 `moon.mod` or legacy `moon.mod.json`."""
        key = full_name.lower()
        if key in moon_mod_exists_cache:
            return moon_mod_exists_cache[key]
        exists = False
        for manifest_name in ("moon.mod", "moon.mod.json"):
            try:
                res = _call_api(
                    f"repos/{full_name}/contents/{manifest_name}",
                    False,
                    allow_not_found=True,
                )
                if isinstance(res, Mapping) and str(res.get("name") or "").lower() == manifest_name:
                    exists = True
                    break
            except Exception:
                continue
        moon_mod_exists_cache[key] = exists
        return exists

    def _admit_repo_payload(
        item: Mapping[str, Any],
        *,
        channel: str,
        known_has_moon_mod: bool = False,
    ) -> None:
        if _capacity_reached():
            return
        if not isinstance(item, Mapping):
            return
        full_name = str(item.get("full_name") or "").strip()
        clone_url = str(item.get("clone_url") or (f"https://github.com/{full_name}.git" if full_name else "")).strip()
        norm = normalize_github_url(clone_url) or normalize_github_url(full_name)
        if item.get("archived") or item.get("fork") or item.get("disabled") or item.get("private"):
            if norm:
                terminal_rejected_norm.add(norm)
            _bump_skip("archived_or_fork_or_private")
            return
        if int(item.get("stargazers_count") or 0) < min_stars:
            if norm:
                terminal_rejected_norm.add(norm)
            _bump_skip("below_min_stars")
            return
        if not full_name or "/" not in full_name or not norm:
            return
        if norm in excluded_norm:
            terminal_rejected_norm.add(norm)
            _bump_skip("explicitly_excluded")
            return
        topics_raw = item.get("topics")
        topic_strs = [str(t) for t in topics_raw] if isinstance(topics_raw, list) else []
        if _matches_holdout_patterns([full_name, norm, *topic_strs], compiled_holdout_patterns):
            terminal_rejected_norm.add(norm)
            _bump_skip("holdout_pattern")
            return
        if norm in seen_norm:
            _bump_skip("already_ingested_or_seen")
            return

        lic_obj = item.get("license")
        spdx = str(lic_obj.get("spdx_id") or "").strip() if isinstance(lic_obj, Mapping) else ""
        if spdx in allowed_spdx:
            seen_norm.add(norm)
            permissive_repos.append(
                OfficialRepoSpec(
                    repo=full_name,
                    url=clone_url,
                    normalized_url=norm,
                    spdx=spdx,
                    stage_lock="auto",
                    is_docs=False,
                    require_full_clone=False,
                )
            )
            channel_counts[channel] = channel_counts.get(channel, 0) + 1
            return

        if spdx in _UNVERIFIED_LICENSE_SPDX:
            if not include_unverified_license:
                _bump_skip("unverified_license_skipped")
                return
            has_manifest = known_has_moon_mod
            if not has_manifest:
                has_manifest = (
                    _has_moon_manifest(full_name)
                    if verify_moon_mod_for_unverified
                    else True
                )
            if not has_manifest:
                _bump_skip("unverified_license_no_moon_mod")
                return
            seen_norm.add(norm)
            needs_physical_license_check.append(
                OfficialRepoSpec(
                    repo=full_name,
                    url=clone_url,
                    normalized_url=norm,
                    spdx="UNVERIFIED",
                    stage_lock="auto",
                    is_docs=False,
                    require_full_clone=False,
                )
            )
            channel_counts[f"{channel}:unverified_license"] = (
                channel_counts.get(f"{channel}:unverified_license", 0) + 1
            )
            return

        terminal_rejected_norm.add(norm)
        _bump_skip("non_permissive_license")

    def _search_repositories_windowed(base_query: str, *, channel: str) -> None:
        nonlocal subdivided_windows
        windows = generate_created_date_windows(
            start_date=start_date,
            end_date=end_date,
            window_months=window_months,
        )
        # Stack processed in chronological order
        stack: list[tuple[date, date]] = list(reversed(windows))
        clamped_pages = min(max(1, max_pages_per_window), 10)

        while stack and not _capacity_reached():
            win_start, win_end = stack.pop()
            full_q = f"{base_query} created:{win_start.isoformat()}..{win_end.isoformat()}"
            encoded_q = _encode_search_query(full_q)
            ep1 = f"search/repositories?q={encoded_q}&sort=updated&order=desc&per_page=100&page=1"
            try:
                p1 = _call_api(ep1, False)
            except Exception as exc:
                errors.append(f"{channel}[{win_start}..{win_end}]: {exc}")
                continue
            if not isinstance(p1, Mapping):
                continue

            total_count = int(p1.get("total_count") or 0)
            span_days = (win_end - win_start).days
            if total_count >= subdivide_threshold and span_days >= 1:
                subdivided_windows += 1
                mid = win_start + timedelta(days=span_days // 2)
                stack.append((mid + timedelta(days=1), win_end))
                stack.append((win_start, mid))
                continue

            items1 = p1.get("items")
            if not isinstance(items1, list) or not items1:
                continue
            for item in items1:
                _admit_repo_payload(item, channel=channel)

            if len(items1) < 100 or total_count <= 100:
                continue

            total_pages = min(clamped_pages, int(math.ceil(total_count / 100.0)))
            for page in range(2, total_pages + 1):
                if _capacity_reached():
                    break
                ep = f"search/repositories?q={encoded_q}&sort=updated&order=desc&per_page=100&page={page}"
                try:
                    payload = _call_api(ep, False)
                except Exception as exc:
                    errors.append(f"{channel}[{win_start}..{win_end}:p{page}]: {exc}")
                    break
                items = payload.get("items") if isinstance(payload, Mapping) else None
                if not isinstance(items, list) or not items:
                    break
                for item in items:
                    _admit_repo_payload(item, channel=channel)
                if len(items) < 100:
                    break

    def _resolve_and_admit_slugs(
        slugs: Sequence[str],
        *,
        channel: str,
        known_has_moon_mod: bool = False,
    ) -> None:
        for slug in slugs:
            if _capacity_reached():
                break
            norm = normalize_github_url(slug)
            if not norm:
                continue
            if norm in excluded_norm:
                _bump_skip("explicitly_excluded")
                continue
            if _matches_holdout_patterns([slug, norm], compiled_holdout_patterns):
                _bump_skip("holdout_pattern")
                continue
            if norm in seen_norm:
                _bump_skip("already_ingested_or_seen")
                continue
            if norm in terminal_rejected_norm:
                _bump_skip("previously_rejected")
                continue

            if norm in resolved_slug_cache:
                repo_meta = resolved_slug_cache[norm]
            else:
                try:
                    raw_meta = _call_api(f"repos/{slug}", False, allow_not_found=True)
                    repo_meta = raw_meta if isinstance(raw_meta, Mapping) else None
                except Exception as exc:
                    errors.append(f"{channel}[repos/{slug}]: {exc}")
                    repo_meta = None
                resolved_slug_cache[norm] = repo_meta

            if repo_meta is not None:
                _admit_repo_payload(
                    repo_meta,
                    channel=channel,
                    known_has_moon_mod=known_has_moon_mod,
                )

    # Channel 1: Official & community org enumeration
    for org in orgs:
        if _capacity_reached():
            break
        org_slug = org.strip()
        if not org_slug:
            continue
        try:
            org_items = _call_api(f"orgs/{org_slug}/repos?type=public&per_page=100", True)
        except Exception as exc:
            errors.append(f"org[{org_slug}]: {exc}")
            continue
        if isinstance(org_items, list):
            for item in org_items:
                _admit_repo_payload(item, channel=f"org:{org_slug}")

    # Channel 2: Time-windowed language:MoonBit search (breaks 1,000-result cap)
    if include_language_search and not _capacity_reached():
        _search_repositories_windowed(
            "language:MoonBit fork:false archived:false",
            channel="language_moonbit",
        )

    # Channel 3: Topic & keyword repo searches (captures multi-language & contest repos)
    if include_topic_and_keyword_search and not _capacity_reached():
        _search_repositories_windowed(
            "topic:moonbit fork:false archived:false",
            channel="topic_moonbit",
        )
        if not _capacity_reached():
            _search_repositories_windowed(
                "moonbit in:name,description fork:false archived:false",
                channel="keyword_moonbit",
            )

    # Channel 4: GitHub Code Search (filename:moon.mod / filename:moon.pkg / moon.mod.json / moon.pkg.json)
    # Uses automatic `size:` bucketing + binary subdivision whenever `total_count >= threshold`
    # to break GitHub Code Search's 1,000-result cap (e.g. 5,600+ `moon.mod` files).
    if include_code_search and not _capacity_reached():
        clamped_code_pages = min(max(1, code_search_max_pages), 10)
        eff_code_subdivide = (
            code_search_subdivide_threshold
            if code_search_subdivide_threshold is not None
            else subdivide_threshold
        )

        def _collect_code_search_items(
            items_list: Sequence[Any],
            candidate_slugs: list[str],
            seen_in_query: set[str],
        ) -> None:
            for item in items_list:
                repo_obj = item.get("repository") if isinstance(item, Mapping) else None
                if not isinstance(repo_obj, Mapping):
                    continue
                if repo_obj.get("fork") or repo_obj.get("private"):
                    _bump_skip("archived_or_fork_or_private")
                    continue
                slug = str(repo_obj.get("full_name") or "").strip()
                norm = normalize_github_url(slug)
                if slug and norm and norm not in seen_in_query:
                    seen_in_query.add(norm)
                    candidate_slugs.append(slug)

        def _fetch_code_search_page(query_str: str, page: int, err_tag: str) -> Mapping[str, Any] | None:
            nonlocal code_search_calls
            if code_search_interval_sec > 0 and code_search_calls > 0:
                sleep_fn(code_search_interval_sec)
            code_search_calls += 1
            ep = f"search/code?q={_encode_search_query(query_str)}&per_page=100&page={page}"
            try:
                payload = _call_api(ep, False)
            except Exception as exc:
                errors.append(f"code_search[{err_tag}:p{page}]: {exc}")
                return None
            return payload if isinstance(payload, Mapping) else None

        def _paginate_code_search_query(
            query_str: str,
            first_payload: Mapping[str, Any],
            err_tag: str,
            candidate_slugs: list[str],
            seen_in_query: set[str],
        ) -> None:
            items1 = first_payload.get("items")
            if not isinstance(items1, list) or not items1:
                return
            _collect_code_search_items(items1, candidate_slugs, seen_in_query)
            total_c = int(first_payload.get("total_count") or len(items1))
            if len(items1) < 100 or total_c <= 100:
                return
            max_p = min(clamped_code_pages, int(math.ceil(total_c / 100.0)))
            for page in range(2, max_p + 1):
                if _capacity_reached():
                    break
                p_next = _fetch_code_search_page(query_str, page, err_tag)
                if p_next is None:
                    break
                items_n = p_next.get("items")
                if not isinstance(items_n, list) or not items_n:
                    break
                _collect_code_search_items(items_n, candidate_slugs, seen_in_query)
                if len(items_n) < 100:
                    break

        for q_raw in code_search_queries:
            if _capacity_reached():
                break
            q_clean = q_raw.strip()
            if not q_clean:
                continue
            candidate_slugs: list[str] = []
            seen_in_query: set[str] = set()
            is_moon_mod_query = "moon.mod" in q_clean.lower()

            p1 = _fetch_code_search_page(q_clean, 1, q_clean)
            if p1 is None:
                continue
            total_c = int(p1.get("total_count") or 0)
            if (
                total_c >= eff_code_subdivide
                and "size:" not in q_clean.lower()
                and code_search_size_buckets
            ):
                subdivided_windows += 1
                size_stack: list[tuple[int, int]] = list(reversed(code_search_size_buckets))
                while size_stack and not _capacity_reached():
                    lo, hi = size_stack.pop()
                    bucket_q = f"{q_clean} size:{lo}..{hi}"
                    bp1 = _fetch_code_search_page(bucket_q, 1, bucket_q)
                    if bp1 is None:
                        continue
                    b_total = int(bp1.get("total_count") or 0)
                    if b_total >= eff_code_subdivide and (hi - lo) >= 1:
                        subdivided_windows += 1
                        mid = (lo + hi) // 2
                        size_stack.append((mid + 1, hi))
                        size_stack.append((lo, mid))
                        continue
                    _paginate_code_search_query(
                        bucket_q,
                        bp1,
                        bucket_q,
                        candidate_slugs,
                        seen_in_query,
                    )
            else:
                _paginate_code_search_query(
                    q_clean,
                    p1,
                    q_clean,
                    candidate_slugs,
                    seen_in_query,
                )

            _resolve_and_admit_slugs(
                candidate_slugs,
                channel=f"code_search:{q_clean}",
                known_has_moon_mod=is_moon_mod_query,
            )

    # Channel 5: Curated awesome-moonbit README links
    if include_awesome_repos and not _capacity_reached():
        for awesome_slug in awesome_repos:
            if _capacity_reached():
                break
            slug_clean = awesome_slug.strip()
            if not slug_clean or "/" not in slug_clean:
                continue
            try:
                readme_obj = _call_api(f"repos/{slug_clean}/readme", False, allow_not_found=True)
            except Exception as exc:
                errors.append(f"awesome[{slug_clean}]: {exc}")
                continue
            md_text = ""
            if isinstance(readme_obj, Mapping):
                raw_content = str(readme_obj.get("content") or "")
                enc = str(readme_obj.get("encoding") or "").strip().lower()
                if enc == "base64" and raw_content:
                    try:
                        md_text = base64.b64decode(raw_content).decode("utf-8", errors="replace")
                    except Exception:
                        md_text = ""
                else:
                    md_text = raw_content
            elif isinstance(readme_obj, str):
                md_text = readme_obj
            if not md_text:
                continue
            extracted_slugs = extract_github_repos_from_markdown(md_text)
            _resolve_and_admit_slugs(
                extracted_slugs,
                channel=f"awesome:{slug_clean}",
                known_has_moon_mod=False,
            )

    return DeepDiscoveryResult(
        permissive_repos=permissive_repos,
        needs_physical_license_check=needs_physical_license_check,
        channel_counts=channel_counts,
        skipped_counts=skipped_counts,
        queries_executed=queries_executed,
        subdivided_windows=subdivided_windows,
        errors=errors,
    )
