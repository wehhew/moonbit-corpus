"""Official GitHub repository synchronization, URL normalization, cross-source deduplication, and shallow-clone guard."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlparse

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
