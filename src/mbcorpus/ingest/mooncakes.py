"""Dual-channel `mooncakes.io` registry sync, version selection, and verified archive downloader."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Sequence
import zipfile

import httpx
import yaml

from mbcorpus import __version__
from mbcorpus._resources import get_config_path
from mbcorpus.io_utils import (
    EXCLUDED_DIRS,
    read_text_bom_safe,
    sha256_file,
    write_jsonl,
)
from mbcorpus.toolchain.config_migrator import has_dangerous_config_hooks
from mbcorpus.toolchain.win_job import run_bounded_subprocess

DEFAULT_GIT_INDEX_URL = "https://mooncakes.io/git/index"
DEFAULT_MODULES_API_URL = "https://mooncakes.io/api/v0/modules"
USER_AGENT = f"moonbit-corpus/{__version__}"
DEFAULT_DOWNLOAD_URL_TEMPLATE = "https://download.mooncakes.io/user/{module_name}/{version}.zip"
RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class MooncakesSourceConfig:
    git_index_url: str = DEFAULT_GIT_INDEX_URL
    modules_api_url: str = DEFAULT_MODULES_API_URL
    download_url_template: str = DEFAULT_DOWNLOAD_URL_TEMPLATE
    max_major_fallback_attempts: int = 1


@dataclass(frozen=True)
class IndexVersionEntry:
    name: str
    version: str
    checksum: str
    deps: dict[str, str] = field(default_factory=dict)
    preferred_target: str | None = None
    supported_targets: list[str] = field(default_factory=list)
    license: str | None = None
    repository: str | None = None
    keywords: list[str] = field(default_factory=list)
    description: str | None = None
    yanked: bool = False
    yanked_reason: str | None = None
    created_at: str | None = None
    readme: str | None = None
    has_build_script_hint: bool = False


@dataclass(frozen=True)
class ArchiveDownloadResult:
    entry: IndexVersionEntry
    candidate_rank: int
    ok: bool
    status: str
    download_url: str
    zip_path: Path | None = None
    moon_cache_path: Path | None = None
    cache_link_mode: str | None = None
    sha256: str | None = None
    error: str | None = None

    def to_manifest_row(self, index_head_sha: str | None = None) -> dict[str, Any]:
        return {
            "module_name": self.entry.name,
            "version": self.entry.version,
            "candidate_rank": self.candidate_rank,
            "is_primary": self.candidate_rank == 0,
            "checksum": self.entry.checksum,
            "sha256": self.sha256,
            "status": self.status,
            "error": self.error,
            "download_url": self.download_url,
            "zip_path": self.zip_path.as_posix() if self.zip_path else None,
            "moon_cache_path": self.moon_cache_path.as_posix() if self.moon_cache_path else None,
            "cache_link_mode": self.cache_link_mode,
            "index_head_sha": index_head_sha,
            "license": self.entry.license,
            "repository": self.entry.repository,
            "description": self.entry.description,
            "keywords": list(self.entry.keywords),
            "deps": dict(self.entry.deps),
            "preferred_target": self.entry.preferred_target,
            "supported_targets": list(self.entry.supported_targets),
            "created_at": self.entry.created_at,
            "yanked": self.entry.yanked,
            "has_build_script_hint": self.entry.has_build_script_hint,
        }


@dataclass(frozen=True)
class MooncakesSyncSummary:
    index_head_sha: str | None
    total_modules_indexed: int
    active_modules_selected: int
    total_candidates_selected: int
    downloaded_count: int
    cached_count: int
    failed_count: int
    manifest_path: Path
    results: list[ArchiveDownloadResult]


def load_mooncakes_config(sources_yaml: Path | None = None) -> MooncakesSourceConfig:
    """Load `mooncakes_registry` settings from `configs/sources.yaml`."""
    if sources_yaml is None:
        try:
            sources_yaml = get_config_path("sources.yaml")
        except FileNotFoundError:
            sources_yaml = None
    if sources_yaml is None or not sources_yaml.is_file():
        return MooncakesSourceConfig()

    raw = yaml.safe_load(read_text_bom_safe(sources_yaml)) or {}
    reg = raw.get("mooncakes_registry") or {}
    return MooncakesSourceConfig(
        git_index_url=str(reg.get("git_index_url") or DEFAULT_GIT_INDEX_URL),
        modules_api_url=str(reg.get("modules_api_url") or DEFAULT_MODULES_API_URL),
        download_url_template=str(reg.get("download_url_template") or DEFAULT_DOWNLOAD_URL_TEMPLATE),
        max_major_fallback_attempts=int(reg.get("max_major_fallback_attempts", 1)),
    )


def _opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _normalize_deps(raw: dict[str, Any]) -> dict[str, str]:
    raw_deps = raw.get("deps") if "deps" in raw else raw.get("dependencies")
    if not isinstance(raw_deps, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in raw_deps.items():
        dep_name = str(k).strip()
        if not dep_name:
            continue
        if isinstance(v, str):
            out[dep_name] = v.strip()
        elif isinstance(v, dict):
            ver_val = v.get("version") or v.get("path") or ""
            out[dep_name] = str(ver_val).strip()
        elif v is not None:
            out[dep_name] = str(v).strip()
        else:
            out[dep_name] = ""
    return out


def _normalize_supported_targets(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(item).strip() for item in val if str(item).strip()]
    if isinstance(val, str):
        return [tok for tok in re.split(r"[\s,+]+", val.strip()) if tok]
    return []


def _normalize_keywords(raw: dict[str, Any]) -> list[str]:
    val = raw.get("keywords") if "keywords" in raw else raw.get("keyword")
    if isinstance(val, list):
        return [str(k).strip() for k in val if str(k).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _safe_module_relpath(module_name: str) -> Path:
    parts = [p for p in module_name.strip().split("/")]
    if len(parts) < 2:
        raise ValueError(f"Invalid MoonBit module name (expected `<author>/<mod>`): {module_name!r}")
    for seg in parts:
        if (
            not seg
            or seg in (".", "..")
            or "\\" in seg
            or ":" in seg
            or "\x00" in seg
        ):
            raise ValueError(f"Unsafe path segment in module name: {module_name!r}")
    return Path(*parts)


def _safe_version_segment(version: str) -> str:
    ver = version.strip()
    if (
        not ver
        or ver in (".", "..")
        or "/" in ver
        or "\\" in ver
        or ":" in ver
        or "\x00" in ver
    ):
        raise ValueError(f"Unsafe version string: {version!r}")
    return ver


def _resolve_under_root(root: Path, rel: Path) -> Path:
    if rel.is_absolute() or rel.drive:
        raise ValueError(f"Blocked path traversal outside {root}: {rel}")
    root_resolved = root.resolve()
    target = (root_resolved / rel).resolve()
    if target == root_resolved or root_resolved not in target.parents:
        # Re-resolve `root` if a concurrent thread materialized `root` on Windows
        # (`8.3` short path `RUNNER~1` -> `runneradmin`) between the two `.resolve()` calls.
        root_resolved = root.resolve()
        target = (root_resolved / rel).resolve()
        if target == root_resolved or root_resolved not in target.parents:
            raise ValueError(f"Blocked path traversal outside {root_resolved}: {rel}")
    return target


def sync_git_index(
    index_dir: Path,
    git_url: str = DEFAULT_GIT_INDEX_URL,
    *,
    timeout_sec: float = 180.0,
) -> str:
    """Clone `mooncakes.io/git/index` if missing, or fast-forward pull; returns HEAD commit SHA."""
    target_dir = index_dir.resolve()
    if (target_dir / ".git").exists():
        pull_res = run_bounded_subprocess(
            ["git", "-C", str(target_dir), "pull", "--ff-only"],
            timeout_sec=timeout_sec,
            scrub_sensitive_env=True,
        )
        if pull_res.returncode != 0 or pull_res.timed_out:
            raise RuntimeError(
                f"git pull --ff-only failed in {target_dir} (rc={pull_res.returncode}, "
                f"timed_out={pull_res.timed_out}): {pull_res.stderr.strip() or pull_res.stdout.strip()}"
            )
    else:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        clone_res = run_bounded_subprocess(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.symlinks=false",
                "clone",
                git_url,
                str(target_dir),
            ],
            timeout_sec=timeout_sec,
            scrub_sensitive_env=True,
        )
        if clone_res.returncode != 0 or clone_res.timed_out:
            raise RuntimeError(
                f"git clone {git_url} -> {target_dir} failed (rc={clone_res.returncode}, "
                f"timed_out={clone_res.timed_out}): {clone_res.stderr.strip() or clone_res.stdout.strip()}"
            )

    head_res = run_bounded_subprocess(
        ["git", "-C", str(target_dir), "rev-parse", "HEAD"],
        timeout_sec=15.0,
        scrub_sensitive_env=True,
    )
    head_sha = head_res.stdout.strip()
    if head_res.returncode != 0 or not head_sha:
        raise RuntimeError(
            f"Failed to read git HEAD SHA in {target_dir}: {head_res.stderr.strip() or head_res.stdout.strip()}"
        )
    return head_sha


def parse_index_file(index_file: Path) -> list[IndexVersionEntry]:
    """Parse a single `*.index` JSONL file into ordered `IndexVersionEntry` records."""
    import json

    text = read_text_bom_safe(index_file)
    by_version: dict[str, IndexVersionEntry] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object at {index_file}:{line_no}")

        name = _opt_str(obj.get("name"))
        version = _opt_str(obj.get("version"))
        checksum = _opt_str(obj.get("checksum"))
        if not name or not version or not checksum:
            raise ValueError(f"Missing required name/version/checksum at {index_file}:{line_no}")

        pref_target = _opt_str(
            obj.get("preferred-target") if "preferred-target" in obj else obj.get("preferred_target")
        )
        supp_raw = (
            obj.get("supported-targets") if "supported-targets" in obj else obj.get("supported_targets")
        )
        has_build_script = bool(
            obj.get("--moonbit-unstable-prebuild")
            or has_dangerous_config_hooks("moon.mod.json", stripped)
        )

        entry = IndexVersionEntry(
            name=name,
            version=version,
            checksum=checksum.lower(),
            deps=_normalize_deps(obj),
            preferred_target=pref_target,
            supported_targets=_normalize_supported_targets(supp_raw),
            license=_opt_str(obj.get("license")),
            repository=_opt_str(obj.get("repository")),
            keywords=_normalize_keywords(obj),
            description=_opt_str(obj.get("description")),
            yanked=bool(obj.get("yanked", False)),
            yanked_reason=_opt_str(obj.get("yanked_reason")),
            created_at=_opt_str(obj.get("created_at")),
            readme=_opt_str(obj.get("readme")),
            has_build_script_hint=has_build_script,
        )
        if version in by_version:
            del by_version[version]
        by_version[version] = entry

    return list(by_version.values())


def parse_index_tree(index_dir: Path) -> dict[str, list[IndexVersionEntry]]:
    """Walk `user/**/*.index` JSONL files under `index_dir` (excluding `.git`) and group by module name."""
    root = index_dir.resolve()
    if not root.is_dir():
        return {}

    scan_root = root / "user" if (root / "user").is_dir() else root
    grouped: dict[str, dict[str, IndexVersionEntry]] = {}

    for dirpath, dirnames, filenames in os.walk(scan_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith(".index"):
                continue
            fpath = cur_dir / fname
            if fpath.is_symlink():
                continue
            for entry in parse_index_file(fpath):
                ver_map = grouped.setdefault(entry.name, {})
                if entry.version in ver_map:
                    del ver_map[entry.version]
                ver_map[entry.version] = entry

    return {mod_name: list(ver_map.values()) for mod_name, ver_map in sorted(grouped.items())}


def fetch_api_modules(
    api_url: str = DEFAULT_MODULES_API_URL,
    *,
    client: httpx.Client | None = None,
    timeout_sec: float = 30.0,
) -> dict[str, dict[str, Any]]:
    """Fetch `https://mooncakes.io/api/v0/modules` via HTTP GET and return metadata keyed by module `name`."""
    owns_client = client is None
    active_client = client or httpx.Client(
        follow_redirects=True,
        timeout=timeout_sec,
        headers={"User-Agent": USER_AGENT},
    )
    try:
        resp = active_client.get(api_url, follow_redirects=True)
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if owns_client:
            active_client.close()

    items: Iterable[Any]
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("modules"), list):
            items = payload["modules"]
        elif isinstance(payload.get("data"), list):
            items = payload["data"]
        else:
            out_direct: dict[str, dict[str, Any]] = {}
            for k, v in payload.items():
                if isinstance(v, dict):
                    mod_name = str(v.get("name") or k).strip()
                    if mod_name:
                        out_direct[mod_name] = dict(v)
            return out_direct
    else:
        return {}

    modules: dict[str, dict[str, Any]] = {}
    for raw_item in items:
        if not isinstance(raw_item, dict):
            continue
        name = _opt_str(raw_item.get("name"))
        if not name:
            continue
        version = _opt_str(raw_item.get("version"))
        normalized_item = {
            "name": name,
            "version": version,
            "yanked": bool(raw_item.get("yanked", False)),
            "yanked_reason": _opt_str(raw_item.get("yanked_reason")),
            "license": _opt_str(raw_item.get("license")),
            "repository": _opt_str(raw_item.get("repository")),
            "description": _opt_str(raw_item.get("description")),
            "created_at": _opt_str(raw_item.get("created_at")),
            "keywords": _normalize_keywords(raw_item),
        }
        existing = modules.get(name)
        if existing is None:
            versions_map: dict[str, dict[str, Any]] = {}
            if version:
                versions_map[version] = dict(normalized_item)
            modules[name] = {**normalized_item, "versions": versions_map}
        else:
            versions_map = existing.setdefault("versions", {})
            if version:
                versions_map[version] = dict(normalized_item)
            if version and (
                existing.get("version") is None
                or parse_semver_key(version) >= parse_semver_key(str(existing["version"]))
            ):
                for k, v in normalized_item.items():
                    existing[k] = v

    return modules


def extract_major_version(version: str) -> int | str:
    """Extract the major version identifier from a SemVer string."""
    cleaned = version.strip()
    if cleaned.startswith(("v", "V")) and len(cleaned) > 1 and cleaned[1].isdigit():
        cleaned = cleaned[1:]
    core = cleaned.split("+", 1)[0].split("-", 1)[0]
    first = core.split(".", 1)[0].strip()
    return int(first) if first.isdigit() else first


def parse_semver_key(
    version: str,
) -> tuple[tuple[tuple[int, int | str], ...], int, tuple[tuple[int, int | str], ...]]:
    """Build a total-order comparison key implementing SemVer 2.0.0 precedence."""
    cleaned = version.strip()
    if cleaned.startswith(("v", "V")) and len(cleaned) > 1 and cleaned[1].isdigit():
        cleaned = cleaned[1:]

    no_build = cleaned.split("+", 1)[0]
    if "-" in no_build:
        core_str, pre_str = no_build.split("-", 1)
        release_rank = 0
    else:
        core_str, pre_str = no_build, ""
        release_rank = 1

    raw_core_parts = core_str.split(".") if core_str else ["0"]
    while len(raw_core_parts) < 3:
        raw_core_parts.append("0")
    core_key = tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in raw_core_parts
    )

    if release_rank == 1 or not pre_str:
        pre_key: tuple[tuple[int, int | str], ...] = ()
    else:
        pre_key = tuple(
            (0, int(ident)) if ident.isdigit() else (1, ident)
            for ident in pre_str.split(".")
        )

    return (core_key, release_rank, pre_key)


def _is_yanked_in_api(entry: IndexVersionEntry, api_meta: dict[str, Any] | None) -> bool:
    if not api_meta:
        return False
    versions_map = api_meta.get("versions")
    if isinstance(versions_map, dict):
        ver_info = versions_map.get(entry.version)
        if isinstance(ver_info, dict) and bool(ver_info.get("yanked")):
            return True

    yanked_versions = api_meta.get("yanked_versions")
    if isinstance(yanked_versions, (list, set, tuple)) and entry.version in yanked_versions:
        return True

    api_ver = _opt_str(api_meta.get("version"))
    if api_ver is not None:
        return api_ver == entry.version and bool(api_meta.get("yanked"))

    if "versions" not in api_meta and "yanked_versions" not in api_meta:
        return bool(api_meta.get("yanked"))
    return False


def _merge_entry_with_api(entry: IndexVersionEntry, api_meta: dict[str, Any] | None) -> IndexVersionEntry:
    if not api_meta:
        return entry

    ver_specific: dict[str, Any] = {}
    if isinstance(api_meta.get("versions"), dict):
        cand = api_meta["versions"].get(entry.version)
        if isinstance(cand, dict):
            ver_specific = cand
    elif _opt_str(api_meta.get("version")) == entry.version:
        ver_specific = api_meta

    merged_license = entry.license or _opt_str(ver_specific.get("license")) or _opt_str(api_meta.get("license"))
    merged_repo = entry.repository or _opt_str(ver_specific.get("repository")) or _opt_str(api_meta.get("repository"))
    merged_desc = (
        entry.description or _opt_str(ver_specific.get("description")) or _opt_str(api_meta.get("description"))
    )
    merged_created = entry.created_at or _opt_str(ver_specific.get("created_at"))
    merged_keywords = entry.keywords or _normalize_keywords(ver_specific) or _normalize_keywords(api_meta)

    return replace(
        entry,
        license=merged_license,
        repository=merged_repo,
        description=merged_desc,
        created_at=merged_created,
        keywords=merged_keywords,
    )


def select_version_candidates(
    entries: list[IndexVersionEntry],
    api_meta: dict[str, Any] | None = None,
    max_major_fallbacks: int = 1,
) -> list[IndexVersionEntry]:
    """Select the latest non-yanked version `[0]` plus up to `max_major_fallbacks` older versions in the same major line."""
    indexed_candidates: list[tuple[int, IndexVersionEntry]] = []
    for idx, entry in enumerate(entries):
        if entry.yanked or _is_yanked_in_api(entry, api_meta):
            continue
        indexed_candidates.append((idx, _merge_entry_with_api(entry, api_meta)))

    if not indexed_candidates:
        return []

    indexed_candidates.sort(
        key=lambda pair: (
            parse_semver_key(pair[1].version),
            pair[1].created_at or "",
            pair[0],
        ),
        reverse=True,
    )

    ordered = [pair[1] for pair in indexed_candidates]
    primary = ordered[0]
    primary_major = extract_major_version(primary.version)
    fallback_limit = max(0, int(max_major_fallbacks))

    selected: list[IndexVersionEntry] = [primary]
    if fallback_limit > 0:
        for older in ordered[1:]:
            if extract_major_version(older.version) == primary_major:
                selected.append(older)
                if len(selected) >= 1 + fallback_limit:
                    break

    return selected


def resolve_moon_home(moon_home: Path | None = None) -> Path:
    if moon_home is not None:
        return moon_home.resolve()
    env_home = os.environ.get("MOON_HOME", "").strip()
    if env_home:
        return Path(env_home).resolve()
    return (Path.home() / ".moon").resolve()


def _is_verified_zip(zip_path: Path, expected_checksum: str) -> bool:
    if not zip_path.is_file():
        return False
    expected = expected_checksum.strip().lower()
    if not expected:
        return False
    if not zipfile.is_zipfile(zip_path):
        return False
    return sha256_file(zip_path).lower() == expected


def link_or_copy_to_moon_cache(
    src_zip: Path,
    module_name: str,
    version: str,
    expected_checksum: str,
    moon_home: Path | None = None,
) -> tuple[Path, str]:
    """Populate `<moon_home>/registry/cache/<author>/<mod>/<version>.zip` via `os.link` or cross-drive `shutil.copy2`."""
    src_resolved = src_zip.resolve()
    cache_root = resolve_moon_home(moon_home) / "registry" / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    rel_zip = _safe_module_relpath(module_name) / f"{_safe_version_segment(version)}.zip"
    cache_zip = _resolve_under_root(cache_root, rel_zip)
    cache_zip.parent.mkdir(parents=True, exist_ok=True)

    if cache_zip.exists():
        try:
            if os.path.samefile(src_resolved, cache_zip):
                return cache_zip, "hardlink"
        except OSError:
            pass
        if _is_verified_zip(cache_zip, expected_checksum):
            return cache_zip, "existing"
        cache_zip.unlink(missing_ok=True)

    tmp_name = f".{cache_zip.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_cache = cache_zip.parent / tmp_name
    tmp_cache.unlink(missing_ok=True)
    try:
        try:
            os.link(src_resolved, tmp_cache)
            link_mode = "hardlink"
        except OSError:
            shutil.copy2(src_resolved, tmp_cache)
            link_mode = "copy"
        os.replace(tmp_cache, cache_zip)
        return cache_zip, link_mode
    finally:
        tmp_cache.unlink(missing_ok=True)


def download_and_verify_archive(
    entry: IndexVersionEntry,
    raw_dir: Path,
    *,
    candidate_rank: int = 0,
    moon_home: Path | None = None,
    download_url_template: str = DEFAULT_DOWNLOAD_URL_TEMPLATE,
    client: httpx.Client | None = None,
    timeout_sec: float = 60.0,
    max_retries: int = 2,
    retry_backoff_sec: float = 0.5,
) -> ArchiveDownloadResult:
    """Download a module zip via HTTP GET (`follow_redirects=True`), verify non-HTML + zip magic + SHA-256, and populate `~/.moon/registry/cache`."""
    expected_sha = entry.checksum.strip().lower()
    url = download_url_template.format(module_name=entry.name, version=entry.version)
    raw_zips_dir = raw_dir / "zips"
    raw_zips_dir.mkdir(parents=True, exist_ok=True)
    zips_root = raw_zips_dir.resolve()
    rel_zip = _safe_module_relpath(entry.name) / f"{_safe_version_segment(entry.version)}.zip"
    dest_zip = _resolve_under_root(zips_root, rel_zip)

    if dest_zip.exists():
        if _is_verified_zip(dest_zip, expected_sha):
            cache_zip, link_mode = link_or_copy_to_moon_cache(
                dest_zip,
                entry.name,
                entry.version,
                expected_sha,
                moon_home=moon_home,
            )
            return ArchiveDownloadResult(
                entry=entry,
                candidate_rank=candidate_rank,
                ok=True,
                status="cached",
                download_url=url,
                zip_path=dest_zip,
                moon_cache_path=cache_zip,
                cache_link_mode=link_mode,
                sha256=expected_sha,
            )
        dest_zip.unlink(missing_ok=True)

    owns_client = client is None
    active_client = client or httpx.Client(
        follow_redirects=True,
        timeout=timeout_sec,
        headers={"User-Agent": USER_AGENT},
    )
    resp: httpx.Response | None = None
    last_err: str | None = None

    try:
        attempts = max(1, int(max_retries) + 1)
        for attempt in range(attempts):
            try:
                # CRITICAL: Always use HTTP GET with follow_redirects=True (HEAD returns 404 on download.mooncakes.io).
                resp = active_client.get(url, follow_redirects=True)
            except httpx.TransportError as exc:
                last_err = f"transport_error:{type(exc).__name__}:{exc}"
                if attempt + 1 < attempts and retry_backoff_sec > 0:
                    time.sleep(retry_backoff_sec * (2**attempt))
                continue

            if resp.status_code in RETRYABLE_HTTP_STATUSES and attempt + 1 < attempts:
                last_err = f"http_status_{resp.status_code}"
                if retry_backoff_sec > 0:
                    time.sleep(retry_backoff_sec * (2**attempt))
                continue
            break

        if resp is None:
            return ArchiveDownloadResult(
                entry=entry,
                candidate_rank=candidate_rank,
                ok=False,
                status="failed",
                download_url=url,
                error=last_err or "transport_error",
            )

        if resp.status_code != 200:
            return ArchiveDownloadResult(
                entry=entry,
                candidate_rank=candidate_rank,
                ok=False,
                status="failed",
                download_url=url,
                error=f"http_status_{resp.status_code}",
            )

        content_type = (resp.headers.get("content-type") or "").strip().lower()
        if content_type.startswith("text/html"):
            return ArchiveDownloadResult(
                entry=entry,
                candidate_rank=candidate_rank,
                ok=False,
                status="failed",
                download_url=url,
                error=f"html_spa_fallback:{content_type}",
            )

        dest_zip.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(
            dir=str(dest_zip.parent),
            prefix=f".{dest_zip.name}.",
            suffix=".part",
        )
        tmp_path = Path(tmp_str)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(resp.content)
                fh.flush()

            if not zipfile.is_zipfile(tmp_path):
                tmp_path.unlink(missing_ok=True)
                return ArchiveDownloadResult(
                    entry=entry,
                    candidate_rank=candidate_rank,
                    ok=False,
                    status="failed",
                    download_url=url,
                    error="invalid_zip_archive",
                )

            actual_sha = sha256_file(tmp_path).lower()
            if not expected_sha or actual_sha != expected_sha:
                tmp_path.unlink(missing_ok=True)
                return ArchiveDownloadResult(
                    entry=entry,
                    candidate_rank=candidate_rank,
                    ok=False,
                    status="failed",
                    download_url=url,
                    error=f"checksum_mismatch:expected={expected_sha},actual={actual_sha}",
                )

            os.replace(tmp_path, dest_zip)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        cache_zip, link_mode = link_or_copy_to_moon_cache(
            dest_zip,
            entry.name,
            entry.version,
            expected_sha,
            moon_home=moon_home,
        )
        return ArchiveDownloadResult(
            entry=entry,
            candidate_rank=candidate_rank,
            ok=True,
            status="downloaded",
            download_url=url,
            zip_path=dest_zip,
            moon_cache_path=cache_zip,
            cache_link_mode=link_mode,
            sha256=actual_sha,
        )
    finally:
        if owns_client:
            active_client.close()


def write_snapshot_manifest(
    manifest_path: Path,
    results: Iterable[ArchiveDownloadResult],
    *,
    index_head_sha: str | None = None,
) -> int:
    """Write deterministic `mooncakes_snapshot.jsonl` manifest."""
    sorted_results = sorted(results, key=lambda r: (r.entry.name, r.candidate_rank, r.entry.version))
    rows = (res.to_manifest_row(index_head_sha=index_head_sha) for res in sorted_results)
    return write_jsonl(manifest_path, rows)


def download_candidates_concurrent(
    candidates: Sequence[tuple[IndexVersionEntry, int]],
    *,
    raw_dir: Path,
    manifests_dir: Path | None = None,
    moon_home: Path | None = None,
    index_head_sha: str | None = None,
    download_url_template: str = DEFAULT_DOWNLOAD_URL_TEMPLATE,
    max_workers: int = 8,
    client: httpx.Client | None = None,
    timeout_sec: float = 60.0,
    max_retries: int = 2,
    retry_backoff_sec: float = 0.5,
    progress_callback: Callable[[int, int, ArchiveDownloadResult], None] | None = None,
) -> list[ArchiveDownloadResult]:
    """Download and verify selected candidate versions concurrently and optionally write `mooncakes_snapshot.jsonl`.

    Uses a dedicated thread-local `httpx.Client` (recycled every 200 requests) whenever no external
    `client` is injected, avoiding cross-thread `httpcore` connection-pool deadlocks over local
    proxies during multi-thousand-archive registry harvests, and isolates per-archive exceptions.
    """
    if not candidates:
        if manifests_dir is not None:
            write_snapshot_manifest(manifests_dir / "mooncakes_snapshot.jsonl", [], index_head_sha=index_head_sha)
        return []

    total = len(candidates)
    results: list[ArchiveDownloadResult] = []
    tls = threading.local()
    owned_clients: list[httpx.Client] = []
    owned_lock = threading.Lock()
    effective_timeout = httpx.Timeout(
        connect=min(15.0, float(timeout_sec)),
        read=float(timeout_sec),
        write=min(15.0, float(timeout_sec)),
        pool=min(15.0, float(timeout_sec)),
    )

    def _get_worker_client() -> httpx.Client:
        if client is not None:
            return client
        cur = getattr(tls, "client", None)
        uses = int(getattr(tls, "uses", 0))
        if cur is None or uses >= 200:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            cur = httpx.Client(
                follow_redirects=True,
                timeout=effective_timeout,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
                headers={"User-Agent": USER_AGENT},
            )
            tls.client = cur
            tls.uses = 0
            with owned_lock:
                owned_clients.append(cur)
        tls.uses = int(getattr(tls, "uses", 0)) + 1
        return cur

    def _run_one(entry: IndexVersionEntry, rank: int) -> ArchiveDownloadResult:
        try:
            return download_and_verify_archive(
                entry,
                raw_dir,
                candidate_rank=rank,
                moon_home=moon_home,
                download_url_template=download_url_template,
                client=_get_worker_client(),
                timeout_sec=timeout_sec,
                max_retries=max_retries,
                retry_backoff_sec=retry_backoff_sec,
            )
        except Exception as exc:
            return ArchiveDownloadResult(
                entry=entry,
                candidate_rank=rank,
                ok=False,
                status="failed",
                download_url=download_url_template.format(
                    module_name=entry.name,
                    version=entry.version,
                ),
                error=f"worker_exception:{type(exc).__name__}:{exc}",
            )

    try:
        worker_count = max(1, min(int(max_workers), total))
        if worker_count == 1:
            for idx, (entry, rank) in enumerate(candidates, 1):
                res = _run_one(entry, rank)
                results.append(res)
                if progress_callback is not None:
                    progress_callback(idx, total, res)
        else:
            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                fut_map = {
                    pool.submit(_run_one, entry, rank): (entry.name, rank)
                    for entry, rank in candidates
                }
                done_cnt = 0
                for fut in as_completed(fut_map):
                    res = fut.result()
                    results.append(res)
                    done_cnt += 1
                    if progress_callback is not None:
                        progress_callback(done_cnt, total, res)
    finally:
        for oc in owned_clients:
            try:
                oc.close()
            except Exception:
                pass

    results.sort(key=lambda r: (r.entry.name, r.candidate_rank, r.entry.version))
    if manifests_dir is not None:
        write_snapshot_manifest(
            manifests_dir / "mooncakes_snapshot.jsonl",
            results,
            index_head_sha=index_head_sha,
        )
    return results


def sync_mooncakes_registry(
    *,
    raw_dir: Path,
    manifests_dir: Path,
    moon_home: Path | None = None,
    index_dir: Path | None = None,
    git_url: str = DEFAULT_GIT_INDEX_URL,
    api_url: str = DEFAULT_MODULES_API_URL,
    download_url_template: str = DEFAULT_DOWNLOAD_URL_TEMPLATE,
    max_major_fallbacks: int = 1,
    max_workers: int = 8,
    module_filter: set[str] | None = None,
    skip_git_sync: bool = False,
    skip_api_fetch: bool = False,
    client: httpx.Client | None = None,
    timeout_sec: float = 60.0,
    max_retries: int = 2,
    retry_backoff_sec: float = 0.5,
    progress_callback: Callable[[int, int, ArchiveDownloadResult], None] | None = None,
) -> MooncakesSyncSummary:
    """End-to-end dual-channel `mooncakes.io` registry sync, candidate selection, CDN archive verification, and cache linking."""
    effective_index_dir = (index_dir or (raw_dir / "mooncakes_index")).resolve()
    head_sha: str | None = None
    if not skip_git_sync:
        head_sha = sync_git_index(effective_index_dir, git_url=git_url)
    elif (effective_index_dir / ".git").exists():
        res = run_bounded_subprocess(
            ["git", "-C", str(effective_index_dir), "rev-parse", "HEAD"],
            timeout_sec=10.0,
            scrub_sensitive_env=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            head_sha = res.stdout.strip()

    index_tree = parse_index_tree(effective_index_dir)
    api_modules: dict[str, dict[str, Any]] = {}
    if not skip_api_fetch:
        api_modules = fetch_api_modules(api_url=api_url, client=client, timeout_sec=timeout_sec)

    selected_pairs: list[tuple[IndexVersionEntry, int]] = []
    active_modules = 0
    for mod_name, entries in sorted(index_tree.items()):
        if module_filter is not None and mod_name not in module_filter:
            continue
        chosen = select_version_candidates(
            entries,
            api_meta=api_modules.get(mod_name),
            max_major_fallbacks=max_major_fallbacks,
        )
        if not chosen:
            continue
        active_modules += 1
        for rank, cand in enumerate(chosen):
            selected_pairs.append((cand, rank))

    manifest_path = manifests_dir.resolve() / "mooncakes_snapshot.jsonl"
    results = download_candidates_concurrent(
        selected_pairs,
        raw_dir=raw_dir,
        manifests_dir=manifests_dir,
        moon_home=moon_home,
        index_head_sha=head_sha,
        download_url_template=download_url_template,
        max_workers=max_workers,
        client=client,
        timeout_sec=timeout_sec,
        max_retries=max_retries,
        retry_backoff_sec=retry_backoff_sec,
        progress_callback=progress_callback,
    )

    downloaded = sum(1 for r in results if r.status == "downloaded")
    cached = sum(1 for r in results if r.status == "cached")
    failed = sum(1 for r in results if not r.ok)

    return MooncakesSyncSummary(
        index_head_sha=head_sha,
        total_modules_indexed=len(index_tree),
        active_modules_selected=active_modules,
        total_candidates_selected=len(selected_pairs),
        downloaded_count=downloaded,
        cached_count=cached,
        failed_count=failed,
        manifest_path=manifest_path,
        results=results,
    )
