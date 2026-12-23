"""Offline read-only `.mooncakes/` dependency mounting, auditing, and bundling.

Guarantees:
1. External dependencies are NEVER inserted into task `scaffold_files` (which preserves
   strict `#cfg == 0` task auditing and `_validate_safe_rel_path` dot-directory blocking).
2. Dependencies are resolved strictly from a local read-only `mooncakes_cache_dir`
   against an explicit `allowed_external_deps` whitelist and strict `author/mod` regex,
   mounted into `<worker>/.mooncakes/<author>/<mod>` (Windows junction / POSIX symlink
   with copy fallback), and wired via a temporary `<worker>/moon.work` workspace manifest
   so `moon check --frozen --no-mbti` and `moon test --frozen --wasm-policy {}` run
   100% offline with zero network access and zero mutation of the read-only cache.
3. Distribution bundles (`offline_mooncakes_bundle.tar.gz` + `offline_mooncakes_manifest.json`)
   are deterministically archived with stdlib `tarfile` after re-auditing `config_guard`
   hooks, permissive SPDX licenses, and optional `HoldoutDecontamIndex` decontamination,
   and unpacked with strict SHA-256 verification and ZipSlip/symlink/device rejection.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
import threading
import time
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from mbcorpus.io_utils import (
    EXCLUDED_DIRS,
    force_rmtree,
    iter_project_files,
    read_text_bom_safe,
    sha256_file,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import MbtCoreBridge

if TYPE_CHECKING:
    from mbcorpus.quality.decontaminate import HoldoutDecontamIndex
    from mbcorpus.quality.license_gate import LicensePolicy, ModuleLicenseAudit

# Conservative default whitelist of official pure-Wasm-capable permissive modules.
# Callers may override with an explicit `allowed_external_deps` set (e.g. from manifest
# or unit-test fixtures).
DEFAULT_ALLOWED_EXTERNAL_RL_DEPS: frozenset[str] = frozenset(
    {
        "moonbitlang/x",
        "moonbitlang/quickcheck",
        "moonbitlang/regexp",
        "moonbitlang/parser",
        "moonbitlang/lexer",
        "moonbitlang/moon_config",
    }
)

OFFLINE_BUNDLE_FILENAME: str = "offline_mooncakes_bundle.tar.gz"
OFFLINE_MANIFEST_FILENAME: str = "offline_mooncakes_manifest.json"

_SAFE_DEP_MODULE_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"
)
_MOD_IMPORT_BLOCK_RE = re.compile(r"\bimport\s*\{([^}]*)\}", re.DOTALL)
_MOD_NAME_RE = re.compile(r'(?m)^[ \t]*name[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOD_VERSION_RE = re.compile(r'(?m)^[ \t]*version[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOD_LICENSE_RE = re.compile(r'(?m)^[ \t]*license[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOD_REPO_RE = re.compile(r'(?m)^[ \t]*repository[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOD_SOURCE_RE = re.compile(r'(?m)^[ \t]*source[ \t]*=[ \t]*"([^"\r\n]+)"')
_EXTERN_C_RE = re.compile(r'\bextern\s+"(?:C|c)"')
_DANGEROUS_HOOK_TOKENS: tuple[str, ...] = (
    "pre-build",
    "pre_build",
    "prebuild",
    "postadd",
    "post-add",
    "--moonbit-unstable-prebuild",
)
_BUNDLE_EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    set(EXCLUDED_DIRS) | {".github", ".vscode"}
)


def is_safe_dep_module_name(module_name: str) -> bool:
    """Return True iff `module_name` is a strictly safe `author/mod` registry identifier."""
    if not isinstance(module_name, str):
        return False
    s = module_name.strip()
    if not s or s != module_name or "\x00" in s or "\\" in s or ":" in s:
        return False
    if ".." in s:
        return False
    if not _SAFE_DEP_MODULE_RE.match(s):
        return False
    author, mod = s.split("/", 1)
    if author in (".", "..") or mod in (".", ".."):
        return False
    if author.startswith(".") or mod.startswith("."):
        return False
    return True


def _strip_line_comments(text: str) -> str:
    return re.sub(r"(?m)//[^\n]*", "", text)


@dataclass(frozen=True)
class ParsedModDeps:
    """External registry dependencies parsed from a `moon.mod` or `moon.mod.json` manifest."""

    deps: tuple[tuple[str, str], ...] = ()
    invalid_specs: tuple[str, ...] = ()

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(m for m, _ in self.deps)


def parse_moon_mod_external_deps(mod_text: str) -> ParsedModDeps:
    """Parse non-`moonbitlang/core` external dependencies from `moon.mod` or `moon.mod.json`.

    Never silently drops path-traversal or malformed dependency specs: any invalid entry is
    surfaced in `invalid_specs` so callers fail closed.
    """
    if not mod_text or not mod_text.strip():
        return ParsedModDeps()

    norm = mod_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    raw_specs: list[tuple[str, str]] = []

    stripped = norm.lstrip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(norm)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, Mapping) and isinstance(obj.get("deps"), Mapping):
            for k, v in obj["deps"].items():
                mod_raw = str(k).strip()
                ver_raw = ""
                if isinstance(v, str):
                    ver_raw = v.strip()
                elif isinstance(v, Mapping):
                    ver_raw = str(v.get("version") or "").strip()
                raw_specs.append((mod_raw, ver_raw))
    else:
        scrubbed = _strip_line_comments(norm)
        for m_imp in _MOD_IMPORT_BLOCK_RE.finditer(scrubbed):
            for spec in re.findall(r'"([^"\r\n]*)"', m_imp.group(1)):
                clean = spec.strip()
                if not clean:
                    raw_specs.append(("", ""))
                    continue
                if "@" in clean:
                    mod_part, ver_part = clean.split("@", 1)
                else:
                    mod_part, ver_part = clean, ""
                raw_specs.append((mod_part.strip(), ver_part.strip()))

    deps: list[tuple[str, str]] = []
    invalid: list[str] = []
    seen: set[str] = set()
    for mod_part, ver_part in raw_specs:
        if not mod_part:
            invalid.append("<empty>")
            continue
        if mod_part == "moonbitlang/core" or mod_part.startswith("moonbitlang/core/"):
            continue
        if not is_safe_dep_module_name(mod_part):
            invalid.append(mod_part)
            continue
        if ver_part and ("\x00" in ver_part or ".." in ver_part or "/" in ver_part or "\\" in ver_part):
            invalid.append(f"{mod_part}@{ver_part}")
            continue
        if mod_part not in seen:
            seen.add(mod_part)
            deps.append((mod_part, ver_part))

    return ParsedModDeps(deps=tuple(deps), invalid_specs=tuple(invalid))


def parse_moon_pkg_imported_paths(pkg_text: str) -> tuple[str, ...]:
    """Extract all quoted package import paths from a `moon.pkg` or `moon.pkg.json`."""
    if not pkg_text or not pkg_text.strip():
        return ()
    norm = pkg_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    paths: list[str] = []
    seen: set[str] = set()
    if norm.lstrip().startswith("{"):
        try:
            obj = json.loads(norm)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, Mapping):
            for key in ("import", "test-import", "wbtest-import"):
                arr = obj.get(key)
                if isinstance(arr, list):
                    for item in arr:
                        p = item if isinstance(item, str) else (
                            item.get("path") if isinstance(item, Mapping) else ""
                        )
                        ps = str(p or "").strip()
                        if ps and ps not in seen:
                            seen.add(ps)
                            paths.append(ps)
        return tuple(paths)

    scrubbed = _strip_line_comments(norm)
    for m_imp in _MOD_IMPORT_BLOCK_RE.finditer(scrubbed):
        for p in re.findall(r'"([^"\r\n]+)"', m_imp.group(1)):
            ps = p.strip()
            if ps and ps not in seen:
                seen.add(ps)
                paths.append(ps)
    return tuple(paths)


def _semver_sort_key(version_str: str) -> tuple[tuple[int, ...], str]:
    nums = tuple(int(x) for x in re.findall(r"\d+", version_str)[:4])
    return (nums, version_str)


def _is_path_within(child: Path, root: Path) -> bool:
    try:
        child_res = child.resolve()
        root_res = root.resolve()
    except OSError:
        return False
    return child_res != root_res and root_res in child_res.parents


def _has_usable_moon_mod(dep_dir: Path) -> bool:
    return dep_dir.is_dir() and (dep_dir / "moon.mod").is_file()


_LOOKUP_CACHE_MAX_ROOTS: int = 32
# Avoid trusting stat mtime within the OS coarse filesystem tick window (15.6ms on Windows NTFS,
# ~4ms on Linux ext4) — mirrors Git's racy-stat invariant so rapid back-to-back writes never serve
# stale directory or manifest cache entries.
_RACY_MTIME_SETTLE_NS: int = 100_000_000
_LOOKUP_CACHE_LOCK = threading.Lock()
_FLAT_DEP_INDEX_CACHE: OrderedDict[
    Path,
    tuple[tuple[int, int, int], dict[str, tuple[tuple[str, str, Path], ...]]],
] = OrderedDict()
_MANIFEST_ALLOWLIST_CACHE: OrderedDict[
    Path,
    tuple[tuple[int, int], frozenset[str] | None],
] = OrderedDict()


def clear_mooncakes_lookup_caches() -> None:
    """Clear in-process caches for flat `.mooncakes` lookup and manifest allowlists."""
    with _LOOKUP_CACHE_LOCK:
        _FLAT_DEP_INDEX_CACHE.clear()
        _MANIFEST_ALLOWLIST_CACHE.clear()


def _is_mtime_settled(mtime_ns: int) -> bool:
    return (time.time_ns() - mtime_ns) >= _RACY_MTIME_SETTLE_NS


def _get_flat_dep_index(cache_root: Path) -> dict[str, tuple[tuple[str, str, Path], ...]] | None:
    """Return an mtime-validated lookup map for flat `<author>__<mod>__<version>` directories."""
    try:
        st = cache_root.stat()
    except OSError:
        return None
    dir_stamp = (st.st_mtime_ns, st.st_ctime_ns, st.st_nlink)
    settled = _is_mtime_settled(st.st_mtime_ns)

    if settled:
        with _LOOKUP_CACHE_LOCK:
            cached = _FLAT_DEP_INDEX_CACHE.get(cache_root)
            if cached is not None and cached[0] == dir_stamp:
                _FLAT_DEP_INDEX_CACHE.move_to_end(cache_root)
                return cached[1]

    buckets: dict[str, list[tuple[str, str, Path]]] = {}
    try:
        with os.scandir(cache_root) as it:
            for entry in it:
                ename = entry.name
                first_sep = ename.find("__")
                if first_sep <= 0:
                    continue
                second_sep = ename.find("__", first_sep + 2)
                if second_sep <= first_sep + 2:
                    continue
                try:
                    if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                entry_path = Path(entry.path)
                # Record every valid `<author>__<mod>__` prefix split so names containing `__`
                # match with 100% parity against `startswith(f"{author}__{mod}__")`.
                sep_pos = second_sep
                while sep_pos != -1:
                    raw_prefix = ename[: sep_pos + 2]
                    ver_tail = ename[sep_pos + 2 :]
                    buckets.setdefault(raw_prefix.lower(), []).append((raw_prefix, ver_tail, entry_path))
                    sep_pos = ename.find("__", sep_pos + 2)
    except OSError:
        return None

    frozen_index: dict[str, tuple[tuple[str, str, Path], ...]] = {
        k: tuple(v) for k, v in buckets.items()
    }
    if settled:
        with _LOOKUP_CACHE_LOCK:
            _FLAT_DEP_INDEX_CACHE[cache_root] = (dir_stamp, frozen_index)
            _FLAT_DEP_INDEX_CACHE.move_to_end(cache_root)
            while len(_FLAT_DEP_INDEX_CACHE) > _LOOKUP_CACHE_MAX_ROOTS:
                _FLAT_DEP_INDEX_CACHE.popitem(last=False)
    return frozen_index


def find_cached_dep_dir(
    cache_dir: Path,
    module_name: str,
    requested_version: str = "",
) -> Path | None:
    """Locate a cached MoonBit 1.0 module inside `cache_dir`.

    Supports both:
    - Canonical nested layout: `<cache_dir>/<author>/<mod>/moon.mod`
    - Flat unpacked mooncakes layout: `<cache_dir>/<author>__<mod>__<version>/moon.mod`
    """
    if not is_safe_dep_module_name(module_name):
        return None
    cache_root = Path(cache_dir).resolve()
    if not cache_root.is_dir():
        return None

    author, mod = module_name.split("/", 1)

    # Layout 1: canonical `<cache_dir>/<author>/<mod>`
    nested = cache_root / author / mod
    if _has_usable_moon_mod(nested) and _is_path_within(nested, cache_root):
        return nested.resolve()

    # Layout 2: flat unpacked `<cache_dir>/<author>__<mod>__<version>`
    if requested_version:
        exact_flat = cache_root / f"{author}__{mod}__{requested_version}"
        if _has_usable_moon_mod(exact_flat) and _is_path_within(exact_flat, cache_root):
            return exact_flat.resolve()

    flat_index = _get_flat_dep_index(cache_root)
    if flat_index is None:
        return None

    prefix_exact = f"{author}__{mod}__"
    candidates = flat_index.get(prefix_exact.lower())
    if not candidates:
        return None

    exact_matches: list[tuple[str, Path]] = []
    ci_matches: list[tuple[str, Path]] = []
    for raw_prefix, ver_tail, entry_path in candidates:
        try:
            if entry_path.is_symlink():
                continue
        except OSError:
            continue
        if not _has_usable_moon_mod(entry_path) or not _is_path_within(entry_path, cache_root):
            continue
        if raw_prefix == prefix_exact:
            exact_matches.append((ver_tail, entry_path.resolve()))
        else:
            ci_matches.append((ver_tail, entry_path.resolve()))

    pool = exact_matches or ci_matches
    if not pool:
        return None
    pool.sort(key=lambda item: _semver_sort_key(item[0]), reverse=True)
    return pool[0][1]


def load_manifest_allowed_modules(cache_dir: Path) -> frozenset[str] | None:
    """Load verified module allowlist from `<cache_dir>/offline_mooncakes_manifest.json` if present."""
    manifest_p = Path(cache_dir).resolve() / OFFLINE_MANIFEST_FILENAME
    try:
        st = manifest_p.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    file_stamp = (st.st_mtime_ns, st.st_size)
    settled = _is_mtime_settled(st.st_mtime_ns)

    if settled:
        with _LOOKUP_CACHE_LOCK:
            cached = _MANIFEST_ALLOWLIST_CACHE.get(manifest_p)
            if cached is not None and cached[0] == file_stamp:
                _MANIFEST_ALLOWLIST_CACHE.move_to_end(manifest_p)
                return cached[1]

    result: frozenset[str] | None = None
    try:
        data = json.loads(read_text_bom_safe(manifest_p))
    except (OSError, json.JSONDecodeError):
        data = None
    if isinstance(data, Mapping):
        mods = data.get("modules")
        if isinstance(mods, list):
            allowed: set[str] = set()
            for item in mods:
                if isinstance(item, Mapping):
                    mname = str(item.get("module") or "").strip()
                    if is_safe_dep_module_name(mname):
                        allowed.add(mname)
            result = frozenset(allowed)

    if settled:
        with _LOOKUP_CACHE_LOCK:
            _MANIFEST_ALLOWLIST_CACHE[manifest_p] = (file_stamp, result)
            _MANIFEST_ALLOWLIST_CACHE.move_to_end(manifest_p)
            while len(_MANIFEST_ALLOWLIST_CACHE) > _LOOKUP_CACHE_MAX_ROOTS:
                _MANIFEST_ALLOWLIST_CACHE.popitem(last=False)
    return result


@dataclass(frozen=True)
class MountedDepSpec:
    """Single validated read-only dependency resolved for sandbox mounting."""

    module_name: str
    source_dir: Path
    version: str = ""

    @property
    def rel_mount_posix(self) -> str:
        return f".mooncakes/{self.module_name}"


@dataclass(frozen=True)
class ResolvedDepsPlan:
    """Transitive external dependency mount plan for a sandbox worker."""

    mounts: tuple[MountedDepSpec, ...] = ()
    deps_signature: str = ""
    error: str | None = None
    invalid_specs: tuple[str, ...] = ()
    disallowed_deps: tuple[str, ...] = ()
    missing_deps: tuple[str, ...] = ()
    unmounted_deps: tuple[str, ...] = ()

    @property
    def has_security_violation(self) -> bool:
        return bool(self.invalid_specs or self.disallowed_deps)

    @property
    def ok(self) -> bool:
        return self.error is None


def resolve_offline_mooncakes_deps(
    mod_text: str,
    *,
    cache_dir: Path | None,
    allowed_deps: frozenset[str] | Iterable[str] | None = None,
    max_transitive_deps: int = 64,
) -> ResolvedDepsPlan:
    """Resolve direct and transitive external dependencies from `mod_text` against `cache_dir`.

    Security guarantees:
    - ALWAYS rejects invalid / path-traversal dep specs (even when `cache_dir is None`).
    - When `cache_dir is not None`, enforces `allowed_deps` whitelist (falling back to
      `offline_mooncakes_manifest.json` inside `cache_dir`, else `DEFAULT_ALLOWED_EXTERNAL_RL_DEPS`)
      across BOTH direct and transitive dependencies.
    - Fails closed on any disallowed or missing dependency.
    """
    parsed = parse_moon_mod_external_deps(mod_text)
    if parsed.invalid_specs:
        return ResolvedDepsPlan(
            error=f"invalid_external_dep_spec:{parsed.invalid_specs[0]}",
            invalid_specs=parsed.invalid_specs,
        )
    if not parsed.deps:
        return ResolvedDepsPlan()

    if cache_dir is None:
        if allowed_deps is not None:
            wl = frozenset(str(x).strip() for x in allowed_deps if str(x).strip())
            bad = tuple(m for m, _ in parsed.deps if m not in wl)
            if bad:
                return ResolvedDepsPlan(
                    error=f"disallowed_external_dep:{bad[0]}",
                    disallowed_deps=bad,
                )
        return ResolvedDepsPlan(unmounted_deps=parsed.module_names)

    cache_root = Path(cache_dir).resolve()
    if allowed_deps is not None:
        effective_whitelist = frozenset(str(x).strip() for x in allowed_deps if str(x).strip())
    else:
        manifest_wl = load_manifest_allowed_modules(cache_root)
        effective_whitelist = (
            manifest_wl if manifest_wl is not None else DEFAULT_ALLOWED_EXTERNAL_RL_DEPS
        )

    queue: deque[tuple[str, str]] = deque(parsed.deps)
    visited: dict[str, MountedDepSpec] = {}
    disallowed: list[str] = []
    missing: list[str] = []
    invalid: list[str] = []

    while queue:
        dep_mod, dep_ver = queue.popleft()
        if dep_mod in visited:
            continue
        if not is_safe_dep_module_name(dep_mod):
            invalid.append(dep_mod)
            continue
        if dep_mod not in effective_whitelist:
            if dep_mod not in disallowed:
                disallowed.append(dep_mod)
            continue
        src_dir = find_cached_dep_dir(cache_root, dep_mod, dep_ver)
        if src_dir is None:
            if dep_mod not in missing:
                missing.append(dep_mod)
            continue

        dep_mod_text = read_text_bom_safe(src_dir / "moon.mod")
        m_ver = _MOD_VERSION_RE.search(dep_mod_text)
        actual_ver = m_ver.group(1).strip() if m_ver else dep_ver
        visited[dep_mod] = MountedDepSpec(
            module_name=dep_mod,
            source_dir=src_dir,
            version=actual_ver,
        )
        if len(visited) > max_transitive_deps:
            return ResolvedDepsPlan(
                error="too_many_transitive_external_deps",
            )

        sub_parsed = parse_moon_mod_external_deps(dep_mod_text)
        if sub_parsed.invalid_specs:
            invalid.extend(sub_parsed.invalid_specs)
            continue
        for sub_mod, sub_ver in sub_parsed.deps:
            if sub_mod not in visited:
                queue.append((sub_mod, sub_ver))

    if invalid:
        return ResolvedDepsPlan(
            error=f"invalid_external_dep_spec:{invalid[0]}",
            invalid_specs=tuple(invalid),
        )
    if disallowed:
        return ResolvedDepsPlan(
            error=f"disallowed_external_dep:{disallowed[0]}",
            disallowed_deps=tuple(disallowed),
        )
    if missing:
        return ResolvedDepsPlan(
            error=f"missing_offline_dep:{missing[0]}",
            missing_deps=tuple(missing),
        )

    mounts = tuple(visited[k] for k in sorted(visited))
    sig_payload = "\n".join(
        f"{m.module_name}={m.source_dir.resolve()}@{m.version}" for m in mounts
    )
    deps_sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()
    return ResolvedDepsPlan(mounts=mounts, deps_signature=deps_sig, error=None)


def _is_link_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if hasattr(path, "is_junction") and path.is_junction():
            return True
    except OSError:
        return False
    return False


def _unlink_link_or_junction(path: Path) -> None:
    if os.name == "nt" and hasattr(path, "is_junction") and path.is_junction():
        os.rmdir(path)
    elif path.is_symlink():
        path.unlink()
    elif path.is_dir():
        force_rmtree(path)
    else:
        path.unlink(missing_ok=True)


def unmount_worker_mooncakes(wdir: Path) -> None:
    """Safely remove `<wdir>/.mooncakes` and `<wdir>/moon.work` WITHOUT touching cache sources."""
    work_file = wdir / "moon.work"
    work_file.unlink(missing_ok=True)

    mc_root = wdir / ".mooncakes"
    if not mc_root.exists() and not _is_link_or_junction(mc_root):
        return
    if _is_link_or_junction(mc_root):
        _unlink_link_or_junction(mc_root)
        return
    if mc_root.is_dir():
        # Unlink any nested junctions/symlinks first so `force_rmtree` never touches targets.
        for author_dir in list(mc_root.iterdir()):
            if _is_link_or_junction(author_dir):
                _unlink_link_or_junction(author_dir)
                continue
            if author_dir.is_dir():
                for mod_entry in list(author_dir.iterdir()):
                    _unlink_link_or_junction(mod_entry)
                try:
                    author_dir.rmdir()
                except OSError:
                    force_rmtree(author_dir)
            else:
                author_dir.unlink(missing_ok=True)
        try:
            mc_root.rmdir()
        except OSError:
            force_rmtree(mc_root)


def _mount_readonly_dir(src_dir: Path, dst_dir: Path) -> None:
    """Mount `src_dir` at `dst_dir` via Windows junction or POSIX symlink, with copy fallback."""
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    src_res = src_dir.resolve()
    if os.name == "nt":
        try:
            import _winapi  # type: ignore[import-not-found]

            _winapi.CreateJunction(str(src_res), str(dst_dir))
            return
        except OSError:
            pass
    else:
        try:
            os.symlink(str(src_res), str(dst_dir), target_is_directory=True)
            return
        except OSError:
            pass

    # Fallback: copy regular source/config files excluding `.git` / `_build` / `.mooncakes`
    def _ignore(_dirpath: str, names: list[str]) -> set[str]:
        return {n for n in names if n in _BUNDLE_EXCLUDED_DIR_NAMES}

    shutil.copytree(src_res, dst_dir, symlinks=False, ignore=_ignore)


def _render_moon_work(mounts: Sequence[MountedDepSpec]) -> str:
    entries = ['  ".",']
    for m in mounts:
        entries.append(f'  "{m.rel_mount_posix}",')
    return "members = [\n" + "\n".join(entries) + "\n]\n"


def sync_worker_mooncakes_mount(
    wdir: Path,
    plan: ResolvedDepsPlan,
    *,
    prev_sig: str = "",
) -> str:
    """Synchronize `<wdir>/.mooncakes/` and `<wdir>/moon.work` with `plan`.

    Preserves `<wdir>/.mooncakes/` and `<wdir>/_build/` across consecutive tasks sharing the
    exact same `deps_signature`, and safely unmounts + resets `_build` only when the
    dependency signature changes.
    """
    wdir_res = wdir.resolve()
    if not plan.mounts:
        (wdir_res / "moon.work").unlink(missing_ok=True)
        if prev_sig or (wdir_res / ".mooncakes").exists():
            unmount_worker_mooncakes(wdir_res)
            if prev_sig:
                force_rmtree(wdir_res / "_build")
        return ""

    # Fast path: reuse existing `.mooncakes/` and `_build` incremental artifacts when identical.
    if prev_sig == plan.deps_signature and all(
        (wdir_res / m.rel_mount_posix / "moon.mod").is_file() for m in plan.mounts
    ):
        write_text_lf_nobom(wdir_res / "moon.work", _render_moon_work(plan.mounts))
        return plan.deps_signature

    unmount_worker_mooncakes(wdir_res)
    if prev_sig != plan.deps_signature:
        force_rmtree(wdir_res / "_build")

    for m in plan.mounts:
        dst = wdir_res / ".mooncakes" / m.module_name
        _mount_readonly_dir(m.source_dir, dst)

    write_text_lf_nobom(wdir_res / "moon.work", _render_moon_work(plan.mounts))
    return plan.deps_signature


def _has_config_hook_text(filename: str, content: str) -> bool:
    low = content.lower()
    if any(tok in low for tok in _DANGEROUS_HOOK_TOKENS):
        return True
    if filename.lower().endswith(".json"):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return True

        def _walk(node: Any) -> bool:
            if isinstance(node, str):
                s_low = node.lower()
                return any(tok in s_low for tok in _DANGEROUS_HOOK_TOKENS)
            if isinstance(node, list):
                return any(_walk(x) for x in node)
            if isinstance(node, Mapping):
                for k, v in node.items():
                    if any(tok in str(k).lower() for tok in _DANGEROUS_HOOK_TOKENS) or _walk(v):
                        return True
            return False

        return _walk(parsed)
    return False


def audit_dep_dir_hooks_and_extern_c(
    dep_dir: Path,
    module_name: str,
    *,
    bridge: MbtCoreBridge | None = None,
) -> tuple[bool, bool, dict[str, bool], str]:
    """Audit a cached dependency directory for build hooks and per-subpackage `extern "C"`.

    Returns `(has_dangerous_hooks, any_extern_c, subpkg_extern_c_map, hook_reason)`.
    """
    dep_root = dep_dir.resolve()
    mod_path = dep_root / "moon.mod"
    mod_text = read_text_bom_safe(mod_path) if mod_path.is_file() else ""
    m_src = _MOD_SOURCE_RE.search(mod_text)
    source_dir = m_src.group(1).strip().replace("\\", "/").strip("/") if m_src else ""
    if source_dir == ".":
        source_dir = ""

    has_hooks = False
    hook_reason = ""
    subpkg_extern_c: dict[str, bool] = {}
    pending_bridge_configs: list[tuple[str, str, str]] = []

    for fpath in iter_project_files(dep_root):
        rel = fpath.relative_to(dep_root).as_posix()
        fname = fpath.name
        if fname in ("moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json"):
            content = read_text_bom_safe(fpath)
            if _has_config_hook_text(fname, content):
                has_hooks = True
                hook_reason = f"dangerous_hook_in_{rel}"
                break
            if bridge is not None:
                pending_bridge_configs.append((rel, fname, content))
        elif fname.endswith(".mbt") and not fname.endswith(("_test.mbt", "_wbtest.mbt", "_bench.mbt")):
            content = read_text_bom_safe(fpath)
            parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            logical_rel = parent
            if source_dir:
                if parent == source_dir:
                    logical_rel = ""
                elif parent.startswith(source_dir + "/"):
                    logical_rel = parent[len(source_dir) + 1 :]
            pkg_import_path = f"{module_name}/{logical_rel}" if logical_rel else module_name
            prev = subpkg_extern_c.get(pkg_import_path, False)
            if not prev and _EXTERN_C_RE.search(content):
                subpkg_extern_c[pkg_import_path] = True
            else:
                subpkg_extern_c.setdefault(pkg_import_path, prev)

    if not has_hooks and bridge is not None and pending_bridge_configs:
        if hasattr(bridge, "execute_batch"):
            batch_reqs = [
                {
                    "id": str(i),
                    "op": "inspect_mod" if fname.startswith("moon.mod") else "inspect_pkg",
                    "filename": fname,
                    "content": content,
                }
                for i, (_rel, fname, content) in enumerate(pending_bridge_configs)
            ]
            batch_resps = bridge.execute_batch(batch_reqs)
            for (rel, _fname, _content), resp in zip(pending_bridge_configs, batch_resps):
                rep = resp.get("result") if isinstance(resp, Mapping) and resp.get("ok") else None
                if not isinstance(rep, Mapping):
                    has_hooks = True
                    hook_reason = f"mbt_core_inspect_error_in_{rel}"
                    break
                if (
                    rep.get("has_dangerous_hooks")
                    or rep.get("dangerous_reasons")
                    or rep.get("has_prebuild")
                    or rep.get("quarantine_reasons")
                ):
                    has_hooks = True
                    hook_reason = f"mbt_core_hook_in_{rel}"
                    break
        else:
            for rel, fname, content in pending_bridge_configs:
                rep = (
                    bridge.inspect_mod(fname, content)
                    if fname.startswith("moon.mod")
                    else bridge.inspect_pkg(fname, content)
                )
                if (
                    rep.get("has_dangerous_hooks")
                    or rep.get("dangerous_reasons")
                    or rep.get("has_prebuild")
                    or rep.get("quarantine_reasons")
                ):
                    has_hooks = True
                    hook_reason = f"mbt_core_hook_in_{rel}"
                    break

    any_extern_c = any(subpkg_extern_c.values())
    return has_hooks, any_extern_c, subpkg_extern_c, hook_reason


@dataclass(frozen=True)
class OfflineDepMetadata:
    """Verified metadata for one cached offline dependency in `offline_dep_store_index`."""

    module_name: str
    version: str = ""
    spdx_license: str = ""
    license_status: str = "permissive"
    has_dangerous_hooks: bool = False
    has_extern_c: bool = False
    transitive_deps: tuple[str, ...] = ()
    subpkg_extern_c: Mapping[str, bool] = field(default_factory=dict)
    source_dir: Path | None = None
    repository: str = ""


def build_offline_dep_store_index(
    cache_dir: Path,
    *,
    allowed_deps: frozenset[str] | Iterable[str] | None = None,
    bridge: MbtCoreBridge | None = None,
    license_policy: LicensePolicy | None = None,
    license_overrides: Mapping[str, str] | None = None,
) -> dict[str, OfflineDepMetadata]:
    """Scan `cache_dir` and build an audited `module_name -> OfflineDepMetadata` index."""
    from mbcorpus.quality.license_gate import (
        evaluate_spdx_expression,
        load_license_policy,
        normalize_spdx_expression,
    )

    policy = license_policy or load_license_policy()
    cache_root = Path(cache_dir).resolve()
    if not cache_root.is_dir():
        return {}

    target_mods: list[str]
    if allowed_deps is not None:
        target_mods = sorted(
            {str(m).strip() for m in allowed_deps if is_safe_dep_module_name(str(m).strip())}
        )
    else:
        discovered: set[str] = set()
        for entry in sorted(cache_root.iterdir()):
            if not entry.is_dir() or entry.is_symlink():
                continue
            if "__" in entry.name:
                parts = entry.name.split("__")
                if len(parts) >= 2:
                    cand = f"{parts[0]}/{parts[1]}"
                    if is_safe_dep_module_name(cand):
                        discovered.add(cand)
            else:
                for sub in sorted(entry.iterdir()):
                    if sub.is_dir() and not sub.is_symlink() and (sub / "moon.mod").is_file():
                        cand = f"{entry.name}/{sub.name}"
                        if is_safe_dep_module_name(cand):
                            discovered.add(cand)
        target_mods = sorted(discovered)

    index: dict[str, OfflineDepMetadata] = {}
    queue: deque[str] = deque(target_mods)
    seen: set[str] = set()

    while queue:
        mod_name = queue.popleft()
        if mod_name in seen:
            continue
        seen.add(mod_name)
        dep_dir = find_cached_dep_dir(cache_root, mod_name)
        if dep_dir is None:
            continue

        mod_text = read_text_bom_safe(dep_dir / "moon.mod")
        m_ver = _MOD_VERSION_RE.search(mod_text)
        m_lic = _MOD_LICENSE_RE.search(mod_text)
        m_repo = _MOD_REPO_RE.search(mod_text)
        ver = m_ver.group(1).strip() if m_ver else ""
        raw_spdx = (
            str(license_overrides[mod_name]).strip()
            if license_overrides and mod_name in license_overrides
            else (m_lic.group(1).strip() if m_lic else "")
        )
        cat = evaluate_spdx_expression(raw_spdx, policy) if raw_spdx else "rejected"
        lic_status = cat if cat in ("permissive", "share_alike") else "rejected"
        norm_spdx = normalize_spdx_expression(raw_spdx, policy) or raw_spdx

        has_hooks, any_ext_c, subpkg_ext_c, _ = audit_dep_dir_hooks_and_extern_c(
            dep_dir, mod_name, bridge=bridge
        )
        parsed_sub = parse_moon_mod_external_deps(mod_text)
        sub_deps = parsed_sub.module_names
        if parsed_sub.invalid_specs:
            has_hooks = True

        index[mod_name] = OfflineDepMetadata(
            module_name=mod_name,
            version=ver,
            spdx_license=norm_spdx,
            license_status=lic_status,
            has_dangerous_hooks=has_hooks,
            has_extern_c=any_ext_c,
            transitive_deps=sub_deps,
            subpkg_extern_c=subpkg_ext_c,
            source_dir=dep_dir,
            repository=m_repo.group(1).strip() if m_repo else "",
        )
        for sub in sub_deps:
            if sub not in seen:
                queue.append(sub)

    return index


def collect_referenced_external_deps(
    rl_rows: Sequence[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Collect sorted unique external `author/mod` deps referenced in `rl_verifiable` scaffolds."""
    refs: set[str] = set()
    for row in rl_rows:
        scaf = row.get("scaffold_files")
        if scaf is None:
            rm = row.get("reward_model")
            if isinstance(rm, Mapping):
                gt = rm.get("ground_truth")
                if isinstance(gt, Mapping):
                    scaf = gt.get("scaffold_files")
        mod_text = ""
        if isinstance(scaf, Mapping):
            mod_text = str(scaf.get("moon.mod") or scaf.get("moon.mod.json") or "")
        elif isinstance(scaf, Sequence) and not isinstance(scaf, (str, bytes, bytearray)):
            for item in scaf:
                if isinstance(item, Mapping) and str(item.get("key") or "") in ("moon.mod", "moon.mod.json"):
                    mod_text = str(item.get("value") or "")
                    break
        if not mod_text:
            continue
        parsed = parse_moon_mod_external_deps(mod_text)
        if parsed.invalid_specs:
            raise ValueError(
                f"Invalid external dependency spec in RLVR row {row.get('id')!r}: {parsed.invalid_specs}"
            )
        refs.update(parsed.module_names)
    return tuple(sorted(refs))


@dataclass(frozen=True)
class OfflineMooncakesBundleResult:
    """Result of packaging audited offline `.mooncakes/` dependencies."""

    bundle_path: Path
    manifest_path: Path
    bundle_sha256: str
    modules: tuple[dict[str, Any], ...]
    license_audits: tuple[ModuleLicenseAudit, ...]


def build_offline_mooncakes_bundle(
    output_dir: Path,
    *,
    mooncakes_cache_dir: Path,
    referenced_modules: Sequence[str],
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    bridge: MbtCoreBridge | None = None,
    license_policy: LicensePolicy | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    license_overrides: Mapping[str, str] | None = None,
) -> OfflineMooncakesBundleResult:
    """Audit and package referenced + transitive offline dependencies into a deterministic `.tar.gz`.

    Re-enforces on every bundled module:
    1. Explicit whitelist + safe `author/mod` validation;
    2. `config_guard` zero build hooks (`pre-build`, `postadd`, etc.);
    3. Permissive SPDX license gate (emits `ModuleLicenseAudit` records for `THIRD_PARTY_NOTICES.md`);
    4. Optional `HoldoutDecontamIndex` decontamination check across all `.mbt` files.
    """
    from mbcorpus.quality.decontaminate import CandidateFileInput, CandidatePackageInput
    from mbcorpus.quality.license_gate import (
        ModuleLicenseAudit,
        evaluate_spdx_expression,
        load_license_policy,
        normalize_spdx_expression,
    )

    policy = license_policy or load_license_policy()
    cache_root = Path(mooncakes_cache_dir).resolve()
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    eff_whitelist = (
        frozenset(str(x).strip() for x in allowed_external_deps if str(x).strip())
        if allowed_external_deps is not None
        else DEFAULT_ALLOWED_EXTERNAL_RL_DEPS
    )

    # Resolve full transitive closure via synthetic root manifest
    synth_imports = ",\n".join(f'  "{m}@0.0.0"' for m in sorted(set(referenced_modules)))
    synth_mod = f'name = "bundle/root"\nversion = "0.1.0"\nimport {{\n{synth_imports}\n}}\n' if synth_imports else ""
    plan = resolve_offline_mooncakes_deps(
        synth_mod,
        cache_dir=cache_root,
        allowed_deps=eff_whitelist,
    )
    if not plan.ok:
        raise ValueError(f"Cannot build offline mooncakes bundle: {plan.error}")

    bundle_path = out_root / OFFLINE_BUNDLE_FILENAME
    manifest_path = out_root / OFFLINE_MANIFEST_FILENAME

    manifest_modules: list[dict[str, Any]] = []
    license_audits: list[ModuleLicenseAudit] = []
    archive_entries: list[tuple[str, bytes, int]] = []

    for mspec in plan.mounts:
        dep_dir = mspec.source_dir.resolve()
        mod_text = read_text_bom_safe(dep_dir / "moon.mod")

        # Gate A: `config_guard` zero hooks
        has_hooks, _any_ext_c, _sub_ext_c, hook_reason = audit_dep_dir_hooks_and_extern_c(
            dep_dir, mspec.module_name, bridge=bridge
        )
        if has_hooks:
            raise ValueError(
                f"Refusing to bundle dependency {mspec.module_name!r} with dangerous build hooks ({hook_reason})"
            )

        # Gate B: strict permissive SPDX license
        m_lic = _MOD_LICENSE_RE.search(mod_text)
        m_repo = _MOD_REPO_RE.search(mod_text)
        raw_spdx = (
            str(license_overrides[mspec.module_name]).strip()
            if license_overrides and mspec.module_name in license_overrides
            else (m_lic.group(1).strip() if m_lic else "")
        )
        if not raw_spdx or evaluate_spdx_expression(raw_spdx, policy) != "permissive":
            raise ValueError(
                f"Refusing to bundle non-permissive or unlicensed dependency {mspec.module_name!r} "
                f"(spdx={raw_spdx!r})"
            )
        norm_spdx = normalize_spdx_expression(raw_spdx, policy) or raw_spdx

        # Collect regular files deterministically (no symlinks, no excluded dirs)
        mod_files: list[tuple[str, bytes, int]] = []
        decontam_files: list[CandidateFileInput] = []
        copyright_lines: list[str] = []
        notice_text = ""
        notice_files: list[str] = []
        license_files: list[str] = []

        for fpath in iter_project_files(dep_dir):
            rel = fpath.relative_to(dep_dir).as_posix()
            parts = rel.split("/")
            if any(p in _BUNDLE_EXCLUDED_DIR_NAMES or p in (".", "..") for p in parts):
                continue
            raw_bytes = fpath.read_bytes()
            arc_name = f"{mspec.module_name}/{rel}"
            mod_files.append((arc_name, raw_bytes, 0o644))

            if rel.endswith(".mbt") and not rel.endswith(("_test.mbt", "_wbtest.mbt", "_bench.mbt")):
                decontam_files.append(
                    CandidateFileInput(rel_path=rel, content=read_text_bom_safe(fpath))
                )
            upper_name = fpath.name.upper()
            if upper_name.startswith(("LICENSE", "COPYING")):
                license_files.append(rel)
                for ln in read_text_bom_safe(fpath).splitlines():
                    if "copyright" in ln.lower() and len(copyright_lines) < 5:
                        copyright_lines.append(ln.strip())
            elif upper_name.startswith("NOTICE"):
                notice_files.append(rel)
                if not notice_text:
                    notice_text = read_text_bom_safe(fpath).strip()[:2000]

        # Gate C: Holdout decontamination check
        if decontam_index is not None and decontam_files:
            dres = decontam_index.audit_candidate(
                CandidatePackageInput(
                    candidate_id=f"offline_dep:{mspec.module_name}",
                    module_name=mspec.module_name,
                    repo_url=m_repo.group(1).strip() if m_repo else "",
                    files=tuple(decontam_files),
                ),
                quarantine_whole_package_on_file_hit=True,
            )
            if dres.contaminated:
                raise ValueError(
                    f"Refusing to bundle dependency {mspec.module_name!r} that failed holdout decontamination"
                )

        # Deterministic per-module content SHA-256
        mod_hasher = hashlib.sha256()
        for arc_name, raw_bytes, _mode in sorted(mod_files, key=lambda x: x[0]):
            mod_hasher.update(arc_name.encode("utf-8"))
            mod_hasher.update(b"\0")
            mod_hasher.update(hashlib.sha256(raw_bytes).digest())
            archive_entries.append((arc_name, raw_bytes, 0o644))

        manifest_modules.append(
            {
                "module": mspec.module_name,
                "version": mspec.version,
                "spdx_license": norm_spdx,
                "sha256": mod_hasher.hexdigest(),
                "file_count": len(mod_files),
            }
        )
        license_audits.append(
            ModuleLicenseAudit(
                module_name=mspec.module_name,
                version=mspec.version,
                declared_spdx=raw_spdx,
                normalized_spdx=norm_spdx,
                spdx_category="permissive",
                status="permissive",
                repository=m_repo.group(1).strip() if m_repo else "",
                license_files=sorted(license_files),
                notice_files=sorted(notice_files),
                copyright_lines=list(copyright_lines),
                notice_text=notice_text,
            )
        )

    # Write deterministic reproducible gzipped tarball (mtime=0, uid/gid=0, sorted entries)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
            for arc_name, raw_bytes, mode in sorted(archive_entries, key=lambda x: x[0]):
                ti = tarfile.TarInfo(name=arc_name)
                ti.size = len(raw_bytes)
                ti.mode = mode
                ti.mtime = 0
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                tf.addfile(ti, io.BytesIO(raw_bytes))

    bundle_bytes = buf.getvalue()
    bundle_sha256 = hashlib.sha256(bundle_bytes).hexdigest()
    bundle_path.write_bytes(bundle_bytes)

    manifest_payload = {
        "format_version": 1,
        "bundle_filename": OFFLINE_BUNDLE_FILENAME,
        "bundle_sha256": bundle_sha256,
        "modules": manifest_modules,
    }
    write_text_lf_nobom(
        manifest_path,
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
    )

    return OfflineMooncakesBundleResult(
        bundle_path=bundle_path,
        manifest_path=manifest_path,
        bundle_sha256=bundle_sha256,
        modules=tuple(manifest_modules),
        license_audits=tuple(license_audits),
    )


def _validate_safe_tar_member_path(raw_name: str) -> str:
    """Validate and normalize a tarball member path against ZipSlip / absolute / dot-segment attacks."""
    if not isinstance(raw_name, str) or not raw_name or "\x00" in raw_name:
        raise ValueError(f"Unsafe empty or NUL tarball member path: {raw_name!r}")
    if raw_name.startswith(("/", "\\")) or ":" in raw_name:
        raise ValueError(f"Unsafe absolute or drive-qualified tarball member path: {raw_name!r}")

    norm = raw_name.replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    norm = norm.rstrip("/")
    if not norm:
        return ""

    parts = norm.split("/")
    for idx, seg in enumerate(parts):
        if not seg or seg in (".", ".."):
            raise ValueError(f"Blocked path traversal in tarball member: {raw_name!r}")
        if idx < 2 and seg.startswith("."):
            raise ValueError(f"Blocked hidden top-level directory in tarball member: {raw_name!r}")
    return "/".join(parts)


def extract_offline_mooncakes_bundle_safe(
    bundle_path: Path,
    dest_dir: Path,
    *,
    manifest_path: Path | None = None,
    expected_sha256: str | None = None,
    require_manifest: bool = True,
) -> tuple[Path, frozenset[str]]:
    """Verify manifest SHA-256 and safely extract `offline_mooncakes_bundle.tar.gz` into `dest_dir`.

    Never calls bare `tarfile.extractall()`: validates EVERY member before extraction to block
    ZipSlip (`..`), absolute paths, symlinks, hardlinks, and device/FIFO nodes.
    Returns `(dest_resolved, verified_module_names)`.
    """
    bundle_res = Path(bundle_path).resolve()
    if not bundle_res.is_file():
        raise FileNotFoundError(f"Offline mooncakes bundle not found: {bundle_res}")

    eff_manifest_path = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else bundle_res.parent / OFFLINE_MANIFEST_FILENAME
    )
    manifest_modules: set[str] = set()
    manifest_sha = expected_sha256

    if eff_manifest_path.is_file():
        m_data = json.loads(read_text_bom_safe(eff_manifest_path))
        if not isinstance(m_data, Mapping):
            raise ValueError(f"Malformed offline mooncakes manifest: {eff_manifest_path}")
        raw_sha = str(m_data.get("bundle_sha256") or "").strip().lower()
        if not raw_sha and require_manifest and manifest_sha is None:
            raise ValueError(
                f"Offline mooncakes manifest missing required non-empty bundle_sha256: {eff_manifest_path}"
            )
        if raw_sha:
            if manifest_sha is not None and manifest_sha.strip().lower() != raw_sha:
                raise ValueError(
                    f"Manifest bundle_sha256 ({raw_sha}) disagrees with expected_sha256 ({manifest_sha})"
                )
            manifest_sha = raw_sha
        for entry in m_data.get("modules") or ():
            if isinstance(entry, Mapping):
                mname = str(entry.get("module") or "").strip()
                if not is_safe_dep_module_name(mname):
                    raise ValueError(f"Unsafe module name in manifest: {mname!r}")
                manifest_modules.add(mname)
    elif require_manifest and manifest_sha is None:
        raise FileNotFoundError(
            f"Missing required {OFFLINE_MANIFEST_FILENAME} alongside {bundle_res}"
        )

    actual_sha = sha256_file(bundle_res).lower()
    if manifest_sha is not None and actual_sha != manifest_sha.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for {bundle_res.name}: expected {manifest_sha}, got {actual_sha}"
        )

    dest_res = Path(dest_dir).resolve()
    dest_res.mkdir(parents=True, exist_ok=True)

    # First pass: validate EVERY tar member before writing a single byte to disk.
    validated_members: list[tuple[tarfile.TarInfo, str, Path]] = []
    extracted_modules: set[str] = set()
    with tarfile.open(bundle_res, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise ValueError(
                    f"Refusing symlink/hardlink entry in offline mooncakes bundle: {member.name!r}"
                )
            if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise ValueError(
                    f"Refusing special device/FIFO entry in offline mooncakes bundle: {member.name!r}"
                )
            if not (member.isfile() or member.isdir()):
                raise ValueError(
                    f"Refusing unsupported tar member type in offline mooncakes bundle: {member.name!r}"
                )
            rel_posix = _validate_safe_tar_member_path(member.name)
            if not rel_posix:
                continue
            parts = rel_posix.split("/")
            if len(parts) >= 2:
                mod_slug = f"{parts[0]}/{parts[1]}"
                if not is_safe_dep_module_name(mod_slug):
                    raise ValueError(f"Unsafe module path in bundle: {member.name!r}")
                if manifest_modules and mod_slug not in manifest_modules:
                    raise ValueError(
                        f"Bundle contains undeclared module {mod_slug!r} not in manifest"
                    )
                extracted_modules.add(mod_slug)

            target_path = (dest_res / PurePosixPath(rel_posix)).resolve()
            if target_path != dest_res and dest_res not in target_path.parents:
                raise ValueError(
                    f"Blocked Zip-Slip target escape in offline mooncakes bundle: {member.name!r}"
                )
            validated_members.append((member, rel_posix, target_path))

        # Second pass: stream validated regular files safely to `dest_res`
        for member, _rel_posix, target_path in validated_members:
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh:
                data = src_fh.read()
            target_path.write_bytes(data)

    if eff_manifest_path.is_file():
        write_text_lf_nobom(
            dest_res / OFFLINE_MANIFEST_FILENAME,
            read_text_bom_safe(eff_manifest_path),
        )

    final_mods = frozenset(manifest_modules or extracted_modules)
    return dest_res, final_mods


def resolve_or_extract_mooncakes_cache(
    mooncakes_cache_dir: Path | None = None,
    *,
    staging_or_parquet_dir: Path | None = None,
    extract_root: Path | None = None,
) -> tuple[Path | None, frozenset[str] | None]:
    """Locate or safely unpack an offline `.mooncakes/` cache for RLVR verification / training.

    Priority:
    1. Explicit `mooncakes_cache_dir`:
       - If a `.tar.gz` file, verifies SHA-256 and extracts safely into `extract_root`.
       - If a directory containing `offline_mooncakes_bundle.tar.gz` (and no unpacked
         module subdirs), verifies SHA-256 and extracts safely into `extract_root`.
       - Otherwise uses the directory directly (loading `offline_mooncakes_manifest.json`
         allowlist if present).
    2. Auto-detect `offline_mooncakes_bundle.tar.gz` under `staging_or_parquet_dir` or
       `staging_or_parquet_dir/rl_verifiable`.
    """
    def _unpack_bundle(bundle_file: Path) -> tuple[Path, frozenset[str]]:
        base_out = (
            Path(extract_root).resolve()
            if extract_root is not None
            else bundle_file.parent / ".extracted_mooncakes_cache"
        )
        # Re-use already extracted directory if bundle SHA matches sentinel
        sentinel = base_out / ".bundle_sha256"
        manifest_p = bundle_file.parent / OFFLINE_MANIFEST_FILENAME
        cur_sha = sha256_file(bundle_file).lower()
        if sentinel.is_file() and read_text_bom_safe(sentinel).strip().lower() == cur_sha:
            loaded_wl = load_manifest_allowed_modules(base_out)
            if loaded_wl is not None:
                return base_out, loaded_wl
        if base_out.exists():
            force_rmtree(base_out)
        extracted_dir, mods = extract_offline_mooncakes_bundle_safe(
            bundle_file,
            base_out,
            manifest_path=manifest_p if manifest_p.is_file() else None,
        )
        write_text_lf_nobom(sentinel, cur_sha + "\n")
        return extracted_dir, mods

    if mooncakes_cache_dir is not None:
        raw_p = Path(mooncakes_cache_dir).resolve()
        if raw_p.is_file() and raw_p.name.endswith((".tar.gz", ".tgz")):
            return _unpack_bundle(raw_p)
        if raw_p.is_dir():
            nested_bundle = raw_p / OFFLINE_BUNDLE_FILENAME
            has_unpacked_mod = any(
                (p / "moon.mod").is_file()
                for p in raw_p.iterdir()
                if p.is_dir() and not p.is_symlink()
            ) or any(
                (sub / "moon.mod").is_file()
                for p in raw_p.iterdir()
                if p.is_dir() and not p.is_symlink()
                for sub in p.iterdir()
                if sub.is_dir() and not sub.is_symlink()
            )
            if nested_bundle.is_file() and not has_unpacked_mod:
                return _unpack_bundle(nested_bundle)
            return raw_p, load_manifest_allowed_modules(raw_p)
        raise FileNotFoundError(f"Configured mooncakes_cache_dir not found: {raw_p}")

    if staging_or_parquet_dir is not None:
        st_root = Path(staging_or_parquet_dir).resolve()
        for cand_bundle in (
            st_root / "rl_verifiable" / OFFLINE_BUNDLE_FILENAME,
            st_root / OFFLINE_BUNDLE_FILENAME,
        ):
            if cand_bundle.is_file():
                return _unpack_bundle(cand_bundle)

    return None, None


def parse_allowed_external_deps_arg(
    raw_value: str | Path | None,
) -> frozenset[str] | None:
    """Parse an external-dep allowlist from a JSON file path or comma-separated string.

    JSON files may contain a list of module names (or `{ "module": ... }` entries) or a
    mapping with `safe_allowed_external_deps`, `allowed_external_deps`, or `modules`.
    """
    if raw_value is None:
        return None
    raw_str = str(raw_value).strip()
    if not raw_str:
        return None
    cand_path = Path(raw_str)
    if cand_path.is_file():
        loaded_wl = json.loads(read_text_bom_safe(cand_path))
        if isinstance(loaded_wl, Mapping):
            wl_items = (
                loaded_wl.get("safe_allowed_external_deps")
                or loaded_wl.get("allowed_external_deps")
                or loaded_wl.get("modules")
                or ()
            )
        elif isinstance(loaded_wl, list):
            wl_items = loaded_wl
        else:
            wl_items = ()
        return frozenset(
            str(item.get("module") if isinstance(item, Mapping) else item).strip()
            for item in wl_items
            if (isinstance(item, Mapping) and item.get("module"))
            or (isinstance(item, str) and item.strip())
        )
    return frozenset(tok.strip() for tok in raw_str.split(",") if tok.strip())


__all__ = [
    "DEFAULT_ALLOWED_EXTERNAL_RL_DEPS",
    "MountedDepSpec",
    "OFFLINE_BUNDLE_FILENAME",
    "OFFLINE_MANIFEST_FILENAME",
    "OfflineDepMetadata",
    "OfflineMooncakesBundleResult",
    "ParsedModDeps",
    "ResolvedDepsPlan",
    "audit_dep_dir_hooks_and_extern_c",
    "build_offline_dep_store_index",
    "build_offline_mooncakes_bundle",
    "collect_referenced_external_deps",
    "extract_offline_mooncakes_bundle_safe",
    "find_cached_dep_dir",
    "is_safe_dep_module_name",
    "load_manifest_allowed_modules",
    "parse_allowed_external_deps_arg",
    "parse_moon_mod_external_deps",
    "parse_moon_pkg_imported_paths",
    "resolve_offline_mooncakes_deps",
    "resolve_or_extract_mooncakes_cache",
    "sync_worker_mooncakes_mount",
    "unmount_worker_mooncakes",
]
