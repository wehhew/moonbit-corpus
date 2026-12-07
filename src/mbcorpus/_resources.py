"""Persistent on-disk resource resolution for source checkouts and installed wheels.

Enforces two core invariants:
1. **Single source-first invariant**: whenever a live source checkout containing
   `mbt_core/moon.mod` (or `pyproject.toml` + `configs/`) is present, source configs
   and locally built `mbt_core/_build/.../main.wasm` always take precedence over any
   bundled wheel artifact.
2. **Persistent read-only disk paths**: bundled `configs/*.yaml|json` and `main.wasm`
   always resolve to persistent on-disk `Path` objects safe for `moon`/`moonrun`
   subprocesses (never returning a temporary path invalidated when `as_file()` exits),
   and runtime scratch directories fall back to `tempfile.gettempdir()` instead of
   writing into read-only `site-packages` or `configs/`.
"""

from __future__ import annotations

import atexit
from importlib import resources as importlib_resources
from pathlib import Path
import tempfile
import threading
from typing import Any

from mbcorpus.io_utils import force_rmtree, write_text_lf_nobom

BUNDLED_CONFIG_FILENAMES: tuple[str, ...] = (
    "community_sources.yaml",
    "empty_wasm_policy.json",
    "holdout_benchmarks.yaml",
    "licenses.yaml",
    "pipeline.yaml",
    "sources.yaml",
)

_TEMP_LOCK = threading.Lock()
_PERSISTENT_TEMP_ROOT: Path | None = None
_EXTRACTED_CACHE: dict[str, Path] = {}


def _cleanup_persistent_temp_root() -> None:
    global _PERSISTENT_TEMP_ROOT
    root = _PERSISTENT_TEMP_ROOT
    _PERSISTENT_TEMP_ROOT = None
    _EXTRACTED_CACHE.clear()
    if root is not None and root.exists():
        force_rmtree(root)


def _get_persistent_temp_root() -> Path:
    global _PERSISTENT_TEMP_ROOT
    if _PERSISTENT_TEMP_ROOT is not None and _PERSISTENT_TEMP_ROOT.is_dir():
        return _PERSISTENT_TEMP_ROOT
    created = Path(tempfile.mkdtemp(prefix="mbcorpus_resources_")).resolve()
    _PERSISTENT_TEMP_ROOT = created
    atexit.register(_cleanup_persistent_temp_root)
    return created


def find_source_repo_root() -> Path | None:
    """Return the repository root when running from a source checkout, else `None`."""
    try:
        cand = Path(__file__).resolve().parents[2]
    except IndexError:
        return None
    if (cand / "mbt_core" / "moon.mod").is_file():
        return cand
    if (cand / "pyproject.toml").is_file() and (cand / "configs").is_dir():
        return cand
    return None


def find_mbt_core_source_dir(repo_root: Path | None = None) -> Path | None:
    """Return `mbt_core/` directory ONLY if `mbt_core/moon.mod` exists on disk."""
    if repo_root is not None:
        cand = Path(repo_root).resolve() / "mbt_core"
        return cand if (cand / "moon.mod").is_file() else None
    src_root = find_source_repo_root()
    if src_root is None:
        return None
    cand = src_root / "mbt_core"
    return cand if (cand / "moon.mod").is_file() else None


def is_writable_directory(path: Path) -> bool:
    """Test whether `path` (or its nearest existing ancestor) is genuinely writable."""
    probe_dir = path.resolve()
    while not probe_dir.exists():
        parent = probe_dir.parent
        if parent == probe_dir:
            return False
        probe_dir = parent
    if not probe_dir.is_dir():
        return False
    try:
        with tempfile.NamedTemporaryFile(dir=probe_dir, prefix=".mbcorpus_write_probe_", delete=True):
            pass
        return True
    except OSError:
        return False


def is_writable_source_checkout(repo_root: Path | None = None) -> bool:
    """Return `True` only when `repo_root` is a real, writable source repository checkout."""
    root = Path(repo_root).resolve() if repo_root is not None else find_source_repo_root()
    if root is None:
        return False
    has_source_markers = (root / "mbt_core" / "moon.mod").is_file() or (
        (root / "pyproject.toml").is_file() and (root / "configs").is_dir()
    )
    if not has_source_markers:
        return False
    probe_target = root / "data" if (root / "data").exists() else root
    return is_writable_directory(probe_target)


def default_work_pool_dir(
    repo_root: Path | None = None,
    *,
    relative_subpath: str | Path = Path("data") / "work_pool",
) -> Path:
    """Resolve a writable work-pool base directory, falling back to temp outside writable checkouts."""
    if repo_root is not None and is_writable_source_checkout(repo_root):
        return (Path(repo_root).resolve() / relative_subpath).resolve()
    if repo_root is None:
        src = find_source_repo_root()
        if src is not None and is_writable_source_checkout(src):
            return (src / relative_subpath).resolve()
    return (Path(tempfile.gettempdir()) / "mbcorpus_work_pool").resolve()


def _materialize_traversable(cache_key: str, rel_subpath: str, traversable: Any) -> Path:
    """Return a persistent on-disk `Path` for a package resource (zero copy for unpacked wheels)."""
    if isinstance(traversable, Path) and traversable.is_file():
        return traversable.resolve()

    with _TEMP_LOCK:
        cached = _EXTRACTED_CACHE.get(cache_key)
        if cached is not None and cached.is_file():
            return cached
        root = _get_persistent_temp_root()
        dest = (root / rel_subpath).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(traversable.read_bytes())
        _EXTRACTED_CACHE[cache_key] = dest
        return dest


def get_config_path(filename: str) -> Path:
    """Resolve a bundled `configs/<filename>` file as a persistent on-disk read-only `Path`.

    Prefers the live source checkout `configs/<filename>` when present; otherwise falls back
    to the wheel-bundled `mbcorpus/_bundled/configs/<filename>` resource.
    """
    clean = filename.strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"Invalid config filename: {filename!r}")

    src_root = find_source_repo_root()
    if src_root is not None:
        src_cfg = src_root / "configs" / clean
        if src_cfg.is_file():
            return src_cfg.resolve()

    try:
        res = importlib_resources.files("mbcorpus").joinpath("_bundled", "configs", clean)
        if res.is_file():
            return _materialize_traversable(f"config:{clean}", f"configs/{clean}", res)
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        pass

    raise FileNotFoundError(
        f"Configuration resource {clean!r} not found in source checkout or installed package data."
    )


def get_empty_wasm_policy_path() -> Path:
    """Return a persistent read-only path to `empty_wasm_policy.json` (`{}`).

    Never attempts to write into `configs/` or `site-packages/`. If the bundled policy
    file is somehow absent, materializes `{}` inside the process-persistent temp directory.
    """
    try:
        return get_config_path("empty_wasm_policy.json")
    except FileNotFoundError:
        with _TEMP_LOCK:
            cached = _EXTRACTED_CACHE.get("fallback:empty_wasm_policy.json")
            if cached is not None and cached.is_file():
                return cached
            dest = (_get_persistent_temp_root() / "configs" / "empty_wasm_policy.json").resolve()
            write_text_lf_nobom(dest, "{}\n")
            _EXTRACTED_CACHE["fallback:empty_wasm_policy.json"] = dest
            return dest


def get_bundled_mbt_core_wasm() -> Path | None:
    """Return a persistent on-disk path to the wheel-bundled `mbt_core` `main.wasm`, or `None`."""
    try:
        res = importlib_resources.files("mbcorpus").joinpath("_bundled", "mbt_core", "main.wasm")
        if res.is_file():
            return _materialize_traversable("mbt_core:main.wasm", "mbt_core/main.wasm", res)
    except (FileNotFoundError, ModuleNotFoundError, OSError):
        pass
    return None
