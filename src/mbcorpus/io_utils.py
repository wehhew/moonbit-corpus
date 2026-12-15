"""BOM-safe UTF-8 I/O, symlink-materializing extraction, and source tree discovery."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".mooncakes",
        "_build",
        ".moonagent",
        "target",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
    }
)

TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".mbt",
        ".mbti",
        ".mbtx",
        ".md",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".txt",
        "moon.mod",
        "moon.pkg",
        "moon.work",
    }
)


def read_text_bom_safe(path: Path) -> str:
    """Read UTF-8 text stripping any leading 3-byte UTF-8 BOM and normalizing CRLF -> LF."""
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def write_text_lf_nobom(path: Path, content: str) -> None:
    """Atomically write UTF-8 text WITHOUT BOM and WITH Unix LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(normalized.encode("utf-8"))
            fh.flush()
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def normalize_file_in_place(path: Path) -> str:
    """Strip UTF-8 BOM and normalize line endings to LF in place; returns normalized text.

    Avoids redundant temp-file rewrites when the file is already clean UTF-8 without BOM or CR.
    """
    raw = path.read_bytes()
    has_bom = raw.startswith(b"\xef\xbb\xbf")
    has_cr = b"\r" in raw
    if not has_bom and not has_cr:
        return raw.decode("utf-8", errors="replace")
    if has_bom:
        raw = raw[3:]
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    write_text_lf_nobom(path, text)
    return text


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for row in rows:
        encoded = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        # Escape Unicode line separators that could split a JSONL record in downstream readers
        encoded = (
            encoded.replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
            .replace("\u0085", "\\u0085")
        )
        lines.append(encoded)
    payload = ("\n".join(lines) + "\n") if lines else ""
    write_text_lf_nobom(path, payload)
    return len(lines)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    text = read_text_bom_safe(path)
    out: list[dict[str, Any]] = []
    # Split strictly on LF (`\n`), NOT `str.splitlines()`, so valid JSON strings
    # containing Unicode line/paragraph separators (\u0085, \u2028, \u2029, \f, \v)
    # are never severed across lines.
    for line in text.split("\n"):
        s = line.strip()
        if s:
            out.append(json.loads(s))
    return out


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    return stat.S_ISLNK(mode)


def extract_zip_safe(zip_path: Path, dest_dir: Path, normalize_text: bool = True) -> list[Path]:
    """Safely extract a zip archive on Windows:
    - Blocks Zip-Slip (`..` / absolute paths).
    - Materializes POSIX symlinks inside archives as regular files (avoids WinError 1314).
    - Strips UTF-8 BOM and normalizes LF on MoonBit source/config files.
    """
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"Not a valid zip archive (possible HTML SPA response): {zip_path}")

    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    deferred_symlinks: list[tuple[Path, str]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            rel_str = info.filename.replace("\\", "/").lstrip("/")
            if not rel_str:
                continue
            target = (dest_resolved / rel_str).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise ValueError(f"Blocked Zip-Slip path traversal in {zip_path}: {info.filename!r}")

            if info.is_dir() or info.filename.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue

            if _is_zip_symlink(info):
                link_target = zf.read(info).decode("utf-8", errors="replace").strip()
                deferred_symlinks.append((target, link_target))
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            raw = zf.read(info)
            is_text = (
                target.name in TEXT_EXTENSIONS
                or target.suffix.lower() in TEXT_EXTENSIONS
            )
            if normalize_text and is_text and b"\x00" not in raw[:4096]:
                if raw.startswith(b"\xef\xbb\xbf"):
                    raw = raw[3:]
                txt = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
                write_text_lf_nobom(target, txt)
            else:
                target.write_bytes(raw)
            extracted.append(target)

    for link_path, link_target_rel in deferred_symlinks:
        candidate = (link_path.parent / link_target_rel).resolve()
        if candidate != dest_resolved and dest_resolved not in candidate.parents:
            continue
        if candidate.is_file():
            link_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(candidate, link_path)
            extracted.append(link_path)

    return extracted


def iter_project_files(
    root: Path,
    suffixes: tuple[str, ...] | None = None,
    filenames: tuple[str, ...] | None = None,
) -> Iterator[Path]:
    """Walk a MoonBit module/repo hard-excluding `.mooncakes`, `_build`, `.git`, etc."""
    root_resolved = root.resolve()
    for dirpath, dirnames, files in os.walk(root_resolved, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIRS)
        cur_dir = Path(dirpath)
        for fname in sorted(files):
            fpath = cur_dir / fname
            if fpath.is_symlink():
                continue
            if suffixes is None and filenames is None:
                yield fpath
                continue
            if filenames and fname in filenames:
                yield fpath
                continue
            if suffixes and any(fname.endswith(sfx) for sfx in suffixes):
                yield fpath


def _is_link_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        if hasattr(path, "is_junction") and path.is_junction():
            return True
    except OSError:
        return False
    return False


def force_rmtree(path: Path) -> None:
    """Remove directory tree on Windows and POSIX even when read-only attributes are present.

    Safely unlinks symlinks and Windows directory junctions WITHOUT descending into or
    modifying their targets (protecting read-only shared caches such as `.mooncakes/`).
    """
    if not path.exists() and not _is_link_or_junction(path):
        return

    if _is_link_or_junction(path):
        if os.name == "nt" and hasattr(path, "is_junction") and path.is_junction():
            os.rmdir(path)
        else:
            path.unlink()
        return

    # Pre-pass: unlink nested symlinks/junctions safely and restore user write/exec bits
    # ONLY on real regular directories and files.
    try:
        os.chmod(path, stat.S_IRWXU)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(path, topdown=True, followlinks=False):
        try:
            os.chmod(dirpath, stat.S_IRWXU)
        except OSError:
            pass
        kept_dirnames: list[str] = []
        for dname in dirnames:
            dpath = Path(dirpath) / dname
            if _is_link_or_junction(dpath):
                try:
                    if os.name == "nt" and hasattr(dpath, "is_junction") and dpath.is_junction():
                        os.rmdir(dpath)
                    else:
                        dpath.unlink()
                except OSError:
                    pass
                continue
            kept_dirnames.append(dname)
            try:
                os.chmod(dpath, stat.S_IRWXU)
            except OSError:
                pass
        dirnames[:] = kept_dirnames
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if fpath.is_symlink():
                try:
                    fpath.unlink()
                except OSError:
                    pass
                continue
            try:
                os.chmod(fpath, stat.S_IWRITE | stat.S_IREAD)
            except OSError:
                pass

    def _onerror(func: Any, p: str, _exc_info: Any) -> None:
        try:
            pp = Path(p)
            if _is_link_or_junction(pp):
                if os.name == "nt" and hasattr(pp, "is_junction") and pp.is_junction():
                    os.rmdir(pp)
                else:
                    pp.unlink()
                return
            parent = os.path.dirname(p)
            if parent:
                os.chmod(parent, stat.S_IRWXU)
            mode = stat.S_IRWXU if os.path.isdir(p) else (stat.S_IWRITE | stat.S_IREAD)
            os.chmod(p, mode)
            func(p)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_onerror)
