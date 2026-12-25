"""High-throughput JSONL bridge to the native MoonBit 1.0 semantic engine (`mbt_core`)."""

from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from mbcorpus._resources import (
    find_mbt_core_source_dir,
    find_source_repo_root,
    get_bundled_mbt_core_wasm,
    get_config_path,
)
from mbcorpus.io_utils import read_text_bom_safe, write_jsonl
from mbcorpus.toolchain.win_job import run_bounded_subprocess

DEFAULT_MOONC_VERSION: str = "v1.0.0-rc2+ca74ebe6d"

_TOOLCHAIN_VERSION_LOCK = threading.Lock()
_CACHED_LIVE_TOOLCHAIN_VERSIONS: dict[str, str] | None = None
_MOON_VER_ALL_RE = re.compile(r"(?m)^(moon|moonc|moonrun)\s+(\S+)")

_MBT_CORE_SKIP_DIRS: frozenset[str] = frozenset(
    {"_build", ".mooncakes", ".git", "target", "__pycache__"}
)
_BUILT_WASM_CACHE_LOCK = threading.Lock()
_BUILT_WASM_PATH_LOCKS: dict[Path, threading.Lock] = {}
# Maps (resolved_source_core, str(moon_bin)) -> (src_sig_hex, max_src_mtime_ns, wasm_path, wasm_mtime_ns, wasm_size)
_BUILT_WASM_CACHE: dict[tuple[Path, str], tuple[str, int, Path, int, int]] = {}


def clear_mbt_core_build_cache() -> None:
    """Clear the process-level `mbt_core` Wasm build cache (primarily for testing)."""
    with _BUILT_WASM_CACHE_LOCK:
        _BUILT_WASM_CACHE.clear()


def _get_source_build_lock(source_mbt_core: Path) -> threading.Lock:
    resolved = source_mbt_core.resolve()
    with _BUILT_WASM_CACHE_LOCK:
        lock = _BUILT_WASM_PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _BUILT_WASM_PATH_LOCKS[resolved] = lock
        return lock


def _compute_mbt_core_source_signature(source_mbt_core: Path) -> tuple[str, int]:
    """Compute a fast deterministic mtime+size signature for all source/config files under `mbt_core`."""
    hasher = hashlib.sha256()
    max_mtime_ns = 0
    entries: list[tuple[str, int, int]] = []
    root_str = str(source_mbt_core)
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames[:] = sorted(d for d in dirnames if d not in _MBT_CORE_SKIP_DIRS)
        rel_dir = os.path.relpath(dirpath, root_str)
        for fname in sorted(filenames):
            full_path = os.path.join(dirpath, fname)
            try:
                st = os.stat(full_path)
            except OSError:
                continue
            rel_posix = (
                fname if rel_dir == "." else f"{rel_dir.replace(os.sep, '/')}/{fname}"
            )
            mtime_ns = int(st.st_mtime_ns)
            size = int(st.st_size)
            if mtime_ns > max_mtime_ns:
                max_mtime_ns = mtime_ns
            entries.append((rel_posix, mtime_ns, size))

    entries.sort()
    for rel_posix, mtime_ns, size in entries:
        hasher.update(f"{rel_posix}\0{mtime_ns}\0{size}\n".encode("utf-8"))
    return hasher.hexdigest(), max_mtime_ns


def clear_toolchain_version_cache() -> None:
    """Clear the cached live toolchain version probe (primarily for testing)."""
    global _CACHED_LIVE_TOOLCHAIN_VERSIONS
    with _TOOLCHAIN_VERSION_LOCK:
        _CACHED_LIVE_TOOLCHAIN_VERSIONS = None


def _load_sources_yaml_toolchain_fallback(sources_yaml: Path | None = None) -> dict[str, str]:
    import yaml

    cfg_path = sources_yaml or get_config_path("sources.yaml")
    if cfg_path.is_file():
        try:
            cfg = yaml.safe_load(read_text_bom_safe(cfg_path)) or {}
            tc = cfg.get("toolchain") or {}
            out: dict[str, str] = {}
            if tc.get("moon_version"):
                out["moon_version"] = str(tc["moon_version"]).strip()
            if tc.get("moonc_version"):
                out["moonc_version"] = str(tc["moonc_version"]).strip()
            if tc.get("moonrun_version"):
                out["moonrun_version"] = str(tc["moonrun_version"]).strip()
            return out
        except Exception:
            pass
    return {}


def _probe_live_toolchain_versions_raw(*, use_cache: bool = True) -> dict[str, str]:
    global _CACHED_LIVE_TOOLCHAIN_VERSIONS
    if use_cache:
        with _TOOLCHAIN_VERSION_LOCK:
            if _CACHED_LIVE_TOOLCHAIN_VERSIONS is not None:
                return dict(_CACHED_LIVE_TOOLCHAIN_VERSIONS)

    detected: dict[str, str] = {}
    moon_bin: Path | None = None
    try:
        moon_bin, _ = find_moon_binaries()
        res = run_bounded_subprocess([str(moon_bin), "version", "--all"], timeout_sec=5.0)
        if res.returncode == 0 and res.stdout.strip():
            for m in _MOON_VER_ALL_RE.finditer(res.stdout):
                tool_name = m.group(1).strip()
                ver_val = m.group(2).strip()
                if tool_name == "moon":
                    detected["moon_version"] = ver_val
                elif tool_name == "moonc":
                    detected["moonc_version"] = ver_val
                elif tool_name == "moonrun":
                    detected["moonrun_version"] = ver_val
    except (FileNotFoundError, OSError):
        pass

    if "moonc_version" not in detected:
        moonc_str = shutil.which("moonc")
        moonc_bin: Path | None = Path(moonc_str) if moonc_str else None
        if moonc_bin is None and moon_bin is not None:
            cand = moon_bin.parent / (
                "moonc.exe" if (moon_bin.parent / "moonc.exe").exists() else "moonc"
            )
            if cand.exists():
                moonc_bin = cand
        if moonc_bin is not None and moonc_bin.exists():
            res_c = run_bounded_subprocess([str(moonc_bin), "-v"], timeout_sec=5.0)
            if res_c.returncode == 0 and res_c.stdout.strip():
                line = res_c.stdout.strip().splitlines()[0].strip()
                if line.startswith("moonc "):
                    line = line[len("moonc ") :].strip()
                ver = line.split(" (", 1)[0].strip()
                if ver:
                    detected["moonc_version"] = ver

    if detected and use_cache:
        with _TOOLCHAIN_VERSION_LOCK:
            _CACHED_LIVE_TOOLCHAIN_VERSIONS = dict(detected)
    return detected


def detect_live_toolchain_versions(
    *,
    sources_yaml: Path | None = None,
    use_cache: bool = True,
) -> dict[str, str]:
    """Dynamically probe live `moon` / `moonc` / `moonrun` versions via `moon version --all`
    (with `moonc -v` fallback), falling back to `configs/sources.yaml` only if binaries are absent.
    """
    detected = _probe_live_toolchain_versions_raw(use_cache=use_cache)
    fallback = _load_sources_yaml_toolchain_fallback(sources_yaml)
    return {
        "moon_version": detected.get("moon_version") or fallback.get("moon_version") or "",
        "moonc_version": (
            detected.get("moonc_version")
            or fallback.get("moonc_version")
            or DEFAULT_MOONC_VERSION
        ),
        "moonrun_version": detected.get("moonrun_version") or fallback.get("moonrun_version") or "",
    }


def detect_live_moonc_version(
    *,
    sources_yaml: Path | None = None,
    fallback: str | None = None,
    use_cache: bool = True,
) -> str:
    """Return live `moonc` version string, falling back to `fallback` or `configs/sources.yaml`."""
    detected = _probe_live_toolchain_versions_raw(use_cache=use_cache)
    live = detected.get("moonc_version", "").strip()
    if live:
        return live
    if fallback:
        return fallback
    cfg_fb = _load_sources_yaml_toolchain_fallback(sources_yaml)
    return cfg_fb.get("moonc_version") or DEFAULT_MOONC_VERSION


def find_moon_binaries() -> tuple[Path, Path]:
    """Locate `moon` and `moonrun` executables."""
    moon_str = shutil.which("moon")
    moonrun_str = shutil.which("moonrun")
    home_bin = Path.home() / ".moon" / "bin"
    moon_path = Path(moon_str) if moon_str else (home_bin / ("moon.exe" if (home_bin / "moon.exe").exists() else "moon"))
    moonrun_path = Path(moonrun_str) if moonrun_str else (home_bin / ("moonrun.exe" if (home_bin / "moonrun.exe").exists() else "moonrun"))
    if not moon_path.exists():
        raise FileNotFoundError(f"MoonBit `moon` CLI not found at {moon_path}")
    if not moonrun_path.exists():
        raise FileNotFoundError(f"MoonBit `moonrun` runtime not found at {moonrun_path}")
    return moon_path, moonrun_path


def find_moonc_prove_binary() -> Path | None:
    """Locate optional MoonBit 1.0 RC3+ `moonc-prove` formal verification binary, if installed."""
    direct = shutil.which("moonc-prove")
    if direct:
        p = Path(direct)
        if p.is_file():
            return p
    home_bin = Path.home() / ".moon" / "bin"
    for name in ("moonc-prove.exe", "moonc-prove"):
        cand = home_bin / name
        if cand.is_file():
            return cand
    return None


class MbtCoreBridge:
    """Compiles `mbt_core` once to Wasm and executes batch JSONL requests via `moonrun`."""

    def __init__(self, repo_root: Path | None = None, *, cache_capacity: int = 4096) -> None:
        resolved_root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else (find_source_repo_root() or Path(__file__).resolve().parents[2]).resolve()
        )
        self.repo_root = resolved_root
        self.mbt_core_dir = self.repo_root / "mbt_core"
        self.moon_bin, self.moonrun_bin = find_moon_binaries()
        self._wasm_path: Path | None = None
        self._build_lock = threading.Lock()
        self._cache_capacity = max(0, cache_capacity)
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str, str, bool, int], dict[str, Any]] = OrderedDict()

    @staticmethod
    def _make_cache_key(req: dict[str, Any]) -> tuple[str, str, str, bool, int]:
        op = str(req.get("op") or "")
        fname = str(req.get("filename") or "")
        content = str(req.get("content") or "")
        digest = hashlib.sha256(content.encode("utf-8", errors="surrogatepass")).hexdigest()
        allow_abort = bool(req.get("allow_abort", False))
        seed = int(req.get("seed", 0))
        return (op, fname, digest, allow_abort, seed)

    def ensure_built(self) -> Path:
        if self._wasm_path and self._wasm_path.exists():
            return self._wasm_path

        with self._build_lock:
            if self._wasm_path and self._wasm_path.exists():
                return self._wasm_path

            # Single source-first invariant: whenever `mbt_core/moon.mod` exists on disk,
            # always compile/use the live local build rather than shadowing source edits
            # with any bundled wheel binary.
            source_mbt_core = find_mbt_core_source_dir(self.repo_root)
            if source_mbt_core is not None:
                resolved_core = source_mbt_core.resolve()
                cache_key = (resolved_core, str(self.moon_bin))
                source_lock = _get_source_build_lock(resolved_core)
                with source_lock:
                    src_sig, max_src_mtime_ns = _compute_mbt_core_source_signature(resolved_core)
                    with _BUILT_WASM_CACHE_LOCK:
                        cached_entry = _BUILT_WASM_CACHE.get(cache_key)
                    if cached_entry is not None:
                        c_sig, _c_max_src, c_wasm, c_wasm_mtime_ns, c_wasm_size = cached_entry
                        if c_sig == src_sig and c_wasm.is_file():
                            try:
                                w_stat = c_wasm.stat()
                                if (
                                    int(w_stat.st_mtime_ns) == c_wasm_mtime_ns
                                    and int(w_stat.st_size) == c_wasm_size
                                    and int(w_stat.st_mtime_ns) >= max_src_mtime_ns
                                ):
                                    self._wasm_path = c_wasm
                                    return self._wasm_path
                            except OSError:
                                pass

                    candidates = [
                        resolved_core / "_build" / "wasm" / "release" / "build" / "cmd" / "main" / "main.wasm",
                        resolved_core / "_build" / "wasm" / "debug" / "build" / "cmd" / "main" / "main.wasm",
                    ]
                    res = run_bounded_subprocess(
                        [str(self.moon_bin), "-C", str(resolved_core), "build", "--target", "wasm", "--release"],
                        timeout_sec=60.0,
                    )
                    if res.returncode != 0:
                        raise RuntimeError(
                            f"Failed to build mbt_core (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
                        )
                    built_wasm: Path | None = None
                    for cand in candidates:
                        if cand.exists():
                            built_wasm = cand.resolve()
                            break
                    if built_wasm is None:
                        found = list((resolved_core / "_build").rglob("main.wasm"))
                        if not found:
                            raise FileNotFoundError(
                                f"Built mbt_core but could not locate main.wasm under {resolved_core / '_build'}"
                            )
                        built_wasm = found[0].resolve()

                    try:
                        w_stat = built_wasm.stat()
                        with _BUILT_WASM_CACHE_LOCK:
                            _BUILT_WASM_CACHE[cache_key] = (
                                src_sig,
                                max_src_mtime_ns,
                                built_wasm,
                                int(w_stat.st_mtime_ns),
                                int(w_stat.st_size),
                            )
                    except OSError:
                        pass

                    self._wasm_path = built_wasm
                    return self._wasm_path

            # Installed wheel fallback (no `mbt_core/moon.mod` source checkout present):
            bundled_wasm = get_bundled_mbt_core_wasm()
            if bundled_wasm is not None and bundled_wasm.is_file():
                self._wasm_path = bundled_wasm
                return self._wasm_path

            raise FileNotFoundError(
                f"Neither source mbt_core ({self.mbt_core_dir / 'moon.mod'}) nor bundled "
                "mbcorpus/_bundled/mbt_core/main.wasm was found."
            )

    def execute_batch(self, requests: list[dict[str, Any]], timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        if not requests:
            return []

        if self._cache_capacity <= 0:
            return self._execute_uncached_batch(requests, timeout_sec=timeout_sec)

        results: list[dict[str, Any] | None] = [None] * len(requests)
        miss_reqs: list[dict[str, Any]] = []
        miss_keys: list[tuple[str, str, str, bool, int]] = []
        pending_by_key: dict[tuple[str, str, str, bool, int], list[tuple[int, dict[str, Any]]]] = {}

        with self._cache_lock:
            for idx, req in enumerate(requests):
                ck = self._make_cache_key(req)
                cached = self._cache.get(ck)
                if cached is not None:
                    self._cache.move_to_end(ck)
                    hit = copy.deepcopy(cached)
                    if "id" in req:
                        hit["id"] = req["id"]
                    results[idx] = hit
                elif ck in pending_by_key:
                    pending_by_key[ck].append((idx, req))
                else:
                    pending_by_key[ck] = [(idx, req)]
                    miss_reqs.append(req)
                    miss_keys.append(ck)

        if miss_reqs:
            computed = self._execute_uncached_batch(miss_reqs, timeout_sec=timeout_sec)
            with self._cache_lock:
                for ck, resp in zip(miss_keys, computed, strict=True):
                    waiters = pending_by_key[ck]
                    for w_pos, (orig_idx, orig_req) in enumerate(waiters):
                        item = resp if w_pos == 0 else copy.deepcopy(resp)
                        if "id" in orig_req:
                            item["id"] = orig_req["id"]
                        results[orig_idx] = item
                    if resp.get("ok"):
                        self._cache[ck] = copy.deepcopy(resp)
                        self._cache.move_to_end(ck)
                        while len(self._cache) > self._cache_capacity:
                            self._cache.popitem(last=False)

        return [r for r in results if r is not None]

    @staticmethod
    def _parse_bridge_jsonl_lines(
        out_jsonl: Path,
        chunk: list[dict[str, Any]],
        *,
        chunk_idx: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Parse `mbt_core` JSONL output strictly on LF with per-line diagnostics & fault tolerance.

        Returns `(responses, had_error)`. If any single line fails `json.loads`, returns an
        explicit `{id, ok: False, error}` record with rich context instead of crashing the batch.
        """
        raw_text = read_text_bom_safe(out_jsonl)
        non_empty_lines = [ln.strip() for ln in raw_text.split("\n") if ln.strip()]
        if len(non_empty_lines) != len(chunk):
            return [], True

        parsed: list[dict[str, Any]] = []
        had_error = False
        for line_idx, (raw_line, req) in enumerate(zip(non_empty_lines, chunk)):
            try:
                obj = json.loads(raw_line)
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
                parsed.append(obj)
            except (json.JSONDecodeError, ValueError) as exc:
                had_error = True
                snippet = raw_line[:160].replace("\n", "\\n")
                parsed.append(
                    {
                        "id": str(req.get("id") or line_idx),
                        "ok": False,
                        "error": (
                            f"bridge_json_decode_error(chunk={chunk_idx}, line={line_idx + 1}, "
                            f"op={req.get('op')!r}, filename={req.get('filename')!r}): "
                            f"{exc}; preview={snippet!r}"
                        ),
                    }
                )
        return parsed, had_error

    def _run_single_chunk_subprocess(
        self,
        wasm_bin: Path,
        chunk: list[dict[str, Any]],
        tmp: Path,
        *,
        tag: str,
        chunk_idx: int,
        timeout_sec: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        in_jsonl = tmp / f"req_{tag}.jsonl"
        out_jsonl = tmp / f"resp_{tag}.jsonl"
        try:
            write_jsonl(in_jsonl, chunk)
            res = run_bounded_subprocess(
                [str(self.moonrun_bin), str(wasm_bin), str(in_jsonl), str(out_jsonl)],
                timeout_sec=timeout_sec,
            )
            if res.returncode != 0 or not out_jsonl.exists():
                raise RuntimeError(
                    f"mbt_core execution failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
                )
            return self._parse_bridge_jsonl_lines(out_jsonl, chunk, chunk_idx=chunk_idx)
        finally:
            in_jsonl.unlink(missing_ok=True)
            out_jsonl.unlink(missing_ok=True)

    def _execute_uncached_batch(
        self,
        requests: list[dict[str, Any]],
        timeout_sec: float = 30.0,
        *,
        max_chunk_items: int = 256,
        max_chunk_chars: int = 512_000,
    ) -> list[dict[str, Any]]:
        if not requests:
            return []
        wasm_bin = self.ensure_built()
        chunk_timeout = max(timeout_sec, 45.0)
        all_out: list[dict[str, Any]] = []

        chunks: list[list[dict[str, Any]]] = []
        cur_chunk: list[dict[str, Any]] = []
        cur_chars = 0
        for req in requests:
            c_len = len(str(req.get("content") or ""))
            if cur_chunk and (
                len(cur_chunk) >= max_chunk_items or cur_chars + c_len > max_chunk_chars
            ):
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_chars = 0
            cur_chunk.append(req)
            cur_chars += c_len
        if cur_chunk:
            chunks.append(cur_chunk)

        with tempfile.TemporaryDirectory(prefix="mbt_bridge_") as tmpdir:
            tmp = Path(tmpdir)
            for c_idx, chunk in enumerate(chunks):
                try:
                    parsed, had_err = self._run_single_chunk_subprocess(
                        wasm_bin,
                        chunk,
                        tmp,
                        tag=str(c_idx),
                        chunk_idx=c_idx,
                        timeout_sec=chunk_timeout,
                    )
                except Exception:
                    if len(chunk) <= 1:
                        raise
                    parsed, had_err = [], True
                if not had_err and len(parsed) == len(chunk):
                    all_out.extend(parsed)
                    continue

                # Per-request isolation fallback: a single malformed/huge file never aborts a multi-item chunk
                if len(chunk) > 1:
                    for s_idx, single_req in enumerate(chunk):
                        try:
                            s_parsed, s_err = self._run_single_chunk_subprocess(
                                wasm_bin,
                                [single_req],
                                tmp,
                                tag=f"{c_idx}_iso_{s_idx}",
                                chunk_idx=c_idx,
                                timeout_sec=chunk_timeout,
                            )
                            if s_parsed:
                                all_out.append(s_parsed[0])
                            else:
                                all_out.append(
                                    {
                                        "id": str(single_req.get("id") or s_idx),
                                        "ok": False,
                                        "error": (
                                            f"bridge_empty_or_mismatched_jsonl("
                                            f"op={single_req.get('op')!r}, "
                                            f"filename={single_req.get('filename')!r})"
                                        ),
                                    }
                                )
                        except Exception as exc:
                            all_out.append(
                                {
                                    "id": str(single_req.get("id") or s_idx),
                                    "ok": False,
                                    "error": (
                                        f"bridge_isolated_request_error("
                                        f"op={single_req.get('op')!r}, "
                                        f"filename={single_req.get('filename')!r}): {exc}"
                                    ),
                                }
                            )
                elif parsed:
                    all_out.extend(parsed)
                else:
                    req0 = chunk[0]
                    all_out.append(
                        {
                            "id": str(req0.get("id") or "0"),
                            "ok": False,
                            "error": (
                                f"bridge_empty_or_mismatched_jsonl("
                                f"op={req0.get('op')!r}, filename={req0.get('filename')!r})"
                            ),
                        }
                    )
        return all_out

    def inspect_mod(self, filename: str, content: str) -> dict[str, Any]:
        resp = self.execute_batch([{"id": "0", "op": "inspect_mod", "filename": filename, "content": content}])[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core inspect_mod error: {resp.get('error')}")
        return resp["result"]

    def inspect_pkg(self, filename: str, content: str) -> dict[str, Any]:
        resp = self.execute_batch([{"id": "0", "op": "inspect_pkg", "filename": filename, "content": content}])[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core inspect_pkg error: {resp.get('error')}")
        return resp["result"]

    def analyze_source(self, filename: str, content: str) -> dict[str, Any]:
        resp = self.execute_batch([{"id": "0", "op": "analyze_source", "filename": filename, "content": content}])[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core analyze_source error: {resp.get('error')}")
        return resp["result"]

    def scan_anticheat(self, filename: str, content: str, allow_abort: bool = False) -> dict[str, Any]:
        resp = self.execute_batch(
            [{"id": "0", "op": "anticheat", "filename": filename, "content": content, "allow_abort": allow_abort}]
        )[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core anticheat error: {resp.get('error')}")
        return resp["result"]

    def migrate_assertions(self, content: str) -> dict[str, Any]:
        resp = self.execute_batch([{"id": "0", "op": "migrate_assertions", "content": content}])[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core migrate_assertions error: {resp.get('error')}")
        return resp["result"]

    def mutate_error(self, content: str, seed: int = 0) -> dict[str, Any] | None:
        resp = self.execute_batch([{"id": "0", "op": "mutate_error", "content": content, "seed": seed}])[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core mutate_error error: {resp.get('error')}")
        res = resp["result"]
        if isinstance(res, list) and len(res) == 1 and isinstance(res[0], dict):
            return res[0]
        return res if isinstance(res, dict) else None

    def mutate_logic_bug(self, content: str, seed: int = 0) -> dict[str, Any] | None:
        resp = self.execute_batch([{"id": "0", "op": "mutate_logic_bug", "content": content, "seed": seed}])[0]
        if not resp.get("ok"):
            raise RuntimeError(f"mbt_core mutate_logic_bug error: {resp.get('error')}")
        res = resp["result"]
        if isinstance(res, list) and len(res) == 1 and isinstance(res[0], dict):
            return res[0]
        return res if isinstance(res, dict) else None
