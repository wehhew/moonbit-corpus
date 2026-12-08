"""High-throughput JSONL bridge to the native MoonBit 1.0 semantic engine (`mbt_core`)."""

from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any

from mbcorpus._resources import (
    find_mbt_core_source_dir,
    find_source_repo_root,
    get_bundled_mbt_core_wasm,
)
from mbcorpus.io_utils import read_jsonl, write_jsonl
from mbcorpus.toolchain.win_job import run_bounded_subprocess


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

        # Single source-first invariant: whenever `mbt_core/moon.mod` exists on disk,
        # always compile/use the live local build rather than shadowing source edits
        # with any bundled wheel binary.
        source_mbt_core = find_mbt_core_source_dir(self.repo_root)
        if source_mbt_core is not None:
            candidates = [
                source_mbt_core / "_build" / "wasm" / "release" / "build" / "cmd" / "main" / "main.wasm",
                source_mbt_core / "_build" / "wasm" / "debug" / "build" / "cmd" / "main" / "main.wasm",
            ]
            res = run_bounded_subprocess(
                [str(self.moon_bin), "-C", str(source_mbt_core), "build", "--target", "wasm", "--release"],
                timeout_sec=60.0,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"Failed to build mbt_core (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
                )
            for cand in candidates:
                if cand.exists():
                    self._wasm_path = cand.resolve()
                    return self._wasm_path
            found = list((source_mbt_core / "_build").rglob("main.wasm"))
            if not found:
                raise FileNotFoundError(
                    f"Built mbt_core but could not locate main.wasm under {source_mbt_core / '_build'}"
                )
            self._wasm_path = found[0].resolve()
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
        miss_indices: list[int] = []
        miss_reqs: list[dict[str, Any]] = []
        miss_keys: list[tuple[str, str, str, bool, int]] = []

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
                else:
                    miss_indices.append(idx)
                    miss_reqs.append(req)
                    miss_keys.append(ck)

        if miss_reqs:
            computed = self._execute_uncached_batch(miss_reqs, timeout_sec=timeout_sec)
            with self._cache_lock:
                for orig_idx, ck, resp in zip(miss_indices, miss_keys, computed):
                    results[orig_idx] = resp
                    if resp.get("ok"):
                        self._cache[ck] = copy.deepcopy(resp)
                        self._cache.move_to_end(ck)
                        while len(self._cache) > self._cache_capacity:
                            self._cache.popitem(last=False)

        return [r for r in results if r is not None]

    def _execute_uncached_batch(
        self,
        requests: list[dict[str, Any]],
        timeout_sec: float = 30.0,
        *,
        max_chunk_items: int = 48,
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
                in_jsonl = tmp / f"req_{c_idx}.jsonl"
                out_jsonl = tmp / f"resp_{c_idx}.jsonl"
                write_jsonl(in_jsonl, chunk)
                res = run_bounded_subprocess(
                    [str(self.moonrun_bin), str(wasm_bin), str(in_jsonl), str(out_jsonl)],
                    timeout_sec=chunk_timeout,
                )
                if res.returncode != 0 or not out_jsonl.exists():
                    raise RuntimeError(
                        f"mbt_core execution failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
                    )
                all_out.extend(read_jsonl(out_jsonl))
                in_jsonl.unlink(missing_ok=True)
                out_jsonl.unlink(missing_ok=True)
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
