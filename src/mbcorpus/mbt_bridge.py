"""High-throughput JSONL bridge to the native MoonBit 1.0 semantic engine (`mbt_core`)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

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

    def __init__(self, repo_root: Path | None = None) -> None:
        self.repo_root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
        self.mbt_core_dir = self.repo_root / "mbt_core"
        self.moon_bin, self.moonrun_bin = find_moon_binaries()
        self._wasm_path: Path | None = None

    def ensure_built(self) -> Path:
        if self._wasm_path and self._wasm_path.exists():
            return self._wasm_path

        candidates = [
            self.mbt_core_dir / "_build" / "wasm" / "release" / "build" / "cmd" / "main" / "main.wasm",
            self.mbt_core_dir / "_build" / "wasm" / "debug" / "build" / "cmd" / "main" / "main.wasm",
        ]
        res = run_bounded_subprocess(
            [str(self.moon_bin), "-C", str(self.mbt_core_dir), "build", "--target", "wasm", "--release"],
            timeout_sec=60.0,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to build mbt_core (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
            )
        for cand in candidates:
            if cand.exists():
                self._wasm_path = cand
                return cand
        found = list((self.mbt_core_dir / "_build").rglob("main.wasm"))
        if not found:
            raise FileNotFoundError(f"Built mbt_core but could not locate main.wasm under {self.mbt_core_dir / '_build'}")
        self._wasm_path = found[0]
        return self._wasm_path

    def execute_batch(self, requests: list[dict[str, Any]], timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        if not requests:
            return []
        wasm_bin = self.ensure_built()
        with tempfile.TemporaryDirectory(prefix="mbt_bridge_") as tmpdir:
            tmp = Path(tmpdir)
            in_jsonl = tmp / "req.jsonl"
            out_jsonl = tmp / "resp.jsonl"
            write_jsonl(in_jsonl, requests)
            res = run_bounded_subprocess(
                [str(self.moonrun_bin), str(wasm_bin), str(in_jsonl), str(out_jsonl)],
                timeout_sec=timeout_sec,
            )
            if res.returncode != 0 or not out_jsonl.exists():
                raise RuntimeError(
                    f"mbt_core execution failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}"
                )
            return read_jsonl(out_jsonl)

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
        return resp["result"]
