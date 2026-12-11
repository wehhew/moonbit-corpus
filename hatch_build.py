"""Custom Hatch build hook bundling `configs/*` and freshly compiled `mbt_core` `main.wasm` into wheels.

Zero compiled `.wasm` binaries are committed to Git. Editable installs (`uv sync`, `pip install -e .`)
skip bundling so live source checkouts always use `configs/` and `mbt_core/` directly (and pure-Python
CI jobs without `moon` installed never fail during `uv sync`).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

_BUNDLED_CONFIGS: tuple[str, ...] = (
    "community_sources.yaml",
    "empty_wasm_policy.json",
    "holdout_benchmarks.yaml",
    "licenses.yaml",
    "pipeline.yaml",
    "sources.yaml",
)


def _find_moon_executable() -> Path | None:
    moon_str = shutil.which("moon")
    if moon_str:
        return Path(moon_str)
    home_bin = Path.home() / ".moon" / "bin"
    for candidate_name in ("moon.exe", "moon"):
        cand = home_bin / candidate_name
        if cand.is_file():
            return cand
    return None


def _locate_built_wasm(mbt_core_dir: Path) -> Path | None:
    candidates = (
        mbt_core_dir / "_build" / "wasm" / "release" / "build" / "cmd" / "main" / "main.wasm",
        mbt_core_dir / "_build" / "wasm" / "debug" / "build" / "cmd" / "main" / "main.wasm",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    build_root = mbt_core_dir / "_build"
    if build_root.is_dir():
        found = sorted(build_root.rglob("main.wasm"))
        if found:
            return found[0]
    return None


class CustomBuildHook(BuildHookInterface):
    """Include `configs/*` and compiled `mbt_core` `main.wasm` in standard wheels."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if self.target_name != "wheel" or version == "editable":
            return

        root = Path(self.root).resolve()
        force_include: dict[str, str] = build_data.setdefault("force_include", {})

        for cfg_name in _BUNDLED_CONFIGS:
            cfg_path = root / "configs" / cfg_name
            if not cfg_path.is_file():
                raise FileNotFoundError(
                    f"Cannot build wheel: required config file missing at {cfg_path}"
                )
            force_include[str(cfg_path)] = f"mbcorpus/_bundled/configs/{cfg_name}"

        mbt_core_dir = root / "mbt_core"
        if not (mbt_core_dir / "moon.mod").is_file():
            return

        moon_bin = _find_moon_executable()
        if moon_bin is not None:
            proc = subprocess.run(
                [str(moon_bin), "-C", str(mbt_core_dir), "build", "--target", "wasm", "--release"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile mbt_core for wheel build (rc={proc.returncode}):\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )

        wasm_path = _locate_built_wasm(mbt_core_dir)
        if wasm_path is None:
            if os.environ.get("MBCORPUS_ALLOW_NO_WASM_WHEEL", "").strip() == "1":
                return
            raise RuntimeError(
                "Could not build or locate mbt_core main.wasm for wheel packaging. "
                "Install the MoonBit 1.0 toolchain (`moon`) or build `mbt_core` first."
            )

        force_include[str(wasm_path)] = "mbcorpus/_bundled/mbt_core/main.wasm"
