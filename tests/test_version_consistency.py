"""Version single-source-of-truth consistency tests."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
import re
import subprocess
import sys

import mbcorpus
from mbcorpus.ingest import mooncakes

REPO_ROOT = Path(__file__).resolve().parents[1]
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[.-][0-9A-Za-z.]+)?$")


def test_python_package_version_is_valid_semver_and_matches_metadata() -> None:
    assert SEMVER_RE.match(mbcorpus.__version__), f"Invalid __version__: {mbcorpus.__version__!r}"
    dist_ver = importlib.metadata.version("moonbit-corpus")
    assert dist_ver == mbcorpus.__version__


def test_mbt_core_moon_mod_version_matches_python_version() -> None:
    moon_mod = (REPO_ROOT / "mbt_core" / "moon.mod").read_text(encoding="utf-8")
    m = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', moon_mod)
    assert m is not None, "Could not find version field in mbt_core/moon.mod"
    assert m.group(1) == mbcorpus.__version__


def test_mooncakes_user_agent_tracks_package_version() -> None:
    assert mooncakes.USER_AGENT == f"moonbit-corpus/{mbcorpus.__version__}"


def test_cli_version_flag_outputs_package_version() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "mbcorpus.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == f"mbcorpus {mbcorpus.__version__}"
