"""Shared session-scoped read-only MoonBit toolchain fixtures for fast test execution."""

from __future__ import annotations

from pathlib import Path

import pytest

from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


@pytest.fixture(scope="session")
def shared_mbt_bridge() -> MbtCoreBridge:
    """Single session-wide `MbtCoreBridge` compiled once and reused across read-only tests."""
    if not _has_moon_toolchain():
        pytest.skip("MoonBit toolchain (`moon` / `moonrun`) not installed")
    bridge = MbtCoreBridge(repo_root=REPO_ROOT)
    bridge.ensure_built()
    return bridge


@pytest.fixture(scope="session")
def shared_sandbox_pool(
    tmp_path_factory: pytest.TempPathFactory,
    shared_mbt_bridge: MbtCoreBridge,
) -> SnippetSandboxPool:
    """Single session-wide read-only `SnippetSandboxPool` without external `.mooncakes` mounts."""
    pool_dir = tmp_path_factory.mktemp("shared_sandbox_pool")
    return SnippetSandboxPool(
        pool_dir=pool_dir,
        wasm_policy_path=REPO_ROOT / "configs" / "empty_wasm_policy.json",
        bridge=shared_mbt_bridge,
        pool_size=2,
        test_timeout_sec=30.0,
        memory_limit_mb=1024,
        max_output_bytes=1_048_576,
    )


@pytest.fixture(scope="session")
def bridge(shared_mbt_bridge: MbtCoreBridge) -> MbtCoreBridge:
    return shared_mbt_bridge


@pytest.fixture(scope="session")
def live_bridge(shared_mbt_bridge: MbtCoreBridge) -> MbtCoreBridge:
    return shared_mbt_bridge


@pytest.fixture(scope="session")
def sandbox_pool(shared_sandbox_pool: SnippetSandboxPool) -> SnippetSandboxPool:
    return shared_sandbox_pool


@pytest.fixture(scope="session")
def live_pool(shared_sandbox_pool: SnippetSandboxPool) -> SnippetSandboxPool:
    return shared_sandbox_pool
