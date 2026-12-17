"""Regression and performance-invariant tests for mooncakes lookup caching,
MbtCoreBridge concurrency/dedup/crash-isolation, and array supported_targets parsing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any

import pytest

from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.toolchain.mooncakes_deps import (
    OFFLINE_MANIFEST_FILENAME,
    clear_mooncakes_lookup_caches,
    find_cached_dep_dir,
    load_manifest_allowed_modules,
)
from mbcorpus.toolchain.snippet_pool import resolve_sandbox_wasm_target


def _backdate_path(path: Path, seconds_ago: float = 10.0) -> None:
    ts = time.time() - seconds_ago
    os.utime(path, (ts, ts))


def test_find_cached_dep_dir_flat_index_caches_and_invalidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_mooncakes_lookup_caches()
    cache = tmp_path / "flat_cache"
    cache.mkdir()

    for i in range(40):
        (cache / f"noise__pkg{i}__0.1.0").mkdir()

    v1 = cache / "moonbitlang__x__0.4.12"
    v2 = cache / "moonbitlang__x__0.4.41"
    du = cache / "my__org__my__pkg__1.2.0"
    empty_dir = cache / "late__init__0.1.0"
    for d in (v1, v2, du, empty_dir):
        d.mkdir()
    (v1 / "moon.mod").write_text('name = "moonbitlang/x"\nversion = "0.4.12"\n', encoding="utf-8")
    (v2 / "moon.mod").write_text('name = "moonbitlang/x"\nversion = "0.4.41"\n', encoding="utf-8")
    (du / "moon.mod").write_text('name = "my__org/my__pkg"\nversion = "1.2.0"\n', encoding="utf-8")

    # Settle cache directory mtime past the racy-stat window
    _backdate_path(cache, seconds_ago=10.0)

    scandir_calls = 0
    real_scandir = os.scandir

    def _counting_scandir(path: Any = "."):
        nonlocal scandir_calls
        if Path(path).resolve() == cache.resolve():
            scandir_calls += 1
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _counting_scandir)

    # First lookup populates the flat index with 1 scandir; subsequent lookups reuse it (0 extra scandir)
    assert find_cached_dep_dir(cache, "moonbitlang/x") == v2.resolve()
    assert find_cached_dep_dir(cache, "MoonBitLang/X") == v2.resolve()
    assert find_cached_dep_dir(cache, "my__org/my__pkg") == du.resolve()
    assert find_cached_dep_dir(cache, "nonexistent/pkg") is None
    assert find_cached_dep_dir(cache, "late/init") is None
    assert scandir_calls == 1

    # Writing moon.mod inside an already-indexed subdir becomes visible immediately with 0 extra scandir
    (empty_dir / "moon.mod").write_text('name = "late/init"\nversion = "0.1.0"\n', encoding="utf-8")
    assert find_cached_dep_dir(cache, "late/init") == empty_dir.resolve()
    assert scandir_calls == 1

    # Adding a newer directory updates cache_root mtime (backdated to a distinct newer settled timestamp)
    v3 = cache / "moonbitlang__x__0.5.0"
    v3.mkdir()
    (v3 / "moon.mod").write_text('name = "moonbitlang/x"\nversion = "0.5.0"\n', encoding="utf-8")
    _backdate_path(cache, seconds_ago=2.0)

    assert find_cached_dep_dir(cache, "moonbitlang/x") == v3.resolve()
    assert scandir_calls == 2


def test_find_cached_dep_dir_racy_recent_mkdir_never_returns_stale_miss(tmp_path: Path) -> None:
    clear_mooncakes_lookup_caches()
    cache = tmp_path / "racy_cache"
    cache.mkdir()

    # Immediate miss within the coarse OS mtime tick window must NOT poison subsequent lookups
    assert find_cached_dep_dir(cache, "acme/fresh") is None

    fresh = cache / "acme__fresh__0.1.0"
    fresh.mkdir()
    (fresh / "moon.mod").write_text('name = "acme/fresh"\nversion = "0.1.0"\n', encoding="utf-8")

    assert find_cached_dep_dir(cache, "acme/fresh") == fresh.resolve()


def test_load_manifest_allowed_modules_caches_settled_file_and_invalidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_mooncakes_lookup_caches()
    manifest_p = tmp_path / OFFLINE_MANIFEST_FILENAME
    manifest_p.write_text(
        json.dumps({"modules": [{"module": "moonbitlang/x"}]}),
        encoding="utf-8",
    )
    _backdate_path(manifest_p, seconds_ago=10.0)

    read_calls = 0
    import mbcorpus.toolchain.mooncakes_deps as mdeps

    real_read = mdeps.read_text_bom_safe

    def _counting_read(p: Path) -> str:
        nonlocal read_calls
        if p.resolve() == manifest_p.resolve():
            read_calls += 1
        return real_read(p)

    monkeypatch.setattr(mdeps, "read_text_bom_safe", _counting_read)

    assert load_manifest_allowed_modules(tmp_path) == frozenset({"moonbitlang/x"})
    assert load_manifest_allowed_modules(tmp_path) == frozenset({"moonbitlang/x"})
    assert read_calls == 1

    # Update manifest contents and settle to a newer timestamp -> cache invalidates cleanly
    manifest_p.write_text(
        json.dumps({"modules": [{"module": "moonbitlang/x"}, {"module": "moonbitlang/regexp"}]}),
        encoding="utf-8",
    )
    _backdate_path(manifest_p, seconds_ago=2.0)

    assert load_manifest_allowed_modules(tmp_path) == frozenset({"moonbitlang/x", "moonbitlang/regexp"})
    assert read_calls == 2


def test_mbt_bridge_ensure_built_is_thread_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src_core = tmp_path / "mbt_core"
    src_core.mkdir()
    (src_core / "moon.mod").write_text('name = "test/core"\nversion = "0.1.0"\n', encoding="utf-8")
    wasm_out = src_core / "_build" / "wasm" / "release" / "build" / "cmd" / "main" / "main.wasm"

    bridge = MbtCoreBridge.__new__(MbtCoreBridge)
    bridge.repo_root = tmp_path
    bridge.mbt_core_dir = src_core
    bridge.moon_bin = Path("moon")
    bridge.moonrun_bin = Path("moonrun")
    bridge._wasm_path = None
    bridge._build_lock = threading.Lock()
    bridge._cache_capacity = 16
    bridge._cache_lock = threading.Lock()
    from collections import OrderedDict

    bridge._cache = OrderedDict()

    build_calls = 0
    build_lock = threading.Lock()

    class _FakeRes:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_subprocess(cmd: list[str], timeout_sec: float = 60.0) -> _FakeRes:
        nonlocal build_calls
        _ = (cmd, timeout_sec)
        with build_lock:
            build_calls += 1
        time.sleep(0.05)
        wasm_out.parent.mkdir(parents=True, exist_ok=True)
        wasm_out.write_bytes(b"\x00asm")
        return _FakeRes()

    import mbcorpus.mbt_bridge as mb_mod

    monkeypatch.setattr(mb_mod, "run_bounded_subprocess", _fake_subprocess)

    barrier = threading.Barrier(8)
    results: list[Path] = []
    res_lock = threading.Lock()

    def _worker() -> None:
        barrier.wait()
        p = bridge.ensure_built()
        with res_lock:
            results.append(p)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert build_calls == 1
    assert len(results) == 8
    assert all(p == wasm_out.resolve() for p in results)


def test_mbt_bridge_execute_batch_deduplicates_within_same_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import OrderedDict

    bridge = MbtCoreBridge.__new__(MbtCoreBridge)
    bridge._cache_capacity = 32
    bridge._cache_lock = threading.Lock()
    bridge._build_lock = threading.Lock()
    bridge._cache = OrderedDict()

    seen_batches: list[list[dict[str, Any]]] = []

    def _fake_uncached(reqs: list[dict[str, Any]], timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        _ = timeout_sec
        seen_batches.append(list(reqs))
        return [{"id": r["id"], "ok": True, "result": {"fname": r["filename"], "items": [1]}} for r in reqs]

    monkeypatch.setattr(bridge, "_execute_uncached_batch", _fake_uncached)

    out = bridge.execute_batch(
        [
            {"id": "req-1", "op": "analyze_source", "filename": "a.mbt", "content": "pub fn a() -> Int { 1 }"},
            {"id": "req-2", "op": "analyze_source", "filename": "a.mbt", "content": "pub fn a() -> Int { 1 }"},
            {"id": "req-3", "op": "analyze_source", "filename": "b.mbt", "content": "pub fn b() -> Int { 2 }"},
            {"id": "req-4", "op": "analyze_source", "filename": "a.mbt", "content": "pub fn a() -> Int { 1 }"},
        ]
    )

    assert len(seen_batches) == 1
    assert len(seen_batches[0]) == 2  # Only 2 unique cache keys executed
    assert [r["id"] for r in out] == ["req-1", "req-2", "req-3", "req-4"]
    assert [r["result"]["fname"] for r in out] == ["a.mbt", "a.mbt", "b.mbt", "a.mbt"]

    # Mutating one caller result must not corrupt sibling copies or cached entries
    out[0]["result"]["items"].append(99)
    assert out[1]["result"]["items"] == [1]
    assert out[3]["result"]["items"] == [1]


def test_mbt_bridge_isolates_crashing_multi_item_chunk_and_preserves_single_item_raise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = MbtCoreBridge.__new__(MbtCoreBridge)
    bridge._wasm_path = tmp_path / "fake.wasm"
    bridge._wasm_path.write_bytes(b"\x00asm")
    bridge._build_lock = threading.Lock()
    bridge._cache_lock = threading.Lock()

    calls: list[list[str]] = []

    def _fake_run_chunk(
        wasm_bin: Path,
        chunk: list[dict[str, Any]],
        tmp: Path,
        *,
        tag: str,
        chunk_idx: int,
        timeout_sec: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        _ = (wasm_bin, tmp, tag, chunk_idx, timeout_sec)
        calls.append([str(r["id"]) for r in chunk])
        if any(r["id"] == "boom" for r in chunk):
            raise RuntimeError("simulated wasm trap rc=1")
        return ([{"id": str(r["id"]), "ok": True, "result": {"ok": 1}} for r in chunk], False)

    monkeypatch.setattr(bridge, "ensure_built", lambda: bridge._wasm_path)
    monkeypatch.setattr(bridge, "_run_single_chunk_subprocess", _fake_run_chunk)

    # Multi-item chunk crashing on 1 bad item must isolate and recover the healthy item
    res = bridge._execute_uncached_batch(
        [
            {"id": "healthy", "op": "analyze_source", "filename": "ok.mbt", "content": "pub fn ok() -> Int { 1 }"},
            {"id": "boom", "op": "analyze_source", "filename": "boom.mbt", "content": "crash"},
        ]
    )
    assert len(res) == 2
    assert res[0]["ok"] is True
    assert res[0]["result"] == {"ok": 1}
    assert res[1]["ok"] is False
    assert "bridge_isolated_request_error" in res[1]["error"]
    assert "boom.mbt" in res[1]["error"]
    assert calls == [["healthy", "boom"], ["healthy"], ["boom"]]

    # Single-item chunk subprocess crash preserves RuntimeError propagation
    with pytest.raises(RuntimeError, match="simulated wasm trap"):
        bridge._execute_uncached_batch(
            [{"id": "boom", "op": "analyze_source", "filename": "boom.mbt", "content": "crash"}]
        )


def test_resolve_sandbox_wasm_target_supports_moonbit_1_0_arrays_and_ignores_comments() -> None:
    assert (
        resolve_sandbox_wasm_target(
            {"moon.mod": 'name = "a/b"\nsupported_targets = ["wasm-gc"]\n'}
        )
        == "wasm-gc"
    )
    assert (
        resolve_sandbox_wasm_target(
            {
                "moon.mod": (
                    'name = "a/b"\n'
                    "supported_targets = [\n"
                    '  "wasm-gc",\n'
                    '  "js",\n'
                    "]\n"
                )
            }
        )
        == "wasm-gc"
    )
    assert (
        resolve_sandbox_wasm_target(
            {"moon.mod": 'name = "a/b"\nsupported_targets = ["wasm", "wasm-gc", "js"]\n'}
        )
        == "wasm"
    )
    assert (
        resolve_sandbox_wasm_target(
            {"moon.mod.json": '{"name": "a/b", "supported-targets": ["wasm-gc", "native"]}'}
        )
        == "wasm-gc"
    )
    assert (
        resolve_sandbox_wasm_target(
            {"moon.mod": 'name = "a/b"\nsupported_targets = ["js", "native"]\n'}
        )
        == "wasm"
    )
    assert (
        resolve_sandbox_wasm_target(
            {"moon.mod": 'name = "a/b"\n// preferred_target = "wasm-gc"\n// supported_targets = ["wasm-gc"]\n'}
        )
        == "wasm"
    )
