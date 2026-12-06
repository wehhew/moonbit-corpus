"""Stage 1 unit & integration tests for `mooncakes.io` dual-channel registry sync and archive downloader."""

from __future__ import annotations

import errno
import io
import json
import os
from pathlib import Path
import zipfile

import httpx
import polars as pl
import pytest

from mbcorpus.ingest.mooncakes import (
    IndexVersionEntry,
    download_and_verify_archive,
    fetch_api_modules,
    link_or_copy_to_moon_cache,
    load_mooncakes_config,
    parse_index_tree,
    parse_semver_key,
    select_version_candidates,
    sync_git_index,
    sync_mooncakes_registry,
)
from mbcorpus.io_utils import read_jsonl, sha256_bytes, sha256_file, write_text_lf_nobom
from mbcorpus.toolchain.win_job import run_bounded_subprocess


def _make_zip_bytes(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path, content in files.items():
            zf.writestr(rel_path, content.encode("utf-8"))
    return buf.getvalue()


def _git(cwd: Path, *args: str) -> str:
    res = run_bounded_subprocess(["git", "-C", str(cwd), *args], timeout_sec=15.0)
    assert res.returncode == 0, f"git {' '.join(args)} failed: {res.stderr}"
    return res.stdout.strip()


def test_load_mooncakes_config_reads_sources_yaml() -> None:
    cfg = load_mooncakes_config()
    assert cfg.git_index_url == "https://mooncakes.io/git/index"
    assert cfg.modules_api_url == "https://mooncakes.io/api/v0/modules"
    assert cfg.download_url_template == "https://download.mooncakes.io/user/{module_name}/{version}.zip"
    assert cfg.max_major_fallback_attempts == 1


def test_sync_git_index_clones_and_fast_forward_pulls(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote_index_repo"
    remote_repo.mkdir()
    _git(remote_repo, "init")
    _git(remote_repo, "config", "user.email", "test@example.com")
    _git(remote_repo, "config", "user.name", "Tester")

    idx_file = remote_repo / "user" / "alice" / "calc.index"
    write_text_lf_nobom(
        idx_file,
        json.dumps({"name": "alice/calc", "version": "0.1.0", "checksum": "a" * 64}) + "\n",
    )
    _git(remote_repo, "add", ".")
    _git(remote_repo, "commit", "-m", "init index")
    sha1 = _git(remote_repo, "rev-parse", "HEAD")

    local_clone = tmp_path / "local_index"
    synced_sha1 = sync_git_index(local_clone, git_url=str(remote_repo))
    assert synced_sha1 == sha1
    assert (local_clone / "user" / "alice" / "calc.index").is_file()

    # Append a new version upstream and verify `git pull --ff-only`
    write_text_lf_nobom(
        idx_file,
        json.dumps({"name": "alice/calc", "version": "0.1.0", "checksum": "a" * 64})
        + "\n"
        + json.dumps({"name": "alice/calc", "version": "0.2.0", "checksum": "b" * 64})
        + "\n",
    )
    _git(remote_repo, "add", ".")
    _git(remote_repo, "commit", "-m", "release 0.2.0")
    sha2 = _git(remote_repo, "rev-parse", "HEAD")
    assert sha2 != sha1

    synced_sha2 = sync_git_index(local_clone, git_url=str(remote_repo))
    assert synced_sha2 == sha2
    parsed = parse_index_tree(local_clone)
    assert [e.version for e in parsed["alice/calc"]] == ["0.1.0", "0.2.0"]


def test_parse_index_tree_bom_nested_deps_targets_and_git_exclusion(tmp_path: Path) -> None:
    index_root = tmp_path / "mooncakes_index"
    # Plant a decoy `.index` inside `.git` to ensure `.git` is strictly ignored
    decoy = index_root / ".git" / "objects" / "decoy.index"
    decoy.parent.mkdir(parents=True)
    decoy.write_text(
        json.dumps({"name": "evil/decoy", "version": "9.9.9", "checksum": "f" * 64}) + "\n",
        encoding="utf-8",
    )

    # 2-segment module with UTF-8 BOM, CRLF, dict dep value, and string `supported-targets`
    mod_a = index_root / "user" / "BigOrange" / "clocks.index"
    mod_a.parent.mkdir(parents=True)
    line1 = json.dumps(
        {
            "name": "BigOrange/clocks",
            "version": "0.2.5",
            "checksum": "ABCDEF" + ("0" * 58),
            "deps": {
                "moonbitlang/x": "0.5.1",
                "BigOrange/io": {"version": "0.2.6", "alias": "wasi_io"},
            },
            "preferred-target": "wasm-gc",
            "supported-targets": "+wasm-gc+js+native",
            "license": "Apache-2.0",
            "repository": "https://github.com/BigOrange/clocks",
            "keywords": ["wasi", "clock"],
            "description": "WASI clock bindings",
            "yanked": False,
        }
    )
    line2 = json.dumps(
        {
            "name": "BigOrange/clocks",
            "version": "0.2.6",
            "checksum": "123456" + ("0" * 58),
            "dependencies": {"moonbitlang/x": "0.5.2"},
            "preferred_target": "native",
            "supported_targets": ["native", "wasm-gc"],
            "--moonbit-unstable-prebuild": "build.py",
            "yanked": True,
            "yanked_reason": "broken build",
        }
    )
    mod_a.write_bytes(b"\xef\xbb\xbf" + f"{line1}\r\n\r\n{line2}\r\n".encode("utf-8"))

    # 3-segment nested module (matches real `moonbitlang/lex/runtime.index`)
    mod_nested = index_root / "user" / "moonbitlang" / "lex" / "runtime.index"
    mod_nested.parent.mkdir(parents=True)
    write_text_lf_nobom(
        mod_nested,
        json.dumps(
            {
                "name": "moonbitlang/lex/runtime",
                "version": "0.1.0",
                "checksum": "9" * 64,
                "dependencies": "",  # real-world malformed string `dependencies` edge case
            }
        )
        + "\n",
    )

    tree = parse_index_tree(index_root)
    assert "evil/decoy" not in tree
    assert set(tree.keys()) == {"BigOrange/clocks", "moonbitlang/lex/runtime"}

    clocks = tree["BigOrange/clocks"]
    assert len(clocks) == 2
    assert clocks[0].version == "0.2.5"
    assert clocks[0].checksum == "abcdef" + ("0" * 58)
    assert clocks[0].deps == {"moonbitlang/x": "0.5.1", "BigOrange/io": "0.2.6"}
    assert clocks[0].preferred_target == "wasm-gc"
    assert clocks[0].supported_targets == ["wasm-gc", "js", "native"]
    assert clocks[0].has_build_script_hint is False

    assert clocks[1].version == "0.2.6"
    assert clocks[1].deps == {"moonbitlang/x": "0.5.2"}
    assert clocks[1].preferred_target == "native"
    assert clocks[1].supported_targets == ["native", "wasm-gc"]
    assert clocks[1].yanked is True
    assert clocks[1].yanked_reason == "broken build"
    assert clocks[1].has_build_script_hint is True

    nested = tree["moonbitlang/lex/runtime"]
    assert len(nested) == 1
    assert nested[0].deps == {}


def test_semver_ordering_and_version_candidate_selection() -> None:
    versions = [
        "0.2.0",
        "0.10.0",
        "1.0.0-alpha.2",
        "1.0.0-alpha.10",
        "1.0.0-rc.1",
        "1.0.0",
    ]
    sorted_vers = sorted(versions, key=parse_semver_key)
    assert sorted_vers == [
        "0.2.0",
        "0.10.0",
        "1.0.0-alpha.2",
        "1.0.0-alpha.10",
        "1.0.0-rc.1",
        "1.0.0",
    ]

    entries = [
        IndexVersionEntry(name="acme/pkg", version="0.9.5", checksum="1" * 64),
        IndexVersionEntry(name="acme/pkg", version="1.0.0", checksum="2" * 64),
        IndexVersionEntry(name="acme/pkg", version="1.1.0", checksum="3" * 64),
        IndexVersionEntry(name="acme/pkg", version="1.2.0", checksum="4" * 64, yanked=True),
        IndexVersionEntry(name="acme/pkg", version="1.3.0", checksum="5" * 64),
    ]
    # API marks 1.3.0 as yanked and supplies missing repository & license metadata
    api_meta = {
        "name": "acme/pkg",
        "version": "1.3.0",
        "yanked": True,
        "yanked_reason": "regression",
        "license": "MIT",
        "repository": "https://github.com/acme/pkg",
        "description": "Acme toolkit",
    }

    chosen = select_version_candidates(entries, api_meta=api_meta, max_major_fallbacks=1)
    # 1.3.0 excluded via api_meta, 1.2.0 excluded via .index -> primary is 1.1.0, fallback is 1.0.0 (same major 1)
    assert [c.version for c in chosen] == ["1.1.0", "1.0.0"]
    assert chosen[0].license == "MIT"
    assert chosen[0].repository == "https://github.com/acme/pkg"
    assert chosen[0].description == "Acme toolkit"

    # Cross-major boundary: when only 0.9.5 and 1.0.0 remain, 0.9.5 (major 0) must NOT be chosen as fallback for 1.0.0 (major 1)
    cross_major_entries = [
        IndexVersionEntry(name="acme/pkg", version="0.9.5", checksum="1" * 64),
        IndexVersionEntry(name="acme/pkg", version="1.0.0", checksum="2" * 64),
    ]
    chosen_single = select_version_candidates(cross_major_entries, api_meta=None, max_major_fallbacks=1)
    assert [c.version for c in chosen_single] == ["1.0.0"]

    # All versions yanked -> empty candidate list
    all_yanked = [IndexVersionEntry(name="acme/pkg", version="0.1.0", checksum="1" * 64, yanked=True)]
    assert select_version_candidates(all_yanked, api_meta=None) == []


def test_download_validation_guards_reject_html_corrupt_zip_and_bad_sha256(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    moon_home = tmp_path / "moon_home"

    good_zip_bytes = _make_zip_bytes(
        {
            "moon.mod.json": '{"name": "demo/mod", "version": "0.1.0"}\n',
            "lib.mbt": "pub fn f() -> Int { 42 }\n",
        }
    )
    good_sha = sha256_bytes(good_zip_bytes)
    observed_methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed_methods.append(request.method)
        assert request.method == "GET", "download.mooncakes.io returns 404 on HEAD; must strictly use GET"
        path = request.url.path
        if path.endswith("/spa_html/0.1.0.zip"):
            # Even if bytes were zip-like, Content-Type text/html must be rejected immediately
            return httpx.Response(
                200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=b"<!doctype html><html><body>SPA Router Fallback</body></html>",
            )
        if path.endswith("/corrupt_zip/0.1.0.zip"):
            return httpx.Response(
                200,
                headers={"Content-Type": "application/zip"},
                content=b"not-a-valid-zip-binary-stream",
            )
        if path.endswith("/wrong_sha/0.1.0.zip"):
            return httpx.Response(
                200,
                headers={"Content-Type": "application/octet-stream"},
                content=good_zip_bytes,
            )
        if path.endswith("/redirect_ok/0.1.0.zip"):
            return httpx.Response(
                302,
                headers={"Location": "https://cdn.mooncakes.io/objects/redirect_ok-0.1.0.zip"},
            )
        if path == "/objects/redirect_ok-0.1.0.zip":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/zip"},
                content=good_zip_bytes,
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # 1. Reject SPA `text/html` fallback
        r_html = download_and_verify_archive(
            IndexVersionEntry(name="demo/spa_html", version="0.1.0", checksum=good_sha),
            raw_dir,
            moon_home=moon_home,
            client=client,
        )
        assert r_html.ok is False
        assert r_html.status == "failed"
        assert r_html.error is not None and "html_spa_fallback" in r_html.error
        assert not (raw_dir / "zips" / "demo" / "spa_html" / "0.1.0.zip").exists()
        assert not (moon_home / "registry" / "cache" / "demo" / "spa_html" / "0.1.0.zip").exists()

        # 2. Reject corrupt non-zip payload
        r_corrupt = download_and_verify_archive(
            IndexVersionEntry(name="demo/corrupt_zip", version="0.1.0", checksum=sha256_bytes(b"not-a-valid-zip-binary-stream")),
            raw_dir,
            moon_home=moon_home,
            client=client,
        )
        assert r_corrupt.ok is False
        assert r_corrupt.error == "invalid_zip_archive"
        assert not (raw_dir / "zips" / "demo" / "corrupt_zip" / "0.1.0.zip").exists()

        # 3. Reject SHA-256 mismatch
        r_bad_sha = download_and_verify_archive(
            IndexVersionEntry(name="demo/wrong_sha", version="0.1.0", checksum="0" * 64),
            raw_dir,
            moon_home=moon_home,
            client=client,
        )
        assert r_bad_sha.ok is False
        assert r_bad_sha.error is not None and "checksum_mismatch" in r_bad_sha.error
        assert not (raw_dir / "zips" / "demo" / "wrong_sha" / "0.1.0.zip").exists()

        # 4. Accept 302 redirect + case-insensitive uppercase SHA-256 checksum
        r_ok = download_and_verify_archive(
            IndexVersionEntry(name="demo/redirect_ok", version="0.1.0", checksum=good_sha.upper()),
            raw_dir,
            moon_home=moon_home,
            client=client,
        )
        assert r_ok.ok is True
        assert r_ok.status == "downloaded"
        assert r_ok.sha256 == good_sha
        assert r_ok.zip_path is not None and r_ok.zip_path.is_file()
        assert r_ok.moon_cache_path is not None and r_ok.moon_cache_path.is_file()
        assert os.path.samefile(r_ok.zip_path, r_ok.moon_cache_path)

        # 5. Path traversal guard
        with pytest.raises(ValueError, match="Unsafe"):
            download_and_verify_archive(
                IndexVersionEntry(name="demo/../escape", version="0.1.0", checksum=good_sha),
                raw_dir,
                moon_home=moon_home,
                client=client,
            )

    assert all(m == "GET" for m in observed_methods)


def test_resumable_cache_hit_corrupt_recovery_and_cross_drive_copy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "raw"
    moon_home = tmp_path / "moon_home"
    zip_bytes = _make_zip_bytes({"moon.mod": 'name = "res/pkg"\nversion = "0.2.0"\n', "a.mbt": "pub fn x() -> Int { 1 }\n"})
    sha = sha256_bytes(zip_bytes)
    entry = IndexVersionEntry(name="res/pkg", version="0.2.0", checksum=sha)

    request_count = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(200, headers={"Content-Type": "application/zip"}, content=zip_bytes)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # Initial download
        res1 = download_and_verify_archive(entry, raw_dir, moon_home=moon_home, client=client)
        assert res1.status == "downloaded"
        assert request_count == 1

        # Remove moon_home cache file to prove resume still populates `~/.moon/registry/cache` without re-downloading
        assert res1.moon_cache_path is not None
        res1.moon_cache_path.unlink()

        res2 = download_and_verify_archive(entry, raw_dir, moon_home=moon_home, client=client)
        assert res2.ok is True
        assert res2.status == "cached"
        assert request_count == 1  # Zero network calls on verified cache hit!
        assert res2.moon_cache_path is not None and res2.moon_cache_path.is_file()

        # Corrupt the raw zip on disk -> downloader must detect corruption, discard it, and re-fetch cleanly
        assert res2.zip_path is not None
        res2.zip_path.write_bytes(b"corrupted partial bytes")
        res3 = download_and_verify_archive(entry, raw_dir, moon_home=moon_home, client=client)
        assert res3.ok is True
        assert res3.status == "downloaded"
        assert request_count == 2
        assert sha256_file(res3.zip_path) == sha

    # Simulate cross-drive `os.link` failure (e.g., F: -> C: raising EXDEV / WinError 17)
    cross_moon_home = tmp_path / "cross_drive_moon_home"

    def _fail_cross_device_link(_src: os.PathLike[str] | str, _dst: os.PathLike[str] | str) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", _fail_cross_device_link)
    assert res3.zip_path is not None
    copied_cache, mode = link_or_copy_to_moon_cache(
        res3.zip_path,
        entry.name,
        entry.version,
        sha,
        moon_home=cross_moon_home,
    )
    assert mode == "copy"
    assert copied_cache == (cross_moon_home / "registry" / "cache" / "res" / "pkg" / "0.2.0.zip").resolve()
    assert copied_cache.is_file()
    assert sha256_file(copied_cache) == sha
    assert not os.path.samefile(res3.zip_path, copied_cache)


def test_end_to_end_sync_mooncakes_registry_writes_polars_compatible_manifest(tmp_path: Path) -> None:
    # Build a local upstream git index repository with 2 modules
    upstream_index = tmp_path / "upstream_git_index"
    upstream_index.mkdir()
    _git(upstream_index, "init")
    _git(upstream_index, "config", "user.email", "bot@example.com")
    _git(upstream_index, "config", "user.name", "Bot")

    zip_v1 = _make_zip_bytes({"moon.mod": 'name = "org/alpha"\nversion = "0.1.0"\n'})
    zip_v2 = _make_zip_bytes({"moon.mod": 'name = "org/alpha"\nversion = "0.2.0"\n'})
    zip_beta = _make_zip_bytes({"moon.mod": 'name = "org/beta"\nversion = "1.0.0"\n'})
    sha_v1 = sha256_bytes(zip_v1)
    sha_v2 = sha256_bytes(zip_v2)
    sha_beta = sha256_bytes(zip_beta)

    write_text_lf_nobom(
        upstream_index / "user" / "org" / "alpha.index",
        "\n".join(
            [
                json.dumps(
                    {
                        "name": "org/alpha",
                        "version": "0.1.0",
                        "checksum": sha_v1,
                        "supported-targets": "+wasm-gc+js",
                        "deps": {"moonbitlang/x": "0.5.1"},
                    }
                ),
                json.dumps(
                    {
                        "name": "org/alpha",
                        "version": "0.2.0",
                        "checksum": sha_v2,
                        "supported-targets": ["wasm-gc", "native"],
                        "deps": {"moonbitlang/x": "0.5.2"},
                    }
                ),
                json.dumps(
                    {
                        "name": "org/alpha",
                        "version": "0.3.0",
                        "checksum": "e" * 64,
                        "yanked": False,
                    }
                ),
            ]
        )
        + "\n",
    )
    write_text_lf_nobom(
        upstream_index / "user" / "org" / "beta.index",
        json.dumps({"name": "org/beta", "version": "1.0.0", "checksum": sha_beta, "license": "Apache-2.0"}) + "\n",
    )
    _git(upstream_index, "add", ".")
    _git(upstream_index, "commit", "-m", "snapshot")
    expected_head = _git(upstream_index, "rev-parse", "HEAD")

    api_payload = [
        {
            "name": "org/alpha",
            "version": "0.3.0",
            "yanked": True,
            "yanked_reason": "accidental publish",
            "license": "Apache-2.0",
            "repository": "https://github.com/org/alpha",
            "description": "Alpha library",
            "created_at": "2026-11-01T00:00:00Z",
        },
        {
            "name": "org/beta",
            "version": "1.0.0",
            "yanked": False,
            "license": "Apache-2.0",
            "repository": "https://github.com/org/beta",
            "description": "Beta library",
            "created_at": "2026-11-02T00:00:00Z",
        },
    ]

    archives = {
        "/user/org/alpha/0.2.0.zip": zip_v2,
        "/user/org/alpha/0.1.0.zip": zip_v1,
        "/user/org/beta/1.0.0.zip": zip_beta,
    }

    def transport_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if str(request.url) == "https://mooncakes.io/api/v0/modules":
            return httpx.Response(200, json=api_payload)
        blob = archives.get(request.url.path)
        if blob is not None:
            return httpx.Response(200, headers={"Content-Type": "application/zip"}, content=blob)
        return httpx.Response(404)

    raw_dir = tmp_path / "data" / "raw"
    manifests_dir = tmp_path / "data" / "manifests"
    moon_home = tmp_path / "moon_home"

    with httpx.Client(transport=httpx.MockTransport(transport_handler)) as client:
        api_map = fetch_api_modules(client=client)
        assert api_map["org/alpha"]["yanked"] is True
        assert api_map["org/beta"]["repository"] == "https://github.com/org/beta"

        summary = sync_mooncakes_registry(
            raw_dir=raw_dir,
            manifests_dir=manifests_dir,
            moon_home=moon_home,
            git_url=str(upstream_index),
            max_major_fallbacks=1,
            max_workers=4,
            client=client,
        )

    assert summary.index_head_sha == expected_head
    assert summary.total_modules_indexed == 2
    assert summary.active_modules_selected == 2
    assert summary.total_candidates_selected == 3  # alpha: 0.2.0 [0] + 0.1.0 [1]; beta: 1.0.0 [0]
    assert summary.downloaded_count == 3
    assert summary.failed_count == 0
    assert summary.manifest_path == (manifests_dir / "mooncakes_snapshot.jsonl").resolve()
    assert summary.manifest_path.is_file()

    rows = read_jsonl(summary.manifest_path)
    assert [(r["module_name"], r["version"], r["candidate_rank"], r["is_primary"]) for r in rows] == [
        ("org/alpha", "0.2.0", 0, True),
        ("org/alpha", "0.1.0", 1, False),
        ("org/beta", "1.0.0", 0, True),
    ]
    assert all(r["status"] == "downloaded" and r["index_head_sha"] == expected_head for r in rows)

    # Verify strict uniform NDJSON schema compatibility with Polars / PyArrow
    df = pl.read_ndjson(summary.manifest_path)
    assert df.height == 3
    assert set(df["module_name"].to_list()) == {"org/alpha", "org/beta"}


def test_download_candidates_concurrent_isolates_worker_exceptions_and_reports_progress(tmp_path: Path) -> None:
    from mbcorpus.ingest.mooncakes import IndexVersionEntry, download_candidates_concurrent

    good_zip = _make_zip_bytes({"moon.mod": 'name = "org/good"\nversion = "0.1.0"\n'})
    good_sha = sha256_bytes(good_zip)
    entries = [
        (IndexVersionEntry(name="org/good", version="0.1.0", checksum=good_sha), 0),
        (IndexVersionEntry(name="org/boom", version="0.1.0", checksum="a" * 64), 0),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if "org/boom" in request.url.path:
            raise RuntimeError("simulated unexpected socket/os failure")
        return httpx.Response(200, headers={"Content-Type": "application/zip"}, content=good_zip)

    progress_events: list[tuple[int, int, bool]] = []
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        results = download_candidates_concurrent(
            entries,
            raw_dir=tmp_path / "raw",
            moon_home=tmp_path / "moon_home",
            max_workers=2,
            client=client,
            progress_callback=lambda done, total, res: progress_events.append((done, total, res.ok)),
        )

    assert len(results) == 2
    by_name = {r.entry.name: r for r in results}
    assert by_name["org/good"].ok is True
    assert by_name["org/boom"].ok is False
    assert (by_name["org/boom"].error or "").startswith("worker_exception:RuntimeError:")
    assert len(progress_events) == 2
    assert {e[0] for e in progress_events} == {1, 2}
    assert all(e[1] == 2 for e in progress_events)

