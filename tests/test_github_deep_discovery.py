"""Offline unit tests for multi-channel, time-windowed deep GitHub MoonBit discovery."""

from __future__ import annotations

import base64
from datetime import date
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from mbcorpus.ingest.github_repos import (
    GhApiResponse,
    _parse_gh_api_http_response,
    discover_community_github_repos_deep,
    extract_github_repos_from_markdown,
    generate_created_date_windows,
    load_dedup_index_urls,
    load_holdout_block_patterns,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_repo(
    full_name: str,
    *,
    spdx: str | None = "Apache-2.0",
    archived: bool = False,
    fork: bool = False,
    private: bool = False,
    stars: int = 5,
    topics: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "full_name": full_name,
        "clone_url": f"https://github.com/{full_name}.git",
        "archived": archived,
        "fork": fork,
        "private": private,
        "stargazers_count": stars,
        "license": ({"spdx_id": spdx} if spdx is not None else None),
        "topics": list(topics or []),
    }


def test_generate_created_date_windows_contiguous_and_bounded() -> None:
    q_wins = generate_created_date_windows(date(2023, 1, 1), date(2023, 10, 15), window_months=3)
    assert q_wins == [
        (date(2023, 1, 1), date(2023, 3, 31)),
        (date(2023, 4, 1), date(2023, 6, 30)),
        (date(2023, 7, 1), date(2023, 9, 30)),
        (date(2023, 10, 1), date(2023, 10, 15)),
    ]

    m_wins = generate_created_date_windows(date(2024, 1, 1), date(2024, 3, 10), window_months=1)
    assert m_wins == [
        (date(2024, 1, 1), date(2024, 1, 31)),
        (date(2024, 2, 1), date(2024, 2, 29)),
        (date(2024, 3, 1), date(2024, 3, 10)),
    ]

    assert generate_created_date_windows(date(2025, 5, 2), date(2025, 5, 1)) == []
    with pytest.raises(ValueError, match="window_months"):
        generate_created_date_windows(date(2024, 1, 1), date(2024, 1, 2), window_months=0)


def test_extract_github_repos_from_markdown_filters_non_repo_paths() -> None:
    md = """
    # Awesome MoonBit
    - [Compiler](https://github.com/moonbitlang/core)
    - [Dup](https://github.com/MOONBITLANG/core.git)
    - [Subpath](https://github.com/alice/mbt-json/tree/main/src)
    - [Trailing punct](https://github.com/bob/mbt-http.mbt).
    - [Topic link](https://github.com/topics/moonbit)
    - [Org link](https://github.com/orgs/moonbit-community/repositories)
    - [Sponsors](https://github.com/sponsors/alice)
    - [Anchor](https://github.com/carol/mbt-ray#usage)
    """
    slugs = extract_github_repos_from_markdown(md)
    assert slugs == [
        "moonbitlang/core",
        "alice/mbt-json",
        "bob/mbt-http.mbt",
        "carol/mbt-ray",
    ]


def test_parse_gh_api_http_response_handles_proxy_and_http2_headers() -> None:
    raw = (
        "HTTP/1.1 200 Connection established\r\n"
        "\r\n"
        "HTTP/2 403 \r\n"
        "X-RateLimit-Remaining: 0\r\n"
        "X-RateLimit-Reset: 1700000100\r\n"
        "Retry-After: 12\r\n"
        "\r\n"
        '{"message": "API rate limit exceeded"}'
    )
    resp = _parse_gh_api_http_response(raw)
    assert resp.status_code == 403
    assert resp.headers["x-ratelimit-remaining"] == "0"
    assert resp.headers["x-ratelimit-reset"] == "1700000100"
    assert resp.headers["retry-after"] == "12"
    assert resp.payload == {"message": "API rate limit exceeded"}


def test_deep_discovery_auto_subdivides_dense_time_window() -> None:
    """When a window reports total_count >= subdivide_threshold, it must bisect recursively."""
    seen_endpoints: list[str] = []

    def _runner(endpoint: str, _paginate: bool) -> Any:
        seen_endpoints.append(endpoint)
        if "created:2025-01-01..2025-01-10" in endpoint:
            return {"total_count": 950, "items": [_make_repo("dense/ignored-on-bisect")]}
        if "created:2025-01-01..2025-01-05" in endpoint:
            return {
                "total_count": 2,
                "items": [
                    _make_repo("first-half/repo-a", spdx="MIT"),
                    _make_repo("first-half/repo-b", spdx="Apache-2.0"),
                ],
            }
        if "created:2025-01-06..2025-01-10" in endpoint:
            return {
                "total_count": 1,
                "items": [_make_repo("second-half/repo-c", spdx="BSD-3-Clause")],
            }
        return {"total_count": 0, "items": []}

    result = discover_community_github_repos_deep(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 10),
        window_months=3,
        subdivide_threshold=900,
        orgs=(),
        include_topic_and_keyword_search=False,
        include_code_search=False,
        include_awesome_repos=False,
        gh_runner=_runner,
    )

    assert result.subdivided_windows == 1
    assert [r.repo for r in result.permissive_repos] == [
        "first-half/repo-a",
        "first-half/repo-b",
        "second-half/repo-c",
    ]
    assert result.channel_counts["language_moonbit"] == 3
    assert any("created:2025-01-01..2025-01-05" in ep for ep in seen_endpoints)
    assert any("created:2025-01-06..2025-01-10" in ep for ep in seen_endpoints)


def test_deep_discovery_multichannel_dedup_exclusions_and_unverified_license(tmp_path: Path) -> None:
    # Build a realistic gzipped PrecheckIndex fixture (same format as v1_5_dedup_index.json.gz)
    idx_path = tmp_path / "v1_5_dedup_index.json.gz"
    idx_payload = {
        "schema_version": "1.0",
        "ingested_repo_urls": ["https://github.com/already/in-v15"],
        "rl_repo_urls": ["https://github.com/locked/rl-repo"],
        "excluded_repo_urls": {"https://github.com/banned/upstream": "Excluded"},
    }
    with gzip.open(idx_path, "wb") as fh:
        fh.write(json.dumps(idx_payload).encode("utf-8"))

    ing, exc = load_dedup_index_urls(idx_path)
    assert ing == {"https://github.com/already/in-v15", "https://github.com/locked/rl-repo"}
    assert exc == {"https://github.com/banned/upstream"}

    awesome_md = (
        "- https://github.com/awesome-dev/mbt-ui\n"
        "- https://github.com/already/in-v15\n"
        "- https://github.com/someone/moonbit-leetcode-solutions\n"
    )
    awesome_b64 = base64.b64encode(awesome_md.encode("utf-8")).decode("ascii")

    repo_details: dict[str, dict[str, Any]] = {
        "polyglot/rust-plus-mbt": _make_repo("polyglot/rust-plus-mbt", spdx="MIT"),
        "monorepo/unverified-mbt": _make_repo("monorepo/unverified-mbt", spdx="NOASSERTION"),
        "polyglot/gpl-mbt": _make_repo("polyglot/gpl-mbt", spdx="GPL-3.0"),
        "awesome-dev/mbt-ui": _make_repo("awesome-dev/mbt-ui", spdx="Apache-2.0"),
        "contest/no-license-with-mod": _make_repo("contest/no-license-with-mod", spdx=None),
    }

    def _runner(endpoint: str, paginate: bool) -> Any:
        if endpoint == "orgs/moonbitlang/repos?type=public&per_page=100":
            assert paginate is True
            return [
                _make_repo("moonbitlang/new-lib", spdx="Apache-2.0"),
                _make_repo("moonbitlang/moonbit-compiler", spdx="NOASSERTION"),
                _make_repo("moonbitlang/SWE-AGI", spdx="Apache-2.0"),
            ]
        if endpoint.startswith("search/repositories?q=language:MoonBit"):
            return {
                "total_count": 6,
                "items": [
                    _make_repo("already/in-v15", spdx="MIT"),
                    _make_repo("locked/rl-repo", spdx="MIT"),
                    _make_repo("banned/upstream", spdx="MIT"),
                    _make_repo("user/humaneval-moonbit", spdx="MIT"),
                    _make_repo("contest/no-license-with-mod", spdx=None),
                    _make_repo("random/no-license-no-mod", spdx="NOASSERTION"),
                    _make_repo("monorepo/unverified-mbt", spdx="NOASSERTION"),
                    _make_repo("copyleft/agpl-app", spdx="AGPL-3.0"),
                    _make_repo("archived/old", spdx="MIT", archived=True),
                    _make_repo("forked/copy", spdx="MIT", fork=True),
                ],
            }
        if endpoint.startswith("search/repositories?q=topic:moonbit"):
            return {
                "total_count": 2,
                "items": [
                    _make_repo("topic-author/game-engine", spdx="BSD-2-Clause"),
                    _make_repo("moonbitlang/new-lib", spdx="Apache-2.0"),  # dup from org channel
                ],
            }
        if endpoint.startswith("search/repositories?q=moonbit+in:name,description"):
            return {
                "total_count": 2,
                "items": [
                    _make_repo("kw-author/mbt-parser", spdx="ISC"),
                    _make_repo("bench/mbpp-runner", spdx="MIT", topics=["mbpp"]),
                ],
            }
        if endpoint.startswith("search/code?q=filename:moon.mod&") or endpoint.startswith("search/code?q=filename:moon.mod+"):
            return {"total_count": 0, "items": []}
        if endpoint.startswith("search/code?q=filename:moon.pkg&") or endpoint.startswith("search/code?q=filename:moon.pkg+"):
            return {"total_count": 0, "items": []}
        if endpoint.startswith("search/code?q=filename:moon.mod.json"):
            return {
                "total_count": 3,
                "items": [
                    {"path": "moon.mod.json", "repository": {"full_name": "polyglot/rust-plus-mbt", "fork": False, "private": False}},
                    {"path": "sub/moon.mod.json", "repository": {"full_name": "polyglot/rust-plus-mbt", "fork": False, "private": False}},
                    {"path": "pkgs/a/moon.mod.json", "repository": {"full_name": "monorepo/unverified-mbt", "fork": False, "private": False}},
                    {"path": "moon.mod.json", "repository": {"full_name": "polyglot/gpl-mbt", "fork": False, "private": False}},
                ],
            }
        if endpoint.startswith("search/code?q=filename:moon.pkg.json"):
            return {"total_count": 0, "items": []}
        if endpoint == "repos/moonbitlang/awesome-moonbit/readme":
            return {"name": "README.md", "encoding": "base64", "content": awesome_b64}
        if endpoint.startswith("repos/") and endpoint.endswith("/contents/moon.mod"):
            return GhApiResponse(status_code=404, headers={}, payload={"message": "Not Found"})
        if endpoint.startswith("repos/") and endpoint.endswith("/contents/moon.mod.json"):
            if "contest/no-license-with-mod" in endpoint:
                return {"name": "moon.mod.json", "type": "file"}
            # monorepo/unverified-mbt has no ROOT moon.mod.json -> 404 here, rescued by code_search!
            return GhApiResponse(status_code=404, headers={}, payload={"message": "Not Found"})
        if endpoint.startswith("repos/"):
            slug = endpoint[len("repos/") :]
            if slug in repo_details:
                return repo_details[slug]
            return GhApiResponse(status_code=404, headers={}, payload={"message": "Not Found"})
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    result = discover_community_github_repos_deep(
        start_date=date(2026, 1, 1),
        end_date=date(2026, 3, 31),
        window_months=3,
        orgs=("moonbitlang",),
        dedup_index_path=idx_path,
        sources_yaml_path=REPO_ROOT / "configs" / "sources.yaml",
        holdout_yaml_path=REPO_ROOT / "configs" / "holdout_benchmarks.yaml",
        include_unverified_license=True,
        verify_moon_mod_for_unverified=True,
        gh_runner=_runner,
    )

    assert [r.repo for r in result.permissive_repos] == [
        "moonbitlang/new-lib",
        "topic-author/game-engine",
        "kw-author/mbt-parser",
        "polyglot/rust-plus-mbt",
        "awesome-dev/mbt-ui",
    ]
    # Both root-manifest unverified repo AND monorepo rescued via sub/moon.mod.json code search
    # must land ONLY in needs_physical_license_check (never in permissive_repos, never GPL/AGPL!).
    assert [r.repo for r in result.needs_physical_license_check] == [
        "contest/no-license-with-mod",
        "monorepo/unverified-mbt",
    ]
    assert all(r.spdx == "UNVERIFIED" for r in result.needs_physical_license_check)

    # Confirm hard exclusions & holdout blocks fired
    assert result.skipped_counts["explicitly_excluded"] >= 3  # compiler, SWE-AGI, banned/upstream
    assert result.skipped_counts["holdout_pattern"] >= 3  # humaneval, mbpp, leetcode
    assert result.skipped_counts["non_permissive_license"] == 2  # agpl-app, gpl-mbt
    assert result.skipped_counts["archived_or_fork_or_private"] == 2
    assert result.skipped_counts["unverified_license_no_moon_mod"] >= 1
    assert result.errors == []

    # Verify config helper loads canonical patterns
    pats = load_holdout_block_patterns(REPO_ROOT / "configs" / "holdout_benchmarks.yaml")
    assert len(pats) >= 5


def test_deep_discovery_rate_limit_retry_and_proactive_pause() -> None:
    sleeps: list[float] = []
    calls = {"n": 0}

    def _runner(endpoint: str, _paginate: bool) -> GhApiResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return GhApiResponse(
                status_code=403,
                headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1020"},
                payload={"message": "API rate limit exceeded"},
            )
        if calls["n"] == 2:
            return GhApiResponse(
                status_code=429,
                headers={"retry-after": "7"},
                payload={"message": "You have exceeded a secondary rate limit"},
            )
        return GhApiResponse(
            status_code=200,
            headers={"x-ratelimit-remaining": "1", "x-ratelimit-reset": "1015"},
            payload={
                "total_count": 1,
                "items": [_make_repo("polite/rate-limited-repo", spdx="MIT")],
            },
        )

    result = discover_community_github_repos_deep(
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 31),
        window_months=1,
        orgs=(),
        include_topic_and_keyword_search=False,
        include_code_search=False,
        include_awesome_repos=False,
        max_retries=4,
        max_rate_limit_wait_sec=60.0,
        gh_runner=_runner,
        sleep_fn=sleeps.append,
        now_fn=lambda: 1000.0,
    )

    assert [r.repo for r in result.permissive_repos] == ["polite/rate-limited-repo"]
    # 1st sleep: reset 1020 - 1000 + 2 = 22s; 2nd sleep: Retry-After 7 + 1 = 8s;
    # 3rd sleep: proactive pause because remaining==1 -> 1015 - 1000 + 2 = 17s.
    assert sleeps == [22.0, 8.0, 17.0]
    assert result.errors == []


def test_deep_discovery_moon_mod_size_bucketing_and_v1_manifest_unverified_rescue() -> None:
    """P0 regression test:
    1. `filename:moon.mod` exceeding 1,000 results automatically buckets by `size:` and
       recursively bisects dense buckets so >1,000 MoonBit 1.0 repos are captured without truncation.
    2. `filename:moon.pkg` captures multi-language MoonBit 1.0 packages.
    3. Active non-fork `NOASSERTION`/`null`-license repos containing ONLY `moon.mod` (404 on
       `moon.mod.json`) are admitted into `needs_physical_license_check` instead of dropped.
    """
    seen_endpoints: list[str] = []
    repo_details: dict[str, dict[str, Any]] = {
        "mbt10/small-mod": _make_repo("mbt10/small-mod", spdx="Apache-2.0"),
        "mbt10/mid-mod-a": _make_repo("mbt10/mid-mod-a", spdx="MIT"),
        "mbt10/mid-mod-b": _make_repo("mbt10/mid-mod-b", spdx="NOASSERTION"),
        "mbt10/pkg-only-repo": _make_repo("mbt10/pkg-only-repo", spdx="BSD-3-Clause"),
    }

    def _runner(endpoint: str, _paginate: bool) -> Any:
        seen_endpoints.append(endpoint)
        if endpoint.startswith("search/repositories?q=language:MoonBit"):
            return {
                "total_count": 2,
                "items": [
                    _make_repo("v1only/unverified-moon-mod", spdx="NOASSERTION"),
                    _make_repo("v1only/unverified-no-manifest", spdx=None),
                ],
            }
        # Unbucketed `filename:moon.mod` returns 5,640 (> threshold=900) -> triggers size buckets
        if endpoint == "search/code?q=filename:moon.mod&per_page=100&page=1":
            return {"total_count": 5640, "items": [{"path": "moon.mod", "repository": {"full_name": "ignored/top-level"}}]}
        if endpoint.startswith("search/code?q=filename:moon.mod+size:0..120&"):
            return {
                "total_count": 1,
                "items": [{"path": "moon.mod", "repository": {"full_name": "mbt10/small-mod", "fork": False, "private": False}}],
            }
        # Dense bucket 121..220 hits >= 900 -> recursively bisects into 121..170 and 171..220!
        if endpoint.startswith("search/code?q=filename:moon.mod+size:121..220&"):
            return {"total_count": 950, "items": []}
        if endpoint.startswith("search/code?q=filename:moon.mod+size:121..170&"):
            return {
                "total_count": 1,
                "items": [{"path": "moon.mod", "repository": {"full_name": "mbt10/mid-mod-a", "fork": False, "private": False}}],
            }
        if endpoint.startswith("search/code?q=filename:moon.mod+size:171..220&"):
            return {
                "total_count": 1,
                "items": [{"path": "moon.mod", "repository": {"full_name": "mbt10/mid-mod-b", "fork": False, "private": False}}],
            }
        if endpoint.startswith("search/code?q=filename:moon.pkg&"):
            return {
                "total_count": 1,
                "items": [{"path": "src/moon.pkg", "repository": {"full_name": "mbt10/pkg-only-repo", "fork": False, "private": False}}],
            }
        if endpoint.startswith("search/code?"):
            return {"total_count": 0, "items": []}
        if endpoint == "repos/v1only/unverified-moon-mod/contents/moon.mod":
            return {"name": "moon.mod", "type": "file"}
        if endpoint.startswith("repos/") and "/contents/" in endpoint:
            return GhApiResponse(status_code=404, headers={}, payload={"message": "Not Found"})
        if endpoint.startswith("repos/"):
            slug = endpoint[len("repos/") :]
            if slug in repo_details:
                return repo_details[slug]
            return GhApiResponse(status_code=404, headers={}, payload={"message": "Not Found"})
        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    result = discover_community_github_repos_deep(
        start_date=date(2026, 1, 1),
        end_date=date(2026, 3, 31),
        window_months=3,
        subdivide_threshold=900,
        orgs=(),
        include_language_search=True,
        include_topic_and_keyword_search=False,
        include_code_search=True,
        code_search_size_buckets=((0, 120), (121, 220)),
        include_awesome_repos=False,
        include_unverified_license=True,
        verify_moon_mod_for_unverified=True,
        gh_runner=_runner,
    )

    assert [r.repo for r in result.permissive_repos] == [
        "mbt10/small-mod",
        "mbt10/mid-mod-a",
        "mbt10/pkg-only-repo",
    ]
    # Both `v1only/unverified-moon-mod` (via /contents/moon.mod) AND `mbt10/mid-mod-b`
    # (via `filename:moon.mod` Code Search) land in `needs_physical_license_check`!
    assert [r.repo for r in result.needs_physical_license_check] == [
        "v1only/unverified-moon-mod",
        "mbt10/mid-mod-b",
    ]
    assert result.subdivided_windows == 2  # initial bucket expansion + dense 121..220 bisect
    assert result.skipped_counts.get("unverified_license_no_moon_mod") == 1
    assert any("size:121..170" in ep for ep in seen_endpoints)
    assert any("size:171..220" in ep for ep in seen_endpoints)
    assert result.errors == []
