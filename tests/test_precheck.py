"""Offline unit tests for 4-layer pre-ingestion deduplication & source contribution gate."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest

from mbcorpus.cli import main as cli_main
from mbcorpus.quality.precheck import (
    PrecheckIndex,
    build_precheck_index,
    precheck_incoming_bundle,
    precheck_sources_yaml,
)

_EXISTING_CPT_CODE = """///|
pub fn binary_search_sorted(arr : Array[Int], target : Int) -> Int {
  let mut lo = 0
  let mut hi = arr.length() - 1
  while lo <= hi {
    let mid = lo + (hi - lo) / 2
    if arr[mid] == target {
      return mid
    } else if arr[mid] < target {
      lo = mid + 1
    } else {
      hi = mid - 1
    }
  }
  -1
}
"""

_EXISTING_RL_CODE = """///|
pub fn compute_levenshtein_distance(a : String, b : String) -> Int {
  let m = a.length()
  let n = b.length()
  if m == 0 {
    return n
  }
  if n == 0 {
    return m
  }
  let mut prev : Array[Int] = Array::make(n + 1, 0)
  for j = 0; j <= n; j = j + 1 {
    prev[j] = j
  }
  for i = 1; i <= m; i = i + 1 {
    let curr : Array[Int] = Array::make(n + 1, 0)
    curr[0] = i
    for j = 1; j <= n; j = j + 1 {
      let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 }
      let del_c = prev[j] + 1
      let ins_c = curr[j - 1] + 1
      let sub_c = prev[j - 1] + cost
      let mut best = if del_c < ins_c { del_c } else { ins_c }
      if sub_c < best {
        best = sub_c
      }
      curr[j] = best
    }
    prev = curr
  }
  prev[n]
}
"""

_BRAND_NEW_CODE_A = """///|
pub fn rgb_to_luminance(r : Double, g : Double, b : Double) -> Double {
  let clamped_r = if r < 0.0 { 0.0 } else if r > 255.0 { 255.0 } else { r }
  let clamped_g = if g < 0.0 { 0.0 } else if g > 255.0 { 255.0 } else { g }
  let clamped_b = if b < 0.0 { 0.0 } else if b > 255.0 { 255.0 } else { b }
  0.2126 * clamped_r + 0.7152 * clamped_g + 0.0722 * clamped_b
}
"""

_BRAND_NEW_CODE_B = """///|
pub fn format_semver_tag(major : Int, minor : Int, patch : Int) -> String {
  "v" + major.to_string() + "." + minor.to_string() + "." + patch.to_string()
}
"""


def _build_fixture_corpus(tmp_path: Path) -> tuple[Path, Path, Path]:
    pq_dir = tmp_path / "parquet"
    (pq_dir / "cpt_permissive").mkdir(parents=True)
    (pq_dir / "rl_verifiable").mkdir(parents=True)

    pl.DataFrame(
        [
            {
                "id": "cpt_001",
                "repo_cluster_id": "cluster_alpha",
                "assigned_stage": "cpt",
                "source_repo": "https://github.com/alice/moon-algo",
                "sha256": "aaa111",
                "text": _EXISTING_CPT_CODE,
            }
        ]
    ).write_parquet(pq_dir / "cpt_permissive" / "train-00000-of-00001.parquet")

    pl.DataFrame(
        [
            {
                "id": "rl_001",
                "repo_cluster_id": "cluster_rl_secret",
                "assigned_stage": "rl_exclusive",
                "source_repo": "https://github.com/bob/secret-rl-repo",
                "sha256": "bbb222",
                "reference_solution": _EXISTING_RL_CODE,
                "scaffold_files": json.dumps({"types.mbt": "pub struct EditOp { kind : Int }\n"}),
            }
        ]
    ).write_parquet(pq_dir / "rl_verifiable" / "train-00000-of-00001.parquet")

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)
    (manifests_dir / "community_repos.jsonl").write_text(
        json.dumps({"repo": "carol/moon-http", "url": "https://github.com/carol/moon-http.git"}) + "\n",
        encoding="utf-8",
    )
    (manifests_dir / "mooncakes_snapshot.jsonl").write_text(
        json.dumps({"module_name": "dave/jsonpath", "repository": "https://github.com/dave/jsonpath"}) + "\n",
        encoding="utf-8",
    )

    raw_dir = tmp_path / "raw_unpacked"
    raw_repo = raw_dir / "alice__moon-algo"
    raw_repo.mkdir(parents=True)
    (raw_repo / "moon.mod").write_text('name = "alice/moon_algo"\nrepository = "https://github.com/alice/moon-algo"\n', encoding="utf-8")
    (raw_repo / "search.mbt").write_text(_EXISTING_CPT_CODE, encoding="utf-8")

    return pq_dir, manifests_dir, raw_dir


def test_build_and_roundtrip_gzip_index_zero_source_leak(tmp_path: Path) -> None:
    pq_dir, manifests_dir, raw_dir = _build_fixture_corpus(tmp_path)
    idx = build_precheck_index(
        parquet_dir=pq_dir,
        manifests_dir=manifests_dir,
        raw_dirs=[raw_dir],
    )
    gz_path = idx.save(tmp_path / "dedup_index.json.gz")
    assert gz_path.is_file()

    # Verify zero raw source code text is serialized into the index
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        raw_json = fh.read()
    assert "binary_search_sorted" not in raw_json
    assert "compute_levenshtein_distance" not in raw_json

    loaded = PrecheckIndex.load(gz_path)
    assert "https://github.com/alice/moon-algo" in loaded.ingested_repo_urls
    assert "https://github.com/carol/moon-http" in loaded.ingested_repo_urls
    assert "dave/jsonpath" in loaded.ingested_mooncakes_modules
    assert "https://github.com/bob/secret-rl-repo" in loaded.rl_repo_urls
    assert loaded.stats["file_sha256_rl"] >= 1
    assert loaded.stats["minhash_rl"] >= 1


def test_layer0_manifest_precheck_all_gates(tmp_path: Path) -> None:
    pq_dir, manifests_dir, raw_dir = _build_fixture_corpus(tmp_path)
    idx = build_precheck_index(parquet_dir=pq_dir, manifests_dir=manifests_dir, raw_dirs=[raw_dir])

    community_yaml = tmp_path / "community_sources.yaml"
    community_yaml.write_text(
        """
community_permissive_repos:
  - repo: "newdev/brand-new-mbt"
    url: "https://github.com/newdev/brand-new-mbt"
    spdx: "MIT"
  - repo: "carol/moon-http"
    url: "git@github.com:CAROL/moon-http.git"
    spdx: "Apache-2.0"
  - repo: "moonbitlang/moonbit-compiler"
    url: "https://github.com/moonbitlang/moonbit-compiler"
    spdx: "Apache-2.0"
  - repo: "someone/moonbit-humaneval-solutions"
    url: "https://github.com/someone/moonbit-humaneval-solutions"
    spdx: "MIT"
  - repo: "copyleft/gpl-repo"
    url: "https://github.com/copyleft/gpl-repo"
    spdx: "GPL-3.0"
  - repo: "bob/secret-rl-repo"
    url: "https://github.com/bob/secret-rl-repo"
    spdx: "MIT"
  - repo: "newdev/brand-new-mbt"
    url: "https://github.com/newdev/brand-new-mbt.git"
    spdx: "MIT"
""".strip()
        + "\n",
        encoding="utf-8",
    )

    results = {r.name: r for r in precheck_sources_yaml(community_yaml, idx)}
    all_res = precheck_sources_yaml(community_yaml, idx)
    assert all_res[0].status == "accept"
    assert all_res[1].status == "reject" and all_res[1].layer == "layer0_manifest"  # already ingested
    assert all_res[2].status == "reject" and "Excluded" in all_res[2].reason
    assert all_res[3].status == "reject" and "holdout" in all_res[3].reason.lower()
    assert all_res[4].status == "reject" and "SPDX" in all_res[4].reason
    assert all_res[5].status == "reject" and all_res[5].layer == "layer3_rl_isolation"
    assert all_res[6].status == "reject" and "Duplicate entry" in all_res[6].reason
    assert results["carol/moon-http"].normalized_url == "https://github.com/carol/moon-http"


def test_layers_0_to_3_incoming_bundle_verdicts(tmp_path: Path) -> None:
    pq_dir, manifests_dir, raw_dir = _build_fixture_corpus(tmp_path)
    idx = build_precheck_index(parquet_dir=pq_dir, manifests_dir=manifests_dir, raw_dirs=[raw_dir])

    incoming = tmp_path / "incoming"
    incoming.mkdir()

    # 1. Layer 0: already ingested URL via moon.mod
    r0 = incoming / "01_already_ingested"
    r0.mkdir()
    (r0 / "moon.mod").write_text('name = "carol/moon_http"\nrepository = "https://github.com/carol/moon-http"\n', encoding="utf-8")
    (r0 / "lib.mbt").write_text(_BRAND_NEW_CODE_A, encoding="utf-8")

    # 2. Layer 0: holdout name blocklist
    r1 = incoming / "02_mceval_solutions"
    r1.mkdir()
    (r1 / "lib.mbt").write_text(_BRAND_NEW_CODE_A, encoding="utf-8")

    # 3. Layer 1: renamed fork with 100% exact SHA-256 duplicate
    r2 = incoming / "03_renamed_fork"
    r2.mkdir()
    (r2 / "moon.mod").write_text('name = "mallory/algo_copy"\n', encoding="utf-8")
    (r2 / "copied.mbt").write_text(_EXISTING_CPT_CODE, encoding="utf-8")

    # 4. Layer 2: near-duplicate (added comment & minor whitespace edit on existing CPT code)
    r3 = incoming / "04_tweaked_near_dup"
    r3.mkdir()
    tweaked = "// Tweaked header comment\n" + _EXISTING_CPT_CODE.replace("return mid", "return mid // found")
    (r3 / "tweaked.mbt").write_text(tweaked, encoding="utf-8")

    # 5. Layer 3: RL-exclusive conflict (slightly modified copy of RL reference solution)
    r4 = incoming / "05_rl_derived_fork"
    r4.mkdir()
    rl_tweaked = "// Forked RL helper\n" + _EXISTING_RL_CODE
    (r4 / "edit_dist.mbt").write_text(rl_tweaked, encoding="utf-8")
    (r4 / "extra.mbt").write_text(_BRAND_NEW_CODE_B, encoding="utf-8")

    # 6. Partial accept (2 unique files + 1 vendored duplicate = 33% dup < 80%)
    r5 = incoming / "06_partial_clean"
    r5.mkdir()
    (r5 / "color.mbt").write_text(_BRAND_NEW_CODE_A, encoding="utf-8")
    (r5 / "semver.mbt").write_text(_BRAND_NEW_CODE_B, encoding="utf-8")
    (r5 / "vendored_search.mbt").write_text(_EXISTING_CPT_CODE, encoding="utf-8")

    # 7. Fully clean brand-new repo
    r6 = incoming / "07_brand_new_repo"
    r6.mkdir()
    (r6 / "moon.mod").write_text('name = "zoe/fresh_math"\nrepository = "https://github.com/zoe/fresh-math"\n', encoding="utf-8")
    (r6 / "fresh.mbt").write_text(
        "///|\npub fn clamp_unit_interval(x : Double) -> Double {\n  if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x }\n}\n",
        encoding="utf-8",
    )

    by_name = {r.name: r for r in precheck_incoming_bundle(incoming, idx)}

    assert by_name["01_already_ingested"].status == "reject"
    assert by_name["01_already_ingested"].layer == "layer0_manifest"

    assert by_name["02_mceval_solutions"].status == "reject"
    assert by_name["02_mceval_solutions"].layer == "layer0_manifest"

    assert by_name["03_renamed_fork"].status == "reject"
    assert by_name["03_renamed_fork"].layer == "layer1_exact_sha256"

    assert by_name["04_tweaked_near_dup"].status == "reject"
    assert by_name["04_tweaked_near_dup"].layer == "layer2_minhash_lsh"

    assert by_name["05_rl_derived_fork"].status == "reject"
    assert by_name["05_rl_derived_fork"].layer == "layer3_rl_isolation"
    assert by_name["05_rl_derived_fork"].rl_conflict_files >= 1

    assert by_name["06_partial_clean"].status == "accept_partial"
    assert sorted(by_name["06_partial_clean"].accepted_files) == ["color.mbt", "semver.mbt"]
    assert by_name["06_partial_clean"].exact_duplicate_files == 1

    assert by_name["07_brand_new_repo"].status == "accept"
    assert by_name["07_brand_new_repo"].accepted_files == ["fresh.mbt"]


def test_cli_build_index_and_precheck_fail_on_reject(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pq_dir, manifests_dir, raw_dir = _build_fixture_corpus(tmp_path)
    idx_file = tmp_path / "index.json.gz"

    rc_build = cli_main(
        [
            "build-dedup-index",
            "--parquet-dir",
            str(pq_dir),
            "--manifests-dir",
            str(manifests_dir),
            "--raw-dir",
            str(raw_dir),
            "--output",
            str(idx_file),
        ]
    )
    assert rc_build == 0
    build_out = json.loads(capsys.readouterr().out)
    assert build_out["ok"] is True
    assert idx_file.is_file()

    # Valid manifest -> exit 0
    good_yaml = tmp_path / "good.yaml"
    good_yaml.write_text(
        'community_permissive_repos:\n  - repo: "zoe/fresh-math"\n    url: "https://github.com/zoe/fresh-math"\n    spdx: "MIT"\n',
        encoding="utf-8",
    )
    report_dir = tmp_path / "report_out"
    rc_ok = cli_main(
        [
            "precheck-incoming",
            "--index",
            str(idx_file),
            "--sources-yaml",
            str(good_yaml),
            "--output-dir",
            str(report_dir),
            "--fail-on-reject",
        ]
    )
    assert rc_ok == 0
    assert (report_dir / "precheck_report.json").is_file()
    assert (report_dir / "precheck_summary.md").is_file()

    # Duplicate manifest with --fail-on-reject -> exit 1
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        'community_permissive_repos:\n  - repo: "alice/moon-algo"\n    url: "https://github.com/alice/moon-algo"\n    spdx: "Apache-2.0"\n',
        encoding="utf-8",
    )
    rc_fail = cli_main(
        [
            "precheck-incoming",
            "--index",
            str(idx_file),
            "--sources-yaml",
            str(bad_yaml),
            "--fail-on-reject",
        ]
    )
    assert rc_fail == 1
