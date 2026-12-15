"""Offline unit tests for v2.0 P0 data invariants & hygiene guardrails:
1. Frozen `rl_val` & pinned cluster boundaries in `split_router.py` (+ `wasm-gc` target regex fix).
2. Same-cluster/same-stage `--allow-version-upgrade` with mandatory 3-layer holdout decontam in `precheck.py`.
3. OpenCoder anti-giant-data-table / `encoded_data` / `dupe_lines` / `--max-repo-bytes` cap,
   explicit `.mbti` & `*_test.mbt` exemptions, and quality-ranked file-level MinHash dedup.
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from mbcorpus.builders.cpt_builder import (
    CptBuilderConfig,
    CptCorpusBuilder,
    CptCorpusRecord,
    pack_verified_module,
    validate_fim_spans_utf8,
)
from mbcorpus.cli import main as cli_main
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask
from mbcorpus.quality.decontaminate import CandidateFileInput, HoldoutDecontamIndex
from mbcorpus.quality.dedup import (
    DedupConfig,
    DedupItem,
    DedupQualityMeta,
    deduplicate_documents,
    deduplicate_files_by_quality,
)
from mbcorpus.quality.heuristics import (
    HeuristicFilterConfig,
    audit_module_heuristics,
    audit_source_file,
)
from mbcorpus.quality.precheck import (
    PrecheckIndex,
    build_precheck_index,
    precheck_incoming_bundle,
    precheck_sources_yaml,
)
from mbcorpus.quality.split_router import (
    RoutableCandidate,
    SplitRouterConfig,
    load_pinned_clusters,
    route_candidates,
    verify_cluster_isolation,
)


def _distinct_mbt_files(seed_idx: int, *, num_tests: int = 4) -> tuple[CandidateFileInput, ...]:
    impl_lines = [
        f"///| Distinct algorithm module #{seed_idx}",
        f"pub fn compute_v2_kernel_{seed_idx}(x : Int, y : Int) -> Int {{",
        f"  let a = x * {seed_idx + 7} + y",
        f"  let b = (a ^ {seed_idx * 13 + 5}) + {seed_idx + 1}",
        "  if b > 0 { b } else { -b }",
        "}",
    ]
    test_lines = [
        f'test "case_{seed_idx}_{k}" {{ assert_eq(compute_v2_kernel_{seed_idx}({k}, {k + 1}), compute_v2_kernel_{seed_idx}({k}, {k + 1})) }}'
        for k in range(num_tests)
    ]
    return (
        CandidateFileInput(rel_path="kernel.mbt", content="\n".join(impl_lines) + "\n"),
        CandidateFileInput(rel_path="kernel_test.mbt", content="\n".join(test_lines) + "\n"),
    )


def _rich_business_file(prefix: str, repeat_blocks: int = 1) -> str:
    blocks: list[str] = []
    for b in range(repeat_blocks):
        tag = f"{prefix}_{b}"
        blocks.append(
            "\n".join(
                [
                    "///|",
                    f"pub(all) struct Point_{tag} {{",
                    "  x : Int",
                    "  y : Int",
                    "}",
                    "",
                    "///|",
                    f"pub fn make_{tag}(x : Int, y : Int) -> Point_{tag} {{",
                    f"  {{ x: x + {b}, y: y + {b + 1} }}",
                    "}",
                    "",
                    "///|",
                    f"pub fn norm_{tag}(p : Point_{tag}) -> Int {{",
                    "  let ax = if p.x < 0 { -p.x } else { p.x }",
                    "  let ay = if p.y < 0 { -p.y } else { p.y }",
                    f"  let mut acc = ax + ay + {b}",
                    "  for i in 0..<4 {",
                    "    acc += i",
                    "  }",
                    "  acc",
                    "}",
                    "",
                    "///|",
                    f"pub fn scale_{tag}(p : Point_{tag}, k : Int) -> Point_{tag} {{",
                    "  let nx = p.x * k",
                    "  let ny = p.y * k",
                    "  let clamped_x = if nx > 10000 { 10000 } else { nx }",
                    "  let clamped_y = if ny > 10000 { 10000 } else { ny }",
                    "  { x: clamped_x, y: clamped_y }",
                    "}",
                    "",
                    "///|",
                    f"pub fn combine_{tag}(a : Point_{tag}, b : Point_{tag}) -> Int {{",
                    "  let sx = a.x + b.x",
                    "  let sy = a.y + b.y",
                    "  sx * sx + sy * sy",
                    "}",
                ]
            )
        )
    return "\n\n".join(blocks) + "\n"


# ---------------------------------------------------------------------------
# 1. P0-1: Frozen `rl_val` & Pinned Cluster Locks + `wasm-gc` Target Fix
# ---------------------------------------------------------------------------


def test_split_router_freezes_rl_val_and_pinned_clusters_across_incremental_growth(
    tmp_path: Path,
) -> None:
    """Adding 30 brand-new RL-eligible repos must NEVER reshuffle pinned `rl_val`,
    `rl_train`, or `cpt_cluster` boundaries; purely new clusters only go to `cpt_cluster` or `rl_train`.
    """
    # Build initial v1.5 baseline with 25 RL-eligible clusters
    v15_cands = [
        RoutableCandidate(
            candidate_id=f"mc:v15_author_{i}/pkg_{i}@0.1.0",
            module_or_repo=f"v15_author_{i}/pkg_{i}",
            repo_url=f"https://github.com/v15_author_{i}/pkg_{i}",
            files=_distinct_mbt_files(100 + i, num_tests=6),
        )
        for i in range(25)
    ]
    v15_pq = tmp_path / "v15_cluster_routing.parquet"
    v15_res = route_candidates(v15_cands, parquet_output_path=v15_pq)
    assert len(v15_res.rl_val_cluster_ids) >= 1
    assert len(v15_res.rl_train_cluster_ids) >= 1
    assert len(v15_res.cpt_cluster_ids) >= 1

    # Confirm loader reads Parquet AND JSON lock formats identically
    pinned = load_pinned_clusters(v15_pq)
    assert len(pinned) == 25
    json_lock = tmp_path / "pinned_lock.json"
    json_lock.write_text(
        json.dumps(
            {
                "rl_val_cluster_ids": sorted(v15_res.rl_val_cluster_ids),
                "rl_train_cluster_ids": sorted(v15_res.rl_train_cluster_ids),
                "cpt_cluster_ids": sorted(v15_res.cpt_cluster_ids),
            }
        ),
        encoding="utf-8",
    )
    assert set(load_pinned_clusters(json_lock).keys()) == set(pinned.keys())

    # Now add 30 brand-new RL-eligible v2.0 repos and re-route with `pinned_clusters_manifest`
    v2_new_cands = [
        RoutableCandidate(
            candidate_id=f"gh:v2_author_{j}/fresh_{j}@abc",
            source_type="custom",
            module_or_repo=f"v2_author_{j}/fresh_{j}",
            repo_url=f"https://github.com/v2_author_{j}/fresh_{j}",
            files=_distinct_mbt_files(500 + j, num_tests=8),
        )
        for j in range(30)
    ]
    v2_cfg = SplitRouterConfig(pinned_clusters_manifest=v15_pq)
    v2_res = route_candidates(v15_cands + v2_new_cands, config=v2_cfg)
    verify_cluster_isolation(v2_res)

    # Strict invariants:
    # 1) Frozen `rl_val` is 100% identical (zero additions, zero evictions, zero reshuffling)
    assert v2_res.rl_val_cluster_ids == v15_res.rl_val_cluster_ids
    # 2) All prior `rl_train` clusters stayed in `rl_train`, and all prior `cpt_cluster` stayed in `cpt_cluster`
    assert v15_res.rl_train_cluster_ids.issubset(v2_res.rl_train_cluster_ids)
    assert v15_res.cpt_cluster_ids.issubset(v2_res.cpt_cluster_ids)
    # 3) Purely new RL-selected clusters went ONLY into `rl_train`, never `rl_val`
    new_rl_clusters = v2_res.rl_train_cluster_ids - v15_res.rl_train_cluster_ids
    assert len(new_rl_clusters) >= 1
    assert (new_rl_clusters & v2_res.rl_val_cluster_ids) == set()


def test_split_router_minhash_merge_inherits_frozen_rl_and_rejects_conflicts(tmp_path: Path) -> None:
    """A new repo merging into a frozen `rl_exclusive` cluster via MinHash >= 0.85 must inherit
    `rl_exclusive` (never enter CPT/SFT), and a conflicting `cpt_only` candidate or bridge across
    pinned CPT and RL clusters must be rejected into `excluded`.
    """
    rl_files = _distinct_mbt_files(777, num_tests=6)
    cpt_files = _distinct_mbt_files(888, num_tests=6)

    v15_rl = RoutableCandidate(
        candidate_id="mc:orig/rl_val_repo@0.1.0",
        module_or_repo="orig/rl_val_repo",
        repo_url="https://github.com/orig/rl_val_repo",
        files=rl_files,
    )
    v15_cpt = RoutableCandidate(
        candidate_id="mc:orig/cpt_repo@0.1.0",
        module_or_repo="orig/cpt_repo",
        repo_url="https://github.com/orig/cpt_repo",
        files=cpt_files,
    )

    # Create explicit pinned manifest locking orig/rl_val_repo -> rl_val and orig/cpt_repo -> cpt
    lock_path = tmp_path / "pin.json"
    lock_path.write_text(
        json.dumps(
            {
                "clusters": {
                    "cluster_pinned_rl_val": {
                        "assigned_cluster": "rl_exclusive_cluster",
                        "rl_subsplit": "rl_val",
                        "normalized_repo_urls": ["https://github.com/orig/rl_val_repo"],
                        "module_slugs": ["orig/rl_val_repo"],
                    },
                    "cluster_pinned_cpt": {
                        "assigned_cluster": "cpt_cluster",
                        "rl_subsplit": "",
                        "normalized_repo_urls": ["https://github.com/orig/cpt_repo"],
                        "module_slugs": ["orig/cpt_repo"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # 1. Permissive auto near-duplicate of frozen rl_val_repo -> inherits rl_exclusive (blocked from CPT/SFT)
    near_dup_rl = RoutableCandidate(
        candidate_id="gh:forker/rl_clone@sha1",
        source_type="custom",
        module_or_repo="forker/rl_clone",
        repo_url="https://github.com/forker/rl_clone",
        files=rl_files,
    )
    # 2. CPT-only candidate colliding with frozen rl_val_repo -> MUST be rejected into excluded
    conflicting_cpt_only = RoutableCandidate(
        candidate_id="gh:conflict/cpt_only_copy@sha2",
        source_type="custom",
        module_or_repo="conflict/cpt_only_copy",
        repo_url="https://github.com/conflict/cpt_only_copy",
        stage_lock="cpt_only",
        files=rl_files,
    )

    res = route_candidates(
        [v15_rl, v15_cpt, near_dup_rl, conflicting_cpt_only],
        config=SplitRouterConfig(pinned_clusters_manifest=lock_path),
    )
    verify_cluster_isolation(res)

    by_id = {r.candidate_id: r for r in res.records}
    excl_by_id = {e.candidate_id: e.reason for e in res.excluded}

    assert "gh:conflict/cpt_only_copy@sha2" in excl_by_id
    assert excl_by_id["gh:conflict/cpt_only_copy@sha2"] == "rl_exclusive_pin_conflict"
    assert "gh:conflict/cpt_only_copy@sha2" not in by_id

    assert by_id["gh:forker/rl_clone@sha1"].repo_cluster_id == "cluster_pinned_rl_val"
    assert by_id["gh:forker/rl_clone@sha1"].assigned_cluster == "rl_exclusive_cluster"
    assert by_id["gh:forker/rl_clone@sha1"].allowed_stages == ("rl",)
    assert by_id["gh:forker/rl_clone@sha1"].rl_subsplit == "rl_val"


def test_split_router_conflicting_dual_pins_with_identical_code_never_merge_or_evaporate_rl_val(
    tmp_path: Path,
) -> None:
    """Regression: two already-pinned clusters with conflicting `(assigned_cluster, rl_subsplit)`
    that share identical source (Jaccard=1.0) MUST NOT merge via MinHash, and the frozen `rl_val`
    pin MUST NEVER be silently swallowed into `cpt_cluster`.
    """
    shared_files = _distinct_mbt_files(610, num_tests=5)
    pin_rl = RoutableCandidate(
        candidate_id="mc:a/rl@1",
        module_or_repo="a/rl",
        repo_url="https://github.com/a/rl",
        files=shared_files,
    )
    pin_cpt = RoutableCandidate(
        candidate_id="mc:b/cpt@1",
        module_or_repo="b/cpt",
        repo_url="https://github.com/b/cpt",
        files=shared_files,
    )

    lock_path = tmp_path / "dual_pin_lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "pinned_clusters": {
                    "cluster_rl": {
                        "assigned_cluster": "rl_exclusive_cluster",
                        "rl_subsplit": "rl_val",
                        "candidate_ids": ["mc:a/rl@1"],
                        "normalized_repo_urls": ["https://github.com/a/rl"],
                        "module_slugs": ["a/rl"],
                    },
                    "cluster_cpt": {
                        "assigned_cluster": "cpt_cluster",
                        "rl_subsplit": "",
                        "candidate_ids": ["mc:b/cpt@1"],
                        "normalized_repo_urls": ["https://github.com/b/cpt"],
                        "module_slugs": ["b/cpt"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    res = route_candidates(
        [pin_rl, pin_cpt],
        config=SplitRouterConfig(pinned_clusters_manifest=lock_path),
    )
    verify_cluster_isolation(res)

    by_id = {r.candidate_id: r for r in res.records}
    assert by_id["mc:a/rl@1"].repo_cluster_id == "cluster_rl"
    assert by_id["mc:a/rl@1"].assigned_cluster == "rl_exclusive_cluster"
    assert by_id["mc:a/rl@1"].rl_subsplit == "rl_val"

    assert by_id["mc:b/cpt@1"].repo_cluster_id == "cluster_cpt"
    assert by_id["mc:b/cpt@1"].assigned_cluster == "cpt_cluster"
    assert by_id["mc:b/cpt@1"].rl_subsplit == ""

    assert res.rl_val_cluster_ids == frozenset({"cluster_rl"})
    assert res.cpt_cluster_ids == frozenset({"cluster_cpt"})


def test_split_router_conflicting_dual_pins_plus_unpinned_bridge_excludes_bridge_and_preserves_both_pins(
    tmp_path: Path,
) -> None:
    """Regression: when an unpinned bridge connects two conflicting pins (both with identical
    pin<->pin MinHash and via cross-signal URL+MinHash bridging), the bridge MUST be excluded
    and BOTH frozen pin boundaries MUST survive intact after component rebuild.
    """
    shared_files = _distinct_mbt_files(620, num_tests=5)
    pin_rl = RoutableCandidate(
        candidate_id="mc:a/rl@1",
        module_or_repo="a/rl",
        repo_url="https://github.com/a/rl",
        files=shared_files,
    )
    pin_cpt = RoutableCandidate(
        candidate_id="mc:b/cpt@1",
        module_or_repo="b/cpt",
        repo_url="https://github.com/b/cpt",
        files=shared_files,
    )
    bridge = RoutableCandidate(
        candidate_id="gh:unpinned/bridge@sha1",
        source_type="custom",
        module_or_repo="unpinned/bridge",
        repo_url="https://github.com/unpinned/bridge",
        files=shared_files,
    )

    lock_path = tmp_path / "dual_pin_bridge_lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "pinned_clusters": {
                    "cluster_rl": {
                        "assigned_cluster": "rl_exclusive_cluster",
                        "rl_subsplit": "rl_val",
                        "candidate_ids": ["mc:a/rl@1"],
                        "normalized_repo_urls": ["https://github.com/a/rl"],
                        "module_slugs": ["a/rl"],
                    },
                    "cluster_cpt": {
                        "assigned_cluster": "cpt_cluster",
                        "rl_subsplit": "",
                        "candidate_ids": ["mc:b/cpt@1"],
                        "normalized_repo_urls": ["https://github.com/b/cpt"],
                        "module_slugs": ["b/cpt"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # Case A: identical-source dual pins + identical-source unpinned bridge
    res_a = route_candidates(
        [pin_rl, pin_cpt, bridge],
        config=SplitRouterConfig(pinned_clusters_manifest=lock_path),
    )
    verify_cluster_isolation(res_a)
    by_id_a = {r.candidate_id: r for r in res_a.records}
    excl_a = {e.candidate_id: e.reason for e in res_a.excluded}
    assert excl_a == {"gh:unpinned/bridge@sha1": "rl_exclusive_pin_conflict"}
    assert by_id_a["mc:a/rl@1"].repo_cluster_id == "cluster_rl"
    assert by_id_a["mc:a/rl@1"].assigned_cluster == "rl_exclusive_cluster"
    assert by_id_a["mc:a/rl@1"].rl_subsplit == "rl_val"
    assert by_id_a["mc:b/cpt@1"].repo_cluster_id == "cluster_cpt"
    assert by_id_a["mc:b/cpt@1"].assigned_cluster == "cpt_cluster"
    assert res_a.rl_val_cluster_ids == frozenset({"cluster_rl"})
    assert res_a.cpt_cluster_ids == frozenset({"cluster_cpt"})

    # Case B: distinct-source dual pins + multi-hop unpinned bridge (hop_rl <-> hop_cpt)
    # -> bridge hops MUST be excluded while both frozen pins survive intact.
    rl_only_files = _distinct_mbt_files(631, num_tests=5)
    cpt_only_files = _distinct_mbt_files(632, num_tests=5)
    pin_rl_b = RoutableCandidate(
        candidate_id="mc:a/rl@1",
        module_or_repo="a/rl",
        repo_url="https://github.com/a/rl",
        files=rl_only_files,
    )
    pin_cpt_b = RoutableCandidate(
        candidate_id="mc:b/cpt@1",
        module_or_repo="b/cpt",
        repo_url="https://github.com/b/cpt",
        files=cpt_only_files,
    )
    hop_rl = RoutableCandidate(
        candidate_id="gh:unpinned/hop_rl@sha3",
        source_type="custom",
        module_or_repo="unpinned/hop_rl",
        repo_url="https://github.com/unpinned/shared-bridge-repo",
        files=rl_only_files,
    )
    hop_cpt = RoutableCandidate(
        candidate_id="gh:unpinned/hop_cpt@sha4",
        source_type="custom",
        module_or_repo="unpinned/hop_cpt",
        repo_url="https://github.com/unpinned/shared-bridge-repo",
        files=cpt_only_files,
    )

    res_b = route_candidates(
        [pin_rl_b, pin_cpt_b, hop_rl, hop_cpt],
        config=SplitRouterConfig(pinned_clusters_manifest=lock_path),
    )
    verify_cluster_isolation(res_b)
    by_id_b = {r.candidate_id: r for r in res_b.records}
    excl_b = {e.candidate_id: e.reason for e in res_b.excluded}
    assert excl_b == {
        "gh:unpinned/hop_rl@sha3": "rl_exclusive_pin_conflict",
        "gh:unpinned/hop_cpt@sha4": "rl_exclusive_pin_conflict",
    }
    assert by_id_b["mc:a/rl@1"].repo_cluster_id == "cluster_rl"
    assert by_id_b["mc:a/rl@1"].rl_subsplit == "rl_val"
    assert by_id_b["mc:b/cpt@1"].repo_cluster_id == "cluster_cpt"
    assert by_id_b["mc:b/cpt@1"].assigned_cluster == "cpt_cluster"
    assert res_b.rl_val_cluster_ids == frozenset({"cluster_rl"})
    assert res_b.cpt_cluster_ids == frozenset({"cluster_cpt"})


def test_split_router_accepts_wasm_gc_supported_targets_in_both_manifest_formats() -> None:
    """Fix for `split_router.py:501, 527`: `supported_targets = "wasm-gc"` and `+wasm-gc+js`
    must be treated as Wasm-capable RL-eligible targets, while `native+js` or `+js-wasm` are rejected.
    """
    mod_wgc = RoutableCandidate(
        candidate_id="mc:wgc/mod_dsl@0.1.0",
        module_or_repo="wgc/mod_dsl",
        files=(
            CandidateFileInput(
                "moon.mod",
                'name = "wgc/mod_dsl"\nversion = "0.1.0"\nsupported_targets = "+wasm-gc+js"\n',
            ),
            *_distinct_mbt_files(901, num_tests=5),
        ),
    )
    json_wgc = RoutableCandidate(
        candidate_id="mc:wgc/mod_json@0.1.0",
        module_or_repo="wgc/mod_json",
        files=(
            CandidateFileInput(
                "moon.mod.json",
                json.dumps({"name": "wgc/mod_json", "supported-targets": "wasm-gc"}),
            ),
            *_distinct_mbt_files(902, num_tests=5),
        ),
    )
    js_only = RoutableCandidate(
        candidate_id="mc:wgc/js_only@0.1.0",
        module_or_repo="wgc/js_only",
        files=(
            CandidateFileInput(
                "moon.mod",
                'name = "wgc/js_only"\nversion = "0.1.0"\nsupported_targets = "+js-wasm"\n',
            ),
            *_distinct_mbt_files(903, num_tests=5),
        ),
    )
    res = route_candidates([mod_wgc, json_wgc, js_only])
    by_id = {r.candidate_id: r for r in res.records}

    assert res.eligible_rl_cluster_count == 2
    assert by_id["mc:wgc/js_only@0.1.0"].assigned_cluster == "cpt_cluster"
    assert by_id["mc:wgc/js_only@0.1.0"].routing_reason == "non_wasm_or_external_deps_for_rl"


# ---------------------------------------------------------------------------
# 2. P0-2: Same-Cluster `--allow-version-upgrade` + Mandatory 3-Layer Decontam
# ---------------------------------------------------------------------------


def test_precheck_allow_version_upgrade_in_place_blocks_cross_stage_and_runs_decontam(
    tmp_path: Path,
) -> None:
    pq_dir = tmp_path / "parquet"
    (pq_dir / "cpt_permissive").mkdir(parents=True)
    (pq_dir / "rl_verifiable").mkdir(parents=True)
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir(parents=True)

    cpt_code = _rich_business_file("cpt_orig")
    rl_code = _rich_business_file("rl_orig")

    pl.DataFrame(
        [
            {
                "id": "cpt_1",
                "repo_cluster_id": "cluster_cpt_alpha",
                "assigned_stage": "cpt",
                "source_repo": "mooncakes:alice/upgradable_cpt",
                "sha256": "aaa",
                "text": cpt_code,
            }
        ]
    ).write_parquet(pq_dir / "cpt_permissive" / "train-00000-of-00001.parquet")

    pl.DataFrame(
        [
            {
                "id": "rl_1",
                "repo_cluster_id": "cluster_rl_locked",
                "assigned_stage": "rl_exclusive",
                "source_repo": "mooncakes:bob/upgradable_rl",
                "sha256": "bbb",
                "reference_solution": rl_code,
                "scaffold_files": json.dumps({}),
            }
        ]
    ).write_parquet(pq_dir / "rl_verifiable" / "train-00000-of-00001.parquet")

    routing_pq = manifests_dir / "cluster_routing.parquet"
    pl.DataFrame(
        [
            {
                "candidate_id": "mc:alice/upgradable_cpt@0.1.0",
                "source_type": "mooncakes",
                "module_or_repo": "alice/upgradable_cpt",
                "normalized_repo_url": "https://github.com/alice/upgradable-cpt",
                "repo_cluster_id": "cluster_cpt_alpha",
                "assigned_cluster": "cpt_cluster",
                "rl_subsplit": "",
            },
            {
                "candidate_id": "mc:bob/upgradable_rl@0.1.0",
                "source_type": "mooncakes",
                "module_or_repo": "bob/upgradable_rl",
                "normalized_repo_url": "https://github.com/bob/upgradable-rl",
                "repo_cluster_id": "cluster_rl_locked",
                "assigned_cluster": "rl_exclusive_cluster",
                "rl_subsplit": "rl_train",
            },
        ]
    ).write_parquet(routing_pq)

    idx = build_precheck_index(parquet_dir=pq_dir, manifests_dir=manifests_dir)

    holdout_tasks = [
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/22",
            original_id="mbpp_22_bell_number",
            raw_prompt="/// Compute the n-th Bell number.\nfn bell_number(n: Int) -> Int {\n",
            raw_tests="test {\n  assert_eq!(bell_number(2), 2)\n  assert_eq!(bell_number(10), 115975)\n}\n",
            adapted_1_0_tests="test {\n  assert_eq(bell_number(2), 2)\n  assert_eq(bell_number(10), 115975)\n}\n",
            expected_test_count=1,
        )
    ]
    decontam_idx = HoldoutDecontamIndex.build(holdout_tasks, run_moon_fmt=False)

    incoming = tmp_path / "incoming_upgrades"
    incoming.mkdir()

    # Case 1: Clean in-place CPT mooncakes upgrade -> accept_upgrade within same cluster & stage
    u_ok = incoming / "01_alice_cpt_v2"
    u_ok.mkdir()
    (u_ok / "moon.mod").write_text(
        'name = "alice/upgradable_cpt"\nversion = "0.2.0"\nrepository = "https://github.com/alice/upgradable-cpt"\n',
        encoding="utf-8",
    )
    (u_ok / "lib.mbt").write_text(cpt_code + "\npub fn new_v2_helper(z : Int) -> Int { z * 3 }\n", encoding="utf-8")

    # Case 2: Cross-stage attempt (RL module trying to upgrade into cpt_cluster via target_stage) -> REJECT
    u_cross_stage = incoming / "02_bob_rl_to_cpt"
    u_cross_stage.mkdir()
    (u_cross_stage / "moon.mod").write_text(
        'name = "bob/upgradable_rl"\nversion = "0.2.0"\nrepository = "https://github.com/bob/upgradable-rl"\n',
        encoding="utf-8",
    )
    (u_cross_stage / "source_manifest.json").write_text(
        json.dumps({"target_stage": "cpt_cluster"}),
        encoding="utf-8",
    )
    (u_cross_stage / "lib.mbt").write_text(rl_code, encoding="utf-8")

    # Case 3: Cross-cluster attempt (CPT module trying to move to a different repo_cluster_id) -> REJECT
    u_cross_cluster = incoming / "03_alice_wrong_cluster"
    u_cross_cluster.mkdir()
    (u_cross_cluster / "moon.mod").write_text(
        'name = "alice/upgradable_cpt"\nversion = "0.2.1"\n',
        encoding="utf-8",
    )
    (u_cross_cluster / "source_manifest.json").write_text(
        json.dumps({"repo_cluster_id": "cluster_different_999"}),
        encoding="utf-8",
    )
    (u_cross_cluster / "lib.mbt").write_text(cpt_code, encoding="utf-8")

    # Case 4: Upgraded module introduces a holdout benchmark leak -> REJECT by mandatory 3-layer decontam
    u_leaked = incoming / "04_alice_leaked_holdout"
    u_leaked.mkdir()
    (u_leaked / "moon.mod").write_text(
        'name = "alice/upgradable_cpt"\nversion = "0.2.2"\n',
        encoding="utf-8",
    )
    (u_leaked / "bell_test.mbt").write_text(
        'pub fn calc_bell(n : Int) -> Int { n }\ntest {\n  assert_eq(calc_bell(2), 2)\n  assert_eq(calc_bell(10), 115975)\n}\n',
        encoding="utf-8",
    )

    # Case 5: Upgraded CPT module copies an RL-exclusive file -> REJECT by layer3_rl_isolation
    u_rl_copy = incoming / "05_alice_copies_rl"
    u_rl_copy.mkdir()
    (u_rl_copy / "moon.mod").write_text(
        'name = "alice/upgradable_cpt"\nversion = "0.2.3"\n',
        encoding="utf-8",
    )
    (u_rl_copy / "stolen.mbt").write_text(rl_code, encoding="utf-8")

    # Default mode (`allow_version_upgrade=False`) still rejects already-ingested module
    res_default = {r.name: r for r in precheck_incoming_bundle(incoming, idx)}
    assert res_default["01_alice_cpt_v2"].status == "reject"

    # Upgrade mode (`allow_version_upgrade=True`)
    res_up = {
        r.name: r
        for r in precheck_incoming_bundle(
            incoming,
            idx,
            allow_version_upgrade=True,
            cluster_routing_path=routing_pq,
            decontam_index=decontam_idx,
        )
    }
    assert res_up["01_alice_cpt_v2"].status == "accept_upgrade"
    assert res_up["01_alice_cpt_v2"].upgrade_repo_cluster_id == "cluster_cpt_alpha"
    assert res_up["01_alice_cpt_v2"].upgrade_assigned_cluster == "cpt_cluster"
    assert res_up["01_alice_cpt_v2"].decontam_rechecked is True

    assert res_up["02_bob_rl_to_cpt"].status == "reject"
    assert res_up["02_bob_rl_to_cpt"].layer == "layer3_rl_isolation"
    assert "Cross-stage" in res_up["02_bob_rl_to_cpt"].reason

    assert res_up["03_alice_wrong_cluster"].status == "reject"
    assert res_up["03_alice_wrong_cluster"].layer == "layer3_rl_isolation"
    assert "Cross-cluster" in res_up["03_alice_wrong_cluster"].reason

    assert res_up["04_alice_leaked_holdout"].status == "reject"
    assert res_up["04_alice_leaked_holdout"].layer == "layer0_holdout_decontam"
    assert res_up["04_alice_leaked_holdout"].decontam_rechecked is True

    assert res_up["05_alice_copies_rl"].status == "reject"
    assert res_up["05_alice_copies_rl"].layer == "layer3_rl_isolation"

    # Case 6: Legacy index missing `module_clusters` AND no `--cluster-routing` -> MUST REJECT
    # rather than silently soft-binding to an empty `repo_cluster_id`.
    legacy_idx = PrecheckIndex(
        ingested_mooncakes_modules=["alice/upgradable_cpt"],
        holdout_block_patterns=idx.holdout_block_patterns,
        file_sha256=dict(idx.file_sha256),
    )
    res_no_cid = {
        r.name: r
        for r in precheck_incoming_bundle(
            incoming,
            legacy_idx,
            allow_version_upgrade=True,
            decontam_index=decontam_idx,
        )
    }
    assert res_no_cid["01_alice_cpt_v2"].status == "reject"
    assert res_no_cid["01_alice_cpt_v2"].layer == "layer3_rl_isolation"
    assert "missing repo_cluster_id binding" in res_no_cid["01_alice_cpt_v2"].reason

    # Verify CLI `--allow-version-upgrade` flag works end-to-end
    idx_gz = idx.save(tmp_path / "idx.json.gz")
    single_ok_dir = tmp_path / "single_ok"
    single_ok_dir.mkdir()
    (single_ok_dir / "alice__upgradable_cpt").mkdir()
    (single_ok_dir / "alice__upgradable_cpt" / "moon.mod").write_text(
        'name = "alice/upgradable_cpt"\nversion = "0.2.0"\n',
        encoding="utf-8",
    )
    (single_ok_dir / "alice__upgradable_cpt" / "lib.mbt").write_text(cpt_code, encoding="utf-8")
    rc = cli_main(
        [
            "precheck-incoming",
            "--index",
            str(idx_gz),
            "--incoming-dir",
            str(single_ok_dir),
            "--allow-version-upgrade",
            "--cluster-routing",
            str(routing_pq),
            "--target-stage",
            "cpt_cluster",
            "--fail-on-reject",
        ]
    )
    assert rc == 0

    # Community YAML with --allow-version-upgrade still blocks RL-exclusive modules from entering CPT/SFT
    comm_yaml = tmp_path / "comm.yaml"
    comm_yaml.write_text(
        'community_permissive_repos:\n  - repo: "bob/upgradable-rl"\n    module_name: "bob/upgradable_rl"\n    spdx: "MIT"\n',
        encoding="utf-8",
    )
    yaml_res = precheck_sources_yaml(
        comm_yaml,
        idx,
        allow_version_upgrade=True,
        cluster_routing_path=routing_pq,
        target_stage="cpt_cluster",
    )
    assert yaml_res[0].status == "reject"
    assert yaml_res[0].layer == "layer3_rl_isolation"


# ---------------------------------------------------------------------------
# 3. P0-3: Giant Data-Table Dump Filter, `.mbti`/Test Exemptions,
#          `--max-repo-bytes` Cap & Quality-Ranked File MinHash Dedup
# ---------------------------------------------------------------------------


def test_opencoder_heuristics_block_giant_font_dumps_and_exempt_mbti_and_tests() -> None:
    cfg = HeuristicFilterConfig()

    # 1. `encoded_data`: embedded base64 payload in impl file -> REJECTED
    b64_payload = "".join(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[(i * 7 + 3) % 64]
        for i in range(320)
    )
    enc_src = f'pub fn embedded_blob() -> String {{\n  "{b64_payload}"\n}}\n'
    enc_audit = audit_source_file("assets.mbt", enc_src, cfg)
    assert not enc_audit.accepted
    assert enc_audit.reason == "encoded_data"

    # 2. `dupe_lines > 0.70` (with gzip >= 0.12): rejected on impl file
    # 5 unique lines + 25 repeated copies of those lines (~83% duplicate lines, diverse enough for gzip >= 0.12)
    unique_stmts = [
        "  let alpha_state_value = compute_alpha_step(seed_input + 17) // branch one",
        "  let beta_metric_score = transform_beta_vector(alpha_state_value) // branch two",
        "  let gamma_result_norm = finalize_gamma_bucket(beta_metric_score) // branch three",
        "  let delta_error_bound = calibrate_delta_offset(gamma_result_norm) // branch four",
        "  ignore((alpha_state_value, beta_metric_score, gamma_result_norm, delta_error_bound))",
    ]
    dupe_impl = "pub fn noisy(seed_input : Int) -> Unit {\n" + "\n".join(unique_stmts * 5) + "\n}\n"
    dupe_audit = audit_source_file("noisy.mbt", dupe_impl, cfg)
    assert not dupe_audit.accepted
    assert dupe_audit.reason in ("excessive_duplicate_lines", "low_gzip_ratio")
    # Force low min_gzip_ratio to specifically assert `excessive_duplicate_lines` fires on > 0.70
    dupe_only_audit = audit_source_file(
        "noisy.mbt",
        dupe_impl,
        HeuristicFilterConfig(min_gzip_ratio=0.01, max_duplicate_line_ratio=0.70),
    )
    assert not dupe_only_audit.accepted
    assert dupe_only_audit.reason == "excessive_duplicate_lines"
    assert dupe_only_audit.duplicate_line_ratio > 0.70

    # 3. RED-LINE EXEMPTION: `pkg.generated.mbti` with autogen header & repeated signatures MUST PASS
    mbti_src = (
        "// Generated using `moon info`, DON'T EDIT IT\n"
        'package "acme/demo"\n\n'
        "// Values\n"
        + "pub fn op(Int, Int) -> Int\n" * 40
    )
    mbti_audit = audit_source_file("pkg.generated.mbti", mbti_src, cfg)
    assert mbti_audit.accepted is True

    # 4. RED-LINE EXEMPTION: `*_test.mbt` / `*_wbtest.mbt` with dense repeated assertions MUST PASS
    dense_test_src = (
        'test "dense_assertions" {\n'
        + "  assert_eq(check_value(1, 2, 3, 4), 10)\n" * 35
        + "}\n"
    )
    assert audit_source_file("math_test.mbt", dense_test_src, cfg).accepted is True
    assert audit_source_file("internal_wbtest.mbt", dense_test_src, cfg).accepted is True

    # 5. Giant zero-test font/constant table dump (`gmlewis/mbt-fonts-*` pattern) -> REJECTED whole module
    glyph_chunk = (
        "pub let glyph_coords : FixedArray[Int] = [\n"
        + ",\n".join(f"  {i}, {i * 2}, {i * 3}, {i * 5}, {i * 7}, {i * 11}" for i in range(1800))
        + "\n]\n"
    )
    font_dump_files = {f"font_part_{k}.mbt": glyph_chunk for k in range(12)}
    font_dump_files["api.mbt"] = _rich_business_file("font_api")
    font_audit = audit_module_heuristics(font_dump_files, cfg)
    assert not font_audit.accepted
    assert font_audit.reason == "giant_zero_test_data_table_dump"


def test_cpt_max_repo_bytes_cap_preserves_mbti_tests_and_valid_fim_spans() -> None:
    routed = {
        "candidate_id": "gh:big/repo@abc",
        "source_type": "custom",
        "module_or_repo": "big/repo",
        "version_or_sha": "abc",
        "normalized_repo_url": "https://github.com/big/repo",
        "author": "big",
        "repo_cluster_id": "cluster_big_repo",
        "cluster_member_count": 1,
        "assigned_cluster": "cpt_cluster",
        "allowed_stages": ["cpt", "sft"],
        "rl_subsplit": "",
        "license_status": "permissive",
        "spdx_license": "Apache-2.0",
        "stage_lock": "auto",
        "quality_tier": "tier1_verified",
        "impl_file_count": 10,
        "test_file_count": 1,
        "test_block_count": 4,
        "routing_reason": "test",
    }
    files: dict[str, str] = {
        "moon.mod": 'name = "big/repo"\nversion = "0.1.0"\n',
        "pkg.generated.mbti": (
            "// Generated using `moon info`, DON'T EDIT IT\n"
            'package "big/repo"\n\n'
            "// Values\n"
            "pub fn make_f0_0(Int, Int) -> Point_f0_0\n"
        ),
        "a_test.mbt": 'test "keep_test" {\n  assert_eq(1 + 1, 2)\n}\n',
    }
    for i in range(10):
        files[f"mod_{i:02d}.mbt"] = _rich_business_file(f"f{i}", repeat_blocks=4)

    cap_bytes = 6000
    recs, mod_audit, rej = pack_verified_module(
        routed=routed,
        files=files,
        quality_tier="tier1_verified",
        config=CptBuilderConfig(max_repo_bytes=cap_bytes),
    )
    assert rej == ""
    assert mod_audit is not None and mod_audit.accepted
    assert len(recs) >= 1
    total_packed_bytes = sum(len(r.text.encode("utf-8")) for r in recs)
    assert total_packed_bytes <= cap_bytes
    combined = "\n".join(r.text for r in recs)
    assert "// === File: moon.mod ===" in combined
    assert "// === File: pkg.generated.mbti ===" in combined
    for r in recs:
        validate_fim_spans_utf8(r.text, r.fim_spans)


def test_quality_ranked_minhash_dedup_prefers_v1_upstream_over_stale_fork() -> None:
    """Verify strict 6-tuple quality ranking:
    `(moon_test_pass, moon_check_pass, is_v1_manifest [moon.mod > moon.mod.json],
      is_mooncakes, -pushed_at, -stars)` so stale forks never displace 1.0 upstreams.
    """
    shared_body = "\n".join(
        f"pub fn poly_eval_{i}(a : Int, b : Int) -> Int {{ (a * {i + 2}) + (b * {i + 5}) }}"
        for i in range(25)
    ) + "\n"

    # Case A: Old fork has longer text & smaller doc_id, but upstream passes `moon test`
    stale_fork = DedupItem(
        doc_id="aaa_stale_fork",
        text=shared_body + "// extra long fork comment padding\n",
        quality_meta=DedupQualityMeta(
            moon_test_pass=False,
            moon_check_pass=True,
            is_v1_manifest=False,
            is_mooncakes=False,
            pushed_at="2024-06-01T00:00:00Z",
            stars=500,
        ),
    )
    upstream_v1 = DedupItem(
        doc_id="zzz_upstream_v1",
        text=shared_body,
        quality_meta=DedupQualityMeta(
            moon_test_pass=True,
            moon_check_pass=True,
            is_v1_manifest=True,
            is_mooncakes=True,
            pushed_at="2026-11-15T00:00:00Z",
            stars=10,
        ),
    )
    res_a = deduplicate_files_by_quality([stale_fork, upstream_v1], DedupConfig())
    assert res_a.kept_ids == ("zzz_upstream_v1",)

    # Case B: Tie on moon_test & moon_check -> `moon.mod` (is_v1_manifest=True) beats `moon.mod.json`
    legacy_mod = DedupItem(
        doc_id="aaa_legacy_json",
        text=shared_body,
        metadata={
            "moon_test_pass": True,
            "moon_check_pass": True,
            "is_v1_manifest": False,
            "is_mooncakes": True,
            "pushed_at": "2026-12-01T00:00:00Z",
            "stars": 999,
        },
    )
    modern_mod = DedupItem(
        doc_id="zzz_modern_dsl",
        text=shared_body,
        metadata={
            "moon_test_pass": True,
            "moon_check_pass": True,
            "is_v1_manifest": True,
            "is_mooncakes": False,
            "pushed_at": "2026-01-01T00:00:00Z",
            "stars": 1,
        },
    )
    res_b = deduplicate_documents([legacy_mod, modern_mod], DedupConfig())
    assert res_b.kept_ids == ("zzz_modern_dsl",)

    # Case C: Tie on all 4 booleans -> newer `pushed_at` wins; tie on `pushed_at` -> more `stars` wins
    older_hi_star = DedupItem(
        doc_id="aaa_older",
        text=shared_body,
        quality_meta=DedupQualityMeta(
            moon_test_pass=True,
            moon_check_pass=True,
            is_v1_manifest=True,
            is_mooncakes=True,
            pushed_at="2026-01-01T00:00:00Z",
            stars=500,
        ),
    )
    newer_lo_star = DedupItem(
        doc_id="bbb_newer_lo",
        text=shared_body,
        quality_meta=DedupQualityMeta(
            moon_test_pass=True,
            moon_check_pass=True,
            is_v1_manifest=True,
            is_mooncakes=True,
            pushed_at="2026-12-01T00:00:00Z",
            stars=2,
        ),
    )
    newer_hi_star = DedupItem(
        doc_id="ccc_newer_hi",
        text=shared_body,
        quality_meta=DedupQualityMeta(
            moon_test_pass=True,
            moon_check_pass=True,
            is_v1_manifest=True,
            is_mooncakes=True,
            pushed_at="2026-12-01T00:00:00Z",
            stars=42,
        ),
    )
    res_c = deduplicate_files_by_quality([older_hi_star, newer_lo_star, newer_hi_star], DedupConfig())
    assert res_c.kept_ids == ("ccc_newer_hi",)

    # Verify CptCorpusBuilder.finalize_splits forwards `quality_meta` into DedupItem
    builder = CptCorpusBuilder(config=CptBuilderConfig(enforce_cap_on_small_sample=False))
    rec_fork = CptCorpusRecord(
        id="cpt_fork",
        repo_cluster_id="cluster_fork",
        assigned_stage="cpt",
        source_repo="fork/pkg",
        source_version_or_sha="old",
        spdx_license="MIT",
        moonc_version="v1.0.0",
        quality_tier="tier1_verified",
        sha256="111",
        text=shared_body,
        doc_type="module_pack",
        fim_spans=(),
        token_count=100,
        quality_meta=DedupQualityMeta(moon_test_pass=False, moon_check_pass=True, is_v1_manifest=False),
    )
    rec_up = CptCorpusRecord(
        id="cpt_upstream",
        repo_cluster_id="cluster_up",
        assigned_stage="cpt",
        source_repo="up/pkg",
        source_version_or_sha="new",
        spdx_license="MIT",
        moonc_version="v1.0.0",
        quality_tier="tier1_verified",
        sha256="222",
        text=shared_body,
        doc_type="module_pack",
        fim_spans=(),
        token_count=100,
        quality_meta=DedupQualityMeta(moon_test_pass=True, moon_check_pass=True, is_v1_manifest=True),
    )
    fin = builder.finalize_splits([rec_fork, rec_up])
    assert [r.id for r in fin.cpt_permissive] == ["cpt_upstream"]
