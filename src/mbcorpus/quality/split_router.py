"""Disjoint repository-cluster router (`split_router`) isolating CPT/SFT from RLVR.

Computes deterministic `repo_cluster_id` groups via Union-Find across:
  1. Validated canonical repository URLs (keeping monorepos and mirrors together
     while ignoring placeholder values such as `"none"` or `"N/A"`),
  2. Nested module namespaces (`<author>/<root_mod>/*`), and
  3. Datasketch MinHash LSH near-duplicate code similarity (`Jaccard >= threshold`,
     keeping cross-author forks and vendored copies in the same split).

Then enforces stage locks (`moonbitlang/core` & stdlib -> `cpt_only`, `CC-BY-SA-4.0`
docs -> `cpt_cluster` docs-only), carves out a stratified 15%-20% (default 18%)
`rl_exclusive_cluster` from test-rich `tier1_verified` permissive clusters, persists
`data/manifests/cluster_routing.parquet` (Zstd), and asserts `set(cpt) & set(rl) == ∅`.
"""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from datasketch import MinHash, MinHashLSH
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from mbcorpus.ingest.github_repos import normalize_github_url
from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    write_text_lf_nobom,
)
from mbcorpus._resources import get_config_path
from mbcorpus.quality.decontaminate import (
    CandidateDecontamResult,
    CandidateFileInput,
    CandidatePackageInput,
    HoldoutDecontamIndex,
    decontaminate_candidates,
    tokenize_moonbit_for_decontam,
)
from mbcorpus.quality.license_gate import evaluate_spdx_expression, load_license_policy
from mbcorpus.toolchain.config_migrator import (
    load_json_lenient_or_none,
    parse_supported_targets_expr,
    strip_comments_outside_strings,
)
from mbcorpus.toolchain.mooncakes_deps import (
    OfflineDepMetadata,
    is_safe_dep_module_name,
    parse_moon_mod_external_deps,
    parse_moon_pkg_imported_paths,
)

DEFAULT_PIPELINE_CONFIG: Path = get_config_path("pipeline.yaml")
DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")

AssignedCluster = Literal["cpt_cluster", "rl_exclusive_cluster"]
StageLockKind = Literal["cpt_only", "cpt_or_sft", "auto", "docs_cc_by_sa"]
RlSubsplit = Literal["", "rl_train", "rl_val"]

_FOUNDATION_CPT_ONLY_SLUGS: frozenset[str] = frozenset(
    {
        "moonbitlang/core",
        "moonbitlang/async",
        "moonbitlang/parser",
        "moonbitlang/quickcheck",
        "moonbitlang/lexer",
        "moonbitlang/moon_config",
        "moonbitlang/x",
    }
)

_PLACEHOLDER_REPO_SEGMENTS: frozenset[str] = frozenset(
    {
        "",
        "-",
        "_",
        "n",
        "a",
        "na",
        "n-a",
        "none",
        "null",
        "nil",
        "todo",
        "tbd",
        "unknown",
        "private",
        "local",
        "example",
    }
)

_VALID_CANONICAL_REPO_URL_RE = re.compile(
    r"^https?://([a-z0-9.-]+\.[a-z]{2,})/([^/\s]+)/([^/\s]+)$"
)

# Matches MoonBit 1.0 `TopTest` blocks including optional escaped-quote names and
# optional test/bench parameter lists (`test "snap" (t : @test.T) {` or `test (b : @bench.T) {`).
_TOP_TEST_DECL_RE = re.compile(
    r'(?m)^[ \t]*(?:async[ \t]+)?test(?:[ \t]+"(?:\\.|[^"\\\n])*")?(?:[ \t]*\([^)\n]*\))?[ \t]*\{'
)

CLUSTER_ROUTING_ARROW_SCHEMA = pa.schema(
    [
        pa.field("candidate_id", pa.string(), nullable=False),
        pa.field("source_type", pa.string(), nullable=False),
        pa.field("module_or_repo", pa.string(), nullable=False),
        pa.field("version_or_sha", pa.string(), nullable=False),
        pa.field("normalized_repo_url", pa.string(), nullable=False),
        pa.field("author", pa.string(), nullable=False),
        pa.field("repo_cluster_id", pa.string(), nullable=False),
        pa.field("cluster_member_count", pa.int32(), nullable=False),
        pa.field("assigned_cluster", pa.string(), nullable=False),
        pa.field("allowed_stages", pa.list_(pa.string()), nullable=False),
        pa.field("rl_subsplit", pa.string(), nullable=False),
        pa.field("license_status", pa.string(), nullable=False),
        pa.field("spdx_license", pa.string(), nullable=False),
        pa.field("stage_lock", pa.string(), nullable=False),
        pa.field("quality_tier", pa.string(), nullable=False),
        pa.field("impl_file_count", pa.int32(), nullable=False),
        pa.field("test_file_count", pa.int32(), nullable=False),
        pa.field("test_block_count", pa.int32(), nullable=False),
        pa.field("routing_reason", pa.string(), nullable=False),
    ]
)


@dataclass(frozen=True)
class PinnedClusterEntry:
    """Immutable routing lock for an existing cluster (e.g. from v1.5 `cluster_routing.parquet`)."""

    repo_cluster_id: str
    assigned_cluster: AssignedCluster
    rl_subsplit: RlSubsplit = ""
    normalized_repo_urls: frozenset[str] = frozenset()
    module_slugs: frozenset[str] = frozenset()
    candidate_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SplitRouterConfig:
    """Configuration for `repo_cluster_id` clustering and CPT vs RLVR split routing."""

    rl_exclusive_cluster_ratio: float = 0.18
    rl_val_ratio_within_rl: float = 0.10
    random_seed: int = 20261202
    minhash_num_perm: int = 128
    minhash_jaccard_threshold: float = 0.85
    min_shingle_tokens: int = 5
    min_test_blocks_for_rl: int = 2
    min_impl_files_for_rl: int = 1
    require_tier1_for_rl: bool = True
    repo_stage_locks: Mapping[str, StageLockKind] = field(default_factory=dict)
    pinned_clusters_manifest: Path | None = None
    frozen_rl_val_cluster_ids: frozenset[str] = frozenset()
    pinned_cluster_assignments: Mapping[str, PinnedClusterEntry] = field(default_factory=dict)
    allowed_external_rl_deps: frozenset[str] = frozenset()
    offline_dep_store_index: Mapping[str, OfflineDepMetadata] | None = None


@dataclass(frozen=True)
class RoutableCandidate:
    """Clean candidate module/repo/docs unit ready for `repo_cluster_id` assignment."""

    candidate_id: str
    module_or_repo: str
    source_type: Literal["mooncakes", "official_repo", "official_docs", "custom"] = "mooncakes"
    version_or_sha: str = ""
    repo_url: str = ""
    author: str = ""
    license_status: str = "permissive"
    spdx_license: str = "Apache-2.0"
    contaminated: bool = False
    has_dangerous_hooks: bool = False
    stage_lock: str = ""
    quality_tier: str = "tier1_verified"
    files: tuple[CandidateFileInput, ...] = ()
    impl_file_count: int | None = None
    test_file_count: int | None = None
    test_block_count: int | None = None
    is_wasm_self_contained: bool | None = None
    precomputed_minhash: tuple[Any, Any] | None = None


@dataclass(frozen=True)
class ExcludedCandidateRecord:
    """Audit record for an input candidate rejected before routing."""

    candidate_id: str
    module_or_repo: str
    reason: str


@dataclass(frozen=True)
class RoutedCandidateRecord:
    """Final locked routing assignment for a single clean candidate."""

    candidate_id: str
    source_type: str
    module_or_repo: str
    version_or_sha: str
    normalized_repo_url: str
    author: str
    repo_cluster_id: str
    cluster_member_count: int
    assigned_cluster: AssignedCluster
    allowed_stages: tuple[str, ...]
    rl_subsplit: RlSubsplit
    license_status: str
    spdx_license: str
    stage_lock: StageLockKind
    quality_tier: str
    impl_file_count: int
    test_file_count: int
    test_block_count: int
    routing_reason: str

    def to_row_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source_type": self.source_type,
            "module_or_repo": self.module_or_repo,
            "version_or_sha": self.version_or_sha,
            "normalized_repo_url": self.normalized_repo_url,
            "author": self.author,
            "repo_cluster_id": self.repo_cluster_id,
            "cluster_member_count": int(self.cluster_member_count),
            "assigned_cluster": self.assigned_cluster,
            "allowed_stages": list(self.allowed_stages),
            "rl_subsplit": self.rl_subsplit,
            "license_status": self.license_status,
            "spdx_license": self.spdx_license,
            "stage_lock": self.stage_lock,
            "quality_tier": self.quality_tier,
            "impl_file_count": int(self.impl_file_count),
            "test_file_count": int(self.test_file_count),
            "test_block_count": int(self.test_block_count),
            "routing_reason": self.routing_reason,
        }


@dataclass(frozen=True)
class RoutingResult:
    """Complete output of `route_candidates`, including verified disjoint cluster sets."""

    records: tuple[RoutedCandidateRecord, ...]
    excluded: tuple[ExcludedCandidateRecord, ...]
    cpt_cluster_ids: frozenset[str]
    rl_cluster_ids: frozenset[str]
    rl_train_cluster_ids: frozenset[str]
    rl_val_cluster_ids: frozenset[str]
    eligible_rl_cluster_count: int

    def to_arrow_table(self) -> pa.Table:
        if not self.records:
            empty_cols = {
                f.name: pa.array([], type=f.type) for f in CLUSTER_ROUTING_ARROW_SCHEMA
            }
            return pa.Table.from_pydict(empty_cols, schema=CLUSTER_ROUTING_ARROW_SCHEMA)
        rows = [r.to_row_dict() for r in self.records]
        return pa.Table.from_pylist(rows, schema=CLUSTER_ROUTING_ARROW_SCHEMA)

    def to_polars(self) -> pl.DataFrame:
        return pl.from_arrow(self.to_arrow_table())


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _normalize_slug(raw: str) -> str:
    s = raw.strip().split("@", 1)[0].strip("/").lower()
    if s.endswith(".git"):
        s = s[:-4]
    return s


def _canonical_cluster_repo_url(raw_url: str) -> str:
    """Normalize `raw_url` and accept ONLY valid `https://<host>/<owner>/<repo>` URLs
    whose `<owner>` and `<repo>` are not placeholders (`"none"`, `"N/A"`, `"todo"`, etc.).
    """
    if not raw_url or not raw_url.strip():
        return ""
    if raw_url.strip().lower() in _PLACEHOLDER_REPO_SEGMENTS or raw_url.strip().lower() in ("n/a", "no/repo"):
        return ""
    norm = normalize_github_url(raw_url)
    m = _VALID_CANONICAL_REPO_URL_RE.match(norm)
    if not m:
        return ""
    host, owner, repo = m.group(1), m.group(2), m.group(3)
    if host in ("example.com", "example.org", "localhost"):
        return ""
    if owner in _PLACEHOLDER_REPO_SEGMENTS or repo in _PLACEHOLDER_REPO_SEGMENTS:
        return ""
    return norm


def _infer_author(module_or_repo: str, normalized_repo_url: str) -> str:
    slug = _normalize_slug(module_or_repo)
    if "/" in slug:
        first = slug.split("/", 1)[0].strip()
        if first:
            return first
    m = _VALID_CANONICAL_REPO_URL_RE.match(normalized_repo_url)
    if m:
        return m.group(2).strip().lower()
    return slug or "unknown"


def _root_module_prefix(module_or_repo: str, author: str) -> str:
    """Normalize nested module paths (`author/mod/subpkg` -> `author/mod`) so monorepo
    subpackages without repository URLs are grouped into the same cluster while distinct
    packages by the same org (`moonbitlang/core` vs `moonbitlang/openseek`) stay separate.
    """
    slug = _normalize_slug(module_or_repo)
    parts = [p for p in slug.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    if len(parts) == 1 and author and author != "unknown":
        return f"{author.lower()}/{parts[0]}"
    return ""


def _is_test_mbt_path(rel_path: str) -> bool:
    fname = rel_path.rsplit("/", 1)[-1].lower()
    return fname.endswith(("_test.mbt", "_wbtest.mbt")) or fname in ("test.mbt", "tests.mbt")


def _count_files_and_tests(files: Sequence[CandidateFileInput]) -> tuple[int, int, int]:
    impl_files = 0
    test_files = 0
    test_blocks = 0
    for f in files:
        low = f.rel_path.lower()
        if not low.endswith(".mbt"):
            continue
        blocks_in_file = len(_TOP_TEST_DECL_RE.findall(f.content))
        test_blocks += blocks_in_file
        if _is_test_mbt_path(low):
            test_files += 1
        else:
            impl_files += 1
    return impl_files, test_files, test_blocks


def load_pinned_clusters(manifest_path: Path) -> dict[str, PinnedClusterEntry]:
    """Load pinned cluster locks from a prior `cluster_routing.parquet` or JSON lock manifest.

    Supports:
      - Parquet tables conforming to `CLUSTER_ROUTING_ARROW_SCHEMA`.
      - JSON list of row dicts (same fields as `cluster_routing.parquet`).
      - JSON dict with `clusters` / `pinned_clusters` (mapping or list), or
        split-set format (`rl_val_cluster_ids`, `rl_train_cluster_ids`, `cpt_cluster_ids`,
        `exclusive_cluster_ids`).
    """
    src = Path(manifest_path)
    if not src.is_file():
        raise FileNotFoundError(f"Pinned clusters manifest not found: {src}")

    accum: dict[str, dict[str, Any]] = {}

    def _register(
        cid: str,
        assigned: str,
        subsplit: str,
        *,
        urls: Iterable[str] = (),
        slugs: Iterable[str] = (),
        cand_ids: Iterable[str] = (),
    ) -> None:
        clean_cid = str(cid or "").strip()
        if not clean_cid:
            return
        clean_assigned = str(assigned or "").strip()
        if clean_assigned not in ("cpt_cluster", "rl_exclusive_cluster"):
            raise ValueError(
                f"Invalid assigned_cluster={clean_assigned!r} for pinned cluster {clean_cid!r}"
            )
        clean_sub = str(subsplit or "").strip()
        if clean_assigned == "rl_exclusive_cluster":
            if clean_sub not in ("rl_train", "rl_val"):
                raise ValueError(
                    f"Pinned rl_exclusive_cluster {clean_cid!r} requires rl_subsplit in "
                    f"('rl_train', 'rl_val'), got {clean_sub!r}"
                )
        else:
            clean_sub = ""

        entry = accum.get(clean_cid)
        if entry is None:
            entry = {
                "assigned_cluster": clean_assigned,
                "rl_subsplit": clean_sub,
                "urls": set(),
                "slugs": set(),
                "cand_ids": set(),
            }
            accum[clean_cid] = entry
        else:
            if entry["assigned_cluster"] != clean_assigned or entry["rl_subsplit"] != clean_sub:
                raise ValueError(
                    f"Conflicting pinned cluster assignment for {clean_cid!r}: "
                    f"({entry['assigned_cluster']}, {entry['rl_subsplit']}) vs ({clean_assigned}, {clean_sub})"
                )

        for raw_u in urls:
            nu = _canonical_cluster_repo_url(str(raw_u or ""))
            if nu:
                entry["urls"].add(nu)
        for raw_s in slugs:
            ns = _normalize_slug(str(raw_s or ""))
            if ns:
                entry["slugs"].add(ns)
        for raw_c in cand_ids:
            nc = str(raw_c or "").strip()
            if nc:
                entry["cand_ids"].add(nc)

    if src.suffix.lower() == ".parquet":
        rows = pq.read_table(src).to_pylist()
        for row in rows:
            _register(
                str(row.get("repo_cluster_id") or ""),
                str(row.get("assigned_cluster") or ""),
                str(row.get("rl_subsplit") or ""),
                urls=(row.get("normalized_repo_url"),),
                slugs=(row.get("module_or_repo"),),
                cand_ids=(row.get("candidate_id"),),
            )
    else:
        raw = json.loads(read_text_bom_safe(src))
        if isinstance(raw, list):
            for row in raw:
                if not isinstance(row, Mapping):
                    continue
                _register(
                    str(row.get("repo_cluster_id") or ""),
                    str(row.get("assigned_cluster") or ""),
                    str(row.get("rl_subsplit") or ""),
                    urls=row.get("normalized_repo_urls") or (row.get("normalized_repo_url"),),
                    slugs=row.get("module_slugs") or (row.get("module_or_repo"),),
                    cand_ids=row.get("candidate_ids") or (row.get("candidate_id"),),
                )
        elif isinstance(raw, Mapping):
            container = raw.get("clusters") or raw.get("pinned_clusters")
            if isinstance(container, Mapping):
                for cid, val in container.items():
                    if not isinstance(val, Mapping):
                        continue
                    _register(
                        str(val.get("repo_cluster_id") or cid),
                        str(val.get("assigned_cluster") or ""),
                        str(val.get("rl_subsplit") or ""),
                        urls=val.get("normalized_repo_urls") or val.get("urls") or (val.get("normalized_repo_url"),),
                        slugs=val.get("module_slugs") or val.get("modules") or (val.get("module_or_repo"),),
                        cand_ids=val.get("candidate_ids") or (val.get("candidate_id"),),
                    )
            elif isinstance(container, list):
                for row in container:
                    if not isinstance(row, Mapping):
                        continue
                    _register(
                        str(row.get("repo_cluster_id") or ""),
                        str(row.get("assigned_cluster") or ""),
                        str(row.get("rl_subsplit") or ""),
                        urls=row.get("normalized_repo_urls") or val_or_empty(row.get("urls")) or (row.get("normalized_repo_url"),),
                        slugs=row.get("module_slugs") or val_or_empty(row.get("modules")) or (row.get("module_or_repo"),),
                        cand_ids=row.get("candidate_ids") or (row.get("candidate_id"),),
                    )
            for cid in raw.get("rl_val_cluster_ids") or raw.get("frozen_rl_val_cluster_ids") or ():
                _register(str(cid), "rl_exclusive_cluster", "rl_val")
            rl_val_seen = set(accum.keys())
            for cid in raw.get("rl_train_cluster_ids") or ():
                _register(str(cid), "rl_exclusive_cluster", "rl_train")
            for cid in raw.get("exclusive_cluster_ids") or ():
                if str(cid).strip() and str(cid).strip() not in rl_val_seen and str(cid).strip() not in accum:
                    _register(str(cid), "rl_exclusive_cluster", "rl_train")
            for cid in raw.get("cpt_cluster_ids") or ():
                _register(str(cid), "cpt_cluster", "")
        else:
            raise ValueError(f"Unsupported pinned clusters JSON root type: {type(raw)!r}")

    return {
        cid: PinnedClusterEntry(
            repo_cluster_id=cid,
            assigned_cluster=info["assigned_cluster"],
            rl_subsplit=info["rl_subsplit"],
            normalized_repo_urls=frozenset(info["urls"]),
            module_slugs=frozenset(info["slugs"]),
            candidate_ids=frozenset(info["cand_ids"]),
        )
        for cid, info in sorted(accum.items())
    }


def val_or_empty(val: Any) -> tuple[Any, ...]:
    if isinstance(val, (list, tuple, set, frozenset)):
        return tuple(val)
    return ()


def load_split_router_config(
    pipeline_yaml: Path | None = None,
    sources_yaml: Path | None = None,
    *,
    pinned_clusters_manifest: Path | None = None,
    frozen_rl_val_cluster_ids: Iterable[str] = (),
    allowed_external_rl_deps: Iterable[str] = (),
    offline_dep_store_index: Mapping[str, OfflineDepMetadata] | None = None,
) -> SplitRouterConfig:
    """Load `SplitRouterConfig` from `configs/pipeline.yaml` and `configs/sources.yaml`."""
    p_path = pipeline_yaml or DEFAULT_PIPELINE_CONFIG
    s_path = sources_yaml or DEFAULT_SOURCES_CONFIG

    p_cfg: dict[str, Any] = {}
    if p_path.is_file():
        p_cfg = yaml.safe_load(read_text_bom_safe(p_path)) or {}

    qf = p_cfg.get("quality_filters") or {}
    sr = p_cfg.get("split_routing") or {}

    rl_ratio = float(sr.get("rl_exclusive_cluster_ratio", 0.18))
    rl_val_ratio = float(sr.get("rl_val_ratio_within_rl", 0.10))
    seed = int(sr.get("random_seed", 20261202))
    num_perm = int(qf.get("minhash_num_perm", 128))
    jaccard_thresh = float(qf.get("minhash_jaccard_threshold", 0.85))

    if not (0.0 < rl_ratio < 1.0):
        raise ValueError(f"rl_exclusive_cluster_ratio must be in (0, 1), got {rl_ratio}")
    if not (0.0 <= rl_val_ratio < 1.0):
        raise ValueError(f"rl_val_ratio_within_rl must be in [0, 1), got {rl_val_ratio}")

    locks: dict[str, StageLockKind] = {}
    for slug in _FOUNDATION_CPT_ONLY_SLUGS:
        locks[slug] = "cpt_only"
        locks[f"https://github.com/{slug}"] = "cpt_only"

    if s_path.is_file():
        s_cfg = yaml.safe_load(read_text_bom_safe(s_path)) or {}
        for entry in s_cfg.get("official_permissive_repos") or []:
            if not isinstance(entry, Mapping):
                continue
            raw_lock = str(entry.get("stage_lock") or "auto").strip()
            lock_val: StageLockKind = (
                raw_lock if raw_lock in ("cpt_only", "cpt_or_sft", "auto") else "auto"  # type: ignore[assignment]
            )
            repo_slug = _normalize_slug(str(entry.get("repo") or ""))
            norm_url = _canonical_cluster_repo_url(str(entry.get("url") or repo_slug))
            if repo_slug:
                locks[repo_slug] = lock_val
            if norm_url:
                locks[norm_url] = lock_val

        docs_cfg = s_cfg.get("official_docs") or {}
        if isinstance(docs_cfg, Mapping):
            docs_repo = _normalize_slug(str(docs_cfg.get("repo") or ""))
            docs_url = _canonical_cluster_repo_url(str(docs_cfg.get("url") or docs_repo))
            if docs_repo:
                locks[docs_repo] = "docs_cc_by_sa"
            if docs_url:
                locks[docs_url] = "docs_cc_by_sa"

    raw_pin_manifest = pinned_clusters_manifest
    if raw_pin_manifest is None and sr.get("pinned_clusters_manifest"):
        raw_pin_manifest = Path(str(sr["pinned_clusters_manifest"]))
    cfg_frozen_val = {
        str(c).strip()
        for c in (sr.get("frozen_rl_val_cluster_ids") or ())
        if str(c).strip()
    }
    cfg_frozen_val.update(str(c).strip() for c in frozen_rl_val_cluster_ids if str(c).strip())

    cfg_allowed_ext = {
        str(d).strip()
        for d in (sr.get("allowed_external_rl_deps") or ())
        if str(d).strip()
    }
    cfg_allowed_ext.update(str(d).strip() for d in allowed_external_rl_deps if str(d).strip())

    return SplitRouterConfig(
        rl_exclusive_cluster_ratio=rl_ratio,
        rl_val_ratio_within_rl=rl_val_ratio,
        random_seed=seed,
        minhash_num_perm=num_perm,
        minhash_jaccard_threshold=jaccard_thresh,
        repo_stage_locks=locks,
        pinned_clusters_manifest=raw_pin_manifest,
        frozen_rl_val_cluster_ids=frozenset(cfg_frozen_val),
        allowed_external_rl_deps=frozenset(cfg_allowed_ext),
        offline_dep_store_index=offline_dep_store_index,
    )


def _compute_candidate_minhash(
    files: Sequence[CandidateFileInput],
    *,
    num_perm: int,
    shingle_tokens: int,
) -> MinHash | None:
    """Compute a deterministic `datasketch.MinHash` signature over raw MoonBit token shingles."""
    shingles: set[bytes] = set()
    for f in sorted(files, key=lambda x: x.rel_path):
        if not f.rel_path.lower().endswith(".mbt"):
            continue
        toks = tokenize_moonbit_for_decontam(f.content)
        values = [f"{t.kind}:{t.value}" for t in toks]
        if len(values) < shingle_tokens:
            continue
        for idx in range(len(values) - shingle_tokens + 1):
            shingle_str = " ".join(values[idx : idx + shingle_tokens])
            shingles.add(shingle_str.encode("utf-8"))

    if not shingles:
        return None

    mh = MinHash(num_perm=num_perm, seed=1)
    mh.update_batch(list(shingles))
    return mh


def _compute_candidate_minhash_worker(
    payload: tuple[int, tuple[CandidateFileInput, ...], int, int],
) -> tuple[int, tuple[Any, Any] | None]:
    idx, files, num_perm, shingle_tokens = payload
    mh = _compute_candidate_minhash(
        files,
        num_perm=num_perm,
        shingle_tokens=shingle_tokens,
    )
    if mh is None:
        return idx, None
    return idx, (mh.hashvalues, getattr(mh, "scheme", None))


def precompute_routing_features(
    files: Sequence[CandidateFileInput],
    config: SplitRouterConfig | None = None,
) -> tuple[int, int, int, bool, tuple[Any, Any] | None]:
    """Compute `(impl_file_count, test_file_count, test_block_count, is_wasm_self_contained,
    packed_minhash)` so large-scale streaming callers can drop raw file strings from RAM
    before invoking `route_candidates`.
    """
    cfg = config or load_split_router_config()
    impl_c, test_fc, test_bc = _count_files_and_tests(files)
    is_wasm = _is_wasm_self_contained_for_rl(
        files,
        allowed_external_rl_deps=cfg.allowed_external_rl_deps,
        offline_dep_store_index=cfg.offline_dep_store_index,
    )
    mh = _compute_candidate_minhash(
        files,
        num_perm=cfg.minhash_num_perm,
        shingle_tokens=cfg.min_shingle_tokens,
    )
    packed_mh = (mh.hashvalues, getattr(mh, "scheme", None)) if mh is not None else None
    return impl_c, test_fc, test_bc, is_wasm, packed_mh


_NON_WASM_TARGETS: frozenset[str] = frozenset({"native", "c", "llvm", "js"})
_EXTERN_C_FFI_RE = re.compile(r'\bextern\s+"(?:C|c)"')
_MOD_IMPORT_BLOCK_RE = re.compile(r"\bimport\s*\{([^}]*)\}", re.DOTALL)
_MOD_PREF_TARGET_RE = re.compile(
    r'(?m)^[ \t]*preferred[-_]target[ \t]*=[ \t]*"([^"\r\n]+)"'
)
_MOD_SUPP_TARGETS_RE = re.compile(
    r'(?m)^[ \t]*supported[-_]targets[ \t]*=[ \t]*"([^"\r\n]+)"'
)


def _external_deps_allowed_for_rl(
    direct_deps: Sequence[str],
    imported_pkg_paths: Sequence[str],
    *,
    allowed_external_rl_deps: frozenset[str] | Iterable[str] = (),
    offline_dep_store_index: Mapping[str, OfflineDepMetadata] | None = None,
) -> bool:
    """Validate that all direct & transitive external deps satisfy all 4 offline RLVR invariants:
      (a) hit both `allowed_external_rl_deps` whitelist and `offline_dep_store_index`,
      (b) strictly permissive SPDX license,
      (c) zero dangerous build hooks (`config_guard`),
      (d) zero `extern "C"` FFI in every imported subpackage.
    """
    if not direct_deps:
        return True
    whitelist = frozenset(str(d).strip() for d in allowed_external_rl_deps if str(d).strip())
    if not whitelist or offline_dep_store_index is None:
        return False

    policy = load_license_policy()
    queue: deque[tuple[str, bool]] = deque((d, True) for d in direct_deps)
    visited: set[str] = set()

    while queue:
        dep_mod, is_direct = queue.popleft()
        if dep_mod in visited:
            continue
        visited.add(dep_mod)

        # (a) Strict whitelist & offline dep cache membership
        if not is_safe_dep_module_name(dep_mod) or dep_mod not in whitelist:
            return False
        meta = offline_dep_store_index.get(dep_mod)
        if meta is None:
            return False

        # (b) Strictly permissive SPDX license
        if meta.license_status != "permissive":
            return False
        if meta.spdx_license:
            if evaluate_spdx_expression(meta.spdx_license, policy) != "permissive":
                return False

        # (c) Zero dangerous build hooks (`pre-build` / `postadd`)
        if meta.has_dangerous_hooks:
            return False

        # (d) Zero `extern "C"` in imported subpackages
        if is_direct:
            matching_imports = [
                p
                for p in imported_pkg_paths
                if p == dep_mod or p.startswith(dep_mod + "/")
            ]
            if matching_imports:
                for imp_path in matching_imports:
                    if imp_path in meta.subpkg_extern_c:
                        if meta.subpkg_extern_c[imp_path]:
                            return False
                    elif meta.has_extern_c:
                        return False
            elif meta.subpkg_extern_c:
                if meta.subpkg_extern_c.get(dep_mod, meta.has_extern_c):
                    return False
            elif meta.has_extern_c:
                return False
        else:
            if meta.has_extern_c:
                return False

        for sub_dep in meta.transitive_deps:
            if sub_dep not in visited:
                queue.append((sub_dep, False))

    return True


def _is_wasm_self_contained_for_rl(
    files: Sequence[CandidateFileInput],
    *,
    allowed_external_rl_deps: frozenset[str] | Iterable[str] = (),
    offline_dep_store_index: Mapping[str, OfflineDepMetadata] | None = None,
) -> bool:
    """Return True iff `files` can compile and execute inside the zero-privilege
    `--frozen --target wasm` `SnippetSandboxPool` without disallowed external `.mooncakes`
    dependencies, native/JS-only target locks, or C FFI bindings.
    """
    if not files:
        return True

    direct_ext_deps: list[str] = []
    imported_pkg_paths: list[str] = []

    for f in files:
        fname = f.rel_path.replace("\\", "/").rsplit("/", 1)[-1]
        if fname == "moon.mod":
            parsed = parse_moon_mod_external_deps(f.content)
            if parsed.invalid_specs:
                return False
            direct_ext_deps.extend(parsed.module_names)
            scrubbed = strip_comments_outside_strings(f.content)
            m_sup = _MOD_SUPP_TARGETS_RE.search(scrubbed)
            if m_sup:
                enabled_t, is_explicit = parse_supported_targets_expr(m_sup.group(1))
                if is_explicit and not any(t in ("wasm", "wasm-gc") for t in enabled_t):
                    return False
            else:
                m_sup_arr = re.search(
                    r"(?ms)^[ \t]*supported[_-]targets[ \t]*=[ \t]*\[([^\]]*)\]",
                    scrubbed,
                )
                if m_sup_arr:
                    arr_items = [
                        s.strip()
                        for s in re.findall(r'"([^"\r\n]+)"', m_sup_arr.group(1))
                        if s.strip()
                    ]
                    enabled_t, is_explicit = parse_supported_targets_expr(arr_items)
                    if is_explicit and not any(t in ("wasm", "wasm-gc") for t in enabled_t):
                        return False
            m_pref = _MOD_PREF_TARGET_RE.search(scrubbed)
            if m_pref and m_pref.group(1).strip().lower() in _NON_WASM_TARGETS:
                return False

        elif fname == "moon.mod.json":
            parsed_j = parse_moon_mod_external_deps(f.content)
            if parsed_j.invalid_specs:
                return False
            direct_ext_deps.extend(parsed_j.module_names)
            obj = load_json_lenient_or_none(f.content)
            if not isinstance(obj, Mapping):
                continue
            opts = obj.get("options") if isinstance(obj.get("options"), Mapping) else {}
            sup_j_raw = obj.get("supported-targets")
            if sup_j_raw is None:
                sup_j_raw = obj.get("supported_targets")
            if sup_j_raw is None:
                sup_j_raw = opts.get("supported-targets")
            if sup_j_raw is None:
                sup_j_raw = opts.get("supported_targets")
            if sup_j_raw is not None:
                enabled_j, is_explicit_j = parse_supported_targets_expr(sup_j_raw)
                if is_explicit_j and not any(t in ("wasm", "wasm-gc") for t in enabled_j):
                    return False
            pref_j = str(
                obj.get("preferred-target")
                or obj.get("preferred_target")
                or opts.get("preferred-target")
                or opts.get("preferred_target")
                or ""
            ).strip().lower()
            if pref_j in _NON_WASM_TARGETS:
                return False

        elif fname in ("moon.pkg", "moon.pkg.json"):
            imported_pkg_paths.extend(parse_moon_pkg_imported_paths(f.content))

    if direct_ext_deps:
        if not _external_deps_allowed_for_rl(
            direct_ext_deps,
            imported_pkg_paths,
            allowed_external_rl_deps=allowed_external_rl_deps,
            offline_dep_store_index=offline_dep_store_index,
        ):
            return False

    for f in files:
        low_rel = f.rel_path.replace("\\", "/").lower()
        if low_rel.endswith(".mbt") and not low_rel.endswith(("_test.mbt", "_wbtest.mbt", "_bench.mbt")):
            if _EXTERN_C_FFI_RE.search(f.content):
                return False

    return True


def _resolve_candidate_stage_lock(
    cand: RoutableCandidate,
    norm_url: str,
    root_prefix: str,
    cfg: SplitRouterConfig,
) -> StageLockKind:
    if cand.license_status == "share_alike" or cand.source_type == "official_docs":
        return "docs_cc_by_sa"

    explicit = cand.stage_lock.strip()
    if explicit in ("cpt_only", "cpt_or_sft", "auto", "docs_cc_by_sa"):
        return explicit  # type: ignore[return-value]

    slug = _normalize_slug(cand.module_or_repo)
    for key in (slug, root_prefix, norm_url):
        if key and key in cfg.repo_stage_locks:
            return cfg.repo_stage_locks[key]

    return "auto"


def _merge_cluster_stage_locks(locks: Sequence[StageLockKind]) -> StageLockKind:
    """Most restrictive lock wins across a connected cluster."""
    lock_set = set(locks)
    if "docs_cc_by_sa" in lock_set:
        return "docs_cc_by_sa"
    if "cpt_only" in lock_set:
        return "cpt_only"
    if "cpt_or_sft" in lock_set:
        return "cpt_or_sft"
    return "auto"


def _deterministic_hash_key(seed: int, namespace: str, key: str) -> str:
    payload = f"{seed}:{namespace}:{key}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _apportion_strata_counts(
    strata_sizes: Mapping[int, int],
    target_total: int,
) -> dict[int, int]:
    """Deterministically allocate `target_total` selections across strata via Hamilton's
    largest-remainder method, bounded by each stratum's size.
    """
    total_pool = sum(strata_sizes.values())
    if total_pool <= 0 or target_total <= 0:
        return {k: 0 for k in strata_sizes}
    if target_total >= total_pool:
        return dict(strata_sizes)

    quotas: dict[int, float] = {
        k: (size * target_total) / total_pool for k, size in strata_sizes.items()
    }
    floors: dict[int, int] = {k: min(strata_sizes[k], int(quotas[k])) for k in strata_sizes}
    remaining = target_total - sum(floors.values())

    remainders = sorted(
        strata_sizes.keys(),
        key=lambda k: (-(quotas[k] - floors[k]), k),
    )
    for k in remainders:
        if remaining <= 0:
            break
        if floors[k] < strata_sizes[k]:
            floors[k] += 1
            remaining -= 1

    return floors


def verify_cluster_isolation(routing: RoutingResult | pa.Table | pl.DataFrame | Path) -> dict[str, Any]:
    """Assert zero `repo_cluster_id` overlap between `cpt`/`sft` and `rl`, and verify all
    stage-lock and license boundaries. Raises `AssertionError` on any violation.
    """
    if isinstance(routing, Path):
        df = pl.read_parquet(routing)
    elif isinstance(routing, RoutingResult):
        df = routing.to_polars()
    elif isinstance(routing, pa.Table):
        df = pl.from_arrow(routing)
    elif isinstance(routing, pl.DataFrame):
        df = routing
    else:
        raise TypeError(f"Unsupported routing input type: {type(routing)!r}")

    rows = df.to_dicts()
    seen_candidate_ids: set[str] = set()
    cluster_to_assigned: dict[str, str] = {}
    cpt_clusters: set[str] = set()
    sft_clusters: set[str] = set()
    rl_clusters: set[str] = set()
    rl_train_clusters: set[str] = set()
    rl_val_clusters: set[str] = set()

    for row in rows:
        cid = str(row["candidate_id"])
        if cid in seen_candidate_ids:
            raise AssertionError(f"Duplicate candidate_id in cluster_routing: {cid}")
        seen_candidate_ids.add(cid)

        cluster_id = str(row["repo_cluster_id"])
        assigned = str(row["assigned_cluster"])
        stages = list(row["allowed_stages"])
        subsplit = str(row["rl_subsplit"])
        lic = str(row["license_status"])
        lock = str(row["stage_lock"])

        if lic not in ("permissive", "share_alike"):
            raise AssertionError(
                f"Ineligible license_status={lic!r} found in cluster_routing for candidate {cid}"
            )
        if not stages:
            raise AssertionError(f"Candidate {cid} has empty allowed_stages")

        prev_assigned = cluster_to_assigned.get(cluster_id)
        if prev_assigned is not None and prev_assigned != assigned:
            raise AssertionError(
                f"Split-brain cluster {cluster_id}: assigned to both {prev_assigned} and {assigned}"
            )
        cluster_to_assigned[cluster_id] = assigned

        if assigned == "cpt_cluster":
            cpt_clusters.add(cluster_id)
            if "rl" in stages:
                raise AssertionError(f"cpt_cluster candidate {cid} must not allow 'rl' stage")
            if subsplit != "":
                raise AssertionError(f"cpt_cluster candidate {cid} must have empty rl_subsplit")
            if "sft" in stages:
                sft_clusters.add(cluster_id)
        elif assigned == "rl_exclusive_cluster":
            rl_clusters.add(cluster_id)
            if stages != ["rl"]:
                raise AssertionError(
                    f"rl_exclusive_cluster candidate {cid} must have allowed_stages == ['rl'], got {stages}"
                )
            if lic != "permissive":
                raise AssertionError(
                    f"rl_exclusive_cluster candidate {cid} must be permissive, got {lic}"
                )
            if lock in ("cpt_only", "cpt_or_sft", "docs_cc_by_sa"):
                raise AssertionError(
                    f"Locked candidate {cid} (stage_lock={lock}) leaked into rl_exclusive_cluster"
                )
            if subsplit == "rl_train":
                rl_train_clusters.add(cluster_id)
            elif subsplit == "rl_val":
                rl_val_clusters.add(cluster_id)
            else:
                raise AssertionError(
                    f"rl_exclusive_cluster candidate {cid} has invalid rl_subsplit={subsplit!r}"
                )
        else:
            raise AssertionError(f"Unknown assigned_cluster={assigned!r} for candidate {cid}")

        if lic == "share_alike" and ("sft" in stages or "rl" in stages):
            raise AssertionError(
                f"share_alike candidate {cid} leaked into permissive-only stages: {stages}"
            )
        if lock in ("cpt_only", "docs_cc_by_sa") and stages != ["cpt"]:
            raise AssertionError(
                f"{lock} candidate {cid} must have allowed_stages == ['cpt'], got {stages}"
            )

    cpt_rl_overlap = cpt_clusters & rl_clusters
    if cpt_rl_overlap:
        raise AssertionError(f"CPT and RL cluster sets are NOT disjoint! Overlap: {sorted(cpt_rl_overlap)}")

    sft_rl_overlap = sft_clusters & rl_clusters
    if sft_rl_overlap:
        raise AssertionError(f"SFT and RL cluster sets are NOT disjoint! Overlap: {sorted(sft_rl_overlap)}")

    train_val_overlap = rl_train_clusters & rl_val_clusters
    if train_val_overlap:
        raise AssertionError(
            f"rl_train and rl_val cluster sets are NOT disjoint! Overlap: {sorted(train_val_overlap)}"
        )

    return {
        "total_routed_candidates": len(rows),
        "total_clusters": len(cluster_to_assigned),
        "cpt_cluster_count": len(cpt_clusters),
        "sft_cluster_count": len(sft_clusters),
        "rl_exclusive_cluster_count": len(rl_clusters),
        "rl_train_cluster_count": len(rl_train_clusters),
        "rl_val_cluster_count": len(rl_val_clusters),
        "cpt_rl_intersection_count": len(cpt_rl_overlap),
        "sft_rl_intersection_count": len(sft_rl_overlap),
        "rl_train_val_intersection_count": len(train_val_overlap),
    }


def _write_routing_summary_json(
    summary_json_path: Path,
    stats: Mapping[str, Any],
    *,
    total_eligible: int,
    selected_rl_count: int,
    cfg: SplitRouterConfig,
    excluded: Sequence[ExcludedCandidateRecord],
) -> None:
    summary_payload = {
        **stats,
        "eligible_rl_cluster_count": total_eligible,
        "configured_rl_ratio": cfg.rl_exclusive_cluster_ratio,
        "actual_rl_ratio_of_eligible": (
            round(selected_rl_count / total_eligible, 4) if total_eligible else 0.0
        ),
        "random_seed": cfg.random_seed,
        "excluded_count": len(excluded),
        "excluded": [
            {
                "candidate_id": e.candidate_id,
                "module_or_repo": e.module_or_repo,
                "reason": e.reason,
            }
            for e in excluded
        ],
    }
    write_text_lf_nobom(
        summary_json_path,
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
    )


def route_candidates(
    candidates: Sequence[RoutableCandidate],
    *,
    config: SplitRouterConfig | None = None,
    strict_require_clean_inputs: bool = False,
    parquet_output_path: Path | None = None,
    summary_json_path: Path | None = None,
    max_workers: int = 1,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> RoutingResult:
    """Cluster clean candidates by `repo_cluster_id` and route into disjoint `cpt_cluster`
    and `rl_exclusive_cluster` sets.
    """
    cfg = config or load_split_router_config()

    clean_cands: list[RoutableCandidate] = []
    excluded: list[ExcludedCandidateRecord] = []
    seen_ids: set[str] = set()

    for cand in sorted(candidates, key=lambda c: c.candidate_id):
        if cand.candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id supplied to route_candidates: {cand.candidate_id}")
        seen_ids.add(cand.candidate_id)

        reject_reason = ""
        if cand.contaminated:
            reject_reason = "contaminated_holdout"
        elif cand.has_dangerous_hooks:
            reject_reason = "quarantined_build_script"
        elif cand.license_status not in ("permissive", "share_alike"):
            reject_reason = f"ineligible_license:{cand.license_status}"

        if reject_reason:
            if strict_require_clean_inputs:
                raise ValueError(
                    f"Candidate '{cand.candidate_id}' failed pre-routing safety check: {reject_reason}"
                )
            excluded.append(
                ExcludedCandidateRecord(
                    candidate_id=cand.candidate_id,
                    module_or_repo=cand.module_or_repo,
                    reason=reject_reason,
                )
            )
            continue

        clean_cands.append(cand)

    n = len(clean_cands)
    if n == 0:
        empty_res = RoutingResult(
            records=(),
            excluded=tuple(excluded),
            cpt_cluster_ids=frozenset(),
            rl_cluster_ids=frozenset(),
            rl_train_cluster_ids=frozenset(),
            rl_val_cluster_ids=frozenset(),
            eligible_rl_cluster_count=0,
        )
        empty_stats = verify_cluster_isolation(empty_res)
        if parquet_output_path is not None:
            write_cluster_routing_parquet(empty_res, parquet_output_path)
        if summary_json_path is not None:
            _write_routing_summary_json(
                summary_json_path,
                empty_stats,
                total_eligible=0,
                selected_rl_count=0,
                cfg=cfg,
                excluded=excluded,
            )
        return empty_res

    # Load optional pinned cluster locks & frozen `rl_val` set
    pinned_map: dict[str, PinnedClusterEntry] = {}
    if cfg.pinned_clusters_manifest is not None:
        pinned_map.update(load_pinned_clusters(cfg.pinned_clusters_manifest))
    for p_cid, p_entry in cfg.pinned_cluster_assignments.items():
        clean_cid = str(p_cid or p_entry.repo_cluster_id).strip()
        if clean_cid:
            pinned_map[clean_cid] = p_entry
    for f_cid in sorted(cfg.frozen_rl_val_cluster_ids):
        clean_fcid = str(f_cid).strip()
        if not clean_fcid:
            continue
        existing = pinned_map.get(clean_fcid)
        if existing is not None:
            if existing.assigned_cluster != "rl_exclusive_cluster":
                raise ValueError(
                    f"frozen_rl_val_cluster_id {clean_fcid!r} conflicts with pinned "
                    f"assigned_cluster={existing.assigned_cluster!r}"
                )
            if existing.rl_subsplit != "rl_val":
                pinned_map[clean_fcid] = PinnedClusterEntry(
                    repo_cluster_id=clean_fcid,
                    assigned_cluster="rl_exclusive_cluster",
                    rl_subsplit="rl_val",
                    normalized_repo_urls=existing.normalized_repo_urls,
                    module_slugs=existing.module_slugs,
                    candidate_ids=existing.candidate_ids,
                )
        else:
            pinned_map[clean_fcid] = PinnedClusterEntry(
                repo_cluster_id=clean_fcid,
                assigned_cluster="rl_exclusive_cluster",
                rl_subsplit="rl_val",
            )

    has_pinning = bool(pinned_map)
    freeze_rl_val = bool(
        cfg.frozen_rl_val_cluster_ids
        or cfg.pinned_clusters_manifest is not None
        or any(e.rl_subsplit == "rl_val" for e in pinned_map.values())
    )

    url_to_pin_cid: dict[str, str] = {}
    slug_to_pin_cid: dict[str, str] = {}
    prefix_to_pin_cid: dict[str, str] = {}
    cand_id_to_pin_cid: dict[str, str] = {}
    for p_cid, p_entry in sorted(pinned_map.items()):
        for u in sorted(p_entry.normalized_repo_urls):
            url_to_pin_cid.setdefault(u, p_cid)
        for sl in sorted(p_entry.module_slugs):
            slug_to_pin_cid.setdefault(sl, p_cid)
            p_auth = sl.split("/", 1)[0] if "/" in sl else ""
            rp = _root_module_prefix(sl, p_auth)
            if rp:
                prefix_to_pin_cid.setdefault(rp, p_cid)
        for ci in sorted(p_entry.candidate_ids):
            cand_id_to_pin_cid.setdefault(ci, p_cid)

    norm_urls: list[str] = []
    authors: list[str] = []
    root_prefixes: list[str] = []
    stage_locks: list[StageLockKind] = []
    file_counts: list[tuple[int, int, int]] = []
    direct_pin_cids: list[str | None] = []

    for cand in clean_cands:
        n_url = _canonical_cluster_repo_url(cand.repo_url)
        author = cand.author.strip().lower() or _infer_author(cand.module_or_repo, n_url)
        r_prefix = _root_module_prefix(cand.module_or_repo, author)
        s_lock = _resolve_candidate_stage_lock(cand, n_url, r_prefix, cfg)

        if (
            cand.impl_file_count is not None
            and cand.test_file_count is not None
            and cand.test_block_count is not None
        ):
            impl_c = cand.impl_file_count
            test_fc = cand.test_file_count
            test_bc = cand.test_block_count
        else:
            auto_impl, auto_test_f, auto_test_b = _count_files_and_tests(cand.files)
            impl_c = cand.impl_file_count if cand.impl_file_count is not None else auto_impl
            test_fc = cand.test_file_count if cand.test_file_count is not None else auto_test_f
            test_bc = cand.test_block_count if cand.test_block_count is not None else auto_test_b

        norm_urls.append(n_url)
        authors.append(author)
        root_prefixes.append(r_prefix)
        stage_locks.append(s_lock)
        file_counts.append((impl_c, test_fc, test_bc))

        matched_pin: str | None = None
        if has_pinning:
            slug_c = _normalize_slug(cand.module_or_repo)
            matched_pin = (
                cand_id_to_pin_cid.get(cand.candidate_id)
                or (url_to_pin_cid.get(n_url) if n_url else None)
                or (slug_to_pin_cid.get(slug_c) if slug_c else None)
                or (prefix_to_pin_cid.get(r_prefix) if r_prefix else None)
            )
            if matched_pin is None:
                # Also match ID-only pins (e.g. `frozen_rl_val_cluster_ids`) by singleton anchor hash
                single_basis = n_url if n_url else f"{author}:{slug_c or cand.candidate_id}"
                single_cid = f"cluster_{hashlib.sha256(single_basis.encode('utf-8')).hexdigest()[:12]}"
                if single_cid in pinned_map:
                    matched_pin = single_cid
        direct_pin_cids.append(matched_pin)

    # Union Signal 3: Datasketch MinHash LSH near-duplicate / fork clustering across code files
    minhashes: dict[int, MinHash] = {}
    lsh = MinHashLSH(
        threshold=cfg.minhash_jaccard_threshold,
        num_perm=cfg.minhash_num_perm,
    )
    indices_needing_mh: list[int] = []
    for idx, cand in enumerate(clean_cands):
        if cand.precomputed_minhash is not None:
            hv, scheme = cand.precomputed_minhash
            mh_kwargs: dict[str, Any] = {
                "num_perm": cfg.minhash_num_perm,
                "seed": 1,
                "hashvalues": hv,
            }
            if scheme is not None:
                mh_kwargs["scheme"] = scheme
            mh = MinHash(**mh_kwargs)
            minhashes[idx] = mh
            lsh.insert(str(idx), mh)
        elif cand.files:
            indices_needing_mh.append(idx)

    if max_workers > 1 and len(indices_needing_mh) >= 8:
        worker_count = min(max_workers, len(indices_needing_mh))
        in_flight_limit = max(worker_count * 2, 8)
        raw_hvs: dict[int, tuple[Any, Any] | None] = {}
        done_cnt = n - len(indices_needing_mh)
        pos = 0
        pending: set[Any] = set()
        with ProcessPoolExecutor(max_workers=worker_count) as ex:
            while pos < len(indices_needing_mh) and len(pending) < in_flight_limit:
                c_idx = indices_needing_mh[pos]
                pending.add(
                    ex.submit(
                        _compute_candidate_minhash_worker,
                        (c_idx, clean_cands[c_idx].files, cfg.minhash_num_perm, cfg.min_shingle_tokens),
                    )
                )
                pos += 1
            while pending:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in completed:
                    r_idx, hv = fut.result()
                    raw_hvs[r_idx] = hv
                    done_cnt += 1
                    if progress_callback is not None:
                        progress_callback("minhash", done_cnt, n)
                    if pos < len(indices_needing_mh):
                        c_idx = indices_needing_mh[pos]
                        pending.add(
                            ex.submit(
                                _compute_candidate_minhash_worker,
                                (c_idx, clean_cands[c_idx].files, cfg.minhash_num_perm, cfg.min_shingle_tokens),
                            )
                        )
                        pos += 1
        for idx in indices_needing_mh:
            packed_hv = raw_hvs.get(idx)
            if packed_hv is not None:
                hv, scheme = packed_hv
                mh_kwargs = {
                    "num_perm": cfg.minhash_num_perm,
                    "seed": 1,
                    "hashvalues": hv,
                }
                if scheme is not None:
                    mh_kwargs["scheme"] = scheme
                mh = MinHash(**mh_kwargs)
                minhashes[idx] = mh
                lsh.insert(str(idx), mh)
    else:
        done_cnt = n - len(indices_needing_mh)
        for idx in indices_needing_mh:
            cand = clean_cands[idx]
            mh = _compute_candidate_minhash(
                cand.files,
                num_perm=cfg.minhash_num_perm,
                shingle_tokens=cfg.min_shingle_tokens,
            )
            if mh is not None:
                minhashes[idx] = mh
                lsh.insert(str(idx), mh)
            done_cnt += 1
            if progress_callback is not None:
                progress_callback("minhash", done_cnt, n)

    minhash_edges: list[tuple[int, int]] = []
    for idx, mh in minhashes.items():
        for nk in lsh.query(mh):
            other_idx = int(nk)
            if other_idx <= idx:
                continue
            if mh.jaccard(minhashes[other_idx]) >= cfg.minhash_jaccard_threshold:
                minhash_edges.append((idx, other_idx))

    def _collect_safe_heuristic_edges(active_indices: set[int]) -> list[tuple[int, int]]:
        """Build undirected URL, root-prefix, and MinHash edges over `active_indices` while
        STRICTLY forbidding direct pin<->pin cross-edges between two distinct pinned clusters.
        """
        edges: list[tuple[int, int]] = []

        def _add_group_edges(groups: Mapping[str, list[int]]) -> None:
            for grp in groups.values():
                if len(grp) < 2:
                    continue
                unpinned = [i for i in grp if direct_pin_cids[i] is None]
                for u in unpinned[1:]:
                    edges.append((unpinned[0], u))
                if unpinned:
                    seen_pins: set[str] = set()
                    for i in grp:
                        pc = direct_pin_cids[i]
                        if pc is not None and pc not in seen_pins:
                            seen_pins.add(pc)
                            edges.append((i, unpinned[0]))

        url_groups: dict[str, list[int]] = defaultdict(list)
        prefix_groups: dict[str, list[int]] = defaultdict(list)
        for i in sorted(active_indices):
            if norm_urls[i]:
                url_groups[norm_urls[i]].append(i)
            if root_prefixes[i]:
                prefix_groups[root_prefixes[i]].append(i)
        _add_group_edges(url_groups)
        _add_group_edges(prefix_groups)

        for a, b in minhash_edges:
            if a not in active_indices or b not in active_indices:
                continue
            pa = direct_pin_cids[a]
            pb = direct_pin_cids[b]
            # Never emit a direct edge gluing two distinct pinned clusters together.
            if pa is not None and pb is not None and pa != pb:
                continue
            edges.append((a, b))
        return edges

    def _build_components(active_indices: set[int]) -> dict[int, list[int]]:
        uf_local = _UnionFind(n)
        pin_first: dict[str, int] = {}
        for i in sorted(active_indices):
            p_cid = direct_pin_cids[i]
            if p_cid is not None:
                prev_pin = pin_first.get(p_cid)
                if prev_pin is not None:
                    uf_local.union(prev_pin, i)
                else:
                    pin_first[p_cid] = i
        for a, b in _collect_safe_heuristic_edges(active_indices):
            uf_local.union(a, b)
        comps: dict[int, list[int]] = defaultdict(list)
        for i in sorted(active_indices):
            comps[uf_local.find(i)].append(i)
        return comps

    active_set: set[int] = set(range(n))

    # Guard pinned cluster boundaries:
    # 1. Direct pin<->pin heuristic edges across distinct pinned clusters are never added.
    # 2. On the unpinned subgraph, any unpinned component bridging >=2 distinct pinned clusters
    #    (or attaching an incompatible CPT-only/non-permissive candidate to a pinned
    #    `rl_exclusive_cluster`) is deterministically excluded, and components are rebuilt.
    # 3. Post-rebuild hard invariant assertion verifies no surviving component merges >=2 distinct
    #    pinned clusters (never silently swallowing a frozen pin via `touched_pins[0]`).
    if has_pinning:
        while True:
            safe_edges = _collect_safe_heuristic_edges(active_set)
            uf_unpinned = _UnionFind(n)
            for a, b in safe_edges:
                if direct_pin_cids[a] is None and direct_pin_cids[b] is None:
                    uf_unpinned.union(a, b)

            unpinned_comps: dict[int, list[int]] = defaultdict(list)
            for i in sorted(active_set):
                if direct_pin_cids[i] is None:
                    unpinned_comps[uf_unpinned.find(i)].append(i)

            adj_pins_by_root: dict[int, set[str]] = defaultdict(set)
            for a, b in safe_edges:
                pa = direct_pin_cids[a]
                pb = direct_pin_cids[b]
                if pa is not None and pb is None:
                    adj_pins_by_root[uf_unpinned.find(b)].add(pa)
                elif pb is not None and pa is None:
                    adj_pins_by_root[uf_unpinned.find(a)].add(pb)

            conflicting_unpinned: dict[int, str] = {}
            for root_u, u_members in unpinned_comps.items():
                touched_pins = sorted(adj_pins_by_root.get(root_u, ()))
                if not touched_pins:
                    continue
                has_rl_pin = any(
                    pc in pinned_map and pinned_map[pc].assigned_cluster == "rl_exclusive_cluster"
                    for pc in touched_pins
                )
                if len(touched_pins) > 1:
                    reason_str = (
                        "rl_exclusive_pin_conflict"
                        if has_rl_pin
                        else "pinned_cluster_boundary_conflict"
                    )
                    for i in u_members:
                        conflicting_unpinned[i] = reason_str
                elif has_rl_pin:
                    for i in u_members:
                        if (
                            stage_locks[i] in ("cpt_only", "cpt_or_sft", "docs_cc_by_sa")
                            or clean_cands[i].license_status != "permissive"
                        ):
                            conflicting_unpinned[i] = "rl_exclusive_pin_conflict"

            if not conflicting_unpinned:
                break
            for c_idx in sorted(conflicting_unpinned.keys()):
                active_set.discard(c_idx)
                excluded.append(
                    ExcludedCandidateRecord(
                        candidate_id=clean_cands[c_idx].candidate_id,
                        module_or_repo=clean_cands[c_idx].module_or_repo,
                        reason=conflicting_unpinned[c_idx],
                    )
                )

    comp_members = _build_components(active_set)

    # Mandatory post-rebuild invariant check: zero surviving component may merge >=2 distinct pins.
    if has_pinning:
        for member_indices in comp_members.values():
            touched_pins = sorted(
                {direct_pin_cids[i] for i in member_indices if direct_pin_cids[i] is not None}
            )
            if len(touched_pins) > 1:
                pin_states = sorted(
                    {
                        (pinned_map[pc].assigned_cluster, pinned_map[pc].rl_subsplit)
                        for pc in touched_pins
                        if pc in pinned_map
                    }
                )
                raise ValueError(
                    f"Pinned cluster boundary invariant violated: surviving component merges "
                    f"multiple pinned clusters {touched_pins!r} with states {pin_states!r}"
                )

    # Group connected components and compute collision-free deterministic `repo_cluster_id`s,
    # preserving pinned `repo_cluster_id`s whenever a component matches a pinned cluster.
    cluster_id_to_indices: dict[str, list[int]] = {}
    cluster_pinned_entry: dict[str, PinnedClusterEntry] = {}
    for member_indices in sorted(comp_members.values(), key=lambda inds: clean_cands[inds[0]].candidate_id):
        touched_pins = sorted(
            {direct_pin_cids[i] for i in member_indices if direct_pin_cids[i] is not None}
        )
        anchor_urls = sorted({norm_urls[i] for i in member_indices if norm_urls[i]})
        anchor_mods = sorted(
            {
                f"{authors[i]}:{_normalize_slug(clean_cands[i].module_or_repo) or clean_cands[i].candidate_id}"
                for i in member_indices
            }
        )
        anchor_basis = "\n".join(anchor_urls if anchor_urls else anchor_mods)
        full_hex = hashlib.sha256(anchor_basis.encode("utf-8")).hexdigest()
        hashed_cid = f"cluster_{full_hex[:12]}"

        if touched_pins:
            base_cid = touched_pins[0]
            pin_entry = pinned_map.get(base_cid)
        elif hashed_cid in pinned_map:
            base_cid = hashed_cid
            pin_entry = pinned_map[hashed_cid]
        else:
            base_cid = hashed_cid
            pin_entry = None

        cid = base_cid
        suffix_idx = 1
        while cid in cluster_id_to_indices:
            cid = f"{base_cid}_{suffix_idx}"
            suffix_idx += 1
        cluster_id_to_indices[cid] = sorted(member_indices)
        if pin_entry is not None:
            cluster_pinned_entry[cid] = pin_entry

    # Determine cluster-level stage locks and RL eligibility
    cluster_effective_lock: dict[str, StageLockKind] = {}
    eligible_strata: dict[int, list[str]] = {0: [], 1: [], 2: []}
    cluster_ineligible_reason: dict[str, str] = {}
    pinned_rl_clusters: set[str] = set()
    pinned_rl_val_clusters: set[str] = set()
    pinned_rl_train_clusters: set[str] = set()
    pinned_cpt_clusters: set[str] = set()

    for cid in sorted(cluster_id_to_indices.keys()):
        idxs = cluster_id_to_indices[cid]
        eff_lock = _merge_cluster_stage_locks([stage_locks[i] for i in idxs])
        cluster_effective_lock[cid] = eff_lock

        pin_entry = cluster_pinned_entry.get(cid)
        if pin_entry is not None:
            if pin_entry.assigned_cluster == "rl_exclusive_cluster":
                if (
                    eff_lock in ("cpt_only", "cpt_or_sft", "docs_cc_by_sa")
                    or any(clean_cands[i].license_status != "permissive" for i in idxs)
                ):
                    raise ValueError(
                        f"Pinned rl_exclusive_cluster {cid!r} contains non-permissive or "
                        f"CPT-locked member (effective stage_lock={eff_lock!r})"
                    )
                pinned_rl_clusters.add(cid)
                if pin_entry.rl_subsplit == "rl_val":
                    pinned_rl_val_clusters.add(cid)
                else:
                    pinned_rl_train_clusters.add(cid)
            else:
                pinned_cpt_clusters.add(cid)
                cluster_ineligible_reason[cid] = "pinned_cpt_cluster"
            continue

        if eff_lock == "docs_cc_by_sa":
            cluster_ineligible_reason[cid] = "share_alike_docs_cpt_only"
            continue
        if eff_lock in ("cpt_only", "cpt_or_sft"):
            cluster_ineligible_reason[cid] = f"stage_lock:{eff_lock}"
            continue
        if any(clean_cands[i].license_status != "permissive" for i in idxs):
            cluster_ineligible_reason[cid] = "non_permissive_cluster_member"
            continue
        if cfg.require_tier1_for_rl and not any(
            clean_cands[i].quality_tier == "tier1_verified" for i in idxs
        ):
            cluster_ineligible_reason[cid] = "requires_tier1_verified_for_rl"
            continue

        total_impl = sum(file_counts[i][0] for i in idxs)
        total_test_blocks = sum(file_counts[i][2] for i in idxs)

        if total_impl < cfg.min_impl_files_for_rl:
            cluster_ineligible_reason[cid] = "insufficient_impl_files_for_rl"
            continue
        if total_test_blocks < cfg.min_test_blocks_for_rl:
            cluster_ineligible_reason[cid] = "insufficient_tests_for_rl"
            continue
        if not any(
            (
                clean_cands[i].is_wasm_self_contained
                if clean_cands[i].is_wasm_self_contained is not None
                else _is_wasm_self_contained_for_rl(
                    clean_cands[i].files,
                    allowed_external_rl_deps=cfg.allowed_external_rl_deps,
                    offline_dep_store_index=cfg.offline_dep_store_index,
                )
            )
            for i in idxs
        ):
            cluster_ineligible_reason[cid] = "non_wasm_or_external_deps_for_rl"
            continue

        if total_test_blocks < 5:
            stratum = 0
        elif total_test_blocks < 15:
            stratum = 1
        else:
            stratum = 2
        eligible_strata[stratum].append(cid)

    for s_key in eligible_strata:
        eligible_strata[s_key].sort(
            key=lambda c: _deterministic_hash_key(cfg.random_seed, "rl_select", c)
        )

    new_eligible_count = sum(len(v) for v in eligible_strata.values())
    total_eligible = new_eligible_count + len(pinned_rl_clusters)
    total_clusters = len(cluster_id_to_indices)
    non_eligible_cpt_count = total_clusters - total_eligible

    if new_eligible_count == 0:
        target_new_rl_count = 0
    else:
        raw_target = round(cfg.rl_exclusive_cluster_ratio * new_eligible_count)
        if new_eligible_count >= 2 and raw_target == 0:
            raw_target = 1
        # Never starve `cpt_cluster` to 0 clusters when every cluster in the input pool is RL-eligible
        if non_eligible_cpt_count == 0 and len(pinned_cpt_clusters) == 0 and new_eligible_count >= 1:
            raw_target = min(raw_target, new_eligible_count - 1)
        target_new_rl_count = max(0, min(new_eligible_count, raw_target))

    strata_quotas = _apportion_strata_counts(
        {s: len(v) for s, v in eligible_strata.items()},
        target_new_rl_count,
    )

    newly_selected_rl_clusters: set[str] = set()
    for s_key, take_n in strata_quotas.items():
        newly_selected_rl_clusters.update(eligible_strata[s_key][:take_n])

    selected_rl_clusters = pinned_rl_clusters | newly_selected_rl_clusters

    if freeze_rl_val:
        # Strict frozen `rl_val` invariant: purely new RL clusters ONLY enter `rl_train`.
        rl_val_set = set(pinned_rl_val_clusters)
        rl_train_set = set(pinned_rl_train_clusters) | newly_selected_rl_clusters
    else:
        sorted_rl_for_val = sorted(
            selected_rl_clusters,
            key=lambda c: _deterministic_hash_key(cfg.random_seed, "rl_val", c),
        )
        n_rl = len(sorted_rl_for_val)
        if n_rl >= 2 and cfg.rl_val_ratio_within_rl > 0.0:
            n_val = max(1, round(cfg.rl_val_ratio_within_rl * n_rl))
            n_val = min(n_val, n_rl - 1)
        else:
            n_val = 0

        rl_val_set = set(sorted_rl_for_val[:n_val])
        rl_train_set = set(sorted_rl_for_val[n_val:])

    records: list[RoutedCandidateRecord] = []
    cpt_cluster_set: set[str] = set()

    for cid in sorted(cluster_id_to_indices.keys()):
        idxs = cluster_id_to_indices[cid]
        member_count = len(idxs)
        eff_lock = cluster_effective_lock[cid]
        is_rl = cid in selected_rl_clusters
        pin_entry = cluster_pinned_entry.get(cid)

        if is_rl:
            assigned: AssignedCluster = "rl_exclusive_cluster"
            subsplit: RlSubsplit = "rl_val" if cid in rl_val_set else "rl_train"
            if pin_entry is not None:
                has_new_member = any(direct_pin_cids[i] is None for i in idxs)
                if subsplit == "rl_val":
                    reason = (
                        "pinned_frozen_rl_val_inherited"
                        if has_new_member
                        else "pinned_frozen_rl_val"
                    )
                else:
                    reason = (
                        "pinned_rl_train_inherited"
                        if has_new_member
                        else "pinned_rl_train"
                    )
            else:
                reason = f"stratified_rl_exclusive_{subsplit}"
        else:
            assigned = "cpt_cluster"
            cpt_cluster_set.add(cid)
            subsplit = ""
            reason = cluster_ineligible_reason.get(cid, "cpt_sft_permissive_pool")

        for i in idxs:
            cand = clean_cands[i]
            impl_c, test_fc, test_bc = file_counts[i]
            member_lock = eff_lock
            if (
                not is_rl
                and eff_lock == "docs_cc_by_sa"
                and cand.license_status == "permissive"
                and stage_locks[i] == "cpt_or_sft"
            ):
                # Dual-licensed documentation repos (e.g. `moonbit-docs`: CC-BY-SA prose +
                # Apache-2.0 `next/sources` & `next/example` code) remain locked out of RL at the
                # cluster level while allowing permissive Apache-2.0 code examples into CPT + SFT.
                member_lock = "cpt_or_sft"
            if is_rl:
                allowed = ("rl",)
            elif member_lock in ("cpt_only", "docs_cc_by_sa") or cand.license_status == "share_alike":
                allowed = ("cpt",)
            else:
                allowed = ("cpt", "sft")

            records.append(
                RoutedCandidateRecord(
                    candidate_id=cand.candidate_id,
                    source_type=cand.source_type,
                    module_or_repo=cand.module_or_repo,
                    version_or_sha=cand.version_or_sha,
                    normalized_repo_url=norm_urls[i],
                    author=authors[i],
                    repo_cluster_id=cid,
                    cluster_member_count=member_count,
                    assigned_cluster=assigned,
                    allowed_stages=allowed,
                    rl_subsplit=subsplit,
                    license_status=cand.license_status,
                    spdx_license=cand.spdx_license,
                    stage_lock=member_lock,
                    quality_tier=cand.quality_tier,
                    impl_file_count=impl_c,
                    test_file_count=test_fc,
                    test_block_count=test_bc,
                    routing_reason=reason,
                )
            )

    records.sort(key=lambda r: r.candidate_id)

    result = RoutingResult(
        records=tuple(records),
        excluded=tuple(excluded),
        cpt_cluster_ids=frozenset(cpt_cluster_set),
        rl_cluster_ids=frozenset(selected_rl_clusters),
        rl_train_cluster_ids=frozenset(rl_train_set),
        rl_val_cluster_ids=frozenset(rl_val_set),
        eligible_rl_cluster_count=total_eligible,
    )

    stats = verify_cluster_isolation(result)

    if parquet_output_path is not None:
        write_cluster_routing_parquet(result, parquet_output_path)

    if summary_json_path is not None:
        _write_routing_summary_json(
            summary_json_path,
            stats,
            total_eligible=total_eligible,
            selected_rl_count=len(selected_rl_clusters),
            cfg=cfg,
            excluded=excluded,
        )

    return result


def write_cluster_routing_parquet(result: RoutingResult, output_path: Path) -> Path:
    """Persist `RoutingResult` as a Zstd-compressed Parquet file and re-verify on disk."""
    out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    table = result.to_arrow_table()
    pq.write_table(table, out, compression="zstd")
    verify_cluster_isolation(out)
    return out


def build_routable_candidate_from_dir(
    root_dir: Path,
    *,
    candidate_id: str,
    module_or_repo: str,
    source_type: Literal["mooncakes", "official_repo", "official_docs", "custom"] = "mooncakes",
    version_or_sha: str = "",
    repo_url: str = "",
    author: str = "",
    license_status: str = "permissive",
    spdx_license: str = "Apache-2.0",
    contaminated: bool = False,
    has_dangerous_hooks: bool = False,
    stage_lock: str = "",
    quality_tier: str = "tier1_verified",
) -> RoutableCandidate:
    """Construct a `RoutableCandidate` by scanning `.mbt`, `.mbti`, and `.md` files in `root_dir`."""
    base = root_dir.resolve()
    files: list[CandidateFileInput] = []
    for fpath in iter_project_files(base, suffixes=(".mbt", ".mbti", ".md")):
        rel = fpath.relative_to(base).as_posix()
        files.append(CandidateFileInput(rel_path=rel, content=read_text_bom_safe(fpath)))
    return RoutableCandidate(
        candidate_id=candidate_id,
        module_or_repo=module_or_repo,
        source_type=source_type,
        version_or_sha=version_or_sha,
        repo_url=repo_url,
        author=author,
        license_status=license_status,
        spdx_license=spdx_license,
        contaminated=contaminated,
        has_dangerous_hooks=has_dangerous_hooks,
        stage_lock=stage_lock,
        quality_tier=quality_tier,
        files=tuple(files),
    )


def decontaminate_and_route(
    candidates: Sequence[RoutableCandidate],
    decontam_index: HoldoutDecontamIndex,
    *,
    router_config: SplitRouterConfig | None = None,
    quarantine_whole_package_on_file_hit: bool = False,
    parquet_output_path: Path | None = None,
    decontam_report_path: Path | None = None,
    routing_summary_path: Path | None = None,
    max_workers: int = 1,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[list[CandidateDecontamResult], RoutingResult]:
    """End-to-end Stage 2B sync gate: run three-layer holdout decontamination across all
    candidates, physically strip contaminated files (quarantining packages with package-level
    blocklist hits, zero surviving files, or gutted code packages with zero surviving `.mbt`
    files), and lock disjoint `cpt_cluster` vs `rl_exclusive_cluster` assignments into
    `cluster_routing.parquet`.
    """
    pkg_inputs = [
        CandidatePackageInput(
            candidate_id=c.candidate_id,
            module_name=c.module_or_repo,
            repo_url=c.repo_url or (c.module_or_repo if c.source_type in ("official_repo", "official_docs") else ""),
            files=c.files,
        )
        for c in candidates
    ]

    decontam_cb = (
        (lambda done, total: progress_callback("decontam", done, total))
        if progress_callback is not None
        else None
    )
    decontam_results = decontaminate_candidates(
        pkg_inputs,
        decontam_index,
        quarantine_whole_package_on_file_hit=quarantine_whole_package_on_file_hit,
        report_path=decontam_report_path,
        max_workers=max_workers,
        progress_callback=decontam_cb,
    )

    sanitized: list[RoutableCandidate] = []
    for orig, dres in zip(candidates, decontam_results):
        had_mbt = any(f.rel_path.lower().endswith(".mbt") for f in orig.files)
        surviving_mbt = any(f.rel_path.lower().endswith(".mbt") for f in dres.clean_files)
        has_pkg_level_hit = any(not h.candidate_rel_path for h in dres.hits)

        pkg_blocked = orig.contaminated or (
            dres.contaminated
            and (
                quarantine_whole_package_on_file_hit
                or has_pkg_level_hit
                or len(dres.clean_files) == 0
                or (had_mbt and not surviving_mbt)
            )
        )
        files_changed = len(dres.clean_files) != len(orig.files)
        sanitized.append(
            RoutableCandidate(
                candidate_id=orig.candidate_id,
                module_or_repo=orig.module_or_repo,
                source_type=orig.source_type,
                version_or_sha=orig.version_or_sha,
                repo_url=orig.repo_url,
                author=orig.author,
                license_status=orig.license_status,
                spdx_license=orig.spdx_license,
                contaminated=pkg_blocked,
                has_dangerous_hooks=orig.has_dangerous_hooks,
                stage_lock=orig.stage_lock,
                quality_tier=orig.quality_tier,
                files=dres.clean_files,
                impl_file_count=None if files_changed else orig.impl_file_count,
                test_file_count=None if files_changed else orig.test_file_count,
                test_block_count=None if files_changed else orig.test_block_count,
            )
        )

    routing_res = route_candidates(
        sanitized,
        config=router_config,
        parquet_output_path=parquet_output_path,
        summary_json_path=routing_summary_path,
        max_workers=max_workers,
        progress_callback=progress_callback,
    )
    return decontam_results, routing_res
