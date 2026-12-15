"""Two-stage corpus deduplication: exact SHA-256 + MinHash LSH near-duplicate clustering.

Implements deterministic priority-aware deduplication for CPT/SFT documents:
  1. Exact SHA-256 deduplication over BOM-stripped LF-normalized UTF-8 text, keeping
     the winner with lowest `(priority_rank, -len(text), doc_id)` so `tier1_verified`
     deterministically beats `tier2_migrated`.
  2. Near-duplicate clustering via `datasketch.MinHash(num_perm=128, seed=1)` +
     `MinHashLSH` over normalized 5-token/5-word shingles, verified with exact
     `mh_a.jaccard(mh_b) >= jaccard_threshold` before Union-Find component merging.
  3. Optional zero-hard-dependency `to_datatrove_documents(records)` bridge for
     interoperability with Hugging Face `datatrove` pipelines when installed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from datasketch import MinHash, MinHashLSH
import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.io_utils import read_text_bom_safe, sha256_bytes

DEFAULT_PIPELINE_CONFIG: Path = get_config_path("pipeline.yaml")

# Splits code identifiers, numbers, CJK/Unicode word runs, and non-whitespace operators.
_SHINGLE_TOKEN_RE = re.compile(r"\w+|[^\s\w]", re.UNICODE)


@dataclass(frozen=True)
class DedupConfig:
    """Configuration for exact SHA-256 and MinHash LSH near-deduplication."""

    num_perm: int = 128
    jaccard_threshold: float = 0.85
    shingle_tokens: int = 5
    seed: int = 1

    def __post_init__(self) -> None:
        if self.num_perm <= 0:
            raise ValueError(f"num_perm must be > 0, got {self.num_perm}")
        if not (0.0 < self.jaccard_threshold <= 1.0):
            raise ValueError(
                f"jaccard_threshold must be in (0, 1], got {self.jaccard_threshold}"
            )
        if self.shingle_tokens < 1:
            raise ValueError(
                f"shingle_tokens must be >= 1, got {self.shingle_tokens}"
            )


_QUALITY_META_KEYS: frozenset[str] = frozenset(
    {
        "moon_test_pass",
        "moon_check_pass",
        "is_v1_manifest",
        "is_mooncakes",
        "pushed_at",
        "stars",
    }
)


@dataclass(frozen=True)
class DedupQualityMeta:
    """Quality-ranking signals for selecting the canonical representative of a duplicate cluster.

    Higher quality wins in exact precedence order:
      `(moon_test_pass, moon_check_pass, is_v1_manifest [moon.mod > moon.mod.json],
        is_mooncakes, newer pushed_at, higher stars)`.
    """

    moon_test_pass: bool = False
    moon_check_pass: bool = False
    is_v1_manifest: bool = False
    is_mooncakes: bool = False
    pushed_at: str | float | int = 0
    stars: int = 0


def parse_pushed_at_timestamp(raw: str | float | int | None) -> float:
    """Parse an ISO-8601 timestamp string or numeric epoch into UTC epoch seconds."""
    if raw is None or isinstance(raw, bool):
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        pass
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    except ValueError:
        return 0.0


def dedup_quality_sort_key(
    meta: DedupQualityMeta,
) -> tuple[int, int, int, int, float, int]:
    """Ascending sort key where smaller tuple = higher quality representative.

    Matches `(moon_test_pass, moon_check_pass, is_v1_manifest, is_mooncakes, -pushed_at, -stars)`
    with boolean `True` winning over `False`, newer `pushed_at` winning over older, and more
    `stars` winning over fewer.
    """
    return (
        0 if meta.moon_test_pass else 1,
        0 if meta.moon_check_pass else 1,
        0 if meta.is_v1_manifest else 1,
        0 if meta.is_mooncakes else 1,
        -parse_pushed_at_timestamp(meta.pushed_at),
        -int(meta.stars),
    )


def extract_dedup_quality_meta(item: "DedupItem") -> DedupQualityMeta | None:
    """Return explicit `item.quality_meta`, or reconstruct from `item.metadata` if quality keys exist."""
    if item.quality_meta is not None:
        return item.quality_meta
    if not item.metadata:
        return None
    if not any(k in item.metadata for k in _QUALITY_META_KEYS):
        return None
    raw_manifest = item.metadata.get("is_v1_manifest")
    if raw_manifest is None and "manifest_kind" in item.metadata:
        raw_manifest = str(item.metadata.get("manifest_kind") or "").strip().lower() == "moon.mod"
    return DedupQualityMeta(
        moon_test_pass=bool(item.metadata.get("moon_test_pass", False)),
        moon_check_pass=bool(item.metadata.get("moon_check_pass", False)),
        is_v1_manifest=bool(raw_manifest),
        is_mooncakes=bool(item.metadata.get("is_mooncakes", False)),
        pushed_at=item.metadata.get("pushed_at", 0) or 0,
        stars=int(item.metadata.get("stars", 0) or 0),
    )


@dataclass(frozen=True)
class DedupItem:
    """Document candidate for priority-aware exact + near deduplication."""

    doc_id: str
    text: str
    priority_rank: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)
    quality_meta: DedupQualityMeta | None = None


@dataclass(frozen=True)
class DedupSummary:
    """Deterministic deduplication result reporting kept items and dropped IDs."""

    kept: tuple[DedupItem, ...]
    exact_dropped_ids: tuple[str, ...]
    near_dropped_ids: tuple[str, ...]

    @property
    def kept_ids(self) -> tuple[str, ...]:
        return tuple(item.doc_id for item in self.kept)

    @property
    def total_dropped(self) -> int:
        return len(self.exact_dropped_ids) + len(self.near_dropped_ids)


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


def quality_tier_priority_rank(quality_tier: str) -> int:
    """Map `quality_tier` to integer priority rank (lower wins: `tier1_verified` < `tier2_migrated`)."""
    tier = quality_tier.strip().lower()
    if tier == "tier1_verified":
        return 0
    if tier == "tier2_migrated":
        return 1
    return 2


def load_dedup_config(pipeline_yaml: Path | None = None) -> DedupConfig:
    """Load `DedupConfig` from `configs/pipeline.yaml` (`quality_filters`)."""
    cfg_path = pipeline_yaml or DEFAULT_PIPELINE_CONFIG
    raw_cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        raw_cfg = yaml.safe_load(read_text_bom_safe(cfg_path)) or {}

    qf = raw_cfg.get("quality_filters") or {}
    return DedupConfig(
        num_perm=int(qf.get("minhash_num_perm", 128)),
        jaccard_threshold=float(qf.get("minhash_jaccard_threshold", 0.85)),
        shingle_tokens=int(qf.get("dedup_shingle_tokens", 5)),
    )


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _winner_sort_key(item: DedupItem) -> tuple[int, int, str]:
    return (int(item.priority_rank), -len(item.text), item.doc_id)


def _rank_duplicate_group(group: Sequence[DedupItem]) -> list[DedupItem]:
    """Rank a duplicate cluster so the highest-quality representative is placed at index 0.

    When any item in `group` supplies `DedupQualityMeta` (explicitly or via `metadata`),
    uses `(moon_test_pass, moon_check_pass, is_v1_manifest, is_mooncakes, -pushed_at, -stars)`
    before `priority_rank`, `-len(text)`, and `doc_id` so MoonBit 1.0 upstreams deterministically
    beat stale forks. Otherwise preserves exact legacy `(priority_rank, -len(text), doc_id)`.
    """
    extracted = [(it, extract_dedup_quality_meta(it)) for it in group]
    if any(qm is not None for _, qm in extracted):
        default_qm = DedupQualityMeta()
        return [
            it
            for it, _ in sorted(
                extracted,
                key=lambda pair: (
                    *dedup_quality_sort_key(pair[1] or default_qm),
                    int(pair[0].priority_rank),
                    -len(pair[0].text),
                    pair[0].doc_id,
                ),
            )
        ]
    return sorted(group, key=_winner_sort_key)


def compute_document_minhash(
    text: str,
    *,
    num_perm: int = 128,
    shingle_tokens: int = 5,
    seed: int = 1,
) -> MinHash | None:
    """Compute a deterministic `datasketch.MinHash` over normalized k-token/word shingles."""
    tokens = _SHINGLE_TOKEN_RE.findall(text)
    if not tokens:
        return None

    k = max(1, min(shingle_tokens, len(tokens)))
    shingles = {
        " ".join(tokens[idx : idx + k]).encode("utf-8")
        for idx in range(len(tokens) - k + 1)
    }
    mh = MinHash(num_perm=num_perm, seed=seed)
    mh.update_batch(list(shingles))
    return mh


def deduplicate_documents(
    items: Sequence[DedupItem],
    config: DedupConfig | None = None,
) -> DedupSummary:
    """Run exact SHA-256 deduplication followed by MinHash LSH near-duplicate clustering."""
    cfg = config or DedupConfig()
    if not items:
        return DedupSummary(kept=(), exact_dropped_ids=(), near_dropped_ids=())

    normalized_items: list[DedupItem] = []
    seen_ids: set[str] = set()
    original_order: dict[str, int] = {}

    for pos, raw_item in enumerate(items):
        if raw_item.doc_id in seen_ids:
            raise ValueError(f"Duplicate doc_id in deduplicate_documents: {raw_item.doc_id!r}")
        seen_ids.add(raw_item.doc_id)
        original_order[raw_item.doc_id] = pos
        norm_txt = _normalize_lf(raw_item.text)
        normalized_items.append(
            replace(raw_item, text=norm_txt) if norm_txt != raw_item.text else raw_item
        )

    # Step 1: Exact SHA-256 deduplication over normalized LF UTF-8 text
    by_sha256: dict[str, list[DedupItem]] = defaultdict(list)
    for item in normalized_items:
        digest = sha256_bytes(item.text.encode("utf-8"))
        by_sha256[digest].append(item)

    exact_survivors: list[DedupItem] = []
    exact_dropped: list[str] = []

    for digest in sorted(by_sha256.keys()):
        group = by_sha256[digest]
        ranked = _rank_duplicate_group(group)
        exact_survivors.append(ranked[0])
        for loser in ranked[1:]:
            exact_dropped.append(loser.doc_id)

    # Sort survivors deterministically by doc_id before LSH insertion & querying
    exact_survivors.sort(key=lambda it: it.doc_id)
    exact_dropped.sort()

    m = len(exact_survivors)
    if m <= 1:
        return DedupSummary(
            kept=tuple(exact_survivors),
            exact_dropped_ids=tuple(exact_dropped),
            near_dropped_ids=(),
        )

    # Step 2: MinHash LSH candidate indexing + exact MinHash Jaccard verification + Union-Find
    # Use a slightly permissive LSH band threshold to maximize candidate recall around the
    # boundary while gating every union strictly on `mh_a.jaccard(mh_b) >= cfg.jaccard_threshold`.
    lsh_recall_threshold = min(cfg.jaccard_threshold, max(0.10, cfg.jaccard_threshold - 0.10))
    lsh = MinHashLSH(threshold=lsh_recall_threshold, num_perm=cfg.num_perm)
    minhashes: dict[int, MinHash] = {}

    for idx, item in enumerate(exact_survivors):
        mh = compute_document_minhash(
            item.text,
            num_perm=cfg.num_perm,
            shingle_tokens=cfg.shingle_tokens,
            seed=cfg.seed,
        )
        if mh is not None:
            minhashes[idx] = mh
            lsh.insert(str(idx), mh)

    uf = _UnionFind(m)
    for idx, mh_a in minhashes.items():
        for cand_key in lsh.query(mh_a):
            other_idx = int(cand_key)
            if other_idx <= idx:
                continue
            mh_b = minhashes[other_idx]
            if float(mh_a.jaccard(mh_b)) >= cfg.jaccard_threshold:
                uf.union(idx, other_idx)

    components: dict[int, list[DedupItem]] = defaultdict(list)
    for idx, item in enumerate(exact_survivors):
        components[uf.find(idx)].append(item)

    kept_winners: list[DedupItem] = []
    near_dropped: list[str] = []

    for comp_items in components.values():
        ranked = _rank_duplicate_group(comp_items)
        kept_winners.append(ranked[0])
        for loser in ranked[1:]:
            near_dropped.append(loser.doc_id)

    # Preserve stable input order among kept winners; sort dropped IDs deterministically
    kept_winners.sort(key=lambda it: original_order[it.doc_id])
    near_dropped.sort()

    return DedupSummary(
        kept=tuple(kept_winners),
        exact_dropped_ids=tuple(exact_dropped),
        near_dropped_ids=tuple(near_dropped),
    )


def deduplicate_files_by_quality(
    items: Sequence[DedupItem],
    config: DedupConfig | None = None,
) -> DedupSummary:
    """File-level exact + MinHash LSH deduplication preserving the highest-quality representative
    by `(moon_test_pass, moon_check_pass, is_v1_manifest, is_mooncakes, -pushed_at, -stars)`.
    """
    return deduplicate_documents(items, config=config)


def to_datatrove_documents(records: Iterable[Any]) -> list[Any]:
    """Convert CPT corpus records (`CptCorpusRecord`, `DedupItem`, or `dict`) into
    `datatrove.data.Document` instances without making `datatrove` a hard dependency.

    Raises a clear `ImportError` if `datatrove` is not installed in the current environment.
    """
    try:
        from datatrove.data import Document  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'datatrove' is not installed. "
            "Install `datatrove` (e.g. `pip install datatrove`) to use `to_datatrove_documents()`, "
            "or run the built-in `deduplicate_documents()` pipeline directly."
        ) from exc

    docs: list[Any] = []
    for rec in records:
        if isinstance(rec, DedupItem):
            docs.append(
                Document(
                    text=rec.text,
                    id=rec.doc_id,
                    metadata=dict(rec.metadata),
                )
            )
            continue

        if hasattr(rec, "to_dict") and callable(rec.to_dict):
            row = dict(rec.to_dict())
        elif isinstance(rec, Mapping):
            row = dict(rec)
        else:
            raise TypeError(
                f"Unsupported record type for to_datatrove_documents: {type(rec)!r}"
            )

        doc_id = str(row.pop("id", row.pop("doc_id", "")))
        text = str(row.pop("text", ""))
        docs.append(Document(text=text, id=doc_id, metadata=row))

    return docs
