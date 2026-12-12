"""Pre-ingestion 4-layer deduplication & source contribution gate for `moonbit-corpus`.

Screens externally submitted repository manifests (`configs/community_sources.yaml`) and
local source drop-in bundles (`data/incoming/<batch>/`) BEFORE expensive `moonc 1.0`
compilation, migration, and SFT/RLVR synthesis:

  - Layer 0: Canonical GitHub URL / mooncakes module / exclusion & holdout name blocklist.
  - Layer 1: BOM-stripped LF-normalized `.mbt` file SHA-256 exact match & Fork ratio gate.
  - Layer 2: Deterministic 128-perm MinHash LSH (`Jaccard >= 0.85`) near-duplicate screen.
  - Layer 3: RL-exclusive cluster conflict guard ensuring `(CPT ∪ SFT) ∩ RL = ∅`.

The serialized fingerprint index (`*.json` or `*.json.gz`) stores ONLY metadata, SHA-256
hashes, and 128-uint32 MinHash signatures — zero raw source code text and zero pickle.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gzip
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from datasketch import MinHash, MinHashLSH
import numpy as np
import polars as pl
import yaml

from mbcorpus._resources import get_config_path
from mbcorpus.ingest.github_repos import normalize_github_url
from mbcorpus.io_utils import iter_project_files, read_jsonl, read_text_bom_safe, sha256_bytes
from mbcorpus.quality.decontaminate import (
    CandidateFileInput,
    CandidatePackageInput,
    HoldoutDecontamIndex,
    load_decontam_policy,
)
from mbcorpus.quality.dedup import DedupConfig, compute_document_minhash, load_dedup_config

DEFAULT_SOURCES_YAML = get_config_path("sources.yaml")
DEFAULT_HOLDOUT_YAML = get_config_path("holdout_benchmarks.yaml")
DEFAULT_LICENSES_YAML = get_config_path("licenses.yaml")

_MOON_MOD_ASSIGN_RE = re.compile(
    r'^[ \t]*([A-Za-z0-9_-]+)[ \t]*=[ \t]*"([^"\n]+)"',
    re.MULTILINE,
)
_CPT_FILE_HEADER_RE = re.compile(
    r"(?m)^(?://\s*===\s*File:\s*(.+?)\s*===|<\|file_sep\|>\s*([^\n]+)|//\s*file:\s*([^\n]+))[ \t]*\n"
)

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".hg", ".svn", "target", "_build", ".mooncakes", "node_modules", "__pycache__"}
)


_COMMENT_OR_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*')


def _strip_comments_for_minhash(text: str) -> str:
    """Strip `//` line comments while preserving string literals so comment edits cannot bypass Layer 2/3."""
    return _COMMENT_OR_STRING_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith('"') else "",
        _normalize_lf(text),
    )


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _sha256_text(text: str) -> str:
    return sha256_bytes(_normalize_lf(text).strip().encode("utf-8"))


def _normalize_module_name(raw: str) -> str:
    s = raw.strip().strip("\"'`").split("@", 1)[0].strip("/")
    if s.startswith("mooncakes:"):
        s = s[len("mooncakes:") :].strip("/")
    if s.count("/") != 1:
        return ""
    author, mod = s.split("/", 1)
    if not author or not mod:
        return ""
    return f"{author.lower()}/{mod.lower()}"


def _is_github_like(raw: str) -> bool:
    low = raw.strip().lower()
    return (
        "github.com" in low
        or low.startswith(("http://", "https://", "git@", "ssh://", "git+"))
    )


def _extract_source_identity_from_repo_field(source_repo: str) -> tuple[str, str]:
    """Return `(normalized_url, normalized_module)` from a Parquet `source_repo` value."""
    s = (source_repo or "").strip()
    if not s:
        return "", ""
    if s.lower().startswith("mooncakes:"):
        return "", _normalize_module_name(s)
    if _is_github_like(s):
        return normalize_github_url(s), ""
    if s.count("/") == 1:
        return normalize_github_url(s), _normalize_module_name(s)
    return "", ""


def _split_packed_cpt_files(text: str) -> list[tuple[str, str]]:
    """Extract `(filename, body)` segments from a packed CPT document when markers exist."""
    norm = _normalize_lf(text)
    matches = list(_CPT_FILE_HEADER_RE.finditer(norm))
    if not matches:
        return [("", norm)] if norm.strip() else []
    segments: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        fname = next((g.strip() for g in match.groups() if g and g.strip()), "")
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(norm)
        body = norm[start:end].strip()
        if body:
            segments.append((fname, body))
    return segments


def _detect_default_minhash_scheme(num_perm: int, seed: int) -> str:
    probe = MinHash(num_perm=num_perm, seed=seed)
    return str(getattr(probe, "scheme", "legacy") or "legacy")


def _minhash_from_values(
    values: Sequence[int],
    *,
    num_perm: int,
    seed: int,
    scheme: str | None = None,
) -> MinHash:
    arr = np.asarray(values, dtype=np.uint64)
    target_scheme = scheme or _detect_default_minhash_scheme(num_perm, seed)
    try:
        return MinHash(num_perm=num_perm, seed=seed, hashvalues=arr, scheme=target_scheme)
    except TypeError:
        return MinHash(num_perm=num_perm, seed=seed, hashvalues=arr)


def _load_permissive_spdx_allowlist(licenses_yaml: Path | None) -> set[str]:
    cfg_path = licenses_yaml or DEFAULT_LICENSES_YAML
    if not cfg_path.is_file():
        return {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc", "0bsd", "zlib", "cc0-1.0", "unlicense"}
    raw = yaml.safe_load(read_text_bom_safe(cfg_path)) or {}
    allow: set[str] = set()
    for key in ("permissive_allowlist", "permissive_spdx", "allowed_permissive_spdx", "allowed_spdx"):
        vals = raw.get(key)
        if isinstance(vals, list):
            for item in vals:
                if isinstance(item, str) and item.strip():
                    allow.add(item.strip().lower())
    if not allow:
        # Fallback scan of nested dicts/lists under permissive sections
        for k, v in raw.items():
            if "permissive" in str(k).lower() and isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.strip():
                        allow.add(item.strip().lower())
    return allow or {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause", "isc", "0bsd", "zlib", "cc0-1.0", "unlicense"}


@dataclass
class PrecheckIndex:
    """Zero-source-text read-only fingerprint index for pre-ingestion 4-layer dedup."""

    schema_version: str = "1.0"
    dedup_config: dict[str, Any] = field(default_factory=dict)
    ingested_repo_urls: list[str] = field(default_factory=list)
    ingested_mooncakes_modules: list[str] = field(default_factory=list)
    rl_repo_urls: list[str] = field(default_factory=list)
    rl_mooncakes_modules: list[str] = field(default_factory=list)
    excluded_repo_urls: dict[str, str] = field(default_factory=dict)
    holdout_block_patterns: list[str] = field(default_factory=list)
    file_sha256: dict[str, str] = field(default_factory=dict)
    minhash_signatures: list[dict[str, Any]] = field(default_factory=list)
    module_clusters: dict[str, dict[str, str]] = field(default_factory=dict)
    repo_clusters: dict[str, dict[str, str]] = field(default_factory=dict)
    stats: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if out.suffix.lower() == ".gz":
            with gzip.open(out, "wb", compresslevel=6) as fh:
                fh.write(payload)
        else:
            out.write_bytes(payload)
        return out

    @classmethod
    def load(cls, path: Path) -> "PrecheckIndex":
        src = Path(path)
        if src.suffix.lower() == ".gz":
            with gzip.open(src, "rb") as fh:
                raw = json.loads(fh.read().decode("utf-8"))
        else:
            raw = json.loads(src.read_text(encoding="utf-8"))
        return cls(
            schema_version=str(raw.get("schema_version", "1.0")),
            dedup_config=dict(raw.get("dedup_config") or {}),
            ingested_repo_urls=list(raw.get("ingested_repo_urls") or []),
            ingested_mooncakes_modules=list(raw.get("ingested_mooncakes_modules") or []),
            rl_repo_urls=list(raw.get("rl_repo_urls") or []),
            rl_mooncakes_modules=list(raw.get("rl_mooncakes_modules") or []),
            excluded_repo_urls=dict(raw.get("excluded_repo_urls") or {}),
            holdout_block_patterns=list(raw.get("holdout_block_patterns") or []),
            file_sha256=dict(raw.get("file_sha256") or {}),
            minhash_signatures=list(raw.get("minhash_signatures") or []),
            module_clusters={
                str(k): dict(v)
                for k, v in (raw.get("module_clusters") or {}).items()
                if isinstance(v, Mapping)
            },
            repo_clusters={
                str(k): dict(v)
                for k, v in (raw.get("repo_clusters") or {}).items()
                if isinstance(v, Mapping)
            },
            stats=dict(raw.get("stats") or {}),
        )


def build_precheck_index(
    *,
    parquet_dir: Path | None = None,
    manifests_dir: Path | None = None,
    raw_dirs: Sequence[Path] = (),
    sources_yaml: Path | None = None,
    holdout_yaml: Path | None = None,
    dedup_config: DedupConfig | None = None,
    min_minhash_chars: int = 80,
) -> PrecheckIndex:
    """Build a compact read-only fingerprint index from existing corpus Parquet, manifests, and raw dirs."""
    dcfg = dedup_config or load_dedup_config()
    src_cfg_path = sources_yaml or DEFAULT_SOURCES_YAML
    hold_cfg_path = holdout_yaml or DEFAULT_HOLDOUT_YAML

    ingested_urls: set[str] = set()
    ingested_mods: set[str] = set()
    rl_urls: set[str] = set()
    rl_mods: set[str] = set()
    excluded_urls: dict[str, str] = {}
    holdout_patterns: list[str] = []
    file_sha256: dict[str, str] = {}
    minhash_sigs: list[dict[str, Any]] = []
    seen_mh_keys: set[tuple[str, str]] = set()
    module_clusters: dict[str, dict[str, str]] = {}
    repo_clusters: dict[str, dict[str, str]] = {}

    def _record_cluster_binding(
        *,
        mod: str,
        url: str,
        repo_cluster_id: str,
        assigned_cluster: str,
        rl_subsplit: str = "",
    ) -> None:
        cid = str(repo_cluster_id or "").strip()
        assigned = str(assigned_cluster or "").strip()
        if not assigned:
            return
        sub = str(rl_subsplit or "").strip() if assigned == "rl_exclusive_cluster" else ""
        binding = {
            "repo_cluster_id": cid,
            "assigned_cluster": assigned,
            "rl_subsplit": sub,
        }
        if mod:
            prev = module_clusters.get(mod)
            if prev is None or prev.get("assigned_cluster") != "rl_exclusive_cluster":
                module_clusters[mod] = binding
        if url:
            prev_u = repo_clusters.get(url)
            if prev_u is None or prev_u.get("assigned_cluster") != "rl_exclusive_cluster":
                repo_clusters[url] = binding

    def _record_sha(sha: str, bucket: str) -> None:
        if not sha:
            return
        prev = file_sha256.get(sha)
        # RL-exclusive always takes precedence so CPT/SFT can never shadow an RL conflict.
        if prev != "rl_exclusive":
            file_sha256[sha] = bucket

    def _record_minhash(doc_id: str, text: str, bucket: str, source_repo: str) -> None:
        norm = _normalize_lf(text).strip()
        if len(norm) < min_minhash_chars:
            return
        # Cap giant generated lookup-table files at 32 KiB for fast, deterministic MinHash
        sample = norm[:32768] if len(norm) > 32768 else norm
        sha = _sha256_text(sample)
        key = (sha, bucket)
        if key in seen_mh_keys:
            return
        mh = compute_document_minhash(
            _strip_comments_for_minhash(sample),
            num_perm=dcfg.num_perm,
            shingle_tokens=dcfg.shingle_tokens,
            seed=dcfg.seed,
        )
        if mh is None:
            return
        seen_mh_keys.add(key)
        minhash_sigs.append(
            {
                "id": doc_id,
                "bucket": bucket,
                "source_repo": source_repo,
                "sig": [int(v) for v in mh.hashvalues.tolist()],
            }
        )

    # 1. Load configured official & excluded repos from configs/sources.yaml
    if src_cfg_path.is_file():
        scfg = yaml.safe_load(read_text_bom_safe(src_cfg_path)) or {}
        for item in scfg.get("official_permissive_repos") or []:
            if isinstance(item, Mapping):
                for fld in ("url", "repo"):
                    nurl = normalize_github_url(str(item.get(fld) or ""))
                    if nurl:
                        ingested_urls.add(nurl)
        docs_entry = scfg.get("official_docs")
        if isinstance(docs_entry, Mapping):
            for fld in ("url", "repo"):
                nurl = normalize_github_url(str(docs_entry.get(fld) or ""))
                if nurl:
                    ingested_urls.add(nurl)
        for item in scfg.get("explicitly_excluded_repos") or []:
            if isinstance(item, Mapping):
                reason = str(item.get("reason") or "Explicitly excluded in sources.yaml")
                for fld in ("url", "repo"):
                    nurl = normalize_github_url(str(item.get(fld) or ""))
                    if nurl:
                        excluded_urls[nurl] = reason

    # 2. Load holdout benchmark blocklist & regex patterns
    if hold_cfg_path.is_file():
        hcfg = yaml.safe_load(read_text_bom_safe(hold_cfg_path)) or {}
        swe = hcfg.get("swe_agi_holdout") or {}
        if isinstance(swe, Mapping):
            for key in ("repo", "eval_repo"):
                nurl = normalize_github_url(str(swe.get(key) or ""))
                if nurl:
                    excluded_urls[nurl] = "Locked SWE-AGI holdout benchmark"
        decontam = hcfg.get("decontamination") or {}
        if isinstance(decontam, Mapping):
            for pat in decontam.get("repo_name_block_patterns") or []:
                if isinstance(pat, str) and pat.strip():
                    holdout_patterns.append(pat.strip())

    # 3. Load existing stage-1 manifests (official_repos, community_repos, mooncakes_snapshot)
    if manifests_dir is not None and manifests_dir.is_dir():
        for fname in ("official_repos.jsonl", "community_repos.jsonl"):
            fp = manifests_dir / fname
            if fp.is_file():
                for row in read_jsonl(fp):
                    for fld in ("normalized_url", "url", "repo"):
                        nurl = normalize_github_url(str(row.get(fld) or ""))
                        if nurl:
                            ingested_urls.add(nurl)
        mc_fp = manifests_dir / "mooncakes_snapshot.jsonl"
        if mc_fp.is_file():
            for row in read_jsonl(mc_fp):
                mod = _normalize_module_name(str(row.get("module_name") or ""))
                if mod:
                    ingested_mods.add(mod)
                nurl = normalize_github_url(str(row.get("repository") or ""))
                if nurl:
                    ingested_urls.add(nurl)
        routing_pq = manifests_dir / "cluster_routing.parquet"
        if routing_pq.is_file():
            rdf = pl.read_parquet(routing_pq)
            for row in rdf.iter_rows(named=True):
                cid = str(row.get("repo_cluster_id") or "").strip()
                assigned = str(row.get("assigned_cluster") or "").strip()
                subsplit = str(row.get("rl_subsplit") or "").strip()
                src_type = str(row.get("source_type") or "").strip().lower()
                raw_mod = str(row.get("module_or_repo") or "").strip()
                nmod = _normalize_module_name(raw_mod) if src_type == "mooncakes" else ""
                nurl = normalize_github_url(str(row.get("normalized_repo_url") or ""))
                if nmod:
                    ingested_mods.add(nmod)
                    if assigned == "rl_exclusive_cluster":
                        rl_mods.add(nmod)
                if nurl:
                    ingested_urls.add(nurl)
                    if assigned == "rl_exclusive_cluster":
                        rl_urls.add(nurl)
                _record_cluster_binding(
                    mod=nmod,
                    url=nurl,
                    repo_cluster_id=cid,
                    assigned_cluster=assigned,
                    rl_subsplit=subsplit,
                )

    # 4. Scan existing Parquet shards (CPT, SFT, RLVR, Docs)
    if parquet_dir is not None and parquet_dir.is_dir():
        for cfg_name in ("rl_verifiable", "cpt_permissive", "sft_permissive", "cpt_docs_cc_by_sa"):
            cfg_dir = parquet_dir / cfg_name
            if not cfg_dir.is_dir():
                continue
            bucket = "rl_exclusive" if cfg_name == "rl_verifiable" else "cpt_sft"
            for pq_path in sorted(cfg_dir.glob("*.parquet")):
                df = pl.read_parquet(pq_path)
                cols = set(df.columns)
                for row in df.iter_rows(named=True):
                    doc_id = str(row.get("id") or "")
                    src_repo = str(row.get("source_repo") or "")
                    nurl, nmod = _extract_source_identity_from_repo_field(src_repo)
                    if nurl:
                        ingested_urls.add(nurl)
                        if bucket == "rl_exclusive":
                            rl_urls.add(nurl)
                    if nmod:
                        ingested_mods.add(nmod)
                        if bucket == "rl_exclusive":
                            rl_mods.add(nmod)
                    row_cid = str(row.get("repo_cluster_id") or "").strip()
                    row_assigned = (
                        "rl_exclusive_cluster" if bucket == "rl_exclusive" else "cpt_cluster"
                    )
                    row_sub = str(row.get("rl_subsplit") or "").strip()
                    if row_cid and (nmod or nurl):
                        _record_cluster_binding(
                            mod=nmod,
                            url=nurl,
                            repo_cluster_id=row_cid,
                            assigned_cluster=row_assigned,
                            rl_subsplit=row_sub,
                        )

                    row_sha = str(row.get("sha256") or "").strip().lower()
                    if row_sha:
                        _record_sha(row_sha, bucket)

                    if cfg_name in ("cpt_permissive", "cpt_docs_cc_by_sa") and "text" in cols:
                        text = str(row.get("text") or "")
                        if text.strip():
                            _record_sha(_sha256_text(text), bucket)
                            segs = _split_packed_cpt_files(text)
                            has_named_files = any(fname for fname, _ in segs)
                            if not has_named_files:
                                _record_minhash(doc_id or f"{cfg_name}:doc", text, bucket, src_repo)
                            else:
                                for seg_idx, (fname, seg) in enumerate(segs):
                                    # Index `.mbt` source files (skip manifests/mbti/docs)
                                    if fname and not fname.lower().endswith(".mbt"):
                                        continue
                                    _record_sha(_sha256_text(seg), bucket)
                                    if len(seg) >= min_minhash_chars:
                                        _record_minhash(f"{doc_id}#f{seg_idx}", seg, bucket, src_repo)
                    elif cfg_name == "rl_verifiable":
                        ref_sol = str(row.get("reference_solution") or "")
                        if ref_sol.strip():
                            _record_sha(_sha256_text(ref_sol), "rl_exclusive")
                            _record_minhash(f"{doc_id}#ref", ref_sol, "rl_exclusive", src_repo)
                        scaf = row.get("scaffold_files")
                        if isinstance(scaf, str) and scaf.strip().startswith("{"):
                            try:
                                scaf = json.loads(scaf)
                            except json.JSONDecodeError:
                                scaf = None
                        if isinstance(scaf, Mapping):
                            for fname, content in scaf.items():
                                c_str = str(content or "")
                                if c_str.strip():
                                    _record_sha(_sha256_text(c_str), "rl_exclusive")
                                    _record_minhash(f"{doc_id}#scaf:{fname}", c_str, "rl_exclusive", src_repo)

    # 5. Optional raw unpacked `.mbt` file SHA-256 harvest (catches file-level Fork copies!)
    for raw_root in raw_dirs:
        root_p = Path(raw_root)
        if not root_p.is_dir():
            continue
        for child in sorted(root_p.iterdir(), key=lambda p: p.name):
            if not child.is_dir() or child.name in _SKIP_DIR_NAMES:
                continue
            repo_url, repo_mod = _discover_local_repo_identity(child)
            is_rl = (repo_url and repo_url in rl_urls) or (repo_mod and repo_mod in rl_mods)
            bucket = "rl_exclusive" if is_rl else "cpt_sft"
            if repo_url:
                ingested_urls.add(repo_url)
            if repo_mod:
                ingested_mods.add(repo_mod)
            for mbt_path in iter_project_files(child):
                if mbt_path.suffix.lower() != ".mbt":
                    continue
                try:
                    txt = read_text_bom_safe(mbt_path)
                except OSError:
                    continue
                if txt.strip():
                    _record_sha(_sha256_text(txt), bucket)

    stats = {
        "ingested_repo_urls": len(ingested_urls),
        "ingested_mooncakes_modules": len(ingested_mods),
        "rl_repo_urls": len(rl_urls),
        "rl_mooncakes_modules": len(rl_mods),
        "excluded_repo_urls": len(excluded_urls),
        "file_sha256_total": len(file_sha256),
        "file_sha256_rl": sum(1 for v in file_sha256.values() if v == "rl_exclusive"),
        "minhash_total": len(minhash_sigs),
        "minhash_rl": sum(1 for item in minhash_sigs if item.get("bucket") == "rl_exclusive"),
    }

    return PrecheckIndex(
        schema_version="1.0",
        dedup_config={
            "num_perm": dcfg.num_perm,
            "jaccard_threshold": dcfg.jaccard_threshold,
            "shingle_tokens": dcfg.shingle_tokens,
            "seed": dcfg.seed,
            "scheme": _detect_default_minhash_scheme(dcfg.num_perm, dcfg.seed),
        },
        ingested_repo_urls=sorted(ingested_urls),
        ingested_mooncakes_modules=sorted(ingested_mods),
        rl_repo_urls=sorted(rl_urls),
        rl_mooncakes_modules=sorted(rl_mods),
        excluded_repo_urls=dict(sorted(excluded_urls.items())),
        holdout_block_patterns=holdout_patterns,
        file_sha256=file_sha256,
        minhash_signatures=minhash_sigs,
        module_clusters=dict(sorted(module_clusters.items())),
        repo_clusters=dict(sorted(repo_clusters.items())),
        stats=stats,
    )


def _discover_local_repo_identity(repo_dir: Path) -> tuple[str, str]:
    """Infer `(normalized_github_url, normalized_mooncakes_module)` from local bundle metadata."""
    url = ""
    mod = ""

    manifest_p = repo_dir / "source_manifest.json"
    if manifest_p.is_file():
        try:
            meta = json.loads(read_text_bom_safe(manifest_p))
            if isinstance(meta, Mapping):
                for fld in ("url", "repository", "repo"):
                    cand = normalize_github_url(str(meta.get(fld) or ""))
                    if cand:
                        url = cand
                        break
                mod = _normalize_module_name(str(meta.get("module_name") or ""))
        except (OSError, json.JSONDecodeError):
            pass

    for mod_fname in ("moon.mod", "moon.mod.json"):
        mp = repo_dir / mod_fname
        if not mp.is_file():
            continue
        try:
            txt = read_text_bom_safe(mp)
        except OSError:
            continue
        if mod_fname.endswith(".json"):
            try:
                obj = json.loads(txt)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, Mapping):
                if not mod and isinstance(obj.get("name"), str):
                    mod = _normalize_module_name(obj["name"])
                if not url and isinstance(obj.get("repository"), str):
                    url = normalize_github_url(obj["repository"])
        else:
            for k, v in _MOON_MOD_ASSIGN_RE.findall(txt):
                kl = k.lower()
                if kl == "name" and not mod:
                    mod = _normalize_module_name(v)
                elif kl == "repository" and not url:
                    url = normalize_github_url(v)

    return url, mod


def _check_holdout_patterns(text_candidates: Sequence[str], patterns: Sequence[str]) -> str | None:
    for pat in patterns:
        rx = re.compile(pat)
        for text in text_candidates:
            if text and rx.search(text):
                return pat
    return None


def _discover_local_upgrade_targets(repo_dir: Path) -> tuple[str, str, str]:
    """Read optional `(target_stage, target_cluster_id, target_rl_subsplit)` from `source_manifest.json`."""
    manifest_p = repo_dir / "source_manifest.json"
    if not manifest_p.is_file():
        return "", "", ""
    try:
        meta = json.loads(read_text_bom_safe(manifest_p))
    except (OSError, json.JSONDecodeError):
        return "", "", ""
    if not isinstance(meta, Mapping):
        return "", "", ""
    t_stage = str(meta.get("target_stage") or meta.get("assigned_cluster") or "").strip()
    t_cluster = str(meta.get("target_cluster_id") or meta.get("repo_cluster_id") or "").strip()
    t_sub = str(meta.get("target_rl_subsplit") or meta.get("rl_subsplit") or "").strip()
    return t_stage, t_cluster, t_sub


def _load_cluster_bindings(
    index: PrecheckIndex,
    cluster_routing_path: Path | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Merge module/repo cluster bindings from `index` and an optional `cluster_routing` file."""
    mod_bindings: dict[str, dict[str, str]] = {
        _normalize_module_name(k): dict(v)
        for k, v in (index.module_clusters or {}).items()
        if _normalize_module_name(k) and isinstance(v, Mapping)
    }
    url_bindings: dict[str, dict[str, str]] = {
        normalize_github_url(k): dict(v)
        for k, v in (index.repo_clusters or {}).items()
        if normalize_github_url(k) and isinstance(v, Mapping)
    }

    if cluster_routing_path is not None:
        src = Path(cluster_routing_path)
        if not src.is_file():
            raise FileNotFoundError(f"cluster_routing manifest not found: {src}")
        rows: list[Mapping[str, Any]]
        if src.suffix.lower() == ".parquet":
            rows = pl.read_parquet(src).to_dicts()
        else:
            raw = json.loads(read_text_bom_safe(src))
            rows = list(raw) if isinstance(raw, list) else list(raw.get("rows") or raw.get("clusters") or [])
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            cid = str(row.get("repo_cluster_id") or "").strip()
            assigned = str(row.get("assigned_cluster") or "").strip()
            if assigned not in ("cpt_cluster", "rl_exclusive_cluster"):
                continue
            sub = str(row.get("rl_subsplit") or "").strip() if assigned == "rl_exclusive_cluster" else ""
            binding = {"repo_cluster_id": cid, "assigned_cluster": assigned, "rl_subsplit": sub}
            raw_mod = str(row.get("module_or_repo") or row.get("module_name") or "").strip()
            src_type = str(row.get("source_type") or "").strip().lower()
            nmod = _normalize_module_name(raw_mod) if (not src_type or src_type == "mooncakes") else ""
            nurl = normalize_github_url(str(row.get("normalized_repo_url") or row.get("repo_url") or ""))
            if nmod:
                prev = mod_bindings.get(nmod)
                if prev is None or prev.get("assigned_cluster") != "rl_exclusive_cluster":
                    mod_bindings[nmod] = binding
            if nurl:
                prev_u = url_bindings.get(nurl)
                if prev_u is None or prev_u.get("assigned_cluster") != "rl_exclusive_cluster":
                    url_bindings[nurl] = binding

    rl_mods = set(index.rl_mooncakes_modules)
    rl_urls = set(index.rl_repo_urls)
    for mod in index.ingested_mooncakes_modules:
        nmod = _normalize_module_name(mod)
        if nmod and nmod not in mod_bindings:
            mod_bindings[nmod] = {
                "repo_cluster_id": "",
                "assigned_cluster": "rl_exclusive_cluster" if nmod in rl_mods else "cpt_cluster",
                "rl_subsplit": "",
            }
    for mod in rl_mods:
        nmod = _normalize_module_name(mod)
        if nmod and nmod not in mod_bindings:
            mod_bindings[nmod] = {
                "repo_cluster_id": "",
                "assigned_cluster": "rl_exclusive_cluster",
                "rl_subsplit": "",
            }
    for u in index.ingested_repo_urls:
        nu = normalize_github_url(u)
        if nu and nu not in url_bindings:
            url_bindings[nu] = {
                "repo_cluster_id": "",
                "assigned_cluster": "rl_exclusive_cluster" if nu in rl_urls else "cpt_cluster",
                "rl_subsplit": "",
            }
    for u in rl_urls:
        nu = normalize_github_url(u)
        if nu and nu not in url_bindings:
            url_bindings[nu] = {
                "repo_cluster_id": "",
                "assigned_cluster": "rl_exclusive_cluster",
                "rl_subsplit": "",
            }
    return mod_bindings, url_bindings


@dataclass
class RepoPrecheckResult:
    """Per-candidate verdict from the 4-layer pre-ingestion gate."""

    name: str
    status: str  # "accept" | "accept_partial" | "accept_upgrade" | "reject"
    reason: str
    layer: str  # "layer0_manifest" | "layer0_holdout_decontam" | "layer1_exact_sha256" | "layer2_minhash_lsh" | "layer3_rl_isolation" | "passed"
    normalized_url: str = ""
    module_name: str = ""
    total_mbt_files: int = 0
    exact_duplicate_files: int = 0
    near_duplicate_files: int = 0
    rl_conflict_files: int = 0
    accepted_files: list[str] = field(default_factory=list)
    skipped_files: list[dict[str, str]] = field(default_factory=list)
    upgrade_repo_cluster_id: str = ""
    upgrade_assigned_cluster: str = ""
    upgrade_rl_subsplit: str = ""
    decontam_rechecked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def precheck_sources_yaml(
    sources_yaml_path: Path,
    index: PrecheckIndex,
    *,
    licenses_yaml: Path | None = None,
    allow_version_upgrade: bool = False,
    cluster_routing_path: Path | None = None,
    target_stage: str = "cpt_cluster",
) -> list[RepoPrecheckResult]:
    """Run Layer-0 + Layer-3 manifest validation on a community sources YAML file."""
    raw = yaml.safe_load(read_text_bom_safe(sources_yaml_path)) or {}
    entries = raw.get("community_permissive_repos")
    if entries is None and isinstance(raw, list):
        entries = raw
    if not isinstance(entries, list):
        return []

    allow_spdx = _load_permissive_spdx_allowlist(licenses_yaml)
    ingested_urls = set(index.ingested_repo_urls)
    ingested_mods = set(index.ingested_mooncakes_modules)
    rl_urls = set(index.rl_repo_urls)
    rl_mods = set(index.rl_mooncakes_modules)
    mod_bindings, url_bindings = (
        _load_cluster_bindings(index, cluster_routing_path)
        if allow_version_upgrade
        else ({}, {})
    )

    seen_in_submission: set[str] = set()
    results: list[RepoPrecheckResult] = []

    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            results.append(
                RepoPrecheckResult(
                    name=f"entry[{idx}]",
                    status="reject",
                    reason="Malformed entry (expected YAML mapping)",
                    layer="layer0_manifest",
                )
            )
            continue

        raw_repo = str(entry.get("repo") or "").strip()
        raw_url = str(entry.get("url") or "").strip()
        raw_mod = str(entry.get("module_name") or "").strip()
        spdx = str(entry.get("spdx") or "").strip()
        label = raw_repo or raw_url or raw_mod or f"entry[{idx}]"

        nurl = normalize_github_url(raw_url or raw_repo)
        nmod = _normalize_module_name(raw_mod)

        if not nurl and not nmod:
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason="Missing valid `url`, `repo`, or `module_name`",
                    layer="layer0_manifest",
                )
            )
            continue

        if not spdx or spdx.lower() not in allow_spdx:
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason=f"Declared SPDX {spdx!r} is not in permissive allowlist",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        dedup_key = nurl or f"mooncakes:{nmod}"
        if dedup_key in seen_in_submission:
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason=f"Duplicate entry within submitted YAML ({dedup_key})",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue
        seen_in_submission.add(dedup_key)

        if nurl and nurl in index.excluded_repo_urls:
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason=f"Excluded repository: {index.excluded_repo_urls[nurl]}",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        hit_pat = _check_holdout_patterns([label, raw_repo, raw_url, nurl, nmod], index.holdout_block_patterns)
        if hit_pat is not None:
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason=f"Matched holdout benchmark block pattern {hit_pat!r}",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        if (nurl and nurl in rl_urls) or (nmod and nmod in rl_mods):
            if allow_version_upgrade and nmod and nmod in mod_bindings:
                binding = mod_bindings[nmod]
                orig_stage = binding.get("assigned_cluster", "rl_exclusive_cluster")
                orig_cid = str(binding.get("repo_cluster_id") or "").strip()
                orig_sub = binding.get("rl_subsplit", "")
                if not orig_cid:
                    results.append(
                        RepoPrecheckResult(
                            name=label,
                            status="reject",
                            reason=(
                                f"Cannot verify same-cluster in-place upgrade for '{nmod}': missing "
                                f"repo_cluster_id binding (pass --cluster-routing or rebuild dedup index with cluster_routing)"
                            ),
                            layer="layer3_rl_isolation",
                            normalized_url=nurl,
                            module_name=nmod,
                        )
                    )
                    continue
                req_stage = str(entry.get("target_stage") or target_stage or "cpt_cluster").strip()
                if req_stage == "auto":
                    req_stage = orig_stage
                if req_stage == orig_stage:
                    results.append(
                        RepoPrecheckResult(
                            name=label,
                            status="accept_upgrade",
                            reason=(
                                f"In-place mooncakes version upgrade allowed within {orig_stage} "
                                f"(cluster={orig_cid}); 3-layer holdout decontam required on source bundle"
                            ),
                            layer="passed",
                            normalized_url=nurl,
                            module_name=nmod,
                            upgrade_repo_cluster_id=orig_cid,
                            upgrade_assigned_cluster=orig_stage,
                            upgrade_rl_subsplit=orig_sub,
                        )
                    )
                    continue
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason="Repository belongs to an RL-exclusive cluster; blocked from CPT/SFT",
                    layer="layer3_rl_isolation",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        if (nurl and nurl in ingested_urls) or (nmod and nmod in ingested_mods):
            if allow_version_upgrade and nmod and nmod in mod_bindings:
                binding = mod_bindings[nmod]
                orig_stage = binding.get("assigned_cluster", "cpt_cluster")
                orig_cid = str(binding.get("repo_cluster_id") or "").strip()
                orig_sub = binding.get("rl_subsplit", "")
                if not orig_cid:
                    results.append(
                        RepoPrecheckResult(
                            name=label,
                            status="reject",
                            reason=(
                                f"Cannot verify same-cluster in-place upgrade for '{nmod}': missing "
                                f"repo_cluster_id binding (pass --cluster-routing or rebuild dedup index with cluster_routing)"
                            ),
                            layer="layer3_rl_isolation",
                            normalized_url=nurl,
                            module_name=nmod,
                        )
                    )
                    continue
                url_b = url_bindings.get(nurl) if nurl else None
                req_stage = str(entry.get("target_stage") or target_stage or "cpt_cluster").strip()
                if req_stage == "auto":
                    req_stage = orig_stage
                if url_b and url_b.get("assigned_cluster") and url_b.get("assigned_cluster") != orig_stage:
                    results.append(
                        RepoPrecheckResult(
                            name=label,
                            status="reject",
                            reason="Conflicting stage binding between module and repository URL; cross-stage upgrade forbidden",
                            layer="layer3_rl_isolation",
                            normalized_url=nurl,
                            module_name=nmod,
                        )
                    )
                    continue
                if req_stage != orig_stage:
                    results.append(
                        RepoPrecheckResult(
                            name=label,
                            status="reject",
                            reason=(
                                f"Cross-stage version upgrade forbidden: module '{nmod}' is locked to "
                                f"{orig_stage}, cannot migrate to {req_stage}"
                            ),
                            layer="layer3_rl_isolation",
                            normalized_url=nurl,
                            module_name=nmod,
                        )
                    )
                    continue
                results.append(
                    RepoPrecheckResult(
                        name=label,
                        status="accept_upgrade",
                        reason=(
                            f"In-place mooncakes version upgrade allowed within {orig_stage} "
                            f"(cluster={orig_cid or 'pinned'}); 3-layer holdout decontam required on source bundle"
                        ),
                        layer="passed",
                        normalized_url=nurl,
                        module_name=nmod,
                        upgrade_repo_cluster_id=orig_cid,
                        upgrade_assigned_cluster=orig_stage,
                        upgrade_rl_subsplit=orig_sub,
                    )
                )
                continue
            results.append(
                RepoPrecheckResult(
                    name=label,
                    status="reject",
                    reason="Repository/module already ingested in existing corpus index",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        results.append(
            RepoPrecheckResult(
                name=label,
                status="accept",
                reason="Passed Layer 0 manifest, license, holdout, and RL-isolation checks",
                layer="passed",
                normalized_url=nurl,
                module_name=nmod,
            )
        )

    return results


def precheck_incoming_bundle(
    incoming_dir: Path,
    index: PrecheckIndex,
    *,
    fork_ratio_threshold: float = 0.80,
    min_minhash_chars: int = 80,
    allow_version_upgrade: bool = False,
    cluster_routing_path: Path | None = None,
    target_stage: str = "auto",
    decontam_index: HoldoutDecontamIndex | None = None,
    holdout_yaml: Path | None = None,
) -> list[RepoPrecheckResult]:
    """Run all 4 pre-ingestion layers on a local drop-in bundle directory of `<owner>__<repo>/` folders.

    When `allow_version_upgrade=True`, already-ingested `mooncakes` modules are permitted to
    upgrade strictly IN-PLACE within their original `(repo_cluster_id, assigned_cluster, rl_subsplit)`
    — cross-stage or cross-cluster migration is rejected, and a mandatory 3-layer holdout
    decontamination re-check is executed on the upgraded module files before admission.
    """
    dcfg_raw = index.dedup_config or {}
    num_perm = int(dcfg_raw.get("num_perm", 128))
    jaccard_threshold = float(dcfg_raw.get("jaccard_threshold", 0.85))
    shingle_tokens = int(dcfg_raw.get("shingle_tokens", 5))
    seed = int(dcfg_raw.get("seed", 1))
    scheme = str(dcfg_raw.get("scheme") or "") or _detect_default_minhash_scheme(num_perm, seed)

    ingested_urls = set(index.ingested_repo_urls)
    ingested_mods = set(index.ingested_mooncakes_modules)
    rl_urls = set(index.rl_repo_urls)
    rl_mods = set(index.rl_mooncakes_modules)
    mod_bindings, url_bindings = (
        _load_cluster_bindings(index, cluster_routing_path)
        if allow_version_upgrade
        else ({}, {})
    )
    active_decontam: HoldoutDecontamIndex | None = decontam_index
    if allow_version_upgrade and active_decontam is None:
        active_decontam = HoldoutDecontamIndex.build(
            policy=load_decontam_policy(holdout_yaml or DEFAULT_HOLDOUT_YAML),
            run_moon_fmt=False,
        )

    # Build fast in-memory MinHashLSH from stored uint32 signatures (zero re-shingling)
    lsh = MinHashLSH(threshold=jaccard_threshold, num_perm=num_perm)
    stored_mhs: dict[str, tuple[MinHash, str, str]] = {}
    for idx_i, rec in enumerate(index.minhash_signatures):
        sig = rec.get("sig")
        if not sig or len(sig) != num_perm:
            continue
        key = f"idx_{idx_i}"
        mh = _minhash_from_values(sig, num_perm=num_perm, seed=seed, scheme=scheme)
        lsh.insert(key, mh)
        stored_mhs[key] = (mh, str(rec.get("bucket", "cpt_sft")), str(rec.get("source_repo", "")))

    batch_seen_sha: set[str] = set()
    results: list[RepoPrecheckResult] = []

    root = Path(incoming_dir)
    if not root.is_dir():
        return results

    repo_dirs = [p for p in sorted(root.iterdir(), key=lambda p: p.name) if p.is_dir() and p.name not in _SKIP_DIR_NAMES]

    for repo_dir in repo_dirs:
        repo_name = repo_dir.name
        nurl, nmod = _discover_local_repo_identity(repo_dir)

        # Layer 0: URL / module / exclusion / holdout / RL URL check
        if nurl and nurl in index.excluded_repo_urls:
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason=f"Excluded repository: {index.excluded_repo_urls[nurl]}",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        hit_pat = _check_holdout_patterns([repo_name, nurl, nmod], index.holdout_block_patterns)
        if hit_pat is not None:
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason=f"Matched holdout benchmark block pattern {hit_pat!r}",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        # Optional same-cluster, same-stage in-place mooncakes version upgrade path
        is_known_mc_upgrade = bool(
            allow_version_upgrade
            and nmod
            and (nmod in mod_bindings or nmod in ingested_mods or nmod in rl_mods)
        )
        if is_known_mc_upgrade:
            binding = mod_bindings.get(nmod) or {
                "repo_cluster_id": "",
                "assigned_cluster": "rl_exclusive_cluster" if nmod in rl_mods else "cpt_cluster",
                "rl_subsplit": "",
            }
            orig_cid = str(binding.get("repo_cluster_id") or "").strip()
            orig_stage = str(binding.get("assigned_cluster") or "").strip()
            orig_sub = str(binding.get("rl_subsplit") or "").strip()

            if not orig_cid:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason=(
                            f"Cannot verify same-cluster in-place upgrade for '{nmod}': missing "
                            f"repo_cluster_id binding (pass --cluster-routing or rebuild dedup index with cluster_routing)"
                        ),
                        layer="layer3_rl_isolation",
                        normalized_url=nurl,
                        module_name=nmod,
                    )
                )
                continue

            # Cross-check URL binding if known so an upgrade cannot conflate CPT & RL URLs
            url_b = url_bindings.get(nurl) if nurl else None
            if url_b is not None:
                u_stage = str(url_b.get("assigned_cluster") or "").strip()
                u_cid = str(url_b.get("repo_cluster_id") or "").strip()
                if u_stage and u_stage != orig_stage:
                    results.append(
                        RepoPrecheckResult(
                            name=repo_name,
                            status="reject",
                            reason=(
                                f"Cross-stage conflict between module '{nmod}' ({orig_stage}) and "
                                f"URL '{nurl}' ({u_stage}); upgrade forbidden"
                            ),
                            layer="layer3_rl_isolation",
                            normalized_url=nurl,
                            module_name=nmod,
                        )
                    )
                    continue
                if u_cid and orig_cid and u_cid != orig_cid:
                    results.append(
                        RepoPrecheckResult(
                            name=repo_name,
                            status="reject",
                            reason=(
                                f"Cross-cluster conflict between module '{nmod}' ({orig_cid}) and "
                                f"URL '{nurl}' ({u_cid}); upgrade forbidden"
                            ),
                            layer="layer3_rl_isolation",
                            normalized_url=nurl,
                            module_name=nmod,
                        )
                    )
                    continue

            cand_t_stage, cand_t_cid, cand_t_sub = _discover_local_upgrade_targets(repo_dir)
            effective_target_stage = cand_t_stage or ("" if target_stage == "auto" else target_stage)
            if effective_target_stage and effective_target_stage != orig_stage:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason=(
                            f"Cross-stage version upgrade forbidden: module '{nmod}' is locked to "
                            f"{orig_stage} (cluster={orig_cid or 'pinned'}), cannot migrate to {effective_target_stage}"
                        ),
                        layer="layer3_rl_isolation",
                        normalized_url=nurl,
                        module_name=nmod,
                    )
                )
                continue
            if cand_t_cid and orig_cid and cand_t_cid != orig_cid:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason=(
                            f"Cross-cluster version upgrade forbidden: module '{nmod}' is locked to "
                            f"cluster {orig_cid}, cannot move to {cand_t_cid}"
                        ),
                        layer="layer3_rl_isolation",
                        normalized_url=nurl,
                        module_name=nmod,
                    )
                )
                continue
            if cand_t_sub and orig_sub and cand_t_sub != orig_sub:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason=(
                            f"Cross-subsplit version upgrade forbidden: module '{nmod}' is locked to "
                            f"{orig_sub}, cannot move to {cand_t_sub}"
                        ),
                        layer="layer3_rl_isolation",
                        normalized_url=nurl,
                        module_name=nmod,
                    )
                )
                continue

            # Collect source files for mandatory 3-layer holdout decontamination & cross-stage scan
            mbt_files = [p for p in iter_project_files(repo_dir) if p.suffix.lower() == ".mbt"]
            if not mbt_files:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason="No .mbt source files found in upgraded mooncakes candidate",
                        layer="layer1_exact_sha256",
                        normalized_url=nurl,
                        module_name=nmod,
                    )
                )
                continue

            decontam_files: list[CandidateFileInput] = []
            for fp in iter_project_files(repo_dir, suffixes=(".mbt", ".mbti", ".md")):
                rel_p = fp.relative_to(repo_dir).as_posix()
                decontam_files.append(
                    CandidateFileInput(rel_path=rel_p, content=_normalize_lf(read_text_bom_safe(fp)))
                )
            assert active_decontam is not None
            dres = active_decontam.audit_candidate(
                CandidatePackageInput(
                    candidate_id=f"upgrade:{nmod}",
                    module_name=nmod,
                    repo_url=nurl,
                    files=tuple(decontam_files),
                ),
                quarantine_whole_package_on_file_hit=True,
            )
            if dres.contaminated:
                hit_summary = "; ".join(dres.reasons[:3]) if dres.reasons else "holdout_decontam_hit"
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason=f"Upgraded module failed 3-layer holdout decontamination: {hit_summary}",
                        layer="layer0_holdout_decontam",
                        normalized_url=nurl,
                        module_name=nmod,
                        total_mbt_files=len(mbt_files),
                        decontam_rechecked=True,
                    )
                )
                continue

            # Enforce zero cross-stage leakage against the OPPOSITE stage's SHA-256 / MinHash signatures
            forbidden_bucket = "rl_exclusive" if orig_stage == "cpt_cluster" else "cpt_sft"
            cross_hits = 0
            cross_detail = ""
            non_empty_mbt_rels: list[str] = []
            upgrade_skipped: list[dict[str, str]] = []
            for mbt in mbt_files:
                rel = mbt.relative_to(repo_dir).as_posix()
                text = _normalize_lf(read_text_bom_safe(mbt))
                if not text.strip():
                    upgrade_skipped.append({"file": rel, "reason": "empty_file"})
                    continue
                sha = _sha256_text(text)
                hit_b = index.file_sha256.get(sha)
                if hit_b == forbidden_bucket:
                    cross_hits += 1
                    cross_detail = f"Exact SHA-256 cross-stage collision with {forbidden_bucket} ({rel})"
                    upgrade_skipped.append({"file": rel, "reason": f"cross_stage_exact:{forbidden_bucket}"})
                    continue
                if len(text.strip()) >= min_minhash_chars and stored_mhs:
                    mh = compute_document_minhash(
                        _strip_comments_for_minhash(text[:32768] if len(text) > 32768 else text),
                        num_perm=num_perm,
                        shingle_tokens=shingle_tokens,
                        seed=seed,
                    )
                    if mh is not None:
                        hit_near_cross = False
                        for cand_key in lsh.query(mh):
                            ref_mh, ref_bucket, ref_src = stored_mhs[cand_key]
                            if ref_bucket != forbidden_bucket:
                                continue
                            j_sim = float(mh.jaccard(ref_mh))
                            if j_sim >= jaccard_threshold:
                                cross_hits += 1
                                cross_detail = (
                                    f"Near-duplicate cross-stage collision with {forbidden_bucket} "
                                    f"({rel}, Jaccard={j_sim:.2f}, ref={ref_src})"
                                )
                                upgrade_skipped.append(
                                    {"file": rel, "reason": f"cross_stage_near:{forbidden_bucket}:{j_sim:.2f}"}
                                )
                                hit_near_cross = True
                                break
                        if hit_near_cross:
                            continue
                non_empty_mbt_rels.append(rel)

            if cross_hits > 0:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason=cross_detail or f"Cross-stage overlap with {forbidden_bucket} during upgrade",
                        layer="layer3_rl_isolation",
                        normalized_url=nurl,
                        module_name=nmod,
                        total_mbt_files=len(mbt_files),
                        rl_conflict_files=cross_hits,
                        skipped_files=upgrade_skipped,
                        decontam_rechecked=True,
                    )
                )
                continue

            if not non_empty_mbt_rels:
                results.append(
                    RepoPrecheckResult(
                        name=repo_name,
                        status="reject",
                        reason="All .mbt source files are empty in upgraded mooncakes candidate",
                        layer="layer1_exact_sha256",
                        normalized_url=nurl,
                        module_name=nmod,
                        total_mbt_files=len(mbt_files),
                        skipped_files=upgrade_skipped,
                        decontam_rechecked=True,
                    )
                )
                continue

            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="accept_upgrade",
                    reason=(
                        f"In-place mooncakes upgrade accepted within {orig_stage} "
                        f"(cluster={orig_cid or 'pinned'}, subsplit={orig_sub or 'none'}, "
                        f"3-layer holdout decontam passed)"
                    ),
                    layer="passed",
                    normalized_url=nurl,
                    module_name=nmod,
                    total_mbt_files=len(mbt_files),
                    accepted_files=non_empty_mbt_rels,
                    skipped_files=upgrade_skipped,
                    upgrade_repo_cluster_id=orig_cid,
                    upgrade_assigned_cluster=orig_stage,
                    upgrade_rl_subsplit=orig_sub,
                    decontam_rechecked=True,
                )
            )
            continue

        if (nurl and nurl in rl_urls) or (nmod and nmod in rl_mods):
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason="Matches existing RL-exclusive cluster URL/module; blocked from CPT/SFT",
                    layer="layer3_rl_isolation",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        if (nurl and nurl in ingested_urls) or (nmod and nmod in ingested_mods):
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason="Repository/module already ingested in existing corpus index",
                    layer="layer0_manifest",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        # Collect `.mbt` files in candidate repo
        mbt_files = [p for p in iter_project_files(repo_dir) if p.suffix.lower() == ".mbt"]
        if not mbt_files:
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason="No .mbt source files found in candidate directory",
                    layer="layer1_exact_sha256",
                    normalized_url=nurl,
                    module_name=nmod,
                )
            )
            continue

        exact_dup = 0
        near_dup = 0
        rl_hits = 0
        accepted_files: list[str] = []
        accepted_shas: list[str] = []
        skipped_files: list[dict[str, str]] = []
        rl_conflict_detail = ""

        for mbt in mbt_files:
            rel = mbt.relative_to(repo_dir).as_posix()
            text = _normalize_lf(read_text_bom_safe(mbt))
            if not text.strip():
                skipped_files.append({"file": rel, "reason": "empty_file"})
                continue

            # Layer 1: Exact file SHA-256 check
            sha = _sha256_text(text)
            hit_bucket = index.file_sha256.get(sha)
            if hit_bucket == "rl_exclusive":
                rl_hits += 1
                rl_conflict_detail = f"Exact SHA-256 match with RL-exclusive cluster ({rel})"
                skipped_files.append({"file": rel, "reason": "rl_exclusive_exact_sha256"})
                continue
            if hit_bucket is not None:
                exact_dup += 1
                skipped_files.append({"file": rel, "reason": "existing_corpus_exact_sha256"})
                continue
            if sha in batch_seen_sha:
                exact_dup += 1
                skipped_files.append({"file": rel, "reason": "intra_batch_exact_sha256"})
                continue

            # Layer 2: MinHash LSH near-duplicate check (+ Layer 3 RL conflict check)
            matched_near = False
            if len(text.strip()) >= min_minhash_chars and stored_mhs:
                mh = compute_document_minhash(
                    _strip_comments_for_minhash(text[:32768] if len(text) > 32768 else text),
                    num_perm=num_perm,
                    shingle_tokens=shingle_tokens,
                    seed=seed,
                )
                if mh is not None:
                    best_rl_j = 0.0
                    best_cpt_j = 0.0
                    best_src = ""
                    for cand_key in lsh.query(mh):
                        ref_mh, ref_bucket, ref_src = stored_mhs[cand_key]
                        j_sim = float(mh.jaccard(ref_mh))
                        if j_sim >= jaccard_threshold:
                            if ref_bucket == "rl_exclusive" and j_sim > best_rl_j:
                                best_rl_j = j_sim
                                best_src = ref_src
                            elif j_sim > best_cpt_j:
                                best_cpt_j = j_sim
                                best_src = ref_src

                    if best_rl_j >= jaccard_threshold:
                        rl_hits += 1
                        rl_conflict_detail = (
                            f"Near-duplicate with RL-exclusive cluster ({rel}, Jaccard={best_rl_j:.2f}, ref={best_src})"
                        )
                        skipped_files.append({"file": rel, "reason": f"rl_exclusive_near_dup:{best_rl_j:.2f}"})
                        matched_near = True
                    elif best_cpt_j >= jaccard_threshold:
                        near_dup += 1
                        skipped_files.append({"file": rel, "reason": f"existing_corpus_near_dup:{best_cpt_j:.2f}"})
                        matched_near = True

            if not matched_near:
                accepted_shas.append(sha)
                accepted_files.append(rel)

        total_files = len(mbt_files)

        # Layer 3 verdict: ANY RL-exclusive overlap blocks the entire repo from entering CPT/SFT
        if rl_hits > 0:
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason=rl_conflict_detail or "Overlaps with RL-exclusive cluster; blocked from CPT/SFT",
                    layer="layer3_rl_isolation",
                    normalized_url=nurl,
                    module_name=nmod,
                    total_mbt_files=total_files,
                    exact_duplicate_files=exact_dup,
                    near_duplicate_files=near_dup,
                    rl_conflict_files=rl_hits,
                    accepted_files=[],
                    skipped_files=skipped_files,
                )
            )
            continue

        dup_ratio = (exact_dup + near_dup) / max(1, total_files)
        if not accepted_files or dup_ratio >= fork_ratio_threshold:
            layer_name = "layer1_exact_sha256" if exact_dup >= near_dup else "layer2_minhash_lsh"
            results.append(
                RepoPrecheckResult(
                    name=repo_name,
                    status="reject",
                    reason=(
                        f"Duplicate/Fork repository ({exact_dup} exact + {near_dup} near / {total_files} files = "
                        f"{dup_ratio:.0%} >= {fork_ratio_threshold:.0%} threshold)"
                    ),
                    layer=layer_name,
                    normalized_url=nurl,
                    module_name=nmod,
                    total_mbt_files=total_files,
                    exact_duplicate_files=exact_dup,
                    near_duplicate_files=near_dup,
                    rl_conflict_files=0,
                    accepted_files=[],
                    skipped_files=skipped_files,
                )
            )
            continue

        # Commit accepted SHAs to intra-batch dedup set only after the repo passes all gates
        batch_seen_sha.update(accepted_shas)
        status = "accept_partial" if skipped_files else "accept"
        reason = (
            f"Accepted {len(accepted_files)}/{total_files} unique .mbt files ({len(skipped_files)} duplicate files stripped)"
            if skipped_files
            else f"All {len(accepted_files)} .mbt files passed 4-layer pre-ingest dedup"
        )
        results.append(
            RepoPrecheckResult(
                name=repo_name,
                status=status,
                reason=reason,
                layer="passed",
                normalized_url=nurl,
                module_name=nmod,
                total_mbt_files=total_files,
                exact_duplicate_files=exact_dup,
                near_duplicate_files=near_dup,
                rl_conflict_files=0,
                accepted_files=accepted_files,
                skipped_files=skipped_files,
            )
        )

    return results


def render_precheck_markdown(
    results: Sequence[RepoPrecheckResult],
    index_stats: Mapping[str, Any],
) -> str:
    """Render a concise Markdown audit table for pre-ingestion dedup results."""
    accepted = sum(1 for r in results if r.status in ("accept", "accept_partial", "accept_upgrade"))
    rejected = sum(1 for r in results if r.status == "reject")
    lines = [
        "# Pre-Ingestion 4-Layer Dedup Report",
        "",
        f"- **Candidates Checked**: `{len(results)}` (`{accepted}` accepted, `{rejected}` rejected)",
        f"- **Reference Index**: `{index_stats.get('ingested_repo_urls', 0)}` repo URLs, "
        f"`{index_stats.get('ingested_mooncakes_modules', 0)}` mooncakes modules, "
        f"`{index_stats.get('file_sha256_total', 0)}` file SHA-256 hashes, "
        f"`{index_stats.get('minhash_total', 0)}` MinHash signatures (`{index_stats.get('minhash_rl', 0)}` RL-exclusive)",
        "",
        "| Candidate | Status | Layer | Files (Acc / Total) | Reason |",
        "| :--- | :---: | :--- | :---: | :--- |",
    ]
    for r in results:
        file_col = f"{len(r.accepted_files)} / {r.total_mbt_files}" if r.total_mbt_files else "—"
        lines.append(f"| `{r.name}` | **{r.status}** | `{r.layer}` | `{file_col}` | {r.reason} |")
    lines.append("")
    return "\n".join(lines)
