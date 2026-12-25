"""Stage 3 CPT corpus builder: compiler tiering, Kahn topological module packing,
UTF-8 FIM byte-span rebasing, code-fence validation, and 8% cluster token cap.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import heapq
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Iterable, Literal, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from mbcorpus.ingest.docs_builder import ProcessedDocRecord, extract_moonbit_fences
from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import (
    DEFAULT_MOONC_VERSION as DEFAULT_MOONC_VERSION,
    MbtCoreBridge,
    detect_live_moonc_version,
    find_moon_binaries,
)
from mbcorpus.quality.decontaminate import CandidateFileInput
from mbcorpus.quality.dedup import (
    DedupConfig,
    DedupItem,
    DedupQualityMeta,
    DedupSummary,
    deduplicate_documents,
    load_dedup_config,
    quality_tier_priority_rank,
)
from mbcorpus._resources import get_config_path
from mbcorpus.quality.heuristics import (
    HeuristicFilterConfig,
    ModuleHeuristicAudit,
    _extract_snapshot_literals_in_test_body,
    _find_matching_brace,
    _skip_char_literal,
    _skip_string_literal,
    audit_module_heuristics,
    is_test_mbt_file,
    load_heuristic_filter_config,
)
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.config_migrator import (
    DANGEROUS_CONFIG_HOOK_KEYS,
    inspect_config_security,
    migrate_moon_pkg_json_text as _shared_migrate_moon_pkg_json_text,
    strip_comments_outside_strings,
)
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.mooncakes_deps import (
    resolve_offline_mooncakes_deps,
    sync_worker_mooncakes_mount,
    unmount_worker_mooncakes,
)
from mbcorpus.toolchain.syntax_upgrader import (
    MOONBIT_1_0_KEYWORDS,
    MOONBIT_LEGACY_ASSERTION_MACROS,
    upgrade_mbt_source_with_report,
)
from mbcorpus.toolchain.win_job import run_bounded_subprocess

DEFAULT_PIPELINE_CONFIG: Path = get_config_path("pipeline.yaml")
DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")
DEFAULT_CPT_CHECK_TIMEOUT_SEC: float = 90.0

# File-level heuristic rejections that exclude oversized data/fixture/lookup-table files
# strictly at the CPT text-packing layer WITHOUT invalidating an intact module that already
# passed `moon check --frozen`. Whole-repo junk dumps (e.g. `giant_zero_test_data_table_dump`)
# are still rejected at the module level by `audit_module_heuristics`.
_PACK_LAYER_ONLY_REJECTION_REASONS: frozenset[str] = frozenset(
    {
        "empty_file",
        "exceeds_max_file_bytes",
        "exceeds_max_single_line_chars",
        "exceeds_max_avg_line_chars",
        "excessive_numeric_or_byte_literals",
        "encoded_data",
        "low_gzip_ratio",
        "excessive_duplicate_lines",
    }
)

CptConfigName = Literal["cpt_permissive", "cpt_docs_cc_by_sa"]
CptDocType = Literal["module_pack", "literate_mbt_md", "doc_markdown"]
CptQualityTier = Literal["tier1_verified", "tier2_migrated"]

FIM_SPAN_ARROW_TYPE = pa.struct(
    [
        pa.field("kind", pa.string(), nullable=False),
        pa.field("start_byte", pa.int32(), nullable=False),
        pa.field("end_byte", pa.int32(), nullable=False),
    ]
)

CPT_PARQUET_ARROW_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("repo_cluster_id", pa.string(), nullable=False),
        pa.field("assigned_stage", pa.string(), nullable=False),
        pa.field("source_repo", pa.string(), nullable=False),
        pa.field("source_version_or_sha", pa.string(), nullable=False),
        pa.field("spdx_license", pa.string(), nullable=False),
        pa.field("moonc_version", pa.string(), nullable=False),
        pa.field("quality_tier", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field("text", pa.string(), nullable=False),
        pa.field("doc_type", pa.string(), nullable=False),
        pa.field("fim_spans", pa.list_(FIM_SPAN_ARROW_TYPE), nullable=False),
        pa.field("token_count", pa.int32(), nullable=False),
    ]
)

_MOONBIT_KEYWORDS: frozenset[str] = MOONBIT_1_0_KEYWORDS

_LEGACY_ASSERTION_MACROS: frozenset[str] = MOONBIT_LEGACY_ASSERTION_MACROS

_DANGEROUS_HOOK_KEYS: frozenset[str] = DANGEROUS_CONFIG_HOOK_KEYS

_MOD_NAME_RE = re.compile(r'(?m)^[ \t]*name[ \t]*=[ \t]*"([^"\n]+)"')
_IMPORT_BLOCK_RE = re.compile(
    r'(?ms)^[ \t]*import(?P<prefix_kind>[ \t]+"?(?:test|wbtest)"?)?[ \t]*\{(?P<body>[^}]*)\}'
    r'(?:[ \t]*for[ \t]+"?(?P<suffix_kind>test|wbtest)"?)?'
)
_QUOTED_STR_RE = re.compile(r'"([^"\n]+)"')
_FILE_HEADER_PARSE_RE = re.compile(
    r"^// === File: (?P<path>[^=\n]+?) ===$",
    re.MULTILINE,
)

_MBTI_SECTION_HEADER_RE = re.compile(
    r"^// (?:Values|Errors|Types and methods|Type aliases|Traits)\s*$"
)

_TOP_FIM_DECL_RE = re.compile(
    r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?(?:priv[ \t]+)?(?:async[ \t]+)?"
    r"(?P<kw>fn|struct|enum|suberror|type)\b",
    re.MULTILINE,
)

_TOKEN_ESTIMATE_RE = re.compile(
    r"\n[ \t]*|[A-Za-z_][A-Za-z0-9_]*|\d+|[\u4e00-\u9fff]|///\||"
    r"\.\.<=|>=\.\.|\.\.=|\.\.<|\.\.\.|>\.\.|"
    r"->|=>|\|>|<\||<\+|<\?|=~|==|!=|<=|>=|&&|\|\||::|\.\.|[^\s]",
    re.UNICODE,
)
_CAMEL_SUBWORD_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+")


@dataclass(frozen=True)
class CptBuilderConfig:
    """Runtime and quality configuration for Stage 3 CPT corpus assembly."""

    moonc_version: str = field(default_factory=detect_live_moonc_version)
    max_pack_bytes: int = 131072
    max_pack_tokens: int = 32768
    max_repo_bytes: int = 2_097_152
    max_single_cluster_token_share: float = 0.08
    enforce_cap_min_clusters: int | None = None
    enforce_cap_on_small_sample: bool = True
    tokenizer_json_path: Path | None = None
    check_timeout_sec: float = DEFAULT_CPT_CHECK_TIMEOUT_SEC
    mooncakes_cache_dir: Path | None = None
    allowed_external_deps: frozenset[str] | None = None
    heuristics: HeuristicFilterConfig = field(default_factory=HeuristicFilterConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)

    def __post_init__(self) -> None:
        if float(self.check_timeout_sec) <= 0:
            raise ValueError(f"check_timeout_sec must be > 0, got {self.check_timeout_sec!r}")
        if self.mooncakes_cache_dir is not None:
            object.__setattr__(self, "mooncakes_cache_dir", Path(self.mooncakes_cache_dir).resolve())
        if self.allowed_external_deps is not None and not isinstance(self.allowed_external_deps, frozenset):
            object.__setattr__(
                self,
                "allowed_external_deps",
                frozenset(str(d).strip() for d in self.allowed_external_deps if str(d).strip()),
            )


@dataclass(frozen=True)
class CptCorpusRecord:
    """Validated Stage 3 CPT record adhering strictly to `CPT_PARQUET_ARROW_SCHEMA`."""

    id: str
    repo_cluster_id: str
    assigned_stage: str
    source_repo: str
    source_version_or_sha: str
    spdx_license: str
    moonc_version: str
    quality_tier: CptQualityTier
    sha256: str
    text: str
    doc_type: CptDocType
    fim_spans: tuple[dict[str, Any], ...]
    token_count: int
    packed_units: tuple[tuple[str, str], ...] = field(default=(), repr=False, compare=False)
    quality_meta: DedupQualityMeta | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.assigned_stage != "cpt":
            raise ValueError(f"assigned_stage must be 'cpt', got {self.assigned_stage!r}")
        if self.quality_tier not in ("tier1_verified", "tier2_migrated"):
            raise ValueError(f"Invalid quality_tier={self.quality_tier!r}")
        if self.doc_type not in ("module_pack", "literate_mbt_md", "doc_markdown"):
            raise ValueError(f"Invalid doc_type={self.doc_type!r}")
        validate_fim_spans_utf8(self.text, self.fim_spans)

    def to_dict(self) -> dict[str, Any]:
        """Serialize exact 13-column Parquet row dictionary."""
        return {
            "id": self.id,
            "repo_cluster_id": self.repo_cluster_id,
            "assigned_stage": self.assigned_stage,
            "source_repo": self.source_repo,
            "source_version_or_sha": self.source_version_or_sha,
            "spdx_license": self.spdx_license,
            "moonc_version": self.moonc_version,
            "quality_tier": self.quality_tier,
            "sha256": self.sha256,
            "text": self.text,
            "doc_type": self.doc_type,
            "fim_spans": [
                {
                    "kind": str(sp["kind"]),
                    "start_byte": int(sp["start_byte"]),
                    "end_byte": int(sp["end_byte"]),
                }
                for sp in self.fim_spans
            ],
            "token_count": int(self.token_count),
        }


@dataclass(frozen=True)
class ModuleClassificationResult:
    """Outcome of the two-tier compiler & syntax-migration gate."""

    accepted: bool
    quality_tier: Literal["tier1_verified", "tier2_migrated", "rejected"]
    rejection_reason: str = ""
    quarantine_reasons: tuple[str, ...] = ()
    normalized_files: Mapping[str, str] = field(default_factory=dict)
    upgraded_moon_mod_json: bool = False
    upgraded_moon_pkg_json_count: int = 0
    replaced_macros: tuple[str, ...] = ()


@dataclass(frozen=True)
class ClusterCapSummary:
    """Audit summary of the 8% single-cluster token anti-dominance cap."""

    kept: tuple[CptCorpusRecord, ...]
    dropped_ids: tuple[str, ...]
    cap_applied: bool
    skipped_reason: str
    total_tokens_before: int
    total_tokens_after: int
    cluster_shares_after: Mapping[str, float]


@dataclass(frozen=True)
class CptFinalizeResult:
    """Final deduplicated and anti-dominance-capped Stage 3 CPT splits."""

    cpt_permissive: tuple[CptCorpusRecord, ...]
    cpt_docs_cc_by_sa: tuple[CptCorpusRecord, ...]
    permissive_dedup: DedupSummary
    docs_dedup: DedupSummary
    permissive_cap: ClusterCapSummary


def load_cpt_builder_config(
    pipeline_yaml: Path | None = None,
    sources_yaml: Path | None = None,
    *,
    tokenizer_json_path: Path | None = None,
) -> CptBuilderConfig:
    """Load `CptBuilderConfig` from `configs/pipeline.yaml` and `configs/sources.yaml`."""
    p_path = pipeline_yaml or DEFAULT_PIPELINE_CONFIG
    s_path = sources_yaml or DEFAULT_SOURCES_CONFIG

    p_cfg: dict[str, Any] = {}
    if p_path.is_file():
        p_cfg = yaml.safe_load(read_text_bom_safe(p_path)) or {}
    qf = p_cfg.get("quality_filters") or {}

    moonc_ver = detect_live_moonc_version(sources_yaml=s_path)

    heuristics_cfg = load_heuristic_filter_config(p_path)
    dedup_cfg = load_dedup_config(p_path)

    return CptBuilderConfig(
        moonc_version=moonc_ver,
        max_pack_bytes=int(qf.get("max_pack_bytes", 131072)),
        max_pack_tokens=int(qf.get("max_pack_tokens", 32768)),
        max_repo_bytes=int(qf.get("max_repo_bytes", 2_097_152)),
        max_single_cluster_token_share=float(qf.get("max_single_cluster_token_share", 0.08)),
        tokenizer_json_path=tokenizer_json_path,
        heuristics=heuristics_cfg,
        dedup=dedup_cfg,
    )


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def validate_cpt_routing_gate(
    routed: RoutedCandidateRecord | Mapping[str, Any],
) -> tuple[CptConfigName, dict[str, Any]]:
    """Enforce hard cluster isolation and license routing before CPT assembly.

    Raises `ValueError` immediately if `assigned_cluster != 'cpt_cluster'`,
    `'cpt' not in allowed_stages`, `'rl' in allowed_stages`, or `license_status`
    is neither `'permissive'` nor `'share_alike'`.
    """
    if isinstance(routed, RoutedCandidateRecord):
        row = routed.to_row_dict()
    elif isinstance(routed, Mapping):
        row = dict(routed)
    else:
        raise TypeError(f"Unsupported routed record type: {type(routed)!r}")

    cid = str(row.get("candidate_id") or row.get("id") or "<unknown>")
    if bool(row.get("contaminated", False)) or row.get("decontam_clean") is False:
        raise ValueError(f"CPT gate rejected contaminated candidate {cid!r}")
    if bool(row.get("has_dangerous_hooks", False)):
        raise ValueError(f"CPT gate rejected quarantined build-script candidate {cid!r}")
    if row.get("license_ok") is False:
        raise ValueError(f"CPT gate rejected license-disallowed candidate {cid!r}")

    assigned_cluster = str(row.get("assigned_cluster") or "")
    raw_stages = row.get("allowed_stages")
    if raw_stages is None:
        allowed_stages: list[str] = []
    elif hasattr(raw_stages, "tolist") and not isinstance(raw_stages, (str, bytes, Mapping)):
        allowed_stages = [str(s) for s in raw_stages.tolist()]
    elif isinstance(raw_stages, Iterable) and not isinstance(raw_stages, (str, bytes, Mapping)):
        allowed_stages = [str(s) for s in raw_stages]
    else:
        allowed_stages = []

    license_status = str(row.get("license_status") or "")
    spdx_license = str(row.get("spdx_license") or "").strip()
    repo_cluster_id = str(row.get("repo_cluster_id") or "").strip()

    if assigned_cluster != "cpt_cluster":
        raise ValueError(
            f"Cluster isolation violation for candidate {cid!r}: "
            f"assigned_cluster={assigned_cluster!r} != 'cpt_cluster' "
            "(rl_exclusive_cluster candidates are strictly forbidden in CPT)"
        )
    if "cpt" not in allowed_stages:
        raise ValueError(
            f"Stage routing violation for candidate {cid!r}: "
            f"'cpt' not in allowed_stages={allowed_stages!r}"
        )
    if "rl" in allowed_stages:
        raise ValueError(
            f"Cluster isolation violation for candidate {cid!r}: "
            f"forbidden 'rl' stage found in allowed_stages={allowed_stages!r}"
        )
    if not repo_cluster_id:
        raise ValueError(f"Missing repo_cluster_id on routed candidate {cid!r}")
    if not spdx_license or spdx_license.upper() in ("UNKNOWN", "NONE", "NOASSERTION"):
        raise ValueError(
            f"Missing or unverified spdx_license={spdx_license!r} on routed candidate {cid!r}"
        )

    if license_status == "permissive":
        if "CC-BY-SA" in spdx_license.upper():
            raise ValueError(
                f"ShareAlike SPDX {spdx_license!r} cannot enter cpt_permissive for candidate {cid!r}"
            )
        target_cfg: CptConfigName = "cpt_permissive"
    elif license_status == "share_alike":
        if "CC-BY-SA" not in spdx_license.upper():
            raise ValueError(
                f"share_alike CPT candidate {cid!r} requires a CC-BY-SA SPDX identifier, got {spdx_license!r}"
            )
        target_cfg = "cpt_docs_cc_by_sa"
    else:
        raise ValueError(
            f"Unsupported license_status={license_status!r} for CPT candidate {cid!r}; "
            "expected 'permissive' or 'share_alike'"
        )

    return target_cfg, row


def load_local_tokenizer(tokenizer_json_path: Path | None) -> Any | None:
    """Load a local `tokenizer.json` file via `tokenizers.Tokenizer.from_file` without any
    network requests to Hugging Face Hub.
    """
    if tokenizer_json_path is None:
        return None
    resolved = Path(tokenizer_json_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Local tokenizer.json not found: {resolved}")
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(resolved))


def estimate_code_tokens(text: str) -> int:
    """Deterministic offline code-aware BPE token estimator (approximating Qwen2.5-Coder BPE)."""
    if not text:
        return 0
    count = 0
    for m in _TOKEN_ESTIMATE_RE.finditer(text):
        tok = m.group(0)
        if tok[0] == "\n":
            count += 1
        elif tok[0].isdigit():
            count += max(1, (len(tok) + 2) // 3)
        elif (tok[0].isalpha() and tok[0].isascii()) or tok[0] == "_":
            if len(tok) <= 6:
                count += 1
            else:
                parts = [p for p in tok.split("_") if p]
                sub_cnt = max(0, len(parts) - 1)
                for part in parts:
                    subwords = _CAMEL_SUBWORD_RE.findall(part) or [part]
                    for sw in subwords:
                        sub_cnt += max(1, (len(sw) + 5) // 6)
                count += max(1, sub_cnt)
        elif ord(tok[0]) > 127:
            count += max(1, len(tok.encode("utf-8")) // 2)
        else:
            count += 1
    return max(1, count)


def count_cpt_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Count tokens using a loaded local `tokenizers.Tokenizer` or `estimate_code_tokens`."""
    if not text:
        return 0
    if tokenizer is not None:
        encoded = tokenizer.encode(text)
        return len(encoded.ids)
    return estimate_code_tokens(text)


def _scan_legacy_bang_positions(source: str) -> list[tuple[int, int, str]]:
    """Locate `(bang_char_idx, bang_end_idx, ident_name)` for every pre-1.0 `f!(...)` call
    outside strings, `#|`/`$|` multiline literals, char literals, and comments.
    """
    text = _normalize_lf(source)
    n = len(text)
    i = 0
    hits: list[tuple[int, int, str]] = []

    while i < n:
        ch = text[i]
        if ch in " \t\r\n;":
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end_c = text.find("*/", i + 2)
            i = n if end_c == -1 else end_c + 2
            continue
        if ch in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            while i < n:
                nl = text.find("\n", i + 2)
                if nl == -1:
                    i = n
                    break
                probe = nl + 1
                while probe < n and text[probe] in " \t":
                    probe += 1
                if probe + 1 < n and text[probe] in ("#", "$") and text[probe + 1] == "|":
                    i = probe
                else:
                    i = nl + 1
                    break
            continue
        if ch == "#" and i + 1 < n and (text[i + 1].isalpha() or text[i + 1] == "["):
            nl = text.find("\n", i + 1)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "b" and i + 1 < n and text[i + 1] in ('"', "'"):
            i += 1
            ch = text[i]
        if ch == '"':
            _, i = _skip_string_literal(text, i)
            continue
        if ch == "'":
            end_c = _skip_char_literal(text, i)
            i = end_c if end_c > i + 1 else i + 1
            continue

        if (ch.isalpha() and ch.islower()) or ch == "_":
            j = i + 1
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            ident = text[i:j]
            if ident not in _MOONBIT_KEYWORDS and j < n and text[j] == "!":
                k = j + 1
                while k < n and text[k] in " \t":
                    k += 1
                if k < n and text[k] == "(":
                    hits.append((j, j + 1, ident))
            i = j
            continue

        i += 1

    return hits


def count_legacy_bang_calls(source: str) -> int:
    """Count pre-1.0 `f!(...)` error/macro bang calls in MoonBit source code."""
    return len(_scan_legacy_bang_positions(source))


def migrate_assertion_macros_python(source: str) -> tuple[str, bool, list[str]]:
    """Pure-Python fallback equivalent of `mbt_core/mutator.migrate_legacy_assertions`:
    strips `!` ONLY from known assertion macros (`assert_eq!`, `inspect!`, etc.) and leaves
    general `f!(...)` error calls untouched so they fail post-migration verification.
    """
    text = _normalize_lf(source)
    hits = [
        (b_start, b_end, name)
        for b_start, b_end, name in _scan_legacy_bang_positions(text)
        if name in _LEGACY_ASSERTION_MACROS
    ]
    if not hits:
        return text, False, []

    parts: list[str] = []
    macros: list[str] = []
    cursor = 0
    for b_start, b_end, name in hits:
        parts.append(text[cursor:b_start])
        cursor = b_end
        macros.append(name)
    parts.append(text[cursor:])
    return "".join(parts), True, macros


def inspect_config_security_python(filename: str, content: str) -> list[str]:
    """Pure-Python static hook scanner matching `mbt_core/config_guard` rules."""
    return inspect_config_security(filename, content)


def migrate_moon_pkg_json_text(json_text: str) -> str:
    """Convert legacy `moon.pkg.json` (including JSONC) into valid MoonBit 1.0 `moon.pkg` syntax."""
    return _shared_migrate_moon_pkg_json_text(json_text)


def _copy_clean_module_tree(src_dir: Path, dst_dir: Path) -> None:
    import os

    src_root = src_dir.resolve()
    dst_root = dst_dir.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    for fpath in iter_project_files(src_root):
        rel = fpath.resolve().relative_to(src_root)
        target = dst_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = fpath.read_bytes()
        if b"\x00" not in raw[:4096] and (
            fpath.suffix.lower() in (".mbt", ".mbti", ".md", ".json", ".toml", ".yaml", ".yml")
            or fpath.name in ("moon.mod", "moon.pkg")
        ):
            write_text_lf_nobom(target, read_text_bom_safe(fpath))
        else:
            shutil.copy2(fpath, target)

    # Preserve pre-materialized `.mooncakes/` dependency sources for `moon check --frozen`
    # while keeping `.mooncakes/` strictly excluded from `_collect_normalized_module_files`.
    mc_src = src_root / ".mooncakes"
    if mc_src.is_dir() and not mc_src.is_symlink():
        mc_dst = dst_root / ".mooncakes"
        skip_sub = {".git", ".hg", ".svn", "_build", "target", "node_modules", "__pycache__"}
        for dirpath, dirnames, filenames in os.walk(mc_src, followlinks=False):
            dirnames[:] = [d for d in dirnames if d not in skip_sub]
            cur_p = Path(dirpath)
            for fn in filenames:
                fp = cur_p / fn
                if fp.is_symlink():
                    continue
                rel_mc = fp.resolve().relative_to(mc_src.resolve())
                out_mc = mc_dst / rel_mc
                out_mc.parent.mkdir(parents=True, exist_ok=True)
                raw_mc = fp.read_bytes()
                if b"\x00" not in raw_mc[:4096] and (
                    fp.suffix.lower() in (".mbt", ".mbti", ".json")
                    or fp.name in ("moon.mod", "moon.pkg")
                ):
                    write_text_lf_nobom(out_mc, read_text_bom_safe(fp))
                else:
                    shutil.copy2(fp, out_mc)


def _collect_normalized_module_files(mod_dir: Path) -> dict[str, str]:
    root = mod_dir.resolve()
    out: dict[str, str] = {}
    for fpath in iter_project_files(
        root,
        suffixes=(".mbt", ".mbti"),
        filenames=("moon.mod", "moon.pkg", "moon.mod.json", "moon.pkg.json"),
    ):
        rel = fpath.resolve().relative_to(root).as_posix()
        out[rel] = read_text_bom_safe(fpath)
    return out


def _try_run_moon_fmt(mod_dir: Path, runner: Any | None = None) -> None:
    if runner is not None and hasattr(runner, "format_module") and callable(runner.format_module):
        runner.format_module(mod_dir)
        return
    moon_bin = getattr(runner, "moon_bin", None)
    if moon_bin is None:
        try:
            moon_bin, _ = find_moon_binaries()
        except FileNotFoundError:
            return
    if moon_bin is not None and Path(moon_bin).exists():
        run_bounded_subprocess(
            [str(moon_bin), "-C", str(mod_dir.resolve()), "fmt"],
            timeout_sec=30.0,
            scrub_sensitive_env=True,
        )


def _verify_zero_legacy_in_dir(
    mod_dir: Path,
    bridge: MbtCoreBridge | None = None,
) -> tuple[bool, str]:
    """Assert 0 `moon.mod.json` / `moon.pkg.json` configs and 0 `legacy_bang_call` (`f!(...)`)
    across all `.mbt` files in `mod_dir`.
    """
    if (mod_dir / "moon.mod.json").exists():
        return False, "residual_moon_mod_json"
    if list(iter_project_files(mod_dir, filenames=("moon.pkg.json",))):
        return False, "residual_moon_pkg_json"
    if not (mod_dir / "moon.mod").is_file():
        return False, "missing_moon_mod"

    mbt_files = list(iter_project_files(mod_dir, suffixes=(".mbt",)))
    batch_reqs: list[dict[str, Any]] = []
    for fp in mbt_files:
        rel = fp.resolve().relative_to(mod_dir.resolve()).as_posix()
        src = read_text_bom_safe(fp)
        if count_legacy_bang_calls(src) > 0:
            return False, f"residual_legacy_bang_call:{rel}"
        if bridge is not None:
            batch_reqs.append({"id": rel, "op": "analyze_source", "filename": rel, "content": src})

    if bridge is not None and batch_reqs:
        for resp in bridge.execute_batch(batch_reqs):
            if not resp.get("ok"):
                return False, f"ast_analyze_failed:{resp.get('id')}"
            res = resp["result"]
            if int(res.get("feature_counts", {}).get("legacy_bang_call", 0)) > 0:
                return False, f"residual_legacy_bang_call:{resp.get('id')}"
            if bool(res.get("has_parse_error", False)):
                return False, f"parse_error:{resp.get('id')}"

    return True, ""


def _mount_offline_deps_for_cpt_workspace(
    work_dir: Path,
    *,
    cache_dir: Path | None,
    allowed_deps: frozenset[str] | Iterable[str] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Resolve and read-only mount audited offline `.mooncakes/` deps into `work_dir`.

    Returns `(mounted, quarantine_reasons)`. Never mutates `cache_dir` and rejects any
    mounted dependency whose `moon.mod(.json)` or `moon.pkg(.json)` contains dangerous hooks.
    """
    if cache_dir is None:
        return False, ()
    mod_path = work_dir / "moon.mod"
    if not mod_path.is_file():
        mod_path = work_dir / "moon.mod.json"
    if not mod_path.is_file():
        return False, ()

    mod_text = read_text_bom_safe(mod_path)
    plan = resolve_offline_mooncakes_deps(
        mod_text,
        cache_dir=cache_dir,
        allowed_deps=allowed_deps,
    )
    if not plan.ok or not plan.mounts:
        return False, ()

    dep_dangers: list[str] = []
    for mount in plan.mounts:
        dep_root = mount.source_dir.resolve()
        for cfg_fp in iter_project_files(
            dep_root,
            filenames=("moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json"),
        ):
            rel_cfg = f".mooncakes/{mount.module_name}/{cfg_fp.resolve().relative_to(dep_root).as_posix()}"
            dep_dangers.extend(
                inspect_config_security_python(rel_cfg, read_text_bom_safe(cfg_fp))
            )
    if dep_dangers:
        return False, tuple(dep_dangers)

    sync_worker_mooncakes_mount(work_dir, plan)
    return True, ()


def classify_and_normalize_module(
    module_dir: Path,
    *,
    runner: Any | None = None,
    migrator: SafeSyntaxMigrator | None = None,
    bridge: MbtCoreBridge | None = None,
    in_place: bool = False,
    check_timeout_sec: float | None = None,
    mooncakes_cache_dir: Path | None = None,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
) -> ModuleClassificationResult:
    """Execute the Two-Tier MoonBit 1.0 Compiler Gate on `module_dir`:
    - Static pre-build hook security quarantine before invoking any subprocess.
    - Tier 1 (`tier1_verified`): native `moon.mod` + 0 legacy `f!(...)` + passes
      `moon check --frozen --deny-warn` + formatted with `moon fmt`.
    - Tier 2 (`tier2_migrated`): upgrades `moon.mod.json` -> `moon.mod` (and
      `moon.pkg.json` -> `moon.pkg`), migrates legacy assertion macros (`assert_eq!`, etc.),
      runs `moon fmt`, passes `moon check --frozen`, and enforces 0 residual `f!(...)`
      and 0 `moon.mod.json`.
    """
    src_resolved = module_dir.resolve()
    temp_ctx = None if in_place else tempfile.TemporaryDirectory(prefix="mbcorpus_cpt_mod_")
    work_dir: Path | None = None
    mounted_offline_deps = False
    try:
        work_dir = src_resolved if temp_ctx is None else (Path(temp_ctx.name) / "mod")
        if temp_ctx is not None:
            _copy_clean_module_tree(src_resolved, work_dir)

        active_bridge = bridge or getattr(runner, "bridge", None)
        active_runner = runner
        if active_runner is None:
            eff_timeout = (
                float(check_timeout_sec)
                if check_timeout_sec is not None
                else DEFAULT_CPT_CHECK_TIMEOUT_SEC
            )
            active_runner = ModuleWorkspaceRunner(
                bridge=active_bridge,
                timeout_sec=eff_timeout,
            )

        # Gate 0: Static pre-build hook security inspection (pure-Python + runner inspection)
        static_dangers: list[str] = []
        for cfg_fp in iter_project_files(
            work_dir,
            filenames=("moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json"),
        ):
            rel_cfg = cfg_fp.resolve().relative_to(work_dir.resolve()).as_posix()
            static_dangers.extend(
                inspect_config_security_python(rel_cfg, read_text_bom_safe(cfg_fp))
            )
        mc_work = work_dir / ".mooncakes"
        if mc_work.is_dir():
            for mc_cfg_fp in mc_work.rglob("*"):
                if mc_cfg_fp.is_file() and mc_cfg_fp.name in (
                    "moon.mod",
                    "moon.mod.json",
                    "moon.pkg",
                    "moon.pkg.json",
                ):
                    rel_mc_cfg = mc_cfg_fp.resolve().relative_to(work_dir.resolve()).as_posix()
                    static_dangers.extend(
                        inspect_config_security_python(rel_mc_cfg, read_text_bom_safe(mc_cfg_fp))
                    )

        if static_dangers:
            return ModuleClassificationResult(
                accepted=False,
                quality_tier="rejected",
                rejection_reason="quarantined_build_script",
                quarantine_reasons=tuple(static_dangers),
            )

        if not (work_dir / "moon.mod").is_file() and not (work_dir / "moon.mod.json").is_file():
            return ModuleClassificationResult(
                accepted=False,
                quality_tier="rejected",
                rejection_reason="missing_moon_mod",
            )

        has_legacy_mod_json = (work_dir / "moon.mod.json").is_file()
        legacy_pkg_jsons = list(iter_project_files(work_dir, filenames=("moon.pkg.json",)))
        initial_bangs = sum(
            count_legacy_bang_calls(read_text_bom_safe(fp))
            for fp in iter_project_files(work_dir, suffixes=(".mbt",))
        )

        # Tier 1 attempt: strictly native 1.0 configs + 0 legacy `!` + `--deny-warn`
        if not has_legacy_mod_json and not legacy_pkg_jsons and initial_bangs == 0:
            if mooncakes_cache_dir is not None:
                mounted_offline_deps, dep_dangers = _mount_offline_deps_for_cpt_workspace(
                    work_dir,
                    cache_dir=mooncakes_cache_dir,
                    allowed_deps=allowed_external_deps,
                )
                if dep_dangers:
                    return ModuleClassificationResult(
                        accepted=False,
                        quality_tier="rejected",
                        rejection_reason="quarantined_build_script",
                        quarantine_reasons=dep_dangers,
                    )
            try:
                t1_res = active_runner.check_module(work_dir, deny_warn=True, frozen=True)
            finally:
                if mounted_offline_deps:
                    unmount_worker_mooncakes(work_dir)
                    mounted_offline_deps = False
            if t1_res.quarantined:
                return ModuleClassificationResult(
                    accepted=False,
                    quality_tier="rejected",
                    rejection_reason="quarantined_build_script",
                    quarantine_reasons=tuple(t1_res.quarantine_reasons),
                )
            if t1_res.passed:
                _try_run_moon_fmt(work_dir, active_runner)
                clean_ok, clean_err = _verify_zero_legacy_in_dir(work_dir, active_bridge)
                if clean_ok:
                    return ModuleClassificationResult(
                        accepted=True,
                        quality_tier="tier1_verified",
                        normalized_files=_collect_normalized_module_files(work_dir),
                    )
                return ModuleClassificationResult(
                    accepted=False,
                    quality_tier="rejected",
                    rejection_reason=clean_err,
                )

        # Tier 2 attempt: upgrade `moon.mod.json` / `moon.pkg.json` & legacy assertion macros
        upgraded_mod_json = False
        mod_json_path = work_dir / "moon.mod.json"
        if mod_json_path.is_file():
            try:
                converted_mod = SafeSyntaxMigrator.migrate_moon_mod_json_text(
                    read_text_bom_safe(mod_json_path)
                )
            except Exception as exc:
                return ModuleClassificationResult(
                    accepted=False,
                    quality_tier="rejected",
                    rejection_reason=f"invalid_moon_mod_json:{exc}",
                )
            if not (work_dir / "moon.mod").is_file():
                write_text_lf_nobom(work_dir / "moon.mod", converted_mod)
            mod_json_path.unlink()
            upgraded_mod_json = True

        if (work_dir / "moon.mod").is_file():
            raw_root_mod = read_text_bom_safe(work_dir / "moon.mod")
            sanitized_root_mod = SafeSyntaxMigrator.sanitize_moon_mod_text(raw_root_mod)
            if sanitized_root_mod != raw_root_mod:
                write_text_lf_nobom(work_dir / "moon.mod", sanitized_root_mod)

        upgraded_pkg_cnt = 0
        for pkg_json_fp in list(iter_project_files(work_dir, filenames=("moon.pkg.json",))):
            try:
                converted_pkg = migrate_moon_pkg_json_text(read_text_bom_safe(pkg_json_fp))
            except Exception as exc:
                return ModuleClassificationResult(
                    accepted=False,
                    quality_tier="rejected",
                    rejection_reason=f"invalid_moon_pkg_json:{exc}",
                )
            target_pkg = pkg_json_fp.parent / "moon.pkg"
            if not target_pkg.is_file():
                write_text_lf_nobom(target_pkg, converted_pkg)
            pkg_json_fp.unlink()
            upgraded_pkg_cnt += 1

        # Also upgrade legacy `.json` manifests inside `.mooncakes/` so `moonc v1.0.0-rc1` can load deps.
        # NEVER mutate read-only mounted offline cache directories (`mounted_offline_deps=True`).
        if not mounted_offline_deps and (work_dir / ".mooncakes").is_dir():
            for mc_fp in list((work_dir / ".mooncakes").rglob("moon.mod.json")):
                if mc_fp.is_file():
                    try:
                        mc_mod_txt = SafeSyntaxMigrator.migrate_moon_mod_json_text(read_text_bom_safe(mc_fp))
                        if not (mc_fp.parent / "moon.mod").is_file():
                            write_text_lf_nobom(mc_fp.parent / "moon.mod", mc_mod_txt)
                        mc_fp.unlink()
                    except Exception:
                        pass
            for mc_fp in list((work_dir / ".mooncakes").rglob("moon.mod")):
                if mc_fp.is_file():
                    raw_m = read_text_bom_safe(mc_fp)
                    san_m = SafeSyntaxMigrator.sanitize_moon_mod_text(raw_m)
                    if san_m != raw_m:
                        write_text_lf_nobom(mc_fp, san_m)
            for mc_pkg_fp in list((work_dir / ".mooncakes").rglob("moon.pkg.json")):
                if mc_pkg_fp.is_file():
                    try:
                        mc_pkg_txt = migrate_moon_pkg_json_text(read_text_bom_safe(mc_pkg_fp))
                        if not (mc_pkg_fp.parent / "moon.pkg").is_file():
                            write_text_lf_nobom(mc_pkg_fp.parent / "moon.pkg", mc_pkg_txt)
                        mc_pkg_fp.unlink()
                    except Exception:
                        pass

        active_migrator = migrator
        if active_migrator is None and active_bridge is not None:
            active_migrator = SafeSyntaxMigrator(bridge=active_bridge)

        replaced_macros: list[str] = []
        pre_upgrade_mbt_sources: dict[Path, str] = {}
        any_derive_show_upgraded = False
        any_constructors_upgraded = False

        for mbt_fp in iter_project_files(work_dir, suffixes=(".mbt",)):
            raw_src = read_text_bom_safe(mbt_fp)
            pre_upgrade_mbt_sources[mbt_fp] = raw_src
            if active_migrator is not None:
                mig_src, changed, macs, up_res = active_migrator.migrate_source_text_with_report(
                    raw_src,
                    upgrade_derive_show=True,
                    upgrade_constructors=True,
                )
            else:
                after_macs, changed_m, macs = migrate_assertion_macros_python(raw_src)
                up_res = upgrade_mbt_source_with_report(
                    after_macs,
                    upgrade_derive_show=True,
                    upgrade_legacy_assertions=False,
                    upgrade_constructors=True,
                )
                mig_src = up_res.upgraded_source
                changed = bool(changed_m or up_res.changed)
            if up_res.upgraded_derive_show:
                any_derive_show_upgraded = True
            if up_res.upgraded_constructors:
                any_constructors_upgraded = True
            if changed:
                write_text_lf_nobom(mbt_fp, mig_src)
                replaced_macros.extend(macs)

        _try_run_moon_fmt(work_dir, active_runner)

        clean_ok, clean_err = _verify_zero_legacy_in_dir(work_dir, active_bridge)
        if not clean_ok:
            return ModuleClassificationResult(
                accepted=False,
                quality_tier="rejected",
                rejection_reason=clean_err,
                upgraded_moon_mod_json=upgraded_mod_json,
                upgraded_moon_pkg_json_count=upgraded_pkg_cnt,
                replaced_macros=tuple(replaced_macros),
            )

        if mooncakes_cache_dir is not None:
            mounted_offline_deps, dep_dangers = _mount_offline_deps_for_cpt_workspace(
                work_dir,
                cache_dir=mooncakes_cache_dir,
                allowed_deps=allowed_external_deps,
            )
            if dep_dangers:
                return ModuleClassificationResult(
                    accepted=False,
                    quality_tier="rejected",
                    rejection_reason="quarantined_build_script",
                    quarantine_reasons=dep_dangers,
                )

        def _reapply_tier2_mbt_sources(
            *,
            upgrade_derive_show: bool,
            upgrade_constructors: bool,
        ) -> bool:
            for mbt_fp, orig_src in pre_upgrade_mbt_sources.items():
                if active_migrator is not None:
                    mig_fb, _, _ = active_migrator.migrate_source_text(
                        orig_src,
                        upgrade_derive_show=upgrade_derive_show,
                        upgrade_constructors=upgrade_constructors,
                    )
                else:
                    after_macs, _, _ = migrate_assertion_macros_python(orig_src)
                    mig_fb = upgrade_mbt_source_with_report(
                        after_macs,
                        upgrade_derive_show=upgrade_derive_show,
                        upgrade_legacy_assertions=False,
                        upgrade_constructors=upgrade_constructors,
                    ).upgraded_source
                write_text_lf_nobom(mbt_fp, mig_fb)
            _try_run_moon_fmt(work_dir, active_runner)
            fb_clean_ok, _ = _verify_zero_legacy_in_dir(work_dir, active_bridge)
            return fb_clean_ok

        try:
            t2_res = active_runner.check_module(work_dir, deny_warn=False, frozen=True)
            # Fallback 1: If upgrading `derive(Show)` -> `derive(Debug)` broke a `Show` consumer
            # (e.g., `inspect(x)` / `"\{x}"` / `Show::to_string`), retry preserving `Show`
            # while still keeping trailing-derive and deprecated constructor upgrades.
            if (
                not t2_res.passed
                and not t2_res.quarantined
                and any_derive_show_upgraded
                and _reapply_tier2_mbt_sources(
                    upgrade_derive_show=False,
                    upgrade_constructors=True,
                )
            ):
                t2_res = active_runner.check_module(work_dir, deny_warn=False, frozen=True)
            # Fallback 2a: If constructor rewrites collided with a cross-file user-defined type
            # (e.g. `struct Set` in `set.mbt` + `Set::new()` in `lib.mbt`), retry without
            # constructor rewrites while keeping `derive(Show)` -> `derive(Debug)` so modules
            # without `Show` consumers retain `#derive(Debug, ...)`.
            if not t2_res.passed and not t2_res.quarantined and any_constructors_upgraded:
                if _reapply_tier2_mbt_sources(
                    upgrade_derive_show=True,
                    upgrade_constructors=False,
                ):
                    t2_res = active_runner.check_module(work_dir, deny_warn=False, frozen=True)
                # Fallback 2b: Only if Fallback 2a still fails and the initial pass upgraded
                # `Show` -> `Debug`, also revert `Show -> Debug` (both a cross-file constructor
                # collision AND a `Show` consumer are present).
                if (
                    not t2_res.passed
                    and not t2_res.quarantined
                    and any_derive_show_upgraded
                    and _reapply_tier2_mbt_sources(
                        upgrade_derive_show=False,
                        upgrade_constructors=False,
                    )
                ):
                    t2_res = active_runner.check_module(work_dir, deny_warn=False, frozen=True)
        finally:
            if mounted_offline_deps:
                unmount_worker_mooncakes(work_dir)
                mounted_offline_deps = False
        if t2_res.quarantined:
            return ModuleClassificationResult(
                accepted=False,
                quality_tier="rejected",
                rejection_reason="quarantined_build_script",
                quarantine_reasons=tuple(t2_res.quarantine_reasons),
            )
        if not t2_res.passed:
            return ModuleClassificationResult(
                accepted=False,
                quality_tier="rejected",
                rejection_reason="compiler_check_failed",
                upgraded_moon_mod_json=upgraded_mod_json,
                upgraded_moon_pkg_json_count=upgraded_pkg_cnt,
                replaced_macros=tuple(replaced_macros),
            )

        return ModuleClassificationResult(
            accepted=True,
            quality_tier="tier2_migrated",
            normalized_files=_collect_normalized_module_files(work_dir),
            upgraded_moon_mod_json=upgraded_mod_json,
            upgraded_moon_pkg_json_count=upgraded_pkg_cnt,
            replaced_macros=tuple(replaced_macros),
        )
    finally:
        if mounted_offline_deps and work_dir is not None:
            unmount_worker_mooncakes(work_dir)
        if temp_ctx is not None:
            temp_ctx.cleanup()


def parse_moon_mod_name(mod_content: str, bridge: MbtCoreBridge | None = None) -> str:
    """Extract `name` (e.g. `username/my_mod`) from `moon.mod` content."""
    norm = _normalize_lf(mod_content)
    if bridge is not None:
        try:
            rep = bridge.inspect_mod("moon.mod", norm)
            if rep.get("name"):
                return str(rep["name"]).strip().strip("/")
        except Exception:
            pass
    m = _MOD_NAME_RE.search(norm)
    return m.group(1).strip().strip("/") if m else ""


def parse_moon_pkg_imports(pkg_content: str, bridge: MbtCoreBridge | None = None) -> list[str]:
    """Extract normal `imports` list from `moon.pkg` content."""
    norm = _normalize_lf(pkg_content)
    if bridge is not None:
        try:
            rep = bridge.inspect_pkg("moon.pkg", norm)
            return [str(x).strip() for x in rep.get("imports", []) if str(x).strip()]
        except Exception:
            pass

    # Strip `//` and `/* */` comments outside string literals before matching `import { ... }` blocks
    uncommented = strip_comments_outside_strings(norm)
    imports: list[str] = []
    for m_blk in _IMPORT_BLOCK_RE.finditer(uncommented):
        prefix_kind = (m_blk.group("prefix_kind") or "").strip().strip('"')
        suffix_kind = (m_blk.group("suffix_kind") or "").strip().strip('"')
        if prefix_kind in ("test", "wbtest") or suffix_kind in ("test", "wbtest"):
            continue
        for m_str in _QUOTED_STR_RE.finditer(m_blk.group("body")):
            imp = m_str.group(1).strip().strip("/")
            if imp:
                imports.append(imp)
    return imports


def topological_sort_packages(
    module_name: str,
    pkg_to_imports: Mapping[str, Sequence[str]],
) -> list[str]:
    """Topologically sort intra-module packages via Kahn's algorithm so foundational internal
    packages appear BEFORE downstream consumer packages, using lexical tie-breaking and a
    deterministic cycle-safe fallback.

    `pkg_to_imports` maps `pkg_rel_dir` (`""` for root package, `"sub/pkg"` for subpackages)
    to its imported package paths (e.g. `["username/mod/sub/dep", "moonbitlang/core/json"]`).
    """
    all_pkgs = sorted(set(pkg_to_imports.keys()))
    if len(all_pkgs) <= 1:
        return all_pkgs

    mod_clean = module_name.strip().strip("/")
    full_path_to_rel: dict[str, str] = {}
    for rel_dir in all_pkgs:
        if mod_clean:
            full = mod_clean if rel_dir == "" else f"{mod_clean}/{rel_dir}"
            full_path_to_rel[full] = rel_dir
        if rel_dir:
            full_path_to_rel.setdefault(rel_dir, rel_dir)

    dependents: dict[str, set[str]] = {p: set() for p in all_pkgs}
    in_degree: dict[str, int] = {p: 0 for p in all_pkgs}

    for pkg_rel in all_pkgs:
        for raw_imp in pkg_to_imports.get(pkg_rel, ()):
            imp_clean = raw_imp.strip().split("@", 1)[0].strip("/")
            dep_rel = full_path_to_rel.get(imp_clean)
            if dep_rel is None or dep_rel == pkg_rel:
                continue
            if pkg_rel not in dependents[dep_rel]:
                dependents[dep_rel].add(pkg_rel)
                in_degree[pkg_rel] += 1

    heap: list[str] = [p for p in all_pkgs if in_degree[p] == 0]
    heapq.heapify(heap)

    ordered: list[str] = []
    visited: set[str] = set()

    while len(ordered) < len(all_pkgs):
        if heap:
            cur = heapq.heappop(heap)
            if cur in visited:
                continue
        else:
            # Cycle-safe deterministic fallback: choose unvisited package with smallest
            # `(remaining_in_degree, pkg_rel_dir)`.
            remaining = [p for p in all_pkgs if p not in visited]
            cur = min(remaining, key=lambda p: (in_degree[p], p))

        visited.add(cur)
        ordered.append(cur)
        for nxt in sorted(dependents[cur]):
            if nxt in visited:
                continue
            in_degree[nxt] = max(0, in_degree[nxt] - 1)
            if in_degree[nxt] == 0:
                heapq.heappush(heap, nxt)

    return ordered


def prune_mbti_content(mbti_text: str) -> str:
    """Strip `// Generated using ...` boilerplate and empty `moon info` sections
    (`// Values`, `// Errors`, `// Types and methods`, `// Type aliases`, `// Traits`)
    from a `pkg.generated.mbti` file. Returns `""` if no public declarations remain.
    """
    norm = _normalize_lf(mbti_text)
    if not norm.strip():
        return ""

    lines = norm.splitlines()
    filtered_lines = [
        ln for ln in lines if not ln.strip().startswith("// Generated using ")
    ]

    has_standard_sections = any(_MBTI_SECTION_HEADER_RE.match(ln.strip()) for ln in filtered_lines)
    if not has_standard_sections:
        non_comment = [
            ln
            for ln in filtered_lines
            if ln.strip()
            and not ln.strip().startswith("//")
            and not ln.strip().startswith("package ")
        ]
        if not non_comment:
            return ""
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(filtered_lines).strip())
        return cleaned + "\n"

    preamble: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    cur_header: str | None = None
    cur_body: list[str] = []

    for ln in filtered_lines:
        if _MBTI_SECTION_HEADER_RE.match(ln.strip()):
            if cur_header is not None:
                sections.append((cur_header, cur_body))
            cur_header = ln.strip()
            cur_body = []
        elif cur_header is None:
            preamble.append(ln)
        else:
            cur_body.append(ln)

    if cur_header is not None:
        sections.append((cur_header, cur_body))

    kept_sections: list[str] = []
    for hdr, body in sections:
        meaningful = [b for b in body if b.strip() and not b.strip().startswith("//")]
        if not meaningful:
            continue
        while body and not body[0].strip():
            body.pop(0)
        while body and not body[-1].strip():
            body.pop()
        kept_sections.append(hdr + "\n" + "\n".join(body))

    if not kept_sections:
        return ""

    while preamble and not preamble[0].strip():
        preamble.pop(0)
    while preamble and not preamble[-1].strip():
        preamble.pop()

    out_blocks: list[str] = []
    if preamble:
        out_blocks.append("\n".join(preamble))
    out_blocks.extend(kept_sections)
    return re.sub(r"\n{3,}", "\n\n", "\n\n".join(out_blocks)) + "\n"


def _build_char_to_utf8_byte_offsets(text: str) -> list[int]:
    offsets = [0] * (len(text) + 1)
    acc = 0
    for idx, ch in enumerate(text):
        cp = ord(ch)
        if cp <= 0x7F:
            acc += 1
        elif cp <= 0x7FF:
            acc += 2
        elif cp <= 0xFFFF:
            acc += 3
        else:
            acc += 4
        offsets[idx + 1] = acc
    return offsets


def extract_fim_spans_python(source: str) -> list[dict[str, Any]]:
    """Pure-Python UTF-8 byte-offset FIM span extractor matching `mbt_core/ast_analyzer`
    span kinds (`fn_body`, `struct_decl`, `enum_decl`, `suberror_decl`, `type_decl`).
    """
    text = _normalize_lf(source)
    if not text:
        return []

    u8_offsets = _build_char_to_utf8_byte_offsets(text)
    total_bytes = u8_offsets[-1]
    n = len(text)
    spans: list[dict[str, Any]] = []
    cursor = 0

    for m_decl in _TOP_FIM_DECL_RE.finditer(text):
        if m_decl.start() < cursor:
            continue

        kw = m_decl.group("kw")
        decl_start_char = m_decl.start()
        while decl_start_char < n and text[decl_start_char] in " \t":
            decl_start_char += 1

        probe = m_decl.end()
        paren_depth = 0
        brack_depth = 0
        open_brace = -1
        line_end = n

        while probe < n:
            c = text[probe]
            if c == "/" and probe + 1 < n and text[probe + 1] == "/":
                nl = text.find("\n", probe + 2)
                if paren_depth == 0 and brack_depth == 0 and kw != "fn":
                    line_end = probe
                    break
                probe = n if nl == -1 else nl + 1
                continue
            if c == '"':
                _, probe = _skip_string_literal(text, probe)
                continue
            if c == "'":
                probe = _skip_char_literal(text, probe)
                continue
            if c == "(":
                paren_depth += 1
            elif c == ")" and paren_depth > 0:
                paren_depth -= 1
            elif c == "[":
                brack_depth += 1
            elif c == "]" and brack_depth > 0:
                brack_depth -= 1
            elif paren_depth == 0 and brack_depth == 0:
                if c == "{":
                    open_brace = probe
                    break
                if kw == "fn" and c == "=" and probe + 1 < n and text[probe + 1] not in ("=", ">"):
                    break
                if kw != "fn" and c == "\n":
                    # Check if `{` opens on the very next non-whitespace token for multiline type headers
                    nxt = probe + 1
                    while nxt < n and text[nxt] in " \t":
                        nxt += 1
                    if nxt < n and text[nxt] == "{":
                        open_brace = nxt
                    else:
                        line_end = probe
                    break
            probe += 1

        if kw == "fn":
            if open_brace == -1:
                continue
            close_brace = _find_matching_brace(text, open_brace)
            cursor = close_brace
            b0 = u8_offsets[open_brace]
            b1 = u8_offsets[close_brace]
            if 0 <= b0 < b1 <= total_bytes:
                spans.append({"kind": "fn_body", "start_byte": b0, "end_byte": b1})
        else:
            if open_brace != -1:
                decl_end_char = _find_matching_brace(text, open_brace)
            else:
                decl_end_char = min(n, line_end)
                while decl_end_char > decl_start_char and text[decl_end_char - 1] in " \t\r\n":
                    decl_end_char -= 1
            cursor = max(cursor, decl_end_char)
            b0 = u8_offsets[decl_start_char]
            b1 = u8_offsets[decl_end_char]
            if 0 <= b0 < b1 <= total_bytes:
                spans.append({"kind": f"{kw}_decl", "start_byte": b0, "end_byte": b1})

    return spans


def validate_fim_spans_utf8(text: str, fim_spans: Sequence[Mapping[str, Any]]) -> None:
    """Assert `0 <= start_byte < end_byte <= len(text.encode('utf-8'))` and valid UTF-8
    decoding on every FIM span.
    """
    raw_bytes = text.encode("utf-8")
    total_len = len(raw_bytes)
    for idx, sp in enumerate(fim_spans):
        kind = str(sp.get("kind") or "")
        if not kind:
            raise ValueError(f"FIM span #{idx} missing 'kind'")
        s_b = int(sp["start_byte"])
        e_b = int(sp["end_byte"])
        if not (0 <= s_b < e_b <= total_len):
            raise ValueError(
                f"FIM span #{idx} ({kind}) out of bounds: [{s_b}, {e_b}) vs total_bytes={total_len}"
            )
        try:
            raw_bytes[s_b:e_b].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"FIM span #{idx} ({kind}) [{s_b}, {e_b}) splits a multi-byte UTF-8 codepoint"
            ) from exc


def split_mbt_at_block_boundaries(
    rel_path: str,
    content: str,
    *,
    max_pack_bytes: int,
    max_pack_tokens: int,
    tokenizer: Any | None = None,
) -> list[tuple[str, str, str]]:
    """Split a single oversized `.mbt` file cleanly ONLY at `///|` top-level block boundaries.

    Returns a list of `(header_label, unit_key, slice_content)` tuples whose block ranges
    partition the file with zero overlap.
    """
    norm = _normalize_lf(content)
    if not norm.endswith("\n"):
        norm += "\n"

    lines = norm.splitlines(keepends=True)
    blocks: list[str] = []
    cur: list[str] = []
    for idx, ln in enumerate(lines):
        if idx > 0 and ln.lstrip(" \t").startswith("///|"):
            blocks.append("".join(cur))
            cur = [ln]
        else:
            cur.append(ln)
    if cur:
        blocks.append("".join(cur))

    if len(blocks) <= 1:
        return [(rel_path, rel_path, norm)]

    chunks: list[tuple[int, int, str]] = []
    chunk_start_blk = 1
    chunk_buf: list[str] = []
    chunk_bytes = 0
    chunk_tokens = 0

    header_overhead_bytes = len(f"// === File: {rel_path} [blocks 1-9999] ===\n".encode("utf-8"))
    header_overhead_tokens = 14

    for b_idx_zero, blk_text in enumerate(blocks):
        b_num = b_idx_zero + 1
        blk_b = len(blk_text.encode("utf-8"))
        blk_t = count_cpt_tokens(blk_text, tokenizer)

        would_exceed_bytes = (
            bool(chunk_buf)
            and (chunk_bytes + blk_b + header_overhead_bytes > max_pack_bytes)
        )
        would_exceed_tokens = (
            bool(chunk_buf)
            and (chunk_tokens + blk_t + header_overhead_tokens > max_pack_tokens)
        )

        if would_exceed_bytes or would_exceed_tokens:
            joined = "".join(chunk_buf)
            if not joined.endswith("\n"):
                joined += "\n"
            chunks.append((chunk_start_blk, b_num - 1, joined))
            chunk_start_blk = b_num
            chunk_buf = [blk_text]
            chunk_bytes = blk_b
            chunk_tokens = blk_t
        else:
            chunk_buf.append(blk_text)
            chunk_bytes += blk_b
            chunk_tokens += blk_t

    if chunk_buf:
        joined = "".join(chunk_buf)
        if not joined.endswith("\n"):
            joined += "\n"
        chunks.append((chunk_start_blk, len(blocks), joined))

    if len(chunks) == 1:
        return [(rel_path, rel_path, chunks[0][2])]

    result: list[tuple[str, str, str]] = []
    for s_blk, e_blk, body in chunks:
        header_label = f"{rel_path} [blocks {s_blk}-{e_blk}]"
        unit_key = f"{rel_path}#blocks:{s_blk}-{e_blk}"
        result.append((header_label, unit_key, body))
    return result


@dataclass(frozen=True)
class _PackSegment:
    header_label: str
    unit_key: str
    rel_path: str
    content: str
    is_mbt: bool


def _deterministic_record_id(prefix: str, candidate_id: str, part_idx: int, total_parts: int) -> str:
    slug = re.sub(r"[^A-Za-z0-9._/-]+", "_", candidate_id.strip("/"))
    if total_parts <= 1:
        return f"{prefix}:{slug}"
    return f"{prefix}:{slug}#part{part_idx:03d}"


def _extract_local_fim_spans_batch(
    mbt_slices: Sequence[tuple[str, str]],
    bridge: MbtCoreBridge | None = None,
) -> list[list[dict[str, Any]]]:
    """Compute local UTF-8 `fim_spans` for each `(rel_path, mbt_content)` slice using
    `MbtCoreBridge.analyze_source` when available and `extract_fim_spans_python` fallback.
    """
    if not mbt_slices:
        return []

    if bridge is not None:
        try:
            reqs = [
                {"id": str(i), "op": "analyze_source", "filename": rel, "content": src}
                for i, (rel, src) in enumerate(mbt_slices)
            ]
            resps = bridge.execute_batch(reqs)
            by_idx: dict[int, list[dict[str, Any]]] = {}
            for r in resps:
                idx = int(r["id"])
                if r.get("ok"):
                    raw_spans = r["result"].get("fim_spans", [])
                    by_idx[idx] = [
                        {
                            "kind": str(sp["kind"]),
                            "start_byte": int(sp["start_byte"]),
                            "end_byte": int(sp["end_byte"]),
                        }
                        for sp in raw_spans
                        if int(sp["end_byte"]) > int(sp["start_byte"]) >= 0
                    ]
            if len(by_idx) == len(mbt_slices):
                return [by_idx[i] for i in range(len(mbt_slices))]
        except Exception:
            pass

    return [extract_fim_spans_python(src) for _, src in mbt_slices]


def assert_single_occurrence_across_records(records: Sequence[CptCorpusRecord]) -> None:
    """Hard-assert that every `(candidate_id, rel_path)` file unit appears at most ONCE
    across all CPT records, that block-split intervals of a single oversized file never
    overlap, and that no `.mbt` file from a `module_pack` is also emitted standalone.
    """
    seen_units: set[tuple[str, str]] = set()
    whole_files_by_cand: dict[str, set[str]] = defaultdict(set)
    block_ranges_by_file: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)

    for rec in records:
        cand_key = rec.id.split("#part", 1)[0]
        units = list(rec.packed_units)
        if not units and rec.doc_type == "module_pack":
            for m_hdr in _FILE_HEADER_PARSE_RE.finditer(rec.text):
                raw_label = m_hdr.group("path").strip()
                m_blk = re.match(r"^(?P<p>.+?) \[blocks (?P<a>\d+)-(?P<b>\d+)\]$", raw_label)
                if m_blk:
                    u_key = f"{m_blk.group('p')}#blocks:{m_blk.group('a')}-{m_blk.group('b')}"
                else:
                    u_key = raw_label
                units.append((cand_key, u_key))

        for cid, u_key in units:
            pair = (cid, u_key)
            if pair in seen_units:
                raise AssertionError(
                    f"Duplicate file unit {pair!r} emitted multiple times across CPT packs!"
                )
            seen_units.add(pair)

            if "#blocks:" in u_key:
                base_rel, rng = u_key.split("#blocks:", 1)
                if base_rel in whole_files_by_cand[cid]:
                    raise AssertionError(
                        f"File {(cid, base_rel)!r} emitted both whole and block-split!"
                    )
                s_str, e_str = rng.split("-", 1)
                s_i, e_i = int(s_str), int(e_str)
                for prev_s, prev_e in block_ranges_by_file[(cid, base_rel)]:
                    if not (e_i < prev_s or s_i > prev_e):
                        raise AssertionError(
                            f"Overlapping ///| block slices on {(cid, base_rel)!r}: "
                            f"[{s_i}, {e_i}] vs [{prev_s}, {prev_e}]"
                        )
                block_ranges_by_file[(cid, base_rel)].append((s_i, e_i))
            else:
                if (cid, u_key) in block_ranges_by_file:
                    raise AssertionError(
                        f"File {(cid, u_key)!r} emitted both block-split and whole!"
                    )
                whole_files_by_cand[cid].add(u_key)


def pack_verified_module(
    *,
    routed: RoutedCandidateRecord | Mapping[str, Any],
    files: Mapping[str, str] | Sequence[CandidateFileInput | tuple[str, str]],
    quality_tier: CptQualityTier,
    config: CptBuilderConfig | None = None,
    bridge: MbtCoreBridge | None = None,
    tokenizer: Any | None = None,
    allow_small_curated: bool = False,
) -> tuple[list[CptCorpusRecord], ModuleHeuristicAudit | None, str]:
    """Run Gate 2 heuristics, Kahn topological subpackage sorting, `.mbti` pruning,
    file/`///|` boundary packing, and UTF-8 `fim_spans` rebasing for a verified module.

    Returns `(records, heuristic_audit, rejection_reason)`.
    """
    cfg = config or CptBuilderConfig()
    target_cfg, row = validate_cpt_routing_gate(routed)
    if target_cfg != "cpt_permissive":
        raise ValueError(
            f"MoonBit code module_pack requires permissive routing ('cpt_permissive'), got {target_cfg!r}"
        )

    if isinstance(files, Mapping):
        file_map = {
            k.replace("\\", "/").lstrip("/"): _normalize_lf(v)
            for k, v in files.items()
        }
    else:
        file_map = {}
        for item in files:
            if isinstance(item, CandidateFileInput):
                file_map[item.rel_path.replace("\\", "/").lstrip("/")] = _normalize_lf(item.content)
            else:
                rk, rv = item
                file_map[str(rk).replace("\\", "/").lstrip("/")] = _normalize_lf(str(rv))

    # Enforce 0 legacy configs & 0 pre-build hooks & 0 `f!(...)` calls unconditionally
    if "moon.mod.json" in file_map:
        return [], None, "residual_moon_mod_json"
    if any(p.endswith("/moon.pkg.json") or p == "moon.pkg.json" for p in file_map):
        return [], None, "residual_moon_pkg_json"
    if "moon.mod" not in file_map:
        return [], None, "missing_moon_mod"

    for rel_p, txt in sorted(file_map.items()):
        fname = rel_p.rsplit("/", 1)[-1]
        if fname in ("moon.mod", "moon.pkg"):
            dangers = inspect_config_security_python(rel_p, txt)
            if dangers:
                return [], None, "quarantined_build_script"
        if rel_p.lower().endswith(".mbt") and count_legacy_bang_calls(txt) > 0:
            return [], None, f"residual_legacy_bang_call:{rel_p}"

    # Gate 2 file-level and module-level heuristics
    mod_audit = audit_module_heuristics(
        file_map,
        config=cfg.heuristics,
        allow_small_curated=allow_small_curated,
    )
    if not mod_audit.accepted:
        return [], mod_audit, mod_audit.reason

    cleaned_mbt_map: dict[str, str] = {
        fa.rel_path: fa.cleaned_content for fa in mod_audit.accepted_files
    }

    # Discover internal packages (`moon.pkg` directories + directories containing accepted `.mbt` files)
    pkg_dirs: set[str] = set()
    pkg_config_map: dict[str, str] = {}
    mbti_by_pkg: dict[str, list[tuple[str, str]]] = defaultdict(list)
    impl_by_pkg: dict[str, list[tuple[str, str]]] = defaultdict(list)
    test_by_pkg: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for rel_p, txt in sorted(file_map.items()):
        fname = rel_p.rsplit("/", 1)[-1]
        pkg_dir = "" if "/" not in rel_p else rel_p.rsplit("/", 1)[0]
        if fname == "moon.pkg":
            pkg_dirs.add(pkg_dir)
            pkg_config_map[pkg_dir] = txt
        elif fname.lower().endswith(".mbti"):
            pruned = prune_mbti_content(txt)
            if pruned:
                pkg_dirs.add(pkg_dir)
                mbti_by_pkg[pkg_dir].append((rel_p, pruned))

    for rel_p, cleaned_src in sorted(cleaned_mbt_map.items()):
        pkg_dir = "" if "/" not in rel_p else rel_p.rsplit("/", 1)[0]
        pkg_dirs.add(pkg_dir)
        body = cleaned_src if cleaned_src.endswith("\n") else (cleaned_src + "\n")
        if is_test_mbt_file(rel_p):
            test_by_pkg[pkg_dir].append((rel_p, body))
        else:
            impl_by_pkg[pkg_dir].append((rel_p, body))

    mod_content = file_map["moon.mod"].strip() + "\n"
    mod_name = parse_moon_mod_name(mod_content, bridge=bridge)

    pkg_imports: dict[str, list[str]] = {
        p_dir: parse_moon_pkg_imports(pkg_config_map.get(p_dir, ""), bridge=bridge)
        for p_dir in sorted(pkg_dirs)
    }
    ordered_pkgs = topological_sort_packages(mod_name, pkg_imports)

    raw_entries: list[tuple[str, str, bool]] = [("moon.mod", mod_content, False)]
    for p_dir in ordered_pkgs:
        has_pkg_code = bool(impl_by_pkg[p_dir] or test_by_pkg[p_dir] or mbti_by_pkg[p_dir])
        if not has_pkg_code:
            continue
        if p_dir in pkg_config_map:
            pkg_rel_file = "moon.pkg" if p_dir == "" else f"{p_dir}/moon.pkg"
            pkg_txt = pkg_config_map[p_dir].strip()
            pkg_rendered = (pkg_txt + "\n") if pkg_txt else "// package root\n"
            raw_entries.append((pkg_rel_file, pkg_rendered, False))
        for mbti_rel, mbti_txt in sorted(mbti_by_pkg[p_dir], key=lambda x: x[0]):
            raw_entries.append((mbti_rel, mbti_txt, False))
        for impl_rel, impl_txt in sorted(impl_by_pkg[p_dir], key=lambda x: x[0]):
            raw_entries.append((impl_rel, impl_txt, True))
        for tst_rel, tst_txt in sorted(test_by_pkg[p_dir], key=lambda x: x[0]):
            raw_entries.append((tst_rel, tst_txt, True))

    # Expand any individual oversized `.mbt` file at `///|` top-level block boundaries
    segments: list[_PackSegment] = []
    for rel_p, body, is_mbt in raw_entries:
        marker = f"// === File: {rel_p} ===\n"
        full_b = len((marker + body).encode("utf-8"))
        full_t = count_cpt_tokens(marker + body, tokenizer)
        if is_mbt and (full_b > cfg.max_pack_bytes or full_t > cfg.max_pack_tokens):
            for hdr_lbl, u_key, slice_body in split_mbt_at_block_boundaries(
                rel_p,
                body,
                max_pack_bytes=cfg.max_pack_bytes,
                max_pack_tokens=cfg.max_pack_tokens,
                tokenizer=tokenizer,
            ):
                segments.append(
                    _PackSegment(
                        header_label=hdr_lbl,
                        unit_key=u_key,
                        rel_path=rel_p,
                        content=slice_body,
                        is_mbt=True,
                    )
                )
        else:
            segments.append(
                _PackSegment(
                    header_label=rel_p,
                    unit_key=rel_p,
                    rel_path=rel_p,
                    content=body,
                    is_mbt=is_mbt,
                )
            )

    # Anti-dominance per-repository byte cap (`--max-repo-bytes`, default 2 MiB) applied cleanly
    # at file / `///|` segment boundaries while preserving topological ordering, `moon.mod`,
    # `.mbti` interface files, and `*_test.mbt` files within the budget (never downsampling tests
    # or filtering `pkg.generated.mbti`).
    if cfg.max_repo_bytes > 0:
        capped_segments: list[_PackSegment] = []
        repo_bytes_used = 0
        for seg in segments:
            rendered_seg = f"// === File: {seg.header_label} ===\n{seg.content}"
            sep_b = 1 if capped_segments else 0
            seg_b = len(rendered_seg.encode("utf-8"))
            if repo_bytes_used + sep_b + seg_b <= cfg.max_repo_bytes:
                capped_segments.append(seg)
                repo_bytes_used += sep_b + seg_b
                continue
            # If the remaining budget can fit at least one whole `///|` block of an `.mbt` file,
            # slice cleanly at `///|` block boundaries; otherwise stop adding further segments.
            remaining_b = cfg.max_repo_bytes - repo_bytes_used - sep_b
            if seg.is_mbt and remaining_b >= 256:
                marker_b = len(f"// === File: {seg.rel_path} [blocks 0-0] ===\n".encode("utf-8"))
                if remaining_b > marker_b + 32:
                    sub_slices = split_mbt_at_block_boundaries(
                        seg.rel_path,
                        seg.content,
                        max_pack_bytes=remaining_b,
                        max_pack_tokens=cfg.max_pack_tokens,
                        tokenizer=tokenizer,
                    )
                    if sub_slices:
                        first_hdr, first_ukey, first_body = sub_slices[0]
                        first_rendered = f"// === File: {first_hdr} ===\n{first_body}"
                        first_b = len(first_rendered.encode("utf-8"))
                        if repo_bytes_used + sep_b + first_b <= cfg.max_repo_bytes:
                            capped_segments.append(
                                _PackSegment(
                                    header_label=first_hdr,
                                    unit_key=first_ukey,
                                    rel_path=seg.rel_path,
                                    content=first_body,
                                    is_mbt=True,
                                )
                            )
                            repo_bytes_used += sep_b + first_b
            break
        if capped_segments:
            segments = capped_segments

    # Group segments into pack parts without ever splitting mid-block or repeating files
    pack_groups: list[list[_PackSegment]] = []
    cur_group: list[_PackSegment] = []
    cur_bytes = 0
    cur_tokens = 0

    for seg in segments:
        rendered_seg = f"// === File: {seg.header_label} ===\n{seg.content}"
        sep_bytes = 1 if cur_group else 0
        seg_bytes = len(rendered_seg.encode("utf-8"))
        seg_tokens = count_cpt_tokens(rendered_seg, tokenizer)

        if cur_group and (
            (cur_bytes + sep_bytes + seg_bytes > cfg.max_pack_bytes)
            or (cur_tokens + seg_tokens > cfg.max_pack_tokens)
        ):
            pack_groups.append(cur_group)
            cur_group = [seg]
            cur_bytes = seg_bytes
            cur_tokens = seg_tokens
        else:
            cur_group.append(seg)
            cur_bytes += sep_bytes + seg_bytes
            cur_tokens += seg_tokens

    if cur_group:
        pack_groups.append(cur_group)

    # Batch-compute local FIM spans across all `.mbt` segments
    all_mbt_pairs: list[tuple[str, str]] = []
    mbt_seg_index_map: dict[tuple[int, int], int] = {}
    for g_idx, grp in enumerate(pack_groups):
        for s_idx, seg in enumerate(grp):
            if seg.is_mbt:
                mbt_seg_index_map[(g_idx, s_idx)] = len(all_mbt_pairs)
                all_mbt_pairs.append((seg.rel_path, seg.content))

    local_spans_list = _extract_local_fim_spans_batch(all_mbt_pairs, bridge=bridge)

    cand_id = str(row.get("candidate_id") or row.get("module_or_repo") or "mod")
    cluster_id = str(row["repo_cluster_id"])
    source_repo = str(row.get("module_or_repo") or row.get("normalized_repo_url") or cand_id)
    source_ver = str(row.get("version_or_sha") or "")
    spdx = str(row["spdx_license"]).strip()
    total_parts = len(pack_groups)

    records: list[CptCorpusRecord] = []
    for part_idx, grp in enumerate(pack_groups):
        text_chunks: list[str] = []
        byte_cursor = 0
        rebased_spans: list[dict[str, Any]] = []
        packed_units: list[tuple[str, str]] = []

        for s_idx, seg in enumerate(grp):
            if text_chunks:
                text_chunks.append("\n")
                byte_cursor += 1

            hdr_str = f"// === File: {seg.header_label} ===\n"
            text_chunks.append(hdr_str)
            byte_cursor += len(hdr_str.encode("utf-8"))

            slice_start_byte = byte_cursor
            text_chunks.append(seg.content)
            slice_len_bytes = len(seg.content.encode("utf-8"))
            byte_cursor += slice_len_bytes
            packed_units.append((f"cpt_mod:{cand_id}", seg.unit_key))

            if seg.is_mbt:
                local_spans = local_spans_list[mbt_seg_index_map[(part_idx, s_idx)]]
                for sp in local_spans:
                    ls = int(sp["start_byte"])
                    le = int(sp["end_byte"])
                    if 0 <= ls < le <= slice_len_bytes:
                        rebased_spans.append(
                            {
                                "kind": str(sp["kind"]),
                                "start_byte": slice_start_byte + ls,
                                "end_byte": slice_start_byte + le,
                            }
                        )

        packed_text = "".join(text_chunks)
        packed_bytes = packed_text.encode("utf-8")
        assert byte_cursor == len(packed_bytes)
        validate_fim_spans_utf8(packed_text, rebased_spans)

        rec_id = _deterministic_record_id("cpt_mod", cand_id, part_idx, total_parts)
        tok_cnt = count_cpt_tokens(packed_text, tokenizer)
        digest = sha256_bytes(packed_bytes)

        records.append(
            CptCorpusRecord(
                id=rec_id,
                repo_cluster_id=cluster_id,
                assigned_stage="cpt",
                source_repo=source_repo,
                source_version_or_sha=source_ver,
                spdx_license=spdx,
                moonc_version=cfg.moonc_version,
                quality_tier=quality_tier,
                sha256=digest,
                text=packed_text,
                doc_type="module_pack",
                fim_spans=tuple(rebased_spans),
                token_count=tok_cnt,
                packed_units=tuple(packed_units),
            )
        )

    assert_single_occurrence_across_records(records)
    return records, mod_audit, ""


def _validate_markdown_code_fences_zero_legacy(
    markdown_text: str,
    bridge: MbtCoreBridge | None = None,
    *,
    max_single_line_chars: int = 1000,
    max_snapshot_literal_bytes: int = 1024,
) -> tuple[bool, str]:
    """Verify 0 `legacy_bang_call` (`f!(...)`), 0 unindented `#deprecated` blocks,
    0 oversized code lines, and 0 oversized snapshot literals across MoonBit fences.
    """
    fences = extract_moonbit_fences(markdown_text)
    if not fences:
        return True, ""

    unindented_dep_re = re.compile(r"^(?:#deprecated\b|@alert[ \t]+deprecated\b)")
    batch_reqs: list[dict[str, Any]] = []
    for idx, (_start_ln, info_str, code) in enumerate(fences):
        for ln in code.splitlines():
            if len(ln) > max_single_line_chars:
                return False, f"oversized_fence_code_line:{idx}"
        info_tokens = {t.lower() for t in info_str.split()[1:]}
        if "nocheck" in info_tokens or "no-check" in info_tokens:
            continue
        if count_legacy_bang_calls(code) > 0:
            return False, f"legacy_bang_call_in_fence:{idx}"
        if any(unindented_dep_re.match(ln) for ln in code.splitlines()):
            return False, f"unindented_deprecated_attr_in_fence:{idx}"
        snap_sizes = _extract_snapshot_literals_in_test_body(code)
        if any(sz > max_snapshot_literal_bytes for sz in snap_sizes):
            return False, f"oversized_snapshot_literal_in_fence:{idx}"
        if bridge is not None and code.strip():
            batch_reqs.append(
                {
                    "id": str(idx),
                    "op": "analyze_source",
                    "filename": f"fence_{idx}.mbt",
                    "content": code,
                }
            )

    if bridge is not None and batch_reqs:
        for resp in bridge.execute_batch(batch_reqs):
            if not resp.get("ok"):
                return False, f"fence_ast_error:{resp.get('id')}"
            bangs = int(resp["result"].get("feature_counts", {}).get("legacy_bang_call", 0))
            if bangs > 0:
                return False, f"legacy_bang_call_in_fence:{resp.get('id')}"

    return True, ""


def build_markdown_cpt_record(
    *,
    routed: RoutedCandidateRecord | Mapping[str, Any],
    rel_path: str,
    markdown_text: str,
    doc_type: Literal["literate_mbt_md", "doc_markdown"] | None = None,
    quality_tier: CptQualityTier = "tier1_verified",
    config: CptBuilderConfig | None = None,
    bridge: MbtCoreBridge | None = None,
    tokenizer: Any | None = None,
) -> tuple[CptConfigName, CptCorpusRecord | None, str]:
    """Validate and construct a standalone `literate_mbt_md` or `doc_markdown` CPT record
    with `fim_spans = []` and 0 `legacy_bang_call` in all MoonBit code fences.
    """
    cfg = config or CptBuilderConfig()
    target_cfg, row = validate_cpt_routing_gate(routed)

    rel_posix = rel_path.replace("\\", "/").lstrip("/")
    inferred_type: Literal["literate_mbt_md", "doc_markdown"]
    if doc_type is not None:
        inferred_type = doc_type
    elif rel_posix.lower().endswith(".mbt.md"):
        inferred_type = "literate_mbt_md"
    else:
        inferred_type = "doc_markdown"

    norm_md = _normalize_lf(markdown_text)
    non_empty_lines = [ln for ln in norm_md.splitlines() if ln.strip()]
    if len(non_empty_lines) < 3:
        return target_cfg, None, "trivial_or_empty_markdown"

    fences_ok, fence_err = _validate_markdown_code_fences_zero_legacy(
        norm_md,
        bridge=bridge,
        max_single_line_chars=cfg.heuristics.max_single_line_chars,
        max_snapshot_literal_bytes=cfg.heuristics.max_snapshot_literal_bytes,
    )
    if not fences_ok:
        return target_cfg, None, fence_err

    if not norm_md.endswith("\n"):
        norm_md += "\n"

    cand_id = str(row.get("candidate_id") or row.get("module_or_repo") or "doc")
    cluster_id = str(row["repo_cluster_id"])
    source_repo = str(row.get("module_or_repo") or row.get("normalized_repo_url") or cand_id)
    source_ver = str(row.get("version_or_sha") or "")
    spdx = str(row["spdx_license"]).strip()

    prefix = "cpt_lit" if inferred_type == "literate_mbt_md" else "cpt_doc"
    rec_id = _deterministic_record_id(prefix, f"{cand_id}/{rel_posix}", 0, 1)
    raw_bytes = norm_md.encode("utf-8")

    rec = CptCorpusRecord(
        id=rec_id,
        repo_cluster_id=cluster_id,
        assigned_stage="cpt",
        source_repo=source_repo,
        source_version_or_sha=source_ver,
        spdx_license=spdx,
        moonc_version=cfg.moonc_version,
        quality_tier=quality_tier,
        sha256=sha256_bytes(raw_bytes),
        text=norm_md,
        doc_type=inferred_type,
        fim_spans=(),
        token_count=count_cpt_tokens(norm_md, tokenizer),
        packed_units=((f"{prefix}:{cand_id}", rel_posix),),
    )
    return target_cfg, rec, ""


def build_processed_doc_cpt_record(
    doc: ProcessedDocRecord,
    routed: RoutedCandidateRecord | Mapping[str, Any],
    *,
    config: CptBuilderConfig | None = None,
    bridge: MbtCoreBridge | None = None,
    tokenizer: Any | None = None,
) -> tuple[CptConfigName, CptCorpusRecord | None, str]:
    """Convert a Stage 1 `ProcessedDocRecord` (from `docs_builder.py`) into a CPT record."""
    if not doc.copyright_audit.eligible_cc_by_sa:
        return "cpt_docs_cc_by_sa", None, "copyright_audit_failed"
    if not doc.fence_report.passed:
        return "cpt_docs_cc_by_sa", None, "fence_validation_failed"

    effective_routed: RoutedCandidateRecord | Mapping[str, Any] = routed
    doc_sha = str(getattr(doc, "source_sha", "") or "").strip()
    if doc_sha:
        if isinstance(routed, RoutedCandidateRecord) and not routed.version_or_sha.strip():
            effective_routed = replace(routed, version_or_sha=doc_sha)
        elif isinstance(routed, Mapping) and not str(routed.get("version_or_sha") or "").strip():
            effective_routed = {**dict(routed), "version_or_sha": doc_sha}

    return build_markdown_cpt_record(
        routed=effective_routed,
        rel_path=doc.rel_path,
        markdown_text=doc.expanded_markdown,
        quality_tier="tier1_verified",
        config=config,
        bridge=bridge,
        tokenizer=tokenizer,
    )


def _doc_type_priority(doc_type: str) -> int:
    if doc_type == "module_pack":
        return 0
    if doc_type == "literate_mbt_md":
        return 1
    return 2


def _pack_retention_sort_key(rec: CptCorpusRecord) -> tuple[int, int, str, str]:
    digest = hashlib.sha256(rec.id.encode("utf-8")).hexdigest()
    return (
        quality_tier_priority_rank(rec.quality_tier),
        _doc_type_priority(rec.doc_type),
        digest,
        rec.id,
    )


def _trim_single_record_to_token_budget(
    rec: CptCorpusRecord,
    target_cap_tokens: int,
    tokenizer: Any | None = None,
) -> CptCorpusRecord | None:
    """When a dominant cluster's highest-priority single pack still exceeds `target_cap_tokens`,
    cleanly trim it at a `// === File:` or `///|` block boundary so the cluster stays alive
    within `<= target_cap_tokens` without corrupting syntax or UTF-8 FIM spans.
    """
    if target_cap_tokens <= 0:
        return None
    if rec.token_count <= target_cap_tokens:
        return rec

    lines = rec.text.splitlines(keepends=True)
    cut_positions: list[int] = []
    acc_chars = 0
    is_md = rec.doc_type in ("literate_mbt_md", "doc_markdown")
    in_md_fence = False
    brace_depth = 0
    top_mbt_decl_prefixes = (
        "pub fn ",
        "pub fn[",
        "pub async fn ",
        "pub(all) ",
        "pub(open) ",
        "pub struct ",
        "pub enum ",
        "pub suberror ",
        "pub type ",
        "pub trait ",
        "fn ",
        "fn[",
        "async fn ",
        "struct ",
        "enum ",
        "suberror ",
        "type ",
        "trait ",
        "test ",
        "test {",
    )
    for idx, ln in enumerate(lines):
        if is_md and ln.lstrip(" \t").startswith(("```", "~~~", ":::")):
            in_md_fence = not in_md_fence
        if idx > 0:
            if ln.startswith("// === File: ") or ln.lstrip(" \t").startswith("///|"):
                cut_positions.append(acc_chars)
            elif not is_md and brace_depth == 0 and ln.startswith(top_mbt_decl_prefixes):
                cut_positions.append(acc_chars)
            elif is_md and not in_md_fence and (
                ln.startswith(("# ", "## ", "### ")) or not ln.strip()
            ):
                cut_positions.append(acc_chars)
        if not is_md and not ln.lstrip(" \t").startswith("//"):
            brace_depth = max(0, brace_depth + ln.count("{") - ln.count("}"))
        acc_chars += len(ln)

    best_prefix = ""
    best_tokens = 0
    for cpos in cut_positions:
        cand_txt = rec.text[:cpos].rstrip("\n") + "\n"
        t_cnt = count_cpt_tokens(cand_txt, tokenizer)
        if 1 <= t_cnt <= target_cap_tokens:
            best_prefix = cand_txt
            best_tokens = t_cnt
        elif t_cnt > target_cap_tokens:
            break

    if not best_prefix:
        return None

    new_bytes = best_prefix.encode("utf-8")
    new_len = len(new_bytes)
    kept_spans = tuple(
        sp for sp in rec.fim_spans if int(sp["end_byte"]) <= new_len
    )
    validate_fim_spans_utf8(best_prefix, kept_spans)

    return replace(
        rec,
        sha256=sha256_bytes(new_bytes),
        text=best_prefix,
        fim_spans=kept_spans,
        token_count=best_tokens,
    )


def enforce_cluster_token_cap(
    records: Sequence[CptCorpusRecord],
    *,
    max_single_cluster_token_share: float = 0.08,
    enforce_cap_min_clusters: int | None = None,
    tokenizer: Any | None = None,
) -> ClusterCapSummary:
    """Deterministically downsample over-represented `repo_cluster_id`s so every cluster's
    token share in `cpt_permissive` is `<= max_single_cluster_token_share` (default 8%).

    By the Pigeonhole Principle, `max_cluster_share <= max_share` is mathematically
    achievable only when the number of active clusters is `>= ceil(1 / max_share)` (13 for 8%).
    When `num_clusters < enforce_cap_min_clusters`, returns all records intact with
    `cap_applied=False, skipped_reason='insufficient_clusters_for_cap'`.
    """
    if not (0.0 < max_single_cluster_token_share < 1.0):
        raise ValueError(
            f"max_single_cluster_token_share must be in (0, 1), got {max_single_cluster_token_share}"
        )

    total_before = sum(int(r.token_count) for r in records)
    if not records or total_before <= 0:
        return ClusterCapSummary(
            kept=tuple(records),
            dropped_ids=(),
            cap_applied=False,
            skipped_reason="empty_input",
            total_tokens_before=0,
            total_tokens_after=0,
            cluster_shares_after={},
        )

    min_clusters = (
        enforce_cap_min_clusters
        if enforce_cap_min_clusters is not None
        else math.ceil(1.0 / max_single_cluster_token_share)
    )

    by_cluster: dict[str, list[CptCorpusRecord]] = defaultdict(list)
    original_pos: dict[str, int] = {}
    for idx, rec in enumerate(records):
        by_cluster[rec.repo_cluster_id].append(rec)
        original_pos[rec.id] = idx

    for cid in by_cluster:
        by_cluster[cid].sort(key=_pack_retention_sort_key)

    active_cluster_count = sum(
        1 for recs in by_cluster.values() if sum(r.token_count for r in recs) > 0
    )
    if active_cluster_count < min_clusters:
        shares = {
            cid: sum(r.token_count for r in recs) / total_before
            for cid, recs in sorted(by_cluster.items())
        }
        return ClusterCapSummary(
            kept=tuple(records),
            dropped_ids=(),
            cap_applied=False,
            skipped_reason=f"insufficient_clusters_for_cap:{active_cluster_count}<{min_clusters}",
            total_tokens_before=total_before,
            total_tokens_after=total_before,
            cluster_shares_after=shares,
        )

    dropped_ids: list[str] = []
    cap_applied = False
    skipped_reason = ""
    ratio_factor = max_single_cluster_token_share / (1.0 - max_single_cluster_token_share)

    def _compute_exact_waterfill_cap(totals_map: Mapping[str, int]) -> int | None:
        """Closed-form $O(M \\log M)$ water-filling cap solving $C^* (1 - k \\alpha) \\le \\alpha S_{\\text{uncapped}}$."""
        vals = sorted(v for v in totals_map.values() if v > 0)
        m = len(vals)
        if m == 0:
            return None
        tot_sum = sum(vals)
        if tot_sum <= 0 or (vals[-1] / tot_sum) <= max_single_cluster_token_share + 1e-12:
            return None
        for k in range(1, m):
            denom = 1.0 - k * max_single_cluster_token_share
            if denom <= 1e-12:
                continue
            s_uncapped = sum(vals[: m - k])
            if s_uncapped <= 0:
                continue
            cand = math.floor((max_single_cluster_token_share * s_uncapped) / denom)
            lower_b = vals[m - k - 1]
            upper_b = vals[m - k]
            if lower_b <= cand < upper_b and cand >= 1:
                return cand
        # When >= ceil(1 / alpha) clusters exist and k >= 1/alpha (e.g. 1 tiny + 13 large clusters),
        # capping all clusters to `vals[0]` guarantees every cluster share <= 1/m <= alpha.
        if m >= min_clusters and vals[0] >= 1:
            return vals[0]
        return None

    def _trim_cluster_to_cap(
        cur_recs: list[CptCorpusRecord],
        cap_tok: int,
    ) -> tuple[list[CptCorpusRecord], list[str], bool]:
        retained_loc: list[CptCorpusRecord] = []
        acc_t = 0
        dropped_loc: list[str] = []
        for r in cur_recs:
            if acc_t + r.token_count <= cap_tok:
                retained_loc.append(r)
                acc_t += r.token_count
            else:
                dropped_loc.append(r.id)
        if not retained_loc and cur_recs:
            trimmed_r = _trim_single_record_to_token_budget(
                cur_recs[0],
                cap_tok,
                tokenizer=tokenizer,
            )
            if trimmed_r is not None:
                return [trimmed_r], [r.id for r in cur_recs[1:]], True
            return [], [r.id for r in cur_recs], False
        return retained_loc, dropped_loc, True

    # Phase 1: Simultaneous analytical water-filling jump so heavy-tailed cluster sets
    # (e.g. 3 tiny 400-token clusters + 11 mega-clusters) jump straight to the exact fixed point.
    initial_totals = {
        cid: sum(r.token_count for r in recs) for cid, recs in by_cluster.items() if recs
    }
    wf_cap = _compute_exact_waterfill_cap(initial_totals)
    if wf_cap is not None and wf_cap >= 1:
        for cid in sorted(initial_totals.keys()):
            if initial_totals[cid] > wf_cap:
                cur_recs = by_cluster[cid]
                retained, local_dropped, ok_trim = _trim_cluster_to_cap(cur_recs, wf_cap)
                if not ok_trim:
                    cur_active = sum(
                        1 for k, v in by_cluster.items() if k != cid and sum(x.token_count for x in v) > 0
                    )
                    if cur_active < min_clusters:
                        continue
                if len(retained) != len(cur_recs) or (
                    retained and retained[0].token_count != cur_recs[0].token_count
                ):
                    by_cluster[cid] = retained
                    dropped_ids.extend(local_dropped)
                    cap_applied = True

    # Phase 2: Discrete quantization refinement loop (handles block-boundary rounding below `wf_cap`).
    max_iters = max(256, len(by_cluster) * 32)
    for _ in range(max_iters):
        cluster_totals = {
            cid: sum(r.token_count for r in recs)
            for cid, recs in by_cluster.items()
            if recs
        }
        cur_total = sum(cluster_totals.values())
        if cur_total <= 0:
            break

        offenders = [
            (tot / cur_total, tot, cid)
            for cid, tot in cluster_totals.items()
            if (tot / cur_total) > max_single_cluster_token_share + 1e-12
        ]
        if not offenders:
            break

        offenders.sort(key=lambda item: (-item[0], -item[1], item[2]))
        _share, c_tot, c_id = offenders[0]
        other_tokens = cur_total - c_tot
        if other_tokens <= 0:
            break

        step_wf = _compute_exact_waterfill_cap(cluster_totals)
        coord_cap = math.floor(ratio_factor * other_tokens)
        target_cap = min(coord_cap, step_wf) if (step_wf is not None and step_wf >= 1) else coord_cap
        if target_cap <= 0:
            break

        cur_recs = by_cluster[c_id]
        retained, local_dropped, ok_trim = _trim_cluster_to_cap(cur_recs, target_cap)
        if not ok_trim:
            remaining_active = sum(
                1 for k, v in cluster_totals.items() if k != c_id and v > 0
            )
            if remaining_active < min_clusters:
                skipped_reason = "untrimmable_single_record_at_min_clusters"
                break

        if len(retained) == len(cur_recs) and (
            not retained or retained[0].token_count == cur_recs[0].token_count
        ):
            break

        by_cluster[c_id] = retained
        dropped_ids.extend(local_dropped)
        cap_applied = True

    kept_all: list[CptCorpusRecord] = []
    for recs in by_cluster.values():
        kept_all.extend(recs)
    kept_all.sort(key=lambda r: original_pos.get(r.id, 0))
    dropped_ids.sort()

    total_after = sum(r.token_count for r in kept_all)
    shares_after: dict[str, float] = {}
    if total_after > 0:
        for cid in sorted(by_cluster.keys()):
            c_sum = sum(r.token_count for r in by_cluster[cid])
            if c_sum > 0:
                shares_after[cid] = c_sum / total_after

    return ClusterCapSummary(
        kept=tuple(kept_all),
        dropped_ids=tuple(dropped_ids),
        cap_applied=cap_applied,
        skipped_reason=skipped_reason,
        total_tokens_before=total_before,
        total_tokens_after=total_after,
        cluster_shares_after=shares_after,
    )


def assert_cluster_token_cap(
    records: Sequence[CptCorpusRecord],
    max_single_cluster_token_share: float = 0.08,
) -> dict[str, float]:
    """Hard-assert that no `repo_cluster_id` in `records` exceeds `max_single_cluster_token_share`.

    Raises `ValueError` immediately if any cluster's token share exceeds the cap so
    non-compliant `cpt_permissive` splits can never be silently exported to Parquet.
    """
    if not records:
        return {}
    total_tokens = sum(int(r.token_count) for r in records)
    if total_tokens <= 0:
        raise ValueError("Cannot export non-empty CPT split with total_tokens <= 0")

    totals_by_cluster: dict[str, int] = defaultdict(int)
    for rec in records:
        totals_by_cluster[rec.repo_cluster_id] += int(rec.token_count)

    shares = {cid: c_tot / total_tokens for cid, c_tot in sorted(totals_by_cluster.items())}
    offenders = [
        (cid, share)
        for cid, share in shares.items()
        if share > max_single_cluster_token_share + 1e-9
    ]
    if offenders:
        worst_cid, worst_share = max(offenders, key=lambda item: item[1])
        raise ValueError(
            f"Refusing to export non-compliant cpt_permissive split: cluster {worst_cid!r} "
            f"token share {worst_share:.4f} exceeds max_single_cluster_token_share="
            f"{max_single_cluster_token_share:.4f} (active_clusters={len(shares)})"
        )
    return shares


def records_to_arrow_table(records: Sequence[CptCorpusRecord]) -> pa.Table:
    """Convert `CptCorpusRecord` sequence into a strictly typed `pyarrow.Table`."""
    if not records:
        empty_cols = {
            f.name: pa.array([], type=f.type) for f in CPT_PARQUET_ARROW_SCHEMA
        }
        return pa.Table.from_pydict(empty_cols, schema=CPT_PARQUET_ARROW_SCHEMA)
    rows = [r.to_dict() for r in records]
    return pa.Table.from_pylist(rows, schema=CPT_PARQUET_ARROW_SCHEMA)


def write_cpt_parquet(records: Sequence[CptCorpusRecord], output_path: Path) -> Path:
    """Write `CptCorpusRecord` rows to a Zstd-compressed Parquet file."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    table = records_to_arrow_table(records)
    pq.write_table(table, out, compression="zstd")
    return out


class CptCorpusBuilder:
    """End-to-end Stage 3 CPT orchestrator enforcing cluster isolation, two-tier compiler
    verification, Gate 2 heuristics, topological FIM packing, exact+MinHash dedup, and
    the 8% single-cluster token anti-dominance cap.
    """

    def __init__(
        self,
        config: CptBuilderConfig | None = None,
        *,
        runner: Any | None = None,
        migrator: SafeSyntaxMigrator | None = None,
        bridge: MbtCoreBridge | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.config = config or load_cpt_builder_config()
        self.bridge = bridge
        self.runner = runner
        self.migrator = migrator
        self.tokenizer = tokenizer or load_local_tokenizer(self.config.tokenizer_json_path)

    def build_module_from_dir(
        self,
        module_dir: Path,
        routed: RoutedCandidateRecord | Mapping[str, Any],
        *,
        allow_small_curated: bool = False,
    ) -> tuple[list[CptCorpusRecord], ModuleClassificationResult, ModuleHeuristicAudit | None]:
        """Gate routing FIRST, then run the two-tier compiler gate, Gate 2 heuristics,
        and topological `module_pack` assembly on an unpacked module directory.
        """
        validate_cpt_routing_gate(routed)

        cls_res = classify_and_normalize_module(
            module_dir,
            runner=self.runner,
            migrator=self.migrator,
            bridge=self.bridge,
            in_place=False,
            check_timeout_sec=self.config.check_timeout_sec,
            mooncakes_cache_dir=self.config.mooncakes_cache_dir,
            allowed_external_deps=self.config.allowed_external_deps,
        )
        if not cls_res.accepted or cls_res.quality_tier == "rejected":
            return [], cls_res, None

        recs, mod_audit, _rej = pack_verified_module(
            routed=routed,
            files=cls_res.normalized_files,
            quality_tier=cls_res.quality_tier,
            config=self.config,
            bridge=self.bridge,
            tokenizer=self.tokenizer,
            allow_small_curated=allow_small_curated,
        )
        if recs and mod_audit is not None:
            # Decouple whole-module compiler verification from pack-layer data-table / oversized
            # fixture exclusion: only re-check when a structural/deprecated removal or in-file
            # AST strip (`deprecated_file`, `empty_after_cleaning`, `#deprecated` block strip, or
            # oversized snapshot test drop) occurred. During such re-checks, keep pack-layer
            # excluded data files intact on disk so valid modules are never falsely rejected as
            # `broken_after_heuristic_pruning`.
            structural_rejected = [
                fa
                for fa in mod_audit.rejected_files
                if fa.reason not in _PACK_LAYER_ONLY_REJECTION_REASONS
            ]
            pack_only_rejected_paths = {
                fa.rel_path
                for fa in mod_audit.rejected_files
                if fa.reason in _PACK_LAYER_ONLY_REJECTION_REASONS
            }
            in_file_mutated = any(
                fa.stripped_deprecated_blocks > 0 or fa.dropped_oversized_snapshot_tests > 0
                for fa in mod_audit.accepted_files
            )
            if structural_rejected or in_file_mutated:
                active_runner = self.runner or ModuleWorkspaceRunner(
                    bridge=self.bridge,
                    timeout_sec=self.config.check_timeout_sec,
                )
                with tempfile.TemporaryDirectory(prefix="mbcorpus_cpt_recheck_") as tmp_re:
                    recheck_dir = Path(tmp_re) / "mod"
                    for rel_p, txt in cls_res.normalized_files.items():
                        if rel_p.lower().endswith(".mbt"):
                            if rel_p in pack_only_rejected_paths:
                                write_text_lf_nobom(recheck_dir / rel_p, txt)
                            continue
                        write_text_lf_nobom(recheck_dir / rel_p, txt)
                    for fa in mod_audit.accepted_files:
                        write_text_lf_nobom(recheck_dir / fa.rel_path, fa.cleaned_content)

                    recheck_mounted = False
                    try:
                        if self.config.mooncakes_cache_dir is not None:
                            recheck_mounted, dep_dangers = _mount_offline_deps_for_cpt_workspace(
                                recheck_dir,
                                cache_dir=self.config.mooncakes_cache_dir,
                                allowed_deps=self.config.allowed_external_deps,
                            )
                            if dep_dangers:
                                rejected_cls = replace(
                                    cls_res,
                                    accepted=False,
                                    quality_tier="rejected",
                                    rejection_reason="quarantined_build_script",
                                    quarantine_reasons=dep_dangers,
                                )
                                return [], rejected_cls, mod_audit

                        strict_ok = (
                            cls_res.quality_tier == "tier1_verified"
                            and active_runner.check_module(recheck_dir, deny_warn=True, frozen=True).passed
                        )
                        if not strict_ok:
                            relaxed = active_runner.check_module(recheck_dir, deny_warn=False, frozen=True)
                            if relaxed.passed:
                                cls_res = replace(cls_res, quality_tier="tier2_migrated")
                                recs = [replace(r, quality_tier="tier2_migrated") for r in recs]
                            else:
                                rejected_cls = replace(
                                    cls_res,
                                    accepted=False,
                                    quality_tier="rejected",
                                    rejection_reason="broken_after_heuristic_pruning",
                                )
                                return [], rejected_cls, mod_audit
                    finally:
                        if recheck_mounted:
                            unmount_worker_mooncakes(recheck_dir)
        return recs, cls_res, mod_audit

    def build_preverified_module(
        self,
        files: Mapping[str, str] | Sequence[CandidateFileInput | tuple[str, str]],
        routed: RoutedCandidateRecord | Mapping[str, Any],
        *,
        quality_tier: CptQualityTier | None = None,
        allow_small_curated: bool = False,
    ) -> tuple[list[CptCorpusRecord], ModuleHeuristicAudit | None, str]:
        """Pack pre-verified MoonBit module files (for offline pipelines or unit tests),
        still enforcing strict cluster isolation, static hook quarantine, 0 legacy `f!(...)`,
        Gate 2 heuristics, and UTF-8 FIM byte-span verification.
        """
        _, row = validate_cpt_routing_gate(routed)
        raw_tier = quality_tier or str(row.get("quality_tier") or "tier1_verified")
        tier: CptQualityTier = (
            "tier2_migrated" if raw_tier == "tier2_migrated" else "tier1_verified"
        )
        return pack_verified_module(
            routed=routed,
            files=files,
            quality_tier=tier,
            config=self.config,
            bridge=self.bridge,
            tokenizer=self.tokenizer,
            allow_small_curated=allow_small_curated,
        )

    def build_markdown_document(
        self,
        rel_path: str,
        markdown_text: str,
        routed: RoutedCandidateRecord | Mapping[str, Any],
        *,
        doc_type: Literal["literate_mbt_md", "doc_markdown"] | None = None,
        quality_tier: CptQualityTier = "tier1_verified",
    ) -> tuple[CptConfigName, CptCorpusRecord | None, str]:
        """Validate and package a standalone `.mbt.md` or `.md` tutorial document."""
        return build_markdown_cpt_record(
            routed=routed,
            rel_path=rel_path,
            markdown_text=markdown_text,
            doc_type=doc_type,
            quality_tier=quality_tier,
            config=self.config,
            bridge=self.bridge,
            tokenizer=self.tokenizer,
        )

    def finalize_splits(
        self,
        permissive_records: Iterable[CptCorpusRecord],
        docs_cc_by_sa_records: Iterable[CptCorpusRecord] = (),
        *,
        parquet_root_dir: Path | None = None,
    ) -> CptFinalizeResult:
        """Verify single-occurrence invariants, run priority-aware exact + MinHash LSH
        deduplication on both CPT configs, enforce the 8% cluster token cap on
        `cpt_permissive`, and optionally write Zstd Parquet shards.
        """
        perm_list = list(permissive_records)
        docs_list = list(docs_cc_by_sa_records)

        assert_single_occurrence_across_records(perm_list + docs_list)

        perm_by_id = {r.id: r for r in perm_list}
        perm_dedup = deduplicate_documents(
            [
                DedupItem(
                    doc_id=r.id,
                    text=r.text,
                    priority_rank=quality_tier_priority_rank(r.quality_tier),
                    metadata={"repo_cluster_id": r.repo_cluster_id},
                    quality_meta=r.quality_meta,
                )
                for r in perm_list
            ],
            config=self.config.dedup,
        )
        deduped_perm = [perm_by_id[it.doc_id] for it in perm_dedup.kept]

        docs_by_id = {r.id: r for r in docs_list}
        docs_dedup = deduplicate_documents(
            [
                DedupItem(
                    doc_id=r.id,
                    text=r.text,
                    priority_rank=quality_tier_priority_rank(r.quality_tier),
                    metadata={"repo_cluster_id": r.repo_cluster_id},
                    quality_meta=r.quality_meta,
                )
                for r in docs_list
            ],
            config=self.config.dedup,
        )
        deduped_docs = tuple(docs_by_id[it.doc_id] for it in docs_dedup.kept)

        cap_summary = enforce_cluster_token_cap(
            deduped_perm,
            max_single_cluster_token_share=self.config.max_single_cluster_token_share,
            enforce_cap_min_clusters=self.config.enforce_cap_min_clusters,
            tokenizer=self.tokenizer,
        )

        if parquet_root_dir is not None:
            if perm_list and not cap_summary.kept:
                raise ValueError(
                    "Refusing to write empty cpt_permissive Parquet after all candidate records "
                    "were dropped during deduplication/cap enforcement"
                )
            if self.config.enforce_cap_on_small_sample or not cap_summary.skipped_reason:
                verified_shares = assert_cluster_token_cap(
                    cap_summary.kept,
                    self.config.max_single_cluster_token_share,
                )
            else:
                verified_shares = dict(cap_summary.cluster_shares_after)
            root = Path(parquet_root_dir).resolve()
            write_cpt_parquet(
                cap_summary.kept,
                root / "cpt_permissive" / "train-00000-of-00001.parquet",
            )
            write_cpt_parquet(
                deduped_docs,
                root / "cpt_docs_cc_by_sa" / "train-00000-of-00001.parquet",
            )
            manifest = {
                "stage": "cpt",
                "moonc_version": self.config.moonc_version,
                "max_single_cluster_token_share": self.config.max_single_cluster_token_share,
                "cpt_permissive": {
                    "record_count": len(cap_summary.kept),
                    "total_tokens": cap_summary.total_tokens_after,
                    "active_clusters": len(verified_shares),
                    "max_cluster_share": max(verified_shares.values(), default=0.0),
                    "cap_applied": cap_summary.cap_applied,
                },
                "cpt_docs_cc_by_sa": {
                    "record_count": len(deduped_docs),
                    "total_tokens": sum(int(r.token_count) for r in deduped_docs),
                },
            }
            write_text_lf_nobom(
                root / "cpt_manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            )

        return CptFinalizeResult(
            cpt_permissive=cap_summary.kept,
            cpt_docs_cc_by_sa=deduped_docs,
            permissive_dedup=perm_dedup,
            docs_dedup=docs_dedup,
            permissive_cap=cap_summary,
        )
