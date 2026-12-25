"""Stage 6 Hugging Face multi-config Parquet staging, Dataset Card, license notices,
local `datasets` + `polars` verification, and gated `HfApi` publisher.

Key engineering guarantees:
  1. `datasets.load_dataset` Arrow compatibility: replaces PyArrow `map<string, string>`
     (which fails in `datasets.Features.from_arrow_schema`) with deterministic key-sorted
     `HF_KEY_VALUE_LIST_TYPE` (`list<struct<key: string, value: string>>`) across
     `HF_RL_VERIFIABLE_ARROW_SCHEMA`, seamlessly converting `RlvrTaskRecord`, dicts, and
     existing `RLVR_TASK_ARROW_SCHEMA` tables/Parquet shards while remaining 100% natively
     compatible with `reward_server.compute_score`.
  2. Strict license & split invariants: rejects empty/`UNKNOWN`/`NONE`/`NOASSERTION`
     SPDX expressions, isolates `CC-BY-SA-4.0` exclusively into `cpt_docs_cc_by_sa`,
     partitions `rl_verifiable` into `train` (`rl_train`) and `validation` (`rl_val`)
     plus `rl_manifest.json`, and synthesizes complete `THIRD_PARTY_NOTICES.md`.
  3. Pre-export and pre-upload 5-layer QA enforcement: blocks staging and Hub upload
     whenever any static QA gate (Layers 1-4) fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import gc
import json
from pathlib import Path
import tempfile
from typing import Any, Iterable, Literal, Mapping, Sequence

import datasets
from huggingface_hub import HfApi
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from mbcorpus.builders.cpt_builder import (
    CPT_PARQUET_ARROW_SCHEMA,
    CptCorpusRecord,
    assert_cluster_token_cap,
    validate_fim_spans_utf8,
)
from mbcorpus.builders.rl_builder import (
    RLVR_BUGFIX_DATA_SOURCE,
    RLVR_DATA_SOURCE,
    VALID_RLVR_DATA_SOURCES,
    RlvrTaskRecord,
)
from mbcorpus.builders.sft_builder import SFT_PERMISSIVE_ARROW_SCHEMA, SftRecord
from mbcorpus.io_utils import force_rmtree, read_text_bom_safe, sha256_file, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, detect_live_moonc_version
from mbcorpus.quality.audit_report import (
    QualityAuditConfig,
    QualityAuditReport,
    build_quality_report,
    write_quality_report,
    write_spot_check_markdown,
)
from mbcorpus.quality.decontaminate import HoldoutDecontamIndex
from mbcorpus.quality.license_gate import (
    LicensePolicy,
    ModuleLicenseAudit,
    evaluate_spdx_expression,
    load_license_policy,
    normalize_spdx_expression,
    render_third_party_notices,
)
from mbcorpus.rl_verifier.reward_server import _coerce_scaffold_files
from mbcorpus.toolchain.mooncakes_deps import (
    OFFLINE_BUNDLE_FILENAME,
    OFFLINE_MANIFEST_FILENAME,
    OfflineMooncakesBundleResult,
    build_offline_mooncakes_bundle,
    collect_referenced_external_deps,
)

HF_CONFIG_NAMES: tuple[str, ...] = (
    "cpt_permissive",
    "cpt_docs_cc_by_sa",
    "sft_permissive",
    "rl_verifiable",
)

_INVALID_SPDX_TOKENS: frozenset[str] = frozenset(
    {"", "UNKNOWN", "NONE", "NOASSERTION"}
)

HF_KEY_VALUE_ITEM_TYPE: pa.StructType = pa.struct(
    [
        pa.field("key", pa.string(), nullable=False),
        pa.field("value", pa.string(), nullable=False),
    ]
)
HF_KEY_VALUE_LIST_TYPE: pa.ListType = pa.list_(HF_KEY_VALUE_ITEM_TYPE)

HF_RL_VERIFIABLE_ARROW_SCHEMA: pa.Schema = pa.schema(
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
        pa.field("data_source", pa.string(), nullable=False),
        pa.field("rl_subsplit", pa.string(), nullable=False),
        pa.field(
            "prompt",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string(), nullable=False),
                        pa.field("content", pa.string(), nullable=False),
                    ]
                )
            ),
            nullable=False,
        ),
        pa.field(
            "reward_model",
            pa.struct(
                [
                    pa.field("style", pa.string(), nullable=False),
                    pa.field(
                        "ground_truth",
                        pa.struct(
                            [
                                pa.field("task_id", pa.string(), nullable=False),
                                pa.field("target_file", pa.string(), nullable=False),
                                pa.field("expected_test_count", pa.int32(), nullable=False),
                                pa.field("public_tests", pa.string(), nullable=False),
                                pa.field("hidden_tests", pa.string(), nullable=False),
                                pa.field(
                                    "scaffold_files",
                                    HF_KEY_VALUE_LIST_TYPE,
                                    nullable=False,
                                ),
                            ]
                        ),
                        nullable=False,
                    ),
                ]
            ),
            nullable=False,
        ),
        pa.field("scaffold_files", HF_KEY_VALUE_LIST_TYPE, nullable=False),
        pa.field("target_file", pa.string(), nullable=False),
        pa.field("public_tests", pa.string(), nullable=False),
        pa.field("hidden_tests", pa.string(), nullable=False),
        pa.field("expected_test_count", pa.int32(), nullable=False),
        pa.field("reference_solution", pa.string(), nullable=False),
    ]
)

_EXPECTED_SHARD_REL_PATHS: dict[str, dict[str, str]] = {
    "cpt_permissive": {"train": "cpt_permissive/train-00000-of-00001.parquet"},
    "cpt_docs_cc_by_sa": {"train": "cpt_docs_cc_by_sa/train-00000-of-00001.parquet"},
    "sft_permissive": {"train": "sft_permissive/train-00000-of-00001.parquet"},
    "rl_verifiable": {
        "train": "rl_verifiable/train-00000-of-00001.parquet",
        "validation": "rl_verifiable/validation-00000-of-00001.parquet",
    },
}

_EXPECTED_SCHEMA_BY_CONFIG: dict[str, pa.Schema] = {
    "cpt_permissive": CPT_PARQUET_ARROW_SCHEMA,
    "cpt_docs_cc_by_sa": CPT_PARQUET_ARROW_SCHEMA,
    "sft_permissive": SFT_PERMISSIVE_ARROW_SCHEMA,
    "rl_verifiable": HF_RL_VERIFIABLE_ARROW_SCHEMA,
}


def _to_python_list(val: Any) -> list[Any]:
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    if hasattr(val, "tolist") and not isinstance(val, (str, bytes, bytearray, Mapping)):
        converted = val.tolist()
        if isinstance(converted, list):
            return converted
    if isinstance(val, Iterable) and not isinstance(val, (str, bytes, bytearray, Mapping)):
        return list(val)
    return []


def dict_to_hf_kv_list(raw_scaffolds: Any) -> list[dict[str, str]]:
    """Convert any scaffold mapping/sequence/Arrow-map representation into deterministic
    key-sorted `[{"key": k, "value": v}, ...]` items for `HF_KEY_VALUE_LIST_TYPE`.
    """
    coerced = _coerce_scaffold_files(raw_scaffolds)
    return [
        {"key": str(k), "value": str(v)}
        for k, v in sorted(coerced.items(), key=lambda kv: kv[0])
    ]


def _load_raw_rows(
    source: (
        Sequence[CptCorpusRecord | SftRecord | RlvrTaskRecord | Mapping[str, Any]]
        | pa.Table
        | pl.DataFrame
        | Path
        | None
    ),
) -> list[dict[str, Any]]:
    if source is None:
        return []
    if isinstance(source, Path):
        resolved = source.resolve()
        if resolved.is_file():
            return pq.read_table(resolved).to_pylist()
        if resolved.is_dir():
            shards = sorted(resolved.glob("*.parquet"))
            if not shards:
                raise FileNotFoundError(f"No .parquet shards found in directory: {resolved}")
            out: list[dict[str, Any]] = []
            for sh in shards:
                out.extend(pq.read_table(sh).to_pylist())
            return out
        raise FileNotFoundError(f"Input Parquet path not found: {resolved}")
    if isinstance(source, pa.Table):
        return source.to_pylist()
    if isinstance(source, pl.DataFrame):
        return source.to_dicts()
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray)):
        rows: list[dict[str, Any]] = []
        for item in source:
            if hasattr(item, "to_dict") and callable(item.to_dict):
                rows.append(dict(item.to_dict()))
            elif isinstance(item, Mapping):
                rows.append(dict(item))
            else:
                raise TypeError(f"Unsupported record type: {type(item)!r}")
        return rows
    raise TypeError(f"Unsupported input container type: {type(source)!r}")


def _normalize_cpt_row(row: Mapping[str, Any]) -> dict[str, Any]:
    text = str(row["text"])
    raw_spans = _to_python_list(row.get("fim_spans"))
    spans = [
        {
            "kind": str(sp["kind"]),
            "start_byte": int(sp["start_byte"]),
            "end_byte": int(sp["end_byte"]),
        }
        for sp in raw_spans
    ]
    validate_fim_spans_utf8(text, spans)
    return {
        "id": str(row["id"]),
        "repo_cluster_id": str(row["repo_cluster_id"]),
        "assigned_stage": str(row["assigned_stage"]),
        "source_repo": str(row["source_repo"]),
        "source_version_or_sha": str(row["source_version_or_sha"]),
        "spdx_license": str(row["spdx_license"]),
        "moonc_version": str(row["moonc_version"]),
        "quality_tier": str(row["quality_tier"]),
        "sha256": str(row["sha256"]),
        "text": text,
        "doc_type": str(row["doc_type"]),
        "fim_spans": spans,
        "token_count": int(row["token_count"]),
    }


def _normalize_sft_row(row: Mapping[str, Any]) -> dict[str, Any]:
    raw_msgs = _to_python_list(row.get("messages"))
    messages = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in raw_msgs
    ]
    return {
        "id": str(row["id"]),
        "repo_cluster_id": str(row["repo_cluster_id"]),
        "assigned_stage": str(row["assigned_stage"]),
        "source_repo": str(row["source_repo"]),
        "source_version_or_sha": str(row["source_version_or_sha"]),
        "spdx_license": str(row["spdx_license"]),
        "moonc_version": str(row["moonc_version"]),
        "quality_tier": str(row["quality_tier"]),
        "sha256": str(row["sha256"]),
        "messages": messages,
        "task_type": str(row["task_type"]),
        "compile_verified": bool(row["compile_verified"]),
        "test_verified": bool(row["test_verified"]),
    }


def coerce_rl_record_for_hf(
    record: RlvrTaskRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Convert an `RlvrTaskRecord`, dict, or `RLVR_TASK_ARROW_SCHEMA` row into an exact
    `HF_RL_VERIFIABLE_ARROW_SCHEMA`-compatible dictionary with sorted key-value scaffolds.
    """
    raw = record.to_dict() if isinstance(record, RlvrTaskRecord) else dict(record)

    rec_id = str(raw["id"])
    subsplit = str(raw.get("rl_subsplit") or "").strip()
    if subsplit not in ("rl_train", "rl_val"):
        raise ValueError(
            f"Unknown rl_subsplit={subsplit!r} on RLVR task {rec_id!r}; "
            "expected 'rl_train' or 'rl_val'"
        )

    target_file = str(raw["target_file"])
    expected_test_count = int(raw["expected_test_count"])
    public_tests = str(raw["public_tests"])
    hidden_tests = str(raw["hidden_tests"])
    reference_solution = str(raw["reference_solution"])

    top_kv = dict_to_hf_kv_list(raw.get("scaffold_files"))

    rm_raw = raw.get("reward_model")
    if not isinstance(rm_raw, Mapping):
        raise ValueError(f"RLVR task {rec_id!r} missing reward_model mapping")
    style = str(rm_raw.get("style") or "rule")
    if style != "rule":
        raise ValueError(
            f"RLVR task {rec_id!r} reward_model.style must be 'rule', got {style!r}"
        )
    gt_raw = rm_raw.get("ground_truth")
    if not isinstance(gt_raw, Mapping):
        raise ValueError(f"RLVR task {rec_id!r} missing reward_model.ground_truth mapping")

    gt_scaffolds_raw = gt_raw.get("scaffold_files")
    gt_kv = (
        dict_to_hf_kv_list(gt_scaffolds_raw)
        if gt_scaffolds_raw is not None
        else list(top_kv)
    )
    if gt_kv != top_kv:
        raise ValueError(
            f"RLVR task {rec_id!r} has mismatched scaffold_files vs reward_model.ground_truth.scaffold_files"
        )

    prompt_msgs = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in _to_python_list(raw.get("prompt"))
    ]

    data_source = str(raw.get("data_source") or RLVR_DATA_SOURCE)
    if data_source not in VALID_RLVR_DATA_SOURCES:
        raise ValueError(
            f"Unknown data_source={data_source!r} on RLVR task {rec_id!r}; "
            f"expected one of {sorted(VALID_RLVR_DATA_SOURCES)!r}"
        )
    if data_source == RLVR_BUGFIX_DATA_SOURCE and subsplit != "rl_train":
        raise ValueError(
            f"RLVR bugfix task {rec_id!r} is strictly forbidden in {subsplit!r} (must be 'rl_train')"
        )

    return {
        "id": rec_id,
        "repo_cluster_id": str(raw["repo_cluster_id"]),
        "assigned_stage": str(raw["assigned_stage"]),
        "source_repo": str(raw["source_repo"]),
        "source_version_or_sha": str(raw["source_version_or_sha"]),
        "spdx_license": str(raw["spdx_license"]),
        "moonc_version": str(raw["moonc_version"]),
        "quality_tier": str(raw["quality_tier"]),
        "sha256": str(raw["sha256"]),
        "data_source": data_source,
        "rl_subsplit": subsplit,
        "prompt": prompt_msgs,
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "task_id": str(gt_raw.get("task_id") or rec_id),
                "target_file": str(gt_raw.get("target_file") or target_file),
                "expected_test_count": int(
                    gt_raw.get("expected_test_count", expected_test_count)
                ),
                "public_tests": str(gt_raw.get("public_tests", public_tests)),
                "hidden_tests": str(gt_raw.get("hidden_tests", hidden_tests)),
                "scaffold_files": gt_kv,
            },
        },
        "scaffold_files": top_kv,
        "target_file": target_file,
        "public_tests": public_tests,
        "hidden_tests": hidden_tests,
        "expected_test_count": expected_test_count,
        "reference_solution": reference_solution,
    }


def convert_rl_to_hf_arrow_table(
    rl_input: (
        Sequence[RlvrTaskRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ),
) -> pa.Table:
    """Convert any RLVR task input (including `RLVR_TASK_ARROW_SCHEMA` with `pa.map_`)
    into a `pyarrow.Table` adhering strictly to `HF_RL_VERIFIABLE_ARROW_SCHEMA`.
    """
    raw_rows = _load_raw_rows(rl_input)
    if not raw_rows:
        empty_cols = {
            f.name: pa.array([], type=f.type) for f in HF_RL_VERIFIABLE_ARROW_SCHEMA
        }
        return pa.Table.from_pydict(empty_cols, schema=HF_RL_VERIFIABLE_ARROW_SCHEMA)
    hf_rows = [coerce_rl_record_for_hf(r) for r in raw_rows]
    return pa.Table.from_pylist(hf_rows, schema=HF_RL_VERIFIABLE_ARROW_SCHEMA)


def validate_config_licenses(
    config_name: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    policy: LicensePolicy | None = None,
) -> None:
    """Enforce hard SPDX license and provenance invariants for a target HF config.

    - Rejects empty / `UNKNOWN` / `NONE` / `NOASSERTION` `spdx_license` across all configs.
    - Rejects any `CC-BY-SA` or non-permissive SPDX expression in `cpt_permissive`,
      `sft_permissive`, and `rl_verifiable`.
    - Requires `CC-BY-SA` (`share_alike`) in `cpt_docs_cc_by_sa`.
    """
    if config_name not in HF_CONFIG_NAMES:
        raise ValueError(f"Unsupported HF config_name: {config_name!r}")

    active_policy = policy or load_license_policy()
    for idx, row in enumerate(rows):
        rec_id = str(row.get("id") or f"{config_name}[{idx}]").strip()
        src_repo = str(row.get("source_repo") or "").strip()
        if not src_repo:
            raise ValueError(
                f"Missing source_repo on {config_name} record {rec_id!r}"
            )

        raw_spdx = str(row.get("spdx_license") or "").strip()
        if raw_spdx.upper() in _INVALID_SPDX_TOKENS:
            raise ValueError(
                f"Invalid or unverified spdx_license={raw_spdx!r} on {config_name} record {rec_id!r}"
            )

        category = evaluate_spdx_expression(raw_spdx, active_policy)
        if config_name == "cpt_docs_cc_by_sa":
            if "CC-BY-SA" not in raw_spdx.upper() or category != "share_alike":
                raise ValueError(
                    f"License boundary violation on cpt_docs_cc_by_sa record {rec_id!r}: "
                    f"expected CC-BY-SA share_alike license, got {raw_spdx!r} ({category})"
                )
        else:
            if "CC-BY-SA" in raw_spdx.upper():
                raise ValueError(
                    f"ShareAlike license {raw_spdx!r} leaked into permissive config "
                    f"{config_name!r} on record {rec_id!r}"
                )
            if category != "permissive":
                raise ValueError(
                    f"Non-permissive spdx_license={raw_spdx!r} ({category}) rejected in "
                    f"{config_name!r} on record {rec_id!r}"
                )


def build_merged_third_party_notices(
    *,
    license_audits: Iterable[ModuleLicenseAudit] | None = None,
    shard_rows_by_config: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    policy: LicensePolicy | None = None,
) -> str:
    """Render `THIRD_PARTY_NOTICES.md` combining supplied `ModuleLicenseAudit` records
    with deterministic synthesized entries for every `(source_repo, source_version_or_sha, spdx_license)`
    present across the exported Parquet shards.
    """
    active_policy = policy or load_license_policy()
    merged_by_key: dict[tuple[str, str], ModuleLicenseAudit] = {}
    unversioned_by_name: dict[str, ModuleLicenseAudit] = {}

    if license_audits is not None:
        for audit in license_audits:
            if audit.status not in ("permissive", "share_alike"):
                continue
            key = (audit.module_name.strip(), audit.version.strip())
            merged_by_key[key] = audit
            if not audit.version.strip():
                unversioned_by_name[audit.module_name.strip()] = audit

    if shard_rows_by_config is not None:
        discovered_triples: set[tuple[str, str, str]] = set()
        for cfg_name in HF_CONFIG_NAMES:
            for row in shard_rows_by_config.get(cfg_name, ()):
                src_repo = str(row.get("source_repo") or "").strip()
                src_ver = str(row.get("source_version_or_sha") or "").strip()
                spdx = str(row.get("spdx_license") or "").strip()
                if src_repo and spdx:
                    discovered_triples.add((src_repo, src_ver, spdx))

        for src_repo, src_ver, spdx in sorted(discovered_triples):
            exact_key = (src_repo, src_ver)
            if exact_key in merged_by_key:
                continue
            if src_repo in unversioned_by_name and src_ver:
                # Promote matching unversioned ModuleLicenseAudit with exact shard version
                base_audit = unversioned_by_name.pop(src_repo)
                merged_by_key.pop((src_repo, ""), None)
                merged_by_key[exact_key] = replace(base_audit, version=src_ver)
                continue
            if any(k[0] == src_repo and k[1] == src_ver for k in merged_by_key):
                continue

            cat = evaluate_spdx_expression(spdx, active_policy)
            if cat not in ("permissive", "share_alike"):
                raise ValueError(
                    f"Cannot attribute rejected/disallowed SPDX license {spdx!r} for {src_repo!r} ({src_ver!r})"
                )
            audit_status: Literal["permissive", "share_alike"] = (
                "share_alike" if cat == "share_alike" else "permissive"
            )
            norm_spdx = normalize_spdx_expression(spdx, active_policy) or spdx
            repo_url = (
                src_repo if src_repo.startswith(("http://", "https://")) else ""
            )
            merged_by_key[exact_key] = ModuleLicenseAudit(
                module_name=src_repo,
                version=src_ver,
                declared_spdx=spdx,
                normalized_spdx=norm_spdx,
                spdx_category="share_alike" if audit_status == "share_alike" else "permissive",
                status=audit_status,
                repository=repo_url,
            )

    return render_third_party_notices(
        merged_by_key.values(),
        include_share_alike=True,
    )


def render_dataset_card(
    *,
    quality_report: QualityAuditReport,
    dataset_name: str = "moonbit-corpus",
    included_configs: Sequence[str] = HF_CONFIG_NAMES,
) -> str:
    """Render Hugging Face `README.md` Dataset Card with valid YAML frontmatter and QA metrics."""
    yaml_configs: list[dict[str, Any]] = []
    for idx, cfg_name in enumerate(included_configs):
        splits_map = _EXPECTED_SHARD_REL_PATHS[cfg_name]
        cfg_entry: dict[str, Any] = {
            "config_name": cfg_name,
        }
        if idx == 0:
            cfg_entry["default"] = True
        cfg_entry["data_files"] = [
            {"split": split_name, "path": rel_parquet}
            for split_name, rel_parquet in splits_map.items()
        ]
        yaml_configs.append(cfg_entry)

    frontmatter_obj: dict[str, Any] = {
        "license": "other",
        "language": ["en", "zh"],
        "task_categories": ["text-generation"],
        "tags": [
            "code",
            "moonbit",
            "moonbit-1.0",
            "cpt",
            "sft",
            "rlvr",
            "grpo",
            "verl",
            "compiler-verified",
        ],
        "pretty_name": "MoonBit 1.0 Toolchain-Verified LLM Corpus (CPT, SFT & RLVR)",
        "configs": yaml_configs,
    }
    yaml_text = yaml.safe_dump(
        frontmatter_obj,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
    ).strip()

    rc = quality_report.record_counts
    l1 = quality_report.layer1_toolchain_truth
    l3 = quality_report.layer3_distribution_and_isolation
    l5 = quality_report.layer5_proxy_validation

    cpt_perm_tokens = l1["cpt_permissive"]["total_tokens"]
    cpt_docs_tokens = l1["cpt_docs_cc_by_sa"]["total_tokens"]
    max_share_pct = l3["anti_dominance_cap"]["max_cluster_share"] * 100.0
    sft_compile_pct = l1["sft_permissive"]["compile_verified_rate"] * 100.0
    rl_counts = rc["rl_verifiable"]

    body = f"""---
{yaml_text}
---

# `{dataset_name}` — MoonBit 1.0 Toolchain-Verified Training Corpus

`{dataset_name}` is a compiler- and unit-test-verified training suite for **MoonBit 1.0** (`moonc {quality_report.moonc_version}`), spanning Continual Pre-Training (`cpt_permissive`, `cpt_docs_cc_by_sa`), Supervised Fine-Tuning (`sft_permissive`), and Reinforcement Learning with Verifiable Rewards (`rl_verifiable`).

## 1. Configurations & Split Summary

| Config | Splits | Rows | Tokens | License Regime | Primary Use |
| :--- | :--- | ---: | ---: | :--- | :--- |
| `cpt_permissive` | `train` | {rc['cpt_permissive']} | {cpt_perm_tokens} | Permissive (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`) | Base CPT & AST-aligned FIM |
| `cpt_docs_cc_by_sa` | `train` | {rc['cpt_docs_cc_by_sa']} | {cpt_docs_tokens} | ShareAlike (`CC-BY-SA-4.0`, post-`2024-07-04T00:00:00Z`) | Opt-in tutorial & documentation CPT |
| `sft_permissive` | `train` | {rc['sft_permissive']} | — | Permissive only (`0%` ShareAlike) | Source-signature implementation, compiler repair & verified translation |
| `rl_verifiable` | `train`, `validation` | {rl_counts['total']} (`{rl_counts['train']}` / `{rl_counts['validation']}`) | — | Permissive only (`rl_exclusive_cluster`) | `verl` / `TRL GRPOTrainer` Wasm zero-privilege RLVR |

## 2. Strict License Separation & Attribution

- **Permissive Partition (`cpt_permissive`, `sft_permissive`, `rl_verifiable`)**: Contains strictly permissive SPDX-verified upstream packages (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0`, `MIT-0`, `Zlib`, `BSL-1.0`, `Apache-2.0 WITH LLVM-exception`) with physical `LICENSE`/`NOTICE` verification and transitive copyleft dependency screening.
- **ShareAlike Documentation Partition (`cpt_docs_cc_by_sa`)**: Physically isolated configuration holding official `moonbit-docs` tutorials verified via dual `git log --follow` + `git blame` to have zero lines authored or committed prior to `2024-07-04T00:00:00Z`, licensed under `CC-BY-SA-4.0`.
- Full per-module copyright lines, `NOTICE` texts, and license attributions are archived in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## 3. Parquet Schemas

All shards are Zstd-compressed Parquet files sharing 9 provenance columns:
`id`, `repo_cluster_id`, `assigned_stage`, `source_repo`, `source_version_or_sha`, `spdx_license`, `moonc_version`, `quality_tier`, `sha256`.

- **`cpt_permissive` & `cpt_docs_cc_by_sa`**:
  - `text` (`string`), `doc_type` (`module_pack` | `literate_mbt_md` | `doc_markdown`), `fim_spans` (`list<struct<kind: string, start_byte: int32, end_byte: int32>>`), `token_count` (`int32`).
- **`sft_permissive`**:
  - `messages` (`list<struct<role: string, content: string>>`), `task_type` (`docstring_to_code` | `compiler_repair` | `verified_translation` | `code_to_test` | `semantic_bugfix` | `mbti_to_impl` | `config_migration`), `compile_verified` (`bool`), `test_verified` (`bool`).
- **`rl_verifiable`**:
  - `data_source` (`moonbit_corpus_rlvr` | `moonbit_corpus_rlvr_bugfix`), `rl_subsplit` (`rl_train` | `rl_val`), `prompt` (`list<struct<role: string, content: string>>`), `reward_model` (`struct<style: string, ground_truth: struct<task_id: string, target_file: string, expected_test_count: int32, public_tests: string, hidden_tests: string, scaffold_files: list<struct<key: string, value: string>>>>`), `scaffold_files` (`list<struct<key: string, value: string>>`), `target_file` (`string`), `public_tests` (`string`), `hidden_tests` (`string`), `expected_test_count` (`int32`), `reference_solution` (`string`).

## 4. Five-Layer Quality Assurance Summary

- **Toolchain Version**: `moonc {quality_report.moonc_version}`
- **Static Gates Passed (Layers 1–4)**: `{quality_report.passed_static_gates}` (`{len(quality_report.violations)}` violations)
- **Legacy `f!(...)` Bang Call Violations**: `{l1['legacy_bang_violation_count']}`
- **SFT Zero-Warning Compile Verification Rate**: `{sft_compile_pct:.1f}%`
- **Max Single Cluster Token Share (`cpt_permissive`)**: `{max_share_pct:.2f}%` (cap `<= {l3['anti_dominance_cap']['max_allowed_cluster_share'] * 100.0:.1f}%`)
- **Cross-Stage `(CPT ∪ SFT) ∩ RL` Cluster Overlap**: `{len(l3['dedup_and_isolation']['cross_stage_cluster_overlap'])}` clusters
- **Layer 5 Small-Model Proxy Validation Status**: `{l5['status']}`

See [`reports/quality_report.json`](reports/quality_report.json) and [`reports/spot_check_samples.md`](reports/spot_check_samples.md) for complete metrics and stratified human-review samples.
"""
    return body.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True)
class HfStagingConfig:
    """Configuration for local Hugging Face dataset staging and QA gating."""

    dataset_name: str = "moonbit-corpus"
    moonc_version: str | None = None
    audit_config: QualityAuditConfig = field(default_factory=QualityAuditConfig)
    require_passing_static_gates: bool = True
    allow_empty_splits: bool = False
    verify_after_write: bool = True


@dataclass(frozen=True)
class LocalStagingVerificationResult:
    """Outcome of `verify_local_hf_staging` across Polars and Hugging Face `datasets`."""

    staging_dir: Path
    passed: bool
    polars_row_counts: dict[str, dict[str, int]]
    hf_row_counts: dict[str, dict[str, int]]
    quality_report_passed_static_gates: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "staging_dir": str(self.staging_dir),
            "passed": self.passed,
            "polars_row_counts": self.polars_row_counts,
            "hf_row_counts": self.hf_row_counts,
            "quality_report_passed_static_gates": self.quality_report_passed_static_gates,
        }


@dataclass(frozen=True)
class HfStagingResult:
    """Summary and artifact paths produced by `stage_huggingface_dataset`."""

    staging_dir: Path
    shard_paths: dict[str, dict[str, Path]]
    readme_path: Path
    third_party_notices_path: Path
    rl_manifest_path: Path
    quality_report_path: Path
    spot_check_path: Path
    quality_report: QualityAuditReport
    verification: LocalStagingVerificationResult | None = None
    offline_mooncakes_bundle_path: Path | None = None
    offline_mooncakes_manifest_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.quality_report.passed_static_gates and (self.verification is None or self.verification.passed)),
            "staging_dir": str(self.staging_dir),
            "shard_paths": {
                cfg: {sp: str(p) for sp, p in splits.items()}
                for cfg, splits in self.shard_paths.items()
            },
            "readme_path": str(self.readme_path),
            "third_party_notices_path": str(self.third_party_notices_path),
            "rl_manifest_path": str(self.rl_manifest_path),
            "quality_report_path": str(self.quality_report_path),
            "spot_check_path": str(self.spot_check_path),
            "offline_mooncakes_bundle_path": (
                str(self.offline_mooncakes_bundle_path)
                if self.offline_mooncakes_bundle_path is not None
                else None
            ),
            "offline_mooncakes_manifest_path": (
                str(self.offline_mooncakes_manifest_path)
                if self.offline_mooncakes_manifest_path is not None
                else None
            ),
            "passed_static_gates": self.quality_report.passed_static_gates,
            "ready_for_public_release": self.quality_report.ready_for_public_release,
            "verification": self.verification.to_dict() if self.verification is not None else None,
        }


@dataclass(frozen=True)
class HfPublishResult:
    """Outcome of `publish_to_huggingface`."""

    repo_id: str
    private: bool
    dry_run: bool
    revision: str
    uploaded: bool
    commit_info: Any | None
    verification: LocalStagingVerificationResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.verification.passed and self.verification.quality_report_passed_static_gates),
            "repo_id": self.repo_id,
            "private": self.private,
            "dry_run": self.dry_run,
            "revision": self.revision,
            "uploaded": self.uploaded,
            "commit_info": str(self.commit_info) if self.commit_info is not None else None,
            "verification": self.verification.to_dict(),
        }


def _parse_readme_frontmatter(readme_path: Path) -> dict[str, Any]:
    if not readme_path.is_file():
        raise FileNotFoundError(f"Missing Dataset Card README.md: {readme_path}")
    raw = read_text_bom_safe(readme_path)
    if not raw.startswith("---\n"):
        raise ValueError(f"README.md missing opening YAML frontmatter delimiter: {readme_path}")
    end_idx = raw.find("\n---\n", 4)
    if end_idx == -1:
        raise ValueError(f"README.md missing closing YAML frontmatter delimiter: {readme_path}")
    frontmatter_str = raw[4:end_idx]
    parsed = yaml.safe_load(frontmatter_str)
    if not isinstance(parsed, dict):
        raise ValueError(f"README.md YAML frontmatter must parse to a dict: {readme_path}")
    return parsed


def export_offline_mooncakes_bundle(
    output_dir: Path,
    *,
    rl_verifiable: Sequence[RlvrTaskRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path,
    mooncakes_cache_dir: Path,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    bridge: MbtCoreBridge | None = None,
    license_policy: LicensePolicy | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    license_overrides: Mapping[str, str] | None = None,
) -> OfflineMooncakesBundleResult | None:
    """Package all whitelisted external deps referenced by `rl_verifiable` into `output_dir`.

    Returns `None` if `rl_verifiable` references zero external dependencies; otherwise
    writes `offline_mooncakes_bundle.tar.gz` and `offline_mooncakes_manifest.json` after
    enforcing `config_guard` zero hooks, permissive SPDX license gate, and optional
    `HoldoutDecontamIndex` decontamination.
    """
    rl_rows = [coerce_rl_record_for_hf(r) for r in _load_raw_rows(rl_verifiable)]
    referenced = collect_referenced_external_deps(rl_rows)
    if not referenced:
        return None
    return build_offline_mooncakes_bundle(
        output_dir,
        mooncakes_cache_dir=mooncakes_cache_dir,
        referenced_modules=referenced,
        allowed_external_deps=allowed_external_deps,
        bridge=bridge,
        license_policy=license_policy,
        decontam_index=decontam_index,
        license_overrides=license_overrides,
    )


def stage_huggingface_dataset(
    staging_dir: Path,
    *,
    cpt_permissive: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    cpt_docs_cc_by_sa: (
        Sequence[CptCorpusRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    sft_permissive: (
        Sequence[SftRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    rl_verifiable: (
        Sequence[RlvrTaskRecord | Mapping[str, Any]] | pa.Table | pl.DataFrame | Path
    ) = (),
    license_audits: Iterable[ModuleLicenseAudit] | None = None,
    config: HfStagingConfig | None = None,
    upstream_filter_summary: Mapping[str, Any] | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    proxy_report: Mapping[str, Any] | None = None,
    external_reports_dir: Path | None = None,
    license_policy: LicensePolicy | None = None,
    mooncakes_cache_dir: Path | None = None,
    allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    bridge: MbtCoreBridge | None = None,
) -> HfStagingResult:
    """Validate all 4 configurations, enforce license & 5-layer static QA gates, write Zstd
    Parquet shards, `rl_manifest.json`, `THIRD_PARTY_NOTICES.md`, `README.md`, and QA reports.
    """
    cfg = config or HfStagingConfig()
    active_policy = license_policy or load_license_policy()
    staging_resolved = Path(staging_dir).resolve()

    # 1. Normalize rows for all 4 configurations
    cpt_perm_rows = [_normalize_cpt_row(r) for r in _load_raw_rows(cpt_permissive)]
    cpt_docs_rows = [_normalize_cpt_row(r) for r in _load_raw_rows(cpt_docs_cc_by_sa)]
    sft_rows = [_normalize_sft_row(r) for r in _load_raw_rows(sft_permissive)]
    rl_hf_rows = [coerce_rl_record_for_hf(r) for r in _load_raw_rows(rl_verifiable)]

    rl_train_rows = [r for r in rl_hf_rows if r["rl_subsplit"] == "rl_train"]
    rl_val_rows = [r for r in rl_hf_rows if r["rl_subsplit"] == "rl_val"]

    if not cfg.allow_empty_splits:
        empty_splits: list[str] = []
        if not cpt_perm_rows:
            empty_splits.append("cpt_permissive/train")
        if not cpt_docs_rows:
            empty_splits.append("cpt_docs_cc_by_sa/train")
        if not sft_rows:
            empty_splits.append("sft_permissive/train")
        if not rl_train_rows:
            empty_splits.append("rl_verifiable/train (rl_train)")
        if not rl_val_rows:
            empty_splits.append("rl_verifiable/validation (rl_val)")
        if empty_splits:
            raise ValueError(
                f"Refusing to stage dataset with empty split(s) {empty_splits}; "
                "Hugging Face `datasets` Parquet reader requires >= 1 row per active shard."
            )

    # 2. Enforce strict SPDX license & partition boundaries BEFORE touching disk
    validate_config_licenses("cpt_permissive", cpt_perm_rows, policy=active_policy)
    validate_config_licenses("cpt_docs_cc_by_sa", cpt_docs_rows, policy=active_policy)
    validate_config_licenses("sft_permissive", sft_rows, policy=active_policy)
    validate_config_licenses("rl_verifiable", rl_hf_rows, policy=active_policy)

    # 3. Run full 5-Layer Quality Assurance Audit BEFORE writing shards
    quality_report = build_quality_report(
        cpt_permissive=cpt_perm_rows,
        cpt_docs_cc_by_sa=cpt_docs_rows,
        sft_permissive=sft_rows,
        rl_verifiable=rl_hf_rows,
        config=cfg.audit_config,
        upstream_filter_summary=upstream_filter_summary,
        decontam_index=decontam_index,
        proxy_report=proxy_report,
        moonc_version=cfg.moonc_version,
    )

    if cfg.require_passing_static_gates and not quality_report.passed_static_gates:
        joined_v = "; ".join(quality_report.violations)
        raise ValueError(
            f"Refusing to export non-compliant corpus to {staging_resolved}: "
            f"failed static QA gates ({len(quality_report.violations)} violation(s)): {joined_v}"
        )

    # Double-assert `cpt_permissive` 8% token cap when enforced by `audit_config`
    if cpt_perm_rows and cfg.audit_config.enforce_cap_on_small_sample:
        # Construct lightweight views with `.repo_cluster_id` and `.token_count`
        @dataclass(frozen=True)
        class _CapRow:
            repo_cluster_id: str
            token_count: int

        assert_cluster_token_cap(
            [
                _CapRow(r["repo_cluster_id"], int(r["token_count"]))  # type: ignore[arg-type]
                for r in cpt_perm_rows
            ],
            max_single_cluster_token_share=cfg.audit_config.max_single_cluster_token_share,
        )

    # 4. Build typed PyArrow tables and write Zstd-compressed Parquet shards
    staging_resolved.mkdir(parents=True, exist_ok=True)

    def _build_typed_table(rows: list[dict[str, Any]], schema: pa.Schema) -> pa.Table:
        if not rows:
            return pa.Table.from_pydict(
                {f.name: pa.array([], type=f.type) for f in schema},
                schema=schema,
            )
        return pa.Table.from_pylist(rows, schema=schema)

    tables_to_write: dict[str, dict[str, pa.Table]] = {
        "cpt_permissive": {
            "train": _build_typed_table(cpt_perm_rows, CPT_PARQUET_ARROW_SCHEMA),
        },
        "cpt_docs_cc_by_sa": {
            "train": _build_typed_table(cpt_docs_rows, CPT_PARQUET_ARROW_SCHEMA),
        },
        "sft_permissive": {
            "train": _build_typed_table(sft_rows, SFT_PERMISSIVE_ARROW_SCHEMA),
        },
        "rl_verifiable": {
            "train": _build_typed_table(rl_train_rows, HF_RL_VERIFIABLE_ARROW_SCHEMA),
            "validation": _build_typed_table(rl_val_rows, HF_RL_VERIFIABLE_ARROW_SCHEMA),
        },
    }

    shard_paths: dict[str, dict[str, Path]] = {}
    for cfg_name, split_tables in tables_to_write.items():
        shard_paths[cfg_name] = {}
        for split_name, pa_tbl in split_tables.items():
            rel_p = _EXPECTED_SHARD_REL_PATHS[cfg_name][split_name]
            out_p = staging_resolved / rel_p
            out_p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa_tbl, out_p, compression="zstd")
            shard_paths[cfg_name][split_name] = out_p

    # 5. Optional offline `.mooncakes/` dependency bundle + `rl_verifiable/rl_manifest.json`
    bundle_res: OfflineMooncakesBundleResult | None = None
    if mooncakes_cache_dir is not None and rl_hf_rows:
        referenced_ext = collect_referenced_external_deps(rl_hf_rows)
        if referenced_ext:
            bundle_res = build_offline_mooncakes_bundle(
                staging_resolved / "rl_verifiable",
                mooncakes_cache_dir=mooncakes_cache_dir,
                referenced_modules=referenced_ext,
                allowed_external_deps=allowed_external_deps,
                bridge=bridge,
                license_policy=active_policy,
                decontam_index=decontam_index,
            )

    rl_clusters_sorted = sorted({r["repo_cluster_id"] for r in rl_hf_rows})
    rl_ds_counts: dict[str, int] = {}
    for r in rl_hf_rows:
        ds_val = str(r.get("data_source") or RLVR_DATA_SOURCE)
        rl_ds_counts[ds_val] = rl_ds_counts.get(ds_val, 0) + 1
    rl_manifest_payload: dict[str, Any] = {
        "stage": "rl",
        "data_source": RLVR_DATA_SOURCE,
        "task_counts_by_data_source": dict(sorted(rl_ds_counts.items())),
        "moonc_version": quality_report.moonc_version or detect_live_moonc_version(),
        "arrow_scaffold_representation": "list<struct<key: string, value: string>>",
        "total_tasks": len(rl_hf_rows),
        "exclusive_cluster_count": len(rl_clusters_sorted),
        "exclusive_cluster_ids": rl_clusters_sorted,
        "train_val_ids_disjoint": (
            len(
                {r["id"] for r in rl_train_rows}
                & {r["id"] for r in rl_val_rows}
            )
            == 0
        ),
        "splits": {
            "train": {
                "rl_subsplit": "rl_train",
                "count": len(rl_train_rows),
                "file": "train-00000-of-00001.parquet",
            },
            "validation": {
                "rl_subsplit": "rl_val",
                "count": len(rl_val_rows),
                "file": "validation-00000-of-00001.parquet",
            },
        },
    }
    if bundle_res is not None:
        rl_manifest_payload["offline_mooncakes_bundle"] = {
            "bundle_file": OFFLINE_BUNDLE_FILENAME,
            "manifest_file": OFFLINE_MANIFEST_FILENAME,
            "bundle_sha256": bundle_res.bundle_sha256,
            "module_count": len(bundle_res.modules),
            "modules": [m["module"] for m in bundle_res.modules],
        }
    rl_manifest_path = staging_resolved / "rl_verifiable" / "rl_manifest.json"
    write_text_lf_nobom(
        rl_manifest_path,
        json.dumps(rl_manifest_payload, ensure_ascii=False, indent=2) + "\n",
    )

    # 6. Write `THIRD_PARTY_NOTICES.md` (including any bundled offline `.mooncakes/` deps)
    merged_audits_in: list[ModuleLicenseAudit] = list(license_audits) if license_audits is not None else []
    if bundle_res is not None:
        merged_audits_in.extend(bundle_res.license_audits)
    notices_md = build_merged_third_party_notices(
        license_audits=merged_audits_in if merged_audits_in else None,
        shard_rows_by_config={
            "cpt_permissive": cpt_perm_rows,
            "cpt_docs_cc_by_sa": cpt_docs_rows,
            "sft_permissive": sft_rows,
            "rl_verifiable": rl_hf_rows,
        },
        policy=active_policy,
    )
    notices_path = staging_resolved / "THIRD_PARTY_NOTICES.md"
    write_text_lf_nobom(notices_path, notices_md)

    # 7. Write `reports/quality_report.json` and `reports/spot_check_samples.md`
    reports_dir = staging_resolved / "reports"
    quality_report_path = write_quality_report(
        reports_dir / "quality_report.json",
        quality_report,
    )
    spot_check_path = write_spot_check_markdown(
        reports_dir / "spot_check_samples.md",
        cpt_permissive=cpt_perm_rows,
        cpt_docs_cc_by_sa=cpt_docs_rows,
        sft_permissive=sft_rows,
        rl_verifiable=rl_hf_rows,
        sample_per_group=cfg.audit_config.spot_check_sample_per_group,
        seed=cfg.audit_config.spot_check_seed,
    )

    if external_reports_dir is not None:
        ext_dir = Path(external_reports_dir).resolve()
        if ext_dir != reports_dir:
            write_quality_report(ext_dir / "quality_report.json", quality_report)
            write_text_lf_nobom(
                ext_dir / "spot_check_samples.md",
                read_text_bom_safe(spot_check_path),
            )

    # 8. Write `README.md` Dataset Card
    active_configs = [
        c
        for c in HF_CONFIG_NAMES
        if all(tbl.num_rows > 0 for tbl in tables_to_write[c].values())
    ]
    readme_text = render_dataset_card(
        quality_report=quality_report,
        dataset_name=cfg.dataset_name,
        included_configs=active_configs if cfg.allow_empty_splits else HF_CONFIG_NAMES,
    )
    readme_path = staging_resolved / "README.md"
    write_text_lf_nobom(readme_path, readme_text)

    verification: LocalStagingVerificationResult | None = None
    if cfg.verify_after_write:
        verification = verify_local_hf_staging(staging_resolved)

    return HfStagingResult(
        staging_dir=staging_resolved,
        shard_paths=shard_paths,
        readme_path=readme_path,
        third_party_notices_path=notices_path,
        rl_manifest_path=rl_manifest_path,
        quality_report_path=quality_report_path,
        spot_check_path=spot_check_path,
        quality_report=quality_report,
        verification=verification,
        offline_mooncakes_bundle_path=bundle_res.bundle_path if bundle_res is not None else None,
        offline_mooncakes_manifest_path=bundle_res.manifest_path if bundle_res is not None else None,
    )


export_hf_staging = stage_huggingface_dataset


def verify_local_hf_staging(
    staging_dir: Path,
    *,
    cache_dir: Path | None = None,
    license_policy: LicensePolicy | None = None,
) -> LocalStagingVerificationResult:
    """Verify a staged Hugging Face dataset directory end-to-end:
      1. Metadata & report files exist and parse (`README.md`, `THIRD_PARTY_NOTICES.md`,
         `rl_verifiable/rl_manifest.json`, `reports/quality_report.json`,
         `reports/spot_check_samples.md`).
      2. Every Parquet shard loads cleanly via `polars.read_parquet` with exact expected
         column names, Arrow types (including `HF_KEY_VALUE_LIST_TYPE` on `rl_verifiable`),
         and license invariants.
      3. Every config in `HF_CONFIG_NAMES` loads cleanly via
         `datasets.load_dataset(str(staging_dir), config_name)` with matching split row counts.
    """
    staging_resolved = Path(staging_dir).resolve()
    if not staging_resolved.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {staging_resolved}")

    readme_path = staging_resolved / "README.md"
    notices_path = staging_resolved / "THIRD_PARTY_NOTICES.md"
    rl_manifest_path = staging_resolved / "rl_verifiable" / "rl_manifest.json"
    qr_path = staging_resolved / "reports" / "quality_report.json"
    spot_path = staging_resolved / "reports" / "spot_check_samples.md"

    for req_file in (readme_path, notices_path, rl_manifest_path, qr_path, spot_path):
        if not req_file.is_file():
            raise FileNotFoundError(
                f"Missing required staging artifact in {staging_resolved}: {req_file.name} ({req_file})"
            )

    frontmatter = _parse_readme_frontmatter(readme_path)
    fm_configs = frontmatter.get("configs")
    if not isinstance(fm_configs, list) or not fm_configs:
        raise ValueError("README.md frontmatter missing non-empty 'configs' list")
    declared_cfg_names = [
        str(c.get("config_name") or "") for c in fm_configs if isinstance(c, Mapping)
    ]

    rl_manifest = json.loads(read_text_bom_safe(rl_manifest_path))
    qr_data = json.loads(read_text_bom_safe(qr_path))
    if not isinstance(qr_data, dict) or "passed_static_gates" not in qr_data:
        raise ValueError(f"Malformed quality_report.json: {qr_path}")

    active_policy = license_policy or load_license_policy()
    polars_counts: dict[str, dict[str, int]] = {}

    # 1. Verify every Parquet shard with PyArrow schema + Polars + license check
    for cfg_name in HF_CONFIG_NAMES:
        expected_schema = _EXPECTED_SCHEMA_BY_CONFIG[cfg_name]
        expected_cols = [f.name for f in expected_schema]
        polars_counts[cfg_name] = {}

        expected_files = sorted(
            (staging_resolved / rel_p).resolve()
            for rel_p in _EXPECTED_SHARD_REL_PATHS[cfg_name].values()
        )
        actual_files = sorted(
            p.resolve() for p in (staging_resolved / cfg_name).rglob("*.parquet")
        )
        if actual_files != expected_files:
            raise ValueError(
                f"Unexpected or stale Parquet file(s) in {staging_resolved / cfg_name}: "
                f"expected {[p.name for p in expected_files]}, got {[p.name for p in actual_files]}"
            )

        for split_name, rel_p in _EXPECTED_SHARD_REL_PATHS[cfg_name].items():
            shard_file = staging_resolved / rel_p
            if not shard_file.is_file():
                raise FileNotFoundError(f"Missing Parquet shard: {shard_file}")

            actual_pa_schema = pq.read_schema(shard_file)
            if list(actual_pa_schema.names) != expected_cols:
                raise ValueError(
                    f"Schema column mismatch in {shard_file}: expected {expected_cols}, "
                    f"got {list(actual_pa_schema.names)}"
                )
            if cfg_name == "rl_verifiable":
                sf_field = actual_pa_schema.field("scaffold_files")
                if pa.types.is_map(sf_field.type):
                    raise ValueError(
                        f"Parquet shard {shard_file} uses Arrow map<string, string> for "
                        "scaffold_files, which breaks datasets.load_dataset!"
                    )

            df = pl.read_parquet(shard_file)
            if list(df.columns) != expected_cols:
                raise ValueError(
                    f"Polars column mismatch in {shard_file}: expected {expected_cols}, "
                    f"got {list(df.columns)}"
                )
            polars_counts[cfg_name][split_name] = df.height
            validate_config_licenses(cfg_name, df.to_dicts(), policy=active_policy)

    if (
        polars_counts["rl_verifiable"]["train"]
        != int(rl_manifest["splits"]["train"]["count"])
        or polars_counts["rl_verifiable"]["validation"]
        != int(rl_manifest["splits"]["validation"]["count"])
    ):
        raise ValueError(
            "rl_verifiable Parquet row counts do not match rl_manifest.json split counts"
        )

    bundle_file = staging_resolved / "rl_verifiable" / OFFLINE_BUNDLE_FILENAME
    bundle_manifest_file = staging_resolved / "rl_verifiable" / OFFLINE_MANIFEST_FILENAME
    if bundle_file.is_file() or bundle_manifest_file.is_file():
        if not (bundle_file.is_file() and bundle_manifest_file.is_file()):
            raise FileNotFoundError(
                f"Incomplete offline mooncakes artifacts in {staging_resolved / 'rl_verifiable'}: "
                f"both {OFFLINE_BUNDLE_FILENAME} and {OFFLINE_MANIFEST_FILENAME} are required."
            )
        bm = json.loads(read_text_bom_safe(bundle_manifest_file))
        expected_bundle_sha = str(bm.get("bundle_sha256") or "").strip().lower()
        actual_bundle_sha = sha256_file(bundle_file).lower()
        if not expected_bundle_sha or expected_bundle_sha != actual_bundle_sha:
            raise ValueError(
                f"SHA-256 mismatch on {bundle_file.name}: manifest={expected_bundle_sha!r}, "
                f"actual={actual_bundle_sha!r}"
            )

    # 2. Verify every declared config via `datasets.load_dataset(str(staging_dir), config_name)`
    configs_to_load = (
        list(HF_CONFIG_NAMES)
        if set(declared_cfg_names) == set(HF_CONFIG_NAMES)
        else declared_cfg_names
    )
    hf_counts: dict[str, dict[str, int]] = {}

    created_temp_cache: Path | None = None
    if cache_dir is None:
        created_temp_cache = Path(tempfile.mkdtemp(prefix="mbcorpus_hf_verify_cache_"))
        effective_cache_dir = created_temp_cache
    else:
        effective_cache_dir = Path(cache_dir).resolve()
        effective_cache_dir.mkdir(parents=True, exist_ok=True)

    was_pbar_enabled = datasets.is_progress_bar_enabled()
    datasets.disable_progress_bars()
    try:
        for cfg_name in configs_to_load:
            expected_cols = [f.name for f in _EXPECTED_SCHEMA_BY_CONFIG[cfg_name]]
            ds_dict = datasets.load_dataset(
                str(staging_resolved),
                cfg_name,
                cache_dir=str(effective_cache_dir),
            )
            expected_splits = list(_EXPECTED_SHARD_REL_PATHS[cfg_name].keys())
            if sorted(ds_dict.keys()) != sorted(expected_splits):
                raise ValueError(
                    f"HF datasets split mismatch for {cfg_name!r}: "
                    f"expected {expected_splits}, got {list(ds_dict.keys())}"
                )
            hf_counts[cfg_name] = {}
            for sp_name in expected_splits:
                sp_ds = ds_dict[sp_name]
                if list(sp_ds.column_names) != expected_cols:
                    raise ValueError(
                        f"HF datasets column mismatch for {cfg_name}/{sp_name}: "
                        f"expected {expected_cols}, got {list(sp_ds.column_names)}"
                    )
                hf_len = len(sp_ds)
                hf_counts[cfg_name][sp_name] = hf_len
                if hf_len != polars_counts[cfg_name][sp_name]:
                    raise ValueError(
                        f"Row count mismatch between HF datasets ({hf_len}) and Polars "
                        f"({polars_counts[cfg_name][sp_name]}) for {cfg_name}/{sp_name}"
                    )
            del ds_dict
    finally:
        if was_pbar_enabled:
            datasets.enable_progress_bars()
        gc.collect()
        if created_temp_cache is not None:
            force_rmtree(created_temp_cache)

    return LocalStagingVerificationResult(
        staging_dir=staging_resolved,
        passed=True,
        polars_row_counts=polars_counts,
        hf_row_counts=hf_counts,
        quality_report_passed_static_gates=bool(qr_data.get("passed_static_gates", False)),
    )


def publish_to_huggingface(
    staging_dir: Path,
    repo_id: str,
    *,
    private: bool = True,
    token: str | None = None,
    revision: str = "main",
    commit_message: str = "Upload verified MoonBit 1.0 training corpus",
    dry_run: bool = False,
    api: HfApi | Any = None,
    allow_public_without_proxy: bool = False,
    audit_config: QualityAuditConfig | None = None,
) -> HfPublishResult:
    """Verify local staging integrity + static QA gates, then publish to Hugging Face Hub.

    Defaults to `private=True`. Refuses to upload if `quality_report.json` has
    `passed_static_gates != True` or if re-auditing the staged Parquet shards detects
    post-staging tampering.
    """
    clean_repo_id = repo_id.strip()
    if not clean_repo_id or "/" not in clean_repo_id:
        raise ValueError(
            f"repo_id must be a valid 'namespace/dataset_name' identifier, got {repo_id!r}"
        )

    staging_resolved = Path(staging_dir).resolve()
    verification = verify_local_hf_staging(staging_resolved)

    qr_path = staging_resolved / "reports" / "quality_report.json"
    qr_payload = json.loads(read_text_bom_safe(qr_path))
    if qr_payload.get("passed_static_gates") is not True:
        raise ValueError(
            f"Refusing to publish {staging_resolved} to Hugging Face Hub: "
            f"quality_report.json has passed_static_gates={qr_payload.get('passed_static_gates')!r} "
            f"(violations={qr_payload.get('violations')!r})"
        )
    if qr_payload.get("violations"):
        raise ValueError(
            f"Refusing to publish {staging_resolved}: quality_report.json contains non-empty "
            f"violations={qr_payload.get('violations')!r}"
        )

    # Re-audit actual Parquet shards on disk using strict production defaults (unless `audit_config`
    # was explicitly passed in Python) so tampering `quality_report.json` thresholds cannot weaken gates!
    effective_audit_cfg = audit_config or QualityAuditConfig()
    live_audit = build_quality_report(
        cpt_permissive=staging_resolved / "cpt_permissive",
        cpt_docs_cc_by_sa=staging_resolved / "cpt_docs_cc_by_sa",
        sft_permissive=staging_resolved / "sft_permissive",
        rl_verifiable=staging_resolved / "rl_verifiable",
        config=effective_audit_cfg,
    )
    if not live_audit.passed_static_gates:
        raise ValueError(
            f"Refusing to publish tampered staging directory {staging_resolved}: "
            f"live shard audit failed static gates: {list(live_audit.violations)}"
        )

    if not private and not allow_public_without_proxy:
        l5_status = (
            qr_payload.get("layer5_proxy_validation", {}).get("status")
            if isinstance(qr_payload.get("layer5_proxy_validation"), Mapping)
            else None
        )
        if l5_status != "passed":
            raise ValueError(
                "Refusing public Hub upload (private=False) while Layer 5 small-model "
                f"proxy validation status is {l5_status!r} (expected 'passed')."
            )

    if dry_run:
        return HfPublishResult(
            repo_id=clean_repo_id,
            private=private,
            dry_run=True,
            revision=revision,
            uploaded=False,
            commit_info=None,
            verification=verification,
        )

    active_api = api if api is not None else HfApi(token=token)
    active_api.create_repo(
        repo_id=clean_repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
        token=token,
    )
    commit_info = active_api.upload_folder(
        repo_id=clean_repo_id,
        repo_type="dataset",
        folder_path=str(staging_resolved),
        path_in_repo="",
        revision=revision,
        commit_message=commit_message,
        token=token,
    )
    return HfPublishResult(
        repo_id=clean_repo_id,
        private=private,
        dry_run=False,
        revision=revision,
        uploaded=True,
        commit_info=commit_info,
        verification=verification,
    )


def export_and_publish_hf_dataset(
    *,
    staging_dir: Path,
    parquet_dir: Path | None = None,
    repo_id: str | None = None,
    private: bool = True,
    dry_run: bool = False,
    external_reports_dir: Path | None = None,
    proxy_report_path: Path | None = None,
    api: HfApi | Any = None,
    token: str | None = None,
    allow_public_without_proxy: bool = False,
    mooncakes_cache_dir: Path | None = None,
    allowed_external_deps: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Unified CLI/orchestration entrypoint: optionally stages from `parquet_dir` into
    `staging_dir`, verifies all local shards & static QA gates, and publishes (or dry-runs)
    to Hugging Face Hub.
    """
    staging_resolved = Path(staging_dir).resolve()
    loaded_proxy: Mapping[str, Any] | None = None
    if proxy_report_path is not None:
        loaded_proxy = json.loads(read_text_bom_safe(Path(proxy_report_path).resolve()))

    staged_res: HfStagingResult | None = None
    if parquet_dir is not None:
        raw_root = Path(parquet_dir).resolve()
        staged_res = stage_huggingface_dataset(
            staging_resolved,
            cpt_permissive=raw_root / "cpt_permissive",
            cpt_docs_cc_by_sa=raw_root / "cpt_docs_cc_by_sa",
            sft_permissive=raw_root / "sft_permissive",
            rl_verifiable=raw_root / "rl_verifiable",
            proxy_report=loaded_proxy,
            external_reports_dir=external_reports_dir,
            mooncakes_cache_dir=mooncakes_cache_dir,
            allowed_external_deps=allowed_external_deps,
        )

    clean_repo = (repo_id or "").strip()
    if dry_run and not clean_repo:
        verification = verify_local_hf_staging(staging_resolved)
        live_audit = build_quality_report(
            cpt_permissive=staging_resolved / "cpt_permissive",
            cpt_docs_cc_by_sa=staging_resolved / "cpt_docs_cc_by_sa",
            sft_permissive=staging_resolved / "sft_permissive",
            rl_verifiable=staging_resolved / "rl_verifiable",
            config=QualityAuditConfig(),
            proxy_report=loaded_proxy,
        )
        if not live_audit.passed_static_gates:
            raise ValueError(
                f"Dry-run verification failed static QA gates in {staging_resolved}: "
                f"{list(live_audit.violations)}"
            )
        return {
            "ok": True,
            "staging_dir": str(staging_resolved),
            "repo_id": None,
            "private": private,
            "dry_run": True,
            "uploaded": False,
            "staged": staged_res.to_dict() if staged_res is not None else None,
            "verification": verification.to_dict(),
        }

    pub_res = publish_to_huggingface(
        staging_resolved,
        clean_repo,
        private=private,
        token=token,
        dry_run=dry_run,
        api=api,
        allow_public_without_proxy=allow_public_without_proxy,
    )
    out = pub_res.to_dict()
    if staged_res is not None:
        out["staged"] = staged_res.to_dict()
    return out


__all__ = [
    "HF_CONFIG_NAMES",
    "HF_KEY_VALUE_ITEM_TYPE",
    "HF_KEY_VALUE_LIST_TYPE",
    "HF_RL_VERIFIABLE_ARROW_SCHEMA",
    "HfPublishResult",
    "HfStagingConfig",
    "HfStagingResult",
    "LocalStagingVerificationResult",
    "build_merged_third_party_notices",
    "coerce_rl_record_for_hf",
    "convert_rl_to_hf_arrow_table",
    "dict_to_hf_kv_list",
    "export_and_publish_hf_dataset",
    "export_hf_staging",
    "export_offline_mooncakes_bundle",
    "publish_to_huggingface",
    "render_dataset_card",
    "stage_huggingface_dataset",
    "validate_config_licenses",
    "verify_local_hf_staging",
]
