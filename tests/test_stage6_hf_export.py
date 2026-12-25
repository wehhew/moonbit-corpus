"""Stage 6 verification suite: 5-Layer Quality Assurance auditor, Hugging Face multi-config
Parquet staging (`HF_RL_VERIFIABLE_ARROW_SCHEMA`), live `datasets.load_dataset` & `polars`
round-trips, `reward_server.compute_score` seam integration, negative gates, and `HfApi` upload.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any
import warnings

import datasets
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from mbcorpus.builders.cpt_builder import (
    CptCorpusRecord,
    DEFAULT_MOONC_VERSION,
    estimate_code_tokens,
    extract_fim_spans_python,
)
from mbcorpus.builders.rl_builder import (
    RLVR_DATA_SOURCE,
    RLVR_SYSTEM_PROMPT,
    RLVR_TASK_ARROW_SCHEMA,
    RlBuildBatchResult,
    RlvrTaskRecord,
    write_rlvr_parquet,
)
from mbcorpus.builders.sft_builder import (
    SYSTEM_PROMPT_COMPILER_REPAIR,
    SYSTEM_PROMPT_DOCSTRING_TO_CODE,
    SYSTEM_PROMPT_VERIFIED_TRANSLATION,
    SftRecord,
)
from mbcorpus.export.hf_exporter import (
    HF_CONFIG_NAMES,
    HF_RL_VERIFIABLE_ARROW_SCHEMA,
    HfStagingConfig,
    convert_rl_to_hf_arrow_table,
    publish_to_huggingface,
    stage_huggingface_dataset,
    verify_local_hf_staging,
)
from mbcorpus.io_utils import read_text_bom_safe, sha256_bytes, write_text_lf_nobom
from mbcorpus.mbt_bridge import find_moon_binaries
from mbcorpus.quality.audit_report import (
    CORE_SYNTAX_FEATURES,
    QualityAuditConfig,
    build_quality_report,
    generate_spot_check_markdown,
)
from mbcorpus.quality.decontaminate import DecontamPolicy, HoldoutDecontamIndex
from mbcorpus.quality.license_gate import ModuleLicenseAudit
from mbcorpus.rl_verifier.reward_server import (
    BackendExecutionOutcome,
    RewardVerifierConfig,
    RlvrRewardVerifier,
    compute_score,
)

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon_toolchain()


# ---------------------------------------------------------------------------
# Rich deterministic fixture builders covering all 4 configs & 19 syntax features
# ---------------------------------------------------------------------------

_RICH_SYNTAX_VARIETY_SNIPPETS: tuple[str, ...] = (
    # 0: struct + labeled_optional_params + match_is_guard + defer_errdefer
    (
        "///|\n"
        "pub struct CounterConfig {\n"
        "  step : Int\n"
        "  max_val : Int\n"
        "}\n\n"
        "///|\n"
        "pub fn advance(cfg~ : CounterConfig, bonus? : Int = 0) -> Int {\n"
        "  guard cfg.step > 0 else { return 0 }\n"
        "  let next = cfg.step + bonus\n"
        "  if next is 0 {\n"
        "    0\n"
        "  } else {\n"
        "    match next > cfg.max_val {\n"
        "      true => cfg.max_val\n"
        "      false => next\n"
        "    }\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "pub async fn refresh_counter(cfg~ : CounterConfig) -> Int {\n"
        "  defer ignore(cfg.step)\n"
        "  advance(cfg~)\n"
        "}\n"
    ),
    # 1: enum + type_newtype + trait_impl + extend_trait
    (
        "///|\n"
        "pub type TokenId(Int)\n\n"
        "///|\n"
        "pub enum ExprNode {\n"
        "  Lit(Int)\n"
        "  Add(ExprNode, ExprNode)\n"
        "}\n\n"
        "///|\n"
        "pub trait Evaluable {\n"
        "  eval_node(Self) -> Int\n"
        "}\n\n"
        "///|\n"
        "pub impl Evaluable for ExprNode with eval_node(self) -> Int {\n"
        "  match self {\n"
        "    Lit(v) => v\n"
        "    Add(lhs, rhs) => lhs.eval_node() + rhs.eval_node()\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "pub extend ExprNode with Evaluable::{eval_node}\n\n"
        "///|\n"
        "pub fn view_widths(s : StringView, b : BytesView, xs : ArrayView[Int]) -> Int {\n"
        "  ignore(s)\n"
        "  ignore(b)\n"
        "  xs.length()\n"
        "}\n"
    ),
    # 2: pub_using + suberror_raise + try_catch + declare_ffi
    (
        "///|\n"
        "pub using @buffer {type Buffer}\n\n"
        "///|\n"
        "declare pub fn budget_probe_hook(n : Int) -> Int\n\n"
        "///|\n"
        "pub suberror ParseLimitError {\n"
        "  TooLarge(Int)\n"
        "}\n\n"
        "///|\n"
        "pub fn check_budget(n : Int) -> Int raise ParseLimitError {\n"
        "  if n > 1024 {\n"
        "    raise TooLarge(n)\n"
        "  }\n"
        "  n * 2\n"
        "}\n\n"
        "///|\n"
        "pub fn safe_budget(n : Int) -> Int noraise {\n"
        "  check_budget(n) catch {\n"
        "    TooLarge(_) => 1024\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "pub fn probe_result(n : Int) -> Result[Int, ParseLimitError] {\n"
        "  try? check_budget(n)\n"
        "}\n\n"
        "///|\n"
        "pub fn scan_budget_tokens(src : String) -> Int {\n"
        "  lexmatch src {\n"
        "    _ => 0\n"
        "  }\n"
        "}\n"
    ),
    # 3: for_in_loop + test_inspect_quickcheck + proof_contract
    (
        "///|\n"
        "pub fn prefix_totals(xs : Array[Int]) -> Array[Int] {\n"
        "  let out : Array[Int] = []\n"
        "  let mut running = 0\n"
        "  for item in xs {\n"
        "    running += item\n"
        "    out.push(running)\n"
        "  }\n"
        "  proof_assert out.length() == xs.length()\n"
        "  let adjusted = loop (0, running) {\n"
        "    (idx, acc) => if idx >= 1 { break acc } else { continue (idx + 1, acc) }\n"
        "  }\n"
        "  ignore(adjusted)\n"
        "  out\n"
        "}\n\n"
        "///|\n"
        'test "prefix_totals_snapshot_and_qc" {\n'
        '  inspect(prefix_totals([1, 2, 3]), content="[1, 3, 6]")\n'
        "  let _ = @quickcheck.samples(5)\n"
        "}\n\n"
        "///|\n"
        'async test "prefix_totals_async_smoke" {\n'
        "  ignore(prefix_totals([1]))\n"
        "}\n"
    ),
)


def _make_cpt_permissive_records(num_clusters: int = 15) -> list[CptCorpusRecord]:
    """Create `num_clusters` distinct `cpt_permissive` module packs, each strictly <= 8% token share."""
    records: list[CptCorpusRecord] = []
    licenses = ("Apache-2.0", "MIT", "BSD-3-Clause", "ISC", "Zlib")
    for idx in range(num_clusters):
        mod_slug = f"org_{idx:02d}/pkg_{idx:02d}"
        snippet = _RICH_SYNTAX_VARIETY_SNIPPETS[idx % len(_RICH_SYNTAX_VARIETY_SNIPPETS)]
        mbti_segment = (
            "// === File: pkg.generated.mbti ===\n"
            f'package "{mod_slug}"\n'
            "// Values\n"
            "pub fn helper_entry(Int) -> Int\n"
        )
        mbt_header = "// === File: lib.mbt ===\n"
        mod_header = (
            "// === File: moon.mod ===\n"
            f'name = "{mod_slug}"\n'
            'version = "0.2.0"\n'
            "\n"
        )
        # Keep token counts nearly uniform across all 15 clusters (~6.67% each < 8.0%)
        unique_fn = (
            f"///|\n"
            f"pub fn cluster_entry_{idx:02d}(x : Int) -> Int {{\n"
            f"  x + {idx + 1}\n"
            f"}}\n"
        )
        mbt_body = snippet + "\n" + unique_fn
        full_text = mod_header + mbti_segment + "\n" + mbt_header + mbt_body

        prefix_bytes = len((mod_header + mbti_segment + "\n" + mbt_header).encode("utf-8"))
        rebased_spans = [
            {
                "kind": sp["kind"],
                "start_byte": prefix_bytes + int(sp["start_byte"]),
                "end_byte": prefix_bytes + int(sp["end_byte"]),
            }
            for sp in extract_fim_spans_python(mbt_body)
        ]
        tier = "tier1_verified" if idx % 3 != 2 else "tier2_migrated"
        tok_cnt = estimate_code_tokens(full_text)
        digest = sha256_bytes(full_text.encode("utf-8"))

        records.append(
            CptCorpusRecord(
                id=f"cpt_mod:{mod_slug}",
                repo_cluster_id=f"cpt_cluster_{idx:02d}",
                assigned_stage="cpt",
                source_repo=mod_slug,
                source_version_or_sha=f"0.2.{idx}",
                spdx_license=licenses[idx % len(licenses)],
                moonc_version=DEFAULT_MOONC_VERSION,
                quality_tier=tier,
                sha256=digest,
                text=full_text,
                doc_type="module_pack",
                fim_spans=tuple(rebased_spans),
                token_count=tok_cnt,
            )
        )
    return records


def _make_cpt_docs_records() -> list[CptCorpusRecord]:
    """Create `CC-BY-SA-4.0` tutorial records (including >1000-char Markdown prose line outside fences)."""
    long_prose_paragraph = "MoonBit 1.0 structured error handling guide. " * 28  # > 1,200 chars prose!
    md_doc = (
        "# MoonBit 1.0 Error Handling Tutorial\n\n"
        f"{long_prose_paragraph}\n\n"
        "```moonbit\n"
        "pub suberror DivError {\n"
        "  DivideByZero\n"
        "}\n\n"
        "pub fn checked_div(lhs : Int, rhs : Int) -> Int raise DivError {\n"
        "  if rhs == 0 {\n"
        "    raise DivideByZero\n"
        "  }\n"
        "  lhs / rhs\n"
        "}\n"
        "```\n"
    )
    lit_doc = (
        "# Literate Array Fold\n\n"
        "```moonbit\n"
        "pub fn sum_squares(items : Array[Int]) -> Int {\n"
        "  let mut total = 0\n"
        "  for v in items {\n"
        "    total += v * v\n"
        "  }\n"
        "  total\n"
        "}\n"
        "```\n"
    )
    out: list[CptCorpusRecord] = []
    for idx, (doc_id, dtype, txt) in enumerate(
        [
            ("cpt_doc:error_handling", "doc_markdown", md_doc),
            ("cpt_doc:literate_fold", "literate_mbt_md", lit_doc),
        ]
    ):
        out.append(
            CptCorpusRecord(
                id=doc_id,
                repo_cluster_id="cpt_docs_official_cluster",
                assigned_stage="cpt",
                source_repo="moonbitlang/moonbit-docs",
                source_version_or_sha="2026-11-15-sha",
                spdx_license="CC-BY-SA-4.0",
                moonc_version=DEFAULT_MOONC_VERSION,
                quality_tier="tier1_verified",
                sha256=sha256_bytes(txt.encode("utf-8")),
                text=txt,
                doc_type=dtype,  # type: ignore[arg-type]
                fim_spans=(),
                token_count=estimate_code_tokens(txt) + idx,
            )
        )
    return out


def _make_sft_records() -> list[SftRecord]:
    """Create SFT records spanning all 3 `task_type`s using CPT-side clusters only."""
    # 1. docstring_to_code (with pruned ```mbti context + named Target Signature)
    d2c_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_DOCSTRING_TO_CODE},
        {
            "role": "user",
            "content": (
                "### Specification\n"
                "Compute bounded linear combination `scale * value + offset`.\n\n"
                "### Package Interface (.mbti)\n"
                "```mbti\n"
                "pub fn helper_norm(Int, Int) -> Int\n"
                "```\n\n"
                "### Target Signature\n"
                "```moonbit\n"
                "pub fn linear_step(value : Int, scale~ : Int, offset? : Int = 0) -> Int\n"
                "```"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "```moonbit\n"
                "///|\n"
                "pub fn linear_step(value : Int, scale~ : Int, offset? : Int = 0) -> Int {\n"
                "  value * scale + offset\n"
                "}\n"
                "```"
            ),
        },
    ]

    # 2. compiler_repair (broken `assert_eq!` in `### Broken Code`, clean 1.0 in assistant)
    repair_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_COMPILER_REPAIR},
        {
            "role": "user",
            "content": (
                "Fix the following MoonBit code so that it compiles with zero errors and zero warnings.\n\n"
                "### Broken Code\n"
                "```moonbit\n"
                'test "legacy_macro" {\n'
                "  assert_eq!(2 + 2, 4)\n"
                "}\n"
                "```\n\n"
                "### Compiler Diagnostics (`moonc`)\n"
                "```text\n"
                "ERROR [E0001] lib_test.mbt:2:3: Legacy bang syntax `assert_eq!` is removed in MoonBit 1.0\n"
                "```"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "```moonbit\n"
                "///|\n"
                'test "legacy_macro" {\n'
                "  assert_eq(2 + 2, 4)\n"
                "}\n"
                "```"
            ),
        },
    ]

    # 3. verified_translation (Rust -> MoonBit 1.0 with `test_verified=True`)
    trans_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_VERIFIED_TRANSLATION},
        {
            "role": "user",
            "content": (
                "Translate the following Rust code into idiomatic, zero-warning MoonBit 1.0.\n\n"
                "### Source Code (Rust)\n"
                "```rust\n"
                "pub fn count_evens(xs: &[i32]) -> i32 {\n"
                '    println!("debug");\n'
                "    xs.iter().filter(|&&v| v % 2 == 0).count() as i32\n"
                "}\n"
                "```\n\n"
                "### Target Signature\n"
                "```moonbit\n"
                "pub fn count_evens(xs : Array[Int]) -> Int\n"
                "```"
            ),
        },
        {
            "role": "assistant",
            "content": (
                "```moonbit\n"
                "///|\n"
                "pub fn count_evens(xs : Array[Int]) -> Int {\n"
                "  let mut cnt = 0\n"
                "  for x in xs {\n"
                "    if x % 2 == 0 {\n"
                "      cnt += 1\n"
                "    }\n"
                "  }\n"
                "  cnt\n"
                "}\n"
                "```"
            ),
        },
    ]

    specs = [
        ("sft:d2c:001", "cpt_cluster_00", "org_00/pkg_00", "0.2.0", "Apache-2.0", "docstring_to_code", d2c_msgs, True, False),
        ("sft:rep:001", "cpt_cluster_01", "org_01/pkg_01", "0.2.1", "MIT", "compiler_repair", repair_msgs, True, True),
        ("sft:trn:001", "cpt_cluster_02", "org_02/pkg_02", "0.2.2", "BSD-3-Clause", "verified_translation", trans_msgs, True, True),
    ]
    records: list[SftRecord] = []
    for rid, cid, repo, ver, spdx, ttype, msgs, comp_ok, tst_ok in specs:
        digest = sha256_bytes(json.dumps(msgs, ensure_ascii=False).encode("utf-8"))
        records.append(
            SftRecord(
                id=rid,
                repo_cluster_id=cid,
                assigned_stage="sft",
                source_repo=repo,
                source_version_or_sha=ver,
                spdx_license=spdx,
                moonc_version=DEFAULT_MOONC_VERSION,
                quality_tier="tier1_verified",
                sha256=digest,
                messages=msgs,
                task_type=ttype,  # type: ignore[arg-type]
                compile_verified=comp_ok,
                test_verified=tst_ok,
            )
        )
    return records


def _make_rlvr_records() -> list[RlvrTaskRecord]:
    """Create `rl_train` and `rl_val` tasks in strictly disjoint `rl_exclusive_*` clusters."""
    train_ref = (
        "///|\n"
        "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
        "  let mut acc = 0\n"
        "  for x in xs {\n"
        "    if x > 0 {\n"
        "      acc += x\n"
        "    }\n"
        "  }\n"
        "  acc\n"
        "}\n"
    )
    train_pub = (
        "///|\n"
        'test "public_clamp_sum" {\n'
        "  assert_eq(@eval.clamp_positive_sum([1, 2, 3]), 6)\n"
        "  assert_eq(@eval.clamp_positive_sum([5, 0, 4]), 9)\n"
        "}\n"
    )
    train_hid = (
        "///|\n"
        'test "hidden_negatives_and_empty" {\n'
        "  assert_eq(@eval.clamp_positive_sum([]), 0)\n"
        "  assert_eq(@eval.clamp_positive_sum([-10, 7, -3, 8]), 15)\n"
        "}\n"
    )

    val_ref = (
        "///|\n"
        "pub fn max_abs_delta(a : Int, b : Int) -> Int {\n"
        "  if a >= b {\n"
        "    a - b\n"
        "  } else {\n"
        "    b - a\n"
        "  }\n"
        "}\n"
    )
    val_pub = (
        "///|\n"
        'test "public_delta" {\n'
        "  assert_eq(@eval.max_abs_delta(10, 3), 7)\n"
        "}\n"
    )
    val_hid = (
        "///|\n"
        'test "hidden_delta" {\n'
        "  assert_eq(@eval.max_abs_delta(-4, 6), 10)\n"
        "}\n"
    )

    scaffolds = {
        "moon.pkg": "// root package\n",
        "moon.mod": 'name = "sandbox/eval"\nversion = "0.1.0"\n',
    }

    out: list[RlvrTaskRecord] = []
    for tid, subsplit, cluster_id, repo, spdx, fn_sig, ref_sol, pub_t, hid_t in [
        (
            "rlvr::exclusive_01::impl.mbt::aaaa11112222",
            "rl_train",
            "rl_exclusive_cluster_01",
            "rl_org/positive_sum",
            "MIT",
            "pub fn clamp_positive_sum(xs : Array[Int]) -> Int",
            train_ref,
            train_pub,
            train_hid,
        ),
        (
            "rlvr::exclusive_02::impl.mbt::bbbb33334444",
            "rl_val",
            "rl_exclusive_cluster_02",
            "rl_org/abs_delta",
            "Apache-2.0",
            "pub fn max_abs_delta(a : Int, b : Int) -> Int",
            val_ref,
            val_pub,
            val_hid,
        ),
    ]:
        digest = sha256_bytes((tid + ref_sol + pub_t + hid_t).encode("utf-8"))
        prompt = [
            {"role": "system", "content": RLVR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Implement `{fn_sig}` in `impl.mbt`.\n\n"
                    f"### Public Unit Tests\n```moonbit\n{pub_t.strip()}\n```"
                ),
            },
        ]
        rec = RlvrTaskRecord(
            id=tid,
            repo_cluster_id=cluster_id,
            assigned_stage="rl",
            source_repo=repo,
            source_version_or_sha="1.0.0",
            spdx_license=spdx,
            moonc_version=DEFAULT_MOONC_VERSION,
            quality_tier="tier1_verified",
            sha256=digest,
            data_source=RLVR_DATA_SOURCE,
            rl_subsplit=subsplit,  # type: ignore[arg-type]
            prompt=prompt,
            reward_model={
                "style": "rule",
                "ground_truth": {
                    "task_id": tid,
                    "target_file": "impl.mbt",
                    "expected_test_count": 2,
                    "public_tests": pub_t,
                    "hidden_tests": hid_t,
                    "scaffold_files": dict(scaffolds),
                },
            },
            scaffold_files=dict(scaffolds),
            target_file="impl.mbt",
            public_tests=pub_t,
            hidden_tests=hid_t,
            expected_test_count=2,
            reference_solution=ref_sol,
        )
        rec.validate()
        out.append(rec)
    return out


# ==============================================================================
# 1. End-to-End 4-Config Staging, Live `datasets` + `polars`, and Seam Tests
# ==============================================================================


def test_full_4config_staging_datasets_polars_and_reward_seam(tmp_path: Path) -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = _make_sft_records()
    rl_recs = _make_rlvr_records()

    # First write RLVR tasks using Stage 5A's native `RLVR_TASK_ARROW_SCHEMA` (`pa.map_`)
    # to prove seamless conversion from `map<string, string>` -> `HF_RL_VERIFIABLE_ARROW_SCHEMA`!
    raw_rl_parquet = tmp_path / "stage5_raw_rl.parquet"
    write_rlvr_parquet(rl_recs, raw_rl_parquet)
    raw_rl_schema = pq.read_schema(raw_rl_parquet)
    assert pa.types.is_map(raw_rl_schema.field("scaffold_files").type)

    # Confirm `datasets.Features.from_arrow_schema` rejects raw `RLVR_TASK_ARROW_SCHEMA`
    # and accepts `HF_RL_VERIFIABLE_ARROW_SCHEMA`
    with pytest.raises(ValueError, match="map"):
        datasets.Features.from_arrow_schema(RLVR_TASK_ARROW_SCHEMA)
    hf_features = datasets.Features.from_arrow_schema(HF_RL_VERIFIABLE_ARROW_SCHEMA)
    assert "scaffold_files" in hf_features

    # Supply partial rich `ModuleLicenseAudit` so exporter merges supplied + synthesized notices
    supplied_audits = [
        ModuleLicenseAudit(
            module_name="org_00/pkg_00",
            version="0.2.0",
            declared_spdx="Apache-2.0",
            normalized_spdx="Apache-2.0",
            spdx_category="permissive",
            status="permissive",
            copyright_lines=["Copyright 2026 Org 00 Contributors"],
            notice_text="Org 00 Apache-2.0 Attribution Notice",
            license_text="Apache License, Version 2.0",
            repository="https://github.com/org_00/pkg_00",
        )
    ]

    staging_dir = tmp_path / "hf_staging"
    ext_reports_dir = tmp_path / "external_reports"

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        staging_res = stage_huggingface_dataset(
            staging_dir,
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=sft_recs,
            rl_verifiable=raw_rl_parquet,
            license_audits=supplied_audits,
            upstream_filter_summary={"rejected_template_modules": 14, "dropped_oversized_files": 3},
            external_reports_dir=ext_reports_dir,
        )

        assert staging_res.verification is not None
        assert staging_res.verification.passed is True
        assert staging_res.quality_report.passed_static_gates is True
        assert staging_res.quality_report.violations == ()

        # Live `datasets.load_dataset(str(staging_dir), cfg)` & `polars.read_parquet` on ALL 4 configs
        ds_cache = tmp_path / "hf_cache"
        expected_rows = {
            "cpt_permissive": {"train": 15},
            "cpt_docs_cc_by_sa": {"train": 2},
            "sft_permissive": {"train": 3},
            "rl_verifiable": {"train": 1, "validation": 1},
        }

        loaded_hf: dict[str, Any] = {}
        for cfg_name in HF_CONFIG_NAMES:
            ds_dict = datasets.load_dataset(
                str(staging_dir),
                cfg_name,
                cache_dir=str(ds_cache / cfg_name),
            )
            loaded_hf[cfg_name] = ds_dict
            assert set(ds_dict.keys()) == set(expected_rows[cfg_name].keys())
            for sp_name, exp_cnt in expected_rows[cfg_name].items():
                assert len(ds_dict[sp_name]) == exp_cnt
                shard_file = staging_res.shard_paths[cfg_name][sp_name]
                pl_df = pl.read_parquet(shard_file)
                assert pl_df.height == exp_cnt
                assert list(pl_df.columns) == list(ds_dict[sp_name].column_names)

    assert len(caught_warnings) == 0, f"Unexpected warnings: {[str(w.message) for w in caught_warnings]}"

    # Verify deterministic key-sorted `scaffold_files` in `rl_verifiable`
    hf_rl_train_row = loaded_hf["rl_verifiable"]["train"][0]
    pl_rl_train_row = pl.read_parquet(
        staging_res.shard_paths["rl_verifiable"]["train"]
    ).to_dicts()[0]

    expected_kv = [
        {"key": "moon.mod", "value": 'name = "sandbox/eval"\nversion = "0.1.0"\n'},
        {"key": "moon.pkg", "value": "// root package\n"},
    ]
    assert hf_rl_train_row["scaffold_files"] == expected_kv
    assert hf_rl_train_row["reward_model"]["ground_truth"]["scaffold_files"] == expected_kv
    assert pl_rl_train_row["scaffold_files"] == expected_kv

    # Cross-module seam test: pass BOTH `datasets` row and `polars` row into `reward_server.compute_score`
    seen_scaffolds_in_backend: list[dict[str, str]] = []

    def _deterministic_backend(
        *,
        norm_target_file: str,
        extracted_code: str,
        test_rel_path: str,
        combined_tests: str,
        clean_scaffolds: dict[str, str],
        expected_test_count: int | None,
        blackbox: bool,
    ) -> BackendExecutionOutcome:
        assert norm_target_file == "impl.mbt"
        assert test_rel_path == "rl_eval_test.mbt"
        assert blackbox is True
        assert "public_clamp_sum" in combined_tests and "hidden_negatives_and_empty" in combined_tests
        seen_scaffolds_in_backend.append(dict(clean_scaffolds))
        passed = "clamp_positive_sum" in extracted_code and "acc += x" in extracted_code
        return BackendExecutionOutcome(
            compile_passed=True,
            tests_passed=passed,
            anticheat_passed=True,
            returncode=0 if passed else 1,
            expected_test_count=expected_test_count or 2,
            executed_outline_count=expected_test_count or 2,
            failed_tests=[] if passed else [{"name": "public_clamp_sum"}],
        )

    det_verifier = RlvrRewardVerifier(
        RewardVerifierConfig(
            pool_size=1,
            lru_cache_size=0,
            pool_dir=tmp_path / "det_pool",
            repo_root=WORKTREE_ROOT,
        ),
        execution_backend=_deterministic_backend,
    )

    for source_label, rl_row in [("hf_datasets", hf_rl_train_row), ("polars", pl_rl_train_row)]:
        pos_score = compute_score(
            rl_row["data_source"],
            rl_row["reference_solution"],
            rl_row["reward_model"]["ground_truth"],
            verifier=det_verifier,
        )
        assert pos_score == 1.0, f"{source_label} reference_solution failed to score 1.0"

        abort_submission = (
            "pub fn clamp_positive_sum(xs : Array[Int]) -> Int {\n"
            "  ignore(xs)\n"
            '  abort("todo")\n'
            "}\n"
        )
        neg_score = compute_score(
            rl_row["data_source"],
            abort_submission,
            rl_row["reward_model"]["ground_truth"],
            verifier=det_verifier,
        )
        assert neg_score == 0.0, f"{source_label} abort('todo') failed to score 0.0"

    assert len(seen_scaffolds_in_backend) == 2
    assert 'name = "sandbox/eval"' in seen_scaffolds_in_backend[0]["moon.mod"]

    # When `moon` toolchain is installed locally, ALSO execute live zero-privilege Wasm verification!
    if HAS_MOON:
        live_verifier = RlvrRewardVerifier(
            RewardVerifierConfig(
                pool_size=1,
                lru_cache_size=16,
                pool_dir=tmp_path / "live_wasm_pool",
                repo_root=WORKTREE_ROOT,
            )
        )
        try:
            assert (
                compute_score(
                    hf_rl_train_row["data_source"],
                    hf_rl_train_row["reference_solution"],
                    hf_rl_train_row["reward_model"]["ground_truth"],
                    verifier=live_verifier,
                )
                == 1.0
            )
            assert (
                compute_score(
                    pl_rl_train_row["data_source"],
                    'pub fn clamp_positive_sum(xs : Array[Int]) -> Int { abort("todo") }\n',
                    pl_rl_train_row["reward_model"]["ground_truth"],
                    verifier=live_verifier,
                )
                == 0.0
            )
        finally:
            if hasattr(live_verifier, "close") and callable(live_verifier.close):
                live_verifier.close()

    # Verify `quality_report.json` (all 5 layers + all 19 MoonBit syntax features populated)
    qr_json = json.loads(read_text_bom_safe(staging_res.quality_report_path))
    assert qr_json["passed_static_gates"] is True
    assert qr_json["ready_for_public_release"] is False
    assert qr_json["violation_count"] == 0
    assert qr_json["layer1_toolchain_truth"]["legacy_bang_violation_count"] == 0
    assert qr_json["layer1_toolchain_truth"]["sft_permissive"]["compile_verified_rate"] == 1.0
    assert qr_json["layer1_toolchain_truth"]["sft_permissive"]["test_verified_rate"] == 1.0
    assert qr_json["layer2_heuristic_hygiene"]["upstream_filter_summary"]["rejected_template_modules"] == 14
    assert qr_json["layer2_heuristic_hygiene"]["oversized_code_line_count"] == 0
    assert qr_json["layer3_distribution_and_isolation"]["anti_dominance_cap"]["max_cluster_share"] <= 0.08
    assert qr_json["layer3_distribution_and_isolation"]["dedup_and_isolation"]["cross_stage_cluster_overlap"] == []
    assert qr_json["layer3_distribution_and_isolation"]["dedup_and_isolation"]["rl_train_val_id_overlap"] == []
    assert qr_json["layer4_antipattern_and_spot_check"]["total_antipattern_violations"] == 0
    assert qr_json["layer5_proxy_validation"]["status"] == "pending_gpu_ablation"

    matrix = qr_json["layer3_distribution_and_isolation"]["syntax_coverage_matrix"]
    assert set(matrix.keys()) == set(CORE_SYNTAX_FEATURES)
    for feat_name in CORE_SYNTAX_FEATURES:
        feat_entry = matrix[feat_name]
        assert feat_entry["doc_count"] >= 1, f"Syntax feature {feat_name!r} had 0 doc_count"
        assert 0.0 < feat_entry["doc_share"] <= 1.0
        assert feat_entry["occurrence_count"] >= 1, f"Syntax feature {feat_name!r} had 0 occurrences"

    # External mirror of reports
    assert (ext_reports_dir / "quality_report.json").is_file()
    assert (ext_reports_dir / "spot_check_samples.md").is_file()

    # Verify `spot_check_samples.md` determinism & strata coverage
    spot_text = read_text_bom_safe(staging_res.spot_check_path)
    spot_repeat = generate_spot_check_markdown(
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=rl_recs,
    )
    assert spot_text == spot_repeat
    assert "## 1. CPT Corpus Samples" in spot_text
    assert "### Task Type: `docstring_to_code`" in spot_text
    assert "### Task Type: `compiler_repair`" in spot_text
    assert "### Task Type: `verified_translation`" in spot_text
    assert "## 3. RLVR Verifiable Task Samples" in spot_text

    # Verify `THIRD_PARTY_NOTICES.md` includes supplied rich notice AND every shard upstream source
    notices_text = read_text_bom_safe(staging_res.third_party_notices_path)
    assert "Copyright 2026 Org 00 Contributors" in notices_text
    assert "Org 00 Apache-2.0 Attribution Notice" in notices_text
    for expected_pkg in (
        "org_00/pkg_00",
        "org_14/pkg_14",
        "moonbitlang/moonbit-docs",
        "rl_org/positive_sum",
        "rl_org/abs_delta",
    ):
        assert expected_pkg in notices_text, f"Missing {expected_pkg!r} in THIRD_PARTY_NOTICES.md"

    # Verify `rl_verifiable/rl_manifest.json`
    rl_manifest = json.loads(read_text_bom_safe(staging_res.rl_manifest_path))
    assert rl_manifest["total_tasks"] == 2
    assert rl_manifest["splits"]["train"]["count"] == 1
    assert rl_manifest["splits"]["validation"]["count"] == 1
    assert rl_manifest["train_val_ids_disjoint"] is True
    assert rl_manifest["exclusive_cluster_ids"] == [
        "rl_exclusive_cluster_01",
        "rl_exclusive_cluster_02",
    ]

    # Verify `README.md` Dataset Card YAML frontmatter
    readme_raw = read_text_bom_safe(staging_res.readme_path)
    assert readme_raw.startswith("---\n")
    fm_yaml = yaml.safe_load(readme_raw.split("\n---\n", 1)[0][4:])
    assert fm_yaml["license"] == "other"
    assert "text-generation" in fm_yaml["task_categories"]
    assert "en" in fm_yaml["language"]
    assert "moonbit-1.0" in fm_yaml["tags"]
    cfg_map = {c["config_name"]: c["data_files"] for c in fm_yaml["configs"]}
    assert list(cfg_map.keys()) == list(HF_CONFIG_NAMES)
    assert cfg_map["rl_verifiable"] == [
        {"split": "train", "path": "rl_verifiable/train-00000-of-00001.parquet"},
        {"split": "validation", "path": "rl_verifiable/validation-00000-of-00001.parquet"},
    ]

    # Release memory-mapped HF dataset handles cleanly on Windows
    loaded_hf.clear()


# ==============================================================================
# 2. Negative Gate Tests (Blocking Non-Compliant Staging & Auditing Layers 1-5)
# ==============================================================================


def test_negative_gate_cross_stage_cluster_overlap_blocks_export(tmp_path: Path) -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = _make_sft_records()
    rl_recs = _make_rlvr_records()

    # Case A: CPT shares `repo_cluster_id` with RLVR
    leaked_rl_cpt = [replace(rl_recs[0], repo_cluster_id="cpt_cluster_05"), rl_recs[1]]
    rep_a = build_quality_report(
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=leaked_rl_cpt,
    )
    assert rep_a.passed_static_gates is False
    assert rep_a.layer3_distribution_and_isolation["dedup_and_isolation"][
        "cross_stage_cluster_overlap"
    ] == ["cpt_cluster_05"]

    bad_dir_a = tmp_path / "blocked_overlap_cpt"
    with pytest.raises(ValueError, match="cross_stage_cluster_overlap"):
        stage_huggingface_dataset(
            bad_dir_a,
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=sft_recs,
            rl_verifiable=leaked_rl_cpt,
        )
    assert not bad_dir_a.exists()

    # Case B: SFT shares `repo_cluster_id` with RLVR
    leaked_sft = [
        replace(sft_recs[0], repo_cluster_id="rl_exclusive_cluster_01"),
        *sft_recs[1:],
    ]
    bad_dir_b = tmp_path / "blocked_overlap_sft"
    with pytest.raises(ValueError, match="cross_stage_cluster_overlap"):
        stage_huggingface_dataset(
            bad_dir_b,
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=leaked_sft,
            rl_verifiable=rl_recs,
        )
    assert not bad_dir_b.exists()


def test_negative_gate_single_cluster_above_8pct_cap_blocks_export(tmp_path: Path) -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = _make_sft_records()
    rl_recs = _make_rlvr_records()

    # Inflate cluster 00 token_count so it dominates > 25% of `cpt_permissive`
    dominated_cpt = [replace(cpt_perm[0], token_count=5000), *cpt_perm[1:]]
    rep = build_quality_report(
        cpt_permissive=dominated_cpt,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=rl_recs,
    )
    assert rep.passed_static_gates is False
    assert rep.layer3_distribution_and_isolation["passed"] is False
    assert rep.layer3_distribution_and_isolation["anti_dominance_cap"]["max_cluster_share"] > 0.08

    bad_dir = tmp_path / "blocked_dominance"
    with pytest.raises(ValueError, match="cluster_token_cap_exceeded"):
        stage_huggingface_dataset(
            bad_dir,
            cpt_permissive=dominated_cpt,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=sft_recs,
            rl_verifiable=rl_recs,
        )
    assert not bad_dir.exists()

    # Verify explicit `enforce_cap_on_small_sample=False` config flag for tiny <13-cluster smoke runs
    tiny_cpt = cpt_perm[:3]
    rep_strict_small = build_quality_report(
        cpt_permissive=tiny_cpt,
        config=QualityAuditConfig(enforce_cap_on_small_sample=True),
    )
    assert rep_strict_small.passed_static_gates is False

    rep_smoke_small = build_quality_report(
        cpt_permissive=tiny_cpt,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert rep_smoke_small.passed_static_gates is True
    assert rep_smoke_small.layer3_distribution_and_isolation["anti_dominance_cap"]["cap_enforced"] is False


def test_negative_gate_license_leaks_and_unknown_subsplit_raise_value_error(tmp_path: Path) -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = _make_sft_records()
    rl_recs = _make_rlvr_records()

    # 1. CC-BY-SA-4.0 leaked into `sft_permissive`
    cc_in_sft = [replace(sft_recs[0], spdx_license="CC-BY-SA-4.0"), *sft_recs[1:]]
    with pytest.raises(ValueError, match="ShareAlike license"):
        stage_huggingface_dataset(
            tmp_path / "bad_cc_sft",
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=cc_in_sft,
            rl_verifiable=rl_recs,
        )

    # 2. Empty / NOASSERTION / UNKNOWN `spdx_license`
    for bad_spdx in ("", "UNKNOWN", "NONE", "NOASSERTION"):
        bad_sft = [replace(sft_recs[0], spdx_license=bad_spdx), *sft_recs[1:]]
        with pytest.raises(ValueError, match="spdx_license"):
            stage_huggingface_dataset(
                tmp_path / f"bad_spdx_{bad_spdx or 'empty'}",
                cpt_permissive=cpt_perm,
                cpt_docs_cc_by_sa=cpt_docs,
                sft_permissive=bad_sft,
                rl_verifiable=rl_recs,
            )

    # 3. Copyleft GPL-3.0 in `cpt_permissive` & non-CC-BY-SA in `cpt_docs_cc_by_sa`
    with pytest.raises(ValueError, match="Non-permissive"):
        stage_huggingface_dataset(
            tmp_path / "bad_gpl_cpt",
            cpt_permissive=[replace(cpt_perm[0], spdx_license="GPL-3.0-only"), *cpt_perm[1:]],
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=sft_recs,
            rl_verifiable=rl_recs,
        )

    with pytest.raises(ValueError, match="expected CC-BY-SA"):
        stage_huggingface_dataset(
            tmp_path / "bad_mit_in_docs",
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=[replace(cpt_docs[0], spdx_license="MIT"), cpt_docs[1]],
            sft_permissive=sft_recs,
            rl_verifiable=rl_recs,
        )

    # 4. Unknown `rl_subsplit` rejected
    bad_rl_dict = rl_recs[0].to_dict()
    bad_rl_dict["rl_subsplit"] = "rl_test_unknown"
    with pytest.raises(ValueError, match="Unknown rl_subsplit"):
        convert_rl_to_hf_arrow_table([bad_rl_dict])


def test_negative_gate_sft_legacy_bang_and_double_option_antipatterns_block_export(
    tmp_path: Path,
) -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = _make_sft_records()
    rl_recs = _make_rlvr_records()

    # 1. `f!(...)` legacy bang call in SFT assistant completion -> fails Layer 1 AND Layer 4
    bang_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_DOCSTRING_TO_CODE},
        {
            "role": "user",
            "content": "### Target Signature\n```moonbit\npub fn run_check(x : Int) -> Unit\n```",
        },
        {
            "role": "assistant",
            "content": "```moonbit\npub fn run_check(x : Int) -> Unit {\n  assert_eq!(x, 1)\n}\n```",
        },
    ]
    bad_bang_sft = [
        replace(
            sft_recs[0],
            id="sft:bad_bang",
            sha256=sha256_bytes(b"sft_bad_bang"),
            messages=bang_msgs,
        ),
        *sft_recs[1:],
    ]
    rep_bang = build_quality_report(
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=bad_bang_sft,
        rl_verifiable=rl_recs,
    )
    assert rep_bang.passed_static_gates is False
    assert rep_bang.layer1_toolchain_truth["passed"] is False
    assert rep_bang.layer4_antipattern_and_spot_check["passed"] is False
    assert "sft:bad_bang" in rep_bang.layer4_antipattern_and_spot_check["antipattern_violating_ids"]["legacy_bang_or_try_call"]

    with pytest.raises(ValueError, match="legacy_bang"):
        stage_huggingface_dataset(
            tmp_path / "blocked_bang",
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=bad_bang_sft,
            rl_verifiable=rl_recs,
        )

    # 2. `a? : Int?` double-Option antipattern + nameless `.mbti` signature + `@internal` exposure
    double_opt_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_DOCSTRING_TO_CODE},
        {
            "role": "user",
            "content": "### Target Signature\n```moonbit\npub fn bad_opt(Int, a? : Int?) -> Int\n```",
        },
        {
            "role": "assistant",
            "content": (
                "```moonbit\n"
                "pub fn bad_opt(x : Int, a? : Int?) -> Int {\n"
                "  let _ = @internal.secret()\n"
                "  ignore(a)\n"
                "  x\n"
                "}\n"
                "```"
            ),
        },
    ]
    bad_opt_sft = [
        replace(
            sft_recs[0],
            id="sft:bad_opt",
            sha256=sha256_bytes(b"sft_bad_opt"),
            messages=double_opt_msgs,
        ),
        *sft_recs[1:],
    ]
    rep_opt = build_quality_report(
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=bad_opt_sft,
        rl_verifiable=rl_recs,
    )
    assert rep_opt.passed_static_gates is False
    l4_ids = rep_opt.layer4_antipattern_and_spot_check["antipattern_violating_ids"]
    assert "sft:bad_opt" in l4_ids["double_option_antipattern"]
    assert "sft:bad_opt" in l4_ids["erased_mbti_signature_in_prompt"]
    assert "sft:bad_opt" in l4_ids["internal_exposure"]

    with pytest.raises(ValueError, match="double_option_antipattern"):
        stage_huggingface_dataset(
            tmp_path / "blocked_double_opt",
            cpt_permissive=cpt_perm,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=bad_opt_sft,
            rl_verifiable=rl_recs,
        )


def test_layer2_heuristics_layer3_decontam_and_layer5_proxy_states() -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    big_snap = "S" * 1100
    long_line = "let x = " + ("1 + " * 300) + "0"
    dirty_text = (
        "// === File: src/deprecated.mbt ===\n"
        "#deprecated(\"legacy api\")\n"
        f"pub fn old_api() -> Int {{ {long_line}; 0 }}\n"
        'test "big_snap" {\n'
        f'  inspect(1, content="{big_snap}")\n'
        "}\n"
    )
    dirty_rec = CptCorpusRecord(
        id="cpt_mod:dirty",
        repo_cluster_id="cpt_cluster_00",
        assigned_stage="cpt",
        source_repo="moonbitlang/SWE-AGI",
        source_version_or_sha="0.1.0",
        spdx_license="MIT",
        moonc_version=DEFAULT_MOONC_VERSION,
        quality_tier="tier1_verified",
        sha256=sha256_bytes(dirty_text.encode("utf-8")),
        text=dirty_text,
        doc_type="module_pack",
        fim_spans=(),
        token_count=200,
    )

    decontam_idx = HoldoutDecontamIndex(
        DecontamPolicy(
            kgram_size=15,
            docstring_shingle_words=15,
            extract_test_io_fingerprints=True,
            blocked_github_repos=frozenset({"moonbitlang/swe-agi"}),
            blocked_mooncakes_modules=frozenset({"moonbitlang/swe-agi"}),
        )
    )

    rep_dirty = build_quality_report(
        cpt_permissive=[dirty_rec, *cpt_perm[1:]],
        decontam_index=decontam_idx,
        proxy_report={"passed_all_gates": False, "compile_at_1_delta": -0.02},
    )
    assert rep_dirty.passed_static_gates is False
    assert rep_dirty.layer2_heuristic_hygiene["deprecated_file_header_count"] == 1
    assert rep_dirty.layer2_heuristic_hygiene["unindented_deprecated_block_count"] == 1
    assert rep_dirty.layer2_heuristic_hygiene["oversized_code_line_count"] == 1
    assert rep_dirty.layer2_heuristic_hygiene["oversized_snapshot_literal_count"] == 1
    assert rep_dirty.layer3_distribution_and_isolation["dedup_and_isolation"]["holdout_leak_count"] == 1
    assert rep_dirty.layer5_proxy_validation["status"] == "failed"
    assert rep_dirty.ready_for_public_release is False

    rep_clean_proxy = build_quality_report(
        cpt_permissive=cpt_perm,
        proxy_report={"passed_all_gates": True, "compile_at_1": 0.81, "pass_at_1_delta": 0.14},
    )
    assert rep_clean_proxy.passed_static_gates is True
    assert rep_clean_proxy.layer5_proxy_validation["status"] == "passed"
    assert rep_clean_proxy.ready_for_public_release is True


def test_negative_gate_sha256_duplicates_rl_id_overlap_and_layer1_failures(
    tmp_path: Path,
) -> None:
    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = _make_sft_records()
    rl_recs = _make_rlvr_records()

    # 1. Exact `sha256` duplicate within `cpt_permissive` fails Layer 3 and blocks export
    dup_cpt = [
        cpt_perm[0],
        replace(cpt_perm[1], sha256=cpt_perm[0].sha256),
        *cpt_perm[2:],
    ]
    rep_dup = build_quality_report(
        cpt_permissive=dup_cpt,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=rl_recs,
    )
    assert rep_dup.passed_static_gates is False
    assert (
        rep_dup.layer3_distribution_and_isolation["dedup_and_isolation"][
            "exact_sha256_duplicates_by_config"
        ]["cpt_permissive"]
        == 1
    )
    with pytest.raises(ValueError, match="duplicate_sha256"):
        stage_huggingface_dataset(
            tmp_path / "blocked_dup_sha",
            cpt_permissive=dup_cpt,
            cpt_docs_cc_by_sa=cpt_docs,
            sft_permissive=sft_recs,
            rl_verifiable=rl_recs,
        )

    # 2. `rl_train` & `rl_val` ID overlap fails Layer 3 and blocks export
    overlapping_rl = [
        rl_recs[0],
        replace(
            rl_recs[1],
            id=rl_recs[0].id,
            reward_model={
                "style": "rule",
                "ground_truth": {
                    **rl_recs[1].reward_model["ground_truth"],
                    "task_id": rl_recs[0].id,
                },
            },
        ),
    ]
    rep_rl_overlap = build_quality_report(
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=overlapping_rl,
    )
    assert rep_rl_overlap.passed_static_gates is False
    assert rep_rl_overlap.layer3_distribution_and_isolation["dedup_and_isolation"][
        "rl_train_val_id_overlap"
    ] == [rl_recs[0].id]

    # 3. Layer 1 CPT legacy bang in checked Markdown fence, SFT unverified compile/test, RL empty tests
    bad_md_text = "# Doc\n\n```moonbit\nfn main {\n  assert_eq!(1, 1)\n}\n```\n"
    bad_doc_rec = replace(
        cpt_docs[0],
        text=bad_md_text,
        sha256=sha256_bytes(bad_md_text.encode("utf-8")),
    )
    unverified_sft = [{**sft_recs[2].to_dict(), "compile_verified": False, "test_verified": False}]
    broken_rl = [
        {
            **rl_recs[0].to_dict(),
            "expected_test_count": 0,
            "reference_solution": "   ",
            "public_tests": "",
            "hidden_tests": "",
        },
        rl_recs[1].to_dict(),
    ]
    rep_l1 = build_quality_report(
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=[bad_doc_rec, cpt_docs[1]],
        sft_permissive=unverified_sft,
        rl_verifiable=broken_rl,
    )
    assert rep_l1.passed_static_gates is False
    assert rep_l1.layer1_toolchain_truth["passed"] is False
    assert rep_l1.layer1_toolchain_truth["legacy_bang_violation_count"] == 1
    assert rep_l1.layer1_toolchain_truth["sft_permissive"]["compile_verified_rate"] == 0.0
    assert rep_l1.layer1_toolchain_truth["sft_permissive"]["test_verified_rate"] == 0.0
    assert rep_l1.layer1_toolchain_truth["rl_verifiable"]["valid_task_count"] == 1

    # 4. In-memory `RLVR_TASK_ARROW_SCHEMA` `pa.Table` converts cleanly via `stage_huggingface_dataset`
    in_mem_rl_pa = RlBuildBatchResult(tasks=tuple(rl_recs), rejected=()).to_arrow_table()
    assert pa.types.is_map(in_mem_rl_pa.schema.field("scaffold_files").type)
    in_mem_staging = tmp_path / "in_mem_pa_staging"
    res_pa = stage_huggingface_dataset(
        in_mem_staging,
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=in_mem_rl_pa,
        proxy_report={"passed_all_gates": True, "compile_at_1": 0.82},
        config=HfStagingConfig(verify_after_write=False),
    )
    assert res_pa.quality_report.ready_for_public_release is True
    verify_res = verify_local_hf_staging(in_mem_staging)
    assert verify_res.passed is True


# ==============================================================================
# 3. Mock `HfApi` Upload, `private=True`, `dry_run=True`, and Tamper Refusal
# ==============================================================================


class _RecordingMockHfApi:
    def __init__(self) -> None:
        self.create_repo_calls: list[dict[str, Any]] = []
        self.upload_folder_calls: list[dict[str, Any]] = []

    def create_repo(self, **kwargs: Any) -> str:
        self.create_repo_calls.append(dict(kwargs))
        return f"https://huggingface.co/datasets/{kwargs['repo_id']}"

    def upload_folder(self, **kwargs: Any) -> dict[str, Any]:
        self.upload_folder_calls.append(dict(kwargs))
        return {"commit_oid": "deadbeef12345678", "repo_id": kwargs["repo_id"]}


def test_publish_to_huggingface_mock_api_dry_run_and_tamper_refusal(tmp_path: Path) -> None:
    staging_dir = tmp_path / "hf_upload_staging"
    stage_huggingface_dataset(
        staging_dir,
        cpt_permissive=_make_cpt_permissive_records(15),
        cpt_docs_cc_by_sa=_make_cpt_docs_records(),
        sft_permissive=_make_sft_records(),
        rl_verifiable=_make_rlvr_records(),
    )

    mock_api = _RecordingMockHfApi()

    # 1. `dry_run=True` verifies local staging & gates without calling `HfApi`
    dry_res = publish_to_huggingface(
        staging_dir,
        "moonbit-org/moonbit-corpus-v1",
        dry_run=True,
        api=mock_api,
    )
    assert dry_res.dry_run is True
    assert dry_res.private is True
    assert dry_res.uploaded is False
    assert mock_api.create_repo_calls == []
    assert mock_api.upload_folder_calls == []

    # 2. `private=False` blocked while Layer 5 proxy ablation is `pending_gpu_ablation`
    with pytest.raises(ValueError, match="private=False"):
        publish_to_huggingface(
            staging_dir,
            "moonbit-org/moonbit-corpus-v1",
            private=False,
            api=mock_api,
        )
    assert mock_api.create_repo_calls == []

    # 3. Default `private=True` upload invokes `create_repo` and `upload_folder` with exact args
    pub_res = publish_to_huggingface(
        staging_dir,
        "moonbit-org/moonbit-corpus-v1",
        token="hf_mock_test_token",
        revision="v1.0-rc1",
        commit_message="Stage 6 verified release",
        api=mock_api,
    )
    assert pub_res.uploaded is True
    assert pub_res.private is True
    assert len(mock_api.create_repo_calls) == 1
    assert mock_api.create_repo_calls[0] == {
        "repo_id": "moonbit-org/moonbit-corpus-v1",
        "repo_type": "dataset",
        "private": True,
        "exist_ok": True,
        "token": "hf_mock_test_token",
    }
    assert len(mock_api.upload_folder_calls) == 1
    assert mock_api.upload_folder_calls[0] == {
        "repo_id": "moonbit-org/moonbit-corpus-v1",
        "repo_type": "dataset",
        "folder_path": str(staging_dir.resolve()),
        "path_in_repo": "",
        "revision": "v1.0-rc1",
        "commit_message": "Stage 6 verified release",
        "token": "hf_mock_test_token",
    }

    # 4. Tampered `quality_report.json` (`passed_static_gates = False`) refuses upload
    qr_path = staging_dir / "reports" / "quality_report.json"
    original_qr = read_text_bom_safe(qr_path)
    tampered_qr = json.loads(original_qr)
    tampered_qr["passed_static_gates"] = False
    tampered_qr["violations"] = ["layer3:manual_tamper"]
    write_text_lf_nobom(qr_path, json.dumps(tampered_qr, indent=2) + "\n")

    with pytest.raises(ValueError, match="passed_static_gates"):
        publish_to_huggingface(
            staging_dir,
            "moonbit-org/moonbit-corpus-v1",
            api=mock_api,
        )
    assert len(mock_api.upload_folder_calls) == 1

    # Restore `quality_report.json`, then tamper a staged Parquet shard (`cpt_permissive`)
    # so `quality_report.json` claims `True` while the shard violates the 8% cap -> STILL blocked!
    write_text_lf_nobom(qr_path, original_qr)
    cpt_shard = staging_dir / "cpt_permissive" / "train-00000-of-00001.parquet"
    tampered_rows = pq.read_table(cpt_shard).to_pylist()
    tampered_rows[0]["token_count"] = 99999
    pq.write_table(
        pa.Table.from_pylist(tampered_rows, schema=pq.read_schema(cpt_shard)),
        cpt_shard,
        compression="zstd",
    )

    with pytest.raises(ValueError, match="cluster_token_cap_exceeded"):
        publish_to_huggingface(
            staging_dir,
            "moonbit-org/moonbit-corpus-v1",
            api=mock_api,
        )
    assert len(mock_api.upload_folder_calls) == 1


# ==============================================================================
# 4. UTF-8 No-BOM + Strict LF (`\n`) Line-Ending Hygiene Check
# ==============================================================================


def test_utf8_no_bom_and_lf_line_endings_on_all_stage6_files(tmp_path: Path) -> None:
    repo_files = [
        WORKTREE_ROOT / "pyproject.toml",
        WORKTREE_ROOT / "uv.lock",
        WORKTREE_ROOT / "src" / "mbcorpus" / "quality" / "audit_report.py",
        WORKTREE_ROOT / "src" / "mbcorpus" / "export" / "hf_exporter.py",
        WORKTREE_ROOT / "src" / "mbcorpus" / "export" / "hf_packager.py",
        WORKTREE_ROOT / "tests" / "test_stage6_hf_export.py",
    ]
    for fpath in repo_files:
        assert fpath.is_file(), f"Expected file missing: {fpath}"
        raw = fpath.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {fpath}"
        assert b"\r" not in raw, f"CR / CRLF line endings found in {fpath}"
        raw.decode("utf-8")

    # Also verify every generated text/JSON/Markdown file inside a staged HF export directory
    staging_dir = tmp_path / "hygiene_staging"
    res = stage_huggingface_dataset(
        staging_dir,
        cpt_permissive=_make_cpt_permissive_records(15),
        cpt_docs_cc_by_sa=_make_cpt_docs_records(),
        sft_permissive=_make_sft_records(),
        rl_verifiable=_make_rlvr_records(),
        config=HfStagingConfig(verify_after_write=False),
    )
    for gen_file in (
        res.readme_path,
        res.third_party_notices_path,
        res.rl_manifest_path,
        res.quality_report_path,
        res.spot_check_path,
    ):
        raw_gen = gen_file.read_bytes()
        assert not raw_gen.startswith(b"\xef\xbb\xbf"), f"BOM in generated {gen_file}"
        assert b"\r" not in raw_gen, f"CR/CRLF in generated {gen_file}"
        raw_gen.decode("utf-8")


def test_audit_regressions_rust_translation_fence_foo_internal_and_tamper_hardening(
    tmp_path: Path,
) -> None:
    from mbcorpus.export.hf_exporter import (
        build_merged_third_party_notices,
        export_and_publish_hf_dataset,
    )
    from mbcorpus.quality.audit_report import audit_corpus_directory

    cpt_perm = _make_cpt_permissive_records(15)
    cpt_docs = _make_cpt_docs_records()
    sft_recs = list(_make_sft_records())
    rl_recs = _make_rlvr_records()

    # 1. Valid `verified_translation` with Rust `println!("hi")` / `assert_eq!(1, 1)` in user prompt
    #    AND `@foo_internal.bar()` non-internal package alias MUST pass Layer 4 cleanly!
    rust_trans_sft = SftRecord(
        id="sft_trans_rust_macro_ok",
        repo_cluster_id="cpt_cluster_03",
        assigned_stage="sft",
        source_repo="org_03/pkg_03",
        source_version_or_sha="0.3.0",
        spdx_license="MIT",
        moonc_version="v1.0.0-rc1+3c0520448",
        quality_tier="tier1_verified",
        sha256="b" * 64,
        messages=(
            {"role": "system", "content": "Translate Rust to MoonBit 1.0."},
            {
                "role": "user",
                "content": (
                    "Translate this Rust snippet:\n\n"
                    "```rust\n"
                    'fn demo() { println!("hi"); assert_eq!(1 + 1, 2); }\n'
                    "```"
                ),
            },
            {
                "role": "assistant",
                "content": (
                    "```moonbit\n"
                    "pub fn demo() -> Int {\n"
                    "  @foo_internal.compute_val(2)\n"
                    "}\n"
                    "```"
                ),
            },
        ),
        task_type="verified_translation",
        compile_verified=True,
        test_verified=True,
    )
    sft_recs.append(rust_trans_sft)

    staging_dir = tmp_path / "audit_reg_staging"
    staged = stage_huggingface_dataset(
        staging_dir,
        cpt_permissive=cpt_perm,
        cpt_docs_cc_by_sa=cpt_docs,
        sft_permissive=sft_recs,
        rl_verifiable=rl_recs,
        proxy_report={"passed": True, "net_pass_at_1_gain": 0.42},
        config=HfStagingConfig(verify_after_write=False),
    )
    assert staged.quality_report.passed is True
    assert staged.quality_report.ready_for_public_release is True
    assert staged.to_dict()["ok"] is True

    # 2. `audit_corpus_directory` (BOTH without and WITH `proxy_report_path=`) &
    #    `export_and_publish_hf_dataset(..., dry_run=True, proxy_report_path=...)` + `hf_packager` alias!
    import mbcorpus.export.hf_packager as hf_packager

    assert hf_packager.stage_huggingface_dataset is stage_huggingface_dataset
    assert hf_packager.export_and_publish_hf_dataset is export_and_publish_hf_dataset

    out_audit_dir = tmp_path / "cli_audit_out"
    dir_rep = audit_corpus_directory(staging_dir, out_audit_dir, seed=20261202)
    assert dir_rep.passed_static_gates is True
    assert dir_rep.layer5_proxy_validation["status"] == "pending_gpu_ablation"
    assert (out_audit_dir / "quality_report.json").is_file()
    assert (out_audit_dir / "spot_check_samples.md").is_file()

    # Exercise `proxy_report_path` with UTF-8 BOM + `passed` key AND with `passed_all_gates: False`!
    proxy_pass_json = tmp_path / "proxy_pass.json"
    proxy_pass_json.write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"passed": True, "net_pass_at_1_gain": 0.35}).encode("utf-8")
    )
    out_audit_l5_pass = tmp_path / "cli_audit_l5_pass"
    dir_rep_l5_pass = audit_corpus_directory(
        staging_dir,
        out_audit_l5_pass,
        seed=20261202,
        proxy_report_path=proxy_pass_json,
    )
    assert dir_rep_l5_pass.passed_static_gates is True
    assert dir_rep_l5_pass.layer5_proxy_validation["status"] == "passed"
    assert dir_rep_l5_pass.layer5_proxy_validation["passed_all_gates"] is True
    assert dir_rep_l5_pass.ready_for_public_release is True
    persisted_l5 = json.loads(read_text_bom_safe(out_audit_l5_pass / "quality_report.json"))
    assert persisted_l5["layer5_proxy_validation"]["status"] == "passed"
    assert persisted_l5["ready_for_public_release"] is True

    proxy_fail_json = tmp_path / "proxy_fail.json"
    write_text_lf_nobom(
        proxy_fail_json,
        json.dumps({"passed_all_gates": False, "failure_reasons": ["val_ppl regressed"]}) + "\n",
    )
    dir_rep_l5_fail = audit_corpus_directory(
        staging_dir,
        tmp_path / "cli_audit_l5_fail",
        seed=20261202,
        proxy_report_path=proxy_fail_json,
    )
    assert dir_rep_l5_fail.layer5_proxy_validation["status"] == "failed"
    assert dir_rep_l5_fail.layer5_proxy_validation["passed_all_gates"] is False
    assert dir_rep_l5_fail.ready_for_public_release is False

    dry_res = export_and_publish_hf_dataset(
        staging_dir=staging_dir,
        dry_run=True,
        proxy_report_path=proxy_pass_json,
    )
    assert dry_res["ok"] is True
    assert dry_res["uploaded"] is False

    # 3. Empty corpus and rejected SPDX in `build_merged_third_party_notices` MUST fail
    empty_rep = build_quality_report()
    assert empty_rep.passed_static_gates is False
    assert "layer1:empty_corpus:zero_total_records" in empty_rep.violations

    with pytest.raises(ValueError, match="rejected|disallowed"):
        build_merged_third_party_notices(
            shard_rows_by_config={
                "cpt_permissive": [
                    {"source_repo": "evil/gpl", "source_version_or_sha": "1.0", "spdx_license": "GPL-3.0-only"}
                ]
            }
        )

    # 4. Rogue extra `.parquet` file dropped into `staging_dir/cpt_permissive/` MUST be caught!
    rogue_pq = staging_dir / "cpt_permissive" / "rogue_extra.parquet"
    rogue_pq.write_bytes((staging_dir / "cpt_permissive" / "train-00000-of-00001.parquet").read_bytes())
    with pytest.raises(ValueError, match="Unexpected or stale Parquet"):
        verify_local_hf_staging(staging_dir)
    rogue_pq.unlink()
