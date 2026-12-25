"""Batch 4 end-to-end & edge-case tests:
- `docs_builder.py` multi-code-block cumulative context validation, `apache2_examples` materialization,
  and permissive repo README/docs prose extraction with `configs/sources.yaml` exclusion enforcement;
- `split_router.py` dual-licensed `moonbit-docs` cluster preservation (`CC-BY-SA` prose vs `Apache-2.0` examples);
- Issue #99 P0 remaining SFT builders: `mbti_to_impl` (with Layer 4 `.mbti` contract boundary) and
  `config_migration` (with `config_guard` + `moon_config` + `moon check --deny-warn` & 13-col Arrow schema);
- `scripts/run_full_harvest.py` 6 wiring gaps & `mbcorpus` CLI `--mooncakes-cache-dir` / `--allowed-external-deps` passthrough.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from mbcorpus import cli as mb_cli
from mbcorpus.builders.cpt_builder import CptCorpusBuilder, validate_cpt_routing_gate
from mbcorpus.builders.rl_builder import RLVR_BUGFIX_DATA_SOURCE, RlvrTaskRecord
from mbcorpus.builders.sft_builder import (
    SFT_PERMISSIVE_ARROW_SCHEMA,
    SftCandidateInput,
    SftRecord,
    VALID_SFT_TASK_TYPES,
    build_config_migration_pairs,
    build_mbti_to_impl_pairs,
    build_sft_dataset,
    records_to_arrow_table,
    validate_sft_routing_gate,
    verify_sft_records,
    write_sft_parquet,
)
from mbcorpus.export.hf_exporter import render_dataset_card
from mbcorpus.ingest.docs_builder import (
    ApacheCodeExample,
    clean_repo_markdown_prose,
    extract_permissive_repo_prose_docs,
    materialize_apache2_examples_workspace,
    validate_doc_code_fences,
)
from mbcorpus.ingest.github_repos import (
    DeepDiscoveryResult,
    OfficialRepoSpec,
    SyncedRepoRecord,
)
from mbcorpus.io_utils import write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.quality.audit_report import (
    QualityAuditConfig,
    _audit_sft_record_layer4,
    _collect_decontam_views_sft,
    _collect_syntax_views_sft,
    build_quality_report,
)
from mbcorpus.quality.decontaminate import CandidateFileInput, HoldoutCodeSnippet, HoldoutDecontamIndex
from mbcorpus.quality.split_router import (
    RoutableCandidate,
    RoutedCandidateRecord,
    route_candidates,
)
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_full_harvest_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "run_full_harvest.py"
    spec = importlib.util.spec_from_file_location("run_full_harvest_b4", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cpt_routing(
    *,
    cid: str = "cand_b4_01",
    repo: str = "acme/b4kit",
    cluster_id: str = "cluster_cpt_b4_01",
    assigned_cluster: str = "cpt_cluster",
    allowed_stages: tuple[str, ...] = ("cpt", "sft"),
    license_status: str = "permissive",
    spdx_license: str = "Apache-2.0",
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=cid,
        source_type="mooncakes",
        module_or_repo=repo,
        version_or_sha="0.3.0",
        normalized_repo_url=f"https://github.com/{repo}",
        author="acme",
        repo_cluster_id=cluster_id,
        cluster_member_count=1,
        assigned_cluster=assigned_cluster,  # type: ignore[arg-type]
        allowed_stages=allowed_stages,
        rl_subsplit="",
        license_status=license_status,
        spdx_license=spdx_license,
        stage_lock="auto",
        quality_tier="tier1_verified",
        impl_file_count=2,
        test_file_count=1,
        test_block_count=2,
        routing_reason="cpt_sft_permissive_pool",
    )


# =============================================================================
# 1. `docs_builder.py` Multi-Code-Block Cumulative Context Validation
# =============================================================================


def test_validate_doc_code_fences_cumulative_context_and_redef_dedup(
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    tutorial_md = (
        "# Multi-Block Point Tutorial\n\n"
        "First, define a `Point` struct:\n\n"
        "```moonbit\n"
        "pub(all) struct Point {\n"
        "  x : Int\n"
        "  y : Int\n"
        "}\n"
        "```\n\n"
        "Initial draft of `norm`:\n\n"
        "```moonbit\n"
        "pub fn Point::norm(self : Point) -> Int {\n"
        "  self.x + self.y\n"
        "}\n"
        "```\n\n"
        "Refined version of `norm` (redefines same symbol; newest-wins dedup prevents clash):\n\n"
        "```moonbit\n"
        "pub fn Point::norm(self : Point) -> Int {\n"
        "  self.x * self.x + self.y * self.y\n"
        "}\n"
        "```\n\n"
        "Now test `Point` and `norm` from earlier fences:\n\n"
        "```moonbit\n"
        "test \"point norm\" {\n"
        "  let p : Point = { x: 3, y: 4 }\n"
        "  assert_eq(p.norm(), 25)\n"
        "}\n"
        "```\n"
    )

    # Without cumulative context, Fence 1/2/3 fail because `Point` is defined in Fence 0
    rep_isolated = validate_doc_code_fences(
        tutorial_md,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        doc_id="point_iso",
        cumulative_context=False,
    )
    assert rep_isolated.passed is False
    assert rep_isolated.failed_fences >= 1

    # With cumulative context (default), all 4 fences compile cleanly without redefinition conflicts
    rep_cum = validate_doc_code_fences(
        tutorial_md,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        doc_id="point_cum",
        cumulative_context=True,
    )
    assert rep_cum.passed is True
    assert rep_cum.checked_fences == 4
    assert rep_cum.passed_fences == 4
    assert rep_cum.fence_results[0].used_cumulative_context is False
    assert rep_cum.fence_results[1].used_cumulative_context is True
    assert rep_cum.fence_results[3].used_cumulative_context is True

    # Statement-level chained snippets (`let base = 20` -> `assert_eq(base + 22, 42)`)
    stmt_chain_md = (
        "# Statement Chain\n\n"
        "```moonbit\n"
        "let base = 20\n"
        "```\n\n"
        "```moonbit\n"
        "assert_eq(base + 22, 42)\n"
        "```\n"
    )
    rep_stmt = validate_doc_code_fences(
        stmt_chain_md,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        doc_id="stmt_chain",
        cumulative_context=True,
    )
    assert rep_stmt.passed is True
    assert rep_stmt.fence_results[1].wrapped_as_test_body is True
    assert rep_stmt.fence_results[1].used_cumulative_context is True

    # Genuinely broken fence STILL fails even with cumulative context enabled
    broken_md = (
        "```moonbit\n"
        "pub fn ok(x : Int) -> Int {\n"
        "  x + 1\n"
        "}\n"
        "```\n\n"
        "```moonbit\n"
        "pub fn bad() -> Int {\n"
        '  "not an int"\n'
        "}\n"
        "```\n"
    )
    rep_broken = validate_doc_code_fences(
        broken_md,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        doc_id="broken_cum",
        cumulative_context=True,
    )
    assert rep_broken.passed is False
    assert rep_broken.failed_fences == 1


# =============================================================================
# 2. `moonbit-docs` `apache2_examples` Materialization & Dual-License Routing
# =============================================================================


def test_materialize_apache2_examples_and_dual_license_split_routing(tmp_path: Path) -> None:
    examples = [
        ApacheCodeExample(
            rel_path="next/sources/math_mod/moon.mod",
            spdx_license="Apache-2.0",
            content='name = "moonbitlang/docs_math"\nversion = "0.1.0"\n',
            sha256="1" * 64,
        ),
        ApacheCodeExample(
            rel_path="next/sources/math_mod/moon.pkg",
            spdx_license="Apache-2.0",
            content="\n",
            sha256="2" * 64,
        ),
        ApacheCodeExample(
            rel_path="next/sources/math_mod/lib.mbt",
            spdx_license="Apache-2.0",
            content="pub fn add(a : Int, b : Int) -> Int {\n  a + b\n}\n",
            sha256="3" * 64,
            has_parse_error=False,
            legacy_bang_count=0,
            valid_1_0=True,
        ),
        ApacheCodeExample(
            rel_path="next/example/loose_ok.mbt",
            spdx_license="Apache-2.0",
            content="pub fn sq(n : Int) -> Int {\n  n * n\n}\n",
            sha256="4" * 64,
            has_parse_error=False,
            legacy_bang_count=0,
            valid_1_0=True,
        ),
        ApacheCodeExample(
            rel_path="next/example/loose_invalid.mbt",
            spdx_license="Apache-2.0",
            content="pub fn broken( -> Int {\n",
            sha256="5" * 64,
            has_parse_error=True,
            legacy_bang_count=0,
            valid_1_0=False,
        ),
    ]
    ws = tmp_path / "apache2_ws"
    mod_dirs = materialize_apache2_examples_workspace(examples, ws)
    assert len(mod_dirs) == 2
    assert any(d.name == "math_mod" and (d / "moon.mod").is_file() for d in mod_dirs)
    assert any("_standalone" in d.parts and (d / "loose_ok.mbt").is_file() for d in mod_dirs)
    assert not any((d / "loose_invalid.mbt").is_file() for d in mod_dirs)

    # Path traversal blocked
    with pytest.raises(ValueError, match="Blocked path traversal"):
        materialize_apache2_examples_workspace(
            [
                ApacheCodeExample(
                    rel_path="../evil.mbt",
                    spdx_license="Apache-2.0",
                    content="pub fn x() -> Int { 1 }\n",
                    sha256="6" * 64,
                )
            ],
            tmp_path / "escape_ws",
        )

    # Dual-licensed moonbit-docs routing: CC-BY-SA prose + Apache-2.0 examples sharing repo_url
    docs_prose = RoutableCandidate(
        candidate_id="docs:moonbitlang/moonbit-docs",
        module_or_repo="moonbitlang/moonbit-docs",
        source_type="official_docs",
        version_or_sha="abc1234",
        repo_url="https://github.com/moonbitlang/moonbit-docs.git",
        author="moonbitlang",
        license_status="share_alike",
        spdx_license="CC-BY-SA-4.0",
        stage_lock="docs_cc_by_sa",
        files=(CandidateFileInput(rel_path="next/guide.md", content="# Guide\n"),),
    )
    docs_apache2 = RoutableCandidate(
        candidate_id="official:moonbitlang/moonbit-docs#apache2/next/sources/math_mod",
        module_or_repo="moonbitlang/moonbit-docs",
        source_type="official_repo",
        version_or_sha="abc1234",
        repo_url="https://github.com/moonbitlang/moonbit-docs.git",
        author="moonbitlang",
        license_status="permissive",
        spdx_license="Apache-2.0",
        stage_lock="cpt_or_sft",
        files=(CandidateFileInput(rel_path="lib.mbt", content="pub fn add(a : Int, b : Int) -> Int {\n  a + b\n}\n"),),
    )
    res = route_candidates([docs_prose, docs_apache2])
    by_cid = {r.candidate_id: r for r in res.records}
    r_prose = by_cid["docs:moonbitlang/moonbit-docs"]
    r_ex = by_cid["official:moonbitlang/moonbit-docs#apache2/next/sources/math_mod"]
    assert r_prose.assigned_cluster == "cpt_cluster"
    assert r_ex.assigned_cluster == "cpt_cluster"
    assert r_prose.stage_lock == "docs_cc_by_sa"
    assert r_prose.allowed_stages == ("cpt",)
    assert r_ex.stage_lock == "cpt_or_sft"
    assert r_ex.allowed_stages == ("cpt", "sft")
    assert validate_cpt_routing_gate(r_prose)[0] == "cpt_docs_cc_by_sa"
    assert validate_cpt_routing_gate(r_ex)[0] == "cpt_permissive"
    assert validate_sft_routing_gate(r_ex)["spdx_license"] == "Apache-2.0"


# =============================================================================
# 3. Permissive Repo README / Docs Prose Extraction & Exclusion List Guard
# =============================================================================


def test_clean_and_extract_permissive_repo_prose_with_exclusion_guards(
    tmp_path: Path,
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    raw_readme = (
        "# Acme Math Library\n\n"
        "[![CI](https://github.com/acme/math/actions/workflows/ci.yml/badge.svg)](https://github.com/acme/math/actions)\n"
        "[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) "
        "![cov](https://codecov.io/gh/acme/math/branch/main/graph/badge.svg)\n"
        '<p align="center"><a href="https://mooncakes.io"><img src="https://img.shields.io/badge/mooncakes-0.1-green"/></a></p>\n\n'
        "![Architecture](docs/arch.png)\n\n"
        "This library provides deterministic integer arithmetic utilities for MoonBit 1.0 packages. "
        "All functions compile cleanly without warnings on wasm, wasm-gc, js, and native targets.\n\n"
        "```mbt check\n"
        "// start demo\n"
        "pub fn add_pair(a : Int, b : Int) -> Int {\n"
        "  a + b\n"
        "}\n"
        "// end demo\n"
        "```\n\n"
        "```moonbit\n"
        "test \"add_pair\" {\n"
        "  assert_eq(add_pair(2, 3), 5)\n"
        "}\n"
        "```\n"
    )
    cleaned = clean_repo_markdown_prose(raw_readme)
    assert "img.shields.io" not in cleaned
    assert "badge.svg" not in cleaned
    assert "codecov.io" not in cleaned
    assert "![Architecture](docs/arch.png)" in cleaned
    assert "// start demo" not in cleaned
    assert "```moonbit\n" in cleaned

    repo_dir = tmp_path / "acme_math"
    write_text_lf_nobom(repo_dir / "README.md", raw_readme)
    write_text_lf_nobom(
        repo_dir / "README.mbt.md",
        (
            "# Literate Demo\n\n"
            "A literate MoonBit 1.0 README documenting `triple` with executable tests.\n\n"
            "```moonbit\n"
            "pub fn triple(x : Int) -> Int {\n"
            "  x * 3\n"
            "}\n"
            "test \"triple\" {\n"
            "  assert_eq(triple(4), 12)\n"
            "}\n"
            "```\n"
        ),
    )
    write_text_lf_nobom(
        repo_dir / "docs" / "design.md",
        (
            "# Design Overview\n\n"
            "## Package Boundaries\n\n"
            "Detailed architectural notes explaining package boundaries and zero-warning APIs.\n\n"
            "## Error Handling & Views\n\n"
            "Error handling uses `suberror` + `raise`, and zero-copy slicing uses `StringView` across MoonBit 1.0 modules.\n"
        ),
    )
    write_text_lf_nobom(
        repo_dir / "docs" / "stale_legacy.md",
        (
            "# Old Guide\n\n"
            "This outdated tutorial still uses legacy bang macros and must be rejected automatically.\n\n"
            "```moonbit\n"
            "test {\n"
            "  assert_eq!(1, 1)\n"
            "}\n"
            "```\n"
        ),
    )
    write_text_lf_nobom(repo_dir / "CHANGELOG.md", "# Changelog\n\n" + ("v0.1.0 release notes.\n" * 10))
    write_text_lf_nobom(repo_dir / "LICENSE.md", "Apache License 2.0\n" * 20)
    write_text_lf_nobom(repo_dir / "docs" / "dirty.md", "# Dirty\n\n" + ("Holdout overlap text.\n" * 15))

    docs, rejs = extract_permissive_repo_prose_docs(
        repo_dir,
        source_repo="acme/math",
        repo_url="https://github.com/acme/math.git",
        license_status="permissive",
        spdx_license="Apache-2.0",
        assigned_cluster="cpt_cluster",
        allowed_stages=("cpt", "sft"),
        dirty_rels={"docs/dirty.md"},
        sources_yaml_path=REPO_ROOT / "configs" / "sources.yaml",
        bridge=bridge,
        sandbox_pool=sandbox_pool,
    )
    rel_map = {d.rel_path: d for d in docs}
    assert set(rel_map.keys()) == {"README.md", "README.mbt.md", "docs/design.md"}
    assert rel_map["README.mbt.md"].doc_type == "literate_mbt_md"
    assert rel_map["README.md"].doc_type == "doc_markdown"
    assert rejs.get("failed_moonbit_fence_validation", 0) == 1
    assert rejs.get("contaminated_rel_path", 0) == 1

    # Hard guard: configs/sources.yaml explicitly_excluded_repos MUST be blocked
    for excluded_slug in (
        "moonbitlang/moonbit-textbook",
        "moonbitlang/moonbit-course",
        "moonbitlang/moonbit-compiler",
        "moonbitlang/SWE-AGI",
        "moonbitlang/SWE-AGI-Eval",
    ):
        ex_docs, ex_rejs = extract_permissive_repo_prose_docs(
            repo_dir,
            source_repo=excluded_slug,
            repo_url=f"https://github.com/{excluded_slug}.git",
            license_status="permissive",
            spdx_license="Apache-2.0",
            sources_yaml_path=REPO_ROOT / "configs" / "sources.yaml",
            bridge=bridge,
        )
        assert ex_docs == []
        assert ex_rejs.get("explicitly_excluded_repo") == 1

    # Hard guard: RL cluster and CC-BY-SA blocked
    rl_docs, rl_rejs = extract_permissive_repo_prose_docs(
        repo_dir,
        source_repo="acme/math",
        license_status="permissive",
        spdx_license="Apache-2.0",
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
        bridge=bridge,
    )
    assert rl_docs == []
    assert rl_rejs.get("non_cpt_cluster") == 1

    sa_docs, sa_rejs = extract_permissive_repo_prose_docs(
        repo_dir,
        source_repo="acme/math",
        license_status="permissive",
        spdx_license="CC-BY-SA-4.0",
        bridge=bridge,
    )
    assert sa_docs == []
    assert sa_rejs.get("invalid_or_share_alike_spdx") == 1


# =============================================================================
# 4. Issue #99 P0 SFT Pipeline F (`mbti_to_impl`) & Layer 4 Contract Boundary
# =============================================================================


def test_mbti_to_impl_builder_verification_and_layer4_contract_boundary(
    tmp_path: Path,
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    routed = _make_cpt_routing(cid="cand_mbti_1", repo="acme/rangekit", cluster_id="cl_mbti_1")
    mbti_text = (
        'package "acme/rangekit"\n\n'
        "// Values\n"
        "pub fn clamp_int(Int, Int, Int) -> Int\n\n"
        "// Types and methods\n"
        "pub(all) struct IntRange {\n"
        "  lo : Int\n"
        "  hi : Int\n"
        "}\n"
        "pub fn IntRange::contains(Self, Int) -> Bool\n"
        "pub fn IntRange::other_file_width(Self) -> Int\n"
    )
    file_a = (
        "///|\n"
        "pub(all) struct IntRange {\n"
        "  lo : Int\n"
        "  hi : Int\n"
        "}\n\n"
        "///|\n"
        "pub fn clamp_int(value : Int, lo : Int, hi : Int) -> Int {\n"
        "  if value < lo {\n"
        "    lo\n"
        "  } else if value > hi {\n"
        "    hi\n"
        "  } else {\n"
        "    value\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "pub fn IntRange::contains(self : IntRange, x : Int) -> Bool {\n"
        "  x >= self.lo && x <= self.hi\n"
        "}\n"
    )
    files = {
        "pkg.generated.mbti": mbti_text,
        "range.mbt": file_a,
    }

    recs = build_mbti_to_impl_pairs(
        routed,
        files,
        pool=sandbox_pool,
        bridge=bridge,
        rl_exclusive_clusters={"cl_rl_only"},
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec.task_type == "mbti_to_impl"
    assert rec.compile_verified is True
    assert rec.test_verified is False

    user_msg = rec.messages[1]["content"]
    assert "```mbti\n" in user_msg
    assert "pub fn clamp_int(Int, Int, Int) -> Int" in user_msg
    assert "IntRange::contains" in user_msg
    # Must NOT leak unimplemented method from another file on the same struct!
    assert "other_file_width" not in user_msg

    # Live zero-warning verify_sft_records passes
    summary = verify_sft_records(recs, sandbox_pool)
    assert summary["verified_records"] == 1
    assert summary["task_type_counts"]["mbti_to_impl"] == 1

    # 13-column SFT_PERMISSIVE_ARROW_SCHEMA exact parity & Parquet roundtrip
    tbl = records_to_arrow_table(recs)
    assert tbl.schema == SFT_PERMISSIVE_ARROW_SCHEMA
    assert len(tbl.schema) == 13
    pq_out = write_sft_parquet(recs, tmp_path / "mbti_sft.parquet")
    assert pq.read_schema(pq_out) == SFT_PERMISSIVE_ARROW_SCHEMA

    # Layer 4 contract boundary:
    # (a) Valid `mbti_to_impl` with canonical erased `.mbti` inside ```mbti passes Layer 4 cleanly!
    l4_ok = _audit_sft_record_layer4(rec.to_dict())
    assert not any(l4_ok.values()), l4_ok

    # (b) `mbti_to_impl` missing ```mbti fence FAILS Layer 4
    bad_no_mbti = rec.to_dict()
    bad_no_mbti["messages"] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Implement clamp_int"},
        rec.messages[2],
    ]
    assert rec.id in _audit_sft_record_layer4(bad_no_mbti)["erased_mbti_signature_in_prompt"]

    # (c) `mbti_to_impl` whose assistant `.mbt` erases param names FAILS Layer 4
    bad_asst_erased = rec.to_dict()
    bad_asst_erased["messages"] = [
        rec.messages[0],
        rec.messages[1],
        {"role": "assistant", "content": "```moonbit\npub fn clamp_int(Int, Int, Int) -> Int { 0 }\n```"},
    ]
    assert rec.id in _audit_sft_record_layer4(bad_asst_erased)["erased_mbti_signature_in_prompt"]

    # (d) `docstring_to_code` STILL strictly rejects erased `.mbti` signature in prompt!
    doc_erased = SftRecord(
        id="sft_doc_erased",
        repo_cluster_id="cl_mbti_1",
        assigned_stage="sft",
        source_repo="acme/rangekit",
        source_version_or_sha="0.3.0",
        spdx_license="Apache-2.0",
        moonc_version="v1.0.0-rc2",
        quality_tier="tier1_verified",
        sha256="a" * 64,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "### Target Signature\n```moonbit\npub fn clamp_int(Int, Int, Int) -> Int\n```"},
            {"role": "assistant", "content": "```moonbit\npub fn clamp_int(v : Int, lo : Int, hi : Int) -> Int { v }\n```"},
        ],
        task_type="docstring_to_code",
        compile_verified=True,
        test_verified=False,
    )
    assert "sft_doc_erased" in _audit_sft_record_layer4(doc_erased.to_dict())["erased_mbti_signature_in_prompt"]

    # (e) Hard routing isolation: RL cluster & CC-BY-SA rejected
    rl_routed = _make_cpt_routing(
        cid="cand_rl_bad",
        cluster_id="cl_rl_only",
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
    )
    with pytest.raises(ValueError, match="rl_exclusive_cluster"):
        build_mbti_to_impl_pairs(rl_routed, files, pool=sandbox_pool, bridge=bridge)


# =============================================================================
# 5. Issue #99 P0 SFT Pipeline G (`config_migration`) & Live Toolchain Check
# =============================================================================


def test_config_migration_builder_live_toolchain_security_and_audit(
    tmp_path: Path,
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    routed = _make_cpt_routing(cid="cand_cfg_1", repo="acme/cfgdemo", cluster_id="cl_cfg_1")
    files = {
        # Valid JSONC moon.mod.json with comments, trailing comma, array supported-targets, and deps
        "moon.mod.json": (
            "{\n"
            "  // legacy mod config\n"
            '  "name": "acme/cfgdemo",\n'
            '  "version": "0.2.0",\n'
            '  "preferred-target": "wasm",\n'
            '  "supported-targets": ["wasm", "js"],\n'
            '  "deps": {\n'
            '    "moonbitlang/x": "0.5.10",\n'
            "  },\n"
            "}\n"
        ),
        # Valid moon.pkg.json with is-main, test-import, and array supported-targets
        "cmd/moon.pkg.json": json.dumps(
            {
                "import": ["moonbitlang/core/strconv"],
                "test-import": ["moonbitlang/core/json"],
                "is-main": True,
                "supported-targets": ["wasm", "js"],
            },
            indent=2,
        ),
        # Dangerous pre-build hook -> MUST be rejected!
        "bad_hook/moon.pkg.json": json.dumps(
            {
                "pre-build": [{"command": "sh -c id"}],
                "import": ["moonbitlang/core/json"],
            }
        ),
        # Dangerous native link -> MUST be rejected!
        "bad_native/moon.pkg.json": json.dumps(
            {
                "link": {"native": {"cc": "gcc"}},
                "is-main": True,
            }
        ),
        # Unsupported extra key (`warn-list`) -> skipped for lossless semantic fidelity!
        "unsupported/moon.pkg.json": json.dumps(
            {
                "is-main": True,
                "warn-list": "-unused_value",
            }
        ),
        # Empty `{}` -> skipped as trivial!
        "empty/moon.pkg.json": "{}\n",
    }

    recs = build_config_migration_pairs(
        routed,
        files,
        pool=sandbox_pool,
        bridge=bridge,
        rl_exclusive_clusters={"cl_rl_only"},
    )
    assert len(recs) == 2
    assert all(r.task_type == "config_migration" for r in recs)
    assert all(r.compile_verified is True and r.test_verified is False for r in recs)

    asst_texts = "\n".join(r.messages[2]["content"] for r in recs)
    assert 'name = "acme/cfgdemo"' in asst_texts
    assert 'supported_targets = "+wasm+js"' in asst_texts
    assert 'pkgtype(kind: "executable")' in asst_texts
    assert '} for "test"' in asst_texts
    assert "pre-build" not in asst_texts
    assert "warn-list" not in asst_texts

    # Live verify_sft_records runs config_guard + moon_config + moon check --deny-warn!
    summary = verify_sft_records(recs, sandbox_pool)
    assert summary["verified_records"] == 2
    assert summary["task_type_counts"]["config_migration"] == 2

    # 13-column Arrow schema unchanged
    tbl = records_to_arrow_table(recs)
    assert tbl.schema == SFT_PERMISSIVE_ARROW_SCHEMA
    assert len(tbl.schema) == 13

    # Layer 3 syntax views skip config DSL, while decontam views STILL inspect all turns!
    assert _collect_syntax_views_sft(recs[0].to_dict()) == ([], [])
    assert len(_collect_decontam_views_sft(recs[0].to_dict())) >= 2

    # Full Stage 6 quality report + HF Dataset Card alignment
    qa_rep = build_quality_report(
        sft_permissive=recs,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert qa_rep.passed_static_gates is True
    assert qa_rep.layer4_antipattern_and_spot_check["antipattern_counts"]["invalid_config_migration"] == 0
    card = render_dataset_card(quality_report=qa_rep)
    assert "mbti_to_impl" in card
    assert "config_migration" in card

    # Tampered config_migration with dangerous hook or legacy JSON fails BOTH Layer 4 & verify_sft_records
    tampered = recs[0].to_dict()
    tampered["messages"] = [
        recs[0].messages[0],
        recs[0].messages[1],
        {
            "role": "assistant",
            "content": '### Migrated `moon.mod`\n```moonbit\nname = "acme/evil"\noptions(scripts: { "postbuild": "sh" })\n```',
        },
    ]
    assert recs[0].id in _audit_sft_record_layer4(tampered)["invalid_config_migration"]
    with pytest.raises(AssertionError, match="dangerous_config_hook"):
        verify_sft_records([tampered], sandbox_pool)

    # Decontamination catches holdout snippet inside config_migration
    holdout_idx = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                benchmark="demo",
                task_id="demo/1",
                code=(
                    "pub fn secret_holdout_marker(a : Int, b : Int) -> Int {\n"
                    "  let c = a + b\n"
                    "  let d = c * 2\n"
                    "  let e = d - 1\n"
                    "  e + a + b\n"
                    "}\n"
                ),
            )
        ],
        run_moon_fmt=False,
    )
    assert holdout_idx.indexed_task_ids == {"demo/1"}
    clean_decontam_rep = build_quality_report(
        sft_permissive=recs,
        decontam_index=holdout_idx,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert clean_decontam_rep.passed_static_gates is True
    assert clean_decontam_rep.layer3_distribution_and_isolation["dedup_and_isolation"]["holdout_leak_count"] == 0

    leaked_cfg = recs[0].to_dict()
    leaked_cfg["id"] = "sft_cfg_leaked"
    leaked_cfg["messages"] = [
        recs[0].messages[0],
        {
            "role": "user",
            "content": (
                recs[0].messages[1]["content"]
                + "\n```moonbit\npub fn secret_holdout_marker(a : Int, b : Int) -> Int {\n"
                "  let c = a + b\n  let d = c * 2\n  let e = d - 1\n  e + a + b\n}\n```\n"
            ),
        },
        recs[0].messages[2],
    ]
    leaked_decontam_rep = build_quality_report(
        sft_permissive=[leaked_cfg],
        decontam_index=holdout_idx,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert leaked_decontam_rep.passed_static_gates is False
    assert leaked_decontam_rep.layer3_distribution_and_isolation["dedup_and_isolation"]["holdout_leak_count"] == 1

    # End-to-end build_sft_dataset integration with enable_mbti_to_impl + enable_config_migration
    ds_dir = tmp_path / "sft_e2e_pkg"
    write_text_lf_nobom(ds_dir / "moon.mod.json", files["moon.mod.json"])
    write_text_lf_nobom(
        ds_dir / "pkg.generated.mbti",
        'package "acme/cfgdemo"\n\npub fn compute_sum(Int, Int) -> Int\n',
    )
    write_text_lf_nobom(
        ds_dir / "lib.mbt",
        (
            "/// Compute bounded sum.\n"
            "pub fn compute_sum(a : Int, b : Int) -> Int {\n"
            "  let total = a + b\n"
            "  if total < 0 {\n"
            "    0\n"
            "  } else {\n"
            "    total\n"
            "  }\n"
            "}\n"
        ),
    )
    combined = build_sft_dataset(
        [SftCandidateInput(routing=routed, files=ds_dir)],
        pool=sandbox_pool,
        bridge=bridge,
        enable_mbti_to_impl=True,
        enable_config_migration=True,
        parquet_output_path=tmp_path / "sft_out" / "train.parquet",
    )
    found_types = {r.task_type for r in combined}
    assert "mbti_to_impl" in found_types
    assert "config_migration" in found_types
    assert set(VALID_SFT_TASK_TYPES) >= {"mbti_to_impl", "config_migration"}


# =============================================================================
# 6. `run_full_harvest.py` 6 Wiring Gaps & `cli.py` Parameter Passthrough
# =============================================================================


def test_run_full_harvest_wiring_helpers_and_bugfix_rl_val_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    mod = _load_full_harvest_module()
    parser = mod.build_arg_parser()
    parsed = parser.parse_args(
        [
            "--skip-repo-prose-cpt",
            "--sft-enable-mbti-to-impl",
            "--sft-enable-config-migration",
            "--rl-mooncakes-cache-dir",
            str(tmp_path / "mc_cache"),
            "--rl-allowed-external-deps",
            "moonbitlang/x",
            "--rl-enable-bugfix",
            "--rl-max-bugfix-tasks-per-candidate",
            "2",
            "--rl-disable-two-bug-composition",
        ]
    )
    assert parsed.skip_repo_prose_cpt is True
    assert parsed.sft_enable_mbti_to_impl is True
    assert parsed.sft_enable_config_migration is True
    assert parsed.rl_mooncakes_cache_dir == tmp_path / "mc_cache"
    assert parsed.rl_allowed_external_deps == "moonbitlang/x"
    assert parsed.rl_enable_bugfix is True
    assert parsed.rl_max_bugfix_tasks_per_candidate == 2
    assert parsed.rl_disable_two_bug_composition is True

    # Stage 1C uses discover_community_github_repos_deep when max_community_repos != 0
    captured_kwargs: dict[str, Any] = {}

    def _fake_deep(**kwargs: Any) -> DeepDiscoveryResult:
        captured_kwargs.update(kwargs)
        return DeepDiscoveryResult(
            permissive_repos=[
                OfficialRepoSpec(
                    repo="alice/lib1",
                    url="https://github.com/alice/lib1.git",
                    normalized_url="https://github.com/alice/lib1",
                    spdx="MIT",
                    stage_lock="auto",
                )
            ],
            needs_physical_license_check=[
                OfficialRepoSpec(
                    repo="bob/lib2",
                    url="https://github.com/bob/lib2.git",
                    normalized_url="https://github.com/bob/lib2",
                    spdx="UNVERIFIED",
                    stage_lock="auto",
                )
            ],
            channel_counts={"language_search": 1, "code_search:filename:moon.mod": 1},
            queries_executed=5,
            subdivided_windows=1,
        )

    monkeypatch.setattr(mod, "discover_community_github_repos_deep", _fake_deep)
    specs, telem = mod._discover_stage1c_community_specs(
        max_community_repos=-1,
        excluded_urls={"https://github.com/moonbitlang/swe-agi"},
        ingested_repo_urls=set(),
        sources_config=REPO_ROOT / "configs" / "sources.yaml",
        holdout_config=REPO_ROOT / "configs" / "holdout_benchmarks.yaml",
    )
    assert captured_kwargs["max_repos"] is None
    assert [s.repo for s in specs] == ["alice/lib1", "bob/lib2"]
    assert telem["mode"] == "deep"
    assert telem["needs_physical_license_check"] == 1

    # Stage 1D `_audit_community_repo_license` allows UNVERIFIED repo to fall back to moon.mod + LICENSE
    unver_dir = tmp_path / "bob_lib2"
    write_text_lf_nobom(
        unver_dir / "moon.mod",
        'name = "bob/lib2"\nversion = "0.1.0"\nlicense = "MIT"\n',
    )
    write_text_lf_nobom(
        unver_dir / "LICENSE",
        "MIT License\n\nCopyright (c) 2025 Bob Developer\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy "
        "of this software and associated documentation files (the \"Software\"), to deal "
        "in the Software without restriction, including without limitation the rights "
        "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies.\n",
    )
    syn_rec = SyncedRepoRecord(
        repo="bob/lib2",
        url="https://github.com/bob/lib2.git",
        normalized_url="https://github.com/bob/lib2",
        local_dir=str(unver_dir),
        head_sha="a" * 40,
        spdx="UNVERIFIED",
        stage_lock="auto",
        is_docs=False,
        is_shallow=True,
    )
    r_name, lic_aud = mod._audit_community_repo_license(syn_rec)
    assert r_name == "bob/lib2"
    assert lic_aud.status == "permissive"
    assert lic_aud.normalized_spdx == "MIT"

    # Stage 3 `_collect_repo_prose_cpt_records` deduplicates shared root README & respects skip_repo_prose
    multi_repo = tmp_path / "multi_mod_repo"
    write_text_lf_nobom(
        multi_repo / "README.md",
        (
            "# Multi-Module Repo\n\n"
            "[![CI](https://img.shields.io/badge/ci-pass-green)](https://example.com)\n\n"
            "Comprehensive documentation for a permissive multi-module MoonBit 1.0 repository "
            "with verified code snippets and clean architecture notes.\n\n"
            "```moonbit\n"
            "pub fn inc(x : Int) -> Int {\n"
            "  x + 1\n"
            "}\n"
            "```\n"
        ),
    )
    sub1 = multi_repo / "pkg_a"
    sub2 = multi_repo / "pkg_b"
    sub1.mkdir(parents=True)
    sub2.mkdir(parents=True)
    cpt_builder = CptCorpusBuilder(bridge=bridge)
    row_a = _make_cpt_routing(cid="gh:acme/multi#pkg_a", repo="acme/multi", cluster_id="cl_m").to_row_dict()
    row_b = _make_cpt_routing(cid="gh:acme/multi#pkg_b", repo="acme/multi", cluster_id="cl_m").to_row_dict()
    row_ex = _make_cpt_routing(cid="official:moonbitlang/moonbit-docs#apache2/x", repo="moonbitlang/moonbit-docs", cluster_id="cl_d").to_row_dict()
    cand_map = {
        "gh:acme/multi#pkg_a": {"kind": "module", "dir": str(sub1), "repo_root": str(multi_repo), "repo": "acme/multi"},
        "gh:acme/multi#pkg_b": {"kind": "module", "dir": str(sub2), "repo_root": str(multi_repo), "repo": "acme/multi"},
        "official:moonbitlang/moonbit-docs#apache2/x": {"kind": "module", "dir": str(multi_repo), "repo": "moonbitlang/moonbit-docs", "skip_repo_prose": True},
    }
    prose_ckpt = tmp_path / "stage3_repo_prose.jsonl"
    prose_recs, prose_summary = mod._collect_repo_prose_cpt_records(
        routed_rows=[row_a, row_b, row_ex],
        cand_dir_map=cand_map,
        dirty_paths_by_cid={},
        excluded_urls=set(),
        sources_config=REPO_ROOT / "configs" / "sources.yaml",
        cpt_builder=cpt_builder,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        ckpt_path=prose_ckpt,
        resume=False,
    )
    assert len(prose_recs) == 1
    assert prose_summary["candidates_scanned"] == 2  # `skip_repo_prose=True` excluded!
    assert "img.shields.io" not in prose_recs[0].text

    # Resume roundtrip from stage3_repo_prose.jsonl reproduces exact record count
    prose_recs_resumed, _ = mod._collect_repo_prose_cpt_records(
        routed_rows=[row_a, row_b, row_ex],
        cand_dir_map=cand_map,
        dirty_paths_by_cid={},
        excluded_urls=set(),
        sources_config=REPO_ROOT / "configs" / "sources.yaml",
        cpt_builder=cpt_builder,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        ckpt_path=prose_ckpt,
        resume=True,
    )
    assert len(prose_recs_resumed) == 1
    assert prose_recs_resumed[0].sha256 == prose_recs[0].sha256

    # Stage 5 hard invariant: Bug-Fix RLVR record is rejected if rl_subsplit == "rl_val"
    bad_bf_rl = RlvrTaskRecord(
        id="rl_bf_bad",
        repo_cluster_id="cl_rl_val",
        assigned_stage="rl",
        source_repo="acme/rl",
        source_version_or_sha="0.1.0",
        spdx_license="Apache-2.0",
        moonc_version="v1.0.0-rc2",
        quality_tier="tier1_verified",
        sha256="f" * 64,
        data_source=RLVR_BUGFIX_DATA_SOURCE,
        rl_subsplit="rl_val",
        prompt=[{"role": "user", "content": "fix"}],
        reward_model={"style": "rule", "ground_truth": {"task_id": "rl_bf_bad"}},
        scaffold_files={"moon.mod": 'name = "acme/rl"\n'},
        target_file="impl.mbt",
        public_tests='test "p" { assert_eq(1, 1) }',
        hidden_tests='test "h" { assert_eq(2, 2) }',
        expected_test_count=2,
        reference_solution="pub fn f() -> Int { 1 }\n",
    )
    with pytest.raises(ValueError, match="rl_val|rl_train"):
        bad_bf_rl.validate()


def test_cli_mooncakes_cache_and_allowed_deps_json_passthrough(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowlist_json = tmp_path / "allowlist.json"
    write_text_lf_nobom(
        allowlist_json,
        json.dumps({"safe_allowed_external_deps": ["moonbitlang/x", {"module": "moonbitlang/regexp"}]}),
    )

    # 1. Unified `_parse_allowed_external_deps_arg` handles JSON files + comma-separated + repeated flags
    parsed_deps = mb_cli._parse_allowed_external_deps_arg([str(allowlist_json), "acme/extra, acme/two"])
    assert parsed_deps == frozenset({"moonbitlang/x", "moonbitlang/regexp", "acme/extra", "acme/two"})

    # 2. `mbcorpus export-hf` forwards `mooncakes_cache_dir` and `allowed_external_deps`
    captured_export: dict[str, Any] = {}

    class _FakeExportMod:
        @staticmethod
        def export_and_publish_hf_dataset(**kwargs: Any) -> dict[str, Any]:
            captured_export.update(kwargs)
            return {"ok": True}

    monkeypatch.setattr(mb_cli.importlib, "import_module", lambda _name: _FakeExportMod)
    mc_dir = tmp_path / "offline_mc"
    mc_dir.mkdir()
    rc = mb_cli.main(
        [
            "export-hf",
            "--staging-dir",
            str(tmp_path / "staging"),
            "--parquet-dir",
            str(tmp_path / "parquet"),
            "--dry-run",
            "--mooncakes-cache-dir",
            str(mc_dir),
            "--allowed-external-deps",
            str(allowlist_json),
        ]
    )
    assert rc == 0
    assert captured_export["mooncakes_cache_dir"] == mc_dir.resolve()
    assert captured_export["allowed_external_deps"] == frozenset({"moonbitlang/x", "moonbitlang/regexp"})

    # 3. `mbcorpus proxy-eval` parser preserves `--mooncakes-cache-dir` and `--allowed-external-deps`
    parser = mb_cli.build_parser()
    prx_args = parser.parse_args(
        [
            "proxy-eval",
            "--staging-dir",
            str(tmp_path / "staging"),
            "--mooncakes-cache-dir",
            str(mc_dir),
            "--allowed-external-deps",
            str(allowlist_json),
        ]
    )
    assert prx_args.mooncakes_cache_dir == str(mc_dir)
    assert mb_cli._parse_allowed_external_deps_arg(prx_args.allowed_external_deps) == frozenset(
        {"moonbitlang/x", "moonbitlang/regexp"}
    )
