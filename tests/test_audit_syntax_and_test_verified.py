"""Layer 3 syntax coverage for async/view/lexmatch and SFT total test_verified metrics."""

from __future__ import annotations

import hashlib
from typing import Any

from mbcorpus.quality.audit_report import (
    CORE_SYNTAX_FEATURES,
    QualityAuditConfig,
    build_quality_report,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cpt_module_pack(rec_id: str, mbt_body: str) -> dict[str, Any]:
    text = (
        "// === File: moon.mod ===\n"
        'name = "demo/syntax"\n'
        'version = "0.1.0"\n'
        "\n"
        "// === File: lib.mbt ===\n"
        f"{mbt_body}"
    )
    return {
        "id": rec_id,
        "repo_cluster_id": f"cluster_{rec_id}",
        "assigned_stage": "cpt",
        "source_repo": "demo/syntax",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc1",
        "quality_tier": "tier1_verified",
        "doc_type": "module_pack",
        "text": text,
        "token_count": 40,
        "sha256": _sha(rec_id + text),
    }


def _sft_row(
    rec_id: str,
    *,
    task_type: str,
    assistant_code: str,
    test_verified: bool,
) -> dict[str, Any]:
    assistant = f"```moonbit\n{assistant_code.rstrip()}\n```"
    return {
        "id": rec_id,
        "repo_cluster_id": f"cluster_{rec_id}",
        "assigned_stage": "sft",
        "source_repo": "demo/sft",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc1",
        "quality_tier": "tier1_verified",
        "sha256": _sha(rec_id + assistant),
        "messages": [
            {"role": "system", "content": "You are an expert MoonBit 1.0 engineer."},
            {"role": "user", "content": "Implement the requested function."},
            {"role": "assistant", "content": assistant},
        ],
        "task_type": task_type,
        "compile_verified": True,
        "test_verified": test_verified,
    }


def _matrix(report_rows: dict[str, Any]) -> dict[str, dict[str, Any]]:
    report = build_quality_report(
        **report_rows,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    matrix = report.layer3_distribution_and_isolation["syntax_coverage_matrix"]
    assert set(matrix.keys()) == set(CORE_SYNTAX_FEATURES)
    return matrix


def test_core_syntax_features_include_async_view_and_lexmatch() -> None:
    assert {"async_fn", "view_types", "lexmatch"} <= set(CORE_SYNTAX_FEATURES)


def test_syntax_matrix_ignores_comment_and_string_decoys() -> None:
    decoy = (
        "// async fn foo()\n"
        "/// StringView BytesView ArrayView\n"
        "/* lexmatch hidden */\n"
        'pub fn decoy() -> String {\n'
        '  let a = "async fn foo()"\n'
        '  let b = "StringView"\n'
        '  let c = "lexmatch"\n'
        "  a + b + c\n"
        "}\n"
    )
    matrix = _matrix({"cpt_permissive": [_cpt_module_pack("cpt_decoy", decoy)]})
    assert matrix["async_fn"]["doc_count"] == 0
    assert matrix["async_fn"]["occurrence_count"] == 0
    assert matrix["view_types"]["doc_count"] == 0
    assert matrix["view_types"]["occurrence_count"] == 0
    assert matrix["lexmatch"]["doc_count"] == 0
    assert matrix["lexmatch"]["occurrence_count"] == 0


def test_syntax_matrix_counts_real_async_view_and_lexmatch() -> None:
    real_code = (
        "///|\n"
        "pub async fn fetch_view(src : StringView) -> BytesView {\n"
        "  ignore(src)\n"
        '  b""\n'
        "}\n\n"
        "///|\n"
        "pub fn span_len(xs : ArrayView[Int]) -> Int {\n"
        "  xs.length()\n"
        "}\n\n"
        "///|\n"
        "pub fn scan_tokens(src : String) -> Int {\n"
        "  lexmatch src {\n"
        "    _ => 0\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        'async test "async_view_smoke" {\n'
        "  ignore(@async.dummy)\n"
        "}\n"
    )
    matrix = _matrix({"cpt_permissive": [_cpt_module_pack("cpt_real_syntax", real_code)]})
    assert matrix["async_fn"]["doc_count"] == 1
    assert matrix["async_fn"]["occurrence_count"] >= 3
    assert matrix["view_types"]["doc_count"] == 1
    assert matrix["view_types"]["occurrence_count"] >= 3
    assert matrix["lexmatch"]["doc_count"] == 1
    assert matrix["lexmatch"]["occurrence_count"] >= 1


def test_sft_total_test_verified_metrics_are_backward_compatible() -> None:
    d2c_verified = _sft_row(
        "sft:d2c:verified",
        task_type="docstring_to_code",
        assistant_code=(
            "///|\n"
            "pub fn add1(x : Int) -> Int {\n"
            "  x + 1\n"
            "}\n"
        ),
        test_verified=True,
    )
    repair_inline = _sft_row(
        "sft:repair:inline",
        task_type="compiler_repair",
        assistant_code=(
            "///|\n"
            'test "add1" {\n'
            "  assert_eq(1 + 1, 2)\n"
            "}\n"
        ),
        test_verified=True,
    )
    d2c_unverified = _sft_row(
        "sft:d2c:plain",
        task_type="docstring_to_code",
        assistant_code=(
            "///|\n"
            "pub fn sub1(x : Int) -> Int {\n"
            "  x - 1\n"
            "}\n"
        ),
        test_verified=False,
    )
    report = build_quality_report(
        sft_permissive=[d2c_verified, repair_inline, d2c_unverified],
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    sft_l1 = report.layer1_toolchain_truth["sft_permissive"]
    assert sft_l1["test_bearing_count"] == 1
    assert sft_l1["test_verified_count"] == 1
    assert sft_l1["test_verified_rate"] == 1.0
    assert sft_l1["total_test_verified_count"] == 2
    assert sft_l1["total_test_verified_share"] == 2 / 3

    empty = build_quality_report()
    empty_sft = empty.layer1_toolchain_truth["sft_permissive"]
    assert empty_sft["total_test_verified_count"] == 0
    assert empty_sft["total_test_verified_share"] == 0.0
