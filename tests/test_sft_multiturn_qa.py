"""PR 4 (`feat/sft-multiturn-qa`) comprehensive tests.

Covers:
  1. Multi-category mutator & balanced sampling (breaking `[E3002]` monopoly) +
     read-only package test isolation (`_collect_bounded_sft_bundle`, `_is_test_or_deprecated_path`
     guard in `build_compiler_repair_pairs`, out-of-band `readonly_test_files` -> `test_verified=True`).
  2. Multi-turn SFT (`len(messages) >= 5`) verification in `verify_sft_records` and `audit_report`:
     - Turn 1 broken code + Turn 2 diagnostic echo containing `double_option` / `internal_exposure`
       + Turn 3 zero-warning repaired code PASSES both `verify_sft_records` and `build_quality_report`.
     - Syntax coverage matrix counts ONLY `messages[-1]` for multi-turn `compiler_repair`.
     - Tampered final assistant turn (`messages[-1]`) STILL fails both gates.
  3. Layer 3 decontam blind-spot closures:
     - `audit_report` catches holdout leaks inside `### Broken Code` and across all `user` / `assistant` turns.
     - `HfPeftTrlProxyRunner._collect_post_train_decontam_texts` scans all `user + assistant` turns.
  4. Noise trimming & no-mid-truncation filtering:
     - `.mbti` referenced-symbol pruning (`trim_mbti_to_referenced_symbols`) + hard `<= 4,096` token budget.
     - `<= 4`-line mechanical getter detection & ratio capping (`<= 15%`) + explicit QA report counts.
     - `HfPeftTrlProxyRunner._encode_sft_masked_chat` returns `None` on over-length multi-turn samples
       (zero left/right mid-truncation) and `_encode_sft_dataset_masked_chat` filters them cleanly.
  5. Zero-API-cost local multi-turn generator (`scripts/generate_multiturn_repair_sft.py`):
     - Hard `rl_exclusive` cluster overlap rejection (`ValueError`).
     - End-to-end mock HTTP + live `SnippetSandboxPool` + `ModuleWorkspaceRunner` isolated package
       `moon test` (`test_verified=True`), standalone `verify_sft_records` 100% green, zero-leak
       Turn-1 diagnostics, and full-turn `HoldoutDecontamIndex` blocking.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from mbcorpus.builders.sft_builder import (
    SftRecord,
    build_compiler_repair_pairs,
    build_docstring_to_code_pairs,
    downsample_mechanical_getters,
    estimate_sft_messages_tokens,
    is_mechanical_getter_code,
    trim_mbti_to_referenced_symbols,
    verify_sft_records,
)
from mbcorpus.export.eval_harness import OpenAICompatibleEvalClient
from mbcorpus.export.proxy_eval import HfPeftTrlProxyRunner
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.audit_report import (
    QualityAuditConfig,
    _audit_sft_record_layer4,
    _collect_decontam_views_sft,
    _collect_syntax_views_sft,
    build_quality_report,
)
from mbcorpus.quality.decontaminate import (
    CandidateFileInput,
    HoldoutCodeSnippet,
    HoldoutDecontamIndex,
)
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_live_moon() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_live_moon()
requires_moon = pytest.mark.skipif(
    not HAS_MOON,
    reason="MoonBit `moon` / `moonrun` toolchain not installed on this runner",
)


def _load_script_module(script_name: str) -> Any:
    script_path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cpt_routed_row(
    *,
    candidate_id: str = "cand_mt_01",
    module_or_repo: str = "acme/mtkit",
    repo_cluster_id: str = "cluster_cpt_mt_01",
    assigned_cluster: str = "cpt_cluster",
    allowed_stages: tuple[str, ...] = ("cpt", "sft"),
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=candidate_id,
        source_type="mooncakes",
        module_or_repo=module_or_repo,
        version_or_sha="0.1.0",
        normalized_repo_url=f"https://github.com/{module_or_repo}",
        author="acme",
        repo_cluster_id=repo_cluster_id,
        cluster_member_count=1,
        assigned_cluster=assigned_cluster,  # type: ignore[arg-type]
        allowed_stages=allowed_stages,
        rl_subsplit="",
        license_status="permissive",
        spdx_license="Apache-2.0",
        stage_lock="auto",
        quality_tier="tier1_verified",
        impl_file_count=1,
        test_file_count=1,
        test_block_count=2,
        routing_reason="cpt_sft_permissive_pool",
    )


def _make_multiturn_sft_dict(
    *,
    rec_id: str = "sft_mt_01",
    turn1_broken: str,
    turn2_diag_user: str,
    turn3_final: str,
    user0_extra: str = "",
    test_verified: bool = True,
) -> dict[str, Any]:
    user0 = (
        "### Specification\nCompute clamped sum of positive integers.\n\n"
        f"{user0_extra}"
        "### Target Signature\n```moonbit\npub fn clamp_sum(x : Int, y : Int) -> Int\n```"
    )
    return {
        "id": rec_id,
        "repo_cluster_id": "cluster_cpt_mt_01",
        "assigned_stage": "sft",
        "source_repo": "acme/mtkit",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc1+3c0520448",
        "quality_tier": "tier1_verified",
        "sha256": "f" * 64,
        "messages": [
            {"role": "system", "content": "You are a MoonBit 1.0 compiler repair assistant."},
            {"role": "user", "content": user0},
            {"role": "assistant", "content": f"```moonbit\n{turn1_broken.strip()}\n```"},
            {"role": "user", "content": turn2_diag_user},
            {"role": "assistant", "content": f"```moonbit\n{turn3_final.strip()}\n```"},
        ],
        "task_type": "compiler_repair",
        "compile_verified": True,
        "test_verified": test_verified,
    }


@pytest.fixture(scope="session")
def live_bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("moon/moonrun unavailable")
    b = MbtCoreBridge(repo_root=REPO_ROOT)
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def live_pool(tmp_path_factory: pytest.TempPathFactory, live_bridge: MbtCoreBridge) -> SnippetSandboxPool:
    return SnippetSandboxPool(
        pool_dir=tmp_path_factory.mktemp("pr4_mt_pool"),
        bridge=live_bridge,
        pool_size=1,
        test_timeout_sec=15.0,
    )


# ---------------------------------------------------------------------------
# 1. Read-Only Package Test Isolation & Multi-Category Balanced Mutator
# ---------------------------------------------------------------------------


def test_collect_bounded_sft_bundle_keeps_tests_strictly_isolated(tmp_path: Path) -> None:
    harvest_mod = _load_script_module("run_full_harvest.py")
    (tmp_path / "pkg.generated.mbti").write_text('package "acme/demo"\n', encoding="utf-8")
    (tmp_path / "lib.mbt").write_text("pub fn add(a : Int, b : Int) -> Int { a + b }\n", encoding="utf-8")
    (tmp_path / "lib_test.mbt").write_text('test "t" { assert_eq(@demo.add(1, 2), 3) }\n', encoding="utf-8")
    (tmp_path / "lib_wbtest.mbt").write_text('test "wb" { assert_eq(add(2, 3), 5) }\n', encoding="utf-8")
    (tmp_path / "lib_bench.mbt").write_text("pub fn b() -> Unit { () }\n", encoding="utf-8")

    bundle = harvest_mod._collect_bounded_sft_bundle(tmp_path, dirty_rels=set(), max_mbt_files=12)
    impl_rels = [f.rel_path for f in bundle.impl_and_interface_files]
    ro_test_rels = [f.rel_path for f in bundle.readonly_test_files]

    assert impl_rels == ["pkg.generated.mbti", "lib.mbt"]
    assert ro_test_rels == ["lib_test.mbt", "lib_wbtest.mbt"]
    # Backward-compatible `_collect_bounded_sft_files` must never include test files
    assert [f.rel_path for f in harvest_mod._collect_bounded_sft_files(tmp_path, set())] == impl_rels


@requires_moon
def test_live_compiler_repair_balanced_categories_and_readonly_test_isolation(
    tmp_path: Path,
    live_pool: SnippetSandboxPool,
    live_bridge: MbtCoreBridge,
) -> None:
    routed = _make_cpt_routed_row(candidate_id="cand_bal_01", module_or_repo="acme/bal")
    # Write a real minimal MoonBit 1.0 package with separate read-only `*_wbtest.mbt`
    pkg_dir = tmp_path / "bal_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "moon.mod").write_text('name = "acme/bal"\nversion = "0.1.0"\n', encoding="utf-8")
    (pkg_dir / "moon.pkg").write_text("\n", encoding="utf-8")
    impl_src = (
        "///|\n"
        "pub(all) suberror StepErr {\n"
        "  BadStep\n"
        "}\n\n"
        "///|\n"
        "fn inc_once(v : Int) -> Int {\n"
        "  v + 1\n"
        "}\n\n"
        "///|\n"
        "pub fn walk_sum(xs : Array[Int], opt : Int?) -> Int raise StepErr {\n"
        "  if xs.length() == 0 {\n"
        "    raise BadStep\n"
        "  }\n"
        "  let mut acc = xs.length()\n"
        "  acc = inc_once(acc)\n"
        "  let bonus = match opt {\n"
        "    Some(v) => v\n"
        "    None => 0\n"
        "  }\n"
        "  acc + bonus\n"
        "}\n"
    )
    wbtest_src = (
        "///|\n"
        'test "walk_sum_ok" {\n'
        "  assert_eq(walk_sum([10, 20], Some(5)), 8)\n"
        "  assert_eq(walk_sum([10], None), 2)\n"
        "}\n"
    )
    (pkg_dir / "lib.mbt").write_text(impl_src, encoding="utf-8")
    (pkg_dir / "lib_wbtest.mbt").write_text(wbtest_src, encoding="utf-8")

    # Even if someone mistakenly passes `lib_wbtest.mbt` inside `files`, `_is_test_or_deprecated_path`
    # MUST ignore it in `files` while `readonly_test_files` verifies `test_verified=True`!
    runner = ModuleWorkspaceRunner(bridge=live_bridge, timeout_sec=30.0)
    recs = build_compiler_repair_pairs(
        routed,
        [
            CandidateFileInput(rel_path="lib.mbt", content=impl_src),
            CandidateFileInput(rel_path="lib_wbtest.mbt", content=wbtest_src),
        ],
        readonly_test_files=[CandidateFileInput(rel_path="lib_wbtest.mbt", content=wbtest_src)],
        package_dir=pkg_dir,
        module_runner=runner,
        pool=live_pool,
        bridge=live_bridge,
        max_mutations_per_file=5,
    )
    assert len(recs) >= 4
    # None of the emitted repair prompts/answers may contain test file contents (`walk_sum_ok`)
    for rec in recs:
        assert rec.test_verified is True
        joined = "\n".join(m["content"] for m in rec.messages)
        assert "walk_sum_ok" not in joined

    # Check error diversity: must include non-E3002 semantic compiler error codes (e.g. E4014/E4087/E4122/E4015/E4080/E0011/E3005)
    non_e3002 = 0
    for rec in recs:
        diag_part = rec.messages[1]["content"]
        if any(
            code in diag_part
            for code in ("E4014", "E4087", "E4122", "E4015", "E4080", "E0011", "E3005")
        ):
            non_e3002 += 1
    assert non_e3002 >= 4

    verify_summary = verify_sft_records(recs, live_pool)
    assert verify_summary["verified_records"] == len(recs)


# ---------------------------------------------------------------------------
# 2. Multi-Turn SFT QA Contract (`verify_sft_records` + `audit_report`)
# ---------------------------------------------------------------------------


@requires_moon
def test_live_five_turn_sft_passes_verify_and_audit_with_antipattern_diag_echo(
    live_pool: SnippetSandboxPool,
) -> None:
    # Turn 1 intentionally has a real compile error + pre-1.0 bang + `@pkg/internal` + `x? : Int?`
    # Turn 2 `user[1]` echoes `moonc` diagnostics mentioning both `x? : Int?` and `@pkg/internal.Secret`
    # Turn 3 `messages[-1]` is clean zero-warning MoonBit 1.0!
    turn1_broken = (
        "pub fn clamp_sum(x? : Int?, y : @pkg/internal.Secret) -> Int {\n"
        "  assert_eq!(1, 1)\n"
        "  let acc = 0\n"
        "  acc = 1\n"
        "  acc\n"
        "}\n"
    )
    turn2_diag = (
        "Your previous MoonBit 1.0 code failed `moon check` with the following compiler error(s):\n\n"
        "```text\n"
        "ERROR [E4087] impl.mbt:3:3: The variable acc is not mutable.\n"
        "1 | pub fn clamp_sum(x? : Int?, y : @pkg/internal.Secret) -> Int {\n"
        "```\n\n"
        "Also avoid `@pkg/internal.Secret` and `x? : Int?`."
    )
    turn3_clean = (
        "///|\n"
        "pub fn clamp_sum(x : Int, y : Int) -> Int {\n"
        "  let sum = x + y\n"
        "  if sum < 0 {\n"
        "    0\n"
        "  } else {\n"
        "    sum\n"
        "  }\n"
        "}\n"
    )
    mt_rec = _make_multiturn_sft_dict(
        rec_id="sft_mt_clean_01",
        turn1_broken=turn1_broken,
        turn2_diag_user=turn2_diag,
        turn3_final=turn3_clean,
        test_verified=True,
    )

    # 1. `verify_sft_records` must PASS by verifying ONLY `messages[-1]`!
    v_res = verify_sft_records([mt_rec], live_pool)
    assert v_res["verified_records"] == 1

    # 2. Layer 4 audit must NOT false-flag Turn 1 broken code or Turn 2 diagnostic echo (`user[1:]`)!
    l4 = _audit_sft_record_layer4(mt_rec)
    assert not any(l4.values()), f"Unexpected Layer 4 violations: {l4}"

    # 3. Full `build_quality_report` must pass cleanly AND syntax coverage must count ONLY `messages[-1]`!
    qa = build_quality_report(
        sft_permissive=[mt_rec],
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert qa.passed_static_gates is True, f"QA failed: {qa.violations}"
    assert qa.layer1_toolchain_truth["sft_permissive"]["multiturn_record_count"] == 1
    assert qa.layer1_toolchain_truth["sft_permissive"]["legacy_bang_violation_count"] == 0

    # Syntax coverage view must contain ONLY `turn3_clean` (no `turn1_broken` `assert_eq!` or `user[0]` `Target Signature`)
    mbt_views, mbti_views = _collect_syntax_views_sft(mt_rec)
    assert len(mbt_views) == 1
    assert "if sum < 0" in mbt_views[0]
    assert "assert_eq!" not in mbt_views[0]
    assert mbti_views == []

    # 4. Negative check: if final turn `messages[-1]` has a warning or double-Option, BOTH gates MUST reject!
    bad_final_rec = _make_multiturn_sft_dict(
        rec_id="sft_mt_bad_final",
        turn1_broken=turn1_broken,
        turn2_diag_user=turn2_diag,
        turn3_final="pub fn clamp_sum(x? : Int?, y : Int) -> Int {\n  let _ = x\n  y\n}\n",
        test_verified=True,
    )
    with pytest.raises(AssertionError, match="double-Option"):
        verify_sft_records([bad_final_rec], live_pool)
    bad_l4 = _audit_sft_record_layer4(bad_final_rec)
    assert "sft_mt_bad_final" in bad_l4["double_option_antipattern"]


# ---------------------------------------------------------------------------
# 3. Layer 3 Decontam Blind-Spot Closures (`Broken Code` + `user` turns + `proxy_eval`)
# ---------------------------------------------------------------------------


def test_decontam_closures_catch_broken_code_user_turns_and_proxy_recheck() -> None:
    holdout_secret = (
        "pub fn unique_holdout_cipher(n : Int, k : Int) -> Int {\n"
        "  let a = n * 37 + k * 19\n"
        "  let b = (a ^ 0x5A3) + 17\n"
        "  if b % 3 == 0 { b / 3 } else { b * 2 + 1 }\n"
        "}\n"
    )
    decontam_idx = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                task_id="holdout/cipher_01",
                benchmark="mceval_hard",
                code=holdout_secret,
                tests='test {\n  assert_eq(unique_holdout_cipher(7, 5), 12345)\n}\n',
            )
        ],
        run_moon_fmt=False,
    )

    # Case A: Holdout code hidden inside `### Broken Code` of single-turn `compiler_repair`
    broken_leak_rec = {
        "id": "sft_broken_leak",
        "repo_cluster_id": "cluster_cpt_leak",
        "assigned_stage": "sft",
        "source_repo": "acme/clean_name",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "MIT",
        "moonc_version": "v1.0.0-rc1+3c0520448",
        "quality_tier": "tier1_verified",
        "sha256": "1" * 64,
        "messages": [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": (
                    "Fix this code:\n\n"
                    f"### Broken Code\n```moonbit\n{holdout_secret}\n```\n\n"
                    "### Compiler Diagnostics (`moonc`)\n```text\nERROR\n```"
                ),
            },
            {
                "role": "assistant",
                "content": "```moonbit\npub fn safe_replacement(x : Int) -> Int {\n  x + 1\n}\n```",
            },
        ],
        "task_type": "compiler_repair",
        "compile_verified": True,
        "test_verified": False,
    }
    views_broken = _collect_decontam_views_sft(broken_leak_rec)
    assert any("unique_holdout_cipher" in v for v in views_broken)
    qa_broken = build_quality_report(
        sft_permissive=[broken_leak_rec],
        decontam_index=decontam_idx,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert qa_broken.passed_static_gates is False
    assert qa_broken.layer3_distribution_and_isolation["dedup_and_isolation"]["holdout_leak_count"] == 1

    # Case B: Holdout code hidden inside Turn 1 `user[0]` of a 5-turn SFT record
    mt_user_leak = _make_multiturn_sft_dict(
        rec_id="sft_mt_user_leak",
        user0_extra=f"### Reference Context\n```moonbit\n{holdout_secret}\n```\n\n",
        turn1_broken="pub fn clamp_sum(x : Int, y : Int) => Int { x + y }\n",
        turn2_diag_user="ERROR [E3002]",
        turn3_final="pub fn clamp_sum(x : Int, y : Int) -> Int {\n  x + y\n}\n",
        test_verified=False,
    )
    qa_mt_leak = build_quality_report(
        sft_permissive=[mt_user_leak],
        decontam_index=decontam_idx,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert qa_mt_leak.passed_static_gates is False
    assert qa_mt_leak.layer3_distribution_and_isolation["dedup_and_isolation"]["holdout_leak_count"] == 1

    # Case C: `proxy_eval` post-train decontam recheck MUST collect ALL `user + assistant` turns!
    collected = HfPeftTrlProxyRunner._collect_post_train_decontam_texts(
        cpt_rows=[],
        sft_examples=[{"messages": mt_user_leak["messages"]}],
        rl_train_rows=[],
    )
    assert any("unique_holdout_cipher" in txt for txt in collected)
    assert any("ERROR [E3002]" in txt for txt in collected)
    assert any("pub fn clamp_sum(x : Int, y : Int) -> Int" in txt for txt in collected)


# ---------------------------------------------------------------------------
# 4. Noise Trimming (`.mbti` + `<= 4096` tok + Getter Cap) & No Mid-Truncation
# ---------------------------------------------------------------------------


def test_mbti_symbol_trimming_token_cap_and_mechanical_getter_downsampling() -> None:
    # Build a bloated `.mbti` with 80 unrelated symbols + 2 referenced types (`Config`, `Mode`)
    bloated_lines = [
        'package "acme/bigpkg"',
        "",
        "pub struct Mode {\n  fast : Bool\n}",
        "pub struct Config {\n  mode : Mode\n  scale : Int\n}",
        "pub fn compute_score(Config, Int) -> Int",
    ]
    for idx in range(80):
        bloated_lines.append(
            f"pub fn unrelated_helper_{idx:03d}(Int, String, Bool, Double) -> Array[Int]"
        )
    bloated_mbti = "\n".join(bloated_lines) + "\n"

    trimmed = trim_mbti_to_referenced_symbols(
        bloated_mbti,
        "compute_score",
        target_signature="pub fn compute_score(cfg : Config, base : Int) -> Int",
        reference_code="pub fn compute_score(cfg : Config, base : Int) -> Int {\n  if cfg.mode.fast { base } else { base * cfg.scale }\n}\n",
        max_tokens=128,
    )
    assert "compute_score" not in trimmed
    assert "pub struct Config" in trimmed
    assert "pub struct Mode" in trimmed  # 1-hop transitive dependency preserved!
    assert "unrelated_helper_000" not in trimmed
    assert "unrelated_helper_079" not in trimmed

    # Verify `build_docstring_to_code_pairs` trims oversized `.mbti` & records `mbti_trimmed_count`
    class _OfflinePool:
        bridge = None

        def format_code(self, source: str) -> str:
            return source.strip() + "\n"

        def check_snippet(self, impl_code: str, **_kwargs: Any) -> tuple[bool, bool, list[Any], str]:
            return True, False, [], ""

    mbt_src = (
        "///|\n"
        "pub struct Mode {\n  fast : Bool\n}\n\n"
        "///|\n"
        "pub struct Config {\n  mode : Mode\n  scale : Int\n}\n\n"
        "///|\n"
        "/// Compute weighted score from `cfg` and `base`.\n"
        "pub fn compute_score(cfg : Config, base : Int) -> Int {\n"
        "  if cfg.mode.fast {\n"
        "    base\n"
        "  } else {\n"
        "    base * cfg.scale\n"
        "  }\n"
        "}\n"
    )
    stats: dict[str, int] = {}
    recs = build_docstring_to_code_pairs(
        _make_cpt_routed_row(),
        {"pkg.generated.mbti": bloated_mbti, "score.mbt": mbt_src},
        pool=_OfflinePool(),  # type: ignore[arg-type]
        bridge=None,
        moonc_version="v1.0.0-rc1+3c0520448",
        max_mbti_tokens=128,
        max_sft_tokens=4096,
        stats=stats,
    )
    assert len(recs) == 1
    assert stats.get("mbti_trimmed_count", 0) == 1
    assert estimate_sft_messages_tokens(recs[0].messages) <= 4096
    assert "unrelated_helper_050" not in recs[0].messages[1]["content"]

    # Mechanical getter detection & `<= 15%` downsampling
    assert is_mechanical_getter_code("///|\npub fn Box::val(self : Box) -> Int {\n  self.val\n}\n") is True
    assert is_mechanical_getter_code(
        "///|\npub fn clamp(x : Int) -> Int {\n  if x < 0 { 0 } else { x }\n}\n"
    ) is False

    sample_records: list[SftRecord] = []
    # 17 algorithmic non-getters + 10 mechanical getters (initial share = 10/27 = 37.0%)
    for i in range(17):
        code = (
            f"pub fn algo_{i}(n : Int) -> Int {{\n"
            f"  let mut s = 0\n"
            f"  for k in 0..<n {{\n"
            f"    s = s + k + {i}\n"
            f"  }}\n"
            f"  s\n"
            f"}}\n"
        )
        sample_records.append(
            SftRecord(
                id=f"sft_algo_{i:02d}",
                repo_cluster_id="cluster_cpt_mt_01",
                assigned_stage="sft",
                source_repo="acme/bigpkg",
                source_version_or_sha="0.1.0",
                spdx_license="MIT",
                moonc_version="v1.0.0-rc1+3c0520448",
                quality_tier="tier1_verified",
                sha256=f"{i:064x}",
                messages=[
                    {"role": "system", "content": "sys"},
                    {
                        "role": "user",
                        "content": f"### Specification\nAlgo {i}.\n\n### Target Signature\n```moonbit\npub fn algo_{i}(n : Int) -> Int\n```",
                    },
                    {"role": "assistant", "content": f"```moonbit\n{code}```"},
                ],
                task_type="docstring_to_code",
                compile_verified=True,
                test_verified=False,
            )
        )
    for j in range(10):
        code = f"pub fn Point::f_{j}(self : Point) -> Int {{\n  self.v_{j}\n}}\n"
        sample_records.append(
            SftRecord(
                id=f"sft_getter_{j:02d}",
                repo_cluster_id="cluster_cpt_mt_01",
                assigned_stage="sft",
                source_repo="acme/bigpkg",
                source_version_or_sha="0.1.0",
                spdx_license="MIT",
                moonc_version="v1.0.0-rc1+3c0520448",
                quality_tier="tier1_verified",
                sha256=f"{100 + j:064x}",
                messages=[
                    {"role": "system", "content": "sys"},
                    {
                        "role": "user",
                        "content": f"### Specification\nGetter {j}.\n\n### Target Signature\n```moonbit\npub fn Point::f_{j}(self : Point) -> Int\n```",
                    },
                    {"role": "assistant", "content": f"```moonbit\n{code}```"},
                ],
                task_type="docstring_to_code",
                compile_verified=True,
                test_verified=False,
            )
        )

    downsampled, ds_stats = downsample_mechanical_getters(sample_records, max_ratio=0.15, seed=42)
    assert ds_stats["mechanical_getter_total_before"] == 10
    assert ds_stats["mechanical_getter_kept"] == 3  # floor(0.15/0.85 * 17) = 3 -> 3 / 20 = 15.0%
    assert ds_stats["mechanical_getter_downsampled_count"] == 7
    assert len(downsampled) == 20
    assert ds_stats["mechanical_getter_kept"] / len(downsampled) <= 0.15 + 1e-9

    # QA report explicitly surfaces both observed and upstream trimming/downsampling counts
    qa = build_quality_report(
        sft_permissive=downsampled,
        upstream_filter_summary={
            "sft_mbti_trimmed_count": stats["mbti_trimmed_count"],
            "sft_dropped_over_max_tokens_count": 2,
            "sft_mechanical_getter_downsampled_count": ds_stats["mechanical_getter_downsampled_count"],
        },
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    sft_l1 = qa.layer1_toolchain_truth["sft_permissive"]
    assert sft_l1["mechanical_getter_count"] == 3
    assert sft_l1["mechanical_getter_share"] == pytest.approx(0.15)
    assert sft_l1["upstream_mbti_trimmed_count"] == 1
    assert sft_l1["upstream_dropped_over_max_tokens_count"] == 2
    assert sft_l1["upstream_mechanical_getter_downsampled_count"] == 7


def test_encode_sft_masked_chat_filters_overlength_multiturn_without_truncation() -> None:
    class _WhitespaceTok:
        chat_template = None
        eos_token_id = 999

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            toks = [1 + (abs(hash(w)) % 500) for w in text.split()]
            return ([1] + toks) if add_special_tokens else toks

    tok = _WhitespaceTok()
    short_mt = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "write f"},
        {"role": "assistant", "content": "broken code"},
        {"role": "user", "content": "error E4014"},
        {"role": "assistant", "content": "fixed code"},
    ]
    long_mt = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": " ".join(f"word{i}" for i in range(40))},
        {"role": "assistant", "content": " ".join(f"bad{i}" for i in range(25))},
        {"role": "user", "content": " ".join(f"diag{i}" for i in range(25))},
        {"role": "assistant", "content": "fixed code"},
    ]

    # Over-length multi-turn MUST return `None` (never left/right mid-truncated!)
    assert HfPeftTrlProxyRunner._encode_sft_masked_chat(tok, long_mt, max_seq_length=32) is None

    # In-budget multi-turn MUST keep all prompt turns masked `-100` and ONLY final assistant turn unmasked
    enc_short = HfPeftTrlProxyRunner._encode_sft_masked_chat(tok, short_mt, max_seq_length=64)
    assert enc_short is not None
    assert len(enc_short["input_ids"]) <= 64
    unmasked = [lbl for lbl in enc_short["labels"] if lbl != -100]
    assert len(unmasked) == 3  # "fixed", "code", EOS=999
    assert unmasked[-1] == 999

    kept, skipped = HfPeftTrlProxyRunner._encode_sft_dataset_masked_chat(
        tok,
        [{"messages": short_mt}, {"messages": long_mt}],
        max_seq_length=64,
    )
    assert len(kept) == 1
    assert skipped == 1


# ---------------------------------------------------------------------------
# 5. Zero-API-Cost Local Multi-Turn Generator (`scripts/generate_multiturn_repair_sft.py`)
# ---------------------------------------------------------------------------


def test_generate_multiturn_script_blocks_rl_exclusive_cluster_overlap(tmp_path: Path) -> None:
    gen_mod = _load_script_module("generate_multiturn_repair_sft.py")

    # Even if a candidate dict claims `cpt_cluster`, intersecting `rl_exclusive_clusters` MUST fail hard!
    cpt_row = _make_cpt_routed_row(repo_cluster_id="cluster_shared_overlap")
    rl_clusters = {"cluster_shared_overlap", "cluster_rl_other"}

    with pytest.raises(ValueError, match="rl_exclusive"):
        gen_mod.assert_no_rl_exclusive_cluster_overlap([(cpt_row, tmp_path)], rl_clusters)

    # Also directly blocks any row routed to `rl_exclusive_cluster`
    rl_row = _make_cpt_routed_row(
        repo_cluster_id="cluster_rl_direct",
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
    )
    with pytest.raises(ValueError, match="rl_exclusive|cpt_cluster"):
        gen_mod.assert_no_rl_exclusive_cluster_overlap([(rl_row, tmp_path)], set())


@requires_moon
def test_live_generate_multiturn_repair_sft_end_to_end_mock_http_and_dual_verification(
    tmp_path: Path,
    live_pool: SnippetSandboxPool,
    live_bridge: MbtCoreBridge,
) -> None:
    gen_mod = _load_script_module("generate_multiturn_repair_sft.py")

    # Create a real MoonBit 1.0 package with read-only unit tests
    pkg_dir = tmp_path / "mt_pkg"
    pkg_dir.mkdir()
    (pkg_dir / "moon.mod").write_text('name = "acme/mtpkg"\nversion = "0.1.0"\n', encoding="utf-8")
    (pkg_dir / "moon.pkg").write_text("\n", encoding="utf-8")
    (pkg_dir / "calc.mbt").write_text(
        "///|\n"
        "/// Accumulate integers from 0 up to `limit` (exclusive).\n"
        "pub fn sum_range(limit : Int) -> Int {\n"
        "  let mut acc = 0\n"
        "  for i in 0..<limit {\n"
        "    acc = acc + i\n"
        "  }\n"
        "  acc\n"
        "}\n",
        encoding="utf-8",
    )
    (pkg_dir / "calc_wbtest.mbt").write_text(
        "///|\n"
        'test "sum_range_cases" {\n'
        "  assert_eq(sum_range(0), 0)\n"
        "  assert_eq(sum_range(5), 10)\n"
        "}\n",
        encoding="utf-8",
    )

    captured_calls: list[list[dict[str, str]]] = []

    def mock_http_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        captured_calls.append(msgs)
        if len(msgs) == 2:
            # Turn 1: real non-E3002 compiler error (missing `mut` -> `[E4087]`)
            reply = (
                "```moonbit\n"
                "pub fn sum_range(limit : Int) -> Int {\n"
                "  let acc = 0\n"
                "  for i in 0..<limit {\n"
                "    acc = acc + i\n"
                "  }\n"
                "  acc\n"
                "}\n"
                "```"
            )
        else:
            # Turn 2: clean repaired MoonBit 1.0 code that passes BOTH standalone `--deny-warn`
            # AND original package `calc_wbtest.mbt` via `ModuleWorkspaceRunner.test_module`!
            reply = (
                "```moonbit\n"
                "///|\n"
                "pub fn sum_range(limit : Int) -> Int {\n"
                "  let mut acc = 0\n"
                "  for i in 0..<limit {\n"
                "    acc = acc + i\n"
                "  }\n"
                "  acc\n"
                "}\n"
                "```"
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": reply}}]},
        )

    client = OpenAICompatibleEvalClient(
        model="local-qwen2.5-coder-7b-moonbit",
        base_url="http://127.0.0.1:8000/v1",
        transport=httpx.MockTransport(mock_http_handler),
    )
    runner = ModuleWorkspaceRunner(bridge=live_bridge, timeout_sec=30.0)
    routed = _make_cpt_routed_row(
        candidate_id="mc:acme/mtpkg@0.1.0",
        module_or_repo="acme/mtpkg",
        repo_cluster_id="cluster_cpt_mtpkg",
    )
    ckpt_path = tmp_path / "mt_ckpt.jsonl"

    try:
        report = gen_mod.generate_multiturn_repair_trajectories(
            [(routed, pkg_dir)],
            client,
            live_pool,
            rl_exclusive_clusters={"cluster_rl_locked_99"},
            module_runner=runner,
            bridge=live_bridge,
            decontam_index=HoldoutDecontamIndex.build(run_moon_fmt=False),
            max_turns=3,
            max_records=10,
            require_test_verified=True,
            checkpoint_jsonl=ckpt_path,
        )
    finally:
        client.close()

    assert len(captured_calls) == 2
    # Turn-2 prompt received real zero-leak `moonc` diagnostics (`E4087`) and ZERO test file leakage!
    turn2_user_msg = captured_calls[1][-1]["content"]
    assert "E4087" in turn2_user_msg
    assert "calc_wbtest" not in turn2_user_msg
    assert "sum_range_cases" not in turn2_user_msg

    assert report.admitted_count == 1
    assert report.test_verified_count == 1
    assert report.e3002_count == 0
    assert report.non_e3002_share == pytest.approx(1.0)
    rec = report.records[0]
    assert len(rec.messages) == 5
    assert rec.task_type == "compiler_repair"
    assert rec.compile_verified is True
    assert rec.test_verified is True

    # Dual-layer guarantee: admitted record passes BOTH `verify_sft_records` AND `build_quality_report`!
    verify_res = verify_sft_records(report.records, live_pool)
    assert verify_res["verified_records"] == 1
    qa = build_quality_report(
        sft_permissive=report.records,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert qa.passed_static_gates is True
    assert qa.layer1_toolchain_truth["sft_permissive"]["multiturn_record_count"] == 1

    # Negative check: full-turn `HoldoutDecontamIndex` MUST reject a trajectory whose Turn-1 or Turn-2
    # output leaks a holdout benchmark snippet!
    leaked_idx = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                task_id="holdout/sum_range_leak",
                benchmark="humaneval",
                code=(
                    "pub fn sum_range(limit : Int) -> Int {\n"
                    "  let mut acc = 0\n"
                    "  for i in 0..<limit {\n"
                    "    acc = acc + i\n"
                    "  }\n"
                    "  acc\n"
                    "}\n"
                ),
                tests='test {\n  assert_eq(sum_range(5), 10)\n}\n',
            )
        ],
        run_moon_fmt=False,
    )
    client_leak = OpenAICompatibleEvalClient(
        model="local-qwen2.5-coder-7b-moonbit",
        base_url="http://127.0.0.1:8000/v1",
        transport=httpx.MockTransport(mock_http_handler),
    )
    try:
        leak_report = gen_mod.generate_multiturn_repair_trajectories(
            [(routed, pkg_dir)],
            client_leak,
            live_pool,
            rl_exclusive_clusters={"cluster_rl_locked_99"},
            module_runner=runner,
            bridge=live_bridge,
            decontam_index=leaked_idx,
            max_turns=3,
            max_records=10,
            require_test_verified=True,
        )
    finally:
        client_leak.close()
    assert leak_report.admitted_count == 0
