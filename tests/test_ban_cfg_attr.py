"""End-to-end tests for PR 3 (`fix/ban-cfg-attr`): banning `#cfg(...)` across SFT & RL while preserving CPT."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from mbcorpus.builders.rl_builder import (
    extract_hollowed_package_candidates,
    run_two_sided_oracle_probes,
)
from mbcorpus.builders.sft_builder import (
    has_cfg_attribute,
    scan_sft_antipatterns,
)
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.quality.audit_report import QualityAuditConfig, build_quality_report
from mbcorpus.rl_verifier.reward_server import scan_python_anticheat

WORKTREE_ROOT = Path(__file__).resolve().parents[1]

CFG_VARIANTS: tuple[str, ...] = (
    '#cfg(target="native")\npub fn f() -> Int { 1 }\n',
    '#cfg(target="js")\npub fn f() -> Int { 2 }\n',
    '#cfg(target="wasm-gc")\npub fn f() -> Int { 3 }\n',
    '#cfg(platform="windows")\npub fn f() -> Int { 4 }\n',
    '#cfg(not(any(target="wasm", target="wasm-gc")))\npub fn f() -> Int { 5 }\n',
)

CLEAN_DOCSTRING_AND_STRING_CFG = (
    '/// Note: do not use #cfg(target="native") here.\n'
    '// Also ignore #cfg(target="js") in comments\n'
    '#alias(load_cfg)\n'
    'pub fn describe() -> String {\n'
    '  let s1 = "#cfg(target=\\"native\\")"\n'
    '  let s2 =\n'
    '    #|#cfg(not(any(target="wasm")))\n'
    '  s1 + s2\n'
    '}\n'
)


@pytest.fixture(scope="module")
def live_bridge() -> MbtCoreBridge:
    b = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    b.ensure_built()
    return b


def test_mbt_core_bridge_and_python_anticheat_ban_all_cfg_variants(live_bridge: MbtCoreBridge) -> None:
    for src in CFG_VARIANTS:
        ac = live_bridge.scan_anticheat("impl.mbt", src, allow_abort=False)
        assert ac["passed"] is False, src
        assert ac["has_suppressed_attrs"] is True, src
        assert "forbidden_compiler_attribute" in ac["violations"], src

        py_viols = scan_python_anticheat(src)
        assert "forbidden_compiler_attribute" in py_viols, src
        assert has_cfg_attribute(src) is True

    # Comments, docstrings, and string literals mentioning #cfg must NOT be falsely rejected
    ac_clean = live_bridge.scan_anticheat("impl.mbt", CLEAN_DOCSTRING_AND_STRING_CFG, allow_abort=False)
    assert ac_clean["passed"] is True, ac_clean
    assert "forbidden_compiler_attribute" not in scan_python_anticheat(CLEAN_DOCSTRING_AND_STRING_CFG)
    assert has_cfg_attribute(CLEAN_DOCSTRING_AND_STRING_CFG) is False


def test_sft_scan_antipatterns_runtime_error_fallback_and_scrubbed_regex(
    live_bridge: MbtCoreBridge,
) -> None:
    class _FailingBridge:
        def scan_anticheat(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("simulated bridge crash")

        def analyze_source(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("simulated bridge crash")

    for src in CFG_VARIANTS:
        # 1. Live bridge
        res_live = scan_sft_antipatterns(src, bridge=live_bridge)
        assert res_live.passed is False
        assert "forbidden_compiler_attribute" in res_live.violations

        # 2. bridge=None fallback
        res_none = scan_sft_antipatterns(src, bridge=None)
        assert res_none.passed is False
        assert "forbidden_compiler_attribute" in res_none.violations

        # 3. Failing bridge raising RuntimeError MUST fall through to regex fallback (Bug 1 fix!)
        res_err = scan_sft_antipatterns(src, bridge=_FailingBridge())  # type: ignore[arg-type]
        assert res_err.passed is False
        assert "forbidden_compiler_attribute" in res_err.violations

    # 4. Bug 2 fix: docstring / comment / string mentioning #cfg or #warnings MUST pass regex fallback!
    doc_with_attrs = (
        '/// Explains #cfg(target="native") and #warnings("-2") and #coverage.skip.\n'
        'pub fn info() -> String {\n'
        '  "#cfg(target=\\"js\\") #warnings(\\"-1\\")"\n'
        '}\n'
    )
    assert scan_sft_antipatterns(doc_with_attrs, bridge=None).passed is True
    assert scan_sft_antipatterns(doc_with_attrs, bridge=_FailingBridge()).passed is True  # type: ignore[arg-type]
    assert scan_sft_antipatterns(doc_with_attrs, bridge=live_bridge).passed is True


def test_rl_builder_blocks_cfg_in_fallback_tests_and_scaffolds(
    live_bridge: MbtCoreBridge,
) -> None:
    routing = {
        "candidate_id": "rl_cfg_test",
        "repo_cluster_id": "cluster_rl_cfg_test",
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "license_status": "permissive",
        "spdx_license": "Apache-2.0",
        "stage_lock": "auto",
        "rl_subsplit": "rl_train",
        "source_repo": "demo/rl-cfg-test",
        "source_version_or_sha": "0.1.0",
    }
    base_mod = 'name = "demo/pkg"\nversion = "0.1.0"\n'
    clean_impl = "///|\npub fn add(a : Int, b : Int) -> Int {\n  a + b\n}\n"
    clean_tests = (
        '///|\ntest "t1" {\n  assert_eq(@pkg.add(1, 2), 3)\n}\n'
        '///|\ntest "t2" {\n  assert_eq(@pkg.add(4, 5), 9)\n}\n'
    )

    # 1. #cfg in reference impl rejected with bridge=None fallback AND with live bridge
    cfg_impl = '#cfg(target="native")\npub fn add(a : Int, b : Int) -> Int {\n  a + b\n}\n'
    files_ref = {"moon.mod": base_mod, "moon.pkg": "", "lib.mbt": cfg_impl, "lib_test.mbt": clean_tests}
    specs_none, rej_none = extract_hollowed_package_candidates(routing, files_ref, bridge=None)
    assert specs_none == []
    assert any(r.reason == "anticheat_rejected_reference" for r in rej_none)

    specs_live, rej_live = extract_hollowed_package_candidates(routing, files_ref, bridge=live_bridge)
    assert specs_live == []
    assert any(r.reason == "anticheat_rejected_reference" for r in rej_live)

    # 2. #cfg in tests rejected (`forbidden_cfg_in_tests`)
    cfg_tests = (
        '#cfg(target="native")\n'
        'test "t1" {\n  assert_eq(@pkg.add(1, 2), 3)\n}\n'
        'test "t2" {\n  assert_eq(@pkg.add(4, 5), 9)\n}\n'
    )
    files_tests = {"moon.mod": base_mod, "moon.pkg": "", "lib.mbt": clean_impl, "lib_test.mbt": cfg_tests}
    specs_t, rej_t = extract_hollowed_package_candidates(routing, files_tests, bridge=None)
    assert specs_t == []
    assert any(r.reason == "forbidden_cfg_in_tests" for r in rej_t)

    # 3. #cfg in same-package sibling scaffold rejected (`forbidden_cfg_in_scaffold`)
    files_sib = {
        "moon.mod": base_mod,
        "moon.pkg": "",
        "lib.mbt": clean_impl,
        "helper.mbt": '#cfg(target="js")\nfn helper() -> Int { 1 }\n',
        "lib_test.mbt": clean_tests,
    }
    specs_sib, rej_sib = extract_hollowed_package_candidates(routing, files_sib, bridge=None)
    assert specs_sib == []
    assert any(r.reason == "forbidden_cfg_in_scaffold" for r in rej_sib)

    # 4. #cfg in transitively imported sibling subpackage scaffold rejected (`forbidden_cfg_in_scaffold`)
    files_subpkg = {
        "moon.mod": base_mod,
        "moon.pkg": 'import {\n  "demo/pkg/sub",\n}\n',
        "lib.mbt": clean_impl,
        "lib_test.mbt": clean_tests,
        "sub/moon.pkg": "",
        "sub/sub.mbt": '#cfg(target="wasm-gc")\npub fn helper() -> Int { 7 }\n',
    }
    specs_sub, rej_sub = extract_hollowed_package_candidates(routing, files_subpkg, bridge=None)
    assert specs_sub == []
    assert any(r.reason == "forbidden_cfg_in_scaffold" for r in rej_sub)

    # 5. Direct probe entry rejects #cfg immediately without running sandbox
    class _NeverRunPool:
        bridge = None

        def verify_submission(self, **_kwargs: Any) -> Any:
            raise AssertionError("verify_submission must not be called for #cfg inputs")

    probe_rep = run_two_sided_oracle_probes(
        _NeverRunPool(),  # type: ignore[arg-type]
        task_id="rl_cfg_direct",
        reference_solution=clean_impl,
        public_tests=clean_tests,
        hidden_tests='#cfg(target="native")\ntest "h" { assert_eq(1, 1) }\n',
        scaffold_files={"moon.mod": base_mod, "moon.pkg": ""},
    )
    assert probe_rep.passed is False
    assert probe_rep.rejection_reason == "forbidden_cfg_attribute"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_cpt_row(rec_id: str, text: str) -> dict[str, Any]:
    return {
        "id": rec_id,
        "repo_cluster_id": "cluster_cpt_a",
        "assigned_stage": "cpt",
        "source_repo": "demo/cpt",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc1",
        "quality_tier": "tier1_verified",
        "doc_type": "module_pack",
        "text": text,
        "token_count": 50,
        "sha256": _sha(rec_id + text),
    }


def _make_sft_row(rec_id: str, user_content: str, assistant_content: str, task_type: str = "docstring_to_code") -> dict[str, Any]:
    return {
        "id": rec_id,
        "repo_cluster_id": "cluster_cpt_a",
        "assigned_stage": "sft",
        "source_repo": "demo/sft",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc1",
        "quality_tier": "tier1_verified",
        "sha256": _sha(rec_id + user_content + assistant_content),
        "messages": [
            {"role": "system", "content": "You are an expert MoonBit 1.0 engineer."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "task_type": task_type,
        "compile_verified": True,
        "test_verified": False,
    }


def _make_rl_row(
    rec_id: str,
    *,
    ref_sol: str = "pub fn f(x : Int) -> Int { x + 1 }\n",
    pub_tests: str = 'test "p" { assert_eq(@eval.f(1), 2) }\n',
    hid_tests: str = 'test "h" { assert_eq(@eval.f(2), 3) }\n',
    scaffold: dict[str, str] | None = None,
    user_prompt: str = "Implement `f`:\n```moonbit\npub fn f(x : Int) -> Int\n```",
) -> dict[str, Any]:
    return {
        "id": rec_id,
        "repo_cluster_id": "cluster_rl_only",
        "assigned_stage": "rl",
        "rl_subsplit": "rl_train",
        "source_repo": "demo/rl",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "MIT",
        "moonc_version": "v1.0.0-rc1",
        "quality_tier": "tier1_verified",
        "sha256": _sha(rec_id + ref_sol + pub_tests + hid_tests + user_prompt),
        "expected_test_count": 2,
        "reference_solution": ref_sol,
        "public_tests": pub_tests,
        "hidden_tests": hid_tests,
        "scaffold_files": scaffold if scaffold is not None else {"moon.mod": 'name = "sandbox/eval"\n'},
        "prompt": [
            {"role": "system", "content": "You are an expert MoonBit 1.0 engineer."},
            {"role": "user", "content": user_prompt},
        ],
    }


def test_audit_report_bans_cfg_in_sft_and_rl_without_rejecting_valid_cpt() -> None:
    cfg = QualityAuditConfig(enforce_cap_on_small_sample=False)

    # 1. Valid CPT with `#cfg(target="native")` + clean SFT & RL mentioning #cfg ONLY in docstrings -> PASSES!
    cpt_with_cfg = _make_cpt_row(
        "cpt:legit_cfg",
        '// === File: native.mbt ===\n#cfg(target="native")\npub fn platform_id() -> Int { 1 }\n',
    )
    sft_clean = _make_sft_row(
        "sft:clean_doc_cfg",
        (
            "### Specification\nReturn description.\n\n"
            "### Target Signature\n```moonbit\n/// Mentions #cfg(target=\"native\") in docstring.\npub fn desc(x : Int) -> String\n```"
        ),
        '```moonbit\n/// Mentions #cfg(target="native") in docstring.\npub fn desc(x : Int) -> String {\n  "#cfg(target=\\"js\\")" + x.to_string()\n}\n```',
    )
    rl_clean = _make_rl_row(
        "rl:clean_doc_cfg",
        ref_sol='/// Docstring mentioning #cfg(target="native")\npub fn f(x : Int) -> Int { x + 1 }\n',
    )

    rep_ok = build_quality_report(
        cpt_permissive=[cpt_with_cfg],
        sft_permissive=[sft_clean],
        rl_verifiable=[rl_clean],
        config=cfg,
    )
    assert rep_ok.passed_static_gates is True, rep_ok.violations
    assert rep_ok.layer4_antipattern_and_spot_check["passed"] is True
    assert rep_ok.layer4_antipattern_and_spot_check["antipattern_counts"]["forbidden_cfg_attribute"] == 0

    # 2. SFT assistant `#cfg` -> FAILS Layer 4
    sft_bad_asst = _make_sft_row(
        "sft:bad_asst_cfg",
        "### Target Signature\n```moonbit\npub fn g(x : Int) -> Int\n```",
        '```moonbit\n#cfg(target="native")\npub fn g(x : Int) -> Int { x }\n```',
    )
    rep_sft_asst = build_quality_report(sft_permissive=[sft_bad_asst], config=cfg)
    assert rep_sft_asst.passed_static_gates is False
    assert "sft:bad_asst_cfg" in rep_sft_asst.layer4_antipattern_and_spot_check["antipattern_violating_ids"]["forbidden_cfg_attribute"]

    # 3. SFT `Context Declarations` (`context_code`) `#cfg` -> FAILS Layer 4
    sft_bad_ctx = _make_sft_row(
        "sft:bad_ctx_cfg",
        (
            "### Context Declarations\n```moonbit\n#cfg(platform=\"windows\")\nstruct WinCtx { v : Int }\n```\n\n"
            "### Target Signature\n```moonbit\npub fn h(x : Int) -> Int\n```"
        ),
        "```moonbit\npub fn h(x : Int) -> Int { x }\n```",
    )
    rep_sft_ctx = build_quality_report(sft_permissive=[sft_bad_ctx], config=cfg)
    assert rep_sft_ctx.passed_static_gates is False
    assert "sft:bad_ctx_cfg" in rep_sft_ctx.layer4_antipattern_and_spot_check["antipattern_violating_ids"]["forbidden_cfg_attribute"]

    # 4. RL `reference_solution`, `public_tests`, `hidden_tests`, `scaffold_files`, and `prompt` `#cfg` -> ALL FAIL Layer 4
    rl_cases = [
        ("rl:bad_ref", _make_rl_row("rl:bad_ref", ref_sol='#cfg(target="native")\npub fn f(x : Int) -> Int { x }\n')),
        ("rl:bad_pub", _make_rl_row("rl:bad_pub", pub_tests='#cfg(target="js")\ntest "p" { assert_eq(@eval.f(1), 2) }\n')),
        ("rl:bad_hid", _make_rl_row("rl:bad_hid", hid_tests='#cfg(target="wasm-gc")\ntest "h" { assert_eq(@eval.f(2), 3) }\n')),
        ("rl:bad_scaf", _make_rl_row("rl:bad_scaf", scaffold={"moon.mod": 'name = "sandbox/eval"\n', "sub/a.mbt": '#cfg(platform="windows")\npub fn z() -> Int { 0 }\n'})),
        ("rl:bad_prompt", _make_rl_row("rl:bad_prompt", user_prompt='Implement:\n```moonbit\n#cfg(not(any(target="wasm")))\npub fn f(x : Int) -> Int\n```')),
    ]
    for rec_id, rl_row in rl_cases:
        rep_rl = build_quality_report(rl_verifiable=[rl_row], config=cfg)
        assert rep_rl.passed_static_gates is False, rec_id
        assert rec_id in rep_rl.layer4_antipattern_and_spot_check["antipattern_violating_ids"]["forbidden_cfg_attribute"], rec_id
        assert f"layer4:rl_verifiable:forbidden_cfg_attribute:{rec_id}" in rep_rl.layer4_antipattern_and_spot_check["violations"]
