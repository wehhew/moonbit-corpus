"""Offline and live-toolchain regression tests for Issue #99 P0 SFT cluster coverage, task diversity, and multi-turn prep."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from mbcorpus.builders.sft_builder import (
    SFT_PERMISSIVE_ARROW_SCHEMA,
    SftCandidateInput,
    SftRecord,
    build_code_to_test_pairs,
    build_compiler_repair_pairs,
    build_docstring_to_code_pairs,
    build_semantic_bugfix_pairs,
    build_sft_dataset,
    records_to_arrow_table,
    verify_sft_records,
    write_sft_parquet,
)
from mbcorpus.export.eval_harness import OpenAICompatibleEvalClient
from mbcorpus.export.hf_exporter import render_dataset_card
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.audit_report import (
    QualityAuditConfig,
    _audit_sft_record_layer4,
    _collect_decontam_views_sft,
    _collect_syntax_views_sft,
    build_quality_report,
    generate_spot_check_markdown,
)
from mbcorpus.quality.decontaminate import (
    CandidateFileInput,
    HoldoutCodeSnippet,
    HoldoutDecontamIndex,
)
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.mooncakes_deps import parse_allowed_external_deps_arg
from mbcorpus.toolchain.snippet_pool import (
    CompilerDiagnostic,
    ImplCheckResult,
    SnippetEvalResult,
    SnippetSandboxPool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_live_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_live_moon_toolchain()


def _load_script_module(script_name: str) -> Any:
    script_path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_cpt_routing(
    *,
    cid: str = "cand_p0_01",
    repo: str = "acme/p0kit",
    cluster_id: str = "cluster_cpt_p0_01",
    assigned_cluster: str = "cpt_cluster",
    allowed_stages: tuple[str, ...] = ("cpt", "sft"),
    quality_tier: str = "tier1_verified",
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=cid,
        source_type="mooncakes",
        module_or_repo=repo,
        version_or_sha="0.2.0",
        normalized_repo_url=f"https://github.com/{repo}",
        author="acme",
        repo_cluster_id=cluster_id,
        cluster_member_count=1,
        assigned_cluster=assigned_cluster,  # type: ignore[arg-type]
        allowed_stages=allowed_stages,
        rl_subsplit="",
        license_status="permissive",
        spdx_license="Apache-2.0",
        stage_lock="auto",
        quality_tier=quality_tier,
        impl_file_count=2,
        test_file_count=1,
        test_block_count=2,
        routing_reason="cpt_sft_permissive_pool",
    )


class _FakeBridge:
    """Minimal mock bridge emitting controlled mutate_logic_bug payloads."""

    def __init__(self, bug_responses: list[dict[str, Any]] | None = None) -> None:
        self._bug_responses = bug_responses or []

    def execute_batch(self, requests: list[dict[str, Any]], timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for req in requests:
            op = req.get("op")
            rid = str(req.get("id") or "0")
            if op == "mutate_logic_bug":
                seed = int(req.get("seed") or 0)
                if seed < len(self._bug_responses):
                    out.append({"id": rid, "ok": True, "result": self._bug_responses[seed]})
                else:
                    out.append({"id": rid, "ok": True, "result": None})
            elif op in ("inspect_mod", "inspect_pkg"):
                content = str(req.get("content") or "")
                bad = "pre_build" in content or "pre-build" in content
                out.append(
                    {
                        "id": rid,
                        "ok": True,
                        "result": {
                            "filename": str(req.get("filename") or ""),
                            "has_dangerous_hooks": bad,
                            "dangerous_reasons": ["pre_build"] if bad else [],
                        },
                    }
                )
            else:
                out.append({"id": rid, "ok": False, "error": f"unsupported:{op}"})
        return out

    def inspect_mod(self, filename: str, content: str) -> dict[str, Any]:
        return {"filename": filename, "has_dangerous_hooks": False, "dangerous_reasons": []}

    def inspect_pkg(self, filename: str, content: str) -> dict[str, Any]:
        return {"filename": filename, "has_dangerous_hooks": False, "dangerous_reasons": []}

    def scan_anticheat(self, filename: str, content: str, allow_abort: bool = False) -> dict[str, Any]:
        return {
            "passed": "#cfg" not in content and "assert_eq!(" not in content,
            "violations": (["forbidden_compiler_attribute"] if "#cfg" in content else []),
        }

    def analyze_source(self, filename: str, content: str) -> dict[str, Any]:
        from mbcorpus.builders.sft_builder import analyze_source_fallback

        return analyze_source_fallback(filename, content)


class _FakePool:
    """Offline mock SnippetSandboxPool supporting check_snippet + verify_submission."""

    def __init__(
        self,
        *,
        bridge: Any = None,
        require_context_substring: str | None = None,
        fail_test_when_impl_contains: str | None = None,
        fail_compile_when_impl_contains: str | None = None,
    ) -> None:
        self.bridge = bridge
        self.require_context_substring = require_context_substring
        self.fail_test_when_impl_contains = fail_test_when_impl_contains
        self.fail_compile_when_impl_contains = fail_compile_when_impl_contains

    def check_snippet(
        self,
        impl_code: str,
        *,
        context_code: str = "",
        deny_warn: bool = True,
        run_tests_if_present: bool = False,
    ) -> tuple[bool, bool, list[CompilerDiagnostic], str]:
        if self.fail_compile_when_impl_contains and self.fail_compile_when_impl_contains in impl_code:
            return (
                False,
                False,
                [CompilerDiagnostic(4014, "error", "impl.mbt", "1:1", "Type mismatch")],
                "Type mismatch",
            )
        if self.require_context_substring and self.require_context_substring not in context_code:
            return (
                False,
                False,
                [CompilerDiagnostic(4020, "error", "impl.mbt", "1:1", "Unbound type")],
                "Unbound type",
            )
        if "=>" in impl_code and "pub fn" in impl_code and "match " not in impl_code:
            return (
                False,
                False,
                [CompilerDiagnostic(3002, "error", "impl.mbt", "1:1", "Parse error")],
                "Parse error",
            )
        if "String" in impl_code and "-> Int" in impl_code and "Int" not in impl_code.split("->")[0]:
            return (
                False,
                False,
                [CompilerDiagnostic(4014, "error", "impl.mbt", "1:1", "Expr type mismatch")],
                "Expr type mismatch",
            )
        if re_bad_mutation(impl_code):
            return (
                False,
                False,
                [CompilerDiagnostic(4014, "error", "impl.mbt", "1:1", "Synthetic compile error")],
                "Synthetic compile error",
            )
        tests_ok = bool(run_tests_if_present and "test " in impl_code)
        return True, tests_ok, [], ""

    def check_impl_only(
        self,
        impl_code: str,
        *,
        context_code: str = "",
        deny_warn: bool = False,
        warn_list: str | None = None,
    ) -> ImplCheckResult:
        ok, _t, diags, raw = self.check_snippet(
            impl_code, context_code=context_code, deny_warn=deny_warn
        )
        return ImplCheckResult(
            passed=ok,
            returncode=0 if ok else 1,
            timed_out=False,
            output_truncated=False,
            diagnostics=diags,
            raw_output=raw,
        )

    def verify_submission(
        self,
        *,
        task_id: str,
        impl_code: str,
        test_code: str,
        test_filename: str = "eval_wbtest.mbt",
        enforce_anticheat: bool = True,
        deny_warn: bool = False,
    ) -> SnippetEvalResult:
        if self.fail_compile_when_impl_contains and self.fail_compile_when_impl_contains in impl_code:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=1,
                expected_test_count=1,
                executed_outline_count=0,
                stderr="compile error",
            )
        if self.fail_test_when_impl_contains and self.fail_test_when_impl_contains in impl_code:
            return SnippetEvalResult(
                compile_passed=True,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=1,
                expected_test_count=1,
                executed_outline_count=1,
                failed_tests=[
                    {
                        "test_name": "clamp_bounds",
                        "message": "assertion failed at /tmp/mbcorpus_sft_pkgtest_xyz/mod/lib.mbt: left=5 right=4",
                    }
                ],
                stderr="",
            )
        return SnippetEvalResult(
            compile_passed=True,
            tests_passed=True,
            anticheat_passed=True,
            timed_out=False,
            output_truncated=False,
            returncode=0,
            expected_test_count=1,
            executed_outline_count=1,
            reward=1.0,
        )


def re_bad_mutation(code: str) -> bool:
    for marker in ("i32", "let acc =", "pub(all) fn", ".len(", "_missing("):
        if marker in code:
            return True
    if "-> String" in code and "n + 1" in code:
        return True
    if "n : String" in code and "n + 1" in code:
        return True
    return False


def test_parse_allowed_external_deps_arg(tmp_path: Path) -> None:
    assert parse_allowed_external_deps_arg(None) is None
    assert parse_allowed_external_deps_arg("  ") is None
    assert parse_allowed_external_deps_arg("moonbitlang/x, acme/util") == frozenset(
        {"moonbitlang/x", "acme/util"}
    )

    wl_json = tmp_path / "wl.json"
    wl_json.write_text(
        json.dumps({"safe_allowed_external_deps": [{"module": "moonbitlang/x"}, "acme/foo"]}),
        encoding="utf-8",
    )
    assert parse_allowed_external_deps_arg(wl_json) == frozenset({"moonbitlang/x", "acme/foo"})

    wl_list = tmp_path / "wl_list.json"
    wl_list.write_text(json.dumps(["moonbitlang/regexp"]), encoding="utf-8")
    assert parse_allowed_external_deps_arg(wl_list) == frozenset({"moonbitlang/regexp"})


def test_module_runner_mount_offline_deps_lifecycle_and_quarantine(tmp_path: Path) -> None:
    cache_dir = tmp_path / "mc_cache"
    dep_dir = cache_dir / "moonbitlang" / "x"
    dep_dir.mkdir(parents=True)
    (dep_dir / "moon.mod").write_text('name = "moonbitlang/x"\nversion = "0.1.0"\n', encoding="utf-8")
    (dep_dir / "moon.pkg").write_text("", encoding="utf-8")
    (dep_dir / "lib.mbt").write_text("pub fn helper() -> Int { 1 }\n", encoding="utf-8")

    mod_dir = tmp_path / "app"
    mod_dir.mkdir()
    (mod_dir / "moon.mod").write_text(
        'name = "acme/app"\nversion = "0.1.0"\nimport {\n  "moonbitlang/x@0.1.0",\n}\n',
        encoding="utf-8",
    )

    runner = ModuleWorkspaceRunner.__new__(ModuleWorkspaceRunner)
    runner.bridge = _FakeBridge()
    runner.mooncakes_cache_dir = cache_dir.resolve()
    runner.allowed_external_deps = frozenset({"moonbitlang/x"})

    mounted, reasons, has_ws = runner._mount_offline_deps(mod_dir.resolve())
    assert mounted is True
    assert reasons == []
    assert has_ws is True
    assert (mod_dir / "moon.work").is_file()
    assert (mod_dir / ".mooncakes" / "moonbitlang" / "x" / "moon.mod").is_file()

    # Pre-existing moon.work is left untouched
    m2, r2, w2 = runner._mount_offline_deps(mod_dir.resolve())
    assert (m2, r2, w2) == (False, [], True)

    from mbcorpus.toolchain.mooncakes_deps import unmount_worker_mooncakes

    unmount_worker_mooncakes(mod_dir.resolve())
    assert not (mod_dir / "moon.work").exists()
    assert (dep_dir / "moon.mod").is_file()

    # Disallowed dependency fails closed
    runner.allowed_external_deps = frozenset({"moonbitlang/regexp"})
    m3, r3, w3 = runner._mount_offline_deps(mod_dir.resolve())
    assert m3 is False
    assert w3 is False
    assert any("disallowed_external_dep" in s for s in r3)

    # Dangerous hook inside dependency quarantines
    (dep_dir / "moon.mod").write_text(
        'name = "moonbitlang/x"\nversion = "0.1.0"\noptions(pre_build: "sh")\n',
        encoding="utf-8",
    )
    runner.allowed_external_deps = frozenset({"moonbitlang/x"})
    m4, r4, w4 = runner._mount_offline_deps(mod_dir.resolve())
    assert m4 is False
    assert w4 is False
    assert any("dangerous_hook" in s for s in r4)


def test_collect_bounded_sft_bundle_skips_deprecated_and_ranks_cfg_last(tmp_path: Path) -> None:
    harvest_mod = _load_script_module("run_full_harvest.py")
    (tmp_path / "00_deprecated.mbt").write_text("pub fn old() -> Int { 0 }\n", encoding="utf-8")
    (tmp_path / "01_cfg_only.mbt").write_text('#cfg(target="js")\npub fn js_only() -> Int { 1 }\n', encoding="utf-8")
    (tmp_path / "02_clean.mbt").write_text("pub fn ok_a() -> Int { 2 }\n", encoding="utf-8")
    (tmp_path / "03_clean.mbt").write_text("pub fn ok_b() -> Int { 3 }\n", encoding="utf-8")

    bundle = harvest_mod._collect_bounded_sft_bundle(tmp_path, dirty_rels=set(), max_mbt_files=2)
    rels = [f.rel_path for f in bundle.impl_and_interface_files]
    assert rels == ["02_clean.mbt", "03_clean.mbt"]


def test_multifile_sibling_context_rescues_docstring_and_compiler_repair() -> None:
    routed = _make_cpt_routing()
    files = {
        "types.mbt": (
            "///|\n"
            "type RawId = Int\n\n"
            "///|\n"
            "struct Pair {\n"
            "  left : RawId\n"
            "  right : Int\n"
            "}\n"
        ),
        "ops.mbt": (
            "///|\n"
            "/// Sum both elements of a `Pair`.\n"
            "pub fn sum_pair(p : Pair) -> Int {\n"
            "  p.left + p.right\n"
            "}\n"
        ),
        "partial_cfg.mbt": (
            '#cfg(target="js")\n'
            "pub fn js_only(x : Int) -> Int {\n"
            "  x\n"
            "}\n\n"
            "///|\n"
            "pub fn clean_inc(n : Int) -> Int {\n"
            "  n + 1\n"
            "}\n"
        ),
    }
    pool = _FakePool(require_context_substring="struct Pair")
    doc_recs = build_docstring_to_code_pairs(
        routed,
        files,
        pool=pool,
        rl_exclusive_clusters={"other_rl_cluster"},
    )
    assert len(doc_recs) == 1
    user_prompt = doc_recs[0].messages[1]["content"]
    assert "### Context Declarations" in user_prompt
    assert "pub(all) struct Pair" in user_prompt
    assert "pub type RawId = Int" in user_prompt

    # Partial #cfg file must still rescue `clean_inc` via fn-level fallback without leaking #cfg,
    # and `ops.mbt` must attach sibling `pub(all) struct Pair` + `pub type RawId = Int` when standalone check requires it.
    class _CtxAwarePool(_FakePool):
        def check_snippet(
            self,
            impl_code: str,
            *,
            context_code: str = "",
            deny_warn: bool = True,
            run_tests_if_present: bool = False,
        ) -> tuple[bool, bool, list[CompilerDiagnostic], str]:
            if "sum_pair" in impl_code and "struct Pair" not in context_code:
                return (
                    False,
                    False,
                    [CompilerDiagnostic(4020, "error", "impl.mbt", "1:1", "Unbound type Pair")],
                    "Unbound type Pair",
                )
            return super().check_snippet(
                impl_code,
                context_code=context_code,
                deny_warn=deny_warn,
                run_tests_if_present=run_tests_if_present,
            )

    rep_pool = _CtxAwarePool()
    rep_recs = build_compiler_repair_pairs(
        routed,
        files,
        pool=rep_pool,
        max_mutations_per_file=2,
        rl_exclusive_clusters={"other_rl_cluster"},
    )
    assert len(rep_recs) >= 1
    for rec in rep_recs:
        for m in rec.messages:
            assert "#cfg" not in m["content"]
    assert any("clean_inc" in r.messages[-1]["content"] for r in rep_recs)
    assert any(
        "pub(all) struct Pair" in r.messages[1]["content"]
        and "pub type RawId = Int" in r.messages[1]["content"]
        for r in rep_recs
    )

    # Defense-in-depth: RL cluster overlap must raise ValueError across builders
    with pytest.raises(ValueError, match="rl_exclusive_clusters"):
        build_compiler_repair_pairs(
            routed,
            files,
            pool=rep_pool,
            rl_exclusive_clusters={routed.repo_cluster_id},
        )


def test_docstring_to_code_blocks_rl_exclusive_clusters() -> None:
    routed = _make_cpt_routing(cid="cand_doc_rl_overlap", cluster_id="cluster_overlap_01")
    files = {
        "lib.mbt": (
            "///|\n"
            "/// Double an integer.\n"
            "pub fn dbl(x : Int) -> Int {\n"
            "  x * 2\n"
            "}\n"
        ),
    }
    pool = _FakePool()

    # Disjoint rl_exclusive_clusters passes cleanly
    ok_recs = build_docstring_to_code_pairs(
        routed,
        files,
        pool=pool,
        rl_exclusive_clusters={"cluster_rl_disjoint"},
    )
    assert len(ok_recs) == 1

    # Overlapping repo_cluster_id must be intercepted by validate_sft_routing_gate
    with pytest.raises(ValueError, match="rl_exclusive_clusters"):
        build_docstring_to_code_pairs(
            routed,
            files,
            pool=pool,
            rl_exclusive_clusters={routed.repo_cluster_id},
        )

    # build_sft_dataset must also propagate rl_exclusive_clusters into build_docstring_to_code_pairs
    with pytest.raises(ValueError, match="rl_exclusive_clusters"):
        build_sft_dataset(
            [SftCandidateInput(routing=routed, files=files)],
            pool=pool,
            rl_exclusive_clusters={routed.repo_cluster_id},
        )


@pytest.mark.skipif(
    not HAS_MOON,
    reason="MoonBit `moon` / `moonrun` toolchain not installed on this runner",
)
def test_live_moon_multifile_sibling_context_and_verify_sft_records(tmp_path: Path) -> None:
    """Real `MbtCoreBridge` + real `SnippetSandboxPool` regression proving valid MoonBit 1.0
    cross-file `type RawId = Int` + `struct Pair` context resolution and `verify_sft_records`.
    """
    bridge = MbtCoreBridge(repo_root=REPO_ROOT)
    bridge.ensure_built()
    pool = SnippetSandboxPool(
        pool_dir=tmp_path / "live_p0_sft_pool",
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=15.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
    )
    routed = _make_cpt_routing(cid="cand_live_p0_ctx", cluster_id="cluster_live_p0_ctx")
    files = {
        "types.mbt": (
            "///|\n"
            "type RawId = Int\n\n"
            "///|\n"
            "struct Pair {\n"
            "  left : RawId\n"
            "  right : Int\n"
            "}\n"
        ),
        "ops.mbt": (
            "///|\n"
            "/// Sum both elements of a `Pair`.\n"
            "pub fn sum_pair(p : Pair) -> Int {\n"
            "  p.left + p.right\n"
            "}\n"
        ),
        "partial_cfg.mbt": (
            '#cfg(target="js")\n'
            "pub fn js_only(x : Int) -> Int {\n"
            "  x\n"
            "}\n\n"
            "///|\n"
            "pub fn clean_inc(n : Int) -> Int {\n"
            "  n + 1\n"
            "}\n"
        ),
    }

    # 1. Real MbtCoreBridge + SnippetSandboxPool docstring_to_code with cross-file type alias + struct
    doc_recs = build_docstring_to_code_pairs(
        routed,
        files,
        pool=pool,
        bridge=bridge,
        rl_exclusive_clusters={"cluster_rl_other"},
    )
    assert len(doc_recs) == 1
    doc_prompt = doc_recs[0].messages[1]["content"]
    assert "### Context Declarations" in doc_prompt
    assert "pub(all) struct Pair" in doc_prompt
    assert "pub type RawId = Int" in doc_prompt
    doc_verify = verify_sft_records(doc_recs, pool)
    assert doc_verify["verified_records"] == 1

    # 2. Real MbtCoreBridge + SnippetSandboxPool compiler_repair with cross-file context & partial-#cfg rescue
    rep_recs = build_compiler_repair_pairs(
        routed,
        files,
        pool=pool,
        bridge=bridge,
        max_mutations_per_file=2,
        rl_exclusive_clusters={"cluster_rl_other"},
    )
    assert len(rep_recs) >= 1
    for rec in rep_recs:
        for m in rec.messages:
            assert "#cfg" not in m["content"]
            assert "js_only" not in m["content"]
    assert any(
        "sum_pair" in r.messages[-1]["content"]
        and "pub(all) struct Pair" in r.messages[1]["content"]
        and "pub type RawId = Int" in r.messages[1]["content"]
        for r in rep_recs
    )
    assert any("clean_inc" in r.messages[-1]["content"] for r in rep_recs)
    rep_verify = verify_sft_records(rep_recs, pool)
    assert rep_verify["verified_records"] == len(rep_recs)


def test_code_to_test_gating_decontam_schema_and_audit(tmp_path: Path) -> None:
    routed = _make_cpt_routing()
    rl_routed = _make_cpt_routing(
        cid="rl_bad",
        cluster_id="cluster_rl_01",
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
    )
    impl_files = [
        CandidateFileInput(
            rel_path="math.mbt",
            content=(
                "///|\n"
                "pub fn add_clamp(a : Int, b : Int) -> Int {\n"
                "  let s = a + b\n"
                "  if s > 10 { 10 } else { s }\n"
                "}\n"
            ),
        )
    ]
    big_snap = "x" * 1100
    test_files = [
        CandidateFileInput(
            rel_path="math_wbtest.mbt",
            content=(
                '///|\ntest "good_wb" {\n  assert_eq(add_clamp(6, 7), 10)\n}\n\n'
                f'///|\ntest "big_snap" {{\n  inspect(add_clamp(1, 2), content="{big_snap}")\n}}\n\n'
                '///|\ntest "bang_bad" {\n  assert_eq!(add_clamp(1, 2), 3)\n}\n\n'
                '///|\n#cfg(target="js")\ntest "cfg_bad" {\n  assert_eq(add_clamp(1, 2), 3)\n}\n'
            ),
        ),
        CandidateFileInput(
            rel_path="math_test.mbt",
            content='///|\ntest "blackbox_pkg" {\n  assert_eq(@p0kit.add_clamp(1, 2), 3)\n}\n',
        ),
    ]
    pool = _FakePool()

    # Must block RL-exclusive routing and cluster overlap
    with pytest.raises(ValueError, match="rl_exclusive_cluster"):
        build_code_to_test_pairs(rl_routed, impl_files, test_files, pool=pool)
    with pytest.raises(ValueError, match="rl_exclusive_clusters"):
        build_code_to_test_pairs(
            routed,
            impl_files,
            test_files,
            pool=pool,
            rl_exclusive_clusters={routed.repo_cluster_id},
        )

    recs = build_code_to_test_pairs(routed, impl_files, test_files, pool=pool)
    assert len(recs) == 1
    rec = recs[0]
    assert rec.task_type == "code_to_test"
    assert rec.compile_verified is True
    assert rec.test_verified is True
    assert "add_clamp" in rec.messages[1]["content"]
    assert 'test "good_wb"' in rec.messages[2]["content"]

    # Holdout decontam blocks leaked prompt (impl) code
    decontam_impl = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                benchmark="humaneval",
                task_id="he_leak_impl",
                code=impl_files[0].content,
            )
        ],
        run_moon_fmt=False,
    )
    assert build_code_to_test_pairs(routed, impl_files, test_files, pool=pool, decontam_index=decontam_impl) == []

    # Holdout decontam blocks leaked assistant (test) code
    long_test_files = [
        CandidateFileInput(
            rel_path="math_wbtest.mbt",
            content=(
                '///|\ntest "good_wb_long" {\n'
                "  let v1 = add_clamp(6, 7)\n"
                "  let v2 = add_clamp(1, 2)\n"
                "  let v3 = add_clamp(4, 5)\n"
                "  let v4 = add_clamp(9, 8)\n"
                "  assert_eq(v1, 10)\n"
                "  assert_eq(v2, 3)\n"
                "  assert_eq(v3, 9)\n"
                "  assert_eq(v4, 10)\n"
                "}\n"
            ),
        )
    ]
    decontam_test = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                benchmark="humaneval",
                task_id="he_leak_test",
                code=long_test_files[0].content,
                tests=long_test_files[0].content,
            )
        ],
        run_moon_fmt=False,
    )
    assert build_code_to_test_pairs(routed, impl_files, long_test_files, pool=pool, decontam_index=decontam_test) == []

    # Verify SFT validator, Layer 1-4 audit, Parquet 13-col schema & Dataset Card
    summary = verify_sft_records(recs, pool)
    assert summary["task_type_counts"]["code_to_test"] == 1

    pq_path = write_sft_parquet(recs, tmp_path / "c2t.parquet")
    table = pq.read_table(pq_path)
    assert table.schema.equals(SFT_PERMISSIVE_ARROW_SCHEMA)
    assert records_to_arrow_table(recs).num_rows == 1

    report = build_quality_report(
        sft_permissive=recs,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert report.passed_static_gates is True
    assert report.layer1_toolchain_truth["sft_permissive"]["total_test_verified_count"] == 1
    spot_md = generate_spot_check_markdown(sft_permissive=recs, sample_per_group=5)
    assert "### Task Type: `code_to_test`" in spot_md
    card = render_dataset_card(quality_report=report)
    assert "code_to_test" in card and "semantic_bugfix" in card


def test_semantic_bugfix_two_sided_oracle_isolation_and_audit(tmp_path: Path) -> None:
    routed = _make_cpt_routing(cid="cand_sbf_01", cluster_id="cluster_cpt_sbf_01")
    clean_src = (
        "///|\n"
        "pub fn clamp_max(x : Int, limit : Int) -> Int {\n"
        "  if x > limit { limit } else { x }\n"
        "}\n"
    )
    bug_compiles_fails = clean_src.replace("x > limit", "x >= limit") + "// BUG_FAIL_MARKER\n"
    bug_fails_compile = clean_src.replace("x > limit", "x > limit") + "// BUG_COMPILE_ERR\n"
    bug_legacy_bang = clean_src.replace("x > limit", "assert_eq!(x, limit)")

    fake_bridge = _FakeBridge(
        bug_responses=[
            {"mutated_source": bug_legacy_bang, "mutation_kind": "legacy_bang_assertion", "mutated_line": 2},
            {"mutated_source": bug_fails_compile, "mutation_kind": "comparison_boundary_flip", "mutated_line": 2},
            {"mutated_source": bug_compiles_fails, "mutation_kind": "comparison_boundary_flip", "mutated_line": 2},
        ]
    )
    pool = _FakePool(
        bridge=fake_bridge,
        fail_compile_when_impl_contains="BUG_COMPILE_ERR",
        fail_test_when_impl_contains="BUG_FAIL_MARKER",
    )
    files = [CandidateFileInput(rel_path="lib.mbt", content=clean_src)]
    tests = [CandidateFileInput(rel_path="lib_wbtest.mbt", content='test "clamp" { assert_eq(clamp_max(5, 4), 4) }\n')]

    # Hard block RL cluster overlap
    with pytest.raises(ValueError, match="rl_exclusive_clusters"):
        build_semantic_bugfix_pairs(
            routed,
            files,
            tests,
            pool=pool,
            rl_exclusive_clusters={routed.repo_cluster_id},
            bridge=fake_bridge,
        )

    recs = build_semantic_bugfix_pairs(
        routed,
        files,
        tests,
        pool=pool,
        rl_exclusive_clusters={"rl_only_cluster"},
        bridge=fake_bridge,
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec.task_type == "semantic_bugfix"
    assert rec.compile_verified is True
    assert rec.test_verified is True
    user_txt = rec.messages[1]["content"]
    assert "### Buggy Code" in user_txt
    assert "### Observed Failure / Contract" in user_txt
    assert "/tmp/" not in user_txt
    assert "<workspace>" in user_txt
    assert "BUG_FAIL_MARKER" in user_txt
    assert "BUG_FAIL_MARKER" not in rec.messages[2]["content"]

    # Layer 3 syntax view excludes ### Buggy Code; decontam view keeps it
    mbt_views, _ = _collect_syntax_views_sft(rec.to_dict())
    assert len(mbt_views) == 1 and "BUG_FAIL_MARKER" not in mbt_views[0]
    dec_views = _collect_decontam_views_sft(rec.to_dict())
    assert any("BUG_FAIL_MARKER" in v for v in dec_views)

    # Layer 4 strips ### Buggy Code for style antipatterns while STILL banning #cfg inside it
    assert not any(_audit_sft_record_layer4(rec.to_dict()).values())
    cfg_tampered = rec.to_dict()
    cfg_tampered["messages"] = [
        cfg_tampered["messages"][0],
        {
            "role": "user",
            "content": cfg_tampered["messages"][1]["content"].replace(
                "pub fn clamp_max", '#cfg(target="js")\npub fn clamp_max'
            ),
        },
        cfg_tampered["messages"][2],
    ]
    assert cfg_tampered["id"] in _audit_sft_record_layer4(cfg_tampered)["forbidden_cfg_attribute"]

    summary = verify_sft_records(recs, pool)
    assert summary["task_type_counts"]["semantic_bugfix"] == 1
    report = build_quality_report(
        sft_permissive=recs,
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    assert report.passed_static_gates is True
    assert report.layer1_toolchain_truth["sft_permissive"]["total_test_verified_count"] == 1

    # SftRecord enforces test_verified=True on new test-required task types
    for req_task in ("code_to_test", "semantic_bugfix"):
        with pytest.raises(ValueError, match="test_verified=True"):
            SftRecord(
                id=f"bad_{req_task}",
                repo_cluster_id="c1",
                assigned_stage="sft",
                source_repo="acme/demo",
                source_version_or_sha="0.1.0",
                spdx_license="Apache-2.0",
                moonc_version="v1.0.0-rc1",
                quality_tier="tier1_verified",
                sha256=hashlib.sha256(req_task.encode("utf-8")).hexdigest(),
                messages=[{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
                task_type=req_task,  # type: ignore[arg-type]
                compile_verified=True,
                test_verified=False,
            )

    # build_sft_dataset opt-in integration
    built = build_sft_dataset(
        [],
        pool=pool,
        enable_code_to_test=True,
        enable_semantic_bugfix=True,
        parquet_output_path=tmp_path / "empty_p0.parquet",
    )
    assert built == []


def test_harvest_and_multiturn_cli_flags_and_tier1_priority(tmp_path: Path) -> None:
    harvest_mod = _load_script_module("run_full_harvest.py")
    h_args = harvest_mod.build_arg_parser().parse_args(
        [
            "--sft-max-getter-ratio",
            "0.10",
            "--sft-synthesize-undocumented-spec",
            "--sft-enable-code-to-test",
            "--sft-enable-semantic-bugfix",
            "--sft-max-bugs-per-file",
            "3",
            "--sft-retry-empty",
            "--sft-mooncakes-cache-dir",
            str(tmp_path),
            "--sft-allowed-external-deps",
            "moonbitlang/x",
        ]
    )
    assert h_args.sft_max_getter_ratio == pytest.approx(0.10)
    assert h_args.sft_synthesize_undocumented_spec is True
    assert h_args.sft_enable_code_to_test is True
    assert h_args.sft_enable_semantic_bugfix is True
    assert h_args.sft_max_bugs_per_file == 3
    assert h_args.sft_retry_empty is True

    mt_mod = _load_script_module("generate_multiturn_repair_sft.py")
    s3_ckpt = tmp_path / "stage3_cpt.jsonl"
    s3_ckpt.write_text(
        json.dumps({"candidate_id": "t1_mod", "accepted": True, "quality_tier": "tier1_verified"})
        + "\n"
        + json.dumps({"candidate_id": "t2_mod", "accepted": True, "quality_tier": "tier2_migrated"})
        + "\n"
        + json.dumps({"candidate_id": "rej_mod", "accepted": False, "quality_tier": "rejected"})
        + "\n",
        encoding="utf-8",
    )
    tier_map, accepted_ids = mt_mod._load_stage3_tier_map(s3_ckpt)
    assert tier_map == {
        "t1_mod": "tier1_verified",
        "t2_mod": "tier2_migrated",
        "rej_mod": "rejected",
    }
    assert accepted_ids == {"t1_mod", "t2_mod"}

    mt_args = mt_mod.build_arg_parser().parse_args(
        [
            "--model",
            "moonbit-qwen2.5-coder-7b",
            "--mooncakes-cache-dir",
            str(tmp_path),
            "--allowed-external-deps",
            "moonbitlang/x,moonbitlang/regexp",
            "--stage3-checkpoint",
            str(s3_ckpt),
            "--only-stage3-accepted",
            "--prioritize-tier1",
            "--max-files-per-module",
            "12",
            "--max-targets-per-module",
            "8",
        ]
    )
    assert mt_args.only_stage3_accepted is True
    assert mt_args.prioritize_tier1 is True
    assert mt_args.max_files_per_module == 12
    assert mt_args.max_targets_per_module == 8

    # Verify prioritize_tier1 runs tier1 targets before tier2 targets
    t1_dir = tmp_path / "m_t1"
    t2_dir = tmp_path / "m_t2"
    t1_dir.mkdir()
    t2_dir.mkdir()
    (t1_dir / "lib.mbt").write_text("///|\n/// T1.\npub fn fn_t1(x : Int) -> Int {\n  x + 1\n}\n", encoding="utf-8")
    (t2_dir / "lib.mbt").write_text("///|\n/// T2.\npub fn fn_t2(x : Int) -> Int {\n  x + 2\n}\n", encoding="utf-8")
    cands = [
        (_make_cpt_routing(cid="t2_mod", cluster_id="c_t2", quality_tier="tier2_migrated").to_row_dict(), t2_dir),
        (_make_cpt_routing(cid="t1_mod", cluster_id="c_t1", quality_tier="tier1_verified").to_row_dict(), t1_dir),
    ]
    seen_order: list[str] = []

    class _OrderPool:
        bridge = None

        def check_impl_only(self, impl_code: str, *, context_code: str = "", deny_warn: bool = False) -> ImplCheckResult:
            if "fn_t1" in impl_code:
                seen_order.append("t1")
            elif "fn_t2" in impl_code:
                seen_order.append("t2")
            return ImplCheckResult(
                passed=True,
                returncode=0,
                timed_out=False,
                output_truncated=False,
                diagnostics=[],
                raw_output="",
            )

    class _DummyClient(OpenAICompatibleEvalClient):
        def __init__(self) -> None:
            pass

        def generate_chat(self, messages: Any, **kwargs: Any) -> str:
            u = messages[1]["content"]
            return "```moonbit\npub fn fn_t1(x : Int) -> Int { x }\n```" if "fn_t1" in u else "```moonbit\npub fn fn_t2(x : Int) -> Int { x }\n```"

        def close(self) -> None:
            pass

    mt_mod.generate_multiturn_repair_trajectories(
        cands,
        _DummyClient(),
        _OrderPool(),
        rl_exclusive_clusters={"rl_only"},
        tier_by_cid=tier_map,
        prioritize_tier1=True,
        seed=99,
    )
    assert seen_order == ["t1", "t2"]
