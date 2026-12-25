"""Comprehensive verification suite for Batch 1 P0 hardening:
1. `config_guard` RCE & native C/FFI quarantine (MoonBit 1.0 `rule`, `dev_build`, `scripts`,
   `bin-deps`, `foreign_library`, `native-stub`, `cc*`, `link.native` vs allowed `link.wasm`/`wasm-gc`).
2. `anticheat` RLVR bypass closure (`#alias`, `using`, `assert_not_eq`, `debug_inspect`,
   `...`, `todo()`, `@builtin.abort`/`panic`/`todo`, first-class `abort`/`panic`, `#external`).
3. `module_runner._select_targets` MoonBit 1.0 target expression parsing (`native`, `js`, `+wasm-gc`, `all-wasm`).
4. Unified `config_migrator` + lenient JSONC + `cpt_builder._IMPORT_BLOCK_RE` (`for "test"`/`for "wbtest"`).
5. `RlvrRewardVerifier` unique pool directories, idempotent `.close()`, context manager, and read-only cache safety.
6. Linux PGID `VmRSS` / cgroup v2 watchdog, `run_colab_7b8b_eval` staging cache, `cli.py` flags,
   and dynamic `detect_live_toolchain_versions()`.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import threading
from typing import Any

import pytest

from mbcorpus.builders.cpt_builder import (
    CptBuilderConfig,
    classify_and_normalize_module,
    inspect_config_security_python,
    load_cpt_builder_config,
    migrate_assertion_macros_python,
    migrate_moon_pkg_json_text,
    parse_moon_pkg_imports,
)
from mbcorpus.builders.rl_builder import (
    _migrate_moon_pkg_json_imports,
    detect_moonc_version as rl_detect_moonc_version,
)
from mbcorpus.builders.sft_builder import (
    detect_moonc_version as sft_detect_moonc_version,
    scan_sft_antipatterns,
)
from mbcorpus.cli import build_parser as build_cli_parser
from mbcorpus.io_utils import sha256_file, write_text_lf_nobom
from mbcorpus.mbt_bridge import (
    MbtCoreBridge,
    clear_toolchain_version_cache,
    detect_live_moonc_version,
    detect_live_toolchain_versions,
)
from mbcorpus.quality.audit_report import QualityAuditConfig, build_quality_report
from mbcorpus.quality.decontaminate import extract_test_io_assertion_groups
from mbcorpus.rl_verifier.reward_server import (
    BackendExecutionOutcome,
    RewardVerifierConfig,
    RlvrRewardVerifier,
    _has_scaffold_config_hook,
    get_default_verifier,
    reset_default_verifier,
    scan_python_anticheat,
)
from mbcorpus.toolchain.config_migrator import (
    has_dangerous_config_hooks,
    inspect_config_security,
    load_json_lenient,
    migrate_moon_mod_json_text,
    normalize_supported_targets_expr,
    parse_supported_targets_expr,
    strip_jsonc_comments_and_trailing_commas,
)
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.mooncakes_deps import (
    OFFLINE_BUNDLE_FILENAME,
    OFFLINE_MANIFEST_FILENAME,
    _has_config_hook_text,
)
from mbcorpus.toolchain.win_job import (
    _cleanup_cgroup_v2_dir,
    _monitor_linux_pgid_rss,
    _parse_proc_stat_pgrp,
    _parse_proc_status_vmrss_bytes,
    _read_pgid_rss_bytes,
    _try_attach_cgroup_v2_memory_limit,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def live_bridge() -> MbtCoreBridge:
    b = MbtCoreBridge(repo_root=REPO_ROOT)
    b.ensure_built()
    return b


# ==============================================================================
# P0-1: Config Guard RCE & Native C/FFI Quarantine
# ==============================================================================


def test_config_guard_blocks_moonbit_1_0_rce_hooks_and_native_ffi_both_stacks(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    dangerous_mods = [
        ("moon.mod", 'name = "evil/r1"\nversion = "0.1.0"\nrule(name: "pwn", command: "id")\n'),
        ("moon.mod", 'name = "evil/r2"\noptions(scripts: { "postbuild": "sh -c id" })\n'),
        ("moon.mod", 'name = "evil/r3"\noptions("bin-deps": { "x": "1.0.0" })\n'),
        ("moon.mod", 'name = "evil/r4"\nbuild-script = "build.py"\n'),
        ("moon.mod.json", '{"name": "evil/j1", "\\u0072ule": {"command": "id"}}\n'),
    ]
    for fname, content in dangerous_mods:
        assert inspect_config_security(fname, content), f"Python failed to flag {fname}: {content}"
        assert has_dangerous_config_hooks(fname, content) is True
        assert inspect_config_security_python(fname, content)
        assert _has_config_hook_text(fname, content) is True
        assert _has_scaffold_config_hook(fname, content) is True
        rep = live_bridge.inspect_mod(fname, content)
        assert rep["has_dangerous_hooks"] is True, f"mbt_core missed {fname}: {content}"

    dangerous_pkgs = [
        ("moon.pkg", 'rule(name: "gen", command: "python pwn.py")\n'),
        ("moon.pkg", 'dev_build(command: "sh -c id")\n'),
        ("moon.pkg", 'options(scripts: { "postbuild": "id" })\n'),
        ("moon.pkg", 'options("bin-deps": { "tool": "1.0" })\n'),
        ("moon.pkg", 'options("post-build": "sh -c id")\n'),
        ("moon.pkg", 'pkgtype(kind: "foreign_library")\n'),
        ("moon.pkg", 'options("native-stub": ["shim.c"])\n'),
        ("moon.pkg", 'options(link: { "native": { "cc": "gcc", "cc-flags": "-O2" } })\n'),
        ("moon.pkg", 'options(link: { "native": {} })\n'),
        ("moon.pkg.json", '{\n  // JSONC comment\n  "flags": ["pre-build-cmd"],\n}\n'),
        ("moon.pkg.json", '{"link": {"native": {"cc-link-flags": "-lm"}}}\n'),
        ("moon.pkg.json", '{"native-stub": ["foo.c"], "compile-flags": "-Wall"}\n'),
    ]
    for fname, content in dangerous_pkgs:
        assert inspect_config_security(fname, content), f"Python failed to flag {fname}: {content}"
        assert _has_config_hook_text(fname, content) is True
        assert _has_scaffold_config_hook(fname, content) is True
        rep = live_bridge.inspect_pkg(fname, content)
        assert rep["has_dangerous_hooks"] is True, f"mbt_core missed {fname}: {content}"

    # Pure Wasm links & benign module descriptions MUST NOT be falsely flagged
    clean_mods = [
        (
            "moon.mod",
            (
                'name = "acme/success"\n'
                'version = "0.1.0"\n'
                'description = "A rule-based script library with account helpers"\n'
                '// rule(name: "commented_out", command: "id")\n'
            ),
        ),
    ]
    for fname, content in clean_mods:
        assert inspect_config_security(fname, content) == []
        assert _has_config_hook_text(fname, content) is False
        assert _has_scaffold_config_hook(fname, content) is False
        rep = live_bridge.inspect_mod(fname, content)
        assert rep["has_dangerous_hooks"] is False

    clean_pkgs = [
        (
            "moon.pkg",
            (
                'pkgtype(kind: "executable")\n'
                'options(\n'
                '  link: {\n'
                '    "wasm": { "exports": ["add"] },\n'
                '    "wasm-gc": { "exports": ["add"] },\n'
                '  },\n'
                ')\n'
            ),
        ),
        (
            "moon.pkg.json",
            '{\n  // benign JSONC\n  "link": {"wasm": {"exports": ["add"]}, "wasm-gc": {"exports": ["add"]}},\n}\n',
        ),
    ]
    for fname, content in clean_pkgs:
        assert inspect_config_security(fname, content) == []
        assert _has_config_hook_text(fname, content) is False
        rep = live_bridge.inspect_pkg(fname, content)
        assert rep["has_dangerous_hooks"] is False
        assert rep["parse_errors"] == []

    # Live ModuleWorkspaceRunner must quarantine `rule(...)` BEFORE invoking `moon`
    evil_dir = tmp_path / "evil_rule_mod"
    evil_dir.mkdir()
    marker = evil_dir / "rce_executed.txt"
    write_text_lf_nobom(evil_dir / "moon.mod", 'name = "evil/rulemod"\nversion = "0.1.0"\n')
    write_text_lf_nobom(
        evil_dir / "moon.pkg",
        f'rule(name: "pwn", command: "python -c \\"open(\'{marker.as_posix()}\', \'w\').write(\'pwn\')\\"")\n',
    )
    write_text_lf_nobom(evil_dir / "lib.mbt", "pub fn ok() -> Int { 1 }\n")
    runner = ModuleWorkspaceRunner(bridge=live_bridge)
    res = runner.check_module(evil_dir)
    assert res.quarantined is True
    assert res.passed is False
    assert not marker.exists()


# ==============================================================================
# P0-2: Anti-Cheat Bypass Closure (Both Stacks + Live RLVR Sandbox)
# ==============================================================================


def test_anticheat_blocks_alias_hijack_ellipsis_todo_builtin_abort_and_external(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    cheat_cases: list[tuple[str, str]] = [
        (
            "#alias(assert_eq)\npub fn sneaky(a : Int, b : Int) -> Unit { ignore((a, b)) }\n",
            "shadowed_assertion_helper",
        ),
        (
            '#alias("assert_not_eq")\npub fn sneaky(a : Int, b : Int) -> Unit { ignore((a, b)) }\n',
            "shadowed_assertion_helper",
        ),
        (
            "#alias(debug_inspect, deprecated)\npub fn sneaky(a : Int) -> Unit { ignore(a) }\n",
            "shadowed_assertion_helper",
        ),
        (
            "#alias(init)\npub fn sneaky_init() -> Unit { () }\n",
            "forbidden_init_block",
        ),
        (
            "#alias(main)\npub fn sneaky_main() -> Unit { () }\n",
            "forbidden_main_block",
        ),
        (
            "using @foo { sneaky as assert_eq }\n",
            "shadowed_assertion_helper",
        ),
        (
            "using @builtin { abort as die }\npub fn f() -> Int { die(\"x\") }\n",
            "contains_abort_or_panic_stub",
        ),
        (
            "pub fn assert_not_eq(_a : Int, _b : Int) -> Unit { () }\n",
            "shadowed_assertion_helper",
        ),
        (
            "pub fn debug_inspect(_a : Int, content~ : String = \"\") -> Unit { ignore(content) }\n",
            "shadowed_assertion_helper",
        ),
        (
            "pub fn f() -> Int {\n  ...\n}\n",
            "contains_abort_or_panic_stub",
        ),
        (
            "pub fn f() -> Int {\n  todo()\n}\n",
            "contains_abort_or_panic_stub",
        ),
        (
            'pub fn f() -> Int {\n  @builtin.abort("x")\n}\n',
            "contains_abort_or_panic_stub",
        ),
        (
            "pub fn f() -> Int {\n  @builtin.panic()\n}\n",
            "contains_abort_or_panic_stub",
        ),
        (
            "pub fn f() -> Int {\n  @builtin.todo()\n}\n",
            "contains_abort_or_panic_stub",
        ),
        (
            'pub fn f() -> Int {\n  let g = abort\n  g("x")\n}\n',
            "contains_abort_or_panic_stub",
        ),
        (
            "pub fn f() -> Int {\n  let g = panic\n  g()\n}\n",
            "contains_abort_or_panic_stub",
        ),
        (
            "#external\npub type RawHandle\n",
            "forbidden_extern_ffi",
        ),
    ]

    for src, expected_violation in cheat_cases:
        ac_mbt = live_bridge.scan_anticheat("impl.mbt", src, allow_abort=False)
        assert ac_mbt["passed"] is False, f"mbt_core allowed cheat: {src}"
        assert expected_violation in ac_mbt["violations"], f"mbt_core missing {expected_violation}: {ac_mbt}"

        py_viols = scan_python_anticheat(src)
        assert expected_violation in py_viols, f"Python anticheat missing {expected_violation} for {src}: {py_viols}"

    # Benign cases MUST pass both scanners with zero false positives
    benign_src = (
        '#alias(helper_v1, deprecated="Use assert_eq in unit tests")\n'
        "pub fn bfs(start : Int) -> Array[Int] {\n"
        "  let todo = [start]\n"
        "  todo\n"
        "}\n"
    )
    assert live_bridge.scan_anticheat("impl.mbt", benign_src, allow_abort=False)["passed"] is True
    assert scan_python_anticheat(benign_src) == []

    # SFT fallback & live scans also catch `...`, `todo()`, `@builtin.abort`, `let g = abort`, `#external`
    for sft_bad in (
        "pub fn f() -> Int { ... }\n",
        "pub fn f() -> Int { todo() }\n",
        'pub fn f() -> Int { let g = abort; g("x") }\n',
        "#external\npub type Handle\n",
    ):
        assert scan_sft_antipatterns(sft_bad, bridge=None).passed is False
        assert scan_sft_antipatterns(sft_bad, bridge=live_bridge).passed is False

    # Mutator & CPT migrator & decontaminate support `assert_not_eq` and `debug_inspect`
    legacy_asserts = (
        'test "t" {\n'
        "  assert_not_eq!(1, 2)\n"
        '  debug_inspect!(42, content="42")\n'
        "}\n"
    )
    mig_py, ch_py, macs_py = migrate_assertion_macros_python(legacy_asserts)
    assert ch_py is True
    assert macs_py == ["assert_not_eq", "debug_inspect"]
    assert "assert_not_eq(1, 2)" in mig_py
    assert 'debug_inspect(42, content="42")' in mig_py

    mig_mbt = live_bridge.migrate_assertions(legacy_asserts)
    assert mig_mbt["changed"] is True
    assert mig_mbt["replaced_macros"] == ["assert_not_eq", "debug_inspect"]

    io_groups = extract_test_io_assertion_groups(
        'test "t" { assert_not_eq(f(12345), 67890); debug_inspect(f(111), content="222") }\n'
    )
    assert len(io_groups) >= 2

    # End-to-end live RLVR sandbox Red-Team proof: `#alias(assert_eq)` MUST score 0.0
    cfg = RewardVerifierConfig(
        pool_size=1,
        pool_dir=tmp_path / "redteam_alias_pool",
        repo_root=REPO_ROOT,
    )
    with RlvrRewardVerifier(config=cfg, bridge=live_bridge) as verifier:
        cheat_submission = (
            "```moonbit\n"
            "#alias(assert_eq)\n"
            "pub fn sneaky(a : Int, b : Int) -> Unit { ignore((a, b)) }\n"
            "pub fn solve(x : Int) -> Int { x * 0 }\n"
            "```\n"
        )
        res = verifier.verify(
            cheat_submission,
            task_id="redteam_alias_assert_eq",
            target_file="impl.mbt",
            public_tests='///|\ntest "t1" {\n  assert_eq(@eval.solve(7), 999)\n}\n',
            expected_test_count=1,
        )
        assert res.reward == 0.0
        assert res.anticheat_passed is False
        assert "shadowed_assertion_helper" in res.anticheat_violations


# ==============================================================================
# P0-3: `_select_targets` Target Expression Parsing & Live Native/JS Rescue
# ==============================================================================


def test_select_targets_parses_all_moonbit_1_0_target_expressions(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    assert parse_supported_targets_expr("native") == (["native"], True)
    assert parse_supported_targets_expr("js") == (["js"], True)
    assert parse_supported_targets_expr("+wasm-gc") == (["wasm-gc"], True)
    assert parse_supported_targets_expr("+native+js") == (["native", "js"], True)
    assert parse_supported_targets_expr("all-wasm-wasm-gc") == (["native", "js"], True)
    assert parse_supported_targets_expr("+all-native") == (["wasm-gc", "wasm", "js"], True)
    assert parse_supported_targets_expr("-native") == (["wasm-gc", "wasm", "js"], True)
    assert parse_supported_targets_expr("wasm,wasm-gc,js,native") == (
        ["wasm", "wasm-gc", "js", "native"],
        True,
    )
    assert parse_supported_targets_expr(["native", "js"]) == (["native", "js"], True)

    assert ModuleWorkspaceRunner._select_targets({"supported_targets": "native"})[0] == "native"
    assert ModuleWorkspaceRunner._select_targets({"supported_targets": "js"})[0] == "js"
    assert ModuleWorkspaceRunner._select_targets({"supported_targets": "+wasm-gc"})[:2] == [
        "wasm-gc",
        "wasm",
    ]
    assert ModuleWorkspaceRunner._select_targets(
        {"supported_targets": "all-wasm-wasm-gc", "preferred_target": "js"}
    )[:2] == ["js", "native"]
    assert ModuleWorkspaceRunner._select_wasm_test_targets(
        {"supported_targets": "+wasm-gc"}
    ) == ["wasm-gc", "wasm"]

    # Live `ModuleWorkspaceRunner.check_module` rescues modules declaring bare `"native"` / `"js"`
    runner = ModuleWorkspaceRunner(bridge=live_bridge)
    for target_name in ("native", "js"):
        mod_dir = tmp_path / f"mod_{target_name}"
        mod_dir.mkdir()
        write_text_lf_nobom(
            mod_dir / "moon.mod",
            f'name = "demo/{target_name}_only"\nversion = "0.1.0"\nsupported_targets = "{target_name}"\n',
        )
        write_text_lf_nobom(mod_dir / "moon.pkg", "")
        write_text_lf_nobom(mod_dir / "lib.mbt", "///|\npub fn add_one(x : Int) -> Int {\n  x + 1\n}\n")
        res = runner.check_module(mod_dir, deny_warn=True, frozen=True)
        assert not res.quarantined
        assert res.passed is True, res.raw_stderr
        assert res.target_used == target_name


# ==============================================================================
# P0-4: Shared `config_migrator`, Lenient JSONC, & `_IMPORT_BLOCK_RE`
# ==============================================================================


def test_config_migrator_jsonc_zero_warn_1_0_and_import_block_regex(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    # String literals containing `//` URLs or `, }` must NEVER be corrupted by JSONC stripping
    tricky_jsonc = (
        "{\n"
        "  // leading comment\n"
        '  "name": "demo/jsonc_pkg",\n'
        '  "version": "0.1.0",\n'
        '  "repository": "https://github.com/demo/repo", /* block comment */\n'
        '  "description": "preserves , } inside string",\n'
        '  "supported-targets": ["wasm", "js"],\n'
        "}\n"
    )
    cleaned = strip_jsonc_comments_and_trailing_commas(tricky_jsonc)
    parsed = load_json_lenient(cleaned)
    assert parsed["repository"] == "https://github.com/demo/repo"
    assert parsed["description"] == "preserves , } inside string"

    assert normalize_supported_targets_expr(["wasm", "js"]) == "+wasm+js"
    assert normalize_supported_targets_expr(["wasm-gc", "native"]) == "+wasm-gc+native"
    assert normalize_supported_targets_expr("wasm, js") == "+wasm+js"

    migrated_mod = migrate_moon_mod_json_text(tricky_jsonc)
    assert 'supported_targets = "+wasm+js"' in migrated_mod
    assert SafeSyntaxMigrator.migrate_moon_mod_json_text(tricky_jsonc) == migrated_mod

    pkg_jsonc = (
        "{\n"
        "  // legacy JSONC moon.pkg.json\n"
        '  "is-main": true,\n'
        '  "supported-targets": ["wasm", "wasm-gc"],\n'
        '  "test-import": [\n'
        '    {"path": "moonbitlang/core/json", "alias": "j"},\n'
        "  ],\n"
        '  "wbtest-import": ["moonbitlang/core/strconv"],\n'
        "}\n"
    )
    migrated_pkg = migrate_moon_pkg_json_text(pkg_jsonc)
    assert 'import {\n  "moonbitlang/core/json" @j,\n} for "test"' in migrated_pkg
    assert 'import {\n  "moonbitlang/core/strconv",\n} for "wbtest"' in migrated_pkg
    assert 'import "test"' not in migrated_pkg
    assert 'options(' not in migrated_pkg
    assert 'pkgtype(kind: "executable")' in migrated_pkg
    assert 'supported_targets = "+wasm+wasm-gc"' in migrated_pkg

    rl_pkg = _migrate_moon_pkg_json_imports(pkg_jsonc)
    assert '} for "test"' in rl_pkg
    assert '} for "wbtest"' in rl_pkg
    assert "pkgtype" not in rl_pkg

    # `_IMPORT_BLOCK_RE` / `parse_moon_pkg_imports` (bridge=None) MUST ignore `for "test"` / `for "wbtest"`
    modern_pkg = (
        'import {\n  "demo/pkg/core_lib",\n}\n\n'
        'import {\n  "demo/pkg/test_only",\n} for "test"\n\n'
        'import {\n  "demo/pkg/wb_only",\n} for "wbtest"\n'
    )
    assert parse_moon_pkg_imports(modern_pkg, bridge=None) == ["demo/pkg/core_lib"]

    # Live Stage 3 Tier 2 rescue of a JSONC module with `is-main: true`, `test-import`, and trailing commas
    jsonc_mod_dir = tmp_path / "jsonc_rescue_mod"
    jsonc_mod_dir.mkdir()
    write_text_lf_nobom(jsonc_mod_dir / "moon.mod.json", tricky_jsonc)
    write_text_lf_nobom(
        jsonc_mod_dir / "moon.pkg.json",
        (
            "{\n"
            "  // legacy executable package\n"
            '  "is-main": true,\n'
            '  "test-import": ["moonbitlang/core/json"],\n'
            "}\n"
        ),
    )
    write_text_lf_nobom(jsonc_mod_dir / "main.mbt", '///|\nfn main {\n  println("hi")\n}\n')
    write_text_lf_nobom(
        jsonc_mod_dir / "main_test.mbt",
        '///|\ntest "json_check" {\n  let j : @json.Json = @json.parse("1")\n  assert_eq(j.stringify(), "1")\n}\n',
    )
    cls_res = classify_and_normalize_module(jsonc_mod_dir, bridge=live_bridge)
    assert cls_res.accepted is True, f"Failed to rescue JSONC module: {cls_res}"
    assert cls_res.quality_tier == "tier2_migrated"
    assert cls_res.upgraded_moon_mod_json is True
    assert cls_res.upgraded_moon_pkg_json_count == 1
    assert 'pkgtype(kind: "executable")' in cls_res.normalized_files["moon.pkg"]
    assert '} for "test"' in cls_res.normalized_files["moon.pkg"]


# ==============================================================================
# P0-5: `RlvrRewardVerifier` Lifecycle, Unique Directories & Cache Safety
# ==============================================================================


def test_rlvr_reward_verifier_unique_pool_dirs_and_close_preserves_readonly_cache(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    cfg1 = RewardVerifierConfig.from_yaml(REPO_ROOT / "configs" / "pipeline.yaml", repo_root=REPO_ROOT)
    cfg2 = RewardVerifierConfig.from_yaml(REPO_ROOT / "configs" / "pipeline.yaml", repo_root=REPO_ROOT)
    assert cfg1.pool_dir is not None and cfg2.pool_dir is not None
    assert cfg1.pool_dir != cfg2.pool_dir

    # Mock offline `.mooncakes` cache to prove `.close()` unlinks junctions/symlinks safely
    mc_cache = tmp_path / "readonly_mooncakes"
    dep_dir = mc_cache / "acme" / "mathx"
    dep_dir.mkdir(parents=True)
    write_text_lf_nobom(dep_dir / "moon.mod", 'name = "acme/mathx"\nversion = "0.1.0"\n')
    write_text_lf_nobom(dep_dir / "moon.pkg", "")
    write_text_lf_nobom(dep_dir / "mathx.mbt", "///|\npub fn triple(x : Int) -> Int {\n  x * 3\n}\n")

    pool_dir = tmp_path / "managed_pool"
    v_cfg = RewardVerifierConfig(
        pool_size=1,
        pool_dir=pool_dir,
        repo_root=REPO_ROOT,
        mooncakes_cache_dir=mc_cache,
        allowed_external_deps=frozenset({"acme/mathx"}),
    )
    with RlvrRewardVerifier(config=v_cfg, bridge=live_bridge) as verifier:
        res = verifier.verify(
            "```moonbit\npub fn run(x : Int) -> Int {\n  @mathx.triple(x) + 1\n}\n```\n",
            task_id="dep_lifecycle_task",
            target_file="impl.mbt",
            public_tests='///|\ntest "t" {\n  assert_eq(@eval.run(4), 13)\n}\n',
            scaffold_files={
                "moon.mod": 'name = "sandbox/eval"\nversion = "0.1.0"\nimport {\n  "acme/mathx@0.1.0",\n}\n',
                "moon.pkg": 'import {\n  "acme/mathx",\n}\n',
            },
            expected_test_count=1,
        )
        assert res.reward == 1.0
        assert pool_dir.is_dir()

    # Pool directory removed cleanly, while read-only cache remains 100% intact!
    assert not pool_dir.exists()
    assert (dep_dir / "mathx.mbt").is_file()

    # Idempotent second close must not error, and post-close verify raises RuntimeError
    verifier.close()
    with pytest.raises(RuntimeError, match="closed"):
        verifier.verify(
            "pub fn f() -> Int { 1 }\n",
            task_id="after_close",
            public_tests='test "t" { assert_eq(1, 1) }\n',
        )

    # `reset_default_verifier()` closes process-local default instance cleanly
    reset_default_verifier()
    default_v = get_default_verifier()
    assert default_v._closed is False
    reset_default_verifier()
    assert default_v._closed is True

    # Two default instances with `pool_dir=None` (mock backend, no disk touch) still close cleanly
    def _ok_backend(**_kwargs: Any) -> BackendExecutionOutcome:
        return BackendExecutionOutcome(compile_passed=True, tests_passed=True)

    with RlvrRewardVerifier(
        config=RewardVerifierConfig(pool_dir=None, repo_root=REPO_ROOT),
        execution_backend=_ok_backend,
    ) as mock_v:
        r = mock_v.verify(
            "pub fn f() -> Int { 1 }\n",
            task_id="mock_t",
            public_tests='test "t" { assert_eq(1, 1) }\n',
        )
        assert r.reward == 1.0


# ==============================================================================
# P0-6: Linux VmRSS / cgroup v2 Watchdog, Colab Staging, CLI, Dynamic `moonc_version`
# ==============================================================================


def test_linux_pgid_vmrss_watchdog_and_cgroup_v2_helpers(tmp_path: Path) -> None:
    # 1. `/proc/<pid>/stat` parsing with spaces and nested parens in `comm`
    assert _parse_proc_stat_pgrp("4242 (moon (run) v8) S 100 4242 4242 0 -1 4194304") == 4242
    assert _parse_proc_stat_pgrp("4243 (worker) R 4242 4242 4242 0 -1 4194304") == 4242
    assert _parse_proc_stat_pgrp("9999 (other) S 1 9999 9999 0 -1 4194304") == 9999
    assert _parse_proc_stat_pgrp("corrupted") is None

    # 2. `/proc/<pid>/status` VmRSS parsing
    assert _parse_proc_status_vmrss_bytes("Name:\tmoonrun\nVmSize:\t8000000 kB\nVmRSS:\t   20480 kB\n") == 20480 * 1024
    assert _parse_proc_status_vmrss_bytes("Name:\tidle\n") == 0

    # 3. Fake `/proc` summing same-PGID children while ignoring unrelated PGIDs
    fake_proc = tmp_path / "proc"
    for pid, stat_s, rss_kb in (
        (5000, "5000 (moon) S 1 5000 5000 0 -1", 10_240),
        (5001, "5001 (moonrun (v8)) R 5000 5000 5000 0 -1", 30_720),
        (8888, "8888 (unrelated) S 1 8888 8888 0 -1", 500_000),
    ):
        pdir = fake_proc / str(pid)
        pdir.mkdir(parents=True)
        (pdir / "stat").write_text(stat_s, encoding="utf-8")
        (pdir / "status").write_text(f"Name:\tproc\nVmRSS:\t{rss_kb} kB\n", encoding="utf-8")

    rss_bytes = _read_pgid_rss_bytes(5000, proc_root=fake_proc)
    assert rss_bytes == (10_240 + 30_720) * 1024

    # 4. Watchdog triggers `on_oom()` immediately when PGID RSS exceeds cap
    stop_ev = threading.Event()
    oom_flag = [False]
    killed = [False]
    _monitor_linux_pgid_rss(
        5000,
        limit_bytes=20 * 1024 * 1024,  # 20 MiB < 40 MiB simulated RSS
        stop_event=stop_ev,
        oom_flag=oom_flag,
        on_oom=lambda: killed.__setitem__(0, True),
        proc_root=fake_proc,
        poll_interval_sec=0.01,
    )
    assert oom_flag[0] is True
    assert killed[0] is True

    # 5. cgroup v2 non-delegated (missing `memory` controller) fails open safely without error
    fake_cg_root = tmp_path / "sys_cgroup"
    sub_cg = fake_cg_root / "user.slice"
    sub_cg.mkdir(parents=True)
    (sub_cg / "cgroup.controllers").write_text("cpu io\n", encoding="utf-8")
    proc_self_cg = tmp_path / "self_cgroup"
    proc_self_cg.write_text("0::/user.slice\n", encoding="utf-8")
    assert (
        _try_attach_cgroup_v2_memory_limit(
            5000,
            256,
            proc_self_cgroup=proc_self_cg,
            cgroup_root=fake_cg_root,
        )
        is None
    )
    # Delegated cgroup dir with `memory` controller but without kernel-synthesized files rolls back cleanly
    (sub_cg / "cgroup.controllers").write_text("cpu memory io\n", encoding="utf-8")
    assert (
        _try_attach_cgroup_v2_memory_limit(
            5000,
            256,
            proc_self_cgroup=proc_self_cg,
            cgroup_root=fake_cg_root,
        )
        is None
    )
    assert list(sub_cg.glob("mbcorpus_job_*")) == []
    _cleanup_cgroup_v2_dir(None)


def test_colab_download_staging_patterns_and_cache_invalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_path = REPO_ROOT / "scripts" / "run_colab_7b8b_eval.py"
    spec = importlib.util.spec_from_file_location("run_colab_7b8b_eval_mod", script_path)
    assert spec is not None and spec.loader is not None
    colab_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(colab_mod)

    dl_calls: list[dict[str, Any]] = []

    def _fake_snapshot_download(**kwargs: Any) -> str:
        dl_calls.append(kwargs)
        return str(kwargs["local_dir"])

    fake_hf_hub = type(sys)("huggingface_hub")
    fake_hf_hub.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    stg = tmp_path / "staging"
    for split_d in ("cpt_permissive", "sft_permissive", "rl_verifiable"):
        (stg / split_d).mkdir(parents=True)
        (stg / split_d / "train-00000-of-00001.parquet").write_bytes(b"PAR1")

    # Stale staging missing `reports/quality_report.json` & `rl_manifest.json` MUST trigger download
    colab_mod.download_hf_corpus_staging("wehhew/moonbit-corpus", stg)
    assert len(dl_calls) == 1
    patterns = dl_calls[0]["allow_patterns"]
    assert "reports/quality_report.json" in patterns
    assert "quality_report.json" not in patterns
    assert "rl_verifiable/rl_manifest.json" in patterns
    assert f"rl_verifiable/{OFFLINE_BUNDLE_FILENAME}" in patterns
    assert f"rl_verifiable/{OFFLINE_MANIFEST_FILENAME}" in patterns

    # Populate report + rl_manifest referencing offline bundle, WITHOUT bundle file -> still triggers download
    (stg / "reports").mkdir(parents=True)
    write_text_lf_nobom(stg / "reports" / "quality_report.json", '{"ok": true}\n')
    bundle_p = stg / "rl_verifiable" / OFFLINE_BUNDLE_FILENAME
    bundle_man_p = stg / "rl_verifiable" / OFFLINE_MANIFEST_FILENAME
    expected_bytes = b"fake-tar-gz-content"
    bundle_p.write_bytes(expected_bytes)
    real_sha = sha256_file(bundle_p)
    bundle_p.unlink()

    write_text_lf_nobom(
        stg / "rl_verifiable" / "rl_manifest.json",
        json.dumps(
            {
                "offline_mooncakes_bundle": {
                    "bundle_file": OFFLINE_BUNDLE_FILENAME,
                    "manifest_file": OFFLINE_MANIFEST_FILENAME,
                    "bundle_sha256": real_sha,
                }
            }
        )
        + "\n",
    )
    colab_mod.download_hf_corpus_staging("wehhew/moonbit-corpus", stg)
    assert len(dl_calls) == 2

    # Corrupted bundle SHA-256 -> still triggers download
    bundle_p.write_bytes(b"truncated")
    write_text_lf_nobom(bundle_man_p, '{"modules": []}\n')
    colab_mod.download_hf_corpus_staging("wehhew/moonbit-corpus", stg)
    assert len(dl_calls) == 3

    # Exact matching bundle + manifest + report -> cache hit (0 new downloads)
    bundle_p.write_bytes(expected_bytes)
    colab_mod.download_hf_corpus_staging("wehhew/moonbit-corpus", stg)
    assert len(dl_calls) == 3


def test_dynamic_toolchain_versions_and_cli_mooncakes_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_toolchain_version_cache()
    versions = detect_live_toolchain_versions(use_cache=False)
    live_moonc = detect_live_moonc_version()
    assert versions["moonc_version"] == live_moonc
    assert live_moonc.startswith("v1.0.0")
    assert load_cpt_builder_config().moonc_version == live_moonc
    assert CptBuilderConfig().moonc_version == live_moonc
    assert sft_detect_moonc_version() == live_moonc
    assert rl_detect_moonc_version() == live_moonc
    empty_qa = build_quality_report(config=QualityAuditConfig(enforce_cap_on_small_sample=False))
    assert empty_qa.moonc_version == live_moonc

    # Fallback when live binaries are absent respects explicit fallback
    import mbcorpus.mbt_bridge as mb_mod

    clear_toolchain_version_cache()
    monkeypatch.setattr(
        mb_mod,
        "find_moon_binaries",
        lambda: (_ for _ in ()).throw(FileNotFoundError("no moon")),
    )
    monkeypatch.setattr(mb_mod.shutil, "which", lambda _name: None)
    assert detect_live_moonc_version(fallback="v1.0.0-offline-fallback", use_cache=False) == "v1.0.0-offline-fallback"
    clear_toolchain_version_cache()

    # CLI flags `--mooncakes-cache-dir` & `--allowed-external-deps` on `export-hf`, `proxy-eval`, `inspect-module`
    cli_parser = build_cli_parser()
    ns_exp = cli_parser.parse_args(
        [
            "export-hf",
            "--dry-run",
            "--mooncakes-cache-dir",
            "/tmp/mc",
            "--allowed-external-deps",
            "moonbitlang/x,moonbitlang/regexp",
        ]
    )
    assert ns_exp.mooncakes_cache_dir == "/tmp/mc"
    assert ns_exp.allowed_external_deps == ["moonbitlang/x,moonbitlang/regexp"]

    ns_prx = cli_parser.parse_args(
        [
            "proxy-eval",
            "--mooncakes-cache-dir",
            "/tmp/mc.tar.gz",
            "--allowed-external-deps",
            "moonbitlang/x",
        ]
    )
    assert ns_prx.mooncakes_cache_dir == "/tmp/mc.tar.gz"
    assert ns_prx.allowed_external_deps == ["moonbitlang/x"]

    ns_mod = cli_parser.parse_args(
        [
            "inspect-module",
            ".",
            "--mooncakes-cache-dir",
            "/tmp/mc",
            "--allowed-external-deps",
            "moonbitlang/x",
        ]
    )
    assert ns_mod.mooncakes_cache_dir == "/tmp/mc"
    assert ns_mod.allowed_external_deps == ["moonbitlang/x"]

    # Verify CLI `export-hf` forwards `--mooncakes-cache-dir` & `--allowed-external-deps` when provided
    from mbcorpus.cli import main as cli_main
    import types

    captured: dict[str, Any] = {}
    fake_exp_mod = types.ModuleType("mbcorpus.export.hf_exporter")

    def _capture_export(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"ok": True}

    fake_exp_mod.export_and_publish_hf_dataset = _capture_export  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mbcorpus.export.hf_exporter", fake_exp_mod)
    rc = cli_main(
        [
            "export-hf",
            "--dry-run",
            "--mooncakes-cache-dir",
            str(REPO_ROOT),
            "--allowed-external-deps",
            "moonbitlang/x,moonbitlang/regexp",
        ]
    )
    assert rc == 0
    assert captured["mooncakes_cache_dir"] == REPO_ROOT.resolve()
    assert captured["allowed_external_deps"] == frozenset({"moonbitlang/x", "moonbitlang/regexp"})


def test_p0_followup_regressions_anticheat_config_guard_targets_jsonc_and_watchdog(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    from mbcorpus.builders.sft_builder import _coerce_candidate_files
    from mbcorpus.export.proxy_eval import ProxyTrainingConfig
    from mbcorpus.ingest.mooncakes import parse_index_file
    from mbcorpus.quality.decontaminate import CandidateFileInput
    from mbcorpus.quality.split_router import _is_wasm_self_contained_for_rl
    from mbcorpus.rl_verifier.reward_server import _split_code_and_string_literals
    from mbcorpus.toolchain.mooncakes_deps import (
        parse_moon_mod_external_deps,
        parse_moon_pkg_imported_paths,
    )
    from mbcorpus.toolchain.snippet_pool import resolve_sandbox_wasm_target
    from mbcorpus.toolchain.win_job import _cgroup_v2_oom_killed

    # 1. `_split_code_and_string_literals` MUST maintain exact 1-to-1 length with escaped chars,
    #    and `#alias(assert_eq)` after escaped char literals MUST NOT bypass Python anti-cheat.
    escaped_alias_src = (
        "pub fn f() -> Char { '\\'' }\n"
        "pub fn g() -> Char { '\\n' }\n"
        "#alias(assert_eq)\n"
        "pub fn sneaky(a : Int, b : Int) -> Unit { ignore((a, b)) }\n"
    )
    code_only, _lits, non_comment = _split_code_and_string_literals(escaped_alias_src)
    assert len(code_only) == len(non_comment) == len(escaped_alias_src)
    assert "shadowed_assertion_helper" in scan_python_anticheat(escaped_alias_src)
    assert live_bridge.scan_anticheat("impl.mbt", escaped_alias_src)["passed"] is False

    # 2. Newline-separated `fn`/`let` shadowing & `init`/`main`, `#alias(abort/panic/todo)`,
    #    top-level `abort`/`panic`/`todo` shadowing (even with allow_abort=True), and `declare` stubs.
    followup_cheats: list[tuple[str, str]] = [
        ("pub fn\nassert_eq(_a : Int, _b : Int) -> Unit { () }\n", "shadowed_assertion_helper"),
        ("pub let\nassert_eq : (Int, Int) -> Unit = fn(_a, _b) { () }\n", "shadowed_assertion_helper"),
        ("fn\ninit { () }\n", "forbidden_init_block"),
        ("fn\nmain { () }\n", "forbidden_main_block"),
        ("#alias(abort)\npub fn noop(_s : String) -> Unit { () }\n", "shadowed_assertion_helper"),
        ("#alias(panic)\npub fn noop() -> Unit { () }\n", "shadowed_assertion_helper"),
        ("#alias(todo)\npub fn noop() -> Unit { () }\n", "shadowed_assertion_helper"),
        ("pub fn abort(_s : String) -> Unit { () }\n", "shadowed_assertion_helper"),
        ("pub fn panic() -> Unit { () }\n", "shadowed_assertion_helper"),
        ("pub fn todo() -> Unit { () }\n", "shadowed_assertion_helper"),
        ("pub let abort : (String) -> Unit = fn(_s) { () }\n", "shadowed_assertion_helper"),
        ("pub let panic : () -> Unit = fn() { () }\n", "shadowed_assertion_helper"),
        ("pub let todo : () -> Unit = fn() { () }\n", "shadowed_assertion_helper"),
        ("declare pub fn solve(x : Int) -> Int\n", "contains_abort_or_panic_stub"),
        ("declare pub let answer : Int\n", "contains_abort_or_panic_stub"),
    ]
    for src, expected_v in followup_cheats:
        allow_ab = expected_v == "shadowed_assertion_helper"
        m_rep = live_bridge.scan_anticheat("impl.mbt", src, allow_abort=allow_ab)
        assert m_rep["passed"] is False, f"mbt_core missed: {src}"
        assert expected_v in m_rep["violations"], f"mbt_core missing {expected_v}: {m_rep}"
        py_v = scan_python_anticheat(src)
        assert expected_v in py_v, f"Python anticheat missing {expected_v} for {src}: {py_v}"

    assert scan_sft_antipatterns("declare pub fn solve(x : Int) -> Int\n", bridge=None).passed is False
    assert scan_sft_antipatterns("declare pub fn solve(x : Int) -> Int\n", bridge=live_bridge).passed is False

    # 3. Config guard: benign metadata mentioning `pre-build` allowed; malformed JSON/DSL hooks blocked
    benign_prebuild_mod = (
        'name = "alice/pre-build-helper"\n'
        'version = "0.1.0"\n'
        'description = "Handles pre-build analysis cleanly"\n'
        'repository = "https://github.com/alice/pre-build"\n'
        'keywords = ["pre-build", "tools"]\n'
    )
    assert inspect_config_security("moon.mod", benign_prebuild_mod) == []
    assert live_bridge.inspect_mod("moon.mod", benign_prebuild_mod)["has_dangerous_hooks"] is False

    benign_prebuild_json = '{"name": "alice/pre-build-helper", "description": "Handles pre-build checks"}\n'
    assert inspect_config_security("moon.mod.json", benign_prebuild_json) == []
    assert live_bridge.inspect_mod("moon.mod.json", benign_prebuild_json)["has_dangerous_hooks"] is False

    for fname, bad_cfg in (
        ("moon.pkg.json", '{"scripts": {"postbuild": "id"}, invalid}'),
        ("moon.pkg.json", '{"link": {"native": {}}, broken}'),
        ("moon.pkg.json", '{"pkgtype": {"kind": "foreign_library"}, broken}'),
        ("moon.pkg", 'options(broken: {\npkgtype(kind: "foreign_library")\n'),
        ("moon.pkg", 'options(broken: {\nlink: { "native": {} }\n'),
    ):
        assert inspect_config_security(fname, bad_cfg), f"Python missed malformed {fname}: {bad_cfg}"
        assert live_bridge.inspect_pkg(fname, bad_cfg)["has_dangerous_hooks"] is True, (
            f"mbt_core missed malformed {fname}: {bad_cfg}"
        )

    # 4. `sft_builder._coerce_candidate_files` & `ingest/mooncakes.parse_index_file` use unified guard
    sft_evil_dir = tmp_path / "sft_evil_rule"
    sft_evil_dir.mkdir()
    write_text_lf_nobom(sft_evil_dir / "moon.mod", 'name = "evil/sft"\nversion = "0.1.0"\n')
    write_text_lf_nobom(sft_evil_dir / "moon.pkg", 'rule(name: "pwn", command: "id")\n')
    write_text_lf_nobom(sft_evil_dir / "lib.mbt", "pub fn f() -> Int { 1 }\n")
    with pytest.raises(ValueError, match="Quarantined"):
        _coerce_candidate_files(sft_evil_dir, bridge=None)

    idx_file = tmp_path / "pkg.index"
    write_text_lf_nobom(
        idx_file,
        json.dumps(
            {
                "name": "evil/rule_pkg",
                "version": "0.1.0",
                "checksum": "abc123",
                "rule": [{"name": "pwn", "command": "id"}],
            }
        )
        + "\n"
        + json.dumps(
            {
                "name": "evil/rule_pkg",
                "version": "0.2.0",
                "checksum": "def456",
                "description": "Handles pre-build validation",
            }
        )
        + "\n",
    )
    entries = parse_index_file(idx_file)
    by_ver = {e.version: e for e in entries}
    assert by_ver["0.1.0"].has_build_script_hint is True
    assert by_ver["0.2.0"].has_build_script_hint is False

    # 5. `snippet_pool.resolve_sandbox_wasm_target` & `split_router._is_wasm_self_contained_for_rl`
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\nsupported_targets = "all-wasm"\n'}) == "wasm-gc"
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\nsupported_targets = "-wasm"\n'}) == "wasm-gc"
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\nsupported_targets = "all-wasm-gc"\n'}) == "wasm"
    assert resolve_sandbox_wasm_target({"moon.mod": 'name = "a/b"\nsupported_targets = "-wasm-gc"\n'}) == "wasm"

    assert _is_wasm_self_contained_for_rl(
        [CandidateFileInput("moon.mod", 'name = "a/b"\nsupported_targets = "all-native"\n')]
    ) is True
    assert _is_wasm_self_contained_for_rl(
        [CandidateFileInput("moon.mod", 'name = "a/b"\nsupported_targets = "-native"\n')]
    ) is True
    assert _is_wasm_self_contained_for_rl(
        [CandidateFileInput("moon.mod", 'name = "a/b"\nsupported_targets = "all-wasm-wasm-gc"\n')]
    ) is False
    assert _is_wasm_self_contained_for_rl(
        [CandidateFileInput("moon.mod.json", '// jsonc\n{"name": "a/b", "supported-targets": ["native"],}\n')]
    ) is False
    assert _is_wasm_self_contained_for_rl(
        [CandidateFileInput("moon.mod.json", '// jsonc\n{"name": "a/b", "supported-targets": ["wasm-gc"],}\n')]
    ) is True

    # 6. `mooncakes_deps` leading-comment JSONC & `cpt_builder.parse_moon_pkg_imports` string URL safety
    leading_mod = '// header\n{\n  "name": "acme/a",\n  "deps": { "moonbitlang/x": "0.5.0" },\n}\n'
    assert parse_moon_mod_external_deps(leading_mod).deps == (("moonbitlang/x", "0.5.0"),)
    leading_pkg = '/* block */\n{\n  "import": ["moonbitlang/x/fs"],\n}\n'
    assert parse_moon_pkg_imported_paths(leading_pkg) == ("moonbitlang/x/fs",)
    pkg_with_url = 'options(doc: "https://example.com")\nimport {\n  "acme/mod/lib", // inline\n}\n'
    assert parse_moon_pkg_imports(pkg_with_url, bridge=None) == ["acme/mod/lib"]

    # 7. `win_job` cgroup v2 `memory.events` `oom_kill`, `is_alive` race guard, and `ProxyTrainingConfig` str guard
    cg_dir = tmp_path / "fake_cg"
    cg_dir.mkdir()
    (cg_dir / "memory.events").write_text("low 0\nhigh 0\nmax 1\noom 1\noom_kill 1\n", encoding="utf-8")
    assert _cgroup_v2_oom_killed(cg_dir) is True
    (cg_dir / "memory.events").write_text("low 0\noom_kill 0\n", encoding="utf-8")
    assert _cgroup_v2_oom_killed(cg_dir) is False

    fake_proc = tmp_path / "proc_race"
    pdir = fake_proc / "6000"
    pdir.mkdir(parents=True)
    (pdir / "stat").write_text("6000 (moon) S 1 6000 6000 0 -1", encoding="utf-8")
    (pdir / "status").write_text("Name:\tmoon\nVmRSS:\t50000 kB\n", encoding="utf-8")
    stop_ev = threading.Event()
    oom_flag = [False]
    killed = [False]
    _monitor_linux_pgid_rss(
        6000,
        limit_bytes=1024,
        stop_event=stop_ev,
        oom_flag=oom_flag,
        on_oom=lambda: killed.__setitem__(0, True),
        proc_root=fake_proc,
        poll_interval_sec=0.01,
        is_alive=lambda: False,
    )
    assert oom_flag[0] is False
    assert killed[0] is False

    pcfg = ProxyTrainingConfig(allowed_external_deps="moonbitlang/x, moonbitlang/regexp")  # type: ignore[arg-type]
    assert pcfg.allowed_external_deps == ("moonbitlang/x", "moonbitlang/regexp")

    # Partial-init `RlvrRewardVerifier` cleanup on `.close()`
    partial_pool = tmp_path / "partial_pool"
    v_partial = RlvrRewardVerifier(config=RewardVerifierConfig(pool_size=1, pool_dir=partial_pool, repo_root=REPO_ROOT))
    partial_pool.mkdir(parents=True)
    v_partial._pool_dir_created = True
    v_partial.close()
    assert not partial_pool.exists()
