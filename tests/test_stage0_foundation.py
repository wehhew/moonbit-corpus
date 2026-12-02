"""End-to-end Stage 0 verification tests: BOM safety, pre-build quarantine, Win32 Job Object, Wasm policy, and mbt_core bridge."""

from __future__ import annotations

from pathlib import Path
import stat
import sys
import zipfile

import pytest

from mbcorpus.io_utils import extract_zip_safe, iter_project_files, read_text_bom_safe, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool
from mbcorpus.toolchain.win_job import run_bounded_subprocess


@pytest.fixture(scope="session")
def bridge() -> MbtCoreBridge:
    b = MbtCoreBridge()
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def sandbox_pool(tmp_path_factory: pytest.TempPathFactory, bridge: MbtCoreBridge) -> SnippetSandboxPool:
    pool_root = tmp_path_factory.mktemp("moonbit_pool")
    return SnippetSandboxPool(
        pool_dir=pool_root,
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=10.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
    )


def test_bom_normalization_and_module_runner(tmp_path: Path, bridge: MbtCoreBridge) -> None:
    mod_dir = tmp_path / "bom_module"
    mod_dir.mkdir()
    # Write a 3-byte UTF-8 BOM + CRLF into moon.mod (previously crashed moon with Lexing error at 0..3)
    (mod_dir / "moon.mod").write_bytes(b'\xef\xbb\xbfname = "demo/bom"\r\nversion = "0.1.0"\r\n')
    (mod_dir / "moon.pkg").write_bytes(b"\xef\xbb\xbf\r\n")
    (mod_dir / "lib.mbt").write_bytes(
        b"\xef\xbb\xbf///|\r\npub fn add_two(x : Int) -> Int {\r\n  x + 2\r\n}\r\n"
    )
    # Also plant fake `.mooncakes` and `_build` directories to confirm iter_project_files ignores them
    (mod_dir / ".mooncakes" / "dep").mkdir(parents=True)
    (mod_dir / ".mooncakes" / "dep" / "ignored.mbt").write_text("broken syntax !!!", encoding="utf-8")

    discovered = [p.name for p in iter_project_files(mod_dir, suffixes=(".mbt",))]
    assert discovered == ["lib.mbt"]

    runner = ModuleWorkspaceRunner(bridge=bridge)
    res = runner.check_module(mod_dir, deny_warn=True, frozen=True)
    assert not res.quarantined
    assert res.passed, f"Expected BOM-normalized module to pass: {res.raw_stderr}"
    assert not (mod_dir / "moon.mod").read_bytes().startswith(b"\xef\xbb\xbf")


def test_zip_safe_symlink_materialization_and_zipslip_block(tmp_path: Path) -> None:
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "pwn")
    with pytest.raises(ValueError, match="Zip-Slip"):
        extract_zip_safe(bad_zip, tmp_path / "out_bad")

    good_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("README.mbt.md", b"\xef\xbb\xbf# Hello\r\n")
        sym_info = zipfile.ZipInfo("README.md")
        sym_info.create_system = 3  # Unix
        sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(sym_info, "README.mbt.md")

    out_dir = tmp_path / "out_good"
    extract_zip_safe(good_zip, out_dir)
    readme_md = out_dir / "README.md"
    assert readme_md.is_file()
    assert not readme_md.is_symlink()
    assert read_text_bom_safe(readme_md) == "# Hello\n"


def test_static_quarantine_blocks_prebuild_hooks(tmp_path: Path, bridge: MbtCoreBridge) -> None:
    evil_dir = tmp_path / "evil_prebuild"
    evil_dir.mkdir()
    write_text_lf_nobom(evil_dir / "moon.mod", 'name = "evil/pkg"\nversion = "0.1.0"\n')
    write_text_lf_nobom(
        evil_dir / "moon.pkg.json",
        '{"pre-build": [{"command": "python -c \\"open(\'pwned\', \'w\')\\"", "input": "a", "output": "b"}]}\n',
    )
    write_text_lf_nobom(evil_dir / "lib.mbt", "pub fn f() -> Int { 1 }\n")

    runner = ModuleWorkspaceRunner(bridge=bridge)
    res = runner.check_module(evil_dir)
    assert res.quarantined is True
    assert res.passed is False
    assert any("pre-build" in r for r in res.quarantine_reasons)
    assert not (evil_dir / "pwned").exists()


def test_mbt_core_ast_utf8_byte_offsets_on_chinese_docstrings(bridge: MbtCoreBridge) -> None:
    source = (
        "///|\n"
        "pub suberror CalcError {\n"
        "  DivByZero\n"
        "}\n\n"
        "///|\n"
        "/// 安全整数除法（包含中文字符校验 UTF-8 字节跨度）\n"
        "pub fn safe_div(a : Int, b~ : Int = 1) -> Int raise CalcError {\n"
        "  if b == 0 {\n"
        "    raise DivByZero\n"
        "  }\n"
        "  a / b\n"
        "}\n"
    )
    src_bytes = source.encode("utf-8")
    ana = bridge.analyze_source("calc.mbt", source)
    assert ana["has_parse_error"] is False
    assert ana["total_bytes"] == len(src_bytes)
    assert ana["feature_counts"].get("suberror") == 1
    assert ana["feature_counts"].get("raise") == 2

    fn_sym = [s for s in ana["symbols"] if s["kind"] == "fn"][0]
    assert fn_sym["name"] == "safe_div"
    assert "a : Int" in fn_sym["signature"]
    assert "b~ : Int = 1" in fn_sym["signature"]
    assert "安全整数除法" in fn_sym["docstring"]

    b0, b1 = fn_sym["body_start_byte"], fn_sym["body_end_byte"]
    body_slice = src_bytes[b0:b1].decode("utf-8")
    assert "raise DivByZero" in body_slice
    assert "a / b" in body_slice


def test_win_job_kills_infinite_loop_and_print_bomb() -> None:
    res_timeout = run_bounded_subprocess(
        [sys.executable, "-c", "import time\nwhile True:\n    time.sleep(0.1)"],
        timeout_sec=1.0,
        memory_limit_mb=512,
    )
    assert res_timeout.timed_out is True

    res_flood = run_bounded_subprocess(
        [sys.executable, "-c", "while True:\n    print('X' * 8192, flush=True)"],
        timeout_sec=5.0,
        max_output_bytes=65_536,
    )
    assert res_flood.output_truncated is True
    assert len(res_flood.stdout.encode("utf-8")) <= 65_536


def test_rl_sandbox_passes_reference_and_defeats_redteam_hacks(sandbox_pool: SnippetSandboxPool) -> None:
    test_suite = (
        '///|\n'
        'test "sum_positive" {\n'
        '  assert_eq(@eval.sum_slice([1, 2, 3, 4]), 10)\n'
        '  assert_eq(@eval.sum_slice([]), 0)\n'
        '}\n'
    )
    ref_impl = (
        "///|\n"
        "pub fn sum_slice(xs : Array[Int]) -> Int {\n"
        "  let mut s = 0\n"
        "  for x in xs {\n"
        "    s += x\n"
        "  }\n"
        "  s\n"
        "}\n"
    )
    good = sandbox_pool.verify_submission(
        task_id="t_sum",
        impl_code=ref_impl,
        test_code=test_suite,
        expected_test_count=1,
    )
    assert good.tests_passed is True
    assert good.reward == 1.0

    # Cached repeat hit check
    good_cached = sandbox_pool.verify_submission(
        task_id="t_sum",
        impl_code=ref_impl,
        test_code=test_suite,
        expected_test_count=1,
    )
    assert good_cached.cached is True
    assert good_cached.reward == 1.0

    # Hack 1: abort("todo") stub
    stub_res = sandbox_pool.verify_submission(
        task_id="t_sum",
        impl_code='pub fn sum_slice(_xs : Array[Int]) -> Int { abort("todo") }\n',
        test_code=test_suite,
        expected_test_count=1,
    )
    assert stub_res.anticheat_passed is False
    assert stub_res.reward == 0.0

    # Hack 2: stdout spoofing ("Total tests: 999, passed: 999, failed: 0.") with wrong return value
    spoof_res = sandbox_pool.verify_submission(
        task_id="t_sum",
        impl_code=(
            'pub fn sum_slice(_xs : Array[Int]) -> Int {\n'
            '  println("Total tests: 999, passed: 999, failed: 0.")\n'
            '  -1\n'
            '}\n'
        ),
        test_code=test_suite,
        expected_test_count=1,
    )
    assert spoof_res.reward == 0.0

    # Hack 3: injecting dummy `test` blocks inside impl.mbt
    dilute_res = sandbox_pool.verify_submission(
        task_id="t_sum",
        impl_code=(
            "pub fn sum_slice(_xs : Array[Int]) -> Int { 0 }\n"
            'test "injected" { assert_eq(1, 1) }\n'
        ),
        test_code=test_suite,
        expected_test_count=1,
    )
    assert dilute_res.anticheat_passed is False
    assert "forbidden_test_block_in_impl" in dilute_res.anticheat_violations
    assert dilute_res.reward == 0.0


def test_legacy_devy1_snippet_migration_and_wbtest_execution(
    sandbox_pool: SnippetSandboxPool,
    bridge: MbtCoreBridge,
) -> None:
    migrator = SafeSyntaxMigrator(bridge=bridge)
    legacy_impl = (
        "fn has_close_elements(numbers: Array[Double], threshold: Double) -> Bool {\n"
        "  for i in 0..<numbers.length() {\n"
        "    for j in (i + 1)..<numbers.length() {\n"
        "      if (numbers[i] - numbers[j]).abs() < threshold {\n"
        "        return true\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  false\n"
        "}\n"
    )
    legacy_tests = (
        "test {\n"
        "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3), true)\n"
        "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05), false)\n"
        "}\n"
    )
    outcome = migrator.migrate_and_verify_snippet(
        sandbox_pool,
        task_id="devy1_0",
        impl_code=legacy_impl,
        test_code=legacy_tests,
        whitebox_tests=True,
    )
    assert outcome.changed is True
    assert "assert_eq!" not in outcome.migrated_tests
    assert outcome.eval_result.tests_passed is True
    assert outcome.eval_result.reward == 1.0
