"""Unified CLI entrypoint (`mbcorpus`) for moonbit-corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from mbcorpus.io_utils import read_text_bom_safe
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.win_job import run_bounded_subprocess


def _cmd_doctor(_args: argparse.Namespace) -> int:
    moon_bin, moonrun_bin = find_moon_binaries()
    ver = run_bounded_subprocess([str(moon_bin), "version", "--all"], timeout_sec=10.0)
    bridge = MbtCoreBridge()
    wasm_path = bridge.ensure_built()
    report = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "moon_bin": str(moon_bin),
        "moonrun_bin": str(moonrun_bin),
        "moon_version": ver.stdout.strip(),
        "mbt_core_wasm": str(wasm_path),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_analyze_file(args: argparse.Namespace) -> int:
    target = Path(args.path).resolve()
    bridge = MbtCoreBridge()
    res = bridge.analyze_source(target.name, read_text_bom_safe(target))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect_module(args: argparse.Namespace) -> int:
    runner = ModuleWorkspaceRunner()
    res = runner.check_module(Path(args.dir), deny_warn=not args.allow_warn, frozen=not args.unfrozen)
    payload = {
        "module_dir": str(res.module_dir),
        "quarantined": res.quarantined,
        "quarantine_reasons": res.quarantine_reasons,
        "passed": res.passed,
        "target_used": res.target_used,
        "returncode": res.returncode,
        "timed_out": res.timed_out,
        "module_report": res.module_report,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if res.passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mbcorpus", description="MoonBit 1.0 LLM training corpus pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Verify MoonBit toolchain, Python environment, and mbt_core Wasm build")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ana = sub.add_parser("analyze-file", help="Analyze a .mbt file via MoonBit 1.0 semantic core")
    p_ana.add_argument("path", help="Path to .mbt source file")
    p_ana.set_defaults(func=_cmd_analyze_file)

    p_mod = sub.add_parser("inspect-module", help="Security-scan and check a MoonBit module directory")
    p_mod.add_argument("dir", help="Path to MoonBit module root")
    p_mod.add_argument("--allow-warn", action="store_true", help="Do not pass --deny-warn")
    p_mod.add_argument("--unfrozen", action="store_true", help="Allow moon check without --frozen")
    p_mod.set_defaults(func=_cmd_inspect_module)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
