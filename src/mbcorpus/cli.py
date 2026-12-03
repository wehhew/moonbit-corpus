"""Unified CLI entrypoint (`mbcorpus`) for moonbit-corpus."""

from __future__ import annotations

import argparse
import importlib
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


def _cmd_audit_corpus(args: argparse.Namespace) -> int:
    try:
        audit_mod = importlib.import_module("mbcorpus.quality.audit_report")
    except ModuleNotFoundError as exc:
        msg = {
            "ok": False,
            "error": f"Stage 6 quality audit module unavailable ({exc}). Ensure mbcorpus.quality.audit_report is installed.",
        }
        print(json.dumps(msg, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    parquet_dir = Path(args.parquet_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    proxy_report_path = Path(args.proxy_report).resolve() if getattr(args, "proxy_report", "") else None
    report = audit_mod.audit_corpus_directory(
        parquet_dir=parquet_dir,
        output_dir=output_dir,
        seed=int(args.seed),
        proxy_report_path=proxy_report_path,
    )
    if hasattr(report, "passed_static_gates"):
        passed = bool(report.passed_static_gates)
    elif isinstance(report, dict) and "passed_static_gates" in report:
        passed = bool(report["passed_static_gates"])
    elif isinstance(report, dict) and "passed" in report:
        passed = bool(report["passed"])
    else:
        raise TypeError(
            f"audit_corpus_directory returned unexpected object without passed_static_gates: {type(report)!r}"
        )

    payload = (
        report.to_dict()
        if hasattr(report, "to_dict") and callable(report.to_dict)
        else (report if isinstance(report, dict) else {"passed_static_gates": passed, "output_dir": str(output_dir)})
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if passed else 1


def _cmd_export_hf(args: argparse.Namespace) -> int:
    try:
        export_mod = importlib.import_module("mbcorpus.export.hf_exporter")
    except ModuleNotFoundError as exc:
        msg = {
            "ok": False,
            "error": f"Stage 6 HF exporter module unavailable ({exc}). Ensure mbcorpus.export.hf_exporter is installed.",
        }
        print(json.dumps(msg, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    staging_dir = Path(args.staging_dir).resolve()
    parquet_dir = Path(args.parquet_dir).resolve() if getattr(args, "parquet_dir", "") else None
    proxy_report_path = Path(args.proxy_report).resolve() if getattr(args, "proxy_report", "") else None
    private = not bool(args.public)
    clean_repo_id = str(args.repo_id or "").strip()
    if not args.dry_run and not clean_repo_id:
        print(
            json.dumps(
                {"ok": False, "error": "--repo-id is required when publishing without --dry-run"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    result = export_mod.export_and_publish_hf_dataset(
        staging_dir=staging_dir,
        parquet_dir=parquet_dir,
        repo_id=clean_repo_id or None,
        private=private,
        dry_run=bool(args.dry_run),
        proxy_report_path=proxy_report_path,
    )
    payload = (
        result.to_dict()
        if hasattr(result, "to_dict") and callable(result.to_dict)
        else dict(result)
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if bool(payload.get("ok", False)) else 1


def _cmd_proxy_eval(args: argparse.Namespace) -> int:
    from mbcorpus.export.proxy_eval import (
        HfPeftTrlProxyRunner,
        ProxyTrainingConfig,
        run_demo_sandbox_ablation,
    )
    from mbcorpus.io_utils import read_jsonl

    out_dir = Path(args.output_dir).resolve()
    if args.demo_sandbox:
        verdict = run_demo_sandbox_ablation(out_dir)
    else:
        replay_texts: list[str] = []
        if getattr(args, "replay_jsonl", ""):
            for row in read_jsonl(Path(args.replay_jsonl).resolve()):
                if row.get("text"):
                    replay_texts.append(str(row["text"]))

        holdout_cfg = (
            Path(args.holdout_config).resolve()
            if getattr(args, "holdout_config", "")
            else None
        )
        cfg = ProxyTrainingConfig(
            base_model=args.base_model,
            cpt_max_steps=args.cpt_max_steps,
            sft_max_steps=args.sft_max_steps,
            rlvr_max_steps=args.rlvr_max_steps,
            replay_ratio=float(args.replay_ratio),
            fim_rate=float(args.fim_rate),
            bf16=not bool(args.no_bf16),
            fp16=not bool(getattr(args, "no_fp16", False)),
            gradient_checkpointing=bool(getattr(args, "gradient_checkpointing", False)),
            max_eval_tasks=getattr(args, "max_eval_tasks", None),
            seed=args.seed,
        )
        runner = HfPeftTrlProxyRunner(config=cfg)
        verdict = runner.run(
            staging_dir=Path(args.staging_dir),
            output_dir=out_dir,
            holdout_config_path=holdout_cfg,
            replay_texts=replay_texts,
        )

    payload = {
        "passed": verdict.passed,
        "passed_all_gates": verdict.passed,
        "final_stage": verdict.final_stage,
        "net_compile_at_1_gain": verdict.net_compile_at_1_gain,
        "net_pass_at_1_gain": verdict.net_pass_at_1_gain,
        "contamination_anomaly_detected": verdict.contamination_anomaly_detected,
        "markdown_report": str(out_dir / "proxy_ablation_table.md"),
        "json_report": str(out_dir / "proxy_ablation_report.json"),
        "failure_reasons": list(verdict.failure_reasons),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if verdict.passed else 1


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

    p_aud = sub.add_parser(
        "audit-corpus",
        help="Validate a 4-config Parquet corpus directory and emit quality_report.json + spot_check_samples.md",
    )
    p_aud.add_argument(
        "--parquet-dir",
        "--staging-dir",
        dest="parquet_dir",
        default="data/parquet",
        help="Directory containing 4-config Parquet splits",
    )
    p_aud.add_argument(
        "--output-dir",
        default="data/reports",
        help="Directory to write quality_report.json and spot_check_samples.md",
    )
    p_aud.add_argument(
        "--proxy-report",
        default="",
        help="Optional path to proxy_ablation_report.json for Layer 5 evaluation",
    )
    p_aud.add_argument(
        "--seed",
        type=int,
        default=20261202,
        help="Deterministic spot-check sampling seed (default: 20261202)",
    )
    p_aud.set_defaults(func=_cmd_audit_corpus)

    p_exp = sub.add_parser(
        "export-hf",
        help="Stage and optionally publish the 4-config Parquet dataset to Hugging Face Hub (private by default)",
    )
    p_exp.add_argument(
        "--staging-dir",
        default="data/hf_staging",
        help="Local staging directory containing Parquet shards, notices, and dataset card",
    )
    p_exp.add_argument(
        "--parquet-dir",
        default="",
        help="Optional raw 4-config Parquet directory to stage into --staging-dir before verification/upload",
    )
    p_exp.add_argument(
        "--proxy-report",
        default="",
        help="Optional path to proxy_ablation_report.json to embed in Layer 5 quality_report.json",
    )
    p_exp.add_argument(
        "--repo-id",
        default="",
        help="Target Hugging Face dataset repository ID (e.g. org/moonbit-corpus)",
    )
    p_exp.add_argument(
        "--public",
        action="store_true",
        help="Publish repository as public (defaults to private when omitted)",
    )
    p_exp.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage and validate all artifacts locally without uploading to Hugging Face Hub",
    )
    p_exp.set_defaults(func=_cmd_export_hf)

    p_prx = sub.add_parser(
        "proxy-eval",
        help="Run Layer 5 1.5B small-model proxy ablation (or --demo-sandbox verification)",
    )
    p_prx.add_argument(
        "--staging-dir",
        default="data/parquet",
        help="Directory containing 4-config Parquet splits",
    )
    p_prx.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-Coder-1.5B",
        help="Base causal LM checkpoint for proxy ablation",
    )
    p_prx.add_argument(
        "--output-dir",
        default="data/reports/proxy_eval",
        help="Directory to write proxy_ablation_table.md and proxy_ablation_report.json",
    )
    p_prx.add_argument("--holdout-config", default="", help="Optional path to holdout_benchmarks.yaml")
    p_prx.add_argument("--replay-jsonl", default="", help="Optional JSONL with 'text' replay documents")
    p_prx.add_argument("--replay-ratio", type=float, default=0.20, help="General-code replay mix ratio")
    p_prx.add_argument("--fim-rate", type=float, default=0.50, help="FIM span formatting probability")
    p_prx.add_argument("--no-bf16", action="store_true", help="Disable BF16 mixed precision")
    p_prx.add_argument("--no-fp16", action="store_true", help="Disable FP16 fallback on non-BF16 GPUs (e.g. Colab T4)")
    p_prx.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing to save GPU VRAM")
    p_prx.add_argument("--max-eval-tasks", type=int, default=None, help="Optional stratified holdout task cap for fast pilot evals")
    p_prx.add_argument("--cpt-max-steps", type=int, default=200, help="LoRA CPT steps")
    p_prx.add_argument("--sft-max-steps", type=int, default=200, help="LoRA SFT steps")
    p_prx.add_argument("--rlvr-max-steps", type=int, default=60, help="TRL GRPO steps")
    p_prx.add_argument("--seed", type=int, default=42, help="Random seed")
    p_prx.add_argument(
        "--demo-sandbox",
        action="store_true",
        help="Run deterministic 4-stage completions through the live MoonBit 1.0 Wasm sandbox",
    )
    p_prx.set_defaults(func=_cmd_proxy_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
