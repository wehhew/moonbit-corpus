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
            lora_r=int(getattr(args, "lora_r", 16)),
            lora_alpha=int(getattr(args, "lora_alpha", 32)),
            cpt_max_steps=args.cpt_max_steps,
            sft_max_steps=args.sft_max_steps,
            rlvr_max_steps=args.rlvr_max_steps,
            learning_rate=float(getattr(args, "learning_rate", 2e-4)),
            rlvr_learning_rate=float(getattr(args, "rlvr_learning_rate", 5e-6)),
            per_device_train_batch_size=int(getattr(args, "per_device_train_batch_size", 2)),
            gradient_accumulation_steps=int(getattr(args, "gradient_accumulation_steps", 4)),
            replay_ratio=float(args.replay_ratio),
            fim_rate=float(args.fim_rate),
            bf16=not bool(args.no_bf16),
            fp16=not bool(getattr(args, "no_fp16", False)),
            load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
            gradient_checkpointing=bool(getattr(args, "gradient_checkpointing", False)),
            max_eval_tasks=getattr(args, "max_eval_tasks", None),
            eval_batch_size=int(getattr(args, "eval_batch_size", 16)),
            use_vllm_eval=not bool(getattr(args, "no_vllm_eval", False)),
            vllm_gpu_memory_utilization=float(getattr(args, "vllm_gpu_memory_utilization", 0.75)),
            vllm_enforce_eager=bool(getattr(args, "vllm_enforce_eager", False)),
            use_vllm_grpo=bool(getattr(args, "use_vllm_grpo", False)),
            grpo_vllm_mode=str(getattr(args, "grpo_vllm_mode", "colocate")),
            grpo_vllm_gpu_memory_utilization=float(
                getattr(args, "grpo_vllm_gpu_memory_utilization", 0.35)
            ),
            max_seq_length=int(getattr(args, "max_seq_length", 2048)),
            max_new_tokens=int(getattr(args, "max_new_tokens", 512)),
            grpo_max_completion_length=getattr(args, "grpo_max_completion_length", None),
            pack_cpt_sequences=not bool(getattr(args, "no_pack_cpt", False)),
            grpo_num_generations=int(getattr(args, "grpo_num_generations", 4)),
            resume=not bool(getattr(args, "no_resume", False)),
            skip_post_train_decontam=bool(getattr(args, "skip_post_train_decontam", False)),
            sandbox_pool_size=int(getattr(args, "sandbox_pool_size", 0)),
            seed=args.seed,
        )
        runner = HfPeftTrlProxyRunner(config=cfg)
        if bool(getattr(args, "baseline_only", False)):
            metrics = runner.run_baseline(
                staging_dir=Path(args.staging_dir),
                output_dir=out_dir,
                holdout_config_path=holdout_cfg,
            )
            payload = {
                "mode": "baseline_only",
                "base_model": args.base_model,
                "metrics": metrics.to_dict(),
                "markdown_report": str(out_dir / "baseline_table.md"),
                "json_report": str(out_dir / "baseline_report.json"),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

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


def _cmd_build_dedup_index(args: argparse.Namespace) -> int:
    from mbcorpus.quality.precheck import build_precheck_index

    parquet_dir = Path(args.parquet_dir).resolve() if getattr(args, "parquet_dir", "") else None
    manifests_dir = Path(args.manifests_dir).resolve() if getattr(args, "manifests_dir", "") else None
    raw_dirs = [Path(p).resolve() for p in (getattr(args, "raw_dir", None) or []) if str(p).strip()]
    sources_yaml = Path(args.sources_yaml).resolve() if getattr(args, "sources_yaml", "") else None
    holdout_yaml = Path(args.holdout_yaml).resolve() if getattr(args, "holdout_yaml", "") else None
    output_path = Path(args.output).resolve()

    idx = build_precheck_index(
        parquet_dir=parquet_dir,
        manifests_dir=manifests_dir,
        raw_dirs=raw_dirs,
        sources_yaml=sources_yaml,
        holdout_yaml=holdout_yaml,
    )
    saved = idx.save(output_path)
    payload = {
        "ok": True,
        "output": str(saved),
        "size_bytes": saved.stat().st_size,
        "stats": idx.stats,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_precheck_incoming(args: argparse.Namespace) -> int:
    from mbcorpus.quality.precheck import (
        PrecheckIndex,
        precheck_incoming_bundle,
        precheck_sources_yaml,
        render_precheck_markdown,
    )

    index = PrecheckIndex.load(Path(args.index).resolve())
    results = []
    if getattr(args, "sources_yaml", ""):
        results.extend(
            precheck_sources_yaml(
                Path(args.sources_yaml).resolve(),
                index,
                licenses_yaml=Path(args.licenses_yaml).resolve() if getattr(args, "licenses_yaml", "") else None,
            )
        )
    if getattr(args, "incoming_dir", ""):
        results.extend(
            precheck_incoming_bundle(
                Path(args.incoming_dir).resolve(),
                index,
                fork_ratio_threshold=float(args.fork_threshold),
            )
        )

    accepted = [r for r in results if r.status in ("accept", "accept_partial")]
    rejected = [r for r in results if r.status == "reject"]
    payload = {
        "total_candidates": len(results),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "index_stats": index.stats,
        "results": [r.to_dict() for r in results],
    }

    if getattr(args, "output_dir", ""):
        out_dir = Path(args.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "precheck_report.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (out_dir / "precheck_summary.md").write_text(
            render_precheck_markdown(results, index.stats),
            encoding="utf-8",
            newline="\n",
        )
        payload["report_json"] = str(out_dir / "precheck_report.json")
        payload["summary_md"] = str(out_dir / "precheck_summary.md")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.fail_on_reject and rejected:
        return 1
    return 0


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
        help="Run Layer 5 1.5B-12B proxy ablation, --baseline-only eval, or --demo-sandbox verification",
    )
    p_prx.add_argument(
        "--staging-dir",
        default="data/parquet",
        help="Directory containing 4-config Parquet splits",
    )
    p_prx.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-Coder-1.5B",
        help="Base causal LM checkpoint for ablation or baseline evaluation",
    )
    p_prx.add_argument(
        "--output-dir",
        default="data/reports/proxy_eval",
        help="Directory to write proxy_ablation_table.md / baseline_table.md and JSON reports",
    )
    p_prx.add_argument("--holdout-config", default="", help="Optional path to holdout_benchmarks.yaml")
    p_prx.add_argument("--replay-jsonl", default="", help="Optional JSONL with 'text' replay documents")
    p_prx.add_argument("--replay-ratio", type=float, default=0.20, help="General-code replay mix ratio")
    p_prx.add_argument("--fim-rate", type=float, default=0.50, help="FIM span formatting probability")
    p_prx.add_argument("--lora-r", type=int, default=16, help="PEFT LoRA rank r")
    p_prx.add_argument("--lora-alpha", type=int, default=32, help="PEFT LoRA alpha")
    p_prx.add_argument("--learning-rate", type=float, default=2e-4, help="Base LoRA learning rate")
    p_prx.add_argument("--rlvr-learning-rate", type=float, default=5e-6, help="GRPO learning rate")
    p_prx.add_argument("--per-device-train-batch-size", type=int, default=2, help="Per-device train micro-batch size")
    p_prx.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps")
    p_prx.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length for packing/SFT/eval")
    p_prx.add_argument("--max-new-tokens", type=int, default=512, help="Max generated tokens for holdout eval")
    p_prx.add_argument("--grpo-max-completion-length", type=int, default=None, help="Optional separate max completion length for GRPO RLVR (defaults to --max-new-tokens)")
    p_prx.add_argument("--grpo-num-generations", type=int, default=4, help="GRPO group size G")
    p_prx.add_argument("--no-bf16", action="store_true", help="Disable BF16 mixed precision")
    p_prx.add_argument("--no-fp16", action="store_true", help="Disable FP16 fallback on non-BF16 GPUs (e.g. Colab T4)")
    p_prx.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA loading (e.g. 12B on 40GB)")
    p_prx.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing to save GPU VRAM")
    p_prx.add_argument("--max-eval-tasks", type=int, default=None, help="Optional stratified holdout task cap for fast pilot evals")
    p_prx.add_argument("--eval-batch-size", type=int, default=16, help="Batch size for HF fallback greedy evaluation")
    p_prx.add_argument("--no-vllm-eval", action="store_true", help="Disable isolated vLLM batch eval and force HF batched generate")
    p_prx.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.75, help="GPU memory fraction for vLLM eval worker")
    p_prx.add_argument("--vllm-enforce-eager", action="store_true", help="Pass --enforce-eager to vLLM eval worker")
    p_prx.add_argument("--use-vllm-grpo", action="store_true", help="Enable TRL GRPOConfig(use_vllm=True) when supported")
    p_prx.add_argument("--grpo-vllm-mode", default="colocate", help="TRL GRPO vLLM mode ('colocate' or 'server')")
    p_prx.add_argument("--grpo-vllm-gpu-memory-utilization", type=float, default=0.35, help="GPU memory fraction for colocated GRPO vLLM")
    p_prx.add_argument("--no-pack-cpt", action="store_true", help="Disable token-level CPT packing/windowing")
    p_prx.add_argument("--no-resume", action="store_true", help="Ignore cached stage checkpoints/metrics and run from scratch")
    p_prx.add_argument("--skip-post-train-decontam", action="store_true", help="Skip post-train full corpus decontam rescan when Stage 6 QA already passed")
    p_prx.add_argument("--sandbox-pool-size", type=int, default=0, help="Parallel MoonBit Wasm sandbox worker count (0 = auto)")
    p_prx.add_argument("--baseline-only", action="store_true", help="Evaluate ONLY the untouched base model on holdouts and rl_val")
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

    p_bidx = sub.add_parser(
        "build-dedup-index",
        help="Build a zero-source-text read-only fingerprint index (URLs, SHA-256, MinHash, RL clusters) for pre-ingest dedup",
    )
    p_bidx.add_argument("--parquet-dir", default="", help="Existing 4-config Parquet directory (e.g. data/full_scale/parquet)")
    p_bidx.add_argument("--manifests-dir", default="", help="Existing Stage-1 manifests directory (e.g. data/full_scale/manifests)")
    p_bidx.add_argument("--raw-dir", action="append", default=[], help="Optional raw unpacked repos directory (repeatable)")
    p_bidx.add_argument("--sources-yaml", default="", help="Path to configs/sources.yaml (defaults to repo config)")
    p_bidx.add_argument("--holdout-yaml", default="", help="Path to configs/holdout_benchmarks.yaml (defaults to repo config)")
    p_bidx.add_argument("--output", required=True, help="Output index file path (.json or .json.gz)")
    p_bidx.set_defaults(func=_cmd_build_dedup_index)

    p_pre = sub.add_parser(
        "precheck-incoming",
        help="Run 4-layer pre-cleaning dedup & RL-isolation check on community YAML manifests or local drop-in source bundles",
    )
    p_pre.add_argument("--index", required=True, help="Path to fingerprint index built by build-dedup-index (.json or .json.gz)")
    p_pre.add_argument("--sources-yaml", default="", help="Community sources YAML manifest to validate (e.g. configs/community_sources.yaml)")
    p_pre.add_argument("--incoming-dir", default="", help="Local drop-in bundle directory containing <owner>__<repo>/ folders")
    p_pre.add_argument("--licenses-yaml", default="", help="Optional path to configs/licenses.yaml")
    p_pre.add_argument("--fork-threshold", type=float, default=0.80, help="Duplicate file ratio threshold to reject whole Fork repo (default: 0.80)")
    p_pre.add_argument("--output-dir", default="", help="Optional directory to write precheck_report.json and precheck_summary.md")
    p_pre.add_argument("--fail-on-reject", action="store_true", help="Exit with code 1 if any candidate is rejected (for CI gates)")
    p_pre.set_defaults(func=_cmd_precheck_incoming)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
