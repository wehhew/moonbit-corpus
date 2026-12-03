#!/usr/bin/env python3
"""Turnkey CLI runner for Layer 5 Small-Model Proxy Validation (`Qwen/Qwen2.5-Coder-1.5B`).

Supports two execution modes:
  1. Linux / GCP GPU mode (L4 / A100): loads `cpt_permissive`, `sft_permissive`, and
     `rl_verifiable` Parquet shards from `--staging-dir`, executes LoRA CPT -> LoRA SFT ->
     TRL `GRPOTrainer` RLVR, evaluates every checkpoint on locked MoonBit 1.0 holdouts via
     `SnippetSandboxPool`, and writes `proxy_ablation_table.md` + `proxy_ablation_report.json`.
  2. Deterministic `--demo-sandbox` mode: runs 4-stage synthetic completions through the live
     `SnippetSandboxPool` (`moonc` 1.0 + zero-privilege Wasm `moonrun`) on any workstation to
     verify compiler/test gating and report generation without GPU dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mbcorpus.export.proxy_eval import (  # noqa: E402
    HfPeftTrlProxyRunner,
    ProxyTrainingConfig,
    run_demo_sandbox_ablation,
)
from mbcorpus.io_utils import read_jsonl  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_proxy_ablation.py",
        description="Run Stage 6 / Layer 5 1.5B Small-Model Proxy Ablation for moonbit-corpus",
    )
    parser.add_argument(
        "--staging-dir",
        default=str(_REPO_ROOT / "data" / "parquet"),
        help="Directory containing 4-config Parquet splits (cpt_permissive, sft_permissive, rl_verifiable)",
    )
    parser.add_argument(
        "--holdout-config",
        default=str(_REPO_ROOT / "configs" / "holdout_benchmarks.yaml"),
        help="Path to holdout_benchmarks.yaml",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-Coder-1.5B",
        help="Hugging Face causal LM checkpoint for proxy ablation",
    )
    parser.add_argument(
        "--output-dir",
        default=str(_REPO_ROOT / "data" / "reports" / "proxy_eval"),
        help="Directory to write proxy_ablation_table.md and proxy_ablation_report.json",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="PEFT LoRA rank r")
    parser.add_argument("--lora-alpha", type=int, default=32, help="PEFT LoRA alpha")
    parser.add_argument("--cpt-max-steps", type=int, default=200, help="LoRA CPT optimization steps")
    parser.add_argument("--sft-max-steps", type=int, default=200, help="LoRA SFT optimization steps")
    parser.add_argument("--rlvr-max-steps", type=int, default=60, help="TRL GRPO optimization steps")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Base LoRA learning rate")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--fim-rate", type=float, default=0.5, help="FIM formatting probability during CPT")
    parser.add_argument(
        "--replay-jsonl",
        default=None,
        help="Optional JSONL file of general-code replay documents (each with 'text' or 'code')",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=0.20,
        help="Target replay mixture fraction in [0.0, 1.0) during CPT",
    )
    parser.add_argument(
        "--no-bf16",
        action="store_true",
        help="Disable bf16 mixed precision even on bf16-capable CUDA GPUs",
    )
    parser.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable fp16 fallback on non-bf16 CUDA GPUs (such as Google Colab T4)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable activation gradient checkpointing for 16 GB GPUs (e.g. Colab T4)",
    )
    parser.add_argument(
        "--max-eval-tasks",
        type=int,
        default=None,
        help="Optional stratified holdout task cap for fast pilot smoke runs on Colab",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument(
        "--demo-sandbox",
        action="store_true",
        help="Run deterministic 4-stage synthetic completions through the live MoonBit 1.0 Wasm sandbox",
    )
    return parser


def _load_replay_texts(replay_jsonl: str | None) -> list[str]:
    if not replay_jsonl:
        return []
    rows = read_jsonl(Path(replay_jsonl))
    texts: list[str] = []
    for row in rows:
        for key in ("text", "code", "content"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(val)
                break
    return texts


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.output_dir).resolve()

    if args.demo_sandbox:
        verdict = run_demo_sandbox_ablation(out_dir)
    else:
        cfg = ProxyTrainingConfig(
            base_model=args.base_model,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            cpt_max_steps=args.cpt_max_steps,
            sft_max_steps=args.sft_max_steps,
            rlvr_max_steps=args.rlvr_max_steps,
            learning_rate=args.learning_rate,
            bf16=not args.no_bf16,
            fp16=not args.no_fp16,
            gradient_checkpointing=bool(args.gradient_checkpointing),
            max_eval_tasks=args.max_eval_tasks,
            max_seq_length=args.max_seq_length,
            fim_rate=args.fim_rate,
            replay_ratio=args.replay_ratio,
            seed=args.seed,
        )
        runner = HfPeftTrlProxyRunner(config=cfg)
        replay_texts = _load_replay_texts(args.replay_jsonl)
        verdict = runner.run(
            staging_dir=Path(args.staging_dir),
            output_dir=out_dir,
            holdout_config_path=Path(args.holdout_config),
            replay_texts=replay_texts,
        )

    md_path = out_dir / "proxy_ablation_table.md"
    json_path = out_dir / "proxy_ablation_report.json"
    summary = {
        "passed": verdict.passed,
        "final_stage": verdict.final_stage,
        "net_compile_at_1_gain": verdict.net_compile_at_1_gain,
        "net_pass_at_1_gain": verdict.net_pass_at_1_gain,
        "contamination_anomaly_detected": verdict.contamination_anomaly_detected,
        "markdown_report": str(md_path),
        "json_report": str(json_path),
        "failure_reasons": list(verdict.failure_reasons),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if verdict.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
