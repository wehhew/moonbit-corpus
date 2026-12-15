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
    parser.add_argument("--cpt-filter-tier", default=None, help="Optional quality_tier filter for Stage 2A main CPT (e.g. tier1_verified)")
    parser.add_argument("--cpt-anneal-steps", type=int, default=0, help="Stage 2B WSD CPT annealing steps on high-quality tier (0 = disabled)")
    parser.add_argument("--cpt-anneal-learning-rate", type=float, default=None, help="Starting LR for Stage 2B CPT annealing (defaults to --learning-rate)")
    parser.add_argument("--cpt-anneal-scheduler", default="linear", choices=["linear", "cosine"], help="LR decay schedule for Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-tier", default="tier1_verified", help="quality_tier filter for Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-include-docs", action="store_true", help="Include cpt_docs_cc_by_sa official docs in Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-replay-ratio", type=float, default=None, help="Optional replay_ratio override for Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-fim-rate", type=float, default=None, help="Optional FIM rate override for Stage 2B CPT annealing")
    parser.add_argument("--sft-max-steps", type=int, default=200, help="LoRA SFT optimization steps")
    parser.add_argument("--rlvr-max-steps", type=int, default=60, help="TRL GRPO optimization steps")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Base LoRA learning rate")
    parser.add_argument("--rlvr-learning-rate", type=float, default=5e-6, help="TRL GRPO learning rate")
    parser.add_argument("--per-device-train-batch-size", type=int, default=2, help="Per-device train micro-batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Maximum new tokens for holdout eval")
    parser.add_argument("--grpo-max-completion-length", type=int, default=None, help="Optional separate max completion length for GRPO RLVR")
    parser.add_argument("--grpo-num-generations", type=int, default=4, help="GRPO group size G")
    parser.add_argument("--grpo-load-in-4bit", action="store_true", help="Enable BF16 SFT -> 4-bit NF4 QLoRA GRPO -> BF16 eval handoff (incompatible with --use-vllm-grpo)")
    parser.add_argument("--grpo-optim", default=None, help="Optional GRPO optimizer (e.g. paged_adamw_8bit; auto-selected when --grpo-load-in-4bit is enabled)")
    parser.add_argument("--grpo-grad-accum", type=int, default=None, help="Explicit GRPO gradient_accumulation_steps")
    parser.add_argument("--grpo-loss-type", default="grpo", choices=["grpo", "cispo", "dr_grpo", "dapo", "bnpo"], help="TRL GRPO/CISPO loss objective (Colab production CISPO recommends trl>=1.18.0)")
    parser.add_argument("--grpo-beta", type=float, default=None, help="KL penalty beta for GRPO/CISPO (0.0 recommended for CISPO/DAPO)")
    parser.add_argument("--grpo-num-iterations", type=int, default=1, help="Policy optimization epochs per rollout batch (2 recommended for CISPO)")
    parser.add_argument("--grpo-epsilon", type=float, default=None, help="Lower clipping epsilon for GRPO/CISPO")
    parser.add_argument("--grpo-epsilon-high", type=float, default=None, help="Upper clipping epsilon (auto-set to 5.0 when --grpo-loss-type=cispo if omitted)")
    parser.add_argument("--grpo-scale-rewards", default=None, choices=["group", "batch", "none", "true", "false"], help="TRL reward scaling mode")
    parser.add_argument("--grpo-mask-truncated-completions", action="store_true", help="Mask truncated completions from RLVR policy loss")
    parser.add_argument("--grpo-cast-lm-head-to-fp32", action="store_true", help="Cast lm_head logits to fp32 during RLVR")
    parser.add_argument("--grpo-filter-zero-std-groups", action="store_true", help="Enable FilteredCISPOTrainer to mask dead zero-variance groups")
    parser.add_argument("--rl-pass-rate-manifest", default=None, help="Optional JSON/JSONL difficulty calibration manifest mapping task_id -> pass_rate")
    parser.add_argument("--rl-min-pass-rate", type=float, default=None, help="Minimum offline pass_rate to retain in rl_train (e.g. 0.125)")
    parser.add_argument("--rl-max-pass-rate", type=float, default=None, help="Maximum offline pass_rate to retain in rl_train (e.g. 0.875)")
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
        "--load-in-4bit",
        action="store_true",
        help="Enable 4-bit NF4 QLoRA loading (useful for 12B models on 40 GB GPUs)",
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
    parser.add_argument("--eval-batch-size", type=int, default=16, help="HF fallback evaluation batch size")
    parser.add_argument("--eval-num-samples", type=int, default=1, help="Number of completions per task for holdout evaluation (pass@1 / pass@n)")
    parser.add_argument("--eval-temperature", type=float, default=0.0, help="Sampling temperature for holdout evaluation (0.0 for greedy)")
    parser.add_argument("--no-vllm-eval", action="store_true", help="Disable isolated vLLM batch eval")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.75, help="vLLM GPU memory fraction")
    parser.add_argument("--vllm-enforce-eager", action="store_true", help="Pass --enforce-eager to vLLM worker")
    parser.add_argument("--use-vllm-grpo", action="store_true", help="Enable TRL GRPOConfig(use_vllm=True)")
    parser.add_argument("--grpo-vllm-mode", default="colocate", help="TRL GRPO vLLM mode")
    parser.add_argument("--grpo-vllm-gpu-memory-utilization", type=float, default=0.35, help="GRPO colocated vLLM memory fraction")
    parser.add_argument("--skip-cpt", action="store_true", help="Skip Stage 2 CPT cleanly for SFT-only ablation")
    parser.add_argument("--baseline-use-chat-template", action="store_true", help="Evaluate baseline with chat template and chat-aligned val_ppl")
    parser.add_argument("--merge-cpt-before-sft", action="store_true", help="Merge CPT LoRA into BF16 base before SFT")
    parser.add_argument("--merged-cache-dir", default=None, help="Optional fast local disk directory for large BF16 merged checkpoints (cpt_merged, sft_merged)")
    parser.add_argument("--merge-lora-scale", type=float, default=1.0, help="WiSE-FT LoRA delta scaling multiplier applied before merge_and_unload (default: 1.0)")
    parser.add_argument("--disable-liger", action="store_true", help="Force-disable Liger fused kernels (auto-disabled for qwen3_5, qwen3_5_moe, gemma4, and ForConditionalGeneration models)")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None, help="Explicitly set enable_thinking in chat templates / eval / RLVR (omit by default for backward compatibility)")
    parser.add_argument("--sft-replay-jsonl", default=None, help="Optional ChatML JSONL of general/self-distilled SFT replay examples (preserves <think> blocks)")
    parser.add_argument("--sft-replay-ratio", type=float, default=0.0, help="Target general/self-distilled replay fraction in [0.0, 1.0) during Stage 3 SFT")
    parser.add_argument("--save-steps", type=int, default=0, help="Default step checkpoint interval across stages (0 = disable)")
    parser.add_argument("--cpt-save-steps", type=int, default=None, help="Optional CPT step checkpoint interval override (e.g. 100)")
    parser.add_argument("--sft-save-steps", type=int, default=None, help="Optional SFT step checkpoint interval override (e.g. 50)")
    parser.add_argument("--rlvr-save-steps", type=int, default=None, help="Optional GRPO RLVR step checkpoint interval override (e.g. 20)")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Maximum retained step checkpoints per stage")
    parser.add_argument(
        "--mooncakes-cache-dir",
        default=None,
        help="Optional offline read-only .mooncakes cache dir or offline_mooncakes_bundle.tar.gz for RLVR",
    )
    parser.add_argument("--no-pack-cpt", action="store_true", help="Disable token-level CPT packing/windowing")
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached stage checkpoints and metrics")
    parser.add_argument("--skip-post-train-decontam", action="store_true", help="Skip redundant post-train full corpus decontam scan")
    parser.add_argument("--sandbox-pool-size", type=int, default=0, help="Parallel MoonBit Wasm sandbox pool workers (0 = auto)")
    parser.add_argument("--baseline-only", action="store_true", help="Evaluate ONLY the untouched base model on holdouts and rl_val")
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
            cpt_filter_tier=args.cpt_filter_tier,
            cpt_anneal_steps=args.cpt_anneal_steps,
            cpt_anneal_learning_rate=args.cpt_anneal_learning_rate,
            cpt_anneal_scheduler=args.cpt_anneal_scheduler,
            cpt_anneal_tier=args.cpt_anneal_tier,
            cpt_anneal_include_docs=bool(args.cpt_anneal_include_docs),
            cpt_anneal_replay_ratio=args.cpt_anneal_replay_ratio,
            cpt_anneal_fim_rate=args.cpt_anneal_fim_rate,
            sft_max_steps=args.sft_max_steps,
            rlvr_max_steps=args.rlvr_max_steps,
            learning_rate=args.learning_rate,
            rlvr_learning_rate=args.rlvr_learning_rate,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            bf16=not args.no_bf16,
            fp16=not args.no_fp16,
            load_in_4bit=bool(args.load_in_4bit),
            grpo_load_in_4bit=bool(args.grpo_load_in_4bit),
            grpo_optim=args.grpo_optim,
            grpo_grad_accum=args.grpo_grad_accum,
            grpo_loss_type=args.grpo_loss_type,
            grpo_beta=args.grpo_beta,
            grpo_num_iterations=args.grpo_num_iterations,
            grpo_epsilon=args.grpo_epsilon,
            grpo_epsilon_high=args.grpo_epsilon_high,
            grpo_scale_rewards=args.grpo_scale_rewards,
            grpo_mask_truncated_completions=bool(args.grpo_mask_truncated_completions),
            grpo_cast_lm_head_to_fp32=bool(args.grpo_cast_lm_head_to_fp32),
            grpo_filter_zero_std_groups=bool(args.grpo_filter_zero_std_groups),
            rl_pass_rate_manifest=Path(args.rl_pass_rate_manifest) if args.rl_pass_rate_manifest else None,
            rl_min_pass_rate=args.rl_min_pass_rate,
            rl_max_pass_rate=args.rl_max_pass_rate,
            gradient_checkpointing=bool(args.gradient_checkpointing),
            max_eval_tasks=args.max_eval_tasks,
            eval_batch_size=args.eval_batch_size,
            eval_num_samples=args.eval_num_samples,
            eval_temperature=args.eval_temperature,
            use_vllm_eval=not bool(args.no_vllm_eval),
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            vllm_enforce_eager=bool(args.vllm_enforce_eager),
            use_vllm_grpo=bool(args.use_vllm_grpo),
            grpo_vllm_mode=args.grpo_vllm_mode,
            grpo_vllm_gpu_memory_utilization=args.grpo_vllm_gpu_memory_utilization,
            max_seq_length=args.max_seq_length,
            max_new_tokens=args.max_new_tokens,
            grpo_max_completion_length=args.grpo_max_completion_length,
            fim_rate=args.fim_rate,
            pack_cpt_sequences=not bool(args.no_pack_cpt),
            replay_ratio=args.replay_ratio,
            grpo_num_generations=args.grpo_num_generations,
            skip_cpt=bool(args.skip_cpt),
            baseline_use_chat_template=bool(args.baseline_use_chat_template),
            merge_cpt_before_sft=bool(args.merge_cpt_before_sft),
            merged_cache_dir=Path(args.merged_cache_dir) if args.merged_cache_dir else None,
            merge_lora_scale=args.merge_lora_scale,
            disable_liger=bool(args.disable_liger),
            enable_thinking=args.enable_thinking,
            sft_replay_jsonl=Path(args.sft_replay_jsonl) if args.sft_replay_jsonl else None,
            sft_replay_ratio=args.sft_replay_ratio,
            save_steps=args.save_steps,
            cpt_save_steps=args.cpt_save_steps,
            sft_save_steps=args.sft_save_steps,
            rlvr_save_steps=args.rlvr_save_steps,
            save_total_limit=args.save_total_limit,
            resume=not bool(args.no_resume),
            skip_post_train_decontam=bool(args.skip_post_train_decontam),
            sandbox_pool_size=args.sandbox_pool_size,
            mooncakes_cache_dir=Path(args.mooncakes_cache_dir) if args.mooncakes_cache_dir else None,
            seed=args.seed,
        )
        runner = HfPeftTrlProxyRunner(config=cfg)
        if args.baseline_only:
            metrics = runner.run_baseline(
                staging_dir=Path(args.staging_dir),
                output_dir=out_dir,
                holdout_config_path=Path(args.holdout_config),
            )
            summary = {
                "mode": "baseline_only",
                "base_model": args.base_model,
                "metrics": metrics.to_dict(),
                "markdown_report": str(out_dir / "baseline_table.md"),
                "json_report": str(out_dir / "baseline_report.json"),
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0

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
