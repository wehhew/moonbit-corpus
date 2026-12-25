#!/usr/bin/env python3
"""Turnkey Google Colab A100 orchestrator for 7B/8B/12B MoonBit 1.0 corpus validation.

Supports three modes across multiple base models (default: `ByteDance-Seed/Seed-Coder-8B-Base`
and `Qwen/Qwen2.5-Coder-7B`, plus optional `google/gemma-4-12B`):
  - `smoke`: verify GPU, MoonBit 1.0 toolchain, `mbt_core`, `vllm`, `trl`, download the private
    `wehhew/moonbit-corpus` Parquet splits, and run a 12-task vLLM + Wasm sandbox smoke check.
  - `baseline`: measure exact pre-training Baseline scores across all 736 holdout tasks
    (`HumanEval` 154, `MBPP` 355, `McEval-Hard` 227) and `rl_val` perplexity for every model,
    writing per-model caches (reused automatically by `full --resume`) and `multi_model_baseline.md`.
  - `full`: execute full 4-stage `Baseline -> +CPT -> +SFT -> +RLVR` training & evaluation with
    windowed FIM, token-level CPT packing, isolated vLLM eval, and `multi_model_comparison.md`.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mbcorpus.export.proxy_eval import (  # noqa: E402
    HfPeftTrlProxyRunner,
    ProxyAblationVerdict,
    ProxyTrainingConfig,
    StageProxyMetrics,
    render_baseline_summary_markdown,
    render_multi_model_comparison_markdown,
)
from mbcorpus.io_utils import read_jsonl, read_text_bom_safe, sha256_file, write_text_lf_nobom  # noqa: E402
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries  # noqa: E402
from mbcorpus.toolchain.mooncakes_deps import (  # noqa: E402
    OFFLINE_BUNDLE_FILENAME,
    OFFLINE_MANIFEST_FILENAME,
)

DEFAULT_MODELS: tuple[str, ...] = (
    "ByteDance-Seed/Seed-Coder-8B-Base",
    "Qwen/Qwen2.5-Coder-7B",
)


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", model_id.strip()).strip("_")


def _is_hf_staging_cache_complete(target: Path) -> bool:
    """Return True iff `target` contains Parquet splits, `reports/quality_report.json`,
    `rl_verifiable/rl_manifest.json`, and any referenced offline `.mooncakes` bundle + manifest.
    """
    required_dirs = (
        target / "cpt_permissive",
        target / "sft_permissive",
        target / "rl_verifiable",
    )
    if not all(d.is_dir() and any(d.rglob("*.parquet")) for d in required_dirs):
        return False
    if not (target / "reports" / "quality_report.json").is_file():
        return False
    rl_manifest_p = target / "rl_verifiable" / "rl_manifest.json"
    if not rl_manifest_p.is_file():
        return False
    try:
        manifest_obj = json.loads(read_text_bom_safe(rl_manifest_p))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest_obj, dict):
        return False
    bundle_meta = manifest_obj.get("offline_mooncakes_bundle")
    if isinstance(bundle_meta, dict):
        bundle_name = str(bundle_meta.get("bundle_file") or OFFLINE_BUNDLE_FILENAME).strip()
        manifest_name = str(bundle_meta.get("manifest_file") or OFFLINE_MANIFEST_FILENAME).strip()
        bundle_p = target / "rl_verifiable" / bundle_name
        bundle_man_p = target / "rl_verifiable" / manifest_name
        if not bundle_p.is_file() or not bundle_man_p.is_file():
            return False
        expected_sha = str(bundle_meta.get("bundle_sha256") or "").strip().lower()
        if expected_sha and sha256_file(bundle_p).lower() != expected_sha:
            return False
    return True


def download_hf_corpus_staging(
    repo_id: str,
    staging_dir: Path,
    *,
    token: str | None = None,
) -> Path:
    """Download the 4-config Parquet splits, QA report, and offline `.mooncakes` RLVR bundle
    of `repo_id` into `staging_dir` if not already completely staged.
    """
    from huggingface_hub import snapshot_download

    target = Path(staging_dir).resolve()
    if _is_hf_staging_cache_complete(target):
        return target

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target),
        allow_patterns=[
            "cpt_permissive/*.parquet",
            "cpt_docs_cc_by_sa/*.parquet",
            "sft_permissive/*.parquet",
            "rl_verifiable/*.parquet",
            "rl_verifiable/rl_manifest.json",
            f"rl_verifiable/{OFFLINE_BUNDLE_FILENAME}",
            f"rl_verifiable/{OFFLINE_MANIFEST_FILENAME}",
            "reports/quality_report.json",
        ],
        token=token or os.environ.get("HF_TOKEN") or None,
    )
    return target


def collect_environment_report() -> dict[str, Any]:
    """Inspect GPU, MoonBit toolchain, mbt_core Wasm bridge, vLLM, transformers, peft, and trl."""
    report: dict[str, Any] = {
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "bf16_hardware_supported": False,
        "packages": {},
        "trl_grpo_supports_vllm": False,
        "moon_bin": None,
        "mbt_core_wasm": None,
    }

    for pkg in ("torch", "transformers", "peft", "trl", "datasets", "vllm", "bitsandbytes"):
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            report["packages"][pkg] = None
            continue
        try:
            mod = importlib.import_module(pkg)
            report["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            report["packages"][pkg] = f"import_error: {exc}"

    if report["packages"].get("torch"):
        import torch

        report["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            report["gpu_name"] = props.name
            report["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
            report["gpu_compute_capability"] = f"{cap[0]}.{cap[1]}"
            report["bf16_hardware_supported"] = bool(cap[0] >= 8 and torch.cuda.is_bf16_supported())

    if report["packages"].get("trl") and not str(report["packages"]["trl"]).startswith("import_error"):
        import trl

        sig = inspect.signature(trl.GRPOConfig.__init__).parameters
        report["trl_grpo_supports_vllm"] = "use_vllm" in sig

    moon_bin, moonrun_bin = find_moon_binaries()
    report["moon_bin"] = str(moon_bin)
    report["moonrun_bin"] = str(moonrun_bin)
    bridge = MbtCoreBridge(repo_root=_REPO_ROOT)
    report["mbt_core_wasm"] = str(bridge.ensure_built())
    return report


def _mirror_to_drive(src_dir: Path, drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    dst = Path(drive_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        src_dir,
        dst,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("cpt_merged", "sft_merged"),
    )


def _load_replay_texts(replay_jsonl: str | None) -> list[str]:
    if not replay_jsonl:
        return []
    rows = read_jsonl(Path(replay_jsonl).resolve())
    texts: list[str] = []
    for row in rows:
        for key in ("text", "code", "content"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(val)
                break
    return texts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_colab_7b8b_eval.py",
        description="Colab A100 orchestrator for 7B/8B/12B MoonBit 1.0 corpus validation",
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "baseline", "full"),
        default="baseline",
        help="Execution mode: smoke (12-task check), baseline (all 736 tasks), or full (4-stage)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="One or more Hugging Face model IDs to evaluate/train",
    )
    parser.add_argument(
        "--dataset-repo",
        default="wehhew/moonbit-corpus",
        help="Hugging Face dataset repository ID to download when --staging-dir is empty",
    )
    parser.add_argument(
        "--staging-dir",
        default="/content/moonbit_corpus_staging",
        help="Local fast-disk staging directory for the 4-config Parquet splits",
    )
    parser.add_argument(
        "--output-dir",
        default="/content/moonbit_7b8b_runs",
        help="Root output directory (per-model subdirs + combined Markdown/JSON summaries)",
    )
    parser.add_argument(
        "--drive-dir",
        default="",
        help="Optional Google Drive directory to mirror reports & checkpoints after each model",
    )
    parser.add_argument(
        "--holdout-config",
        default=str(_REPO_ROOT / "configs" / "holdout_benchmarks.yaml"),
        help="Path to holdout_benchmarks.yaml",
    )
    parser.add_argument("--max-eval-tasks", type=int, default=None, help="Override holdout task count (default: 12 for smoke, all 736 for baseline/full)")
    parser.add_argument("--max-seq-length", type=int, default=4096, help="Sequence length for CPT packing, SFT, and vLLM eval")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max generated tokens for holdout eval")
    parser.add_argument("--grpo-max-completion-length", type=int, default=1024, help="Max completion tokens for GRPO RLVR")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank r for 7B/8B training")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha for 7B/8B training")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="CPT LoRA learning rate (SFT uses 0.5x)")
    parser.add_argument("--rlvr-learning-rate", type=float, default=5e-6, help="GRPO learning rate")
    parser.add_argument("--per-device-train-batch-size", type=int, default=2, help="Per-device micro-batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--cpt-max-steps", type=int, default=800, help="CPT optimization steps (full mode)")
    parser.add_argument("--cpt-filter-tier", default=None, help="Optional quality_tier filter for Stage 2A main CPT (e.g. tier1_verified)")
    parser.add_argument("--cpt-anneal-steps", type=int, default=0, help="Stage 2B WSD CPT annealing steps on high-quality tier (0 = disabled)")
    parser.add_argument("--cpt-anneal-learning-rate", type=float, default=None, help="Starting LR for Stage 2B CPT annealing (defaults to --learning-rate)")
    parser.add_argument("--cpt-anneal-scheduler", default="linear", choices=["linear", "cosine"], help="LR decay schedule for Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-tier", default="tier1_verified", help="quality_tier filter for Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-include-docs", action="store_true", help="Include cpt_docs_cc_by_sa official docs in Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-replay-ratio", type=float, default=None, help="Optional replay_ratio override for Stage 2B CPT annealing")
    parser.add_argument("--cpt-anneal-fim-rate", type=float, default=None, help="Optional FIM rate override for Stage 2B CPT annealing")
    parser.add_argument("--sft-max-steps", type=int, default=400, help="SFT optimization steps (full mode)")
    parser.add_argument("--rlvr-max-steps", type=int, default=80, help="GRPO optimization steps (full mode)")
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
    parser.add_argument("--fim-rate", type=float, default=0.50, help="CPT FIM probability (auto-disabled if tokenizer lacks native FIM tokens)")
    parser.add_argument("--replay-jsonl", default=None, help="Optional JSONL file of general-code replay documents (each with 'text', 'code', or 'content')")
    parser.add_argument("--replay-ratio", type=float, default=0.20, help="Target replay mixture fraction in [0.0, 1.0) during CPT")
    parser.add_argument("--skip-cpt", action="store_true", help="Skip Stage 2 CPT cleanly for SFT-only ablation")
    parser.add_argument("--baseline-use-chat-template", action="store_true", help="Evaluate baseline with chat template and chat-aligned val_ppl")
    parser.add_argument("--merge-cpt-before-sft", action="store_true", help="Merge CPT LoRA into BF16 base before SFT")
    parser.add_argument("--merged-cache-dir", default=None, help="Optional fast local disk directory for large BF16 merged checkpoints (cpt_merged, sft_merged)")
    parser.add_argument("--merge-lora-scale", type=float, default=1.0, help="WiSE-FT LoRA delta scaling multiplier applied before merge_and_unload (default: 1.0)")
    parser.add_argument("--disable-liger", action="store_true", help="Force-disable Liger fused kernels (auto-disabled for qwen3_5, qwen3_5_moe, gemma4, and ForConditionalGeneration models)")
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None, help="Explicitly set enable_thinking in chat templates / eval / RLVR (omit by default for backward compatibility)")
    parser.add_argument("--sft-replay-jsonl", default=None, help="Optional ChatML JSONL of general/self-distilled SFT replay examples (preserves <think> blocks)")
    parser.add_argument("--sft-replay-ratio", type=float, default=0.0, help="Target general/self-distilled replay fraction in [0.0, 1.0) during Stage 3 SFT")
    parser.add_argument("--eval-batch-size", type=int, default=16, help="HF fallback eval batch size")
    parser.add_argument("--eval-num-samples", type=int, default=1, help="Number of completions per holdout task (pass@1 / pass@n)")
    parser.add_argument("--eval-temperature", type=float, default=0.0, help="Sampling temperature for holdout evaluation (0.0 for greedy)")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.80, help="GPU memory fraction for vLLM eval worker")
    parser.add_argument("--vllm-enforce-eager", action="store_true", help="Pass --enforce-eager to vLLM eval worker")
    parser.add_argument("--no-vllm-eval", action="store_true", help="Disable vLLM eval worker and force HF batched generate")
    parser.add_argument("--use-vllm-grpo", action="store_true", help="Enable TRL GRPOConfig(use_vllm=True)")
    parser.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA loading (recommended for 12B on 40GB A100)")
    parser.add_argument("--save-steps", type=int, default=0, help="Default step checkpoint interval across stages (0 = disable)")
    parser.add_argument("--cpt-save-steps", type=int, default=None, help="Optional CPT step checkpoint interval override (e.g. 100)")
    parser.add_argument("--sft-save-steps", type=int, default=None, help="Optional SFT step checkpoint interval override (e.g. 50)")
    parser.add_argument("--rlvr-save-steps", type=int, default=None, help="Optional GRPO RLVR step checkpoint interval override (e.g. 20)")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Maximum retained step checkpoints per stage")
    parser.add_argument("--sandbox-pool-size", type=int, default=0, help="Parallel Wasm sandbox workers (0 = auto up to 8)")
    parser.add_argument(
        "--mooncakes-cache-dir",
        default=None,
        help="Optional offline read-only .mooncakes cache dir or offline_mooncakes_bundle.tar.gz for RLVR",
    )
    parser.add_argument("--skip-post-train-decontam", action="store_true", help="Skip post-train full corpus decontam rescan (use only for quick debug runs)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached stage metrics/checkpoints")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    t0 = time.monotonic()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir).resolve() if str(args.drive_dir).strip() else None

    env_report = collect_environment_report()
    write_text_lf_nobom(
        out_root / "env_report.json",
        json.dumps(env_report, ensure_ascii=False, indent=2) + "\n",
    )
    print("=== Environment Check ===", flush=True)
    print(json.dumps(env_report, ensure_ascii=False, indent=2), flush=True)

    staging_path = download_hf_corpus_staging(
        args.dataset_repo,
        Path(args.staging_dir),
    )
    print(f"Staging corpus ready at: {staging_path}", flush=True)

    models_to_run = list(args.models)
    if args.mode == "smoke":
        models_to_run = models_to_run[:1]
        effective_eval_tasks = args.max_eval_tasks if args.max_eval_tasks is not None else 12
    else:
        effective_eval_tasks = args.max_eval_tasks

    if args.mode in ("smoke", "baseline"):
        baselines: list[StageProxyMetrics] = []
        timings: dict[str, float] = {}
        for model_id in models_to_run:
            m_start = time.monotonic()
            model_out = out_root / _model_slug(model_id)
            cfg = ProxyTrainingConfig(
                base_model=model_id,
                max_seq_length=args.max_seq_length,
                max_new_tokens=args.max_new_tokens,
                max_eval_tasks=effective_eval_tasks,
                eval_batch_size=args.eval_batch_size,
                eval_num_samples=args.eval_num_samples,
                eval_temperature=args.eval_temperature,
                baseline_use_chat_template=bool(args.baseline_use_chat_template),
                use_vllm_eval=not bool(args.no_vllm_eval),
                vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
                vllm_enforce_eager=bool(args.vllm_enforce_eager),
                load_in_4bit=bool(args.load_in_4bit),
                enable_thinking=args.enable_thinking,
                disable_liger=bool(args.disable_liger),
                resume=not bool(args.no_resume),
                sandbox_pool_size=args.sandbox_pool_size,
                seed=args.seed,
            )
            print(
                f"\n>>> [{args.mode.upper()}] Evaluating baseline for {model_id} "
                f"(max_eval_tasks={effective_eval_tasks or 'ALL 736'}) ...",
                flush=True,
            )
            runner = HfPeftTrlProxyRunner(config=cfg)
            metrics = runner.run_baseline(
                staging_dir=staging_path,
                output_dir=model_out,
                holdout_config_path=Path(args.holdout_config),
            )
            elapsed = round(time.monotonic() - m_start, 2)
            timings[model_id] = elapsed
            baselines.append(metrics)
            print(
                f"<<< Finished {model_id} in {elapsed}s: "
                f"val_ppl={metrics.val_ppl:.2f} | "
                f"compile@1={metrics.compile_at_1 * 100:.2f}% | "
                f"strict_compile@1={metrics.strict_compile_at_1 * 100:.2f}% | "
                f"pass@1={metrics.pass_at_1 * 100:.2f}%",
                flush=True,
            )
            _mirror_to_drive(out_root, drive_dir)

        md_title = (
            "MoonBit 1.0 Smoke Baseline Check"
            if args.mode == "smoke"
            else "MoonBit 1.0 Full 736-Task Holdout Baseline Evaluation"
        )
        md_name = "smoke_baseline.md" if args.mode == "smoke" else "multi_model_baseline.md"
        json_name = "smoke_baseline.json" if args.mode == "smoke" else "multi_model_baseline.json"
        md_text = render_baseline_summary_markdown(baselines, title=md_title)
        write_text_lf_nobom(out_root / md_name, md_text)
        write_text_lf_nobom(
            out_root / json_name,
            json.dumps(
                {
                    "mode": args.mode,
                    "total_elapsed_sec": round(time.monotonic() - t0, 2),
                    "model_elapsed_sec": timings,
                    "baselines": [b.to_dict() for b in baselines],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        _mirror_to_drive(out_root, drive_dir)
        print("\n" + md_text, flush=True)
        return 0

    # Full ablation across models
    replay_texts = _load_replay_texts(args.replay_jsonl)
    verdicts: dict[str, ProxyAblationVerdict] = {}
    timings_full: dict[str, float] = {}
    for model_id in models_to_run:
        m_start = time.monotonic()
        model_out = out_root / _model_slug(model_id)
        cfg = ProxyTrainingConfig(
            base_model=model_id,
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
            max_seq_length=args.max_seq_length,
            max_new_tokens=args.max_new_tokens,
            grpo_max_completion_length=args.grpo_max_completion_length,
            fim_rate=args.fim_rate,
            replay_ratio=args.replay_ratio,
            grpo_num_generations=args.grpo_num_generations,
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
            skip_cpt=bool(args.skip_cpt),
            baseline_use_chat_template=bool(args.baseline_use_chat_template),
            merge_cpt_before_sft=bool(args.merge_cpt_before_sft),
            merged_cache_dir=Path(args.merged_cache_dir) if args.merged_cache_dir else None,
            merge_lora_scale=args.merge_lora_scale,
            disable_liger=bool(args.disable_liger),
            enable_thinking=args.enable_thinking,
            sft_replay_jsonl=Path(args.sft_replay_jsonl) if args.sft_replay_jsonl else None,
            sft_replay_ratio=args.sft_replay_ratio,
            gradient_checkpointing=True,
            load_in_4bit=bool(args.load_in_4bit),
            max_eval_tasks=effective_eval_tasks,
            eval_batch_size=args.eval_batch_size,
            eval_num_samples=args.eval_num_samples,
            eval_temperature=args.eval_temperature,
            use_vllm_eval=not bool(args.no_vllm_eval),
            vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            vllm_enforce_eager=bool(args.vllm_enforce_eager),
            use_vllm_grpo=bool(args.use_vllm_grpo),
            save_steps=args.save_steps,
            cpt_save_steps=args.cpt_save_steps,
            mooncakes_cache_dir=Path(args.mooncakes_cache_dir) if args.mooncakes_cache_dir else None,
            sft_save_steps=args.sft_save_steps,
            rlvr_save_steps=args.rlvr_save_steps,
            save_total_limit=args.save_total_limit,
            resume=not bool(args.no_resume),
            skip_post_train_decontam=bool(args.skip_post_train_decontam),
            sandbox_pool_size=args.sandbox_pool_size,
            seed=args.seed,
        )
        print(f"\n>>> [FULL] Running ablation for {model_id} ...", flush=True)
        runner = HfPeftTrlProxyRunner(config=cfg)
        verdict = runner.run(
            staging_dir=staging_path,
            output_dir=model_out,
            holdout_config_path=Path(args.holdout_config),
            replay_texts=replay_texts,
        )
        elapsed = round(time.monotonic() - m_start, 2)
        timings_full[model_id] = elapsed
        verdicts[model_id] = verdict
        print(
            f"<<< Finished {model_id} in {elapsed}s: passed={verdict.passed}, "
            f"net_compile_gain={verdict.net_compile_at_1_gain * 100:+.2f}pp, "
            f"net_pass_gain={verdict.net_pass_at_1_gain * 100:+.2f}pp",
            flush=True,
        )
        _mirror_to_drive(out_root, drive_dir)

    cmp_md = render_multi_model_comparison_markdown(verdicts)
    write_text_lf_nobom(out_root / "multi_model_comparison.md", cmp_md)
    write_text_lf_nobom(
        out_root / "multi_model_comparison.json",
        json.dumps(
            {
                "mode": "full",
                "total_elapsed_sec": round(time.monotonic() - t0, 2),
                "model_elapsed_sec": timings_full,
                "models": {k: v.to_dict() for k, v in verdicts.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    _mirror_to_drive(out_root, drive_dir)
    print("\n" + cmp_md, flush=True)
    return 0 if all(v.passed for v in verdicts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
