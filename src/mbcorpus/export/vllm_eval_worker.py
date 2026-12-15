"""Isolated vLLM offline batch generation worker for Stage 6 holdout evaluation.

Running vLLM in a short-lived child process (`python -m mbcorpus.export.vllm_eval_worker`)
guarantees 100% CUDA memory reclamation upon exit and prevents vLLM V1 multiprocessing or
allocator conflicts with PyTorch / PEFT / TRL in subsequent training stages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


def _resolve_lora_rank(lora_dir: Path, fallback_rank: int) -> int:
    rank = max(8, int(fallback_rank))
    cfg_path = lora_dir / "adapter_config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and isinstance(cfg.get("r"), int) and cfg["r"] > 0:
                rank = max(rank, int(cfg["r"]))
        except Exception:
            pass
    # vLLM expects standard power-of-two `max_lora_rank` buckets (8, 16, 32, 64, 128, 256).
    pow2 = 8
    while pow2 < rank and pow2 < 256:
        pow2 *= 2
    return pow2


def _render_worker_prompt(
    row: Mapping[str, Any],
    tokenizer: Any,
    *,
    enable_thinking: bool | None = None,
) -> str:
    """Render conversational `{messages}` or list-valued `prompt` via `apply_chat_template`
    (omitting `enable_thinking` when `None`, passing `<bool>` with `TypeError` fallback when
    explicitly set), or return pre-rendered string verbatim.
    """
    raw_msgs = row.get("messages")
    if raw_msgs is None and isinstance(row.get("prompt"), list):
        raw_msgs = row.get("prompt")
    if isinstance(raw_msgs, list) and raw_msgs:
        norm_msgs = [
            {
                "role": str(m.get("role", "user")).strip().lower(),
                "content": str(m.get("content", "")),
            }
            for m in raw_msgs
            if isinstance(m, Mapping)
        ]
        tok_for_tpl = tokenizer
        if tok_for_tpl is not None and not getattr(tok_for_tpl, "chat_template", None) and hasattr(tok_for_tpl, "tokenizer"):
            tok_for_tpl = getattr(tok_for_tpl, "tokenizer")
        if norm_msgs and tok_for_tpl is not None and getattr(tok_for_tpl, "chat_template", None):
            if enable_thinking is None:
                return str(
                    tok_for_tpl.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            try:
                return str(
                    tok_for_tpl.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=bool(enable_thinking),
                    )
                )
            except TypeError:
                return str(
                    tok_for_tpl.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        chunks = [f"### {m['role'].capitalize()}:\n{m['content']}" for m in norm_msgs]
        chunks.append("### Assistant:\n")
        return "\n\n".join(chunks)
    return str(row.get("prompt", ""))


def _truncate_prompts_to_budget(
    prompts: list[str],
    tokenizer: Any,
    max_prompt_tokens: int,
) -> list[str]:
    if max_prompt_tokens <= 0 or tokenizer is None:
        return prompts
    if not hasattr(tokenizer, "encode") and hasattr(tokenizer, "tokenizer"):
        tokenizer = getattr(tokenizer, "tokenizer")
    bos_tok = getattr(tokenizer, "bos_token", None)
    adds_bos = bool(getattr(tokenizer, "add_bos_token", False))
    bounded: list[str] = []
    for text in prompts:
        if adds_bos and isinstance(bos_tok, str) and bos_tok and text.startswith(bos_tok):
            text = text[len(bos_tok) :]
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) > max_prompt_tokens:
                bounded.append(
                    str(tokenizer.decode(ids[:max_prompt_tokens], skip_special_tokens=False))
                )
            else:
                bounded.append(text)
        except Exception:
            bounded.append(text)
    return bounded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated vLLM offline batch eval worker")
    parser.add_argument("--input-jsonl", required=True, help="JSONL with {task_id, prompt}")
    parser.add_argument("--output-jsonl", required=True, help="JSONL output {task_id, completion}")
    parser.add_argument("--model", required=True, help="Base model ID or local path")
    parser.add_argument("--lora-path", default="", help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--max-lora-rank", type=int, default=64, help="Maximum LoRA rank")
    parser.add_argument("--dtype", default="bfloat16", help="vLLM dtype (bfloat16, float16, auto)")
    parser.add_argument("--max-model-len", type=int, default=4096, help="Maximum context length")
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Max generated tokens per completion")
    parser.add_argument("--num-samples", type=int, default=1, help="Number of completions per prompt (n)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for greedy)")
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.75,
        help="Target GPU VRAM fraction for vLLM KV cache",
    )
    parser.add_argument(
        "--stop-token-ids",
        default="",
        help="Comma-separated integer stop token IDs",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture for faster startup or lower memory",
    )
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly set chat-template enable_thinking (omit by default for backward compatibility)",
    )
    args = parser.parse_args(argv)

    from vllm import LLM, SamplingParams

    in_path = Path(args.input_jsonl)
    out_path = Path(args.output_jsonl)

    task_ids: list[str] = []
    raw_rows: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            task_ids.append(str(row["task_id"]))
            raw_rows.append(row)

    if not raw_rows:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("", encoding="utf-8")
        return 0

    stop_ids = [
        int(tok.strip())
        for tok in str(args.stop_token_ids).split(",")
        if tok.strip()
    ]

    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "dtype": args.dtype,
        "max_model_len": int(args.max_model_len),
        "gpu_memory_utilization": float(args.gpu_memory_utilization),
        "trust_remote_code": True,
        "seed": int(args.seed),
        "enforce_eager": bool(args.enforce_eager),
    }

    lora_request = None
    if args.lora_path:
        from vllm.lora.request import LoRARequest

        lora_dir = Path(args.lora_path).resolve()
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = _resolve_lora_rank(lora_dir, args.max_lora_rank)
        lora_request = LoRARequest("stage_adapter", 1, str(lora_dir))

    llm = LLM(**llm_kwargs)
    max_prompt_tokens = max(128, int(args.max_model_len) - int(args.max_new_tokens) - 16)
    try:
        tok = llm.get_tokenizer()
    except Exception:
        tok = None
    prompts = [
        _render_worker_prompt(row, tok, enable_thinking=args.enable_thinking)
        for row in raw_rows
    ]
    safe_prompts = _truncate_prompts_to_budget(prompts, tok, max_prompt_tokens)

    num_samples = max(1, int(args.num_samples))
    temperature = float(args.temperature)
    if num_samples > 1 and temperature <= 0.0:
        raise ValueError(
            f"--num-samples={num_samples} (> 1) requires --temperature > 0.0, got {temperature}"
        )

    sampling_params = SamplingParams(
        n=num_samples,
        temperature=temperature,
        max_tokens=int(args.max_new_tokens),
        stop_token_ids=stop_ids if stop_ids else None,
        skip_special_tokens=True,
    )

    if lora_request is not None:
        outputs = llm.generate(safe_prompts, sampling_params, lora_request=lora_request)
    else:
        outputs = llm.generate(safe_prompts, sampling_params)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for tid, req_out in zip(task_ids, outputs):
            comps = [str(o.text) for o in (req_out.outputs or [])]
            first_comp = comps[0] if comps else ""
            row_out: dict[str, Any] = {"task_id": tid, "completion": first_comp}
            if num_samples > 1 or len(comps) > 1:
                row_out["completions"] = comps if comps else [""]
            fh.write(json.dumps(row_out, ensure_ascii=False) + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
