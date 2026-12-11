#!/usr/bin/env python3
"""Compatibility forwarding wrapper for `mbcorpus.export.vllm_eval_worker`."""

from __future__ import annotations

from mbcorpus.export.vllm_eval_worker import (
    _resolve_lora_rank,
    _truncate_prompts_to_budget,
    main,
)

__all__ = ["_resolve_lora_rank", "_truncate_prompts_to_budget", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
