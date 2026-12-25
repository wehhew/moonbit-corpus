"""Stage 6 / Layer 5 Small-Model Proxy Validation (`proxy_eval`).

Implements the end-to-end 1.5B proxy ablation and quality gate defined in
`docs/QUALITY_ASSURANCE.md` (§2 Layer 5):
  1. Deterministic CPT Fill-in-the-Middle (FIM) byte-span slicing (`format_cpt_fim_example`),
     anti-forgetting general-code replay mixing (`mix_cpt_with_replay`), SFT chat message
     normalization (`prepare_sft_chat_examples`), isolated `rl_val` conditional perplexity
     pair extraction (`prepare_rl_val_perplexity_pairs`), and exact token-weighted perplexity
     (`compute_perplexity_from_token_nlls`).
  2. Four-stage (`baseline` -> `plus_cpt` -> `plus_sft` -> `plus_rlvr`) compiler- and
     zero-privilege Wasm-test-verified holdout benchmark evaluation (`evaluate_stage_on_holdouts`),
     acceptance progression + contamination/memorization anomaly gates
     (`evaluate_ablation_progression`), and GitHub-Flavored Markdown / JSON reporting
     (`render_proxy_ablation_markdown`, `write_proxy_ablation_reports`).
  3. Lazy-imported Hugging Face + PEFT LoRA + TRL `GRPOTrainer` runner (`HfPeftTrlProxyRunner`)
     targeting `Qwen/Qwen2.5-Coder-1.5B` on Linux/GCP GPUs, wired directly to
     `mbcorpus.rl_verifier.reward_server.trl_reward_func`, plus a deterministic `--demo-sandbox`
     end-to-end verification pipeline through the live `SnippetSandboxPool`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, Sequence

import polars as pl

from mbcorpus._resources import get_config_path
from mbcorpus.export.eval_harness import (
    HoldoutBenchmarkTask,
    adapt_benchmark_tests_to_1_0,
    download_and_load_hf_benchmarks,
    evaluate_predictions,
    paired_mcnemar_test,
)
from mbcorpus.io_utils import read_jsonl, read_text_bom_safe, write_jsonl, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.quality.decontaminate import HoldoutDecontamIndex
from mbcorpus.rl_verifier.reward_server import (
    RewardVerifierConfig,
    RlvrRewardVerifier,
    _coerce_scaffold_files,
    trl_reward_func,
)
from mbcorpus.toolchain.mooncakes_deps import resolve_or_extract_mooncakes_cache
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

ProxyStageName = Literal["baseline", "sft_only", "plus_cpt", "plus_sft", "cpt_plus_sft", "plus_rlvr"]

VALID_PROXY_STAGES: tuple[ProxyStageName, ...] = (
    "baseline",
    "sft_only",
    "plus_cpt",
    "plus_sft",
    "cpt_plus_sft",
    "plus_rlvr",
)

STAGE_DISPLAY_LABELS: dict[str, str] = {
    "baseline": "Baseline",
    "sft_only": "SFT-only",
    "plus_cpt": "+CPT",
    "plus_sft": "+SFT",
    "cpt_plus_sft": "CPT+SFT",
    "plus_rlvr": "+RLVR",
}

BENCHMARK_DISPLAY_LABELS: dict[str, str] = {
    "humaneval": "HumanEval",
    "mbpp": "MBPP",
    "mceval_hard": "McEval-Hard",
}

_ALLOWED_SFT_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
_ALLOWED_RL_VAL_SUBSPLITS: frozenset[str] = frozenset({"rl_val", "validation", "val"})
_MAX_PPL_EXPONENT: float = 80.0
_FLOAT_GATE_EPS: float = 1e-9


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _is_seq_like(obj: Any) -> bool:
    if obj is None or isinstance(obj, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(obj, Sequence):
        return True
    return hasattr(obj, "tolist") or hasattr(obj, "__iter__")


def _to_list(obj: Any) -> list[Any]:
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes, bytearray, Mapping, list, tuple)):
        converted = obj.tolist()
        if isinstance(converted, list):
            return converted
    return list(obj)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_valid_utf8_boundary(raw_bytes: bytes, byte_offset: int) -> bool:
    """Return True iff `byte_offset` falls on a valid UTF-8 codepoint boundary in `raw_bytes`."""
    total = len(raw_bytes)
    if byte_offset < 0 or byte_offset > total:
        return False
    if byte_offset == 0 or byte_offset == total:
        return True
    # UTF-8 continuation bytes always match binary `10xxxxxx` (`0x80..0xBF`).
    return (raw_bytes[byte_offset] & 0xC0) != 0x80


def format_cpt_fim_example(
    text: str,
    fim_spans: Sequence[Mapping[str, Any]],
    *,
    fim_rate: float = 0.5,
    rng: random.Random | None = None,
    prefix_token: str = "<|fim_prefix|>",
    suffix_token: str = "<|fim_suffix|>",
    middle_token: str = "<|fim_middle|>",
) -> str:
    """Format a MoonBit CPT sequence into Qwen2.5-Coder PSM Fill-in-the-Middle format.

    Slices `text.encode("utf-8")` cleanly at UTF-8 byte offsets `(start_byte, end_byte)`
    from `fim_spans` (strictly validating UTF-8 codepoint boundaries) when `fim_spans`
    is non-empty and `rng.random() < fim_rate`, otherwise returning plain causal LM `text`.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if math.isnan(fim_rate) or fim_rate < 0.0 or fim_rate > 1.0:
        raise ValueError(f"fim_rate must be in [0.0, 1.0], got {fim_rate!r}")

    raw_bytes = text.encode("utf-8")
    total_bytes = len(raw_bytes)

    valid_spans: list[tuple[int, int]] = []
    for idx, span in enumerate(fim_spans):
        if not isinstance(span, Mapping):
            raise TypeError(f"fim_spans[{idx}] must be a Mapping, got {type(span).__name__}")
        if "start_byte" not in span or "end_byte" not in span:
            raise ValueError(f"fim_spans[{idx}] missing 'start_byte' or 'end_byte': {span!r}")
        raw_start = span["start_byte"]
        raw_end = span["end_byte"]
        if not _is_strict_int(raw_start) or not _is_strict_int(raw_end):
            raise ValueError(
                f"fim_spans[{idx}] byte offsets must be integers, got ({raw_start!r}, {raw_end!r})"
            )
        start_b = int(raw_start)
        end_b = int(raw_end)
        if start_b < 0 or end_b > total_bytes or start_b > end_b:
            raise ValueError(
                f"fim_spans[{idx}] byte range ({start_b}, {end_b}) out of bounds for {total_bytes} bytes"
            )
        if not _is_valid_utf8_boundary(raw_bytes, start_b) or not _is_valid_utf8_boundary(
            raw_bytes, end_b
        ):
            raise ValueError(
                f"fim_spans[{idx}] byte range ({start_b}, {end_b}) splits a multi-byte UTF-8 codepoint"
            )
        if start_b < end_b:
            valid_spans.append((start_b, end_b))

    if not valid_spans:
        return text

    active_rng = rng if rng is not None else random.Random(0)
    if active_rng.random() >= fim_rate:
        return text

    start_b, end_b = active_rng.choice(valid_spans)
    prefix = raw_bytes[:start_b].decode("utf-8", errors="strict")
    middle = raw_bytes[start_b:end_b].decode("utf-8", errors="strict")
    suffix = raw_bytes[end_b:].decode("utf-8", errors="strict")
    return f"{prefix_token}{prefix}{suffix_token}{suffix}{middle_token}{middle}"


def mix_cpt_with_replay(
    moonbit_texts: Sequence[str],
    replay_texts: Sequence[str],
    *,
    replay_ratio: float = 0.20,
    seed: int = 42,
) -> list[str]:
    """Deterministically interleave MoonBit CPT packs with general-code replay samples.

    Target mixture satisfies `len(replay_selected) / len(mixed) ~= replay_ratio` while
    retaining 100% of `moonbit_texts` and distributing replay items uniformly across the epoch.
    """
    if math.isnan(replay_ratio) or math.isinf(replay_ratio) or replay_ratio < 0.0 or replay_ratio >= 1.0:
        raise ValueError(f"replay_ratio must satisfy 0.0 <= replay_ratio < 1.0, got {replay_ratio!r}")

    mb_items = [str(x) for x in moonbit_texts]
    if not mb_items:
        return []

    rng = random.Random(seed)
    mb_shuffled = list(mb_items)
    rng.shuffle(mb_shuffled)

    rep_items = [str(x) for x in replay_texts]
    if replay_ratio == 0.0 or not rep_items:
        return mb_shuffled

    n_mb = len(mb_shuffled)
    n_rep = max(1, int(round(n_mb * (replay_ratio / (1.0 - replay_ratio)))))

    rep_pool = list(rep_items)
    rng.shuffle(rep_pool)
    selected_replay: list[str] = []
    while len(selected_replay) < n_rep:
        remaining = n_rep - len(selected_replay)
        if remaining >= len(rep_pool):
            selected_replay.extend(rep_pool)
            rng.shuffle(rep_pool)
        else:
            selected_replay.extend(rep_pool[:remaining])

    # Bresenham-style proportional interleaving across `n_mb + n_rep` slots.
    total_slots = n_mb + n_rep
    mixed: list[str] = []
    mb_idx = 0
    rep_idx = 0
    rep_acc = 0
    for _ in range(total_slots):
        rep_acc += n_rep
        if rep_acc >= total_slots and rep_idx < n_rep:
            rep_acc -= total_slots
            mixed.append(selected_replay[rep_idx])
            rep_idx += 1
        elif mb_idx < n_mb:
            mixed.append(mb_shuffled[mb_idx])
            mb_idx += 1
        elif rep_idx < n_rep:
            mixed.append(selected_replay[rep_idx])
            rep_idx += 1

    return mixed


_CPT_FILE_BOUNDARY_BYTES = b"\n// === File: "


def slice_cpt_document_windows(
    text: str,
    fim_spans: Sequence[Mapping[str, Any]],
    *,
    max_window_bytes: int = 12288,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """Split oversized multi-file CPT repository packs into UTF-8-safe windows of at most
    `max_window_bytes` bytes while re-indexing AST `fim_spans` contained inside each window.

    Preserves 100% of bytes in `text` (`"".join(w for w, _ in windows) == text`) and ensures
    subsequent `format_cpt_fim_example` keeps `<fim_prefix>`, `<fim_suffix>`, and `<fim_middle>`
    within a single `max_seq_length` training window instead of splitting them across blocks.
    """
    if max_window_bytes < 128:
        raise ValueError(f"max_window_bytes must be >= 128, got {max_window_bytes}")

    raw_bytes = text.encode("utf-8")
    total_bytes = len(raw_bytes)
    norm_spans = [dict(s) for s in fim_spans if isinstance(s, Mapping)]
    if total_bytes <= max_window_bytes:
        return [(text, norm_spans)]

    windows: list[tuple[str, list[dict[str, Any]]]] = []
    pos = 0
    while pos < total_bytes:
        target_end = min(total_bytes, pos + max_window_bytes)
        if target_end < total_bytes:
            min_split = pos + max(1, max_window_bytes // 2)
            # 1. Prefer a clean multi-file boundary `// === File: ...` in the upper half of the window.
            file_cut = raw_bytes.rfind(_CPT_FILE_BOUNDARY_BYTES, min_split, target_end)
            if file_cut != -1:
                cut = file_cut + 1  # Keep `\n` at end of previous window, start next on `// === File: `
            else:
                # 2. Fall back to the latest newline boundary inside the window.
                nl_cut = raw_bytes.rfind(b"\n", min_split, target_end)
                if nl_cut != -1:
                    cut = nl_cut + 1
                else:
                    # 3. Back off to the nearest valid UTF-8 codepoint boundary.
                    cut = target_end
                    while cut > pos and not _is_valid_utf8_boundary(raw_bytes, cut):
                        cut -= 1
                    if cut <= pos:
                        cut = target_end
                        while cut < total_bytes and not _is_valid_utf8_boundary(raw_bytes, cut):
                            cut += 1
        else:
            cut = total_bytes

        win_text = raw_bytes[pos:cut].decode("utf-8", errors="strict")
        win_spans: list[dict[str, Any]] = []
        for sp in norm_spans:
            sb = sp.get("start_byte")
            eb = sp.get("end_byte")
            if _is_strict_int(sb) and _is_strict_int(eb) and pos <= int(sb) < int(eb) <= cut:
                reindexed = dict(sp)
                reindexed["start_byte"] = int(sb) - pos
                reindexed["end_byte"] = int(eb) - pos
                win_spans.append(reindexed)
        windows.append((win_text, win_spans))
        pos = cut

    return windows


def pack_cpt_token_chunks(
    texts: Sequence[str],
    tokenizer: Any,
    *,
    max_seq_length: int,
    min_chunk_tokens: int = 32,
    append_eos: bool = True,
) -> list[dict[str, list[int]]]:
    """Pack tokenized CPT documents into fixed-size `max_seq_length` causal-LM chunks with zero truncation loss.

    Every document is tokenized in full (`add_special_tokens=False`), separated by `eos_token_id`
    when `append_eos=True`, and sliced into contiguous blocks of length `max_seq_length`.
    """
    if max_seq_length < 2:
        raise ValueError(f"max_seq_length must be >= 2, got {max_seq_length}")

    raw_eos = getattr(tokenizer, "eos_token_id", None)
    eos_id: int | None
    if _is_strict_int(raw_eos):
        eos_id = int(raw_eos)
    elif _is_seq_like(raw_eos):
        eos_list = [int(x) for x in _to_list(raw_eos) if _is_strict_int(x)]
        eos_id = eos_list[0] if eos_list else None
    else:
        eos_id = None

    chunks: list[dict[str, list[int]]] = []
    token_buf: list[int] = []
    non_empty = [str(doc) for doc in texts if doc]

    def _emit_ids(ids: Sequence[int]) -> None:
        if not ids:
            return
        token_buf.extend(int(t) for t in ids)
        if append_eos and eos_id is not None:
            token_buf.append(eos_id)
        while len(token_buf) >= max_seq_length:
            block = token_buf[:max_seq_length]
            del token_buf[:max_seq_length]
            chunks.append(
                {
                    "input_ids": block,
                    "attention_mask": [1] * len(block),
                    "labels": list(block),
                }
            )

    batch_size = 256
    can_batch = callable(tokenizer)
    for start in range(0, len(non_empty), batch_size):
        batch = non_empty[start : start + batch_size]
        batched_ids: list[Sequence[int]] | None = None
        if can_batch:
            try:
                enc = tokenizer(batch, add_special_tokens=False, truncation=False)
                raw_ids = enc["input_ids"] if isinstance(enc, Mapping) else getattr(enc, "input_ids", None)
                if isinstance(raw_ids, list) and len(raw_ids) == len(batch):
                    batched_ids = raw_ids
                else:
                    can_batch = False
            except Exception:
                can_batch = False
        if batched_ids is not None:
            for ids in batched_ids:
                _emit_ids(ids)
        else:
            for doc in batch:
                if hasattr(tokenizer, "encode"):
                    ids = list(tokenizer.encode(doc, add_special_tokens=False))
                else:
                    enc = tokenizer(doc, add_special_tokens=False)
                    ids = list(enc["input_ids"])
                _emit_ids(ids)

    if token_buf and (len(token_buf) >= min_chunk_tokens or not chunks):
        chunks.append(
            {
                "input_ids": list(token_buf),
                "attention_mask": [1] * len(token_buf),
                "labels": list(token_buf),
            }
        )

    return chunks


def prepare_sft_chat_examples(
    sft_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and normalize multi-turn `messages` (`system` / `user` / `assistant`) from `sft_permissive`."""
    examples: list[dict[str, Any]] = []
    for row_idx, row in enumerate(sft_rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"sft_rows[{row_idx}] must be a Mapping, got {type(row).__name__}")
        if row.get("compile_verified") is False:
            raise ValueError(f"sft_rows[{row_idx}] ({row.get('id', row_idx)!r}) has compile_verified=False")
        assigned = row.get("assigned_stage")
        if assigned is not None and str(assigned).strip().lower() == "rl":
            raise ValueError(
                f"sft_rows[{row_idx}] ({row.get('id', row_idx)!r}) violates cluster isolation: assigned_stage='rl'"
            )

        raw_msgs = row.get("messages")
        if not _is_seq_like(raw_msgs):
            raise ValueError(f"sft_rows[{row_idx}] missing sequence 'messages'")
        msg_list = _to_list(raw_msgs)
        if not msg_list:
            raise ValueError(f"sft_rows[{row_idx}] has empty 'messages'")

        norm_msgs: list[dict[str, str]] = []
        has_user = False
        has_assistant = False
        for m_idx, msg in enumerate(msg_list):
            if not isinstance(msg, Mapping):
                raise ValueError(f"sft_rows[{row_idx}].messages[{m_idx}] must be a Mapping")
            role = str(msg.get("role", "")).strip().lower()
            if role not in _ALLOWED_SFT_ROLES:
                raise ValueError(
                    f"sft_rows[{row_idx}].messages[{m_idx}] has unsupported role {role!r}; "
                    f"expected one of {sorted(_ALLOWED_SFT_ROLES)}"
                )
            if role == "system" and m_idx != 0:
                raise ValueError(
                    f"sft_rows[{row_idx}].messages[{m_idx}] places 'system' message after turn 0"
                )
            content = _normalize_lf(str(msg.get("content", ""))).strip()
            if not content:
                raise ValueError(f"sft_rows[{row_idx}].messages[{m_idx}] has empty content")
            if role == "user":
                has_user = True
            elif role == "assistant":
                has_assistant = True
            norm_msgs.append({"role": role, "content": content})

        if not has_user or not has_assistant:
            raise ValueError(
                f"sft_rows[{row_idx}] must include both 'user' and 'assistant' turns"
            )
        if norm_msgs[-1]["role"] != "assistant":
            raise ValueError(
                f"sft_rows[{row_idx}] must end with an 'assistant' turn, got {norm_msgs[-1]['role']!r}"
            )

        examples.append(
            {
                "id": str(row.get("id") or f"sft_{row_idx}"),
                "task_type": str(row.get("task_type") or "docstring_to_code"),
                "messages": norm_msgs,
            }
        )
    return examples


def _format_rl_prompt_conditioning(
    raw_prompt: Any,
    row_idx: int,
    *,
    tokenizer: Any = None,
    use_chat_template: bool = False,
    enable_thinking: bool | None = None,
) -> str:
    if isinstance(raw_prompt, str):
        clean = _normalize_lf(raw_prompt).strip()
        if not clean:
            raise ValueError(f"rl_val_rows[{row_idx}] has empty string 'prompt'")
        if use_chat_template:
            return HfPeftTrlProxyRunner._render_chat_messages(
                tokenizer,
                [{"role": "user", "content": clean}],
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        return clean + "\n\n"

    if _is_seq_like(raw_prompt):
        turns = _to_list(raw_prompt)
        norm_turns: list[dict[str, str]] = []
        parts: list[str] = []
        for t_idx, turn in enumerate(turns):
            if not isinstance(turn, Mapping):
                raise ValueError(f"rl_val_rows[{row_idx}].prompt[{t_idx}] must be a Mapping")
            role = str(turn.get("role", "user")).strip().lower()
            content = _normalize_lf(str(turn.get("content", ""))).strip()
            if content:
                norm_turns.append({"role": role, "content": content})
                parts.append(f"### {role.capitalize()}:\n{content}")
        if not parts:
            raise ValueError(f"rl_val_rows[{row_idx}] has no non-empty messages in 'prompt'")
        if use_chat_template:
            return HfPeftTrlProxyRunner._render_chat_messages(
                tokenizer,
                norm_turns,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        parts.append("### Assistant:\n")
        return "\n\n".join(parts)

    raise ValueError(
        f"rl_val_rows[{row_idx}] 'prompt' must be str or list of role/content dicts, "
        f"got {type(raw_prompt).__name__}"
    )


def prepare_rl_val_perplexity_pairs(
    rl_val_rows: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any = None,
    use_chat_template: bool = False,
    max_prompt_tokens: int | None = None,
    max_prompt_chars: int | None = None,
    enable_thinking: bool | None = None,
) -> list[tuple[str, str]]:
    """Extract `(prompt_text, reference_solution_code)` pairs from isolated `rl_val` rows.

    Enforces cluster/stage isolation (`assigned_stage` must not be `'cpt'` or `'sft'`, and
    `rl_subsplit`, if present, must be `'rl_val'`) so `val_ppl` is measured strictly on
    held-out `reference_solution` tokens conditioned on `prompt_text`.

    When `use_chat_template=True`, formats prompts via `tokenizer.apply_chat_template` (or
    deterministic fallback) and wraps `reference_solution` in a ```` ```moonbit ```` fence so
    `val_ppl` aligns with SFT/RLVR assistant formatting. When `max_prompt_tokens` or
    `max_prompt_chars` is provided, bounds oversized workspace scaffold previews BEFORE
    applying the chat template so trailing assistant generation tags remain intact.
    """
    pairs: list[tuple[str, str]] = []
    for row_idx, row in enumerate(rl_val_rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"rl_val_rows[{row_idx}] must be a Mapping, got {type(row).__name__}")

        assigned = str(row.get("assigned_stage") or "rl").strip().lower()
        if assigned in ("cpt", "sft"):
            raise ValueError(
                f"rl_val_rows[{row_idx}] ({row.get('id', row_idx)!r}) violates cross-stage isolation: "
                f"assigned_stage={assigned!r}"
            )

        subsplit_raw = row.get("rl_subsplit")
        if subsplit_raw is not None and str(subsplit_raw).strip():
            subsplit = str(subsplit_raw).strip().lower()
            if subsplit not in _ALLOWED_RL_VAL_SUBSPLITS:
                raise ValueError(
                    f"rl_val_rows[{row_idx}] ({row.get('id', row_idx)!r}) is not an rl_val split row: "
                    f"rl_subsplit={subsplit_raw!r}"
                )

        if "prompt" not in row:
            raise ValueError(f"rl_val_rows[{row_idx}] missing 'prompt'")
        if "reference_solution" not in row:
            raise ValueError(f"rl_val_rows[{row_idx}] missing 'reference_solution'")

        raw_prompt = row["prompt"]
        if max_prompt_tokens is not None or max_prompt_chars is not None:
            eff_chars = (
                int(max_prompt_chars)
                if max_prompt_chars is not None
                else max(2048, int(max_prompt_tokens or 2048) * 4)
            )
            prompt_input = _to_list(raw_prompt) if _is_seq_like(raw_prompt) else raw_prompt
            raw_prompt = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(
                prompt_input,
                max_prompt_chars=eff_chars,
                tokenizer=tokenizer,
                max_prompt_tokens=max_prompt_tokens,
            )

        prompt_text = _format_rl_prompt_conditioning(
            raw_prompt,
            row_idx,
            tokenizer=tokenizer,
            use_chat_template=use_chat_template,
            enable_thinking=enable_thinking,
        )
        ref_code_raw = _normalize_lf(str(row["reference_solution"] or "")).strip("\n")
        if not ref_code_raw.strip():
            raise ValueError(f"rl_val_rows[{row_idx}] has empty 'reference_solution'")
        if use_chat_template:
            ref_code = f"```moonbit\n{ref_code_raw}\n```\n"
        else:
            ref_code = ref_code_raw + "\n"
        pairs.append((prompt_text, ref_code))

    return pairs


def compute_perplexity_from_token_nlls(
    token_nll_sums: Sequence[float],
    token_counts: Sequence[int],
) -> float:
    """Compute exact token-weighted perplexity `exp(sum(NLL_i) / sum(N_i))`.

    Raises `ValueError` on empty inputs, mismatched lengths, negative/zero total token counts,
    negative NLL sums, or NaN/Inf values. Clamps the exponent to `<= 80.0` to avoid `OverflowError`.
    """
    if len(token_nll_sums) != len(token_counts):
        raise ValueError(
            f"Length mismatch: len(token_nll_sums)={len(token_nll_sums)} != len(token_counts)={len(token_counts)}"
        )
    if not token_nll_sums:
        raise ValueError("token_nll_sums and token_counts must be non-empty")

    total_nll = 0.0
    total_tokens = 0
    for idx, (raw_nll, raw_cnt) in enumerate(zip(token_nll_sums, token_counts)):
        if not _is_strict_int(raw_cnt):
            raise ValueError(f"token_counts[{idx}] must be an integer, got {raw_cnt!r}")
        cnt = int(raw_cnt)
        if cnt < 0:
            raise ValueError(f"token_counts[{idx}] must be >= 0, got {cnt}")

        if isinstance(raw_nll, bool) or not isinstance(raw_nll, (int, float)):
            raise ValueError(f"token_nll_sums[{idx}] must be numeric, got {raw_nll!r}")
        nll = float(raw_nll)
        if math.isnan(nll) or math.isinf(nll):
            raise ValueError(f"token_nll_sums[{idx}] must be finite, got {nll!r}")
        if nll < 0.0:
            raise ValueError(f"token_nll_sums[{idx}] must be >= 0.0, got {nll}")
        if cnt == 0 and nll > 0.0:
            raise ValueError(f"token_nll_sums[{idx}] is positive ({nll}) while token_counts[{idx}] == 0")

        total_nll += nll
        total_tokens += cnt

    if total_tokens <= 0:
        raise ValueError(f"Total target token count must be > 0, got {total_tokens}")

    mean_nll = total_nll / float(total_tokens)
    clamped_exponent = min(_MAX_PPL_EXPONENT, mean_nll)
    return float(math.exp(clamped_exponent))


@dataclass(frozen=True)
class StageProxyMetrics:
    """Holdout benchmark and `rl_val` perplexity metrics for a single proxy ablation stage."""

    stage: ProxyStageName
    checkpoint_id: str
    val_ppl: float | None
    compile_at_1: float
    strict_compile_at_1: float
    pass_at_1: float
    pass_at_k: dict[int, float] = field(default_factory=dict)
    by_benchmark: dict[str, dict[str, Any]] = field(default_factory=dict)
    rl_train_reward_mean: float | None = None
    rl_reward_collapsed: bool = False

    def __post_init__(self) -> None:
        if self.stage not in VALID_PROXY_STAGES:
            raise ValueError(
                f"Invalid proxy stage {self.stage!r}; expected one of {VALID_PROXY_STAGES}"
            )

    def benchmark_pass_at_1(self, benchmark_name: str) -> float | None:
        entry = self.by_benchmark.get(benchmark_name)
        if not isinstance(entry, Mapping):
            return None
        val = entry.get("pass_at_1")
        return float(val) if val is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "stage_label": STAGE_DISPLAY_LABELS.get(self.stage, self.stage),
            "checkpoint_id": self.checkpoint_id,
            "val_ppl": self.val_ppl,
            "compile_at_1": self.compile_at_1,
            "strict_compile_at_1": self.strict_compile_at_1,
            "pass_at_1": self.pass_at_1,
            "pass_at_k": {f"pass@{int(k)}": float(v) for k, v in sorted(self.pass_at_k.items())},
            "by_benchmark": {
                bname: dict(bmetrics) for bname, bmetrics in sorted(self.by_benchmark.items())
            },
            "rl_train_reward_mean": self.rl_train_reward_mean,
            "rl_reward_collapsed": self.rl_reward_collapsed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StageProxyMetrics":
        raw_pk = data.get("pass_at_k") or {}
        parsed_pk: dict[int, float] = {}
        if isinstance(raw_pk, Mapping):
            for k_raw, v_raw in raw_pk.items():
                k_str = str(k_raw).strip()
                if k_str.startswith("pass@"):
                    k_str = k_str[len("pass@") :]
                try:
                    parsed_pk[int(k_str)] = float(v_raw)
                except (TypeError, ValueError):
                    continue
        raw_by_bench = data.get("by_benchmark") or {}
        by_bench: dict[str, dict[str, Any]] = {}
        if isinstance(raw_by_bench, Mapping):
            for bname, bmetrics in raw_by_bench.items():
                if isinstance(bmetrics, Mapping):
                    by_bench[str(bname)] = dict(bmetrics)
        return cls(
            stage=data["stage"],
            checkpoint_id=str(data.get("checkpoint_id") or data["stage"]),
            val_ppl=float(data["val_ppl"]) if data.get("val_ppl") is not None else None,
            compile_at_1=float(data["compile_at_1"]),
            strict_compile_at_1=float(data["strict_compile_at_1"]),
            pass_at_1=float(data["pass_at_1"]),
            pass_at_k=parsed_pk,
            by_benchmark=by_bench,
            rl_train_reward_mean=(
                float(data["rl_train_reward_mean"])
                if data.get("rl_train_reward_mean") is not None
                else None
            ),
            rl_reward_collapsed=bool(data.get("rl_reward_collapsed", False)),
        )


@dataclass(frozen=True)
class ProxyAblationVerdict:
    """Complete Layer 5 proxy ablation progression verdict and contamination audit outcome."""

    passed: bool
    stages: tuple[StageProxyMetrics, ...]
    baseline_stage: ProxyStageName
    final_stage: ProxyStageName
    cpt_val_ppl_delta: float | None
    net_compile_at_1_gain: float
    net_strict_compile_at_1_gain: float
    net_pass_at_1_gain: float
    cpt_reduced_val_ppl: bool
    sft_improved_compile_at_1: bool
    net_gains_met: bool
    rlvr_non_regressive: bool
    contamination_anomaly_detected: bool
    memorization_spike_detected: bool
    leaked_training_docs: int
    failure_reasons: tuple[str, ...] = ()
    paired_mcnemar: dict[str, dict[str, Any]] = field(default_factory=dict)
    rl_difficulty_filter: dict[str, Any] = field(default_factory=dict)
    rl_training_telemetry: dict[str, Any] = field(default_factory=dict)
    cpt_annealing_telemetry: dict[str, Any] = field(default_factory=dict)
    sft_replay_telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "passed": self.passed,
            "passed_all_gates": self.passed,
            "baseline_stage": self.baseline_stage,
            "final_stage": self.final_stage,
            "cpt_val_ppl_delta": self.cpt_val_ppl_delta,
            "net_compile_at_1_gain": self.net_compile_at_1_gain,
            "net_strict_compile_at_1_gain": self.net_strict_compile_at_1_gain,
            "net_pass_at_1_gain": self.net_pass_at_1_gain,
            "gates": {
                "cpt_reduced_val_ppl": self.cpt_reduced_val_ppl,
                "sft_improved_compile_at_1": self.sft_improved_compile_at_1,
                "net_gains_met": self.net_gains_met,
                "rlvr_non_regressive": self.rlvr_non_regressive,
                "zero_contamination_anomaly": not self.contamination_anomaly_detected,
            },
            "contamination_anomaly_detected": self.contamination_anomaly_detected,
            "memorization_spike_detected": self.memorization_spike_detected,
            "leaked_training_docs": self.leaked_training_docs,
            "failure_reasons": list(self.failure_reasons),
            "stages": [s.to_dict() for s in self.stages],
        }
        if self.paired_mcnemar:
            out["paired_mcnemar"] = {k: dict(v) for k, v in sorted(self.paired_mcnemar.items())}
        if self.rl_difficulty_filter:
            out["rl_difficulty_filter"] = dict(self.rl_difficulty_filter)
        if self.rl_training_telemetry:
            out["rl_training_telemetry"] = dict(self.rl_training_telemetry)
        if self.cpt_annealing_telemetry:
            out["cpt_annealing_telemetry"] = dict(self.cpt_annealing_telemetry)
        if self.sft_replay_telemetry:
            out["sft_replay_telemetry"] = dict(self.sft_replay_telemetry)
        return out


def evaluate_stage_on_holdouts(
    stage: ProxyStageName,
    tasks: Sequence[HoldoutBenchmarkTask],
    completion_fn: Callable[[HoldoutBenchmarkTask], Sequence[str] | str] | None,
    pool: SnippetSandboxPool,
    *,
    batch_completion_fn: Callable[
        [Sequence[HoldoutBenchmarkTask]],
        Sequence[Sequence[str] | str] | Mapping[str, Sequence[str] | str],
    ]
    | None = None,
    predictions_out_path: Path | None = None,
    checkpoint_id: str = "",
    val_ppl: float | None = None,
    ks: Sequence[int] = (1,),
    rl_train_reward_mean: float | None = None,
    rl_reward_collapsed: bool = False,
) -> StageProxyMetrics:
    """Generate completions for holdout tasks and run Wasm-isolated compiler & unit-test verification.

    Supports both per-task `completion_fn` and vectorized `batch_completion_fn` (for vLLM or
    batched HF decoding). Optionally persists raw predictions to `predictions_out_path`.
    """
    if stage not in VALID_PROXY_STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {VALID_PROXY_STAGES}")
    if batch_completion_fn is None and completion_fn is None:
        raise ValueError("Either completion_fn or batch_completion_fn must be provided")

    predictions: dict[str, Sequence[str] | str] = {}
    if batch_completion_fn is not None:
        batch_out = batch_completion_fn(tasks)
        if isinstance(batch_out, Mapping):
            for task in tasks:
                predictions[task.task_id] = batch_out.get(task.task_id, "")
        else:
            seq_out = list(batch_out)
            if len(seq_out) != len(tasks):
                raise ValueError(
                    f"batch_completion_fn returned {len(seq_out)} completions for {len(tasks)} tasks"
                )
            for task, pred in zip(tasks, seq_out):
                predictions[task.task_id] = pred
    else:
        assert completion_fn is not None
        for task in tasks:
            predictions[task.task_id] = completion_fn(task)

    eval_report = evaluate_predictions(tasks, predictions, pool, ks=ks)

    if predictions_out_path is not None:
        report_by_tid = {tr.task_id: tr for tr in eval_report.task_reports}
        pred_rows: list[dict[str, Any]] = []
        for task in tasks:
            raw_pred = predictions.get(task.task_id, "")
            tr = report_by_tid.get(task.task_id)
            row_dict: dict[str, Any] = {
                "task_id": task.task_id,
                "benchmark": task.benchmark,
                "original_id": task.original_id,
            }
            if isinstance(raw_pred, Sequence) and not isinstance(raw_pred, (str, bytes, bytearray)):
                comp_list = [str(c) for c in raw_pred]
                row_dict["prediction"] = comp_list[0] if comp_list else ""
                row_dict["completions"] = comp_list
            else:
                row_dict["prediction"] = str(raw_pred)
            if tr is not None:
                row_dict["passed"] = bool(tr.pass_at_1 >= 0.5)
                row_dict["pass_at_1"] = float(tr.pass_at_1)
                row_dict["compile_at_1"] = float(tr.compile_at_1)
                row_dict["strict_compile_at_1"] = float(tr.strict_compile_at_1)
            pred_rows.append(row_dict)
        write_jsonl(predictions_out_path, pred_rows)

    by_bench_dict: dict[str, dict[str, Any]] = {}
    for bname, summary in sorted(eval_report.by_benchmark.items()):
        by_bench_dict[bname] = {
            "benchmark": summary.benchmark,
            "total_tasks": summary.total_tasks,
            "compile_at_1": summary.compile_at_1,
            "strict_compile_at_1": summary.strict_compile_at_1,
            "pass_at_1": summary.pass_at_1,
            "pass_at_k": {int(k): float(v) for k, v in sorted(summary.pass_at_k.items())},
        }

    return StageProxyMetrics(
        stage=stage,
        checkpoint_id=checkpoint_id or stage,
        val_ppl=val_ppl,
        compile_at_1=eval_report.compile_at_1,
        strict_compile_at_1=eval_report.strict_compile_at_1,
        pass_at_1=eval_report.pass_at_1,
        pass_at_k={int(k): float(v) for k, v in sorted(eval_report.pass_at_k.items())},
        by_benchmark=by_bench_dict,
        rl_train_reward_mean=rl_train_reward_mean,
        rl_reward_collapsed=rl_reward_collapsed,
    )


def compute_stage_paired_mcnemar_from_dir(
    ordered_stages: Sequence[StageProxyMetrics],
    stages_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Compute exact two-sided paired McNemar tests across stages from persisted `*_predictions.jsonl`."""
    outcomes_by_stage: dict[str, dict[str, bool]] = {}
    scores_by_stage: dict[str, dict[str, float]] = {}
    bench_by_task: dict[str, str] = {}

    for st in ordered_stages:
        pred_file = Path(stages_dir) / f"{st.stage}_predictions.jsonl"
        if not pred_file.is_file():
            continue
        try:
            rows = read_jsonl(pred_file)
        except Exception:
            continue
        st_out: dict[str, bool] = {}
        st_sc: dict[str, float] = {}
        for r in rows:
            tid = str(r.get("task_id") or "").strip()
            if not tid:
                continue
            if "passed" in r:
                st_out[tid] = bool(r["passed"])
                st_sc[tid] = float(r.get("pass_at_1", 1.0 if st_out[tid] else 0.0))
            elif "pass_at_1" in r:
                sc = float(r["pass_at_1"])
                st_out[tid] = sc >= 0.5
                st_sc[tid] = sc
            if r.get("benchmark"):
                bench_by_task.setdefault(tid, str(r["benchmark"]))
        if st_out:
            outcomes_by_stage[st.stage] = st_out
            scores_by_stage[st.stage] = st_sc

    results: dict[str, dict[str, Any]] = {}
    stage_names = [s.stage for s in ordered_stages if s.stage in outcomes_by_stage]
    pairs_to_test: list[tuple[str, str]] = []
    for idx in range(len(stage_names) - 1):
        pairs_to_test.append((stage_names[idx], stage_names[idx + 1]))
    if len(stage_names) >= 2:
        base_final = (stage_names[0], stage_names[-1])
        if base_final not in pairs_to_test:
            pairs_to_test.append(base_final)

    for st_a, st_b in pairs_to_test:
        try:
            mc = paired_mcnemar_test(
                outcomes_by_stage[st_a],
                outcomes_by_stage[st_b],
                benchmark_by_task=bench_by_task,
                scores_a=scores_by_stage[st_a],
                scores_b=scores_by_stage[st_b],
                label_a=STAGE_DISPLAY_LABELS.get(st_a, st_a),
                label_b=STAGE_DISPLAY_LABELS.get(st_b, st_b),
            )
            results[f"{st_a}_vs_{st_b}"] = mc.to_dict()
        except ValueError:
            continue
    return results


def evaluate_ablation_progression(
    stages: Sequence[StageProxyMetrics],
    *,
    min_compile_gain: float = 0.05,
    min_pass_gain: float = 0.02,
    max_rlvr_regression: float = 0.01,
    require_val_ppl: bool = True,
    holdout_tasks: Sequence[HoldoutBenchmarkTask] = (),
    training_texts: Sequence[str] = (),
    decontam_index: HoldoutDecontamIndex | None = None,
    paired_mcnemar: Mapping[str, Mapping[str, Any]] | None = None,
    rl_difficulty_filter: Mapping[str, Any] | None = None,
    rl_training_telemetry: Mapping[str, Any] | None = None,
    cpt_annealing_telemetry: Mapping[str, Any] | None = None,
    sft_replay_telemetry: Mapping[str, Any] | None = None,
) -> ProxyAblationVerdict:
    """Verify `QUALITY_ASSURANCE.md` Layer 5 acceptance criteria and contamination anomalies."""
    if len(stages) < 2:
        raise ValueError(f"Expected at least 2 ablation stages (baseline + trained), got {len(stages)}")

    stage_map: dict[ProxyStageName, StageProxyMetrics] = {}
    for item in stages:
        if item.stage in stage_map:
            raise ValueError(f"Duplicate stage {item.stage!r} in ablation progression")
        stage_map[item.stage] = item

    if "baseline" not in stage_map:
        raise ValueError("Ablation progression must include a 'baseline' StageProxyMetrics entry")

    ordered_stages = tuple(
        stage_map[sname] for sname in VALID_PROXY_STAGES if sname in stage_map
    )
    baseline = stage_map["baseline"]
    final = ordered_stages[-1]
    plus_cpt = stage_map.get("plus_cpt")
    plus_sft = (
        stage_map.get("plus_sft")
        or stage_map.get("cpt_plus_sft")
        or stage_map.get("sft_only")
    )
    plus_rlvr = stage_map.get("plus_rlvr")

    failures: list[str] = []

    # 1. CPT `val_ppl` reduction check (`plus_cpt.val_ppl < baseline.val_ppl` when `plus_cpt` is present)
    cpt_val_ppl_delta: float | None = None
    cpt_reduced_val_ppl = True
    if plus_cpt is not None:
        if plus_cpt.val_ppl is not None and baseline.val_ppl is not None:
            cpt_val_ppl_delta = plus_cpt.val_ppl - baseline.val_ppl
            if not (plus_cpt.val_ppl < baseline.val_ppl):
                cpt_reduced_val_ppl = False
                failures.append(
                    f"CPT failed to reduce rl_val perplexity: plus_cpt.val_ppl={plus_cpt.val_ppl:.4f} "
                    f">= baseline.val_ppl={baseline.val_ppl:.4f}"
                )
        elif require_val_ppl:
            cpt_reduced_val_ppl = False
            failures.append(
                "Missing val_ppl on baseline or plus_cpt while require_val_ppl=True"
            )

    # 2. SFT `compile@1` jump (`plus_sft.compile_at_1 >= baseline.compile_at_1 + min_compile_gain`)
    sft_target_stage = plus_sft if plus_sft is not None else final
    sft_compile_gain = sft_target_stage.compile_at_1 - baseline.compile_at_1
    sft_improved_compile_at_1 = (sft_compile_gain + _FLOAT_GATE_EPS) >= min_compile_gain
    if not sft_improved_compile_at_1:
        failures.append(
            f"{sft_target_stage.stage} compile@1 gain ({sft_compile_gain:+.4f}) is below "
            f"min_compile_gain ({min_compile_gain:+.4f})"
        )

    # 3. Net end-to-end `compile@1` and `pass@1` gains (`final` vs `baseline`)
    net_compile_gain = final.compile_at_1 - baseline.compile_at_1
    net_strict_compile_gain = final.strict_compile_at_1 - baseline.strict_compile_at_1
    net_pass_gain = final.pass_at_1 - baseline.pass_at_1
    net_gains_met = (
        net_compile_gain > 0.0
        and (net_pass_gain + _FLOAT_GATE_EPS) >= min_pass_gain
    )
    if net_compile_gain <= 0.0:
        failures.append(
            f"Final stage ({final.stage}) did not achieve positive net compile@1 gain "
            f"({net_compile_gain:+.4f})"
        )
    if (net_pass_gain + _FLOAT_GATE_EPS) < min_pass_gain:
        failures.append(
            f"Final stage ({final.stage}) net pass@1 gain ({net_pass_gain:+.4f}) is below "
            f"min_pass_gain ({min_pass_gain:+.4f})"
        )

    # 4. RLVR stability & non-regression check
    rlvr_non_regressive = True
    if plus_rlvr is not None:
        if plus_rlvr.rl_reward_collapsed:
            rlvr_non_regressive = False
            failures.append("RLVR training reward collapsed (plus_rlvr.rl_reward_collapsed=True)")
        prev_ref = plus_sft if plus_sft is not None else (plus_cpt if plus_cpt is not None else baseline)
        if (plus_rlvr.pass_at_1 + _FLOAT_GATE_EPS) < (prev_ref.pass_at_1 - max_rlvr_regression):
            rlvr_non_regressive = False
            failures.append(
                f"RLVR pass@1 ({plus_rlvr.pass_at_1:.4f}) regressed by more than "
                f"{max_rlvr_regression:.4f} vs {prev_ref.stage} ({prev_ref.pass_at_1:.4f})"
            )

    # 5. Contamination / Memorization Anomaly Check
    active_index = decontam_index
    if active_index is None and training_texts and holdout_tasks:
        active_index = HoldoutDecontamIndex.build(holdout_tasks, run_moon_fmt=False)

    leaked_docs = 0
    if active_index is not None and training_texts:
        for doc_idx, doc_text in enumerate(training_texts):
            hits = active_index.audit_code_text(doc_text, rel_path=f"train_{doc_idx}.mbt")
            if not hits and ("```" in doc_text or "~~~" in doc_text):
                hits = active_index.audit_code_text(doc_text, rel_path=f"train_{doc_idx}.md")
            if hits:
                leaked_docs += 1

    if leaked_docs > 0:
        failures.append(
            f"Contamination leak detected: {leaked_docs} training document(s) matched locked holdout benchmarks"
        )

    memorization_spike = False
    if plus_cpt is not None and plus_cpt.val_ppl is not None:
        cpt_mceval_p1 = plus_cpt.benchmark_pass_at_1("mceval_hard")
        if cpt_mceval_p1 is None:
            cpt_mceval_p1 = plus_cpt.pass_at_1
        base_mceval_p1 = baseline.benchmark_pass_at_1("mceval_hard")
        base_low = baseline.pass_at_1 < 0.05 or (
            base_mceval_p1 is not None and base_mceval_p1 < 0.05
        )
        if plus_cpt.val_ppl < 1.05 and cpt_mceval_p1 > 0.85 and base_low:
            memorization_spike = True
            failures.append(
                f"Suspicious pre-SFT CPT memorization spike detected: plus_cpt.val_ppl={plus_cpt.val_ppl:.4f} "
                f"(< 1.05) and mceval_hard pass@1={cpt_mceval_p1:.4f} (> 0.85) from < 0.05 baseline"
            )

    contamination_anomaly = (leaked_docs > 0) or memorization_spike

    passed = (
        cpt_reduced_val_ppl
        and sft_improved_compile_at_1
        and net_gains_met
        and rlvr_non_regressive
        and not contamination_anomaly
    )

    return ProxyAblationVerdict(
        passed=passed,
        stages=ordered_stages,
        baseline_stage="baseline",
        final_stage=final.stage,
        cpt_val_ppl_delta=cpt_val_ppl_delta,
        net_compile_at_1_gain=net_compile_gain,
        net_strict_compile_at_1_gain=net_strict_compile_gain,
        net_pass_at_1_gain=net_pass_gain,
        cpt_reduced_val_ppl=cpt_reduced_val_ppl,
        sft_improved_compile_at_1=sft_improved_compile_at_1,
        net_gains_met=net_gains_met,
        rlvr_non_regressive=rlvr_non_regressive,
        contamination_anomaly_detected=contamination_anomaly,
        memorization_spike_detected=memorization_spike,
        leaked_training_docs=leaked_docs,
        failure_reasons=tuple(failures),
        paired_mcnemar={k: dict(v) for k, v in (paired_mcnemar or {}).items()},
        rl_difficulty_filter=dict(rl_difficulty_filter or {}),
        rl_training_telemetry=dict(rl_training_telemetry or {}),
        cpt_annealing_telemetry=dict(cpt_annealing_telemetry or {}),
        sft_replay_telemetry=dict(sft_replay_telemetry or {}),
    )


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def _fmt_delta_pct(val: float) -> str:
    return f"{val * 100.0:+.2f}pp"


def _fmt_pct_with_delta(val: float | None, base: float | None) -> str:
    if val is None:
        return "—"
    if base is None:
        return _fmt_pct(val)
    return f"{val * 100.0:.2f}% ({(val - base) * 100.0:+.2f}pp)"


def _fmt_ppl(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}"


def _fmt_ppl_with_delta(val: float | None, base: float | None) -> str:
    if val is None:
        return "—"
    if base is None:
        return _fmt_ppl(val)
    return f"{val:.2f} ({val - base:+.2f})"


def render_proxy_ablation_markdown(verdict: ProxyAblationVerdict) -> str:
    """Render a GitHub-Flavored Markdown report showing both absolute scores and deltas vs Baseline."""
    status_str = "PASS" if verdict.passed else "FAIL"
    baseline = verdict.stages[0]
    final = verdict.stages[-1]
    base_he = baseline.benchmark_pass_at_1("humaneval")
    base_mbpp = baseline.benchmark_pass_at_1("mbpp")
    base_mc = baseline.benchmark_pass_at_1("mceval_hard")

    lines: list[str] = [
        "# Layer 5 Proxy Ablation Report",
        "",
        f"- **Overall Verdict**: **{status_str}**",
        f"- **Base Model**: `{baseline.checkpoint_id}`",
        f"- **Progression**: `{STAGE_DISPLAY_LABELS.get(verdict.baseline_stage, verdict.baseline_stage)}` "
        f"-> `{STAGE_DISPLAY_LABELS.get(verdict.final_stage, verdict.final_stage)}`",
        "",
        "## 4-Stage Holdout & Perplexity Comparison (Absolute & Δ vs Baseline)",
        "",
        "| Stage | Checkpoint | `val_ppl` | `compile@1` | `strict_compile@1` | `pass@1` | "
        "HumanEval `pass@1` | MBPP `pass@1` | McEval-Hard `pass@1` |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for s in verdict.stages:
        label = STAGE_DISPLAY_LABELS.get(s.stage, s.stage)
        he_p1 = s.benchmark_pass_at_1("humaneval")
        mbpp_p1 = s.benchmark_pass_at_1("mbpp")
        mc_p1 = s.benchmark_pass_at_1("mceval_hard")
        if s.stage == "baseline":
            lines.append(
                f"| **{label}** | `{s.checkpoint_id}` | {_fmt_ppl(s.val_ppl)} | "
                f"{_fmt_pct(s.compile_at_1)} | {_fmt_pct(s.strict_compile_at_1)} | {_fmt_pct(s.pass_at_1)} | "
                f"{_fmt_pct(he_p1)} | {_fmt_pct(mbpp_p1)} | {_fmt_pct(mc_p1)} |"
            )
        else:
            lines.append(
                f"| **{label}** | `{s.checkpoint_id}` | {_fmt_ppl_with_delta(s.val_ppl, baseline.val_ppl)} | "
                f"{_fmt_pct_with_delta(s.compile_at_1, baseline.compile_at_1)} | "
                f"{_fmt_pct_with_delta(s.strict_compile_at_1, baseline.strict_compile_at_1)} | "
                f"{_fmt_pct_with_delta(s.pass_at_1, baseline.pass_at_1)} | "
                f"{_fmt_pct_with_delta(he_p1, base_he)} | "
                f"{_fmt_pct_with_delta(mbpp_p1, base_mbpp)} | "
                f"{_fmt_pct_with_delta(mc_p1, base_mc)} |"
            )

    def _bench_delta(bname: str) -> str:
        b0 = baseline.benchmark_pass_at_1(bname)
        b1 = final.benchmark_pass_at_1(bname)
        if b0 is None or b1 is None:
            return "—"
        return _fmt_delta_pct(b1 - b0)

    ppl_delta_str = (
        f"{verdict.cpt_val_ppl_delta:+.2f} (CPT)"
        if verdict.cpt_val_ppl_delta is not None
        else "—"
    )
    lines.append(
        f"| **Net Delta (`{STAGE_DISPLAY_LABELS.get(final.stage, final.stage)} - Baseline`)** | — | "
        f"{ppl_delta_str} | {_fmt_delta_pct(verdict.net_compile_at_1_gain)} | "
        f"{_fmt_delta_pct(verdict.net_strict_compile_at_1_gain)} | "
        f"{_fmt_delta_pct(verdict.net_pass_at_1_gain)} | "
        f"{_bench_delta('humaneval')} | {_bench_delta('mbpp')} | {_bench_delta('mceval_hard')} |"
    )

    lines.extend(
        [
            "",
            "## Quality Assurance Gate Checklist",
            "",
            f"- [{'x' if verdict.cpt_reduced_val_ppl else ' '}] "
            f"**CPT Reduced `rl_val` Perplexity**: `{'PASS' if verdict.cpt_reduced_val_ppl else 'FAIL'}`",
            f"- [{'x' if verdict.sft_improved_compile_at_1 else ' '}] "
            f"**SFT Improved `compile@1`**: `{'PASS' if verdict.sft_improved_compile_at_1 else 'FAIL'}`",
            f"- [{'x' if verdict.net_gains_met else ' '}] "
            f"**Positive Net `compile@1` & `pass@1` Gains**: `{'PASS' if verdict.net_gains_met else 'FAIL'}` "
            f"(`compile@1` {_fmt_delta_pct(verdict.net_compile_at_1_gain)}, "
            f"`pass@1` {_fmt_delta_pct(verdict.net_pass_at_1_gain)})",
            f"- [{'x' if verdict.rlvr_non_regressive else ' '}] "
            f"**RLVR Non-Regressive & Stable Reward**: `{'PASS' if verdict.rlvr_non_regressive else 'FAIL'}`",
            f"- [{'x' if not verdict.contamination_anomaly_detected else ' '}] "
            f"**Zero Contamination / Memorization Anomaly**: "
            f"`{'PASS' if not verdict.contamination_anomaly_detected else 'FAIL'}` "
            f"(`leaked_training_docs={verdict.leaked_training_docs}`, "
            f"`memorization_spike={verdict.memorization_spike_detected}`)",
        ]
    )

    if verdict.paired_mcnemar:
        lines.extend(
            [
                "",
                "## Paired Exact McNemar Significance",
                "",
                "| Comparison | Tasks (`n`) | `n01` (B-only) | `n10` (A-only) | Δ `pass@1` | Two-Sided Exact `p` | McEval-Hard Δ (`p`) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for comp_key, mc_dict in sorted(verdict.paired_mcnemar.items()):
            ov = mc_dict.get("overall") if isinstance(mc_dict, Mapping) else None
            if not isinstance(ov, Mapping):
                continue
            lbl_a = str(mc_dict.get("label_a") or comp_key)
            lbl_b = str(mc_dict.get("label_b") or "")
            comp_lbl = f"{lbl_a} → {lbl_b}" if lbl_b else comp_key
            n_tot = int(ov.get("total_paired_tasks", ov.get("n_tasks", 0)))
            n01 = int(ov.get("n01_b_only", 0))
            n10 = int(ov.get("n10_a_only", 0))
            delta_raw = ov.get("delta_mean_pass_at_1")
            if delta_raw is None:
                delta_raw = ov.get("delta_pass_rate", ov.get("delta_rate", 0.0))
            delta_p = float(delta_raw)
            pval = float(ov.get("exact_p_value", ov.get("p_value", 1.0)))
            by_b = mc_dict.get("by_benchmark")
            mc_cell = "—"
            if isinstance(by_b, Mapping) and isinstance(by_b.get("mceval_hard"), Mapping):
                mc_entry = by_b["mceval_hard"]
                mc_delta_raw = mc_entry.get("delta_mean_pass_at_1")
                if mc_delta_raw is None:
                    mc_delta_raw = mc_entry.get("delta_pass_rate", mc_entry.get("delta_rate", 0.0))
                mc_delta = float(mc_delta_raw)
                mc_p = float(mc_entry.get("exact_p_value", mc_entry.get("p_value", 1.0)))
                mc_cell = f"{_fmt_delta_pct(mc_delta)} (`{mc_p:.4g}`)"
            lines.append(
                f"| `{comp_lbl}` | {n_tot} | {n01} | {n10} | {_fmt_delta_pct(delta_p)} | `{pval:.4g}` | {mc_cell} |"
            )

    if verdict.failure_reasons:
        lines.extend(["", "## Failure Diagnostics", ""])
        for reason in verdict.failure_reasons:
            lines.append(f"- {reason}")

    return "\n".join(lines) + "\n"


def render_baseline_summary_markdown(
    baselines: Sequence[StageProxyMetrics],
    *,
    title: str = "MoonBit 1.0 Holdout Baseline Evaluation",
) -> str:
    """Render a side-by-side Markdown table comparing one or more base models before training."""
    lines: list[str] = [
        f"# {title}",
        "",
        "| Base Model | Tasks | `val_ppl` | `compile@1` | `strict_compile@1` | `pass@1` | "
        "HumanEval `pass@1` | MBPP `pass@1` | McEval-Hard `pass@1` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in baselines:
        total_tasks = sum(
            int(b.get("total_tasks", 0))
            for b in s.by_benchmark.values()
            if isinstance(b, Mapping)
        )
        lines.append(
            f"| `{s.checkpoint_id}` | {total_tasks} | {_fmt_ppl(s.val_ppl)} | "
            f"{_fmt_pct(s.compile_at_1)} | {_fmt_pct(s.strict_compile_at_1)} | {_fmt_pct(s.pass_at_1)} | "
            f"{_fmt_pct(s.benchmark_pass_at_1('humaneval'))} | "
            f"{_fmt_pct(s.benchmark_pass_at_1('mbpp'))} | "
            f"{_fmt_pct(s.benchmark_pass_at_1('mceval_hard'))} |"
        )
    return "\n".join(lines) + "\n"


def render_multi_model_comparison_markdown(
    model_verdicts: Mapping[str, ProxyAblationVerdict],
    *,
    title: str = "Multi-Model Corpus Effectiveness Comparison (Absolute & Δ vs Baseline)",
) -> str:
    """Render a side-by-side comparison proving corpus gains generalize across model families."""
    lines: list[str] = [
        f"# {title}",
        "",
        "| Model | `val_ppl` (Base → Final) | `compile@1` (Base → Final, Δ) | "
        "`strict_compile@1` (Base → Final, Δ) | `pass@1` (Base → Final, Δ) | "
        "HumanEval `pass@1` | MBPP `pass@1` | McEval-Hard `pass@1` | Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for model_name, verdict in model_verdicts.items():
        base = verdict.stages[0]
        final = verdict.stages[-1]

        def _pair(b_val: float | None, f_val: float | None) -> str:
            if b_val is None or f_val is None:
                return "—"
            return f"{_fmt_pct(b_val)} → {_fmt_pct(f_val)} ({_fmt_delta_pct(f_val - b_val)})"

        ppl_cell = (
            f"{_fmt_ppl(base.val_ppl)} → {_fmt_ppl(final.val_ppl)} "
            f"({final.val_ppl - base.val_ppl:+.2f})"
            if base.val_ppl is not None and final.val_ppl is not None
            else f"{_fmt_ppl(base.val_ppl)} → {_fmt_ppl(final.val_ppl)}"
        )
        lines.append(
            f"| `{model_name}` | {ppl_cell} | "
            f"{_pair(base.compile_at_1, final.compile_at_1)} | "
            f"{_pair(base.strict_compile_at_1, final.strict_compile_at_1)} | "
            f"{_pair(base.pass_at_1, final.pass_at_1)} | "
            f"{_pair(base.benchmark_pass_at_1('humaneval'), final.benchmark_pass_at_1('humaneval'))} | "
            f"{_pair(base.benchmark_pass_at_1('mbpp'), final.benchmark_pass_at_1('mbpp'))} | "
            f"{_pair(base.benchmark_pass_at_1('mceval_hard'), final.benchmark_pass_at_1('mceval_hard'))} | "
            f"**{'PASS' if verdict.passed else 'FAIL'}** |"
        )
    return "\n".join(lines) + "\n"


def write_baseline_reports(
    metrics: StageProxyMetrics,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write `baseline_table.md` and `baseline_report.json` (UTF-8 no BOM, LF)."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "baseline_table.md"
    json_path = out / "baseline_report.json"

    write_text_lf_nobom(md_path, render_baseline_summary_markdown([metrics]))
    write_text_lf_nobom(
        json_path,
        json.dumps(metrics.to_dict(), ensure_ascii=False, indent=2) + "\n",
    )
    return md_path, json_path


def write_proxy_ablation_reports(
    verdict: ProxyAblationVerdict,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write `proxy_ablation_table.md` and `proxy_ablation_report.json` (UTF-8 no BOM, LF)."""
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "proxy_ablation_table.md"
    json_path = out / "proxy_ablation_report.json"

    write_text_lf_nobom(md_path, render_proxy_ablation_markdown(verdict))
    write_text_lf_nobom(
        json_path,
        json.dumps(verdict.to_dict(), ensure_ascii=False, indent=2) + "\n",
    )
    return md_path, json_path


VALID_GRPO_LOSS_TYPES: frozenset[str] = frozenset(
    {"grpo", "cispo", "dr_grpo", "dapo", "bnpo"}
)
VALID_GRPO_SCALE_REWARDS: frozenset[str] = frozenset(
    {"group", "batch", "none", "true", "false"}
)
VALID_CPT_ANNEAL_SCHEDULERS: frozenset[str] = frozenset({"linear", "cosine"})
CISPO_DEFAULT_EPSILON_HIGH: float = 5.0
LIGER_INCOMPATIBLE_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen3_5", "qwen3_5_moe", "gemma4"}
)
_FROZEN_AUX_SUBMODULE_NAMES: frozenset[str] = frozenset(
    {
        "visual",
        "vision_tower",
        "vision_model",
        "audio_tower",
        "multi_modal_projector",
        "mtp",
    }
)
_STANDARD_LORA_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_GATED_DELTANET_LORA_PROJECTIONS: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
)
_ALL_LANGUAGE_LORA_PROJECTIONS: tuple[str, ...] = (
    _STANDARD_LORA_PROJECTIONS + _GATED_DELTANET_LORA_PROJECTIONS
)
_FORBIDDEN_LORA_LEAVES: frozenset[str] = frozenset({"lm_head", "embed_tokens"})


def _safe_apply_chat_template(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tokenize: bool = False,
    add_generation_prompt: bool = True,
    enable_thinking: bool | None = None,
) -> str:
    """Safely invoke `tokenizer.apply_chat_template(...)`.

    - When `enable_thinking is None` (default), omits the `enable_thinking` kwarg completely so
      existing chat templates (including Qwen3 default behavior) remain 100% backward-compatible.
    - When `enable_thinking` is explicitly `True` or `False`, passes `enable_thinking=<bool>`
      with graceful `TypeError` fallback for older/custom tokenizers that reject the kwarg.
    """
    norm_msgs = [
        {
            "role": str(m.get("role", "user")).strip().lower(),
            "content": str(m.get("content", "")),
        }
        for m in messages
    ]
    if enable_thinking is None:
        return str(
            tokenizer.apply_chat_template(
                norm_msgs,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
            )
        )
    try:
        return str(
            tokenizer.apply_chat_template(
                norm_msgs,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=bool(enable_thinking),
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                norm_msgs,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
            )
        )


def _extract_model_types_and_archs(cfg: Any, model: Any = None) -> tuple[set[str], list[str]]:
    model_types: set[str] = set()
    archs: list[str] = []
    configs: list[Any] = []
    if cfg is not None:
        configs.append(cfg)
    if model is not None:
        m_cfg = getattr(model, "config", None)
        if m_cfg is not None:
            configs.append(m_cfg)
        base_m = getattr(model, "base_model", None)
        if base_m is not None:
            bm_cfg = getattr(base_m, "config", None)
            if bm_cfg is not None:
                configs.append(bm_cfg)
    for c in configs:
        mt = getattr(c, "model_type", None)
        if isinstance(mt, str) and mt.strip():
            model_types.add(mt.strip().lower())
        text_cfg = getattr(c, "text_config", None)
        if text_cfg is not None:
            t_mt = getattr(text_cfg, "model_type", None)
            if isinstance(t_mt, str) and t_mt.strip():
                model_types.add(t_mt.strip().lower())
        raw_archs = getattr(c, "architectures", None)
        if isinstance(raw_archs, (list, tuple)):
            for a in raw_archs:
                if a:
                    archs.append(str(a))
    if model is not None:
        cls_name = type(model).__name__
        if cls_name:
            archs.append(cls_name)
    return model_types, archs


def _is_vlm_or_conditional_generation_config(cfg: Any) -> bool:
    model_types, archs = _extract_model_types_and_archs(cfg)
    if any("ForConditionalGeneration" in a for a in archs):
        return True
    if any(
        mt in LIGER_INCOMPATIBLE_MODEL_TYPES or mt.startswith("qwen3_5")
        for mt in model_types
    ):
        return True
    return False


def _freeze_non_language_submodules(model: Any) -> int:
    """Freeze all parameters inside multimodal / auxiliary subtrees (`visual`, `vision_tower`,
    `vision_model`, `audio_tower`, `multi_modal_projector`, `mtp`) immediately after loading.
    """
    frozen_ids: set[int] = set()

    def _freeze_param(p: Any) -> None:
        pid = id(p)
        if pid in frozen_ids:
            return
        if hasattr(p, "requires_grad_") and callable(p.requires_grad_):
            p.requires_grad_(False)
            frozen_ids.add(pid)
        elif hasattr(p, "requires_grad"):
            try:
                p.requires_grad = False
                frozen_ids.add(pid)
            except Exception:
                pass

    if hasattr(model, "named_parameters") and callable(model.named_parameters):
        try:
            for name, param in model.named_parameters():
                parts = str(name).split(".")
                if any(part in _FROZEN_AUX_SUBMODULE_NAMES for part in parts):
                    _freeze_param(param)
        except Exception:
            pass

    roots = [model]
    inner = getattr(model, "model", None)
    if inner is not None:
        roots.append(inner)
    for root in roots:
        for attr in _FROZEN_AUX_SUBMODULE_NAMES:
            sub = getattr(root, attr, None)
            if sub is None:
                continue
            if hasattr(sub, "requires_grad_") and callable(sub.requires_grad_):
                try:
                    sub.requires_grad_(False)
                except Exception:
                    pass
            if hasattr(sub, "parameters") and callable(sub.parameters):
                try:
                    for param in sub.parameters():
                        _freeze_param(param)
                except Exception:
                    pass
    return len(frozen_ids)


def _load_pretrained_text_or_vlm_model(
    model_path: str,
    transformers: Any,
    **kwargs: Any,
) -> Any:
    """Load a causal LM or multimodal `ForConditionalGeneration` shell (`Qwen3.5`, `Gemma 4`),
    routing `ForConditionalGeneration` architectures to `AutoModelForImageTextToText` (with
    `AutoModelForVision2Seq` / `AutoModelForCausalLM` fallbacks) and immediately freezing any
    non-language submodules (`visual`, `vision_tower`, `mtp`, etc.).
    """
    cfg = None
    auto_cfg_cls = getattr(transformers, "AutoConfig", None)
    if auto_cfg_cls is not None and hasattr(auto_cfg_cls, "from_pretrained"):
        try:
            cfg = auto_cfg_cls.from_pretrained(
                model_path,
                trust_remote_code=bool(kwargs.get("trust_remote_code", True)),
            )
        except Exception:
            cfg = None

    is_vlm = _is_vlm_or_conditional_generation_config(cfg)
    if is_vlm:
        loader_names = (
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForCausalLM",
        )
    else:
        loader_names = (
            "AutoModelForCausalLM",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
        )

    loaders = [
        getattr(transformers, name)
        for name in loader_names
        if hasattr(transformers, name) and getattr(transformers, name) is not None
    ]
    if not loaders:
        raise RuntimeError(
            "No supported transformers AutoModel loader found "
            f"(checked {loader_names!r})."
        )

    model = None
    last_val_err: Exception | None = None
    for idx, loader_cls in enumerate(loaders):
        try:
            model = loader_cls.from_pretrained(model_path, **kwargs)
            break
        except ValueError as exc:
            last_val_err = exc
            if idx + 1 < len(loaders):
                continue
            raise
    if model is None:
        if last_val_err is not None:
            raise last_val_err
        raise RuntimeError(f"Failed to load pretrained model from {model_path!r}")

    _freeze_non_language_submodules(model)
    return model


def should_enable_liger_kernel(
    *,
    has_liger: bool,
    disable_liger: bool = False,
    model_config: Any = None,
    model: Any = None,
) -> tuple[bool, str | None]:
    """Return `(enable_liger, skip_reason)` enforcing safety guardrails for hybrid/VLM models."""
    if not has_liger:
        return False, None
    if disable_liger:
        return False, "explicitly disabled via --disable-liger"
    model_types, archs = _extract_model_types_and_archs(model_config, model=model)
    bad_types = sorted(
        mt
        for mt in model_types
        if mt in LIGER_INCOMPATIBLE_MODEL_TYPES or mt.startswith("qwen3_5")
    )
    if bad_types:
        return (
            False,
            f"model_type={bad_types!r} uses hybrid/multimodal layers incompatible with Liger fused kernels",
        )
    bad_archs = [a for a in archs if "ForConditionalGeneration" in a]
    if bad_archs:
        return (
            False,
            f"architecture {bad_archs[0]!r} (ForConditionalGeneration) is incompatible with Liger fused kernels",
        )
    return True, None


def _copy_auxiliary_model_files(
    base_model_path: str,
    merged_dir: Path,
    transformers: Any = None,
    *,
    is_multimodal: bool = False,
) -> list[str]:
    """Ensure `merged_dir` contains `config.json`, `tokenizer*`, `*processor*`, `chat_template*`,
    and `generation_config.json` so vLLM / HF load the merged directory cleanly.
    """
    copied: list[str] = []
    base_dir = Path(base_model_path)
    if base_dir.is_dir():
        patterns = (
            "config.json",
            "generation_config.json",
            "tokenizer*",
            "*processor*.json",
            "chat_template*",
            "vocab.*",
            "merges.txt",
            "special_tokens_map.json",
            "added_tokens.json",
        )
        for pat in patterns:
            for src_file in sorted(base_dir.glob(pat)):
                if not src_file.is_file():
                    continue
                dst_file = merged_dir / src_file.name
                if not dst_file.exists():
                    shutil.copy2(src_file, dst_file)
                    copied.append(src_file.name)

    has_processor_json = any(merged_dir.glob("*processor*.json"))
    if (
        is_multimodal
        and not has_processor_json
        and transformers is not None
        and hasattr(transformers, "AutoProcessor")
    ):
        try:
            proc = transformers.AutoProcessor.from_pretrained(
                base_model_path, trust_remote_code=True
            )
            if hasattr(proc, "save_pretrained"):
                proc.save_pretrained(str(merged_dir))
                copied.append("AutoProcessor")
        except Exception:
            pass
    return copied


@dataclass(frozen=True)
class ProxyTrainingConfig:
    """Configuration for 1.5B–12B LoRA CPT -> LoRA SFT -> GRPO/CISPO RLVR ablation on Linux GPUs."""

    base_model: str = "Qwen/Qwen2.5-Coder-1.5B"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] | None = None
    cpt_max_steps: int = 200
    cpt_filter_tier: str | None = None
    cpt_anneal_steps: int = 0
    cpt_anneal_learning_rate: float | None = None
    cpt_anneal_scheduler: str = "linear"
    cpt_anneal_tier: str = "tier1_verified"
    cpt_anneal_include_docs: bool = False
    cpt_anneal_replay_ratio: float | None = None
    cpt_anneal_fim_rate: float | None = None
    sft_max_steps: int = 200
    rlvr_max_steps: int = 60
    learning_rate: float = 2e-4
    rlvr_learning_rate: float = 5e-6
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    bf16: bool = True
    fp16: bool = True
    load_in_4bit: bool = False
    grpo_load_in_4bit: bool = False
    grpo_optim: str | None = None
    grpo_grad_accum: int | None = None
    grpo_loss_type: str = "grpo"
    grpo_beta: float | None = None
    grpo_num_iterations: int = 1
    grpo_epsilon: float | None = None
    grpo_epsilon_high: float | None = None
    grpo_scale_rewards: str | None = None
    grpo_mask_truncated_completions: bool = False
    grpo_cast_lm_head_to_fp32: bool = False
    grpo_filter_zero_std_groups: bool = False
    rl_pass_rate_manifest: Path | None = None
    rl_min_pass_rate: float | None = None
    rl_max_pass_rate: float | None = None
    gradient_checkpointing: bool = False
    max_eval_tasks: int | None = None
    eval_batch_size: int = 16
    eval_num_samples: int = 1
    eval_temperature: float = 0.0
    use_vllm_eval: bool = True
    vllm_gpu_memory_utilization: float = 0.75
    vllm_enforce_eager: bool = False
    use_vllm_grpo: bool = False
    grpo_vllm_mode: str = "colocate"
    grpo_vllm_gpu_memory_utilization: float = 0.35
    max_seq_length: int = 2048
    max_new_tokens: int = 512
    grpo_max_completion_length: int | None = None
    fim_rate: float = 0.5
    auto_disable_fim_without_native_tokens: bool = True
    pack_cpt_sequences: bool = True
    replay_ratio: float = 0.20
    grpo_num_generations: int = 4
    skip_cpt: bool = False
    baseline_use_chat_template: bool = False
    merge_cpt_before_sft: bool = False
    merged_cache_dir: Path | None = None
    merge_lora_scale: float = 1.0
    disable_liger: bool = False
    enable_thinking: bool | None = None
    sft_replay_jsonl: Path | None = None
    sft_replay_ratio: float = 0.0
    save_steps: int = 0
    cpt_save_steps: int | None = None
    sft_save_steps: int | None = None
    rlvr_save_steps: int | None = None
    save_total_limit: int = 2
    resume: bool = True
    skip_post_train_decontam: bool = False
    sandbox_pool_size: int = 0
    mooncakes_cache_dir: Path | None = None
    allowed_external_deps: tuple[str, ...] | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.mooncakes_cache_dir is not None and not isinstance(self.mooncakes_cache_dir, Path):
            object.__setattr__(
                self,
                "mooncakes_cache_dir",
                Path(str(self.mooncakes_cache_dir)),
            )
        if self.allowed_external_deps is not None and not isinstance(self.allowed_external_deps, tuple):
            raw_allowed = (
                self.allowed_external_deps.split(",")
                if isinstance(self.allowed_external_deps, str)
                else self.allowed_external_deps
            )
            object.__setattr__(
                self,
                "allowed_external_deps",
                tuple(str(d).strip() for d in raw_allowed if str(d).strip()),
            )
        if self.merged_cache_dir is not None and not isinstance(self.merged_cache_dir, Path):
            object.__setattr__(
                self,
                "merged_cache_dir",
                Path(str(self.merged_cache_dir)),
            )
        if self.sft_replay_jsonl is not None and not isinstance(self.sft_replay_jsonl, Path):
            object.__setattr__(
                self,
                "sft_replay_jsonl",
                Path(str(self.sft_replay_jsonl)),
            )
        if self.cpt_filter_tier is not None:
            filt_clean = str(self.cpt_filter_tier).strip()
            object.__setattr__(self, "cpt_filter_tier", filt_clean or None)
        if not (0.0 <= float(self.sft_replay_ratio) < 1.0):
            raise ValueError(
                f"sft_replay_ratio must be in [0.0, 1.0), got {self.sft_replay_ratio!r}"
            )
        if float(self.merge_lora_scale) <= 0.0:
            raise ValueError(
                f"merge_lora_scale must be > 0.0, got {self.merge_lora_scale!r}"
            )
        if self.rl_pass_rate_manifest is not None and not isinstance(
            self.rl_pass_rate_manifest, Path
        ):
            object.__setattr__(
                self,
                "rl_pass_rate_manifest",
                Path(str(self.rl_pass_rate_manifest)),
            )
        if self.lora_target_modules is not None and not isinstance(self.lora_target_modules, tuple):
            object.__setattr__(
                self,
                "lora_target_modules",
                tuple(str(x).strip() for x in self.lora_target_modules if str(x).strip()),
            )
        if self.grpo_load_in_4bit and self.use_vllm_grpo:
            raise ValueError(
                "Invalid configuration: --grpo-load-in-4bit cannot be combined with --use-vllm-grpo "
                "(colocated vLLM GRPO does not support 4-bit bitsandbytes QLoRA weights)."
            )
        loss_norm = str(self.grpo_loss_type or "grpo").strip().lower()
        if loss_norm not in VALID_GRPO_LOSS_TYPES:
            raise ValueError(
                f"Invalid grpo_loss_type={self.grpo_loss_type!r}; "
                f"expected one of {sorted(VALID_GRPO_LOSS_TYPES)!r}"
            )
        if loss_norm != self.grpo_loss_type:
            object.__setattr__(self, "grpo_loss_type", loss_norm)
        if self.grpo_beta is not None and float(self.grpo_beta) < 0.0:
            raise ValueError(f"grpo_beta must be >= 0.0 when set, got {self.grpo_beta!r}")
        if int(self.grpo_num_iterations) < 1:
            raise ValueError(
                f"grpo_num_iterations must be >= 1, got {self.grpo_num_iterations!r}"
            )
        if self.grpo_epsilon is not None and float(self.grpo_epsilon) <= 0.0:
            raise ValueError(
                f"grpo_epsilon must be > 0.0 when set, got {self.grpo_epsilon!r}"
            )
        if self.grpo_epsilon_high is not None and float(self.grpo_epsilon_high) <= 0.0:
            raise ValueError(
                f"grpo_epsilon_high must be > 0.0 when set, got {self.grpo_epsilon_high!r}"
            )
        if self.grpo_scale_rewards is not None:
            sr_norm = str(self.grpo_scale_rewards).strip().lower()
            if sr_norm not in VALID_GRPO_SCALE_REWARDS:
                raise ValueError(
                    f"Invalid grpo_scale_rewards={self.grpo_scale_rewards!r}; "
                    f"expected one of {sorted(VALID_GRPO_SCALE_REWARDS)!r}"
                )
            if sr_norm != self.grpo_scale_rewards:
                object.__setattr__(self, "grpo_scale_rewards", sr_norm)
        if self.grpo_cast_lm_head_to_fp32 and self.lora_target_modules is not None:
            if "lm_head" in self.lora_target_modules:
                raise ValueError(
                    "Invalid configuration: --grpo-cast-lm-head-to-fp32 cannot be enabled when "
                    "'lm_head' is included in LoRA target_modules."
                )
        for pname, pval in (
            ("rl_min_pass_rate", self.rl_min_pass_rate),
            ("rl_max_pass_rate", self.rl_max_pass_rate),
        ):
            if pval is not None and not (0.0 <= float(pval) <= 1.0):
                raise ValueError(f"{pname} must be in [0.0, 1.0], got {pval!r}")
        if (
            self.rl_min_pass_rate is not None
            and self.rl_max_pass_rate is not None
            and float(self.rl_min_pass_rate) > float(self.rl_max_pass_rate)
        ):
            raise ValueError(
                f"rl_min_pass_rate ({self.rl_min_pass_rate}) must be <= rl_max_pass_rate ({self.rl_max_pass_rate})"
            )
        if self.grpo_grad_accum is not None and int(self.grpo_grad_accum) < 1:
            raise ValueError(
                f"grpo_grad_accum must be >= 1 when specified, got {self.grpo_grad_accum!r}"
            )
        if int(self.eval_num_samples) < 1:
            raise ValueError(
                f"eval_num_samples must be >= 1, got {self.eval_num_samples!r}"
            )
        if float(self.eval_temperature) < 0.0:
            raise ValueError(
                f"eval_temperature must be >= 0.0, got {self.eval_temperature!r}"
            )
        if int(self.eval_num_samples) > 1 and float(self.eval_temperature) <= 0.0:
            raise ValueError(
                "eval_num_samples > 1 requires eval_temperature > 0.0 for stochastic multi-sample decoding."
            )
        if int(self.save_steps) < 0:
            raise ValueError(f"save_steps must be >= 0, got {self.save_steps!r}")
        for name, val in (
            ("cpt_save_steps", self.cpt_save_steps),
            ("sft_save_steps", self.sft_save_steps),
            ("rlvr_save_steps", self.rlvr_save_steps),
        ):
            if val is not None and int(val) < 0:
                raise ValueError(f"{name} must be >= 0 when set, got {val!r}")
        if int(self.save_total_limit) < 1:
            raise ValueError(
                f"save_total_limit must be >= 1, got {self.save_total_limit!r}"
            )
        if int(self.cpt_anneal_steps) < 0:
            raise ValueError(
                f"cpt_anneal_steps must be >= 0, got {self.cpt_anneal_steps!r}"
            )
        if self.cpt_anneal_learning_rate is not None and float(self.cpt_anneal_learning_rate) <= 0.0:
            raise ValueError(
                f"cpt_anneal_learning_rate must be > 0.0 when set, got {self.cpt_anneal_learning_rate!r}"
            )
        sched_norm = str(self.cpt_anneal_scheduler or "linear").strip().lower()
        if sched_norm not in VALID_CPT_ANNEAL_SCHEDULERS:
            raise ValueError(
                f"Invalid cpt_anneal_scheduler={self.cpt_anneal_scheduler!r}; "
                f"expected one of {sorted(VALID_CPT_ANNEAL_SCHEDULERS)!r}"
            )
        if sched_norm != self.cpt_anneal_scheduler:
            object.__setattr__(self, "cpt_anneal_scheduler", sched_norm)
        tier_norm = str(self.cpt_anneal_tier or "").strip()
        if int(self.cpt_anneal_steps) > 0 and not tier_norm:
            raise ValueError("cpt_anneal_tier must be non-empty when cpt_anneal_steps > 0")
        if tier_norm != self.cpt_anneal_tier:
            object.__setattr__(self, "cpt_anneal_tier", tier_norm)
        if self.cpt_anneal_replay_ratio is not None and not (
            0.0 <= float(self.cpt_anneal_replay_ratio) < 1.0
        ):
            raise ValueError(
                f"cpt_anneal_replay_ratio must be in [0.0, 1.0), got {self.cpt_anneal_replay_ratio!r}"
            )
        if self.cpt_anneal_fim_rate is not None and not (
            0.0 <= float(self.cpt_anneal_fim_rate) <= 1.0
        ):
            raise ValueError(
                f"cpt_anneal_fim_rate must be in [0.0, 1.0], got {self.cpt_anneal_fim_rate!r}"
            )


def select_cpt_main_rows(
    cpt_rows: Sequence[Mapping[str, Any]],
    *,
    filter_tier: str | None = None,
) -> list[dict[str, Any]]:
    """Optionally filter Stage 2A main CPT rows by `quality_tier` (e.g. `'tier1_verified'`).

    When `filter_tier` is `None` or empty, returns all rows unchanged for 100% backward compatibility.
    Fails closed (`ValueError`) if an explicit `filter_tier` selects 0 rows.
    """
    tier_clean = str(filter_tier or "").strip()
    if not tier_clean:
        return [dict(r) for r in cpt_rows]
    selected = [
        dict(r)
        for r in cpt_rows
        if str(r.get("quality_tier") or "").strip() == tier_clean
        and str(r.get("text") or "").strip()
    ]
    if not selected:
        raise ValueError(
            f"CPT main filter selected 0 rows for cpt_filter_tier={tier_clean!r} "
            f"(total_cpt_rows={len(cpt_rows)})."
        )
    return selected


def load_sft_replay_examples(replay_path: Path) -> list[dict[str, Any]]:
    """Load ChatML SFT self-distillation / general replay JSONL while preserving `<think>...</think>` verbatim.

    Each JSONL record must contain `"messages"` (`list[{role, content}]`) ending in a non-empty
    `"assistant"` turn and may optionally specify `"enable_thinking": true | false`.
    If an assistant message carries `"reasoning_content"` without an inline `<think>` block, it is
    wrapped into `<think>\\n{reasoning_content}\\n</think>\\n\\n{content}` without stripping reasoning.
    """
    path = Path(replay_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SFT replay JSONL not found: {path}")

    examples: list[dict[str, Any]] = []
    for row_idx, row in enumerate(read_jsonl(path)):
        raw_msgs = row.get("messages")
        if not isinstance(raw_msgs, Sequence) or isinstance(raw_msgs, (str, bytes)):
            raise ValueError(f"SFT replay row {row_idx} missing list 'messages'")
        norm_msgs: list[dict[str, str]] = []
        has_inline_think = False
        for m in raw_msgs:
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role") or "").strip().lower()
            content = _normalize_lf(str(m.get("content") or ""))
            reasoning = _normalize_lf(str(m.get("reasoning_content") or "")).strip()
            if role == "assistant" and reasoning and "<think>" not in content:
                content = f"<think>\n{reasoning}\n</think>\n\n{content.lstrip()}"
            if role == "assistant" and ("<think>" in content or "</think>" in content):
                has_inline_think = True
            if role and content.strip():
                norm_msgs.append({"role": role, "content": content})
        if len(norm_msgs) < 2 or norm_msgs[-1]["role"] != "assistant":
            continue

        raw_think = row.get("enable_thinking")
        if raw_think is None:
            row_enable_thinking: bool | None = True if has_inline_think else None
        else:
            row_enable_thinking = bool(raw_think)

        examples.append(
            {
                "id": str(row.get("id") or f"sft_replay_{row_idx}"),
                "task_type": str(row.get("task_type") or "general_replay"),
                "messages": norm_msgs,
                "enable_thinking": row_enable_thinking,
                "is_replay": True,
            }
        )
    return examples


def mix_sft_with_replay(
    moonbit_sft_examples: Sequence[Mapping[str, Any]],
    sft_replay_examples: Sequence[Mapping[str, Any]],
    *,
    replay_ratio: float = 0.0,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically interleave general/self-distilled SFT replay examples with MoonBit SFT.

    Preserves per-record `enable_thinking` flags and any `<think>...</think>` blocks verbatim.
    When `replay_ratio <= 0.0`, returns MoonBit SFT unchanged. Fails closed (`ValueError`) if
    `replay_ratio > 0.0` but 0 valid replay examples were supplied.
    """
    if not (0.0 <= float(replay_ratio) < 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio!r}")

    mb_items = [dict(ex) for ex in moonbit_sft_examples]
    rep_items = [dict(ex) for ex in sft_replay_examples]
    if not mb_items:
        return [], {}
    if float(replay_ratio) <= 0.0:
        return mb_items, {}
    if not rep_items:
        raise ValueError(
            f"sft_replay_ratio={replay_ratio!r} > 0.0 requires at least 1 valid SFT replay "
            "example, but 0 were loaded."
        )

    rng = random.Random(seed)
    mb_shuffled = list(mb_items)
    rng.shuffle(mb_shuffled)

    n_mb = len(mb_shuffled)
    n_rep = max(1, int(round(n_mb * (float(replay_ratio) / (1.0 - float(replay_ratio))))))

    rep_pool = list(rep_items)
    rng.shuffle(rep_pool)
    selected_replay: list[dict[str, Any]] = []
    while len(selected_replay) < n_rep:
        rem = n_rep - len(selected_replay)
        if rem >= len(rep_pool):
            selected_replay.extend(dict(x) for x in rep_pool)
            rng.shuffle(rep_pool)
        else:
            selected_replay.extend(dict(x) for x in rep_pool[:rem])

    total_slots = n_mb + n_rep
    mixed: list[dict[str, Any]] = []
    mb_idx = 0
    rep_idx = 0
    rep_acc = 0
    for _ in range(total_slots):
        rep_acc += n_rep
        if rep_acc >= total_slots and rep_idx < n_rep:
            rep_acc -= total_slots
            mixed.append(selected_replay[rep_idx])
            rep_idx += 1
        elif mb_idx < n_mb:
            mixed.append(mb_shuffled[mb_idx])
            mb_idx += 1
        elif rep_idx < n_rep:
            mixed.append(selected_replay[rep_idx])
            rep_idx += 1

    think_true = sum(1 for x in selected_replay if bool(x.get("enable_thinking", False)))
    think_false = len(selected_replay) - think_true
    telemetry: dict[str, Any] = {
        "sft_replay_ratio_requested": round(float(replay_ratio), 4),
        "moonbit_sft_count": n_mb,
        "replay_pool_count": len(rep_items),
        "replay_selected_count": len(selected_replay),
        "replay_thinking_true_count": think_true,
        "replay_thinking_false_count": think_false,
        "mixed_total_count": len(mixed),
        "effective_replay_ratio": round(len(selected_replay) / float(len(mixed)), 4),
    }
    return mixed, telemetry


def scale_peft_lora_adapters(peft_model: Any, scale: float) -> int:
    """Apply WiSE-FT LoRA delta scaling (`theta_merged = theta_0 + scale * delta_theta`) before merge.

    Prefers scaling each PEFT `LoraLayer.scaling` entry in-place (zero precision loss / zero extra
    allocation); falls back to scaling `lora_B` weights in-place ONLY when no `scaling` dict is
    present on any submodule (never swallows partial updates). Fails closed (`RuntimeError`) when
    `scale != 1.0` and 0 adapter scaling entries or `lora_B` weights were scaled.
    """
    scale_f = float(scale)
    if scale_f <= 0.0:
        raise ValueError(f"merge_lora_scale must be > 0.0, got {scale!r}")
    if math.isclose(scale_f, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        return 0

    scaling_targets: list[tuple[dict[Any, Any], Any, float]] = []
    if hasattr(peft_model, "modules") and callable(peft_model.modules):
        for mod in peft_model.modules():
            sc_map = getattr(mod, "scaling", None)
            if isinstance(sc_map, dict) and sc_map:
                for adapter_name, val in list(sc_map.items()):
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        scaling_targets.append((sc_map, adapter_name, float(val)))

    if scaling_targets:
        for sc_map, adapter_name, orig_val in scaling_targets:
            sc_map[adapter_name] = orig_val * scale_f
        return len(scaling_targets)

    scaled_count = 0
    if hasattr(peft_model, "named_parameters") and callable(peft_model.named_parameters):
        for name, param in peft_model.named_parameters():
            if "lora_b" in str(name).lower():
                if hasattr(param, "data") and hasattr(param.data, "mul_"):
                    param.data.mul_(scale_f)
                    scaled_count += 1
                elif hasattr(param, "mul_"):
                    param.mul_(scale_f)
                    scaled_count += 1
                elif hasattr(param, "data"):
                    param.data = param.data * scale_f
                    scaled_count += 1

    if scaled_count == 0:
        raise RuntimeError(
            f"WiSE-FT merge scaling requested (merge_lora_scale={scale_f}) but 0 PEFT LoRA "
            "scaling entries or lora_B parameters were found to scale; aborting merge fail-closed."
        )
    return scaled_count


def select_cpt_annealing_rows(
    cpt_rows: Sequence[Mapping[str, Any]],
    *,
    target_tier: str = "tier1_verified",
    cpt_docs_rows: Sequence[Mapping[str, Any]] = (),
    include_docs: bool = False,
) -> list[dict[str, Any]]:
    """Select high-quality CPT Stage 2B annealing rows (`quality_tier == target_tier` + optional docs).

    Fails closed (`ValueError`) if 0 rows match so annealing never silently runs on an empty set.
    """
    tier_clean = str(target_tier or "").strip()
    selected: list[dict[str, Any]] = [
        dict(r)
        for r in cpt_rows
        if str(r.get("quality_tier") or "").strip() == tier_clean and str(r.get("text") or "").strip()
    ]
    if include_docs:
        for r in cpt_docs_rows:
            if str(r.get("text") or "").strip():
                selected.append(dict(r))
    if not selected:
        raise ValueError(
            f"CPT annealing filter selected 0 rows for quality_tier={tier_clean!r} "
            f"(include_docs={include_docs}, total_cpt_rows={len(cpt_rows)}, "
            f"total_cpt_docs_rows={len(cpt_docs_rows)})."
        )
    return selected


def estimate_cpt_anneal_epochs(
    num_chunks: int,
    *,
    anneal_steps: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
) -> float:
    """Estimate annealing epochs over packed chunks to guard against small-subset overfitting."""
    samples_per_step = max(1, int(per_device_train_batch_size) * int(gradient_accumulation_steps))
    return (max(0, int(anneal_steps)) * samples_per_step) / float(max(1, int(num_chunks)))


def resolve_cpt_main_scheduler(config: ProxyTrainingConfig) -> str:
    """Use `constant_with_warmup` for Stage 2A WSD plateau when annealing is enabled and user kept default `cosine`."""
    if int(config.cpt_anneal_steps) > 0 and config.lr_scheduler_type == "cosine":
        return "constant_with_warmup"
    return config.lr_scheduler_type


def load_rl_pass_rate_manifest(manifest_path: Path) -> dict[str, float]:
    """Load an offline `G=8` difficulty calibration manifest (`JSON` or `JSONL`) mapping `task_id -> pass_rate`."""
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"RL pass-rate manifest not found: {path}")
    raw_text = read_text_bom_safe(path).strip()
    if not raw_text:
        return {}

    out: dict[str, float] = {}
    if path.suffix.lower() == ".jsonl":
        for line_no, raw_ln in enumerate(raw_text.splitlines(), start=1):
            ln = raw_ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            if not isinstance(obj, Mapping):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            tid = str(obj.get("id") or obj.get("task_id") or "").strip()
            pr = obj.get("pass_rate")
            if tid and pr is not None:
                out[tid] = float(pr)
        return out

    data = json.loads(raw_text)
    if isinstance(data, list):
        for item in data:
            if isinstance(item, Mapping):
                tid = str(item.get("id") or item.get("task_id") or "").strip()
                pr = item.get("pass_rate")
                if tid and pr is not None:
                    out[tid] = float(pr)
        return out

    if isinstance(data, Mapping):
        nested = data.get("pass_rates") or data.get("tasks")
        if isinstance(nested, Mapping):
            for k, v in nested.items():
                if isinstance(v, Mapping) and v.get("pass_rate") is not None:
                    out[str(k)] = float(v["pass_rate"])
                elif isinstance(v, (int, float)):
                    out[str(k)] = float(v)
            return out
        if isinstance(nested, list):
            for item in nested:
                if isinstance(item, Mapping):
                    tid = str(item.get("id") or item.get("task_id") or "").strip()
                    pr = item.get("pass_rate")
                    if tid and pr is not None:
                        out[tid] = float(pr)
            return out
        for k, v in data.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[str(k)] = float(v)
            elif isinstance(v, Mapping) and v.get("pass_rate") is not None:
                out[str(k)] = float(v["pass_rate"])
        return out

    raise ValueError(f"Unsupported pass-rate manifest structure in {path}")


def filter_rl_train_rows_by_pass_rate(
    rl_train_rows: Sequence[Mapping[str, Any]],
    *,
    manifest_path: Path | None = None,
    pass_rates: Mapping[str, float] | None = None,
    min_pass_rate: float | None = None,
    max_pass_rate: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter `rl_train` rows to the informative difficulty band `[min_pass_rate, max_pass_rate]`.

    Supports an external JSON/JSONL manifest (`manifest_path`), an in-memory `pass_rates` dict,
    and/or inline `row["pass_rate"]` fields. Fails closed (`ValueError`) if active filtering leaves
    0 tasks so training never proceeds on an empty dataset.
    """
    rows_list = [dict(r) for r in rl_train_rows]
    total = len(rows_list)
    filtering_active = (
        manifest_path is not None
        or pass_rates is not None
        or min_pass_rate is not None
        or max_pass_rate is not None
    )
    if not filtering_active:
        return rows_list, {
            "total_rl_train": total,
            "kept_after_difficulty_filter": total,
            "dropped_too_hard": 0,
            "dropped_too_easy": 0,
            "missing_manifest_count": 0,
        }

    rate_map: dict[str, float] = {}
    if manifest_path is not None:
        rate_map.update(load_rl_pass_rate_manifest(manifest_path))
    if pass_rates is not None:
        for k, v in pass_rates.items():
            rate_map[str(k)] = float(v)

    lo = 0.0 if min_pass_rate is None else float(min_pass_rate)
    hi = 1.0 if max_pass_rate is None else float(max_pass_rate)
    if lo > hi:
        raise ValueError(f"min_pass_rate ({lo}) must be <= max_pass_rate ({hi})")

    kept: list[dict[str, Any]] = []
    dropped_hard = 0
    dropped_easy = 0
    missing_cnt = 0

    for row in rows_list:
        tid = str(row.get("id") or row.get("task_id") or "").strip()
        pr_val: float | None = None
        if tid and tid in rate_map:
            pr_val = float(rate_map[tid])
        elif row.get("pass_rate") is not None:
            pr_val = float(row["pass_rate"])

        if pr_val is None:
            missing_cnt += 1
            continue
        if pr_val < lo - 1e-12:
            dropped_hard += 1
            continue
        if pr_val > hi + 1e-12:
            dropped_easy += 1
            continue
        kept.append(row)

    summary = {
        "total_rl_train": total,
        "kept_after_difficulty_filter": len(kept),
        "dropped_too_hard": dropped_hard,
        "dropped_too_easy": dropped_easy,
        "missing_manifest_count": missing_cnt,
    }
    if not kept:
        raise ValueError(
            "Difficulty band filter left 0 rl_train tasks "
            f"(total={total}, band=[{lo}, {hi}], dropped_too_hard={dropped_hard}, "
            f"dropped_too_easy={dropped_easy}, missing_manifest_count={missing_cnt})."
        )
    return kept, summary


def resolve_grpo_scale_rewards(
    scale_rewards: str | None,
    grpo_config_cls: Any,
) -> str | bool | None:
    """Dynamically adapt `scale_rewards` to TRL's `GRPOConfig.__dataclass_fields__` (str vs legacy bool)."""
    if scale_rewards is None:
        return None
    norm = str(scale_rewards).strip().lower()
    if norm not in VALID_GRPO_SCALE_REWARDS:
        raise ValueError(
            f"Invalid grpo_scale_rewards={scale_rewards!r}; expected one of {sorted(VALID_GRPO_SCALE_REWARDS)!r}"
        )

    dc_fields = getattr(grpo_config_cls, "__dataclass_fields__", None)
    field_obj = dc_fields.get("scale_rewards") if isinstance(dc_fields, Mapping) else None
    expects_bool_only = False
    if field_obj is not None:
        ann = field_obj.type
        default_val = field_obj.default
        if ann is bool:
            expects_bool_only = True
        elif isinstance(ann, str):
            ann_clean = ann.strip().lower()
            if ann_clean in ("bool", "bool | none", "optional[bool]"):
                expects_bool_only = True
        elif isinstance(default_val, bool) and "str" not in str(ann).lower():
            expects_bool_only = True

    if expects_bool_only:
        return norm in ("group", "batch", "true")
    if norm == "true":
        return True
    if norm == "false":
        return False
    return norm


def _has_lm_head_in_lora_targets(
    lora_target_modules: Sequence[str] | str | None,
    model: Any = None,
) -> bool:
    if isinstance(lora_target_modules, str):
        if "lm_head" in lora_target_modules:
            return True
    elif isinstance(lora_target_modules, Iterable):
        if any(str(m).strip() == "lm_head" for m in lora_target_modules):
            return True

    peft_cfgs = getattr(model, "peft_config", None) if model is not None else None
    if isinstance(peft_cfgs, Mapping):
        for cfg_obj in peft_cfgs.values():
            tm = getattr(cfg_obj, "target_modules", None)
            if isinstance(tm, str) and "lm_head" in tm:
                return True
            if isinstance(tm, Iterable) and not isinstance(tm, (str, bytes)):
                if any(str(m).strip() == "lm_head" for m in tm):
                    return True
    return False


def configure_grpo_loss_and_args(
    config: ProxyTrainingConfig,
    grpo_config_cls: Any,
    base_kwargs: Mapping[str, Any],
    *,
    lora_target_modules: Sequence[str] | str | None = None,
    model: Any = None,
) -> tuple[dict[str, Any], list[str]]:
    """Populate `GRPOConfig` kwargs for GRPO/CISPO/DAPO/Dr.GRPO/BNPO with strict TRL safety guards.

    Enforces 3 critical TRL source-code guardrails:
      1. TRL #7916/#7917 5x gradient-drop guard: if `grpo_loss_type == "cispo"` and
         `grpo_epsilon_high is None`, automatically injects `epsilon_high = 5.0` and emits a notice.
      2. Zero silent downgrade: if `grpo_loss_type != "grpo"` and the installed TRL `GRPOConfig`
         lacks `loss_type` (or `epsilon_high` for CISPO), raises `RuntimeError` immediately.
      3. `cast_lm_head_to_fp32` mutual exclusion with `"lm_head"` in LoRA `target_modules`.
    """
    kwargs = dict(base_kwargs)
    notices: list[str] = []
    grpo_sig_params = inspect.signature(grpo_config_cls.__init__).parameters

    if config.grpo_cast_lm_head_to_fp32:
        if _has_lm_head_in_lora_targets(
            lora_target_modules if lora_target_modules is not None else config.lora_target_modules,
            model=model,
        ):
            raise ValueError(
                "Invalid configuration: --grpo-cast-lm-head-to-fp32 cannot be combined with "
                "'lm_head' in LoRA target_modules."
            )
        if "cast_lm_head_to_fp32" in grpo_sig_params:
            kwargs["cast_lm_head_to_fp32"] = True
        else:
            notices.append(
                "[P4 GRPO] Installed TRL GRPOConfig has no `cast_lm_head_to_fp32` parameter; "
                "casting model lm_head to fp32 directly if available."
            )

    loss_type = str(config.grpo_loss_type or "grpo").strip().lower()
    if loss_type != "grpo":
        if "loss_type" not in grpo_sig_params:
            raise RuntimeError(
                f"Requested --grpo-loss-type={loss_type!r}, but the installed TRL GRPOConfig does "
                "not support `loss_type`. Refusing to silently downgrade to vanilla GRPO. "
                "Upgrade TRL (`pip install 'trl>=1.18.0'`)."
            )
        kwargs["loss_type"] = loss_type
    elif "loss_type" in grpo_sig_params:
        kwargs["loss_type"] = "grpo"

    eff_epsilon_high = config.grpo_epsilon_high
    if loss_type == "cispo":
        if eff_epsilon_high is None:
            eff_epsilon_high = CISPO_DEFAULT_EPSILON_HIGH
            notices.append(
                "[P4 CISPO] Auto-setting epsilon_high=5.0 because grpo_epsilon_high was None "
                "(guards against TRL #7916/#7917 5x gradient drop in trl 0.26.0-1.17.1; "
                "Colab production recommends trl>=1.18.0)."
            )
        if "epsilon_high" not in grpo_sig_params:
            raise RuntimeError(
                "Requested --grpo-loss-type='cispo', but the installed TRL GRPOConfig lacks "
                "`epsilon_high`. Refusing to silently downgrade. Upgrade TRL (`pip install 'trl>=1.18.0'`)."
            )
        if int(config.grpo_num_iterations) < 2:
            notices.append(
                "[P4 CISPO] Warning: grpo_num_iterations=1 makes coef_1==1.0 on every step "
                "(CISPO degenerates to DAPO). Recommend --grpo-num-iterations 2."
            )

    if config.grpo_beta is not None:
        if "beta" in grpo_sig_params:
            kwargs["beta"] = float(config.grpo_beta)
        else:
            raise RuntimeError(
                f"Requested --grpo-beta={config.grpo_beta}, but installed TRL GRPOConfig lacks `beta`."
            )

    if int(config.grpo_num_iterations) > 1:
        if "num_iterations" not in grpo_sig_params:
            raise RuntimeError(
                f"Requested --grpo-num-iterations={config.grpo_num_iterations}, but installed "
                "TRL GRPOConfig lacks `num_iterations`."
            )
        kwargs["num_iterations"] = int(config.grpo_num_iterations)
    elif "num_iterations" in grpo_sig_params:
        kwargs["num_iterations"] = int(config.grpo_num_iterations)

    if config.grpo_epsilon is not None:
        if "epsilon" not in grpo_sig_params:
            raise RuntimeError(
                f"Requested --grpo-epsilon={config.grpo_epsilon}, but installed TRL GRPOConfig lacks `epsilon`."
            )
        kwargs["epsilon"] = float(config.grpo_epsilon)

    if eff_epsilon_high is not None and "epsilon_high" in grpo_sig_params:
        kwargs["epsilon_high"] = float(eff_epsilon_high)

    if config.grpo_scale_rewards is not None:
        if "scale_rewards" not in grpo_sig_params:
            raise RuntimeError(
                f"Requested --grpo-scale-rewards={config.grpo_scale_rewards!r}, but installed "
                "TRL GRPOConfig lacks `scale_rewards`."
            )
        kwargs["scale_rewards"] = resolve_grpo_scale_rewards(
            config.grpo_scale_rewards, grpo_config_cls
        )

    if config.grpo_mask_truncated_completions:
        if "mask_truncated_completions" not in grpo_sig_params:
            raise RuntimeError(
                "Requested --grpo-mask-truncated-completions, but installed TRL GRPOConfig lacks "
                "`mask_truncated_completions`."
            )
        kwargs["mask_truncated_completions"] = True

    return kwargs, notices


def instantiate_grpo_config(
    grpo_config_cls: Any,
    grpo_kwargs: Mapping[str, Any],
    *,
    requested_loss_type: str = "grpo",
) -> Any:
    """Instantiate `GRPOConfig(**grpo_kwargs)` and raise `RuntimeError` if non-GRPO `loss_type` is rejected."""
    try:
        return grpo_config_cls(**dict(grpo_kwargs))
    except (ValueError, TypeError) as exc:
        if str(requested_loss_type).strip().lower() != "grpo":
            raise RuntimeError(
                f"Installed TRL GRPOConfig rejected --grpo-loss-type={requested_loss_type!r}: {exc}. "
                "Refusing to silently downgrade to vanilla GRPO. Upgrade TRL (`pip install 'trl>=1.18.0'`)."
            ) from exc
        raise


def extract_grpo_log_summary(
    log_history: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Extract reward mean, collapse flag, `cispo_clip_ratio`, and `frac_reward_zero_std` across TRL versions."""
    reward_logs: list[float] = []
    cispo_clip_logs: list[float] = []
    zero_std_logs: list[float] = []

    for entry in log_history:
        if not isinstance(entry, Mapping):
            continue
        # Compatible with legacy `reward`, `rewards/trl_reward_func/mean`, and bound reward funcs
        r_val: float | None = None
        if "reward" in entry and entry["reward"] is not None:
            r_val = float(entry["reward"])
        elif "rewards/trl_reward_func/mean" in entry and entry["rewards/trl_reward_func/mean"] is not None:
            r_val = float(entry["rewards/trl_reward_func/mean"])
        else:
            for k, v in entry.items():
                if (
                    isinstance(k, str)
                    and k.startswith("rewards/")
                    and k.endswith("/mean")
                    and v is not None
                ):
                    r_val = float(v)
                    break
        if r_val is not None:
            reward_logs.append(r_val)

        for k, v in entry.items():
            if not isinstance(k, str) or v is None:
                continue
            kl = k.lower()
            if (
                kl == "cispo_clip_ratio"
                or kl == "clip_ratio/region_mean"
                or ("cispo" in kl and "clip" in kl)
                or kl == "clip_ratio"
            ):
                try:
                    cispo_clip_logs.append(float(v))
                except (TypeError, ValueError):
                    pass
            elif kl == "frac_reward_zero_std" or kl.endswith("/frac_reward_zero_std"):
                try:
                    zero_std_logs.append(float(v))
                except (TypeError, ValueError):
                    pass

    rl_mean = (sum(reward_logs) / len(reward_logs)) if reward_logs else None
    rl_collapsed = False
    if len(reward_logs) >= 4:
        half = len(reward_logs) // 2
        early = sum(reward_logs[:half]) / half
        late = sum(reward_logs[half:]) / (len(reward_logs) - half)
        if math.isnan(late) or (early > 0.10 and late <= 0.01):
            rl_collapsed = True

    return {
        "reward_logs": reward_logs,
        "rl_train_reward_mean": rl_mean,
        "rl_reward_collapsed": rl_collapsed,
        "cispo_clip_ratio_mean": (
            (sum(cispo_clip_logs) / len(cispo_clip_logs)) if cispo_clip_logs else None
        ),
        "cispo_clip_ratio_last": cispo_clip_logs[-1] if cispo_clip_logs else None,
        "frac_reward_zero_std_mean": (
            (sum(zero_std_logs) / len(zero_std_logs)) if zero_std_logs else None
        ),
        "frac_reward_zero_std_last": zero_std_logs[-1] if zero_std_logs else None,
    }


def mask_zero_std_groups_in_inputs(
    inputs: Mapping[str, Any],
    *,
    num_generations: int,
    eps: float = 1e-8,
) -> tuple[dict[str, Any], int, int, bool]:
    """Zero out `completion_mask` for zero-variance prompt groups and adjust `num_items_in_batch`.

    Returns `(filtered_inputs, dead_group_count, total_groups, all_dead)`.
    Works on both real `torch.Tensor` objects and lightweight test tensors exposing
    `.shape`, `.clone()`, `.abs()`, `.sum()`, `.item()`, and row indexing.
    """
    out = dict(inputs)
    advantages = out.get("advantages")
    completion_mask = out.get("completion_mask")
    if advantages is None or completion_mask is None:
        return out, 0, 0, False

    batch_size = int(completion_mask.shape[0])
    if batch_size <= 0:
        return out, 0, 0, True

    g = max(1, int(num_generations))
    if g >= 2 and batch_size % g == 0:
        num_groups = batch_size // g
        group_size = g
    else:
        num_groups = 1
        group_size = batch_size

    dead_groups: list[int] = []
    for grp_idx in range(num_groups):
        r0 = grp_idx * group_size
        r1 = r0 + group_size
        grp_adv = advantages[r0:r1]
        max_abs = float(grp_adv.abs().max().item())
        if max_abs <= eps:
            dead_groups.append(grp_idx)

    if not dead_groups:
        return out, 0, num_groups, False

    new_mask = completion_mask.clone()
    dropped_tokens = 0.0
    for grp_idx in dead_groups:
        r0 = grp_idx * group_size
        r1 = r0 + group_size
        dropped_tokens += float(new_mask[r0:r1].sum().item())
        new_mask[r0:r1] = 0

    out["completion_mask"] = new_mask
    if "num_items_in_batch" in out and out["num_items_in_batch"] is not None:
        old_n = out["num_items_in_batch"]
        if hasattr(old_n, "clamp"):
            out["num_items_in_batch"] = (old_n - dropped_tokens).clamp(min=1.0)
        elif hasattr(old_n, "item"):
            new_val = max(1.0, float(old_n.item()) - dropped_tokens)
            out["num_items_in_batch"] = old_n * 0 + new_val
        else:
            out["num_items_in_batch"] = max(1.0, float(old_n) - dropped_tokens)

    remaining_tokens = float(new_mask.sum().item())
    all_dead = len(dead_groups) >= num_groups or remaining_tokens <= 0.0
    return out, len(dead_groups), num_groups, all_dead


def _make_differentiable_zero_loss(model: Any, reference_tensor: Any = None) -> Any:
    """Construct a differentiable 0.0 scalar loss attached to trainable parameters when a microbatch is all-dead."""
    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if getattr(param, "requires_grad", False):
                return param.sum() * 0.0
    if reference_tensor is not None and hasattr(reference_tensor, "sum"):
        zero_t = reference_tensor.sum() * 0.0
        if hasattr(zero_t, "float"):
            zero_t = zero_t.float()
        return zero_t
    return 0.0


def build_filtered_cispo_trainer_class(base_trainer_cls: type) -> type:
    """Create `FilteredCISPOTrainer(base_trainer_cls)` masking dead zero-std groups before loss computation."""

    class FilteredCISPOTrainer(base_trainer_cls):  # type: ignore[valid-type,misc]
        """GRPOTrainer subclass that zeros dead (`std == 0`) prompt groups and adjusts `num_items_in_batch`."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.filtered_zero_std_groups: int = 0
            self.filtered_zero_std_microbatches: int = 0
            self.total_observed_groups: int = 0
            super().__init__(*args, **kwargs)

        def _compute_loss(self, model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(inputs, Mapping):
                num_gen = int(
                    getattr(self, "num_generations", None)
                    or getattr(getattr(self, "args", None), "num_generations", 1)
                    or 1
                )
                filtered_inputs, dead_grps, total_grps, all_dead = mask_zero_std_groups_in_inputs(
                    inputs, num_generations=num_gen
                )
                self.total_observed_groups += total_grps
                self.filtered_zero_std_groups += dead_grps
                if all_dead:
                    self.filtered_zero_std_microbatches += 1
                    return _make_differentiable_zero_loss(
                        model, reference_tensor=filtered_inputs.get("completion_mask")
                    )
                inputs = filtered_inputs
            return super()._compute_loss(model, inputs, *args, **kwargs)

    FilteredCISPOTrainer.__name__ = "FilteredCISPOTrainer"
    return FilteredCISPOTrainer


def _require_gpu_ml_stack(*, need_trl: bool = True) -> dict[str, Any]:
    """Lazily import optional GPU training libraries with actionable install instructions."""
    missing: list[str] = []
    modules: dict[str, Any] = {}
    required = ["torch", "transformers", "peft", "datasets"]
    if need_trl:
        required.append("trl")

    import importlib

    for pkg in required:
        try:
            modules[pkg] = importlib.import_module(pkg)
        except ModuleNotFoundError:
            missing.append(pkg)

    if missing:
        missing_str = ", ".join(missing)
        raise ImportError(
            f"Missing GPU proxy-ablation dependencies ({missing_str}). "
            "Install the Linux/GCP GPU training stack with:\n"
            "  uv pip install torch transformers peft trl datasets accelerate\n"
            "Or run `mbcorpus proxy-eval --demo-sandbox` to verify the compiler/Wasm "
            "ablation pipeline without GPU dependencies."
        )
    return modules


@dataclass(frozen=True)
class LoadedStagingSplits:
    """Parquet rows loaded from a local 4-config staging directory."""

    cpt_rows: list[dict[str, Any]]
    sft_rows: list[dict[str, Any]]
    rl_train_rows: list[dict[str, Any]]
    rl_val_rows: list[dict[str, Any]]
    cpt_docs_rows: tuple[dict[str, Any], ...] = ()


def _collect_parquet_files(base_dir: Path, config_name: str) -> list[Path]:
    cfg_dir = base_dir / config_name
    if cfg_dir.is_dir():
        return sorted(cfg_dir.rglob("*.parquet"))
    return sorted(base_dir.glob(f"{config_name}*.parquet"))


def load_staging_corpus_splits(staging_dir: Path) -> LoadedStagingSplits:
    """Load `cpt_permissive`, `sft_permissive`, and `rl_verifiable` (`train` & `validation`) Parquets."""
    root = Path(staging_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {root}")

    cpt_files = _collect_parquet_files(root, "cpt_permissive")
    cpt_docs_files = _collect_parquet_files(root, "cpt_docs_cc_by_sa")
    sft_files = _collect_parquet_files(root, "sft_permissive")
    rl_files = _collect_parquet_files(root, "rl_verifiable")

    if not cpt_files:
        raise FileNotFoundError(f"No cpt_permissive Parquet shards found under {root}")
    if not sft_files:
        raise FileNotFoundError(f"No sft_permissive Parquet shards found under {root}")
    if not rl_files:
        raise FileNotFoundError(f"No rl_verifiable Parquet shards found under {root}")

    cpt_rows = pl.concat([pl.read_parquet(p) for p in cpt_files], how="vertical_relaxed").to_dicts()
    cpt_docs_rows = (
        pl.concat([pl.read_parquet(p) for p in cpt_docs_files], how="vertical_relaxed").to_dicts()
        if cpt_docs_files
        else []
    )
    sft_rows = pl.concat([pl.read_parquet(p) for p in sft_files], how="vertical_relaxed").to_dicts()

    val_stem_re = re.compile(r"(?:^|[_-])(validation|val)(?:$|[_-])")
    train_stem_re = re.compile(r"(?:^|[_-])train(?:$|[_-])")
    rl_val_files = [p for p in rl_files if val_stem_re.search(p.stem.lower())]
    rl_train_files = [
        p
        for p in rl_files
        if train_stem_re.search(p.stem.lower()) and not val_stem_re.search(p.stem.lower())
    ]

    if rl_train_files and rl_val_files:
        raw_rl_train = pl.concat([pl.read_parquet(p) for p in rl_train_files], how="vertical_relaxed").to_dicts()
        raw_rl_val = pl.concat([pl.read_parquet(p) for p in rl_val_files], how="vertical_relaxed").to_dicts()
        rl_train_rows = [
            r for r in raw_rl_train
            if str(r.get("rl_subsplit") or "rl_train").strip().lower() not in _ALLOWED_RL_VAL_SUBSPLITS
        ]
        rl_val_rows = [
            r for r in raw_rl_val
            if not r.get("rl_subsplit") or str(r.get("rl_subsplit")).strip().lower() in _ALLOWED_RL_VAL_SUBSPLITS
        ]
    else:
        all_rl_rows = pl.concat([pl.read_parquet(p) for p in rl_files], how="vertical_relaxed").to_dicts()
        rl_val_rows = [
            r for r in all_rl_rows if str(r.get("rl_subsplit") or "").strip().lower() in _ALLOWED_RL_VAL_SUBSPLITS
        ]
        rl_train_rows = [
            r for r in all_rl_rows if str(r.get("rl_subsplit") or "rl_train").strip().lower() not in _ALLOWED_RL_VAL_SUBSPLITS
        ]

    if not rl_val_rows:
        raise ValueError(
            f"No rl_verifiable validation (rl_val) records found under {root}; "
            "isolated rl_val tasks are required to compute val_ppl."
        )

    # Hard cross-stage cluster disjointness check (`QUALITY_ASSURANCE.md` Layer 3)
    cpt_clusters = {
        str(r["repo_cluster_id"])
        for r in (*cpt_rows, *cpt_docs_rows)
        if r.get("repo_cluster_id")
    }
    sft_clusters = {str(r["repo_cluster_id"]) for r in sft_rows if r.get("repo_cluster_id")}
    rl_clusters = {
        str(r["repo_cluster_id"])
        for r in (*rl_train_rows, *rl_val_rows)
        if r.get("repo_cluster_id")
    }
    overlap = (cpt_clusters | sft_clusters) & rl_clusters
    if overlap:
        raise ValueError(
            f"Cluster isolation violation in staging_dir {root}: CPT/SFT and RL share clusters {sorted(overlap)[:5]}"
        )

    return LoadedStagingSplits(
        cpt_rows=cpt_rows,
        sft_rows=sft_rows,
        rl_train_rows=rl_train_rows,
        rl_val_rows=rl_val_rows,
        cpt_docs_rows=tuple(cpt_docs_rows),
    )


class HfPeftTrlProxyRunner:
    """Linux/GCP GPU 4-stage proxy ablation runner (`Qwen/Qwen2.5-Coder-1.5B` + PEFT LoRA + TRL GRPO)."""

    def __init__(self, config: ProxyTrainingConfig | None = None) -> None:
        self.config = config or ProxyTrainingConfig()

    def compute_conditional_val_ppl(
        self,
        model: Any,
        tokenizer: Any,
        val_pairs: Sequence[tuple[str, str]],
    ) -> float:
        """Compute exact token-weighted conditional perplexity on `reference_solution` tokens (`-100` prompt mask)."""
        stack = _require_gpu_ml_stack(need_trl=False)
        torch = stack["torch"]

        if not val_pairs:
            raise ValueError("val_pairs must be non-empty to compute conditional val_ppl")

        device = next(model.parameters()).device
        nll_sums: list[float] = []
        token_counts: list[int] = []

        max_val_prompt_chars = max(2048, int(self.config.max_seq_length) * 4)
        with self._inference_mode_with_merged_adapter(model), torch.no_grad():
            inner = model.get_base_model() if hasattr(model, "get_base_model") else model
            backbone = getattr(inner, "model", None)
            lm_head = (
                inner.get_output_embeddings()
                if hasattr(inner, "get_output_embeddings")
                else getattr(inner, "lm_head", None)
            )
            inner_cfg = getattr(inner, "config", None)
            text_cfg = (
                inner_cfg.get_text_config()
                if inner_cfg is not None and hasattr(inner_cfg, "get_text_config")
                else inner_cfg
            )
            softcap_raw = getattr(text_cfg, "final_logit_softcapping", None)
            final_logit_softcapping = (
                float(softcap_raw)
                if isinstance(softcap_raw, (int, float)) and not isinstance(softcap_raw, bool) and float(softcap_raw) > 0.0
                else None
            )
            use_chunked_head = backbone is not None and lm_head is not None

            for prompt_text, target_code in val_pairs:
                target_ids = self._encode_val_ppl_target_ids(tokenizer, target_code)
                if not target_ids:
                    continue
                max_len = int(self.config.max_seq_length)
                max_val_prompt_tokens = max(
                    128, max_len - min(len(target_ids), max(0, max_len - 128)) - 8
                )
                bounded_prompt = self._bound_rl_prompt_scaffold_preview(
                    prompt_text,
                    max_prompt_chars=max_val_prompt_chars,
                    tokenizer=tokenizer,
                    max_prompt_tokens=max_val_prompt_tokens,
                )
                prompt_ids = list(tokenizer.encode(str(bounded_prompt), add_special_tokens=True))

                if len(target_ids) >= max_len:
                    target_ids = target_ids[: max_len - 1]
                    prompt_ids = prompt_ids[-1:]
                elif len(prompt_ids) + len(target_ids) > max_len:
                    keep_prompt = max_len - len(target_ids)
                    prompt_ids = prompt_ids[-keep_prompt:]

                input_ids = prompt_ids + target_ids
                labels = ([-100] * len(prompt_ids)) + target_ids

                input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
                label_tensor = torch.tensor([labels], dtype=torch.long, device=device)

                # Project only target positions (`shift_labels != -100`) through `lm_head` in
                # 512-token chunks, bypassing `accelerate`'s `ConvertOutputsToFp32` and avoiding
                # ~2.3-5.0 GB full-sequence FP32 logits spikes on 7B/8B models with 152k vocabs.
                if use_chunked_head:
                    bb_out = backbone(input_ids=input_tensor, use_cache=False)
                    hidden = (
                        bb_out.last_hidden_state
                        if hasattr(bb_out, "last_hidden_state")
                        else bb_out[0]
                    )
                    shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
                    shift_labels = label_tensor[:, 1:].reshape(-1)
                    valid_mask = shift_labels != -100
                    valid_count = int(valid_mask.sum().item())
                    if valid_count <= 0:
                        del bb_out, hidden, shift_h
                        continue
                    active_h = shift_h[valid_mask]
                    active_labels = shift_labels[valid_mask]
                    chunk_loss_sum = 0.0
                    for c_start in range(0, valid_count, 512):
                        c_end = c_start + 512
                        c_logits = lm_head(active_h[c_start:c_end]).float()
                        if final_logit_softcapping is not None:
                            c_logits = torch.tanh(c_logits / final_logit_softcapping) * final_logit_softcapping
                        c_loss = torch.nn.functional.cross_entropy(
                            c_logits,
                            active_labels[c_start:c_end],
                            reduction="sum",
                        )
                        chunk_loss_sum += float(c_loss.item())
                        del c_logits, c_loss
                    del bb_out, hidden, shift_h, active_h, active_labels
                else:
                    # Non-standard architecture without `.model` + `lm_head`: still try
                    # `logits_to_keep` to avoid full-sequence logits materialization when supported.
                    shift_labels = label_tensor[:, 1:]
                    keep_n = min(int(input_tensor.shape[1]), len(target_ids) + 1)
                    try:
                        outputs = model(
                            input_ids=input_tensor,
                            use_cache=False,
                            logits_to_keep=keep_n,
                        )
                    except TypeError:
                        outputs = model(input_ids=input_tensor, use_cache=False)
                    raw_logits = outputs.logits
                    if raw_logits.shape[1] == keep_n and keep_n < input_tensor.shape[1]:
                        shift_logits = raw_logits[:, :-1, :]
                        shift_labels = shift_labels[:, -(keep_n - 1) :]
                    else:
                        shift_logits = raw_logits[:, :-1, :]
                    valid_mask = shift_labels.reshape(-1) != -100
                    valid_count = int(valid_mask.sum().item())
                    if valid_count <= 0:
                        del outputs, raw_logits, shift_logits
                        continue
                    active_logits = shift_logits.reshape(-1, shift_logits.size(-1))[valid_mask]
                    active_labels = shift_labels.reshape(-1)[valid_mask]
                    chunk_loss_sum = 0.0
                    for c_start in range(0, valid_count, 512):
                        c_end = c_start + 512
                        c_loss = torch.nn.functional.cross_entropy(
                            active_logits[c_start:c_end].float(),
                            active_labels[c_start:c_end],
                            reduction="sum",
                        )
                        chunk_loss_sum += float(c_loss.item())
                    del outputs, raw_logits, shift_logits, active_logits, active_labels

                nll_sums.append(max(0.0, chunk_loss_sum))
                token_counts.append(valid_count)

        return compute_perplexity_from_token_nlls(nll_sums, token_counts)

    @staticmethod
    def _is_quantized_model(model: Any) -> bool:
        """Return True if `model` (or its wrapped base model) is 4-bit/8-bit quantized."""
        candidates = [model]
        base = getattr(model, "base_model", None)
        if base is not None:
            candidates.append(base)
            inner = getattr(base, "model", None)
            if inner is not None:
                candidates.append(inner)
        for obj in candidates:
            if bool(getattr(obj, "is_loaded_in_4bit", False)) or bool(
                getattr(obj, "is_loaded_in_8bit", False)
            ):
                return True
            cfg = getattr(obj, "config", None)
            if cfg is not None and getattr(cfg, "quantization_config", None) is not None:
                return True
        return False

    @classmethod
    @contextmanager
    def _inference_mode_with_merged_adapter(cls, model: Any) -> Iterator[None]:
        """Temporarily disable gradient checkpointing, enable KV cache (`use_cache=True`), and merge
        unmerged PEFT LoRA adapters in-place so `fp32`-upcast LoRA weights run at native `fp16`/`bf16`
        Tensor Core speed during evaluation, cleanly restoring state afterward.

        Skips `merge_adapter()` on 4-bit/8-bit quantized models to avoid corrupting quantized weights.
        """
        was_training = bool(getattr(model, "training", False))
        was_gc = bool(getattr(model, "is_gradient_checkpointing", False))
        has_cfg = hasattr(model, "config")
        prev_use_cache = getattr(model.config, "use_cache", None) if has_cfg else None
        has_base_cfg = hasattr(model, "base_model") and hasattr(model.base_model, "config")
        prev_base_use_cache = (
            getattr(model.base_model.config, "use_cache", None) if has_base_cfg else None
        )
        did_merge = False

        if was_gc and hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "eval"):
            model.eval()
        if has_cfg:
            model.config.use_cache = True
        if has_base_cfg:
            model.base_model.config.use_cache = True
        if (
            not cls._is_quantized_model(model)
            and hasattr(model, "merge_adapter")
            and hasattr(model, "unmerge_adapter")
        ):
            already_merged = bool(getattr(getattr(model, "base_model", None), "merged", False))
            if not already_merged:
                model.merge_adapter()
                did_merge = True
        try:
            yield
        finally:
            if did_merge:
                model.unmerge_adapter()
            if has_cfg:
                model.config.use_cache = prev_use_cache
            if has_base_cfg:
                model.base_model.config.use_cache = prev_base_use_cache
            if was_gc and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            if was_training and hasattr(model, "train"):
                model.train()

    @staticmethod
    def _collect_chat_end_token_ids(tokenizer: Any) -> set[int]:
        """Collect distinct valid chat-template turn-end token IDs (excluding generic `<|endoftext|>`)."""
        chat_end_ids: set[int] = set()
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            for tok_str in (
                "<|im_end|>",
                "<|eot_id|>",
                "<end_of_turn>",
                "<[end\u2581of\u2581sentence]>",
            ):
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok_str)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    chat_end_ids.add(tid)
        return chat_end_ids

    @classmethod
    def _normalize_base_chat_target_eos(
        cls,
        tokenizer: Any,
        target_ids: Sequence[int],
    ) -> list[int]:
        """Replace trailing untrained chat stop token (+ optional single newline) with `tokenizer.eos_token_id` on Base models.

        Base models (e.g. `Qwen/Qwen2.5-Coder-7B`) carry an untrained/tiny-norm `lm_head` row for
        ChatML `<|im_end|>` (`151645`) while their pretrained `eos_token_id` (`<|endoftext|>`, `151643`)
        has full norm. When LoRA freezes `lm_head` and `chat_end_id != eos_token_id`, supervising
        `eos_token_id` directly lets the model learn reliable termination with zero extra VRAM.
        Instruct models where `eos_token_id == chat_end_id` are left untouched.
        """
        out = [int(t) for t in target_ids]
        eos_raw = getattr(tokenizer, "eos_token_id", None)
        if not (_is_strict_int(eos_raw) and int(eos_raw) >= 0) or not out:
            return out
        eos_id = int(eos_raw)
        chat_end_ids = cls._collect_chat_end_token_ids(tokenizer)
        if not chat_end_ids:
            return out

        newline_id: int | None = None
        if hasattr(tokenizer, "encode"):
            try:
                nl_ids = list(tokenizer.encode("\n", add_special_tokens=False))
                if len(nl_ids) == 1 and _is_strict_int(nl_ids[0]):
                    newline_id = int(nl_ids[0])
            except Exception:
                newline_id = None

        end_idx: int | None = None
        if out[-1] in chat_end_ids:
            end_idx = len(out) - 1
        elif len(out) >= 2 and out[-2] in chat_end_ids:
            is_single_nl = newline_id is not None and out[-1] == newline_id
            if not is_single_nl and hasattr(tokenizer, "decode"):
                try:
                    is_single_nl = tokenizer.decode([out[-1]], skip_special_tokens=False) == "\n"
                except Exception:
                    is_single_nl = False
            if is_single_nl:
                end_idx = len(out) - 2

        if end_idx is not None and out[end_idx] != eos_id:
            return out[:end_idx] + [eos_id]
        return out

    @classmethod
    def _encode_val_ppl_target_ids(cls, tokenizer: Any, target_code: str) -> list[int]:
        """Encode a `val_ppl` target string with EOS aligned to `_encode_sft_masked_chat`.

        For fenced chat targets (` ```moonbit\\n...\\n```\\n `), strips the extra newline after
        the closing fence so EOS immediately follows closing ` ``` ` just like SFT labels.
        """
        effective_target = str(target_code)
        if effective_target.startswith("```") and effective_target.endswith("\n```\n"):
            effective_target = effective_target[:-1]
        target_ids = list(tokenizer.encode(effective_target, add_special_tokens=False))
        target_ids = cls._normalize_base_chat_target_eos(tokenizer, target_ids)
        eos_raw = getattr(tokenizer, "eos_token_id", None)
        if _is_strict_int(eos_raw) and int(eos_raw) >= 0:
            eos_id = int(eos_raw)
            if not target_ids or target_ids[-1] != eos_id:
                target_ids.append(eos_id)
        return target_ids

    @staticmethod
    def _collect_stop_token_ids(tokenizer: Any) -> list[int]:
        """Collect distinct valid stop token IDs (`eos_token_id` + ChatML / Llama / Gemma / Seed stop tokens)."""
        stop_ids: list[int] = []
        eos_raw = getattr(tokenizer, "eos_token_id", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if _is_strict_int(eos_raw) and int(eos_raw) >= 0:
            stop_ids.append(int(eos_raw))
        elif _is_seq_like(eos_raw):
            for item in _to_list(eos_raw):
                if _is_strict_int(item) and int(item) >= 0 and int(item) not in stop_ids:
                    stop_ids.append(int(item))
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            for tok_str in (
                "<|im_end|>",
                "<|eot_id|>",
                "<|endoftext|>",
                "<end_of_turn>",
                "<[end\u2581of\u2581sentence]>",
            ):
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok_str)
                except Exception:
                    tid = None
                if (
                    isinstance(tid, int)
                    and tid >= 0
                    and tid != unk_id
                    and tid not in stop_ids
                ):
                    stop_ids.append(tid)
        return stop_ids

    @staticmethod
    def _format_eos_token_id_value(stop_ids: Sequence[int]) -> int | list[int] | None:
        cleaned: list[int] = []
        for sid in stop_ids:
            if _is_strict_int(sid) and int(sid) >= 0 and int(sid) not in cleaned:
                cleaned.append(int(sid))
        if not cleaned:
            return None
        return cleaned if len(cleaned) > 1 else cleaned[0]

    @classmethod
    def _apply_stop_token_ids_to_model(cls, model: Any, stop_ids: Sequence[int]) -> None:
        """Apply multi-stop `eos_token_id` onto `model.generation_config` (and PEFT inner models)."""
        eos_val = cls._format_eos_token_id_value(stop_ids)
        if eos_val is None or model is None:
            return
        seen: set[int] = set()
        queue: list[tuple[Any, int]] = [(model, 0)]
        while queue:
            obj, depth = queue.pop(0)
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            gen_cfg = getattr(obj, "generation_config", None)
            if gen_cfg is not None:
                try:
                    gen_cfg.eos_token_id = list(eos_val) if isinstance(eos_val, list) else eos_val
                except Exception:
                    pass
            if depth < 3:
                for attr in ("base_model", "model"):
                    nxt = getattr(obj, attr, None)
                    if nxt is not None and id(nxt) not in seen:
                        queue.append((nxt, depth + 1))

    @classmethod
    def _sync_generation_config_eos_token_ids(
        cls,
        model_dir: Path,
        stop_ids: Sequence[int],
        *,
        model: Any = None,
    ) -> Path | None:
        """Persist multi-stop `eos_token_id` into `<model_dir>/generation_config.json`."""
        eos_val = cls._format_eos_token_id_value(stop_ids)
        if eos_val is None or not model_dir.is_dir():
            return None
        if model is not None:
            cls._apply_stop_token_ids_to_model(model, stop_ids)
            gen_cfg = getattr(model, "generation_config", None)
            if gen_cfg is not None and hasattr(gen_cfg, "save_pretrained"):
                try:
                    gen_cfg.save_pretrained(str(model_dir))
                except Exception:
                    pass
        gen_cfg_path = model_dir / "generation_config.json"
        payload: dict[str, Any] = {}
        if gen_cfg_path.is_file():
            try:
                loaded = json.loads(gen_cfg_path.read_text(encoding="utf-8-sig"))
                if isinstance(loaded, dict):
                    payload = loaded
            except Exception:
                payload = {}
        payload["eos_token_id"] = list(eos_val) if isinstance(eos_val, list) else eos_val
        write_text_lf_nobom(
            gen_cfg_path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )
        return gen_cfg_path

    _NATIVE_FIM_TRIPLETS: tuple[tuple[str, str, str], ...] = (
        # Qwen / Qwen2.5-Coder
        ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
        # Seed-Coder
        ("<[fim-prefix]>", "<[fim-suffix]>", "<[fim-middle]>"),
        # StarCoder / BigCode
        ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
        # DeepSeek-Coder
        ("<\uff5cfim\u2581begin\uff5c>", "<\uff5cfim\u2581hole\uff5c>", "<\uff5cfim\u2581end\uff5c>"),
    )

    @classmethod
    def _detect_native_fim_tokens(cls, tokenizer: Any) -> tuple[str, str, str] | None:
        """Detect a model family's native single-token FIM marker triplet, or return `None` if absent."""
        if not hasattr(tokenizer, "convert_tokens_to_ids"):
            return None
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for triplet in cls._NATIVE_FIM_TRIPLETS:
            resolved: list[int] = []
            for tok_str in triplet:
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok_str)
                except Exception:
                    tid = None
                if (
                    _is_strict_int(tid)
                    and int(tid) >= 0
                    and int(tid) != unk_id
                    and int(tid) not in resolved
                ):
                    resolved.append(int(tid))
            if len(resolved) == 3:
                return triplet
        return None

    @classmethod
    def _resolve_tokenizer_fim_tokens(cls, tokenizer: Any) -> tuple[str, str, str]:
        """Return native single-token FIM markers (Qwen, Seed-Coder, StarCoder, DeepSeek) or fallback strings."""
        native = cls._detect_native_fim_tokens(tokenizer)
        if native is not None:
            return native
        return ("<FIM_PREFIX>", "<FIM_SUFFIX>", "<FIM_MIDDLE>")

    @staticmethod
    def _render_chat_messages(
        tokenizer: Any,
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool | None = None,
    ) -> str:
        """Format chat messages using `tokenizer.chat_template` when available, or deterministic fallback."""
        norm_msgs = [
            {
                "role": str(m.get("role", "user")).strip().lower(),
                "content": str(m.get("content", "")),
            }
            for m in messages
        ]
        if getattr(tokenizer, "chat_template", None):
            return _safe_apply_chat_template(
                tokenizer,
                norm_msgs,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        chunks = [f"### {m['role'].capitalize()}:\n{m['content']}" for m in norm_msgs]
        if add_generation_prompt:
            chunks.append("### Assistant:\n")
        return "\n\n".join(chunks)

    @classmethod
    def _prepare_rl_prompt_for_grpo(
        cls,
        tokenizer: Any,
        prompt_obj: Any,
        *,
        enable_thinking: bool | None = None,
    ) -> Any:
        """Prepare RLVR prompts for TRL `GRPOTrainer`:
        - When `enable_thinking` is explicitly `True` or `False` on a thinking-capable chat template
          (containing `enable_thinking`, e.g. Qwen3/Qwen3.5), pre-render with `enable_thinking` so
          completions honor the exact thinking toggle across TRL versions.
        - Otherwise, when `tokenizer.chat_template` is defined, keep conversational `list[dict]`
          untouched (100% backward compatible).
        - For base checkpoints without `chat_template` (`Seed-Coder-8B-Base`, `Gemma-4-12B`),
          flatten deterministically to match Stage 3 SFT fallback.
        """
        chat_tpl = getattr(tokenizer, "chat_template", None)
        is_msg_seq = isinstance(prompt_obj, Sequence) and not isinstance(
            prompt_obj, (str, bytes, bytearray)
        )
        if chat_tpl:
            if (
                enable_thinking is not None
                and is_msg_seq
                and "enable_thinking" in str(chat_tpl)
            ):
                turns = [m for m in prompt_obj if isinstance(m, Mapping)]
                if turns:
                    return cls._render_chat_messages(
                        tokenizer,
                        turns,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
            return prompt_obj
        if is_msg_seq:
            turns = [m for m in prompt_obj if isinstance(m, Mapping)]
            if turns:
                return cls._render_chat_messages(
                    tokenizer,
                    turns,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
        return str(prompt_obj)

    @classmethod
    def _build_holdout_prompt_text(
        cls,
        tokenizer: Any,
        task: HoldoutBenchmarkTask,
        *,
        use_chat_template: bool,
        enable_thinking: bool | None = None,
    ) -> str:
        if not use_chat_template:
            return task.raw_prompt
        user_msg = (
            "Complete the following MoonBit 1.0 function cleanly with zero compiler warnings:\n\n"
            f"```moonbit\n{task.raw_prompt}\n```"
        )
        messages = [
            {
                "role": "system",
                "content": "You are an expert MoonBit 1.0 engineer. Return valid MoonBit 1.0 code only.",
            },
            {"role": "user", "content": user_msg},
        ]
        return cls._render_chat_messages(
            tokenizer,
            messages,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    @staticmethod
    def _bound_rl_prompt_scaffold_preview(
        prompt_obj: Any,
        max_prompt_chars: int = 12288,
        *,
        tokenizer: Any = None,
        max_prompt_tokens: int | None = None,
    ) -> Any:
        """Strictly bound oversized RLVR prompts to exact tokenizer budget (when `tokenizer` and
        `max_prompt_tokens` are supplied) or `max_prompt_chars`, prioritizing `### Target Interface`
        first, then `### Public Black-Box Tests`, then `### Workspace Interface Summary` /
        `### Workspace Scaffold Files`.

        Prevents 15k-40k-token OOM spikes on multi-file packages under `trl >= 1.19`
        without touching `ground_truth` (`scaffold_files`, `public_tests`, `hidden_tests`)
        used by the compiler/Wasm verifier.
        """
        scaf_markers = ("### Workspace Interface Summary", "### Workspace Scaffold Files")
        iface_marker = "### Target Interface"
        tests_marker = "### Public Black-Box Tests"
        scaf_note = "\n... [scaffold preview truncated for sequence budget] ...\n\n"
        tail_note = "\n... [truncated for sequence budget] ...\n"

        use_tok = (
            tokenizer is not None
            and max_prompt_tokens is not None
            and int(max_prompt_tokens) > 0
            and (hasattr(tokenizer, "encode") or callable(tokenizer))
            and hasattr(tokenizer, "decode")
        )

        def _encode_ids(s: str) -> list[int]:
            if not s:
                return []
            if hasattr(tokenizer, "encode"):
                return list(tokenizer.encode(s, add_special_tokens=False))
            enc = tokenizer(s, add_special_tokens=False)
            return list(enc["input_ids"])

        def _decode_ids(ids: Sequence[int]) -> str:
            if not ids:
                return ""
            return str(tokenizer.decode(list(ids), skip_special_tokens=False))

        def _tok_len(s: str) -> int:
            return len(_encode_ids(s))

        def _hard_trim_tokens(s: str, tok_limit: int) -> str:
            if tok_limit <= 0:
                return ""
            ids = _encode_ids(s)
            if len(ids) <= tok_limit:
                return s
            note_len = _tok_len(tail_note)
            if tok_limit <= note_len + 4:
                return _decode_ids(ids[:tok_limit])
            cand = _decode_ids(ids[: tok_limit - note_len]) + tail_note
            cand_ids = _encode_ids(cand)
            if len(cand_ids) > tok_limit:
                return _decode_ids(cand_ids[:tok_limit])
            return cand

        def _trim_text_tokens(text: str, tok_limit: int) -> str:
            if _tok_len(text) <= tok_limit:
                return text
            matched_scaf = next((m for m in scaf_markers if m in text), None)
            if matched_scaf is not None and iface_marker in text:
                prefix, rest = text.split(matched_scaf, 1)
                if iface_marker in rest:
                    scaf_body, tail = rest.split(iface_marker, 1)
                    overhead = _tok_len(f"{prefix}{matched_scaf}\n{scaf_note}{iface_marker}")
                    tail_toks = _tok_len(tail)
                    scaf_budget = tok_limit - overhead - tail_toks
                    if scaf_budget >= 64:
                        scaf_ids = _encode_ids(scaf_body)
                        scaf_trimmed = _decode_ids(scaf_ids[:scaf_budget])
                        out = f"{prefix}{matched_scaf}\n{scaf_trimmed}{scaf_note}{iface_marker}{tail}"
                        return _hard_trim_tokens(out, tok_limit)
                    scaf_snip = _decode_ids(_encode_ids(scaf_body)[:64])
                    header = f"{prefix}{matched_scaf}\n{scaf_snip}{scaf_note}{iface_marker}"
                    rem = tok_limit - _tok_len(header)
                    if rem <= 32:
                        return _hard_trim_tokens(f"{prefix}{iface_marker}{tail}", tok_limit)
                    if tests_marker in tail:
                        iface_body, tests_body = tail.split(tests_marker, 1)
                        iface_toks = _tok_len(iface_body)
                        iface_cap = min(iface_toks, max(64, int(rem * 0.6)))
                        iface_part = _hard_trim_tokens(iface_body, iface_cap)
                        tests_rem = rem - _tok_len(iface_part) - _tok_len(tests_marker)
                        if tests_rem >= 32:
                            tests_part = _hard_trim_tokens(tests_body, tests_rem)
                            return _hard_trim_tokens(
                                f"{header}{iface_part}{tests_marker}{tests_part}",
                                tok_limit,
                            )
                        return _hard_trim_tokens(f"{header}{iface_part}", tok_limit)
                    return _hard_trim_tokens(
                        f"{header}{_hard_trim_tokens(tail, rem)}", tok_limit
                    )
            return _hard_trim_tokens(text, tok_limit)

        def _hard_trim_chars(s: str, limit: int) -> str:
            if limit <= 0:
                return ""
            if len(s) <= limit:
                return s
            if limit <= len(tail_note) + 16:
                return s[:limit]
            return s[: limit - len(tail_note)] + tail_note

        def _trim_text_chars(text: str) -> str:
            if len(text) <= max_prompt_chars:
                return text
            matched_scaf = next((m for m in scaf_markers if m in text), None)
            if matched_scaf is not None and iface_marker in text:
                prefix, rest = text.split(matched_scaf, 1)
                if iface_marker in rest:
                    scaf_body, tail = rest.split(iface_marker, 1)
                    overhead = len(prefix) + len(matched_scaf) + 1 + len(scaf_note) + len(iface_marker)
                    scaf_budget = max_prompt_chars - overhead - len(tail)
                    if scaf_budget >= 256:
                        out = f"{prefix}{matched_scaf}\n{scaf_body[:scaf_budget]}{scaf_note}{iface_marker}{tail}"
                        return _hard_trim_chars(out, max_prompt_chars)
                    scaf_snip = scaf_body[:256]
                    header = f"{prefix}{matched_scaf}\n{scaf_snip}{scaf_note}{iface_marker}"
                    rem = max_prompt_chars - len(header)
                    if rem <= 128:
                        return _hard_trim_chars(f"{prefix}{iface_marker}{tail}", max_prompt_chars)
                    if tests_marker in tail:
                        iface_body, tests_body = tail.split(tests_marker, 1)
                        iface_cap = min(len(iface_body), max(256, int(rem * 0.6)))
                        iface_part = _hard_trim_chars(iface_body, iface_cap)
                        tests_rem = rem - len(iface_part) - len(tests_marker)
                        if tests_rem >= 128:
                            tests_part = _hard_trim_chars(tests_body, tests_rem)
                            return _hard_trim_chars(
                                f"{header}{iface_part}{tests_marker}{tests_part}",
                                max_prompt_chars,
                            )
                        return _hard_trim_chars(f"{header}{iface_part}", max_prompt_chars)
                    return _hard_trim_chars(
                        f"{header}{_hard_trim_chars(tail, rem)}", max_prompt_chars
                    )
            return _hard_trim_chars(text, max_prompt_chars)

        if isinstance(prompt_obj, str):
            gen_suffixes = (
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_end|>\n<|im_start|>assistant\n",
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                "<end_of_turn>\n<start_of_turn>model\n",
                "\n\n### Assistant:\n",
            )
            preserved_suffix = ""
            body_text = prompt_obj
            for sfx in gen_suffixes:
                if body_text.endswith(sfx):
                    preserved_suffix = sfx
                    body_text = body_text[: -len(sfx)]
                    break
            if use_tok:
                try:
                    sfx_toks = _tok_len(preserved_suffix) if preserved_suffix else 0
                    body_tok_limit = int(max_prompt_tokens) - sfx_toks  # type: ignore[arg-type]
                    if preserved_suffix and body_tok_limit >= 32:
                        return _trim_text_tokens(body_text, body_tok_limit) + preserved_suffix
                    return _trim_text_tokens(prompt_obj, int(max_prompt_tokens))  # type: ignore[arg-type]
                except Exception:
                    pass
            if preserved_suffix and (max_prompt_chars - len(preserved_suffix)) >= 128:
                orig_max = max_prompt_chars
                max_prompt_chars = orig_max - len(preserved_suffix)
                try:
                    return _trim_text_chars(body_text) + preserved_suffix
                finally:
                    max_prompt_chars = orig_max
            return _trim_text_chars(prompt_obj)
        if isinstance(prompt_obj, Sequence) and not isinstance(prompt_obj, (bytes, bytearray)):
            trimmed_turns: list[Any] = []
            if use_tok:
                try:
                    total_budget = int(max_prompt_tokens)  # type: ignore[arg-type]
                    fixed_toks = 0
                    user_indices: list[int] = []
                    for idx_t, item in enumerate(prompt_obj):
                        if isinstance(item, Mapping) and "content" in item:
                            role = str(item.get("role", "")).strip().lower()
                            if role == "user":
                                user_indices.append(idx_t)
                            else:
                                fixed_toks += _tok_len(str(item["content"])) + 8
                    per_user_budget = max(
                        64, (total_budget - fixed_toks) // max(1, len(user_indices))
                    )
                    for idx_t, item in enumerate(prompt_obj):
                        if isinstance(item, Mapping) and "content" in item:
                            copied = dict(item)
                            if idx_t in user_indices:
                                copied["content"] = _trim_text_tokens(
                                    str(copied["content"]), per_user_budget
                                )
                            trimmed_turns.append(copied)
                        else:
                            trimmed_turns.append(item)
                    return trimmed_turns
                except Exception:
                    trimmed_turns = []
            for item in prompt_obj:
                if isinstance(item, Mapping) and "content" in item:
                    copied = dict(item)
                    copied["content"] = _trim_text_chars(str(copied["content"]))
                    trimmed_turns.append(copied)
                else:
                    trimmed_turns.append(item)
            return trimmed_turns
        return prompt_obj

    def _build_greedy_completion_fn(
        self,
        model: Any,
        tokenizer: Any,
        *,
        use_chat_template: bool,
    ) -> Callable[[HoldoutBenchmarkTask], str]:
        stack = _require_gpu_ml_stack(need_trl=False)
        torch = stack["torch"]
        device = next(model.parameters()).device
        stop_ids = self._collect_stop_token_ids(tokenizer)

        def _generate(task: HoldoutBenchmarkTask) -> str:
            prompt_str = self._build_holdout_prompt_text(
                tokenizer,
                task,
                use_chat_template=use_chat_template,
                enable_thinking=self.config.enable_thinking,
            )
            enc = tokenizer(
                prompt_str,
                return_tensors="pt",
                truncation=True,
                max_length=max(128, self.config.max_seq_length - self.config.max_new_tokens),
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_len = int(enc["input_ids"].shape[1])
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                "use_cache": True,
            }
            if stop_ids:
                gen_kwargs["eos_token_id"] = stop_ids
            with self._inference_mode_with_merged_adapter(model), torch.no_grad():
                gen_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = gen_ids[0, prompt_len:]
            return str(tokenizer.decode(new_tokens, skip_special_tokens=True))

        return _generate

    def _build_batched_hf_completion_fn(
        self,
        model: Any,
        tokenizer: Any,
        *,
        use_chat_template: bool,
    ) -> Callable[[Sequence[HoldoutBenchmarkTask]], dict[str, str | list[str]]]:
        """Vectorized left-padded HF `generate()` fallback (6-10x faster than batch_size=1)."""
        stack = _require_gpu_ml_stack(need_trl=False)
        torch = stack["torch"]
        device = next(model.parameters()).device
        stop_ids = self._collect_stop_token_ids(tokenizer)
        batch_size = max(1, int(self.config.eval_batch_size))
        max_prompt_len = max(128, self.config.max_seq_length - self.config.max_new_tokens)
        num_samples = max(1, int(self.config.eval_num_samples))
        temperature = float(self.config.eval_temperature)
        do_sample = num_samples > 1 or temperature > 0.0

        def _generate_batch(tasks: Sequence[HoldoutBenchmarkTask]) -> dict[str, str | list[str]]:
            out: dict[str, str | list[str]] = {}
            if not tasks:
                return out
            prev_padding_side = getattr(tokenizer, "padding_side", "right")
            tokenizer.padding_side = "left"
            pad_id = (
                tokenizer.pad_token_id
                if tokenizer.pad_token_id is not None
                else (stop_ids[0] if stop_ids else 0)
            )
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.config.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = max(1e-5, temperature)
                gen_kwargs["num_return_sequences"] = num_samples
            if stop_ids:
                gen_kwargs["eos_token_id"] = stop_ids

            try:
                with self._inference_mode_with_merged_adapter(model), torch.no_grad():
                    for start in range(0, len(tasks), batch_size):
                        chunk = tasks[start : start + batch_size]
                        prompts = [
                            self._build_holdout_prompt_text(
                                tokenizer,
                                t,
                                use_chat_template=use_chat_template,
                                enable_thinking=self.config.enable_thinking,
                            )
                            for t in chunk
                        ]
                        enc = tokenizer(
                            prompts,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=max_prompt_len,
                        )
                        enc = {k: v.to(device) for k, v in enc.items()}
                        padded_prompt_len = int(enc["input_ids"].shape[1])
                        gen_ids = model.generate(**enc, **gen_kwargs)
                        for idx, task in enumerate(chunk):
                            if num_samples > 1:
                                comps = [
                                    str(
                                        tokenizer.decode(
                                            gen_ids[idx * num_samples + s_i, padded_prompt_len:],
                                            skip_special_tokens=True,
                                        )
                                    )
                                    for s_i in range(num_samples)
                                ]
                                out[task.task_id] = comps
                            else:
                                new_tokens = gen_ids[idx, padded_prompt_len:]
                                out[task.task_id] = str(
                                    tokenizer.decode(new_tokens, skip_special_tokens=True)
                                )
            finally:
                tokenizer.padding_side = prev_padding_side
            return out

        return _generate_batch

    def _generate_completions_vllm(
        self,
        *,
        base_model_path: str,
        tokenizer: Any,
        tasks: Sequence[HoldoutBenchmarkTask],
        use_chat_template: bool,
        vllm_dtype: str,
        lora_adapter_dir: Path | None = None,
    ) -> dict[str, str | list[str]]:
        """Execute vLLM offline batch decoding inside an isolated child process for 100% VRAM cleanup."""
        stop_ids = self._collect_stop_token_ids(tokenizer)
        num_samples = max(1, int(self.config.eval_num_samples))
        temperature = float(self.config.eval_temperature)
        with tempfile.TemporaryDirectory(prefix="mbcorpus_vllm_eval_") as tmp_dir:
            tmp = Path(tmp_dir)
            in_jsonl = tmp / "prompts.jsonl"
            out_jsonl = tmp / "completions.jsonl"
            prompt_rows = [
                {
                    "task_id": task.task_id,
                    "prompt": self._build_holdout_prompt_text(
                        tokenizer,
                        task,
                        use_chat_template=use_chat_template,
                        enable_thinking=self.config.enable_thinking,
                    ),
                }
                for task in tasks
            ]
            write_jsonl(in_jsonl, prompt_rows)

            cmd = [
                sys.executable,
                "-m",
                "mbcorpus.export.vllm_eval_worker",
                "--input-jsonl",
                str(in_jsonl),
                "--output-jsonl",
                str(out_jsonl),
                "--model",
                str(base_model_path),
                "--dtype",
                vllm_dtype,
                "--max-model-len",
                str(max(2048, int(self.config.max_seq_length))),
                "--max-new-tokens",
                str(int(self.config.max_new_tokens)),
                "--num-samples",
                str(num_samples),
                "--temperature",
                str(temperature),
                "--gpu-memory-utilization",
                str(float(self.config.vllm_gpu_memory_utilization)),
                "--max-lora-rank",
                str(max(16, int(self.config.lora_r))),
                "--seed",
                str(int(self.config.seed)),
            ]
            if stop_ids:
                cmd.extend(["--stop-token-ids", ",".join(str(x) for x in stop_ids)])
            if lora_adapter_dir is not None:
                cmd.extend(["--lora-path", str(Path(lora_adapter_dir).resolve())])
            if self.config.vllm_enforce_eager:
                cmd.append("--enforce-eager")
            if self.config.enable_thinking is True:
                cmd.append("--enable-thinking")
            elif self.config.enable_thinking is False:
                cmd.append("--no-enable-thinking")

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0 or not out_jsonl.is_file():
                tail_err = (proc.stderr or proc.stdout or "")[-1200:]
                raise RuntimeError(
                    f"vLLM eval worker exited with rc={proc.returncode}:\n{tail_err}"
                )

            results: dict[str, str | list[str]] = {}
            for row in read_jsonl(out_jsonl):
                tid = str(row["task_id"])
                raw_comps = row.get("completions")
                if isinstance(raw_comps, list) and raw_comps:
                    results[tid] = [str(c) for c in raw_comps]
                else:
                    results[tid] = str(row.get("completion", ""))
            return results

    @staticmethod
    def _inspect_model_tower_structure(
        base_model: Any,
    ) -> tuple[bool, bool, list[str]]:
        """Inspect `base_model` via `named_modules()` and attributes to detect:
        `(has_language_model_subtree, has_aux_towers, discovered_language_projections)`.
        """
        inner_model = getattr(base_model, "model", None)
        module_names: list[str] = []
        if hasattr(base_model, "named_modules") and callable(base_model.named_modules):
            try:
                module_names = [str(n) for n, _ in base_model.named_modules() if n]
            except Exception:
                module_names = []

        has_language_model_subtree = bool(
            hasattr(inner_model, "language_model")
            or hasattr(base_model, "language_model")
            or any("language_model" in n.split(".") for n in module_names)
        )
        has_aux_towers = bool(
            any(
                hasattr(inner_model, aux) or hasattr(base_model, aux)
                for aux in _FROZEN_AUX_SUBMODULE_NAMES
            )
            or any(
                any(part in _FROZEN_AUX_SUBMODULE_NAMES for part in n.split("."))
                for n in module_names
            )
        )

        found_leaves: set[str] = set()
        for mod_name in module_names:
            parts = mod_name.split(".")
            leaf = parts[-1]
            if leaf in _FORBIDDEN_LORA_LEAVES:
                continue
            if any(part in _FROZEN_AUX_SUBMODULE_NAMES for part in parts):
                continue
            if has_language_model_subtree and "language_model" not in parts:
                continue
            if leaf in _ALL_LANGUAGE_LORA_PROJECTIONS:
                found_leaves.add(leaf)

        if found_leaves:
            selected = [p for p in _ALL_LANGUAGE_LORA_PROJECTIONS if p in found_leaves]
        else:
            mtypes, _ = _extract_model_types_and_archs(None, model=base_model)
            if any(mt.startswith("qwen3_5") for mt in mtypes):
                selected = list(_ALL_LANGUAGE_LORA_PROJECTIONS)
            else:
                selected = list(_STANDARD_LORA_PROJECTIONS)
        return has_language_model_subtree, has_aux_towers, selected

    @classmethod
    def _resolve_lora_target_modules(
        cls,
        base_model: Any,
        *,
        override: Sequence[str] | None = None,
    ) -> list[str] | str:
        """Return language-tower-only LoRA `target_modules` covering both full-attention/MLP
        projections (`q/k/v/o/gate/up/down_proj`) and Gated DeltaNet projections
        (`in_proj_qkv/in_proj_z/in_proj_a/in_proj_b/out_proj`), while strictly excluding
        `model.visual.*`, `vision_tower.*`, `audio_tower.*`, `mtp.*`, `lm_head`, and `embed_tokens`.
        """
        if override:
            return [str(x).strip() for x in override if str(x).strip()]
        has_lang, has_aux, selected = cls._inspect_model_tower_structure(base_model)
        proj_alt = "|".join(selected)
        if has_lang:
            return rf"^(?:.*\.)?language_model\..*\.({proj_alt})$"
        if has_aux:
            aux_alt = "|".join(sorted(_FROZEN_AUX_SUBMODULE_NAMES))
            return rf"^(?!.*(?:^|\.)(?:{aux_alt})(?:\.|$)).*\.({proj_alt})$"
        return list(selected)

    @classmethod
    def _resolve_lora_exclude_modules(cls, base_model: Any) -> str | None:
        """Return a PEFT `exclude_modules` regex shielding auxiliary towers (`visual`, `mtp`, etc.),
        `lm_head`, and `embed_tokens` on multimodal/hybrid architectures.
        """
        has_lang, has_aux, _ = cls._inspect_model_tower_structure(base_model)
        if not (has_lang or has_aux):
            return None
        aux_alt = "|".join(sorted(_FROZEN_AUX_SUBMODULE_NAMES))
        leaf_alt = "|".join(sorted(_FORBIDDEN_LORA_LEAVES))
        return rf"^(?:.*\.)?(?:{aux_alt})(?:\..*|$)|^(?:.*\.)?(?:{leaf_alt})$"

    @classmethod
    def _build_lora_config(
        cls,
        peft_mod: Any,
        base_model: Any,
        config: ProxyTrainingConfig,
    ) -> Any:
        """Construct `peft.LoraConfig` with language-only `target_modules` and `exclude_modules`."""
        kwargs: dict[str, Any] = {
            "r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "lora_dropout": config.lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": cls._resolve_lora_target_modules(
                base_model, override=config.lora_target_modules
            ),
        }
        exclude_pat = cls._resolve_lora_exclude_modules(base_model)
        if exclude_pat is not None:
            supports_exclude = False
            try:
                sig_params = inspect.signature(peft_mod.LoraConfig.__init__).parameters
                supports_exclude = "exclude_modules" in sig_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                )
            except Exception:
                dc_fields = getattr(peft_mod.LoraConfig, "__dataclass_fields__", None)
                supports_exclude = isinstance(dc_fields, Mapping) and "exclude_modules" in dc_fields
            if supports_exclude:
                kwargs["exclude_modules"] = exclude_pat
        return peft_mod.LoraConfig(**kwargs)

    @staticmethod
    def _resolve_merged_dir(
        ckpt_root: Path,
        merged_cache_dir: Path | None,
        name: str,
    ) -> Path:
        """Resolve local merged weight directory (`merged_cache_dir / name` when configured, else `ckpt_root / name`)."""
        if merged_cache_dir is not None:
            return Path(merged_cache_dir).resolve() / name
        return ckpt_root / name

    def _load_base_model(
        self,
        transformers: Any,
        torch: Any,
        torch_dtype: Any,
        dev_map: Any,
        *,
        model_path_override: str | None = None,
        load_in_4bit_override: bool | None = None,
    ) -> Any:
        """Load causal LM or multimodal unified LM (`Qwen3.5`, `Gemma 4`) with optional 4-bit QLoRA quantization."""
        target_model = model_path_override or self.config.base_model
        effective_4bit = (
            self.config.load_in_4bit
            if load_in_4bit_override is None
            else bool(load_in_4bit_override)
        )
        load_kwargs: dict[str, Any] = {
            "device_map": dev_map,
            "trust_remote_code": True,
        }
        if effective_4bit and torch.cuda.is_available():
            bnb_cfg = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
            load_kwargs["quantization_config"] = bnb_cfg
        else:
            tf_ver = str(getattr(transformers, "__version__", "4.0")).split(".", 1)[0]
            try:
                tf_major = int(re.sub(r"[^0-9].*$", "", tf_ver) or "4")
            except ValueError:
                tf_major = 4
            if tf_major >= 5:
                load_kwargs["dtype"] = torch_dtype
            else:
                load_kwargs["torch_dtype"] = torch_dtype

        return _load_pretrained_text_or_vlm_model(target_model, transformers, **load_kwargs)

    def _resolve_sandbox_pool_size(self) -> int:
        if int(self.config.sandbox_pool_size) > 0:
            return int(self.config.sandbox_pool_size)
        return min(8, max(2, (os.cpu_count() or 2) - 1))

    @staticmethod
    def _stage_cache_paths(out_root: Path, stage: ProxyStageName) -> tuple[Path, Path]:
        stages_dir = out_root / "stages"
        stages_dir.mkdir(parents=True, exist_ok=True)
        return stages_dir / f"{stage}_metrics.json", stages_dir / f"{stage}_predictions.jsonl"

    @staticmethod
    def _stage_completed_sentinel(ckpt_dir: Path) -> Path:
        return ckpt_dir / "stage_completed.json"

    @classmethod
    def _write_stage_completed(
        cls,
        ckpt_dir: Path,
        *,
        stage: str,
        base_model: str,
        max_steps: int,
    ) -> Path:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        sentinel = cls._stage_completed_sentinel(ckpt_dir)
        write_text_lf_nobom(
            sentinel,
            json.dumps(
                {
                    "stage": stage,
                    "base_model": base_model,
                    "max_steps": int(max_steps),
                    "completed": True,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        return sentinel

    @classmethod
    def _is_stage_completed(cls, ckpt_dir: Path) -> bool:
        """Return True when a stage adapter directory is finished (not mid-checkpoint interrupted).

        Backward-compatible with legacy fixtures that contain `adapter_config.json` and zero
        `checkpoint-*` subdirectories without `stage_completed.json`.
        """
        if not (ckpt_dir / "adapter_config.json").is_file():
            return False
        if cls._stage_completed_sentinel(ckpt_dir).is_file():
            return True
        has_step_ckpts = any(
            p.is_dir() and p.name.startswith("checkpoint-") for p in ckpt_dir.iterdir()
        )
        return not has_step_ckpts

    def _find_last_checkpoint(self, ckpt_dir: Path, transformers_mod: Any) -> str | None:
        """Discover the latest `checkpoint-*` subdirectory for true step-level training resume."""
        if not self.config.resume or not ckpt_dir.is_dir():
            return None
        trainer_utils = getattr(transformers_mod, "trainer_utils", None)
        get_last_fn = getattr(trainer_utils, "get_last_checkpoint", None)
        if callable(get_last_fn):
            try:
                found = get_last_fn(str(ckpt_dir))
                if found:
                    return str(found)
            except Exception:
                pass
        step_dirs: list[tuple[int, Path]] = []
        for child in ckpt_dir.iterdir():
            if child.is_dir() and child.name.startswith("checkpoint-"):
                suffix = child.name[len("checkpoint-") :]
                if suffix.isdigit():
                    step_dirs.append((int(suffix), child))
        if not step_dirs:
            return None
        step_dirs.sort(key=lambda pair: pair[0])
        return str(step_dirs[-1][1])

    def _resolve_stage_save_steps(self, stage_override: int | None) -> int:
        if stage_override is not None:
            return max(0, int(stage_override))
        return max(0, int(self.config.save_steps))

    @staticmethod
    def _call_trainer_train(trainer: Any, last_checkpoint: str | None) -> Any:
        if last_checkpoint is not None:
            return trainer.train(resume_from_checkpoint=last_checkpoint)
        return trainer.train()

    def _save_stage_metrics(
        self,
        out_root: Path,
        metrics: StageProxyMetrics,
        *,
        num_tasks: int,
    ) -> Path:
        metrics_path, _ = self._stage_cache_paths(out_root, metrics.stage)
        payload = metrics.to_dict()
        payload["_meta"] = {
            "base_model": self.config.base_model,
            "num_tasks": int(num_tasks),
            "seed": int(self.config.seed),
            "eval_num_samples": int(self.config.eval_num_samples),
            "eval_temperature": float(self.config.eval_temperature),
            "baseline_use_chat_template": bool(self.config.baseline_use_chat_template),
        }
        write_text_lf_nobom(
            metrics_path,
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        )
        return metrics_path

    def _load_cached_stage_metrics(
        self,
        out_root: Path,
        stage: ProxyStageName,
        *,
        expected_tasks: int,
    ) -> StageProxyMetrics | None:
        if not self.config.resume:
            return None
        metrics_path = out_root / "stages" / f"{stage}_metrics.json"
        if not metrics_path.is_file():
            return None
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, Mapping):
            return None
        meta = data.get("_meta")
        if isinstance(meta, Mapping):
            if meta.get("base_model") != self.config.base_model:
                return None
            if int(meta.get("num_tasks", -1)) != int(expected_tasks):
                return None
            if "eval_num_samples" in meta and int(meta["eval_num_samples"]) != int(
                self.config.eval_num_samples
            ):
                return None
            if (
                int(self.config.eval_num_samples) > 1
                and "eval_temperature" in meta
                and not math.isclose(
                    float(meta["eval_temperature"]),
                    float(self.config.eval_temperature),
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                )
            ):
                return None
            if (
                stage in ("baseline", "plus_cpt")
                and "baseline_use_chat_template" in meta
                and bool(meta["baseline_use_chat_template"])
                != bool(self.config.baseline_use_chat_template)
            ):
                return None
        try:
            return StageProxyMetrics.from_dict(data)
        except Exception:
            return None

    @staticmethod
    def _encode_sft_masked_chat(
        tokenizer: Any,
        messages: Sequence[Mapping[str, str]],
        max_seq_length: int,
        *,
        enable_thinking: bool | None = None,
    ) -> dict[str, list[int]] | None:
        """Tokenize single- or multi-turn SFT messages while masking prompt tokens with `-100`.

        Preserves `<think>...</think>` blocks verbatim when `enable_thinking=True` (e.g. for
        self-distilled reasoning replay samples). For multi-turn SFT samples (`len(messages) >= 5`
        or `>= 2` assistant turns), returns `None` whenever the total token length exceeds
        `max_seq_length` so the caller filters out the whole sample rather than mid-truncating away
        `system + user[0]` or `user[-1]` compiler diagnostics.
        """
        prefix_msgs = list(messages[:-1])
        assistant_content = messages[-1]["content"]
        is_multiturn = (
            len(messages) >= 5
            or sum(1 for m in messages if str(m.get("role") or "") == "assistant") >= 2
        )

        if getattr(tokenizer, "chat_template", None):
            prefix_text = _safe_apply_chat_template(
                tokenizer,
                prefix_msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            full_text = _safe_apply_chat_template(
                tokenizer,
                list(messages),
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
            raw_prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
            full_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
            common_len = 0
            max_common = min(len(raw_prompt_ids), len(full_ids))
            while common_len < max_common and raw_prompt_ids[common_len] == full_ids[common_len]:
                common_len += 1
            prompt_ids = full_ids[:common_len]
            target_ids = HfPeftTrlProxyRunner._normalize_base_chat_target_eos(
                tokenizer, full_ids[common_len:]
            )
        else:
            prefix_chunks = [
                f"### {m['role'].capitalize()}:\n{m['content']}" for m in prefix_msgs
            ]
            prefix_chunks.append("### Assistant:\n")
            prefix_text = "\n\n".join(prefix_chunks)
            prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=True))
            target_ids = list(tokenizer.encode(assistant_content + "\n", add_special_tokens=False))
            if tokenizer.eos_token_id is not None:
                target_ids.append(int(tokenizer.eos_token_id))

        if not target_ids:
            raise ValueError("SFT assistant target tokenized to 0 tokens; cannot compute loss")

        if max_seq_length < 2:
            raise ValueError(f"max_seq_length must be >= 2, got {max_seq_length}")

        if len(prompt_ids) + len(target_ids) > max_seq_length:
            if is_multiturn:
                return None
            if len(target_ids) >= max_seq_length:
                prompt_ids = prompt_ids[-1:] if prompt_ids else []
                target_ids = target_ids[: max_seq_length - len(prompt_ids)]
            else:
                keep_prompt = max(1, max_seq_length - len(target_ids))
                prompt_ids = prompt_ids[-keep_prompt:]
                target_ids = target_ids[: max_seq_length - len(prompt_ids)]

        input_ids = prompt_ids + target_ids
        labels = ([-100] * len(prompt_ids)) + target_ids
        if not any(lbl != -100 for lbl in labels):
            raise ValueError("SFT masked labels contain zero non--100 assistant target tokens")
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    @classmethod
    def _encode_sft_dataset_masked_chat(
        cls,
        tokenizer: Any,
        sft_examples: Sequence[Mapping[str, Any]],
        max_seq_length: int,
        *,
        default_enable_thinking: bool | None = None,
    ) -> tuple[list[dict[str, list[int]]], int]:
        """Encode SFT examples (honoring per-example `enable_thinking` flags) while filtering out
        any over-length multi-turn trajectories.
        """
        encoded_rows: list[dict[str, list[int]]] = []
        skipped_over_length = 0
        for ex in sft_examples:
            raw_th = ex.get("enable_thinking")
            row_thinking: bool | None = (
                bool(raw_th) if raw_th is not None else default_enable_thinking
            )
            enc = cls._encode_sft_masked_chat(
                tokenizer,
                ex["messages"],
                max_seq_length,
                enable_thinking=row_thinking,
            )
            if enc is None:
                skipped_over_length += 1
                continue
            encoded_rows.append(enc)
        return encoded_rows, skipped_over_length

    @staticmethod
    def _collect_post_train_decontam_texts(
        cpt_rows: Sequence[Mapping[str, Any]],
        sft_examples: Sequence[Mapping[str, Any]],
        rl_train_rows: Sequence[Mapping[str, Any]],
        rl_val_rows: Sequence[Mapping[str, Any]] = (),
        cpt_docs_rows: Sequence[Mapping[str, Any]] = (),
    ) -> list[str]:
        """Collect all texts across CPT (+ optional CPT docs), ALL SFT `user + assistant` turns, and ALL RL fields."""
        texts: list[str] = [str(r["text"]) for r in cpt_rows if r.get("text")]
        texts.extend(str(r["text"]) for r in cpt_docs_rows if r.get("text"))
        for ex in sft_examples:
            for msg in ex.get("messages") or ():
                if isinstance(msg, Mapping) and msg.get("role") in ("user", "assistant") and msg.get("content"):
                    texts.append(str(msg["content"]))

        def _append_rl_row(r: Mapping[str, Any]) -> None:
            raw_prompt = r.get("prompt")
            if isinstance(raw_prompt, str) and raw_prompt.strip():
                texts.append(raw_prompt)
            elif isinstance(raw_prompt, Sequence) and not isinstance(raw_prompt, (str, bytes)):
                for msg in raw_prompt:
                    if isinstance(msg, Mapping) and msg.get("content"):
                        texts.append(str(msg["content"]))
            for field_name in ("reference_solution", "public_tests", "hidden_tests"):
                val = r.get(field_name)
                if isinstance(val, str) and val.strip():
                    texts.append(val)
            rm = r.get("reward_model")
            if isinstance(rm, Mapping):
                gt = rm.get("ground_truth")
                if isinstance(gt, Mapping):
                    for gt_field in ("public_tests", "hidden_tests"):
                        gval = gt.get(gt_field)
                        if isinstance(gval, str) and gval.strip():
                            texts.append(gval)
                    gt_scaf = gt.get("scaffold_files")
                    if isinstance(gt_scaf, Mapping):
                        for rel_p, body in sorted(gt_scaf.items()):
                            if str(rel_p).lower().endswith((".mbt", ".mbti")) and isinstance(body, str) and body.strip():
                                texts.append(body)
            scaf = r.get("scaffold_files")
            if isinstance(scaf, Mapping):
                for rel_p, body in sorted(scaf.items()):
                    if str(rel_p).lower().endswith((".mbt", ".mbti")) and isinstance(body, str) and body.strip():
                        texts.append(body)

        for r in rl_train_rows:
            _append_rl_row(r)
        for r in rl_val_rows:
            _append_rl_row(r)
        return texts

    def _build_cpt_tokenized_dataset(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        tokenizer: Any,
        datasets_mod: Any,
        fim_rate: float,
        fim_prefix_tok: str,
        fim_suffix_tok: str,
        fim_middle_tok: str,
        replay_texts: Sequence[str],
        replay_ratio: float,
        seed: int,
    ) -> tuple[Any, int]:
        """Build windowed FIM + replay-mixed + token-packed CPT dataset; returns `(dataset, chunk_count)`."""
        rng = random.Random(seed)
        max_win_bytes = max(2048, int(self.config.max_seq_length) * 3)
        formatted_docs: list[str] = []
        for row in rows:
            raw_text = str(row["text"])
            raw_spans = _to_list(row["fim_spans"] if row.get("fim_spans") is not None else [])
            if self.config.pack_cpt_sequences:
                doc_windows = slice_cpt_document_windows(
                    raw_text, raw_spans, max_window_bytes=max_win_bytes
                )
            else:
                doc_windows = [(raw_text, raw_spans)]
            for win_text, win_spans in doc_windows:
                formatted_docs.append(
                    format_cpt_fim_example(
                        win_text,
                        win_spans,
                        fim_rate=fim_rate,
                        prefix_token=fim_prefix_tok,
                        suffix_token=fim_suffix_tok,
                        middle_token=fim_middle_tok,
                        rng=rng,
                    )
                )
        mixed_texts = mix_cpt_with_replay(
            formatted_docs,
            replay_texts,
            replay_ratio=replay_ratio,
            seed=seed,
        )
        if self.config.pack_cpt_sequences:
            packed_chunks = pack_cpt_token_chunks(
                mixed_texts,
                tokenizer,
                max_seq_length=self.config.max_seq_length,
            )
            return datasets_mod.Dataset.from_list(packed_chunks), len(packed_chunks)

        def _tok_cpt(batch: Mapping[str, Sequence[str]]) -> dict[str, Any]:
            enc = tokenizer(
                list(batch["text"]),
                truncation=True,
                max_length=self.config.max_seq_length,
            )
            enc["labels"] = [list(ids) for ids in enc["input_ids"]]
            return dict(enc)

        ds = datasets_mod.Dataset.from_dict({"text": mixed_texts}).map(
            _tok_cpt, batched=True, remove_columns=["text"]
        )
        return ds, len(mixed_texts)

    @staticmethod
    def _resolve_cuda_amp_and_dtype(
        config: ProxyTrainingConfig,
        torch_mod: Any,
    ) -> tuple[bool, bool, Any]:
        """Select `(use_bf16, use_fp16, torch_dtype)` across L4/A100 (`bf16`), Colab T4 (`fp16`), and CPU.

        Checks `get_device_capability(0)[0] >= 8` (Ampere+) when available because PyTorch 2.14+
        `torch.cuda.is_bf16_supported()` defaults to `including_emulation=True` and returns `True`
        even on Turing GPUs (`sm_75`, e.g. Tesla T4) that lack hardware `bf16` Tensor Cores.
        """
        has_cuda = bool(torch_mod.cuda.is_available())
        hw_bf16 = True
        if has_cuda and hasattr(torch_mod.cuda, "get_device_capability"):
            try:
                cap = torch_mod.cuda.get_device_capability(0)
                hw_bf16 = int(cap[0]) >= 8
            except Exception:
                hw_bf16 = True
        supports_bf16 = bool(has_cuda and hw_bf16 and torch_mod.cuda.is_bf16_supported())
        use_bf16 = bool(config.bf16 and supports_bf16)
        use_fp16 = bool(has_cuda and not use_bf16 and config.fp16)
        if use_bf16:
            dtype = torch_mod.bfloat16
        elif use_fp16:
            dtype = torch_mod.float16
        else:
            dtype = torch_mod.float32
        return use_bf16, use_fp16, dtype

    @staticmethod
    def _upcast_trainable_params_for_fp16(model: Any, torch_mod: Any) -> int:
        """Cast trainable LoRA adapter weights to `float32` so PyTorch `GradScaler` (`fp16=True`)
        on Turing GPUs (Google Colab T4) never fails with `'Attempting to unscale FP16 gradients'`.
        """
        upcast_count = 0
        for param in model.parameters():
            if getattr(param, "requires_grad", False) and getattr(param, "dtype", None) == torch_mod.float16:
                param.data = param.data.to(torch_mod.float32)
                upcast_count += 1
        return upcast_count

    @staticmethod
    def _stratified_subsample_holdouts(
        tasks: Sequence[HoldoutBenchmarkTask],
        max_eval_tasks: int | None,
        seed: int = 42,
    ) -> list[HoldoutBenchmarkTask]:
        if max_eval_tasks is None or max_eval_tasks <= 0 or len(tasks) <= max_eval_tasks:
            return list(tasks)
        by_bench: dict[str, list[HoldoutBenchmarkTask]] = {}
        for t in tasks:
            by_bench.setdefault(t.benchmark, []).append(t)
        rng = random.Random(seed)
        selected: list[HoldoutBenchmarkTask] = []
        bench_names = sorted(by_bench.keys())
        total = len(tasks)
        quotas: dict[str, int] = {}
        allocated = 0
        for b in bench_names:
            q = max(1, min(len(by_bench[b]), round(max_eval_tasks * (len(by_bench[b]) / total))))
            quotas[b] = q
            allocated += q
        while allocated > max_eval_tasks:
            largest_b = max(bench_names, key=lambda b: quotas[b])
            if quotas[largest_b] <= 1:
                break
            quotas[largest_b] -= 1
            allocated -= 1
        for b in bench_names:
            pool_b = list(by_bench[b])
            rng.shuffle(pool_b)
            picked = sorted(pool_b[: quotas[b]], key=lambda t: t.task_id)
            selected.extend(picked)
        return selected

    @staticmethod
    def _release_cuda_vram(model_holder: dict[str, Any], torch: Any) -> None:
        """Drop `model_holder['model']` and aggressively reclaim cyclic refs and CUDA allocator blocks."""
        if model_holder.get("model") is not None:
            model_holder["model"] = None
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            if hasattr(torch.cuda, "synchronize"):
                torch.cuda.synchronize()
            if hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    @staticmethod
    def _detach_trainer_refs(trainer: Any) -> None:
        """Break Trainer/Accelerator strong references to model & optimizer so VRAM releases before vLLM."""
        for attr in ("optimizer", "lr_scheduler", "model", "model_wrapped"):
            if hasattr(trainer, attr):
                try:
                    setattr(trainer, attr, None)
                except Exception:
                    pass
        acc = getattr(trainer, "accelerator", None)
        if acc is not None:
            for list_attr in ("_models", "_optimizers", "_schedulers", "_dataloaders"):
                container = getattr(acc, list_attr, None)
                if isinstance(container, list):
                    container.clear()

    def _eval_stage_with_fast_backend(
        self,
        *,
        stage: ProxyStageName,
        checkpoint_id: str,
        val_ppl: float | None,
        tasks: Sequence[HoldoutBenchmarkTask],
        active_pool: SnippetSandboxPool,
        out_root: Path,
        model_holder: dict[str, Any],
        tokenizer: Any,
        torch: Any,
        transformers: Any,
        torch_dtype: Any,
        dev_map: Any,
        use_chat_template: bool,
        vllm_dtype: str,
        vllm_base_model_path: str,
        vllm_lora_dir: Path | None = None,
        rl_train_reward_mean: float | None = None,
        rl_reward_collapsed: bool = False,
    ) -> StageProxyMetrics:
        """Evaluate a stage using isolated vLLM batch generation when available, with automatic
        fallback to left-padded batched HF `generate()`. Saves stage metrics and predictions.
        """
        _, pred_path = self._stage_cache_paths(out_root, stage)
        can_vllm = bool(
            self.config.use_vllm_eval
            and torch.cuda.is_available()
            and importlib.util.find_spec("vllm") is not None
        )

        vllm_preds: dict[str, str | list[str]] | None = None
        if can_vllm:
            # Release PyTorch GPU allocations before spawning the isolated vLLM child process.
            self._release_cuda_vram(model_holder, torch)
            try:
                vllm_preds = self._generate_completions_vllm(
                    base_model_path=vllm_base_model_path,
                    tokenizer=tokenizer,
                    tasks=tasks,
                    use_chat_template=use_chat_template,
                    vllm_dtype=vllm_dtype,
                    lora_adapter_dir=vllm_lora_dir,
                )
            except Exception as exc:
                print(
                    f"[proxy_eval] vLLM eval failed for stage '{stage}', falling back to batched HF generate: {exc}",
                    file=sys.stderr,
                )
                vllm_preds = None

        eval_ks: tuple[int, ...] = (
            (1, int(self.config.eval_num_samples))
            if int(self.config.eval_num_samples) > 1
            else (1,)
        )

        if vllm_preds is not None:
            metrics = evaluate_stage_on_holdouts(
                stage,
                tasks,
                None,
                active_pool,
                batch_completion_fn=lambda _ts: vllm_preds,
                predictions_out_path=pred_path,
                checkpoint_id=checkpoint_id,
                val_ppl=val_ppl,
                ks=eval_ks,
                rl_train_reward_mean=rl_train_reward_mean,
                rl_reward_collapsed=rl_reward_collapsed,
            )
        else:
            if model_holder.get("model") is None:
                loaded = self._load_base_model(
                    transformers,
                    torch,
                    torch_dtype,
                    dev_map,
                    model_path_override=vllm_base_model_path,
                    load_in_4bit_override=(
                        False if (stage == "plus_rlvr" and self.config.grpo_load_in_4bit) else None
                    ),
                )
                if vllm_lora_dir is not None:
                    peft = _require_gpu_ml_stack(need_trl=False)["peft"]
                    loaded = peft.PeftModel.from_pretrained(
                        loaded, str(vllm_lora_dir), is_trainable=(stage != "plus_rlvr")
                    )
                model_holder["model"] = loaded
            metrics = evaluate_stage_on_holdouts(
                stage,
                tasks,
                None,
                active_pool,
                batch_completion_fn=self._build_batched_hf_completion_fn(
                    model_holder["model"],
                    tokenizer,
                    use_chat_template=use_chat_template,
                ),
                predictions_out_path=pred_path,
                checkpoint_id=checkpoint_id,
                val_ppl=val_ppl,
                ks=eval_ks,
                rl_train_reward_mean=rl_train_reward_mean,
                rl_reward_collapsed=rl_reward_collapsed,
            )

        self._save_stage_metrics(out_root, metrics, num_tasks=len(tasks))
        return metrics

    def _compute_warmup_steps(self, max_steps: int) -> int:
        if self.config.warmup_ratio <= 0.0 or max_steps < 10:
            return 0
        return max(1, int(round(max_steps * self.config.warmup_ratio)))

    def run_baseline(
        self,
        staging_dir: Path,
        output_dir: Path,
        *,
        holdout_tasks: Sequence[HoldoutBenchmarkTask] | None = None,
        holdout_config_path: Path | None = None,
        pool: SnippetSandboxPool | None = None,
    ) -> StageProxyMetrics:
        """Evaluate ONLY the untouched base model (`val_ppl` on `rl_val` + locked holdout tasks)."""
        stack = _require_gpu_ml_stack(need_trl=False)
        torch = stack["torch"]
        transformers = stack["transformers"]

        transformers.set_seed(self.config.seed)
        if torch.cuda.is_available():
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        splits = load_staging_corpus_splits(staging_dir)

        active_tasks = list(holdout_tasks) if holdout_tasks is not None else []
        if not active_tasks:
            cfg_path = holdout_config_path or get_config_path("holdout_benchmarks.yaml")
            active_tasks = download_and_load_hf_benchmarks(cfg_path)
        active_tasks = self._stratified_subsample_holdouts(
            active_tasks, self.config.max_eval_tasks, seed=self.config.seed
        )

        out_root = Path(output_dir).resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        cached = self._load_cached_stage_metrics(
            out_root, "baseline", expected_tasks=len(active_tasks)
        )
        if cached is not None:
            write_baseline_reports(cached, out_root)
            return cached

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.config.base_model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        val_prompt_budget = max(256, int(self.config.max_seq_length) - 512)
        val_pairs = prepare_rl_val_perplexity_pairs(
            splits.rl_val_rows,
            tokenizer=tokenizer,
            use_chat_template=self.config.baseline_use_chat_template,
            max_prompt_tokens=val_prompt_budget,
            enable_thinking=self.config.enable_thinking,
        )

        use_bf16, use_fp16, torch_dtype = self._resolve_cuda_amp_and_dtype(self.config, torch)
        vllm_dtype = "bfloat16" if use_bf16 else ("float16" if use_fp16 else "auto")
        if torch.cuda.is_available():
            dev_map: Any = (
                {"": int(os.environ.get("LOCAL_RANK", "0"))}
                if torch.cuda.device_count() > 1
                else "auto"
            )
        else:
            dev_map = None

        model_holder: dict[str, Any] = {
            "model": self._load_base_model(transformers, torch, torch_dtype, dev_map)
        }

        def _exec_baseline(active_pool: SnippetSandboxPool) -> StageProxyMetrics:
            try:
                base_ppl = self.compute_conditional_val_ppl(
                    model_holder["model"], tokenizer, val_pairs
                )
                metrics = self._eval_stage_with_fast_backend(
                    stage="baseline",
                    checkpoint_id=self.config.base_model,
                    val_ppl=base_ppl,
                    tasks=active_tasks,
                    active_pool=active_pool,
                    out_root=out_root,
                    model_holder=model_holder,
                    tokenizer=tokenizer,
                    torch=torch,
                    transformers=transformers,
                    torch_dtype=torch_dtype,
                    dev_map=dev_map,
                    use_chat_template=self.config.baseline_use_chat_template,
                    vllm_dtype=vllm_dtype,
                    vllm_base_model_path=self.config.base_model,
                )
                write_baseline_reports(metrics, out_root)
                return metrics
            finally:
                model_holder["model"] = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if pool is not None:
            return _exec_baseline(pool)

        with tempfile.TemporaryDirectory(prefix="mbcorpus_baseline_pool_") as tmp_pool:
            owned_pool = SnippetSandboxPool(
                pool_dir=Path(tmp_pool),
                pool_size=self._resolve_sandbox_pool_size(),
            )
            return _exec_baseline(owned_pool)

    def run(
        self,
        staging_dir: Path,
        output_dir: Path,
        *,
        holdout_tasks: Sequence[HoldoutBenchmarkTask] | None = None,
        holdout_config_path: Path | None = None,
        replay_texts: Sequence[str] = (),
        sft_replay_examples: Sequence[Mapping[str, Any]] = (),
        pool: SnippetSandboxPool | None = None,
    ) -> ProxyAblationVerdict:
        """Execute full 4-stage proxy ablation (`Baseline` -> `+CPT` -> `+SFT` -> `+RLVR`) on GPU."""
        stack = _require_gpu_ml_stack(need_trl=self.config.rlvr_max_steps > 0)
        torch = stack["torch"]
        transformers = stack["transformers"]
        peft = stack["peft"]
        datasets_mod = stack["datasets"]
        trl_mod = stack.get("trl")

        transformers.set_seed(self.config.seed)
        if torch.cuda.is_available():
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        splits = load_staging_corpus_splits(staging_dir)
        moonbit_sft_examples = prepare_sft_chat_examples(splits.sft_rows)
        loaded_sft_replay: list[dict[str, Any]] = [dict(x) for x in sft_replay_examples]
        if self.config.sft_replay_jsonl is not None:
            loaded_sft_replay.extend(load_sft_replay_examples(self.config.sft_replay_jsonl))
        sft_examples, sft_replay_telemetry = mix_sft_with_replay(
            moonbit_sft_examples,
            loaded_sft_replay,
            replay_ratio=self.config.sft_replay_ratio,
            seed=self.config.seed,
        )
        if sft_replay_telemetry:
            print(
                f"[proxy_eval] Mixed SFT replay: {sft_replay_telemetry}",
                file=sys.stderr,
                flush=True,
            )

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.config.base_model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        val_prompt_budget = max(256, int(self.config.max_seq_length) - 512)
        val_pairs_raw = prepare_rl_val_perplexity_pairs(
            splits.rl_val_rows,
            tokenizer=tokenizer,
            use_chat_template=False,
            max_prompt_tokens=val_prompt_budget,
            enable_thinking=self.config.enable_thinking,
        )
        val_pairs_chat = prepare_rl_val_perplexity_pairs(
            splits.rl_val_rows,
            tokenizer=tokenizer,
            use_chat_template=True,
            max_prompt_tokens=val_prompt_budget,
            enable_thinking=self.config.enable_thinking,
        )
        val_pairs_base = (
            val_pairs_chat if self.config.baseline_use_chat_template else val_pairs_raw
        )

        native_fim = self._detect_native_fim_tokens(tokenizer)
        if native_fim is None and self.config.auto_disable_fim_without_native_tokens:
            effective_fim_rate = 0.0
            fim_prefix_tok, fim_suffix_tok, fim_middle_tok = ("<FIM_PREFIX>", "<FIM_SUFFIX>", "<FIM_MIDDLE>")
            if self.config.fim_rate > 0.0:
                print(
                    f"[proxy_eval] No native single-token FIM markers in tokenizer for "
                    f"'{self.config.base_model}'; auto-disabling FIM (effective_fim_rate=0.0).",
                    file=sys.stderr,
                )
        else:
            effective_fim_rate = float(self.config.fim_rate)
            fim_prefix_tok, fim_suffix_tok, fim_middle_tok = self._resolve_tokenizer_fim_tokens(tokenizer)

        active_tasks = list(holdout_tasks) if holdout_tasks is not None else []
        if not active_tasks:
            cfg_path = holdout_config_path or get_config_path("holdout_benchmarks.yaml")
            active_tasks = download_and_load_hf_benchmarks(cfg_path)
        active_tasks = self._stratified_subsample_holdouts(
            active_tasks, self.config.max_eval_tasks, seed=self.config.seed
        )

        out_root = Path(output_dir).resolve()
        ckpt_root = out_root / "checkpoints"
        ckpt_root.mkdir(parents=True, exist_ok=True)

        use_bf16, use_fp16, torch_dtype = self._resolve_cuda_amp_and_dtype(self.config, torch)
        vllm_dtype = "bfloat16" if use_bf16 else ("float16" if use_fp16 else "auto")

        if torch.cuda.is_available():
            dev_map: Any = (
                {"": int(os.environ.get("LOCAL_RANK", "0"))}
                if torch.cuda.device_count() > 1
                else "auto"
            )
        else:
            dev_map = None

        model_holder: dict[str, Any] = {"model": None}

        def _ensure_base_loaded(
            *,
            model_path_override: str | None = None,
            load_in_4bit_override: bool | None = None,
        ) -> Any:
            if model_holder["model"] is None:
                model_holder["model"] = self._load_base_model(
                    transformers,
                    torch,
                    torch_dtype,
                    dev_map,
                    model_path_override=model_path_override,
                    load_in_4bit_override=load_in_4bit_override,
                )
            return model_holder["model"]

        def _reload_clean_base(
            *,
            model_path_override: str | None = None,
            load_in_4bit_override: bool | None = None,
        ) -> Any:
            self._release_cuda_vram(model_holder, torch)
            base = self._load_base_model(
                transformers,
                torch,
                torch_dtype,
                dev_map,
                model_path_override=model_path_override,
                load_in_4bit_override=load_in_4bit_override,
            )
            model_holder["model"] = base
            return base

        def _ensure_merged_adapter_dir(
            *,
            base_model_path: str,
            adapter_dir: Path,
            merged_dir: Path,
        ) -> Path:
            stop_ids = self._collect_stop_token_ids(tokenizer)
            target_scale = float(self.config.merge_lora_scale)
            complete_marker = merged_dir / "merged_complete.json"
            if complete_marker.is_file():
                try:
                    prev_meta = json.loads(complete_marker.read_text(encoding="utf-8-sig"))
                    prev_scale = float(prev_meta.get("merge_lora_scale", 1.0))
                except Exception:
                    prev_scale = 1.0
                if math.isclose(prev_scale, target_scale, rel_tol=1e-6, abs_tol=1e-6):
                    self._sync_generation_config_eos_token_ids(merged_dir, stop_ids)
                    return merged_dir
            elif (merged_dir / "config.json").is_file() and math.isclose(
                target_scale, 1.0, rel_tol=1e-6, abs_tol=1e-6
            ):
                self._sync_generation_config_eos_token_ids(merged_dir, stop_ids)
                return merged_dir
            self._release_cuda_vram(model_holder, torch)
            # Always reload clean unquantized BF16 base on CPU before merging (never merge into NF4!)
            merge_dev_map: Any = (
                "cpu"
                if (
                    self.config.load_in_4bit
                    or self.config.grpo_load_in_4bit
                    or dev_map is not None
                )
                else dev_map
            )
            bf16_base = self._load_base_model(
                transformers,
                torch,
                torch_dtype,
                merge_dev_map,
                model_path_override=base_model_path,
                load_in_4bit_override=False,
            )
            peft_loaded = peft.PeftModel.from_pretrained(
                bf16_base, str(adapter_dir), is_trainable=False
            )
            if not math.isclose(target_scale, 1.0, rel_tol=1e-9, abs_tol=1e-9):
                scaled_n = scale_peft_lora_adapters(peft_loaded, target_scale)
                if scaled_n <= 0:
                    raise RuntimeError(
                        f"WiSE-FT merge scaling failed: merge_lora_scale={target_scale} "
                        f"affected {scaled_n} adapter entries; refusing to merge."
                    )
                print(
                    f"[proxy_eval] WiSE-FT LoRA merge scaling: scale={target_scale} "
                    f"(scaled {scaled_n} adapter layer/param entries before merge_and_unload).",
                    file=sys.stderr,
                    flush=True,
                )
            merged_model = peft_loaded.merge_and_unload()
            self._apply_stop_token_ids_to_model(merged_model, stop_ids)
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(merged_dir))
            if hasattr(tokenizer, "save_pretrained"):
                try:
                    tokenizer.save_pretrained(str(merged_dir))
                except Exception:
                    pass
            _copy_auxiliary_model_files(
                base_model_path,
                merged_dir,
                transformers,
                is_multimodal=_is_vlm_or_conditional_generation_config(
                    getattr(merged_model, "config", None)
                ),
            )
            self._sync_generation_config_eos_token_ids(
                merged_dir, stop_ids, model=merged_model
            )
            write_text_lf_nobom(
                complete_marker,
                json.dumps(
                    {
                        "base_model_path": base_model_path,
                        "adapter_dir": str(adapter_dir),
                        "merge_lora_scale": target_scale,
                        "merged": True,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
            )
            del merged_model, peft_loaded, bf16_base
            self._release_cuda_vram(model_holder, torch)
            return merged_dir

        def _prepare_trainable_peft(peft_model: Any) -> Any:
            if use_fp16:
                self._upcast_trainable_params_for_fp16(peft_model, torch)
            if self.config.gradient_checkpointing:
                if hasattr(peft_model, "gradient_checkpointing_enable"):
                    try:
                        peft_model.gradient_checkpointing_enable(
                            gradient_checkpointing_kwargs={"use_reentrant": False}
                        )
                    except TypeError:
                        peft_model.gradient_checkpointing_enable()
                if hasattr(peft_model, "enable_input_require_grads"):
                    peft_model.enable_input_require_grads()
            return peft_model

        raw_has_liger = bool(
            torch.cuda.is_available() and importlib.util.find_spec("liger_kernel") is not None
        )
        base_model_cfg = None
        if hasattr(transformers, "AutoConfig") and hasattr(
            transformers.AutoConfig, "from_pretrained"
        ):
            try:
                base_model_cfg = transformers.AutoConfig.from_pretrained(
                    self.config.base_model, trust_remote_code=True
                )
            except Exception:
                base_model_cfg = None
        has_liger, liger_skip_reason = should_enable_liger_kernel(
            has_liger=raw_has_liger,
            disable_liger=self.config.disable_liger,
            model_config=base_model_cfg,
        )
        if raw_has_liger and not has_liger and liger_skip_reason:
            print(
                f"[proxy_eval] Skipping use_liger_kernel=True: {liger_skip_reason}.",
                file=sys.stderr,
                flush=True,
            )

        def _effective_use_liger(active_model: Any = None) -> bool:
            if not has_liger:
                return False
            allow_liger, reason = should_enable_liger_kernel(
                has_liger=has_liger,
                disable_liger=self.config.disable_liger,
                model_config=base_model_cfg,
                model=active_model,
            )
            if not allow_liger and reason:
                print(
                    f"[proxy_eval] Skipping use_liger_kernel=True: {reason}.",
                    file=sys.stderr,
                    flush=True,
                )
            return allow_liger

        ta_sig_params = inspect.signature(transformers.TrainingArguments.__init__).parameters

        def _run_with_pool(active_pool: SnippetSandboxPool) -> ProxyAblationVerdict:
            stage_metrics: list[StageProxyMetrics] = []
            rl_difficulty_filter_summary: dict[str, Any] = {}
            rl_training_telemetry: dict[str, Any] = {}
            cpt_annealing_telemetry: dict[str, Any] = {}

            # Stage 1: Baseline (supports resuming from `--baseline-only` cache)
            cached_base = self._load_cached_stage_metrics(
                out_root, "baseline", expected_tasks=len(active_tasks)
            )
            if cached_base is not None:
                stage_metrics.append(cached_base)
            else:
                _ensure_base_loaded()
                base_ppl = self.compute_conditional_val_ppl(
                    model_holder["model"], tokenizer, val_pairs_base
                )
                base_metrics = self._eval_stage_with_fast_backend(
                    stage="baseline",
                    checkpoint_id=self.config.base_model,
                    val_ppl=base_ppl,
                    tasks=active_tasks,
                    active_pool=active_pool,
                    out_root=out_root,
                    model_holder=model_holder,
                    tokenizer=tokenizer,
                    torch=torch,
                    transformers=transformers,
                    torch_dtype=torch_dtype,
                    dev_map=dev_map,
                    use_chat_template=self.config.baseline_use_chat_template,
                    vllm_dtype=vllm_dtype,
                    vllm_base_model_path=self.config.base_model,
                )
                stage_metrics.append(base_metrics)

            cpt_collator = transformers.DataCollatorForSeq2Seq(
                tokenizer=tokenizer, padding=True, label_pad_token_id=-100
            )

            # Stage 2: +CPT (Windowed FIM + token-packed LoRA Causal LM with general replay)
            cpt_ckpt_dir = ckpt_root / "plus_cpt"
            active_sft_base_model = self.config.base_model
            if not self.config.skip_cpt:
                cpt_completed = self._is_stage_completed(cpt_ckpt_dir)
                cached_cpt = (
                    self._load_cached_stage_metrics(
                        out_root, "plus_cpt", expected_tasks=len(active_tasks)
                    )
                    if cpt_completed
                    else None
                )
                if cached_cpt is not None:
                    stage_metrics.append(cached_cpt)
                else:
                    if self.config.resume and cpt_completed:
                        print(
                            f"[proxy_eval] Resuming existing CPT adapter at {cpt_ckpt_dir} (skipping re-training).",
                            file=sys.stderr,
                        )
                        model_holder["model"] = peft.PeftModel.from_pretrained(
                            _reload_clean_base(), str(cpt_ckpt_dir), is_trainable=False
                        )
                    else:
                        use_wsd_anneal = int(self.config.cpt_anneal_steps) > 0
                        cpt_save_every = self._resolve_stage_save_steps(self.config.cpt_save_steps)

                        def _make_cpt_training_args(
                            out_dir_path: Path,
                            *,
                            max_steps: int,
                            lr: float,
                            scheduler: str,
                            warmup_steps: int,
                            seed_val: int,
                        ) -> Any:
                            kw: dict[str, Any] = {
                                "output_dir": str(out_dir_path),
                                "max_steps": max_steps,
                                "per_device_train_batch_size": self.config.per_device_train_batch_size,
                                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                                "learning_rate": lr,
                                "lr_scheduler_type": scheduler,
                                "warmup_steps": warmup_steps,
                                "bf16": use_bf16,
                                "fp16": use_fp16,
                                "gradient_checkpointing": self.config.gradient_checkpointing,
                                "logging_steps": 10,
                                "save_strategy": "steps" if cpt_save_every > 0 else "no",
                                "report_to": [],
                                "seed": seed_val,
                            }
                            if cpt_save_every > 0:
                                kw["save_steps"] = cpt_save_every
                                kw["save_total_limit"] = int(self.config.save_total_limit)
                            if (
                                self.config.gradient_checkpointing
                                and "gradient_checkpointing_kwargs" in ta_sig_params
                            ):
                                kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
                            if _effective_use_liger(model_holder.get("model")) and "use_liger_kernel" in ta_sig_params:
                                kw["use_liger_kernel"] = True
                            return transformers.TrainingArguments(**kw)

                        cpt_main_source_rows = select_cpt_main_rows(
                            splits.cpt_rows,
                            filter_tier=self.config.cpt_filter_tier,
                        )
                        if self.config.cpt_filter_tier:
                            print(
                                f"[proxy_eval] Filtered Stage 2A CPT rows to quality_tier="
                                f"{self.config.cpt_filter_tier!r}: {len(cpt_main_source_rows)}/{len(splits.cpt_rows)} rows.",
                                file=sys.stderr,
                                flush=True,
                            )

                        if not use_wsd_anneal:
                            cpt_ds, _ = self._build_cpt_tokenized_dataset(
                                cpt_main_source_rows,
                                tokenizer=tokenizer,
                                datasets_mod=datasets_mod,
                                fim_rate=effective_fim_rate,
                                fim_prefix_tok=fim_prefix_tok,
                                fim_suffix_tok=fim_suffix_tok,
                                fim_middle_tok=fim_middle_tok,
                                replay_texts=replay_texts,
                                replay_ratio=self.config.replay_ratio,
                                seed=self.config.seed,
                            )
                            base_for_cpt = _ensure_base_loaded()
                            lora_cfg = self._build_lora_config(peft, base_for_cpt, self.config)
                            model_holder["model"] = _prepare_trainable_peft(
                                peft.get_peft_model(base_for_cpt, lora_cfg)
                            )
                            del base_for_cpt

                            cpt_args = _make_cpt_training_args(
                                cpt_ckpt_dir,
                                max_steps=self.config.cpt_max_steps,
                                lr=self.config.learning_rate,
                                scheduler=self.config.lr_scheduler_type,
                                warmup_steps=self._compute_warmup_steps(self.config.cpt_max_steps),
                                seed_val=self.config.seed,
                            )
                            cpt_trainer = transformers.Trainer(
                                model=model_holder["model"],
                                args=cpt_args,
                                train_dataset=cpt_ds,
                                data_collator=cpt_collator,
                            )
                            last_cpt_ckpt = self._find_last_checkpoint(cpt_ckpt_dir, transformers)
                            self._call_trainer_train(cpt_trainer, last_cpt_ckpt)
                            model_holder["model"].save_pretrained(str(cpt_ckpt_dir))
                            self._write_stage_completed(
                                cpt_ckpt_dir,
                                stage="plus_cpt",
                                base_model=self.config.base_model,
                                max_steps=self.config.cpt_max_steps,
                            )
                            self._detach_trainer_refs(cpt_trainer)
                            del cpt_trainer, cpt_ds
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        else:
                            # Two-stage WSD CPT: Stage 2A (`plus_cpt_main` plateau) -> Stage 2B (`plus_cpt` decay)
                            cpt_main_ckpt_dir = ckpt_root / "plus_cpt_main"
                            cpt_main_completed = self._is_stage_completed(cpt_main_ckpt_dir)

                            if self.config.resume and cpt_main_completed:
                                print(
                                    f"[proxy_eval] Resuming completed Stage 2A CPT plateau at {cpt_main_ckpt_dir}; "
                                    "proceeding directly to Stage 2B WSD annealing.",
                                    file=sys.stderr,
                                )
                                model_holder["model"] = _prepare_trainable_peft(
                                    peft.PeftModel.from_pretrained(
                                        _reload_clean_base(),
                                        str(cpt_main_ckpt_dir),
                                        is_trainable=True,
                                    )
                                )
                            else:
                                cpt_main_ds, _ = self._build_cpt_tokenized_dataset(
                                    cpt_main_source_rows,
                                    tokenizer=tokenizer,
                                    datasets_mod=datasets_mod,
                                    fim_rate=effective_fim_rate,
                                    fim_prefix_tok=fim_prefix_tok,
                                    fim_suffix_tok=fim_suffix_tok,
                                    fim_middle_tok=fim_middle_tok,
                                    replay_texts=replay_texts,
                                    replay_ratio=self.config.replay_ratio,
                                    seed=self.config.seed,
                                )
                                base_for_cpt = _ensure_base_loaded()
                                lora_cfg = self._build_lora_config(peft, base_for_cpt, self.config)
                                model_holder["model"] = _prepare_trainable_peft(
                                    peft.get_peft_model(base_for_cpt, lora_cfg)
                                )
                                del base_for_cpt

                                main_scheduler = resolve_cpt_main_scheduler(self.config)
                                cpt_main_args = _make_cpt_training_args(
                                    cpt_main_ckpt_dir,
                                    max_steps=self.config.cpt_max_steps,
                                    lr=self.config.learning_rate,
                                    scheduler=main_scheduler,
                                    warmup_steps=self._compute_warmup_steps(self.config.cpt_max_steps),
                                    seed_val=self.config.seed,
                                )
                                cpt_main_trainer = transformers.Trainer(
                                    model=model_holder["model"],
                                    args=cpt_main_args,
                                    train_dataset=cpt_main_ds,
                                    data_collator=cpt_collator,
                                )
                                last_main_ckpt = self._find_last_checkpoint(
                                    cpt_main_ckpt_dir, transformers
                                )
                                self._call_trainer_train(cpt_main_trainer, last_main_ckpt)
                                model_holder["model"].save_pretrained(str(cpt_main_ckpt_dir))
                                self._write_stage_completed(
                                    cpt_main_ckpt_dir,
                                    stage="plus_cpt_main",
                                    base_model=self.config.base_model,
                                    max_steps=self.config.cpt_max_steps,
                                )
                                self._detach_trainer_refs(cpt_main_trainer)
                                del cpt_main_trainer, cpt_main_ds
                                gc.collect()
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                            # Stage 2B: High-quality WSD annealing on the SAME trainable LoRA adapter
                            anneal_rows = select_cpt_annealing_rows(
                                splits.cpt_rows,
                                target_tier=self.config.cpt_anneal_tier,
                                cpt_docs_rows=splits.cpt_docs_rows,
                                include_docs=self.config.cpt_anneal_include_docs,
                            )
                            eff_anneal_fim = (
                                float(self.config.cpt_anneal_fim_rate)
                                if self.config.cpt_anneal_fim_rate is not None
                                else effective_fim_rate
                            )
                            eff_anneal_replay = (
                                float(self.config.cpt_anneal_replay_ratio)
                                if self.config.cpt_anneal_replay_ratio is not None
                                else self.config.replay_ratio
                            )
                            eff_anneal_lr = (
                                float(self.config.cpt_anneal_learning_rate)
                                if self.config.cpt_anneal_learning_rate is not None
                                else float(self.config.learning_rate)
                            )
                            anneal_ds, anneal_chunks = self._build_cpt_tokenized_dataset(
                                anneal_rows,
                                tokenizer=tokenizer,
                                datasets_mod=datasets_mod,
                                fim_rate=eff_anneal_fim,
                                fim_prefix_tok=fim_prefix_tok,
                                fim_suffix_tok=fim_suffix_tok,
                                fim_middle_tok=fim_middle_tok,
                                replay_texts=replay_texts,
                                replay_ratio=eff_anneal_replay,
                                seed=self.config.seed + 1009,
                            )
                            est_anneal_epochs = estimate_cpt_anneal_epochs(
                                anneal_chunks,
                                anneal_steps=self.config.cpt_anneal_steps,
                                per_device_train_batch_size=self.config.per_device_train_batch_size,
                                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                            )
                            print(
                                f"[P5 CPT WSD Anneal] tier={self.config.cpt_anneal_tier!r} "
                                f"include_docs={self.config.cpt_anneal_include_docs} "
                                f"rows={len(anneal_rows)} chunks={anneal_chunks} "
                                f"steps={self.config.cpt_anneal_steps} lr={eff_anneal_lr} "
                                f"scheduler={self.config.cpt_anneal_scheduler} "
                                f"estimated_anneal_epochs={est_anneal_epochs:.2f}",
                                flush=True,
                            )
                            if est_anneal_epochs > 2.5:
                                print(
                                    f"[P5 CPT WSD Anneal WARNING] estimated_anneal_epochs="
                                    f"{est_anneal_epochs:.2f} > 2.5 on tier={self.config.cpt_anneal_tier!r}; "
                                    "risk of overfitting small annealing subset!",
                                    file=sys.stderr,
                                    flush=True,
                                )

                            cpt_anneal_args = _make_cpt_training_args(
                                cpt_ckpt_dir,
                                max_steps=self.config.cpt_anneal_steps,
                                lr=eff_anneal_lr,
                                scheduler=self.config.cpt_anneal_scheduler,
                                warmup_steps=0,
                                seed_val=self.config.seed + 1009,
                            )
                            cpt_anneal_trainer = transformers.Trainer(
                                model=model_holder["model"],
                                args=cpt_anneal_args,
                                train_dataset=anneal_ds,
                                data_collator=cpt_collator,
                            )
                            last_anneal_ckpt = self._find_last_checkpoint(
                                cpt_ckpt_dir, transformers
                            )
                            self._call_trainer_train(cpt_anneal_trainer, last_anneal_ckpt)
                            model_holder["model"].save_pretrained(str(cpt_ckpt_dir))
                            self._write_stage_completed(
                                cpt_ckpt_dir,
                                stage="plus_cpt",
                                base_model=self.config.base_model,
                                max_steps=self.config.cpt_anneal_steps,
                            )
                            cpt_annealing_telemetry.update(
                                {
                                    "cpt_anneal_steps": int(self.config.cpt_anneal_steps),
                                    "cpt_anneal_tier": self.config.cpt_anneal_tier,
                                    "cpt_anneal_include_docs": bool(
                                        self.config.cpt_anneal_include_docs
                                    ),
                                    "cpt_anneal_source_rows": len(anneal_rows),
                                    "cpt_anneal_packed_chunks": anneal_chunks,
                                    "cpt_anneal_learning_rate": eff_anneal_lr,
                                    "cpt_anneal_scheduler": self.config.cpt_anneal_scheduler,
                                    "estimated_anneal_epochs": round(est_anneal_epochs, 4),
                                }
                            )
                            self._detach_trainer_refs(cpt_anneal_trainer)
                            del cpt_anneal_trainer, anneal_ds, anneal_rows
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                    cpt_ppl = self.compute_conditional_val_ppl(
                        model_holder["model"], tokenizer, val_pairs_base
                    )
                    cpt_metrics = self._eval_stage_with_fast_backend(
                        stage="plus_cpt",
                        checkpoint_id=str(cpt_ckpt_dir.name),
                        val_ppl=cpt_ppl,
                        tasks=active_tasks,
                        active_pool=active_pool,
                        out_root=out_root,
                        model_holder=model_holder,
                        tokenizer=tokenizer,
                        torch=torch,
                        transformers=transformers,
                        torch_dtype=torch_dtype,
                        dev_map=dev_map,
                        use_chat_template=self.config.baseline_use_chat_template,
                        vllm_dtype=vllm_dtype,
                        vllm_base_model_path=self.config.base_model,
                        vllm_lora_dir=cpt_ckpt_dir,
                    )
                    stage_metrics.append(cpt_metrics)

                if self.config.merge_cpt_before_sft:
                    cpt_merged_dir = _ensure_merged_adapter_dir(
                        base_model_path=self.config.base_model,
                        adapter_dir=cpt_ckpt_dir,
                        merged_dir=self._resolve_merged_dir(
                            ckpt_root, self.config.merged_cache_dir, "cpt_merged"
                        ),
                    )
                    active_sft_base_model = str(cpt_merged_dir)

            # Stage 3: +SFT (or `sft_only` when `--skip-cpt` is enabled)
            sft_stage_name: ProxyStageName = "sft_only" if self.config.skip_cpt else "plus_sft"
            sft_ckpt_dir = ckpt_root / sft_stage_name
            sft_completed = self._is_stage_completed(sft_ckpt_dir)
            cached_sft = (
                self._load_cached_stage_metrics(
                    out_root, sft_stage_name, expected_tasks=len(active_tasks)
                )
                if sft_completed
                else None
            )
            if cached_sft is not None:
                stage_metrics.append(cached_sft)
            else:
                if self.config.resume and sft_completed:
                    print(
                        f"[proxy_eval] Resuming existing SFT adapter at {sft_ckpt_dir} (skipping re-training).",
                        file=sys.stderr,
                    )
                    model_holder["model"] = peft.PeftModel.from_pretrained(
                        _reload_clean_base(model_path_override=active_sft_base_model),
                        str(sft_ckpt_dir),
                        is_trainable=False,
                    )
                else:
                    if self.config.skip_cpt or self.config.merge_cpt_before_sft:
                        base_for_sft = _reload_clean_base(
                            model_path_override=active_sft_base_model
                        )
                        sft_lora_cfg = self._build_lora_config(peft, base_for_sft, self.config)
                        model_holder["model"] = _prepare_trainable_peft(
                            peft.get_peft_model(base_for_sft, sft_lora_cfg)
                        )
                        del base_for_sft
                    elif model_holder["model"] is None or not any(
                        getattr(p, "requires_grad", False) for p in model_holder["model"].parameters()
                    ):
                        model_holder["model"] = _prepare_trainable_peft(
                            peft.PeftModel.from_pretrained(
                                _reload_clean_base(model_path_override=active_sft_base_model),
                                str(cpt_ckpt_dir),
                                is_trainable=True,
                            )
                        )
                    else:
                        model_holder["model"] = _prepare_trainable_peft(model_holder["model"])
                    sft_encoded, sft_skipped_over_len = self._encode_sft_dataset_masked_chat(
                        tokenizer,
                        sft_examples,
                        self.config.max_seq_length,
                        default_enable_thinking=self.config.enable_thinking,
                    )
                    if sft_skipped_over_len:
                        print(
                            f"[proxy_eval] Filtered {sft_skipped_over_len} over-length multi-turn "
                            f"SFT sample(s) exceeding max_seq_length={self.config.max_seq_length}.",
                            file=sys.stderr,
                        )
                    if not sft_encoded:
                        raise ValueError(
                            f"All SFT examples were filtered out by max_seq_length={self.config.max_seq_length}"
                        )
                    sft_ds = datasets_mod.Dataset.from_list(sft_encoded)
                    sft_save_every = self._resolve_stage_save_steps(self.config.sft_save_steps)
                    sft_args_kwargs: dict[str, Any] = {
                        "output_dir": str(sft_ckpt_dir),
                        "max_steps": self.config.sft_max_steps,
                        "per_device_train_batch_size": self.config.per_device_train_batch_size,
                        "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                        "learning_rate": self.config.learning_rate * 0.5,
                        "lr_scheduler_type": self.config.lr_scheduler_type,
                        "warmup_steps": self._compute_warmup_steps(self.config.sft_max_steps),
                        "bf16": use_bf16,
                        "fp16": use_fp16,
                        "gradient_checkpointing": self.config.gradient_checkpointing,
                        "logging_steps": 10,
                        "save_strategy": "steps" if sft_save_every > 0 else "no",
                        "report_to": [],
                        "seed": self.config.seed,
                    }
                    if sft_save_every > 0:
                        sft_args_kwargs["save_steps"] = sft_save_every
                        sft_args_kwargs["save_total_limit"] = int(self.config.save_total_limit)
                    if self.config.gradient_checkpointing and "gradient_checkpointing_kwargs" in ta_sig_params:
                        sft_args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
                    if _effective_use_liger(model_holder.get("model")) and "use_liger_kernel" in ta_sig_params:
                        sft_args_kwargs["use_liger_kernel"] = True
                    sft_args = transformers.TrainingArguments(**sft_args_kwargs)
                    sft_trainer = transformers.Trainer(
                        model=model_holder["model"],
                        args=sft_args,
                        train_dataset=sft_ds,
                        data_collator=cpt_collator,
                    )
                    last_sft_ckpt = self._find_last_checkpoint(sft_ckpt_dir, transformers)
                    self._call_trainer_train(sft_trainer, last_sft_ckpt)
                    model_holder["model"].save_pretrained(str(sft_ckpt_dir))
                    self._write_stage_completed(
                        sft_ckpt_dir,
                        stage=sft_stage_name,
                        base_model=active_sft_base_model,
                        max_steps=self.config.sft_max_steps,
                    )
                    self._detach_trainer_refs(sft_trainer)
                    del sft_trainer, sft_ds, sft_encoded
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                sft_ppl = self.compute_conditional_val_ppl(
                    model_holder["model"], tokenizer, val_pairs_chat
                )
                sft_metrics = self._eval_stage_with_fast_backend(
                    stage=sft_stage_name,
                    checkpoint_id=str(sft_ckpt_dir.name),
                    val_ppl=sft_ppl,
                    tasks=active_tasks,
                    active_pool=active_pool,
                    out_root=out_root,
                    model_holder=model_holder,
                    tokenizer=tokenizer,
                    torch=torch,
                    transformers=transformers,
                    torch_dtype=torch_dtype,
                    dev_map=dev_map,
                    use_chat_template=True,
                    vllm_dtype=vllm_dtype,
                    vllm_base_model_path=active_sft_base_model,
                    vllm_lora_dir=sft_ckpt_dir,
                )
                stage_metrics.append(sft_metrics)

            # Stage 4: +RLVR (GRPO wired to `trl_reward_func`, optional 4-bit QLoRA handoff or TRL vLLM)
            if self.config.rlvr_max_steps > 0:
                if not splits.rl_train_rows:
                    raise ValueError(
                        "rlvr_max_steps > 0 but rl_verifiable train split (rl_train) is empty!"
                    )
                if trl_mod is None:
                    raise ImportError("trl is required when rlvr_max_steps > 0")

                rl_ckpt_dir = ckpt_root / "plus_rlvr"
                sft_merged_dir = self._resolve_merged_dir(
                    ckpt_root, self.config.merged_cache_dir, "sft_merged"
                )
                rl_completed = self._is_stage_completed(rl_ckpt_dir)
                cached_rlvr = (
                    self._load_cached_stage_metrics(
                        out_root, "plus_rlvr", expected_tasks=len(active_tasks)
                    )
                    if rl_completed
                    else None
                )
                if cached_rlvr is not None:
                    stage_metrics.append(cached_rlvr)
                elif self.config.resume and rl_completed:
                    print(
                        f"[proxy_eval] Resuming existing RLVR adapter at {rl_ckpt_dir} (skipping re-training).",
                        file=sys.stderr,
                    )
                    if self.config.grpo_load_in_4bit:
                        rl_eval_base_model = str(
                            _ensure_merged_adapter_dir(
                                base_model_path=active_sft_base_model,
                                adapter_dir=sft_ckpt_dir,
                                merged_dir=sft_merged_dir,
                            )
                        )
                        rl_eval_base = _reload_clean_base(
                            model_path_override=rl_eval_base_model,
                            load_in_4bit_override=False,
                        )
                    else:
                        rl_eval_base_model = active_sft_base_model
                        rl_eval_base = _reload_clean_base(
                            model_path_override=rl_eval_base_model
                        )
                    model_holder["model"] = peft.PeftModel.from_pretrained(
                        rl_eval_base, str(rl_ckpt_dir), is_trainable=False
                    )
                    del rl_eval_base
                    rl_ppl = self.compute_conditional_val_ppl(
                        model_holder["model"], tokenizer, val_pairs_chat
                    )
                    rlvr_metrics = self._eval_stage_with_fast_backend(
                        stage="plus_rlvr",
                        checkpoint_id=str(rl_ckpt_dir.name),
                        val_ppl=rl_ppl,
                        tasks=active_tasks,
                        active_pool=active_pool,
                        out_root=out_root,
                        model_holder=model_holder,
                        tokenizer=tokenizer,
                        torch=torch,
                        transformers=transformers,
                        torch_dtype=torch_dtype,
                        dev_map=dev_map,
                        use_chat_template=True,
                        vllm_dtype=vllm_dtype,
                        vllm_base_model_path=rl_eval_base_model,
                        vllm_lora_dir=rl_ckpt_dir,
                    )
                    stage_metrics.append(rlvr_metrics)
                else:
                    if self.config.grpo_load_in_4bit:
                        # BF16 SFT -> merge into `sft_merged` -> release BF16 -> load 4-bit NF4 + fresh GRPO LoRA
                        rl_eval_base_model = str(
                            _ensure_merged_adapter_dir(
                                base_model_path=active_sft_base_model,
                                adapter_dir=sft_ckpt_dir,
                                merged_dir=sft_merged_dir,
                            )
                        )
                        q4_base = _reload_clean_base(
                            model_path_override=rl_eval_base_model,
                            load_in_4bit_override=True,
                        )
                        grpo_lora_cfg = self._build_lora_config(peft, q4_base, self.config)
                        model_holder["model"] = _prepare_trainable_peft(
                            peft.get_peft_model(q4_base, grpo_lora_cfg)
                        )
                        del q4_base
                    else:
                        rl_eval_base_model = active_sft_base_model
                        if model_holder["model"] is None or not any(
                            getattr(p, "requires_grad", False)
                            for p in model_holder["model"].parameters()
                        ):
                            model_holder["model"] = _prepare_trainable_peft(
                                peft.PeftModel.from_pretrained(
                                    _reload_clean_base(model_path_override=active_sft_base_model),
                                    str(sft_ckpt_dir),
                                    is_trainable=True,
                                )
                            )
                        else:
                            model_holder["model"] = _prepare_trainable_peft(model_holder["model"])

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    low_vram_gpu = False
                    if torch.cuda.is_available() and hasattr(torch.cuda, "get_device_properties"):
                        try:
                            vram_bytes = int(torch.cuda.get_device_properties(0).total_memory)
                            low_vram_gpu = vram_bytes < (20 * 1024 * 1024 * 1024)
                        except Exception:
                            low_vram_gpu = False

                    effective_num_gen = (
                        min(self.config.grpo_num_generations, 2)
                        if (low_vram_gpu and not self.config.grpo_load_in_4bit)
                        else self.config.grpo_num_generations
                    )
                    # Decouple `low_vram_gpu` from `--grpo-max-completion-length`:
                    # never silently clamp an explicit `grpo_max_completion_length` down to 384.
                    base_rl_max_comp = int(
                        self.config.grpo_max_completion_length or self.config.max_new_tokens
                    )
                    effective_rl_max_comp = base_rl_max_comp
                    effective_rl_grad_accum = (
                        max(2, self.config.gradient_accumulation_steps // 2)
                        if low_vram_gpu
                        else max(1, self.config.gradient_accumulation_steps // 2)
                    )
                    max_rl_prompt_tokens = min(
                        3072, max(512, self.config.max_seq_length - effective_rl_max_comp)
                    )
                    max_rl_prompt_chars = max(1024, max_rl_prompt_tokens * 4)

                    filtered_rl_rows, rl_diff_summary = filter_rl_train_rows_by_pass_rate(
                        splits.rl_train_rows,
                        manifest_path=self.config.rl_pass_rate_manifest,
                        min_pass_rate=self.config.rl_min_pass_rate,
                        max_pass_rate=self.config.rl_max_pass_rate,
                    )
                    rl_difficulty_filter_summary.update(rl_diff_summary)
                    if (
                        self.config.rl_pass_rate_manifest is not None
                        or self.config.rl_min_pass_rate is not None
                        or self.config.rl_max_pass_rate is not None
                    ):
                        print(
                            "[P4 RL Difficulty Filter] "
                            f"kept={rl_diff_summary['kept_after_difficulty_filter']}/"
                            f"{rl_diff_summary['total_rl_train']} "
                            f"(dropped_too_hard={rl_diff_summary['dropped_too_hard']}, "
                            f"dropped_too_easy={rl_diff_summary['dropped_too_easy']}, "
                            f"missing={rl_diff_summary['missing_manifest_count']})",
                            flush=True,
                        )

                    rl_records: list[dict[str, Any]] = []
                    for idx, r in enumerate(filtered_rl_rows):
                        coerced_sf = _coerce_scaffold_files(r.get("scaffold_files"))
                        raw_rl_prompt = (
                            _to_list(r["prompt"])
                            if _is_seq_like(r.get("prompt"))
                            else str(r["prompt"])
                        )
                        bounded_prompt = self._bound_rl_prompt_scaffold_preview(
                            raw_rl_prompt,
                            max_rl_prompt_chars,
                            tokenizer=tokenizer,
                            max_prompt_tokens=max_rl_prompt_tokens,
                        )
                        prepared_prompt = self._prepare_rl_prompt_for_grpo(
                            tokenizer,
                            bounded_prompt,
                            enable_thinking=self.config.enable_thinking,
                        )
                        rl_records.append(
                            {
                                "data_source": str(r.get("data_source") or "moonbit_corpus_rlvr"),
                                "prompt": prepared_prompt,
                                "reward_model": json.dumps(r["reward_model"], ensure_ascii=False)
                                if isinstance(r.get("reward_model"), Mapping)
                                else r.get("reward_model"),
                                "scaffold_files": [
                                    {"key": k, "value": v} for k, v in sorted(coerced_sf.items())
                                ],
                                "id": str(r.get("id") or f"rl_{idx}"),
                                "target_file": str(r.get("target_file") or "impl.mbt"),
                                "public_tests": str(r.get("public_tests") or ""),
                                "hidden_tests": str(r.get("hidden_tests") or ""),
                                "expected_test_count": int(r.get("expected_test_count") or 1),
                            }
                        )
                    rl_ds = datasets_mod.Dataset.from_list(rl_records)

                    grpo_sig_params = inspect.signature(trl_mod.GRPOConfig.__init__).parameters
                    use_microbatch_grpo = (
                        "steps_per_generation" in grpo_sig_params and effective_num_gen >= 2
                    )
                    grpo_bs = 1 if use_microbatch_grpo else effective_num_gen
                    if self.config.grpo_grad_accum is not None:
                        grpo_grad_accum = max(1, int(self.config.grpo_grad_accum))
                    else:
                        grpo_grad_accum = (
                            max(effective_num_gen, effective_rl_grad_accum * effective_num_gen)
                            if use_microbatch_grpo
                            else effective_rl_grad_accum
                        )
                    rlvr_save_every = self._resolve_stage_save_steps(self.config.rlvr_save_steps)
                    grpo_kwargs: dict[str, Any] = {
                        "output_dir": str(rl_ckpt_dir),
                        "max_steps": self.config.rlvr_max_steps,
                        "learning_rate": self.config.rlvr_learning_rate,
                        "lr_scheduler_type": self.config.lr_scheduler_type,
                        "warmup_steps": self._compute_warmup_steps(self.config.rlvr_max_steps),
                        "per_device_train_batch_size": grpo_bs,
                        "gradient_accumulation_steps": grpo_grad_accum,
                        "num_generations": effective_num_gen,
                        "max_completion_length": effective_rl_max_comp,
                        "bf16": use_bf16,
                        "fp16": use_fp16,
                        "gradient_checkpointing": self.config.gradient_checkpointing,
                        "logging_steps": 5,
                        "save_strategy": "steps" if rlvr_save_every > 0 else "no",
                        "report_to": [],
                        "seed": self.config.seed,
                    }
                    if rlvr_save_every > 0:
                        grpo_kwargs["save_steps"] = rlvr_save_every
                        grpo_kwargs["save_total_limit"] = int(self.config.save_total_limit)
                    eff_grpo_optim = self.config.grpo_optim or (
                        "paged_adamw_8bit" if self.config.grpo_load_in_4bit else None
                    )
                    if eff_grpo_optim and "optim" in grpo_sig_params:
                        grpo_kwargs["optim"] = eff_grpo_optim
                    if use_microbatch_grpo:
                        grpo_kwargs["steps_per_generation"] = effective_num_gen
                    if self.config.gradient_checkpointing and "gradient_checkpointing_kwargs" in grpo_sig_params:
                        grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
                    if _effective_use_liger(model_holder.get("model")) and "use_liger_kernel" in grpo_sig_params:
                        grpo_kwargs["use_liger_kernel"] = True
                    if self.config.enable_thinking is not None and "chat_template_kwargs" in grpo_sig_params:
                        ct_kw = dict(grpo_kwargs.get("chat_template_kwargs") or {})
                        ct_kw.setdefault("enable_thinking", bool(self.config.enable_thinking))
                        grpo_kwargs["chat_template_kwargs"] = ct_kw
                    if (
                        self.config.use_vllm_grpo
                        and torch.cuda.is_available()
                        and importlib.util.find_spec("vllm") is not None
                        and "use_vllm" in grpo_sig_params
                    ):
                        grpo_kwargs["use_vllm"] = True
                        if "vllm_mode" in grpo_sig_params:
                            grpo_kwargs["vllm_mode"] = self.config.grpo_vllm_mode
                        if "vllm_gpu_memory_utilization" in grpo_sig_params:
                            grpo_kwargs["vllm_gpu_memory_utilization"] = float(
                                self.config.grpo_vllm_gpu_memory_utilization
                            )
                        if "vllm_enable_sleep_mode" in grpo_sig_params:
                            grpo_kwargs["vllm_enable_sleep_mode"] = True
                        if "vllm_max_model_length" in grpo_sig_params:
                            grpo_kwargs["vllm_max_model_length"] = int(self.config.max_seq_length)

                    grpo_stop_ids = self._collect_stop_token_ids(tokenizer)
                    grpo_eos_val = self._format_eos_token_id_value(grpo_stop_ids)
                    if grpo_eos_val is not None:
                        self._apply_stop_token_ids_to_model(model_holder["model"], grpo_stop_ids)
                        if "generation_kwargs" in grpo_sig_params:
                            gen_kw = dict(grpo_kwargs.get("generation_kwargs") or {})
                            gen_kw["eos_token_id"] = (
                                list(grpo_eos_val) if isinstance(grpo_eos_val, list) else grpo_eos_val
                            )
                            grpo_kwargs["generation_kwargs"] = gen_kw

                    resolved_mc_dir, resolved_mc_allowed = resolve_or_extract_mooncakes_cache(
                        self.config.mooncakes_cache_dir,
                        staging_or_parquet_dir=Path(staging_dir),
                        extract_root=out_root / "offline_mooncakes_cache",
                    )
                    effective_mc_allowed = (
                        frozenset(self.config.allowed_external_deps)
                        if self.config.allowed_external_deps is not None
                        else resolved_mc_allowed
                    )
                    rl_verifier_cfg = RewardVerifierConfig.from_yaml(
                        pool_size=self._resolve_sandbox_pool_size(),
                        mooncakes_cache_dir=resolved_mc_dir,
                        allowed_external_deps=effective_mc_allowed,
                    )

                    grpo_kwargs, grpo_notices = configure_grpo_loss_and_args(
                        self.config,
                        trl_mod.GRPOConfig,
                        grpo_kwargs,
                        lora_target_modules=self.config.lora_target_modules,
                        model=model_holder["model"],
                    )
                    for notice in grpo_notices:
                        print(notice, flush=True)
                    if (
                        self.config.grpo_cast_lm_head_to_fp32
                        and "cast_lm_head_to_fp32" not in grpo_sig_params
                    ):
                        lm_head_mod = getattr(model_holder["model"], "lm_head", None)
                        if lm_head_mod is None and hasattr(model_holder["model"], "get_output_embeddings"):
                            lm_head_mod = model_holder["model"].get_output_embeddings()
                        if lm_head_mod is not None and hasattr(lm_head_mod, "to"):
                            lm_head_mod.to(dtype=torch.float32)

                    grpo_cfg = instantiate_grpo_config(
                        trl_mod.GRPOConfig,
                        grpo_kwargs,
                        requested_loss_type=self.config.grpo_loss_type,
                    )
                    trainer_cls = (
                        build_filtered_cispo_trainer_class(trl_mod.GRPOTrainer)
                        if self.config.grpo_filter_zero_std_groups
                        else trl_mod.GRPOTrainer
                    )
                    with RlvrRewardVerifier(config=rl_verifier_cfg) as rl_verifier_inst:

                        def _bound_trl_reward_func(
                            prompts: Sequence[Any],
                            completions: Sequence[Any],
                            ground_truth: Sequence[Any] | None = None,
                            **r_kwargs: Any,
                        ) -> list[float]:
                            return trl_reward_func(
                                prompts,
                                completions,
                                ground_truth=ground_truth,
                                verifier=rl_verifier_inst,
                                **r_kwargs,
                            )

                        grpo_trainer = trainer_cls(
                            model=model_holder["model"],
                            reward_funcs=[_bound_trl_reward_func],
                            args=grpo_cfg,
                            train_dataset=rl_ds,
                            processing_class=tokenizer,
                            peft_config=None,
                        )
                        if grpo_eos_val is not None:
                            self._apply_stop_token_ids_to_model(grpo_trainer.model, grpo_stop_ids)
                            trainer_gen_cfg = getattr(grpo_trainer, "generation_config", None)
                            if trainer_gen_cfg is not None:
                                try:
                                    trainer_gen_cfg.eos_token_id = (
                                        list(grpo_eos_val)
                                        if isinstance(grpo_eos_val, list)
                                        else grpo_eos_val
                                    )
                                except Exception:
                                    pass
                        if use_fp16:
                            self._upcast_trainable_params_for_fp16(grpo_trainer.model, torch)
                        last_rl_ckpt = self._find_last_checkpoint(rl_ckpt_dir, transformers)
                        self._call_trainer_train(grpo_trainer, last_rl_ckpt)
                        model_holder["model"] = grpo_trainer.model

                    # Remove any TRL-created `"ref"` PEFT adapter before saving/evaluating `"default"`.
                    peft_cfgs = getattr(model_holder["model"], "peft_config", None)
                    if (
                        isinstance(peft_cfgs, Mapping)
                        and "ref" in peft_cfgs
                        and hasattr(model_holder["model"], "delete_adapter")
                    ):
                        model_holder["model"].delete_adapter("ref")
                    model_holder["model"].save_pretrained(str(rl_ckpt_dir))
                    self._write_stage_completed(
                        rl_ckpt_dir,
                        stage="plus_rlvr",
                        base_model=rl_eval_base_model,
                        max_steps=self.config.rlvr_max_steps,
                    )

                    log_summary = extract_grpo_log_summary(
                        getattr(grpo_trainer.state, "log_history", [])
                    )
                    rl_mean = log_summary["rl_train_reward_mean"]
                    rl_collapsed = bool(log_summary["rl_reward_collapsed"])
                    rl_training_telemetry.update(
                        {
                            "grpo_loss_type": self.config.grpo_loss_type,
                            "effective_epsilon_high": grpo_kwargs.get("epsilon_high"),
                            "grpo_beta": grpo_kwargs.get("beta"),
                            "grpo_num_iterations": grpo_kwargs.get("num_iterations", self.config.grpo_num_iterations),
                            "grpo_filter_zero_std_groups": bool(self.config.grpo_filter_zero_std_groups),
                            "cispo_clip_ratio_mean": log_summary["cispo_clip_ratio_mean"],
                            "cispo_clip_ratio_last": log_summary["cispo_clip_ratio_last"],
                            "frac_reward_zero_std_mean": log_summary["frac_reward_zero_std_mean"],
                            "frac_reward_zero_std_last": log_summary["frac_reward_zero_std_last"],
                            "filtered_zero_std_groups": int(
                                getattr(grpo_trainer, "filtered_zero_std_groups", 0)
                            ),
                            "filtered_zero_std_microbatches": int(
                                getattr(grpo_trainer, "filtered_zero_std_microbatches", 0)
                            ),
                        }
                    )

                    # Release colocated TRL vLLM engine VRAM cleanly before eval worker runs.
                    vllm_gen = getattr(grpo_trainer, "vllm_generation", None)
                    vllm_llm = getattr(vllm_gen, "llm", None) if vllm_gen is not None else None
                    if vllm_llm is not None and hasattr(vllm_llm, "sleep"):
                        try:
                            vllm_llm.sleep(level=2)
                        except Exception:
                            pass
                    self._detach_trainer_refs(grpo_trainer)
                    del vllm_llm, vllm_gen, grpo_trainer, rl_ds, rl_records
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    if self.config.grpo_load_in_4bit:
                        # Release 4-bit GRPO model and reload BF16 `sft_merged` + `rl_ckpt_dir`
                        # so `val_ppl` and vLLM eval run in the exact same BF16 precision as SFT!
                        bf16_eval_base = _reload_clean_base(
                            model_path_override=rl_eval_base_model,
                            load_in_4bit_override=False,
                        )
                        model_holder["model"] = peft.PeftModel.from_pretrained(
                            bf16_eval_base, str(rl_ckpt_dir), is_trainable=False
                        )
                        del bf16_eval_base

                    rl_ppl = self.compute_conditional_val_ppl(
                        model_holder["model"], tokenizer, val_pairs_chat
                    )
                    rlvr_metrics = self._eval_stage_with_fast_backend(
                        stage="plus_rlvr",
                        checkpoint_id=str(rl_ckpt_dir.name),
                        val_ppl=rl_ppl,
                        tasks=active_tasks,
                        active_pool=active_pool,
                        out_root=out_root,
                        model_holder=model_holder,
                        tokenizer=tokenizer,
                        torch=torch,
                        transformers=transformers,
                        torch_dtype=torch_dtype,
                        dev_map=dev_map,
                        use_chat_template=True,
                        vllm_dtype=vllm_dtype,
                        vllm_base_model_path=rl_eval_base_model,
                        vllm_lora_dir=rl_ckpt_dir,
                        rl_train_reward_mean=rl_mean,
                        rl_reward_collapsed=rl_collapsed,
                    )
                    stage_metrics.append(rlvr_metrics)

            model_holder["model"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            all_training_texts: list[str] = []
            if not self.config.skip_post_train_decontam:
                include_cpt_docs_decontam = (
                    not self.config.skip_cpt
                    and int(self.config.cpt_anneal_steps) > 0
                    and bool(self.config.cpt_anneal_include_docs)
                )
                all_training_texts = self._collect_post_train_decontam_texts(
                    splits.cpt_rows,
                    sft_examples,
                    splits.rl_train_rows,
                    splits.rl_val_rows,
                    cpt_docs_rows=splits.cpt_docs_rows if include_cpt_docs_decontam else (),
                )

            stage_mcnemar = compute_stage_paired_mcnemar_from_dir(
                stage_metrics, out_root / "stages"
            )
            verdict = evaluate_ablation_progression(
                stage_metrics,
                holdout_tasks=active_tasks,
                training_texts=all_training_texts,
                paired_mcnemar=stage_mcnemar,
                rl_difficulty_filter=rl_difficulty_filter_summary,
                rl_training_telemetry=rl_training_telemetry,
                cpt_annealing_telemetry=cpt_annealing_telemetry,
                sft_replay_telemetry=sft_replay_telemetry,
            )
            write_proxy_ablation_reports(verdict, out_root)
            return verdict

        if pool is not None:
            return _run_with_pool(pool)

        with tempfile.TemporaryDirectory(prefix="mbcorpus_proxy_pool_") as tmp_pool:
            owned_pool = SnippetSandboxPool(
                pool_dir=Path(tmp_pool),
                pool_size=self._resolve_sandbox_pool_size(),
            )
            return _run_with_pool(owned_pool)


def build_demo_holdout_tasks(
    migrator: SafeSyntaxMigrator | None = None,
) -> list[HoldoutBenchmarkTask]:
    """Construct 3 representative pre-1.0 holdout tasks (`humaneval/0`, `mbpp/0`, `mceval_hard/0`)
    and upgrade their legacy `assert_eq!` test suites to MoonBit 1.0 via `adapt_benchmark_tests_to_1_0`.
    """
    mig = migrator or SafeSyntaxMigrator()

    he_prompt = (
        "/// Check if in given array of numbers, are any two numbers closer to each other than\n"
        "/// given threshold.\n"
        "fn has_close_elements(numbers : Array[Double], threshold : Double) -> Bool {"
    )
    he_raw_tests = (
        "test {\n"
        "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3), true)\n"
        "  assert_eq!(has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05), false)\n"
        "  assert_eq!(has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95), true)\n"
        "  assert_eq!(has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.8), false)\n"
        "}\n"
    )

    mbpp_prompt = (
        "/// Find the minimum cost path to reach (m, n) from (0, 0) in a 2D cost grid\n"
        "/// moving right, down, or diagonally down-right.\n"
        "fn min_cost(cost : Array[Array[Int]], m : Int, n : Int) -> Int {"
    )
    mbpp_raw_tests = (
        "test {\n"
        "  assert_eq!(min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2), 8)\n"
        "  assert_eq!(min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2), 12)\n"
        "  assert_eq!(min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2), 16)\n"
        "}\n"
    )

    mc_prompt = (
        "/// Find all amicable number pairs (a, b) with a < b within the given limit.\n"
        "fn find_amicable_numbers(limit : Int) -> Array[(Int, Int)] {"
    )
    mc_raw_tests = (
        "test {\n"
        "  assert_eq!(find_amicable_numbers(300), [(220, 284)])\n"
        "  assert_eq!(find_amicable_numbers(2000), [(220, 284), (1184, 1210)])\n"
        "  assert_eq!(find_amicable_numbers(100), [])\n"
        "}\n"
    )

    return [
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/0",
            original_id="HumanEval/0",
            raw_prompt=he_prompt,
            raw_tests=he_raw_tests,
            adapted_1_0_tests=adapt_benchmark_tests_to_1_0(he_raw_tests, mig),
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/0",
            original_id="MBPP/1",
            raw_prompt=mbpp_prompt,
            raw_tests=mbpp_raw_tests,
            adapted_1_0_tests=adapt_benchmark_tests_to_1_0(mbpp_raw_tests, mig),
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mceval_hard",
            task_id="mceval_hard/0",
            original_id="MoonBit/15",
            raw_prompt=mc_prompt,
            raw_tests=mc_raw_tests,
            adapted_1_0_tests=adapt_benchmark_tests_to_1_0(mc_raw_tests, mig),
            expected_test_count=1,
        ),
    ]


def demo_stage_completion_generator(
    stage: ProxyStageName,
) -> Callable[[HoldoutBenchmarkTask], str]:
    """Return a deterministic synthetic completion generator for `--demo-sandbox` verification.

    Progression across the 3 MoonBit 1.0 holdout tasks (`humaneval/0`, `mbpp/0`, `mceval_hard/0`):
      - `baseline`: Rust `i32` / `.len()` syntax hallucinations -> compiles 0/3, passes 0/3.
      - `plus_cpt`: valid MoonBit 1.0 syntax on `humaneval/0` (compiles 1/3, passes 0/3).
      - `plus_sft`: clean zero-warning MoonBit 1.0 on all 3/3 -> compiles 3/3, passes 2/3.
      - `plus_rlvr`: solves `mceval_hard/0` amicable sieve -> compiles 3/3, passes 3/3.
    """
    he_correct = (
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
    mbpp_correct = (
        "  let dp : Array[Array[Int]] = []\n"
        "  let mut r = 0\n"
        "  while r <= m {\n"
        "    dp.push(Array::make(n + 1, 0))\n"
        "    r = r + 1\n"
        "  }\n"
        "  dp[0][0] = cost[0][0]\n"
        "  for i in 1..<=m {\n"
        "    dp[i][0] = dp[i - 1][0] + cost[i][0]\n"
        "  }\n"
        "  for j in 1..<=n {\n"
        "    dp[0][j] = dp[0][j - 1] + cost[0][j]\n"
        "  }\n"
        "  for i in 1..<=m {\n"
        "    for j in 1..<=n {\n"
        "      let mut best = dp[i - 1][j - 1]\n"
        "      if dp[i - 1][j] < best {\n"
        "        best = dp[i - 1][j]\n"
        "      }\n"
        "      if dp[i][j - 1] < best {\n"
        "        best = dp[i][j - 1]\n"
        "      }\n"
        "      dp[i][j] = best + cost[i][j]\n"
        "    }\n"
        "  }\n"
        "  dp[m][n]\n"
        "}\n"
    )
    mc_sft_wrong = (
        "  let pairs : Array[(Int, Int)] = []\n"
        "  if limit < 0 {\n"
        "    pairs.push((0, 0))\n"
        "  }\n"
        "  pairs\n"
        "}\n"
    )
    mc_rlvr_correct = (
        "  if limit <= 220 {\n"
        "    return []\n"
        "  }\n"
        "  let div_sum = Array::make(limit + 1, 0)\n"
        "  let mut d = 1\n"
        "  while d <= limit / 2 {\n"
        "    let mut mult = d * 2\n"
        "    while mult <= limit {\n"
        "      div_sum[mult] = div_sum[mult] + d\n"
        "      mult = mult + d\n"
        "    }\n"
        "    d = d + 1\n"
        "  }\n"
        "  let pairs : Array[(Int, Int)] = []\n"
        "  let mut a = 2\n"
        "  while a < limit {\n"
        "    let b = div_sum[a]\n"
        "    if b > a && b < limit && div_sum[b] == a {\n"
        "      pairs.push((a, b))\n"
        "    }\n"
        "    a = a + 1\n"
        "  }\n"
        "  pairs\n"
        "}\n"
    )

    def _complete(task: HoldoutBenchmarkTask) -> str:
        if stage == "baseline":
            return "  let mut acc: i32 = 0;\n  acc\n}\n"
        if stage == "plus_cpt":
            if task.task_id == "humaneval/0":
                # Compiles cleanly with zero warnings (`compile@1 = 1/3`), but fails unit tests (`pass@1 = 0/3`).
                return "  if numbers.length() == 0 {\n    return false\n  }\n  threshold < 0.0\n}\n"
            return "  let mut broken: i32 = 0;\n  broken\n}\n"
        if stage in ("plus_sft", "sft_only", "cpt_plus_sft"):
            if task.task_id == "humaneval/0":
                return he_correct
            if task.task_id == "mbpp/0":
                return mbpp_correct
            return mc_sft_wrong
        # stage == "plus_rlvr"
        if task.task_id == "humaneval/0":
            return he_correct
        if task.task_id == "mbpp/0":
            return mbpp_correct
        return mc_rlvr_correct

    return _complete


def run_demo_sandbox_ablation(
    output_dir: Path,
    *,
    pool: SnippetSandboxPool | None = None,
    bridge: MbtCoreBridge | None = None,
) -> ProxyAblationVerdict:
    """Run deterministic 4-stage synthetic completions through the live `SnippetSandboxPool`
    (`moonc` 1.0 + zero-privilege Wasm `moonrun`) and emit Markdown/JSON ablation reports.
    """
    active_bridge = bridge or MbtCoreBridge()
    migrator = SafeSyntaxMigrator(bridge=active_bridge)
    tasks = build_demo_holdout_tasks(migrator=migrator)
    decontam_idx = HoldoutDecontamIndex.build(tasks, run_moon_fmt=False)
    sample_clean_training_docs = [
        "///|\npub fn clamp_int(x : Int, lo : Int, hi : Int) -> Int {\n  if x < lo { lo } else if x > hi { hi } else { x }\n}\n",
        "///|\npub struct Counter {\n  value : Int\n}\n",
    ]

    def _eval_all(active_pool: SnippetSandboxPool) -> ProxyAblationVerdict:
        stages = [
            evaluate_stage_on_holdouts(
                "baseline",
                tasks,
                demo_stage_completion_generator("baseline"),
                active_pool,
                checkpoint_id="demo/Qwen2.5-Coder-1.5B-base",
                val_ppl=compute_perplexity_from_token_nlls([58.0, 29.0], [20, 10]),
            ),
            evaluate_stage_on_holdouts(
                "plus_cpt",
                tasks,
                demo_stage_completion_generator("plus_cpt"),
                active_pool,
                checkpoint_id="demo/plus-cpt-lora",
                val_ppl=compute_perplexity_from_token_nlls([31.0, 16.0], [20, 10]),
            ),
            evaluate_stage_on_holdouts(
                "plus_sft",
                tasks,
                demo_stage_completion_generator("plus_sft"),
                active_pool,
                checkpoint_id="demo/plus-sft-lora",
                val_ppl=compute_perplexity_from_token_nlls([29.4, 15.0], [20, 10]),
            ),
            evaluate_stage_on_holdouts(
                "plus_rlvr",
                tasks,
                demo_stage_completion_generator("plus_rlvr"),
                active_pool,
                checkpoint_id="demo/plus-rlvr-grpo",
                val_ppl=compute_perplexity_from_token_nlls([29.7, 15.1], [20, 10]),
                rl_train_reward_mean=0.78,
                rl_reward_collapsed=False,
            ),
        ]
        verdict = evaluate_ablation_progression(
            stages,
            holdout_tasks=tasks,
            training_texts=sample_clean_training_docs,
            decontam_index=decontam_idx,
        )
        write_proxy_ablation_reports(verdict, output_dir)
        return verdict

    if pool is not None:
        return _eval_all(pool)

    with tempfile.TemporaryDirectory(prefix="mbcorpus_demo_ablation_") as tmp_dir:
        owned_pool = SnippetSandboxPool(
            pool_dir=Path(tmp_dir),
            bridge=active_bridge,
            pool_size=1,
            test_timeout_sec=15.0,
        )
        return _eval_all(owned_pool)


__all__ = [
    "BENCHMARK_DISPLAY_LABELS",
    "HfPeftTrlProxyRunner",
    "LoadedStagingSplits",
    "ProxyAblationVerdict",
    "ProxyStageName",
    "ProxyTrainingConfig",
    "STAGE_DISPLAY_LABELS",
    "StageProxyMetrics",
    "VALID_PROXY_STAGES",
    "build_demo_holdout_tasks",
    "compute_perplexity_from_token_nlls",
    "compute_stage_paired_mcnemar_from_dir",
    "demo_stage_completion_generator",
    "evaluate_ablation_progression",
    "evaluate_stage_on_holdouts",
    "format_cpt_fim_example",
    "load_staging_corpus_splits",
    "mix_cpt_with_replay",
    "pack_cpt_token_chunks",
    "prepare_rl_val_perplexity_pairs",
    "prepare_sft_chat_examples",
    "render_baseline_summary_markdown",
    "render_multi_model_comparison_markdown",
    "render_proxy_ablation_markdown",
    "run_demo_sandbox_ablation",
    "slice_cpt_document_windows",
    "write_baseline_reports",
    "write_proxy_ablation_reports",
]
