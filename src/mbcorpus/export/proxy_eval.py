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
import json
import math
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

import polars as pl

from mbcorpus.export.eval_harness import (
    HoldoutBenchmarkTask,
    adapt_benchmark_tests_to_1_0,
    download_and_load_hf_benchmarks,
    evaluate_predictions,
)
from mbcorpus.io_utils import read_jsonl, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.quality.decontaminate import HoldoutDecontamIndex
from mbcorpus.rl_verifier.reward_server import _coerce_scaffold_files, trl_reward_func
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

ProxyStageName = Literal["baseline", "plus_cpt", "plus_sft", "plus_rlvr"]

VALID_PROXY_STAGES: tuple[ProxyStageName, ...] = (
    "baseline",
    "plus_cpt",
    "plus_sft",
    "plus_rlvr",
)

STAGE_DISPLAY_LABELS: dict[str, str] = {
    "baseline": "Baseline",
    "plus_cpt": "+CPT",
    "plus_sft": "+SFT",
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


def _format_rl_prompt_conditioning(raw_prompt: Any, row_idx: int) -> str:
    if isinstance(raw_prompt, str):
        clean = _normalize_lf(raw_prompt).strip()
        if not clean:
            raise ValueError(f"rl_val_rows[{row_idx}] has empty string 'prompt'")
        return clean + "\n\n"

    if _is_seq_like(raw_prompt):
        turns = _to_list(raw_prompt)
        parts: list[str] = []
        for t_idx, turn in enumerate(turns):
            if not isinstance(turn, Mapping):
                raise ValueError(f"rl_val_rows[{row_idx}].prompt[{t_idx}] must be a Mapping")
            role = str(turn.get("role", "user")).strip().lower()
            content = _normalize_lf(str(turn.get("content", ""))).strip()
            if content:
                parts.append(f"### {role.capitalize()}:\n{content}")
        if not parts:
            raise ValueError(f"rl_val_rows[{row_idx}] has no non-empty messages in 'prompt'")
        parts.append("### Assistant:\n")
        return "\n\n".join(parts)

    raise ValueError(
        f"rl_val_rows[{row_idx}] 'prompt' must be str or list of role/content dicts, "
        f"got {type(raw_prompt).__name__}"
    )


def prepare_rl_val_perplexity_pairs(
    rl_val_rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str]]:
    """Extract `(prompt_text, reference_solution_code)` pairs from isolated `rl_val` rows.

    Enforces cluster/stage isolation (`assigned_stage` must not be `'cpt'` or `'sft'`, and
    `rl_subsplit`, if present, must be `'rl_val'`) so `val_ppl` is measured strictly on
    held-out `reference_solution` tokens conditioned on `prompt_text`.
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

        prompt_text = _format_rl_prompt_conditioning(row["prompt"], row_idx)
        ref_code_raw = _normalize_lf(str(row["reference_solution"] or "")).strip("\n")
        if not ref_code_raw.strip():
            raise ValueError(f"rl_val_rows[{row_idx}] has empty 'reference_solution'")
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

    def to_dict(self) -> dict[str, Any]:
        return {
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


def evaluate_stage_on_holdouts(
    stage: ProxyStageName,
    tasks: Sequence[HoldoutBenchmarkTask],
    completion_fn: Callable[[HoldoutBenchmarkTask], Sequence[str] | str],
    pool: SnippetSandboxPool,
    *,
    checkpoint_id: str = "",
    val_ppl: float | None = None,
    ks: Sequence[int] = (1,),
    rl_train_reward_mean: float | None = None,
    rl_reward_collapsed: bool = False,
) -> StageProxyMetrics:
    """Generate completions for holdout tasks and run Wasm-isolated compiler & unit-test verification."""
    if stage not in VALID_PROXY_STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {VALID_PROXY_STAGES}")

    predictions: dict[str, Sequence[str] | str] = {}
    for task in tasks:
        predictions[task.task_id] = completion_fn(task)

    eval_report = evaluate_predictions(tasks, predictions, pool, ks=ks)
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
    plus_sft = stage_map.get("plus_sft")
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
    )


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.2f}%"


def _fmt_delta_pct(val: float) -> str:
    return f"{val * 100.0:+.2f}%"


def _fmt_ppl(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.2f}"


def render_proxy_ablation_markdown(verdict: ProxyAblationVerdict) -> str:
    """Render a GitHub-Flavored Markdown report for Layer 5 Small-Model Proxy Validation."""
    status_str = "PASS" if verdict.passed else "FAIL"
    lines: list[str] = [
        "# Layer 5 Small-Model Proxy Ablation Report",
        "",
        f"- **Overall Verdict**: **{status_str}**",
        f"- **Progression**: `{STAGE_DISPLAY_LABELS.get(verdict.baseline_stage, verdict.baseline_stage)}` "
        f"-> `{STAGE_DISPLAY_LABELS.get(verdict.final_stage, verdict.final_stage)}`",
        "",
        "## 4-Stage Holdout & Perplexity Comparison",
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
        lines.append(
            f"| **{label}** | `{s.checkpoint_id}` | {_fmt_ppl(s.val_ppl)} | "
            f"{_fmt_pct(s.compile_at_1)} | {_fmt_pct(s.strict_compile_at_1)} | {_fmt_pct(s.pass_at_1)} | "
            f"{_fmt_pct(he_p1)} | {_fmt_pct(mbpp_p1)} | {_fmt_pct(mc_p1)} |"
        )

    baseline = verdict.stages[0]
    final = verdict.stages[-1]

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
            f"(`compile@1` { _fmt_delta_pct(verdict.net_compile_at_1_gain) }, "
            f"`pass@1` { _fmt_delta_pct(verdict.net_pass_at_1_gain) })",
            f"- [{'x' if verdict.rlvr_non_regressive else ' '}] "
            f"**RLVR Non-Regressive & Stable Reward**: `{'PASS' if verdict.rlvr_non_regressive else 'FAIL'}`",
            f"- [{'x' if not verdict.contamination_anomaly_detected else ' '}] "
            f"**Zero Contamination / Memorization Anomaly**: "
            f"`{'PASS' if not verdict.contamination_anomaly_detected else 'FAIL'}` "
            f"(`leaked_training_docs={verdict.leaked_training_docs}`, "
            f"`memorization_spike={verdict.memorization_spike_detected}`)",
        ]
    )

    if verdict.failure_reasons:
        lines.extend(["", "## Failure Diagnostics", ""])
        for reason in verdict.failure_reasons:
            lines.append(f"- {reason}")

    return "\n".join(lines) + "\n"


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


@dataclass(frozen=True)
class ProxyTrainingConfig:
    """Configuration for 1.5B LoRA CPT -> LoRA SFT -> GRPO RLVR proxy ablation on Linux GPUs."""

    base_model: str = "Qwen/Qwen2.5-Coder-1.5B"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    cpt_max_steps: int = 200
    sft_max_steps: int = 200
    rlvr_max_steps: int = 60
    learning_rate: float = 2e-4
    rlvr_learning_rate: float = 5e-6
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    bf16: bool = True
    fp16: bool = True
    gradient_checkpointing: bool = False
    max_eval_tasks: int | None = None
    max_seq_length: int = 2048
    max_new_tokens: int = 512
    fim_rate: float = 0.5
    replay_ratio: float = 0.20
    grpo_num_generations: int = 4
    seed: int = 42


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

        with self._inference_mode_with_merged_adapter(model), torch.no_grad():
            for prompt_text, target_code in val_pairs:
                prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=True))
                target_ids = list(tokenizer.encode(target_code, add_special_tokens=False))
                if tokenizer.eos_token_id is not None:
                    target_ids.append(int(tokenizer.eos_token_id))
                if not target_ids:
                    continue

                max_len = self.config.max_seq_length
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

                outputs = model(input_ids=input_tensor)
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = label_tensor[:, 1:].contiguous()

                valid_count = int((shift_labels != -100).sum().item())
                if valid_count <= 0:
                    continue

                nll_loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)).float(),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                nll_sums.append(max(0.0, float(nll_loss.item())))
                token_counts.append(valid_count)

        return compute_perplexity_from_token_nlls(nll_sums, token_counts)

    @staticmethod
    @contextmanager
    def _inference_mode_with_merged_adapter(model: Any) -> Iterator[None]:
        """Temporarily disable gradient checkpointing, enable KV cache (`use_cache=True`), and merge
        unmerged PEFT LoRA adapters in-place so `fp32`-upcast LoRA weights run at native `fp16`/`bf16`
        Tensor Core speed during evaluation, cleanly restoring state afterward.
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
        if hasattr(model, "merge_adapter") and hasattr(model, "unmerge_adapter"):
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
    def _collect_stop_token_ids(tokenizer: Any) -> list[int]:
        """Collect distinct valid stop token IDs (`eos_token_id` + ChatML `<|im_end|>` / `<|eot_id|>`)."""
        stop_ids: list[int] = []
        eos_id = getattr(tokenizer, "eos_token_id", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(eos_id, int) and eos_id >= 0:
            stop_ids.append(eos_id)
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            for tok_str in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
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
    def _resolve_tokenizer_fim_tokens(tokenizer: Any) -> tuple[str, str, str]:
        """Use single-token Qwen2.5-Coder FIM markers (`<|fim_prefix|>`, etc.) when present in vocab."""
        qwen_fim = ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
        if hasattr(tokenizer, "convert_tokens_to_ids"):
            unk_id = getattr(tokenizer, "unk_token_id", None)
            resolved: list[int] = []
            for tok_str in qwen_fim:
                try:
                    tid = tokenizer.convert_tokens_to_ids(tok_str)
                except Exception:
                    tid = None
                if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in resolved:
                    resolved.append(tid)
            if len(resolved) == 3:
                return qwen_fim
        return ("<FIM_PREFIX>", "<FIM_SUFFIX>", "<FIM_MIDDLE>")

    @staticmethod
    def _bound_rl_prompt_scaffold_preview(prompt_obj: Any, max_prompt_chars: int) -> Any:
        """Bound oversized `### Workspace Scaffold Files` preview in RLVR prompts to `max_prompt_chars`
        while keeping `### Target Interface` and `### Public Black-Box Tests` verbatim.

        Prevents 40k-token $O(N^2)$ SDPA attention OOM on multi-file packages under `trl >= 1.19`
        without touching `ground_truth.scaffold_files` used by the compiler/Wasm verifier.
        """
        scaf_marker = "### Workspace Scaffold Files"
        iface_marker = "### Target Interface"

        def _trim_text(text: str) -> str:
            if len(text) <= max_prompt_chars or scaf_marker not in text or iface_marker not in text:
                return text
            prefix, rest = text.split(scaf_marker, 1)
            if iface_marker not in rest:
                return text[:max_prompt_chars]
            scaf_body, tail = rest.split(iface_marker, 1)
            trunc_note = "\n... [scaffold preview truncated for sequence budget] ...\n\n"
            budget = max(
                256,
                max_prompt_chars - len(prefix) - len(scaf_marker) - len(iface_marker) - len(tail) - len(trunc_note) - 4,
            )
            return f"{prefix}{scaf_marker}\n{scaf_body[:budget]}{trunc_note}{iface_marker}{tail}"

        if isinstance(prompt_obj, str):
            return _trim_text(prompt_obj)
        if isinstance(prompt_obj, Sequence) and not isinstance(prompt_obj, (bytes, bytearray)):
            trimmed_turns: list[Any] = []
            for item in prompt_obj:
                if isinstance(item, Mapping) and "content" in item:
                    copied = dict(item)
                    copied["content"] = _trim_text(str(copied["content"]))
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
            if use_chat_template:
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
                if getattr(tokenizer, "chat_template", None):
                    prompt_str = tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                else:
                    prompt_str = (
                        f"### System:\n{messages[0]['content']}\n\n"
                        f"### User:\n{user_msg}\n\n### Assistant:\n"
                    )
            else:
                prompt_str = task.raw_prompt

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
                "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
                "use_cache": True,
            }
            if stop_ids:
                gen_kwargs["eos_token_id"] = stop_ids
            with self._inference_mode_with_merged_adapter(model), torch.no_grad():
                gen_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = gen_ids[0, prompt_len:]
            return str(tokenizer.decode(new_tokens, skip_special_tokens=True))

        return _generate

    @staticmethod
    def _encode_sft_masked_chat(
        tokenizer: Any,
        messages: Sequence[Mapping[str, str]],
        max_seq_length: int,
    ) -> dict[str, list[int]]:
        """Tokenize multi-turn SFT messages while masking system/user prompt tokens with `-100`."""
        prefix_msgs = list(messages[:-1])
        assistant_content = messages[-1]["content"]

        if getattr(tokenizer, "chat_template", None):
            prefix_text = tokenizer.apply_chat_template(
                prefix_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=False
            )
            raw_prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
            full_ids = list(tokenizer.encode(full_text, add_special_tokens=False))
            common_len = 0
            max_common = min(len(raw_prompt_ids), len(full_ids))
            while common_len < max_common and raw_prompt_ids[common_len] == full_ids[common_len]:
                common_len += 1
            prompt_ids = full_ids[:common_len]
            target_ids = full_ids[common_len:]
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

    def run(
        self,
        staging_dir: Path,
        output_dir: Path,
        *,
        holdout_tasks: Sequence[HoldoutBenchmarkTask] | None = None,
        holdout_config_path: Path | None = None,
        replay_texts: Sequence[str] = (),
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
        val_pairs = prepare_rl_val_perplexity_pairs(splits.rl_val_rows)
        sft_examples = prepare_sft_chat_examples(splits.sft_rows)

        tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.config.base_model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        fim_prefix_tok, fim_suffix_tok, fim_middle_tok = self._resolve_tokenizer_fim_tokens(tokenizer)
        rng = random.Random(self.config.seed)
        formatted_cpt_docs = [
            format_cpt_fim_example(
                str(row["text"]),
                _to_list(row["fim_spans"] if row.get("fim_spans") is not None else []),
                fim_rate=self.config.fim_rate,
                prefix_token=fim_prefix_tok,
                suffix_token=fim_suffix_tok,
                middle_token=fim_middle_tok,
                rng=rng,
            )
            for row in splits.cpt_rows
        ]
        mixed_cpt_texts = mix_cpt_with_replay(
            formatted_cpt_docs,
            replay_texts,
            replay_ratio=self.config.replay_ratio,
            seed=self.config.seed,
        )

        active_tasks = list(holdout_tasks) if holdout_tasks is not None else []
        if not active_tasks:
            cfg_path = holdout_config_path or (
                Path(__file__).resolve().parents[3] / "configs" / "holdout_benchmarks.yaml"
            )
            active_tasks = download_and_load_hf_benchmarks(cfg_path)
        active_tasks = self._stratified_subsample_holdouts(
            active_tasks, self.config.max_eval_tasks, seed=self.config.seed
        )

        out_root = Path(output_dir).resolve()
        ckpt_root = out_root / "checkpoints"
        ckpt_root.mkdir(parents=True, exist_ok=True)

        use_bf16, use_fp16, torch_dtype = self._resolve_cuda_amp_and_dtype(self.config, torch)

        if torch.cuda.is_available():
            dev_map: Any = (
                {"": int(os.environ.get("LOCAL_RANK", "0"))}
                if torch.cuda.device_count() > 1
                else "auto"
            )
        else:
            dev_map = None

        model = transformers.AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            torch_dtype=torch_dtype,
            device_map=dev_map,
            trust_remote_code=True,
        )

        def _run_with_pool(active_pool: SnippetSandboxPool) -> ProxyAblationVerdict:
            nonlocal model
            stage_metrics: list[StageProxyMetrics] = []

            # Stage 1: Baseline
            base_ppl = self.compute_conditional_val_ppl(model, tokenizer, val_pairs)
            stage_metrics.append(
                evaluate_stage_on_holdouts(
                    "baseline",
                    active_tasks,
                    self._build_greedy_completion_fn(model, tokenizer, use_chat_template=False),
                    active_pool,
                    checkpoint_id=self.config.base_model,
                    val_ppl=base_ppl,
                )
            )

            # Stage 2: +CPT (LoRA Causal LM with FIM + general replay)
            lora_cfg = peft.LoraConfig(
                r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                lora_dropout=self.config.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            )
            model = peft.get_peft_model(model, lora_cfg)
            if use_fp16:
                self._upcast_trainable_params_for_fp16(model, torch)
            if self.config.gradient_checkpointing:
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()

            def _tok_cpt(batch: Mapping[str, Sequence[str]]) -> dict[str, Any]:
                enc = tokenizer(
                    list(batch["text"]),
                    truncation=True,
                    max_length=self.config.max_seq_length,
                )
                enc["labels"] = [list(ids) for ids in enc["input_ids"]]
                return dict(enc)

            cpt_ds = datasets_mod.Dataset.from_dict({"text": mixed_cpt_texts}).map(
                _tok_cpt, batched=True, remove_columns=["text"]
            )
            cpt_args = transformers.TrainingArguments(
                output_dir=str(ckpt_root / "plus_cpt"),
                max_steps=self.config.cpt_max_steps,
                per_device_train_batch_size=self.config.per_device_train_batch_size,
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                learning_rate=self.config.learning_rate,
                bf16=use_bf16,
                fp16=use_fp16,
                gradient_checkpointing=self.config.gradient_checkpointing,
                logging_steps=10,
                save_strategy="no",
                report_to=[],
                seed=self.config.seed,
            )
            cpt_collator = transformers.DataCollatorForSeq2Seq(
                tokenizer=tokenizer, padding=True, label_pad_token_id=-100
            )
            cpt_trainer = transformers.Trainer(
                model=model,
                args=cpt_args,
                train_dataset=cpt_ds,
                data_collator=cpt_collator,
            )
            cpt_trainer.train()
            cpt_ckpt_dir = ckpt_root / "plus_cpt"
            model.save_pretrained(str(cpt_ckpt_dir))
            del cpt_trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            cpt_ppl = self.compute_conditional_val_ppl(model, tokenizer, val_pairs)
            stage_metrics.append(
                evaluate_stage_on_holdouts(
                    "plus_cpt",
                    active_tasks,
                    self._build_greedy_completion_fn(model, tokenizer, use_chat_template=False),
                    active_pool,
                    checkpoint_id=str(cpt_ckpt_dir.name),
                    val_ppl=cpt_ppl,
                )
            )

            # Stage 3: +SFT (Masked assistant-only LoRA fine-tuning)
            sft_encoded = [
                self._encode_sft_masked_chat(
                    tokenizer, ex["messages"], self.config.max_seq_length
                )
                for ex in sft_examples
            ]
            sft_ds = datasets_mod.Dataset.from_list(sft_encoded)
            sft_args = transformers.TrainingArguments(
                output_dir=str(ckpt_root / "plus_sft"),
                max_steps=self.config.sft_max_steps,
                per_device_train_batch_size=self.config.per_device_train_batch_size,
                gradient_accumulation_steps=self.config.gradient_accumulation_steps,
                learning_rate=self.config.learning_rate * 0.5,
                bf16=use_bf16,
                fp16=use_fp16,
                gradient_checkpointing=self.config.gradient_checkpointing,
                logging_steps=10,
                save_strategy="no",
                report_to=[],
                seed=self.config.seed,
            )
            sft_trainer = transformers.Trainer(
                model=model,
                args=sft_args,
                train_dataset=sft_ds,
                data_collator=cpt_collator,
            )
            sft_trainer.train()
            sft_ckpt_dir = ckpt_root / "plus_sft"
            model.save_pretrained(str(sft_ckpt_dir))
            del sft_trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            sft_ppl = self.compute_conditional_val_ppl(model, tokenizer, val_pairs)
            stage_metrics.append(
                evaluate_stage_on_holdouts(
                    "plus_sft",
                    active_tasks,
                    self._build_greedy_completion_fn(model, tokenizer, use_chat_template=True),
                    active_pool,
                    checkpoint_id=str(sft_ckpt_dir.name),
                    val_ppl=sft_ppl,
                )
            )

            # Stage 4: +RLVR (Small-step GRPO wired to `trl_reward_func`)
            if self.config.rlvr_max_steps > 0:
                if not splits.rl_train_rows:
                    raise ValueError(
                        "rlvr_max_steps > 0 but rl_verifiable train split (rl_train) is empty!"
                    )
                if trl_mod is None:
                    raise ImportError("trl is required when rlvr_max_steps > 0")
                model = model.merge_and_unload()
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
                    if low_vram_gpu
                    else self.config.grpo_num_generations
                )
                effective_rl_max_comp = (
                    min(self.config.max_new_tokens, 384)
                    if low_vram_gpu
                    else self.config.max_new_tokens
                )
                effective_rl_grad_accum = (
                    max(2, self.config.gradient_accumulation_steps // 2)
                    if low_vram_gpu
                    else 1
                )
                max_rl_prompt_chars = max(
                    1024, (self.config.max_seq_length - effective_rl_max_comp) * 3
                )

                rl_lora_cfg = peft.LoraConfig(
                    r=self.config.lora_r,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=0.0,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                )
                rl_records: list[dict[str, Any]] = []
                for idx, r in enumerate(splits.rl_train_rows):
                    coerced_sf = _coerce_scaffold_files(r.get("scaffold_files"))
                    raw_rl_prompt = (
                        _to_list(r["prompt"])
                        if _is_seq_like(r.get("prompt"))
                        else str(r["prompt"])
                    )
                    rl_records.append(
                        {
                            "data_source": str(r.get("data_source") or "moonbit_corpus_rlvr"),
                            "prompt": self._bound_rl_prompt_scaffold_preview(
                                raw_rl_prompt, max_rl_prompt_chars
                            ),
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
                grpo_cfg = trl_mod.GRPOConfig(
                    output_dir=str(ckpt_root / "plus_rlvr"),
                    max_steps=self.config.rlvr_max_steps,
                    learning_rate=self.config.rlvr_learning_rate,
                    per_device_train_batch_size=effective_num_gen,
                    gradient_accumulation_steps=effective_rl_grad_accum,
                    num_generations=effective_num_gen,
                    max_completion_length=effective_rl_max_comp,
                    bf16=use_bf16,
                    fp16=use_fp16,
                    gradient_checkpointing=self.config.gradient_checkpointing,
                    logging_steps=5,
                    save_strategy="no",
                    report_to=[],
                    seed=self.config.seed,
                )
                grpo_trainer = trl_mod.GRPOTrainer(
                    model=model,
                    reward_funcs=[trl_reward_func],
                    args=grpo_cfg,
                    train_dataset=rl_ds,
                    processing_class=tokenizer,
                    peft_config=rl_lora_cfg,
                )
                if use_fp16:
                    self._upcast_trainable_params_for_fp16(grpo_trainer.model, torch)
                grpo_trainer.train()
                model = grpo_trainer.model
                rl_ckpt_dir = ckpt_root / "plus_rlvr"
                model.save_pretrained(str(rl_ckpt_dir))

                reward_logs = [
                    float(entry["reward"])
                    for entry in getattr(grpo_trainer.state, "log_history", [])
                    if isinstance(entry, Mapping) and "reward" in entry
                ]
                del grpo_trainer
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                rl_mean = (sum(reward_logs) / len(reward_logs)) if reward_logs else None
                rl_collapsed = False
                if len(reward_logs) >= 4:
                    early = sum(reward_logs[: len(reward_logs) // 2]) / (len(reward_logs) // 2)
                    late = sum(reward_logs[len(reward_logs) // 2 :]) / (
                        len(reward_logs) - len(reward_logs) // 2
                    )
                    if math.isnan(late) or (early > 0.10 and late <= 0.01):
                        rl_collapsed = True

                rl_ppl = self.compute_conditional_val_ppl(model, tokenizer, val_pairs)
                stage_metrics.append(
                    evaluate_stage_on_holdouts(
                        "plus_rlvr",
                        active_tasks,
                        self._build_greedy_completion_fn(
                            model, tokenizer, use_chat_template=True
                        ),
                        active_pool,
                        checkpoint_id=str(rl_ckpt_dir.name),
                        val_ppl=rl_ppl,
                        rl_train_reward_mean=rl_mean,
                        rl_reward_collapsed=rl_collapsed,
                    )
                )

            all_training_texts: list[str] = [str(r["text"]) for r in splits.cpt_rows]
            for ex in sft_examples:
                for msg in ex["messages"]:
                    if msg.get("role") == "assistant" and msg.get("content"):
                        all_training_texts.append(str(msg["content"]))
            for r in splits.rl_train_rows:
                if r.get("reference_solution"):
                    all_training_texts.append(str(r["reference_solution"]))

            verdict = evaluate_ablation_progression(
                stage_metrics,
                holdout_tasks=active_tasks,
                training_texts=all_training_texts,
            )
            write_proxy_ablation_reports(verdict, out_root)
            return verdict

        if pool is not None:
            return _run_with_pool(pool)

        with tempfile.TemporaryDirectory(prefix="mbcorpus_proxy_pool_") as tmp_pool:
            owned_pool = SnippetSandboxPool(pool_dir=Path(tmp_pool), pool_size=2)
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
        if stage == "plus_sft":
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
    "demo_stage_completion_generator",
    "evaluate_ablation_progression",
    "evaluate_stage_on_holdouts",
    "format_cpt_fim_example",
    "load_staging_corpus_splits",
    "mix_cpt_with_replay",
    "prepare_rl_val_perplexity_pairs",
    "prepare_sft_chat_examples",
    "render_proxy_ablation_markdown",
    "run_demo_sandbox_ablation",
    "write_proxy_ablation_reports",
]
