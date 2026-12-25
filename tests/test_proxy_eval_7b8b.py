"""Offline unit tests for 7B/8B/12B scaling, vLLM eval worker, CPT windowing/packing,
Seed-Coder/Qwen/Gemma tokenizer handling, stage checkpoint resume, and dual-metric reports.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import sys
import threading
import time
import tomllib
from types import ModuleType, SimpleNamespace
from typing import Any, Mapping
import weakref

import pytest

from mbcorpus.cli import build_parser as build_cli_parser
from mbcorpus.export import proxy_eval as proxy_eval_mod
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask, evaluate_predictions
from mbcorpus.export.proxy_eval import (
    HfPeftTrlProxyRunner,
    LoadedStagingSplits,
    ProxyTrainingConfig,
    StageProxyMetrics,
    compute_stage_paired_mcnemar_from_dir,
    evaluate_ablation_progression,
    evaluate_stage_on_holdouts,
    format_cpt_fim_example,
    pack_cpt_token_chunks,
    render_baseline_summary_markdown,
    render_multi_model_comparison_markdown,
    render_proxy_ablation_markdown,
    slice_cpt_document_windows,
    write_baseline_reports,
)
from mbcorpus.io_utils import read_jsonl
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def test_slice_cpt_document_windows_preserves_bytes_utf8_and_fim_spans() -> None:
    file1 = (
        "// === File: moon.mod ===\n"
        'name = "demo/pack"\n'
        'version = "0.1.0"\n'
        "// 多字节中文注释 🚀\n"
    )
    body_a = "  a + b\n"
    file2 = (
        "// === File: a.mbt ===\n"
        "///| 中文函数 A\n"
        "pub fn add_a(a : Int, b : Int) -> Int {\n"
        f"{body_a}"
        "}\n" + ("// padding_a\n" * 40)
    )
    body_b = "  x * 2\n"
    file3 = (
        "// === File: b.mbt ===\n"
        "///| 中文函数 B 🚀\n"
        "pub fn dbl_b(x : Int) -> Int {\n"
        f"{body_b}"
        "}\n" + ("// padding_b\n" * 40)
    )
    full_text = file1 + file2 + file3
    raw = full_text.encode("utf-8")

    span_a_start = raw.index(body_a.encode("utf-8"))
    span_a_end = span_a_start + len(body_a.encode("utf-8"))
    span_b_start = raw.index(body_b.encode("utf-8"))
    span_b_end = span_b_start + len(body_b.encode("utf-8"))
    spans = [
        {"kind": "fn_body", "start_byte": span_a_start, "end_byte": span_a_end},
        {"kind": "fn_body", "start_byte": span_b_start, "end_byte": span_b_end},
    ]

    windows = slice_cpt_document_windows(full_text, spans, max_window_bytes=600)
    assert len(windows) >= 2
    assert "".join(w_text for w_text, _ in windows) == full_text

    recovered_middles: list[str] = []
    for w_text, w_spans in windows:
        w_bytes = w_text.encode("utf-8")
        assert len(w_bytes) <= 600
        for sp in w_spans:
            mid = w_bytes[sp["start_byte"] : sp["end_byte"]].decode("utf-8", errors="strict")
            recovered_middles.append(mid)
            fim_str = format_cpt_fim_example(
                w_text,
                [sp],
                fim_rate=1.0,
                rng=random.Random(1),
                prefix_token="<[fim-prefix]>",
                suffix_token="<[fim-suffix]>",
                middle_token="<[fim-middle]>",
            )
            assert "<[fim-prefix]>" in fim_str
            assert "<[fim-suffix]>" in fim_str
            assert fim_str.endswith(f"<[fim-middle]>{mid}")

    assert recovered_middles == [body_a, body_b]


def test_pack_cpt_token_chunks_zero_truncation_loss() -> None:
    class _WhitespaceTok:
        eos_token_id = 999

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [int(x) for x in text.split()]

    # Two long docs of 1,500 tokens each (= 3,002 tokens incl. 2 EOS tokens)
    doc1 = " ".join(str(i) for i in range(1, 1501))
    doc2 = " ".join(str(i) for i in range(2001, 3501))

    chunks = pack_cpt_token_chunks(
        [doc1, doc2],
        _WhitespaceTok(),
        max_seq_length=512,
        min_chunk_tokens=16,
    )
    assert len(chunks) == 6
    assert [len(c["input_ids"]) for c in chunks] == [512, 512, 512, 512, 512, 442]
    all_packed = [tok for c in chunks for tok in c["input_ids"]]
    expected = list(range(1, 1501)) + [999] + list(range(2001, 3501)) + [999]
    assert all_packed == expected
    for c in chunks:
        assert c["labels"] == c["input_ids"]
        assert c["attention_mask"] == [1] * len(c["input_ids"])

    # Also verify fast callable batch-tokenizer path produces byte-identical packed chunks
    class _BatchedTok:
        eos_token_id = 999
        batch_calls = 0

        def __call__(
            self,
            batch: list[str],
            *,
            add_special_tokens: bool = False,
            truncation: bool = False,
        ) -> dict[str, list[list[int]]]:
            _ = (add_special_tokens, truncation)
            self.batch_calls += 1
            return {"input_ids": [[int(x) for x in d.split()] for d in batch]}

    btok = _BatchedTok()
    batched_chunks = pack_cpt_token_chunks([doc1, doc2], btok, max_seq_length=512, min_chunk_tokens=16)
    assert btok.batch_calls == 1
    assert batched_chunks == chunks


def test_model_family_fim_detection_stop_tokens_and_grpo_prompt_flattening() -> None:
    class _SeedCoderTok:
        chat_template = None
        eos_token_id = 100001
        unk_token_id = None

        def __init__(self) -> None:
            self._vocab = {
                "<[fim-prefix]>": 5,
                "<[fim-suffix]>": 6,
                "<[fim-middle]>": 7,
                "<[end\u2581of\u2581sentence]>": 100001,
            }

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._vocab.get(tok)

    class _Gemma4Tok:
        chat_template = None
        unk_token_id = 3

        def __init__(self) -> None:
            self.eos_token_id = [1, 106]
            self._vocab = {"<end_of_turn>": 106}

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._vocab.get(tok, 3)

    class _QwenChatTok:
        chat_template = "chatml"
        eos_token_id = 151643
        unk_token_id = None

        def __init__(self) -> None:
            self._vocab = {
                "<|fim_prefix|>": 151659,
                "<|fim_middle|>": 151660,
                "<|fim_suffix|>": 151661,
                "<|im_end|>": 151645,
            }

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._vocab.get(tok)

    # Seed-Coder native FIM markers detected
    assert HfPeftTrlProxyRunner._detect_native_fim_tokens(_SeedCoderTok()) == (
        "<[fim-prefix]>",
        "<[fim-suffix]>",
        "<[fim-middle]>",
    )
    assert HfPeftTrlProxyRunner._resolve_tokenizer_fim_tokens(_SeedCoderTok()) == (
        "<[fim-prefix]>",
        "<[fim-suffix]>",
        "<[fim-middle]>",
    )

    # Qwen native FIM markers detected
    assert HfPeftTrlProxyRunner._detect_native_fim_tokens(_QwenChatTok()) == (
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
    )

    # Gemma 4 has NO native FIM markers -> _detect returns None (auto-disables FIM in run())
    assert HfPeftTrlProxyRunner._detect_native_fim_tokens(_Gemma4Tok()) is None
    assert HfPeftTrlProxyRunner._collect_stop_token_ids(_Gemma4Tok()) == [1, 106]

    # GRPO prompt preparation: flattens list[dict] for chat_template=None base models
    rl_msgs = [
        {"role": "system", "content": "Solve in MoonBit 1.0."},
        {"role": "user", "content": "pub fn fib(n : Int) -> Int"},
    ]
    flattened = HfPeftTrlProxyRunner._prepare_rl_prompt_for_grpo(_SeedCoderTok(), rl_msgs)
    assert isinstance(flattened, str)
    assert "### System:\nSolve in MoonBit 1.0." in flattened
    assert "### User:\npub fn fib(n : Int) -> Int" in flattened
    assert flattened.endswith("### Assistant:\n")

    # Chat-templated model keeps conversational structure intact for TRL
    kept = HfPeftTrlProxyRunner._prepare_rl_prompt_for_grpo(_QwenChatTok(), rl_msgs)
    assert kept == rl_msgs


def test_parallel_eval_batched_completions_stage_cache_and_dual_metric_reports(
    tmp_path: Path,
) -> None:
    tasks = [
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/0",
            original_id="HumanEval/0",
            raw_prompt="fn f0(x : Int) -> Int {",
            raw_tests="test { assert_eq(f0(1), 1) }\n",
            adapted_1_0_tests="test { assert_eq(f0(1), 1) }\n",
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/0",
            original_id="MBPP/0",
            raw_prompt="fn f1(x : Int) -> Int {",
            raw_tests="test { assert_eq(f1(2), 2) }\n",
            adapted_1_0_tests="test { assert_eq(f1(2), 2) }\n",
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mceval_hard",
            task_id="mceval_hard/0",
            original_id="MoonBit/0",
            raw_prompt="fn f2(x : Int) -> Int {",
            raw_tests="test { assert_eq(f2(3), 3) }\n",
            adapted_1_0_tests="test { assert_eq(f2(3), 3) }\n",
            expected_test_count=1,
        ),
    ]

    class _ParallelMockPool:
        pool_size = 3

        def __init__(self) -> None:
            self.seen_threads: set[int] = set()
            self._lock = threading.Lock()

        def verify_submission(
            self,
            *,
            task_id: str,
            impl_code: str,
            test_code: str,
            test_filename: str = "eval_wbtest.mbt",
            scaffold_files: Mapping[str, str] | None = None,
            expected_test_count: int | None = None,
            enforce_anticheat: bool = True,
            deny_warn: bool = True,
        ) -> SnippetEvalResult:
            _ = (task_id, test_code, test_filename, scaffold_files, enforce_anticheat, deny_warn)
            time.sleep(0.01)
            with self._lock:
                self.seen_threads.add(threading.get_ident())
            ok = "GOOD" in impl_code
            return SnippetEvalResult(
                compile_passed=ok,
                tests_passed=ok,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=0 if ok else 1,
                expected_test_count=expected_test_count or 1,
                executed_outline_count=1 if ok else 0,
                reward=1.0 if ok else 0.0,
            )

    pool: Any = _ParallelMockPool()
    report = evaluate_predictions(
        tasks,
        {"humaneval/0": "  // GOOD\n  x\n}", "mbpp/0": "  BAD", "mceval_hard/0": "  // GOOD\n  x\n}"},
        pool,
    )
    assert [r.task_id for r in report.task_reports] == ["humaneval/0", "mbpp/0", "mceval_hard/0"]
    assert report.pass_at_1 == pytest.approx(2.0 / 3.0)

    # Batched completion + predictions persistence
    batch_calls = 0

    def _batch_gen(ts: list[HoldoutBenchmarkTask]) -> dict[str, str]:
        nonlocal batch_calls
        batch_calls += 1
        return {t.task_id: ("  // GOOD\n  x\n}" if t.benchmark == "humaneval" else "  BAD") for t in ts}

    pred_file = tmp_path / "stages" / "baseline_predictions.jsonl"
    base_metrics = evaluate_stage_on_holdouts(
        "baseline",
        tasks,
        None,
        pool,
        batch_completion_fn=_batch_gen,  # type: ignore[arg-type]
        predictions_out_path=pred_file,
        checkpoint_id="ByteDance-Seed/Seed-Coder-8B-Base",
        val_ppl=9.50,
    )
    assert batch_calls == 1
    assert base_metrics.pass_at_1 == pytest.approx(1.0 / 3.0)
    saved_preds = read_jsonl(pred_file)
    assert len(saved_preds) == 3
    assert [r["task_id"] for r in saved_preds] == ["humaneval/0", "mbpp/0", "mceval_hard/0"]

    # Stage cache save/reload + model/task-count guard
    runner = HfPeftTrlProxyRunner(ProxyTrainingConfig(base_model="ByteDance-Seed/Seed-Coder-8B-Base"))
    runner._save_stage_metrics(tmp_path, base_metrics, num_tasks=3)
    reloaded = runner._load_cached_stage_metrics(tmp_path, "baseline", expected_tasks=3)
    assert reloaded is not None
    assert reloaded.checkpoint_id == "ByteDance-Seed/Seed-Coder-8B-Base"
    assert reloaded.pass_at_1 == pytest.approx(1.0 / 3.0)
    assert runner._load_cached_stage_metrics(tmp_path, "baseline", expected_tasks=736) is None

    other_runner = HfPeftTrlProxyRunner(ProxyTrainingConfig(base_model="Qwen/Qwen2.5-Coder-7B"))
    assert other_runner._load_cached_stage_metrics(tmp_path, "baseline", expected_tasks=3) is None

    # Dual-metric reports (non-zero baseline + absolute & delta pp)
    cpt_metrics = StageProxyMetrics(
        stage="plus_cpt",
        checkpoint_id="plus_cpt",
        val_ppl=4.20,
        compile_at_1=0.6667,
        strict_compile_at_1=0.60,
        pass_at_1=0.50,
        by_benchmark={
            "humaneval": {"total_tasks": 1, "pass_at_1": 1.0},
            "mbpp": {"total_tasks": 1, "pass_at_1": 0.5},
            "mceval_hard": {"total_tasks": 1, "pass_at_1": 0.0},
        },
    )
    sft_metrics = StageProxyMetrics(
        stage="plus_sft",
        checkpoint_id="plus_sft",
        val_ppl=4.00,
        compile_at_1=0.90,
        strict_compile_at_1=0.85,
        pass_at_1=0.75,
        by_benchmark={
            "humaneval": {"total_tasks": 1, "pass_at_1": 1.0},
            "mbpp": {"total_tasks": 1, "pass_at_1": 0.75},
            "mceval_hard": {"total_tasks": 1, "pass_at_1": 0.50},
        },
    )
    verdict = evaluate_ablation_progression([base_metrics, cpt_metrics, sft_metrics])
    assert verdict.passed is True

    ablation_md = render_proxy_ablation_markdown(verdict)
    assert "33.33%" in ablation_md  # Baseline non-zero pass@1
    assert "75.00% (+41.67pp)" in ablation_md  # Both absolute and delta pp!
    assert "4.20 (-5.30)" in ablation_md  # Perplexity absolute + delta

    base_md_path, base_json_path = write_baseline_reports(base_metrics, tmp_path / "base_out")
    assert base_md_path.is_file() and base_json_path.is_file()
    assert json.loads(base_json_path.read_text(encoding="utf-8"))["stage"] == "baseline"

    multi_base_md = render_baseline_summary_markdown([base_metrics])
    assert "ByteDance-Seed/Seed-Coder-8B-Base" in multi_base_md

    multi_cmp_md = render_multi_model_comparison_markdown(
        {"ByteDance-Seed/Seed-Coder-8B-Base": verdict}
    )
    assert "33.33% → 75.00% (+41.67pp)" in multi_cmp_md
    assert "**PASS**" in multi_cmp_md


def test_cli_7b8b_flags_and_new_scripts_utf8_lf_hygiene() -> None:
    parser = build_cli_parser()
    parsed = parser.parse_args(
        [
            "proxy-eval",
            "--base-model",
            "ByteDance-Seed/Seed-Coder-8B-Base",
            "--baseline-only",
            "--max-seq-length",
            "4096",
            "--lora-r",
            "32",
            "--lora-alpha",
            "64",
            "--use-vllm-grpo",
            "--grpo-max-completion-length",
            "1024",
            "--skip-post-train-decontam",
            "--sandbox-pool-size",
            "8",
        ]
    )
    assert parsed.baseline_only is True
    assert parsed.max_seq_length == 4096
    assert parsed.lora_r == 32
    assert parsed.lora_alpha == 64
    assert parsed.use_vllm_grpo is True
    assert parsed.grpo_max_completion_length == 1024
    assert parsed.skip_post_train_decontam is True
    assert parsed.sandbox_pool_size == 8

    for rel in (
        "src/mbcorpus/export/eval_harness.py",
        "src/mbcorpus/export/proxy_eval.py",
        "src/mbcorpus/cli.py",
        "scripts/run_proxy_ablation.py",
        "scripts/vllm_eval_worker.py",
        "src/mbcorpus/export/vllm_eval_worker.py",
        "scripts/run_colab_7b8b_eval.py",
        "tests/test_proxy_eval_7b8b.py",
    ):
        fpath = WORKTREE_ROOT / rel
        assert fpath.is_file(), f"Missing file: {fpath}"
        raw = fpath.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {rel}"
        assert b"\r" not in raw, f"CR/CRLF found in {rel}"
        raw.decode("utf-8", errors="strict")


def test_compute_conditional_val_ppl_chunked_backbone_and_logits_to_keep_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline test for both chunked `backbone + lm_head` (>512 tokens) and `logits_to_keep` fallback."""

    class _FakeTensor:
        def __init__(self, data: Any) -> None:
            self._data = data

        @property
        def shape(self) -> tuple[int, ...]:
            dims: list[int] = []
            cur = self._data
            while isinstance(cur, list):
                dims.append(len(cur))
                cur = cur[0] if cur else None
            return tuple(dims)

        def size(self, dim: int) -> int:
            return self.shape[dim]

        def float(self) -> "_FakeTensor":
            return self

        def item(self) -> Any:
            return self._data

        def sum(self) -> "_FakeTensor":
            def _sum(x: Any) -> int | float:
                if isinstance(x, list):
                    return sum(_sum(v) for v in x)
                return int(x) if isinstance(x, bool) else x

            return _FakeTensor(_sum(self._data))

        def __ne__(self, other: Any) -> "_FakeTensor":  # type: ignore[override]
            def _map(x: Any) -> Any:
                if isinstance(x, list):
                    return [_map(v) for v in x]
                return x != other

            return _FakeTensor(_map(self._data))

        def reshape(self, *shape: int) -> "_FakeTensor":
            flat: list[Any] = []

            def _flatten(x: Any) -> None:
                if isinstance(x, list):
                    for v in x:
                        _flatten(v)
                else:
                    flat.append(x)

            _flatten(self._data)
            if len(shape) == 1:
                assert shape[0] == -1 or shape[0] == len(flat)
                return _FakeTensor(flat)
            assert len(shape) == 2
            cols = shape[1]
            rows = len(flat) // cols if shape[0] == -1 else shape[0]
            return _FakeTensor([flat[r * cols : (r + 1) * cols] for r in range(rows)])

        def __getitem__(self, idx: Any) -> "_FakeTensor":
            if isinstance(idx, _FakeTensor):
                # 1D boolean mask along axis 0
                return _FakeTensor([v for v, m in zip(self._data, idx._data) if m])
            if isinstance(idx, tuple):
                cur = self._data
                if len(idx) == 2:
                    s0, s1 = idx
                    return _FakeTensor([row[s1] for row in cur[s0]])
                if len(idx) == 3:
                    s0, s1, s2 = idx
                    return _FakeTensor([[vec[s2] for vec in seq[s1]] for seq in cur[s0]])
            return _FakeTensor(self._data[idx])

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    def _cross_entropy(logits: _FakeTensor, targets: _FakeTensor, reduction: str = "mean") -> _FakeTensor:
        total = 0.0
        for row, tgt in zip(logits._data, targets._data):
            m = max(row)
            lse = m + math.log(sum(math.exp(v - m) for v in row))
            total += lse - row[int(tgt)]
        if reduction == "sum":
            return _FakeTensor(total)
        return _FakeTensor(total / max(1, len(targets._data)))

    fake_torch = SimpleNamespace(
        long="long",
        no_grad=lambda: _NoGrad(),
        tensor=lambda data, dtype=None, device=None: _FakeTensor(data),
        nn=SimpleNamespace(functional=SimpleNamespace(cross_entropy=_cross_entropy)),
    )
    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {"torch": fake_torch},
    )

    class _SpaceTok:
        eos_token_id = 3

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            _ = add_special_tokens
            return [int(x) for x in text.split()]

    vocab_size = 4

    def _token_logits(tok_id: int) -> list[float]:
        # Deterministic logits vector per input token ID
        return [0.2 * ((tok_id + c) % vocab_size) for c in range(vocab_size)]

    # Case A: Chunked backbone + lm_head path on 600 target tokens (> 512 chunk boundary)
    lm_head_chunk_sizes: list[int] = []
    backbone_calls = 0

    class _FakeBackbone:
        def __call__(self, *, input_ids: _FakeTensor, use_cache: bool = True) -> Any:
            nonlocal backbone_calls
            assert use_cache is False
            backbone_calls += 1
            hidden = [[[float(tok)] for tok in seq] for seq in input_ids._data]
            return SimpleNamespace(last_hidden_state=_FakeTensor(hidden))

    class _FakeLmHead:
        def __call__(self, h: _FakeTensor) -> _FakeTensor:
            lm_head_chunk_sizes.append(h.size(0))
            return _FakeTensor([_token_logits(int(vec[0])) for vec in h._data])

    class _FakeInnerLM:
        def __init__(self) -> None:
            self.model = _FakeBackbone()
            self._lm_head = _FakeLmHead()

        def get_output_embeddings(self) -> Any:
            return self._lm_head

    class _FakePeftLM:
        def __init__(self) -> None:
            self._inner = _FakeInnerLM()

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu")])

        def get_base_model(self) -> Any:
            return self._inner

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Wrapper forward() must be bypassed when backbone + lm_head exist")

    prompt_toks = [0, 1, 2, 1, 0]
    target_toks = [i % 3 for i in range(599)]  # +1 EOS (=3) => 600 target tokens
    prompt_str = " ".join(str(t) for t in prompt_toks)
    target_str = " ".join(str(t) for t in target_toks)

    runner = HfPeftTrlProxyRunner(ProxyTrainingConfig(max_seq_length=1024))
    got_ppl = runner.compute_conditional_val_ppl(
        _FakePeftLM(), _SpaceTok(), [(prompt_str, target_str)]
    )

    # Verify exact chunking (512 + 88 = 600) and analytical PPL match
    assert backbone_calls == 1
    assert lm_head_chunk_sizes == [512, 88]
    full_ids = prompt_toks + target_toks + [3]
    shift_inputs = full_ids[:-1]
    shift_targets = ([-100] * len(prompt_toks) + target_toks + [3])[1:]
    expected_nll = 0.0
    expected_cnt = 0
    for prev_tok, tgt in zip(shift_inputs, shift_targets):
        if tgt == -100:
            continue
        row = _token_logits(prev_tok)
        m = max(row)
        expected_nll += (m + math.log(sum(math.exp(v - m) for v in row))) - row[tgt]
        expected_cnt += 1
    expected_ppl = math.exp(expected_nll / expected_cnt)
    assert math.isclose(got_ppl, expected_ppl, rel_tol=1e-9, abs_tol=1e-9)

    # Case B: Non-standard model (no `.model` backbone) -> logits_to_keep fallback & TypeError fallback
    seen_keep: list[int | None] = []

    class _FakeNonStandardLM:
        def __init__(self, *, support_keep: bool) -> None:
            self._support_keep = support_keep

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu")])

        def __call__(self, *, input_ids: _FakeTensor, use_cache: bool = True, **kwargs: Any) -> Any:
            assert use_cache is False
            if "logits_to_keep" in kwargs:
                if not self._support_keep:
                    raise TypeError("unexpected keyword argument 'logits_to_keep'")
                k = int(kwargs["logits_to_keep"])
                seen_keep.append(k)
                sliced = [seq[-k:] for seq in input_ids._data]
                return SimpleNamespace(
                    logits=_FakeTensor([[_token_logits(t) for t in seq] for seq in sliced])
                )
            seen_keep.append(None)
            return SimpleNamespace(
                logits=_FakeTensor([[_token_logits(t) for t in seq] for seq in input_ids._data])
            )

    small_target = "0 1 2"  # + EOS => 4 targets, keep_n = 5
    ppl_keep = runner.compute_conditional_val_ppl(
        _FakeNonStandardLM(support_keep=True), _SpaceTok(), [(prompt_str, small_target)]
    )
    ppl_nokeep = runner.compute_conditional_val_ppl(
        _FakeNonStandardLM(support_keep=False), _SpaceTok(), [(prompt_str, small_target)]
    )
    assert seen_keep == [5, None]
    assert math.isclose(ppl_keep, ppl_nokeep, rel_tol=1e-9, abs_tol=1e-9)


def test_adapter_only_resume_reloads_clean_base_under_hf_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify CPT/SFT/RLVR adapter-only resume always reloads a clean base even when HF fallback keeps PeftModel."""

    class _FakeBaseModel:
        _next_id = 0

        def __init__(self) -> None:
            type(self)._next_id += 1
            self.base_id = type(self)._next_id

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu", requires_grad=False)])

    class _FakePeftWrapper:
        def __init__(self, base: Any, adapter_name: str, is_trainable: bool) -> None:
            self.base = base
            self.adapter_name = adapter_name
            self.is_trainable = is_trainable

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu", requires_grad=self.is_trainable)])

    from_pretrained_calls: list[tuple[Any, str, bool]] = []

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(model: Any, model_id: str, *, is_trainable: bool = False) -> _FakePeftWrapper:
            # Must NEVER stack a PeftModel on top of an existing PeftModel!
            assert isinstance(model, _FakeBaseModel), (
                f"Expected raw base model for {model_id}, got {type(model).__name__}"
            )
            adapter_name = Path(model_id).name
            from_pretrained_calls.append((model, adapter_name, is_trainable))
            return _FakePeftWrapper(model, adapter_name, is_trainable)

    class _ForbiddenTrainer:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("Trainer must not be instantiated during adapter-only resume")

    class _FakeTokenizer:
        pad_token = "<pad>"
        pad_token_id = 0
        eos_token_id = 1
        eos_token = "<eos>"
        chat_template = None

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_FakeTokenizer":
            return cls()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
        ),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
    )
    fake_transformers = SimpleNamespace(
        set_seed=lambda seed: None,
        AutoTokenizer=_FakeTokenizer,
        DataCollatorForSeq2Seq=lambda **kw: kw,
        TrainingArguments=type("_TA", (), {"__init__": lambda self, **kw: None}),
        Trainer=_ForbiddenTrainer,
    )
    fake_peft = SimpleNamespace(PeftModel=_FakePeftModel)
    fake_trl = SimpleNamespace(GRPOTrainer=_ForbiddenTrainer, GRPOConfig=type("_GC", (), {}))

    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {
            "torch": fake_torch,
            "datasets": SimpleNamespace(),
            "transformers": fake_transformers,
            "peft": fake_peft,
            "trl": fake_trl if need_trl else None,
        },
    )

    dummy_splits = LoadedStagingSplits(
        cpt_rows=[{"text": "pub fn a() -> Int { 1 }", "fim_spans": [], "repo_cluster_id": "c1"}],
        sft_rows=[
            {
                "messages": [
                    {"role": "user", "content": "write a"},
                    {"role": "assistant", "content": "pub fn a() -> Int { 1 }"},
                ],
                "repo_cluster_id": "c1",
            }
        ],
        rl_train_rows=[{"prompt": "write b", "reference_solution": "pub fn b() -> Int { 2 }", "repo_cluster_id": "r1"}],
        rl_val_rows=[{"prompt": "write v", "reference_solution": "pub fn v() -> Int { 3 }", "repo_cluster_id": "r2"}],
    )
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: dummy_splits)

    dummy_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HumanEval/0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }\n",
        adapted_1_0_tests="test { assert_eq(f(), 1) }\n",
        expected_test_count=1,
    )

    out_dir = tmp_path / "run_out"
    for stage_ckpt in ("plus_cpt", "plus_sft", "plus_rlvr"):
        ckpt_dir = out_dir / "checkpoints" / stage_ckpt
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")

    runner = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-8b",
            use_vllm_eval=False,
            resume=True,
            rlvr_max_steps=4,
            skip_post_train_decontam=True,
        )
    )

    loaded_bases: list[_FakeBaseModel] = []

    def _fake_load_base(self: Any, *args: Any, **kwargs: Any) -> _FakeBaseModel:
        b = _FakeBaseModel()
        loaded_bases.append(b)
        return b

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_load_base_model", _fake_load_base)
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "compute_conditional_val_ppl",
        lambda self, model, tokenizer, val_pairs: {
            _FakeBaseModel: 4.0,
            _FakePeftWrapper: {
                "plus_cpt": 2.5,
                "plus_sft": 2.2,
                "plus_rlvr": 2.1,
            }.get(getattr(model, "adapter_name", ""), 3.0),
        }[type(model)],
    )

    seen_eval_models: list[tuple[str, Any]] = []

    def _fake_eval_stage(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        model_holder: dict[str, Any],
        **kwargs: Any,
    ) -> StageProxyMetrics:
        # Simulate HF fallback: intentionally leave `model_holder["model"]` populated!
        seen_eval_models.append((stage, model_holder["model"]))
        scores = {
            "baseline": (0.10, 0.10, 0.05),
            "plus_cpt": (0.30, 0.25, 0.15),
            "plus_sft": (0.60, 0.55, 0.35),
            "plus_rlvr": (0.65, 0.60, 0.40),
        }[stage]
        return StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=scores[0],
            strict_compile_at_1=scores[1],
            pass_at_1=scores[2],
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": scores[2]}},
        )

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _fake_eval_stage)

    class _DummyPool:
        pass

    verdict = runner.run(
        tmp_path / "staging",
        out_dir,
        holdout_tasks=[dummy_task],
        pool=_DummyPool(),  # type: ignore[arg-type]
    )

    assert [s.stage for s in verdict.stages] == ["baseline", "plus_cpt", "plus_sft", "plus_rlvr"]
    assert [name for _, name, _ in from_pretrained_calls] == ["plus_cpt", "plus_sft", "plus_rlvr"]
    # Every adapter-only resume received a brand-new raw _FakeBaseModel (never a PeftWrapper!)
    assert len({m.base_id for m, _, _ in from_pretrained_calls}) == 3
    assert all(trainable is False for _, _, trainable in from_pretrained_calls)
    # Confirm HF fallback kept models populated between stages, proving reload actually ran
    assert isinstance(seen_eval_models[0][1], _FakeBaseModel)
    assert isinstance(seen_eval_models[1][1], _FakePeftWrapper)
    assert seen_eval_models[1][1].adapter_name == "plus_cpt"
    assert isinstance(seen_eval_models[2][1], _FakePeftWrapper)
    assert seen_eval_models[2][1].adapter_name == "plus_sft"
    assert isinstance(seen_eval_models[3][1], _FakePeftWrapper)
    assert seen_eval_models[3][1].adapter_name == "plus_rlvr"


def test_model_refs_fully_gc_collected_before_vllm_eval(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `_run_with_pool` holds zero leaked local strong refs when `_release_cuda_vram` runs."""

    class _TrackableModel:
        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu", requires_grad=False)])

    class _TrackablePeft:
        def __init__(self, base: _TrackableModel) -> None:
            self.base = base

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu", requires_grad=False)])

    class _FakeTok:
        pad_token = "<pad>"
        eos_token = "<eos>"
        eos_token_id = 1
        chat_template = None

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_FakeTok":
            return cls()

    cuda_calls: list[str] = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            device_count=lambda: 1,
            synchronize=lambda: cuda_calls.append("sync"),
            empty_cache=lambda: cuda_calls.append("empty"),
            ipc_collect=lambda: cuda_calls.append("ipc"),
        ),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
    )
    fake_transformers = SimpleNamespace(
        set_seed=lambda seed: None,
        AutoTokenizer=_FakeTok,
        DataCollatorForSeq2Seq=lambda **kw: kw,
        TrainingArguments=type("_TA", (), {"__init__": lambda self, **kw: None}),
    )
    fake_peft = SimpleNamespace(
        PeftModel=SimpleNamespace(
            from_pretrained=lambda base, path, is_trainable=False: _TrackablePeft(base)
        )
    )

    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {
            "torch": fake_torch,
            "datasets": SimpleNamespace(),
            "transformers": fake_transformers,
            "peft": fake_peft,
            "trl": SimpleNamespace() if need_trl else None,
        },
    )
    monkeypatch.setattr(
        proxy_eval_mod,
        "load_staging_corpus_splits",
        lambda _: LoadedStagingSplits(
            cpt_rows=[{"text": "pub fn a() -> Int { 1 }", "fim_spans": [], "repo_cluster_id": "c1"}],
            sft_rows=[
                {
                    "messages": [
                        {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "a"},
                    ],
                    "repo_cluster_id": "c1",
                }
            ],
            rl_train_rows=[{"prompt": "p", "reference_solution": "r", "repo_cluster_id": "r1"}],
            rl_val_rows=[{"prompt": "p", "reference_solution": "r", "repo_cluster_id": "r2"}],
        ),
    )

    out_dir = tmp_path / "gc_out"
    for ck in ("plus_cpt", "plus_sft"):
        d = out_dir / "checkpoints" / ck
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text("{}\n", encoding="utf-8")

    runner = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-8b",
            resume=True,
            rlvr_max_steps=0,
            skip_post_train_decontam=True,
        )
    )
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "_load_base_model",
        lambda self, *a, **kw: _TrackableModel(),
    )
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "compute_conditional_val_ppl",
        lambda self, model, tokenizer, val_pairs: 2.0,
    )

    gc_verified_stages: list[str] = []

    def _eval_and_assert_gc(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        model_holder: dict[str, Any],
        torch: Any,
        **kwargs: Any,
    ) -> StageProxyMetrics:
        model_ref = weakref.ref(model_holder["model"])
        base_obj = getattr(model_holder["model"], "base", model_holder["model"])
        base_ref = weakref.ref(base_obj)
        del base_obj
        self._release_cuda_vram(model_holder, torch)
        assert model_ref() is None, f"Stage '{stage}' leaked a strong reference to model!"
        assert base_ref() is None, f"Stage '{stage}' leaked a strong reference to base model!"
        gc_verified_stages.append(stage)
        return StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=0.5,
            strict_compile_at_1=0.5,
            pass_at_1=0.2,
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": 0.2}},
        )

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _eval_and_assert_gc)

    dummy_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HumanEval/0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }\n",
        adapted_1_0_tests="test { assert_eq(f(), 1) }\n",
        expected_test_count=1,
    )
    runner.run(
        tmp_path / "staging",
        out_dir,
        holdout_tasks=[dummy_task],
        pool=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert gc_verified_stages == ["baseline", "plus_cpt", "plus_sft"]
    assert "sync" in cuda_calls and "empty" in cuda_calls and "ipc" in cuda_calls

    # Also verify `_detach_trainer_refs` breaks Trainer/Accelerator strong refs
    t_model = _TrackableModel()
    mref = weakref.ref(t_model)
    fake_trainer = SimpleNamespace(
        model=t_model,
        model_wrapped=t_model,
        optimizer=object(),
        lr_scheduler=object(),
        accelerator=SimpleNamespace(_models=[t_model], _optimizers=[], _schedulers=[], _dataloaders=[]),
    )
    del t_model
    HfPeftTrlProxyRunner._detach_trainer_refs(fake_trainer)
    gc.collect()
    assert mref() is None


def test_bound_rl_prompt_hard_cap_with_huge_public_tests() -> None:
    """Verify `_bound_rl_prompt_scaffold_preview` strictly enforces `max_prompt_chars`
    even when `### Public Black-Box Tests` is 40k+ chars, while preserving `### Target Interface`.
    """
    huge_scaf = "// scaffold line\n" * 4000
    target_iface = "\npub fn serial_to_date(serial : Int) -> (Int, Int, Int)\n"
    huge_tests = "\ntest \"case\" { assert_eq(serial_to_date(1), (1900, 1, 1)) }\n" * 1000
    raw = (
        "Implement the MoonBit 1.0 module.\n\n"
        f"### Workspace Scaffold Files\n{huge_scaf}\n"
        f"### Target Interface{target_iface}\n"
        f"### Public Black-Box Tests{huge_tests}"
    )
    assert len(raw) > 100_000

    max_chars = 6144
    trimmed = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(raw, max_chars)
    assert isinstance(trimmed, str)
    assert len(trimmed) <= max_chars
    assert "### Target Interface" in trimmed
    assert "pub fn serial_to_date" in trimmed
    assert "### Public Black-Box Tests" in trimmed

    # Also verify non-marker huge prompts are strictly capped
    plain_huge = "x" * 50_000
    trimmed_plain = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(plain_huge, max_chars)
    assert len(trimmed_plain) <= max_chars

    # And conversational list[dict] format
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": raw},
    ]
    trimmed_msgs = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(msgs, max_chars)
    assert len(trimmed_msgs[1]["content"]) <= max_chars
    assert "pub fn serial_to_date" in trimmed_msgs[1]["content"]


def test_gemma4_softcapping_val_ppl_and_text_only_lora_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify chunked val_ppl applies `final_logit_softcapping` and multimodal Gemma 4 LoRA targets text layers only."""
    import re

    # 1. LoRA target module scoping: multimodal vs pure CausalLM
    pure_lm = SimpleNamespace(model=SimpleNamespace(layers=[]))
    mm_gemma4 = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=[]), vision_tower=object(), audio_tower=object())
    )
    assert isinstance(HfPeftTrlProxyRunner._resolve_lora_target_modules(pure_lm), list)
    mm_pat = HfPeftTrlProxyRunner._resolve_lora_target_modules(mm_gemma4)
    assert isinstance(mm_pat, str)
    assert re.search(mm_pat, "model.language_model.layers.0.self_attn.q_proj")
    assert re.search(mm_pat, "model.language_model.layers.41.mlp.down_proj")
    assert not re.search(mm_pat, "model.vision_tower.encoder.layers.0.self_attn.q_proj")
    assert not re.search(mm_pat, "model.audio_tower.layers.0.self_attn.k_proj")

    # 2. Chunked val_ppl applies final_logit_softcapping = 30.0 accurately
    class _SoftTensor:
        def __init__(self, data: Any) -> None:
            self._data = data

        @property
        def shape(self) -> tuple[int, ...]:
            dims: list[int] = []
            cur = self._data
            while isinstance(cur, list):
                dims.append(len(cur))
                cur = cur[0] if cur else None
            return tuple(dims)

        def size(self, dim: int) -> int:
            return self.shape[dim]

        def float(self) -> "_SoftTensor":
            return self

        def item(self) -> Any:
            return self._data

        def sum(self) -> "_SoftTensor":
            def _s(x: Any) -> int | float:
                return sum(_s(v) for v in x) if isinstance(x, list) else (int(x) if isinstance(x, bool) else x)

            return _SoftTensor(_s(self._data))

        def __ne__(self, other: Any) -> "_SoftTensor":  # type: ignore[override]
            def _m(x: Any) -> Any:
                return [_m(v) for v in x] if isinstance(x, list) else (x != other)

            return _SoftTensor(_m(self._data))

        def __truediv__(self, scalar: float) -> "_SoftTensor":
            def _d(x: Any) -> Any:
                return [_d(v) for v in x] if isinstance(x, list) else (x / scalar)

            return _SoftTensor(_d(self._data))

        def __mul__(self, scalar: float) -> "_SoftTensor":
            def _p(x: Any) -> Any:
                return [_p(v) for v in x] if isinstance(x, list) else (x * scalar)

            return _SoftTensor(_p(self._data))

        def reshape(self, *shape: int) -> "_SoftTensor":
            flat: list[Any] = []

            def _f(x: Any) -> None:
                if isinstance(x, list):
                    for v in x:
                        _f(v)
                else:
                    flat.append(x)

            _f(self._data)
            if len(shape) == 1:
                return _SoftTensor(flat)
            cols = shape[1]
            rows = len(flat) // cols
            return _SoftTensor([flat[r * cols : (r + 1) * cols] for r in range(rows)])

        def __getitem__(self, idx: Any) -> "_SoftTensor":
            if isinstance(idx, _SoftTensor):
                return _SoftTensor([v for v, m in zip(self._data, idx._data) if m])
            if isinstance(idx, tuple):
                cur = self._data
                if len(idx) == 2:
                    s0, s1 = idx
                    return _SoftTensor([row[s1] for row in cur[s0]])
                if len(idx) == 3:
                    s0, s1, s2 = idx
                    return _SoftTensor([[vec[s2] for vec in seq[s1]] for seq in cur[s0]])
            return _SoftTensor(self._data[idx])

    def _tanh(t: _SoftTensor) -> _SoftTensor:
        def _apply(x: Any) -> Any:
            return [_apply(v) for v in x] if isinstance(x, list) else math.tanh(x)

        return _SoftTensor(_apply(t._data))

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> None:
            return None

    def _ce(logits: _SoftTensor, targets: _SoftTensor, reduction: str = "mean") -> _SoftTensor:
        total = 0.0
        for row, tgt in zip(logits._data, targets._data):
            m = max(row)
            lse = m + math.log(sum(math.exp(v - m) for v in row))
            total += lse - row[int(tgt)]
        return _SoftTensor(total if reduction == "sum" else total / len(targets._data))

    fake_torch = SimpleNamespace(
        long="long",
        no_grad=lambda: _NoGrad(),
        tensor=lambda data, dtype=None, device=None: _SoftTensor(data),
        tanh=_tanh,
        nn=SimpleNamespace(functional=SimpleNamespace(cross_entropy=_ce)),
    )
    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {"torch": fake_torch},
    )

    # Large raw logits (60.0) so softcapping at 30.0 makes a huge measurable difference!
    raw_row = [60.0, 0.0, -30.0, 15.0]

    class _FakeGemma4:
        config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(final_logit_softcapping=30.0))

        def __init__(self) -> None:
            self.model = lambda *, input_ids, use_cache=False: SimpleNamespace(
                last_hidden_state=_SoftTensor([[[0.0] for _ in seq] for seq in input_ids._data])
            )

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu")])

        def get_output_embeddings(self) -> Any:
            return lambda h: _SoftTensor([list(raw_row) for _ in h._data])

    class _Tok:
        eos_token_id = 3

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            return [int(x) for x in text.split()]

    runner = HfPeftTrlProxyRunner(ProxyTrainingConfig(max_seq_length=128))
    got_ppl = runner.compute_conditional_val_ppl(_FakeGemma4(), _Tok(), [("0 1", "1")])
    # Expected softcapped CE on targets [1, 3]
    capped = [math.tanh(v / 30.0) * 30.0 for v in raw_row]
    m = max(capped)
    lse = m + math.log(sum(math.exp(v - m) for v in capped))
    expected_ppl = math.exp(((lse - capped[1]) + (lse - capped[3])) / 2.0)
    assert math.isclose(got_ppl, expected_ppl, rel_tol=1e-9, abs_tol=1e-9)


class _RoundTripTokenizer:
    """Deterministic lossless whitespace-aware tokenizer for offline PR 6 tests."""

    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"
    eos_token_id = 1
    unk_token_id = None
    chat_template = "chatml"
    padding_side = "right"

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._i2s: dict[int, str] = {0: "<pad>", 1: "<eos>"}

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_RoundTripTokenizer":
        return cls()

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        return {"<|im_end|>": 2, "<|endoftext|>": 1}.get(tok)

    def apply_chat_template(
        self,
        msgs: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        _ = tokenize
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs]
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids: list[int] = []
        for piece in re.findall(r"\S+|\s+", text):
            tid = self._s2i.get(piece)
            if tid is None:
                tid = len(self._s2i) + 10
                self._s2i[piece] = tid
                self._i2s[tid] = piece
            ids.append(tid)
        return ids

    def decode(self, ids: Any, *, skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        return "".join(self._i2s.get(int(i), "") for i in ids)

    def save_pretrained(self, out_dir: str) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")


def _build_pr6_mock_stack(
    monkeypatch: pytest.MonkeyPatch,
    *,
    vram_gb: int = 24,
    events: dict[str, Any],
) -> None:
    """Install lightweight offline torch/transformers/peft/datasets/trl mocks for PR 6 runner tests."""

    class _MockBaseModel:
        def __init__(self, model_path: str, *, is_4bit: bool = False) -> None:
            self.model_path = model_path
            self.is_loaded_in_4bit = is_4bit
            self.config = SimpleNamespace(
                use_cache=False,
                quantization_config=object() if is_4bit else None,
            )
            self.generation_config = SimpleNamespace(eos_token_id=151643)

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu", requires_grad=False, dtype="bf16")])

        def save_pretrained(self, save_dir: str) -> None:
            p = Path(save_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "config.json").write_text(
                json.dumps({"merged_from": self.model_path}) + "\n", encoding="utf-8"
            )

    class _MockPeftModel:
        def __init__(
            self,
            base: _MockBaseModel,
            *,
            adapter_source: str,
            is_trainable: bool = True,
        ) -> None:
            self.base_model = base
            self.adapter_source = adapter_source
            self.is_trainable = is_trainable
            self.is_loaded_in_4bit = base.is_loaded_in_4bit
            self.config = base.config
            self.generation_config = SimpleNamespace(eos_token_id=base.generation_config.eos_token_id)
            self.peft_config: dict[str, Any] = {"default": {}}

        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu", requires_grad=self.is_trainable, dtype="bf16")])

        def gradient_checkpointing_enable(self, **kwargs: Any) -> None:
            _ = kwargs

        def enable_input_require_grads(self) -> None:
            return None

        def delete_adapter(self, name: str) -> None:
            self.peft_config.pop(name, None)

        def save_pretrained(self, save_dir: str) -> None:
            p = Path(save_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "base": self.base_model.model_path}) + "\n",
                encoding="utf-8",
            )

        def merge_and_unload(self) -> _MockBaseModel:
            events.setdefault("merges", []).append((self.base_model.model_path, self.adapter_source))
            return _MockBaseModel(
                f"merged({self.base_model.model_path}+{self.adapter_source})",
                is_4bit=False,
            )

    class _MockTA:
        def __init__(
            self,
            *,
            output_dir: str = "",
            max_steps: int = 1,
            save_strategy: str = "no",
            save_steps: int = 0,
            save_total_limit: int | None = None,
            gradient_checkpointing_kwargs: dict[str, Any] | None = None,
            use_liger_kernel: bool = False,
            **kwargs: Any,
        ) -> None:
            self.output_dir = output_dir
            self.max_steps = max_steps
            self.save_strategy = save_strategy
            self.save_steps = save_steps
            self.save_total_limit = save_total_limit
            self.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs
            self.use_liger_kernel = use_liger_kernel
            self.extra = kwargs

    class _MockTrainer:
        def __init__(
            self,
            *,
            model: Any,
            args: _MockTA,
            train_dataset: Any,
            data_collator: Any = None,
        ) -> None:
            self.model = model
            self.args = args
            self.train_dataset = train_dataset
            self.data_collator = data_collator
            events.setdefault("trainer_inits", []).append(args)

        def train(self, resume_from_checkpoint: str | None = None) -> None:
            events.setdefault("trainer_trains", []).append(
                (Path(self.args.output_dir).name, resume_from_checkpoint)
            )

    class _MockGRPOConfig:
        def __init__(
            self,
            *,
            output_dir: str = "",
            max_steps: int = 1,
            per_device_train_batch_size: int = 1,
            gradient_accumulation_steps: int = 1,
            num_generations: int = 4,
            max_completion_length: int = 512,
            steps_per_generation: int | None = None,
            optim: str | None = None,
            save_strategy: str = "no",
            save_steps: int = 0,
            save_total_limit: int | None = None,
            gradient_checkpointing_kwargs: dict[str, Any] | None = None,
            use_liger_kernel: bool = False,
            use_vllm: bool = False,
            generation_kwargs: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            self.output_dir = output_dir
            self.max_steps = max_steps
            self.per_device_train_batch_size = per_device_train_batch_size
            self.gradient_accumulation_steps = gradient_accumulation_steps
            self.num_generations = num_generations
            self.max_completion_length = max_completion_length
            self.steps_per_generation = steps_per_generation
            self.optim = optim
            self.save_strategy = save_strategy
            self.save_steps = save_steps
            self.save_total_limit = save_total_limit
            self.use_vllm = use_vllm
            self.generation_kwargs = generation_kwargs
            self.extra = kwargs

    class _MockGRPOTrainer:
        def __init__(
            self,
            *,
            model: Any,
            reward_funcs: Any,
            args: _MockGRPOConfig,
            train_dataset: Any,
            processing_class: Any = None,
            peft_config: Any = None,
        ) -> None:
            self.model = model
            self.args = args
            self.train_dataset = train_dataset
            self.generation_config = SimpleNamespace(eos_token_id=151643)
            self.state = SimpleNamespace(
                log_history=[{"reward": 0.4}, {"reward": 0.5}, {"reward": 0.6}, {"reward": 0.7}]
            )
            events.setdefault("grpo_inits", []).append((args, train_dataset, model))
            events.setdefault("grpo_trainers", []).append(self)

        def train(self, resume_from_checkpoint: str | None = None) -> None:
            events.setdefault("grpo_trains", []).append(
                (Path(self.args.output_dir).name, resume_from_checkpoint)
            )

    class _MockDataset:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        @classmethod
        def from_list(cls, rows: list[dict[str, Any]]) -> "_MockDataset":
            return cls(list(rows))

        @classmethod
        def from_dict(cls, d: dict[str, list[Any]]) -> "_MockDataset":
            keys = list(d.keys())
            n = len(d[keys[0]]) if keys else 0
            return cls([{k: d[k][i] for k in keys} for i in range(n)])

        def map(self, fn: Any, batched: bool = False, remove_columns: Any = None) -> "_MockDataset":
            _ = (batched, remove_columns)
            return self

    def _mock_get_peft_model(base: _MockBaseModel, lora_cfg: Any) -> _MockPeftModel:
        assert isinstance(base, _MockBaseModel), f"Expected clean base, got {type(base).__name__}"
        events.setdefault("fresh_lora", []).append((base.model_path, base.is_loaded_in_4bit))
        return _MockPeftModel(base, adapter_source="fresh_lora", is_trainable=True)

    def _mock_from_pretrained(
        base: _MockBaseModel,
        adapter_dir: str,
        *,
        is_trainable: bool = False,
    ) -> _MockPeftModel:
        assert isinstance(base, _MockBaseModel), f"Expected clean base, got {type(base).__name__}"
        events.setdefault("peft_loads", []).append(
            (base.model_path, Path(adapter_dir).name, base.is_loaded_in_4bit, is_trainable)
        )
        return _MockPeftModel(base, adapter_source=Path(adapter_dir).name, is_trainable=is_trainable)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: True,
            get_device_capability=lambda idx=0: (8, 9),
            get_device_properties=lambda idx=0: SimpleNamespace(
                total_memory=vram_gb * 1024 * 1024 * 1024
            ),
            device_count=lambda: 1,
            synchronize=lambda: None,
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        ),
        float32="float32",
        float16="float16",
        bfloat16="bfloat16",
    )
    fake_transformers = SimpleNamespace(
        set_seed=lambda seed: None,
        AutoTokenizer=_RoundTripTokenizer,
        DataCollatorForSeq2Seq=lambda **kw: kw,
        TrainingArguments=_MockTA,
        Trainer=_MockTrainer,
        trainer_utils=SimpleNamespace(),
    )
    fake_peft = SimpleNamespace(
        LoraConfig=lambda **kw: SimpleNamespace(**kw),
        get_peft_model=_mock_get_peft_model,
        PeftModel=SimpleNamespace(from_pretrained=_mock_from_pretrained),
    )
    fake_datasets = SimpleNamespace(Dataset=_MockDataset)
    fake_trl = SimpleNamespace(GRPOConfig=_MockGRPOConfig, GRPOTrainer=_MockGRPOTrainer)

    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {
            "torch": fake_torch,
            "datasets": fake_datasets,
            "transformers": fake_transformers,
            "peft": fake_peft,
            "trl": fake_trl if need_trl else None,
        },
    )

    def _mock_load_base(
        self: Any,
        transformers: Any,
        torch: Any,
        torch_dtype: Any,
        dev_map: Any,
        *,
        model_path_override: str | None = None,
        load_in_4bit_override: bool | None = None,
    ) -> _MockBaseModel:
        _ = (transformers, torch, torch_dtype, dev_map)
        target = model_path_override or self.config.base_model
        eff_4bit = (
            self.config.load_in_4bit
            if load_in_4bit_override is None
            else bool(load_in_4bit_override)
        )
        events.setdefault("base_loads", []).append((target, eff_4bit))
        return _MockBaseModel(target, is_4bit=eff_4bit)

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_load_base_model", _mock_load_base)


def test_pr6_grpo_4bit_weight_handoff_low_vram_and_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify PR 6 Plan B1:
      1. Hard validation rejects `--grpo-load-in-4bit` + `--use-vllm-grpo` and invalid sampling/grad-accum.
      2. BF16 SFT -> merge into `checkpoints/sft_merged` -> 4-bit NF4 + fresh GRPO LoRA ->
         BF16 `sft_merged` + `plus_rlvr` reload for precision-aligned `val_ppl` & vLLM eval.
      3. `low_vram_gpu` (<20 GiB) does NOT clamp explicit `grpo_max_completion_length=1024` or
         4-bit `grpo_num_generations=4`, honors `--grpo-grad-accum`, auto-selects `paged_adamw_8bit`,
         and raises RL prompt token cap to `min(3072, max_seq_length - max_comp) = 3072`.
      4. Stage 4 resume reloads BF16 `sft_merged` + `plus_rlvr` without re-merging or re-training.
    """
    with pytest.raises(ValueError, match="grpo-load-in-4bit"):
        ProxyTrainingConfig(grpo_load_in_4bit=True, use_vllm_grpo=True)
    with pytest.raises(ValueError, match="eval_temperature"):
        ProxyTrainingConfig(eval_num_samples=5, eval_temperature=0.0)
    with pytest.raises(ValueError, match="grpo_grad_accum"):
        ProxyTrainingConfig(grpo_grad_accum=0)

    events: dict[str, Any] = {}
    _build_pr6_mock_stack(monkeypatch, vram_gb=16, events=events)

    # Create a ~3600-token RL train prompt so we verify the raised 3072 cap (not the old 2048 cap!)
    long_scaf = " ".join(f"tok{i}" for i in range(1800))  # ~3600 whitespace+word pieces
    rl_prompt_text = (
        "Implement MoonBit 1.0 module.\n\n"
        f"### Workspace Interface Summary\n{long_scaf}\n"
        "### Target Interface\npub fn solve(x : Int) -> Int\n\n"
        "### Public Black-Box Tests\ntest { assert_eq(solve(1), 2) }\n"
    )
    dummy_splits = LoadedStagingSplits(
        cpt_rows=[{"text": "pub fn a() -> Int { 1 }\n", "fim_spans": [], "repo_cluster_id": "c1"}],
        sft_rows=[
            {
                "messages": [
                    {"role": "user", "content": "write a"},
                    {"role": "assistant", "content": "```moonbit\npub fn a() -> Int { 1 }\n```"},
                ],
                "repo_cluster_id": "c1",
            }
        ],
        rl_train_rows=[
            {
                "id": "rl_0",
                "prompt": [{"role": "user", "content": rl_prompt_text}],
                "reference_solution": "pub fn solve(x : Int) -> Int { x + 1 }",
                "repo_cluster_id": "r1",
            }
        ],
        rl_val_rows=[
            {
                "id": "rlv_0",
                "prompt": [{"role": "user", "content": "write v"}],
                "reference_solution": "pub fn v() -> Int { 3 }",
                "repo_cluster_id": "r2",
            }
        ],
    )
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: dummy_splits)

    def _mock_val_ppl(self: Any, model: Any, tokenizer: Any, val_pairs: Any) -> float:
        _ = (self, tokenizer)
        events.setdefault("val_ppl_calls", []).append(
            (getattr(model, "is_loaded_in_4bit", None), getattr(model, "adapter_source", "base"), val_pairs[0])
        )
        return {"base": 4.0, "fresh_lora": 2.4, "plus_rlvr": 2.1}.get(
            getattr(model, "adapter_source", "base"), 2.3
        )

    monkeypatch.setattr(HfPeftTrlProxyRunner, "compute_conditional_val_ppl", _mock_val_ppl)

    def _mock_eval_stage(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        out_root: Path,
        vllm_base_model_path: str,
        vllm_lora_dir: Path | None = None,
        use_chat_template: bool = False,
        **kwargs: Any,
    ) -> StageProxyMetrics:
        _ = kwargs
        events.setdefault("eval_stages", []).append(
            (stage, vllm_base_model_path, vllm_lora_dir.name if vllm_lora_dir else None, use_chat_template)
        )
        scores = {
            "baseline": (0.10, 0.10, 0.05),
            "plus_cpt": (0.35, 0.30, 0.15),
            "plus_sft": (0.65, 0.60, 0.40),
            "plus_rlvr": (0.70, 0.65, 0.45),
        }[stage]
        metrics = StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=scores[0],
            strict_compile_at_1=scores[1],
            pass_at_1=scores[2],
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": scores[2]}},
        )
        self._save_stage_metrics(out_root, metrics, num_tasks=1)
        return metrics

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _mock_eval_stage)

    dummy_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HumanEval/0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }\n",
        adapted_1_0_tests="test { assert_eq(f(), 1) }\n",
        expected_test_count=1,
    )
    out_dir = tmp_path / "pr6_4bit_run"
    cfg = ProxyTrainingConfig(
        base_model="demo/base-7b",
        max_seq_length=4096,
        max_new_tokens=512,
        grpo_max_completion_length=1024,
        grpo_num_generations=4,
        grpo_load_in_4bit=True,
        grpo_grad_accum=2,
        cpt_max_steps=4,
        sft_max_steps=4,
        rlvr_max_steps=4,
        cpt_save_steps=100,
        sft_save_steps=50,
        rlvr_save_steps=20,
        save_total_limit=2,
        use_vllm_eval=False,
        resume=True,
        skip_post_train_decontam=True,
    )
    runner = HfPeftTrlProxyRunner(cfg)
    verdict = runner.run(
        tmp_path / "staging",
        out_dir,
        holdout_tasks=[dummy_task],
        pool=SimpleNamespace(),  # type: ignore[arg-type]
    )

    assert verdict.passed is True
    assert [s.stage for s in verdict.stages] == ["baseline", "plus_cpt", "plus_sft", "plus_rlvr"]

    # 1. CPT & SFT TrainerArguments have step checkpointing configured
    ta_by_dir = {Path(ta.output_dir).name: ta for ta in events["trainer_inits"]}
    assert ta_by_dir["plus_cpt"].save_strategy == "steps"
    assert ta_by_dir["plus_cpt"].save_steps == 100
    assert ta_by_dir["plus_cpt"].save_total_limit == 2
    assert ta_by_dir["plus_sft"].save_strategy == "steps"
    assert ta_by_dir["plus_sft"].save_steps == 50
    assert ta_by_dir["plus_sft"].save_total_limit == 2

    # 2. BF16 SFT was merged into checkpoints/sft_merged before 4-bit GRPO
    sft_merged = (out_dir / "checkpoints" / "sft_merged").resolve()
    assert (sft_merged / "merged_complete.json").is_file()
    assert (out_dir / "checkpoints" / "plus_rlvr" / "stage_completed.json").is_file()
    assert ("demo/base-7b", "plus_sft") in events["merges"]

    # 3. GRPO loaded sft_merged in 4-bit + fresh LoRA, kept G=4, max_comp=1024, grad_accum=2, paged_adamw_8bit
    assert len(events["grpo_inits"]) == 1
    grpo_cfg, rl_ds, grpo_model = events["grpo_inits"][0]
    assert grpo_model.is_loaded_in_4bit is True
    assert grpo_model.base_model.model_path == str(sft_merged)
    assert grpo_cfg.optim == "paged_adamw_8bit"
    assert grpo_cfg.gradient_accumulation_steps == 2
    assert grpo_cfg.num_generations == 4
    assert grpo_cfg.max_completion_length == 1024
    assert grpo_cfg.save_strategy == "steps"
    assert grpo_cfg.save_steps == 20
    assert grpo_cfg.save_total_limit == 2

    # 4. Exact tokenizer truncation raised above old 2048 cap (now 4096 - 1024 = 3072)
    rt_tok = _RoundTripTokenizer()
    grpo_user_prompt = rl_ds.rows[0]["prompt"][0]["content"]
    tok_count = len(rt_tok.encode(grpo_user_prompt))
    assert 2048 < tok_count <= 3072
    assert "pub fn solve(x : Int) -> Int" in grpo_user_prompt

    # 5. Post-GRPO val_ppl & vLLM eval BOTH ran on BF16 sft_merged (is_4bit=False) + plus_rlvr!
    rl_val_ppl_is_4bit, rl_val_ppl_adapter, _ = events["val_ppl_calls"][-1]
    assert rl_val_ppl_is_4bit is False
    assert rl_val_ppl_adapter == "plus_rlvr"
    assert events["eval_stages"][-1] == ("plus_rlvr", str(sft_merged), "plus_rlvr", True)

    # 6. Verify Stage 4 resume path also reloads BF16 sft_merged + plus_rlvr without re-training or re-merging
    (out_dir / "stages" / "plus_rlvr_metrics.json").unlink()
    merges_before = len(events["merges"])
    grpo_inits_before = len(events["grpo_inits"])
    events["val_ppl_calls"].clear()
    events["eval_stages"].clear()
    verdict_resumed = runner.run(
        tmp_path / "staging",
        out_dir,
        holdout_tasks=[dummy_task],
        pool=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert verdict_resumed.passed is True
    assert len(events["merges"]) == merges_before
    assert len(events["grpo_inits"]) == grpo_inits_before
    assert events["val_ppl_calls"][-1][0] is False
    assert events["val_ppl_calls"][-1][1] == "plus_rlvr"
    assert events["eval_stages"][-1] == ("plus_rlvr", str(sft_merged), "plus_rlvr", True)


def test_pr6_skip_cpt_merge_cpt_before_sft_baseline_chat_and_true_checkpoint_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify:
      A. `--skip-cpt --baseline-use-chat-template` skips Stage 2 completely (no max_steps=0 Trainer),
         runs SFT as `sft_only` on clean base, and aligns baseline val_ppl + eval to chat template.
      B. `--merge-cpt-before-sft` persists `checkpoints/cpt_merged` and links it to SFT & vLLM eval
         (even when CPT metrics are resumed from cache).
      C. True checkpoint resume: interrupted `checkpoint-100` without `stage_completed.json` is NOT
         treated as completed and passes `resume_from_checkpoint=.../checkpoint-100` to `trainer.train`.
    """
    dummy_splits = LoadedStagingSplits(
        cpt_rows=[{"text": "pub fn a() -> Int { 1 }\n", "fim_spans": [], "repo_cluster_id": "c1"}],
        sft_rows=[
            {
                "messages": [
                    {"role": "user", "content": "write a"},
                    {"role": "assistant", "content": "```moonbit\npub fn a() -> Int { 1 }\n```"},
                ],
                "repo_cluster_id": "c1",
            }
        ],
        rl_train_rows=[],
        rl_val_rows=[
            {
                "id": "rlv_0",
                "prompt": [{"role": "user", "content": "write v"}],
                "reference_solution": "pub fn v() -> Int { 3 }",
                "repo_cluster_id": "r2",
            }
        ],
    )
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: dummy_splits)
    dummy_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HumanEval/0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }\n",
        adapted_1_0_tests="test { assert_eq(f(), 1) }\n",
        expected_test_count=1,
    )

    # --- Part A: --skip-cpt + --baseline-use-chat-template ---
    events_a: dict[str, Any] = {}
    _build_pr6_mock_stack(monkeypatch, vram_gb=24, events=events_a)
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "compute_conditional_val_ppl",
        lambda self, model, tok, pairs: (
            events_a.setdefault("val_pairs", []).append(pairs[0]) or 2.5
        ),
    )

    def _eval_a(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        out_root: Path,
        vllm_base_model_path: str,
        vllm_lora_dir: Path | None = None,
        use_chat_template: bool = False,
        **kwargs: Any,
    ) -> StageProxyMetrics:
        _ = kwargs
        events_a.setdefault("evals", []).append((stage, vllm_base_model_path, use_chat_template))
        sc = {"baseline": (0.10, 0.10, 0.05), "sft_only": (0.60, 0.55, 0.35)}[stage]
        m = StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=sc[0],
            strict_compile_at_1=sc[1],
            pass_at_1=sc[2],
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": sc[2]}},
        )
        self._save_stage_metrics(out_root, m, num_tasks=1)
        return m

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _eval_a)

    out_a = tmp_path / "skip_cpt_run"
    verdict_a = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-7b",
            skip_cpt=True,
            baseline_use_chat_template=True,
            sft_max_steps=4,
            rlvr_max_steps=0,
            use_vllm_eval=False,
            skip_post_train_decontam=True,
        )
    ).run(tmp_path / "staging", out_a, holdout_tasks=[dummy_task], pool=SimpleNamespace())  # type: ignore[arg-type]

    assert verdict_a.passed is True
    assert [s.stage for s in verdict_a.stages] == ["baseline", "sft_only"]
    assert [Path(ta.output_dir).name for ta in events_a["trainer_inits"]] == ["sft_only"]
    assert events_a["evals"] == [
        ("baseline", "demo/base-7b", True),
        ("sft_only", "demo/base-7b", True),
    ]
    # Baseline val_ppl used chat template + ```moonbit fence!
    assert "<|im_start|>assistant\n" in events_a["val_pairs"][0][0]
    assert events_a["val_pairs"][0][1].startswith("```moonbit\n")

    # --- Part B + C: --merge-cpt-before-sft + true step checkpoint resume ---
    events_b: dict[str, Any] = {}
    _build_pr6_mock_stack(monkeypatch, vram_gb=24, events=events_b)
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "compute_conditional_val_ppl",
        lambda self, model, tok, pairs: 4.0 if getattr(model, "adapter_source", "base") == "base" else 2.0,
    )

    def _eval_b(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        out_root: Path,
        vllm_base_model_path: str,
        vllm_lora_dir: Path | None = None,
        use_chat_template: bool = False,
        **kwargs: Any,
    ) -> StageProxyMetrics:
        _ = (vllm_lora_dir, use_chat_template, kwargs)
        events_b.setdefault("evals", []).append((stage, vllm_base_model_path))
        sc = {
            "baseline": (0.10, 0.10, 0.05),
            "plus_cpt": (0.30, 0.25, 0.15),
            "plus_sft": (0.65, 0.60, 0.40),
        }[stage]
        m = StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=sc[0],
            strict_compile_at_1=sc[1],
            pass_at_1=sc[2],
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": sc[2]}},
        )
        self._save_stage_metrics(out_root, m, num_tasks=1)
        return m

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _eval_b)

    out_b = tmp_path / "merge_cpt_resume_run"
    cpt_dir = out_b / "checkpoints" / "plus_cpt"
    (cpt_dir / "checkpoint-50").mkdir(parents=True)
    (cpt_dir / "checkpoint-100").mkdir(parents=True)
    (cpt_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")

    # Interrupted checkpoint-* dir WITHOUT stage_completed.json must NOT be treated as completed!
    assert HfPeftTrlProxyRunner._is_stage_completed(cpt_dir) is False
    # Legacy fixture (adapter_config.json with zero checkpoint-* subdirs) remains backward-compatible!
    legacy_dir = tmp_path / "legacy_adapter"
    legacy_dir.mkdir()
    (legacy_dir / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    assert HfPeftTrlProxyRunner._is_stage_completed(legacy_dir) is True

    verdict_b = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-7b",
            merge_cpt_before_sft=True,
            cpt_max_steps=200,
            sft_max_steps=4,
            rlvr_max_steps=0,
            save_steps=50,
            use_vllm_eval=False,
            resume=True,
            skip_post_train_decontam=True,
        )
    ).run(tmp_path / "staging", out_b, holdout_tasks=[dummy_task], pool=SimpleNamespace())  # type: ignore[arg-type]

    assert verdict_b.passed is True
    assert ("plus_cpt", str((cpt_dir / "checkpoint-100").resolve())) in events_b["trainer_trains"]
    assert (cpt_dir / "stage_completed.json").is_file()
    cpt_merged = (out_b / "checkpoints" / "cpt_merged").resolve()
    assert (cpt_merged / "merged_complete.json").is_file()
    assert (str(cpt_merged), False) in events_b["fresh_lora"]
    assert events_b["evals"][-1] == ("plus_sft", str(cpt_merged))


def test_pr6_multisample_vllm_hf_mcnemar_and_scripts_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify multi-sample vLLM worker, batched HF multi-sample, paired McNemar, CLI/scripts & pyproject train extra."""
    from mbcorpus.export import vllm_eval_worker

    # 1. vllm_eval_worker multi-sample + validation
    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    in_jsonl.write_text(json.dumps({"task_id": "humaneval/0", "prompt": "pub fn f() -> Int {"}) + "\n", encoding="utf-8")

    seen_sp: list[dict[str, Any]] = []

    class _FakeSamplingParams:
        def __init__(self, **kw: Any) -> None:
            seen_sp.append(kw)

    class _FakeLLM:
        def __init__(self, **kw: Any) -> None:
            _ = kw

        def get_tokenizer(self) -> Any:
            return None

        def generate(self, prompts: list[str], sp: Any, lora_request: Any = None) -> list[Any]:
            _ = (sp, lora_request)
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text=f"  {i}\n}}\n") for i in range(5)]
                )
                for _ in prompts
            ]

    fake_vllm = ModuleType("vllm")
    fake_vllm.LLM = _FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = _FakeSamplingParams  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    with pytest.raises(ValueError, match="--temperature > 0.0"):
        vllm_eval_worker.main(
            [
                "--input-jsonl", str(in_jsonl),
                "--output-jsonl", str(out_jsonl),
                "--model", "demo/m",
                "--num-samples", "5",
                "--temperature", "0.0",
            ]
        )

    rc = vllm_eval_worker.main(
        [
            "--input-jsonl", str(in_jsonl),
            "--output-jsonl", str(out_jsonl),
            "--model", "demo/m",
            "--num-samples", "5",
            "--temperature", "0.2",
        ]
    )
    assert rc == 0
    assert seen_sp[-1]["n"] == 5
    assert seen_sp[-1]["temperature"] == 0.2
    rows = read_jsonl(out_jsonl)
    assert len(rows) == 1
    assert rows[0]["task_id"] == "humaneval/0"
    assert len(rows[0]["completions"]) == 5

    # 2. _build_batched_hf_completion_fn multi-sample (n=3, T=0.2)
    class _MiniTensor:
        def __init__(self, mat: list[list[int]]) -> None:
            self._m = mat
            self.shape = (len(mat), len(mat[0]) if mat else 0)

        def to(self, _dev: Any) -> "_MiniTensor":
            return self

        def __getitem__(self, idx: tuple[int, slice]) -> list[int]:
            return self._m[idx[0]][idx[1]]

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> None:
            return None

    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {"torch": SimpleNamespace(no_grad=lambda: _NoGrad())},
    )

    seen_gen_kwargs: list[dict[str, Any]] = []

    class _FakeHFModel:
        def parameters(self) -> Any:
            return iter([SimpleNamespace(device="cpu")])

        def generate(self, **kw: Any) -> _MiniTensor:
            seen_gen_kwargs.append(kw)
            n_ret = int(kw.get("num_return_sequences", 1))
            bs = kw["input_ids"].shape[0]
            return _MiniTensor([[10, 11, 20 + i] for i in range(bs * n_ret)])

    class _FakeHFTok:
        pad_token_id = 0
        eos_token_id = 1
        padding_side = "right"

        def __call__(self, prompts: list[str], **kw: Any) -> dict[str, _MiniTensor]:
            _ = kw
            return {"input_ids": _MiniTensor([[10, 11] for _ in prompts])}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = skip_special_tokens
            return f"comp_{ids[0]}"

    task_he = HoldoutBenchmarkTask("humaneval", "humaneval/0", "HE/0", "fn f() {", "test {}", "test {}", 1)
    task_mc = HoldoutBenchmarkTask("mceval_hard", "mceval_hard/0", "MC/0", "fn g() {", "test {}", "test {}", 1)
    hf_runner = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(eval_num_samples=3, eval_temperature=0.2, eval_batch_size=4)
    )
    batch_fn = hf_runner._build_batched_hf_completion_fn(
        _FakeHFModel(), _FakeHFTok(), use_chat_template=False
    )
    batch_preds = batch_fn([task_he, task_mc])
    assert seen_gen_kwargs[0]["do_sample"] is True
    assert seen_gen_kwargs[0]["num_return_sequences"] == 3
    assert batch_preds["humaneval/0"] == ["comp_20", "comp_21", "comp_22"]
    assert batch_preds["mceval_hard/0"] == ["comp_23", "comp_24", "comp_25"]

    # 3. evaluate_stage_on_holdouts multi-sample + paired McNemar table (overall + McEval-Hard)
    class _MockPool:
        pool_size = 1

        def verify_submission(
            self,
            *,
            task_id: str,
            impl_code: str,
            test_code: str,
            test_filename: str = "eval_wbtest.mbt",
            scaffold_files: Mapping[str, str] | None = None,
            expected_test_count: int | None = None,
            enforce_anticheat: bool = True,
            deny_warn: bool = True,
        ) -> SnippetEvalResult:
            _ = (task_id, test_code, test_filename, scaffold_files, enforce_anticheat, deny_warn)
            ok = "GOOD" in impl_code
            return SnippetEvalResult(
                compile_passed=ok,
                tests_passed=ok,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=0 if ok else 1,
                expected_test_count=expected_test_count or 1,
                executed_outline_count=1 if ok else 0,
                reward=1.0 if ok else 0.0,
            )

    stages_dir = tmp_path / "stages"
    stages_dir.mkdir()
    m_base = evaluate_stage_on_holdouts(
        "baseline",
        [task_he, task_mc],
        None,
        _MockPool(),  # type: ignore[arg-type]
        batch_completion_fn=lambda ts: {t.task_id: ["BAD", "BAD"] for t in ts},
        predictions_out_path=stages_dir / "baseline_predictions.jsonl",
        ks=(1, 2),
        val_ppl=4.0,
    )
    m_sft = evaluate_stage_on_holdouts(
        "sft_only",
        [task_he, task_mc],
        None,
        _MockPool(),  # type: ignore[arg-type]
        batch_completion_fn=lambda ts: {t.task_id: ["GOOD", "GOOD"] for t in ts},
        predictions_out_path=stages_dir / "sft_only_predictions.jsonl",
        ks=(1, 2),
        val_ppl=2.0,
    )
    assert m_sft.pass_at_1 == 1.0
    assert m_sft.pass_at_k[2] == 1.0
    pred_rows = read_jsonl(stages_dir / "sft_only_predictions.jsonl")
    assert pred_rows[0]["completions"] == ["GOOD", "GOOD"]
    assert pred_rows[0]["passed"] is True

    mcnemar = compute_stage_paired_mcnemar_from_dir([m_base, m_sft], stages_dir)
    assert "baseline_vs_sft_only" in mcnemar
    assert mcnemar["baseline_vs_sft_only"]["overall"]["n01_b_only"] == 2
    assert "mceval_hard" in mcnemar["baseline_vs_sft_only"]["by_benchmark"]

    verdict = evaluate_ablation_progression([m_base, m_sft], paired_mcnemar=mcnemar)
    md = render_proxy_ablation_markdown(verdict)
    assert "## Paired Exact McNemar Significance" in md
    assert "McEval-Hard Δ (`p`)" in md
    assert "| `Baseline → SFT-only` | 2 | 2 | 0 | +100.00pp | `0.5` | +100.00pp (`1`) |" in md
    assert verdict.to_dict()["paired_mcnemar"]["baseline_vs_sft_only"]["overall"]["total_paired_tasks"] == 2

    # 4. CLI & scripts parsers + replay_texts wiring in run_colab_7b8b_eval.py + pyproject.toml train extra
    cli_parsed = build_cli_parser().parse_args(
        [
            "proxy-eval",
            "--grpo-load-in-4bit",
            "--grpo-optim", "paged_adamw_8bit",
            "--grpo-grad-accum", "2",
            "--eval-num-samples", "5",
            "--eval-temperature", "0.2",
            "--skip-cpt",
            "--baseline-use-chat-template",
            "--merge-cpt-before-sft",
            "--save-steps", "50",
            "--cpt-save-steps", "100",
            "--sft-save-steps", "50",
            "--rlvr-save-steps", "20",
            "--save-total-limit", "3",
        ]
    )
    assert cli_parsed.grpo_load_in_4bit is True
    assert cli_parsed.grpo_optim == "paged_adamw_8bit"
    assert cli_parsed.grpo_grad_accum == 2
    assert cli_parsed.eval_num_samples == 5
    assert cli_parsed.eval_temperature == 0.2
    assert cli_parsed.skip_cpt is True
    assert cli_parsed.baseline_use_chat_template is True
    assert cli_parsed.merge_cpt_before_sft is True
    assert cli_parsed.cpt_save_steps == 100
    assert cli_parsed.sft_save_steps == 50
    assert cli_parsed.rlvr_save_steps == 20
    assert cli_parsed.save_total_limit == 3

    def _load_script_mod(rel_path: str, name: str) -> Any:
        spec = importlib.util.spec_from_file_location(name, WORKTREE_ROOT / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    proxy_script = _load_script_mod("scripts/run_proxy_ablation.py", "_test_run_proxy_ablation")
    ps_args = proxy_script.build_parser().parse_args(
        ["--grpo-load-in-4bit", "--grpo-grad-accum", "2", "--skip-cpt", "--save-steps", "50"]
    )
    assert ps_args.grpo_load_in_4bit is True
    assert ps_args.grpo_grad_accum == 2
    assert ps_args.skip_cpt is True
    assert ps_args.save_steps == 50

    colab_script = _load_script_mod("scripts/run_colab_7b8b_eval.py", "_test_run_colab_7b8b_eval")
    replay_file = tmp_path / "replay.jsonl"
    replay_file.write_text(
        json.dumps({"text": "def helper(): return 1"}) + "\n"
        + json.dumps({"code": "fn rust_code() {}"}) + "\n",
        encoding="utf-8",
    )
    captured_run_kwargs: list[dict[str, Any]] = []
    monkeypatch.setattr(colab_script, "collect_environment_report", lambda: {"ok": True})
    monkeypatch.setattr(colab_script, "download_hf_corpus_staging", lambda repo, d: tmp_path / "stg")
    monkeypatch.setattr(
        colab_script.HfPeftTrlProxyRunner,
        "run",
        lambda self, **kw: captured_run_kwargs.append({"cfg": self.config, **kw}) or verdict,
    )
    colab_rc = colab_script.main(
        [
            "--mode", "full",
            "--models", "demo/base-7b",
            "--output-dir", str(tmp_path / "colab_out"),
            "--replay-jsonl", str(replay_file),
            "--replay-ratio", "0.25",
            "--grpo-load-in-4bit",
            "--grpo-grad-accum", "2",
            "--merge-cpt-before-sft",
            "--eval-num-samples", "5",
            "--eval-temperature", "0.2",
            "--cpt-save-steps", "100",
            "--sft-save-steps", "50",
            "--rlvr-save-steps", "20",
        ]
    )
    assert colab_rc == 0
    assert len(captured_run_kwargs) == 1
    assert captured_run_kwargs[0]["replay_texts"] == ["def helper(): return 1", "fn rust_code() {}"]
    assert captured_run_kwargs[0]["cfg"].replay_ratio == 0.25
    assert captured_run_kwargs[0]["cfg"].grpo_load_in_4bit is True
    assert captured_run_kwargs[0]["cfg"].grpo_grad_accum == 2
    assert captured_run_kwargs[0]["cfg"].merge_cpt_before_sft is True
    assert captured_run_kwargs[0]["cfg"].eval_num_samples == 5

    # 5. pyproject.toml declares `[project.optional-dependencies] train` with Linux-scoped GPU extras
    pyproj = tomllib.loads((WORKTREE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    train_deps = pyproj["project"]["optional-dependencies"]["train"]
    joined_train = "\n".join(train_deps)
    for pkg in ("torch", "transformers", "peft", "trl", "accelerate", "bitsandbytes", "liger-kernel"):
        assert pkg in joined_train
    assert any("bitsandbytes" in d and "sys_platform == 'linux'" in d for d in train_deps)
    assert any("liger-kernel" in d and "sys_platform == 'linux'" in d for d in train_deps)


def test_encode_sft_masked_chat_base_and_instruct_eos_supervision() -> None:
    """Verify Option A base-EOS supervision & `val_ppl` alignment:
      1. Base model (`eos_token_id=151643`, ChatML tail `[151645, 198]`): trailing
         `[<|im_end|>, \\n]` is cleanly replaced with `[151643]` (no trailing `\\n`,
         no untrained `151645` in final assistant labels) for both single- and multi-turn SFT.
      2. Instruct model (`eos_token_id=151645`): ChatML tail `[151645, 198]` is preserved untouched.
      3. `prepare_rl_val_perplexity_pairs` + `_encode_val_ppl_target_ids` align EOS directly after
         closing ```` ``` ```` for both Base (`151643`) and Instruct (`151645`) with zero double-EOS.
    """
    from mbcorpus.export.proxy_eval import prepare_rl_val_perplexity_pairs

    class _ChatMLStopTokenizer:
        unk_token_id = 0
        chat_template = "chatml"

        def __init__(self, *, eos_token_id: int) -> None:
            self.eos_token_id = eos_token_id
            self._s2i: dict[str, int] = {
                "<|endoftext|>": 151643,
                "<|im_start|>": 151644,
                "<|im_end|>": 151645,
                "\n": 198,
                "```": 73594,
            }
            self._i2s: dict[int, str] = {v: k for k, v in self._s2i.items()}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._s2i.get(tok, self.unk_token_id)

        def apply_chat_template(
            self,
            msgs: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
        ) -> str:
            _ = tokenize
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs]
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
            return "\n".join(parts) + "\n"

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            ids: list[int] = []
            for piece in re.findall(r"<\|[^|]+\|>|```|\n|[^\s`<]+|[ \t]+", text):
                tid = self._s2i.get(piece)
                if tid is None:
                    tid = len(self._s2i) + 200
                    self._s2i[piece] = tid
                    self._i2s[tid] = piece
                ids.append(tid)
            return ids

        def decode(self, ids: Any, *, skip_special_tokens: bool = False) -> str:
            _ = skip_special_tokens
            return "".join(self._i2s.get(int(i), "") for i in ids)

    # 1. Base model (eos=151643, ChatML end=151645 + \n=198)
    base_tok = _ChatMLStopTokenizer(eos_token_id=151643)
    assert HfPeftTrlProxyRunner._collect_stop_token_ids(base_tok) == [151643, 151645]

    single_msgs = [
        {"role": "system", "content": "You are a MoonBit expert."},
        {"role": "user", "content": "Write add(a, b)."},
        {"role": "assistant", "content": "```moonbit\npub fn add(a : Int, b : Int) -> Int { a + b }\n```"},
    ]
    enc_base_single = HfPeftTrlProxyRunner._encode_sft_masked_chat(base_tok, single_msgs, max_seq_length=256)
    assert enc_base_single is not None
    # Final tokens must be [..., 73594 ('```'), 151643 ('<|endoftext|>')] with NO trailing 198 or 151645!
    assert enc_base_single["input_ids"][-2:] == [73594, 151643]
    assert enc_base_single["labels"][-2:] == [73594, 151643]
    supervised_base = [lbl for lbl in enc_base_single["labels"] if lbl != -100]
    assert 151645 not in supervised_base

    multi_msgs = [
        {"role": "system", "content": "You are a MoonBit expert."},
        {"role": "user", "content": "Write add(a, b)."},
        {"role": "assistant", "content": "```moonbit\npub fn add(a : Int, b : Int) -> Int { a + }\n```"},
        {"role": "user", "content": "ERROR [E3002] parse error"},
        {"role": "assistant", "content": "```moonbit\npub fn add(a : Int, b : Int) -> Int { a + b }\n```"},
    ]
    enc_base_multi = HfPeftTrlProxyRunner._encode_sft_masked_chat(base_tok, multi_msgs, max_seq_length=512)
    assert enc_base_multi is not None
    assert enc_base_multi["input_ids"][-2:] == [73594, 151643]
    assert enc_base_multi["labels"][-2:] == [73594, 151643]
    # Earlier turns' <|im_end|> remain in prompt history and are masked -100
    assert [enc_base_multi["labels"][i] for i, t in enumerate(enc_base_multi["input_ids"]) if t == 151645] == [
        -100, -100, -100, -100
    ]

    # 2. Instruct model (eos=151645 == <|im_end|>) remains untouched
    inst_tok = _ChatMLStopTokenizer(eos_token_id=151645)
    enc_inst = HfPeftTrlProxyRunner._encode_sft_masked_chat(inst_tok, single_msgs, max_seq_length=256)
    assert enc_inst is not None
    assert enc_inst["input_ids"][-3:] == [73594, 151645, 198]
    assert enc_inst["labels"][-3:] == [73594, 151645, 198]

    # 3. `val_ppl` target encoding aligns strictly with SFT tail `[..., 73594 ('```'), eos_id]`
    rl_val_rows = [
        {
            "id": "rlv_eos_0",
            "assigned_stage": "rl",
            "rl_subsplit": "rl_val",
            "prompt": [{"role": "user", "content": "Write add(a, b)."}],
            "reference_solution": "pub fn add(a : Int, b : Int) -> Int { a + b }",
        }
    ]
    base_pairs = prepare_rl_val_perplexity_pairs(rl_val_rows, tokenizer=base_tok, use_chat_template=True)
    base_val_tids = HfPeftTrlProxyRunner._encode_val_ppl_target_ids(base_tok, base_pairs[0][1])
    assert base_val_tids[-2:] == [73594, 151643]
    assert base_val_tids.count(151643) == 1

    inst_pairs = prepare_rl_val_perplexity_pairs(rl_val_rows, tokenizer=inst_tok, use_chat_template=True)
    inst_val_tids = HfPeftTrlProxyRunner._encode_val_ppl_target_ids(inst_tok, inst_pairs[0][1])
    assert inst_val_tids[-2:] == [73594, 151645]
    assert inst_val_tids.count(151645) == 1


def test_grpo_eos_stop_tokens_injected_and_persisted_to_merged_generation_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify multi-stop `eos_token_id` is injected into GRPOConfig + model.generation_config
    and persisted to `cpt_merged/generation_config.json` and `sft_merged/generation_config.json`
    (including patching pre-existing resumed merged directories).
    """

    class _ChatMLRoundTripTokenizer(_RoundTripTokenizer):
        eos_token_id = 151643
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<|endoftext|>": 151643, "<|im_end|>": 151645}.get(tok, self.unk_token_id)

    events: dict[str, Any] = {}
    _build_pr6_mock_stack(monkeypatch, vram_gb=24, events=events)
    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False, _orig=proxy_eval_mod._require_gpu_ml_stack: {
            **_orig(need_trl=need_trl),
            "transformers": SimpleNamespace(
                **{
                    **_orig(need_trl=need_trl)["transformers"].__dict__,
                    "AutoTokenizer": _ChatMLRoundTripTokenizer,
                }
            ),
        },
    )

    dummy_splits = LoadedStagingSplits(
        cpt_rows=[{"text": "pub fn a() -> Int { 1 }\n", "fim_spans": [], "repo_cluster_id": "c1"}],
        sft_rows=[
            {
                "messages": [
                    {"role": "user", "content": "write a"},
                    {"role": "assistant", "content": "```moonbit\npub fn a() -> Int { 1 }\n```"},
                ],
                "repo_cluster_id": "c1",
            }
        ],
        rl_train_rows=[
            {
                "id": "rl_0",
                "prompt": [{"role": "user", "content": "write solve"}],
                "reference_solution": "pub fn solve(x : Int) -> Int { x + 1 }",
                "repo_cluster_id": "r1",
            }
        ],
        rl_val_rows=[
            {
                "id": "rlv_0",
                "prompt": [{"role": "user", "content": "write v"}],
                "reference_solution": "pub fn v() -> Int { 3 }",
                "repo_cluster_id": "r2",
            }
        ],
    )
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: dummy_splits)
    monkeypatch.setattr(HfPeftTrlProxyRunner, "compute_conditional_val_ppl", lambda self, m, t, p: 2.0)

    def _mock_eval_stage(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        out_root: Path,
        tasks: Any,
        **kwargs: Any,
    ) -> StageProxyMetrics:
        _ = kwargs
        metrics = StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=0.5,
            strict_compile_at_1=0.5,
            pass_at_1=0.4,
            by_benchmark={"humaneval": {"total_tasks": len(tasks), "pass_at_1": 0.4}},
        )
        self._save_stage_metrics(out_root, metrics, num_tasks=len(tasks))
        return metrics

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _mock_eval_stage)

    dummy_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HumanEval/0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }\n",
        adapted_1_0_tests="test { assert_eq(f(), 1) }\n",
        expected_test_count=1,
    )

    out_dir = tmp_path / "eos_run"
    cfg = ProxyTrainingConfig(
        base_model="Qwen/Qwen2.5-Coder-7B",
        cpt_max_steps=1,
        sft_max_steps=1,
        rlvr_max_steps=1,
        merge_cpt_before_sft=True,
        grpo_load_in_4bit=True,
        grpo_num_generations=4,
        grpo_grad_accum=4,
        use_vllm_eval=False,
        skip_post_train_decontam=True,
    )
    runner = HfPeftTrlProxyRunner(config=cfg)
    runner.run(
        staging_dir=tmp_path / "stg",
        output_dir=out_dir,
        holdout_tasks=[dummy_task],
        pool=SimpleNamespace(),  # type: ignore[arg-type]
    )

    # 1. Both merged model directories persist multi-stop eos_token_id to generation_config.json
    cpt_gen_cfg = json.loads(
        (out_dir / "checkpoints" / "cpt_merged" / "generation_config.json").read_text(encoding="utf-8")
    )
    sft_gen_cfg = json.loads(
        (out_dir / "checkpoints" / "sft_merged" / "generation_config.json").read_text(encoding="utf-8")
    )
    assert cpt_gen_cfg["eos_token_id"] == [151643, 151645]
    assert sft_gen_cfg["eos_token_id"] == [151643, 151645]

    # 2. GRPOConfig, GRPO model (including base_model), and GRPOTrainer.generation_config all receive [151643, 151645]
    assert len(events["grpo_inits"]) == 1
    grpo_args, _rl_ds, grpo_model = events["grpo_inits"][0]
    assert grpo_args.generation_kwargs is not None
    assert grpo_args.generation_kwargs["eos_token_id"] == [151643, 151645]
    assert grpo_model.generation_config.eos_token_id == [151643, 151645]
    assert grpo_model.base_model.generation_config.eos_token_id == [151643, 151645]
    assert events["grpo_trainers"][0].generation_config.eos_token_id == [151643, 151645]

    # 3. Direct helper patches a stale single-EOS generation_config.json while preserving existing keys
    stale_dir = tmp_path / "stale_merged"
    stale_dir.mkdir()
    (stale_dir / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 151643, "eos_token_id": 151643, "do_sample": True}) + "\n",
        encoding="utf-8",
    )
    HfPeftTrlProxyRunner._sync_generation_config_eos_token_ids(stale_dir, [151643, 151645])
    patched = json.loads((stale_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert patched == {"bos_token_id": 151643, "eos_token_id": [151643, 151645], "do_sample": True}


def test_openai_eval_client_stop_passthrough() -> None:
    """Verify `OpenAICompatibleEvalClient` forwards `stop` only when explicitly configured."""
    import httpx
    from mbcorpus.export.eval_harness import OpenAICompatibleEvalClient

    seen_payloads: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
        return httpx.Response(200, json={"choices": [{"text": "ok"}]})

    transport = httpx.MockTransport(_handler)
    c_default = OpenAICompatibleEvalClient(model="m", base_url="http://127.0.0.1:8000/v1", transport=transport)
    c_default.generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=16, temperature=0.0)
    c_default.generate_raw("hi", max_new_tokens=16, temperature=0.0)
    c_default.close()
    assert "stop" not in seen_payloads[0]
    assert "stop" not in seen_payloads[1]

    c_stop = OpenAICompatibleEvalClient(
        model="m",
        base_url="http://127.0.0.1:8000/v1",
        stop=["<|im_end|>", "\n```"],
        transport=transport,
    )
    c_stop.generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=16, temperature=0.0)
    c_stop.generate_raw("hi", max_new_tokens=16, temperature=0.0)
    c_stop.close()
    assert seen_payloads[2]["stop"] == ["<|im_end|>", "\n```"]
    assert seen_payloads[3]["stop"] == ["<|im_end|>", "\n```"]






