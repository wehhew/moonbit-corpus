"""Offline unit tests for 7B/8B/12B scaling, vLLM eval worker, CPT windowing/packing,
Seed-Coder/Qwen/Gemma tokenizer handling, stage checkpoint resume, and dual-metric reports.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import threading
import time
from typing import Any, Mapping

import pytest

from mbcorpus.cli import build_parser as build_cli_parser
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask, evaluate_predictions
from mbcorpus.export.proxy_eval import (
    HfPeftTrlProxyRunner,
    ProxyTrainingConfig,
    StageProxyMetrics,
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
        _vocab = {
            "<[fim-prefix]>": 5,
            "<[fim-suffix]>": 6,
            "<[fim-middle]>": 7,
            "<[end\u2581of\u2581sentence]>": 100001,
        }

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._vocab.get(tok)

    class _Gemma4Tok:
        chat_template = None
        eos_token_id = [1, 106]
        unk_token_id = 3
        _vocab = {"<end_of_turn>": 106}

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._vocab.get(tok, 3)

    class _QwenChatTok:
        chat_template = "chatml"
        eos_token_id = 151643
        unk_token_id = None
        _vocab = {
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
        "scripts/run_colab_7b8b_eval.py",
        "tests/test_proxy_eval_7b8b.py",
    ):
        fpath = WORKTREE_ROOT / rel
        assert fpath.is_file(), f"Missing file: {fpath}"
        raw = fpath.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {rel}"
        assert b"\r" not in raw, f"CR/CRLF found in {rel}"
        raw.decode("utf-8", errors="strict")
