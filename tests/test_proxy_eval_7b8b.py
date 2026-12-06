"""Offline unit tests for 7B/8B/12B scaling, vLLM eval worker, CPT windowing/packing,
Seed-Coder/Qwen/Gemma tokenizer handling, stage checkpoint resume, and dual-metric reports.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import random
import threading
import time
from types import SimpleNamespace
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




