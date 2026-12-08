"""Stage 6 / Layer 5 verification tests: FIM UTF-8 slicing, replay mixing, `val_ppl` math,
Linux `os.killpg` process-group termination, offline/live 4-stage proxy ablation, contamination
anomaly gates, and unified `mbcorpus` Stage 6 CLI subcommands.
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import types
from typing import Any, Mapping

import polars as pl
import pytest

from mbcorpus.cli import build_parser, main as cli_main
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask, adapt_benchmark_tests_to_1_0
from mbcorpus.export.proxy_eval import (
    HfPeftTrlProxyRunner,
    ProxyTrainingConfig,
    StageProxyMetrics,
    build_demo_holdout_tasks,
    compute_perplexity_from_token_nlls,
    demo_stage_completion_generator,
    evaluate_ablation_progression,
    evaluate_stage_on_holdouts,
    format_cpt_fim_example,
    load_staging_corpus_splits,
    mix_cpt_with_replay,
    prepare_rl_val_perplexity_pairs,
    prepare_sft_chat_examples,
    render_proxy_ablation_markdown,
    write_proxy_ablation_reports,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.decontaminate import HoldoutDecontamIndex
from mbcorpus.toolchain import win_job
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult, SnippetSandboxPool

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon_toolchain()


class _OfflineMockSandboxPool:
    """Deterministic offline stand-in for `SnippetSandboxPool` so 4-stage ablation logic runs on Linux CI without `moon`."""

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
        _ = (test_code, test_filename, scaffold_files)
        if enforce_anticheat and "abort(" in impl_code:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-2,
                expected_test_count=expected_test_count or 1,
                executed_outline_count=0,
                anticheat_violations=["contains_abort_or_panic_stub"],
                reward=0.0,
            )
        compiles = "SYNTAX_ERR" not in impl_code and ": i32" not in impl_code
        strict_ok = compiles and (not deny_warn or "WARN_UNUSED" not in impl_code)
        if not strict_ok:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=1,
                expected_test_count=expected_test_count or 1,
                executed_outline_count=0,
                reward=0.0,
                stderr="mock compile failure",
            )
        passes = "PASS_SOLUTION" in impl_code
        return SnippetEvalResult(
            compile_passed=True,
            tests_passed=passes,
            anticheat_passed=True,
            timed_out=False,
            output_truncated=False,
            returncode=0 if passes else 1,
            expected_test_count=expected_test_count or 1,
            executed_outline_count=expected_test_count or 1,
            reward=1.0 if passes else 0.0,
        )


def test_format_cpt_fim_example_utf8_multibyte_and_boundary_validation() -> None:
    source = (
        "///|\n"
        "/// 安全整数加法（UTF-8 多字节中文与表情 🚀 边界验证）\n"
        "pub fn add_checked(a : Int, b : Int) -> Int {\n"
        "  a + b\n"
        "}\n"
    )
    raw = source.encode("utf-8")
    body_bytes = b"  a + b\n"
    start_b = raw.index(body_bytes)
    end_b = start_b + len(body_bytes)
    spans = [{"kind": "fn_body", "start_byte": start_b, "end_byte": end_b}]

    fim_out = format_cpt_fim_example(source, spans, fim_rate=1.0, rng=random.Random(7))
    assert fim_out.startswith("<|fim_prefix|>")
    assert "<|fim_suffix|>" in fim_out
    assert "<|fim_middle|>" in fim_out

    after_prefix = fim_out[len("<|fim_prefix|>") :]
    prefix_part, rest = after_prefix.split("<|fim_suffix|>", 1)
    suffix_part, middle_part = rest.split("<|fim_middle|>", 1)
    assert middle_part == "  a + b\n"
    assert prefix_part + middle_part + suffix_part == source

    # fim_rate=0.0 or empty spans must return untouched causal LM text
    assert format_cpt_fim_example(source, spans, fim_rate=0.0, rng=random.Random(7)) == source
    assert format_cpt_fim_example(source, [], fim_rate=1.0, rng=random.Random(7)) == source

    # Splitting inside a 3-byte Chinese UTF-8 character or 4-byte emoji must raise ValueError
    cn_pos = raw.index("安全".encode("utf-8"))
    with pytest.raises(ValueError, match="multi-byte UTF-8"):
        format_cpt_fim_example(
            source,
            [{"kind": "bad", "start_byte": cn_pos + 1, "end_byte": end_b}],
            fim_rate=1.0,
        )

    emoji_pos = raw.index("🚀".encode("utf-8"))
    with pytest.raises(ValueError, match="multi-byte UTF-8"):
        format_cpt_fim_example(
            source,
            [{"kind": "bad_emoji", "start_byte": 0, "end_byte": emoji_pos + 2}],
            fim_rate=1.0,
        )

    with pytest.raises(ValueError, match="fim_rate"):
        format_cpt_fim_example(source, spans, fim_rate=1.5)


def test_mix_cpt_with_replay_deterministic_ratio_and_interleaving() -> None:
    mb_docs = [f"mb_{i}" for i in range(8)]
    replay_docs = [f"py_replay_{j}" for j in range(5)]

    mixed_a = mix_cpt_with_replay(mb_docs, replay_docs, replay_ratio=0.20, seed=42)
    mixed_b = mix_cpt_with_replay(mb_docs, replay_docs, replay_ratio=0.20, seed=42)
    mixed_c = mix_cpt_with_replay(mb_docs, replay_docs, replay_ratio=0.20, seed=99)

    assert mixed_a == mixed_b
    assert mixed_a != mixed_c
    # 8 MoonBit docs + 2 replay docs = 10 total (exact 20% replay share)
    assert len(mixed_a) == 10
    assert {x for x in mixed_a if x.startswith("mb_")} == set(mb_docs)
    replay_indices = [idx for idx, x in enumerate(mixed_a) if x.startswith("py_replay_")]
    assert len(replay_indices) == 2
    assert replay_indices[1] - replay_indices[0] >= 3

    with pytest.raises(ValueError, match="replay_ratio"):
        mix_cpt_with_replay(mb_docs, replay_docs, replay_ratio=1.0)
    with pytest.raises(ValueError, match="replay_ratio"):
        mix_cpt_with_replay(mb_docs, replay_docs, replay_ratio=-0.1)


def test_sft_chat_and_rl_val_perplexity_data_preparation_and_staging_loader(tmp_path: Path) -> None:
    sft_rows = [
        {
            "id": "sft_1",
            "assigned_stage": "sft",
            "task_type": "compiler_repair",
            "compile_verified": True,
            "messages": [
                {"role": "system", "content": "\ufeffSystem prompt\r\n"},
                {"role": "user", "content": "Fix `fn f() -> i32`\r\n"},
                {"role": "assistant", "content": "pub fn f() -> Int {\n  0\n}\r\n"},
            ],
        }
    ]
    norm_sft = prepare_sft_chat_examples(sft_rows)
    assert len(norm_sft) == 1
    assert norm_sft[0]["messages"][0]["content"] == "System prompt"
    assert "\r" not in norm_sft[0]["messages"][2]["content"]

    with pytest.raises(ValueError, match="compile_verified=False"):
        prepare_sft_chat_examples([{**sft_rows[0], "compile_verified": False}])

    rl_val_rows = [
        {
            "id": "rl_val_0",
            "assigned_stage": "rl",
            "rl_subsplit": "rl_val",
            "prompt": [
                {"role": "system", "content": "Solve in MoonBit 1.0."},
                {"role": "user", "content": "pub fn double_it(x : Int) -> Int"},
            ],
            "reference_solution": "pub fn double_it(x : Int) -> Int {\n  x * 2\n}\n",
        }
    ]
    pairs = prepare_rl_val_perplexity_pairs(rl_val_rows)
    assert len(pairs) == 1
    assert "double_it" in pairs[0][0]
    assert pairs[0][1] == "pub fn double_it(x : Int) -> Int {\n  x * 2\n}\n"

    # Reject non-validation or CPT/SFT leaked rows
    with pytest.raises(ValueError, match="rl_val"):
        prepare_rl_val_perplexity_pairs([{**rl_val_rows[0], "rl_subsplit": "rl_train"}])
    with pytest.raises(ValueError, match="cross-stage isolation"):
        prepare_rl_val_perplexity_pairs([{**rl_val_rows[0], "assigned_stage": "cpt"}])

    # Test staging Parquet loader + cluster disjointness check
    staging = tmp_path / "staging"
    (staging / "cpt_permissive").mkdir(parents=True)
    (staging / "sft_permissive").mkdir(parents=True)
    (staging / "rl_verifiable").mkdir(parents=True)

    pl.DataFrame(
        [{"id": "c0", "repo_cluster_id": "cluster_cpt_a", "text": "pub fn a() -> Int { 1 }", "fim_spans": []}]
    ).write_parquet(staging / "cpt_permissive" / "part-0.parquet")
    pl.DataFrame(
        [{**sft_rows[0], "repo_cluster_id": "cluster_cpt_a"}]
    ).write_parquet(staging / "sft_permissive" / "part-0.parquet")
    pl.DataFrame(
        [
            {**rl_val_rows[0], "repo_cluster_id": "cluster_rl_x"},
            {**rl_val_rows[0], "id": "rl_tr_0", "rl_subsplit": "rl_train", "repo_cluster_id": "cluster_rl_x"},
        ]
    ).write_parquet(staging / "rl_verifiable" / "part-0.parquet")

    loaded = load_staging_corpus_splits(staging)
    assert len(loaded.cpt_rows) == 1
    assert len(loaded.sft_rows) == 1
    assert len(loaded.rl_train_rows) == 1
    assert len(loaded.rl_val_rows) == 1

    # Contaminating cluster overlap between CPT and RL must raise ValueError
    pl.DataFrame(
        [{**rl_val_rows[0], "repo_cluster_id": "cluster_cpt_a"}]
    ).write_parquet(staging / "rl_verifiable" / "part-0.parquet")
    with pytest.raises(ValueError, match="Cluster isolation violation"):
        load_staging_corpus_splits(staging)


def test_compute_perplexity_from_token_nlls_exact_math_and_edge_cases() -> None:
    # Token-weighted: (10.0 + 20.0) / (5 + 15) = 1.5 -> exp(1.5)
    ppl = compute_perplexity_from_token_nlls([10.0, 20.0], [5, 15])
    assert ppl == pytest.approx(math.exp(1.5), rel=1e-9)

    # Exponent clamping <= 80.0 prevents OverflowError
    huge_ppl = compute_perplexity_from_token_nlls([99999.0], [10])
    assert huge_ppl == pytest.approx(math.exp(80.0), rel=1e-9)

    with pytest.raises(ValueError, match="non-empty"):
        compute_perplexity_from_token_nlls([], [])
    with pytest.raises(ValueError, match="Total target token count"):
        compute_perplexity_from_token_nlls([0.0, 0.0], [0, 0])
    with pytest.raises(ValueError, match=">= 0"):
        compute_perplexity_from_token_nlls([1.0], [-3])
    with pytest.raises(ValueError, match="finite"):
        compute_perplexity_from_token_nlls([float("nan")], [5])
    with pytest.raises(ValueError, match=">= 0.0"):
        compute_perplexity_from_token_nlls([-0.5], [5])
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_perplexity_from_token_nlls([1.0, 2.0], [5])


def test_lazy_gpu_stack_import_error_is_actionable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "trl", None)
    runner = HfPeftTrlProxyRunner(ProxyTrainingConfig(rlvr_max_steps=10))
    with pytest.raises(ImportError, match="uv pip install torch transformers peft trl datasets accelerate"):
        runner.run(staging_dir=tmp_path, output_dir=tmp_path / "out")


def test_posix_os_killpg_invoked_on_linux_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, Any]] = []
    popen_kwargs_seen: dict[str, Any] = {}

    class _FakeTimeoutPopen:
        def __init__(self, args: Any, **kwargs: Any) -> None:
            _ = args
            popen_kwargs_seen.update(kwargs)
            self.pid = 42424
            self.returncode: int | None = None
            self.stdout = io.BytesIO(b"partial out\n")
            self.stderr = io.BytesIO(b"partial err\n")
            self._killed = False

        def wait(self, timeout: float | None = None) -> int:
            if not self._killed:
                raise subprocess.TimeoutExpired(cmd=["moon", "test"], timeout=timeout or 0.1)
            self.returncode = -9
            return -9

        def kill(self) -> None:
            events.append(("proc.kill", self.pid))
            self._killed = True
            self.returncode = -9

    def _fake_killpg(pgid: int, sig: int) -> None:
        events.append(("os.killpg", (pgid, int(sig))))

    monkeypatch.setattr(win_job.sys, "platform", "linux")
    monkeypatch.setattr(win_job.subprocess, "Popen", _FakeTimeoutPopen)
    monkeypatch.setattr(os, "killpg", _fake_killpg, raising=False)
    monkeypatch.setattr(signal, "SIGKILL", 9, raising=False)

    res = win_job.run_bounded_subprocess(["moon", "test"], timeout_sec=0.05)
    assert res.timed_out is True
    assert res.returncode == -9
    assert popen_kwargs_seen.get("start_new_session") is True
    assert popen_kwargs_seen.get("creationflags") == 0
    assert events[0] == ("os.killpg", (42424, int(getattr(signal, "SIGKILL", 9))))
    assert ("proc.kill", 42424) in events


def _make_offline_holdout_tasks() -> list[HoldoutBenchmarkTask]:
    return [
        HoldoutBenchmarkTask(
            benchmark="humaneval",
            task_id="humaneval/0",
            original_id="HumanEval/0",
            raw_prompt="fn f_he(x : Int) -> Int {",
            raw_tests="test { assert_eq!(f_he(21), 42) }\n",
            adapted_1_0_tests="test { assert_eq(f_he(21), 42) }\n",
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mbpp",
            task_id="mbpp/0",
            original_id="MBPP/1",
            raw_prompt="fn f_mbpp(s : String) -> String {",
            raw_tests='test { assert_eq!(f_mbpp("moonbit_unique_probe_literal"), "ok_7391") }\n',
            adapted_1_0_tests='test { assert_eq(f_mbpp("moonbit_unique_probe_literal"), "ok_7391") }\n',
            expected_test_count=1,
        ),
        HoldoutBenchmarkTask(
            benchmark="mceval_hard",
            task_id="mceval_hard/0",
            original_id="MoonBit/15",
            raw_prompt="fn f_mc(n : Int) -> Int {",
            raw_tests="test { assert_eq!(f_mc(300), 284) }\n",
            adapted_1_0_tests="test { assert_eq(f_mc(300), 284) }\n",
            expected_test_count=1,
        ),
    ]


def test_offline_4stage_ablation_progression_markdown_and_json_reports(tmp_path: Path) -> None:
    tasks = _make_offline_holdout_tasks()
    mock_pool: Any = _OfflineMockSandboxPool()

    s_base = evaluate_stage_on_holdouts(
        "baseline",
        tasks,
        lambda _t: "  let x: i32 = 0;\n  SYNTAX_ERR\n}\n",
        mock_pool,
        checkpoint_id="Qwen2.5-Coder-1.5B",
        val_ppl=19.50,
    )
    s_cpt = evaluate_stage_on_holdouts(
        "plus_cpt",
        tasks,
        lambda t: "  0\n}\n" if t.benchmark == "humaneval" else "  SYNTAX_ERR\n}\n",
        mock_pool,
        checkpoint_id="ckpt-cpt",
        val_ppl=5.40,
    )
    s_sft = evaluate_stage_on_holdouts(
        "plus_sft",
        tasks,
        lambda t: "  // PASS_SOLUTION\n  42\n}\n" if t.benchmark != "mceval_hard" else "  0\n}\n",
        mock_pool,
        checkpoint_id="ckpt-sft",
        val_ppl=5.10,
    )
    s_rlvr = evaluate_stage_on_holdouts(
        "plus_rlvr",
        tasks,
        lambda _t: "  // PASS_SOLUTION\n  284\n}\n",
        mock_pool,
        checkpoint_id="ckpt-rlvr",
        val_ppl=5.15,
        rl_train_reward_mean=0.82,
        rl_reward_collapsed=False,
    )

    verdict = evaluate_ablation_progression(
        [s_base, s_cpt, s_sft, s_rlvr],
        holdout_tasks=tasks,
        training_texts=["pub fn unrelated_helper(a : Int) -> Int { a + 1 }\n"],
    )
    assert verdict.passed is True
    assert verdict.cpt_reduced_val_ppl is True
    assert verdict.sft_improved_compile_at_1 is True
    assert verdict.rlvr_non_regressive is True
    assert verdict.contamination_anomaly_detected is False
    assert verdict.net_compile_at_1_gain == pytest.approx(1.0)
    assert verdict.net_pass_at_1_gain == pytest.approx(1.0)

    md_text = render_proxy_ablation_markdown(verdict)
    for token in ("Baseline", "+CPT", "+SFT", "+RLVR", "HumanEval", "MBPP", "McEval-Hard", "PASS"):
        assert token in md_text

    md_path, json_path = write_proxy_ablation_reports(verdict, tmp_path / "reports")
    assert md_path.is_file()
    assert json_path.is_file()
    assert not md_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert b"\r" not in md_path.read_bytes()
    assert not json_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert b"\r" not in json_path.read_bytes()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["passed"] is True
    assert len(parsed["stages"]) == 4
    assert parsed["gates"]["zero_contamination_anomaly"] is True


def test_negative_gates_contamination_leak_memorization_spike_and_rlvr_collapse() -> None:
    tasks = _make_offline_holdout_tasks()
    decontam_idx = HoldoutDecontamIndex.build(tasks, run_moon_fmt=False)

    clean_stages = [
        StageProxyMetrics(
            stage="baseline",
            checkpoint_id="base",
            val_ppl=18.0,
            compile_at_1=0.05,
            strict_compile_at_1=0.02,
            pass_at_1=0.01,
            by_benchmark={"mceval_hard": {"pass_at_1": 0.0}},
        ),
        StageProxyMetrics(
            stage="plus_cpt",
            checkpoint_id="cpt",
            val_ppl=5.2,
            compile_at_1=0.45,
            strict_compile_at_1=0.40,
            pass_at_1=0.18,
            by_benchmark={"mceval_hard": {"pass_at_1": 0.12}},
        ),
        StageProxyMetrics(
            stage="plus_sft",
            checkpoint_id="sft",
            val_ppl=4.9,
            compile_at_1=0.82,
            strict_compile_at_1=0.78,
            pass_at_1=0.44,
            by_benchmark={"mceval_hard": {"pass_at_1": 0.30}},
        ),
        StageProxyMetrics(
            stage="plus_rlvr",
            checkpoint_id="rlvr",
            val_ppl=5.0,
            compile_at_1=0.88,
            strict_compile_at_1=0.85,
            pass_at_1=0.52,
            by_benchmark={"mceval_hard": {"pass_at_1": 0.38}},
            rl_train_reward_mean=0.75,
            rl_reward_collapsed=False,
        ),
    ]

    # Negative Gate 1: HoldoutDecontamIndex catches leaked high-specificity test I/O literal in training corpus
    leaked_doc = (
        'test {\n  assert_eq(renamed_fn("moonbit_unique_probe_literal"), "ok_7391")\n}\n'
    )
    v_leaked = evaluate_ablation_progression(
        clean_stages,
        holdout_tasks=tasks,
        training_texts=[leaked_doc],
        decontam_index=decontam_idx,
    )
    assert v_leaked.passed is False
    assert v_leaked.contamination_anomaly_detected is True
    assert v_leaked.leaked_training_docs == 1

    # Negative Gate 2: Suspicious pre-SFT CPT memorization spike (`val_ppl=1.01`, `mceval_hard pass@1=0.95` from `0.00`)
    spiked_stages = [
        clean_stages[0],
        StageProxyMetrics(
            stage="plus_cpt",
            checkpoint_id="cpt-memorized",
            val_ppl=1.01,
            compile_at_1=0.96,
            strict_compile_at_1=0.95,
            pass_at_1=0.95,
            by_benchmark={"mceval_hard": {"pass_at_1": 0.95}},
        ),
        clean_stages[2],
    ]
    v_spike = evaluate_ablation_progression(spiked_stages)
    assert v_spike.passed is False
    assert v_spike.contamination_anomaly_detected is True
    assert v_spike.memorization_spike_detected is True

    # Negative Gate 3a: RLVR reward collapse
    collapsed_stages = [
        clean_stages[0],
        clean_stages[1],
        clean_stages[2],
        StageProxyMetrics(
            stage="plus_rlvr",
            checkpoint_id="rlvr-collapsed",
            val_ppl=5.1,
            compile_at_1=0.85,
            strict_compile_at_1=0.80,
            pass_at_1=0.45,
            rl_train_reward_mean=0.0,
            rl_reward_collapsed=True,
        ),
    ]
    v_collapsed = evaluate_ablation_progression(collapsed_stages)
    assert v_collapsed.passed is False
    assert v_collapsed.rlvr_non_regressive is False

    # Negative Gate 3b: Negative net pass@1 gain
    regressed_stages = [
        StageProxyMetrics(
            stage="baseline",
            checkpoint_id="base",
            val_ppl=12.0,
            compile_at_1=0.20,
            strict_compile_at_1=0.15,
            pass_at_1=0.20,
        ),
        StageProxyMetrics(
            stage="plus_cpt",
            checkpoint_id="cpt",
            val_ppl=6.0,
            compile_at_1=0.40,
            strict_compile_at_1=0.35,
            pass_at_1=0.18,
        ),
        StageProxyMetrics(
            stage="plus_sft",
            checkpoint_id="sft",
            val_ppl=5.8,
            compile_at_1=0.50,
            strict_compile_at_1=0.45,
            pass_at_1=0.15,
        ),
    ]
    v_neg = evaluate_ablation_progression(regressed_stages)
    assert v_neg.passed is False
    assert v_neg.net_gains_met is False


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit `moon` toolchain required for live Wasm sandbox test")
def test_live_moon_sandbox_4stage_ablation_and_demo_cli_script(tmp_path: Path) -> None:
    bridge = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    bridge.ensure_built()
    migrator = SafeSyntaxMigrator(bridge=bridge)

    tasks = build_demo_holdout_tasks(migrator=migrator)
    assert len(tasks) == 3
    assert [t.task_id for t in tasks] == ["humaneval/0", "mbpp/0", "mceval_hard/0"]
    for t in tasks:
        assert "assert_eq!" in t.raw_tests
        assert "assert_eq!" not in t.adapted_1_0_tests
        assert adapt_benchmark_tests_to_1_0(t.raw_tests, migrator) == t.adapted_1_0_tests

    pool = SnippetSandboxPool(
        pool_dir=tmp_path / "live_pool",
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=15.0,
    )

    s_base = evaluate_stage_on_holdouts(
        "baseline",
        tasks,
        demo_stage_completion_generator("baseline"),
        pool,
        checkpoint_id="Qwen2.5-Coder-1.5B-base",
        val_ppl=18.2,
    )
    s_cpt = evaluate_stage_on_holdouts(
        "plus_cpt",
        tasks,
        demo_stage_completion_generator("plus_cpt"),
        pool,
        checkpoint_id="plus-cpt",
        val_ppl=5.1,
    )
    s_sft = evaluate_stage_on_holdouts(
        "plus_sft",
        tasks,
        demo_stage_completion_generator("plus_sft"),
        pool,
        checkpoint_id="plus-sft",
        val_ppl=4.7,
    )
    s_rlvr = evaluate_stage_on_holdouts(
        "plus_rlvr",
        tasks,
        demo_stage_completion_generator("plus_rlvr"),
        pool,
        checkpoint_id="plus-rlvr",
        val_ppl=4.8,
        rl_train_reward_mean=0.78,
        rl_reward_collapsed=False,
    )

    assert s_base.compile_at_1 == pytest.approx(0.0)
    assert s_base.pass_at_1 == pytest.approx(0.0)
    assert s_cpt.compile_at_1 == pytest.approx(1.0 / 3.0)
    assert s_sft.compile_at_1 == pytest.approx(1.0)
    assert s_sft.strict_compile_at_1 == pytest.approx(1.0)
    assert s_sft.pass_at_1 == pytest.approx(2.0 / 3.0)
    assert s_rlvr.compile_at_1 == pytest.approx(1.0)
    assert s_rlvr.strict_compile_at_1 == pytest.approx(1.0)
    assert s_rlvr.pass_at_1 == pytest.approx(1.0)

    verdict = evaluate_ablation_progression([s_base, s_cpt, s_sft, s_rlvr], holdout_tasks=tasks)
    assert verdict.passed is True
    assert verdict.net_compile_at_1_gain == pytest.approx(1.0)
    assert verdict.net_pass_at_1_gain == pytest.approx(1.0)

    # Execute `scripts/run_proxy_ablation.py --demo-sandbox` end-to-end as a real subprocess
    script_path = WORKTREE_ROOT / "scripts" / "run_proxy_ablation.py"
    demo_out_dir = tmp_path / "demo_script_out"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WORKTREE_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--demo-sandbox",
            "--output-dir",
            str(demo_out_dir),
        ],
        cwd=str(WORKTREE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    cli_summary = json.loads(proc.stdout)
    assert cli_summary["passed"] is True
    assert cli_summary["net_compile_at_1_gain"] == pytest.approx(1.0)
    assert cli_summary["net_pass_at_1_gain"] == pytest.approx(1.0)
    assert (demo_out_dir / "proxy_ablation_table.md").is_file()
    assert (demo_out_dir / "proxy_ablation_report.json").is_file()


def test_mbcorpus_cli_all_subcommands_help_and_lazy_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    parser = build_parser()
    subcommands = (
        ["--help"],
        ["doctor", "--help"],
        ["analyze-file", "--help"],
        ["inspect-module", "--help"],
        ["audit-corpus", "--help"],
        ["export-hf", "--help"],
        ["proxy-eval", "--help"],
    )
    for argv in subcommands:
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(argv)
        assert exc_info.value.code == 0

    # Verify default private behavior on `export-hf` vs `--public`
    parsed_priv = parser.parse_args(
        ["export-hf", "--staging-dir", str(tmp_path), "--repo-id", "org/mb", "--dry-run"]
    )
    assert parsed_priv.public is False
    assert parsed_priv.dry_run is True

    parsed_pub = parser.parse_args(
        ["export-hf", "--staging-dir", str(tmp_path), "--repo-id", "org/mb", "--public"]
    )
    assert parsed_pub.public is True

    # Verify lazy dispatch for `audit-corpus` and `export-hf` with exact Stage 6 contract signatures
    fake_audit = types.ModuleType("mbcorpus.quality.audit_report")
    fake_audit.audit_corpus_directory = (  # type: ignore[attr-defined]
        lambda parquet_dir, output_dir, seed=20261202, proxy_report_path=None: {
            "passed_static_gates": True,
            "parquet_dir": str(parquet_dir),
            "output_dir": str(output_dir),
            "seed": seed,
        }
    )
    monkeypatch.setitem(sys.modules, "mbcorpus.quality.audit_report", fake_audit)
    rc_audit = cli_main(["audit-corpus", "--parquet-dir", str(tmp_path), "--output-dir", str(tmp_path / "r")])
    assert rc_audit == 0

    # Verify FAILED audit returns non-zero exit code `1` (never silently defaulting to True!)
    fake_audit.audit_corpus_directory = (  # type: ignore[attr-defined]
        lambda parquet_dir, output_dir, seed=20261202, proxy_report_path=None: {
            "passed_static_gates": False,
            "violations": ["layer3:cluster_cap"],
        }
    )
    assert cli_main(["audit-corpus", "--parquet-dir", str(tmp_path), "--output-dir", str(tmp_path / "r")]) == 1

    captured_export: dict[str, Any] = {}
    fake_export = types.ModuleType("mbcorpus.export.hf_exporter")

    def _mock_export(
        *,
        staging_dir: Path,
        parquet_dir: Path | None = None,
        repo_id: str | None = None,
        private: bool = True,
        dry_run: bool = False,
        proxy_report_path: Path | None = None,
    ) -> dict[str, Any]:
        captured_export.update(
            {
                "staging_dir": staging_dir,
                "parquet_dir": parquet_dir,
                "repo_id": repo_id,
                "private": private,
                "dry_run": dry_run,
            }
        )
        return {"ok": True, "private": private}

    fake_export.export_and_publish_hf_dataset = _mock_export  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mbcorpus.export.hf_exporter", fake_export)
    rc_exp = cli_main(
        ["export-hf", "--staging-dir", str(tmp_path), "--repo-id", "org/moonbit-corpus", "--dry-run"]
    )
    assert rc_exp == 0
    assert captured_export["private"] is True
    assert captured_export["dry_run"] is True

    # Dry-run without `--repo-id` also dispatches cleanly with `repo_id=None`
    rc_dry_no_repo = cli_main(["export-hf", "--staging-dir", str(tmp_path), "--dry-run"])
    assert rc_dry_no_repo == 0
    assert captured_export["repo_id"] is None


def test_audit_regressions_eval_stem_bpe_boundary_and_missing_val_ppl(tmp_path: Path) -> None:
    from mbcorpus.export.proxy_eval import HfPeftTrlProxyRunner, load_staging_corpus_splits

    # 1. `ProxyAblationVerdict.to_dict()` emits BOTH `passed` and `passed_all_gates`,
    #    and missing `val_ppl` on `plus_cpt` fails `cpt_reduced_val_ppl` by default!
    missing_ppl_stages = [
        StageProxyMetrics(
            stage="baseline",
            checkpoint_id="b",
            val_ppl=None,
            compile_at_1=0.1,
            strict_compile_at_1=0.1,
            pass_at_1=0.0,
        ),
        StageProxyMetrics(
            stage="plus_cpt",
            checkpoint_id="c",
            val_ppl=None,
            compile_at_1=0.5,
            strict_compile_at_1=0.5,
            pass_at_1=0.2,
        ),
    ]
    v_missing_ppl = evaluate_ablation_progression(missing_ppl_stages)
    assert v_missing_ppl.passed is False
    assert v_missing_ppl.cpt_reduced_val_ppl is False
    assert v_missing_ppl.to_dict()["passed_all_gates"] is False

    # 2. `load_staging_corpus_splits` does NOT misclassify `rl_eval_train.parquet` ("eval" != "val")
    #    and raises `ValueError` when `rl_val` is empty!
    stg = tmp_path / "stg_eval_stem"
    (stg / "cpt_permissive").mkdir(parents=True)
    (stg / "sft_permissive").mkdir(parents=True)
    (stg / "rl_verifiable").mkdir(parents=True)
    pl.DataFrame([{"id": "c1", "repo_cluster_id": "cl_cpt", "text": "pub fn f() -> Int { 1 }\n"}]).write_parquet(
        stg / "cpt_permissive" / "train.parquet"
    )
    pl.DataFrame(
        [
            {
                "id": "s1",
                "repo_cluster_id": "cl_cpt",
                "assigned_stage": "sft",
                "compile_verified": True,
                "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            }
        ]
    ).write_parquet(stg / "sft_permissive" / "train.parquet")
    pl.DataFrame(
        [
            {
                "id": "r_tr",
                "repo_cluster_id": "cl_rl",
                "assigned_stage": "rl",
                "rl_subsplit": "rl_train",
                "prompt": [{"role": "user", "content": "p"}],
                "reference_solution": "pub fn g() -> Int { 2 }\n",
            }
        ]
    ).write_parquet(stg / "rl_verifiable" / "rlvr_eval_train.parquet")

    with pytest.raises(ValueError, match="rl_val"):
        load_staging_corpus_splits(stg)

    pl.DataFrame(
        [
            {
                "id": "r_val",
                "repo_cluster_id": "cl_rl",
                "assigned_stage": "rl",
                "rl_subsplit": "rl_val",
                "prompt": [{"role": "user", "content": "p2"}],
                "reference_solution": "pub fn h() -> Int { 3 }\n",
            }
        ]
    ).write_parquet(stg / "rl_verifiable" / "validation.parquet")
    splits = load_staging_corpus_splits(stg)
    assert len(splits.rl_train_rows) == 1
    assert len(splits.rl_val_rows) == 1

    # 3. `_encode_sft_masked_chat` handles BPE boundary token merges cleanly without empty target / NaN labels
    class _FakeBpeBoundaryTokenizer:
        chat_template = "fake"
        eos_token_id = 99

        def apply_chat_template(self, msgs: list, *, tokenize: bool = False, add_generation_prompt: bool = False) -> str:
            if add_generation_prompt:
                return "PROMPT_HDR\n"
            return "PROMPT_HDR\n" + msgs[-1]["content"]

        def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
            if text == "PROMPT_HDR\n":
                # 3 tokens where last token `12` is `\n` before BPE merges `\n` + `pub` -> `25`!
                return [10, 11, 12]
            return [10, 11, 25, 26, 99]

    encoded = HfPeftTrlProxyRunner._encode_sft_masked_chat(
        _FakeBpeBoundaryTokenizer(),
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "pub fn f() {}"}],
        max_seq_length=32,
    )
    assert encoded["input_ids"] == [10, 11, 25, 26, 99]
    assert encoded["labels"] == [-100, -100, 25, 26, 99]


def test_colab_t4_fp16_fallback_lora_upcast_and_stratified_eval_cap() -> None:
    """Verify Colab T4 (`cuda=True, bf16=False -> fp16=True`) vs L4/A100 (`bf16=True`)
    dtype selection, trainable LoRA `float32` GradScaler upcast, and stratified `--max-eval-tasks`.
    """

    class _FakeCuda:
        def __init__(self, avail: bool, bf16_ok: bool) -> None:
            self._avail = avail
            self._bf16_ok = bf16_ok

        def is_available(self) -> bool:
            return self._avail

        def is_bf16_supported(self) -> bool:
            return self._bf16_ok

    class _FakeTorch:
        float16 = "fp16_dtype"
        bfloat16 = "bf16_dtype"
        float32 = "fp32_dtype"

        def __init__(self, avail: bool, bf16_ok: bool) -> None:
            self.cuda = _FakeCuda(avail, bf16_ok)

    cfg = ProxyTrainingConfig()
    # Colab T4 (Turing SM75): CUDA available, BF16 unsupported -> auto FP16!
    assert HfPeftTrlProxyRunner._resolve_cuda_amp_and_dtype(cfg, _FakeTorch(True, False)) == (
        False,
        True,
        "fp16_dtype",
    )
    # Colab L4 / A100: CUDA available, BF16 supported -> BF16!
    assert HfPeftTrlProxyRunner._resolve_cuda_amp_and_dtype(cfg, _FakeTorch(True, True)) == (
        True,
        False,
        "bf16_dtype",
    )
    # CPU fallback -> FP32
    assert HfPeftTrlProxyRunner._resolve_cuda_amp_and_dtype(cfg, _FakeTorch(False, False)) == (
        False,
        False,
        "fp32_dtype",
    )

    class _FakeTensor:
        def __init__(self, dtype: str) -> None:
            self.dtype = dtype

        def to(self, target_dtype: str) -> "_FakeTensor":
            return _FakeTensor(target_dtype)

    class _FakeParam:
        def __init__(self, requires_grad: bool, dtype: str) -> None:
            self.requires_grad = requires_grad
            self.data = _FakeTensor(dtype)

        @property
        def dtype(self) -> str:
            return self.data.dtype

    class _FakeModel:
        def __init__(self) -> None:
            self._params = [_FakeParam(False, "fp16_dtype"), _FakeParam(True, "fp16_dtype")]

        def parameters(self) -> list[_FakeParam]:
            return self._params

    fake_m = _FakeModel()
    upcast_n = HfPeftTrlProxyRunner._upcast_trainable_params_for_fp16(fake_m, _FakeTorch(True, False))
    assert upcast_n == 1
    assert fake_m.parameters()[0].dtype == "fp16_dtype"
    assert fake_m.parameters()[1].dtype == "fp32_dtype"

    # Stratified holdout subsampling keeps every benchmark represented
    pool_tasks = [
        HoldoutBenchmarkTask("humaneval", f"he/{i}", f"he_{i}", "p", "t", "t", 1) for i in range(10)
    ] + [
        HoldoutBenchmarkTask("mbpp", f"mb/{i}", f"mb_{i}", "p", "t", "t", 1) for i in range(20)
    ] + [
        HoldoutBenchmarkTask("mceval_hard", f"mc/{i}", f"mc_{i}", "p", "t", "t", 1) for i in range(5)
    ]
    sub = HfPeftTrlProxyRunner._stratified_subsample_holdouts(pool_tasks, max_eval_tasks=7, seed=42)
    assert len(sub) == 7
    assert {t.benchmark for t in sub} == {"humaneval", "mbpp", "mceval_hard"}


def test_colab_t4_sm75_emulated_bf16_merged_inference_and_rl_prompt_bounding() -> None:
    """Verify real-hardware Colab Tesla T4 (`sm_75`) invariants:
      1. `is_bf16_supported() == True` (PyTorch 2.14 software emulation) on `sm_75` selects `fp16=True`,
         while Ampere+ (`sm_80+`, e.g. L4 `(8, 9)`) selects `bf16=True`.
      2. `_inference_mode_with_merged_adapter` merges unmerged PEFT adapters, enables `use_cache=True`,
         disables gradient checkpointing, and cleanly restores all flags even on exceptions.
      3. `_collect_stop_token_ids` and `_resolve_tokenizer_fim_tokens` handle Qwen2.5-Coder vs fallback vocabs.
      4. `_bound_rl_prompt_scaffold_preview` bounds 100k-char `Workspace Scaffold Files` while preserving
         `### Target Interface` and `### Public Black-Box Tests` verbatim.
    """

    class _CapCuda:
        def __init__(self, cap: tuple[int, int], bf16_ok: bool = True) -> None:
            self._cap = cap
            self._bf16_ok = bf16_ok

        def is_available(self) -> bool:
            return True

        def is_bf16_supported(self) -> bool:
            return self._bf16_ok

        def get_device_capability(self, _idx: int = 0) -> tuple[int, int]:
            return self._cap

    class _CapTorch:
        float16 = "fp16"
        bfloat16 = "bf16"
        float32 = "fp32"

        def __init__(self, cap: tuple[int, int]) -> None:
            self.cuda = _CapCuda(cap, bf16_ok=True)

    cfg = ProxyTrainingConfig()
    # Turing Tesla T4 `(7, 5)` with emulated `is_bf16_supported()=True` -> MUST select native `fp16`!
    assert HfPeftTrlProxyRunner._resolve_cuda_amp_and_dtype(cfg, _CapTorch((7, 5))) == (
        False,
        True,
        "fp16",
    )
    # Ada L4 `(8, 9)` -> native `bf16`!
    assert HfPeftTrlProxyRunner._resolve_cuda_amp_and_dtype(cfg, _CapTorch((8, 9))) == (
        True,
        False,
        "bf16",
    )

    class _DummyCfg:
        use_cache = False

    class _DummyBase:
        def __init__(self) -> None:
            self.merged = False
            self.config = _DummyCfg()

    class _DummyPeftModel:
        def __init__(self) -> None:
            self.training = True
            self.is_gradient_checkpointing = True
            self.config = _DummyCfg()
            self.base_model = _DummyBase()
            self.events: list[str] = []

        def gradient_checkpointing_disable(self) -> None:
            self.is_gradient_checkpointing = False
            self.events.append("gc_disable")

        def gradient_checkpointing_enable(self) -> None:
            self.is_gradient_checkpointing = True
            self.events.append("gc_enable")

        def eval(self) -> None:
            self.training = False
            self.events.append("eval")

        def train(self) -> None:
            self.training = True
            self.events.append("train")

        def merge_adapter(self) -> None:
            self.base_model.merged = True
            self.events.append("merge")

        def unmerge_adapter(self) -> None:
            self.base_model.merged = False
            self.events.append("unmerge")

    dm = _DummyPeftModel()
    with pytest.raises(RuntimeError, match="boom"):
        with HfPeftTrlProxyRunner._inference_mode_with_merged_adapter(dm):
            assert dm.training is False
            assert dm.is_gradient_checkpointing is False
            assert dm.config.use_cache is True
            assert dm.base_model.config.use_cache is True
            assert dm.base_model.merged is True
            raise RuntimeError("boom")

    assert dm.base_model.merged is False
    assert dm.is_gradient_checkpointing is True
    assert dm.training is True
    assert dm.events == ["gc_disable", "eval", "merge", "unmerge", "gc_enable", "train"]

    class _QwenLikeTok:
        eos_token_id = 151643
        unk_token_id = None
        _vocab = {
            "<|endoftext|>": 151643,
            "<|im_end|>": 151645,
            "<|fim_prefix|>": 151659,
            "<|fim_middle|>": 151660,
            "<|fim_suffix|>": 151661,
        }

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return self._vocab.get(tok)

    assert HfPeftTrlProxyRunner._collect_stop_token_ids(_QwenLikeTok()) == [151643, 151645]
    assert HfPeftTrlProxyRunner._resolve_tokenizer_fim_tokens(_QwenLikeTok()) == (
        "<|fim_prefix|>",
        "<|fim_suffix|>",
        "<|fim_middle|>",
    )

    class _FallbackTok:
        eos_token_id = 2
        unk_token_id = 0

        def convert_tokens_to_ids(self, _tok: str) -> int:
            return 0

    assert HfPeftTrlProxyRunner._collect_stop_token_ids(_FallbackTok()) == [2]
    assert HfPeftTrlProxyRunner._resolve_tokenizer_fim_tokens(_FallbackTok()) == (
        "<FIM_PREFIX>",
        "<FIM_SUFFIX>",
        "<FIM_MIDDLE>",
    )

    huge_scaffold = "pub let table : Array[Int] = [1, 2, 3]\n" * 2600  # ~101,400 chars
    conv_prompt = [
        {"role": "system", "content": "Solve cleanly."},
        {
            "role": "user",
            "content": (
                "Implement the target file.\n\n"
                f"### Workspace Scaffold Files\n{huge_scaffold}\n"
                "### Target Interface\npub fn compute_optics(n : Double) -> Double\n\n"
                "### Public Black-Box Tests\ntest { assert_eq(compute_optics(1.0), 1.0) }\n"
            ),
        },
    ]
    bounded = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(conv_prompt, max_prompt_chars=3000)
    user_bounded = bounded[1]["content"]
    assert len(user_bounded) <= 3100
    assert "### Workspace Scaffold Files" in user_bounded
    assert "### Target Interface\npub fn compute_optics(n : Double) -> Double" in user_bounded
    assert "### Public Black-Box Tests\ntest { assert_eq(compute_optics(1.0), 1.0) }" in user_bounded


def test_pr6_val_ppl_chat_template_quantized_guard_exact_token_truncation_and_5way_stages() -> None:
    """Verify PR 6 unit invariants:
      1. `prepare_rl_val_perplexity_pairs` default raw format stays backward-compatible, while
         `use_chat_template=True` formats prompts with `apply_chat_template` and wraps
         `reference_solution` in a ```` ```moonbit ```` fence, bounding oversized scaffolds BEFORE
         chat template wrapping so trailing assistant markers remain intact.
      2. `_inference_mode_with_merged_adapter` skips `merge_adapter()`/`unmerge_adapter()` on
         4-bit/8-bit quantized models while still toggling `eval()`, `use_cache`, and grad ckpt.
      3. `_bound_rl_prompt_scaffold_preview` enforces exact tokenizer budgets on both
         `### Workspace Interface Summary` and `### Workspace Scaffold Files` (str, chat-rendered
         str with trailing assistant tag, and `list[dict]`).
      4. 5-way ablation stage labels (`baseline`, `sft_only`, `plus_cpt`, `plus_sft` / `cpt_plus_sft`,
         `plus_rlvr`) validate cleanly in `evaluate_ablation_progression`.
    """
    import re

    class _ExactTok:
        chat_template = "chatml"

        def __init__(self) -> None:
            self._s2i: dict[str, int] = {}
            self._i2s: dict[int, str] = {}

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
                    tid = len(self._s2i) + 1
                    self._s2i[piece] = tid
                    self._i2s[tid] = piece
                ids.append(tid)
            return ids

        def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
            _ = skip_special_tokens
            return "".join(self._i2s.get(int(i), "") for i in ids)

    tok = _ExactTok()
    huge_summary = " ".join(f"sym_{i}" for i in range(400))
    rl_rows = [
        {
            "id": "rlv_chat_0",
            "assigned_stage": "rl",
            "rl_subsplit": "rl_val",
            "prompt": [
                {"role": "system", "content": "You are a MoonBit 1.0 engineer."},
                {
                    "role": "user",
                    "content": (
                        "Implement the function.\n\n"
                        f"### Workspace Interface Summary\n{huge_summary}\n"
                        "### Target Interface\npub fn fib(n : Int) -> Int\n\n"
                        "### Public Black-Box Tests\ntest { assert_eq(fib(5), 5) }\n"
                    ),
                },
            ],
            "reference_solution": "pub fn fib(n : Int) -> Int {\n  if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }\n}\n",
        }
    ]

    raw_pairs = prepare_rl_val_perplexity_pairs(rl_rows)
    assert "### Assistant:\n" in raw_pairs[0][0]
    assert not raw_pairs[0][1].startswith("```moonbit")

    chat_pairs = prepare_rl_val_perplexity_pairs(
        rl_rows,
        tokenizer=tok,
        use_chat_template=True,
        max_prompt_tokens=140,
    )
    chat_prompt, chat_target = chat_pairs[0]
    assert chat_prompt.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "pub fn fib(n : Int) -> Int" in chat_prompt
    assert chat_target.startswith("```moonbit\npub fn fib")
    assert chat_target.endswith("\n```\n")

    # 2. Quantized model guard skips merge_adapter / unmerge_adapter
    class _QuantPeft:
        def __init__(self, *, flag_4bit: bool = True, quant_cfg: Any = None) -> None:
            self.is_loaded_in_4bit = flag_4bit
            self.training = True
            self.is_gradient_checkpointing = True
            self.config = types.SimpleNamespace(use_cache=False, quantization_config=quant_cfg)
            self.base_model = types.SimpleNamespace(
                merged=False,
                config=types.SimpleNamespace(use_cache=False, quantization_config=quant_cfg),
            )
            self.events: list[str] = []

        def gradient_checkpointing_disable(self) -> None:
            self.is_gradient_checkpointing = False
            self.events.append("gc_disable")

        def gradient_checkpointing_enable(self) -> None:
            self.is_gradient_checkpointing = True
            self.events.append("gc_enable")

        def eval(self) -> None:
            self.training = False
            self.events.append("eval")

        def train(self) -> None:
            self.training = True
            self.events.append("train")

        def merge_adapter(self) -> None:
            raise AssertionError("merge_adapter must NEVER be called on 4-bit quantized models")

        def unmerge_adapter(self) -> None:
            raise AssertionError("unmerge_adapter must NEVER be called on 4-bit quantized models")

    for qm in (_QuantPeft(flag_4bit=True, quant_cfg=None), _QuantPeft(flag_4bit=False, quant_cfg=object())):
        with HfPeftTrlProxyRunner._inference_mode_with_merged_adapter(qm):
            assert qm.training is False
            assert qm.is_gradient_checkpointing is False
            assert qm.config.use_cache is True
        assert qm.training is True
        assert qm.is_gradient_checkpointing is True
        assert qm.config.use_cache is False
        assert qm.events == ["gc_disable", "eval", "gc_enable", "train"]

    # 3. Exact tokenizer truncation on str (with trailing chat suffix) and list[dict]
    rendered_huge = (
        "<|im_start|>user\nImplement.\n\n"
        f"### Workspace Scaffold Files\n{huge_summary}\n"
        "### Target Interface\npub fn keep_me(x : Int) -> Int\n\n"
        f"### Public Black-Box Tests\n{huge_summary}"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    trimmed_rendered = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(
        rendered_huge,
        max_prompt_chars=99999,
        tokenizer=tok,
        max_prompt_tokens=160,
    )
    assert isinstance(trimmed_rendered, str)
    assert len(tok.encode(trimmed_rendered)) <= 160
    assert trimmed_rendered.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "pub fn keep_me(x : Int) -> Int" in trimmed_rendered

    trimmed_conv = HfPeftTrlProxyRunner._bound_rl_prompt_scaffold_preview(
        rl_rows[0]["prompt"],
        max_prompt_chars=99999,
        tokenizer=tok,
        max_prompt_tokens=140,
    )
    assert len(tok.encode(trimmed_conv[1]["content"])) <= 140
    assert "pub fn fib(n : Int) -> Int" in trimmed_conv[1]["content"]

    # 4. 5-way ablation stages (`sft_only` and `cpt_plus_sft` alongside legacy `plus_sft`)
    st_base = StageProxyMetrics("baseline", "m/base", 4.0, 0.10, 0.08, 0.05)
    st_cpt = StageProxyMetrics("plus_cpt", "m/cpt", 2.5, 0.30, 0.25, 0.12)
    st_sft_only = StageProxyMetrics("sft_only", "m/sft_only", 2.4, 0.55, 0.50, 0.30)
    st_cpt_sft = StageProxyMetrics("cpt_plus_sft", "m/cpt_sft", 2.1, 0.65, 0.60, 0.42)
    st_rlvr = StageProxyMetrics("plus_rlvr", "m/rlvr", 2.1, 0.68, 0.63, 0.48, rl_train_reward_mean=0.6)

    v_sft_only = evaluate_ablation_progression([st_base, st_sft_only])
    assert v_sft_only.passed is True
    assert v_sft_only.final_stage == "sft_only"

    v_5way = evaluate_ablation_progression([st_base, st_cpt, st_cpt_sft, st_rlvr])
    assert v_5way.passed is True
    assert [s.stage for s in v_5way.stages] == ["baseline", "plus_cpt", "cpt_plus_sft", "plus_rlvr"]
    md_5way = render_proxy_ablation_markdown(v_5way)
    assert "CPT+SFT" in md_5way


def test_touched_stage6_files_are_utf8_without_bom_and_strict_lf() -> None:
    touched_rel_paths = (
        "src/mbcorpus/toolchain/win_job.py",
        "src/mbcorpus/export/eval_harness.py",
        "src/mbcorpus/export/proxy_eval.py",
        "src/mbcorpus/rl_verifier/reward_server.py",
        "scripts/run_proxy_ablation.py",
        "src/mbcorpus/cli.py",
        "tests/test_stage2_eval_harness.py",
        "tests/test_stage5_rl_verifier.py",
        "tests/test_stage6_proxy_eval.py",
    )
    for rel in touched_rel_paths:
        fpath = WORKTREE_ROOT / rel
        assert fpath.is_file(), f"Expected file {fpath} to exist"
        raw = fpath.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {rel}"
        assert b"\r" not in raw, f"CR/CRLF line ending found in {rel}"
        raw.decode("utf-8", errors="strict")
