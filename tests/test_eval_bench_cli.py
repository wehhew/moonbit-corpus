"""Unit and integration tests for `mbcorpus eval-bench`, HTTP routing, multi-sample pass@k, and paired McNemar."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest
from scipy.stats import binomtest

from mbcorpus.cli import main as cli_main
from mbcorpus.export.eval_harness import (
    HoldoutBenchmarkTask,
    OllamaEvalClient,
    OpenAICompatibleEvalClient,
    adapt_benchmark_tests_to_1_0,
    build_holdout_raw_prompt,
    evaluate_model_with_repair,
    paired_mcnemar_from_jsonl,
    paired_mcnemar_test,
    parse_reasoning_budget,
    resolve_use_chat_template,
    run_eval_bench,
)
from mbcorpus.io_utils import write_jsonl
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

WORKTREE_ROOT = Path(__file__).resolve().parents[1]

ADD_PROMPT = (
    "/// Return the sum of a and b.\n"
    "fn add_nums(a: Int, b: Int) -> Int {"
)
ADD_TESTS = (
    "test {\n"
    "  assert_eq!(add_nums(1, 2), 3)\n"
    "  assert_eq!(add_nums(-5, 5), 0)\n"
    "}\n"
)


@pytest.fixture(scope="module")
def eval_bench_pool(tmp_path_factory: pytest.TempPathFactory) -> tuple[SafeSyntaxMigrator, SnippetSandboxPool]:
    bridge = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    bridge.ensure_built()
    migrator = SafeSyntaxMigrator(bridge=bridge)
    pool = SnippetSandboxPool(
        pool_dir=tmp_path_factory.mktemp("eval_bench_cli_pool"),
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=15.0,
    )
    return migrator, pool


def test_reasoning_budget_and_chat_template_resolution() -> None:
    assert parse_reasoning_budget(None) == (False, None)
    assert parse_reasoning_budget("") == (False, None)
    assert parse_reasoning_budget("0") == (False, 0)
    assert parse_reasoning_budget("off") == (False, 0)
    assert parse_reasoning_budget("2048") == (True, 2048)
    assert parse_reasoning_budget(4096) == (True, 4096)
    assert parse_reasoning_budget("high") == (True, "high")
    with pytest.raises(ValueError):
        parse_reasoning_budget("invalid_budget")

    assert resolve_use_chat_template("auto", provider="openai") is True
    assert resolve_use_chat_template("auto", provider="ollama") is True
    assert resolve_use_chat_template("auto", provider="jsonl") is False
    assert resolve_use_chat_template("false", provider="openai") is False
    assert resolve_use_chat_template("true", provider="jsonl") is True


def test_openai_client_routes_chat_vs_raw_completions() -> None:
    seen_requests: list[tuple[str, dict[str, Any], str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body, request.headers.get("Authorization", "")))
        if str(request.url).endswith("/v1/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "```moonbit\nfn add_nums(a: Int, b: Int) -> Int { a + b }\n```"}}]},
            )
        if str(request.url).endswith("/v1/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"text": "  a + b\n}"}]},
            )
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(_handler)
    client = OpenAICompatibleEvalClient(
        model="gpt-test",
        base_url="https://mock.local/v1",
        api_key="sk-secret-do-not-leak",
        reasoning_budget=2048,
        transport=transport,
    )
    try:
        assert client.endpoint_url(use_chat_template=True) == "https://mock.local/v1/chat/completions"
        assert client.endpoint_url(use_chat_template=False) == "https://mock.local/v1/completions"

        out_chat = client.generate_chat(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=256,
            temperature=0.2,
            seed=7,
        )
        assert "a + b" in out_chat

        out_raw = client.generate_raw(
            ADD_PROMPT,
            max_new_tokens=128,
            temperature=0.0,
            seed=7,
        )
        assert out_raw == "  a + b\n}"
    finally:
        client.close()

    assert len(seen_requests) == 2
    chat_url, chat_body, chat_auth = seen_requests[0]
    raw_url, raw_body, raw_auth = seen_requests[1]
    assert chat_url == "https://mock.local/v1/chat/completions"
    assert chat_body["reasoning"] == {"max_tokens": 2048}
    assert chat_body["max_tokens"] == 256
    assert chat_auth == "Bearer sk-secret-do-not-leak"

    assert raw_url == "https://mock.local/v1/completions"
    assert raw_body["prompt"] == ADD_PROMPT
    assert "messages" not in raw_body
    assert raw_auth == "Bearer sk-secret-do-not-leak"


def test_ollama_client_routes_chat_vs_raw_generate_with_raw_true() -> None:
    seen_requests: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body))
        if str(request.url).endswith("/api/chat"):
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": "  a + b\n}"}},
            )
        if str(request.url).endswith("/api/generate"):
            return httpx.Response(
                200,
                json={"response": "  a + b\n}"},
            )
        return httpx.Response(404, text="not found")

    transport = httpx.MockTransport(_handler)
    client = OllamaEvalClient(
        model="moonbit-qwen:q4",
        base_url="http://127.0.0.1:11434",
        reasoning_budget="0",
        transport=transport,
    )
    try:
        assert client.endpoint_url(use_chat_template=True) == "http://127.0.0.1:11434/api/chat"
        assert client.endpoint_url(use_chat_template=False) == "http://127.0.0.1:11434/api/generate"

        out_chat = client.generate_chat(
            [{"role": "user", "content": "hi"}],
            max_new_tokens=512,
            temperature=0.0,
        )
        assert out_chat == "  a + b\n}"

        out_raw = client.generate_raw(
            ADD_PROMPT,
            max_new_tokens=512,
            temperature=0.0,
        )
        assert out_raw == "  a + b\n}"
    finally:
        client.close()

    assert seen_requests[0][0] == "http://127.0.0.1:11434/api/chat"
    assert seen_requests[0][1]["stream"] is False
    assert seen_requests[0][1]["think"] is False

    assert seen_requests[1][0] == "http://127.0.0.1:11434/api/generate"
    assert seen_requests[1][1]["raw"] is True
    assert seen_requests[1][1]["prompt"] == ADD_PROMPT
    assert seen_requests[1][1]["options"]["num_predict"] == 512
    assert seen_requests[1][1]["think"] is False


def test_raw_fallback_chat_prompt_matches_proxy_eval_format() -> None:
    task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HE_0",
        raw_prompt=ADD_PROMPT,
        raw_tests=ADD_TESTS,
        adapted_1_0_tests=ADD_TESTS,
        expected_test_count=1,
    )
    assert build_holdout_raw_prompt(task, raw_prompt_style="completion") == ADD_PROMPT
    fb = build_holdout_raw_prompt(task, raw_prompt_style="fallback_chat")
    assert fb.startswith("### System:\n")
    assert "\n\n### User:\n" in fb
    assert fb.endswith("\n\n### Assistant:\n")


def test_paired_mcnemar_exact_values_and_per_benchmark(tmp_path: Path) -> None:
    # Construct 14 paired tasks: n11=3, n10=1, n01=9, n00=1 -> discordant=10, exact p = binomtest(1, 10, 0.5)
    outcomes_a: dict[str, bool] = {}
    outcomes_b: dict[str, bool] = {}
    # 3 both pass (humaneval)
    for i in range(3):
        outcomes_a[f"humaneval/{i}"] = True
        outcomes_b[f"humaneval/{i}"] = True
    # 1 A-only regression (mbpp)
    outcomes_a["mbpp/0"] = True
    outcomes_b["mbpp/0"] = False
    # 9 B-only improvements (mceval_hard)
    for i in range(9):
        outcomes_a[f"mceval_hard/{i}"] = False
        outcomes_b[f"mceval_hard/{i}"] = True
    # 1 both fail (mceval_hard)
    outcomes_a["mceval_hard/9"] = False
    outcomes_b["mceval_hard/9"] = False

    res = paired_mcnemar_test(outcomes_a, outcomes_b, label_a="sft", label_b="rlvr")
    expected_p = float(binomtest(1, 10, p=0.5, alternative="two-sided").pvalue)
    assert res.overall.total_paired_tasks == 14
    assert res.overall.n11_both_pass == 3
    assert res.overall.n10_a_only == 1
    assert res.overall.n01_b_only == 9
    assert res.overall.n00_both_fail == 1
    assert res.overall.net_gain_tasks == 8
    assert res.overall.exact_p_value == pytest.approx(expected_p, abs=1e-12)
    assert res.overall.significant_0_05 is True
    assert res.overall.significant_0_01 is False

    # Per-benchmark breakdown: mceval_hard has n01=9, n10=0 -> exact p = 2 * 0.5^9 = 1/256
    mc = res.by_benchmark["mceval_hard"]
    assert mc.total_paired_tasks == 10
    assert mc.n01_b_only == 9
    assert mc.n10_a_only == 0
    assert mc.exact_p_value == pytest.approx(2 * (0.5**9), abs=1e-12)
    assert mc.significant_0_01 is True

    # Identical outcomes -> discordant=0 -> exact_p_value == 1.0
    tie = paired_mcnemar_test(outcomes_a, outcomes_a)
    assert tie.overall.discordant_pairs == 0
    assert tie.overall.exact_p_value == 1.0
    assert tie.overall.significant_0_05 is False

    # Round-trip via JSONL files
    p_a = tmp_path / "a.jsonl"
    p_b = tmp_path / "b.jsonl"
    write_jsonl(
        p_a,
        [{"task_id": tid, "passed": ok} for tid, ok in sorted(outcomes_a.items())],
    )
    write_jsonl(
        p_b,
        [{"task_id": tid, "passed": ok} for tid, ok in sorted(outcomes_b.items())],
    )
    res_jsonl = paired_mcnemar_from_jsonl(p_a, p_b)
    assert res_jsonl.overall.exact_p_value == pytest.approx(expected_p, abs=1e-12)
    assert res_jsonl.by_benchmark["mceval_hard"].n01_b_only == 9


def test_multisample_repair_and_eval_bench_cli_end_to_end(
    tmp_path: Path,
    eval_bench_pool: tuple[SafeSyntaxMigrator, SnippetSandboxPool],
    capsys: pytest.CaptureFixture[str],
) -> None:
    migrator, pool = eval_bench_pool
    pq_path = tmp_path / "tiny_humaneval.parquet"
    pl.DataFrame(
        {
            "task_id": [0, 1],
            "original_humaneval_id": ["HE_add_0", "HE_add_1"],
            "prompt": [ADD_PROMPT, ADD_PROMPT.replace("add_nums", "add_two")],
            "tests": [ADD_TESTS, ADD_TESTS.replace("add_nums", "add_two")],
        }
    ).write_parquet(pq_path)

    task0 = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HE_add_0",
        raw_prompt=ADD_PROMPT,
        raw_tests=ADD_TESTS,
        adapted_1_0_tests=adapt_benchmark_tests_to_1_0(ADD_TESTS, migrator),
        expected_test_count=1,
    )

    # 1. Live multi-sample via raw endpoint (Ollama mock) with num_samples=5, temperature=0.2
    call_counter = {"n": 0}

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert str(request.url).endswith("/api/generate")
        assert body["raw"] is True
        idx = call_counter["n"]
        call_counter["n"] += 1
        # 2 correct out of 5 -> unbiased pass@1 == 0.4, pass@2 == 0.7
        if idx in (0, 3):
            return httpx.Response(200, json={"response": "  a + b\n}"})
        return httpx.Response(200, json={"response": "  a - b\n}"})

    ollama_client = OllamaEvalClient(
        model="moonbit-test:q4",
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(_ollama_handler),
    )
    out_live = tmp_path / "live_eval"
    try:
        live_res = run_eval_bench(
            [task0],
            pool,
            provider="ollama",
            model="moonbit-test:q4",
            max_turns=1,
            max_new_tokens=256,
            use_chat_template="false",
            num_samples=5,
            temperature=0.2,
            ks=(1, 2),
            seed=42,
            output_dir=out_live,
            client=ollama_client,
        )
    finally:
        ollama_client.close()

    assert live_res.report.pass_at_1 == pytest.approx(0.4, abs=1e-12)
    assert live_res.report.pass_at_k[2] == pytest.approx(0.7, abs=1e-12)
    proto = live_res.protocol.to_dict()
    for required_key in (
        "model",
        "max_new_tokens",
        "max_turns",
        "num_samples",
        "temperature",
        "chat_template",
        "thinking_enabled",
    ):
        assert required_key in proto
    assert proto["chat_template"] is False
    assert proto["num_samples"] == 5
    assert proto["temperature"] == 0.2
    assert proto["endpoint"].endswith("/api/generate")

    # Verify JSON & Markdown artifacts written cleanly with UTF-8 no BOM & LF
    json_bytes = (out_live / "eval_report.json").read_bytes()
    md_bytes = (out_live / "eval_report.md").read_bytes()
    assert not json_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in json_bytes
    assert b"\r\n" not in md_bytes
    md_text = md_bytes.decode("utf-8")
    for required_key in (
        "model",
        "max_new_tokens",
        "max_turns",
        "num_samples",
        "temperature",
        "chat_template",
        "thinking_enabled",
    ):
        assert f"`{required_key}`" in md_text

    # 2. CLI `mbcorpus eval-bench` offline multi-sample `completions` JSONL + `--compare-baseline`
    baseline_jsonl = tmp_path / "baseline_preds.jsonl"
    cand_jsonl = tmp_path / "cand_preds.jsonl"
    write_jsonl(
        baseline_jsonl,
        [
            {"task_id": "humaneval/0", "prediction": "  a - b\n}"},
            {"task_id": "humaneval/1", "prediction": "  a - b\n}"},
        ],
    )
    write_jsonl(
        cand_jsonl,
        [
            {"task_id": "humaneval/0", "completions": ["  a + b\n}", "  a + b\n}", "  a - b\n}"]},
            {"task_id": "humaneval/1", "completions": ["  a + b\n}", "  a + b\n}", "  a + b\n}"]},
        ],
    )

    cli_out = tmp_path / "cli_out"
    rc = cli_main(
        [
            "eval-bench",
            "--predictions-jsonl",
            str(cand_jsonl),
            "--model",
            "candidate-multisample",
            "--parquet",
            f"humaneval={pq_path}",
            "--ks",
            "1,2",
            "--temperature",
            "0.2",
            "--compare-baseline",
            str(baseline_jsonl),
            "--pool-dir",
            str(pool.pool_dir),
            "--pool-size",
            "1",
            "--output-dir",
            str(cli_out),
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["protocol"]["num_samples"] == 3
    assert stdout_payload["protocol"]["model"] == "candidate-multisample"
    assert stdout_payload["metrics"]["pass_at_1"] == pytest.approx((2 / 3 + 1.0) / 2, abs=1e-12)
    assert stdout_payload["mcnemar"]["overall"]["n01_b_only"] == 2
    assert stdout_payload["mcnemar"]["overall"]["n10_a_only"] == 0
    assert (cli_out / "eval_report.json").is_file()
    assert (cli_out / "eval_report.md").is_file()
    assert "Paired Exact McNemar Test" in (cli_out / "eval_report.md").read_text(encoding="utf-8")

    # 3. CLI standalone `--compare-a` + `--compare-b` mode (reusing precomputed predictions.jsonl!)
    mcnemar_out = tmp_path / "mcnemar_cli"
    rc_mc = cli_main(
        [
            "eval-bench",
            "--compare-a",
            str(baseline_jsonl),
            "--compare-b",
            str(cli_out / "predictions.jsonl"),
            "--parquet",
            f"humaneval={pq_path}",
            "--pool-dir",
            str(pool.pool_dir),
            "--pool-size",
            "1",
            "--output-dir",
            str(mcnemar_out),
        ]
    )
    assert rc_mc == 0
    mc_payload = json.loads(capsys.readouterr().out)
    assert mc_payload["overall"]["n01_b_only"] == 2
    assert (mcnemar_out / "mcnemar_report.json").is_file()
    assert (mcnemar_out / "mcnemar_report.md").is_file()

    # 4. Guardrail: static predictions.jsonl rejects --max-turns > 1
    with pytest.raises(ValueError, match="--max-turns > 1"):
        run_eval_bench(
            [task0],
            pool,
            predictions_jsonl=cand_jsonl,
            max_turns=3,
        )

    # 5. Unclosed <think> on Turn 1 triggers Turn 2 repair cleanly
    class _UnclosedThinkRepairClient:
        def __init__(self) -> None:
            self.turn = 0

        def endpoint_url(self, *, use_chat_template: bool) -> str:
            return "mock://think"

        def generate_chat(self, messages, *, max_new_tokens: int, temperature: float, seed=None) -> str:
            self.turn += 1
            if self.turn == 1:
                return "<think>still thinking when max_new_tokens hit..."
            return "```moonbit\nfn add_nums(a: Int, b: Int) -> Int {\n  a + b\n}\n```"

        def generate_raw(self, prompt: str, *, max_new_tokens: int, temperature: float, seed=None) -> str:
            raise AssertionError("Expected chat mode")

        def close(self) -> None:
            pass

    rep_think = evaluate_model_with_repair(
        [task0],
        _UnclosedThinkRepairClient(),
        pool,
        max_turns=3,
        use_chat_template=True,
    )
    assert rep_think.pass_at_1 == 1.0
    assert rep_think.task_reports[0].samples[0].turns_used == 2
    assert rep_think.task_reports[0].samples[0].turn1_compile_passed is False
    assert rep_think.task_reports[0].samples[0].repaired_compile_passed is True
