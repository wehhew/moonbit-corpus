"""Standalone offline G=8 RLVR difficulty calibration script (`scripts/calibrate_rl_difficulty.py`).

Zero training/PyTorch coupling:
  1. Loads `rl_train` tasks from an RLVR Parquet file or staging directory (never modifies `rl_val`).
  2. Samples `G` completions per task (`--num-samples 8`, `--temperature 0.7`) from any
     OpenAI-compatible HTTP endpoint (e.g. `vllm serve` on Colab L4/A100).
  3. Verifies every sampled completion via `RlvrRewardVerifier` under the zero-privilege
     `{}` Wasm policy (with optional `--mooncakes-cache-dir` / offline bundle support).
  4. Writes `rl_pass_rate_manifest.json` (directly consumable by `--rl-pass-rate-manifest`
     in `proxy_eval.py` / `mbcorpus proxy-eval`) plus `golden_pool (1/8..7/8)` /
     `hard_reserve (0/8)` / `mastered (8/8)` distribution summary.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

import polars as pl

from mbcorpus.io_utils import write_jsonl, write_text_lf_nobom
from mbcorpus.rl_verifier.reward_server import (
    RewardVerifierConfig,
    RlvrRewardVerifier,
    compute_score,
)
from mbcorpus.toolchain.mooncakes_deps import resolve_or_extract_mooncakes_cache


def _load_rl_train_rows(parquet_input: Path) -> list[dict[str, Any]]:
    path = Path(parquet_input).resolve()
    files: list[Path] = []
    if path.is_file():
        files = [path]
    elif path.is_dir():
        rl_sub = path / "rl_verifiable"
        search_root = rl_sub if rl_sub.is_dir() else path
        train_shards = sorted(search_root.glob("train-*.parquet"))
        if train_shards:
            files = train_shards
        else:
            files = sorted(search_root.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No RLVR Parquet files found under {path}")

    rows: list[dict[str, Any]] = []
    for f in files:
        df = pl.read_parquet(f)
        for r in df.to_dicts():
            sub = str(r.get("rl_subsplit") or "rl_train").strip()
            if sub == "rl_train":
                rows.append(r)
    return rows


def _normalize_prompt_messages(raw_prompt: Any) -> list[dict[str, str]]:
    if isinstance(raw_prompt, str):
        return [{"role": "user", "content": raw_prompt}]
    if isinstance(raw_prompt, Sequence):
        msgs: list[dict[str, str]] = []
        for item in raw_prompt:
            if isinstance(item, Mapping):
                msgs.append(
                    {
                        "role": str(item.get("role") or "user"),
                        "content": str(item.get("content") or ""),
                    }
                )
        if msgs:
            return msgs
    raise ValueError(f"Unsupported prompt format: {type(raw_prompt).__name__}")


def sample_openai_chat_completions(
    messages: Sequence[Mapping[str, str]],
    *,
    base_url: str,
    model: str,
    num_samples: int,
    temperature: float,
    max_new_tokens: int,
    api_key: str = "EMPTY",
    timeout_sec: float = 120.0,
    enable_thinking: bool | None = None,
) -> list[str]:
    """Query an OpenAI-compatible `/v1/chat/completions` endpoint for `n = num_samples` completions."""
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        if endpoint.endswith("/v1"):
            endpoint = f"{endpoint}/chat/completions"
        else:
            endpoint = f"{endpoint}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
        "n": int(num_samples),
        "temperature": float(temperature),
        "max_tokens": int(max_new_tokens),
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key or 'EMPTY'}",
    }

    def _send(req_payload: Mapping[str, Any]) -> str:
        body = json.dumps(req_payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return resp.read().decode("utf-8")

    try:
        raw = _send(payload)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        err_text = f"{exc} {err_body}"
        if (
            "chat_template_kwargs" in payload
            and exc.code == 400
            and (
                "chat_template_kwargs" in err_text
                or "Unrecognized request argument" in err_text
                or "Extra inputs are not permitted" in err_text
            )
        ):
            fallback_payload = dict(payload)
            fallback_payload.pop("chat_template_kwargs", None)
            raw = _send(fallback_payload)
        else:
            raise
    data = json.loads(raw)
    choices = data.get("choices") or []
    completions: list[str] = []
    for ch in choices:
        if isinstance(ch, Mapping):
            msg = ch.get("message")
            if isinstance(msg, Mapping) and msg.get("content") is not None:
                completions.append(str(msg["content"]))
            elif ch.get("text") is not None:
                completions.append(str(ch["text"]))
    return completions


def classify_pass_rate_bucket(
    pass_rate: float,
    *,
    min_golden: float = 0.125,
    max_golden: float = 0.875,
) -> str:
    if pass_rate <= 0.0 + 1e-12:
        return "hard_reserve"
    if pass_rate >= 1.0 - 1e-12:
        return "mastered"
    if min_golden - 1e-12 <= pass_rate <= max_golden + 1e-12:
        return "golden_pool"
    return "hard_reserve" if pass_rate < min_golden else "mastered"


def calibrate_rl_difficulty(
    rows: Sequence[Mapping[str, Any]],
    *,
    sample_fn: Callable[[list[dict[str, str]], int], list[str]],
    score_fn: Callable[[str, str, Mapping[str, Any] | str], float],
    num_samples: int = 8,
    min_golden_pass_rate: float = 0.125,
    max_golden_pass_rate: float = 0.875,
    concurrency: int = 4,
    output_manifest_path: Path | None = None,
    details_jsonl_path: Path | None = None,
    model_label: str = "",
) -> dict[str, Any]:
    """Run G-sample calibration across `rows` and optionally write manifest + details JSONL."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    def _calibrate_one(idx: int, row: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(row.get("id") or row.get("task_id") or f"rl_{idx}")
        data_source = str(row.get("data_source") or "moonbit_corpus_rlvr")
        msgs = _normalize_prompt_messages(row.get("prompt"))
        rm = row.get("reward_model")
        if isinstance(rm, str):
            rm = json.loads(rm)
        gt = rm.get("ground_truth") if isinstance(rm, Mapping) else {}
        if not isinstance(gt, Mapping) or not gt:
            gt = {
                "task_id": tid,
                "target_file": str(row.get("target_file") or "impl.mbt"),
                "expected_test_count": int(row.get("expected_test_count") or 1),
                "public_tests": str(row.get("public_tests") or ""),
                "hidden_tests": str(row.get("hidden_tests") or ""),
                "scaffold_files": row.get("scaffold_files") or {},
            }

        completions = list(sample_fn(msgs, num_samples))
        rewards: list[float] = []
        for comp in completions[:num_samples]:
            sc = float(score_fn(data_source, comp, gt))
            rewards.append(sc)
        while len(rewards) < num_samples:
            rewards.append(0.0)

        passes = sum(1 for r in rewards if r >= 0.999)
        pass_rate = passes / float(num_samples)
        bucket = classify_pass_rate_bucket(
            pass_rate,
            min_golden=min_golden_pass_rate,
            max_golden=max_golden_pass_rate,
        )
        return {
            "id": tid,
            "data_source": data_source,
            "num_samples": num_samples,
            "passes": passes,
            "pass_rate": round(pass_rate, 6),
            "bucket": bucket,
            "rewards": rewards,
        }

    results: list[dict[str, Any] | None] = [None] * len(rows)
    workers = max(1, int(concurrency))
    if workers == 1 or len(rows) <= 1:
        for idx, row in enumerate(rows):
            results[idx] = _calibrate_one(idx, row)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_calibrate_one, idx, row): idx for idx, row in enumerate(rows)}
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                results[idx] = fut.result()

    detail_rows = [r for r in results if r is not None]
    pass_rates = {r["id"]: r["pass_rate"] for r in detail_rows}
    golden_cnt = sum(1 for r in detail_rows if r["bucket"] == "golden_pool")
    hard_cnt = sum(1 for r in detail_rows if r["bucket"] == "hard_reserve")
    mastered_cnt = sum(1 for r in detail_rows if r["bucket"] == "mastered")

    manifest_payload: dict[str, Any] = {
        "meta": {
            "model": model_label,
            "num_samples": num_samples,
            "min_golden_pass_rate": min_golden_pass_rate,
            "max_golden_pass_rate": max_golden_pass_rate,
        },
        "summary": {
            "total_tasks": len(detail_rows),
            "golden_pool": golden_cnt,
            "hard_reserve": hard_cnt,
            "mastered": mastered_cnt,
            "golden_pool_pct": round((golden_cnt / len(detail_rows) * 100.0), 2) if detail_rows else 0.0,
            "hard_reserve_pct": round((hard_cnt / len(detail_rows) * 100.0), 2) if detail_rows else 0.0,
            "mastered_pct": round((mastered_cnt / len(detail_rows) * 100.0), 2) if detail_rows else 0.0,
        },
        "pass_rates": pass_rates,
    }

    if output_manifest_path is not None:
        out_p = Path(output_manifest_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        write_text_lf_nobom(out_p, json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n")

    if details_jsonl_path is not None:
        det_p = Path(details_jsonl_path).resolve()
        det_p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(det_p, detail_rows)

    return manifest_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline G=8 RLVR difficulty calibration against an OpenAI-compatible vLLM endpoint."
    )
    parser.add_argument(
        "--rl-parquet",
        required=True,
        help="Path to rl_train Parquet file or staging directory containing rl_verifiable/train-*.parquet",
    )
    parser.add_argument(
        "--output-manifest",
        required=True,
        help="Output path for rl_pass_rate_manifest.json",
    )
    parser.add_argument(
        "--details-jsonl",
        default=None,
        help="Optional output path for per-task calibration details JSONL",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible server base URL")
    parser.add_argument("--model", required=True, help="Served model name for /v1/chat/completions")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"), help="Optional API key")
    parser.add_argument("--num-samples", type=int, default=8, help="Rollout sample count G per task (default: 8)")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max completion tokens per sample")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent tasks to sample and verify")
    parser.add_argument("--timeout-sec", type=float, default=120.0, help="HTTP request timeout per task")
    parser.add_argument("--sandbox-pool-size", type=int, default=4, help="Parallel MoonBit Wasm verifier workers")
    parser.add_argument(
        "--mooncakes-cache-dir",
        default=None,
        help="Optional offline read-only .mooncakes cache dir or offline_mooncakes_bundle.tar.gz",
    )
    parser.add_argument("--min-golden-pass-rate", type=float, default=0.125, help="Lower bound for golden pool (1/8)")
    parser.add_argument("--max-golden-pass-rate", type=float, default=0.875, help="Upper bound for golden pool (7/8)")
    parser.add_argument("--max-tasks", type=int, default=None, help="Optional cap on tasks to calibrate")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly set chat_template_kwargs.enable_thinking (omit by default for backward compatibility)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    rl_input = Path(args.rl_parquet).resolve()
    out_manifest = Path(args.output_manifest).resolve()
    rows = _load_rl_train_rows(rl_input)
    if args.max_tasks is not None and args.max_tasks > 0:
        rows = rows[: int(args.max_tasks)]

    staging_hint = rl_input.parent if rl_input.is_file() else rl_input
    mc_dir, mc_allowed = resolve_or_extract_mooncakes_cache(
        Path(args.mooncakes_cache_dir) if args.mooncakes_cache_dir else None,
        staging_or_parquet_dir=staging_hint,
        extract_root=out_manifest.parent / "_offline_mooncakes_cache",
    )
    verifier_cfg = RewardVerifierConfig.from_yaml(
        pool_size=max(1, int(args.sandbox_pool_size)),
        mooncakes_cache_dir=mc_dir,
        allowed_external_deps=mc_allowed,
    )
    with RlvrRewardVerifier(config=verifier_cfg) as verifier:

        def _sample(messages: list[dict[str, str]], n: int) -> list[str]:
            return sample_openai_chat_completions(
                messages,
                base_url=args.base_url,
                model=args.model,
                num_samples=n,
                temperature=args.temperature,
                max_new_tokens=args.max_new_tokens,
                api_key=args.api_key,
                timeout_sec=args.timeout_sec,
                enable_thinking=args.enable_thinking,
            )

        def _score(data_source: str, completion: str, gt: Mapping[str, Any] | str) -> float:
            return compute_score(
                data_source=data_source,
                solution_str=completion,
                ground_truth=gt,
                verifier=verifier,
            )

        manifest = calibrate_rl_difficulty(
            rows,
            sample_fn=_sample,
            score_fn=_score,
            num_samples=args.num_samples,
            min_golden_pass_rate=args.min_golden_pass_rate,
            max_golden_pass_rate=args.max_golden_pass_rate,
            concurrency=args.concurrency,
            output_manifest_path=out_manifest,
            details_jsonl_path=Path(args.details_jsonl) if args.details_jsonl else None,
            model_label=args.model,
        )
    print(json.dumps(manifest["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
