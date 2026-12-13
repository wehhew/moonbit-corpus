"""Offline unit tests for v2.0 P5: Two-stage WSD CPT annealing, resume safety, and docs decontam."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from mbcorpus.cli import build_parser as build_cli_parser
from mbcorpus.export import proxy_eval as proxy_eval_mod
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask
from mbcorpus.export.proxy_eval import (
    HfPeftTrlProxyRunner,
    LoadedStagingSplits,
    ProxyTrainingConfig,
    StageProxyMetrics,
    estimate_cpt_anneal_epochs,
    load_staging_corpus_splits,
    resolve_cpt_main_scheduler,
    select_cpt_annealing_rows,
)


def _load_script_module(script_rel: str, mod_name: str) -> Any:
    script_path = Path(__file__).resolve().parents[1] / script_rel
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_offline_cpt_mock_stack(
    monkeypatch: pytest.MonkeyPatch,
    events: dict[str, Any],
) -> None:
    """Install a lightweight CPU-only mock ML stack recording all CPT/SFT Trainer runs."""

    class _FakeTokenizer:
        eos_token = "<|endoftext|>"
        eos_token_id = 151643
        pad_token = "<|endoftext|>"
        pad_token_id = 151643
        padding_side = "right"
        chat_template = None

        def get_vocab(self) -> dict[str, int]:
            return {"<|endoftext|>": 151643}

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return 151643 if tok == "<|endoftext|>" else None

        def __call__(self, texts: Any, **kwargs: Any) -> dict[str, Any]:
            _ = kwargs
            if isinstance(texts, str):
                ids = [10, 11, 12, 13]
                return {"input_ids": ids, "attention_mask": [1] * len(ids)}
            id_list = [[10, 11, 12, 13] for _ in texts]
            return {"input_ids": id_list, "attention_mask": [[1] * 4 for _ in texts]}

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return [10 + (i % 50) for i in range(max(4, min(64, len(text) // 4)))]

    class _FakeModel:
        def __init__(self, name: str = "base", *, is_peft: bool = False) -> None:
            self.name = name
            self.is_peft = is_peft
            self.config = SimpleNamespace(use_cache=True)
            self.generation_config = SimpleNamespace(eos_token_id=151643)

        def save_pretrained(self, out_dir: str) -> None:
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text(
                json.dumps({"base_model_name_or_path": self.name}),
                encoding="utf-8",
            )
            events.setdefault("saved_adapters", []).append((str(p.name), self.name))

        def parameters(self) -> list[Any]:
            return []

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: Any, ckpt_dir: str, is_trainable: bool = False) -> _FakeModel:
            _ = base
            events.setdefault("peft_from_pretrained", []).append(
                (Path(ckpt_dir).name, bool(is_trainable))
            )
            return _FakeModel(f"peft:{Path(ckpt_dir).name}", is_peft=True)

    class _FakeTrainingArguments:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = dict(kwargs)
            for k, v in kwargs.items():
                setattr(self, k, v)

    class _FakeTrainer:
        def __init__(
            self,
            *,
            model: Any,
            args: Any,
            train_dataset: Any,
            data_collator: Any = None,
        ) -> None:
            self.model = model
            self.args = args
            self.train_dataset = train_dataset
            self.data_collator = data_collator
            self.state = SimpleNamespace(log_history=[])

        def train(self, resume_from_checkpoint: Any = None) -> None:
            events.setdefault("trainer_runs", []).append(
                {
                    "output_dir_name": Path(self.args.output_dir).name,
                    "max_steps": self.args.max_steps,
                    "learning_rate": self.args.learning_rate,
                    "lr_scheduler_type": self.args.lr_scheduler_type,
                    "warmup_steps": self.args.warmup_steps,
                    "model_obj_id": id(self.model),
                    "model_name": getattr(self.model, "name", ""),
                    "dataset_len": len(self.train_dataset),
                    "resume_from_checkpoint": resume_from_checkpoint,
                }
            )

    class _FakeDataset(list):
        @classmethod
        def from_list(cls, rows: list[dict[str, Any]]) -> _FakeDataset:
            return cls(rows)

        @classmethod
        def from_dict(cls, d: dict[str, list[Any]]) -> _FakeDataset:
            keys = list(d.keys())
            n = len(d[keys[0]]) if keys else 0
            return cls([{k: d[k][i] for k in keys} for i in range(n)])

        def map(self, fn: Any, batched: bool = True, remove_columns: Any = None) -> _FakeDataset:
            _ = (batched, remove_columns)
            if not self:
                return _FakeDataset()
            col_dict = {k: [row[k] for row in self] for k in self[0].keys()}
            out = fn(col_dict)
            return _FakeDataset.from_dict(out)

    fake_torch = SimpleNamespace(
        float16="fp16",
        bfloat16="bf16",
        float32="fp32",
        cuda=SimpleNamespace(
            is_available=lambda: False,
            is_bf16_supported=lambda: False,
            empty_cache=lambda: None,
        ),
    )
    fake_transformers = SimpleNamespace(
        set_seed=lambda s: None,
        trainer_utils=SimpleNamespace(get_last_checkpoint=lambda d: None),
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTokenizer()),
        AutoModelForCausalLM=SimpleNamespace(
            from_pretrained=lambda *a, **kw: _FakeModel(str(a[0]) if a else "base")
        ),
        TrainingArguments=_FakeTrainingArguments,
        Trainer=_FakeTrainer,
        DataCollatorForSeq2Seq=lambda **kw: SimpleNamespace(**kw),
    )
    fake_peft = SimpleNamespace(
        LoraConfig=lambda **kw: SimpleNamespace(**kw),
        get_peft_model=lambda base, cfg: _FakeModel(f"lora:{base.name}", is_peft=True),
        PeftModel=_FakePeftModel,
    )
    fake_datasets = SimpleNamespace(Dataset=_FakeDataset)

    monkeypatch.setattr(
        proxy_eval_mod,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {
            "torch": fake_torch,
            "transformers": fake_transformers,
            "peft": fake_peft,
            "datasets": fake_datasets,
        },
    )
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "compute_conditional_val_ppl",
        lambda self, model, tok, pairs: 3.0,
    )

    def _fake_eval(
        self: Any,
        *,
        stage: str,
        checkpoint_id: str,
        val_ppl: float,
        out_root: Path,
        **kwargs: Any,
    ) -> StageProxyMetrics:
        _ = kwargs
        sc = {
            "baseline": (0.10, 0.10, 0.05, 8.0),
            "plus_cpt": (0.45, 0.42, 0.25, 4.0),
            "plus_sft": (0.65, 0.60, 0.40, 3.0),
        }[stage]
        m = StageProxyMetrics(
            stage=stage,  # type: ignore[arg-type]
            checkpoint_id=checkpoint_id,
            val_ppl=sc[3],
            compile_at_1=sc[0],
            strict_compile_at_1=sc[1],
            pass_at_1=sc[2],
            pass_at_k={1: sc[2]},
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": sc[2]}},
        )
        self._save_stage_metrics(out_root, m, num_tasks=1)
        return m

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_eval_stage_with_fast_backend", _fake_eval)


def _dummy_splits() -> LoadedStagingSplits:
    return LoadedStagingSplits(
        cpt_rows=[
            {
                "text": "pub fn t1_a() -> Int { 1 }\n",
                "fim_spans": [],
                "quality_tier": "tier1_verified",
                "repo_cluster_id": "c1",
            },
            {
                "text": "pub fn t2_b() -> Int { 2 }\n",
                "fim_spans": [],
                "quality_tier": "tier2_parsed",
                "repo_cluster_id": "c2",
            },
        ],
        cpt_docs_rows=(
            {
                "text": "# MoonBit 1.0 Docs\nUniqueDocsDecontamSentinel42\n",
                "fim_spans": [],
                "quality_tier": "tier1_verified",
                "repo_cluster_id": "c_docs",
            },
        ),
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
                "repo_cluster_id": "r_val",
            }
        ],
    )


def _dummy_task() -> HoldoutBenchmarkTask:
    return HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="HumanEval/0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }\n",
        adapted_1_0_tests="test { assert_eq(f(), 1) }\n",
        expected_test_count=1,
    )


# ---------------------------------------------------------------------------
# 1. select_cpt_annealing_rows & load_staging_corpus_splits preserves cpt_docs_rows
# ---------------------------------------------------------------------------


def test_select_cpt_annealing_rows_filtering_docs_toggle_and_fail_closed(tmp_path: Path) -> None:
    splits = _dummy_splits()

    only_t1 = select_cpt_annealing_rows(
        splits.cpt_rows,
        target_tier="tier1_verified",
        cpt_docs_rows=splits.cpt_docs_rows,
        include_docs=False,
    )
    assert len(only_t1) == 1
    assert "t1_a" in only_t1[0]["text"]

    with_docs = select_cpt_annealing_rows(
        splits.cpt_rows,
        target_tier="tier1_verified",
        cpt_docs_rows=splits.cpt_docs_rows,
        include_docs=True,
    )
    assert len(with_docs) == 2
    assert any("UniqueDocsDecontamSentinel42" in r["text"] for r in with_docs)

    with pytest.raises(ValueError, match="selected 0 rows"):
        select_cpt_annealing_rows(
            splits.cpt_rows,
            target_tier="tier_nonexistent",
            cpt_docs_rows=splits.cpt_docs_rows,
            include_docs=False,
        )

    # Verify load_staging_corpus_splits retains cpt_docs_rows
    staging = tmp_path / "staging"
    for name, rows in (
        ("cpt_permissive", splits.cpt_rows),
        ("cpt_docs_cc_by_sa", list(splits.cpt_docs_rows)),
        ("sft_permissive", splits.sft_rows),
        (
            "rl_verifiable",
            [{**splits.rl_val_rows[0], "rl_subsplit": "rl_val"}],
        ),
    ):
        d = staging / name
        d.mkdir(parents=True, exist_ok=True)
        fname = "validation-00000-of-00001.parquet" if name == "rl_verifiable" else "train-00000-of-00001.parquet"
        pl.DataFrame(rows).write_parquet(d / fname)

    loaded = load_staging_corpus_splits(staging)
    assert len(loaded.cpt_docs_rows) == 1
    assert "UniqueDocsDecontamSentinel42" in loaded.cpt_docs_rows[0]["text"]


# ---------------------------------------------------------------------------
# 2. cpt_anneal_steps == 0 preserves legacy single-stage CPT & cosine scheduler
# ---------------------------------------------------------------------------


def test_single_stage_cpt_unchanged_when_anneal_steps_zero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: dict[str, Any] = {}
    _install_offline_cpt_mock_stack(monkeypatch, events)
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: _dummy_splits())

    out_dir = tmp_path / "legacy_cpt"
    verdict = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-7b",
            cpt_max_steps=12,
            cpt_anneal_steps=0,
            sft_max_steps=4,
            rlvr_max_steps=0,
            use_vllm_eval=False,
            skip_post_train_decontam=True,
        )
    ).run(tmp_path / "staging", out_dir, holdout_tasks=[_dummy_task()], pool=SimpleNamespace())  # type: ignore[arg-type]

    cpt_runs = [r for r in events["trainer_runs"] if r["output_dir_name"].startswith("plus_cpt")]
    assert len(cpt_runs) == 1
    assert cpt_runs[0]["output_dir_name"] == "plus_cpt"
    assert cpt_runs[0]["lr_scheduler_type"] == "cosine"
    assert cpt_runs[0]["max_steps"] == 12
    assert not (out_dir / "checkpoints" / "plus_cpt_main").exists()
    assert verdict.cpt_annealing_telemetry == {}


# ---------------------------------------------------------------------------
# 3. Two-stage WSD CPT execution order, same LoRA adapter, telemetry, & decontam
# ---------------------------------------------------------------------------


def test_two_stage_wsd_cpt_order_telemetry_overfit_warning_and_docs_decontam(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: dict[str, Any] = {}
    _install_offline_cpt_mock_stack(monkeypatch, events)
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: _dummy_splits())

    captured_decontam_texts: list[str] = []
    orig_eval_prog = proxy_eval_mod.evaluate_ablation_progression

    def _spy_eval_prog(*args: Any, **kwargs: Any) -> Any:
        captured_decontam_texts.extend(kwargs.get("training_texts") or ())
        return orig_eval_prog(*args, **kwargs)

    monkeypatch.setattr(proxy_eval_mod, "evaluate_ablation_progression", _spy_eval_prog)

    out_dir = tmp_path / "wsd_run"
    verdict = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-7b",
            cpt_max_steps=20,
            cpt_anneal_steps=10,
            cpt_anneal_scheduler="linear",
            cpt_anneal_tier="tier1_verified",
            cpt_anneal_include_docs=True,
            sft_max_steps=4,
            rlvr_max_steps=0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            use_vllm_eval=False,
            skip_post_train_decontam=False,
        )
    ).run(tmp_path / "staging", out_dir, holdout_tasks=[_dummy_task()], pool=SimpleNamespace())  # type: ignore[arg-type]

    cpt_runs = [r for r in events["trainer_runs"] if r["output_dir_name"].startswith("plus_cpt")]
    assert len(cpt_runs) == 2

    # Stage 2A: plateau (`constant_with_warmup`) -> plus_cpt_main
    run_2a, run_2b = cpt_runs
    assert run_2a["output_dir_name"] == "plus_cpt_main"
    assert run_2a["lr_scheduler_type"] == "constant_with_warmup"
    assert run_2a["max_steps"] == 20
    assert (out_dir / "checkpoints" / "plus_cpt_main" / "stage_completed.json").is_file()

    # Stage 2B: decay (`linear`, `warmup_steps=0`) on SAME LoRA object -> plus_cpt
    assert run_2b["output_dir_name"] == "plus_cpt"
    assert run_2b["lr_scheduler_type"] == "linear"
    assert run_2b["warmup_steps"] == 0
    assert run_2b["learning_rate"] == pytest.approx(2e-4)
    assert run_2b["max_steps"] == 10
    assert run_2b["model_obj_id"] == run_2a["model_obj_id"]
    assert (out_dir / "checkpoints" / "plus_cpt" / "stage_completed.json").is_file()

    # Telemetry written to verdict & report JSON
    report_json = json.loads((out_dir / "proxy_ablation_report.json").read_text(encoding="utf-8"))
    tel = report_json["cpt_annealing_telemetry"]
    assert tel["cpt_anneal_steps"] == 10
    assert tel["cpt_anneal_tier"] == "tier1_verified"
    assert tel["cpt_anneal_include_docs"] is True
    assert tel["cpt_anneal_source_rows"] == 2
    assert tel["cpt_anneal_scheduler"] == "linear"
    assert tel["estimated_anneal_epochs"] > 2.5
    assert verdict.cpt_annealing_telemetry["cpt_anneal_steps"] == 10

    # Small-subset overfitting warning emitted to stderr
    captured = capsys.readouterr()
    assert "estimated_anneal_epochs" in captured.err
    assert "overfitting" in captured.err

    # Decontam closure: cpt_docs_rows text MUST appear in post-train decontam texts!
    assert any("UniqueDocsDecontamSentinel42" in t for t in captured_decontam_texts)


# ---------------------------------------------------------------------------
# 4. --resume crash recovery: plus_cpt_main done, plus_cpt incomplete -> skip 2A, run 2B!
# ---------------------------------------------------------------------------


def test_resume_after_stage_2a_complete_skips_2a_and_runs_stage_2b(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: dict[str, Any] = {}
    _install_offline_cpt_mock_stack(monkeypatch, events)
    monkeypatch.setattr(proxy_eval_mod, "load_staging_corpus_splits", lambda _: _dummy_splits())

    out_dir = tmp_path / "resume_2a_done"
    main_dir = out_dir / "checkpoints" / "plus_cpt_main"
    main_dir.mkdir(parents=True, exist_ok=True)
    (main_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    HfPeftTrlProxyRunner._write_stage_completed(
        main_dir, stage="plus_cpt_main", base_model="demo/base-7b", max_steps=20
    )
    # Note: `plus_cpt` is intentionally NOT completed!

    HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="demo/base-7b",
            cpt_max_steps=20,
            cpt_anneal_steps=6,
            cpt_anneal_scheduler="cosine",
            cpt_anneal_learning_rate=1e-4,
            sft_max_steps=4,
            rlvr_max_steps=0,
            resume=True,
            use_vllm_eval=False,
            skip_post_train_decontam=True,
        )
    ).run(tmp_path / "staging", out_dir, holdout_tasks=[_dummy_task()], pool=SimpleNamespace())  # type: ignore[arg-type]

    # Stage 2A MUST have been skipped and loaded as trainable PEFT; Stage 2B MUST have executed!
    cpt_runs = [r for r in events["trainer_runs"] if r["output_dir_name"].startswith("plus_cpt")]
    assert len(cpt_runs) == 1
    assert cpt_runs[0]["output_dir_name"] == "plus_cpt"
    assert cpt_runs[0]["max_steps"] == 6
    assert cpt_runs[0]["learning_rate"] == pytest.approx(1e-4)
    assert cpt_runs[0]["lr_scheduler_type"] == "cosine"
    assert cpt_runs[0]["warmup_steps"] == 0
    assert ("plus_cpt_main", True) in events["peft_from_pretrained"]
    assert (out_dir / "checkpoints" / "plus_cpt" / "stage_completed.json").is_file()


# ---------------------------------------------------------------------------
# 5. Direct decontam helper check + Config validation + 3-entrypoint CLI parity
# ---------------------------------------------------------------------------


def test_p5_config_validation_decontam_helper_and_cli_parity() -> None:
    splits = _dummy_splits()
    texts_no_docs = HfPeftTrlProxyRunner._collect_post_train_decontam_texts(
        splits.cpt_rows, [], [], [], cpt_docs_rows=()
    )
    texts_with_docs = HfPeftTrlProxyRunner._collect_post_train_decontam_texts(
        splits.cpt_rows, [], [], [], cpt_docs_rows=splits.cpt_docs_rows
    )
    assert not any("UniqueDocsDecontamSentinel42" in t for t in texts_no_docs)
    assert any("UniqueDocsDecontamSentinel42" in t for t in texts_with_docs)

    assert resolve_cpt_main_scheduler(ProxyTrainingConfig(cpt_anneal_steps=0)) == "cosine"
    assert resolve_cpt_main_scheduler(ProxyTrainingConfig(cpt_anneal_steps=50)) == "constant_with_warmup"
    assert (
        resolve_cpt_main_scheduler(
            ProxyTrainingConfig(cpt_anneal_steps=50, lr_scheduler_type="linear")
        )
        == "linear"
    )
    assert estimate_cpt_anneal_epochs(100, anneal_steps=25, per_device_train_batch_size=2, gradient_accumulation_steps=4) == pytest.approx(2.0)

    # Validation errors
    with pytest.raises(ValueError, match="cpt_anneal_steps"):
        ProxyTrainingConfig(cpt_anneal_steps=-1)
    with pytest.raises(ValueError, match="cpt_anneal_scheduler"):
        ProxyTrainingConfig(cpt_anneal_scheduler="polynomial")
    with pytest.raises(ValueError, match="cpt_anneal_learning_rate"):
        ProxyTrainingConfig(cpt_anneal_learning_rate=0.0)
    with pytest.raises(ValueError, match="cpt_anneal_replay_ratio"):
        ProxyTrainingConfig(cpt_anneal_replay_ratio=1.0)
    with pytest.raises(ValueError, match="cpt_anneal_fim_rate"):
        ProxyTrainingConfig(cpt_anneal_fim_rate=1.5)

    # Three-entrypoint CLI parity
    proxy_script = _load_script_module("scripts/run_proxy_ablation.py", "run_proxy_ablation_p5_test")
    colab_script = _load_script_module("scripts/run_colab_7b8b_eval.py", "run_colab_7b8b_eval_p5_test")
    p5_argv = [
        "--cpt-anneal-steps",
        "120",
        "--cpt-anneal-learning-rate",
        "1.5e-4",
        "--cpt-anneal-scheduler",
        "cosine",
        "--cpt-anneal-tier",
        "tier1_verified",
        "--cpt-anneal-include-docs",
        "--cpt-anneal-replay-ratio",
        "0.15",
        "--cpt-anneal-fim-rate",
        "0.25",
    ]
    cli_args = build_cli_parser().parse_args(["proxy-eval", "--staging-dir", "s", "--output-dir", "o", *p5_argv])
    prx_args = proxy_script.build_parser().parse_args(["--staging-dir", "s", "--output-dir", "o", *p5_argv])
    col_args = colab_script.build_parser().parse_args([*p5_argv])
    for parsed in (cli_args, prx_args, col_args):
        assert parsed.cpt_anneal_steps == 120
        assert parsed.cpt_anneal_learning_rate == pytest.approx(1.5e-4)
        assert parsed.cpt_anneal_scheduler == "cosine"
        assert parsed.cpt_anneal_tier == "tier1_verified"
        assert parsed.cpt_anneal_include_docs is True
        assert parsed.cpt_anneal_replay_ratio == pytest.approx(0.15)
        assert parsed.cpt_anneal_fim_rate == pytest.approx(0.25)
