"""Offline unit tests for v2.0 P4: CISPO / DAPO / Dr.GRPO guards, difficulty filter, and FilteredCISPOTrainer."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import polars as pl
import pytest

from mbcorpus.cli import build_parser as build_cli_parser
from mbcorpus.export.proxy_eval import (
    CISPO_DEFAULT_EPSILON_HIGH,
    ProxyTrainingConfig,
    StageProxyMetrics,
    build_filtered_cispo_trainer_class,
    configure_grpo_loss_and_args,
    evaluate_ablation_progression,
    extract_grpo_log_summary,
    filter_rl_train_rows_by_pass_rate,
    instantiate_grpo_config,
    load_rl_pass_rate_manifest,
    mask_zero_std_groups_in_inputs,
    resolve_grpo_scale_rewards,
)


def _load_script_module(script_rel: str, mod_name: str) -> Any:
    script_path = Path(__file__).resolve().parents[1] / script_rel
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Lightweight CPU-only fake tensor & fake TRL configs (zero torch/trl install needed)
# ---------------------------------------------------------------------------


class _FakeTensor:
    """Minimal numeric tensor supporting 1D/2D operations used by `mask_zero_std_groups_in_inputs`."""

    def __init__(self, data: Any, *, requires_grad: bool = False) -> None:
        if isinstance(data, list) and data and isinstance(data[0], list):
            self._data: Any = [[float(x) for x in row] for row in data]
            self.shape = (len(self._data), len(self._data[0]))
        elif isinstance(data, list):
            self._data = [float(x) for x in data]
            self.shape = (len(self._data),)
        else:
            self._data = float(data)
            self.shape = ()
        self.requires_grad = requires_grad

    def clone(self) -> _FakeTensor:
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            return _FakeTensor([list(r) for r in self._data], requires_grad=self.requires_grad)
        if isinstance(self._data, list):
            return _FakeTensor(list(self._data), requires_grad=self.requires_grad)
        return _FakeTensor(self._data, requires_grad=self.requires_grad)

    def __getitem__(self, key: Any) -> _FakeTensor:
        return _FakeTensor(self._data[key], requires_grad=self.requires_grad)

    def __setitem__(self, key: Any, val: float) -> None:
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self._data))
            for i in range(start, stop, step):
                if isinstance(self._data[i], list):
                    self._data[i] = [float(val)] * len(self._data[i])
                else:
                    self._data[i] = float(val)
        else:
            if isinstance(self._data[key], list):
                self._data[key] = [float(val)] * len(self._data[key])
            else:
                self._data[key] = float(val)

    def abs(self) -> _FakeTensor:
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            return _FakeTensor([[abs(x) for x in row] for row in self._data])
        if isinstance(self._data, list):
            return _FakeTensor([abs(x) for x in self._data])
        return _FakeTensor(abs(self._data))

    def max(self) -> _FakeTensor:
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            return _FakeTensor(max(max(row) for row in self._data))
        if isinstance(self._data, list):
            return _FakeTensor(max(self._data))
        return _FakeTensor(self._data)

    def sum(self) -> _FakeTensor:
        if isinstance(self._data, list) and self._data and isinstance(self._data[0], list):
            val = sum(sum(row) for row in self._data)
        elif isinstance(self._data, list):
            val = sum(self._data)
        else:
            val = self._data
        return _FakeTensor(val, requires_grad=self.requires_grad)

    def item(self) -> float:
        assert not isinstance(self._data, list)
        return float(self._data)

    def __sub__(self, other: float) -> _FakeTensor:
        return _FakeTensor(self.item() - float(other), requires_grad=self.requires_grad)

    def __mul__(self, other: float) -> _FakeTensor:
        return _FakeTensor(self.item() * float(other), requires_grad=self.requires_grad)

    def clamp(self, *, min: float | None = None) -> _FakeTensor:
        v = self.item()
        if min is not None and v < min:
            v = float(min)
        return _FakeTensor(v, requires_grad=self.requires_grad)


@dataclass
class _ModernTrlGRPOConfig:
    output_dir: str = "."
    loss_type: str = "grpo"
    beta: float = 0.04
    num_iterations: int = 1
    epsilon: float = 0.2
    epsilon_high: float | None = None
    scale_rewards: str | bool = "group"
    mask_truncated_completions: bool = False
    cast_lm_head_to_fp32: bool = False


@dataclass
class _LegacyTrlGRPOConfigNoLossType:
    output_dir: str = "."
    beta: float = 0.04
    scale_rewards: bool = True


@dataclass
class _TrlGRPOConfigRejectsCispo:
    output_dir: str = "."
    loss_type: str = "grpo"
    epsilon_high: float | None = None
    num_iterations: int = 1

    def __post_init__(self) -> None:
        if self.loss_type not in ("grpo", "bnpo", "dr_grpo"):
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")


# ---------------------------------------------------------------------------
# 1. CISPO epsilon_high=5.0 auto-guard (TRL #7916/#7917) & warnings
# ---------------------------------------------------------------------------


def test_cispo_auto_sets_epsilon_high_5_0_and_warns_num_iterations_1() -> None:
    cfg = ProxyTrainingConfig(
        grpo_loss_type="cispo",
        grpo_beta=0.0,
        grpo_num_iterations=1,
        grpo_epsilon_high=None,
        grpo_mask_truncated_completions=True,
    )
    kwargs, notices = configure_grpo_loss_and_args(
        cfg, _ModernTrlGRPOConfig, {"output_dir": "/tmp/rl"}
    )
    assert kwargs["loss_type"] == "cispo"
    assert kwargs["epsilon_high"] == CISPO_DEFAULT_EPSILON_HIGH == 5.0
    assert kwargs["beta"] == 0.0
    assert kwargs["mask_truncated_completions"] is True
    assert any("epsilon_high=5.0" in n for n in notices)
    assert any("num_iterations=1" in n for n in notices)

    # Explicit epsilon_high and num_iterations=2 preserve user value with no warning
    cfg_explicit = ProxyTrainingConfig(
        grpo_loss_type="cispo",
        grpo_beta=0.0,
        grpo_num_iterations=2,
        grpo_epsilon=0.2,
        grpo_epsilon_high=4.0,
    )
    kwargs2, notices2 = configure_grpo_loss_and_args(
        cfg_explicit, _ModernTrlGRPOConfig, {"output_dir": "/tmp/rl"}
    )
    assert kwargs2["epsilon_high"] == 4.0
    assert kwargs2["epsilon"] == 0.2
    assert kwargs2["num_iterations"] == 2
    assert notices2 == []


# ---------------------------------------------------------------------------
# 2. Zero silent downgrade on unsupported TRL versions
# ---------------------------------------------------------------------------


def test_non_grpo_loss_type_raises_runtime_error_on_old_trl_without_silent_downgrade() -> None:
    cfg = ProxyTrainingConfig(grpo_loss_type="cispo", grpo_num_iterations=2)
    with pytest.raises(RuntimeError, match="Refusing to silently downgrade"):
        configure_grpo_loss_and_args(
            cfg, _LegacyTrlGRPOConfigNoLossType, {"output_dir": "/tmp/rl"}
        )

    # Even when signature has `loss_type`, if GRPOConfig rejects `"cispo"`, must raise RuntimeError
    kwargs, _ = configure_grpo_loss_and_args(
        cfg, _TrlGRPOConfigRejectsCispo, {"output_dir": "/tmp/rl"}
    )
    with pytest.raises(RuntimeError, match="Refusing to silently downgrade"):
        instantiate_grpo_config(
            _TrlGRPOConfigRejectsCispo, kwargs, requested_loss_type="cispo"
        )

    # Default vanilla GRPO still succeeds cleanly on legacy TRL
    vanilla_cfg = ProxyTrainingConfig(grpo_loss_type="grpo")
    v_kwargs, _ = configure_grpo_loss_and_args(
        vanilla_cfg, _LegacyTrlGRPOConfigNoLossType, {"output_dir": "/tmp/rl"}
    )
    inst = instantiate_grpo_config(
        _LegacyTrlGRPOConfigNoLossType, v_kwargs, requested_loss_type="grpo"
    )
    assert inst.output_dir == "/tmp/rl"


# ---------------------------------------------------------------------------
# 3. scale_rewards dynamic str/bool adaptation & cast_lm_head_to_fp32 guard
# ---------------------------------------------------------------------------


def test_scale_rewards_adaptation_and_cast_lm_head_fp32_mutual_exclusion() -> None:
    # Modern TRL accepts str ("group", "batch", "none") and bool ("true"/"false")
    assert resolve_grpo_scale_rewards("group", _ModernTrlGRPOConfig) == "group"
    assert resolve_grpo_scale_rewards("batch", _ModernTrlGRPOConfig) == "batch"
    assert resolve_grpo_scale_rewards("none", _ModernTrlGRPOConfig) == "none"
    assert resolve_grpo_scale_rewards("true", _ModernTrlGRPOConfig) is True
    assert resolve_grpo_scale_rewards("false", _ModernTrlGRPOConfig) is False

    # Legacy TRL with `scale_rewards: bool = True` coerces strings to bool
    assert resolve_grpo_scale_rewards("group", _LegacyTrlGRPOConfigNoLossType) is True
    assert resolve_grpo_scale_rewards("batch", _LegacyTrlGRPOConfigNoLossType) is True
    assert resolve_grpo_scale_rewards("none", _LegacyTrlGRPOConfigNoLossType) is False
    assert resolve_grpo_scale_rewards("false", _LegacyTrlGRPOConfigNoLossType) is False

    # Config-time mutual exclusion: cast_lm_head_to_fp32 + "lm_head" in lora_target_modules
    with pytest.raises(ValueError, match="lm_head"):
        ProxyTrainingConfig(
            grpo_cast_lm_head_to_fp32=True,
            lora_target_modules=("q_proj", "v_proj", "lm_head"),
        )

    # Runtime mutual exclusion via attached model.peft_config
    class _FakePeftCfg:
        def __init__(self) -> None:
            self.target_modules = ["q_proj", "lm_head"]

    class _FakePeftModel:
        def __init__(self) -> None:
            self.peft_config = {"default": _FakePeftCfg()}

    cfg = ProxyTrainingConfig(grpo_cast_lm_head_to_fp32=True)
    with pytest.raises(ValueError, match="lm_head"):
        configure_grpo_loss_and_args(
            cfg,
            _ModernTrlGRPOConfig,
            {"output_dir": "/tmp/rl"},
            model=_FakePeftModel(),
        )

    # Clean config without lm_head succeeds
    kwargs, _ = configure_grpo_loss_and_args(
        cfg,
        _ModernTrlGRPOConfig,
        {"output_dir": "/tmp/rl"},
        lora_target_modules=("q_proj", "v_proj"),
    )
    assert kwargs["cast_lm_head_to_fp32"] is True


# ---------------------------------------------------------------------------
# 4. Reward log key compatibility (`reward` & `rewards/trl_reward_func/mean`) + telemetry
# ---------------------------------------------------------------------------


def test_extract_grpo_log_summary_supports_new_trl_keys_and_telemetry() -> None:
    # New TRL keys with collapse detection & CISPO telemetry
    new_logs = [
        {"rewards/trl_reward_func/mean": 0.45, "cispo_clip_ratio": 0.10, "frac_reward_zero_std": 0.25},
        {"rewards/trl_reward_func/mean": 0.50, "cispo_clip_ratio": 0.14, "frac_reward_zero_std": 0.30},
        {"rewards/trl_reward_func/mean": 0.00, "cispo_clip_ratio": 0.20, "frac_reward_zero_std": 0.90},
        {"rewards/trl_reward_func/mean": 0.00, "cispo_clip_ratio": 0.22, "frac_reward_zero_std": 1.00},
    ]
    summary = extract_grpo_log_summary(new_logs)
    assert summary["rl_train_reward_mean"] == pytest.approx(0.2375)
    assert summary["rl_reward_collapsed"] is True
    assert summary["cispo_clip_ratio_mean"] == pytest.approx(0.165)
    assert summary["cispo_clip_ratio_last"] == pytest.approx(0.22)
    assert summary["frac_reward_zero_std_mean"] == pytest.approx(0.6125)
    assert summary["frac_reward_zero_std_last"] == pytest.approx(1.0)

    # Legacy `reward` key + bound reward func key compatibility
    legacy_logs = [
        {"reward": 0.30},
        {"rewards/_bound_trl_reward_func/mean": 0.40},
        {"reward": 0.50},
        {"rewards/_bound_trl_reward_func/mean": 0.60},
    ]
    legacy_sum = extract_grpo_log_summary(legacy_logs)
    assert legacy_sum["rl_train_reward_mean"] == pytest.approx(0.45)
    assert legacy_sum["rl_reward_collapsed"] is False

    # Verdict JSON preserves rl_difficulty_filter & rl_training_telemetry
    s0 = StageProxyMetrics("baseline", "base", 10.0, 0.10, 0.08, 0.05, {1: 0.05})
    s1 = StageProxyMetrics("plus_rlvr", "rl", 5.0, 0.30, 0.28, 0.20, {1: 0.20})
    verdict = evaluate_ablation_progression(
        [s0, s1],
        rl_difficulty_filter={"total_rl_train": 100, "kept_after_difficulty_filter": 60},
        rl_training_telemetry={"cispo_clip_ratio_mean": 0.12, "filtered_zero_std_groups": 7},
    )
    vd = verdict.to_dict()
    assert vd["rl_difficulty_filter"]["kept_after_difficulty_filter"] == 60
    assert vd["rl_training_telemetry"]["filtered_zero_std_groups"] == 7


# ---------------------------------------------------------------------------
# 5. Difficulty band filter (`filter_rl_train_rows_by_pass_rate`) & fail-closed
# ---------------------------------------------------------------------------


def test_filter_rl_train_rows_by_pass_rate_boundaries_and_fail_closed(tmp_path: Path) -> None:
    rows = [
        {"id": "t_hard", "prompt": "p0"},
        {"id": "t_low", "prompt": "p1"},
        {"id": "t_mid", "prompt": "p2"},
        {"id": "t_high", "prompt": "p3"},
        {"id": "t_easy", "prompt": "p4"},
        {"id": "t_inline", "prompt": "p5", "pass_rate": 0.5},
        {"id": "t_missing", "prompt": "p6"},
    ]
    manifest_json = tmp_path / "manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "pass_rates": {
                    "t_hard": 0.0,
                    "t_low": 0.125,
                    "t_mid": 0.5,
                    "t_high": 0.875,
                    "t_easy": 1.0,
                }
            }
        ),
        encoding="utf-8",
    )

    kept, stats = filter_rl_train_rows_by_pass_rate(
        rows,
        manifest_path=manifest_json,
        min_pass_rate=0.125,
        max_pass_rate=0.875,
    )
    assert [r["id"] for r in kept] == ["t_low", "t_mid", "t_high", "t_inline"]
    assert stats == {
        "total_rl_train": 7,
        "kept_after_difficulty_filter": 4,
        "dropped_too_hard": 1,
        "dropped_too_easy": 1,
        "missing_manifest_count": 1,
    }

    # JSONL manifest format support
    manifest_jsonl = tmp_path / "manifest.jsonl"
    manifest_jsonl.write_text(
        '{"id": "t_mid", "pass_rate": 0.5}\n{"task_id": "t_hard", "pass_rate": 0.0}\n',
        encoding="utf-8",
    )
    loaded_jsonl = load_rl_pass_rate_manifest(manifest_jsonl)
    assert loaded_jsonl == {"t_mid": 0.5, "t_hard": 0.0}

    # Fail-closed when 0 tasks survive the difficulty band
    with pytest.raises(ValueError, match="left 0 rl_train tasks"):
        filter_rl_train_rows_by_pass_rate(
            [{"id": "t_hard"}, {"id": "t_easy"}],
            manifest_path=manifest_json,
            min_pass_rate=0.125,
            max_pass_rate=0.875,
        )


# ---------------------------------------------------------------------------
# 6. FilteredCISPOTrainer dead-group masking + num_items_in_batch adjustment
# ---------------------------------------------------------------------------


def test_filtered_cispo_trainer_masks_dead_groups_adjusts_num_items_and_handles_all_dead() -> None:
    # Two groups of G=2:
    #   Group 0 (rows 0..1): live advantages [+1.0, -1.0], active tokens = 3 + 2 = 5
    #   Group 1 (rows 2..3): dead advantages [0.0, 0.0], active tokens = 4 + 3 = 7
    inputs = {
        "advantages": _FakeTensor([1.0, -1.0, 0.0, 0.0]),
        "completion_mask": _FakeTensor(
            [
                [1, 1, 1, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
                [1, 1, 1, 0],
            ]
        ),
        "num_items_in_batch": _FakeTensor(12.0),
    }

    filtered, dead_cnt, total_cnt, all_dead = mask_zero_std_groups_in_inputs(
        inputs, num_generations=2
    )
    assert dead_cnt == 1
    assert total_cnt == 2
    assert all_dead is False
    assert filtered["completion_mask"][0:2].sum().item() == pytest.approx(5.0)
    assert filtered["completion_mask"][2:4].sum().item() == pytest.approx(0.0)
    assert filtered["num_items_in_batch"].item() == pytest.approx(5.0)
    # Original input tensor was not mutated in-place
    assert inputs["completion_mask"][2:4].sum().item() == pytest.approx(7.0)

    # Full subclass test with fake GRPOTrainer base & fake trainable model
    class _FakeBaseGRPOTrainer:
        def __init__(self, *, num_generations: int = 2) -> None:
            self.num_generations = num_generations
            self.super_calls: list[dict[str, Any]] = []

        def _compute_loss(self, model: Any, inp: dict[str, Any]) -> _FakeTensor:
            _ = model
            self.super_calls.append(inp)
            return _FakeTensor(2.5, requires_grad=True)

    class _FakeModel:
        def __init__(self) -> None:
            self._p = _FakeTensor([1.0, 2.0], requires_grad=True)

        def parameters(self) -> list[_FakeTensor]:
            return [self._p]

    FilteredCls = build_filtered_cispo_trainer_class(_FakeBaseGRPOTrainer)
    trainer = FilteredCls(num_generations=2)
    model = _FakeModel()

    # Case A: Mixed microbatch delegates to super with exact reduced num_items_in_batch
    loss_mixed = trainer._compute_loss(model, inputs)
    assert loss_mixed.item() == pytest.approx(2.5)
    assert len(trainer.super_calls) == 1
    assert trainer.super_calls[0]["num_items_in_batch"].item() == pytest.approx(5.0)
    assert trainer.filtered_zero_std_groups == 1
    assert trainer.filtered_zero_std_microbatches == 0

    # Case B: All-dead microbatch skips super()._compute_loss and returns differentiable 0.0
    all_dead_inputs = {
        "advantages": _FakeTensor([0.0, 0.0, 0.0, 0.0]),
        "completion_mask": _FakeTensor([[1, 1], [1, 0], [1, 1], [1, 1]]),
        "num_items_in_batch": _FakeTensor(7.0),
    }
    loss_dead = trainer._compute_loss(model, all_dead_inputs)
    assert loss_dead.item() == pytest.approx(0.0)
    assert loss_dead.requires_grad is True
    assert len(trainer.super_calls) == 1  # NOT incremented!
    assert trainer.filtered_zero_std_groups == 3
    assert trainer.filtered_zero_std_microbatches == 1


# ---------------------------------------------------------------------------
# 7. calibrate_rl_difficulty.py mock E2E + CLI parity across all 3 entrypoints
# ---------------------------------------------------------------------------


def test_calibrate_rl_difficulty_mock_e2e_and_cli_flags(tmp_path: Path) -> None:
    cal_mod = _load_script_module("scripts/calibrate_rl_difficulty.py", "calibrate_rl_difficulty_test")

    # Build a 4-task mock rl_train Parquet (1 hard 0/8, 2 golden 2/8 & 6/8, 1 mastered 8/8) + 1 rl_val ignored
    parquet_path = tmp_path / "train-00000-of-00001.parquet"
    df = pl.DataFrame(
        [
            {
                "id": "task_hard",
                "rl_subsplit": "rl_train",
                "data_source": "moonbit_corpus_rlvr",
                "prompt": [{"role": "user", "content": "solve task_hard"}],
                "reward_model": json.dumps({"style": "rule", "ground_truth": {"task_id": "task_hard"}}),
            },
            {
                "id": "task_gold_2",
                "rl_subsplit": "rl_train",
                "data_source": "moonbit_corpus_rlvr_bugfix",
                "prompt": [{"role": "user", "content": "solve task_gold_2"}],
                "reward_model": json.dumps({"style": "rule", "ground_truth": {"task_id": "task_gold_2"}}),
            },
            {
                "id": "task_gold_6",
                "rl_subsplit": "rl_train",
                "data_source": "moonbit_corpus_rlvr",
                "prompt": [{"role": "user", "content": "solve task_gold_6"}],
                "reward_model": json.dumps({"style": "rule", "ground_truth": {"task_id": "task_gold_6"}}),
            },
            {
                "id": "task_master",
                "rl_subsplit": "rl_train",
                "data_source": "moonbit_corpus_rlvr",
                "prompt": [{"role": "user", "content": "solve task_master"}],
                "reward_model": json.dumps({"style": "rule", "ground_truth": {"task_id": "task_master"}}),
            },
            {
                "id": "task_val_ignored",
                "rl_subsplit": "rl_val",
                "data_source": "moonbit_corpus_rlvr",
                "prompt": [{"role": "user", "content": "solve task_val_ignored"}],
                "reward_model": json.dumps({"style": "rule", "ground_truth": {"task_id": "task_val_ignored"}}),
            },
        ]
    )
    df.write_parquet(parquet_path)

    loaded_rows = cal_mod._load_rl_train_rows(parquet_path)
    assert [r["id"] for r in loaded_rows] == [
        "task_hard",
        "task_gold_2",
        "task_gold_6",
        "task_master",
    ]

    pass_plan = {
        "task_hard": 0,
        "task_gold_2": 2,
        "task_gold_6": 6,
        "task_master": 8,
    }

    def _mock_sample(messages: list[dict[str, str]], n: int) -> list[str]:
        tid = messages[0]["content"].split()[-1]
        k = pass_plan[tid]
        return ["GOOD" if i < k else "BAD" for i in range(n)]

    def _mock_score(data_source: str, completion: str, gt: Any) -> float:
        _ = (data_source, gt)
        return 1.0 if completion == "GOOD" else 0.0

    manifest_out = tmp_path / "rl_pass_rate_manifest.json"
    details_out = tmp_path / "details.jsonl"
    result = cal_mod.calibrate_rl_difficulty(
        loaded_rows,
        sample_fn=_mock_sample,
        score_fn=_mock_score,
        num_samples=8,
        output_manifest_path=manifest_out,
        details_jsonl_path=details_out,
        model_label="mock-7b",
    )

    assert result["summary"]["total_tasks"] == 4
    assert result["summary"]["golden_pool"] == 2
    assert result["summary"]["hard_reserve"] == 1
    assert result["summary"]["mastered"] == 1
    assert manifest_out.is_file()
    assert details_out.is_file()

    # Round-trip directly into proxy_eval.filter_rl_train_rows_by_pass_rate
    kept, stats = filter_rl_train_rows_by_pass_rate(
        loaded_rows,
        manifest_path=manifest_out,
        min_pass_rate=0.125,
        max_pass_rate=0.875,
    )
    assert [r["id"] for r in kept] == ["task_gold_2", "task_gold_6"]
    assert stats["dropped_too_hard"] == 1
    assert stats["dropped_too_easy"] == 1

    # Verify CLI flag parity across all 3 entrypoints
    proxy_script = _load_script_module("scripts/run_proxy_ablation.py", "run_proxy_ablation_p4_test")
    colab_script = _load_script_module("scripts/run_colab_7b8b_eval.py", "run_colab_7b8b_eval_p4_test")
    p4_argv = [
        "--grpo-loss-type",
        "cispo",
        "--grpo-beta",
        "0.0",
        "--grpo-num-iterations",
        "2",
        "--grpo-epsilon",
        "0.2",
        "--grpo-epsilon-high",
        "5.0",
        "--grpo-scale-rewards",
        "group",
        "--grpo-mask-truncated-completions",
        "--grpo-cast-lm-head-to-fp32",
        "--grpo-filter-zero-std-groups",
        "--rl-pass-rate-manifest",
        str(manifest_out),
        "--rl-min-pass-rate",
        "0.125",
        "--rl-max-pass-rate",
        "0.875",
    ]
    cli_args = build_cli_parser().parse_args(["proxy-eval", "--staging-dir", "s", "--output-dir", "o", *p4_argv])
    prx_args = proxy_script.build_parser().parse_args(["--staging-dir", "s", "--output-dir", "o", *p4_argv])
    col_args = colab_script.build_parser().parse_args([*p4_argv])
    for parsed in (cli_args, prx_args, col_args):
        assert parsed.grpo_loss_type == "cispo"
        assert parsed.grpo_beta == 0.0
        assert parsed.grpo_num_iterations == 2
        assert parsed.grpo_epsilon == 0.2
        assert parsed.grpo_epsilon_high == 5.0
        assert parsed.grpo_scale_rewards == "group"
        assert parsed.grpo_mask_truncated_completions is True
        assert parsed.grpo_cast_lm_head_to_fp32 is True
        assert parsed.grpo_filter_zero_std_groups is True
        assert parsed.rl_min_pass_rate == 0.125
        assert parsed.rl_max_pass_rate == 0.875
