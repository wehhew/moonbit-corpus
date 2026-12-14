"""Offline unit tests for Qwen3.5-27B support and anti-forgetting mechanisms."""

from __future__ import annotations

import importlib.util
import io
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any
import urllib.error

import httpx
import pytest

from mbcorpus.cli import build_parser as build_cli_parser
from mbcorpus.export import proxy_eval
from mbcorpus.export.eval_harness import HoldoutBenchmarkTask, OpenAICompatibleEvalClient
from mbcorpus.export.proxy_eval import (
    HfPeftTrlProxyRunner,
    ProxyTrainingConfig,
    _copy_auxiliary_model_files,
    _load_pretrained_text_or_vlm_model,
    load_sft_replay_examples,
    mix_sft_with_replay,
    prepare_rl_val_perplexity_pairs,
    scale_peft_lora_adapters,
    select_cpt_main_rows,
    should_enable_liger_kernel,
)
from mbcorpus.export.vllm_eval_worker import _render_worker_prompt, _truncate_prompts_to_budget


WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(rel_path: str, module_name: str) -> Any:
    path = WORKTREE_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeParam:
    def __init__(self, requires_grad: bool = True, value: float = 1.0) -> None:
        self.requires_grad = requires_grad
        self.data = value

    def requires_grad_(self, flag: bool) -> "_FakeParam":
        self.requires_grad = bool(flag)
        return self


class _MockQwen35Model:
    """Offline mock mirroring Qwen/Qwen3.5-27B (`model.language_model`, `model.visual`, `mtp`, `lm_head`)."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForConditionalGeneration"],
            text_config=SimpleNamespace(model_type="qwen3_5_text"),
        )
        self._modules: list[tuple[str, Any]] = [
            ("", self),
            ("model", object()),
            ("model.language_model", object()),
            ("model.language_model.embed_tokens", object()),
            # Linear attention (Gated DeltaNet) layer
            ("model.language_model.layers.0.linear_attn.in_proj_qkv", object()),
            ("model.language_model.layers.0.linear_attn.in_proj_z", object()),
            ("model.language_model.layers.0.linear_attn.in_proj_a", object()),
            ("model.language_model.layers.0.linear_attn.in_proj_b", object()),
            ("model.language_model.layers.0.linear_attn.out_proj", object()),
            ("model.language_model.layers.0.mlp.gate_proj", object()),
            ("model.language_model.layers.0.mlp.up_proj", object()),
            ("model.language_model.layers.0.mlp.down_proj", object()),
            # Full attention layer
            ("model.language_model.layers.3.self_attn.q_proj", object()),
            ("model.language_model.layers.3.self_attn.k_proj", object()),
            ("model.language_model.layers.3.self_attn.v_proj", object()),
            ("model.language_model.layers.3.self_attn.o_proj", object()),
            ("model.language_model.layers.3.mlp.gate_proj", object()),
            ("model.language_model.layers.3.mlp.up_proj", object()),
            ("model.language_model.layers.3.mlp.down_proj", object()),
            # Vision tower (must be excluded even if names overlap)
            ("model.visual", object()),
            ("model.visual.blocks.0.attn.q_proj", object()),
            ("model.visual.blocks.0.attn.out_proj", object()),
            ("model.visual.merger.linear_fc1", object()),
            # Multi-token prediction head (must be excluded even with identical attn/MLP names)
            ("mtp", object()),
            ("mtp.layers.0.self_attn.q_proj", object()),
            ("mtp.layers.0.self_attn.o_proj", object()),
            ("mtp.layers.0.mlp.gate_proj", object()),
            ("mtp.layers.0.mlp.down_proj", object()),
            ("lm_head", object()),
        ]
        self._params: dict[str, _FakeParam] = {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": _FakeParam(True),
            "model.language_model.layers.3.self_attn.q_proj.weight": _FakeParam(True),
            "model.visual.blocks.0.attn.q_proj.weight": _FakeParam(True),
            "model.visual.merger.linear_fc1.weight": _FakeParam(True),
            "mtp.layers.0.self_attn.q_proj.weight": _FakeParam(True),
            "mtp.layers.0.mlp.down_proj.weight": _FakeParam(True),
            "lm_head.weight": _FakeParam(True),
        }
        self.model = SimpleNamespace(
            language_model=SimpleNamespace(layers=[]),
            visual=SimpleNamespace(
                parameters=lambda: [
                    self._params["model.visual.blocks.0.attn.q_proj.weight"],
                    self._params["model.visual.merger.linear_fc1.weight"],
                ]
            ),
        )
        self.mtp = SimpleNamespace(
            parameters=lambda: [
                self._params["mtp.layers.0.self_attn.q_proj.weight"],
                self._params["mtp.layers.0.mlp.down_proj.weight"],
            ]
        )

    def named_modules(self) -> list[tuple[str, Any]]:
        return list(self._modules)

    def named_parameters(self) -> list[tuple[str, _FakeParam]]:
        return list(self._params.items())


class _Qwen35Tokenizer:
    """Mock Qwen3.5 tokenizer supporting dual-mode `enable_thinking` and `<|im_end|>` (`248046`)."""

    chat_template = "{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}"
    eos_token = "<|im_end|>"
    eos_token_id = 248046
    pad_token = "<|endoftext|>"
    pad_token_id = 248044
    unk_token_id = None

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def convert_tokens_to_ids(self, tok: str) -> int:
        return {"<|im_end|>": 248046, "<|endoftext|>": 248044}.get(tok, -1)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **kwargs: Any,
    ) -> str:
        kw_present = "enable_thinking" in kwargs
        enable_thinking = bool(kwargs["enable_thinking"]) if kw_present else True
        self.calls.append(
            {
                "add_generation_prompt": add_generation_prompt,
                "kw_present": kw_present,
                "enable_thinking": kwargs.get("enable_thinking"),
            }
        )
        out = ""
        for m in messages:
            if m["role"] == "assistant":
                content = m["content"]
                if not enable_thinking and "<think>" not in content:
                    out += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
                else:
                    out += f"<|im_start|>assistant\n{content}<|im_end|>\n"
            else:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        if add_generation_prompt:
            suffix = "<think>\n\n</think>\n\n" if not enable_thinking else ""
            out += f"<|im_start|>assistant\n{suffix}"
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_end|>", i):
                ids.append(248046)
                i += len("<|im_end|>")
            else:
                ids.append(ord(text[i]) + 10)
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in ids:
            if tid == 248046:
                if not skip_special_tokens:
                    out.append("<|im_end|>")
            else:
                out.append(chr(tid - 10))
        return "".join(out)


def test_vlm_conditional_generation_autoload_and_freeze() -> None:
    """`ForConditionalGeneration` routes to `AutoModelForImageTextToText` and freezes `visual`/`mtp`."""
    calls: list[tuple[str, str]] = []
    mock_qwen35 = _MockQwen35Model()

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: Any) -> Any:
            if "Qwen3.5" in model_path:
                return SimpleNamespace(
                    model_type="qwen3_5",
                    architectures=["Qwen3_5ForConditionalGeneration"],
                )
            return SimpleNamespace(
                model_type="qwen2",
                architectures=["Qwen2ForCausalLM"],
            )

    class _FakeImgTextLoader:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: Any) -> Any:
            calls.append(("AutoModelForImageTextToText", model_path))
            return mock_qwen35

    class _FakeCausalLoader:
        @staticmethod
        def from_pretrained(model_path: str, **kwargs: Any) -> Any:
            calls.append(("AutoModelForCausalLM", model_path))
            return SimpleNamespace(
                config=SimpleNamespace(model_type="qwen2", architectures=["Qwen2ForCausalLM"])
            )

    fake_tf = SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModelForImageTextToText=_FakeImgTextLoader,
        AutoModelForCausalLM=_FakeCausalLoader,
    )

    loaded_vlm = _load_pretrained_text_or_vlm_model("Qwen/Qwen3.5-27B", fake_tf, device_map="auto")
    assert loaded_vlm is mock_qwen35
    assert calls[-1] == ("AutoModelForImageTextToText", "Qwen/Qwen3.5-27B")

    assert mock_qwen35._params["model.visual.blocks.0.attn.q_proj.weight"].requires_grad is False
    assert mock_qwen35._params["model.visual.merger.linear_fc1.weight"].requires_grad is False
    assert mock_qwen35._params["mtp.layers.0.self_attn.q_proj.weight"].requires_grad is False
    assert mock_qwen35._params["mtp.layers.0.mlp.down_proj.weight"].requires_grad is False
    assert (
        mock_qwen35._params["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"].requires_grad
        is True
    )
    assert (
        mock_qwen35._params["model.language_model.layers.3.self_attn.q_proj.weight"].requires_grad
        is True
    )

    _load_pretrained_text_or_vlm_model("Qwen/Qwen2.5-Coder-7B", fake_tf, device_map="auto")
    assert calls[-1] == ("AutoModelForCausalLM", "Qwen/Qwen2.5-Coder-7B")


def test_qwen35_lora_targets_hit_12_language_layers_and_exclude_visual_mtp_head() -> None:
    """LoRA hits all 12 language-tower linear layers (Gated DeltaNet + full attn + MLP) with 0 aux hits."""
    qwen35 = _MockQwen35Model()
    target_pat = HfPeftTrlProxyRunner._resolve_lora_target_modules(qwen35)
    exclude_pat = HfPeftTrlProxyRunner._resolve_lora_exclude_modules(qwen35)

    assert isinstance(target_pat, str)
    assert isinstance(exclude_pat, str)

    expected_hits = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.in_proj_a",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
        "model.language_model.layers.0.mlp.down_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
        "model.language_model.layers.3.self_attn.o_proj",
    ]
    for path in expected_hits:
        assert re.fullmatch(target_pat, path), f"Expected LoRA target match for {path}"
        assert not re.fullmatch(exclude_pat, path), f"Unexpected LoRA exclude match for {path}"

    forbidden_paths = [
        "model.visual.blocks.0.attn.q_proj",
        "model.visual.blocks.0.attn.out_proj",
        "model.visual.merger.linear_fc1",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.mlp.gate_proj",
        "mtp.layers.0.mlp.down_proj",
        "lm_head",
        "model.language_model.embed_tokens",
    ]
    for path in forbidden_paths:
        assert not re.fullmatch(target_pat, path), f"LoRA target MUST NOT match {path}"
        assert not re.search(target_pat, path), f"LoRA target regex MUST NOT search-match {path}"
        assert re.fullmatch(exclude_pat, path), f"LoRA exclude_modules should guard {path}"

    class _ModernLoraConfig:
        def __init__(
            self,
            *,
            r: int,
            lora_alpha: int,
            lora_dropout: float,
            bias: str,
            task_type: str,
            target_modules: Any,
            exclude_modules: Any = None,
        ) -> None:
            self.target_modules = target_modules
            self.exclude_modules = exclude_modules

    class _LegacyLoraConfig:
        def __init__(
            self,
            *,
            r: int,
            lora_alpha: int,
            lora_dropout: float,
            bias: str,
            task_type: str,
            target_modules: Any,
        ) -> None:
            self.target_modules = target_modules

    cfg = ProxyTrainingConfig(base_model="Qwen/Qwen3.5-27B")
    modern = HfPeftTrlProxyRunner._build_lora_config(
        SimpleNamespace(LoraConfig=_ModernLoraConfig), qwen35, cfg
    )
    assert modern.target_modules == target_pat
    assert modern.exclude_modules == exclude_pat

    legacy = HfPeftTrlProxyRunner._build_lora_config(
        SimpleNamespace(LoraConfig=_LegacyLoraConfig), qwen35, cfg
    )
    assert legacy.target_modules == target_pat

    pure_lm = SimpleNamespace(
        model=SimpleNamespace(layers=[]),
        named_modules=lambda: [
            ("model.layers.0.self_attn.q_proj", object()),
            ("model.layers.0.self_attn.k_proj", object()),
            ("model.layers.0.self_attn.v_proj", object()),
            ("model.layers.0.self_attn.o_proj", object()),
            ("model.layers.0.mlp.gate_proj", object()),
            ("model.layers.0.mlp.up_proj", object()),
            ("model.layers.0.mlp.down_proj", object()),
            ("lm_head", object()),
        ],
    )
    assert HfPeftTrlProxyRunner._resolve_lora_target_modules(pure_lm) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert HfPeftTrlProxyRunner._resolve_lora_exclude_modules(pure_lm) is None


def test_enable_thinking_dual_mode_passthrough_and_legacy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dual-mode `enable_thinking` across proxy_eval, vllm_eval_worker, eval_harness, and calibrate_rl_difficulty."""

    class _LegacyTokenizer:
        chat_template = "legacy-chatml"
        eos_token_id = 151645

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
        ) -> str:
            s = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
            if add_generation_prompt:
                s += "<assistant>"
            return s

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(c) + 10 for c in text]

    q35_tok = _Qwen35Tokenizer()
    legacy_tok = _LegacyTokenizer()

    task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="0",
        raw_prompt="pub fn add(a : Int, b : Int) -> Int {",
        raw_tests="test { assert_eq(add(1, 2), 3) }",
        adapted_1_0_tests="test { assert_eq(add(1, 2), 3) }",
        expected_test_count=1,
    )
    # 0. Default (enable_thinking=None) MUST OMIT `enable_thinking` kwarg for 100% Qwen3 BC!
    p_default = HfPeftTrlProxyRunner._build_holdout_prompt_text(
        q35_tok, task, use_chat_template=True
    )
    assert p_default.endswith("<|im_start|>assistant\n")
    assert q35_tok.calls[-1]["kw_present"] is False

    enc_default = HfPeftTrlProxyRunner._encode_sft_masked_chat(
        q35_tok,
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ],
        max_seq_length=128,
    )
    assert enc_default is not None
    assert q35_tok.calls[-2]["kw_present"] is False
    assert q35_tok.calls[-1]["kw_present"] is False

    p_off = HfPeftTrlProxyRunner._build_holdout_prompt_text(
        q35_tok, task, use_chat_template=True, enable_thinking=False
    )
    assert p_off.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert q35_tok.calls[-1]["kw_present"] is True
    assert q35_tok.calls[-1]["enable_thinking"] is False

    p_on = HfPeftTrlProxyRunner._build_holdout_prompt_text(
        q35_tok, task, use_chat_template=True, enable_thinking=True
    )
    assert p_on.endswith("<|im_start|>assistant\n")
    assert q35_tok.calls[-1]["kw_present"] is True
    assert q35_tok.calls[-1]["enable_thinking"] is True

    p_legacy = HfPeftTrlProxyRunner._build_holdout_prompt_text(
        legacy_tok, task, use_chat_template=True, enable_thinking=False
    )
    assert p_legacy.endswith("<assistant>")

    # val_ppl + GRPO prompt pre-rendering honor tri-state (None=omit, False, True)
    rl_val_rows = [
        {
            "id": "rl_val_1",
            "assigned_stage": "rl",
            "rl_subsplit": "rl_val",
            "prompt": [{"role": "user", "content": "implement f"}],
            "reference_solution": "pub fn f() -> Int { 1 }",
        }
    ]
    pairs_default = prepare_rl_val_perplexity_pairs(
        rl_val_rows, tokenizer=q35_tok, use_chat_template=True
    )
    assert q35_tok.calls[-1]["kw_present"] is False
    assert pairs_default[0][0].endswith("<|im_start|>assistant\n")
    pairs_off = prepare_rl_val_perplexity_pairs(
        rl_val_rows, tokenizer=q35_tok, use_chat_template=True, enable_thinking=False
    )
    pairs_on = prepare_rl_val_perplexity_pairs(
        rl_val_rows, tokenizer=q35_tok, use_chat_template=True, enable_thinking=True
    )
    assert pairs_off[0][0].endswith("<think>\n\n</think>\n\n")
    assert pairs_on[0][0].endswith("<|im_start|>assistant\n")

    grpo_default = HfPeftTrlProxyRunner._prepare_rl_prompt_for_grpo(
        q35_tok, [{"role": "user", "content": "solve"}]
    )
    assert isinstance(grpo_default, list)
    grpo_off = HfPeftTrlProxyRunner._prepare_rl_prompt_for_grpo(
        q35_tok, [{"role": "user", "content": "solve"}], enable_thinking=False
    )
    grpo_on = HfPeftTrlProxyRunner._prepare_rl_prompt_for_grpo(
        q35_tok, [{"role": "user", "content": "solve"}], enable_thinking=True
    )
    assert isinstance(grpo_off, str) and grpo_off.endswith("<think>\n\n</think>\n\n")
    assert isinstance(grpo_on, str) and grpo_on.endswith("<|im_start|>assistant\n")
    assert isinstance(
        HfPeftTrlProxyRunner._prepare_rl_prompt_for_grpo(legacy_tok, [{"role": "user", "content": "solve"}]),
        list,
    )

    # vllm_eval_worker tri-state + processor unwrap
    wrapped_proc = SimpleNamespace(tokenizer=q35_tok)
    _render_worker_prompt(
        {"task_id": "t0", "messages": [{"role": "user", "content": "hi"}]},
        wrapped_proc,
    )
    assert q35_tok.calls[-1]["kw_present"] is False
    assert _render_worker_prompt(
        {"task_id": "t1", "messages": [{"role": "user", "content": "hi"}]},
        wrapped_proc,
        enable_thinking=False,
    ).endswith("<think>\n\n</think>\n\n")
    assert _render_worker_prompt(
        {"task_id": "t1", "messages": [{"role": "user", "content": "hi"}]},
        wrapped_proc,
        enable_thinking=True,
    ).endswith("<|im_start|>assistant\n")
    assert _truncate_prompts_to_budget(["hello"], wrapped_proc, 128) == ["hello"]

    # OpenAICompatibleEvalClient: default omits chat_template_kwargs; explicit reasoning_budget / enable_thinking injects it; HTTP 400 retries ONLY on kwargs error
    seen_eval_payloads: list[dict[str, Any]] = []

    def _eval_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_eval_payloads.append(body)
        if len(seen_eval_payloads) == 4 and "chat_template_kwargs" in body:
            return httpx.Response(
                400,
                text='{"error": "Unrecognized request argument supplied: chat_template_kwargs"}',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    c_default = OpenAICompatibleEvalClient(
        model="Qwen/Qwen3.5-27B",
        base_url="http://127.0.0.1:8000/v1",
        transport=httpx.MockTransport(_eval_handler),
    )
    c_off = OpenAICompatibleEvalClient(
        model="Qwen/Qwen3.5-27B",
        base_url="http://127.0.0.1:8000/v1",
        reasoning_budget="0",
        transport=httpx.MockTransport(_eval_handler),
    )
    c_on = OpenAICompatibleEvalClient(
        model="Qwen/Qwen3.5-27B",
        base_url="http://127.0.0.1:8000/v1",
        reasoning_budget=2048,
        transport=httpx.MockTransport(_eval_handler),
    )
    try:
        assert c_default.generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.0) == "ok"
        assert c_off.generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.0) == "ok"
        assert c_on.generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.0) == "ok"
        assert c_off.generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=32, temperature=0.0) == "ok"
    finally:
        c_default.close()
        c_off.close()
        c_on.close()
    assert "chat_template_kwargs" not in seen_eval_payloads[0]
    assert seen_eval_payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert seen_eval_payloads[2]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" in seen_eval_payloads[3]
    assert "chat_template_kwargs" not in seen_eval_payloads[4]

    # scripts/calibrate_rl_difficulty.py tri-state + strict kwargs-only HTTP 400 fallback
    cal_mod = _load_script_module("scripts/calibrate_rl_difficulty.py", "cal_qwen35_af_test")
    cal_payloads: list[dict[str, Any]] = []

    class _FakeHttpResp:
        def __enter__(self) -> "_FakeHttpResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": "fn f() {}"}}]}).encode("utf-8")

    def _fake_urlopen(req: Any, timeout: float = 120.0) -> _FakeHttpResp:
        body = json.loads(req.data.decode("utf-8"))
        cal_payloads.append(body)
        if len(cal_payloads) == 4 and "chat_template_kwargs" in body:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "Unrecognized request argument: chat_template_kwargs"}'),
            )
        if len(cal_payloads) == 6 and "chat_template_kwargs" in body:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "context_length_exceeded"}'),
            )
        return _FakeHttpResp()

    monkeypatch.setattr(cal_mod.urllib.request, "urlopen", _fake_urlopen)
    cal_mod.sample_openai_chat_completions(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3.5-27B",
        num_samples=1,
        temperature=0.7,
        max_new_tokens=64,
    )
    cal_mod.sample_openai_chat_completions(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3.5-27B",
        num_samples=1,
        temperature=0.7,
        max_new_tokens=64,
        enable_thinking=False,
    )
    cal_mod.sample_openai_chat_completions(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3.5-27B",
        num_samples=1,
        temperature=0.7,
        max_new_tokens=64,
        enable_thinking=True,
    )
    cal_mod.sample_openai_chat_completions(
        [{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3.5-27B",
        num_samples=1,
        temperature=0.7,
        max_new_tokens=64,
        enable_thinking=False,
    )
    # Non-kwargs HTTP 400 must NOT be retried silently
    with pytest.raises(urllib.error.HTTPError):
        cal_mod.sample_openai_chat_completions(
            [{"role": "user", "content": "hi"}],
            base_url="http://127.0.0.1:8000/v1",
            model="Qwen/Qwen3.5-27B",
            num_samples=1,
            temperature=0.7,
            max_new_tokens=64,
            enable_thinking=False,
        )
    assert "chat_template_kwargs" not in cal_payloads[0]
    assert cal_payloads[1]["chat_template_kwargs"] == {"enable_thinking": False}
    assert cal_payloads[2]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" in cal_payloads[3]
    assert "chat_template_kwargs" not in cal_payloads[4]
    assert len(cal_payloads) == 6


def test_liger_kernel_auto_disable_guardrail() -> None:
    """`qwen3_5`, `qwen3_5_moe`, `gemma4`, `ForConditionalGeneration`, and `--disable-liger` skip Liger."""
    for mtype in ("qwen3_5", "qwen3_5_moe", "gemma4"):
        ok, reason = should_enable_liger_kernel(
            has_liger=True,
            disable_liger=False,
            model_config=SimpleNamespace(model_type=mtype, architectures=[]),
        )
        assert ok is False and reason is not None and mtype in reason

    ok_nested, _ = should_enable_liger_kernel(
        has_liger=True,
        disable_liger=False,
        model_config=SimpleNamespace(
            model_type="custom",
            text_config=SimpleNamespace(model_type="qwen3_5_text"),
            architectures=[],
        ),
    )
    assert ok_nested is False

    ok_arch, reason_arch = should_enable_liger_kernel(
        has_liger=True,
        disable_liger=False,
        model_config=SimpleNamespace(model_type="other_vlm", architectures=["SomeVlmForConditionalGeneration"]),
    )
    assert ok_arch is False and reason_arch is not None and "ForConditionalGeneration" in reason_arch

    ok_flag, reason_flag = should_enable_liger_kernel(
        has_liger=True,
        disable_liger=True,
        model_config=SimpleNamespace(model_type="qwen2", architectures=["Qwen2ForCausalLM"]),
    )
    assert ok_flag is False and reason_flag is not None and "--disable-liger" in reason_flag

    ok_qwen2, reason_qwen2 = should_enable_liger_kernel(
        has_liger=True,
        disable_liger=False,
        model_config=SimpleNamespace(model_type="qwen2", architectures=["Qwen2ForCausalLM"]),
    )
    assert ok_qwen2 is True and reason_qwen2 is None


def test_cpt_filter_tier_selects_tier1_and_fails_closed() -> None:
    """`--cpt-filter-tier` restricts Stage 2A CPT to the requested tier and fails closed when empty."""
    rows = [
        {"id": "1", "quality_tier": "tier1_verified", "text": "pub fn a() -> Int { 1 }"},
        {"id": "2", "quality_tier": "tier2_migrated", "text": "pub fn b() -> Int { 2 }"},
        {"id": "3", "quality_tier": "tier1_verified", "text": "pub fn c() -> Int { 3 }"},
    ]
    assert len(select_cpt_main_rows(rows, filter_tier=None)) == 3
    t1 = select_cpt_main_rows(rows, filter_tier="tier1_verified")
    assert [r["id"] for r in t1] == ["1", "3"]
    with pytest.raises(ValueError, match="selected 0 rows"):
        select_cpt_main_rows(rows, filter_tier="nonexistent_tier")


def test_sft_replay_mixing_preserves_think_blocks_and_decontam(tmp_path: Path) -> None:
    """SFT self-distillation replay preserves `<think>...</think>`, honors per-row flags, and runs decontam."""
    replay_path = tmp_path / "sft_self_distill_replay.jsonl"
    replay_rows = [
        {
            "id": "rep_think_inline",
            "enable_thinking": True,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is 12 * 13?"},
                {
                    "role": "assistant",
                    "content": "<think>\n12 * 10 = 120, 12 * 3 = 36, total 156.\n</think>\n\n156",
                },
            ],
        },
        {
            "id": "rep_think_reasoning_field",
            "enable_thinking": True,
            "messages": [
                {"role": "user", "content": "Explain binary search."},
                {
                    "role": "assistant",
                    "reasoning_content": "Recall O(log n) halving invariant.",
                    "content": "Binary search halves the sorted interval at each step.",
                },
            ],
        },
        {
            "id": "rep_direct",
            "enable_thinking": False,
            "messages": [
                {"role": "user", "content": 'Call tool `ping` with `host`="localhost".'},
                {"role": "assistant", "content": '{"tool": "ping", "arguments": {"host": "localhost"}}'},
            ],
        },
    ]
    replay_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in replay_rows) + "\n",
        encoding="utf-8",
    )

    loaded = load_sft_replay_examples(replay_path)
    assert len(loaded) == 3
    assert loaded[0]["enable_thinking"] is True
    assert "<think>\n12 * 10 = 120" in loaded[0]["messages"][-1]["content"]
    assert loaded[1]["enable_thinking"] is True
    assert "<think>\nRecall O(log n) halving invariant.\n</think>" in loaded[1]["messages"][-1]["content"]
    assert loaded[2]["enable_thinking"] is False

    moonbit_sft = [
        {
            "id": f"mb_{i}",
            "task_type": "docstring_to_code",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"write fn f{i}"},
                {"role": "assistant", "content": f"```moonbit\npub fn f{i}() -> Int {{ {i} }}\n```"},
            ],
        }
        for i in range(13)
    ]

    # Ratio 0.0 leaves MoonBit SFT untouched; ratio > 0 with empty replay fails closed!
    unmixed, tel_empty = mix_sft_with_replay(moonbit_sft, loaded, replay_ratio=0.0, seed=42)
    assert len(unmixed) == 13 and tel_empty == {}
    with pytest.raises(ValueError, match="requires at least 1 valid SFT replay"):
        mix_sft_with_replay(moonbit_sft, [], replay_ratio=0.35, seed=42)

    # Ratio 0.35 -> 13 * (0.35 / 0.65) = 7 replay rows -> 20 total (35.0% exact)
    mixed, tel = mix_sft_with_replay(moonbit_sft, loaded, replay_ratio=0.35, seed=42)
    assert len(mixed) == 20
    assert tel["moonbit_sft_count"] == 13
    assert tel["replay_selected_count"] == 7
    assert math.isclose(tel["effective_replay_ratio"], 0.35, abs_tol=1e-4)
    assert tel["replay_thinking_true_count"] + tel["replay_thinking_false_count"] == 7

    # Encode mixed dataset: thinking replay rows supervise full `<think>...</think>` + answer,
    # while non-thinking MoonBit rows mask empty `<think>\n\n</think>\n\n` as -100!
    tok = _Qwen35Tokenizer()
    encoded, skipped = HfPeftTrlProxyRunner._encode_sft_dataset_masked_chat(
        tok, mixed, max_seq_length=1024, default_enable_thinking=False
    )
    assert skipped == 0 and len(encoded) == 20
    supervised_texts = [
        tok.decode([t for t in row["labels"] if t != -100], skip_special_tokens=False)
        for row in encoded
    ]
    assert any("<think>\n12 * 10 = 120" in s and "</think>\n\n156" in s for s in supervised_texts)
    assert any("<think>\nRecall O(log n) halving invariant.\n</think>" in s for s in supervised_texts)
    mb_supervised = [s for s in supervised_texts if s.startswith("```moonbit\n")]
    assert len(mb_supervised) == 13
    assert all("<think>" not in s for s in mb_supervised)

    # Decontamination text collector includes ALL replay turns (including thinking content)
    decontam_texts = HfPeftTrlProxyRunner._collect_post_train_decontam_texts([], mixed, [], [])
    assert any("12 * 10 = 120" in t for t in decontam_texts)
    assert any('{"tool": "ping"' in t for t in decontam_texts)


def test_wise_ft_merge_lora_scale_numerical_scaling() -> None:
    """`scale_peft_lora_adapters` scales PEFT `scaling` dicts (and fallback `lora_B` params) accurately."""
    # 1. PEFT LoraLayer-style scaling dict
    layer1 = SimpleNamespace(scaling={"default": 2.0})
    layer2 = SimpleNamespace(scaling={"default": 1.0, "aux": 0.5})
    peft_with_scaling = SimpleNamespace(modules=lambda: [layer1, layer2])

    assert scale_peft_lora_adapters(peft_with_scaling, 1.0) == 0
    assert math.isclose(layer1.scaling["default"], 2.0)

    n_scaled = scale_peft_lora_adapters(peft_with_scaling, 0.7)
    assert n_scaled == 3
    assert math.isclose(layer1.scaling["default"], 1.4, rel_tol=1e-9)
    assert math.isclose(layer2.scaling["default"], 0.7, rel_tol=1e-9)
    assert math.isclose(layer2.scaling["aux"], 0.35, rel_tol=1e-9)

    # 2. Fallback lora_B parameter scaling when no `scaling` dict exists
    p_a = _FakeParam(value=4.0)
    p_b = _FakeParam(value=2.0)
    peft_fallback = SimpleNamespace(
        modules=lambda: [],
        named_parameters=lambda: [
            ("model.layers.0.self_attn.q_proj.lora_A.default.weight", p_a),
            ("model.layers.0.self_attn.q_proj.lora_B.default.weight", p_b),
        ],
    )
    assert scale_peft_lora_adapters(peft_fallback, 0.85) == 1
    assert math.isclose(p_a.data, 4.0)  # lora_A untouched
    assert math.isclose(p_b.data, 1.7, rel_tol=1e-9)  # lora_B scaled by 0.85

    with pytest.raises(ValueError, match="merge_lora_scale must be > 0.0"):
        scale_peft_lora_adapters(peft_with_scaling, 0.0)

    # 3. Fail-closed: scale != 1.0 with 0 matching scaling dicts or lora_B params MUST raise RuntimeError!
    empty_peft = SimpleNamespace(modules=lambda: [], named_parameters=lambda: [("weight", _FakeParam(value=1.0))])
    assert scale_peft_lora_adapters(empty_peft, 1.0) == 0
    with pytest.raises(RuntimeError, match="0 PEFT LoRA scaling entries"):
        scale_peft_lora_adapters(empty_peft, 0.7)


def test_merged_cache_dir_cpu_bf16_merge_wise_ft_and_cli_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """End-to-end offline mock verifying CPU BF16 merge, `--merged-cache-dir`, `--merge-lora-scale`,
    `--cpt-filter-tier`, `--sft-replay-jsonl`, Liger auto-disable, and 3-CLI flag parity.
    """
    import polars as pl
    from mbcorpus.export.proxy_eval import StageProxyMetrics

    # 1. Auxiliary VLM file preservation
    src_base = tmp_path / "src_base_qwen35"
    src_base.mkdir()
    (src_base / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    (src_base / "tokenizer_config.json").write_text('{"eos_token": "<|im_end|>"}\n', encoding="utf-8")
    (src_base / "preprocessor_config.json").write_text('{"processor_class": "Qwen3VLProcessor"}\n', encoding="utf-8")
    (src_base / "generation_config.json").write_text('{"eos_token_id": 248046}\n', encoding="utf-8")
    aux_out = tmp_path / "aux_merged"
    aux_out.mkdir()
    copied = _copy_auxiliary_model_files(str(src_base), aux_out, is_multimodal=True)
    assert "preprocessor_config.json" in copied and "generation_config.json" in copied

    # 2. Minimal staging dir with both tier1_verified and tier2_migrated CPT rows
    staging = tmp_path / "staging"
    for sub in ("cpt_permissive", "cpt_docs_cc_by_sa", "sft_permissive", "rl_verifiable"):
        (staging / sub).mkdir(parents=True)
    pl.DataFrame(
        [
            {
                "id": "cpt_t1",
                "repo_cluster_id": "c1",
                "assigned_stage": "cpt",
                "source_repo": "o/r",
                "source_version_or_sha": "1",
                "spdx_license": "Apache-2.0",
                "moonc_version": "1.0",
                "quality_tier": "tier1_verified",
                "sha256": "a" * 64,
                "text": "pub fn t1_only() -> Int { 1 }\n",
                "doc_type": "module_pack",
                "fim_spans": [],
                "token_count": 10,
            },
            {
                "id": "cpt_t2",
                "repo_cluster_id": "c1",
                "assigned_stage": "cpt",
                "source_repo": "o/r",
                "source_version_or_sha": "1",
                "spdx_license": "Apache-2.0",
                "moonc_version": "1.0",
                "quality_tier": "tier2_migrated",
                "sha256": "d" * 64,
                "text": "pub fn t2_legacy() -> Int { 2 }\n",
                "doc_type": "module_pack",
                "fim_spans": [],
                "token_count": 10,
            },
        ]
    ).write_parquet(staging / "cpt_permissive" / "train-00000-of-00001.parquet")
    pl.DataFrame(
        [
            {
                "id": "sft_1",
                "repo_cluster_id": "c1",
                "assigned_stage": "sft",
                "source_repo": "o/r",
                "source_version_or_sha": "1",
                "spdx_license": "Apache-2.0",
                "moonc_version": "1.0",
                "quality_tier": "tier1_verified",
                "sha256": "b" * 64,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "pub fn f() -> Int { 1 }"},
                ],
                "task_type": "docstring_to_code",
                "compile_verified": True,
                "test_verified": False,
            }
        ]
    ).write_parquet(staging / "sft_permissive" / "train-00000-of-00001.parquet")
    pl.DataFrame(
        [
            {
                "id": "rl_val_1",
                "repo_cluster_id": "c2",
                "assigned_stage": "rl",
                "source_repo": "o/r2",
                "source_version_or_sha": "1",
                "spdx_license": "Apache-2.0",
                "moonc_version": "1.0",
                "quality_tier": "tier1_verified",
                "sha256": "c" * 64,
                "rl_subsplit": "rl_val",
                "prompt": [{"role": "user", "content": "solve"}],
                "reference_solution": "pub fn g() -> Int { 2 }",
                "scaffold_files": [],
                "target_file": "impl.mbt",
                "public_tests": "",
                "hidden_tests": "",
                "expected_test_count": 1,
                "reward_model": {"style": "rule", "ground_truth": {"task_id": "rl_val_1"}},
            }
        ]
    ).write_parquet(staging / "rl_verifiable" / "validation-00000-of-00001.parquet")

    replay_jsonl = tmp_path / "replay.jsonl"
    replay_jsonl.write_text(
        json.dumps(
            {
                "id": "r1",
                "enable_thinking": True,
                "messages": [
                    {"role": "user", "content": "2+2?"},
                    {"role": "assistant", "content": "<think>\n2+2=4\n</think>\n\n4"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    load_calls: list[tuple[str | None, Any, bool | None]] = []
    seen_ta_liger: list[bool] = []
    seen_merge_scaling: list[float] = []

    class _FakeMergedModel:
        def __init__(self, base_path: str) -> None:
            self.base_path = base_path
            self.config = SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
            )
            self.generation_config = SimpleNamespace(eos_token_id=248046)

        def save_pretrained(self, out_dir: str) -> None:
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")

    class _FakeBase:
        def __init__(self, model_path: str, is_4bit: bool) -> None:
            self.model_path = model_path
            self.is_loaded_in_4bit = is_4bit
            self.config = SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
            )
            self.generation_config = SimpleNamespace(eos_token_id=248046)
            self.model = SimpleNamespace(language_model=SimpleNamespace(layers=[]), visual=object())
            self.mtp = object()

        def parameters(self) -> list[Any]:
            return [SimpleNamespace(requires_grad=False)]

    class _FakePeft:
        def __init__(self, base: _FakeBase, adapter_dir: str = "") -> None:
            self.base = base
            self.adapter_dir = adapter_dir
            self.config = base.config
            self.generation_config = base.generation_config
            self._lora_layer = SimpleNamespace(scaling={"default": 2.0})

        def modules(self) -> list[Any]:
            return [self._lora_layer]

        def parameters(self) -> list[Any]:
            return [SimpleNamespace(requires_grad=True)]

        def save_pretrained(self, out_dir: str) -> None:
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")

        def merge_and_unload(self) -> _FakeMergedModel:
            assert self.base.is_loaded_in_4bit is False, "MUST NOT merge LoRA into 4-bit quantized base!"
            seen_merge_scaling.append(float(self._lora_layer.scaling["default"]))
            return _FakeMergedModel(self.base.model_path)

    class _FakeTok(_Qwen35Tokenizer):
        def __call__(self, texts: Any, **kwargs: Any) -> dict[str, Any]:
            if isinstance(texts, str):
                e = self.encode(texts)
                return {"input_ids": e, "attention_mask": [1] * len(e)}
            ids = [self.encode(t) for t in texts]
            return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}

        def save_pretrained(self, out_dir: str) -> None:
            (Path(out_dir) / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")

    class _FakeTA:
        def __init__(self, *, use_liger_kernel: bool = False, **kwargs: Any) -> None:
            seen_ta_liger.append(bool(use_liger_kernel))
            self.kwargs = kwargs

    class _FakeTrainer:
        def __init__(self, **kwargs: Any) -> None:
            self.model = kwargs["model"]

        def train(self, **kwargs: Any) -> None:
            return None

    fake_torch = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            is_bf16_supported=lambda: True,
            get_device_capability=lambda idx: (8, 0),
            synchronize=lambda: None,
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        ),
    )
    fake_tf = SimpleNamespace(
        set_seed=lambda s: None,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeTok()),
        AutoConfig=SimpleNamespace(
            from_pretrained=lambda *a, **kw: SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
            )
        ),
        DataCollatorForSeq2Seq=lambda **kw: object(),
        TrainingArguments=_FakeTA,
        Trainer=_FakeTrainer,
    )
    fake_peft = SimpleNamespace(
        LoraConfig=lambda **kw: SimpleNamespace(**kw),
        get_peft_model=lambda base, cfg: _FakePeft(base),
        PeftModel=SimpleNamespace(
            from_pretrained=lambda base, d, is_trainable=False: _FakePeft(base, d)
        ),
    )
    fake_datasets = SimpleNamespace(
        Dataset=SimpleNamespace(from_list=lambda rows: rows, from_dict=lambda d: d)
    )

    monkeypatch.setattr(
        proxy_eval,
        "_require_gpu_ml_stack",
        lambda need_trl=False: {
            "torch": fake_torch,
            "transformers": fake_tf,
            "peft": fake_peft,
            "datasets": fake_datasets,
            "trl": None,
        },
    )
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **kw: object() if name == "liger_kernel" else orig_find_spec(name, *a, **kw),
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
    ) -> _FakeBase:
        eff_4bit = self.config.load_in_4bit if load_in_4bit_override is None else bool(load_in_4bit_override)
        load_calls.append((model_path_override or self.config.base_model, dev_map, eff_4bit))
        return _FakeBase(model_path_override or self.config.base_model, eff_4bit)

    monkeypatch.setattr(HfPeftTrlProxyRunner, "_load_base_model", _mock_load_base)
    monkeypatch.setattr(HfPeftTrlProxyRunner, "compute_conditional_val_ppl", lambda self, m, tok, vp: 2.0)
    monkeypatch.setattr(
        HfPeftTrlProxyRunner,
        "_eval_stage_with_fast_backend",
        lambda self, *, stage, checkpoint_id, val_ppl, **kw: StageProxyMetrics(
            stage=stage,
            checkpoint_id=checkpoint_id,
            val_ppl=val_ppl,
            compile_at_1=0.5,
            strict_compile_at_1=0.5,
            pass_at_1=0.3,
            by_benchmark={"humaneval": {"total_tasks": 1, "pass_at_1": 0.3}},
        ),
    )

    out_dir = tmp_path / "drive_out"
    merged_cache = tmp_path / "fast_local_merged"
    runner = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="Qwen/Qwen3.5-27B",
            load_in_4bit=True,
            merge_cpt_before_sft=True,
            merged_cache_dir=merged_cache,
            merge_lora_scale=0.7,
            cpt_filter_tier="tier1_verified",
            sft_replay_jsonl=replay_jsonl,
            sft_replay_ratio=0.5,
            cpt_max_steps=2,
            sft_max_steps=2,
            rlvr_max_steps=0,
            use_vllm_eval=False,
            skip_post_train_decontam=True,
        )
    )
    dummy_task = HoldoutBenchmarkTask(
        benchmark="humaneval",
        task_id="humaneval/0",
        original_id="0",
        raw_prompt="pub fn f() -> Int {",
        raw_tests="test { assert_eq(f(), 1) }",
        adapted_1_0_tests="test { assert_eq(f(), 1) }",
        expected_test_count=1,
    )
    verdict = runner.run(staging, out_dir, holdout_tasks=[dummy_task], pool=SimpleNamespace())  # type: ignore[arg-type]

    assert ("Qwen/Qwen3.5-27B", "cpu", False) in load_calls
    assert seen_merge_scaling and math.isclose(seen_merge_scaling[0], 1.4, rel_tol=1e-6)
    merged_meta = json.loads((merged_cache / "cpt_merged" / "merged_complete.json").read_text(encoding="utf-8"))
    assert math.isclose(merged_meta["merge_lora_scale"], 0.7, rel_tol=1e-6)
    assert not (out_dir / "checkpoints" / "cpt_merged").exists()
    assert seen_ta_liger and all(flag is False for flag in seen_ta_liger)
    assert verdict.sft_replay_telemetry["replay_selected_count"] == 1
    assert verdict.sft_replay_telemetry["replay_thinking_true_count"] == 1

    # Fail-closed E2E check: merge_lora_scale != 1.0 with 0 scalable LoRA entries must raise and NOT write merged_complete.json
    unscalable_cache = tmp_path / "unscalable_merged_cache"
    unscalable_out = tmp_path / "unscalable_out"
    (unscalable_out / "checkpoints" / "plus_cpt").mkdir(parents=True)
    (unscalable_out / "checkpoints" / "plus_cpt" / "adapter_config.json").write_text('{"peft_type": "LORA"}\n', encoding="utf-8")
    (unscalable_out / "checkpoints" / "plus_cpt" / "stage_completed.json").write_text('{"completed": true}\n', encoding="utf-8")

    class _EmptyAdapterPeft(_FakePeft):
        def modules(self) -> list[Any]:
            return []

        def named_parameters(self) -> list[Any]:
            return []

    fake_peft.PeftModel = SimpleNamespace(
        from_pretrained=lambda base, d, is_trainable=False: _EmptyAdapterPeft(base, d)
    )
    runner_fail_merge = HfPeftTrlProxyRunner(
        ProxyTrainingConfig(
            base_model="Qwen/Qwen3.5-27B",
            load_in_4bit=True,
            merge_cpt_before_sft=True,
            merged_cache_dir=unscalable_cache,
            merge_lora_scale=0.75,
            cpt_max_steps=2,
            sft_max_steps=2,
            rlvr_max_steps=0,
            use_vllm_eval=False,
            skip_post_train_decontam=True,
        )
    )
    with pytest.raises(RuntimeError, match="0 PEFT LoRA scaling entries"):
        runner_fail_merge.run(staging, unscalable_out, holdout_tasks=[dummy_task], pool=SimpleNamespace())  # type: ignore[arg-type]
    assert not (unscalable_cache / "cpt_merged" / "merged_complete.json").exists()

    # 3. _mirror_to_drive ignores cpt_merged/sft_merged & 3-CLI tri-state flag parity
    colab_mod = _load_script_module("scripts/run_colab_7b8b_eval.py", "run_colab_qwen35_af_test")
    proxy_script = _load_script_module("scripts/run_proxy_ablation.py", "run_proxy_qwen35_af_test")
    run_src = tmp_path / "run_out"
    (run_src / "checkpoints" / "plus_sft").mkdir(parents=True)
    (run_src / "checkpoints" / "plus_sft" / "adapter_config.json").write_text("{}\n", encoding="utf-8")
    (run_src / "checkpoints" / "sft_merged").mkdir(parents=True)
    (run_src / "checkpoints" / "sft_merged" / "model.safetensors").write_text("54gb", encoding="utf-8")
    drive_dst = tmp_path / "drive_mirror"
    colab_mod._mirror_to_drive(run_src, drive_dst)
    assert (drive_dst / "checkpoints" / "plus_sft" / "adapter_config.json").is_file()
    assert not (drive_dst / "checkpoints" / "sft_merged").exists()

    flags = [
        "--merged-cache-dir",
        str(merged_cache),
        "--merge-lora-scale",
        "0.85",
        "--disable-liger",
        "--enable-thinking",
        "--cpt-filter-tier",
        "tier1_verified",
        "--sft-replay-jsonl",
        str(replay_jsonl),
        "--sft-replay-ratio",
        "0.35",
    ]
    cli_args = build_cli_parser().parse_args(["proxy-eval"] + flags)
    proxy_args = proxy_script.build_parser().parse_args(flags)
    colab_args = colab_mod.build_parser().parse_args(flags)
    for parsed in (cli_args, proxy_args, colab_args):
        assert parsed.merged_cache_dir == str(merged_cache)
        assert math.isclose(parsed.merge_lora_scale, 0.85)
        assert parsed.disable_liger is True
        assert parsed.enable_thinking is True
        assert parsed.cpt_filter_tier == "tier1_verified"
        assert parsed.sft_replay_jsonl == str(replay_jsonl)
        assert math.isclose(parsed.sft_replay_ratio, 0.35)

    # Verify tri-state default (None) and explicit --no-enable-thinking (False) across all 3 CLIs
    assert build_cli_parser().parse_args(["proxy-eval"]).enable_thinking is None
    assert proxy_script.build_parser().parse_args([]).enable_thinking is None
    assert colab_mod.build_parser().parse_args([]).enable_thinking is None
    assert build_cli_parser().parse_args(["proxy-eval", "--no-enable-thinking"]).enable_thinking is False
    assert proxy_script.build_parser().parse_args(["--no-enable-thinking"]).enable_thinking is False
    assert colab_mod.build_parser().parse_args(["--no-enable-thinking"]).enable_thinking is False


def test_eval_general_retention_mock_e2e_and_drop_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify `scripts/eval_general_retention.py` 20 probes, bounded Python subprocess, thinking check, and <=1.5pp gate."""
    ret_mod = _load_script_module("scripts/eval_general_retention.py", "eval_general_retention_test")

    probes = ret_mod.build_builtin_general_probes()
    assert len(probes) == 20
    cats = [p["category"] for p in probes]
    assert cats.count("tool_calling") == 7
    assert cats.count("reasoning") == 7
    assert cats.count("format_and_multilang") == 6

    # Mock Python HumanEval tasks (pass + fail + timeout)
    he_tasks = [
        {
            "task_id": "HumanEval/0",
            "prompt": "from typing import List\n\ndef add_one(xs: List[int]) -> List[int]:\n",
            "test": "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n",
            "entry_point": "add_one",
        },
        {
            "task_id": "HumanEval/1",
            "prompt": "def always_zero() -> int:\n",
            "test": "def check(candidate):\n    assert candidate() == 0\n",
            "entry_point": "always_zero",
        },
    ]

    def _perfect_sampler(messages: list[dict[str, str]]) -> str:
        u = messages[-1]["content"]
        if "add_one" in u:
            return "<think>\nAdd 1 to each item.\n</think>\n\n```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```"
        if "always_zero" in u:
            return "    return 0\n"
        if "get_weather" in u:
            return '{"tool": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}'
        if "run_sql" in u:
            return '{"tool": "run_sql", "arguments": {"table": "orders", "limit": 25}}'
        if "create_event" in u:
            return '{"tool": "create_event", "arguments": {"title": "Design Review", "duration_minutes": 45}}'
        if "search_files" in u:
            return '{"tool": "search_files", "arguments": {"pattern": "*.py", "recursive": true}}'
        if "http_request" in u:
            return '{"tool": "http_request", "arguments": {"method": "POST", "retries": 3}}'
        if "convert_currency" in u:
            return '{"tool": "convert_currency", "arguments": {"amount": 250, "from": "USD", "to": "EUR"}}'
        if "tag_issue" in u:
            return '{"tool": "tag_issue", "arguments": {"issue_id": 42, "labels": ["bug", "p0"]}}'
        if "240 km" in u:
            return "ANSWER: 2"
        if "C(10, 3)" in u:
            return "ANSWER: 120"
        if "(2^10) mod 7" in u:
            return "ANSWER: 2"
        if "17 * 23 - 19" in u:
            return "ANSWER: 372"
        if "(P and not Q)" in u:
            return "ANSWER: True"
        if "increased by 25%" in u:
            return "ANSWER: 80"
        if "lcm(18, 24)" in u:
            return "ANSWER: 72"
        if "sum_even" in u:
            return "```rust\npub fn sum_even(xs: &[i64]) -> i64 { xs.iter().copied().filter(|x| x % 2 == 0).sum() }\n```"
        if "uniqueSorted" in u:
            return "```ts\nexport function uniqueSorted(nums: number[]): number[] { return Array.from(new Set(nums)).sort((a, b) => a - b); }\n```"
        if "employees" in u:
            return "```sql\nSELECT dept, COUNT(*) FROM employees GROUP BY dept HAVING COUNT(*) > 5;\n```"
        if "is_anagram" in u:
            return "```python\ndef is_anagram(a: str, b: str) -> bool:\n    return sorted(a.replace(' ', '').lower()) == sorted(b.replace(' ', '').lower())\n```"
        if "flatten_once" in u:
            return "```python\ndef flatten_once(nested: list[list[int]]) -> list[int]:\n    return [x for sub in nested for x in sub]\n```"
        if "2^8" in u:
            return "<think>\n2^8 = 256.\n</think>\n\nANSWER: 256"
        return ""

    base_report, _ = ret_mod.evaluate_general_retention(
        sample_fn=_perfect_sampler,
        humaneval_tasks=he_tasks,
        enable_thinking=True,
        concurrency=2,
        exec_timeout_sec=5.0,
        model_label="Qwen/Qwen3.5-27B-base",
    )
    assert base_report["python_humaneval"]["passed"] == 2
    assert base_report["python_humaneval"]["pass_at_1"] == 1.0
    assert base_report["general_probes"]["passed"] == 20
    assert base_report["general_probes"]["pass_rate"] == 1.0

    base_path = tmp_path / "base_retention.json"
    base_path.write_text(json.dumps(base_report, indent=2) + "\n", encoding="utf-8")

    # Degraded candidate (breaks always_zero & bleeds MoonBit syntax into Rust probe) must fail <=1.5pp gate
    def _degraded_sampler(messages: list[dict[str, str]]) -> str:
        u = messages[-1]["content"]
        if "always_zero" in u:
            return "    return 999\n"
        if "sum_even" in u:
            return "///|\npub fn sum_even(xs : Array[Int]) -> Int { 0 }\n"
        if "2^8" in u:
            return "ANSWER: 256"  # Missing <think> when enable_thinking=True!
        return _perfect_sampler(messages)

    deg_report, _ = ret_mod.evaluate_general_retention(
        sample_fn=_degraded_sampler,
        humaneval_tasks=he_tasks,
        enable_thinking=True,
        concurrency=2,
        exec_timeout_sec=5.0,
        baseline_report_path=base_path,
        max_drop_pp=1.5,
        model_label="Qwen/Qwen3.5-27B-degraded",
    )
    assert deg_report["python_humaneval"]["passed"] == 1
    assert deg_report["general_probes"]["passed"] == 18  # failed rust bleed + missing <think>
    assert deg_report["retention_gate"]["passed_retention_gate"] is False
    assert deg_report["retention_gate"]["python_humaneval_delta_pp"] == -50.0

    # Verify HTTP client passes chat_template_kwargs.enable_thinking and retries on HTTP 400
    seen_req: list[dict[str, Any]] = []

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"reasoning_content": "step1", "content": "ANSWER: 256"}}]}
            ).encode("utf-8")

    def _fake_open(req: Any, timeout: float = 120.0) -> _FakeResp:
        body = json.loads(req.data.decode("utf-8"))
        seen_req.append(body)
        if len(seen_req) == 2 and "chat_template_kwargs" in body:
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "Unrecognized request argument: chat_template_kwargs"}'),
            )
        return _FakeResp()

    monkeypatch.setattr(ret_mod.urllib.request, "urlopen", _fake_open)
    # Default omits chat_template_kwargs
    out_def = ret_mod.query_openai_chat(
        [{"role": "user", "content": "2^8?"}],
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3.5-27B",
    )
    assert "<think>\nstep1\n</think>\n\nANSWER: 256" == out_def
    assert "chat_template_kwargs" not in seen_req[0]

    # Explicit enable_thinking=True injects chat_template_kwargs and retries on kwargs-related HTTP 400
    out = ret_mod.query_openai_chat(
        [{"role": "user", "content": "2^8?"}],
        base_url="http://127.0.0.1:8000/v1",
        model="Qwen/Qwen3.5-27B",
        enable_thinking=True,
    )
    assert "<think>\nstep1\n</think>\n\nANSWER: 256" == out
    assert seen_req[1]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" not in seen_req[2]
