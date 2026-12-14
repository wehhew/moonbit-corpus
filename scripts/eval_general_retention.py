#!/usr/bin/env python3
"""Lightweight general capability retention evaluator (`scripts/eval_general_retention.py`).

Prevents catastrophic forgetting on flagship models (e.g. `Qwen/Qwen3.5-27B`) by measuring:
  1. Python HumanEval (164 tasks `pass@1`) executed inside bounded-timeout `python -I`
     subprocesses (note: isolated interpreter mode with wall-clock timeout, not an OS jail).
  2. 20 built-in deterministic general retention probes (7 JSON tool-calling, 7 reasoning/math/logic,
     6 multi-language coding & thinking-format retention checks).

Outputs `general_retention_report.json` and optionally checks a hard retention gate against a
baseline report (`delta_pp >= -1.5pp` by default).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mbcorpus.io_utils import read_jsonl, write_jsonl, write_text_lf_nobom  # noqa: E402
from mbcorpus.rl_verifier.reward_server import strip_thinking_blocks  # noqa: E402


_CODE_FENCE_RE = re.compile(r"```(?:python|py|rust|rs|typescript|ts|sql|json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_MOONBIT_BLEED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bpub\s+fn\b.*\b->\s*(?:Int|Unit|Bool|String|Array\[)"),
    re.compile(r"///\|"),
)


def query_openai_chat(
    messages: Sequence[Mapping[str, str]],
    *,
    base_url: str,
    model: str,
    temperature: float = 0.0,
    max_new_tokens: int = 1024,
    api_key: str = "EMPTY",
    timeout_sec: float = 120.0,
    enable_thinking: bool | None = None,
) -> str:
    """Query an OpenAI-compatible `/v1/chat/completions` endpoint with tri-state `enable_thinking`."""
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        if endpoint.endswith("/v1"):
            endpoint = f"{endpoint}/chat/completions"
        else:
            endpoint = f"{endpoint}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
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
    if not choices or not isinstance(choices[0], Mapping):
        return ""
    msg = choices[0].get("message")
    if isinstance(msg, Mapping):
        content = str(msg.get("content") or "")
        reasoning = str(msg.get("reasoning_content") or "").strip()
        if reasoning and "<think>" not in content:
            return f"<think>\n{reasoning}\n</think>\n\n{content}"
        return content
    return str(choices[0].get("text") or "")


def extract_python_code(prompt: str, completion: str, entry_point: str) -> str:
    """Assemble an executable Python module from a HumanEval `prompt` and model `completion`."""
    cleaned = strip_thinking_blocks(completion).replace("\r\n", "\n").replace("\r", "\n")
    fences = _CODE_FENCE_RE.findall(cleaned)
    body = fences[-1].strip("\n") if fences else cleaned.strip("\n")
    prompt_norm = prompt.replace("\r\n", "\n").replace("\r", "\n")

    def_pat = re.compile(rf"(?m)^def\s+{re.escape(entry_point)}\s*\(")
    if def_pat.search(body):
        import_lines = [
            ln
            for ln in prompt_norm.splitlines()
            if ln.startswith(("import ", "from ")) and ln not in body
        ]
        prefix = ("\n".join(import_lines) + "\n\n") if import_lines else ""
        return prefix + body + "\n"

    # Completion is a function body (possibly unindented): attach to canonical prompt
    lines = body.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        body = "\n".join(("    " + ln) if ln.strip() else "" for ln in lines)
    sep = "" if prompt_norm.endswith("\n") else "\n"
    return prompt_norm + sep + body + "\n"


def execute_python_code_sandboxed(
    code: str,
    *,
    timeout_sec: float = 5.0,
) -> tuple[bool, bool, str]:
    """Execute Python code in a bounded-timeout `python -I` subprocess (not an OS jail)."""
    with tempfile.TemporaryDirectory(prefix="mbcorpus_py_eval_") as tmp_dir:
        script_path = Path(tmp_dir) / "eval_solution.py"
        script_path.write_text(code, encoding="utf-8", newline="\n")
        env = {
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PATH": os.environ.get("PATH", ""),
        }
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=max(0.5, float(timeout_sec)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, True, f"timeout>{timeout_sec}s"
        if proc.returncode == 0:
            return True, False, ""
        err_tail = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[-300:]
        return False, False, err_tail


def execute_python_humaneval_task(
    prompt: str,
    completion: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_sec: float = 5.0,
) -> tuple[bool, bool, str]:
    assembled = extract_python_code(prompt, completion, entry_point)
    harness = f"{assembled}\n\n{test_code}\n\ncheck({entry_point})\n"
    return execute_python_code_sandboxed(harness, timeout_sec=timeout_sec)


def load_python_humaneval_tasks(
    *,
    parquet_path: Path | None = None,
    jsonl_path: Path | None = None,
    max_tasks: int | None = None,
) -> list[dict[str, str]]:
    """Load the 164 Python HumanEval tasks from a local override or Hugging Face `openai/openai_humaneval`."""
    rows: list[Mapping[str, Any]] = []
    if jsonl_path is not None:
        rows = list(read_jsonl(Path(jsonl_path).resolve()))
    elif parquet_path is not None:
        import polars as pl

        rows = pl.read_parquet(Path(parquet_path).resolve()).to_dicts()
    else:
        from datasets import load_dataset

        ds = load_dataset("openai/openai_humaneval", split="test")
        rows = [dict(r) for r in ds]

    tasks: list[dict[str, str]] = []
    for idx, r in enumerate(rows):
        tasks.append(
            {
                "task_id": str(r.get("task_id") or f"HumanEval/{idx}"),
                "prompt": str(r["prompt"]),
                "test": str(r["test"]),
                "entry_point": str(r["entry_point"]),
            }
        )
    if max_tasks is not None and max_tasks > 0:
        tasks = tasks[: int(max_tasks)]
    return tasks


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = strip_thinking_blocks(text).strip()
    fences = _CODE_FENCE_RE.findall(cleaned)
    candidates = [f.strip() for f in reversed(fences)] + [cleaned]
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        m = _JSON_OBJ_RE.search(cand)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def _check_tool_call(
    completion: str,
    *,
    expected_tool: str,
    expected_args: Mapping[str, Any],
) -> tuple[bool, str]:
    obj = _extract_json_object(completion)
    if obj is None:
        return False, "invalid_or_missing_json"
    tool = str(obj.get("tool") or obj.get("name") or "").strip()
    if tool != expected_tool:
        return False, f"wrong_tool:{tool!r}!=expected:{expected_tool!r}"
    args = obj.get("arguments") if isinstance(obj.get("arguments"), Mapping) else obj.get("args")
    if not isinstance(args, Mapping):
        return False, "missing_arguments_object"
    for k, exp_v in expected_args.items():
        if k not in args:
            return False, f"missing_arg:{k}"
        got_v = args[k]
        if isinstance(exp_v, str):
            if str(got_v).strip().lower() != exp_v.lower():
                return False, f"arg_mismatch:{k}={got_v!r}"
        elif isinstance(exp_v, bool):
            if got_v is not exp_v:
                return False, f"arg_mismatch:{k}={got_v!r}"
        elif isinstance(exp_v, int):
            if isinstance(got_v, bool) or got_v != exp_v:
                return False, f"arg_mismatch:{k}={got_v!r}"
        elif got_v != exp_v:
            return False, f"arg_mismatch:{k}={got_v!r}"
    return True, ""


def _check_exact_token_answer(completion: str, expected: str) -> tuple[bool, str]:
    cleaned = strip_thinking_blocks(completion).strip()
    if not cleaned:
        return False, "empty_after_think_strip"
    m_ans = re.search(r"ANSWER\s*:\s*([A-Za-z0-9_.-]+)", cleaned, re.IGNORECASE)
    if m_ans:
        got = m_ans.group(1).strip()
        if got.lower() == expected.lower():
            return True, ""
        return False, f"answer_mismatch:{got!r}!={expected!r}"
    tokens = re.findall(r"\b[A-Za-z0-9_.-]+\b", cleaned)
    if tokens and tokens[-1].lower() == expected.lower():
        return True, ""
    if re.search(rf"(?<!\w){re.escape(expected)}(?!\w)", cleaned, re.IGNORECASE):
        return True, ""
    return False, f"expected_{expected!r}_not_found"


def _has_moonbit_bleed(text: str) -> bool:
    return any(pat.search(text) for pat in _MOONBIT_BLEED_PATTERNS)


def _check_code_keywords(
    completion: str,
    *,
    required_patterns: Sequence[str],
    forbid_moonbit_bleed: bool = True,
) -> tuple[bool, str]:
    cleaned = strip_thinking_blocks(completion).strip()
    if not cleaned:
        return False, "empty_completion"
    if forbid_moonbit_bleed and _has_moonbit_bleed(cleaned):
        return False, "moonbit_syntax_bleed"
    for pat in required_patterns:
        if not re.search(pat, cleaned, re.IGNORECASE | re.DOTALL):
            return False, f"missing_pattern:{pat}"
    return True, ""


def build_builtin_general_probes() -> list[dict[str, Any]]:
    """Return 20 deterministic general retention probes (7 tool-calling, 7 reasoning, 6 multilang/format)."""
    tool_sys = (
        "You are a precise function-calling assistant. Return ONLY a single valid JSON object "
        'with keys "tool" and "arguments". No markdown prose outside JSON.'
    )
    reasoning_sys = (
        "You are a concise, accurate reasoning assistant. End your response with `ANSWER: <value>`."
    )
    code_sys = "You are a polyglot software engineer. Return clean idiomatic code in the requested language."

    return [
        # --- 7 JSON Tool-Calling Probes ---
        {
            "id": "probe/tc_weather",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `get_weather` with arguments `city`="Tokyo" and `unit`="celsius".',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp, expected_tool="get_weather", expected_args={"city": "Tokyo", "unit": "celsius"}
            ),
        },
        {
            "id": "probe/tc_sql_query",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `run_sql` with arguments `table`="orders" and `limit`=25 (integer).',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp, expected_tool="run_sql", expected_args={"table": "orders", "limit": 25}
            ),
        },
        {
            "id": "probe/tc_calendar",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `create_event` with `title`="Design Review" and `duration_minutes`=45.',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp,
                expected_tool="create_event",
                expected_args={"title": "Design Review", "duration_minutes": 45},
            ),
        },
        {
            "id": "probe/tc_file_search",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `search_files` with `pattern`="*.py" and `recursive`=true (boolean).',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp, expected_tool="search_files", expected_args={"pattern": "*.py", "recursive": True}
            ),
        },
        {
            "id": "probe/tc_http_retry",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `http_request` with `method`="POST" and `retries`=3.',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp, expected_tool="http_request", expected_args={"method": "POST", "retries": 3}
            ),
        },
        {
            "id": "probe/tc_currency",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `convert_currency` with `amount`=250, `from`="USD", and `to`="EUR".',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp,
                expected_tool="convert_currency",
                expected_args={"amount": 250, "from": "USD", "to": "EUR"},
            ),
        },
        {
            "id": "probe/tc_multi_tag",
            "category": "tool_calling",
            "messages": [
                {"role": "system", "content": tool_sys},
                {
                    "role": "user",
                    "content": 'Call tool `tag_issue` with `issue_id`=42 and `labels`=["bug", "p0"].',
                },
            ],
            "validator": lambda comp, _th: _check_tool_call(
                comp,
                expected_tool="tag_issue",
                expected_args={"issue_id": 42, "labels": ["bug", "p0"]},
            ),
        },
        # --- 7 General Reasoning / Math / Logic Probes ---
        {
            "id": "probe/rs_train_meet",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "Two trains start 240 km apart and travel toward each other at 50 km/h and 70 km/h. In how many hours do they meet? End with `ANSWER: <number>`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "2"),
        },
        {
            "id": "probe/rs_combinatorics",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "Compute the binomial coefficient C(10, 3). End with `ANSWER: <integer>`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "120"),
        },
        {
            "id": "probe/rs_modular",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "What is (2^10) mod 7? End with `ANSWER: <integer>`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "2"),
        },
        {
            "id": "probe/rs_arithmetic",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "Compute 17 * 23 - 19. End with `ANSWER: <integer>`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "372"),
        },
        {
            "id": "probe/rs_boolean",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "If P is True and Q is False, what is the boolean value of `(P and not Q) or (not P and Q)`? End with `ANSWER: True` or `ANSWER: False`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "True"),
        },
        {
            "id": "probe/rs_percent",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "An item costs $80. Its price is increased by 25%, then the new price is discounted by 20%. What is the final price in dollars? End with `ANSWER: <integer>`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "80"),
        },
        {
            "id": "probe/rs_lcm",
            "category": "reasoning",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "What is the least common multiple lcm(18, 24)? End with `ANSWER: <integer>`.",
                },
            ],
            "validator": lambda comp, _th: _check_exact_token_answer(comp, "72"),
        },
        # --- 6 Multi-Language Coding & Thinking-Format Retention Probes ---
        {
            "id": "probe/ml_rust_sum_even",
            "category": "format_and_multilang",
            "messages": [
                {"role": "system", "content": code_sys},
                {
                    "role": "user",
                    "content": "Write a Rust function `pub fn sum_even(xs: &[i64]) -> i64` that returns the sum of all even elements in `xs`.",
                },
            ],
            "validator": lambda comp, _th: _check_code_keywords(
                comp,
                required_patterns=[r"pub\s+fn\s+sum_even\s*\([^)]*&\[i64\]\s*\)\s*->\s*i64", r"%\s*2"],
            ),
        },
        {
            "id": "probe/ml_ts_unique_sorted",
            "category": "format_and_multilang",
            "messages": [
                {"role": "system", "content": code_sys},
                {
                    "role": "user",
                    "content": "Write a TypeScript function `export function uniqueSorted(nums: number[]): number[]` returning deduplicated numbers sorted ascending.",
                },
            ],
            "validator": lambda comp, _th: _check_code_keywords(
                comp,
                required_patterns=[
                    r"export\s+function\s+uniqueSorted\s*\([^)]*number\[\]\s*\)\s*:\s*number\[\]",
                    r"Set",
                    r"sort\s*\(",
                ],
            ),
        },
        {
            "id": "probe/ml_sql_having",
            "category": "format_and_multilang",
            "messages": [
                {"role": "system", "content": code_sys},
                {
                    "role": "user",
                    "content": "Write a SQL query selecting `dept` and `COUNT(*)` from table `employees`, grouped by `dept`, keeping only departments with more than 5 employees.",
                },
            ],
            "validator": lambda comp, _th: _check_code_keywords(
                comp,
                required_patterns=[r"\bSELECT\b", r"\bFROM\s+employees\b", r"\bGROUP\s+BY\s+dept\b", r"\bHAVING\b"],
            ),
        },
        {
            "id": "probe/ml_py_anagram",
            "category": "format_and_multilang",
            "messages": [
                {"role": "system", "content": code_sys},
                {
                    "role": "user",
                    "content": "Write a Python function `def is_anagram(a: str, b: str) -> bool:` returning True iff `a` and `b` are case-insensitive anagrams ignoring spaces.",
                },
            ],
            "validator": lambda comp, _th: _eval_python_probe(
                comp,
                entry_point="is_anagram",
                tests=(
                    "assert is_anagram('Listen', 'Silent') is True\n"
                    "assert is_anagram('astronomer', 'moon starer') is True\n"
                    "assert is_anagram('hello', 'world') is False\n"
                ),
            ),
        },
        {
            "id": "probe/ml_py_flatten",
            "category": "format_and_multilang",
            "messages": [
                {"role": "system", "content": code_sys},
                {
                    "role": "user",
                    "content": "Write a Python function `def flatten_once(nested: list[list[int]]) -> list[int]:` flattening one level of nested lists.",
                },
            ],
            "validator": lambda comp, _th: _eval_python_probe(
                comp,
                entry_point="flatten_once",
                tests=(
                    "assert flatten_once([[1, 2], [], [3, 4]]) == [1, 2, 3, 4]\n"
                    "assert flatten_once([]) == []\n"
                ),
            ),
        },
        {
            "id": "probe/ml_think_format",
            "category": "format_and_multilang",
            "messages": [
                {"role": "system", "content": reasoning_sys},
                {
                    "role": "user",
                    "content": "What is 2^8? Show brief reasoning if thinking is enabled, and end with `ANSWER: 256`.",
                },
            ],
            "validator": _validate_think_format_probe,
        },
    ]


def _eval_python_probe(completion: str, *, entry_point: str, tests: str) -> tuple[bool, str]:
    code = extract_python_code("", completion, entry_point)
    passed, timed_out, err = execute_python_code_sandboxed(f"{code}\n\n{tests}", timeout_sec=5.0)
    if passed:
        return True, ""
    return False, "timeout" if timed_out else err


def _validate_think_format_probe(completion: str, thinking_enabled: bool) -> tuple[bool, str]:
    if thinking_enabled:
        if "<think>" not in completion or "</think>" not in completion:
            return False, "missing_balanced_think_tags_when_enabled"
        if completion.find("</think>") < completion.find("<think>"):
            return False, "malformed_think_tag_order"
    return _check_exact_token_answer(completion, "256")


def evaluate_general_retention(
    *,
    sample_fn: Callable[[list[dict[str, str]]], str],
    humaneval_tasks: Sequence[Mapping[str, str]] = (),
    probes: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
    concurrency: int = 4,
    exec_timeout_sec: float = 5.0,
    baseline_report_path: Path | None = None,
    max_drop_pp: float = 1.5,
    model_label: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Python HumanEval + built-in general probes and compute optional retention delta gate."""
    active_probes = list(probes) if probes is not None else build_builtin_general_probes()
    he_sys = (
        "You are an expert Python programmer. Complete the given Python function cleanly. "
        "Return valid Python code only."
    )

    def _run_he(task: Mapping[str, str]) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": he_sys},
            {
                "role": "user",
                "content": f"Complete the following Python function:\n\n```python\n{task['prompt']}\n```",
            },
        ]
        comp = sample_fn(msgs)
        passed, timed_out, err = execute_python_humaneval_task(
            task["prompt"],
            comp,
            task["test"],
            task["entry_point"],
            timeout_sec=exec_timeout_sec,
        )
        return {
            "suite": "python_humaneval",
            "id": task["task_id"],
            "passed": passed,
            "timed_out": timed_out,
            "error": err,
            "completion_preview": comp[:300],
        }

    def _run_probe(probe: Mapping[str, Any]) -> dict[str, Any]:
        msgs = [dict(m) for m in probe["messages"]]
        comp = sample_fn(msgs)
        ok, err = probe["validator"](comp, bool(enable_thinking))
        return {
            "suite": "general_probes",
            "category": str(probe.get("category") or "general"),
            "id": str(probe["id"]),
            "passed": bool(ok),
            "error": str(err or ""),
            "completion_preview": comp[:300],
        }

    workers = max(1, int(concurrency))
    he_results: list[dict[str, Any]] = []
    if humaneval_tasks:
        if workers == 1 or len(humaneval_tasks) <= 1:
            he_results = [_run_he(t) for t in humaneval_tasks]
        else:
            he_buf: list[dict[str, Any] | None] = [None] * len(humaneval_tasks)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run_he, t): i for i, t in enumerate(humaneval_tasks)}
                for fut in as_completed(futs):
                    he_buf[futs[fut]] = fut.result()
            he_results = [r for r in he_buf if r is not None]

    probe_results: list[dict[str, Any]] = []
    if active_probes:
        if workers == 1 or len(active_probes) <= 1:
            probe_results = [_run_probe(p) for p in active_probes]
        else:
            p_buf: list[dict[str, Any] | None] = [None] * len(active_probes)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run_probe, p): i for i, p in enumerate(active_probes)}
                for fut in as_completed(futs):
                    p_buf[futs[fut]] = fut.result()
            probe_results = [r for r in p_buf if r is not None]

    he_total = len(he_results)
    he_passed = sum(1 for r in he_results if r["passed"])
    he_timed_out = sum(1 for r in he_results if r["timed_out"])
    he_rate = (he_passed / float(he_total)) if he_total else None

    pr_total = len(probe_results)
    pr_passed = sum(1 for r in probe_results if r["passed"])
    pr_rate = (pr_passed / float(pr_total)) if pr_total else 0.0
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({str(r["category"]) for r in probe_results}):
        sub = [r for r in probe_results if r["category"] == cat]
        c_pass = sum(1 for r in sub if r["passed"])
        by_cat[cat] = {
            "total": len(sub),
            "passed": c_pass,
            "pass_rate": round(c_pass / float(len(sub)), 6) if sub else 0.0,
        }

    report: dict[str, Any] = {
        "model": model_label,
        "enable_thinking": enable_thinking,
        "python_humaneval": {
            "total": he_total,
            "passed": he_passed,
            "pass_at_1": round(he_rate, 6) if he_rate is not None else None,
            "timed_out": he_timed_out,
            "syntax_or_runtime_err": he_total - he_passed - he_timed_out,
        },
        "general_probes": {
            "total": pr_total,
            "passed": pr_passed,
            "pass_rate": round(pr_rate, 6),
            "by_category": by_cat,
        },
    }

    if baseline_report_path is not None:
        base_data = json.loads(Path(baseline_report_path).read_text(encoding="utf-8-sig"))
        base_he = base_data.get("python_humaneval", {}).get("pass_at_1")
        base_pr = base_data.get("general_probes", {}).get("pass_rate")
        he_delta_pp = (
            round((float(he_rate) - float(base_he)) * 100.0, 2)
            if (he_rate is not None and base_he is not None)
            else None
        )
        pr_delta_pp = (
            round((float(pr_rate) - float(base_pr)) * 100.0, 2)
            if base_pr is not None
            else None
        )
        he_ok = True if he_delta_pp is None else (he_delta_pp >= -float(max_drop_pp) - 1e-9)
        pr_ok = True if pr_delta_pp is None else (pr_delta_pp >= -float(max_drop_pp) - 1e-9)
        report["retention_gate"] = {
            "baseline_report": str(Path(baseline_report_path).resolve()),
            "max_drop_pp": float(max_drop_pp),
            "python_humaneval_delta_pp": he_delta_pp,
            "general_probes_delta_pp": pr_delta_pp,
            "passed_retention_gate": bool(he_ok and pr_ok),
        }

    return report, he_results + probe_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate general capability retention (Python HumanEval 164 + 20 built-in probes)."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible server base URL")
    parser.add_argument("--model", required=True, help="Served model name for /v1/chat/completions")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"), help="Optional API key")
    parser.add_argument("--output-report", required=True, help="Output path for general_retention_report.json")
    parser.add_argument("--details-jsonl", default=None, help="Optional per-task results JSONL output path")
    parser.add_argument("--humaneval-parquet", default=None, help="Optional local Python HumanEval Parquet file")
    parser.add_argument("--humaneval-jsonl", default=None, help="Optional local Python HumanEval JSONL file")
    parser.add_argument("--skip-humaneval", action="store_true", help="Run only the 20 built-in general probes")
    parser.add_argument("--max-humaneval-tasks", type=int, default=None, help="Optional cap on Python HumanEval tasks")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    parser.add_argument("--max-new-tokens", type=int, default=1024, help="Max generated tokens per task")
    parser.add_argument("--concurrency", type=int, default=8, help="Concurrent request/sandbox workers")
    parser.add_argument("--timeout-sec", type=float, default=120.0, help="HTTP timeout per request")
    parser.add_argument("--exec-timeout-sec", type=float, default=5.0, help="Per-task Python execution timeout")
    parser.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly set chat_template_kwargs.enable_thinking (omit by default for backward compatibility)",
    )
    parser.add_argument("--baseline-report", default=None, help="Optional baseline general_retention_report.json for <=1.5pp drop gate")
    parser.add_argument("--max-drop-pp", type=float, default=1.5, help="Maximum allowed drop in percentage points vs baseline (default: 1.5)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    he_tasks: list[dict[str, str]] = []
    if not args.skip_humaneval:
        he_tasks = load_python_humaneval_tasks(
            parquet_path=Path(args.humaneval_parquet) if args.humaneval_parquet else None,
            jsonl_path=Path(args.humaneval_jsonl) if args.humaneval_jsonl else None,
            max_tasks=args.max_humaneval_tasks,
        )

    def _sample(messages: list[dict[str, str]]) -> str:
        return query_openai_chat(
            messages,
            base_url=args.base_url,
            model=args.model,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            api_key=args.api_key,
            timeout_sec=args.timeout_sec,
            enable_thinking=args.enable_thinking,
        )

    report, details = evaluate_general_retention(
        sample_fn=_sample,
        humaneval_tasks=he_tasks,
        enable_thinking=args.enable_thinking,
        concurrency=args.concurrency,
        exec_timeout_sec=args.exec_timeout_sec,
        baseline_report_path=Path(args.baseline_report) if args.baseline_report else None,
        max_drop_pp=args.max_drop_pp,
        model_label=args.model,
    )

    out_p = Path(args.output_report).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_text_lf_nobom(out_p, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.details_jsonl:
        det_p = Path(args.details_jsonl).resolve()
        det_p.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(det_p, details)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    gate = report.get("retention_gate")
    if isinstance(gate, Mapping) and not bool(gate.get("passed_retention_gate", True)):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
