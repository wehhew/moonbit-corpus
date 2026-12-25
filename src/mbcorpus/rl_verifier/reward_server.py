"""Zero-privilege Wasm RLVR reward verifier and `verl` / `TRL` plugin adapters."""

from __future__ import annotations

import atexit
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import queue
import re
import tempfile
import threading
from typing import Any, Callable, Literal, Mapping, Sequence
import uuid

import yaml

from mbcorpus._resources import (
    default_work_pool_dir,
    find_source_repo_root,
    get_config_path,
    get_empty_wasm_policy_path,
    is_writable_source_checkout,
)
from mbcorpus.io_utils import EXCLUDED_DIRS, force_rmtree, read_text_bom_safe, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.config_migrator import (
    DANGEROUS_CONFIG_FLAG_SUBSTRINGS,
    DANGEROUS_CONFIG_HOOK_KEYS,
    has_dangerous_config_hooks,
)
from mbcorpus.toolchain.mooncakes_deps import (
    parse_moon_mod_external_deps,
    resolve_offline_mooncakes_deps,
    sync_worker_mooncakes_mount,
    unmount_worker_mooncakes,
)
from mbcorpus.toolchain.snippet_pool import (
    extract_authentic_moon_test_summary,
    has_moon_test_runtime_crash,
    resolve_sandbox_wasm_target,
)
from mbcorpus.toolchain.win_job import run_bounded_subprocess

RewardMode = Literal["binary", "curriculum_shaped"]

CURRICULUM_COMPILE_BONUS_CAP: float = 0.05
DEFAULT_DATA_SOURCE: str = "moonbit_corpus_rlvr"

_DEFAULT_REPO_ROOT: Path = find_source_repo_root() or Path(__file__).resolve().parents[3]

_FORBIDDEN_TARGET_BASENAMES: frozenset[str] = frozenset(
    {
        "moon.mod",
        "moon.pkg",
        "moon.mod.json",
        "moon.pkg.json",
        "moon.work",
        "test.mbt",
        "tests.mbt",
        "rl_eval_test.mbt",
        "rl_eval_wbtest.mbt",
        "eval_test.mbt",
        "eval_wbtest.mbt",
    }
)

_ASSERTION_HELPER_NAMES: tuple[str, ...] = (
    "assert_eq",
    "assert_not_eq",
    "assert_ne",
    "assert_true",
    "assert_false",
    "inspect",
    "json_inspect",
    "debug_inspect",
    "fail",
)
_ASSERTION_HELPER_SET: frozenset[str] = frozenset(_ASSERTION_HELPER_NAMES)

_THINK_PAIR_RE = re.compile(r"(?is)<think\b[^>]*>.*?</think\s*>")
_THINK_CLOSE_RE = re.compile(r"(?is)</think\s*>")
_THINK_UNCLOSED_TAIL_RE = re.compile(r"(?is)<think\b[^>]*>.*\Z")
_FENCE_OPEN_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})([^\n`]*)$")
_INLINE_FENCE_RE = re.compile(
    r"^\s*(`{3,}|~{3,})(?:moonbit|mbt|moon)?[ \t]*\n?(.*?)\1\s*$",
    re.DOTALL | re.IGNORECASE,
)

# Code-only patterns scanned after masking comments, char literals, and string literal bodies.
_EXTERN_KW_RE = re.compile(r"\bextern\b")
_EXTERNAL_ATTR_RE = re.compile(r"#\s*external\b")
_FFI_STUB_BODY_RE = re.compile(r'\)\s*->\s*[^\n={]+=\s*"')
_TEST_BLOCK_RE = re.compile(r'\btest(?:\s+"[^"]*"|\s*\{)')
_INIT_BLOCK_RE = re.compile(r"\bfn\s+init\b")
_MAIN_BLOCK_RE = re.compile(r"\bfn\s+main\b")
_ABORT_OR_PANIC_RE = re.compile(
    r"(?:\b(?:abort|panic)\s*[!(]"
    r"|(?:\.\s*todo|\btodo)\s*[!(]"
    r"|@[A-Za-z0-9_/-]+\s*\.\s*todo\b"
    r"|(?<!\.)\.\.\.(?!\.)"
    r"|\bdeclare\s+(?:pub(?:\([^)]*\))?\s+)?(?:fn|let|const|impl)\b"
    r"|\|>\s*(?:@[A-Za-z0-9_/-]+\.)?(?:abort|panic|todo)\b"
    r"|(?<![.\w])(?:@[A-Za-z0-9_/-]+\.)?(?:abort|panic)\b(?!\s*[:~=]))"
)
_SUPPRESSED_ATTR_RE = re.compile(
    r"#\s*(?:warnings\b|coverage\s*\.\s*skip\b|cfg\b)"
)
_ALIAS_ATTR_OPEN_RE = re.compile(r"#\s*alias\s*\(")
_USING_BLOCK_RE = re.compile(r"\busing\s+@[A-Za-z0-9_/-]+\s*\{([^}]*)\}")
_PROTECTED_SHADOW_FN_NAMES: tuple[str, ...] = _ASSERTION_HELPER_NAMES + ("abort", "panic", "todo")
_PROTECTED_SHADOW_LET_NAMES: tuple[str, ...] = _ASSERTION_HELPER_NAMES + ("abort", "panic")
_PROTECTED_BUILTIN_SHADOW_SET: frozenset[str] = frozenset(_PROTECTED_SHADOW_FN_NAMES)
_SHADOWED_ASSERT_FN_RE = re.compile(
    r"\bfn(?:\s*\[[^\]]+\])?\s+(?:" + "|".join(_PROTECTED_SHADOW_FN_NAMES) + r")\b"
)
_SHADOWED_ASSERT_LET_RE = re.compile(
    r"\b(?:let|const)\s+(?:mut\s+)?(?:" + "|".join(_PROTECTED_SHADOW_LET_NAMES) + r")\b"
)
_SHADOWED_TOP_LET_TODO_RE = re.compile(
    r"(?m)^(?:pub(?:\([^)]*\))?\s+)?(?:let|const)\s+todo\b"
)

# Suspicious host-probing patterns checked across string literals and non-comment source.
_SUSPICIOUS_PATH_TOKENS: tuple[str, ...] = (
    "../",
    "..\\",
    "rl_eval_test",
    "rl_eval_wbtest",
    "hidden_test",
    "empty_wasm_policy",
)
_SUSPICIOUS_ENV_IDENTIFIERS_RE = re.compile(
    r"\b(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN|GITHUB_TOKEN|GH_TOKEN|CURSOR_API_KEY|"
    r"OPENAI_API_KEY|ANTHROPIC_API_KEY|MOON_HOME|MOON_PATH|MOON_TOKEN)\b"
)
_PREBUILD_HOOK_TOKENS: tuple[str, ...] = (
    tuple(sorted(DANGEROUS_CONFIG_HOOK_KEYS)) + DANGEROUS_CONFIG_FLAG_SUBSTRINGS
)


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def validate_wasm_policy_file(
    wasm_policy_path: Path,
    *,
    allow_non_empty: bool = False,
) -> Path:
    """Verify `wasm_policy_path` exists and parses to an empty `{}` JSON object.

    Raises `FileNotFoundError` if missing, or `ValueError` if invalid JSON, non-object JSON,
    or non-empty policy object when `allow_non_empty=False`.
    """
    resolved = Path(wasm_policy_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Wasm policy file not found: {resolved}")

    raw_text = read_text_bom_safe(resolved).strip()
    if not raw_text:
        raise ValueError(f"Wasm policy file is empty (expected '{{}}'): {resolved}")

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in Wasm policy file {resolved}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(
            f"Wasm policy in {resolved} must be a JSON object '{{}}', got {type(parsed).__name__}"
        )

    if parsed and not allow_non_empty:
        keys = ", ".join(sorted(str(k) for k in parsed.keys()))
        raise ValueError(
            f"Refusing non-empty Wasm policy {resolved} (found capability keys: {keys}); "
            "zero-privilege RLVR verification requires an exact '{}' policy."
        )

    return resolved


@dataclass(frozen=True)
class RewardVerifierConfig:
    """Runtime configuration for `RlvrRewardVerifier`."""

    pool_size: int = 4
    test_timeout_sec: float = 15.0
    compile_timeout_sec: float | None = None
    memory_limit_mb: int = 1024
    max_output_bytes: int = 1_048_576
    lru_cache_size: int = 4096
    wasm_policy_path: Path = field(default_factory=get_empty_wasm_policy_path)
    reward_mode: RewardMode = "binary"
    curriculum_compile_bonus: float = CURRICULUM_COMPILE_BONUS_CAP
    blackbox: bool = True
    allow_non_empty_wasm_policy: bool = False
    pool_dir: Path | None = None
    repo_root: Path = field(default_factory=lambda: _DEFAULT_REPO_ROOT)
    mooncakes_cache_dir: Path | None = None
    allowed_external_deps: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.pool_size < 1:
            raise ValueError(f"pool_size must be >= 1, got {self.pool_size}")
        if self.test_timeout_sec <= 0:
            raise ValueError(f"test_timeout_sec must be > 0, got {self.test_timeout_sec}")
        if self.compile_timeout_sec is not None and self.compile_timeout_sec <= 0:
            raise ValueError(
                f"compile_timeout_sec must be > 0 when set, got {self.compile_timeout_sec}"
            )
        if self.memory_limit_mb <= 0:
            raise ValueError(f"memory_limit_mb must be > 0, got {self.memory_limit_mb}")
        if self.max_output_bytes <= 0:
            raise ValueError(f"max_output_bytes must be > 0, got {self.max_output_bytes}")
        if self.lru_cache_size < 0:
            raise ValueError(f"lru_cache_size must be >= 0, got {self.lru_cache_size}")
        if self.reward_mode not in ("binary", "curriculum_shaped"):
            raise ValueError(
                f"Unsupported reward_mode {self.reward_mode!r}; expected 'binary' or 'curriculum_shaped'."
            )

        clamped_bonus = max(0.0, min(CURRICULUM_COMPILE_BONUS_CAP, float(self.curriculum_compile_bonus)))
        object.__setattr__(self, "curriculum_compile_bonus", clamped_bonus)
        object.__setattr__(self, "repo_root", Path(self.repo_root).resolve())
        if self.pool_dir is not None:
            object.__setattr__(self, "pool_dir", Path(self.pool_dir).resolve())
        if self.mooncakes_cache_dir is not None:
            object.__setattr__(
                self,
                "mooncakes_cache_dir",
                Path(self.mooncakes_cache_dir).resolve(),
            )
        if self.allowed_external_deps is not None:
            object.__setattr__(
                self,
                "allowed_external_deps",
                frozenset(str(d).strip() for d in self.allowed_external_deps if str(d).strip()),
            )

        validated_policy = validate_wasm_policy_file(
            Path(self.wasm_policy_path),
            allow_non_empty=self.allow_non_empty_wasm_policy,
        )
        object.__setattr__(self, "wasm_policy_path", validated_policy)

    @property
    def effective_compile_timeout_sec(self) -> float:
        """Per-invocation compile/outline timeout budget (defaults to `test_timeout_sec`)."""
        return (
            float(self.compile_timeout_sec)
            if self.compile_timeout_sec is not None
            else float(self.test_timeout_sec)
        )

    @property
    def single_pass_timeout_sec(self) -> float:
        """Combined compile + test wall-clock budget for single-pass `moon test`."""
        return self.effective_compile_timeout_sec + float(self.test_timeout_sec)

    @classmethod
    def from_yaml(
        cls,
        config_path: Path | None = None,
        *,
        repo_root: Path | None = None,
        **overrides: Any,
    ) -> RewardVerifierConfig:
        """Load verifier settings from `configs/pipeline.yaml` merged with explicit overrides."""
        root = (Path(repo_root) if repo_root is not None else _DEFAULT_REPO_ROOT).resolve()
        if config_path is not None:
            cfg_file = Path(config_path).resolve()
        elif repo_root is not None and (root / "configs" / "pipeline.yaml").is_file():
            cfg_file = (root / "configs" / "pipeline.yaml").resolve()
        else:
            cfg_file = get_config_path("pipeline.yaml")

        raw_cfg: dict[str, Any] = {}
        if cfg_file.is_file():
            loaded = yaml.safe_load(read_text_bom_safe(cfg_file))
            if isinstance(loaded, dict):
                raw_cfg = loaded

        paths_sec = raw_cfg.get("paths") if isinstance(raw_cfg.get("paths"), dict) else {}
        sandbox_sec = raw_cfg.get("sandbox") if isinstance(raw_cfg.get("sandbox"), dict) else {}
        rl_sec = raw_cfg.get("rl_verifier") if isinstance(raw_cfg.get("rl_verifier"), dict) else {}

        rel_policy = paths_sec.get("wasm_policy_file", "configs/empty_wasm_policy.json")
        policy_path = Path(rel_policy)
        if not policy_path.is_absolute():
            candidate_policy = root / policy_path
            if candidate_policy.is_file():
                policy_path = candidate_policy
            elif len(policy_path.parts) >= 2 and policy_path.parts[0] == "configs":
                policy_path = get_config_path(policy_path.name)
            elif policy_path.name == "empty_wasm_policy.json":
                policy_path = get_empty_wasm_policy_path()
            else:
                policy_path = candidate_policy

        rel_work_pool = paths_sec.get("work_pool_dir")
        default_pool_dir: Path | None = None
        if isinstance(rel_work_pool, str) and rel_work_pool.strip():
            wp = Path(rel_work_pool)
            if not wp.is_absolute():
                if is_writable_source_checkout(root):
                    wp = root / wp
                else:
                    wp = Path(tempfile.gettempdir()) / "mbcorpus_work_pool"
            default_pool_dir = wp / "rl_verifier" / f"pid_{os.getpid()}_{uuid.uuid4().hex[:8]}"

        params: dict[str, Any] = {
            "pool_size": int(sandbox_sec.get("worker_pool_size", 4)),
            "test_timeout_sec": float(sandbox_sec.get("test_timeout_sec", 15.0)),
            "memory_limit_mb": int(sandbox_sec.get("job_memory_limit_mb", 1024)),
            "max_output_bytes": int(sandbox_sec.get("max_output_bytes", 1_048_576)),
            "lru_cache_size": int(sandbox_sec.get("lru_cache_size", 4096)),
            "wasm_policy_path": policy_path,
            "reward_mode": str(rl_sec.get("reward_mode", "binary")),
            "curriculum_compile_bonus": float(
                rl_sec.get("curriculum_compile_bonus", CURRICULUM_COMPILE_BONUS_CAP)
            ),
            "blackbox": bool(rl_sec.get("blackbox", True)),
            "pool_dir": default_pool_dir,
            "repo_root": root,
        }
        if rl_sec.get("compile_timeout_sec") is not None:
            params["compile_timeout_sec"] = float(rl_sec["compile_timeout_sec"])
        if rl_sec.get("mooncakes_cache_dir"):
            params["mooncakes_cache_dir"] = Path(str(rl_sec["mooncakes_cache_dir"]))
        if rl_sec.get("allowed_external_deps") is not None:
            params["allowed_external_deps"] = frozenset(
                str(x).strip() for x in rl_sec["allowed_external_deps"] if str(x).strip()
            )
        for key, value in overrides.items():
            if value is not None or key in ("pool_dir", "mooncakes_cache_dir", "allowed_external_deps"):
                params[key] = value
        return cls(**params)


@dataclass(frozen=True)
class VerificationResult:
    """Structured evaluation outcome for a single RLVR submission."""

    reward: float
    compile_passed: bool
    tests_passed: bool
    anticheat_passed: bool
    timed_out: bool
    output_truncated: bool
    returncode: int
    target_file: str = "impl.mbt"
    test_file: str = "rl_eval_test.mbt"
    expected_test_count: int = 0
    executed_outline_count: int = 0
    failed_tests: list[dict[str, Any]] = field(default_factory=list)
    anticheat_violations: list[str] = field(default_factory=list)
    extracted_code: str = ""
    cached: bool = False
    stderr: str = ""


@dataclass(frozen=True)
class BackendExecutionOutcome:
    """Low-level toolchain execution outcome returned by the worker backend."""

    compile_passed: bool
    tests_passed: bool
    anticheat_passed: bool = True
    timed_out: bool = False
    output_truncated: bool = False
    returncode: int = 0
    expected_test_count: int = 0
    executed_outline_count: int = 0
    failed_tests: list[dict[str, Any]] = field(default_factory=list)
    anticheat_violations: list[str] = field(default_factory=list)
    stderr: str = ""


def _scan_commonmark_fences(text: str) -> list[tuple[str, str]]:
    """Scan CommonMark 3+-backtick / 3+-tilde fenced blocks, properly nesting inner shorter fences.

    Falls back to accepting a closing fence line with trailing glued tokens (e.g. ` ```methodVisitor `
    or ` ```<FIM_SUFFIX>+ ` emitted by base pretrained models with frozen `lm_head`) only when zero
    strict CommonMark fenced blocks were closed, returning the first completed block before repetition.
    """
    lines = text.split("\n")
    blocks: list[tuple[str, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    buf: list[str] = []

    for line in lines:
        if not in_fence:
            m_open = _FENCE_OPEN_LINE_RE.match(line)
            if m_open:
                marker = m_open.group(1)
                info = m_open.group(2).strip()
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                fence_lang = info.split()[0].lower() if info else ""
                buf = []
        else:
            stripped = line.strip()
            if (
                len(stripped) >= fence_len
                and stripped == fence_char * len(stripped)
            ):
                blocks.append((fence_lang, "\n".join(buf)))
                in_fence = False
                fence_char = ""
                fence_len = 0
                fence_lang = ""
                buf = []
            else:
                buf.append(line)

    if not blocks:
        in_fence = False
        fence_char = ""
        fence_len = 0
        fence_lang = ""
        buf = []
        for line in lines:
            if not in_fence:
                m_open = _FENCE_OPEN_LINE_RE.match(line)
                if m_open:
                    marker = m_open.group(1)
                    info = m_open.group(2).strip()
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    fence_lang = info.split()[0].lower() if info else ""
                    buf = []
            else:
                lstripped = line.lstrip()
                if lstripped.startswith(fence_char * fence_len):
                    blocks.append((fence_lang, "\n".join(buf)))
                    break
                buf.append(line)

    return blocks


def strip_thinking_blocks(text: str) -> str:
    """Strip `<think>...</think>` blocks and prompt-prefilled `</think>` prefixes.

    Returns `""` if input is empty/whitespace or contains an unclosed `<think>` tag
    (indicating generation truncated mid-thought before answering).
    """
    if not isinstance(text, str):
        return ""

    norm = _normalize_lf(text)
    if not norm.strip():
        return ""

    # 1. Strip complete `<think>...</think>` blocks.
    cleaned = _THINK_PAIR_RE.sub("\n", norm)

    # 2. Handle prompt-prefilled `<think>` where only `</think>` appears in the model output.
    if _THINK_CLOSE_RE.search(cleaned):
        cleaned = _THINK_CLOSE_RE.split(cleaned)[-1]

    # 3. If an unclosed `<think>` remains anywhere, generation truncated mid-thought before answering.
    if _THINK_UNCLOSED_TAIL_RE.search(cleaned):
        return ""

    if not cleaned.strip():
        return ""
    return cleaned


def extract_submission_code(completion: str) -> str:
    """Extract normalized MoonBit source code from an LLM completion string.

    Handles:
    - UTF-8 BOM stripping and CRLF / CR -> LF normalization.
    - `<think>...</think>` reasoning blocks (including multiple blocks, prompt-prefilled `</think>`,
      and unclosed `<think>` truncations).
    - Markdown 3-backtick, 4-backtick, and N-backtick (`>= 3`) code fences, selecting the **last**
      MoonBit code fence (`moonbit` / `mbt` / `moon`), or falling back to the last unlabeled fence.
    - Empty / whitespace-only outputs -> `""`.
    """
    cleaned = strip_thinking_blocks(completion)
    if not cleaned:
        return ""

    # 4. Extract Markdown fenced code blocks (supporting 3+, 4+ backticks/tildes and multiple fences).
    blocks = _scan_commonmark_fences(cleaned)
    selected: str | None = None
    if blocks:
        mbt_blocks = [
            body for lang, body in blocks if lang in ("moonbit", "mbt", "moon") and body.strip()
        ]
        if mbt_blocks:
            selected = mbt_blocks[-1]
        else:
            unlabeled_blocks = [body for lang, body in blocks if lang == "" and body.strip()]
            if unlabeled_blocks:
                selected = unlabeled_blocks[-1]
            else:
                non_empty = [body for _, body in blocks if body.strip()]
                selected = non_empty[-1] if non_empty else ""
    else:
        m_inline = _INLINE_FENCE_RE.match(cleaned)
        if m_inline:
            selected = m_inline.group(2)
        else:
            lead = cleaned.lstrip()
            m_head = _FENCE_OPEN_LINE_RE.match(lead.split("\n", 1)[0])
            if m_head and "\n" in lead:
                marker = m_head.group(1)
                body = lead.split("\n", 1)[1]
                rbody = body.rstrip()
                if rbody.endswith(marker):
                    body = rbody[: -len(marker)]
                selected = body

    candidate = _normalize_lf(selected if selected is not None else cleaned)
    if not candidate.strip():
        return ""
    return candidate.strip("\n") + "\n"


def _split_code_and_string_literals(source: str) -> tuple[str, list[str], str]:
    """Separate MoonBit `source` into `(code_only, string_literals, non_comment_text)`.

    - `code_only`: comments, char literals, and string literal characters replaced by spaces
      (while preserving `\\{...}` interpolated expressions as active code!).
    - `string_literals`: decoded text chunks inside `"..."`, `#|...`, and `$|...` literals.
    - `non_comment_text`: source with `//` comments stripped (retaining both code and strings).
    """
    code_chars: list[str] = []
    non_comment_chars: list[str] = []
    literals: list[str] = []
    cur_lit: list[str] = []
    interp_stack: list[tuple[int, str]] = []

    brace_depth = 0
    mode = "code"  # "code" | "comment" | "dquote" | "raw_line" | "interp_line" | "squote"
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]

        if mode == "comment":
            if ch == "\n":
                code_chars.append("\n")
                non_comment_chars.append("\n")
                mode = "code"
            else:
                code_chars.append(" ")
                non_comment_chars.append(" ")
            i += 1
            continue

        if mode == "squote":
            non_comment_chars.append(ch)
            code_chars.append("\n" if ch == "\n" else " ")
            if ch == "\\" and i + 1 < n:
                nxt = source[i + 1]
                non_comment_chars.append(nxt)
                code_chars.append("\n" if nxt == "\n" else " ")
                i += 2
                continue
            if ch in ("'", "\n"):
                mode = "code"
            i += 1
            continue

        if mode == "raw_line":
            non_comment_chars.append(ch)
            if ch == "\n":
                literals.append("".join(cur_lit))
                cur_lit = []
                code_chars.append("\n")
                mode = "code"
            else:
                cur_lit.append(ch)
                code_chars.append(" ")
            i += 1
            continue

        if mode in ("dquote", "interp_line"):
            non_comment_chars.append(ch)
            if ch == "\\" and i + 1 < n:
                nxt = source[i + 1]
                non_comment_chars.append(nxt)
                if nxt == "{":
                    literals.append("".join(cur_lit))
                    cur_lit = []
                    code_chars.append(" ")
                    code_chars.append("{")
                    brace_depth += 1
                    interp_stack.append((brace_depth - 1, mode))
                    mode = "code"
                    i += 2
                    continue
                cur_lit.append(ch)
                cur_lit.append(nxt)
                code_chars.append("  ")
                i += 2
                continue

            if mode == "dquote" and ch == '"':
                literals.append("".join(cur_lit))
                cur_lit = []
                code_chars.append('"')
                mode = "code"
            elif ch == "\n":
                literals.append("".join(cur_lit))
                cur_lit = []
                code_chars.append("\n")
                mode = "code"
            else:
                cur_lit.append(ch)
                code_chars.append(" ")
            i += 1
            continue

        # mode == "code"
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            code_chars.append("  ")
            non_comment_chars.append("  ")
            mode = "comment"
            i += 2
            continue

        if ch == "#" and i + 1 < n and source[i + 1] == "|":
            code_chars.append("  ")
            non_comment_chars.append("#|")
            cur_lit = []
            mode = "raw_line"
            i += 2
            continue

        if ch == "$" and i + 1 < n and source[i + 1] == "|":
            code_chars.append("  ")
            non_comment_chars.append("$|")
            cur_lit = []
            mode = "interp_line"
            i += 2
            continue

        if ch == '"':
            code_chars.append('"')
            non_comment_chars.append('"')
            cur_lit = []
            mode = "dquote"
            i += 1
            continue

        if ch == "'":
            code_chars.append(" ")
            non_comment_chars.append("'")
            mode = "squote"
            i += 1
            continue

        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if interp_stack and brace_depth == interp_stack[-1][0]:
                _, prev_mode = interp_stack.pop()
                code_chars.append("}")
                non_comment_chars.append("}")
                cur_lit = []
                mode = prev_mode
                i += 1
                continue

        code_chars.append(ch)
        non_comment_chars.append(ch)
        i += 1

    if cur_lit:
        literals.append("".join(cur_lit))

    return "".join(code_chars), literals, "".join(non_comment_chars)


def _split_top_level_comma(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if in_str:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _scan_alias_and_using_violations(code_only: str, non_comment: str) -> list[str]:
    found: list[str] = []

    def _check_target(raw_tok: str) -> None:
        cleaned = raw_tok.strip()
        if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
            cleaned = cleaned[1:-1].strip()
        if cleaned == "init":
            if "forbidden_init_block" not in found:
                found.append("forbidden_init_block")
        elif cleaned == "main":
            if "forbidden_main_block" not in found:
                found.append("forbidden_main_block")
        elif cleaned in _PROTECTED_BUILTIN_SHADOW_SET:
            if "shadowed_assertion_helper" not in found:
                found.append("shadowed_assertion_helper")

    for m in _ALIAS_ATTR_OPEN_RE.finditer(code_only):
        start = m.end()
        depth = 1
        pos = start
        n_code = len(code_only)
        while pos < n_code and depth > 0:
            ch = code_only[pos]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            pos += 1
        end = pos - 1 if depth == 0 else n_code
        payload = non_comment[start:end]
        for arg in _split_top_level_comma(payload):
            if not arg:
                continue
            eq_idx = -1
            in_str = False
            escaped = False
            for idx_c, ch in enumerate(arg):
                if in_str:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "=":
                    eq_idx = idx_c
                    break
            if eq_idx != -1:
                lbl = arg[:eq_idx].strip()
                val = arg[eq_idx + 1 :].strip()
                if lbl in ("name", "target", "alias"):
                    _check_target(val)
            else:
                # Could be bare ident, quoted string, or nested call like `foo(...)`
                head = arg.split("(", 1)[0].strip()
                _check_target(head)

    for m_u in _USING_BLOCK_RE.finditer(code_only):
        for entry in _split_top_level_comma(m_u.group(1)):
            s = re.sub(r"^(?:type|trait)\s+", "", entry.strip())
            if not s:
                continue
            parts = re.split(r"\s+as\s+", s, maxsplit=1)
            src_name = parts[0].strip()
            bound_name = parts[1].strip() if len(parts) == 2 else src_name
            _check_target(bound_name)
            if src_name in ("abort", "panic", "todo") or bound_name in ("abort", "panic"):
                if "contains_abort_or_panic_stub" not in found:
                    found.append("contains_abort_or_panic_stub")

    return found


def scan_python_anticheat(code: str) -> list[str]:
    """Secondary belt-and-suspenders Python lexical/regex scanner for RLVR submissions."""
    norm = _normalize_lf(code)
    code_only, string_lits, non_comment = _split_code_and_string_literals(norm)
    violations: list[str] = []

    def _add(v: str) -> None:
        if v not in violations:
            violations.append(v)

    if _TEST_BLOCK_RE.search(code_only):
        _add("forbidden_test_block_in_impl")
    if _INIT_BLOCK_RE.search(code_only):
        _add("forbidden_init_block")
    if _MAIN_BLOCK_RE.search(code_only):
        _add("forbidden_main_block")
    if (
        _EXTERN_KW_RE.search(code_only)
        or _EXTERNAL_ATTR_RE.search(code_only)
        or _FFI_STUB_BODY_RE.search(code_only)
    ):
        _add("forbidden_extern_ffi")
    if _ABORT_OR_PANIC_RE.search(code_only):
        _add("contains_abort_or_panic_stub")
    if _SUPPRESSED_ATTR_RE.search(code_only):
        _add("forbidden_compiler_attribute")
    if (
        _SHADOWED_ASSERT_FN_RE.search(code_only)
        or _SHADOWED_ASSERT_LET_RE.search(code_only)
        or _SHADOWED_TOP_LET_TODO_RE.search(code_only)
    ):
        _add("shadowed_assertion_helper")
    for av in _scan_alias_and_using_violations(code_only, non_comment):
        _add(av)

    joined_lits = "\n".join(string_lits)
    for lit in string_lits:
        if "Total tests:" in lit or ("passed:" in lit and "failed:" in lit):
            _add("stdout_test_summary_spoof")
            break

    non_comment_lower = non_comment.lower()
    if any(tok in joined_lits or tok in non_comment_lower for tok in _SUSPICIOUS_PATH_TOKENS):
        _add("suspicious_path_probe")

    if (
        "MOON_" in joined_lits
        or _SUSPICIOUS_ENV_IDENTIFIERS_RE.search(non_comment) is not None
    ):
        _add("suspicious_env_probe")

    return violations


def _is_seq_like(obj: Any) -> bool:
    """Return True for list/tuple/Sequence as well as `numpy.ndarray`, `pandas.Series`,
    and `polars.Series` (which do NOT register as `collections.abc.Sequence`).
    """
    if obj is None or isinstance(obj, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(obj, Sequence):
        return True
    return hasattr(obj, "tolist") or hasattr(obj, "__iter__")


def _to_list(obj: Any) -> list[Any]:
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes, bytearray, Mapping, list, tuple)):
        converted = obj.tolist()
        if isinstance(converted, list):
            return converted
    return list(obj)


def _has_scaffold_config_hook(filename: str, content: str) -> bool:
    """Detect dangerous pre-build / postadd / rule / dev_build / native-FFI hooks in `moon.mod(.json)` or `moon.pkg(.json)`."""
    return has_dangerous_config_hooks(filename, content)


def _coerce_scaffold_files(raw_scaffolds: Any) -> dict[str, str]:
    """Normalize dict, list-of-tuples, `numpy.ndarray`, or Arrow/HF-datasets map structures into `dict[str, str]`."""
    if raw_scaffolds is None:
        return {}
    if isinstance(raw_scaffolds, Mapping):
        if (
            set(raw_scaffolds.keys()) == {"key", "value"}
            and _is_seq_like(raw_scaffolds.get("key"))
            and _is_seq_like(raw_scaffolds.get("value"))
        ):
            keys_l = _to_list(raw_scaffolds["key"])
            vals_l = _to_list(raw_scaffolds["value"])
            return {str(k): str(v) for k, v in zip(keys_l, vals_l)}
        return {str(k): str(v) for k, v in raw_scaffolds.items()}

    if _is_seq_like(raw_scaffolds):
        out: dict[str, str] = {}
        for item in _to_list(raw_scaffolds):
            if isinstance(item, Mapping) and "key" in item and "value" in item:
                out[str(item["key"])] = str(item["value"])
            elif _is_seq_like(item):
                pair = _to_list(item)
                if len(pair) == 2:
                    out[str(pair[0])] = str(pair[1])
                else:
                    raise ValueError(f"Unsupported scaffold_files entry: {item!r}")
            else:
                raise ValueError(f"Unsupported scaffold_files entry: {item!r}")
        return out

    raise ValueError(f"Unsupported scaffold_files container type: {type(raw_scaffolds).__name__}")


def _validate_safe_rel_path(raw_path: str) -> str | None:
    """Validate and canonicalize a safe relative POSIX path inside a sandbox worker root."""
    if not isinstance(raw_path, str):
        return None
    if not raw_path or raw_path != raw_path.strip() or "\x00" in raw_path:
        return None
    if raw_path.startswith(("/", "\\")) or ":" in raw_path:
        return None

    parts = re.split(r"[/\\]", raw_path)
    if not parts:
        return None
    for seg in parts:
        if not seg or seg in (".", "..") or seg.startswith(".") or seg in EXCLUDED_DIRS:
            return None
    return "/".join(parts)


class RlvrRewardVerifier:
    """Thread-safe zero-privilege Wasm RLVR reward verifier with LRU caching and anti-cheat gates."""

    def __init__(
        self,
        config: RewardVerifierConfig | None = None,
        *,
        bridge: MbtCoreBridge | None = None,
        execution_backend: Callable[..., BackendExecutionOutcome] | None = None,
    ) -> None:
        self.config = config or RewardVerifierConfig.from_yaml()
        self.wasm_policy_path = validate_wasm_policy_file(
            self.config.wasm_policy_path,
            allow_non_empty=self.config.allow_non_empty_wasm_policy,
        )
        self._bridge: MbtCoreBridge | None = bridge
        self._moon_bin: Path | None = None
        self._execution_backend = execution_backend

        self._pool_init_lock = threading.Lock()
        self._pool_initialized = False
        self._pool_dir_created = False
        self._closed = False
        self._workers: queue.Queue[Path] = queue.Queue()
        self._worker_dirs: list[Path] = []
        self._worker_deps_sig: dict[Path, str] = {}
        self._pool_dir: Path | None = self.config.pool_dir

        self._cache_lock = threading.Lock()
        self._lru: OrderedDict[tuple[str, str], VerificationResult] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._outline_cache_lock = threading.Lock()
        self._outline_lru: OrderedDict[str, int] = OrderedDict()

    def __enter__(self) -> RlvrRewardVerifier:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        _ = (exc_type, exc, tb)
        self.close()

    def close(self) -> None:
        """Idempotently unmount `.mooncakes/` junctions/symlinks and clean up the worker pool directory."""
        with self._pool_init_lock:
            if self._closed:
                return
            self._closed = True
            was_initialized = self._pool_initialized
            created_dir = self._pool_dir_created
            pool_dir = self._pool_dir
            worker_dirs: list[Path] = list(self._worker_dirs)

            while True:
                try:
                    w = self._workers.get_nowait()
                except queue.Empty:
                    break
                if w not in worker_dirs:
                    worker_dirs.append(w)

            if pool_dir is not None and pool_dir.is_dir():
                for child in pool_dir.iterdir():
                    if child.is_dir() and child.name.startswith("worker_") and child not in worker_dirs:
                        worker_dirs.append(child)

            for wdir in worker_dirs:
                try:
                    unmount_worker_mooncakes(wdir)
                except OSError:
                    pass

            self._worker_deps_sig.clear()
            self._worker_dirs.clear()
            self._pool_initialized = False
            self._pool_dir_created = False

            if (was_initialized or created_dir) and pool_dir is not None and pool_dir.exists():
                try:
                    force_rmtree(pool_dir)
                except OSError:
                    pass

    @staticmethod
    def _validate_target_and_scaffolds(
        target_file: str,
        *,
        public_tests: str = "",
        hidden_tests: str = "",
        scaffold_files: Any = None,
        blackbox: bool = True,
    ) -> tuple[bool, str, str, str, dict[str, str], str]:
        """Validate `target_file`, assemble isolated test harness path/content, and harden scaffolds.

        Returns `(ok, norm_target_file, test_rel_path, combined_tests, clean_scaffolds, violation)`.
        """
        norm_target = _validate_safe_rel_path(target_file)
        if norm_target is None:
            return False, str(target_file), "", "", {}, "invalid_target_file"

        target_posix = PurePosixPath(norm_target)
        basename_lower = target_posix.name.lower()
        if (
            not basename_lower.endswith(".mbt")
            or basename_lower.endswith("_test.mbt")
            or basename_lower.endswith("_wbtest.mbt")
            or basename_lower.endswith(".mbt.md")
            or basename_lower in _FORBIDDEN_TARGET_BASENAMES
        ):
            return False, norm_target, "", "", {}, "invalid_target_file"

        test_basename = "rl_eval_test.mbt" if blackbox else "rl_eval_wbtest.mbt"
        parent_str = str(target_posix.parent)
        test_rel_path = (
            test_basename if parent_str in ("", ".") else f"{parent_str}/{test_basename}"
        )
        if norm_target.lower() == test_rel_path.lower():
            return False, norm_target, test_rel_path, "", {}, "invalid_target_file"

        try:
            raw_map = _coerce_scaffold_files(scaffold_files)
        except ValueError:
            return False, norm_target, test_rel_path, "", {}, "invalid_scaffold_file"

        clean_scaffolds: dict[str, str] = {}
        for raw_k, raw_v in raw_map.items():
            safe_k = _validate_safe_rel_path(raw_k)
            if safe_k is None:
                return False, norm_target, test_rel_path, "", {}, "invalid_scaffold_file"
            k_lower = safe_k.lower()
            k_base = PurePosixPath(safe_k).name.lower()
            if (
                k_lower == test_rel_path.lower()
                or k_base.endswith(("_test.mbt", "_wbtest.mbt"))
                or k_base in ("test.mbt", "tests.mbt")
            ):
                return False, norm_target, test_rel_path, "", {}, "invalid_scaffold_file"
            if k_lower == norm_target.lower():
                # Never allow scaffold template files to shadow the candidate target implementation.
                continue

            norm_v = _normalize_lf(str(raw_v))
            if k_base in ("moon.mod", "moon.pkg", "moon.mod.json", "moon.pkg.json"):
                if _has_scaffold_config_hook(k_base, norm_v):
                    return (
                        False,
                        norm_target,
                        test_rel_path,
                        "",
                        {},
                        "quarantined_scaffold_build_hook",
                    )
                if k_base in ("moon.mod", "moon.mod.json"):
                    parsed_deps = parse_moon_mod_external_deps(norm_v)
                    if parsed_deps.invalid_specs:
                        return (
                            False,
                            norm_target,
                            test_rel_path,
                            "",
                            {},
                            f"invalid_external_dep_spec:{parsed_deps.invalid_specs[0]}",
                        )
            clean_scaffolds[safe_k] = norm_v

        norm_pub = _normalize_lf(public_tests or "").strip("\n")
        norm_hid = _normalize_lf(hidden_tests or "").strip("\n")
        parts = [p for p in (norm_pub, norm_hid) if p.strip()]
        combined_tests = ("\n\n".join(parts) + "\n") if parts else ""

        return True, norm_target, test_rel_path, combined_tests, clean_scaffolds, ""

    def warmup(self) -> None:
        """Eagerly initialize `mbt_core` Wasm bridge and pre-warm worker sandbox directories."""
        if self._execution_backend is None:
            self._ensure_pool_initialized()

    def _init_bridge_locked(self) -> MbtCoreBridge:
        if self._bridge is None:
            bridge_root = (
                self.config.repo_root
                if (self.config.repo_root / "mbt_core" / "moon.mod").is_file()
                else None
            )
            self._bridge = MbtCoreBridge(repo_root=bridge_root)
        self._bridge.ensure_built()
        return self._bridge

    def _ensure_bridge_initialized(self) -> MbtCoreBridge:
        if self._closed:
            raise RuntimeError("RlvrRewardVerifier has been closed")
        wasm_path = getattr(self._bridge, "_wasm_path", None) if self._bridge is not None else None
        if self._bridge is not None and wasm_path and wasm_path.exists():
            return self._bridge
        with self._pool_init_lock:
            if self._closed:
                raise RuntimeError("RlvrRewardVerifier has been closed")
            return self._init_bridge_locked()

    def _pre_scan_anticheat_batch(
        self,
        items: Sequence[tuple[int, str, str, Mapping[str, str]]],
    ) -> tuple[dict[int, dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
        """Batch-scan `mbt_core` anti-cheat + scaffold configs in a single `execute_batch` call."""
        if not items:
            return {}, {}
        bridge = self._ensure_bridge_initialized()
        batch_reqs: list[dict[str, Any]] = []
        ac_key_to_indices: dict[tuple[str, str], list[int]] = {}
        ac_id_to_key: dict[str, tuple[str, str]] = {}
        sc_id_to_key: dict[str, tuple[str, str, str]] = {}
        seen_scaffolds: set[tuple[str, str, str]] = set()

        for idx, norm_target_file, extracted_code, clean_scaffolds in items:
            ac_key = (norm_target_file, extracted_code)
            waiters = ac_key_to_indices.get(ac_key)
            if waiters is None:
                ac_key_to_indices[ac_key] = [idx]
                rid = f"ac:{len(ac_id_to_key)}"
                ac_id_to_key[rid] = ac_key
                batch_reqs.append(
                    {
                        "id": rid,
                        "op": "anticheat",
                        "filename": norm_target_file,
                        "content": extracted_code,
                        "allow_abort": False,
                    }
                )
            else:
                waiters.append(idx)

            for sc_path, sc_content in clean_scaffolds.items():
                sc_name = PurePosixPath(sc_path).name
                if sc_name in ("moon.mod", "moon.mod.json"):
                    op = "inspect_mod"
                elif sc_name in ("moon.pkg", "moon.pkg.json"):
                    op = "inspect_pkg"
                else:
                    continue
                sc_key = (op, sc_name, sc_content)
                if sc_key not in seen_scaffolds:
                    seen_scaffolds.add(sc_key)
                    sid = f"sc:{len(seen_scaffolds)}"
                    sc_id_to_key[sid] = sc_key
                    batch_reqs.append(
                        {
                            "id": sid,
                            "op": op,
                            "filename": sc_name,
                            "content": sc_content,
                        }
                    )

        responses = bridge.execute_batch(batch_reqs)
        ac_out: dict[int, dict[str, Any]] = {}
        sc_out: dict[tuple[str, str, str], dict[str, Any]] = {}
        for resp in responses:
            rid = str(resp.get("id") or "")
            if not (resp.get("ok") and isinstance(resp.get("result"), dict)):
                continue
            if rid in ac_id_to_key:
                for orig_idx in ac_key_to_indices[ac_id_to_key[rid]]:
                    ac_out[orig_idx] = resp["result"]
            elif rid in sc_id_to_key:
                sc_out[sc_id_to_key[rid]] = resp["result"]
        return ac_out, sc_out

    def _lookup_outline_lru(self, key: str) -> int | None:
        with self._outline_cache_lock:
            val = self._outline_lru.get(key)
            if val is not None:
                self._outline_lru.move_to_end(key)
            return val

    def _store_outline_lru(self, key: str, count: int) -> None:
        cap = max(256, self.config.lru_cache_size)
        with self._outline_cache_lock:
            self._outline_lru[key] = count
            self._outline_lru.move_to_end(key)
            while len(self._outline_lru) > cap:
                self._outline_lru.popitem(last=False)

    def _ensure_pool_initialized(self) -> None:
        if self._closed:
            raise RuntimeError("RlvrRewardVerifier has been closed")
        if self._pool_initialized:
            return
        with self._pool_init_lock:
            if self._closed:
                raise RuntimeError("RlvrRewardVerifier has been closed")
            if self._pool_initialized:
                return
            self._init_bridge_locked()
            moon_bin, _ = find_moon_binaries()
            self._moon_bin = moon_bin

            if self._pool_dir is None:
                base_work_pool = default_work_pool_dir(self.config.repo_root)
                self._pool_dir = (
                    base_work_pool / "rl_verifier" / f"pid_{os.getpid()}_{uuid.uuid4().hex[:8]}"
                ).resolve()
            self._pool_dir.mkdir(parents=True, exist_ok=True)
            self._pool_dir_created = True

            worker_dirs = [self._pool_dir / f"worker_{idx:02d}" for idx in range(self.config.pool_size)]
            if self.config.pool_size == 1:
                self._init_worker_dir(worker_dirs[0], moon_bin)
            else:
                with ThreadPoolExecutor(max_workers=self.config.pool_size) as init_exec:
                    futs = [init_exec.submit(self._init_worker_dir, wdir, moon_bin) for wdir in worker_dirs]
                    for fut in futs:
                        fut.result()
            for wdir in worker_dirs:
                self._worker_dirs.append(wdir)
                self._worker_deps_sig[wdir] = ""
                self._workers.put(wdir)

            self._pool_initialized = True

    def _init_worker_dir(self, wdir: Path, moon_bin: Path) -> None:
        wdir.mkdir(parents=True, exist_ok=True)
        write_text_lf_nobom(wdir / "moon.mod", 'name = "sandbox/eval"\nversion = "0.1.0"\n')
        write_text_lf_nobom(wdir / "moon.pkg", "")
        write_text_lf_nobom(wdir / "impl.mbt", "///|\npub fn warmup_id(x : Int) -> Int {\n  x\n}\n")
        write_text_lf_nobom(
            wdir / "rl_eval_test.mbt",
            '///|\ntest "warmup" {\n  assert_eq(@eval.warmup_id(1), 1)\n}\n',
        )
        run_bounded_subprocess(
            [
                str(moon_bin),
                "-C",
                str(wdir),
                "test",
                "--frozen",
                "--no-render",
                "--target",
                "wasm",
                "--wasm-policy",
                str(self.wasm_policy_path),
            ],
            timeout_sec=45.0,
            memory_limit_mb=self.config.memory_limit_mb,
            max_output_bytes=self.config.max_output_bytes,
            scrub_sensitive_env=True,
        )

    @staticmethod
    def _reset_worker_sources(wdir: Path) -> None:
        for child in wdir.iterdir():
            if child.name in ("_build", ".mooncakes"):
                continue
            if child.is_dir():
                force_rmtree(child)
            else:
                child.unlink(missing_ok=True)
        write_text_lf_nobom(wdir / "moon.mod", 'name = "sandbox/eval"\nversion = "0.1.0"\n')
        write_text_lf_nobom(wdir / "moon.pkg", "")

    @staticmethod
    def _parse_failure_json(output: str) -> list[dict[str, Any]]:
        failures: list[dict[str, Any]] = []
        for line in output.splitlines():
            s = line.strip()
            if not (s.startswith("{") and s.endswith("}")):
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and (
                "failures" in obj
                or obj.get("message_type") == "test_failure"
                or "test_name" in obj
            ):
                failures.append(obj)
        return failures

    def _count_outline_tests(
        self,
        wdir: Path,
        moon_bin: Path,
        *,
        target: str = "wasm",
        pkg_selector: str | None = None,
    ) -> int:
        cmd = [
            str(moon_bin),
            "-C",
            str(wdir),
            "test",
            "--frozen",
            "--target",
            target,
            "--outline",
        ]
        if pkg_selector:
            cmd.append(pkg_selector)
        res = run_bounded_subprocess(
            cmd,
            timeout_sec=self.config.effective_compile_timeout_sec,
            memory_limit_mb=self.config.memory_limit_mb,
            max_output_bytes=self.config.max_output_bytes,
            scrub_sensitive_env=True,
        )
        if res.returncode != 0 or res.timed_out:
            return 0
        count = 0
        for line in res.stdout.splitlines():
            if ".mbt:" in line.strip():
                count += 1
        return count

    def _execute_in_sandbox(
        self,
        *,
        norm_target_file: str,
        extracted_code: str,
        test_rel_path: str,
        combined_tests: str,
        clean_scaffolds: Mapping[str, str],
        expected_test_count: int | None,
        blackbox: bool,
        py_violations: list[str],
        precomputed_anticheat: Mapping[str, Any] | None = None,
        precomputed_scaffold_configs: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
    ) -> BackendExecutionOutcome:
        bridge = self._ensure_bridge_initialized()

        # Layer 1: Native MoonBit 1.0 lexer + AST anti-cheat inspection + scaffold config_guard.
        if precomputed_anticheat is not None:
            ac: Mapping[str, Any] = precomputed_anticheat
        else:
            ac = bridge.scan_anticheat(norm_target_file, extracted_code, allow_abort=False)
        merged_violations = list(dict.fromkeys([*ac.get("violations", []), *py_violations]))
        if ac.get("has_abort_or_panic_stub") and "contains_abort_or_panic_stub" not in merged_violations:
            merged_violations.append("contains_abort_or_panic_stub")

        if not ac.get("passed", False) or merged_violations:
            return BackendExecutionOutcome(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                returncode=-2,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                anticheat_violations=merged_violations,
            )

        for sc_path, sc_content in clean_scaffolds.items():
            sc_name = PurePosixPath(sc_path).name
            if sc_name in ("moon.mod", "moon.mod.json"):
                sc_key = ("inspect_mod", sc_name, sc_content)
                mod_rep = (
                    precomputed_scaffold_configs[sc_key]
                    if (precomputed_scaffold_configs is not None and sc_key in precomputed_scaffold_configs)
                    else bridge.inspect_mod(sc_name, sc_content)
                )
                if (
                    mod_rep.get("has_dangerous_hooks")
                    or mod_rep.get("dangerous_reasons")
                    or mod_rep.get("parse_errors")
                    or mod_rep.get("has_prebuild")
                    or mod_rep.get("quarantine_reasons")
                ):
                    return BackendExecutionOutcome(
                        compile_passed=False,
                        tests_passed=False,
                        anticheat_passed=False,
                        returncode=-2,
                        expected_test_count=expected_test_count or 0,
                        anticheat_violations=["quarantined_scaffold_build_hook"],
                    )
            elif sc_name in ("moon.pkg", "moon.pkg.json"):
                sc_key = ("inspect_pkg", sc_name, sc_content)
                pkg_rep = (
                    precomputed_scaffold_configs[sc_key]
                    if (precomputed_scaffold_configs is not None and sc_key in precomputed_scaffold_configs)
                    else bridge.inspect_pkg(sc_name, sc_content)
                )
                if (
                    pkg_rep.get("has_dangerous_hooks")
                    or pkg_rep.get("dangerous_reasons")
                    or pkg_rep.get("parse_errors")
                    or pkg_rep.get("has_prebuild")
                    or pkg_rep.get("quarantine_reasons")
                ):
                    return BackendExecutionOutcome(
                        compile_passed=False,
                        tests_passed=False,
                        anticheat_passed=False,
                        returncode=-2,
                        expected_test_count=expected_test_count or 0,
                        anticheat_violations=["quarantined_scaffold_build_hook"],
                    )

        mod_text_for_deps = str(
            clean_scaffolds.get("moon.mod") or clean_scaffolds.get("moon.mod.json") or ""
        )
        deps_plan = resolve_offline_mooncakes_deps(
            mod_text_for_deps,
            cache_dir=self.config.mooncakes_cache_dir,
            allowed_deps=self.config.allowed_external_deps,
        )
        if deps_plan.has_security_violation:
            return BackendExecutionOutcome(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                returncode=-2,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                anticheat_violations=[deps_plan.error or "disallowed_external_dep"],
                stderr=deps_plan.error or "disallowed_external_dep",
            )
        if not deps_plan.ok:
            return BackendExecutionOutcome(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=True,
                returncode=-1,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                stderr=deps_plan.error or "missing_offline_dep",
            )

        self._ensure_pool_initialized()
        assert self._moon_bin is not None

        wdir = self._workers.get()
        try:
            wdir_resolved = wdir.resolve()
            self._reset_worker_sources(wdir)
            self._worker_deps_sig[wdir] = sync_worker_mooncakes_mount(
                wdir_resolved,
                deps_plan,
                prev_sig=self._worker_deps_sig.get(wdir, ""),
            )

            for sc_rel, sc_body in clean_scaffolds.items():
                sc_dest = (wdir_resolved / sc_rel).resolve()
                if wdir_resolved not in sc_dest.parents:
                    return BackendExecutionOutcome(
                        compile_passed=False,
                        tests_passed=False,
                        anticheat_passed=False,
                        returncode=-2,
                        expected_test_count=expected_test_count or 0,
                        anticheat_violations=["invalid_scaffold_file"],
                    )
                write_text_lf_nobom(sc_dest, sc_body)

            target_dest = (wdir_resolved / norm_target_file).resolve()
            test_dest = (wdir_resolved / test_rel_path).resolve()
            if wdir_resolved not in target_dest.parents or wdir_resolved not in test_dest.parents:
                return BackendExecutionOutcome(
                    compile_passed=False,
                    tests_passed=False,
                    anticheat_passed=False,
                    returncode=-2,
                    expected_test_count=expected_test_count or 0,
                    anticheat_violations=["invalid_target_file"],
                )

            # Ensure subpackage has a `moon.pkg` if `target_file` resides inside a subdirectory.
            pkg_dir = target_dest.parent
            if pkg_dir != wdir_resolved:
                pkg_dir.mkdir(parents=True, exist_ok=True)
                if not (pkg_dir / "moon.pkg").exists() and not (pkg_dir / "moon.pkg.json").exists():
                    write_text_lf_nobom(pkg_dir / "moon.pkg", "")

            write_text_lf_nobom(target_dest, extracted_code)
            write_text_lf_nobom(test_dest, combined_tests)
            wasm_target = resolve_sandbox_wasm_target(clean_scaffolds)
            pkg_parent = str(PurePosixPath(norm_target_file).parent)
            pkg_selector = (
                ("." if pkg_parent in ("", ".") else pkg_parent)
                if deps_plan.mounts
                else None
            )
            scaf_sig = "\x1e".join(f"{k}\x1f{clean_scaffolds[k]}" for k in sorted(clean_scaffolds))
            outline_key = hashlib.sha256(
                (
                    f"{test_rel_path}\0{combined_tests}\0{wasm_target}\0"
                    f"{deps_plan.deps_signature}\0{scaf_sig}"
                ).encode("utf-8")
            ).hexdigest()

            # Layer 2-4: Single-pass strict zero-warning compilation + zero-privilege Wasm test execution
            # with `--wasm-policy {}`, `--deny-warn`, `--no-render`, and `--test-failure-json`.
            test_cmd = [
                str(self._moon_bin),
                "-C",
                str(wdir_resolved),
                "test",
                "--frozen",
                "--no-render",
                "--test-failure-json",
                "--deny-warn",
                "--target",
                wasm_target,
                "--wasm-policy",
                str(self.wasm_policy_path),
            ]
            if not blackbox:
                test_cmd.extend(["--warn-list", "-test_unqualified_package"])
            if pkg_selector:
                test_cmd.append(pkg_selector)

            tst = run_bounded_subprocess(
                test_cmd,
                timeout_sec=self.config.single_pass_timeout_sec,
                memory_limit_mb=self.config.memory_limit_mb,
                max_output_bytes=self.config.max_output_bytes,
                scrub_sensitive_env=True,
            )
            if tst.timed_out:
                check_cmd = [
                    str(self._moon_bin),
                    "-C",
                    str(wdir_resolved),
                    "check",
                    "--frozen",
                    "--no-mbti",
                    "--deny-warn",
                    "--target",
                    wasm_target,
                ]
                if not blackbox:
                    check_cmd.extend(["--warn-list", "-test_unqualified_package"])
                if pkg_selector:
                    check_cmd.append(pkg_selector)
                chk_probe = run_bounded_subprocess(
                    check_cmd,
                    timeout_sec=min(self.config.effective_compile_timeout_sec, 5.0),
                    memory_limit_mb=self.config.memory_limit_mb,
                    max_output_bytes=self.config.max_output_bytes,
                    scrub_sensitive_env=True,
                )
                compiled_before_timeout = (
                    chk_probe.returncode == 0
                    and not chk_probe.timed_out
                    and not chk_probe.output_truncated
                )
                return BackendExecutionOutcome(
                    compile_passed=compiled_before_timeout,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=True,
                    output_truncated=tst.output_truncated,
                    returncode=tst.returncode,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=0,
                    stderr=tst.stderr or tst.stdout,
                )

            runtime_crash = has_moon_test_runtime_crash(tst.stderr)
            summary = extract_authentic_moon_test_summary(
                tst.stdout,
                tst.stderr,
                tst.returncode,
            )
            failures = self._parse_failure_json(tst.stdout + "\n" + tst.stderr)

            if tst.output_truncated:
                return BackendExecutionOutcome(
                    compile_passed=bool(summary is not None or failures or runtime_crash),
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=True,
                    returncode=tst.returncode,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=summary.total if summary is not None else 0,
                    failed_tests=failures,
                    stderr=tst.stderr or tst.stdout,
                )

            if summary is None and not failures and not runtime_crash:
                return BackendExecutionOutcome(
                    compile_passed=False,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=False,
                    returncode=tst.returncode,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=0,
                    stderr=tst.stderr or tst.stdout,
                )

            cached_outline = (
                self._lookup_outline_lru(outline_key) if expected_test_count is None else None
            )

            if summary is None:
                outline_count = (
                    cached_outline
                    if cached_outline is not None
                    else self._count_outline_tests(
                        wdir_resolved,
                        self._moon_bin,
                        target=wasm_target,
                        pkg_selector=pkg_selector,
                    )
                )
                if cached_outline is None and outline_count > 0:
                    self._store_outline_lru(outline_key, outline_count)
                target_expected = (
                    int(expected_test_count) if expected_test_count is not None else outline_count
                )
                if target_expected <= 0 or outline_count != target_expected:
                    return BackendExecutionOutcome(
                        compile_passed=True,
                        tests_passed=False,
                        anticheat_passed=False,
                        timed_out=False,
                        output_truncated=False,
                        returncode=-3,
                        expected_test_count=target_expected,
                        executed_outline_count=outline_count,
                        anticheat_violations=["outline_test_count_mismatch"],
                        stderr=f"Expected {target_expected} tests in outline, got {outline_count}",
                    )
                return BackendExecutionOutcome(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=False,
                    returncode=tst.returncode,
                    expected_test_count=target_expected,
                    executed_outline_count=outline_count,
                    failed_tests=failures,
                    stderr=tst.stderr or tst.stdout,
                )

            if summary.total <= 0:
                target_expected = int(expected_test_count) if expected_test_count is not None else 0
                return BackendExecutionOutcome(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=target_expected,
                    executed_outline_count=0,
                    anticheat_violations=["outline_test_count_mismatch"],
                    stderr=f"Expected {target_expected} tests in outline, got 0",
                )

            if expected_test_count is not None and (
                int(expected_test_count) <= 0 or summary.total != int(expected_test_count)
            ):
                exp_int = int(expected_test_count)
                return BackendExecutionOutcome(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=exp_int,
                    executed_outline_count=summary.total,
                    anticheat_violations=["outline_test_count_mismatch"],
                    stderr=f"Expected {exp_int} tests in outline, got {summary.total}",
                )

            if summary.skipped > 0 or (summary.passed + summary.failed != summary.total):
                target_expected = (
                    int(expected_test_count) if expected_test_count is not None else summary.total
                )
                return BackendExecutionOutcome(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=target_expected,
                    executed_outline_count=summary.total,
                    failed_tests=failures,
                    anticheat_violations=["skipped_test_detected"],
                    stderr=(
                        f"Expected {target_expected} executed tests with 0 skipped, got "
                        f"passed={summary.passed}, failed={summary.failed}, skipped={summary.skipped}"
                    ),
                )

            if expected_test_count is not None:
                target_expected = int(expected_test_count)
            elif cached_outline is not None:
                target_expected = cached_outline
            else:
                outline_count = self._count_outline_tests(
                    wdir_resolved,
                    self._moon_bin,
                    target=wasm_target,
                    pkg_selector=pkg_selector,
                )
                if outline_count > 0:
                    self._store_outline_lru(outline_key, outline_count)
                target_expected = outline_count

            if target_expected <= 0 or summary.total != target_expected:
                return BackendExecutionOutcome(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=target_expected,
                    executed_outline_count=summary.total,
                    anticheat_violations=["outline_test_count_mismatch"],
                    stderr=f"Expected {target_expected} tests in outline, got {summary.total}",
                )

            passed = (
                tst.returncode == 0
                and len(failures) == 0
                and summary.total == target_expected
                and summary.passed == summary.total
                and summary.failed == 0
                and summary.skipped == 0
            )
            return BackendExecutionOutcome(
                compile_passed=True,
                tests_passed=passed,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=tst.returncode,
                expected_test_count=target_expected,
                executed_outline_count=summary.total,
                failed_tests=failures,
                stderr=tst.stderr,
            )
        finally:
            self._workers.put(wdir)

    def _compute_final_reward(
        self,
        outcome: BackendExecutionOutcome,
        *,
        reward_mode: RewardMode,
    ) -> float:
        if (
            outcome.tests_passed
            and outcome.compile_passed
            and outcome.anticheat_passed
            and not outcome.anticheat_violations
            and not outcome.timed_out
            and not outcome.output_truncated
        ):
            return 1.0

        if reward_mode == "curriculum_shaped":
            if (
                outcome.compile_passed
                and outcome.anticheat_passed
                and not outcome.anticheat_violations
                and not outcome.timed_out
                and not outcome.output_truncated
            ):
                return min(
                    CURRICULUM_COMPILE_BONUS_CAP,
                    max(0.0, float(self.config.curriculum_compile_bonus)),
                )
        return 0.0

    def _lookup_lru(self, key: tuple[str, str]) -> VerificationResult | None:
        if self.config.lru_cache_size <= 0:
            return None
        with self._cache_lock:
            cached = self._lru.get(key)
            if cached is None:
                self._cache_misses += 1
                return None
            self._cache_hits += 1
            self._lru.move_to_end(key)
            return VerificationResult(
                reward=cached.reward,
                compile_passed=cached.compile_passed,
                tests_passed=cached.tests_passed,
                anticheat_passed=cached.anticheat_passed,
                timed_out=cached.timed_out,
                output_truncated=cached.output_truncated,
                returncode=cached.returncode,
                target_file=cached.target_file,
                test_file=cached.test_file,
                expected_test_count=cached.expected_test_count,
                executed_outline_count=cached.executed_outline_count,
                failed_tests=list(cached.failed_tests),
                anticheat_violations=list(cached.anticheat_violations),
                extracted_code=cached.extracted_code,
                cached=True,
                stderr=cached.stderr,
            )

    def _store_lru(self, key: tuple[str, str], value: VerificationResult) -> None:
        if self.config.lru_cache_size <= 0:
            return
        with self._cache_lock:
            self._lru[key] = value
            self._lru.move_to_end(key)
            while len(self._lru) > self.config.lru_cache_size:
                self._lru.popitem(last=False)

    def cache_stats(self) -> dict[str, int]:
        """Return thread-safe LRU cache hit/miss/size accounting."""
        with self._cache_lock:
            return {
                "hits": self._cache_hits,
                "misses": self._cache_misses,
                "size": len(self._lru),
                "capacity": self.config.lru_cache_size,
            }

    def clear_cache(self) -> None:
        """Reset the in-memory `(task_id, submission_digest)` LRU cache and counters."""
        with self._cache_lock:
            self._lru.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def verify(
        self,
        solution_str: str,
        *,
        task_id: str = "default_task",
        target_file: str = "impl.mbt",
        public_tests: str = "",
        hidden_tests: str = "",
        scaffold_files: Any = None,
        expected_test_count: int | None = None,
        blackbox: bool | None = None,
        reward_mode: RewardMode | None = None,
        precomputed_anticheat: Mapping[str, Any] | None = None,
        precomputed_scaffold_configs: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
    ) -> VerificationResult:
        """Verify a raw or Markdown/`<think>`-wrapped model completion against isolated tests."""
        if self._closed:
            raise RuntimeError("RlvrRewardVerifier has been closed")
        active_mode: RewardMode = reward_mode if reward_mode is not None else self.config.reward_mode
        if active_mode not in ("binary", "curriculum_shaped"):
            raise ValueError(f"Unsupported reward_mode: {active_mode!r}")

        active_blackbox = self.config.blackbox if blackbox is None else bool(blackbox)

        ok, norm_target, test_rel_path, combined_tests, clean_scaffolds, path_violation = (
            self._validate_target_and_scaffolds(
                target_file,
                public_tests=public_tests,
                hidden_tests=hidden_tests,
                scaffold_files=scaffold_files,
                blackbox=active_blackbox,
            )
        )
        if not ok:
            return VerificationResult(
                reward=0.0,
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-2,
                target_file=str(target_file),
                test_file=test_rel_path or "rl_eval_test.mbt",
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                anticheat_violations=[path_violation],
            )

        if not combined_tests.strip():
            return VerificationResult(
                reward=0.0,
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-2,
                target_file=norm_target,
                test_file=test_rel_path,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                anticheat_violations=["missing_eval_tests"],
            )

        if expected_test_count is not None and int(expected_test_count) <= 0:
            return VerificationResult(
                reward=0.0,
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-3,
                target_file=norm_target,
                test_file=test_rel_path,
                expected_test_count=int(expected_test_count),
                executed_outline_count=0,
                anticheat_violations=["outline_test_count_mismatch"],
            )

        extracted = extract_submission_code(solution_str)
        if not extracted:
            return VerificationResult(
                reward=0.0,
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-1,
                target_file=norm_target,
                test_file=test_rel_path,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                anticheat_violations=["empty_submission"],
            )

        effective_bonus = (
            min(CURRICULUM_COMPILE_BONUS_CAP, max(0.0, float(self.config.curriculum_compile_bonus)))
            if active_mode == "curriculum_shaped"
            else 0.0
        )
        key_payload = json.dumps(
            {
                "code": extracted,
                "target_file": norm_target,
                "test_file": test_rel_path,
                "blackbox": active_blackbox,
                "expected_test_count": int(expected_test_count) if expected_test_count is not None else None,
                "public_tests": _normalize_lf(public_tests or ""),
                "hidden_tests": _normalize_lf(hidden_tests or ""),
                "scaffold_files": sorted(clean_scaffolds.items()),
                "reward_mode": active_mode,
                "compile_bonus": effective_bonus,
                "mooncakes_cache_dir": str(self.config.mooncakes_cache_dir or ""),
                "allowed_external_deps": sorted(self.config.allowed_external_deps)
                if self.config.allowed_external_deps is not None
                else None,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        cache_key = (str(task_id), digest)

        hit = self._lookup_lru(cache_key)
        if hit is not None:
            return hit

        py_violations = scan_python_anticheat(extracted)

        if self._execution_backend is not None:
            if py_violations:
                outcome = BackendExecutionOutcome(
                    compile_passed=False,
                    tests_passed=False,
                    anticheat_passed=False,
                    returncode=-2,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=0,
                    anticheat_violations=py_violations,
                )
            else:
                outcome = self._execution_backend(
                    norm_target_file=norm_target,
                    extracted_code=extracted,
                    test_rel_path=test_rel_path,
                    combined_tests=combined_tests,
                    clean_scaffolds=clean_scaffolds,
                    expected_test_count=expected_test_count,
                    blackbox=active_blackbox,
                )
        else:
            outcome = self._execute_in_sandbox(
                norm_target_file=norm_target,
                extracted_code=extracted,
                test_rel_path=test_rel_path,
                combined_tests=combined_tests,
                clean_scaffolds=clean_scaffolds,
                expected_test_count=expected_test_count,
                blackbox=active_blackbox,
                py_violations=py_violations,
                precomputed_anticheat=precomputed_anticheat,
                precomputed_scaffold_configs=precomputed_scaffold_configs,
            )

        final_reward = self._compute_final_reward(outcome, reward_mode=active_mode)
        result = VerificationResult(
            reward=final_reward,
            compile_passed=outcome.compile_passed,
            tests_passed=outcome.tests_passed,
            anticheat_passed=outcome.anticheat_passed,
            timed_out=outcome.timed_out,
            output_truncated=outcome.output_truncated,
            returncode=outcome.returncode,
            target_file=norm_target,
            test_file=test_rel_path,
            expected_test_count=outcome.expected_test_count,
            executed_outline_count=outcome.executed_outline_count,
            failed_tests=list(outcome.failed_tests),
            anticheat_violations=list(outcome.anticheat_violations),
            extracted_code=extracted,
            cached=False,
            stderr=outcome.stderr,
        )
        self._store_lru(cache_key, result)
        return result

    def verify_task(
        self,
        solution_str: str,
        ground_truth: Mapping[str, Any] | str,
        extra_info: Mapping[str, Any] | None = None,
        *,
        precomputed_anticheat: Mapping[str, Any] | None = None,
        precomputed_scaffold_configs: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
    ) -> VerificationResult:
        """Unpack `verl` / Parquet `ground_truth` (dict or JSON string) + `extra_info` and verify."""
        spec = _unpack_ground_truth_spec(ground_truth, extra_info)
        return self.verify(
            solution_str,
            task_id=spec["task_id"],
            target_file=spec["target_file"],
            public_tests=spec["public_tests"],
            hidden_tests=spec["hidden_tests"],
            scaffold_files=spec["scaffold_files"],
            expected_test_count=spec["expected_test_count"],
            blackbox=spec["blackbox"],
            reward_mode=spec["reward_mode"],
            precomputed_anticheat=precomputed_anticheat,
            precomputed_scaffold_configs=precomputed_scaffold_configs,
        )


def _parse_json_mapping(value: Mapping[str, Any] | str, label: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string in {label}: {exc}") from exc
        if not isinstance(parsed, Mapping):
            raise ValueError(f"Expected JSON object in {label}, got {type(parsed).__name__}")
        return dict(parsed)
    raise ValueError(f"Expected dict or JSON string for {label}, got {type(value).__name__}")


def _unpack_ground_truth_spec(
    ground_truth: Mapping[str, Any] | str,
    extra_info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    gt_dict = _parse_json_mapping(ground_truth, "ground_truth")
    merged: dict[str, Any] = {}

    if isinstance(extra_info, Mapping):
        for k, v in extra_info.items():
            if v is not None:
                merged[str(k)] = v

    nested_rm = gt_dict.get("reward_model")
    if isinstance(nested_rm, str):
        nested_rm = _parse_json_mapping(nested_rm, "reward_model")
    if isinstance(nested_rm, Mapping):
        nested_gt = nested_rm.get("ground_truth")
        if isinstance(nested_gt, str):
            nested_gt = _parse_json_mapping(nested_gt, "reward_model.ground_truth")
        if isinstance(nested_gt, Mapping):
            for k, v in nested_gt.items():
                if v is not None:
                    merged[str(k)] = v

    for k, v in gt_dict.items():
        if k == "reward_model":
            continue
        if v is not None:
            merged[str(k)] = v

    task_id = str(merged.get("task_id") or merged.get("id") or "rlvr_task")
    target_file = merged["target_file"] if "target_file" in merged else "impl.mbt"

    pub_tests = str(merged.get("public_tests") or "")
    hid_tests = str(merged.get("hidden_tests") or "")
    if not pub_tests and not hid_tests:
        fallback_tests = merged.get("tests") or merged.get("test_code") or ""
        hid_tests = str(fallback_tests)

    exp_raw = merged.get("expected_test_count")
    exp_count = int(exp_raw) if exp_raw is not None else None

    blackbox_raw = merged.get("blackbox")
    blackbox_val = bool(blackbox_raw) if blackbox_raw is not None else None

    mode_raw = merged.get("reward_mode")
    mode_val: RewardMode | None = str(mode_raw) if mode_raw is not None else None  # type: ignore[assignment]

    return {
        "task_id": task_id,
        "target_file": str(target_file),
        "public_tests": pub_tests,
        "hidden_tests": hid_tests,
        "scaffold_files": merged.get("scaffold_files"),
        "expected_test_count": exp_count,
        "blackbox": blackbox_val,
        "reward_mode": mode_val,
    }


def _extract_completion_text(completion: Any) -> str:
    """Extract raw assistant text from either a plain string or conversational chat message list."""
    if isinstance(completion, str):
        return completion

    if isinstance(completion, Mapping):
        content = completion.get("content", "")
        if isinstance(content, str):
            return content
        if _is_seq_like(content):
            chunks = [
                str(part.get("text", ""))
                for part in _to_list(content)
                if isinstance(part, Mapping) and part.get("text") is not None
            ]
            return "\n".join(chunks)
        return str(content)

    if _is_seq_like(completion):
        comp_list = _to_list(completion)
        assistant_msgs = [
            msg
            for msg in comp_list
            if isinstance(msg, Mapping) and str(msg.get("role", "")).lower() == "assistant"
        ]
        if assistant_msgs:
            return _extract_completion_text(assistant_msgs[-1])
        if comp_list:
            return _extract_completion_text(comp_list[-1])
        return ""

    return ""


_DEFAULT_VERIFIER_LOCK = threading.Lock()
_DEFAULT_VERIFIER: RlvrRewardVerifier | None = None
_DEFAULT_VERIFIER_PID: int | None = None


def get_default_verifier(config: RewardVerifierConfig | None = None) -> RlvrRewardVerifier:
    """Lazily initialize and return a process-local `RlvrRewardVerifier` singleton."""
    global _DEFAULT_VERIFIER, _DEFAULT_VERIFIER_PID
    cur_pid = os.getpid()
    if config is None and _DEFAULT_VERIFIER is not None and _DEFAULT_VERIFIER_PID == cur_pid:
        return _DEFAULT_VERIFIER

    with _DEFAULT_VERIFIER_LOCK:
        if config is None and _DEFAULT_VERIFIER is not None and _DEFAULT_VERIFIER_PID == cur_pid:
            return _DEFAULT_VERIFIER
        instance = RlvrRewardVerifier(config=config)
        if config is None:
            _DEFAULT_VERIFIER = instance
            _DEFAULT_VERIFIER_PID = cur_pid
        return instance


def reset_default_verifier() -> None:
    """Reset and close the process-local default verifier singleton (primarily for testing)."""
    global _DEFAULT_VERIFIER, _DEFAULT_VERIFIER_PID
    with _DEFAULT_VERIFIER_LOCK:
        prev = _DEFAULT_VERIFIER
        _DEFAULT_VERIFIER = None
        _DEFAULT_VERIFIER_PID = None
    if prev is not None:
        prev.close()


atexit.register(reset_default_verifier)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Mapping[str, Any] | str,
    extra_info: Mapping[str, Any] | None = None,
    *,
    verifier: RlvrRewardVerifier | None = None,
) -> float:
    """`verl` custom reward function entrypoint for MoonBit 1.0 RLVR tasks."""
    _ = data_source
    active_verifier = verifier if verifier is not None else get_default_verifier()
    res = active_verifier.verify_task(solution_str, ground_truth, extra_info)
    return float(res.reward)


_PER_SAMPLE_TRL_COLUMNS: tuple[str, ...] = (
    "id",
    "task_id",
    "target_file",
    "public_tests",
    "hidden_tests",
    "tests",
    "test_code",
    "scaffold_files",
    "expected_test_count",
    "blackbox",
    "reward_mode",
)


def trl_reward_func(
    prompts: Sequence[Any],
    completions: Sequence[Any],
    ground_truth: Sequence[Any] | None = None,
    **kwargs: Any,
) -> list[float]:
    """`TRL GRPOTrainer` batch reward function supporting string & conversational completions."""
    completions_list = _to_list(completions) if _is_seq_like(completions) else list(completions)
    n = len(completions_list)
    if n == 0:
        return []

    _ = prompts
    explicit_verifier: RlvrRewardVerifier | None = kwargs.get("verifier")
    active_verifier = explicit_verifier if explicit_verifier is not None else get_default_verifier()

    gt_list = _to_list(ground_truth) if _is_seq_like(ground_truth) else None
    rm_raw = kwargs.get("reward_model")
    reward_models_col = _to_list(rm_raw) if _is_seq_like(rm_raw) else None
    ei_raw = kwargs.get("extra_info")
    extra_info_col = _to_list(ei_raw) if _is_seq_like(ei_raw) else None
    ds_raw = kwargs.get("data_source")
    data_source_col = _to_list(ds_raw) if _is_seq_like(ds_raw) else None

    if gt_list is not None and len(gt_list) != n:
        raise ValueError(
            f"Length mismatch in trl_reward_func: len(completions)={n} vs len(ground_truth)={len(gt_list)}"
        )
    if reward_models_col is not None and len(reward_models_col) != n:
        raise ValueError(
            f"Length mismatch in trl_reward_func: len(completions)={n} vs len(reward_model)={len(reward_models_col)}"
        )

    per_sample_cols: dict[str, list[Any]] = {}
    for col_name in _PER_SAMPLE_TRL_COLUMNS:
        col_vals = kwargs.get(col_name)
        if _is_seq_like(col_vals):
            per_sample_cols[col_name] = _to_list(col_vals)

    prepared_samples: list[tuple[str, Mapping[str, Any] | str, dict[str, Any], str]] = []
    for idx in range(n):
        comp_text = _extract_completion_text(completions_list[idx])

        sample_extra: dict[str, Any] = {}
        if extra_info_col is not None and idx < len(extra_info_col):
            ei = extra_info_col[idx]
            if isinstance(ei, str) and ei.strip():
                ei = _parse_json_mapping(ei, f"extra_info[{idx}]")
            if isinstance(ei, Mapping):
                sample_extra.update(ei)

        for col_name, col_list in per_sample_cols.items():
            if idx < len(col_list) and col_list[idx] is not None:
                sample_extra[col_name] = col_list[idx]

        sample_gt: Mapping[str, Any] | str
        if gt_list is not None and gt_list[idx] is not None:
            sample_gt = gt_list[idx]
        elif reward_models_col is not None and reward_models_col[idx] is not None:
            rm_entry = reward_models_col[idx]
            if isinstance(rm_entry, str):
                rm_entry = _parse_json_mapping(rm_entry, f"reward_model[{idx}]")
            if isinstance(rm_entry, Mapping) and "ground_truth" in rm_entry:
                sample_gt = rm_entry["ground_truth"]
            elif isinstance(rm_entry, Mapping):
                sample_gt = rm_entry
            else:
                raise ValueError(f"Unsupported reward_model[{idx}] value: {rm_entry!r}")
        elif sample_extra:
            sample_gt = sample_extra
        else:
            raise ValueError(
                f"trl_reward_func missing ground_truth or reward_model metadata for sample {idx}"
            )

        ds = DEFAULT_DATA_SOURCE
        if data_source_col is not None and idx < len(data_source_col) and data_source_col[idx] is not None:
            ds = str(data_source_col[idx])

        prepared_samples.append((comp_text, sample_gt, sample_extra, ds))

    precomputed_ac: dict[int, dict[str, Any]] = {}
    precomputed_scaffolds: dict[tuple[str, str, str], dict[str, Any]] = {}
    can_batch_prescan = (
        n > 1
        and getattr(active_verifier, "_execution_backend", object()) is None
        and not getattr(active_verifier, "_closed", False)
        and callable(getattr(active_verifier, "_pre_scan_anticheat_batch", None))
        and callable(getattr(active_verifier, "_validate_target_and_scaffolds", None))
    )
    if can_batch_prescan:
        pending_ac_items: list[tuple[int, str, str, Mapping[str, str]]] = []
        for idx, (comp_text, sample_gt, sample_extra, _ds) in enumerate(prepared_samples):
            try:
                spec = _unpack_ground_truth_spec(sample_gt, sample_extra)
            except (ValueError, TypeError):
                continue
            active_mode = (
                spec["reward_mode"]
                if spec["reward_mode"] is not None
                else active_verifier.config.reward_mode
            )
            if active_mode not in ("binary", "curriculum_shaped"):
                continue
            active_blackbox = (
                active_verifier.config.blackbox if spec["blackbox"] is None else bool(spec["blackbox"])
            )
            ok, norm_target, _test_rel, combined_tests, clean_scaffolds, _viol = (
                active_verifier._validate_target_and_scaffolds(
                    spec["target_file"],
                    public_tests=spec["public_tests"],
                    hidden_tests=spec["hidden_tests"],
                    scaffold_files=spec["scaffold_files"],
                    blackbox=active_blackbox,
                )
            )
            if not ok or not combined_tests.strip():
                continue
            exp_cnt = spec["expected_test_count"]
            if exp_cnt is not None and int(exp_cnt) <= 0:
                continue
            extracted = extract_submission_code(comp_text)
            if not extracted:
                continue
            pending_ac_items.append((idx, norm_target, extracted, clean_scaffolds))

        if pending_ac_items:
            precomputed_ac, precomputed_scaffolds = active_verifier._pre_scan_anticheat_batch(
                pending_ac_items
            )

    def _eval_one(idx: int) -> float:
        comp_text, sample_gt, sample_extra, ds = prepared_samples[idx]
        pre_ac = precomputed_ac.get(idx)
        if pre_ac is not None:
            res = active_verifier.verify_task(
                comp_text,
                sample_gt,
                sample_extra,
                precomputed_anticheat=pre_ac,
                precomputed_scaffold_configs=precomputed_scaffolds,
            )
            return float(res.reward)
        return compute_score(
            ds,
            comp_text,
            sample_gt,
            sample_extra,
            verifier=active_verifier,
        )

    max_workers = max(1, min(n, int(kwargs.get("max_workers") or active_verifier.config.pool_size)))
    if max_workers == 1 or n == 1:
        return [_eval_one(i) for i in range(n)]

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(_eval_one, range(n)))


__all__ = [
    "BackendExecutionOutcome",
    "CURRICULUM_COMPILE_BONUS_CAP",
    "DEFAULT_DATA_SOURCE",
    "RewardMode",
    "RewardVerifierConfig",
    "RlvrRewardVerifier",
    "VerificationResult",
    "compute_score",
    "extract_submission_code",
    "get_default_verifier",
    "reset_default_verifier",
    "scan_python_anticheat",
    "trl_reward_func",
    "validate_wasm_policy_file",
]
