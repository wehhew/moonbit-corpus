"""Warm MoonBit 1.0 Wasm sandbox pool with `--wasm-policy` isolation and LRU caching."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import queue
import re
import threading
from typing import Any, Iterable, Literal, Mapping

from mbcorpus._resources import get_empty_wasm_policy_path
from mbcorpus.io_utils import EXCLUDED_DIRS, force_rmtree, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.config_migrator import (
    parse_supported_targets_expr,
    strip_comments_outside_strings,
)
from mbcorpus.toolchain.mooncakes_deps import (
    DEFAULT_ALLOWED_EXTERNAL_RL_DEPS,
    ResolvedDepsPlan,
    load_manifest_allowed_modules,
    resolve_offline_mooncakes_deps,
    sync_worker_mooncakes_mount,
)
from mbcorpus.toolchain.win_job import run_bounded_subprocess

_PREFERRED_WASM_GC_RE = re.compile(
    r'(?m)(?:^[ \t]*preferred[_-]target[ \t]*=[ \t]*"wasm-gc"|"preferred[_-]target"\s*:\s*"wasm-gc")'
)
_SUPPORTED_TARGETS_RE = re.compile(
    r'(?m)(?:^[ \t]*supported[_-]targets[ \t]*=[ \t]*"([^"\r\n]+)"|"supported[_-]targets"\s*:\s*"([^"\r\n]+)")'
)
_SUPPORTED_TARGETS_ARRAY_RE = re.compile(
    r'(?ms)(?:^[ \t]*supported[_-]targets[ \t]*=[ \t]*\[([^\]]*)\]|"supported[_-]targets"\s*:\s*\[([^\]]*)\])'
)
_WHOLE_LINE_COMMENT_RE = re.compile(r"(?m)^[ \t]*//[^\n]*$")
_QUOTED_STR_RE = re.compile(r'"([^"\r\n]+)"')
_STANDALONE_WASM_RE = re.compile(r"(?<![A-Za-z0-9_-])wasm(?!-gc)(?![A-Za-z0-9_-])")
_MOON_TEST_SUMMARY_LINE_RE = re.compile(
    r"^Total tests:\s*(\d+),\s*passed:\s*(\d+),\s*failed:\s*(\d+)(?:,\s*skipped:\s*(\d+))?\.$"
)
_MOON_TEST_RUNTIME_CRASH_MARKERS: tuple[str, ...] = (
    "failed to execute a MoonBit test",
    "failed to run test for target",
)


@dataclass(frozen=True)
class MoonTestSummary:
    """Structured summary parsed from the final `moon test` summary line."""

    total: int
    passed: int
    failed: int
    skipped: int = 0


def parse_moon_test_summary(stdout: str) -> MoonTestSummary | None:
    """Parse the final authentic `Total tests: N, passed: P, failed: F[, skipped: S].` line.

    Inspects ONLY the final non-empty line of stdout so any earlier user `println(...)`
    output (even if followed by test failure JSON or runner diagnostics) can never match.
    """
    for raw_line in reversed(stdout.splitlines()):
        s = raw_line.strip()
        if not s:
            continue
        m = _MOON_TEST_SUMMARY_LINE_RE.match(s)
        if m:
            return MoonTestSummary(
                total=int(m.group(1)),
                passed=int(m.group(2)),
                failed=int(m.group(3)),
                skipped=int(m.group(4) or 0),
            )
        return None
    return None


def has_moon_test_runtime_crash(stderr: str) -> bool:
    """Detect Wasm test-driver crashes (e.g. stack overflow) where compilation succeeded."""
    return any(marker in stderr for marker in _MOON_TEST_RUNTIME_CRASH_MARKERS)


def extract_authentic_moon_test_summary(
    stdout: str,
    stderr: str,
    returncode: int,
) -> MoonTestSummary | None:
    """Return `MoonTestSummary` only when final-line stdout is consistent with process exit status.

    Rejects summaries whenever a Wasm test-driver crash occurred OR when `returncode != 0`
    while `failed == 0` and `skipped == 0` (which proves user code printed a spoofed final
    line before exiting/crashing abnormally).
    """
    if has_moon_test_runtime_crash(stderr):
        return None
    summary = parse_moon_test_summary(stdout)
    if summary is None:
        return None
    if returncode != 0 and summary.failed == 0 and summary.skipped == 0:
        return None
    return summary


def _extract_supported_targets_text(mod_text: str) -> str:
    """Extract normalized target spec text from string or array `supported_targets`."""
    m_sup = _SUPPORTED_TARGETS_RE.search(mod_text)
    if m_sup:
        return (m_sup.group(1) or m_sup.group(2) or "").lower()
    m_arr = _SUPPORTED_TARGETS_ARRAY_RE.search(mod_text)
    if m_arr:
        raw_arr = _WHOLE_LINE_COMMENT_RE.sub("", m_arr.group(1) or m_arr.group(2) or "")
        items = [s.strip().lower() for s in _QUOTED_STR_RE.findall(raw_arr) if s.strip()]
        return " ".join(items)
    return ""


def resolve_sandbox_wasm_target(
    scaffold_files: Mapping[str, str] | None,
) -> Literal["wasm", "wasm-gc"]:
    """Select strict Wasm sandbox target (`wasm` or `wasm-gc`) from `moon.mod(.json)`.

    Always returns a Wasm-only target (`"wasm"` or `"wasm-gc"`) — never `native`/`js`/`c` —
    so execution remains strictly gated by `--wasm-policy empty_wasm_policy.json`.
    """
    if not scaffold_files:
        return "wasm"
    mod_text = str(scaffold_files.get("moon.mod") or scaffold_files.get("moon.mod.json") or "")
    if not mod_text:
        return "wasm"
    scrubbed = strip_comments_outside_strings(mod_text)
    val = _extract_supported_targets_text(scrubbed)
    enabled, is_explicit = parse_supported_targets_expr(val)
    if is_explicit:
        has_wasm = "wasm" in enabled
        has_wasm_gc = "wasm-gc" in enabled
        if has_wasm_gc and not has_wasm:
            return "wasm-gc"
        if has_wasm and not has_wasm_gc:
            return "wasm"
    if _PREFERRED_WASM_GC_RE.search(scrubbed):
        return "wasm-gc"
    return "wasm"


@dataclass(frozen=True)
class CompilerDiagnostic:
    """Normalized `moonc --output-json` diagnostic with host-sanitized relative paths."""

    error_code: int
    level: str
    filename: str
    loc: str
    message: str
    context: str = ""

    def format_for_prompt(self) -> str:
        code_tag = f" [E{self.error_code:04d}]" if self.error_code > 0 else ""
        loc_tag = f":{self.loc}" if self.loc else ""
        header = f"{self.level.upper()}{code_tag} {self.filename}{loc_tag}: {self.message}"
        if self.context.strip():
            return f"{header}\n{self.context.rstrip()}"
        return header


@dataclass(frozen=True)
class ImplCheckResult:
    """Result of zero-test-mount `moon check --frozen --target wasm --output-json` on `impl.mbt`."""

    passed: bool
    returncode: int
    timed_out: bool
    output_truncated: bool
    diagnostics: list[CompilerDiagnostic] = field(default_factory=list)
    raw_output: str = ""
    cached: bool = False

    @property
    def error_diagnostics(self) -> list[CompilerDiagnostic]:
        return [d for d in self.diagnostics if d.level.lower() == "error"]

    @property
    def has_errors(self) -> bool:
        if any(d.level.lower() == "error" for d in self.diagnostics):
            return True
        return (not self.passed) and (not self.diagnostics)


def parse_moonc_json_diagnostics(
    raw_output: str,
    *,
    default_filename: str = "impl.mbt",
) -> list[CompilerDiagnostic]:
    """Parse `moon check --output-json` JSON lines and strip host temp directory paths."""
    diags: list[CompilerDiagnostic] = []
    for line in raw_output.splitlines():
        s = line.strip()
        if not (s.startswith("{") and s.endswith("}")):
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if obj.get("$message_type") != "diagnostic" and "message" not in obj:
            continue
        raw_path = str(obj.get("path") or default_filename)
        clean_fname = Path(raw_path).name if raw_path else default_filename
        ctx = str(obj.get("context") or "").lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        diags.append(
            CompilerDiagnostic(
                error_code=int(obj.get("error_code") or 0),
                level=str(obj.get("level") or "error"),
                filename=clean_fname,
                loc=str(obj.get("loc") or ""),
                message=str(obj.get("message") or "").strip(),
                context=ctx.rstrip(),
            )
        )
    return diags


@dataclass(frozen=True)
class SnippetEvalResult:
    compile_passed: bool
    tests_passed: bool
    anticheat_passed: bool
    timed_out: bool
    output_truncated: bool
    returncode: int
    expected_test_count: int
    executed_outline_count: int
    failed_tests: list[dict[str, Any]] = field(default_factory=list)
    anticheat_violations: list[str] = field(default_factory=list)
    reward: float = 0.0
    cached: bool = False
    stderr: str = ""


class SnippetSandboxPool:
    """Thread-safe pool of pre-warmed MoonBit 1.0 module directories on disk (`F:\\...`).

    Enforces:
    1. `mbt_core/anticheat` AST/lexer static inspection before compilation.
    2. Black-box `*_test.mbt` / white-box `*_wbtest.mbt` separation so user `impl.mbt`
       cannot shadow assertion helpers or tamper with test files.
    3. Engine-level V8/Wasm capability lockdown via `--target wasm --wasm-policy empty_wasm_policy.json` (`{}`).
    4. Single-pass `moon test --frozen --no-render --test-failure-json --target <wasm|wasm-gc>`
       with combined `compile_timeout_sec + test_timeout_sec` wall-clock budget, verifying
       `returncode == 0`, zero `--test-failure-json` failures, and final-line
       `Total tests: N, passed: P, failed: F[, skipped: S].` (`N == K > 0`, `P == N`,
       `F == 0`, `S == 0`), where ground-truth $K$ comes from explicit `expected_test_count`
       or a cached compiler `moon test --outline` count (never from untrusted stdout).
    """

    def __init__(
        self,
        pool_dir: Path,
        *,
        wasm_policy_path: Path | None = None,
        bridge: MbtCoreBridge | None = None,
        pool_size: int = 2,
        test_timeout_sec: float = 15.0,
        compile_timeout_sec: float | None = None,
        memory_limit_mb: int = 1024,
        max_output_bytes: int = 1_048_576,
        lru_capacity: int = 2048,
        mooncakes_cache_dir: Path | None = None,
        allowed_external_deps: frozenset[str] | Iterable[str] | None = None,
    ) -> None:
        if test_timeout_sec <= 0:
            raise ValueError(f"test_timeout_sec must be > 0, got {test_timeout_sec}")
        resolved_compile_timeout = (
            float(compile_timeout_sec) if compile_timeout_sec is not None else float(test_timeout_sec)
        )
        if resolved_compile_timeout <= 0:
            raise ValueError(f"compile_timeout_sec must be > 0, got {resolved_compile_timeout}")

        self.pool_dir = pool_dir.resolve()
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.bridge = bridge or MbtCoreBridge()
        self.moon_bin, _ = find_moon_binaries()
        self.pool_size = max(1, pool_size)
        self.test_timeout_sec = float(test_timeout_sec)
        self.compile_timeout_sec = resolved_compile_timeout
        self.memory_limit_mb = memory_limit_mb
        self.max_output_bytes = max_output_bytes
        self.mooncakes_cache_dir: Path | None = (
            Path(mooncakes_cache_dir).resolve() if mooncakes_cache_dir is not None else None
        )
        self.allowed_external_deps: frozenset[str] | None = (
            frozenset(str(d).strip() for d in allowed_external_deps if str(d).strip())
            if allowed_external_deps is not None
            else None
        )

        if wasm_policy_path is None:
            self.wasm_policy_path = get_empty_wasm_policy_path()
        else:
            self.wasm_policy_path = wasm_policy_path.resolve()

        self._workers: queue.Queue[Path] = queue.Queue()
        self._worker_deps_sig: dict[Path, str] = {}
        self._cache_lock = threading.Lock()
        self._lru: OrderedDict[tuple[str, str], SnippetEvalResult] = OrderedDict()
        self._check_impl_cache_lock = threading.Lock()
        self._check_impl_lru: OrderedDict[str, ImplCheckResult] = OrderedDict()
        self._outline_cache_lock = threading.Lock()
        self._outline_lru: OrderedDict[str, int] = OrderedDict()
        self._lru_capacity = lru_capacity

        worker_dirs = [self.pool_dir / f"worker_{idx:02d}" for idx in range(self.pool_size)]
        if self.pool_size == 1:
            self._init_worker(worker_dirs[0])
        else:
            with ThreadPoolExecutor(max_workers=self.pool_size) as init_exec:
                futs = [init_exec.submit(self._init_worker, wdir) for wdir in worker_dirs]
                for fut in futs:
                    fut.result()
        for wdir in worker_dirs:
            self._worker_deps_sig[wdir] = ""
            self._workers.put(wdir)

    @property
    def single_pass_timeout_sec(self) -> float:
        """Combined compile + test wall-clock budget for single-pass `moon test`."""
        return self.compile_timeout_sec + self.test_timeout_sec

    @property
    def effective_allowed_external_deps(self) -> frozenset[str] | None:
        """Return effective external dependency allowlist when `mooncakes_cache_dir` is enabled."""
        if self.allowed_external_deps is not None:
            return self.allowed_external_deps
        if self.mooncakes_cache_dir is None:
            return None
        manifest_wl = load_manifest_allowed_modules(self.mooncakes_cache_dir)
        return manifest_wl if manifest_wl is not None else DEFAULT_ALLOWED_EXTERNAL_RL_DEPS

    def _init_worker(self, wdir: Path) -> None:
        wdir.mkdir(parents=True, exist_ok=True)
        write_text_lf_nobom(wdir / "moon.mod", 'name = "sandbox/eval"\nversion = "0.1.0"\n')
        write_text_lf_nobom(wdir / "moon.pkg", "")
        write_text_lf_nobom(wdir / "impl.mbt", "///|\npub fn warmup_id(x : Int) -> Int {\n  x\n}\n")
        write_text_lf_nobom(
            wdir / "eval_test.mbt",
            '///|\ntest "warmup" {\n  assert_eq(@eval.warmup_id(1), 1)\n}\n',
        )
        run_bounded_subprocess(
            [
                str(self.moon_bin),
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
            memory_limit_mb=self.memory_limit_mb,
            scrub_sensitive_env=True,
        )

    @staticmethod
    def _clean_worker_sources(wdir: Path) -> None:
        for child in wdir.iterdir():
            if child.name in ("_build", ".mooncakes"):
                continue
            if child.is_dir():
                force_rmtree(child)
            else:
                child.unlink(missing_ok=True)
        write_text_lf_nobom(wdir / "moon.mod", 'name = "sandbox/eval"\nversion = "0.1.0"\n')
        write_text_lf_nobom(wdir / "moon.pkg", "")

    def count_outline_tests(
        self,
        wdir: Path,
        *,
        target: str = "wasm",
        pkg_selector: str | None = None,
    ) -> int:
        cmd = [str(self.moon_bin), "-C", str(wdir), "test", "--frozen", "--target", target, "--outline"]
        if pkg_selector:
            cmd.append(pkg_selector)
        res = run_bounded_subprocess(
            cmd,
            timeout_sec=self.compile_timeout_sec,
            memory_limit_mb=self.memory_limit_mb,
            scrub_sensitive_env=True,
        )
        if res.returncode != 0:
            return 0
        # Every test entry in `moon test --outline` reports `file.mbt:line:col-line:col <name>`
        count = 0
        for line in res.stdout.splitlines():
            s = line.strip()
            if ".mbt:" in s:
                count += 1
        return count

    @staticmethod
    def _validate_scaffold_rel_path(rel_p: str) -> str | None:
        if not isinstance(rel_p, str) or not rel_p or rel_p != rel_p.strip() or "\x00" in rel_p:
            return None
        if rel_p.startswith(("/", "\\")) or ":" in rel_p:
            return None
        parts = re.split(r"[/\\]", rel_p)
        for seg in parts:
            if not seg or seg in (".", "..") or seg.startswith(".") or seg in EXCLUDED_DIRS:
                return None
        return "/".join(parts)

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
            if isinstance(obj, dict) and ("failures" in obj or obj.get("message_type") == "test_failure" or "test_name" in obj):
                failures.append(obj)
        return failures

    def verify_submission(
        self,
        *,
        task_id: str,
        impl_code: str,
        test_code: str,
        test_filename: str = "eval_test.mbt",
        scaffold_files: Mapping[str, str] | None = None,
        expected_test_count: int | None = None,
        enforce_anticheat: bool = True,
        deny_warn: bool = True,
    ) -> SnippetEvalResult:
        """Compile and test `impl_code` against isolated `test_code` under zero-privilege Wasm."""
        norm_impl = impl_code.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        norm_test = test_code.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        wasm_target = resolve_sandbox_wasm_target(scaffold_files)
        scaf_hash_parts: list[str] = []
        validated_scaffolds: dict[str, str] = {}
        if scaffold_files:
            for k in sorted(scaffold_files):
                if k in ("impl.mbt", test_filename):
                    continue
                safe_k = self._validate_scaffold_rel_path(k)
                if safe_k is None:
                    return SnippetEvalResult(
                        compile_passed=False,
                        tests_passed=False,
                        anticheat_passed=False,
                        timed_out=False,
                        output_truncated=False,
                        returncode=-2,
                        expected_test_count=expected_test_count or 0,
                        executed_outline_count=0,
                        anticheat_violations=["invalid_scaffold_file"],
                        reward=0.0,
                        stderr=f"Rejected unsafe scaffold path: {k!r}",
                    )
                if safe_k in ("impl.mbt", test_filename):
                    continue
                validated_scaffolds[safe_k] = scaffold_files[k]
                scaf_hash_parts.append(f"{safe_k}\x1f{scaffold_files[k]}")

        mod_text_for_deps = str(
            validated_scaffolds.get("moon.mod") or validated_scaffolds.get("moon.mod.json") or ""
        )
        deps_plan = resolve_offline_mooncakes_deps(
            mod_text_for_deps,
            cache_dir=self.mooncakes_cache_dir,
            allowed_deps=self.allowed_external_deps,
        )
        if deps_plan.has_security_violation:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-2,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                anticheat_violations=[deps_plan.error or "disallowed_external_dep"],
                reward=0.0,
                stderr=deps_plan.error or "disallowed_external_dep",
            )
        if not deps_plan.ok:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=-1,
                expected_test_count=expected_test_count or 0,
                executed_outline_count=0,
                reward=0.0,
                stderr=deps_plan.error or "missing_offline_dep",
            )

        scaf_sig = "\x1e".join(scaf_hash_parts)
        digest = hashlib.sha256(
            (
                norm_impl
                + "\0"
                + norm_test
                + "\0"
                + test_filename
                + "\0"
                + str(enforce_anticheat)
                + "\0"
                + str(deny_warn)
                + "\0"
                + wasm_target
                + "\0"
                + str(expected_test_count)
                + "\0"
                + deps_plan.deps_signature
                + "\0"
                + scaf_sig
            ).encode("utf-8")
        ).hexdigest()
        cache_key = (task_id, digest)

        with self._cache_lock:
            if cache_key in self._lru:
                cached_hit = self._lru[cache_key]
                self._lru.move_to_end(cache_key)
                return SnippetEvalResult(
                    compile_passed=cached_hit.compile_passed,
                    tests_passed=cached_hit.tests_passed,
                    anticheat_passed=cached_hit.anticheat_passed,
                    timed_out=cached_hit.timed_out,
                    output_truncated=cached_hit.output_truncated,
                    returncode=cached_hit.returncode,
                    expected_test_count=cached_hit.expected_test_count,
                    executed_outline_count=cached_hit.executed_outline_count,
                    failed_tests=list(cached_hit.failed_tests),
                    anticheat_violations=list(cached_hit.anticheat_violations),
                    reward=cached_hit.reward,
                    cached=True,
                    stderr=cached_hit.stderr,
                )

        if enforce_anticheat:
            ac = self.bridge.scan_anticheat("impl.mbt", norm_impl, allow_abort=False)
            if not ac.get("passed", False):
                res_obj = SnippetEvalResult(
                    compile_passed=False,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-2,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=0,
                    anticheat_violations=list(ac.get("violations", [])),
                    reward=0.0,
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

        wdir = self._workers.get()
        try:
            self._clean_worker_sources(wdir)
            self._worker_deps_sig[wdir] = sync_worker_mooncakes_mount(
                wdir,
                deps_plan,
                prev_sig=self._worker_deps_sig.get(wdir, ""),
            )
            for rel_p, content in validated_scaffolds.items():
                write_text_lf_nobom(wdir / rel_p, content)

            write_text_lf_nobom(wdir / "impl.mbt", norm_impl)
            write_text_lf_nobom(wdir / test_filename, norm_test)

            pkg_selector = "." if deps_plan.mounts else None
            outline_key = hashlib.sha256(
                (
                    f"{test_filename}\0{norm_test}\0{wasm_target}\0"
                    f"{deps_plan.deps_signature}\0{scaf_sig}"
                ).encode("utf-8")
            ).hexdigest()

            test_cmd = [
                str(self.moon_bin),
                "-C",
                str(wdir),
                "test",
                "--frozen",
                "--no-render",
                "--test-failure-json",
                "--target",
                wasm_target,
                "--wasm-policy",
                str(self.wasm_policy_path),
            ]
            if deny_warn:
                test_cmd.append("--deny-warn")
            if test_filename.endswith("_wbtest.mbt"):
                test_cmd.extend(["--warn-list", "-test_unqualified_package"])
            if pkg_selector:
                test_cmd.append(pkg_selector)

            tst = run_bounded_subprocess(
                test_cmd,
                timeout_sec=self.single_pass_timeout_sec,
                memory_limit_mb=self.memory_limit_mb,
                max_output_bytes=self.max_output_bytes,
                scrub_sensitive_env=True,
            )
            if tst.timed_out:
                check_cmd = [
                    str(self.moon_bin),
                    "-C",
                    str(wdir),
                    "check",
                    "--frozen",
                    "--no-mbti",
                    "--target",
                    wasm_target,
                ]
                if deny_warn:
                    check_cmd.append("--deny-warn")
                if test_filename.endswith("_wbtest.mbt"):
                    check_cmd.extend(["--warn-list", "-test_unqualified_package"])
                if pkg_selector:
                    check_cmd.append(pkg_selector)
                chk_probe = run_bounded_subprocess(
                    check_cmd,
                    timeout_sec=min(self.compile_timeout_sec, 5.0),
                    memory_limit_mb=self.memory_limit_mb,
                    max_output_bytes=self.max_output_bytes,
                    scrub_sensitive_env=True,
                )
                compiled_before_timeout = (
                    chk_probe.returncode == 0
                    and not chk_probe.timed_out
                    and not chk_probe.output_truncated
                )
                res_obj = SnippetEvalResult(
                    compile_passed=compiled_before_timeout,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=True,
                    output_truncated=tst.output_truncated,
                    returncode=tst.returncode,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=0,
                    reward=0.0,
                    stderr=tst.stderr or tst.stdout,
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            runtime_crash = has_moon_test_runtime_crash(tst.stderr)
            summary = extract_authentic_moon_test_summary(
                tst.stdout,
                tst.stderr,
                tst.returncode,
            )
            failures = self._parse_failure_json(tst.stdout + "\n" + tst.stderr)

            if tst.output_truncated:
                res_obj = SnippetEvalResult(
                    compile_passed=bool(summary is not None or failures or runtime_crash),
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=True,
                    returncode=tst.returncode,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=summary.total if summary is not None else 0,
                    failed_tests=failures,
                    reward=0.0,
                    stderr=tst.stderr or tst.stdout,
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            if summary is None and not failures and not runtime_crash:
                res_obj = SnippetEvalResult(
                    compile_passed=False,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=False,
                    returncode=tst.returncode,
                    expected_test_count=expected_test_count or 0,
                    executed_outline_count=0,
                    reward=0.0,
                    stderr=tst.stderr or tst.stdout,
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            cached_outline = (
                self._lookup_outline_lru(outline_key)
                if (enforce_anticheat and expected_test_count is None)
                else None
            )

            if summary is None:
                outline_count = (
                    cached_outline
                    if cached_outline is not None
                    else self.count_outline_tests(
                        wdir,
                        target=wasm_target,
                        pkg_selector=pkg_selector,
                    )
                )
                if enforce_anticheat and cached_outline is None and outline_count > 0:
                    self._store_outline_lru(outline_key, outline_count)
                target_expected = (
                    expected_test_count if expected_test_count is not None else outline_count
                )
                if target_expected <= 0 or outline_count != target_expected:
                    res_obj = SnippetEvalResult(
                        compile_passed=True,
                        tests_passed=False,
                        anticheat_passed=False,
                        timed_out=False,
                        output_truncated=False,
                        returncode=-3,
                        expected_test_count=target_expected,
                        executed_outline_count=outline_count,
                        anticheat_violations=["outline_test_count_mismatch"],
                        reward=0.0,
                        stderr=f"Expected {target_expected} tests in outline, got {outline_count}",
                    )
                    self._store_lru(cache_key, res_obj)
                    return res_obj
                res_obj = SnippetEvalResult(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=True,
                    timed_out=False,
                    output_truncated=False,
                    returncode=tst.returncode,
                    expected_test_count=target_expected,
                    executed_outline_count=outline_count,
                    failed_tests=failures,
                    reward=0.0,
                    stderr=tst.stderr or tst.stdout,
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            if summary.total <= 0:
                target_expected = expected_test_count if expected_test_count is not None else 0
                res_obj = SnippetEvalResult(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=target_expected,
                    executed_outline_count=0,
                    anticheat_violations=["outline_test_count_mismatch"],
                    reward=0.0,
                    stderr=f"Expected {target_expected} tests in outline, got 0",
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            if expected_test_count is not None and (
                expected_test_count <= 0 or summary.total != expected_test_count
            ):
                res_obj = SnippetEvalResult(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=expected_test_count,
                    executed_outline_count=summary.total,
                    anticheat_violations=["outline_test_count_mismatch"],
                    reward=0.0,
                    stderr=f"Expected {expected_test_count} tests in outline, got {summary.total}",
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            if summary.skipped > 0 or (summary.passed + summary.failed != summary.total):
                target_expected = (
                    expected_test_count if expected_test_count is not None else summary.total
                )
                res_obj = SnippetEvalResult(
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
                    reward=0.0,
                    stderr=(
                        f"Expected {target_expected} executed tests with 0 skipped, got "
                        f"passed={summary.passed}, failed={summary.failed}, skipped={summary.skipped}"
                    ),
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            if expected_test_count is not None:
                target_expected = expected_test_count
            elif cached_outline is not None:
                target_expected = cached_outline
            else:
                outline_count = self.count_outline_tests(
                    wdir,
                    target=wasm_target,
                    pkg_selector=pkg_selector,
                )
                if enforce_anticheat and outline_count > 0:
                    self._store_outline_lru(outline_key, outline_count)
                target_expected = outline_count

            if target_expected <= 0 or summary.total != target_expected:
                res_obj = SnippetEvalResult(
                    compile_passed=True,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-3,
                    expected_test_count=target_expected,
                    executed_outline_count=summary.total,
                    anticheat_violations=["outline_test_count_mismatch"],
                    reward=0.0,
                    stderr=f"Expected {target_expected} tests in outline, got {summary.total}",
                )
                self._store_lru(cache_key, res_obj)
                return res_obj

            passed = (
                tst.returncode == 0
                and len(failures) == 0
                and summary.total == target_expected
                and summary.passed == summary.total
                and summary.failed == 0
                and summary.skipped == 0
            )
            res_obj = SnippetEvalResult(
                compile_passed=True,
                tests_passed=passed,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=tst.returncode,
                expected_test_count=target_expected,
                executed_outline_count=summary.total,
                failed_tests=failures,
                reward=1.0 if passed else 0.0,
                stderr=tst.stderr,
            )
            self._store_lru(cache_key, res_obj)
            return res_obj
        finally:
            self._workers.put(wdir)

    def preflight_check_package(
        self,
        *,
        task_id: str,
        scaffold_files: Mapping[str, str],
        impl_code: str = "",
        deny_warn: bool = False,
    ) -> SnippetEvalResult:
        """Run a 1-shot `moon check --frozen --no-mbti` package compilation preflight.

        Mounts whitelisted read-only `.mooncakes/` dependencies if configured, skips
        `moon test --outline` and `moon test`, and caches the result in `_lru` so
        broken packages short-circuit in 1 compile instead of N per-function probes.
        """
        norm_impl = impl_code.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        wasm_target = resolve_sandbox_wasm_target(scaffold_files)
        validated_scaffolds: dict[str, str] = {}
        scaf_hash_parts: list[str] = []
        for k in sorted(scaffold_files):
            if norm_impl and k == "impl.mbt":
                continue
            safe_k = self._validate_scaffold_rel_path(k)
            if safe_k is None:
                return SnippetEvalResult(
                    compile_passed=False,
                    tests_passed=False,
                    anticheat_passed=False,
                    timed_out=False,
                    output_truncated=False,
                    returncode=-2,
                    expected_test_count=0,
                    executed_outline_count=0,
                    anticheat_violations=["invalid_scaffold_file"],
                    reward=0.0,
                    stderr=f"Rejected unsafe scaffold path: {k!r}",
                )
            validated_scaffolds[safe_k] = scaffold_files[k]
            scaf_hash_parts.append(f"{safe_k}\x1f{scaffold_files[k]}")

        mod_text_for_deps = str(
            validated_scaffolds.get("moon.mod") or validated_scaffolds.get("moon.mod.json") or ""
        )
        deps_plan = resolve_offline_mooncakes_deps(
            mod_text_for_deps,
            cache_dir=self.mooncakes_cache_dir,
            allowed_deps=self.allowed_external_deps,
        )
        if deps_plan.has_security_violation:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=False,
                timed_out=False,
                output_truncated=False,
                returncode=-2,
                expected_test_count=0,
                executed_outline_count=0,
                anticheat_violations=[deps_plan.error or "disallowed_external_dep"],
                reward=0.0,
                stderr=deps_plan.error or "disallowed_external_dep",
            )
        if not deps_plan.ok:
            return SnippetEvalResult(
                compile_passed=False,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=False,
                output_truncated=False,
                returncode=-1,
                expected_test_count=0,
                executed_outline_count=0,
                reward=0.0,
                stderr=deps_plan.error or "missing_offline_dep",
            )

        digest = hashlib.sha256(
            (
                "preflight\0"
                + norm_impl
                + "\0"
                + str(deny_warn)
                + "\0"
                + wasm_target
                + "\0"
                + deps_plan.deps_signature
                + "\0"
                + "\x1e".join(scaf_hash_parts)
            ).encode("utf-8")
        ).hexdigest()
        cache_key = (f"preflight:{task_id}", digest)
        with self._cache_lock:
            if cache_key in self._lru:
                hit = self._lru[cache_key]
                self._lru.move_to_end(cache_key)
                return SnippetEvalResult(
                    compile_passed=hit.compile_passed,
                    tests_passed=hit.tests_passed,
                    anticheat_passed=hit.anticheat_passed,
                    timed_out=hit.timed_out,
                    output_truncated=hit.output_truncated,
                    returncode=hit.returncode,
                    expected_test_count=0,
                    executed_outline_count=0,
                    anticheat_violations=list(hit.anticheat_violations),
                    reward=hit.reward,
                    cached=True,
                    stderr=hit.stderr,
                )

        wdir = self._workers.get()
        try:
            self._clean_worker_sources(wdir)
            self._worker_deps_sig[wdir] = sync_worker_mooncakes_mount(
                wdir,
                deps_plan,
                prev_sig=self._worker_deps_sig.get(wdir, ""),
            )
            for rel_p, content in validated_scaffolds.items():
                write_text_lf_nobom(wdir / rel_p, content)
            if norm_impl:
                write_text_lf_nobom(wdir / "impl.mbt", norm_impl)

            pkg_selector = "." if deps_plan.mounts else None
            check_cmd = [
                str(self.moon_bin),
                "-C",
                str(wdir),
                "check",
                "--frozen",
                "--no-mbti",
                "--target",
                wasm_target,
            ]
            if deny_warn:
                check_cmd.append("--deny-warn")
            if pkg_selector:
                check_cmd.append(pkg_selector)

            chk = run_bounded_subprocess(
                check_cmd,
                timeout_sec=self.compile_timeout_sec,
                memory_limit_mb=self.memory_limit_mb,
                max_output_bytes=self.max_output_bytes,
                scrub_sensitive_env=True,
            )
            compiled = chk.returncode == 0 and not chk.timed_out and not chk.output_truncated
            res_obj = SnippetEvalResult(
                compile_passed=compiled,
                tests_passed=False,
                anticheat_passed=True,
                timed_out=chk.timed_out,
                output_truncated=chk.output_truncated,
                returncode=chk.returncode,
                expected_test_count=0,
                executed_outline_count=0,
                reward=0.0,
                stderr=chk.stderr or chk.stdout,
            )
            self._store_lru(cache_key, res_obj)
            return res_obj
        finally:
            self._workers.put(wdir)

    def check_impl_only(
        self,
        impl_code: str,
        *,
        context_code: str = "",
        deny_warn: bool = False,
        warn_list: str | None = None,
    ) -> ImplCheckResult:
        """Run `moon check --frozen --target wasm --output-json` on `impl.mbt` ONLY.

        Strictly never mounts `eval_wbtest.mbt` or `eval_test.mbt` and never runs `moon test`.
        Uses an isolated LRU cache (`_check_impl_lru`) separate from `verify_submission._lru`,
        keyed by normalized `impl_code`, `context_code`, `deny_warn`, and `warn_list`.
        """
        norm_impl = impl_code.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        norm_context = context_code.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        warn_key = str(warn_list or "")
        cache_key = hashlib.sha256(
            (
                f"{norm_impl}\0{norm_context}\0deny_warn={int(bool(deny_warn))}\0warn_list={warn_key}"
            ).encode("utf-8")
        ).hexdigest()

        with self._check_impl_cache_lock:
            if cache_key in self._check_impl_lru:
                hit = self._check_impl_lru[cache_key]
                self._check_impl_lru.move_to_end(cache_key)
                return ImplCheckResult(
                    passed=hit.passed,
                    returncode=hit.returncode,
                    timed_out=hit.timed_out,
                    output_truncated=hit.output_truncated,
                    diagnostics=list(hit.diagnostics),
                    raw_output=hit.raw_output,
                    cached=True,
                )

        wdir = self._workers.get()
        try:
            self._clean_worker_sources(wdir)
            self._worker_deps_sig[wdir] = sync_worker_mooncakes_mount(
                wdir,
                ResolvedDepsPlan(),
                prev_sig=self._worker_deps_sig.get(wdir, ""),
            )
            if norm_context.strip():
                write_text_lf_nobom(wdir / "context.mbt", norm_context)
            write_text_lf_nobom(wdir / "impl.mbt", norm_impl)

            cmd = [
                str(self.moon_bin),
                "-C",
                str(wdir),
                "check",
                "--frozen",
                "--no-mbti",
                "--target",
                "wasm",
                "--output-json",
            ]
            if deny_warn:
                cmd.append("--deny-warn")
            if warn_list:
                cmd.extend(["--warn-list", warn_list])

            res = run_bounded_subprocess(
                cmd,
                timeout_sec=self.compile_timeout_sec,
                memory_limit_mb=self.memory_limit_mb,
                max_output_bytes=self.max_output_bytes,
                scrub_sensitive_env=True,
            )
            combined = f"{res.stdout}\n{res.stderr}"
            diags = parse_moonc_json_diagnostics(combined, default_filename="impl.mbt")
            passed = (res.returncode == 0) and (not res.timed_out) and (not res.output_truncated)
            out = ImplCheckResult(
                passed=passed,
                returncode=res.returncode,
                timed_out=res.timed_out,
                output_truncated=res.output_truncated,
                diagnostics=diags,
                raw_output=combined,
                cached=False,
            )
            self._store_check_impl_lru(cache_key, out)
            return out
        finally:
            self._workers.put(wdir)

    def _lookup_outline_lru(self, key: str) -> int | None:
        with self._outline_cache_lock:
            val = self._outline_lru.get(key)
            if val is not None:
                self._outline_lru.move_to_end(key)
            return val

    def _store_outline_lru(self, key: str, count: int) -> None:
        with self._outline_cache_lock:
            self._outline_lru[key] = count
            self._outline_lru.move_to_end(key)
            while len(self._outline_lru) > self._lru_capacity:
                self._outline_lru.popitem(last=False)

    def _store_check_impl_lru(self, key: str, val: ImplCheckResult) -> None:
        with self._check_impl_cache_lock:
            self._check_impl_lru[key] = val
            self._check_impl_lru.move_to_end(key)
            while len(self._check_impl_lru) > self._lru_capacity:
                self._check_impl_lru.popitem(last=False)

    def _store_lru(self, key: tuple[str, str], val: SnippetEvalResult) -> None:
        with self._cache_lock:
            self._lru[key] = val
            self._lru.move_to_end(key)
            while len(self._lru) > self._lru_capacity:
                self._lru.popitem(last=False)

    def format_code(self, source: str) -> str:
        """Canonicalize MoonBit 1.0 source code using `moon fmt` inside a pooled worker."""
        wdir = self._workers.get()
        try:
            self._clean_worker_sources(wdir)
            self._worker_deps_sig[wdir] = sync_worker_mooncakes_mount(
                wdir,
                ResolvedDepsPlan(),
                prev_sig=self._worker_deps_sig.get(wdir, ""),
            )
            target = wdir / "impl.mbt"
            write_text_lf_nobom(target, source)
            res = run_bounded_subprocess(
                [str(self.moon_bin), "-C", str(wdir), "fmt"],
                timeout_sec=15.0,
                memory_limit_mb=self.memory_limit_mb,
                scrub_sensitive_env=True,
            )
            if res.returncode == 0 and target.is_file():
                return target.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
            return source
        finally:
            self._workers.put(wdir)
