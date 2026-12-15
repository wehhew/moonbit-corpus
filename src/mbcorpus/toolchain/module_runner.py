"""Offline multi-package MoonBit module runner with static pre-build hook quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Sequence

from mbcorpus._resources import get_config_path
from mbcorpus.io_utils import iter_project_files, normalize_file_in_place, read_text_bom_safe
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.win_job import SubprocessResult, run_bounded_subprocess

_MOON_TEST_SUMMARY_RE = re.compile(
    r"Total tests:\s*(\d+),\s*passed:\s*(\d+),\s*failed:\s*(\d+)\."
)


@dataclass
class ModuleCheckResult:
    module_dir: Path
    quarantined: bool
    quarantine_reasons: list[str] = field(default_factory=list)
    passed: bool = False
    target_used: str = "wasm-gc"
    returncode: int = -1
    timed_out: bool = False
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    raw_stderr: str = ""
    module_report: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModuleTestResult:
    module_dir: Path
    quarantined: bool
    quarantine_reasons: list[str] = field(default_factory=list)
    passed: bool = False
    target_used: str = "wasm"
    returncode: int = -1
    timed_out: bool = False
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0
    raw_output: str = ""
    module_report: dict[str, Any] = field(default_factory=dict)


class ModuleWorkspaceRunner:
    """Safely inspects and runs `moon check --frozen` on multi-package MoonBit modules."""

    def __init__(
        self,
        bridge: MbtCoreBridge | None = None,
        timeout_sec: float = 45.0,
        memory_limit_mb: int = 1024,
    ) -> None:
        self.bridge = bridge or MbtCoreBridge()
        self.moon_bin, _ = find_moon_binaries()
        self.timeout_sec = timeout_sec
        self.memory_limit_mb = memory_limit_mb

    def inspect_security_and_metadata(
        self,
        module_dir: Path,
        *,
        normalize_sources: bool = True,
    ) -> tuple[bool, list[str], dict[str, Any]]:
        """Statically scan `moon.mod(.json)` and all `moon.pkg(.json)` BEFORE running `moon`."""
        mod_dir = module_dir.resolve()
        reasons: list[str] = []
        mod_report: dict[str, Any] = {}

        mod_file: Path | None = None
        for cand in ("moon.mod", "moon.mod.json"):
            p = mod_dir / cand
            if p.is_file():
                mod_file = p
                break

        if mod_file is None:
            return True, ["missing_moon_mod"], mod_report

        requests: list[dict[str, Any]] = []
        mod_content = normalize_file_in_place(mod_file)
        requests.append(
            {
                "id": "mod",
                "op": "inspect_mod",
                "filename": mod_file.name,
                "content": mod_content,
            }
        )

        pkg_files = list(
            iter_project_files(
                mod_dir,
                filenames=("moon.pkg", "moon.pkg.json"),
            )
        )
        for idx, pf in enumerate(pkg_files):
            pkg_content = normalize_file_in_place(pf)
            rel_name = pf.relative_to(mod_dir).as_posix()
            requests.append(
                {
                    "id": f"pkg_{idx}",
                    "op": "inspect_pkg",
                    "filename": rel_name,
                    "content": pkg_content,
                }
            )

        responses = self.bridge.execute_batch(requests)
        for resp in responses:
            if not resp.get("ok"):
                reasons.append(f"config_inspect_error:{resp.get('error')}")
                continue
            payload = resp["result"]
            if resp["id"] == "mod":
                mod_report = payload
            if payload.get("has_dangerous_hooks"):
                for dr in payload.get("dangerous_reasons", []):
                    reasons.append(f"{payload.get('filename')}: {dr}")

        # Normalize BOM/CRLF on all `.mbt` / `.mbti` files so Windows `moonc` never hits BOM lex error
        if normalize_sources:
            for src_file in iter_project_files(mod_dir, suffixes=(".mbt", ".mbti")):
                normalize_file_in_place(src_file)

        return (len(reasons) > 0), reasons, mod_report

    @staticmethod
    def _select_targets(mod_report: dict[str, Any]) -> list[str]:
        pref = (mod_report.get("preferred_target") or "").strip()
        supp = (mod_report.get("supported_targets") or "").strip()
        targets: list[str] = []
        if pref in ("wasm", "wasm-gc", "native", "js"):
            targets.append(pref)
        for t in ("wasm-gc", "wasm", "native", "js"):
            if f"+{t}" in supp and t not in targets:
                targets.append(t)
        for fallback in ("wasm-gc", "wasm", "native", "js"):
            if fallback not in targets:
                targets.append(fallback)
        return targets

    @staticmethod
    def _parse_json_diagnostics(output: str) -> list[dict[str, Any]]:
        diags: list[dict[str, Any]] = []
        for line in output.splitlines():
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        diags.append(obj)
                except json.JSONDecodeError:
                    pass
        return diags

    @staticmethod
    def _discover_local_package_selectors(module_dir: Path) -> list[str]:
        """Return POSIX relative directories of local packages (excluding `.mooncakes/`)."""
        root = module_dir.resolve()
        selectors: list[str] = []
        seen: set[str] = set()
        for pkg_file in iter_project_files(root, filenames=("moon.pkg", "moon.pkg.json")):
            rel_parent = pkg_file.resolve().parent.relative_to(root).as_posix()
            sel = "." if rel_parent in ("", ".") else rel_parent
            if sel not in seen:
                seen.add(sel)
                selectors.append(sel)
        if not selectors:
            selectors.append(".")
        return selectors

    @staticmethod
    def _has_root_module_warning_or_error(
        diagnostics: Sequence[dict[str, Any]],
        module_dir: Path,
    ) -> bool:
        """Return True if any warning/error diagnostic originates inside `module_dir`
        (excluding mounted `.mooncakes/` dependencies and external cache paths).
        """
        root = module_dir.resolve()
        mc_dir = (root / ".mooncakes").resolve()
        for diag in diagnostics:
            level = str(diag.get("level") or "").strip().lower()
            if level not in ("warning", "error"):
                continue
            raw_path = str(diag.get("path") or "").strip()
            if not raw_path:
                return True
            try:
                diag_path = Path(raw_path).resolve()
            except OSError:
                return True
            if diag_path == mc_dir or mc_dir in diag_path.parents:
                continue
            if diag_path == root or root in diag_path.parents:
                return True
        return False

    def check_module(
        self,
        module_dir: Path,
        *,
        deny_warn: bool = True,
        frozen: bool = True,
    ) -> ModuleCheckResult:
        resolved_dir = module_dir.resolve()
        quarantined, reasons, mod_report = self.inspect_security_and_metadata(resolved_dir)
        if quarantined:
            return ModuleCheckResult(
                module_dir=resolved_dir,
                quarantined=True,
                quarantine_reasons=reasons,
                module_report=mod_report,
            )

        has_workspace_mounts = (resolved_dir / "moon.work").is_file()
        pkg_selectors = (
            self._discover_local_package_selectors(resolved_dir)
            if has_workspace_mounts
            else []
        )
        targets = self._select_targets(mod_report)
        last_res: SubprocessResult | None = None
        last_target = targets[0]
        last_diags: list[dict[str, Any]] = []

        for target in targets[:2]:
            last_target = target
            cmd = [
                str(self.moon_bin),
                "-C",
                str(resolved_dir),
                "check",
                "--output-json",
                "--target",
                target,
            ]
            if frozen:
                cmd.append("--frozen")
            if deny_warn and not has_workspace_mounts:
                cmd.append("--deny-warn")
            if pkg_selectors:
                cmd.extend(pkg_selectors)

            res = run_bounded_subprocess(
                cmd,
                timeout_sec=self.timeout_sec,
                memory_limit_mb=self.memory_limit_mb,
                scrub_sensitive_env=True,
            )
            last_res = res
            diags = self._parse_json_diagnostics(res.stdout + "\n" + res.stderr)
            last_diags = diags
            if res.returncode == 0 and not res.timed_out:
                if deny_warn and has_workspace_mounts:
                    if self._has_root_module_warning_or_error(diags, resolved_dir):
                        continue
                return ModuleCheckResult(
                    module_dir=resolved_dir,
                    quarantined=False,
                    passed=True,
                    target_used=target,
                    returncode=0,
                    timed_out=False,
                    diagnostics=diags,
                    raw_stderr=res.stderr,
                    module_report=mod_report,
                )

        assert last_res is not None
        return ModuleCheckResult(
            module_dir=resolved_dir,
            quarantined=False,
            passed=False,
            target_used=last_target,
            returncode=last_res.returncode,
            timed_out=last_res.timed_out,
            diagnostics=last_diags,
            raw_stderr=last_res.stderr,
            module_report=mod_report,
        )

    @staticmethod
    def _select_wasm_test_targets(
        mod_report: dict[str, Any],
        explicit_targets: Sequence[str] | None = None,
    ) -> list[str]:
        """Select sandboxable Wasm targets only (`wasm` / `wasm-gc`) for zero-privilege `moon test`."""
        allowed = ("wasm", "wasm-gc")
        if explicit_targets:
            filtered = [t for t in explicit_targets if t in allowed]
            if filtered:
                return filtered
        pref = (mod_report.get("preferred_target") or "").strip()
        supp = (mod_report.get("supported_targets") or "").strip()
        targets: list[str] = []
        if pref in allowed:
            targets.append(pref)
        for t in ("wasm-gc", "wasm"):
            if f"+{t}" in supp and t not in targets:
                targets.append(t)
        for fallback in ("wasm", "wasm-gc"):
            if fallback not in targets:
                targets.append(fallback)
        return targets

    def test_module(
        self,
        module_dir: Path,
        *,
        frozen: bool = True,
        wasm_policy_path: Path | None = None,
        targets: Sequence[str] | None = None,
    ) -> ModuleTestResult:
        """Run zero-privilege `moon test --wasm-policy` inside an isolated multi-file module copy."""
        resolved_dir = module_dir.resolve()
        quarantined, reasons, mod_report = self.inspect_security_and_metadata(resolved_dir)
        if quarantined:
            return ModuleTestResult(
                module_dir=resolved_dir,
                quarantined=True,
                quarantine_reasons=reasons,
                module_report=mod_report,
            )

        policy_path = (wasm_policy_path or get_config_path("empty_wasm_policy.json")).resolve()
        wasm_targets = self._select_wasm_test_targets(mod_report, explicit_targets=targets)
        last_res: SubprocessResult | None = None
        last_target = wasm_targets[0]
        last_combined = ""
        last_total = 0
        last_passed = 0
        last_failed = 0

        for target in wasm_targets:
            last_target = target
            cmd = [
                str(self.moon_bin),
                "-C",
                str(resolved_dir),
                "test",
                "--no-render",
                "--test-failure-json",
                "--target",
                target,
                "--wasm-policy",
                str(policy_path),
            ]
            if frozen:
                cmd.append("--frozen")

            res = run_bounded_subprocess(
                cmd,
                timeout_sec=self.timeout_sec,
                memory_limit_mb=self.memory_limit_mb,
                scrub_sensitive_env=True,
            )
            last_res = res
            combined = f"{res.stdout}\n{res.stderr}"
            last_combined = combined
            total_tests = 0
            passed_tests = 0
            failed_tests = 0
            for m in _MOON_TEST_SUMMARY_RE.finditer(combined):
                total_tests += int(m.group(1))
                passed_tests += int(m.group(2))
                failed_tests += int(m.group(3))
            last_total = total_tests
            last_passed = passed_tests
            last_failed = failed_tests

            failure_objs = [
                obj
                for obj in self._parse_json_diagnostics(combined)
                if "message" in obj and ("package" in obj or "test_name" in obj)
            ]
            if (
                res.returncode == 0
                and not res.timed_out
                and not res.output_truncated
                and total_tests >= 1
                and failed_tests == 0
                and passed_tests == total_tests
                and len(failure_objs) == 0
            ):
                return ModuleTestResult(
                    module_dir=resolved_dir,
                    quarantined=False,
                    passed=True,
                    target_used=target,
                    returncode=0,
                    timed_out=False,
                    total_tests=total_tests,
                    passed_tests=passed_tests,
                    failed_tests=0,
                    raw_output=combined,
                    module_report=mod_report,
                )

        assert last_res is not None
        return ModuleTestResult(
            module_dir=resolved_dir,
            quarantined=False,
            passed=False,
            target_used=last_target,
            returncode=last_res.returncode,
            timed_out=last_res.timed_out,
            total_tests=last_total,
            passed_tests=last_passed,
            failed_tests=last_failed,
            raw_output=last_combined,
            module_report=mod_report,
        )

    def generate_package_symbols(self, pkg_dir: Path) -> list[dict[str, Any]]:
        """Invoke native `moon ide gen-symbols` inside a checked package directory."""
        res = run_bounded_subprocess(
            [str(self.moon_bin), "ide", "gen-symbols"],
            cwd=pkg_dir.resolve(),
            timeout_sec=self.timeout_sec,
            memory_limit_mb=self.memory_limit_mb,
            scrub_sensitive_env=True,
        )
        sym_file = pkg_dir.resolve() / "symbols.jsonl"
        if res.returncode != 0 or not sym_file.is_file():
            return []
        out: list[dict[str, Any]] = []
        for line in read_text_bom_safe(sym_file).splitlines():
            s = line.strip()
            if s:
                try:
                    out.append(json.loads(s))
                except json.JSONDecodeError:
                    pass
        sym_file.unlink(missing_ok=True)
        return out
