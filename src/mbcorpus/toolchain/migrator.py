"""Conservative MoonBit pre-1.0 -> 1.0 RC1 migrator gated by `moon check` / `moon test`."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from mbcorpus.io_utils import iter_project_files, read_text_bom_safe, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult, SnippetSandboxPool
from mbcorpus.toolchain.win_job import run_bounded_subprocess


@dataclass(frozen=True)
class SnippetMigrationOutcome:
    migrated_impl: str
    migrated_tests: str
    changed: bool
    replaced_macros: list[str]
    eval_result: SnippetEvalResult


class SafeSyntaxMigrator:
    """Upgrades legacy assertion macros & `moon.mod.json` configs, then enforces compiler/test verification."""

    def __init__(self, bridge: MbtCoreBridge | None = None) -> None:
        self.bridge = bridge or MbtCoreBridge()
        self.moon_bin, _ = find_moon_binaries()

    def migrate_source_text(self, source: str) -> tuple[str, bool, list[str]]:
        clean = source.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        res = self.bridge.migrate_assertions(clean)
        return (
            res["migrated_source"],
            bool(res["changed"]),
            list(res.get("replaced_macros", [])),
        )

    @staticmethod
    def sanitize_moon_mod_text(mod_text: str) -> str:
        """Strip obsolete pre-1.0 `exclude` options from `moon.mod` (`exclude is no longer supported` in RC1)."""
        cleaned = re.sub(
            r'(?ms)^[ \t]*"?exclude"?[ \t]*[:=][ \t]*\[[^\]]*\][ \t]*,?[ \t]*\n?',
            "",
            mod_text,
        )
        # Drop empty `options(\n)` blocks left behind when `exclude` was the sole option
        cleaned = re.sub(r"(?ms)^[ \t]*options\([ \t\r\n]*\)[ \t]*\n?", "", cleaned)
        return cleaned

    @staticmethod
    def migrate_moon_mod_json_text(json_text: str) -> str:
        obj = json.loads(json_text)
        lines: list[str] = []
        for k in ("name", "version", "readme", "repository", "license", "description", "source"):
            val = obj.get(k)
            if isinstance(val, str) and val:
                lines.append(f"{k} = {json.dumps(val, ensure_ascii=False)}")
        pref_t = obj.get("preferred-target") or obj.get("preferred_target")
        if isinstance(pref_t, str) and pref_t.strip():
            lines.append(f"preferred_target = {json.dumps(pref_t.strip(), ensure_ascii=False)}")
        supp_t = obj.get("supported-targets") or obj.get("supported_targets")
        if isinstance(supp_t, str) and supp_t.strip():
            lines.append(f"supported_targets = {json.dumps(supp_t.strip(), ensure_ascii=False)}")
        kws = obj.get("keywords")
        if isinstance(kws, list) and all(isinstance(x, str) for x in kws):
            kw_str = ", ".join(json.dumps(x, ensure_ascii=False) for x in kws)
            lines.append(f"keywords = [ {kw_str} ]")
        deps = obj.get("deps")
        if isinstance(deps, dict) and deps:
            lines.append("import {")
            for dep_name, dep_ver in deps.items():
                if isinstance(dep_ver, str) and dep_ver and dep_ver != "*":
                    lines.append(f'  "{dep_name}@{dep_ver}",')
                else:
                    lines.append(f'  "{dep_name}",')
            lines.append("}")
        return "\n".join(lines) + "\n"

    def migrate_module_in_place(self, module_dir: Path) -> int:
        """Upgrade legacy assertion macros across all `.mbt` files in `module_dir` and run `moon fmt`."""
        changed_files = 0
        for mbt_file in iter_project_files(module_dir, suffixes=(".mbt",)):
            raw = read_text_bom_safe(mbt_file)
            migrated, changed, _ = self.migrate_source_text(raw)
            if changed:
                write_text_lf_nobom(mbt_file, migrated)
                changed_files += 1

        run_bounded_subprocess(
            [str(self.moon_bin), "-C", str(module_dir.resolve()), "fmt"],
            timeout_sec=30.0,
            scrub_sensitive_env=True,
        )
        return changed_files

    def migrate_and_verify_snippet(
        self,
        pool: SnippetSandboxPool,
        *,
        task_id: str,
        impl_code: str,
        test_code: str,
        whitebox_tests: bool = True,
    ) -> SnippetMigrationOutcome:
        mig_impl, c1, m1 = self.migrate_source_text(impl_code)
        mig_test, c2, m2 = self.migrate_source_text(test_code)
        fmt_impl = pool.format_code(mig_impl)
        fmt_test = pool.format_code(mig_test)
        test_fname = "eval_wbtest.mbt" if whitebox_tests else "eval_test.mbt"
        ev = pool.verify_submission(
            task_id=task_id,
            impl_code=fmt_impl,
            test_code=fmt_test,
            test_filename=test_fname,
            enforce_anticheat=False,
            deny_warn=False,
        )
        return SnippetMigrationOutcome(
            migrated_impl=fmt_impl,
            migrated_tests=fmt_test,
            changed=bool(c1 or c2 or fmt_impl != impl_code or fmt_test != test_code),
            replaced_macros=m1 + m2,
            eval_result=ev,
        )
