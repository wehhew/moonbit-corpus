"""Conservative MoonBit pre-1.0 -> 1.0 RC1 migrator gated by `moon check` / `moon test`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from mbcorpus.io_utils import iter_project_files, read_text_bom_safe, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.toolchain.config_migrator import (
    migrate_moon_mod_json_text as _shared_migrate_moon_mod_json_text,
    migrate_moon_pkg_json_text as _shared_migrate_moon_pkg_json_text,
    sanitize_moon_mod_text as _shared_sanitize_moon_mod_text,
)
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult, SnippetSandboxPool
from mbcorpus.toolchain.syntax_upgrader import (
    SyntaxUpgradeResult,
    upgrade_mbt_source_for_1_0 as _shared_upgrade_mbt_source_for_1_0,
    upgrade_mbt_source_with_report as _shared_upgrade_mbt_source_with_report,
)
from mbcorpus.toolchain.win_job import run_bounded_subprocess


@dataclass(frozen=True)
class SnippetMigrationOutcome:
    migrated_impl: str
    migrated_tests: str
    changed: bool
    replaced_macros: list[str]
    eval_result: SnippetEvalResult


class SafeSyntaxMigrator:
    """Upgrades legacy assertion macros, 1.0 syntax deprecations, and `moon.mod.json` configs,
    then enforces compiler/test verification.
    """

    def __init__(self, bridge: MbtCoreBridge | None = None) -> None:
        self.bridge = bridge or MbtCoreBridge()
        self.moon_bin, _ = find_moon_binaries()

    @staticmethod
    def upgrade_source_for_1_0(
        source: str,
        *,
        upgrade_derive_show: bool = True,
        upgrade_legacy_assertions: bool = True,
    ) -> str:
        """Apply deterministic MoonBit 1.0 syntax & stdlib constructor upgrades (comment/string safe)."""
        return _shared_upgrade_mbt_source_for_1_0(
            source,
            upgrade_derive_show=upgrade_derive_show,
            upgrade_legacy_assertions=upgrade_legacy_assertions,
        )

    def migrate_source_text_with_report(
        self,
        source: str,
        *,
        upgrade_derive_show: bool = False,
        upgrade_constructors: bool = True,
    ) -> tuple[str, bool, list[str], SyntaxUpgradeResult]:
        clean = source.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        res = self.bridge.migrate_assertions(clean)
        after_macros = str(res["migrated_source"])
        up = _shared_upgrade_mbt_source_with_report(
            after_macros,
            upgrade_derive_show=upgrade_derive_show,
            upgrade_legacy_assertions=False,
            upgrade_constructors=upgrade_constructors,
        )
        return (
            up.upgraded_source,
            bool(res["changed"] or up.changed),
            list(res.get("replaced_macros", [])),
            up,
        )

    def migrate_source_text(
        self,
        source: str,
        *,
        upgrade_derive_show: bool = False,
        upgrade_constructors: bool = True,
    ) -> tuple[str, bool, list[str]]:
        migrated, changed, macros, _ = self.migrate_source_text_with_report(
            source,
            upgrade_derive_show=upgrade_derive_show,
            upgrade_constructors=upgrade_constructors,
        )
        return migrated, changed, macros

    @staticmethod
    def sanitize_moon_mod_text(mod_text: str) -> str:
        """Strip obsolete pre-1.0 `exclude` options from `moon.mod` (`exclude is no longer supported`)."""
        return _shared_sanitize_moon_mod_text(mod_text)

    @staticmethod
    def migrate_moon_mod_json_text(json_text: str) -> str:
        """Convert legacy `moon.mod.json` (including JSONC) into zero-warning MoonBit 1.0 `moon.mod`."""
        return _shared_migrate_moon_mod_json_text(json_text)

    @staticmethod
    def migrate_moon_pkg_json_text(json_text: str) -> str:
        """Convert legacy `moon.pkg.json` (including JSONC) into valid MoonBit 1.0 `moon.pkg`."""
        return _shared_migrate_moon_pkg_json_text(json_text)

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
