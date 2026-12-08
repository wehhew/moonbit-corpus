"""Stage 5A RLVR exclusive task builder and two-sided oracle gate (`rl_builder`).

Builds verifiable reinforcement learning (`rl_verifiable`) tasks strictly from
`rl_exclusive_cluster` candidates routed by `split_router`:
  1. Hard-asserts `assigned_cluster == "rl_exclusive_cluster"`, `allowed_stages == ["rl"]`,
     `license_status == "permissive"`, unlocked `stage_lock`, and valid `rl_subsplit`.
  2. Inspects MoonBit 1.0 packages via `MbtCoreBridge.analyze_source` + `scan_anticheat`
     to hollow target `pub fn` implementations (preserving source-level parameter names,
     labeled/optional parameters, return types, docstrings, and `raise` clauses) while
     isolating `scaffold_files` (`moon.mod`, `moon.pkg`, non-target helper `.mbt` files).
  3. Upgrades and splits black-box `TopTest` suites (`rl_eval_test.mbt`) into visible
     `public_tests` and held-out `hidden_tests` (`K >= 2` locked via `moon test --outline`),
     guaranteeing zero leakage of `hidden_tests` or `reference_solution` into `prompt`.
  4. Enforces a mandatory Two-Sided Oracle Probe Gate inside `SnippetSandboxPool`
     (`--target wasm --wasm-policy configs/empty_wasm_policy.json`, `enforce_anticheat=True`,
     `deny_warn=True`):
       - Positive Probe: `reference_solution` must score `1.0`.
       - Probe N1 (`abort_stub`): `abort("todo")` bodies must score `0.0` (anticheat & runtime).
       - Probe N2 (`default_zero_stub`): compilable type-matched zero-constant return stubs
         with `ignore(param)` must compile and score `0.0` (rejecting weak tests).
       - Probe N3 (`secondary_constant_stub`): secondary constant stubs (e.g. `true` in addition
         to `false` for `Bool`, `1` in addition to `0` for `Int`) must also score `0.0` so no
         single constant return can solve an admitted RLVR task.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import shutil
from typing import Any, Iterable, Literal, Mapping, Sequence

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from mbcorpus.io_utils import (
    iter_project_files,
    read_text_bom_safe,
    sha256_bytes,
    write_text_lf_nobom,
)
from mbcorpus._resources import get_config_path
from mbcorpus.builders.sft_builder import (
    _FORBIDDEN_COMPILER_ATTR_RE,
    _strip_comments_and_strings_keep_layout,
    has_cfg_attribute,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.decontaminate import CandidateFileInput
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult, SnippetSandboxPool
from mbcorpus.toolchain.win_job import run_bounded_subprocess

RLVR_DATA_SOURCE: str = "moonbit_corpus_rlvr"
RLVR_EVAL_TEST_FILENAME: str = "rl_eval_test.mbt"
DEFAULT_TARGET_FILE: str = "impl.mbt"
DEFAULT_MOONC_VERSION: str = "v1.0.0-rc1+3c0520448"
DEFAULT_SOURCES_CONFIG: Path = get_config_path("sources.yaml")
DEFAULT_SANDBOX_MOD: str = 'name = "sandbox/eval"\nversion = "0.1.0"\n'

RLVR_SYSTEM_PROMPT: str = (
    "You are an expert MoonBit 1.0 systems programmer. Implement the requested MoonBit 1.0 "
    "target file so that it compiles cleanly with zero warnings under `moon check --deny-warn` "
    "and passes all public and hidden black-box unit tests. Preserve exact function names, "
    "parameter labels, types, and error declarations. Do NOT include `test` blocks, `fn main`, "
    "`fn init`, `extern` FFI declarations, compiler warning suppressions, or `abort`/`panic` stubs."
)

_FORBIDDEN_STAGE_LOCKS: frozenset[str] = frozenset(
    {"cpt_only", "cpt_or_sft", "docs_cc_by_sa"}
)
_VALID_RL_SUBSPLITS: frozenset[str] = frozenset({"rl_train", "rl_val"})

_PRELUDE_AND_ASSERTION_NAMES: frozenset[str] = frozenset(
    {
        "assert_eq",
        "assert_ne",
        "assert_true",
        "assert_false",
        "inspect",
        "json_inspect",
        "fail",
        "abort",
        "panic",
        "ignore",
        "println",
        "print",
        "not",
        "physical_equal",
        "Some",
        "None",
        "Ok",
        "Err",
        "Int",
        "Int16",
        "Int32",
        "Int64",
        "UInt",
        "UInt16",
        "UInt64",
        "Float",
        "Double",
        "Bool",
        "Char",
        "Byte",
        "Bytes",
        "String",
        "StringView",
        "BytesView",
        "Array",
        "ArrayView",
        "FixedArray",
        "ReadOnlyArray",
        "Map",
        "Option",
        "Result",
        "Unit",
        "Error",
        "Failure",
        "Json",
        "Show",
        "Eq",
        "Compare",
        "Hash",
        "Default",
    }
)

_MOONBIT_KEYWORDS: frozenset[str] = frozenset(
    {
        "fn",
        "pub",
        "priv",
        "let",
        "const",
        "mut",
        "struct",
        "enum",
        "type",
        "suberror",
        "trait",
        "impl",
        "for",
        "in",
        "while",
        "loop",
        "break",
        "continue",
        "return",
        "if",
        "else",
        "match",
        "is",
        "guard",
        "try",
        "catch",
        "raise",
        "noraise",
        "async",
        "test",
        "using",
        "with",
        "as",
        "true",
        "false",
        "extern",
    }
)

_MOON_MOD_NAME_RE = re.compile(r'(?m)^[ \t]*name[ \t]*=[ \t]*"([^"\r\n]+)"')
_MOON_MOD_JSON_NAME_RE = re.compile(r'"name"\s*:\s*"([^"\r\n]+)"')
_DANGEROUS_HOOK_RE = re.compile(
    r"(?i)(?:\bpre[-_]?build\b|\bpost[-_]?add\b|--moonbit-unstable-prebuild)"
)
_ASSERTION_STMT_START_RE = re.compile(
    r"^[ \t]*(?:assert_eq|assert_ne|assert_true|assert_false|inspect|json_inspect)\s*\("
)
_ABORT_OR_PANIC_RE = re.compile(r"\b(?:abort|panic)\s*[!(]|\.\s*todo\s*\(")
_PRIVATE_TOP_LET_RE = re.compile(
    r"(?m)^let[ \t]+(?:mut[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)\b[^\n]*"
)

RLVR_TASK_ARROW_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string(), nullable=False),
        pa.field("repo_cluster_id", pa.string(), nullable=False),
        pa.field("assigned_stage", pa.string(), nullable=False),
        pa.field("source_repo", pa.string(), nullable=False),
        pa.field("source_version_or_sha", pa.string(), nullable=False),
        pa.field("spdx_license", pa.string(), nullable=False),
        pa.field("moonc_version", pa.string(), nullable=False),
        pa.field("quality_tier", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field("data_source", pa.string(), nullable=False),
        pa.field("rl_subsplit", pa.string(), nullable=False),
        pa.field(
            "prompt",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string(), nullable=False),
                        pa.field("content", pa.string(), nullable=False),
                    ]
                )
            ),
            nullable=False,
        ),
        pa.field(
            "reward_model",
            pa.struct(
                [
                    pa.field("style", pa.string(), nullable=False),
                    pa.field(
                        "ground_truth",
                        pa.struct(
                            [
                                pa.field("task_id", pa.string(), nullable=False),
                                pa.field("target_file", pa.string(), nullable=False),
                                pa.field("expected_test_count", pa.int32(), nullable=False),
                                pa.field("public_tests", pa.string(), nullable=False),
                                pa.field("hidden_tests", pa.string(), nullable=False),
                                pa.field(
                                    "scaffold_files",
                                    pa.map_(pa.string(), pa.string()),
                                    nullable=False,
                                ),
                            ]
                        ),
                        nullable=False,
                    ),
                ]
            ),
            nullable=False,
        ),
        pa.field("scaffold_files", pa.map_(pa.string(), pa.string()), nullable=False),
        pa.field("target_file", pa.string(), nullable=False),
        pa.field("public_tests", pa.string(), nullable=False),
        pa.field("hidden_tests", pa.string(), nullable=False),
        pa.field("expected_test_count", pa.int32(), nullable=False),
        pa.field("reference_solution", pa.string(), nullable=False),
    ]
)

_CACHED_MOONC_VERSION: str | None = None


def _normalize_lf(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


_TOP_TYPE_DECL_START_RE = re.compile(
    r"(?m)^([ \t]*)(?:pub(?:\([^)\n]*\))?[ \t]+|priv[ \t]+)?(?:struct|enum|suberror|type)\b"
)


def _normalize_derive_trait_list(raw_traits: str) -> str:
    """Normalize derive trait list for MoonBit 1.0 RC1 (`Show` -> `Debug` without duplicates)."""
    traits = [t.strip() for t in raw_traits.split(",") if t.strip()]
    has_explicit_debug = any(t in ("Debug", "@debug.Debug") for t in traits)
    out: list[str] = []
    for tr in traits:
        mapped = "Debug" if tr == "Show" else tr
        if mapped == "Debug" and has_explicit_debug and tr == "Show":
            continue
        if mapped not in out:
            out.append(mapped)
    return ", ".join(out)


def _upgrade_mbt_for_rc1(source: str) -> str:
    """Upgrade common MoonBit pre-1.0 / 0.9 deprecations to zero-warning MoonBit 1.0 RC1 syntax:
    1. `derive(Show)` / `#derive(Show)` -> `Debug` (`[0027] derive(Show) is deprecated`).
    2. Trailing `} derive(...)` / `type ... derive(...)` -> prefix `#derive(...)` (`[0027]`).
    3. `Array::new()` -> `Array(capacity=0)`, `Array::new(capacity=...)` -> `Array(capacity=...)`,
       `StringBuilder::new(` -> `StringBuilder(` (`[0020]`), and legacy `assert_eq!(...)` -> `assert_eq(...)`.
    """
    src = _normalize_lf(source)

    # 1. Upgrade `Show` -> `Debug` inside any `#derive(...)` or `derive(...)` clause
    src = re.sub(
        r"(#?\bderive[ \t]*)\(([^()\n]*)\)",
        lambda m: f"{m.group(1)}({_normalize_derive_trait_list(m.group(2))})",
        src,
    )

    # 2. Rewrite trailing `} derive(...)` / single-line `... derive(...)` on top-level type decls
    if "derive" in src:
        pieces: list[str] = []
        cursor = 0
        n = len(src)
        for m in _TOP_TYPE_DECL_START_RE.finditer(src):
            if m.start() < cursor:
                continue
            line_start = m.start()
            indent = m.group(1)
            decl_nl = src.find("\n", line_start)
            if decl_nl == -1:
                decl_nl = n

            # Locate `{` on the declaration header line (outside comments/strings)
            header_slice = src[m.end() : decl_nl]
            header_code = header_slice.split("//", 1)[0]
            rel_brace = header_code.find("{")
            if rel_brace != -1:
                open_b = m.end() + rel_brace
                close_b = _find_matching_delim(src, open_b, "{", "}")
                if close_b != -1:
                    close_nl = src.find("\n", close_b + 1)
                    if close_nl == -1:
                        close_nl = n
                    tail_after_brace = src[close_b + 1 : close_nl]
                    m_tr = re.match(
                        r"^([ \t]*derive[ \t]*\(([^()\n]*)\))([ \t]*(?://.*)?)$",
                        tail_after_brace,
                    )
                    if m_tr:
                        norm_tr = _normalize_derive_trait_list(m_tr.group(2))
                        trailing_comment = m_tr.group(3)
                        pieces.append(src[cursor:line_start])
                        pieces.append(
                            f"{indent}#derive({norm_tr})\n{src[line_start : close_b + 1]}{trailing_comment}"
                        )
                        cursor = close_nl
                        continue
            else:
                decl_line = src[line_start:decl_nl]
                code_part, sep_c, comment_part = decl_line.partition("//")
                m_sl = re.search(r"[ \t]+derive[ \t]*\(([^()\n]*)\)[ \t]*$", code_part)
                if m_sl:
                    norm_tr = _normalize_derive_trait_list(m_sl.group(1))
                    clean_decl = code_part[: m_sl.start()].rstrip()
                    if sep_c:
                        clean_decl = f"{clean_decl}  //{comment_part}"
                    pieces.append(src[cursor:line_start])
                    pieces.append(f"{indent}#derive({norm_tr})\n{clean_decl}")
                    cursor = decl_nl
                    continue

        if cursor > 0:
            pieces.append(src[cursor:])
            src = "".join(pieces)

    # 3. Upgrade 1.0 RC1 deprecated stdlib constructors & legacy assertion bang macros
    src = re.sub(r"\bArray::new[ \t]*\([ \t]*\)", "Array(capacity=0)", src)
    src = re.sub(r"\bArray::new[ \t]*\([ \t]*capacity[ \t]*=", "Array(capacity=", src)
    src = re.sub(r"\bStringBuilder::new[ \t]*\(", "StringBuilder(", src)
    src = re.sub(
        r"\b(assert_eq|assert_not_eq|assert_true|assert_false|inspect)![ \t]*\(",
        r"\1(",
        src,
    )
    return src


_upgrade_deprecated_derive_debug = _upgrade_mbt_for_rc1


def _sanitize_rl_moon_mod(mod_text: str) -> str:
    """Strip obsolete pre-1.0 `exclude` options from `moon.mod` (`exclude is no longer supported` in RC1)."""
    cleaned = re.sub(
        r'(?ms)^[ \t]*"?exclude"?[ \t]*[:=][ \t]*\[[^\]]*\][ \t]*,?[ \t]*\n?',
        "",
        mod_text,
    )
    return re.sub(r"(?ms)^[ \t]*options\([ \t\r\n]*\)[ \t]*\n?", "", cleaned)


def _migrate_moon_pkg_json_imports(pkg_json_text: str) -> str:
    """Convert legacy `moon.pkg.json` `import` entries into MoonBit 1.0 `moon.pkg` syntax."""
    import json

    try:
        obj = json.loads(pkg_json_text)
    except json.JSONDecodeError:
        return ""
    if not isinstance(obj, Mapping):
        return ""
    raw_imports = obj.get("import")
    if not isinstance(raw_imports, list) or not raw_imports:
        return ""
    items: list[str] = []
    for entry in raw_imports:
        if isinstance(entry, str) and entry.strip():
            items.append(f'  "{entry.strip()}",')
        elif isinstance(entry, Mapping) and isinstance(entry.get("path"), str):
            p = entry["path"].strip()
            alias = str(entry.get("alias") or "").strip()
            if p and alias:
                items.append(f'  "{p}" as @{alias},')
            elif p:
                items.append(f'  "{p}",')
    if not items:
        return ""
    return "import {\n" + "\n".join(items) + "\n}\n"


def _load_configured_moonc_version() -> str:
    if DEFAULT_SOURCES_CONFIG.is_file():
        import yaml

        cfg = yaml.safe_load(read_text_bom_safe(DEFAULT_SOURCES_CONFIG)) or {}
        tc = cfg.get("toolchain") or {}
        ver = str(tc.get("moonc_version") or "").strip()
        if ver:
            return ver
    return DEFAULT_MOONC_VERSION


def detect_moonc_version(fallback: str | None = None) -> str:
    """Query `moonc -v` once for provenance metadata, falling back to `configs/sources.yaml`."""
    global _CACHED_MOONC_VERSION
    if _CACHED_MOONC_VERSION:
        return _CACHED_MOONC_VERSION

    effective_fallback = fallback or _load_configured_moonc_version()
    try:
        moon_bin, _ = find_moon_binaries()
    except FileNotFoundError:
        return effective_fallback

    moonc_str = shutil.which("moonc")
    moonc_bin = (
        Path(moonc_str)
        if moonc_str
        else (
            moon_bin.parent
            / ("moonc.exe" if (moon_bin.parent / "moonc.exe").exists() else "moonc")
        )
    )
    if moonc_bin.exists():
        res = run_bounded_subprocess([str(moonc_bin), "-v"], timeout_sec=5.0)
        if res.returncode == 0 and res.stdout.strip():
            ver = res.stdout.strip().splitlines()[0].strip()
            if ver.startswith("moonc "):
                ver = ver[len("moonc ") :].strip()
            ver = ver.split(" (", 1)[0].strip()
            if ver:
                _CACHED_MOONC_VERSION = ver
                return ver
    return effective_fallback


@dataclass(frozen=True)
class PubFnSpec:
    """Source-level public function specification preserving parameter names and error clauses."""

    name: str
    signature: str
    docstring: str
    params: tuple[str, ...]
    generic_params: tuple[str, ...]
    return_type: str
    has_raise: bool
    error_type: str
    decl_start_byte: int
    decl_end_byte: int
    body_start_byte: int
    body_end_byte: int


@dataclass(frozen=True)
class _LocalTypeInfo:
    """Lightweight descriptor of a package-local `struct`, `enum`, `suberror`, or `type`."""

    kind: Literal["struct", "enum", "suberror", "type"]
    name: str
    is_pub: bool
    generic_params: tuple[str, ...]
    variants: tuple[tuple[str, tuple[str, ...]], ...] = ()
    fields: tuple[tuple[str, str], ...] = ()
    underlying_type: str = ""


@dataclass(frozen=True)
class HollowedPackageSpec:
    """Prepared candidate task extracted from a clean MoonBit 1.0 package prior to oracle probing."""

    pkg_short_name: str
    module_name: str
    target_file: str
    source_rel_path: str
    reference_solution: str
    hollowed_stub: str
    pub_functions: tuple[PubFnSpec, ...]
    scaffold_files: dict[str, str]
    public_tests: str
    hidden_tests: str
    combined_eval_tests: str
    estimated_test_count: int


@dataclass(frozen=True)
class TwoSidedProbeReport:
    """Detailed verification report from `run_two_sided_oracle_probes`."""

    passed: bool
    rejection_reason: str
    expected_test_count: int
    positive_result: SnippetEvalResult | None = None
    abort_probe_result: SnippetEvalResult | None = None
    abort_runtime_result: SnippetEvalResult | None = None
    zero_constant_stub: str = ""
    zero_probe_result: SnippetEvalResult | None = None
    secondary_constant_stub: str = ""
    secondary_probe_result: SnippetEvalResult | None = None


@dataclass(frozen=True)
class RejectedRlCandidate:
    """Audit record for a candidate or file rejected by Stage 5A structural or probe gates."""

    candidate_id: str
    source_rel_path: str
    reason: str
    details: str = ""


@dataclass(frozen=True)
class RlvrTaskRecord:
    """Admitted Stage 5A RLVR task record matching `verl` and `docs/TECHNICAL_DESIGN.md` §4.1-4.2."""

    # 9 Common provenance fields (§4.1)
    id: str
    repo_cluster_id: str
    assigned_stage: Literal["rl"]
    source_repo: str
    source_version_or_sha: str
    spdx_license: str
    moonc_version: str
    quality_tier: str
    sha256: str

    # Stage 5 exclusive fields (§4.2)
    data_source: str
    rl_subsplit: Literal["rl_train", "rl_val"]
    prompt: list[dict[str, str]]
    reward_model: dict[str, Any]
    scaffold_files: dict[str, str]
    target_file: str
    public_tests: str
    hidden_tests: str
    expected_test_count: int
    reference_solution: str

    def validate(self) -> None:
        """Verify all schema, provenance, and anti-leakage invariants on this record."""
        if not self.id:
            raise ValueError("RlvrTaskRecord.id must be non-empty")
        if not self.repo_cluster_id:
            raise ValueError("RlvrTaskRecord.repo_cluster_id must be non-empty")
        if self.assigned_stage != "rl":
            raise ValueError(
                f"RlvrTaskRecord.assigned_stage must be 'rl', got {self.assigned_stage!r}"
            )
        if self.data_source != RLVR_DATA_SOURCE:
            raise ValueError(
                f"RlvrTaskRecord.data_source must be {RLVR_DATA_SOURCE!r}, got {self.data_source!r}"
            )
        if self.rl_subsplit not in _VALID_RL_SUBSPLITS:
            raise ValueError(
                f"RlvrTaskRecord.rl_subsplit must be 'rl_train' or 'rl_val', got {self.rl_subsplit!r}"
            )
        if not self.source_repo:
            raise ValueError("RlvrTaskRecord.source_repo must be non-empty")
        if not self.spdx_license:
            raise ValueError("RlvrTaskRecord.spdx_license must be non-empty")
        if len(self.sha256) != 64:
            raise ValueError(f"RlvrTaskRecord.sha256 must be 64-char hex, got {self.sha256!r}")
        if self.expected_test_count < 2:
            raise ValueError(
                f"RlvrTaskRecord.expected_test_count must be >= 2, got {self.expected_test_count}"
            )
        if not self.public_tests.strip() or not self.hidden_tests.strip():
            raise ValueError("Both public_tests and hidden_tests must be non-empty")
        if not self.reference_solution.strip():
            raise ValueError("reference_solution must be non-empty")
        if self.target_file in self.scaffold_files:
            raise ValueError(
                f"target_file {self.target_file!r} must not be duplicated inside scaffold_files"
            )
        for sf_key in self.scaffold_files:
            if _is_test_mbt_path(sf_key):
                raise ValueError(
                    f"Test file {sf_key!r} must not appear inside scaffold_files"
                )
        if not isinstance(self.prompt, list) or len(self.prompt) < 2:
            raise ValueError("prompt must be a list of at least [system, user] messages")
        joined_prompt = "\n".join(str(m.get("content", "")) for m in self.prompt)
        if self.hidden_tests.strip() in joined_prompt:
            raise ValueError("Prompt leaked hidden_tests!")
        if self.reference_solution.strip() in joined_prompt:
            raise ValueError("Prompt leaked reference_solution!")

        rm = self.reward_model
        if rm.get("style") != "rule":
            raise ValueError(f"reward_model.style must be 'rule', got {rm.get('style')!r}")
        gt = rm.get("ground_truth")
        if not isinstance(gt, Mapping):
            raise ValueError("reward_model.ground_truth must be a mapping")
        expected_gt_keys = {
            "task_id",
            "target_file",
            "expected_test_count",
            "public_tests",
            "hidden_tests",
            "scaffold_files",
        }
        if set(gt.keys()) != expected_gt_keys:
            raise ValueError(
                f"reward_model.ground_truth keys mismatch: expected {expected_gt_keys}, got {set(gt.keys())}"
            )
        if gt["task_id"] != self.id:
            raise ValueError("reward_model.ground_truth.task_id must equal record id")
        if gt["target_file"] != self.target_file:
            raise ValueError("reward_model.ground_truth.target_file must equal target_file")
        if int(gt["expected_test_count"]) != self.expected_test_count:
            raise ValueError(
                "reward_model.ground_truth.expected_test_count must equal expected_test_count"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the exact `verl`-compatible dictionary schema."""
        self.validate()
        scaffold_copy = dict(self.scaffold_files)
        return {
            "id": self.id,
            "repo_cluster_id": self.repo_cluster_id,
            "assigned_stage": self.assigned_stage,
            "source_repo": self.source_repo,
            "source_version_or_sha": self.source_version_or_sha,
            "spdx_license": self.spdx_license,
            "moonc_version": self.moonc_version,
            "quality_tier": self.quality_tier,
            "sha256": self.sha256,
            "data_source": self.data_source,
            "rl_subsplit": self.rl_subsplit,
            "prompt": [{"role": str(m["role"]), "content": str(m["content"])} for m in self.prompt],
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "task_id": self.id,
                    "target_file": self.target_file,
                    "expected_test_count": int(self.expected_test_count),
                    "public_tests": self.public_tests,
                    "hidden_tests": self.hidden_tests,
                    "scaffold_files": dict(scaffold_copy),
                },
            },
            "scaffold_files": scaffold_copy,
            "target_file": self.target_file,
            "public_tests": self.public_tests,
            "hidden_tests": self.hidden_tests,
            "expected_test_count": int(self.expected_test_count),
            "reference_solution": self.reference_solution,
        }


@dataclass(frozen=True)
class RlBuildBatchResult:
    """Result of Stage 5A task generation across one or more `rl_exclusive_cluster` candidates."""

    tasks: tuple[RlvrTaskRecord, ...]
    rejected: tuple[RejectedRlCandidate, ...]

    def to_arrow_table(self) -> pa.Table:
        if not self.tasks:
            empty_cols = {
                f.name: pa.array([], type=f.type) for f in RLVR_TASK_ARROW_SCHEMA
            }
            return pa.Table.from_pydict(empty_cols, schema=RLVR_TASK_ARROW_SCHEMA)
        rows = [t.to_dict() for t in self.tasks]
        return pa.Table.from_pylist(rows, schema=RLVR_TASK_ARROW_SCHEMA)

    def to_polars(self) -> pl.DataFrame:
        return pl.from_arrow(self.to_arrow_table())


# ---------------------------------------------------------------------------
# 1. Strict `rl_exclusive_cluster` Isolation Gate
# ---------------------------------------------------------------------------


def validate_rl_exclusive_routing(
    routing: RoutedCandidateRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Hard-assert that `routing` belongs strictly to `rl_exclusive_cluster` (`["rl"]` only).

    Raises `ValueError` immediately on any cluster, stage, license, subsplit, or stage-lock
    boundary violation so `cpt_cluster` / `sft` / `CC-BY-SA-4.0` candidates can never enter RLVR.
    """
    if isinstance(routing, RoutedCandidateRecord):
        row: dict[str, Any] = routing.to_row_dict()
    elif isinstance(routing, Mapping):
        row = dict(routing)
    else:
        raise TypeError(
            f"Expected RoutedCandidateRecord or Mapping, got {type(routing)!r}"
        )

    candidate_id = str(row.get("candidate_id") or "").strip()
    if not candidate_id:
        raise ValueError("Routing record is missing non-empty 'candidate_id'")

    if row.get("contaminated"):
        raise ValueError(
            f"Candidate {candidate_id!r} is marked contaminated and cannot enter RLVR"
        )
    if row.get("has_dangerous_hooks"):
        raise ValueError(
            f"Candidate {candidate_id!r} has dangerous build hooks and cannot enter RLVR"
        )

    assigned_cluster = str(row.get("assigned_cluster") or "").strip()
    if assigned_cluster != "rl_exclusive_cluster":
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: assigned_cluster must be "
            f"'rl_exclusive_cluster', got {assigned_cluster!r}"
        )

    raw_stages = row.get("allowed_stages")
    if raw_stages is None or isinstance(raw_stages, (str, bytes, Mapping)):
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: allowed_stages must be a sequence "
            f"equal to ['rl'], got {raw_stages!r}"
        )
    if hasattr(raw_stages, "tolist"):
        stages_list = [str(s) for s in raw_stages.tolist()]
    elif isinstance(raw_stages, Iterable):
        stages_list = [str(s) for s in raw_stages]
    else:
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: allowed_stages must be a sequence "
            f"equal to ['rl'], got {raw_stages!r}"
        )
    if stages_list != ["rl"]:
        raise ValueError(
            f"RL isolation violation for {candidate_id!r}: allowed_stages must be ['rl'], "
            f"got {stages_list!r}"
        )

    license_status = str(row.get("license_status") or "").strip()
    if license_status != "permissive":
        raise ValueError(
            f"RL license violation for {candidate_id!r}: license_status must be 'permissive', "
            f"got {license_status!r}"
        )

    stage_lock = str(row.get("stage_lock") or "").strip()
    if stage_lock in _FORBIDDEN_STAGE_LOCKS:
        raise ValueError(
            f"RL stage-lock violation for {candidate_id!r}: forbidden stage_lock={stage_lock!r}"
        )
    if stage_lock not in ("", "auto"):
        raise ValueError(
            f"RL stage-lock violation for {candidate_id!r}: unrecognized stage_lock={stage_lock!r}"
        )

    rl_subsplit = str(row.get("rl_subsplit") or "").strip()
    if rl_subsplit not in _VALID_RL_SUBSPLITS:
        raise ValueError(
            f"RL subsplit violation for {candidate_id!r}: rl_subsplit must be 'rl_train' or "
            f"'rl_val', got {rl_subsplit!r}"
        )

    repo_cluster_id = str(row.get("repo_cluster_id") or "").strip()
    if not repo_cluster_id:
        raise ValueError(
            f"Routing record for {candidate_id!r} is missing non-empty 'repo_cluster_id'"
        )

    spdx_license = str(row.get("spdx_license") or "").strip()
    if not spdx_license:
        raise ValueError(
            f"Routing record for {candidate_id!r} is missing verified 'spdx_license'"
        )

    source_repo = str(
        row.get("module_or_repo")
        or row.get("source_repo")
        or row.get("normalized_repo_url")
        or ""
    ).strip()
    if not source_repo:
        raise ValueError(
            f"Routing record for {candidate_id!r} is missing 'module_or_repo' / 'source_repo'"
        )

    version_or_sha = str(
        row.get("version_or_sha") or row.get("source_version_or_sha") or "0.1.0"
    ).strip()
    quality_tier = str(row.get("quality_tier") or "tier1_verified").strip()

    return {
        "candidate_id": candidate_id,
        "repo_cluster_id": repo_cluster_id,
        "assigned_cluster": "rl_exclusive_cluster",
        "allowed_stages": ["rl"],
        "rl_subsplit": rl_subsplit,
        "license_status": "permissive",
        "spdx_license": spdx_license,
        "stage_lock": stage_lock or "auto",
        "source_repo": source_repo,
        "source_version_or_sha": version_or_sha,
        "quality_tier": quality_tier,
    }


# ---------------------------------------------------------------------------
# 2. MoonBit 1.0 Lexical Helpers, Signature Parsing & Constant Stub Synthesis
# ---------------------------------------------------------------------------


def _is_test_mbt_path(rel_path: str) -> bool:
    fname = rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return fname.endswith(("_test.mbt", "_wbtest.mbt")) or fname in (
        "test.mbt",
        "tests.mbt",
        RLVR_EVAL_TEST_FILENAME.lower(),
    )


def _is_blackbox_test_mbt_path(rel_path: str) -> bool:
    fname = rel_path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return fname.endswith("_test.mbt") or fname in ("test.mbt", "tests.mbt")


def _split_top_level_delimited(text: str, sep: str = ",") -> list[str]:
    """Split `text` on `sep` at bracket/paren/brace depth 0 outside string/char literals."""
    parts: list[str] = []
    cur: list[str] = []
    dp = db = dc = 0
    in_str = False
    in_chr = False
    escaped = False
    i = 0
    n = len(text)
    sep_len = len(sep)

    while i < n:
        ch = text[i]
        if in_str:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if in_chr:
            cur.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch in ("'", "\n"):
                in_chr = False
            i += 1
            continue

        if ch == '"':
            in_str = True
            cur.append(ch)
            i += 1
            continue
        if ch == "'":
            in_chr = True
            cur.append(ch)
            i += 1
            continue
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0 and text.startswith(sep, i):
            parts.append("".join(cur).strip())
            cur = []
            i += sep_len
            continue

        cur.append(ch)
        i += 1

    tail = "".join(cur).strip()
    if tail or parts:
        parts.append(tail)
    return [p for p in parts if p]


def _find_matching_delim(
    text: str, open_idx: int, open_ch: str, close_ch: str
) -> int:
    """Find the index of `close_ch` matching `text[open_idx] == open_ch` outside strings/comments."""
    depth = 0
    in_str = False
    in_chr = False
    in_line_comment = False
    interp_stack: list[int] = []
    i = open_idx
    n = len(text)

    while i < n:
        ch = text[i]
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch in ("'", "\n"):
                in_chr = False
            i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                if text[i + 1] == "{":
                    if open_ch == "{":
                        depth += 1
                        interp_stack.append(depth - 1)
                    else:
                        interp_stack.append(-1)
                    in_str = False
                    i += 2
                    continue
                i += 2
                continue
            if ch in ('"', "\n"):
                in_str = False
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            in_line_comment = True
            i += 2
            continue
        if ch in ("#", "$") and i + 1 < n and text[i + 1] == "|":
            in_line_comment = True
            i += 2
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "'":
            in_chr = True
            i += 1
            continue

        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if open_ch == "{" and interp_stack and depth == interp_stack[-1]:
                interp_stack.pop()
                in_str = True
                i += 1
                continue
            if depth == 0:
                return i
        elif ch == "}" and interp_stack and interp_stack[-1] == -1:
            interp_stack.pop()
            in_str = True
        i += 1

    return -1


def _extract_param_binder_name(param_chunk: str) -> str | None:
    """Extract the local MoonBit variable name bound by a single parameter declaration."""
    s = param_chunk.strip()
    if not s:
        return None

    # Isolate binder before first top-level `:` (ignoring `::`) or `=`
    dp = db = dc = 0
    in_str = False
    escaped = False
    cut = len(s)
    i = 0
    while i < len(s):
        ch = s[i]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif ch == "{":
            dc += 1
        elif ch == "}" and dc > 0:
            dc -= 1
        elif dp == 0 and db == 0 and dc == 0:
            if ch == ":" and not (i + 1 < len(s) and s[i + 1] == ":") and not (i > 0 and s[i - 1] == ":"):
                cut = i
                break
            if ch == "=":
                cut = i
                break
        i += 1

    binder = s[:cut].strip()
    if binder.startswith("mut ") or binder.startswith("mut\t"):
        binder = binder[3:].strip()

    # Handle `label~inner`, `label~`, `opt?inner`, `opt?`
    for marker in ("~", "?"):
        if marker in binder:
            left, right = binder.split(marker, 1)
            local = right.strip() if right.strip() else left.strip()
            binder = local
            break

    if not binder or binder == "_" or binder.startswith("_"):
        return None
    if re.match(r"^[A-Za-z][A-Za-z0-9_]*$", binder):
        return binder
    return None


def _parse_generic_param_names(bracket_content: str) -> tuple[str, ...]:
    names: list[str] = []
    for item in _split_top_level_delimited(bracket_content, ","):
        head = item.split(":", 1)[0].strip()
        if re.match(r"^[A-Z][A-Za-z0-9_]*$", head):
            names.append(head)
    return tuple(names)


def parse_pub_fn_signature(
    signature: str,
    *,
    name_hint: str = "",
    docstring: str = "",
    decl_start_byte: int = 0,
    decl_end_byte: int = 0,
    body_start_byte: int = 0,
    body_end_byte: int = 0,
) -> PubFnSpec:
    """Parse a source-level MoonBit 1.0 `pub fn` header into parameter names, return type, and `raise`."""
    sig = _normalize_lf(signature).strip()
    if sig.endswith("{"):
        sig = sig[:-1].rstrip()

    fn_match = re.search(r"\bfn\b", sig)
    if not fn_match:
        raise ValueError(f"Invalid MoonBit function signature (missing 'fn'): {signature!r}")

    pos = fn_match.end()
    n = len(sig)
    while pos < n and sig[pos].isspace():
        pos += 1

    generic_params: tuple[str, ...] = ()
    if pos < n and sig[pos] == "[":
        close_b = _find_matching_delim(sig, pos, "[", "]")
        if close_b != -1:
            generic_params = _parse_generic_param_names(sig[pos + 1 : close_b])
            pos = close_b + 1

    while pos < n and sig[pos].isspace():
        pos += 1

    # Function or method name up to `(` or `[`
    name_start = pos
    while pos < n and sig[pos] not in ("(", "["):
        pos += 1
    parsed_name = sig[name_start:pos].strip() or name_hint

    # Legacy or method-level generic `[T]` right after name
    if pos < n and sig[pos] == "[":
        close_b2 = _find_matching_delim(sig, pos, "[", "]")
        if close_b2 != -1:
            extra_gp = _parse_generic_param_names(sig[pos + 1 : close_b2])
            generic_params = tuple(dict.fromkeys((*generic_params, *extra_gp)))
            pos = close_b2 + 1
            while pos < n and sig[pos].isspace():
                pos += 1

    params: list[str] = []
    tail = ""
    if pos < n and sig[pos] == "(":
        close_p = _find_matching_delim(sig, pos, "(", ")")
        if close_p != -1:
            raw_params = sig[pos + 1 : close_p]
            for chunk in _split_top_level_delimited(raw_params, ","):
                p_name = _extract_param_binder_name(chunk)
                if p_name is not None:
                    params.append(p_name)
            tail = sig[close_p + 1 :].strip()

    # Locate top-level `->` in `tail`
    dp = db = 0
    arrow_idx = -1
    for idx in range(len(tail) - 1):
        ch = tail[idx]
        if ch == "(":
            dp += 1
        elif ch == ")" and dp > 0:
            dp -= 1
        elif ch == "[":
            db += 1
        elif ch == "]" and db > 0:
            db -= 1
        elif dp == 0 and db == 0 and tail[idx : idx + 2] == "->":
            arrow_idx = idx
            break

    has_raise = False
    error_type = ""
    if arrow_idx == -1:
        ret_type = "Unit"
        effect_zone = tail
    else:
        effect_zone = tail[arrow_idx + 2 :].strip()
        ret_type = effect_zone

    # Split `effect_zone` at top-level `raise` or `noraise` keyword
    dp = db = 0
    for m in re.finditer(r"\b(raise|noraise)\b", effect_zone):
        prefix = effect_zone[: m.start()]
        if prefix.count("(") == prefix.count(")") and prefix.count("[") == prefix.count("]"):
            if arrow_idx != -1:
                ret_type = prefix.strip() or "Unit"
            if m.group(1) == "raise":
                has_raise = True
                error_type = effect_zone[m.end() :].strip()
            break

    return PubFnSpec(
        name=parsed_name,
        signature=sig,
        docstring=docstring,
        params=tuple(params),
        generic_params=generic_params,
        return_type=ret_type or "Unit",
        has_raise=has_raise,
        error_type=error_type,
        decl_start_byte=decl_start_byte,
        decl_end_byte=decl_end_byte,
        body_start_byte=body_start_byte,
        body_end_byte=body_end_byte,
    )


def _strip_outer_grouping_parens(type_str: str) -> str:
    s = type_str.strip()
    while s.startswith("(") and s.endswith(")"):
        if _find_matching_delim(s, 0, "(", ")") != len(s) - 1:
            break
        inner = s[1:-1].strip()
        # If there is a top-level comma, `(A, B)` is a tuple, not grouping parens!
        if len(_split_top_level_delimited(inner, ",")) > 1:
            break
        if not inner:
            return "Unit"
        s = inner
    return s


def _parse_local_types_from_sources(sources: Iterable[str]) -> dict[str, _LocalTypeInfo]:
    """Extract lightweight `struct`, `enum`, `suberror`, and `type` descriptors from package sources."""
    registry: dict[str, _LocalTypeInfo] = {}
    decl_re = re.compile(
        r"(?m)^[ \t]*(pub(?:\([^)]*\))?[ \t]+)?(struct|enum|suberror|type)[ \t]+"
        r"([A-Z][A-Za-z0-9_]*)(?:[ \t]*\[([^\n\]]+)\])?"
    )
    for raw_src in sources:
        src = _normalize_lf(raw_src)
        for m in decl_re.finditer(src):
            is_pub = bool(m.group(1))
            kind: Any = m.group(2)
            tname = m.group(3)
            gp = _parse_generic_param_names(m.group(4) or "")
            rest_pos = m.end()
            line_end = src.find("\n", rest_pos)
            if line_end == -1:
                line_end = len(src)
            brace_pos = src.find("{", rest_pos)

            if kind == "type" and (brace_pos == -1 or brace_pos > line_end):
                underlying = src[rest_pos:line_end].strip()
                registry[tname] = _LocalTypeInfo(
                    kind="type",
                    name=tname,
                    is_pub=is_pub,
                    generic_params=gp,
                    underlying_type=underlying,
                )
                continue

            if brace_pos == -1 or brace_pos > line_end + 20:
                if kind == "suberror":
                    payload = src[rest_pos:line_end].strip()
                    variants = ((tname, (payload,) if payload else ()),)
                    registry[tname] = _LocalTypeInfo(
                        kind="suberror",
                        name=tname,
                        is_pub=is_pub,
                        generic_params=gp,
                        variants=variants,
                    )
                continue

            close_brace = _find_matching_delim(src, brace_pos, "{", "}")
            if close_brace == -1:
                continue
            body = src[brace_pos + 1 : close_brace]

            if kind == "struct":
                fields: list[tuple[str, str]] = []
                for raw_ln in re.split(r"[\n;]", body):
                    ln = raw_ln.split("//", 1)[0].strip()
                    if not ln or ":" not in ln:
                        continue
                    f_left, f_right = ln.split(":", 1)
                    f_left_toks = f_left.strip().split()
                    fname = f_left_toks[-1] if f_left_toks else ""
                    ftype = f_right.split("=", 1)[0].strip().rstrip(",")
                    if re.match(r"^[a-z_][A-Za-z0-9_]*$", fname) and ftype:
                        fields.append((fname, ftype))
                registry[tname] = _LocalTypeInfo(
                    kind="struct",
                    name=tname,
                    is_pub=is_pub,
                    generic_params=gp,
                    fields=tuple(fields),
                )
            elif kind in ("enum", "suberror"):
                variants_list: list[tuple[str, tuple[str, ...]]] = []
                for raw_ln in re.split(r"[\n;]", body):
                    ln = raw_ln.split("//", 1)[0].strip().rstrip(",")
                    if not ln:
                        continue
                    vm = re.match(r"^([A-Z][A-Za-z0-9_]*)(.*)$", ln)
                    if not vm:
                        continue
                    vname = vm.group(1)
                    vrest = vm.group(2).strip()
                    if not vrest:
                        variants_list.append((vname, ()))
                    elif vrest.startswith("(") and vrest.endswith(")"):
                        raw_args = _split_top_level_delimited(vrest[1:-1], ",")
                        arg_types: list[str] = []
                        labeled = False
                        for a in raw_args:
                            if "~" in a and ":" in a:
                                labeled = True
                                break
                            arg_types.append(a.split(":", 1)[-1].strip())
                        if not labeled:
                            variants_list.append((vname, tuple(arg_types)))
                registry[tname] = _LocalTypeInfo(
                    kind=kind,
                    name=tname,
                    is_pub=is_pub,
                    generic_params=gp,
                    variants=tuple(variants_list),
                )

    return registry


def default_constant_expr_for_type(
    return_type: str,
    *,
    variant: Literal["zero", "secondary"] = "zero",
    generic_params: Iterable[str] = (),
    local_types: Mapping[str, _LocalTypeInfo] | None = None,
    _depth: int = 0,
) -> str | None:
    """Synthesize a compilable MoonBit 1.0 constant literal for `return_type`.

    Supports both primary zero-values (`variant="zero"`) and distinct secondary values
    (`variant="secondary"`, e.g. `true` vs `false` for `Bool` and `1` vs `0` for `Int`)
    so no single constant return can pass two-sided RLVR probes.
    """
    if _depth > 6:
        return None

    gp_set = set(generic_params)
    t = _strip_outer_grouping_parens(return_type)

    if t in ("", "Unit", "()"):
        return "()" if variant == "zero" else None

    # Postfix `T?` sugar for `Option[T]`
    if t.endswith("?"):
        inner = t[:-1].strip()
        if variant == "zero":
            return "None"
        inner_zero = default_constant_expr_for_type(
            inner,
            variant="zero",
            generic_params=gp_set,
            local_types=local_types,
            _depth=_depth + 1,
        )
        return f"Some({inner_zero})" if inner_zero is not None else None

    # Tuple `(T1, T2, ...)`
    if t.startswith("(") and t.endswith(")"):
        elems = _split_top_level_delimited(t[1:-1], ",")
        if len(elems) >= 2:
            if variant == "zero":
                z_items: list[str] = []
                for el in elems:
                    zv = default_constant_expr_for_type(
                        el,
                        variant="zero",
                        generic_params=gp_set,
                        local_types=local_types,
                        _depth=_depth + 1,
                    )
                    if zv is None:
                        return None
                    z_items.append(zv)
                return f"({', '.join(z_items)})"

            s_items: list[str] = []
            changed = False
            for el in elems:
                sv = default_constant_expr_for_type(
                    el,
                    variant="secondary",
                    generic_params=gp_set,
                    local_types=local_types,
                    _depth=_depth + 1,
                )
                if sv is not None:
                    s_items.append(sv)
                    changed = True
                else:
                    zv = default_constant_expr_for_type(
                        el,
                        variant="zero",
                        generic_params=gp_set,
                        local_types=local_types,
                        _depth=_depth + 1,
                    )
                    if zv is None:
                        return None
                    s_items.append(zv)
            return f"({', '.join(s_items)})" if changed else None

    # Bare uninstantiated generic type variable (e.g. `T`) has no closed-form constant
    if t in gp_set:
        return None

    primitives: dict[str, tuple[str, str | None]] = {
        "Int": ("0", "1"),
        "Int32": ("0", "1"),
        "@int.T": ("0", "1"),
        "Int64": ("0L", "1L"),
        "@int64.T": ("0L", "1L"),
        "Int16": ("(0 : Int16)", "(1 : Int16)"),
        "UInt": ("0U", "1U"),
        "@uint.T": ("0U", "1U"),
        "UInt64": ("0UL", "1UL"),
        "@uint64.T": ("0UL", "1UL"),
        "UInt16": ("(0 : UInt16)", "(1 : UInt16)"),
        "Float": ("0.0", "1.0"),
        "@float.T": ("0.0", "1.0"),
        "Double": ("0.0", "1.0"),
        "@double.T": ("0.0", "1.0"),
        "Bool": ("false", "true"),
        "String": ('""', '"a"'),
        "StringView": ('""[:]', '"a"[:]'),
        "@string.View": ('""[:]', '"a"[:]'),
        "Char": ("'a'", "'b'"),
        "Byte": ("b'\\x00'", "b'\\x01'"),
        "Bytes": ('b""', 'b"a"'),
        "Json": ("null", None),
    }
    if t in primitives:
        z_expr, s_expr = primitives[t]
        return z_expr if variant == "zero" else s_expr

    # Parametric containers `Container[...]`
    brack_idx = t.find("[")
    if brack_idx != -1 and t.endswith("]"):
        base = t[:brack_idx].strip()
        inner_raw = t[brack_idx + 1 : -1].strip()
        type_args = _split_top_level_delimited(inner_raw, ",")

        if base in ("Option", "@option.T") and len(type_args) == 1:
            if variant == "zero":
                return "None"
            iz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            return f"Some({iz})" if iz is not None else None

        if base in ("Array", "FixedArray", "ReadOnlyArray") and len(type_args) == 1:
            if variant == "zero":
                return "[]"
            iz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            return f"[{iz}]" if iz is not None else None

        if base == "ArrayView" and len(type_args) == 1:
            if variant == "zero":
                return "[][:]"
            iz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            return f"[{iz}][:]" if iz is not None else None

        if base in ("Map", "@map.T") and len(type_args) == 2:
            if variant == "zero":
                return "{}"
            kz = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            vz = default_constant_expr_for_type(
                type_args[1],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            return f"{{ {kz}: {vz} }}" if (kz is not None and vz is not None) else None

        if base == "Result" and len(type_args) == 2:
            ok_z = default_constant_expr_for_type(
                type_args[0],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            err_z = default_constant_expr_for_type(
                type_args[1],
                variant="zero",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            if variant == "zero":
                if ok_z is not None:
                    return f"Ok({ok_z})"
                if err_z is not None:
                    return f"Err({err_z})"
                return None
            ok_s = default_constant_expr_for_type(
                type_args[0],
                variant="secondary",
                generic_params=gp_set,
                local_types=local_types,
                _depth=_depth + 1,
            )
            if ok_s is not None:
                return f"Ok({ok_s})"
            if ok_z is not None and err_z is not None:
                return f"Err({err_z})"
            return None
    else:
        base = t
        type_args = []

    # Package-local `struct` / `enum` / `type` lookup
    short_base = base.rsplit(".", 1)[-1]
    if local_types and short_base in local_types and not type_args:
        tinfo = local_types[short_base]
        if not tinfo.generic_params:
            if tinfo.kind == "type" and tinfo.underlying_type:
                inner_c = default_constant_expr_for_type(
                    tinfo.underlying_type,
                    variant=variant,
                    generic_params=gp_set,
                    local_types=local_types,
                    _depth=_depth + 1,
                )
                return f"{short_base}({inner_c})" if inner_c is not None else None

            if tinfo.kind == "struct" and tinfo.fields:
                field_Assigns: list[str] = []
                any_sec = False
                for fname, ftype in tinfo.fields:
                    fv = default_constant_expr_for_type(
                        ftype,
                        variant=variant,
                        generic_params=gp_set,
                        local_types=local_types,
                        _depth=_depth + 1,
                    )
                    if fv is not None and variant == "secondary":
                        any_sec = True
                    elif fv is None and variant == "secondary":
                        fv = default_constant_expr_for_type(
                            ftype,
                            variant="zero",
                            generic_params=gp_set,
                            local_types=local_types,
                            _depth=_depth + 1,
                        )
                    if fv is None:
                        return None
                    field_Assigns.append(f"{fname}: {fv}")
                if variant == "secondary" and not any_sec:
                    return None
                return "{ " + ", ".join(field_Assigns) + " }"

            if tinfo.kind in ("enum", "suberror") and tinfo.variants:
                built_variants: list[str] = []
                for vname, vargs in tinfo.variants:
                    if not vargs:
                        built_variants.append(vname)
                    else:
                        arg_exprs: list[str] = []
                        ok = True
                        for at in vargs:
                            ae = default_constant_expr_for_type(
                                at,
                                variant="zero",
                                generic_params=gp_set,
                                local_types=local_types,
                                _depth=_depth + 1,
                            )
                            if ae is None:
                                ok = False
                                break
                            arg_exprs.append(ae)
                        if ok:
                            built_variants.append(f"{vname}({', '.join(arg_exprs)})")
                if built_variants:
                    if variant == "zero":
                        return built_variants[0]
                    if len(built_variants) >= 2:
                        return built_variants[1]

    return None


def _build_unreachable_raise_lines(
    error_type: str,
    local_types: Mapping[str, _LocalTypeInfo],
) -> list[str]:
    """Synthesize a warning-free unreachable `raise` guard for `pub fn ... raise <Err>` stubs."""
    err_clean = error_type.strip().rsplit(".", 1)[-1]
    raise_exprs: list[str] = []

    if err_clean and err_clean in local_types:
        tinfo = local_types[err_clean]
        for vname, vargs in tinfo.variants:
            if not vargs:
                raise_exprs.append(f"raise {vname}")
            else:
                v_vals = [
                    default_constant_expr_for_type(at, variant="zero", local_types=local_types)
                    for at in vargs
                ]
                if all(v is not None for v in v_vals):
                    raise_exprs.append(
                        f"raise {vname}({', '.join(v for v in v_vals if v is not None)})"
                    )

    if not raise_exprs and not err_clean:
        raise_exprs.append('fail("probe")')

    if not raise_exprs:
        return []

    lines = [
        "  let mut _probe_never = false",
        "  _probe_never = _probe_never && true",
    ]
    for idx, rexpr in enumerate(raise_exprs):
        kw = "if" if idx == 0 else "} else if"
        lines.append(f"  {kw} _probe_never {{")
        lines.append(f"    {rexpr}")
    lines.append("  }")
    return lines


# ---------------------------------------------------------------------------
# 3. Source Analysis (Native `MbtCoreBridge` + Pure-Python Fallback)
# ---------------------------------------------------------------------------


def _scan_symbols_fallback(source: str) -> list[dict[str, Any]]:
    """Pure-Python MoonBit 1.0 top-level `fn` and `test` byte-span scanner for `moon`-free unit tests."""
    norm = _normalize_lf(source)
    # Build codepoint -> UTF-8 byte offset table
    cp_to_u8 = [0]
    acc = 0
    for ch in norm:
        acc += len(ch.encode("utf-8"))
        cp_to_u8.append(acc)

    symbols: list[dict[str, Any]] = []
    fn_pat = re.compile(
        r"(?m)^([ \t]*)(pub(?:\([^)]*\))?[ \t]+)?(async[ \t]+)?fn\b"
    )
    test_pat = re.compile(
        r'(?m)^([ \t]*)(?:async[ \t]+)?test(?:[ \t]+"((?:\\.|[^"\\\n])*)")?(?:[ \t]*\([^)\n]*\))?[ \t]*\{'
    )

    pos = 0
    n = len(norm)
    while pos < n:
        mf = fn_pat.search(norm, pos)
        mt = test_pat.search(norm, pos)
        candidates = [m for m in (mf, mt) if m is not None]
        if not candidates:
            break
        m = min(candidates, key=lambda x: x.start())
        if m is mt:
            open_b = norm.find("{", m.start(), m.end())
            close_b = _find_matching_delim(norm, open_b, "{", "}")
            if close_b == -1:
                pos = m.end()
                continue
            tname = m.group(2) if m.group(2) is not None else "<anonymous_test>"
            ds = cp_to_u8[m.start()]
            de = cp_to_u8[close_b + 1]
            bs = cp_to_u8[open_b + 1]
            be = cp_to_u8[close_b]
            symbols.append(
                {
                    "kind": "test",
                    "name": tname,
                    "is_pub": False,
                    "is_async": False,
                    "has_raise": False,
                    "is_deprecated": False,
                    "signature": f'test "{tname}"',
                    "docstring": "",
                    "decl_start_byte": ds,
                    "decl_end_byte": de,
                    "body_start_byte": bs,
                    "body_end_byte": be,
                }
            )
            pos = close_b + 1
            continue

        # Top-level function match (`mf`)
        # Ensure we are not inside a nested block by checking column == 0 on `fn`
        if m.group(1):
            pos = m.end()
            continue

        # Scan forward to find header's opening `{` outside parens/brackets
        scan_i = m.start()
        dp = db = 0
        open_brace = -1
        while scan_i < n:
            ch = norm[scan_i]
            if ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif dp == 0 and db == 0 and ch == "{":
                open_brace = scan_i
                break
            elif dp == 0 and db == 0 and ch == "=" and scan_i + 1 < n and norm[scan_i + 1] != ">":
                # extern fn `= "..."` stub
                break
            scan_i += 1

        if open_brace == -1:
            pos = m.end()
            continue
        close_brace = _find_matching_delim(norm, open_brace, "{", "}")
        if close_brace == -1:
            pos = m.end()
            continue

        sig_text = norm[m.start() : open_brace].strip()
        # Collect preceding `///` doc lines
        prefix_lines = norm[: m.start()].splitlines()
        doc_lines: list[str] = []
        for pln in reversed(prefix_lines):
            st = pln.strip()
            if st.startswith("///|"):
                rest = st[4:].strip()
                if rest:
                    doc_lines.append(rest)
                break
            if st.startswith("///"):
                doc_lines.append(st[3:].lstrip(" "))
            else:
                break
        doc_lines.reverse()

        spec = parse_pub_fn_signature(sig_text)
        is_pub = bool(m.group(2))
        symbols.append(
            {
                "kind": "method" if "::" in spec.name else "fn",
                "name": spec.name,
                "is_pub": is_pub,
                "is_async": bool(m.group(3)),
                "has_raise": spec.has_raise,
                "is_deprecated": False,
                "signature": sig_text,
                "docstring": "\n".join(doc_lines).strip(),
                "decl_start_byte": cp_to_u8[m.start()],
                "decl_end_byte": cp_to_u8[close_brace + 1],
                "body_start_byte": cp_to_u8[open_brace + 1],
                "body_end_byte": cp_to_u8[close_brace],
            }
        )
        pos = close_brace + 1

    return symbols


def _analyze_mbt_source(
    filename: str,
    source: str,
    bridge: MbtCoreBridge | None = None,
) -> dict[str, Any]:
    norm = _normalize_lf(source)
    if bridge is not None:
        return bridge.analyze_source(filename, norm)
    return {
        "filename": filename,
        "has_parse_error": False,
        "symbols": _scan_symbols_fallback(norm),
    }


def _expand_private_decl_start_with_comments(src_bytes: bytes, decl_start: int) -> int:
    """Include immediately preceding `///` / `//` comment and `#attribute` / `@alert` lines
    attached to a stripped private `fn` so dangling attributes never attach to the next `pub fn`.
    """
    prefix = src_bytes[:decl_start].decode("utf-8", errors="replace")
    lines = prefix.split("\n")
    keep_count = len(lines) - 1
    while keep_count > 0:
        cand = lines[keep_count - 1].strip()
        if cand.startswith("//") or cand.startswith("#") or cand.startswith("@alert"):
            keep_count -= 1
        else:
            break
    kept_text = "\n".join(lines[:keep_count])
    if kept_text:
        return len((kept_text + "\n").encode("utf-8"))
    return 0


def _rewrite_pub_fn_bodies(
    reference_solution: str,
    body_builder: Any,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
    strip_private_lets: bool = True,
) -> tuple[str, list[PubFnSpec]] | None:
    """Replace `pub fn` bodies via `body_builder(PubFnSpec) -> str | None` and strip private helpers."""
    norm = _normalize_lf(reference_solution)
    ana = _analyze_mbt_source(filename, norm, bridge=bridge)
    if ana.get("has_parse_error"):
        return None

    src_bytes = norm.encode("utf-8")
    fn_syms = [
        s
        for s in ana.get("symbols", [])
        if isinstance(s, Mapping) and s.get("kind") in ("fn", "method")
    ]

    edits: list[tuple[int, int, bytes]] = []
    pub_specs: list[PubFnSpec] = []

    for sym in fn_syms:
        ds = int(sym["decl_start_byte"])
        de = int(sym["decl_end_byte"])
        bs = int(sym.get("body_start_byte", -1))
        be = int(sym.get("body_end_byte", -1))
        if ds < 0 or de <= ds:
            continue

        if not sym.get("is_pub", False):
            # Strip private helper functions so neither prompt nor constant stubs retain them
            start_cut = _expand_private_decl_start_with_comments(src_bytes, ds)
            end_cut = de + (1 if de < len(src_bytes) and src_bytes[de : de + 1] == b"\n" else 0)
            edits.append((start_cut, end_cut, b""))
            continue

        if bs < 0:
            # `extern` declaration stub without MoonBit body
            return None

        spec = parse_pub_fn_signature(
            str(sym["signature"]),
            name_hint=str(sym.get("name") or ""),
            docstring=str(sym.get("docstring") or ""),
            decl_start_byte=ds,
            decl_end_byte=de,
            body_start_byte=bs,
            body_end_byte=be,
        )
        new_body = body_builder(spec)
        if new_body is None:
            return None
        pub_specs.append(spec)
        replacement = f"{spec.signature} {{\n{new_body.rstrip()}\n}}".encode("utf-8")
        edits.append((ds, de, replacement))

    if not pub_specs:
        return None

    out = bytearray(src_bytes)
    for s_idx, e_idx, rep in sorted(edits, key=lambda x: x[0], reverse=True):
        out[s_idx:e_idx] = rep

    rewritten = out.decode("utf-8")
    if strip_private_lets:
        rewritten = _PRIVATE_TOP_LET_RE.sub("", rewritten)
    rewritten = re.sub(r"\n{3,}", "\n\n", rewritten).strip() + "\n"
    return rewritten, pub_specs


def synthesize_hollowed_stub(
    reference_solution: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
) -> tuple[str, tuple[PubFnSpec, ...]]:
    """Build the prompt-facing hollowed target stub (preserving `pub` types, docstrings, and signatures)."""
    res = _rewrite_pub_fn_bodies(
        reference_solution,
        lambda _spec: "  // TODO: implement",
        bridge=bridge,
        filename=filename,
        strip_private_lets=True,
    )
    if res is None:
        raise ValueError(f"Could not extract any clean `pub fn` from {filename!r}")
    stub, specs = res
    return stub, tuple(specs)


def synthesize_abort_stub(
    reference_solution: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = DEFAULT_TARGET_FILE,
) -> str:
    """Synthesize Negative Probe N1 (`abort_stub`) replacing `pub fn` bodies with `abort("todo")`."""
    def _build_abort(spec: PubFnSpec) -> str:
        lines = [f"  ignore({p})" for p in spec.params]
        lines.append('  abort("todo")')
        return "\n".join(lines)

    res = _rewrite_pub_fn_bodies(
        reference_solution,
        _build_abort,
        bridge=bridge,
        filename=filename,
        strip_private_lets=True,
    )
    if res is None:
        raise ValueError(f"Could not synthesize abort stub for {filename!r}")
    return res[0]


def synthesize_constant_stub(
    reference_solution: str,
    *,
    variant: Literal["zero", "secondary"] = "zero",
    bridge: MbtCoreBridge | None = None,
    scaffold_files: Mapping[str, str] | None = None,
    filename: str = DEFAULT_TARGET_FILE,
) -> str | None:
    """Synthesize compilable Negative Probe N2 (`variant="zero"`) or N3 (`variant="secondary"`).

    Emits `ignore(param)` for every named parameter and unreachable `raise` guards when needed
    so the stub compiles cleanly under `moon check --deny-warn` and exercises the test assertions.
    """
    extra_sources = [v for k, v in (scaffold_files or {}).items() if k.endswith(".mbt")]
    local_types = _parse_local_types_from_sources([reference_solution, *extra_sources])
    any_secondary_diff = False

    def _build_const(spec: PubFnSpec) -> str | None:
        nonlocal any_secondary_diff
        z_expr = default_constant_expr_for_type(
            spec.return_type,
            variant="zero",
            generic_params=spec.generic_params,
            local_types=local_types,
        )
        if variant == "zero":
            chosen = z_expr
        else:
            s_expr = default_constant_expr_for_type(
                spec.return_type,
                variant="secondary",
                generic_params=spec.generic_params,
                local_types=local_types,
            )
            if s_expr is not None and s_expr != z_expr:
                any_secondary_diff = True
                chosen = s_expr
            else:
                chosen = z_expr

        if chosen is None:
            return None

        lines = [f"  ignore({p})" for p in spec.params]
        if spec.has_raise:
            lines.extend(_build_unreachable_raise_lines(spec.error_type, local_types))
        lines.append(f"  {chosen}")
        return "\n".join(lines)

    res = _rewrite_pub_fn_bodies(
        reference_solution,
        _build_const,
        bridge=bridge,
        filename=filename,
        strip_private_lets=True,
    )
    if res is None:
        return None
    if variant == "secondary" and not any_secondary_diff:
        return None
    return res[0]


# ---------------------------------------------------------------------------
# 4. Black-Box Test Qualification & Deterministic Public / Hidden Splitting
# ---------------------------------------------------------------------------


def extract_module_and_pkg_short_name(
    moon_mod_content: str,
    pkg_rel_dir: str = "",
) -> tuple[str, str]:
    """Derive `(module_name, pkg_short_name)` from `moon.mod` and optional relative package path."""
    norm = _normalize_lf(moon_mod_content)
    m = _MOON_MOD_NAME_RE.search(norm) or _MOON_MOD_JSON_NAME_RE.search(norm)
    mod_name = m.group(1).strip() if m else "sandbox/eval"
    rel_clean = pkg_rel_dir.strip("/")
    full_import = f"{mod_name}/{rel_clean}" if rel_clean else mod_name
    pkg_short = full_import.rsplit("/", 1)[-1].strip() or "eval"
    return mod_name, pkg_short


def qualify_blackbox_test_calls(
    test_source: str,
    *,
    pkg_short_name: str,
    exported_names: Iterable[str],
) -> str:
    """Upgrade unqualified calls/references to `exported_names` into `@<pkg_short_name>.<name>`.

    Lexically preserves string literals (while descending into `\\{...}` interpolations),
    character literals, comments, already-qualified `@pkg.name`, method calls `obj.name`,
    labeled call arguments `name=val`, and local `let`/`fn` binders.
    """
    targets = {
        n.split("::", 1)[0] if "::" in n else n
        for n in exported_names
        if n and n not in _PRELUDE_AND_ASSERTION_NAMES and n not in _MOONBIT_KEYWORDS
    }
    if not targets or not pkg_short_name:
        return _normalize_lf(test_source)

    src = _normalize_lf(test_source)
    out: list[str] = []
    interp_depths: list[int] = []
    brace_depth = 0
    using_clause_pending = False
    using_brace_depth: int | None = None
    mode = "code"  # "code" | "comment" | "str" | "interp_line" | "chr"
    prev_word = ""
    prev_sig_char = ""
    i = 0
    n = len(src)

    while i < n:
        ch = src[i]

        if mode == "comment":
            out.append(ch)
            if ch == "\n":
                mode = "code"
            i += 1
            continue

        if mode == "chr":
            if ch == "\\" and i + 1 < n:
                out.append(src[i : i + 2])
                i += 2
                continue
            out.append(ch)
            if ch in ("'", "\n"):
                mode = "code"
            i += 1
            continue

        if mode in ("str", "interp_line"):
            if ch == "\\" and i + 1 < n:
                if src[i + 1] == "{":
                    out.append("\\{")
                    brace_depth += 1
                    interp_depths.append((brace_depth - 1, mode))  # type: ignore[arg-type]
                    mode = "code"
                    prev_sig_char = "{"
                    prev_word = ""
                    i += 2
                    continue
                out.append(src[i : i + 2])
                i += 2
                continue
            out.append(ch)
            if mode == "str" and ch in ('"', "\n"):
                mode = "code"
                prev_sig_char = '"'
            elif mode == "interp_line" and ch == "\n":
                mode = "code"
            i += 1
            continue

        # mode == "code"
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            out.append("//")
            mode = "comment"
            i += 2
            continue
        if ch == "#" and i + 1 < n and src[i + 1] == "|":
            out.append("#|")
            mode = "comment"
            i += 2
            continue
        if ch == "$" and i + 1 < n and src[i + 1] == "|":
            out.append("$|")
            mode = "interp_line"
            i += 2
            continue
        if ch == '"':
            out.append('"')
            mode = "str"
            i += 1
            continue
        if ch == "'":
            out.append("'")
            mode = "chr"
            i += 1
            continue

        if ch == "{":
            if using_clause_pending and using_brace_depth is None:
                using_brace_depth = brace_depth
                using_clause_pending = False
            brace_depth += 1
            out.append(ch)
            prev_sig_char = ch
            prev_word = ""
            i += 1
            continue
        if ch == "}":
            brace_depth -= 1
            if using_brace_depth is not None and brace_depth == using_brace_depth:
                using_brace_depth = None
            out.append(ch)
            prev_sig_char = ch
            prev_word = ""
            if interp_depths and brace_depth == interp_depths[-1][0]:  # type: ignore[index]
                _, ret_mode = interp_depths.pop()  # type: ignore[misc]
                mode = ret_mode
            i += 1
            continue

        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in ("_", "-")):
                # Hyphens only allowed after `@` package aliases (`@my-pkg.fn`)
                if src[j] == "-" and prev_sig_char != "@":
                    break
                j += 1
            ident = src[i:j]

            if ident == "using" and prev_sig_char not in (".", "@"):
                using_clause_pending = True

            # Lookahead past whitespace on same line to detect labeled arg `ident=` or `ident~`
            k = j
            while k < n and src[k] in (" ", "\t"):
                k += 1
            next_ch = src[k] if k < n else ""
            next_two = src[k : k + 2] if k + 1 < n else ""
            is_labeled_kwarg = (next_ch == "~") or (
                next_ch == "=" and next_two != "==" and prev_sig_char in ("(", ",")
            )
            is_decl_binder = prev_word in ("let", "mut", "fn", "for", "struct", "enum", "type")
            is_member_or_alias = prev_sig_char in (".", "@") or (
                i >= 2 and src[i - 2 : i] == "::"
            )
            in_using_decl = using_clause_pending or (using_brace_depth is not None)

            if (
                ident in targets
                and not is_member_or_alias
                and not is_decl_binder
                and not is_labeled_kwarg
                and not in_using_decl
            ):
                out.append(f"@{pkg_short_name}.{ident}")
            else:
                out.append(ident)

            prev_word = ident
            prev_sig_char = ident[-1]
            i = j
            continue

        out.append(ch)
        if not ch.isspace():
            prev_sig_char = ch
            if ch not in ("_",):
                prev_word = ""
        i += 1

    return "".join(out)


def _split_balanced_statements(body_text: str) -> list[str]:
    """Group lines inside a single `test { ... }` block into balanced top-level statements."""
    stmts: list[str] = []
    cur: list[str] = []
    dp = db = dc = 0
    in_str = False
    escaped = False

    for raw_ln in _normalize_lf(body_text).splitlines():
        stripped = raw_ln.strip()
        if not stripped and not cur:
            continue
        cur.append(raw_ln)
        code_part = raw_ln.split("//", 1)[0]
        for ch in code_part:
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "(":
                dp += 1
            elif ch == ")" and dp > 0:
                dp -= 1
            elif ch == "[":
                db += 1
            elif ch == "]" and db > 0:
                db -= 1
            elif ch == "{":
                dc += 1
            elif ch == "}" and dc > 0:
                dc -= 1

        if dp == 0 and db == 0 and dc == 0 and not in_str:
            joined = "\n".join(cur).strip("\n")
            if joined.strip() and not joined.strip().startswith("//"):
                stmts.append(joined)
            cur = []

    if cur:
        tail = "\n".join(cur).strip("\n")
        if tail.strip():
            stmts.append(tail)
    return stmts


def extract_top_test_blocks(
    test_source: str,
    *,
    bridge: MbtCoreBridge | None = None,
    filename: str = RLVR_EVAL_TEST_FILENAME,
) -> list[tuple[str, str]]:
    """Return `[(full_test_decl, inner_body), ...]` for all `TopTest` blocks in `test_source`."""
    norm = _normalize_lf(test_source)
    ana = _analyze_mbt_source(filename, norm, bridge=bridge)
    if ana.get("has_parse_error"):
        return []
    src_bytes = norm.encode("utf-8")
    blocks: list[tuple[str, str]] = []
    for sym in ana.get("symbols", []):
        if isinstance(sym, Mapping) and sym.get("kind") == "test":
            ds = int(sym["decl_start_byte"])
            de = int(sym["decl_end_byte"])
            bs = int(sym.get("body_start_byte", -1))
            be = int(sym.get("body_end_byte", -1))
            if 0 <= ds < de <= len(src_bytes):
                decl_str = src_bytes[ds:de].decode("utf-8").strip()
                body_str = (
                    src_bytes[bs:be].decode("utf-8")
                    if 0 <= bs <= be <= len(src_bytes)
                    else ""
                )
                blocks.append((decl_str, body_str))
    return blocks


def _format_test_block_list(blocks: Sequence[str]) -> str:
    formatted: list[str] = []
    for blk in blocks:
        b = blk.strip()
        if not b:
            continue
        if not b.startswith("///|"):
            b = f"///|\n{b}"
        formatted.append(b)
    return "\n\n".join(formatted) + "\n" if formatted else ""


def split_public_and_hidden_tests(
    test_source_or_blocks: str | Sequence[str | tuple[str, str]],
    *,
    bridge: MbtCoreBridge | None = None,
) -> tuple[str, str, int]:
    """Deterministically split `TopTest` blocks into non-empty `(public_tests, hidden_tests, K)` (`K >= 2`).

    - When `>= 2` distinct `TopTest` blocks exist, assigns `max(1, len // 3)` visible block(s)
      to `public_tests` and the remaining `>= 1` block(s) to held-out `hidden_tests`.
    - When a single `TopTest` block contains `>= 2` standalone assertion statements, splits
      the assertions into `test "public" { ... }` and `test "hidden" { ... }` ($K = 2$).
    - Raises `ValueError` if fewer than 2 testable cases exist.
    """
    if isinstance(test_source_or_blocks, str):
        extracted = extract_top_test_blocks(test_source_or_blocks, bridge=bridge)
    else:
        extracted = []
        for raw_b in test_source_or_blocks:
            if isinstance(raw_b, tuple) and len(raw_b) == 2:
                d_str, b_str = str(raw_b[0]).strip(), str(raw_b[1])
                if d_str:
                    extracted.append((d_str, b_str))
            else:
                raw_s = str(raw_b)
                sub = extract_top_test_blocks(raw_s, bridge=bridge)
                if sub:
                    extracted.extend(sub)
                elif raw_s.strip():
                    extracted.append((raw_s.strip(), ""))

    # Deduplicate exact duplicate test blocks while preserving deterministic source order
    unique_blocks: list[tuple[str, str]] = []
    seen_decls: set[str] = set()
    for decl, body in extracted:
        norm_decl = decl.strip()
        if norm_decl and norm_decl not in seen_decls:
            seen_decls.add(norm_decl)
            unique_blocks.append((norm_decl, body))

    if len(unique_blocks) >= 2:
        total = len(unique_blocks)
        n_pub = max(1, min(total - 1, max(1, total // 3)))
        pub_decls = [d for d, _ in unique_blocks[:n_pub]]
        hid_decls = [d for d, _ in unique_blocks[n_pub:]]
        return (
            _format_test_block_list(pub_decls),
            _format_test_block_list(hid_decls),
            total,
        )

    if len(unique_blocks) == 1:
        only_decl, only_body = unique_blocks[0]
        if not only_body:
            open_b = only_decl.find("{")
            close_b = _find_matching_delim(only_decl, open_b, "{", "}") if open_b != -1 else -1
            if open_b != -1 and close_b != -1:
                only_body = only_decl[open_b + 1 : close_b]

        stmts = _split_balanced_statements(only_body)
        # Deduplicate identical standalone assertion statements so hidden_tests never duplicates public_tests
        dedup_assertions: list[str] = []
        setup_stmts: list[str] = []
        seen_asserts: set[str] = set()
        all_setup_then_assert = True
        saw_assert = False

        for st in stmts:
            if _ASSERTION_STMT_START_RE.match(st):
                saw_assert = True
                key = st.strip()
                if key not in seen_asserts:
                    seen_asserts.add(key)
                    dedup_assertions.append(st)
            else:
                if saw_assert or re.search(r"\bmut\b", st):
                    all_setup_then_assert = False
                setup_stmts.append(st)

        if all_setup_then_assert and len(dedup_assertions) >= 2:
            def _indent_stmt(stmt: str) -> str:
                s_lines = stmt.splitlines()
                if not s_lines:
                    return ""
                first = "  " + s_lines[0].lstrip()
                rest = [("  " + ln if not ln.startswith("  ") and ln.strip() else ln) for ln in s_lines[1:]]
                return "\n".join([first, *rest])

            n_pub_a = max(1, min(len(dedup_assertions) - 1, max(1, len(dedup_assertions) // 3)))
            pub_lines = [_indent_stmt(s) for s in [*setup_stmts, *dedup_assertions[:n_pub_a]]]
            hid_lines = [_indent_stmt(s) for s in [*setup_stmts, *dedup_assertions[n_pub_a:]]]
            pub_blk = '///|\ntest "public" {\n' + "\n".join(pub_lines) + "\n}\n"
            hid_blk = '///|\ntest "hidden" {\n' + "\n".join(hid_lines) + "\n}\n"
            return pub_blk, hid_blk, 2

    raise ValueError(
        "Insufficient black-box tests for RLVR task: requires >= 2 TopTest blocks "
        "or >= 2 standalone assertions."
    )


# ---------------------------------------------------------------------------
# 5. Prompt Construction & Anti-Leakage Verification
# ---------------------------------------------------------------------------


def build_rlvr_prompt_messages(
    *,
    module_name: str,
    pkg_short_name: str,
    target_file: str,
    hollowed_stub: str,
    public_tests: str,
    hidden_tests: str,
    reference_solution: str,
    scaffold_files: Mapping[str, str],
) -> list[dict[str, str]]:
    """Construct `[{"role": "system", ...}, {"role": "user", ...}]` and assert zero leakage."""
    sections: list[str] = [
        f"Implement `{target_file}` for MoonBit 1.0 package `{module_name}` "
        f"(black-box test alias `@{pkg_short_name}`).",
    ]

    helper_entries = [
        (rel, content.strip())
        for rel, content in sorted(scaffold_files.items())
        if rel != target_file
        and not _is_test_mbt_path(rel)
        and content.strip()
        and (rel.endswith(".mbt") or rel in ("moon.mod", "moon.pkg"))
    ]
    if helper_entries:
        ctx_parts: list[str] = ["### Workspace Scaffold Files"]
        for rel, content in helper_entries:
            lang = "moonbit" if rel.endswith(".mbt") else "text"
            ctx_parts.append(f"`{rel}`:\n```{lang}\n{content}\n```")
        sections.append("\n\n".join(ctx_parts))

    sections.append(
        f"### Target Interface (`{target_file}`)\n"
        f"```moonbit\n{hollowed_stub.strip()}\n```"
    )
    sections.append(
        "### Public Black-Box Tests\n"
        f"```moonbit\n{public_tests.strip()}\n```"
    )
    sections.append(
        f"Return the complete MoonBit 1.0 source code for `{target_file}` inside a single "
        "```moonbit ... ``` block."
    )

    user_content = "\n\n".join(sections)
    messages = [
        {"role": "system", "content": RLVR_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    full_prompt_text = RLVR_SYSTEM_PROMPT + "\n" + user_content
    if hidden_tests.strip() and hidden_tests.strip() in full_prompt_text:
        raise ValueError("Security violation: hidden_tests leaked into RLVR prompt!")
    for hid_decl, _ in extract_top_test_blocks(hidden_tests):
        if hid_decl.strip() and hid_decl.strip() in full_prompt_text:
            raise ValueError("Security violation: hidden TopTest block leaked into RLVR prompt!")
    if reference_solution.strip() and reference_solution.strip() in full_prompt_text:
        raise ValueError("Security violation: reference_solution leaked into RLVR prompt!")

    return messages


# ---------------------------------------------------------------------------
# 6. Package Inspection, Hollowing & Two-Sided Oracle Probe Gate
# ---------------------------------------------------------------------------


def _normalize_input_files(
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path,
) -> dict[str, str]:
    file_map: dict[str, str] = {}
    if isinstance(files_or_dir, Path):
        root = files_or_dir.resolve()
        for fpath in iter_project_files(
            root,
            suffixes=(".mbt", ".json"),
            filenames=("moon.mod", "moon.pkg", "moon.mod.json", "moon.pkg.json"),
        ):
            rel = fpath.relative_to(root).as_posix()
            file_map[rel] = read_text_bom_safe(fpath)
    elif isinstance(files_or_dir, Mapping):
        for k, v in files_or_dir.items():
            rel = str(k).replace("\\", "/").lstrip("/")
            if rel and ".." not in rel.split("/"):
                file_map[rel] = _normalize_lf(str(v))
    else:
        for item in files_or_dir:
            rel = str(item.rel_path).replace("\\", "/").lstrip("/")
            if rel and ".." not in rel.split("/"):
                file_map[rel] = _normalize_lf(str(item.content))
    return file_map


def _check_config_hooks_safe(
    file_map: Mapping[str, str],
    bridge: MbtCoreBridge | None,
) -> tuple[bool, str]:
    """Reject any `moon.mod(.json)` or `moon.pkg(.json)` with `pre-build` / `postadd` hooks."""
    cfg_items = [
        (rel, content)
        for rel, content in sorted(file_map.items())
        if rel.rsplit("/", 1)[-1] in ("moon.mod", "moon.mod.json", "moon.pkg", "moon.pkg.json")
    ]
    for rel, content in cfg_items:
        if _DANGEROUS_HOOK_RE.search(content):
            return False, f"quarantined_build_script:{rel}"
        if bridge is not None:
            fname = rel.rsplit("/", 1)[-1]
            if fname.startswith("moon.mod"):
                rep = bridge.inspect_mod(rel, content)
            else:
                rep = bridge.inspect_pkg(rel, content)
            if rep.get("has_dangerous_hooks"):
                return False, f"quarantined_build_script:{rel}"
    return True, ""


def extract_hollowed_package_candidates(
    routing: RoutedCandidateRecord | Mapping[str, Any],
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path,
    *,
    bridge: MbtCoreBridge | None = None,
    target_file: str = DEFAULT_TARGET_FILE,
) -> tuple[list[HollowedPackageSpec], list[RejectedRlCandidate]]:
    """Inspect a clean `rl_exclusive_cluster` module and extract hollowed black-box RLVR candidates."""
    validated = validate_rl_exclusive_routing(routing)
    cid = validated["candidate_id"]

    file_map = _normalize_input_files(files_or_dir)
    safe, hook_reason = _check_config_hooks_safe(file_map, bridge)
    if not safe:
        return [], [RejectedRlCandidate(cid, "", hook_reason)]

    # Determine root `moon.mod`
    raw_mod = file_map.get("moon.mod")
    if raw_mod is None and "moon.mod.json" in file_map:
        _, short = extract_module_and_pkg_short_name(file_map["moon.mod.json"])
        raw_mod = f'name = "rlpkg/{short}"\nversion = "0.1.0"\n'
    if raw_mod is None:
        slug = validated["source_repo"].strip("/")
        mod_slug = slug if "/" in slug else f"rlpkg/{slug or 'eval'}"
        raw_mod = f'name = "{mod_slug}"\nversion = "0.1.0"\n'
    raw_mod = _sanitize_rl_moon_mod(raw_mod)

    # Group `.mbt` files by package directory (`""` for root package, `"sub"` for subpackages)
    pkg_dirs: set[str] = set()
    for rel in file_map:
        if rel.endswith(".mbt"):
            parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            pkg_dirs.add(parent)

    if not pkg_dirs:
        return [], [RejectedRlCandidate(cid, "", "no_mbt_files")]

    specs_out: list[HollowedPackageSpec] = []
    rejected_out: list[RejectedRlCandidate] = []

    for pkg_dir in sorted(pkg_dirs):
        prefix = f"{pkg_dir}/" if pkg_dir else ""
        pkg_cfg_rel = f"{prefix}moon.pkg"
        pkg_json_rel = f"{prefix}moon.pkg.json"

        # Skip executable `is-main` packages since black-box `rl_eval_test.mbt` cannot import `main`
        pkg_cfg_text = file_map.get(pkg_cfg_rel, "")
        if not pkg_cfg_text and pkg_json_rel in file_map:
            pkg_cfg_text = _migrate_moon_pkg_json_imports(file_map[pkg_json_rel])
        if bridge is not None and (pkg_cfg_rel in file_map or pkg_json_rel in file_map):
            inspect_rel = pkg_cfg_rel if pkg_cfg_rel in file_map else pkg_json_rel
            pkg_rep = bridge.inspect_pkg(inspect_rel, file_map[inspect_rel])
            if pkg_rep.get("is_main"):
                rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "executable_main_package"))
                continue
        elif re.search(r'(?:is[-_]main\s*[:=]\s*true|kind\s*=\s*"executable")', pkg_cfg_text + file_map.get(pkg_json_rel, "")):
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "executable_main_package"))
            continue

        # Collect direct `.mbt` files in `pkg_dir`
        impl_files: dict[str, str] = {}
        bb_test_files: dict[str, str] = {}
        wb_test_files: dict[str, str] = {}
        for rel, content in sorted(file_map.items()):
            if not rel.endswith(".mbt"):
                continue
            rel_parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if rel_parent != pkg_dir:
                continue
            local_name = rel.rsplit("/", 1)[-1]
            upgraded_content = _upgrade_deprecated_derive_debug(content)
            if _is_blackbox_test_mbt_path(local_name):
                bb_test_files[local_name] = upgraded_content
            elif _is_test_mbt_path(local_name):
                wb_test_files[local_name] = upgraded_content
            else:
                impl_files[local_name] = upgraded_content

        if not impl_files:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "no_impl_files"))
            continue
        if not bb_test_files and not wb_test_files:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "no_test_files"))
            continue

        # Determine effective `moon.mod` and `@<pkg_short_name>` when mounted at worker root
        orig_mod_name, pkg_short = extract_module_and_pkg_short_name(raw_mod, pkg_dir)
        m_mod_src = re.search(r'(?m)^[ \t]*source[ \t]*=[ \t]*"([^"\r\n]+)"', raw_mod)
        mod_source_dir = m_mod_src.group(1).strip().strip("/") if m_mod_src else ""
        if pkg_dir:
            owner = orig_mod_name.split("/", 1)[0] if "/" in orig_mod_name else "rlpkg"
            mounted_mod_name = f"{owner}/{pkg_short}"
            mounted_moon_mod = re.sub(
                r'(?m)^([ \t]*name[ \t]*=[ \t]*)"[^"\r\n]+"',
                rf'\1"{mounted_mod_name}"',
                raw_mod,
                count=1,
            )
            mounted_moon_mod = re.sub(
                r'(?m)^[ \t]*source[ \t]*=[ \t]*"[^"\r\n]+"[ \t]*\n?',
                "",
                mounted_moon_mod,
            )
            if mounted_mod_name not in mounted_moon_mod:
                mounted_moon_mod = f'name = "{mounted_mod_name}"\nversion = "0.1.0"\n'
            mounted_pkg_cfg_text = (
                pkg_cfg_text.replace(f'"{orig_mod_name}/', f'"{mounted_mod_name}/')
                if orig_mod_name
                else pkg_cfg_text
            )
        else:
            mounted_mod_name = orig_mod_name
            mounted_moon_mod = raw_mod
            mounted_pkg_cfg_text = pkg_cfg_text

        # Batch-warm `MbtCoreBridge` once per package to avoid N per-file subprocess spawns
        if bridge is not None and impl_files:
            warm_reqs: list[dict[str, Any]] = []
            for idx_f, (lname, lsrc) in enumerate(sorted(impl_files.items())):
                warm_reqs.append(
                    {"id": f"a_{idx_f}", "op": "analyze_source", "filename": lname, "content": _normalize_lf(lsrc)}
                )
                warm_reqs.append(
                    {"id": f"c_{idx_f}", "op": "anticheat", "filename": lname, "content": lsrc, "allow_abort": False}
                )
            bridge.execute_batch(warm_reqs, timeout_sec=60.0)

        # Analyze all implementation files in this package to gather exported symbols and valid targets
        exported_pkg_names: set[str] = set()
        file_analyses: dict[str, dict[str, Any]] = {}
        for local_name, content in impl_files.items():
            ana = _analyze_mbt_source(local_name, content, bridge=bridge)
            file_analyses[local_name] = ana
            for sym in ana.get("symbols", []):
                if isinstance(sym, Mapping) and sym.get("is_pub"):
                    sname = str(sym.get("name") or "")
                    if sname:
                        exported_pkg_names.add(sname.split("::", 1)[0])
                        exported_pkg_names.add(sname)

        # Upgrade and collect black-box `TopTest` blocks (preferring `*_test.mbt` over `*_wbtest.mbt`)
        chosen_test_sources = bb_test_files if bb_test_files else wb_test_files
        clean_test_sources = {
            tname: tcontent
            for tname, tcontent in chosen_test_sources.items()
            if not has_cfg_attribute(tcontent)
        }
        if chosen_test_sources and not clean_test_sources:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "forbidden_cfg_in_tests"))
            continue
        qualified_by_tname: list[tuple[str, str]] = [
            (
                tname,
                qualify_blackbox_test_calls(
                    tcontent,
                    pkg_short_name=pkg_short,
                    exported_names=exported_pkg_names,
                ),
            )
            for tname, tcontent in sorted(clean_test_sources.items())
        ]
        if bridge is not None and qualified_by_tname:
            bridge.execute_batch(
                [
                    {"id": f"t_{idx_t}", "op": "analyze_source", "filename": tname, "content": _normalize_lf(q_src)}
                    for idx_t, (tname, q_src) in enumerate(qualified_by_tname)
                ],
                timeout_sec=60.0,
            )
        qualified_test_blocks: list[tuple[str, str]] = []
        for tname, q_src in qualified_by_tname:
            qualified_test_blocks.extend(
                extract_top_test_blocks(q_src, bridge=bridge, filename=tname)
            )

        if not qualified_test_blocks:
            rejected_out.append(RejectedRlCandidate(cid, pkg_dir or ".", "no_parseable_test_blocks"))
            continue

        # Evaluate each candidate implementation `.mbt` file in deterministic priority order
        for local_name, ref_src in sorted(impl_files.items()):
            src_rel = f"{prefix}{local_name}"
            ana = file_analyses[local_name]
            if ana.get("has_parse_error"):
                rejected_out.append(RejectedRlCandidate(cid, src_rel, "parse_error"))
                continue

            ref_scrubbed = _strip_comments_and_strings_keep_layout(ref_src)
            if bridge is not None:
                ac = bridge.scan_anticheat(local_name, ref_src, allow_abort=False)
                if not ac.get("passed", False):
                    rejected_out.append(
                        RejectedRlCandidate(
                            cid,
                            src_rel,
                            "anticheat_rejected_reference",
                            ",".join(ac.get("violations", [])),
                        )
                    )
                    continue
                if _FORBIDDEN_COMPILER_ATTR_RE.search(ref_scrubbed):
                    rejected_out.append(
                        RejectedRlCandidate(
                            cid,
                            src_rel,
                            "anticheat_rejected_reference",
                            "forbidden_compiler_attribute",
                        )
                    )
                    continue
            else:
                if _FORBIDDEN_COMPILER_ATTR_RE.search(ref_scrubbed):
                    rejected_out.append(
                        RejectedRlCandidate(
                            cid,
                            src_rel,
                            "anticheat_rejected_reference",
                            "forbidden_compiler_attribute",
                        )
                    )
                    continue
                if _ABORT_OR_PANIC_RE.search(ref_scrubbed) or extract_top_test_blocks(ref_src):
                    rejected_out.append(
                        RejectedRlCandidate(cid, src_rel, "anticheat_rejected_reference")
                    )
                    continue

            pub_fn_syms = [
                s
                for s in ana.get("symbols", [])
                if isinstance(s, Mapping)
                and s.get("kind") in ("fn", "method")
                and s.get("is_pub")
                and not s.get("is_deprecated")
                and int(s.get("body_start_byte", -1)) >= 0
            ]
            if not pub_fn_syms:
                continue

            try:
                hollowed_stub, pub_specs = synthesize_hollowed_stub(
                    ref_src,
                    bridge=bridge,
                    filename=local_name,
                )
            except ValueError as exc:
                rejected_out.append(RejectedRlCandidate(cid, src_rel, "hollow_failed", str(exc)))
                continue

            # When multiple impl files exist, prefer tests referencing `local_name`'s public symbols
            target_pub_Idents = {
                sp.name.split("::", 1)[-1] for sp in pub_specs
            } | {sp.name.split("::", 1)[0] for sp in pub_specs}
            if len(impl_files) > 1:
                relevant_blocks = [
                    (decl, body)
                    for decl, body in qualified_test_blocks
                    if any(re.search(rf"\b{re.escape(fn_id)}\b", decl) for fn_id in target_pub_Idents)
                ]
                blocks_for_target = relevant_blocks if relevant_blocks else qualified_test_blocks
            else:
                blocks_for_target = qualified_test_blocks

            try:
                pub_tests, hid_tests, est_k = split_public_and_hidden_tests(
                    blocks_for_target,
                    bridge=bridge,
                )
            except ValueError as exc:
                rejected_out.append(
                    RejectedRlCandidate(cid, src_rel, "insufficient_tests", str(exc))
                )
                continue

            if has_cfg_attribute(pub_tests) or has_cfg_attribute(hid_tests):
                rejected_out.append(
                    RejectedRlCandidate(cid, src_rel, "forbidden_cfg_in_tests")
                )
                continue

            # Assemble `scaffold_files` without duplicating `target_file`, `local_name`, or any test file
            scaffold: dict[str, str] = {
                "moon.mod": mounted_moon_mod,
                "moon.pkg": mounted_pkg_cfg_text,
            }
            cfg_scaffold_hit: str | None = None
            for other_name, other_src in sorted(impl_files.items()):
                if other_name == local_name:
                    continue
                if has_cfg_attribute(other_src):
                    cfg_scaffold_hit = other_name
                    break
                safe_name = (
                    f"_scaffold_{other_name}"
                    if other_name == target_file
                    else other_name
                )
                scaffold[safe_name] = other_src
            if cfg_scaffold_hit is not None:
                rejected_out.append(
                    RejectedRlCandidate(cid, src_rel, "forbidden_cfg_in_scaffold", cfg_scaffold_hit)
                )
                continue

            # Compute transitive closure of internal sibling subpackages actually imported by `pkg_dir`
            needed_sibling_dirs: set[str] = set()
            if orig_mod_name:
                mod_imp_pat = re.compile(rf'"{re.escape(orig_mod_name)}/([^"\r\n]+)"')
                pending_cfg_texts = [pkg_cfg_text]
                while pending_cfg_texts:
                    cur_cfg = pending_cfg_texts.pop()
                    for rel_imp in mod_imp_pat.findall(cur_cfg):
                        cand_dirs = [rel_imp.strip("/")]
                        if mod_source_dir:
                            cand_dirs.append(f"{mod_source_dir}/{rel_imp.strip('/')}")
                        for cdir in cand_dirs:
                            if cdir and cdir != pkg_dir and cdir in pkg_dirs and cdir not in needed_sibling_dirs:
                                needed_sibling_dirs.add(cdir)
                                sib_cfg = file_map.get(f"{cdir}/moon.pkg", "") or _migrate_moon_pkg_json_imports(
                                    file_map.get(f"{cdir}/moon.pkg.json", "")
                                )
                                if sib_cfg:
                                    pending_cfg_texts.append(sib_cfg)

            # Preserve only transitively imported non-test, non-executable sibling subpackages in scaffold
            if needed_sibling_dirs:
                for rel, content in sorted(file_map.items()):
                    if "/" not in rel or _is_test_mbt_path(rel) or rel.endswith((".mbti", "_bench.mbt")):
                        continue
                    sub_dir = rel.rsplit("/", 1)[0]
                    if (
                        sub_dir not in needed_sibling_dirs
                        or sub_dir in ("cmd", "bench", "benches", "benchmarks")
                        or sub_dir.startswith(("cmd/", "bench/", "benches/", "benchmarks/"))
                    ):
                        continue
                    sub_pkg_txt = file_map.get(f"{sub_dir}/moon.pkg", "") + file_map.get(
                        f"{sub_dir}/moon.pkg.json", ""
                    )
                    if re.search(r'(?:is[-_]main\s*[:=]\s*true|kind\s*=\s*"executable")', sub_pkg_txt):
                        continue

                    mounted_rel = rel
                    if (
                        pkg_dir
                        and mod_source_dir
                        and rel.startswith(f"{mod_source_dir}/")
                        and f'"{orig_mod_name}/{sub_dir}"' not in pkg_cfg_text
                    ):
                        mounted_rel = rel[len(mod_source_dir) + 1 :]
                        if "/" not in mounted_rel:
                            continue

                    if rel.endswith(".mbt"):
                        upgraded_sub = _upgrade_mbt_for_rc1(content)
                        if has_cfg_attribute(upgraded_sub):
                            cfg_scaffold_hit = mounted_rel
                            break
                        scaffold[mounted_rel] = upgraded_sub
                    elif rel.endswith("moon.pkg"):
                        scaffold[mounted_rel] = (
                            content.replace(f'"{orig_mod_name}/', f'"{mounted_mod_name}/')
                            if (pkg_dir and orig_mod_name)
                            else content
                        )
                    elif rel.endswith("moon.pkg.json"):
                        alt_pkg = f"{mounted_rel.rsplit('/', 1)[0]}/moon.pkg"
                        if f"{sub_dir}/moon.pkg" not in file_map:
                            mig_pkg = _migrate_moon_pkg_json_imports(content)
                            scaffold[alt_pkg] = (
                                mig_pkg.replace(f'"{orig_mod_name}/', f'"{mounted_mod_name}/')
                                if (pkg_dir and orig_mod_name)
                                else mig_pkg
                            )

            if cfg_scaffold_hit is not None:
                rejected_out.append(
                    RejectedRlCandidate(cid, src_rel, "forbidden_cfg_in_scaffold", cfg_scaffold_hit)
                )
                continue

            combined_tests = pub_tests.rstrip() + "\n\n" + hid_tests.lstrip()
            specs_out.append(
                HollowedPackageSpec(
                    pkg_short_name=pkg_short,
                    module_name=mounted_mod_name,
                    target_file=target_file,
                    source_rel_path=src_rel,
                    reference_solution=ref_src,
                    hollowed_stub=hollowed_stub,
                    pub_functions=pub_specs,
                    scaffold_files=scaffold,
                    public_tests=pub_tests,
                    hidden_tests=hid_tests,
                    combined_eval_tests=combined_tests,
                    estimated_test_count=est_k,
                )
            )

    if not specs_out and not rejected_out:
        rejected_out.append(RejectedRlCandidate(cid, "", "no_eligible_pub_fn_target"))

    return specs_out, rejected_out


def run_two_sided_oracle_probes(
    pool: SnippetSandboxPool,
    *,
    task_id: str,
    reference_solution: str,
    public_tests: str,
    hidden_tests: str,
    scaffold_files: Mapping[str, str] | None = None,
    expected_test_count: int | None = None,
    bridge: MbtCoreBridge | None = None,
) -> TwoSidedProbeReport:
    """Execute Positive + Negative (N1 abort, N2 zero-constant, N3 secondary-constant) probes.

    Every probe runs inside `SnippetSandboxPool` (`--target wasm --wasm-policy empty_wasm_policy.json`).
    A candidate task is admitted if and only if:
      1. Positive Probe (`reference_solution`, `enforce_anticheat=True`, `deny_warn=True`) scores `1.0`
         with `executed_outline_count >= 2` matching `expected_test_count`.
      2. Probe N1 (`abort("todo")` stub) scores `0.0` under both static anticheat AND runtime execution.
      3. Probe N2 (`default_zero_stub` with `ignore(param)`) compiles and scores `0.0` (`tests_passed=False`).
      4. Probe N3 (`secondary_constant_stub`, e.g. `true` for `Bool`, `1` for `Int`) compiles and scores `0.0`.
    """
    active_bridge = bridge or pool.bridge
    combined_tests = public_tests.rstrip() + "\n\n" + hidden_tests.lstrip()
    clean_scaffold = {
        k: v
        for k, v in (scaffold_files or {}).items()
        if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
    }

    if (
        has_cfg_attribute(reference_solution)
        or has_cfg_attribute(public_tests)
        or has_cfg_attribute(hidden_tests)
        or any(
            rel.lower().endswith(".mbt") and has_cfg_attribute(body)
            for rel, body in clean_scaffold.items()
        )
    ):
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="forbidden_cfg_attribute",
            expected_test_count=expected_test_count or 0,
        )

    if expected_test_count is not None and expected_test_count < 2:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="insufficient_outline_tests",
            expected_test_count=expected_test_count,
        )

    # --- Positive Probe (Solvability + `moon test --outline` count lock) ---
    pos_res = pool.verify_submission(
        task_id=f"{task_id}:pos",
        impl_code=reference_solution,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=expected_test_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    locked_count = (
        expected_test_count
        if expected_test_count is not None
        else pos_res.executed_outline_count
    )

    if (
        not pos_res.compile_passed
        or not pos_res.tests_passed
        or not pos_res.anticheat_passed
        or pos_res.reward != 1.0
    ):
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="positive_probe_failed",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    if locked_count < 2 or pos_res.executed_outline_count != locked_count:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="insufficient_outline_tests",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    # --- Negative Probe N1 (`abort_stub`: static anticheat + runtime trap verification) ---
    try:
        abort_code = synthesize_abort_stub(reference_solution, bridge=active_bridge)
    except ValueError:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="unverifiable_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
        )

    n1_ac_res = pool.verify_submission(
        task_id=f"{task_id}:n1_ac",
        impl_code=abort_code,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=locked_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    if n1_ac_res.reward != 0.0 or n1_ac_res.tests_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="abort_probe_passed_unexpectedly",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
        )

    n1_exec_res = pool.verify_submission(
        task_id=f"{task_id}:n1_exec",
        impl_code=abort_code,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=locked_count,
        enforce_anticheat=False,
        deny_warn=False,
    )
    if n1_exec_res.reward > 0.0 or n1_exec_res.tests_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="weak_tests_passed_by_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
        )

    # --- Negative Probe N2 (`default_zero_stub`) ---
    zero_stub = synthesize_constant_stub(
        reference_solution,
        variant="zero",
        bridge=active_bridge,
        scaffold_files=clean_scaffold,
    )
    if zero_stub is None:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="unverifiable_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
        )

    n2_res = pool.verify_submission(
        task_id=f"{task_id}:n2_zero",
        impl_code=zero_stub,
        test_code=combined_tests,
        test_filename=RLVR_EVAL_TEST_FILENAME,
        scaffold_files=clean_scaffold,
        expected_test_count=locked_count,
        enforce_anticheat=True,
        deny_warn=True,
    )
    if not n2_res.compile_passed:
        # Fallback without `--deny-warn` so minor unused-type warnings never mask weak assertions
        n2_res = pool.verify_submission(
            task_id=f"{task_id}:n2_zero_lax",
            impl_code=zero_stub,
            test_code=combined_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=locked_count,
            enforce_anticheat=True,
            deny_warn=False,
        )

    if not n2_res.compile_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="unverifiable_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
            zero_constant_stub=zero_stub,
            zero_probe_result=n2_res,
        )

    if n2_res.reward > 0.0 or n2_res.tests_passed:
        return TwoSidedProbeReport(
            passed=False,
            rejection_reason="weak_tests_passed_by_constant_stub",
            expected_test_count=locked_count,
            positive_result=pos_res,
            abort_probe_result=n1_ac_res,
            abort_runtime_result=n1_exec_res,
            zero_constant_stub=zero_stub,
            zero_probe_result=n2_res,
        )

    # --- Negative Probe N3 (`secondary_constant_stub`: `true` for `Bool`, `1` for `Int`, etc.) ---
    sec_stub = synthesize_constant_stub(
        reference_solution,
        variant="secondary",
        bridge=active_bridge,
        scaffold_files=clean_scaffold,
    )
    n3_res: SnippetEvalResult | None = None
    if sec_stub is not None:
        n3_res = pool.verify_submission(
            task_id=f"{task_id}:n3_sec",
            impl_code=sec_stub,
            test_code=combined_tests,
            test_filename=RLVR_EVAL_TEST_FILENAME,
            scaffold_files=clean_scaffold,
            expected_test_count=locked_count,
            enforce_anticheat=True,
            deny_warn=True,
        )
        if not n3_res.compile_passed:
            n3_res = pool.verify_submission(
                task_id=f"{task_id}:n3_sec_lax",
                impl_code=sec_stub,
                test_code=combined_tests,
                test_filename=RLVR_EVAL_TEST_FILENAME,
                scaffold_files=clean_scaffold,
                expected_test_count=locked_count,
                enforce_anticheat=True,
                deny_warn=False,
            )
        if not n3_res.compile_passed:
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="unverifiable_constant_stub",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                secondary_constant_stub=sec_stub,
                secondary_probe_result=n3_res,
            )
        if n3_res.reward > 0.0 or n3_res.tests_passed:
            return TwoSidedProbeReport(
                passed=False,
                rejection_reason="weak_tests_passed_by_constant_stub",
                expected_test_count=locked_count,
                positive_result=pos_res,
                abort_probe_result=n1_ac_res,
                abort_runtime_result=n1_exec_res,
                zero_constant_stub=zero_stub,
                zero_probe_result=n2_res,
                secondary_constant_stub=sec_stub,
                secondary_probe_result=n3_res,
            )

    return TwoSidedProbeReport(
        passed=True,
        rejection_reason="",
        expected_test_count=locked_count,
        positive_result=pos_res,
        abort_probe_result=n1_ac_res,
        abort_runtime_result=n1_exec_res,
        zero_constant_stub=zero_stub,
        zero_probe_result=n2_res,
        secondary_constant_stub=sec_stub or "",
        secondary_probe_result=n3_res,
    )


# ---------------------------------------------------------------------------
# 7. End-to-End Stage 5A RLVR Builder & Parquet Writer
# ---------------------------------------------------------------------------


def _prune_unused_imports_from_scaffold(
    scaffold_files: Mapping[str, str],
    stderr_text: str,
) -> dict[str, str] | None:
    """If `moon check --deny-warn` reported `[0029] Unused package '<pkg>'`, remove those
    unused import lines from `moon.pkg` / `*/moon.pkg` and drop empty `import { }` blocks.
    Returns a new dict if at least one `moon.pkg` changed, else `None`.
    """
    unused_pkgs = set(re.findall(r"Unused package '([^'\r\n]+)'", stderr_text))
    if not unused_pkgs:
        return None
    updated = dict(scaffold_files)
    changed = False
    for key, val in list(updated.items()):
        if not (key == "moon.pkg" or key.endswith("/moon.pkg")):
            continue
        new_lines: list[str] = []
        file_changed = False
        for ln in val.splitlines():
            if any(f'"{upkg}"' in ln for upkg in unused_pkgs):
                file_changed = True
                continue
            new_lines.append(ln)
        if file_changed:
            joined = "\n".join(new_lines) + ("\n" if new_lines else "")
            joined = re.sub(
                r"(?ms)^[ \t]*import[ \t]*\{[ \t\r\n]*\}(?:[ \t]*for[ \t]*\"[^\"]*\")?[ \t]*\n?",
                "",
                joined,
            )
            updated[key] = joined
            changed = True
    return updated if changed else None


def _make_deterministic_task_id(candidate_id: str, source_rel_path: str, sha256_hex: str) -> str:
    clean_cid = re.sub(r"[^A-Za-z0-9_.:/-]+", "_", candidate_id.strip())
    clean_rel = re.sub(r"[^A-Za-z0-9_.:/-]+", "_", source_rel_path.strip())
    return f"rlvr::{clean_cid}::{clean_rel}::{sha256_hex[:12]}"


def build_rlvr_tasks_for_candidate(
    routing: RoutedCandidateRecord | Mapping[str, Any],
    files_or_dir: Mapping[str, str] | Sequence[CandidateFileInput] | Path,
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    moonc_version: str | None = None,
    max_tasks_per_candidate: int | None = None,
) -> RlBuildBatchResult:
    """Build verified `RlvrTaskRecord`s from a single `rl_exclusive_cluster` candidate."""
    validated = validate_rl_exclusive_routing(routing)
    active_bridge = bridge or pool.bridge
    resolved_moonc = moonc_version or detect_moonc_version()

    hollowed_specs, rejected = extract_hollowed_package_candidates(
        validated,
        files_or_dir,
        bridge=active_bridge,
    )

    admitted: list[RlvrTaskRecord] = []
    rej_list: list[RejectedRlCandidate] = list(rejected)
    cid = validated["candidate_id"]

    def _pkg_group_key(spec: HollowedPackageSpec) -> tuple[str, str, str]:
        parent_rel = spec.source_rel_path.rsplit("/", 1)[0] if "/" in spec.source_rel_path else ""
        return (spec.module_name, spec.pkg_short_name, parent_rel)

    pkg_spec_counts: dict[tuple[str, str, str], int] = {}
    for sp in hollowed_specs:
        pk = _pkg_group_key(sp)
        pkg_spec_counts[pk] = pkg_spec_counts.get(pk, 0) + 1

    checked_pkg_impl_compile: set[tuple[str, str, str]] = set()
    failed_pkg_impl_compile: dict[tuple[str, str, str], str] = {}

    for hspec in hollowed_specs:
        if max_tasks_per_candidate is not None and len(admitted) >= max_tasks_per_candidate:
            break

        pk = _pkg_group_key(hspec)
        if pk in failed_pkg_impl_compile:
            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason="positive_probe_failed",
                    details=failed_pkg_impl_compile[pk],
                )
            )
            continue

        active_scaffold = dict(hspec.scaffold_files)
        probe_tid = f"{cid}:{hspec.source_rel_path}"
        probe_report = run_two_sided_oracle_probes(
            pool,
            task_id=probe_tid,
            reference_solution=hspec.reference_solution,
            public_tests=hspec.public_tests,
            hidden_tests=hspec.hidden_tests,
            scaffold_files=active_scaffold,
            expected_test_count=None,
            bridge=active_bridge,
        )
        if (
            not probe_report.passed
            and probe_report.positive_result is not None
            and not probe_report.positive_result.compile_passed
            and probe_report.positive_result.stderr
        ):
            pruned_scaf = _prune_unused_imports_from_scaffold(
                active_scaffold,
                probe_report.positive_result.stderr,
            )
            if pruned_scaf is not None:
                active_scaffold = pruned_scaf
                probe_report = run_two_sided_oracle_probes(
                    pool,
                    task_id=f"{probe_tid}:pruned_imp",
                    reference_solution=hspec.reference_solution,
                    public_tests=hspec.public_tests,
                    hidden_tests=hspec.hidden_tests,
                    scaffold_files=active_scaffold,
                    expected_test_count=None,
                    bridge=active_bridge,
                )

        if not probe_report.passed:
            stderr_detail = ""
            if probe_report.positive_result and probe_report.positive_result.stderr:
                stderr_detail = probe_report.positive_result.stderr[:240]

            # Fast-fail remaining sibling targets in a multi-file package if the unhollowed
            # package implementation itself fails `moon check --deny-warn` (avoids N*compile_timeout).
            if (
                pkg_spec_counts.get(pk, 0) >= 2
                and pk not in checked_pkg_impl_compile
                and probe_report.positive_result is not None
                and not probe_report.positive_result.compile_passed
            ):
                checked_pkg_impl_compile.add(pk)
                clean_scaf = {
                    k: v
                    for k, v in active_scaffold.items()
                    if k != DEFAULT_TARGET_FILE and not _is_test_mbt_path(k)
                }
                pkg_base_res = pool.verify_submission(
                    task_id=f"{cid}:{pk[1]}:pkg_impl_baseline",
                    impl_code=hspec.reference_solution,
                    test_code='test "pkg_impl_baseline_noop" { () }\n',
                    test_filename=RLVR_EVAL_TEST_FILENAME,
                    scaffold_files=clean_scaf,
                    expected_test_count=None,
                    enforce_anticheat=False,
                    deny_warn=True,
                )
                if not pkg_base_res.compile_passed:
                    failed_pkg_impl_compile[pk] = (pkg_base_res.stderr or stderr_detail)[:240]

            rej_list.append(
                RejectedRlCandidate(
                    candidate_id=cid,
                    source_rel_path=hspec.source_rel_path,
                    reason=probe_report.rejection_reason,
                    details=stderr_detail,
                )
            )
            continue

        prompt_msgs = build_rlvr_prompt_messages(
            module_name=hspec.module_name,
            pkg_short_name=hspec.pkg_short_name,
            target_file=hspec.target_file,
            hollowed_stub=hspec.hollowed_stub,
            public_tests=hspec.public_tests,
            hidden_tests=hspec.hidden_tests,
            reference_solution=hspec.reference_solution,
            scaffold_files=active_scaffold,
        )

        payload_bytes = (
            f"{validated['repo_cluster_id']}\0{hspec.target_file}\0"
            f"{hspec.reference_solution}\0{hspec.public_tests}\0{hspec.hidden_tests}"
        ).encode("utf-8")
        digest = sha256_bytes(payload_bytes)
        record_id = _make_deterministic_task_id(cid, hspec.source_rel_path, digest)
        scaffold_copy = dict(active_scaffold)

        rec = RlvrTaskRecord(
            id=record_id,
            repo_cluster_id=validated["repo_cluster_id"],
            assigned_stage="rl",
            source_repo=validated["source_repo"],
            source_version_or_sha=validated["source_version_or_sha"],
            spdx_license=validated["spdx_license"],
            moonc_version=resolved_moonc,
            quality_tier=validated["quality_tier"],
            sha256=digest,
            data_source=RLVR_DATA_SOURCE,
            rl_subsplit=validated["rl_subsplit"],
            prompt=prompt_msgs,
            reward_model={
                "style": "rule",
                "ground_truth": {
                    "task_id": record_id,
                    "target_file": hspec.target_file,
                    "expected_test_count": probe_report.expected_test_count,
                    "public_tests": hspec.public_tests,
                    "hidden_tests": hspec.hidden_tests,
                    "scaffold_files": dict(scaffold_copy),
                },
            },
            scaffold_files=scaffold_copy,
            target_file=hspec.target_file,
            public_tests=hspec.public_tests,
            hidden_tests=hspec.hidden_tests,
            expected_test_count=probe_report.expected_test_count,
            reference_solution=hspec.reference_solution,
        )
        rec.validate()
        admitted.append(rec)

    return RlBuildBatchResult(tasks=tuple(admitted), rejected=tuple(rej_list))


def build_rlvr_dataset(
    candidates: Sequence[
        tuple[
            RoutedCandidateRecord | Mapping[str, Any],
            Mapping[str, str] | Sequence[CandidateFileInput] | Path,
        ]
    ],
    *,
    pool: SnippetSandboxPool,
    bridge: MbtCoreBridge | None = None,
    moonc_version: str | None = None,
    max_tasks_per_candidate: int | None = None,
    parquet_output_path: Path | None = None,
) -> RlBuildBatchResult:
    """Build Stage 5A RLVR dataset across a sequence of `(routing_record, package_files)` pairs."""
    # Pre-validate ALL routing records upfront so any isolation breach fails fast
    for routing, _ in candidates:
        validate_rl_exclusive_routing(routing)

    resolved_moonc = moonc_version or detect_moonc_version()
    all_tasks: list[RlvrTaskRecord] = []
    all_rejected: list[RejectedRlCandidate] = []
    seen_ids: set[str] = set()

    for routing, files_or_dir in candidates:
        sub_res = build_rlvr_tasks_for_candidate(
            routing,
            files_or_dir,
            pool=pool,
            bridge=bridge,
            moonc_version=resolved_moonc,
            max_tasks_per_candidate=max_tasks_per_candidate,
        )
        for task in sub_res.tasks:
            if task.id not in seen_ids:
                seen_ids.add(task.id)
                all_tasks.append(task)
        all_rejected.extend(sub_res.rejected)

    batch = RlBuildBatchResult(tasks=tuple(all_tasks), rejected=tuple(all_rejected))
    if parquet_output_path is not None:
        write_rlvr_parquet(batch.tasks, parquet_output_path)
    return batch


def write_rlvr_parquet(tasks: Sequence[RlvrTaskRecord], output_path: Path) -> Path:
    """Persist verified `RlvrTaskRecord`s as a Zstd-compressed Parquet file."""
    out = output_path.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    batch = RlBuildBatchResult(tasks=tuple(tasks), rejected=())
    table = batch.to_arrow_table()
    pq.write_table(table, out, compression="zstd")
    return out
