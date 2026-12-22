"""Zero-API-cost local multi-turn compiler-repair SFT generator.

Calls an OpenAI-compatible or Ollama HTTP endpoint serving an Apache-2.0 local
MoonBit model (reusing PR 1's `eval_harness` clients and code extraction with zero
local PyTorch dependency) to synthesize authentic multi-turn (`len(messages) >= 5`)
compiler-error repair trajectories from `cpt_cluster` source packages.

Hard contracts enforced end-to-end:
  1. Cluster isolation: hard-asserts `repo_cluster_id & rl_exclusive_clusters == empty`
     and passes every candidate through `validate_sft_routing_gate`.
  2. Zero-leak diagnostics: Turn 1 failure diagnostics come strictly from
     `SnippetSandboxPool.check_impl_only(..., deny_warn=False)` with NO test files
     mounted and `_assert_zero_leak_diagnostics` verified.
  3. Dual-layer verification:
       - Layer A (standalone): final `messages[-1]` + `Context Declarations` MUST
         pass empty-sandbox `check_impl_only(..., deny_warn=True)` so Stage 6
         `verify_sft_records` is 100% green.
       - Layer B (package tests): `test_verified=True` requires splicing the final
         implementation into an isolated copy of the original package (leaving
         `*_test.mbt` / `*_wbtest.mbt` read-only) and passing zero-privilege
         `ModuleWorkspaceRunner.test_module(...)`.
  4. Full-turn decontamination & QA: screens ALL `user + assistant` turns through
     `HoldoutDecontamIndex` and runs `_audit_sft_record_layer4` + `<= 4,096` token cap.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
from typing import Any, Mapping, NamedTuple, Sequence

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mbcorpus._resources import get_config_path  # noqa: E402
from mbcorpus.builders.sft_builder import (  # noqa: E402
    DEFAULT_MAX_MBTI_TOKENS,
    DEFAULT_MAX_SFT_TOKENS,
    SYSTEM_PROMPT_COMPILER_REPAIR,
    SftRecord,
    _batch_analyze_sources,
    _collect_package_context_declarations,
    _format_with_pool_safe,
    _is_test_or_deprecated_path,
    _make_sft_record,
    _normalize_lf,
    _promote_private_fn_header,
    _strip_comments_and_strings_keep_layout,
    _synthesize_structured_spec,
    _upgrade_context_types_to_pub_all,
    detect_moonc_version,
    estimate_sft_messages_tokens,
    extract_moonbit_code_blocks,
    has_cfg_attribute,
    has_double_option_antipattern,
    has_legacy_bang_call,
    prune_mbti_for_target,
    scan_sft_antipatterns,
    signature_preserves_parameter_names,
    trim_mbti_to_referenced_symbols,
    validate_sft_routing_gate,
    verify_sft_records,
    write_sft_parquet,
)
from mbcorpus.export.eval_harness import (  # noqa: E402
    EvalModelClient,
    OllamaEvalClient,
    OpenAICompatibleEvalClient,
    _assert_zero_leak_diagnostics,
    _format_zero_leak_diagnostics,
    _strip_markdown_code_fences,
    build_repair_user_message,
    download_and_load_hf_benchmarks,
    render_fallback_chat_prompt,
)
from mbcorpus.io_utils import (  # noqa: E402
    iter_project_files,
    read_jsonl,
    read_text_bom_safe,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import MbtCoreBridge  # noqa: E402
from mbcorpus.quality.audit_report import (  # noqa: E402
    _audit_sft_record_layer4,
    _collect_decontam_views_sft,
)
from mbcorpus.quality.decontaminate import (  # noqa: E402
    HoldoutDecontamIndex,
    load_decontam_policy,
)
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner  # noqa: E402
from mbcorpus.toolchain.mooncakes_deps import parse_allowed_external_deps_arg  # noqa: E402
from mbcorpus.toolchain.snippet_pool import (  # noqa: E402
    CompilerDiagnostic,
    ImplCheckResult,
    SnippetSandboxPool,
)


class MultiturnTargetTask(NamedTuple):
    """Single target function extracted from a verified `cpt_cluster` MoonBit package."""

    provenance: dict[str, Any]
    module_dir: Path
    rel_path: str
    symbol_name: str
    short_name: str
    target_signature: str
    context_code: str
    user_turn1_content: str
    original_file_text: str
    decl_start_byte: int
    decl_end_byte: int
    original_is_pub: bool
    has_package_tests: bool


class MultiturnGenerationReport(NamedTuple):
    """Summary metrics for a multi-turn repair trajectory generation run."""

    records: list[SftRecord]
    targets_attempted: int
    admitted_count: int
    test_verified_count: int
    e3002_count: int
    non_e3002_count: int
    non_e3002_share: float
    error_code_counts: dict[str, int]
    rejection_counts: dict[str, int]
    turn_length_counts: dict[int, int]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "targets_attempted": self.targets_attempted,
            "admitted_count": self.admitted_count,
            "test_verified_count": self.test_verified_count,
            "e3002_count": self.e3002_count,
            "non_e3002_count": self.non_e3002_count,
            "non_e3002_share": self.non_e3002_share,
            "error_code_counts": dict(sorted(self.error_code_counts.items())),
            "rejection_counts": dict(sorted(self.rejection_counts.items())),
            "turn_length_counts": {str(k): v for k, v in sorted(self.turn_length_counts.items())},
        }


def extract_rl_exclusive_clusters(
    routing_rows: Sequence[Mapping[str, Any]],
) -> set[str]:
    """Collect all `repo_cluster_id` values locked to `rl_exclusive_cluster` or `rl` stage."""
    rl_clusters: set[str] = set()
    for row in routing_rows:
        cid = str(row.get("repo_cluster_id") or "").strip()
        if not cid:
            continue
        assigned = str(row.get("assigned_cluster") or "").strip()
        raw_stages = row.get("allowed_stages") or ()
        if hasattr(raw_stages, "tolist") and not isinstance(raw_stages, (str, bytes, Mapping)):
            stages = [str(s) for s in raw_stages.tolist()]
        else:
            stages = [str(s) for s in raw_stages] if not isinstance(raw_stages, (str, bytes)) else []
        if assigned == "rl_exclusive_cluster" or "rl" in stages:
            rl_clusters.add(cid)
    return rl_clusters


def assert_no_rl_exclusive_cluster_overlap(
    candidates: Sequence[tuple[Mapping[str, Any], Path]],
    rl_exclusive_clusters: set[str],
) -> None:
    """Hard-assert that every candidate belongs exclusively to `cpt_cluster` and never
    intersects `rl_exclusive_clusters`. Raises `ValueError` immediately on any violation.
    """
    overlap: list[str] = []
    for row, _mdir in candidates:
        prov = validate_sft_routing_gate(row)
        rcid = prov["repo_cluster_id"]
        if rcid in rl_exclusive_clusters:
            overlap.append(rcid)
    if overlap:
        uniq = sorted(set(overlap))
        raise ValueError(
            f"Hard split-isolation violation: repo_cluster_id intersects rl_exclusive_clusters: {uniq}"
        )


def _load_cpt_cluster_candidates(
    routing_parquet_path: Path,
    stage2_meta_path: Path,
) -> tuple[list[tuple[dict[str, Any], Path]], set[str], dict[str, set[str]]]:
    """Load eligible `cpt_cluster` module `(row, module_dir)` pairs and locked RL clusters."""
    routing_rows = pq.read_table(routing_parquet_path.resolve()).to_pylist()
    rl_exclusive_clusters = extract_rl_exclusive_clusters(routing_rows)

    meta = json.loads(read_text_bom_safe(stage2_meta_path.resolve()))
    cand_dir_map = meta.get("cand_dir_map") or {}
    dirty_paths_by_cid = {
        str(k): set(str(p) for p in v)
        for k, v in (meta.get("dirty_paths_by_cid") or {}).items()
    }

    candidates: list[tuple[dict[str, Any], Path]] = []
    for row in routing_rows:
        if str(row.get("assigned_cluster") or "") != "cpt_cluster":
            continue
        raw_stages = row.get("allowed_stages") or ()
        if hasattr(raw_stages, "tolist") and not isinstance(raw_stages, (str, bytes, Mapping)):
            stages = [str(s) for s in raw_stages.tolist()]
        else:
            stages = [str(s) for s in raw_stages] if not isinstance(raw_stages, (str, bytes)) else []
        if "sft" not in stages or "rl" in stages:
            continue
        if str(row.get("license_status") or "") != "permissive":
            continue
        if str(row.get("stage_lock") or "") in ("cpt_only", "docs_cc_by_sa"):
            continue
        cid = str(row.get("candidate_id") or "")
        info = cand_dir_map.get(cid)
        if not isinstance(info, Mapping) or info.get("kind") != "module":
            continue
        mod_dir = Path(str(info.get("dir") or ""))
        if not mod_dir.is_dir():
            continue
        candidates.append((dict(row), mod_dir))

    assert_no_rl_exclusive_cluster_overlap(candidates, rl_exclusive_clusters)
    return candidates, rl_exclusive_clusters, dirty_paths_by_cid


def _extract_short_fn_name(symbol_name: str) -> str:
    cleaned = re.sub(r"^\s*\[[^\]]*\]\s*", "", symbol_name.strip())
    if "::" in cleaned:
        cleaned = cleaned.split("::", 1)[1]
    return re.sub(r"\[[^\]]*\]", "", cleaned).strip()


def _code_declares_target_fn(code: str, short_name: str) -> bool:
    if not short_name:
        return True
    scrubbed = _strip_comments_and_strings_keep_layout(code)
    pat = re.compile(
        rf"(?m)^[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?(?:priv[ \t]+)?(?:async[ \t]+)?"
        rf"fn(?:[ \t]*\[[^\n\]]+\])?[ \t]+(?:[A-Z][A-Za-z0-9_]*(?:\[[^\]]*\])?[ \t]*::[ \t]*)?"
        rf"{re.escape(short_name)}\b"
    )
    return bool(pat.search(scrubbed))


def extract_target_tasks_from_module(
    routed_row: Mapping[str, Any],
    module_dir: Path,
    *,
    dirty_rels: set[str] | None = None,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    max_files_per_module: int = 8,
    max_targets_per_module: int = 6,
    max_mbti_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
) -> list[MultiturnTargetTask]:
    """Extract clean, parameter-preserving target functions from a `cpt_cluster` module."""
    provenance = validate_sft_routing_gate(routed_row)
    if decontam_index is not None:
        if decontam_index.check_metadata_blocklist(module_name=provenance["source_repo"]):
            return []

    dirty = dirty_rels or set()
    mod_root = module_dir.resolve()
    dir_to_mbti: dict[str, str] = {}
    mbt_inputs: list[tuple[str, str]] = []
    has_pkg_tests = False

    for fp in sorted(iter_project_files(mod_root, suffixes=(".mbt", ".mbti"))):
        try:
            rel = fp.resolve().relative_to(mod_root).as_posix()
        except Exception:
            continue
        if rel in dirty:
            continue
        low = rel.lower()
        try:
            txt = read_text_bom_safe(fp)
        except Exception:
            continue
        if low.endswith(".mbti"):
            pkg_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
            dir_to_mbti[pkg_dir] = _normalize_lf(txt)
        elif low.endswith(("_test.mbt", "_wbtest.mbt")):
            if not has_cfg_attribute(txt):
                has_pkg_tests = True
        elif low.endswith(".mbt") and not _is_test_or_deprecated_path(rel):
            if has_cfg_attribute(txt):
                continue
            if decontam_index is not None and decontam_index.audit_code_text(txt, rel_path=rel):
                continue
            mbt_inputs.append((rel, _normalize_lf(txt)))
            if len(mbt_inputs) >= max_files_per_module:
                break

    if not mbt_inputs:
        return []

    analyses = _batch_analyze_sources(mbt_inputs, bridge=bridge)
    pkg_file_entries: list[tuple[str, bytes, list[dict[str, Any]]]] = [
        (rel_p, src_t.encode("utf-8"), list(ana.get("symbols") or []))
        for (rel_p, src_t), ana in zip(mbt_inputs, analyses)
        if not ana.get("has_parse_error")
    ]
    targets: list[MultiturnTargetTask] = []

    for (rel_path, src_text), ana in zip(mbt_inputs, analyses):
        if ana.get("has_parse_error"):
            continue
        src_bytes = src_text.encode("utf-8")
        symbols = list(ana.get("symbols") or [])
        pkg_dir = rel_path.rsplit("/", 1)[0] if "/" in rel_path else ""
        pkg_mbti = dir_to_mbti.get(pkg_dir, "")

        for sym in symbols:
            if len(targets) >= max_targets_per_module:
                return targets
            kind = str(sym.get("kind") or "")
            if kind not in ("fn", "method"):
                continue
            if sym.get("is_deprecated", False):
                continue
            sym_name = str(sym.get("name") or "").strip()
            if sym_name in ("", "init", "main"):
                continue

            bs = int(sym.get("body_start_byte", -1))
            be = int(sym.get("body_end_byte", -1))
            ds = int(sym.get("decl_start_byte", -1))
            de = int(sym.get("decl_end_byte", -1))
            if bs < 0 or be <= bs or ds < 0 or de <= ds or de > len(src_bytes):
                continue

            raw_sig = _normalize_lf(str(sym.get("signature") or "")).strip()
            raw_decl = _normalize_lf(src_bytes[ds:de].decode("utf-8", errors="replace")).strip()
            if not raw_sig or not raw_decl:
                continue
            if has_cfg_attribute(raw_decl) or has_cfg_attribute(raw_sig):
                continue

            is_pub = bool(sym.get("is_pub", False))
            target_sig = raw_sig if is_pub else _promote_private_fn_header(raw_sig)
            if not signature_preserves_parameter_names(target_sig):
                continue

            sig_scan = scan_sft_antipatterns(
                f'{target_sig} {{\n  abort("stub")\n}}\n',
                filename=rel_path,
                bridge=bridge,
                allow_abort=True,
                check_internal_exposure=True,
            )
            if (
                sig_scan.has_double_option_antipattern
                or sig_scan.has_legacy_bang_call
                or sig_scan.has_internal_type_exposure
            ):
                continue

            context_code = _collect_package_context_declarations(
                pkg_file_entries,
                rel_path,
                src_bytes,
                symbols,
                sym,
                raw_decl,
            )
            if context_code:
                context_code = _upgrade_context_types_to_pub_all(context_code)
                ctx_scan = scan_sft_antipatterns(
                    context_code,
                    filename="context.mbt",
                    bridge=bridge,
                    allow_tests=False,
                    allow_abort=False,
                )
                if not ctx_scan.passed:
                    continue

            docstring = str(sym.get("docstring") or "").strip()
            spec_text = _synthesize_structured_spec(
                name=sym_name,
                signature=target_sig,
                docstring=docstring,
            )

            sections: list[str] = [f"### Specification\n{spec_text}"]
            if context_code.strip():
                sections.append(
                    f"### Context Declarations\n```moonbit\n{context_code.strip()}\n```"
                )
            if pkg_mbti.strip():
                trimmed_mbti = trim_mbti_to_referenced_symbols(
                    pkg_mbti,
                    sym_name,
                    target_signature=target_sig,
                    reference_code=f"{context_code}\n{raw_decl}",
                    max_tokens=max_mbti_tokens,
                )
                if not trimmed_mbti.strip():
                    pruned = prune_mbti_for_target(pkg_mbti, sym_name, target_signature=target_sig)
                    if pruned.strip() and estimate_sft_messages_tokens(
                        [{"role": "user", "content": pruned}]
                    ) <= max_mbti_tokens:
                        trimmed_mbti = pruned
                if trimmed_mbti.strip():
                    sections.append(
                        f"### Package Interface (.mbti)\n```mbti\n{trimmed_mbti.strip()}\n```"
                    )
            sections.append(f"### Target Signature\n```moonbit\n{target_sig}\n```")

            user_turn1 = "\n\n".join(sections)
            prompt_mbt_blocks = extract_moonbit_code_blocks(user_turn1)
            if any(
                has_legacy_bang_call(blk)
                or has_double_option_antipattern(blk)
                or has_cfg_attribute(blk)
                for blk in prompt_mbt_blocks
            ):
                continue

            # Leave ample token room for multi-turn assistant + diagnostics + final repair
            if estimate_sft_messages_tokens(
                [
                    {"role": "system", "content": SYSTEM_PROMPT_COMPILER_REPAIR},
                    {"role": "user", "content": user_turn1},
                ]
            ) > max_sft_tokens // 2:
                continue

            targets.append(
                MultiturnTargetTask(
                    provenance=provenance,
                    module_dir=mod_root,
                    rel_path=rel_path,
                    symbol_name=sym_name,
                    short_name=_extract_short_fn_name(sym_name),
                    target_signature=target_sig,
                    context_code=context_code,
                    user_turn1_content=user_turn1,
                    original_file_text=src_text,
                    decl_start_byte=ds,
                    decl_end_byte=de,
                    original_is_pub=is_pub,
                    has_package_tests=has_pkg_tests,
                )
            )

    return targets


def _demote_pub_fn_to_private(code: str) -> str:
    return re.sub(
        r"^(\s*)pub(?:\([^)]*\))?\s+((?:async\s+)?fn\b)",
        r"\1\2",
        code,
        count=1,
        flags=re.MULTILINE,
    )


def verify_repaired_fn_in_isolated_package(
    target: MultiturnTargetTask,
    repaired_code: str,
    *,
    module_runner: ModuleWorkspaceRunner,
) -> bool:
    """Layer B verification: copy original module into an isolated temp directory,
    splice `repaired_code` into `target.rel_path` (keeping all `*_test.mbt`/`*_wbtest.mbt`
    strictly read-only/unmodified), and execute `ModuleWorkspaceRunner.test_module(...)`.
    """
    if not target.has_package_tests or not target.module_dir.is_dir():
        return False

    orig_bytes = target.original_file_text.encode("utf-8")
    if (
        target.decl_start_byte < 0
        or target.decl_end_byte <= target.decl_start_byte
        or target.decl_end_byte > len(orig_bytes)
    ):
        return False

    candidates_to_try = [repaired_code.strip()]
    if not target.original_is_pub:
        demoted = _demote_pub_fn_to_private(repaired_code.strip())
        if demoted != repaired_code.strip():
            candidates_to_try.append(demoted)

    for replacement in candidates_to_try:
        spliced_bytes = (
            orig_bytes[: target.decl_start_byte]
            + replacement.encode("utf-8")
            + orig_bytes[target.decl_end_byte :]
        )
        spliced_text = _normalize_lf(spliced_bytes.decode("utf-8", errors="replace"))
        with tempfile.TemporaryDirectory(prefix="mbcorpus_mt_pkgtest_") as tmp_dir:
            copy_dir = Path(tmp_dir) / "mod"
            shutil.copytree(
                target.module_dir,
                copy_dir,
                ignore=shutil.ignore_patterns("_build", "target", ".git"),
                dirs_exist_ok=True,
            )
            dest_fp = (copy_dir / target.rel_path).resolve()
            try:
                dest_fp.relative_to(copy_dir.resolve())
            except ValueError:
                return False
            write_text_lf_nobom(dest_fp, spliced_text)
            res = module_runner.test_module(copy_dir)
            if (
                res.passed
                and not res.quarantined
                and res.total_tests >= 1
                and res.failed_tests == 0
            ):
                return True
    return False


def _primary_error_code(diags: Sequence[CompilerDiagnostic]) -> str:
    for d in diags:
        if d.level.lower() == "error" and d.error_code is not None:
            return f"E{int(d.error_code):04d}"
    for d in diags:
        if d.error_code is not None:
            return f"E{int(d.error_code):04d}"
    return "E_UNKNOWN"


def _call_model_turn(
    client: EvalModelClient,
    messages: Sequence[Mapping[str, str]],
    *,
    use_chat_template: bool,
    max_new_tokens: int,
    temperature: float,
    seed: int | None,
) -> str:
    if use_chat_template:
        return client.generate_chat(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
    prompt = render_fallback_chat_prompt(messages, add_generation_prompt=True)
    return client.generate_raw(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        seed=seed,
    )


def generate_multiturn_repair_trajectories(
    candidates: Sequence[tuple[Mapping[str, Any], Path]],
    client: EvalModelClient,
    pool: SnippetSandboxPool,
    *,
    rl_exclusive_clusters: set[str] | None = None,
    dirty_paths_by_cid: Mapping[str, set[str]] | None = None,
    module_runner: ModuleWorkspaceRunner | None = None,
    bridge: MbtCoreBridge | None = None,
    decontam_index: HoldoutDecontamIndex | None = None,
    moonc_version: str | None = None,
    max_turns: int = 3,
    max_records: int = 1500,
    max_new_tokens: int = 1024,
    temperature: float = 0.3,
    use_chat_template: bool = True,
    require_test_verified: bool = False,
    max_e3002_share: float = 0.20,
    max_sft_tokens: int = DEFAULT_MAX_SFT_TOKENS,
    max_mbti_tokens: int = DEFAULT_MAX_MBTI_TOKENS,
    max_files_per_module: int = 8,
    max_targets_per_module: int = 6,
    seed: int = 20261202,
    checkpoint_jsonl: Path | None = None,
    resume: bool = False,
    tier_by_cid: Mapping[str, str] | None = None,
    prioritize_tier1: bool = False,
) -> MultiturnGenerationReport:
    """Run zero-API-cost multi-turn compiler-repair trajectory synthesis with dual-layer verification."""
    if max_turns < 2:
        raise ValueError(f"max_turns must be >= 2 for multi-turn repair, got {max_turns}")
    if not (0.0 <= max_e3002_share <= 1.0):
        raise ValueError(f"max_e3002_share must be in [0.0, 1.0], got {max_e3002_share}")

    rl_clusters = set(rl_exclusive_clusters or ())
    assert_no_rl_exclusive_cluster_overlap(candidates, rl_clusters)

    active_bridge = bridge if bridge is not None else getattr(pool, "bridge", None)
    active_moonc = moonc_version or detect_moonc_version()
    dirty_map = dirty_paths_by_cid or {}

    records: list[SftRecord] = []
    seen_sha: set[str] = set()
    completed_target_keys: set[str] = set()
    error_code_counts: Counter[str] = Counter()
    rejection_counts: Counter[str] = Counter()
    turn_length_counts: Counter[int] = Counter()
    e3002_count = 0
    non_e3002_count = 0
    test_verified_count = 0
    targets_attempted = 0

    if resume and checkpoint_jsonl is not None and checkpoint_jsonl.is_file():
        for row in read_jsonl(checkpoint_jsonl):
            tkey = str(row.get("target_key") or "")
            if tkey:
                completed_target_keys.add(tkey)
            rec_dict = row.get("record")
            if isinstance(rec_dict, Mapping):
                sr = SftRecord(
                    id=str(rec_dict["id"]),
                    repo_cluster_id=str(rec_dict["repo_cluster_id"]),
                    assigned_stage="sft",
                    source_repo=str(rec_dict["source_repo"]),
                    source_version_or_sha=str(rec_dict["source_version_or_sha"]),
                    spdx_license=str(rec_dict["spdx_license"]),
                    moonc_version=str(rec_dict["moonc_version"]),
                    quality_tier=str(rec_dict["quality_tier"]),
                    sha256=str(rec_dict["sha256"]),
                    messages=[
                        {"role": str(m["role"]), "content": str(m["content"])}
                        for m in rec_dict["messages"]
                    ],
                    task_type="compiler_repair",
                    compile_verified=True,
                    test_verified=bool(rec_dict["test_verified"]),
                )
                if sr.repo_cluster_id in rl_clusters:
                    raise ValueError(
                        f"Checkpoint record {sr.id!r} violated rl_exclusive cluster isolation: {sr.repo_cluster_id}"
                    )
                if sr.sha256 not in seen_sha:
                    seen_sha.add(sr.sha256)
                    records.append(sr)
                    turn_length_counts[len(sr.messages)] += 1
                    if sr.test_verified:
                        test_verified_count += 1
                    ec = str(row.get("turn1_error_code") or "E_UNKNOWN")
                    error_code_counts[ec] += 1
                    if ec == "E3002":
                        e3002_count += 1
                    else:
                        non_e3002_count += 1

    # Extract targets across all eligible `cpt_cluster` modules
    all_targets: list[MultiturnTargetTask] = []
    for row, mdir in candidates:
        cid = str(
            row.candidate_id
            if hasattr(row, "candidate_id")
            else row.get("candidate_id") or ""
        )
        all_targets.extend(
            extract_target_tasks_from_module(
                row,
                mdir,
                dirty_rels=dirty_map.get(cid, set()),
                bridge=active_bridge,
                decontam_index=decontam_index,
                max_files_per_module=max_files_per_module,
                max_targets_per_module=max_targets_per_module,
                max_mbti_tokens=max_mbti_tokens,
                max_sft_tokens=max_sft_tokens,
            )
        )

    rng = random.Random(seed)
    if prioritize_tier1:
        tier_map = tier_by_cid or {}
        t1_targets: list[MultiturnTargetTask] = []
        other_targets: list[MultiturnTargetTask] = []
        for t in all_targets:
            tcid = str(t.provenance.get("candidate_id") or "")
            eff_tier = str(tier_map.get(tcid) or t.provenance.get("quality_tier") or "")
            if eff_tier == "tier1_verified":
                t1_targets.append(t)
            else:
                other_targets.append(t)
        rng.shuffle(t1_targets)
        rng.shuffle(other_targets)
        all_targets = [*t1_targets, *other_targets]
    else:
        rng.shuffle(all_targets)

    max_e3002_budget = (
        int(max_records * max_e3002_share)
        if max_e3002_share < 1.0
        else max_records
    )

    def _append_ckpt(payload: dict[str, Any]) -> None:
        if checkpoint_jsonl is None:
            return
        checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_jsonl.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    for t_idx, target in enumerate(all_targets):
        if len(records) >= max_records:
            break
        tkey = f"{target.provenance['candidate_id']}:{target.rel_path}:{target.symbol_name}"
        if tkey in completed_target_keys:
            continue
        targets_attempted += 1

        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT_COMPILER_REPAIR},
            {"role": "user", "content": target.user_turn1_content},
        ]

        # Turn 1: elicit real model attempt and verify genuine compile failure via zero-leak `check_impl_only`
        try:
            raw_t1 = _call_model_turn(
                client,
                messages,
                use_chat_template=use_chat_template,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                seed=seed + t_idx * 10,
            )
        except Exception as exc:
            rejection_counts[f"http_error_turn1:{type(exc).__name__}"] += 1
            continue

        code_t1 = _strip_markdown_code_fences(raw_t1, target_fn_name=target.short_name).strip()
        if not code_t1:
            rejection_counts["empty_turn1_code"] += 1
            _append_ckpt({"target_key": tkey, "status": "empty_turn1_code"})
            continue
        if has_cfg_attribute(code_t1):
            rejection_counts["forbidden_cfg_turn1"] += 1
            _append_ckpt({"target_key": tkey, "status": "forbidden_cfg_turn1"})
            continue

        chk1: ImplCheckResult = pool.check_impl_only(
            code_t1,
            context_code=target.context_code,
            deny_warn=False,
        )
        err_diags_t1 = [d for d in chk1.diagnostics if d.level.lower() == "error"]
        if chk1.passed or not err_diags_t1:
            rejection_counts["turn1_already_compiled"] += 1
            _append_ckpt({"target_key": tkey, "status": "turn1_already_compiled"})
            continue

        turn1_err_code = _primary_error_code(err_diags_t1)
        if turn1_err_code == "E3002" and max_e3002_share < 1.0:
            ratio_limit = (
                0
                if max_e3002_share <= 0.0
                else int(
                    (max_e3002_share / (1.0 - max_e3002_share)) * non_e3002_count + 1e-12
                )
            )
            if e3002_count >= max_e3002_budget or (e3002_count + 1) > ratio_limit:
                rejection_counts["e3002_cap_reached"] += 1
                _append_ckpt({"target_key": tkey, "status": "e3002_cap_reached"})
                continue

        diag_text_t1 = _format_zero_leak_diagnostics(err_diags_t1, chk1)
        _assert_zero_leak_diagnostics(diag_text_t1)

        messages.append({"role": "assistant", "content": f"```moonbit\n{code_t1}\n```"})
        messages.append({"role": "user", "content": build_repair_user_message(diag_text_t1)})

        # Turn 2 .. max_turns: iterative compiler-guided repair
        repaired_final: str | None = None
        for turn_num in range(2, max_turns + 1):
            try:
                raw_tk = _call_model_turn(
                    client,
                    messages,
                    use_chat_template=use_chat_template,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    seed=seed + t_idx * 10 + turn_num,
                )
            except Exception as exc:
                rejection_counts[f"http_error_turn{turn_num}:{type(exc).__name__}"] += 1
                break

            code_tk = _strip_markdown_code_fences(raw_tk, target_fn_name=target.short_name).strip()
            if not code_tk:
                rejection_counts[f"empty_turn{turn_num}_code"] += 1
                break
            if has_cfg_attribute(code_tk):
                rejection_counts[f"forbidden_cfg_turn{turn_num}"] += 1
                break

            # Layer A standalone check (`messages[-1] + Context Declarations` -> `check_impl_only(..., deny_warn=True)`)
            chk_strict: ImplCheckResult = pool.check_impl_only(
                code_tk,
                context_code=target.context_code,
                deny_warn=True,
            )
            if chk_strict.passed:
                formatted_final = _format_with_pool_safe(pool, code_tk).strip()
                chk_fmt = pool.check_impl_only(
                    formatted_final,
                    context_code=target.context_code,
                    deny_warn=True,
                )
                if chk_fmt.passed:
                    repaired_final = formatted_final
                    break

            if turn_num < max_turns:
                # Feed zero-leak diagnostics to next turn (prefer error diagnostics, else strict warning diagnostics)
                chk_err = pool.check_impl_only(
                    code_tk,
                    context_code=target.context_code,
                    deny_warn=False,
                )
                next_diags = [d for d in chk_err.diagnostics if d.level.lower() == "error"]
                if not next_diags:
                    next_diags = list(chk_strict.diagnostics)
                diag_text_tk = _format_zero_leak_diagnostics(next_diags, chk_strict)
                _assert_zero_leak_diagnostics(diag_text_tk)
                messages.append({"role": "assistant", "content": f"```moonbit\n{code_tk}\n```"})
                messages.append({"role": "user", "content": build_repair_user_message(diag_text_tk)})

        if repaired_final is None:
            rejection_counts["repair_failed_standalone_deny_warn"] += 1
            _append_ckpt({"target_key": tkey, "status": "repair_failed_standalone_deny_warn"})
            continue

        if not _code_declares_target_fn(repaired_final, target.short_name):
            rejection_counts["missing_target_fn_decl"] += 1
            _append_ckpt({"target_key": tkey, "status": "missing_target_fn_decl"})
            continue

        final_scan = scan_sft_antipatterns(
            repaired_final,
            filename="impl.mbt",
            bridge=active_bridge,
            allow_tests=False,
            allow_abort=False,
            check_internal_exposure=True,
        )
        if not final_scan.passed:
            rejection_counts["failed_gate4_final_turn"] += 1
            _append_ckpt({"target_key": tkey, "status": "failed_gate4_final_turn"})
            continue

        # Layer B verification: isolated original-package `moon test` via `ModuleWorkspaceRunner`
        pkg_test_ok = False
        if target.has_package_tests and module_runner is not None:
            pkg_test_ok = verify_repaired_fn_in_isolated_package(
                target,
                repaired_final,
                module_runner=module_runner,
            )

        if require_test_verified and not pkg_test_ok:
            rejection_counts["failed_package_moon_test"] += 1
            _append_ckpt({"target_key": tkey, "status": "failed_package_moon_test"})
            continue

        messages.append({"role": "assistant", "content": f"```moonbit\n{repaired_final}\n```"})
        if len(messages) < 5:
            rejection_counts["too_few_turns"] += 1
            continue

        if estimate_sft_messages_tokens(messages) > max_sft_tokens:
            rejection_counts["over_max_sft_tokens"] += 1
            _append_ckpt({"target_key": tkey, "status": "over_max_sft_tokens"})
            continue

        rec = _make_sft_record(
            task_type="compiler_repair",
            provenance=target.provenance,
            moonc_version=active_moonc,
            messages=messages,
            compile_verified=True,
            test_verified=pkg_test_ok,
            id_salt=f"multiturn:{target.rel_path}:{target.symbol_name}:{turn1_err_code}",
        )
        rec_dict = rec.to_dict()

        # Full-turn HoldoutDecontamIndex screening across ALL user + assistant turns
        if decontam_index is not None:
            decontam_hit = False
            for view_idx, view in enumerate(_collect_decontam_views_sft(rec_dict)):
                if decontam_index.audit_code_text(view, rel_path=f"mt_{view_idx}.mbt"):
                    decontam_hit = True
                    break
            if decontam_hit:
                rejection_counts["holdout_decontam_hit"] += 1
                _append_ckpt({"target_key": tkey, "status": "holdout_decontam_hit"})
                continue

        # Layer 4 QA audit before admission
        l4_issues = _audit_sft_record_layer4(rec_dict)
        if any(l4_issues.values()):
            rejection_counts["failed_layer4_audit"] += 1
            _append_ckpt({"target_key": tkey, "status": "failed_layer4_audit"})
            continue

        if rec.sha256 in seen_sha:
            rejection_counts["duplicate_sha256"] += 1
            continue

        seen_sha.add(rec.sha256)
        records.append(rec)
        error_code_counts[turn1_err_code] += 1
        turn_length_counts[len(rec.messages)] += 1
        if turn1_err_code == "E3002":
            e3002_count += 1
        else:
            non_e3002_count += 1
        if rec.test_verified:
            test_verified_count += 1

        _append_ckpt(
            {
                "target_key": tkey,
                "status": "admitted",
                "turn1_error_code": turn1_err_code,
                "record": rec_dict,
            }
        )

    total_admitted = len(records)
    non_e3002_share = (non_e3002_count / total_admitted) if total_admitted else 0.0
    return MultiturnGenerationReport(
        records=records,
        targets_attempted=targets_attempted,
        admitted_count=total_admitted,
        test_verified_count=test_verified_count,
        e3002_count=e3002_count,
        non_e3002_count=non_e3002_count,
        non_e3002_share=non_e3002_share,
        error_code_counts=dict(error_code_counts),
        rejection_counts=dict(rejection_counts),
        turn_length_counts=dict(turn_length_counts),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Synthesize zero-API-cost multi-turn MoonBit 1.0 compiler-repair SFT trajectories "
            "via an OpenAI-compatible or Ollama HTTP endpoint."
        )
    )
    p.add_argument(
        "--provider",
        choices=("openai", "ollama"),
        default="ollama",
        help="HTTP inference backend (default: ollama).",
    )
    p.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:11434",
        help="Inference endpoint base URL (Ollama or OpenAI-compatible /v1).",
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="Local Apache-2.0 model name served by the endpoint (e.g. moonbit-qwen2.5-coder-7b).",
    )
    p.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Optional API key for OpenAI-compatible endpoints.",
    )
    p.add_argument(
        "--routing-parquet",
        type=Path,
        default=REPO_ROOT / "data" / "full_scale" / "manifests" / "cluster_routing.parquet",
        help="Path to Stage 2 cluster_routing.parquet.",
    )
    p.add_argument(
        "--stage2-meta",
        type=Path,
        default=REPO_ROOT / "data" / "full_scale" / "manifests" / "stage2_meta.json",
        help="Path to Stage 2 stage2_meta.json mapping candidate_id -> raw module directory.",
    )
    p.add_argument(
        "--holdout-config",
        type=Path,
        default=get_config_path("holdout_benchmarks.yaml"),
        help="Path to configs/holdout_benchmarks.yaml for HoldoutDecontamIndex screening.",
    )
    p.add_argument(
        "--sources-config",
        type=Path,
        default=get_config_path("sources.yaml"),
        help="Path to configs/sources.yaml for decontam policy.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "full_scale" / "multiturn_sft",
        help="Output directory for resumable checkpoint JSONL, Parquet, and summary JSON.",
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=3,
        help="Maximum conversation turns per candidate (default: 3).",
    )
    p.add_argument(
        "--max-records",
        type=int,
        default=1500,
        help="Target maximum admitted multi-turn SFT records (default: 1500).",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Max tokens generated per assistant turn (default: 1024).",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.3,
        help="Sampling temperature (default: 0.3).",
    )
    p.add_argument(
        "--use-chat-template",
        choices=("true", "false"),
        default="true",
        help="Use chat endpoint (`/v1/chat/completions` / `/api/chat`) vs raw completion endpoint.",
    )
    p.add_argument(
        "--require-test-verified",
        action="store_true",
        help="Admit only trajectories that also pass isolated original-package `moon test`.",
    )
    p.add_argument(
        "--max-e3002-share",
        type=float,
        default=0.20,
        help="Maximum share of Turn-1 `[E3002]` trajectories admitted (default: 0.20 -> >= 80%% non-E3002).",
    )
    p.add_argument(
        "--max-sft-tokens",
        type=int,
        default=DEFAULT_MAX_SFT_TOKENS,
        help="Hard per-sample estimated token cap across all turns (default: 4096).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20261202,
        help="Deterministic shuffle and sampling seed.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoint JSONL in --output-dir.",
    )
    p.add_argument(
        "--mooncakes-cache-dir",
        type=Path,
        default=None,
        help="Optional audited read-only .mooncakes/ dependency cache mounted during Layer B isolated package tests.",
    )
    p.add_argument(
        "--allowed-external-deps",
        type=str,
        default=None,
        help="Optional JSON allowlist path or comma-separated external module allowlist for read-only .mooncakes/ mounting.",
    )
    p.add_argument(
        "--stage3-checkpoint",
        type=Path,
        default=None,
        help="Optional Stage 3 stage3_cpt.jsonl checkpoint path to resolve accepted status and quality_tier.",
    )
    p.add_argument(
        "--only-stage3-accepted",
        action="store_true",
        help="When --stage3-checkpoint is provided, restrict candidates to modules accepted in Stage 3 CPT.",
    )
    p.add_argument(
        "--prioritize-tier1",
        action="store_true",
        help="Shuffle tier1_verified module targets ahead of tier2_migrated targets.",
    )
    p.add_argument(
        "--max-files-per-module",
        type=int,
        default=8,
        help="Max non-test .mbt files inspected per module (default: 8).",
    )
    p.add_argument(
        "--max-targets-per-module",
        type=int,
        default=6,
        help="Max target functions extracted per module (default: 6).",
    )
    p.add_argument(
        "--verify-final",
        action="store_true",
        help="Run Stage 6 `verify_sft_records` on all admitted trajectories before exiting.",
    )
    return p


def _load_stage3_tier_map(
    stage3_checkpoint: Path | None,
) -> tuple[dict[str, str], set[str]]:
    """Return `(tier_by_cid, accepted_cids)` parsed from `stage3_cpt.jsonl`."""
    tier_by_cid: dict[str, str] = {}
    accepted_cids: set[str] = set()
    if stage3_checkpoint is None or not stage3_checkpoint.is_file():
        return tier_by_cid, accepted_cids
    for row in read_jsonl(stage3_checkpoint.resolve()):
        cid = str(row.get("candidate_id") or "").strip()
        if not cid:
            continue
        tier = str(row.get("quality_tier") or "").strip()
        if tier:
            tier_by_cid[cid] = tier
        if row.get("accepted"):
            accepted_cids.add(cid)
        else:
            accepted_cids.discard(cid)
    return tier_by_cid, accepted_cids


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "multiturn_repair_checkpoint.jsonl"
    parquet_path = out_dir / "sft_multiturn_repair.parquet"
    summary_path = out_dir / "multiturn_repair_summary.json"

    candidates, rl_exclusive_clusters, dirty_map = _load_cpt_cluster_candidates(
        args.routing_parquet,
        args.stage2_meta,
    )
    tier_by_cid, accepted_cids = _load_stage3_tier_map(args.stage3_checkpoint)
    if args.only_stage3_accepted and args.stage3_checkpoint is not None:
        candidates = [
            (row, mdir)
            for row, mdir in candidates
            if str(row.get("candidate_id") or "") in accepted_cids
        ]

    mc_cache_dir = Path(args.mooncakes_cache_dir).resolve() if args.mooncakes_cache_dir else None
    allowed_ext_deps = parse_allowed_external_deps_arg(args.allowed_external_deps)

    client: EvalModelClient
    if args.provider == "ollama":
        client = OllamaEvalClient(model=args.model, base_url=args.base_url)
    else:
        client = OpenAICompatibleEvalClient(
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
        )

    bridge = MbtCoreBridge(repo_root=REPO_ROOT)
    runner = ModuleWorkspaceRunner(
        bridge=bridge,
        timeout_sec=30.0,
        mooncakes_cache_dir=mc_cache_dir,
        allowed_external_deps=allowed_ext_deps,
    )
    holdout_tasks = download_and_load_hf_benchmarks(args.holdout_config)
    decontam_policy = load_decontam_policy(args.holdout_config, args.sources_config)
    decontam_idx = HoldoutDecontamIndex.build(
        holdout_tasks,
        policy=decontam_policy,
        run_moon_fmt=False,
    )

    try:
        with tempfile.TemporaryDirectory(prefix="mbcorpus_mt_pool_") as tmp_pool:
            pool = SnippetSandboxPool(
                pool_dir=Path(tmp_pool),
                bridge=bridge,
                pool_size=1,
                test_timeout_sec=15.0,
                mooncakes_cache_dir=mc_cache_dir,
                allowed_external_deps=allowed_ext_deps,
            )
            gen_report = generate_multiturn_repair_trajectories(
                candidates,
                client,
                pool,
                rl_exclusive_clusters=rl_exclusive_clusters,
                dirty_paths_by_cid=dirty_map,
                module_runner=runner,
                bridge=bridge,
                decontam_index=decontam_idx,
                max_turns=int(args.max_turns),
                max_records=int(args.max_records),
                max_new_tokens=int(args.max_new_tokens),
                temperature=float(args.temperature),
                use_chat_template=(args.use_chat_template == "true"),
                require_test_verified=bool(args.require_test_verified),
                max_e3002_share=float(args.max_e3002_share),
                max_sft_tokens=int(args.max_sft_tokens),
                max_files_per_module=int(args.max_files_per_module),
                max_targets_per_module=int(args.max_targets_per_module),
                seed=int(args.seed),
                checkpoint_jsonl=ckpt_path,
                resume=bool(args.resume),
                tier_by_cid=tier_by_cid,
                prioritize_tier1=bool(args.prioritize_tier1),
            )
            if args.verify_final and gen_report.records:
                verify_sft_records(gen_report.records, pool)
    finally:
        client.close()

    write_sft_parquet(gen_report.records, parquet_path)
    write_text_lf_nobom(
        summary_path,
        json.dumps(gen_report.to_summary_dict(), ensure_ascii=False, indent=2) + "\n",
    )
    print(
        f"[generate_multiturn_repair_sft] admitted={gen_report.admitted_count} "
        f"test_verified={gen_report.test_verified_count} "
        f"non_e3002_share={gen_report.non_e3002_share:.2%} "
        f"parquet={parquet_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
