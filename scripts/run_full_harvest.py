"""Reproducible, checkpoint-resumable full-scale MoonBit 1.0 corpus harvest (Stages 1-6).

Orchestrates:
  - Stage 1A: Official permissive repos + `moonbit-docs` full clone (`configs/sources.yaml`)
  - Stage 1B: Full `mooncakes.io` registry sync (or `--max-mooncakes` subset) + dependency closure
  - Stage 1C: Official org (`moonbitlang`, `moonbit-community`) & GitHub community MoonBit discovery
              with automatic `SWE-AGI` holdout blocklist & URL deduplication
  - Stage 1D: Physical `LICENSE` gate + dependency license propagation + `moonbit-docs` temporal audit
  - Stage 2:  Locked holdout decontamination (`HumanEval`/`MBPP`/`McEval-Hard`/`SWE-AGI`) & cluster routing
  - Stage 3:  Multi-threaded, JSONL-checkpointed CPT compilation/migration, dedup & 8% cluster cap
  - Stage 4:  Multi-threaded, JSONL-checkpointed zero-warning SFT extraction (`docstring_to_code` + `compiler_repair`)
  - Stage 5:  Multi-threaded, JSONL-checkpointed zero-privilege Wasm RLVR extraction + seam verification
  - Stage 6:  Strict 5-Layer QA audit, local Hugging Face Parquet staging/verification, and optional upload
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, NamedTuple
import zipfile

# Cap OpenBLAS/OMP/Polars thread arenas BEFORE importing numpy/scipy/pyarrow/polars so
# spawned ProcessPoolExecutor workers commit ~135 MB instead of ~1.15 GB each on Windows.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mbcorpus.builders.cpt_builder import (  # noqa: E402
    DEFAULT_CPT_CHECK_TIMEOUT_SEC,
    CptCorpusBuilder,
    CptCorpusRecord,
    load_cpt_builder_config,
)
from mbcorpus.builders.rl_builder import (  # noqa: E402
    RLVR_BUGFIX_DATA_SOURCE,
    RlvrTaskRecord,
    build_rlvr_tasks_for_candidate,
    write_rlvr_parquet,
)
from mbcorpus.builders.sft_builder import (  # noqa: E402
    DEFAULT_MAX_MBTI_TOKENS,
    DEFAULT_MAX_SFT_TOKENS,
    DEFAULT_MECHANICAL_GETTER_MAX_LINES,
    DEFAULT_MECHANICAL_GETTER_MAX_RATIO,
    SftRecord,
    build_code_to_test_pairs,
    build_compiler_repair_pairs,
    build_config_migration_pairs,
    build_docstring_to_code_pairs,
    build_mbti_to_impl_pairs,
    build_semantic_bugfix_pairs,
    downsample_mechanical_getters,
    has_cfg_attribute,
    verify_sft_records,
    write_sft_parquet,
)
from mbcorpus.export.eval_harness import (  # noqa: E402
    download_and_load_hf_benchmarks,
    extract_swe_agi_blocklist,
)
from mbcorpus.export.hf_exporter import (  # noqa: E402
    HfStagingConfig,
    publish_to_huggingface,
    stage_huggingface_dataset,
    verify_local_hf_staging,
)
from mbcorpus.ingest.docs_builder import (  # noqa: E402
    build_moonbit_docs_corpus,
    extract_apache2_code_examples,
    extract_moonbit_fences,
    extract_permissive_repo_prose_docs,
    materialize_apache2_examples_workspace,
)
from mbcorpus.ingest.github_repos import (  # noqa: E402
    OfficialRepoSpec,
    SyncedRepoRecord,
    _has_shallow_marker,
    _repo_local_subdir_name,
    discover_community_github_repos_deep,
    discover_org_permissive_repos,
    get_head_sha,
    load_official_repo_specs,
    normalize_github_url,
    verify_not_shallow,
)
from mbcorpus.ingest.mooncakes import (  # noqa: E402
    fetch_api_modules,
    parse_index_tree,
    select_version_candidates,
    sync_mooncakes_registry,
)
from mbcorpus.io_utils import (  # noqa: E402
    force_rmtree,
    iter_project_files,
    read_text_bom_safe,
    write_jsonl,
    write_text_lf_nobom,
)
from mbcorpus.mbt_bridge import MbtCoreBridge  # noqa: E402
from mbcorpus.quality.audit_report import (  # noqa: E402
    QualityAuditConfig,
    _audit_sft_record_layer4,
    _parse_cpt_module_pack_segments,
    build_quality_report,
    write_quality_report,
    write_spot_check_markdown,
)
from mbcorpus.quality.decontaminate import (  # noqa: E402
    CandidateFileInput,
    CandidatePackageInput,
    HoldoutDecontamIndex,
    load_decontam_policy,
)
from mbcorpus.quality.heuristics import is_deprecated_mbt_filename  # noqa: E402
from mbcorpus.quality.license_gate import (  # noqa: E402
    ModuleLicenseAudit,
    audit_module_directory,
    propagate_dependency_licenses,
    write_license_audit_report,
)
from mbcorpus.quality.split_router import (  # noqa: E402
    RoutableCandidate,
    SplitRouterConfig,
    load_split_router_config,
    precompute_routing_features,
    route_candidates,
    verify_cluster_isolation,
)
from mbcorpus.rl_verifier.reward_server import (  # noqa: E402
    RewardVerifierConfig,
    RlvrRewardVerifier,
    compute_score,
)
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator  # noqa: E402
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner  # noqa: E402
from mbcorpus.toolchain.mooncakes_deps import (  # noqa: E402
    build_offline_dep_store_index,
    parse_allowed_external_deps_arg,
)
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool  # noqa: E402
from mbcorpus.toolchain.win_job import run_bounded_subprocess  # noqa: E402


# ---------------------------------------------------------------------------
# Checkpoint JSON Serialization Helpers (Lossless Roundtrip)
# ---------------------------------------------------------------------------


def serialize_cpt_record(rec: CptCorpusRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "repo_cluster_id": rec.repo_cluster_id,
        "assigned_stage": rec.assigned_stage,
        "source_repo": rec.source_repo,
        "source_version_or_sha": rec.source_version_or_sha,
        "spdx_license": rec.spdx_license,
        "moonc_version": rec.moonc_version,
        "quality_tier": rec.quality_tier,
        "sha256": rec.sha256,
        "text": rec.text,
        "doc_type": rec.doc_type,
        "fim_spans": list(rec.fim_spans),
        "token_count": int(rec.token_count),
        "packed_units": [[k, v] for k, v in rec.packed_units],
    }


def deserialize_cpt_record(data: Mapping[str, Any]) -> CptCorpusRecord:
    return CptCorpusRecord(
        id=str(data["id"]),
        repo_cluster_id=str(data["repo_cluster_id"]),
        assigned_stage=str(data["assigned_stage"]),
        source_repo=str(data["source_repo"]),
        source_version_or_sha=str(data["source_version_or_sha"]),
        spdx_license=str(data["spdx_license"]),
        moonc_version=str(data["moonc_version"]),
        quality_tier=data["quality_tier"],
        sha256=str(data["sha256"]),
        text=str(data["text"]),
        doc_type=data["doc_type"],
        fim_spans=tuple(dict(s) for s in (data.get("fim_spans") or ())),
        token_count=int(data["token_count"]),
        packed_units=tuple((str(pair[0]), str(pair[1])) for pair in (data.get("packed_units") or ())),
    )


def serialize_sft_record(rec: SftRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "repo_cluster_id": rec.repo_cluster_id,
        "assigned_stage": rec.assigned_stage,
        "source_repo": rec.source_repo,
        "source_version_or_sha": rec.source_version_or_sha,
        "spdx_license": rec.spdx_license,
        "moonc_version": rec.moonc_version,
        "quality_tier": rec.quality_tier,
        "sha256": rec.sha256,
        "messages": [dict(m) for m in rec.messages],
        "task_type": rec.task_type,
        "compile_verified": bool(rec.compile_verified),
        "test_verified": bool(rec.test_verified),
    }


def deserialize_sft_record(data: Mapping[str, Any]) -> SftRecord:
    return SftRecord(
        id=str(data["id"]),
        repo_cluster_id=str(data["repo_cluster_id"]),
        assigned_stage="sft",
        source_repo=str(data["source_repo"]),
        source_version_or_sha=str(data["source_version_or_sha"]),
        spdx_license=str(data["spdx_license"]),
        moonc_version=str(data["moonc_version"]),
        quality_tier=str(data["quality_tier"]),
        sha256=str(data["sha256"]),
        messages=[{"role": str(m["role"]), "content": str(m["content"])} for m in data["messages"]],
        task_type=data["task_type"],
        compile_verified=bool(data["compile_verified"]),
        test_verified=bool(data["test_verified"]),
    )


def serialize_rlvr_record(rec: RlvrTaskRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "repo_cluster_id": rec.repo_cluster_id,
        "assigned_stage": rec.assigned_stage,
        "source_repo": rec.source_repo,
        "source_version_or_sha": rec.source_version_or_sha,
        "spdx_license": rec.spdx_license,
        "moonc_version": rec.moonc_version,
        "quality_tier": rec.quality_tier,
        "sha256": rec.sha256,
        "data_source": rec.data_source,
        "rl_subsplit": rec.rl_subsplit,
        "prompt": [dict(m) for m in rec.prompt],
        "reward_model": dict(rec.reward_model),
        "scaffold_files": dict(rec.scaffold_files),
        "target_file": rec.target_file,
        "public_tests": rec.public_tests,
        "hidden_tests": rec.hidden_tests,
        "expected_test_count": int(rec.expected_test_count),
        "reference_solution": rec.reference_solution,
    }


def deserialize_rlvr_record(data: Mapping[str, Any]) -> RlvrTaskRecord:
    return RlvrTaskRecord(
        id=str(data["id"]),
        repo_cluster_id=str(data["repo_cluster_id"]),
        assigned_stage="rl",
        source_repo=str(data["source_repo"]),
        source_version_or_sha=str(data["source_version_or_sha"]),
        spdx_license=str(data["spdx_license"]),
        moonc_version=str(data["moonc_version"]),
        quality_tier=str(data["quality_tier"]),
        sha256=str(data["sha256"]),
        data_source=str(data["data_source"]),
        rl_subsplit=data["rl_subsplit"],
        prompt=[{"role": str(m["role"]), "content": str(m["content"])} for m in data["prompt"]],
        reward_model=dict(data["reward_model"]),
        scaffold_files={str(k): str(v) for k, v in dict(data["scaffold_files"]).items()},
        target_file=str(data["target_file"]),
        public_tests=str(data["public_tests"]),
        hidden_tests=str(data["hidden_tests"]),
        expected_test_count=int(data["expected_test_count"]),
        reference_solution=str(data["reference_solution"]),
    )


def _load_checkpoint_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        cid = obj.get("candidate_id")
        if isinstance(cid, str) and cid:
            records[cid] = obj
    return records


def _append_checkpoint_jsonl(
    path: Path,
    lock: threading.Lock,
    payload: Mapping[str, Any],
    *,
    max_retries: int = 5,
    retry_base_sec: float = 0.5,
) -> None:
    line = json.dumps(payload, ensure_ascii=True) + "\n"
    with lock:
        last_exc: OSError | None = None
        for attempt in range(max_retries):
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8", newline="\n") as fh:
                    fh.write(line)
                    fh.flush()
                return
            except OSError as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    time.sleep(retry_base_sec * (2**attempt))
        if last_exc is not None:
            raise last_exc


def _filter_cpt_records_for_qa(
    records: list[CptCorpusRecord],
    decontam_idx: HoldoutDecontamIndex,
    *,
    max_single_line_chars: int = 1000,
) -> tuple[list[CptCorpusRecord], dict[str, int]]:
    """Fail-closed pre-finalize sanitation for CPT packs:
      1. Drop any pack whose packed segment or Markdown MoonBit fence has a line > `max_single_line_chars`
         (e.g. auto-generated single-line `.mbti` / `moon.mod` files).
      2. Drop any pack whose concatenated packed text triggers `decontam_idx.audit_code_text`
         (cross-file pack-level holdout decontamination).
    """
    kept: list[CptCorpusRecord] = []
    stats = {"dropped_oversized_line": 0, "dropped_pack_decontam": 0}
    for rec in records:
        text = rec.text
        oversized = False
        if rec.doc_type == "module_pack":
            for _rel_p, seg_body in _parse_cpt_module_pack_segments(text):
                if any(len(ln) > max_single_line_chars for ln in seg_body.splitlines()):
                    oversized = True
                    break
        else:
            for _start_ln, _info_str, fence_code in extract_moonbit_fences(text):
                if any(len(ln) > max_single_line_chars for ln in fence_code.splitlines()):
                    oversized = True
                    break
        if oversized:
            stats["dropped_oversized_line"] += 1
            continue

        rel_ext = "doc.md" if rec.doc_type != "module_pack" else "pack.mbt"
        if decontam_idx.audit_code_text(text, rel_path=rel_ext):
            stats["dropped_pack_decontam"] += 1
            continue

        kept.append(rec)
    return kept, stats


def _cleanup_ephemeral_build_dirs(mod_dir: Path) -> None:
    """Remove ephemeral `_build/` and `.mooncakes/` dirs created during offline compilation
    so multi-thousand-module harvests never exhaust disk space.
    """
    for sub_name in ("_build", ".mooncakes"):
        target = mod_dir / sub_name
        if target.exists():
            try:
                force_rmtree(target)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Upstream Cloning, Zip Extraction & File Collection Helpers
# ---------------------------------------------------------------------------


def _git_proxy_args() -> list[str]:
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""
    if not proxy:
        return []
    return ["-c", f"http.proxy={proxy}", "-c", f"https.proxy={proxy}"]


def _clone_or_reuse_repo(
    spec: OfficialRepoSpec,
    dest_root: Path,
    *,
    reuse_roots: list[Path] | None = None,
    timeout_sec: float = 300.0,
) -> SyncedRepoRecord | None:
    slug = _repo_local_subdir_name(spec.repo)
    repo_dir = (dest_root / slug).resolve()

    # Check reusable cache roots first (e.g. `data/pilot/raw/official_repos`)
    for r_root in reuse_roots or ():
        cand = (r_root / slug).resolve()
        if cand != repo_dir and (cand / ".git").exists() and not (repo_dir / ".git").exists():
            try:
                sha = get_head_sha(cand)
                if spec.is_docs:
                    verify_not_shallow(cand, auto_unshallow=False)
                return SyncedRepoRecord(
                    repo=spec.repo,
                    url=spec.url,
                    normalized_url=spec.normalized_url,
                    local_dir=str(cand),
                    head_sha=sha,
                    spdx=spec.spdx,
                    stage_lock=spec.stage_lock,
                    is_docs=spec.is_docs,
                    is_shallow=_has_shallow_marker(cand),
                    skipped_duplicate=False,
                )
            except Exception:
                pass

    if (repo_dir / ".git").exists():
        try:
            sha = get_head_sha(repo_dir)
            non_git = [x for x in repo_dir.iterdir() if x.name != ".git"]
            if not non_git:
                raise RuntimeError("Empty checkout")
            if spec.is_docs:
                verify_not_shallow(repo_dir, auto_unshallow=True)
            return SyncedRepoRecord(
                repo=spec.repo,
                url=spec.url,
                normalized_url=spec.normalized_url,
                local_dir=str(repo_dir),
                head_sha=sha,
                spdx=spec.spdx,
                stage_lock=spec.stage_lock,
                is_docs=spec.is_docs,
                is_shallow=_has_shallow_marker(repo_dir),
                skipped_duplicate=False,
            )
        except Exception:
            force_rmtree(repo_dir)
    elif repo_dir.exists():
        force_rmtree(repo_dir)

    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    proxy_args = _git_proxy_args()
    if spec.is_docs or spec.require_full_clone:
        args = [
            "git",
            "clone",
            *proxy_args,
            "-c",
            "core.symlinks=false",
            "-c",
            "core.autocrlf=false",
            "--single-branch",
            spec.url,
            str(repo_dir),
        ]
    else:
        args = [
            "git",
            "clone",
            *proxy_args,
            "-c",
            "core.symlinks=false",
            "-c",
            "core.autocrlf=false",
            "--depth",
            "1",
            "--single-branch",
            spec.url,
            str(repo_dir),
        ]

    res = run_bounded_subprocess(args, timeout_sec=timeout_sec, scrub_sensitive_env=True)
    if res.returncode != 0:
        force_rmtree(repo_dir)
        return None

    try:
        if spec.is_docs:
            verify_not_shallow(repo_dir, auto_unshallow=False)
        sha = get_head_sha(repo_dir)
    except Exception:
        force_rmtree(repo_dir)
        return None

    return SyncedRepoRecord(
        repo=spec.repo,
        url=spec.url,
        normalized_url=spec.normalized_url,
        local_dir=str(repo_dir),
        head_sha=sha,
        spdx=spec.spdx,
        stage_lock=spec.stage_lock,
        is_docs=spec.is_docs,
        is_shallow=_has_shallow_marker(repo_dir),
        skipped_duplicate=False,
    )


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> int:
    marker = dest_dir / ".mbcorpus_unpacked_ok"
    if marker.is_file():
        try:
            return int(marker.read_text(encoding="utf-8").strip())
        except Exception:
            return 1
    if dest_dir.exists():
        force_rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        top_parts = {
            Path(i.filename.replace("\\", "/").lstrip("/")).parts[0]
            for i in infos
            if Path(i.filename.replace("\\", "/").lstrip("/")).parts
        }
        has_root_mod = any(
            i.filename.replace("\\", "/").lstrip("/") in ("moon.mod", "moon.mod.json")
            for i in infos
        )
        strip_prefix = ""
        if not has_root_mod and len(top_parts) == 1:
            only_top = next(iter(top_parts))
            if any(
                i.filename.replace("\\", "/").lstrip("/")
                in (f"{only_top}/moon.mod", f"{only_top}/moon.mod.json")
                for i in infos
            ):
                strip_prefix = f"{only_top}/"

        for info in infos:
            rel_str = info.filename.replace("\\", "/").lstrip("/")
            if strip_prefix and rel_str.startswith(strip_prefix):
                rel_str = rel_str[len(strip_prefix) :]
            if not rel_str or ".." in rel_str.split("/"):
                continue
            try:
                out_fp = (dest_resolved / rel_str).resolve()
                if dest_resolved not in out_fp.parents:
                    continue
                out_fp.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_f, open(out_fp, "wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted += 1
            except OSError:
                continue
    marker.write_text(f"{extracted}\n", encoding="utf-8")
    return extracted


def _discover_moon_modules_in_repo(repo_dir: Path) -> list[Path]:
    if (repo_dir / "moon.mod").is_file() or (repo_dir / "moon.mod.json").is_file():
        return [repo_dir]
    found = [fp.parent for fp in iter_project_files(repo_dir, filenames=("moon.mod", "moon.mod.json"))]
    found_sorted = sorted(set(found), key=lambda p: len(p.parts))
    top_mods: list[Path] = []
    for p in found_sorted:
        if not any(parent in p.parents for parent in top_mods):
            top_mods.append(p)
    return top_mods


def _collect_candidate_files(mod_dir: Path) -> tuple[CandidateFileInput, ...]:
    files: list[CandidateFileInput] = []
    for fp in iter_project_files(
        mod_dir,
        suffixes=(".mbt", ".mbti", ".md"),
        filenames=("moon.mod", "moon.pkg", "moon.mod.json", "moon.pkg.json"),
    ):
        try:
            rel = fp.resolve().relative_to(mod_dir.resolve()).as_posix()
            txt = read_text_bom_safe(fp)
        except Exception:
            continue
        files.append(CandidateFileInput(rel_path=rel, content=txt))
    return tuple(files)


# ---------------------------------------------------------------------------
# Streaming Low-RAM Stage 2 Worker (Disk -> Decontam + MinHash -> Tiny Summary)
# ---------------------------------------------------------------------------

_S2_WORKER_INDEX: HoldoutDecontamIndex | None = None
_S2_WORKER_ROUTER_CFG: SplitRouterConfig | None = None
_S2_WORKER_RUNNER: ModuleWorkspaceRunner | None = None


def _init_stage2_stream_worker(
    decontam_idx: HoldoutDecontamIndex,
    router_cfg: SplitRouterConfig,
) -> None:
    global _S2_WORKER_INDEX, _S2_WORKER_ROUTER_CFG, _S2_WORKER_RUNNER
    _S2_WORKER_INDEX = decontam_idx
    _S2_WORKER_ROUTER_CFG = router_cfg
    _S2_WORKER_RUNNER = ModuleWorkspaceRunner(
        bridge=MbtCoreBridge(repo_root=REPO_ROOT),
        timeout_sec=60.0,
    )


def _evaluate_stage2_spec(
    spec: Mapping[str, Any],
    decontam_idx: HoldoutDecontamIndex,
    router_cfg: SplitRouterConfig,
    runner: ModuleWorkspaceRunner,
) -> dict[str, Any]:
    kind = str(spec["kind"])
    cid = str(spec["candidate_id"])
    source_type = str(spec["source_type"])
    module_or_repo = str(spec["module_or_repo"])
    repo_url = str(spec["repo_url"])

    if kind == "docs":
        has_dangerous_hooks = False
        files = tuple(
            CandidateFileInput(rel_path=str(d["rel_path"]), content=str(d["expanded_markdown"]))
            for d in (spec.get("docs") or ())
        )
    else:
        cdir = Path(str(spec["dir"]))
        if kind == "module":
            quarantined, _, _ = runner.inspect_security_and_metadata(cdir, normalize_sources=False)
            has_dangerous_hooks = bool(quarantined)
        else:
            has_dangerous_hooks = False
        files = _collect_candidate_files(cdir)

    pkg_input = CandidatePackageInput(
        candidate_id=cid,
        module_name=module_or_repo,
        repo_url=repo_url or (module_or_repo if source_type in ("official_repo", "official_docs") else ""),
        files=files,
    )
    dres = decontam_idx.audit_candidate(pkg_input, quarantine_whole_package_on_file_hit=False)

    had_mbt = any(f.rel_path.lower().endswith(".mbt") for f in files)
    surviving_mbt = any(f.rel_path.lower().endswith(".mbt") for f in dres.clean_files)
    has_pkg_level_hit = any(not h.candidate_rel_path for h in dres.hits)
    pkg_blocked = dres.contaminated and (
        has_pkg_level_hit
        or len(dres.clean_files) == 0
        or (had_mbt and not surviving_mbt)
    )

    if pkg_blocked or has_dangerous_hooks:
        impl_c, test_fc, test_bc, is_wasm, packed_mh = 0, 0, 0, False, None
    else:
        impl_c, test_fc, test_bc, is_wasm, packed_mh = precompute_routing_features(
            dres.clean_files,
            router_cfg,
        )

    routable = RoutableCandidate(
        candidate_id=cid,
        module_or_repo=module_or_repo,
        source_type=source_type,  # type: ignore[arg-type]
        version_or_sha=str(spec["version_or_sha"]),
        repo_url=repo_url,
        author=str(spec["author"]),
        license_status=str(spec["license_status"]),
        spdx_license=str(spec["spdx_license"]),
        contaminated=bool(pkg_blocked),
        has_dangerous_hooks=has_dangerous_hooks,
        stage_lock=str(spec["stage_lock"]),
        quality_tier="tier1_verified",
        files=(),
        impl_file_count=impl_c,
        test_file_count=test_fc,
        test_block_count=test_bc,
        is_wasm_self_contained=is_wasm,
        precomputed_minhash=packed_mh,
    )
    return {
        "candidate_id": cid,
        "routable": routable,
        "contaminated": dres.contaminated,
        "contaminated_rel_paths": list(dres.contaminated_rel_paths),
        "reasons": list(dres.reasons),
        "decontam_dict": dres.to_dict(),
    }


def serialize_stage2_result(res: Mapping[str, Any]) -> dict[str, Any]:
    r: RoutableCandidate = res["routable"]
    packed_mh = r.precomputed_minhash
    mh_json: list[Any] | None = None
    if packed_mh is not None:
        hv, scheme = packed_mh
        mh_json = [hv.tolist(), str(hv.dtype), scheme]
    return {
        "candidate_id": str(res["candidate_id"]),
        "routable": {
            "candidate_id": r.candidate_id,
            "module_or_repo": r.module_or_repo,
            "source_type": r.source_type,
            "version_or_sha": r.version_or_sha,
            "repo_url": r.repo_url,
            "author": r.author,
            "license_status": r.license_status,
            "spdx_license": r.spdx_license,
            "contaminated": bool(r.contaminated),
            "has_dangerous_hooks": bool(r.has_dangerous_hooks),
            "stage_lock": r.stage_lock,
            "quality_tier": r.quality_tier,
            "impl_file_count": r.impl_file_count,
            "test_file_count": r.test_file_count,
            "test_block_count": r.test_block_count,
            "is_wasm_self_contained": r.is_wasm_self_contained,
            "precomputed_minhash": mh_json,
        },
        "contaminated": bool(res["contaminated"]),
        "contaminated_rel_paths": list(res["contaminated_rel_paths"]),
        "reasons": list(res["reasons"]),
        "decontam_dict": dict(res["decontam_dict"]),
    }


def deserialize_stage2_result(d: Mapping[str, Any]) -> dict[str, Any]:
    rd = d["routable"]
    mh_json = rd.get("precomputed_minhash")
    packed_mh: tuple[Any, Any] | None = None
    if isinstance(mh_json, list) and len(mh_json) == 3:
        hv_list, dtype_name, scheme = mh_json
        packed_mh = (np.asarray(hv_list, dtype=np.dtype(str(dtype_name))), scheme)
    routable = RoutableCandidate(
        candidate_id=str(rd["candidate_id"]),
        module_or_repo=str(rd["module_or_repo"]),
        source_type=str(rd["source_type"]),  # type: ignore[arg-type]
        version_or_sha=str(rd.get("version_or_sha", "")),
        repo_url=str(rd.get("repo_url", "")),
        author=str(rd.get("author", "")),
        license_status=str(rd.get("license_status", "permissive")),
        spdx_license=str(rd.get("spdx_license", "")),
        contaminated=bool(rd.get("contaminated", False)),
        has_dangerous_hooks=bool(rd.get("has_dangerous_hooks", False)),
        stage_lock=str(rd.get("stage_lock", "")),
        quality_tier=str(rd.get("quality_tier", "tier1_verified")),
        files=(),
        impl_file_count=rd.get("impl_file_count"),
        test_file_count=rd.get("test_file_count"),
        test_block_count=rd.get("test_block_count"),
        is_wasm_self_contained=rd.get("is_wasm_self_contained"),
        precomputed_minhash=packed_mh,
    )
    return {
        "candidate_id": str(d["candidate_id"]),
        "routable": routable,
        "contaminated": bool(d["contaminated"]),
        "contaminated_rel_paths": list(d.get("contaminated_rel_paths") or ()),
        "reasons": list(d.get("reasons") or ()),
        "decontam_dict": dict(d.get("decontam_dict") or {}),
    }


def _evaluate_stage2_spec_resilient(
    spec: Mapping[str, Any],
    decontam_idx: HoldoutDecontamIndex,
    router_cfg: SplitRouterConfig,
    runner: ModuleWorkspaceRunner,
    *,
    max_io_retries: int = 3,
    retry_base_sec: float = 0.5,
) -> dict[str, Any]:
    last_err: OSError | None = None
    for attempt in range(max_io_retries):
        try:
            return _evaluate_stage2_spec(spec, decontam_idx, router_cfg, runner)
        except OSError as exc:
            last_err = exc
            if attempt + 1 < max_io_retries:
                time.sleep(retry_base_sec * (2**attempt))

    cid = str(spec["candidate_id"])
    routable = RoutableCandidate(
        candidate_id=cid,
        module_or_repo=str(spec["module_or_repo"]),
        source_type=str(spec["source_type"]),  # type: ignore[arg-type]
        version_or_sha=str(spec["version_or_sha"]),
        repo_url=str(spec["repo_url"]),
        author=str(spec["author"]),
        license_status=str(spec["license_status"]),
        spdx_license=str(spec["spdx_license"]),
        contaminated=False,
        has_dangerous_hooks=True,
        stage_lock=str(spec["stage_lock"]),
        quality_tier="tier1_verified",
        files=(),
        impl_file_count=0,
        test_file_count=0,
        test_block_count=0,
        is_wasm_self_contained=False,
        precomputed_minhash=None,
    )
    err_tag = f"io_error:{type(last_err).__name__}" if last_err is not None else "io_error"
    return {
        "candidate_id": cid,
        "routable": routable,
        "contaminated": False,
        "contaminated_rel_paths": [],
        "reasons": [err_tag],
        "decontam_dict": {
            "candidate_id": cid,
            "contaminated": False,
            "reasons": [err_tag],
            "clean_file_count": 0,
            "contaminated_rel_paths": [],
            "hits": [],
        },
    }


def _run_stage2_stream_worker(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    idx, spec = item
    assert _S2_WORKER_INDEX is not None
    assert _S2_WORKER_ROUTER_CFG is not None
    assert _S2_WORKER_RUNNER is not None
    return idx, _evaluate_stage2_spec_resilient(
        spec,
        _S2_WORKER_INDEX,
        _S2_WORKER_ROUTER_CFG,
        _S2_WORKER_RUNNER,
    )


def _populate_offline_mooncakes_deps(
    mod_dir: Path,
    root_mod_name: str,
    all_unpacked_by_name: Mapping[str, Path],
    deps_by_name: Mapping[str, dict[str, str]],
) -> int:
    direct = list((deps_by_name.get(root_mod_name) or {}).keys())
    if not direct:
        return 0
    visited: set[str] = set()
    queue = list(direct)
    copied = 0
    mc_dir = mod_dir / ".mooncakes"
    while queue:
        dep = queue.pop(0)
        if dep in visited or dep == root_mod_name:
            continue
        visited.add(dep)
        src_dir = all_unpacked_by_name.get(dep)
        if src_dir is None or not src_dir.is_dir():
            continue
        target_dir = mc_dir / dep
        if not target_dir.exists():
            try:
                target_dir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src_dir, target_dir, dirs_exist_ok=True)
                copied += 1
            except OSError:
                continue
        for sub_dep in (deps_by_name.get(dep) or {}).keys():
            if sub_dep not in visited:
                queue.append(sub_dep)
    return copied


class BoundedSftModuleFiles(NamedTuple):
    """Read-only split of module `.mbt`/`.mbti` files vs isolated package test files."""

    impl_and_interface_files: tuple[CandidateFileInput, ...]
    readonly_test_files: tuple[CandidateFileInput, ...]


def _collect_bounded_sft_bundle(
    mod_dir: Path,
    dirty_rels: set[str],
    max_mbt_files: int = 12,
) -> BoundedSftModuleFiles:
    """Collect bounded implementation/interface files and keep `*_test.mbt` / `*_wbtest.mbt`
    strictly isolated in `readonly_test_files` (never mixed into `impl_and_interface_files`).
    Skips deprecated files and ranks `#cfg`-free `.mbt` files ahead of `#cfg`-bearing files
    before applying `max_mbt_files` so clean sources past index 12 are never starved.
    """
    mbti_files: list[CandidateFileInput] = []
    clean_mbt_files: list[CandidateFileInput] = []
    cfg_mbt_files: list[CandidateFileInput] = []
    test_files: list[CandidateFileInput] = []
    for fp in sorted(iter_project_files(mod_dir, suffixes=(".mbt", ".mbti"))):
        try:
            rel = fp.resolve().relative_to(mod_dir.resolve()).as_posix()
        except Exception:
            continue
        if rel in dirty_rels:
            continue
        low = rel.lower()
        try:
            txt = read_text_bom_safe(fp)
        except Exception:
            continue
        if low.endswith(".mbti"):
            mbti_files.append(CandidateFileInput(rel_path=rel, content=txt))
        elif low.endswith("_bench.mbt") or is_deprecated_mbt_filename(rel):
            continue
        elif low.endswith(("_test.mbt", "_wbtest.mbt")):
            test_files.append(CandidateFileInput(rel_path=rel, content=txt))
        elif has_cfg_attribute(txt):
            cfg_mbt_files.append(CandidateFileInput(rel_path=rel, content=txt))
        else:
            clean_mbt_files.append(CandidateFileInput(rel_path=rel, content=txt))
    prioritized_mbt = [*clean_mbt_files, *cfg_mbt_files]
    return BoundedSftModuleFiles(
        impl_and_interface_files=tuple([*mbti_files, *prioritized_mbt[:max_mbt_files]]),
        readonly_test_files=tuple(test_files),
    )


def _collect_bounded_sft_files(
    mod_dir: Path,
    dirty_rels: set[str],
    max_mbt_files: int = 12,
) -> list[CandidateFileInput]:
    return list(
        _collect_bounded_sft_bundle(
            mod_dir, dirty_rels, max_mbt_files=max_mbt_files
        ).impl_and_interface_files
    )


def _collect_legacy_config_files_for_sft(
    mod_dir: Path,
    dirty_rels: set[str],
) -> list[CandidateFileInput]:
    out: list[CandidateFileInput] = []
    for fp in sorted(iter_project_files(mod_dir, filenames=("moon.mod.json", "moon.pkg.json"))):
        try:
            rel = fp.resolve().relative_to(mod_dir.resolve()).as_posix()
        except Exception:
            continue
        if rel in dirty_rels:
            continue
        try:
            txt = read_text_bom_safe(fp)
        except Exception:
            continue
        out.append(CandidateFileInput(rel_path=rel, content=txt))
    return out


def _discover_stage1c_community_specs(
    *,
    max_community_repos: int,
    excluded_urls: set[str],
    ingested_repo_urls: set[str],
    sources_config: Path,
    holdout_config: Path,
) -> tuple[list[OfficialRepoSpec], dict[str, Any]]:
    """Discover additional org & community MoonBit GitHub repos via multi-channel deep discovery.

    - `max_community_repos > 0`: cap total deep-discovered repos to `max_community_repos`.
    - `max_community_repos < 0`: unlimited deep discovery (time-windowed + Code Search + awesome + orgs).
    - `max_community_repos == 0`: skip broad community search and enumerate official/community orgs only.
    """
    discovered_specs: list[OfficialRepoSpec] = []
    seen_norm = set(ingested_repo_urls)
    telemetry: dict[str, Any] = {"mode": "org_only"}

    if max_community_repos == 0:
        org_specs = discover_org_permissive_repos(
            orgs=("moonbitlang", "moonbit-community"),
            excluded_urls=excluded_urls,
            already_ingested_urls=seen_norm,
        )
        for sp in org_specs:
            if sp.normalized_url not in seen_norm:
                seen_norm.add(sp.normalized_url)
                discovered_specs.append(sp)
        telemetry["org_repos_discovered"] = len(discovered_specs)
        return discovered_specs, telemetry

    cap = int(max_community_repos) if max_community_repos > 0 else None
    deep_res = discover_community_github_repos_deep(
        max_repos=cap,
        orgs=("moonbitlang", "moonbit-community"),
        include_unverified_license=True,
        excluded_urls=excluded_urls,
        already_ingested_urls=seen_norm,
        sources_yaml_path=sources_config,
        holdout_yaml_path=holdout_config,
    )
    for sp in (*deep_res.permissive_repos, *deep_res.needs_physical_license_check):
        if sp.normalized_url and sp.normalized_url not in seen_norm:
            seen_norm.add(sp.normalized_url)
            discovered_specs.append(sp)
    telemetry = {
        "mode": "deep",
        "permissive_discovered": len(deep_res.permissive_repos),
        "needs_physical_license_check": len(deep_res.needs_physical_license_check),
        "channel_counts": dict(deep_res.channel_counts),
        "skipped_counts": dict(deep_res.skipped_counts),
        "queries_executed": int(deep_res.queries_executed),
        "subdivided_windows": int(deep_res.subdivided_windows),
        "errors_count": len(deep_res.errors),
    }
    return discovered_specs, telemetry


def _audit_community_repo_license(rec: SyncedRepoRecord) -> tuple[str, ModuleLicenseAudit]:
    raw_spdx = str(rec.spdx or "").strip()
    declared = (
        None
        if raw_spdx.upper() in ("", "UNVERIFIED", "NONE", "NOASSERTION")
        else raw_spdx
    )
    return (
        rec.repo,
        audit_module_directory(
            Path(rec.local_dir),
            module_name=rec.repo,
            version=rec.head_sha[:12],
            declared_spdx=declared,
            repository=rec.url,
            trusted_official_override=False,
        ),
    )


def _build_stage2_router_config(
    *,
    pinned_clusters_manifest: Path | None,
    rl_mooncakes_cache_dir: Path | None,
    rl_allowed_external_deps: frozenset[str] | None,
    bridge: MbtCoreBridge | None = None,
) -> SplitRouterConfig:
    """Build Stage 2 `SplitRouterConfig` with optional pinned-cluster manifest and audited
    offline `.mooncakes` dependency index so allowlisted external-dep modules can be routed
    into `rl_exclusive_cluster` on fresh harvests (closing the Stage 2 -> Stage 5 -> Stage 6 loop).
    """
    offline_dep_index = (
        build_offline_dep_store_index(
            rl_mooncakes_cache_dir,
            allowed_deps=rl_allowed_external_deps,
            bridge=bridge,
        )
        if rl_mooncakes_cache_dir is not None and rl_mooncakes_cache_dir.is_dir()
        else None
    )
    return load_split_router_config(
        pinned_clusters_manifest=(
            Path(pinned_clusters_manifest).resolve() if pinned_clusters_manifest else None
        ),
        allowed_external_rl_deps=rl_allowed_external_deps or (),
        offline_dep_store_index=offline_dep_index,
    )


def _collect_repo_prose_cpt_records(
    *,
    routed_rows: list[dict[str, Any]],
    cand_dir_map: Mapping[str, Mapping[str, Any]],
    dirty_paths_by_cid: Mapping[str, set[str]],
    excluded_urls: set[str],
    sources_config: Path,
    cpt_builder: CptCorpusBuilder,
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool | None,
    ckpt_path: Path,
    resume: bool,
    decontam_index: HoldoutDecontamIndex | None = None,
) -> tuple[list[CptCorpusRecord], dict[str, Any]]:
    """Extract badge-stripped, MoonBit 1.0 fence-verified README/design-doc prose from permissive
    `cpt_cluster` code repositories into `cpt_permissive` while strictly obeying `configs/sources.yaml`
    exclusions, absolute-path decontamination boundaries (never bypassing submodule `dirty_rels`
    via `repo_root` scans), and deduplicating by resolved file path.
    """
    if not resume and ckpt_path.exists():
        ckpt_path.unlink()
    prose_done = _load_checkpoint_jsonl(ckpt_path) if resume else {}
    prose_lock = threading.Lock()

    # Resolve ALL contaminated relative paths across all candidates to canonical absolute paths
    # so scanning a shared `repo_root` can NEVER bypass a submodule's `dirty_rels`.
    dirty_abs_paths: set[str] = set()
    all_candidate_mod_dirs: set[Path] = set()
    for cid_k, info_k in cand_dir_map.items():
        raw_d = info_k.get("dir")
        if not raw_d:
            continue
        mod_root_k = Path(str(raw_d)).resolve()
        if info_k.get("kind") == "module":
            all_candidate_mod_dirs.add(mod_root_k)
        for d_rel in dirty_paths_by_cid.get(cid_k, ()):
            clean_rel = str(d_rel).replace("\\", "/").lstrip("/")
            if clean_rel:
                dirty_abs_paths.add(str((mod_root_k / clean_rel).resolve()))

    repo_root_submods_cache: dict[Path, list[Path]] = {}

    def _get_submodules_under_root(root_dir: Path) -> list[Path]:
        cached_subs = repo_root_submods_cache.get(root_dir)
        if cached_subs is not None:
            return cached_subs
        found: set[Path] = set()
        for mod_d in all_candidate_mod_dirs:
            if mod_d != root_dir and root_dir in mod_d.parents:
                found.add(mod_d)
        for mf in iter_project_files(root_dir, filenames=("moon.mod", "moon.mod.json")):
            mp = mf.parent.resolve()
            if mp != root_dir and root_dir in mp.parents:
                found.add(mp)
        sub_list = sorted(found)
        repo_root_submods_cache[root_dir] = sub_list
        return sub_list

    emitted_records: list[CptCorpusRecord] = []
    seen_abs_paths: set[str] = set()
    seen_packed_units: set[tuple[str, str]] = set()
    outcomes: Counter[str] = Counter()
    candidates_scanned = 0

    for row in routed_rows:
        cid = str(row["candidate_id"])
        allowed = row.get("allowed_stages") or []
        info = cand_dir_map.get(cid)
        if not info or info.get("kind") != "module" or info.get("skip_repo_prose"):
            continue
        if "cpt" not in allowed:
            continue
        if str(row.get("assigned_cluster") or "") != "cpt_cluster":
            continue
        if str(row.get("license_status") or "") != "permissive":
            continue

        candidates_scanned += 1
        if cid in prose_done:
            cached = prose_done[cid]
            for rdict in cached.get("records") or ():
                rec = deserialize_cpt_record(rdict)
                unit_key = rec.packed_units[0] if rec.packed_units else (cid, rec.id)
                if unit_key not in seen_packed_units:
                    seen_packed_units.add(unit_key)
                    emitted_records.append(rec)
                    outcomes["repo_prose_accepted"] += 1
            for abs_p in cached.get("abs_paths") or ():
                seen_abs_paths.add(str(abs_p))
            for rsn, cnt in (cached.get("rejections") or {}).items():
                outcomes[f"repo_prose_rejected:{rsn}"] += int(cnt)
            continue

        mdir_resolved = Path(str(info["dir"])).resolve()
        dirty_set = dirty_paths_by_cid.get(cid, set())
        scan_dirs: list[Path] = [mdir_resolved]
        repo_root_raw = info.get("repo_root")
        if repo_root_raw:
            rr = Path(str(repo_root_raw)).resolve()
            if rr not in scan_dirs and rr.is_dir():
                scan_dirs.append(rr)

        cand_records: list[CptCorpusRecord] = []
        cand_abs_paths: list[str] = []
        cand_rejections: Counter[str] = Counter()
        source_repo = str(row.get("module_or_repo") or info.get("repo") or cid)
        repo_url = str(row.get("normalized_repo_url") or "")
        spdx = str(row.get("spdx_license") or "")

        for sdir in scan_dirs:
            is_repo_root_scan = sdir != mdir_resolved
            if is_repo_root_scan:
                sdir_dirty_rels: set[str] = set()
                for dap in dirty_abs_paths:
                    try:
                        sdir_dirty_rels.add(Path(dap).relative_to(sdir).as_posix())
                    except ValueError:
                        continue
                submod_dirs_to_skip = _get_submodules_under_root(sdir)
            else:
                sdir_dirty_rels = set(dirty_set)
                submod_dirs_to_skip = []

            docs, rejs = extract_permissive_repo_prose_docs(
                sdir,
                source_repo=source_repo,
                repo_url=repo_url,
                license_status=str(row.get("license_status") or ""),
                spdx_license=spdx,
                assigned_cluster=str(row.get("assigned_cluster") or ""),
                allowed_stages=tuple(str(s) for s in allowed),
                dirty_rels=sdir_dirty_rels,
                excluded_urls=excluded_urls,
                sources_yaml_path=sources_config,
                bridge=bridge,
                sandbox_pool=sandbox_pool,
            )
            for k, v in rejs.items():
                cand_rejections[k] += int(v)
            for pdoc in docs:
                if pdoc.abs_path in seen_abs_paths:
                    continue
                if pdoc.abs_path in dirty_abs_paths:
                    cand_rejections["contaminated_rel_path"] += 1
                    continue
                if is_repo_root_scan and submod_dirs_to_skip:
                    pdoc_path = Path(pdoc.abs_path)
                    if any(
                        sub_d == pdoc_path.parent or sub_d in pdoc_path.parents
                        for sub_d in submod_dirs_to_skip
                    ):
                        continue
                if decontam_index is not None and decontam_index.audit_code_text(
                    pdoc.cleaned_markdown, rel_path=pdoc.rel_path
                ):
                    cand_rejections["holdout_decontam"] += 1
                    continue
                rel_label = (
                    pdoc.rel_path
                    if not is_repo_root_scan
                    else f"_repo_root/{pdoc.rel_path}"
                )
                _cfg, mrec, mrej = cpt_builder.build_markdown_document(
                    rel_label,
                    pdoc.cleaned_markdown,
                    row,
                    doc_type=pdoc.doc_type,  # type: ignore[arg-type]
                )
                if mrec is not None:
                    unit_key = mrec.packed_units[0] if mrec.packed_units else (cid, rel_label)
                    if unit_key in seen_packed_units:
                        continue
                    seen_abs_paths.add(pdoc.abs_path)
                    seen_packed_units.add(unit_key)
                    cand_abs_paths.append(pdoc.abs_path)
                    cand_records.append(mrec)
                    emitted_records.append(mrec)
                    outcomes["repo_prose_accepted"] += 1
                else:
                    cand_rejections[str(mrej or "cpt_markdown_rejected")] += 1

        for rsn, cnt in cand_rejections.items():
            outcomes[f"repo_prose_rejected:{rsn}"] += int(cnt)
        _append_checkpoint_jsonl(
            ckpt_path,
            prose_lock,
            {
                "candidate_id": cid,
                "records": [serialize_cpt_record(r) for r in cand_records],
                "abs_paths": cand_abs_paths,
                "rejections": dict(cand_rejections),
            },
        )

    return emitted_records, {
        "candidates_scanned": candidates_scanned,
        "accepted_records": len(emitted_records),
        "outcomes": dict(outcomes),
    }


# ---------------------------------------------------------------------------
# Main Full-Scale Harvest Orchestrator
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run reproducible, resumable full-scale MoonBit 1.0 corpus harvest (Stages 1-6)."
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "full_scale",
        help="Root output directory for raw caches, checkpoints, Parquets, reports, and HF staging.",
    )
    p.add_argument(
        "--sources-config",
        type=Path,
        default=REPO_ROOT / "configs" / "sources.yaml",
        help="Path to configs/sources.yaml.",
    )
    p.add_argument(
        "--holdout-config",
        type=Path,
        default=REPO_ROOT / "configs" / "holdout_benchmarks.yaml",
        help="Path to configs/holdout_benchmarks.yaml.",
    )
    p.add_argument(
        "--reuse-raw-dir",
        type=Path,
        default=None,
        help="Optional existing raw cache dir (e.g. data/pilot/raw) to reuse cloned repos & zips.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=min(8, max(2, (os.cpu_count() or 4) // 2)),
        help="Concurrent worker threads for downloads, compilation, SFT, and RLVR verification.",
    )
    p.add_argument(
        "--stage2-workers",
        type=int,
        default=2,
        help="Concurrent worker processes for Stage 2 streaming disk->decontam->MinHash (default 2).",
    )
    p.add_argument(
        "--max-mooncakes",
        type=int,
        default=0,
        help="Cap number of primary mooncakes.io modules (0 = ALL non-yanked indexed modules).",
    )
    p.add_argument(
        "--max-community-repos",
        type=int,
        default=500,
        help="Max community GitHub MoonBit repos via deep multi-channel discovery (0 = org-only/skip search, -1 = unlimited).",
    )
    p.add_argument(
        "--skip-github-discovery",
        action="store_true",
        help="Skip GitHub org (moonbitlang/moonbit-community) and community Search API discovery.",
    )
    p.add_argument(
        "--skip-repo-prose-cpt",
        action="store_true",
        help="Skip extracting badge-cleaned README.md / README.mbt.md / docs/*.md prose from permissive code repos into cpt_permissive.",
    )
    p.add_argument(
        "--sft-max-files-per-module",
        type=int,
        default=12,
        help="Max non-test .mbt files per verified module entered into SFT extraction.",
    )
    p.add_argument(
        "--sft-max-mutations-per-file",
        type=int,
        default=3,
        help="Max compiler_repair mutations per file during SFT synthesis.",
    )
    p.add_argument(
        "--sft-max-getter-ratio",
        type=float,
        default=DEFAULT_MECHANICAL_GETTER_MAX_RATIO,
        help="Max share of <=4-line mechanical getters kept in sft_permissive (default: 0.15; e.g. 0.10).",
    )
    p.add_argument(
        "--sft-synthesize-undocumented-spec",
        action="store_true",
        help="Synthesize structured docstring_to_code specifications for clean undocumented pub fn entries.",
    )
    p.add_argument(
        "--sft-enable-code-to-test",
        action="store_true",
        help="Emit verified code_to_test SFT records paired from isolated read-only test files.",
    )
    p.add_argument(
        "--sft-enable-semantic-bugfix",
        action="store_true",
        help="Emit two-sided verified semantic_bugfix SFT records strictly from cpt_cluster modules.",
    )
    p.add_argument(
        "--sft-enable-mbti-to-impl",
        action="store_true",
        help="Emit verified .mbti interface-driven implementation (mbti_to_impl) SFT records from cpt_cluster modules.",
    )
    p.add_argument(
        "--sft-enable-config-migration",
        action="store_true",
        help="Emit verified moon.mod.json / moon.pkg.json -> MoonBit 1.0 config_migration SFT records from cpt_cluster modules.",
    )
    p.add_argument(
        "--sft-max-bugs-per-file",
        type=int,
        default=2,
        help="Max semantic_bugfix mutations admitted per file when --sft-enable-semantic-bugfix is set (default: 2).",
    )
    p.add_argument(
        "--sft-retry-empty",
        action="store_true",
        help="Re-run Stage 4 SFT extraction on checkpoint entries that previously yielded 0 records.",
    )
    p.add_argument(
        "--sft-mooncakes-cache-dir",
        type=Path,
        default=None,
        help="Optional read-only .mooncakes/ cache directory for Stage 4 Layer B package tests (defaults to --cpt-mooncakes-cache-dir).",
    )
    p.add_argument(
        "--sft-allowed-external-deps",
        type=str,
        default=None,
        help="Optional JSON allowlist path or comma-separated external deps for Stage 4 Layer B package tests (defaults to --cpt-allowed-external-deps).",
    )
    p.add_argument(
        "--rl-max-tasks-per-candidate",
        type=int,
        default=8,
        help="Max admitted RLVR tasks per RL-exclusive module (interleaved round-robin across files).",
    )
    p.add_argument(
        "--rl-disable-multi-fn-fallback",
        action="store_true",
        help="Disable controlled cohesive 2-5 fn fallback for files with 0 single-fn RLVR tasks.",
    )
    p.add_argument(
        "--rl-no-round-robin",
        action="store_true",
        help="Disable cross-file round-robin ordering when applying --rl-max-tasks-per-candidate.",
    )
    p.add_argument(
        "--rl-mooncakes-cache-dir",
        type=Path,
        default=None,
        help="Optional read-only .mooncakes/ cache directory for Stage 5 RLVR and Stage 6 offline_mooncakes_bundle.tar.gz (defaults to --cpt-mooncakes-cache-dir).",
    )
    p.add_argument(
        "--rl-allowed-external-deps",
        type=str,
        default=None,
        help="Optional JSON allowlist path or comma-separated external deps for Stage 5 RLVR and Stage 6 bundling (defaults to --cpt-allowed-external-deps).",
    )
    p.add_argument(
        "--rl-enable-bugfix",
        action="store_true",
        help="Enable Bug-Fix RLVR task synthesis on rl_train ONLY (strictly forbidden on frozen rl_val).",
    )
    p.add_argument(
        "--rl-max-bugfix-tasks-per-candidate",
        type=int,
        default=3,
        help="Max Bug-Fix RLVR tasks per rl_train candidate when --rl-enable-bugfix is set (default: 3).",
    )
    p.add_argument(
        "--rl-disable-two-bug-composition",
        action="store_true",
        help="Disable 2-bug composition when --rl-enable-bugfix is enabled.",
    )
    p.add_argument(
        "--max-repo-bytes",
        type=int,
        default=2_097_152,
        help="Anti-dominance per-repository CPT byte cap in bytes (default: 2097152 = 2 MiB; 0 = unlimited).",
    )
    p.add_argument(
        "--cpt-check-timeout",
        type=float,
        default=DEFAULT_CPT_CHECK_TIMEOUT_SEC,
        help="Per-module static `moon check --frozen` timeout in seconds during Stage 3 CPT (default: 90.0).",
    )
    p.add_argument(
        "--cpt-mooncakes-cache-dir",
        type=Path,
        default=None,
        help="Optional audited read-only `.mooncakes/` dependency cache directory mounted during Stage 3 CPT static check.",
    )
    p.add_argument(
        "--cpt-allowed-external-deps",
        type=str,
        default=None,
        help="Optional comma-separated module names or path to a JSON allowlist (`safe_allowed_external_deps` / list) for Stage 3 CPT read-only dep mounting.",
    )
    p.add_argument(
        "--pinned-clusters-manifest",
        type=Path,
        default=None,
        help="Optional prior cluster_routing.parquet or JSON lock manifest to freeze rl_val and existing cluster boundaries.",
    )
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing JSONL stage checkpoints and recompute Stages 3-5 from scratch.",
    )
    p.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Optional Hugging Face dataset repo_id (e.g. 'org/moonbit-corpus') to publish after QA passes.",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="Publish Hugging Face repository as public (default is private=True).",
    )
    return p


def run_full_harvest(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_root = Path(args.output_dir).resolve()
    raw_dir = out_root / "raw"
    manifests_dir = out_root / "manifests"
    checkpoints_dir = out_root / "checkpoints"
    parquet_root = out_root / "parquet"
    reports_dir = out_root / "reports"
    staging_dir = out_root / "hf_staging"
    for d in (raw_dir, manifests_dir, checkpoints_dir, parquet_root, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    reuse_raw = Path(args.reuse_raw_dir).resolve() if args.reuse_raw_dir else None
    workers = max(1, int(args.workers))
    resume = not bool(args.no_resume)

    report: dict[str, Any] = {
        "config": {
            "output_dir": str(out_root),
            "workers": workers,
            "max_mooncakes": int(args.max_mooncakes),
            "max_community_repos": int(args.max_community_repos),
            "skip_github_discovery": bool(args.skip_github_discovery),
            "resume": resume,
        }
    }

    # Ensure mbt_core Wasm binary is built once on main thread before spawning worker threads
    main_bridge = MbtCoreBridge(repo_root=REPO_ROOT)
    main_bridge.ensure_built()

    # =========================================================================
    # Stage 1A: Official repos + moonbit-docs
    # =========================================================================
    print("[Stage 1A] Syncing official repos + moonbit-docs...", flush=True)
    t_s1a = time.perf_counter()
    permissive_specs, docs_spec, excluded_urls = load_official_repo_specs(args.sources_config)
    swe_blocklist = extract_swe_agi_blocklist(args.holdout_config)
    all_excluded_urls = set(excluded_urls)
    for blocked_repo in swe_blocklist.blocked_repos:
        norm_b = normalize_github_url(blocked_repo)
        if norm_b:
            all_excluded_urls.add(norm_b)

    official_specs = list(permissive_specs)
    if docs_spec is not None:
        official_specs.append(docs_spec)

    official_dest = raw_dir / "official_repos"
    reuse_official_roots = [reuse_raw / "official_repos"] if (reuse_raw and (reuse_raw / "official_repos").is_dir()) else []

    official_records: list[SyncedRepoRecord] = []
    with ThreadPoolExecutor(max_workers=min(6, workers)) as ex:
        futs = {
            ex.submit(_clone_or_reuse_repo, sp, official_dest, reuse_roots=reuse_official_roots, timeout_sec=600.0): sp
            for sp in official_specs
        }
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                official_records.append(rec)

    official_records.sort(key=lambda r: (r.is_docs, r.repo))
    write_jsonl(manifests_dir / "official_repos.jsonl", (r.to_dict() for r in official_records))
    print(f"  -> Synced {len(official_records)}/{len(official_specs)} official repos in {time.perf_counter() - t_s1a:.1f}s", flush=True)

    # =========================================================================
    # Stage 1B: Full mooncakes.io registry sync + dependency closure + unpack
    # =========================================================================
    print("[Stage 1B] Syncing mooncakes.io registry index + archives...", flush=True)
    t_s1b = time.perf_counter()
    index_dir = raw_dir / "mooncakes_index"
    if not (index_dir / ".git").exists() and reuse_raw and (reuse_raw / "mooncakes_index" / ".git").exists():
        shutil.copytree(reuse_raw / "mooncakes_index", index_dir, dirs_exist_ok=True)
    if not (index_dir / ".git").exists():
        if index_dir.exists():
            force_rmtree(index_dir)
        res_idx = run_bounded_subprocess(
            [
                "git",
                "clone",
                *_git_proxy_args(),
                "-c",
                "core.symlinks=false",
                "-c",
                "core.autocrlf=false",
                "--depth",
                "1",
                "https://mooncakes.io/git/index",
                str(index_dir),
            ],
            timeout_sec=300.0,
            scrub_sensitive_env=True,
        )
        if res_idx.returncode != 0:
            raise RuntimeError(f"mooncakes index clone failed: {res_idx.stderr}")
    else:
        run_bounded_subprocess(
            ["git", "-C", str(index_dir), *_git_proxy_args(), "pull", "--ff-only"],
            timeout_sec=120.0,
            scrub_sensitive_env=True,
        )

    index_sha = get_head_sha(index_dir)
    index_tree = parse_index_tree(index_dir)
    try:
        api_modules = fetch_api_modules(timeout_sec=60.0)
    except Exception:
        api_modules = {}

    eligible_mc_names: list[str] = []
    for mod_name, entries in sorted(index_tree.items()):
        if swe_blocklist.is_module_blocked(mod_name):
            continue
        chosen = select_version_candidates(entries, api_meta=api_modules.get(mod_name), max_major_fallbacks=0)
        if chosen:
            eligible_mc_names.append(mod_name)

    if args.max_mooncakes > 0:
        primary_mc_names = eligible_mc_names[: args.max_mooncakes]
    else:
        primary_mc_names = eligible_mc_names

    # Build transitive dependency closure for offline compilation
    closure: set[str] = set(primary_mc_names)
    q: deque[str] = deque(primary_mc_names)
    while q:
        cur = q.popleft()
        entries = index_tree.get(cur) or []
        chosen = select_version_candidates(entries, api_meta=api_modules.get(cur), max_major_fallbacks=0)
        if not chosen:
            continue
        for dep_name in (chosen[0].deps or {}).keys():
            if dep_name in index_tree and dep_name not in closure:
                closure.add(dep_name)
                q.append(dep_name)

    zips_dir = raw_dir / "zips"
    zips_dir.mkdir(parents=True, exist_ok=True)
    if reuse_raw and (reuse_raw / "zips").is_dir():
        for zf in (reuse_raw / "zips").rglob("*.zip"):
            rel_z = zf.relative_to(reuse_raw / "zips")
            dst_z = zips_dir / rel_z
            if not dst_z.exists():
                dst_z.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(zf, dst_z)
                except OSError:
                    shutil.copy2(zf, dst_z)

    print(
        f"  -> Index HEAD={index_sha[:10]}, indexed={len(index_tree)}, "
        f"primary_selected={len(primary_mc_names)}, closure_total={len(closure)}",
        flush=True,
    )
    user_moon_home = Path.home() / ".moon"
    t_dl_start = time.perf_counter()

    def _on_mc_progress(done_cnt: int, total_cnt: int, _res: Any) -> None:
        if done_cnt % 250 == 0 or done_cnt == total_cnt:
            print(
                f"  [Stage 1B] mooncakes archives {done_cnt}/{total_cnt} "
                f"({time.perf_counter() - t_dl_start:.1f}s)",
                flush=True,
            )

    mc_summary = sync_mooncakes_registry(
        raw_dir=raw_dir,
        manifests_dir=manifests_dir,
        moon_home=user_moon_home,
        index_dir=index_dir,
        max_major_fallbacks=0,
        max_workers=max(8, workers),
        module_filter=closure,
        skip_git_sync=True,
        skip_api_fetch=True,
        timeout_sec=30.0,
        max_retries=2,
        progress_callback=_on_mc_progress,
    )

    unpacked_root = raw_dir / "mooncakes_unpacked"
    unpacked_root.mkdir(parents=True, exist_ok=True)
    mc_by_name: dict[str, dict[str, Any]] = {}
    all_unpacked_by_name: dict[str, Path] = {}
    deps_by_name: dict[str, dict[str, str]] = {}
    ingested_repo_urls: set[str] = {r.normalized_url for r in official_records if r.normalized_url}

    def _unpack_one(res: Any) -> dict[str, Any] | None:
        if not res.ok or not res.zip_path or not res.zip_path.is_file():
            return None
        mod_name = res.entry.name
        ver = res.entry.version
        slug = f"{mod_name.replace('/', '__')}__{ver}"
        dest = unpacked_root / slug
        try:
            fcnt = _safe_extract_zip(res.zip_path, dest)
        except Exception:
            return None
        repo_url = res.entry.repository or (api_modules.get(mod_name) or {}).get("repository") or ""
        return {
            "module_name": mod_name,
            "version": ver,
            "unpacked_dir": str(dest),
            "file_count": fcnt,
            "declared_license": res.entry.license or "",
            "repository": repo_url,
            "deps": dict(res.entry.deps or {}),
        }

    with ThreadPoolExecutor(max_workers=max(8, workers)) as ex:
        for rec in ex.map(_unpack_one, mc_summary.results):
            if rec is None:
                continue
            mname = rec["module_name"]
            mc_by_name[mname] = rec
            all_unpacked_by_name[mname] = Path(rec["unpacked_dir"])
            deps_by_name[mname] = rec["deps"]
            norm_u = normalize_github_url(rec["repository"])
            if norm_u:
                ingested_repo_urls.add(norm_u)

    print(
        f"  -> Mooncakes ready in {time.perf_counter() - t_s1b:.1f}s: "
        f"downloaded={mc_summary.downloaded_count}, cached={mc_summary.cached_count}, "
        f"failed={mc_summary.failed_count}, unpacked={len(mc_by_name)}",
        flush=True,
    )

    # =========================================================================
    # Stage 1C: Official Org (`moonbitlang`, `moonbit-community`) & Deep Multi-Channel GitHub Discovery
    # =========================================================================
    community_records: list[SyncedRepoRecord] = []
    deep_discovery_telemetry: dict[str, Any] = {}
    comm_manifest_path = manifests_dir / "community_repos.jsonl"
    deep_discovery_meta_path = manifests_dir / "github_deep_discovery.json"
    if not args.skip_github_discovery:
        t_s1c = time.perf_counter()
        if resume and comm_manifest_path.is_file():
            for raw_ln in read_text_bom_safe(comm_manifest_path).splitlines():
                raw_ln = raw_ln.strip()
                if not raw_ln:
                    continue
                try:
                    d = json.loads(raw_ln)
                    if Path(str(d.get("local_dir", ""))).is_dir():
                        community_records.append(SyncedRepoRecord(**d))
                except Exception:
                    continue
            community_records.sort(key=lambda r: r.repo)
            if deep_discovery_meta_path.is_file():
                try:
                    deep_discovery_telemetry = json.loads(read_text_bom_safe(deep_discovery_meta_path))
                except Exception:
                    deep_discovery_telemetry = {}
            print(
                f"[Stage 1C] Resumed {len(community_records)} cloned community repos from "
                f"{comm_manifest_path.name} in {time.perf_counter() - t_s1c:.1f}s",
                flush=True,
            )
        else:
            print(
                "[Stage 1C] Running deep multi-channel GitHub discovery "
                "(orgs + windowed language/topic + Code Search + awesome-moonbit)...",
                flush=True,
            )
            discovered_specs: list[OfficialRepoSpec] = []
            try:
                discovered_specs, deep_discovery_telemetry = _discover_stage1c_community_specs(
                    max_community_repos=int(args.max_community_repos),
                    excluded_urls=all_excluded_urls,
                    ingested_repo_urls=ingested_repo_urls,
                    sources_config=args.sources_config,
                    holdout_config=args.holdout_config,
                )
                for sp in discovered_specs:
                    if sp.normalized_url:
                        ingested_repo_urls.add(sp.normalized_url)
                write_text_lf_nobom(
                    deep_discovery_meta_path,
                    json.dumps(deep_discovery_telemetry, ensure_ascii=False, indent=2) + "\n",
                )
                print(
                    f"  -> Deep discovery yielded {len(discovered_specs)} candidate GitHub repos "
                    f"({deep_discovery_telemetry.get('channel_counts', {})})",
                    flush=True,
                )
            except Exception as exc:
                print(f"  -> Deep GitHub discovery skipped/warning: {exc}", flush=True)

            community_dest = raw_dir / "community_repos"
            if discovered_specs:
                with ThreadPoolExecutor(max_workers=min(8, workers)) as ex:
                    futs = {
                        ex.submit(_clone_or_reuse_repo, sp, community_dest, timeout_sec=180.0): sp
                        for sp in discovered_specs
                    }
                    done_cnt = 0
                    for fut in as_completed(futs):
                        done_cnt += 1
                        rec = fut.result()
                        if rec is not None:
                            community_records.append(rec)
                        if done_cnt % 50 == 0 or done_cnt == len(discovered_specs):
                            print(
                                f"  -> Cloned {done_cnt}/{len(discovered_specs)} discovered repos (ok={len(community_records)})",
                                flush=True,
                            )
            community_records.sort(key=lambda r: r.repo)
            write_jsonl(comm_manifest_path, (r.to_dict() for r in community_records))
            print(f"  -> Stage 1C finished in {time.perf_counter() - t_s1c:.1f}s (cloned={len(community_records)})", flush=True)

    # =========================================================================
    # Stage 1D: Strict Physical License Gate & Verified Docs Extraction
    # =========================================================================
    print("[Stage 1D] Running physical License Gate & moonbit-docs temporal audit...", flush=True)
    t_s1d = time.perf_counter()
    official_audits: dict[str, ModuleLicenseAudit] = {}
    for rec in official_records:
        if rec.is_docs:
            continue
        official_audits[rec.repo] = audit_module_directory(
            Path(rec.local_dir),
            module_name=rec.repo,
            version=rec.head_sha[:12],
            declared_spdx=rec.spdx,
            repository=rec.url,
            trusted_official_override=True,
        )

    community_audits: dict[str, ModuleLicenseAudit] = {}
    if community_records:
        with ThreadPoolExecutor(max_workers=max(8, workers)) as ex:
            for r_name, aud in ex.map(_audit_community_repo_license, community_records):
                community_audits[r_name] = aud

    mc_audits_raw: dict[str, ModuleLicenseAudit] = {}
    if mc_by_name:
        mc_items = list(mc_by_name.items())

        def _audit_mc(item: tuple[str, dict[str, Any]]) -> tuple[str, ModuleLicenseAudit]:
            mname, mrec = item
            return (
                mname,
                audit_module_directory(
                    Path(mrec["unpacked_dir"]),
                    module_name=mname,
                    version=str(mrec["version"]),
                    declared_spdx=str(mrec["declared_license"]),
                    deps=list(mrec["deps"].keys()),
                    repository=str(mrec["repository"]),
                    trusted_official_override=mname.lower().startswith("moonbitlang/"),
                ),
            )

        with ThreadPoolExecutor(max_workers=max(8, workers)) as ex:
            for mname, aud in ex.map(_audit_mc, mc_items):
                mc_audits_raw[mname] = aud
    mc_audits = propagate_dependency_licenses(mc_audits_raw)

    all_license_audits = [
        *official_audits.values(),
        *community_audits.values(),
        *mc_audits.values(),
    ]
    write_license_audit_report(reports_dir / "license_audit.json", all_license_audits)

    # Verified moonbit-docs extraction (prose + Apache-2.0 examples cached on resume)
    docs_cache_path = manifests_dir / "docs_verified.json"
    docs_apache2_cache_path = manifests_dir / "docs_apache2_examples.json"
    docs_rec = next((r for r in official_records if r.is_docs), None)
    docs_pool: SnippetSandboxPool | None = None
    verified_docs_list: list[dict[str, Any]] = []
    docs_apache2_examples_list: list[dict[str, Any]] = []
    docs_apache2_module_dirs: list[Path] = []
    docs_apache2_root = raw_dir / "docs_apache2_examples"

    if resume and docs_cache_path.is_file():
        verified_docs_list = json.loads(read_text_bom_safe(docs_cache_path))
        if docs_apache2_cache_path.is_file():
            docs_apache2_examples_list = json.loads(read_text_bom_safe(docs_apache2_cache_path))
        elif docs_rec is not None:
            docs_apache2_examples_list = [
                ex.to_dict()
                for ex in extract_apache2_code_examples(
                    Path(docs_rec.local_dir),
                    bridge=main_bridge,
                )
            ]
            write_text_lf_nobom(
                docs_apache2_cache_path,
                json.dumps(docs_apache2_examples_list, ensure_ascii=False, indent=2) + "\n",
            )
    elif docs_rec is not None:
        docs_pool = SnippetSandboxPool(
            pool_dir=out_root / "docs_pool",
            bridge=main_bridge,
            pool_size=min(4, workers),
            test_timeout_sec=15.0,
        )
        docs_res = build_moonbit_docs_corpus(
            Path(docs_rec.local_dir),
            main_bridge,
            sandbox_pool=docs_pool,
        )
        for d in docs_res.accepted_prose_docs:
            verified_docs_list.append(
                {
                    "rel_path": d.rel_path,
                    "expanded_markdown": d.expanded_markdown,
                }
            )
        docs_apache2_examples_list = [ex.to_dict() for ex in docs_res.apache2_examples]
        write_text_lf_nobom(
            docs_cache_path,
            json.dumps(verified_docs_list, ensure_ascii=False, indent=2) + "\n",
        )
        write_text_lf_nobom(
            docs_apache2_cache_path,
            json.dumps(docs_apache2_examples_list, ensure_ascii=False, indent=2) + "\n",
        )

    if docs_apache2_examples_list and docs_rec is not None:
        docs_apache2_module_dirs = materialize_apache2_examples_workspace(
            docs_apache2_examples_list,
            docs_apache2_root,
        )
        if docs_apache2_module_dirs:
            all_license_audits.append(
                ModuleLicenseAudit(
                    module_name="moonbitlang/moonbit-docs",
                    version=docs_rec.head_sha[:12],
                    declared_spdx="Apache-2.0",
                    normalized_spdx="Apache-2.0",
                    spdx_category="permissive",
                    status="permissive",
                    repository=docs_rec.url,
                )
            )
            write_license_audit_report(reports_dir / "license_audit.json", all_license_audits)

    primary_mc_set = set(primary_mc_names)
    report["stage1"] = {
        "elapsed_sec": round(time.perf_counter() - t_s1a, 2),
        "official_repos_synced": len(official_records),
        "mooncakes_total_indexed": len(index_tree),
        "mooncakes_primary_selected": len(primary_mc_names),
        "mooncakes_unpacked_closure": len(mc_by_name),
        "mooncakes_primary_license_counts": dict(
            Counter(mc_audits[n].status for n in primary_mc_set if n in mc_audits)
        ),
        "community_repos_cloned": len(community_records),
        "community_license_counts": dict(Counter(a.status for a in community_audits.values())),
        "deep_discovery": deep_discovery_telemetry,
        "verified_docs_cc_by_sa": len(verified_docs_list),
        "docs_apache2_examples_files": len(docs_apache2_examples_list),
        "docs_apache2_example_modules": len(docs_apache2_module_dirs),
    }
    print(
        f"  -> Stage 1D done in {time.perf_counter() - t_s1d:.1f}s | "
        f"mc_primary_lic={report['stage1']['mooncakes_primary_license_counts']} | "
        f"comm_lic={report['stage1']['community_license_counts']} | "
        f"docs={len(verified_docs_list)} | docs_apache2_mods={len(docs_apache2_module_dirs)}",
        flush=True,
    )

    # =========================================================================
    # Stage 2: Locked Holdout Decontamination & Cluster-Exclusive Routing
    # =========================================================================
    print("[Stage 2] Building HoldoutDecontamIndex and routing clusters...", flush=True)
    t_s2 = time.perf_counter()
    # Resolve offline `.mooncakes` caches & allowlists ahead of Stage 2 so Stage 2 routing,
    # Stage 3 CPT, Stage 4 SFT, Stage 5 RLVR, and Stage 6 bundling share consistent dep settings.
    cpt_mooncakes_cache_dir = getattr(args, "cpt_mooncakes_cache_dir", None)
    cpt_mooncakes_cache_resolved = (
        Path(cpt_mooncakes_cache_dir).resolve() if cpt_mooncakes_cache_dir else None
    )
    cpt_allowed_external_deps = parse_allowed_external_deps_arg(
        getattr(args, "cpt_allowed_external_deps", None)
    )
    raw_rl_mc_cache = getattr(args, "rl_mooncakes_cache_dir", None) or cpt_mooncakes_cache_dir
    rl_mooncakes_cache_dir = Path(raw_rl_mc_cache).resolve() if raw_rl_mc_cache else None
    raw_rl_allowed = getattr(args, "rl_allowed_external_deps", None)
    rl_allowed_external_deps = (
        parse_allowed_external_deps_arg(raw_rl_allowed)
        if raw_rl_allowed is not None
        else cpt_allowed_external_deps
    )

    holdout_tasks = download_and_load_hf_benchmarks(args.holdout_config)
    decontam_policy = load_decontam_policy(args.holdout_config, args.sources_config)
    decontam_idx = HoldoutDecontamIndex.build(holdout_tasks, policy=decontam_policy, run_moon_fmt=False)
    main_runner = ModuleWorkspaceRunner(
        bridge=main_bridge,
        timeout_sec=60.0,
        mooncakes_cache_dir=cpt_mooncakes_cache_resolved,
        allowed_external_deps=cpt_allowed_external_deps,
    )

    routing_parquet_path = manifests_dir / "cluster_routing.parquet"
    stage2_meta_path = manifests_dir / "stage2_meta.json"
    routed_rows: list[dict[str, Any]]
    cand_dir_map: dict[str, dict[str, Any]] = {}
    dirty_paths_by_cid: dict[str, set[str]] = {}

    if resume and routing_parquet_path.is_file() and stage2_meta_path.is_file():
        iso_stats = verify_cluster_isolation(routing_parquet_path)
        routed_rows = pl.read_parquet(routing_parquet_path).to_dicts()
        s2_meta = json.loads(read_text_bom_safe(stage2_meta_path))
        cand_dir_map = dict(s2_meta.get("cand_dir_map") or {})
        dirty_paths_by_cid = {
            str(k): set(v or ()) for k, v in (s2_meta.get("dirty_paths_by_cid") or {}).items()
        }
        report["stage2"] = dict(s2_meta.get("stage2_report") or {})
        report["stage2"]["resumed_from_cache"] = True
        report["stage2"]["isolation_stats"] = iso_stats
        if docs_apache2_module_dirs and not any(
            k.startswith("official:moonbitlang/moonbit-docs#apache2/")
            for k in cand_dir_map
        ):
            print(
                "  [Stage 2] WARNING: Resumed stage2_meta.json predates materialized moonbit-docs "
                "apache2_examples; remove stage2_meta.json & cluster_routing.parquet (or run --no-resume) "
                "to route them into CPT/SFT.",
                flush=True,
            )
        print(
            f"  -> Stage 2 resumed from cache in {time.perf_counter() - t_s2:.1f}s: "
            f"routed={iso_stats['total_routed_candidates']}, clusters={iso_stats['total_clusters']}, "
            f"rl_exclusive={iso_stats['rl_exclusive_cluster_count']}",
            flush=True,
        )
    else:
        stage2_specs: list[dict[str, Any]] = []

        def _register_git_repo_specs(
            rec: SyncedRepoRecord,
            aud: ModuleLicenseAudit,
            *,
            source_type: str,
            prefix: str,
            allow_markdown_only: bool,
        ) -> None:
            rdir = Path(rec.local_dir)
            sub_mods = _discover_moon_modules_in_repo(rdir)
            has_any_mbt = any(True for _ in iter_project_files(rdir, suffixes=(".mbt",)))
            if not sub_mods or not has_any_mbt:
                if not allow_markdown_only:
                    return
                cid = f"{prefix}:{rec.repo}"
                stage2_specs.append(
                    {
                        "kind": "markdown_repo",
                        "dir": str(rdir),
                        "candidate_id": cid,
                        "module_or_repo": rec.repo,
                        "source_type": source_type,
                        "version_or_sha": rec.head_sha,
                        "repo_url": rec.url,
                        "author": rec.repo.split("/", 1)[0],
                        "license_status": aud.status,
                        "spdx_license": aud.normalized_spdx or rec.spdx,
                        "stage_lock": rec.stage_lock,
                    }
                )
                cand_dir_map[cid] = {"kind": "markdown_repo", "dir": str(rdir), "repo": rec.repo}
                return

            for mdir in sub_mods:
                rel_sub = "" if mdir == rdir else mdir.relative_to(rdir).as_posix()
                cid = f"{prefix}:{rec.repo}" if not rel_sub else f"{prefix}:{rec.repo}#{rel_sub}"
                stage2_specs.append(
                    {
                        "kind": "module",
                        "dir": str(mdir),
                        "candidate_id": cid,
                        "module_or_repo": rec.repo,
                        "source_type": source_type,
                        "version_or_sha": rec.head_sha,
                        "repo_url": rec.url,
                        "author": rec.repo.split("/", 1)[0],
                        "license_status": aud.status,
                        "spdx_license": aud.normalized_spdx or rec.spdx,
                        "stage_lock": rec.stage_lock,
                    }
                )
                cand_dir_map[cid] = {
                    "kind": "module",
                    "dir": str(mdir),
                    "repo_root": str(rdir),
                    "repo": rec.repo,
                }

        for rec in official_records:
            if rec.is_docs or rec.repo not in official_audits:
                continue
            _register_git_repo_specs(
                rec,
                official_audits[rec.repo],
                source_type="official_repo",
                prefix="official",
                allow_markdown_only=True,
            )

        for rec in community_records:
            aud = community_audits.get(rec.repo)
            if aud is None or aud.status != "permissive":
                continue
            _register_git_repo_specs(
                rec,
                aud,
                source_type="github_community",
                prefix="gh",
                allow_markdown_only=False,
            )

        for mname in sorted(primary_mc_set):
            aud = mc_audits.get(mname)
            mrec = mc_by_name.get(mname)
            if aud is None or aud.status != "permissive" or mrec is None:
                continue
            udir = Path(mrec["unpacked_dir"])
            cid = f"mc:{mname}@{mrec['version']}"
            stage2_specs.append(
                {
                    "kind": "module",
                    "dir": str(udir),
                    "candidate_id": cid,
                    "module_or_repo": mname,
                    "source_type": "mooncakes",
                    "version_or_sha": str(mrec["version"]),
                    "repo_url": str(mrec["repository"]),
                    "author": mname.split("/", 1)[0],
                    "license_status": aud.status,
                    "spdx_license": aud.normalized_spdx or aud.declared_spdx or "",
                    "stage_lock": "auto",
                }
            )
            cand_dir_map[cid] = {"kind": "module", "dir": str(udir), "repo": mname}

        if verified_docs_list and docs_rec is not None:
            cid_docs = "docs:moonbitlang/moonbit-docs"
            stage2_specs.append(
                {
                    "kind": "docs",
                    "docs": verified_docs_list,
                    "candidate_id": cid_docs,
                    "module_or_repo": "moonbitlang/moonbit-docs",
                    "source_type": "official_docs",
                    "version_or_sha": docs_rec.head_sha,
                    "repo_url": docs_rec.url,
                    "author": "moonbitlang",
                    "license_status": "share_alike",
                    "spdx_license": "CC-BY-SA-4.0",
                    "stage_lock": "docs_cc_by_sa",
                }
            )
            cand_dir_map[cid_docs] = {"kind": "docs", "docs": verified_docs_list}

        if docs_apache2_module_dirs and docs_rec is not None:
            for ex_dir in docs_apache2_module_dirs:
                rel_ex = ex_dir.resolve().relative_to(docs_apache2_root.resolve()).as_posix()
                cid_ex = f"official:moonbitlang/moonbit-docs#apache2/{rel_ex}"
                stage2_specs.append(
                    {
                        "kind": "module",
                        "dir": str(ex_dir),
                        "candidate_id": cid_ex,
                        "module_or_repo": "moonbitlang/moonbit-docs",
                        "source_type": "official_repo",
                        "version_or_sha": docs_rec.head_sha,
                        "repo_url": docs_rec.url,
                        "author": "moonbitlang",
                        "license_status": "permissive",
                        "spdx_license": "Apache-2.0",
                        "stage_lock": "cpt_or_sft",
                    }
                )
                cand_dir_map[cid_ex] = {
                    "kind": "module",
                    "dir": str(ex_dir),
                    "repo": "moonbitlang/moonbit-docs",
                    "skip_repo_prose": True,
                }

        pinned_manifest = getattr(args, "pinned_clusters_manifest", None)
        router_cfg = _build_stage2_router_config(
            pinned_clusters_manifest=Path(pinned_manifest) if pinned_manifest else None,
            rl_mooncakes_cache_dir=rl_mooncakes_cache_dir,
            rl_allowed_external_deps=rl_allowed_external_deps,
            bridge=main_bridge,
        )
        s2_workers = min(max(1, int(getattr(args, "stage2_workers", 2) or 2)), max(1, workers))
        total_specs = len(stage2_specs)
        s2_ckpt_path = checkpoints_dir / "stage2_stream.jsonl"
        if not resume and s2_ckpt_path.exists():
            s2_ckpt_path.unlink()
        s2_done_map = _load_checkpoint_jsonl(s2_ckpt_path) if resume else {}
        s2_ckpt_lock = threading.Lock()

        ordered_s2: list[dict[str, Any] | None] = [None] * total_specs
        s2_pending_work: list[tuple[int, dict[str, Any]]] = []
        for idx, spec in enumerate(stage2_specs):
            cid = str(spec["candidate_id"])
            if cid in s2_done_map:
                ordered_s2[idx] = deserialize_stage2_result(s2_done_map[cid])
            else:
                s2_pending_work.append((idx, spec))

        resumed_s2_count = total_specs - len(s2_pending_work)
        print(
            f"  [Stage 2] Indexed {total_specs} permissive/docs candidate specs in "
            f"{time.perf_counter() - t_s2:.1f}s (resumed={resumed_s2_count}, todo={len(s2_pending_work)}); "
            f"streaming disk->decontam->MinHash (workers={s2_workers})...",
            flush=True,
        )

        if s2_workers > 1 and len(s2_pending_work) >= 8:
            in_flight_limit = max(s2_workers * 2, 8)
            done_cnt = resumed_s2_count
            work_pos = 0
            pending: set[Any] = set()
            with ProcessPoolExecutor(
                max_workers=s2_workers,
                initializer=_init_stage2_stream_worker,
                initargs=(decontam_idx, router_cfg),
            ) as ex:
                while work_pos < len(s2_pending_work) and len(pending) < in_flight_limit:
                    pending.add(ex.submit(_run_stage2_stream_worker, s2_pending_work[work_pos]))
                    work_pos += 1
                while pending:
                    completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in completed:
                        r_idx, r_val = fut.result()
                        ordered_s2[r_idx] = r_val
                        _append_checkpoint_jsonl(s2_ckpt_path, s2_ckpt_lock, serialize_stage2_result(r_val))
                        done_cnt += 1
                        if done_cnt % 200 == 0 or done_cnt == total_specs:
                            print(
                                f"  [Stage 2:stream] {done_cnt}/{total_specs} ({time.perf_counter() - t_s2:.1f}s)",
                                flush=True,
                            )
                        if work_pos < len(s2_pending_work):
                            pending.add(ex.submit(_run_stage2_stream_worker, s2_pending_work[work_pos]))
                            work_pos += 1
        else:
            done_cnt = resumed_s2_count
            for idx, spec in s2_pending_work:
                r_val = _evaluate_stage2_spec_resilient(spec, decontam_idx, router_cfg, main_runner)
                ordered_s2[idx] = r_val
                _append_checkpoint_jsonl(s2_ckpt_path, s2_ckpt_lock, serialize_stage2_result(r_val))
                done_cnt += 1
                if done_cnt % 200 == 0 or done_cnt == total_specs:
                    print(
                        f"  [Stage 2:stream] {done_cnt}/{total_specs} ({time.perf_counter() - t_s2:.1f}s)",
                        flush=True,
                    )

        s2_results = [r for r in ordered_s2 if r is not None]
        reason_counts: Counter[str] = Counter()
        for r in s2_results:
            for rsn in r["reasons"]:
                reason_counts[str(rsn)] += 1
        decontam_payload = {
            "kgram_size": decontam_idx.policy.kgram_size,
            "indexed_holdout_tasks": len(decontam_idx.indexed_task_ids),
            "indexed_alpha_kgrams": len(decontam_idx.alpha_kgram_to_tasks),
            "indexed_high_spec_io_tuples": len(decontam_idx.high_spec_io_to_tasks),
            "blocked_github_repos": sorted(decontam_idx.policy.blocked_github_repos),
            "blocked_mooncakes_modules": sorted(decontam_idx.policy.blocked_mooncakes_modules),
            "total_candidates": len(s2_results),
            "contaminated_candidates": sum(1 for r in s2_results if r["contaminated"]),
            "clean_candidates": sum(1 for r in s2_results if not r["contaminated"]),
            "reason_counts": dict(sorted(reason_counts.items())),
            "results": [r["decontam_dict"] for r in s2_results],
        }
        write_text_lf_nobom(
            reports_dir / "decontam_report.json",
            json.dumps(decontam_payload, ensure_ascii=False, indent=2) + "\n",
        )

        lightweight_routables = [r["routable"] for r in s2_results]
        routing_res = route_candidates(
            lightweight_routables,
            config=router_cfg,
            parquet_output_path=routing_parquet_path,
            summary_json_path=reports_dir / "routing_summary.json",
            max_workers=1,
        )
        iso_stats = verify_cluster_isolation(routing_res)
        dirty_paths_by_cid = {
            str(r["candidate_id"]): set(r["contaminated_rel_paths"]) for r in s2_results
        }
        routed_rows = [r.to_row_dict() for r in routing_res.records]
        report["stage2"] = {
            "elapsed_sec": round(time.perf_counter() - t_s2, 2),
            "total_candidates_evaluated": len(s2_results),
            "candidates_with_any_dirty_file": sum(1 for r in s2_results if r["contaminated"]),
            "excluded_by_router_count": len(routing_res.excluded),
            "excluded_by_router_reasons": dict(Counter(e.reason for e in routing_res.excluded)),
            "isolation_stats": iso_stats,
        }
        write_text_lf_nobom(
            stage2_meta_path,
            json.dumps(
                {
                    "cand_dir_map": cand_dir_map,
                    "dirty_paths_by_cid": {k: sorted(v) for k, v in dirty_paths_by_cid.items() if v},
                    "stage2_report": report["stage2"],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        del s2_results, lightweight_routables, stage2_specs
        gc.collect()
        print(
            f"  -> Stage 2 done in {report['stage2']['elapsed_sec']}s: "
            f"routed={iso_stats['total_routed_candidates']}, clusters={iso_stats['total_clusters']}, "
            f"rl_exclusive={iso_stats['rl_exclusive_cluster_count']}, excluded={len(routing_res.excluded)}",
            flush=True,
        )

    # =========================================================================
    # Stage 3: Multi-Threaded, Checkpointed CPT Corpus Builder
    # =========================================================================
    print(f"[Stage 3] Running multi-threaded CPT Builder (workers={workers})...", flush=True)
    t_s3 = time.perf_counter()
    s3_ckpt_path = checkpoints_dir / "stage3_cpt.jsonl"
    if not resume and s3_ckpt_path.exists():
        s3_ckpt_path.unlink()
    s3_done = _load_checkpoint_jsonl(s3_ckpt_path)
    s3_lock = threading.Lock()
    tls = threading.local()

    cpt_check_timeout = float(getattr(args, "cpt_check_timeout", DEFAULT_CPT_CHECK_TIMEOUT_SEC))

    cpt_cfg = replace(
        load_cpt_builder_config(),
        max_repo_bytes=max(0, int(getattr(args, "max_repo_bytes", 2_097_152))),
        check_timeout_sec=cpt_check_timeout,
        mooncakes_cache_dir=cpt_mooncakes_cache_resolved,
        allowed_external_deps=cpt_allowed_external_deps,
    )

    def _get_thread_cpt_builder() -> CptCorpusBuilder:
        b = getattr(tls, "cpt_builder", None)
        if b is None:
            t_bridge = MbtCoreBridge(repo_root=REPO_ROOT)
            t_runner = ModuleWorkspaceRunner(
                bridge=t_bridge,
                timeout_sec=cpt_cfg.check_timeout_sec,
                mooncakes_cache_dir=cpt_cfg.mooncakes_cache_dir,
                allowed_external_deps=cpt_cfg.allowed_external_deps,
            )
            t_migrator = SafeSyntaxMigrator(bridge=t_bridge)
            b = CptCorpusBuilder(
                config=cpt_cfg, bridge=t_bridge, runner=t_runner, migrator=t_migrator
            )
            tls.cpt_builder = b
        return b

    permissive_cpt_records: list[CptCorpusRecord] = []
    docs_cpt_records: list[CptCorpusRecord] = []
    cpt_tier_counts: Counter[str] = Counter()
    cpt_reject_reasons: Counter[str] = Counter()
    md_doc_outcomes: Counter[str] = Counter()
    accepted_sft_modules: list[tuple[dict[str, Any], Path]] = []

    module_cpt_work: list[tuple[dict[str, Any], dict[str, Any]]] = []
    main_cpt_builder = CptCorpusBuilder(
        config=cpt_cfg,
        bridge=main_bridge,
        runner=main_runner,
        migrator=SafeSyntaxMigrator(bridge=main_bridge),
    )

    for row in routed_rows:
        cid = str(row["candidate_id"])
        allowed = row.get("allowed_stages") or []
        info = cand_dir_map.get(cid)
        if not info:
            continue
        dirty_set = dirty_paths_by_cid.get(cid, set())
        kind = info["kind"]

        if kind == "docs":
            for ditem in info["docs"]:
                if ditem["rel_path"] in dirty_set:
                    continue
                _cfg, drec, drej = main_cpt_builder.build_markdown_document(
                    ditem["rel_path"],
                    ditem["expanded_markdown"],
                    row,
                    doc_type="doc_markdown",
                )
                if drec is not None:
                    docs_cpt_records.append(drec)
                    md_doc_outcomes["docs_cc_by_sa_accepted"] += 1
                else:
                    md_doc_outcomes[f"docs_cc_by_sa_rejected:{drej}"] += 1
            continue

        if "cpt" not in allowed:
            continue

        if kind == "markdown_repo":
            rdir = Path(info["dir"])
            for fp in sorted(iter_project_files(rdir, suffixes=(".mbt.md", ".md"))):
                try:
                    rel_p = fp.resolve().relative_to(rdir.resolve()).as_posix()
                    if rel_p in dirty_set:
                        continue
                    _cfg, mrec, mrej = main_cpt_builder.build_markdown_document(
                        rel_p, read_text_bom_safe(fp), row
                    )
                except Exception:
                    continue
                if mrec is not None:
                    permissive_cpt_records.append(mrec)
                    md_doc_outcomes["permissive_md_accepted"] += 1
                else:
                    md_doc_outcomes[f"permissive_md_rejected:{mrej}"] += 1
            continue

        if kind == "module":
            if cid in s3_done:
                cached = s3_done[cid]
                cpt_tier_counts[str(cached.get("quality_tier") or "rejected")] += 1
                if cached.get("accepted"):
                    for rdict in cached.get("records") or ():
                        permissive_cpt_records.append(deserialize_cpt_record(rdict))
                    if "sft" in allowed:
                        accepted_sft_modules.append((row, Path(info["dir"])))
                else:
                    cpt_reject_reasons[str(cached.get("rejection_reason") or "unknown")] += 1
            else:
                module_cpt_work.append((row, info))

    print(
        f"  -> CPT modules to process: {len(module_cpt_work)} (resumed from checkpoint: {len(s3_done)})",
        flush=True,
    )

    def _process_cpt_module(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        row, info = item
        cid = str(row["candidate_id"])
        mdir = Path(info["dir"])
        mname = str(row.get("module_or_repo") or "")
        is_official = str(row.get("source_type") or "") == "official_repo"
        dirty_set = dirty_paths_by_cid.get(cid, set())
        builder = _get_thread_cpt_builder()

        try:
            if str(row.get("source_type") or "") == "mooncakes" and deps_by_name.get(mname):
                _populate_offline_mooncakes_deps(mdir, mname, all_unpacked_by_name, deps_by_name)

            if dirty_set:
                with tempfile.TemporaryDirectory(prefix="mbcorpus_clean_mod_") as tmp_clean:
                    clean_mdir = Path(tmp_clean) / "mod"
                    shutil.copytree(mdir, clean_mdir, dirs_exist_ok=True)
                    for d_rel in dirty_set:
                        dp = clean_mdir / d_rel
                        if dp.is_file():
                            dp.unlink()
                    recs, cls_res, mod_audit = builder.build_module_from_dir(
                        clean_mdir, row, allow_small_curated=is_official
                    )
            else:
                recs, cls_res, mod_audit = builder.build_module_from_dir(
                    mdir, row, allow_small_curated=is_official
                )
        except Exception as exc:
            payload = {
                "candidate_id": cid,
                "accepted": False,
                "quality_tier": "rejected",
                "rejection_reason": f"exception:{type(exc).__name__}",
                "records": [],
            }
            _append_checkpoint_jsonl(s3_ckpt_path, s3_lock, payload)
            return payload
        finally:
            _cleanup_ephemeral_build_dirs(mdir)

        if not cls_res.accepted:
            payload = {
                "candidate_id": cid,
                "accepted": False,
                "quality_tier": cls_res.quality_tier,
                "rejection_reason": cls_res.rejection_reason or "unknown",
                "records": [],
            }
        elif mod_audit is not None and not mod_audit.accepted:
            payload = {
                "candidate_id": cid,
                "accepted": False,
                "quality_tier": cls_res.quality_tier,
                "rejection_reason": f"module_heuristic:{mod_audit.reason}",
                "records": [],
            }
        else:
            payload = {
                "candidate_id": cid,
                "accepted": True,
                "quality_tier": cls_res.quality_tier,
                "rejection_reason": None,
                "records": [serialize_cpt_record(r) for r in recs],
            }
        _append_checkpoint_jsonl(s3_ckpt_path, s3_lock, payload)
        return payload

    if module_cpt_work:
        done_n = 0
        acc_n = 0
        in_flight_limit = max(workers * 2, 4)
        work_pos = 0
        pending_map: dict[Any, tuple[dict[str, Any], dict[str, Any]]] = {}
        with ThreadPoolExecutor(max_workers=workers) as ex:
            while work_pos < len(module_cpt_work) and len(pending_map) < in_flight_limit:
                item = module_cpt_work[work_pos]
                pending_map[ex.submit(_process_cpt_module, item)] = item
                work_pos += 1
            while pending_map:
                completed, _ = wait(pending_map.keys(), return_when=FIRST_COMPLETED)
                for fut in completed:
                    row, info = pending_map.pop(fut)
                    allowed = row.get("allowed_stages") or []
                    res = fut.result()
                    done_n += 1
                    cpt_tier_counts[str(res["quality_tier"])] += 1
                    if res["accepted"]:
                        acc_n += 1
                        for rdict in res["records"]:
                            permissive_cpt_records.append(deserialize_cpt_record(rdict))
                        if "sft" in allowed:
                            accepted_sft_modules.append((row, Path(info["dir"])))
                    else:
                        cpt_reject_reasons[str(res["rejection_reason"] or "unknown")] += 1
                    if done_n % 25 == 0 or done_n == len(module_cpt_work):
                        print(
                            f"  [Stage 3] {done_n}/{len(module_cpt_work)} done | "
                            f"accepted={acc_n} | total_packs={len(permissive_cpt_records)} | "
                            f"elapsed={time.perf_counter() - t_s3:.1f}s",
                            flush=True,
                        )
                    if work_pos < len(module_cpt_work):
                        item = module_cpt_work[work_pos]
                        pending_map[ex.submit(_process_cpt_module, item)] = item
                        work_pos += 1

    repo_prose_summary: dict[str, Any] = {"skipped": True, "candidates_scanned": 0, "accepted_records": 0}
    if not bool(getattr(args, "skip_repo_prose_cpt", False)):
        if docs_pool is None:
            docs_pool = SnippetSandboxPool(
                pool_dir=out_root / "docs_pool",
                bridge=main_bridge,
                pool_size=min(4, workers),
                test_timeout_sec=15.0,
            )
        repo_prose_records, repo_prose_summary = _collect_repo_prose_cpt_records(
            routed_rows=routed_rows,
            cand_dir_map=cand_dir_map,
            dirty_paths_by_cid=dirty_paths_by_cid,
            excluded_urls=all_excluded_urls,
            sources_config=args.sources_config,
            cpt_builder=main_cpt_builder,
            bridge=main_bridge,
            sandbox_pool=docs_pool,
            ckpt_path=checkpoints_dir / "stage3_repo_prose.jsonl",
            resume=resume,
            decontam_index=decontam_idx,
        )
        permissive_cpt_records.extend(repo_prose_records)
        print(
            f"  -> Stage 3 repo prose CPT: scanned={repo_prose_summary['candidates_scanned']}, "
            f"accepted={repo_prose_summary['accepted_records']}",
            flush=True,
        )

    qa_cfg = QualityAuditConfig()
    permissive_cpt_records, cpt_perm_qa_drops = _filter_cpt_records_for_qa(
        permissive_cpt_records,
        decontam_idx,
        max_single_line_chars=qa_cfg.max_single_line_chars,
    )
    docs_cpt_records, cpt_docs_qa_drops = _filter_cpt_records_for_qa(
        docs_cpt_records,
        decontam_idx,
        max_single_line_chars=qa_cfg.max_single_line_chars,
    )

    cpt_fin = main_cpt_builder.finalize_splits(
        permissive_cpt_records,
        docs_cpt_records,
        parquet_root_dir=parquet_root,
    )
    report["stage3_cpt"] = {
        "elapsed_sec": round(time.perf_counter() - t_s3, 2),
        "module_tier_counts": dict(cpt_tier_counts),
        "module_rejection_reasons": dict(cpt_reject_reasons.most_common(30)),
        "markdown_documents": dict(md_doc_outcomes),
        "repo_prose_docs": repo_prose_summary,
        "pre_finalize_qa_drops_permissive": cpt_perm_qa_drops,
        "pre_finalize_qa_drops_docs": cpt_docs_qa_drops,
        "pre_cap_permissive_packs": len(cpt_fin.permissive_dedup.kept),
        "tokens_before_cap": cpt_fin.permissive_cap.total_tokens_before,
        "tokens_after_cap": cpt_fin.permissive_cap.total_tokens_after,
        "active_clusters": len(cpt_fin.permissive_cap.cluster_shares_after),
        "max_cluster_share_after": round(
            max(cpt_fin.permissive_cap.cluster_shares_after.values(), default=0.0), 6
        ),
        "final_cpt_permissive_records": len(cpt_fin.cpt_permissive),
        "final_cpt_docs_cc_by_sa_records": len(cpt_fin.cpt_docs_cc_by_sa),
        "final_cpt_docs_tokens": sum(r.token_count for r in cpt_fin.cpt_docs_cc_by_sa),
    }
    print(
        f"  -> Stage 3 done in {report['stage3_cpt']['elapsed_sec']}s: "
        f"cpt_permissive={len(cpt_fin.cpt_permissive)} packs ({cpt_fin.permissive_cap.total_tokens_after} toks "
        f"across {len(cpt_fin.permissive_cap.cluster_shares_after)} clusters, max_share={report['stage3_cpt']['max_cluster_share_after']}), "
        f"cpt_docs={len(cpt_fin.cpt_docs_cc_by_sa)}",
        flush=True,
    )

    # =========================================================================
    # Stage 4: Multi-Threaded, Checkpointed SFT Builder
    # =========================================================================
    print(f"[Stage 4] Running multi-threaded SFT Builder on {len(accepted_sft_modules)} verified modules...", flush=True)
    t_s4 = time.perf_counter()
    s4_ckpt_path = checkpoints_dir / "stage4_sft.jsonl"
    if not resume and s4_ckpt_path.exists():
        s4_ckpt_path.unlink()
    s4_done = _load_checkpoint_jsonl(s4_ckpt_path)
    s4_lock = threading.Lock()

    sft_max_getter_ratio = float(
        getattr(args, "sft_max_getter_ratio", DEFAULT_MECHANICAL_GETTER_MAX_RATIO)
    )
    if not (0.0 <= sft_max_getter_ratio <= 1.0):
        raise ValueError(f"--sft-max-getter-ratio must be in [0.0, 1.0], got {sft_max_getter_ratio}")
    sft_synth_undoc = bool(getattr(args, "sft_synthesize_undocumented_spec", False))
    sft_enable_c2t = bool(getattr(args, "sft_enable_code_to_test", False))
    sft_enable_bugfix = bool(getattr(args, "sft_enable_semantic_bugfix", False))
    sft_enable_mbti = bool(getattr(args, "sft_enable_mbti_to_impl", False))
    sft_enable_cfg_mig = bool(getattr(args, "sft_enable_config_migration", False))
    sft_max_bugs_per_file = int(getattr(args, "sft_max_bugs_per_file", 2))
    sft_retry_empty = bool(getattr(args, "sft_retry_empty", False))
    raw_sft_mc_cache = getattr(args, "sft_mooncakes_cache_dir", None) or cpt_mooncakes_cache_dir
    sft_mooncakes_cache_dir = Path(raw_sft_mc_cache).resolve() if raw_sft_mc_cache else None
    raw_sft_allowed = getattr(args, "sft_allowed_external_deps", None)
    sft_allowed_external_deps = (
        parse_allowed_external_deps_arg(raw_sft_allowed)
        if raw_sft_allowed is not None
        else cpt_allowed_external_deps
    )
    rl_exclusive_clusters: frozenset[str] = frozenset(
        str(r.get("repo_cluster_id") or "").strip()
        for r in routed_rows
        if str(r.get("repo_cluster_id") or "").strip()
        and (
            str(r.get("assigned_cluster") or "") == "rl_exclusive_cluster"
            or "rl" in (r.get("allowed_stages") or [])
        )
    )

    sft_pool = SnippetSandboxPool(
        pool_dir=out_root / "sft_pool",
        bridge=main_bridge,
        pool_size=workers,
        test_timeout_sec=15.0,
        mooncakes_cache_dir=sft_mooncakes_cache_dir,
        allowed_external_deps=sft_allowed_external_deps,
    )
    all_sft_records: list[SftRecord] = []
    seen_sft_sha: set[str] = set()
    sft_work: list[tuple[dict[str, Any], Path]] = []
    sft_retried_errors = 0
    sft_retried_empty = 0

    sft_hygiene_totals: dict[str, int] = {
        "mbti_trimmed_count": 0,
        "dropped_over_max_tokens_count": 0,
    }
    for row, mdir in accepted_sft_modules:
        cid = str(row["candidate_id"])
        cached_entry = s4_done.get(cid)
        if cached_entry is not None:
            cached_records = cached_entry.get("records") or ()
            if cached_entry.get("error"):
                sft_retried_errors += 1
                sft_work.append((row, mdir))
                continue
            if sft_retry_empty and len(cached_records) == 0:
                sft_retried_empty += 1
                sft_work.append((row, mdir))
                continue
            for sdict in cached_records:
                sr = deserialize_sft_record(sdict)
                if sr.sha256 not in seen_sft_sha:
                    seen_sft_sha.add(sr.sha256)
                    all_sft_records.append(sr)
            for k, v in (cached_entry.get("hygiene_stats") or {}).items():
                if k in sft_hygiene_totals:
                    sft_hygiene_totals[k] += int(v)
        else:
            sft_work.append((row, mdir))

    print(
        f"  -> SFT modules to process: {len(sft_work)} "
        f"(resumed={len(s4_done) - sft_retried_errors - sft_retried_empty}, "
        f"retried_errors={sft_retried_errors}, retried_empty={sft_retried_empty})",
        flush=True,
    )

    def _get_thread_bridge() -> MbtCoreBridge:
        tb = getattr(tls, "bridge", None)
        if tb is None:
            tb = MbtCoreBridge(repo_root=REPO_ROOT)
            tls.bridge = tb
        return tb

    def _get_thread_module_runner() -> ModuleWorkspaceRunner:
        tr = getattr(tls, "sft_runner", None)
        if tr is None:
            tr = ModuleWorkspaceRunner(
                bridge=_get_thread_bridge(),
                timeout_sec=30.0,
                mooncakes_cache_dir=sft_mooncakes_cache_dir,
                allowed_external_deps=sft_allowed_external_deps,
            )
            tls.sft_runner = tr
        return tr

    def _process_sft_module(item: tuple[dict[str, Any], Path]) -> dict[str, Any]:
        row, mdir = item
        cid = str(row["candidate_id"])
        dirty_set = dirty_paths_by_cid.get(cid, set())
        t_bridge = _get_thread_bridge()
        t_runner = _get_thread_module_runner()
        mod_stats: dict[str, int] = {
            "mbti_trimmed_count": 0,
            "dropped_over_max_tokens_count": 0,
        }
        try:
            sft_bundle = _collect_bounded_sft_bundle(
                mdir, dirty_set, max_mbt_files=int(args.sft_max_files_per_module)
            )
            doc_recs = build_docstring_to_code_pairs(
                row,
                sft_bundle.impl_and_interface_files,
                pool=sft_pool,
                bridge=t_bridge,
                decontam_index=decontam_idx,
                synthesize_spec_when_undocumented=sft_synth_undoc,
                max_sft_tokens=DEFAULT_MAX_SFT_TOKENS,
                max_mbti_tokens=DEFAULT_MAX_MBTI_TOKENS,
                rl_exclusive_clusters=rl_exclusive_clusters,
                stats=mod_stats,
            )
            rep_recs = build_compiler_repair_pairs(
                row,
                sft_bundle.impl_and_interface_files,
                readonly_test_files=sft_bundle.readonly_test_files,
                package_dir=mdir,
                module_runner=t_runner,
                pool=sft_pool,
                bridge=t_bridge,
                decontam_index=decontam_idx,
                max_mutations_per_file=int(args.sft_max_mutations_per_file),
                max_sft_tokens=DEFAULT_MAX_SFT_TOKENS,
                rl_exclusive_clusters=rl_exclusive_clusters,
                stats=mod_stats,
            )
            extra_recs: list[SftRecord] = []
            if sft_enable_c2t and sft_bundle.readonly_test_files:
                extra_recs.extend(
                    build_code_to_test_pairs(
                        row,
                        sft_bundle.impl_and_interface_files,
                        sft_bundle.readonly_test_files,
                        pool=sft_pool,
                        bridge=t_bridge,
                        decontam_index=decontam_idx,
                        max_sft_tokens=DEFAULT_MAX_SFT_TOKENS,
                        rl_exclusive_clusters=rl_exclusive_clusters,
                        stats=mod_stats,
                    )
                )
            if sft_enable_bugfix and sft_bundle.readonly_test_files:
                extra_recs.extend(
                    build_semantic_bugfix_pairs(
                        row,
                        sft_bundle.impl_and_interface_files,
                        sft_bundle.readonly_test_files,
                        pool=sft_pool,
                        rl_exclusive_clusters=rl_exclusive_clusters,
                        package_dir=mdir,
                        module_runner=t_runner,
                        bridge=t_bridge,
                        decontam_index=decontam_idx,
                        max_bugs_per_file=sft_max_bugs_per_file,
                        max_sft_tokens=DEFAULT_MAX_SFT_TOKENS,
                        stats=mod_stats,
                    )
                )
            if sft_enable_mbti:
                extra_recs.extend(
                    build_mbti_to_impl_pairs(
                        row,
                        sft_bundle.impl_and_interface_files,
                        pool=sft_pool,
                        bridge=t_bridge,
                        decontam_index=decontam_idx,
                        max_sft_tokens=DEFAULT_MAX_SFT_TOKENS,
                        max_mbti_tokens=DEFAULT_MAX_MBTI_TOKENS,
                        rl_exclusive_clusters=rl_exclusive_clusters,
                        stats=mod_stats,
                    )
                )
            if sft_enable_cfg_mig:
                legacy_cfgs = _collect_legacy_config_files_for_sft(mdir, dirty_set)
                if legacy_cfgs:
                    extra_recs.extend(
                        build_config_migration_pairs(
                            row,
                            legacy_cfgs,
                            pool=sft_pool,
                            bridge=t_bridge,
                            decontam_index=decontam_idx,
                            max_sft_tokens=DEFAULT_MAX_SFT_TOKENS,
                            rl_exclusive_clusters=rl_exclusive_clusters,
                            stats=mod_stats,
                        )
                    )
            payload = {
                "candidate_id": cid,
                "records": [serialize_sft_record(sr) for sr in (*doc_recs, *rep_recs, *extra_recs)],
                "hygiene_stats": mod_stats,
            }
        except Exception as exc:
            payload = {
                "candidate_id": cid,
                "error": f"{type(exc).__name__}: {exc}",
                "records": [],
                "hygiene_stats": mod_stats,
            }
        _append_checkpoint_jsonl(s4_ckpt_path, s4_lock, payload)
        return payload

    if sft_work:
        done_n = 0
        in_flight_limit = max(workers * 2, 4)
        work_pos = 0
        pending_sft: set[Any] = set()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            while work_pos < len(sft_work) and len(pending_sft) < in_flight_limit:
                pending_sft.add(ex.submit(_process_sft_module, sft_work[work_pos]))
                work_pos += 1
            while pending_sft:
                completed, pending_sft = wait(pending_sft, return_when=FIRST_COMPLETED)
                for fut in completed:
                    res = fut.result()
                    done_n += 1
                    for sdict in res.get("records") or ():
                        sr = deserialize_sft_record(sdict)
                        if sr.sha256 not in seen_sft_sha:
                            seen_sft_sha.add(sr.sha256)
                            all_sft_records.append(sr)
                    for k, v in (res.get("hygiene_stats") or {}).items():
                        if k in sft_hygiene_totals:
                            sft_hygiene_totals[k] += int(v)
                    if done_n % 25 == 0 or done_n == len(sft_work):
                        print(
                            f"  [Stage 4] {done_n}/{len(sft_work)} modules | "
                            f"sft_records={len(all_sft_records)} | elapsed={time.perf_counter() - t_s4:.1f}s",
                            flush=True,
                        )
                    if work_pos < len(sft_work):
                        pending_sft.add(ex.submit(_process_sft_module, sft_work[work_pos]))
                        work_pos += 1

    clean_sft_records: list[SftRecord] = []
    sft_dropped_l4 = 0
    for sr in all_sft_records:
        l4_issues = _audit_sft_record_layer4(sr.to_dict())
        if any(l4_issues.values()):
            sft_dropped_l4 += 1
            continue
        clean_sft_records.append(sr)
    all_sft_records, getter_ds_stats = downsample_mechanical_getters(
        clean_sft_records,
        max_ratio=sft_max_getter_ratio,
        max_lines=DEFAULT_MECHANICAL_GETTER_MAX_LINES,
    )
    sft_hygiene_totals.update(getter_ds_stats)

    sft_verify = verify_sft_records(all_sft_records, sft_pool, max_workers=workers)
    write_sft_parquet(all_sft_records, parquet_root / "sft_permissive" / "train-00000-of-00001.parquet")
    report["stage4_sft"] = {
        "elapsed_sec": round(time.perf_counter() - t_s4, 2),
        "eligible_modules_entered": len(accepted_sft_modules),
        "retried_errors": sft_retried_errors,
        "retried_empty": sft_retried_empty,
        "max_getter_ratio": sft_max_getter_ratio,
        "dropped_layer4_antipattern": sft_dropped_l4,
        "hygiene_stats": dict(sft_hygiene_totals),
        "total_sft_records": len(all_sft_records),
        "verify_summary": sft_verify,
    }
    print(
        f"  -> Stage 4 done in {report['stage4_sft']['elapsed_sec']}s: "
        f"sft_records={len(all_sft_records)} ({sft_verify['task_type_counts']})",
        flush=True,
    )

    # =========================================================================
    # Stage 5: Multi-Threaded, Checkpointed RLVR Task Builder
    # =========================================================================
    rl_rows = [
        r
        for r in routed_rows
        if str(r.get("assigned_cluster") or "") == "rl_exclusive_cluster"
        and "rl" in (r.get("allowed_stages") or [])
    ]
    print(f"[Stage 5] Running multi-threaded RLVR Builder on {len(rl_rows)} RL-exclusive modules...", flush=True)
    t_s5 = time.perf_counter()
    s5_ckpt_path = checkpoints_dir / "stage5_rlvr.jsonl"
    if not resume and s5_ckpt_path.exists():
        s5_ckpt_path.unlink()
    s5_done = _load_checkpoint_jsonl(s5_ckpt_path)
    s5_lock = threading.Lock()

    rl_enable_bugfix = bool(getattr(args, "rl_enable_bugfix", False))
    rl_max_bugfix_per_cand = int(getattr(args, "rl_max_bugfix_tasks_per_candidate", 3))
    rl_enable_two_bug = not bool(getattr(args, "rl_disable_two_bug_composition", False))

    rl_pool = SnippetSandboxPool(
        pool_dir=out_root / "rl_pool",
        bridge=main_bridge,
        pool_size=workers,
        test_timeout_sec=15.0,
        mooncakes_cache_dir=rl_mooncakes_cache_dir,
        allowed_external_deps=rl_allowed_external_deps,
    )
    admitted_rl_tasks: list[RlvrTaskRecord] = []
    seen_rl_sha: set[str] = set()
    seen_rl_id: set[str] = set()
    rl_dropped_dups = 0
    rl_reject_reasons: Counter[str] = Counter()
    rl_work: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def _add_rl_task_dedup(task: RlvrTaskRecord) -> None:
        nonlocal rl_dropped_dups
        # Hard Redline: Bug-Fix RLVR tasks are strictly forbidden in frozen `rl_val`.
        if task.data_source == RLVR_BUGFIX_DATA_SOURCE and task.rl_subsplit != "rl_train":
            raise ValueError(
                f"Invariant violation: Bug-Fix RLVR task {task.id!r} attempted to enter {task.rl_subsplit!r}"
            )
        if task.sha256 in seen_rl_sha or task.id in seen_rl_id:
            rl_dropped_dups += 1
            return
        seen_rl_sha.add(task.sha256)
        seen_rl_id.add(task.id)
        admitted_rl_tasks.append(task)

    for r_row in rl_rows:
        cid = str(r_row["candidate_id"])
        info = cand_dir_map.get(cid)
        if not info or info["kind"] != "module":
            continue
        if cid in s5_done:
            cached = s5_done[cid]
            for tdict in cached.get("tasks") or ():
                _add_rl_task_dedup(deserialize_rlvr_record(tdict))
            for rsn, cnt in (cached.get("rejections") or {}).items():
                rl_reject_reasons[str(rsn)] += int(cnt)
        else:
            rl_work.append((r_row, info))

    print(f"  -> RLVR modules to process: {len(rl_work)} (resumed: {len(s5_done)})", flush=True)

    def _process_rl_module(item: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        r_row, info = item
        cid = str(r_row["candidate_id"])
        dirty_set = dirty_paths_by_cid.get(cid, set())
        t_bridge = _get_thread_bridge()
        # Strict boundary: Bug-Fix RLVR is enabled ONLY for `rl_train` candidates (never `rl_val`).
        allow_bugfix_here = rl_enable_bugfix and str(r_row.get("rl_subsplit") or "") == "rl_train"
        try:
            clean_cfiles = [
                cf for cf in _collect_candidate_files(Path(info["dir"])) if cf.rel_path not in dirty_set
            ]
            b_res = build_rlvr_tasks_for_candidate(
                r_row,
                clean_cfiles,
                pool=rl_pool,
                bridge=t_bridge,
                max_tasks_per_candidate=int(args.rl_max_tasks_per_candidate),
                enable_multi_fn_fallback=not bool(getattr(args, "rl_disable_multi_fn_fallback", False)),
                round_robin_by_file=not bool(getattr(args, "rl_no_round_robin", False)),
                allowed_external_deps=rl_allowed_external_deps,
                enable_bugfix_tasks=allow_bugfix_here,
                max_bugfix_tasks_per_candidate=rl_max_bugfix_per_cand if allow_bugfix_here else 0,
                enable_two_bug_composition=rl_enable_two_bug,
            )
            rej_counts = dict(Counter(rej.reason for rej in b_res.rejected))
            payload = {
                "candidate_id": cid,
                "tasks": [serialize_rlvr_record(t) for t in b_res.tasks],
                "rejections": rej_counts,
            }
        except Exception as exc:
            payload = {
                "candidate_id": cid,
                "tasks": [],
                "rejections": {f"exception:{type(exc).__name__}": 1},
            }
        _append_checkpoint_jsonl(s5_ckpt_path, s5_lock, payload)
        return payload

    if rl_work:
        done_n = 0
        in_flight_limit = max(workers * 2, 4)
        work_pos = 0
        pending_rl: set[Any] = set()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            while work_pos < len(rl_work) and len(pending_rl) < in_flight_limit:
                pending_rl.add(ex.submit(_process_rl_module, rl_work[work_pos]))
                work_pos += 1
            while pending_rl:
                completed, pending_rl = wait(pending_rl, return_when=FIRST_COMPLETED)
                for fut in completed:
                    res = fut.result()
                    done_n += 1
                    for tdict in res.get("tasks") or ():
                        _add_rl_task_dedup(deserialize_rlvr_record(tdict))
                    for rsn, cnt in (res.get("rejections") or {}).items():
                        rl_reject_reasons[str(rsn)] += int(cnt)
                    if done_n % 20 == 0 or done_n == len(rl_work):
                        print(
                            f"  [Stage 5] {done_n}/{len(rl_work)} RL modules | "
                            f"admitted_rl={len(admitted_rl_tasks)} | elapsed={time.perf_counter() - t_s5:.1f}s",
                            flush=True,
                        )
                    if work_pos < len(rl_work):
                        pending_rl.add(ex.submit(_process_rl_module, rl_work[work_pos]))
                        work_pos += 1

    write_rlvr_parquet(admitted_rl_tasks, parquet_root / "rl_verifiable" / "train-00000-of-00001.parquet")

    seam_checks: list[dict[str, Any]] = []
    with RlvrRewardVerifier(
        config=RewardVerifierConfig(
            pool_size=min(4, workers),
            test_timeout_sec=15.0,
            mooncakes_cache_dir=rl_mooncakes_cache_dir,
            allowed_external_deps=rl_allowed_external_deps,
        )
    ) as verifier:
        for task in admitted_rl_tasks[:5]:
            gt = task.reward_model["ground_truth"]
            ref_score = compute_score(
                task.data_source, f"```moonbit\n{task.reference_solution}\n```", gt, verifier=verifier
            )
            cheat_score = compute_score(
                task.data_source, '```moonbit\npub fn x() -> Unit { abort("cheat") }\n```', gt, verifier=verifier
            )
            seam_checks.append(
                {
                    "task_id": task.id,
                    "rl_subsplit": task.rl_subsplit,
                    "ref_score": ref_score,
                    "cheat_score": cheat_score,
                }
            )

    rl_subsplits = Counter(t.rl_subsplit for t in admitted_rl_tasks)
    rl_data_sources = Counter(t.data_source for t in admitted_rl_tasks)
    report["stage5_rlvr"] = {
        "elapsed_sec": round(time.perf_counter() - t_s5, 2),
        "rl_exclusive_modules_entered": len(rl_rows),
        "dropped_duplicate_sha256": rl_dropped_dups,
        "admitted_rlvr_tasks_total": len(admitted_rl_tasks),
        "admitted_by_subsplit": dict(rl_subsplits),
        "admitted_by_data_source": dict(rl_data_sources),
        "rl_enable_bugfix": rl_enable_bugfix,
        "rl_mooncakes_cache_dir": str(rl_mooncakes_cache_dir) if rl_mooncakes_cache_dir else None,
        "rejection_reason_counts": dict(rl_reject_reasons.most_common(20)),
        "reward_server_seam_checks": seam_checks,
    }
    print(
        f"  -> Stage 5 done in {report['stage5_rlvr']['elapsed_sec']}s: "
        f"admitted_rl={len(admitted_rl_tasks)} ({dict(rl_subsplits)})",
        flush=True,
    )

    # =========================================================================
    # Stage 6: Strict 5-Layer QA Audit, HF Staging & Optional Private Upload
    # =========================================================================
    print("[Stage 6] Running strict 5-Layer QA Audit & HF Staging...", flush=True)
    t_s6 = time.perf_counter()
    prod_qa = build_quality_report(
        cpt_permissive=cpt_fin.cpt_permissive,
        cpt_docs_cc_by_sa=cpt_fin.cpt_docs_cc_by_sa,
        sft_permissive=all_sft_records,
        rl_verifiable=admitted_rl_tasks,
        upstream_filter_summary={
            "sft_mbti_trimmed_count": int(sft_hygiene_totals.get("mbti_trimmed_count", 0)),
            "sft_dropped_over_max_tokens_count": int(
                sft_hygiene_totals.get("dropped_over_max_tokens_count", 0)
            ),
            "sft_mechanical_getter_total_before": int(
                sft_hygiene_totals.get("mechanical_getter_total_before", 0)
            ),
            "sft_mechanical_getter_kept": int(
                sft_hygiene_totals.get("mechanical_getter_kept", 0)
            ),
            "sft_mechanical_getter_downsampled_count": int(
                sft_hygiene_totals.get("mechanical_getter_downsampled_count", 0)
            ),
            "sft_dropped_layer4_antipattern": int(sft_dropped_l4),
        },
        decontam_index=decontam_idx,
        config=QualityAuditConfig(),
    )
    write_quality_report(reports_dir / "quality_report.json", prod_qa)
    write_spot_check_markdown(
        reports_dir / "spot_check_samples.md",
        cpt_permissive=cpt_fin.cpt_permissive,
        cpt_docs_cc_by_sa=cpt_fin.cpt_docs_cc_by_sa,
        sft_permissive=all_sft_records,
        rl_verifiable=admitted_rl_tasks,
    )

    if staging_dir.exists():
        force_rmtree(staging_dir)
    staged_res = stage_huggingface_dataset(
        staging_dir,
        cpt_permissive=cpt_fin.cpt_permissive,
        cpt_docs_cc_by_sa=cpt_fin.cpt_docs_cc_by_sa,
        sft_permissive=all_sft_records,
        rl_verifiable=admitted_rl_tasks,
        license_audits=all_license_audits,
        decontam_index=decontam_idx,
        external_reports_dir=reports_dir,
        config=HfStagingConfig(verify_after_write=True),
        mooncakes_cache_dir=rl_mooncakes_cache_dir,
        allowed_external_deps=rl_allowed_external_deps,
        bridge=main_bridge,
    )
    ver = staged_res.verification or verify_local_hf_staging(staging_dir)

    pub_info: dict[str, Any] | None = None
    if args.hf_repo_id:
        pub = publish_to_huggingface(
            staging_dir,
            args.hf_repo_id,
            private=not bool(args.public),
            commit_message="Upload full-scale verified MoonBit 1.0 training corpus",
        )
        pub_info = pub.to_dict()

    report["stage6_qa_and_staging"] = {
        "elapsed_sec": round(time.perf_counter() - t_s6, 2),
        "passed_static_gates": prod_qa.passed_static_gates,
        "violations": list(prod_qa.violations),
        "polars_row_counts": ver.polars_row_counts,
        "hf_datasets_row_counts": ver.hf_row_counts,
        "offline_mooncakes_bundle_path": (
            str(staged_res.offline_mooncakes_bundle_path)
            if staged_res.offline_mooncakes_bundle_path is not None
            else None
        ),
        "offline_mooncakes_manifest_path": (
            str(staged_res.offline_mooncakes_manifest_path)
            if staged_res.offline_mooncakes_manifest_path is not None
            else None
        ),
        "publish_result": pub_info,
    }
    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)

    write_text_lf_nobom(
        out_root / "harvest_report.json",
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
    )
    print(
        f"[DONE Full Harvest] Total={report['total_elapsed_sec']}s | "
        f"passed_static_gates={prod_qa.passed_static_gates} | rows={ver.hf_row_counts}",
        flush=True,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_full_harvest(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
