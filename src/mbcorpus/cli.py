"""Unified CLI entrypoint (`mbcorpus`) for moonbit-corpus."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys

from mbcorpus import __version__
from mbcorpus.io_utils import read_text_bom_safe
from mbcorpus.mbt_bridge import (
    MbtCoreBridge,
    detect_live_toolchain_versions,
    find_moon_binaries,
)
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.mooncakes_deps import parse_allowed_external_deps_arg
from mbcorpus.toolchain.win_job import run_bounded_subprocess


def _parse_allowed_external_deps_arg(raw_values: list[str] | None) -> frozenset[str] | None:
    if not raw_values:
        return None
    deps: set[str] = set()
    for item in raw_values:
        parsed = parse_allowed_external_deps_arg(str(item))
        if parsed:
            deps.update(parsed)
    return frozenset(deps) if deps else None


def _cmd_doctor(_args: argparse.Namespace) -> int:
    moon_bin, moonrun_bin = find_moon_binaries()
    ver = run_bounded_subprocess([str(moon_bin), "version", "--all"], timeout_sec=10.0)
    live_versions = detect_live_toolchain_versions(use_cache=False)
    bridge = MbtCoreBridge()
    wasm_path = bridge.ensure_built()
    report = {
        "mbcorpus_version": __version__,
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "moon_bin": str(moon_bin),
        "moonrun_bin": str(moonrun_bin),
        "moon_version": ver.stdout.strip(),
        "moonc_version": live_versions.get("moonc_version", ""),
        "toolchain_versions": live_versions,
        "mbt_core_wasm": str(wasm_path),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_analyze_file(args: argparse.Namespace) -> int:
    target = Path(args.path).resolve()
    bridge = MbtCoreBridge()
    res = bridge.analyze_source(target.name, read_text_bom_safe(target))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_inspect_module(args: argparse.Namespace) -> int:
    mc_dir = (
        Path(args.mooncakes_cache_dir).resolve()
        if getattr(args, "mooncakes_cache_dir", "")
        else None
    )
    allowed_deps = _parse_allowed_external_deps_arg(getattr(args, "allowed_external_deps", None))
    runner = ModuleWorkspaceRunner(
        mooncakes_cache_dir=mc_dir,
        allowed_external_deps=allowed_deps,
    )
    res = runner.check_module(Path(args.dir), deny_warn=not args.allow_warn, frozen=not args.unfrozen)
    payload = {
        "module_dir": str(res.module_dir),
        "quarantined": res.quarantined,
        "quarantine_reasons": res.quarantine_reasons,
        "passed": res.passed,
        "target_used": res.target_used,
        "returncode": res.returncode,
        "timed_out": res.timed_out,
        "module_report": res.module_report,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if res.passed else 1


def _cmd_audit_corpus(args: argparse.Namespace) -> int:
    try:
        audit_mod = importlib.import_module("mbcorpus.quality.audit_report")
    except ModuleNotFoundError as exc:
        msg = {
            "ok": False,
            "error": f"Stage 6 quality audit module unavailable ({exc}). Ensure mbcorpus.quality.audit_report is installed.",
        }
        print(json.dumps(msg, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    parquet_dir = Path(args.parquet_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    proxy_report_path = Path(args.proxy_report).resolve() if getattr(args, "proxy_report", "") else None
    report = audit_mod.audit_corpus_directory(
        parquet_dir=parquet_dir,
        output_dir=output_dir,
        seed=int(args.seed),
        proxy_report_path=proxy_report_path,
    )
    if hasattr(report, "passed_static_gates"):
        passed = bool(report.passed_static_gates)
    elif isinstance(report, dict) and "passed_static_gates" in report:
        passed = bool(report["passed_static_gates"])
    elif isinstance(report, dict) and "passed" in report:
        passed = bool(report["passed"])
    else:
        raise TypeError(
            f"audit_corpus_directory returned unexpected object without passed_static_gates: {type(report)!r}"
        )

    payload = (
        report.to_dict()
        if hasattr(report, "to_dict") and callable(report.to_dict)
        else (report if isinstance(report, dict) else {"passed_static_gates": passed, "output_dir": str(output_dir)})
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if passed else 1


def _cmd_export_hf(args: argparse.Namespace) -> int:
    try:
        export_mod = importlib.import_module("mbcorpus.export.hf_exporter")
    except ModuleNotFoundError as exc:
        msg = {
            "ok": False,
            "error": f"Stage 6 HF exporter module unavailable ({exc}). Ensure mbcorpus.export.hf_exporter is installed.",
        }
        print(json.dumps(msg, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    staging_dir = Path(args.staging_dir).resolve()
    parquet_dir = Path(args.parquet_dir).resolve() if getattr(args, "parquet_dir", "") else None
    proxy_report_path = Path(args.proxy_report).resolve() if getattr(args, "proxy_report", "") else None
    private = not bool(args.public)
    clean_repo_id = str(args.repo_id or "").strip()
    if not args.dry_run and not clean_repo_id:
        print(
            json.dumps(
                {"ok": False, "error": "--repo-id is required when publishing without --dry-run"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2

    mc_dir = (
        Path(args.mooncakes_cache_dir).resolve()
        if getattr(args, "mooncakes_cache_dir", "")
        else None
    )
    allowed_deps = _parse_allowed_external_deps_arg(getattr(args, "allowed_external_deps", None))
    export_kwargs: dict[str, object] = {
        "staging_dir": staging_dir,
        "parquet_dir": parquet_dir,
        "repo_id": clean_repo_id or None,
        "private": private,
        "dry_run": bool(args.dry_run),
        "proxy_report_path": proxy_report_path,
    }
    if mc_dir is not None:
        export_kwargs["mooncakes_cache_dir"] = mc_dir
    if allowed_deps is not None:
        export_kwargs["allowed_external_deps"] = allowed_deps
    result = export_mod.export_and_publish_hf_dataset(**export_kwargs)
    payload = (
        result.to_dict()
        if hasattr(result, "to_dict") and callable(result.to_dict)
        else dict(result)
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if bool(payload.get("ok", False)) else 1


def _cmd_proxy_eval(args: argparse.Namespace) -> int:
    from mbcorpus.export.proxy_eval import (
        HfPeftTrlProxyRunner,
        ProxyTrainingConfig,
        run_demo_sandbox_ablation,
    )
    from mbcorpus.io_utils import read_jsonl

    out_dir = Path(args.output_dir).resolve()
    if args.demo_sandbox:
        verdict = run_demo_sandbox_ablation(out_dir)
    else:
        replay_texts: list[str] = []
        if getattr(args, "replay_jsonl", ""):
            for row in read_jsonl(Path(args.replay_jsonl).resolve()):
                if row.get("text"):
                    replay_texts.append(str(row["text"]))

        holdout_cfg = (
            Path(args.holdout_config).resolve()
            if getattr(args, "holdout_config", "")
            else None
        )
        cfg = ProxyTrainingConfig(
            base_model=args.base_model,
            lora_r=int(getattr(args, "lora_r", 16)),
            lora_alpha=int(getattr(args, "lora_alpha", 32)),
            cpt_max_steps=args.cpt_max_steps,
            cpt_filter_tier=getattr(args, "cpt_filter_tier", None),
            cpt_anneal_steps=int(getattr(args, "cpt_anneal_steps", 0)),
            cpt_anneal_learning_rate=getattr(args, "cpt_anneal_learning_rate", None),
            cpt_anneal_scheduler=str(getattr(args, "cpt_anneal_scheduler", "linear")),
            cpt_anneal_tier=str(getattr(args, "cpt_anneal_tier", "tier1_verified")),
            cpt_anneal_include_docs=bool(getattr(args, "cpt_anneal_include_docs", False)),
            cpt_anneal_replay_ratio=getattr(args, "cpt_anneal_replay_ratio", None),
            cpt_anneal_fim_rate=getattr(args, "cpt_anneal_fim_rate", None),
            sft_max_steps=args.sft_max_steps,
            rlvr_max_steps=args.rlvr_max_steps,
            learning_rate=float(getattr(args, "learning_rate", 2e-4)),
            rlvr_learning_rate=float(getattr(args, "rlvr_learning_rate", 5e-6)),
            per_device_train_batch_size=int(getattr(args, "per_device_train_batch_size", 2)),
            gradient_accumulation_steps=int(getattr(args, "gradient_accumulation_steps", 4)),
            replay_ratio=float(args.replay_ratio),
            fim_rate=float(args.fim_rate),
            bf16=not bool(args.no_bf16),
            fp16=not bool(getattr(args, "no_fp16", False)),
            load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
            grpo_load_in_4bit=bool(getattr(args, "grpo_load_in_4bit", False)),
            grpo_optim=getattr(args, "grpo_optim", None),
            grpo_grad_accum=getattr(args, "grpo_grad_accum", None),
            grpo_loss_type=str(getattr(args, "grpo_loss_type", "grpo")),
            grpo_beta=getattr(args, "grpo_beta", None),
            grpo_num_iterations=int(getattr(args, "grpo_num_iterations", 1)),
            grpo_epsilon=getattr(args, "grpo_epsilon", None),
            grpo_epsilon_high=getattr(args, "grpo_epsilon_high", None),
            grpo_scale_rewards=getattr(args, "grpo_scale_rewards", None),
            grpo_mask_truncated_completions=bool(
                getattr(args, "grpo_mask_truncated_completions", False)
            ),
            grpo_cast_lm_head_to_fp32=bool(getattr(args, "grpo_cast_lm_head_to_fp32", False)),
            grpo_filter_zero_std_groups=bool(
                getattr(args, "grpo_filter_zero_std_groups", False)
            ),
            rl_pass_rate_manifest=(
                Path(args.rl_pass_rate_manifest)
                if getattr(args, "rl_pass_rate_manifest", None)
                else None
            ),
            rl_min_pass_rate=getattr(args, "rl_min_pass_rate", None),
            rl_max_pass_rate=getattr(args, "rl_max_pass_rate", None),
            gradient_checkpointing=bool(getattr(args, "gradient_checkpointing", False)),
            max_eval_tasks=getattr(args, "max_eval_tasks", None),
            eval_batch_size=int(getattr(args, "eval_batch_size", 16)),
            eval_num_samples=int(getattr(args, "eval_num_samples", 1)),
            eval_temperature=float(getattr(args, "eval_temperature", 0.0)),
            use_vllm_eval=not bool(getattr(args, "no_vllm_eval", False)),
            vllm_gpu_memory_utilization=float(getattr(args, "vllm_gpu_memory_utilization", 0.75)),
            vllm_enforce_eager=bool(getattr(args, "vllm_enforce_eager", False)),
            use_vllm_grpo=bool(getattr(args, "use_vllm_grpo", False)),
            grpo_vllm_mode=str(getattr(args, "grpo_vllm_mode", "colocate")),
            grpo_vllm_gpu_memory_utilization=float(
                getattr(args, "grpo_vllm_gpu_memory_utilization", 0.35)
            ),
            max_seq_length=int(getattr(args, "max_seq_length", 2048)),
            max_new_tokens=int(getattr(args, "max_new_tokens", 512)),
            grpo_max_completion_length=getattr(args, "grpo_max_completion_length", None),
            pack_cpt_sequences=not bool(getattr(args, "no_pack_cpt", False)),
            grpo_num_generations=int(getattr(args, "grpo_num_generations", 4)),
            skip_cpt=bool(getattr(args, "skip_cpt", False)),
            baseline_use_chat_template=bool(getattr(args, "baseline_use_chat_template", False)),
            merge_cpt_before_sft=bool(getattr(args, "merge_cpt_before_sft", False)),
            merged_cache_dir=(
                Path(args.merged_cache_dir)
                if getattr(args, "merged_cache_dir", None)
                else None
            ),
            merge_lora_scale=float(getattr(args, "merge_lora_scale", 1.0)),
            disable_liger=bool(getattr(args, "disable_liger", False)),
            enable_thinking=getattr(args, "enable_thinking", None),
            sft_replay_jsonl=(
                Path(args.sft_replay_jsonl)
                if getattr(args, "sft_replay_jsonl", None)
                else None
            ),
            sft_replay_ratio=float(getattr(args, "sft_replay_ratio", 0.0)),
            save_steps=int(getattr(args, "save_steps", 0)),
            cpt_save_steps=getattr(args, "cpt_save_steps", None),
            sft_save_steps=getattr(args, "sft_save_steps", None),
            rlvr_save_steps=getattr(args, "rlvr_save_steps", None),
            save_total_limit=int(getattr(args, "save_total_limit", 2)),
            resume=not bool(getattr(args, "no_resume", False)),
            skip_post_train_decontam=bool(getattr(args, "skip_post_train_decontam", False)),
            sandbox_pool_size=int(getattr(args, "sandbox_pool_size", 0)),
            mooncakes_cache_dir=(
                Path(args.mooncakes_cache_dir)
                if getattr(args, "mooncakes_cache_dir", None)
                else None
            ),
            allowed_external_deps=(
                tuple(sorted(parsed_allowed))
                if (
                    parsed_allowed := _parse_allowed_external_deps_arg(
                        getattr(args, "allowed_external_deps", None)
                    )
                )
                is not None
                else None
            ),
            seed=args.seed,
        )
        runner = HfPeftTrlProxyRunner(config=cfg)
        if bool(getattr(args, "baseline_only", False)):
            metrics = runner.run_baseline(
                staging_dir=Path(args.staging_dir),
                output_dir=out_dir,
                holdout_config_path=holdout_cfg,
            )
            payload = {
                "mode": "baseline_only",
                "base_model": args.base_model,
                "metrics": metrics.to_dict(),
                "markdown_report": str(out_dir / "baseline_table.md"),
                "json_report": str(out_dir / "baseline_report.json"),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        verdict = runner.run(
            staging_dir=Path(args.staging_dir),
            output_dir=out_dir,
            holdout_config_path=holdout_cfg,
            replay_texts=replay_texts,
        )

    payload = {
        "passed": verdict.passed,
        "passed_all_gates": verdict.passed,
        "final_stage": verdict.final_stage,
        "net_compile_at_1_gain": verdict.net_compile_at_1_gain,
        "net_pass_at_1_gain": verdict.net_pass_at_1_gain,
        "contamination_anomaly_detected": verdict.contamination_anomaly_detected,
        "markdown_report": str(out_dir / "proxy_ablation_table.md"),
        "json_report": str(out_dir / "proxy_ablation_report.json"),
        "failure_reasons": list(verdict.failure_reasons),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if verdict.passed else 1


def _cmd_build_dedup_index(args: argparse.Namespace) -> int:
    from mbcorpus.quality.precheck import build_precheck_index

    parquet_dir = Path(args.parquet_dir).resolve() if getattr(args, "parquet_dir", "") else None
    manifests_dir = Path(args.manifests_dir).resolve() if getattr(args, "manifests_dir", "") else None
    raw_dirs = [Path(p).resolve() for p in (getattr(args, "raw_dir", None) or []) if str(p).strip()]
    sources_yaml = Path(args.sources_yaml).resolve() if getattr(args, "sources_yaml", "") else None
    holdout_yaml = Path(args.holdout_yaml).resolve() if getattr(args, "holdout_yaml", "") else None
    output_path = Path(args.output).resolve()

    idx = build_precheck_index(
        parquet_dir=parquet_dir,
        manifests_dir=manifests_dir,
        raw_dirs=raw_dirs,
        sources_yaml=sources_yaml,
        holdout_yaml=holdout_yaml,
    )
    saved = idx.save(output_path)
    payload = {
        "ok": True,
        "output": str(saved),
        "size_bytes": saved.stat().st_size,
        "stats": idx.stats,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_precheck_incoming(args: argparse.Namespace) -> int:
    from mbcorpus.quality.precheck import (
        PrecheckIndex,
        precheck_incoming_bundle,
        precheck_sources_yaml,
        render_precheck_markdown,
    )

    index = PrecheckIndex.load(Path(args.index).resolve())
    results = []
    allow_upgrade = bool(getattr(args, "allow_version_upgrade", False))
    routing_path = (
        Path(args.cluster_routing).resolve()
        if getattr(args, "cluster_routing", "")
        else None
    )
    target_stage = str(getattr(args, "target_stage", "auto") or "auto")
    holdout_yaml = (
        Path(args.holdout_yaml).resolve()
        if getattr(args, "holdout_yaml", "")
        else None
    )

    if getattr(args, "sources_yaml", ""):
        results.extend(
            precheck_sources_yaml(
                Path(args.sources_yaml).resolve(),
                index,
                licenses_yaml=Path(args.licenses_yaml).resolve() if getattr(args, "licenses_yaml", "") else None,
                allow_version_upgrade=allow_upgrade,
                cluster_routing_path=routing_path,
                target_stage="cpt_cluster" if target_stage == "auto" else target_stage,
            )
        )
    if getattr(args, "incoming_dir", ""):
        results.extend(
            precheck_incoming_bundle(
                Path(args.incoming_dir).resolve(),
                index,
                fork_ratio_threshold=float(args.fork_threshold),
                allow_version_upgrade=allow_upgrade,
                cluster_routing_path=routing_path,
                target_stage=target_stage,
                holdout_yaml=holdout_yaml,
            )
        )

    accepted = [r for r in results if r.status in ("accept", "accept_partial", "accept_upgrade")]
    rejected = [r for r in results if r.status == "reject"]
    payload = {
        "total_candidates": len(results),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "index_stats": index.stats,
        "results": [r.to_dict() for r in results],
    }

    if getattr(args, "output_dir", ""):
        out_dir = Path(args.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "precheck_report.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (out_dir / "precheck_summary.md").write_text(
            render_precheck_markdown(results, index.stats),
            encoding="utf-8",
            newline="\n",
        )
        payload["report_json"] = str(out_dir / "precheck_report.json")
        payload["summary_md"] = str(out_dir / "precheck_summary.md")

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.fail_on_reject and rejected:
        return 1
    return 0


def _load_eval_bench_tasks(args: argparse.Namespace) -> list:
    from mbcorpus.export.eval_harness import (
        download_and_load_hf_benchmarks,
        load_parquet_benchmark,
        normalize_benchmark_name,
    )

    parquet_specs = [str(s).strip() for s in (getattr(args, "parquet", None) or []) if str(s).strip()]
    if parquet_specs:
        tasks = []
        for spec in parquet_specs:
            if "=" not in spec:
                raise ValueError(
                    f"Invalid --parquet spec {spec!r}; expected '<benchmark>=<path>' (e.g. humaneval=path.parquet)."
                )
            bname_raw, pq_str = spec.split("=", 1)
            tasks.extend(load_parquet_benchmark(Path(pq_str).resolve(), bname_raw))
    else:
        from mbcorpus._resources import get_config_path

        cfg_path = (
            Path(args.holdout_config).resolve()
            if getattr(args, "holdout_config", "")
            else get_config_path("holdout_benchmarks.yaml")
        )
        cache_dir = Path(args.cache_dir).resolve() if getattr(args, "cache_dir", "") else None
        tasks = download_and_load_hf_benchmarks(cfg_path, cache_dir=cache_dir)

    bench_filter_raw = str(getattr(args, "benchmarks", "") or "").strip()
    if bench_filter_raw:
        allowed = {
            normalize_benchmark_name(part)
            for part in bench_filter_raw.split(",")
            if part.strip()
        }
        tasks = [t for t in tasks if t.benchmark in allowed]

    max_tasks = getattr(args, "max_tasks", None)
    if max_tasks is not None and int(max_tasks) > 0:
        tasks = tasks[: int(max_tasks)]

    return tasks


def _cmd_eval_bench(args: argparse.Namespace) -> int:
    import os
    import tempfile

    from mbcorpus.export.eval_harness import (
        load_predictions_jsonl,
        paired_mcnemar_from_jsonl,
        render_mcnemar_markdown,
        run_eval_bench,
        _extract_outcomes_from_jsonl_rows,
    )
    from mbcorpus.io_utils import force_rmtree, write_text_lf_nobom
    from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

    compare_a = str(getattr(args, "compare_a", "") or "").strip()
    compare_b = str(getattr(args, "compare_b", "") or "").strip()
    output_dir = Path(args.output_dir).resolve() if getattr(args, "output_dir", "") else None

    if compare_a or compare_b:
        if not (compare_a and compare_b):
            raise ValueError("Both --compare-a and --compare-b must be specified for paired McNemar comparison.")
        path_a = Path(compare_a).resolve()
        path_b = Path(compare_b).resolve()
        rows_a = load_predictions_jsonl(path_a)
        rows_b = load_predictions_jsonl(path_b)
        _, _, _, ok_a = _extract_outcomes_from_jsonl_rows(rows_a)
        _, _, _, ok_b = _extract_outcomes_from_jsonl_rows(rows_b)

        tasks = None
        pool = None
        temp_pool_dir: Path | None = None
        try:
            if not (ok_a and ok_b):
                tasks = _load_eval_bench_tasks(args)
                if getattr(args, "pool_dir", ""):
                    pool_root = Path(args.pool_dir).resolve()
                elif output_dir is not None:
                    pool_root = output_dir / "_sandbox_pool"
                else:
                    temp_pool_dir = Path(tempfile.mkdtemp(prefix="mbcorpus_mcnemar_pool_"))
                    pool_root = temp_pool_dir
                pool_size = int(args.pool_size) if int(args.pool_size) > 0 else min(8, max(2, (os.cpu_count() or 2) - 1))
                pool = SnippetSandboxPool(pool_dir=pool_root, pool_size=pool_size)

            res = paired_mcnemar_from_jsonl(
                path_a,
                path_b,
                tasks=tasks,
                pool=pool,
            )
            payload = res.to_dict()
            if output_dir is not None:
                output_dir.mkdir(parents=True, exist_ok=True)
                json_out = output_dir / "mcnemar_report.json"
                md_out = output_dir / "mcnemar_report.md"
                write_text_lf_nobom(json_out, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                write_text_lf_nobom(md_out, render_mcnemar_markdown(res))
                payload["json_report"] = str(json_out)
                payload["markdown_report"] = str(md_out)
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0
        finally:
            if temp_pool_dir is not None and temp_pool_dir.exists():
                force_rmtree(temp_pool_dir)

    tasks = _load_eval_bench_tasks(args)
    ks = tuple(int(tok.strip()) for tok in str(args.ks).split(",") if tok.strip()) or (1,)

    temp_pool_dir = None
    if getattr(args, "pool_dir", ""):
        pool_root = Path(args.pool_dir).resolve()
    elif output_dir is not None:
        pool_root = output_dir / "_sandbox_pool"
    else:
        temp_pool_dir = Path(tempfile.mkdtemp(prefix="mbcorpus_eval_bench_pool_"))
        pool_root = temp_pool_dir

    pool_size = int(args.pool_size) if int(args.pool_size) > 0 else min(8, max(2, (os.cpu_count() or 2) - 1))
    try:
        pool = SnippetSandboxPool(pool_dir=pool_root, pool_size=pool_size)
        pred_jsonl = (
            Path(args.predictions_jsonl).resolve()
            if getattr(args, "predictions_jsonl", "")
            else None
        )
        compare_base = (
            Path(args.compare_baseline).resolve()
            if getattr(args, "compare_baseline", "")
            else None
        )
        result = run_eval_bench(
            tasks,
            pool,
            provider=args.provider,
            model=str(args.model or ""),
            base_url=str(args.base_url or ""),
            api_key=args.api_key,
            api_key_env=str(args.api_key_env or "OPENAI_API_KEY"),
            predictions_jsonl=pred_jsonl,
            max_turns=int(args.max_turns),
            max_new_tokens=int(args.max_new_tokens),
            use_chat_template=args.use_chat_template,
            raw_prompt_style=args.raw_prompt_style,
            reasoning_budget=args.reasoning_budget or None,
            num_samples=int(args.num_samples),
            temperature=float(args.temperature),
            ks=ks,
            seed=args.seed,
            concurrency=int(args.concurrency),
            timeout_sec=float(args.timeout_sec),
            output_dir=output_dir,
            compare_baseline_jsonl=compare_base,
        )
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    finally:
        if temp_pool_dir is not None and temp_pool_dir.exists():
            force_rmtree(temp_pool_dir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mbcorpus", description="MoonBit 1.0 LLM training corpus pipeline")
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Verify MoonBit toolchain, Python environment, and mbt_core Wasm build")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ana = sub.add_parser("analyze-file", help="Analyze a .mbt file via MoonBit 1.0 semantic core")
    p_ana.add_argument("path", help="Path to .mbt source file")
    p_ana.set_defaults(func=_cmd_analyze_file)

    p_mod = sub.add_parser("inspect-module", help="Security-scan and check a MoonBit module directory")
    p_mod.add_argument("dir", help="Path to MoonBit module root")
    p_mod.add_argument("--allow-warn", action="store_true", help="Do not pass --deny-warn")
    p_mod.add_argument("--unfrozen", action="store_true", help="Allow moon check without --frozen")
    p_mod.add_argument(
        "--mooncakes-cache-dir",
        default="",
        help="Optional offline read-only .mooncakes cache directory for external deps",
    )
    p_mod.add_argument(
        "--allowed-external-deps",
        action="append",
        default=[],
        help="Optional comma-separated or repeated author/mod allowlist for offline .mooncakes deps",
    )
    p_mod.set_defaults(func=_cmd_inspect_module)

    p_aud = sub.add_parser(
        "audit-corpus",
        help="Validate a 4-config Parquet corpus directory and emit quality_report.json + spot_check_samples.md",
    )
    p_aud.add_argument(
        "--parquet-dir",
        "--staging-dir",
        dest="parquet_dir",
        default="data/parquet",
        help="Directory containing 4-config Parquet splits",
    )
    p_aud.add_argument(
        "--output-dir",
        default="data/reports",
        help="Directory to write quality_report.json and spot_check_samples.md",
    )
    p_aud.add_argument(
        "--proxy-report",
        default="",
        help="Optional path to proxy_ablation_report.json for Layer 5 evaluation",
    )
    p_aud.add_argument(
        "--seed",
        type=int,
        default=20261202,
        help="Deterministic spot-check sampling seed (default: 20261202)",
    )
    p_aud.set_defaults(func=_cmd_audit_corpus)

    p_exp = sub.add_parser(
        "export-hf",
        help="Stage and optionally publish the 4-config Parquet dataset to Hugging Face Hub (private by default)",
    )
    p_exp.add_argument(
        "--staging-dir",
        default="data/hf_staging",
        help="Local staging directory containing Parquet shards, notices, and dataset card",
    )
    p_exp.add_argument(
        "--parquet-dir",
        default="",
        help="Optional raw 4-config Parquet directory to stage into --staging-dir before verification/upload",
    )
    p_exp.add_argument(
        "--proxy-report",
        default="",
        help="Optional path to proxy_ablation_report.json to embed in Layer 5 quality_report.json",
    )
    p_exp.add_argument(
        "--repo-id",
        default="",
        help="Target Hugging Face dataset repository ID (e.g. org/moonbit-corpus)",
    )
    p_exp.add_argument(
        "--public",
        action="store_true",
        help="Publish repository as public (defaults to private when omitted)",
    )
    p_exp.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage and validate all artifacts locally without uploading to Hugging Face Hub",
    )
    p_exp.add_argument(
        "--mooncakes-cache-dir",
        default="",
        help="Optional offline read-only .mooncakes cache directory to bundle referenced RLVR deps",
    )
    p_exp.add_argument(
        "--allowed-external-deps",
        action="append",
        default=[],
        help="Optional comma-separated or repeated author/mod allowlist for offline RLVR dependency bundling",
    )
    p_exp.set_defaults(func=_cmd_export_hf)

    p_prx = sub.add_parser(
        "proxy-eval",
        help="Run Layer 5 1.5B-12B proxy ablation, --baseline-only eval, or --demo-sandbox verification",
    )
    p_prx.add_argument(
        "--staging-dir",
        default="data/parquet",
        help="Directory containing 4-config Parquet splits",
    )
    p_prx.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-Coder-1.5B",
        help="Base causal LM checkpoint for ablation or baseline evaluation",
    )
    p_prx.add_argument(
        "--output-dir",
        default="data/reports/proxy_eval",
        help="Directory to write proxy_ablation_table.md / baseline_table.md and JSON reports",
    )
    p_prx.add_argument("--holdout-config", default="", help="Optional path to holdout_benchmarks.yaml")
    p_prx.add_argument("--replay-jsonl", default="", help="Optional JSONL with 'text' replay documents")
    p_prx.add_argument("--replay-ratio", type=float, default=0.20, help="General-code replay mix ratio")
    p_prx.add_argument("--fim-rate", type=float, default=0.50, help="FIM span formatting probability")
    p_prx.add_argument("--lora-r", type=int, default=16, help="PEFT LoRA rank r")
    p_prx.add_argument("--lora-alpha", type=int, default=32, help="PEFT LoRA alpha")
    p_prx.add_argument("--learning-rate", type=float, default=2e-4, help="Base LoRA learning rate")
    p_prx.add_argument("--rlvr-learning-rate", type=float, default=5e-6, help="GRPO learning rate")
    p_prx.add_argument("--per-device-train-batch-size", type=int, default=2, help="Per-device train micro-batch size")
    p_prx.add_argument("--gradient-accumulation-steps", type=int, default=4, help="Gradient accumulation steps")
    p_prx.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length for packing/SFT/eval")
    p_prx.add_argument("--max-new-tokens", type=int, default=512, help="Max generated tokens for holdout eval")
    p_prx.add_argument("--grpo-max-completion-length", type=int, default=None, help="Optional separate max completion length for GRPO RLVR (defaults to --max-new-tokens)")
    p_prx.add_argument("--grpo-num-generations", type=int, default=4, help="GRPO group size G")
    p_prx.add_argument("--grpo-load-in-4bit", action="store_true", help="Enable BF16 SFT -> 4-bit NF4 QLoRA GRPO -> BF16 eval weight handoff (incompatible with --use-vllm-grpo)")
    p_prx.add_argument("--grpo-optim", default=None, help="Optional GRPO optimizer name (e.g. paged_adamw_8bit; auto-selected when --grpo-load-in-4bit is enabled)")
    p_prx.add_argument("--grpo-grad-accum", type=int, default=None, help="Explicit GRPO gradient_accumulation_steps overriding the default scaling formula")
    p_prx.add_argument("--grpo-loss-type", default="grpo", choices=["grpo", "cispo", "dr_grpo", "dapo", "bnpo"], help="TRL GRPO/CISPO loss objective (Colab production CISPO recommends trl>=1.18.0)")
    p_prx.add_argument("--grpo-beta", type=float, default=None, help="KL penalty beta for GRPO/CISPO (0.0 recommended for CISPO/DAPO)")
    p_prx.add_argument("--grpo-num-iterations", type=int, default=1, help="Policy optimization epochs per rollout batch (2 recommended for CISPO)")
    p_prx.add_argument("--grpo-epsilon", type=float, default=None, help="Lower clipping epsilon for GRPO/CISPO")
    p_prx.add_argument("--grpo-epsilon-high", type=float, default=None, help="Upper clipping epsilon (auto-set to 5.0 when --grpo-loss-type=cispo if omitted)")
    p_prx.add_argument("--grpo-scale-rewards", default=None, choices=["group", "batch", "none", "true", "false"], help="TRL reward scaling mode (auto-adapted for str/bool TRL versions)")
    p_prx.add_argument("--grpo-mask-truncated-completions", action="store_true", help="Mask truncated completions from RLVR policy loss")
    p_prx.add_argument("--grpo-cast-lm-head-to-fp32", action="store_true", help="Cast lm_head logits to fp32 during RLVR (mutually exclusive with lm_head in LoRA targets)")
    p_prx.add_argument("--grpo-filter-zero-std-groups", action="store_true", help="Enable FilteredCISPOTrainer to mask dead zero-variance groups and adjust num_items_in_batch")
    p_prx.add_argument("--rl-pass-rate-manifest", default=None, help="Optional JSON/JSONL difficulty calibration manifest mapping task_id -> pass_rate")
    p_prx.add_argument("--rl-min-pass-rate", type=float, default=None, help="Minimum offline pass_rate to retain in rl_train (e.g. 0.125 for 1/8)")
    p_prx.add_argument("--rl-max-pass-rate", type=float, default=None, help="Maximum offline pass_rate to retain in rl_train (e.g. 0.875 for 7/8)")
    p_prx.add_argument("--no-bf16", action="store_true", help="Disable BF16 mixed precision")
    p_prx.add_argument("--no-fp16", action="store_true", help="Disable FP16 fallback on non-BF16 GPUs (e.g. Colab T4)")
    p_prx.add_argument("--load-in-4bit", action="store_true", help="Enable 4-bit NF4 QLoRA loading (e.g. 12B on 40GB)")
    p_prx.add_argument("--gradient-checkpointing", action="store_true", help="Enable gradient checkpointing to save GPU VRAM")
    p_prx.add_argument("--max-eval-tasks", type=int, default=None, help="Optional stratified holdout task cap for fast pilot evals")
    p_prx.add_argument("--eval-batch-size", type=int, default=16, help="Batch size for HF fallback greedy evaluation")
    p_prx.add_argument("--eval-num-samples", type=int, default=1, help="Number of completions per task for holdout evaluation (pass@1 / pass@n)")
    p_prx.add_argument("--eval-temperature", type=float, default=0.0, help="Sampling temperature for holdout evaluation (0.0 for greedy)")
    p_prx.add_argument("--no-vllm-eval", action="store_true", help="Disable isolated vLLM batch eval and force HF batched generate")
    p_prx.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.75, help="GPU memory fraction for vLLM eval worker")
    p_prx.add_argument("--vllm-enforce-eager", action="store_true", help="Pass --enforce-eager to vLLM eval worker")
    p_prx.add_argument("--use-vllm-grpo", action="store_true", help="Enable TRL GRPOConfig(use_vllm=True) when supported")
    p_prx.add_argument("--grpo-vllm-mode", default="colocate", help="TRL GRPO vLLM mode ('colocate' or 'server')")
    p_prx.add_argument("--grpo-vllm-gpu-memory-utilization", type=float, default=0.35, help="GPU memory fraction for colocated GRPO vLLM")
    p_prx.add_argument("--skip-cpt", action="store_true", help="Skip Stage 2 CPT cleanly for SFT-only ablation (never runs Trainer with max_steps=0)")
    p_prx.add_argument("--baseline-use-chat-template", action="store_true", help="Evaluate baseline with chat template and chat-aligned val_ppl")
    p_prx.add_argument("--merge-cpt-before-sft", action="store_true", help="Merge CPT LoRA into a persisted BF16 base directory before attaching a fresh SFT LoRA")
    p_prx.add_argument("--merged-cache-dir", default=None, help="Optional fast local disk directory for large BF16 merged checkpoints (cpt_merged, sft_merged) so they are kept out of Drive/output_dir")
    p_prx.add_argument("--merge-lora-scale", type=float, default=1.0, help="WiSE-FT LoRA delta scaling multiplier applied before merge_and_unload (e.g. 0.7 / 0.85 / 1.0)")
    p_prx.add_argument("--disable-liger", action="store_true", help="Force-disable Liger fused kernels (auto-disabled for qwen3_5, qwen3_5_moe, gemma4, and ForConditionalGeneration models)")
    p_prx.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None, help="Explicitly set enable_thinking in chat templates / eval / RLVR (omit by default for backward compatibility)")
    p_prx.add_argument("--cpt-filter-tier", default=None, help="Optional quality_tier filter for Stage 2A main CPT (e.g. tier1_verified)")
    p_prx.add_argument("--sft-replay-jsonl", default=None, help="Optional ChatML JSONL of general/self-distilled SFT replay examples (preserves <think> blocks)")
    p_prx.add_argument("--sft-replay-ratio", type=float, default=0.0, help="Target general/self-distilled replay fraction in [0.0, 1.0) during Stage 3 SFT")
    p_prx.add_argument("--save-steps", type=int, default=0, help="Default step checkpoint interval across stages (0 = disable step checkpoints)")
    p_prx.add_argument("--cpt-save-steps", type=int, default=None, help="Optional CPT step checkpoint interval override (e.g. 100)")
    p_prx.add_argument("--sft-save-steps", type=int, default=None, help="Optional SFT step checkpoint interval override (e.g. 50)")
    p_prx.add_argument("--rlvr-save-steps", type=int, default=None, help="Optional GRPO RLVR step checkpoint interval override (e.g. 20)")
    p_prx.add_argument("--save-total-limit", type=int, default=2, help="Maximum retained step checkpoints per stage")
    p_prx.add_argument("--no-pack-cpt", action="store_true", help="Disable token-level CPT packing/windowing")
    p_prx.add_argument("--no-resume", action="store_true", help="Ignore cached stage checkpoints/metrics and run from scratch")
    p_prx.add_argument("--skip-post-train-decontam", action="store_true", help="Skip post-train full corpus decontam rescan when Stage 6 QA already passed")
    p_prx.add_argument("--sandbox-pool-size", type=int, default=0, help="Parallel MoonBit Wasm sandbox worker count (0 = auto)")
    p_prx.add_argument(
        "--mooncakes-cache-dir",
        default=None,
        help="Optional offline read-only .mooncakes cache dir or offline_mooncakes_bundle.tar.gz for RLVR",
    )
    p_prx.add_argument(
        "--allowed-external-deps",
        action="append",
        default=[],
        help="Optional comma-separated or repeated author/mod allowlist for offline RLVR deps",
    )
    p_prx.add_argument("--baseline-only", action="store_true", help="Evaluate ONLY the untouched base model on holdouts and rl_val")
    p_prx.add_argument("--cpt-max-steps", type=int, default=200, help="LoRA CPT steps")
    p_prx.add_argument("--cpt-anneal-steps", type=int, default=0, help="Stage 2B WSD CPT annealing steps on high-quality tier (0 = disabled)")
    p_prx.add_argument("--cpt-anneal-learning-rate", type=float, default=None, help="Starting LR for Stage 2B CPT annealing (defaults to --learning-rate)")
    p_prx.add_argument("--cpt-anneal-scheduler", default="linear", choices=["linear", "cosine"], help="LR decay schedule for Stage 2B CPT annealing")
    p_prx.add_argument("--cpt-anneal-tier", default="tier1_verified", help="quality_tier filter for Stage 2B CPT annealing")
    p_prx.add_argument("--cpt-anneal-include-docs", action="store_true", help="Include cpt_docs_cc_by_sa official docs in Stage 2B CPT annealing")
    p_prx.add_argument("--cpt-anneal-replay-ratio", type=float, default=None, help="Optional replay_ratio override for Stage 2B CPT annealing")
    p_prx.add_argument("--cpt-anneal-fim-rate", type=float, default=None, help="Optional FIM rate override for Stage 2B CPT annealing")
    p_prx.add_argument("--sft-max-steps", type=int, default=200, help="LoRA SFT steps")
    p_prx.add_argument("--rlvr-max-steps", type=int, default=60, help="TRL GRPO steps")
    p_prx.add_argument("--seed", type=int, default=42, help="Random seed")
    p_prx.add_argument(
        "--demo-sandbox",
        action="store_true",
        help="Run deterministic 4-stage completions through the live MoonBit 1.0 Wasm sandbox",
    )
    p_prx.set_defaults(func=_cmd_proxy_eval)

    p_bidx = sub.add_parser(
        "build-dedup-index",
        help="Build a zero-source-text read-only fingerprint index (URLs, SHA-256, MinHash, RL clusters) for pre-ingest dedup",
    )
    p_bidx.add_argument("--parquet-dir", default="", help="Existing 4-config Parquet directory (e.g. data/full_scale/parquet)")
    p_bidx.add_argument("--manifests-dir", default="", help="Existing Stage-1 manifests directory (e.g. data/full_scale/manifests)")
    p_bidx.add_argument("--raw-dir", action="append", default=[], help="Optional raw unpacked repos directory (repeatable)")
    p_bidx.add_argument("--sources-yaml", default="", help="Path to configs/sources.yaml (defaults to repo config)")
    p_bidx.add_argument("--holdout-yaml", default="", help="Path to configs/holdout_benchmarks.yaml (defaults to repo config)")
    p_bidx.add_argument("--output", required=True, help="Output index file path (.json or .json.gz)")
    p_bidx.set_defaults(func=_cmd_build_dedup_index)

    p_pre = sub.add_parser(
        "precheck-incoming",
        help="Run 4-layer pre-cleaning dedup & RL-isolation check on community YAML manifests or local drop-in source bundles",
    )
    p_pre.add_argument("--index", required=True, help="Path to fingerprint index built by build-dedup-index (.json or .json.gz)")
    p_pre.add_argument("--sources-yaml", default="", help="Community sources YAML manifest to validate (e.g. configs/community_sources.yaml)")
    p_pre.add_argument("--incoming-dir", default="", help="Local drop-in bundle directory containing <owner>__<repo>/ folders")
    p_pre.add_argument("--licenses-yaml", default="", help="Optional path to configs/licenses.yaml")
    p_pre.add_argument("--fork-threshold", type=float, default=0.80, help="Duplicate file ratio threshold to reject whole Fork repo (default: 0.80)")
    p_pre.add_argument("--allow-version-upgrade", action="store_true", help="Allow already-ingested mooncakes modules to upgrade strictly in-place within their original repo_cluster_id and assigned_cluster (with mandatory 3-layer holdout decontamination)")
    p_pre.add_argument("--cluster-routing", default="", help="Optional cluster_routing.parquet / JSON lock manifest providing exact (repo_cluster_id, assigned_cluster, rl_subsplit) bindings for --allow-version-upgrade")
    p_pre.add_argument("--target-stage", choices=["auto", "cpt_cluster", "rl_exclusive_cluster"], default="auto", help="Requested destination stage for --allow-version-upgrade (rejects cross-stage migration)")
    p_pre.add_argument("--holdout-yaml", default="", help="Optional path to configs/holdout_benchmarks.yaml for upgrade decontamination")
    p_pre.add_argument("--output-dir", default="", help="Optional directory to write precheck_report.json and precheck_summary.md")
    p_pre.add_argument("--fail-on-reject", action="store_true", help="Exit with code 1 if any candidate is rejected (for CI gates)")
    p_pre.set_defaults(func=_cmd_precheck_incoming)

    p_eb = sub.add_parser(
        "eval-bench",
        help="Evaluate OpenAI-compatible APIs, Ollama models, or predictions.jsonl on MoonBit 1.0 holdouts with optional zero-leak multi-turn repair and paired McNemar tests",
    )
    p_eb.add_argument("--provider", choices=["openai", "ollama", "jsonl"], default="openai", help="Evaluation backend (auto-switches to 'jsonl' when --predictions-jsonl is set)")
    p_eb.add_argument("--model", default="", help="Model name/tag for OpenAI-compatible API, Ollama, or JSONL report label")
    p_eb.add_argument("--base-url", default="", help="API base URL (defaults: https://api.openai.com/v1 for openai, http://127.0.0.1:11434 for ollama)")
    p_eb.add_argument("--api-key", default=None, help="Optional API key (prefer --api-key-env for security)")
    p_eb.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable storing the API key (default: OPENAI_API_KEY)")
    p_eb.add_argument("--predictions-jsonl", default="", help="Path to offline predictions.jsonl (supports single 'prediction' or multi-sample 'completions' list)")
    p_eb.add_argument("--max-turns", type=int, default=1, help="Max compiler-repair turns (1 = single-shot, 3 = zero-leak 3-turn moonc repair)")
    p_eb.add_argument("--max-new-tokens", type=int, default=512, help="Max generated tokens per completion")
    p_eb.add_argument("--use-chat-template", choices=["auto", "true", "false"], default="auto", help="Chat vs raw endpoint mode ('false' routes to /v1/completions or Ollama /api/generate raw:true)")
    p_eb.add_argument("--raw-prompt-style", choices=["completion", "fallback_chat"], default="completion", help="Prompt layout when --use-chat-template false ('completion' = raw prompt, 'fallback_chat' = ### System/User/Assistant)")
    p_eb.add_argument("--reasoning-budget", default="", help="Optional reasoning/thinking budget (e.g. '0'/'off', positive token int '2048', or 'low'/'medium'/'high')")
    p_eb.add_argument("--num-samples", type=int, default=1, help="Number of completions per task for unbiased pass@1 / pass@k")
    p_eb.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 for greedy)")
    p_eb.add_argument("--ks", default="1", help="Comma-separated k values for unbiased pass@k (e.g. '1' or '1,5')")
    p_eb.add_argument("--seed", type=int, default=None, help="Optional random seed passed to provider")
    p_eb.add_argument("--holdout-config", default="", help="Path to configs/holdout_benchmarks.yaml")
    p_eb.add_argument("--parquet", action="append", default=[], help="Optional local benchmark override '<benchmark>=<parquet_path>' (repeatable)")
    p_eb.add_argument("--benchmarks", default="", help="Optional comma-separated benchmark subset (humaneval,mbpp,mceval_hard)")
    p_eb.add_argument("--max-tasks", type=int, default=None, help="Optional cap on number of holdout tasks evaluated")
    p_eb.add_argument("--cache-dir", default="", help="Optional Hugging Face cache directory")
    p_eb.add_argument("--pool-dir", default="", help="Optional persistent SnippetSandboxPool directory")
    p_eb.add_argument("--pool-size", type=int, default=0, help="Parallel MoonBit Wasm sandbox workers (0 = auto)")
    p_eb.add_argument("--concurrency", type=int, default=1, help="Concurrent API/evaluation task workers")
    p_eb.add_argument("--timeout-sec", type=float, default=120.0, help="HTTP request timeout in seconds")
    p_eb.add_argument("--output-dir", default="", help="Directory to write eval_report.json, eval_report.md, and predictions.jsonl")
    p_eb.add_argument("--compare-baseline", default="", help="Optional baseline predictions.jsonl for paired exact McNemar test against current run")
    p_eb.add_argument("--compare-a", default="", help="Standalone paired McNemar baseline predictions.jsonl (A)")
    p_eb.add_argument("--compare-b", default="", help="Standalone paired McNemar candidate predictions.jsonl (B)")
    p_eb.set_defaults(func=_cmd_eval_bench)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
