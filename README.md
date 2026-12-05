# moonbit-corpus

**English** | [简体中文](README.zh-CN.md)

> Compiler- and Wasm-sandbox-verified **MoonBit 1.0** LLM training corpus pipeline (**CPT**, **SFT**, and verifiable **RLVR**), built strictly from official and community permissive open-source MoonBit repositories.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`moonbit-corpus` constructs a reproducible, contamination-free, toolchain-verified training suite so large language models can genuinely master **MoonBit 1.0** (`moonc v1.0.0-rc1+`), paired with a 5-layer quality assurance gate, a zero-privilege Wasm RLVR reward server (`verl` & `TRL GRPOTrainer`), and an automated 4-stage small-model proxy ablation harness.

---

## 1. Core Dataset Configurations (Hugging Face Multi-Config Parquet)

All four Parquet configurations share 9 provenance columns (`id`, `repo_cluster_id`, `assigned_stage`, `source_repo`, `source_version_or_sha`, `spdx_license`, `moonc_version`, `quality_tier`, `sha256`) and enforce strict license and cluster boundaries:

| Config | Splits | License Regime | Purpose |
| :--- | :--- | :--- | :--- |
| **`cpt_permissive`** | `train` | Strictly permissive (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`) | Base continual pre-training & AST-aligned FIM (`fim_spans`), single-cluster token share capped `<= 8%` |
| **`cpt_docs_cc_by_sa`** | `train` | Isolated `CC-BY-SA-4.0` (`>= 2024-07-04T00:00:00Z`) | Opt-in official `moonbit-docs` tutorials verified via dual `git log --follow` + `git blame` |
| **`sft_permissive`** | `train` | Strictly permissive (`0%` ShareAlike) | Multi-turn instruction tuning (`docstring_to_code`, `compiler_repair`, `verified_translation`), 100% `moon check --deny-warn` verified |
| **`rl_verifiable`** | `train`, `validation` | Strictly permissive (`rl_exclusive` clusters) | Zero-privilege Wasm RLVR tasks (`public_tests` + `hidden_tests` + positive/negative constant-stub probes) for `verl` / `TRL GRPOTrainer` |

---

## 2. Pipeline Architecture (Hybrid MoonBit + Python)

1. **Stage 0 — Native Semantic Core (`mbt_core`) & Sandbox**: A MoonBit Wasm AST/lexer bridge (`mbt_core`) plus bounded subprocess execution (`Win32 Job Objects` / `POSIX os.killpg`) and a pre-warmed `SnippetSandboxPool`.
2. **Stage 1 — Ingestion & Physical License Gate**: Dual-channel `mooncakes.io` registry sync (Git index + REST API + transitive dependency closure), official `moonbitlang/*` / `moonbit-community/*` + GitHub community repository discovery, and physical `LICENSE`/`NOTICE` + transitive copyleft screening.
3. **Stage 2 — Decontamination & Cluster Isolation**: Exact/alpha-normalized k-gram and test-I/O fingerprint scrubbing against locked holdouts (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`), followed by repo-cluster routing guaranteeing `(CPT ∪ SFT) ∩ RL = ∅`.
4. **Stage 3 — CPT Builder**: `moonc` 1.0 check & AST-safe legacy bang migration, heuristic hygiene pruning, MinHash near-dedup, AST FIM span extraction, and `<= 8%` anti-dominance cluster capping.
5. **Stage 4 — SFT Builder**: Source-signature extraction (`docstring_to_code`) and compiler-diagnostic repair synthesis (`compiler_repair`) verified under `moon check --deny-warn`.
6. **Stage 5 — RLVR Builder & Reward Server**: Multi-file task construction with positive reference probes, constant-stub negative probes, anti-cheat AST/lexer scanning, and `configs/empty_wasm_policy.json` (`{}`) zero-privilege Wasm execution (`compute_score` for `verl`, `trl_reward_func` for `TRL`).
7. **Stage 6 — 5-Layer QA Audit, HF Staging & Proxy Ablation**: Automated `quality_report.json`, `THIRD_PARTY_NOTICES.md`, `spot_check_samples.md`, local `datasets.load_dataset` verification, and 4-stage `Qwen/Qwen2.5-Coder-1.5B` proxy ablation (`Baseline -> +CPT -> +SFT -> +RLVR`).

---

## 3. Full-Scale v1 Corpus Statistics

The first full-scale harvest (`scripts/run_full_harvest.py`) covered all `mooncakes.io` modules (`4,106` unpacked), the configured official repositories, `moonbit-docs`, and `339` additional `moonbitlang` / `moonbit-community` / GitHub community repositories. After the physical license gate, `~3,320` permissive modules and repositories entered the pipeline.

| Config | Rows | Notes |
| :--- | ---: | :--- |
| `cpt_permissive` | 2,037 | **47.63M tokens** across 849 repo clusters (max single-cluster share `1.11%`); 767 `tier1_verified` + 1,270 `tier2_migrated` |
| `cpt_docs_cc_by_sa` | 23 | Official docs, isolated from all permissive configs |
| `sft_permissive` | 3,607 | 3,213 `docstring_to_code` + 394 `compiler_repair`, 100% `moon check --deny-warn` |
| `rl_verifiable` | 252 train + 23 validation | 64 RL-exclusive clusters; reward seam check `ref_score = 1.0`, `cheat_score = 0.0` |

Stage 6 static QA: `passed_static_gates = true`, `violations = []`, holdout leaks `0`, exact SHA-256 duplicates `0`, cross-stage cluster overlap `0`.

> [!NOTE]
> Layer-5 small-model proxy ablation on the full-scale v1 corpus has not been run yet; the results below are from the pilot.

---

## 4. Pilot Verification Results (`Qwen/Qwen2.5-Coder-1.5B` on Tesla T4)

Even on a small initial pilot sample (`52` CPT packs / `997k` tokens, `50` SFT rows, `12` RLVR tasks — just `1.2%` of the `mooncakes.io` registry), real-GPU 4-stage ablation on Google Colab Tesla T4 passed all 5 Layer-5 QA gates (`leaked_training_docs = 0`):

| Stage | `val_ppl` | `compile@1` | `strict_compile@1` (`--deny-warn`) | `pass@1` (Wasm tests) | HumanEval `pass@1` | MBPP `pass@1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (`Qwen2.5-Coder-1.5B`) | 1.78 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **+CPT** (60 steps) | **1.75** | **22.22%** | 0.00% | 0.00% | 0.00% | 0.00% |
| **+SFT** (60 steps) | 2.30 | **38.89%** | **36.11%** | **22.22%** | **25.00%** | **35.29%** |
| **+RLVR** (15 steps GRPO) | 2.30 | **36.11%** | **33.33%** | **22.22%** | **25.00%** | **35.29%** |

---

## 5. Quickstart

```bash
# 1. Install dependencies & build the MoonBit Wasm core
uv sync --extra dev
moon -C mbt_core update
moon -C mbt_core build --target wasm --release

# 2. Verify toolchain, Wasm bridge, and tests
uv run mbcorpus doctor
moon -C mbt_core test --target wasm
uv run pytest -q -W error::SyntaxWarning

# 3. Run the deterministic Wasm sandbox ablation demo (CPU-friendly)
uv run mbcorpus proxy-eval --demo-sandbox --output-dir ./demo_ablation_out

# 4. Stage and dry-run Hugging Face export with full 5-layer QA checks
uv run mbcorpus export-hf --parquet-dir ./data/parquet --staging-dir ./data/hf_staging --dry-run

# 5. Reproduce the full-scale, checkpoint-resumable harvest (Stages 1-6)
uv run python scripts/run_full_harvest.py --output-dir ./data/full_scale --workers 4 --stage2-workers 2
```

---

## 6. Documentation Index

> The design documents under `docs/` are currently written in Chinese.

- [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) — Hybrid architecture, security isolation, Parquet schemas, and 6-stage pipeline design (Chinese).
- [`docs/QUALITY_ASSURANCE.md`](docs/QUALITY_ASSURANCE.md) — Five-layer automated QA gates, anti-cheat probes, and small-model proxy validation criteria (Chinese).
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md) — Branch protection (`main` / `dev`), parallel task DAG, and development conventions (Chinese).
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Contributor guide, local test instructions, and licensing/decontamination rules.
- [`LICENSE`](LICENSE) — Apache License 2.0 (pipeline source code).
