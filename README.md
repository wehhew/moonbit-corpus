# moonbit-corpus

**English** | [简体中文](README.zh-CN.md)

> Compiler- and Wasm-sandbox-verified **MoonBit 1.0** LLM training corpus (**CPT**, **SFT**, and verifiable **RLVR**), built strictly from official and community permissive open-source MoonBit repositories.

[![Live Dashboard](https://img.shields.io/badge/Dashboard-Live_Benchmarks-2563EB?style=flat&logo=googlechrome&logoColor=white)](https://wehhew.github.io/moonbit-corpus-site/)
[![Hugging Face Dataset (Private Pre-Release)](https://img.shields.io/badge/Hugging_Face-Private_Pre--Release-gray?style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/wehhew/moonbit-corpus)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MoonBit 1.0](https://img.shields.io/badge/Toolchain-MoonBit_1.0_(moonc_v1.0.0--rc1+)-7B61FF)](https://www.moonbitlang.com/)

[![moonbit-corpus interactive benchmark dashboard](docs/assets/dashboard_hero.png)](https://wehhew.github.io/moonbit-corpus-site/)

`moonbit-corpus` constructs a reproducible, contamination-free, toolchain-verified training suite so large language models can genuinely master **MoonBit 1.0** (`moonc v1.0.0-rc1+`), paired with a 5-layer quality assurance gate, a zero-privilege Wasm RLVR reward server (`verl` & `TRL GRPOTrainer`), and an automated 4-stage proxy ablation harness.

---

## 1. Flagship Empirical Proof (Full-Scale v1 · 736 Locked Holdout Tasks)

Evaluated in **native BF16** (`Liger-Kernel` + `vLLM`, zero 4-bit quantization loss) via deterministic single-shot greedy decoding (`@1`, `max_new_tokens=512`, zero compiler retries) inside a real MoonBit 1.0 Wasm sandbox across all **736 locked holdouts** (`HumanEval-MoonBit`: 154, `MBPP-MoonBit`: 355, `McEval-Hard`: 227) with **zero post-train contamination (`leaked_training_docs = 0`)**:

### `ByteDance-Seed/Seed-Coder-8B-Base` (4 / 4 Stages Complete · Layer-5 Verdict: **PASS**)

> Trained with only a **partial-epoch LoRA (`r=16, alpha=32`)** budget on a single 24GB NVIDIA L4: `120` CPT steps (`3.93M / 47.63M` tokens = **8.2%** of 1 epoch) → `200` SFT steps (`0.44` epoch) → `24` GRPO RLVR steps (`192` Wasm-verified rollouts).

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` (`--deny-warn`) | **Overall `pass@1` (736)** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (`Seed-Coder-8B-Base`) | `1.35` | `5.71%` | `4.35%` | **`3.26%`** (24/736) | `6.49%` | `2.82%` | `1.76%` |
| **+CPT** (`120` steps · 8.2% ep) | **`1.28`** (`-0.07`) | `6.52%` (`+0.82pp`) | `1.09%` (`-3.26pp`) | `4.35%` (`+1.09pp`) | `14.29%` (`+7.79pp`) | `1.13%` (`-1.69pp`) | `2.64%` (`+0.88pp`) |
| **+SFT** (`200` steps · 0.44 ep) | `1.28` (`-0.07`) | `63.04%` (`+57.34pp`) | `60.19%` (`+55.84pp`) | `39.95%` (`+36.68pp`) | `46.75%` (`+40.26pp`) | **`52.68%`** (`+49.86pp`) | `15.42%` (`+13.66pp`) |
| **+RLVR** (`24` steps GRPO) | **`1.28`** (`-0.07`) | **`64.67%`** (`+58.97pp`) | **`61.41%`** (`+57.07pp`) | **`41.03%`** (`+37.77pp`, **12.59×**) | **`48.70%`** (`+42.21pp`) | `52.39%` (`+49.58pp`) | **`18.06%`** (`+16.30pp`, **10.26×**) |

- **All 5 Layer-5 QA Gates Passed**: `cpt_reduced_val_ppl = PASS`, `sft_improved_compile_at_1 = PASS`, `net_gains_met = PASS`, `rlvr_non_regressive = PASS`, `zero_contamination = PASS` (`leaked_training_docs = 0`).
- **McEval-Hard Context**: Frontier zero-shot LLMs average ~1% on MoonBit McEval-Hard; the IEEE TSE benchmark paper reaches ~25.86% with a 4× larger `Qwen2.5-Coder-32B + CPT`. Our partial-epoch 8B LoRA already jumps from `1.76%` to **`18.06%` (+16.30pp, 10.26×)**, with `+RLVR` adding **`+2.64pp`** on the hardest multi-concept problems.

### Cross-Family Verification (`Qwen/Qwen2.5-Coder-7B`)

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **Overall `pass@1` (736)** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (`Qwen2.5-Coder-7B`) | `1.37` | `4.21%` | `2.85%` | **`2.17%`** (16/736) | `4.55%` | `1.69%` | `1.32%` |
| **+CPT / +SFT / +RLVR** | *In progress* | — | — | — | — | — | — |

<details>
<summary>Archived 1.5B Pilot Verification (Tesla T4 · 1.2% corpus sample · 36 tasks)</summary>

Even on an initial `1.2%` pilot sample (`52` CPT packs / `997k` tokens, `50` SFT rows, `12` RLVR tasks), 4-stage ablation on Tesla T4 passed all 5 Layer-5 QA gates (`leaked_training_docs = 0`):

| Stage | `val_ppl` | `compile@1` | `strict_compile@1` | `pass@1` | HumanEval `pass@1` | MBPP `pass@1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** (`Qwen2.5-Coder-1.5B`) | 1.78 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **+CPT** (60 steps) | **1.75** | **22.22%** | 0.00% | 0.00% | 0.00% | 0.00% |
| **+SFT** (60 steps) | 2.30 | **38.89%** | **36.11%** | **22.22%** | **25.00%** | **35.29%** |
| **+RLVR** (15 steps GRPO) | 2.30 | **36.11%** | **33.33%** | **22.22%** | **25.00%** | **35.29%** |

</details>

---

## 2. Core Dataset Configurations (Hugging Face Multi-Config Parquet)

All four Parquet configurations share 9 provenance columns (`id`, `repo_cluster_id`, `assigned_stage`, `source_repo`, `source_version_or_sha`, `spdx_license`, `moonc_version`, `quality_tier`, `sha256`) and enforce strict license and cluster boundaries:

| Config | Splits | Full v1 Size | License Regime | Purpose |
| :--- | :--- | ---: | :--- | :--- |
| **`cpt_permissive`** | `train` | **2,037 rows · 47.63M tokens** | Strictly permissive (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`) | Base continual pre-training & AST-aligned FIM (`fim_spans`), 849 clusters (max single-cluster share `1.11% <= 8%`), 767 `tier1_verified` + 1,270 `tier2_migrated` |
| **`cpt_docs_cc_by_sa`** | `train` | **23 rows** | Isolated `CC-BY-SA-4.0` (`>= 2024-07-04T00:00:00Z`) | Opt-in official `moonbit-docs` tutorials verified via dual `git log --follow` + `git blame` |
| **`sft_permissive`** | `train` | **3,607 rows** | Strictly permissive (`0%` ShareAlike) | Multi-turn instruction tuning (`3,213` `docstring_to_code` + `394` `compiler_repair`), 100% `moon check --deny-warn` verified |
| **`rl_verifiable`** | `train`, `validation` | **252 train + 23 val** | Strictly permissive (`64` `rl_exclusive` clusters) | Zero-privilege Wasm RLVR tasks (`public_tests` + `hidden_tests` + positive/negative probes, `ref_score = 1.0`, `cheat_score = 0.0`) for `verl` / `TRL GRPOTrainer` |

Harvested from `4,106` `mooncakes.io` modules, configured official repos, `moonbit-docs`, and `339` additional `moonbitlang` / `moonbit-community` / GitHub community repositories (`~3,320` permissive modules entered the pipeline). Stage 6 static QA: `passed_static_gates = true`, `violations = []`, holdout leaks `0`, exact SHA-256 duplicates `0`, cross-stage cluster overlap `0`.

---

## 3. Quickstart

### Load the Dataset from Hugging Face *(Private Pre-Release)*

> [!NOTE]
> `wehhew/moonbit-corpus` is currently staged as a **private pre-release** while cross-family (`Qwen2.5-Coder-7B`) verification and final release checks are completed. Until public release, anonymous access returns HTTP 401 — either authenticate with an authorized Hugging Face token (`hf auth login`) or reproduce the full Parquet corpus locally using the commands below.

```python
from datasets import load_dataset

# Requires authorized HF access during private pre-release (anonymous access enabled upon public release)
cpt = load_dataset("wehhew/moonbit-corpus", "cpt_permissive", split="train")
sft = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train")
rl  = load_dataset("wehhew/moonbit-corpus", "rl_verifiable", split="train")
```

### Reproduce the Pipeline & Sandbox Locally

```bash
# 1. Install dependencies & build the MoonBit Wasm core
uv sync --extra dev
moon -C mbt_core update
moon -C mbt_core build --target wasm --release

# 2. Verify toolchain, Wasm bridge, and unit tests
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

## 4. Pipeline Architecture (Hybrid MoonBit + Python)

1. **Stage 0 — Native Semantic Core (`mbt_core`) & Sandbox**: A MoonBit Wasm AST/lexer bridge (`mbt_core`) plus bounded subprocess execution (`Win32 Job Objects` / `POSIX os.killpg`) and a pre-warmed `SnippetSandboxPool`.
2. **Stage 1 — Ingestion & Physical License Gate**: Dual-channel `mooncakes.io` registry sync (Git index + REST API + transitive dependency closure), official `moonbitlang/*` / `moonbit-community/*` + GitHub community repository discovery, and physical `LICENSE`/`NOTICE` + transitive copyleft screening.
3. **Stage 2 — Decontamination & Cluster Isolation**: Exact/alpha-normalized k-gram and test-I/O fingerprint scrubbing against locked holdouts (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`), followed by repo-cluster routing guaranteeing `(CPT ∪ SFT) ∩ RL = ∅`.
4. **Stage 3 — CPT Builder**: `moonc` 1.0 check & AST-safe legacy bang migration, heuristic hygiene pruning, MinHash near-dedup, AST FIM span extraction, and `<= 8%` anti-dominance cluster capping.
5. **Stage 4 — SFT Builder**: Source-signature extraction (`docstring_to_code`) and compiler-diagnostic repair synthesis (`compiler_repair`) verified under `moon check --deny-warn`.
6. **Stage 5 — RLVR Builder & Reward Server**: Multi-file task construction with positive reference probes, constant-stub negative probes, anti-cheat AST/lexer scanning, and `configs/empty_wasm_policy.json` (`{}`) zero-privilege Wasm execution (`compute_score` for `verl`, `trl_reward_func` for `TRL`).
7. **Stage 6 — 5-Layer QA Audit, HF Staging & Proxy Ablation**: Automated `quality_report.json`, `THIRD_PARTY_NOTICES.md`, `spot_check_samples.md`, local `datasets.load_dataset` verification, and multi-family 4-stage GPU ablation (`Baseline -> +CPT -> +SFT -> +RLVR`) with vLLM batch evaluation & Liger-Kernel BF16 training.

---

## 5. Roadmap & Compute Sponsorship

- **Cross-Family Completion**: Finish full 4-stage matched-hyperparameter ablation on `Qwen/Qwen2.5-Coder-7B` (`Baseline 2.17%` complete).
- **Full-Epoch & Scaling**: Scale beyond the current 8.2% CPT / 0.44-epoch SFT proxy budget to **full-epoch CPT (47.63M tokens)**, **multi-epoch SFT**, **larger GRPO group sizes (`G=8`)**, and **12B–32B** code backbones (`Gemma-4-12B`, `Qwen2.5-Coder-32B`).
- **Open Weights**: Publish verified LoRA adapters and quantized GGUF checkpoints so MoonBit developers can run local MoonBit 1.0 coding assistants out of the box.

> **Sponsor Compute**: All current 736-task verification runs were trained on personal Google Colab L4 compute. If you would like to sponsor A100/H100 compute for full-epoch 7B/8B/32B MoonBit 1.0 open-weight runs, please consider supporting via [GitHub Sponsors](https://github.com/sponsors/wehhew) or opening an issue.

---

## 6. Documentation Index

> The design documents under `docs/` are currently written in Chinese.

- [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) — Hybrid architecture, security isolation, Parquet schemas, and 6-stage pipeline design (Chinese).
- [`docs/QUALITY_ASSURANCE.md`](docs/QUALITY_ASSURANCE.md) — Five-layer automated QA gates, anti-cheat probes, and proxy validation criteria (Chinese).
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md) — Branch protection (`main` / `dev`), parallel task DAG, and development conventions (Chinese).
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — Contributor guide, local test instructions, and licensing/decontamination rules.
- [`LICENSE`](LICENSE) — Apache License 2.0 (pipeline source code).

---

## 7. Citation

```bibtex
@misc{moonbit_corpus_2026,
  title        = {moonbit-corpus: Compiler- and Wasm-Sandbox-Verified MoonBit 1.0 LLM Training Corpus},
  author       = {wehhew},
  year         = {2026},
  howpublished = {\url{https://github.com/wehhew/moonbit-corpus}},
  note         = {Dataset: \url{https://huggingface.co/datasets/wehhew/moonbit-corpus}}
}
```
