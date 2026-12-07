# moonbit-corpus

**English** | [简体中文](README.zh-CN.md)

> Compiler- and Wasm-sandbox-verified **MoonBit 1.0** LLM training corpus (**CPT**, **SFT**, and verifiable **RLVR**), built strictly from official and community permissive open-source MoonBit repositories.

[![Live Dashboard](https://img.shields.io/badge/Dashboard-Live_Benchmarks-2563EB?style=flat&logo=googlechrome&logoColor=white)](https://wehhew.github.io/moonbit-corpus-site/)
[![Hugging Face Dataset (Private Pre-Release)](https://img.shields.io/badge/Hugging_Face-Private_Pre--Release-gray?style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/wehhew/moonbit-corpus)
[![ModelScope Mirror (Private Pre-Release)](https://img.shields.io/badge/ModelScope-Private_Pre--Release-gray?style=flat)](https://modelscope.cn/datasets/wehhew/moonbit-corpus)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MoonBit 1.0](https://img.shields.io/badge/Toolchain-MoonBit_1.0_(moonc_v1.0.0--rc1+)-7B61FF)](https://www.moonbitlang.com/)

[![moonbit-corpus interactive 3-family benchmark dashboard](docs/assets/dashboard_hero.png)](https://wehhew.github.io/moonbit-corpus-site/)

### Before vs. After on Real MoonBit 1.0 (`HumanEval_29_filter_by_prefix`, Greedy @1, 0 Retries)

![Seed-Coder-8B Baseline vs +moonbit-corpus split-screen compiler and Wasm test comparison](docs/assets/before_after_demo.gif)

`moonbit-corpus` constructs a reproducible, contamination-free, toolchain-verified training suite so large language models can genuinely master **MoonBit 1.0** (`moonc v1.0.0-rc1+`), paired with a 5-layer quality assurance gate, a zero-privilege Wasm RLVR reward server (`verl` & `TRL GRPOTrainer`), and an automated 4-stage multi-family proxy ablation harness.

---

## 1. Flagship Three-Family Empirical Proof (12 / 12 Stages · 736 Locked Holdouts)

All **3 independent model families** (`Qwen`, `ByteDance-Seed`, `Google Gemma 4`) were trained with **identical locked splits, native BF16 (`Liger-Kernel`, zero 4-bit training quantization loss), `LoRA r=16`, and partial-epoch single-L4 compute**:
- `+CPT`: `120` steps (`3.93M / 47.63M` tokens = **8.2%** of 1 epoch)
- `+SFT`: `200` steps (**0.44** epoch, `1,600 / 3,607` samples)
- `+RLVR`: `24` GRPO steps (`192` real Wasm-sandbox rollouts)

Evaluated via deterministic single-shot greedy decoding (`@1`, `max_new_tokens=512`, zero compiler retries) across all **736 locked holdout tasks** (`HumanEval`: 154, `MBPP`: 355, `McEval-Hard`: 227). **All 15 / 15 Layer-5 QA gates PASSED (`leaked_training_docs = 0` on every family).**

### Cross-Family Summary (`Baseline` → `+CPT +SFT +RLVR`)

| Model Family | Params | Baseline `pass@1` | Final `+RLVR` `pass@1` | Gain (`Δpp` / Mult) | `strict_compile@1` (`--deny-warn`) | HumanEval (154) | MBPP (355) | McEval-Hard (227) | Layer-5 QA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen/Qwen2.5-Coder-7B`** | 7B | `2.17%` (16) | **`42.12%`** (310) *(+SFT peak `42.93%`)* | **`+39.95pp` · `19.41×`** | **`65.49%`** | `44.81%` | **`55.77%`** | **`18.94%`** (`14.35×`) | **5/5 PASS** |
| **`ByteDance-Seed/Seed-Coder-8B-Base`** | 8B | `3.26%` (24) | **`41.03%`** (302) | **`+37.77pp` · `12.59×`** | **`61.41%`** | **`48.70%`** | `52.39%` | **`18.06%`** (`10.26×`) | **5/5 PASS** |
| **`google/gemma-4-E4B`** | 4B eff. | `0.54%` (4) | **`26.22%`** (193) | **`+25.68pp` · `48.56×`** | **`62.64%`** | `27.92%` | `39.15%` | `4.85%` (`11.02×`) | **5/5 PASS** |

**Key Scientific Takeaways:**
- **Corpus-Driven Syntax Convergence**: Across all 3 architectures (including the general multimodal `Gemma-4-E4B`), zero-warning `strict_compile@1` converges tightly to **`61.41% – 65.49%`**, proving MoonBit 1.0 syntax mastery comes directly from the compiler-verified corpus rather than backbone luck, while semantic `pass@1` scales cleanly with code-backbone capacity (`26.22% → 41.03% → 42.12%`).
- **McEval-Hard vs. Published Literature**: Frontier zero-shot LLMs average ~0–1% on MoonBit McEval-Hard (IEEE TSE *"No Resource, No Benchmarks, No Problem?"*); the paper reaches `25.86%` with a 4× larger `Qwen2.5-Coder-32B + MoonBit CPT`. Our partial-epoch `7B/8B LoRA (r=16)` runs already achieve **`18.94%` (`Qwen-7B`)** and **`18.06%` (`Seed-8B`)** — roughly 70–73% of the 32B reference on < 10% of the CPT corpus.

<details>
<summary>Full 4-Stage Per-Family Tables (Qwen2.5-Coder-7B · Seed-Coder-8B · Gemma-4-E4B · Pilot 1.5B)</summary>

#### `Qwen/Qwen2.5-Coder-7B` (736 tasks · 5/5 Layer-5 PASS)

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **Overall `pass@1`** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.372` | `4.21%` | `2.85%` | `2.17%` (16/736) | `4.55%` | `1.69%` | `1.32%` |
| **+CPT** (`120` steps) | **`1.290`** | `8.29%` | `0.82%` | `2.85%` (21/736) | `4.55%` | `3.94%` | `0.00%` |
| **+SFT** (`200` steps) | `1.302` | **`68.89%`** | **`65.49%`** | **`42.93%`** (316/736) | `44.81%` | **`57.75%`** | `18.50%` |
| **+RLVR** (`24` GRPO) | `1.302` | `68.75%` | **`65.49%`** | **`42.12%`** (310/736) | **`44.81%`** | `55.77%` | **`18.94%`** |

#### `ByteDance-Seed/Seed-Coder-8B-Base` (736 tasks · 5/5 Layer-5 PASS)

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **Overall `pass@1`** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.347` | `5.71%` | `4.35%` | `3.26%` (24/736) | `6.49%` | `2.82%` | `1.76%` |
| **+CPT** (`120` steps) | **`1.278`** | `6.52%` | `1.09%` | `4.35%` (32/736) | `14.29%` | `1.13%` | `2.64%` |
| **+SFT** (`200` steps) | `1.279` | `63.04%` | `60.19%` | `39.95%` (294/736) | `46.75%` | **`52.68%`** | `15.42%` |
| **+RLVR** (`24` GRPO) | `1.279` | **`64.67%`** | **`61.41%`** | **`41.03%`** (302/736) | **`48.70%`** | `52.39%` | **`18.06%`** |

#### `google/gemma-4-E4B` (736 tasks · 5/5 Layer-5 PASS)

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **Overall `pass@1`** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.580` | `1.36%` | `0.54%` | `0.54%` (4/736) | `0.65%` | `0.56%` | `0.44%` |
| **+CPT** (`120` steps) | **`1.312`** | `10.05%` | `2.58%` | `3.67%` (27/736) | `7.14%` | `4.23%` | `0.44%` |
| **+SFT** (`200` steps) | `1.330` | **`66.03%`** | `62.36%` | `26.09%` (192/736) | **`28.57%`** | `38.31%` | **`5.29%`** |
| **+RLVR** (`24` GRPO) | `1.330` | `65.90%` | **`62.64%`** | **`26.22%`** (193/736) | `27.92%` | **`39.15%`** | `4.85%` |

#### Archived 1.5B Pilot (`Qwen/Qwen2.5-Coder-1.5B` · Tesla T4 · 1.2% sample · 36 tasks)

| Stage | `val_ppl` | `compile@1` | `strict_compile@1` | `pass@1` | HumanEval | MBPP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.78` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| **+CPT** (60 steps) | **`1.75`** | `22.22%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| **+SFT** (60 steps) | `2.30` | **`38.89%`** | **`36.11%`** | **`22.22%`** | `25.00%` | `35.29%` |
| **+RLVR** (15 GRPO) | `2.30` | `36.11%` | `33.33%` | **`22.22%`** | `25.00%` | `35.29%` |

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

Harvested from `4,106` `mooncakes.io` modules, official repos, `moonbit-docs`, and `339` additional `moonbitlang` / `moonbit-community` / GitHub repositories (`~3,320` permissive modules entered). Stage 6 static QA: `passed_static_gates = true`, `violations = []`, holdout leaks `0`, exact SHA-256 duplicates `0`, cross-stage cluster overlap `0`.

---

## 3. Quickstart & Local Playground *(Private Pre-Release)*

> [!NOTE]
> All Hugging Face dataset, LoRA, and GGUF repositories below are currently staged as **private pre-releases** ahead of public launch. Until flipped public, anonymous access returns HTTP 401 — authenticate via `hf auth login` with an authorized token, or reproduce the full Parquet corpus locally using the commands below.

### Try Trained MoonBit 1.0 Models Locally in 1 Command (`Q4_K_M` GGUF via Ollama)

```bash
# Available anonymously upon public launch (currently Private Pre-Release)
ollama run hf.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF:Q4_K_M
ollama run hf.co/wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF:Q4_K_M
```

**Staged BF16 LoRA Adapters & GGUF Model Repos (Private Pre-Release):**
- GGUF (`Q4_K_M`): `wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF`, `wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF`
- BF16 LoRA (`r=16`): `wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA`, `wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA`, `wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA`

### Load the Dataset from Hugging Face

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

## 5. Open Leaderboard, Community Sources & Roadmap

- **Open Community Leaderboard**: Evaluate any open, frontier, or fine-tuned model (DeepSeek, Claude, GPT, Qwen, Gemma, or custom checkpoints) on our locked 736-task MoonBit 1.0 benchmark (`Greedy @1`, `max_new_tokens=512`, zero retries, zero leaks) and open a PR to [`wehhew/moonbit-corpus-site`](https://github.com/wehhew/moonbit-corpus-site/pulls) (`metrics/benchmarks.json`) to appear on the live dashboard.
- **Contribute Permissive Sources**: Suggest additional permissive MoonBit 1.0 repositories via [`configs/community_sources.yaml`](configs/community_sources.yaml) (manifest-only, screened by our 4-layer pre-cleaning dedup CLI `mbcorpus precheck-incoming`).
- **Full-Epoch & Scaling Roadmap**: Scale beyond our current partial-epoch single-L4 proxy budget (`8.2%` CPT / `0.44` ep SFT) to **full-epoch CPT (47.63M tokens)**, **multi-epoch SFT**, **larger GRPO group sizes (`G=8`)**, and **12B–32B** backbones. Open an issue to discuss compute or custom compiler-verified corpus / RLVR sandbox collaborations.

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
