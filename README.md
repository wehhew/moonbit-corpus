# moonbit-corpus

**English** | [简体中文](README.zh-CN.md)

> Compiler- and Wasm-sandbox-verified **MoonBit 1.0** LLM training corpus (**CPT**, single- & multi-turn **SFT**, and verifiable **RLVR**), built strictly from official and community permissive open-source MoonBit repositories.

[![Live Dashboard](https://img.shields.io/badge/Dashboard-Live_Benchmarks-2563EB?style=flat&logo=googlechrome&logoColor=white)](https://wehhew.github.io/moonbit-corpus-site/)
[![Hugging Face Dataset v1.6.0](https://img.shields.io/badge/Hugging_Face-Datasets_v1.6.0_(30.6K_rows)-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/wehhew/moonbit-corpus)
[![v1.5 GGUF (4.46 GiB)](https://img.shields.io/badge/Ollama_GGUF-v1.5_Q4__K__M-0EA5E9?style=flat)](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF)
[![ModelScope Mirror](https://img.shields.io/badge/ModelScope-Dataset_Mirror-624AFF?style=flat)](https://modelscope.cn/datasets/wehhew/moonbit-corpus)
[![Afdian Sponsor](https://img.shields.io/badge/Sponsor-Afdian-946CE6?style=flat)](https://afdian.com/a/wehhew)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MoonBit 1.0](https://img.shields.io/badge/Toolchain-MoonBit_1.0_(moonc_v1.0.0--rc1+)-7B61FF)](https://www.moonbitlang.com/)

[![moonbit-corpus interactive benchmark dashboard](docs/assets/dashboard_hero.png)](https://wehhew.github.io/moonbit-corpus-site/)

### Before vs. After on Real MoonBit 1.0 (`HumanEval_29_filter_by_prefix`, Greedy @1, 0 Retries)

![Seed-Coder-8B Baseline vs +moonbit-corpus split-screen compiler and Wasm test comparison](docs/assets/before_after_demo.gif)

`moonbit-corpus` constructs a reproducible, contamination-free, toolchain-verified training suite so large language models can genuinely master **MoonBit 1.0** (`moonc v1.0.0-rc1+`), paired with a 5-layer quality assurance gate, a zero-leak multi-turn `moonc` evaluation CLI (`mbcorpus eval-bench`), a zero-privilege Wasm RLVR reward server (`verl` & `TRL GRPOTrainer` / **CISPO**), two-stage WSD `tier1_verified` CPT annealing, `Qwen3.5-27B` hybrid VLM anti-forgetting support, and a self-contained wheel (`pip install .`) with bundled configs and `mbt_core` Wasm.

> **`v1.6.0` Release Note (SFT Quality & Balance Upgrade — Issue #99 P0)**: Building on `v1.5.1`'s `210.43M` CPT tokens and `1,092` live-Wasm-verified RLVR tasks, `v1.6.0` expands `sft_permissive` **`2.84×`** to **`21,223` compiler-verified rows (`30,646` total records across all 4 configs)**, lifts SFT CPT-cluster coverage from `38.6%` to **`87.12%` (`2,002 / 2,298` clusters)**, introduces two Wasm-test-verified SFT task types (**`code_to_test` `318`** and **`semantic_bugfix` `96`**), restores organic multi-turn `moonc` repair trajectories to **`3,471` (`16.35%`)**, trims mechanical single-line getters to **`9.999%` (`<= 10.0%`)**, and extends Layer-3 QA to 15 MoonBit 1.0 syntax features (including `async_fn`, `view_types`, `lexmatch`) with **`0` holdout leaks and `0` static QA violations**. The published 7B GGUF/LoRA checkpoints below (`52.04%` BF16 / `51.09%` Q4_K_M) remain the **`v1.5.0`-trained** reference weights until 80GB GPU compute is available for `v2.0` (`Qwen3.5-27B` + CISPO).

---

## 1. `v1.5.0` Model Empirical Proof (736 Locked Holdouts · 0 Leaks)

Evaluated inside a real **MoonBit 1.0 Wasm sandbox** across **736 locked holdout tasks** (`HumanEval`: 154, `MBPP`: 355, `McEval-Hard`: 227) sourced from Giagnorio, Martin-Lopez & Bavota (IEEE TSE 2026, *"No Resource, No Benchmarks, No Problem? Evaluating and Improving LLMs for Code Generation in No Resource Languages"*, [`arXiv:2606.16827`](https://arxiv.org/abs/2606.16827) / [`Devy99/no-resource-pl-study`](https://github.com/Devy99/no-resource-pl-study)) with unified BF16 precision, paired exact McNemar testing, and strict zero-leakage multi-turn compiler feedback (`check_impl_only` never mounts `*_wbtest.mbt` or leaks assertions). Post-training decontamination confirmed **`leaked_training_docs = 0`** and **`#cfg = 0`** across all SFT/RL splits.

> **Scope & Capability Boundary (Honest Disclosure)**: The 736 holdout tasks evaluate single-file algorithm synthesis, MoonBit 1.0 idioms, and compiler-error repair. Compared with production-scale, multi-module system construction benchmarks (`1K–10K LOC`, e.g., [`moonbitlang/SWE-AGI`](https://github.com/moonbitlang/SWE-AGI), permanently excluded in our decontamination blocklist for zero contamination), 7B/8B 4K-context models are best positioned as fast local completion and single-file coding assistants rather than autonomous large-system architects. Scaling to 27B–32B backbones, long-context package packing, and multi-file Agentic / `SWE-AGI` evaluation is our next `v2.0` milestone.

### A. Clean 5-Way Ablation & `v1.5` Release (`Qwen/Qwen2.5-Coder-7B`, Single L4 24GB)

| Model / Arm | Protocol (`max_tok` / turns) | BF16 `val_ppl` ↓ | `compile@1` | `strict@1` | **Overall `pass@1`** | HumanEval (154) | MBPP (355) | McEval-Hard (227) | 3t Compile Recovery |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-Coder-7B` Base 0-shot | 512 / 1t | `1.684` | `4.08%` | `2.85%` | `2.31%` (17) | `4.55%` | `1.97%` | `1.32%` | — |
| `Qwen2.5-Coder-7B-Instruct` 0-shot | 512 / 1t | — | `11.14%` | `10.87%` | `8.70%` (64) | `3.90%` | `15.49%` | `1.32%` | — |
| **Arm A** (`SFT-only`, `--skip-cpt`, 1.0 ep) | 512 / 1t | `1.313` | `63.86%` | `60.33%` | `40.08%` (295) | `44.81%` | `53.24%` | `16.30%` | `37.31%` (3t: `46.20%`) |
| **Arm B** (`CPT 400 + SFT 1.0 ep`, 181 mt) | 512 / 1t | **`1.263`** | `77.17%` | `73.91%` | `46.20%` (340) | `51.95%` | `57.18%` | `25.11%` | `22.86%` (3t: `48.51%`) |
| **Arm C** (`+RLVR`, 4-bit GRPO `G=8`, 80 steps) | 512 / 1t | **`1.263`** | `77.85%` | `74.46%` | `46.06%` (339) | `51.30%` | `56.62%` | **`25.99%`** | `21.30%` (3t: `47.42%`) |
| *`v1.0` Public LoRA (Reference)* | 512 / 1t | — | `68.34%` | `64.95%` | `42.53%` (313) | `46.10%` | `56.06%` | `18.94%` | — |
| *`v1.0` Public LoRA (Reference)* | 1024 / 3t | — | `81.93%` | `77.17%` | `49.86%` (367) | `55.19%` | `62.25%` | `26.87%` | `39.27%` (86/219) |
| **`v1.5` Release (`Arm B+`, BF16, 721 mt)** | **512 / 1t** | `1.265` | `76.36%` | `72.15%` | **`47.01%`** (346) | `53.25%` | `57.75%` | **`25.99%`** | — |
| **`v1.5` Release (`Arm B+`, BF16, 721 mt)** | **512 / 3t** | `1.265` | `85.19%` | `80.30%` | **`51.36%`** (378) | `58.44%` | `61.13%` | `31.28%` | `35.50%` (60/169) |
| **`v1.5` Release (`Arm B+`, BF16, 721 mt)** | **1024 / 1t** | `1.265` | `79.21%` | `74.59%` | **`47.28%`** (348) | `54.55%` | `58.03%` | `25.55%` | — |
| **`v1.5` Release (`Arm B+`, BF16, 721 mt)** | **1024 / 3t** | `1.265` | **`87.36%`** | **`82.47%`** | **`52.04%`** (383) | **`60.39%`** | `61.13%` | **`32.16%`** | **`40.00%`** (62/155) |
| **`v1.5` Ollama `Q4_K_M` GGUF (`4.46 GiB`)** | **512 / 1t** | — | `77.58%` | `73.23%` | **`46.74%`** (344) | `51.95%` | **`59.15%`** | `23.79%` | — |
| **`v1.5` Ollama `Q4_K_M` GGUF (`4.46 GiB`)** | **1024 / 1t** | — | **`80.16%`** | `74.73%` | **`47.83%`** (352) | `54.55%` | **`59.15%`** | `25.55%` | — |
| **`v1.5` Ollama `Q4_K_M` GGUF (`4.46 GiB`)** | **1024 / 3t** | — | **`87.36%`** | `81.39%` | **`51.09%`** (376) | `58.44%` | `61.13%` | `30.40%` | `37.58%` (56/149) |

> Multi-sample (`n=5, T=0.2, max_new_tokens=512`): `Arm B+` achieves **`46.74%` unbiased `pass@1` / `58.42%` `pass@5`** (`Arm B`: `46.01% / 58.70%`; `Arm C`: `45.68% / 57.07%`).

### B. Key Scientific & Engineering Findings in `v1.5`

1. **CPT + Multi-Turn SFT Causal Gains (Paired Exact McNemar)**:
   - **CPT vs. SFT-only (`Arm B` vs. `Arm A`)**: Adding 400 steps (`~13.1M` tokens) of MoonBit CPT lifts 1-turn `pass@1` by **`+6.11pp` (`+45` tasks, `p = 0.00015`)**, `McEval-Hard` by **`+8.81pp` (`p = 0.0029`)**, and lowers BF16 `val_ppl` by **`-0.050`** (`1.313 → 1.263`), ruling out "just a chat template" (`Instruct` zero-shot is only `8.70%`).
   - **Organic Multi-Turn SFT (`Arm B+` vs. `Arm B`)**: Expanding unique on-policy multi-turn `moonc` repair trajectories from `181` (`4.5%`) to **`721` (`15.92%`)** lifts 3-turn `pass@1` significantly at both 512 (**`+2.85pp`, `p = 0.0257`**) and 1024 (**`+3.13pp`, `p = 0.0128`**), cuts verbatim copy-paste failures by **`-41.3%`**, and lifts 1-turn `pass@1` by `+0.81pp` to `+1.08pp`. Against `v1.0`, `Arm B+` wins on all four views (**`+4.48pp, p = 0.0032`** @ 512 1t; **`+3.94pp, p = 0.0087`** @ 1024 1t), and its 7B `McEval-Hard` (`25.99%` 1t / `32.16%` 3t) matches/exceeds the 4× larger `Qwen2.5-Coder-32B + CPT` literature reference (`25.86%`).
2. **Base-Model `lm_head` EOS Discovery (PR #80)**:
   - In `Qwen/Qwen2.5-Coder-7B` Base, the frozen `lm_head.weight` row for `<|im_end|>` (`151645`) is an untrained low-norm vector (`L2 = 0.293`) vs. pretrained `<|endoftext|>` (`151643`, `L2 = 0.807`). Under LoRA, supervising `<|im_end|>` left `p(<|im_end|> | ```) = 0.0225%`, causing `225 / 736` (`30.6%`) truncations at `max_new_tokens=1024` in `v1.0` and `clipped_ratio = 1.00` in GRPO.
   - Supervising `tokenizer.eos_token_id` (`<|endoftext|>`) for Base models pushed clean stop probability to **`99.9978%`**, dropped `1024`-token truncations from **`225 → 1`** (`99.86%` clean termination), and accelerated 4-bit GRPO by **`2.8×`** (`clipped_ratio: 1.00 → 0.019`).
3. **Near-Zero 4-Bit Quantization Loss (`Q4_K_M` GGUF)**:
   - Verified end-to-end via Ollama (`4.46 GiB`, token-for-token parity with HF `apply_chat_template`): `Q4_K_M` stays within **`-0.27pp`** of BF16 at 512 1t (`p = 0.90`), edges ahead by **`+0.54pp`** at 1024 1t (`80.16% compile@1`, `47.83% pass@1`), and hits **`51.09% pass@1` / `87.36% compile@1`** under 3-turn `moonc` repair.
4. **Honest Small-Scale Organic RLVR Saturation Report**:
   - Our single-GPU 4-bit QLoRA GRPO (`G=4~8`, `~11–15 GiB` VRAM, zero OOM) lifted a weaker SFT checkpoint by **`+0.95pp`** (`41.44% → 42.39%` in Gate 2). On the stronger `46.20%` `CPT+SFT` checkpoint (`Arm B → Arm C`, `G=8`, 80 steps), RLVR still improved `compile@1` across all three views (`77.85%` 1t, `81.93%` 3t) and pushed `McEval-Hard` to **`25.99%`** (`+7.05pp` vs. `v1.0`, `p = 0.009`), while overall `pass@1` saturated (`-0.14pp`, `p = 1.0`) and `pass@5` tightened (`58.70% → 57.07%`) because **`~66%` of the 379 organic `rl_train` tasks had zero intra-group variance**. We therefore ship **`Arm B+`** as the `v1.5.0` flagship and queue **CISPO (`loss_type="cispo"`) + dynamic zero-variance filtering + organic RL task expansion** for `v2.0`.

### C. Cross-Family Generalization (`v1.0` 3-Family Proof · 12 / 12 Stages · 736 Holdouts)

All **3 independent model families** (`Qwen`, `ByteDance-Seed`, `Google Gemma 4`) were evaluated under identical partial-epoch native BF16 splits (`8.2%` CPT, `0.44` ep SFT, `24` GRPO steps, `0` leaks):

| Model Family (`v1.0` partial-epoch) | Params | Baseline `pass@1` | Final `+RLVR` `pass@1` | Gain (`Δpp` / Mult) | `strict_compile@1` | HumanEval (154) | MBPP (355) | McEval-Hard (227) | Layer-5 QA |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen/Qwen2.5-Coder-7B`** | 7B | `2.17%` (16) | **`42.12%`** (310) *(+SFT `42.93%`)* | **`+39.95pp` · `19.41×`** | **`65.49%`** | `44.81%` | **`55.77%`** | **`18.94%`** | **5/5 PASS** |
| **`ByteDance-Seed/Seed-Coder-8B-Base`** | 8B | `3.26%` (24) | **`41.03%`** (302) | **`+37.77pp` · `12.59×`** | **`61.41%`** | **`48.70%`** | `52.39%` | **`18.06%`** | **5/5 PASS** |
| **`google/gemma-4-E4B`** | 4B eff. | `0.54%` (4) | **`26.22%`** (193) | **`+25.68pp` · `48.56×`** | **`62.64%`** | `27.92%` | `39.15%` | `4.85%` | **5/5 PASS** |

<details>
<summary>Archived v1.0 Full 4-Stage Per-Family Tables (Qwen2.5-Coder-7B · Seed-Coder-8B · Gemma-4-E4B · Pilot 1.5B)</summary>

#### `Qwen/Qwen2.5-Coder-7B` (`v1.0` · 736 tasks · 5/5 Layer-5 PASS)

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **Overall `pass@1`** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.372` | `4.21%` | `2.85%` | `2.17%` (16/736) | `4.55%` | `1.69%` | `1.32%` |
| **+CPT** (`120` steps) | **`1.290`** | `8.29%` | `0.82%` | `2.85%` (21/736) | `4.55%` | `3.94%` | `0.00%` |
| **+SFT** (`200` steps) | `1.302` | **`68.89%`** | **`65.49%`** | **`42.93%`** (316/736) | `44.81%` | **`57.75%`** | `18.50%` |
| **+RLVR** (`24` GRPO) | `1.302` | `68.75%` | **`65.49%`** | **`42.12%`** (310/736) | **`44.81%`** | `55.77%` | **`18.94%`** |

#### `ByteDance-Seed/Seed-Coder-8B-Base` (`v1.0` · 736 tasks · 5/5 Layer-5 PASS)

| Stage | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **Overall `pass@1`** | HumanEval (154) | MBPP (355) | McEval-Hard (227) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.347` | `5.71%` | `4.35%` | `3.26%` (24/736) | `6.49%` | `2.82%` | `1.76%` |
| **+CPT** (`120` steps) | **`1.278`** | `6.52%` | `1.09%` | `4.35%` (32/736) | `14.29%` | `1.13%` | `2.64%` |
| **+SFT** (`200` steps) | `1.279` | `63.04%` | `60.19%` | `39.95%` (294/736) | `46.75%` | **`52.68%`** | `15.42%` |
| **+RLVR** (`24` GRPO) | `1.279` | **`64.67%`** | **`61.41%`** | **`41.03%`** (302/736) | **`48.70%`** | `52.39%` | **`18.06%`** |

#### `google/gemma-4-E4B` (`v1.0` · 736 tasks · 5/5 Layer-5 PASS)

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

## 2. Core Dataset Configurations (`v1.6.0` Multi-Config Parquet · `v1.5.1` / `v1.5` / `v1.0` Tags Preserved)

All four Parquet configurations (**`30,646`** total records) share 9 provenance columns (`id`, `repo_cluster_id`, `assigned_stage`, `source_repo`, `source_version_or_sha`, `spdx_license`, `moonc_version`, `quality_tier`, `sha256`), enforce strict permissive licensing and cluster isolation (`(CPT ∪ SFT) ∩ RL = ∅`), and pass 100% of Layer 1–5 QA gates (`passed_static_gates = true`, `violations = []`, `holdout_leak_count = 0`, `forbidden_cfg_attribute = 0`, `total_sha256_duplicates = 0`).

| Config | Splits | `v1.6.0` Size (vs. `v1.5.1`) | License Regime | Purpose & `v1.6.0` Upgrades |
| :--- | :--- | ---: | :--- | :--- |
| **`cpt_permissive`** | `train` | **8,308 packs · 210.43M tokens** *(byte-identical)* | Strictly permissive (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`) | Full-ecosystem MoonBit 1.0 CPT + AST-aligned FIM across **2,298** clusters (max single-cluster share **`1.06% <= 8%`**); **`3,540` `tier1_verified` (`89.94M` tok, `5.09×` v1.5.0)** for WSD annealing + `4,768` `tier2_migrated` (`120.49M` tok); `0` auto-gen font dumps |
| **`cpt_docs_cc_by_sa`** | `train` | **23 rows · 7,293 tok** *(frozen)* | Isolated `CC-BY-SA-4.0` (`>= 2024-07-04T00:00:00Z`) | Opt-in official `moonbit-docs` tutorials verified via dual `git log --follow` + `git blame` |
| **`sft_permissive`** | `train` | **21,223 rows** *(2.84× vs. 7,462)* | Strictly permissive (`0%` ShareAlike) | **`2,002 / 2,298` (`87.12%`) CPT clusters covered** (up from `38.6%`); 4 verified task types: `11,002` `docstring_to_code` + `9,807` `compiler_repair` (incl. **`3,471` organic multi-turn / `16.35%`**; **`94.97%` non-`[E3002]`** across 20+ real `moonc` codes) + **`318` `code_to_test`** + **`96` `semantic_bugfix`**; **`3,051` `test_verified`** (`488/488` inline `100%`); mechanical getters **`9.999% <= 10.0%`**; `0` `#cfg`; `100% <= 4,096` tok |
| **`rl_verifiable`** | `train`, `validation` | **1,056 train + 36 val = 1,092** *(byte-identical)* | Strictly permissive (**125** `rl_exclusive` clusters) | **`1,092 / 1,092` (`100.0%`) live `{}` zero-privilege Wasm-verified (`0` timeouts)**: `542` implement (`fn`/`Type::method`/`TopImpl`/multi-fn) + `245` offline ext-dep (`16` audited modules in `offline_mooncakes_bundle.tar.gz`) + `269` SWE-smith semantic bug-fix (incl. 2-bug combos) + **`36` byte-identical frozen `v1.5.0` `rl_val`**; `100%` `prompt <= 3,072 tok & ref <= 2,000 chars`; `0` `#cfg` |

---

## 3. Quickstart, Local Ollama & IDE Autocomplete

### Run the `v1.5` 4.46 GiB MoonBit 1.0 Model Locally via Ollama (`47.8%` 1-shot / `51.1%` 3-turn)

```bash
# Download the verified Q4_K_M GGUF and exact ChatML + Base-EOS Modelfile
curl -L -o Qwen2.5-Coder-7B-MoonBit-1.5-Q4_K_M.gguf \
  https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF/resolve/main/Qwen2.5-Coder-7B-MoonBit-1.5-Q4_K_M.gguf
curl -L -o Modelfile \
  https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF/resolve/main/Modelfile

ollama create moonbit-qwen7b-v1.5 -f Modelfile
ollama run moonbit-qwen7b-v1.5
```

**Public Open-Weight Checkpoints (Apache-2.0):**
- **`v1.5` Flagship (`Arm B+`, Recommended)**:
  - GGUF (`Q4_K_M`, 4.46 GiB): [`wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF)
  - Drop-in BF16 PEFT LoRA (`r=32, alpha=64` for `Qwen/Qwen2.5-Coder-7B`): [`wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-LoRA`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-LoRA)
- **`v1.0` Multi-Family Archive**:
  - GGUF (`Q4_K_M`): [`wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF), [`wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF`](https://huggingface.co/wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF)
  - BF16 LoRA (`r=16`): [`wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA), [`wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA), [`wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA)

### Minimal Local IDE Integration (`Continue.dev` Pure Completion / Chat — No Agent Tool-Calling)

Add the local Ollama `moonbit-qwen7b-v1.5` model to `~/.continue/config.yaml`:

```yaml
models:
  - name: MoonBit 1.0 (Qwen2.5-Coder-7B v1.5)
    provider: ollama
    model: moonbit-qwen7b-v1.5
    apiBase: http://127.0.0.1:11434
    roles:
      - chat
      - edit
      - autocomplete
```

### Benchmark Any Model with Zero-Leak Multi-Turn `moonc` Repair (`mbcorpus eval-bench`)

```bash
# Install wheel directly (bundles configs + mbt_core Wasm; works in read-only site-packages)
pip install .

# Evaluate local Ollama or any OpenAI-compatible API on all 736 locked MoonBit 1.0 tasks
mbcorpus eval-bench \
  --provider ollama \
  --model moonbit-qwen7b-v1.5 \
  --max-turns 3 \
  --max-new-tokens 1024 \
  --output-dir ./eval_out/v1_5_3turn
```

### Load the Dataset (`v1.6.0` Default · `v1.5.1` / `v1.5` / `v1.0` Tags Preserved)

```python
from datasets import load_dataset

cpt = load_dataset("wehhew/moonbit-corpus", "cpt_permissive", split="train")  # 8,308 packs (210.43M tok)
sft = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train")  # 21,223 rows (v1.6.0, 3,471 multi-turn)
rl  = load_dataset("wehhew/moonbit-corpus", "rl_verifiable", split="train")   # 1,056 train + 36 frozen val

# Reproducibility: earlier corpus releases remain permanently pinned by Git tag
sft_v151 = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.5.1")  # 7,462 rows
sft_v15  = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.5")    # 4,528 rows
sft_v10  = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.0")    # 3,607 rows
```

### Reproduce the Pipeline & Sandbox Locally

```bash
# 1. Install dependencies & build the MoonBit Wasm core
uv sync --extra dev
moon -C mbt_core update
moon -C mbt_core build --target wasm --release

# 2. Verify toolchain, Wasm bridge, repo hygiene, and unit tests
uv run mbcorpus doctor
moon -C mbt_core test --target wasm
uv run pytest -q -W error::SyntaxWarning
uv run python scripts/check_repo_hygiene.py

# 3. Run the deterministic Wasm sandbox ablation demo (CPU-friendly)
uv run mbcorpus proxy-eval --demo-sandbox --output-dir ./demo_ablation_out

# 4. Stage and dry-run Hugging Face export with full 5-layer QA checks
uv run mbcorpus export-hf --parquet-dir ./data/parquet --staging-dir ./data/hf_staging --dry-run
```

---

## 4. Pipeline Architecture (Hybrid MoonBit + Python)

1. **Stage 0 — Native Semantic Core (`mbt_core`) & Sandbox**: A MoonBit Wasm AST/lexer/mutator/config-guard bridge (`mbt_core`, supporting `Type::method`, `TopImpl`, 7-category semantic logic-bug injection, and multi-line `moon.mod` DSL arrays) bundled into the Python wheel, bounded subprocess execution (`Win32 Job Objects` / `POSIX os.killpg`), and a pre-warmed `SnippetSandboxPool` with read-only `.mooncakes/` mounting (`check_impl_only` + `verify_submission`).
2. **Stage 1 — Deep Ecosystem Discovery & Physical License Gate**: Dual-channel `mooncakes.io` registry sync (live Git index + in-cluster `--allow-version-upgrade` + transitive dependency closure), multi-channel GitHub discovery (`language:MoonBit` adaptive date slicing + `filename:moon.mod` / `moon.pkg` size-sliced Code Search + org/topic/awesome lists), and physical `LICENSE`/`NOTICE` + transitive copyleft screening.
3. **Stage 2 — Decontamination & Frozen Cluster Isolation**: Exact/alpha-normalized k-gram and test-I/O fingerprint scrubbing across all SFT turns and RL fields against locked holdouts (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`), plus `pinned_clusters_manifest` locking `(CPT ∪ SFT) ∩ RL = ∅` and cross-generation frozen `rl_val`.
4. **Stage 3 — CPT Builder**: Decoupled whole-module `moonc` 1.0 check (90s timeout + read-only offline `.mooncakes/` mounting) & AST-safe legacy bang migration, pack-layer data-table exclusion + giant zero-test dump blocking, quality-ranked file-level MinHash near-dedup (exempting `*.mbti` & `*_test.mbt`), AST FIM span extraction, and `<= 8%` anti-dominance cluster capping.
5. **Stage 4 — SFT Builder (4 Verified Task Types + Organic Multi-Turn)**: Offline read-only `.mooncakes/` mounting + sibling-file context (`typealias` included) driving `docstring_to_code` (with undocumented signature synthesis), multi-error-code `compiler_repair`, Wasm-test-verified `code_to_test` & two-sided `semantic_bugfix`, `<= 10%` mechanical-getter downsampling, and batched vLLM on-policy multi-turn `moonc` repair trajectory generation (`scripts/generate_multiturn_repair_sft.py`), all dual-verified under standalone `moon check --deny-warn` + isolated package `moon test` with `#cfg(...)` strictly banned.
6. **Stage 5 — RLVR Builder & Reward Server**: Organic `fn` / `Type::method` / `TopImpl` / cohesive multi-fn tasks + SWE-smith 1-bug & 2-bug semantic logic-fix tasks (`rl_train` only) + read-only `.mooncakes/` offline dependency bundle (`offline_mooncakes_bundle.tar.gz`) + package-level preflight short-circuiting, all gated by independent `hidden_tests` N1/N2/N3 anti-cheat probes and `configs/empty_wasm_policy.json` (`{}`) zero-privilege Wasm execution (`compute_score` for `verl`, `trl_reward_func` for `TRL`).
7. **Stage 6 — 5-Layer QA Audit, `eval-bench`, CISPO & WSD Annealing**: Automated `quality_report.json`, `THIRD_PARTY_NOTICES.md`, standalone `mbcorpus eval-bench` CLI, offline `G=8` RL difficulty calibrator (`scripts/calibrate_rl_difficulty.py`), `FilteredCISPOTrainer` (`loss_type="cispo"`, `epsilon_high=5.0` guard, online dead-group denominator correction), two-stage WSD `tier1_verified` CPT annealing, and `Qwen3.5-27B` hybrid VLM + anti-forgetting controls (`--sft-replay-jsonl`, `--merge-lora-scale`, `scripts/eval_general_retention.py`).

---

## 5. Open Leaderboard, Roadmap & Compute Sponsorship

- **Open Community Leaderboard**: Evaluate any open, frontier, or fine-tuned model (DeepSeek, Claude, GPT, Qwen, Gemma, or custom checkpoints) via `mbcorpus eval-bench` on the locked 736-task MoonBit 1.0 suite and open a PR to [`wehhew/moonbit-corpus-site`](https://github.com/wehhew/moonbit-corpus-site/pulls) (`metrics/benchmarks.json`) to appear on the live dashboard.
- **Contribute Permissive Sources**: Suggest additional permissive MoonBit 1.0 repositories via [`configs/community_sources.yaml`](configs/community_sources.yaml) (manifest-only, screened by `mbcorpus precheck-incoming` against `reports/v1_6_dedup_index.json.gz`).
- **`v2.0` Flagship Training & `SWE-AGI` Roadmap**: The `v1.6.0` corpus (`210.43M` CPT / `89.94M` `tier1_verified` / `21,223` balanced multi-task SFT across `87.12%` of CPT clusters / `1,056` live-Wasm-verified `rl_train`) and full training stack (**WSD `tier1_verified` CPT annealing + Self-Distillation Replay SFT + CISPO + `Qwen3.5-27B` support**) are now 100% ready on `main`. Once 80GB GPU compute (A100/H100) is secured, `v2.0` will train a capability-preserving **27B–32B** model (target: preserve native general coding/tool-use/thinking within `<= 1.5pp` on `eval_general_retention.py`) and expand evaluation beyond single-file 736 tasks to **multi-file package benchmarks and official [`moonbitlang/SWE-AGI`](https://github.com/moonbitlang/SWE-AGI)**.

> **Support Open Compute & Maintenance**: If `moonbit-corpus` helps your MoonBit tooling or code-LLM research, you can sponsor 80GB GPU compute for `v2.0` (`Qwen3.5-27B` WSD + CISPO) runs via **[Afdian (爱发电)](https://afdian.com/a/wehhew)**, or open a GitHub Issue to discuss compute grants or custom compiler-verified corpus / RLVR sandbox collaborations.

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
  note         = {Dataset (v1.6.0): \url{https://huggingface.co/datasets/wehhew/moonbit-corpus}}
}
```

If you report numbers on the locked 736-task MoonBit 1.0 holdout suite, please also cite the original benchmark paper:

```bibtex
@article{giagnorio2026noresource,
  title   = {No Resource, No Benchmarks, No Problem? Evaluating and Improving LLMs for Code Generation in No Resource Languages},
  author  = {Giagnorio, Alfonso and Martin-Lopez, Alberto and Bavota, Gabriele},
  journal = {IEEE Transactions on Software Engineering},
  year    = {2026},
  eprint  = {2606.16827},
  archivePrefix = {arXiv}
}
```
