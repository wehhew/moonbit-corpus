# moonbit-corpus

**English** | [简体中文](README.zh-CN.md)

> Compiler- and Wasm-sandbox-verified **MoonBit 1.0** LLM training corpus (**CPT**, single- & multi-turn **SFT**, and verifiable **RLVR**), built strictly from official and community permissive open-source MoonBit repositories.

[![Live Dashboard](https://img.shields.io/badge/Dashboard-Live_Benchmarks-2563EB?style=flat&logo=googlechrome&logoColor=white)](https://wehhew.github.io/moonbit-corpus-site/)
[![Hugging Face Dataset](https://img.shields.io/badge/Hugging_Face-Datasets_v1.5-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/wehhew/moonbit-corpus)
[![v1.5 GGUF (4.46 GiB)](https://img.shields.io/badge/Ollama_GGUF-v1.5_Q4__K__M-0EA5E9?style=flat)](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF)
[![ModelScope Mirror](https://img.shields.io/badge/ModelScope-Dataset_Mirror-624AFF?style=flat)](https://modelscope.cn/datasets/wehhew/moonbit-corpus)
[![Afdian Sponsor](https://img.shields.io/badge/Sponsor-Afdian-946CE6?style=flat)](https://afdian.com/a/wehhew)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MoonBit 1.0](https://img.shields.io/badge/Toolchain-MoonBit_1.0_(moonc_v1.0.0--rc1+)-7B61FF)](https://www.moonbitlang.com/)

[![moonbit-corpus interactive benchmark dashboard](docs/assets/dashboard_hero.png)](https://wehhew.github.io/moonbit-corpus-site/)

### Before vs. After on Real MoonBit 1.0 (`HumanEval_29_filter_by_prefix`, Greedy @1, 0 Retries)

![Seed-Coder-8B Baseline vs +moonbit-corpus split-screen compiler and Wasm test comparison](docs/assets/before_after_demo.gif)

`moonbit-corpus` constructs a reproducible, contamination-free, toolchain-verified training suite so large language models can genuinely master **MoonBit 1.0** (`moonc v1.0.0-rc1+`), paired with a 5-layer quality assurance gate, a zero-leak multi-turn `moonc` evaluation CLI (`mbcorpus eval-bench`), a zero-privilege Wasm RLVR reward server (`verl` & `TRL GRPOTrainer`), and a self-contained wheel (`pip install .`) with bundled configs and `mbt_core` Wasm.

---

## 1. `v1.5.0` Flagship Empirical Proof (736 Locked Holdouts · 0 Leaks)

Evaluated inside a real **MoonBit 1.0 Wasm sandbox** across **736 locked holdout tasks** (`HumanEval`: 154, `MBPP`: 355, `McEval-Hard`: 227) with unified BF16 precision, paired exact McNemar testing, and strict zero-leakage multi-turn compiler feedback (`check_impl_only` never mounts `*_wbtest.mbt` or leaks assertions). Post-training decontamination confirmed **`leaked_training_docs = 0`** and **`#cfg = 0`** across all SFT/RL splits.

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

## 2. Core Dataset Configurations (`v1.5` Multi-Config Parquet · `v1.0` Tag Preserved)

All four Parquet configurations share 9 provenance columns (`id`, `repo_cluster_id`, `assigned_stage`, `source_repo`, `source_version_or_sha`, `spdx_license`, `moonc_version`, `quality_tier`, `sha256`), enforce strict permissive licensing and cluster isolation (`(CPT ∪ SFT) ∩ RL = ∅`), and pass 100% of Layer 1–5 QA gates (`passed_static_gates = true`, `violations = []`, `holdout_leak_count = 0`, `forbidden_cfg_attribute = 0`).

| Config | Splits | `v1.5` Size (vs. `v1.0`) | License Regime | Purpose & `v1.5` Upgrades |
| :--- | :--- | ---: | :--- | :--- |
| **`cpt_permissive`** | `train` | **2,037 rows · 47.63M tokens** *(unchanged)* | Strictly permissive (`Apache-2.0`, `MIT`, `BSD-*`, `ISC`, `0BSD`, `Zlib`) | Base continual pre-training & AST-aligned FIM (`fim_spans`), 849 clusters (max single-cluster share `1.11% <= 8%`), 767 `tier1_verified` + 1,270 `tier2_migrated` |
| **`cpt_docs_cc_by_sa`** | `train` | **23 rows** *(unchanged)* | Isolated `CC-BY-SA-4.0` (`>= 2024-07-04T00:00:00Z`) | Opt-in official `moonbit-docs` tutorials verified via dual `git log --follow` + `git blame` |
| **`sft_permissive`** | `train` | **4,528 rows** *(+25.5% vs. 3,607)* | Strictly permissive (`0%` ShareAlike) | `2,726` `docstring_to_code` + `1,081` single-turn + **`721` unique on-policy multi-turn `compiler_repair` (`15.92%`)**; `93.29%` non-`[E3002]` across 24 real `moonc` codes; `1,104` `test_verified`; `0` `#cfg`; `100% <= 4,096` tok |
| **`rl_verifiable`** | `train`, `validation` | **379 train + 36 val = 415** *(+50.9% vs. 275)* | Strictly permissive (`73` `rl_exclusive` clusters, 100% organic) | Single-`pub fn` slim tasks (**`100%`** `prompt <= 3,072 tok & ref <= 2,000 chars`, up from `0.73%`), independent `hidden_tests` N2/N3 anti-cheat probes, `0` external synthetic translations, `0` `#cfg` |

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

### Load the Dataset (`v1.5` Default or Pinned `v1.0`)

```python
from datasets import load_dataset

cpt = load_dataset("wehhew/moonbit-corpus", "cpt_permissive", split="train")
sft = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train")  # 4,528 rows (v1.5)
rl  = load_dataset("wehhew/moonbit-corpus", "rl_verifiable", split="train")   # 379 train + 36 val

# Reproducibility: v1.0 remains permanently pinned via revision="v1.0"
sft_v1 = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.0")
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

1. **Stage 0 — Native Semantic Core (`mbt_core`) & Sandbox**: A MoonBit Wasm AST/lexer bridge (`mbt_core`) bundled into the Python wheel, bounded subprocess execution (`Win32 Job Objects` / `POSIX os.killpg`), and a pre-warmed `SnippetSandboxPool` (`check_impl_only` + `verify_submission`).
2. **Stage 1 — Ingestion & Physical License Gate**: Dual-channel `mooncakes.io` registry sync (Git index + REST API + transitive dependency closure), official `moonbitlang/*` / `moonbit-community/*` + GitHub community repository discovery, and physical `LICENSE`/`NOTICE` + transitive copyleft screening.
3. **Stage 2 — Decontamination & Cluster Isolation**: Exact/alpha-normalized k-gram and test-I/O fingerprint scrubbing across all SFT turns and RL fields against locked holdouts (`HumanEval-MoonBit`, `MBPP-MoonBit`, `McEval-Hard`, `SWE-AGI`), guaranteeing `(CPT ∪ SFT) ∩ RL = ∅`.
4. **Stage 3 — CPT Builder**: `moonc` 1.0 check & AST-safe legacy bang migration, heuristic hygiene pruning, MinHash near-dedup, AST FIM span extraction, and `<= 8%` anti-dominance cluster capping.
5. **Stage 4 — SFT Builder (Single- & Multi-Turn)**: Source-signature extraction (`docstring_to_code`), multi-error-code compiler mutation synthesis, and zero-API-cost on-policy multi-turn `moonc` repair trajectory generation (`scripts/generate_multiturn_repair_sft.py`), dual-verified under standalone `moon check --deny-warn` + isolated package `moon test` with `#cfg(...)` strictly banned.
6. **Stage 5 — RLVR Builder & Reward Server**: Single-`pub fn` slim organic tasks (`100% <= 3,072 tok` prompt) with independent `hidden_tests` N2/N3 anti-cheat probes, AST/lexer linting, and `configs/empty_wasm_policy.json` (`{}`) zero-privilege Wasm execution (`compute_score` for `verl`, `trl_reward_func` for `TRL`).
7. **Stage 6 — 5-Layer QA Audit, `eval-bench` & 5-Way Ablation**: Automated `quality_report.json`, `THIRD_PARTY_NOTICES.md`, `spot_check_samples.md`, standalone `mbcorpus eval-bench` CLI (1-turn / zero-leak 3-turn / multi-sample / paired exact McNemar), and single-24GB BF16 + 4-bit QLoRA GRPO ablation harness (`proxy_eval.py`).

---

## 5. Open Leaderboard, Roadmap & Compute Sponsorship

- **Open Community Leaderboard**: Evaluate any open, frontier, or fine-tuned model (DeepSeek, Claude, GPT, Qwen, Gemma, or custom checkpoints) via `mbcorpus eval-bench` on the locked 736-task MoonBit 1.0 suite and open a PR to [`wehhew/moonbit-corpus-site`](https://github.com/wehhew/moonbit-corpus-site/pulls) (`metrics/benchmarks.json`) to appear on the live dashboard.
- **Contribute Permissive Sources**: Suggest additional permissive MoonBit 1.0 repositories via [`configs/community_sources.yaml`](configs/community_sources.yaml) (manifest-only, screened by `mbcorpus precheck-incoming` against `reports/v1_5_dedup_index.json.gz`).
- **`v2.0` Scaling & RLVR Roadmap**: Full-epoch CPT (`47.63M` tokens) on 14B–32B backbones, organic RLVR task expansion paired with **CISPO (`loss_type="cispo"`) + dynamic zero-variance prompt filtering**, and frontier-model benchmark baselines on the same 736-task ruler.

> **Support Open Compute & Maintenance**: If `moonbit-corpus` helps your MoonBit tooling or code-LLM research, you can sponsor GPU compute for full-epoch CPT / 14B–32B `v2.0` runs via **[Afdian (爱发电)](https://afdian.com/a/wehhew)**, or open a GitHub Issue to discuss compute grants or custom compiler-verified corpus / RLVR sandbox collaborations.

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
  note         = {Dataset (v1.5): \url{https://huggingface.co/datasets/wehhew/moonbit-corpus}}
}
```
