# moonbit-corpus

[English](README.md) | **简体中文**

> 经编译器与 Wasm 沙箱严格验证的 **MoonBit 1.0** 大模型训练语料流水线（**CPT**、**SFT**、可验证 **RLVR**），完全基于官方与社区宽松协议开源 MoonBit 仓库构建。

[![在线评测看板](https://img.shields.io/badge/Dashboard-在线实测看板-2563EB?style=flat&logo=googlechrome&logoColor=white)](https://wehhew.github.io/moonbit-corpus-site/)
[![Hugging Face 数据集](https://img.shields.io/badge/Hugging_Face-Datasets-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/wehhew/moonbit-corpus)
[![魔搭社区镜像](https://img.shields.io/badge/ModelScope-魔搭镜像-624AFF?style=flat)](https://modelscope.cn/datasets/wehhew/moonbit-corpus)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MoonBit 1.0](https://img.shields.io/badge/Toolchain-MoonBit_1.0_(moonc_v1.0.0--rc1+)-7B61FF)](https://www.moonbitlang.com/)

[![moonbit-corpus 三家族在线评测看板首屏](docs/assets/dashboard_hero.png)](https://wehhew.github.io/moonbit-corpus-site/)

### 真机对比实录（`HumanEval_29_filter_by_prefix` · 贪婪单次盲写 `@1` · 零重试）

![Seed-Coder-8B 裸基线 vs 喂入 moonbit-corpus 左右分屏编译与单测实录](docs/assets/before_after_demo.gif)

`moonbit-corpus` 用来构建一套可复现、无污染、经工具链验证的训练语料，目标是让大模型真正掌握 **MoonBit 1.0**（`moonc v1.0.0-rc1+`）。项目提供 5 层质量门禁、零权限 Wasm RLVR 奖励服务（原生兼容 `verl` 与 `TRL GRPOTrainer`），以及自动化的多模型四阶段代理消融实验框架。

---

## 1. 三大家族全量 v1 真机实测结果（12 / 12 阶段收官 · 736 题锁定评测）

**阿里 `Qwen`、字节 `Seed-Coder`、Google `Gemma 4`** 三大独立模型家族锁定**完全一致的数据切分、原生 BF16 精度（`Liger-Kernel`，零 4-bit 量化损失）、`LoRA r=16` 与单卡 L4 非满轮预算**：
- `+CPT`：`120` 步（`3.93M / 47.63M` tokens = 仅 **8.2%** 轮）
- `+SFT`：`200` 步（**0.44** 轮，`1,600 / 3,607` 样本）
- `+RLVR`：`24` 步 GRPO（`192` 次零权限 Wasm 沙箱实时单测奖励）

全部采用确定性单次盲写贪婪解码（`@1`，`max_new_tokens=512`，零编译器重试）在真实 MoonBit 1.0 Wasm 沙箱中跑完 **736 道锁定保留题**（`HumanEval` 154、`MBPP` 355、`McEval-Hard` 227）。**全部 15 / 15 项第 5 层质量门禁 PASS（三大家族均 `leaked_training_docs = 0`）。**

### 跨家族横向汇总（`Baseline` → `+CPT +SFT +RLVR`）

| 模型家族 | 参数量 | Baseline `pass@1` | 最终 `+RLVR` `pass@1` | 净涨幅（`Δpp` / 倍数） | `strict_compile@1`（`--deny-warn`） | HumanEval（154） | MBPP（355） | McEval-Hard（227） | 第 5 层门禁 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen/Qwen2.5-Coder-7B`** | 7B | `2.17%` (16) | **`42.12%`** (310) *（+SFT 峰值 `42.93%`）* | **`+39.95pp` · `19.41×`** | **`65.49%`** | `44.81%` | **`55.77%`** | **`18.94%`** (`14.35×`) | **5/5 PASS** |
| **`ByteDance-Seed/Seed-Coder-8B-Base`** | 8B | `3.26%` (24) | **`41.03%`** (302) | **`+37.77pp` · `12.59×`** | **`61.41%`** | **`48.70%`** | `52.39%` | **`18.06%`** (`10.26×`) | **5/5 PASS** |
| **`google/gemma-4-E4B`** | 4B 有效 | `0.54%` (4) | **`26.22%`** (193) | **`+25.68pp` · `48.56×`** | **`62.64%`** | `27.92%` | `39.15%` | `4.85%` (`11.02×`) | **5/5 PASS** |

**核心跨家族发现：**
- **语料驱动的语法收敛**：三家截然不同的基座（包含通用多模态 `Gemma-4-E4B`），在仅吃不足 1 轮语料后，零警告编译率 `strict_compile@1` 全部紧密收敛至 **`61.41% – 65.49%`**，直接证明 MoonBit 1.0 语法掌握源于编译器验证语料本身；而语义 `pass@1` 随代码基座容量平滑扩展（`26.22% → 41.03% → 42.12%`）。
- **McEval-Hard 对比业内已发表论文**：前沿通用大模型裸跑 MoonBit McEval-Hard 均值约 ~0–1%（IEEE TSE 论文 *No Resource, No Benchmarks, No Problem?*），官方论文用 4 倍参数量的 `Qwen2.5-Coder-32B + MoonBit CPT` 达到 `25.86%`。本语料仅用 `7B/8B LoRA (r=16)` 与不到 10% CPT 语料即分别达到 **`18.94%`（Qwen-7B）** 与 **`18.06%`（Seed-8B）**，已逼近 4 倍大模型的 70–73%。

<details>
<summary>展开三大家族完整四阶段明细表（Qwen2.5-Coder-7B · Seed-Coder-8B · Gemma-4-E4B · 1.5B 先导）</summary>

#### `Qwen/Qwen2.5-Coder-7B`（736 题 · 5/5 第 5 层门禁 PASS）

| 阶段 | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **总 `pass@1`** | HumanEval（154） | MBPP（355） | McEval-Hard（227） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.372` | `4.21%` | `2.85%` | `2.17%` (16/736) | `4.55%` | `1.69%` | `1.32%` |
| **+CPT**（120 步） | **`1.290`** | `8.29%` | `0.82%` | `2.85%` (21/736) | `4.55%` | `3.94%` | `0.00%` |
| **+SFT**（200 步） | `1.302` | **`68.89%`** | **`65.49%`** | **`42.93%`** (316/736) | `44.81%` | **`57.75%`** | `18.50%` |
| **+RLVR**（24 步 GRPO） | `1.302` | `68.75%` | **`65.49%`** | **`42.12%`** (310/736) | **`44.81%`** | `55.77%` | **`18.94%`** |

#### `ByteDance-Seed/Seed-Coder-8B-Base`（736 题 · 5/5 第 5 层门禁 PASS）

| 阶段 | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **总 `pass@1`** | HumanEval（154） | MBPP（355） | McEval-Hard（227） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.347` | `5.71%` | `4.35%` | `3.26%` (24/736) | `6.49%` | `2.82%` | `1.76%` |
| **+CPT**（120 步） | **`1.278`** | `6.52%` | `1.09%` | `4.35%` (32/736) | `14.29%` | `1.13%` | `2.64%` |
| **+SFT**（200 步） | `1.279` | `63.04%` | `60.19%` | `39.95%` (294/736) | `46.75%` | **`52.68%`** | `15.42%` |
| **+RLVR**（24 步 GRPO） | `1.279` | **`64.67%`** | **`61.41%`** | **`41.03%`** (302/736) | **`48.70%`** | `52.39%` | **`18.06%`** |

#### `google/gemma-4-E4B`（736 题 · 5/5 第 5 层门禁 PASS）

| 阶段 | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **总 `pass@1`** | HumanEval（154） | MBPP（355） | McEval-Hard（227） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.580` | `1.36%` | `0.54%` | `0.54%` (4/736) | `0.65%` | `0.56%` | `0.44%` |
| **+CPT**（120 步） | **`1.312`** | `10.05%` | `2.58%` | `3.67%` (27/736) | `7.14%` | `4.23%` | `0.44%` |
| **+SFT**（200 步） | `1.330` | **`66.03%`** | `62.36%` | `26.09%` (192/736) | **`28.57%`** | `38.31%` | **`5.29%`** |
| **+RLVR**（24 步 GRPO） | `1.330` | `65.90%` | **`62.64%`** | **`26.22%`** (193/736) | `27.92%` | **`39.15%`** | `4.85%` |

#### 先导试点归档（`Qwen/Qwen2.5-Coder-1.5B` · Tesla T4 · 1.2% 小样本 · 36 题）

| 阶段 | `val_ppl` | `compile@1` | `strict_compile@1` | `pass@1` | HumanEval | MBPP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.78` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| **+CPT**（60 步） | **`1.75`** | `22.22%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| **+SFT**（60 步） | `2.30` | **`38.89%`** | **`36.11%`** | **`22.22%`** | `25.00%` | `35.29%` |
| **+RLVR**（15 步 GRPO） | `2.30` | `36.11%` | `33.33%` | **`22.22%`** | `25.00%` | `35.29%` |

</details>

---

## 2. 数据集配置（Hugging Face 多配置 Parquet）

四个 Parquet 配置共用 9 个溯源字段（`id`、`repo_cluster_id`、`assigned_stage`、`source_repo`、`source_version_or_sha`、`spdx_license`、`moonc_version`、`quality_tier`、`sha256`），并严格隔离协议与仓库簇：

| 配置 | 划分 | 全量 v1 规模 | 协议 | 用途 |
| :--- | :--- | ---: | :--- | :--- |
| **`cpt_permissive`** | `train` | **2,037 行 · 47.63M Token** | 仅宽松协议（`Apache-2.0`、`MIT`、`BSD-*`、`ISC`、`0BSD`、`Zlib`） | 继续预训练与 AST 对齐 FIM（`fim_spans`），849 个仓库簇（单簇最高占比 `1.11% <= 8%`），含 767 个 `tier1_verified` + 1,270 个 `tier2_migrated` |
| **`cpt_docs_cc_by_sa`** | `train` | **23 行** | 物理隔离的 `CC-BY-SA-4.0`（`>= 2024-07-04T00:00:00Z`） | 可选官方 `moonbit-docs` 教程，经 `git log --follow` 与 `git blame` 双重核验 |
| **`sft_permissive`** | `train` | **3,607 行** | 仅宽松协议（`0%` ShareAlike） | 多轮指令微调（`3,213` 条 `docstring_to_code` + `394` 条 `compiler_repair`），100% 通过 `moon check --deny-warn` |
| **`rl_verifiable`** | `train`、`validation` | **252 train + 23 val** | 仅宽松协议（64 个 RL 独占簇） | 零权限 Wasm RLVR 任务（`public_tests` + `hidden_tests` + 正负双探针，`ref_score = 1.0`、`cheat_score = 0.0`），供 `verl` / `TRL GRPOTrainer` 使用 |

首次全量采集覆盖全部 `mooncakes.io` 模块（解包 `4,106` 个）、官方仓库、`moonbit-docs` 及 `339` 个社区仓库，经物理协议门禁后约 `3,320` 个宽松协议模块入库。Stage 6 静态质检：`passed_static_gates = true`，`violations = []`，基准泄漏 `0`，SHA-256 精确重复 `0`，跨阶段仓库簇重叠 `0`。

---

## 3. 快速开始与本地试玩

### 一行命令本地试玩已训好的 MoonBit 1.0 模型（Ollama `Q4_K_M` GGUF）

```bash
# 通过 Hugging Face 直接拉取运行
ollama run hf.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF:Q4_K_M
ollama run hf.co/wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF:Q4_K_M
```

**已公开发布的权重仓库：**
- GGUF（`Q4_K_M`）：[`wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF)、[`wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF`](https://huggingface.co/wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF)
- 原生 BF16 LoRA（`r=16`）：[`wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA)、[`wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA)、[`wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA)

### 从 Hugging Face 加载语料

```python
from datasets import load_dataset

cpt = load_dataset("wehhew/moonbit-corpus", "cpt_permissive", split="train")
sft = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train")
rl  = load_dataset("wehhew/moonbit-corpus", "rl_verifiable", split="train")
```

### 本地复现构建流水线与沙箱评测

```bash
# 1. 安装依赖并构建 MoonBit Wasm 核心
uv sync --extra dev
moon -C mbt_core update
moon -C mbt_core build --target wasm --release

# 2. 检查工具链、Wasm 桥与单元测试
uv run mbcorpus doctor
moon -C mbt_core test --target wasm
uv run pytest -q -W error::SyntaxWarning

# 3. 运行确定性的 Wasm 沙箱消融演示（CPU 即可）
uv run mbcorpus proxy-eval --demo-sandbox --output-dir ./demo_ablation_out

# 4. 打包并试运行 Hugging Face 导出（含完整 5 层质检）
uv run mbcorpus export-hf --parquet-dir ./data/parquet --staging-dir ./data/hf_staging --dry-run

# 5. 复现可断点续跑的全量采集（Stage 1-6）
uv run python scripts/run_full_harvest.py --output-dir ./data/full_scale --workers 4 --stage2-workers 2
```

---

## 4. 流水线架构（MoonBit + Python 混合）

1. **Stage 0：原生语义核心（`mbt_core`）与沙箱**：MoonBit Wasm AST/词法分析桥（`mbt_core`），带资源上限的子进程执行（`Win32 Job Objects` / `POSIX os.killpg`），以及预热的 `SnippetSandboxPool`。
2. **Stage 1：数据采集与物理协议门禁**：`mooncakes.io` 双通道同步（Git 索引 + REST API + 传递依赖闭包），发现 `moonbitlang/*`、`moonbit-community/*` 官方仓库和 GitHub 社区仓库，按实际 `LICENSE`/`NOTICE` 文件和传递 copyleft 依赖筛选。
3. **Stage 2：去污染与仓库簇隔离**：用精确匹配、标识符归一化 k-gram 和测试 I/O 指纹，剔除与锁定基准（`HumanEval-MoonBit`、`MBPP-MoonBit`、`McEval-Hard`、`SWE-AGI`）重合的内容，再按仓库簇路由，保证 `(CPT ∪ SFT) ∩ RL = ∅`。
4. **Stage 3：CPT 构建**：`moonc` 1.0 编译检查和基于 AST 的旧版 `!` 语法安全迁移，启发式清洗，MinHash 近重复去重，AST FIM 片段提取，单簇不超过 8% 的封顶。
5. **Stage 4：SFT 构建**：从源码签名生成样本（`docstring_to_code`），基于编译器诊断合成修复样本（`compiler_repair`），全部经 `moon check --deny-warn` 验证。
6. **Stage 5：RLVR 构建与奖励服务**：构建多文件任务，配正向参考探针、常量桩负向探针和 AST/词法反作弊扫描，在 `configs/empty_wasm_policy.json`（`{}`）零权限 Wasm 环境中执行（`verl` 用 `compute_score`，`TRL` 用 `trl_reward_func`）。
7. **Stage 6：5 层质检、HF 打包与代理消融**：自动生成 `quality_report.json`、`THIRD_PARTY_NOTICES.md`、`spot_check_samples.md`，本地 `datasets.load_dataset` 校验，以及多家族四阶段真机消融（`Baseline -> +CPT -> +SFT -> +RLVR`，支持 vLLM 批量推理与 Liger-Kernel 纯 BF16 训练）。

---

## 5. 开放排行榜、社区语料共建与路线图

- **开放社区排行榜**：欢迎提交任意开源、闭源或自训模型（DeepSeek / Claude / GPT / Qwen / Gemma 等）在锁死 736 题 MoonBit 1.0 基准（`Greedy @1`、`max_new_tokens=512`、零重试、零泄露）上的实测结果，向 [`wehhew/moonbit-corpus-site`](https://github.com/wehhew/moonbit-corpus-site/pulls) 提交 `metrics/benchmarks.json` PR 即可上榜。
- **推荐宽松协议数据源**：欢迎向 [`configs/community_sources.yaml`](configs/community_sources.yaml) 提 PR 推荐更多宽松协议 MoonBit 1.0 仓库（仅交清单不交源码，自动过 `mbcorpus precheck-incoming` 4 层预查重门禁）。
- **满轮训练与大模型扩展**：突破当前单卡 L4 非满轮代理预算（8.2% CPT / 0.44 轮 SFT），推进**全量 1+ Epoch CPT（47.63M tokens）**、**多轮 SFT**、**更大 GRPO 组数（`G=8`）**以及 **12B–32B** 基座。欢迎在 Issue 中交流算力或面向其他新兴语言/私有 DSL 的编译器验证语料与 RLVR 沙箱合作。

---

## 6. 文档索引

- [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md)：混合架构、安全隔离、Parquet 结构和 6 阶段流水线设计。
- [`docs/QUALITY_ASSURANCE.md`](docs/QUALITY_ASSURANCE.md)：5 层自动质检门禁、反作弊探针和代理验证标准。
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md)：分支保护（`main` / `dev`）、并行任务 DAG 和开发约定。
- [`CONTRIBUTING.md`](CONTRIBUTING.md)：贡献指南、本地测试方法和协议/去污染规则（英文）。
- [`LICENSE`](LICENSE)：Apache License 2.0（流水线源码）。

---

## 7. 引用（BibTeX）

```bibtex
@misc{moonbit_corpus_2026,
  title        = {moonbit-corpus: Compiler- and Wasm-Sandbox-Verified MoonBit 1.0 LLM Training Corpus},
  author       = {wehhew},
  year         = {2026},
  howpublished = {\url{https://github.com/wehhew/moonbit-corpus}},
  note         = {Dataset: \url{https://huggingface.co/datasets/wehhew/moonbit-corpus}}
}
```
