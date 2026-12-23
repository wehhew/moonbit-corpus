# moonbit-corpus

[English](README.md) | **简体中文**

> 经编译器与 Wasm 沙箱严格验证的 **MoonBit 1.0** 大模型训练语料流水线（**CPT**、单轮与多轮自修复 **SFT**、可验证 **RLVR**），完全基于官方与社区宽松协议开源 MoonBit 仓库构建。

[![在线评测看板](https://img.shields.io/badge/Dashboard-在线实测看板-2563EB?style=flat&logo=googlechrome&logoColor=white)](https://wehhew.github.io/moonbit-corpus-site/)
[![Hugging Face 数据集 v1.6.0](https://img.shields.io/badge/Hugging_Face-Datasets_v1.6.0_(30.6K_rows)-FFD21E?style=flat&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/wehhew/moonbit-corpus)
[![v1.5 GGUF (4.46 GiB)](https://img.shields.io/badge/Ollama_GGUF-v1.5_Q4__K__M-0EA5E9?style=flat)](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF)
[![魔搭社区镜像](https://img.shields.io/badge/ModelScope-魔搭镜像-624AFF?style=flat)](https://modelscope.cn/datasets/wehhew/moonbit-corpus)
[![爱发电赞助](https://img.shields.io/badge/爱发电-支持算力-946CE6?style=flat)](https://afdian.com/a/wehhew)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![MoonBit 1.0](https://img.shields.io/badge/Toolchain-MoonBit_1.0_(moonc_v1.0.0--rc1+)-7B61FF)](https://www.moonbitlang.com/)

[![moonbit-corpus 在线实测看板首屏](docs/assets/dashboard_hero.png)](https://wehhew.github.io/moonbit-corpus-site/)

### 真机对比实录（`HumanEval_29_filter_by_prefix` · 贪婪单次盲写 `@1` · 零重试）

![Seed-Coder-8B 裸基线 vs 喂入 moonbit-corpus 左右分屏编译与单测实录](docs/assets/before_after_demo.gif)

`moonbit-corpus` 用来构建一套可复现、无污染、经工具链验证的训练语料，目标是让大模型真正掌握 **MoonBit 1.0**（`moonc v1.0.0-rc1+`）。项目提供 5 层质量门禁、零泄露多轮 `moonc` 评测工具（`mbcorpus eval-bench`）、零权限 Wasm RLVR 奖励服务（原生兼容 `verl` 与 `TRL GRPOTrainer` / **CISPO**）、两阶段 WSD `tier1_verified` CPT 退火、`Qwen3.5-27B` 多模态混合架构无损微调支持，以及内嵌配置与 `mbt_core` Wasm 核心的独立 Python 包（`pip install .` 开箱即用）。

> **`v1.6.0` 发版说明（SFT 扩质与均衡化重磅升级 · Issue #99 P0）**：在 `v1.5.1` 的 `210.43M` CPT 与 `1,092` 道实机 Wasm 验真 RLVR 基础上，`v1.6.0` 将 `sft_permissive` 扩容 **`2.84×`** 至 **`21,223` 条零警告编译验真指令样本（四配置总计 `30,646` 条）**，SFT 覆盖 CPT 仓库簇由 `38.6%` 跃升至 **`87.12%`（`2,002 / 2,298` 簇）**，新增 2 类经真 Wasm 单测验真任务（**`code_to_test` `318` 条**、**`semantic_bugfix` `96` 条**），有机多轮 `moonc` 修复扩容至 **`3,471` 条（`16.35%`）**，机械 getter 压降至 **`9.999%`（`<= 10.0%`）**，并扩充 Layer 3 15 项核心语法矩阵（含 `async_fn`、`view_types`、`lexmatch`），全量通过 5 层静态门禁与 736 题去污（**`0` 泄露、`0` 违规**）。下方已公开发布的 7B GGUF/LoRA 模型权重（`52.04%` BF16 / `51.09%` Q4_K_M）仍为 **`v1.5.0` 训练版本**，后续获得 80GB 算力后将基于 `v1.6.0` 语料冲刺 `v2.0`（`Qwen3.5-27B` + CISPO）。

---

## 1. `v1.5.0` 模型核心实测结果（736 题锁定评测 · 全链路 0 泄露）

全部在真实 **MoonBit 1.0 Wasm 沙箱** 中跑完 **736 道锁定保留题**（`HumanEval` 154、`MBPP` 355、`McEval-Hard` 227，源自 Giagnorio、Martin-Lopez & Bavota 发表于 IEEE TSE 2026 的论文 *《No Resource, No Benchmarks, No Problem? Evaluating and Improving LLMs for Code Generation in No Resource Languages》*，[`arXiv:2606.16827`](https://arxiv.org/abs/2606.16827) / [`Devy99/no-resource-pl-study`](https://github.com/Devy99/no-resource-pl-study)），统一 BF16 精度对齐、附带配对精确 McNemar 统计显著性检验；多轮修复严格零泄露（`check_impl_only` 绝不挂载 `*_wbtest.mbt` 或泄露任何测试断言）。训后全量去污复检确认 **`leaked_training_docs = 0`**、SFT/RL 全链路 **`#cfg = 0`**。

> **评测范围与能力边界（如实说明）**：736 题基准主要考核单文件算法实现、MoonBit 1.0 语法惯用法与编译器报错自修复。相比官方 [`moonbitlang/SWE-AGI`](https://github.com/moonbitlang/SWE-AGI)（已永久锁定在本仓去污黑名单内、天然零污染）所考察的 `1,000–10,000` 行生产级跨模块系统工程、复杂并发与深层性能优化，7B/8B + 4K 上下文微调模型更适合定位为高速本地补全与单文件编码助手，而非独立驾驭大型项目的系统架构师。向 27B–32B 基座、长上下文跨文件打包与多文件/`SWE-AGI` 评测演进已正式列入 `v2.0` 路线图。

### A. 5 组无混杂消融与 `v1.5` 终版实测（`Qwen/Qwen2.5-Coder-7B` · 单卡 L4 24GB）

| 组别 / 模型 | 评测口径（`max_tok` / 轮数） | BF16 `val_ppl` ↓ | `compile@1` | `strict@1` | **总 `pass@1`** | HumanEval（154） | MBPP（355） | McEval-Hard（227） | 3t 编译挽回率 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-Coder-7B` Base 零样本 | 512 / 1t | `1.684` | `4.08%` | `2.85%` | `2.31%` (17) | `4.55%` | `1.97%` | `1.32%` | — |
| `Qwen2.5-Coder-7B-Instruct` 零样本 | 512 / 1t | — | `11.14%` | `10.87%` | `8.70%` (64) | `3.90%` | `15.49%` | `1.32%` | — |
| **Arm A**（纯 `SFT-only`，`--skip-cpt`，1.0 ep） | 512 / 1t | `1.313` | `63.86%` | `60.33%` | `40.08%` (295) | `44.81%` | `53.24%` | `16.30%` | `37.31%`（3t: `46.20%`） |
| **Arm B**（`CPT 400 + SFT 1.0 ep`，181 多轮） | 512 / 1t | **`1.263`** | `77.17%` | `73.91%` | `46.20%` (340) | `51.95%` | `57.18%` | `25.11%` | `22.86%`（3t: `48.51%`） |
| **Arm C**（`+RLVR`，4-bit GRPO `G=8`，80 步） | 512 / 1t | **`1.263`** | `77.85%` | `74.46%` | `46.06%` (339) | `51.30%` | `56.62%` | **`25.99%`** | `21.30%`（3t: `47.42%`） |
| *`v1.0` 公开 LoRA（历史参考线）* | 512 / 1t | — | `68.34%` | `64.95%` | `42.53%` (313) | `46.10%` | `56.06%` | `18.94%` | — |
| *`v1.0` 公开 LoRA（历史参考线）* | 1024 / 3t | — | `81.93%` | `77.17%` | `49.86%` (367) | `55.19%` | `62.25%` | `26.87%` | `39.27%` (86/219) |
| **`v1.5` 终版（`Arm B+`，BF16，721 多轮）** | **512 / 1t** | `1.265` | `76.36%` | `72.15%` | **`47.01%`** (346) | `53.25%` | `57.75%` | **`25.99%`** | — |
| **`v1.5` 终版（`Arm B+`，BF16，721 多轮）** | **512 / 3t** | `1.265` | `85.19%` | `80.30%` | **`51.36%`** (378) | `58.44%` | `61.13%` | `31.28%` | `35.50%` (60/169) |
| **`v1.5` 终版（`Arm B+`，BF16，721 多轮）** | **1024 / 1t** | `1.265` | `79.21%` | `74.59%` | **`47.28%`** (348) | `54.55%` | `58.03%` | `25.55%` | — |
| **`v1.5` 终版（`Arm B+`，BF16，721 多轮）** | **1024 / 3t** | `1.265` | **`87.36%`** | **`82.47%`** | **`52.04%`** (383) | **`60.39%`** | `61.13%` | **`32.16%`** | **`40.00%`** (62/155) |
| **`v1.5` Ollama `Q4_K_M` GGUF（`4.46 GiB`）** | **512 / 1t** | — | `77.58%` | `73.23%` | **`46.74%`** (344) | `51.95%` | **`59.15%`** | `23.79%` | — |
| **`v1.5` Ollama `Q4_K_M` GGUF（`4.46 GiB`）** | **1024 / 1t** | — | **`80.16%`** | `74.73%` | **`47.83%`** (352) | `54.55%` | **`59.15%`** | `25.55%` | — |
| **`v1.5` Ollama `Q4_K_M` GGUF（`4.46 GiB`）** | **1024 / 3t** | — | **`87.36%`** | `81.39%` | **`51.09%`** (376) | `58.44%` | `61.13%` | `30.40%` | `37.58%` (56/149) |

> 多采样（`n=5, T=0.2, max_new_tokens=512`）：`Arm B+` 无偏 **`pass@1 = 46.74%` / `pass@5 = 58.42%`**（`Arm B`：`46.01% / 58.70%`；`Arm C`：`45.68% / 57.07%`）。

### B. `v1.5` 四项关键科研与工程发现

1. **CPT 与有机多轮 SFT 的独立因果验证（配对精确 McNemar）**：
   - **CPT 相对纯 SFT 净增益（`Arm B` vs `Arm A`）**：仅追加 400 步（`~13.1M` tokens）MoonBit CPT，单轮 `pass@1` 暴涨 **`+6.11pp`（`+45` 题，`p = 0.00015`）**、`McEval-Hard` 大涨 **`+8.81pp`（`p = 0.0029`）**、BF16 `val_ppl` 同步降 **`-0.050`**（`1.313 → 1.263`），正面证伪“涨分全靠对话模板”（`Instruct` 零样本仅 `8.70%`）。
   - **纯有机多轮修复轨迹（`Arm B+` vs `Arm B`）**：将独立 on-policy 多轮 `moonc` 修复轨迹从 `181` 条（`4.5%`）扩充至 **`721` 条（`15.92%`）** 后，3-turn `pass@1` 在 512（**`+2.85pp, p = 0.0257`**）与 1024（**`+3.13pp, p = 0.0128`**）双口径均统计显著胜出，原地照抄失败数锐减 **`-41.3%`**，且 1-turn 同步再涨 `+0.81pp ~ +1.08pp`。相比 `v1.0`，`Arm B+` 四个口径全面反超（512 1t **`+4.48pp, p = 0.0032`**；1024 1t **`+3.94pp, p = 0.0087`**），7B 在高难 `McEval-Hard` 上（单轮 `25.99%` / 三轮 `32.16%`）已追平并反超 4 倍参数量的 `Qwen2.5-Coder-32B + CPT` 论文参考线（`25.86%`）。
2. **Base 模型 `lm_head` EOS 停止符底层机制发现（PR #80）**：
   - 探针实测表明，`Qwen/Qwen2.5-Coder-7B` Base 冻结的 `lm_head.weight` 中，`<|im_end|>`（`151645`）是未预训练的极小随机行（`L2 = 0.293`），比预训练过的 `<|endoftext|>`（`151643`, `L2 = 0.807`）小 `2.8×`。普通 LoRA 监督 `<|im_end|>` 导致闭合代码块后 EOS 概率仅 `0.0225%`，造成 `v1.0` 在 `1024` 上限下仍有 **`225 / 736`（`30.6%`）** 截断、GRPO `clipped_ratio = 1.00`。
   - 改为在 Base 模型 SFT 末位监督 `tokenizer.eos_token_id`（`<|endoftext|>`）后，自然停止概率跃升至 **`99.9978%`**，`1024` 截断数从 **`225` 骤降至 `1`**（`99.86%` 干净收尾），4-bit GRPO 提速 **`2.8×`**（`clipped_ratio: 1.00 → 0.019`）。
3. **4.46 GiB `Q4_K_M` 量化近零掉点**：
   - 在真机 Ollama（Token 渲染与 HF `apply_chat_template` 100% 逐字节一致）全量 736 题实测：`512 1t` 仅掉 **`0.27pp`**（`p = 0.90`），`1024 1t` 反超 BF16 **`+0.54pp`**（**`80.16% compile@1` / `47.83% pass@1`**），`1024 3t` 达到 **`51.09% pass@1` / `87.36% compile@1`**。
4. **小规模纯有机 RLVR 饱和现象的如实披露**：
   - 单卡 24GB 4-bit QLoRA GRPO（`G=4~8`，显存仅 `11–15 GiB`，零 OOM）在较弱 SFT 基座上净涨 **`+0.95pp`**（`41.44% → 42.39%`）。但在强 `CPT+SFT`（`46.20%`）起点上（`Arm B → Arm C`, `G=8`, 80 步），RLVR 虽推动三口径 `compile@1` 全涨（1t `77.85%` / 3t `81.93%`）并将 `McEval-Hard` 拉至 **`25.99%`**（较 `v1.0` `+7.05pp, p = 0.009`），但因 `379` 道纯有机训练题中 **`~66%` 出现组内零方差**，总 `pass@1` 统计持平（`-0.14pp, p = 1.0`）且 `pass@5` 略微收紧（`58.70% → 57.07%`）。因此 `v1.5.0` 正式主力权重采用综合最强的 **`Arm B+`**，并将 **CISPO（`loss_type="cispo"`）+ 零方差动态过滤 + 有机 RL 题库扩容** 排入 `v2.0` 专项。

### C. 跨家族泛化实证（`v1.0` 三大家族 12 / 12 阶段 · 736 题锁定评测）

**阿里 `Qwen`、字节 `Seed-Coder`、Google `Gemma 4`** 三大独立家族在一致的非满轮原生 BF16 预算（8.2% CPT + 0.44 轮 SFT + 24 步 GRPO，全链路 0 泄露）下，零警告编译率全部收敛至 **`61.41% – 65.49%`**：

| 模型家族（`v1.0` 非满轮预算） | 参数量 | Baseline `pass@1` | 最终 `+RLVR` `pass@1` | 净涨幅（`Δpp` / 倍数） | `strict_compile@1` | HumanEval（154） | MBPP（355） | McEval-Hard（227） | 第 5 层门禁 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`Qwen/Qwen2.5-Coder-7B`** | 7B | `2.17%` (16) | **`42.12%`** (310) *（+SFT `42.93%`）* | **`+39.95pp` · `19.41×`** | **`65.49%`** | `44.81%` | **`55.77%`** | **`18.94%`** | **5/5 PASS** |
| **`ByteDance-Seed/Seed-Coder-8B-Base`** | 8B | `3.26%` (24) | **`41.03%`** (302) | **`+37.77pp` · `12.59×`** | **`61.41%`** | **`48.70%`** | `52.39%` | **`18.06%`** | **5/5 PASS** |
| **`google/gemma-4-E4B`** | 4B 有效 | `0.54%` (4) | **`26.22%`** (193) | **`+25.68pp` · `48.56×`** | **`62.64%`** | `27.92%` | `39.15%` | `4.85%` | **5/5 PASS** |

<details>
<summary>展开 v1.0 三大家族完整四阶段明细表（Qwen2.5-Coder-7B · Seed-Coder-8B · Gemma-4-E4B · 1.5B 先导）</summary>

#### `Qwen/Qwen2.5-Coder-7B`（`v1.0` · 736 题 · 5/5 第 5 层门禁 PASS）

| 阶段 | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **总 `pass@1`** | HumanEval（154） | MBPP（355） | McEval-Hard（227） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.372` | `4.21%` | `2.85%` | `2.17%` (16/736) | `4.55%` | `1.69%` | `1.32%` |
| **+CPT**（120 步） | **`1.290`** | `8.29%` | `0.82%` | `2.85%` (21/736) | `4.55%` | `3.94%` | `0.00%` |
| **+SFT**（200 步） | `1.302` | **`68.89%`** | **`65.49%`** | **`42.93%`** (316/736) | `44.81%` | **`57.75%`** | `18.50%` |
| **+RLVR**（24 步 GRPO） | `1.302` | `68.75%` | **`65.49%`** | **`42.12%`** (310/736) | **`44.81%`** | `55.77%` | **`18.94%`** |

#### `ByteDance-Seed/Seed-Coder-8B-Base`（`v1.0` · 736 题 · 5/5 第 5 层门禁 PASS）

| 阶段 | `val_ppl` ↓ | `compile@1` | `strict_compile@1` | **总 `pass@1`** | HumanEval（154） | MBPP（355） | McEval-Hard（227） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | `1.347` | `5.71%` | `4.35%` | `3.26%` (24/736) | `6.49%` | `2.82%` | `1.76%` |
| **+CPT**（120 步） | **`1.278`** | `6.52%` | `1.09%` | `4.35%` (32/736) | `14.29%` | `1.13%` | `2.64%` |
| **+SFT**（200 步） | `1.279` | `63.04%` | `60.19%` | `39.95%` (294/736) | `46.75%` | **`52.68%`** | `15.42%` |
| **+RLVR**（24 步 GRPO） | `1.279` | **`64.67%`** | **`61.41%`** | **`41.03%`** (302/736) | **`48.70%`** | `52.39%` | **`18.06%`** |

#### `google/gemma-4-E4B`（`v1.0` · 736 题 · 5/5 第 5 层门禁 PASS）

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

## 2. 数据集配置（`v1.6.0` 多配置 Parquet · `v1.5.1` / `v1.5` / `v1.0` Tag 永久留档）

四个 Parquet 配置（总计 **`30,646`** 条记录）共用 9 个溯源字段（`id`、`repo_cluster_id`、`assigned_stage`、`source_repo`、`source_version_or_sha`、`spdx_license`、`moonc_version`、`quality_tier`、`sha256`），严格隔离协议与仓库簇（`(CPT ∪ SFT) ∩ RL = ∅`），全部通过 5 层静态门禁与全量去污审计（`passed_static_gates = true`、`violations = []`、`holdout_leak_count = 0`、`forbidden_cfg_attribute = 0`、`total_sha256_duplicates = 0`）。

| 配置 | 划分 | `v1.6.0` 规模（对比 `v1.5.1`） | 协议 | 用途与 `v1.6.0` 升级点 |
| :--- | :--- | ---: | :--- | :--- |
| **`cpt_permissive`** | `train` | **8,308 包 · 210.43M Token** *（字节级一致）* | 仅宽松协议（`Apache-2.0`、`MIT`、`BSD-*`、`ISC`、`0BSD`、`Zlib`） | 全生态 MoonBit 1.0 续训与 AST 对齐 FIM，覆盖 **2,298** 个独立簇（单簇最高占比 **`1.06% <= 8%`**）；含 **`3,540` 个 `tier1_verified`（`89.94M` tok，`5.09×` v1.5.0）** 可直接用于 WSD 退火 + `4,768` 个 `tier2_migrated`（`120.49M` tok）；`0` 巨型自动生成字库倾倒 |
| **`cpt_docs_cc_by_sa`** | `train` | **23 篇 · 7,293 tok** *（原片保留）* | 物理隔离的 `CC-BY-SA-4.0`（`>= 2024-07-04T00:00:00Z`） | 可选官方 `moonbit-docs` 教程，经 `git log --follow` 与 `git blame` 双重核验 |
| **`sft_permissive`** | `train` | **21,223 行** *（较 7,462 增 2.84×）* | 仅宽松协议（`0%` ShareAlike） | **覆盖 `2,002 / 2,298`（`87.12%`）CPT 仓库簇**（原 `38.6%`）；4 类验真任务：`11,002` 条 `docstring_to_code` + `9,807` 条 `compiler_repair`（含 **`3,471` 条有机多轮 / `16.35%`**、**`94.97%` 非 `[E3002]`** 覆 20+ 报错码）+ **`318` 条 `code_to_test`** + **`96` 条 `semantic_bugfix`**；**`3,051` 条 `test_verified`**（内联含测 `488/488 = 100%`）；机械 getter **`9.999% <= 10.0%`**；`#cfg` 清零；100% `<= 4,096` tok |
| **`rl_verifiable`** | `train`、`validation` | **1,056 train + 36 val = 1,092 题** *（字节级一致）* | 仅宽松协议（**125** 个 RL 独占簇） | **`1,092 / 1,092`（100.0%）通过 `{}` 零权限 Wasm 实机审计（0 超时）**：`542` 挖空实现（含 `fn` / `Type::method` / `TopImpl` / 多函数回退）+ `245` 离线外依纯 Wasm（配 `16` 模块 `offline_mooncakes_bundle.tar.gz`）+ `269` SWE-smith 语义 Bug-Fix（含 2-Bug 复合题）+ **`36` 道与 v1.5.0 字节级冻结一致的 `rl_val`**；100% 满足 `prompt <= 3,072 tok & ref <= 2,000 chars`；`#cfg` 清零 |

---

## 3. 快速开始、本地 Ollama 与 IDE 接入

### 3 行命令本地运行 `v1.5` 4.46 GiB MoonBit 1.0 模型（单轮 `47.8%` / 三轮 `51.1%`）

```bash
# 下载实测验证的 Q4_K_M GGUF 与精确对齐 ChatML + Base-EOS 停止符的 Modelfile
curl -L -o Qwen2.5-Coder-7B-MoonBit-1.5-Q4_K_M.gguf \
  https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF/resolve/main/Qwen2.5-Coder-7B-MoonBit-1.5-Q4_K_M.gguf
curl -L -o Modelfile \
  https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF/resolve/main/Modelfile

ollama create moonbit-qwen7b-v1.5 -f Modelfile
ollama run moonbit-qwen7b-v1.5
```

**已公开发布的开源权重仓库（Apache-2.0）：**
- **`v1.5` 主力推荐（`Arm B+`）**：
  - GGUF（`Q4_K_M`, 4.46 GiB）：[`wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-GGUF)
  - 独立直挂 BF16 PEFT LoRA（`r=32, alpha=64`，直接挂 `Qwen/Qwen2.5-Coder-7B`）：[`wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-LoRA`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.5-LoRA)
- **`v1.0` 三家族归档**：
  - GGUF（`Q4_K_M`）：[`wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-GGUF)、[`wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF`](https://huggingface.co/wehhew/Seed-Coder-8B-MoonBit-1.0-GGUF)
  - 原生 BF16 LoRA（`r=16`）：[`wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Qwen2.5-Coder-7B-MoonBit-1.0-LoRA)、[`wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Seed-Coder-8B-MoonBit-1.0-LoRA)、[`wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA`](https://huggingface.co/wehhew/Gemma-4-E4B-MoonBit-1.0-LoRA)

### 极简 IDE 接入（`Continue.dev` 纯补全与对话，无需 Agent 工具调用）

在 `~/.continue/config.yaml` 中加入本地 Ollama 模型：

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

### 一键评测任意模型（含零泄露多轮 `moonc` 自修复 CLI：`mbcorpus eval-bench`）

```bash
# 直接安装独立 wheel（内嵌全部配置与 mbt_core Wasm，兼容只读 site-packages）
pip install .

# 在锁定 736 题 MoonBit 1.0 沙箱评测本地 Ollama 或任意 OpenAI 兼容接口
mbcorpus eval-bench \
  --provider ollama \
  --model moonbit-qwen7b-v1.5 \
  --max-turns 3 \
  --max-new-tokens 1024 \
  --output-dir ./eval_out/v1_5_3turn
```

### 从 Hugging Face 加载语料（默认 `v1.6.0`，永久保留 `v1.5.1` / `v1.5` / `v1.0` Tag）

```python
from datasets import load_dataset

cpt = load_dataset("wehhew/moonbit-corpus", "cpt_permissive", split="train")  # 8,308 包 (210.43M tok)
sft = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train")  # 21,223 条 (v1.6.0, 含 3,471 多轮)
rl  = load_dataset("wehhew/moonbit-corpus", "rl_verifiable", split="train")   # 1,056 train + 36 冻结 val

# 如需复现早期版本，直接按 Tag 指定 revision
sft_v151 = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.5.1")  # 7,462 条
sft_v15  = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.5")    # 4,528 条
sft_v10  = load_dataset("wehhew/moonbit-corpus", "sft_permissive", split="train", revision="v1.0")    # 3,607 条
```

### 本地复现构建流水线与沙箱评测

```bash
# 1. 安装依赖并构建 MoonBit Wasm 核心
uv sync --extra dev
moon -C mbt_core update
moon -C mbt_core build --target wasm --release

# 2. 检查工具链、Wasm 桥、仓库卫生与单元测试
uv run mbcorpus doctor
moon -C mbt_core test --target wasm
uv run pytest -q -W error::SyntaxWarning
uv run python scripts/check_repo_hygiene.py

# 3. 运行确定性的 Wasm 沙箱消融演示（CPU 即可）
uv run mbcorpus proxy-eval --demo-sandbox --output-dir ./demo_ablation_out

# 4. 打包并试运行 Hugging Face 导出（含完整 5 层质检）
uv run mbcorpus export-hf --parquet-dir ./data/parquet --staging-dir ./data/hf_staging --dry-run
```

---

## 4. 流水线架构（MoonBit + Python 混合）

1. **Stage 0：原生语义核心（`mbt_core`）与沙箱**：随 wheel 内嵌分发的 MoonBit Wasm AST/词法/变异/配置守卫桥（`mbt_core`，支持 `Type::method`、`TopImpl`、7 类语义逻辑 Bug 变异与多行 `moon.mod` 数组解析），带资源上限的子进程执行（`Win32 Job Objects` / `POSIX os.killpg`），以及支持只读 `.mooncakes/` 挂载的预热 `SnippetSandboxPool`。
2. **Stage 1：全网生态深挖与物理协议门禁**：`mooncakes.io` 实时索引同步（含同簇原地 `--allow-version-upgrade` 与传递依赖闭包），多通道 GitHub 深挖（`language:MoonBit` 自适应时间切片 + `filename:moon.mod` / `moon.pkg` 分桶 Code Search + 组织/主题/awesome 清单），按实际 `LICENSE`/`NOTICE` 文件和传递 copyleft 依赖筛选。
3. **Stage 2：全链路去污染与冻结仓库簇隔离**：覆盖 SFT 全对话轮与 RL 全字段的精确/标识符归一化 k-gram 和测试 I/O 指纹去污（锁定 `HumanEval-MoonBit`、`MBPP-MoonBit`、`McEval-Hard`、`SWE-AGI`），并通过 `pinned_clusters_manifest` 锁死 `(CPT ∪ SFT) ∩ RL = ∅` 与跨代冻结的 `rl_val`。
4. **Stage 3：CPT 构建**：解耦整模块 `moonc` 1.0 静态编译检查（90s 超时 + 只读离线 `.mooncakes/` 挂载）与打包层巨型数据表排除，拦截零测试纯字库倾倒仓，基于质量排序的文件级 MinHash 去重（豁免 `*.mbti` 与 `*_test.mbt`），AST FIM 片段提取，单簇不超过 8% 封顶。
5. **Stage 4：SFT 构建（4 类验真任务 + 有机多轮）**：接入离线只读 `.mooncakes/` 挂载与同包兄弟文件上下文（含 `typealias`），支持源码签名抽取与无文档规格合成（`docstring_to_code`）、多类别编译错误修复（`compiler_repair`）、Wasm 单测验真 `code_to_test` 与双面探针 `semantic_bugfix`、`<= 10%` 机械 getter 降采样，以及零 API 成本本地批处理 on-policy 多轮修复轨迹生成（`scripts/generate_multiturn_repair_sft.py`），双层验证独立 `moon check --deny-warn` + 隔离原包 `moon test`，全链路封杀 `#cfg(...)`。
6. **Stage 5：RLVR 构建与奖励服务**：纯有机 `fn` / `Type::method` / `TopImpl` / 内聚多函数回退 + SWE-smith 1-Bug / 2-Bug 语义逻辑修复轨（严格仅限 `rl_train`）+ 只读 `.mooncakes/` 离线依赖包（`offline_mooncakes_bundle.tar.gz`）+ 包级 Preflight 短路，经独立 `hidden_tests` N1/N2/N3 探针与 `configs/empty_wasm_policy.json`（`{}`）零权限 Wasm 实机验真（`verl` 用 `compute_score`，`TRL` 用 `trl_reward_func`）。
7. **Stage 6：5 层质检、`eval-bench`、CISPO 与 WSD 退火**：自动生成 `quality_report.json`、`THIRD_PARTY_NOTICES.md`，独立 `mbcorpus eval-bench` CLI，离线 `G=8` 难易带标定脚本（`scripts/calibrate_rl_difficulty.py`），`FilteredCISPOTrainer`（`loss_type="cispo"`、`epsilon_high=5.0` 防 5× 降梯度守卫、在线死组分母扣减），两阶段 WSD `tier1_verified` CPT 退火，以及 `Qwen3.5-27B` 混合多模态架构与防遗忘控制（`--sft-replay-jsonl`、`--merge-lora-scale`、`scripts/eval_general_retention.py`）。

---

## 5. 开放排行榜、路线图与算力赞助

- **开放社区排行榜**：欢迎用 `mbcorpus eval-bench` 在锁死 736 题 MoonBit 1.0 基准上评测任意开源、闭源或自训模型（DeepSeek / Claude / GPT / Qwen / Gemma 等），向 [`wehhew/moonbit-corpus-site`](https://github.com/wehhew/moonbit-corpus-site/pulls) 提交 `metrics/benchmarks.json` PR 即可上榜。
- **推荐宽松协议数据源**：欢迎向 [`configs/community_sources.yaml`](configs/community_sources.yaml) 提 PR 推荐更多宽松协议 MoonBit 1.0 仓库（仅交清单不交源码，对照 `reports/v1_6_dedup_index.json.gz` 跑 `mbcorpus precheck-incoming` 4 层预查重门禁）。
- **`v2.0` 旗舰训练与 `SWE-AGI` 路线图**：`v1.6.0` 语料（`210.43M` CPT / `89.94M` `tier1_verified` / `21,223` 条覆盖 `87.12%` 簇的均衡多任务 SFT / `1,056` 道实机 Wasm 验真 `rl_train`）与全套训练底座（**WSD `tier1_verified` CPT 退火 + 自蒸馏通用回放 SFT + CISPO + `Qwen3.5-27B` 兼容**）现已全部就绪。后续获得 80GB 级别 GPU 算力（A100/H100）后，`v2.0` 将启动 **27B–32B 无损微调**（通过 `eval_general_retention.py` 严控原厂通用/思考/工具调用能力掉点 `<= 1.5pp`），并将评测从单文件 736 题拓展至**多文件包级基准与官方 [`moonbitlang/SWE-AGI`](https://github.com/moonbitlang/SWE-AGI) 系统工程基准**。

> **算力赞助与技术合作**：如果 `moonbit-corpus` 帮到了你的 MoonBit 生态工具或代码模型研究，欢迎通过 **[爱发电 (Afdian)](https://afdian.com/a/wehhew)** 赞助后续 `v2.0` 80GB GPU（`Qwen3.5-27B` WSD 退火 + CISPO）训练算力，或在 GitHub Issue 中探讨算力资助及面向其他新兴语言/私有 DSL 的编译器验证语料与 RLVR 沙箱合作。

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
  note         = {Dataset (v1.6.0): \url{https://huggingface.co/datasets/wehhew/moonbit-corpus}}
}
```

如使用本仓库的 736 题锁定 MoonBit 1.0 评测集汇报分数，请同时引用原始基准论文：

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
