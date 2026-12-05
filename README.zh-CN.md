# moonbit-corpus

[English](README.md) | **简体中文**

> 经编译器和 Wasm 沙箱验证的 **MoonBit 1.0** 大模型训练语料流水线（**CPT**、**SFT**、可验证 **RLVR**），只使用官方和社区的宽松协议开源 MoonBit 仓库构建。

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`moonbit-corpus` 用来构建一套可复现、无污染、经工具链验证的训练语料，目标是让大模型真正学会写 **MoonBit 1.0**（`moonc v1.0.0-rc1+`）。项目还提供 5 层质量门禁、零权限 Wasm RLVR 奖励服务（支持 `verl` 和 `TRL GRPOTrainer`），以及自动化的四阶段小模型代理消融实验框架。

---

## 1. 数据集配置（Hugging Face 多配置 Parquet）

四个 Parquet 配置共用 9 个溯源字段（`id`、`repo_cluster_id`、`assigned_stage`、`source_repo`、`source_version_or_sha`、`spdx_license`、`moonc_version`、`quality_tier`、`sha256`），并严格隔离协议和仓库簇：

| 配置 | 划分 | 协议 | 用途 |
| :--- | :--- | :--- | :--- |
| **`cpt_permissive`** | `train` | 仅宽松协议（`Apache-2.0`、`MIT`、`BSD-*`、`ISC`、`0BSD`、`Zlib`） | 继续预训练和基于 AST 的 FIM（`fim_spans`），单个仓库簇的 Token 占比不超过 8% |
| **`cpt_docs_cc_by_sa`** | `train` | 单独隔离的 `CC-BY-SA-4.0`（`>= 2024-07-04T00:00:00Z`） | 可选使用的官方 `moonbit-docs` 教程，经 `git log --follow` 和 `git blame` 双重核验 |
| **`sft_permissive`** | `train` | 仅宽松协议（不含 ShareAlike） | 多轮指令微调（`docstring_to_code`、`compiler_repair`、`verified_translation`），100% 通过 `moon check --deny-warn` |
| **`rl_verifiable`** | `train`、`validation` | 仅宽松协议（RL 独占簇） | 零权限 Wasm RLVR 任务（`public_tests` + `hidden_tests` + 正负常量桩探针），供 `verl` / `TRL GRPOTrainer` 使用 |

---

## 2. 流水线架构（MoonBit + Python 混合）

1. **Stage 0：原生语义核心（`mbt_core`）与沙箱**：MoonBit Wasm AST/词法分析桥（`mbt_core`），带资源上限的子进程执行（`Win32 Job Objects` / `POSIX os.killpg`），以及预热的 `SnippetSandboxPool`。
2. **Stage 1：数据采集与物理协议门禁**：`mooncakes.io` 双通道同步（Git 索引 + REST API + 传递依赖闭包），发现 `moonbitlang/*`、`moonbit-community/*` 官方仓库和 GitHub 社区仓库，按实际 `LICENSE`/`NOTICE` 文件和传递 copyleft 依赖筛选。
3. **Stage 2：去污染与仓库簇隔离**：用精确匹配、标识符归一化 k-gram 和测试 I/O 指纹，剔除与锁定基准（`HumanEval-MoonBit`、`MBPP-MoonBit`、`McEval-Hard`、`SWE-AGI`）重合的内容，再按仓库簇路由，保证 `(CPT ∪ SFT) ∩ RL = ∅`。
4. **Stage 3：CPT 构建**：`moonc` 1.0 编译检查和基于 AST 的旧版 `!` 语法安全迁移，启发式清洗，MinHash 近重复去重，AST FIM 片段提取，单簇不超过 8% 的封顶。
5. **Stage 4：SFT 构建**：从源码签名生成样本（`docstring_to_code`），基于编译器诊断合成修复样本（`compiler_repair`），全部经 `moon check --deny-warn` 验证。
6. **Stage 5：RLVR 构建与奖励服务**：构建多文件任务，配正向参考探针、常量桩负向探针和 AST/词法反作弊扫描，在 `configs/empty_wasm_policy.json`（`{}`）零权限 Wasm 环境中执行（`verl` 用 `compute_score`，`TRL` 用 `trl_reward_func`）。
7. **Stage 6：5 层质检、HF 打包与代理消融**：自动生成 `quality_report.json`、`THIRD_PARTY_NOTICES.md`、`spot_check_samples.md`，本地 `datasets.load_dataset` 校验，以及 `Qwen/Qwen2.5-Coder-1.5B` 四阶段代理消融（`Baseline -> +CPT -> +SFT -> +RLVR`）。

---

## 3. 全量 v1 语料统计

首次全量采集（`scripts/run_full_harvest.py`）覆盖全部 `mooncakes.io` 模块（解包 `4,106` 个）、配置中的官方仓库、`moonbit-docs`，以及另外 `339` 个 `moonbitlang` / `moonbit-community` / GitHub 社区仓库。经协议门禁后，约 `3,320` 个宽松协议模块和仓库进入流水线。

| 配置 | 行数 | 说明 |
| :--- | ---: | :--- |
| `cpt_permissive` | 2,037 | **47.63M Token**，来自 849 个仓库簇（单簇最高占比 `1.11%`）；767 个 `tier1_verified` + 1,270 个 `tier2_migrated` |
| `cpt_docs_cc_by_sa` | 23 | 官方文档，与所有宽松协议配置隔离 |
| `sft_permissive` | 3,607 | 3,213 条 `docstring_to_code` + 394 条 `compiler_repair`，100% 通过 `moon check --deny-warn` |
| `rl_verifiable` | 252 train + 23 validation | 来自 64 个 RL 独占簇；奖励接口校验 `ref_score = 1.0`、`cheat_score = 0.0` |

Stage 6 静态质检：`passed_static_gates = true`，`violations = []`，基准泄漏 `0`，SHA-256 精确重复 `0`，跨阶段仓库簇重叠 `0`。

> [!NOTE]
> 全量 v1 语料还没有跑第 5 层小模型代理消融，下面的结果来自试点。

---

## 4. 试点验证结果（Tesla T4 上的 `Qwen/Qwen2.5-Coder-1.5B`）

试点样本很小（`52` 个 CPT 包 / `997k` Token、`50` 条 SFT、`12` 个 RLVR 任务，只占 `mooncakes.io` 的 `1.2%`），在 Google Colab Tesla T4 上跑的四阶段消融仍通过了全部 5 项第 5 层门禁（`leaked_training_docs = 0`）：

| 阶段 | `val_ppl` | `compile@1` | `strict_compile@1`（`--deny-warn`） | `pass@1`（Wasm 测试） | HumanEval `pass@1` | MBPP `pass@1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline**（`Qwen2.5-Coder-1.5B`） | 1.78 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **+CPT**（60 步） | **1.75** | **22.22%** | 0.00% | 0.00% | 0.00% | 0.00% |
| **+SFT**（60 步） | 2.30 | **38.89%** | **36.11%** | **22.22%** | **25.00%** | **35.29%** |
| **+RLVR**（15 步 GRPO） | 2.30 | **36.11%** | **33.33%** | **22.22%** | **25.00%** | **35.29%** |

---

## 5. 快速开始

```bash
# 1. 安装依赖并构建 MoonBit Wasm 核心
uv sync --extra dev
moon -C mbt_core update
moon -C mbt_core build --target wasm --release

# 2. 检查工具链、Wasm 桥和测试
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

## 6. 文档索引

- [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md)：混合架构、安全隔离、Parquet 结构和 6 阶段流水线设计。
- [`docs/QUALITY_ASSURANCE.md`](docs/QUALITY_ASSURANCE.md)：5 层自动质检门禁、反作弊探针和小模型代理验证标准。
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md)：分支保护（`main` / `dev`）、并行任务 DAG 和开发约定。
- [`CONTRIBUTING.md`](CONTRIBUTING.md)：贡献指南、本地测试方法和协议/去污染规则（英文）。
- [`LICENSE`](LICENSE)：Apache License 2.0（流水线源码）。
