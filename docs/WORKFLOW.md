# `moonbit-corpus` 标准研发分支与并行协作工作流

本文档定义 `moonbit-corpus` 的分支模型、保护机制、任务并行波次（Parallel Waves）以及多分支/多工作树（`git worktree`）并行开发规程。

---

## 一、分支模型与保护策略

```mermaid
flowchart LR
    M["main\n(受保护稳定发布分支)"]
    D["dev\n(受保护日常集成分支)"]
    F1["feat/stage0-foundation"]
    F2["feat/stage1-mooncakes-ingest"]
    F3["feat/stage1-docs-myst"]
    F4["feat/stage1-license-gate"]

    D --> F1 -->|"PR + CI 通过"| D
    D --> F2 & F3 & F4
    F2 & F3 & F4 -->|"各自独立 PR + CI"| D
    D -->|"阶段里程碑验收 PR"| M
```

### 1. 三层分支职责
- **`main`（受保护稳定主干）**：仅接收来自 `dev` 的阶段性里程碑合并 PR（如 Stage 0 完成、Stage 2 去污锁定、Stage 6 发布版），每次合并对应清晰里程碑，随时处于可复现绿灯状态。
- **`dev`（受保护开发集成分支）**：所有日常特性与修复的唯一基准与汇入目标；禁止直接 `git push origin dev`。
- **工作分支（短生命周期，基于最新 `dev` 切出）**：
  - `feat/stage<N>-<slug>`：新功能模块（例如 `feat/stage0-foundation`、`feat/stage1-mooncakes`）
  - `fix/<issue-id>-<slug>`：缺陷或审计问题修复
  - `docs/<slug>` / `chore/<slug>`：文档或工具链维护

### 2. 双重分支保护机制
1. **本地强制钩子（当前已激活）**：仓库内置 [.githooks/pre-push](../.githooks/pre-push)，通过 `git config core.hooksPath .githooks` 启用，在本地直接拦截任何指向 `refs/heads/main` 或 `refs/heads/dev` 的直推、强推或删除操作。
2. **GitHub 服务端 Ruleset（一键脚本就绪）**：内置 [scripts/setup_branch_protection.ps1](../scripts/setup_branch_protection.ps1)（禁强推、禁删分支、强制 PR 合并与会话解决）。由于当前仓库保持 `Private` 且账号为 GitHub Free，待仓库转为 `Public` 或升级 Pro 后直接执行 `.\scripts\setup_branch_protection.ps1` 即可一键挂载服务端规则集。

---

## 二、全阶段任务依赖 DAG 与可并行矩阵

整个工程拆分为 **5 个并行波次（Waves）**。同一 Wave 内互不修改相同子目录的任务标注为 **`[parallel:ready]`**，可通过 `git worktree` 或多智能体同时推进：

```mermaid
flowchart TD
    subgraph W1["Wave 1: 阶段 0 基座 (2 路并行)"]
        T1["MoonBit 语义内核 mbt_core/\n(config_guard / ast / anticheat / mutator)"]
        T2["Python 底座 src/mbcorpus/\n(无 BOM IO / Win32 Job / 双执行器)"]
    end

    subgraph W2["Wave 2: 阶段 1 采集 & 门控 + 评测器准备 (4 路并行)"]
        T3["mooncakes.io git/index + CDN 拉取\n(ingest/mooncakes.py)"]
        T4["官方仓 + moonbit-docs 逐行版权与 MyST 展开\n(ingest/docs_builder.py)"]
        T5["复合 SPDX + 实体 LICENSE 门控\n(quality/license_gate.py)"]
        T6["4 套保留评测集 1.0 适配运行器\n(export/eval_harness.py)"]
    end

    subgraph W3["Wave 3: 阶段 2 去污与跨阶段簇路由 (收敛同步点)"]
        T7["15-gram + 测试字面量去污 & split_router 簇隔离\n(quality/decontaminate.py + split_router.py)"]
    end

    subgraph W4["Wave 4: 阶段 3-5 三大数据集与验证器构建 (4 路并行)"]
        T8["CPT 启发式清洗、去重与拓扑 FIM 打包\n(builders/cpt_builder.py)"]
        T9["SFT 源码签名抽取与编译报错修复对\n(builders/sft_builder.py)"]
        T10["RLVR 独占簇黑盒挖空与双向探针题库\n(builders/rl_builder.py)"]
        T11["零权限 Wasm RLVR 奖励验证器与 verl 插件\n(rl_verifier/reward_server.py)"]
    end

    subgraph W5["Wave 5: 阶段 6 导出、合规归档与代理闭环"]
        T12["五层质量报告 + Zstd Parquet + HfApi 上传\n(export/hf_packager.py)"]
        T13["1.5B 小模型代理闭环验证\n(compile@1 & pass@1 实测)"]
    end

    T1 & T2 --> T3 & T4 & T5 & T6 & T11
    T3 & T4 & T5 & T6 --> T7
    T7 --> T8 & T9 & T10
    T8 & T9 & T10 & T11 --> T12 --> T13
```

| 波次 | 并行路数 | 可同时开工的独立模块（文件域完全正交） | 汇合前置条件 |
| :--- | :---: | :--- | :--- |
| **Wave 1**（阶段 0） | **2 路** | ① `mbt_core/`（MoonBit 端） ∥ ② `src/mbcorpus/toolchain/` + `io_utils.py`（Python 端），以 JSONL Schema 对齐 | 两路单测全绿后合入 `dev` |
| **Wave 2**（阶段 1 + 2A） | **4 路** | ① `ingest/mooncakes.py` ∥ ② `ingest/docs_builder.py` ∥ ③ `quality/license_gate.py` ∥ ④ `export/eval_harness.py`（及提前启动 Wave 4 的 `rl_verifier/`） | Wave 1 已合入 `dev` |
| **Wave 3**（阶段 2B） | **1 路（收敛门）** | `decontaminate.py` + `split_router.py`（必须等全量候选源与保留基准就位后，一次性锁定 `cpt_cluster` 与 `rl_exclusive_cluster`） | Wave 2 全部合入 `dev` |
| **Wave 4**（阶段 3/4/5） | **4 路** | ① `builders/cpt_builder.py` ∥ ② `builders/sft_builder.py` ∥ ③ `builders/rl_builder.py` ∥ ④ `rl_verifier/reward_server.py` | Wave 3 锁定簇路由清单后 |
| **Wave 5**（阶段 6） | **串行收官** | `export/hf_packager.py` 统一校验四套 Parquet Schema 与五层体检报告 → 运行 1.5B 小模型代理评测 | Wave 4 全部合入 `dev` |

---

## 三、标准日常开发与并行操作命令流

### 1. 首次克隆初始化
```powershell
.\scripts\setup_branch_protection.ps1 -LocalOnly
```

### 2. 单任务标准特性分支流程
```powershell
# 1. 同步 dev 并切出特性分支（关联 Issue 编号）
git fetch origin
git checkout -b feat/stage1-mooncakes origin/dev

# 2. 开发并运行双栈门禁检查
moon -C mbt_core check --deny-warn
moon -C mbt_core test
uv run pytest

# 3. 推送特性分支并发起合并至 dev 的 PR
git push -u origin feat/stage1-mooncakes
gh pr create --base dev --head feat/stage1-mooncakes --fill
```

### 3. 多任务并行开发流程（推荐 `git worktree` 物理隔离工作区）
当推进 Wave 2 或 Wave 4 的多路并行任务时，使用 `git worktree` 为每条并行分支分配独立目录（避免切换分支污染 `_build/` 缓存）：
```powershell
git fetch origin
git worktree add ..\moonbit-corpus-wt-mooncakes -b feat/stage1-mooncakes origin/dev
git worktree add ..\moonbit-corpus-wt-docs      -b feat/stage1-docs      origin/dev
git worktree add ..\moonbit-corpus-wt-license   -b feat/stage1-license   origin/dev
```
每路完成后独立跑绿各自测试、推送并发 PR 合入 `dev`，最后用 `git worktree remove <path>` 清理。

### 4. 阶段里程碑晋升至 `main`
当某一阶段（如 Stage 0 或 Stage 1–2）所有关联 Issue 在 `dev` 全部闭环且 CI 全绿后：
```powershell
gh pr create --base main --head dev --title "release: complete stage 0 foundation" --body "Closes milestone Stage 0"
```
