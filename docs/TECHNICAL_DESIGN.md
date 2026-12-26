# `moonbit-corpus` 技术架构与分阶段实现规范

本文档定义 `moonbit-corpus` 仓库的完整技术选型、系统架构、模块接口协议、安全沙箱实现、输出数据 Schema 与 6 阶段实施路线，直接指导后续代码落地。

---

## 一、核心工程语言选型：为什么采用「MoonBit 语义内核 + Python 编排/ML 层」混合架构？

针对“本仓库是否直接用纯 MoonBit 编写”的问题，基于对当前 Windows 开发机环境与上下游生态的实测核查，给出客观工程结论：

### 1. 环境实测事实
- **MoonBit 原生语义库已就绪且优于 Python 生态**：
  - Python 端 PyPI 上的 `tree-sitter-moonbit==1.0.0` 发布于 `2025-03-17`（无 Windows wheel），实测对 MoonBit 1.0 RC1 的 `pub suberror`、`raise`、`using` 直接解析报错，反而放行已废弃的 `f!(...)` 语法。
  - 反观 MoonBit 官方库 **`moonbitlang/parser@0.4.11`**、**`moonbitlang/lexer@0.4.6`**、**`moonbitlang/moon_config@0.4.7`** 与 **`moonbitlang/x@0.5.10`** 在 `moonc v1.0.0-rc2/rc3+` 下零错误直接编译通过，天然具备 100% 准确的 MoonBit 1.0 词法、AST、`.mbti` 接口与 `moon.mod`/`moon.pkg` 配置解析能力。
- **纯 MoonBit 跑全流程在当前机器与大模型生态中的客观短板**：
  - 当前宿主机未安装任何 C 编译器（`cl`、`gcc`、`clang`、`zig` 均缺失），无法链接 `--target native` 可执行文件及 OpenSSL TLS；而 `wasm` 后端（`moonrun.exe`）下 `moonbitlang/async` 为单核单线程协作式调度，跑 4,200+ 模块并发 IO 与子进程池效率受限。
  - 下游大模型训练生态 100% 绑定 Python：包括嵌套列式 Zstd Parquet（`pyarrow` / `polars`）、精确基座模型分词统计（`tokenizers`）、断点续传 LFS 上传（`huggingface_hub.HfApi`）、Win32 Job Object 内核级进程树强杀与内存限额（`ctypes`），以及 **`verl` / `TRL GRPOTrainer` / `OpenRLHF` 强制要求的 Python 端 `compute_score(...)` 奖励函数接口**。

### 2. 推荐技术方案：双层协同混合架构（各司其职）

```mermaid
flowchart TB
    subgraph MbtCore["MoonBit 语义分析内核 (mbt_core/ — 原生 MoonBit 1.0 编写, moonrun wasm 执行)"]
        M1["config_guard: 解析 moon.mod / moon.pkg\n拦截 pre-build 危险钩子 & 提取包依赖拓扑"]
        M2["ast_analyzer: 基于 moonbitlang/parser + lexer\n提取带参数名源码签名 / docstring / ///| 块 / FIM 跨度"]
        M3["anticheat_lint: RL 提交代码 AST 静态安检\n拦截私藏 test 块 / extern FFI / fn init / abort 桩 / 反模式"]
        M4["ast_mutator: 受控语法迁移与错误变异生成\n安全替换断言宏 ! & 构造编译报错修复负样本"]
    end

    subgraph PyOrch["Python 并发编排、OS 沙箱与 ML 数据层 (src/mbcorpus/ — uv + Python 3.14)"]
        P1["ingest & license_gate: 并发同步 git/index、CDN 下载 ZIP\ngit blame 版权核查、license-expression 复合协议求值"]
        P2["win_job & runners: Win32 Job Object 内存/超时隔离\n调度 moon check --frozen 与 moon test --wasm-policy"]
        P3["dedup / decontam / split_router:\nMinHash LSH 聚类、15-gram 去污、CPT vs RL 仓库簇物理隔离"]
        P4["packager & rl_plugin:\npyarrow Zstd Parquet 导出、tokenizers 统计、HfApi 上传、verl/TRL 奖励插件"]
    end

    PyOrch -- "JSONL 批处理流 (stdin/stdout 或文件队列, 无状态高吞吐)" --> MbtCore
    MbtCore -- "结构化 AST 元数据 / 安全审计结果 / 切分跨度 JSONL" --> PyOrch
```

> **落地节奏灵活性**：由于两层之间通过标准 **JSONL 协议** 解耦，`mbt_core/` 本身就是一个标准的 MoonBit 1.0 工程（根目录或 `mbt_core/` 含 `moon.mod` 与黑盒 `*_test.mbt`），彻底解决 Python 端没有合格 MoonBit 1.0 AST 解析器的痛点；Python 层则专注多核调度、Windows 内核级沙箱和 Parquet/RLVR 对接，不重复造轮子。

---

## 二、仓库目录结构（落盘定稿）

```text
moonbit-corpus/
├── README.md
├── .gitignore
├── pyproject.toml                     # uv 管理的 Python 编排与 ML 导出层配置
├── docs/
│   ├── TECHNICAL_DESIGN.md            # 本文档：架构、接口规范与分阶段实现细节
│   └── QUALITY_ASSURANCE.md           # 数据质量保障体系与五层验收标准
├── configs/
│   ├── sources.yaml                   # 官方仓库 URL、固定 Commit SHA、mooncakes git/index 配置
│   ├── licenses.yaml                  # SPDX 允许/传染/拒绝规则与传递依赖检查策略
│   ├── holdout_benchmarks.yaml        # Devy1 三套基准 + SWE-AGI 22 个任务及上游源仓库黑名单
│   ├── empty_wasm_policy.json         # "{}" 供 moon test --wasm-policy 阻断 fs/net/env/process
│   └── pipeline.yaml                  # 并发数、Job Object 1GB/超时阈值、簇切分比例、去重阈值
├── mbt_core/                          # 【MoonBit 1.0 编写】语言语义与 AST 核心工具包
│   ├── moon.mod                       # 依赖 moonbitlang/parser, lexer, moon_config
│   ├── cmd/main/                      # 批量 JSONL CLI 入口: inspect-mod / analyze-ast / anticheat / mutate
│   ├── config_guard/                  # 解析 moon.mod & moon.pkg，识别 pre-build 风险与包依赖 DAG
│   ├── ast_analyzer/                  # 提取完整参数名签名、docstring、///| 块、FIM 跨度、15-gram 归一化 token
│   ├── anticheat/                     # RLVR 提交代码 AST 安检与 1.0 反模式扫描器
│   └── mutator/                       # 断言宏安全迁移器 & 编译修复 SFT 错误注入器
├── src/mbcorpus/                      # 【Python 3.14 编写】多进程编排、沙箱与数据落盘层
│   ├── cli.py                         # 统一入口 (mbcorpus): fetch / audit / decontam / cpt / sft / rl / export / eval
│   ├── io_utils.py                    # utf-8-sig 去 BOM -> 无 BOM utf-8 + LF、软链物化、忽略 .mooncakes/_build
│   ├── mbt_bridge.py                  # 批量调用 mbt_core wasm 二进制的流式 JSONL 桥接器
│   ├── toolchain/
│   │   ├── win_job.py                 # ctypes Win32 Job Object (KILL_ON_JOB_CLOSE + 1GB RAM 上限 + 1MB 管道截断)
│   │   ├── syntax_upgrader.py         # 1.0 关键字/运算符/内置类型单一真源与注释/字符串安全确定性源码升级器
│   │   ├── module_runner.py           # 多包模块离线检查 (moon check --frozen --deny-warn --output-json)
│   │   └── snippet_pool.py            # F: 盘预热 _build 缓存并发池 + (task_id, code_sha256) LRU 缓存
│   ├── ingest/
│   │   ├── mooncakes.py               # 同步 mooncakes.io/git/index + download.mooncakes.io GET 归档拉取与缓存硬链
│   │   ├── github_repos.py            # 官方仓拉取 (moonbit-docs 强制全量历史克隆) 与跨源去重
│   │   └── docs_builder.py            # 2024-07-04 git log --follow + git blame 核验、MyST {literalinclude} 展开
│   ├── quality/
│   │   ├── license_gate.py            # license-expression 复合 SPDX 求值 + 包内实体 LICENSE/NOTICE 核验
│   │   ├── heuristics.py              # 剔除 moon new 模板包、超长行生成表、低压缩比重复文件与 >1KB 快照截断
│   │   ├── dedup.py                   # SHA-256 精确去重 + Datasketch MinHash LSH 近重复聚类
│   │   ├── decontaminate.py           # 1.0 归一化后 15-token k-gram + 测试 I/O 常量元组指纹去污
│   │   └── split_router.py            # repo_cluster_id 互斥分流 (cpt_cluster vs rl_exclusive_cluster 零交集)
│   ├── builders/
│   │   ├── cpt_builder.py             # 互斥视图打包 (多文件拓扑包 / 单文件教程) + FIM 跨度写入
│   │   ├── sft_builder.py             # 源码签名->实现、编译诊断修复对、可插拔跨语言验证翻译
│   │   └── rl_builder.py              # 从 rl_exclusive_cluster 构建黑盒测试挖空题与双向探针门控
│   ├── rl_verifier/
│   │   └── reward_server.py           # 直接供 verl / TRL 调用的 compute_score 函数 (--wasm-policy 空策略判题)
│   └── export/
│       ├── schemas.py                 # PyArrow 严格列定义
│       ├── hf_packager.py             # Zstd Parquet 分片、THIRD_PARTY_NOTICES.md、体检报告与 HfApi 上传
│       └── eval_harness.py            # 保留评测集 1.0 适配运行器 (挂载 *_wbtest.mbt 测 compile@1 与 pass@1)
└── tests/
    └── fixtures/                      # 覆盖 BOM、pre-build 拦截、版权日期、防泄漏、RL 红队作弊的回归夹具
```

---

## 三、关键技术点实现细则

### 1. 上游采集与编码/软链归一化（解决 Windows 实测陷阱）
- **注册表双源同步**：
  1. `git clone https://mooncakes.io/git/index data/raw/mooncakes_index`，逐行解析 `user/<author>/<module>.index` 获取全部历史版本、上游 `checksum`（SHA-256）、`deps`、`preferred-target`、`supported-targets`。
  2. 请求 `GET https://mooncakes.io/api/v0/modules` 合并 `yanked` 状态与仓库 URL。
  3. 使用 `httpx`（`follow_redirects=True`，显式 `GET` 请求）下载 `https://download.mooncakes.io/user/<author>/<module>/<version>.zip`，校验 SHA-256 与 ZIP 魔数后落盘至 `data/raw/zips/`，并硬链接到 `~/.moon/registry/cache/<author>/<module>/<version>.zip`，确保后续 `moon check --frozen` 完全离线解析 53.5% 的跨包依赖。
- **解包卫生规则**：
  - 任何文本文件读取统一使用 `utf-8-sig`（剥离 `EF BB BF` BOM，防止 `moon.mod` `Lexing error at 0..3`），写入统一使用无 BOM `utf-8` + `\n`；
  - ZIP 或 Git 仓库内的符号链接在落盘时解析并复制目标普通文件内容，避免 Windows 非管理员权限下 `WinError 1314`；
  - 全局文件扫描器在入口处硬排除 `.git/`、`.mooncakes/`、`_build/`、`.moonagent/`、`target/`、`node_modules/`。

### 2. 宿主机安全隔离与 Windows Job Object 沙箱
- **第一道防线（静态拦截宿主机脚本）**：`mbt_core/config_guard` 先解析所有第三方包的 `moon.mod(.json)` 与 `moon.pkg(.json)`，一旦检出 `pre-build`、`--moonbit-unstable-prebuild` 或 `postadd` 字段（实测全网有 92 个此类模块），立即将该模块标记为 `quarantined_build_script`，绝不调用 `moon check`。
- **第二道防线（Win32 Job Object 进程树与资源限制）**：`win_job.py` 通过 `kernel32` API 创建匿名 Job Object，配置：
  - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`：超时或异常退出时连同子代 `moonc.exe` / `moonrun.exe` 一次性内核级销毁，零僵尸进程残留；
  - `JOB_OBJECT_LIMIT_JOB_MEMORY`：单任务内存上限 `1 GB`；
  - 异步管道读取器限制单次 `stdout` / `stderr` 最大捕获字节为 `1 MB`，超过立即终止进程（防御无限打印炸弹）。
- **第三道防线（RLVR Wasm 引擎零权限策略）**：运行不可信模型生成的测试代码时，固定使用单次编译+测试合一命令（总墙钟超时预算为 `compile_timeout_sec + test_timeout_sec`，默认 `2 × test_timeout_sec = 30s`，保证不低于旧两段式 `check + test` 预算）：
  ```powershell
  moon -C <worker_dir> test --frozen --no-render --test-failure-json --deny-warn --target wasm --wasm-policy configs/empty_wasm_policy.json
  ```
  其中 `empty_wasm_policy.json` 内容为 `{}`，在 `moonrun` V8/Wasm 引擎层默认拒绝一切文件系统读写（无法偷读同目录的 `hidden_tests`）、环境变量（无法窃取 `HF_TOKEN`）、网络访问与子进程调用。

### 3. 许可证合规与 `moonbit-docs` 逐行版权核查
- **代码包双重核验**：
  - 使用 `license-expression` 解析 SPDX（如 `Apache-2.0 AND MPL-2.0` 因含 `MPL-2.0` 不得进入 `permissive` 分区；`MIT OR Apache-2.0` 允许进入）；同时递归检查 `deps` 传递依赖树。
  - 解包核查根目录下 `LICENSE*` / `COPYING*` / `NOTICE*` 实际文本：剔除无实体许可证文件、或仅保留 `moon new` 默认未填占位符 `Copyright [yyyy] [name of copyright owner]` 且上游仓库无明确协议的包；所有通过包的版权头与 `NOTICE` 汇总写入导出目录的 `THIRD_PARTY_NOTICES.md`。
- **文档 `2024-07-04` 红线核查与宽松仓 Prose 入池**：
  - `moonbitlang/moonbit-docs` 必须完整克隆（禁止 `--depth 1`）。
  - 对 `next/` 下每个文档同时执行 `git log --follow -M40% --diff-filter=A --format=%aI` 与 `git blame -C -C -w --line-porcelain`：只要最早创建提交或任意一行正文追溯早于 `2024-07-04T00:00:00Z`（对于 `next/locales/` 译文同步核查对应英文源文档），整篇正文跳过不入 `cpt_docs_cc_by_sa`；MyST `{literalinclude}` 指令展开自 `next/sources/`（`Apache-2.0`），剥离 `// start` / `// end` 注释后所有代码围栏均须通过多代码块累积上下文编译校验（`validate_doc_code_fences(..., cumulative_context=True)`，按符号最新定义去重避免重定义冲突）。
  - `moonbit-docs` 下 `next/sources/` 与 `next/example/` 的 `Apache-2.0` 独立代码示例经 `materialize_apache2_examples_workspace` 物化后以 `license_status="permissive"`、`stage_lock="cpt_or_sft"` 汇入 `cpt_permissive` 与 `sft_permissive`（与 `CC-BY-SA` 正文物理隔离且严禁进入 `rl_exclusive_cluster`）。
  - 已过许可门控与去污的 `cpt_cluster` 宽松代码仓通过 `extract_permissive_repo_prose_docs` 批量提取去徽章且经 1.0 围栏验真的 `README.md` / `README.mbt.md` / `docs/*.md` 写入 `cpt_permissive`（严守 `configs/sources.yaml` 的 `explicitly_excluded_repos` 排除列表并按绝对路径去重）。

### 4. 防泄漏去污与内部跨阶段互斥分流（Split Router）
- **外部保留评测集去污**：
  - 锁定 `Devy1/humaneval-no-resource`（154 题）、`Devy1/mbpp-no-resource`（355 题）、`Devy1/mceval-hard`（227 题）及 `moonbitlang/SWE-AGI`（22 个任务）；
  - 解析 `SWE-AGI` 全部任务规范，将其对应的 **22 个上游 `mooncakes.io` 模块与 GitHub 源仓库** 加入训练黑名单；
  - 将评测集统一升级为 MoonBit 1.0 并经 `moon fmt` 格式化后，用 `mbt_core` 提取标识符 Alpha 归一化后的 15-token $k$-gram 集合及测试用例常量输入输出元组指纹，命中任一指纹的候选文件直接剔除并记录审计日志。
- **内部跨阶段仓库簇隔离（防 CPT 背诵 RL 答案与隐藏测试）**：
  - 按 `归一化仓库 URL + 作者 + MinHash 相似簇` 生成 `repo_cluster_id`；
  - `moonbitlang/core` 等基础库固定进入 `cpt_cluster`；
  - 从带丰富单元测试（`*_test.mbt` / `*_wbtest.mbt` / `test.mbt`）的第三方合格簇中划出 **15%–20%** 作为 **`rl_exclusive_cluster`**，其代码和测试**严禁进入 `cpt` 和 `sft`**，从根源保证 RL 阶段题目的未知性与探索梯度。

### 5. RLVR 防刷分判题协议
1. **黑盒隔离挂载**：被测模型仅生成目标实现文件（如 `impl.mbt`），`public_tests` 与 `hidden_tests` 写入独立的黑盒测试文件 `rl_eval_test.mbt`（通过 `@pkg.target_fn(...)` 调用，防止模型重定义同名 `assert_eq` / `inspect`）。
2. **`mbt_core/anticheat` 静态拦截**：凡 `impl.mbt` 中出现任何 `test` 块（防止注入假测试稀释通过率）、`fn init`、`extern` 外部函数、或编译器警告抑制属性，直接判 **`0.0` 分**。
3. **结构化单步结果核验与 `#skip` / 伪造防线**：预期测试条目数 $K$ 严格来源于题目构建期固化的 `expected_test_count`（由 `moon test --outline` 生成），或当 `expected_test_count` 未显式传入时由首次 `moon test --outline` 写入进程内 `_outline_lru` 缓存（绝不信任未验真 `stdout` 作为 $K$ 真源）；判题时通过单次 `moon test --frozen --no-render --test-failure-json --deny-warn` 执行，并同时强制满足：① 进程 `returncode == 0` 且无运行时崩溃标记；② `--test-failure-json` 无任何失败项；③ `stdout` **最后一行非空输出**严格锚定匹配 `moon test` 最终汇总 `Total tests: N, passed: P, failed: F[, skipped: S].`，且 `N == K > 0`、`P == N`、`F == 0`、`S == 0`（严堵 `#skip` 跳测与 0 测空过；前置 `println("Total tests: ...")` 既会被 `mbt_core/anticheat` 静态拦截，即便拆分字符串绕过静态匹配也会被 `moon test` 真实末行汇总及 `returncode != 0` 一致性校验彻底否决）。单次调用沿用合并超时预算 `compile_timeout_sec + test_timeout_sec`（默认 `2 × test_timeout_sec`），仅在极少见的超时分支补跑一次轻量 `moon check --no-mbti` 以精确区分 `compile_passed`（超时奖励仍恒为 `0.0`）。
4. **奖励值定义**：默认采用 GRPO 标准严格二值奖励（全通过且零作弊 $= 1.0$，否则 $= 0.0$）；若开启可选课程塑形，编译零警告上限设为 `0.05` 且含 `abort`/`panic` 桩代码时强制归零。

---

## 四、输出数据集 Parquet Schema 规范

所有分片采用 Zstd 压缩 Parquet 输出至本地 `data/parquet/<config_name>/`，可直接被 `datasets`、`polars`、`LLaMA-Factory`、`TRL`、`verl` 读取：

### 1. 公共溯源字段（全部 4 个 Config 均包含）
| 字段名 | Arrow 类型 | 说明 |
| :--- | :--- | :--- |
| `id` | `string` | 全局唯一确定性样本 ID |
| `repo_cluster_id` | `string` | 归属仓库簇 ID（用于强校验 `cpt/sft` 与 `rl` 零交集） |
| `assigned_stage` | `string` | `cpt` / `sft` / `rl` |
| `source_repo` | `string` | 上游模块名或 GitHub URL |
| `source_version_or_sha` | `string` | 精确版本号或 Git Commit SHA |
| `spdx_license` | `string` | 核验通过的 SPDX 表达式 |
| `moonc_version` | `string` | 验证编译器版本（如 `v1.0.0-rc2+ca74ebe6d`） |
| `quality_tier` | `string` | `tier1_verified` / `tier2_migrated` |
| `sha256` | `string` | 内容 SHA-256 摘要 |

### 2. 各阶段专属载荷字段
- **`cpt_permissive` & `cpt_docs_cc_by_sa`**：
  - `text` (`string`)：拓扑打包模块文本（`moon.mod` + `moon.pkg` + 精简 `.mbti` + `.mbt` + 测试，互斥不重复导出单文件）或校验通过的独立教程文档；
  - `doc_type` (`string`)：`module_pack` | `literate_mbt_md` | `doc_markdown`；
  - `fim_spans` (`list<struct<kind: string, start_byte: int32, end_byte: int32>>`)：精确对齐函数体/类型定义的字节跨度；
  - `token_count` (`int32`)：基于主力目标模型分词器统计的 Token 数。
- **`sft_permissive`**（严格保持 13 列 `SFT_PERMISSIVE_ARROW_SCHEMA` 不变）：
  - `messages` (`list<struct<role: string, content: string>>`)：标准多轮对话格式（`docstring_to_code` 的 Prompt 函数签名统一来自 `.mbt` 源码并完整保留位置/标签参数名；`mbti_to_impl` 在 ```` ```mbti ```` 围栏内提供与文件完整对齐的规范 `.mbti` 接口并要求助手输出保留显式参数名的零警告 `.mbt` 实现；`config_migration` 提供无损 `moon.mod.json`/`moon.pkg.json` → 1.0 `moon.mod`/`moon.pkg` 迁移对，排除需 `moon.work` 的本地路径或未版本化依赖）；
  - `task_type` (`string`)：`docstring_to_code` | `compiler_repair` | `verified_translation` | `code_to_test` | `semantic_bugfix` | `mbti_to_impl` | `config_migration`；
  - `compile_verified` (`bool`) / `test_verified` (`bool`)（其中 `verified_translation`、`code_to_test` 与 `semantic_bugfix` 同级强制 `test_verified=True`，须通过零权限 Wasm 沙箱测试验证；`config_migration` 通过 `config_guard` 零危险钩子 + `moonbitlang/moon_config` 解析 + `moon check --frozen --no-mbti --deny-warn` 验证 `compile_verified=True`）。
- **`rl_verifiable`**（原生兼容 `verl` RLVR 格式）：
  - `data_source` (`string`)：`moonbit_corpus_rlvr`；
  - `prompt` (`list<struct<role: string, content: string>>`)：题目规格与源码级接口约束；
  - `reward_model` (`struct<style: string, ground_truth: struct<target_file: string, expected_test_count: int32>>`)；
  - `scaffold_files` (`map<string, string>`)：`moon.mod`、`moon.pkg` 及辅助上下文文件；
  - `target_file` (`string`)：模型待生成的目标相对路径；
  - `public_tests` (`string`) / `hidden_tests` (`string`)：可见测试与黑盒判题测试代码；
  - `expected_test_count` (`int32`)：由 `--outline` 锁定的精确测试数 $K$；
  - `reference_solution` (`string`)：已验证得分为 `1.0` 的原始标准实现。

---

## 五、六阶段实施路线与里程碑验收

1. **阶段 0：混合工程脚手架、MoonBit 语义内核（`mbt_core`）与 Windows Job Object 沙箱**
   - 搭建 `mbt_core/`（`config_guard`、`ast_analyzer`、`anticheat`、`mutator`）与 Python `pyproject.toml`、`io_utils`、`win_job`、`module_runner`、`snippet_pool`。
   - **里程碑**：`moon test`（MoonBit 内核单测）与 `pytest`（BOM 处理、危险 `pre-build` 拦截、死循环/内存上限回收、JSONL 桥接）全部绿灯。
2. **阶段 1：全量数据拉取、MyST 文档展开与双重许可证审计**
   - 同步 `mooncakes.io/git/index` 并拉取 4,000+ 模块归档至本地缓存；全量克隆并按 `2024-07-04` 逐行 `git blame` 过滤展开 `moonbit-docs`；生成许可证审计报告。
   - **里程碑**：产出 `data/reports/license_audit.json`，`permissive` 区 0 协议违规，文档区 0 条版权保留期文本残留。
3. **阶段 2：保留评测集 1.0 适配、外部去污与内部仓库簇互斥分流**
   - 构建 `eval_harness.py`（挂载 `*_wbtest.mbt` 跑通 `Devy1` 三套基准与 `SWE-AGI` 隔离），执行 `SWE-AGI` 上游包拉黑 + 15-gram/字面量去污，运行 `split_router.py` 切分 `cpt_cluster` 与 `rl_exclusive_cluster`。
   - **里程碑**：变形泄漏召回率 100%，`cpt` 与 `rl` 仓库簇交集断言为空。
4. **阶段 3：CPT 语料编译分级、启发式反垃圾清洗与拓扑打包**
   - 批量运行 `module_runner` 筛选 `tier1/tier2` 模块，执行第 2 层反模板/反生成表过滤、MinHash 去重与模块拓扑拼接，计算 `fim_spans` 与 Token 分布。
   - **里程碑**：产出 `cpt_permissive` 与 `cpt_docs_cc_by_sa` Parquet，0 处废弃 `f!(...)` 残留，单簇 Token 占比 $\le 8\%$。
5. **阶段 4 & 5：SFT 源码签名/报错修复构建 + RLVR 独占题库与防作弊验证器**
   - 产出 100% 编译零警告通过的 `sft_permissive`；从 `rl_exclusive_cluster` 构建通过正负双向探针校验的 `rl_verifiable` 及 `reward_server.py`。
   - **里程碑**：SFT 编译通过率 100%；RLVR 红队作弊测试集全部得 `0.0` 分、参考解全部得 `1.0` 分。
6. **阶段 6：五层质量体检报告、第三方版权归档与小模型代理闭环 / HF 托管**
   - 生成 `quality_report.json`、`spot_check_samples.md`、`THIRD_PARTY_NOTICES.md` 与 Dataset Card，支持通过 `HfApi` 推送私有 Hugging Face Dataset，并提供 1.5B 小模型代理验证评测脚本检验 `compile@1` 与 `pass@1` 净提升。
