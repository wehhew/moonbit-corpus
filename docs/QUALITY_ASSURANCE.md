# `moonbit-corpus` 数据质量保障体系与业界对标规范

本文档回答核心工程问题：**在没有跑完昂贵的大规模全量训练之前，如何用客观、可复现、自动化的手段证明处理出来的 CPT / SFT / RL 语料确实是高质量的？**

---

## 一、业界与学术界成熟参考基准

主流代码大模型与低资源语言语料工程并非“洗完直接盲训”，而是有一套经过验证的保障方法论。本项目直接吸收以下 6 项标杆工作的质检机制：

| 参考项目 / 论文 | 核心数据质检机制 | 在 `moonbit-corpus` 中的落地映射 |
| :--- | :--- | :--- |
| **DeepSeek-Coder** (Guo et al., 2024) | 仓库级依赖拓扑排序打包、仓库级去重（优于单文件去重）、语法解析过滤、行长与自动生成代码启发式清洗 | `cpt` 模块按 `moon.pkg` 依赖拓扑拼接；按 `repo_cluster_id` 做簇级去重与跨阶段隔离；剔除自动生成大表 |
| **OpenCoder / RefineCode** (Huang et al., 2024/ACL 2025) | 130+ 语言特化启发式与 AST 过滤规则（剔除空壳、`hello world` 模板、低熵重复块）+ **小模型代理消融实验（Proxy Ablation）** | 专门针对 `mooncakes.io` 剔除 `moon new` 默认模板包、低信息熵重复文件、超大快照字面量；用 1.5B 小模型验证下游指标提升 |
| **The Stack v2 & Stack-Edu** (BigCode / HuggingFace, 2024) | 严格 SPDX 与包内许可证溯源、近似去重（MinHash LSH）、教学与自包含信息密度评估 | 双重许可证核验 + MinHash 近重复剔除 + 统计文档注释率、类型签名密度与语言特性覆盖分布 |
| **Qwen2.5-Coder** (Hui et al., 2024) | AST 对齐的 FIM（Fill-in-the-Middle）跨度构造、代码与通用语料防遗忘配比、执行验证合成 SFT | 基于 `moon ide gen-symbols` + `///|` 块边界生成零截断 FIM 跨度；给出 CPT 混合回放配比规范 |
| **MultiPL-T / MG-Verilog / Lean-GitHub** (2024) | **编译器与单测闭环硬门控（Compiler-in-the-Loop）**：针对低资源/强类型语言，用真实编译器与测试过滤噪声 | 相比 Python/JS 网页语料无法编译，MoonBit 具备确定性工具链，全量训练代码强制过 `moonc v1.0.0-rc1+` 检查 |
| **No-Resource LLMs & SWE-AGI** (`arXiv:2606.16827`, `arXiv:2602.09447`, 2026) | 实证指出大模型写 MoonBit **67%–90% 失败源于语法错误**；两步评测集去污（符号 + $k$-gram）+ Base CPT 可将 McEval-Hard 从 `<1%` 提至 `>25%` | 锁定 4 套保留评测集做 15-gram + 测试字面量去污；将 **`compile@1`（一次编译通过率）** 列为一等验收指标 |

---

## 二、五层数据质量保障闭环（从静态确定性到动态模型实测）

`moonbit-corpus` 将“数据好不好”拆解为 **5 道自动化门控（Gates）**，任何一批产出分片必须依次通过前 4 道静态/动态门控生成《语料体检报告》（`data/reports/quality_report.json`），并在首版定型时通过第 5 道小模型代理验证。

```mermaid
flowchart LR
    L1["第 1 层: 编译器与单测真值门控\n(moonc 1.0 + 双向探针)"] --> L2["第 2 层: 结构启发式与反模板清洗\n(剔除 moon new / 大表 / 废弃块)"]
    L2 --> L3["第 3 层: 分布均衡与零泄漏审计\n(语法特性覆盖 + 簇隔离断言)"]
    L3 --> L4["第 4 层: 分层抽样人工/规则走查\n(1.0 惯用法反模式扫描)"]
    L4 --> L5["第 5 层: 小模型 Proxy 端到端验证\n(val_ppl + compile@1 + pass@1)"]
```

### 第 1 层：编译器与测试预言机硬门控（Truth via Toolchain）
这是 MoonBit 相比弱类型脚本语言最大的天然优势——不需要靠大模型“猜”代码对不对，直接由 `moonc v1.0.0-rc1+` 裁决：
- **CPT 代码层**：100% 入库源码文件必须属于 `tier1_verified`（原生通过 `moon check --frozen --deny-warn`）或 `tier2_migrated`（受限迁移断言宏后通过 `moon check`），并统一经过 `moon fmt` 格式化为唯一标准风格；**废弃 pre-1.0 语法（如 `f!(...)`、`moon.mod.json`）残留率强制为 `0%`**。
- **CPT 文档层**：`.md` / `.mbt.md`（含 `moonbit-docs` 合规正文与宽松代码仓去徽章后的 `README.md` / `README.mbt.md` / `docs/*.md` Prose，严守 `configs/sources.yaml` 排除列表）中提取或展开的每一个 MoonBit 代码围栏，均须通过多代码块累积上下文沙箱语法/编译检查（`validate_doc_code_fences(..., cumulative_context=True)`），杜绝文档里的过时示例代码误导模型；`moonbit-docs` 的 `next/sources` / `next/example` `Apache-2.0` 独立示例经物化后独立进入 `cpt_permissive` / `sft_permissive`，与 `CC-BY-SA` 分区和 `rl_exclusive_cluster` 物理隔离。
- **SFT 指令层**（13 列 `SFT_PERMISSIVE_ARROW_SCHEMA` 覆盖 7 类 `task_type`：`docstring_to_code`、`compiler_repair`、`verified_translation`、`code_to_test`、`semantic_bugfix`、`mbti_to_impl`、`config_migration`）：100% 助手回答中的 MoonBit 代码块必须零警告通过 `moon check --deny-warn`（`config_migration` 须通过 `config_guard` 零钩子 + `moonbitlang/moon_config` 解析 + `moon check --frozen --no-mbti --deny-warn`）；凡附带单元测试的任务（`verified_translation`、`code_to_test`、`semantic_bugfix` 及含内联 `test` 块样本）必须 100% 通过 `moon test`（`test_verified=True`）。
- **RLVR 任务层（双向探针校验）**：
  1. **可解性正探针**：填入 `reference_solution` 执行零权限沙箱 `moon test --wasm-policy`，得分必须精确为 `1.0`（剔除环境缺失、非确定性时间/随机数导致的偶发挂题）。
  2. **防弱测负探针**：依次填入 `abort("todo")`、类型默认零值返回（`0`、`""`、`[]`、`false`）、以及红队作弊探针（`println("Total tests: 999...")`、私藏 `test` 块），得分必须精确为 **`0.0`**（剔除空测试或弱断言废题）。

### 第 2 层：结构化启发式清洗与反垃圾规则（RefineCode 风格）
“能编译通过”不代表“值得拿来训练”。实测 `mooncakes.io` 中存在大量测试发包与自动生成表，必须通过量化指标剔除：
1. **`moon new` 默认模板包剔除**：过滤包内有效非模板业务代码少于 30 行、或与 `moon new` 默认 `hello` / `fib` 脚手架 MinHash 相似度 $> 0.80$ 的玩具包。
2. **自动生成代码与巨型字面量过滤**：
   - 单行最大长度 $> 1,000$ 字符、或文件平均行长 $> 200$ 字符（典型压缩/生成表）；
   - 数值/字节数组字面量占比 $> 50\%$ 或单文件 $> 100\text{ KB}$ 的词法状态表、Unicode 码表、内嵌 Base64 资源；
   - 单条 `inspect(..., content="...")` 快照字符串超过 $1\text{ KB}$ 时截断或剔除该测试块，防止模型把算力浪费在背诵长段序列化输出上。
3. **信息熵与有效密度门控**：
   - 计算文件级 Gzip 压缩比（`compressed_bytes / raw_bytes`）：剔除压缩比 $< 0.12$ 的高度机械重复代码；
   - 剔除 `deprecated.mbt`、带 `#deprecated` 注解的旧接口，以及函数体为 `abort("todo")` / `panic()` 占比超过 $20\%$ 的半成品包。

### 第 3 层：语法覆盖度、去重集中度与零泄漏统计审计
每次构建自动输出结构化报表 `data/reports/quality_report.json`，硬性检查以下全局分布指标：
1. **单一来源集中度上限（Anti-Dominance Cap）**：任一 `repo_cluster_id` 在 `cpt_permissive` 中的 Token 占比不得超过 **8%**（若超标如大型自动移植库，则按包重要性下采样），防止单一代码风格绑架基座分布。
2. **MoonBit 1.0 核心特性覆盖率矩阵**：利用 MoonBit 词法/AST 分析器统计语料中各核心语法特征的文档覆盖率与频次，确保覆盖无盲区：
   - 类型与模块：`struct`、`enum`、`type`（newtype）、`trait` + `impl`、`pub using`、`.mbti` 接口文件；
   - 现代 1.0 错误处理：`pub suberror`、函数签名 `raise` / `noraise`、`try?` / `catch`；
   - 函数式与控制流：`match` 模式匹配、`is` 模式判断、守卫、`for .. in` 区间与集合迭代、`loop` 标签循环；
   - 参数惯用法：标签参数 `label~`、可选参数 `opt?`、带默认值参数；
   - 测试范式：`test "..."`、`inspect(..., content=...)`、`@quickcheck`；
   - 并发与零拷贝匹配（`v1.6.0` 扩充至 15 项）：`async fn`、`StringView` / `BytesView` / `ArrayView` / `MutArrayView` 视图类型、`lexmatch` / `lexscan`；
   - MoonBit 1.0 RC3/GA 新增特性监控（扩充至 **19 项**）：`extend_trait`（`extend ... with`）、`defer_errdefer`（`defer` / `errdefer`）、`declare_ffi`（`declare` / `extern` / `#external`）、`proof_contract`（`proof_assert` / `proof_let` / `where { proof_*: }` / `#proof_*` / `∀`/`∃`/`→`，均经去注释与去字符串字面量后精确统计）。
3. **去重与去污硬断言**：
   - 精确去重后 SHA-256 重复率 $= 0\%$；同一源码文件不会同时出现在“模块拓扑拼接包”与“独立单文件”中；
   - 内部跨阶段隔离断言：`len(set(cpt.repo_cluster_id) & set(rl.repo_cluster_id)) == 0` 且 `len(set(sft.repo_cluster_id) & set(rl.repo_cluster_id)) == 0`；
   - 外部保留集去污回归集（含重命名变量后的 `Devy1` 样本与 `SWE-AGI` 上游包片段）拦截率 $= 100\%$。

### 第 4 层：1.0 惯用法反模式扫描与人工分层抽检
1. **官方规范反模式打分（基于 `moonbitlang/moonbit-agent-guide`）**：
   - 自动检测 SFT/CPT 高优子集中的典型反模式：例如 `a? : Int?`（无默认值的双重 `Option` 误用）、废弃 `f!(...)` / 旧式 `f?(...)` 调用、SFT/RL 漏网 `#cfg(...)` 条件编译属性、暴露 `internal/*` 具体类型、`config_migration` 缺失围栏/残留危险钩子/原始 JSON/弃用配置指令/非版本化 `moon.mod` 依赖（`invalid_config_migration == 0`），以及 **`erased_mbti_signature_in_prompt` 的显式任务边界契约**：
     - 对 `docstring_to_code`：严格禁止在提示词中使用擦除参数名的 `.mbti` 签名（检出率必须为 `0%`）；
     - 对 `.mbti` 专属任务 `mbti_to_impl`：允许且要求用户提示词在 ```` ```mbti ```` 围栏内提供规范 `.mbti` 接口（不误报为 `erased_mbti_signature_in_prompt`），但该 ```` ```mbti ```` 围栏本身不得含双重 `Option`/旧式 `!`/`internal/*`/`#cfg`，且若含显式 ```` ```moonbit ```` `### Target Signature` 或助手输出的 `.mbt` 实现均必须保留完整显式参数名（缺失 ```` ```mbti ```` 围栏或助手擦除参数名仍直接拦截）。
   - SFT/RL 中上述反模式检出率须为 `0%`（同时在 L1 分别汇报内联含测 `test_verified_count` 与全量 `total_test_verified_count` 消除统计歧义）。
2. **可读抽检视图（Human-in-the-Loop Spot Check）**：
   - 每次导出时随机分层抽取 CPT 20 个模块包、SFT 每类任务各 20 条、RLVR 20 道题，自动渲染为单文件 `data/reports/spot_check_samples.md`，供人工在 15 分钟内肉眼快速核验“题目描述与实现是否语义一致、排版是否干净、上下文拼接头是否自然”。

### 第 5 层：小模型代理闭环验证（Small-Model Proxy Validation —— 最终黄金标准）
参考 `OpenCoder` 与 `FineWeb` 的做法：**不直接上百亿大模型盲训，先用 1B–1.7B 级小基座模型（如 `Qwen2.5-Coder-1.5B-Base` 或 `Qwen3-1.7B-Base`）跑极低成本的代理消融实验**（单卡 LoRA 1–2 小时即可跑完），在完全锁死隔离的保留评测集（1.0 适配版 `HumanEval-MoonBit` 154 题、`MBPP-MoonBit` 355 题、`McEval-Hard-MoonBit` 227 题）上观测三项硬指标：

| 阶段对比 | 观测指标 1：`rl_val` 困惑度 (`val_ppl`) | 观测指标 2：一次编译通过率 (`compile@1`) | 观测指标 3：单元测试通过率 (`pass@1`) | 判定语料合格的充要信号 |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline**（未训原模型） | 基准值 $P_0$ | 通常极低（大量 Rust 幻觉或旧语法） | McEval-Hard 接近 $0\%\text{–}1\%$ | 建立对照组基线 |
| **+ `moonbit-corpus` CPT**（混入通用回放） | $P_1 \ll P_0$（显著下降） | 语法错误大幅消失 | 补全模式下显著提升 | 证明 CPT 拓扑包有效注入了 1.0 语法与标准库知识 |
| **+ `moonbit-corpus` SFT** | 保持低位 | **`compile@1` 大幅跃升（目标 $>75\%$）** | 指令生成 `pass@1` 跨越式增长 | 证明源码级签名抽取与编译报错修复对消除了语法幻觉 |
| **+ `moonbit-corpus` RLVR**（小步 GRPO） | — | 进一步收敛提高 | **`pass@1` / `pass@5` 在未见过的评测集上继续净增长**，且奖励曲线平稳上升无坍缩 | 证明 RL 题库难度梯度合理、未与 CPT 背题重合、且验证器无刷分漏洞 |

---

## 三、一句话总结验收红线

只有同时满足 **“100% 通过 `moonc 1.0` 工具链确定性验证 + 0 许可证/保留集污染 + 0 内部 CPT/RL 簇重叠 + 在 1.5B 代理模型上实测拉升保留集 `compile@1` 与 `pass@1`”**，这批语料才算真正合格并允许打 Tag 发布到 Hugging Face。
