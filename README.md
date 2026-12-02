# moonbit-corpus

面向大模型继续预训练（CPT）、指令微调（SFT）与后训练可验证强化学习（RLVR）的 MoonBit 1.0 训练语料集成与验证管线。

## 文档索引

- [技术架构与分阶段实现规范](docs/TECHNICAL_DESIGN.md)：混合架构选型（MoonBit 语义内核 + Python 并发沙箱与 ML 数据层）、模块职责、安全隔离、Parquet Schema 与六阶段路线图。
- [数据质量保障体系与业界对标规范](docs/QUALITY_ASSURANCE.md)：对标主流代码语料工程，定义五层自动化质检门控、防泄漏/防作弊探针与小模型代理闭环验证标准。
- [标准研发分支与并行协作工作流](docs/WORKFLOW.md)：`main` / `dev` / `feat/*` 分支保护策略、任务依赖 DAG、五波次并行开发矩阵与 `git worktree` 操作规程。
