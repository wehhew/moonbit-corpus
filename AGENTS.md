---
description: Project-scoped rules for moonbit-corpus cloud/remote engineering sessions.
---

# `moonbit-corpus` 项目 Agent 规则

## 云端环境开工前工具链检查与安装（强制）

在云端/远端容器环境（如 DevBox、CI、Colab 等）开始本项目任何代码修改或验证工作**之前**，必须先检查并配齐项目所需工具链，而不是在缺失时直接跳过真工具链测试：

1. **检查工具链状态**：
   - MoonBit 1.0：先检查 `$HOME/.moon/bin`（Windows 为 `%USERPROFILE%\.moon\bin`）并加入当前会话 `PATH`，统一运行 `moon version --all`（或分别核验 `moon --version`、`moonrun --version`、`moonc -v`；注意 `moonc` 不支持 `--version`）。
   - Python / `uv`：`python3 --version`（Windows 为 `python --version`）、`uv --version`，并执行 `uv sync --extra dev` 确保开发依赖就绪。
2. **缺失时主动安装**：
   - 若缺失 MoonBit 工具链：
     - Linux/macOS：`curl -fsSL https://cli.moonbitlang.com/install/unix.sh | bash`，随后导出 `PATH="$HOME/.moon/bin:$PATH"`；
     - Windows（PowerShell）：`Set-ExecutionPolicy RemoteSigned -Scope CurrentUser; irm https://cli.moonbitlang.com/install/powershell.ps1 | iex`，随后将 `$env:USERPROFILE\.moon\bin` 加入当前会话 `PATH`；
     - 安装后运行 `moon version --all`、`moon -C mbt_core update`、`moon -C mbt_core check --deny-warn` 验证就绪。
   - 若缺失 `uv` 或 Python 依赖：
     - Linux/macOS：`curl -LsSf https://astral.sh/uv/install.sh | sh`（并确保 `$HOME/.local/bin` 在 `PATH` 中）；
     - Windows（PowerShell）：`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`；
     - 随后执行 `uv sync --extra dev` 补齐开发依赖。
3. **安装失败必须按实际报告**：
   - 若因沙箱网络白名单拦截、外网不可达、权限不足、架构不兼容或安装脚本报错导致安装失败，**严禁编造成功或隐瞒失败**；必须如实记录所执行的安装命令、退出码与关键错误输出，并在最终汇报中明确标注受影响的真工具链检查项为「未运行 + 实际失败原因」。
   - **红线不变量**：严禁尝试绕过沙箱网络/权限限制；遵守仓库卫生规范（UTF-8 无 BOM + Unix LF，严禁直推 `main`/`dev`）。
