#!/usr/bin/env python3
"""Run grok娘 through the Cursor CLI on a GitHub Actions runner.

Comment bodies, titles, and other untrusted text are read from the GitHub
event file or from process arguments. They are never interpolated into a
shell command. The persona checkout lives outside the repository work tree.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

CANONICAL_REPO = "wehhew/moonbit-corpus"
CANONICAL_OWNER = "wehhew"
CANONICAL_URL = f"https://github.com/{CANONICAL_REPO}"
API_ROOT = "https://api.github.com"
ALLOWED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
WORK_LABELS = {"todo", "agent:grok"}
MODES = {"custom", "review-pr", "todo-issue"}
PERSONA_SPARSE_PATTERN = "/.github/agent-personas/grok.md"
DEFAULT_PERSONA_REF = "agent-persona/grok"
DEFAULT_MODEL = "auto"
DEFAULT_TIMEOUT_SECONDS = 900
GIT_USER_NAME = "github-actions[bot]"
GIT_USER_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"
USER_AGENT = "moonbit-corpus-grok-workflow"
POSITIVE_INT_RE = re.compile(r"^[1-9][0-9]{0,17}$")
LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")
REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,200}$")
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@/+-]{0,127}$")
TIMEOUT_RE = re.compile(r"^[1-9][0-9]{0,4}$")
RUN_ID_RE = re.compile(r"^[0-9]{1,20}$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# /grok and /grok娘, case-insensitive. @grok and @cursor are not triggers.
TRIGGER_RE = re.compile(
    r"(?<![A-Za-z0-9_])/grok(?:娘|(?![A-Za-z0-9_]))",
    re.IGNORECASE,
)
CONNECTIVITY_PROMPT = (
    "只读连通性测试：确认你可以读取本仓库与 grok 人设，并用中文简短回复已连通。"
    "不要修改代码，不要创建分支或 Pull Request。"
)
REVIEW_EVENT_TEXT = (
    "按人设「职责一：审核并合入 PR」执行。"
    "技术判断保持严格；写给作者的评审再用 grok娘口吻，先给结论再列要点。"
    "四条标准都有实证、CI 已通过且没有冲突时，提交通过评审并 squash merge。"
    "有阻塞问题就不要合入，逐条写清文件、原因和修改建议。"
    "当前工作树是 PR head 的分离头指针，可以阅读代码，并用 gh pr diff 查看差异。"
    "不要往该 PR 的 head 分支推新提交，以免 synchronize 再次触发你自己。"
    "不要直接向 main 或 dev 推送。本地 pre-push 钩子会拒绝这两次推送。"
)
REVIEW_COMMENT_TEXT = (
    "这次是被人用 /grok 或 /grok娘 叫起来的，不是 pull_request 事件本身。"
    "先回应这条评论里的具体请求。"
    "只有评论明确要求审核并合入时，才按职责一做完整评审；"
    "四条标准都有实证、CI 已通过且没有冲突时才 squash merge。"
    "没有明确要求合入，就不要合入，也不要往该 PR 的 head 分支推提交。"
    "不要直接向 main 或 dev 推送。"
)
TODO_TEXT = (
    "按人设「职责二」执行：先读仓库规范和 Issue 验收标准，"
    "从 origin/dev 切独立特性分支并完成实现，跑通与改动对应的验证，"
    "然后用 gh pr create --base dev 提起 PR。"
    "PR 正文要有 Closes #<Issue 编号>，并写上实际命令和真实结果。"
    "当前工作树是 origin/dev 的分离头指针，不要在 main 或 dev 分支上提交。"
    "严禁直接 push main 或 dev。人设允许的、必须进入默认分支才生效的配置改动，"
    "可以另开指向 main 的 PR，但依然禁止直推 main 或 dev。"
    "做完后用 grok娘口吻在 Issue 下回复 PR 链接。"
)
CUSTOM_TEXT = (
    "按人设「回复与行动」执行。"
    "若这次只是提问、确认、解释或只读连通性测试：只回复，不改代码，不建分支，不开 PR。"
    "若评论或手动 prompt 明确要求实现或修复：再按职责二做，并附上真实运行结果。"
    "没有跑过的检查不要写成通过。"
    "不要直接向 main 或 dev 推送。"
)


class Skip(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class Die(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class Trigger:
    event_name: str = ""
    action: str = ""
    sender_type: str = ""
    actor: str = ""
    repo: str = ""
    pr_number: str = ""
    pr_title: str = ""
    pr_body: str = ""
    pr_head_ref: str = ""
    pr_base_ref: str = ""
    pr_head_repo: str = ""
    pr_fork: bool = False
    pr_draft: bool = False
    pr_author_association: str = ""
    pr_author_type: str = ""
    issue_number: str = ""
    issue_title: str = ""
    issue_body: str = ""
    issue_labels: tuple[str, ...] = ()
    issue_author_association: str = ""
    issue_is_pr: bool = False
    comment_id: str = ""
    comment_body: str = ""
    comment_association: str = ""
    comment_user_type: str = ""
    comment_path: str = ""
    comment_line: str = ""
    comment_diff: str = ""
    label_name: str = ""
    input_mode: str = ""
    input_issue_number: str = ""
    input_pr_number: str = ""
    input_prompt: str = ""
    input_starting_ref: str = ""
    input_persona_ref: str = ""


@dataclass(frozen=True)
class ReactionTarget:
    kind: str
    url: str


@dataclass(frozen=True)
class Destination:
    kind: str = "none"
    number: str = ""
    comment_id: str = ""


@dataclass(frozen=True)
class CliResult:
    ok: bool
    timed_out: bool
    returncode: int
    stdout: str
    stderr: str


def env(name: str) -> str:
    value = os.environ.get(name)
    if value is None:
        return ""
    return value


def secrets_from_environ() -> list[str]:
    found = []
    for name in ("CURSOR_API_KEY", "GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(name) or ""
        if value:
            found.append(value)
    return found


def redact_text(text: str | None, secrets: list[str] | None = None) -> str:
    if text is None:
        return ""
    value = str(text)
    chosen = secrets_from_environ() if secrets is None else secrets
    expanded: list[str] = []
    for secret in chosen:
        if not secret or len(secret) < 8:
            continue
        expanded.append(secret)
        quoted = urllib.parse.quote(secret, safe="")
        if quoted != secret:
            expanded.append(quoted)
        basic = base64.b64encode(f"x-access-token:{secret}".encode()).decode("ascii")
        expanded.append(basic)
        expanded.append(f"x-access-token:{secret}")
    for secret in sorted(set(expanded), key=len, reverse=True):
        value = value.replace(secret, "[REDACTED]")
    return value


def clip(text: str | None, limit: int = 20000) -> str:
    if text is None:
        return ""
    value = str(text)
    if len(value) <= limit:
        return value
    return value[:limit] + "\n…（已截断）"


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def clean_number(raw: object) -> str:
    if raw is None or raw is False:
        return ""
    value = str(raw).strip()
    if not value:
        return ""
    if not POSITIVE_INT_RE.fullmatch(value):
        raise Die("ERROR: issue, pull request, or comment number is not a positive integer.")
    return value


def validate_ref(ref: str) -> str:
    if (
        not ref
        or not REF_RE.fullmatch(ref)
        or ref.startswith("-")
        or ".." in ref
        or "//" in ref
        or ref.endswith("/")
        or ref.endswith(".")
        or ref.endswith(".lock")
    ):
        raise Die("ERROR: git ref contains unsupported characters.")
    return ref


def has_trigger(body: str | None) -> bool:
    if not body:
        return False
    return TRIGGER_RE.search(body) is not None


def is_work_label(name: str | None) -> bool:
    if not isinstance(name, str):
        return False
    return name.strip().casefold() in WORK_LABELS


def has_work_label(names: tuple[str, ...] | list[str]) -> bool:
    return any(is_work_label(name) for name in names)


def same_person(left: str, right: str) -> bool:
    return bool(left) and left.casefold() == right.casefold()


def association_allowed(value: str) -> bool:
    return value in ALLOWED_ASSOCIATIONS


def collaborator_permission_allowed(payload: dict) -> bool:
    permission = str(payload.get("permission") or "")
    role = str(payload.get("role_name") or "")
    if permission == "none" or role == "none":
        return False
    return permission in {"admin", "write", "read"} or role in {
        "admin",
        "maintain",
        "write",
        "triage",
        "read",
    }


def permission_from_response(status: int, raw: bytes) -> bool:
    if status == 404:
        return False
    if status != 200:
        raise Die(
            "ERROR: could not verify that the actor is OWNER, MEMBER, or COLLABORATOR "
            f"(HTTP {status}). Refusing to launch."
        )
    try:
        data = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise Die("ERROR: collaborator permission response was not JSON. Refusing to launch.") from exc
    if not isinstance(data, dict):
        raise Die("ERROR: collaborator permission response was not an object. Refusing to launch.")
    return collaborator_permission_allowed(data)


def permission_endpoint(actor: str) -> str:
    if not LOGIN_RE.fullmatch(actor or ""):
        raise Die("ERROR: actor login has an unexpected shape. Refusing to launch.")
    return f"{API_ROOT}/repos/{CANONICAL_REPO}/collaborators/{actor}/permission"


def assert_not_bot(*types: str) -> None:
    for value in types:
        if (value or "").strip() == "Bot":
            raise Die("ERROR: refusing to launch for a Bot actor.")


def assert_association(kind: str, value: str) -> None:
    if value not in ALLOWED_ASSOCIATIONS:
        raise Die(f"ERROR: {kind} association {value or '(empty)'} is not OWNER, MEMBER, or COLLABORATOR.")


def cursor_model() -> str:
    raw = env("CURSOR_MODEL").strip() or DEFAULT_MODEL
    if not MODEL_RE.fullmatch(raw):
        raise Die("ERROR: CURSOR_MODEL contains unsupported characters.")
    return raw


def cli_timeout_seconds() -> int:
    raw = env("CLI_TIMEOUT_SECONDS").strip() or str(DEFAULT_TIMEOUT_SECONDS)
    if not TIMEOUT_RE.fullmatch(raw):
        raise Die("ERROR: CLI_TIMEOUT_SECONDS is not a positive integer.")
    value = int(raw)
    if value > 3600:
        raise Die("ERROR: CLI_TIMEOUT_SECONDS is too large.")
    return value


def actions_run_url(run_id: str | None = None) -> str:
    value = env("GITHUB_RUN_ID") if run_id is None else run_id
    if RUN_ID_RE.fullmatch(value or ""):
        return f"{CANONICAL_URL}/actions/runs/{value}"
    return f"{CANONICAL_URL}/actions"


def persona_ref_for(trigger: Trigger) -> str:
    if trigger.event_name == "workflow_dispatch" and trigger.input_persona_ref.strip():
        return validate_ref(trigger.input_persona_ref.strip())
    return DEFAULT_PERSONA_REF


def assert_persona_outside_workspace(dest: str, workspace: str) -> None:
    if not dest or dest in {"/", "."}:
        raise Die("ERROR: persona directory is missing or unsafe.")
    real_dest = os.path.realpath(dest)
    real_workspace = os.path.realpath(workspace or ".")
    if real_dest == real_workspace or real_dest.startswith(real_workspace + os.sep):
        raise Die("ERROR: persona checkout is inside the repository work tree. Refusing to run.")
    if real_workspace == real_dest or real_workspace.startswith(real_dest + os.sep):
        raise Die("ERROR: persona directory contains the repository work tree. Refusing to run.")


def persona_origin_url() -> str:
    return f"https://github.com/{CANONICAL_REPO}.git"


def persona_command_plan(dest: str, ref: str) -> list[list[str]]:
    validate_ref(ref)
    origin = persona_origin_url()
    return [
        ["git", "init", "-q", "-b", "main", dest],
        ["git", "-C", dest, "remote", "add", "origin", origin],
        ["git", "config", "--global", "--add", "safe.directory", dest],
        ["git", "-C", dest, "fetch", "--depth", "1", "origin", ref],
        ["git", "-C", dest, "sparse-checkout", "set", "--no-cone", PERSONA_SPARSE_PATTERN],
        ["git", "-C", dest, "checkout", "FETCH_HEAD"],
    ]


def detached_head_name_ok(name: str) -> bool:
    return (name or "").strip() == "HEAD"


def assert_safe_git_args(args: list[str]) -> None:
    if not args or args[0] != "git":
        raise Die("ERROR: refusing to run a non-git command from the git helper.")
    if any("\n" in arg or "\x00" in arg for arg in args):
        raise Die("ERROR: refusing a git argument that contains a newline.")
    if "push" in args:
        raise Die("ERROR: the runner refuses to push. main and dev stay protected.")


def worktree_plan(
    mode: str,
    head: str,
    base: str,
    starting_ref: str,
    hooks_path: str = ".githooks",
) -> list[list[str]]:
    plan = [
        ["git", "config", "user.name", GIT_USER_NAME],
        ["git", "config", "user.email", GIT_USER_EMAIL],
    ]
    if hooks_path:
        plan.append(["git", "config", "core.hooksPath", hooks_path])
    if mode == "review-pr":
        if base:
            plan.append(["git", "fetch", "origin", "--", validate_ref(base)])
        if not head:
            raise Die("ERROR: review-pr mode has no pull request head ref.")
        plan.append(["git", "fetch", "origin", "--", validate_ref(head)])
        plan.append(["git", "checkout", "--detach", "FETCH_HEAD"])
        return plan
    if mode == "todo-issue":
        plan.append(["git", "fetch", "origin", "--", "dev"])
        plan.append(["git", "checkout", "--detach", "FETCH_HEAD"])
        return plan
    ref = validate_ref(starting_ref or "main")
    plan.append(["git", "fetch", "origin", "--", ref])
    plan.append(["git", "checkout", "--detach", "FETCH_HEAD"])
    return plan


def build_cli_argv(binary: str, model: str, prompt: str) -> list[str]:
    return [binary, "-p", "--force", "--trust", "--output-format", "text", "--model", model, prompt]


def resolve_cli(which=shutil.which) -> str:
    for name in ("agent", "cursor-agent"):
        found = which(name)
        if found:
            return found
    raise Die("ERROR: neither agent nor cursor-agent is on PATH.")


def feedback_key(kind: str, raw_id: str) -> str:
    return f"{kind}:{raw_id}"


def needs_fallback(before: set[str] | None, after: set[str] | None) -> bool:
    """Return true only when we can see that the CLI published nothing new.

    A failed "after" snapshot must not invent a reply: the CLI may already
    have commented, and a second copy would be worse than leaving the log.
    """
    if after is None:
        return False
    if before is None:
        return len(after) == 0
    return not (after - before)


def fallback_destination(trigger: Trigger, mode: str) -> Destination:
    if (
        trigger.event_name == "pull_request_review_comment"
        and trigger.comment_id
        and (trigger.pr_number or trigger.issue_number)
    ):
        return Destination(
            "review_thread",
            trigger.pr_number or trigger.issue_number,
            trigger.comment_id,
        )
    if mode == "review-pr":
        number = trigger.pr_number or trigger.issue_number or trigger.input_pr_number or trigger.input_issue_number
    elif mode == "todo-issue":
        number = trigger.issue_number or trigger.input_issue_number
    else:
        number = (
            trigger.issue_number
            or trigger.pr_number
            or trigger.input_issue_number
            or trigger.input_pr_number
        )
    if number:
        return Destination("issue_comment", number, "")
    return Destination("none")


def reaction_targets(trigger: Trigger) -> list[ReactionTarget]:
    targets: list[ReactionTarget] = []

    def add(kind: str, url: str) -> None:
        if url and all(item.url != url for item in targets):
            targets.append(ReactionTarget(kind, url))

    if trigger.event_name == "issue_comment" and trigger.comment_id:
        add("issue_comment", _reactions_url(f"issues/comments/{trigger.comment_id}"))
        return targets
    if trigger.event_name == "pull_request_review_comment" and trigger.comment_id:
        add("review_comment", _reactions_url(f"pulls/comments/{trigger.comment_id}"))
        return targets
    if trigger.event_name == "issues" and trigger.issue_number:
        add("issue", _reactions_url(f"issues/{trigger.issue_number}"))
        return targets
    if trigger.event_name == "pull_request" and trigger.pr_number:
        add("issue", _reactions_url(f"issues/{trigger.pr_number}"))
        return targets
    if trigger.event_name == "workflow_dispatch":
        for number in (trigger.input_issue_number, trigger.input_pr_number):
            if number:
                add("issue", _reactions_url(f"issues/{number}"))
        return targets
    return targets


def _reactions_url(suffix: str) -> str:
    return f"{API_ROOT}/repos/{CANONICAL_REPO}/{suffix}/reactions"


def assert_github_api_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    prefix = f"/repos/{CANONICAL_REPO}/"
    if parsed.scheme != "https" or parsed.netloc != "api.github.com" or not parsed.path.startswith(prefix):
        raise Die("ERROR: refusing to call an unexpected GitHub URL.")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise Die("ERROR: refusing to call an unexpected GitHub URL.")


def pr_checkout_allowed(is_cross: bool) -> None:
    if is_cross:
        raise Die("ERROR: refusing a fork or cross-repository pull request.")


def route(trigger: Trigger, permission_lookup) -> str:
    if trigger.repo and trigger.repo != CANONICAL_REPO:
        raise Die(f"ERROR: this workflow only runs for {CANONICAL_REPO}.")
    if trigger.event_name == "workflow_dispatch":
        mode = (trigger.input_mode or "custom").strip()
        if mode not in MODES:
            raise Die(f"ERROR: unsupported workflow_dispatch mode {mode!r}.")
        if mode == "todo-issue" and not trigger.input_issue_number:
            raise Die("ERROR: todo-issue mode requires issue_number.")
        if mode == "review-pr" and not (trigger.input_pr_number or trigger.input_issue_number):
            raise Die("ERROR: review-pr mode requires pr_number or issue_number.")
        return mode
    if trigger.event_name == "pull_request":
        assert_not_bot(trigger.sender_type, trigger.pr_author_type)
        if trigger.pr_draft:
            raise Skip("Draft pull request. Skipping.")
        if trigger.pr_fork or trigger.pr_head_repo != CANONICAL_REPO:
            raise Die("ERROR: refusing a fork or cross-repository pull request.")
        assert_association("pull request author", trigger.pr_author_association)
        return "review-pr"
    if trigger.event_name in {"issue_comment", "pull_request_review_comment"}:
        if trigger.action != "created":
            raise Die(f"ERROR: unsupported comment action {trigger.action!r}.")
        assert_not_bot(trigger.sender_type, trigger.comment_user_type)
        assert_association("commenter", trigger.comment_association)
        if not has_trigger(trigger.comment_body):
            raise Skip("Comment does not contain /grok or /grok娘. Skipping.")
        if trigger.event_name == "pull_request_review_comment":
            if trigger.pr_fork or trigger.pr_head_repo != CANONICAL_REPO:
                raise Die("ERROR: refusing a fork or cross-repository pull request.")
            return "review-pr"
        if trigger.issue_is_pr:
            return "review-pr"
        if has_work_label(trigger.issue_labels):
            return "todo-issue"
        return "custom"
    if trigger.event_name == "issues":
        assert_not_bot(trigger.sender_type)
        if trigger.action == "opened":
            if not has_work_label(trigger.issue_labels):
                raise Skip("Opened issue has no todo or agent:grok label. Skipping.")
            assert_association("issue author", trigger.issue_author_association)
            return "todo-issue"
        if trigger.action == "labeled":
            if not is_work_label(trigger.label_name):
                raise Skip(f"Label {trigger.label_name!r} is not todo or agent:grok. Skipping.")
            if same_person(trigger.actor, CANONICAL_OWNER):
                print("labeler association=OWNER")
                return "todo-issue"
            if not permission_lookup(trigger.actor):
                raise Die(
                    f"ERROR: {trigger.actor} is not OWNER, MEMBER, or COLLABORATOR. Refusing to launch."
                )
            return "todo-issue"
        raise Die(f"ERROR: unsupported issues action {trigger.action!r}.")
    raise Die(f"ERROR: unsupported event {trigger.event_name!r}.")


def validate_request(trigger: Trigger, mode: str) -> None:
    persona_ref_for(trigger)
    if trigger.event_name == "workflow_dispatch":
        validate_ref((trigger.input_starting_ref or "main").strip())
    if mode == "review-pr" and trigger.event_name == "pull_request":
        validate_ref(trigger.pr_head_ref)
    cursor_model()


def cli_reply_text(result: CliResult) -> str:
    parts: list[str] = []
    if result.timed_out:
        parts.append("这次运行超时了，没有正常结束。")
    elif not result.ok:
        parts.append(f"这次运行失败了（exit {result.returncode}）。")
    stdout = (result.stdout or "").strip()
    if stdout:
        parts.append(stdout)
    elif not result.ok:
        stderr = (result.stderr or "").strip()
        if stderr:
            parts.append(stderr)
    if not parts:
        parts.append("这次运行没有留下文本输出。")
    return "\n\n".join(parts)


def build_fallback_body(text: str, run_url: str, secrets: list[str] | None = None) -> str:
    footer = f"\n\n---\ngrok娘 · 运行日志：{run_url}\n"
    cleaned = strip_ansi(redact_text(text, secrets)).strip()
    if not cleaned:
        cleaned = "这次运行没有留下文本输出。"
    max_len = 60000
    if len(cleaned) + len(footer) > max_len:
        keep = max_len - len(footer) - 20
        cleaned = cleaned[:keep] + "\n…（已截断）"
    return cleaned + footer


def mode_instructions(mode: str, event_name: str) -> str:
    if mode == "review-pr" and event_name == "pull_request":
        return REVIEW_EVENT_TEXT
    if mode == "review-pr":
        return REVIEW_COMMENT_TEXT
    if mode == "todo-issue":
        return TODO_TEXT
    return CUSTOM_TEXT


def starting_ref_for(trigger: Trigger, mode: str, head: str) -> str:
    if mode == "review-pr":
        if not head:
            raise Die("ERROR: review-pr mode has no pull request head ref.")
        return validate_ref(head)
    if mode == "todo-issue":
        return "dev"
    if trigger.event_name == "workflow_dispatch":
        return validate_ref((trigger.input_starting_ref or "main").strip())
    return "main"


def manual_prompt_for(trigger: Trigger, mode: str) -> str:
    manual = trigger.input_prompt.strip()
    if mode == "custom" and trigger.event_name == "workflow_dispatch" and not manual:
        return CONNECTIVITY_PROMPT
    return manual


def render_prompt(persona: str, trigger: Trigger, mode: str) -> str:
    title = trigger.issue_title or trigger.pr_title
    body = trigger.issue_body or trigger.pr_body
    number = trigger.issue_number or trigger.pr_number or trigger.input_issue_number or trigger.input_pr_number
    pr_number = trigger.pr_number or (trigger.input_pr_number if mode == "review-pr" else "")
    if mode == "review-pr" and not pr_number:
        pr_number = trigger.issue_number or trigger.input_issue_number
    head = trigger.pr_head_ref
    base = trigger.pr_base_ref
    labels = ", ".join(trigger.issue_labels) if trigger.issue_labels else "（无）"
    pr_url = f"{CANONICAL_URL}/pull/{pr_number}" if pr_number else ""
    lines = [
        persona.strip(),
        "",
        "---",
        "",
        "## 本次调用",
        "",
        f"- 模式: {mode}",
        f"- 事件: {trigger.event_name} {trigger.action}".rstrip(),
        f"- 触发者: {trigger.actor or '（无）'}",
        f"- 人设 ref: {persona_ref_for(trigger)}",
        f"- startingRef: {starting_ref_for(trigger, mode, head)}",
        f"- 运行日志: {actions_run_url()}",
        "人设正文已经包含在这条 prompt 里。不要创建、提交或合并 `.github/agent-personas/grok.md`。",
        "你在 GitHub Actions runner 里通过 Cursor CLI 运行，git 身份已经配置为 github-actions[bot]。",
        "core.hooksPath 指向 .githooks，直接 push main 或 dev 会被拒绝。不要删除或绕过这个钩子。",
        "不要打印、提交或复述 CURSOR_API_KEY、GH_TOKEN 或 GITHUB_TOKEN。",
        "",
        "## 模式要求",
        "",
        mode_instructions(mode, trigger.event_name),
    ]
    manual = manual_prompt_for(trigger, mode)
    if manual:
        lines.extend(["", "## 手动 prompt", "", clip(manual)])
    if number and mode != "review-pr":
        lines.extend(
            [
                "",
                "## Issue",
                "",
                f"- 编号: {number}",
                f"- 标签: {labels}",
                f"- 标题: {clip(title, 500) or '（无）'}",
                "",
                "### 正文",
                "",
                clip(body) or "（无）",
            ]
        )
    if trigger.comment_body:
        lines.extend(["", "## 评论", "", clip(trigger.comment_body)])
    if trigger.event_name == "pull_request_review_comment":
        lines.extend(
            [
                "",
                "## 行内评审评论",
                "",
                f"- comment id: {trigger.comment_id or '（无）'}",
                f"- 文件: {trigger.comment_path or '（无）'}",
                f"- 行: {trigger.comment_line or '（无）'}",
                "",
                "### diff hunk",
                "",
                clip(trigger.comment_diff, 8000) or "（无）",
                "",
                "优先回复这条行内评论所在的 thread。",
            ]
        )
    if pr_number:
        lines.extend(
            [
                "",
                "## Pull request",
                "",
                f"- 编号: {pr_number}",
                f"- 链接: {pr_url}",
                f"- head: {head or '（未知）'}",
                f"- base: {base or '（未知）'}",
                f"- 标题: {clip(title, 500) or '（无）'}",
                "",
                "### 正文",
                "",
                clip(body) or "（无）",
            ]
        )
    lines.extend(
        [
            "",
            "## 回复方式",
            "",
            "你可以自行用 gh 在目标 Issue 或 PR 上发表评论或 review。",
            "如果你没有留下新的评论或 review，工作流会把你的最终文本发出去。",
            "行内评审评论会回复到原来的 thread。不要重复回复。",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def _string(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _mapping(value: object) -> dict:
    if isinstance(value, dict):
        return value
    return {}


def _label_names(issue: dict) -> tuple[str, ...]:
    labels = issue.get("labels") or []
    names: list[str] = []
    if not isinstance(labels, list):
        return ()
    for item in labels:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
        elif isinstance(item, str):
            names.append(item)
    return tuple(names)


def _apply_pull_request(fields: dict, pr: dict) -> None:
    head = _mapping(pr.get("head"))
    base = _mapping(pr.get("base"))
    head_repo = _mapping(head.get("repo"))
    user = _mapping(pr.get("user"))
    number = clean_number(pr.get("number"))
    title = _string(pr.get("title"))
    body = _string(pr.get("body"))
    fields.update(
        {
            "pr_number": number,
            "issue_number": number,
            "pr_title": title,
            "pr_body": body,
            "issue_title": title,
            "issue_body": body,
            "pr_head_ref": _string(head.get("ref")),
            "pr_base_ref": _string(base.get("ref")),
            "pr_head_repo": _string(head_repo.get("full_name")),
            "pr_fork": bool(head_repo.get("fork")),
            "pr_draft": bool(pr.get("draft")),
            "pr_author_association": _string(pr.get("author_association")),
            "pr_author_type": _string(user.get("type")),
            "issue_is_pr": True,
        }
    )


def _apply_issue(fields: dict, issue: dict) -> None:
    number = clean_number(issue.get("number"))
    fields.update(
        {
            "issue_number": number,
            "issue_title": _string(issue.get("title")),
            "issue_body": _string(issue.get("body")),
            "issue_labels": _label_names(issue),
            "issue_author_association": _string(issue.get("author_association")),
            "issue_is_pr": isinstance(issue.get("pull_request"), dict),
        }
    )
    if fields["issue_is_pr"]:
        fields["pr_number"] = number
        fields["pr_title"] = fields["issue_title"]
        fields["pr_body"] = fields["issue_body"]


def _apply_comment(fields: dict, comment: dict) -> None:
    line = comment.get("line")
    if line is None:
        line = comment.get("original_line")
    fields.update(
        {
            "comment_id": clean_number(comment.get("id")),
            "comment_body": _string(comment.get("body")),
            "comment_association": _string(comment.get("author_association")),
            "comment_user_type": _string(_mapping(comment.get("user")).get("type")),
            "comment_path": _string(comment.get("path")),
            "comment_line": "" if line is None else str(line),
            "comment_diff": _string(comment.get("diff_hunk")),
        }
    )


def trigger_from_payload(event_name: str, payload: dict, actor: str = "", repo: str = "") -> Trigger:
    if not isinstance(payload, dict):
        raise Die("ERROR: GitHub event payload was not an object.")
    sender = _mapping(payload.get("sender"))
    fields: dict = {
        "event_name": event_name,
        "action": _string(payload.get("action")),
        "sender_type": _string(sender.get("type")),
        "actor": actor or _string(sender.get("login")),
        "repo": repo,
    }
    if event_name == "workflow_dispatch":
        inputs = _mapping(payload.get("inputs"))
        fields.update(
            {
                "input_mode": _string(inputs.get("mode")).strip(),
                "input_issue_number": clean_number(inputs.get("issue_number")),
                "input_pr_number": clean_number(inputs.get("pr_number")),
                "input_prompt": _string(inputs.get("prompt")),
                "input_starting_ref": _string(inputs.get("starting_ref")).strip(),
                "input_persona_ref": _string(inputs.get("persona_ref")).strip(),
            }
        )
        return Trigger(**fields)
    if event_name == "pull_request":
        _apply_pull_request(fields, _mapping(payload.get("pull_request")))
        return Trigger(**fields)
    if event_name == "issues":
        _apply_issue(fields, _mapping(payload.get("issue")))
        fields["label_name"] = _string(_mapping(payload.get("label")).get("name"))
        return Trigger(**fields)
    if event_name == "issue_comment":
        _apply_issue(fields, _mapping(payload.get("issue")))
        _apply_comment(fields, _mapping(payload.get("comment")))
        return Trigger(**fields)
    if event_name == "pull_request_review_comment":
        _apply_pull_request(fields, _mapping(payload.get("pull_request")))
        _apply_comment(fields, _mapping(payload.get("comment")))
        return Trigger(**fields)
    raise Die(f"ERROR: unsupported event {event_name!r}.")


def load_trigger() -> Trigger:
    path = env("GITHUB_EVENT_PATH")
    if not path:
        raise Die("ERROR: GITHUB_EVENT_PATH is empty.")
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise Die(f"ERROR: could not read the GitHub event payload: {exc}") from exc
    return trigger_from_payload(
        env("GITHUB_EVENT_NAME"),
        payload,
        actor=env("GITHUB_ACTOR"),
        repo=env("GITHUB_REPOSITORY"),
    )


def github_token() -> str:
    return env("GH_TOKEN").strip() or env("GITHUB_TOKEN").strip()


def require_api_key() -> str:
    key = env("CURSOR_API_KEY")
    if not key.strip():
        raise Die(
            "ERROR: GitHub Actions secret CURSOR_API_KEY is empty or unset. "
            "Add the repository Actions secret CURSOR_API_KEY and re-run this workflow. "
            "The key was not printed."
        )
    return key


def require_github_token() -> str:
    token = github_token()
    if not token:
        raise Die("ERROR: GH_TOKEN and GITHUB_TOKEN are empty. Refusing to run.")
    return token


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_request(url: str, method: str, payload: dict | None, headers: dict, timeout: int = 60) -> tuple[int, bytes]:
    assert_github_api_url(url)
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, response.read(1_000_000)
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read(1_000_000)
        except Exception:
            body = b""
        return exc.code, body
    except urllib.error.URLError as exc:
        raise Die(f"ERROR: request to api.github.com failed: {exc.reason}") from exc


def github_headers(token: str, write_json: bool = False) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": USER_AGENT,
    }
    if write_json:
        headers["Content-Type"] = "application/json"
    return headers


def permission_lookup_live(actor: str) -> bool:
    token = require_github_token()
    url = permission_endpoint(actor)
    status, raw = http_request(url, "GET", None, github_headers(token))
    allowed = permission_from_response(status, raw)
    if allowed:
        print(f"labeler permission verified for {actor}")
    return allowed


def post_reactions(targets: list[ReactionTarget] | list[dict], content: str) -> bool:
    token = github_token()
    if not token:
        print(f"WARNING: {content} reaction skipped because the GitHub token is empty. Continuing.")
        return False
    if content not in {"eyes", "rocket", "confused"}:
        print(f"WARNING: ignoring unsupported reaction {content!r}. Continuing.")
        return False
    delivered = False
    for target in targets:
        if isinstance(target, ReactionTarget):
            url = target.url
            kind = target.kind
        else:
            url = str(target.get("url") or "")
            kind = str(target.get("kind") or "")
        try:
            assert_github_api_url(url)
        except Die as exc:
            print(f"WARNING: {redact_text(exc.message)} Continuing.")
            continue
        try:
            status, raw = http_request(
                url,
                "POST",
                {"content": content},
                github_headers(token, write_json=True),
                timeout=30,
            )
        except Die as exc:
            print(f"WARNING: {content} reaction failed: {redact_text(exc.message)} Continuing.")
            continue
        if status in {200, 201}:
            path = urllib.parse.urlparse(url).path
            print(f"{content} reaction status={status} kind={kind} target={path}")
            delivered = True
            continue
        detail = redact_text(raw.decode("utf-8", "replace")[:300])
        print(f"WARNING: {content} reaction failed with HTTP {status}: {detail}. Continuing.")
    return delivered


def set_output(name: str, value: str) -> None:
    path = env("GITHUB_OUTPUT")
    if not path:
        return
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        return
    if "\n" in value:
        return
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(f"{name}={value}\n")


def state_path() -> str:
    path = env("GROK_STATE_PATH")
    if path:
        return path
    return os.path.join(tempfile.gettempdir(), "grok-state.json")


def load_state() -> dict:
    path = state_path()
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(data, dict):
        return data
    return {}


def save_state(state: dict) -> None:
    path = state_path()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def workspace_root() -> str:
    return env("GITHUB_WORKSPACE") or os.getcwd()


def persona_dir() -> str:
    configured = env("PERSONA_DIR")
    if configured:
        return configured
    return os.path.join(env("RUNNER_TEMP") or tempfile.gettempdir(), "persona-branch")


def github_basic_header(token: str) -> str:
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    return f"AUTHORIZATION: basic {encoded}"


def git_auth_env(base: dict[str, str], token: str) -> dict[str, str]:
    child = dict(base)
    child["GIT_TERMINAL_PROMPT"] = "0"
    if token:
        # Scoped to github.com and kept in the process environment, not in .git/config.
        child["GIT_CONFIG_COUNT"] = "1"
        child["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
        child["GIT_CONFIG_VALUE_0"] = github_basic_header(token)
    return child


def run_git(args: list[str], cwd: str | None = None, token: str = "") -> subprocess.CompletedProcess[str]:
    assert_safe_git_args(args)
    child_env = git_auth_env(os.environ.copy(), token)
    completed = subprocess.run(
        args,
        cwd=cwd,
        env=child_env,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = redact_text((completed.stderr or completed.stdout or "").strip())
        raise Die(f"ERROR: {' '.join(args[:4])} failed: {detail[:500]}")
    return completed


def checkout_persona(dest: str, ref: str, workspace: str, token: str) -> str:
    assert_persona_outside_workspace(dest, workspace)
    validate_ref(ref)
    if os.path.isdir(dest):
        shutil.rmtree(dest)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    for command in persona_command_plan(dest, ref):
        command_token = token if "fetch" in command else ""
        run_git(command, token=command_token)
    persona_path = os.path.join(dest, ".github", "agent-personas", "grok.md")
    assert_persona_outside_workspace(persona_path, workspace)
    if not os.path.isfile(persona_path):
        raise Die(
            f"ERROR: persona file not found after sparse checkout of {ref}. "
            "The persona stays on its own branch and is not part of main."
        )
    return persona_path


def load_persona_text(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read().strip()
    except OSError as exc:
        raise Die(f"ERROR: could not read the persona file: {exc}") from exc
    if not text:
        raise Die("ERROR: persona file is empty.")
    return text


def gh_json(args: list[str]) -> dict:
    completed = subprocess.run(
        ["gh", *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = redact_text((completed.stderr or completed.stdout or "").strip())
        raise Die(f"ERROR: gh {args[0]} {args[1] if len(args) > 1 else ''} failed: {detail[:500]}")
    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise Die(f"ERROR: gh {args[0]} did not return JSON.") from exc
    if not isinstance(data, dict):
        raise Die(f"ERROR: gh {args[0]} did not return an object.")
    return data


def fetch_pr(number: str) -> dict:
    clean_number(number)
    return gh_json(
        [
            "pr",
            "view",
            number,
            "--repo",
            CANONICAL_REPO,
            "--json",
            "title,body,headRefName,baseRefName,isDraft,isCrossRepository",
        ]
    )


def fetch_issue(number: str) -> dict:
    clean_number(number)
    return gh_json(
        [
            "issue",
            "view",
            number,
            "--repo",
            CANONICAL_REPO,
            "--json",
            "title,body,labels",
        ]
    )


def enrich_trigger(trigger: Trigger, mode: str, pr_fetcher=fetch_pr, issue_fetcher=fetch_issue) -> Trigger:
    updates: dict = {}
    if mode == "review-pr":
        number = trigger.pr_number or trigger.issue_number or trigger.input_pr_number or trigger.input_issue_number
        if number and not trigger.pr_head_ref:
            pr = pr_fetcher(number)
            updates.update(
                {
                    "pr_number": number,
                    "issue_number": trigger.issue_number or number,
                    "pr_title": trigger.pr_title or _string(pr.get("title")),
                    "pr_body": trigger.pr_body or _string(pr.get("body")),
                    "issue_title": trigger.issue_title or _string(pr.get("title")),
                    "issue_body": trigger.issue_body or _string(pr.get("body")),
                    "pr_head_ref": _string(pr.get("headRefName")),
                    "pr_base_ref": trigger.pr_base_ref or _string(pr.get("baseRefName")),
                }
            )
            pr_checkout_allowed(bool(pr.get("isCrossRepository")))
            if trigger.event_name == "pull_request" and pr.get("isDraft"):
                raise Skip("Draft pull request. Skipping.")
        if not (updates.get("pr_head_ref") or trigger.pr_head_ref):
            raise Die("ERROR: review-pr mode has no pull request head ref.")
    elif mode == "todo-issue" and trigger.event_name == "workflow_dispatch":
        issue = issue_fetcher(trigger.input_issue_number)
        labels = issue.get("labels") or []
        names = tuple(
            item.get("name")
            for item in labels
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        )
        updates.update(
            {
                "issue_number": trigger.input_issue_number,
                "issue_title": _string(issue.get("title")),
                "issue_body": _string(issue.get("body")),
                "issue_labels": names,
            }
        )
    elif (
        mode == "custom"
        and trigger.event_name == "workflow_dispatch"
        and trigger.input_issue_number
        and not trigger.issue_title
    ):
        issue = issue_fetcher(trigger.input_issue_number)
        labels = issue.get("labels") or []
        names = tuple(
            item.get("name")
            for item in labels
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        )
        updates.update(
            {
                "issue_number": trigger.input_issue_number,
                "issue_title": _string(issue.get("title")),
                "issue_body": _string(issue.get("body")),
                "issue_labels": names,
            }
        )
    if not updates:
        return trigger
    return dataclasses.replace(trigger, **updates)


def apply_worktree(mode: str, trigger: Trigger) -> None:
    root = workspace_root()
    head = trigger.pr_head_ref
    base = trigger.pr_base_ref
    starting = "main"
    if trigger.event_name == "workflow_dispatch":
        starting = (trigger.input_starting_ref or "main").strip()
    elif mode == "todo-issue":
        starting = "dev"
    hooks = os.path.join(root, ".githooks")
    plan = worktree_plan(mode, head, base, starting, hooks_path=hooks if os.path.isdir(hooks) else "")
    for command in plan:
        if command[:3] == ["git", "config", "core.hooksPath"] and not os.path.isdir(command[3]):
            continue
        run_git(command, cwd=root)
    completed = run_git(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root)
    if not detached_head_name_ok(completed.stdout):
        raise Die(f"ERROR: expected a detached HEAD, found {completed.stdout.strip()!r}.")


def gh_lines(args: list[str]) -> list[str]:
    completed = subprocess.run(
        ["gh", *args],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = redact_text((completed.stderr or completed.stdout or "").strip())
        raise Die(f"ERROR: gh api failed: {detail[:500]}")
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def list_feedback_ids(number: str, include_reviews: bool) -> set[str]:
    clean_number(number)
    ids: set[str] = set()
    comment_endpoint = f"repos/{CANONICAL_REPO}/issues/{number}/comments"
    for raw in gh_lines(["api", "--paginate", comment_endpoint, "--jq", ".[].id"]):
        ids.add(feedback_key("issue-comment", raw))
    if include_reviews:
        review_endpoint = f"repos/{CANONICAL_REPO}/pulls/{number}/reviews"
        inline_endpoint = f"repos/{CANONICAL_REPO}/pulls/{number}/comments"
        for raw in gh_lines(["api", "--paginate", review_endpoint, "--jq", ".[].id"]):
            ids.add(feedback_key("review", raw))
        for raw in gh_lines(["api", "--paginate", inline_endpoint, "--jq", ".[].id"]):
            ids.add(feedback_key("review-comment", raw))
    return ids


def feedback_number(trigger: Trigger, mode: str) -> tuple[str, bool]:
    destination = fallback_destination(trigger, mode)
    include_reviews = mode == "review-pr" or destination.kind == "review_thread" or bool(trigger.pr_number)
    return destination.number, include_reviews


def post_destination(destination: Destination | dict, text: str) -> None:
    if isinstance(destination, dict):
        destination = Destination(
            str(destination.get("kind") or "none"),
            str(destination.get("number") or ""),
            str(destination.get("comment_id") or ""),
        )
    if destination.kind == "none" or not destination.number:
        print("no issue or pull request number; skipped the fallback reply")
        return
    body = build_fallback_body(text, actions_run_url())
    if destination.kind == "review_thread":
        clean_number(destination.comment_id)
        payload_path = _write_temp(json.dumps({"body": body}, ensure_ascii=False))
        endpoint = (
            f"repos/{CANONICAL_REPO}/pulls/{destination.number}/comments/{destination.comment_id}/replies"
        )
        try:
            completed = subprocess.run(
                ["gh", "api", "--method", "POST", endpoint, "--input", payload_path],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        finally:
            os.unlink(payload_path)
        if completed.returncode != 0:
            detail = redact_text((completed.stderr or completed.stdout or "").strip())
            raise Die(f"ERROR: fallback review reply failed: {detail[:500]}")
        print(f"replied on review thread {destination.comment_id}")
        return
    body_path = _write_temp(body)
    try:
        completed = subprocess.run(
            [
                "gh",
                "issue",
                "comment",
                destination.number,
                "--repo",
                CANONICAL_REPO,
                "--body-file",
                body_path,
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    finally:
        os.unlink(body_path)
    if completed.returncode != 0:
        detail = redact_text((completed.stderr or completed.stdout or "").strip())
        raise Die(f"ERROR: fallback comment failed: {detail[:500]}")
    print(f"commented on #{destination.number}")


def _write_temp(text: str) -> str:
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, suffix=".txt")
    try:
        handle.write(text)
    finally:
        handle.close()
    return handle.name


def kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError as exc:
        raise Die(f"ERROR: could not stop the Cursor CLI process group: {exc}") from exc


def cli_env() -> dict[str, str]:
    child = os.environ.copy()
    child["GIT_TERMINAL_PROMPT"] = "0"
    child["GH_PROMPT_DISABLED"] = "1"
    return child


def invoke_cli(binary: str, model: str, prompt: str, timeout: int, popen_factory=subprocess.Popen, kill=kill_process_group) -> CliResult:
    argv = build_cli_argv(binary, model, prompt)
    proc = popen_factory(
        argv,
        cwd=workspace_root(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        env=cli_env(),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        code = proc.returncode if proc.returncode is not None else 1
        return CliResult(code == 0, False, code, stdout or "", stderr or "")
    except subprocess.TimeoutExpired:
        kill(proc.pid)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return CliResult(False, True, proc.returncode if proc.returncode is not None else -1, stdout or "", stderr or "")


def _targets_from_state(state: dict) -> list[ReactionTarget]:
    targets: list[ReactionTarget] = []
    for item in state.get("targets") or []:
        if isinstance(item, dict) and item.get("url"):
            targets.append(ReactionTarget(str(item.get("kind") or ""), str(item["url"])))
    return targets


def mark_reaction(state: dict, content: str, posted: bool) -> None:
    state["finished"] = True
    if posted:
        state["reaction_posted"] = content
    save_state(state)


def phase_gate() -> int:
    trigger = load_trigger()
    mode = route(trigger, permission_lookup_live)
    validate_request(trigger, mode)
    require_api_key()
    require_github_token()
    targets = reaction_targets(trigger)
    destination = fallback_destination(trigger, mode)
    state = {
        "accepted": True,
        "mode": mode,
        "targets": [{"kind": target.kind, "url": target.url} for target in targets],
        "destination": dataclasses.asdict(destination),
        "fallback_posted": False,
        "finished": False,
        "reaction_posted": "",
    }
    save_state(state)
    if post_reactions(targets, "eyes"):
        state["reaction_posted"] = "eyes"
        save_state(state)
    set_output("run", "true")
    print(f"mode={mode}")
    return 0


def _safe_list_feedback(number: str, include_reviews: bool) -> set[str] | None:
    if not number:
        return set()
    try:
        return list_feedback_ids(number, include_reviews)
    except Die as exc:
        print(f"WARNING: {redact_text(exc.message)} Continuing.")
        return None


def phase_run() -> int:
    state = load_state()
    if not state.get("accepted"):
        raise Die("ERROR: gate did not accept this run. Refusing to start the Cursor CLI.")
    trigger = load_trigger()
    mode = route(trigger, permission_lookup_live)
    if mode != state.get("mode"):
        raise Die(f"ERROR: routed mode {mode!r} does not match the gated mode {state.get('mode')!r}.")
    try:
        require_api_key()
        token = require_github_token()
        model = cursor_model()
        timeout = cli_timeout_seconds()
        ref = persona_ref_for(trigger)
        persona_path = checkout_persona(persona_dir(), ref, workspace_root(), token)
        persona = load_persona_text(persona_path)
        print(f"persona loaded from {ref}, {len(persona)} chars, outside the work tree")
        trigger = enrich_trigger(trigger, mode)
        apply_worktree(mode, trigger)
        number, include_reviews = feedback_number(trigger, mode)
        before = _safe_list_feedback(number, include_reviews)
        prompt = render_prompt(persona, trigger, mode)
        binary = resolve_cli()
        print(f"cursor cli={binary} model={model} timeout={timeout}s prompt_chars={len(prompt)}")
        result = invoke_cli(binary, model, prompt, timeout)
        print(redact_text(result.stdout))
        if result.stderr.strip():
            print(redact_text(result.stderr[:4000]), file=sys.stderr)
        after = _safe_list_feedback(number, include_reviews)
        if number and needs_fallback(before, after):
            post_destination(fallback_destination(trigger, mode), cli_reply_text(result))
        elif number and before is not None and after is not None and (after - before):
            print("Cursor CLI already published a comment or review; skipped the fallback reply")
        elif number:
            print("feedback snapshot was incomplete; skipped the fallback reply to avoid a duplicate")
        state["fallback_posted"] = True
        save_state(state)
        content = "rocket" if result.ok else "confused"
        posted = post_reactions(_targets_from_state(state), content)
        mark_reaction(state, content, posted)
        if result.timed_out:
            raise Die("ERROR: Cursor CLI timed out.")
        if not result.ok:
            raise Die(f"ERROR: Cursor CLI exited {result.returncode}.")
        return 0
    except Skip:
        raise
    except Die as exc:
        _fail_open(state, exc.message)
        raise
    except Exception as exc:
        _fail_open(state, f"{type(exc).__name__}: {exc}")
        raise


def _fail_open(state: dict, message: str) -> None:
    if not state.get("fallback_posted"):
        destination = state.get("destination") or {}
        if destination.get("kind") not in {None, "", "none"}:
            try:
                post_destination(destination, f"这次运行失败了。\n\n{redact_text(message)}")
                state["fallback_posted"] = True
                save_state(state)
            except Exception as exc:
                print(f"WARNING: failure reply failed: {redact_text(str(exc))}")
    if state.get("reaction_posted") != "confused":
        try:
            posted = post_reactions(_targets_from_state(state), "confused")
            mark_reaction(state, "confused", posted)
        except Exception as exc:
            print(f"WARNING: confused reaction failed: {redact_text(str(exc))}")


def phase_fail() -> int:
    state = load_state()
    if not state.get("accepted"):
        print("no accepted grok run; skip the confused reaction")
        return 0
    if state.get("finished") and state.get("reaction_posted") in {"rocket", "confused"}:
        print("run already recorded a terminal reaction")
        return 0
    if not state.get("fallback_posted"):
        destination = state.get("destination") or {}
        if destination.get("kind") not in {None, "", "none"}:
            try:
                post_destination(destination, "这次运行在调用 Cursor CLI 前后失败了。日志里有具体原因。")
                state["fallback_posted"] = True
                save_state(state)
            except Exception as exc:
                print(f"WARNING: failure reply failed: {redact_text(str(exc))}")
    try:
        posted = post_reactions(_targets_from_state(state), "confused")
        mark_reaction(state, "confused", posted)
    except Exception as exc:
        print(f"WARNING: confused reaction failed: {redact_text(str(exc))}")
    return 0


def main() -> int:
    phase = env("PHASE").strip() or "run"
    try:
        if phase == "gate":
            return phase_gate()
        if phase == "fail":
            return phase_fail()
        if phase == "run":
            return phase_run()
        print(f"ERROR: unsupported PHASE {phase!r}.", file=sys.stderr)
        return 1
    except Skip as exc:
        print(exc.message)
        set_output("run", "false")
        return 0
    except Die as exc:
        print(redact_text(exc.message), file=sys.stderr)
        return 1
    except Exception as exc:
        print(redact_text(f"ERROR: {type(exc).__name__}: {exc}"), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
