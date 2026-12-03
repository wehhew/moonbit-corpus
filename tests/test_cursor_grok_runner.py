#!/usr/bin/env python3
"""Unit tests for the grok娘 Cursor CLI runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".github" / "scripts"))

import cursor_grok_runner as grok  # noqa: E402


def _cases(word: str) -> list[str]:
    found = []
    for mask in range(1 << len(word)):
        found.append("".join(word[index].upper() if mask & (1 << index) else word[index] for index in range(len(word))))
    return found


class Env:
    def __init__(self, **kwargs: str | None):
        self.kwargs = kwargs
        self.previous: dict[str, str | None] = {}

    def __enter__(self) -> "Env":
        for key, value in self.kwargs.items():
            self.previous[key] = os.environ.get(key)
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _no_lookup(actor: str) -> bool:
    raise AssertionError(f"permission lookup should not run for {actor}")


def _pull(**kwargs) -> grok.Trigger:
    fields = dict(
        event_name="pull_request",
        action="opened",
        sender_type="User",
        actor="wehhew",
        repo=grok.CANONICAL_REPO,
        pr_number="12",
        pr_title="Add a parser",
        pr_body="body",
        pr_head_ref="feat/parser",
        pr_base_ref="dev",
        pr_head_repo=grok.CANONICAL_REPO,
        pr_fork=False,
        pr_draft=False,
        pr_author_association="OWNER",
        pr_author_type="User",
        issue_number="12",
        issue_title="Add a parser",
        issue_body="body",
    )
    fields.update(kwargs)
    return grok.Trigger(**fields)


def _issue(**kwargs) -> grok.Trigger:
    fields = dict(
        event_name="issues",
        action="opened",
        sender_type="User",
        actor="wehhew",
        repo=grok.CANONICAL_REPO,
        issue_number="16",
        issue_title="Build the gate",
        issue_body="acceptance",
        issue_labels=("todo",),
        issue_author_association="OWNER",
    )
    fields.update(kwargs)
    return grok.Trigger(**fields)


def _comment(**kwargs) -> grok.Trigger:
    fields = dict(
        event_name="issue_comment",
        action="created",
        sender_type="User",
        actor="wehhew",
        repo=grok.CANONICAL_REPO,
        issue_number="16",
        issue_title="Question",
        issue_body="body",
        issue_labels=(),
        issue_author_association="OWNER",
        issue_is_pr=False,
        comment_id="99",
        comment_body="/grok 看一下",
        comment_association="OWNER",
        comment_user_type="User",
    )
    fields.update(kwargs)
    return grok.Trigger(**fields)


def _review_comment(**kwargs) -> grok.Trigger:
    fields = dict(
        event_name="pull_request_review_comment",
        action="created",
        sender_type="User",
        actor="wehhew",
        repo=grok.CANONICAL_REPO,
        pr_number="12",
        issue_number="12",
        pr_title="Add a parser",
        pr_body="body",
        pr_head_ref="feat/parser",
        pr_base_ref="dev",
        pr_head_repo=grok.CANONICAL_REPO,
        pr_fork=False,
        pr_draft=False,
        pr_author_association="OWNER",
        pr_author_type="User",
        comment_id="55",
        comment_body="/grok娘 这行什么意思",
        comment_association="MEMBER",
        comment_user_type="User",
        comment_path="src/mbcorpus/cli.py",
        comment_line="10",
        comment_diff="@@ -1 +1 @@",
    )
    fields.update(kwargs)
    return grok.Trigger(**fields)


class TriggerTests(unittest.TestCase):
    def test_matches_grok_commands_in_any_ascii_case(self) -> None:
        for casing in _cases("grok"):
            self.assertTrue(grok.has_trigger(f"请 /{casing} 看一下"))
            self.assertTrue(grok.has_trigger(f"/{casing}娘"))
            self.assertTrue(grok.has_trigger(f"/{casing}娘你好"))

    def test_ignores_removed_mentions_and_lookalikes(self) -> None:
        for body in (
            "@grok",
            "@GROK",
            "@Grok",
            "cc @grok",
            "@cursor",
            "@CURSOR",
            "@Cursor",
            "please @cursor",
            "grok",
            "/cursor",
            "/grokking",
            "https://example.com/grok",
            "https://github.com/grok",
            "",
            None,
        ):
            self.assertFalse(grok.has_trigger(body), body)

    def test_real_command_still_matches_when_removed_mentions_are_present(self) -> None:
        self.assertTrue(grok.has_trigger("不要理 @grok 和 @cursor，请 /grok 处理"))
        self.assertTrue(grok.has_trigger("(/GROK娘)"))


class RouteTests(unittest.TestCase):
    def test_pull_request_from_maintainer_is_review(self) -> None:
        for association in ("OWNER", "MEMBER", "COLLABORATOR"):
            self.assertEqual(grok.route(_pull(pr_author_association=association), _no_lookup), "review-pr")

    def test_pull_request_skips_draft_and_refuses_untrusted_sources(self) -> None:
        with self.assertRaises(grok.Skip):
            grok.route(_pull(pr_draft=True), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(pr_fork=True), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(pr_head_repo="someone/fork"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(pr_head_repo=""), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(sender_type="Bot"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(pr_author_type="Bot"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(pr_author_association="CONTRIBUTOR"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_pull(repo="someone/else"), _no_lookup)

    def test_opened_issue_routes_on_work_labels_only(self) -> None:
        self.assertEqual(grok.route(_issue(), _no_lookup), "todo-issue")
        self.assertEqual(grok.route(_issue(issue_labels=("TODO",)), _no_lookup), "todo-issue")
        self.assertEqual(grok.route(_issue(issue_labels=("Agent:Grok",)), _no_lookup), "todo-issue")
        with self.assertRaises(grok.Skip):
            grok.route(_issue(issue_labels=("bug",)), _no_lookup)
        with self.assertRaises(grok.Skip):
            grok.route(_issue(issue_labels=("todos",)), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_issue(issue_author_association="CONTRIBUTOR"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_issue(sender_type="Bot"), _no_lookup)

    def test_labeled_issue_uses_collaborator_permission(self) -> None:
        seen: list[str] = []

        def allow(actor: str) -> bool:
            seen.append(actor)
            return True

        def deny(actor: str) -> bool:
            seen.append(actor)
            return False

        labeled = _issue(action="labeled", label_name="todo", actor="wehhew")
        self.assertEqual(grok.route(labeled, _no_lookup), "todo-issue")
        labeled_member = _issue(action="labeled", label_name="ToDo", actor="teammate")
        self.assertEqual(grok.route(labeled_member, allow), "todo-issue")
        self.assertEqual(seen, ["teammate"])
        with self.assertRaises(grok.Die):
            grok.route(_issue(action="labeled", label_name="agent:grok", actor="stranger"), deny)
        with self.assertRaises(grok.Skip):
            grok.route(_issue(action="labeled", label_name="bug", actor="wehhew"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_issue(action="labeled", label_name="todo", sender_type="Bot"), _no_lookup)

    def test_issue_comment_routes_by_trigger_and_context(self) -> None:
        self.assertEqual(grok.route(_comment(), _no_lookup), "custom")
        self.assertEqual(
            grok.route(_comment(comment_body="/GROK娘", issue_labels=("todo",)), _no_lookup),
            "todo-issue",
        )
        self.assertEqual(grok.route(_comment(issue_is_pr=True, pr_number="12"), _no_lookup), "review-pr")
        for body in ("@grok", "@cursor", "@GROK please", "hello @Cursor"):
            with self.assertRaises(grok.Skip):
                grok.route(_comment(comment_body=body), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_comment(comment_user_type="Bot"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_comment(sender_type="Bot"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_comment(comment_association="CONTRIBUTOR"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_comment(comment_association="NONE"), _no_lookup)

    def test_review_comment_routes_to_review_pr(self) -> None:
        self.assertEqual(grok.route(_review_comment(), _no_lookup), "review-pr")
        self.assertEqual(grok.route(_review_comment(comment_body="/Grok娘"), _no_lookup), "review-pr")
        with self.assertRaises(grok.Skip):
            grok.route(_review_comment(comment_body="@grok"), _no_lookup)
        with self.assertRaises(grok.Skip):
            grok.route(_review_comment(comment_body="@cursor"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_review_comment(pr_fork=True), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_review_comment(pr_head_repo="other/repo"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_review_comment(comment_association="CONTRIBUTOR"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(_review_comment(comment_user_type="Bot"), _no_lookup)

    def test_workflow_dispatch_modes(self) -> None:
        self.assertEqual(
            grok.route(grok.Trigger(event_name="workflow_dispatch", input_mode="custom"), _no_lookup),
            "custom",
        )
        self.assertEqual(
            grok.route(grok.Trigger(event_name="workflow_dispatch"), _no_lookup),
            "custom",
        )
        self.assertEqual(
            grok.route(
                grok.Trigger(event_name="workflow_dispatch", input_mode="review-pr", input_pr_number="4"),
                _no_lookup,
            ),
            "review-pr",
        )
        self.assertEqual(
            grok.route(
                grok.Trigger(event_name="workflow_dispatch", input_mode="review-pr", input_issue_number="4"),
                _no_lookup,
            ),
            "review-pr",
        )
        self.assertEqual(
            grok.route(
                grok.Trigger(event_name="workflow_dispatch", input_mode="todo-issue", input_issue_number="16"),
                _no_lookup,
            ),
            "todo-issue",
        )
        with self.assertRaises(grok.Die):
            grok.route(grok.Trigger(event_name="workflow_dispatch", input_mode="todo-issue"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(grok.Trigger(event_name="workflow_dispatch", input_mode="review-pr"), _no_lookup)
        with self.assertRaises(grok.Die):
            grok.route(grok.Trigger(event_name="workflow_dispatch", input_mode="ship-it"), _no_lookup)


class PermissionTests(unittest.TestCase):
    def test_association_allow_list(self) -> None:
        for value in ("OWNER", "MEMBER", "COLLABORATOR"):
            self.assertTrue(grok.association_allowed(value))
        for value in ("", "CONTRIBUTOR", "NONE", "MANNEQUIN"):
            self.assertFalse(grok.association_allowed(value))

    def test_collaborator_payload(self) -> None:
        self.assertTrue(grok.collaborator_permission_allowed({"permission": "admin", "role_name": "admin"}))
        self.assertTrue(grok.collaborator_permission_allowed({"permission": "write", "role_name": "write"}))
        self.assertTrue(grok.collaborator_permission_allowed({"permission": "read", "role_name": "read"}))
        self.assertTrue(grok.collaborator_permission_allowed({"permission": "", "role_name": "triage"}))
        self.assertFalse(grok.collaborator_permission_allowed({"permission": "none", "role_name": "read"}))
        self.assertFalse(grok.collaborator_permission_allowed({"permission": "read", "role_name": "none"}))
        self.assertFalse(grok.collaborator_permission_allowed({}))

    def test_permission_response_and_endpoint(self) -> None:
        self.assertFalse(grok.permission_from_response(404, b""))
        self.assertTrue(
            grok.permission_from_response(200, json.dumps({"permission": "write", "role_name": "write"}).encode())
        )
        with self.assertRaises(grok.Die):
            grok.permission_from_response(500, b"nope")
        with self.assertRaises(grok.Die):
            grok.permission_from_response(200, b"not-json")
        self.assertEqual(
            grok.permission_endpoint("octocat"),
            "https://api.github.com/repos/wehhew/moonbit-corpus/collaborators/octocat/permission",
        )
        with self.assertRaises(grok.Die):
            grok.permission_endpoint("owner;rm")
        with self.assertRaises(grok.Die):
            grok.permission_endpoint("")


class ReactionAndFallbackTests(unittest.TestCase):
    def test_reaction_targets_follow_the_trigger(self) -> None:
        comment = grok.reaction_targets(_comment(comment_id="99"))
        self.assertEqual(comment[0].kind, "issue_comment")
        self.assertTrue(comment[0].url.endswith("/issues/comments/99/reactions"))

        review = grok.reaction_targets(_review_comment(comment_id="55"))
        self.assertEqual(review[0].kind, "review_comment")
        self.assertTrue(review[0].url.endswith("/pulls/comments/55/reactions"))

        issue = grok.reaction_targets(_issue(issue_number="16"))
        self.assertEqual(issue[0].url, "https://api.github.com/repos/wehhew/moonbit-corpus/issues/16/reactions")

        pull = grok.reaction_targets(_pull(pr_number="12"))
        self.assertEqual(pull[0].url, "https://api.github.com/repos/wehhew/moonbit-corpus/issues/12/reactions")

        dispatched = grok.reaction_targets(
            grok.Trigger(event_name="workflow_dispatch", input_issue_number="16", input_pr_number="16")
        )
        self.assertEqual(len(dispatched), 1)
        self.assertTrue(dispatched[0].url.endswith("/issues/16/reactions"))

        both = grok.reaction_targets(
            grok.Trigger(event_name="workflow_dispatch", input_issue_number="16", input_pr_number="18")
        )
        self.assertEqual([item.url.rsplit("/", 2)[-2] for item in both], ["16", "18"])
        self.assertEqual(
            grok.reaction_targets(grok.Trigger(event_name="workflow_dispatch")),
            [],
        )

    def test_github_reaction_url_must_stay_on_this_repo(self) -> None:
        grok.assert_github_api_url(
            "https://api.github.com/repos/wehhew/moonbit-corpus/issues/16/reactions"
        )
        for url in (
            "https://evil.example/repos/wehhew/moonbit-corpus/issues/16/reactions",
            "http://api.github.com/repos/wehhew/moonbit-corpus/issues/16/reactions",
            "https://api.github.com/repos/other/repo/issues/16/reactions",
            "https://api.github.com/repos/wehhew/moonbit-corpus/issues/16/reactions?x=1",
        ):
            with self.assertRaises(grok.Die):
                grok.assert_github_api_url(url)

    def test_fallback_destination_prefers_the_inline_thread(self) -> None:
        review = grok.fallback_destination(_review_comment(), "review-pr")
        self.assertEqual(review, grok.Destination("review_thread", "12", "55"))
        comment = grok.fallback_destination(_comment(issue_is_pr=True, pr_number="12"), "review-pr")
        self.assertEqual(comment, grok.Destination("issue_comment", "12", ""))
        issue = grok.fallback_destination(_issue(), "todo-issue")
        self.assertEqual(issue, grok.Destination("issue_comment", "16", ""))
        self.assertEqual(
            grok.fallback_destination(grok.Trigger(event_name="workflow_dispatch"), "custom").kind,
            "none",
        )

    def test_fallback_is_needed_only_when_nothing_new_was_published(self) -> None:
        before = {grok.feedback_key("issue-comment", "1")}
        self.assertTrue(grok.needs_fallback(before, set(before)))
        self.assertFalse(grok.needs_fallback(before, before | {grok.feedback_key("issue-comment", "2")}))
        self.assertFalse(grok.needs_fallback(before, before | {grok.feedback_key("review", "9")}))
        self.assertFalse(grok.needs_fallback(before, before | {grok.feedback_key("review-comment", "3")}))
        self.assertFalse(grok.needs_fallback(before, None))
        self.assertTrue(grok.needs_fallback(None, set()))
        self.assertFalse(grok.needs_fallback(None, before))
        self.assertNotEqual(grok.feedback_key("review", "1"), grok.feedback_key("issue-comment", "1"))


class RedactionAndReplyTests(unittest.TestCase):
    def test_redacts_cursor_and_github_tokens(self) -> None:
        cursor = "cursor/test+key_0123456789"
        github = "ghp_test_token_0123456789"
        other = "github_pat_test_token_999"
        quoted = urllib_quote(cursor)
        self.assertNotEqual(quoted, cursor)
        text = f"see {cursor} and {github} and again {cursor} plus {quoted}"
        redacted = grok.redact_text(text, [cursor, github, other, "", "short"])
        self.assertNotIn(cursor, redacted)
        self.assertNotIn(github, redacted)
        self.assertNotIn(quoted, redacted)
        self.assertNotIn(other, text)
        self.assertEqual(redacted.count("[REDACTED]"), 4)
        self.assertEqual(grok.redact_text("hello", ["short", ""]), "hello")
        self.assertEqual(grok.redact_text(None, [cursor]), "")
        token = "ghs_test_token_0123456789"
        header = grok.github_basic_header(token)
        redacted_header = grok.redact_text(f"auth {header} user x-access-token:{token}", [token])
        self.assertNotIn(token, redacted_header)
        self.assertNotIn(header.split()[-1], redacted_header)

    def test_fallback_body_has_footer_and_hides_secrets(self) -> None:
        secret = "cursor_test_key_0123456789"
        body = grok.build_fallback_body(
            f"结论：已连通。\n\x1b[31m{secret}\x1b[0m",
            "https://github.com/wehhew/moonbit-corpus/actions/runs/42",
            [secret],
        )
        self.assertNotIn(secret, body)
        self.assertNotIn("\x1b", body)
        self.assertIn("[REDACTED]", body)
        self.assertIn("grok娘 · 运行日志：https://github.com/wehhew/moonbit-corpus/actions/runs/42", body)
        self.assertTrue(body.endswith("\n"))

        huge = grok.build_fallback_body("x" * 80000, "https://github.com/wehhew/moonbit-corpus/actions", [])
        self.assertLessEqual(len(huge), 60000)
        self.assertIn("已截断", huge)
        self.assertIn("grok娘", huge)

        empty = grok.build_fallback_body("  ", "https://github.com/wehhew/moonbit-corpus/actions", [])
        self.assertIn("这次运行没有留下文本输出。", empty)

    def test_cli_reply_text_covers_success_failure_and_timeout(self) -> None:
        success = grok.cli_reply_text(grok.CliResult(True, False, 0, "结论：通过。\n", ""))
        self.assertEqual(success, "结论：通过。")
        failed = grok.cli_reply_text(grok.CliResult(False, False, 2, "", "boom"))
        self.assertIn("exit 2", failed)
        self.assertIn("boom", failed)
        timed = grok.cli_reply_text(grok.CliResult(False, True, -1, "写到一半", "log"))
        self.assertIn("超时", timed)
        self.assertIn("写到一半", timed)
        self.assertNotIn("log", timed)

    def test_run_url_rejects_untrusted_ids(self) -> None:
        self.assertEqual(
            grok.actions_run_url("42"),
            "https://github.com/wehhew/moonbit-corpus/actions/runs/42",
        )
        self.assertEqual(
            grok.actions_run_url("abc"),
            "https://github.com/wehhew/moonbit-corpus/actions",
        )


class CommandPlanTests(unittest.TestCase):
    def test_cli_argv_matches_the_headless_contract(self) -> None:
        argv = grok.build_cli_argv("/home/runner/.local/bin/agent", "auto", "请只读回复")
        self.assertEqual(
            argv,
            [
                "/home/runner/.local/bin/agent",
                "-p",
                "--force",
                "--trust",
                "--output-format",
                "text",
                "--model",
                "auto",
                "请只读回复",
            ],
        )
        self.assertEqual(grok.build_cli_argv("agent", "auto", "--not-a-flag")[-1], "--not-a-flag")

    def test_resolve_cli_prefers_agent(self) -> None:
        self.assertEqual(grok.resolve_cli(lambda name: "/bin/agent" if name == "agent" else None), "/bin/agent")
        self.assertEqual(
            grok.resolve_cli(lambda name: "/bin/cursor-agent" if name == "cursor-agent" else ""),
            "/bin/cursor-agent",
        )
        with self.assertRaises(grok.Die):
            grok.resolve_cli(lambda name: None)

    def test_model_and_timeout_validation(self) -> None:
        with Env(CURSOR_MODEL=None, CLI_TIMEOUT_SECONDS=None):
            self.assertEqual(grok.cursor_model(), "auto")
            self.assertEqual(grok.cli_timeout_seconds(), 900)
        with Env(CURSOR_MODEL="composer-2.5", CLI_TIMEOUT_SECONDS="900"):
            self.assertEqual(grok.cursor_model(), "composer-2.5")
            self.assertEqual(grok.cli_timeout_seconds(), 900)
        for value in ("-auto", "auto\nrm", "auto;rm", "has space"):
            with Env(CURSOR_MODEL=value):
                with self.assertRaises(grok.Die):
                    grok.cursor_model()
        for value in ("0", "abc", "99999"):
            with Env(CLI_TIMEOUT_SECONDS=value):
                with self.assertRaises(grok.Die):
                    grok.cli_timeout_seconds()

    def test_timeout_kills_the_process_group_and_keeps_partial_output(self) -> None:
        killed: list[int] = []

        class Factory:
            def __init__(self) -> None:
                self.argv: list[str] = []
                self.kwargs: dict = {}

            def __call__(self, argv, **kwargs):
                self.argv = argv
                self.kwargs = kwargs

                class Proc:
                    pid = 4242
                    returncode = -9
                    calls = 0

                    def communicate(self, timeout=None):
                        self.calls += 1
                        if self.calls == 1:
                            raise subprocess.TimeoutExpired(argv, timeout or 1)
                        return ("partial", "err")

                return Proc()

        factory = Factory()
        result = grok.invoke_cli("agent", "auto", "prompt", 900, popen_factory=factory, kill=killed.append)
        self.assertTrue(result.timed_out)
        self.assertEqual(result.stdout, "partial")
        self.assertEqual(killed, [4242])
        self.assertFalse(factory.kwargs.get("shell", False))
        self.assertEqual(factory.argv, grok.build_cli_argv("agent", "auto", "prompt"))

    def test_worktree_plan_checks_out_detached_and_never_pushes(self) -> None:
        review = grok.worktree_plan("review-pr", "feat/parser", "dev", "main")
        self.assertIn(["git", "config", "user.name", grok.GIT_USER_NAME], review)
        self.assertIn(["git", "config", "user.email", grok.GIT_USER_EMAIL], review)
        self.assertIn(["git", "config", "core.hooksPath", ".githooks"], review)
        self.assertIn(["git", "fetch", "origin", "--", "dev"], review)
        self.assertIn(["git", "fetch", "origin", "--", "feat/parser"], review)
        self.assertIn(["git", "checkout", "--detach", "FETCH_HEAD"], review)
        todo = grok.worktree_plan("todo-issue", "", "", "main")
        self.assertIn(["git", "fetch", "origin", "--", "dev"], todo)
        self.assertIn(["git", "checkout", "--detach", "FETCH_HEAD"], todo)
        self.assertNotIn(["git", "checkout", "dev"], todo)
        self.assertNotIn(["git", "checkout", "main"], todo)
        custom = grok.worktree_plan("custom", "", "", "main")
        self.assertIn(["git", "fetch", "origin", "--", "main"], custom)
        for plan in (review, todo, custom):
            self.assertTrue(all(command[0] == "git" for command in plan))
            self.assertTrue(all("push" not in command for command in plan))
        with self.assertRaises(grok.Die):
            grok.worktree_plan("review-pr", "", "dev", "main")
        with self.assertRaises(grok.Die):
            grok.assert_safe_git_args(["git", "push", "origin", "main"])
        with self.assertRaises(grok.Die):
            grok.assert_safe_git_args(["git", "push", "origin", "dev"])
        self.assertTrue(grok.detached_head_name_ok("HEAD\n"))
        self.assertFalse(grok.detached_head_name_ok("main"))
        self.assertFalse(grok.detached_head_name_ok("dev"))

    def test_persona_checkout_stays_outside_the_work_tree(self) -> None:
        with self.assertRaises(grok.Die):
            grok.assert_persona_outside_workspace("/work/repo/persona", "/work/repo")
        with self.assertRaises(grok.Die):
            grok.assert_persona_outside_workspace("/work", "/work/repo")
        with self.assertRaises(grok.Die):
            grok.assert_persona_outside_workspace("/", "/work/repo")
        grok.assert_persona_outside_workspace("/tmp/persona-branch", "/work/repo")
        plan = grok.persona_command_plan("/tmp/persona-branch", "agent-persona/grok")
        flat = " ".join(" ".join(command) for command in plan)
        self.assertNotIn("x-access-token", flat)
        self.assertNotIn("CURSOR_API_KEY", flat)
        self.assertIn("https://github.com/wehhew/moonbit-corpus.git", flat)
        self.assertIn(grok.PERSONA_SPARSE_PATTERN, flat)
        self.assertFalse((ROOT / ".github" / "agent-personas" / "grok.md").exists())
        with self.assertRaises(grok.Die):
            grok.persona_command_plan("/tmp/persona-branch", "agent-persona/grok;touch /tmp/x")
        with self.assertRaises(grok.Die):
            grok.validate_ref("../dev")
        with self.assertRaises(grok.Die):
            grok.validate_ref("-dev")
        self.assertEqual(grok.validate_ref("agent-persona/grok"), "agent-persona/grok")
        token = "ghs_test_token_0123456789"
        auth = grok.git_auth_env({}, token)
        self.assertEqual(auth["GIT_CONFIG_KEY_0"], "http.https://github.com/.extraheader")
        self.assertNotIn(token, auth["GIT_CONFIG_VALUE_0"])
        import base64

        decoded = base64.b64decode(auth["GIT_CONFIG_VALUE_0"].split()[-1]).decode()
        self.assertEqual(decoded, f"x-access-token:{token}")
        self.assertTrue(all(token not in arg for command in plan for arg in command))

    def test_numbers_reject_injection(self) -> None:
        self.assertEqual(grok.clean_number(16), "16")
        self.assertEqual(grok.clean_number(" 16 "), "16")
        self.assertEqual(grok.clean_number(""), "")
        self.assertEqual(grok.clean_number(None), "")
        for value in ("0", "01", "-1", "16;rm", "abc"):
            with self.assertRaises(grok.Die):
                grok.clean_number(value)


class PromptTests(unittest.TestCase):
    def test_prompts_keep_the_mode_boundaries(self) -> None:
        persona = "PERSONA\n不要把人设合进 main。"
        todo = grok.render_prompt(persona, _issue(), "todo-issue")
        self.assertIn("origin/dev", todo)
        self.assertIn("--base dev", todo)
        self.assertIn("不要创建、提交或合并 `.github/agent-personas/grok.md`", todo)
        self.assertIn("push main 或 dev", todo)
        self.assertNotIn("/tmp/", todo)

        review = grok.render_prompt(persona, _pull(), "review-pr")
        self.assertIn("squash merge", review)
        self.assertIn("不要往该 PR 的 head 分支推新提交", review)
        self.assertIn("feat/parser", review)

        asked = grok.render_prompt(persona, _comment(issue_is_pr=True, pr_number="12", pr_head_ref="feat/parser"), "review-pr")
        self.assertIn("只有评论明确要求审核并合入", asked)
        self.assertIn("/grok 看一下", asked)

        inline = grok.render_prompt(persona, _review_comment(), "review-pr")
        self.assertIn("src/mbcorpus/cli.py", inline)
        self.assertIn("优先回复这条行内评论所在的 thread", inline)

        with Env(GITHUB_RUN_ID="42"):
            custom = grok.render_prompt(
                persona,
                grok.Trigger(event_name="workflow_dispatch", input_mode="custom"),
                "custom",
            )
        self.assertIn(grok.CONNECTIVITY_PROMPT, custom)
        self.assertIn("/actions/runs/42", custom)
        explicit = grok.render_prompt(
            persona,
            grok.Trigger(event_name="workflow_dispatch", input_mode="custom", input_prompt="只解释目录"),
            "custom",
        )
        self.assertIn("只解释目录", explicit)
        self.assertNotIn(grok.CONNECTIVITY_PROMPT, explicit)


class PayloadTests(unittest.TestCase):
    def test_payloads_parse_without_putting_text_on_a_shell(self) -> None:
        pull = grok.trigger_from_payload(
            "pull_request",
            {
                "action": "ready_for_review",
                "sender": {"type": "User", "login": "wehhew"},
                "pull_request": {
                    "number": 12,
                    "title": "Title /grok",
                    "body": "Body @cursor",
                    "draft": False,
                    "author_association": "OWNER",
                    "user": {"type": "User"},
                    "head": {"ref": "feat/parser", "repo": {"full_name": grok.CANONICAL_REPO, "fork": False}},
                    "base": {"ref": "dev"},
                },
            },
            actor="wehhew",
            repo=grok.CANONICAL_REPO,
        )
        self.assertEqual(grok.route(pull, _no_lookup), "review-pr")
        self.assertEqual(pull.pr_head_ref, "feat/parser")
        self.assertFalse(grok.has_trigger(pull.pr_body))

        comment = grok.trigger_from_payload(
            "issue_comment",
            {
                "action": "created",
                "sender": {"type": "User"},
                "issue": {
                    "number": 16,
                    "title": "T",
                    "body": "B",
                    "author_association": "OWNER",
                    "labels": [{"name": "TODO"}],
                },
                "comment": {
                    "id": 99,
                    "body": "请 /grok娘 实现",
                    "author_association": "COLLABORATOR",
                    "user": {"type": "User"},
                },
            },
            actor="wehhew",
            repo=grok.CANONICAL_REPO,
        )
        self.assertEqual(grok.route(comment, _no_lookup), "todo-issue")

        review = grok.trigger_from_payload(
            "pull_request_review_comment",
            {
                "action": "created",
                "sender": {"type": "User"},
                "comment": {
                    "id": 55,
                    "body": "/grok",
                    "author_association": "OWNER",
                    "user": {"type": "User"},
                    "path": "README.md",
                    "line": None,
                    "original_line": 3,
                    "diff_hunk": "@@",
                },
                "pull_request": {
                    "number": 8,
                    "title": "T",
                    "body": "B",
                    "draft": False,
                    "author_association": "OWNER",
                    "user": {"type": "User"},
                    "head": {"ref": "feat/docs", "repo": {"full_name": grok.CANONICAL_REPO, "fork": False}},
                    "base": {"ref": "dev"},
                },
            },
            actor="wehhew",
            repo=grok.CANONICAL_REPO,
        )
        self.assertEqual(review.comment_line, "3")
        self.assertEqual(grok.route(review, _no_lookup), "review-pr")
        self.assertEqual(grok.fallback_destination(review, "review-pr").kind, "review_thread")

        dispatched = grok.trigger_from_payload(
            "workflow_dispatch",
            {
                "inputs": {
                    "mode": "todo-issue",
                    "issue_number": "16",
                    "pr_number": "",
                    "prompt": "",
                    "starting_ref": "main",
                    "persona_ref": "agent-persona/grok",
                },
                "sender": {"type": "User", "login": "wehhew"},
            },
            actor="wehhew",
            repo=grok.CANONICAL_REPO,
        )
        self.assertEqual(grok.route(dispatched, _no_lookup), "todo-issue")
        self.assertEqual(grok.persona_ref_for(dispatched), "agent-persona/grok")

    def test_bad_dispatch_numbers_die_before_a_shell_would_see_them(self) -> None:
        with self.assertRaises(grok.Die):
            grok.trigger_from_payload(
                "workflow_dispatch",
                {"inputs": {"issue_number": "16;rm", "mode": "todo-issue"}},
                actor="wehhew",
                repo=grok.CANONICAL_REPO,
            )


class WorkflowContractTests(unittest.TestCase):
    def test_workflow_uses_the_cli_and_not_the_cloud_agents_api(self) -> None:
        path = ROOT / ".github" / "workflows" / "cursor-agent-grok.yml"
        text = path.read_text(encoding="utf-8")
        self.assertIn("curl https://cursor.com/install -fsS | bash", text)
        self.assertIn('echo "$HOME/.local/bin" >> "$GITHUB_PATH"', text)
        self.assertIn('echo "$HOME/.cursor/bin" >> "$GITHUB_PATH"', text)
        self.assertIn("agent --version", text)
        self.assertIn("cursor-agent --version", text)
        self.assertIn("CURSOR_API_KEY: ${{ secrets.CURSOR_API_KEY }}", text)
        self.assertIn("CURSOR_MODEL: ${{ vars.CURSOR_MODEL || 'auto' }}", text)
        self.assertIn("GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}", text)
        self.assertIn("GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}", text)
        self.assertIn("contents: write", text)
        self.assertIn("issues: write", text)
        self.assertIn("pull-requests: write", text)
        self.assertIn("checks: read", text)
        self.assertIn("actions: read", text)
        self.assertIn("timeout-minutes: 20", text)
        self.assertIn('CLI_TIMEOUT_SECONDS: "900"', text)
        self.assertIn("cancel-in-progress: false", text)
        self.assertIn("pull_request_review_comment:", text)
        self.assertIn("runner.temp", text)
        self.assertIn(".github/agent-personas/grok.md", text)
        self.assertIn("/grok娘", text)
        self.assertNotIn("https://api.cursor.com", text)
        self.assertNotIn("@grok", text)
        self.assertNotIn("@cursor", text)
        self.assertNotIn(".persona-branch", text)
        for casing in _cases("grok"):
            self.assertIn(f"'/{casing}'", text)
        for casing in _cases("todo"):
            self.assertIn(f"'{casing}'", text)
        import yaml

        document = yaml.safe_load(text)
        self.assertIn("on", document)
        self.assertEqual(
            document["on"]["pull_request"]["types"],
            ["opened", "synchronize", "reopened", "ready_for_review"],
        )
        self.assertEqual(document["on"]["issues"]["types"], ["opened", "labeled"])
        self.assertEqual(document["on"]["issue_comment"]["types"], ["created"])
        self.assertEqual(document["on"]["pull_request_review_comment"]["types"], ["created"])
        self.assertEqual(
            set(document["on"]["workflow_dispatch"]["inputs"]),
            {"mode", "issue_number", "pr_number", "prompt", "starting_ref", "persona_ref"},
        )
        self.assertEqual(document["permissions"]["contents"], "write")
        self.assertEqual(document["permissions"]["issues"], "write")
        self.assertEqual(document["permissions"]["pull-requests"], "write")
        self.assertEqual(document["permissions"]["checks"], "read")
        self.assertEqual(document["permissions"]["actions"], "read")
        self.assertIs(document["concurrency"]["cancel-in-progress"], False)
        job = document["jobs"]["grok"]
        self.assertEqual(job["timeout-minutes"], 20)
        joined = "\n".join(step.get("run", "") for step in job["steps"] if isinstance(step, dict))
        self.assertIn("python3 .github/scripts/cursor_grok_runner.py", joined)
        self.assertIn('git config user.name "github-actions[bot]"', joined)
        self.assertIn('git config user.email "41898282+github-actions[bot]@users.noreply.github.com"', joined)

    def test_fail_phase_does_nothing_without_an_accepted_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with Env(PHASE="fail", GROK_STATE_PATH=os.path.join(tmp, "missing.json")):
                self.assertEqual(grok.phase_fail(), 0)
                self.assertEqual(grok.main(), 0)


def urllib_quote(value: str) -> str:
    import urllib.parse

    return urllib.parse.quote(value, safe="")


if __name__ == "__main__":
    unittest.main()
