"""End-to-end Stage 1 (Wave 2-B) tests: GitHub URL normalization/dedup, shallow-clone guard,
`moonbit-docs` `2024-07-04` dual git blame/log copyright gate, MyST `{literalinclude}` expansion,
and MoonBit 1.0 fence validation.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mbcorpus.ingest.docs_builder import (
    PROSE_CC_BY_SA_CUTOFF_EPOCH,
    audit_doc_file_copyright,
    build_moonbit_docs_corpus,
    expand_myst_directives,
    extract_apache2_code_examples,
    validate_doc_code_fences,
)
from mbcorpus.ingest.github_repos import (
    clone_or_update_repo,
    deduplicate_official_repos,
    get_head_sha,
    load_official_repo_specs,
    normalize_github_url,
    verify_not_shallow,
)
from mbcorpus.io_utils import write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool
from mbcorpus.toolchain.win_job import run_bounded_subprocess

PRE_CUTOFF_DATE = "2024-05-10T00:00:00Z"
POST_CUTOFF_DATE = "2025-02-01T00:00:00Z"


@pytest.fixture(scope="session")
def bridge() -> MbtCoreBridge:
    local_root = Path(__file__).resolve().parents[1]
    shared_root = Path(r"F:\继续预训练强化学习")
    if (local_root / "mbt_core" / ".mooncakes").exists():
        root = local_root
    elif (shared_root / "mbt_core").exists():
        root = shared_root
    else:
        root = local_root
    b = MbtCoreBridge(repo_root=root)
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def sandbox_pool(tmp_path_factory: pytest.TempPathFactory, bridge: MbtCoreBridge) -> SnippetSandboxPool:
    pool_root = tmp_path_factory.mktemp("stage1_docs_pool")
    return SnippetSandboxPool(
        pool_dir=pool_root,
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=12.0,
        memory_limit_mb=1024,
    )


def _git(repo_dir: Path, args: list[str], *, commit_date: str | None = None) -> str:
    env = dict(os.environ)
    if commit_date is not None:
        env["GIT_AUTHOR_DATE"] = commit_date
        env["GIT_COMMITTER_DATE"] = commit_date
    res = run_bounded_subprocess(["git", "-C", str(repo_dir), *args], env=env, timeout_sec=30.0)
    assert res.returncode == 0, f"git {args} failed: {res.stderr}\n{res.stdout}"
    return res.stdout.strip()


def _init_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, ["init"])
    _git(repo_dir, ["config", "user.name", "MoonBit Corpus Test"])
    _git(repo_dir, ["config", "user.email", "test@moonbitlang.local"])
    _git(repo_dir, ["config", "core.autocrlf", "false"])
    _git(repo_dir, ["config", "core.symlinks", "false"])


def test_github_url_normalization_and_sources_deduplication(tmp_path: Path) -> None:
    assert (
        normalize_github_url("https://github.com/moonbitlang/BuildYourOwnMBT.git")
        == "https://github.com/moonbitlang/buildyourownmbt"
    )
    assert (
        normalize_github_url("HTTPS://www.GitHub.com/MoonBitLang/Core.GIT/")
        == "https://github.com/moonbitlang/core"
    )
    assert (
        normalize_github_url("git@github.com:MoonBitLang/Parser.git")
        == "https://github.com/moonbitlang/parser"
    )
    assert (
        normalize_github_url("git+https://github.com/moonbitlang/async.git/")
        == "https://github.com/moonbitlang/async"
    )
    assert (
        normalize_github_url("https://github.com/moonbitlang/quickcheck/tree/main/src#readme")
        == "https://github.com/moonbitlang/quickcheck"
    )
    assert (
        normalize_github_url("moonbitlang/wasm5")
        == "https://github.com/moonbitlang/wasm5"
    )

    wt_root = Path(__file__).resolve().parents[1]
    permissive_specs, docs_spec, excluded = load_official_repo_specs(wt_root / "configs" / "sources.yaml")
    assert docs_spec is not None
    assert docs_spec.require_full_clone is True
    assert docs_spec.normalized_url == "https://github.com/moonbitlang/moonbit-docs"
    assert "https://github.com/moonbitlang/swe-agi" in excluded
    assert "https://github.com/moonbitlang/moonbit-textbook" in excluded

    to_sync, dups = deduplicate_official_repos(
        permissive_specs,
        already_ingested_urls=[
            "https://github.com/moonbitlang/async",
            "git@github.com:moonbitlang/parser.git",
        ],
    )
    dup_names = {d.repo for d in dups}
    assert dup_names == {"moonbitlang/async", "moonbitlang/parser"}
    assert all(s.repo not in dup_names for s in to_sync)

    # Verify local clone + HEAD SHA recording
    upstream = tmp_path / "upstream_demo"
    _init_git_repo(upstream)
    write_text_lf_nobom(upstream / "README.md", "# Demo\n")
    _git(upstream, ["add", "."])
    _git(upstream, ["commit", "-m", "initial"], commit_date=POST_CUTOFF_DATE)
    expected_sha = get_head_sha(upstream)

    cloned = tmp_path / "cloned_demo"
    recorded_sha = clone_or_update_repo(upstream.as_uri(), cloned, require_full_clone=True)
    assert recorded_sha == expected_sha
    assert len(recorded_sha) == 40


def test_shallow_clone_detection_and_auto_unshallow(tmp_path: Path, bridge: MbtCoreBridge) -> None:
    origin = tmp_path / "origin_docs"
    _init_git_repo(origin)
    write_text_lf_nobom(origin / "next" / "guide.md", "# Guide v1\n")
    _git(origin, ["add", "."])
    _git(origin, ["commit", "-m", "old commit"], commit_date=PRE_CUTOFF_DATE)

    write_text_lf_nobom(origin / "next" / "guide.md", "# Guide v2\n")
    _git(origin, ["add", "."])
    _git(origin, ["commit", "-m", "new commit"], commit_date=POST_CUTOFF_DATE)

    # 1. Explicit `.git/shallow` marker file inside a local repo MUST raise RuntimeError
    fake_shallow = tmp_path / "fake_shallow_repo"
    _init_git_repo(fake_shallow)
    write_text_lf_nobom(fake_shallow / "next" / "doc.md", "# Doc\n")
    _git(fake_shallow, ["add", "."])
    _git(fake_shallow, ["commit", "-m", "c1"], commit_date=POST_CUTOFF_DATE)
    write_text_lf_nobom(fake_shallow / ".git" / "shallow", f"{get_head_sha(fake_shallow)}\n")

    with pytest.raises(RuntimeError, match="Shallow git clone"):
        verify_not_shallow(fake_shallow)

    with pytest.raises(RuntimeError, match="Shallow git clone"):
        audit_doc_file_copyright(fake_shallow, "next/doc.md")

    with pytest.raises(RuntimeError, match="Shallow git clone"):
        build_moonbit_docs_corpus(fake_shallow, bridge)

    # 2. Real `--depth 1` clone fails default guard, succeeds when `auto_unshallow=True`,
    #    and THEN reveals the hidden 2024-05-10 creation history!
    real_shallow = tmp_path / "real_shallow_clone"
    clone_res = run_bounded_subprocess(
        ["git", "clone", "--depth", "1", origin.as_uri(), str(real_shallow)],
        timeout_sec=30.0,
    )
    assert clone_res.returncode == 0
    assert (real_shallow / ".git" / "shallow").exists()

    with pytest.raises(RuntimeError, match="Shallow git clone"):
        verify_not_shallow(real_shallow, auto_unshallow=False)

    verify_not_shallow(real_shallow, auto_unshallow=True)
    assert not (real_shallow / ".git" / "shallow").exists()

    audit_after_unshallow = audit_doc_file_copyright(real_shallow, "next/guide.md")
    assert audit_after_unshallow.eligible_cc_by_sa is False
    assert any("creation_author_time_before_cutoff" in r for r in audit_after_unshallow.rejection_reasons)


def test_copyright_gate_git_mv_rename_myst_literalinclude_and_fence_validation(
    tmp_path: Path,
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    repo = tmp_path / "moonbit_docs_fixture"
    _init_git_repo(repo)

    # --- Commit 1: Pre-cutoff (2024-05-10T00:00:00Z < 2024-07-04T00:00:00Z) ---
    write_text_lf_nobom(
        repo / "next" / "language" / "pre_cutoff.md",
        "# Legacy Chapter\n\nThis prose was authored before 2024-07-04 and reserves copyright.\n",
    )
    write_text_lf_nobom(
        repo / "next" / "language" / "old_error_handling.md",
        (
            "# Error Handling Overview\n\n"
            "Paragraph 1 written in May 2024 before the CC-BY-SA-4.0 relicense.\n"
            "Paragraph 2 also written in May 2024 with substantial prose content.\n"
            "Paragraph 3 preserving identity across git mv rename detection.\n"
        ),
    )
    # Standalone Apache-2.0 source example with Sphinx // start and // end markers
    write_text_lf_nobom(
        repo / "next" / "sources" / "demo" / "src" / "lib.mbt",
        (
            "///|\n"
            "pub fn demo_clamp() -> Int {\n"
            "  // start clamp_body\n"
            "  let x = -5\n"
            "  if x < 0 {\n"
            "    // start zero_branch\n"
            "    0\n"
            "    // end zero_branch\n"
            "  } else {\n"
            "    x\n"
            "  }\n"
            "  // end clamp_body\n"
            "}\n\n"
            "// start full_fn_example\n"
            "pub fn square_plus_one(n : Int) -> Int {\n"
            "  n * n + 1\n"
            "}\n\n"
            "test {\n"
            "  assert_eq(square_plus_one(4), 17)\n"
            "}\n"
            "// end full_fn_example\n"
        ),
    )
    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "feat: pre-cutoff docs and sources"], commit_date=PRE_CUTOFF_DATE)

    # --- Commit 2: Post-cutoff (2025-02-01T00:00:00Z >= 2024-07-04T00:00:00Z) ---
    # Rename pre-cutoff prose file via `git mv` in 2025 (and even append a 2025 line)
    _git(
        repo,
        ["mv", "next/language/old_error_handling.md", "next/language/error_handling_2025.md"],
    )
    renamed_path = repo / "next" / "language" / "error_handling_2025.md"
    write_text_lf_nobom(
        renamed_path,
        renamed_path.read_text(encoding="utf-8") + "\nUpdated footer note in February 2025.\n",
    )

    # Pure post-cutoff prose file using MyST {literalinclude}, colon directive, code-block, mbt check, and mbt nocheck
    write_text_lf_nobom(
        repo / "next" / "language" / "modern_1_0.md",
        (
            "# MoonBit 1.0 Modern Guide\n\n"
            "Pure post-cutoff tutorial created in 2025.\n\n"
            "```{literalinclude} /sources/demo/src/lib.mbt\n"
            ":language: moonbit\n"
            ":start-after: start full_fn_example\n"
            ":end-before: end full_fn_example\n"
            "```\n\n"
            "Indented snippet dedented via `:dedent: 2`:\n\n"
            ":::{literalinclude} /sources/demo/src/lib.mbt\n"
            ":start-after: start clamp_body\n"
            ":end-before: end clamp_body\n"
            ":dedent: 2\n"
            ":::\n\n"
            "Normalized `{code-block} mbt` and `mbt check` fences:\n\n"
            "```{code-block} mbt\n"
            ":linenos:\n"
            "pub suberror ParseErr {\n"
            "  EmptyInput\n"
            "}\n"
            "```\n\n"
            "```mbt check\n"
            "let v = 21 * 2\n"
            "assert_eq(v, 42)\n"
            "```\n\n"
            "Intentional compile error block marked `mbt nocheck` (must be quarantined/skipped):\n\n"
            "```mbt nocheck\n"
            "let broken : Int = \"intentional type error\"\n"
            "assert_eq!(1, 2)\n"
            "```\n"
        ),
    )

    # Pure post-cutoff prose file containing deprecated pre-1.0 `assert_eq!(...)` inside a checked fence
    write_text_lf_nobom(
        repo / "next" / "language" / "stale_bang_syntax.md",
        (
            "# Outdated Snippet Doc\n\n"
            "```mbt\n"
            "test {\n"
            "  assert_eq!(1 + 1, 2)\n"
            "}\n"
            "```\n"
        ),
    )

    # Translations in 2025:
    # (a) Translation of pre-cutoff `pre_cutoff.md` -> MUST BE REJECTED by Check 3!
    write_text_lf_nobom(
        repo / "next" / "locales" / "zh_CN" / "LC_MESSAGES" / "language" / "pre_cutoff.po",
        'msgid "Legacy Chapter"\nmsgstr "旧章节"\n',
    )
    write_text_lf_nobom(
        repo / "next" / "locales" / "zh_CN" / "language" / "pre_cutoff.md",
        "# 旧章节\n\n2025 年新增译文，但源英文文档早于 2024-07-04。\n",
    )
    # (b) Translation of pure post-cutoff `modern_1_0.md` -> MUST PASS Check 3!
    write_text_lf_nobom(
        repo / "next" / "locales" / "zh_CN" / "language" / "modern_1_0.md",
        (
            "# MoonBit 1.0 现代指南\n\n"
            "```moonbit\n"
            "pub fn double(x : Int) -> Int {\n"
            "  x * 2\n"
            "}\n"
            "```\n"
        ),
    )

    _git(repo, ["add", "."])
    _git(repo, ["commit", "-m", "feat: 2025 docs, rename, and translations"], commit_date=POST_CUTOFF_DATE)

    # 1. Pre-cutoff prose file is rejected
    pre_audit = audit_doc_file_copyright(repo, "next/language/pre_cutoff.md")
    assert pre_audit.eligible_cc_by_sa is False
    assert pre_audit.earliest_log_author_epoch is not None
    assert pre_audit.earliest_log_author_epoch < PROSE_CC_BY_SA_CUTOFF_EPOCH
    assert pre_audit.earliest_blame_author_epoch is not None
    assert pre_audit.earliest_blame_author_epoch < PROSE_CC_BY_SA_CUTOFF_EPOCH

    # 2. Pre-cutoff file renamed via `git mv` in 2025 is STILL caught by BOTH `--follow` AND `git blame -C -C`
    mv_audit = audit_doc_file_copyright(repo, "next/language/error_handling_2025.md")
    assert mv_audit.eligible_cc_by_sa is False
    assert mv_audit.earliest_log_author_epoch is not None
    assert mv_audit.earliest_log_author_epoch < PROSE_CC_BY_SA_CUTOFF_EPOCH
    assert mv_audit.earliest_blame_author_epoch is not None
    assert mv_audit.earliest_blame_author_epoch < PROSE_CC_BY_SA_CUTOFF_EPOCH
    assert any("creation_author_time_before_cutoff" in r for r in mv_audit.rejection_reasons)
    assert any("blame_author_time_before_cutoff" in r for r in mv_audit.rejection_reasons)

    # 3. Check 3: 2025 translations of pre-cutoff source are rejected; 2025 translation of 2025 source passes
    zh_pre_po = audit_doc_file_copyright(
        repo, "next/locales/zh_CN/LC_MESSAGES/language/pre_cutoff.po"
    )
    assert zh_pre_po.is_translation is True
    assert zh_pre_po.mapped_source_rel_path == "next/language/pre_cutoff.md"
    assert zh_pre_po.source_audit_passed is False
    assert zh_pre_po.eligible_cc_by_sa is False

    zh_pre_md = audit_doc_file_copyright(repo, "next/locales/zh_CN/language/pre_cutoff.md")
    assert zh_pre_md.eligible_cc_by_sa is False
    assert zh_pre_md.source_audit_passed is False

    zh_modern_md = audit_doc_file_copyright(repo, "next/locales/zh_CN/language/modern_1_0.md")
    assert zh_modern_md.is_translation is True
    assert zh_modern_md.mapped_source_rel_path == "next/language/modern_1_0.md"
    assert zh_modern_md.source_audit_passed is True
    assert zh_modern_md.eligible_cc_by_sa is True

    # 4. Direct test of MyST expansion + MoonBit 1.0 fence validation (with SnippetSandboxPool compile verification)
    modern_path = repo / "next" / "language" / "modern_1_0.md"
    expanded = expand_myst_directives(
        modern_path.read_text(encoding="utf-8"),
        docs_root=repo / "next",
        doc_path=modern_path,
        repo_root=repo,
    )
    assert "{literalinclude}" not in expanded
    assert "```{code-block}" not in expanded
    assert "`{code-block} mbt`" in expanded
    assert ":linenos:" not in expanded
    assert "// start" not in expanded
    assert "// end" not in expanded
    assert "pub fn square_plus_one(n : Int) -> Int" in expanded
    assert "\nlet x = -5\nif x < 0 {\n  0\n} else {\n  x\n}\n" in expanded
    assert "```moonbit\n" in expanded
    assert "```moonbit nocheck\n" in expanded

    fence_rep = validate_doc_code_fences(
        expanded,
        bridge=bridge,
        sandbox_pool=sandbox_pool,
        doc_id="modern_1_0",
    )
    assert fence_rep.passed is True
    assert fence_rep.total_moonbit_fences == 5
    assert fence_rep.checked_fences == 4
    assert fence_rep.passed_fences == 4
    assert fence_rep.skipped_nocheck_fences == 1
    assert all(
        r.compile_verified is True for r in fence_rep.fence_results if not r.skipped_nocheck
    )

    # 5. Fence containing deprecated pre-1.0 `assert_eq!(...)` MUST be rejected
    stale_expanded = expand_myst_directives(
        (repo / "next" / "language" / "stale_bang_syntax.md").read_text(encoding="utf-8"),
        docs_root=repo / "next",
    )
    stale_rep = validate_doc_code_fences(stale_expanded, bridge=bridge, doc_id="stale_bang")
    assert stale_rep.passed is False
    assert stale_rep.failed_fences == 1
    assert stale_rep.fence_results[0].legacy_bang_count >= 1
    assert "legacy_bang_call" in (stale_rep.fence_results[0].rejection_reason or "")

    # 6. Full corpus build on the fixture repo separates CC-BY-SA-4.0 prose, rejected files, and Apache-2.0 examples
    corpus_res = build_moonbit_docs_corpus(repo, bridge=bridge, sandbox_pool=sandbox_pool)
    accepted_paths = {d.rel_path for d in corpus_res.accepted_prose_docs}
    rejected_copyright_paths = {a.rel_path for a in corpus_res.rejected_copyright_audits}
    rejected_fence_paths = {d.rel_path for d in corpus_res.rejected_fence_docs}

    assert accepted_paths == {
        "next/language/modern_1_0.md",
        "next/locales/zh_CN/language/modern_1_0.md",
    }
    assert rejected_copyright_paths == {
        "next/language/pre_cutoff.md",
        "next/language/error_handling_2025.md",
        "next/locales/zh_CN/LC_MESSAGES/language/pre_cutoff.po",
        "next/locales/zh_CN/language/pre_cutoff.md",
    }
    assert rejected_fence_paths == {"next/language/stale_bang_syntax.md"}

    apache_examples = extract_apache2_code_examples(repo, bridge=bridge)
    assert len(apache_examples) == 1
    assert apache_examples[0].rel_path == "next/sources/demo/src/lib.mbt"
    assert apache_examples[0].spdx_license == "Apache-2.0"
    assert "// start" not in apache_examples[0].content
    assert "// end" not in apache_examples[0].content
    assert apache_examples[0].valid_1_0 is True


def test_myst_lines_option_flag_dedent_and_traversal_block(tmp_path: Path) -> None:
    repo = tmp_path / "myst_opts"
    docs_root = repo / "next"
    write_text_lf_nobom(
        docs_root / "sources" / "sample.mbt",
        (
            "fn outer() -> Unit {\n"
            "    let a = 10\n"
            "    let b = 20\n"
            "    let c = a + b\n"
            "    println(c)\n"
            "}\n"
        ),
    )
    md = (
        ":::{literalinclude} /sources/sample.mbt\n"
        ":lines: 2-4\n"
        ":dedent:\n"
        ":::\n"
    )
    rendered = expand_myst_directives(md, docs_root=docs_root, repo_root=repo)
    assert rendered == (
        "```moonbit\n"
        "let a = 10\n"
        "let b = 20\n"
        "let c = a + b\n"
        "```\n"
    )

    evil_md = "```{literalinclude} ../../../outside_secret.mbt\n```\n"
    with pytest.raises(ValueError, match="Blocked path traversal"):
        expand_myst_directives(evil_md, docs_root=docs_root, repo_root=repo)

