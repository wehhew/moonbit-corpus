"""Unit tests for `scripts/check_repo_hygiene.py` repository hygiene and manifest gates."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _load_hygiene_module() -> Any:
    script_path = WORKTREE_ROOT / "scripts" / "check_repo_hygiene.py"
    spec = importlib.util.spec_from_file_location("check_repo_hygiene", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_repo_hygiene"] = mod
    spec.loader.exec_module(mod)
    return mod


hygiene = _load_hygiene_module()


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_encoding_and_eol_enforces_nobom_lf_and_allows_ps1_crlf(tmp_path: Path) -> None:
    _write_bytes(tmp_path / ".gitattributes", b"* text=auto eol=lf\n*.ps1 text eol=crlf\n")
    _write_bytes(tmp_path / "clean.py", b"print('ok')\n")
    _write_bytes(tmp_path / "scripts/setup.ps1", b"Write-Host 'ok'\r\n")
    _write_bytes(tmp_path / "bom.py", b"\xef\xbb\xbfprint('bom')\n")
    _write_bytes(tmp_path / "crlf.py", b"print('crlf')\r\n")
    _write_bytes(tmp_path / "scripts/bom_ps1.ps1", b"\xef\xbb\xbfWrite-Host 'bom'\r\n")
    _write_bytes(tmp_path / "img.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    tracked = [
        ".gitattributes",
        "clean.py",
        "scripts/setup.ps1",
        "bom.py",
        "crlf.py",
        "scripts/bom_ps1.ps1",
        "img.png",
    ]
    violations = hygiene.check_encoding_and_eol(tmp_path, tracked)
    by_path = {(v.path, v.check) for v in violations}
    assert ("clean.py", "encoding") not in by_path
    assert ("clean.py", "line_ending") not in by_path
    assert ("scripts/setup.ps1", "line_ending") not in by_path
    assert ("img.png", "line_ending") not in by_path
    assert ("bom.py", "encoding") in by_path
    assert ("crlf.py", "line_ending") in by_path
    assert ("scripts/bom_ps1.ps1", "encoding") in by_path


def test_forbidden_tracked_paths_blocks_data_env_and_binary_artifacts() -> None:
    tracked = [
        "src/mbcorpus/cli.py",
        ".env.example",
        "data/parquet/cpt.parquet",
        ".env",
        ".env.local",
        "./.env",
        "sub/.env.prod",
        "models/qwen.gguf",
        "weights/adapter_model.safetensors",
        "mbt_core/main.wasm",
        "exports/train.parquet",
    ]
    violations = hygiene.check_forbidden_tracked_paths(tracked)
    flagged = {v.path for v in violations}
    assert "src/mbcorpus/cli.py" not in flagged
    assert ".env.example" not in flagged
    assert flagged == {
        "data/parquet/cpt.parquet",
        ".env",
        ".env.local",
        "sub/.env.prod",
        "models/qwen.gguf",
        "weights/adapter_model.safetensors",
        "mbt_core/main.wasm",
        "exports/train.parquet",
    }


def test_secrets_and_local_absolute_paths_detection_and_test_exemption(tmp_path: Path) -> None:
    fake_ghp = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1L2"
    fake_pat = "github_pat_" + "1234567890abcdefghij_XYZ"
    fake_hf = "hf_" + "abcdefghijklmnopqrstuvwxyz"
    fake_ms = "ms-" + "01234567-89ab-cdef-0123-456789abcdef"
    fake_win_path = "C:" + "\\Users\\alice\\secret.txt"
    fake_cn_path = "F:" + "\\\u7ee7\u7eed\u9884\u8bad\u7ec3\u5f3a\u5316\u5b66\u4e60\\data"

    _write_bytes(
        tmp_path / "src/leaked.py",
        (
            f'TOKEN_A = "{fake_ghp}"\n'
            f'TOKEN_B = "{fake_pat}"\n'
            f'TOKEN_C = "{fake_hf}"\n'
            f'TOKEN_D = "{fake_ms}"\n'
            f'LOCAL_1 = r"{fake_win_path}"\n'
            f'LOCAL_2 = r"{fake_cn_path}"\n'
        ).encode("utf-8"),
    )
    _write_bytes(
        tmp_path / "tests/test_fixture.py",
        (
            f'SYNTH_TOKEN = "{fake_ghp}"  # hygiene: allow\n'
            f'SYNTH_PATH = r"{fake_win_path}"  # hygiene: allow\n'
        ).encode("utf-8"),
    )
    # Inline marker MUST NOT exempt src/ files!
    _write_bytes(
        tmp_path / "src/cannot_bypass.py",
        f'TOKEN = "{fake_hf}"  # hygiene: allow\n'.encode("utf-8"),
    )

    violations = hygiene.check_secrets_and_local_paths(
        tmp_path,
        ["src/leaked.py", "tests/test_fixture.py", "src/cannot_bypass.py"],
    )
    src_leaked = [v for v in violations if v.path == "src/leaked.py"]
    assert len(src_leaked) == 6
    assert {v.check for v in src_leaked} == {"secret_leak", "local_abs_path"}
    assert not any(v.path == "tests/test_fixture.py" for v in violations)
    assert any(v.path == "src/cannot_bypass.py" and v.check == "secret_leak" for v in violations)


def test_community_sources_yaml_validation(tmp_path: Path) -> None:
    lic_path = WORKTREE_ROOT / "configs" / "licenses.yaml"

    # 1. Valid empty manifest passes
    empty_yaml = tmp_path / "empty.yaml"
    _write_bytes(empty_yaml, b"community_permissive_repos: []\n")
    assert hygiene.check_community_sources_yaml(empty_yaml, lic_path) == []

    # 2. Valid non-empty manifest passes
    good_yaml = tmp_path / "good.yaml"
    _write_bytes(
        good_yaml,
        (
            "community_permissive_repos:\n"
            '  - repo: "alice/moonbit-json"\n'
            '    url: "https://github.com/alice/moonbit-json"\n'
            '    spdx: "Apache-2.0"\n'
            '    commit_sha: "0123456789abcdef0123456789abcdef01234567"\n'
            '    stage_lock: "auto"\n'
            '  - repo: "bob/moonbit-math"\n'
            '    url: "https://github.com/bob/moonbit-math"\n'
            '    spdx: "MIT"\n'
        ).encode("utf-8"),
    )
    assert hygiene.check_community_sources_yaml(good_yaml, lic_path) == []

    # 3. Non-HTTPS URL, copyleft SPDX, duplicate URL, bad commit_sha all caught
    bad_yaml = tmp_path / "bad.yaml"
    _write_bytes(
        bad_yaml,
        (
            "community_permissive_repos:\n"
            '  - repo: "alice/dup"\n'
            '    url: "http://github.com/alice/dup"\n'
            '    spdx: "GPL-3.0-only"\n'
            '    commit_sha: "not-a-sha"\n'
            '  - repo: "bob/one"\n'
            '    url: "https://github.com/bob/one"\n'
            '    spdx: "MIT"\n'
            '  - repo: "bob/two"\n'
            '    url: "https://github.com/BOB/one.git"\n'
            '    spdx: "MIT"\n'
        ).encode("utf-8"),
    )
    bad_violations = hygiene.check_community_sources_yaml(bad_yaml, lic_path)
    msgs = "\n".join(v.message for v in bad_violations)
    assert "valid `https://" in msgs
    assert "permissive allowlist" in msgs
    assert "40-char hex SHA" in msgs
    assert "duplicate repository URL" in msgs

    # 4. Invalid YAML syntax caught
    broken_yaml = tmp_path / "broken.yaml"
    _write_bytes(broken_yaml, b"community_permissive_repos: [unclosed\n")
    broken_violations = hygiene.check_community_sources_yaml(broken_yaml, lic_path)
    assert len(broken_violations) == 1
    assert "Invalid YAML" in broken_violations[0].message


def test_live_repository_passes_all_hygiene_checks() -> None:
    report = hygiene.run_repo_hygiene_checks(WORKTREE_ROOT)
    assert report.ok, "\n".join(v.format_line() for v in report.violations)
    assert report.checked_files > 50
