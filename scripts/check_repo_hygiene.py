"""Repository hygiene, encoding, secret/path leak, and community manifest gate for `moonbit-corpus`.

Checks:
1. Encoding & line endings on all `git ls-files` tracked text files:
   - Strictly valid UTF-8 with zero UTF-8 BOM (`0xEF 0xBB 0xBF`).
   - Strictly Unix LF (`\\n`); CRLF (`\\r\\n`) is allowed ONLY for paths matching `eol=crlf`
     in `.gitattributes` (default: `*.ps1`).
2. Forbidden tracked paths & artifact extensions:
   - Blocks `data/...`, `.env` / `.env.*` (except `.env.example`), `*.parquet`, `*.gguf`,
     `*.safetensors`, and `*.wasm`.
3. High-confidence secret & local absolute path scan:
   - Blocks leaked PAT/API token prefixes (`ghp_`, `github_pat_`, `hf_`, `ms-`, PEM private keys)
     and host absolute paths (`<drive>:\\Users\\`, `F:\\继续预训练` / `F:/继续预训练`).
   - Cleanly exempts this script itself and test fixtures explicitly annotated with
     `# hygiene: allow` (plus `tests/test_repo_hygiene.py`).
4. `configs/community_sources.yaml` schema & permissive SPDX validation:
   - Valid YAML mapping conforming to manifest schema (`community_permissive_repos` / `sources`).
   - Non-empty entries must declare valid `https://` repository URLs, zero duplicates,
     and permissive SPDX identifiers listed in `configs/licenses.yaml`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import fnmatch
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import yaml

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]

_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".7z",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp4",
        ".webm",
    }
)

_FORBIDDEN_EXTENSIONS: tuple[str, ...] = (
    ".parquet",
    ".gguf",
    ".safetensors",
    ".wasm",
)

_CONTENT_SCAN_EXEMPT_PATHS: frozenset[str] = frozenset(
    {
        "scripts/check_repo_hygiene.py",
        "tests/test_repo_hygiene.py",
    }
)

_HYGIENE_ALLOW_MARKER = "hygiene: allow"

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_classic_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("github_fine_grained_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("modelscope_token", re.compile(r"\bms-[0-9a-fA-F-]{20,}\b")),
    (
        "pem_private_key",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
)

_LOCAL_ABS_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_users_path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]Users[\\/]", re.IGNORECASE)),
    ("local_workspace_path", re.compile(r"(?<![A-Za-z0-9_])F:[\\/]\u7ee7\u7eed\u9884\u8bad\u7ec3", re.IGNORECASE)),
)

_VALID_STAGE_LOCKS: frozenset[str] = frozenset({"auto", "cpt_only", "cpt_or_sft"})
_ALLOWED_COMMUNITY_TOP_KEYS: frozenset[str] = frozenset({"community_permissive_repos", "sources"})
_ALLOWED_COMMUNITY_ENTRY_KEYS: frozenset[str] = frozenset(
    {"repo", "url", "spdx", "commit_sha", "module_name", "stage_lock", "notes"}
)
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")


@dataclass(frozen=True)
class HygieneViolation:
    check: str
    path: str
    message: str
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_line(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"[{self.check}] {loc}: {self.message}"


@dataclass(frozen=True)
class HygieneReport:
    repo_root: str
    checked_files: int
    violations: list[HygieneViolation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.violations) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "repo_root": self.repo_root,
            "checked_files": self.checked_files,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }


def list_tracked_files(repo_root: Path) -> list[str]:
    """Return POSIX relative paths of all tracked files via `git ls-files -z`."""
    raw = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        stderr=subprocess.PIPE,
    )
    return sorted(
        entry.decode("utf-8").replace("\\", "/")
        for entry in raw.split(b"\x00")
        if entry
    )


def parse_crlf_allowed_patterns(gitattributes_path: Path) -> list[str]:
    """Parse `.gitattributes` patterns that explicitly opt into `eol=crlf` (always including `*.ps1`)."""
    patterns: list[str] = ["*.ps1"]
    if not gitattributes_path.is_file():
        return patterns
    text = gitattributes_path.read_bytes().decode("utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        pat, attrs = parts[0], parts[1:]
        if any(a.lower() == "eol=crlf" for a in attrs):
            if pat not in patterns:
                patterns.append(pat)
    return patterns


def _is_crlf_allowed(rel_posix: str, crlf_patterns: Sequence[str]) -> bool:
    name = Path(rel_posix).name
    for pat in crlf_patterns:
        if "/" in pat:
            if fnmatch.fnmatch(rel_posix, pat):
                return True
        else:
            if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
                return True
    return False


def _is_binary_bytes(rel_posix: str, raw: bytes) -> bool:
    if Path(rel_posix).suffix.lower() in _BINARY_EXTENSIONS:
        return True
    return b"\x00" in raw[:8192]


def check_forbidden_tracked_paths(tracked_files: Sequence[str]) -> list[HygieneViolation]:
    """Reject tracked artifacts under `data/`, `.env` (except `.env.example`), or forbidden extensions."""
    violations: list[HygieneViolation] = []
    for raw_rel in tracked_files:
        rel = raw_rel.replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        rel = rel.lstrip("/")
        parts = rel.split("/")
        basename = parts[-1] if parts else rel
        low_rel = rel.lower()
        low_base = basename.lower()

        if parts and parts[0].lower() == "data":
            violations.append(
                HygieneViolation(
                    check="forbidden_path",
                    path=rel,
                    message="Tracked file under `data/` is forbidden.",
                )
            )
            continue

        if (low_base == ".env" or low_base.startswith(".env.")) and low_base != ".env.example":
            violations.append(
                HygieneViolation(
                    check="forbidden_path",
                    path=rel,
                    message="Tracked `.env` file is forbidden (only `.env.example` is allowed).",
                )
            )
            continue

        for ext in _FORBIDDEN_EXTENSIONS:
            if low_rel.endswith(ext):
                violations.append(
                    HygieneViolation(
                        check="forbidden_path",
                        path=rel,
                        message=f"Tracked binary/dataset artifact `{ext}` is forbidden.",
                    )
                )
                break

    return violations


def check_encoding_and_eol(
    repo_root: Path,
    tracked_files: Sequence[str],
    *,
    crlf_patterns: Sequence[str] | None = None,
) -> list[HygieneViolation]:
    """Verify UTF-8 without BOM and Unix LF (except `.gitattributes` `eol=crlf` patterns like `*.ps1`)."""
    allowed_crlf = (
        list(crlf_patterns)
        if crlf_patterns is not None
        else parse_crlf_allowed_patterns(repo_root / ".gitattributes")
    )
    violations: list[HygieneViolation] = []

    for raw_rel in tracked_files:
        rel = raw_rel.replace("\\", "/")
        fpath = repo_root / rel
        if not fpath.is_file():
            continue
        raw = fpath.read_bytes()
        if _is_binary_bytes(rel, raw):
            continue

        if raw.startswith(b"\xef\xbb\xbf"):
            violations.append(
                HygieneViolation(
                    check="encoding",
                    path=rel,
                    message="UTF-8 BOM detected; all text files must be UTF-8 without BOM.",
                    line=1,
                )
            )

        try:
            raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            violations.append(
                HygieneViolation(
                    check="encoding",
                    path=rel,
                    message=f"Invalid UTF-8 byte sequence: {exc}",
                )
            )
            continue

        if not _is_crlf_allowed(rel, allowed_crlf) and b"\r\n" in raw:
            first_idx = raw.find(b"\r\n")
            line_no = raw[:first_idx].count(b"\n") + 1
            violations.append(
                HygieneViolation(
                    check="line_ending",
                    path=rel,
                    message="CRLF (`\\r\\n`) line ending detected; expected Unix LF (`\\n`).",
                    line=line_no,
                )
            )

    return violations


def check_secrets_and_local_paths(
    repo_root: Path,
    tracked_files: Sequence[str],
    *,
    exempt_paths: frozenset[str] = _CONTENT_SCAN_EXEMPT_PATHS,
) -> list[HygieneViolation]:
    """Scan tracked text files for high-confidence leaked tokens and host absolute paths."""
    violations: list[HygieneViolation] = []

    for raw_rel in tracked_files:
        rel = raw_rel.replace("\\", "/")
        if rel in exempt_paths:
            continue
        fpath = repo_root / rel
        if not fpath.is_file():
            continue
        raw = fpath.read_bytes()
        if _is_binary_bytes(rel, raw):
            continue

        text = raw.decode("utf-8", errors="replace")
        is_test_file = rel.startswith("tests/")
        for line_no, line in enumerate(text.splitlines(), start=1):
            if is_test_file and _HYGIENE_ALLOW_MARKER in line:
                continue

            for pat_name, rx in _SECRET_PATTERNS:
                if rx.search(line):
                    violations.append(
                        HygieneViolation(
                            check="secret_leak",
                            path=rel,
                            line=line_no,
                            message=f"High-confidence secret pattern `{pat_name}` detected.",
                        )
                    )

            for pat_name, rx in _LOCAL_ABS_PATH_PATTERNS:
                if rx.search(line):
                    violations.append(
                        HygieneViolation(
                            check="local_abs_path",
                            path=rel,
                            line=line_no,
                            message=f"Host-local absolute path pattern `{pat_name}` detected.",
                        )
                    )

    return violations


def _is_valid_https_repo_url(raw_url: str) -> bool:
    s = raw_url.strip()
    if not s or any(ch.isspace() for ch in s):
        return False
    parsed = urlparse(s)
    if parsed.scheme != "https":
        return False
    if not parsed.netloc or "." not in parsed.netloc:
        return False
    if parsed.query or parsed.fragment:
        return False
    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) < 2:
        return False
    return all(re.fullmatch(r"[A-Za-z0-9_.-]+", seg) is not None for seg in segments[:2])


def _normalize_repo_url_key(raw_url: str) -> str:
    parsed = urlparse(raw_url.strip())
    path = parsed.path.rstrip("/")
    if path.lower().endswith(".git"):
        path = path[:-4]
    return f"https://{parsed.netloc.lower()}{path.lower()}"


def check_community_sources_yaml(
    community_yaml_path: Path,
    licenses_yaml_path: Path,
) -> list[HygieneViolation]:
    """Validate `configs/community_sources.yaml` syntax, schema, URLs, uniqueness, and permissive SPDX."""
    rel_label = "configs/community_sources.yaml"
    violations: list[HygieneViolation] = []

    if not community_yaml_path.is_file():
        return [
            HygieneViolation(
                check="community_sources",
                path=rel_label,
                message=f"Missing required manifest file: {community_yaml_path}",
            )
        ]

    if not licenses_yaml_path.is_file():
        return [
            HygieneViolation(
                check="community_sources",
                path="configs/licenses.yaml",
                message=f"Missing required licenses allowlist: {licenses_yaml_path}",
            )
        ]

    try:
        lic_data = yaml.safe_load(licenses_yaml_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        return [
            HygieneViolation(
                check="community_sources",
                path="configs/licenses.yaml",
                message=f"Invalid YAML syntax: {exc}",
            )
        ]

    raw_allow = lic_data.get("permissive_spdx") if isinstance(lic_data, Mapping) else None
    if not isinstance(raw_allow, list) or not raw_allow:
        return [
            HygieneViolation(
                check="community_sources",
                path="configs/licenses.yaml",
                message="`permissive_spdx` must be a non-empty list in configs/licenses.yaml.",
            )
        ]
    allow_spdx = {str(item).strip().lower() for item in raw_allow if str(item).strip()}

    try:
        data = yaml.safe_load(community_yaml_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [
            HygieneViolation(
                check="community_sources",
                path=rel_label,
                message=f"Invalid YAML syntax: {exc}",
            )
        ]

    if not isinstance(data, Mapping):
        return [
            HygieneViolation(
                check="community_sources",
                path=rel_label,
                message="Top-level YAML document must be a mapping.",
            )
        ]

    unknown_top = sorted(set(data.keys()) - _ALLOWED_COMMUNITY_TOP_KEYS)
    if unknown_top:
        violations.append(
            HygieneViolation(
                check="community_sources",
                path=rel_label,
                message=f"Unexpected top-level key(s) {unknown_top}; expected keys from {sorted(_ALLOWED_COMMUNITY_TOP_KEYS)}.",
            )
        )

    present_list_keys = [k for k in ("community_permissive_repos", "sources") if k in data]
    if not present_list_keys:
        violations.append(
            HygieneViolation(
                check="community_sources",
                path=rel_label,
                message="Manifest must define `community_permissive_repos` (list).",
            )
        )
        return violations

    seen_urls: set[str] = set()
    seen_repos: set[str] = set()
    seen_modules: set[str] = set()

    for list_key in present_list_keys:
        entries = data.get(list_key)
        if not isinstance(entries, list):
            violations.append(
                HygieneViolation(
                    check="community_sources",
                    path=rel_label,
                    message=f"`{list_key}` must be a YAML list, got {type(entries).__name__}.",
                )
            )
            continue

        for idx, entry in enumerate(entries):
            tag = f"{list_key}[{idx}]"
            if not isinstance(entry, Mapping):
                violations.append(
                    HygieneViolation(
                        check="community_sources",
                        path=rel_label,
                        message=f"{tag}: entry must be a YAML mapping.",
                    )
                )
                continue

            unknown_fields = sorted(set(entry.keys()) - _ALLOWED_COMMUNITY_ENTRY_KEYS)
            if unknown_fields:
                violations.append(
                    HygieneViolation(
                        check="community_sources",
                        path=rel_label,
                        message=f"{tag}: unexpected field(s) {unknown_fields}.",
                    )
                )

            raw_url = str(entry.get("url") or "").strip()
            raw_repo = str(entry.get("repo") or "").strip()
            raw_mod = str(entry.get("module_name") or "").strip()
            raw_spdx = str(entry.get("spdx") or "").strip()
            raw_sha = str(entry.get("commit_sha") or "").strip()
            raw_stage_lock = str(entry.get("stage_lock") or "").strip()

            if not raw_url or not _is_valid_https_repo_url(raw_url):
                violations.append(
                    HygieneViolation(
                        check="community_sources",
                        path=rel_label,
                        message=f"{tag}: `url` must be a valid `https://<host>/<owner>/<repo>` URL, got {raw_url!r}.",
                    )
                )
            else:
                norm_url = _normalize_repo_url_key(raw_url)
                if norm_url in seen_urls:
                    violations.append(
                        HygieneViolation(
                            check="community_sources",
                            path=rel_label,
                            message=f"{tag}: duplicate repository URL `{norm_url}`.",
                        )
                    )
                else:
                    seen_urls.add(norm_url)

            if raw_repo:
                norm_repo = raw_repo.strip("/").lower()
                if norm_repo in seen_repos:
                    violations.append(
                        HygieneViolation(
                            check="community_sources",
                            path=rel_label,
                            message=f"{tag}: duplicate `repo` identifier `{raw_repo}`.",
                        )
                    )
                else:
                    seen_repos.add(norm_repo)

            if raw_mod:
                norm_mod = raw_mod.strip("/").lower()
                if norm_mod in seen_modules:
                    violations.append(
                        HygieneViolation(
                            check="community_sources",
                            path=rel_label,
                            message=f"{tag}: duplicate `module_name` identifier `{raw_mod}`.",
                        )
                    )
                else:
                    seen_modules.add(norm_mod)

            if not raw_spdx or raw_spdx.lower() not in allow_spdx:
                violations.append(
                    HygieneViolation(
                        check="community_sources",
                        path=rel_label,
                        message=f"{tag}: `spdx` {raw_spdx!r} is not in configs/licenses.yaml permissive allowlist.",
                    )
                )

            if raw_sha and not _SHA40_RE.fullmatch(raw_sha):
                violations.append(
                    HygieneViolation(
                        check="community_sources",
                        path=rel_label,
                        message=f"{tag}: `commit_sha` must be a 40-char hex SHA when set, got {raw_sha!r}.",
                    )
                )

            if raw_stage_lock and raw_stage_lock not in _VALID_STAGE_LOCKS:
                violations.append(
                    HygieneViolation(
                        check="community_sources",
                        path=rel_label,
                        message=f"{tag}: `stage_lock` must be one of {sorted(_VALID_STAGE_LOCKS)}, got {raw_stage_lock!r}.",
                    )
                )

    return violations


def run_repo_hygiene_checks(
    repo_root: Path = DEFAULT_REPO_ROOT,
    *,
    tracked_files: Sequence[str] | None = None,
) -> HygieneReport:
    """Execute all repository hygiene checks and return a structured `HygieneReport`."""
    root = repo_root.resolve()
    files = list(tracked_files) if tracked_files is not None else list_tracked_files(root)

    violations: list[HygieneViolation] = []
    violations.extend(check_forbidden_tracked_paths(files))
    violations.extend(check_encoding_and_eol(root, files))
    violations.extend(check_secrets_and_local_paths(root, files))
    violations.extend(
        check_community_sources_yaml(
            root / "configs" / "community_sources.yaml",
            root / "configs" / "licenses.yaml",
        )
    )
    return HygieneReport(
        repo_root=str(root),
        checked_files=len(files),
        violations=violations,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check repository encoding, line endings, forbidden paths, secrets, and community_sources.yaml."
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Path to repository root (defaults to parent of scripts/)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout",
    )
    args = parser.parse_args(argv)

    report = run_repo_hygiene_checks(Path(args.repo_root))
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        if report.ok:
            print(f"OK: checked {report.checked_files} tracked files with 0 hygiene violations.")
        else:
            print(
                f"FAILED: found {len(report.violations)} hygiene violation(s) across {report.checked_files} tracked files:",
                file=sys.stderr,
            )
            for v in report.violations:
                print(f"  - {v.format_line()}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
