"""Offline unit tests for GitHub org/community MoonBit discovery, `run_full_harvest.py`
lossless checkpoint roundtrips, and `proxy_eval` `use_cache` restoration.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from mbcorpus.builders.cpt_builder import CptCorpusRecord
from mbcorpus.builders.rl_builder import RlvrTaskRecord
from mbcorpus.builders.sft_builder import SftRecord
from mbcorpus.export.proxy_eval import HfPeftTrlProxyRunner
from mbcorpus.ingest.github_repos import (
    discover_community_github_repos,
    discover_org_permissive_repos,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_full_harvest_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "run_full_harvest.py"
    spec = importlib.util.spec_from_file_location("run_full_harvest", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_discover_org_and_community_github_repos_filtering_and_dedup() -> None:
    org_pages: dict[str, list[dict[str, Any]]] = {
        "orgs/moonbitlang/repos?type=public&per_page=100": [
            {
                "full_name": "moonbitlang/x",
                "clone_url": "https://github.com/moonbitlang/x.git",
                "archived": False,
                "fork": False,
                "private": False,
                "stargazers_count": 120,
                "license": {"spdx_id": "Apache-2.0"},
            },
            {
                "full_name": "moonbitlang/moonbit-compiler",
                "clone_url": "https://github.com/moonbitlang/moonbit-compiler.git",
                "archived": False,
                "fork": False,
                "private": False,
                "stargazers_count": 900,
                "license": {"spdx_id": "NOASSERTION"},
            },
            {
                "full_name": "moonbitlang/SWE-AGI",
                "clone_url": "https://github.com/moonbitlang/SWE-AGI.git",
                "archived": False,
                "fork": False,
                "private": False,
                "stargazers_count": 50,
                "license": {"spdx_id": "Apache-2.0"},
            },
            {
                "full_name": "moonbitlang/core",
                "clone_url": "https://github.com/moonbitlang/core.git",
                "archived": False,
                "fork": False,
                "private": False,
                "stargazers_count": 1200,
                "license": {"spdx_id": "Apache-2.0"},
            },
        ],
        "orgs/moonbit-community/repos?type=public&per_page=100": [
            {
                "full_name": "moonbit-community/rabbita",
                "clone_url": "https://github.com/moonbit-community/rabbita.git",
                "archived": False,
                "fork": False,
                "private": False,
                "stargazers_count": 88,
                "license": {"spdx_id": "MIT"},
            },
            {
                "full_name": "moonbit-community/gpl-tool",
                "clone_url": "https://github.com/moonbit-community/gpl-tool.git",
                "archived": False,
                "fork": False,
                "private": False,
                "stargazers_count": 40,
                "license": {"spdx_id": "GPL-3.0"},
            },
            {
                "full_name": "moonbit-community/old-archived",
                "clone_url": "https://github.com/moonbit-community/old-archived.git",
                "archived": True,
                "fork": False,
                "private": False,
                "stargazers_count": 15,
                "license": {"spdx_id": "MIT"},
            },
        ],
    }

    def _fake_org_runner(endpoint: str, paginate: bool) -> Any:
        assert paginate is True
        return org_pages[endpoint]

    org_specs = discover_org_permissive_repos(
        orgs=("moonbitlang", "moonbit-community"),
        excluded_urls=["moonbitlang/SWE-AGI"],
        already_ingested_urls=["https://github.com/moonbitlang/core"],
        gh_runner=_fake_org_runner,
    )
    assert [s.repo for s in org_specs] == ["moonbitlang/x", "moonbit-community/rabbita"]
    assert all(s.require_full_clone is False for s in org_specs)

    def _fake_search_runner(endpoint: str, paginate: bool) -> Any:
        assert paginate is False
        assert "page=1" in endpoint
        return {
            "total_count": 3,
            "items": [
                {
                    "full_name": "mizchi/actrun",
                    "clone_url": "https://github.com/mizchi/actrun.git",
                    "archived": False,
                    "fork": False,
                    "private": False,
                    "stargazers_count": 675,
                    "license": {"spdx_id": "Apache-2.0"},
                },
                {
                    "full_name": "moonbit-community/rabbita",
                    "clone_url": "https://github.com/moonbit-community/rabbita.git",
                    "archived": False,
                    "fork": False,
                    "private": False,
                    "stargazers_count": 88,
                    "license": {"spdx_id": "MIT"},
                },
                {
                    "full_name": "someone/forked-mbt",
                    "clone_url": "https://github.com/someone/forked-mbt.git",
                    "archived": False,
                    "fork": True,
                    "private": False,
                    "stargazers_count": 5,
                    "license": {"spdx_id": "MIT"},
                },
            ],
        }

    comm_specs = discover_community_github_repos(
        max_repos=10,
        min_stars=10,
        excluded_urls=["moonbitlang/SWE-AGI"],
        already_ingested_urls=["https://github.com/moonbit-community/rabbita"],
        gh_runner=_fake_search_runner,
    )
    assert [s.repo for s in comm_specs] == ["mizchi/actrun"]
    assert comm_specs[0].spdx == "Apache-2.0"

    # Partial-page resilience: if page 2 fails transiently, page 1 results are preserved!
    def _flaky_page2_runner(endpoint: str, _paginate: bool) -> Any:
        if "page=1" in endpoint:
            return {
                "total_count": 200,
                "items": [
                    {
                        "full_name": f"acme/repo_{i}",
                        "clone_url": f"https://github.com/acme/repo_{i}.git",
                        "archived": False,
                        "fork": False,
                        "private": False,
                        "stargazers_count": 100 - i,
                        "license": {"spdx_id": "MIT"},
                    }
                    for i in range(100)
                ],
            }
        raise RuntimeError("transient EOF on page 2")

    partial_specs = discover_community_github_repos(
        max_repos=150,
        max_pages=3,
        gh_runner=_flaky_page2_runner,
    )
    assert len(partial_specs) == 100


def test_full_harvest_checkpoint_roundtrip_and_cli_help() -> None:
    mod = _load_full_harvest_module()
    parser = mod.build_arg_parser()
    parsed = parser.parse_args(["--max-mooncakes", "25", "--workers", "4", "--skip-github-discovery"])
    assert parsed.max_mooncakes == 25
    assert parsed.workers == 4
    assert parsed.skip_github_discovery is True
    assert parsed.public is False

    cpt = CptCorpusRecord(
        id="cpt_1",
        repo_cluster_id="cl_1",
        assigned_stage="cpt",
        source_repo="acme/demo",
        source_version_or_sha="0.1.0",
        spdx_license="Apache-2.0",
        moonc_version="v1.0.0-rc1",
        quality_tier="tier1_verified",
        sha256="a" * 64,
        text="pub fn f() -> Int { 1 }\n",
        doc_type="module_pack",
        fim_spans=({"kind": "fn_body", "start_byte": 18, "end_byte": 23},),
        token_count=12,
        packed_units=(("lib.mbt", "pub fn f() -> Int { 1 }\n"),),
    )
    assert mod.deserialize_cpt_record(mod.serialize_cpt_record(cpt)) == cpt

    sft = SftRecord(
        id="sft_1",
        repo_cluster_id="cl_1",
        assigned_stage="sft",
        source_repo="acme/demo",
        source_version_or_sha="0.1.0",
        spdx_license="MIT",
        moonc_version="v1.0.0-rc1",
        quality_tier="tier1_verified",
        sha256="b" * 64,
        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
        task_type="docstring_to_code",
        compile_verified=True,
        test_verified=False,
    )
    assert mod.deserialize_sft_record(mod.serialize_sft_record(sft)) == sft

    rl = RlvrTaskRecord(
        id="rl_1",
        repo_cluster_id="cl_rl",
        assigned_stage="rl",
        source_repo="acme/rl",
        source_version_or_sha="0.1.0",
        spdx_license="Apache-2.0",
        moonc_version="v1.0.0-rc1",
        quality_tier="tier1_verified",
        sha256="c" * 64,
        data_source="moonbit_corpus_rlvr",
        rl_subsplit="rl_train",
        prompt=[{"role": "user", "content": "solve"}],
        reward_model={"style": "rule", "ground_truth": {"task_id": "rl_1"}},
        scaffold_files={"moon.mod": 'name = "acme/rl"\n'},
        target_file="impl.mbt",
        public_tests='test "p" { assert_eq(1, 1) }',
        hidden_tests='test "h" { assert_eq(2, 2) }',
        expected_test_count=2,
        reference_solution="pub fn solve() -> Int { 1 }\n",
    )
    assert mod.deserialize_rlvr_record(mod.serialize_rlvr_record(rl)) == rl


def test_inference_mode_context_restores_use_cache_flags() -> None:
    class _Cfg:
        def __init__(self, val: bool) -> None:
            self.use_cache = val

    class _Base:
        def __init__(self) -> None:
            self.merged = False
            self.config = _Cfg(False)

    class _Model:
        def __init__(self) -> None:
            self.training = True
            self.is_gradient_checkpointing = True
            self.config = _Cfg(False)
            self.base_model = _Base()

        def gradient_checkpointing_disable(self) -> None:
            self.is_gradient_checkpointing = False

        def gradient_checkpointing_enable(self) -> None:
            self.is_gradient_checkpointing = True

        def eval(self) -> None:
            self.training = False

        def train(self) -> None:
            self.training = True

        def merge_adapter(self) -> None:
            self.base_model.merged = True

        def unmerge_adapter(self) -> None:
            self.base_model.merged = False

    m = _Model()
    with pytest.raises(RuntimeError):
        with HfPeftTrlProxyRunner._inference_mode_with_merged_adapter(m):
            assert m.config.use_cache is True
            assert m.base_model.config.use_cache is True
            raise RuntimeError("err")
    assert m.config.use_cache is False
    assert m.base_model.config.use_cache is False
    assert m.base_model.merged is False
    assert m.is_gradient_checkpointing is True
    assert m.training is True


def test_full_harvest_touched_files_are_utf8_without_bom_and_strict_lf() -> None:
    for rel in (
        "src/mbcorpus/ingest/github_repos.py",
        "src/mbcorpus/export/proxy_eval.py",
        "scripts/run_full_harvest.py",
        "tests/test_full_harvest.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}"
        assert b"\r" not in raw, f"CR in {rel}"
        raw.decode("utf-8", errors="strict")
