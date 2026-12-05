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
from mbcorpus.io_utils import normalize_file_in_place
from mbcorpus.quality.decontaminate import (
    CandidateFileInput,
    HoldoutCodeSnippet,
    HoldoutDecontamIndex,
    tokenize_moonbit_for_decontam,
)
from mbcorpus.quality.split_router import (
    RoutableCandidate,
    decontaminate_and_route,
    precompute_routing_features,
    route_candidates,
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

    impl_c, test_fc, test_bc, is_wasm, packed_mh = precompute_routing_features(
        (CandidateFileInput(rel_path="lib.mbt", content="pub fn f(x : Int) -> Int { x + 1 }\n"),)
    )
    s2_orig = {
        "candidate_id": "mc:acme/demo@0.1.0",
        "routable": RoutableCandidate(
            candidate_id="mc:acme/demo@0.1.0",
            module_or_repo="acme/demo",
            source_type="mooncakes",
            version_or_sha="0.1.0",
            files=(),
            impl_file_count=impl_c,
            test_file_count=test_fc,
            test_block_count=test_bc,
            is_wasm_self_contained=is_wasm,
            precomputed_minhash=packed_mh,
        ),
        "contaminated": False,
        "contaminated_rel_paths": [],
        "reasons": [],
        "decontam_dict": {"candidate_id": "mc:acme/demo@0.1.0", "contaminated": False},
    }
    s2_rt = mod.deserialize_stage2_result(mod.serialize_stage2_result(s2_orig))
    assert s2_rt["candidate_id"] == s2_orig["candidate_id"]
    assert s2_rt["routable"].impl_file_count == impl_c
    assert s2_rt["routable"].is_wasm_self_contained == is_wasm
    assert packed_mh is not None and s2_rt["routable"].precomputed_minhash is not None
    assert (s2_rt["routable"].precomputed_minhash[0] == packed_mh[0]).all()
    assert s2_rt["routable"].precomputed_minhash[1] == packed_mh[1]

    # Verify Stage 2 resilient wrapper retries transient OSError and fails closed on persistent OSError
    attempts = {"n": 0}

    def _flaky_eval(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise OSError("transient exFAT EINVAL")
        return s2_orig

    orig_eval = mod._evaluate_stage2_spec
    try:
        mod._evaluate_stage2_spec = _flaky_eval
        ok_res = mod._evaluate_stage2_spec_resilient(
            {"candidate_id": "mc:acme/demo@0.1.0"}, None, None, None, max_io_retries=3, retry_base_sec=0.0
        )
        assert ok_res["candidate_id"] == "mc:acme/demo@0.1.0"
        assert attempts["n"] == 2

        def _always_fail(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise OSError("persistent unreadable file")

        mod._evaluate_stage2_spec = _always_fail
        fail_res = mod._evaluate_stage2_spec_resilient(
            {
                "candidate_id": "mc:acme/bad@0.1.0",
                "module_or_repo": "acme/bad",
                "source_type": "mooncakes",
                "version_or_sha": "0.1.0",
                "repo_url": "",
                "author": "acme",
                "license_status": "permissive",
                "spdx_license": "MIT",
                "stage_lock": "auto",
            },
            None,
            None,
            None,
            max_io_retries=2,
            retry_base_sec=0.0,
        )
        assert fail_res["routable"].has_dangerous_hooks is True
        assert fail_res["reasons"] == ["io_error:OSError"]
    finally:
        mod._evaluate_stage2_spec = orig_eval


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


def test_parallel_decontaminate_and_route_bit_for_bit_parity() -> None:
    holdout = HoldoutCodeSnippet(
        benchmark="demo",
        task_id="demo/holdout_1",
        code=(
            "pub fn unique_holdout_algo(xs : Array[Int]) -> Int {\n"
            "  let mut acc = 1337\n"
            "  for x in xs {\n"
            "    if x > 42 {\n"
            "      acc = acc + x * 7\n"
            "    }\n"
            "  }\n"
            "  acc\n"
            "}\n"
        ),
        tests='test "h1" {\n  assert_eq(unique_holdout_algo([10, 50, 60]), 2107)\n}\n',
    )
    idx = HoldoutDecontamIndex.build(extra_snippets=[holdout], run_moon_fmt=False)

    candidates: list[RoutableCandidate] = []
    for i in range(10):
        if i == 0:
            code = holdout.code.replace("unique_holdout_algo", "renamed_fn")
        elif i in (1, 2):
            code = (
                "pub fn shared_fork_impl(n : Int) -> Int {\n"
                "  let mut s = 0\n"
                "  for k = 0; k < n; k = k + 1 { s = s + k * 3 }\n"
                "  s\n"
                "}\n"
                'test "t1" { assert_eq(shared_fork_impl(5), 30) }\n'
                'test "t2" { assert_eq(shared_fork_impl(6), 45) }\n'
            )
        else:
            code = (
                f"pub fn mod_fn_{i}(x : Int) -> Int {{ x + {i * 11 + 3} }}\n"
                f'test "ta_{i}" {{ assert_eq(mod_fn_{i}(1), {i * 11 + 4}) }}\n'
                f'test "tb_{i}" {{ assert_eq(mod_fn_{i}(2), {i * 11 + 5}) }}\n'
            )
        candidates.append(
            RoutableCandidate(
                candidate_id=f"mc:author{i}/pkg{i}@0.1.0",
                module_or_repo=f"author{i}/pkg{i}",
                source_type="mooncakes",
                version_or_sha="0.1.0",
                files=(CandidateFileInput(rel_path="lib.mbt", content=code),),
            )
        )

    d1, r1 = decontaminate_and_route(candidates, idx, max_workers=1)
    d2, r2 = decontaminate_and_route(candidates, idx, max_workers=2)

    assert [d.to_dict() for d in d1] == [d.to_dict() for d in d2]
    assert [r.to_row_dict() for r in r1.records] == [r.to_row_dict() for r in r2.records]
    assert r1.excluded == r2.excluded
    # Candidate 0 is contaminated by holdout; candidates 1 & 2 share the exact same cluster via MinHash LSH
    assert d2[0].contaminated is True
    by_id = {r.candidate_id: r for r in r2.records}
    assert by_id["mc:author1/pkg1@0.1.0"].repo_cluster_id == by_id["mc:author2/pkg2@0.1.0"].repo_cluster_id


def test_dollar_bar_multiline_string_decode_and_prefix_filter_parity() -> None:
    prefix_pad = "// " + ("x" * 4096) + "\n"
    src = (
        prefix_pad
        + 'pub fn greet() -> String {\n'
        + '  $|hello\\nworld\n'
        + '  $|line2\\t42\n'
        + '}\n'
    )
    toks = tokenize_moonbit_for_decontam(src)
    str_toks = [t for t in toks if t.kind == "STR"]
    assert len(str_toks) == 1
    assert str_toks[0].value == "hello\nworld\nline2\t42"

    holdout = HoldoutCodeSnippet(
        benchmark="demo",
        task_id="demo/holdout_prefix",
        code=(
            "pub fn check_sum(a : Int, b : Int) -> Int {\n"
            "  if a > b { return a * 19 + b }\n"
            "  b * 19 + a\n"
            "}\n"
        ),
        tests="",
    )
    idx = HoldoutDecontamIndex.build(extra_snippets=[holdout], run_moon_fmt=False)
    sample = holdout.code.replace("check_sum", "my_fn").replace("a", "p").replace("b", "q")
    fast_hits = idx.audit_code_text(sample, rel_path="sample.mbt")
    idx._alpha_prefix_indexed_kgram_count = -1
    fallback_hits = idx.audit_code_text(sample, rel_path="sample.mbt")
    assert [
        (h.reason, h.matched_benchmark_ids, h.candidate_rel_path) for h in fast_hits
    ] == [
        (h.reason, h.matched_benchmark_ids, h.candidate_rel_path) for h in fallback_hits
    ]
    assert len(fast_hits) == 1


def test_normalize_file_in_place_noop_on_clean_lf_and_rewrites_dirty(tmp_path: Path) -> None:
    clean_fp = tmp_path / "clean.mbt"
    clean_fp.write_bytes(b"pub fn ok() -> Int { 1 }\n")
    st_before = clean_fp.stat()
    out_clean = normalize_file_in_place(clean_fp)
    st_after = clean_fp.stat()
    assert out_clean == "pub fn ok() -> Int { 1 }\n"
    assert st_after.st_mtime_ns == st_before.st_mtime_ns
    assert st_after.st_ino == st_before.st_ino

    dirty_fp = tmp_path / "dirty.mbt"
    dirty_fp.write_bytes(b"\xef\xbb\xbfpub fn ok() -> Int {\r\n  1\r\n}\r\n")
    out_dirty = normalize_file_in_place(dirty_fp)
    assert out_dirty == "pub fn ok() -> Int {\n  1\n}\n"
    assert dirty_fp.read_bytes() == b"pub fn ok() -> Int {\n  1\n}\n"


def test_precompute_routing_features_matches_full_route_candidates() -> None:
    full_cands: list[RoutableCandidate] = []
    light_cands: list[RoutableCandidate] = []
    for i in range(6):
        files = (
            CandidateFileInput(
                rel_path="moon.mod",
                content=f'name = "acme/m{i}"\nversion = "0.1.0"\n',
            ),
            CandidateFileInput(
                rel_path="lib.mbt",
                content=(
                    f"pub fn calc_{i}(x : Int) -> Int {{ x * {i + 2} + 1 }}\n"
                    f'test "t1_{i}" {{ assert_eq(calc_{i}(2), {2 * (i + 2) + 1}) }}\n'
                    f'test "t2_{i}" {{ assert_eq(calc_{i}(3), {3 * (i + 2) + 1}) }}\n'
                ),
            ),
        )
        full_cands.append(
            RoutableCandidate(
                candidate_id=f"mc:acme/m{i}@0.1.0",
                module_or_repo=f"acme/m{i}",
                source_type="mooncakes",
                version_or_sha="0.1.0",
                files=files,
            )
        )
        impl_c, test_fc, test_bc, is_wasm, packed_mh = precompute_routing_features(files)
        light_cands.append(
            RoutableCandidate(
                candidate_id=f"mc:acme/m{i}@0.1.0",
                module_or_repo=f"acme/m{i}",
                source_type="mooncakes",
                version_or_sha="0.1.0",
                files=(),
                impl_file_count=impl_c,
                test_file_count=test_fc,
                test_block_count=test_bc,
                is_wasm_self_contained=is_wasm,
                precomputed_minhash=packed_mh,
            )
        )

    res_full = route_candidates(full_cands)
    res_light = route_candidates(light_cands)
    assert [r.to_row_dict() for r in res_full.records] == [r.to_row_dict() for r in res_light.records]
    assert res_full.cpt_cluster_ids == res_light.cpt_cluster_ids
    assert res_full.rl_cluster_ids == res_light.rl_cluster_ids


def test_cleanup_ephemeral_build_dirs_and_checkpoint_surrogate_safety(tmp_path: Path) -> None:
    import threading

    mod = _load_full_harvest_module()
    mod_dir = tmp_path / "sample_mod"
    (mod_dir / "_build" / "wasm").mkdir(parents=True)
    (mod_dir / "_build" / "wasm" / "out.wasm").write_bytes(b"\x00asm")
    (mod_dir / ".mooncakes" / "dep").mkdir(parents=True)
    (mod_dir / ".mooncakes" / "dep" / "lib.mbt").write_text("pub fn d() -> Int { 1 }\n", encoding="utf-8")
    (mod_dir / "lib.mbt").write_text("pub fn keep() -> Int { 2 }\n", encoding="utf-8")

    mod._cleanup_ephemeral_build_dirs(mod_dir)
    assert not (mod_dir / "_build").exists()
    assert not (mod_dir / ".mooncakes").exists()
    assert (mod_dir / "lib.mbt").is_file()

    ckpt = tmp_path / "ckpt.jsonl"
    mod._append_checkpoint_jsonl(
        ckpt,
        threading.Lock(),
        {"candidate_id": "mc:acme/sur@0.1.0", "text": "safe_\udc00_text"},
        retry_base_sec=0.0,
    )
    loaded = mod._load_checkpoint_jsonl(ckpt)
    assert "mc:acme/sur@0.1.0" in loaded


def test_filter_cpt_records_for_qa_drops_oversized_and_pack_leaks() -> None:
    mod = _load_full_harvest_module()
    holdout = HoldoutCodeSnippet(
        benchmark="demo",
        task_id="demo/pack_leak",
        code=(
            "pub fn secret_algo(xs : Array[Int]) -> Int {\n"
            "  let mut acc = 918273\n"
            "  for x in xs { if x > 13 { acc = acc + x * 5 } }\n"
            "  acc\n"
            "}\n"
        ),
        tests="",
    )
    idx = HoldoutDecontamIndex.build(extra_snippets=[holdout], run_moon_fmt=False)

    def _mk(rid: str, txt: str) -> CptCorpusRecord:
        return CptCorpusRecord(
            id=rid,
            repo_cluster_id="cl_1",
            assigned_stage="cpt",
            source_repo="acme/demo",
            source_version_or_sha="0.1.0",
            spdx_license="Apache-2.0",
            moonc_version="v1.0.0-rc1",
            quality_tier="tier1_verified",
            sha256="a" * 64,
            text=txt,
            doc_type="module_pack",
            fim_spans=(),
            token_count=20,
        )

    clean = _mk("cpt_clean", "// === File: lib.mbt ===\npub fn add(a : Int, b : Int) -> Int { a + b }\n")
    oversized = _mk("cpt_over", "// === File: pkg.generated.mbti ===\n" + ("x" * 1200) + "\n")
    leaked = _mk("cpt_leak", "// === File: lib.mbt ===\n" + holdout.code)

    kept, stats = mod._filter_cpt_records_for_qa([clean, oversized, leaked], idx, max_single_line_chars=1000)
    assert [r.id for r in kept] == ["cpt_clean"]
    assert stats == {"dropped_oversized_line": 1, "dropped_pack_decontam": 1}


def test_full_harvest_touched_files_are_utf8_without_bom_and_strict_lf() -> None:
    for rel in (
        "src/mbcorpus/io_utils.py",
        "src/mbcorpus/toolchain/module_runner.py",
        "src/mbcorpus/builders/sft_builder.py",
        "src/mbcorpus/ingest/github_repos.py",
        "src/mbcorpus/export/proxy_eval.py",
        "src/mbcorpus/quality/decontaminate.py",
        "src/mbcorpus/quality/split_router.py",
        "src/mbcorpus/quality/dedup.py",
        "scripts/run_full_harvest.py",
        "tests/test_full_harvest.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"BOM in {rel}"
        assert b"\r" not in raw, f"CR in {rel}"
        raw.decode("utf-8", errors="strict")
