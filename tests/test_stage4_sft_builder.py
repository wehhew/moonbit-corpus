"""Stage 4 SFT dataset builder tests (`sft_permissive`, Issue #9).

Verifies:
  1. Exact 34-byte `src/mbcorpus/builders/__init__.py` header & UTF-8 no-BOM LF hygiene.
  2. Hard split-isolation & permissive-license assertions (`rl_exclusive_cluster`,
     `cpt_only` stdlib, `docs_cc_by_sa` / `CC-BY-SA-4.0` ShareAlike, contaminated).
  3. Critical parameter-preservation rule (`.mbt` positional/labeled/optional/`raise`/`noraise`
     preserved; `.mbti` nameless signatures rejected and target-pruned in context).
  4. Gate 4 anti-pattern & legacy syntax scanner (`x? : Int?`, `x? : Option[T]`, `f!(...)`,
     `@internal` exposure, `abort`/`panic`/`.todo()` stubs).
  5. Pluggable `TranslationProvider` + `OpenAICompatibleTranslator` (`httpx.MockTransport`)
     + offline mock-pool mode when `moon` is absent.
  6. Live `moon` + `moonrun` integration across all 3 SFT pipelines (`docstring_to_code`,
     `compiler_repair` with real `moonc --output-json` diagnostics, `verified_translation`
     with zero-privilege `moon test --wasm-policy`), Zstd Parquet round-trip, and
     `verify_sft_records` negative tamper detection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import httpx
import polars as pl
import pytest

from mbcorpus.builders.sft_builder import (
    SFT_PERMISSIVE_ARROW_SCHEMA,
    CandidateTranslation,
    CompilerDiagnostic,
    OpenAICompatibleTranslator,
    SftCandidateInput,
    SftRecord,
    SynthesizedTranslationSpec,
    TranslationProvider,
    analyze_source_fallback,
    build_compiler_repair_pairs,
    build_docstring_to_code_pairs,
    build_sft_dataset,
    build_verified_translation_pairs,
    has_double_option_antipattern,
    has_legacy_bang_call,
    inject_llm_hallucination_mutations,
    prune_mbti_for_target,
    scan_sft_antipatterns,
    signature_preserves_parameter_names,
    validate_sft_routing_gate,
    verify_sft_records,
    write_sft_parquet,
)
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.decontaminate import (
    CandidateFileInput,
    HoldoutCodeSnippet,
    HoldoutDecontamIndex,
)
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.snippet_pool import SnippetEvalResult, SnippetSandboxPool

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _has_live_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_live_moon_toolchain()
requires_moon = pytest.mark.skipif(
    not HAS_MOON,
    reason="MoonBit `moon` / `moonrun` toolchain not installed on this runner",
)


def _make_routed_record(
    *,
    candidate_id: str = "cand_demo_01",
    module_or_repo: str = "acme/mathkit",
    version_or_sha: str = "0.2.1",
    repo_cluster_id: str = "cluster_aabbccddeeff",
    assigned_cluster: str = "cpt_cluster",
    allowed_stages: tuple[str, ...] = ("cpt", "sft"),
    rl_subsplit: str = "",
    license_status: str = "permissive",
    spdx_license: str = "Apache-2.0",
    stage_lock: str = "auto",
    quality_tier: str = "tier1_verified",
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=candidate_id,
        source_type="mooncakes",
        module_or_repo=module_or_repo,
        version_or_sha=version_or_sha,
        normalized_repo_url=f"https://github.com/{module_or_repo}",
        author=module_or_repo.split("/")[0],
        repo_cluster_id=repo_cluster_id,
        cluster_member_count=1,
        assigned_cluster=assigned_cluster,  # type: ignore[arg-type]
        allowed_stages=allowed_stages,
        rl_subsplit=rl_subsplit,  # type: ignore[arg-type]
        license_status=license_status,
        spdx_license=spdx_license,
        stage_lock=stage_lock,  # type: ignore[arg-type]
        quality_tier=quality_tier,
        impl_file_count=1,
        test_file_count=1,
        test_block_count=2,
        routing_reason="cpt_sft_permissive_pool",
    )


class _MockOfflinePool:
    """Pure-Python mock `SnippetSandboxPool` for testing Stage 4 logic without `moon`."""

    bridge = None

    def format_code(self, source: str) -> str:
        return source.lstrip("\ufeff").replace("\r\n", "\n").strip() + "\n"

    def check_snippet(
        self,
        impl_code: str,
        *,
        context_code: str = "",
        deny_warn: bool = True,
        run_tests_if_present: bool = False,
    ) -> tuple[bool, bool, list[CompilerDiagnostic], str]:
        combined = f"{context_code}\n{impl_code}"
        if (
            "=> Int" in impl_code
            or "assert_eq!(" in impl_code
            or "inspect!(" in impl_code
            or " : i32" in impl_code
            or "fn id[T](" in impl_code
            or ("raise " in impl_code and "raise" not in impl_code.split("{", 1)[0])
        ):
            diag = CompilerDiagnostic(
                error_code=3002,
                level="error",
                filename="impl.mbt",
                loc="1:1-1:10",
                message="Mock compiler error on broken snippet.",
                context="1 | " + impl_code.splitlines()[0],
            )
            return False, False, [diag], diag.message
        if deny_warn and "unused_var" in combined:
            wdiag = CompilerDiagnostic(
                error_code=2,
                level="error",
                filename="impl.mbt",
                loc="2:7-2:17",
                message="Error Warning (unused_value): Unused variable 'unused_var'",
            )
            return False, False, [wdiag], wdiag.message
        has_tests = 'test "' in impl_code or "test {" in impl_code
        return True, bool(run_tests_if_present and has_tests), [], ""

    def verify_submission(
        self,
        *,
        task_id: str,
        impl_code: str,
        test_code: str,
        test_filename: str = "eval_wbtest.mbt",
        scaffold_files: Mapping[str, str] | None = None,
        expected_test_count: int | None = None,
        enforce_anticheat: bool = True,
        deny_warn: bool = True,
    ) -> SnippetEvalResult:
        ok, _, _, err = self.check_snippet(impl_code, deny_warn=deny_warn)
        tests_ok = ok and ("WRONG_ANSWER" not in impl_code) and ("test" in test_code)
        return SnippetEvalResult(
            compile_passed=ok,
            tests_passed=tests_ok,
            anticheat_passed=True,
            timed_out=False,
            output_truncated=False,
            returncode=0 if tests_ok else 1,
            expected_test_count=1,
            executed_outline_count=1 if tests_ok else 0,
            reward=1.0 if tests_ok else 0.0,
            stderr=err,
        )


@pytest.fixture(scope="session")
def live_bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("moon/moonrun unavailable")
    b = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def live_pool(tmp_path_factory: pytest.TempPathFactory, live_bridge: MbtCoreBridge) -> SnippetSandboxPool:
    pool_dir = tmp_path_factory.mktemp("stage4_sft_pool")
    return SnippetSandboxPool(
        pool_dir=pool_dir,
        bridge=live_bridge,
        pool_size=1,
        test_timeout_sec=15.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
    )


# ---------------------------------------------------------------------------
# 1. Unconditional Package, Gate 1, Parameter-Preservation & Gate 4 Unit Tests
# ---------------------------------------------------------------------------


def test_builders_init_exact_34_bytes_and_no_bom_lf() -> None:
    init_path = WORKTREE_ROOT / "src" / "mbcorpus" / "builders" / "__init__.py"
    raw = init_path.read_bytes()
    assert raw == b'"""Stage 3-5 dataset builders."""\n'
    assert len(raw) == 34

    for rel in (
        "src/mbcorpus/builders/__init__.py",
        "src/mbcorpus/builders/sft_builder.py",
        "tests/test_stage4_sft_builder.py",
    ):
        data = (WORKTREE_ROOT / rel).read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf"), f"BOM found in {rel}"
        assert b"\r\n" not in data, f"CRLF found in {rel}"


def test_strict_split_and_license_gate_blocks_rl_stdlib_and_share_alike() -> None:
    mock_pool: Any = _MockOfflinePool()
    sample_files = {"lib.mbt": "/// Compute double.\npub fn dbl(x : Int) -> Int {\n  x * 2\n}\n"}

    # 1. Must block `rl_exclusive_cluster` 100%
    rl_cand = _make_routed_record(
        candidate_id="rl_pkg",
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
        rl_subsplit="rl_train",
    )
    with pytest.raises(ValueError, match="rl_exclusive_cluster|cpt_cluster"):
        validate_sft_routing_gate(rl_cand)
    with pytest.raises(ValueError, match="rl_exclusive_cluster|cpt_cluster"):
        build_docstring_to_code_pairs(rl_cand, sample_files, pool=mock_pool)
    with pytest.raises(ValueError, match="rl_exclusive_cluster|cpt_cluster"):
        build_compiler_repair_pairs(rl_cand, sample_files, pool=mock_pool)

    # 2. Must block `cpt_only` stdlib (`moonbitlang/core`)
    stdlib_cand = _make_routed_record(
        candidate_id="stdlib_core",
        module_or_repo="moonbitlang/core",
        assigned_cluster="cpt_cluster",
        allowed_stages=("cpt",),
        stage_lock="cpt_only",
    )
    with pytest.raises(ValueError, match="allowed_stages|stage_lock"):
        validate_sft_routing_gate(stdlib_cand)
    with pytest.raises(ValueError):
        build_docstring_to_code_pairs(stdlib_cand.to_row_dict(), sample_files, pool=mock_pool)

    # 3. Must block `share_alike` (`CC-BY-SA-4.0`) even if dict stages were forged
    cc_by_sa_dict = _make_routed_record(
        candidate_id="docs_sa",
        module_or_repo="moonbitlang/moonbit-docs",
        assigned_cluster="cpt_cluster",
        allowed_stages=("cpt", "sft"),
        license_status="share_alike",
        spdx_license="CC-BY-SA-4.0",
        stage_lock="auto",
    ).to_row_dict()
    with pytest.raises(ValueError, match="permissive|ShareAlike"):
        validate_sft_routing_gate(cc_by_sa_dict)

    # 4. Must block `SynthesizedTranslationSpec` with non-permissive or RL routing
    bad_spec = SynthesizedTranslationSpec(
        spec_id="bad_rl_spec",
        source_language="Python",
        source_code="def f(x): return x",
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
    )
    with pytest.raises(ValueError, match="cpt_cluster"):
        build_verified_translation_pairs(
            [bad_spec],
            provider=type("_P", (), {"translate": lambda self, p: CandidateTranslation("", "")})(),
            pool=mock_pool,
        )

    # 5. Valid `cpt_cluster` + `"sft" in allowed_stages` + `"permissive"` passes cleanly
    valid = _make_routed_record()
    prov = validate_sft_routing_gate(valid.to_row_dict())
    assert prov["repo_cluster_id"] == "cluster_aabbccddeeff"
    assert prov["spdx_license"] == "Apache-2.0"


def test_parameter_name_preservation_and_mbti_pruning() -> None:
    # `.mbt` source signatures preserve positional, labeled, optional, generic, and raise specs
    assert signature_preserves_parameter_names(
        "pub fn[T : Compare] clamp_scale(value : Int, divisor : Int, scale~ : Int = 2, offset? : Int, tag : T) -> Int raise MathError"
    )
    assert signature_preserves_parameter_names("pub fn Counter::reset(self : Counter) -> Unit noraise")
    assert signature_preserves_parameter_names("pub fn Counter::tick(self) -> Int")
    assert signature_preserves_parameter_names("pub fn zero_args() -> Bool")
    assert signature_preserves_parameter_names(
        "pub fn map_pair(pair : (Int, Int), f : (Int) -> String) -> (String, String)"
    )

    # `.mbti` parameter-erased signatures MUST be rejected
    assert not signature_preserves_parameter_names(
        "pub fn clamp_scale(Int, Int, scale~ : Int, offset? : Int) -> Int raise MathError"
    )
    assert not signature_preserves_parameter_names(
        "fn map_pair((Int, Int), (Int) -> String) -> (String, String)"
    )

    mbti_raw = (
        'package "acme/mathkit"\n\n'
        "pub(all) suberror MathError {\n  DivByZero\n}\n"
        "pub fn clamp_scale(\n  Int,\n  Int,\n  scale~ : Int,\n  offset? : Int,\n) -> Int raise MathError\n"
        "pub fn sibling_api(String) -> Int\n"
    )
    pruned = prune_mbti_for_target(mbti_raw, "clamp_scale")
    assert "clamp_scale" not in pruned
    assert "sibling_api(String) -> Int" in pruned

    # Verify offline `build_docstring_to_code_pairs` never leaks `.mbti` nameless target signature
    mbt_src = (
        "///|\n"
        "pub(all) suberror MathError {\n"
        "  DivByZero\n"
        "}\n\n"
        "///|\n"
        "/// Scale `value` by `scale`, divide by `divisor`, and add optional `offset`.\n"
        "pub fn clamp_scale(\n"
        "  value : Int,\n"
        "  divisor : Int,\n"
        "  scale~ : Int = 2,\n"
        "  offset? : Int,\n"
        ") -> Int raise MathError {\n"
        "  if divisor == 0 {\n"
        "    raise DivByZero\n"
        "  }\n"
        "  let base = value * scale / divisor\n"
        "  match offset {\n"
        "    Some(off) => base + off\n"
        "    None => base\n"
        "  }\n"
        "}\n"
    )
    mock_pool: Any = _MockOfflinePool()
    recs = build_docstring_to_code_pairs(
        _make_routed_record(),
        {"pkg.generated.mbti": mbti_raw, "math.mbt": mbt_src},
        pool=mock_pool,
        bridge=None,
        moonc_version="v1.0.0-rc1+3c0520448",
    )
    assert len(recs) == 1
    user_prompt = recs[0].messages[1]["content"]
    assert "value : Int" in user_prompt
    assert "divisor : Int" in user_prompt
    assert "scale~ : Int = 2" in user_prompt
    assert "offset? : Int" in user_prompt
    assert "raise MathError" in user_prompt
    assert "clamp_scale(\n  Int" not in user_prompt
    assert "clamp_scale(Int" not in user_prompt
    assert "sibling_api(String) -> Int" in user_prompt


def test_gate4_antipattern_scanner_catches_double_option_and_legacy_bang() -> None:
    # Double-Option misuse (`a? : T?` and `a? : Option[T]`)
    assert has_double_option_antipattern("pub fn bad1(x? : Int?) -> Int { 0 }")
    assert has_double_option_antipattern("pub fn bad2(opt_name? : Option[String]) -> Int { 0 }")
    assert has_double_option_antipattern("pub fn bad3(items? : Array[Int]?) -> Int { 0 }")
    assert has_double_option_antipattern("pub fn bad4(cfg? : @core.Option[Int]) -> Int { 0 }")

    # Idiomatic MoonBit 1.0 optional, labeled, and positional Option parameters MUST pass
    assert not has_double_option_antipattern("pub fn ok1(x? : Int) -> Int { x.unwrap_or(0) }")
    assert not has_double_option_antipattern("pub fn ok2(x~ : Int = 10) -> Int { x }")
    assert not has_double_option_antipattern("pub fn ok3(x : Int?) -> Int { x.unwrap_or(0) }")
    assert not has_double_option_antipattern(
        '/// Note: never write `x? : Int?` in MoonBit 1.0!\npub fn ok4(s : String) -> String { "x? : Int?" }'
    )

    # Pre-1.0 bang calls vs valid boolean negation
    assert has_legacy_bang_call("test { assert_eq!(1 + 1, 2) }")
    assert has_legacy_bang_call('test { inspect!(42, content="42") }')
    assert has_legacy_bang_call("pub fn caller(x : Int) -> Int { parse_num!(x) }")
    assert not has_legacy_bang_call("pub fn inv(flag : Bool) -> Bool { if !(flag) { true } else { !(false) } }")
    assert not has_legacy_bang_call('pub fn lit() -> String { "assert_eq!(1, 1)" }')

    # Full `scan_sft_antipatterns` check
    scan_internal = scan_sft_antipatterns(
        "pub fn leak(x : @pkg/internal.Secret) -> Int { 1 }",
        bridge=None,
        check_internal_exposure=True,
    )
    assert not scan_internal.passed
    assert scan_internal.has_internal_type_exposure

    scan_stub = scan_sft_antipatterns(
        'pub fn unimplemented_fn(x : Int) -> Int { abort("todo") }',
        bridge=None,
    )
    assert not scan_stub.passed
    assert scan_stub.has_abort_or_panic_stub


def test_llm_hallucination_mutators_and_fallback_analyzer() -> None:
    clean_src = (
        "///|\n"
        "pub(all) suberror DivErr {\n"
        "  DivZero\n"
        "}\n\n"
        "///|\n"
        "/// Generic checked sum.\n"
        "pub fn[T : Show] checked_div(a : Int, b : Int, tag : T) -> Int raise DivErr {\n"
        "  let _ = tag.to_string()\n"
        "  if b == 0 {\n"
        "    raise DivZero\n"
        "  }\n"
        "  let mut acc = 0\n"
        "  acc = a / b\n"
        "  acc\n"
        "}\n"
    )
    ana = analyze_source_fallback("div.mbt", clean_src)
    fn_syms = [s for s in ana["symbols"] if s["kind"] == "fn"]
    assert len(fn_syms) == 1
    assert fn_syms[0]["name"] == "checked_div"
    assert fn_syms[0]["has_raise"] is True
    assert "Generic checked sum." in fn_syms[0]["docstring"]

    muts = dict((kind, src) for src, kind in inject_llm_hallucination_mutations(clean_src))
    assert "missing_raise_in_signature" in muts
    assert "raise DivErr" not in muts["missing_raise_in_signature"].split("{", 2)[1]
    assert "rust_primitive_type" in muts
    assert ": i32" in muts["rust_primitive_type"]
    assert "legacy_generic_fn_order" in muts
    assert "pub fn checked_div[T : Show](" in muts["legacy_generic_fn_order"]


def test_openai_compatible_translator_with_httpx_mock_transport() -> None:
    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "model": body.get("model"),
                "messages": body.get("messages"),
            }
        )
        if "json_mode_spec" in body["messages"][1]["content"]:
            reply = json.dumps(
                {
                    "impl_code": "pub fn clamp_nonneg(x : Int) -> Int {\n  if x < 0 { 0 } else { x }\n}\n",
                    "test_code": 'test "clamp" {\n  assert_eq(clamp_nonneg(-5), 0)\n  assert_eq(clamp_nonneg(7), 7)\n}\n',
                    "explanation": "Use an `if` expression to clamp negative integers to `0`.",
                }
            )
        else:
            reply = (
                "Translated using iterative Euclidean remainder loop.\n\n"
                "```moonbit\n"
                "pub fn gcd(a : Int, b : Int) -> Int {\n"
                "  let mut x = if a < 0 { -a } else { a }\n"
                "  let mut y = if b < 0 { -b } else { b }\n"
                "  while y != 0 {\n"
                "    let r = x % y\n"
                "    x = y\n"
                "    y = r\n"
                "  }\n"
                "  x\n"
                "}\n"
                "```\n\n"
                "```moonbit\n"
                'test "gcd" {\n'
                "  assert_eq(gcd(48, 18), 6)\n"
                "}\n"
                "```"
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": reply}}]},
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    translator = OpenAICompatibleTranslator(
        base_url="https://mock.llm.local/v1/",
        model="moonbit-translator-test",
        api_key="test-token-xyz",
        client=mock_client,
    )
    assert isinstance(translator, TranslationProvider)

    spec_json = SynthesizedTranslationSpec(
        spec_id="s1",
        source_language="Python",
        source_code="def json_mode_spec(x: int) -> int:\n    return max(0, x)\n",
        target_signature_hint="pub fn clamp_nonneg(x : Int) -> Int",
    )
    cand1 = translator.translate(spec_json)
    assert "pub fn clamp_nonneg(x : Int) -> Int" in cand1.impl_code
    assert "assert_eq(clamp_nonneg(-5), 0)" in cand1.test_code
    assert "clamp negative integers" in cand1.explanation
    assert captured_requests[0]["url"] == "https://mock.llm.local/v1/chat/completions"
    assert captured_requests[0]["auth"] == "Bearer test-token-xyz"
    assert captured_requests[0]["model"] == "moonbit-translator-test"

    spec_md = SynthesizedTranslationSpec(
        spec_id="s2",
        source_language="Rust",
        source_code="pub fn gcd(a: i32, b: i32) -> i32 { ... }",
    )
    cand2 = translator.translate(spec_md)
    assert "pub fn gcd(a : Int, b : Int) -> Int" in cand2.impl_code
    assert "test" not in cand2.impl_code
    assert "assert_eq(gcd(48, 18), 6)" in cand2.test_code
    assert "Euclidean" in cand2.explanation


def test_sft_record_schema_invariants_and_zstd_parquet_roundtrip(tmp_path: Path) -> None:
    mock_pool: Any = _MockOfflinePool()
    routed = _make_routed_record()

    # Invariant checks on `SftRecord`
    with pytest.raises(ValueError, match="compile_verified=True"):
        SftRecord(
            id="bad_1",
            repo_cluster_id="cluster_1",
            assigned_stage="sft",
            source_repo="acme/pkg",
            source_version_or_sha="0.1.0",
            spdx_license="MIT",
            moonc_version="v1.0.0-rc1+3c0520448",
            quality_tier="tier1_verified",
            sha256="0" * 64,
            messages=[{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
            task_type="docstring_to_code",
            compile_verified=False,
            test_verified=False,
        )

    with pytest.raises(ValueError, match="test_verified=True"):
        SftRecord(
            id="bad_2",
            repo_cluster_id="cluster_1",
            assigned_stage="sft",
            source_repo="acme/pkg",
            source_version_or_sha="0.1.0",
            spdx_license="MIT",
            moonc_version="v1.0.0-rc1+3c0520448",
            quality_tier="tier1_verified",
            sha256="1" * 64,
            messages=[{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
            task_type="verified_translation",
            compile_verified=True,
            test_verified=False,
        )

    # Full offline mock build + Parquet export + verify_sft_records
    spec = SynthesizedTranslationSpec(
        spec_id="py_abs",
        source_language="Python",
        source_code="def abs_val(x: int) -> int:\n    return -x if x < 0 else x\n",
    )
    provider = type(
        "_OfflineProv",
        (),
        {
            "translate": lambda self, p: CandidateTranslation(
                impl_code="///|\npub fn abs_val(x : Int) -> Int {\n  if x < 0 { -x } else { x }\n}\n",
                test_code='///|\ntest "abs" {\n  assert_eq(abs_val(-3), 3)\n}\n',
                explanation="Negate negative inputs.",
            )
        },
    )()

    pq_path = tmp_path / "sft_permissive.parquet"
    all_recs = build_sft_dataset(
        [
            SftCandidateInput(
                routing=routed,
                files={
                    "math.mbt": (
                        "///|\n"
                        "/// Compute cumulative sum from 1 to `n`.\n"
                        "pub fn sum_to(n : Int) -> Int {\n"
                        "  let mut total = 0\n"
                        "  for i in 1..<=n {\n"
                        "    total = total + i\n"
                        "  }\n"
                        "  total\n"
                        "}\n"
                    )
                },
            )
        ],
        pool=mock_pool,
        translation_specs=[spec],
        translation_provider=provider,
        moonc_version="v1.0.0-rc1+3c0520448",
        parquet_output_path=pq_path,
    )
    assert len(all_recs) >= 3  # docstring_to_code + compiler_repair + verified_translation
    assert pq_path.is_file()

    expected_cols = {
        "id",
        "repo_cluster_id",
        "assigned_stage",
        "source_repo",
        "source_version_or_sha",
        "spdx_license",
        "moonc_version",
        "quality_tier",
        "sha256",
        "messages",
        "task_type",
        "compile_verified",
        "test_verified",
    }
    for r in all_recs:
        d = r.to_dict()
        assert set(d.keys()) == expected_cols
        assert d["assigned_stage"] == "sft"
        assert d["compile_verified"] is True

    df = pl.read_parquet(pq_path)
    assert set(df.columns) == expected_cols
    assert df.height == len(all_recs)
    assert set(df["task_type"].to_list()) == {
        "docstring_to_code",
        "compiler_repair",
        "verified_translation",
    }

    out_empty = write_sft_parquet([], tmp_path / "empty_sft.parquet")
    assert pl.read_parquet(out_empty).schema.names() == SFT_PERMISSIVE_ARROW_SCHEMA.names


# ---------------------------------------------------------------------------
# 2. Live `moon` + `moonrun` Toolchain End-to-End Integration Tests
# ---------------------------------------------------------------------------


@requires_moon
def test_live_pipeline_a_docstring_to_code_zero_warning_and_gate4(
    live_pool: SnippetSandboxPool,
    live_bridge: MbtCoreBridge,
) -> None:
    routed = _make_routed_record(
        candidate_id="live_doc2code",
        module_or_repo="acme/calc",
        version_or_sha="1.0.0",
    )

    mbti_content = (
        'package "acme/calc"\n\n'
        "pub suberror CalcError {\n"
        "  DivByZero\n"
        "  Overflow\n"
        "}\n"
        "pub fn clamp_scale(Int, Int, scale~ : Int, offset? : Int) -> Int raise CalcError\n"
        "pub fn[T : Compare] max_item(T, T) -> T\n"
        "pub fn unrelated_pkg_helper(String) -> Bool\n"
    )

    mbt_content = (
        "///|\n"
        "pub suberror CalcError {\n"
        "  DivByZero\n"
        "  Overflow\n"
        "}\n\n"
        "///|\n"
        "/// Scale `value` by `scale`, divide by `divisor` (raising `DivByZero` on 0), and add `offset`.\n"
        "pub fn clamp_scale(\n"
        "  value : Int,\n"
        "  divisor : Int,\n"
        "  scale~ : Int = 2,\n"
        "  offset? : Int,\n"
        ") -> Int raise CalcError {\n"
        "  if divisor == 0 {\n"
        "    raise DivByZero\n"
        "  }\n"
        "  let base = value * scale / divisor\n"
        "  match offset {\n"
        "    Some(off) => base + off\n"
        "    None => base\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "/// Return the larger of `lhs` and `rhs` without raising any error.\n"
        "pub fn[T : Compare] max_item(lhs : T, rhs : T) -> T noraise {\n"
        "  if lhs >= rhs {\n"
        "    lhs\n"
        "  } else {\n"
        "    rhs\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "/// Compute sum of squares of `x` and `y` (private helper promoted to `pub fn`).\n"
        "fn sum_squares(x : Int, y : Int) -> Int {\n"
        "  x * x + y * y\n"
        "}\n\n"
        "///|\n"
        "/// Must be rejected: double-Option `opt? : Int?` antipattern.\n"
        "pub fn bad_double_opt_1(opt? : Int?) -> Int {\n"
        "  match opt {\n"
        "    Some(Some(v)) => v\n"
        "    _ => 0\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "/// Must be rejected: explicit `opt? : Option[Int]` double-Option antipattern.\n"
        "pub fn bad_double_opt_2(opt? : Option[Int]) -> Int {\n"
        "  match opt {\n"
        "    Some(Some(v)) => v\n"
        "    _ => 0\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "/// Must be rejected by `moon check --deny-warn`: unused variable warning.\n"
        "pub fn bad_unused_local(x : Int) -> Int {\n"
        "  let unused_local = 99\n"
        "  x + 1\n"
        "}\n\n"
        "///|\n"
        "/// Must be rejected: deprecated symbol.\n"
        '#deprecated("Use clamp_scale instead")\n'
        "pub fn old_api(x : Int) -> Int {\n"
        "  x\n"
        "}\n\n"
        "///|\n"
        "/// Must be rejected: abort stub.\n"
        "pub fn stub_api(x : Int) -> Int {\n"
        '  abort("todo")\n'
        "}\n"
    )

    recs = build_docstring_to_code_pairs(
        routed,
        [
            CandidateFileInput(rel_path="pkg.generated.mbti", content=mbti_content),
            CandidateFileInput(rel_path="calc.mbt", content=mbt_content),
        ],
        pool=live_pool,
        bridge=live_bridge,
    )

    assert len(recs) == 3
    all_user_prompts = "\n".join(r.messages[1]["content"] for r in recs)
    all_assistant_replies = "\n".join(r.messages[2]["content"] for r in recs)

    assert "value : Int" in all_user_prompts
    assert "divisor : Int" in all_user_prompts
    assert "scale~ : Int = 2" in all_user_prompts
    assert "offset? : Int" in all_user_prompts
    assert "raise CalcError" in all_user_prompts
    assert "lhs : T, rhs : T" in all_user_prompts
    assert "noraise" in all_user_prompts
    assert "pub fn sum_squares(x : Int, y : Int) -> Int" in all_user_prompts

    # Each record's own target `.mbti` nameless signature was pruned while keeping `unrelated_pkg_helper`
    clamp_rec = [r for r in recs if "clamp_scale" in r.messages[2]["content"]][0]
    max_rec = [r for r in recs if "max_item" in r.messages[2]["content"]][0]
    assert "clamp_scale(Int, Int" not in clamp_rec.messages[1]["content"]
    assert "max_item(T, T)" not in max_rec.messages[1]["content"]
    assert "unrelated_pkg_helper(String) -> Bool" in clamp_rec.messages[1]["content"]

    # Zero rejected functions leaked
    for banned in ("bad_double_opt_1", "bad_double_opt_2", "bad_unused_local", "old_api", "stub_api"):
        assert banned not in all_assistant_replies

    summary = verify_sft_records(recs, live_pool)
    assert summary["verified_records"] == 3
    assert summary["zero_warning_compile_rate"] == 1.0
    assert summary["double_option_count"] == 0
    assert summary["legacy_bang_count"] == 0


@requires_moon
def test_live_pipeline_b_compiler_repair_legacy_and_controlled_mutations(
    live_pool: SnippetSandboxPool,
    live_bridge: MbtCoreBridge,
) -> None:
    routed = _make_routed_record(
        candidate_id="live_repair",
        module_or_repo="acme/repair_demo",
        version_or_sha="0.4.0",
    )

    # 1. Pre-1.0 legacy snippet with `fn pair_eq[T : Eq](...)` and `assert_eq!` / `inspect!`
    legacy_file = CandidateFileInput(
        rel_path="legacy_pair.mbt",
        content=(
            "///|\n"
            "pub fn pair_eq[T : Eq](lhs : T, rhs : T) -> Bool {\n"
            "  lhs == rhs\n"
            "}\n\n"
            "///|\n"
            'test "legacy_assertions" {\n'
            "  assert_eq!(pair_eq(3, 3), true)\n"
            '  inspect!(pair_eq(3, 4), content="false")\n'
            "}\n"
        ),
    )

    # 2. Clean MoonBit 1.0 snippet exercising `MbtCoreBridge.mutate_error` + LLM hallucination mutators
    clean_file = CandidateFileInput(
        rel_path="checked_acc.mbt",
        content=(
            "///|\n"
            "pub(all) suberror AccError {\n"
            "  NegativeStep\n"
            "}\n\n"
            "///|\n"
            "pub fn[T : Show] accumulate_steps(limit : Int, step : Int, label : T) -> Int raise AccError {\n"
            "  let _ = label.to_string()\n"
            "  if step <= 0 {\n"
            "    raise NegativeStep\n"
            "  }\n"
            "  let mut acc = 0\n"
            "  let mut cur = 0\n"
            "  while cur < limit {\n"
            "    acc = acc + step\n"
            "    cur = cur + 1\n"
            "  }\n"
            "  acc\n"
            "}\n"
        ),
    )

    recs = build_compiler_repair_pairs(
        routed,
        [legacy_file, clean_file],
        pool=live_pool,
        bridge=live_bridge,
        max_mutations_per_file=6,
    )

    # Expect 1 real legacy migration pair + multiple controlled error mutation pairs
    assert len(recs) >= 5
    legacy_recs = [r for r in recs if r.quality_tier == "tier2_migrated"]
    assert len(legacy_recs) == 1
    leg = legacy_recs[0]
    assert leg.compile_verified is True
    assert leg.test_verified is True  # Contains a real `test` block verified by `moon test`!
    assert "E3002" in leg.messages[1]["content"]
    assert "AppData" not in leg.messages[1]["content"]  # Host temp path stripped!
    assert "pub fn[T : Eq] pair_eq" in leg.messages[2]["content"]
    assert "assert_eq!(" not in leg.messages[2]["content"]
    assert "inspect!(" not in leg.messages[2]["content"]

    all_diag_prompts = "\n".join(r.messages[1]["content"] for r in recs)
    # Real `moonc` error codes captured from controlled mutations (fat arrow / missing mut / missing raise)
    assert any(code in all_diag_prompts for code in ("E4087", "E4122", "E3002", "E4074"))

    summary = verify_sft_records(recs, live_pool)
    assert summary["verified_records"] == len(recs)
    assert summary["task_type_counts"]["compiler_repair"] == len(recs)


@requires_moon
def test_live_pipeline_c_verified_translation_gates_bad_tests_antipatterns_and_decontam(
    live_pool: SnippetSandboxPool,
    live_bridge: MbtCoreBridge,
) -> None:
    holdout_secret = (
        "pub fn secret_benchmark_poly(z : Int) -> Int {\n"
        "  let a = z * 17 + 31\n"
        "  let b = a ^ (z + 97)\n"
        "  let c = b * 13 - 7\n"
        "  if c % 2 == 0 { c / 2 } else { c * 3 + 1 }\n"
        "}\n"
    )
    decontam_idx = HoldoutDecontamIndex.build(
        extra_snippets=[
            HoldoutCodeSnippet(
                task_id="holdout/poly_01",
                benchmark="mceval_hard",
                code=holdout_secret,
                tests='test {\n  assert_eq(secret_benchmark_poly(19), 99991)\n}\n',
            )
        ],
        run_moon_fmt=False,
    )

    responses_by_spec: dict[str, dict[str, str]] = {
        "good_binsearch": {
            "impl_code": (
                "///|\n"
                "pub fn binary_search(sorted : Array[Int], target : Int) -> Int {\n"
                "  let mut lo = 0\n"
                "  let mut hi = sorted.length() - 1\n"
                "  while lo <= hi {\n"
                "    let mid = lo + (hi - lo) / 2\n"
                "    let v = sorted[mid]\n"
                "    if v == target {\n"
                "      return mid\n"
                "    } else if v < target {\n"
                "      lo = mid + 1\n"
                "    } else {\n"
                "      hi = mid - 1\n"
                "    }\n"
                "  }\n"
                "  -1\n"
                "}\n"
            ),
            "test_code": (
                "///|\n"
                'test "binary_search_cases" {\n'
                "  assert_eq(binary_search([1, 3, 5, 7, 9], 7), 3)\n"
                "  assert_eq(binary_search([1, 3, 5, 7, 9], 2), -1)\n"
                "  assert_eq(binary_search([], 1), -1)\n"
                "}\n"
            ),
            "explanation": "Standard iterative binary search returning `-1` when absent.",
        },
        "compiles_but_fails_tests": {
            "impl_code": (
                "///|\n"
                "pub fn factorial(n : Int) -> Int {\n"
                "  n + 1\n"
                "}\n"
            ),
            "test_code": (
                "///|\n"
                'test "fact" {\n'
                "  assert_eq(factorial(5), 120)\n"
                "}\n"
            ),
            "explanation": "Wrong implementation that compiles cleanly.",
        },
        "double_option_antipattern": {
            "impl_code": (
                "///|\n"
                "pub fn step_add(x : Int, step? : Int?) -> Int {\n"
                "  match step {\n"
                "    Some(Some(s)) => x + s\n"
                "    _ => x + 1\n"
                "  }\n"
                "}\n"
            ),
            "test_code": (
                "///|\n"
                'test "step" {\n'
                "  assert_eq(step_add(5), 6)\n"
                "}\n"
            ),
            "explanation": "Uses banned double-Option parameter.",
        },
        "leaked_holdout": {
            "impl_code": holdout_secret,
            "test_code": 'test "h" {\n  assert_eq(secret_benchmark_poly(0), 241)\n}\n',
            "explanation": "Contaminated by holdout benchmark.",
        },
    }

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_txt = body["messages"][1]["content"]
        for key, payload in responses_by_spec.items():
            if key in user_txt:
                return httpx.Response(
                    200,
                    json={"choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}]},
                )
        raise AssertionError(f"Unexpected translation prompt: {user_txt}")

    translator = OpenAICompatibleTranslator(
        base_url="https://mock.translator.local/v1",
        model="mock-moonbit-1.0",
        api_key="k",
        client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
    )

    specs = [
        SynthesizedTranslationSpec(
            spec_id="good_binsearch",
            source_language="Python",
            source_code="def good_binsearch(sorted_arr, target): ...",
            target_signature_hint="pub fn binary_search(sorted : Array[Int], target : Int) -> Int",
        ),
        SynthesizedTranslationSpec(
            spec_id="compiles_but_fails_tests",
            source_language="Python",
            source_code="def compiles_but_fails_tests(n): ...",
        ),
        SynthesizedTranslationSpec(
            spec_id="double_option_antipattern",
            source_language="Python",
            source_code="def double_option_antipattern(x, step=None): ...",
        ),
        SynthesizedTranslationSpec(
            spec_id="leaked_holdout",
            source_language="Python",
            source_code="def leaked_holdout(z): ...",
        ),
    ]

    recs = build_verified_translation_pairs(
        specs,
        translator,
        pool=live_pool,
        bridge=live_bridge,
        decontam_index=decontam_idx,
    )

    # ONLY `good_binsearch` may pass all 4 gates (decontam + Gate 4 + `moon check --deny-warn` + `moon test`)!
    assert len(recs) == 1
    rec = recs[0]
    assert rec.task_type == "verified_translation"
    assert rec.compile_verified is True
    assert rec.test_verified is True
    assert "pub fn binary_search(" in rec.messages[2]["content"]
    assert "sorted : Array[Int" in rec.messages[2]["content"]
    assert "target : Int" in rec.messages[2]["content"]
    assert "test " not in rec.messages[2]["content"]

    summary = verify_sft_records(recs, live_pool)
    assert summary["verified_records"] == 1
    assert summary["task_type_counts"]["verified_translation"] == 1


@requires_moon
def test_live_verify_sft_records_rejects_tampered_warnings_bangs_and_double_option(
    live_pool: SnippetSandboxPool,
) -> None:
    def _tampered_dict(assistant_code: str) -> dict[str, Any]:
        return {
            "id": "sft_tampered_01",
            "repo_cluster_id": "cluster_tamper",
            "assigned_stage": "sft",
            "source_repo": "acme/tamper",
            "source_version_or_sha": "0.1.0",
            "spdx_license": "MIT",
            "moonc_version": "v1.0.0-rc1+3c0520448",
            "quality_tier": "tier1_verified",
            "sha256": "a" * 64,
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "implement f"},
                {"role": "assistant", "content": f"```moonbit\n{assistant_code}\n```"},
            ],
            "task_type": "docstring_to_code",
            "compile_verified": True,
            "test_verified": False,
        }

    # 1. Unused variable warning fails `verify_sft_records` under `moon check --deny-warn`
    with pytest.raises(AssertionError, match="deny-warn|unused"):
        verify_sft_records(
            [_tampered_dict("pub fn f(x : Int) -> Int {\n  let unused_tmp = 1\n  x\n}")],
            live_pool,
        )

    # 2. Double-Option antipattern fails `verify_sft_records`
    with pytest.raises(AssertionError, match="double-Option"):
        verify_sft_records(
            [_tampered_dict("pub fn f(x? : Int?) -> Int {\n  let _ = x\n  0\n}")],
            live_pool,
        )

    # 3. Legacy `f!(...)` bang call fails `verify_sft_records`
    with pytest.raises(AssertionError, match="legacy bang"):
        verify_sft_records(
            [_tampered_dict("pub fn f(x : Int) -> Int {\n  helper!(x)\n}")],
            live_pool,
        )


class _FakeNdarray:
    def __init__(self, items: list) -> None:
        self._items = list(items)

    def tolist(self) -> list:
        return list(self._items)

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous")


def test_audit_regressions_generic_method_mbti_pruning_and_ndarray_containers() -> None:
    from mbcorpus.builders.sft_builder import prune_mbti_for_target, validate_sft_routing_gate

    mbti = (
        "package \"acme/box\"\n\n"
        "// Types and methods\n"
        "pub struct Box[T] {\n  val : T\n}\n"
        "pub fn[T] Box[T]::unbox(Box[T]) -> T\n"
        "pub fn[T] Box::map_box[U](Box[T], (T) -> U) -> Box[U]\n"
        "pub fn helper_keep(Int) -> Int\n"
    )
    # Even when `sym_name` from AST analyzer omits `Box::` (`"unbox"`), `target_signature` strips `Box[T]::unbox`!
    pruned1 = prune_mbti_for_target(
        mbti,
        "unbox",
        target_signature="pub fn[T] Box::unbox(self : Box[T]) -> T",
    )
    assert "unbox" not in pruned1
    assert "helper_keep" in pruned1

    pruned2 = prune_mbti_for_target(
        mbti,
        "[T] Box::map_box",
        target_signature="pub fn[T, U] Box::map_box(self : Box[T], f : (T) -> U) -> Box[U]",
    )
    assert "map_box" not in pruned2
    assert "helper_keep" in pruned2

    prov = validate_sft_routing_gate(
        {
            "candidate_id": "mc:acme/box@0.1.0",
            "module_or_repo": "acme/box",
            "assigned_cluster": "cpt_cluster",
            "allowed_stages": _FakeNdarray(["cpt", "sft"]),
            "license_status": "permissive",
            "spdx_license": "MIT",
            "stage_lock": "auto",
            "repo_cluster_id": "cluster_box123456789",
        }
    )
    assert prov["repo_cluster_id"] == "cluster_box123456789"


def test_grok_review_regressions_receiver_generics_manifest_and_legacy_try_q(tmp_path: Path) -> None:
    # 1. `signature_preserves_parameter_names` MUST accept `Type[T]::method` with named params
    #    and MUST STILL reject `.mbti` parameter-erased `Type[T]::method(Type[T])`!
    assert signature_preserves_parameter_names(
        "pub fn[T] Box[T]::unbox(self : Box[T]) -> T"
    )
    assert signature_preserves_parameter_names(
        "pub fn[K, V] Map[K, V]::get(self : Map[K, V], key : K) -> V?"
    )
    assert signature_preserves_parameter_names(
        "pub fn Box::unbox[T](self : Box[T]) -> T"
    )
    assert not signature_preserves_parameter_names(
        "pub fn Box[T]::unbox(Box[T]) -> T"
    )
    assert not signature_preserves_parameter_names(
        "pub fn[T] Box[T]::unbox(Box[T]) -> T"
    )
    assert not signature_preserves_parameter_names(
        "pub fn[K, V] Map[K, V]::get(Map[K, V], K) -> V?"
    )

    # 2. End-to-end `build_docstring_to_code_pairs` on `pub fn[T] Box[T]::unbox(self : Box[T]) -> T`
    #    must emit the SFT pair (NOT drop it!) and strip `Box[T]::unbox(Box[T])` from `.mbti` context.
    box_mbti = (
        'package "acme/box"\n\n'
        "pub struct Box[T] {\n  val : T\n}\n"
        "pub fn[T] Box[T]::unbox(Box[T]) -> T\n"
        "pub fn[T] Box[T]::peek(Box[T]) -> T\n"
    )
    box_mbt = (
        "///|\n"
        "pub struct Box[T] {\n  val : T\n}\n\n"
        "///|\n"
        "/// Extract the inner value stored in `self`.\n"
        "pub fn[T] Box[T]::unbox(self : Box[T]) -> T {\n"
        "  self.val\n"
        "}\n"
    )
    mock_pool: Any = _MockOfflinePool()
    recs = build_docstring_to_code_pairs(
        _make_routed_record(candidate_id="box_cand", module_or_repo="acme/box"),
        {"pkg.generated.mbti": box_mbti, "box.mbt": box_mbt},
        pool=mock_pool,
        bridge=None,
        moonc_version="v1.0.0-rc1+3c0520448",
    )
    assert len(recs) == 1
    prompt_txt = recs[0].messages[1]["content"]
    assert "pub fn[T] Box[T]::unbox(self : Box[T]) -> T" in prompt_txt
    assert "Box[T]::unbox(Box[T])" not in prompt_txt
    assert "Box[T]::peek(Box[T])" in prompt_txt

    # 3. Static `f?(...)` legacy Result-call syntax detection vs valid 1.0 `try? (...)`
    assert has_legacy_bang_call("pub fn f(s : String) -> Result[Int, Error] { parse_int?(s) }")
    assert not has_legacy_bang_call("pub fn f(s : String) -> Result[Int, Error] { try? (parse_int(s)) }")

    # 4. Empty `spdx_license` rejected by `validate_sft_routing_gate`
    for bad_spdx in ("", "  ", "UNKNOWN", "NOASSERTION"):
        with pytest.raises(ValueError, match="spdx_license"):
            validate_sft_routing_gate(
                _make_routed_record(spdx_license=bad_spdx).to_row_dict()
            )

    # 5. `build_sft_dataset(..., parquet_output_path=...)` writes both Parquet and `sft_manifest.json`
    pq_path = tmp_path / "sft_permissive" / "train.parquet"
    built = build_sft_dataset(
        [SftCandidateInput(routing=_make_routed_record(), files={"box.mbt": box_mbt, "pkg.generated.mbti": box_mbti})],
        pool=mock_pool,
        bridge=None,
        moonc_version="v1.0.0-rc1+3c0520448",
        parquet_output_path=pq_path,
    )
    assert len(built) >= 1
    assert pq_path.is_file()
    manifest_path = pq_path.parent / "sft_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stage"] == "sft"
    assert manifest["total_records"] == len(built)
    assert "sft_hygiene_stats" in manifest


def test_build_compiler_repair_pairs_excludes_test_files_and_supports_multiturn_verify() -> None:
    mock_pool: Any = _MockOfflinePool()
    routed = _make_routed_record()

    # `_is_test_or_deprecated_path` guard MUST block `*_test.mbt` / `*_wbtest.mbt` from `files`
    test_only_recs = build_compiler_repair_pairs(
        routed,
        {
            "math_test.mbt": 'test "t" {\n  assert_eq(1 + 1, 2)\n}\n',
            "math_wbtest.mbt": 'test "wb" {\n  assert_eq(2 + 2, 4)\n}\n',
        },
        pool=mock_pool,
        bridge=None,
    )
    assert test_only_recs == []

    # 5-turn `compiler_repair` with broken Turn-1 assistant (`=> Int`) and clean final Turn-3
    # assistant MUST pass `verify_sft_records` because only `messages[-1]` is compiled.
    five_turn = {
        "id": "sft_mt_offline_01",
        "repo_cluster_id": "cluster_aabbccddeeff",
        "assigned_stage": "sft",
        "source_repo": "acme/mathkit",
        "source_version_or_sha": "0.2.1",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc1+3c0520448",
        "quality_tier": "tier1_verified",
        "sha256": "c" * 64,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "### Target Signature\n```moonbit\npub fn inc(x : Int) -> Int\n```"},
            {"role": "assistant", "content": "```moonbit\npub fn inc(x : Int) => Int {\n  x + 1\n}\n```"},
            {"role": "user", "content": "ERROR [E3002] impl.mbt:1:20: expected ->"},
            {"role": "assistant", "content": "```moonbit\npub fn inc(x : Int) -> Int {\n  x + 1\n}\n```"},
        ],
        "task_type": "compiler_repair",
        "compile_verified": True,
        "test_verified": False,
    }
    summary = verify_sft_records([five_turn], mock_pool)
    assert summary["verified_records"] == 1
    assert summary["task_type_counts"]["compiler_repair"] == 1
