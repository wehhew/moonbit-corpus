"""Unit & Wasm E2E tests for v2.0 P1 RLVR expansion:
1. `Type::method` generic/parameterized receiver fixes (`mbt_core` + `parse_pub_fn_signature`).
2. `Self` resolution, tuple structs, `pub(all) struct`, `pub(open) enum`, type aliases, and `Json` stubs.
3. Method test-matching precision (no bare owner-type false positives in `target_pub_idents`).
4. Full `TopImpl` (`trait_impl`) support: omitted `-> Ret` inference (core + local traits),
   non-`pub` `impl` preservation in pruning/splitting, prompt summary/anti-leakage, and runtime
   two-sided `abort_stub` probes for implicitly invoked traits (`Eq`/`Add`/`Show`).
5. In-sandbox legacy manifest migration (`moon.mod.json`, `moon.pkg.json`, obsolete `exclude` /
   `max_line_width`, MoonBit 1.0 `"pkg" @alias,` syntax, `test-import` / `wbtest-import`).
6. Controlled cohesive `2..5`-fn fallback & cross-file round-robin diversity sampling.
7. Strict LF JSONL + Unicode line separator escaping & `MbtCoreBridge` per-line JSON fault tolerance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mbcorpus.builders.rl_builder import (
    _assert_no_rlvr_prompt_leakage,
    _migrate_moon_mod_json,
    _migrate_moon_pkg_json_imports,
    _order_specs_round_robin_by_file,
    _parse_local_traits_from_sources,
    _parse_local_types_from_sources,
    _prune_unused_private_helpers_from_scaffold,
    _sanitize_rl_moon_mod,
    _split_file_for_single_pub_fn,
    _summarize_mbt_file_interface,
    build_rlvr_tasks_for_candidate,
    default_constant_expr_for_type,
    extract_hollowed_package_candidates,
    parse_pub_fn_signature,
    parse_pub_impl_signature,
    synthesize_constant_stub,
)
from mbcorpus.io_utils import read_jsonl, write_jsonl
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries
from mbcorpus.quality.split_router import RoutedCandidateRecord
from mbcorpus.toolchain.snippet_pool import SnippetSandboxPool

WORKTREE_ROOT = Path(__file__).resolve().parents[1]


def _has_moon_toolchain() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon_toolchain()


def _make_routed_record(
    *,
    candidate_id: str = "cand_p1_01",
    module_or_repo: str = "acme/p1-demo",
    repo_cluster_id: str = "cluster_p1_0001",
    rl_subsplit: str = "rl_train",
) -> RoutedCandidateRecord:
    return RoutedCandidateRecord(
        candidate_id=candidate_id,
        source_type="mooncakes",
        module_or_repo=module_or_repo,
        version_or_sha="0.1.0",
        normalized_repo_url=f"https://github.com/{module_or_repo}",
        author="acme",
        repo_cluster_id=repo_cluster_id,
        cluster_member_count=1,
        assigned_cluster="rl_exclusive_cluster",
        allowed_stages=("rl",),
        rl_subsplit=rl_subsplit,  # type: ignore[arg-type]
        license_status="permissive",
        spdx_license="Apache-2.0",
        stage_lock="auto",
        quality_tier="tier1_verified",
        impl_file_count=2,
        test_file_count=1,
        test_block_count=4,
        routing_reason=f"stratified_rl_exclusive_{rl_subsplit}",
    )


@pytest.fixture(scope="session")
def bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("MoonBit toolchain not installed")
    b = MbtCoreBridge(repo_root=WORKTREE_ROOT)
    b.ensure_built()
    return b


@pytest.fixture(scope="session")
def sandbox_pool(
    tmp_path_factory: pytest.TempPathFactory,
    bridge: MbtCoreBridge,
) -> SnippetSandboxPool:
    pool_dir = tmp_path_factory.mktemp("p1_rl_pool")
    return SnippetSandboxPool(
        pool_dir=pool_dir,
        wasm_policy_path=WORKTREE_ROOT / "configs" / "empty_wasm_policy.json",
        bridge=bridge,
        pool_size=1,
        test_timeout_sec=15.0,
        memory_limit_mb=1024,
        max_output_bytes=262_144,
    )


# ===========================================================================
# Part 1: Offline Pure-Logic Unit Tests (Zero `moon` Dependency)
# ===========================================================================


def test_parse_pub_fn_signature_parameterized_receiver_and_generic_method() -> None:
    """Fix for `parse_pub_fn_signature`: `Type[T]::method(...)` must not truncate at `[`."""
    sp1 = parse_pub_fn_signature(
        "pub fn Type[T]::method(self : Type[T], x : Int) -> Bool"
    )
    assert sp1.kind == "method"
    assert sp1.name == "Type::method"
    assert sp1.owner_type == "Type[T]"
    assert sp1.method_name == "method"
    assert sp1.generic_params == ("T",)
    assert sp1.params == ("self", "x")
    assert sp1.return_type == "Bool"

    sp2 = parse_pub_fn_signature(
        "pub fn[T : Eq] Stack::contains_val(self : Stack[T], target : T) -> Bool"
    )
    assert sp2.kind == "method"
    assert sp2.name == "Stack::contains_val"
    assert sp2.owner_type == "Stack[T]"
    assert sp2.method_name == "contains_val"
    assert sp2.generic_params == ("T",)
    assert sp2.params == ("self", "target")
    assert sp2.return_type == "Bool"

    sp3 = parse_pub_fn_signature(
        "pub fn[T] Box[T]::map_val[U](self : Box[T], f : (T) -> U) -> Box[U]"
    )
    assert sp3.kind == "method"
    assert sp3.name == "Box::map_val"
    assert sp3.generic_params == ("T", "U")
    assert sp3.params == ("self", "f")
    assert sp3.return_type == "Box[U]"


def test_local_types_and_constant_stubs_support_self_tuple_struct_pub_all_open_enum() -> None:
    src = """
pub(all) struct Vec2 {
  x : Int
  y : Int
}

pub(all) struct Meter(Int)

pub(open) enum Color {
  Red = 0
  Green = 1
  Rgb(Int, Int, Int)
}

pub type Score = Int

pub(all) struct Stack[T] {
  items : Array[T]
}
"""
    local_types = _parse_local_types_from_sources([src])
    assert set(local_types.keys()) >= {"Vec2", "Meter", "Color", "Score", "Stack"}
    assert local_types["Meter"].kind == "tuple_struct"
    assert local_types["Meter"].tuple_fields == ("Int",)
    assert local_types["Score"].kind == "type_alias"
    assert len(local_types["Color"].variants) == 3

    # Self substitution on `pub(all) struct` and `Self?`
    assert default_constant_expr_for_type(
        "Self", variant="zero", local_types=local_types, self_type="Vec2"
    ) == "{ x: 0, y: 0 }"
    assert default_constant_expr_for_type(
        "Self", variant="secondary", local_types=local_types, self_type="Vec2"
    ) == "{ x: 1, y: 1 }"
    assert default_constant_expr_for_type(
        "Self?", variant="secondary", local_types=local_types, self_type="Meter"
    ) == "Some(Meter(0))"

    # Tuple struct zero & secondary
    assert default_constant_expr_for_type("Meter", variant="zero", local_types=local_types) == "Meter(0)"
    assert default_constant_expr_for_type("Meter", variant="secondary", local_types=local_types) == "Meter(1)"

    # `pub(open) enum` with explicit tags
    assert default_constant_expr_for_type("Color", variant="zero", local_types=local_types) == "Red"
    assert default_constant_expr_for_type("Color", variant="secondary", local_types=local_types) == "Green"

    # Type alias constructs underlying directly (not `Score(0)`)
    assert default_constant_expr_for_type("Score", variant="zero", local_types=local_types) == "0"
    assert default_constant_expr_for_type("Score", variant="secondary", local_types=local_types) == "1"

    # Generic local struct with container field works even with opaque `T`
    assert default_constant_expr_for_type(
        "Self", variant="zero", generic_params=("T",), local_types=local_types, self_type="Stack[T]"
    ) == "{ items: [] }"

    # `Json` zero & secondary
    assert default_constant_expr_for_type("Json", variant="zero") == "Json::null()"
    assert default_constant_expr_for_type("Json", variant="secondary") == "Json::boolean(true)"


def test_method_test_matching_excludes_bare_owner_type_name() -> None:
    """Regression: tests mentioning `Foo` for `Foo::alpha` must NOT pull in untested `Foo::beta`."""
    routing = _make_routed_record()
    files = {
        "moon.mod": 'name = "acme/p1-demo"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "foo.mbt": """///|
pub(all) struct Foo {
  val : Int
}

///|
/// Return doubled value.
pub fn Foo::alpha(self : Foo) -> Int {
  self.val * 2
}

///|
/// Return tripled value (untested).
pub fn Foo::beta(self : Foo) -> Int {
  self.val * 3
}
""",
        "foo_test.mbt": """///|
test "alpha 1" {
  let f : Foo = { val: 2 }
  assert_eq(f.alpha(), 4)
}

///|
test "alpha 2" {
  let f : Foo = { val: 5 }
  assert_eq(f.alpha(), 10)
}
""",
    }
    specs, rejected = extract_hollowed_package_candidates(
        routing,
        files,
        bridge=None,
        single_fn_mode=True,
        enable_multi_fn_fallback=False,
    )
    emitted_targets = [s.target_fn_name for s in specs]
    assert emitted_targets == ["Foo::alpha"]
    beta_rejs = [r for r in rejected if "Foo::beta" in r.source_rel_path]
    assert beta_rejs and beta_rejs[0].reason == "insufficient_tests"


def test_trait_impl_signature_inference_pruning_safety_and_anti_leakage() -> None:
    local_src = """///|
pub trait Measurable {
  measure(Self) -> Int
}

///|
pub(all) struct Boxed {
  n : Int
}

///|
fn dead_helper(x : Int) -> Int {
  x + 1
}

///|
impl Show for Boxed with output(self, logger) {
  logger.write_string(self.n.to_string())
}

///|
/// Equality implementation for Boxed.
pub impl Eq for Boxed with equal(self, other) {
  let diff = self.n - other.n
  diff == 0
}

///|
/// Addition implementation for Boxed.
pub impl Add for Boxed with add(self, other) {
  { n: self.n + other.n }
}

///|
pub impl Measurable for Boxed with measure(self) {
  self.n * 10
}
"""
    local_traits = _parse_local_traits_from_sources([local_src])
    assert local_traits[("Measurable", "measure")] == ("Int", False, "")

    # 1. Core trait return-type inference when `-> Ret` is omitted
    sp_eq = parse_pub_impl_signature("pub impl Eq for Boxed with equal(self, other)")
    assert sp_eq.kind == "trait_impl"
    assert sp_eq.return_type == "Bool"
    assert sp_eq.owner_type == "Boxed"
    assert sp_eq.trait_name == "Eq"
    assert sp_eq.method_name == "equal"

    sp_add = parse_pub_impl_signature("pub impl Add for Boxed with add(self, other)")
    assert sp_add.return_type == "Self"

    sp_from_json = parse_pub_impl_signature("pub impl @json.FromJson for Boxed with from_json(json, path)")
    assert sp_from_json.return_type == "Self"
    assert sp_from_json.has_raise is True
    assert sp_from_json.error_type == "@json.JsonDecodeError"

    sp_local = parse_pub_impl_signature(
        "pub impl Measurable for Boxed with measure(self)",
        local_traits=local_traits,
    )
    assert sp_local.return_type == "Int"

    # 2. Constant stub for `Add` resolves `Self` -> `{ n: 0 }` / `{ n: 1 }`
    zero_add = synthesize_constant_stub(
        local_src,
        variant="zero",
        bridge=None,
        target_fn_name="Add::Boxed::add",
    )
    assert zero_add is not None
    assert "{ n: 0 }" in zero_add
    # Non-`pub` `impl Show for Boxed` MUST remain intact (never stripped!)
    assert "impl Show for Boxed with output" in zero_add

    sec_add = synthesize_constant_stub(
        local_src,
        variant="secondary",
        bridge=None,
        target_fn_name="Add::Boxed::add",
    )
    assert sec_add is not None
    assert "{ n: 1 }" in sec_add

    # 3. Single-symbol split preserves non-`pub` `impl Show` in sibling scaffold
    split_res = _split_file_for_single_pub_fn(local_src, "Eq::Boxed::equal", bridge=None)
    assert split_res is not None
    target_ref, sib_scaf = split_res
    assert "pub impl Eq for Boxed with equal" in target_ref
    assert "impl Show for Boxed with output" in sib_scaf

    # 4. `_prune_unused_private_helpers_from_scaffold` MUST delete `dead_helper` but NEVER non-`pub` `impl`
    fake_stderr = """Warning: [0002]
   ╭─[ _siblings_box.mbt:10:1 ]
   │
10 │ fn dead_helper(x : Int) -> Int {
   ╰─── Warning (unused_value): Unused function 'dead_helper'
Warning: [0002]
   ╭─[ _siblings_box.mbt:15:1 ]
   │
15 │ impl Show for Boxed with output(self, logger) {
   ╰─── Warning (unused_value): Unused function 'output'
"""
    pruned = _prune_unused_private_helpers_from_scaffold(
        {"_siblings_box.mbt": local_src},
        target_ref,
        fake_stderr,
        bridge=None,
    )
    assert pruned is not None
    new_scaf, _new_ref = pruned
    assert "fn dead_helper" not in new_scaf["_siblings_box.mbt"]
    assert "impl Show for Boxed with output" in new_scaf["_siblings_box.mbt"]

    # 5. Interface summary elides `pub impl` bodies and anti-leak detects leaked `pub impl` body
    summary, decl_names = _summarize_mbt_file_interface("box.mbt", local_src, bridge=None)
    assert "pub impl Eq for Boxed with equal(self, other) { ... }" in summary
    assert "let diff = self.n - other.n" not in summary
    assert "Boxed" in decl_names

    with pytest.raises(ValueError, match="reference_solution function body leaked"):
        _assert_no_rlvr_prompt_leakage(
            "oops leaked: let diff = self.n - other.n\n  diff == 0",
            hidden_tests="",
            reference_solution=target_ref,
            hollowed_stub="pub impl Eq for Boxed with equal(self, other) {\n  // TODO: implement\n}",
            public_tests="",
            bridge=None,
        )


def test_legacy_manifest_migration_moon_mod_exclude_and_moon_pkg_json() -> None:
    # 1. `6P66006/moon-problem-details` & `liuhang0001/moon-robots` obsolete `options(exclude, max_line_width)`
    mod_with_exclude = """name = "6P66006/moon-problem-details"
version = "0.1.0"
warnings = "-reserved_keyword"

options(
  exclude: [
    "_build/**",
    "docs/*.pdf",
  ],
  max_line_width: 100,
)
"""
    sanitized = _sanitize_rl_moon_mod(mod_with_exclude)
    assert "exclude" not in sanitized
    assert "max_line_width" not in sanitized
    assert "options(" not in sanitized
    assert 'name = "6P66006/moon-problem-details"' in sanitized

    # 2. `0Ayachi0/elk` & `CAIMEOX/reed_solomon` legacy `moon.mod.json`
    mod_json = json.dumps(
        {
            "name": "0Ayachi0/elk",
            "version": "0.1.0",
            "source": "src",
            "preferred-target": "wasm-gc",
            "exclude": ["_build/**"],
            "deps": {},
        }
    )
    migrated_mod = _migrate_moon_mod_json(mod_json)
    assert 'name = "0Ayachi0/elk"' in migrated_mod
    assert 'source = "src"' in migrated_mod
    assert 'preferred_target = "wasm-gc"' in migrated_mod
    assert "exclude" not in migrated_mod

    # 3. `moon.pkg.json` with `import` + alias + `test-import` + `wbtest-import` + trailing comma
    pkg_json = """{
  // legacy json comment
  "import": [
    "moonbitlang/core/json",
    {"path": "Asterless/MoonCoc/src", "alias": "coc"},
  ],
  "test-import": ["bob/hashbrown"],
  "wbtest-import": [{"path": "bob/helper", "alias": "@hlp"}],
}"""
    migrated_pkg = _migrate_moon_pkg_json_imports(pkg_json)
    assert '"Asterless/MoonCoc/src" @coc,' in migrated_pkg
    assert " as @" not in migrated_pkg
    assert '} for "test"' in migrated_pkg
    assert '"bob/hashbrown",' in migrated_pkg
    assert '} for "wbtest"' in migrated_pkg
    assert '"bob/helper" @hlp,' in migrated_pkg

    # Legacy pseudo-field `dependencies` (e.g. `0Ayachi0/elk/src/moon.pkg.json`) migrates cleanly to empty
    assert _migrate_moon_pkg_json_imports('{"dependencies": {"moonbitlang/core": "0.1.0"}}') == ""


def test_cohesive_multi_fn_fallback_and_round_robin_ordering() -> None:
    """When single-fn tests are tightly coupled (`new`+`push`+`pop` each only in 1 block or split),
    cohesive multi-fn fallback creates a `2..5` group while excluding dead untested functions.
    """
    routing = _make_routed_record()
    files = {
        "moon.mod": 'name = "acme/p1-demo"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "stack.mbt": """///|
pub(all) struct MiniStack {
  items : Array[Int]
}

///|
/// Create an empty MiniStack.
pub fn MiniStack::create() -> MiniStack {
  { items: [] }
}

///|
/// Push a value onto MiniStack.
pub fn MiniStack::push_v(self : MiniStack, v : Int) -> Unit {
  self.items.push(v)
}

///|
/// Pop the top value from MiniStack.
pub fn MiniStack::pop_v(self : MiniStack) -> Int? {
  self.items.pop()
}

///|
/// Dead helper never called by any test.
pub fn MiniStack::unused_dead(self : MiniStack) -> Int {
  self.items.length()
}
""",
        "stack_test.mbt": """///|
test "push and pop once" {
  let s = MiniStack::create()
  s.push_v(10)
  assert_eq(s.pop_v(), Some(10))
}

///|
test "create empty" {
  let s = MiniStack::create()
  assert_eq(s.items.length(), 0)
}
""",
    }
    specs, _rej = extract_hollowed_package_candidates(
        routing,
        files,
        bridge=None,
        single_fn_mode=True,
        enable_multi_fn_fallback=True,
        include_deferred_fallbacks=True,
    )
    fb_specs = [s for s in specs if s.is_fallback_multi_fn]
    assert len(fb_specs) == 1
    fb = fb_specs[0]
    assert fb.target_kind == "multi_fn_fallback"
    assert set(fb.target_fn_names) == {"MiniStack::create", "MiniStack::push_v", "MiniStack::pop_v"}
    # Dead untested function MUST NOT be dragged into cohesive multi-fn group
    assert "MiniStack::unused_dead" not in fb.target_fn_names
    assert "_siblings_stack.mbt" in fb.scaffold_files
    assert "unused_dead" in fb.scaffold_files["_siblings_stack.mbt"]

    # Round-robin ordering interleaves across source files
    from mbcorpus.builders.rl_builder import HollowedPackageSpec

    def _dummy_spec(rel: str) -> HollowedPackageSpec:
        return HollowedPackageSpec(
            pkg_short_name="p",
            module_name="a/p",
            target_file="impl.mbt",
            source_rel_path=rel,
            reference_solution="",
            hollowed_stub="",
            pub_functions=(),
            scaffold_files={},
            public_tests="",
            hidden_tests="",
            combined_eval_tests="",
            estimated_test_count=2,
        )

    ordered = _order_specs_round_robin_by_file(
        [
            _dummy_spec("a.mbt::f1"),
            _dummy_spec("a.mbt::f2"),
            _dummy_spec("a.mbt::f3"),
            _dummy_spec("b.mbt::g1"),
            _dummy_spec("b.mbt::g2"),
            _dummy_spec("c.mbt::h1"),
        ]
    )
    assert [s.source_rel_path for s in ordered] == [
        "a.mbt::f1",
        "b.mbt::g1",
        "c.mbt::h1",
        "a.mbt::f2",
        "b.mbt::g2",
        "a.mbt::f3",
    ]


def test_jsonl_unicode_line_separators_and_bridge_json_decode_fault_tolerance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. `write_jsonl` / `read_jsonl` survive Unicode line separators (\u2028, \u2029, \u0085, \f)
    rows = [
        {"id": "0", "content": "line1\u2028line2\u2029line3\u0085form\ffeed\\backslash\nnewline"},
        {"id": "1", "content": "normal"},
    ]
    jl_path = tmp_path / "unicode_sep.jsonl"
    write_jsonl(jl_path, rows)
    loaded = read_jsonl(jl_path)
    assert loaded == rows

    # 2. `read_jsonl` also survives raw unescaped \u2028/\u2029 inside a valid JSON string
    raw_valid = '{"id":"raw","text":"hello\u2028world\u2029!"}\n{"id":"ok","text":"fine"}\n'
    raw_path = tmp_path / "raw_u2028.jsonl"
    raw_path.write_bytes(raw_valid.encode("utf-8"))
    parsed_raw = read_jsonl(raw_path)
    assert len(parsed_raw) == 2
    assert parsed_raw[0]["text"] == "hello\u2028world\u2029!"

    # 3. `MbtCoreBridge` isolates a malformed JSONL line without aborting healthy sibling requests
    bridge_obj = object.__new__(MbtCoreBridge)
    bridge_obj._wasm_path = tmp_path / "fake.wasm"
    bridge_obj._wasm_path.write_bytes(b"")
    bridge_obj.moonrun_bin = tmp_path / "moonrun"

    calls: list[list[str]] = []

    def _fake_run_chunk(
        wasm_bin: Path,
        chunk: list[dict[str, Any]],
        tmp: Path,
        *,
        tag: str,
        chunk_idx: int,
        timeout_sec: float,
    ) -> tuple[list[dict[str, Any]], bool]:
        calls.append([str(r["id"]) for r in chunk])
        out_p = tmp / f"mock_{tag}.jsonl"
        if len(chunk) == 2:
            # First line valid, second line truncated/corrupt JSON
            out_p.write_text('{"id":"good","ok":true,"result":{"v":1}}\n{"id":"bad","ok":true,"res\n', encoding="utf-8")
        elif chunk[0]["id"] == "good":
            out_p.write_text('{"id":"good","ok":true,"result":{"v":1}}\n', encoding="utf-8")
        else:
            out_p.write_text('{"id":"bad","broken\n', encoding="utf-8")
        return MbtCoreBridge._parse_bridge_jsonl_lines(out_p, chunk, chunk_idx=chunk_idx)

    monkeypatch.setattr(bridge_obj, "ensure_built", lambda: bridge_obj._wasm_path)
    monkeypatch.setattr(bridge_obj, "_run_single_chunk_subprocess", _fake_run_chunk)

    res = bridge_obj._execute_uncached_batch(
        [
            {"id": "good", "op": "analyze_source", "filename": "good.mbt", "content": "pub fn f() -> Int { 1 }"},
            {"id": "bad", "op": "analyze_source", "filename": "bad.mbt", "content": "corrupt"},
        ]
    )
    assert len(res) == 2
    assert res[0]["ok"] is True
    assert res[0]["result"] == {"v": 1}
    assert res[1]["ok"] is False
    assert "bridge_json_decode_error" in res[1]["error"]
    assert "bad.mbt" in res[1]["error"]
    # Confirmed batch failed over to isolated single-request calls
    assert len(calls) == 3


# ===========================================================================
# Part 2: Real MoonBit 1.0 Wasm Sandbox End-to-End Tests
# ===========================================================================


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_e2e_wasm_generic_method_trait_impl_legacy_manifest_and_multifn(
    bridge: MbtCoreBridge,
    sandbox_pool: SnippetSandboxPool,
) -> None:
    # 1. Verify `mbt_core` bridge analyzes `pub fn[T] Type::method` & `TopImpl`, and blocks `TopImpl` cheats
    sample_src = """///|
pub(all) struct Vec2 {
  x : Int
  y : Int
}

///|
pub fn[T] Vec2::tag_len(self : Vec2, xs : Array[T]) -> Int {
  self.x + xs.length()
}

///|
/// Equality for Vec2.
pub impl Eq for Vec2 with equal(self, other) {
  self.x == other.x && self.y == other.y
}
"""
    ana = bridge.analyze_source("vec2.mbt", sample_src)
    assert ana["has_parse_error"] is False
    sym_by_name = {s["name"]: s for s in ana["symbols"]}
    assert "Vec2::tag_len" in sym_by_name
    assert sym_by_name["Vec2::tag_len"]["kind"] == "method"
    assert sym_by_name["Vec2::tag_len"]["owner_type"] == "Vec2"
    assert "Eq::Vec2::equal" in sym_by_name
    assert sym_by_name["Eq::Vec2::equal"]["kind"] == "trait_impl"
    assert sym_by_name["Eq::Vec2::equal"]["trait_name"] == "Eq"
    assert sym_by_name["Eq::Vec2::equal"]["self_type"] == "Vec2"

    # Also verify Unicode U+2028 in docstring does NOT trigger JSONDecodeError across bridge.
    # Under `moonbitlang/lexer@0.4.6` (matching `moonc [3001]`), raw U+2028 is reported as
    # an `IllegalLineBreak` lexical error while AST recovery + JSONL sanitization preserve `ok_fn`
    # and its docstring intact; escaped `"\u{2028}"` parses with zero errors.
    u2028_src = '///| Doc with \u2028 line sep\npub fn ok_fn(x : Int) -> Int {\n  x + 1\n}\n'
    ana_u = bridge.analyze_source("u2028.mbt", u2028_src)
    assert ana_u["has_parse_error"] is True
    assert ana_u["lexical_error_count"] >= 1
    assert any(
        s["name"] == "ok_fn" and "\u2028" in s["docstring"]
        for s in ana_u["symbols"]
    )
    u2028_esc_src = 'pub fn ok_esc() -> String {\n  "\\u{2028}"\n}\n'
    ana_u_esc = bridge.analyze_source("u2028_esc.mbt", u2028_esc_src)
    assert ana_u_esc["has_parse_error"] is False
    assert any(s["name"] == "ok_esc" for s in ana_u_esc["symbols"])

    # Anticheat rejects `#cfg` and `abort` inside `TopImpl`
    ac_bad = bridge.scan_anticheat(
        "bad_impl.mbt",
        '#cfg(target="native")\npub impl Eq for Vec2 with equal(_a, _b) {\n  abort("cheat")\n}\n',
    )
    assert ac_bad["passed"] is False
    assert ac_bad["has_suppressed_attrs"] is True
    assert ac_bad["has_abort_or_panic_stub"] is True

    # 2. End-to-end RLVR admission of `Eq`, `Add`, `Show` `TopImpl` (omitted `-> Ret`, implicit `==`/`+`/`inspect`)
    #    packaged with a legacy `moon.mod` containing `options(exclude, max_line_width)`!
    routing_traits = _make_routed_record(
        candidate_id="cand_p1_traits",
        module_or_repo="acme/vec2-traits",
        repo_cluster_id="cluster_p1_traits",
    )
    trait_pkg = {
        "moon.mod": """name = "acme/vec2-traits"
version = "0.1.0"

options(
  exclude: [ "_build/**" ],
  max_line_width: 100,
)
""",
        "moon.pkg": "",
        "vec2.mbt": """///|
pub(all) struct Vec2 {
  x : Int
  y : Int
}

///|
/// Value equality for 2D integer vectors.
pub impl Eq for Vec2 with equal(self, other) {
  self.x == other.x && self.y == other.y
}

///|
/// Component-wise addition for 2D integer vectors.
pub impl Add for Vec2 with add(self, other) {
  { x: self.x + other.x, y: self.y + other.y }
}

///|
/// Pretty-print 2D vector as `(x,y)`.
pub impl Show for Vec2 with output(self, logger) {
  logger.write_string("(\\{self.x},\\{self.y})")
}
""",
        "vec2_test.mbt": """///|
test "eq public" {
  let a : Vec2 = { x: 1, y: 2 }
  let b : Vec2 = { x: 1, y: 2 }
  let c : Vec2 = { x: 2, y: 3 }
  assert_eq(a == b, true)
  assert_eq(a == c, false)
}

///|
test "eq hidden" {
  let a : Vec2 = { x: 7, y: 8 }
  let b : Vec2 = { x: 7, y: 8 }
  let c : Vec2 = { x: 7, y: 9 }
  assert_eq(a == b, true)
  assert_eq(a == c, false)
}

///|
test "add public" {
  let a : Vec2 = { x: 2, y: 3 }
  let b : Vec2 = { x: 4, y: 5 }
  let s = a + b
  assert_eq(s.x, 6)
  assert_eq(s.y, 8)
}

///|
test "add hidden" {
  let a : Vec2 = { x: 10, y: 20 }
  let b : Vec2 = { x: -3, y: 5 }
  let s = a + b
  assert_eq(s.x, 7)
  assert_eq(s.y, 25)
}

///|
test "show public" {
  let a : Vec2 = { x: 3, y: 4 }
  inspect(a, content="(3,4)")
}

///|
test "show hidden" {
  let b : Vec2 = { x: -1, y: 9 }
  inspect(b, content="(-1,9)")
}
""",
    }
    res_traits = build_rlvr_tasks_for_candidate(
        routing_traits,
        trait_pkg,
        pool=sandbox_pool,
        bridge=bridge,
        max_tasks_per_candidate=8,
    )
    admitted_ids = [t.id for t in res_traits.tasks]
    assert any("Eq::Vec2::equal" in tid for tid in admitted_ids), f"Rejected: {res_traits.rejected}"
    assert any("Add::Vec2::add" in tid for tid in admitted_ids), f"Rejected: {res_traits.rejected}"
    assert any("Show::Vec2::output" in tid for tid in admitted_ids), f"Rejected: {res_traits.rejected}"
    for t in res_traits.tasks:
        assert "exclude" not in t.scaffold_files.get("moon.mod", "")
        assert "max_line_width" not in t.scaffold_files.get("moon.mod", "")

    # 3. End-to-end legacy `moon.mod.json` + `src/moon.pkg.json` + cohesive multi-fn fallback
    routing_legacy = _make_routed_record(
        candidate_id="cand_p1_legacy_multifn",
        module_or_repo="acme/legacy-counter",
        repo_cluster_id="cluster_p1_legacy",
    )
    legacy_pkg = {
        "moon.mod.json": json.dumps(
            {
                "name": "acme/legacy-counter",
                "version": "0.1.0",
                "source": "src",
                "exclude": ["_build/**"],
                "deps": {},
            }
        ),
        "src/moon.pkg.json": json.dumps({"dependencies": {"moonbitlang/core": "0.1.0"}}),
        "src/counter.mbt": """///|
pub(all) struct Counter {
  mut count : Int
}

///|
/// Create a counter starting at `start`.
pub fn Counter::make(start : Int) -> Counter {
  { count: start }
}

///|
/// Increment counter by `step`.
pub fn Counter::bump(self : Counter, step : Int) -> Unit {
  self.count = self.count + step
}

///|
/// Read the current counter value.
pub fn Counter::read(self : Counter) -> Int {
  self.count
}
""",
        "src/counter_test.mbt": """///|
test "counter flow 1" {
  let c = Counter::make(1)
  c.bump(4)
  assert_eq(c.read(), 5)
}

///|
test "counter flow 2" {
  let c = Counter::make(10)
  c.bump(7)
  assert_eq(c.read(), 17)
}
""",
    }
    res_legacy = build_rlvr_tasks_for_candidate(
        routing_legacy,
        legacy_pkg,
        pool=sandbox_pool,
        bridge=bridge,
        max_tasks_per_candidate=4,
    )
    assert len(res_legacy.tasks) >= 1, f"Legacy package yielded 0 tasks; rejected={res_legacy.rejected}"
    for t in res_legacy.tasks:
        assert "moon.mod" in t.scaffold_files
        assert "moon.mod.json" not in t.scaffold_files

    # 4. End-to-end Wasm verification of cohesive `multi_fn_fallback` when single-fn yields 0 tasks
    routing_fb = _make_routed_record(
        candidate_id="cand_p1_multifn_e2e",
        module_or_repo="acme/coupled-codec",
        repo_cluster_id="cluster_p1_multifn",
    )
    coupled_pkg = {
        "moon.mod": 'name = "acme/coupled-codec"\nversion = "0.1.0"\n',
        "moon.pkg": "",
        "codec.mbt": """///|
/// Shift integer upward by 10.
pub fn encode_val(x : Int) -> Int {
  x + 10
}

///|
/// Shift integer downward by 10.
pub fn decode_val(x : Int) -> Int {
  x - 10
}
""",
        "codec_test.mbt": """///|
test "encode check" {
  assert_eq(encode_val(5), 15)
}

///|
test "decode check" {
  assert_eq(decode_val(15), 5)
}
""",
    }
    res_fb = build_rlvr_tasks_for_candidate(
        routing_fb,
        coupled_pkg,
        pool=sandbox_pool,
        bridge=bridge,
        max_tasks_per_candidate=4,
    )
    assert len(res_fb.tasks) == 1, f"Expected 1 multi_fn_fallback task; rejected={res_fb.rejected}"
    assert "multi_encode_val_decode_val" in res_fb.tasks[0].id
    assert res_fb.tasks[0].expected_test_count == 2
