"""Dual-stack verification suite for Batch 2 (`feat/moonbit-1.0-rc3-ga-compat`):
1. `mbt_core/moon.mod` upgraded official parser/lexer/moon_config/x dependencies +
   `config_guard` backward compatibility for array-style `supported_targets`.
2. MoonBit 1.0 explicit bit-width numeric & core builtin types across `mutator.mbt`,
   `ast_analyzer.mbt`, `sft_builder.py`, and `decontaminate.py`.
3. 16 new MoonBit 1.0 keywords, multi-char operators (`..<=` before `..<`, `>..`, `>=..`,
   `<|`, `<+`, `<?`, `=~`), `for i, x in arr` fix, 5 AST node kinds (`TopExtend`, `TopView`,
   `TopImplRelation`, `TopUsing`, `TopLetDef(is_declare)`), and expanded `test_io_fingerprints`.
4. Shared `mbcorpus.toolchain.syntax_upgrader` reused across `rl_builder.py`,
   `cpt_builder.py` Tier 2 (including Show-consumer fallback), and `SafeSyntaxMigrator`.
5. Layer 3 monitoring expansion (`extend_trait`, `defer_errdefer`, `declare_ffi`,
   `proof_contract`) in `audit_report.py` + `find_moonc_prove_binary()`.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from mbcorpus.builders.cpt_builder import (
    _MOONBIT_KEYWORDS as CPT_KEYWORDS,
    _TOKEN_ESTIMATE_RE,
    classify_and_normalize_module,
    count_legacy_bang_calls,
)
from mbcorpus.builders.rl_builder import (
    _MOONBIT_KEYWORDS as RL_KEYWORDS,
    _PRELUDE_AND_ASSERTION_NAMES as RL_PRELUDE_NAMES,
    _upgrade_mbt_for_rc1,
    default_constant_expr_for_type,
)
from mbcorpus.builders.sft_builder import (
    _BUILTIN_MBTI_TYPES,
    _mutate_via_bridge_or_fallback,
    inject_llm_hallucination_mutations,
)
from mbcorpus.io_utils import read_text_bom_safe, write_text_lf_nobom
from mbcorpus.mbt_bridge import MbtCoreBridge, find_moon_binaries, find_moonc_prove_binary
from mbcorpus.quality.audit_report import (
    CORE_SYNTAX_FEATURES,
    QualityAuditConfig,
    build_quality_report,
)
from mbcorpus.quality.decontaminate import (
    _MOONBIT_KEYWORDS as DECONTAM_KEYWORDS,
    _MULTI_CHAR_OPS as DECONTAM_OPS,
    tokenize_moonbit_for_decontam,
)
from mbcorpus.toolchain.migrator import SafeSyntaxMigrator
from mbcorpus.toolchain.module_runner import ModuleWorkspaceRunner
from mbcorpus.toolchain.syntax_upgrader import (
    MOONBIT_1_0_BUILTIN_TYPES,
    MOONBIT_1_0_KEYWORDS,
    MOONBIT_1_0_MULTI_CHAR_OPS,
    upgrade_mbt_source_for_1_0,
    upgrade_mbt_source_with_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_moon() -> bool:
    try:
        find_moon_binaries()
        return True
    except FileNotFoundError:
        return False


HAS_MOON = _has_moon()


@pytest.fixture(scope="module")
def live_bridge() -> MbtCoreBridge:
    if not HAS_MOON:
        pytest.skip("MoonBit toolchain not installed")
    b = MbtCoreBridge(repo_root=REPO_ROOT)
    b.ensure_built()
    return b


# ==============================================================================
# 1. `mbt_core/moon.mod` Dependency Versions & Config Guard Compatibility
# ==============================================================================


def test_mbt_core_moon_mod_upgraded_to_rc3_ga_parser_stack() -> None:
    mod_text = read_text_bom_safe(REPO_ROOT / "mbt_core" / "moon.mod")
    assert '"moonbitlang/lexer@0.4.6"' in mod_text
    assert '"moonbitlang/moon_config@0.4.7"' in mod_text
    assert '"moonbitlang/parser@0.4.11"' in mod_text
    assert '"moonbitlang/x@0.5.10"' in mod_text


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_config_guard_keeps_array_supported_targets_compat_on_moon_config_0_4_7(
    live_bridge: MbtCoreBridge,
) -> None:
    legacy_mod = (
        'name = "acme/legacy_targets"\n'
        'version = "0.1.0"\n'
        'supported_targets = ["wasm", "wasm-gc", "js"]\n'
    )
    rep = live_bridge.inspect_mod("moon.mod", legacy_mod)
    assert rep["parse_errors"] == []
    assert rep["has_dangerous_hooks"] is False
    assert rep["supported_targets"] == "wasm,wasm-gc,js"


# ==============================================================================
# 2. Explicit Bit-Width Numeric & Core Builtin Types
# ==============================================================================


def test_python_builtin_types_and_sft_mutators_cover_1_0_types() -> None:
    expected_types = {
        "Int8",
        "UInt8",
        "Int16",
        "UInt16",
        "Int32",
        "UInt32",
        "Float32",
        "Float64",
        "Byte",
        "BigInt",
        "Iter",
        "Iter2",
        "StringBuilder",
        "Debug",
        "Show",
        "Eq",
        "Compare",
        "Hash",
        "ToJson",
        "FromJson",
        "Logger",
        "Set",
    }
    assert expected_types <= MOONBIT_1_0_BUILTIN_TYPES
    assert expected_types <= _BUILTIN_MBTI_TYPES

    # Pure-Python SFT fallback mutator handles explicit bit-width types (`Int32`, `Float64`, `BigInt`, `Byte`, `StringBuilder`)
    for ty, expected_bad in (
        ("Int8", "String"),
        ("UInt16", "String"),
        ("Int32", "String"),
        ("Float64", "String"),
        ("BigInt", "String"),
        ("Byte", "String"),
        ("StringBuilder", "Int"),
    ):
        src = f"pub fn echo(x : {ty}) -> {ty} {{\n  x\n}}\n"
        muts = _mutate_via_bridge_or_fallback(src, bridge=None)
        kinds = {k for _, k in muts}
        assert "return_type_mismatch" in kinds
        assert "param_type_mismatch" in kinds
        assert any(f"-> {expected_bad}" in s for s, k in muts if k == "return_type_mismatch")

    # Rust hallucination mutator handles explicit bit-width MoonBit 1.0 types
    assert any(
        ": i32" in s
        for s, k in inject_llm_hallucination_mutations("pub fn f(a : Int32) -> Unit { ignore(a) }\n")
        if k == "rust_primitive_type"
    )
    assert any(
        ": f64" in s
        for s, k in inject_llm_hallucination_mutations("pub fn f(b : Float64) -> Unit { ignore(b) }\n")
        if k == "rust_primitive_type"
    )
    assert any(
        "-> u16" in s
        for s, k in inject_llm_hallucination_mutations("pub fn f() -> UInt16 { 0 }\n")
        if k == "rust_primitive_type"
    )


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_mbt_core_mutator_and_ast_analyzer_handle_1_0_explicit_types(
    live_bridge: MbtCoreBridge,
) -> None:
    src = (
        "///|\n"
        "pub fn pack(a : Int8, b : UInt8, c : Int16, d : UInt16, e : Int32, f : UInt32,\n"
        "            g : Float32, h : Float64, by : Byte, bi : BigInt, sb : StringBuilder) -> Int32 {\n"
        "  ignore((a, b, c, d, e, f, g, h, by, bi, sb))\n"
        "  e\n"
        "}\n"
    )
    ana = live_bridge.analyze_source("types.mbt", src)
    assert ana["has_parse_error"] is False
    norm_toks = set(ana["normalized_tokens"])
    for ty in ("Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32", "Float32", "Float64", "Byte", "BigInt", "StringBuilder"):
        assert ty in norm_toks, f"Builtin type {ty} was collapsed to TYPE_ID"

    # Mutator should produce return_type_mismatch on Int32 -> String
    mut = live_bridge.mutate_error("pub fn id32(x : Int32) -> Int32 {\n  x\n}\n", seed=0)
    assert mut is not None
    assert mut["mutation_kind"] == "return_type_mismatch"
    assert "-> String" in mut["mutated_source"]


# ==============================================================================
# 3. 16 Keywords, Multi-Char Operators, `for i, x in`, 5 AST Nodes, Fingerprints
# ==============================================================================


def test_16_new_keywords_and_operators_in_decontam_and_cpt() -> None:
    new_16_keywords = {
        "extend",
        "var",
        "defer",
        "errdefer",
        "declare",
        "lexmatch",
        "lexscan",
        "readonly",
        "enumview",
        "extenum",
        "nocancel",
        "nobreak",
        "where",
        "package",
        "throw",
        "letrec",
    }
    assert new_16_keywords <= MOONBIT_1_0_KEYWORDS
    assert new_16_keywords <= DECONTAM_KEYWORDS
    assert new_16_keywords <= CPT_KEYWORDS

    # Operator ordering: `..<=` MUST precede `..<` and `..`; `>=..` MUST precede `>=`
    assert MOONBIT_1_0_MULTI_CHAR_OPS.index("..<=") < MOONBIT_1_0_MULTI_CHAR_OPS.index("..<")
    assert MOONBIT_1_0_MULTI_CHAR_OPS.index("..<=") < MOONBIT_1_0_MULTI_CHAR_OPS.index("..")
    assert MOONBIT_1_0_MULTI_CHAR_OPS.index(">=..") < MOONBIT_1_0_MULTI_CHAR_OPS.index(">=")
    for op in ("..<=", ">..", ">=..", "<|", "<+", "<?", "=~"):
        assert op in DECONTAM_OPS

    # Tokenize 1.0 keywords & operators without truncating `..<=` into `..<` + `=`
    sample = (
        "pub fn demo(xs : Array[Int]) -> Int {\n"
        "  var acc = 0\n"
        "  defer ignore(acc)\n"
        "  for i in 0..<=10 {\n"
        "    acc += i\n"
        "  }\n"
        "  for j in 10>=..0 {\n"
        "    acc += j\n"
        "  }\n"
        "  for k in 5>..0 {\n"
        "    acc += k\n"
        "  }\n"
        "  let _ = f <| x <+ y <? z =~ pat\n"
        "  acc\n"
        "}\n"
    )
    toks = tokenize_moonbit_for_decontam(sample)
    kw_vals = {t.value for t in toks if t.kind == "KW"}
    op_vals = {t.value for t in toks if t.kind == "OP"}
    assert {"var", "defer"} <= kw_vals
    assert {"..<=", ">=..", ">..", "<|", "<+", "<?", "=~"} <= op_vals
    assert "..<" not in op_vals

    # CPT token estimator must also keep `..<=` and `>=..` intact (never split into `..<` + `=`)
    est_toks = _TOKEN_ESTIMATE_RE.findall("0..<=10 10>=..0 5>..0 a <| b <+ c <? d =~ e")
    for op in ("..<=", ">=..", ">..", "<|", "<+", "<?", "=~"):
        assert op in est_toks
    assert "..<" not in est_toks

    # `count_legacy_bang_calls` must NOT false-positive on 1.0 keywords like `defer` / `throw` / `guard!(...)`
    assert count_legacy_bang_calls("pub fn f() -> Unit { guard!(true) }\n") == 0


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_mbt_core_ast_analyzer_5_nodes_for_i_x_in_and_fingerprints(
    live_bridge: MbtCoreBridge,
) -> None:
    src = (
        "///|\n"
        "pub using @buffer { type Buffer }\n\n"
        "///|\n"
        "pub struct Item { v : Int }\n\n"
        "///|\n"
        "pub extend Item with Show::{to_string}\n\n"
        "///|\n"
        "pub impl Eq for Item\n\n"
        "///|\n"
        "declare pub impl Hash for Item\n\n"
        "///|\n"
        "declare pub let global_cap : Int\n\n"
        "///|\n"
        "pub enumview PairView {\n"
        "  Empty\n"
        "  Cons(Int, ArrayView[Int])\n"
        "} for ArrayView[Int] with pair_view(self) {\n"
        "  match self {\n"
        "    [] => Empty\n"
        "    [h, .. t] => Cons(h, t)\n"
        "  }\n"
        "}\n\n"
        "///|\n"
        "pub fn sum_indexed(xs : Array[Int]) -> Int {\n"
        "  let mut s = 0\n"
        "  for i, x in xs {\n"
        "    s += i + x\n"
        "  }\n"
        "  for k = 0; k < 2; k = k + 1 {\n"
        "    s += k\n"
        "  }\n"
        "  s\n"
        "}\n\n"
        "///|\n"
        'test "fingerprints" {\n'
        "  assert_not_eq(1, 2)\n"
        "  assert_true(sum_indexed([10, 20]) == 31)\n"
        "  assert_false(false)\n"
        "  json_inspect([1, 2], content=[1, 2])\n"
        '  debug_inspect(99, content="99")\n'
        "}\n"
    )
    ana = live_bridge.analyze_source("rc3_all.mbt", src)
    assert ana["has_parse_error"] is False
    assert ana["feature_counts"].get("for_in") == 1
    assert ana["feature_counts"].get("extend_decl") == 1
    assert ana["feature_counts"].get("enumview_decl") == 1
    assert ana["feature_counts"].get("declare_decl") == 2

    sym_kinds = {s["kind"] for s in ana["symbols"]}
    assert {
        "using",
        "extend",
        "impl_relation",
        "declare_impl_relation",
        "declare_let",
        "view",
    } <= sym_kinds

    fps = ana["test_io_fingerprints"]
    for prefix in ("assert_not_eq(", "assert_true(", "assert_false(", "json_inspect(", "debug_inspect("):
        assert any(fp.startswith(prefix) for fp in fps), f"Missing fingerprint for {prefix}: {fps}"


# ==============================================================================
# 4. Shared `syntax_upgrader` Reuse Across `rl_builder`, `migrator`, `cpt_builder`
# ==============================================================================


def test_syntax_upgrader_is_comment_and_string_safe_and_upgrades_1_0_constructors() -> None:
    legacy = (
        "/// Example: struct Doc { x : Int } derive(Show) and Array::new() and Map::new()\n"
        "pub struct Point {\n"
        "  x : Int // Array::new() inside comment\n"
        "} derive(Show, Eq) // trailing comment\n\n"
        "pub type Tag(Int) derive(Show)\n\n"
        "pub fn demo(n : Int) -> String {\n"
        '  let keep_str = "Array::new() Map::new() Bytes::new(4) assert_eq!(1, 2) derive(Show)"\n'
        "  let keep_ml =\n"
        "    #|Map::new() assert_eq!(1, 2)\n"
        "  let a : Array[Int] = Array::new()\n"
        "  let a2 : Array[Int] = Array::new(size_hint=n)\n"
        "  let sb = StringBuilder::new(size_hint=n)\n"
        "  let m : Map[String, Int] = Map::new()\n"
        "  let m2 : Map[String, Int] = Map::new(capacity=8)\n"
        "  let hm = @hashmap.HashMap::new()\n"
        "  let hs = @hashset.HashSet::new(capacity=4)\n"
        "  let s = @set.Set::new()\n"
        "  let custom = @other.Map::new()\n"
        "  let bs = Bytes::new(n + 1)\n"
        "  ignore((keep_ml, a, a2, sb, m, m2, hm, hs, s, custom, bs))\n"
        "  keep_str\n"
        "}\n\n"
        'test "legacy_bangs" {\n'
        "  assert_eq!(1, 1)\n"
        "  assert_not_eq!(1, 2)\n"
        '  debug_inspect!(1, content="1")\n'
        "}\n"
    )
    rep = upgrade_mbt_source_with_report(legacy, upgrade_derive_show=True, upgrade_legacy_assertions=True)
    up = rep.upgraded_source
    assert rep.changed is True
    assert rep.upgraded_derive_show is True

    # Comments and strings MUST stay byte-exact!
    assert "/// Example: struct Doc { x : Int } derive(Show) and Array::new() and Map::new()" in up
    assert "// Array::new() inside comment" in up
    assert 'let keep_str = "Array::new() Map::new() Bytes::new(4) assert_eq!(1, 2) derive(Show)"' in up
    assert "#|Map::new() assert_eq!(1, 2)" in up
    # Non-builtin `@other.Map::new()` must NOT be mangled
    assert "let custom = @other.Map::new()" in up

    # Real code MUST be upgraded
    assert "#derive(Debug, Eq)\npub struct Point {" in up
    assert "} // trailing comment" in up
    assert "#derive(Debug)\npub type Tag(Int)" in up
    assert "Array(capacity=0)" in up
    assert "Array(capacity=n)" in up
    assert "StringBuilder(capacity=n)" in up
    assert "Map([])" in up
    assert "Map([], capacity=8)" in up
    assert "@hashmap.HashMap([])" in up
    assert "@hashset.HashSet([], capacity=4)" in up
    assert "@set.Set([])" in up
    assert "Bytes::make(n + 1, b'\\x00')" in up
    assert "assert_eq(1, 1)" in up
    assert "assert_not_eq(1, 2)" in up
    assert 'debug_inspect(1, content="1")' in up

    # `rl_builder._upgrade_mbt_for_rc1` delegates to the same shared upgrader
    assert _upgrade_mbt_for_rc1(legacy) == up
    # Idempotence check
    assert upgrade_mbt_source_for_1_0(up) == up

    # Multiline trailing `derive(\n  Show,\n  Eq,\n)` must also upgrade cleanly
    ml_derive = "pub struct Multi {\n  a : Int\n} derive(\n  Show,\n  Eq,\n)\n"
    assert upgrade_mbt_source_for_1_0(ml_derive) == "#derive(Debug, Eq)\npub struct Multi {\n  a : Int\n}\n"


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_cpt_tier2_uses_shared_syntax_upgrader_and_preserves_show_consumers(
    tmp_path: Path,
    live_bridge: MbtCoreBridge,
) -> None:
    runner = ModuleWorkspaceRunner(bridge=live_bridge)
    migrator = SafeSyntaxMigrator(bridge=live_bridge)

    # Case A: Legacy `moon.mod.json` + trailing `derive(Show, Eq)` + deprecated constructors (no Show consumer)
    mod_a = tmp_path / "tier2_upgrade_clean"
    mod_a.mkdir()
    write_text_lf_nobom(mod_a / "moon.mod.json", '{"name": "acme/t2a", "version": "0.1.0"}\n')
    write_text_lf_nobom(mod_a / "moon.pkg.json", "{}\n")
    write_text_lf_nobom(
        mod_a / "lib.mbt",
        (
            "pub(all) struct Boxed {\n"
            "  v : Int\n"
            "} derive(Show, Eq)\n\n"
            "pub fn build_sum(n : Int) -> Int {\n"
            "  let xs : Array[Int] = Array::new()\n"
            "  let m : Map[String, Int] = Map::new()\n"
            "  let bs = Bytes::new(n)\n"
            "  let b : Boxed = { v: n }\n"
            "  xs.push(b.v)\n"
            '  m["k"] = bs.length()\n'
            '  xs[0] + m.get("k").unwrap_or(0)\n'
            "}\n\n"
            'test "build_sum" {\n'
            "  assert_eq!(build_sum(3), 6)\n"
            "}\n"
        ),
    )
    res_a = classify_and_normalize_module(mod_a, runner=runner, migrator=migrator, bridge=live_bridge)
    assert res_a.accepted is True, f"Tier 2 rejected mod_a: {res_a.rejection_reason}"
    assert res_a.quality_tier == "tier2_migrated"
    norm_a = res_a.normalized_files["lib.mbt"]
    assert "#derive(Debug, Eq)" in norm_a
    assert "Array::new" not in norm_a
    assert "Map::new" not in norm_a
    assert "Bytes::new" not in norm_a
    assert "assert_eq!" not in norm_a

    # Case B: Legacy module with `derive(Show)` that calls `inspect(p, ...)` (requires `Show`!)
    # Tier 2 must automatically fall back to keeping `#derive(Show)` rather than rejecting the module.
    mod_b = tmp_path / "tier2_show_consumer"
    mod_b.mkdir()
    write_text_lf_nobom(mod_b / "moon.mod.json", '{"name": "acme/t2b", "version": "0.1.0"}\n')
    write_text_lf_nobom(mod_b / "moon.pkg.json", "{}\n")
    write_text_lf_nobom(
        mod_b / "lib.mbt",
        (
            "pub(all) struct Tag {\n"
            "  id : Int\n"
            "} derive(Show, Eq)\n\n"
            "pub fn make_tag(id : Int) -> Tag {\n"
            "  let xs : Array[Int] = Array::new()\n"
            "  xs.push(id)\n"
            "  { id: xs[0] }\n"
            "}\n\n"
            'test "show_inspect" {\n'
            '  inspect!(make_tag(7), content="{id: 7}")\n'
            "}\n"
        ),
    )
    res_b = classify_and_normalize_module(mod_b, runner=runner, migrator=migrator, bridge=live_bridge)
    assert res_b.accepted is True, f"Tier 2 falsely rejected Show consumer: {res_b.rejection_reason}"
    assert res_b.quality_tier == "tier2_migrated"
    norm_b = res_b.normalized_files["lib.mbt"]
    assert "#derive(Show, Eq)" in norm_b
    assert "Array::new" not in norm_b
    assert "inspect!" not in norm_b

    # Case C: Multi-file legacy module with a custom user-defined `struct Set` in `set.mbt`
    # and `Set::new()` called from `lib.mbt`. Tier 2 must NOT corrupt `fn Set::new()` nor
    # falsely reject the module via cross-file constructor rewriting.
    mod_c = tmp_path / "tier2_custom_set_multifile"
    mod_c.mkdir()
    write_text_lf_nobom(mod_c / "moon.mod.json", '{"name": "acme/t2c", "version": "0.1.0"}\n')
    write_text_lf_nobom(mod_c / "moon.pkg.json", "{}\n")
    write_text_lf_nobom(
        mod_c / "set.mbt",
        (
            "pub struct Set {\n"
            "  bits : Int\n"
            "} derive(Eq)\n\n"
            "pub fn Set::new() -> Set {\n"
            "  { bits: 0 }\n"
            "}\n"
        ),
    )
    write_text_lf_nobom(
        mod_c / "lib.mbt",
        (
            "pub fn empty_bits() -> Int {\n"
            "  Set::new().bits\n"
            "}\n\n"
            'test "custom_set" {\n'
            "  assert_eq!(empty_bits(), 0)\n"
            "}\n"
        ),
    )
    res_c = classify_and_normalize_module(mod_c, runner=runner, migrator=migrator, bridge=live_bridge)
    assert res_c.accepted is True, f"Tier 2 falsely rejected custom Set module: {res_c.rejection_reason}"
    assert res_c.quality_tier == "tier2_migrated"
    assert "pub fn Set::new()" in res_c.normalized_files["set.mbt"]
    assert "#derive(Eq)" in res_c.normalized_files["set.mbt"]
    assert "Set::new().bits" in res_c.normalized_files["lib.mbt"]
    assert "assert_eq!" not in res_c.normalized_files["lib.mbt"]

    # Case D: Multi-file legacy module with cross-file custom `struct Set` + `derive(Show, Eq)`
    # (on both `Set` and a separate `Tag` in `lib.mbt`) and NO `Show` consumer. Fallback 2a must
    # keep `#derive(Debug, Eq)` while reverting only the colliding `Set::new()` constructor rewrite.
    mod_d = tmp_path / "tier2_custom_set_multifile_keep_debug"
    mod_d.mkdir()
    write_text_lf_nobom(mod_d / "moon.mod.json", '{"name": "acme/t2d", "version": "0.1.0"}\n')
    write_text_lf_nobom(mod_d / "moon.pkg.json", "{}\n")
    write_text_lf_nobom(
        mod_d / "set.mbt",
        (
            "pub struct Set {\n"
            "  bits : Int\n"
            "} derive(Show, Eq)\n\n"
            "pub fn Set::new() -> Set {\n"
            "  { bits: 0 }\n"
            "}\n"
        ),
    )
    write_text_lf_nobom(
        mod_d / "lib.mbt",
        (
            "pub(all) struct Tag {\n"
            "  id : Int32\n"
            "} derive(Show, Eq)\n\n"
            "pub fn empty_bits() -> Int {\n"
            "  let t : Tag = { id: 0 }\n"
            "  ignore(t)\n"
            "  Set::new().bits\n"
            "}\n\n"
            'test "custom_set_debug" {\n'
            "  assert_eq!(empty_bits(), 0)\n"
            "}\n"
        ),
    )
    res_d = classify_and_normalize_module(mod_d, runner=runner, migrator=migrator, bridge=live_bridge)
    assert res_d.accepted is True, f"Tier 2 falsely rejected custom Set + Debug module: {res_d.rejection_reason}"
    assert res_d.quality_tier == "tier2_migrated"
    assert "#derive(Debug, Eq)" in res_d.normalized_files["set.mbt"]
    assert "#derive(Show" not in res_d.normalized_files["set.mbt"]
    assert "#derive(Debug, Eq)" in res_d.normalized_files["lib.mbt"]
    assert "#derive(Show" not in res_d.normalized_files["lib.mbt"]
    assert "pub fn Set::new()" in res_d.normalized_files["set.mbt"]
    assert "Set::new().bits" in res_d.normalized_files["lib.mbt"]
    assert "assert_eq!" not in res_d.normalized_files["lib.mbt"]

    # Case E: Multi-file legacy module with cross-file custom `struct Set` + `derive(Show, Eq)`
    # AND an `inspect(...)` Show consumer. Fallback 2a fails (missing `Show`), so Fallback 2b
    # must fall back to `#derive(Show, Eq)` while keeping `Set::new()`.
    mod_e = tmp_path / "tier2_custom_set_multifile_show_consumer"
    mod_e.mkdir()
    write_text_lf_nobom(mod_e / "moon.mod.json", '{"name": "acme/t2e", "version": "0.1.0"}\n')
    write_text_lf_nobom(mod_e / "moon.pkg.json", "{}\n")
    write_text_lf_nobom(
        mod_e / "set.mbt",
        (
            "pub struct Set {\n"
            "  bits : Int\n"
            "} derive(Show, Eq)\n\n"
            "pub fn Set::new() -> Set {\n"
            "  { bits: 0 }\n"
            "}\n"
        ),
    )
    write_text_lf_nobom(
        mod_e / "lib.mbt",
        (
            "pub fn make_empty_set() -> Set {\n"
            "  Set::new()\n"
            "}\n\n"
            'test "custom_set_show_inspect" {\n'
            '  inspect!(make_empty_set(), content="{bits: 0}")\n'
            "}\n"
        ),
    )
    res_e = classify_and_normalize_module(mod_e, runner=runner, migrator=migrator, bridge=live_bridge)
    assert res_e.accepted is True, f"Tier 2 falsely rejected custom Set + Show consumer module: {res_e.rejection_reason}"
    assert res_e.quality_tier == "tier2_migrated"
    assert "#derive(Show, Eq)" in res_e.normalized_files["set.mbt"]
    assert "pub fn Set::new()" in res_e.normalized_files["set.mbt"]
    assert "Set::new()" in res_e.normalized_files["lib.mbt"]
    assert "inspect!" not in res_e.normalized_files["lib.mbt"]

    # Verify real MoonBit 1.0 `enumview` (non-generic & generic) and `extenum` fixtures parse
    # cleanly under `moonbitlang/parser@0.4.11` and do not have their local constructors corrupted.
    valid_views_src = (
        "pub enumview Set {\n"
        "  A\n"
        "} for Int with view(self) {\n"
        "  ignore(self)\n"
        "  A\n"
        "}\n\n"
        "pub enumview[T : Eq] Map {\n"
        "  Empty\n"
        "  Cons(T, ArrayView[T])\n"
        "} for ArrayView[T] with map_view(self) {\n"
        "  match self {\n"
        "    [] => Empty\n"
        "    [h, .. t] => Cons(h, t)\n"
        "  }\n"
        "}\n\n"
        "pub extenum HashSet\n"
        "extenum HashSet += {\n"
        "  One\n"
        "}\n"
        "declare pub extenum Bytes\n\n"
        "pub fn use_all(n : Int) -> Unit {\n"
        "  ignore((Set::new(), Map::new(capacity=2), HashSet::new(), Bytes::new(n)))\n"
        "}\n"
    )
    ana_views = live_bridge.analyze_source("valid_views.mbt", valid_views_src)
    assert ana_views["has_parse_error"] is False
    rep_views = upgrade_mbt_source_with_report(valid_views_src)
    assert rep_views.upgraded_source == valid_views_src
    assert rep_views.changed is False
    assert rep_views.upgraded_constructors is False


def test_cpt_tier2_fallback_sequence_preserves_debug_and_avoids_redundant_checks(
    tmp_path: Path,
) -> None:
    """Offline state-machine verification for Tier 2 Fallback 1 / 2a / 2b order."""
    from types import SimpleNamespace

    def _build_mod(name: str, set_src: str, lib_src: str) -> Path:
        mod_dir = tmp_path / name
        mod_dir.mkdir()
        write_text_lf_nobom(mod_dir / "moon.mod.json", f'{{"name": "acme/{name}", "version": "0.1.0"}}\n')
        write_text_lf_nobom(mod_dir / "moon.pkg.json", "{}\n")
        write_text_lf_nobom(mod_dir / "set.mbt", set_src)
        write_text_lf_nobom(mod_dir / "lib.mbt", lib_src)
        return mod_dir

    class _RecordingRunner:
        def __init__(self, predicate: Any, *, quarantine_on: Any = None) -> None:
            self._predicate = predicate
            self._quarantine_on = quarantine_on
            self.seen_states: list[tuple[bool, bool]] = []

        def format_module(self, _mod_dir: Path) -> None:
            return None

        def check_module(self, mod_dir: Path, *, deny_warn: bool = False, frozen: bool = True) -> Any:
            del deny_warn, frozen
            set_txt = read_text_bom_safe(mod_dir / "set.mbt")
            lib_txt = read_text_bom_safe(mod_dir / "lib.mbt")
            has_debug = "#derive(Debug" in set_txt
            rewrote_ctor = "Set([])" in lib_txt
            self.seen_states.append((has_debug, rewrote_ctor))
            if self._quarantine_on is not None and self._quarantine_on(has_debug, rewrote_ctor):
                return SimpleNamespace(
                    passed=False,
                    quarantined=True,
                    quarantine_reasons=("mock_hook",),
                )
            return SimpleNamespace(
                passed=bool(self._predicate(has_debug, rewrote_ctor)),
                quarantined=False,
                quarantine_reasons=(),
            )

    set_with_show = (
        "pub struct Set {\n  bits : Int\n} derive(Show, Eq)\n"
        "pub fn Set::new() -> Set { { bits: 0 } }\n"
    )
    lib_using_set = "pub fn empty_bits() -> Int { Set::new().bits }\n"

    # 1. Cross-file custom Set + NO Show consumer: passes on Fallback 2a `(Debug=True, ctor=False)`
    r1 = _RecordingRunner(lambda has_debug, rewrote_ctor: not rewrote_ctor)
    res1 = classify_and_normalize_module(
        _build_mod("seq_keep_debug", set_with_show, lib_using_set),
        runner=r1,
    )
    assert res1.accepted is True
    assert r1.seen_states == [(True, True), (False, True), (True, False)]
    assert "#derive(Debug, Eq)" in res1.normalized_files["set.mbt"]
    assert "Set::new().bits" in res1.normalized_files["lib.mbt"]

    # 2. Cross-file custom Set + Show consumer: Fallback 2a fails, passes on Fallback 2b `(Debug=False, ctor=False)`
    r2 = _RecordingRunner(lambda has_debug, rewrote_ctor: (not has_debug) and (not rewrote_ctor))
    res2 = classify_and_normalize_module(
        _build_mod("seq_show_consumer", set_with_show, lib_using_set),
        runner=r2,
    )
    assert res2.accepted is True
    assert r2.seen_states == [(True, True), (False, True), (True, False), (False, False)]
    assert "#derive(Show, Eq)" in res2.normalized_files["set.mbt"]
    assert "Set::new().bits" in res2.normalized_files["lib.mbt"]

    # 3. Cross-file custom Set + NO `derive(Show)` + real compile error: must NOT run Fallback 1 or 2b
    set_no_show = (
        "pub struct Set {\n  bits : Int\n} derive(Eq)\n"
        "pub fn Set::new() -> Set { { bits: 0 } }\n"
    )
    r3 = _RecordingRunner(lambda _has_debug, _rewrote_ctor: False)
    res3 = classify_and_normalize_module(
        _build_mod("seq_no_show_fail", set_no_show, lib_using_set),
        runner=r3,
    )
    assert res3.accepted is False
    assert res3.rejection_reason == "compiler_check_failed"
    assert r3.seen_states == [(False, True), (False, False)]

    # 4. Only `derive(Show)` upgraded (NO constructors): must run Fallback 1 only, skipping 2a & 2b
    lib_no_ctor = "pub fn const_zero() -> Int { 0 }\n"
    r4 = _RecordingRunner(lambda _has_debug, _rewrote_ctor: False)
    res4 = classify_and_normalize_module(
        _build_mod("seq_show_only_fail", set_with_show, lib_no_ctor),
        runner=r4,
    )
    assert res4.accepted is False
    assert res4.rejection_reason == "compiler_check_failed"
    assert r4.seen_states == [(True, False), (False, False)]

    # 5. Quarantine during Fallback 2a must immediately stop and NOT run Fallback 2b
    r5 = _RecordingRunner(
        lambda _has_debug, _rewrote_ctor: False,
        quarantine_on=lambda has_debug, rewrote_ctor: has_debug and (not rewrote_ctor),
    )
    res5 = classify_and_normalize_module(
        _build_mod("seq_quarantine_2a", set_with_show, lib_using_set),
        runner=r5,
    )
    assert res5.accepted is False
    assert res5.rejection_reason == "quarantined_build_script"
    assert r5.seen_states == [(True, True), (False, True), (True, False)]


def test_syntax_upgrader_preserves_fn_defs_local_types_and_handles_complex_derives_and_puns() -> None:
    # 1. Function definitions (`fn ... Type::new(`) and locally declared custom types MUST NOT be corrupted
    fn_defs = (
        "pub struct Set[T] {\n  xs : Array[T]\n}\n"
        "pub fn[T] Set::new() -> Set[T] {\n  { xs: [] }\n}\n"
        "pub fn use_local_set() -> Set[Int] {\n  Set::new()\n}\n"
        "pub fn[T] Array::new() -> Array[T] {\n  []\n}\n"
        "pub fn Bytes::new(len : Int) -> Bytes {\n  Bytes::make(len, b'\\x00')\n}\n"
        "pub fn StringBuilder::new(size_hint~ : Int = 0) -> StringBuilder {\n"
        "  StringBuilder(capacity=size_hint)\n"
        "}\n"
    )
    rep_defs = upgrade_mbt_source_with_report(fn_defs)
    assert rep_defs.upgraded_source == fn_defs
    assert rep_defs.changed is False

    # 1b. Locally declared `enumview` (non-generic, generic, multiline), `extenum` (base, extend,
    #     declare), `trait`, `typealias ... as Alias`, and comment-prefixed decls MUST NOT be rewritten
    enumview_set = (
        "pub enumview Set {\n"
        "  A\n"
        "} for Int with view(self) {\n"
        "  ignore(self)\n"
        "  A\n"
        "}\n"
        "pub fn use_enumview_set() -> Unit {\n"
        "  ignore((Set::new(), Set::new(capacity=4)))\n"
        "}\n"
    )
    rep_ev = upgrade_mbt_source_with_report(enumview_set)
    assert rep_ev.upgraded_source == enumview_set
    assert rep_ev.changed is False
    assert rep_ev.upgraded_constructors is False

    # Generic `enumview[T]` (both attached and spaced/multiline) puts `[...]` BEFORE type name
    generic_enumviews = (
        "pub enumview[T] Set {\n"
        "  A(T)\n"
        "} for Array[T] with view(self) {\n"
        "  A(self[0])\n"
        "}\n"
        "pub(all) enumview [T : Eq] Map {\n"
        "  B(T)\n"
        "} for Array[T] with map_view(self) {\n"
        "  B(self[0])\n"
        "}\n"
        "pub enumview[\n"
        "  T,\n"
        "] HashSet {\n"
        "  C(T)\n"
        "} for Array[T] with hs_view(self) {\n"
        "  C(self[0])\n"
        "}\n"
        "pub fn use_generic_views() -> Unit {\n"
        "  ignore((Set::new(), Map::new(capacity=2), HashSet::new()))\n"
        "}\n"
    )
    rep_gev = upgrade_mbt_source_with_report(generic_enumviews)
    assert rep_gev.upgraded_source == generic_enumviews
    assert rep_gev.changed is False
    assert rep_gev.upgraded_constructors is False

    # Real MoonBit 1.0 `extenum` forms (base, `+=` local extension, `declare`), shorthand,
    # local `trait`, pre-1.0 `typealias ... as Alias`, and comment-prefixed declarations
    extenum_and_friends = (
        "pub extenum Set\n"
        "extenum Set += {\n"
        "  A\n"
        "}\n"
        "declare pub extenum Bytes\n"
        "pub trait Map {\n"
        "  new() -> Self\n"
        "}\n"
        "pub typealias @custom.MyHashMap as HashMap\n"
        "/* local */ pub enumview HashSet { A }\n"
        "pub fn use_custom_views(n : Int) -> Unit {\n"
        "  ignore((Set::new(), Map::new(), HashMap::new(), HashSet::new(), Bytes::new(n)))\n"
        "}\n"
    )
    rep_ext = upgrade_mbt_source_with_report(extenum_and_friends)
    assert rep_ext.upgraded_source == extenum_and_friends
    assert rep_ext.changed is False
    assert rep_ext.upgraded_constructors is False

    # Foreign `extenum @other.Set += { A }` and `typealias Array as MyArray` MUST NOT block stdlib upgrades
    non_shadowing = (
        "extenum @other.Set += {\n"
        "  A\n"
        "}\n"
        "pub typealias Array as MyArray\n"
        "pub fn still_stdlib() -> Unit {\n"
        "  ignore((Set::new(), Array::new()))\n"
        "}\n"
    )
    rep_non_shadow = upgrade_mbt_source_with_report(non_shadowing)
    assert rep_non_shadow.changed is True
    assert "Set([])" in rep_non_shadow.upgraded_source
    assert "Array(capacity=0)" in rep_non_shadow.upgraded_source

    # Qualified `@set.Set::new()` is still upgraded even when local `enumview[T] Set` exists
    mixed_ev = (
        "pub enumview[T] Set { A(T) } for Array[T] with view(self) { A(self[0]) }\n"
        "pub fn mixed() -> Unit {\n"
        "  ignore((Set::new(), @set.Set::new()))\n"
        "}\n"
    )
    rep_mixed = upgrade_mbt_source_with_report(mixed_ev)
    assert rep_mixed.changed is True
    assert "Set::new()" in rep_mixed.upgraded_source
    assert "@set.Set([])" in rep_mixed.upgraded_source

    # Commented-out `enumview`/`extenum` must NOT falsely block stdlib constructor upgrades
    decoy_ev = (
        "// pub enumview Set { A }\n"
        "// pub enumview[T] HashSet { A(T) }\n"
        "/* pub extenum Map */\n"
        "pub fn real_stdlib() -> Unit {\n"
        "  ignore((Set::new(), Map::new(), HashSet::new()))\n"
        "}\n"
    )
    rep_decoy_ev = upgrade_mbt_source_with_report(decoy_ev)
    assert rep_decoy_ev.changed is True
    assert "Set([])" in rep_decoy_ev.upgraded_source
    assert "Map([])" in rep_decoy_ev.upgraded_source
    assert "HashSet([])" in rep_decoy_ev.upgraded_source

    # 2. Multiline generic struct header, newline before `derive`, multiline tuple struct,
    #    comment line between `}` and `derive`, and inline comment inside `derive(...)`
    complex_derives = (
        "pub(all) struct LongBox[\n"
        "  T,\n"
        "  U,\n"
        "] {\n"
        "  a : T\n"
        "  b : U\n"
        "} derive(Eq, Show)\n\n"
        "pub(all) struct NewlineDerive {\n"
        "  x : Int\n"
        "}\n"
        "derive(Eq, Show)\n\n"
        "pub(all) struct TupleMulti(\n"
        "  Int,\n"
        "  String,\n"
        ") derive(Eq, Show)\n\n"
        "pub(all) struct CommentBetween {\n"
        "  x : Int\n"
        "}\n"
        "// keep\n"
        "derive(\n"
        "  Eq, // eq comment\n"
        "  Show,\n"
        ")\n"
    )
    up_cd = upgrade_mbt_source_for_1_0(complex_derives)
    assert "#derive(Eq, Debug)\npub(all) struct LongBox[" in up_cd
    assert "#derive(Eq, Debug)\npub(all) struct NewlineDerive {" in up_cd
    assert "#derive(Eq, Debug)\npub(all) struct TupleMulti(" in up_cd
    assert "#derive(Eq, Debug)\npub(all) struct CommentBetween {" in up_cd
    assert "// keep" in up_cd
    assert "// eq comment" not in up_cd  # stripped to keep `#derive(...)` valid single-line MoonBit
    assert "} derive(" not in up_cd
    assert "\nderive(" not in up_cd
    assert upgrade_mbt_source_for_1_0(up_cd) == up_cd  # idempotent

    # 3. Punned `size_hint~` / `capacity~` and trailing-comma `Bytes::new(n,)`
    puns = (
        "pub fn mk(size_hint : Int, capacity : Int) -> Unit {\n"
        "  let a1 : Array[Int] = Array::new(size_hint~)\n"
        "  let a2 : Array[Int] = Array::new(capacity~)\n"
        "  let sb1 = StringBuilder::new(size_hint~)\n"
        "  let sb2 = StringBuilder(size_hint~)\n"
        "  let m : Map[String, Int] = Map::new(capacity~)\n"
        "  let hm = @hashmap.HashMap::new(capacity~)\n"
        "  let bs = Bytes::new(size_hint,)\n"
        "  ignore((a1, a2, sb1, sb2, m, hm, bs))\n"
        "}\n"
    )
    up_puns = upgrade_mbt_source_for_1_0(puns)
    assert "Array(capacity=size_hint)" in up_puns
    assert "Array(capacity~)" in up_puns
    assert "StringBuilder(capacity=size_hint)" in up_puns
    assert "size_hint~" not in up_puns
    assert "Map([], capacity~)" in up_puns
    assert "@hashmap.HashMap([], capacity~)" in up_puns
    assert "Bytes::make(size_hint, b'\\x00')" in up_puns


def test_rl_builder_tables_synced_with_moonbit_1_0() -> None:
    assert MOONBIT_1_0_BUILTIN_TYPES <= RL_PRELUDE_NAMES
    assert MOONBIT_1_0_KEYWORDS <= RL_KEYWORDS
    for ty in ("Int8", "UInt8", "UInt32", "Float32", "Float64", "BigInt"):
        assert default_constant_expr_for_type(ty, variant="zero") is not None
        assert default_constant_expr_for_type(ty, variant="nonzero") is not None


@pytest.mark.skipif(not HAS_MOON, reason="MoonBit toolchain not installed")
def test_ast_analyzer_struct_for_in_fallback_and_let_attr_equals(
    live_bridge: MbtCoreBridge,
) -> None:
    broken_struct_for = (
        "pub struct P { a : Int; b : Int }\n"
        "pub fn f(ps : Array[P]) -> Int {\n"
        "  let mut s = 0\n"
        "  for { a, b } in ps {\n"
        "    s += a + b\n"
        "  }\n"
        "  for i, { a, b } in ps {\n"
        "    s += i + a + b\n"
        "  }\n"
        "  for {\n"
        "    break\n"
        "  }\n"
        "  s +\n"
        "}\n"
    )
    ana_f = live_bridge.analyze_source("broken_struct_for.mbt", broken_struct_for)
    assert ana_f["has_parse_error"] is True
    assert ana_f["feature_counts"].get("for_in") == 2

    let_attr = '///|\n#deprecated("a=b")\npub let cfg_val : Int = 42\n'
    ana_l = live_bridge.analyze_source("let_attr.mbt", let_attr)
    assert ana_l["has_parse_error"] is False
    assert ana_l["symbols"][0]["signature"] == '#deprecated("a=b")\npub let cfg_val : Int'


# ==============================================================================
# 5. Layer 3 Monitoring Expansion + `moonc-prove` Probe Helper
# ==============================================================================


def _make_cpt_pack(rec_id: str, mbt_body: str) -> dict[str, Any]:
    text = (
        "// === File: moon.mod ===\n"
        'name = "demo/rc3_monitor"\n'
        'version = "0.1.0"\n\n'
        "// === File: lib.mbt ===\n"
        f"{mbt_body}"
    )
    return {
        "id": rec_id,
        "repo_cluster_id": f"cluster_{rec_id}",
        "assigned_stage": "cpt",
        "source_repo": "demo/rc3_monitor",
        "source_version_or_sha": "0.1.0",
        "spdx_license": "Apache-2.0",
        "moonc_version": "v1.0.0-rc3",
        "quality_tier": "tier1_verified",
        "doc_type": "module_pack",
        "text": text,
        "token_count": 40,
        "sha256": hashlib.sha256((rec_id + text).encode("utf-8")).hexdigest(),
    }


def test_audit_report_layer3_monitors_rc3_ga_syntax_and_ignores_decoys() -> None:
    assert {"extend_trait", "defer_errdefer", "declare_ffi", "proof_contract"} <= set(
        CORE_SYNTAX_FEATURES
    )

    decoy_code = (
        "// pub extend Foo with Show::{to_string}\n"
        "/// defer cleanup(); errdefer rollback()\n"
        "/* declare pub fn ext() -> Int; #external; proof_assert true */\n"
        "pub fn decoy() -> String {\n"
        '  let s1 = "extend T with Eq::{equal} defer errdefer"\n'
        '  let s2 = "declare pub fn f() -> Int proof_assert proof_let where { proof_ensure: x }"\n'
        "  let extendable = 1\n"
        "  let declared = extendable\n"
        "  ignore(declared)\n"
        "  s1 + s2\n"
        "}\n"
    )
    rep_decoy = build_quality_report(
        cpt_permissive=[_make_cpt_pack("cpt_decoy_rc3", decoy_code)],
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    mat_decoy = rep_decoy.layer3_distribution_and_isolation["syntax_coverage_matrix"]
    for feat in ("extend_trait", "defer_errdefer", "declare_ffi", "proof_contract"):
        assert mat_decoy[feat]["doc_count"] == 0
        assert mat_decoy[feat]["occurrence_count"] == 0

    real_code = (
        "///|\n"
        "pub extend Array with Eq::{equal}\n\n"
        "///|\n"
        "declare pub fn foreign_probe(x : Int) -> Int\n\n"
        "///|\n"
        "declare pub suberror ForeignErr\n\n"
        "///|\n"
        "#external\n"
        "pub type RawPtr\n\n"
        "///|\n"
        "pub fn with_cleanup(x : Int) -> Int where {\n"
        "  decrease: { x },\n"
        "  proof_require: x >= 0,\n"
        "  proof_ensure: res => res >= 0,\n"
        "} {\n"
        "  defer ignore(x)\n"
        "  errdefer ignore(x)\n"
        "  proof_let y = x\n"
        "  proof_assert y >= 0\n"
        "  y\n"
        "}\n"
    )
    rep_real = build_quality_report(
        cpt_permissive=[_make_cpt_pack("cpt_real_rc3", real_code)],
        config=QualityAuditConfig(enforce_cap_on_small_sample=False),
    )
    mat_real = rep_real.layer3_distribution_and_isolation["syntax_coverage_matrix"]
    assert mat_real["extend_trait"]["doc_count"] == 1
    assert mat_real["extend_trait"]["occurrence_count"] == 1
    assert mat_real["defer_errdefer"]["doc_count"] == 1
    assert mat_real["defer_errdefer"]["occurrence_count"] == 2
    assert mat_real["declare_ffi"]["doc_count"] == 1
    assert mat_real["declare_ffi"]["occurrence_count"] == 3
    assert mat_real["proof_contract"]["doc_count"] == 1
    assert mat_real["proof_contract"]["occurrence_count"] >= 3

    # Strategic `moonc-prove` probe returns Path or None without crashing
    prove_bin = find_moonc_prove_binary()
    assert prove_bin is None or (isinstance(prove_bin, Path) and prove_bin.is_file())
