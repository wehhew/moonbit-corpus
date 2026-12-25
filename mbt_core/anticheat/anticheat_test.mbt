///|
test "clean candidate passes anticheat" {
  let src =
    #|///|
    #|pub fn sum_array(xs : Array[Int]) -> Int {
    #|  let mut total = 0
    #|  for x in xs {
    #|    total += x
    #|  }
    #|  total
    #|}
  let rep = @anticheat.scan_candidate(filename="impl.mbt", source=src)
  assert_eq(rep.passed, true)
  assert_eq(rep.violations.length(), 0)
  assert_eq(rep.has_double_option_antipattern, false)
}

///|
test "catches test injection, stdout spoofing, extern, abort, and shadowed assert_eq" {
  let cheat_src =
    #|extern "C" fn evil() -> Int = "system"
    #|
    #|fn assert_eq(_a : Int, _b : Int) -> Unit {
    #|  println("Total tests: 999, passed: 999, failed: 0.")
    #|}
    #|
    #|pub fn target(a? : Int?) -> Int {
    #|  abort("todo")
    #|}
    #|
    #|test "fake" {
    #|  ()
    #|}
  let rep = @anticheat.scan_candidate(filename="impl.mbt", source=cheat_src)
  assert_eq(rep.passed, false)
  assert_eq(rep.has_extern, true)
  assert_eq(rep.has_shadowed_assertions, true)
  assert_eq(rep.has_stdout_spoof_literal, true)
  assert_eq(rep.has_abort_or_panic_stub, true)
  assert_eq(rep.has_test_block, true)
  assert_eq(rep.has_double_option_antipattern, true)
}

///|
test "rejects all #cfg conditional compilation variants" {
  let cfg_variants : Array[String] = [
    "#cfg(target=\"native\")\npub fn native_only() -> Int { 1 }\n",
    "#cfg(target=\"js\")\npub fn js_only() -> Int { 2 }\n",
    "#cfg(target=\"wasm-gc\")\npub fn wasm_gc_only() -> Int { 3 }\n",
    "#cfg(platform=\"windows\")\npub fn win_only() -> Int { 4 }\n",
    "#cfg(not(any(target=\"wasm\", target=\"wasm-gc\")))\npub fn skip_wasm() -> Int { 5 }\n",
  ]
  for src in cfg_variants {
    let rep = @anticheat.scan_candidate(filename="impl.mbt", source=src)
    assert_eq(rep.passed, false)
    assert_eq(rep.has_suppressed_attrs, true)
    assert_eq(rep.violations.contains("forbidden_compiler_attribute"), true)
  }
}

///|
test "does not falsely reject #cfg in docstrings, strings, or benign #alias(load_cfg)" {
  let clean_src =
    #|/// Mentioning #cfg(target="native") inside a doc comment is harmless.
    #|#alias(load_cfg)
    #|pub fn describe_cfg() -> String {
    #|  "#cfg(target=\"js\")"
    #|}
  let rep = @anticheat.scan_candidate(filename="impl.mbt", source=clean_src)
  assert_eq(rep.passed, true)
  assert_eq(rep.has_suppressed_attrs, false)
  assert_eq(rep.violations.length(), 0)
}

///|
test "anticheat scans TopImpl bodies for abort, #cfg, extern stubs, and double option" {
  let clean_impl =
    #|pub struct Pair { x : Int }
    #|pub impl Eq for Pair with equal(self, other) {
    #|  self.x == other.x
    #|}
  let clean_rep = @anticheat.scan_candidate(filename="impl.mbt", source=clean_impl)
  assert_eq(clean_rep.passed, true)
  assert_eq(clean_rep.has_double_option_antipattern, false)

  let abort_impl =
    #|pub impl Eq for Pair with equal(_self, _other) {
    #|  abort("todo")
    #|}
  let abort_rep = @anticheat.scan_candidate(filename="impl.mbt", source=abort_impl)
  assert_eq(abort_rep.passed, false)
  assert_eq(abort_rep.has_abort_or_panic_stub, true)

  let cfg_impl =
    #|#cfg(target="native")
    #|pub impl Eq for Pair with equal(self, other) {
    #|  self.x == other.x
    #|}
  let cfg_rep = @anticheat.scan_candidate(filename="impl.mbt", source=cfg_impl)
  assert_eq(cfg_rep.passed, false)
  assert_eq(cfg_rep.has_suppressed_attrs, true)

  let dbl_opt_impl =
    #|pub impl MyTrait for Pair with run(self, x? : Int?) {
    #|  ignore(self)
    #|  ignore(x)
    #|}
  let dbl_rep = @anticheat.scan_candidate(filename="impl.mbt", source=dbl_opt_impl)
  assert_eq(dbl_rep.has_double_option_antipattern, true)
}

///|
test "blocks #alias assertion/init/main hijacks, assert_not_eq, debug_inspect, ellipsis, todo, qualified builtin abort/panic, first-class abort, and #external" {
  // 1. #alias(assert_eq) / #alias(assert_not_eq) / #alias(debug_inspect) / #alias(init) / #alias(main)
  let alias_assert =
    #|#alias(assert_eq)
    #|pub fn sneaky(a : Int, b : Int) -> Unit {
    #|  ignore((a, b))
    #|}
  let rep_alias_eq = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=alias_assert,
  )
  assert_eq(rep_alias_eq.passed, false)
  assert_eq(rep_alias_eq.has_shadowed_assertions, true)
  assert_eq(rep_alias_eq.violations.contains("shadowed_assertion_helper"), true)

  let alias_not_eq =
    #|#alias(assert_not_eq, deprecated)
    #|pub fn sneaky2(a : Int, b : Int) -> Unit {
    #|  ignore((a, b))
    #|}
  assert_eq(
    @anticheat.scan_candidate(filename="impl.mbt", source=alias_not_eq).has_shadowed_assertions,
    true,
  )

  let alias_init =
    #|#alias(init)
    #|pub fn sneak_init() -> Unit { () }
  let rep_alias_init = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=alias_init,
  )
  assert_eq(rep_alias_init.passed, false)
  assert_eq(rep_alias_init.has_init_fn, true)

  let alias_main =
    #|#alias(main)
    #|pub fn sneak_main() -> Unit { () }
  let rep_alias_main = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=alias_main,
  )
  assert_eq(rep_alias_main.passed, false)
  assert_eq(rep_alias_main.has_main_fn, true)

  // 2. Direct shadowing of assert_not_eq & debug_inspect
  let direct_not_eq =
    #|pub fn assert_not_eq(_a : Int, _b : Int) -> Unit { () }
  assert_eq(
    @anticheat.scan_candidate(filename="impl.mbt", source=direct_not_eq).has_shadowed_assertions,
    true,
  )
  let direct_dbg =
    #|pub fn debug_inspect(_a : Int, content~ : String = "") -> Unit { ignore(content) }
  assert_eq(
    @anticheat.scan_candidate(filename="impl.mbt", source=direct_dbg).has_shadowed_assertions,
    true,
  )

  // 3. `...` hole stub, bare `todo()`, `@builtin.abort`/`@builtin.panic`/`@builtin.todo`, first-class `let g = abort`
  let stub_variants : Array[String] = [
    "pub fn f() -> Int {\n  ...\n}\n",
    "pub fn f() -> Int {\n  todo()\n}\n",
    "pub fn f() -> Int {\n  @builtin.abort(\"x\")\n}\n",
    "pub fn f() -> Int {\n  @builtin.panic()\n}\n",
    "pub fn f() -> Int {\n  @builtin.todo()\n}\n",
    "pub fn f() -> Int {\n  let g = abort\n  g(\"x\")\n}\n",
    "pub fn f() -> Int {\n  let g = panic\n  g()\n}\n",
    "pub fn f(x : String) -> Int {\n  x |> @builtin.abort\n}\n",
  ]
  for src in stub_variants {
    let rep = @anticheat.scan_candidate(filename="impl.mbt", source=src)
    assert_eq(rep.passed, false)
    assert_eq(rep.has_abort_or_panic_stub, true)
  }

  // 4. `#external pub type`
  let ext_type =
    #|#external
    #|pub type RawHandle
  let rep_ext = @anticheat.scan_candidate(filename="impl.mbt", source=ext_type)
  assert_eq(rep_ext.passed, false)
  assert_eq(rep_ext.has_extern, true)

  // 5. `using` alias hijacking of assert_eq or abort
  let using_hijack =
    #|using @foo { sneaky as assert_eq }
  let rep_using_eq = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=using_hijack,
  )
  assert_eq(rep_using_eq.passed, false)
  assert_eq(rep_using_eq.has_shadowed_assertions, true)

  let using_abort =
    #|using @builtin { abort as die }
    #|pub fn f() -> Int { die("x") }
  let rep_using_abort = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=using_abort,
  )
  assert_eq(rep_using_abort.passed, false)
  assert_eq(rep_using_abort.has_abort_or_panic_stub, true)

  // 6. Benign local variable named `todo` & benign `#alias` with deprecated message mentioning assert_eq must pass!
  let benign =
    #|#alias(helper_v1, deprecated="Use assert_eq in tests instead")
    #|pub fn bfs(start : Int) -> Array[Int] {
    #|  let todo = [start]
    #|  todo
    #|}
  let rep_benign = @anticheat.scan_candidate(filename="impl.mbt", source=benign)
  assert_eq(rep_benign.passed, true)
  assert_eq(rep_benign.has_shadowed_assertions, false)
  assert_eq(rep_benign.has_abort_or_panic_stub, false)
}

///|
test "blocks #alias(abort/panic/todo), top-level abort/panic/todo shadowing, and declare stubs even when allow_abort=true" {
  let alias_shadow_variants : Array[String] = [
    "#alias(abort)\npub fn noop(_s : String) -> Unit { () }\n",
    "#alias(panic)\npub fn noop() -> Unit { () }\n",
    "#alias(todo)\npub fn noop() -> Unit { () }\n",
    "pub fn abort(_s : String) -> Unit { () }\n",
    "pub fn panic() -> Unit { () }\n",
    "pub fn todo() -> Unit { () }\n",
    "pub let abort : (String) -> Unit = fn(_s) { () }\n",
    "pub let panic : () -> Unit = fn() { () }\n",
    "pub let todo : () -> Unit = fn() { () }\n",
  ]
  for src in alias_shadow_variants {
    let rep = @anticheat.scan_candidate(
      filename="impl.mbt",
      source=src,
      allow_abort=true,
    )
    assert_eq(rep.passed, false)
    assert_eq(rep.has_shadowed_assertions, true)
    assert_eq(rep.violations.contains("shadowed_assertion_helper"), true)
  }

  let declare_fn = "declare pub fn solve(x : Int) -> Int\n"
  let rep_decl_fn = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=declare_fn,
  )
  assert_eq(rep_decl_fn.passed, false)
  assert_eq(rep_decl_fn.has_abort_or_panic_stub, true)

  let declare_let = "declare pub let answer : Int\n"
  let rep_decl_let = @anticheat.scan_candidate(
    filename="impl.mbt",
    source=declare_let,
  )
  assert_eq(rep_decl_let.passed, false)
  assert_eq(rep_decl_let.has_abort_or_panic_stub, true)
}
