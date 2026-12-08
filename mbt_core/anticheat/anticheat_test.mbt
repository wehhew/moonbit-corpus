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
