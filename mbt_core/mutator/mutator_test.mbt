///|
test "migrate_legacy_assertions strips bang on macros without touching strings or comments" {
  let src =
    #|/// Example: assert_eq!(1, 1)
    #|fn demo() -> String {
    #|  let msg = "keep assert_eq!(x, y) inside string"
    #|  msg
    #|}
    #|
    #|test {
    #|  assert_eq!(1 + 1, 2)
    #|  inspect!(demo(), content="keep assert_eq!(x, y) inside string")
    #|}
  let res = @mutator.migrate_legacy_assertions(src)
  assert_eq(res.changed, true)
  assert_eq(res.replaced_count, 2)
  assert_eq(res.replaced_macros, ["assert_eq", "inspect"])
  assert_true(res.migrated_source.contains("assert_eq(1 + 1, 2)"))
  assert_true(res.migrated_source.contains("inspect(demo(), content="))
  assert_true(
    res.migrated_source.contains("\"keep assert_eq!(x, y) inside string\""),
  )
  assert_true(res.migrated_source.contains("/// Example: assert_eq!(1, 1)"))
}

///|
test "inject_compile_error creates deterministic syntax or type error" {
  let src =
    #|pub fn add_mut(x : Int) -> Int {
    #|  let mut acc = x
    #|  acc = acc + 1
    #|  acc
    #|}
  let mutated = @mutator.inject_compile_error(src, 0)
  assert_true(mutated is Some(_))
}

///|
test "inject_compile_error cycles across diverse semantic error categories before fat-arrow syntax" {
  let src =
    #|pub(all) suberror CalcErr {
    #|  ZeroDiv
    #|}
    #|
    #|fn step_inc(v : Int) -> Int {
    #|  v + 1
    #|}
    #|
    #|pub fn process(xs : Array[Int], flag : Bool, opt : Int?) -> Int raise CalcErr {
    #|  if !flag {
    #|    raise ZeroDiv
    #|  }
    #|  let mut total = xs.length()
    #|  total = step_inc(total)
    #|  let extra = match opt {
    #|    Some(v) => v
    #|    None => 0
    #|  }
    #|  total + extra
    #|}
  let seen_kinds : Array[String] = []
  for seed in 0..<10 {
    match @mutator.inject_compile_error(src, seed) {
      Some(m) => {
        assert_true(m.mutated_source != src)
        seen_kinds.push(m.mutation_kind)
      }
      None => fail("expected mutation for seed \{seed}")
    }
  }
  assert_true(seen_kinds.contains("return_type_mismatch"))
  assert_true(seen_kinds.contains("param_type_mismatch"))
  assert_true(seen_kinds.contains("missing_mut_modifier"))
  assert_true(seen_kinds.contains("missing_raise_or_try"))
  assert_true(seen_kinds.contains("wrong_method_name"))
  assert_true(seen_kinds.contains("wrong_arity_call"))
  assert_true(seen_kinds.contains("non_exhaustive_match"))
  assert_true(seen_kinds.contains("invalid_fn_visibility"))
  assert_true(seen_kinds.contains("invalid_return_fat_arrow"))
  // Seed 0 must NOT default to `[E3002]` fat-arrow when semantic categories exist
  assert_true(seen_kinds[0] != "invalid_return_fat_arrow")
}

///|
test "inject_compile_error produces exact expected edits for method, arity, match, raise, and visibility" {
  let src =
    #|pub(all) suberror ParseErr {
    #|  Bad
    #|}
    #|
    #|fn helper(a : Int) -> Int raise ParseErr {
    #|  if a < 0 {
    #|    raise Bad
    #|  }
    #|  a
    #|}
    #|
    #|pub fn run_check(xs : Array[Int], opt : Int?) -> Int {
    #|  let res = try? helper(xs.length())
    #|  match opt {
    #|    Some(v) => v + res.unwrap_or(0)
    #|    None => 0
    #|  }
    #|}
  let mut saw_len = false
  let mut saw_arity = false
  let mut saw_match = false
  let mut saw_try = false
  let mut saw_vis = false
  for seed in 0..<12 {
    if @mutator.inject_compile_error(src, seed) is Some(m) {
      if m.mutation_kind == "wrong_method_name" &&
        m.mutated_source.contains("xs.len()") {
        saw_len = true
      }
      if m.mutation_kind == "wrong_arity_call" &&
        m.mutated_source.contains(", 0)") {
        saw_arity = true
      }
      if m.mutation_kind == "non_exhaustive_match" &&
        !m.mutated_source.contains("None => 0") {
        saw_match = true
      }
      if m.mutation_kind == "missing_raise_or_try" &&
        (!m.mutated_source.contains("raise ParseErr") ||
        !m.mutated_source.contains("try?")) {
        saw_try = true
      }
      if m.mutation_kind == "invalid_fn_visibility" &&
        m.mutated_source.contains("pub(all) fn run_check") {
        saw_vis = true
      }
    }
  }
  assert_true(saw_len)
  assert_true(saw_arity)
  assert_true(saw_match)
  assert_true(saw_try)
  assert_true(saw_vis)
}

///|
test "inject_logic_bug cycles across all 7 semantic categories and preserves signatures" {
  let src =
    #|pub struct Counter {
    #|  limit : Int
    #|}
    #|
    #|pub fn Counter::count_valid(self : Counter, xs : Array[Int], strict : Bool) -> Int {
    #|  let mut acc = 0
    #|  let mut ok = true
    #|  for x in xs {
    #|    if x < self.limit && ok {
    #|      acc = acc + 1
    #|    } else {
    #|      ok = false
    #|      break
    #|    }
    #|  }
    #|  if strict {
    #|    acc
    #|  } else {
    #|    acc + 2
    #|  }
    #|}
    #|
    #|test "outside fn body must never be mutated" {
    #|  let c : Counter = { limit: 10 }
    #|  assert_eq(c.count_valid([1, 2, 3], true), 3)
    #|}
  let seen : Array[String] = []
  for seed in 0..<14 {
    match @mutator.inject_logic_bug(src, seed) {
      Some(m) => {
        assert_true(m.mutated_source != src)
        // Signature and test block must remain untouched
        assert_true(
          m.mutated_source.contains(
            "pub fn Counter::count_valid(self : Counter, xs : Array[Int], strict : Bool) -> Int {",
          ),
        )
        assert_true(
          m.mutated_source.contains(
            "assert_eq(c.count_valid([1, 2, 3], true), 3)",
          ),
        )
        // Safety bans: never emit #cfg, #warnings, abort/panic/todo, or legacy bang
        assert_true(!m.mutated_source.contains("#cfg"))
        assert_true(!m.mutated_source.contains("#warnings"))
        assert_true(!m.mutated_source.contains("abort("))
        assert_true(!m.mutated_source.contains("panic("))
        assert_true(!m.mutated_source.contains("assert_eq!("))
        seen.push(m.mutation_kind)
      }
      None => fail("expected logic bug mutation for seed \{seed}")
    }
  }
  assert_true(seen.contains("comparison_boundary_flip"))
  assert_true(seen.contains("boolean_op_flip"))
  assert_true(seen.contains("bool_literal_flip"))
  assert_true(seen.contains("arithmetic_sign_flip"))
  assert_true(seen.contains("int_literal_off_by_one"))
  assert_true(seen.contains("loop_control_flip"))
  assert_true(seen.contains("cond_negate"))
}

///|
test "inject_logic_bug supports TopImpl trait bodies and skips top-level/test/unsafe sites" {
  let src =
    #|pub struct BoxVal {
    #|  v : Int
    #|}
    #|
    #|pub impl Eq for BoxVal with equal(self, other) {
    #|  self.v == other.v
    #|}
    #|
    #|const LIMIT : Int = 5
    #|
    #|test "only test" {
    #|  assert_eq(1 + 2 < 4, true)
    #|}
  match @mutator.inject_logic_bug(src, 0) {
    Some(m) => {
      assert_eq(m.mutation_kind, "comparison_boundary_flip")
      assert_true(m.mutated_source.contains("self.v != other.v"))
      assert_true(m.mutated_source.contains("const LIMIT : Int = 5"))
      assert_true(m.mutated_source.contains("assert_eq(1 + 2 < 4, true)"))
    }
    None => fail("expected trait_impl body mutation")
  }

  // Test-only file with no fn/method/trait_impl must return None
  let test_only =
    #|const A : Int = 1 + 2
    #|test "no fn" {
    #|  assert_eq(A < 5 && true, true)
    #|}
  assert_true(@mutator.inject_logic_bug(test_only, 0) is None)

  // Skip `if x is Some(v)`, string concat, and unary minus
  let tricky =
    #|pub fn greet(opt : String?) -> String {
    #|  if opt is Some(name) {
    #|    "hi " + name
    #|  } else {
    #|    "none"
    #|  }
    #|}
  assert_true(@mutator.inject_logic_bug(tricky, 0) is None)
}

///|
test "inject_compile_error mutates MoonBit 1.0 explicit bit-width numeric and core builtin types" {
  let samples : Array[(String, String)] = [
    ("pub fn f1(x : Int8) -> Int8 {\n  x\n}\n", "-> String"),
    ("pub fn f2(x : UInt8) -> UInt8 {\n  x\n}\n", "-> String"),
    ("pub fn f3(x : Int16) -> Int16 {\n  x\n}\n", "-> String"),
    ("pub fn f4(x : UInt16) -> UInt16 {\n  x\n}\n", "-> String"),
    ("pub fn f5(x : Int32) -> Int32 {\n  x\n}\n", "-> String"),
    ("pub fn f6(x : UInt32) -> UInt32 {\n  x\n}\n", "-> String"),
    ("pub fn f7(x : Float32) -> Float32 {\n  x\n}\n", "-> String"),
    ("pub fn f8(x : Float64) -> Float64 {\n  x\n}\n", "-> String"),
    ("pub fn f9(x : Byte) -> Byte {\n  x\n}\n", "-> String"),
    ("pub fn f10(x : BigInt) -> BigInt {\n  x\n}\n", "-> String"),
    ("pub fn f11(sb : StringBuilder) -> StringBuilder {\n  sb\n}\n", "-> Int"),
  ]
  for sample in samples {
    let (src, expected_ret) = sample
    let mut saw_ret = false
    let mut saw_param = false
    for seed in 0..<4 {
      if @mutator.inject_compile_error(src, seed) is Some(m) {
        if m.mutation_kind == "return_type_mismatch" &&
          m.mutated_source.contains(expected_ret) {
          saw_ret = true
        }
        if m.mutation_kind == "param_type_mismatch" {
          saw_param = true
        }
      }
    }
    assert_true(saw_ret)
    assert_true(saw_param)
  }
}
