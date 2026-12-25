///|
test "analyze_source handles 1.0 suberror, raise, Chinese docstrings, and FIM UTF-8 spans" {
  let src =
    #|///|
    #|pub suberror ParseFail {
    #|  BadInput(String)
    #|}
    #|
    #|///|
    #|/// 计算非负整数平方根（带中文文档测试 UTF-8 偏移）
    #|pub fn checked_add(lhs : Int, rhs~ : Int = 1) -> Int raise ParseFail {
    #|  if lhs < 0 {
    #|    raise BadInput("neg")
    #|  }
    #|  lhs + rhs
    #|}
    #|
    #|///|
    #|test "basic add" {
    #|  assert_eq(checked_add(2, rhs=3), 5)
    #|}
  let res = @ast_analyzer.analyze_source(filename="sample.mbt", source=src)
  assert_eq(res.has_parse_error, false)
  assert_eq(res.blocks.length(), 3)
  assert_eq(res.symbols.length(), 3)

  let err_sym = res.symbols[0]
  assert_eq(err_sym.kind, "suberror")
  assert_eq(err_sym.name, "ParseFail")

  let fn_sym = res.symbols[1]
  assert_eq(fn_sym.kind, "fn")
  assert_eq(fn_sym.name, "checked_add")
  assert_eq(fn_sym.is_pub, true)
  assert_eq(fn_sym.has_raise, true)
  assert_true(
    fn_sym.signature.contains(
      "pub fn checked_add(lhs : Int, rhs~ : Int = 1) -> Int raise ParseFail",
    ),
  )
  assert_true(fn_sym.docstring.contains("计算非负整数平方根"))
  assert_true(fn_sym.body_end_byte > fn_sym.body_start_byte)
  assert_eq(res.feature_counts.get("suberror"), Some(1))
  assert_true(res.test_io_fingerprints.length() >= 1)
}

///|
test "analyze_source preserves Type::method on generic methods and extracts TopImpl" {
  let src =
    #|///|
    #|pub(all) struct Stack[T] {
    #|  items : Array[T]
    #|}
    #|
    #|///|
    #|/// Generic method whose `pub fn[T]` prefix previously truncated `Stack::`.
    #|pub fn[T] Stack::push_item(self : Stack[T], item : T) -> Unit {
    #|  self.items.push(item)
    #|}
    #|
    #|///|
    #|pub fn Stack::len(self : Stack[Int]) -> Int {
    #|  self.items.length()
    #|}
    #|
    #|///|
    #|/// Trait implementation for equality.
    #|pub impl[T : Eq] Eq for Stack[T] with equal(self, other) {
    #|  self.items == other.items
    #|}
  let res = @ast_analyzer.analyze_source(filename="stack.mbt", source=src)
  assert_eq(res.has_parse_error, false)
  assert_eq(res.symbols.length(), 4)

  let m1 = res.symbols[1]
  assert_eq(m1.kind, "method")
  assert_eq(m1.name, "Stack::push_item")
  assert_eq(m1.owner_type, "Stack")
  assert_eq(m1.method_name, "push_item")
  assert_eq(m1.is_pub, true)

  let m2 = res.symbols[2]
  assert_eq(m2.kind, "method")
  assert_eq(m2.name, "Stack::len")
  assert_eq(m2.owner_type, "Stack")
  assert_eq(m2.method_name, "len")

  let ti = res.symbols[3]
  assert_eq(ti.kind, "trait_impl")
  assert_eq(ti.name, "Eq::Stack[T]::equal")
  assert_eq(ti.is_pub, true)
  assert_eq(ti.trait_name, "Eq")
  assert_eq(ti.self_type, "Stack[T]")
  assert_eq(ti.owner_type, "Stack[T]")
  assert_eq(ti.method_name, "equal")
  assert_true(ti.body_end_byte > ti.body_start_byte)
  assert_true(ti.docstring.contains("Trait implementation for equality"))
  assert_true(
    res.fim_spans.iter().any(fn(sp) { sp.kind == "trait_impl_body" && sp.name == "Eq::Stack[T]::equal" }),
  )
}

///|
test "analyze_source fixes for i, x in counting and handles 1.0 builtin types, operators, assertions, and 5 new AST nodes" {
  let src =
    #|///|
    #|pub using @buffer { type Buffer }
    #|
    #|///|
    #|pub struct Pair {
    #|  a : Int8
    #|  b : UInt32
    #|}
    #|
    #|///|
    #|pub extend Pair with Show::{to_string}
    #|
    #|///|
    #|pub impl Eq for Pair
    #|
    #|///|
    #|declare pub impl Hash for Pair
    #|
    #|///|
    #|declare pub let ext_limit : Int32
    #|
    #|///|
    #|pub const MAX_BYTES : UInt16 = 256
    #|
    #|///|
    #|pub enumview SliceView {
    #|  Empty
    #|  NonEmpty(Int, ArrayView[Int])
    #|} for ArrayView[Int] with slice_view(self) {
    #|  match self {
    #|    [] => Empty
    #|    [head, .. rest] => NonEmpty(head, rest)
    #|  }
    #|}
    #|
    #|///|
    #|pub fn loop_and_ops(
    #|  xs : Array[Float64],
    #|  m : Map[String, BigInt],
    #|  sb : StringBuilder,
    #|  it : Iter[UInt8],
    #|  it2 : Iter2[Int16, Float32],
    #|) -> Int {
    #|  ignore((sb, it, it2))
    #|  let mut total = 0
    #|  for i, x in xs {
    #|    ignore((i, x))
    #|    total += 1
    #|  }
    #|  for k, v in m {
    #|    ignore((k, v))
    #|    total += 1
    #|  }
    #|  for n in 0..<=3 {
    #|    total += n
    #|  }
    #|  for idx = 0; idx < 2; idx = idx + 1 {
    #|    total += idx
    #|  }
    #|  total
    #|}
    #|
    #|///|
    #|test "1.0 assertions fingerprints" {
    #|  assert_not_eq(1, 2)
    #|  assert_true(17 > 3)
    #|  assert_false(false)
    #|  json_inspect([1, 2], content=[1, 2])
    #|  debug_inspect(42, content="42")
    #|}
  let res = @ast_analyzer.analyze_source(filename="rc3_nodes.mbt", source=src)
  assert_eq(res.has_parse_error, false)

  // `for i, x in xs`, `for k, v in m`, `for n in 0..<=3` = 3 (C-style `for idx = 0; ...` MUST NOT be counted)
  assert_eq(res.feature_counts.get("for_in"), Some(3))
  assert_eq(res.feature_counts.get("extend_decl"), Some(1))
  assert_eq(res.feature_counts.get("enumview_decl"), Some(1))
  assert_eq(res.feature_counts.get("declare_decl"), Some(2))
  assert_eq(res.feature_counts.get("inspect_call"), Some(2))

  // 1.0 explicit bit-width types & core types preserved (not collapsed to TYPE_ID)
  for ty in ["Int8", "UInt32", "Int32", "UInt16", "Float64", "BigInt", "StringBuilder", "Iter", "UInt8", "Iter2", "Int16", "Float32", "Show", "Eq", "Hash"] {
    assert_true(res.normalized_tokens.contains(ty))
  }
  assert_true(res.normalized_tokens.contains("..<="))

  // Verify all 5 new AST node kinds
  let kinds : Array[String] = res.symbols.map(fn(s) { s.kind })
  assert_true(kinds.contains("using"))
  assert_true(kinds.contains("extend"))
  assert_true(kinds.contains("impl_relation"))
  assert_true(kinds.contains("declare_impl_relation"))
  assert_true(kinds.contains("declare_let"))
  assert_true(kinds.contains("const"))
  assert_true(kinds.contains("view"))
  assert_true(
    res.fim_spans.iter().any(fn(sp) { sp.kind == "view_body" && sp.name == "SliceView" }),
  )

  // Verify expanded test_io_fingerprints
  assert_true(
    res.test_io_fingerprints.iter().any(fn(fp) { fp.has_prefix("assert_not_eq(") }),
  )
  assert_true(
    res.test_io_fingerprints.iter().any(fn(fp) { fp.has_prefix("assert_true(") }),
  )
  assert_true(
    res.test_io_fingerprints.iter().any(fn(fp) { fp.has_prefix("assert_false(") }),
  )
  assert_true(
    res.test_io_fingerprints.iter().any(fn(fp) { fp.has_prefix("json_inspect(") }),
  )
  assert_true(
    res.test_io_fingerprints.iter().any(fn(fp) { fp.has_prefix("debug_inspect(") }),
  )
}

///|
test "analyze_source token fallback counts for i, x in, for (k, v) in, and struct-pattern for { a, b } in on partial broken source" {
  let broken_src =
    #|pub struct P { a : Int; b : Int }
    #|pub fn partial(xs : Array[Int], m : Map[String, Int], ps : Array[P]) -> Int {
    #|  let mut acc = 0
    #|  for i, x in xs {
    #|    acc += i + x
    #|  }
    #|  for (k, v) in m {
    #|    ignore(k)
    #|    acc += v
    #|  }
    #|  for { a, b } in ps {
    #|    acc += a + b
    #|  }
    #|  for i, { a, b } in ps {
    #|    acc += i + a + b
    #|  }
    #|  for c = 0; c < 3; c = c + 1 {
    #|    acc += c
    #|  }
    #|  for {
    #|    break
    #|  }
    #|  acc +
    #|}
  let res = @ast_analyzer.analyze_source(filename="broken_for.mbt", source=broken_src)
  assert_eq(res.has_parse_error, true)
  assert_eq(res.feature_counts.get("for_in"), Some(4))
}

///|
test "analyze_source preserves TopLetDef signature when attributes contain equals signs" {
  let src =
    #|///|
    #|#deprecated("a=b")
    #|pub let cfg_val : Int = 42
    #|
    #|///|
    #|#cfg(target="wasm")
    #|pub const MAX_ITEMS : Int = 100
  let res = @ast_analyzer.analyze_source(filename="let_attr.mbt", source=src)
  assert_eq(res.has_parse_error, false)
  assert_eq(res.symbols.length(), 2)
  assert_eq(res.symbols[0].kind, "let")
  assert_eq(res.symbols[0].name, "cfg_val")
  assert_eq(res.symbols[0].signature, "#deprecated(\"a=b\")\npub let cfg_val : Int")
  assert_eq(res.symbols[1].kind, "const")
  assert_eq(res.symbols[1].name, "MAX_ITEMS")
  assert_eq(
    res.symbols[1].signature,
    "#cfg(target=\"wasm\")\npub const MAX_ITEMS : Int",
  )
}
