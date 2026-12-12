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
