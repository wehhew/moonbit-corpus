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
