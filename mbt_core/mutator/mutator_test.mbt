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
