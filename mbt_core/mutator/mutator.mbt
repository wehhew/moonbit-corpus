///|
#derive(Eq, ToJson)
pub(all) struct MigrationResult {
  migrated_source : String
  changed : Bool
  replaced_count : Int32
  replaced_macros : Array[String]
}

///|
#derive(Eq, ToJson)
pub(all) struct ErrorMutation {
  mutated_source : String
  mutation_kind : String
  mutated_line : Int32
}

///|
fn is_known_legacy_assertion_macro(ident : String) -> Bool {
  ident == "assert_eq" ||
  ident == "assert_ne" ||
  ident == "assert_true" ||
  ident == "assert_false" ||
  ident == "inspect" ||
  ident == "fail"
}

///|
pub fn migrate_legacy_assertions(source : String) -> MigrationResult {
  let lex = @lexer.tokens_from_string_with_utf16_location(
    name="migrate.mbt",
    comment=true,
    source,
  )
  let toks = lex.tokens
  let bang_spans : Array[(Int32, Int32, String)] = []
  let n = toks.length()
  for i in 0..<n {
    if i + 2 < n {
      let (t0, _, p0_end) = toks[i]
      let (t1, p1_start, p1_end) = toks[i + 1]
      let (t2, _, _) = toks[i + 2]
      if t0 is @tokens.Token::LIDENT(id) &&
        is_known_legacy_assertion_macro(id) &&
        t1 is @tokens.Token::EXCLAMATION &&
        t2 is @tokens.Token::LPAREN &&
        p0_end.cnum == p1_start.cnum {
        bang_spans.push((p1_start.cnum, p1_end.cnum, id))
      }
    }
  }
  if bang_spans.is_empty() {
    return {
      migrated_source: source,
      changed: false,
      replaced_count: 0,
      replaced_macros: [],
    }
  }
  let sb = StringBuilder()
  let macros : Array[String] = []
  let mut cursor = 0
  for item in bang_spans {
    let (b_start, b_end, mac_name) = item
    if b_start >= cursor && b_end <= source.length() {
      sb.write_string(source[cursor:b_start].to_owned())
      cursor = b_end
      macros.push(mac_name)
    }
  }
  if cursor < source.length() {
    sb.write_string(source[cursor:].to_owned())
  }
  {
    migrated_source: sb.to_string(),
    changed: true,
    replaced_count: macros.length(),
    replaced_macros: macros,
  }
}

///|
pub fn inject_compile_error(source : String, seed : Int32) -> ErrorMutation? {
  let lex = @lexer.tokens_from_string_with_utf16_location(
    name="mutate.mbt",
    comment=true,
    source,
  )
  let toks = lex.tokens
  let candidates : Array[(Int32, Int32, String, String, Int32)] = []
  let n = toks.length()
  for i in 0..<n {
    let (tok, p_start, p_end) = toks[i]
    let s_idx = p_start.cnum
    let e_idx = p_end.cnum
    let line = p_start.lnum
    if i + 1 < n {
      let (next_tok, _, _) = toks[i + 1]
      if tok is @tokens.Token::LIDENT(id) &&
        is_known_legacy_assertion_macro(id) &&
        next_tok is @tokens.Token::LPAREN {
        candidates.push((s_idx, e_idx, "\{id}!", "legacy_bang_assertion", line))
      }
    }
    if tok is @tokens.Token::THIN_ARROW {
      candidates.push((s_idx, e_idx, "=>", "invalid_return_fat_arrow", line))
    } else if tok is @tokens.Token::MUTABLE {
      candidates.push((s_idx, e_idx, "", "missing_mut_modifier", line))
    }
  }
  if candidates.is_empty() {
    return None
  }
  let idx = (if seed < 0 { -seed } else { seed }) % candidates.length()
  let (s_idx, e_idx, replacement, kind, line) = candidates[idx]
  let sb = StringBuilder()
  sb.write_string(source[:s_idx].to_owned())
  sb.write_string(replacement)
  sb.write_string(source[e_idx:].to_owned())
  Some({
    mutated_source: sb.to_string(),
    mutation_kind: kind,
    mutated_line: line,
  })
}
