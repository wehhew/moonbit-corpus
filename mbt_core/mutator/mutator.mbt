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
  ident == "assert_not_eq" ||
  ident == "assert_ne" ||
  ident == "assert_true" ||
  ident == "assert_false" ||
  ident == "inspect" ||
  ident == "json_inspect" ||
  ident == "debug_inspect" ||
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
fn is_mutator_trivia(tok : @tokens.Token) -> Bool {
  tok is @tokens.Token::NEWLINE || tok is @tokens.Token::COMMENT(_)
}

///|
fn is_mutator_ignored_call_ident(ident : String) -> Bool {
  is_known_legacy_assertion_macro(ident) ||
  ident == "abort" ||
  ident == "panic" ||
  ident == "ignore" ||
  ident == "println" ||
  ident == "print" ||
  ident == "json_inspect" ||
  ident == "debug_inspect" ||
  ident == "test"
}

///|
fn mismatched_primitive_type(ty : String) -> String? {
  match ty {
    "Int"
    | "Int8"
    | "Int16"
    | "Int32"
    | "Int64"
    | "UInt"
    | "UInt8"
    | "UInt16"
    | "UInt32"
    | "UInt64"
    | "Float"
    | "Float32"
    | "Float64"
    | "Double"
    | "Byte"
    | "BigInt" => Some("String")
    "Bool"
    | "String"
    | "StringView"
    | "StringBuilder"
    | "Char"
    | "Bytes"
    | "BytesView"
    | "Unit" => Some("Int")
    _ => None
  }
}

///|
fn hallucinated_method_name(meth : String) -> String {
  match meth {
    "length" => "len"
    "push" => "append"
    "is_empty" => "empty"
    "to_string" => "str"
    "contains" => "includes"
    "substring" => "slice"
    "iter" => "items"
    "get" => "at"
    "unwrap_or" => "get_or"
    "map" => "transform"
    _ => "\{meth}_missing"
  }
}

///|
fn is_decl_introducer(tok : @tokens.Token) -> Bool {
  tok is @tokens.Token::FN ||
  tok is @tokens.Token::STRUCT ||
  tok is @tokens.Token::ENUM ||
  tok is @tokens.Token::TYPE ||
  tok is @tokens.Token::TRAIT ||
  tok is @tokens.Token::SUBERROR ||
  tok is @tokens.Token::LET ||
  tok is @tokens.Token::CONST ||
  tok is @tokens.Token::TEST
}

///|
pub fn inject_compile_error(source : String, seed : Int32) -> ErrorMutation? {
  let lex = @lexer.tokens_from_string_with_utf16_location(
    name="mutate.mbt",
    comment=true,
    source,
  )
  let toks = lex.tokens
  let n = toks.length()

  let cat_return_type : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_param_type : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_missing_mut : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_missing_raise : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_wrong_method : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_wrong_arity : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_non_exhaustive_match : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_invalid_vis : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_legacy_bang : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_fat_arrow : Array[(Int32, Int32, String, String, Int32)] = []

  let mut brace_depth = 0
  let mut in_fn_header = false

  for i in 0..<n {
    let (tok, p_start, p_end) = toks[i]
    let s_idx = p_start.cnum
    let e_idx = p_end.cnum
    let line = p_start.lnum

    // Track top-level `fn` header context & extract parameter-type mutations once per `fn`
    if brace_depth == 0 && tok is @tokens.Token::FN {
      in_fn_header = true
      // Scan ahead for parameter list `(...)` of this top-level `fn`
      let mut p_scan = i + 1
      let mut brk = 0
      while p_scan < n {
        let (pt, _, _) = toks[p_scan]
        if pt is @tokens.Token::LBRACKET {
          brk = brk + 1
        } else if pt is @tokens.Token::RBRACKET && brk > 0 {
          brk = brk - 1
        } else if pt is @tokens.Token::LPAREN && brk == 0 {
          break
        } else if pt is @tokens.Token::LBRACE || pt is @tokens.Token::EOF {
          p_scan = n
          break
        }
        p_scan = p_scan + 1
      }
      if p_scan < n && toks[p_scan].0 is @tokens.Token::LPAREN {
        let mut q = p_scan + 1
        let mut p_dep = 1
        let mut b_dep = 0
        while q < n && p_dep > 0 {
          let (qt, _, _) = toks[q]
          if qt is @tokens.Token::LPAREN {
            p_dep = p_dep + 1
          } else if qt is @tokens.Token::RPAREN {
            p_dep = p_dep - 1
          } else if qt is @tokens.Token::LBRACKET {
            b_dep = b_dep + 1
          } else if qt is @tokens.Token::RBRACKET && b_dep > 0 {
            b_dep = b_dep - 1
          } else if p_dep == 1 && b_dep == 0 && qt is @tokens.Token::COLON {
            // Confirm preceded by a named parameter (`LIDENT`, `POST_LABEL`, or `QUESTION`)
            let mut prev = q - 1
            while prev > p_scan && is_mutator_trivia(toks[prev].0) {
              prev = prev - 1
            }
            let has_named_param = if prev > p_scan {
              match toks[prev].0 {
                @tokens.Token::LIDENT(pname) => pname != "_"
                @tokens.Token::POST_LABEL(_)
                | @tokens.Token::POST_LABEL_TRANSPARENT(_)
                | @tokens.Token::QUESTION => true
                _ => false
              }
            } else {
              false
            }
            if has_named_param {
              let mut nxt = q + 1
              while nxt < n && is_mutator_trivia(toks[nxt].0) {
                nxt = nxt + 1
              }
              if nxt < n && toks[nxt].0 is @tokens.Token::UIDENT(ty) {
                match mismatched_primitive_type(ty) {
                  Some(bad_ty) => {
                    let mut after_ty = nxt + 1
                    while after_ty < n && is_mutator_trivia(toks[after_ty].0) {
                      after_ty = after_ty + 1
                    }
                    if after_ty < n &&
                      (
                        toks[after_ty].0 is @tokens.Token::COMMA ||
                        toks[after_ty].0 is @tokens.Token::RPAREN ||
                        toks[after_ty].0 is @tokens.Token::EQUAL
                      ) {
                      let (_, ts, te) = toks[nxt]
                      cat_param_type.push(
                        (ts.cnum, te.cnum, bad_ty, "param_type_mismatch", ts.lnum),
                      )
                    }
                  }
                  None => ()
                }
              }
            }
          }
          q = q + 1
        }
      }
    }

    // 1. Invalid `pub(all) fn` visibility modifier (`[E3005]`)
    if brace_depth == 0 && tok is @tokens.Token::PUB {
      let mut nxt = i + 1
      while nxt < n && is_mutator_trivia(toks[nxt].0) {
        nxt = nxt + 1
      }
      if nxt < n && toks[nxt].0 is @tokens.Token::ASYNC {
        nxt = nxt + 1
        while nxt < n && is_mutator_trivia(toks[nxt].0) {
          nxt = nxt + 1
        }
      }
      if nxt < n && toks[nxt].0 is @tokens.Token::FN {
        cat_invalid_vis.push(
          (s_idx, e_idx, "pub(all)", "invalid_fn_visibility", line),
        )
      }
    }

    // 2. Return type mismatch (`-> Int` => `-> String`, `[E4014]`) & fallback fat arrow (`=>`)
    if tok is @tokens.Token::THIN_ARROW {
      cat_fat_arrow.push(
        (s_idx, e_idx, "=>", "invalid_return_fat_arrow", line),
      )
      if brace_depth == 0 && in_fn_header {
        let mut nxt = i + 1
        while nxt < n && is_mutator_trivia(toks[nxt].0) {
          nxt = nxt + 1
        }
        if nxt < n && toks[nxt].0 is @tokens.Token::UIDENT(ty) {
          match mismatched_primitive_type(ty) {
            Some(bad_ty) => {
              let mut after_ty = nxt + 1
              while after_ty < n && is_mutator_trivia(toks[after_ty].0) {
                after_ty = after_ty + 1
              }
              if after_ty < n &&
                (
                  toks[after_ty].0 is @tokens.Token::LBRACE ||
                  toks[after_ty].0 is @tokens.Token::RAISE ||
                  toks[after_ty].0 is @tokens.Token::NORAISE ||
                  toks[after_ty].0 is @tokens.Token::QUESTION
                ) {
                let (_, ts, te) = toks[nxt]
                cat_return_type.push(
                  (ts.cnum, te.cnum, bad_ty, "return_type_mismatch", ts.lnum),
                )
              }
            }
            None => ()
          }
        }
      }
    }

    // 3. Missing `mut` modifier (`[E4087]`)
    if tok is @tokens.Token::MUTABLE {
      cat_missing_mut.push((s_idx, e_idx, "", "missing_mut_modifier", line))
    }

    // 4. Missing `raise` in fn header or stripped `try?`/`try!` (`[E4122]` / `[E4014]`)
    if brace_depth == 0 && in_fn_header && tok is @tokens.Token::RAISE {
      let mut end_raise = e_idx
      let mut scan_r = i + 1
      let mut steps = 0
      while scan_r < n && steps < 16 {
        let (rt, _, re) = toks[scan_r]
        if rt is @tokens.Token::LBRACE || rt is @tokens.Token::EOF {
          break
        }
        if !is_mutator_trivia(rt) {
          end_raise = re.cnum
        }
        scan_r = scan_r + 1
        steps = steps + 1
      }
      if scan_r < n && toks[scan_r].0 is @tokens.Token::LBRACE {
        cat_missing_raise.push(
          (s_idx, end_raise, "", "missing_raise_or_try", line),
        )
      }
    } else if brace_depth >= 1 &&
      (tok is @tokens.Token::TRY_QUESTION || tok is @tokens.Token::TRY_EXCLAMATION) {
      cat_missing_raise.push((s_idx, e_idx, "", "missing_raise_or_try", line))
    }

    // 5. Wrong method name (`.length(` -> `.len(`, `[E4015]`)
    if brace_depth >= 1 && tok is @tokens.Token::DOT_LIDENT(meth) {
      let mut nxt = i + 1
      while nxt < n && is_mutator_trivia(toks[nxt].0) {
        nxt = nxt + 1
      }
      if nxt < n && toks[nxt].0 is @tokens.Token::LPAREN {
        let bad_meth = hallucinated_method_name(meth)
        cat_wrong_method.push(
          (s_idx, e_idx, bad_meth, "wrong_method_name", line),
        )
      }
    }

    // 6. Wrong arity function call (`helper(x)` -> `helper(x, 0)`, `[E4080]`)
    if brace_depth >= 1 &&
      tok is @tokens.Token::LIDENT(id) &&
      !is_mutator_ignored_call_ident(id) &&
      i + 1 < n &&
      toks[i + 1].0 is @tokens.Token::LPAREN {
      let mut prev = i - 1
      while prev >= 0 && is_mutator_trivia(toks[prev].0) {
        prev = prev - 1
      }
      let prev_ok = if prev >= 0 {
        !is_decl_introducer(toks[prev].0) &&
        !(toks[prev].0 is @tokens.Token::COLONCOLON)
      } else {
        true
      }
      if prev_ok {
        let mut scan_c = i + 2
        let mut p_dep = 1
        let mut has_arg = false
        let mut last_non_trivia_is_comma = false
        let mut saw_brace = false
        while scan_c < n && p_dep > 0 {
          let (ct, _, _) = toks[scan_c]
          if ct is @tokens.Token::LPAREN {
            p_dep = p_dep + 1
            has_arg = true
            last_non_trivia_is_comma = false
          } else if ct is @tokens.Token::RPAREN {
            p_dep = p_dep - 1
            if p_dep == 0 {
              break
            }
          } else if ct is @tokens.Token::LBRACE || ct is @tokens.Token::RBRACE {
            saw_brace = true
            break
          } else if !is_mutator_trivia(ct) {
            has_arg = true
            last_non_trivia_is_comma = ct is @tokens.Token::COMMA
          }
          scan_c = scan_c + 1
        }
        if !saw_brace && scan_c < n && toks[scan_c].0 is @tokens.Token::RPAREN {
          let (_, rp_start, _) = toks[scan_c]
          let insertion = if !has_arg {
            "0"
          } else if last_non_trivia_is_comma {
            "0"
          } else {
            ", 0"
          }
          cat_wrong_arity.push(
            (rp_start.cnum, rp_start.cnum, insertion, "wrong_arity_call", line),
          )
        }
      }
    }

    // 7. Non-exhaustive `match` (drop final arm -> `[E0011] Partial match`)
    if brace_depth >= 1 && tok is @tokens.Token::MATCH {
      let mut scan_m = i + 1
      let mut p_dep = 0
      let mut b_dep = 0
      while scan_m < n {
        let (mt, _, _) = toks[scan_m]
        if mt is @tokens.Token::LPAREN {
          p_dep = p_dep + 1
        } else if mt is @tokens.Token::RPAREN && p_dep > 0 {
          p_dep = p_dep - 1
        } else if mt is @tokens.Token::LBRACKET {
          b_dep = b_dep + 1
        } else if mt is @tokens.Token::RBRACKET && b_dep > 0 {
          b_dep = b_dep - 1
        } else if mt is @tokens.Token::LBRACE && p_dep == 0 && b_dep == 0 {
          break
        } else if mt is @tokens.Token::EOF {
          scan_m = n
          break
        }
        scan_m = scan_m + 1
      }
      if scan_m < n && toks[scan_m].0 is @tokens.Token::LBRACE {
        let arm_starts : Array[(Int32, Int32)] = []
        let mut k = scan_m + 1
        let mut m_brace = 1
        let mut m_paren = 0
        let mut m_brack = 0
        let mut cur_arm_start : Int32 = -1
        let mut cur_arm_line : Int32 = line
        let mut cur_arm_has_arrow = false
        let mut match_close_cnum : Int32 = -1
        while k < n && m_brace > 0 {
          let (kt, ks, _) = toks[k]
          if kt is @tokens.Token::LBRACE {
            if m_brace == 1 && m_paren == 0 && m_brack == 0 && cur_arm_start < 0 {
              cur_arm_start = ks.cnum
              cur_arm_line = ks.lnum
            }
            m_brace = m_brace + 1
          } else if kt is @tokens.Token::RBRACE {
            m_brace = m_brace - 1
            if m_brace == 0 {
              if cur_arm_start >= 0 && cur_arm_has_arrow {
                arm_starts.push((cur_arm_start, cur_arm_line))
              }
              match_close_cnum = ks.cnum
              break
            }
          } else if m_brace == 1 {
            if kt is @tokens.Token::LPAREN {
              if m_paren == 0 && m_brack == 0 && cur_arm_start < 0 {
                cur_arm_start = ks.cnum
                cur_arm_line = ks.lnum
              }
              m_paren = m_paren + 1
            } else if kt is @tokens.Token::RPAREN && m_paren > 0 {
              m_paren = m_paren - 1
            } else if kt is @tokens.Token::LBRACKET {
              if m_paren == 0 && m_brack == 0 && cur_arm_start < 0 {
                cur_arm_start = ks.cnum
                cur_arm_line = ks.lnum
              }
              m_brack = m_brack + 1
            } else if kt is @tokens.Token::RBRACKET && m_brack > 0 {
              m_brack = m_brack - 1
            } else if m_paren == 0 && m_brack == 0 {
              if kt is @tokens.Token::FAT_ARROW {
                cur_arm_has_arrow = true
              } else if kt is @tokens.Token::SEMI(_) ||
                kt is @tokens.Token::NEWLINE {
                if cur_arm_start >= 0 && cur_arm_has_arrow {
                  arm_starts.push((cur_arm_start, cur_arm_line))
                  cur_arm_start = -1
                  cur_arm_has_arrow = false
                }
              } else if !(kt is @tokens.Token::COMMENT(_)) && cur_arm_start < 0 {
                cur_arm_start = ks.cnum
                cur_arm_line = ks.lnum
              }
            }
          }
          k = k + 1
        }
        if arm_starts.length() >= 2 && match_close_cnum >= 0 {
          let (last_start, last_line) = arm_starts[arm_starts.length() - 1]
          if last_start >= 0 && last_start < match_close_cnum {
            cat_non_exhaustive_match.push(
              (
                last_start,
                match_close_cnum,
                "\n",
                "non_exhaustive_match",
                last_line,
              ),
            )
          }
        }
      }
    }

    // 8. Legacy bang assertion (`assert_eq(` -> `assert_eq!(`)
    if i + 1 < n {
      let (next_tok, _, _) = toks[i + 1]
      if tok is @tokens.Token::LIDENT(id) &&
        is_known_legacy_assertion_macro(id) &&
        next_tok is @tokens.Token::LPAREN {
        cat_legacy_bang.push(
          (s_idx, e_idx, "\{id}!", "legacy_bang_assertion", line),
        )
      }
    }

    // Update brace depth at end of token processing
    if tok is @tokens.Token::LBRACE {
      if brace_depth == 0 {
        in_fn_header = false
      }
      brace_depth = brace_depth + 1
    } else if tok is @tokens.Token::RBRACE && brace_depth > 0 {
      brace_depth = brace_depth - 1
    }
  }

  // Ordered priority buckets: semantic/type/error/method/arity/match/visibility BEFORE syntax-only `=>`
  let buckets : Array[Array[(Int32, Int32, String, String, Int32)]] = []
  if !cat_return_type.is_empty() {
    buckets.push(cat_return_type)
  }
  if !cat_param_type.is_empty() {
    buckets.push(cat_param_type)
  }
  if !cat_missing_mut.is_empty() {
    buckets.push(cat_missing_mut)
  }
  if !cat_missing_raise.is_empty() {
    buckets.push(cat_missing_raise)
  }
  if !cat_wrong_method.is_empty() {
    buckets.push(cat_wrong_method)
  }
  if !cat_wrong_arity.is_empty() {
    buckets.push(cat_wrong_arity)
  }
  if !cat_non_exhaustive_match.is_empty() {
    buckets.push(cat_non_exhaustive_match)
  }
  if !cat_invalid_vis.is_empty() {
    buckets.push(cat_invalid_vis)
  }
  if !cat_legacy_bang.is_empty() {
    buckets.push(cat_legacy_bang)
  }
  if !cat_fat_arrow.is_empty() {
    buckets.push(cat_fat_arrow)
  }

  if buckets.is_empty() {
    return None
  }

  let s = if seed < 0 { -seed } else { seed }
  let bucket_idx = s % buckets.length()
  let chosen_bucket = buckets[bucket_idx]
  let item_idx = (s / buckets.length()) % chosen_bucket.length()
  let (s_idx, e_idx, replacement, kind, line) = chosen_bucket[item_idx]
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

///|
fn build_mutator_cnum_to_u16(source : String) -> Array[Int32] {
  let cnum_to_u16 : Array[Int32] = [0]
  let mut u16 : Int32 = 0
  for ch in source {
    let code = ch.to_int()
    u16 += if code > 0xFFFF { 2 } else { 1 }
    cnum_to_u16.push(u16)
  }
  cnum_to_u16
}

///|
fn clamp_mutator_idx(idx : Int32, max_len : Int32) -> Int32 {
  if idx < 0 {
    0
  } else if idx >= max_len {
    max_len - 1
  } else {
    idx
  }
}

///|
fn collect_fn_body_u16_spans(source : String) -> Array[(Int32, Int32)] {
  let cnum_to_u16 = build_mutator_cnum_to_u16(source)
  let max_cnum = cnum_to_u16.length()
  let (impls, _) = @parser.parse_string(source, name="mutate.mbt")
  let spans : Array[(Int32, Int32)] = []
  for imp in impls {
    match imp {
      @syntax.Impl::TopFuncDef(decl_body=@syntax.DeclBody::DeclBody(expr~), ..) => {
        let bloc = @syntax.loc_of_expression(expr)
        let b0 = cnum_to_u16[clamp_mutator_idx(bloc.start.cnum, max_cnum)]
        let b1 = cnum_to_u16[clamp_mutator_idx(bloc.end.cnum, max_cnum)]
        if b1 > b0 {
          spans.push((b0, b1))
        }
      }
      @syntax.Impl::TopImpl(body=@syntax.DeclBody::DeclBody(expr~), ..) => {
        let bloc = @syntax.loc_of_expression(expr)
        let b0 = cnum_to_u16[clamp_mutator_idx(bloc.start.cnum, max_cnum)]
        let b1 = cnum_to_u16[clamp_mutator_idx(bloc.end.cnum, max_cnum)]
        if b1 > b0 {
          spans.push((b0, b1))
        }
      }
      _ => ()
    }
  }
  spans
}

///|
fn token_in_spans(
  spans : Array[(Int32, Int32)],
  s_u16 : Int32,
  e_u16 : Int32,
) -> Bool {
  for sp in spans {
    let (b0, b1) = sp
    if s_u16 >= b0 && e_u16 <= b1 {
      return true
    }
  }
  false
}

///|
fn is_value_ending_tok(tok : @tokens.Token) -> Bool {
  match tok {
    @tokens.Token::LIDENT(_)
    | @tokens.Token::UIDENT(_)
    | @tokens.Token::INT(_)
    | @tokens.Token::FLOAT(_)
    | @tokens.Token::DOUBLE(_)
    | @tokens.Token::RPAREN
    | @tokens.Token::RBRACKET
    | @tokens.Token::RBRACE
    | @tokens.Token::DOT_LIDENT(_)
    | @tokens.Token::DOT_INT(_) => true
    _ => false
  }
}

///|
fn is_string_like_tok(tok : @tokens.Token) -> Bool {
  match tok {
    @tokens.Token::STRING(_)
    | @tokens.Token::MULTILINE_STRING(_)
    | @tokens.Token::INTERP(_)
    | @tokens.Token::MULTILINE_INTERP(_)
    | @tokens.Token::CHAR(_) => true
    _ => false
  }
}

///|
fn is_plain_decimal_int(raw : String) -> Bool {
  let len = raw.length()
  if len == 0 || len > 9 {
    return false
  }
  for ch in raw {
    let c = ch.to_int()
    if c < 48 || c > 57 {
      return false
    }
  }
  true
}

///|
fn off_by_one_decimal_int(raw : String) -> String? {
  if !is_plain_decimal_int(raw) {
    return None
  }
  if raw == "0" {
    return Some("1")
  }
  if raw == "1" {
    return Some("2")
  }
  if raw == "2" {
    return Some("3")
  }
  let mut v : Int32 = 0
  for ch in raw {
    v = v * 10 + (ch.to_int() - 48)
  }
  if v >= 3 {
    Some((v - 1).to_string())
  } else {
    Some((v + 1).to_string())
  }
}

///|
fn looks_like_match_pattern_pos(
  toks : Array[(@tokens.Token, @basic.Position, @basic.Position)],
  idx : Int32,
) -> Bool {
  let n = toks.length()
  let mut p_dep = 0
  let mut b_dep = 0
  let mut k = idx + 1
  let mut steps = 0
  while k < n && steps < 40 {
    let (kt, _, _) = toks[k]
    match kt {
      @tokens.Token::LPAREN => p_dep += 1
      @tokens.Token::RPAREN =>
        if p_dep > 0 {
          p_dep -= 1
        }
      @tokens.Token::LBRACKET => b_dep += 1
      @tokens.Token::RBRACKET =>
        if b_dep > 0 {
          b_dep -= 1
        }
      @tokens.Token::FAT_ARROW =>
        if p_dep == 0 && b_dep == 0 {
          return true
        }
      @tokens.Token::LBRACE
      | @tokens.Token::RBRACE
      | @tokens.Token::SEMI(_)
      | @tokens.Token::NEWLINE
      | @tokens.Token::EQUAL
      | @tokens.Token::EOF => return false
      _ => ()
    }
    k += 1
    steps += 1
  }
  false
}

///|
pub fn inject_logic_bug(source : String, seed : Int32) -> ErrorMutation? {
  let body_spans = collect_fn_body_u16_spans(source)
  if body_spans.is_empty() {
    return None
  }

  let lex = @lexer.tokens_from_string_with_utf16_location(
    name="mutate.mbt",
    comment=true,
    source,
  )
  let toks = lex.tokens
  let n = toks.length()

  let cat_cmp : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_bool_op : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_bool_lit : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_arith : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_int_obo : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_loop_ctl : Array[(Int32, Int32, String, String, Int32)] = []
  let cat_cond_neg : Array[(Int32, Int32, String, String, Int32)] = []

  for i in 0..<n {
    let (tok, p_start, p_end) = toks[i]
    let s_idx = p_start.cnum
    let e_idx = p_end.cnum
    let line = p_start.lnum
    if !token_in_spans(body_spans, s_idx, e_idx) {
      continue
    }

    // 1. comparison_boundary_flip: < <-> <=, > <-> >=, == <-> !=
    if tok is @tokens.Token::INFIX1(op) {
      let flipped : String? = match op {
        "<" => Some("<=")
        "<=" => Some("<")
        ">" => Some(">=")
        ">=" => Some(">")
        "==" => Some("!=")
        "!=" => Some("==")
        _ => None
      }
      match flipped {
        Some(rep) =>
          cat_cmp.push((s_idx, e_idx, rep, "comparison_boundary_flip", line))
        None => ()
      }
    }

    // 2. boolean_op_flip: && <-> ||
    if tok is @tokens.Token::AMPERAMPER {
      cat_bool_op.push((s_idx, e_idx, "||", "boolean_op_flip", line))
    } else if tok is @tokens.Token::BARBAR {
      cat_bool_op.push((s_idx, e_idx, "&&", "boolean_op_flip", line))
    }

    // 3. bool_literal_flip: true <-> false (skip match pattern arms)
    if tok is @tokens.Token::TRUE && !looks_like_match_pattern_pos(toks, i) {
      cat_bool_lit.push((s_idx, e_idx, "false", "bool_literal_flip", line))
    } else if tok is @tokens.Token::FALSE &&
      !looks_like_match_pattern_pos(toks, i) {
      cat_bool_lit.push((s_idx, e_idx, "true", "bool_literal_flip", line))
    }

    // 4. arithmetic_sign_flip: binary + <-> - (skip unary signs & string concat)
    if tok is @tokens.Token::PLUS || tok is @tokens.Token::MINUS {
      let mut prev = i - 1
      while prev >= 0 && is_mutator_trivia(toks[prev].0) {
        prev -= 1
      }
      let mut nxt = i + 1
      while nxt < n && is_mutator_trivia(toks[nxt].0) {
        nxt += 1
      }
      if prev >= 0 && nxt < n {
        let prev_tok = toks[prev].0
        let nxt_tok = toks[nxt].0
        let prev_is_to_string = prev_tok is @tokens.Token::DOT_LIDENT(m) &&
          m == "to_string"
        if is_value_ending_tok(prev_tok) &&
          !is_string_like_tok(prev_tok) &&
          !is_string_like_tok(nxt_tok) &&
          !prev_is_to_string {
          let rep = if tok is @tokens.Token::PLUS { "-" } else { "+" }
          cat_arith.push((s_idx, e_idx, rep, "arithmetic_sign_flip", line))
        }
      }
    }

    // 5. int_literal_off_by_one: plain decimal literals (skip match patterns)
    if tok is @tokens.Token::INT(raw) && !looks_like_match_pattern_pos(toks, i) {
      match off_by_one_decimal_int(raw) {
        Some(rep) =>
          cat_int_obo.push((s_idx, e_idx, rep, "int_literal_off_by_one", line))
        None => ()
      }
    }

    // 6. loop_control_flip: bare break <-> continue (no payload expression on same line)
    if tok is @tokens.Token::BREAK || tok is @tokens.Token::CONTINUE {
      let mut nxt = i + 1
      while nxt < n && toks[nxt].0 is @tokens.Token::COMMENT(_) {
        nxt += 1
      }
      let is_bare = if nxt < n {
        match toks[nxt].0 {
          @tokens.Token::NEWLINE
          | @tokens.Token::SEMI(_)
          | @tokens.Token::RBRACE => true
          _ => false
        }
      } else {
        true
      }
      if is_bare {
        let rep = if tok is @tokens.Token::BREAK { "continue" } else { "break" }
        cat_loop_ctl.push((s_idx, e_idx, rep, "loop_control_flip", line))
      }
    }

    // 7. cond_negate: if cond { -> if !(cond) { (skip `if ... is ...` pattern guards)
    if tok is @tokens.Token::IF {
      let mut scan = i + 1
      let mut p_dep = 0
      let mut b_dep = 0
      let mut c_start : Int32 = -1
      let mut c_end : Int32 = -1
      let mut valid_cond = true
      while scan < n {
        let (st, ss, se) = toks[scan]
        if st is @tokens.Token::LBRACE && p_dep == 0 && b_dep == 0 {
          break
        }
        if st is @tokens.Token::EOF || st is @tokens.Token::RBRACE {
          valid_cond = false
          break
        }
        if st is @tokens.Token::LPAREN {
          p_dep += 1
        } else if st is @tokens.Token::RPAREN {
          if p_dep > 0 {
            p_dep -= 1
          } else {
            valid_cond = false
            break
          }
        } else if st is @tokens.Token::LBRACKET {
          b_dep += 1
        } else if st is @tokens.Token::RBRACKET {
          if b_dep > 0 {
            b_dep -= 1
          } else {
            valid_cond = false
            break
          }
        } else if p_dep == 0 &&
          b_dep == 0 &&
          (st is @tokens.Token::IS || st is @tokens.Token::LET) {
          valid_cond = false
          break
        }
        if !is_mutator_trivia(st) {
          if c_start < 0 {
            c_start = ss.cnum
          }
          c_end = se.cnum
        }
        scan += 1
      }
      if valid_cond &&
        scan < n &&
        toks[scan].0 is @tokens.Token::LBRACE &&
        c_start >= 0 &&
        c_end > c_start &&
        token_in_spans(body_spans, c_start, c_end) {
        let cond_text = source[c_start:c_end].to_owned()
        if !cond_text.contains("#cfg") && !cond_text.contains("#warnings") {
          cat_cond_neg.push(
            (c_start, c_end, "!(\{cond_text})", "cond_negate", line),
          )
        }
      }
    }
  }

  let buckets : Array[Array[(Int32, Int32, String, String, Int32)]] = []
  if !cat_cmp.is_empty() {
    buckets.push(cat_cmp)
  }
  if !cat_bool_op.is_empty() {
    buckets.push(cat_bool_op)
  }
  if !cat_bool_lit.is_empty() {
    buckets.push(cat_bool_lit)
  }
  if !cat_arith.is_empty() {
    buckets.push(cat_arith)
  }
  if !cat_int_obo.is_empty() {
    buckets.push(cat_int_obo)
  }
  if !cat_loop_ctl.is_empty() {
    buckets.push(cat_loop_ctl)
  }
  if !cat_cond_neg.is_empty() {
    buckets.push(cat_cond_neg)
  }

  if buckets.is_empty() {
    return None
  }

  let s = if seed < 0 { -seed } else { seed }
  let bucket_idx = s % buckets.length()
  let chosen_bucket = buckets[bucket_idx]
  let item_idx = (s / buckets.length()) % chosen_bucket.length()
  let (s_idx, e_idx, replacement, kind, line) = chosen_bucket[item_idx]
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
