///|
#derive(Eq, ToJson)
pub(all) struct BlockSpan {
  index : Int32
  start_line : Int32
  end_line : Int32
  start_byte : Int32
  end_byte : Int32
}

///|
#derive(Eq, ToJson)
pub(all) struct FimSpan {
  kind : String
  name : String
  start_byte : Int32
  end_byte : Int32
}

///|
#derive(Eq, ToJson)
pub(all) struct SymbolItem {
  kind : String
  name : String
  is_pub : Bool
  is_async : Bool
  has_raise : Bool
  is_deprecated : Bool
  signature : String
  docstring : String
  start_line : Int32
  end_line : Int32
  decl_start_byte : Int32
  decl_end_byte : Int32
  body_start_byte : Int32
  body_end_byte : Int32
  owner_type : String
  trait_name : String
  self_type : String
  method_name : String
}

///|
#derive(Eq, ToJson)
pub(all) struct SourceAnalysis {
  filename : String
  total_bytes : Int32
  total_lines : Int32
  has_parse_error : Bool
  parse_error_count : Int32
  lexical_error_count : Int32
  blocks : Array[BlockSpan]
  symbols : Array[SymbolItem]
  fim_spans : Array[FimSpan]
  feature_counts : Map[String, Int32]
  normalized_tokens : Array[String]
  test_io_fingerprints : Array[String]
}

///|
fn utf8_char_len(ch : Char) -> Int32 {
  let code = ch.to_int()
  if code <= 0x7F {
    1
  } else if code <= 0x7FF {
    2
  } else if code <= 0xFFFF {
    3
  } else {
    4
  }
}

///|
fn build_offset_tables(source : String) -> (Array[Int32], Array[Int32]) {
  let cnum_to_u16 : Array[Int32] = [0]
  let cnum_to_u8 : Array[Int32] = [0]
  let mut u16 = 0
  let mut u8 = 0
  for ch in source {
    let code = ch.to_int()
    u16 += if code > 0xFFFF { 2 } else { 1 }
    u8 += utf8_char_len(ch)
    cnum_to_u16.push(u16)
    cnum_to_u8.push(u8)
  }
  (cnum_to_u16, cnum_to_u8)
}

///|
fn clamp_idx(idx : Int32, max_len : Int32) -> Int32 {
  if idx < 0 {
    0
  } else if idx >= max_len {
    max_len - 1
  } else {
    idx
  }
}

///|
fn has_deprecated_attr(attrs : @list.List[@attribute.Attribute]) -> Bool {
  for a in attrs {
    if a.name() is Some(n) && (n == "deprecated" || n.has_prefix("deprecated")) {
      return true
    }
    if a.raw.contains("deprecated") {
      return true
    }
  }
  false
}

///|
fn clean_docstring(doc : @syntax.DocString) -> String {
  let lines : Array[String] = []
  for raw_line in doc.content {
    let trimmed = raw_line.trim_start(chars=" \t").to_owned()
    if trimmed.has_prefix("///|") {
      let rest = trimmed[4:].trim_start(chars=" \t").to_owned()
      if !rest.is_empty() {
        lines.push(rest)
      }
    } else if trimmed.has_prefix("///") {
      lines.push(trimmed[3:].trim_start(chars=" ").to_owned())
    } else {
      lines.push(trimmed)
    }
  }
  lines.join("\n").trim(chars="\n ").to_owned()
}

///|
fn extract_let_header_slice(raw_decl : String) -> String {
  let mut depth_paren = 0
  let mut depth_brack = 0
  let mut depth_brace = 0
  let mut in_str = false
  let mut in_char = false
  let mut in_line_comment = false
  let mut escaped = false
  let chars = raw_decl.to_array()
  let n = chars.length()
  let mut cut_u16 = raw_decl.length()
  let mut u16_pos = 0
  for i in 0..<n {
    let ch = chars[i]
    let step = if ch.to_int() > 0xFFFF { 2 } else { 1 }
    if in_line_comment {
      if ch == '\n' {
        in_line_comment = false
      }
    } else if in_str {
      if escaped {
        escaped = false
      } else if ch == '\\' {
        escaped = true
      } else if ch == '"' {
        in_str = false
      }
    } else if in_char {
      if escaped {
        escaped = false
      } else if ch == '\\' {
        escaped = true
      } else if ch == '\'' || ch == '\n' {
        in_char = false
      }
    } else if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
      in_line_comment = true
    } else if ch == '"' {
      in_str = true
    } else if ch == '\'' {
      in_char = true
    } else if ch == '(' {
      depth_paren += 1
    } else if ch == ')' && depth_paren > 0 {
      depth_paren -= 1
    } else if ch == '[' {
      depth_brack += 1
    } else if ch == ']' && depth_brack > 0 {
      depth_brack -= 1
    } else if ch == '{' {
      depth_brace += 1
    } else if ch == '}' && depth_brace > 0 {
      depth_brace -= 1
    } else if depth_paren == 0 &&
      depth_brack == 0 &&
      depth_brace == 0 &&
      ch == '=' {
      let next_is_op = i + 1 < n &&
        (chars[i + 1] == '=' || chars[i + 1] == '>' || chars[i + 1] == '~')
      if !next_is_op {
        cut_u16 = u16_pos
        break
      }
    }
    u16_pos += step
  }
  raw_decl[:cut_u16].trim(chars=" \t\r\n").to_owned()
}

///|
fn extract_header_slice(raw_decl : String) -> String {
  let mut depth_paren = 0
  let mut depth_brack = 0
  let mut in_str = false
  let mut escaped = false
  let mut cut_u16 = raw_decl.length()
  let mut u16_pos = 0
  for ch in raw_decl {
    let step = if ch.to_int() > 0xFFFF { 2 } else { 1 }
    if in_str {
      if escaped {
        escaped = false
      } else if ch == '\\' {
        escaped = true
      } else if ch == '"' {
        in_str = false
      }
    } else if ch == '"' {
      in_str = true
    } else if ch == '(' {
      depth_paren += 1
    } else if ch == ')' && depth_paren > 0 {
      depth_paren -= 1
    } else if ch == '[' {
      depth_brack += 1
    } else if ch == ']' && depth_brack > 0 {
      depth_brack -= 1
    } else if depth_paren == 0 && depth_brack == 0 && ch == '{' {
      cut_u16 = u16_pos
      break
    }
    u16_pos += step
  }
  raw_decl[:cut_u16].trim(chars=" \t\r\n").to_owned()
}

///|
fn split_top_blocks(source : String) -> (Array[BlockSpan], Int32) {
  let lines : Array[String] = []
  for sv in source.split("\n") {
    lines.push(sv.to_owned())
  }
  let total_lines = lines.length()
  let line_start_bytes : Array[Int32] = []
  let mut acc = 0
  for i in 0..<total_lines {
    line_start_bytes.push(acc)
    for ch in lines[i] {
      acc += utf8_char_len(ch)
    }
    if i + 1 < total_lines {
      acc += 1
    }
  }
  let total_bytes = acc
  let blocks : Array[BlockSpan] = []
  let mut blk_start_line = 1
  let mut blk_start_byte = 0
  let mut blk_idx = 0
  for i in 0..<total_lines {
    let trimmed = lines[i].trim_start(chars=" \t")
    if i > 0 && trimmed.has_prefix("///|") {
      let end_byte = line_start_bytes[i]
      blocks.push({
        index: blk_idx,
        start_line: blk_start_line,
        end_line: i,
        start_byte: blk_start_byte,
        end_byte,
      })
      blk_idx += 1
      blk_start_line = i + 1
      blk_start_byte = end_byte
    }
  }
  if total_bytes > blk_start_byte || blocks.is_empty() {
    blocks.push({
      index: blk_idx,
      start_line: blk_start_line,
      end_line: if total_lines == 0 {
        1
      } else {
        total_lines
      },
      start_byte: blk_start_byte,
      end_byte: total_bytes,
    })
  }
  (blocks, total_lines)
}

///|
fn bump(counts : Map[String, Int32], key : String) -> Unit {
  match counts.get(key) {
    Some(v) => counts[key] = v + 1
    None => counts[key] = 1
  }
}

///|
fn is_builtin_type_name(u : String) -> Bool {
  match u {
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
    | "Bool"
    | "Char"
    | "Byte"
    | "Bytes"
    | "BigInt"
    | "String"
    | "StringView"
    | "StringBuilder"
    | "BytesView"
    | "Array"
    | "ArrayView"
    | "MutArrayView"
    | "FixedArray"
    | "ReadOnlyArray"
    | "Map"
    | "Set"
    | "Iter"
    | "Iter2"
    | "Option"
    | "Result"
    | "Unit"
    | "Error"
    | "Json"
    | "Ref"
    | "Debug"
    | "Show"
    | "Eq"
    | "Compare"
    | "Hash"
    | "Default"
    | "ToJson"
    | "FromJson"
    | "Logger"
    | "Some"
    | "None"
    | "Ok"
    | "Err"
    | "Self" => true
    _ => false
  }
}

///|
fn is_test_io_assert_ident(id : String) -> Bool {
  match id {
    "assert_eq"
    | "assert_not_eq"
    | "assert_true"
    | "assert_false"
    | "inspect"
    | "json_inspect"
    | "debug_inspect" => true
    _ => false
  }
}

///|
priv struct AstFeatureCounter {
  mut for_in_count : Int32
}

///|
impl @syntax.IterVisitor for AstFeatureCounter with fn visit_Expr_ForEach(
  env,
  patterns~,
  expr~,
  init~,
  continue_block~,
  body~,
  else_block~,
  where_clause~,
  label~,
  loc~,
) {
  env.for_in_count += 1
  @syntax.IterVisitor::visit_Expr_ForEach(
    @syntax.IterVisitor::base(env),
    patterns~,
    expr~,
    init~,
    continue_block~,
    body~,
    else_block~,
    where_clause~,
    label~,
    loc~,
  )
}

///|
fn is_token_for_in_header(
  toks : Array[(@tokens.Token, @basic.Position, @basic.Position)],
  for_idx : Int32,
) -> Bool {
  let n = toks.length()
  let mut j = for_idx + 1
  let mut p_dep = 0
  let mut b_dep = 0
  while j < n {
    match toks[j].0 {
      @tokens.Token::LPAREN => p_dep += 1
      @tokens.Token::RPAREN => if p_dep > 0 { p_dep -= 1 }
      @tokens.Token::LBRACKET => b_dep += 1
      @tokens.Token::RBRACKET => if b_dep > 0 { b_dep -= 1 }
      @tokens.Token::IN =>
        if p_dep == 0 && b_dep == 0 {
          return true
        }
      @tokens.Token::LBRACE =>
        if p_dep == 0 && b_dep == 0 {
          // Handle struct destructuring patterns like `for { a, b } in xs` and `for i, { a, b } in xs`:
          // if the matching `}` is followed by `in`, `,`, `as`, or `:`, it is a pattern rather than the loop body.
          let mut k = j + 1
          let mut c_dep = 1
          while k < n && c_dep > 0 {
            match toks[k].0 {
              @tokens.Token::LBRACE => c_dep += 1
              @tokens.Token::RBRACE => c_dep -= 1
              @tokens.Token::EOF => break
              _ => ()
            }
            k += 1
          }
          if c_dep != 0 {
            return false
          }
          let mut after = k
          while after < n &&
            (
              toks[after].0 is @tokens.Token::NEWLINE ||
              toks[after].0 is @tokens.Token::COMMENT(_)
            ) {
            after += 1
          }
          if after < n &&
            (
              toks[after].0 is @tokens.Token::IN ||
              toks[after].0 is @tokens.Token::COMMA ||
              toks[after].0 is @tokens.Token::AS ||
              toks[after].0 is @tokens.Token::COLON
            ) {
            j = after
            continue
          }
          return false
        }
      @tokens.Token::EQUAL | @tokens.Token::SEMI(_) | @tokens.Token::EOF =>
        if p_dep == 0 && b_dep == 0 {
          return false
        }
      _ => ()
    }
    j += 1
  }
  false
}

///|
fn format_long_ident(id : @syntax.LongIdent) -> String {
  match id {
    @syntax.LongIdent::Ident(name~) => name
    @syntax.LongIdent::Dot(pkg~, id~) => "@\{pkg}.\{id}"
  }
}

///|
fn format_type_name(tn : @syntax.TypeName) -> String {
  format_long_ident(tn.name)
}

///|
fn format_type_expr(ty : @syntax.Type) -> String {
  match ty {
    @syntax.Type::Name(constr_id~, tys~, ..) => {
      let base = format_long_ident(constr_id.id)
      let args : Array[String] = []
      for t in tys {
        args.push(format_type_expr(t))
      }
      if args.is_empty() {
        base
      } else {
        let joined = args.join(", ")
        "\{base}[\{joined}]"
      }
    }
    @syntax.Type::Option(ty=inner, ..) => "\{format_type_expr(inner)}?"
    @syntax.Type::Tuple(tys~, ..) => {
      let args : Array[String] = []
      for t in tys {
        args.push(format_type_expr(t))
      }
      let joined = args.join(", ")
      "(\{joined})"
    }
    @syntax.Type::Object(cid) => "&\{format_long_ident(cid.id)}"
    @syntax.Type::Arrow(args~, res~, ..) => {
      let arg_strs : Array[String] = []
      for a in args {
        arg_strs.push(format_type_expr(a))
      }
      let joined = arg_strs.join(", ")
      "(\{joined}) -> \{format_type_expr(res)}"
    }
    @syntax.Type::Any(..) => "_"
  }
}

///|
pub fn analyze_source(filename~ : String, source~ : String) -> SourceAnalysis {
  let (cnum_to_u16, cnum_to_u8) = build_offset_tables(source)
  let max_cnum = cnum_to_u8.length()
  let total_bytes = cnum_to_u8[max_cnum - 1]
  let (blocks, total_lines) = split_top_blocks(source)

  let lex = @lexer.tokens_from_string(name=filename, comment=false, source)
  let (impls, parse_reports) = @parser.parse_string(source, name=filename)

  let feature_counts : Map[String, Int32] = Map([])
  let normalized_tokens : Array[String] = []
  let test_io_fingerprints : Array[String] = []

  let toks = lex.tokens
  let n = toks.length()
  for i in 0..<n {
    let (tok, _, _) = toks[i]
    match tok {
      @tokens.Token::NEWLINE | @tokens.Token::EOF | @tokens.Token::SEMI(_) => ()
      @tokens.Token::COMMENT(_) => ()
      @tokens.Token::SUBERROR => {
        bump(feature_counts, "suberror")
        normalized_tokens.push("suberror")
      }
      @tokens.Token::RAISE => {
        bump(feature_counts, "raise")
        normalized_tokens.push("raise")
      }
      @tokens.Token::NORAISE => {
        bump(feature_counts, "noraise")
        normalized_tokens.push("noraise")
      }
      @tokens.Token::TRY
      | @tokens.Token::TRY_QUESTION
      | @tokens.Token::TRY_EXCLAMATION => {
        bump(feature_counts, "try_op")
        normalized_tokens.push("try")
      }
      @tokens.Token::MATCH => {
        bump(feature_counts, "match_expr")
        normalized_tokens.push("match")
      }
      @tokens.Token::IS => {
        bump(feature_counts, "is_expr")
        normalized_tokens.push("is")
      }
      @tokens.Token::USING => {
        bump(feature_counts, "using_decl")
        normalized_tokens.push("using")
      }
      @tokens.Token::EXTEND => {
        bump(feature_counts, "extend_decl")
        normalized_tokens.push("extend")
      }
      @tokens.Token::DEFER => {
        bump(feature_counts, "defer_stmt")
        normalized_tokens.push("defer")
      }
      @tokens.Token::ERRDEFER => {
        bump(feature_counts, "errdefer_stmt")
        normalized_tokens.push("errdefer")
      }
      @tokens.Token::DECLARE => {
        bump(feature_counts, "declare_decl")
        normalized_tokens.push("declare")
      }
      @tokens.Token::LEXMATCH => {
        bump(feature_counts, "lexmatch_expr")
        normalized_tokens.push("lexmatch")
      }
      @tokens.Token::LEXSCAN => {
        bump(feature_counts, "lexscan_expr")
        normalized_tokens.push("lexscan")
      }
      @tokens.Token::ENUMVIEW => {
        bump(feature_counts, "enumview_decl")
        normalized_tokens.push("enumview")
      }
      @tokens.Token::EXTENUM => {
        bump(feature_counts, "extenum_decl")
        normalized_tokens.push("extenum")
      }
      @tokens.Token::WHERE => {
        bump(feature_counts, "where_clause")
        normalized_tokens.push("where")
      }
      @tokens.Token::PROOF_ASSERT => {
        bump(feature_counts, "proof_assert")
        normalized_tokens.push("proof_assert")
      }
      @tokens.Token::PROOF_LET => {
        bump(feature_counts, "proof_let")
        normalized_tokens.push("proof_let")
      }
      @tokens.Token::TRAIT => {
        bump(feature_counts, "trait_decl")
        normalized_tokens.push("trait")
      }
      @tokens.Token::IMPL => {
        bump(feature_counts, "impl_decl")
        normalized_tokens.push("impl")
      }
      @tokens.Token::STRUCT => {
        bump(feature_counts, "struct_decl")
        normalized_tokens.push("struct")
      }
      @tokens.Token::ENUM => {
        bump(feature_counts, "enum_decl")
        normalized_tokens.push("enum")
      }
      @tokens.Token::FOR => {
        if !parse_reports.is_empty() && is_token_for_in_header(toks, i) {
          bump(feature_counts, "for_in")
        }
        normalized_tokens.push("for")
      }
      @tokens.Token::LOOP => {
        bump(feature_counts, "loop_expr")
        normalized_tokens.push("loop")
      }
      @tokens.Token::ASYNC => {
        bump(feature_counts, "async_fn")
        normalized_tokens.push("async")
      }
      @tokens.Token::TEST => {
        bump(feature_counts, "test_block")
        normalized_tokens.push("test")
      }
      @tokens.Token::FN => normalized_tokens.push("fn")
      @tokens.Token::LET => normalized_tokens.push("let")
      @tokens.Token::VAR => normalized_tokens.push("var")
      @tokens.Token::MUTABLE => normalized_tokens.push("mut")
      @tokens.Token::READONLY => normalized_tokens.push("readonly")
      @tokens.Token::NOCANCEL => normalized_tokens.push("nocancel")
      @tokens.Token::NOBREAK => normalized_tokens.push("nobreak")
      @tokens.Token::PACKAGE => normalized_tokens.push("package")
      @tokens.Token::THROW => normalized_tokens.push("throw")
      @tokens.Token::LETREC => normalized_tokens.push("letrec")
      @tokens.Token::FORALL => normalized_tokens.push("forall")
      @tokens.Token::EXISTS => normalized_tokens.push("exists")
      @tokens.Token::IMPLIES => normalized_tokens.push("implies")
      @tokens.Token::IF => normalized_tokens.push("if")
      @tokens.Token::ELSE => normalized_tokens.push("else")
      @tokens.Token::RETURN => normalized_tokens.push("return")
      @tokens.Token::PUB => normalized_tokens.push("pub")
      @tokens.Token::LPAREN => normalized_tokens.push("(")
      @tokens.Token::RPAREN => normalized_tokens.push(")")
      @tokens.Token::LBRACE => normalized_tokens.push("{")
      @tokens.Token::RBRACE => normalized_tokens.push("}")
      @tokens.Token::LBRACKET => normalized_tokens.push("[")
      @tokens.Token::RBRACKET => normalized_tokens.push("]")
      @tokens.Token::COMMA => normalized_tokens.push(",")
      @tokens.Token::COLON => normalized_tokens.push(":")
      @tokens.Token::EQUAL => normalized_tokens.push("=")
      @tokens.Token::THIN_ARROW => normalized_tokens.push("->")
      @tokens.Token::FAT_ARROW => normalized_tokens.push("=>")
      @tokens.Token::PLUS => normalized_tokens.push("+")
      @tokens.Token::MINUS => normalized_tokens.push("-")
      @tokens.Token::STAR => normalized_tokens.push("*")
      @tokens.Token::RANGE_LT_INCLUSIVE => normalized_tokens.push("..<=")
      @tokens.Token::RANGE_INCLUSIVE => normalized_tokens.push("..=")
      @tokens.Token::RANGE_EXCLUSIVE => normalized_tokens.push("..<")
      @tokens.Token::RANGE_INCLUSIVE_REV => normalized_tokens.push(">=..")
      @tokens.Token::RANGE_EXCLUSIVE_REV => normalized_tokens.push(">..")
      @tokens.Token::ELLIPSIS => normalized_tokens.push("...")
      @tokens.Token::DOTDOT => normalized_tokens.push("..")
      @tokens.Token::PIPE => normalized_tokens.push("|>")
      @tokens.Token::PIPE_LEFT => normalized_tokens.push("<|")
      @tokens.Token::LT_PLUS => normalized_tokens.push("<+")
      @tokens.Token::LT_QUESTION => normalized_tokens.push("<?")
      @tokens.Token::EQ_TILDE => normalized_tokens.push("=~")
      @tokens.Token::INFIX1(op)
      | @tokens.Token::INFIX2(op)
      | @tokens.Token::INFIX3(op)
      | @tokens.Token::INFIX4(op) => normalized_tokens.push(op)
      @tokens.Token::INT(v) => normalized_tokens.push("INT:\{v}")
      @tokens.Token::FLOAT(v) | @tokens.Token::DOUBLE(v) =>
        normalized_tokens.push("NUM:\{v}")
      @tokens.Token::STRING(v) => normalized_tokens.push("STR:\{v}")
      @tokens.Token::TRUE => normalized_tokens.push("true")
      @tokens.Token::FALSE => normalized_tokens.push("false")
      @tokens.Token::UIDENT(u) =>
        if is_builtin_type_name(u) {
          normalized_tokens.push(u)
        } else {
          normalized_tokens.push("TYPE_ID")
        }
      @tokens.Token::LIDENT(id) => {
        if (id == "inspect" || id == "json_inspect" || id == "debug_inspect") &&
          i + 1 < n &&
          toks[i + 1].0 is @tokens.Token::LPAREN {
          bump(feature_counts, "inspect_call")
        }
        if i + 2 < n &&
          toks[i + 1].0 is @tokens.Token::EXCLAMATION &&
          toks[i + 2].0 is @tokens.Token::LPAREN {
          bump(feature_counts, "legacy_bang_call")
        }
        if is_test_io_assert_ident(id) && i + 1 < n {
          let mut j = i + 1
          if toks[j].0 is @tokens.Token::EXCLAMATION && j + 1 < n {
            j += 1
          }
          if toks[j].0 is @tokens.Token::LPAREN {
            let lits : Array[String] = []
            let mut depth = 1
            let mut k = j + 1
            while k < n && depth > 0 {
              match toks[k].0 {
                @tokens.Token::LPAREN => depth += 1
                @tokens.Token::RPAREN => depth -= 1
                @tokens.Token::INT(v) => lits.push("I:\{v}")
                @tokens.Token::FLOAT(v) | @tokens.Token::DOUBLE(v) =>
                  lits.push("F:\{v}")
                @tokens.Token::STRING(s) | @tokens.Token::MULTILINE_STRING(s) =>
                  if s.length() <= 64 {
                    lits.push("S:\{s}")
                  }
                @tokens.Token::TRUE => lits.push("B:true")
                @tokens.Token::FALSE => lits.push("B:false")
                _ => ()
              }
              k += 1
            }
            let min_lits = if id == "assert_true" || id == "assert_false" {
              1
            } else {
              2
            }
            if lits.length() >= min_lits {
              let joined_lits = lits.join("|")
              test_io_fingerprints.push("\{id}(\{joined_lits})")
            }
          }
        }
        normalized_tokens.push("ID")
      }
      _ => normalized_tokens.push("TOK")
    }
  }

  let symbols : Array[SymbolItem] = []
  let fim_spans : Array[FimSpan] = []

  let map_loc_bytes = fn(
    loc : @basic.Location,
  ) -> (Int32, Int32, Int32, Int32) {
    let sc = clamp_idx(loc.start.cnum, max_cnum)
    let ec = clamp_idx(loc.end.cnum, max_cnum)
    (cnum_to_u8[sc], cnum_to_u8[ec], cnum_to_u16[sc], cnum_to_u16[ec])
  }

  let ast_counter : AstFeatureCounter = { for_in_count: 0 }
  for imp in impls {
    if parse_reports.is_empty() {
      @syntax.IterVisitor::visit_Impl(ast_counter, imp)
    }
    match imp {
      @syntax.Impl::TopFuncDef(fun_decl~, decl_body~, loc~, ..) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let raw_decl = source[ds_u16:de_u16].to_owned()
        let sig = extract_header_slice(raw_decl)
        let m_name = fun_decl.name.name
        let (owner_type, full_name, kind) = match fun_decl.type_name {
          Some(tn) => {
            let owner = format_type_name(tn)
            (owner, "\{owner}::\{m_name}", "method")
          }
          None => ("", m_name, "fn")
        }
        let is_pub = fun_decl.vis is @syntax.Visibility::Pub(..)
        let has_raise = !(fun_decl.error_type is @syntax.ErrorType::NoErrorType ||
          fun_decl.error_type is @syntax.ErrorType::Noraise(..))
        let mut bs_b = -1
        let mut be_b = -1
        if decl_body is @syntax.DeclBody::DeclBody(expr~) {
          let bloc = @syntax.loc_of_expression(expr)
          let (b0, b1, _, _) = map_loc_bytes(bloc)
          bs_b = b0
          be_b = b1
          if b1 > b0 {
            fim_spans.push({
              kind: "fn_body",
              name: full_name,
              start_byte: b0,
              end_byte: b1,
            })
          }
        }
        symbols.push({
          kind,
          name: full_name,
          is_pub,
          is_async: fun_decl.is_async is Some(_),
          has_raise,
          is_deprecated: has_deprecated_attr(fun_decl.attrs),
          signature: sig,
          docstring: clean_docstring(fun_decl.doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: bs_b,
          body_end_byte: be_b,
          owner_type,
          trait_name: "",
          self_type: owner_type,
          method_name: if owner_type.is_empty() { "" } else { m_name },
        })
      }
      @syntax.Impl::TopImpl(
        self_ty~,
        trait_~,
        method_name~,
        err_ty~,
        body~,
        vis~,
        loc~,
        attrs~,
        doc~,
        ..
      ) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let raw_decl = source[ds_u16:de_u16].to_owned()
        let sig = extract_header_slice(raw_decl)
        let tr_name = format_type_name(trait_)
        let st_name = match self_ty {
          Some(st) => format_type_expr(st)
          None => ""
        }
        let m_name = method_name.name
        let full_name = if st_name.is_empty() {
          "\{tr_name}::\{m_name}"
        } else {
          "\{tr_name}::\{st_name}::\{m_name}"
        }
        let is_pub = vis is @syntax.Visibility::Pub(..)
        let has_raise = !(err_ty is @syntax.ErrorType::NoErrorType ||
          err_ty is @syntax.ErrorType::Noraise(..))
        let mut bs_b = -1
        let mut be_b = -1
        if body is @syntax.DeclBody::DeclBody(expr~) {
          let bloc = @syntax.loc_of_expression(expr)
          let (b0, b1, _, _) = map_loc_bytes(bloc)
          bs_b = b0
          be_b = b1
          if b1 > b0 {
            fim_spans.push({
              kind: "trait_impl_body",
              name: full_name,
              start_byte: b0,
              end_byte: b1,
            })
          }
        }
        symbols.push({
          kind: "trait_impl",
          name: full_name,
          is_pub,
          is_async: false,
          has_raise,
          is_deprecated: has_deprecated_attr(attrs),
          signature: sig,
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: bs_b,
          body_end_byte: be_b,
          owner_type: st_name,
          trait_name: tr_name,
          self_type: st_name,
          method_name: m_name,
        })
      }
      @syntax.Impl::TopTypeDef(td) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(td.loc)
        let raw_decl = source[ds_u16:de_u16].to_owned()
        let kind = match td.components {
          @syntax.TypeDesc::Record(..) => "struct"
          @syntax.TypeDesc::TupleStruct(_) => "struct"
          @syntax.TypeDesc::Variant(_) => "enum"
          @syntax.TypeDesc::Error(_) => "suberror"
          _ => "type"
        }
        if de_b > ds_b {
          fim_spans.push({
            kind: "\{kind}_decl",
            name: td.tycon,
            start_byte: ds_b,
            end_byte: de_b,
          })
        }
        symbols.push({
          kind,
          name: td.tycon,
          is_pub: td.type_vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(td.attrs),
          signature: extract_header_slice(raw_decl),
          docstring: clean_docstring(td.doc),
          start_line: td.loc.start.lnum,
          end_line: td.loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: -1,
          body_end_byte: -1,
          owner_type: "",
          trait_name: "",
          self_type: "",
          method_name: "",
        })
      }
      @syntax.Impl::TopTrait(tr) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(tr.loc)
        let raw_decl = source[ds_u16:de_u16].to_owned()
        symbols.push({
          kind: "trait",
          name: tr.name.name,
          is_pub: tr.vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(tr.attrs),
          signature: extract_header_slice(raw_decl),
          docstring: clean_docstring(tr.doc),
          start_line: tr.loc.start.lnum,
          end_line: tr.loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: -1,
          body_end_byte: -1,
          owner_type: "",
          trait_name: "",
          self_type: "",
          method_name: "",
        })
      }
      @syntax.Impl::TopTest(expr~, name~, loc~, attrs~, doc~, ..) => {
        let (ds_b, de_b, _, _) = map_loc_bytes(loc)
        let bloc = @syntax.loc_of_expression(expr)
        let (bs_b, be_b, _, _) = map_loc_bytes(bloc)
        let tname = match name {
          Some((s, _)) => s
          None => "<anonymous_test>"
        }
        symbols.push({
          kind: "test",
          name: tname,
          is_pub: false,
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(attrs),
          signature: "test \"\{tname}\"",
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: bs_b,
          body_end_byte: be_b,
          owner_type: "",
          trait_name: "",
          self_type: "",
          method_name: "",
        })
      }
      @syntax.Impl::TopExtend(
        type_name~,
        trait_~,
        names~,
        vis~,
        attrs~,
        loc~,
        doc~,
      ) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let raw_decl = source[ds_u16:de_u16].trim(chars=" \t\r\n").to_owned()
        let owner = format_type_name(type_name)
        let tr_name = format_type_name(trait_)
        let ext_names : Array[String] = []
        for item in names {
          ext_names.push(item.binder.name)
        }
        let joined_names = ext_names.join(",")
        let full_name = if joined_names.is_empty() {
          "\{owner}::\{tr_name}"
        } else {
          "\{owner}::\{tr_name}::\{joined_names}"
        }
        symbols.push({
          kind: "extend",
          name: full_name,
          is_pub: vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(attrs),
          signature: raw_decl,
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: -1,
          body_end_byte: -1,
          owner_type: owner,
          trait_name: tr_name,
          self_type: owner,
          method_name: joined_names,
        })
      }
      @syntax.Impl::TopView(
        source_ty~,
        view_type_name~,
        view_func_name~,
        body~,
        vis~,
        loc~,
        attrs~,
        doc~,
        ..
      ) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let bloc = @syntax.loc_of_expression(body)
        let (bs_b, be_b, bs_u16, _) = map_loc_bytes(bloc)
        let sig_end = if bs_u16 > ds_u16 && bs_u16 <= de_u16 {
          bs_u16
        } else {
          de_u16
        }
        let sig = source[ds_u16:sig_end].trim(chars=" \t\r\n").to_owned()
        let owner = format_type_expr(source_ty)
        if be_b > bs_b {
          fim_spans.push({
            kind: "view_body",
            name: view_type_name,
            start_byte: bs_b,
            end_byte: be_b,
          })
        }
        symbols.push({
          kind: "view",
          name: view_type_name,
          is_pub: vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(attrs),
          signature: sig,
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: bs_b,
          body_end_byte: be_b,
          owner_type: owner,
          trait_name: "",
          self_type: owner,
          method_name: view_func_name.name,
        })
      }
      @syntax.Impl::TopImplRelation(
        self_ty~,
        trait_~,
        vis~,
        attrs~,
        loc~,
        doc~,
        is_declare~,
        ..
      ) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let raw_decl = source[ds_u16:de_u16].trim(chars=" \t\r\n").to_owned()
        let tr_name = format_type_name(trait_)
        let st_name = format_type_expr(self_ty)
        let full_name = "\{tr_name}::\{st_name}"
        let kind = if is_declare {
          "declare_impl_relation"
        } else {
          "impl_relation"
        }
        symbols.push({
          kind,
          name: full_name,
          is_pub: vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(attrs),
          signature: raw_decl,
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: -1,
          body_end_byte: -1,
          owner_type: st_name,
          trait_name: tr_name,
          self_type: st_name,
          method_name: "",
        })
      }
      @syntax.Impl::TopUsing(pkg~, names~, vis~, attrs~, loc~, doc~) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let raw_decl = source[ds_u16:de_u16].trim(chars=" \t\r\n").to_owned()
        let used_names : Array[String] = []
        for item in names {
          let (alias_target, _) = item
          used_names.push(alias_target.binder.name)
        }
        let joined = used_names.join(",")
        let full_name = if joined.is_empty() {
          "@\{pkg.name}"
        } else {
          "@\{pkg.name}::\{joined}"
        }
        symbols.push({
          kind: "using",
          name: full_name,
          is_pub: vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(attrs),
          signature: raw_decl,
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: -1,
          body_end_byte: -1,
          owner_type: "",
          trait_name: "",
          self_type: "",
          method_name: joined,
        })
      }
      @syntax.Impl::TopLetDef(
        binder~,
        expr~,
        vis~,
        is_constant~,
        loc~,
        attrs~,
        doc~,
        is_declare~,
        ..
      ) => {
        let (ds_b, de_b, ds_u16, de_u16) = map_loc_bytes(loc)
        let raw_decl = source[ds_u16:de_u16].trim(chars=" \t\r\n").to_owned()
        let kind = if is_declare {
          "declare_let"
        } else if is_constant {
          "const"
        } else {
          "let"
        }
        let mut bs_b = -1
        let mut be_b = -1
        if !is_declare {
          let eloc = @syntax.loc_of_expression(expr)
          let (b0, b1, _, _) = map_loc_bytes(eloc)
          bs_b = b0
          be_b = b1
        }
        let sig = if is_declare {
          raw_decl
        } else {
          extract_let_header_slice(raw_decl)
        }
        symbols.push({
          kind,
          name: binder.name,
          is_pub: vis is @syntax.Visibility::Pub(..),
          is_async: false,
          has_raise: false,
          is_deprecated: has_deprecated_attr(attrs),
          signature: sig,
          docstring: clean_docstring(doc),
          start_line: loc.start.lnum,
          end_line: loc.end.lnum,
          decl_start_byte: ds_b,
          decl_end_byte: de_b,
          body_start_byte: bs_b,
          body_end_byte: be_b,
          owner_type: "",
          trait_name: "",
          self_type: "",
          method_name: "",
        })
      }
      _ => ()
    }
  }
  if parse_reports.is_empty() && ast_counter.for_in_count > 0 {
    feature_counts["for_in"] = ast_counter.for_in_count
  }

  {
    filename,
    total_bytes,
    total_lines,
    has_parse_error: !lex.errors.is_empty() || !parse_reports.is_empty(),
    parse_error_count: parse_reports.length(),
    lexical_error_count: lex.errors.length(),
    blocks,
    symbols,
    fim_spans,
    feature_counts,
    normalized_tokens,
    test_io_fingerprints,
  }
}
