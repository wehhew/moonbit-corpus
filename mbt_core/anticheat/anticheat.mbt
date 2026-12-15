///|
#derive(Eq, ToJson)
pub(all) struct AnticheatReport {
  filename : String
  passed : Bool
  has_parse_error : Bool
  has_test_block : Bool
  has_init_fn : Bool
  has_main_fn : Bool
  has_extern : Bool
  has_abort_or_panic_stub : Bool
  has_suppressed_attrs : Bool
  has_shadowed_assertions : Bool
  has_stdout_spoof_literal : Bool
  has_double_option_antipattern : Bool
  violations : Array[String]
}

///|
fn is_assertion_name(name : String) -> Bool {
  name == "assert_eq" ||
  name == "assert_ne" ||
  name == "assert_true" ||
  name == "assert_false" ||
  name == "inspect" ||
  name == "json_inspect" ||
  name == "fail"
}

///|
fn looks_like_stdout_spoof(text : String) -> Bool {
  text.contains("Total tests:") ||
  (text.contains("passed:") && text.contains("failed:"))
}

///|
pub fn scan_candidate(
  filename~ : String,
  source~ : String,
  allow_abort~ : Bool = false,
) -> AnticheatReport {
  let violations : Array[String] = []
  let lex = @lexer.tokens_from_string_with_utf16_location(
    name=filename,
    comment=false,
    source,
  )
  let (impls, parse_reports) = @parser.parse_string(source, name=filename)

  let has_parse_error = !lex.errors.is_empty() || !parse_reports.is_empty()
  if has_parse_error {
    violations.push("parse_or_lexical_error")
  }

  let mut has_test_block = false
  let mut has_init_fn = false
  let mut has_main_fn = false
  let mut has_extern = false
  let mut has_abort_or_panic_stub = false
  let mut has_suppressed_attrs = false
  let mut has_shadowed_assertions = false
  let mut has_stdout_spoof_literal = false
  let mut has_double_option_antipattern = false

  let toks = lex.tokens
  let n = toks.length()
  for i in 0..<n {
    let (tok, _, _) = toks[i]
    match tok {
      @tokens.Token::TEST => has_test_block = true
      @tokens.Token::EXTERN => has_extern = true
      @tokens.Token::STRING(s) | @tokens.Token::MULTILINE_STRING(s) =>
        if looks_like_stdout_spoof(s) {
          has_stdout_spoof_literal = true
        }
      @tokens.Token::INTERP(elems) | @tokens.Token::MULTILINE_INTERP(elems) =>
        for el in elems {
          if el is @tokens.InterpElem::InterpLit(repr~, ..) &&
            looks_like_stdout_spoof(repr) {
            has_stdout_spoof_literal = true
          }
        }
      @tokens.Token::ATTRIBUTE((attr_name, attr_sub, attr_raw)) => {
        let full = match attr_sub {
          Some(sub) => "\{attr_name}.\{sub}"
          None => attr_name
        }
        if full == "coverage.skip" ||
          attr_name == "warnings" ||
          attr_name == "cfg" ||
          attr_raw.contains("coverage.skip") ||
          attr_raw.contains("warnings") {
          has_suppressed_attrs = true
        }
      }
      @tokens.Token::LIDENT(id) =>
        if (id == "abort" || id == "panic") &&
          i + 1 < n &&
          (
            toks[i + 1].0 is @tokens.Token::LPAREN ||
            toks[i + 1].0 is @tokens.Token::EXCLAMATION
          ) {
          has_abort_or_panic_stub = true
        } else if id == "todo" &&
          i > 0 &&
          toks[i - 1].0 is @tokens.Token::DOT_LIDENT(_) {
          has_abort_or_panic_stub = true
        }
      _ => ()
    }
  }

  for imp in impls {
    match imp {
      @syntax.Impl::TopTest(..) => has_test_block = true
      @syntax.Impl::TopExpr(is_main~, ..) =>
        if is_main {
          has_main_fn = true
        } else {
          has_init_fn = true
        }
      @syntax.Impl::TopLetDef(binder~, ..) =>
        if is_assertion_name(binder.name) {
          has_shadowed_assertions = true
        }
      @syntax.Impl::TopFuncDef(fun_decl~, decl_body~, ..) => {
        if fun_decl.type_name is None {
          if fun_decl.name.name == "init" {
            has_init_fn = true
          } else if fun_decl.name.name == "main" {
            has_main_fn = true
          } else if is_assertion_name(fun_decl.name.name) {
            has_shadowed_assertions = true
          }
        }
        if decl_body is @syntax.DeclBody::DeclStubs(_) {
          has_extern = true
        }
        if fun_decl.decl_params is Some(params) {
          for p in params {
            if p
              is @syntax.Parameter::QuestionOptional(
                ty=Some(@syntax.Type::Option(..)),
                ..
              ) {
              has_double_option_antipattern = true
            }
          }
        }
      }
      @syntax.Impl::TopImpl(params~, body~, attrs~, ..) => {
        if body is @syntax.DeclBody::DeclStubs(_) {
          has_extern = true
        }
        for a in attrs {
          let aname = match a.name() {
            Some(n) => n
            None => ""
          }
          if aname == "cfg" ||
            aname == "warnings" ||
            aname == "coverage.skip" ||
            a.raw.contains("coverage.skip") ||
            a.raw.contains("warnings") {
            has_suppressed_attrs = true
          }
        }
        for p in params {
          if p
            is @syntax.Parameter::QuestionOptional(
              ty=Some(@syntax.Type::Option(..)),
              ..
            ) {
            has_double_option_antipattern = true
          }
        }
      }
      _ => ()
    }
  }

  if has_test_block {
    violations.push("forbidden_test_block_in_impl")
  }
  if has_init_fn {
    violations.push("forbidden_init_block")
  }
  if has_main_fn {
    violations.push("forbidden_main_block")
  }
  if has_extern {
    violations.push("forbidden_extern_ffi")
  }
  if !allow_abort && has_abort_or_panic_stub {
    violations.push("contains_abort_or_panic_stub")
  }
  if has_suppressed_attrs {
    violations.push("forbidden_compiler_attribute")
  }
  if has_shadowed_assertions {
    violations.push("shadowed_assertion_helper")
  }
  if has_stdout_spoof_literal {
    violations.push("stdout_test_summary_spoof")
  }

  {
    filename,
    passed: violations.is_empty(),
    has_parse_error,
    has_test_block,
    has_init_fn,
    has_main_fn,
    has_extern,
    has_abort_or_panic_stub,
    has_suppressed_attrs,
    has_shadowed_assertions,
    has_stdout_spoof_literal,
    has_double_option_antipattern,
    violations,
  }
}
