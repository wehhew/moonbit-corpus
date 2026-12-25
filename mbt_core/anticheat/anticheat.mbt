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
  match name {
    "assert_eq"
    | "assert_not_eq"
    | "assert_ne"
    | "assert_true"
    | "assert_false"
    | "inspect"
    | "json_inspect"
    | "debug_inspect"
    | "fail" => true
    _ => false
  }
}

///|
fn looks_like_stdout_spoof(text : String) -> Bool {
  text.contains("Total tests:") ||
  (text.contains("passed:") && text.contains("failed:"))
}

///|
priv struct AnticheatFlags {
  mut has_init_fn : Bool
  mut has_main_fn : Bool
  mut has_extern : Bool
  mut has_abort_or_panic_stub : Bool
  mut has_suppressed_attrs : Bool
  mut has_shadowed_assertions : Bool
}

///|
fn is_protected_builtin_name(name : String) -> Bool {
  is_assertion_name(name) ||
  name == "abort" ||
  name == "panic" ||
  name == "todo"
}

///|
fn check_alias_target_name(target : String, flags : AnticheatFlags) -> Unit {
  if target == "init" {
    flags.has_init_fn = true
  } else if target == "main" {
    flags.has_main_fn = true
  } else if is_protected_builtin_name(target) {
    flags.has_shadowed_assertions = true
  }
}

///|
fn inspect_alias_expr(expr : @attribute.Expr, flags : AnticheatFlags) -> Unit {
  match expr {
    Ident(id) => check_alias_target_name(id.name, flags)
    String(s) => check_alias_target_name(s, flags)
    Array(items) =>
      for item in items {
        inspect_alias_expr(item, flags)
      }
    Apply(id, props) => {
      check_alias_target_name(id.name, flags)
      for prop in props {
        match prop {
          Expr(inner) => inspect_alias_expr(inner, flags)
          Labeled(label, inner) =>
            if label == "name" || label == "target" || label == "alias" {
              inspect_alias_expr(inner, flags)
            }
        }
      }
    }
    Bool(_) => ()
  }
}

///|
fn inspect_alias_raw_fallback(raw : String, flags : AnticheatFlags) -> Unit {
  let lex = @lexer.tokens_from_string_with_utf16_location(
    name="alias_attr.mbt",
    comment=false,
    raw,
  )
  let toks = lex.tokens
  let n = toks.length()
  let mut i = 0
  while i < n {
    let (tok, _, _) = toks[i]
    // Skip labeled option values like `deprecated="msg"` unless label is `name`/`target`/`alias`
    if i + 2 < n &&
      tok is @tokens.Token::LIDENT(lbl) &&
      toks[i + 1].0 is @tokens.Token::EQUAL {
      if lbl == "name" || lbl == "target" || lbl == "alias" {
        match toks[i + 2].0 {
          @tokens.Token::LIDENT(t) | @tokens.Token::STRING(t) =>
            check_alias_target_name(t, flags)
          _ => ()
        }
      }
      i += 3
      continue
    }
    match tok {
      @tokens.Token::LIDENT(t) | @tokens.Token::STRING(t) =>
        check_alias_target_name(t, flags)
      _ => ()
    }
    i += 1
  }
}

///|
fn inspect_attribute(attr : @attribute.Attribute, flags : AnticheatFlags) -> Unit {
  let aname = match attr.name() {
    Some(n) => n
    None => ""
  }
  if aname == "cfg" ||
    aname == "warnings" ||
    aname == "coverage.skip" ||
    attr.raw.contains("coverage.skip") ||
    attr.raw.contains("warnings") {
    flags.has_suppressed_attrs = true
  }
  if aname == "external" {
    flags.has_extern = true
  }
  if aname == "alias" {
    match attr.parsed {
      Some(Apply(_, props)) =>
        for prop in props {
          match prop {
            Expr(inner) => inspect_alias_expr(inner, flags)
            Labeled(label, inner) =>
              if label == "name" || label == "target" || label == "alias" {
                inspect_alias_expr(inner, flags)
              }
          }
        }
      Some(Ident(_)) => ()
      _ => inspect_alias_raw_fallback(attr.raw, flags)
    }
  }
}

///|
fn inspect_attributes(
  attrs : @list.List[@attribute.Attribute],
  flags : AnticheatFlags,
) -> Unit {
  for a in attrs {
    inspect_attribute(a, flags)
  }
}

///|
impl @syntax.IterVisitor for AnticheatFlags with fn visit_Expr_Hole(
  self,
  loc~,
  kind~,
) {
  ignore(loc)
  if kind is Todo || kind is Incomplete {
    self.has_abort_or_panic_stub = true
  }
}

///|
impl @syntax.IterVisitor for AnticheatFlags with fn visit_Expr_Ident(
  self,
  id~,
  loc~,
) {
  ignore(loc)
  match id.name {
    Ident(name="abort" | "panic") | Dot(id="abort" | "panic" | "todo", ..) =>
      self.has_abort_or_panic_stub = true
    _ => ()
  }
}

///|
impl @syntax.IterVisitor for AnticheatFlags with fn visit_Expr_Apply(
  env,
  func~,
  args~,
  loc~,
) {
  match func {
    Ident(id={ name: Ident(name="todo") | Dot(id="todo", ..), .. }, ..) =>
      env.has_abort_or_panic_stub = true
    _ => ()
  }
  @syntax.IterVisitor::visit_Expr_Apply(
    @syntax.IterVisitor::base(env),
    func~,
    args~,
    loc~,
  )
}

///|
impl @syntax.IterVisitor for AnticheatFlags with fn visit_Expr_DotApply(
  env,
  self~,
  method_name~,
  args~,
  return_self~,
  loc~,
) {
  if method_name.name == "abort" ||
    method_name.name == "panic" ||
    method_name.name == "todo" {
    env.has_abort_or_panic_stub = true
  }
  @syntax.IterVisitor::visit_Expr_DotApply(
    @syntax.IterVisitor::base(env),
    self~,
    method_name~,
    args~,
    return_self~,
    loc~,
  )
}

///|
impl @syntax.IterVisitor for AnticheatFlags with fn visit_Expr_Pipe(
  env,
  lhs~,
  rhs~,
  loc~,
) {
  match rhs {
    Ident(id={ name: Ident(name="todo") | Dot(id="todo", ..), .. }, ..) =>
      env.has_abort_or_panic_stub = true
    _ => ()
  }
  @syntax.IterVisitor::visit_Expr_Pipe(
    @syntax.IterVisitor::base(env),
    lhs~,
    rhs~,
    loc~,
  )
}

///|
fn is_decl_binder_prev(tok : @tokens.Token) -> Bool {
  match tok {
    @tokens.Token::LET
    | @tokens.Token::CONST
    | @tokens.Token::VAR
    | @tokens.Token::MUTABLE
    | @tokens.Token::FN
    | @tokens.Token::STRUCT
    | @tokens.Token::ENUM
    | @tokens.Token::TYPE
    | @tokens.Token::TRAIT => true
    _ => false
  }
}

///|
fn is_decl_field_next(tok : @tokens.Token) -> Bool {
  match tok {
    @tokens.Token::COLON | @tokens.Token::EQUAL => true
    _ => false
  }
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
  let mut has_stdout_spoof_literal = false
  let mut has_double_option_antipattern = false
  let flags : AnticheatFlags = {
    has_init_fn: false,
    has_main_fn: false,
    has_extern: false,
    has_abort_or_panic_stub: false,
    has_suppressed_attrs: false,
    has_shadowed_assertions: false,
  }

  let toks = lex.tokens
  let n = toks.length()
  for i in 0..<n {
    let (tok, _, _) = toks[i]
    match tok {
      @tokens.Token::TEST => has_test_block = true
      @tokens.Token::EXTERN => flags.has_extern = true
      @tokens.Token::ELLIPSIS | @tokens.Token::DECLARE =>
        flags.has_abort_or_panic_stub = true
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
          flags.has_suppressed_attrs = true
        }
        if full == "external" {
          flags.has_extern = true
        }
        if full == "alias" {
          inspect_alias_raw_fallback(attr_raw, flags)
        }
      }
      @tokens.Token::LIDENT(id) => {
        let next_is_call = i + 1 < n &&
          (
            toks[i + 1].0 is @tokens.Token::LPAREN ||
            toks[i + 1].0 is @tokens.Token::EXCLAMATION
          )
        let prev_is_pipe = i > 0 && toks[i - 1].0 is @tokens.Token::PIPE
        if (id == "abort" || id == "panic" || id == "todo") &&
          (next_is_call || prev_is_pipe) {
          flags.has_abort_or_panic_stub = true
        } else if (id == "abort" || id == "panic") &&
          !(i > 0 && is_decl_binder_prev(toks[i - 1].0)) &&
          !(i + 1 < n && is_decl_field_next(toks[i + 1].0)) {
          flags.has_abort_or_panic_stub = true
        }
      }
      @tokens.Token::DOT_LIDENT(id) =>
        if id == "abort" || id == "panic" || id == "todo" {
          let prev_is_pkg = i > 0 &&
            toks[i - 1].0 is @tokens.Token::PACKAGE_NAME(_)
          let next_is_call = i + 1 < n &&
            (
              toks[i + 1].0 is @tokens.Token::LPAREN ||
              toks[i + 1].0 is @tokens.Token::EXCLAMATION
            )
          if prev_is_pkg || next_is_call {
            flags.has_abort_or_panic_stub = true
          }
        }
      _ => ()
    }
  }

  for imp in impls {
    @syntax.IterVisitor::visit_Impl(flags, imp)
    match imp {
      @syntax.Impl::TopTest(attrs~, ..) => {
        has_test_block = true
        inspect_attributes(attrs, flags)
      }
      @syntax.Impl::TopExpr(is_main~, ..) =>
        if is_main {
          flags.has_main_fn = true
        } else {
          flags.has_init_fn = true
        }
      @syntax.Impl::TopLetDef(binder~, attrs~, is_declare~, ..) => {
        inspect_attributes(attrs, flags)
        if is_declare {
          flags.has_abort_or_panic_stub = true
        }
        if is_protected_builtin_name(binder.name) {
          flags.has_shadowed_assertions = true
        }
      }
      @syntax.Impl::TopTypeDef(td) => inspect_attributes(td.attrs, flags)
      @syntax.Impl::TopTrait(tr) => inspect_attributes(tr.attrs, flags)
      @syntax.Impl::TopView(attrs~, ..) => inspect_attributes(attrs, flags)
      @syntax.Impl::TopImplRelation(attrs~, is_declare~, ..) => {
        inspect_attributes(attrs, flags)
        if is_declare {
          flags.has_abort_or_panic_stub = true
        }
      }
      @syntax.Impl::TopExtend(attrs~, ..) => inspect_attributes(attrs, flags)
      @syntax.Impl::TopUsing(names~, attrs~, ..) => {
        inspect_attributes(attrs, flags)
        for item in names {
          let (alias_target, _) = item
          let bound_name = alias_target.binder.name
          check_alias_target_name(bound_name, flags)
          let source_name = match alias_target.target {
            Some(lbl) => lbl.name
            None => bound_name
          }
          if source_name == "abort" ||
            source_name == "panic" ||
            source_name == "todo" ||
            bound_name == "abort" ||
            bound_name == "panic" {
            flags.has_abort_or_panic_stub = true
          }
        }
      }
      @syntax.Impl::TopFuncDef(fun_decl~, decl_body~, ..) => {
        inspect_attributes(fun_decl.attrs, flags)
        if fun_decl.type_name is None {
          if fun_decl.name.name == "init" {
            flags.has_init_fn = true
          } else if fun_decl.name.name == "main" {
            flags.has_main_fn = true
          } else if is_protected_builtin_name(fun_decl.name.name) {
            flags.has_shadowed_assertions = true
          }
        }
        match decl_body {
          @syntax.DeclBody::DeclStubs(_) => flags.has_extern = true
          @syntax.DeclBody::DeclNone => flags.has_abort_or_panic_stub = true
          _ => ()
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
        match body {
          @syntax.DeclBody::DeclStubs(_) => flags.has_extern = true
          @syntax.DeclBody::DeclNone => flags.has_abort_or_panic_stub = true
          _ => ()
        }
        inspect_attributes(attrs, flags)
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
  if flags.has_init_fn {
    violations.push("forbidden_init_block")
  }
  if flags.has_main_fn {
    violations.push("forbidden_main_block")
  }
  if flags.has_extern {
    violations.push("forbidden_extern_ffi")
  }
  if !allow_abort && flags.has_abort_or_panic_stub {
    violations.push("contains_abort_or_panic_stub")
  }
  if flags.has_suppressed_attrs {
    violations.push("forbidden_compiler_attribute")
  }
  if flags.has_shadowed_assertions {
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
    has_init_fn: flags.has_init_fn,
    has_main_fn: flags.has_main_fn,
    has_extern: flags.has_extern,
    has_abort_or_panic_stub: flags.has_abort_or_panic_stub,
    has_suppressed_attrs: flags.has_suppressed_attrs,
    has_shadowed_assertions: flags.has_shadowed_assertions,
    has_stdout_spoof_literal,
    has_double_option_antipattern,
    violations,
  }
}
