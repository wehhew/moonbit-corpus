///|
#derive(Eq, ToJson)
pub(all) struct ModuleConfigReport {
  filename : String
  is_legacy_json : Bool
  name : String
  version : String
  license : String
  repository : String
  preferred_target : String
  supported_targets : String
  deps : Map[String, String]
  has_dangerous_hooks : Bool
  dangerous_reasons : Array[String]
  parse_errors : Array[String]
}

///|
#derive(Eq, ToJson)
pub(all) struct PackageConfigReport {
  filename : String
  is_legacy_json : Bool
  is_main : Bool
  imports : Array[String]
  test_imports : Array[String]
  wbtest_imports : Array[String]
  has_dangerous_hooks : Bool
  dangerous_reasons : Array[String]
  parse_errors : Array[String]
}

///|
fn is_dangerous_key(key : String) -> Bool {
  match key.to_lower() {
    "pre-build"
    | "pre_build"
    | "prebuild"
    | "post-build"
    | "post_build"
    | "postbuild"
    | "postadd"
    | "post-add"
    | "post_add"
    | "build-script"
    | "build_script"
    | "rule"
    | "dev_build"
    | "dev-build"
    | "scripts"
    | "bin-deps"
    | "bin_deps"
    | "native-stub"
    | "native_stub"
    | "cc"
    | "cc-flags"
    | "cc_flags"
    | "cc-link-flags"
    | "cc_link_flags"
    | "compile-flags"
    | "compile_flags"
    | "link-flags"
    | "link_flags"
    | "stub-cc"
    | "stub_cc"
    | "stub-cc-flags"
    | "stub_cc_flags"
    | "stub-cc-link-flags"
    | "stub_cc_link_flags" => true
    _ => false
  }
}

///|
fn is_suspicious_flag_string(s : String) -> Bool {
  let low = s.to_lower()
  low.contains("--moonbit-unstable-prebuild") || low.contains("pre-build")
}

///|
fn scan_link_expr_dangers(
  expr : @moon_config.Expr,
  context_key : String,
  reasons : Array[String],
) -> Unit {
  match expr {
    Map(fields~, ..) | Apply(args=fields, ..) =>
      for f in fields {
        if f.key.to_lower() == "native" {
          reasons.push("dangerous native link target at \{context_key}.\{f.key}")
        }
      }
    _ => ()
  }
}

///|
fn scan_pkgtype_expr_dangers(
  expr : @moon_config.Expr,
  context_key : String,
  reasons : Array[String],
) -> Unit {
  match expr {
    Map(fields~, ..) | Apply(args=fields, ..) =>
      for f in fields {
        if f.key.to_lower() == "kind" &&
          f.value is String(str~, ..) &&
          str.to_lower() == "foreign_library" {
          reasons.push("dangerous pkgtype foreign_library at \{context_key}")
        }
      }
    _ => ()
  }
}

///|
fn scan_expr_dangers(
  expr : @moon_config.Expr,
  context_key : String,
  reasons : Array[String],
) -> Unit {
  match expr {
    String(str~, ..) =>
      if is_suspicious_flag_string(str) {
        reasons.push("suspicious flag in \{context_key}: \{str}")
      }
    Array(items~, ..) =>
      for item in items {
        scan_expr_dangers(item, context_key, reasons)
      }
    Map(fields~, ..) =>
      for f in fields {
        if is_dangerous_key(f.key) {
          reasons.push("dangerous hook key '\{f.key}' inside \{context_key}")
        }
        let fk = f.key.to_lower()
        if fk == "link" {
          scan_link_expr_dangers(f.value, "\{context_key}.\{f.key}", reasons)
        } else if fk == "pkgtype" {
          scan_pkgtype_expr_dangers(f.value, "\{context_key}.\{f.key}", reasons)
        }
        scan_expr_dangers(f.value, "\{context_key}.\{f.key}", reasons)
      }
    Apply(name~, args~, ..) => {
      if is_dangerous_key(name) {
        reasons.push("dangerous directive '\{name}'")
      }
      let nl = name.to_lower()
      if nl == "pkgtype" {
        scan_pkgtype_expr_dangers(expr, name, reasons)
      } else if nl == "link" {
        scan_link_expr_dangers(expr, name, reasons)
      }
      for f in args {
        if is_dangerous_key(f.key) {
          reasons.push("dangerous argument '\{f.key}' in \{name}")
        }
        let fk = f.key.to_lower()
        if fk == "link" {
          scan_link_expr_dangers(f.value, "\{name}.\{f.key}", reasons)
        } else if fk == "pkgtype" {
          scan_pkgtype_expr_dangers(f.value, "\{name}.\{f.key}", reasons)
        }
        scan_expr_dangers(f.value, "\{name}.\{f.key}", reasons)
      }
    }
    _ => ()
  }
}

///|
fn scan_json_dangers(
  j : Json,
  context_key : String,
  reasons : Array[String],
) -> Unit {
  match j {
    String(s) =>
      if is_suspicious_flag_string(s) {
        reasons.push("suspicious prebuild flag in \{context_key}: \{s}")
      }
    Array(items) =>
      for item in items {
        scan_json_dangers(item, context_key, reasons)
      }
    Object(obj) =>
      for k, v in obj {
        if is_dangerous_key(k) {
          reasons.push("dangerous JSON hook key '\{k}' at \{context_key}")
        }
        let kl = k.to_lower()
        if kl == "link" && v is Object(link_obj) {
          for lk, _ in link_obj {
            if lk.to_lower() == "native" {
              reasons.push(
                "dangerous JSON native link target at \{context_key}.\{k}.\{lk}",
              )
            }
          }
        } else if kl == "pkgtype" && v is Object(pt_obj) {
          if pt_obj.get("kind") is Some(String(ks)) &&
            ks.to_lower() == "foreign_library" {
            reasons.push(
              "dangerous JSON pkgtype foreign_library at \{context_key}.\{k}",
            )
          }
        }
        scan_json_dangers(v, "\{context_key}.\{k}", reasons)
      }
    _ => ()
  }
}

///|
fn strip_jsonc_comments_and_trailing_commas(raw : String) -> String {
  let chars = raw.to_array()
  let n = chars.length()
  let no_comments : Array[Char] = []
  let mut i = 0
  let mut in_str = false
  let mut escaped = false
  while i < n {
    let ch = chars[i]
    if in_str {
      no_comments.push(ch)
      if escaped {
        escaped = false
      } else if ch == '\\' {
        escaped = true
      } else if ch == '"' {
        in_str = false
      }
      i += 1
      continue
    }
    if ch == '"' {
      in_str = true
      no_comments.push(ch)
      i += 1
      continue
    }
    if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
      i += 2
      while i < n && chars[i] != '\n' {
        i += 1
      }
      continue
    }
    if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
      i += 2
      while i + 1 < n && !(chars[i] == '*' && chars[i + 1] == '/') {
        if chars[i] == '\n' {
          no_comments.push('\n')
        }
        i += 1
      }
      if i + 1 < n {
        i += 2
      } else {
        i = n
      }
      continue
    }
    no_comments.push(ch)
    i += 1
  }

  let sb = StringBuilder(capacity=no_comments.length())
  let m = no_comments.length()
  let mut j = 0
  in_str = false
  escaped = false
  while j < m {
    let ch = no_comments[j]
    if in_str {
      sb.write_char(ch)
      if escaped {
        escaped = false
      } else if ch == '\\' {
        escaped = true
      } else if ch == '"' {
        in_str = false
      }
      j += 1
      continue
    }
    if ch == '"' {
      in_str = true
      sb.write_char(ch)
      j += 1
      continue
    }
    if ch == ',' {
      let mut k = j + 1
      while k < m &&
        (
          no_comments[k] == ' ' ||
          no_comments[k] == '\t' ||
          no_comments[k] == '\r' ||
          no_comments[k] == '\n'
        ) {
        k += 1
      }
      if k < m && (no_comments[k] == '}' || no_comments[k] == ']') {
        j += 1
        continue
      }
    }
    sb.write_char(ch)
    j += 1
  }
  sb.to_string()
}

///|
fn is_ident_start_char(ch : Char) -> Bool {
  (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '_'
}

///|
fn is_ident_cont_char(ch : Char) -> Bool {
  is_ident_start_char(ch) || (ch >= '0' && ch <= '9') || ch == '-'
}

///|
fn scan_raw_dsl_dangers(content : String, reasons : Array[String]) -> Unit {
  let chars = content.to_array()
  let n = chars.length()
  let mut i = 0
  while i < n {
    let ch = chars[i]
    if ch == '/' && i + 1 < n && chars[i + 1] == '/' {
      i += 2
      while i < n && chars[i] != '\n' {
        i += 1
      }
      continue
    }
    if ch == '/' && i + 1 < n && chars[i + 1] == '*' {
      i += 2
      while i + 1 < n && !(chars[i] == '*' && chars[i + 1] == '/') {
        i += 1
      }
      i = if i + 1 < n { i + 2 } else { n }
      continue
    }
    if ch == '"' {
      let sb = StringBuilder()
      i += 1
      let mut escaped = false
      while i < n {
        let cj = chars[i]
        if escaped {
          sb.write_char(cj)
          escaped = false
        } else if cj == '\\' {
          escaped = true
        } else if cj == '"' {
          i += 1
          break
        } else {
          sb.write_char(cj)
        }
        i += 1
      }
      let s = sb.to_string()
      if is_suspicious_flag_string(s) {
        reasons.push("suspicious flag in unparsed DSL string: \{s}")
      }
      let mut k = i
      while k < n &&
        (chars[k] == ' ' || chars[k] == '\t' || chars[k] == '\r' || chars[k] == '\n') {
        k += 1
      }
      if k < n && (chars[k] == ':' || chars[k] == '=') && is_dangerous_key(s) {
        reasons.push("dangerous raw key '\{s}' in unparsed DSL")
      }
      continue
    }
    if is_ident_start_char(ch) {
      let sb = StringBuilder()
      while i < n && is_ident_cont_char(chars[i]) {
        sb.write_char(chars[i])
        i += 1
      }
      let ident = sb.to_string()
      let mut k = i
      while k < n &&
        (chars[k] == ' ' || chars[k] == '\t' || chars[k] == '\r' || chars[k] == '\n') {
        k += 1
      }
      if k < n &&
        (chars[k] == ':' || chars[k] == '=' || chars[k] == '(') &&
        is_dangerous_key(ident) {
        reasons.push("dangerous raw directive '\{ident}' in unparsed DSL")
      }
      continue
    }
    i += 1
  }
}

///|
fn parse_json_lenient(content : String) -> Json raise @json.ParseError {
  @json.parse(content) catch {
    _ => @json.parse(strip_jsonc_comments_and_trailing_commas(content))
  }
}

///|
fn expr_as_string(expr : @moon_config.Expr) -> String? {
  match expr {
    String(str~, ..) => Some(str)
    _ => None
  }
}

///|
fn expr_as_string_array(expr : @moon_config.Expr) -> Array[String]? {
  match expr {
    Array(items~, ..) => {
      let out : Array[String] = []
      for item in items {
        match item {
          String(str~, ..) => out.push(str)
          _ => return None
        }
      }
      Some(out)
    }
    _ => None
  }
}

///|
fn parse_mod_dep_spec(spec : String) -> (String, String) {
  match spec.rev_find("@") {
    Some(idx) =>
      if idx > 0 {
        (spec[:idx].to_owned(), spec[idx + 1:].to_owned())
      } else {
        (spec, "*")
      }
    None => (spec, "*")
  }
}

///|
pub fn inspect_module_config(
  filename~ : String,
  content~ : String,
) -> ModuleConfigReport {
  let is_json = filename.has_suffix(".json")
  let deps : Map[String, String] = Map([])
  let reasons : Array[String] = []
  let errors : Array[String] = []
  let mut name = ""
  let mut version = ""
  let mut license = ""
  let mut repository = ""
  let mut preferred_target = ""
  let mut supported_targets = ""

  if is_json {
    let parsed : Result[Json, @json.ParseError] = Ok(parse_json_lenient(content)) catch {
      err => Err(err)
    }
    match parsed {
      Err(err) => {
        errors.push(err.to_string())
        if is_suspicious_flag_string(content) {
          reasons.push("suspicious prebuild flag in malformed JSON")
        }
      }
      Ok(jval) =>
        match jval {
          Object(obj) => {
            scan_json_dangers(jval, "root", reasons)
            match obj.get("name") {
              Some(String(s)) => name = s
              _ => ()
            }
            match obj.get("version") {
              Some(String(s)) => version = s
              _ => ()
            }
            match obj.get("license") {
              Some(String(s)) => license = s
              _ => ()
            }
            match obj.get("repository") {
              Some(String(s)) => repository = s
              _ => ()
            }
            match obj.get("preferred-target") {
              Some(String(s)) => preferred_target = s
              _ => ()
            }
            match obj.get("supported-targets") {
              Some(String(s)) => supported_targets = s
              Some(Array(items)) => {
                let parts : Array[String] = []
                for item in items {
                  if item is String(s) {
                    parts.push(s)
                  }
                }
                if !parts.is_empty() {
                  supported_targets = parts.join(",")
                }
              }
              _ => ()
            }
            match obj.get("deps") {
              Some(Object(dep_map)) =>
                for k, v in dep_map {
                  match v {
                    String(ver) => deps[k] = ver
                    Object(dep_obj) =>
                      match dep_obj.get("version") {
                        Some(String(ver)) => deps[k] = ver
                        _ => deps[k] = "*"
                      }
                    _ => deps[k] = "*"
                  }
                }
              _ => ()
            }
          }
          _ => errors.push("moon.mod.json root must be a JSON object")
        }
    }
  } else {
    let res = @moon_config.parse_moon_mod(name=filename, validate=false, content)
    for e in res.diagnostics.errors {
      errors.push(e.msg)
    }
    let mut has_valid_supported_targets_array = false
    let stmts = res.ast.0
    for stmt in stmts {
      match stmt {
        Import(items~, ..) =>
          for item in items {
            let (pkg_name, pkg_ver) = parse_mod_dep_spec(item.path)
            deps[pkg_name] = pkg_ver
          }
        Assign(field) => {
          if is_dangerous_key(field.key) {
            reasons.push("dangerous top-level key '\{field.key}'")
          }
          let fk = field.key.to_lower()
          if fk == "link" {
            scan_link_expr_dangers(field.value, field.key, reasons)
          } else if fk == "pkgtype" {
            scan_pkgtype_expr_dangers(field.value, field.key, reasons)
          }
          scan_expr_dangers(field.value, field.key, reasons)
          match field.key {
            "name" => if expr_as_string(field.value) is Some(s) { name = s }
            "version" =>
              if expr_as_string(field.value) is Some(s) {
                version = s
              }
            "license" =>
              if expr_as_string(field.value) is Some(s) {
                license = s
              }
            "repository" =>
              if expr_as_string(field.value) is Some(s) {
                repository = s
              }
            "preferred-target" | "preferred_target" =>
              if expr_as_string(field.value) is Some(s) {
                preferred_target = s
              }
            "supported-targets" | "supported_targets" =>
              match expr_as_string(field.value) {
                Some(s) => supported_targets = s
                None =>
                  if expr_as_string_array(field.value) is Some(arr) {
                    supported_targets = arr.join(",")
                    has_valid_supported_targets_array = true
                  }
              }
            "deps" =>
              if field.value is Map(fields~, ..) {
                for df in fields {
                  match expr_as_string(df.value) {
                    Some(v) => deps[df.key] = v
                    None => deps[df.key] = "*"
                  }
                }
              }
            _ => ()
          }
        }
        Expr(e) => scan_expr_dangers(e, "expr", reasons)
      }
    }
    let val_diag = @moon_config.validate_moon_mod(res.ast)
    for e in val_diag.errors {
      if has_valid_supported_targets_array &&
        e.msg == "Invalid configuration `supported_targets` in moon.mod file." {
        continue
      }
      errors.push(e.msg)
    }
    if !res.diagnostics.errors.is_empty() {
      scan_raw_dsl_dangers(content, reasons)
    }
  }

  {
    filename,
    is_legacy_json: is_json,
    name,
    version,
    license,
    repository,
    preferred_target,
    supported_targets,
    deps,
    has_dangerous_hooks: !reasons.is_empty(),
    dangerous_reasons: reasons,
    parse_errors: errors,
  }
}

///|
fn extract_json_import_list(v : Json, out : Array[String]) -> Unit {
  match v {
    Array(arr) =>
      for item in arr {
        match item {
          String(s) => out.push(s)
          Object(o) => if o.get("path") is Some(String(p)) { out.push(p) }
          _ => ()
        }
      }
    _ => ()
  }
}

///|
pub fn inspect_package_config(
  filename~ : String,
  content~ : String,
) -> PackageConfigReport {
  let is_json = filename.has_suffix(".json")
  let imports : Array[String] = []
  let test_imports : Array[String] = []
  let wbtest_imports : Array[String] = []
  let reasons : Array[String] = []
  let errors : Array[String] = []
  let mut is_main = false

  if is_json {
    let parsed : Result[Json, @json.ParseError] = Ok(parse_json_lenient(content)) catch {
      err => Err(err)
    }
    match parsed {
      Err(err) => {
        errors.push(err.to_string())
        if is_suspicious_flag_string(content) {
          reasons.push("suspicious prebuild flag in malformed JSON")
        }
      }
      Ok(jval) =>
        match jval {
          Object(obj) => {
            scan_json_dangers(jval, "root", reasons)
            match obj.get("is-main") {
              Some(True) => is_main = true
              _ => ()
            }
            if obj.get("import") is Some(v) {
              extract_json_import_list(v, imports)
            }
            if obj.get("test-import") is Some(v) {
              extract_json_import_list(v, test_imports)
            }
            if obj.get("wbtest-import") is Some(v) {
              extract_json_import_list(v, wbtest_imports)
            }
          }
          _ => errors.push("moon.pkg.json root must be a JSON object")
        }
    }
  } else {
    let res = @moon_config.parse_moon_pkg(name=filename, validate=true, content)
    for e in res.diagnostics.errors {
      errors.push(e.msg)
    }
    let stmts = res.ast.0
    for stmt in stmts {
      match stmt {
        Import(items~, kind~, ..) =>
          for item in items {
            match kind {
              Normal => imports.push(item.path)
              Test => test_imports.push(item.path)
              Wbtest => wbtest_imports.push(item.path)
            }
          }
        Assign(field) => {
          if is_dangerous_key(field.key) {
            reasons.push("dangerous package key '\{field.key}'")
          }
          let fk = field.key.to_lower()
          if fk == "link" {
            scan_link_expr_dangers(field.value, field.key, reasons)
          } else if fk == "pkgtype" {
            scan_pkgtype_expr_dangers(field.value, field.key, reasons)
          }
          scan_expr_dangers(field.value, field.key, reasons)
          if (field.key == "is-main" || field.key == "is_main") &&
            field.value is Bool(value=true, ..) {
            is_main = true
          }
        }
        Expr(e) => {
          scan_expr_dangers(e, "expr", reasons)
          if e is Apply(name="pkgtype", args~, ..) {
            for f in args {
              if f.key == "kind" && f.value is String(str="executable", ..) {
                is_main = true
              }
            }
          } else if e is Apply(name="options", args~, ..) {
            for f in args {
              if (f.key == "is-main" || f.key == "is_main") &&
                f.value is Bool(value=true, ..) {
                is_main = true
              }
            }
          }
        }
      }
    }
    if !res.diagnostics.errors.is_empty() {
      scan_raw_dsl_dangers(content, reasons)
    }
  }

  {
    filename,
    is_legacy_json: is_json,
    is_main,
    imports,
    test_imports,
    wbtest_imports,
    has_dangerous_hooks: !reasons.is_empty(),
    dangerous_reasons: reasons,
    parse_errors: errors,
  }
}
