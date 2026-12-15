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
  let k = key.to_lower()
  k == "pre-build" ||
  k == "pre_build" ||
  k == "prebuild" ||
  k == "postadd" ||
  k == "post-add"
}

///|
fn scan_expr_dangers(
  expr : @moon_config.Expr,
  context_key : String,
  reasons : Array[String],
) -> Unit {
  match expr {
    String(str~, ..) =>
      if str.contains("--moonbit-unstable-prebuild") ||
        str.contains("pre-build") {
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
        scan_expr_dangers(f.value, "\{context_key}.\{f.key}", reasons)
      }
    Apply(name~, args~, ..) => {
      if is_dangerous_key(name) {
        reasons.push("dangerous directive '\{name}'")
      }
      for f in args {
        if is_dangerous_key(f.key) {
          reasons.push("dangerous argument '\{f.key}' in \{name}")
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
      if s.contains("--moonbit-unstable-prebuild") {
        reasons.push("unstable prebuild flag in \{context_key}: \{s}")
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
        scan_json_dangers(v, "\{context_key}.\{k}", reasons)
      }
    _ => ()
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
    let parsed : Result[Json, @json.ParseError] = Ok(@json.parse(content)) catch {
      err => Err(err)
    }
    match parsed {
      Err(err) => errors.push(err.to_string())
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
    let parsed : Result[Json, @json.ParseError] = Ok(@json.parse(content)) catch {
      err => Err(err)
    }
    match parsed {
      Err(err) => errors.push(err.to_string())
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
