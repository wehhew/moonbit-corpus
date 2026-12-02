///|
fn get_str_field(
  obj : Map[String, Json],
  key : String,
  default_val : String,
) -> String {
  match obj.get(key) {
    Some(String(s)) => s
    _ => default_val
  }
}

///|
fn get_bool_field(
  obj : Map[String, Json],
  key : String,
  default_val : Bool,
) -> Bool {
  match obj.get(key) {
    Some(True) => true
    Some(False) => false
    _ => default_val
  }
}

///|
fn get_int_field(
  obj : Map[String, Json],
  key : String,
  default_val : Int32,
) -> Int32 {
  match obj.get(key) {
    Some(Number(n, ..)) => n.to_int()
    Some(String(s)) => @string.parse_int(s) catch { _ => default_val }
    _ => default_val
  }
}

///|
fn handle_request_line(line : String) -> String {
  let parsed : Result[Json, @json.ParseError] = Ok(@json.parse(line)) catch {
    err => Err(err)
  }
  match parsed {
    Err(err) => {
      let resp : Map[String, Json] = Map([])
      resp["ok"] = Json::boolean(false)
      resp["error"] = Json::string("json_parse_error: \{err}")
      Json::object(resp).stringify()
    }
    Ok(Object(obj)) => {
      let req_id = get_str_field(obj, "id", "")
      let op = get_str_field(obj, "op", "")
      let filename = get_str_field(obj, "filename", "input.mbt")
      let content = get_str_field(obj, "content", "")
      let payload : Json = match op {
        "inspect_mod" =>
          @json.to_json(
            @config_guard.inspect_module_config(filename~, content~),
          )
        "inspect_pkg" =>
          @json.to_json(
            @config_guard.inspect_package_config(filename~, content~),
          )
        "analyze_source" =>
          @json.to_json(@ast_analyzer.analyze_source(filename~, source=content))
        "anticheat" => {
          let allow_abort = get_bool_field(obj, "allow_abort", false)
          @json.to_json(
            @anticheat.scan_candidate(filename~, source=content, allow_abort~),
          )
        }
        "migrate_assertions" =>
          @json.to_json(@mutator.migrate_legacy_assertions(content))
        "mutate_error" => {
          let seed = get_int_field(obj, "seed", 0)
          @json.to_json(@mutator.inject_compile_error(content, seed))
        }
        _ => {
          let err_resp : Map[String, Json] = Map([])
          err_resp["id"] = Json::string(req_id)
          err_resp["ok"] = Json::boolean(false)
          err_resp["error"] = Json::string("unknown_op: \{op}")
          return Json::object(err_resp).stringify()
        }
      }
      let ok_resp : Map[String, Json] = Map([])
      ok_resp["id"] = Json::string(req_id)
      ok_resp["ok"] = Json::boolean(true)
      ok_resp["result"] = payload
      Json::object(ok_resp).stringify()
    }
    Ok(_) => {
      let resp : Map[String, Json] = Map([])
      resp["ok"] = Json::boolean(false)
      resp["error"] = Json::string("request must be a JSON object")
      Json::object(resp).stringify()
    }
  }
}

///|
fn main {
  let cli_args = @env.args()
  if cli_args.length() < 3 {
    println("Usage: mbt_core <input.jsonl> <output.jsonl>")
    let _ : Unit = @env.exit(2)
  }
  let in_path = cli_args[1]
  let out_path = cli_args[2]
  let input_res : Result[String, @fs.IOError] = Ok(
    @fs.read_file_to_string(in_path),
  ) catch {
    err => Err(err)
  }
  let raw = match input_res {
    Ok(s) => s
    Err(@fs.IOError(msg)) => {
      println("Failed to read input JSONL \{in_path}: \{msg}")
      @env.exit(1)
    }
  }
  let out_lines : Array[String] = []
  for sv in raw.split("\n") {
    let trimmed = sv.trim(chars=" \r\t").to_owned()
    if !trimmed.is_empty() {
      out_lines.push(handle_request_line(trimmed))
    }
  }
  let joined = out_lines.join("\n") + "\n"
  let write_res : Result[Unit, @fs.IOError] = Ok(
    @fs.write_string_to_file(out_path, joined),
  ) catch {
    err => Err(err)
  }
  match write_res {
    Ok(_) => ()
    Err(@fs.IOError(msg)) => {
      println("Failed to write output JSONL \{out_path}: \{msg}")
      @env.exit(1)
    }
  }
}
