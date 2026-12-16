//! Polyglot Variable Explorer probes and output parsers for Python, R, Julia, and Rust (`evcxr`).

use okure_core::error::{OkureError, OkureResult};
use okure_core::kernel::{KernelLanguage, VariableInfo};
use serde::Deserialize;

use crate::ansi::strip_ansi;

/// Sentinel marking the start of a serialized Variable Explorer JSON payload in kernel output.
pub const PROBE_START_MARKER: &str = "__OKURE_VARS_START__";

/// Sentinel marking the end of a serialized Variable Explorer JSON payload in kernel output.
pub const PROBE_END_MARKER: &str = "__OKURE_VARS_END__";

/// Self-contained Python Variable Explorer introspection probe (stdlib-only).
pub const PYTHON_VARIABLE_PROBE: &str = r#"import json as _ok_json, sys as _ok_sys, types as _ok_types
def _ok_collect():
    _skip = {"In", "Out", "get_ipython", "exit", "quit", "open"}
    _items = []
    for _k, _v in list(globals().items()):
        if _k.startswith("_") or _k in _skip:
            continue
        if isinstance(_v, (_ok_types.ModuleType, _ok_types.FunctionType, _ok_types.BuiltinFunctionType, type)):
            continue
        _tname = type(_v).__name__
        _shape = None
        if hasattr(_v, "shape"):
            try:
                _s = _v.shape
                if isinstance(_s, (tuple, list)):
                    _shape = "(" + ", ".join(str(_d) for _d in _s) + ")"
                else:
                    _shape = str(_s)
            except Exception:
                _shape = None
        elif isinstance(_v, (list, tuple, dict, set, frozenset, str, bytes, bytearray)):
            try:
                _shape = f"len={len(_v)}"
            except Exception:
                _shape = None
        _size = None
        try:
            if hasattr(_v, "nbytes"):
                _size = int(_v.nbytes)
            elif hasattr(_v, "element_size") and hasattr(_v, "nelement"):
                _size = int(_v.element_size() * _v.nelement())
            elif hasattr(_v, "memory_usage"):
                _mu = _v.memory_usage(deep=True)
                _size = int(_mu.sum() if hasattr(_mu, "sum") else _mu)
            else:
                _size = int(_ok_sys.getsizeof(_v))
        except Exception:
            _size = None
        try:
            _prev = " ".join(repr(_v).split())
            if len(_prev) > 120:
                _prev = _prev[:117] + "..."
        except Exception:
            _prev = f"<{_tname}>"
        _items.append({"name": _k, "type_name": _tname, "shape": _shape, "preview": _prev, "size_bytes": _size})
    _items.sort(key=lambda _x: _x["name"])
    print("__OKURE_VARS_START__" + _ok_json.dumps(_items) + "__OKURE_VARS_END__")
_ok_collect()
del _ok_collect, _ok_json, _ok_sys, _ok_types"#;

/// Self-contained R Variable Explorer introspection probe (base R only, zero external packages).
pub const R_VARIABLE_PROBE: &str = r#"local({
  esc <- function(s) {
    s <- gsub("\\\\", "\\\\\\\\", s)
    s <- gsub("\"", "\\\\\"", s)
    s <- gsub("[\r\n\t]+", " ", s)
    s
  }
  nms <- ls(envir = .GlobalEnv, all.names = FALSE)
  entries <- character(0)
  for (nm in sort(nms)) {
    v <- get(nm, envir = .GlobalEnv)
    if (is.function(v)) next
    tname <- paste(class(v), collapse = ", ")
    d <- dim(v)
    shape <- if (!is.null(d)) {
      paste0("\"(", paste(d, collapse = ", "), ")\"")
    } else if (is.atomic(v) || is.list(v)) {
      paste0("\"len=", length(v), "\"")
    } else {
      "null"
    }
    prev_raw <- tryCatch(paste(capture.output(str(v, vec.len = 4, give.attr = FALSE))[1], collapse = " "), error = function(e) paste0("<", tname, ">"))
    if (nchar(prev_raw) > 120) prev_raw <- paste0(substr(prev_raw, 1, 117), "...")
    sz <- tryCatch(as.numeric(utils::object.size(v)), error = function(e) NA_real_)
    sz_json <- if (is.na(sz)) "null" else sprintf("%.0f", sz)
    entries <- c(entries, paste0(
      "{\"name\":\"", esc(nm),
      "\",\"type_name\":\"", esc(tname),
      "\",\"shape\":", shape,
      ",\"preview\":\"", esc(prev_raw),
      "\",\"size_bytes\":", sz_json, "}"
    ))
  }
  cat("__OKURE_VARS_START__[", paste(entries, collapse = ","), "]__OKURE_VARS_END__\n", sep = "")
})"#;

/// Self-contained Julia Variable Explorer introspection probe (Base only, zero external packages).
pub const JULIA_VARIABLE_PROBE: &str = r##"let
    _esc(s::AbstractString) = replace(replace(replace(String(s), "\\" => "\\\\"), "\"" => "\\\""), r"[\r\n\t]+" => " ")
    _skip = Set([:Main, :Base, :Core, :InteractiveUtils, :ans, :eval, :include])
    _entries = String[]
    for _sym in sort(names(Main; all=false))
        if _sym in _skip || startswith(String(_sym), "#") || startswith(String(_sym), "_")
            continue
        end
        if !isdefined(Main, _sym)
            continue
        end
        _v = getfield(Main, _sym)
        if _v isa Module || _v isa Function || _v isa Type
            continue
        end
        _tname = string(typeof(_v))
        _shape = if _v isa AbstractArray
            "\"$(size(_v))\""
        elseif hasmethod(size, Tuple{typeof(_v)})
            try "\"$(size(_v))\"" catch; "null" end
        elseif hasmethod(length, Tuple{typeof(_v)})
            try "\"len=$(length(_v))\"" catch; "null" end
        else
            "null"
        end
        _prev = try
            _r = repr(_v)
            length(_r) > 120 ? _r[1:prevind(_r, 118)] * "..." : _r
        catch
            "<$_tname>"
        end
        _sz = try
            string(Base.summarysize(_v))
        catch
            "null"
        end
        push!(_entries, "{\"name\":\"$(_esc(String(_sym)))\",\"type_name\":\"$(_esc(_tname))\",\"shape\":$(_shape),\"preview\":\"$(_esc(_prev))\",\"size_bytes\":$(_sz)}")
    end
    println("__OKURE_VARS_START__[" * join(_entries, ",") * "]__OKURE_VARS_END__")
end"##;

/// Variable Explorer introspection command for `evcxr_jupyter` Rust kernels.
pub const RUST_EVCXR_VARIABLE_PROBE: &str = ":vars";

/// Returns the Variable Explorer probe snippet for a given [`KernelLanguage`].
pub fn probe_code_for_language(language: KernelLanguage) -> Option<&'static str> {
    match language {
        KernelLanguage::Python => Some(PYTHON_VARIABLE_PROBE),
        KernelLanguage::R => Some(R_VARIABLE_PROBE),
        KernelLanguage::Julia => Some(JULIA_VARIABLE_PROBE),
        KernelLanguage::Rust => Some(RUST_EVCXR_VARIABLE_PROBE),
        KernelLanguage::Unknown => None,
    }
}

/// Parses Variable Explorer probe output for the given [`KernelLanguage`].
pub fn parse_variables_for_language(
    language: KernelLanguage,
    output: &str,
) -> OkureResult<Vec<VariableInfo>> {
    match language {
        KernelLanguage::Python => parse_python_variables(output),
        KernelLanguage::R => parse_r_variables(output),
        KernelLanguage::Julia => parse_julia_variables(output),
        KernelLanguage::Rust => parse_rust_variables(output),
        KernelLanguage::Unknown => Ok(Vec::new()),
    }
}

/// Parses Python Variable Explorer probe output into [`VariableInfo`] entries.
pub fn parse_python_variables(output: &str) -> OkureResult<Vec<VariableInfo>> {
    parse_variables_json(output)
}

/// Parses R Variable Explorer probe output into [`VariableInfo`] entries.
pub fn parse_r_variables(output: &str) -> OkureResult<Vec<VariableInfo>> {
    parse_variables_json(output)
}

/// Parses Julia Variable Explorer probe output into [`VariableInfo`] entries.
pub fn parse_julia_variables(output: &str) -> OkureResult<Vec<VariableInfo>> {
    parse_variables_json(output)
}

/// Parses Rust (`evcxr`) Variable Explorer output into [`VariableInfo`] entries.
///
/// Supports:
/// 1. Structured JSON payloads (matching the Python/R/Julia schema),
/// 2. `evcxr` `:vars` HTML tables (`<table>...<tr><td>name</td><td>type</td></tr>...</table>`),
/// 3. `evcxr` `:vars` plain-text lines (`name: Type` or `| name | type |`).
pub fn parse_rust_variables(output: &str) -> OkureResult<Vec<VariableInfo>> {
    let clean = strip_ansi(output);
    let trimmed = clean.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    if trimmed.contains(PROBE_START_MARKER) || trimmed.starts_with('[') || trimmed.starts_with('{')
    {
        return parse_variables_json(trimmed);
    }

    if trimmed.contains("<tr") && trimmed.contains("<td") {
        return Ok(parse_evcxr_html_vars(trimmed));
    }

    Ok(parse_evcxr_plain_vars(trimmed))
}

/// Parses a JSON array (or `{"variables": [...]}` envelope), optionally wrapped in
/// [`PROBE_START_MARKER`] and [`PROBE_END_MARKER`], into [`VariableInfo`] items.
pub fn parse_variables_json(output: &str) -> OkureResult<Vec<VariableInfo>> {
    let clean = strip_ansi(output);
    let json_slice = extract_marked_payload(&clean).unwrap_or_else(|| clean.trim());
    if json_slice.is_empty() {
        return Ok(Vec::new());
    }

    let raw_entries: Vec<RawVariableEntry> = if json_slice.starts_with('[') {
        serde_json::from_str(json_slice).map_err(|e| {
            OkureError::Kernel(format!("failed to parse variable explorer JSON array: {e}"))
        })?
    } else if json_slice.starts_with('{') {
        let envelope: RawVariableEnvelope = serde_json::from_str(json_slice).map_err(|e| {
            OkureError::Kernel(format!(
                "failed to parse variable explorer JSON object: {e}"
            ))
        })?;
        envelope.variables
    } else {
        return Err(OkureError::Kernel(
            "variable explorer output did not contain a JSON payload".to_string(),
        ));
    };

    Ok(raw_entries
        .into_iter()
        .map(RawVariableEntry::into_variable_info)
        .collect())
}

fn extract_marked_payload(text: &str) -> Option<&str> {
    let start = text.find(PROBE_START_MARKER)?;
    let after_start = &text[start + PROBE_START_MARKER.len()..];
    let end = after_start.find(PROBE_END_MARKER)?;
    Some(after_start[..end].trim())
}

#[derive(Debug, Deserialize)]
struct RawVariableEnvelope {
    #[serde(default)]
    variables: Vec<RawVariableEntry>,
}

#[derive(Debug, Deserialize)]
struct RawVariableEntry {
    name: String,
    #[serde(alias = "type")]
    type_name: String,
    #[serde(default)]
    shape: Option<String>,
    #[serde(default)]
    preview: String,
    #[serde(default, alias = "size")]
    size_bytes: Option<serde_json::Value>,
}

impl RawVariableEntry {
    fn into_variable_info(self) -> VariableInfo {
        let size_bytes = self.size_bytes.and_then(|val| match val {
            serde_json::Value::Number(n) => n.as_u64().or_else(|| {
                n.as_f64()
                    .filter(|f| f.is_finite() && *f >= 0.0)
                    .map(|f| f as u64)
            }),
            serde_json::Value::String(s) => s.trim().parse::<u64>().ok(),
            _ => None,
        });

        VariableInfo {
            name: self.name,
            type_name: self.type_name,
            shape: self.shape.filter(|s| !s.is_empty()),
            preview: self.preview,
            size_bytes,
        }
    }
}

fn parse_evcxr_html_vars(html: &str) -> Vec<VariableInfo> {
    let mut vars = Vec::new();
    let lower = html.to_ascii_lowercase();
    let mut cursor = 0;

    while let Some(rel_start) = lower[cursor..].find("<tr") {
        let tr_start = cursor + rel_start;
        let Some(rel_end) = lower[tr_start..].find("</tr>") else {
            break;
        };
        let row_html = &html[tr_start..tr_start + rel_end];
        let cells = extract_html_cells(row_html, "td");
        if cells.len() >= 2 {
            let name = decode_html_entities(cells[0].trim());
            let type_name = decode_html_entities(cells[1].trim());
            let preview = cells
                .get(2)
                .map(|s| decode_html_entities(s.trim()))
                .unwrap_or_default();
            if !name.is_empty() {
                vars.push(VariableInfo {
                    name,
                    type_name,
                    shape: None,
                    preview,
                    size_bytes: None,
                });
            }
        }
        cursor = tr_start + rel_end + 5;
    }

    vars
}

fn extract_html_cells(row_html: &str, tag: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let lower = row_html.to_ascii_lowercase();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let mut cursor = 0;

    while let Some(rel_open) = lower[cursor..].find(&open_pat) {
        let open_pos = cursor + rel_open;
        let Some(rel_gt) = lower[open_pos..].find('>') else {
            break;
        };
        let content_start = open_pos + rel_gt + 1;
        let Some(rel_close) = lower[content_start..].find(&close_pat) else {
            break;
        };
        let raw_inner = &row_html[content_start..content_start + rel_close];
        cells.push(strip_html_tags(raw_inner));
        cursor = content_start + rel_close + close_pat.len();
    }

    cells
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn decode_html_entities(input: &str) -> String {
    input
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

fn parse_evcxr_plain_vars(text: &str) -> Vec<VariableInfo> {
    let mut vars = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty()
            || line.starts_with("---")
            || line.starts_with("===")
            || line.eq_ignore_ascii_case("variable | type")
            || line.eq_ignore_ascii_case("bound variables:")
        {
            continue;
        }

        // Handle pipe-delimited table rows: `| x | i32 | 42 |`
        if line.contains('|') {
            let parts: Vec<&str> = line
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() >= 2
                && !parts[0].eq_ignore_ascii_case("variable")
                && !parts[0].chars().all(|c| c == '-')
            {
                vars.push(VariableInfo {
                    name: parts[0].to_string(),
                    type_name: parts[1].to_string(),
                    shape: None,
                    preview: parts.get(2).copied().unwrap_or_default().to_string(),
                    size_bytes: None,
                });
            }
            continue;
        }

        // Handle `name: Type` or `name: Type = preview`
        if let Some((name_part, rest)) = line.split_once(':') {
            let name = name_part.trim();
            if name.is_empty() || name.contains(' ') {
                continue;
            }
            let (type_name, preview) = match rest.split_once('=') {
                Some((ty, val)) => (ty.trim().to_string(), val.trim().to_string()),
                None => (rest.trim().to_string(), String::new()),
            };
            if !type_name.is_empty() {
                vars.push(VariableInfo {
                    name: name.to_string(),
                    type_name,
                    shape: None,
                    preview,
                    size_bytes: None,
                });
            }
        }
    }
    vars
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probes_exist_for_all_four_languages() {
        assert!(probe_code_for_language(KernelLanguage::Python).is_some());
        assert!(probe_code_for_language(KernelLanguage::R).is_some());
        assert!(probe_code_for_language(KernelLanguage::Julia).is_some());
        assert_eq!(probe_code_for_language(KernelLanguage::Rust), Some(":vars"));
        assert!(probe_code_for_language(KernelLanguage::Unknown).is_none());
    }

    #[test]
    fn parses_python_probe_output_with_markers_and_noise() {
        let output = r#"warning: something
__OKURE_VARS_START__[{"name":"df","type_name":"DataFrame","shape":"(1000, 12)","preview":"col_a col_b ...","size_bytes":96000},{"name":"lr","type_name":"float","shape":null,"preview":"0.001","size_bytes":24}]__OKURE_VARS_END__
trailing"#;
        let vars = parse_python_variables(output).unwrap();
        assert_eq!(vars.len(), 2);
        assert_eq!(vars[0].name, "df");
        assert_eq!(vars[0].type_name, "DataFrame");
        assert_eq!(vars[0].shape.as_deref(), Some("(1000, 12)"));
        assert_eq!(vars[0].size_bytes, Some(96_000));
        assert_eq!(vars[1].name, "lr");
        assert_eq!(vars[1].shape, None);
    }

    #[test]
    fn parses_r_probe_output() {
        let output = "__OKURE_VARS_START__[{\"name\":\"mtcars_sub\",\"type_name\":\"data.frame\",\"shape\":\"(32, 11)\",\"preview\":\"'data.frame': 32 obs. of 11 variables\",\"size_bytes\":7208}]__OKURE_VARS_END__";
        let vars = parse_r_variables(output).unwrap();
        assert_eq!(vars.len(), 1);
        assert_eq!(vars[0].name, "mtcars_sub");
        assert_eq!(vars[0].type_name, "data.frame");
        assert_eq!(vars[0].shape.as_deref(), Some("(32, 11)"));
        assert_eq!(vars[0].size_bytes, Some(7208));
    }

    #[test]
    fn parses_julia_probe_output() {
        let output = "__OKURE_VARS_START__[{\"name\":\"W\",\"type_name\":\"Matrix{Float32}\",\"shape\":\"(64, 128)\",\"preview\":\"Float32[0.1 0.2; ...]\",\"size_bytes\":32808}]__OKURE_VARS_END__";
        let vars = parse_julia_variables(output).unwrap();
        assert_eq!(vars.len(), 1);
        assert_eq!(vars[0].name, "W");
        assert_eq!(vars[0].type_name, "Matrix{Float32}");
        assert_eq!(vars[0].shape.as_deref(), Some("(64, 128)"));
        assert_eq!(vars[0].size_bytes, Some(32_808));
    }

    #[test]
    fn parses_rust_evcxr_html_table() {
        let html = "<table><tr><th>Variable</th><th>Type</th></tr><tr><td>weights</td><td>Vec&lt;f32&gt;</td></tr><tr><td>epochs</td><td>usize</td></tr></table>";
        let vars = parse_rust_variables(html).unwrap();
        assert_eq!(vars.len(), 2);
        assert_eq!(vars[0].name, "weights");
        assert_eq!(vars[0].type_name, "Vec<f32>");
        assert_eq!(vars[1].name, "epochs");
        assert_eq!(vars[1].type_name, "usize");
    }

    #[test]
    fn parses_rust_evcxr_plain_text_and_json() {
        let plain = "weights: Vec<f32> = [0.1, 0.2]\nepochs: usize\n";
        let vars = parse_rust_variables(plain).unwrap();
        assert_eq!(vars.len(), 2);
        assert_eq!(vars[0].name, "weights");
        assert_eq!(vars[0].type_name, "Vec<f32>");
        assert_eq!(vars[0].preview, "[0.1, 0.2]");
        assert_eq!(vars[1].name, "epochs");
        assert_eq!(vars[1].type_name, "usize");

        let json_out = r#"[{"name":"x","type":"i64","preview":"42","size":8}]"#;
        let json_vars = parse_rust_variables(json_out).unwrap();
        assert_eq!(json_vars.len(), 1);
        assert_eq!(json_vars[0].type_name, "i64");
        assert_eq!(json_vars[0].size_bytes, Some(8));
    }
}
