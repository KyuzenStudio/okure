use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::error::{OkureError, OkureResult};
use crate::kernel::KernelLanguage;

/// Supported percent-script file languages for `# %%` / `// %%` cell parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScriptLanguage {
    Python,
    R,
    Julia,
    Rust,
}

impl ScriptLanguage {
    /// Detects a percent-script language from a file extension (without leading dot).
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_ascii_lowercase().as_str() {
            "py" => Some(Self::Python),
            "r" => Some(Self::R),
            "jl" => Some(Self::Julia),
            "rs" => Some(Self::Rust),
            _ => None,
        }
    }

    /// Comment prefix used for `# %%` / `// %%` markers.
    pub fn comment_prefix(self) -> &'static str {
        match self {
            Self::Python | Self::R | Self::Julia => "#",
            Self::Rust => "//",
        }
    }

    /// Maps script language to its default Jupyter kernel language.
    pub fn kernel_language(self) -> KernelLanguage {
        match self {
            Self::Python => KernelLanguage::Python,
            Self::R => KernelLanguage::R,
            Self::Julia => KernelLanguage::Julia,
            Self::Rust => KernelLanguage::Rust,
        }
    }

    /// Default Jupyter kernelspec name and display name.
    pub fn default_kernelspec(self) -> KernelSpecMeta {
        match self {
            Self::Python => KernelSpecMeta {
                name: "python3".to_string(),
                display_name: "Python 3 (ipykernel)".to_string(),
                language: "python".to_string(),
            },
            Self::R => KernelSpecMeta {
                name: "ir".to_string(),
                display_name: "R (IRkernel)".to_string(),
                language: "R".to_string(),
            },
            Self::Julia => KernelSpecMeta {
                name: "julia".to_string(),
                display_name: "Julia (IJulia)".to_string(),
                language: "julia".to_string(),
            },
            Self::Rust => KernelSpecMeta {
                name: "rust".to_string(),
                display_name: "Rust (evcxr)".to_string(),
                language: "rust".to_string(),
            },
        }
    }
}

/// Kind of cell in a notebook document.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CellKind {
    Code,
    Markdown,
    Raw,
}

/// Structured cell output aligned with nbformat v4.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "output_type", rename_all = "snake_case")]
pub enum CellOutput {
    Stream {
        name: String,
        #[serde(
            serialize_with = "serialize_multiline_string",
            deserialize_with = "deserialize_multiline_string"
        )]
        text: String,
    },
    DisplayData {
        #[serde(
            serialize_with = "serialize_mime_bundle",
            deserialize_with = "deserialize_mime_bundle"
        )]
        data: Map<String, Value>,
        #[serde(default)]
        metadata: Map<String, Value>,
    },
    ExecuteResult {
        execution_count: Option<u32>,
        #[serde(
            serialize_with = "serialize_mime_bundle",
            deserialize_with = "deserialize_mime_bundle"
        )]
        data: Map<String, Value>,
        #[serde(default)]
        metadata: Map<String, Value>,
    },
    Error {
        ename: String,
        evalue: String,
        #[serde(default)]
        traceback: Vec<String>,
    },
}

/// Single cell within a [`NotebookDoc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    pub id: String,
    pub kind: CellKind,
    pub source: String,
    pub execution_count: Option<u32>,
    pub outputs: Vec<CellOutput>,
    pub metadata: Map<String, Value>,
}

impl Cell {
    /// Creates a new code cell with a unique id.
    pub fn code(source: impl Into<String>) -> Self {
        Self {
            id: short_cell_id(),
            kind: CellKind::Code,
            source: source.into(),
            execution_count: None,
            outputs: Vec::new(),
            metadata: Map::new(),
        }
    }

    /// Creates a new markdown cell with a unique id.
    pub fn markdown(source: impl Into<String>) -> Self {
        Self {
            id: short_cell_id(),
            kind: CellKind::Markdown,
            source: source.into(),
            execution_count: None,
            outputs: Vec::new(),
            metadata: Map::new(),
        }
    }

    /// Creates a new raw cell with a unique id.
    pub fn raw(source: impl Into<String>) -> Self {
        Self {
            id: short_cell_id(),
            kind: CellKind::Raw,
            source: source.into(),
            execution_count: None,
            outputs: Vec::new(),
            metadata: Map::new(),
        }
    }
}

/// Kernelspec block inside `.ipynb` metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSpecMeta {
    pub display_name: String,
    pub language: String,
    pub name: String,
}

/// Language info block inside `.ipynb` metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguageInfoMeta {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_extension: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mimetype: Option<String>,
}

/// Top-level notebook metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NotebookMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kernelspec: Option<KernelSpecMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language_info: Option<LanguageInfoMeta>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Universal polyglot notebook document supporting `.ipynb` v4 and `# %%` / `// %%` scripts.
#[derive(Debug, Clone, PartialEq)]
pub struct NotebookDoc {
    pub nbformat: u8,
    pub nbformat_minor: u8,
    pub metadata: NotebookMetadata,
    pub cells: Vec<Cell>,
}

impl Default for NotebookDoc {
    fn default() -> Self {
        Self::new_for_language(ScriptLanguage::Python)
    }
}

impl NotebookDoc {
    /// Creates an empty notebook pre-configured for the given language.
    pub fn new_for_language(lang: ScriptLanguage) -> Self {
        let kernelspec = lang.default_kernelspec();
        let (ext, mime) = match lang {
            ScriptLanguage::Python => (".py", "text/x-python"),
            ScriptLanguage::R => (".R", "text/x-rsrc"),
            ScriptLanguage::Julia => (".jl", "text/x-julia"),
            ScriptLanguage::Rust => (".rs", "text/x-rustsrc"),
        };
        Self {
            nbformat: 4,
            nbformat_minor: 5,
            metadata: NotebookMetadata {
                language_info: Some(LanguageInfoMeta {
                    name: kernelspec.language.clone(),
                    file_extension: Some(ext.to_string()),
                    mimetype: Some(mime.to_string()),
                }),
                kernelspec: Some(kernelspec),
                extra: Map::new(),
            },
            cells: Vec::new(),
        }
    }

    /// Appends a cell and returns a mutable reference to `self` for builder chaining.
    pub fn push_cell(&mut self, cell: Cell) -> &mut Self {
        self.cells.push(cell);
        self
    }

    /// Parses an `.ipynb` v4 JSON string into a [`NotebookDoc`].
    pub fn from_ipynb_str(json_str: &str) -> OkureResult<Self> {
        let raw: RawIpynb = serde_json::from_str(json_str)?;
        if raw.nbformat != 4 {
            return Err(OkureError::NotebookFormat(format!(
                "Unsupported nbformat version {} (expected 4)",
                raw.nbformat
            )));
        }

        let cells = raw
            .cells
            .into_iter()
            .map(|c| {
                let kind = match c.cell_type.as_str() {
                    "code" => CellKind::Code,
                    "markdown" => CellKind::Markdown,
                    "raw" => CellKind::Raw,
                    other => {
                        return Err(OkureError::NotebookFormat(format!(
                            "Unknown cell_type `{other}`"
                        )));
                    }
                };
                Ok(Cell {
                    id: c.id.unwrap_or_else(short_cell_id),
                    kind,
                    source: c.source,
                    execution_count: if kind == CellKind::Code {
                        c.execution_count
                    } else {
                        None
                    },
                    outputs: if kind == CellKind::Code {
                        c.outputs.unwrap_or_default()
                    } else {
                        Vec::new()
                    },
                    metadata: c.metadata,
                })
            })
            .collect::<OkureResult<Vec<_>>>()?;

        Ok(Self {
            nbformat: raw.nbformat,
            nbformat_minor: raw.nbformat_minor,
            metadata: raw.metadata,
            cells,
        })
    }

    /// Serializes this document into pretty-printed `.ipynb` v4 JSON.
    pub fn to_ipynb_string(&self) -> OkureResult<String> {
        let raw = RawIpynb {
            nbformat: self.nbformat,
            nbformat_minor: self.nbformat_minor,
            metadata: self.metadata.clone(),
            cells: self
                .cells
                .iter()
                .map(|c| RawIpynbCell {
                    id: Some(c.id.clone()),
                    cell_type: match c.kind {
                        CellKind::Code => "code".to_string(),
                        CellKind::Markdown => "markdown".to_string(),
                        CellKind::Raw => "raw".to_string(),
                    },
                    source: c.source.clone(),
                    metadata: c.metadata.clone(),
                    execution_count: if c.kind == CellKind::Code {
                        c.execution_count
                    } else {
                        None
                    },
                    outputs: if c.kind == CellKind::Code {
                        Some(c.outputs.clone())
                    } else {
                        None
                    },
                })
                .collect(),
        };
        Ok(serde_json::to_string_pretty(&raw)?)
    }

    /// Parses a `# %%` (Python/R/Julia) or `// %%` (Rust) percent-script into a [`NotebookDoc`].
    pub fn from_percent_script(content: &str, lang: ScriptLanguage) -> Self {
        let mut doc = Self::new_for_language(lang);
        let prefix = lang.comment_prefix();

        let mut current_kind: Option<CellKind> = None;
        let mut current_title: Option<String> = None;
        let mut buffer: Vec<String> = Vec::new();

        let flush = |doc: &mut Self,
                     kind: Option<CellKind>,
                     title: Option<String>,
                     buf: &mut Vec<String>| {
            if let Some(cell_kind) = kind {
                let raw_text = buf.join("\n");
                let cleaned = match cell_kind {
                    CellKind::Markdown => strip_comment_lines(&raw_text, prefix),
                    CellKind::Code | CellKind::Raw => raw_text,
                };
                let trimmed = cleaned.trim_end_matches('\n').to_string();
                let mut cell = match cell_kind {
                    CellKind::Code => Cell::code(trimmed),
                    CellKind::Markdown => Cell::markdown(trimmed),
                    CellKind::Raw => Cell::raw(trimmed),
                };
                if let Some(t) = title
                    && !t.is_empty()
                {
                    cell.metadata
                        .insert("okure_title".to_string(), Value::String(t));
                }
                doc.cells.push(cell);
            }
            buf.clear();
        };

        for line in content.lines() {
            if let Some((kind, title)) = parse_percent_header(line, prefix) {
                if current_kind.is_some() {
                    flush(&mut doc, current_kind, current_title.take(), &mut buffer);
                } else if !buffer.is_empty() {
                    // Preserve any preamble code before the first `# %%` marker as a code cell.
                    let preamble = buffer.join("\n");
                    if !preamble.trim().is_empty() {
                        doc.cells.push(Cell::code(preamble.trim_end().to_string()));
                    }
                    buffer.clear();
                }
                current_kind = Some(kind);
                current_title = title;
            } else {
                buffer.push(line.to_string());
            }
        }

        if current_kind.is_some() {
            flush(&mut doc, current_kind, current_title, &mut buffer);
        } else if !content.trim().is_empty() {
            doc.cells.push(Cell::code(content.trim_end().to_string()));
        }

        doc
    }

    /// Serializes this [`NotebookDoc`] into a `# %%` / `// %%` percent-script.
    pub fn to_percent_script(&self, lang: ScriptLanguage) -> String {
        let prefix = lang.comment_prefix();
        let mut sections = Vec::with_capacity(self.cells.len());

        for cell in &self.cells {
            let title = cell
                .metadata
                .get("okure_title")
                .and_then(Value::as_str)
                .unwrap_or("");

            let header = match cell.kind {
                CellKind::Code => {
                    if title.is_empty() {
                        format!("{prefix} %%")
                    } else {
                        format!("{prefix} %% {title}")
                    }
                }
                CellKind::Markdown => {
                    if title.is_empty() {
                        format!("{prefix} %% [markdown]")
                    } else {
                        format!("{prefix} %% [markdown] {title}")
                    }
                }
                CellKind::Raw => {
                    if title.is_empty() {
                        format!("{prefix} %% [raw]")
                    } else {
                        format!("{prefix} %% [raw] {title}")
                    }
                }
            };

            let body = match cell.kind {
                CellKind::Markdown => comment_lines(&cell.source, prefix),
                CellKind::Code | CellKind::Raw => cell.source.clone(),
            };

            if body.is_empty() {
                sections.push(header);
            } else {
                sections.push(format!("{header}\n{body}"));
            }
        }

        if sections.is_empty() {
            String::new()
        } else {
            format!("{}\n", sections.join("\n\n"))
        }
    }
}

fn short_cell_id() -> String {
    let raw = Uuid::new_v4().simple().to_string();
    raw.chars().take(12).collect()
}

fn parse_percent_header(line: &str, prefix: &str) -> Option<(CellKind, Option<String>)> {
    let trimmed = line.trim_start();
    let after_prefix = trimmed.strip_prefix(prefix)?;
    let after_space = after_prefix.trim_start();
    let rest = after_space.strip_prefix("%%")?;
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim();
    if let Some(after_md) = rest.strip_prefix("[markdown]") {
        let title = after_md.trim();
        return Some((
            CellKind::Markdown,
            (!title.is_empty()).then(|| title.to_string()),
        ));
    }
    if let Some(after_raw) = rest.strip_prefix("[raw]") {
        let title = after_raw.trim();
        return Some((
            CellKind::Raw,
            (!title.is_empty()).then(|| title.to_string()),
        ));
    }
    Some((CellKind::Code, (!rest.is_empty()).then(|| rest.to_string())))
}

fn strip_comment_lines(text: &str, prefix: &str) -> String {
    let prefix_with_space = format!("{prefix} ");
    text.lines()
        .map(|line| {
            let trimmed = line.trim_start();
            if let Some(stripped) = trimmed.strip_prefix(&prefix_with_space) {
                stripped
            } else if let Some(stripped) = trimmed.strip_prefix(prefix) {
                stripped
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn comment_lines(text: &str, prefix: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    text.lines()
        .map(|line| {
            if line.is_empty() {
                prefix.to_string()
            } else {
                format!("{prefix} {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, Serialize, Deserialize)]
struct RawIpynb {
    cells: Vec<RawIpynbCell>,
    #[serde(default)]
    metadata: NotebookMetadata,
    nbformat: u8,
    #[serde(default)]
    nbformat_minor: u8,
}

#[derive(Debug, Serialize, Deserialize)]
struct RawIpynbCell {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    cell_type: String,
    #[serde(
        serialize_with = "serialize_multiline_string",
        deserialize_with = "deserialize_multiline_string"
    )]
    source: String,
    #[serde(default)]
    metadata: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    execution_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    outputs: Option<Vec<CellOutput>>,
}

fn split_to_ipynb_lines(s: &str) -> Vec<String> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split_inclusive('\n').map(ToString::to_string).collect()
}

fn serialize_multiline_string<S>(value: &str, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    let lines = split_to_ipynb_lines(value);
    lines.serialize(serializer)
}

fn deserialize_multiline_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum MultiLine {
        Single(String),
        Lines(Vec<String>),
    }

    match MultiLine::deserialize(deserializer)? {
        MultiLine::Single(s) => Ok(s),
        MultiLine::Lines(lines) => Ok(lines.concat()),
    }
}

fn serialize_mime_bundle<S>(bundle: &Map<String, Value>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    let mut normalized = Map::with_capacity(bundle.len());
    for (k, v) in bundle {
        if let Value::String(s) = v {
            if k.starts_with("text/") && s.contains('\n') {
                let arr = split_to_ipynb_lines(s)
                    .into_iter()
                    .map(Value::String)
                    .collect();
                normalized.insert(k.clone(), Value::Array(arr));
            } else {
                normalized.insert(k.clone(), v.clone());
            }
        } else {
            normalized.insert(k.clone(), v.clone());
        }
    }
    normalized.serialize(serializer)
}

fn deserialize_mime_bundle<'de, D>(deserializer: D) -> Result<Map<String, Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let raw = Map::<String, Value>::deserialize(deserializer)?;
    let mut normalized = Map::with_capacity(raw.len());
    for (k, v) in raw {
        if let Value::Array(items) = &v
            && items.iter().all(Value::is_string)
        {
            let joined: String = items.iter().filter_map(Value::as_str).collect();
            normalized.insert(k, Value::String(joined));
        } else {
            normalized.insert(k, v);
        }
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipynb_v4_roundtrip_preserves_cells_and_outputs() {
        let mut doc = NotebookDoc::new_for_language(ScriptLanguage::Python);
        doc.push_cell(Cell::markdown("# Okure Test\nHello `(^v^)`"));

        let mut code = Cell::code("import ochreml\nprint(42)");
        code.execution_count = Some(1);
        code.outputs.push(CellOutput::Stream {
            name: "stdout".to_string(),
            text: "42\n".to_string(),
        });
        let mut mime = Map::new();
        mime.insert("text/plain".to_string(), Value::String("42".to_string()));
        code.outputs.push(CellOutput::ExecuteResult {
            execution_count: Some(1),
            data: mime,
            metadata: Map::new(),
        });
        doc.push_cell(code);

        let serialized = doc.to_ipynb_string().unwrap();
        let parsed = NotebookDoc::from_ipynb_str(&serialized).unwrap();
        assert_eq!(parsed.nbformat, 4);
        assert_eq!(parsed.cells.len(), 2);
        assert_eq!(parsed.cells[0].kind, CellKind::Markdown);
        assert_eq!(parsed.cells[0].source, "# Okure Test\nHello `(^v^)`");
        assert_eq!(parsed.cells[1].source, "import ochreml\nprint(42)");
        assert_eq!(parsed.cells[1].execution_count, Some(1));
        assert_eq!(parsed.cells[1].outputs.len(), 2);
    }

    #[test]
    fn ipynb_accepts_single_string_source_and_rejects_old_nbformat() {
        let single_str_json = r#"{
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                { "cell_type": "code", "source": "x = 1\ny = 2", "metadata": {}, "outputs": [] }
            ]
        }"#;
        let parsed = NotebookDoc::from_ipynb_str(single_str_json).unwrap();
        assert_eq!(parsed.cells[0].source, "x = 1\ny = 2");

        let bad_ver = r#"{ "nbformat": 3, "nbformat_minor": 0, "metadata": {}, "cells": [] }"#;
        assert!(NotebookDoc::from_ipynb_str(bad_ver).is_err());
    }

    #[test]
    fn percent_script_roundtrip_python_r_julia_rust() {
        for lang in [
            ScriptLanguage::Python,
            ScriptLanguage::R,
            ScriptLanguage::Julia,
            ScriptLanguage::Rust,
        ] {
            let mut doc = NotebookDoc::new_for_language(lang);
            let mut md = Cell::markdown("# Title\nLine two");
            md.metadata.insert(
                "okure_title".to_string(),
                Value::String("Intro".to_string()),
            );
            doc.push_cell(md);

            let mut code = Cell::code("x = 10\ny = 20");
            code.metadata.insert(
                "okure_title".to_string(),
                Value::String("Compute".to_string()),
            );
            doc.push_cell(code);

            let script = doc.to_percent_script(lang);
            let reparsed = NotebookDoc::from_percent_script(&script, lang);
            assert_eq!(reparsed.cells.len(), 2, "failed for {lang:?}");
            assert_eq!(reparsed.cells[0].kind, CellKind::Markdown);
            assert_eq!(reparsed.cells[0].source, "# Title\nLine two");
            assert_eq!(reparsed.cells[1].kind, CellKind::Code);
            assert_eq!(reparsed.cells[1].source, "x = 10\ny = 20");
            assert_eq!(
                reparsed.cells[1]
                    .metadata
                    .get("okure_title")
                    .and_then(Value::as_str),
                Some("Compute")
            );
        }
    }
}
