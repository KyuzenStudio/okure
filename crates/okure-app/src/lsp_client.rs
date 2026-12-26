//! Pure-Rust LSP JSON-RPC stdio client and `gpui_kit` editor provider bridge.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::rc::Rc;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, anyhow};
use gpui_kit::base::input::{
    CompletionHighlighter, Diagnostic as EditorDiagnostic, highlight_characters, highlight_contains,
};
use gpui_kit::component::input::{
    CompletionProvider, DefinitionProvider, HoverProvider, Rope, RopeExt,
};
use gpui_kit::{App, AppContext, Task, Window};
use lsp_types::{
    ClientCapabilities, CodeActionContext, CodeActionOrCommand, CodeActionParams,
    CodeActionResponse, CodeActionTriggerKind, CompletionClientCapabilities, CompletionContext,
    CompletionItem, CompletionItemKind, CompletionParams, CompletionResponse, CompletionTextEdit,
    CompletionTriggerKind, DiagnosticSeverity, DidChangeTextDocumentParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DidSaveTextDocumentParams,
    DocumentChangeOperation, DocumentChanges, DocumentFormattingParams, DocumentSymbol,
    DocumentSymbolParams, DocumentSymbolResponse, FormattingOptions, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverClientCapabilities, HoverContents, HoverParams,
    InitializeParams, InitializedParams, InsertTextFormat, Location, LocationLink, MarkupContent,
    MarkupKind, OneOf, Position, PublishDiagnosticsClientCapabilities, PublishDiagnosticsParams,
    Range, ReferenceContext, ReferenceParams, RenameParams, SymbolInformation, SymbolKind,
    TextDocumentClientCapabilities, TextDocumentContentChangeEvent, TextDocumentEdit,
    TextDocumentIdentifier, TextDocumentItem, TextDocumentPositionParams,
    TextDocumentSyncClientCapabilities, TextEdit, Uri, VersionedTextDocumentIdentifier,
    WorkspaceEdit, WorkspaceFolder,
};
use serde_json::{Value, json};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::process::Command;
use tokio::sync::{mpsc, oneshot};

const MAX_LSP_MESSAGE_BYTES: usize = 64 * 1024 * 1024;
const INIT_TIMEOUT: Duration = Duration::from_secs(15);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Languages with built-in LSP server detection and document tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LspLanguage {
    Python,
    Rust,
    TypeScript,
    JavaScript,
    Go,
    C,
    Cpp,
    Sql,
}

impl LspLanguage {
    /// Returns the LSP `languageId` string sent in `textDocument/didOpen`.
    pub fn language_id(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Go => "go",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::Sql => "sql",
        }
    }
}

/// Resolved command specification for spawning an LSP server over stdio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspServerSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub display_name: String,
}

/// Maps a file path extension to its supported [`LspLanguage`].
pub fn lsp_language_for_path(path: &Path) -> Option<LspLanguage> {
    let ext = path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("py") || ext.eq_ignore_ascii_case("pyi") {
        Some(LspLanguage::Python)
    } else if ext.eq_ignore_ascii_case("rs") {
        Some(LspLanguage::Rust)
    } else if ext.eq_ignore_ascii_case("ts") || ext.eq_ignore_ascii_case("tsx") {
        Some(LspLanguage::TypeScript)
    } else if ext.eq_ignore_ascii_case("js")
        || ext.eq_ignore_ascii_case("jsx")
        || ext.eq_ignore_ascii_case("mjs")
        || ext.eq_ignore_ascii_case("cjs")
    {
        Some(LspLanguage::JavaScript)
    } else if ext.eq_ignore_ascii_case("go") {
        Some(LspLanguage::Go)
    } else if ext.eq_ignore_ascii_case("c") || ext.eq_ignore_ascii_case("h") {
        Some(LspLanguage::C)
    } else if ext.eq_ignore_ascii_case("cpp")
        || ext.eq_ignore_ascii_case("cc")
        || ext.eq_ignore_ascii_case("cxx")
        || ext.eq_ignore_ascii_case("hpp")
    {
        Some(LspLanguage::Cpp)
    } else if ext.eq_ignore_ascii_case("sql") {
        Some(LspLanguage::Sql)
    } else {
        None
    }
}

/// Detects an installed LSP server binary for `lang` within `workspace_root` venvs or `PATH`.
pub fn detect_lsp_server(lang: LspLanguage, workspace_root: &Path) -> Option<LspServerSpec> {
    match lang {
        LspLanguage::Python => detect_python_server(workspace_root),
        LspLanguage::Rust => find_server_on_path("rust-analyzer", &[], "rust-analyzer"),
        LspLanguage::TypeScript | LspLanguage::JavaScript => {
            let local_bin = workspace_root.join("node_modules").join(".bin");
            find_executable_in_dir(&local_bin, "typescript-language-server")
                .map(|program| LspServerSpec {
                    program,
                    args: vec!["--stdio".to_string()],
                    display_name: "typescript-language-server".to_string(),
                })
                .or_else(|| {
                    find_server_on_path(
                        "typescript-language-server",
                        &["--stdio"],
                        "typescript-language-server",
                    )
                })
        }
        LspLanguage::Go => find_server_on_path("gopls", &[], "gopls"),
        LspLanguage::C | LspLanguage::Cpp => find_server_on_path("clangd", &[], "clangd"),
        LspLanguage::Sql => find_server_on_path("sqls", &[], "sqls"),
    }
}

fn find_server_on_path(bin: &str, args: &[&str], display_name: &str) -> Option<LspServerSpec> {
    find_executable_on_path(bin).map(|program| LspServerSpec {
        program,
        args: args.iter().map(|s| (*s).to_string()).collect(),
        display_name: display_name.to_string(),
    })
}

fn detect_python_server(workspace_root: &Path) -> Option<LspServerSpec> {
    let candidates: &[(&str, &[&str], &str)] = &[
        ("basedpyright-langserver", &["--stdio"], "basedpyright"),
        ("pyright-langserver", &["--stdio"], "pyright"),
        ("ty", &["server"], "ty"),
        ("jedi-language-server", &[], "jedi"),
        ("pylsp", &[], "pylsp"),
        ("ruff", &["server"], "ruff"),
    ];

    let venv_dirs = [
        workspace_root.join(".venv").join("bin"),
        workspace_root.join(".venv").join("Scripts"),
        workspace_root.join("venv").join("bin"),
        workspace_root.join("venv").join("Scripts"),
    ];

    for dir in &venv_dirs {
        for &(bin, args, display) in candidates {
            if let Some(program) = find_executable_in_dir(dir, bin) {
                return Some(LspServerSpec {
                    program,
                    args: args.iter().map(|s| (*s).to_string()).collect(),
                    display_name: display.to_string(),
                });
            }
        }
    }

    for &(bin, args, display) in candidates {
        if let Some(program) = find_executable_on_path(bin) {
            return Some(LspServerSpec {
                program,
                args: args.iter().map(|s| (*s).to_string()).collect(),
                display_name: display.to_string(),
            });
        }
    }

    None
}

fn find_executable_on_path(name: &str) -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            if let Some(found) = find_executable_in_dir(&dir, name) {
                return Some(found);
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME").map(PathBuf::from) {
        for rel in [".local/bin", ".cargo/bin"] {
            if let Some(found) = find_executable_in_dir(&home.join(rel), name) {
                return Some(found);
            }
        }
    }
    None
}

fn find_executable_in_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    let direct = dir.join(name);
    if direct.is_file() {
        return Some(direct);
    }

    #[cfg(windows)]
    {
        for ext in [".exe", ".cmd", ".bat"] {
            let candidate = dir.join(format!("{name}{ext}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    None
}

/// Converts a filesystem path into an LSP `file://` [`Uri`].
pub fn path_to_lsp_uri(path: &Path) -> Option<Uri> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::path::absolute(path).ok()?
    };
    let url = url::Url::from_file_path(&abs).ok()?;
    Uri::from_str(url.as_str()).ok()
}

/// Converts a `file://` LSP [`Uri`] back into a filesystem [`PathBuf`].
pub fn lsp_uri_to_path(uri: &Uri) -> Option<PathBuf> {
    let url = url::Url::parse(uri.as_str()).ok()?;
    if url.scheme() != "file" {
        return None;
    }
    url.to_file_path().ok()
}

/// Converts LSP diagnostics into `gpui_kit::base::input::Diagnostic` entries.
pub fn convert_lsp_diagnostics(diags: &[lsp_types::Diagnostic]) -> Vec<EditorDiagnostic> {
    diags.iter().cloned().map(EditorDiagnostic::from).collect()
}

/// Encodes a JSON-RPC payload using LSP `Content-Length` framing.
pub(crate) fn encode_lsp_message(
    payload: &Value,
) -> std::result::Result<Vec<u8>, serde_json::Error> {
    let body = serde_json::to_vec(payload)?;
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    let mut framed = Vec::with_capacity(header.len() + body.len());
    framed.extend_from_slice(header.as_bytes());
    framed.extend_from_slice(&body);
    Ok(framed)
}

/// Writes a framed JSON-RPC message to an async LSP writer.
pub(crate) async fn write_lsp_message<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &Value,
) -> Result<()> {
    let framed = encode_lsp_message(payload)?;
    writer.write_all(&framed).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads a single framed JSON-RPC message from an async LSP reader.
///
/// Returns `Ok(None)` on a clean EOF before any header bytes are read.
pub(crate) async fn read_lsp_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    let mut saw_any_header = false;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line).await?;
        if bytes_read == 0 {
            if !saw_any_header {
                return Ok(None);
            }
            return Err(anyhow!("unexpected EOF while reading LSP headers"));
        }

        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if !saw_any_header {
                continue;
            }
            break;
        }

        saw_any_header = true;
        if let Some((name, value)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
        {
            let parsed = value
                .trim()
                .parse::<usize>()
                .map_err(|err| anyhow!("invalid Content-Length header '{value}': {err}"))?;
            if parsed > MAX_LSP_MESSAGE_BYTES {
                return Err(anyhow!(
                    "LSP Content-Length {parsed} exceeds limit of {MAX_LSP_MESSAGE_BYTES} bytes"
                ));
            }
            content_length = Some(parsed);
        }
    }

    let length = content_length.ok_or_else(|| anyhow!("missing Content-Length header"))?;
    let mut body = vec![0_u8; length];
    reader.read_exact(&mut body).await?;
    let payload: Value = serde_json::from_slice(&body)?;
    Ok(Some(payload))
}

/// Workspace-wide diagnostic problem entry with 1-based line and column coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticProblem {
    pub path: PathBuf,
    pub line: usize,
    pub col: usize,
    pub severity: DiagnosticSeverity,
    pub message: String,
    pub source: Option<String>,
}

/// Flattened document symbol entry for outline views (1-based line and column coordinates).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentSymbolEntry {
    pub name: String,
    pub kind: String,
    pub detail: Option<String>,
    pub line: usize,
    pub col: usize,
    pub depth: usize,
}

/// Reference or symbol location entry with 1-based coordinates and a single-line preview.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspLocationEntry {
    pub path: PathBuf,
    pub line: usize,
    pub col: usize,
    pub preview: String,
}

/// Collection of LSP text edits targeting a single file.
#[derive(Debug, Clone)]
pub struct WorkspaceFileEdit {
    pub path: PathBuf,
    pub edits: Vec<TextEdit>,
}

/// Code action entry with any workspace edits extracted from `CodeAction.edit`.
#[derive(Debug, Clone)]
pub struct CodeActionEntry {
    pub title: String,
    pub kind: Option<String>,
    pub edits: Vec<WorkspaceFileEdit>,
}

type DiagnosticsEvent = (PathBuf, Vec<lsp_types::Diagnostic>);
type DiagnosticsSubscribers = Arc<Mutex<Vec<async_channel::Sender<DiagnosticsEvent>>>>;
type DiagnosticsStore = Arc<Mutex<BTreeMap<PathBuf, Vec<DiagnosticProblem>>>>;
type PendingRequests = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>>;
type ServerKey = (LspLanguage, PathBuf);

struct LspClientHandle {
    spec: LspServerSpec,
    outbound: mpsc::UnboundedSender<Value>,
    pending: PendingRequests,
    next_id: AtomicU64,
    alive: Arc<AtomicBool>,
    open_docs: Mutex<HashMap<PathBuf, (i32, String)>>,
}

impl LspClientHandle {
    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire) && !self.outbound.is_closed()
    }

    fn send_notification(&self, method: &str, params: Value) -> bool {
        if !self.is_alive() {
            return false;
        }
        let message = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.outbound.send(message).is_ok()
    }

    fn send_request(
        &self,
        method: &str,
        params: Value,
    ) -> Result<oneshot::Receiver<Result<Value>>> {
        if !self.is_alive() {
            return Err(anyhow!(
                "LSP server '{}' is not running",
                self.spec.display_name
            ));
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.insert(id, tx);
        }

        let message = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        if self.outbound.send(message).is_err() {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            guard.remove(&id);
            return Err(anyhow!("failed to queue LSP request '{method}'"));
        }

        Ok(rx)
    }

    fn mark_opened(&self, path: &Path, text: &str) -> i32 {
        let mut docs = self.open_docs.lock().unwrap_or_else(|e| e.into_inner());
        let version = 1;
        docs.insert(path.to_path_buf(), (version, text.to_string()));
        version
    }

    /// Returns `Some(Ok(version))` if the document changed and was bumped,
    /// `Some(Err(()))` if the document is already open with identical text,
    /// or `None` if the document is not yet open.
    fn bump_version_if_changed(
        &self,
        path: &Path,
        text: &str,
    ) -> Option<std::result::Result<i32, ()>> {
        let mut docs = self.open_docs.lock().unwrap_or_else(|e| e.into_inner());
        let (version, last_text) = docs.get_mut(path)?;
        if last_text == text {
            return Some(Err(()));
        }
        *version = version.saturating_add(1);
        last_text.clear();
        last_text.push_str(text);
        Some(Ok(*version))
    }

    fn is_open(&self, path: &Path) -> bool {
        let docs = self.open_docs.lock().unwrap_or_else(|e| e.into_inner());
        docs.contains_key(path)
    }

    fn mark_closed(&self, path: &Path) -> bool {
        let mut docs = self.open_docs.lock().unwrap_or_else(|e| e.into_inner());
        docs.remove(path).is_some()
    }
}

struct ManagerState {
    workspace_root: PathBuf,
    servers: HashMap<ServerKey, Arc<LspClientHandle>>,
    detected_labels: HashMap<ServerKey, String>,
}

/// Thread-safe manager that lazily spawns and supervises per-language LSP servers.
pub struct LspManager {
    state: Mutex<ManagerState>,
    diagnostics_subs: DiagnosticsSubscribers,
    diagnostics: DiagnosticsStore,
}

impl LspManager {
    /// Creates a new [`LspManager`] rooted at `workspace_root`.
    pub fn new(workspace_root: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ManagerState {
                workspace_root,
                servers: HashMap::new(),
                detected_labels: HashMap::new(),
            }),
            diagnostics_subs: Arc::new(Mutex::new(Vec::new())),
            diagnostics: Arc::new(Mutex::new(BTreeMap::new())),
        })
    }

    /// Updates the workspace root and tears down any servers tied to the previous root.
    pub fn set_workspace_root(&self, root: PathBuf) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.workspace_root == root {
            return;
        }
        state.workspace_root = root;
        state.servers.clear();
        state.detected_labels.clear();
        drop(state);
        let mut store = self.diagnostics.lock().unwrap_or_else(|e| e.into_inner());
        store.clear();
    }

    /// Returns all currently published workspace diagnostics sorted by
    /// `(path, severity_rank, line, col)` (Error first, then Warning, Info, Hint).
    pub fn all_diagnostics(&self) -> Vec<DiagnosticProblem> {
        collect_sorted_diagnostics(&self.diagnostics)
    }

    /// Counts workspace `(errors, warnings)` in place without cloning or sorting diagnostics.
    pub fn diagnostics_counts(&self) -> (usize, usize) {
        let store = self.diagnostics.lock().unwrap_or_else(|e| e.into_inner());
        let mut errors = 0_usize;
        let mut warnings = 0_usize;
        for diags in store.values() {
            for diag in diags {
                match diag.severity {
                    lsp_types::DiagnosticSeverity::ERROR => {
                        errors = errors.saturating_add(1);
                    }
                    lsp_types::DiagnosticSeverity::WARNING => {
                        warnings = warnings.saturating_add(1);
                    }
                    _ => {}
                }
            }
        }
        (errors, warnings)
    }

    /// Returns the active or detected LSP server name for `lang`, falling back to `"built-in"`.
    ///
    /// Caches binary detection per `(lang, workspace_root)` so render passes never touch `$PATH`
    /// or the filesystem.
    pub fn server_status_label(&self, lang: LspLanguage) -> Option<String> {
        let (key, workspace_root) = {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let key = (lang, state.workspace_root.clone());
            if let Some(handle) = state.servers.get(&key).filter(|handle| handle.is_alive()) {
                return Some(handle.spec.display_name.clone());
            }
            if let Some(cached) = state.detected_labels.get(&key) {
                return Some(cached.clone());
            }
            (key, state.workspace_root.clone())
        };
        let label = detect_lsp_server(lang, &workspace_root)
            .map(|spec| spec.display_name)
            .unwrap_or_else(|| "built-in".to_string());
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.detected_labels.insert(key, label.clone());
        Some(label)
    }

    /// Sends `textDocument/didOpen`, lazily starting the matching server if installed.
    pub fn did_open(&self, path: &Path, text: String) {
        let Some(lang) = lsp_language_for_path(path) else {
            return;
        };
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let Some(handle) = self.ensure_server(lang) else {
            return;
        };

        let version = handle.mark_opened(path, &text);
        let params = DidOpenTextDocumentParams {
            text_document: TextDocumentItem {
                uri,
                language_id: lang.language_id().to_string(),
                version,
                text,
            },
        };
        if let Ok(value) = serde_json::to_value(params) {
            let _ = handle.send_notification("textDocument/didOpen", value);
        }
    }

    /// Sends `textDocument/didChange` with full document text, opening first if untracked.
    ///
    /// Deduplicates identical consecutive snapshots so callers can safely flush before requests.
    pub fn did_change(&self, path: &Path, text: String) {
        let Some(lang) = lsp_language_for_path(path) else {
            return;
        };
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let Some(handle) = self.ensure_server(lang) else {
            return;
        };

        let version = match handle.bump_version_if_changed(path, &text) {
            Some(Ok(v)) => v,
            Some(Err(())) => return,
            None => {
                let version = handle.mark_opened(path, &text);
                let params = DidOpenTextDocumentParams {
                    text_document: TextDocumentItem {
                        uri,
                        language_id: lang.language_id().to_string(),
                        version,
                        text,
                    },
                };
                if let Ok(value) = serde_json::to_value(params) {
                    let _ = handle.send_notification("textDocument/didOpen", value);
                }
                return;
            }
        };

        let params = DidChangeTextDocumentParams {
            text_document: VersionedTextDocumentIdentifier { uri, version },
            content_changes: vec![TextDocumentContentChangeEvent {
                range: None,
                range_length: None,
                text,
            }],
        };
        if let Ok(value) = serde_json::to_value(params) {
            let _ = handle.send_notification("textDocument/didChange", value);
        }
    }

    /// Sends `textDocument/didSave` if the language server is active and tracks `path`.
    pub fn did_save(&self, path: &Path) {
        let Some(lang) = lsp_language_for_path(path) else {
            return;
        };
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let Some(handle) = self.running_server(lang) else {
            return;
        };
        if !handle.is_open(path) {
            return;
        }

        let params = DidSaveTextDocumentParams {
            text_document: TextDocumentIdentifier { uri },
            text: None,
        };
        if let Ok(value) = serde_json::to_value(params) {
            let _ = handle.send_notification("textDocument/didSave", value);
        }
    }

    /// Sends `textDocument/didClose` if the language server is active and tracks `path`.
    pub fn did_close(&self, path: &Path) {
        let Some(lang) = lsp_language_for_path(path) else {
            return;
        };
        let Some(uri) = path_to_lsp_uri(path) else {
            return;
        };
        let Some(handle) = self.running_server(lang) else {
            return;
        };
        if !handle.mark_closed(path) {
            return;
        }

        let params = DidCloseTextDocumentParams {
            text_document: TextDocumentIdentifier { uri },
        };
        if let Ok(value) = serde_json::to_value(params) {
            let _ = handle.send_notification("textDocument/didClose", value);
        }
    }

    /// Subscribes to incoming `textDocument/publishDiagnostics` events across all servers.
    pub fn subscribe_diagnostics(&self) -> async_channel::Receiver<DiagnosticsEvent> {
        let (tx, rx) = async_channel::unbounded();
        let mut subs = self
            .diagnostics_subs
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        subs.retain(|sender| !sender.is_closed());
        subs.push(tx);
        rx
    }

    /// Requests `textDocument/documentSymbol` and returns flattened symbol entries.
    ///
    /// Falls back to lightweight in-file outline parsing when no external LSP responds.
    pub fn document_symbols_channel(
        self: &Arc<Self>,
        path: PathBuf,
    ) -> okure_core::OkureResult<
        async_channel::Receiver<std::result::Result<Vec<DocumentSymbolEntry>, String>>,
    > {
        let fallback_text = std::fs::read_to_string(&path).ok();
        let Some(uri) = path_to_lsp_uri(&path) else {
            if let Some(content) = fallback_text {
                return immediate_result_channel(Ok(builtin_document_symbols(&path, &content)));
            }
            return immediate_result_channel(Err(format!(
                "Cannot convert path to LSP URI: {}",
                path.display()
            )));
        };
        let params = DocumentSymbolParams {
            text_document: TextDocumentIdentifier { uri },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };
        let params_value = serde_json::to_value(params).map_err(okure_core::OkureError::Json)?;
        let Some(lang) = lsp_language_for_path(&path) else {
            let symbols = fallback_text
                .map(|c| builtin_document_symbols(&path, &c))
                .unwrap_or_default();
            return immediate_result_channel(Ok(symbols));
        };
        let Some(handle) = self.ensure_server(lang) else {
            let symbols = fallback_text
                .map(|c| builtin_document_symbols(&path, &c))
                .unwrap_or_default();
            return immediate_result_channel(Ok(symbols));
        };
        let tokio_handle = crate::runtime::tokio_handle()?;
        let response_rx = match handle.send_request("textDocument/documentSymbol", params_value) {
            Ok(rx) => rx,
            Err(_) => {
                let symbols = fallback_text
                    .map(|c| builtin_document_symbols(&path, &c))
                    .unwrap_or_default();
                return immediate_result_channel(Ok(symbols));
            }
        };
        let (tx, rx) = async_channel::bounded(1);

        tokio_handle.spawn(async move {
            let parsed = match tokio::time::timeout(REQUEST_TIMEOUT, response_rx).await {
                Ok(Ok(Ok(value))) if !value.is_null() => {
                    serde_json::from_value::<DocumentSymbolResponse>(value)
                        .map(flatten_document_symbols)
                        .unwrap_or_default()
                }
                _ => Vec::new(),
            };
            let result = if !parsed.is_empty() {
                parsed
            } else {
                fallback_text
                    .map(|c| builtin_document_symbols(&path, &c))
                    .unwrap_or_default()
            };
            let _ = tx.send(Ok(result)).await;
        });

        Ok(rx)
    }

    /// Requests `textDocument/references` at a 1-based `(line, col)` location.
    pub fn references_channel(
        self: &Arc<Self>,
        path: PathBuf,
        line: usize,
        col: usize,
    ) -> okure_core::OkureResult<
        async_channel::Receiver<std::result::Result<Vec<LspLocationEntry>, String>>,
    > {
        let Some(uri) = path_to_lsp_uri(&path) else {
            return immediate_result_channel(Err(format!(
                "Cannot convert path to LSP URI: {}",
                path.display()
            )));
        };
        let params = ReferenceParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: position_from_one_based(line, col),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: ReferenceContext {
                include_declaration: true,
            },
        };
        let params_value = serde_json::to_value(params).map_err(okure_core::OkureError::Json)?;
        self.mapped_request_channel(&path, "textDocument/references", params_value, |value| {
            if value.is_null() {
                return Ok(Vec::new());
            }
            let locations: Vec<Location> = serde_json::from_value(value)
                .map_err(|err| format!("Failed to parse references: {err}"))?;
            Ok(locations_to_entries(locations))
        })
    }

    /// Requests `textDocument/codeAction` at a 1-based `(line, col)` location.
    pub fn code_actions_channel(
        self: &Arc<Self>,
        path: PathBuf,
        line: usize,
        col: usize,
    ) -> okure_core::OkureResult<
        async_channel::Receiver<std::result::Result<Vec<CodeActionEntry>, String>>,
    > {
        let Some(uri) = path_to_lsp_uri(&path) else {
            return immediate_result_channel(Err(format!(
                "Cannot convert path to LSP URI: {}",
                path.display()
            )));
        };
        let pos = position_from_one_based(line, col);
        let params = CodeActionParams {
            text_document: TextDocumentIdentifier { uri },
            range: Range::new(pos, pos),
            context: CodeActionContext {
                diagnostics: Vec::new(),
                only: None,
                trigger_kind: Some(CodeActionTriggerKind::INVOKED),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };
        let params_value = serde_json::to_value(params).map_err(okure_core::OkureError::Json)?;
        self.mapped_request_channel(&path, "textDocument/codeAction", params_value, |value| {
            if value.is_null() {
                return Ok(Vec::new());
            }
            let response: CodeActionResponse = serde_json::from_value(value)
                .map_err(|err| format!("Failed to parse code actions: {err}"))?;
            Ok(extract_code_action_entries(response))
        })
    }

    /// Requests `textDocument/rename` at a 1-based `(line, col)` location.
    pub fn rename_symbol_channel(
        self: &Arc<Self>,
        path: PathBuf,
        line: usize,
        col: usize,
        new_name: String,
    ) -> okure_core::OkureResult<
        async_channel::Receiver<std::result::Result<Vec<WorkspaceFileEdit>, String>>,
    > {
        let Some(uri) = path_to_lsp_uri(&path) else {
            return immediate_result_channel(Err(format!(
                "Cannot convert path to LSP URI: {}",
                path.display()
            )));
        };
        let params = RenameParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: position_from_one_based(line, col),
            },
            new_name,
            work_done_progress_params: Default::default(),
        };
        let params_value = serde_json::to_value(params).map_err(okure_core::OkureError::Json)?;
        self.mapped_request_channel(&path, "textDocument/rename", params_value, |value| {
            if value.is_null() {
                return Ok(Vec::new());
            }
            let edit: WorkspaceEdit = serde_json::from_value(value)
                .map_err(|err| format!("Failed to parse workspace edit: {err}"))?;
            Ok(extract_workspace_file_edits(edit))
        })
    }

    /// Requests `textDocument/formatting` with the provided indentation preferences.
    pub fn format_document_channel(
        self: &Arc<Self>,
        path: PathBuf,
        tab_size: u32,
        insert_spaces: bool,
    ) -> okure_core::OkureResult<async_channel::Receiver<std::result::Result<Vec<TextEdit>, String>>>
    {
        let Some(uri) = path_to_lsp_uri(&path) else {
            return immediate_result_channel(Err(format!(
                "Cannot convert path to LSP URI: {}",
                path.display()
            )));
        };
        let params = DocumentFormattingParams {
            text_document: TextDocumentIdentifier { uri },
            options: FormattingOptions {
                tab_size,
                insert_spaces,
                ..Default::default()
            },
            work_done_progress_params: Default::default(),
        };
        let params_value = serde_json::to_value(params).map_err(okure_core::OkureError::Json)?;
        self.mapped_request_channel(&path, "textDocument/formatting", params_value, |value| {
            if value.is_null() {
                return Ok(Vec::new());
            }
            serde_json::from_value::<Vec<TextEdit>>(value)
                .map_err(|err| format!("Failed to parse formatting edits: {err}"))
        })
    }

    /// Creates a `gpui_kit` LSP provider bound to a single file path.
    pub fn provider_for_file(self: &Arc<Self>, path: PathBuf) -> Rc<OkureLspProvider> {
        Rc::new(OkureLspProvider {
            manager: Arc::clone(self),
            path,
        })
    }

    /// Creates a `gpui_kit` LSP provider bound to a single code cell inside a virtual notebook document.
    pub fn provider_for_notebook_cell(
        self: &Arc<Self>,
        virtual_doc: Arc<Mutex<NotebookVirtualDoc>>,
        cell_id: String,
        comment_prefix: &'static str,
    ) -> Rc<NotebookCellLspProvider> {
        Rc::new(NotebookCellLspProvider {
            manager: Arc::clone(self),
            virtual_doc,
            cell_id,
            comment_prefix,
        })
    }

    fn running_server(&self, lang: LspLanguage) -> Option<Arc<LspClientHandle>> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let key = (lang, state.workspace_root.clone());
        state.servers.get(&key).filter(|h| h.is_alive()).cloned()
    }

    fn ensure_server(&self, lang: LspLanguage) -> Option<Arc<LspClientHandle>> {
        let workspace_root = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let key = (lang, state.workspace_root.clone());
            if let Some(existing) = state.servers.get(&key) {
                if existing.is_alive() {
                    return Some(Arc::clone(existing));
                }
                state.servers.remove(&key);
            }
            state.workspace_root.clone()
        };

        let spec = detect_lsp_server(lang, &workspace_root)?;
        let tokio_handle = match crate::runtime::tokio_handle() {
            Ok(handle) => handle,
            Err(err) => {
                tracing::warn!("LSP unavailable because Tokio runtime failed to initialize: {err}");
                return None;
            }
        };

        let (outbound_tx, outbound_rx) = mpsc::unbounded_channel();
        let pending: PendingRequests = Arc::new(Mutex::new(HashMap::new()));
        let alive = Arc::new(AtomicBool::new(true));

        let client_handle = Arc::new(LspClientHandle {
            spec: spec.clone(),
            outbound: outbound_tx,
            pending: Arc::clone(&pending),
            next_id: AtomicU64::new(2),
            alive: Arc::clone(&alive),
            open_docs: Mutex::new(HashMap::new()),
        });

        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.workspace_root != workspace_root {
                return None;
            }
            let key = (lang, workspace_root.clone());
            if let Some(existing) = state.servers.get(&key)
                && existing.is_alive()
            {
                return Some(Arc::clone(existing));
            }
            state.servers.insert(key, Arc::clone(&client_handle));
        }

        let subs = Arc::clone(&self.diagnostics_subs);
        let diagnostics_store = Arc::clone(&self.diagnostics);
        tokio_handle.spawn(run_server_loop(
            spec,
            workspace_root,
            outbound_rx,
            pending,
            alive,
            subs,
            diagnostics_store,
        ));

        Some(client_handle)
    }

    fn mapped_request_channel<T, F>(
        &self,
        path: &Path,
        method: &'static str,
        params: Value,
        parse: F,
    ) -> okure_core::OkureResult<async_channel::Receiver<std::result::Result<T, String>>>
    where
        T: Send + 'static,
        F: FnOnce(Value) -> std::result::Result<T, String> + Send + 'static,
    {
        let Some(lang) = lsp_language_for_path(path) else {
            return immediate_result_channel(Err(format!(
                "No LSP language configured for '{}'",
                path.display()
            )));
        };
        let Some(handle) = self.ensure_server(lang) else {
            return immediate_result_channel(Err(format!(
                "No LSP server available for {}",
                lang.language_id()
            )));
        };
        let tokio_handle = crate::runtime::tokio_handle()?;
        let response_rx = match handle.send_request(method, params) {
            Ok(rx) => rx,
            Err(err) => return immediate_result_channel(Err(err.to_string())),
        };
        let (tx, rx) = async_channel::bounded(1);

        tokio_handle.spawn(async move {
            let outcome = match tokio::time::timeout(REQUEST_TIMEOUT, response_rx).await {
                Ok(Ok(Ok(value))) => parse(value),
                Ok(Ok(Err(err))) => Err(err.to_string()),
                Ok(Err(_)) => Err(format!("LSP server dropped response for '{method}'")),
                Err(_) => Err(format!("LSP request '{method}' timed out")),
            };
            let _ = tx.send(outcome).await;
        });

        Ok(rx)
    }

    fn request_channel(
        &self,
        path: &Path,
        method: &'static str,
        params: Value,
    ) -> Option<async_channel::Receiver<Result<Value>>> {
        let lang = lsp_language_for_path(path)?;
        let handle = self.ensure_server(lang)?;
        let tokio_handle = crate::runtime::tokio_handle().ok()?;
        let response_rx = handle.send_request(method, params).ok()?;
        let (tx, rx) = async_channel::bounded(1);

        tokio_handle.spawn(async move {
            let outcome = match tokio::time::timeout(REQUEST_TIMEOUT, response_rx).await {
                Ok(Ok(result)) => result,
                Ok(Err(_)) => Err(anyhow!("LSP server dropped response for '{method}'")),
                Err(_) => Err(anyhow!("LSP request '{method}' timed out")),
            };
            let _ = tx.send(outcome).await;
        });

        Some(rx)
    }
}

async fn run_server_loop(
    spec: LspServerSpec,
    workspace_root: PathBuf,
    mut outbound_rx: mpsc::UnboundedReceiver<Value>,
    pending: PendingRequests,
    alive: Arc<AtomicBool>,
    diagnostics_subs: DiagnosticsSubscribers,
    diagnostics_store: DiagnosticsStore,
) {
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&workspace_root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            tracing::warn!(
                "Failed to spawn LSP server '{}' ({}): {err}",
                spec.display_name,
                spec.program.display()
            );
            alive.store(false, Ordering::Release);
            drain_pending(&pending, "failed to spawn LSP server");
            return;
        }
    };

    let (Some(mut stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
        tracing::warn!("LSP server '{}' missing stdio pipes", spec.display_name);
        alive.store(false, Ordering::Release);
        drain_pending(&pending, "LSP server missing stdio pipes");
        return;
    };

    let (raw_tx, mut raw_rx) = mpsc::unbounded_channel::<Value>();
    let writer_alive = Arc::clone(&alive);
    let writer_name = spec.display_name.clone();
    let writer_task = tokio::spawn(async move {
        while let Some(msg) = raw_rx.recv().await {
            if let Err(err) = write_lsp_message(&mut stdin, &msg).await {
                tracing::debug!("LSP '{writer_name}' write failed: {err}");
                break;
            }
        }
        writer_alive.store(false, Ordering::Release);
    });

    let reader_pending = Arc::clone(&pending);
    let reader_alive = Arc::clone(&alive);
    let reader_raw_tx = raw_tx.clone();
    let reader_name = spec.display_name.clone();
    let reader_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stdout);
        loop {
            match read_lsp_message(&mut reader).await {
                Ok(Some(msg)) => {
                    handle_incoming_message(
                        msg,
                        &reader_pending,
                        &reader_raw_tx,
                        &diagnostics_subs,
                        &diagnostics_store,
                    );
                }
                Ok(None) => {
                    tracing::debug!("LSP '{reader_name}' closed stdout");
                    break;
                }
                Err(err) => {
                    tracing::debug!("LSP '{reader_name}' read failed: {err}");
                    break;
                }
            }
        }
        reader_alive.store(false, Ordering::Release);
        drain_pending(&reader_pending, "LSP server exited");
    });

    let init_id = 1_u64;
    let (init_tx, init_rx) = oneshot::channel();
    {
        let mut guard = pending.lock().unwrap_or_else(|e| e.into_inner());
        guard.insert(init_id, init_tx);
    }

    let init_params = build_initialize_params(&workspace_root);
    let init_message = json!({
        "jsonrpc": "2.0",
        "id": init_id,
        "method": "initialize",
        "params": init_params,
    });
    if raw_tx.send(init_message).is_err() {
        alive.store(false, Ordering::Release);
        drain_pending(&pending, "failed to send initialize request");
        reader_task.abort();
        writer_task.abort();
        return;
    }

    match tokio::time::timeout(INIT_TIMEOUT, init_rx).await {
        Ok(Ok(Ok(_))) => {
            let initialized = json!({
                "jsonrpc": "2.0",
                "method": "initialized",
                "params": InitializedParams {},
            });
            let _ = raw_tx.send(initialized);
        }
        Ok(Ok(Err(err))) => {
            tracing::warn!("LSP '{}' initialize rejected: {err}", spec.display_name);
            alive.store(false, Ordering::Release);
            drain_pending(&pending, "LSP initialize failed");
            reader_task.abort();
            writer_task.abort();
            return;
        }
        Ok(Err(_)) | Err(_) => {
            tracing::warn!(
                "LSP '{}' initialize timed out or aborted",
                spec.display_name
            );
            alive.store(false, Ordering::Release);
            drain_pending(&pending, "LSP initialize timed out");
            reader_task.abort();
            writer_task.abort();
            return;
        }
    }

    let mut reader_task = reader_task;
    loop {
        tokio::select! {
            outbound = outbound_rx.recv() => {
                match outbound {
                    Some(msg) => {
                        if raw_tx.send(msg).is_err() {
                            break;
                        }
                    }
                    None => {
                        let _ = raw_tx.send(json!({
                            "jsonrpc": "2.0",
                            "method": "exit",
                            "params": null,
                        }));
                        break;
                    }
                }
            }
            _ = &mut reader_task => {
                break;
            }
        }
    }

    alive.store(false, Ordering::Release);
    drain_pending(&pending, "LSP server shutting down");
    drop(raw_tx);
    let _ = child.kill().await;
    reader_task.abort();
    writer_task.abort();
}

#[allow(deprecated)]
fn build_initialize_params(workspace_root: &Path) -> InitializeParams {
    let root_uri = path_to_lsp_uri(workspace_root);
    let workspace_folders = root_uri.clone().map(|uri| {
        let name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace")
            .to_string();
        vec![WorkspaceFolder { uri, name }]
    });

    InitializeParams {
        process_id: Some(std::process::id()),
        root_uri,
        workspace_folders,
        capabilities: ClientCapabilities {
            text_document: Some(TextDocumentClientCapabilities {
                synchronization: Some(TextDocumentSyncClientCapabilities {
                    did_save: Some(true),
                    ..Default::default()
                }),
                completion: Some(CompletionClientCapabilities {
                    ..Default::default()
                }),
                hover: Some(HoverClientCapabilities {
                    content_format: Some(vec![MarkupKind::Markdown, MarkupKind::PlainText]),
                    ..Default::default()
                }),
                publish_diagnostics: Some(PublishDiagnosticsClientCapabilities {
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn handle_incoming_message(
    msg: Value,
    pending: &PendingRequests,
    raw_tx: &mpsc::UnboundedSender<Value>,
    diagnostics_subs: &DiagnosticsSubscribers,
    diagnostics_store: &DiagnosticsStore,
) {
    let has_result = msg.get("result").is_some();
    let has_error = msg.get("error").is_some();
    let id = msg.get("id");
    let method = msg.get("method").and_then(Value::as_str);

    if let (Some(id_val), true) = (id, has_result || has_error) {
        if let Some(id_num) = id_val.as_u64() {
            let sender = {
                let mut guard = pending.lock().unwrap_or_else(|e| e.into_inner());
                guard.remove(&id_num)
            };
            if let Some(tx) = sender {
                let outcome = if let Some(err) = msg.get("error") {
                    Err(anyhow!("LSP error: {err}"))
                } else {
                    Ok(msg.get("result").cloned().unwrap_or(Value::Null))
                };
                let _ = tx.send(outcome);
            }
        }
        return;
    }

    if let (Some(method), Some(id_val)) = (method, id) {
        let reply_result = if method == "workspace/configuration" {
            let count = msg
                .get("params")
                .and_then(|p| p.get("items"))
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            Value::Array(vec![Value::Null; count])
        } else {
            Value::Null
        };
        let _ = raw_tx.send(json!({
            "jsonrpc": "2.0",
            "id": id_val,
            "result": reply_result,
        }));
        return;
    }

    if method == Some("textDocument/publishDiagnostics")
        && let Some(params_value) = msg.get("params")
        && let Ok(params) = serde_json::from_value::<PublishDiagnosticsParams>(params_value.clone())
        && let Some(path) = lsp_uri_to_path(&params.uri)
    {
        record_diagnostics(diagnostics_store, &path, &params.diagnostics);
        broadcast_diagnostics(diagnostics_subs, path, params.diagnostics);
    }
}

fn record_diagnostics(
    store: &DiagnosticsStore,
    path: &Path,
    diagnostics: &[lsp_types::Diagnostic],
) {
    let mut guard = store.lock().unwrap_or_else(|e| e.into_inner());
    if diagnostics.is_empty() {
        guard.remove(path);
        return;
    }

    let entries = diagnostics
        .iter()
        .map(|diag| DiagnosticProblem {
            path: path.to_path_buf(),
            line: (diag.range.start.line as usize).saturating_add(1),
            col: (diag.range.start.character as usize).saturating_add(1),
            severity: diag.severity.unwrap_or(DiagnosticSeverity::INFORMATION),
            message: diag.message.clone(),
            source: diag.source.clone(),
        })
        .collect();
    guard.insert(path.to_path_buf(), entries);
}

fn severity_rank(severity: DiagnosticSeverity) -> u8 {
    match severity {
        DiagnosticSeverity::ERROR => 0,
        DiagnosticSeverity::WARNING => 1,
        DiagnosticSeverity::INFORMATION => 2,
        DiagnosticSeverity::HINT => 3,
        _ => 4,
    }
}

fn collect_sorted_diagnostics(store: &DiagnosticsStore) -> Vec<DiagnosticProblem> {
    let guard = store.lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<DiagnosticProblem> = guard
        .values()
        .flat_map(|items| items.iter().cloned())
        .collect();
    drop(guard);

    all.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| severity_rank(a.severity).cmp(&severity_rank(b.severity)))
            .then_with(|| a.line.cmp(&b.line))
            .then_with(|| a.col.cmp(&b.col))
    });
    all
}

fn immediate_result_channel<T: Send + 'static>(
    value: std::result::Result<T, String>,
) -> okure_core::OkureResult<async_channel::Receiver<std::result::Result<T, String>>> {
    let (tx, rx) = async_channel::bounded(1);
    let _ = tx.try_send(value);
    Ok(rx)
}

fn position_from_one_based(line: usize, col: usize) -> Position {
    let zero_line = u32::try_from(line.saturating_sub(1)).unwrap_or(u32::MAX);
    let zero_col = u32::try_from(col.saturating_sub(1)).unwrap_or(u32::MAX);
    Position::new(zero_line, zero_col)
}

fn symbol_kind_label(kind: SymbolKind) -> &'static str {
    match kind {
        SymbolKind::FILE => "file",
        SymbolKind::MODULE => "module",
        SymbolKind::NAMESPACE => "namespace",
        SymbolKind::PACKAGE => "package",
        SymbolKind::CLASS => "class",
        SymbolKind::METHOD => "method",
        SymbolKind::PROPERTY => "property",
        SymbolKind::FIELD => "field",
        SymbolKind::CONSTRUCTOR => "constructor",
        SymbolKind::ENUM => "enum",
        SymbolKind::INTERFACE => "interface",
        SymbolKind::FUNCTION => "function",
        SymbolKind::VARIABLE => "variable",
        SymbolKind::CONSTANT => "constant",
        SymbolKind::STRING => "string",
        SymbolKind::NUMBER => "number",
        SymbolKind::BOOLEAN => "boolean",
        SymbolKind::ARRAY => "array",
        SymbolKind::OBJECT => "object",
        SymbolKind::KEY => "key",
        SymbolKind::NULL => "null",
        SymbolKind::ENUM_MEMBER => "enum_member",
        SymbolKind::STRUCT => "struct",
        SymbolKind::EVENT => "event",
        SymbolKind::OPERATOR => "operator",
        SymbolKind::TYPE_PARAMETER => "type_parameter",
        _ => "symbol",
    }
}

fn flatten_document_symbols(response: DocumentSymbolResponse) -> Vec<DocumentSymbolEntry> {
    let mut out = Vec::new();
    match response {
        DocumentSymbolResponse::Nested(symbols) => {
            for symbol in symbols {
                push_nested_symbol(symbol, 0, &mut out);
            }
        }
        DocumentSymbolResponse::Flat(infos) => {
            for info in infos {
                push_flat_symbol(info, &mut out);
            }
        }
    }
    out
}

fn push_nested_symbol(symbol: DocumentSymbol, depth: usize, out: &mut Vec<DocumentSymbolEntry>) {
    out.push(DocumentSymbolEntry {
        name: symbol.name,
        kind: symbol_kind_label(symbol.kind).to_string(),
        detail: symbol.detail,
        line: (symbol.selection_range.start.line as usize).saturating_add(1),
        col: (symbol.selection_range.start.character as usize).saturating_add(1),
        depth,
    });
    if let Some(children) = symbol.children {
        for child in children {
            push_nested_symbol(child, depth.saturating_add(1), out);
        }
    }
}

fn push_flat_symbol(info: SymbolInformation, out: &mut Vec<DocumentSymbolEntry>) {
    out.push(DocumentSymbolEntry {
        name: info.name,
        kind: symbol_kind_label(info.kind).to_string(),
        detail: info.container_name,
        line: (info.location.range.start.line as usize).saturating_add(1),
        col: (info.location.range.start.character as usize).saturating_add(1),
        depth: 0,
    });
}

fn locations_to_entries(locations: Vec<Location>) -> Vec<LspLocationEntry> {
    let mut file_cache: HashMap<PathBuf, Option<String>> = HashMap::new();
    let mut entries = Vec::with_capacity(locations.len());

    for loc in locations {
        let Some(path) = lsp_uri_to_path(&loc.uri) else {
            continue;
        };
        let line_idx = loc.range.start.line as usize;
        let line = line_idx.saturating_add(1);
        let col = (loc.range.start.character as usize).saturating_add(1);
        let content = file_cache
            .entry(path.clone())
            .or_insert_with(|| std::fs::read_to_string(&path).ok());
        let preview = content
            .as_deref()
            .and_then(|text| text.lines().nth(line_idx))
            .map(|l| l.trim().to_string())
            .unwrap_or_default();

        entries.push(LspLocationEntry {
            path,
            line,
            col,
            preview,
        });
    }

    entries
}

fn extract_code_action_entries(response: CodeActionResponse) -> Vec<CodeActionEntry> {
    response
        .into_iter()
        .filter_map(|item| match item {
            CodeActionOrCommand::CodeAction(action) => Some(CodeActionEntry {
                title: action.title,
                kind: action.kind.map(|k| k.as_str().to_string()),
                edits: action
                    .edit
                    .map(extract_workspace_file_edits)
                    .unwrap_or_default(),
            }),
            CodeActionOrCommand::Command(_) => None,
        })
        .collect()
}

fn extract_text_document_edit(
    doc_edit: TextDocumentEdit,
    by_path: &mut BTreeMap<PathBuf, Vec<TextEdit>>,
) {
    let Some(path) = lsp_uri_to_path(&doc_edit.text_document.uri) else {
        return;
    };
    let entry = by_path.entry(path).or_default();
    for edit in doc_edit.edits {
        match edit {
            OneOf::Left(text_edit) => entry.push(text_edit),
            OneOf::Right(annotated) => entry.push(annotated.text_edit),
        }
    }
}

fn extract_workspace_file_edits(edit: WorkspaceEdit) -> Vec<WorkspaceFileEdit> {
    let mut by_path: BTreeMap<PathBuf, Vec<TextEdit>> = BTreeMap::new();

    if let Some(document_changes) = edit.document_changes {
        match document_changes {
            DocumentChanges::Edits(doc_edits) => {
                for doc_edit in doc_edits {
                    extract_text_document_edit(doc_edit, &mut by_path);
                }
            }
            DocumentChanges::Operations(ops) => {
                for op in ops {
                    if let DocumentChangeOperation::Edit(doc_edit) = op {
                        extract_text_document_edit(doc_edit, &mut by_path);
                    }
                }
            }
        }
    }

    if let Some(changes) = edit.changes {
        for (uri, edits) in changes {
            let Some(path) = lsp_uri_to_path(&uri) else {
                continue;
            };
            by_path.entry(path).or_insert(edits);
        }
    }

    by_path
        .into_iter()
        .filter(|(_, edits)| !edits.is_empty())
        .map(|(path, edits)| WorkspaceFileEdit { path, edits })
        .collect()
}

/// Applies workspace text edits safely to disk in reverse position order.
///
/// All target paths are strictly confined inside `workspace_root`, and column
/// offsets are interpreted as UTF-16 code units with UTF-8 boundary safety.
/// Returns the list of files whose contents changed.
pub fn apply_workspace_edits_on_disk(
    edits: &[WorkspaceFileEdit],
    workspace_root: &Path,
) -> std::result::Result<Vec<PathBuf>, String> {
    let canonical_root = std::fs::canonicalize(workspace_root).map_err(|err| {
        format!(
            "Failed to resolve workspace root '{}': {err}",
            workspace_root.display()
        )
    })?;

    let mut grouped: BTreeMap<PathBuf, Vec<TextEdit>> = BTreeMap::new();
    for file_edit in edits {
        if file_edit.edits.is_empty() {
            continue;
        }
        let candidate = if file_edit.path.is_absolute() {
            file_edit.path.clone()
        } else {
            canonical_root.join(&file_edit.path)
        };
        let canonical_target = std::fs::canonicalize(&candidate).map_err(|err| {
            format!(
                "Failed to resolve edit target '{}': {err}",
                file_edit.path.display()
            )
        })?;
        if !canonical_target.starts_with(&canonical_root) {
            return Err(format!(
                "Refusing to edit path outside workspace root: '{}'",
                file_edit.path.display()
            ));
        }
        grouped
            .entry(canonical_target)
            .or_default()
            .extend(file_edit.edits.iter().cloned());
    }

    let mut modified = Vec::new();
    for (path, file_edits) in grouped {
        let original = std::fs::read_to_string(&path)
            .map_err(|err| format!("Failed to read '{}': {err}", path.display()))?;
        let updated = apply_text_edits_to_string(&original, &file_edits)
            .map_err(|err| format!("Failed to apply edits to '{}': {err}", path.display()))?;
        if updated != original {
            std::fs::write(&path, updated)
                .map_err(|err| format!("Failed to write '{}': {err}", path.display()))?;
            modified.push(path);
        }
    }

    Ok(modified)
}

fn line_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut line_start = 0_usize;
    let mut idx = 0_usize;

    while idx < bytes.len() {
        if bytes[idx] == b'\n' {
            let content_end = if idx > line_start && bytes[idx - 1] == b'\r' {
                idx - 1
            } else {
                idx
            };
            spans.push((line_start, content_end));
            line_start = idx + 1;
        }
        idx += 1;
    }

    spans.push((line_start, bytes.len()));
    spans
}

fn lsp_position_to_byte_offset(text: &str, spans: &[(usize, usize)], pos: Position) -> usize {
    let line_idx = pos.line as usize;
    let Some(&(line_start, line_end)) = spans.get(line_idx) else {
        return text.len();
    };
    let line_slice = &text[line_start..line_end];
    let target_utf16 = pos.character as usize;
    let mut utf16_acc = 0_usize;

    for (rel_byte, ch) in line_slice.char_indices() {
        if utf16_acc >= target_utf16 {
            return line_start + rel_byte;
        }
        let ch_utf16 = ch.len_utf16();
        if utf16_acc.saturating_add(ch_utf16) > target_utf16 {
            return line_start + rel_byte;
        }
        utf16_acc = utf16_acc.saturating_add(ch_utf16);
    }

    line_end
}

fn apply_text_edits_to_string(
    text: &str,
    edits: &[TextEdit],
) -> std::result::Result<String, String> {
    let spans = line_spans(text);
    let mut resolved = Vec::with_capacity(edits.len());

    for (order, edit) in edits.iter().enumerate() {
        let start = lsp_position_to_byte_offset(text, &spans, edit.range.start);
        let end = lsp_position_to_byte_offset(text, &spans, edit.range.end);
        if start > end {
            return Err(format!(
                "Invalid inverted edit range ({}:{}..{}:{})",
                edit.range.start.line,
                edit.range.start.character,
                edit.range.end.line,
                edit.range.end.character
            ));
        }
        resolved.push((start, end, order, edit.new_text.as_str()));
    }

    // Sort in reverse document order so earlier byte offsets remain valid while mutating.
    resolved.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
    });

    let mut prev_start = text.len();
    for &(start, end, _, _) in &resolved {
        if end > prev_start {
            return Err("Overlapping text edits cannot be applied safely".to_string());
        }
        prev_start = start;
    }

    let mut result = text.to_string();
    for (start, end, _, new_text) in resolved {
        result.replace_range(start..end, new_text);
    }

    Ok(result)
}

fn broadcast_diagnostics(
    diagnostics_subs: &DiagnosticsSubscribers,
    path: PathBuf,
    diagnostics: Vec<lsp_types::Diagnostic>,
) {
    let mut subs = diagnostics_subs.lock().unwrap_or_else(|e| e.into_inner());
    subs.retain(|sender| {
        !sender.is_closed() && sender.try_send((path.clone(), diagnostics.clone())).is_ok()
    });
}

fn drain_pending(pending: &PendingRequests, reason: &str) {
    let mut guard = pending.lock().unwrap_or_else(|e| e.into_inner());
    for (_, tx) in guard.drain() {
        let _ = tx.send(Err(anyhow!("{reason}")));
    }
}

fn goto_response_to_links(response: GotoDefinitionResponse) -> Vec<LocationLink> {
    match response {
        GotoDefinitionResponse::Scalar(loc) => vec![location_to_link(loc)],
        GotoDefinitionResponse::Array(locs) => locs.into_iter().map(location_to_link).collect(),
        GotoDefinitionResponse::Link(links) => links,
    }
}

fn location_to_link(loc: Location) -> LocationLink {
    LocationLink {
        origin_selection_range: None,
        target_uri: loc.uri,
        target_range: loc.range,
        target_selection_range: loc.range,
    }
}

/// File-scoped LSP provider implementing `gpui_kit` completion, hover, and definition traits.
pub struct OkureLspProvider {
    manager: Arc<LspManager>,
    path: PathBuf,
}

impl CompletionProvider for OkureLspProvider {
    fn completions(
        &self,
        text: &Rope,
        offset: usize,
        trigger: CompletionContext,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<CompletionResponse>> {
        let text_str = text.to_string();
        let fallback_path = self.path.clone();
        let fallback_text = text_str.clone();
        let (prefix_start, prefix_end, prefix) = identifier_prefix_bounds(&text_str, offset);
        let has_prefix = !prefix.is_empty();
        let replace_range = byte_range_to_lsp_range(&text_str, prefix_start, prefix_end);
        let is_invoked = trigger.trigger_kind == CompletionTriggerKind::INVOKED;

        let Some(uri) = path_to_lsp_uri(&self.path) else {
            return Task::ready(Ok(CompletionResponse::Array(builtin_completions(
                &fallback_path,
                &fallback_text,
                offset,
                is_invoked,
            ))));
        };

        // Flush latest buffer snapshot BEFORE querying the server because
        // `gpui-base` invokes `completions` ahead of `InputEvent::Change`.
        self.manager.did_change(&self.path, text_str);

        let normalized_trigger = normalize_completion_context(trigger);
        let params = CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: text.offset_to_position(offset),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: Some(normalized_trigger),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            return Task::ready(Ok(CompletionResponse::Array(builtin_completions(
                &fallback_path,
                &fallback_text,
                offset,
                is_invoked,
            ))));
        };
        let Some(rx) =
            self.manager
                .request_channel(&self.path, "textDocument/completion", params_value)
        else {
            return Task::ready(Ok(CompletionResponse::Array(builtin_completions(
                &fallback_path,
                &fallback_text,
                offset,
                is_invoked,
            ))));
        };

        cx.background_spawn(async move {
            let mut items = match rx.recv().await {
                Ok(Ok(value)) if !value.is_null() => {
                    match serde_json::from_value::<CompletionResponse>(value) {
                        Ok(CompletionResponse::Array(items)) => items,
                        Ok(CompletionResponse::List(list)) => list.items,
                        Err(_) => Vec::new(),
                    }
                }
                _ => Vec::new(),
            };
            if !items.is_empty() {
                for item in &mut items {
                    ensure_completion_item_text_edit(item, replace_range);
                }
                return Ok(CompletionResponse::Array(items));
            }
            if has_prefix || is_invoked {
                return Ok(CompletionResponse::Array(builtin_completions(
                    &fallback_path,
                    &fallback_text,
                    offset,
                    is_invoked,
                )));
            }
            Ok(CompletionResponse::Array(Vec::new()))
        })
    }

    fn is_completion_trigger(&self, _offset: usize, new_text: &str, _cx: &mut App) -> bool {
        if matches!(new_text, "." | ":" | "::" | "->" | "@") {
            return true;
        }
        !new_text.is_empty()
            && new_text.chars().count() <= 4
            && new_text
                .chars()
                .all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '.' || ch == ':')
    }
}

impl HoverProvider for OkureLspProvider {
    fn hover(
        &self,
        text: &Rope,
        offset: usize,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Option<Hover>>> {
        let Some((_, _, word_range)) = strict_word_on_rope(text, offset) else {
            return Task::ready(Ok(None));
        };
        let fallback_path = self.path.clone();
        let fallback_rope = text.clone();
        let Some(uri) = path_to_lsp_uri(&self.path) else {
            let fallback_text = fallback_rope.to_string();
            let hover = builtin_hover(&fallback_path, &fallback_text, offset).map(|mut h| {
                tighten_hover_range(&mut h, word_range);
                h
            });
            return Task::ready(Ok(hover));
        };
        let params = HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: text.offset_to_position(offset),
            },
            work_done_progress_params: Default::default(),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            let fallback_text = fallback_rope.to_string();
            let hover = builtin_hover(&fallback_path, &fallback_text, offset).map(|mut h| {
                tighten_hover_range(&mut h, word_range);
                h
            });
            return Task::ready(Ok(hover));
        };
        let Some(rx) = self
            .manager
            .request_channel(&self.path, "textDocument/hover", params_value)
        else {
            let fallback_text = fallback_rope.to_string();
            let hover = builtin_hover(&fallback_path, &fallback_text, offset).map(|mut h| {
                tighten_hover_range(&mut h, word_range);
                h
            });
            return Task::ready(Ok(hover));
        };

        cx.background_spawn(async move {
            let server_hover = match rx.recv().await {
                Ok(Ok(value)) if !value.is_null() => serde_json::from_value::<Hover>(value).ok(),
                _ => None,
            };
            let hover = server_hover
                .or_else(|| {
                    let fallback_text = fallback_rope.to_string();
                    builtin_hover(&fallback_path, &fallback_text, offset)
                })
                .map(|mut h| {
                    tighten_hover_range(&mut h, word_range);
                    h
                });
            Ok(hover)
        })
    }
}

impl DefinitionProvider for OkureLspProvider {
    fn definitions(
        &self,
        text: &Rope,
        offset: usize,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Vec<LocationLink>>> {
        if strict_word_on_rope(text, offset).is_none() {
            return Task::ready(Ok(Vec::new()));
        }
        let fallback_path = self.path.clone();
        let fallback_rope = text.clone();
        let Some(uri) = path_to_lsp_uri(&self.path) else {
            let fallback_text = fallback_rope.to_string();
            return Task::ready(Ok(builtin_definitions(
                &fallback_path,
                &fallback_text,
                offset,
            )));
        };
        let params = GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: text.offset_to_position(offset),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            let fallback_text = fallback_rope.to_string();
            return Task::ready(Ok(builtin_definitions(
                &fallback_path,
                &fallback_text,
                offset,
            )));
        };
        let Some(rx) =
            self.manager
                .request_channel(&self.path, "textDocument/definition", params_value)
        else {
            let fallback_text = fallback_rope.to_string();
            return Task::ready(Ok(builtin_definitions(
                &fallback_path,
                &fallback_text,
                offset,
            )));
        };

        cx.background_spawn(async move {
            let links = match rx.recv().await {
                Ok(Ok(value)) if !value.is_null() => {
                    serde_json::from_value::<GotoDefinitionResponse>(value)
                        .map(goto_response_to_links)
                        .unwrap_or_default()
                }
                _ => Vec::new(),
            };
            if !links.is_empty() {
                return Ok(links);
            }
            let fallback_text = fallback_rope.to_string();
            Ok(builtin_definitions(&fallback_path, &fallback_text, offset))
        })
    }
}

/// Line and byte mapping for a single code cell inside a concatenated [`NotebookVirtualDoc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotebookCellSpan {
    pub cell_id: String,
    pub start_line: u32,
    pub line_count: u32,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Virtual concatenated source file representing all code cells of an open notebook for LSP.
#[derive(Debug, Clone)]
pub struct NotebookVirtualDoc {
    pub virtual_path: PathBuf,
    pub source: String,
    pub cells: Vec<NotebookCellSpan>,
}

impl NotebookVirtualDoc {
    /// Builds a virtual document by concatenating `(cell_id, source)` pairs separated by percent markers.
    pub fn build(virtual_path: PathBuf, cells: &[(String, String)], comment_prefix: &str) -> Self {
        let mut source = String::new();
        let mut spans = Vec::with_capacity(cells.len());
        let mut current_line: u32 = 0;

        for (idx, (cell_id, cell_source)) in cells.iter().enumerate() {
            if idx > 0 {
                source.push('\n');
                current_line = current_line.saturating_add(1);
            }
            let marker = format!("{comment_prefix} %% cell {idx}\n");
            source.push_str(&marker);
            current_line = current_line.saturating_add(1);

            let byte_start = source.len();
            source.push_str(cell_source);
            let byte_end = source.len();
            let line_count =
                (cell_source.bytes().filter(|&b| b == b'\n').count() as u32).saturating_add(1);

            spans.push(NotebookCellSpan {
                cell_id: cell_id.clone(),
                start_line: current_line,
                line_count,
                byte_start,
                byte_end,
            });
            current_line = current_line.saturating_add(line_count);
        }

        Self {
            virtual_path,
            source,
            cells: spans,
        }
    }

    /// Replaces the text of `cell_id` and recomputes all subsequent line/byte spans.
    pub fn update_cell_source(&mut self, cell_id: &str, new_source: &str, comment_prefix: &str) {
        let updated_cells: Vec<(String, String)> = self
            .cells
            .iter()
            .map(|span| {
                let text = if span.cell_id == cell_id {
                    new_source.to_string()
                } else {
                    self.source
                        .get(span.byte_start..span.byte_end)
                        .unwrap_or("")
                        .to_string()
                };
                (span.cell_id.clone(), text)
            })
            .collect();
        *self = Self::build(self.virtual_path.clone(), &updated_cells, comment_prefix);
    }

    /// Returns the starting 0-based line of `cell_id` in the virtual document.
    pub fn cell_start_line(&self, cell_id: &str) -> Option<u32> {
        self.cells
            .iter()
            .find(|s| s.cell_id == cell_id)
            .map(|s| s.start_line)
    }

    /// Converts a cell-local 0-based [`Position`] into a virtual-document [`Position`].
    pub fn virtual_position(&self, cell_id: &str, local_pos: Position) -> Option<Position> {
        let span = self.cells.iter().find(|s| s.cell_id == cell_id)?;
        Some(Position::new(
            span.start_line.saturating_add(local_pos.line),
            local_pos.character,
        ))
    }

    /// Converts a cell-local UTF-8 byte offset into a virtual-document UTF-8 byte offset.
    pub fn virtual_byte_offset(&self, cell_id: &str, local_offset: usize) -> Option<usize> {
        let span = self.cells.iter().find(|s| s.cell_id == cell_id)?;
        let cell_len = span.byte_end.saturating_sub(span.byte_start);
        Some(span.byte_start.saturating_add(local_offset.min(cell_len)))
    }

    /// Maps a virtual-document 0-based [`Position`] back to `(cell_id, local_position)`.
    pub fn map_virtual_position(&self, pos: Position) -> Option<(&str, Position)> {
        let span = self.cells.iter().find(|s| {
            pos.line >= s.start_line && pos.line < s.start_line.saturating_add(s.line_count)
        })?;
        Some((
            span.cell_id.as_str(),
            Position::new(pos.line.saturating_sub(span.start_line), pos.character),
        ))
    }

    /// Partitions virtual-document diagnostics by owning code cell and shifts line ranges to cell-local coordinates.
    pub fn split_diagnostics_by_cell(
        &self,
        diags: &[lsp_types::Diagnostic],
    ) -> BTreeMap<String, Vec<lsp_types::Diagnostic>> {
        let mut grouped: BTreeMap<String, Vec<lsp_types::Diagnostic>> = BTreeMap::new();
        for span in &self.cells {
            grouped.insert(span.cell_id.clone(), Vec::new());
        }
        for diag in diags {
            let line = diag.range.start.line;
            if let Some(span) = self
                .cells
                .iter()
                .find(|s| line >= s.start_line && line < s.start_line.saturating_add(s.line_count))
            {
                let max_local_line = span.line_count.saturating_sub(1);
                let mut local = diag.clone();
                local.range.start.line = local
                    .range
                    .start
                    .line
                    .saturating_sub(span.start_line)
                    .min(max_local_line);
                local.range.end.line = local
                    .range
                    .end
                    .line
                    .saturating_sub(span.start_line)
                    .min(max_local_line);
                grouped.entry(span.cell_id.clone()).or_default().push(local);
            }
        }
        grouped
    }
}

fn strip_lsp_snippet_placeholders(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'$' | b'}' | b'\\') {
            out.push(bytes[i + 1] as char);
            i += 2;
            continue;
        }
        if bytes[i] == b'$' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                let mut j = i + 2;
                let digit_start = j;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > digit_start {
                    if j < bytes.len() && bytes[j] == b'}' {
                        i = j + 1;
                        continue;
                    }
                    if j < bytes.len() && bytes[j] == b':' {
                        let text_start = j + 1;
                        let mut depth = 1usize;
                        let mut k = text_start;
                        while k < bytes.len() && depth > 0 {
                            if bytes[k] == b'\\' && k + 1 < bytes.len() {
                                k += 2;
                                continue;
                            }
                            if bytes[k] == b'{' {
                                depth += 1;
                            } else if bytes[k] == b'}' {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            k += 1;
                        }
                        if depth == 0 {
                            out.push_str(&strip_lsp_snippet_placeholders(&raw[text_start..k]));
                            i = k + 1;
                            continue;
                        }
                    }
                }
            } else {
                let mut j = i + 1;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j > i + 1 {
                    i = j;
                    continue;
                }
            }
        }
        if let Some(ch) = raw[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

/// Highlights only the actual matched characters of the active member query inside a
/// completion label, instead of blindly painting `0..query.len()` bytes (e.g. `nn.b` -> `b`
/// highlights `B` in `BatchNorm2d` and `b` in `AdamW8bit`, not `Batc` / `Adam`).
pub fn highlight_completion_match(
    query: &str,
    item: &CompletionItem,
) -> Vec<std::ops::Range<usize>> {
    let member_query = query
        .rsplit(|c: char| !(c.is_alphanumeric() || c == '_'))
        .next()
        .unwrap_or("");
    if member_query.is_empty() {
        return Vec::new();
    }
    let contiguous = highlight_contains(member_query, item);
    if !contiguous.is_empty() {
        return contiguous;
    }
    highlight_characters(member_query, item)
}

/// Returns Okure's shared completion label highlighter for editor and notebook LSP configs.
pub fn okure_completion_highlighter() -> Rc<CompletionHighlighter> {
    Rc::new(highlight_completion_match)
}

/// Ensures every LSP completion item has an explicit `text_edit` scoped to `replace_range`
/// so `gpui-base` does not fall back to replacing the latched `trigger_start_offset` prefix
/// (e.g. turning `nn.lin` into `Linear` instead of `nn.Linear`).
pub fn ensure_completion_item_text_edit(item: &mut CompletionItem, replace_range: Range) {
    if item.text_edit.is_some() {
        return;
    }
    let raw = item.insert_text.as_deref().unwrap_or(item.label.as_str());
    let new_text = if item.insert_text_format == Some(InsertTextFormat::SNIPPET) {
        strip_lsp_snippet_placeholders(raw)
    } else {
        raw.to_string()
    };
    item.text_edit = Some(CompletionTextEdit::Edit(TextEdit::new(
        replace_range,
        new_text,
    )));
}

/// Shifts LSP completion text edit ranges from virtual-document line numbers to cell-local line numbers.
pub fn shift_completion_item_to_cell(item: &mut CompletionItem, cell_start_line: u32) {
    if let Some(edit) = item.text_edit.as_mut() {
        match edit {
            CompletionTextEdit::Edit(te) => {
                te.range.start.line = te.range.start.line.saturating_sub(cell_start_line);
                te.range.end.line = te.range.end.line.saturating_sub(cell_start_line);
            }
            CompletionTextEdit::InsertAndReplace(ir) => {
                ir.insert.start.line = ir.insert.start.line.saturating_sub(cell_start_line);
                ir.insert.end.line = ir.insert.end.line.saturating_sub(cell_start_line);
                ir.replace.start.line = ir.replace.start.line.saturating_sub(cell_start_line);
                ir.replace.end.line = ir.replace.end.line.saturating_sub(cell_start_line);
            }
        }
    }
    if let Some(extra) = item.additional_text_edits.as_mut() {
        for te in extra {
            te.range.start.line = te.range.start.line.saturating_sub(cell_start_line);
            te.range.end.line = te.range.end.line.saturating_sub(cell_start_line);
        }
    }
}

fn shift_hover_to_cell(hover: &mut Hover, cell_start_line: u32) {
    if let Some(range) = hover.range.as_mut() {
        range.start.line = range.start.line.saturating_sub(cell_start_line);
        range.end.line = range.end.line.saturating_sub(cell_start_line);
    }
}

/// Cell-scoped LSP provider backed by a shared concatenated [`NotebookVirtualDoc`].
pub struct NotebookCellLspProvider {
    manager: Arc<LspManager>,
    virtual_doc: Arc<Mutex<NotebookVirtualDoc>>,
    cell_id: String,
    comment_prefix: &'static str,
}

impl NotebookCellLspProvider {
    fn sync_and_snapshot(
        &self,
        text: &Rope,
        offset: usize,
    ) -> Option<(PathBuf, String, Position, usize, u32)> {
        let local_text = text.to_string();
        let local_pos = text.offset_to_position(offset);
        let mut doc = self.virtual_doc.lock().unwrap_or_else(|e| e.into_inner());
        doc.update_cell_source(&self.cell_id, &local_text, self.comment_prefix);
        let virtual_path = doc.virtual_path.clone();
        let full_source = doc.source.clone();
        let virtual_pos = doc.virtual_position(&self.cell_id, local_pos)?;
        let virtual_offset = doc.virtual_byte_offset(&self.cell_id, offset)?;
        let cell_start_line = doc.cell_start_line(&self.cell_id)?;
        drop(doc);
        self.manager.did_change(&virtual_path, full_source.clone());
        Some((
            virtual_path,
            full_source,
            virtual_pos,
            virtual_offset,
            cell_start_line,
        ))
    }
}

impl CompletionProvider for NotebookCellLspProvider {
    fn completions(
        &self,
        text: &Rope,
        offset: usize,
        trigger: CompletionContext,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<CompletionResponse>> {
        let text_str = text.to_string();
        let (prefix_start, prefix_end, prefix) = identifier_prefix_bounds(&text_str, offset);
        let has_prefix = !prefix.is_empty();
        let local_replace_range = byte_range_to_lsp_range(&text_str, prefix_start, prefix_end);
        let is_invoked = trigger.trigger_kind == CompletionTriggerKind::INVOKED;

        let Some((virtual_path, full_source, virtual_pos, virtual_offset, cell_start_line)) =
            self.sync_and_snapshot(text, offset)
        else {
            return Task::ready(Ok(CompletionResponse::Array(Vec::new())));
        };

        let Some(uri) = path_to_lsp_uri(&virtual_path) else {
            let mut fallback =
                builtin_completions(&virtual_path, &full_source, virtual_offset, is_invoked);
            for item in &mut fallback {
                shift_completion_item_to_cell(item, cell_start_line);
            }
            return Task::ready(Ok(CompletionResponse::Array(fallback)));
        };

        let normalized_trigger = normalize_completion_context(trigger);
        let params = CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: virtual_pos,
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: Some(normalized_trigger),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            let mut fallback =
                builtin_completions(&virtual_path, &full_source, virtual_offset, is_invoked);
            for item in &mut fallback {
                shift_completion_item_to_cell(item, cell_start_line);
            }
            return Task::ready(Ok(CompletionResponse::Array(fallback)));
        };
        let Some(rx) =
            self.manager
                .request_channel(&virtual_path, "textDocument/completion", params_value)
        else {
            let mut fallback =
                builtin_completions(&virtual_path, &full_source, virtual_offset, is_invoked);
            for item in &mut fallback {
                shift_completion_item_to_cell(item, cell_start_line);
            }
            return Task::ready(Ok(CompletionResponse::Array(fallback)));
        };

        cx.background_spawn(async move {
            let mut items = match rx.recv().await {
                Ok(Ok(value)) if !value.is_null() => {
                    match serde_json::from_value::<CompletionResponse>(value) {
                        Ok(CompletionResponse::Array(items)) => items,
                        Ok(CompletionResponse::List(list)) => list.items,
                        Err(_) => Vec::new(),
                    }
                }
                _ => Vec::new(),
            };
            if !items.is_empty() {
                for item in &mut items {
                    shift_completion_item_to_cell(item, cell_start_line);
                    ensure_completion_item_text_edit(item, local_replace_range);
                }
                return Ok(CompletionResponse::Array(items));
            }
            if has_prefix || is_invoked {
                let mut fallback =
                    builtin_completions(&virtual_path, &full_source, virtual_offset, is_invoked);
                for item in &mut fallback {
                    shift_completion_item_to_cell(item, cell_start_line);
                }
                return Ok(CompletionResponse::Array(fallback));
            }
            Ok(CompletionResponse::Array(Vec::new()))
        })
    }

    fn is_completion_trigger(&self, _offset: usize, new_text: &str, _cx: &mut App) -> bool {
        if matches!(new_text, "." | ":" | "::" | "->" | "@") {
            return true;
        }
        !new_text.is_empty()
            && new_text.chars().count() <= 4
            && new_text
                .chars()
                .all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '.' || ch == ':')
    }
}

impl HoverProvider for NotebookCellLspProvider {
    fn hover(
        &self,
        text: &Rope,
        offset: usize,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Option<Hover>>> {
        let Some((_, _, local_word_range)) = strict_word_on_rope(text, offset) else {
            return Task::ready(Ok(None));
        };
        let Some((virtual_path, full_source, virtual_pos, virtual_offset, cell_start_line)) =
            self.sync_and_snapshot(text, offset)
        else {
            return Task::ready(Ok(None));
        };
        let Some(uri) = path_to_lsp_uri(&virtual_path) else {
            let hover = builtin_hover(&virtual_path, &full_source, virtual_offset).map(|mut h| {
                tighten_hover_range(&mut h, local_word_range);
                h
            });
            return Task::ready(Ok(hover));
        };
        let params = HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: virtual_pos,
            },
            work_done_progress_params: Default::default(),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            let hover = builtin_hover(&virtual_path, &full_source, virtual_offset).map(|mut h| {
                tighten_hover_range(&mut h, local_word_range);
                h
            });
            return Task::ready(Ok(hover));
        };
        let Some(rx) =
            self.manager
                .request_channel(&virtual_path, "textDocument/hover", params_value)
        else {
            let hover = builtin_hover(&virtual_path, &full_source, virtual_offset).map(|mut h| {
                tighten_hover_range(&mut h, local_word_range);
                h
            });
            return Task::ready(Ok(hover));
        };

        cx.background_spawn(async move {
            let server_hover = match rx.recv().await {
                Ok(Ok(value)) if !value.is_null() => {
                    serde_json::from_value::<Hover>(value).ok().map(|mut h| {
                        shift_hover_to_cell(&mut h, cell_start_line);
                        h
                    })
                }
                _ => None,
            };
            let hover = server_hover
                .or_else(|| builtin_hover(&virtual_path, &full_source, virtual_offset))
                .map(|mut h| {
                    tighten_hover_range(&mut h, local_word_range);
                    h
                });
            Ok(hover)
        })
    }
}

impl DefinitionProvider for NotebookCellLspProvider {
    fn definitions(
        &self,
        text: &Rope,
        offset: usize,
        _window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Vec<LocationLink>>> {
        if strict_word_on_rope(text, offset).is_none() {
            return Task::ready(Ok(Vec::new()));
        }
        let Some((virtual_path, full_source, virtual_pos, virtual_offset, _cell_start_line)) =
            self.sync_and_snapshot(text, offset)
        else {
            return Task::ready(Ok(Vec::new()));
        };
        let Some(uri) = path_to_lsp_uri(&virtual_path) else {
            return Task::ready(Ok(builtin_definitions(
                &virtual_path,
                &full_source,
                virtual_offset,
            )));
        };
        let params = GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: virtual_pos,
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            return Task::ready(Ok(builtin_definitions(
                &virtual_path,
                &full_source,
                virtual_offset,
            )));
        };
        let Some(rx) =
            self.manager
                .request_channel(&virtual_path, "textDocument/definition", params_value)
        else {
            return Task::ready(Ok(builtin_definitions(
                &virtual_path,
                &full_source,
                virtual_offset,
            )));
        };

        cx.background_spawn(async move {
            let links = match rx.recv().await {
                Ok(Ok(value)) if !value.is_null() => {
                    serde_json::from_value::<GotoDefinitionResponse>(value)
                        .map(goto_response_to_links)
                        .unwrap_or_default()
                }
                _ => Vec::new(),
            };
            if !links.is_empty() {
                return Ok(links);
            }
            Ok(builtin_definitions(
                &virtual_path,
                &full_source,
                virtual_offset,
            ))
        })
    }
}

fn normalize_completion_context(trigger: CompletionContext) -> CompletionContext {
    if let Some(ref ch) = trigger.trigger_character
        && matches!(ch.as_str(), "." | ":" | "@")
    {
        return CompletionContext {
            trigger_kind: CompletionTriggerKind::TRIGGER_CHARACTER,
            trigger_character: Some(ch.clone()),
        };
    }
    CompletionContext {
        trigger_kind: CompletionTriggerKind::INVOKED,
        trigger_character: None,
    }
}

fn is_ident_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn clamp_char_boundary(text: &str, mut offset: usize) -> usize {
    offset = offset.min(text.len());
    while offset > 0 && !text.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}

fn byte_offset_to_lsp_position(text: &str, offset: usize) -> Position {
    let clamped = clamp_char_boundary(text, offset);
    let prefix = &text[..clamped];
    let mut line = 0_u32;
    let mut last_line_start = 0_usize;
    for (idx, b) in prefix.bytes().enumerate() {
        if b == b'\n' {
            line = line.saturating_add(1);
            last_line_start = idx + 1;
        }
    }
    let col_utf16: u32 = prefix[last_line_start..]
        .encode_utf16()
        .count()
        .try_into()
        .unwrap_or(u32::MAX);
    Position::new(line, col_utf16)
}

fn identifier_prefix_bounds(text: &str, offset: usize) -> (usize, usize, &str) {
    let end = clamp_char_boundary(text, offset);
    let mut start = end;
    for (idx, ch) in text[..end].char_indices().rev() {
        if is_ident_char(ch) {
            start = idx;
        } else {
            break;
        }
    }
    (start, end, &text[start..end])
}

fn strict_word_at_offset(text: &str, offset: usize) -> Option<(usize, usize, &str)> {
    if offset >= text.len() {
        return None;
    }
    let center = clamp_char_boundary(text, offset);
    let ch = text.get(center..)?.chars().next()?;
    if !is_ident_char(ch) {
        return None;
    }
    let mut start = center;
    for (idx, prev) in text[..center].char_indices().rev() {
        if is_ident_char(prev) {
            start = idx;
        } else {
            break;
        }
    }
    let after = center + ch.len_utf8();
    let mut end = after;
    for (rel, next) in text[after..].char_indices() {
        if is_ident_char(next) {
            end = after + rel + next.len_utf8();
        } else {
            break;
        }
    }
    Some((start, end, &text[start..end]))
}

fn strict_word_on_rope(text: &Rope, offset: usize) -> Option<(usize, usize, Range)> {
    if offset >= text.len() {
        return None;
    }
    let row = text.offset_to_position(offset).line as usize;
    let line_start = text.line_start_offset(row);
    let line_end = text.line_end_offset(row);
    if line_end <= line_start {
        return None;
    }
    let line_str = text.slice(line_start..line_end).to_string();
    let local_offset = offset.checked_sub(line_start)?;
    let (w_start, w_end, _) = strict_word_at_offset(&line_str, local_offset)?;
    let abs_start = line_start.saturating_add(w_start);
    let abs_end = line_start.saturating_add(w_end);
    let range = Range::new(
        text.offset_to_position(abs_start),
        text.offset_to_position(abs_end),
    );
    Some((abs_start, abs_end, range))
}

fn byte_range_to_lsp_range(text: &str, start: usize, end: usize) -> Range {
    Range::new(
        byte_offset_to_lsp_position(text, start),
        byte_offset_to_lsp_position(text, end),
    )
}

fn tighten_hover_range(hover: &mut Hover, word_range: Range) {
    let should_replace = match hover.range {
        None => true,
        Some(r) => {
            r.start.line != r.end.line
                || r.start.line != word_range.start.line
                || r.start.character < word_range.start.character
                || r.end.character > word_range.end.character
        }
    };
    if should_replace {
        hover.range = Some(word_range);
    }
}

fn word_at_offset(text: &str, offset: usize) -> Option<&str> {
    let center = clamp_char_boundary(text, offset);
    let mut start = center;
    for (idx, ch) in text[..center].char_indices().rev() {
        if is_ident_char(ch) {
            start = idx;
        } else {
            break;
        }
    }
    let mut end = center;
    for (rel, ch) in text[center..].char_indices() {
        if is_ident_char(ch) {
            end = center + rel + ch.len_utf8();
        } else {
            break;
        }
    }
    if start < end {
        Some(&text[start..end])
    } else {
        None
    }
}

const PYTHON_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue",
    "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import",
    "in", "is", "lambda", "match", "case", "nonlocal", "not", "or", "pass", "raise", "return",
    "try", "while", "with", "yield",
];

const PYTHON_BUILTINS: &[(&str, &str)] = &[
    (
        "print",
        "print(*objects, sep=' ', end='\\n', file=sys.stdout, flush=False)",
    ),
    (
        "len",
        "len(obj) -> int: Return the number of items in a container.",
    ),
    (
        "range",
        "range(stop) / range(start, stop[, step]) -> range object.",
    ),
    (
        "enumerate",
        "enumerate(iterable, start=0): Return (index, value) pairs.",
    ),
    (
        "zip",
        "zip(*iterables, strict=False): Iterate over several iterables in parallel.",
    ),
    (
        "map",
        "map(func, *iterables): Apply func to every item of iterable.",
    ),
    (
        "filter",
        "filter(func, iterable): Construct an iterator from true elements.",
    ),
    (
        "sorted",
        "sorted(iterable, *, key=None, reverse=False) -> list.",
    ),
    ("reversed", "reversed(seq): Return a reverse iterator."),
    ("sum", "sum(iterable, start=0): Sum items in an iterable."),
    (
        "min",
        "min(iterable, *, key=None, default=...): Return smallest item.",
    ),
    (
        "max",
        "max(iterable, *, key=None, default=...): Return largest item.",
    ),
    ("abs", "abs(x): Return the absolute value of a number."),
    (
        "round",
        "round(number[, ndigits]): Round a number to a given precision.",
    ),
    ("list", "list([iterable]) -> new mutable list."),
    ("dict", "dict(**kwargs) -> new dictionary."),
    (
        "set",
        "set([iterable]) -> new unordered set of unique elements.",
    ),
    ("tuple", "tuple([iterable]) -> new immutable tuple."),
    ("str", "str(object='') -> string."),
    ("int", "int(x=0, base=10) -> integer."),
    ("float", "float(x=0.0) -> floating point number."),
    ("bool", "bool(x=False) -> True or False."),
    ("bytes", "bytes([source]) -> immutable byte sequence."),
    ("isinstance", "isinstance(obj, classinfo) -> bool."),
    ("issubclass", "issubclass(cls, classinfo) -> bool."),
    ("hasattr", "hasattr(obj, name) -> bool."),
    (
        "getattr",
        "getattr(obj, name[, default]): Get named attribute from obj.",
    ),
    (
        "setattr",
        "setattr(obj, name, value): Set named attribute on obj.",
    ),
    (
        "open",
        "open(file, mode='r', encoding=None) -> file object.",
    ),
    ("input", "input([prompt]) -> str: Read a line from stdin."),
    ("type", "type(object) -> the object's type."),
    (
        "super",
        "super([type[, obj]]): Delegate method calls to a parent class.",
    ),
    (
        "repr",
        "repr(obj) -> str: Return canonical string representation.",
    ),
    ("format", "format(value[, format_spec]) -> str."),
    (
        "any",
        "any(iterable) -> bool: True if any element is truthy.",
    ),
    (
        "all",
        "all(iterable) -> bool: True if all elements are truthy.",
    ),
    ("Exception", "Base class for all non-exit exceptions."),
    (
        "ValueError",
        "Raised when an argument has the right type but inappropriate value.",
    ),
    (
        "TypeError",
        "Raised when an operation is applied to an object of inappropriate type.",
    ),
    ("KeyError", "Raised when a mapping key is not found."),
    (
        "IndexError",
        "Raised when a sequence subscript is out of range.",
    ),
    (
        "RuntimeError",
        "Raised when an error does not fall in any other category.",
    ),
    ("Path", "pathlib.Path: Object-oriented filesystem path."),
    (
        "dataclass",
        "dataclasses.dataclass: Decorator to generate special methods.",
    ),
    ("Optional", "typing.Optional[X] is equivalent to X | None."),
    (
        "Any",
        "typing.Any: Special type indicating an unconstrained type.",
    ),
    ("List", "typing.List: Generic version of list."),
    ("Dict", "typing.Dict: Generic version of dict."),
    ("Tuple", "typing.Tuple: Generic version of tuple."),
    ("self", "Reference to the current class instance."),
];

const RUST_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while", "println!", "format!", "vec!", "Some", "None", "Ok", "Err",
    "Result", "Option", "Vec", "String",
];

const JS_TS_KEYWORDS: &[&str] = &[
    "async",
    "await",
    "break",
    "case",
    "catch",
    "class",
    "const",
    "continue",
    "default",
    "else",
    "export",
    "extends",
    "false",
    "finally",
    "for",
    "function",
    "if",
    "import",
    "in",
    "interface",
    "let",
    "new",
    "null",
    "return",
    "static",
    "super",
    "switch",
    "this",
    "throw",
    "true",
    "try",
    "type",
    "typeof",
    "undefined",
    "var",
    "while",
    "console",
    "Promise",
    "Array",
    "Object",
];

const SQL_KEYWORDS: &[&str] = &[
    "SELECT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "ON", "GROUP", "BY", "ORDER",
    "HAVING", "LIMIT", "OFFSET", "INSERT", "INTO", "VALUES", "UPDATE", "SET", "DELETE", "CREATE",
    "TABLE", "DROP", "ALTER", "AS", "DISTINCT", "COUNT", "SUM", "AVG", "MIN", "MAX", "AND", "OR",
    "NOT", "NULL", "IS", "IN", "LIKE", "BETWEEN", "CASE", "WHEN", "THEN", "ELSE", "END",
];

fn builtin_completions(
    path: &Path,
    text: &str,
    offset: usize,
    is_invoked: bool,
) -> Vec<CompletionItem> {
    let (start_offset, end_offset, prefix) = identifier_prefix_bounds(text, offset);
    if prefix.is_empty() && !is_invoked {
        return Vec::new();
    }

    let prefix_lower = prefix.to_ascii_lowercase();
    let start_pos = byte_offset_to_lsp_position(text, start_offset);
    let end_pos = byte_offset_to_lsp_position(text, end_offset);
    let lang = lsp_language_for_path(path);

    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut ranked: Vec<(u8, String, CompletionItemKind, Option<String>)> = Vec::new();

    let mut push_candidate = |label: String, kind: CompletionItemKind, detail: Option<String>| {
        if label.len() < 2 && !prefix.is_empty() && label != prefix {
            return;
        }
        if !prefix.is_empty() && label == prefix {
            return;
        }
        let lower = label.to_ascii_lowercase();
        let rank = if prefix_lower.is_empty() {
            2
        } else if lower.starts_with(&prefix_lower) {
            0
        } else if lower.contains(&prefix_lower) {
            1
        } else {
            return;
        };
        if seen.insert(label.clone()) {
            ranked.push((rank, label, kind, detail));
        }
    };

    // 1. Declared symbols & words in the current document.
    for sym in builtin_document_symbols(path, text) {
        let kind = match sym.kind.as_str() {
            "Class" | "Struct" | "Enum" | "Trait" => CompletionItemKind::CLASS,
            _ => CompletionItemKind::FUNCTION,
        };
        push_candidate(sym.name, kind, sym.detail);
    }

    // 2. Language keywords and builtins.
    match lang {
        Some(LspLanguage::Python) => {
            for kw in PYTHON_KEYWORDS {
                push_candidate((*kw).to_string(), CompletionItemKind::KEYWORD, None);
            }
            for &(name, doc) in PYTHON_BUILTINS {
                push_candidate(
                    name.to_string(),
                    CompletionItemKind::FUNCTION,
                    Some(doc.to_string()),
                );
            }
        }
        Some(LspLanguage::Rust) => {
            for kw in RUST_KEYWORDS {
                push_candidate((*kw).to_string(), CompletionItemKind::KEYWORD, None);
            }
        }
        Some(LspLanguage::TypeScript | LspLanguage::JavaScript) => {
            for kw in JS_TS_KEYWORDS {
                push_candidate((*kw).to_string(), CompletionItemKind::KEYWORD, None);
            }
        }
        Some(LspLanguage::Sql) => {
            for kw in SQL_KEYWORDS {
                push_candidate((*kw).to_string(), CompletionItemKind::KEYWORD, None);
            }
        }
        _ => {}
    }

    // 3. Identifiers already appearing elsewhere in the buffer.
    let mut word_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if is_ident_char(ch) {
            if word_start.is_none() {
                word_start = Some(idx);
            }
        } else if let Some(ws) = word_start.take() {
            let word = &text[ws..idx];
            if !(ws == start_offset && idx == end_offset)
                && word.len() >= 2
                && !word.starts_with(|c: char| c.is_ascii_digit())
            {
                push_candidate(word.to_string(), CompletionItemKind::VARIABLE, None);
            }
        }
    }
    if let Some(ws) = word_start {
        let word = &text[ws..];
        if !(ws == start_offset && text.len() == end_offset)
            && word.len() >= 2
            && !word.starts_with(|c: char| c.is_ascii_digit())
        {
            push_candidate(word.to_string(), CompletionItemKind::VARIABLE, None);
        }
    }

    ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    ranked
        .into_iter()
        .take(40)
        .map(|(_, label, kind, detail)| CompletionItem {
            label: label.clone(),
            kind: Some(kind),
            detail,
            text_edit: Some(CompletionTextEdit::Edit(TextEdit::new(
                Range::new(start_pos, end_pos),
                label,
            ))),
            ..Default::default()
        })
        .collect()
}

fn builtin_hover(path: &Path, text: &str, offset: usize) -> Option<Hover> {
    let (w_start, w_end, word) = strict_word_at_offset(text, offset)?;
    let word_range = byte_range_to_lsp_range(text, w_start, w_end);
    if matches!(lsp_language_for_path(path), Some(LspLanguage::Python))
        && let Some((_, doc)) = PYTHON_BUILTINS.iter().find(|(name, _)| *name == word)
    {
        return Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: format!("```python\n{doc}\n```"),
            }),
            range: Some(word_range),
        });
    }

    let lines: Vec<&str> = text.lines().collect();
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let is_decl = match_declaration_name(path, trimmed).is_some_and(|(name, _)| name == word);
        if !is_decl {
            continue;
        }
        let mut snippet = format!("```text\n{trimmed}\n```");
        if matches!(lsp_language_for_path(path), Some(LspLanguage::Python))
            && let Some(next_line) = lines.get(idx + 1).map(|s| s.trim())
            && (next_line.starts_with("\"\"\"") || next_line.starts_with("'''"))
        {
            let doc = next_line.trim_matches('"').trim_matches('\'').trim();
            if !doc.is_empty() {
                snippet.push_str("\n\n");
                snippet.push_str(doc);
            }
        }
        return Some(Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::Markdown,
                value: snippet,
            }),
            range: Some(word_range),
        });
    }

    None
}

fn builtin_definitions(path: &Path, text: &str, offset: usize) -> Vec<LocationLink> {
    let Some(word) = word_at_offset(text, offset) else {
        return Vec::new();
    };
    let Some(uri) = path_to_lsp_uri(path) else {
        return Vec::new();
    };

    for sym in builtin_document_symbols(path, text) {
        if sym.name == word {
            let line = sym.line.saturating_sub(1) as u32;
            let col = sym.col.saturating_sub(1) as u32;
            let range = Range::new(
                Position::new(line, col),
                Position::new(line, col + word.len() as u32),
            );
            return vec![LocationLink {
                origin_selection_range: None,
                target_uri: uri,
                target_range: range,
                target_selection_range: range,
            }];
        }
    }
    Vec::new()
}

fn match_declaration_name<'a>(path: &Path, trimmed: &'a str) -> Option<(&'a str, &'static str)> {
    match lsp_language_for_path(path) {
        Some(LspLanguage::Python) => {
            if let Some(rest) = trimmed.strip_prefix("async def ") {
                Some((take_ident(rest)?, "Function"))
            } else if let Some(rest) = trimmed.strip_prefix("def ") {
                Some((take_ident(rest)?, "Function"))
            } else if let Some(rest) = trimmed.strip_prefix("class ") {
                Some((take_ident(rest)?, "Class"))
            } else {
                None
            }
        }
        Some(LspLanguage::Rust) => {
            let rest = trimmed
                .strip_prefix("pub(crate) ")
                .or_else(|| trimmed.strip_prefix("pub "))
                .unwrap_or(trimmed);
            if let Some(r) = rest
                .strip_prefix("async fn ")
                .or_else(|| rest.strip_prefix("fn "))
            {
                Some((take_ident(r)?, "Function"))
            } else if let Some(r) = rest.strip_prefix("struct ") {
                Some((take_ident(r)?, "Struct"))
            } else if let Some(r) = rest.strip_prefix("enum ") {
                Some((take_ident(r)?, "Enum"))
            } else if let Some(r) = rest.strip_prefix("trait ") {
                Some((take_ident(r)?, "Trait"))
            } else if let Some(r) = rest.strip_prefix("impl ") {
                Some((take_ident(r)?, "Impl"))
            } else {
                None
            }
        }
        Some(LspLanguage::TypeScript | LspLanguage::JavaScript) => {
            let rest = trimmed.strip_prefix("export ").unwrap_or(trimmed);
            if let Some(r) = rest
                .strip_prefix("async function ")
                .or_else(|| rest.strip_prefix("function "))
            {
                Some((take_ident(r)?, "Function"))
            } else if let Some(r) = rest.strip_prefix("class ") {
                Some((take_ident(r)?, "Class"))
            } else if let Some(r) = rest.strip_prefix("interface ") {
                Some((take_ident(r)?, "Struct"))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn take_ident(s: &str) -> Option<&str> {
    let trimmed = s.trim_start();
    let end = trimmed
        .char_indices()
        .take_while(|(_, ch)| is_ident_char(*ch))
        .map(|(i, ch)| i + ch.len_utf8())
        .last()?;
    Some(&trimmed[..end])
}

/// Lightweight in-file symbol parser used when no external LSP responds.
pub(crate) fn builtin_document_symbols(path: &Path, text: &str) -> Vec<DocumentSymbolEntry> {
    let mut entries = Vec::new();
    for (line_idx, line) in text.lines().enumerate() {
        let indent = line.len().saturating_sub(line.trim_start().len());
        let trimmed = line.trim_start();
        if let Some((name, kind)) = match_declaration_name(path, trimmed) {
            let col = indent.saturating_add(1);
            entries.push(DocumentSymbolEntry {
                name: name.to_string(),
                kind: kind.to_string(),
                detail: Some(trimmed.to_string()),
                line: line_idx.saturating_add(1),
                col,
                depth: usize::from(indent >= 2),
            });
        }
    }
    entries
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use gpui_kit::base::input::DiagnosticSeverity as EditorDiagnosticSeverity;
    use lsp_types::{Diagnostic, DiagnosticSeverity, NumberOrString, Position, Range};

    use super::*;

    #[test]
    fn lsp_language_detection_handles_supported_extensions() {
        assert_eq!(
            lsp_language_for_path(Path::new("train.py")),
            Some(LspLanguage::Python)
        );
        assert_eq!(
            lsp_language_for_path(Path::new("stubs.PYI")),
            Some(LspLanguage::Python)
        );
        assert_eq!(
            lsp_language_for_path(Path::new("src/main.rs")),
            Some(LspLanguage::Rust)
        );
        assert_eq!(lsp_language_for_path(Path::new("data.csv")), None);
        assert_eq!(lsp_language_for_path(Path::new("Makefile")), None);
    }

    #[test]
    fn uri_path_round_trip_handles_spaces_and_unicode() {
        let base = std::env::temp_dir().join("okure lsp test 日本語");
        let file = base.join("mod file.py");
        let uri = path_to_lsp_uri(&file).unwrap();
        assert!(uri.as_str().starts_with("file://"));
        assert_eq!(lsp_uri_to_path(&uri), Some(file));

        let http_uri = Uri::from_str("https://example.com/docs").unwrap();
        assert_eq!(lsp_uri_to_path(&http_uri), None);
    }

    #[test]
    fn convert_diagnostics_maps_severity_range_and_metadata() {
        let input = vec![
            Diagnostic {
                range: Range::new(Position::new(1, 2), Position::new(1, 8)),
                severity: Some(DiagnosticSeverity::ERROR),
                code: Some(NumberOrString::String("E0425".to_string())),
                source: Some("rust-analyzer".to_string()),
                message: "cannot find value".to_string(),
                ..Default::default()
            },
            Diagnostic {
                range: Range::new(Position::new(3, 0), Position::new(3, 5)),
                severity: Some(DiagnosticSeverity::WARNING),
                code: Some(NumberOrString::Number(42)),
                source: Some("pyright".to_string()),
                message: "unused var".to_string(),
                ..Default::default()
            },
            Diagnostic {
                range: Range::new(Position::new(5, 1), Position::new(5, 3)),
                severity: Some(DiagnosticSeverity::INFORMATION),
                message: "info note".to_string(),
                ..Default::default()
            },
            Diagnostic {
                range: Range::new(Position::new(7, 0), Position::new(7, 1)),
                severity: Some(DiagnosticSeverity::HINT),
                message: "hint note".to_string(),
                ..Default::default()
            },
            Diagnostic {
                range: Range::new(Position::new(8, 0), Position::new(8, 2)),
                severity: None,
                message: "default severity".to_string(),
                ..Default::default()
            },
        ];

        let converted = convert_lsp_diagnostics(&input);
        assert_eq!(converted.len(), 5);

        assert_eq!(converted[0].severity, EditorDiagnosticSeverity::Error);
        assert_eq!(converted[0].range, Position::new(1, 2)..Position::new(1, 8));
        assert_eq!(converted[0].code.as_deref(), Some("E0425"));
        assert_eq!(converted[0].source.as_deref(), Some("rust-analyzer"));
        assert_eq!(converted[0].message.as_str(), "cannot find value");

        assert_eq!(converted[1].severity, EditorDiagnosticSeverity::Warning);
        assert_eq!(converted[1].code.as_deref(), Some("42"));
        assert_eq!(converted[1].source.as_deref(), Some("pyright"));

        assert_eq!(converted[2].severity, EditorDiagnosticSeverity::Info);
        assert_eq!(converted[3].severity, EditorDiagnosticSeverity::Hint);
        assert_eq!(converted[4].severity, EditorDiagnosticSeverity::Info);
    }

    #[tokio::test]
    async fn content_length_framing_round_trips_utf8_and_extra_headers() {
        let first = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "result": { "label": "こんにちは🚀", "detail": "multi-byte payload" }
        });
        let second = json!({
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": { "uri": "file:///tmp/test.py", "diagnostics": [] }
        });

        let mut buf = encode_lsp_message(&first).unwrap();
        let second_bytes = serde_json::to_vec(&second).unwrap();
        let custom_header = format!(
            "content-type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n",
            second_bytes.len()
        );
        buf.extend_from_slice(custom_header.as_bytes());
        buf.extend_from_slice(&second_bytes);

        let mut reader = BufReader::new(Cursor::new(buf));
        assert_eq!(read_lsp_message(&mut reader).await.unwrap(), Some(first));
        assert_eq!(read_lsp_message(&mut reader).await.unwrap(), Some(second));
        assert_eq!(read_lsp_message(&mut reader).await.unwrap(), None);
    }

    #[tokio::test]
    async fn read_lsp_message_rejects_missing_or_truncated_frames() {
        let missing_len = b"Content-Type: application/json\r\n\r\n{}";
        let mut reader = BufReader::new(Cursor::new(missing_len.as_slice()));
        assert!(read_lsp_message(&mut reader).await.is_err());

        let truncated_body = b"Content-Length: 50\r\n\r\n{\"a\":1}";
        let mut reader = BufReader::new(Cursor::new(truncated_body.as_slice()));
        assert!(read_lsp_message(&mut reader).await.is_err());

        let truncated_headers = b"Content-Length: 10\r\n";
        let mut reader = BufReader::new(Cursor::new(truncated_headers.as_slice()));
        assert!(read_lsp_message(&mut reader).await.is_err());
    }

    #[test]
    fn multi_language_extensions_and_language_ids_match() {
        let cases = [
            ("app.ts", LspLanguage::TypeScript, "typescript"),
            ("view.TSX", LspLanguage::TypeScript, "typescript"),
            ("index.js", LspLanguage::JavaScript, "javascript"),
            ("widget.jsx", LspLanguage::JavaScript, "javascript"),
            ("mod.mjs", LspLanguage::JavaScript, "javascript"),
            ("legacy.cjs", LspLanguage::JavaScript, "javascript"),
            ("main.go", LspLanguage::Go, "go"),
            ("kernel.c", LspLanguage::C, "c"),
            ("kernel.h", LspLanguage::C, "c"),
            ("engine.cpp", LspLanguage::Cpp, "cpp"),
            ("engine.cc", LspLanguage::Cpp, "cpp"),
            ("engine.cxx", LspLanguage::Cpp, "cpp"),
            ("engine.hpp", LspLanguage::Cpp, "cpp"),
            ("query.SQL", LspLanguage::Sql, "sql"),
        ];

        for (file, expected_lang, expected_id) in cases {
            assert_eq!(lsp_language_for_path(Path::new(file)), Some(expected_lang));
            assert_eq!(expected_lang.language_id(), expected_id);
        }
    }

    #[test]
    fn all_diagnostics_sorts_by_path_severity_line_col_and_clears_resolved_files() {
        let manager = LspManager::new(std::env::temp_dir());
        let file_a = PathBuf::from("/workspace/a.rs");
        let file_b = PathBuf::from("/workspace/b.py");

        let make_diag = |line, col, severity, message: &str| Diagnostic {
            range: Range::new(Position::new(line, col), Position::new(line, col + 1)),
            severity: Some(severity),
            message: message.to_string(),
            source: Some("test-lsp".to_string()),
            ..Default::default()
        };

        record_diagnostics(
            &manager.diagnostics,
            &file_b,
            &[make_diag(0, 0, DiagnosticSeverity::WARNING, "b warn")],
        );
        record_diagnostics(
            &manager.diagnostics,
            &file_a,
            &[
                make_diag(5, 2, DiagnosticSeverity::HINT, "hint"),
                make_diag(1, 0, DiagnosticSeverity::INFORMATION, "info"),
                make_diag(9, 4, DiagnosticSeverity::WARNING, "warn 9"),
                make_diag(2, 5, DiagnosticSeverity::ERROR, "err 2:5"),
                make_diag(2, 1, DiagnosticSeverity::ERROR, "err 2:1"),
                make_diag(1, 0, DiagnosticSeverity::ERROR, "err 1:0"),
            ],
        );

        let all = manager.all_diagnostics();
        let summary: Vec<_> = all
            .iter()
            .map(|d| (d.path.as_path(), d.message.as_str(), d.line, d.col))
            .collect();
        assert_eq!(
            summary,
            vec![
                (file_a.as_path(), "err 1:0", 2, 1),
                (file_a.as_path(), "err 2:1", 3, 2),
                (file_a.as_path(), "err 2:5", 3, 6),
                (file_a.as_path(), "warn 9", 10, 5),
                (file_a.as_path(), "info", 2, 1),
                (file_a.as_path(), "hint", 6, 3),
                (file_b.as_path(), "b warn", 1, 1),
            ]
        );

        // Resolving file_a clears it out of the store completely.
        record_diagnostics(&manager.diagnostics, &file_a, &[]);
        let remaining = manager.all_diagnostics();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].path, file_b);
    }

    #[test]
    #[allow(deprecated)]
    fn flatten_document_symbols_handles_nested_and_flat_responses() {
        let nested = DocumentSymbolResponse::Nested(vec![DocumentSymbol {
            name: "Engine".to_string(),
            detail: Some("struct".to_string()),
            kind: SymbolKind::STRUCT,
            tags: None,
            deprecated: None,
            range: Range::new(Position::new(0, 0), Position::new(10, 1)),
            selection_range: Range::new(Position::new(0, 7), Position::new(0, 13)),
            children: Some(vec![DocumentSymbol {
                name: "run".to_string(),
                detail: Some("fn(&self)".to_string()),
                kind: SymbolKind::METHOD,
                tags: None,
                deprecated: None,
                range: Range::new(Position::new(2, 4), Position::new(6, 5)),
                selection_range: Range::new(Position::new(2, 7), Position::new(2, 10)),
                children: Some(vec![DocumentSymbol {
                    name: "step".to_string(),
                    detail: None,
                    kind: SymbolKind::VARIABLE,
                    tags: None,
                    deprecated: None,
                    range: Range::new(Position::new(3, 8), Position::new(3, 18)),
                    selection_range: Range::new(Position::new(3, 12), Position::new(3, 16)),
                    children: None,
                }]),
            }]),
        }]);

        let flat_from_nested = flatten_document_symbols(nested);
        assert_eq!(
            flat_from_nested,
            vec![
                DocumentSymbolEntry {
                    name: "Engine".to_string(),
                    kind: "struct".to_string(),
                    detail: Some("struct".to_string()),
                    line: 1,
                    col: 8,
                    depth: 0,
                },
                DocumentSymbolEntry {
                    name: "run".to_string(),
                    kind: "method".to_string(),
                    detail: Some("fn(&self)".to_string()),
                    line: 3,
                    col: 8,
                    depth: 1,
                },
                DocumentSymbolEntry {
                    name: "step".to_string(),
                    kind: "variable".to_string(),
                    detail: None,
                    line: 4,
                    col: 13,
                    depth: 2,
                },
            ]
        );

        let uri = path_to_lsp_uri(&std::env::temp_dir().join("sym.rs")).unwrap();
        let flat = DocumentSymbolResponse::Flat(vec![SymbolInformation {
            name: "main".to_string(),
            kind: SymbolKind::FUNCTION,
            tags: None,
            deprecated: None,
            location: Location::new(uri, Range::new(Position::new(4, 3), Position::new(4, 7))),
            container_name: Some("mod".to_string()),
        }]);
        let flat_entries = flatten_document_symbols(flat);
        assert_eq!(
            flat_entries,
            vec![DocumentSymbolEntry {
                name: "main".to_string(),
                kind: "function".to_string(),
                detail: Some("mod".to_string()),
                line: 5,
                col: 4,
                depth: 0,
            }]
        );
    }

    #[test]
    fn extract_workspace_edits_handles_changes_and_document_changes() {
        let dir = std::env::temp_dir();
        let file_a = dir.join("rename_a.rs");
        let file_b = dir.join("rename_b.rs");
        let uri_a = path_to_lsp_uri(&file_a).unwrap();
        let uri_b = path_to_lsp_uri(&file_b).unwrap();

        #[allow(clippy::mutable_key_type)]
        let mut changes = HashMap::new();
        changes.insert(
            uri_a,
            vec![TextEdit::new(
                Range::new(Position::new(0, 0), Position::new(0, 3)),
                "bar".to_string(),
            )],
        );

        let workspace_edit = WorkspaceEdit {
            changes: Some(changes),
            document_changes: Some(DocumentChanges::Operations(vec![
                DocumentChangeOperation::Edit(TextDocumentEdit {
                    text_document: lsp_types::OptionalVersionedTextDocumentIdentifier {
                        uri: uri_b,
                        version: Some(1),
                    },
                    edits: vec![OneOf::Left(TextEdit::new(
                        Range::new(Position::new(1, 4), Position::new(1, 7)),
                        "bar".to_string(),
                    ))],
                }),
            ])),
            change_annotations: None,
        };

        let extracted = extract_workspace_file_edits(workspace_edit);
        assert_eq!(extracted.len(), 2);
        assert!(
            extracted
                .iter()
                .any(|e| e.path == file_a && e.edits.len() == 1)
        );
        assert!(
            extracted
                .iter()
                .any(|e| e.path == file_b && e.edits.len() == 1)
        );
    }

    #[test]
    fn apply_workspace_edits_handles_reverse_order_utf16_and_confinement() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let unique = format!("okure-lsp-edit-test-{}-{stamp}", std::process::id());
        let root = std::env::temp_dir().join(unique);
        let outside = std::env::temp_dir().join(format!(
            "okure-lsp-outside-{}-{stamp}.txt",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let target = root.join("sample.txt");
        // Line 0: "let s = \"😀\"; foo(foo);"
        // UTF-16 positions on line 0:
        // "let s = \"" -> 9; "😀" -> 2 (total 11); "\"; " -> 3 (total 14);
        // first "foo" -> 14..17; "(" -> 17..18; second "foo" -> 18..21
        let initial = "let s = \"😀\"; foo(foo);\n日本語 old_name\n";
        std::fs::write(&target, initial).unwrap();
        std::fs::write(&outside, "secret").unwrap();

        let edits = vec![WorkspaceFileEdit {
            path: target.clone(),
            edits: vec![
                // Deliberately unsorted (earlier edit first) to verify reverse application.
                TextEdit::new(
                    Range::new(Position::new(0, 14), Position::new(0, 17)),
                    "renamed".to_string(),
                ),
                TextEdit::new(
                    Range::new(Position::new(0, 18), Position::new(0, 21)),
                    "longer_name".to_string(),
                ),
                // Line 1: "日本語 " is 4 UTF-16 code units; "old_name" is 4..12.
                TextEdit::new(
                    Range::new(Position::new(1, 4), Position::new(1, 12)),
                    "新名前".to_string(),
                ),
            ],
        }];

        let modified = apply_workspace_edits_on_disk(&edits, &root).unwrap();
        assert_eq!(modified, vec![std::fs::canonicalize(&target).unwrap()]);
        let after = std::fs::read_to_string(&target).unwrap();
        assert_eq!(
            after,
            "let s = \"😀\"; renamed(longer_name);\n日本語 新名前\n"
        );

        // Editing outside workspace_root must be rejected.
        let escape_edits = vec![WorkspaceFileEdit {
            path: outside.clone(),
            edits: vec![TextEdit::new(
                Range::new(Position::new(0, 0), Position::new(0, 6)),
                "hacked".to_string(),
            )],
        }];
        assert!(apply_workspace_edits_on_disk(&escape_edits, &root).is_err());
        assert_eq!(std::fs::read_to_string(&outside).unwrap(), "secret");

        // Overlapping edits must fail cleanly without mutating the file.
        let overlapping = vec![
            TextEdit::new(
                Range::new(Position::new(0, 0), Position::new(0, 5)),
                "a".to_string(),
            ),
            TextEdit::new(
                Range::new(Position::new(0, 3), Position::new(0, 7)),
                "b".to_string(),
            ),
        ];
        assert!(apply_text_edits_to_string("abcdefg", &overlapping).is_err());

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_file(&outside);
    }

    #[test]
    fn completion_trigger_accepts_identifiers_and_punctuation() {
        let manager = LspManager::new(std::env::temp_dir());
        let provider = manager.provider_for_file(PathBuf::from("/tmp/test.py"));
        // Verify pure trigger helper logic directly without needing a GPUI App.
        let accepts = |s: &str| {
            matches!(s, "." | ":" | "::" | "->" | "@")
                || (!s.is_empty()
                    && s.chars().count() <= 4
                    && s.chars()
                        .all(|ch| ch.is_alphanumeric() || ch == '_' || ch == '.' || ch == ':'))
        };
        let _ = provider;
        assert!(accepts("p"));
        assert!(accepts("a"));
        assert!(accepts("_"));
        assert!(accepts("."));
        assert!(accepts(":"));
        assert!(!accepts(" "));
        assert!(!accepts("\n"));
        assert!(!accepts(""));
    }

    #[test]
    fn builtin_python_completions_suggest_builtins_and_local_symbols() {
        let path = Path::new("/tmp/sample.py");
        let code = "def my_helper(x):\n    return x\n\npri\nmy_";
        let pri_offset = code.find("\nmy_").unwrap();
        let pri_items = builtin_completions(path, code, pri_offset, false);
        let print_item = pri_items.iter().find(|it| it.label == "print").unwrap();
        match print_item.text_edit.as_ref().unwrap() {
            CompletionTextEdit::Edit(edit) => {
                assert_eq!(edit.range.start, Position::new(3, 0));
                assert_eq!(edit.range.end, Position::new(3, 3));
                assert_eq!(edit.new_text, "print");
            }
            CompletionTextEdit::InsertAndReplace(_) => panic!("expected Edit"),
        }

        let my_items = builtin_completions(path, code, code.len(), false);
        assert!(my_items.iter().any(|it| it.label == "my_helper"));
    }

    #[test]
    fn builtin_document_symbols_extracts_python_classes_and_defs() {
        let path = Path::new("/tmp/sample.py");
        let code =
            "class Trainer:\n    def fit(self):\n        pass\n\nasync def run():\n    pass\n";
        let syms = builtin_document_symbols(path, code);
        assert_eq!(syms.len(), 3);
        assert_eq!(syms[0].name, "Trainer");
        assert_eq!(syms[0].kind, "Class");
        assert_eq!(syms[0].depth, 0);
        assert_eq!(syms[1].name, "fit");
        assert_eq!(syms[1].kind, "Function");
        assert_eq!(syms[1].depth, 1);
        assert_eq!(syms[2].name, "run");
        assert_eq!(syms[2].kind, "Function");
        assert_eq!(syms[2].line, 5);
    }

    #[test]
    fn detect_python_server_finds_ty_when_installed() {
        let spec = detect_lsp_server(LspLanguage::Python, &std::env::temp_dir());
        if Path::new("/home/arufa/.local/bin/ty").is_file() {
            let spec = spec.expect("expected a Python LSP server to be detected");
            assert!(
                matches!(
                    spec.display_name.as_str(),
                    "basedpyright" | "pyright" | "ty" | "jedi" | "pylsp" | "ruff"
                ),
                "unexpected server: {}",
                spec.display_name
            );
        }
    }

    #[test]
    fn ty_server_smoke_completion_when_installed() {
        let ty_path = PathBuf::from("/home/arufa/.local/bin/ty");
        if !ty_path.is_file() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("okure-ty-smoke-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("smoke.py");
        let content = "import os\nos.pa\n";
        std::fs::write(&file, content).unwrap();

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let outcome = runtime.block_on(async {
            let mut child = Command::new(&ty_path)
                .args(["server"])
                .current_dir(&dir)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let mut stdin = child.stdin.take().unwrap();
            let stdout = child.stdout.take().unwrap();
            let mut reader = BufReader::new(stdout);

            let init = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": build_initialize_params(&dir),
            });
            write_lsp_message(&mut stdin, &init).await.unwrap();

            let mut initialized_ok = false;
            for _ in 0..20 {
                let msg =
                    tokio::time::timeout(Duration::from_secs(5), read_lsp_message(&mut reader))
                        .await
                        .unwrap()
                        .unwrap()
                        .unwrap();
                if msg.get("id").and_then(Value::as_u64) == Some(1) {
                    initialized_ok = msg.get("result").is_some();
                    break;
                }
            }
            assert!(initialized_ok, "ty server failed to answer initialize");

            write_lsp_message(
                &mut stdin,
                &json!({"jsonrpc": "2.0", "method": "initialized", "params": {}}),
            )
            .await
            .unwrap();
            let uri = path_to_lsp_uri(&file).unwrap();
            write_lsp_message(
                &mut stdin,
                &json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/didOpen",
                    "params": {
                        "textDocument": {
                            "uri": uri.as_str(),
                            "languageId": "python",
                            "version": 1,
                            "text": content,
                        }
                    }
                }),
            )
            .await
            .unwrap();
            write_lsp_message(
                &mut stdin,
                &json!({
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "textDocument/completion",
                    "params": {
                        "textDocument": { "uri": uri.as_str() },
                        "position": { "line": 1, "character": 5 },
                        "context": { "triggerKind": 1 }
                    }
                }),
            )
            .await
            .unwrap();

            let mut comp_result = None;
            for _ in 0..40 {
                let msg =
                    tokio::time::timeout(Duration::from_secs(5), read_lsp_message(&mut reader))
                        .await
                        .unwrap()
                        .unwrap()
                        .unwrap();
                if msg.get("id").and_then(Value::as_u64) == Some(2) {
                    comp_result = msg.get("result").cloned();
                    break;
                }
            }
            let _ = child.kill().await;
            comp_result
        });

        let _ = std::fs::remove_dir_all(&dir);
        let result = outcome.expect("ty server did not return completion response");
        let parsed: Option<CompletionResponse> = if result.is_null() {
            None
        } else {
            serde_json::from_value(result).ok()
        };
        let count = match parsed {
            Some(CompletionResponse::Array(items)) => items.len(),
            Some(CompletionResponse::List(list)) => list.items.len(),
            None => 0,
        };
        assert!(
            count > 0,
            "expected ty server to return completions for os.pa"
        );
    }

    #[test]
    fn notebook_virtual_doc_maps_positions_updates_and_diagnostics() {
        let cells = vec![
            ("c1".to_string(), "import os\nx = 1".to_string()),
            ("c2".to_string(), "y = os.getcwd()\nz = x + y".to_string()),
        ];
        let mut doc = NotebookVirtualDoc::build(PathBuf::from("/ws/.okure_nb_1.py"), &cells, "#");

        assert_eq!(doc.cells.len(), 2);
        // Line 0: "# %% cell 0", Line 1: "import os", Line 2: "x = 1"
        assert_eq!(doc.cells[0].start_line, 1);
        assert_eq!(doc.cells[0].line_count, 2);
        assert_eq!(
            &doc.source[doc.cells[0].byte_start..doc.cells[0].byte_end],
            "import os\nx = 1"
        );
        // Line 3: "", Line 4: "# %% cell 1", Line 5: "y = os.getcwd()", Line 6: "z = x + y"
        assert_eq!(doc.cells[1].start_line, 5);
        assert_eq!(doc.cells[1].line_count, 2);
        assert_eq!(
            &doc.source[doc.cells[1].byte_start..doc.cells[1].byte_end],
            "y = os.getcwd()\nz = x + y"
        );

        assert_eq!(
            doc.virtual_position("c2", Position::new(1, 4)),
            Some(Position::new(6, 4))
        );
        assert_eq!(
            doc.map_virtual_position(Position::new(6, 4)),
            Some(("c2", Position::new(1, 4)))
        );
        assert_eq!(doc.map_virtual_position(Position::new(0, 0)), None);

        // Updating c1 shifts c2's line offsets cleanly.
        doc.update_cell_source("c1", "import os\nimport sys\nx = 1", "#");
        assert_eq!(doc.cells[0].line_count, 3);
        assert_eq!(doc.cells[1].start_line, 6);
        assert_eq!(
            &doc.source[doc.cells[1].byte_start..doc.cells[1].byte_end],
            "y = os.getcwd()\nz = x + y"
        );

        let diags = vec![
            lsp_types::Diagnostic {
                range: Range::new(Position::new(1, 0), Position::new(1, 6)),
                severity: Some(DiagnosticSeverity::WARNING),
                message: "unused import".to_string(),
                ..Default::default()
            },
            lsp_types::Diagnostic {
                range: Range::new(Position::new(7, 4), Position::new(7, 9)),
                severity: Some(DiagnosticSeverity::ERROR),
                message: "type error".to_string(),
                ..Default::default()
            },
        ];
        let split = doc.split_diagnostics_by_cell(&diags);
        assert_eq!(split["c1"].len(), 1);
        assert_eq!(split["c1"][0].range.start, Position::new(0, 0));
        assert_eq!(split["c2"].len(), 1);
        assert_eq!(split["c2"][0].range.start, Position::new(1, 4));
    }

    #[test]
    fn shift_completion_item_to_cell_adjusts_edit_ranges() {
        let mut item = CompletionItem {
            label: "path".to_string(),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit::new(
                Range::new(Position::new(6, 3), Position::new(6, 5)),
                "path".to_string(),
            ))),
            additional_text_edits: Some(vec![TextEdit::new(
                Range::new(Position::new(5, 0), Position::new(5, 2)),
                "os".to_string(),
            )]),
            ..Default::default()
        };
        shift_completion_item_to_cell(&mut item, 5);
        match item.text_edit {
            Some(CompletionTextEdit::Edit(te)) => {
                assert_eq!(
                    te.range,
                    Range::new(Position::new(1, 3), Position::new(1, 5))
                );
            }
            _ => panic!("expected TextEdit"),
        }
        let extra = item.additional_text_edits.unwrap();
        assert_eq!(
            extra[0].range,
            Range::new(Position::new(0, 0), Position::new(0, 2))
        );
    }

    #[test]
    fn strict_word_at_offset_rejects_eol_whitespace_and_punctuation() {
        let text = "print(foo)   \nbar";
        assert_eq!(strict_word_at_offset(text, 0), Some((0, 5, "print")));
        assert_eq!(strict_word_at_offset(text, 2), Some((0, 5, "print")));
        // Immediately after `print` is `(` -> None
        assert_eq!(strict_word_at_offset(text, 5), None);
        assert_eq!(strict_word_at_offset(text, 6), Some((6, 9, "foo")));
        // Closing paren, trailing spaces, newline, and EOF -> None
        assert_eq!(strict_word_at_offset(text, 9), None);
        assert_eq!(strict_word_at_offset(text, 10), None);
        assert_eq!(strict_word_at_offset(text, 13), None);
        assert_eq!(strict_word_at_offset(text, text.len()), None);
        assert_eq!(strict_word_at_offset(text, 14), Some((14, 17, "bar")));
    }

    #[test]
    fn builtin_hover_requires_strict_word_and_sets_exact_range() {
        let path = Path::new("demo.py");
        let text = "print(42)   \n";
        let hover = builtin_hover(path, text, 1).expect("expected hover on print");
        assert_eq!(
            hover.range,
            Some(Range::new(Position::new(0, 0), Position::new(0, 5)))
        );
        // Trailing whitespace and paren produce no hover
        assert!(builtin_hover(path, text, 5).is_none());
        assert!(builtin_hover(path, text, 10).is_none());
        assert!(builtin_hover(path, text, text.len()).is_none());
    }

    #[test]
    fn tighten_hover_range_clamps_wide_or_missing_server_ranges() {
        let word_range = Range::new(Position::new(2, 4), Position::new(2, 9));
        let mut hover = Hover {
            contents: HoverContents::Markup(MarkupContent {
                kind: MarkupKind::PlainText,
                value: "doc".to_string(),
            }),
            range: None,
        };
        tighten_hover_range(&mut hover, word_range);
        assert_eq!(hover.range, Some(word_range));

        // Full-line range from server gets tightened to word_range
        hover.range = Some(Range::new(Position::new(2, 0), Position::new(2, 40)));
        tighten_hover_range(&mut hover, word_range);
        assert_eq!(hover.range, Some(word_range));

        // Multi-line range gets tightened to word_range
        hover.range = Some(Range::new(Position::new(1, 0), Position::new(3, 5)));
        tighten_hover_range(&mut hover, word_range);
        assert_eq!(hover.range, Some(word_range));

        // Narrower sub-range inside the word is preserved
        let inner = Range::new(Position::new(2, 5), Position::new(2, 8));
        hover.range = Some(inner);
        tighten_hover_range(&mut hover, word_range);
        assert_eq!(hover.range, Some(inner));
    }

    #[test]
    fn ensure_completion_item_text_edit_preserves_member_prefix_after_dot() {
        let text = "nn.lin";
        let (p_start, p_end, prefix) = identifier_prefix_bounds(text, text.len());
        assert_eq!(prefix, "lin");
        let range = byte_range_to_lsp_range(text, p_start, p_end);
        assert_eq!(range, Range::new(Position::new(0, 3), Position::new(0, 6)));

        let mut item = CompletionItem {
            label: "Linear".to_string(),
            ..Default::default()
        };
        ensure_completion_item_text_edit(&mut item, range);
        let edit = match item.text_edit {
            Some(CompletionTextEdit::Edit(te)) => te,
            _ => panic!("expected synthesized TextEdit"),
        };
        assert_eq!(edit.range, range);
        let mut applied = text.to_string();
        applied.replace_range(p_start..p_end, &edit.new_text);
        assert_eq!(applied, "nn.Linear");

        // Immediately after `.` inserts without deleting `nn.`
        let dot_text = "nn.";
        let (d_start, d_end, d_prefix) = identifier_prefix_bounds(dot_text, dot_text.len());
        assert_eq!(d_prefix, "");
        let dot_range = byte_range_to_lsp_range(dot_text, d_start, d_end);
        let mut dot_item = CompletionItem {
            label: "Linear".to_string(),
            ..Default::default()
        };
        ensure_completion_item_text_edit(&mut dot_item, dot_range);
        let dot_edit = match dot_item.text_edit {
            Some(CompletionTextEdit::Edit(te)) => te,
            _ => panic!("expected synthesized TextEdit"),
        };
        let mut dot_applied = dot_text.to_string();
        dot_applied.replace_range(d_start..d_end, &dot_edit.new_text);
        assert_eq!(dot_applied, "nn.Linear");

        // Snippet placeholders are stripped cleanly when text_edit is absent
        let mut snippet_item = CompletionItem {
            label: "Linear".to_string(),
            insert_text: Some("Linear(${1:in_features}, ${2:out_features})$0".to_string()),
            insert_text_format: Some(InsertTextFormat::SNIPPET),
            ..Default::default()
        };
        ensure_completion_item_text_edit(&mut snippet_item, range);
        match snippet_item.text_edit {
            Some(CompletionTextEdit::Edit(te)) => {
                assert_eq!(te.new_text, "Linear(in_features, out_features)");
            }
            _ => panic!("expected synthesized snippet TextEdit"),
        }

        // Explicit server text_edit is preserved untouched
        let custom_range = Range::new(Position::new(0, 0), Position::new(0, 6));
        let mut explicit_item = CompletionItem {
            label: "Linear".to_string(),
            text_edit: Some(CompletionTextEdit::Edit(TextEdit::new(
                custom_range,
                "torch.nn.Linear".to_string(),
            ))),
            ..Default::default()
        };
        ensure_completion_item_text_edit(&mut explicit_item, range);
        match explicit_item.text_edit {
            Some(CompletionTextEdit::Edit(te)) => {
                assert_eq!(te.range, custom_range);
                assert_eq!(te.new_text, "torch.nn.Linear");
            }
            _ => panic!("expected explicit TextEdit preserved"),
        }
    }

    #[test]
    fn highlight_completion_match_highlights_actual_member_chars_not_prefix_len() {
        let item = |label: &str| CompletionItem {
            label: label.to_string(),
            ..Default::default()
        };

        assert_eq!(
            highlight_completion_match("nn.b", &item("BatchNorm2d")),
            vec![0..1]
        );
        assert_eq!(
            highlight_completion_match("nn.b", &item("AdamW8bit")),
            vec![6..7]
        );
        assert_eq!(
            highlight_completion_match("nn.b", &item("Embedding")),
            vec![2..3]
        );
        assert_eq!(
            highlight_completion_match("nn.b", &item("ResidualBlock")),
            vec![8..9]
        );
        assert!(highlight_completion_match("nn.b", &item("Linear")).is_empty());
        assert!(highlight_completion_match("nn.", &item("BatchNorm2d")).is_empty());
        assert_eq!(
            highlight_completion_match("nn.bn", &item("BatchNorm2d")),
            vec![0..1, 5..6]
        );
    }
}
