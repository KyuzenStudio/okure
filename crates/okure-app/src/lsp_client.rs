//! Pure-Rust LSP JSON-RPC stdio client and `gpui_kit` editor provider bridge.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::rc::Rc;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, anyhow};
use gpui_kit::base::input::Diagnostic as EditorDiagnostic;
use gpui_kit::component::input::{
    CompletionProvider, DefinitionProvider, HoverProvider, Rope, RopeExt,
};
use gpui_kit::{App, AppContext, Task, Window};
use lsp_types::{
    ClientCapabilities, CodeActionContext, CodeActionOrCommand, CodeActionParams,
    CodeActionResponse, CodeActionTriggerKind, CompletionClientCapabilities, CompletionContext,
    CompletionParams, CompletionResponse, DiagnosticSeverity, DidChangeTextDocumentParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DidSaveTextDocumentParams,
    DocumentChangeOperation, DocumentChanges, DocumentFormattingParams, DocumentSymbol,
    DocumentSymbolParams, DocumentSymbolResponse, FormattingOptions, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverClientCapabilities, HoverParams, InitializeParams,
    InitializedParams, Location, LocationLink, MarkupKind, OneOf, Position,
    PublishDiagnosticsClientCapabilities, PublishDiagnosticsParams, Range, ReferenceContext,
    ReferenceParams, RenameParams, SymbolInformation, SymbolKind, TextDocumentClientCapabilities,
    TextDocumentContentChangeEvent, TextDocumentEdit, TextDocumentIdentifier, TextDocumentItem,
    TextDocumentPositionParams, TextDocumentSyncClientCapabilities, TextEdit, Uri,
    VersionedTextDocumentIdentifier, WorkspaceEdit, WorkspaceFolder,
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
        ("pylsp", &[], "pylsp"),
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
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if let Some(found) = find_executable_in_dir(&dir, name) {
            return Some(found);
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
    open_docs: Mutex<HashMap<PathBuf, i32>>,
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

    fn mark_opened(&self, path: &Path) -> i32 {
        let mut docs = self.open_docs.lock().unwrap_or_else(|e| e.into_inner());
        let version = 1;
        docs.insert(path.to_path_buf(), version);
        version
    }

    fn bump_version(&self, path: &Path) -> Option<i32> {
        let mut docs = self.open_docs.lock().unwrap_or_else(|e| e.into_inner());
        let version = docs.get_mut(path)?;
        *version = version.saturating_add(1);
        Some(*version)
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
        drop(state);
        let mut store = self.diagnostics.lock().unwrap_or_else(|e| e.into_inner());
        store.clear();
    }

    /// Returns all currently published workspace diagnostics sorted by
    /// `(path, severity_rank, line, col)` (Error first, then Warning, Info, Hint).
    pub fn all_diagnostics(&self) -> Vec<DiagnosticProblem> {
        collect_sorted_diagnostics(&self.diagnostics)
    }

    /// Returns the display name of the currently alive server for `lang`, if any.
    pub fn server_status_label(&self, lang: LspLanguage) -> Option<String> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let key = (lang, state.workspace_root.clone());
        state
            .servers
            .get(&key)
            .filter(|handle| handle.is_alive())
            .map(|handle| handle.spec.display_name.clone())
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

        let version = handle.mark_opened(path);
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

        let Some(version) = handle.bump_version(path) else {
            let version = handle.mark_opened(path);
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
    pub fn document_symbols_channel(
        self: &Arc<Self>,
        path: PathBuf,
    ) -> okure_core::OkureResult<
        async_channel::Receiver<std::result::Result<Vec<DocumentSymbolEntry>, String>>,
    > {
        let Some(uri) = path_to_lsp_uri(&path) else {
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
        self.mapped_request_channel(
            &path,
            "textDocument/documentSymbol",
            params_value,
            |value| {
                if value.is_null() {
                    return Ok(Vec::new());
                }
                let response: DocumentSymbolResponse = serde_json::from_value(value)
                    .map_err(|err| format!("Failed to parse document symbols: {err}"))?;
                Ok(flatten_document_symbols(response))
            },
        )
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
        let Some(uri) = path_to_lsp_uri(&self.path) else {
            return Task::ready(Ok(CompletionResponse::Array(Vec::new())));
        };
        let params = CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: text.offset_to_position(offset),
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: Some(trigger),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            return Task::ready(Ok(CompletionResponse::Array(Vec::new())));
        };
        let Some(rx) =
            self.manager
                .request_channel(&self.path, "textDocument/completion", params_value)
        else {
            return Task::ready(Ok(CompletionResponse::Array(Vec::new())));
        };

        cx.background_spawn(async move {
            let Ok(Ok(value)) = rx.recv().await else {
                return Ok(CompletionResponse::Array(Vec::new()));
            };
            if value.is_null() {
                return Ok(CompletionResponse::Array(Vec::new()));
            }
            Ok(serde_json::from_value(value)
                .unwrap_or_else(|_| CompletionResponse::Array(Vec::new())))
        })
    }

    fn is_completion_trigger(&self, _offset: usize, new_text: &str, _cx: &mut App) -> bool {
        matches!(new_text, "." | ":" | "::" | "->" | "@")
            || (new_text.len() <= 2 && new_text.ends_with(['.', ':']))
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
        let Some(uri) = path_to_lsp_uri(&self.path) else {
            return Task::ready(Ok(None));
        };
        let params = HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier { uri },
                position: text.offset_to_position(offset),
            },
            work_done_progress_params: Default::default(),
        };
        let Ok(params_value) = serde_json::to_value(params) else {
            return Task::ready(Ok(None));
        };
        let Some(rx) = self
            .manager
            .request_channel(&self.path, "textDocument/hover", params_value)
        else {
            return Task::ready(Ok(None));
        };

        cx.background_spawn(async move {
            let Ok(Ok(value)) = rx.recv().await else {
                return Ok(None);
            };
            if value.is_null() {
                return Ok(None);
            }
            Ok(serde_json::from_value(value).ok())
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
        let Some(uri) = path_to_lsp_uri(&self.path) else {
            return Task::ready(Ok(Vec::new()));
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
            return Task::ready(Ok(Vec::new()));
        };
        let Some(rx) =
            self.manager
                .request_channel(&self.path, "textDocument/definition", params_value)
        else {
            return Task::ready(Ok(Vec::new()));
        };

        cx.background_spawn(async move {
            let Ok(Ok(value)) = rx.recv().await else {
                return Ok(Vec::new());
            };
            if value.is_null() {
                return Ok(Vec::new());
            }
            let links = serde_json::from_value::<GotoDefinitionResponse>(value)
                .map(goto_response_to_links)
                .unwrap_or_default();
            Ok(links)
        })
    }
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
}
