//! Pure-Rust LSP JSON-RPC stdio client and `gpui_kit` editor provider bridge.

use std::collections::HashMap;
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
    ClientCapabilities, CompletionClientCapabilities, CompletionContext, CompletionParams,
    CompletionResponse, DidChangeTextDocumentParams, DidCloseTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, GotoDefinitionParams,
    GotoDefinitionResponse, Hover, HoverClientCapabilities, HoverParams, InitializeParams,
    InitializedParams, Location, LocationLink, MarkupKind, PublishDiagnosticsClientCapabilities,
    PublishDiagnosticsParams, TextDocumentClientCapabilities, TextDocumentContentChangeEvent,
    TextDocumentIdentifier, TextDocumentItem, TextDocumentPositionParams,
    TextDocumentSyncClientCapabilities, Uri, VersionedTextDocumentIdentifier, WorkspaceFolder,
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
}

impl LspLanguage {
    /// Returns the LSP `languageId` string sent in `textDocument/didOpen`.
    pub fn language_id(self) -> &'static str {
        match self {
            Self::Python => "python",
            Self::Rust => "rust",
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
    } else {
        None
    }
}

/// Detects an installed LSP server binary for `lang` within `workspace_root` venvs or `PATH`.
pub fn detect_lsp_server(lang: LspLanguage, workspace_root: &Path) -> Option<LspServerSpec> {
    match lang {
        LspLanguage::Python => detect_python_server(workspace_root),
        LspLanguage::Rust => {
            find_executable_on_path("rust-analyzer").map(|program| LspServerSpec {
                program,
                args: Vec::new(),
                display_name: "rust-analyzer".to_string(),
            })
        }
    }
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

type DiagnosticsEvent = (PathBuf, Vec<lsp_types::Diagnostic>);
type DiagnosticsSubscribers = Arc<Mutex<Vec<async_channel::Sender<DiagnosticsEvent>>>>;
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
        tokio_handle.spawn(run_server_loop(
            spec,
            workspace_root,
            outbound_rx,
            pending,
            alive,
            subs,
        ));

        Some(client_handle)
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
        broadcast_diagnostics(diagnostics_subs, path, params.diagnostics);
    }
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
}
