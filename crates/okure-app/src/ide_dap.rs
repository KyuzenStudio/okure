//! Pure-Rust Debug Adapter Protocol (DAP) stdio client for Python and Rust debugging.

use std::collections::{BTreeMap, HashMap};
use std::io::{Error as IoError, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::mpsc;

const MAX_DAP_MESSAGE_BYTES: usize = 64 * 1024 * 1024;
const INITIALIZED_FALLBACK_DELAY: Duration = Duration::from_millis(150);
const DISCONNECT_GRACE_DELAY: Duration = Duration::from_millis(100);

/// A 1-based source breakpoint sent to a DAP adapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugBreakpoint {
    pub path: PathBuf,
    pub line: usize,
    pub enabled: bool,
}

/// A stack frame returned by a DAP `stackTrace` response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugStackFrame {
    pub id: i64,
    pub name: String,
    pub path: Option<PathBuf>,
    pub line: usize,
    pub col: usize,
}

/// A variable returned by a DAP `variables` response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DebugVariable {
    pub name: String,
    pub value: String,
    pub var_type: String,
}

/// High-level lifecycle state of an active debug session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum DebugSessionStatus {
    #[default]
    Idle,
    Launching,
    Running,
    Stopped {
        thread_id: i64,
        reason: String,
    },
    Terminated,
}

/// Events emitted by [`DapClient`] to the GPUI thread over `async_channel`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DapUiEvent {
    StatusChanged(DebugSessionStatus),
    StackUpdated(Vec<DebugStackFrame>),
    VariablesUpdated(Vec<DebugVariable>),
    Output { category: String, text: String },
    WatchResult { expr: String, result: String },
    Error(String),
}

/// Resolved command specification for spawning a DAP adapter over stdio.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DapAdapterSpec {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub adapter_id: String,
    pub display_name: String,
}

/// Detects an installed DAP adapter suitable for debugging `file_path`.
///
/// - `.py`: probes `preferred_python`, then `python3` / `python` on `PATH` for `debugpy`.
/// - `.rs`: probes `codelldb`, then `lldb-dap` on `PATH`.
pub fn detect_dap_adapter(
    file_path: &Path,
    preferred_python: Option<&Path>,
) -> Option<DapAdapterSpec> {
    let ext = file_path.extension()?.to_str()?;
    if ext.eq_ignore_ascii_case("py") {
        detect_python_adapter(preferred_python)
    } else if ext.eq_ignore_ascii_case("rs") {
        detect_rust_adapter()
    } else {
        None
    }
}

fn detect_python_adapter(preferred_python: Option<&Path>) -> Option<DapAdapterSpec> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(preferred) = preferred_python
        && preferred.is_file()
    {
        candidates.push(preferred.to_path_buf());
    }
    for bin in ["python3", "python"] {
        if let Some(path) = find_executable_on_path(bin)
            && !candidates.iter().any(|existing| existing == &path)
        {
            candidates.push(path);
        }
    }

    for program in candidates {
        if probe_python_debugpy(&program) {
            return Some(DapAdapterSpec {
                program,
                args: vec!["-m".to_string(), "debugpy.adapter".to_string()],
                adapter_id: "python".to_string(),
                display_name: "debugpy".to_string(),
            });
        }
    }

    None
}

fn detect_rust_adapter() -> Option<DapAdapterSpec> {
    for bin in ["codelldb", "lldb-dap"] {
        if let Some(program) = find_executable_on_path(bin) {
            return Some(DapAdapterSpec {
                program,
                args: Vec::new(),
                adapter_id: "lldb".to_string(),
                display_name: bin.to_string(),
            });
        }
    }
    None
}

fn probe_python_debugpy(python: &Path) -> bool {
    std::process::Command::new(python)
        .args(["-c", "import debugpy"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn find_executable_on_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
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
    }
    None
}

/// Encodes a DAP JSON message with `Content-Length` stdio framing.
pub(crate) fn encode_dap_message(value: &Value) -> Vec<u8> {
    let body = serde_json::to_vec(value).unwrap_or_default();
    let header = format!("Content-Length: {}\r\n\r\n", body.len());
    let mut framed = Vec::with_capacity(header.len() + body.len());
    framed.extend_from_slice(header.as_bytes());
    framed.extend_from_slice(&body);
    framed
}

/// Reads a single `Content-Length`-framed DAP JSON message from an async buffered reader.
///
/// Returns `Ok(None)` on a clean EOF before any header bytes are read.
pub(crate) async fn read_dap_message<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> std::io::Result<Option<Value>> {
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
            return Err(IoError::new(
                ErrorKind::UnexpectedEof,
                "unexpected EOF while reading DAP headers",
            ));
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
            let parsed = value.trim().parse::<usize>().map_err(|err| {
                IoError::new(
                    ErrorKind::InvalidData,
                    format!("invalid Content-Length header '{value}': {err}"),
                )
            })?;
            if parsed > MAX_DAP_MESSAGE_BYTES {
                return Err(IoError::new(
                    ErrorKind::InvalidData,
                    format!(
                        "DAP Content-Length {parsed} exceeds limit of {MAX_DAP_MESSAGE_BYTES} bytes"
                    ),
                ));
            }
            content_length = Some(parsed);
        }
    }

    let length = content_length
        .ok_or_else(|| IoError::new(ErrorKind::InvalidData, "missing Content-Length DAP header"))?;
    let mut body = vec![0_u8; length];
    reader.read_exact(&mut body).await?;

    let message = serde_json::from_slice::<Value>(&body)
        .map_err(|err| IoError::new(ErrorKind::InvalidData, format!("invalid DAP JSON: {err}")))?;
    Ok(Some(message))
}

/// Parses stack frames from the `body` object of a DAP `stackTrace` response.
pub(crate) fn parse_stack_frames(body: &Value) -> Vec<DebugStackFrame> {
    let Some(items) = body.get("stackFrames").and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|frame| {
            let id = frame.get("id").and_then(Value::as_i64)?;
            let name = frame
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("<frame>")
                .to_string();
            let path = frame
                .get("source")
                .and_then(|s| s.get("path"))
                .and_then(Value::as_str)
                .map(PathBuf::from);
            let line = frame
                .get("line")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            let col = frame
                .get("column")
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            Some(DebugStackFrame {
                id,
                name,
                path,
                line,
                col,
            })
        })
        .collect()
}

/// Parses variables from the `body` object of a DAP `variables` response.
pub(crate) fn parse_variables(body: &Value) -> Vec<DebugVariable> {
    let Some(items) = body.get("variables").and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            let value = match item.get("value") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            let var_type = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            DebugVariable {
                name,
                value,
                var_type,
            }
        })
        .collect()
}

fn pick_primary_scope_ref(body: &Value) -> Option<i64> {
    let scopes = body.get("scopes").and_then(Value::as_array)?;
    let first_non_expensive = scopes.iter().find_map(|scope| {
        let expensive = scope
            .get("expensive")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let var_ref = scope.get("variablesReference").and_then(Value::as_i64)?;
        if !expensive && var_ref > 0 {
            Some(var_ref)
        } else {
            None
        }
    });
    if first_non_expensive.is_some() {
        return first_non_expensive;
    }
    scopes.iter().find_map(|scope| {
        let var_ref = scope.get("variablesReference").and_then(Value::as_i64)?;
        if var_ref > 0 { Some(var_ref) } else { None }
    })
}

fn group_enabled_breakpoints(breakpoints: &[DebugBreakpoint]) -> BTreeMap<PathBuf, Vec<usize>> {
    let mut grouped: BTreeMap<PathBuf, Vec<usize>> = BTreeMap::new();
    for bp in breakpoints {
        if bp.enabled && bp.line > 0 {
            grouped.entry(bp.path.clone()).or_default().push(bp.line);
        }
    }
    for lines in grouped.values_mut() {
        lines.sort_unstable();
        lines.dedup();
    }
    grouped
}

enum DapCommand {
    Continue { thread_id: i64 },
    StepOver { thread_id: i64 },
    StepInto { thread_id: i64 },
    StepOut { thread_id: i64 },
    Pause { thread_id: i64 },
    SetBreakpoints { path: PathBuf, lines: Vec<usize> },
    SelectFrameVariables { frame_id: i64 },
    EvaluateWatch { expr: String, frame_id: Option<i64> },
    Stop,
}

enum PendingRequest {
    Initialize,
    Launch,
    StackTrace,
    Scopes,
    Variables,
    Evaluate { expr: String },
}

enum LoopTick {
    AdapterMessage(std::io::Result<Option<Value>>),
    ClientCommand(DapCommand),
    InitFallback,
}

struct SessionState {
    next_seq: i64,
    pending: HashMap<i64, PendingRequest>,
    configured: bool,
    launched: bool,
    seen_stop: bool,
    terminated_emitted: bool,
    file_path: PathBuf,
    workspace_root: PathBuf,
    initial_breakpoints: Vec<DebugBreakpoint>,
}

impl SessionState {
    fn new(
        file_path: PathBuf,
        workspace_root: PathBuf,
        initial_breakpoints: Vec<DebugBreakpoint>,
    ) -> Self {
        Self {
            next_seq: 1,
            pending: HashMap::new(),
            configured: false,
            launched: false,
            seen_stop: false,
            terminated_emitted: false,
            file_path,
            workspace_root,
            initial_breakpoints,
        }
    }

    fn build_request(&mut self, command: &str, arguments: Value) -> (i64, Value) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let msg = json!({
            "seq": seq,
            "type": "request",
            "command": command,
            "arguments": arguments,
        });
        (seq, msg)
    }

    fn track_request(&mut self, command: &str, arguments: Value, kind: PendingRequest) -> Value {
        let (seq, msg) = self.build_request(command, arguments);
        self.pending.insert(seq, kind);
        msg
    }
}

/// Thread-safe handle to a running DAP debug adapter session over stdio.
pub struct DapClient {
    cmd_tx: mpsc::UnboundedSender<DapCommand>,
    stopped: Arc<AtomicBool>,
}

impl DapClient {
    /// Detects a suitable DAP adapter, spawns it over stdio, and starts the async session loop.
    pub fn launch(
        file_path: PathBuf,
        workspace_root: PathBuf,
        breakpoints: Vec<DebugBreakpoint>,
        preferred_python: Option<PathBuf>,
    ) -> Result<(Arc<Self>, async_channel::Receiver<DapUiEvent>), String> {
        let spec =
            detect_dap_adapter(&file_path, preferred_python.as_deref()).ok_or_else(|| {
                match file_path.extension().and_then(|e| e.to_str()) {
                Some(ext) if ext.eq_ignore_ascii_case("py") => {
                    "No Python DAP adapter found. Install `debugpy` (e.g. `pip install debugpy`)."
                        .to_string()
                }
                Some(ext) if ext.eq_ignore_ascii_case("rs") => {
                    "No Rust DAP adapter found. Install `codelldb` or `lldb-dap` on PATH."
                        .to_string()
                }
                _ => format!(
                    "Debugging is not supported for '{}'.",
                    file_path.display()
                ),
            }
            })?;

        let handle = crate::runtime::tokio_handle().map_err(|err| err.to_string())?;
        let mut child = {
            let _guard = handle.enter();
            let mut cmd = Command::new(&spec.program);
            cmd.args(&spec.args)
                .current_dir(&workspace_root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            cmd.spawn().map_err(|err| {
                format!(
                    "Failed to spawn DAP adapter '{}' ({}): {err}",
                    spec.display_name,
                    spec.program.display()
                )
            })?
        };

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to open DAP adapter stdin pipe".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to open DAP adapter stdout pipe".to_string())?;
        let stderr = child.stderr.take();

        let (event_tx, event_rx) = async_channel::unbounded();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let stopped = Arc::new(AtomicBool::new(false));
        let stopped_bg = Arc::clone(&stopped);

        let _ = event_tx.try_send(DapUiEvent::StatusChanged(DebugSessionStatus::Launching));

        if let Some(stderr_pipe) = stderr {
            let err_tx = event_tx.clone();
            handle.spawn(async move {
                let mut lines = BufReader::new(stderr_pipe).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let _ = err_tx
                        .send(DapUiEvent::Output {
                            category: "stderr".to_string(),
                            text: format!("{line}\n"),
                        })
                        .await;
                }
            });
        }

        handle.spawn(run_dap_session(
            child,
            stdin,
            stdout,
            spec,
            file_path,
            workspace_root,
            breakpoints,
            cmd_rx,
            event_tx,
            stopped_bg,
        ));

        Ok((Arc::new(Self { cmd_tx, stopped }), event_rx))
    }

    /// Resumes execution on `thread_id`.
    pub fn continue_exec(&self, thread_id: i64) {
        let _ = self.cmd_tx.send(DapCommand::Continue { thread_id });
    }

    /// Steps over the current line (`next`) on `thread_id`.
    pub fn step_over(&self, thread_id: i64) {
        let _ = self.cmd_tx.send(DapCommand::StepOver { thread_id });
    }

    /// Steps into the current call (`stepIn`) on `thread_id`.
    pub fn step_into(&self, thread_id: i64) {
        let _ = self.cmd_tx.send(DapCommand::StepInto { thread_id });
    }

    /// Steps out of the current frame (`stepOut`) on `thread_id`.
    pub fn step_out(&self, thread_id: i64) {
        let _ = self.cmd_tx.send(DapCommand::StepOut { thread_id });
    }

    /// Pauses execution on `thread_id`.
    pub fn pause(&self, thread_id: i64) {
        let _ = self.cmd_tx.send(DapCommand::Pause { thread_id });
    }

    /// Replaces breakpoints for `path` with the given 1-based line numbers.
    pub fn set_breakpoints(&self, path: PathBuf, lines: Vec<usize>) {
        let _ = self.cmd_tx.send(DapCommand::SetBreakpoints { path, lines });
    }

    /// Fetches scopes and variables for a selected stack frame.
    pub fn select_frame_variables(&self, frame_id: i64) {
        let _ = self
            .cmd_tx
            .send(DapCommand::SelectFrameVariables { frame_id });
    }

    /// Evaluates a watch expression and emits [`DapUiEvent::WatchResult`].
    pub fn evaluate_watch(&self, expr: String, frame_id: Option<i64>) {
        let _ = self
            .cmd_tx
            .send(DapCommand::EvaluateWatch { expr, frame_id });
    }

    /// Sends `disconnect` and terminates the debug adapter process.
    pub fn stop(&self) {
        if !self.stopped.swap(true, Ordering::SeqCst) {
            let _ = self.cmd_tx.send(DapCommand::Stop);
        }
    }
}

impl Drop for DapClient {
    fn drop(&mut self) {
        self.stop();
    }
}

async fn write_dap_json(
    stdin: &mut tokio::process::ChildStdin,
    payload: &Value,
) -> std::io::Result<()> {
    let framed = encode_dap_message(payload);
    stdin.write_all(&framed).await?;
    stdin.flush().await
}

async fn send_breakpoints_for_file(
    stdin: &mut tokio::process::ChildStdin,
    state: &mut SessionState,
    path: &Path,
    lines: &[usize],
) -> std::io::Result<()> {
    let bp_values: Vec<Value> = lines.iter().map(|&line| json!({ "line": line })).collect();
    let (_, msg) = state.build_request(
        "setBreakpoints",
        json!({
            "source": { "path": path.to_string_lossy() },
            "breakpoints": bp_values,
        }),
    );
    write_dap_json(stdin, &msg).await
}

async fn send_configure_and_launch(
    stdin: &mut tokio::process::ChildStdin,
    state: &mut SessionState,
) -> std::io::Result<()> {
    if state.configured {
        return Ok(());
    }
    state.configured = true;

    let grouped = group_enabled_breakpoints(&state.initial_breakpoints);
    for (path, lines) in grouped {
        send_breakpoints_for_file(stdin, state, &path, &lines).await?;
    }

    let (_, done_msg) = state.build_request("configurationDone", json!({}));
    write_dap_json(stdin, &done_msg).await?;

    if !state.launched {
        state.launched = true;
        let launch_msg = state.track_request(
            "launch",
            json!({
                "program": state.file_path.to_string_lossy(),
                "cwd": state.workspace_root.to_string_lossy(),
                "stopOnEntry": false,
                "console": "internalConsole",
            }),
            PendingRequest::Launch,
        );
        write_dap_json(stdin, &launch_msg).await?;
    }

    Ok(())
}

async fn emit_terminated(state: &mut SessionState, event_tx: &async_channel::Sender<DapUiEvent>) {
    if !state.terminated_emitted {
        state.terminated_emitted = true;
        let _ = event_tx
            .send(DapUiEvent::StatusChanged(DebugSessionStatus::Terminated))
            .await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_dap_session(
    mut child: Child,
    mut stdin: tokio::process::ChildStdin,
    stdout: tokio::process::ChildStdout,
    spec: DapAdapterSpec,
    file_path: PathBuf,
    workspace_root: PathBuf,
    breakpoints: Vec<DebugBreakpoint>,
    mut cmd_rx: mpsc::UnboundedReceiver<DapCommand>,
    event_tx: async_channel::Sender<DapUiEvent>,
    stopped: Arc<AtomicBool>,
) {
    let mut reader = BufReader::new(stdout);
    let mut state = SessionState::new(file_path, workspace_root, breakpoints);

    let init_msg = state.track_request(
        "initialize",
        json!({
            "clientID": "okure",
            "clientName": "Okure",
            "adapterID": spec.adapter_id,
            "linesStartAt1": true,
            "columnsStartAt1": true,
            "pathFormat": "path",
            "supportsVariableType": true,
        }),
        PendingRequest::Initialize,
    );

    if let Err(err) = write_dap_json(&mut stdin, &init_msg).await {
        let _ = event_tx
            .send(DapUiEvent::Error(format!(
                "Failed to send DAP initialize request: {err}"
            )))
            .await;
        emit_terminated(&mut state, &event_tx).await;
        let _ = child.kill().await;
        return;
    }

    let mut fallback_armed = false;
    let fallback_sleep = tokio::time::sleep(Duration::from_secs(3600));
    tokio::pin!(fallback_sleep);

    loop {
        let tick = tokio::select! {
            msg = read_dap_message(&mut reader) => LoopTick::AdapterMessage(msg),
            cmd = cmd_rx.recv() => match cmd {
                Some(c) => LoopTick::ClientCommand(c),
                None => LoopTick::ClientCommand(DapCommand::Stop),
            },
            () = &mut fallback_sleep, if fallback_armed && !state.configured => {
                LoopTick::InitFallback
            }
        };

        match tick {
            LoopTick::InitFallback => {
                fallback_armed = false;
                if let Err(err) = send_configure_and_launch(&mut stdin, &mut state).await {
                    let _ = event_tx
                        .send(DapUiEvent::Error(format!(
                            "Failed to configure/launch DAP adapter: {err}"
                        )))
                        .await;
                    break;
                }
            }
            LoopTick::ClientCommand(DapCommand::Stop) => {
                stopped.store(true, Ordering::SeqCst);
                let (_, disconnect_msg) =
                    state.build_request("disconnect", json!({ "terminateDebuggee": true }));
                let _ = write_dap_json(&mut stdin, &disconnect_msg).await;
                tokio::time::sleep(DISCONNECT_GRACE_DELAY).await;
                let _ = child.kill().await;
                break;
            }
            LoopTick::ClientCommand(cmd) => {
                if let Err(err) = handle_client_command(&mut stdin, &mut state, cmd).await {
                    let _ = event_tx
                        .send(DapUiEvent::Error(format!(
                            "Failed to send DAP command: {err}"
                        )))
                        .await;
                }
            }
            LoopTick::AdapterMessage(Ok(Some(msg))) => {
                let keep_going = handle_adapter_message(
                    &mut stdin,
                    &mut state,
                    &event_tx,
                    msg,
                    &mut fallback_armed,
                    fallback_sleep.as_mut(),
                )
                .await;
                if !keep_going {
                    break;
                }
            }
            LoopTick::AdapterMessage(Ok(None)) => {
                break;
            }
            LoopTick::AdapterMessage(Err(err)) => {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!("DAP read error: {err}")))
                    .await;
                break;
            }
        }
    }

    stopped.store(true, Ordering::SeqCst);
    emit_terminated(&mut state, &event_tx).await;
    let _ = child.kill().await;
}

async fn handle_client_command(
    stdin: &mut tokio::process::ChildStdin,
    state: &mut SessionState,
    cmd: DapCommand,
) -> std::io::Result<()> {
    let msg = match cmd {
        DapCommand::Continue { thread_id } => {
            state
                .build_request("continue", json!({ "threadId": thread_id }))
                .1
        }
        DapCommand::StepOver { thread_id } => {
            state
                .build_request("next", json!({ "threadId": thread_id }))
                .1
        }
        DapCommand::StepInto { thread_id } => {
            state
                .build_request("stepIn", json!({ "threadId": thread_id }))
                .1
        }
        DapCommand::StepOut { thread_id } => {
            state
                .build_request("stepOut", json!({ "threadId": thread_id }))
                .1
        }
        DapCommand::Pause { thread_id } => {
            state
                .build_request("pause", json!({ "threadId": thread_id }))
                .1
        }
        DapCommand::SetBreakpoints { path, lines } => {
            return send_breakpoints_for_file(stdin, state, &path, &lines).await;
        }
        DapCommand::SelectFrameVariables { frame_id } => state.track_request(
            "scopes",
            json!({ "frameId": frame_id }),
            PendingRequest::Scopes,
        ),
        DapCommand::EvaluateWatch { expr, frame_id } => {
            let mut args = json!({
                "expression": expr,
                "context": "watch",
            });
            if let Some(id) = frame_id
                && let Some(obj) = args.as_object_mut()
            {
                obj.insert("frameId".to_string(), json!(id));
            }
            state.track_request("evaluate", args, PendingRequest::Evaluate { expr })
        }
        DapCommand::Stop => return Ok(()),
    };
    write_dap_json(stdin, &msg).await
}

async fn handle_adapter_message(
    stdin: &mut tokio::process::ChildStdin,
    state: &mut SessionState,
    event_tx: &async_channel::Sender<DapUiEvent>,
    msg: Value,
    fallback_armed: &mut bool,
    mut fallback_sleep: std::pin::Pin<&mut tokio::time::Sleep>,
) -> bool {
    let msg_type = msg.get("type").and_then(Value::as_str).unwrap_or_default();
    match msg_type {
        "event" => handle_event(stdin, state, event_tx, &msg, fallback_armed).await,
        "response" => {
            handle_response(
                stdin,
                state,
                event_tx,
                &msg,
                fallback_armed,
                fallback_sleep.as_mut(),
            )
            .await
        }
        _ => true,
    }
}

async fn handle_event(
    stdin: &mut tokio::process::ChildStdin,
    state: &mut SessionState,
    event_tx: &async_channel::Sender<DapUiEvent>,
    msg: &Value,
    fallback_armed: &mut bool,
) -> bool {
    let event = msg.get("event").and_then(Value::as_str).unwrap_or_default();
    let body = msg.get("body").unwrap_or(&Value::Null);

    match event {
        "initialized" => {
            *fallback_armed = false;
            if let Err(err) = send_configure_and_launch(stdin, state).await {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "Failed to configure/launch DAP adapter: {err}"
                    )))
                    .await;
                return false;
            }
        }
        "stopped" => {
            state.seen_stop = true;
            let thread_id = body.get("threadId").and_then(Value::as_i64).unwrap_or(1);
            let reason = body
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("stopped")
                .to_string();
            let _ = event_tx
                .send(DapUiEvent::StatusChanged(DebugSessionStatus::Stopped {
                    thread_id,
                    reason,
                }))
                .await;

            let stack_req = state.track_request(
                "stackTrace",
                json!({
                    "threadId": thread_id,
                    "startFrame": 0,
                    "levels": 30,
                }),
                PendingRequest::StackTrace,
            );
            if let Err(err) = write_dap_json(stdin, &stack_req).await {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "Failed to request stackTrace: {err}"
                    )))
                    .await;
            }
        }
        "continued" => {
            state.seen_stop = false;
            let _ = event_tx
                .send(DapUiEvent::StatusChanged(DebugSessionStatus::Running))
                .await;
        }
        "output" => {
            let category = body
                .get("category")
                .and_then(Value::as_str)
                .unwrap_or("console")
                .to_string();
            let text = body
                .get("output")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            if !text.is_empty() {
                let _ = event_tx.send(DapUiEvent::Output { category, text }).await;
            }
        }
        "exited" => {
            let code = body.get("exitCode").and_then(Value::as_i64).unwrap_or(0);
            let _ = event_tx
                .send(DapUiEvent::Output {
                    category: "console".to_string(),
                    text: format!("Process exited with code {code}\n"),
                })
                .await;
        }
        "terminated" => {
            emit_terminated(state, event_tx).await;
            return false;
        }
        _ => {}
    }

    true
}

async fn handle_response(
    stdin: &mut tokio::process::ChildStdin,
    state: &mut SessionState,
    event_tx: &async_channel::Sender<DapUiEvent>,
    msg: &Value,
    fallback_armed: &mut bool,
    fallback_sleep: std::pin::Pin<&mut tokio::time::Sleep>,
) -> bool {
    let request_seq = msg.get("request_seq").and_then(Value::as_i64).unwrap_or(-1);
    let success = msg.get("success").and_then(Value::as_bool).unwrap_or(false);
    let body = msg.get("body").unwrap_or(&Value::Null);
    let err_message = msg
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("DAP request failed")
        .to_string();

    let Some(pending) = state.pending.remove(&request_seq) else {
        if !success {
            let cmd = msg
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            let _ = event_tx
                .send(DapUiEvent::Error(format!(
                    "DAP '{cmd}' failed: {err_message}"
                )))
                .await;
        }
        return true;
    };

    match pending {
        PendingRequest::Initialize => {
            if !success {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "DAP initialize failed: {err_message}"
                    )))
                    .await;
                return false;
            }
            if !state.configured {
                *fallback_armed = true;
                fallback_sleep.reset(tokio::time::Instant::now() + INITIALIZED_FALLBACK_DELAY);
            }
        }
        PendingRequest::Launch => {
            if success {
                if !state.seen_stop && !state.terminated_emitted {
                    let _ = event_tx
                        .send(DapUiEvent::StatusChanged(DebugSessionStatus::Running))
                        .await;
                }
            } else {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "DAP launch failed: {err_message}"
                    )))
                    .await;
                return false;
            }
        }
        PendingRequest::StackTrace => {
            if !success {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "DAP stackTrace failed: {err_message}"
                    )))
                    .await;
                return true;
            }
            let frames = parse_stack_frames(body);
            let top_frame_id = frames.first().map(|f| f.id);
            let _ = event_tx.send(DapUiEvent::StackUpdated(frames)).await;
            if let Some(frame_id) = top_frame_id {
                let scopes_req = state.track_request(
                    "scopes",
                    json!({ "frameId": frame_id }),
                    PendingRequest::Scopes,
                );
                if let Err(err) = write_dap_json(stdin, &scopes_req).await {
                    let _ = event_tx
                        .send(DapUiEvent::Error(format!(
                            "Failed to request scopes: {err}"
                        )))
                        .await;
                }
            } else {
                let _ = event_tx
                    .send(DapUiEvent::VariablesUpdated(Vec::new()))
                    .await;
            }
        }
        PendingRequest::Scopes => {
            if !success {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "DAP scopes failed: {err_message}"
                    )))
                    .await;
                return true;
            }
            if let Some(var_ref) = pick_primary_scope_ref(body) {
                let vars_req = state.track_request(
                    "variables",
                    json!({ "variablesReference": var_ref }),
                    PendingRequest::Variables,
                );
                if let Err(err) = write_dap_json(stdin, &vars_req).await {
                    let _ = event_tx
                        .send(DapUiEvent::Error(format!(
                            "Failed to request variables: {err}"
                        )))
                        .await;
                }
            } else {
                let _ = event_tx
                    .send(DapUiEvent::VariablesUpdated(Vec::new()))
                    .await;
            }
        }
        PendingRequest::Variables => {
            if !success {
                let _ = event_tx
                    .send(DapUiEvent::Error(format!(
                        "DAP variables failed: {err_message}"
                    )))
                    .await;
                return true;
            }
            let vars = parse_variables(body);
            let _ = event_tx.send(DapUiEvent::VariablesUpdated(vars)).await;
        }
        PendingRequest::Evaluate { expr } => {
            let result = if success {
                match body.get("result") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                }
            } else {
                format!("Error: {err_message}")
            };
            let _ = event_tx
                .send(DapUiEvent::WatchResult { expr, result })
                .await;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[tokio::test]
    async fn framing_round_trip_utf8_and_extra_headers() {
        let payload = json!({
            "seq": 7,
            "type": "event",
            "event": "output",
            "body": {
                "category": "stdout",
                "output": "héllo 日本語 🚀\n"
            }
        });
        let encoded = encode_dap_message(&payload);
        let body = serde_json::to_vec(&payload).unwrap();
        let with_extra = format!(
            "X-Custom: ignored\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        let mut wire = Vec::new();
        wire.extend_from_slice(with_extra.as_bytes());
        wire.extend_from_slice(&body);

        let mut reader = BufReader::new(Cursor::new(encoded));
        let decoded = read_dap_message(&mut reader).await.unwrap();
        assert_eq!(decoded, Some(payload.clone()));
        assert_eq!(read_dap_message(&mut reader).await.unwrap(), None);

        let mut extra_reader = BufReader::new(Cursor::new(wire));
        let extra_decoded = read_dap_message(&mut extra_reader).await.unwrap();
        assert_eq!(extra_decoded, Some(payload));
    }

    #[tokio::test]
    async fn framing_rejects_truncated_body_and_missing_length() {
        let truncated = b"Content-Length: 50\r\n\r\n{\"seq\":1}";
        let mut reader = BufReader::new(Cursor::new(&truncated[..]));
        let err = read_dap_message(&mut reader).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);

        let missing_len = b"Content-Type: application/json\r\n\r\n{}";
        let mut reader = BufReader::new(Cursor::new(&missing_len[..]));
        let err = read_dap_message(&mut reader).await.unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidData);
    }

    #[test]
    fn parse_stack_frames_extracts_fields() {
        let body = json!({
            "stackFrames": [
                {
                    "id": 11,
                    "name": "train_step",
                    "source": { "path": "/tmp/train.py" },
                    "line": 42,
                    "column": 5
                },
                {
                    "id": 12,
                    "name": "<module>",
                    "line": 100
                }
            ]
        });

        let frames = parse_stack_frames(&body);
        assert_eq!(frames.len(), 2);
        assert_eq!(
            frames[0],
            DebugStackFrame {
                id: 11,
                name: "train_step".to_string(),
                path: Some(PathBuf::from("/tmp/train.py")),
                line: 42,
                col: 5,
            }
        );
        assert_eq!(
            frames[1],
            DebugStackFrame {
                id: 12,
                name: "<module>".to_string(),
                path: None,
                line: 100,
                col: 0,
            }
        );
    }

    #[test]
    fn parse_variables_extracts_fields() {
        let body = json!({
            "variables": [
                { "name": "loss", "value": "0.123", "type": "float" },
                { "name": "epoch", "value": 4, "type": "int" },
                { "name": "raw", "value": "ok" }
            ]
        });

        let vars = parse_variables(&body);
        assert_eq!(vars.len(), 3);
        assert_eq!(
            vars[0],
            DebugVariable {
                name: "loss".to_string(),
                value: "0.123".to_string(),
                var_type: "float".to_string(),
            }
        );
        assert_eq!(
            vars[1],
            DebugVariable {
                name: "epoch".to_string(),
                value: "4".to_string(),
                var_type: "int".to_string(),
            }
        );
        assert_eq!(
            vars[2],
            DebugVariable {
                name: "raw".to_string(),
                value: "ok".to_string(),
                var_type: String::new(),
            }
        );
    }

    #[test]
    fn detect_dap_adapter_returns_none_for_unsupported_extensions() {
        assert!(detect_dap_adapter(Path::new("notes.md"), None).is_none());
        assert!(detect_dap_adapter(Path::new("data.csv"), None).is_none());
        assert!(detect_dap_adapter(Path::new("Makefile"), None).is_none());
    }
}
