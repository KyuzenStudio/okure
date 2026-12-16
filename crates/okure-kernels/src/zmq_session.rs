//! Pure-Rust local Jupyter ZeroMQ kernel session using `jupyter-zmq-client` + `jupyter-protocol`.

use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use jupyter_protocol::{
    ConnectionInfo, ExecutionState, InterruptRequest, JupyterMessage, JupyterMessageContent,
    KernelInfoRequest, ShutdownRequest, Transport,
};
use jupyter_zmq_client::{
    ClientControlConnection, ClientIoPubConnection, ClientShellConnection,
    create_client_control_connection, create_client_iopub_connection,
    create_client_shell_connection_with_identity, dirs as jupyter_dirs, peek_ports_with_listeners,
    peer_identity_for_session, wait_for_iopub_welcome,
};
use okure_core::error::{OkureError, OkureResult};
use okure_core::kernel::{
    ExecuteRequest, InterruptMode, KernelEvent, KernelSession, KernelSpecInfo, KernelStatus,
    VariableInfo,
};
use serde_json::{Map, Value};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, RwLock, mpsc::UnboundedSender};
use tokio::time::{sleep, timeout};
use tracing::{debug, warn};
use uuid::Uuid;

use crate::protocol::{map_jupyter_message_to_events, matches_parent_msg_id};
use crate::variables::{parse_variables_for_language, probe_code_for_language};

const CONNECT_RETRY_LIMIT: usize = 60;
const CONNECT_RETRY_DELAY: Duration = Duration::from_millis(100);
const IOPUB_WELCOME_TIMEOUT: Duration = Duration::from_millis(250);
const IOPUB_DRAIN_AFTER_REPLY_TIMEOUT: Duration = Duration::from_millis(750);
const CONTROL_REPLY_TIMEOUT: Duration = Duration::from_secs(3);
const KERNEL_INFO_TIMEOUT: Duration = Duration::from_secs(10);

struct ZmqExecChannels {
    session_id: String,
    shell: ClientShellConnection,
    iopub: ClientIoPubConnection,
}

struct KernelProcessHandle {
    child: Child,
    connection_file: PathBuf,
    connection_info: ConnectionInfo,
}

/// Local Jupyter kernel session communicating over pure-Rust ZeroMQ sockets.
pub struct LocalZmqKernelSession {
    spec: KernelSpecInfo,
    working_dir: Option<PathBuf>,
    status: Arc<RwLock<KernelStatus>>,
    exec_channels: Arc<Mutex<Option<ZmqExecChannels>>>,
    control_channel: Arc<Mutex<Option<ClientControlConnection>>>,
    process: Arc<Mutex<Option<KernelProcessHandle>>>,
    child_pid: Arc<AtomicU32>,
}

impl LocalZmqKernelSession {
    /// Spawns a local Jupyter kernel process from `spec` and connects all ZMQ client channels.
    pub async fn start(spec: KernelSpecInfo) -> OkureResult<Self> {
        Self::start_in_dir(spec, None).await
    }

    /// Spawns a local Jupyter kernel process from `spec` in an optional working directory.
    pub async fn start_in_dir(
        spec: KernelSpecInfo,
        working_dir: Option<PathBuf>,
    ) -> OkureResult<Self> {
        let session = Self {
            spec,
            working_dir,
            status: Arc::new(RwLock::new(KernelStatus::Starting)),
            exec_channels: Arc::new(Mutex::new(None)),
            control_channel: Arc::new(Mutex::new(None)),
            process: Arc::new(Mutex::new(None)),
            child_pid: Arc::new(AtomicU32::new(0)),
        };

        session.spawn_and_connect().await?;
        Ok(session)
    }

    /// Returns the OS process ID of the active child kernel process, if running.
    pub fn pid(&self) -> Option<u32> {
        let pid = self.child_pid.load(Ordering::SeqCst);
        if pid == 0 { None } else { Some(pid) }
    }

    /// Returns the active [`ConnectionInfo`] if the kernel is currently running.
    pub async fn connection_info(&self) -> Option<ConnectionInfo> {
        let guard = self.process.lock().await;
        guard.as_ref().map(|p| p.connection_info.clone())
    }

    async fn spawn_and_connect(&self) -> OkureResult<()> {
        if self.spec.argv.is_empty() {
            return Err(OkureError::Kernel(format!(
                "kernelspec `{}` has an empty argv",
                self.spec.name
            )));
        }

        *self.status.write().await = KernelStatus::Starting;

        let session_id = Uuid::new_v4().to_string();
        let (ports, listeners) = peek_ports_with_listeners(IpAddr::V4(Ipv4Addr::LOCALHOST), 5)
            .await
            .map_err(|e| OkureError::Kernel(format!("failed to reserve kernel ports: {e}")))?;

        let port_array: [u16; 5] = ports
            .try_into()
            .map_err(|_| OkureError::Kernel("failed to allocate 5 TCP ports".to_string()))?;

        let key = Uuid::new_v4().to_string();
        let conn_info = build_connection_info(port_array, key, Some(self.spec.name.clone()));

        let runtime_dir = ensure_runtime_dir().await?;
        let connection_file = runtime_dir.join(format!("okure-kernel-{session_id}.json"));
        let conn_json = serde_json::to_vec_pretty(&conn_info)?;
        tokio::fs::write(&connection_file, conn_json).await?;

        let resolved_argv = substitute_connection_file(&self.spec.argv, &connection_file);
        let mut cmd = Command::new(&resolved_argv[0]);
        cmd.args(&resolved_argv[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);

        if let Some(dir) = &self.working_dir {
            cmd.current_dir(dir);
        }

        for (k, v) in extract_env_vars(&self.spec.env) {
            cmd.env(k, v);
        }

        // Release reserved listeners right before spawning so the kernel process can bind immediately.
        drop(listeners);

        let mut child = cmd.spawn().map_err(|e| {
            let _ = std::fs::remove_file(&connection_file);
            OkureError::Kernel(format!(
                "failed to spawn kernel `{}` ({}): {e}",
                self.spec.name, resolved_argv[0]
            ))
        })?;

        let pid = child.id().unwrap_or(0);
        self.child_pid.store(pid, Ordering::SeqCst);

        // Connect client ZMQ channels with retry while the kernel initializes and binds sockets.
        let (shell, mut iopub, control) =
            match connect_client_sockets(&conn_info, &session_id, &mut child).await {
                Ok(sockets) => sockets,
                Err(err) => {
                    let _ = child.kill().await;
                    let _ = tokio::fs::remove_file(&connection_file).await;
                    self.child_pid.store(0, Ordering::SeqCst);
                    *self.status.write().await = KernelStatus::Dead;
                    return Err(err);
                }
            };

        // Honor JEP 65 XPUB welcome when supported; timeout gracefully on legacy PUB sockets.
        if let Err(err) = wait_for_iopub_welcome(&mut iopub, IOPUB_WELCOME_TIMEOUT).await {
            debug!("iopub_welcome probe returned non-fatal error: {err}");
        }

        let mut shell = shell;
        if let Err(err) = probe_kernel_info(&mut shell, &session_id).await {
            warn!("initial kernel_info handshake did not complete cleanly: {err}");
        }

        {
            let mut proc_guard = self.process.lock().await;
            *proc_guard = Some(KernelProcessHandle {
                child,
                connection_file,
                connection_info: conn_info,
            });
        }
        {
            let mut ctrl_guard = self.control_channel.lock().await;
            *ctrl_guard = Some(control);
        }
        {
            let mut exec_guard = self.exec_channels.lock().await;
            *exec_guard = Some(ZmqExecChannels {
                session_id,
                shell,
                iopub,
            });
        }

        *self.status.write().await = KernelStatus::Idle;
        Ok(())
    }

    async fn send_control_interrupt(&self) -> OkureResult<()> {
        let mut ctrl_guard = self.control_channel.lock().await;
        let control = ctrl_guard
            .as_mut()
            .ok_or_else(|| OkureError::Kernel("control channel is not connected".to_string()))?;

        let msg: JupyterMessage = InterruptRequest {}.into();
        let req_id = msg.header.msg_id.clone();
        control
            .send(msg)
            .await
            .map_err(|e| OkureError::Kernel(format!("failed to send interrupt_request: {e}")))?;

        match timeout(CONTROL_REPLY_TIMEOUT, async {
            loop {
                match control.read().await {
                    Ok(reply) => {
                        if matches!(reply.content, JupyterMessageContent::InterruptReply(_))
                            && (reply.parent_header.is_none()
                                || matches_parent_msg_id(&reply, &req_id))
                        {
                            return Ok(());
                        }
                    }
                    Err(e) => {
                        return Err(OkureError::Kernel(format!(
                            "failed reading interrupt_reply: {e}"
                        )));
                    }
                }
            }
        })
        .await
        {
            Ok(res) => res,
            Err(_) => Err(OkureError::Kernel(
                "timed out waiting for interrupt_reply on control channel".to_string(),
            )),
        }
    }

    #[cfg(unix)]
    fn send_unix_sigint(&self) -> OkureResult<()> {
        let pid = self.child_pid.load(Ordering::SeqCst);
        if pid == 0 {
            return Err(OkureError::Kernel(
                "cannot send SIGINT: kernel process is not running".to_string(),
            ));
        }

        let output = std::process::Command::new("kill")
            .args(["-INT", &pid.to_string()])
            .output()
            .map_err(|e| OkureError::Kernel(format!("failed to invoke kill -INT: {e}")))?;

        if output.status.success() {
            Ok(())
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            Err(OkureError::Kernel(format!(
                "kill -INT {pid} failed: {}",
                stderr.trim()
            )))
        }
    }

    async fn teardown(&self, restart_hint: bool) -> OkureResult<()> {
        // 1. Best-effort graceful shutdown_request over control channel.
        if let Some(mut control) = self.control_channel.lock().await.take() {
            let msg: JupyterMessage = ShutdownRequest {
                restart: restart_hint,
            }
            .into();
            let _ = timeout(Duration::from_millis(800), control.send(msg)).await;
            let _ = timeout(Duration::from_millis(800), control.read()).await;
        }

        // 2. Drop shell/iopub channels.
        let _ = self.exec_channels.lock().await.take();

        // 3. Reap or terminate child process and remove connection file.
        if let Some(mut handle) = self.process.lock().await.take() {
            let exited = timeout(Duration::from_secs(2), handle.child.wait()).await;
            if !matches!(exited, Ok(Ok(_))) {
                let _ = handle.child.kill().await;
                let _ = timeout(Duration::from_secs(1), handle.child.wait()).await;
            }
            let _ = tokio::fs::remove_file(&handle.connection_file).await;
        }

        self.child_pid.store(0, Ordering::SeqCst);
        Ok(())
    }
}

#[async_trait]
impl KernelSession for LocalZmqKernelSession {
    fn spec(&self) -> &KernelSpecInfo {
        &self.spec
    }

    async fn status(&self) -> KernelStatus {
        *self.status.read().await
    }

    async fn execute_cell(
        &self,
        request: ExecuteRequest,
        event_tx: UnboundedSender<KernelEvent>,
    ) -> OkureResult<()> {
        let start = Instant::now();
        let mut guard = self.exec_channels.lock().await;
        let channels = guard
            .as_mut()
            .ok_or_else(|| OkureError::Kernel("kernel session is not running".to_string()))?;

        *self.status.write().await = KernelStatus::Busy;
        let _ = event_tx.send(KernelEvent::Started {
            cell_id: request.cell_id.clone(),
        });
        let _ = event_tx.send(KernelEvent::Status(KernelStatus::Busy));

        let proto_req = jupyter_protocol::ExecuteRequest {
            code: request.code,
            silent: request.silent,
            store_history: request.store_history,
            user_expressions: None,
            allow_stdin: false,
            stop_on_error: true,
        };
        let msg = JupyterMessage::new(proto_req, None).with_session(&channels.session_id);
        let parent_msg_id = msg.header.msg_id.clone();

        channels
            .shell
            .send(msg)
            .await
            .map_err(|e| OkureError::Kernel(format!("failed to send execute_request: {e}")))?;

        let mut got_execute_reply = false;
        let mut got_iopub_idle = false;
        let mut emitted_error = false;

        loop {
            if got_execute_reply && got_iopub_idle {
                break;
            }

            if !got_execute_reply {
                tokio::select! {
                    shell_res = channels.shell.read() => {
                        let reply = shell_res.map_err(|e| {
                            OkureError::Kernel(format!("failed reading shell reply: {e}"))
                        })?;
                        if matches_parent_msg_id(&reply, &parent_msg_id)
                            && matches!(reply.content, JupyterMessageContent::ExecuteReply(_))
                        {
                            got_execute_reply = true;
                            for ev in map_jupyter_message_to_events(&reply, emitted_error) {
                                if matches!(ev, KernelEvent::Error { .. }) {
                                    emitted_error = true;
                                }
                                let _ = event_tx.send(ev);
                            }
                        }
                    }
                    iopub_res = channels.iopub.read() => {
                        let msg = iopub_res.map_err(|e| {
                            OkureError::Kernel(format!("failed reading iopub stream: {e}"))
                        })?;
                        let is_ours = matches_parent_msg_id(&msg, &parent_msg_id);
                        if is_ours {
                            if matches!(
                                &msg.content,
                                JupyterMessageContent::Status(s) if s.execution_state == ExecutionState::Idle
                            ) {
                                got_iopub_idle = true;
                            }
                            for ev in map_jupyter_message_to_events(&msg, emitted_error) {
                                if matches!(ev, KernelEvent::Error { .. }) {
                                    emitted_error = true;
                                }
                                if let KernelEvent::Status(st) = ev {
                                    *self.status.write().await = st;
                                }
                                let _ = event_tx.send(ev);
                            }
                        }
                    }
                }
            } else {
                // ExecuteReply arrived; drain remaining IOPub messages until matching Idle or grace timeout.
                match timeout(IOPUB_DRAIN_AFTER_REPLY_TIMEOUT, channels.iopub.read()).await {
                    Ok(Ok(msg)) => {
                        if matches_parent_msg_id(&msg, &parent_msg_id) {
                            if matches!(
                                &msg.content,
                                JupyterMessageContent::Status(s) if s.execution_state == ExecutionState::Idle
                            ) {
                                got_iopub_idle = true;
                            }
                            for ev in map_jupyter_message_to_events(&msg, emitted_error) {
                                if matches!(ev, KernelEvent::Error { .. }) {
                                    emitted_error = true;
                                }
                                if let KernelEvent::Status(st) = ev {
                                    *self.status.write().await = st;
                                }
                                let _ = event_tx.send(ev);
                            }
                        }
                    }
                    Ok(Err(e)) => {
                        warn!("iopub error while draining trailing outputs: {e}");
                        break;
                    }
                    Err(_) => {
                        // Grace period expired without explicit Idle; finish cleanly.
                        break;
                    }
                }
            }
        }

        *self.status.write().await = KernelStatus::Idle;
        let _ = event_tx.send(KernelEvent::Status(KernelStatus::Idle));
        let _ = event_tx.send(KernelEvent::Completed {
            elapsed_ms: start.elapsed().as_millis() as u64,
        });
        Ok(())
    }

    async fn interrupt(&self) -> OkureResult<()> {
        match self.spec.interrupt_mode {
            InterruptMode::Message => {
                if self.send_control_interrupt().await.is_ok() {
                    return Ok(());
                }
                #[cfg(unix)]
                {
                    return self.send_unix_sigint();
                }
                #[cfg(not(unix))]
                {
                    Err(OkureError::Kernel(
                        "control channel interrupt failed and OS signal fallback is unavailable on this platform".to_string(),
                    ))
                }
            }
            InterruptMode::Signal => {
                // Prefer Control channel first when available; fall back to safe `kill -INT` on Unix.
                if self.send_control_interrupt().await.is_ok() {
                    return Ok(());
                }
                #[cfg(unix)]
                {
                    self.send_unix_sigint()
                }
                #[cfg(not(unix))]
                {
                    Err(OkureError::Kernel(
                        "interrupt_request failed and POSIX signal fallback is unavailable on this platform".to_string(),
                    ))
                }
            }
        }
    }

    async fn restart(&self) -> OkureResult<()> {
        *self.status.write().await = KernelStatus::Restarting;
        self.teardown(true).await?;
        self.spawn_and_connect().await
    }

    async fn inspect_variables(&self) -> OkureResult<Vec<VariableInfo>> {
        let Some(probe_code) = probe_code_for_language(self.spec.language) else {
            return Ok(Vec::new());
        };

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        self.execute_cell(ExecuteRequest::silent(probe_code), tx)
            .await?;

        let mut collected = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                KernelEvent::Stdout(s) => collected.push_str(&s),
                KernelEvent::DisplayData { data, .. } => {
                    if !collected.is_empty() {
                        collected.push('\n');
                    }
                    collected.push_str(&data);
                }
                _ => {}
            }
        }

        parse_variables_for_language(self.spec.language, &collected)
    }

    async fn shutdown(&self) -> OkureResult<()> {
        self.teardown(false).await?;
        *self.status.write().await = KernelStatus::Dead;
        Ok(())
    }
}

/// Builds a TCP localhost [`ConnectionInfo`] from 5 pre-allocated ports.
pub fn build_connection_info(
    ports: [u16; 5],
    key: String,
    kernel_name: Option<String>,
) -> ConnectionInfo {
    ConnectionInfo {
        ip: "127.0.0.1".to_string(),
        transport: Transport::TCP,
        shell_port: ports[0],
        iopub_port: ports[1],
        stdin_port: ports[2],
        control_port: ports[3],
        hb_port: ports[4],
        key,
        signature_scheme: "hmac-sha256".to_string(),
        kernel_name,
    }
}

/// Replaces `{connection_file}` placeholders across a kernelspec `argv` list.
pub fn substitute_connection_file(argv: &[String], connection_file: &Path) -> Vec<String> {
    let path_str = connection_file.to_string_lossy();
    argv.iter()
        .map(|arg| arg.replace("{connection_file}", &path_str))
        .collect()
}

/// Extracts stringified environment variables from a kernelspec JSON `env` map.
pub fn extract_env_vars(env: &Map<String, Value>) -> Vec<(String, String)> {
    env.iter()
        .filter_map(|(k, v)| match v {
            Value::String(s) => Some((k.clone(), s.clone())),
            Value::Number(n) => Some((k.clone(), n.to_string())),
            Value::Bool(b) => Some((k.clone(), b.to_string())),
            _ => None,
        })
        .collect()
}

async fn ensure_runtime_dir() -> OkureResult<PathBuf> {
    let preferred = jupyter_dirs::runtime_dir();
    if tokio::fs::create_dir_all(&preferred).await.is_ok() {
        return Ok(preferred);
    }
    let fallback = std::env::temp_dir().join("okure-kernels");
    tokio::fs::create_dir_all(&fallback).await?;
    Ok(fallback)
}

async fn connect_client_sockets(
    conn_info: &ConnectionInfo,
    session_id: &str,
    child: &mut Child,
) -> OkureResult<(
    ClientShellConnection,
    ClientIoPubConnection,
    ClientControlConnection,
)> {
    let identity = peer_identity_for_session(session_id)
        .map_err(|e| OkureError::Kernel(format!("invalid ZMQ peer identity: {e}")))?;

    let mut last_err = String::from("kernel sockets did not become reachable");
    for _ in 0..CONNECT_RETRY_LIMIT {
        if let Ok(Some(exit_status)) = child.try_wait() {
            return Err(OkureError::Kernel(format!(
                "kernel process exited prematurely with status {exit_status}"
            )));
        }

        match (
            create_client_shell_connection_with_identity(conn_info, session_id, identity.clone())
                .await,
            create_client_iopub_connection(conn_info, "", session_id).await,
            create_client_control_connection(conn_info, session_id).await,
        ) {
            (Ok(shell), Ok(iopub), Ok(control)) => return Ok((shell, iopub, control)),
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                last_err = e.to_string();
                sleep(CONNECT_RETRY_DELAY).await;
            }
        }
    }

    Err(OkureError::Kernel(format!(
        "timed out connecting to local ZMQ kernel sockets: {last_err}"
    )))
}

async fn probe_kernel_info(shell: &mut ClientShellConnection, session_id: &str) -> OkureResult<()> {
    let msg = JupyterMessage::new(KernelInfoRequest {}, None).with_session(session_id);
    let req_id = msg.header.msg_id.clone();
    shell
        .send(msg)
        .await
        .map_err(|e| OkureError::Kernel(format!("failed sending kernel_info_request: {e}")))?;

    match timeout(KERNEL_INFO_TIMEOUT, async {
        loop {
            match shell.read().await {
                Ok(reply) => {
                    if matches!(reply.content, JupyterMessageContent::KernelInfoReply(_))
                        && (reply.parent_header.is_none() || matches_parent_msg_id(&reply, &req_id))
                    {
                        return Ok(());
                    }
                }
                Err(e) => {
                    return Err(OkureError::Kernel(format!(
                        "failed reading kernel_info_reply: {e}"
                    )));
                }
            }
        }
    })
    .await
    {
        Ok(res) => res,
        Err(_) => Err(OkureError::Kernel(
            "timed out waiting for kernel_info_reply".to_string(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jupyter_protocol::{
        DisplayData, ExecuteReply, ExecutionCount, InterruptReply, Media, MediaType, ReplyStatus,
        Status, StreamContent,
    };
    use jupyter_zmq_client::{
        create_kernel_control_connection, create_kernel_iopub_connection,
        create_kernel_shell_connection,
    };
    use okure_core::kernel::{KernelLanguage, KernelTransport};
    use serde_json::json;

    #[test]
    fn builds_tcp_connection_info_with_hmac() {
        let info = build_connection_info(
            [50001, 50002, 50003, 50004, 50005],
            "secret-key".to_string(),
            Some("python3".to_string()),
        );
        assert_eq!(info.shell_url(), "tcp://127.0.0.1:50001");
        assert_eq!(info.iopub_url(), "tcp://127.0.0.1:50002");
        assert_eq!(info.stdin_url(), "tcp://127.0.0.1:50003");
        assert_eq!(info.control_url(), "tcp://127.0.0.1:50004");
        assert_eq!(info.hb_url(), "tcp://127.0.0.1:50005");
        assert_eq!(info.signature_scheme, "hmac-sha256");
    }

    #[test]
    fn substitutes_connection_file_in_exact_and_inline_args() {
        let argv = vec![
            "python3".to_string(),
            "-m".to_string(),
            "ipykernel_launcher".to_string(),
            "-f".to_string(),
            "{connection_file}".to_string(),
            "--extra={connection_file}".to_string(),
        ];
        let resolved = substitute_connection_file(&argv, Path::new("/tmp/conn.json"));
        assert_eq!(resolved[4], "/tmp/conn.json");
        assert_eq!(resolved[5], "--extra=/tmp/conn.json");
    }

    #[test]
    fn extracts_scalar_env_vars_and_skips_objects() {
        let mut env = Map::new();
        env.insert("A".to_string(), json!("hello"));
        env.insert("B".to_string(), json!(42));
        env.insert("C".to_string(), json!(true));
        env.insert("SKIP".to_string(), json!({"nested": 1}));

        let mut vars = extract_env_vars(&env);
        vars.sort();
        assert_eq!(
            vars,
            vec![
                ("A".to_string(), "hello".to_string()),
                ("B".to_string(), "42".to_string()),
                ("C".to_string(), "true".to_string()),
            ]
        );
    }

    #[tokio::test]
    async fn local_zmq_session_streams_events_and_interrupts_over_control_channel() {
        let (ports, listeners) = peek_ports_with_listeners(IpAddr::V4(Ipv4Addr::LOCALHOST), 5)
            .await
            .unwrap();
        let port_array: [u16; 5] = ports.try_into().unwrap();
        let conn_info = build_connection_info(
            port_array,
            "test-hmac-key".to_string(),
            Some("python3".to_string()),
        );
        drop(listeners);

        let kernel_sid = Uuid::new_v4().to_string();
        let mut k_shell = create_kernel_shell_connection(&conn_info, &kernel_sid)
            .await
            .unwrap();
        let mut k_iopub = create_kernel_iopub_connection(&conn_info, &kernel_sid)
            .await
            .unwrap();
        let mut k_control = create_kernel_control_connection(&conn_info, &kernel_sid)
            .await
            .unwrap();

        let client_sid = Uuid::new_v4().to_string();
        let identity = peer_identity_for_session(&client_sid).unwrap();
        let c_shell =
            create_client_shell_connection_with_identity(&conn_info, &client_sid, identity)
                .await
                .unwrap();
        let c_iopub = create_client_iopub_connection(&conn_info, "", &client_sid)
            .await
            .unwrap();
        let c_control = create_client_control_connection(&conn_info, &client_sid)
            .await
            .unwrap();

        // Allow PUB/SUB subscription handshake to settle.
        sleep(Duration::from_millis(50)).await;

        let kernel_task = tokio::spawn(async move {
            // 1. Handle execute_request on shell and publish outputs on iopub.
            let req = k_shell.read().await.unwrap();
            k_iopub
                .send(Status::busy().as_child_of(&req))
                .await
                .unwrap();
            k_iopub
                .send(StreamContent::stdout("hello zmq\n").as_child_of(&req))
                .await
                .unwrap();
            k_iopub
                .send(
                    DisplayData::new(Media::new(vec![MediaType::Png("base64png".to_string())]))
                        .as_child_of(&req),
                )
                .await
                .unwrap();
            k_shell
                .send(
                    ExecuteReply {
                        status: ReplyStatus::Ok,
                        execution_count: ExecutionCount::new(1),
                        ..Default::default()
                    }
                    .as_child_of(&req),
                )
                .await
                .unwrap();
            k_iopub
                .send(Status::idle().as_child_of(&req))
                .await
                .unwrap();

            // 2. Handle interrupt_request on control channel.
            let ctrl_req = k_control.read().await.unwrap();
            k_control
                .send(InterruptReply::new().as_child_of(&ctrl_req))
                .await
                .unwrap();
        });

        let session = LocalZmqKernelSession {
            spec: KernelSpecInfo {
                id: "test:python3".to_string(),
                name: "python3".to_string(),
                display_name: "Python 3 (Mock)".to_string(),
                language: KernelLanguage::Python,
                transport: KernelTransport::LocalZmq,
                argv: vec![],
                env: Map::new(),
                interrupt_mode: InterruptMode::Message,
                resource_dir: None,
                environment_hint: None,
            },
            working_dir: None,
            status: Arc::new(RwLock::new(KernelStatus::Idle)),
            exec_channels: Arc::new(Mutex::new(Some(ZmqExecChannels {
                session_id: client_sid,
                shell: c_shell,
                iopub: c_iopub,
            }))),
            control_channel: Arc::new(Mutex::new(Some(c_control))),
            process: Arc::new(Mutex::new(None)),
            child_pid: Arc::new(AtomicU32::new(0)),
        };

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        session
            .execute_cell(
                ExecuteRequest::interactive("cell-1", "print('hello zmq')"),
                tx,
            )
            .await
            .unwrap();

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }

        assert!(events.contains(&KernelEvent::Started {
            cell_id: "cell-1".to_string()
        }));
        assert!(events.contains(&KernelEvent::Stdout("hello zmq\n".to_string())));
        assert!(events.contains(&KernelEvent::DisplayData {
            mime: "image/png".to_string(),
            data: "base64png".to_string(),
        }));
        assert!(events.contains(&KernelEvent::ExecutionCount(1)));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, KernelEvent::Completed { .. }))
        );
        assert_eq!(session.status().await, KernelStatus::Idle);

        session.interrupt().await.unwrap();
        kernel_task.await.unwrap();
    }
}
