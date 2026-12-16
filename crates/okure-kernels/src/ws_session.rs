//! Remote Jupyter Server REST + WebSocket kernel session (`reqwest` rustls + `jupyter-websocket-client`).
//!
//! Supports standard Jupyter Server token authentication as well as custom proxy headers
//! such as Google Colab's `X-Colab-Runtime-Proxy-Token`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::{SinkExt as _, StreamExt as _};
use jupyter_protocol::{Channel, ExecutionState, JupyterMessage, JupyterMessageContent};
use jupyter_websocket_client::{JupyterWebSocketReader, JupyterWebSocketWriter, RemoteServer};
use okure_core::error::{OkureError, OkureResult};
use okure_core::kernel::{
    ExecuteRequest, InterruptMode, KernelEvent, KernelLanguage, KernelSession, KernelSpecInfo,
    KernelStatus, KernelTransport, VariableInfo,
};
use reqwest::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Map, json};
use tokio::sync::{Mutex, RwLock, mpsc::UnboundedSender};
use tokio::time::timeout;
use url::Url;
use uuid::Uuid;

use crate::protocol::{map_jupyter_message_to_events, matches_parent_msg_id};
use crate::variables::{parse_variables_for_language, probe_code_for_language};

/// Standard Google Colab proxy authentication header name.
pub const COLAB_PROXY_TOKEN_HEADER: &str = "X-Colab-Runtime-Proxy-Token";

const WS_DRAIN_AFTER_REPLY_TIMEOUT: Duration = Duration::from_millis(750);

/// Connection configuration for a remote Jupyter Server or Colab runtime proxy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteWsConfig {
    /// Base HTTP(S) URL of the Jupyter Server (e.g. `http://127.0.0.1:8888` or `https://host/user/alice`).
    pub base_url: String,
    /// Optional Jupyter authentication token (sent as `Authorization: token <tok>` and `?token=<tok>`).
    pub token: Option<String>,
    /// Extra HTTP headers attached to REST calls (e.g. `X-Colab-Runtime-Proxy-Token`).
    pub custom_headers: Vec<(String, String)>,
    /// Target kernelspec name requested on `POST /api/kernels` (e.g. `"python3"`).
    pub kernel_name: String,
    /// Language metadata for Variable Explorer and UI badges.
    pub language: KernelLanguage,
    /// Transport tag reported via [`KernelSpecInfo`].
    pub transport: KernelTransport,
    /// Stable Jupyter client session UUID used on WebSocket connections.
    pub session_id: String,
}

impl RemoteWsConfig {
    /// Creates a configuration pointing at `base_url` for `kernel_name`.
    pub fn new(base_url: impl Into<String>, kernel_name: impl Into<String>) -> Self {
        let name = kernel_name.into();
        let language = KernelLanguage::from_spec_str(&name);
        Self {
            base_url: normalize_base_url(&base_url.into()),
            token: None,
            custom_headers: Vec::new(),
            kernel_name: name,
            language: if language == KernelLanguage::Unknown {
                KernelLanguage::Python
            } else {
                language
            },
            transport: KernelTransport::RemoteWebSocket,
            session_id: Uuid::new_v4().to_string(),
        }
    }

    /// Parses a Jupyter Server URL (such as `http://127.0.0.1:8888/lab?token=abc`),
    /// stripping `/lab` or `/tree` suffixes and extracting any `token` query parameter.
    pub fn from_jupyter_url(raw_url: &str, kernel_name: impl Into<String>) -> OkureResult<Self> {
        let parsed = Url::parse(raw_url)
            .map_err(|e| OkureError::Kernel(format!("invalid remote Jupyter URL: {e}")))?;

        let scheme = parsed.scheme();
        if scheme != "http" && scheme != "https" {
            return Err(OkureError::Kernel(format!(
                "unsupported Jupyter server URL scheme `{scheme}` (expected http or https)"
            )));
        }

        let host = parsed
            .host_str()
            .ok_or_else(|| OkureError::Kernel("Jupyter URL missing host".to_string()))?;

        let port_part = parsed.port().map(|p| format!(":{p}")).unwrap_or_default();
        let clean_path = parsed
            .path()
            .trim_end_matches('/')
            .trim_end_matches("/lab")
            .trim_end_matches("/tree");

        let base_url = format!("{scheme}://{host}{port_part}{clean_path}");
        let token = parsed
            .query_pairs()
            .find(|(k, _)| k == "token")
            .map(|(_, v)| v.into_owned())
            .filter(|t| !t.is_empty());

        let mut cfg = Self::new(base_url, kernel_name);
        cfg.token = token;
        Ok(cfg)
    }

    /// Creates a Google Colab runtime proxy configuration attaching `X-Colab-Runtime-Proxy-Token`.
    pub fn colab_proxy(proxy_url: impl Into<String>, proxy_token: impl Into<String>) -> Self {
        let token = proxy_token.into();
        let mut cfg = Self::new(proxy_url, "python3");
        cfg.transport = KernelTransport::ColabProxy;
        cfg.custom_headers
            .push((COLAB_PROXY_TOKEN_HEADER.to_string(), token));
        cfg
    }

    /// Sets the Jupyter authentication token.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Adds a custom HTTP header (such as `X-Colab-Runtime-Proxy-Token` or `X-Api-Key`).
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.custom_headers.push((name.into(), value.into()));
        self
    }

    /// Overrides the kernel language metadata.
    pub fn with_language(mut self, language: KernelLanguage) -> Self {
        self.language = language;
        self
    }

    /// Overrides the Jupyter client session ID.
    pub fn with_session_id(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = session_id.into();
        self
    }

    /// Builds a REST endpoint URL under `{base_url}/api/{path}`.
    pub fn build_rest_url(&self, api_subpath: &str) -> OkureResult<Url> {
        let joined = format!(
            "{}/api/{}",
            normalize_base_url(&self.base_url),
            api_subpath.trim_start_matches('/')
        );
        let mut url = Url::parse(&joined)
            .map_err(|e| OkureError::Kernel(format!("invalid REST URL `{joined}`: {e}")))?;

        if let Some(tok) = &self.token
            && !tok.is_empty()
        {
            url.query_pairs_mut().append_pair("token", tok);
        }
        Ok(url)
    }

    /// Builds the WebSocket channels URL (`ws://` or `wss://`) for `kernel_id`.
    pub fn build_ws_url(&self, kernel_id: &str) -> OkureResult<Url> {
        let rest_base = normalize_base_url(&self.base_url);
        let ws_base = if let Some(rest) = rest_base.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if let Some(rest) = rest_base.strip_prefix("http://") {
            format!("ws://{rest}")
        } else {
            return Err(OkureError::Kernel(format!(
                "base URL `{rest_base}` must start with http:// or https://"
            )));
        };

        let joined = format!("{ws_base}/api/kernels/{kernel_id}/channels");
        let mut url = Url::parse(&joined)
            .map_err(|e| OkureError::Kernel(format!("invalid WebSocket URL `{joined}`: {e}")))?;

        {
            let mut pairs = url.query_pairs_mut();
            if let Some(tok) = &self.token
                && !tok.is_empty()
            {
                pairs.append_pair("token", tok);
            }
            if !self.session_id.is_empty() {
                pairs.append_pair("session_id", &self.session_id);
            }
        }

        Ok(url)
    }

    /// Builds the [`HeaderMap`] used for Jupyter Server REST calls.
    pub fn build_headers(&self) -> OkureResult<HeaderMap> {
        let mut headers = HeaderMap::new();
        let mut has_explicit_auth = false;

        for (raw_name, raw_value) in &self.custom_headers {
            let name = HeaderName::from_bytes(raw_name.as_bytes()).map_err(|e| {
                OkureError::Kernel(format!("invalid HTTP header name `{raw_name}`: {e}"))
            })?;
            let value = HeaderValue::from_str(raw_value).map_err(|e| {
                OkureError::Kernel(format!("invalid HTTP header value for `{raw_name}`: {e}"))
            })?;
            if name == AUTHORIZATION {
                has_explicit_auth = true;
            }
            headers.insert(name, value);
        }

        if !has_explicit_auth
            && let Some(tok) = &self.token
            && !tok.is_empty()
        {
            let auth_val = HeaderValue::from_str(&format!("token {tok}"))
                .map_err(|e| OkureError::Kernel(format!("invalid token header value: {e}")))?;
            headers.insert(AUTHORIZATION, auth_val);
        }

        Ok(headers)
    }
}

/// Kernel metadata returned by Jupyter Server `/api/kernels` REST endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteKernelRecord {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub last_activity: String,
    #[serde(default)]
    pub execution_state: String,
    #[serde(default)]
    pub connections: u64,
}

/// Pure-Rust Jupyter Server REST client backed by `reqwest` (`rustls`).
#[derive(Debug, Clone)]
pub struct RemoteJupyterRestClient {
    config: RemoteWsConfig,
    http: reqwest::Client,
}

impl RemoteJupyterRestClient {
    /// Creates a new REST client for `config`.
    ///
    /// Automatically bypasses system HTTP proxies when targeting loopback hosts
    /// (`127.0.0.1`, `localhost`, `::1`) such as local Jupyter servers or SSH tunnels.
    pub fn new(config: RemoteWsConfig) -> OkureResult<Self> {
        let default_headers = config.build_headers()?;
        let mut builder = reqwest::Client::builder().default_headers(default_headers);
        if is_loopback_base_url(&config.base_url) {
            builder = builder.no_proxy();
        }
        let http = builder
            .build()
            .map_err(|e| OkureError::Kernel(format!("failed to initialize HTTP client: {e}")))?;

        Ok(Self { config, http })
    }

    /// Returns the underlying [`RemoteWsConfig`].
    pub fn config(&self) -> &RemoteWsConfig {
        &self.config
    }

    /// Lists active remote kernels (`GET /api/kernels`).
    pub async fn list_kernels(&self) -> OkureResult<Vec<RemoteKernelRecord>> {
        let url = self.config.build_rest_url("kernels")?;
        let resp = self
            .http
            .get(url)
            .send()
            .await
            .map_err(|e| OkureError::Kernel(format!("GET /api/kernels failed: {e}")))?;
        let resp = ensure_success(resp, "GET /api/kernels").await?;
        resp.json::<Vec<RemoteKernelRecord>>()
            .await
            .map_err(|e| OkureError::Kernel(format!("invalid /api/kernels response: {e}")))
    }

    /// Starts a new remote kernel (`POST /api/kernels`).
    pub async fn create_kernel(&self, kernel_name: &str) -> OkureResult<RemoteKernelRecord> {
        let url = self.config.build_rest_url("kernels")?;
        let resp = self
            .http
            .post(url)
            .json(&json!({ "name": kernel_name }))
            .send()
            .await
            .map_err(|e| OkureError::Kernel(format!("POST /api/kernels failed: {e}")))?;
        let resp = ensure_success(resp, "POST /api/kernels").await?;
        resp.json::<RemoteKernelRecord>()
            .await
            .map_err(|e| OkureError::Kernel(format!("invalid create kernel response: {e}")))
    }

    /// Interrupts a remote kernel (`POST /api/kernels/{id}/interrupt`).
    pub async fn interrupt_kernel(&self, kernel_id: &str) -> OkureResult<()> {
        let url = self
            .config
            .build_rest_url(&format!("kernels/{kernel_id}/interrupt"))?;
        let resp = self
            .http
            .post(url)
            .send()
            .await
            .map_err(|e| OkureError::Kernel(format!("POST interrupt failed: {e}")))?;
        let _ = ensure_success(resp, "POST /api/kernels/{id}/interrupt").await?;
        Ok(())
    }

    /// Restarts a remote kernel (`POST /api/kernels/{id}/restart`).
    pub async fn restart_kernel(&self, kernel_id: &str) -> OkureResult<()> {
        let url = self
            .config
            .build_rest_url(&format!("kernels/{kernel_id}/restart"))?;
        let resp = self
            .http
            .post(url)
            .send()
            .await
            .map_err(|e| OkureError::Kernel(format!("POST restart failed: {e}")))?;
        let _ = ensure_success(resp, "POST /api/kernels/{id}/restart").await?;
        Ok(())
    }

    /// Shuts down and deletes a remote kernel (`DELETE /api/kernels/{id}`).
    pub async fn delete_kernel(&self, kernel_id: &str) -> OkureResult<()> {
        let url = self
            .config
            .build_rest_url(&format!("kernels/{kernel_id}"))?;
        let resp = self
            .http
            .delete(url)
            .send()
            .await
            .map_err(|e| OkureError::Kernel(format!("DELETE kernel failed: {e}")))?;
        let _ = ensure_success(resp, "DELETE /api/kernels/{id}").await?;
        Ok(())
    }
}

struct WsChannels {
    writer: JupyterWebSocketWriter,
    reader: JupyterWebSocketReader,
}

/// Remote Jupyter kernel session backed by Jupyter Server REST + `jupyter-websocket-client`.
pub struct RemoteWsKernelSession {
    spec: KernelSpecInfo,
    rest: RemoteJupyterRestClient,
    kernel_id: String,
    status: Arc<RwLock<KernelStatus>>,
    ws: Arc<Mutex<Option<WsChannels>>>,
}

impl RemoteWsKernelSession {
    /// Creates a new kernel on the remote Jupyter Server (`POST /api/kernels`) and connects
    /// to its `/api/kernels/{id}/channels` WebSocket stream.
    pub async fn start(config: RemoteWsConfig) -> OkureResult<Self> {
        let rest = RemoteJupyterRestClient::new(config.clone())?;
        let record = rest.create_kernel(&config.kernel_name).await?;
        let session = Self::from_parts(config, rest, record.id);
        session.connect_ws().await?;
        *session.status.write().await = KernelStatus::Idle;
        Ok(session)
    }

    /// Attaches to an already-running remote kernel by `kernel_id` and opens its channels WebSocket.
    pub async fn attach(config: RemoteWsConfig, kernel_id: impl Into<String>) -> OkureResult<Self> {
        let rest = RemoteJupyterRestClient::new(config.clone())?;
        let session = Self::from_parts(config, rest, kernel_id.into());
        session.connect_ws().await?;
        *session.status.write().await = KernelStatus::Idle;
        Ok(session)
    }

    /// Returns the remote kernel UUID assigned by the Jupyter Server.
    pub fn kernel_id(&self) -> &str {
        &self.kernel_id
    }

    /// Returns the underlying [`RemoteJupyterRestClient`].
    pub fn rest_client(&self) -> &RemoteJupyterRestClient {
        &self.rest
    }

    fn from_parts(
        config: RemoteWsConfig,
        rest: RemoteJupyterRestClient,
        kernel_id: String,
    ) -> Self {
        let display_name = match config.transport {
            KernelTransport::ColabProxy => format!("Colab ({})", config.kernel_name),
            _ => format!("Remote ({})", config.kernel_name),
        };
        let spec = KernelSpecInfo {
            id: format!("remote:{kernel_id}"),
            name: config.kernel_name.clone(),
            display_name,
            language: config.language,
            transport: config.transport.clone(),
            argv: Vec::new(),
            env: Map::new(),
            interrupt_mode: InterruptMode::Message,
            resource_dir: None,
            environment_hint: Some(config.base_url.clone()),
        };

        Self {
            spec,
            rest,
            kernel_id,
            status: Arc::new(RwLock::new(KernelStatus::Starting)),
            ws: Arc::new(Mutex::new(None)),
        }
    }

    async fn connect_ws(&self) -> OkureResult<()> {
        let cfg = self.rest.config();
        let token = cfg.token.clone().unwrap_or_else(|| {
            cfg.custom_headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(COLAB_PROXY_TOKEN_HEADER))
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        });

        let server = RemoteServer {
            base_url: normalize_base_url(&cfg.base_url),
            token,
        };

        let (socket, _response) = server
            .connect_to_kernel_with_session(&self.kernel_id, Some(&cfg.session_id))
            .await
            .map_err(|e| {
                OkureError::Kernel(format!(
                    "failed connecting WebSocket to kernel `{}`: {e}",
                    self.kernel_id
                ))
            })?;

        let (writer, reader) = socket.split();
        *self.ws.lock().await = Some(WsChannels { writer, reader });
        Ok(())
    }
}

#[async_trait]
impl KernelSession for RemoteWsKernelSession {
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

        if self.ws.lock().await.is_none() {
            self.connect_ws().await?;
        }

        let mut ws_guard = self.ws.lock().await;
        let channels = ws_guard
            .as_mut()
            .ok_or_else(|| OkureError::Kernel("remote WebSocket is not connected".to_string()))?;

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
        let msg = JupyterMessage::new(proto_req, None)
            .with_session(&self.rest.config().session_id)
            .with_channel(Channel::Shell);
        let parent_msg_id = msg.header.msg_id.clone();

        channels
            .writer
            .send(msg)
            .await
            .map_err(|e| OkureError::Kernel(format!("failed sending WS execute_request: {e}")))?;

        let mut got_execute_reply = false;
        let mut got_iopub_idle = false;
        let mut emitted_error = false;

        while !(got_execute_reply && got_iopub_idle) {
            let next_item = if !got_execute_reply {
                channels.reader.next().await
            } else {
                match timeout(WS_DRAIN_AFTER_REPLY_TIMEOUT, channels.reader.next()).await {
                    Ok(item) => item,
                    Err(_) => break,
                }
            };

            let Some(msg_res) = next_item else {
                *ws_guard = None;
                *self.status.write().await = KernelStatus::Dead;
                return Err(OkureError::Kernel(
                    "remote kernel WebSocket closed during execution".to_string(),
                ));
            };

            let msg = msg_res
                .map_err(|e| OkureError::Kernel(format!("failed decoding WS message: {e}")))?;

            if !matches_parent_msg_id(&msg, &parent_msg_id) {
                continue;
            }

            if matches!(msg.content, JupyterMessageContent::ExecuteReply(_)) {
                got_execute_reply = true;
            }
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

        *self.status.write().await = KernelStatus::Idle;
        let _ = event_tx.send(KernelEvent::Status(KernelStatus::Idle));
        let _ = event_tx.send(KernelEvent::Completed {
            elapsed_ms: start.elapsed().as_millis() as u64,
        });
        Ok(())
    }

    async fn interrupt(&self) -> OkureResult<()> {
        self.rest.interrupt_kernel(&self.kernel_id).await
    }

    async fn restart(&self) -> OkureResult<()> {
        *self.status.write().await = KernelStatus::Restarting;
        *self.ws.lock().await = None;
        self.rest.restart_kernel(&self.kernel_id).await?;
        self.connect_ws().await?;
        *self.status.write().await = KernelStatus::Idle;
        Ok(())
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
        *self.ws.lock().await = None;
        self.rest.delete_kernel(&self.kernel_id).await?;
        *self.status.write().await = KernelStatus::Dead;
        Ok(())
    }
}

fn normalize_base_url(url: &str) -> String {
    url.trim().trim_end_matches('/').to_string()
}

fn is_loopback_base_url(base_url: &str) -> bool {
    let Ok(parsed) = Url::parse(base_url) else {
        return false;
    };
    matches!(
        parsed.host_str(),
        Some("localhost" | "127.0.0.1" | "::1" | "[::1]")
    )
}

async fn ensure_success(resp: reqwest::Response, op: &str) -> OkureResult<reqwest::Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    Err(OkureError::Kernel(format!(
        "{op} returned HTTP {status}: {}",
        body.trim()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn constructs_rest_and_ws_urls_from_jupyter_url() {
        let cfg = RemoteWsConfig::from_jupyter_url(
            "https://gpu.example.com:8443/user/arufa/lab?token=secret+123",
            "python3",
        )
        .unwrap()
        .with_session_id("sess-42");

        let rest = cfg.build_rest_url("kernels").unwrap();
        assert_eq!(
            rest.as_str(),
            "https://gpu.example.com:8443/user/arufa/api/kernels?token=secret+123"
        );

        let ws = cfg.build_ws_url("k-99").unwrap();
        assert_eq!(
            ws.as_str(),
            "wss://gpu.example.com:8443/user/arufa/api/kernels/k-99/channels?token=secret+123&session_id=sess-42"
        );
    }

    #[test]
    fn builds_colab_and_token_headers() {
        let colab = RemoteWsConfig::colab_proxy("https://colab-proxy.example.com/", "proxy-tok")
            .with_token("jup-tok")
            .with_header("X-Custom-Agent", "okure");

        let headers = colab.build_headers().unwrap();
        assert_eq!(
            headers
                .get(COLAB_PROXY_TOKEN_HEADER)
                .and_then(|v| v.to_str().ok()),
            Some("proxy-tok")
        );
        assert_eq!(
            headers.get(AUTHORIZATION).and_then(|v| v.to_str().ok()),
            Some("token jup-tok")
        );
        assert_eq!(
            headers.get("x-custom-agent").and_then(|v| v.to_str().ok()),
            Some("okure")
        );
        assert_eq!(colab.transport, KernelTransport::ColabProxy);
    }

    #[tokio::test]
    async fn mock_rest_server_handles_kernel_lifecycle_and_colab_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server_task = tokio::spawn(async move {
            let mut observed_requests = Vec::new();
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let n = stream.read(&mut buf).await.unwrap();
                let req_text = String::from_utf8_lossy(&buf[..n]).into_owned();
                let first_line = req_text.lines().next().unwrap_or("").to_string();
                let has_colab_hdr = req_text
                    .to_ascii_lowercase()
                    .contains("x-colab-runtime-proxy-token: colab-secret");
                observed_requests.push((first_line.clone(), has_colab_hdr));

                let (status_line, body) = if first_line.starts_with("POST /api/kernels ") {
                    (
                        "HTTP/1.1 201 Created",
                        r#"{"id":"kern-1","name":"python3","last_activity":"2026-01-01T00:00:00Z","execution_state":"idle","connections":0}"#,
                    )
                } else if first_line.starts_with("POST /api/kernels/kern-1/interrupt")
                    || first_line.starts_with("POST /api/kernels/kern-1/restart")
                    || first_line.starts_with("DELETE /api/kernels/kern-1")
                {
                    ("HTTP/1.1 204 No Content", "")
                } else {
                    ("HTTP/1.1 404 Not Found", "not found")
                };

                let response = format!(
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
            observed_requests
        });

        let cfg = RemoteWsConfig::colab_proxy(format!("http://{addr}"), "colab-secret");
        let client = RemoteJupyterRestClient::new(cfg).unwrap();

        let created = client.create_kernel("python3").await.unwrap();
        assert_eq!(created.id, "kern-1");
        assert_eq!(created.name, "python3");

        client.interrupt_kernel("kern-1").await.unwrap();
        client.restart_kernel("kern-1").await.unwrap();
        client.delete_kernel("kern-1").await.unwrap();

        let observed = server_task.await.unwrap();
        assert_eq!(observed.len(), 4);
        assert!(observed.iter().all(|(_, has_hdr)| *has_hdr));
    }
}
