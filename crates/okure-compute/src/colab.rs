use std::fmt;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chrono::{DateTime, Utc};
use rand::RngCore;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use url::Url;
use uuid::Uuid;

use okure_core::compute::Accelerator;
use okure_core::error::{OkureError, OkureResult};
use okure_core::settings::ColabSettings;

/// Default Google OAuth 2.0 scopes requested by `googlecolab/colab-vscode`.
pub const COLAB_OAUTH_SCOPES: &str = "profile email https://www.googleapis.com/auth/colaboratory";

/// Client agent header used by the open `googlecolab/colab-vscode` protocol.
pub const COLAB_CLIENT_AGENT: &str = "vscode";

/// PKCE + CSRF state session for Google Colab OAuth 2.0 loopback authentication.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColabAuthSession {
    pub authorization_url: String,
    pub code_verifier: String,
    pub code_challenge: String,
    pub code_challenge_method: String,
    pub state: String,
    pub redirect_uri: String,
}

impl fmt::Debug for ColabAuthSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColabAuthSession")
            .field("authorization_url", &self.authorization_url)
            .field("code_verifier", &"<redacted>")
            .field("code_challenge", &self.code_challenge)
            .field("code_challenge_method", &self.code_challenge_method)
            .field("state", &"<redacted>")
            .field("redirect_uri", &self.redirect_uri)
            .finish()
    }
}

/// OAuth 2.0 token response returned by Google's token endpoint.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColabTokenResponse {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_in: u64,
    pub token_type: String,
    pub scope: Option<String>,
    pub obtained_at: DateTime<Utc>,
}

impl fmt::Debug for ColabTokenResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColabTokenResponse")
            .field("access_token", &"<redacted>")
            .field("has_refresh_token", &self.refresh_token.is_some())
            .field("expires_in", &self.expires_in)
            .field("token_type", &self.token_type)
            .field("scope", &self.scope)
            .field("obtained_at", &self.obtained_at)
            .finish()
    }
}

impl ColabTokenResponse {
    /// Returns true when the access token has expired (with a 60-second safety margin).
    pub fn is_expired(&self) -> bool {
        let elapsed = Utc::now()
            .signed_duration_since(self.obtained_at)
            .num_seconds();
        elapsed.max(0) as u64 + 60 >= self.expires_in
    }
}

/// Callback query parameters extracted from the local loopback OAuth redirect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColabCallbackResult {
    pub code: String,
    pub state: String,
}

/// Provisioned Google Colab runtime endpoint ready for `okure-kernels::RemoteWsKernelSession`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColabRuntimeEndpoint {
    pub proxy_url: String,
    pub proxy_token: String,
    pub runtime_id: String,
    pub accelerator: Accelerator,
    pub extra_headers: Vec<(String, String)>,
}

impl fmt::Debug for ColabRuntimeEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColabRuntimeEndpoint")
            .field("proxy_url", &self.proxy_url)
            .field("proxy_token", &"<redacted>")
            .field("runtime_id", &self.runtime_id)
            .field("accelerator", &self.accelerator)
            .field("extra_headers_count", &self.extra_headers.len())
            .finish()
    }
}

/// Colab backend variant and accelerator parameters sent during `/tun/m/assign`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColabAcceleratorParams {
    pub variant: &'static str,
    pub accelerator: Option<&'static str>,
}

#[derive(Debug, Deserialize)]
struct RawOAuthTokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default = "default_expires_in")]
    expires_in: u64,
    #[serde(default = "default_token_type")]
    token_type: String,
    #[serde(default)]
    scope: Option<String>,
}

fn default_expires_in() -> u64 {
    3600
}

fn default_token_type() -> String {
    "Bearer".to_string()
}

#[derive(Debug, Deserialize)]
struct ColabAssignResponse {
    #[serde(default)]
    token: Option<String>,
    #[serde(default)]
    endpoint: Option<String>,
    #[serde(rename = "runtimeProxyInfo", alias = "runtime_proxy_info", default)]
    runtime_proxy_info: Option<ColabRuntimeProxyInfo>,
    #[serde(default)]
    outcome: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct ColabRuntimeProxyInfo {
    url: String,
    token: String,
}

#[derive(Debug, Deserialize)]
struct ColabUnassignXsrfResponse {
    #[serde(default)]
    token: Option<String>,
}

/// Local loopback HTTP server (`http://127.0.0.1:<port>/callback`) for Google OAuth 2.0 PKCE.
pub struct ColabLoopbackListener {
    listener: TcpListener,
    local_port: u16,
}

impl fmt::Debug for ColabLoopbackListener {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColabLoopbackListener")
            .field("local_port", &self.local_port)
            .finish()
    }
}

impl ColabLoopbackListener {
    /// Binds `127.0.0.1:<port>`. Pass `0` to bind an OS-assigned ephemeral port.
    pub async fn bind(port: u16) -> OkureResult<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))
            .await
            .map_err(|err| {
                OkureError::Compute(format!(
                    "Failed to bind Colab OAuth loopback listener on 127.0.0.1:{port}: {err}"
                ))
            })?;
        let local_port = listener.local_addr()?.port();
        Ok(Self {
            listener,
            local_port,
        })
    }

    /// Returns the actual bound TCP port.
    pub fn local_port(&self) -> u16 {
        self.local_port
    }

    /// Returns the exact loopback redirect URI (`http://127.0.0.1:<port>/callback`).
    pub fn redirect_uri(&self) -> String {
        format!("http://127.0.0.1:{}/callback", self.local_port)
    }

    /// Waits for a single OAuth redirect callback and verifies CSRF `state`.
    pub async fn wait_for_callback(
        self,
        expected_state: &str,
        timeout: Duration,
    ) -> OkureResult<ColabCallbackResult> {
        let (mut stream, _) = tokio::time::timeout(timeout, self.listener.accept())
            .await
            .map_err(|_| {
                OkureError::Compute("Timed out waiting for Google Colab OAuth callback".to_string())
            })?
            .map_err(|err| {
                OkureError::Compute(format!("Failed accepting OAuth callback connection: {err}"))
            })?;

        let mut buf = vec![0u8; 8192];
        let n = tokio::time::timeout(Duration::from_secs(5), stream.read(&mut buf))
            .await
            .map_err(|_| {
                OkureError::Compute("Timed out reading OAuth callback HTTP request".to_string())
            })??;

        let request_text = String::from_utf8_lossy(&buf[..n]);
        let request_line = request_text.lines().next().unwrap_or("");
        let target_path = request_line.split_whitespace().nth(1).unwrap_or("");

        let parsed_url = Url::parse(&format!(
            "http://127.0.0.1:{}{target_path}",
            self.local_port
        ))
        .map_err(|err| OkureError::Compute(format!("Invalid OAuth callback request URI: {err}")))?;

        if parsed_url.path() != "/callback" {
            let _ = write_http_response(
                &mut stream,
                404,
                "Not Found",
                "Okure OAuth callback endpoint expects /callback.",
            )
            .await;
            return Err(OkureError::Compute(format!(
                "Unexpected OAuth callback path `{}`",
                parsed_url.path()
            )));
        }

        let mut code: Option<String> = None;
        let mut state: Option<String> = None;
        let mut oauth_error: Option<String> = None;

        for (k, v) in parsed_url.query_pairs() {
            match k.as_ref() {
                "code" => code = Some(v.into_owned()),
                "state" => state = Some(v.into_owned()),
                "error" => oauth_error = Some(v.into_owned()),
                _ => {}
            }
        }

        if let Some(err_code) = oauth_error {
            let _ = write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "Google Colab sign-in was cancelled or denied. You may close this tab.",
            )
            .await;
            return Err(OkureError::Compute(format!(
                "Google Colab OAuth returned error `{err_code}`"
            )));
        }

        let returned_state = state.ok_or_else(|| {
            OkureError::Compute("Missing OAuth CSRF state parameter in callback".to_string())
        })?;
        if returned_state != expected_state {
            let _ = write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "CSRF state mismatch. Authentication rejected. You may close this tab.",
            )
            .await;
            return Err(OkureError::Compute(
                "OAuth CSRF state mismatch in Colab callback".to_string(),
            ));
        }

        let auth_code = code.filter(|c| !c.trim().is_empty()).ok_or_else(|| {
            OkureError::Compute("Missing OAuth authorization code in callback".to_string())
        })?;

        let _ = write_http_response(
            &mut stream,
            200,
            "OK",
            "Okure connected to Google Colab (^v^). You may close this browser tab.",
        )
        .await;

        Ok(ColabCallbackResult {
            code: auth_code,
            state: returned_state,
        })
    }
}

async fn write_http_response(
    stream: &mut tokio::net::TcpStream,
    status_code: u16,
    reason: &str,
    message: &str,
) -> OkureResult<()> {
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>Okure Colab Auth</title></head>\
         <body style=\"font-family:sans-serif;padding:2rem;\"><h2>Okure</h2><p>{message}</p></body></html>"
    );
    let response = format!(
        "HTTP/1.1 {status_code} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
        html.len()
    );
    stream.write_all(response.as_bytes()).await?;
    stream.shutdown().await?;
    Ok(())
}

/// Google Colab interactive cloud runtime provider following `googlecolab/colab-vscode`.
#[derive(Clone)]
pub struct ColabProvider {
    settings: ColabSettings,
    client: Client,
}

impl fmt::Debug for ColabProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColabProvider")
            .field("client_id", &self.settings.client_id)
            .field("redirect_port", &self.settings.redirect_port)
            .field("auth_endpoint", &self.settings.auth_endpoint)
            .field("token_endpoint", &self.settings.token_endpoint)
            .field("backend_url", &self.settings.backend_url)
            .finish()
    }
}

impl ColabProvider {
    /// Creates a new [`ColabProvider`] from [`ColabSettings`].
    pub fn new(settings: ColabSettings) -> OkureResult<Self> {
        let mut builder = Client::builder().user_agent("okure-compute/0.1");
        if is_loopback_url(&settings.token_endpoint) || is_loopback_url(&settings.backend_url) {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|err| OkureError::Compute(format!("Failed to build HTTP client: {err}")))?;
        Ok(Self { settings, client })
    }

    /// Returns the active [`ColabSettings`].
    pub fn settings(&self) -> &ColabSettings {
        &self.settings
    }

    /// Maps an Okure [`Accelerator`] to Colab's `variant` and `accelerator` query parameters.
    pub fn accelerator_params(accelerator: Accelerator) -> ColabAcceleratorParams {
        match accelerator {
            Accelerator::Cpu => ColabAcceleratorParams {
                variant: "DEFAULT",
                accelerator: None,
            },
            Accelerator::GpuT4x2 => ColabAcceleratorParams {
                variant: "GPU",
                accelerator: Some("T4"),
            },
            Accelerator::GpuP100 => ColabAcceleratorParams {
                variant: "GPU",
                accelerator: Some("P100"),
            },
            Accelerator::GpuL4 => ColabAcceleratorParams {
                variant: "GPU",
                accelerator: Some("L4"),
            },
            Accelerator::GpuA100 => ColabAcceleratorParams {
                variant: "GPU",
                accelerator: Some("A100"),
            },
            Accelerator::GpuG4 => ColabAcceleratorParams {
                variant: "GPU",
                accelerator: Some("G4"),
            },
            Accelerator::TpuV3_8 => ColabAcceleratorParams {
                variant: "TPU",
                accelerator: Some("V3_8"),
            },
            Accelerator::TpuV5e => ColabAcceleratorParams {
                variant: "TPU",
                accelerator: Some("V5E1"),
            },
        }
    }

    /// Builds an OAuth 2.0 PKCE (`S256`) + CSRF state session using `settings.redirect_port`.
    pub fn build_auth_session(&self) -> OkureResult<ColabAuthSession> {
        self.build_auth_session_for_port(self.settings.redirect_port)
    }

    /// Builds an OAuth 2.0 PKCE (`S256`) + CSRF state session for a specific loopback port.
    pub fn build_auth_session_for_port(&self, port: u16) -> OkureResult<ColabAuthSession> {
        if self.settings.client_id.trim().is_empty() {
            return Err(OkureError::Compute(
                "Colab OAuth client_id is not configured".to_string(),
            ));
        }

        let code_verifier = generate_random_urlsafe_token(32);
        let code_challenge = compute_pkce_s256_challenge(&code_verifier);
        let state = generate_random_urlsafe_token(24);
        let redirect_uri = format!("http://127.0.0.1:{port}/callback");

        let mut auth_url = Url::parse(&self.settings.auth_endpoint).map_err(|err| {
            OkureError::Compute(format!(
                "Invalid Colab auth_endpoint `{}`: {err}",
                self.settings.auth_endpoint
            ))
        })?;

        auth_url
            .query_pairs_mut()
            .append_pair("client_id", self.settings.client_id.trim())
            .append_pair("redirect_uri", &redirect_uri)
            .append_pair("response_type", "code")
            .append_pair("scope", COLAB_OAUTH_SCOPES)
            .append_pair("code_challenge", &code_challenge)
            .append_pair("code_challenge_method", "S256")
            .append_pair("state", &state)
            .append_pair("access_type", "offline")
            .append_pair("prompt", "consent");

        Ok(ColabAuthSession {
            authorization_url: auth_url.into(),
            code_verifier,
            code_challenge,
            code_challenge_method: "S256".to_string(),
            state,
            redirect_uri,
        })
    }

    /// Binds a local loopback callback listener on `settings.redirect_port`.
    pub async fn bind_loopback_listener(&self) -> OkureResult<ColabLoopbackListener> {
        ColabLoopbackListener::bind(self.settings.redirect_port).await
    }

    /// Exchanges an authorization code for OAuth tokens after validating CSRF `state`.
    pub async fn exchange_code(
        &self,
        session: &ColabAuthSession,
        code: &str,
        returned_state: &str,
    ) -> OkureResult<ColabTokenResponse> {
        if returned_state != session.state {
            return Err(OkureError::Compute(
                "OAuth CSRF state mismatch during Colab code exchange".to_string(),
            ));
        }
        if code.trim().is_empty() {
            return Err(OkureError::Compute(
                "OAuth authorization code cannot be empty".to_string(),
            ));
        }

        let mut form: Vec<(&str, String)> = vec![
            ("grant_type", "authorization_code".to_string()),
            ("code", code.trim().to_string()),
            ("redirect_uri", session.redirect_uri.clone()),
            ("client_id", self.settings.client_id.trim().to_string()),
            ("code_verifier", session.code_verifier.clone()),
        ];
        if let Some(secret) = self.settings.client_secret.as_deref()
            && !secret.trim().is_empty()
        {
            form.push(("client_secret", secret.trim().to_string()));
        }

        self.request_tokens(&form).await
    }

    /// Refreshes an expired Colab OAuth access token using a refresh token.
    pub async fn refresh_token(&self, refresh_token: &str) -> OkureResult<ColabTokenResponse> {
        if refresh_token.trim().is_empty() {
            return Err(OkureError::Compute(
                "Colab refresh_token cannot be empty".to_string(),
            ));
        }

        let mut form: Vec<(&str, String)> = vec![
            ("grant_type", "refresh_token".to_string()),
            ("refresh_token", refresh_token.trim().to_string()),
            ("client_id", self.settings.client_id.trim().to_string()),
        ];
        if let Some(secret) = self.settings.client_secret.as_deref()
            && !secret.trim().is_empty()
        {
            form.push(("client_secret", secret.trim().to_string()));
        }

        self.request_tokens(&form).await
    }

    /// Provisions a Colab runtime (CPU/T4/L4/A100/G4/TPU) via `/tun/m/assign`.
    ///
    /// Supports both the two-step XSRF handshake (`GET` -> `X-Goog-Colab-Token` -> `POST`)
    /// used by `googlecolab/colab-vscode` and direct assignment responses.
    pub async fn assign_runtime(
        &self,
        accelerator: Accelerator,
        access_token: &str,
    ) -> OkureResult<ColabRuntimeEndpoint> {
        if access_token.trim().is_empty() {
            return Err(OkureError::Compute(
                "Colab access_token cannot be empty".to_string(),
            ));
        }

        let params = Self::accelerator_params(accelerator);
        let notebook_hash = Uuid::new_v4().simple().to_string();
        let backend = self.settings.backend_url.trim_end_matches('/');

        let mut assign_url = Url::parse(&format!("{backend}/tun/m/assign")).map_err(|err| {
            OkureError::Compute(format!("Invalid Colab backend_url `{backend}`: {err}"))
        })?;
        {
            let mut pairs = assign_url.query_pairs_mut();
            pairs.append_pair("nbh", &notebook_hash);
            pairs.append_pair("variant", params.variant);
            if let Some(acc) = params.accelerator {
                pairs.append_pair("accelerator", acc);
            }
        }

        // Step 1: GET /tun/m/assign (obtains XSRF token or existing assignment)
        let first_resp = self
            .client
            .get(assign_url.clone())
            .bearer_auth(access_token)
            .header("X-Colab-Client-Agent", COLAB_CLIENT_AGENT)
            .send()
            .await
            .map_err(|err| {
                OkureError::Compute(format!("Colab runtime assign GET failed: {err}"))
            })?;

        let first_status = first_resp.status();
        let first_body = first_resp.text().await.map_err(|err| {
            OkureError::Compute(format!("Failed reading Colab assign GET body: {err}"))
        })?;
        if !first_status.is_success() {
            return Err(OkureError::Compute(format!(
                "Colab runtime assign GET returned HTTP {first_status}: {first_body}"
            )));
        }

        let parsed_first: ColabAssignResponse =
            serde_json::from_str(strip_xssi_prefix(&first_body)).map_err(|err| {
                OkureError::Compute(format!("Failed parsing Colab assign GET JSON: {err}"))
            })?;

        let final_assign = if parsed_first.runtime_proxy_info.is_some() {
            parsed_first
        } else {
            let xsrf_token = parsed_first.token.ok_or_else(|| {
                OkureError::Compute(
                    "Colab assign response contained neither runtimeProxyInfo nor XSRF token"
                        .to_string(),
                )
            })?;

            // Step 2: POST /tun/m/assign with X-Goog-Colab-Token
            let post_resp = self
                .client
                .post(assign_url)
                .bearer_auth(access_token)
                .header("X-Colab-Client-Agent", COLAB_CLIENT_AGENT)
                .header("X-Goog-Colab-Token", xsrf_token)
                .send()
                .await
                .map_err(|err| {
                    OkureError::Compute(format!("Colab runtime assign POST failed: {err}"))
                })?;

            let post_status = post_resp.status();
            let post_body = post_resp.text().await.map_err(|err| {
                OkureError::Compute(format!("Failed reading Colab assign POST body: {err}"))
            })?;
            if !post_status.is_success() {
                return Err(OkureError::Compute(format!(
                    "Colab runtime assign POST returned HTTP {post_status}: {post_body}"
                )));
            }

            serde_json::from_str(strip_xssi_prefix(&post_body)).map_err(|err| {
                OkureError::Compute(format!("Failed parsing Colab assign POST JSON: {err}"))
            })?
        };

        if let Some(outcome) = final_assign.outcome
            && outcome != 0
            && final_assign.runtime_proxy_info.is_none()
        {
            return Err(OkureError::Compute(format!(
                "Colab declined runtime assignment (outcome={outcome})"
            )));
        }

        let proxy_info = final_assign.runtime_proxy_info.ok_or_else(|| {
            OkureError::Compute(
                "Colab assign response missing runtimeProxyInfo after handshake".to_string(),
            )
        })?;
        let runtime_id = final_assign
            .endpoint
            .filter(|e| !e.trim().is_empty())
            .unwrap_or_else(|| format!("colab-{}", Uuid::new_v4().simple()));

        let proxy_url = proxy_info.url.trim_end_matches('/').to_string();
        let proxy_token = proxy_info.token;
        let extra_headers = vec![
            (
                "X-Colab-Runtime-Proxy-Token".to_string(),
                proxy_token.clone(),
            ),
            (
                "X-Colab-Client-Agent".to_string(),
                COLAB_CLIENT_AGENT.to_string(),
            ),
        ];

        Ok(ColabRuntimeEndpoint {
            proxy_url,
            proxy_token,
            runtime_id,
            accelerator,
            extra_headers,
        })
    }

    /// Sends a keepalive ping to keep an active Colab runtime alive.
    pub async fn keepalive(
        &self,
        endpoint: &ColabRuntimeEndpoint,
        access_token: &str,
    ) -> OkureResult<()> {
        let backend = self.settings.backend_url.trim_end_matches('/');
        let mut url = Url::parse(&format!("{backend}/tun/m/keep-alive")).map_err(|err| {
            OkureError::Compute(format!("Invalid Colab backend_url `{backend}`: {err}"))
        })?;
        url.query_pairs_mut()
            .append_pair("endpoint", &endpoint.runtime_id);

        let response = self
            .client
            .get(url)
            .bearer_auth(access_token)
            .header("X-Colab-Client-Agent", COLAB_CLIENT_AGENT)
            .header("X-Colab-Runtime-Proxy-Token", &endpoint.proxy_token)
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Colab keepalive failed: {err}")))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(OkureError::Compute(format!(
                "Colab keepalive returned HTTP {status}: {body}"
            )));
        }
        Ok(())
    }

    /// Unassigns and releases a provisioned Colab runtime via `/tun/m/unassign/{runtime_id}`.
    pub async fn unassign_runtime(
        &self,
        endpoint: &ColabRuntimeEndpoint,
        access_token: &str,
    ) -> OkureResult<()> {
        let backend = self.settings.backend_url.trim_end_matches('/');
        let url = format!("{backend}/tun/m/unassign/{}", endpoint.runtime_id);

        let first_resp = self
            .client
            .get(&url)
            .bearer_auth(access_token)
            .header("X-Colab-Client-Agent", COLAB_CLIENT_AGENT)
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Colab unassign GET failed: {err}")))?;

        let first_status = first_resp.status();
        let first_body = first_resp.text().await.unwrap_or_default();
        if !first_status.is_success() {
            return Err(OkureError::Compute(format!(
                "Colab unassign GET returned HTTP {first_status}: {first_body}"
            )));
        }

        let xsrf_token =
            serde_json::from_str::<ColabUnassignXsrfResponse>(strip_xssi_prefix(&first_body))
                .ok()
                .and_then(|resp| resp.token);

        if let Some(token) = xsrf_token
            && !token.trim().is_empty()
        {
            let post_resp = self
                .client
                .post(&url)
                .bearer_auth(access_token)
                .header("X-Colab-Client-Agent", COLAB_CLIENT_AGENT)
                .header("X-Goog-Colab-Token", token)
                .send()
                .await
                .map_err(|err| OkureError::Compute(format!("Colab unassign POST failed: {err}")))?;

            let post_status = post_resp.status();
            if !post_status.is_success() {
                let post_body = post_resp.text().await.unwrap_or_default();
                return Err(OkureError::Compute(format!(
                    "Colab unassign POST returned HTTP {post_status}: {post_body}"
                )));
            }
        }

        Ok(())
    }

    async fn request_tokens(&self, form: &[(&str, String)]) -> OkureResult<ColabTokenResponse> {
        let response = self
            .client
            .post(&self.settings.token_endpoint)
            .form(form)
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Colab token request failed: {err}")))?;

        let status = response.status();
        let body = response.text().await.map_err(|err| {
            OkureError::Compute(format!("Failed reading Colab token response: {err}"))
        })?;
        if !status.is_success() {
            return Err(OkureError::Compute(format!(
                "Colab token endpoint returned HTTP {status}: {body}"
            )));
        }

        let raw: RawOAuthTokenResponse = serde_json::from_str(&body).map_err(|err| {
            OkureError::Compute(format!("Failed parsing Colab token JSON: {err}"))
        })?;

        Ok(ColabTokenResponse {
            access_token: raw.access_token,
            refresh_token: raw.refresh_token,
            expires_in: raw.expires_in,
            token_type: raw.token_type,
            scope: raw.scope,
            obtained_at: Utc::now(),
        })
    }
}

/// Computes RFC 7636 PKCE `S256` challenge: `BASE64URL_NO_PAD(SHA256(verifier))`.
pub fn compute_pkce_s256_challenge(code_verifier: &str) -> String {
    let digest = Sha256::digest(code_verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

/// Strips Google's XSSI protection prefix (`)]}'\n`) from Colab API JSON responses.
pub fn strip_xssi_prefix(body: &str) -> &str {
    let trimmed = body.trim_start();
    if let Some(rest) = trimmed.strip_prefix(")]}'") {
        rest.trim_start_matches(['\r', '\n'])
    } else {
        trimmed
    }
}

fn generate_random_urlsafe_token(num_bytes: usize) -> String {
    let mut bytes = vec![0u8; num_bytes];
    let mut rng = rand::rng();
    rng.fill_bytes(&mut bytes);
    URL_SAFE_NO_PAD.encode(bytes)
}

fn is_loopback_url(raw: &str) -> bool {
    Url::parse(raw)
        .ok()
        .and_then(|u| u.host_str().map(ToString::to_string))
        .map(|h| matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]"))
        .unwrap_or(false)
}
