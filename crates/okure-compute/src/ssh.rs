use std::fmt;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::process::{Child, Command};
use url::Url;
use uuid::Uuid;

use okure_core::error::{OkureError, OkureResult};
use okure_core::settings::SshProfile;

/// Parsed remote Jupyter server endpoint + authentication configuration.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteJupyterConfig {
    pub base_url: String,
    pub token: Option<String>,
    pub extra_headers: Vec<(String, String)>,
}

impl fmt::Debug for RemoteJupyterConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteJupyterConfig")
            .field("base_url", &self.base_url)
            .field("has_token", &self.token.is_some())
            .field("extra_headers_count", &self.extra_headers.len())
            .finish()
    }
}

impl RemoteJupyterConfig {
    /// Parses a remote Jupyter URL (with optional `?token=...` and `/lab` or `/tree` suffix).
    pub fn parse(raw_url: &str) -> OkureResult<Self> {
        let trimmed = raw_url.trim();
        if trimmed.is_empty() {
            return Err(OkureError::Compute(
                "Remote Jupyter URL cannot be empty".to_string(),
            ));
        }

        let mut parsed = Url::parse(trimmed).map_err(|err| {
            OkureError::Compute(format!("Invalid remote Jupyter URL `{trimmed}`: {err}"))
        })?;

        let normalized_scheme = match parsed.scheme() {
            "http" | "ws" => "http",
            "https" | "wss" => "https",
            other => {
                return Err(OkureError::Compute(format!(
                    "Unsupported Jupyter URL scheme `{other}` (expected http, https, ws, or wss)"
                )));
            }
        };
        if parsed.host_str().is_none() {
            return Err(OkureError::Compute(format!(
                "Remote Jupyter URL `{trimmed}` is missing a host"
            )));
        }

        let token = parsed
            .query_pairs()
            .find(|(k, _)| k == "token")
            .map(|(_, v)| v.into_owned())
            .filter(|t| !t.trim().is_empty());

        let cleaned_path = normalize_jupyter_base_path(parsed.path());
        parsed.set_query(None);
        parsed.set_fragment(None);
        let _ = parsed.set_scheme(normalized_scheme);
        parsed.set_path(&cleaned_path);

        let base_url = parsed.as_str().trim_end_matches('/').to_string();

        Ok(Self {
            base_url,
            token,
            extra_headers: Vec::new(),
        })
    }

    /// Builds a [`RemoteJupyterConfig`] targeting a local SSH-forwarded Jupyter tunnel.
    pub fn from_ssh_profile(profile: &SshProfile) -> Self {
        Self {
            base_url: format!("http://127.0.0.1:{}", profile.local_forward_port),
            token: profile.jupyter_token.clone(),
            extra_headers: Vec::new(),
        }
    }

    /// Sets or replaces the Jupyter authentication token.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        let tok = token.into().trim().to_string();
        self.token = (!tok.is_empty()).then_some(tok);
        self
    }

    /// Appends an extra HTTP/WebSocket header.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    /// Converts `http://` -> `ws://` and `https://` -> `wss://` for Jupyter WebSocket channels.
    pub fn websocket_base_url(&self) -> String {
        if let Some(rest) = self.base_url.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if let Some(rest) = self.base_url.strip_prefix("http://") {
            format!("ws://{rest}")
        } else {
            self.base_url.clone()
        }
    }

    /// Returns headers including `Authorization: token <token>` when a token is configured.
    pub fn auth_headers(&self) -> Vec<(String, String)> {
        let mut headers = self.extra_headers.clone();
        if let Some(tok) = self.token.as_deref() {
            headers.push(("Authorization".to_string(), format!("token {tok}")));
        }
        headers
    }
}

/// Cross-platform SSH tunnel configuration and process launcher (`ssh -N -L ...`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SshTunnelManager {
    pub ssh_binary: String,
    pub server_alive_interval_secs: u64,
    pub server_alive_count_max: u32,
    pub exit_on_forward_failure: bool,
}

impl Default for SshTunnelManager {
    fn default() -> Self {
        Self {
            ssh_binary: "ssh".to_string(),
            server_alive_interval_secs: 30,
            server_alive_count_max: 3,
            exit_on_forward_failure: true,
        }
    }
}

impl SshTunnelManager {
    /// Creates a new [`SshTunnelManager`] with safe defaults (`ServerAliveInterval=30`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the `ssh` binary path (helpful for custom OpenSSH locations or tests).
    pub fn with_ssh_binary(mut self, binary: impl Into<String>) -> Self {
        self.ssh_binary = binary.into();
        self
    }

    /// Overrides `ServerAliveInterval` seconds.
    pub fn with_server_alive_interval(mut self, secs: u64) -> Self {
        self.server_alive_interval_secs = secs.max(1);
        self
    }

    /// Builds safe, cross-platform OpenSSH CLI arguments for port forwarding a remote Jupyter server.
    pub fn build_args(&self, profile: &SshProfile) -> OkureResult<Vec<String>> {
        validate_ssh_token("username", &profile.username)?;
        validate_ssh_token("host", &profile.host)?;

        if profile.ssh_port == 0 {
            return Err(OkureError::Compute(
                "SSH port must be greater than 0".to_string(),
            ));
        }
        if profile.remote_jupyter_port == 0 || profile.local_forward_port == 0 {
            return Err(OkureError::Compute(
                "Remote and local Jupyter forward ports must be greater than 0".to_string(),
            ));
        }

        let mut args = vec![
            "-N".to_string(),
            "-o".to_string(),
            format!("ServerAliveInterval={}", self.server_alive_interval_secs),
            "-o".to_string(),
            format!("ServerAliveCountMax={}", self.server_alive_count_max),
        ];

        if self.exit_on_forward_failure {
            args.push("-o".to_string());
            args.push("ExitOnForwardFailure=yes".to_string());
        }

        if profile.ssh_port != 22 {
            args.push("-p".to_string());
            args.push(profile.ssh_port.to_string());
        }

        if let Some(identity_file) = profile.identity_file.as_ref() {
            let path_str = identity_file.to_string_lossy().trim().to_string();
            if path_str.is_empty() {
                return Err(OkureError::Compute(
                    "SSH identity_file path cannot be empty".to_string(),
                ));
            }
            args.push("-i".to_string());
            args.push(path_str);
        }

        args.push("-L".to_string());
        args.push(format!(
            "{}:127.0.0.1:{}",
            profile.local_forward_port, profile.remote_jupyter_port
        ));
        args.push(format!(
            "{}@{}",
            profile.username.trim(),
            profile.host.trim()
        ));

        Ok(args)
    }

    /// Spawns the SSH port-forwarding process asynchronously via [`tokio::process::Command`].
    pub fn spawn(&self, profile: SshProfile) -> OkureResult<SshTunnelHandle> {
        let args = self.build_args(&profile)?;
        let jupyter_config = RemoteJupyterConfig::from_ssh_profile(&profile);

        let child = Command::new(&self.ssh_binary)
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|err| {
                OkureError::Compute(format!(
                    "Failed to spawn SSH tunnel using `{}`: {err}",
                    self.ssh_binary
                ))
            })?;

        Ok(SshTunnelHandle {
            profile,
            jupyter_config,
            child,
        })
    }
}

/// Active SSH tunnel child process handle with graceful shutdown support.
pub struct SshTunnelHandle {
    profile: SshProfile,
    jupyter_config: RemoteJupyterConfig,
    child: Child,
}

impl fmt::Debug for SshTunnelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SshTunnelHandle")
            .field("profile_name", &self.profile.name)
            .field("local_url", &self.jupyter_config.base_url)
            .field("pid", &self.child.id())
            .finish()
    }
}

impl SshTunnelHandle {
    /// Returns the profile associated with this tunnel.
    pub fn profile(&self) -> &SshProfile {
        &self.profile
    }

    /// Returns the local forwarded [`RemoteJupyterConfig`].
    pub fn jupyter_config(&self) -> &RemoteJupyterConfig {
        &self.jupyter_config
    }

    /// Returns the OS process ID of the SSH tunnel child if still active.
    pub fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    /// Returns true if the SSH tunnel child process is still running.
    pub fn is_running(&mut self) -> OkureResult<bool> {
        match self.child.try_wait()? {
            None => Ok(true),
            Some(_) => Ok(false),
        }
    }

    /// Gracefully terminates the SSH tunnel child process and awaits exit.
    pub async fn shutdown(mut self) -> OkureResult<()> {
        if self.child.try_wait()?.is_some() {
            return Ok(());
        }
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(3), self.child.wait()).await;
        Ok(())
    }
}

/// Preset builders for common remote GPU / campus workstation SSH tunnel profiles.
pub struct SshPresets;

impl SshPresets {
    /// Campus or office workstation preset (port 22, remote Jupyter 8888 -> local 8888).
    pub fn campus_office(
        name: impl Into<String>,
        host: impl Into<String>,
        username: impl Into<String>,
        identity_file: Option<PathBuf>,
    ) -> SshProfile {
        SshProfile {
            id: Uuid::new_v4(),
            name: name.into(),
            host: host.into(),
            ssh_port: 22,
            username: username.into(),
            identity_file,
            remote_jupyter_port: 8888,
            local_forward_port: 8888,
            jupyter_token: None,
        }
    }

    /// RunPod GPU Pod preset (`root@<host>` on custom high SSH port, remote Jupyter 8888 -> local 18888).
    pub fn runpod(
        name: impl Into<String>,
        host: impl Into<String>,
        ssh_port: u16,
        identity_file: Option<PathBuf>,
    ) -> SshProfile {
        SshProfile {
            id: Uuid::new_v4(),
            name: name.into(),
            host: host.into(),
            ssh_port,
            username: "root".to_string(),
            identity_file,
            remote_jupyter_port: 8888,
            local_forward_port: 18888,
            jupyter_token: None,
        }
    }

    /// Vast.ai GPU instance preset (`root@<host>` on custom SSH port, remote Jupyter 8080 -> local 18080).
    pub fn vast_ai(
        name: impl Into<String>,
        host: impl Into<String>,
        ssh_port: u16,
        identity_file: Option<PathBuf>,
    ) -> SshProfile {
        SshProfile {
            id: Uuid::new_v4(),
            name: name.into(),
            host: host.into(),
            ssh_port,
            username: "root".to_string(),
            identity_file,
            remote_jupyter_port: 8080,
            local_forward_port: 18080,
            jupyter_token: None,
        }
    }
}

fn normalize_jupyter_base_path(path: &str) -> String {
    let trimmed = path.trim_end_matches('/');
    for suffix in ["/lab", "/tree", "/notebooks"] {
        if let Some(prefix) = trimmed.strip_suffix(suffix) {
            return if prefix.is_empty() {
                String::new()
            } else {
                prefix.to_string()
            };
        }
    }
    trimmed.to_string()
}

fn validate_ssh_token(field: &str, value: &str) -> OkureResult<()> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(OkureError::Compute(format!("SSH {field} cannot be empty")));
    }
    if trimmed.starts_with('-') {
        return Err(OkureError::Compute(format!(
            "SSH {field} `{trimmed}` cannot start with `-`"
        )));
    }
    if trimmed
        .chars()
        .any(|c| c.is_whitespace() || c.is_control() || c == '@')
    {
        return Err(OkureError::Compute(format!(
            "SSH {field} `{trimmed}` contains invalid characters"
        )));
    }
    Ok(())
}
