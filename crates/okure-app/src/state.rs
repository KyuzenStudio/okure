use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use okure_compute::{
    BatchComputeProvider, BatchJobRecord, BatchJobSpec, BatchJobStatus, ChainResumeSpec,
    ColabProvider, KaggleCredentials, KaggleProvider,
};
use okure_core::OkureResult;
use okure_core::settings::{AppSettings, LocalStore, SshProfile};
use okure_data::{HardwareTelemetryProbe, TelemetrySnapshot};
use okure_kernels::{
    KernelLanguage, KernelSession, KernelSpecInfo, KernelStatus, LocalPythonEnv,
    LocalZmqKernelSession, discover_local_kernels_async, discover_workspace_python_envs,
};
use tokio::process::Command;

use crate::runtime::{spawn_tokio_channel, tokio_handle};

/// Git file status parsed from `git status --porcelain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitFileStatus {
    Modified,
    Added,
    Deleted,
    Renamed,
    Untracked,
    Conflicted,
}

impl GitFileStatus {
    /// Short single-character badge rendered next to workspace tree rows.
    pub fn badge(self) -> &'static str {
        match self {
            Self::Modified => "M",
            Self::Added => "A",
            Self::Deleted => "D",
            Self::Renamed => "R",
            Self::Untracked => "?",
            Self::Conflicted => "!",
        }
    }
}

/// Flattened entry in the workspace file tree sidebar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceNode {
    pub path: PathBuf,
    pub name: String,
    pub relative_path: String,
    pub is_dir: bool,
    pub depth: usize,
    pub git_status: Option<GitFileStatus>,
    pub extension: Option<String>,
}

/// Result of scanning a workspace directory.
#[derive(Debug, Clone, Default)]
pub struct WorkspaceScan {
    pub nodes: Vec<WorkspaceNode>,
    pub model_files: Vec<PathBuf>,
}

/// Active or discovered local/remote Jupyter kernel entry.
#[derive(Clone)]
pub struct KernelEntry {
    pub id: String,
    pub display_name: String,
    pub language: KernelLanguage,
    pub spec: Option<KernelSpecInfo>,
    pub session: Option<Arc<dyn KernelSession>>,
    pub status: KernelStatus,
    pub endpoint_label: Option<String>,
}

/// Current state of the Google Colab OAuth + runtime session.
#[derive(Debug, Clone, Default)]
pub enum ColabConnectionState {
    #[default]
    Disconnected,
    Authenticated {
        access_token: String,
    },
    Connected {
        access_token: String,
    },
}

/// OAuth progress payload sent from the Colab PKCE loopback task.
#[derive(Debug, Clone)]
pub struct ColabOAuthUpdate {
    pub auth_url: String,
    pub access_token: String,
}

/// Tracked SSH tunnel profile entry for the Compute & Jobs sidebar.
#[derive(Debug, Clone)]
pub struct SshTunnelEntry {
    pub profile: SshProfile,
    pub is_running: bool,
    pub status_message: String,
}

impl SshTunnelEntry {
    pub fn from_profile(profile: SshProfile) -> Self {
        Self {
            profile,
            is_running: false,
            status_message: "Idle".to_string(),
        }
    }
}

/// Opens the persistent [`LocalStore`] safely without panicking.
pub fn open_local_store_safe() -> Option<LocalStore> {
    LocalStore::open_default()
        .ok()
        .or_else(|| LocalStore::open(std::env::temp_dir().join("okure-local-store")).ok())
}

/// Parses `git status --porcelain` output into relative-path -> [`GitFileStatus`].
pub fn parse_git_status_porcelain(output: &str) -> BTreeMap<String, GitFileStatus> {
    let mut map = BTreeMap::new();
    for line in output.lines() {
        if line.len() < 4 {
            continue;
        }
        let code = &line[..2];
        let raw_path = line[3..].trim();
        let path_str = if let Some((_, new_path)) = raw_path.split_once(" -> ") {
            new_path.trim()
        } else {
            raw_path
        };
        let unquoted = path_str.trim_matches('"').replace('\\', "/");
        if unquoted.is_empty() {
            continue;
        }
        let status = match code {
            "??" => GitFileStatus::Untracked,
            "UU" | "AA" | "DD" | "AU" | "UA" | "DU" | "UD" => GitFileStatus::Conflicted,
            c if c.starts_with('R') || c.ends_with('R') => GitFileStatus::Renamed,
            c if c.starts_with('A') || c.ends_with('A') => GitFileStatus::Added,
            c if c.starts_with('D') || c.ends_with('D') => GitFileStatus::Deleted,
            _ => GitFileStatus::Modified,
        };
        map.insert(unquoted, status);
    }
    map
}

/// Scans `root` recursively (up to `max_depth`) into a sorted file list + discovered model files.
pub fn scan_workspace_tree(
    root: &Path,
    git_map: &BTreeMap<String, GitFileStatus>,
    max_depth: usize,
) -> WorkspaceScan {
    let mut scan = WorkspaceScan::default();
    if !root.exists() || !root.is_dir() {
        return scan;
    }
    scan_dir_recursive(root, root, git_map, 0, max_depth, &mut scan);
    scan
}

fn should_skip_dir(name: &str) -> bool {
    matches!(
        name,
        ".git"
            | "target"
            | "node_modules"
            | "__pycache__"
            | ".venv"
            | ".pytest_cache"
            | ".mypy_cache"
    )
}

fn scan_dir_recursive(
    root: &Path,
    dir: &Path,
    git_map: &BTreeMap<String, GitFileStatus>,
    depth: usize,
    max_depth: usize,
    scan: &mut WorkspaceScan,
) {
    if depth > max_depth || scan.nodes.len() >= 800 {
        return;
    }

    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };

    let mut children: Vec<(bool, String, PathBuf)> = entries
        .filter_map(|res| res.ok())
        .filter_map(|entry| {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            let is_dir = path.is_dir();
            if is_dir && should_skip_dir(&name) {
                return None;
            }
            Some((is_dir, name, path))
        })
        .collect();

    children.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.to_lowercase().cmp(&b.1.to_lowercase()))
    });

    for (is_dir, name, path) in children {
        let rel = path
            .strip_prefix(root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| name.clone());
        let ext = if is_dir {
            None
        } else {
            path.extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
        };

        if let Some(ref e) = ext
            && matches!(e.as_str(), "dit" | "gguf" | "safetensors")
        {
            scan.model_files.push(path.clone());
        }

        let git_status = git_map.get(&rel).copied();
        scan.nodes.push(WorkspaceNode {
            path: path.clone(),
            name,
            relative_path: rel,
            is_dir,
            depth,
            git_status,
            extension: ext,
        });

        if is_dir && depth < max_depth {
            scan_dir_recursive(root, &path, git_map, depth + 1, max_depth, scan);
        }
    }
}

/// Runs `git status --porcelain` on the Tokio runtime and delivers the parsed map over `async_channel`.
pub fn refresh_git_status_channel(
    workspace_root: PathBuf,
) -> OkureResult<async_channel::Receiver<BTreeMap<String, GitFileStatus>>> {
    spawn_tokio_channel(move |tx| async move {
        let output = Command::new("git")
            .args(["status", "--porcelain"])
            .current_dir(&workspace_root)
            .output()
            .await;

        let map = match output {
            Ok(out) if out.status.success() => {
                let text = String::from_utf8_lossy(&out.stdout);
                parse_git_status_porcelain(&text)
            }
            _ => BTreeMap::new(),
        };
        let _ = tx.send(map).await;
    })
}

/// Combined result of local Jupyter kernel discovery and workspace Python environment scan.
#[derive(Debug, Clone, Default)]
pub struct KernelDiscoveryReport {
    pub specs: Vec<KernelSpecInfo>,
    pub workspace_envs: Vec<LocalPythonEnv>,
}

/// Discovers local polyglot Jupyter kernelspecs and workspace Python environments on Tokio.
pub fn discover_local_kernels_channel(
    workspace_root: Option<PathBuf>,
) -> OkureResult<async_channel::Receiver<OkureResult<KernelDiscoveryReport>>> {
    spawn_tokio_channel(move |tx| async move {
        let project_dirs: Vec<PathBuf> = workspace_root.iter().cloned().collect();
        let specs = discover_local_kernels_async(workspace_root).await;
        let workspace_envs =
            tokio::task::spawn_blocking(move || discover_workspace_python_envs(&project_dirs))
                .await
                .unwrap_or_default();
        let _ = tx
            .send(Ok(KernelDiscoveryReport {
                specs,
                workspace_envs,
            }))
            .await;
    })
}

/// Installs `ipykernel` into a workspace Python virtual environment using `uv` (if applicable) or `pip`.
pub fn install_ipykernel_channel(
    python_exe: PathBuf,
    env_kind: String,
    workdir: PathBuf,
) -> OkureResult<async_channel::Receiver<Result<String, String>>> {
    spawn_tokio_channel(move |tx| async move {
        let python_arg = python_exe.to_string_lossy().into_owned();
        let output = if env_kind == "uv" {
            match Command::new("uv")
                .args(["pip", "install", "--python", &python_arg, "ipykernel"])
                .current_dir(&workdir)
                .output()
                .await
            {
                Ok(out) => Ok(out),
                Err(_) => {
                    Command::new(&python_exe)
                        .args(["-m", "pip", "install", "ipykernel"])
                        .current_dir(&workdir)
                        .output()
                        .await
                }
            }
        } else {
            Command::new(&python_exe)
                .args(["-m", "pip", "install", "ipykernel"])
                .current_dir(&workdir)
                .output()
                .await
        };

        let result = match output {
            Ok(out) if out.status.success() => Ok(format!("Installed ipykernel in {python_arg}")),
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
                let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
                let detail = if !stderr.is_empty() { stderr } else { stdout };
                Err(if detail.is_empty() {
                    format!("Installer exited with {}", out.status)
                } else {
                    detail
                })
            }
            Err(err) => Err(format!("Failed to launch installer: {err}")),
        };
        let _ = tx.send(result).await;
    })
}

/// Starts a local ZMQ Jupyter kernel session on Tokio and returns the live [`KernelSession`].
pub fn start_local_kernel_channel(
    spec: KernelSpecInfo,
    workdir: PathBuf,
) -> OkureResult<async_channel::Receiver<OkureResult<Arc<dyn KernelSession>>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = LocalZmqKernelSession::start_in_dir(spec, Some(workdir))
            .await
            .map(|session| Arc::new(session) as Arc<dyn KernelSession>);
        let _ = tx.send(res).await;
    })
}

/// Submits an overnight batch job to Kaggle via [`KaggleProvider`].
pub fn submit_kaggle_job_channel(
    settings: AppSettings,
    spec: BatchJobSpec,
) -> OkureResult<async_channel::Receiver<OkureResult<BatchJobRecord>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let provider = KaggleProvider::new(creds)?;
            provider.submit_job(spec).await
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Polls all active (non-terminal) Kaggle overnight jobs and returns updated records.
pub fn poll_kaggle_jobs_channel(
    settings: AppSettings,
    jobs: Vec<BatchJobRecord>,
) -> OkureResult<async_channel::Receiver<OkureResult<Vec<BatchJobRecord>>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let provider = KaggleProvider::new(creds)?;
            let mut updated = Vec::with_capacity(jobs.len());
            for mut job in jobs {
                if !job.status.is_terminal()
                    && job.provider == "kaggle"
                    && let Ok(next_status) = provider.poll_status(&job).await
                {
                    job.status = next_status;
                }
                updated.push(job);
            }
            Ok(updated)
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Fetches execution logs for a Kaggle overnight job.
pub fn fetch_kaggle_logs_channel(
    settings: AppSettings,
    job: BatchJobRecord,
) -> OkureResult<async_channel::Receiver<OkureResult<String>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let provider = KaggleProvider::new(creds)?;
            provider.fetch_logs(&job).await
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Pulls artifacts produced by a Kaggle overnight job into `dest_dir`.
pub fn pull_kaggle_artifacts_channel(
    settings: AppSettings,
    job: BatchJobRecord,
    dest_dir: PathBuf,
) -> OkureResult<async_channel::Receiver<OkureResult<Vec<okure_compute::ArtifactFile>>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let provider = KaggleProvider::new(creds)?;
            provider.pull_artifacts(&job, &dest_dir).await
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Launches a chained resume Kaggle overnight job from a previous job.
pub fn chain_resume_kaggle_channel(
    settings: AppSettings,
    previous: BatchJobRecord,
    spec: ChainResumeSpec,
) -> OkureResult<async_channel::Receiver<OkureResult<BatchJobRecord>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let provider = KaggleProvider::new(creds)?;
            provider.chain_resume(&previous, spec).await
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Cancels a Kaggle overnight job.
pub fn cancel_kaggle_job_channel(
    settings: AppSettings,
    job: BatchJobRecord,
) -> OkureResult<async_channel::Receiver<OkureResult<()>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let provider = KaggleProvider::new(creds)?;
            provider.cancel_job(&job).await
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Validates Kaggle credentials without submitting a job.
pub fn test_kaggle_credentials_channel(
    settings: AppSettings,
) -> OkureResult<async_channel::Receiver<OkureResult<String>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let creds = KaggleCredentials::from_settings(&settings.kaggle)?;
            let username = creds.username.clone();
            let provider = KaggleProvider::new(creds)?;
            let _ = provider.list_user_datasets().await?;
            Ok(format!("Authenticated as `{username}`"))
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Initiates Google Colab PKCE OAuth flow + loopback callback listener on Tokio.
pub fn start_colab_oauth_channel(
    settings: AppSettings,
) -> OkureResult<async_channel::Receiver<OkureResult<ColabOAuthUpdate>>> {
    spawn_tokio_channel(move |tx| async move {
        let res = async {
            let provider = ColabProvider::new(settings.colab.clone())?;
            let listener = provider.bind_loopback_listener().await?;
            let session = provider.build_auth_session_for_port(listener.local_port())?;
            let auth_url = session.authorization_url.clone();
            let _ = tx
                .send(Ok(ColabOAuthUpdate {
                    auth_url,
                    access_token: String::new(),
                }))
                .await;
            let cb = listener
                .wait_for_callback(&session.state, Duration::from_secs(180))
                .await?;
            let tokens = provider
                .exchange_code(&session, &cb.code, &cb.state)
                .await?;
            Ok(ColabOAuthUpdate {
                auth_url: String::new(),
                access_token: tokens.access_token,
            })
        }
        .await;
        let _ = tx.send(res).await;
    })
}

/// Spawns a 1 Hz hardware telemetry loop on Tokio `spawn_blocking` and streams [`TelemetrySnapshot`]s.
pub fn spawn_telemetry_channel(
    interval_ms: u64,
) -> OkureResult<async_channel::Receiver<TelemetrySnapshot>> {
    let handle = tokio_handle()?;
    let (tx, rx) = async_channel::unbounded();
    handle.spawn(async move {
        let (probe_tx, mut probe_rx) = tokio::sync::mpsc::unbounded_channel();
        let period = Duration::from_millis(interval_ms.max(250));
        tokio::task::spawn_blocking(move || {
            let mut probe = HardwareTelemetryProbe::new();
            loop {
                let snap = probe.sample();
                if probe_tx.send(snap).is_err() {
                    break;
                }
                std::thread::sleep(period);
            }
        });

        while let Some(snap) = probe_rx.recv().await {
            if tx.send(snap).await.is_err() {
                break;
            }
        }
    });
    Ok(rx)
}

/// Formats byte counts into human-readable units (`B`, `KiB`, `MiB`, `GiB`).
pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Formats a [`BatchJobStatus`] label cleanly for UI badges.
pub fn job_status_label(status: BatchJobStatus) -> &'static str {
    match status {
        BatchJobStatus::Queued => "Queued",
        BatchJobStatus::Running => "Running",
        BatchJobStatus::Complete => "Complete",
        BatchJobStatus::Error => "Error",
        BatchJobStatus::Cancelled => "Cancelled",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn git_status_porcelain_parses_all_variants() {
        let raw = concat!(
            " M crates/okure-app/src/main.rs\n",
            "M  README.md\n",
            "A  crates/okure-app/src/theme.rs\n",
            "D  old_file.py\n",
            "R  before.py -> after.py\n",
            "?? scratch_notes.ipynb\n",
            "UU conflict.rs\n",
        );
        let map = parse_git_status_porcelain(raw);
        assert_eq!(
            map.get("crates/okure-app/src/main.rs"),
            Some(&GitFileStatus::Modified)
        );
        assert_eq!(map.get("README.md"), Some(&GitFileStatus::Modified));
        assert_eq!(
            map.get("crates/okure-app/src/theme.rs"),
            Some(&GitFileStatus::Added)
        );
        assert_eq!(map.get("old_file.py"), Some(&GitFileStatus::Deleted));
        assert_eq!(map.get("after.py"), Some(&GitFileStatus::Renamed));
        assert_eq!(
            map.get("scratch_notes.ipynb"),
            Some(&GitFileStatus::Untracked)
        );
        assert_eq!(map.get("conflict.rs"), Some(&GitFileStatus::Conflicted));
    }

    #[test]
    fn workspace_scanner_skips_ignored_dirs_and_finds_models() {
        let dir = std::env::temp_dir().join(format!("okure_ws_scan_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::create_dir_all(dir.join("models")).unwrap();
        fs::write(dir.join("src/train.py"), "print('hi')").unwrap();
        fs::write(dir.join("target/ignored.dit"), "ignored").unwrap();
        fs::write(dir.join("models/ridge.dit"), "DIT").unwrap();
        fs::write(dir.join("models/qwen.gguf"), "GGUF").unwrap();

        let git = parse_git_status_porcelain(" M src/train.py\n?? models/ridge.dit\n");
        let scan = scan_workspace_tree(&dir, &git, 4);

        assert!(
            scan.nodes.iter().any(|n| n.relative_path == "src/train.py"
                && n.git_status == Some(GitFileStatus::Modified))
        );
        assert!(
            !scan
                .nodes
                .iter()
                .any(|n| n.relative_path.contains("target"))
        );
        assert_eq!(scan.model_files.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
