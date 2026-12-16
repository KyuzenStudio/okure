use std::fs;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::compute::BatchJobRecord;
use crate::error::{OkureError, OkureResult};

/// Okure UI color theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThemeMode {
    #[default]
    OchreDark,
    OchreLight,
}

/// Kaggle REST API credentials & defaults configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KaggleSettings {
    pub credentials_path: Option<PathBuf>,
    pub default_username: Option<String>,
    pub poll_interval_secs: u64,
    pub default_private: bool,
    pub default_internet: bool,
}

impl Default for KaggleSettings {
    fn default() -> Self {
        Self {
            credentials_path: None,
            default_username: None,
            poll_interval_secs: 20,
            default_private: true,
            default_internet: true,
        }
    }
}

/// Google Colab OAuth 2.0 loopback configuration (compatible with `googlecolab/colab-vscode`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColabSettings {
    pub client_id: String,
    pub client_secret: Option<String>,
    pub redirect_port: u16,
    pub auth_endpoint: String,
    pub token_endpoint: String,
    pub backend_url: String,
}

impl Default for ColabSettings {
    fn default() -> Self {
        Self {
            client_id: String::new(),
            client_secret: None,
            redirect_port: 8765,
            auth_endpoint: "https://accounts.google.com/o/oauth2/v2/auth".to_string(),
            token_endpoint: "https://oauth2.googleapis.com/token".to_string(),
            backend_url: "https://colab.research.google.com".to_string(),
        }
    }
}

/// Saved SSH tunnel + remote Jupyter profile (campus/office/RunPod/Vast.ai).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SshProfile {
    pub id: Uuid,
    pub name: String,
    pub host: String,
    pub ssh_port: u16,
    pub username: String,
    pub identity_file: Option<PathBuf>,
    pub remote_jupyter_port: u16,
    pub local_forward_port: u16,
    pub jupyter_token: Option<String>,
}

/// User-configurable Okure application settings persisted locally.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppSettings {
    pub theme: ThemeMode,
    pub editor_font_size: f32,
    pub ui_font_size: f32,
    pub kaggle: KaggleSettings,
    pub colab: ColabSettings,
    pub ssh_profiles: Vec<SshProfile>,
    pub preferred_device: String,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            theme: ThemeMode::OchreDark,
            editor_font_size: 13.5,
            ui_font_size: 13.0,
            kaggle: KaggleSettings::default(),
            colab: ColabSettings::default(),
            ssh_profiles: Vec::new(),
            preferred_device: "auto".to_string(),
        }
    }
}

/// Recently opened workspace entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceRecord {
    pub path: PathBuf,
    pub name: String,
    pub last_opened: DateTime<Utc>,
}

/// Pure-Rust atomic JSON store for settings, recent workspaces, and overnight job records.
#[derive(Debug, Clone)]
pub struct LocalStore {
    root_dir: PathBuf,
}

impl LocalStore {
    /// Opens a [`LocalStore`] at an explicit directory path (creating it if needed).
    pub fn open(root_dir: impl Into<PathBuf>) -> OkureResult<Self> {
        let root_dir = root_dir.into();
        fs::create_dir_all(&root_dir)?;
        Ok(Self { root_dir })
    }

    /// Opens the default OS application data directory for Okure.
    pub fn open_default() -> OkureResult<Self> {
        let base = dirs::data_local_dir().ok_or_else(|| {
            OkureError::Store("Could not determine OS local data directory".to_string())
        })?;
        Self::open(base.join("okure"))
    }

    /// Root directory where JSON files are persisted.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Loads [`AppSettings`], returning defaults if not yet saved.
    pub fn load_settings(&self) -> OkureResult<AppSettings> {
        self.read_json_or_default(&self.root_dir.join("settings.json"))
    }

    /// Atomically saves [`AppSettings`].
    pub fn save_settings(&self, settings: &AppSettings) -> OkureResult<()> {
        self.write_json_atomic(&self.root_dir.join("settings.json"), settings)
    }

    /// Loads all tracked overnight [`BatchJobRecord`] entries.
    pub fn load_jobs(&self) -> OkureResult<Vec<BatchJobRecord>> {
        self.read_json_or_default(&self.root_dir.join("jobs.json"))
    }

    /// Atomically saves the full list of [`BatchJobRecord`] entries.
    pub fn save_jobs(&self, jobs: &[BatchJobRecord]) -> OkureResult<()> {
        self.write_json_atomic(&self.root_dir.join("jobs.json"), &jobs)
    }

    /// Inserts or updates a single [`BatchJobRecord`] atomically.
    pub fn upsert_job(&self, record: BatchJobRecord) -> OkureResult<Vec<BatchJobRecord>> {
        let mut jobs = self.load_jobs()?;
        if let Some(existing) = jobs.iter_mut().find(|j| j.id == record.id) {
            *existing = record;
        } else {
            jobs.insert(0, record);
        }
        self.save_jobs(&jobs)?;
        Ok(jobs)
    }

    /// Loads recently opened workspaces.
    pub fn load_workspaces(&self) -> OkureResult<Vec<WorkspaceRecord>> {
        self.read_json_or_default(&self.root_dir.join("workspaces.json"))
    }

    /// Records a workspace visit (deduplicated by path, newest first, capped at 20).
    pub fn record_workspace(&self, path: impl Into<PathBuf>) -> OkureResult<Vec<WorkspaceRecord>> {
        let path = path.into();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.to_string_lossy().into_owned());
        let mut list = self.load_workspaces()?;
        list.retain(|w| w.path != path);
        list.insert(
            0,
            WorkspaceRecord {
                path,
                name,
                last_opened: Utc::now(),
            },
        );
        list.truncate(20);
        self.write_json_atomic(&self.root_dir.join("workspaces.json"), &list)?;
        Ok(list)
    }

    fn read_json_or_default<T>(&self, path: &Path) -> OkureResult<T>
    where
        T: for<'de> Deserialize<'de> + Default,
    {
        if !path.exists() {
            return Ok(T::default());
        }
        let content = fs::read_to_string(path)?;
        if content.trim().is_empty() {
            return Ok(T::default());
        }
        Ok(serde_json::from_str(&content)?)
    }

    fn write_json_atomic<T: Serialize>(&self, path: &Path, value: &T) -> OkureResult<()> {
        let serialized = serde_json::to_string_pretty(value)?;
        let tmp_name = format!(
            ".{}.{}.tmp",
            path.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "okure".to_string()),
            Uuid::new_v4().simple()
        );
        let tmp_path = self.root_dir.join(tmp_name);
        fs::write(&tmp_path, serialized)?;
        // On Windows `fs::rename` fails if destination exists; remove destination first safely.
        #[cfg(windows)]
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{Accelerator, BatchJobStatus};

    #[test]
    fn local_store_settings_jobs_and_workspaces_roundtrip() {
        let dir =
            std::env::temp_dir().join(format!("okure_store_test_{}", Uuid::new_v4().simple()));
        let store = LocalStore::open(&dir).unwrap();

        let mut settings = AppSettings {
            theme: ThemeMode::OchreLight,
            ..Default::default()
        };
        settings.kaggle.default_username = Some("arufa".to_string());
        store.save_settings(&settings).unwrap();
        let loaded = store.load_settings().unwrap();
        assert_eq!(loaded, settings);

        let job = BatchJobRecord {
            id: Uuid::new_v4(),
            provider: "kaggle".to_string(),
            remote_ref: "arufa/okure-overnight".to_string(),
            title: "Overnight QLoRA".to_string(),
            accelerator: Accelerator::GpuT4x2,
            status: BatchJobStatus::Queued,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            error_message: None,
            local_artifacts_dir: None,
            parent_job_id: None,
            chain_index: 0,
        };
        let jobs = store.upsert_job(job.clone()).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].remote_ref, "arufa/okure-overnight");

        let mut updated = job;
        updated.status = BatchJobStatus::Complete;
        let jobs = store.upsert_job(updated).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].status, BatchJobStatus::Complete);

        let workspaces = store.record_workspace(dir.join("demo_ws")).unwrap();
        assert_eq!(workspaces.len(), 1);
        assert_eq!(workspaces[0].name, "demo_ws");

        let _ = fs::remove_dir_all(&dir);
    }
}
