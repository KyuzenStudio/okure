use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::RwLock;

use async_trait::async_trait;
use chrono::Utc;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::{debug, warn};
use url::Url;
use uuid::Uuid;
use zip::ZipArchive;

use okure_core::compute::{
    Accelerator, ArtifactFile, BatchComputeProvider, BatchJobRecord, BatchJobSpec, BatchJobStatus,
    ChainResumeSpec, RemoteDatasetInfo,
};
use okure_core::error::{OkureError, OkureResult};
use okure_core::notebook::{Cell, NotebookDoc, ScriptLanguage};
use okure_core::settings::KaggleSettings;

/// Default Kaggle REST API v1 base URL.
pub const DEFAULT_KAGGLE_API_BASE_URL: &str = "https://www.kaggle.com/api/v1";

/// Metadata marker placed on Okure-injected auto-checkpoint cells.
pub const OKURE_AUTO_CHECKPOINT_MARKER: &str = "okure_auto_checkpoint";

/// Metadata marker placed on Okure-injected chain-resume preamble cells.
pub const OKURE_CHAIN_RESUME_MARKER: &str = "okure_chain_resume";

/// Kaggle API credentials loaded from `kaggle.json` or environment variables.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KaggleCredentials {
    pub username: String,
    pub key: String,
}

impl fmt::Debug for KaggleCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KaggleCredentials")
            .field("username", &self.username)
            .field("key", &"<redacted>")
            .finish()
    }
}

impl KaggleCredentials {
    /// Creates credentials directly after validating non-empty fields.
    pub fn new(username: impl Into<String>, key: impl Into<String>) -> OkureResult<Self> {
        let username = username.into().trim().to_string();
        let key = key.into().trim().to_string();
        if username.is_empty() {
            return Err(OkureError::Compute(
                "Kaggle username cannot be empty".to_string(),
            ));
        }
        if key.is_empty() {
            return Err(OkureError::Compute(
                "Kaggle API key cannot be empty".to_string(),
            ));
        }
        Ok(Self { username, key })
    }

    /// Loads Kaggle credentials from a JSON file (`{"username": "...", "key": "..."}`).
    pub fn from_file(path: &Path) -> OkureResult<Self> {
        let content = fs::read_to_string(path).map_err(|err| {
            OkureError::Compute(format!(
                "Failed to read Kaggle credentials at `{}`: {err}",
                path.display()
            ))
        })?;
        let parsed: Self = serde_json::from_str(&content).map_err(|err| {
            OkureError::Compute(format!(
                "Invalid Kaggle credentials JSON at `{}`: {err}",
                path.display()
            ))
        })?;
        Self::new(parsed.username, parsed.key)
    }

    /// Loads Kaggle credentials from `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables.
    pub fn from_env() -> OkureResult<Self> {
        Self::from_env_with(|key| std::env::var(key).ok())
    }

    /// Loads Kaggle credentials using a custom environment lookup function (useful in tests).
    pub fn from_env_with<F>(lookup: F) -> OkureResult<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        let username = lookup("KAGGLE_USERNAME").ok_or_else(|| {
            OkureError::Compute("KAGGLE_USERNAME environment variable is not set".to_string())
        })?;
        let key = lookup("KAGGLE_KEY").ok_or_else(|| {
            OkureError::Compute("KAGGLE_KEY environment variable is not set".to_string())
        })?;
        Self::new(username, key)
    }

    /// Returns the conventional `~/.kaggle/kaggle.json` path if the home directory is available.
    pub fn default_credentials_path() -> Option<PathBuf> {
        dirs::home_dir().map(|home| home.join(".kaggle").join("kaggle.json"))
    }

    /// Loads credentials using priority: explicit custom path -> `~/.kaggle/kaggle.json` -> env vars.
    pub fn load(custom_path: Option<&Path>) -> OkureResult<Self> {
        Self::load_with(
            custom_path,
            Self::default_credentials_path().as_deref(),
            |key| std::env::var(key).ok(),
        )
    }

    /// Loads credentials from [`KaggleSettings`].
    pub fn from_settings(settings: &KaggleSettings) -> OkureResult<Self> {
        Self::load(settings.credentials_path.as_deref())
    }

    /// Deterministic loader allowing injection of default path and env lookup for hermetic tests.
    pub fn load_with<F>(
        custom_path: Option<&Path>,
        default_path: Option<&Path>,
        env_lookup: F,
    ) -> OkureResult<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        if let Some(path) = custom_path {
            return Self::from_file(path);
        }

        if let Some(default_file) = default_path
            && default_file.exists()
        {
            return Self::from_file(default_file);
        }

        if let Ok(creds) = Self::from_env_with(env_lookup) {
            return Ok(creds);
        }

        Err(OkureError::Compute(
            "Kaggle credentials not found. Provide a custom kaggle.json path, place ~/.kaggle/kaggle.json, or set KAGGLE_USERNAME and KAGGLE_KEY.".to_string(),
        ))
    }
}

/// Kaggle `kernel-metadata.json` payload matching Kaggle's kernel push contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KaggleKernelMetadata {
    pub id: String,
    pub title: String,
    pub code_file: String,
    pub language: String,
    pub kernel_type: String,
    pub is_private: bool,
    pub enable_gpu: bool,
    pub enable_tpu: bool,
    pub enable_internet: bool,
    pub dataset_sources: Vec<String>,
    pub kernel_sources: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub machine_shape: Option<String>,
}

/// Payload sent to `POST /kernels/push`.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct KaggleKernelPushRequest {
    #[serde(flatten)]
    metadata: KaggleKernelMetadata,
    text: String,
}

/// Response returned by `POST /kernels/push`.
#[derive(Debug, Clone, Default, Deserialize)]
struct KaggleKernelPushResponse {
    #[serde(rename = "ref", default)]
    ref_slug: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(rename = "versionNumber", alias = "version_number", default)]
    version_number: Option<u64>,
    #[serde(default)]
    error: Option<String>,
}

/// Response returned by `GET /kernels/status`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct KaggleKernelStatusResponse {
    #[serde(default)]
    pub status: String,
    #[serde(rename = "failureMessage", alias = "failure_message", default)]
    pub failure_message: Option<String>,
    #[serde(default)]
    pub log: Option<String>,
}

/// File entry returned inside `GET /kernels/output`.
#[derive(Debug, Clone, Deserialize)]
struct KaggleOutputFileEntry {
    url: String,
    #[serde(rename = "fileName", alias = "file_name")]
    file_name: String,
}

/// Response returned by `GET /kernels/output`.
#[derive(Debug, Clone, Default, Deserialize)]
struct KaggleKernelOutputResponse {
    #[serde(default)]
    files: Vec<KaggleOutputFileEntry>,
    #[serde(default)]
    log: Option<String>,
}

/// Dataset entry returned by `GET /datasets/list`.
#[derive(Debug, Clone, Deserialize)]
struct KaggleDatasetEntry {
    #[serde(rename = "ref", alias = "ref_slug")]
    ref_slug: String,
    title: String,
    #[serde(default)]
    subtitle: Option<String>,
    #[serde(rename = "totalBytes", alias = "total_bytes", default)]
    total_bytes: Option<u64>,
    #[serde(rename = "downloadCount", alias = "download_count", default)]
    download_count: Option<u64>,
}

/// Cached submission metadata used to seamlessly preserve notebook & settings across `chain_resume`.
#[derive(Debug, Clone)]
struct CachedJobContext {
    notebook: NotebookDoc,
    dataset_sources: Vec<String>,
    enable_internet: bool,
    is_private: bool,
    auto_checkpoint: bool,
    checkpoint_interval_secs: u64,
}

/// Pure-Rust Kaggle REST API v1 provider implementing [`BatchComputeProvider`].
pub struct KaggleProvider {
    credentials: KaggleCredentials,
    base_url: String,
    client: Client,
    submitted_contexts: RwLock<HashMap<Uuid, CachedJobContext>>,
}

impl fmt::Debug for KaggleProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KaggleProvider")
            .field("credentials", &self.credentials)
            .field("base_url", &self.base_url)
            .finish()
    }
}

impl KaggleProvider {
    /// Creates a new [`KaggleProvider`] targeting the default Kaggle REST API v1 endpoint.
    pub fn new(credentials: KaggleCredentials) -> OkureResult<Self> {
        Self::with_base_url(credentials, DEFAULT_KAGGLE_API_BASE_URL)
    }

    /// Creates a new [`KaggleProvider`] with a custom `base_url` (e.g., local mock HTTP server).
    pub fn with_base_url(
        credentials: KaggleCredentials,
        base_url: impl Into<String>,
    ) -> OkureResult<Self> {
        let base_url = base_url.into().trim().trim_end_matches('/').to_string();
        if base_url.is_empty() {
            return Err(OkureError::Compute(
                "Kaggle base_url cannot be empty".to_string(),
            ));
        }
        let parsed_base = Url::parse(&base_url).map_err(|err| {
            OkureError::Compute(format!("Invalid Kaggle base_url `{base_url}`: {err}"))
        })?;

        let mut builder = Client::builder().user_agent("okure-compute/0.1");
        if is_loopback_host(parsed_base.host_str()) {
            builder = builder.no_proxy();
        }
        let client = builder
            .build()
            .map_err(|err| OkureError::Compute(format!("Failed to build HTTP client: {err}")))?;

        Ok(Self {
            credentials,
            base_url,
            client,
            submitted_contexts: RwLock::new(HashMap::new()),
        })
    }

    /// Returns the configured API base URL (without trailing slash).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Returns the configured Kaggle username.
    pub fn username(&self) -> &str {
        &self.credentials.username
    }

    /// Maps an [`Accelerator`] to Kaggle's `machine_shape` string.
    pub fn machine_shape_for_accelerator(accelerator: Accelerator) -> Option<&'static str> {
        match accelerator {
            Accelerator::Cpu => None,
            Accelerator::GpuT4x2 => Some("GpuT4x2"),
            Accelerator::GpuP100 => Some("GpuP100"),
            Accelerator::GpuL4 => Some("GpuL4"),
            Accelerator::GpuA100 => Some("GpuA100"),
            Accelerator::GpuG4 => Some("GpuG4"),
            Accelerator::TpuV3_8 => Some("TpuV3_8"),
            Accelerator::TpuV5e => Some("TpuV5e"),
        }
    }

    /// Builds `kernel-metadata.json` for a [`BatchJobSpec`].
    pub fn build_kernel_metadata(&self, spec: &BatchJobSpec) -> OkureResult<KaggleKernelMetadata> {
        let full_id = normalize_kernel_id(&self.credentials.username, &spec.slug)?;
        let slug_leaf = full_id.split('/').nth(1).unwrap_or("notebook").to_string();
        let language = spec
            .notebook
            .metadata
            .kernelspec
            .as_ref()
            .map(|k| k.language.to_ascii_lowercase())
            .filter(|lang| !lang.is_empty())
            .unwrap_or_else(|| "python".to_string());

        Ok(KaggleKernelMetadata {
            id: full_id,
            title: spec.title.trim().to_string(),
            code_file: format!("{slug_leaf}.ipynb"),
            language,
            kernel_type: "notebook".to_string(),
            is_private: spec.is_private,
            enable_gpu: spec.accelerator.is_gpu(),
            enable_tpu: spec.accelerator.is_tpu(),
            enable_internet: spec.enable_internet,
            dataset_sources: dedup_strings(&spec.dataset_sources),
            kernel_sources: dedup_strings(&spec.kernel_sources),
            machine_shape: Self::machine_shape_for_accelerator(spec.accelerator)
                .map(ToString::to_string),
        })
    }

    /// Injects Okure's Python auto-checkpoint helper cell into `/kaggle/working/` if not already present.
    pub fn inject_auto_checkpoint_cell(notebook: &mut NotebookDoc, interval_secs: u64) {
        let already_injected = notebook.cells.iter().any(|cell| {
            cell.metadata
                .get(OKURE_AUTO_CHECKPOINT_MARKER)
                .and_then(Value::as_bool)
                == Some(true)
        });
        if already_injected {
            return;
        }

        let interval = interval_secs.max(60);
        let source = format!(
            r#"# Okure Auto-Checkpoint Helper (Kaggle /kaggle/working)
import json
import os
import pickle
import time
from pathlib import Path

OKURE_WORKING_DIR = Path("/kaggle/working")
OKURE_CHECKPOINT_DIR = OKURE_WORKING_DIR / "okure_checkpoints"
OKURE_CHECKPOINT_INTERVAL_SECS = {interval}
_okure_last_checkpoint_ts = 0.0


def _okure_save_checkpoint(state, filename="okure_checkpoint.dit", extra_meta=None, force=True):
    global _okure_last_checkpoint_ts
    now = time.time()
    if not force and (now - _okure_last_checkpoint_ts) < OKURE_CHECKPOINT_INTERVAL_SECS:
        return None
    OKURE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    target = OKURE_CHECKPOINT_DIR / filename
    tmp_target = OKURE_CHECKPOINT_DIR / (filename + ".tmp")
    if isinstance(state, (bytes, bytearray)):
        tmp_target.write_bytes(bytes(state))
    elif hasattr(state, "save") and callable(state.save):
        state.save(str(tmp_target))
    else:
        with open(tmp_target, "wb") as fh:
            pickle.dump(state, fh)
    os.replace(tmp_target, target)
    meta = {{
        "filename": filename,
        "path": str(target),
        "saved_at_unix": now,
        "extra": extra_meta or {{}},
    }}
    (OKURE_CHECKPOINT_DIR / "okure_checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    _okure_last_checkpoint_ts = now
    print(f"[okure] saved checkpoint: {{target}}")
    return str(target)


def _okure_load_latest_checkpoint(
    filename="okure_checkpoint.dit",
    search_roots=("/kaggle/input", "/kaggle/working"),
    raw_bytes=False,
):
    candidates = []
    for root in search_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for match in root_path.rglob(filename):
            if match.is_file():
                candidates.append(match)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    chosen = candidates[0]
    print(f"[okure] loaded checkpoint: {{chosen}}")
    if raw_bytes:
        return chosen.read_bytes()
    if chosen.suffix in (".dit", ".safetensors", ".bin", ".pt", ".pth"):
        return str(chosen)
    with open(chosen, "rb") as fh:
        return pickle.load(fh)
"#
        );

        let mut cell = Cell::code(source);
        cell.metadata
            .insert(OKURE_AUTO_CHECKPOINT_MARKER.to_string(), Value::Bool(true));
        notebook.cells.insert(0, cell);
    }

    /// Prepends a Python chain-resume preamble cell pointing to the previous kernel's output checkpoint.
    pub fn inject_chain_resume_preamble(
        notebook: &mut NotebookDoc,
        previous_ref: &str,
        chain_index: u32,
        checkpoint_filename: &str,
    ) {
        notebook.cells.retain(|cell| {
            cell.metadata
                .get(OKURE_CHAIN_RESUME_MARKER)
                .and_then(Value::as_bool)
                != Some(true)
        });

        let escaped_ref = py_string_literal(previous_ref);
        let escaped_file = py_string_literal(checkpoint_filename);
        let source = format!(
            r#"# Okure Chained Overnight Resume Preamble
import os
from pathlib import Path

OKURE_RESUME_FROM = {escaped_ref}
OKURE_RESUME_CHAIN_INDEX = {chain_index}
OKURE_CHECKPOINT_FILENAME = {escaped_file}
OKURE_RESUMED_CHECKPOINT_PATH = None

for _root in ("/kaggle/input", "/kaggle/working"):
    _root_path = Path(_root)
    if not _root_path.exists():
        continue
    _matches = [p for p in _root_path.rglob(OKURE_CHECKPOINT_FILENAME) if p.is_file()]
    if _matches:
        _matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        OKURE_RESUMED_CHECKPOINT_PATH = str(_matches[0])
        os.environ["OKURE_RESUMED_CHECKPOINT_PATH"] = OKURE_RESUMED_CHECKPOINT_PATH
        break

print(
    f"[okure] chain resume #{chain_index} from {{OKURE_RESUME_FROM}} -> "
    f"checkpoint={{OKURE_RESUMED_CHECKPOINT_PATH}}"
)
"#
        );

        let mut cell = Cell::code(source);
        cell.metadata
            .insert(OKURE_CHAIN_RESUME_MARKER.to_string(), Value::Bool(true));
        // Place immediately after auto-checkpoint helper cell if present, otherwise at index 0.
        let insert_idx = notebook
            .cells
            .first()
            .and_then(|c| c.metadata.get(OKURE_AUTO_CHECKPOINT_MARKER))
            .and_then(Value::as_bool)
            .map(usize::from)
            .unwrap_or(0);
        notebook.cells.insert(insert_idx, cell);
    }

    /// Searches public Kaggle datasets via `GET /datasets/list`.
    pub async fn search_datasets(
        &self,
        query: &str,
        page: u32,
    ) -> OkureResult<Vec<RemoteDatasetInfo>> {
        let page_str = page.max(1).to_string();
        let url = format!("{}/datasets/list", self.base_url);
        let response = self
            .client
            .get(&url)
            .basic_auth(&self.credentials.username, Some(&self.credentials.key))
            .query(&[("search", query), ("page", page_str.as_str())])
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Kaggle dataset search failed: {err}")))?;

        self.parse_dataset_list_response(response).await
    }

    /// Lists datasets owned by the authenticated Kaggle user via `GET /datasets/list?mine=true`.
    pub async fn list_user_datasets(&self) -> OkureResult<Vec<RemoteDatasetInfo>> {
        let url = format!("{}/datasets/list", self.base_url);
        let response = self
            .client
            .get(&url)
            .basic_auth(&self.credentials.username, Some(&self.credentials.key))
            .query(&[
                ("mine", "true"),
                ("user", self.credentials.username.as_str()),
            ])
            .send()
            .await
            .map_err(|err| {
                OkureError::Compute(format!("Kaggle user dataset listing failed: {err}"))
            })?;

        self.parse_dataset_list_response(response).await
    }

    /// Fetches full status payload from `GET /kernels/status`.
    pub async fn fetch_status_detail(
        &self,
        job: &BatchJobRecord,
    ) -> OkureResult<KaggleKernelStatusResponse> {
        let (user_name, kernel_slug) = split_kernel_ref(&job.remote_ref)?;
        let url = format!("{}/kernels/status", self.base_url);
        let response = self
            .client
            .get(&url)
            .basic_auth(&self.credentials.username, Some(&self.credentials.key))
            .query(&[("userName", user_name), ("kernelSlug", kernel_slug)])
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Kaggle status poll failed: {err}")))?;

        let status = response.status();
        let body = response.text().await.map_err(|err| {
            OkureError::Compute(format!("Failed reading Kaggle status body: {err}"))
        })?;
        if !status.is_success() {
            return Err(OkureError::Compute(format!(
                "Kaggle status endpoint returned HTTP {status}: {body}"
            )));
        }

        serde_json::from_str::<KaggleKernelStatusResponse>(&body).map_err(|err| {
            OkureError::Compute(format!("Failed to parse Kaggle status JSON: {err}"))
        })
    }

    async fn parse_dataset_list_response(
        &self,
        response: reqwest::Response,
    ) -> OkureResult<Vec<RemoteDatasetInfo>> {
        let status = response.status();
        let body = response.text().await.map_err(|err| {
            OkureError::Compute(format!("Failed reading Kaggle datasets body: {err}"))
        })?;
        if !status.is_success() {
            return Err(OkureError::Compute(format!(
                "Kaggle datasets endpoint returned HTTP {status}: {body}"
            )));
        }
        let entries: Vec<KaggleDatasetEntry> = serde_json::from_str(&body).map_err(|err| {
            OkureError::Compute(format!("Failed to parse Kaggle datasets JSON: {err}"))
        })?;
        Ok(entries
            .into_iter()
            .map(|entry| RemoteDatasetInfo {
                ref_slug: entry.ref_slug,
                title: entry.title,
                subtitle: entry.subtitle,
                total_bytes: entry.total_bytes,
                download_count: entry.download_count,
            })
            .collect())
    }

    async fn push_kernel(
        &self,
        metadata: KaggleKernelMetadata,
        notebook: &NotebookDoc,
        accelerator: Accelerator,
        parent_job_id: Option<Uuid>,
        chain_index: u32,
        cache_ctx: CachedJobContext,
    ) -> OkureResult<BatchJobRecord> {
        let ipynb_text = notebook.to_ipynb_string()?;
        let payload = KaggleKernelPushRequest {
            metadata: metadata.clone(),
            text: ipynb_text,
        };

        let url = format!("{}/kernels/push", self.base_url);
        let response = self
            .client
            .post(&url)
            .basic_auth(&self.credentials.username, Some(&self.credentials.key))
            .json(&payload)
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Kaggle kernel push failed: {err}")))?;

        let status = response.status();
        let body = response.text().await.map_err(|err| {
            OkureError::Compute(format!("Failed reading Kaggle push response: {err}"))
        })?;
        if !status.is_success() {
            return Err(OkureError::Compute(format!(
                "Kaggle push returned HTTP {status}: {body}"
            )));
        }

        let parsed: KaggleKernelPushResponse = if body.trim().is_empty() {
            KaggleKernelPushResponse::default()
        } else {
            serde_json::from_str(&body).map_err(|err| {
                OkureError::Compute(format!("Failed parsing Kaggle push response JSON: {err}"))
            })?
        };

        if let Some(error_msg) = parsed.error.as_deref()
            && !error_msg.trim().is_empty()
        {
            return Err(OkureError::Compute(format!(
                "Kaggle rejected kernel push: {error_msg}"
            )));
        }

        debug!(
            kernel_ref = %metadata.id,
            version = ?parsed.version_number,
            url = ?parsed.url,
            "Submitted Kaggle kernel"
        );

        let now = Utc::now();
        let remote_ref = parsed
            .ref_slug
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| metadata.id.clone());

        let record = BatchJobRecord {
            id: Uuid::new_v4(),
            provider: self.provider_name().to_string(),
            remote_ref,
            title: metadata.title,
            accelerator,
            status: BatchJobStatus::Queued,
            created_at: now,
            updated_at: now,
            error_message: None,
            local_artifacts_dir: None,
            parent_job_id,
            chain_index,
        };

        if let Ok(mut guard) = self.submitted_contexts.write() {
            guard.insert(record.id, cache_ctx);
        }

        Ok(record)
    }

    async fn fetch_output_listing(
        &self,
        job: &BatchJobRecord,
    ) -> OkureResult<KaggleKernelOutputResponse> {
        let (user_name, kernel_slug) = split_kernel_ref(&job.remote_ref)?;
        let url = format!("{}/kernels/output", self.base_url);
        let response = self
            .client
            .get(&url)
            .basic_auth(&self.credentials.username, Some(&self.credentials.key))
            .query(&[("userName", user_name), ("kernelSlug", kernel_slug)])
            .send()
            .await
            .map_err(|err| {
                OkureError::Compute(format!("Kaggle kernel output listing failed: {err}"))
            })?;

        let status = response.status();
        let body = response.text().await.map_err(|err| {
            OkureError::Compute(format!("Failed reading Kaggle output listing body: {err}"))
        })?;
        if !status.is_success() {
            return Err(OkureError::Compute(format!(
                "Kaggle output endpoint returned HTTP {status}: {body}"
            )));
        }

        serde_json::from_str::<KaggleKernelOutputResponse>(&body).map_err(|err| {
            OkureError::Compute(format!("Failed to parse Kaggle output JSON: {err}"))
        })
    }

    fn resolve_download_url(&self, raw_url: &str) -> OkureResult<String> {
        if raw_url.starts_with("http://") || raw_url.starts_with("https://") {
            return Ok(raw_url.to_string());
        }
        let base = Url::parse(&format!("{}/", self.base_url)).map_err(|err| {
            OkureError::Compute(format!("Invalid Kaggle base URL for download: {err}"))
        })?;
        let joined = base.join(raw_url).map_err(|err| {
            OkureError::Compute(format!("Invalid artifact download URL `{raw_url}`: {err}"))
        })?;
        Ok(joined.into())
    }

    fn is_same_origin(&self, target_url: &str) -> bool {
        let Ok(base) = Url::parse(&self.base_url) else {
            return false;
        };
        let Ok(target) = Url::parse(target_url) else {
            return false;
        };
        base.scheme() == target.scheme()
            && base.host_str() == target.host_str()
            && base.port_or_known_default() == target.port_or_known_default()
    }
}

#[async_trait]
impl BatchComputeProvider for KaggleProvider {
    fn provider_name(&self) -> &str {
        "kaggle"
    }

    async fn submit_job(&self, spec: BatchJobSpec) -> OkureResult<BatchJobRecord> {
        let mut notebook = spec.notebook.clone();
        if spec.auto_checkpoint {
            Self::inject_auto_checkpoint_cell(&mut notebook, spec.checkpoint_interval_secs);
        }

        let metadata = self.build_kernel_metadata(&spec)?;
        let cache_ctx = CachedJobContext {
            notebook: spec.notebook,
            dataset_sources: spec.dataset_sources,
            enable_internet: spec.enable_internet,
            is_private: spec.is_private,
            auto_checkpoint: spec.auto_checkpoint,
            checkpoint_interval_secs: spec.checkpoint_interval_secs,
        };

        self.push_kernel(metadata, &notebook, spec.accelerator, None, 0, cache_ctx)
            .await
    }

    async fn poll_status(&self, job: &BatchJobRecord) -> OkureResult<BatchJobStatus> {
        let detail = self.fetch_status_detail(job).await?;
        Ok(map_kaggle_status(&detail.status))
    }

    async fn fetch_logs(&self, job: &BatchJobRecord) -> OkureResult<String> {
        let detail = self.fetch_status_detail(job).await?;
        let mut lines = Vec::new();
        lines.push(format!("kernel: {}", job.remote_ref));
        lines.push(format!("status: {}", detail.status));
        if let Some(failure) = detail.failure_message.as_deref()
            && !failure.trim().is_empty()
        {
            lines.push(format!("failure_message: {failure}"));
        }
        if let Some(inline_log) = detail.log.as_deref()
            && !inline_log.trim().is_empty()
        {
            lines.push(inline_log.to_string());
        } else if let Ok(output) = self.fetch_output_listing(job).await
            && let Some(output_log) = output.log.as_deref()
            && !output_log.trim().is_empty()
        {
            lines.push(output_log.to_string());
        }
        Ok(lines.join("\n"))
    }

    async fn pull_artifacts(
        &self,
        job: &BatchJobRecord,
        dest_dir: &Path,
    ) -> OkureResult<Vec<ArtifactFile>> {
        let listing = self.fetch_output_listing(job).await?;
        tokio::fs::create_dir_all(dest_dir).await?;

        let mut artifacts = Vec::new();

        for file_entry in listing.files {
            let safe_rel = sanitize_relative_path(&file_entry.file_name)?;
            let download_url = self.resolve_download_url(&file_entry.url)?;

            let mut request = self.client.get(&download_url);
            if self.is_same_origin(&download_url) {
                request =
                    request.basic_auth(&self.credentials.username, Some(&self.credentials.key));
            }

            let response = request.send().await.map_err(|err| {
                OkureError::Compute(format!(
                    "Failed to download Kaggle artifact `{}`: {err}",
                    file_entry.file_name
                ))
            })?;
            let status = response.status();
            if !status.is_success() {
                return Err(OkureError::Compute(format!(
                    "Kaggle artifact download `{}` returned HTTP {status}",
                    file_entry.file_name
                )));
            }

            let bytes = response.bytes().await.map_err(|err| {
                OkureError::Compute(format!(
                    "Failed reading Kaggle artifact bytes for `{}`: {err}",
                    file_entry.file_name
                ))
            })?;

            let is_zip = safe_rel
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("zip"))
                .unwrap_or(false);

            if is_zip {
                let dest_dir_owned = dest_dir.to_path_buf();
                let zip_bytes = bytes.to_vec();
                let extracted = tokio::task::spawn_blocking(move || {
                    extract_zip_safely(&zip_bytes, &dest_dir_owned)
                })
                .await
                .map_err(|err| {
                    OkureError::Compute(format!("Artifact extraction task panicked: {err}"))
                })??;
                artifacts.extend(extracted);
            } else {
                let target_path = dest_dir.join(&safe_rel);
                if let Some(parent) = target_path.parent() {
                    tokio::fs::create_dir_all(parent).await?;
                }
                tokio::fs::write(&target_path, &bytes).await?;
                artifacts.push(ArtifactFile {
                    relative_path: safe_rel,
                    local_path: target_path,
                    size_bytes: bytes.len() as u64,
                });
            }
        }

        Ok(artifacts)
    }

    async fn cancel_job(&self, job: &BatchJobRecord) -> OkureResult<()> {
        let (user_name, kernel_slug) = split_kernel_ref(&job.remote_ref)?;
        let url = format!("{}/kernels/cancel", self.base_url);
        let response = self
            .client
            .post(&url)
            .basic_auth(&self.credentials.username, Some(&self.credentials.key))
            .json(&serde_json::json!({
                "userName": user_name,
                "kernelSlug": kernel_slug,
            }))
            .send()
            .await
            .map_err(|err| OkureError::Compute(format!("Kaggle cancel request failed: {err}")))?;

        let status = response.status();
        if status.is_success() {
            return Ok(());
        }

        // Kaggle REST API v1 may not expose cancellation for all account tiers; degrade gracefully
        // on 404/405/501 while surfacing authentication or server failures.
        if matches!(status.as_u16(), 404 | 405 | 501) {
            warn!(
                kernel_ref = %job.remote_ref,
                http_status = %status,
                "Remote Kaggle API does not support direct cancellation; marked gracefully"
            );
            return Ok(());
        }

        let body = response.text().await.unwrap_or_default();
        Err(OkureError::Compute(format!(
            "Kaggle cancel endpoint returned HTTP {status}: {body}"
        )))
    }

    async fn chain_resume(
        &self,
        previous: &BatchJobRecord,
        spec: ChainResumeSpec,
    ) -> OkureResult<BatchJobRecord> {
        let cached = self
            .submitted_contexts
            .read()
            .ok()
            .and_then(|guard| guard.get(&previous.id).cloned());

        let next_chain_index = previous.chain_index.saturating_add(1);
        let accelerator = spec.accelerator_override.unwrap_or(previous.accelerator);

        let mut notebook = spec
            .notebook_override
            .or_else(|| cached.as_ref().map(|c| c.notebook.clone()))
            .unwrap_or_else(|| NotebookDoc::new_for_language(ScriptLanguage::Python));

        let auto_checkpoint = cached.as_ref().map(|c| c.auto_checkpoint).unwrap_or(true);
        let checkpoint_interval_secs = cached
            .as_ref()
            .map(|c| c.checkpoint_interval_secs)
            .unwrap_or(1800);
        let enable_internet = cached.as_ref().map(|c| c.enable_internet).unwrap_or(true);
        let is_private = cached.as_ref().map(|c| c.is_private).unwrap_or(true);

        if auto_checkpoint {
            Self::inject_auto_checkpoint_cell(&mut notebook, checkpoint_interval_secs);
        }
        Self::inject_chain_resume_preamble(
            &mut notebook,
            &previous.remote_ref,
            next_chain_index,
            &spec.checkpoint_filename,
        );

        let mut dataset_sources = cached
            .as_ref()
            .map(|c| c.dataset_sources.clone())
            .unwrap_or_default();
        dataset_sources.extend(spec.extra_dataset_sources);
        dataset_sources = dedup_strings(&dataset_sources);

        let kernel_sources = vec![previous.remote_ref.clone()];
        let next_slug = chained_kernel_slug(&previous.remote_ref, next_chain_index);
        let base_title = strip_chain_title_suffix(&previous.title);
        let next_title = format!("{base_title} (Chain #{next_chain_index})");

        let follow_up_spec = BatchJobSpec {
            title: next_title,
            slug: next_slug,
            notebook: notebook.clone(),
            accelerator,
            dataset_sources: dataset_sources.clone(),
            kernel_sources,
            auto_checkpoint,
            enable_internet,
            is_private,
            checkpoint_interval_secs,
        };

        let metadata = self.build_kernel_metadata(&follow_up_spec)?;
        let cache_ctx = CachedJobContext {
            notebook: follow_up_spec.notebook,
            dataset_sources,
            enable_internet,
            is_private,
            auto_checkpoint,
            checkpoint_interval_secs,
        };

        self.push_kernel(
            metadata,
            &notebook,
            accelerator,
            Some(previous.id),
            next_chain_index,
            cache_ctx,
        )
        .await
    }
}

/// Maps Kaggle status strings into [`BatchJobStatus`].
pub fn map_kaggle_status(status: &str) -> BatchJobStatus {
    match status.trim().to_ascii_lowercase().as_str() {
        "queued" | "pending" | "new" => BatchJobStatus::Queued,
        "running" | "starting" => BatchJobStatus::Running,
        "complete" | "completed" | "succeeded" => BatchJobStatus::Complete,
        "cancelacknowledged" | "cancelrequested" | "cancelled" | "canceled" => {
            BatchJobStatus::Cancelled
        }
        _ => BatchJobStatus::Error,
    }
}

/// Safely extracts a ZIP archive into `dest_dir`, rejecting path traversal entries.
pub fn extract_zip_safely(zip_bytes: &[u8], dest_dir: &Path) -> OkureResult<Vec<ArtifactFile>> {
    let cursor = Cursor::new(zip_bytes);
    let mut archive = ZipArchive::new(cursor)
        .map_err(|err| OkureError::Compute(format!("Invalid ZIP artifact archive: {err}")))?;

    let mut extracted = Vec::new();
    for idx in 0..archive.len() {
        let mut entry = archive.by_index(idx).map_err(|err| {
            OkureError::Compute(format!("Failed reading ZIP entry #{idx}: {err}"))
        })?;

        let enclosed = entry.enclosed_name().ok_or_else(|| {
            OkureError::Compute(format!(
                "Blocked unsafe ZIP entry path traversal: `{}`",
                entry.name()
            ))
        })?;
        let safe_rel = sanitize_relative_path(&enclosed.to_string_lossy())?;
        let out_path = dest_dir.join(&safe_rel);

        if entry.is_dir() {
            fs::create_dir_all(&out_path)?;
            continue;
        }

        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let mut buf = Vec::new();
        entry.read_to_end(&mut buf)?;
        fs::write(&out_path, &buf)?;
        extracted.push(ArtifactFile {
            relative_path: safe_rel,
            local_path: out_path,
            size_bytes: buf.len() as u64,
        });
    }

    Ok(extracted)
}

/// Validates and normalizes a relative artifact path, rejecting traversal or absolute paths.
pub fn sanitize_relative_path(raw: &str) -> OkureResult<PathBuf> {
    if raw.contains('\0') {
        return Err(OkureError::Compute(
            "Artifact path contains null byte".to_string(),
        ));
    }
    let normalized_slashes = raw.replace('\\', "/");
    let path = Path::new(&normalized_slashes);
    let mut clean = PathBuf::new();

    for component in path.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(OkureError::Compute(format!(
                    "Blocked unsafe artifact path `{raw}`"
                )));
            }
        }
    }

    if clean.as_os_str().is_empty() {
        return Err(OkureError::Compute(format!(
            "Artifact path `{raw}` resolved to empty path"
        )));
    }

    Ok(clean)
}

fn normalize_kernel_id(username: &str, slug: &str) -> OkureResult<String> {
    let trimmed = slug.trim().trim_matches('/');
    if trimmed.is_empty() {
        return Err(OkureError::Compute(
            "Kaggle kernel slug cannot be empty".to_string(),
        ));
    }
    if let Some((user_part, slug_part)) = trimmed.split_once('/') {
        let user_part = user_part.trim();
        let slug_part = sanitize_slug(slug_part);
        if user_part.is_empty() || slug_part.is_empty() {
            return Err(OkureError::Compute(format!(
                "Invalid Kaggle kernel id `{slug}`"
            )));
        }
        Ok(format!("{user_part}/{slug_part}"))
    } else {
        let slug_part = sanitize_slug(trimmed);
        if slug_part.is_empty() {
            return Err(OkureError::Compute(format!(
                "Invalid Kaggle kernel slug `{slug}`"
            )));
        }
        Ok(format!("{username}/{slug_part}"))
    }
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_end_matches('-').to_string()
}

fn split_kernel_ref(remote_ref: &str) -> OkureResult<(&str, &str)> {
    let (user, slug) = remote_ref.split_once('/').ok_or_else(|| {
        OkureError::Compute(format!(
            "Invalid Kaggle kernel ref `{remote_ref}` (expected `username/kernel-slug`)"
        ))
    })?;
    if user.trim().is_empty() || slug.trim().is_empty() {
        return Err(OkureError::Compute(format!(
            "Invalid Kaggle kernel ref `{remote_ref}`"
        )));
    }
    Ok((user.trim(), slug.trim()))
}

fn chained_kernel_slug(previous_ref: &str, next_chain_index: u32) -> String {
    let slug_leaf = previous_ref
        .split('/')
        .nth(1)
        .unwrap_or(previous_ref)
        .trim();
    let base_slug = match slug_leaf.rsplit_once("-chain-") {
        Some((prefix, suffix))
            if !prefix.is_empty()
                && !suffix.is_empty()
                && suffix.chars().all(|c| c.is_ascii_digit()) =>
        {
            prefix
        }
        _ => slug_leaf,
    };
    format!("{base_slug}-chain-{next_chain_index}")
}

fn strip_chain_title_suffix(title: &str) -> &str {
    if let Some((prefix, suffix)) = title.rsplit_once(" (Chain #")
        && let Some(num) = suffix.strip_suffix(')')
        && !num.is_empty()
        && num.chars().all(|c| c.is_ascii_digit())
    {
        return prefix;
    }
    title
}

fn dedup_strings(values: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(values.len());
    for v in values {
        let trimmed = v.trim();
        if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn py_string_literal(value: &str) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "\"\"".to_string())
}

fn is_loopback_host(host: Option<&str>) -> bool {
    matches!(host, Some("127.0.0.1" | "localhost" | "::1" | "[::1]"))
}
