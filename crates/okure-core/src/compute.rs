use std::path::{Path, PathBuf};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::OkureResult;
use crate::notebook::NotebookDoc;

/// Hardware accelerator target for cloud interactive and overnight batch compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Accelerator {
    Cpu,
    GpuT4x2,
    GpuP100,
    GpuL4,
    GpuA100,
    GpuG4,
    TpuV3_8,
    TpuV5e,
}

impl Accelerator {
    /// Human-readable display label for UI pickers.
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::GpuT4x2 => "GPU 2x T4 (12h)",
            Self::GpuP100 => "GPU P100 (12h)",
            Self::GpuL4 => "GPU L4",
            Self::GpuA100 => "GPU A100",
            Self::GpuG4 => "GPU G4",
            Self::TpuV3_8 => "TPU v3-8 (9h)",
            Self::TpuV5e => "TPU v5e",
        }
    }

    /// Whether this accelerator enables GPU execution.
    pub fn is_gpu(self) -> bool {
        matches!(
            self,
            Self::GpuT4x2 | Self::GpuP100 | Self::GpuL4 | Self::GpuA100 | Self::GpuG4
        )
    }

    /// Whether this accelerator enables TPU execution.
    pub fn is_tpu(self) -> bool {
        matches!(self, Self::TpuV3_8 | Self::TpuV5e)
    }
}

/// Lifecycle status of an overnight batch job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchJobStatus {
    Queued,
    Running,
    Complete,
    Error,
    Cancelled,
}

impl BatchJobStatus {
    /// Returns true once the job has reached a terminal state.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Error | Self::Cancelled)
    }
}

/// Submission specification for an overnight batch run (e.g., Kaggle Kernels).
#[derive(Debug, Clone)]
pub struct BatchJobSpec {
    pub title: String,
    pub slug: String,
    pub notebook: NotebookDoc,
    pub accelerator: Accelerator,
    pub dataset_sources: Vec<String>,
    pub kernel_sources: Vec<String>,
    pub auto_checkpoint: bool,
    pub enable_internet: bool,
    pub is_private: bool,
    pub checkpoint_interval_secs: u64,
}

/// Specification for resuming an overnight run in a chained follow-up job.
#[derive(Debug, Clone)]
pub struct ChainResumeSpec {
    pub notebook_override: Option<NotebookDoc>,
    pub accelerator_override: Option<Accelerator>,
    pub checkpoint_filename: String,
    pub extra_dataset_sources: Vec<String>,
}

impl Default for ChainResumeSpec {
    fn default() -> Self {
        Self {
            notebook_override: None,
            accelerator_override: None,
            checkpoint_filename: "okure_checkpoint.dit".to_string(),
            extra_dataset_sources: Vec::new(),
        }
    }
}

/// Persistent record of a submitted overnight job tracked by Okure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchJobRecord {
    pub id: Uuid,
    pub provider: String,
    pub remote_ref: String,
    pub title: String,
    pub accelerator: Accelerator,
    pub status: BatchJobStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub error_message: Option<String>,
    pub local_artifacts_dir: Option<PathBuf>,
    pub parent_job_id: Option<Uuid>,
    pub chain_index: u32,
}

/// Downloaded artifact file produced by an overnight batch job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactFile {
    pub relative_path: PathBuf,
    pub local_path: PathBuf,
    pub size_bytes: u64,
}

/// Metadata for a remote cloud dataset (e.g., Kaggle Datasets search).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteDatasetInfo {
    pub ref_slug: String,
    pub title: String,
    pub subtitle: Option<String>,
    pub total_bytes: Option<u64>,
    pub download_count: Option<u64>,
}

/// Async contract for overnight headless batch compute providers.
#[async_trait]
pub trait BatchComputeProvider: Send + Sync {
    /// Short provider identifier (e.g., `"kaggle"`).
    fn provider_name(&self) -> &str;

    /// Submits a notebook job for overnight headless execution.
    async fn submit_job(&self, spec: BatchJobSpec) -> OkureResult<BatchJobRecord>;

    /// Polls the remote provider for the latest job status.
    async fn poll_status(&self, job: &BatchJobRecord) -> OkureResult<BatchJobStatus>;

    /// Fetches execution logs or failure diagnostics for a job.
    async fn fetch_logs(&self, job: &BatchJobRecord) -> OkureResult<String>;

    /// Pulls generated artifacts (`.dit`, `.safetensors`, plots, output `.ipynb`) into `dest_dir`.
    async fn pull_artifacts(
        &self,
        job: &BatchJobRecord,
        dest_dir: &Path,
    ) -> OkureResult<Vec<ArtifactFile>>;

    /// Cancels a queued or running job when supported by the provider.
    async fn cancel_job(&self, job: &BatchJobRecord) -> OkureResult<()>;

    /// Launches a chained follow-up job mounting the previous job's outputs as input checkpoints.
    async fn chain_resume(
        &self,
        previous: &BatchJobRecord,
        spec: ChainResumeSpec,
    ) -> OkureResult<BatchJobRecord>;
}
