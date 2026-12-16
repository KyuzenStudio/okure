use std::path::PathBuf;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::mpsc::UnboundedSender;

use crate::error::OkureResult;

/// Supported polyglot kernel languages in Okure v1 (universal Jupyter protocol).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KernelLanguage {
    Python,
    R,
    Julia,
    Rust,
    Unknown,
}

impl KernelLanguage {
    /// Parses a Jupyter kernelspec language string into a [`KernelLanguage`].
    pub fn from_spec_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "python" | "python3" | "py" => Self::Python,
            "r" => Self::R,
            "julia" | "jl" => Self::Julia,
            "rust" | "rs" => Self::Rust,
            _ => Self::Unknown,
        }
    }

    /// Human-readable label for UI badges.
    pub fn label(self) -> &'static str {
        match self {
            Self::Python => "Python",
            Self::R => "R",
            Self::Julia => "Julia",
            Self::Rust => "Rust",
            Self::Unknown => "Unknown",
        }
    }
}

/// Transport backing a kernel session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelTransport {
    LocalZmq,
    RemoteWebSocket,
    ColabProxy,
    NativeOchreml,
}

/// Interrupt mode declared in Jupyter `kernel.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InterruptMode {
    #[default]
    Message,
    Signal,
}

/// Discovered kernelspec or remote kernel descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSpecInfo {
    pub id: String,
    pub name: String,
    pub display_name: String,
    pub language: KernelLanguage,
    pub transport: KernelTransport,
    pub argv: Vec<String>,
    pub env: Map<String, Value>,
    pub interrupt_mode: InterruptMode,
    pub resource_dir: Option<PathBuf>,
    pub environment_hint: Option<String>,
}

/// Live lifecycle status of a kernel session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelStatus {
    Starting,
    Idle,
    Busy,
    Restarting,
    Dead,
}

/// Cell execution request dispatched to a [`KernelSession`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecuteRequest {
    pub cell_id: String,
    pub code: String,
    pub silent: bool,
    pub store_history: bool,
}

impl ExecuteRequest {
    /// Creates a standard interactive cell execution request.
    pub fn interactive(cell_id: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            cell_id: cell_id.into(),
            code: code.into(),
            silent: false,
            store_history: true,
        }
    }

    /// Creates a silent introspection request (e.g., for Variable Explorer).
    pub fn silent(code: impl Into<String>) -> Self {
        Self {
            cell_id: "_okure_silent".to_string(),
            code: code.into(),
            silent: true,
            store_history: false,
        }
    }
}

/// Lightweight inline table preview emitted by kernels or canvas nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TablePreviewData {
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub total_rows: Option<usize>,
}

/// Streaming event emitted while executing a cell on a [`KernelSession`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KernelEvent {
    Started {
        cell_id: String,
    },
    Stdout(String),
    Stderr(String),
    DisplayData {
        mime: String,
        data: String,
    },
    TablePreview(TablePreviewData),
    Error {
        ename: String,
        evalue: String,
        traceback: Vec<String>,
    },
    ExecutionCount(u32),
    Status(KernelStatus),
    Completed {
        elapsed_ms: u64,
    },
}

/// Single variable entry displayed in the polyglot Variable Explorer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariableInfo {
    pub name: String,
    pub type_name: String,
    pub shape: Option<String>,
    pub preview: String,
    pub size_bytes: Option<u64>,
}

/// Universal async contract for local ZMQ and remote WebSocket Jupyter sessions.
#[async_trait]
pub trait KernelSession: Send + Sync {
    /// Returns the kernelspec metadata for this session.
    fn spec(&self) -> &KernelSpecInfo;

    /// Returns the current lifecycle state of the kernel.
    async fn status(&self) -> KernelStatus;

    /// Executes a cell and streams incremental [`KernelEvent`] messages to `event_tx`.
    async fn execute_cell(
        &self,
        request: ExecuteRequest,
        event_tx: UnboundedSender<KernelEvent>,
    ) -> OkureResult<()>;

    /// Interrupts the currently running execution.
    async fn interrupt(&self) -> OkureResult<()>;

    /// Restarts the kernel process or remote runtime.
    async fn restart(&self) -> OkureResult<()>;

    /// Inspects top-level user variables in the active kernel namespace.
    async fn inspect_variables(&self) -> OkureResult<Vec<VariableInfo>>;

    /// Shuts down the kernel cleanly.
    async fn shutdown(&self) -> OkureResult<()>;
}
