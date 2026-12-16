use thiserror::Error;

/// Unified error type across all Okure crates.
#[derive(Debug, Error)]
pub enum OkureError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Notebook format error: {0}")]
    NotebookFormat(String),

    #[error("Kernel error: {0}")]
    Kernel(String),

    #[error("Compute provider error: {0}")]
    Compute(String),

    #[error("Canvas validation error: {0}")]
    CanvasValidation(String),

    #[error("Cycle detected in canvas graph involving {0} node(s)")]
    CanvasCycle(usize),

    #[error("Incompatible port types: output `{from}` cannot connect to input `{to}`")]
    PortTypeMismatch { from: String, to: String },

    #[error("Table error: {0}")]
    Table(String),

    #[error("Model inspection error: {0}")]
    Model(String),

    #[error("Local store error: {0}")]
    Store(String),

    #[error("Operation cancelled")]
    Cancelled,
}

/// Convenience result alias for Okure operations.
pub type OkureResult<T> = Result<T, OkureError>;
