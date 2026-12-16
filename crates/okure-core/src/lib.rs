#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! Shared zero-GPUI contracts for Okure (`okure` v0.1.0).
//!
//! Defines universal notebook documents (`.ipynb` v4 and `# %%` / `// %%`),
//! polyglot Jupyter kernel session traits, overnight batch compute traits,
//! typed `.ochre.json` DAG canvas models, virtualized table traits, and local persistence.

pub mod canvas;
pub mod compute;
pub mod error;
pub mod kernel;
pub mod notebook;
pub mod settings;
pub mod table;

pub use error::{OkureError, OkureResult};
