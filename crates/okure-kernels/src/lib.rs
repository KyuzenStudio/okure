#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! Pure-Rust polyglot Jupyter ZMQ and WebSocket kernel engine + Variable Explorer for Okure.

pub mod ansi;
pub mod discovery;
pub mod protocol;
pub mod variables;
pub mod ws_session;
pub mod zmq_session;

pub use ansi::{AnsiColor, AnsiSpan, AnsiStyle, parse_ansi, strip_ansi};
pub use discovery::{
    DiscoveryOptions, LocalPythonEnv, default_jupyter_data_dirs, discover_kernels_with_options,
    discover_kernelspecs_in_dirs, discover_local_kernels, discover_local_kernels_async,
    discover_polyglot_runtimes, discover_python_venvs, discover_workspace_python_envs,
    env_has_ipykernel, parse_jupyter_path_env, parse_kernelspec_file,
};
pub use okure_core::kernel::{
    ExecuteRequest, InterruptMode, KernelEvent, KernelLanguage, KernelSession, KernelSpecInfo,
    KernelStatus, KernelTransport, TablePreviewData, VariableInfo,
};
pub use protocol::{
    datatable_to_preview, map_execution_state, map_jupyter_message_to_events, map_media_bundle,
    matches_parent_msg_id, try_parse_html_table,
};
pub use variables::{
    JULIA_VARIABLE_PROBE, PROBE_END_MARKER, PROBE_START_MARKER, PYTHON_VARIABLE_PROBE,
    R_VARIABLE_PROBE, RUST_EVCXR_VARIABLE_PROBE, parse_julia_variables, parse_python_variables,
    parse_r_variables, parse_rust_variables, parse_variables_for_language, parse_variables_json,
    probe_code_for_language,
};
pub use ws_session::{
    COLAB_PROXY_TOKEN_HEADER, RemoteJupyterRestClient, RemoteKernelRecord, RemoteWsConfig,
    RemoteWsKernelSession,
};
pub use zmq_session::{
    LocalZmqKernelSession, build_connection_info, extract_env_vars, substitute_connection_file,
};
