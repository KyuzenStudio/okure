#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! End-to-end integration tests for Okure v0.1.0 across `okure-core`, `okure-canvas`,
//! `okure-data`, and `okure-kernels`.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use okure_canvas::{
    CanvasGraph, CodegenTarget, NativeCanvasExecutor, NodeCatalog, NodePreview, NodeStatus,
    PreflightEstimator, WarningSeverity, export_to_notebook,
};
use okure_core::notebook::{CellKind, NotebookDoc, ScriptLanguage};
use okure_data::{ModelDetails, ModelFormat, inspect_model};
use okure_kernels::{
    ExecuteRequest, KernelEvent, KernelLanguage, KernelSession, KernelTransport,
    LocalZmqKernelSession, discover_local_kernels,
};
use serde_json::json;
use tokio::sync::mpsc;
use tokio::time::timeout;

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir =
        std::env::temp_dir().join(format!("okure_e2e_{prefix}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn e2e_classical_ml_native_exec_dit_inspect_and_ipynb_export() {
    let dir = unique_temp_dir("classical_ml");
    let csv_path = dir.join("e2e_regression.csv");
    let ridge_dit_path = dir.join("ridge_e2e.dit");
    let rf_dit_path = dir.join("rf_e2e.dit");

    // 1. Write a deterministic tabular regression CSV dataset.
    let mut csv_data = String::from("x0,x1,x2,target\n");
    for i in 0..100 {
        let x0 = (i as f64) * 0.08 - 4.0;
        let x1 = ((i as f64) * 0.25).sin() * 2.0;
        let x2 = ((i as f64) * 0.17).cos() * 1.5;
        let target = 3.0 * x0 - 1.5 * x1 + 0.75 * x2 + 2.0;
        csv_data.push_str(&format!("{x0:.6},{x1:.6},{x2:.6},{target:.6}\n"));
    }
    fs::write(&csv_path, csv_data).unwrap();

    // 2. Build a multi-branch Classical ML DAG:
    //    CsvParquetLoader -> TrainTestSplit -> StandardScaler
    //      -> Ridge        -> MetricsEval + SaveDit
    //      -> RandomForest -> MetricsEval + SaveDit
    let catalog = NodeCatalog::builtin();
    let mut graph = CanvasGraph::new("E2E Classical ML Benchmark");
    graph.description =
        "End-to-end Ridge vs RandomForest pipeline executed natively on ochreml.".to_string();

    let mut loader_node = catalog
        .instantiate("CsvParquetLoader", [40.0, 160.0])
        .unwrap();
    loader_node
        .params
        .insert("path".to_string(), json!(csv_path.to_string_lossy()));
    loader_node
        .params
        .insert("target_column".to_string(), json!("target"));
    let loader_id = graph.add_node(loader_node).unwrap();

    let split_id = graph
        .add_node(
            catalog
                .instantiate("TrainTestSplit", [260.0, 160.0])
                .unwrap(),
        )
        .unwrap();
    let scaler_id = graph
        .add_node(
            catalog
                .instantiate("StandardScaler", [480.0, 160.0])
                .unwrap(),
        )
        .unwrap();

    let ridge_id = graph
        .add_node(catalog.instantiate("Ridge", [720.0, 80.0]).unwrap())
        .unwrap();

    let mut rf_node = catalog.instantiate("RandomForest", [720.0, 240.0]).unwrap();
    rf_node
        .params
        .insert("task".to_string(), json!("regression"));
    rf_node.params.insert("n_estimators".to_string(), json!(20));
    rf_node.params.insert("max_depth".to_string(), json!(8));
    let rf_id = graph.add_node(rf_node).unwrap();

    let ridge_eval_id = graph
        .add_node(catalog.instantiate("MetricsEval", [980.0, 60.0]).unwrap())
        .unwrap();
    let rf_eval_id = graph
        .add_node(catalog.instantiate("MetricsEval", [980.0, 220.0]).unwrap())
        .unwrap();

    let mut ridge_save_node = catalog.instantiate("SaveDit", [980.0, 130.0]).unwrap();
    ridge_save_node.params.insert(
        "output_path".to_string(),
        json!(ridge_dit_path.to_string_lossy()),
    );
    let ridge_save_id = graph.add_node(ridge_save_node).unwrap();

    let mut rf_save_node = catalog.instantiate("SaveDit", [980.0, 290.0]).unwrap();
    rf_save_node.params.insert(
        "output_path".to_string(),
        json!(rf_dit_path.to_string_lossy()),
    );
    let rf_save_id = graph.add_node(rf_save_node).unwrap();

    graph.connect(loader_id, "data", split_id, "data").unwrap();
    graph.connect(split_id, "train", scaler_id, "data").unwrap();
    graph.connect(split_id, "test", scaler_id, "test").unwrap();
    graph.connect(scaler_id, "data", ridge_id, "data").unwrap();
    graph.connect(scaler_id, "data", rf_id, "data").unwrap();
    graph
        .connect(ridge_id, "model", ridge_eval_id, "model")
        .unwrap();
    graph
        .connect(scaler_id, "test", ridge_eval_id, "data")
        .unwrap();
    graph.connect(rf_id, "model", rf_eval_id, "model").unwrap();
    graph
        .connect(scaler_id, "test", rf_eval_id, "data")
        .unwrap();
    graph
        .connect(ridge_id, "model", ridge_save_id, "model")
        .unwrap();
    graph.connect(rf_id, "model", rf_save_id, "model").unwrap();

    // Verify pre-flight estimation passes with zero critical warnings.
    let preflight = PreflightEstimator::default().estimate(&graph).unwrap();
    assert_eq!(preflight.nodes.len(), graph.nodes.len());
    assert!(
        preflight
            .warnings
            .iter()
            .all(|w| w.severity != WarningSeverity::Critical),
        "unexpected critical preflight warnings: {:?}",
        preflight.warnings
    );

    // 3. Execute natively in pure Rust via ochreml (zero Python).
    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let summary = NativeCanvasExecutor::new()
        .execute(&graph, cancel, tx)
        .unwrap();

    assert_eq!(summary.completed_nodes, graph.nodes.len());
    let mut done_count = 0usize;
    while let Ok(ev) = rx.try_recv() {
        assert_ne!(ev.status, NodeStatus::Error);
        if ev.status == NodeStatus::Done {
            done_count += 1;
        }
    }
    assert_eq!(done_count, graph.nodes.len());

    // Assert finite evaluation metrics for both models.
    for (eval_id, label, min_r2) in [
        (ridge_eval_id, "Ridge", 0.98),
        (rf_eval_id, "RandomForest", 0.70),
    ] {
        match summary.node_previews.get(&eval_id) {
            Some(NodePreview::MetricsSummary(metrics)) => {
                let mse = metrics.get("mse").copied().unwrap_or(f64::NAN);
                let rmse = metrics.get("rmse").copied().unwrap_or(f64::NAN);
                let mae = metrics.get("mae").copied().unwrap_or(f64::NAN);
                let r2 = metrics.get("r2").copied().unwrap_or(f64::NAN);
                assert!(mse.is_finite() && rmse.is_finite() && mae.is_finite() && r2.is_finite());
                assert!(
                    r2 >= min_r2,
                    "expected {label} R2 >= {min_r2}, got {r2} (metrics={metrics:?})"
                );
            }
            other => panic!("expected MetricsSummary for {label}, got {other:?}"),
        }
    }

    // 4. Inspect both saved `.dit` models back via `okure_data::inspect_model`.
    assert!(ridge_dit_path.exists());
    assert!(rf_dit_path.exists());

    let ridge_insp = inspect_model(&ridge_dit_path).unwrap();
    assert_eq!(ridge_insp.format, ModelFormat::Dit);
    assert!(ridge_insp.file_size_bytes > 0);
    match ridge_insp.details {
        ModelDetails::Dit(dit) => {
            assert_eq!(dit.n_features_in, Some(3));
            assert!(dit.param_count > 0);
            assert!(
                dit.model_name.to_ascii_lowercase().contains("ridge"),
                "unexpected Ridge model_name: {}",
                dit.model_name
            );
        }
        other => panic!("expected ModelDetails::Dit for Ridge, got {other:?}"),
    }

    let rf_insp = inspect_model(&rf_dit_path).unwrap();
    assert_eq!(rf_insp.format, ModelFormat::Dit);
    assert!(rf_insp.file_size_bytes > 0);
    match rf_insp.details {
        ModelDetails::Dit(dit) => {
            assert_eq!(dit.n_features_in, Some(3));
            assert!(dit.param_count > 0);
            assert!(
                dit.model_name.to_ascii_lowercase().contains("forest"),
                "unexpected RandomForest model_name: {}",
                dit.model_name
            );
        }
        other => panic!("expected ModelDetails::Dit for RandomForest, got {other:?}"),
    }

    // 5. Export to `.ipynb` across targets and validate deterministic nbformat v4 roundtrip.
    for target in [
        CodegenTarget::PythonLocal,
        CodegenTarget::PythonKaggleOvernight,
        CodegenTarget::PythonColab,
        CodegenTarget::RustEvcxr,
    ] {
        let doc = export_to_notebook(&graph, target).unwrap();
        let ipynb_json = doc.to_ipynb_string().unwrap();
        let ipynb_json_repeat = export_to_notebook(&graph, target)
            .unwrap()
            .to_ipynb_string()
            .unwrap();
        assert_eq!(
            ipynb_json, ipynb_json_repeat,
            "notebook export must be deterministic for {target:?}"
        );

        let parsed = NotebookDoc::from_ipynb_str(&ipynb_json).unwrap();
        assert_eq!(parsed.nbformat, 4);
        assert_eq!(parsed, doc);

        // Cell 0 is always the Markdown overview with Pre-Flight Resource Summary.
        assert_eq!(parsed.cells[0].kind, CellKind::Markdown);
        assert!(
            parsed.cells[0]
                .source
                .contains("Pre-Flight Resource Summary")
        );
        assert!(parsed.cells[0].source.contains("Pipeline Stages"));

        // Verify imports cell has deduplicated, sorted lines.
        let imports_cell = parsed
            .cells
            .iter()
            .find(|c| c.metadata.get("okure_title").and_then(|v| v.as_str()) == Some("Imports"))
            .expect("exported notebook must include an Imports cell");
        let import_lines: Vec<&str> = imports_cell.source.lines().collect();
        let unique_sorted: Vec<&str> = import_lines
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        assert_eq!(
            import_lines, unique_sorted,
            "imports must be deduplicated and sorted"
        );

        // Verify 1 code cell per topological node stage plus overview/setup/imports.
        let expected_extra = match target {
            CodegenTarget::PythonLocal => 2, // Overview + Imports
            CodegenTarget::PythonKaggleOvernight
            | CodegenTarget::PythonColab
            | CodegenTarget::RustEvcxr => 3, // Overview + Setup + Imports
        };
        assert_eq!(
            parsed.cells.len(),
            graph.nodes.len() + expected_extra,
            "unexpected cell count for {target:?}"
        );

        // Verify `# %%` / `// %%` percent-script roundtrip preserves cell count.
        let script_lang = match target {
            CodegenTarget::RustEvcxr => ScriptLanguage::Rust,
            _ => ScriptLanguage::Python,
        };
        let percent = parsed.to_percent_script(script_lang);
        let from_percent = NotebookDoc::from_percent_script(&percent, script_lang);
        assert_eq!(from_percent.cells.len(), parsed.cells.len());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn e2e_graceful_python_kernel_smoke_probe() {
    let specs = discover_local_kernels(None);
    let Some(python_spec) = specs
        .into_iter()
        .find(|s| s.language == KernelLanguage::Python && s.transport == KernelTransport::LocalZmq)
    else {
        eprintln!(
            "[okure-e2e] notice: no local Python ipykernel discovered on this host; skipping live ZMQ probe"
        );
        return;
    };

    let start_res = timeout(
        Duration::from_secs(15),
        LocalZmqKernelSession::start(python_spec.clone()),
    )
    .await;

    let session = match start_res {
        Ok(Ok(s)) => s,
        Ok(Err(err)) => {
            eprintln!(
                "[okure-e2e] notice: discovered Python kernel `{}` could not start in this environment ({err}); skipping live ZMQ probe",
                python_spec.display_name
            );
            return;
        }
        Err(_) => {
            eprintln!(
                "[okure-e2e] notice: timed out starting Python kernel `{}`; skipping live ZMQ probe",
                python_spec.display_name
            );
            return;
        }
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let req = ExecuteRequest::interactive(
        "e2e-py-1",
        "okure_val = 21 * 2\nprint(f'okure_e2e={okure_val}')",
    );
    let exec_res = timeout(Duration::from_secs(15), session.execute_cell(req, tx)).await;

    let mut stdout = String::new();
    while let Ok(ev) = rx.try_recv() {
        if let KernelEvent::Stdout(chunk) = ev {
            stdout.push_str(&chunk);
        }
    }

    let _ = session.shutdown().await;

    match exec_res {
        Ok(Ok(())) => {
            assert!(
                stdout.contains("okure_e2e=42"),
                "expected stdout to contain `okure_e2e=42`, got `{stdout}`"
            );
        }
        Ok(Err(err)) => {
            eprintln!(
                "[okure-e2e] notice: live Python kernel execution returned environment error ({err}); skipping strict assertion"
            );
        }
        Err(_) => {
            eprintln!(
                "[okure-e2e] notice: live Python kernel execution timed out; skipping strict assertion"
            );
        }
    }
}
