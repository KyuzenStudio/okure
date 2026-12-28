#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! Visual ML/LLM/RL DAG engine, native pure-Rust `ochreml` runner, and deterministic `.ipynb` codegen.

mod classical_nodes;
pub mod codegen;
pub mod executor;
mod extended_nodes;
pub mod preflight;
pub mod registry;

pub use codegen::{BuiltinNodeCodegen, export_to_notebook, export_to_notebook_with};
pub use executor::{
    CanvasExecEvent, ExecutionSummary, NativeCanvasExecutor, NodePreview, NodeStatus,
};
pub use preflight::{
    NodeShapeInfo, PreflightBudgets, PreflightEstimator, PreflightReport, PreflightWarning,
    WarningSeverity,
};
pub use registry::{
    NodeCatalog, NodeTemplate, classical_ml_starter, clustering_starter, qlora_finetune_starter,
    quick_demo_starter, rl_cartpole_starter,
};

pub use okure_core::canvas::{
    CanvasGraph, CodegenContext, CodegenTarget, Edge, EdgeId, GeneratedCell, NodeCategory,
    NodeCodegen, NodeId, NodeSpec, PortDirection, PortSpec, PortType,
};

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use ochreml::DIT_MAGIC;
    use ochreml::ridge::Ridge;
    use okure_core::error::OkureError;
    use okure_core::notebook::{CellKind, NotebookDoc};
    use serde_json::json;
    use tokio::sync::mpsc;
    use uuid::Uuid;

    use super::*;

    fn temp_artifact_dir(prefix: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("okure_canvas_{prefix}_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn catalog_contains_all_required_nodes_and_valid_starters() {
        let catalog = NodeCatalog::builtin();
        let required_kinds = [
            // Data, Split & Eval (12)
            "CsvParquetLoader",
            "ColumnSelect",
            "TrainTestSplit",
            "KFoldSplit",
            "StratifiedKFoldSplit",
            "GroupKFoldSplit",
            "TimeSeriesSplitNode",
            "MetricsEval",
            "SaveDit",
            "ExportOnnxNode",
            "ExportTinyMlCNode",
            "ExportEdgeRustNode",
            // Preprocessing & Scaling (9)
            "StandardScaler",
            "MinMaxScaler",
            "MaxAbsScaler",
            "RobustScaler",
            "Normalizer",
            "Binarizer",
            "PowerTransformer",
            "QuantileTransformer",
            "KBinsDiscretizer",
            // Imputation & Features (10)
            "SimpleImputer",
            "KNNImputer",
            "MissingIndicator",
            "PolynomialFeatures",
            "SplineTransformer",
            "KernelCenterer",
            "RBFSampler",
            "VarianceThreshold",
            "SelectKBest",
            "SelectPercentile",
            // Encoders & Text (12)
            "OneHotEncoder",
            "OrdinalEncoder",
            "LabelEncoder",
            "LabelBinarizer",
            "MultiLabelBinarizer",
            "TargetEncoder",
            "CountVectorizer",
            "TfidfTransformer",
            "TfidfVectorizer",
            "HashingVectorizer",
            "DictVectorizer",
            "FeatureHasher",
            // Decomposition & Manifold (8)
            "PCA",
            "TruncatedSVD",
            "KernelPCA",
            "NMF",
            "CCA",
            "PLSRegression",
            "TSNE",
            "MDS",
            // Linear, Sparse & GLM (15)
            "LinearRegression",
            "Ridge",
            "RidgeCV",
            "RidgeClassifier",
            "Lasso",
            "ElasticNet",
            "LogisticRegression",
            "SGDModel",
            "HuberRegressor",
            "QuantileRegressor",
            "PoissonRegressor",
            "GammaRegressor",
            "TweedieRegressor",
            "LinearDiscriminantAnalysis",
            "QuadraticDiscriminantAnalysis",
            // SVM & Kernel (5)
            "LinearSVC",
            "LinearSVR",
            "SVC",
            "SVR",
            "KernelRidge",
            // Neighbors, NB & GP (7)
            "KNeighbors",
            "RadiusNeighbors",
            "GaussianNB",
            "BernoulliNB",
            "MultinomialNB",
            "ComplementNB",
            "GaussianProcess",
            // Trees & Ensembles (6)
            "DecisionTree",
            "RandomForest",
            "ExtraTrees",
            "GradientBoosting",
            "AdaBoost",
            "HistGradientBoosting",
            // Clustering & Anomaly (10)
            "KMeans",
            "MiniBatchKMeans",
            "GaussianMixture",
            "DBSCAN",
            "OPTICS",
            "SpectralClustering",
            "AgglomerativeClustering",
            "IsolationForest",
            "LocalOutlierFactor",
            "OneClassSVM",
            // Neural Nets & LLM (12)
            "MLP",
            "SequentialNN",
            "ConvNetNode",
            "RecurrentNetNode",
            "BpeTokenizerNode",
            "PretrainedModelLoader",
            "QuantizeNode",
            "TokenDatasetNode",
            "AttachLoRANode",
            "TrainLoRANode",
            "SaveAdapterNode",
            "PromptEvalNode",
            // Reinforcement Learning (6)
            "RlEnvNode",
            "RlAgentNode",
            "RlTabularAgentNode",
            "RlTrainEvalNode",
            "RlBanditNode",
            "SpatialPPONode",
            // Experimental (4)
            "ResoHDClassifier",
            "ResoHDRegressor",
            "EntroSketchClassifier",
            "EntroSketchAnomalyDetector",
        ];

        for kind in required_kinds {
            assert!(
                catalog.get(kind).is_some(),
                "missing required node template `{kind}`"
            );
        }
        assert_eq!(catalog.all().len(), required_kinds.len());
        assert_eq!(catalog.all().len(), 116);
        assert_eq!(catalog.groups().len(), 13);
        assert!(!catalog.search("kmeans").is_empty());
        assert!(!catalog.search("pca").is_empty());

        for starter in [
            quick_demo_starter(),
            classical_ml_starter(),
            clustering_starter(),
            qlora_finetune_starter(),
            rl_cartpole_starter(),
        ] {
            let topo = starter.topological_sort().unwrap();
            assert_eq!(topo.len(), starter.nodes.len());
            let json = starter.to_ochre_json().unwrap();
            let roundtripped = CanvasGraph::from_ochre_json(&json).unwrap();
            assert_eq!(roundtripped, starter);
        }
    }

    #[test]
    fn preflight_estimator_computes_shapes_params_and_budget_warnings() {
        let qlora = qlora_finetune_starter();
        let report = PreflightEstimator::default().estimate(&qlora).unwrap();
        assert_eq!(report.nodes.len(), qlora.nodes.len());
        assert!(report.total_params > 0);
        assert!(report.trainable_params > 0);
        assert!(report.trainable_params < report.total_params);
        assert!(report.peak_ram_mb > 0.0);

        // Enforce a tiny RAM budget so a Critical warning is guaranteed.
        let strict = PreflightEstimator::new(PreflightBudgets {
            ram_budget_mb: 0.001,
            vram_budget_mb: 0.001,
        });
        let strict_report = strict.estimate(&qlora).unwrap();
        assert!(
            strict_report
                .warnings
                .iter()
                .any(|w| w.severity == WarningSeverity::Critical && w.message.contains("Peak RAM"))
        );

        // Verify unconnected required input port triggers a warning.
        let catalog = NodeCatalog::builtin();
        let mut disconnected = CanvasGraph::new("Missing Input");
        disconnected
            .add_node(catalog.instantiate("Ridge", [0.0, 0.0]).unwrap())
            .unwrap();
        let disc_report = PreflightEstimator::default()
            .estimate(&disconnected)
            .unwrap();
        assert!(
            disc_report
                .warnings
                .iter()
                .any(|w| w.message.contains("missing required input port"))
        );
    }

    #[test]
    fn classical_ml_end_to_end_on_temp_csv_saves_valid_dit() {
        let dir = temp_artifact_dir("classical_csv");
        let csv_path = dir.join("housing_tiny.csv");
        let dit_path = dir.join("ridge_model.dit");

        let mut csv_body = String::from("f0,f1,f2,target\n");
        for i in 0..80 {
            let x0 = (i as f64) * 0.1 - 4.0;
            let x1 = ((i as f64) * 0.3).sin() * 2.0;
            let x2 = ((i as f64) * 0.2).cos() * 1.5;
            let y = 2.5 * x0 - 1.2 * x1 + 0.8 * x2 + 3.0;
            csv_body.push_str(&format!("{x0:.6},{x1:.6},{x2:.6},{y:.6}\n"));
        }
        fs::write(&csv_path, csv_body).unwrap();

        let mut graph = classical_ml_starter();
        for node in &mut graph.nodes {
            if node.kind == "CsvParquetLoader" {
                node.params
                    .insert("path".to_string(), json!(csv_path.to_string_lossy()));
                node.params
                    .insert("target_column".to_string(), json!("target"));
            } else if node.kind == "SaveDit" {
                node.params
                    .insert("output_path".to_string(), json!(dit_path.to_string_lossy()));
            }
        }

        let (tx, mut rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let summary = NativeCanvasExecutor::new()
            .execute(&graph, cancel, tx)
            .unwrap();

        assert_eq!(summary.completed_nodes, graph.nodes.len());
        assert!(dit_path.exists(), "expected .dit model file to be written");

        let bytes = fs::read(&dit_path).unwrap();
        assert!(bytes.starts_with(DIT_MAGIC));
        let reloaded = Ridge::from_bytes(&bytes, Some("cpu")).unwrap();
        assert_eq!(reloaded.n_features_in_, Some(3));

        // Verify MetricsEval produced high R2 on the linear dataset.
        let eval_node_id = graph
            .nodes
            .iter()
            .find(|n| n.kind == "MetricsEval")
            .unwrap()
            .id;
        match summary.node_previews.get(&eval_node_id) {
            Some(NodePreview::MetricsSummary(m)) => {
                let r2 = m.get("r2").copied().unwrap_or(-1.0);
                assert!(r2 > 0.98, "expected R2 > 0.98, got {r2}");
            }
            other => panic!("expected MetricsSummary preview, got {other:?}"),
        }

        let mut done_events = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if ev.status == NodeStatus::Done {
                done_events += 1;
                assert!((ev.progress - 1.0).abs() < f32::EPSILON);
            }
        }
        assert_eq!(done_events, graph.nodes.len());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn classical_ml_classification_with_pca_and_forest_emits_confusion_matrix() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Classification PCA + RF");

        let mut loader_node = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
        loader_node
            .params
            .insert("synthetic_task".to_string(), json!("classification"));
        loader_node
            .params
            .insert("synthetic_rows".to_string(), json!(100));
        loader_node
            .params
            .insert("synthetic_features".to_string(), json!(5));
        let loader = graph.add_node(loader_node).unwrap();

        let split = graph
            .add_node(catalog.instantiate("TrainTestSplit", [200.0, 0.0]).unwrap())
            .unwrap();
        let pca = graph
            .add_node(catalog.instantiate("PCA", [400.0, 0.0]).unwrap())
            .unwrap();
        let mut rf_node = catalog.instantiate("RandomForest", [600.0, 0.0]).unwrap();
        rf_node.params.insert("n_estimators".to_string(), json!(12));
        let rf = graph.add_node(rf_node).unwrap();
        let eval = graph
            .add_node(catalog.instantiate("MetricsEval", [800.0, 0.0]).unwrap())
            .unwrap();

        graph.connect(loader, "data", split, "data").unwrap();
        graph.connect(split, "train", pca, "data").unwrap();
        graph.connect(split, "test", pca, "test").unwrap();
        graph.connect(pca, "data", rf, "data").unwrap();
        graph.connect(rf, "model", eval, "model").unwrap();
        graph.connect(pca, "test", eval, "data").unwrap();

        let (tx, _rx) = mpsc::unbounded_channel();
        let summary = NativeCanvasExecutor::new()
            .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
            .unwrap();

        assert_eq!(summary.completed_nodes, 5);
        match summary.node_previews.get(&eval) {
            Some(NodePreview::ConfusionMatrix {
                labels,
                matrix,
                metrics,
            }) => {
                assert_eq!(labels.len(), 2);
                assert_eq!(matrix.len(), 2);
                assert!(metrics.contains_key("accuracy"));
                assert!(metrics.contains_key("f1_macro"));
            }
            other => panic!("expected ConfusionMatrix preview, got {other:?}"),
        }
    }

    #[test]
    fn rl_cartpole_native_execution_returns_reward_curve_and_saves_dit() {
        let dir = temp_artifact_dir("rl_cartpole");
        let dit_path = dir.join("ppo_cartpole.dit");

        let mut graph = rl_cartpole_starter();
        for node in &mut graph.nodes {
            if node.kind == "RlTrainEvalNode" {
                node.params
                    .insert("total_timesteps".to_string(), json!(256));
                node.params.insert("eval_episodes".to_string(), json!(3));
            } else if node.kind == "SaveDit" {
                node.params
                    .insert("output_path".to_string(), json!(dit_path.to_string_lossy()));
            }
        }

        let (tx, _rx) = mpsc::unbounded_channel();
        let summary = NativeCanvasExecutor::new()
            .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
            .unwrap();

        assert_eq!(summary.completed_nodes, graph.nodes.len());
        assert!(dit_path.exists());
        let bytes = fs::read(&dit_path).unwrap();
        assert!(bytes.starts_with(DIT_MAGIC));

        let train_id = graph
            .nodes
            .iter()
            .find(|n| n.kind == "RlTrainEvalNode")
            .unwrap()
            .id;
        match summary.node_previews.get(&train_id) {
            Some(NodePreview::LossCurve(points)) => {
                assert!(
                    !points.is_empty(),
                    "expected non-empty episode reward curve"
                );
                assert!(points.iter().all(|(_, r)| r.is_finite() && *r > 0.0));
            }
            other => panic!("expected LossCurve preview for RL training, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qlora_synthetic_pipeline_runs_end_to_end_and_saves_adapter() {
        let dir = temp_artifact_dir("qlora_synthetic");
        let adapter_path = dir.join("tiny_lora.dit");

        let mut graph = qlora_finetune_starter();
        for node in &mut graph.nodes {
            if node.kind == "TrainLoRANode" {
                node.params.insert("steps".to_string(), json!(3));
                node.params
                    .insert("optimizer".to_string(), json!("AdamW8bit"));
            } else if node.kind == "SaveAdapterNode" {
                node.params.insert(
                    "output_path".to_string(),
                    json!(adapter_path.to_string_lossy()),
                );
            } else if node.kind == "PromptEvalNode" {
                node.params.insert("max_new_tokens".to_string(), json!(6));
            }
        }

        let (tx, _rx) = mpsc::unbounded_channel();
        let summary = NativeCanvasExecutor::new()
            .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
            .unwrap();

        assert_eq!(summary.completed_nodes, graph.nodes.len());
        assert!(adapter_path.exists());
        let bytes = fs::read(&adapter_path).unwrap();
        assert!(bytes.starts_with(DIT_MAGIC));

        let train_id = graph
            .nodes
            .iter()
            .find(|n| n.kind == "TrainLoRANode")
            .unwrap()
            .id;
        match summary.node_previews.get(&train_id) {
            Some(NodePreview::LossCurve(points)) => {
                assert_eq!(points.len(), 3);
                assert!(points.iter().all(|(_, loss)| loss.is_finite()));
            }
            other => panic!("expected LossCurve preview for TrainLoRANode, got {other:?}"),
        }

        let eval_id = graph
            .nodes
            .iter()
            .find(|n| n.kind == "PromptEvalNode")
            .unwrap()
            .id;
        match summary.node_previews.get(&eval_id) {
            Some(NodePreview::TextGeneration {
                generated,
                token_count,
                ..
            }) => {
                assert_eq!(*token_count, 6);
                assert!(!generated.is_empty());
            }
            other => panic!("expected TextGeneration preview, got {other:?}"),
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn executor_honors_cancellation_flag() {
        let graph = classical_ml_starter();
        let cancel = Arc::new(AtomicBool::new(true));
        let (tx, _rx) = mpsc::unbounded_channel();
        let err = NativeCanvasExecutor::new()
            .execute(&graph, cancel, tx)
            .unwrap_err();
        assert!(matches!(err, OkureError::Cancelled));
    }

    #[test]
    fn deterministic_ipynb_and_evcxr_codegen_roundtrip_parity() {
        let graph = qlora_finetune_starter();

        for target in [
            CodegenTarget::PythonLocal,
            CodegenTarget::PythonKaggleOvernight,
            CodegenTarget::PythonColab,
            CodegenTarget::RustEvcxr,
        ] {
            let doc_a = export_to_notebook(&graph, target).unwrap();
            let doc_b = export_to_notebook(&graph, target).unwrap();

            let json_a = doc_a.to_ipynb_string().unwrap();
            let json_b = doc_b.to_ipynb_string().unwrap();
            assert_eq!(
                json_a, json_b,
                "codegen must be deterministic for {target:?}"
            );

            let reparsed = NotebookDoc::from_ipynb_str(&json_a).unwrap();
            assert_eq!(reparsed, doc_a);
            assert_eq!(reparsed.nbformat, 4);
            assert_eq!(reparsed.cells[0].kind, CellKind::Markdown);
            assert!(
                reparsed.cells[0]
                    .source
                    .contains("Pre-Flight Resource Summary")
            );

            match target {
                CodegenTarget::PythonKaggleOvernight | CodegenTarget::PythonColab => {
                    assert!(reparsed.cells[1].source.contains("!pip install -q ochreml"));
                    assert!(reparsed.cells[1].source.contains("okure_checkpoint_path"));
                }
                CodegenTarget::RustEvcxr => {
                    assert!(
                        reparsed.cells[1]
                            .source
                            .contains(":dep ochreml = \"1.0.1-alpha.10\"")
                    );
                }
                CodegenTarget::PythonLocal => {}
            }
        }
    }

    #[test]
    fn logistic_regression_and_hist_gb_execute_cleanly() {
        let catalog = NodeCatalog::builtin();
        for model_kind in ["LogisticRegression", "HistGradientBoosting"] {
            let mut graph = CanvasGraph::new(format!("Test {model_kind}"));
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_task".to_string(), json!("classification"));
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(80));
            let loader_id = graph.add_node(loader).unwrap();
            let split_id = graph
                .add_node(catalog.instantiate("TrainTestSplit", [150.0, 0.0]).unwrap())
                .unwrap();
            let model_id = graph
                .add_node(catalog.instantiate(model_kind, [300.0, 0.0]).unwrap())
                .unwrap();
            let eval_id = graph
                .add_node(catalog.instantiate("MetricsEval", [450.0, 0.0]).unwrap())
                .unwrap();

            graph.connect(loader_id, "data", split_id, "data").unwrap();
            graph.connect(split_id, "train", model_id, "data").unwrap();
            graph.connect(model_id, "model", eval_id, "model").unwrap();
            graph.connect(split_id, "test", eval_id, "data").unwrap();

            let (tx, _rx) = mpsc::unbounded_channel();
            let summary = NativeCanvasExecutor::new()
                .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(summary.completed_nodes, 4);
            assert!(matches!(
                summary.node_previews.get(&eval_id),
                Some(NodePreview::ConfusionMatrix { .. })
            ));
        }
    }

    #[test]
    fn rl_pendulum_sac_and_gridworld_dqn_execute_natively() {
        let catalog = NodeCatalog::builtin();
        for (env_kind, algo) in [("Pendulum", "SAC"), ("GridWorld", "DQN")] {
            let mut graph = CanvasGraph::new(format!("{env_kind} {algo}"));
            let mut env_node = catalog.instantiate("RlEnvNode", [0.0, 0.0]).unwrap();
            env_node
                .params
                .insert("env_kind".to_string(), json!(env_kind));
            env_node.params.insert("max_steps".to_string(), json!(50));
            let env_id = graph.add_node(env_node).unwrap();

            let mut agent_node = catalog.instantiate("RlAgentNode", [200.0, 0.0]).unwrap();
            agent_node
                .params
                .insert("algorithm".to_string(), json!(algo));
            agent_node
                .params
                .insert("hidden_sizes".to_string(), json!([32, 32]));
            let agent_id = graph.add_node(agent_node).unwrap();

            let mut train_node = catalog
                .instantiate("RlTrainEvalNode", [400.0, 0.0])
                .unwrap();
            train_node
                .params
                .insert("total_timesteps".to_string(), json!(64));
            train_node
                .params
                .insert("eval_episodes".to_string(), json!(2));
            let train_id = graph.add_node(train_node).unwrap();

            graph.connect(env_id, "env", agent_id, "env").unwrap();
            graph.connect(env_id, "env", train_id, "env").unwrap();
            graph.connect(agent_id, "agent", train_id, "agent").unwrap();

            let (tx, _rx) = mpsc::unbounded_channel();
            let summary = NativeCanvasExecutor::new()
                .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(summary.completed_nodes, 3);
            assert!(matches!(
                summary.node_previews.get(&train_id),
                Some(NodePreview::LossCurve(pts)) if !pts.is_empty()
            ));
        }
    }

    #[test]
    fn qlora_muon_and_bf16_quantization_execute_and_codegen_all_starters() {
        let mut graph = qlora_finetune_starter();
        let save_ids: Vec<NodeId> = graph
            .nodes
            .iter()
            .filter(|n| n.kind == "SaveAdapterNode")
            .map(|n| n.id)
            .collect();
        for id in save_ids {
            graph.remove_node(id);
        }
        for node in &mut graph.nodes {
            if node.kind == "QuantizeNode" {
                node.params.insert("quant_type".to_string(), json!("BF16"));
            } else if node.kind == "TrainLoRANode" {
                node.params.insert("optimizer".to_string(), json!("Muon"));
                node.params.insert("steps".to_string(), json!(2));
            } else if node.kind == "PromptEvalNode" {
                node.params.insert("max_new_tokens".to_string(), json!(4));
            }
        }

        let (tx, _rx) = mpsc::unbounded_channel();
        let summary = NativeCanvasExecutor::new()
            .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
            .unwrap();
        assert_eq!(summary.completed_nodes, graph.nodes.len());

        // Verify deterministic codegen across Quick Demo, Classical ML, Clustering, and RL starters too.
        let demo = quick_demo_starter();
        let (demo_tx, _demo_rx) = mpsc::unbounded_channel();
        let demo_summary = NativeCanvasExecutor::new()
            .execute(&demo, Arc::new(AtomicBool::new(false)), demo_tx)
            .unwrap();
        assert_eq!(demo_summary.completed_nodes, 4);

        for starter in [
            quick_demo_starter(),
            classical_ml_starter(),
            clustering_starter(),
            rl_cartpole_starter(),
        ] {
            let py_doc = export_to_notebook(&starter, CodegenTarget::PythonLocal).unwrap();
            let rs_doc = export_to_notebook(&starter, CodegenTarget::RustEvcxr).unwrap();
            assert_eq!(
                py_doc.to_ipynb_string().unwrap(),
                export_to_notebook(&starter, CodegenTarget::PythonLocal)
                    .unwrap()
                    .to_ipynb_string()
                    .unwrap()
            );
            assert_eq!(
                rs_doc.to_ipynb_string().unwrap(),
                export_to_notebook(&starter, CodegenTarget::RustEvcxr)
                    .unwrap()
                    .to_ipynb_string()
                    .unwrap()
            );
        }
    }

    #[test]
    fn extended_preprocessors_and_supervised_estimators_execute_natively() {
        let catalog = NodeCatalog::builtin();

        // Non-negative scaling + decomposition + selection
        for prep_kind in [
            "MinMaxScaler",
            "MaxAbsScaler",
            "RobustScaler",
            "Normalizer",
            "Binarizer",
            "PowerTransformer",
            "QuantileTransformer",
            "KBinsDiscretizer",
            "SimpleImputer",
            "KNNImputer",
            "PolynomialFeatures",
            "RBFSampler",
            "VarianceThreshold",
            "SelectKBest",
            "SelectPercentile",
            "TruncatedSVD",
            "KernelPCA",
            "TSNE",
            "MDS",
        ] {
            let mut g = CanvasGraph::new(prep_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(30));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(4));
            let l_id = g.add_node(loader).unwrap();
            let s_id = g
                .add_node(catalog.instantiate("TrainTestSplit", [100.0, 0.0]).unwrap())
                .unwrap();
            let p_id = g
                .add_node(catalog.instantiate(prep_kind, [200.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", s_id, "data").unwrap();
            g.connect(s_id, "train", p_id, "data").unwrap();
            g.connect(s_id, "test", p_id, "test").unwrap();

            let (tx, _rx) = mpsc::unbounded_channel();
            let summary = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(summary.completed_nodes, 3, "prep {prep_kind} failed");
        }

        // Extended classification & regression models
        let cases: &[(&str, &str)] = &[
            ("LinearRegression", "regression"),
            ("RidgeClassifier", "classification"),
            ("Lasso", "regression"),
            ("ElasticNet", "regression"),
            ("SGDModel", "classification"),
            ("HuberRegressor", "regression"),
            ("LinearDiscriminantAnalysis", "classification"),
            ("QuadraticDiscriminantAnalysis", "classification"),
            ("LinearSVC", "classification"),
            ("LinearSVR", "regression"),
            ("SVC", "classification"),
            ("SVR", "regression"),
            ("KernelRidge", "regression"),
            ("KNeighbors", "classification"),
            ("GaussianNB", "classification"),
            ("BernoulliNB", "classification"),
            ("DecisionTree", "classification"),
            ("ExtraTrees", "classification"),
            ("GradientBoosting", "classification"),
            ("AdaBoost", "classification"),
            ("MLP", "classification"),
        ];
        for &(model_kind, synth_task) in cases {
            let mut g = CanvasGraph::new(model_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(40));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(4));
            loader
                .params
                .insert("synthetic_task".to_string(), json!(synth_task));
            let l_id = g.add_node(loader).unwrap();
            let s_id = g
                .add_node(catalog.instantiate("TrainTestSplit", [100.0, 0.0]).unwrap())
                .unwrap();
            let m_id = g
                .add_node(catalog.instantiate(model_kind, [200.0, 0.0]).unwrap())
                .unwrap();
            let e_id = g
                .add_node(catalog.instantiate("MetricsEval", [300.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", s_id, "data").unwrap();
            g.connect(s_id, "train", m_id, "data").unwrap();
            g.connect(s_id, "test", e_id, "data").unwrap();
            g.connect(m_id, "model", e_id, "model").unwrap();

            let (tx, _rx) = mpsc::unbounded_channel();
            let summary = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(summary.completed_nodes, 4, "model {model_kind} failed");
        }
    }

    #[test]
    fn clustering_anomaly_and_tabular_rl_execute_and_codegen_all_116_templates() {
        let catalog = NodeCatalog::builtin();

        // Execute clustering starter
        let mut cg = clustering_starter();
        let save_ids: Vec<NodeId> = cg
            .nodes
            .iter()
            .filter(|n| n.kind == "SaveDit")
            .map(|n| n.id)
            .collect();
        for id in save_ids {
            cg.remove_node(id);
        }
        let (tx, _rx) = mpsc::unbounded_channel();
        let c_sum = NativeCanvasExecutor::new()
            .execute(&cg, Arc::new(AtomicBool::new(false)), tx)
            .unwrap();
        assert_eq!(c_sum.completed_nodes, cg.nodes.len());

        // Execute remaining cluster & anomaly algorithms
        for clus_kind in [
            "MiniBatchKMeans",
            "GaussianMixture",
            "DBSCAN",
            "AgglomerativeClustering",
            "IsolationForest",
            "LocalOutlierFactor",
            "OneClassSVM",
        ] {
            let mut g = CanvasGraph::new(clus_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(30));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(3));
            let l_id = g.add_node(loader).unwrap();
            let c_id = g
                .add_node(catalog.instantiate(clus_kind, [150.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", c_id, "data").unwrap();

            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 2, "cluster/anomaly {clus_kind} failed");
        }

        // Execute DoubleDQN + Tabular QLearning on GridWorld
        for (agent_kind, algo_name, env_kind) in [
            ("RlAgentNode", "DoubleDQN", "CartPole"),
            ("RlAgentNode", "A2C", "CartPole"),
            ("RlTabularAgentNode", "QLearning", "GridWorld"),
        ] {
            let mut g = CanvasGraph::new(algo_name);
            let mut env = catalog.instantiate("RlEnvNode", [0.0, 0.0]).unwrap();
            env.params.insert("env_kind".to_string(), json!(env_kind));
            env.params.insert("max_steps".to_string(), json!(25));
            let e_id = g.add_node(env).unwrap();

            let mut ag = catalog.instantiate(agent_kind, [200.0, 0.0]).unwrap();
            ag.params.insert("algorithm".to_string(), json!(algo_name));
            if agent_kind == "RlAgentNode" {
                ag.params
                    .insert("hidden_sizes".to_string(), json!([16, 16]));
            }
            let a_id = g.add_node(ag).unwrap();

            let mut tr = catalog
                .instantiate("RlTrainEvalNode", [400.0, 0.0])
                .unwrap();
            tr.params.insert("total_timesteps".to_string(), json!(40));
            tr.params.insert("eval_episodes".to_string(), json!(2));
            let t_id = g.add_node(tr).unwrap();

            g.connect(e_id, "env", a_id, "env").unwrap();
            g.connect(e_id, "env", t_id, "env").unwrap();
            g.connect(a_id, "agent", t_id, "agent").unwrap();

            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 3, "rl {algo_name} failed");
        }

        // Verify preflight (no unknown-node warnings) + Python & Rust codegen across all 116 node templates.
        for tpl in catalog.all() {
            let mut g = CanvasGraph::new(&tpl.kind);
            g.add_node(tpl.instantiate([0.0, 0.0])).unwrap();
            let report = PreflightEstimator::default().estimate(&g).unwrap();
            assert_eq!(report.nodes.len(), 1);
            assert!(
                !report
                    .warnings
                    .iter()
                    .any(|w| w.message.contains("Unknown node kind")),
                "preflight missing handler for `{}`",
                tpl.kind
            );
            let py = export_to_notebook(&g, CodegenTarget::PythonLocal).unwrap();
            let rs = export_to_notebook(&g, CodegenTarget::RustEvcxr).unwrap();
            assert!(!py.cells.is_empty());
            assert!(!rs.cells.is_empty());
        }
    }

    #[test]
    fn v101_all_42_new_nodes_execute_natively() {
        let catalog = NodeCatalog::builtin();
        let dir = temp_artifact_dir("v101_42_nodes");

        // 1. CV Splitters (4)
        for (split_kind, task) in [
            ("KFoldSplit", "regression"),
            ("StratifiedKFoldSplit", "classification"),
            ("GroupKFoldSplit", "regression"),
            ("TimeSeriesSplitNode", "regression"),
        ] {
            let mut g = CanvasGraph::new(split_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(36));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(4));
            loader
                .params
                .insert("synthetic_task".to_string(), json!(task));
            let l_id = g.add_node(loader).unwrap();
            let s_id = g
                .add_node(catalog.instantiate(split_kind, [150.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", s_id, "data").unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 2, "splitter {split_kind} failed");
        }

        // 2. ONNX, TinyML C99, Edge no_std Rust exports (3)
        {
            let mut g = CanvasGraph::new("Exports");
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(30));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(3));
            let l_id = g.add_node(loader).unwrap();
            let r_id = g
                .add_node(catalog.instantiate("Ridge", [150.0, 0.0]).unwrap())
                .unwrap();
            let mut onnx = catalog.instantiate("ExportOnnxNode", [300.0, 0.0]).unwrap();
            onnx.params.insert(
                "output_path".to_string(),
                json!(dir.join("model.onnx").to_string_lossy()),
            );
            let onnx_id = g.add_node(onnx).unwrap();
            let mut tiny_c = catalog
                .instantiate("ExportTinyMlCNode", [300.0, 120.0])
                .unwrap();
            tiny_c.params.insert(
                "output_path".to_string(),
                json!(dir.join("model_edge.h").to_string_lossy()),
            );
            let c_id = g.add_node(tiny_c).unwrap();
            let mut edge_rs = catalog
                .instantiate("ExportEdgeRustNode", [300.0, 240.0])
                .unwrap();
            edge_rs.params.insert(
                "output_path".to_string(),
                json!(dir.join("model_edge.rs").to_string_lossy()),
            );
            let rs_id = g.add_node(edge_rs).unwrap();
            g.connect(l_id, "data", r_id, "data").unwrap();
            g.connect(r_id, "model", onnx_id, "model").unwrap();
            g.connect(r_id, "model", c_id, "model").unwrap();
            g.connect(r_id, "model", rs_id, "model").unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 5);
            assert!(dir.join("model.onnx").exists());
            assert!(dir.join("model_edge.h").exists());
            assert!(dir.join("model_edge.rs").exists());
        }

        // 3. Preprocessing / Encoders / Cross-Decomp (11)
        for prep_kind in [
            "KernelCenterer",
            "SplineTransformer",
            "MissingIndicator",
            "OneHotEncoder",
            "OrdinalEncoder",
            "LabelEncoder",
            "LabelBinarizer",
            "MultiLabelBinarizer",
            "TargetEncoder",
            "TfidfTransformer",
            "CCA",
        ] {
            let mut g = CanvasGraph::new(prep_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(24));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(4));
            let l_id = g.add_node(loader).unwrap();
            let s_id = g
                .add_node(catalog.instantiate("TrainTestSplit", [100.0, 0.0]).unwrap())
                .unwrap();
            let p_id = g
                .add_node(catalog.instantiate(prep_kind, [200.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", s_id, "data").unwrap();
            g.connect(s_id, "train", p_id, "data").unwrap();
            g.connect(s_id, "test", p_id, "test").unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 3, "prep/encoder {prep_kind} failed");
        }

        // 4. Text / dict feature extractors (5)
        for text_kind in [
            "CountVectorizer",
            "TfidfVectorizer",
            "HashingVectorizer",
            "DictVectorizer",
            "FeatureHasher",
        ] {
            let mut g = CanvasGraph::new(text_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(20));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(4));
            let l_id = g.add_node(loader).unwrap();
            let s_id = g
                .add_node(catalog.instantiate("TrainTestSplit", [100.0, 0.0]).unwrap())
                .unwrap();
            let t_id = g
                .add_node(catalog.instantiate(text_kind, [200.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", s_id, "data").unwrap();
            g.connect(s_id, "train", t_id, "data").unwrap();
            g.connect(s_id, "test", t_id, "test").unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 3, "text node {text_kind} failed");
        }

        // 5. Supervised models + Cross-Decomp Regressor + Deep Learning + Experimental (12)
        let supervised_cases: &[(&str, &str)] = &[
            ("PLSRegression", "regression"),
            ("RidgeCV", "regression"),
            ("QuantileRegressor", "regression"),
            ("GammaRegressor", "regression"),
            ("TweedieRegressor", "regression"),
            ("RadiusNeighbors", "classification"),
            ("ComplementNB", "classification"),
            ("SequentialNN", "classification"),
            ("ConvNetNode", "classification"),
            ("ResoHDClassifier", "classification"),
            ("ResoHDRegressor", "regression"),
            ("EntroSketchClassifier", "classification"),
        ];
        for &(model_kind, synth_task) in supervised_cases {
            let mut g = CanvasGraph::new(model_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(32));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(4));
            loader
                .params
                .insert("synthetic_task".to_string(), json!(synth_task));
            let l_id = g.add_node(loader).unwrap();
            let s_id = g
                .add_node(catalog.instantiate("TrainTestSplit", [100.0, 0.0]).unwrap())
                .unwrap();
            let mut model_node = catalog.instantiate(model_kind, [200.0, 0.0]).unwrap();
            if model_kind == "SequentialNN" || model_kind == "ConvNetNode" {
                model_node.params.insert("epochs".to_string(), json!(3));
            }
            if model_kind == "ConvNetNode" {
                model_node.params.insert("height".to_string(), json!(2));
                model_node.params.insert("width".to_string(), json!(2));
            }
            let m_id = g.add_node(model_node).unwrap();
            let e_id = g
                .add_node(catalog.instantiate("MetricsEval", [300.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", s_id, "data").unwrap();
            g.connect(s_id, "train", m_id, "data").unwrap();
            g.connect(s_id, "test", e_id, "data").unwrap();
            g.connect(m_id, "model", e_id, "model").unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 4, "model {model_kind} failed");
        }

        // 6. Unsupervised clustering, RNN sequence training & experimental anomaly (4)
        for unsup_kind in [
            "OPTICS",
            "SpectralClustering",
            "RecurrentNetNode",
            "EntroSketchAnomalyDetector",
        ] {
            let mut g = CanvasGraph::new(unsup_kind);
            let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
            loader
                .params
                .insert("synthetic_rows".to_string(), json!(24));
            loader
                .params
                .insert("synthetic_features".to_string(), json!(3));
            let l_id = g.add_node(loader).unwrap();
            let u_id = g
                .add_node(catalog.instantiate(unsup_kind, [150.0, 0.0]).unwrap())
                .unwrap();
            g.connect(l_id, "data", u_id, "data").unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 2, "unsupervised {unsup_kind} failed");
        }

        // 7. BPE Tokenizer, Multi-Armed Bandit, SpatialPPO (3)
        {
            let mut g = CanvasGraph::new("BpeAndRl");
            g.add_node(catalog.instantiate("BpeTokenizerNode", [0.0, 0.0]).unwrap())
                .unwrap();
            let mut bandit = catalog.instantiate("RlBanditNode", [0.0, 120.0]).unwrap();
            bandit.params.insert("steps".to_string(), json!(60));
            g.add_node(bandit).unwrap();
            let mut sppo = catalog.instantiate("SpatialPPONode", [0.0, 240.0]).unwrap();
            sppo.params.insert("total_timesteps".to_string(), json!(32));
            sppo.params.insert("eval_episodes".to_string(), json!(2));
            g.add_node(sppo).unwrap();
            let (tx, _rx) = mpsc::unbounded_channel();
            let sum = NativeCanvasExecutor::new()
                .execute(&g, Arc::new(AtomicBool::new(false)), tx)
                .unwrap();
            assert_eq!(sum.completed_nodes, 3);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn executor_with_base_dir_resolves_relative_csv_and_dit_output_paths() {
        let base_dir = temp_artifact_dir("base_dir_rel");
        let data_dir = base_dir.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let csv_path = data_dir.join("sample.csv");
        fs::write(
            &csv_path,
            "x1,x2,target\n1.0,2.0,5.0\n2.0,3.0,8.0\n3.0,4.0,11.0\n4.0,5.0,14.0\n5.0,6.0,17.0\n6.0,7.0,20.0\n",
        )
        .unwrap();

        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("RelativePaths");

        let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
        loader
            .params
            .insert("path".to_string(), json!("data/sample.csv"));
        let l_id = graph.add_node(loader).unwrap();

        let r_id = graph
            .add_node(catalog.instantiate("Ridge", [150.0, 0.0]).unwrap())
            .unwrap();
        let s_id = graph
            .add_node(catalog.instantiate("SaveDit", [300.0, 0.0]).unwrap())
            .unwrap();

        graph.connect(l_id, "data", r_id, "data").unwrap();
        graph.connect(r_id, "model", s_id, "model").unwrap();

        let (tx, _rx) = mpsc::unbounded_channel();
        let summary = NativeCanvasExecutor::with_base_dir(&base_dir)
            .execute(&graph, Arc::new(AtomicBool::new(false)), tx)
            .unwrap();
        assert_eq!(summary.completed_nodes, 3);

        let expected_dit = base_dir.join("artifacts/model.dit");
        assert!(expected_dit.exists(), "expected {}", expected_dit.display());
        match summary.node_previews.get(&s_id) {
            Some(NodePreview::ModelSummary { details, .. }) => {
                assert_eq!(
                    details.get("path").map(String::as_str),
                    Some(expected_dit.to_string_lossy().as_ref())
                );
            }
            other => panic!("unexpected SaveDit preview: {other:?}"),
        }

        let _ = fs::remove_dir_all(&base_dir);
    }

    #[test]
    fn auto_layout_dag_orders_layers_left_to_right() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Layout Test");
        let n1 = graph
            .add_node(
                catalog
                    .instantiate("CsvParquetLoader", [900.0, 50.0])
                    .unwrap(),
            )
            .unwrap();
        let n2 = graph
            .add_node(
                catalog
                    .instantiate("StandardScaler", [100.0, 400.0])
                    .unwrap(),
            )
            .unwrap();
        let n3 = graph
            .add_node(catalog.instantiate("Ridge", [50.0, -200.0]).unwrap())
            .unwrap();
        graph.connect(n1, "data", n2, "data").unwrap();
        graph.connect(n2, "data", n3, "data").unwrap();

        graph.auto_layout_dag();

        let x1 = graph.node(n1).unwrap().position[0];
        let x2 = graph.node(n2).unwrap().position[0];
        let x3 = graph.node(n3).unwrap().position[0];
        assert!(x1 < x2, "expected n1 ({x1}) left of n2 ({x2})");
        assert!(x2 < x3, "expected n2 ({x2}) left of n3 ({x3})");
    }

    #[test]
    fn duplicate_nodes_copies_params_and_internal_edges() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Dup Test");
        let mut loader = catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap();
        loader
            .params
            .insert("synthetic_rows".to_string(), json!(42));
        let n1 = graph.add_node(loader).unwrap();
        let n2 = graph
            .add_node(catalog.instantiate("StandardScaler", [280.0, 0.0]).unwrap())
            .unwrap();
        let n3 = graph
            .add_node(catalog.instantiate("Ridge", [560.0, 0.0]).unwrap())
            .unwrap();
        graph.connect(n1, "data", n2, "data").unwrap();
        graph.connect(n2, "data", n3, "data").unwrap();

        let created = graph.duplicate_nodes(&[n1, n2], [32.0, 40.0]);
        assert_eq!(created.len(), 2);
        assert_eq!(graph.nodes.len(), 5);
        // Only the internal edge (n1->n2) should be duplicated, not n2->n3.
        assert_eq!(graph.edges.len(), 3);
        let dup_loader = graph.node(created[0]).unwrap();
        assert_eq!(dup_loader.params.get("synthetic_rows"), Some(&json!(42)));
        assert!((dup_loader.position[0] - 32.0).abs() < 1e-4);
        assert!((dup_loader.position[1] - 40.0).abs() < 1e-4);
    }

    #[test]
    fn subgraph_up_to_collects_ancestors_only() {
        let catalog = NodeCatalog::builtin();
        let mut graph = CanvasGraph::new("Subgraph Test");
        let n1 = graph
            .add_node(catalog.instantiate("CsvParquetLoader", [0.0, 0.0]).unwrap())
            .unwrap();
        let n2 = graph
            .add_node(catalog.instantiate("StandardScaler", [280.0, 0.0]).unwrap())
            .unwrap();
        let n3 = graph
            .add_node(catalog.instantiate("Ridge", [560.0, 0.0]).unwrap())
            .unwrap();
        let unrelated = graph
            .add_node(catalog.instantiate("PCA", [280.0, 220.0]).unwrap())
            .unwrap();
        graph.connect(n1, "data", n2, "data").unwrap();
        graph.connect(n2, "data", n3, "data").unwrap();

        let sub = graph.subgraph_up_to(n2);
        assert_eq!(sub.nodes.len(), 2);
        assert!(sub.node(n1).is_some());
        assert!(sub.node(n2).is_some());
        assert!(sub.node(n3).is_none());
        assert!(sub.node(unrelated).is_none());
        assert_eq!(sub.edges.len(), 1);
    }
}
