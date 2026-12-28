//! Static pre-flight shape, parameter count, and RAM/VRAM budget estimator for canvas DAGs.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use okure_core::canvas::{CanvasGraph, NodeId, NodeSpec};
use okure_core::error::{OkureError, OkureResult};

const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

/// Memory budget thresholds checked by [`PreflightEstimator`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreflightBudgets {
    pub ram_budget_mb: f64,
    pub vram_budget_mb: f64,
}

impl Default for PreflightBudgets {
    fn default() -> Self {
        Self {
            ram_budget_mb: 8_192.0,
            vram_budget_mb: 6_144.0,
        }
    }
}

/// Severity level for a [`PreflightWarning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningSeverity {
    Info,
    Warning,
    Critical,
}

/// Diagnostic warning emitted during pre-flight graph inspection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightWarning {
    pub node_id: Option<NodeId>,
    pub severity: WarningSeverity,
    pub message: String,
}

/// Inferred shape, parameter counts, and memory footprint for a single node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeShapeInfo {
    pub node_id: NodeId,
    pub kind: String,
    pub title: String,
    pub inferred_shape: String,
    pub total_params: u64,
    pub trainable_params: u64,
    pub estimated_ram_mb: f64,
    pub estimated_vram_mb: f64,
}

/// Aggregated pre-flight analysis for an entire [`CanvasGraph`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreflightReport {
    pub topological_order: Vec<NodeId>,
    pub nodes: Vec<NodeShapeInfo>,
    pub total_params: u64,
    pub trainable_params: u64,
    pub peak_ram_mb: f64,
    pub peak_vram_mb: f64,
    pub warnings: Vec<PreflightWarning>,
}

/// Pure-Rust static estimator computing shapes, parameter counts, and peak RAM/VRAM before execution.
#[derive(Debug, Clone, Default)]
pub struct PreflightEstimator {
    pub budgets: PreflightBudgets,
}

#[derive(Debug, Clone)]
enum InferredPortMeta {
    Dataset {
        rows: usize,
        features: usize,
        has_target: bool,
    },
    Llm {
        vocab_size: usize,
        d_model: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        ffn_hidden_dim: usize,
        max_seq_len: usize,
        bytes_per_param: f64,
        base_params: u64,
        lora_params: u64,
        uses_gpu: bool,
    },
    Tokens {
        seq_len: usize,
        batch_size: usize,
    },
    RlEnv {
        obs_dim: usize,
        act_dim: usize,
        is_discrete: bool,
    },
    RlAgent {
        algorithm: String,
        buffer_bytes: f64,
        uses_gpu: bool,
    },
    ClassicalModel {
        kind: String,
    },
}

impl PreflightEstimator {
    /// Creates an estimator with explicit RAM and VRAM budgets.
    pub fn new(budgets: PreflightBudgets) -> Self {
        Self { budgets }
    }

    /// Runs deterministic topological shape propagation and memory estimation over `graph`.
    pub fn estimate(&self, graph: &CanvasGraph) -> OkureResult<PreflightReport> {
        let topo = graph.topological_sort()?;
        let mut port_meta: HashMap<(NodeId, String), InferredPortMeta> = HashMap::new();
        let mut nodes_info = Vec::with_capacity(topo.len());
        let mut warnings = Vec::new();

        let mut total_params = 0u64;
        let mut trainable_params = 0u64;
        let mut peak_ram_mb = 0.0f64;
        let mut peak_vram_mb = 0.0f64;
        let mut active_ram_mb = 0.0f64;
        let mut active_vram_mb = 0.0f64;

        for &node_id in &topo {
            let node = graph.node(node_id).ok_or_else(|| {
                OkureError::CanvasValidation(format!("Node `{node_id}` missing during preflight"))
            })?;

            // Validate required inputs are connected.
            let incoming = graph.incoming_edges(node_id);
            for input in &node.inputs {
                if input.required && !incoming.iter().any(|e| e.to_port == input.id) {
                    warnings.push(PreflightWarning {
                        node_id: Some(node_id),
                        severity: WarningSeverity::Warning,
                        message: format!(
                            "Node `{}` ({}) is missing required input port `{}`",
                            node.title, node.kind, input.id
                        ),
                    });
                }
            }

            let lookup_input = |port_id: &str| -> Option<&InferredPortMeta> {
                incoming
                    .iter()
                    .find(|e| e.to_port == port_id)
                    .and_then(|e| port_meta.get(&(e.from_node, e.from_port.clone())))
            };

            let (shape_str, node_total_params, node_trainable_params, node_ram_mb, node_vram_mb) =
                match node.kind.as_str() {
                    "CsvParquetLoader" => {
                        let (rows, features) = infer_tabular_source_dims(node);
                        let ram_mb = ((rows * (features + 1) * 8) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target: true,
                            },
                        );
                        (format!("Dataset[{rows} x {features}]"), 0, 0, ram_mb, 0.0)
                    }
                    "ColumnSelect" => {
                        let (rows, in_features, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (200, 4, true),
                        };
                        let explicit_feats = param_str_list(node, "feature_columns");
                        let drop_cols = param_str_list(node, "drop_columns");
                        let out_features = if !explicit_feats.is_empty() {
                            explicit_feats.len()
                        } else {
                            in_features.saturating_sub(drop_cols.len()).max(1)
                        };
                        let ram_mb = ((rows * (out_features + 1) * 8) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows,
                                features: out_features,
                                has_target,
                            },
                        );
                        (
                            format!("[{rows} x {in_features}] -> [{rows} x {out_features}]"),
                            0,
                            0,
                            ram_mb,
                            0.0,
                        )
                    }
                    "TrainTestSplit" => {
                        let (rows, features, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (200, 4, true),
                        };
                        let test_size = param_f64(node, "test_size", 0.2).clamp(0.05, 0.95);
                        let n_test = ((rows as f64) * test_size).round().max(1.0) as usize;
                        let n_test = n_test.min(rows.saturating_sub(1).max(1));
                        let n_train = rows.saturating_sub(n_test).max(1);
                        let ram_mb = ((rows * (features + 1) * 8) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "train".to_string()),
                            InferredPortMeta::Dataset {
                                rows: n_train,
                                features,
                                has_target,
                            },
                        );
                        port_meta.insert(
                            (node_id, "test".to_string()),
                            InferredPortMeta::Dataset {
                                rows: n_test,
                                features,
                                has_target,
                            },
                        );
                        (
                            format!("train[{n_train} x {features}], test[{n_test} x {features}]"),
                            0,
                            0,
                            ram_mb,
                            0.0,
                        )
                    }
                    "StandardScaler"
                    | "MinMaxScaler"
                    | "MaxAbsScaler"
                    | "RobustScaler"
                    | "Normalizer"
                    | "Binarizer"
                    | "PowerTransformer"
                    | "QuantileTransformer"
                    | "SimpleImputer"
                    | "KNNImputer"
                    | "VarianceThreshold" => {
                        let (train_rows, features, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (160, 4, true),
                        };
                        let test_input = lookup_input("test").cloned();
                        let params = (features as u64) * 2;
                        let ram_mb =
                            ((train_rows * features * 8 + features * 16) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows: train_rows,
                                features,
                                has_target,
                            },
                        );
                        if let Some(InferredPortMeta::Dataset {
                            rows: test_rows,
                            features: test_f,
                            has_target: test_t,
                        }) = test_input
                        {
                            port_meta.insert(
                                (node_id, "test".to_string()),
                                InferredPortMeta::Dataset {
                                    rows: test_rows,
                                    features: test_f,
                                    has_target: test_t,
                                },
                            );
                        }
                        (
                            format!("{}[{train_rows} x {features}]", node.kind),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "KBinsDiscretizer" | "PolynomialFeatures" | "RBFSampler" | "SelectKBest"
                    | "SelectPercentile" => {
                        let (train_rows, features, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (160, 4, true),
                        };
                        let out_features = match node.kind.as_str() {
                            "KBinsDiscretizer" => {
                                if param_str(node, "encode", "ordinal")
                                    .eq_ignore_ascii_case("onehot-dense")
                                {
                                    features.saturating_mul(param_usize(node, "n_bins", 5).max(2))
                                } else {
                                    features
                                }
                            }
                            "PolynomialFeatures" => {
                                let d = param_usize(node, "degree", 2).clamp(1, 5);
                                let approx = (features + d).saturating_mul(features).max(1) / 2;
                                approx.max(features)
                            }
                            "RBFSampler" => param_usize(node, "n_components", 16).max(2),
                            "SelectKBest" => param_usize(node, "k", 2).clamp(1, features.max(1)),
                            "SelectPercentile" => {
                                let pct = param_f64(node, "percentile", 50.0).clamp(1.0, 100.0);
                                (((features as f64) * pct / 100.0).round() as usize)
                                    .clamp(1, features.max(1))
                            }
                            _ => features,
                        };
                        let test_input = lookup_input("test").cloned();
                        let params = (features.saturating_mul(out_features)) as u64;
                        let ram_mb = (((train_rows * out_features + features * out_features) * 8)
                            as f64)
                            / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows: train_rows,
                                features: out_features,
                                has_target,
                            },
                        );
                        if let Some(InferredPortMeta::Dataset {
                            rows: test_rows,
                            has_target: test_t,
                            ..
                        }) = test_input
                        {
                            port_meta.insert(
                                (node_id, "test".to_string()),
                                InferredPortMeta::Dataset {
                                    rows: test_rows,
                                    features: out_features,
                                    has_target: test_t,
                                },
                            );
                        }
                        (
                            format!(
                                "[{train_rows} x {features}] -> [{train_rows} x {out_features}]"
                            ),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "PCA" | "TruncatedSVD" | "KernelPCA" | "NMF" | "TSNE" | "MDS" => {
                        let (train_rows, features, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (160, 4, true),
                        };
                        let requested = param_usize(node, "n_components", 2).max(1);
                        let is_pairwise =
                            matches!(node.kind.as_str(), "KernelPCA" | "TSNE" | "MDS");
                        if !is_pairwise && requested > features {
                            warnings.push(PreflightWarning {
                                node_id: Some(node_id),
                                severity: WarningSeverity::Warning,
                                message: format!(
                                    "{} n_components ({requested}) exceeds input features ({features}); will clamp to {features}",
                                    node.kind
                                ),
                            });
                        }
                        let k = if is_pairwise {
                            requested.min(train_rows.max(1))
                        } else {
                            requested.min(features.max(1))
                        };
                        let test_input = lookup_input("test").cloned();
                        let params = ((k * features) + features) as u64;
                        let extra = if is_pairwise {
                            train_rows * train_rows
                        } else {
                            features * features
                        };
                        let ram_mb = (((train_rows * k + extra) * 8) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows: train_rows,
                                features: k,
                                has_target,
                            },
                        );
                        if let Some(InferredPortMeta::Dataset {
                            rows: test_rows,
                            features: test_f,
                            has_target: test_t,
                        }) = test_input
                        {
                            let out_test_f = if matches!(node.kind.as_str(), "TSNE" | "MDS") {
                                test_f
                            } else {
                                k
                            };
                            port_meta.insert(
                                (node_id, "test".to_string()),
                                InferredPortMeta::Dataset {
                                    rows: test_rows,
                                    features: out_test_f,
                                    has_target: test_t,
                                },
                            );
                        }
                        (
                            format!("[{train_rows} x {features}] -> [{train_rows} x {k}]"),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "LinearRegression"
                    | "Ridge"
                    | "RidgeClassifier"
                    | "Lasso"
                    | "ElasticNet"
                    | "LogisticRegression"
                    | "SGDModel"
                    | "HuberRegressor"
                    | "PoissonRegressor"
                    | "LinearDiscriminantAnalysis"
                    | "LinearSVC"
                    | "LinearSVR" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let params = (features + 1) as u64;
                        let gram_bytes = (features * features + rows * features) * 8;
                        let ram_mb = (gram_bytes as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("{}({features} features)", node.kind),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "QuadraticDiscriminantAnalysis"
                    | "SVC"
                    | "SVR"
                    | "KernelRidge"
                    | "KNeighbors"
                    | "GaussianNB"
                    | "BernoulliNB"
                    | "MultinomialNB"
                    | "GaussianProcess" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let is_kernel = matches!(
                            node.kind.as_str(),
                            "SVC" | "SVR" | "KernelRidge" | "GaussianProcess"
                        );
                        let params = if is_kernel {
                            (rows * features.max(1)) as u64
                        } else {
                            (features * features.max(1) + features) as u64
                        };
                        let ram_bytes = if is_kernel {
                            (rows * rows + rows * features) * 8
                        } else {
                            (rows * features + features * features) * 8
                        };
                        let ram_mb = (ram_bytes as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("{}({rows}x{features})", node.kind),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "DecisionTree" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let max_depth = param_usize(node, "max_depth", 6).clamp(1, 16);
                        let params = (1u64 << max_depth.min(12)).min((rows as u64) * 2);
                        let ram_mb =
                            ((params as f64) * 24.0 + (rows * features * 8) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("DecisionTree(depth={max_depth}, features={features})"),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "RandomForest" | "ExtraTrees" | "GradientBoosting" | "AdaBoost" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let n_estimators = param_usize(node, "n_estimators", 32).max(1);
                        let max_depth = param_usize(node, "max_depth", 8).clamp(1, 16);
                        let nodes_per_tree = (1u64 << max_depth.min(12)).min((rows as u64) * 2);
                        let params = (n_estimators as u64).saturating_mul(nodes_per_tree);
                        let ram_mb =
                            ((params as f64) * 24.0 + (rows * features * 8) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("{}(trees={n_estimators}, features={features})", node.kind),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "MLP" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let hidden_raw = param_usize_list(node, "hidden_layer_sizes");
                        let hidden = if hidden_raw.is_empty() {
                            vec![32, 16]
                        } else {
                            hidden_raw
                        };
                        let params = compute_mlp_params(features, &hidden, 1);
                        let ram_mb = (((params as f64) * 16.0) + (rows * features * 8) as f64)
                            / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("MLP({features} -> {hidden:?})"),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "KMeans"
                    | "MiniBatchKMeans"
                    | "GaussianMixture"
                    | "DBSCAN"
                    | "AgglomerativeClustering"
                    | "IsolationForest"
                    | "LocalOutlierFactor"
                    | "OneClassSVM" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let k = param_usize(node, "n_clusters", 3).max(1);
                        let params = match node.kind.as_str() {
                            "IsolationForest" => {
                                (param_usize(node, "n_estimators", 50) * 64) as u64
                            }
                            "GaussianMixture" => (k * features * features + k * features) as u64,
                            _ => (k * features) as u64,
                        };
                        let ram_bytes = match node.kind.as_str() {
                            "AgglomerativeClustering"
                            | "DBSCAN"
                            | "LocalOutlierFactor"
                            | "OneClassSVM" => rows * rows.min(1024) * 8 + rows * features * 8,
                            _ => (rows * features + k * features) * 8,
                        };
                        let ram_mb = (ram_bytes as f64) / BYTES_PER_MIB;
                        let test_input = lookup_input("test").cloned();
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target: true,
                            },
                        );
                        if let Some(InferredPortMeta::Dataset {
                            rows: tr,
                            features: tf,
                            ..
                        }) = test_input
                        {
                            port_meta.insert(
                                (node_id, "test".to_string()),
                                InferredPortMeta::Dataset {
                                    rows: tr,
                                    features: tf,
                                    has_target: true,
                                },
                            );
                        }
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("{}[{rows} x {features}]", node.kind),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "HistGradientBoosting" => {
                        let (rows, features) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (160, 4),
                        };
                        let max_iter = param_usize(node, "max_iter", 50).max(1);
                        let max_leaf_nodes = param_usize(node, "max_leaf_nodes", 31).max(2);
                        let params = (max_iter as u64).saturating_mul((max_leaf_nodes * 2) as u64);
                        let binned_bytes = rows * features + max_iter * max_leaf_nodes * 32;
                        let ram_mb = (binned_bytes as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!(
                                "HistGB(iters={max_iter}, leaves={max_leaf_nodes}, features={features})"
                            ),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "MetricsEval" => {
                        let eval_rows = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, .. }) => *rows,
                            _ => 40,
                        };
                        let model_name = match lookup_input("model") {
                            Some(InferredPortMeta::ClassicalModel { kind, .. }) => kind.clone(),
                            _ => "Model".to_string(),
                        };
                        (
                            format!("Eval({model_name} on {eval_rows} rows)"),
                            0,
                            0,
                            ((eval_rows * 16) as f64) / BYTES_PER_MIB,
                            0.0,
                        )
                    }
                    "SaveDit" | "SaveAdapterNode" => {
                        let out = param_str(node, "output_path", "model.dit");
                        (format!("Write({out})"), 0, 0, 0.25, 0.0)
                    }
                    "PretrainedModelLoader" => {
                        let vocab_size = param_usize(node, "vocab_size", 256).max(8);
                        let d_model = param_usize(node, "d_model", 64).max(8);
                        let num_layers = param_usize(node, "num_layers", 2).max(1);
                        let num_heads = param_usize(node, "num_heads", 4).max(1);
                        let num_kv_heads = param_usize(node, "num_kv_heads", num_heads)
                            .max(1)
                            .min(num_heads);
                        let ffn_hidden_dim =
                            param_usize(node, "ffn_hidden_dim", d_model * 2).max(8);
                        let max_seq_len = param_usize(node, "max_seq_len", 64).max(8);
                        let uses_gpu = device_uses_gpu(param_str(node, "device", "cpu"));

                        let base_params = compute_causal_lm_params(
                            vocab_size,
                            d_model,
                            num_layers,
                            num_heads,
                            num_kv_heads,
                            ffn_hidden_dim,
                        );
                        let bytes_per_param = 4.0;
                        let mem_mb = ((base_params as f64) * bytes_per_param) / BYTES_PER_MIB;
                        let (ram_mb, vram_mb) = if uses_gpu {
                            (mem_mb * 0.25, mem_mb)
                        } else {
                            (mem_mb, 0.0)
                        };

                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::Llm {
                                vocab_size,
                                d_model,
                                num_layers,
                                num_heads,
                                num_kv_heads,
                                ffn_hidden_dim,
                                max_seq_len,
                                bytes_per_param,
                                base_params,
                                lora_params: 0,
                                uses_gpu,
                            },
                        );
                        (
                            format!(
                                "CausalLM(L={num_layers}, d={d_model}, H={num_heads}/{num_kv_heads}, V={vocab_size})"
                            ),
                            base_params,
                            base_params,
                            ram_mb,
                            vram_mb,
                        )
                    }
                    "QuantizeNode" => {
                        let qname = param_str(node, "quant_type", "NF4").to_ascii_uppercase();
                        let bpp = quant_bytes_per_param(&qname);
                        match lookup_input("model").cloned() {
                            Some(InferredPortMeta::Llm {
                                vocab_size,
                                d_model,
                                num_layers,
                                num_heads,
                                num_kv_heads,
                                ffn_hidden_dim,
                                max_seq_len,
                                base_params,
                                lora_params,
                                uses_gpu,
                                ..
                            }) => {
                                let mem_mb = ((base_params as f64) * bpp) / BYTES_PER_MIB;
                                let (ram_mb, vram_mb) = if uses_gpu {
                                    (mem_mb * 0.2, mem_mb)
                                } else {
                                    (mem_mb, 0.0)
                                };
                                port_meta.insert(
                                    (node_id, "model".to_string()),
                                    InferredPortMeta::Llm {
                                        vocab_size,
                                        d_model,
                                        num_layers,
                                        num_heads,
                                        num_kv_heads,
                                        ffn_hidden_dim,
                                        max_seq_len,
                                        bytes_per_param: bpp,
                                        base_params,
                                        lora_params,
                                        uses_gpu,
                                    },
                                );
                                (
                                    format!("Quantized({qname}, {bpp:.3} B/param)"),
                                    0,
                                    0,
                                    ram_mb,
                                    vram_mb,
                                )
                            }
                            _ => (format!("Quantized({qname})"), 0, 0, 0.5, 0.0),
                        }
                    }
                    "TokenDatasetNode" => {
                        let seq_len = param_usize(node, "seq_len", 16).max(2);
                        let batch_size = param_usize(node, "batch_size", 2).max(1);
                        let vocab_size = param_usize(node, "vocab_size", 256).max(8);
                        let ram_mb = ((batch_size * seq_len * 16) as f64) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "tokens".to_string()),
                            InferredPortMeta::Tokens {
                                seq_len,
                                batch_size,
                            },
                        );
                        (
                            format!("TokenBatch[B={batch_size}, S={seq_len}, V={vocab_size}]"),
                            0,
                            0,
                            ram_mb,
                            0.0,
                        )
                    }
                    "AttachLoRANode" => {
                        let rank = param_usize(node, "rank", 8).max(1);
                        let targets = param_str_list(node, "target_modules");
                        let targets = if targets.is_empty() {
                            vec![
                                "q_proj".to_string(),
                                "k_proj".to_string(),
                                "v_proj".to_string(),
                                "o_proj".to_string(),
                            ]
                        } else {
                            targets
                        };
                        match lookup_input("model").cloned() {
                            Some(InferredPortMeta::Llm {
                                vocab_size,
                                d_model,
                                num_layers,
                                num_heads,
                                num_kv_heads,
                                ffn_hidden_dim,
                                max_seq_len,
                                bytes_per_param,
                                base_params,
                                uses_gpu,
                                ..
                            }) => {
                                let head_dim = (d_model / num_heads.max(1)).max(2);
                                let q_dim = num_heads * head_dim;
                                let kv_dim = num_kv_heads * head_dim;
                                let lora_params = compute_lora_params(
                                    num_layers,
                                    d_model,
                                    q_dim,
                                    kv_dim,
                                    ffn_hidden_dim,
                                    rank,
                                    &targets,
                                );
                                let adapter_mb = ((lora_params as f64) * 4.0) / BYTES_PER_MIB;
                                let (ram_mb, vram_mb) = if uses_gpu {
                                    (adapter_mb * 0.2, adapter_mb)
                                } else {
                                    (adapter_mb, 0.0)
                                };
                                port_meta.insert(
                                    (node_id, "model".to_string()),
                                    InferredPortMeta::Llm {
                                        vocab_size,
                                        d_model,
                                        num_layers,
                                        num_heads,
                                        num_kv_heads,
                                        ffn_hidden_dim,
                                        max_seq_len,
                                        bytes_per_param,
                                        base_params,
                                        lora_params,
                                        uses_gpu,
                                    },
                                );
                                // Base weights are now frozen; only LoRA parameters are trainable.
                                trainable_params = lora_params;
                                (
                                    format!(
                                        "LoRA(rank={rank}, targets={}, trainable={lora_params})",
                                        targets.len()
                                    ),
                                    lora_params,
                                    lora_params,
                                    ram_mb,
                                    vram_mb,
                                )
                            }
                            _ => (format!("LoRA(rank={rank})"), 0, 0, 0.5, 0.0),
                        }
                    }
                    "TrainLoRANode" => {
                        let optimizer = param_str(node, "optimizer", "AdamW8bit");
                        let checkpoint = param_bool(node, "checkpoint", true);
                        let (batch_size, seq_len) = match lookup_input("tokens") {
                            Some(InferredPortMeta::Tokens {
                                seq_len,
                                batch_size,
                                ..
                            }) => (*batch_size, *seq_len),
                            _ => (2, 16),
                        };
                        match lookup_input("model").cloned() {
                            Some(InferredPortMeta::Llm {
                                vocab_size,
                                d_model,
                                num_layers,
                                num_heads,
                                num_kv_heads,
                                ffn_hidden_dim,
                                max_seq_len,
                                bytes_per_param,
                                base_params,
                                lora_params,
                                uses_gpu,
                            }) => {
                                if lora_params == 0 {
                                    warnings.push(PreflightWarning {
                                        node_id: Some(node_id),
                                        severity: WarningSeverity::Warning,
                                        message: "TrainLoRANode has no upstream AttachLoRANode; trainable LoRA params are 0".to_string(),
                                    });
                                }
                                let opt_bytes_per_param =
                                    match optimizer.to_ascii_lowercase().as_str() {
                                        "adamw8bit" => 2.0,
                                        "muon" => 4.0,
                                        _ => 8.0,
                                    };
                                let grad_and_opt_bytes =
                                    (lora_params as f64) * (4.0 + opt_bytes_per_param);
                                let layer_factor = if checkpoint { 1.5 } else { num_layers as f64 };
                                let act_bytes =
                                    (batch_size * seq_len * d_model) as f64 * 16.0 * layer_factor;
                                let extra_mb = (grad_and_opt_bytes + act_bytes) / BYTES_PER_MIB;
                                let (ram_mb, vram_mb) = if uses_gpu {
                                    (extra_mb * 0.25, extra_mb)
                                } else {
                                    (extra_mb, 0.0)
                                };
                                port_meta.insert(
                                    (node_id, "model".to_string()),
                                    InferredPortMeta::Llm {
                                        vocab_size,
                                        d_model,
                                        num_layers,
                                        num_heads,
                                        num_kv_heads,
                                        ffn_hidden_dim,
                                        max_seq_len,
                                        bytes_per_param,
                                        base_params,
                                        lora_params,
                                        uses_gpu,
                                    },
                                );
                                (
                                    format!(
                                        "QLoRA Train({optimizer}, B={batch_size}, S={seq_len}, ckpt={checkpoint})"
                                    ),
                                    0,
                                    0,
                                    ram_mb,
                                    vram_mb,
                                )
                            }
                            _ => (format!("QLoRA Train({optimizer})"), 0, 0, 1.0, 0.0),
                        }
                    }
                    "PromptEvalNode" => {
                        let max_new = param_usize(node, "max_new_tokens", 12);
                        let kv_mb = match lookup_input("model") {
                            Some(InferredPortMeta::Llm {
                                d_model,
                                num_layers,
                                max_seq_len,
                                ..
                            }) => {
                                ((2 * num_layers * max_seq_len * d_model * 4) as f64)
                                    / BYTES_PER_MIB
                            }
                            _ => 0.25,
                        };
                        (
                            format!("Generate(max_new_tokens={max_new})"),
                            0,
                            0,
                            kv_mb,
                            0.0,
                        )
                    }
                    "RlEnvNode" => {
                        let env_kind = param_str(node, "env_kind", "CartPole").to_string();
                        let (obs_dim, act_dim, is_discrete) =
                            match env_kind.to_ascii_lowercase().as_str() {
                                "pendulum" => (3, 1, false),
                                "gridworld" => {
                                    let rows = param_usize(node, "grid_rows", 5).max(2);
                                    let cols = param_usize(node, "grid_cols", 5).max(2);
                                    (rows * cols, 4, true)
                                }
                                _ => (4, 2, true),
                            };
                        port_meta.insert(
                            (node_id, "env".to_string()),
                            InferredPortMeta::RlEnv {
                                obs_dim,
                                act_dim,
                                is_discrete,
                            },
                        );
                        (
                            format!(
                                "{env_kind}(obs={obs_dim}, act={act_dim}, discrete={is_discrete})"
                            ),
                            0,
                            0,
                            0.1,
                            0.0,
                        )
                    }
                    "RlAgentNode" => {
                        let algorithm = param_str(node, "algorithm", "PPO").to_ascii_uppercase();
                        let (obs_dim, act_dim, is_discrete) = match lookup_input("env") {
                            Some(InferredPortMeta::RlEnv {
                                obs_dim,
                                act_dim,
                                is_discrete,
                                ..
                            }) => (*obs_dim, *act_dim, *is_discrete),
                            _ => (4, 2, true),
                        };
                        if matches!(algorithm.as_str(), "DQN" | "DOUBLEDQN" | "DUELINGDQN")
                            && !is_discrete
                        {
                            warnings.push(PreflightWarning {
                                node_id: Some(node_id),
                                severity: WarningSeverity::Warning,
                                message: format!(
                                    "{algorithm} requires a discrete action environment (CartPole or GridWorld)"
                                ),
                            });
                        }
                        if matches!(algorithm.as_str(), "SAC" | "TD3") && is_discrete {
                            warnings.push(PreflightWarning {
                                node_id: Some(node_id),
                                severity: WarningSeverity::Warning,
                                message: format!(
                                    "{algorithm} requires a continuous action environment (Pendulum)"
                                ),
                            });
                        }
                        let hidden = param_usize_list(node, "hidden_sizes");
                        let hidden = if hidden.is_empty() {
                            vec![64, 64]
                        } else {
                            hidden
                        };
                        let mlp_params = compute_mlp_params(obs_dim, &hidden, act_dim);
                        let total_agent_params = match algorithm.as_str() {
                            "PPO" | "A2C" => mlp_params + compute_mlp_params(obs_dim, &hidden, 1),
                            "DQN" | "DOUBLEDQN" | "DUELINGDQN" => mlp_params * 2,
                            "SAC" | "TD3" => {
                                mlp_params + 4 * compute_mlp_params(obs_dim + act_dim, &hidden, 1)
                            }
                            _ => mlp_params,
                        };
                        let buffer_bytes = match algorithm.as_str() {
                            "PPO" | "A2C" | "REINFORCE" => {
                                (param_usize(node, "n_steps", 64) * (obs_dim + act_dim + 4) * 4)
                                    as f64
                            }
                            _ => (10_000 * (obs_dim * 2 + act_dim + 2) * 4) as f64,
                        };
                        let uses_gpu = device_uses_gpu(param_str(node, "device", "cpu"));
                        let total_mb =
                            (((total_agent_params as f64) * 12.0) + buffer_bytes) / BYTES_PER_MIB;
                        let (ram_mb, vram_mb) = if uses_gpu {
                            (buffer_bytes / BYTES_PER_MIB, total_mb)
                        } else {
                            (total_mb, 0.0)
                        };
                        port_meta.insert(
                            (node_id, "agent".to_string()),
                            InferredPortMeta::RlAgent {
                                algorithm: algorithm.clone(),
                                buffer_bytes,
                                uses_gpu,
                            },
                        );
                        (
                            format!("{algorithm}(obs={obs_dim} -> {hidden:?} -> act={act_dim})"),
                            total_agent_params,
                            total_agent_params,
                            ram_mb,
                            vram_mb,
                        )
                    }
                    "RlTabularAgentNode" => {
                        let algorithm = param_str(node, "algorithm", "QLearning").to_string();
                        let (obs_dim, act_dim, is_discrete) = match lookup_input("env") {
                            Some(InferredPortMeta::RlEnv {
                                obs_dim,
                                act_dim,
                                is_discrete,
                                ..
                            }) => (*obs_dim, *act_dim, *is_discrete),
                            _ => (25, 4, true),
                        };
                        if !is_discrete {
                            warnings.push(PreflightWarning {
                                node_id: Some(node_id),
                                severity: WarningSeverity::Warning,
                                message: format!(
                                    "{algorithm} tabular agent requires a discrete GridWorld environment"
                                ),
                            });
                        }
                        let params = (obs_dim * act_dim) as u64;
                        let ram_mb = ((params as f64) * 8.0) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "agent".to_string()),
                            InferredPortMeta::RlAgent {
                                algorithm: algorithm.clone(),
                                buffer_bytes: (params * 8) as f64,
                                uses_gpu: false,
                            },
                        );
                        (
                            format!("{algorithm}(states={obs_dim}, actions={act_dim})"),
                            params,
                            params,
                            ram_mb,
                            0.0,
                        )
                    }
                    "RlTrainEvalNode" => {
                        let timesteps = param_usize(node, "total_timesteps", 512);
                        let (algo, ram_mb, vram_mb) = match lookup_input("agent") {
                            Some(InferredPortMeta::RlAgent {
                                algorithm,
                                buffer_bytes,
                                uses_gpu,
                                ..
                            }) => {
                                let mb = (*buffer_bytes) / BYTES_PER_MIB;
                                if *uses_gpu {
                                    (algorithm.clone(), mb, mb * 0.5)
                                } else {
                                    (algorithm.clone(), mb, 0.0)
                                }
                            }
                            _ => ("RL".to_string(), 0.5, 0.0),
                        };
                        (
                            format!("TrainEval({algo}, steps={timesteps})"),
                            0,
                            0,
                            ram_mb,
                            vram_mb,
                        )
                    }
                    "KFoldSplit"
                    | "StratifiedKFoldSplit"
                    | "GroupKFoldSplit"
                    | "TimeSeriesSplitNode" => {
                        let (rows, feats, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (200, 4, true),
                        };
                        let n_splits = param_usize(node, "n_splits", 5).max(2);
                        let test_rows = (rows / n_splits).max(1);
                        let train_rows = rows.saturating_sub(test_rows).max(1);
                        port_meta.insert(
                            (node_id, "train".to_string()),
                            InferredPortMeta::Dataset {
                                rows: train_rows,
                                features: feats,
                                has_target,
                            },
                        );
                        port_meta.insert(
                            (node_id, "test".to_string()),
                            InferredPortMeta::Dataset {
                                rows: test_rows,
                                features: feats,
                                has_target,
                            },
                        );
                        let ram_mb = ((rows * feats * 8) as f64) / BYTES_PER_MIB;
                        (
                            format!("CV({n_splits} folds: {train_rows}/{test_rows} x {feats})"),
                            0,
                            0,
                            ram_mb.max(0.1),
                            0.0,
                        )
                    }
                    "ExportOnnxNode" | "ExportTinyMlCNode" | "ExportEdgeRustNode" => {
                        let out_path = param_str(node, "output_path", "artifacts/model");
                        (format!("Export -> {out_path}"), 0, 0, 0.2, 0.0)
                    }
                    "KernelCenterer"
                    | "SplineTransformer"
                    | "MissingIndicator"
                    | "OneHotEncoder"
                    | "OrdinalEncoder"
                    | "LabelEncoder"
                    | "LabelBinarizer"
                    | "MultiLabelBinarizer"
                    | "TargetEncoder"
                    | "CountVectorizer"
                    | "TfidfTransformer"
                    | "TfidfVectorizer"
                    | "HashingVectorizer"
                    | "DictVectorizer"
                    | "FeatureHasher"
                    | "CCA" => {
                        let (rows, feats, has_target) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset {
                                rows,
                                features,
                                has_target,
                            }) => (*rows, *features, *has_target),
                            _ => (200, 4, true),
                        };
                        let out_feats = match node.kind.as_str() {
                            "HashingVectorizer" | "FeatureHasher" => {
                                param_usize(node, "n_features", 32).max(2)
                            }
                            "CountVectorizer" | "TfidfVectorizer" => {
                                param_usize(node, "max_features", 32).max(2)
                            }
                            "CCA" => param_usize(node, "n_components", 1).min(feats).max(1),
                            "SplineTransformer" => {
                                let knots = param_usize(node, "n_knots", 5);
                                let deg = param_usize(node, "degree", 3);
                                feats * (knots + deg - 1)
                            }
                            _ => feats,
                        };
                        let test_meta = match lookup_input("test") {
                            Some(InferredPortMeta::Dataset {
                                rows: tr,
                                has_target: tht,
                                ..
                            }) => Some((*tr, *tht)),
                            _ => None,
                        };
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows,
                                features: out_feats,
                                has_target,
                            },
                        );
                        if let Some((tr, tht)) = test_meta {
                            port_meta.insert(
                                (node_id, "test".to_string()),
                                InferredPortMeta::Dataset {
                                    rows: tr,
                                    features: out_feats,
                                    has_target: tht,
                                },
                            );
                        }
                        let ram_mb = ((rows * out_feats * 8) as f64) / BYTES_PER_MIB;
                        (
                            format!("Dataset[{rows} x {out_feats}]"),
                            out_feats as u64,
                            out_feats as u64,
                            ram_mb.max(0.2),
                            0.0,
                        )
                    }
                    "RidgeCV"
                    | "QuantileRegressor"
                    | "GammaRegressor"
                    | "TweedieRegressor"
                    | "RadiusNeighbors"
                    | "ComplementNB"
                    | "PLSRegression"
                    | "ResoHDClassifier"
                    | "ResoHDRegressor"
                    | "EntroSketchClassifier" => {
                        let (rows, feats) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (200, 4),
                        };
                        let params = match node.kind.as_str() {
                            "ResoHDClassifier" | "ResoHDRegressor" => {
                                let stages = param_usize(node, "n_stages", 4) as u64;
                                let dim = param_usize(node, "stage_dim", 256) as u64;
                                stages * dim
                            }
                            "EntroSketchClassifier" => {
                                1u64 << param_usize(node, "sketch_bits", 12).min(18)
                            }
                            _ => (feats + 1) as u64,
                        };
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        let uses_gpu = device_uses_gpu(param_str(node, "device", "cpu"));
                        let mem_mb =
                            (((rows * feats * 8) as f64) + (params as f64) * 8.0) / BYTES_PER_MIB;
                        (
                            format!("{}(in={feats})", node.kind),
                            params,
                            params,
                            mem_mb.max(0.3),
                            if uses_gpu { mem_mb.max(0.5) } else { 0.0 },
                        )
                    }
                    "OPTICS" | "SpectralClustering" | "EntroSketchAnomalyDetector" => {
                        let (rows, feats) = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { rows, features, .. }) => {
                                (*rows, *features)
                            }
                            _ => (200, 4),
                        };
                        port_meta.insert(
                            (node_id, "data".to_string()),
                            InferredPortMeta::Dataset {
                                rows,
                                features: feats,
                                has_target: true,
                            },
                        );
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        let ram_mb = ((rows * feats * 8) as f64) / BYTES_PER_MIB;
                        (
                            format!("{}[{rows} x {feats}]", node.kind),
                            feats as u64,
                            feats as u64,
                            ram_mb.max(0.4),
                            0.0,
                        )
                    }
                    "SequentialNN" | "ConvNetNode" | "RecurrentNetNode" => {
                        let feats = match lookup_input("data") {
                            Some(InferredPortMeta::Dataset { features, .. }) => *features,
                            _ => 4,
                        };
                        let params: u64 = match node.kind.as_str() {
                            "SequentialNN" => {
                                let hidden = param_usize_list(node, "hidden_dims");
                                let h = if hidden.is_empty() {
                                    vec![64, 32]
                                } else {
                                    hidden
                                };
                                compute_mlp_params(feats, &h, 2)
                            }
                            "ConvNetNode" => {
                                let ch = param_usize(node, "out_channels", 8) as u64;
                                let k = param_usize(node, "kernel_size", 3) as u64;
                                ch * k * k + ch * 3
                            }
                            _ => {
                                let h = param_usize(node, "hidden_size", 16) as u64;
                                let layers = param_usize(node, "num_layers", 1) as u64;
                                3 * layers * (h * (feats as u64 + h + 2))
                            }
                        };
                        let uses_gpu = device_uses_gpu(param_str(node, "device", "cpu"));
                        let mem_mb = ((params as f64) * 16.0) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "model".to_string()),
                            InferredPortMeta::ClassicalModel {
                                kind: node.kind.clone(),
                            },
                        );
                        (
                            format!("{}(params={params})", node.kind),
                            params,
                            params,
                            mem_mb.max(0.5),
                            if uses_gpu { mem_mb.max(1.0) } else { 0.0 },
                        )
                    }
                    "BpeTokenizerNode" => {
                        let seq_len = param_usize(node, "seq_len", 16);
                        let batch_size = param_usize(node, "batch_size", 2);
                        port_meta.insert(
                            (node_id, "tokens".to_string()),
                            InferredPortMeta::Tokens {
                                seq_len,
                                batch_size,
                            },
                        );
                        (
                            format!("Tokens[B={batch_size}, T={seq_len}]"),
                            0,
                            0,
                            0.4,
                            0.0,
                        )
                    }
                    "RlBanditNode" => {
                        let algo = param_str(node, "bandit_algorithm", "UCB1").to_string();
                        let arms = param_usize(node, "n_arms", 5) as u64;
                        port_meta.insert(
                            (node_id, "agent".to_string()),
                            InferredPortMeta::RlAgent {
                                algorithm: algo.clone(),
                                buffer_bytes: (arms * 32) as f64,
                                uses_gpu: false,
                            },
                        );
                        (format!("{algo}(arms={arms})"), arms, arms, 0.1, 0.0)
                    }
                    "SpatialPPONode" => {
                        let ch = param_usize(node, "base_channels", 8) as u64;
                        let grid = param_usize(node, "grid_size", 8) as u64;
                        let params = ch * ch * 48 + grid * grid;
                        let uses_gpu = device_uses_gpu(param_str(node, "device", "cpu"));
                        let mem_mb = ((params as f64) * 16.0) / BYTES_PER_MIB;
                        port_meta.insert(
                            (node_id, "agent".to_string()),
                            InferredPortMeta::RlAgent {
                                algorithm: "SpatialPPO".to_string(),
                                buffer_bytes: (params * 16) as f64,
                                uses_gpu,
                            },
                        );
                        (
                            format!("SpatialPPO(grid={grid}x{grid}, ch={ch})"),
                            params,
                            params,
                            mem_mb.max(1.0),
                            if uses_gpu { mem_mb.max(2.0) } else { 0.0 },
                        )
                    }
                    other => {
                        warnings.push(PreflightWarning {
                            node_id: Some(node_id),
                            severity: WarningSeverity::Info,
                            message: format!(
                                "Unknown node kind `{other}`; using fallback estimate"
                            ),
                        });
                        (format!("Custom({other})"), 0, 0, 0.5, 0.0)
                    }
                };

            total_params = total_params.saturating_add(node_total_params);
            if node.kind != "AttachLoRANode" {
                // AttachLoRANode explicitly replaces trainable_params with adapter params.
                if node.kind != "QuantizeNode" && node.kind != "TrainLoRANode" {
                    trainable_params = trainable_params.saturating_add(node_trainable_params);
                }
            }

            if node.kind == "QuantizeNode" {
                // Quantization replaces the full-precision base model footprint with compact weights.
                active_ram_mb = node_ram_mb;
                active_vram_mb = node_vram_mb;
            } else {
                active_ram_mb += node_ram_mb;
                active_vram_mb += node_vram_mb;
            }

            peak_ram_mb = peak_ram_mb.max(active_ram_mb);
            peak_vram_mb = peak_vram_mb.max(active_vram_mb);

            nodes_info.push(NodeShapeInfo {
                node_id,
                kind: node.kind.clone(),
                title: node.title.clone(),
                inferred_shape: shape_str,
                total_params: node_total_params,
                trainable_params: node_trainable_params,
                estimated_ram_mb: round2(node_ram_mb),
                estimated_vram_mb: round2(node_vram_mb),
            });
        }

        if peak_ram_mb > self.budgets.ram_budget_mb {
            warnings.push(PreflightWarning {
                node_id: None,
                severity: WarningSeverity::Critical,
                message: format!(
                    "Estimated Peak RAM ({:.2} MB) exceeds configured budget ({:.2} MB)",
                    peak_ram_mb, self.budgets.ram_budget_mb
                ),
            });
        }

        if peak_vram_mb > self.budgets.vram_budget_mb {
            warnings.push(PreflightWarning {
                node_id: None,
                severity: WarningSeverity::Critical,
                message: format!(
                    "Estimated Peak VRAM ({:.2} MB) exceeds configured budget ({:.2} MB)",
                    peak_vram_mb, self.budgets.vram_budget_mb
                ),
            });
        }

        Ok(PreflightReport {
            topological_order: topo,
            nodes: nodes_info,
            total_params,
            trainable_params,
            peak_ram_mb: round2(peak_ram_mb),
            peak_vram_mb: round2(peak_vram_mb),
            warnings,
        })
    }
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

fn device_uses_gpu(device: &str) -> bool {
    let d = device.trim().to_ascii_lowercase();
    d.starts_with("cuda") || d.starts_with("gpu") || d.starts_with("wgpu") || d.starts_with("tpu")
}

fn quant_bytes_per_param(quant_type: &str) -> f64 {
    match quant_type.trim().to_ascii_uppercase().as_str() {
        "NF4" | "Q4_K" | "Q4_K_M" | "Q4_0" => 0.5625,
        "Q5_K" | "Q5_K_M" | "Q5_0" => 0.6875,
        "Q6_K" => 0.8125,
        "Q8_0" => 1.0625,
        "BF16" | "F16" => 2.0,
        _ => 4.0,
    }
}

fn compute_causal_lm_params(
    vocab_size: usize,
    d_model: usize,
    num_layers: usize,
    num_heads: usize,
    num_kv_heads: usize,
    ffn_hidden_dim: usize,
) -> u64 {
    let head_dim = (d_model / num_heads.max(1)).max(2);
    let q_dim = num_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;

    let emb = (vocab_size as u64).saturating_mul(d_model as u64);
    let lm_head = emb;
    let per_layer_attn = (q_dim as u64) * (d_model as u64)
        + 2 * (kv_dim as u64) * (d_model as u64)
        + (d_model as u64) * (q_dim as u64);
    let per_layer_ffn = 3u64
        .saturating_mul(ffn_hidden_dim as u64)
        .saturating_mul(d_model as u64);
    let per_layer_norms = 2u64 * (d_model as u64);
    let layers_total =
        (num_layers as u64).saturating_mul(per_layer_attn + per_layer_ffn + per_layer_norms);

    emb.saturating_add(lm_head)
        .saturating_add(layers_total)
        .saturating_add(d_model as u64)
}

fn compute_lora_params(
    num_layers: usize,
    d_model: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn_hidden_dim: usize,
    rank: usize,
    targets: &[String],
) -> u64 {
    let mut per_layer = 0u64;
    for t in targets {
        let (in_f, out_f) = match t.as_str() {
            "q_proj" => (d_model, q_dim),
            "k_proj" | "v_proj" => (d_model, kv_dim),
            "o_proj" => (q_dim, d_model),
            "gate_proj" | "up_proj" => (d_model, ffn_hidden_dim),
            "down_proj" => (ffn_hidden_dim, d_model),
            _ => (0, 0),
        };
        if in_f > 0 && out_f > 0 {
            per_layer = per_layer.saturating_add((rank as u64) * ((in_f + out_f) as u64));
        }
    }
    per_layer.saturating_mul(num_layers as u64)
}

fn compute_mlp_params(in_dim: usize, hidden: &[usize], out_dim: usize) -> u64 {
    let mut total = 0u64;
    let mut prev = in_dim;
    for &h in hidden {
        total = total.saturating_add(((prev * h) + h) as u64);
        prev = h;
    }
    total.saturating_add(((prev * out_dim) + out_dim) as u64)
}

fn infer_tabular_source_dims(node: &NodeSpec) -> (usize, usize) {
    let path_str = param_str(node, "path", "synthetic");
    if path_str.is_empty() || path_str.eq_ignore_ascii_case("synthetic") {
        let rows = param_usize(node, "synthetic_rows", 200).max(4);
        let feats = param_usize(node, "synthetic_features", 4).max(1);
        return (rows, feats);
    }

    let path = Path::new(path_str);
    if !path.exists() {
        return (
            param_usize(node, "synthetic_rows", 200).max(4),
            param_usize(node, "synthetic_features", 4).max(1),
        );
    }

    let is_parquet = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("parquet"));

    if is_parquet
        && let Ok(file) = File::open(path)
        && let Ok(builder) = ParquetRecordBatchReaderBuilder::try_new(file)
    {
        let meta = builder.metadata().file_metadata();
        let rows = usize::try_from(meta.num_rows()).unwrap_or(0).max(1);
        let total_cols = builder.schema().fields().len();
        let has_target = !param_str(node, "target_column", "").is_empty();
        let feats = if has_target {
            total_cols.saturating_sub(1).max(1)
        } else {
            total_cols.max(1)
        };
        return (rows, feats);
    }

    if let Ok(file) = File::open(path) {
        let mut reader = BufReader::new(file);
        let mut first_line = String::new();
        if reader.read_line(&mut first_line).is_ok() {
            let delim = param_str(node, "delimiter", ",")
                .chars()
                .next()
                .unwrap_or(',');
            let total_cols = first_line.split(delim).count();
            let has_header = param_bool(node, "has_header", true);
            let remaining_lines = reader.lines().count();
            let rows = if has_header {
                remaining_lines.max(1)
            } else {
                (remaining_lines + 1).max(1)
            };
            let has_target = !param_str(node, "target_column", "").is_empty();
            let feats = if has_target {
                total_cols.saturating_sub(1).max(1)
            } else {
                total_cols.max(1)
            };
            return (rows, feats);
        }
    }

    (200, 4)
}

pub(crate) fn param_str<'a>(node: &'a NodeSpec, key: &str, default: &'a str) -> &'a str {
    node.params
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(default)
}

pub(crate) fn param_bool(node: &NodeSpec, key: &str, default: bool) -> bool {
    node.params
        .get(key)
        .and_then(Value::as_bool)
        .unwrap_or(default)
}

pub(crate) fn param_f64(node: &NodeSpec, key: &str, default: f64) -> f64 {
    node.params
        .get(key)
        .and_then(Value::as_f64)
        .unwrap_or(default)
}

pub(crate) fn param_usize(node: &NodeSpec, key: &str, default: usize) -> usize {
    node.params
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(default)
}

pub(crate) fn param_u64(node: &NodeSpec, key: &str, default: u64) -> u64 {
    node.params
        .get(key)
        .and_then(Value::as_u64)
        .unwrap_or(default)
}

pub(crate) fn param_str_list(node: &NodeSpec, key: &str) -> Vec<String> {
    node.params
        .get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

pub(crate) fn param_usize_list(node: &NodeSpec, key: &str) -> Vec<usize> {
    node.params
        .get(key)
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_u64)
                .filter_map(|v| usize::try_from(v).ok())
                .collect()
        })
        .unwrap_or_default()
}
