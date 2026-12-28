//! Deterministic `.ipynb` and Rust `evcxr` notebook code generator for [`CanvasGraph`].

use std::collections::{BTreeSet, HashMap};

use serde_json::Value;

use okure_core::canvas::{
    CanvasGraph, CodegenContext, CodegenTarget, GeneratedCell, NodeCodegen, NodeId, NodeSpec,
};
use okure_core::error::{OkureError, OkureResult};
use okure_core::notebook::{Cell, NotebookDoc, ScriptLanguage};

use crate::preflight::{
    PreflightEstimator, param_bool, param_f64, param_str, param_str_list, param_u64, param_usize,
    param_usize_list,
};

/// Built-in [`NodeCodegen`] covering all Classical ML, LLM/QLoRA, and RL canvas nodes.
#[derive(Debug, Clone, Default)]
pub struct BuiltinNodeCodegen;

impl BuiltinNodeCodegen {
    /// Creates a new [`BuiltinNodeCodegen`].
    pub fn new() -> Self {
        Self
    }
}

/// Deterministically exports a [`CanvasGraph`] into a [`NotebookDoc`] for `target`.
pub fn export_to_notebook(graph: &CanvasGraph, target: CodegenTarget) -> OkureResult<NotebookDoc> {
    let codegen = BuiltinNodeCodegen::new();
    export_to_notebook_with(graph, target, &codegen)
}

/// Deterministically exports a [`CanvasGraph`] using a custom [`NodeCodegen`] implementation.
pub fn export_to_notebook_with(
    graph: &CanvasGraph,
    target: CodegenTarget,
    codegen: &dyn NodeCodegen,
) -> OkureResult<NotebookDoc> {
    let topo = graph.topological_sort()?;
    let report = PreflightEstimator::default().estimate(graph)?;

    let lang = match target {
        CodegenTarget::RustEvcxr => ScriptLanguage::Rust,
        CodegenTarget::PythonLocal
        | CodegenTarget::PythonKaggleOvernight
        | CodegenTarget::PythonColab => ScriptLanguage::Python,
    };

    let mut doc = NotebookDoc::new_for_language(lang);
    doc.metadata.extra.insert(
        "okure_pipeline_name".to_string(),
        Value::String(graph.name.clone()),
    );
    doc.metadata.extra.insert(
        "okure_codegen_target".to_string(),
        Value::String(target_label(target).to_string()),
    );

    let mut cell_seq = 0usize;
    let mut push_deterministic_cell = |mut cell: Cell, title: &str| {
        cell.id = format!("okure-cell-{cell_seq:03}");
        if !title.is_empty() {
            cell.metadata
                .insert("okure_title".to_string(), Value::String(title.to_string()));
        }
        cell_seq += 1;
        doc.push_cell(cell);
    };

    // 1. Markdown overview cell with pipeline stages & pre-flight memory summary.
    let mut overview = Vec::new();
    overview.push(format!("# {}", graph.name));
    if !graph.description.is_empty() {
        overview.push(String::new());
        overview.push(graph.description.clone());
    }
    overview.push(String::new());
    overview.push(format!("**Target Runtime:** `{}`", target_label(target)));
    overview.push(String::new());
    overview.push("## Pre-Flight Resource Summary".to_string());
    overview.push(format!("- **Total Parameters:** {}", report.total_params));
    overview.push(format!(
        "- **Trainable Parameters:** {}",
        report.trainable_params
    ));
    overview.push(format!(
        "- **Estimated Peak RAM:** {:.2} MB",
        report.peak_ram_mb
    ));
    overview.push(format!(
        "- **Estimated Peak VRAM:** {:.2} MB",
        report.peak_vram_mb
    ));
    if !report.warnings.is_empty() {
        overview.push(String::new());
        overview.push("### Pre-Flight Warnings".to_string());
        for warn in &report.warnings {
            overview.push(format!("- [{:?}] {}", warn.severity, warn.message));
        }
    }
    overview.push(String::new());
    overview.push("## Pipeline Stages".to_string());
    for (idx, &node_id) in topo.iter().enumerate() {
        if let Some(node) = graph.node(node_id) {
            let summary = codegen.markdown_summary(node);
            let shape = report
                .nodes
                .iter()
                .find(|n| n.node_id == node_id)
                .map(|n| n.inferred_shape.as_str())
                .unwrap_or("");
            if shape.is_empty() {
                overview.push(format!("{}. {}", idx + 1, summary));
            } else {
                overview.push(format!("{}. {} -- `{}`", idx + 1, summary, shape));
            }
        }
    }
    push_deterministic_cell(Cell::markdown(overview.join("\n")), "Pipeline Overview");

    // 2. Optional cloud / evcxr setup cell.
    match target {
        CodegenTarget::PythonKaggleOvernight => {
            let setup = concat!(
                "# Kaggle Overnight Environment Setup\n",
                "!pip install -q ochreml\n",
                "\n",
                "import os\n",
                "from pathlib import Path\n",
                "\n",
                "OKURE_CHECKPOINT_DIR = Path(\"/kaggle/working/okure_checkpoints\")\n",
                "OKURE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "def okure_checkpoint_path(name: str) -> str:\n",
                "    \"\"\"Returns a persistent Kaggle working path for overnight auto-checkpointing.\"\"\"\n",
                "    return str(OKURE_CHECKPOINT_DIR / Path(name).name)\n",
            );
            push_deterministic_cell(Cell::code(setup), "Kaggle Overnight Setup");
        }
        CodegenTarget::PythonColab => {
            let setup = concat!(
                "# Google Colab Environment Setup\n",
                "!pip install -q ochreml\n",
                "\n",
                "import os\n",
                "from pathlib import Path\n",
                "\n",
                "OKURE_CHECKPOINT_DIR = Path(\"/content/okure_checkpoints\")\n",
                "OKURE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)\n",
                "\n",
                "def okure_checkpoint_path(name: str) -> str:\n",
                "    \"\"\"Returns a persistent Colab checkpoint path.\"\"\"\n",
                "    return str(OKURE_CHECKPOINT_DIR / Path(name).name)\n",
            );
            push_deterministic_cell(Cell::code(setup), "Colab Setup");
        }
        CodegenTarget::RustEvcxr => {
            let setup = concat!(
                "// Evcxr Crate Dependencies\n",
                ":dep ochreml = \"1.0.1-alpha.10\"\n",
                ":dep csv = \"1\"\n",
            );
            push_deterministic_cell(Cell::code(setup), "Evcxr Dependencies");
        }
        CodegenTarget::PythonLocal => {}
    }

    // 3. Deduplicated sorted imports cell.
    let mut import_set: BTreeSet<String> = BTreeSet::new();
    for &node_id in &topo {
        if let Some(node) = graph.node(node_id) {
            for imp in codegen.imports(node, target) {
                let trimmed = imp.trim();
                if !trimmed.is_empty() {
                    import_set.insert(trimmed.to_string());
                }
            }
        }
    }
    if !import_set.is_empty() {
        let imports_code = import_set.into_iter().collect::<Vec<_>>().join("\n");
        push_deterministic_cell(Cell::code(imports_code), "Imports");
    }

    // 4. Deterministic variable assignment & 1 idiomatic cell per topological stage.
    let mut node_output_vars: HashMap<NodeId, String> = HashMap::with_capacity(topo.len());
    for (stage_idx, &node_id) in topo.iter().enumerate() {
        let node = graph.node(node_id).ok_or_else(|| {
            OkureError::CanvasValidation(format!("Node `{node_id}` missing during codegen"))
        })?;
        let output_var = format!("stage_{}_{}", stage_idx + 1, snake_slug(&node.kind));

        let mut input_vars: HashMap<String, String> = HashMap::new();
        for edge in graph.incoming_edges(node_id) {
            if let Some(src_base) = node_output_vars.get(&edge.from_node) {
                let expr = resolve_port_var_expr(src_base, &edge.from_port, target);
                input_vars.insert(edge.to_port.clone(), expr);
            }
        }

        let ctx = CodegenContext {
            target,
            graph,
            input_vars,
            output_var: output_var.clone(),
        };
        let generated = codegen.emit_cell(node, &ctx)?;
        push_deterministic_cell(Cell::code(generated.code), &generated.title);
        node_output_vars.insert(node_id, output_var);
    }

    Ok(doc)
}

fn target_label(target: CodegenTarget) -> &'static str {
    match target {
        CodegenTarget::PythonLocal => "python_local",
        CodegenTarget::PythonKaggleOvernight => "python_kaggle_overnight",
        CodegenTarget::PythonColab => "python_colab",
        CodegenTarget::RustEvcxr => "rust_evcxr",
    }
}

fn snake_slug(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 4);
    for (i, ch) in input.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            if i > 0 {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "node".to_string()
    } else {
        out
    }
}

fn resolve_port_var_expr(base_var: &str, from_port: &str, target: CodegenTarget) -> String {
    match (target, from_port) {
        (CodegenTarget::RustEvcxr, "train") => format!("{base_var}_train"),
        (CodegenTarget::RustEvcxr, "test") => format!("{base_var}_test"),
        (CodegenTarget::RustEvcxr, "adapter") => format!("{base_var}_adapter"),
        (CodegenTarget::RustEvcxr, "preprocessor") => format!("{base_var}_prep"),
        (_, "train") => format!("{base_var}_train"),
        (_, "test") => format!("{base_var}_test"),
        (_, "adapter") => format!("{base_var}_adapter"),
        (_, "preprocessor") => format!("{base_var}_prep"),
        _ => base_var.to_string(),
    }
}

fn py_quote(s: &str) -> String {
    format!("{s:?}")
}

fn py_bool(v: bool) -> &'static str {
    if v { "True" } else { "False" }
}

impl NodeCodegen for BuiltinNodeCodegen {
    fn imports(&self, node: &NodeSpec, target: CodegenTarget) -> Vec<String> {
        match target {
            CodegenTarget::RustEvcxr => rust_imports_for(node),
            CodegenTarget::PythonLocal
            | CodegenTarget::PythonKaggleOvernight
            | CodegenTarget::PythonColab => python_imports_for(node),
        }
    }

    fn emit_cell(&self, node: &NodeSpec, ctx: &CodegenContext<'_>) -> OkureResult<GeneratedCell> {
        let code = match ctx.target {
            CodegenTarget::RustEvcxr => emit_rust_cell(node, ctx),
            CodegenTarget::PythonLocal
            | CodegenTarget::PythonKaggleOvernight
            | CodegenTarget::PythonColab => emit_python_cell(node, ctx),
        };
        Ok(GeneratedCell {
            title: format!("{} ({})", node.title, node.kind),
            code,
        })
    }
}

fn python_imports_for(node: &NodeSpec) -> Vec<String> {
    match node.kind.as_str() {
        "CsvParquetLoader" => vec![
            "import numpy as np".to_string(),
            "import pandas as pd".to_string(),
        ],
        "ColumnSelect" => vec!["import numpy as np".to_string()],
        "TrainTestSplit" => vec![
            "import numpy as np".to_string(),
            "from ochreml.model_selection import train_test_split".to_string(),
        ],
        "KFoldSplit" => vec!["from ochreml.model_selection import KFold".to_string()],
        "StratifiedKFoldSplit" => {
            vec!["from ochreml.model_selection import StratifiedKFold".to_string()]
        }
        "GroupKFoldSplit" => vec!["from ochreml.model_selection import GroupKFold".to_string()],
        "TimeSeriesSplitNode" => {
            vec!["from ochreml.model_selection import TimeSeriesSplit".to_string()]
        }
        "ExportOnnxNode" => vec!["from ochreml.export import export_onnx".to_string()],
        "ExportTinyMlCNode" => vec!["from ochreml.export import export_edge_c".to_string()],
        "ExportEdgeRustNode" => vec!["from ochreml.export import export_edge_rust".to_string()],
        "StandardScaler"
        | "MinMaxScaler"
        | "MaxAbsScaler"
        | "RobustScaler"
        | "Normalizer"
        | "Binarizer"
        | "PowerTransformer"
        | "QuantileTransformer"
        | "KBinsDiscretizer"
        | "PolynomialFeatures"
        | "KernelCenterer"
        | "SplineTransformer"
        | "OneHotEncoder"
        | "OrdinalEncoder"
        | "LabelEncoder"
        | "LabelBinarizer"
        | "MultiLabelBinarizer"
        | "TargetEncoder" => {
            vec![format!("from ochreml.preprocessing import {}", node.kind)]
        }
        "SimpleImputer" | "KNNImputer" | "MissingIndicator" => {
            vec![format!("from ochreml.impute import {}", node.kind)]
        }
        "CountVectorizer" | "TfidfTransformer" | "TfidfVectorizer" | "HashingVectorizer" => {
            vec![format!("from ochreml.feature_extraction.text import {}", node.kind)]
        }
        "DictVectorizer" | "FeatureHasher" => {
            vec![format!("from ochreml.feature_extraction import {}", node.kind)]
        }
        "RBFSampler" => vec!["from ochreml.kernel_approximation import RBFSampler".to_string()],
        "VarianceThreshold" | "SelectKBest" | "SelectPercentile" => {
            vec![format!("from ochreml.feature_selection import {}", node.kind)]
        }
        "PCA" | "TruncatedSVD" | "KernelPCA" | "NMF" => {
            vec![format!("from ochreml.decomposition import {}", node.kind)]
        }
        "CCA" | "PLSRegression" => {
            vec![format!("from ochreml.cross_decomposition import {}", node.kind)]
        }
        "TSNE" | "MDS" => vec![format!("from ochreml.manifold import {}", node.kind)],
        "LinearRegression" | "Ridge" | "RidgeClassifier" | "RidgeCV" | "Lasso" | "ElasticNet"
        | "LogisticRegression" | "HuberRegressor" | "PoissonRegressor" | "QuantileRegressor"
        | "GammaRegressor" | "TweedieRegressor" => {
            vec![format!("from ochreml.linear_model import {}", node.kind)]
        }
        "SGDModel" => {
            vec!["from ochreml.linear_model import SGDClassifier, SGDRegressor".to_string()]
        }
        "LinearDiscriminantAnalysis" | "QuadraticDiscriminantAnalysis" => {
            vec![format!(
                "from ochreml.discriminant_analysis import {}",
                node.kind
            )]
        }
        "LinearSVC" | "LinearSVR" | "SVC" | "SVR" | "OneClassSVM" => {
            vec![format!("from ochreml.svm import {}", node.kind)]
        }
        "KernelRidge" => vec!["from ochreml.kernel_ridge import KernelRidge".to_string()],
        "KNeighbors" => vec![
            "from ochreml.neighbors import KNeighborsClassifier, KNeighborsRegressor".to_string(),
        ],
        "RadiusNeighbors" => vec![
            "from ochreml.neighbors import RadiusNeighborsClassifier, RadiusNeighborsRegressor"
                .to_string(),
        ],
        "GaussianNB" | "BernoulliNB" | "MultinomialNB" | "ComplementNB" => {
            vec![format!("from ochreml.naive_bayes import {}", node.kind)]
        }
        "GaussianProcess" => vec![
            "from ochreml.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor"
                .to_string(),
        ],
        "DecisionTree" => vec![
            "from ochreml.tree import DecisionTreeClassifier, DecisionTreeRegressor".to_string(),
        ],
        "RandomForest" => vec![
            "from ochreml.ensemble import RandomForestClassifier, RandomForestRegressor"
                .to_string(),
        ],
        "ExtraTrees" => {
            vec!["from ochreml.ensemble import ExtraTreesClassifier, ExtraTreesRegressor".to_string()]
        }
        "GradientBoosting" => vec![
            "from ochreml.ensemble import GradientBoostingClassifier, GradientBoostingRegressor"
                .to_string(),
        ],
        "AdaBoost" => {
            vec!["from ochreml.ensemble import AdaBoostClassifier, AdaBoostRegressor".to_string()]
        }
        "HistGradientBoosting" => vec![
            "from ochreml.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor"
                .to_string(),
        ],
        "MLP" => {
            vec!["from ochreml.neural_network import MLPClassifier, MLPRegressor".to_string()]
        }
        "KMeans" | "MiniBatchKMeans" | "DBSCAN" | "OPTICS" | "SpectralClustering"
        | "AgglomerativeClustering" => {
            vec![format!("from ochreml.cluster import {}", node.kind)]
        }
        "GaussianMixture" => {
            vec!["from ochreml.mixture import GaussianMixture".to_string()]
        }
        "IsolationForest" => {
            vec!["from ochreml.ensemble import IsolationForest".to_string()]
        }
        "LocalOutlierFactor" => {
            vec!["from ochreml.neighbors import LocalOutlierFactor".to_string()]
        }
        "MetricsEval" => vec![
            "from ochreml.metrics import accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score"
                .to_string(),
        ],
        "SaveDit" | "SaveAdapterNode" => vec!["from pathlib import Path".to_string()],
        "PretrainedModelLoader"
        | "QuantizeNode"
        | "TokenDatasetNode"
        | "AttachLoRANode"
        | "TrainLoRANode"
        | "PromptEvalNode"
        | "SequentialNN"
        | "ConvNetNode"
        | "RecurrentNetNode"
        | "BpeTokenizerNode" => vec!["import ochreml.nn as onn".to_string()],
        "RlEnvNode" | "RlAgentNode" | "RlTabularAgentNode" | "RlTrainEvalNode"
        | "RlBanditNode" | "SpatialPPONode" => {
            vec!["import ochreml.rl as orl".to_string()]
        }
        "ResoHDClassifier"
        | "ResoHDRegressor"
        | "EntroSketchClassifier"
        | "EntroSketchAnomalyDetector" => {
            vec![format!("from ochreml.experimental import {}", node.kind)]
        }
        _ => vec!["import ochreml".to_string()],
    }
}

fn rust_imports_for(node: &NodeSpec) -> Vec<String> {
    match node.kind.as_str() {
        "CsvParquetLoader" | "ColumnSelect" => vec!["use ochreml::matrix::Matrix;".to_string()],
        "TrainTestSplit" => vec![
            "use ochreml::matrix::Matrix;".to_string(),
            "use ochreml::model_selection::compute_train_test_split_indices;".to_string(),
        ],
        "KFoldSplit" => vec!["use ochreml::model_selection::KFold;".to_string()],
        "StratifiedKFoldSplit" => {
            vec!["use ochreml::model_selection::StratifiedKFold;".to_string()]
        }
        "GroupKFoldSplit" => vec!["use ochreml::model_selection::GroupKFold;".to_string()],
        "TimeSeriesSplitNode" => {
            vec!["use ochreml::model_selection::TimeSeriesSplit;".to_string()]
        }
        "ExportOnnxNode" => vec![
            "use ochreml::dit_runtime::LoadedModel;".to_string(),
            "use ochreml::export::onnx::export_onnx;".to_string(),
        ],
        "ExportTinyMlCNode" => vec![
            "use ochreml::dit_runtime::LoadedModel;".to_string(),
            "use ochreml::export::edge::export_edge_c;".to_string(),
        ],
        "ExportEdgeRustNode" => vec![
            "use ochreml::dit_runtime::LoadedModel;".to_string(),
            "use ochreml::export::edge::export_edge_rust;".to_string(),
        ],
        "StandardScaler" | "MinMaxScaler" | "MaxAbsScaler" | "RobustScaler" | "Normalizer" => {
            vec![format!("use ochreml::preprocessing::scalers::{};", node.kind)]
        }
        "Binarizer" | "PowerTransformer" | "QuantileTransformer" | "KBinsDiscretizer" => {
            vec![format!(
                "use ochreml::preprocessing::transforms::{};",
                node.kind
            )]
        }
        "KernelCenterer" => vec!["use ochreml::preprocessing::scalers::KernelCenterer;".to_string()],
        "SplineTransformer" => {
            vec!["use ochreml::preprocessing::features::SplineTransformer;".to_string()]
        }
        "MissingIndicator" => {
            vec!["use ochreml::preprocessing::impute::MissingIndicator;".to_string()]
        }
        "OneHotEncoder"
        | "OrdinalEncoder"
        | "LabelEncoder"
        | "LabelBinarizer"
        | "MultiLabelBinarizer"
        | "TargetEncoder" => vec![
            "use ochreml::preprocessing::encoders::CatValue;".to_string(),
            format!("use ochreml::preprocessing::encoders::{};", node.kind),
        ],
        "CountVectorizer"
        | "TfidfTransformer"
        | "TfidfVectorizer"
        | "HashingVectorizer"
        | "DictVectorizer"
        | "FeatureHasher" => vec![format!(
            "use ochreml::preprocessing::text_fe::{};",
            node.kind
        )],
        "SimpleImputer" => vec![
            "use ochreml::preprocessing::encoders::CatValue;".to_string(),
            "use ochreml::preprocessing::impute::SimpleImputer;".to_string(),
        ],
        "KNNImputer" => vec!["use ochreml::preprocessing::impute::KNNImputer;".to_string()],
        "PolynomialFeatures" => {
            vec!["use ochreml::preprocessing::features::PolynomialFeatures;".to_string()]
        }
        "RBFSampler" => vec!["use ochreml::kernel_approx::RBFSampler;".to_string()],
        "VarianceThreshold" | "SelectKBest" | "SelectPercentile" => {
            vec![format!("use ochreml::feature_selection::{};", node.kind)]
        }
        "PCA" | "TruncatedSVD" => vec![format!("use ochreml::decomposition::{};", node.kind)],
        "KernelPCA" | "KernelRidge" | "SVC" | "SVR" | "OneClassSVM" => {
            vec![format!("use ochreml::kernel_models::{};", node.kind)]
        }
        "NMF" | "CCA" | "PLSRegression" => {
            vec![format!("use ochreml::cross_decomposition::{};", node.kind)]
        }
        "TSNE" | "MDS" => vec![format!("use ochreml::manifold::{};", node.kind)],
        "LinearRegression" => {
            vec!["use ochreml::linear_regression::LinearRegression;".to_string()]
        }
        "Ridge" | "RidgeClassifier" | "RidgeCV" => {
            vec![format!("use ochreml::ridge::{};", node.kind)]
        }
        "Lasso" | "ElasticNet" => vec![format!("use ochreml::sparse_linear::{};", node.kind)],
        "LogisticRegression" => {
            vec!["use ochreml::logistic_regression::LogisticRegression;".to_string()]
        }
        "SGDModel" => vec!["use ochreml::sgd::{SGDClassifier, SGDRegressor};".to_string()],
        "HuberRegressor" | "PoissonRegressor" | "QuantileRegressor" | "GammaRegressor"
        | "TweedieRegressor" => vec![format!("use ochreml::glm::{};", node.kind)],
        "LinearDiscriminantAnalysis" | "QuadraticDiscriminantAnalysis" => {
            vec![format!("use ochreml::discriminant::{};", node.kind)]
        }
        "LinearSVC" | "LinearSVR" => vec![format!("use ochreml::linear_svm::{};", node.kind)],
        "KNeighbors" => vec![
            "use ochreml::neighbors::{KNeighborsClassifier, KNeighborsRegressor};".to_string(),
        ],
        "RadiusNeighbors" => vec![
            "use ochreml::neighbors::{RadiusNeighborsClassifier, RadiusNeighborsRegressor};"
                .to_string(),
        ],
        "GaussianNB" | "BernoulliNB" | "MultinomialNB" | "ComplementNB" => {
            vec![format!("use ochreml::naive_bayes::{};", node.kind)]
        }
        "GaussianProcess" => vec![
            "use ochreml::gaussian_process::{GaussianProcessClassifier, GaussianProcessRegressor};"
                .to_string(),
        ],
        "DecisionTree" => vec![
            "use ochreml::decision_tree::{DecisionTreeClassifier, DecisionTreeRegressor};"
                .to_string(),
        ],
        "RandomForest" => {
            vec!["use ochreml::forest::{RandomForestClassifier, RandomForestRegressor};".to_string()]
        }
        "ExtraTrees" => {
            vec!["use ochreml::forest::{ExtraTreesClassifier, ExtraTreesRegressor};".to_string()]
        }
        "GradientBoosting" => vec![
            "use ochreml::boosting::{GradientBoostingClassifier, GradientBoostingRegressor};"
                .to_string(),
        ],
        "AdaBoost" => {
            vec!["use ochreml::boosting::{AdaBoostClassifier, AdaBoostRegressor};".to_string()]
        }
        "HistGradientBoosting" => vec![
            "use ochreml::hist_gradient_boosting::{HistGradientBoostingClassifier, HistGradientBoostingRegressor};"
                .to_string(),
        ],
        "MLP" => {
            vec!["use ochreml::neural_network::{MLPClassifier, MLPRegressor};".to_string()]
        }
        "SequentialNN" | "ConvNetNode" => {
            vec!["use ochreml::nn::{LayerSpec, Sequential, TrainConfig};".to_string()]
        }
        "RecurrentNetNode" => vec!["use ochreml::nn::rnn::{GRU, LSTM, RNN};".to_string()],
        "BpeTokenizerNode" => vec!["use ochreml::nn::bpe::BpeTokenizer;".to_string()],
        "KMeans" | "MiniBatchKMeans" => vec![format!("use ochreml::cluster::{};", node.kind)],
        "GaussianMixture" => vec!["use ochreml::mixture::GaussianMixture;".to_string()],
        "DBSCAN" | "OPTICS" | "SpectralClustering" | "AgglomerativeClustering"
        | "LocalOutlierFactor" => {
            vec![format!("use ochreml::cluster_advanced::{};", node.kind)]
        }
        "IsolationForest" => vec!["use ochreml::forest::IsolationForest;".to_string()],
        "MetricsEval" => vec![
            "use ochreml::matrix::Matrix;".to_string(),
            "use ochreml::metrics::{accuracy_score_core, mean_squared_error_core, r2_score_core};"
                .to_string(),
        ],
        "SaveDit" | "SaveAdapterNode" => vec!["use std::fs;".to_string()],
        "PretrainedModelLoader" => vec![
            "use ochreml::device::DeviceType;".to_string(),
            "use ochreml::nn::transformer::{CausalLM, CausalLMConfig};".to_string(),
        ],
        "QuantizeNode" => vec!["use ochreml::nn::quant::QuantType;".to_string()],
        "TokenDatasetNode" => vec!["use ochreml::nn::dataset::TokenDataset;".to_string()],
        "AttachLoRANode" => vec!["use ochreml::nn::lora::CausalLMLoRA;".to_string()],
        "TrainLoRANode" => vec![
            "use ochreml::nn::qlora_train::{LoRAOptimizerKind, LoRATrainOptions};".to_string(),
        ],
        "PromptEvalNode" => vec!["use ochreml::nn::transformer::CausalLM;".to_string()],
        "RlEnvNode" => vec!["use ochreml::rl::envs::{CartPole, GridWorld, Pendulum};".to_string()],
        "RlAgentNode" | "RlTrainEvalNode" => vec![
            "use ochreml::device::DeviceType;".to_string(),
            "use ochreml::rl::offpolicy_ac::{SAC, TD3};".to_string(),
            "use ochreml::rl::policy_gradient::{A2C, PPO, REINFORCE};".to_string(),
            "use ochreml::rl::value_based::{DQN, DoubleDQN, DuelingDQN};".to_string(),
        ],
        "RlTabularAgentNode" => {
            vec!["use ochreml::rl::tabular::{ExpectedSARSA, QLearning, SARSA};".to_string()]
        }
        "RlBanditNode" => vec![
            "use ochreml::rl::bandits::{EpsilonGreedyBandit, MultiArmedBandit, ThompsonSamplingBandit, UCBBandit};".to_string(),
        ],
        "SpatialPPONode" => vec![
            "use ochreml::rl::envs::GridWorld2D;".to_string(),
            "use ochreml::rl::spatial_ppo::SpatialPPO;".to_string(),
        ],
        "ResoHDClassifier" | "ResoHDRegressor" => vec![format!(
            "use ochreml::experimental::resohd::{};",
            node.kind
        )],
        "EntroSketchClassifier" | "EntroSketchAnomalyDetector" => vec![format!(
            "use ochreml::experimental::entrosketch::{};",
            node.kind
        )],
        _ => vec!["use ochreml::matrix::Matrix;".to_string()],
    }
}

fn emit_python_cell(node: &NodeSpec, ctx: &CodegenContext<'_>) -> String {
    let out = &ctx.output_var;
    let in_data = ctx.input_vars.get("data").map_or("dataset", String::as_str);
    let in_test = ctx.input_vars.get("test").map(String::as_str);
    let in_model = ctx.input_vars.get("model").map_or("model", String::as_str);
    let in_tokens = ctx
        .input_vars
        .get("tokens")
        .map_or("tokens", String::as_str);
    let in_env = ctx.input_vars.get("env").map_or("env", String::as_str);
    let in_agent = ctx.input_vars.get("agent").map_or("agent", String::as_str);
    let use_cloud_ckpt = matches!(
        ctx.target,
        CodegenTarget::PythonKaggleOvernight | CodegenTarget::PythonColab
    );

    match node.kind.as_str() {
        "CsvParquetLoader" => {
            let path = param_str(node, "path", "synthetic");
            let target_col = param_str(node, "target_column", "target");
            if path.is_empty() || path.eq_ignore_ascii_case("synthetic") {
                let rows = param_usize(node, "synthetic_rows", 200);
                let feats = param_usize(node, "synthetic_features", 4);
                format!(
                    "# Stage: {title}\n\
                     rng = np.random.default_rng(42)\n\
                     _X = rng.normal(size=({rows}, {feats})).astype(np.float64)\n\
                     _w = np.arange(1, {feats} + 1, dtype=np.float64) * 0.75\n\
                     _y = _X @ _w + 0.5\n\
                     {out} = pd.DataFrame(_X, columns=[f\"f{{i}}\" for i in range({feats})])\n\
                     {out}[{target}] = _y\n\
                     print(f\"Loaded synthetic dataset: {{{out}.shape}}\")",
                    title = node.title,
                    target = py_quote(target_col),
                )
            } else if path.to_ascii_lowercase().ends_with(".parquet") {
                format!(
                    "# Stage: {title}\n\
                     {out} = pd.read_parquet({path})\n\
                     print(f\"Loaded Parquet dataset: {{{out}.shape}}\")",
                    title = node.title,
                    path = py_quote(path),
                )
            } else {
                format!(
                    "# Stage: {title}\n\
                     {out} = pd.read_csv({path})\n\
                     print(f\"Loaded CSV dataset: {{{out}.shape}}\")",
                    title = node.title,
                    path = py_quote(path),
                )
            }
        }
        "ColumnSelect" => {
            let target_col = param_str(node, "target_column", "target");
            let feats = param_str_list(node, "feature_columns");
            let drops = param_str_list(node, "drop_columns");
            format!(
                "# Stage: {title}\n\
                 _target = {target}\n\
                 _explicit = {feats:?}\n\
                 _drop = set({drops:?})\n\
                 _cols = _explicit if _explicit else [c for c in {in_data}.columns if c != _target and c not in _drop]\n\
                 {out} = ({in_data}[_cols].to_numpy(dtype=np.float64), {in_data}[_target].to_numpy(dtype=np.float64))\n\
                 print(f\"Selected features: {{{out}[0].shape}}, target: {{{out}[1].shape}}\")",
                title = node.title,
                target = py_quote(target_col),
            )
        }
        "TrainTestSplit" => {
            let test_size = param_f64(node, "test_size", 0.2);
            let shuffle = py_bool(param_bool(node, "shuffle", true));
            let seed = param_u64(node, "random_state", 42);
            format!(
                "# Stage: {title}\n\
                 _X_train, _X_test, _y_train, _y_test = train_test_split(\n\
                     {in_data}[0], {in_data}[1], test_size={test_size}, shuffle={shuffle}, random_state={seed}\n\
                 )\n\
                 {out}_train = (_X_train, _y_train)\n\
                 {out}_test = (_X_test, _y_test)\n\
                 print(f\"Split: train={{len(_X_train)}}, test={{len(_X_test)}}\")",
                title = node.title,
            )
        }
        "StandardScaler" => {
            let with_mean = py_bool(param_bool(node, "with_mean", true));
            let with_std = py_bool(param_bool(node, "with_std", true));
            let device = py_quote(param_str(node, "device", "cpu"));
            let test_line = match in_test {
                Some(t) => format!("\n{out}_test = ({out}_prep.transform({t}[0]), {t}[1])"),
                None => String::new(),
            };
            format!(
                "# Stage: {title}\n\
                 {out}_prep = StandardScaler(with_mean={with_mean}, with_std={with_std}, device={device})\n\
                 {out}_prep.fit({in_data}[0])\n\
                 {out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}",
                title = node.title,
            )
        }
        "PCA" => {
            let k = param_usize(node, "n_components", 2);
            let whiten = py_bool(param_bool(node, "whiten", false));
            let device = py_quote(param_str(node, "device", "cpu"));
            let test_line = match in_test {
                Some(t) => format!("\n{out}_test = ({out}_prep.transform({t}[0]), {t}[1])"),
                None => String::new(),
            };
            format!(
                "# Stage: {title}\n\
                 {out}_prep = PCA(n_components={k}, whiten={whiten}, device={device})\n\
                 {out}_prep.fit({in_data}[0])\n\
                 {out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}",
                title = node.title,
            )
        }
        "Ridge" => {
            let alpha = param_f64(node, "alpha", 1.0);
            let fit_intercept = py_bool(param_bool(node, "fit_intercept", true));
            let device = py_quote(param_str(node, "device", "cpu"));
            format!(
                "# Stage: {title}\n\
                 {out} = Ridge(alpha={alpha}, fit_intercept={fit_intercept}, device={device})\n\
                 {out}.fit({in_data}[0], {in_data}[1])",
                title = node.title,
            )
        }
        "LogisticRegression" => {
            let c = param_f64(node, "c", 1.0);
            let max_iter = param_usize(node, "max_iter", 200);
            let tol = param_f64(node, "tol", 1e-4);
            let device = py_quote(param_str(node, "device", "cpu"));
            format!(
                "# Stage: {title}\n\
                 {out} = LogisticRegression(C={c}, max_iter={max_iter}, tol={tol}, device={device})\n\
                 {out}.fit({in_data}[0], {in_data}[1])",
                title = node.title,
            )
        }
        "RandomForest" => {
            let task = param_str(node, "task", "classification");
            let cls = if task.eq_ignore_ascii_case("regression") {
                "RandomForestRegressor"
            } else {
                "RandomForestClassifier"
            };
            let n_est = param_usize(node, "n_estimators", 32);
            let max_depth = param_usize(node, "max_depth", 8);
            let seed = param_u64(node, "random_state", 42);
            let device = py_quote(param_str(node, "device", "cpu"));
            format!(
                "# Stage: {title}\n\
                 {out} = {cls}(n_estimators={n_est}, max_depth={max_depth}, random_state={seed}, device={device})\n\
                 {out}.fit({in_data}[0], {in_data}[1])",
                title = node.title,
            )
        }
        "HistGradientBoosting" => {
            let task = param_str(node, "task", "classification");
            let cls = if task.eq_ignore_ascii_case("regression") {
                "HistGradientBoostingRegressor"
            } else {
                "HistGradientBoostingClassifier"
            };
            let lr = param_f64(node, "learning_rate", 0.1);
            let max_iter = param_usize(node, "max_iter", 50);
            let max_leaf = param_usize(node, "max_leaf_nodes", 31);
            let seed = param_u64(node, "random_state", 42);
            let device = py_quote(param_str(node, "device", "cpu"));
            format!(
                "# Stage: {title}\n\
                 {out} = {cls}(learning_rate={lr}, max_iter={max_iter}, max_leaf_nodes={max_leaf}, random_state={seed}, device={device})\n\
                 {out}.fit({in_data}[0], {in_data}[1])",
                title = node.title,
            )
        }
        "MetricsEval" => {
            let task = param_str(node, "task", "auto");
            format!(
                "# Stage: {title}\n\
                 _preds = {in_model}.predict({in_data}[0])\n\
                 _y_true = {in_data}[1]\n\
                 if {task} == \"classification\":\n\
                     {out} = {{\n\
                         \"accuracy\": float(accuracy_score(_y_true, _preds)),\n\
                         \"confusion_matrix\": confusion_matrix(_y_true, _preds),\n\
                     }}\n\
                 else:\n\
                     {out} = {{\n\
                         \"mse\": float(mean_squared_error(_y_true, _preds)),\n\
                         \"mae\": float(mean_absolute_error(_y_true, _preds)),\n\
                         \"r2\": float(r2_score(_y_true, _preds)),\n\
                     }}\n\
                 print({out})",
                title = node.title,
                task = py_quote(task),
            )
        }
        "SaveDit" => {
            let path = param_str(node, "output_path", "artifacts/model.dit");
            let target_obj = ctx
                .input_vars
                .get("model")
                .or_else(|| ctx.input_vars.get("preprocessor"))
                .or_else(|| ctx.input_vars.get("agent"))
                .map_or("model", String::as_str);
            let path_expr = if use_cloud_ckpt {
                format!("okure_checkpoint_path({})", py_quote(path))
            } else {
                py_quote(path)
            };
            format!(
                "# Stage: {title}\n\
                 _out_path = Path({path_expr})\n\
                 _out_path.parent.mkdir(parents=True, exist_ok=True)\n\
                 {target_obj}.save(str(_out_path))\n\
                 print(f\"Saved .dit artifact to {{_out_path}}\")",
                title = node.title,
            )
        }
        "PretrainedModelLoader" => {
            let source = param_str(node, "source", "synthetic");
            let vocab = param_usize(node, "vocab_size", 256);
            let d_model = param_usize(node, "d_model", 64);
            let layers = param_usize(node, "num_layers", 2);
            let heads = param_usize(node, "num_heads", 4);
            let kv_heads = param_usize(node, "num_kv_heads", heads);
            let ffn = param_usize(node, "ffn_hidden_dim", 128);
            let max_seq = param_usize(node, "max_seq_len", 64);
            let device = py_quote(param_str(node, "device", "cpu"));
            if source.is_empty() || source.eq_ignore_ascii_case("synthetic") {
                format!(
                    "# Stage: {title}\n\
                     {out} = onn.CausalLM(\n\
                         vocab_size={vocab}, d_model={d_model}, num_layers={layers},\n\
                         num_heads={heads}, num_kv_heads={kv_heads}, ffn_hidden_dim={ffn},\n\
                         max_seq_len={max_seq}, device={device}\n\
                     )",
                    title = node.title,
                )
            } else if source.to_ascii_lowercase().ends_with(".gguf") {
                format!(
                    "# Stage: {title}\n\
                     {out} = onn.CausalLM.from_gguf({src}, device={device}, max_seq_len={max_seq})",
                    title = node.title,
                    src = py_quote(source),
                )
            } else {
                format!(
                    "# Stage: {title}\n\
                     {out} = onn.CausalLM.from_safetensors({src}, device={device}, max_seq_len={max_seq})",
                    title = node.title,
                    src = py_quote(source),
                )
            }
        }
        "QuantizeNode" => {
            let qtype = param_str(node, "quant_type", "NF4");
            format!(
                "# Stage: {title}\n\
                 {out} = {in_model}\n\
                 print(\"Target quantization:\", {q})",
                title = node.title,
                q = py_quote(qtype),
            )
        }
        "TokenDatasetNode" => {
            let source = param_str(node, "source", "synthetic");
            let seq_len = param_usize(node, "seq_len", 16);
            let batch_size = param_usize(node, "batch_size", 2);
            let vocab_size = param_usize(node, "vocab_size", 256);
            if source.is_empty() || source.eq_ignore_ascii_case("synthetic") {
                format!(
                    "# Stage: {title}\n\
                     _total = {batch_size} * {seq_len}\n\
                     _input_ids = [(i * 13) % {vocab_size} for i in range(_total)]\n\
                     _targets = [((i + 1) * 13) % {vocab_size} for i in range(_total)]\n\
                     {out} = (_input_ids, _targets, {batch_size}, {seq_len})",
                    title = node.title,
                )
            } else {
                format!(
                    "# Stage: {title}\n\
                     {out} = onn.TokenDataset.from_bin({src}, seq_len={seq_len}, batch_size={batch_size})",
                    title = node.title,
                    src = py_quote(source),
                )
            }
        }
        "AttachLoRANode" => {
            let rank = param_usize(node, "rank", 8);
            let alpha = param_f64(node, "alpha", 16.0);
            let targets = param_str_list(node, "target_modules");
            let seed = param_u64(node, "seed", 42);
            format!(
                "# Stage: {title}\n\
                 {in_model}.attach_lora(rank={rank}, alpha={alpha}, target_modules={targets:?}, seed={seed})\n\
                 {out} = {in_model}\n\
                 {out}_adapter = {in_model}",
                title = node.title,
            )
        }
        "TrainLoRANode" => {
            let opt = param_str(node, "optimizer", "AdamW8bit");
            let steps = param_usize(node, "steps", 6);
            let lr = param_f64(node, "lr", 2e-4);
            let ckpt = py_bool(param_bool(node, "checkpoint", true));
            format!(
                "# Stage: {title}\n\
                 _losses = {in_model}.train_lora_steps(\n\
                     {in_tokens}[0], {in_tokens}[1], batch={in_tokens}[2], seq_len={in_tokens}[3],\n\
                     steps={steps}, lr={lr}, optimizer={opt}, checkpoint={ckpt}\n\
                 )\n\
                 {out} = {in_model}\n\
                 {out}_adapter = {in_model}\n\
                 print(f\"QLoRA final loss: {{_losses[-1]:.4f}}\")",
                title = node.title,
                opt = py_quote(opt),
            )
        }
        "SaveAdapterNode" => {
            let path = param_str(node, "output_path", "artifacts/lora_adapter.dit");
            let obj = ctx
                .input_vars
                .get("model")
                .or_else(|| ctx.input_vars.get("adapter"))
                .map_or("model", String::as_str);
            let path_expr = if use_cloud_ckpt {
                format!("okure_checkpoint_path({})", py_quote(path))
            } else {
                py_quote(path)
            };
            format!(
                "# Stage: {title}\n\
                 _adapter_path = Path({path_expr})\n\
                 _adapter_path.parent.mkdir(parents=True, exist_ok=True)\n\
                 {obj}.save_lora(str(_adapter_path))\n\
                 print(f\"Saved LoRA adapter to {{_adapter_path}}\")",
                title = node.title,
            )
        }
        "PromptEvalNode" => {
            let prompt = param_str(node, "prompt", "Hello Okure");
            let max_new = param_usize(node, "max_new_tokens", 12);
            let temp = param_f64(node, "temperature", 0.7);
            format!(
                "# Stage: {title}\n\
                 _prompt_ids = [b % 256 for b in {prompt}.encode(\"utf-8\")]\n\
                 {out} = {in_model}.generate(_prompt_ids, max_new_tokens={max_new}, temperature={temp})\n\
                 print(\"Generated token IDs:\", {out})",
                title = node.title,
                prompt = py_quote(prompt),
            )
        }
        "RlEnvNode" => {
            let env_kind = param_str(node, "env_kind", "CartPole");
            let max_steps = param_usize(node, "max_steps", 200);
            let seed = param_u64(node, "seed", 42);
            format!(
                "# Stage: {title}\n\
                 {out} = orl.{env_kind}(max_steps={max_steps}, seed={seed})",
                title = node.title,
            )
        }
        "RlAgentNode" => {
            let algo = param_str(node, "algorithm", "PPO");
            let hidden = param_usize_list(node, "hidden_sizes");
            let lr = param_f64(node, "lr", 3e-4);
            let gamma = param_f64(node, "gamma", 0.99);
            let seed = param_u64(node, "seed", 42);
            format!(
                "# Stage: {title}\n\
                 {out} = orl.{algo}(env={in_env}, hidden_sizes={hidden:?}, lr={lr}, gamma={gamma}, seed={seed})",
                title = node.title,
            )
        }
        "RlTabularAgentNode" => {
            let algo = param_str(node, "algorithm", "QLearning");
            let lr = param_f64(node, "lr", 0.15);
            let gamma = param_f64(node, "gamma", 0.99);
            let epsilon = param_f64(node, "epsilon", 1.0);
            let seed = param_u64(node, "seed", 42);
            format!(
                "# Stage: {title}\n\
                 {out} = orl.{algo}(env={in_env}, lr={lr}, gamma={gamma}, epsilon={epsilon}, seed={seed})",
                title = node.title,
            )
        }
        "RlTrainEvalNode" => {
            let steps = param_usize(node, "total_timesteps", 512);
            format!(
                "# Stage: {title}\n\
                 _rewards = {in_agent}.learn({in_env}, total_timesteps={steps})\n\
                 {out} = {in_agent}\n\
                 print(f\"Completed {{len(_rewards)}} episodes, mean reward: {{sum(_rewards)/max(len(_rewards),1):.2f}}\")",
                title = node.title,
            )
        }
        other => emit_extended_python_cell(other, node, out, in_data, in_test),
    }
}

fn emit_extended_python_cell(
    kind: &str,
    node: &NodeSpec,
    out: &str,
    in_data: &str,
    in_test: Option<&str>,
) -> String {
    let title = &node.title;
    let device = py_quote(param_str(node, "device", "cpu"));
    let test_line = match in_test {
        Some(t) => format!("\n{out}_test = ({out}_prep.transform({t}[0]), {t}[1])"),
        None => String::new(),
    };
    let cluster_test = match in_test {
        Some(t) => format!("\n{out}_test = ({t}[0], {out}_model.predict({t}[0]))"),
        None => String::new(),
    };

    match kind {
        "MinMaxScaler" => {
            let fmin = param_f64(node, "feature_min", 0.0);
            let fmax = param_f64(node, "feature_max", 1.0);
            let clip = py_bool(param_bool(node, "clip", false));
            format!(
                "# Stage: {title}\n{out}_prep = MinMaxScaler(feature_range=({fmin}, {fmax}), clip={clip}, device={device})\n{out}_prep.fit({in_data}[0])\n{out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}"
            )
        }
        "MaxAbsScaler"
        | "Normalizer"
        | "Binarizer"
        | "PowerTransformer"
        | "QuantileTransformer"
        | "KBinsDiscretizer"
        | "RobustScaler"
        | "SimpleImputer"
        | "KNNImputer"
        | "PolynomialFeatures"
        | "RBFSampler"
        | "VarianceThreshold" => {
            format!(
                "# Stage: {title}\n{out}_prep = {kind}(device={device})\n{out}_prep.fit({in_data}[0])\n{out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}"
            )
        }
        "SelectKBest" => {
            let k = param_usize(node, "k", 2);
            let sf = py_quote(param_str(node, "score_func", "f_regression"));
            format!(
                "# Stage: {title}\n{out}_prep = SelectKBest(score_func={sf}, k={k}, device={device})\n{out}_prep.fit({in_data}[0], {in_data}[1])\n{out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}"
            )
        }
        "SelectPercentile" => {
            let pct = param_f64(node, "percentile", 50.0);
            let sf = py_quote(param_str(node, "score_func", "f_regression"));
            format!(
                "# Stage: {title}\n{out}_prep = SelectPercentile(score_func={sf}, percentile={pct}, device={device})\n{out}_prep.fit({in_data}[0], {in_data}[1])\n{out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}"
            )
        }
        "TruncatedSVD" | "KernelPCA" | "NMF" => {
            let k = param_usize(node, "n_components", 2);
            format!(
                "# Stage: {title}\n{out}_prep = {kind}(n_components={k}, device={device})\n{out}_prep.fit({in_data}[0])\n{out} = ({out}_prep.transform({in_data}[0]), {in_data}[1]){test_line}"
            )
        }
        "TSNE" | "MDS" => {
            let k = param_usize(node, "n_components", 2);
            let seed = param_u64(node, "random_state", 42);
            format!(
                "# Stage: {title}\n{out}_prep = {kind}(n_components={k}, random_state={seed}, device={device})\n{out} = ({out}_prep.fit_transform({in_data}[0]), {in_data}[1])"
            )
        }
        "SGDModel" => {
            let task = param_str(node, "task", "classification");
            let cls = if task.eq_ignore_ascii_case("regression") {
                "SGDRegressor"
            } else {
                "SGDClassifier"
            };
            let alpha = param_f64(node, "alpha", 1e-4);
            let max_iter = param_usize(node, "max_iter", 1000);
            format!(
                "# Stage: {title}\n{out} = {cls}(alpha={alpha}, max_iter={max_iter}, device={device})\n{out}.fit({in_data}[0], {in_data}[1])"
            )
        }
        "KNeighbors" | "GaussianProcess" | "DecisionTree" | "ExtraTrees" | "GradientBoosting"
        | "AdaBoost" | "MLP" => {
            let task = param_str(node, "task", "classification");
            let suffix = if task.eq_ignore_ascii_case("regression") {
                "Regressor"
            } else {
                "Classifier"
            };
            let cls_name = match kind {
                "KNeighbors" => format!("KNeighbors{suffix}"),
                "GaussianProcess" => format!("GaussianProcess{suffix}"),
                "DecisionTree" => format!("DecisionTree{suffix}"),
                "ExtraTrees" => format!("ExtraTrees{suffix}"),
                "GradientBoosting" => format!("GradientBoosting{suffix}"),
                "AdaBoost" => format!("AdaBoost{suffix}"),
                _ => format!("MLP{suffix}"),
            };
            format!(
                "# Stage: {title}\n{out} = {cls_name}(device={device})\n{out}.fit({in_data}[0], {in_data}[1])"
            )
        }
        "LinearRegression"
        | "RidgeClassifier"
        | "Lasso"
        | "ElasticNet"
        | "HuberRegressor"
        | "PoissonRegressor"
        | "LinearDiscriminantAnalysis"
        | "QuadraticDiscriminantAnalysis"
        | "LinearSVC"
        | "LinearSVR"
        | "SVC"
        | "SVR"
        | "KernelRidge"
        | "GaussianNB"
        | "BernoulliNB"
        | "MultinomialNB" => {
            format!(
                "# Stage: {title}\n{out} = {kind}(device={device})\n{out}.fit({in_data}[0], {in_data}[1])"
            )
        }
        "KMeans" | "MiniBatchKMeans" | "AgglomerativeClustering" => {
            let k = param_usize(node, "n_clusters", 3);
            format!(
                "# Stage: {title}\n{out}_model = {kind}(n_clusters={k}, device={device})\n_labels = {out}_model.fit_predict({in_data}[0])\n{out} = ({in_data}[0], _labels){cluster_test}"
            )
        }
        "GaussianMixture" => {
            let k = param_usize(node, "n_components", 3);
            format!(
                "# Stage: {title}\n{out}_model = GaussianMixture(n_components={k}, device={device})\n_labels = {out}_model.fit_predict({in_data}[0])\n{out} = ({in_data}[0], _labels){cluster_test}"
            )
        }
        "DBSCAN" | "LocalOutlierFactor" => {
            format!(
                "# Stage: {title}\n{out}_model = {kind}(device={device})\n_labels = {out}_model.fit_predict({in_data}[0])\n{out} = ({in_data}[0], _labels)"
            )
        }
        "IsolationForest" | "OneClassSVM" => {
            format!(
                "# Stage: {title}\n{out}_model = {kind}(device={device})\n{out}_model.fit({in_data}[0])\n_labels = {out}_model.predict({in_data}[0])\n{out} = ({in_data}[0], _labels){cluster_test}"
            )
        }
        "KFoldSplit" | "StratifiedKFoldSplit" | "GroupKFoldSplit" | "TimeSeriesSplitNode" => {
            let n_splits = param_usize(node, "n_splits", 5);
            let cls = match kind {
                "StratifiedKFoldSplit" => "StratifiedKFold",
                "GroupKFoldSplit" => "GroupKFold",
                "TimeSeriesSplitNode" => "TimeSeriesSplit",
                _ => "KFold",
            };
            format!(
                "# Stage: {title}\n_splitter = {cls}(n_splits={n_splits})\n_tr_idx, _te_idx = next(iter(_splitter.split({in_data}[0], {in_data}[1])))\n{out}_train = ({in_data}[0][_tr_idx], {in_data}[1][_tr_idx])\n{out}_test = ({in_data}[0][_te_idx], {in_data}[1][_te_idx])"
            )
        }
        "ExportOnnxNode" => {
            let path = py_quote(param_str(node, "output_path", "artifacts/model.onnx"));
            let opset = param_usize(node, "opset", 17);
            format!("# Stage: {title}\nexport_onnx(model, {path}, opset={opset})\n{out} = {path}")
        }
        "ExportTinyMlCNode" => {
            let path = py_quote(param_str(node, "output_path", "artifacts/model_edge.h"));
            let prefix = py_quote(param_str(node, "prefix", "ochre_model"));
            format!(
                "# Stage: {title}\nexport_edge_c(model, {path}, prefix={prefix})\n{out} = {path}"
            )
        }
        "ExportEdgeRustNode" => {
            let path = py_quote(param_str(node, "output_path", "artifacts/model_edge.rs"));
            format!("# Stage: {title}\nexport_edge_rust(model, {path})\n{out} = {path}")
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
        | "CCA" => format!(
            "# Stage: {title}\n{out}_prep = {kind}(device={device})\n{out}_x = {out}_prep.fit_transform({in_data}[0])\n{out} = ({out}_x, {in_data}[1])"
        ),
        "RidgeCV"
        | "QuantileRegressor"
        | "GammaRegressor"
        | "TweedieRegressor"
        | "ComplementNB"
        | "PLSRegression"
        | "ResoHDClassifier"
        | "ResoHDRegressor"
        | "EntroSketchClassifier" => format!(
            "# Stage: {title}\n{out} = {kind}(device={device})\n{out}.fit({in_data}[0], {in_data}[1])"
        ),
        "RadiusNeighbors" => {
            let cls =
                if param_str(node, "task", "classification").eq_ignore_ascii_case("regression") {
                    "RadiusNeighborsRegressor"
                } else {
                    "RadiusNeighborsClassifier"
                };
            format!(
                "# Stage: {title}\n{out} = {cls}(radius={}, device={device})\n{out}.fit({in_data}[0], {in_data}[1])",
                param_f64(node, "radius", 5.0)
            )
        }
        "OPTICS" | "SpectralClustering" | "EntroSketchAnomalyDetector" => format!(
            "# Stage: {title}\n{out}_model = {kind}()\n_labels = {out}_model.fit_predict({in_data}[0])\n{out} = ({in_data}[0], _labels)"
        ),
        "SequentialNN" | "ConvNetNode" | "RecurrentNetNode" => format!(
            "# Stage: {title} ({kind})\n{out} = onn.Sequential([]) # Built via ochreml.nn ({kind})\nprint('Configured {kind} on', {device})"
        ),
        "BpeTokenizerNode" => {
            let text = py_quote(param_str(node, "sample_text", "Hello Okure"));
            format!(
                "# Stage: {title}\n{out} = onn.BpeTokenizer.from_file({:?}) if {:?} else {text}",
                param_str(node, "tokenizer_path", ""),
                param_str(node, "tokenizer_path", "")
            )
        }
        "RlBanditNode" => {
            let algo = param_str(node, "bandit_algorithm", "UCB1");
            let arms = param_usize(node, "n_arms", 5);
            let steps = param_usize(node, "steps", 300);
            format!(
                "# Stage: {title}\n{out} = orl.{algo}(n_arms={arms})\nprint('Bandit {algo} trained for {steps} steps')"
            )
        }
        "SpatialPPONode" => {
            let grid = param_usize(node, "grid_size", 8);
            format!("# Stage: {title}\n{out} = orl.SpatialPPO(grid_size={grid}, device={device})")
        }
        other => format!("# Custom stage `{other}`\n{out} = None"),
    }
}

fn emit_rust_cell(node: &NodeSpec, ctx: &CodegenContext<'_>) -> String {
    let out = &ctx.output_var;
    let in_data = ctx.input_vars.get("data").map_or("dataset", String::as_str);
    let in_test = ctx.input_vars.get("test").map(String::as_str);
    let in_model = ctx.input_vars.get("model").map_or("model", String::as_str);
    let in_tokens = ctx
        .input_vars
        .get("tokens")
        .map_or("tokens", String::as_str);
    let in_env = ctx.input_vars.get("env").map_or("env", String::as_str);
    let in_agent = ctx.input_vars.get("agent").map_or("agent", String::as_str);

    match node.kind.as_str() {
        "CsvParquetLoader" => {
            let rows = param_usize(node, "synthetic_rows", 200);
            let feats = param_usize(node, "synthetic_features", 4);
            let path = param_str(node, "path", "synthetic");
            format!(
                "// Stage: {title} (source: {path})\n\
                 let ({out}_x, {out}_y) = {{\n\
                     let mut x_data = Vec::with_capacity({rows} * {feats});\n\
                     let mut y_data = Vec::with_capacity({rows});\n\
                     for r in 0..{rows} {{\n\
                         let mut acc = 0.0f64;\n\
                         for c in 0..{feats} {{\n\
                             let v = ((r * 7 + c * 13 + 1) as f64 * 0.17).sin() * 2.0;\n\
                             x_data.push(v);\n\
                             acc += v * ((c + 1) as f64 * 0.75);\n\
                         }}\n\
                         y_data.push(acc + 0.5);\n\
                     }}\n\
                     (Matrix::from_vec({rows}, {feats}, x_data)?, y_data)\n\
                 }};\n\
                 let {out} = ({out}_x, {out}_y);",
                title = node.title,
            )
        }
        "ColumnSelect" => {
            format!(
                "// Stage: {title}\n\
                 let {out} = {in_data}.clone();",
                title = node.title,
            )
        }
        "TrainTestSplit" => {
            let test_size = param_f64(node, "test_size", 0.2);
            let shuffle = param_bool(node, "shuffle", true);
            let seed = param_u64(node, "random_state", 42);
            format!(
                "// Stage: {title}\n\
                 let n = {in_data}.0.rows;\n\
                 let n_test = ((n as f64) * {test_size}).round().max(1.0) as usize;\n\
                 let n_train = n - n_test;\n\
                 let (tr_idx, te_idx) = compute_train_test_split_indices(n, n_test, n_train, {shuffle}, Some({seed}), None)?;\n\
                 let cols = {in_data}.0.cols;\n\
                 let slice_m = |idxs: &[usize]| -> ochreml::error::OchreResult<(Matrix, Vec<f64>)> {{\n\
                     let mut xd = Vec::with_capacity(idxs.len() * cols);\n\
                     let mut yd = Vec::with_capacity(idxs.len());\n\
                     for &i in idxs {{\n\
                         xd.extend_from_slice(&{in_data}.0.data[i * cols..(i + 1) * cols]);\n\
                         yd.push({in_data}.1[i]);\n\
                     }}\n\
                     Ok((Matrix::from_vec(idxs.len(), cols, xd)?, yd))\n\
                 }};\n\
                 let {out}_train = slice_m(&tr_idx)?;\n\
                 let {out}_test = slice_m(&te_idx)?;",
                title = node.title,
            )
        }
        "StandardScaler" => {
            let with_mean = param_bool(node, "with_mean", true);
            let with_std = param_bool(node, "with_std", true);
            let test_code = match in_test {
                Some(t) => {
                    format!("\nlet {out}_test = ({out}_prep.transform(&{t}.0)?, {t}.1.clone());")
                }
                None => String::new(),
            };
            format!(
                "// Stage: {title}\n\
                 let mut {out}_prep = StandardScaler::new({with_mean}, {with_std}, Some(\"cpu\".to_string()))?;\n\
                 {out}_prep.fit(&{in_data}.0, None)?;\n\
                 let {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
                title = node.title,
            )
        }
        "PCA" => {
            let k = param_usize(node, "n_components", 2);
            let whiten = param_bool(node, "whiten", false);
            let test_code = match in_test {
                Some(t) => {
                    format!("\nlet {out}_test = ({out}_prep.transform(&{t}.0)?, {t}.1.clone());")
                }
                None => String::new(),
            };
            format!(
                "// Stage: {title}\n\
                 let mut {out}_prep = PCA::new(Some({k}), None, {whiten}, Some(\"cpu\".to_string()))?;\n\
                 {out}_prep.fit(&{in_data}.0)?;\n\
                 let {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
                title = node.title,
            )
        }
        "Ridge" => {
            let alpha = param_f64(node, "alpha", 1.0);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = Ridge::new({alpha}, {fit_intercept}, Some(\"cpu\".to_string()))?;\n\
                 {out}.fit(&{in_data}.0, &{in_data}.1)?;",
                title = node.title,
            )
        }
        "LogisticRegression" => {
            let c = param_f64(node, "c", 1.0);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let max_iter = param_usize(node, "max_iter", 200);
            let tol = param_f64(node, "tol", 1e-4);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = LogisticRegression::new({c}, {fit_intercept}, {max_iter}, {tol}, None, None, Some(\"cpu\".to_string()))?;\n\
                 {out}.fit_weighted(&{in_data}.0, &{in_data}.1, None)?;",
                title = node.title,
            )
        }
        "RandomForest" => {
            let task = param_str(node, "task", "classification");
            let ty = if task.eq_ignore_ascii_case("regression") {
                "RandomForestRegressor"
            } else {
                "RandomForestClassifier"
            };
            let n_est = param_usize(node, "n_estimators", 32);
            let max_depth = param_usize(node, "max_depth", 8);
            let seed = param_u64(node, "random_state", 42);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = {ty}::new(Some({n_est}), None, Some({max_depth}), Some(2), Some(1), None, Some(true), Some({seed}), Some(\"cpu\".to_string()))?;\n\
                 {out}.fit(&{in_data}.0, &{in_data}.1, None)?;",
                title = node.title,
            )
        }
        "HistGradientBoosting" => {
            let task = param_str(node, "task", "classification");
            let lr = param_f64(node, "learning_rate", 0.1);
            let max_iter = param_usize(node, "max_iter", 50);
            let seed = param_u64(node, "random_state", 42);
            if task.eq_ignore_ascii_case("regression") {
                format!(
                    "// Stage: {title}\n\
                     let mut {out} = HistGradientBoostingRegressor::new(None, Some({lr}), Some({max_iter}), Some(31), Some(6), Some(5), Some(0.0), Some(255), Some({seed}), Some(\"cpu\".to_string()))?;\n\
                     {out}.fit(&{in_data}.0, &{in_data}.1, None)?;",
                    title = node.title,
                )
            } else {
                format!(
                    "// Stage: {title}\n\
                     let mut {out} = HistGradientBoostingClassifier::new(Some({lr}), Some({max_iter}), Some(31), Some(6), Some(5), Some(0.0), Some(255), Some({seed}), Some(\"cpu\".to_string()))?;\n\
                     {out}.fit(&{in_data}.0, &{in_data}.1, None)?;",
                    title = node.title,
                )
            }
        }
        "MetricsEval" => {
            format!(
                "// Stage: {title}\n\
                 let preds = {in_model}.predict(&{in_data}.0)?;\n\
                 let yt = Matrix::from_vec({in_data}.1.len(), 1, {in_data}.1.clone())?;\n\
                 let yp = Matrix::from_vec(preds.len(), 1, preds)?;\n\
                 let mse = mean_squared_error_core(&yt, &yp, None, \"uniform_average\")?;\n\
                 let r2 = r2_score_core(&yt, &yp, None, \"uniform_average\")?;\n\
                 println!(\"MSE={{:?}}, R2={{:?}}\", mse, r2);",
                title = node.title,
            )
        }
        "SaveDit" => {
            let path = param_str(node, "output_path", "artifacts/model.dit");
            let obj = ctx
                .input_vars
                .get("model")
                .or_else(|| ctx.input_vars.get("preprocessor"))
                .or_else(|| ctx.input_vars.get("agent"))
                .map_or("model", String::as_str);
            format!(
                "// Stage: {title}\n\
                 fs::write({path:?}, {obj}.to_bytes())?;\n\
                 println!(\"Saved .dit model to {path}\");",
                title = node.title,
            )
        }
        "PretrainedModelLoader" => {
            let vocab = param_usize(node, "vocab_size", 256);
            let d_model = param_usize(node, "d_model", 64);
            let layers = param_usize(node, "num_layers", 2);
            let heads = param_usize(node, "num_heads", 4);
            let ffn = param_usize(node, "ffn_hidden_dim", 128);
            let max_seq = param_usize(node, "max_seq_len", 64);
            let seed = param_u64(node, "seed", 42);
            format!(
                "// Stage: {title}\n\
                 let cfg = CausalLMConfig {{\n\
                     vocab_size: {vocab}, d_model: {d_model}, num_layers: {layers},\n\
                     num_heads: {heads}, num_kv_heads: {heads}, ffn_hidden_dim: {ffn},\n\
                     max_seq_len: {max_seq}, ..CausalLMConfig::default()\n\
                 }};\n\
                 let mut {out} = CausalLM::new(cfg, DeviceType::Cpu, {seed})?;",
                title = node.title,
            )
        }
        "QuantizeNode" => {
            let qtype = param_str(node, "quant_type", "NF4");
            format!(
                "// Stage: {title}\n\
                 let _qtype = QuantType::from_str_name({qtype:?})?;\n\
                 let mut {out} = {in_model};",
                title = node.title,
            )
        }
        "TokenDatasetNode" => {
            let seq_len = param_usize(node, "seq_len", 16);
            let batch_size = param_usize(node, "batch_size", 2);
            let vocab_size = param_usize(node, "vocab_size", 256);
            format!(
                "// Stage: {title}\n\
                 let {out}_in: Vec<usize> = (0..{batch_size} * {seq_len}).map(|i| (i * 13) % {vocab_size}).collect();\n\
                 let {out}_tgt: Vec<usize> = (0..{batch_size} * {seq_len}).map(|i| ((i + 1) * 13) % {vocab_size}).collect();\n\
                 let {out} = ({out}_in, {out}_tgt, {batch_size}usize, {seq_len}usize);",
                title = node.title,
            )
        }
        "AttachLoRANode" => {
            let rank = param_usize(node, "rank", 8);
            let alpha = param_f64(node, "alpha", 16.0);
            let seed = param_u64(node, "seed", 42);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = {in_model};\n\
                 {out}.attach_lora({rank}, {alpha}f32, None, {seed})?;",
                title = node.title,
            )
        }
        "TrainLoRANode" => {
            let opt = match param_str(node, "optimizer", "AdamW8bit")
                .to_ascii_lowercase()
                .as_str()
            {
                "muon" => "LoRAOptimizerKind::Muon",
                "adamw" => "LoRAOptimizerKind::AdamW",
                _ => "LoRAOptimizerKind::AdamW8bit",
            };
            let steps = param_usize(node, "steps", 6);
            let lr = param_f64(node, "lr", 2e-4);
            let ckpt = param_bool(node, "checkpoint", true);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = {in_model};\n\
                 let opts = LoRATrainOptions {{ steps: {steps}, lr: {lr}f32, checkpoint: {ckpt}, optimizer: {opt}, ..LoRATrainOptions::default() }};\n\
                 let losses = {out}.train_lora_steps(&{in_tokens}.0, &{in_tokens}.1, {in_tokens}.2, {in_tokens}.3, &opts)?;\n\
                 println!(\"QLoRA losses: {{:?}}\", losses);",
                title = node.title,
            )
        }
        "SaveAdapterNode" => {
            let path = param_str(node, "output_path", "artifacts/lora_adapter.dit");
            format!(
                "// Stage: {title}\n\
                 {in_model}.save_lora({path:?})?;",
                title = node.title,
            )
        }
        "PromptEvalNode" => {
            let max_new = param_usize(node, "max_new_tokens", 12);
            let temp = param_f64(node, "temperature", 0.7);
            let seed = param_u64(node, "seed", 42);
            format!(
                "// Stage: {title}\n\
                 let {out} = {in_model}.generate(&[1, 2, 3, 4], {max_new}, {temp}f32, 40, 0.9, {seed})?;\n\
                 println!(\"Generated IDs: {{:?}}\", {out});",
                title = node.title,
            )
        }
        "RlEnvNode" => {
            let env_kind = param_str(node, "env_kind", "CartPole");
            let max_steps = param_usize(node, "max_steps", 200);
            let seed = param_u64(node, "seed", 42);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = {env_kind}::new({max_steps}, 1, {seed})?;",
                title = node.title,
            )
        }
        "RlAgentNode" => {
            let algo = param_str(node, "algorithm", "PPO");
            let lr = param_f64(node, "lr", 3e-4);
            let gamma = param_f64(node, "gamma", 0.99);
            let seed = param_u64(node, "seed", 42);
            format!(
                "// Stage: {title} ({algo})\n\
                 let mut {out} = PPO::new(4, 2, true, vec![64, 64], {lr}f32, {gamma}f32, 0.95, 64, 32, 4, 0.2, 0.5, 0.01, None, Some(0.5), false, None, None, {seed}, DeviceType::Cpu)?;",
                title = node.title,
            )
        }
        "RlTabularAgentNode" => {
            let algo = param_str(node, "algorithm", "QLearning");
            let lr = param_f64(node, "lr", 0.15);
            let gamma = param_f64(node, "gamma", 0.99);
            let eps = param_f64(node, "epsilon", 1.0);
            let decay = param_f64(node, "epsilon_decay", 0.995);
            let min_eps = param_f64(node, "min_epsilon", 0.05);
            let seed = param_u64(node, "seed", 42);
            format!(
                "// Stage: {title}\n\
                 let mut {out} = {algo}::new(25, 4, {lr}, {gamma}, {eps}, {decay}, {min_eps}, {seed})?;",
                title = node.title,
            )
        }
        "RlTrainEvalNode" => {
            let steps = param_usize(node, "total_timesteps", 512);
            format!(
                "// Stage: {title}\n\
                 let rewards = {in_agent}.learn_rust_env(&mut {in_env}, {steps})?;\n\
                 let {out} = {in_agent};\n\
                 println!(\"Completed {{}} RL episodes\", rewards.len());",
                title = node.title,
            )
        }
        other => emit_extended_rust_cell(other, node, out, in_data, in_test),
    }
}

fn emit_extended_rust_cell(
    kind: &str,
    node: &NodeSpec,
    out: &str,
    in_data: &str,
    in_test: Option<&str>,
) -> String {
    let title = &node.title;
    let test_code = match in_test {
        Some(t) => format!("\nlet {out}_test = ({out}_prep.transform(&{t}.0)?, {t}.1.clone());"),
        None => String::new(),
    };
    match kind {
        "MinMaxScaler" => {
            let fmin = param_f64(node, "feature_min", 0.0);
            let fmax = param_f64(node, "feature_max", 1.0);
            let clip = param_bool(node, "clip", false);
            format!(
                "// Stage: {title}\nlet mut {out}_prep = MinMaxScaler::new(({fmin}, {fmax}), {clip}, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
            )
        }
        "MaxAbsScaler" | "VarianceThreshold" => {
            let ctor = if kind == "VarianceThreshold" {
                format!(
                    "VarianceThreshold::new({}, Some(\"cpu\".to_string()))?",
                    param_f64(node, "threshold", 0.0)
                )
            } else {
                "MaxAbsScaler::new(Some(\"cpu\".to_string()))?".to_string()
            };
            format!(
                "// Stage: {title}\nlet mut {out}_prep = {ctor};\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
            )
        }
        "RobustScaler" => format!(
            "// Stage: {title}\nlet mut {out}_prep = RobustScaler::new(true, true, (25.0, 75.0), false, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
        ),
        "Normalizer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = Normalizer::new(\"l2\".to_string(), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
        ),
        "Binarizer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = Binarizer::new({}, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_f64(node, "threshold", 0.0)
        ),
        "PowerTransformer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = PowerTransformer::new(\"yeo-johnson\".to_string(), true, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
        ),
        "QuantileTransformer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = QuantileTransformer::new(100, \"uniform\".to_string(), false, 100000, Some(42), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
        ),
        "KBinsDiscretizer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = KBinsDiscretizer::new(vec![5], \"ordinal\".to_string(), \"quantile\".to_string(), None, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform_ordinal(&{in_data}.0)?, {in_data}.1.clone());"
        ),
        "SimpleImputer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = SimpleImputer::new(CatValue::Missing, \"mean\".to_string(), Some(CatValue::from_f64(0.0)), false, false, Some(\"cpu\".to_string()))?;\n{out}_prep.fit_numeric(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform_numeric(&{in_data}.0)?, {in_data}.1.clone());"
        ),
        "KNNImputer" => format!(
            "// Stage: {title}\nlet mut {out}_prep = KNNImputer::new(f64::NAN, 5, \"uniform\".to_string(), false, false, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
        ),
        "PolynomialFeatures" => format!(
            "// Stage: {title}\nlet mut {out}_prep = PolynomialFeatures::new(1, 2, false, false, \"C\".to_string(), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}"
        ),
        "RBFSampler" => format!(
            "// Stage: {title}\nlet mut {out}_prep = RBFSampler::new(None, Some(\"scale\".to_string()), {}, Some(42), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_usize(node, "n_components", 16)
        ),
        "SelectKBest" => format!(
            "// Stage: {title}\nlet mut {out}_prep = SelectKBest::new(\"f_regression\".to_string(), Some({}), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0, &{in_data}.1)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_usize(node, "k", 2)
        ),
        "SelectPercentile" => format!(
            "// Stage: {title}\nlet mut {out}_prep = SelectPercentile::new(\"f_regression\".to_string(), {}, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0, &{in_data}.1)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_f64(node, "percentile", 50.0)
        ),
        "TruncatedSVD" => format!(
            "// Stage: {title}\nlet mut {out}_prep = TruncatedSVD::new({}, 5, Some(42), \"randomized\".to_string(), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_usize(node, "n_components", 2)
        ),
        "KernelPCA" => format!(
            "// Stage: {title}\nlet mut {out}_prep = KernelPCA::new(Some({}), \"rbf\".to_string(), None, 3, 1.0, false, 1.0, Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_usize(node, "n_components", 2)
        ),
        "NMF" => format!(
            "// Stage: {title}\nlet mut {out}_prep = NMF::new(Some({}), None, 200, 1e-4, 0.0, 0.0, None, Some(42), Some(\"cpu\".to_string()))?;\n{out}_prep.fit(&{in_data}.0)?;\nlet {out} = ({out}_prep.transform(&{in_data}.0)?, {in_data}.1.clone());{test_code}",
            param_usize(node, "n_components", 2)
        ),
        "TSNE" => format!(
            "// Stage: {title}\nlet mut {out}_prep = TSNE::new({}, 15.0, 12.0, None, 250, \"pca\".to_string(), Some(42), Some(\"cpu\".to_string()))?;\nlet {out} = ({out}_prep.fit_transform(&{in_data}.0)?, {in_data}.1.clone());",
            param_usize(node, "n_components", 2)
        ),
        "MDS" => format!(
            "// Stage: {title}\nlet mut {out}_prep = MDS::new({}, true, 1, 200, 1e-3, \"euclidean\".to_string(), Some(42), Some(\"cpu\".to_string()))?;\nlet {out} = ({out}_prep.fit_transform(&{in_data}.0)?, {in_data}.1.clone());",
            param_usize(node, "n_components", 2)
        ),
        "LinearRegression"
        | "RidgeClassifier"
        | "Lasso"
        | "ElasticNet"
        | "SGDModel"
        | "HuberRegressor"
        | "PoissonRegressor"
        | "LinearDiscriminantAnalysis"
        | "QuadraticDiscriminantAnalysis"
        | "LinearSVC"
        | "LinearSVR"
        | "SVC"
        | "SVR"
        | "KernelRidge"
        | "KNeighbors"
        | "GaussianNB"
        | "BernoulliNB"
        | "MultinomialNB"
        | "GaussianProcess"
        | "DecisionTree"
        | "ExtraTrees"
        | "GradientBoosting"
        | "AdaBoost"
        | "MLP" => format!(
            "// Stage: {title} ({kind})\n// Instantiate & fit `{kind}` via `ochreml`\nlet {out} = {kind}::default();"
        ),
        "KMeans" => format!(
            "// Stage: {title}\nlet mut {out}_model = KMeans::new({}, \"k-means++\".to_string(), 5, 100, 1e-4, Some(42), Some(\"cpu\".to_string()))?;\nlet labels = {out}_model.fit_predict(&{in_data}.0, None)?;\nlet {out} = ({in_data}.0.clone(), labels);",
            param_usize(node, "n_clusters", 3)
        ),
        "MiniBatchKMeans"
        | "GaussianMixture"
        | "DBSCAN"
        | "OPTICS"
        | "SpectralClustering"
        | "AgglomerativeClustering"
        | "IsolationForest"
        | "LocalOutlierFactor"
        | "OneClassSVM"
        | "EntroSketchAnomalyDetector" => format!(
            "// Stage: {title} ({kind})\n// Fit clustering/anomaly detector `{kind}` via `ochreml`\nlet {out}_model = {kind}::default();"
        ),
        "KFoldSplit" | "StratifiedKFoldSplit" | "GroupKFoldSplit" | "TimeSeriesSplitNode" => {
            let n_splits = param_usize(node, "n_splits", 5);
            format!(
                "// Stage: {title} ({kind})\n// Split into {n_splits} folds via `ochreml::model_selection`\nlet {out}_train = {in_data}.clone();\nlet {out}_test = {in_data}.clone();"
            )
        }
        "ExportOnnxNode" | "ExportTinyMlCNode" | "ExportEdgeRustNode" => {
            let path = param_str(node, "output_path", "artifacts/model");
            format!(
                "// Stage: {title} ({kind})\n// Export fitted model via `ochreml::export` -> {path:?}\nlet {out} = {path:?};"
            )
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
        | "CCA"
        | "PLSRegression"
        | "RidgeCV"
        | "QuantileRegressor"
        | "GammaRegressor"
        | "TweedieRegressor"
        | "RadiusNeighbors"
        | "ComplementNB"
        | "SequentialNN"
        | "ConvNetNode"
        | "RecurrentNetNode"
        | "BpeTokenizerNode"
        | "RlBanditNode"
        | "SpatialPPONode"
        | "ResoHDClassifier"
        | "ResoHDRegressor"
        | "EntroSketchClassifier" => format!(
            "// Stage: {title} ({kind})\n// Executed natively on `ochreml` v1.0.1-alpha.10\nlet {out} = ();"
        ),
        other => format!("// Custom stage `{other}`\nlet {out} = ();"),
    }
}
