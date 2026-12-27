//! Built-in node catalog and starter DAG templates for Okure visual pipelines.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use okure_core::canvas::{CanvasGraph, NodeCategory, NodeId, NodeSpec, PortSpec, PortType};

/// Template describing a palette node in [`NodeCatalog`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTemplate {
    pub kind: String,
    pub title: String,
    pub group: String,
    pub category: NodeCategory,
    pub description: String,
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<PortSpec>,
    pub default_params: Map<String, Value>,
}

impl NodeTemplate {
    /// Instantiates a fresh [`NodeSpec`] with a unique [`NodeId`] at `position`.
    pub fn instantiate(&self, position: [f32; 2]) -> NodeSpec {
        NodeSpec {
            id: NodeId::new(),
            kind: self.kind.clone(),
            title: self.title.clone(),
            category: self.category,
            position,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            params: self.default_params.clone(),
        }
    }
}

/// Registry of all built-in Okure visual ML, LLM/QLoRA, and RL node templates.
#[derive(Debug, Clone)]
pub struct NodeCatalog {
    templates: Vec<NodeTemplate>,
}

impl Default for NodeCatalog {
    fn default() -> Self {
        Self::builtin()
    }
}

fn prep_tpl(
    kind: &str,
    title: &str,
    group: &str,
    prep_label: &str,
    description: &str,
    params: &[(&str, Value)],
) -> NodeTemplate {
    NodeTemplate {
        kind: kind.to_string(),
        title: title.to_string(),
        group: group.to_string(),
        category: NodeCategory::ClassicalMl,
        description: description.to_string(),
        inputs: vec![
            PortSpec::input("data", "Train Dataset", PortType::Dataset, true),
            PortSpec::input("test", "Test Dataset", PortType::Dataset, false),
        ],
        outputs: vec![
            PortSpec::output("data", "Transformed Train", PortType::Dataset),
            PortSpec::output("test", "Transformed Test", PortType::Dataset),
            PortSpec::output("preprocessor", prep_label, PortType::Preprocessor),
        ],
        default_params: params_map(params),
    }
}

fn supervised_tpl(
    kind: &str,
    title: &str,
    group: &str,
    description: &str,
    params: &[(&str, Value)],
) -> NodeTemplate {
    NodeTemplate {
        kind: kind.to_string(),
        title: title.to_string(),
        group: group.to_string(),
        category: NodeCategory::ClassicalMl,
        description: description.to_string(),
        inputs: vec![PortSpec::input(
            "data",
            "Train Dataset",
            PortType::Dataset,
            true,
        )],
        outputs: vec![PortSpec::output("model", "Model", PortType::Model)],
        default_params: params_map(params),
    }
}

fn cluster_tpl(
    kind: &str,
    title: &str,
    description: &str,
    params: &[(&str, Value)],
) -> NodeTemplate {
    NodeTemplate {
        kind: kind.to_string(),
        title: title.to_string(),
        group: "Clustering & Anomaly".to_string(),
        category: NodeCategory::ClassicalMl,
        description: description.to_string(),
        inputs: vec![
            PortSpec::input("data", "Dataset", PortType::Dataset, true),
            PortSpec::input("test", "Test Dataset", PortType::Dataset, false),
        ],
        outputs: vec![
            PortSpec::output("data", "Labeled Dataset", PortType::Dataset),
            PortSpec::output("model", "Model", PortType::Model),
            PortSpec::output("metrics", "Cluster Metrics", PortType::Metrics),
        ],
        default_params: params_map(params),
    }
}

impl NodeCatalog {
    /// Constructs the built-in catalog covering OchreML's Classical ML, Preprocessing, Decomposition,
    /// Clustering, Neural Network, LLM/QLoRA, and Reinforcement Learning modules.
    pub fn builtin() -> Self {
        const G_DATA: &str = "Data, Split & Eval";
        const G_PREP: &str = "Preprocessing & Scaling";
        const G_FEAT: &str = "Imputation & Features";
        const G_ENC: &str = "Encoders & Text";
        const G_DEC: &str = "Decomposition & Manifold";
        const G_LIN: &str = "Linear, Sparse & GLM";
        const G_SVM: &str = "SVM & Kernel Models";
        const G_NB: &str = "Neighbors, NB & GP";
        const G_TREE: &str = "Trees & Ensembles";
        const G_NN: &str = "Neural Nets & LLM";
        const G_RL: &str = "Reinforcement Learning";
        const G_EXP: &str = "Experimental";

        let templates = vec![
            // =================================================================
            // 1. Data, Split & Eval (5)
            // =================================================================
            NodeTemplate {
                kind: "CsvParquetLoader".to_string(),
                title: "CSV / Parquet Loader".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::Io,
                description: "Loads tabular numeric data from CSV, Parquet, or synthetic generator.".to_string(),
                inputs: vec![],
                outputs: vec![PortSpec::output("data", "Dataset", PortType::Dataset)],
                default_params: params_map(&[
                    ("path", json!("synthetic")),
                    ("format", json!("auto")),
                    ("has_header", json!(true)),
                    ("delimiter", json!(",")),
                    ("target_column", json!("target")),
                    ("synthetic_rows", json!(200)),
                    ("synthetic_features", json!(4)),
                    ("synthetic_task", json!("regression")),
                ]),
            },
            NodeTemplate {
                kind: "ColumnSelect".to_string(),
                title: "Column Select".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Selects feature and target columns from a tabular Dataset.".to_string(),
                inputs: vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                outputs: vec![PortSpec::output("data", "Dataset", PortType::Dataset)],
                default_params: params_map(&[
                    ("feature_columns", json!([])),
                    ("target_column", json!("target")),
                    ("drop_columns", json!([])),
                ]),
            },
            NodeTemplate {
                kind: "TrainTestSplit".to_string(),
                title: "Train / Test Split".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Splits a Dataset into reproducible training and evaluation partitions.".to_string(),
                inputs: vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("train", "Train Dataset", PortType::Dataset),
                    PortSpec::output("test", "Test Dataset", PortType::Dataset),
                ],
                default_params: params_map(&[
                    ("test_size", json!(0.2)),
                    ("shuffle", json!(true)),
                    ("random_state", json!(42)),
                    ("stratify", json!(false)),
                ]),
            },
            NodeTemplate {
                kind: "MetricsEval".to_string(),
                title: "Metrics Eval".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Evaluates a fitted model on held-out data with ochreml::metrics.".to_string(),
                inputs: vec![
                    PortSpec::input("model", "Model", PortType::Model, true),
                    PortSpec::input("data", "Eval Dataset", PortType::Dataset, true),
                ],
                outputs: vec![PortSpec::output("metrics", "Metrics", PortType::Metrics)],
                default_params: params_map(&[("task", json!("auto"))]),
            },
            NodeTemplate {
                kind: "SaveDit".to_string(),
                title: "Save .dit".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::Io,
                description: "Serializes a fitted model, preprocessor, or RL agent to OchreML .dit format.".to_string(),
                inputs: vec![
                    PortSpec::input("model", "Model", PortType::Model, false),
                    PortSpec::input("preprocessor", "Preprocessor", PortType::Preprocessor, false),
                    PortSpec::input("agent", "RL Agent", PortType::RlAgent, false),
                ],
                outputs: vec![],
                default_params: params_map(&[("output_path", json!("artifacts/model.dit"))]),
            },
            NodeTemplate {
                kind: "KFoldSplit".to_string(),
                title: "K-Fold Split".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Splits a Dataset into k cross-validation folds and emits fold_index train/test.".to_string(),
                inputs: vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("train", "Train Fold", PortType::Dataset),
                    PortSpec::output("test", "Val Fold", PortType::Dataset),
                ],
                default_params: params_map(&[
                    ("n_splits", json!(5)),
                    ("fold_index", json!(0)),
                    ("shuffle", json!(true)),
                    ("random_state", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "StratifiedKFoldSplit".to_string(),
                title: "Stratified K-Fold".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Stratified k-fold splitter preserving class proportions across folds.".to_string(),
                inputs: vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("train", "Train Fold", PortType::Dataset),
                    PortSpec::output("test", "Val Fold", PortType::Dataset),
                ],
                default_params: params_map(&[
                    ("n_splits", json!(5)),
                    ("fold_index", json!(0)),
                    ("shuffle", json!(true)),
                    ("random_state", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "GroupKFoldSplit".to_string(),
                title: "Group K-Fold".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Group-aware k-fold splitter keeping samples with the same group together.".to_string(),
                inputs: vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("train", "Train Fold", PortType::Dataset),
                    PortSpec::output("test", "Val Fold", PortType::Dataset),
                ],
                default_params: params_map(&[
                    ("n_splits", json!(5)),
                    ("fold_index", json!(0)),
                    ("group_col", json!(0)),
                ]),
            },
            NodeTemplate {
                kind: "TimeSeriesSplitNode".to_string(),
                title: "Time Series Split".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Expanding-window chronological split for time-series forecasting.".to_string(),
                inputs: vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("train", "Train Window", PortType::Dataset),
                    PortSpec::output("test", "Test Window", PortType::Dataset),
                ],
                default_params: params_map(&[
                    ("n_splits", json!(5)),
                    ("fold_index", json!(0)),
                    ("gap", json!(0)),
                ]),
            },
            NodeTemplate {
                kind: "ExportOnnxNode".to_string(),
                title: "Export ONNX".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::Io,
                description: "Exports a fitted ochreml model directly to validated pure-Rust ONNX protobuf.".to_string(),
                inputs: vec![PortSpec::input("model", "Model", PortType::Model, true)],
                outputs: vec![PortSpec::output("metrics", "Export Report", PortType::Metrics)],
                default_params: params_map(&[
                    ("output_path", json!("artifacts/model.onnx")),
                    ("opset", json!(17)),
                ]),
            },
            NodeTemplate {
                kind: "ExportTinyMlCNode".to_string(),
                title: "Export TinyML C99".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::Io,
                description: "Generates zero-dependency C99 header inference code for MCUs and edge devices.".to_string(),
                inputs: vec![PortSpec::input("model", "Model", PortType::Model, true)],
                outputs: vec![PortSpec::output("metrics", "Export Report", PortType::Metrics)],
                default_params: params_map(&[
                    ("output_path", json!("artifacts/model_edge.h")),
                    ("prefix", json!("ochre_model")),
                ]),
            },
            NodeTemplate {
                kind: "ExportEdgeRustNode".to_string(),
                title: "Export no_std Rust".to_string(),
                group: G_DATA.to_string(),
                category: NodeCategory::Io,
                description: "Generates standalone #![no_std] Rust inference source for embedded targets.".to_string(),
                inputs: vec![PortSpec::input("model", "Model", PortType::Model, true)],
                outputs: vec![PortSpec::output("metrics", "Export Report", PortType::Metrics)],
                default_params: params_map(&[("output_path", json!("artifacts/model_edge.rs"))]),
            },

            // =================================================================
            // 2. Preprocessing & Scaling (9)
            // =================================================================
            prep_tpl(
                "StandardScaler",
                "Standard Scaler",
                G_PREP,
                "Scaler",
                "Standardizes features by removing the mean and scaling to unit variance.",
                &[("with_mean", json!(true)), ("with_std", json!(true)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "MinMaxScaler",
                "MinMax Scaler",
                G_PREP,
                "MinMaxScaler",
                "Scales each feature into a fixed [min, max] range.",
                &[("feature_min", json!(0.0)), ("feature_max", json!(1.0)), ("clip", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "MaxAbsScaler",
                "MaxAbs Scaler",
                G_PREP,
                "MaxAbsScaler",
                "Scales each feature by its maximum absolute value.",
                &[("device", json!("cpu"))],
            ),
            prep_tpl(
                "RobustScaler",
                "Robust Scaler",
                G_PREP,
                "RobustScaler",
                "Centers and scales using median and quantile IQR statistics robust to outliers.",
                &[("with_centering", json!(true)), ("with_scaling", json!(true)), ("q_low", json!(25.0)), ("q_high", json!(75.0)), ("unit_variance", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "Normalizer",
                "Normalizer",
                G_PREP,
                "Normalizer",
                "Normalizes individual sample rows to unit l1, l2, or max norm.",
                &[("norm", json!("l2")), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "Binarizer",
                "Binarizer",
                G_PREP,
                "Binarizer",
                "Thresholds feature values to 0.0 or 1.0.",
                &[("threshold", json!(0.0)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "PowerTransformer",
                "Power Transformer",
                G_PREP,
                "PowerTransformer",
                "Applies Yeo-Johnson or Box-Cox transform to make data more Gaussian-like.",
                &[("method", json!("yeo-johnson")), ("standardize", json!(true)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "QuantileTransformer",
                "Quantile Transformer",
                G_PREP,
                "QuantileTransformer",
                "Maps features non-linearly to uniform or normal distribution via quantiles.",
                &[("n_quantiles", json!(100)), ("output_distribution", json!("uniform")), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "KBinsDiscretizer",
                "KBins Discretizer",
                G_PREP,
                "KBinsDiscretizer",
                "Bins continuous features into k quantile, uniform, or k-means intervals.",
                &[("n_bins", json!(5)), ("encode", json!("ordinal")), ("strategy", json!("quantile")), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 3. Imputation & Features (7)
            // =================================================================
            prep_tpl(
                "SimpleImputer",
                "Simple Imputer",
                G_FEAT,
                "SimpleImputer",
                "Imputes missing numeric values using mean, median, most_frequent, or constant.",
                &[("strategy", json!("mean")), ("fill_value", json!(0.0)), ("add_indicator", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "KNNImputer",
                "KNN Imputer",
                G_FEAT,
                "KNNImputer",
                "Imputes missing values from k nearest neighbor feature rows.",
                &[("n_neighbors", json!(5)), ("weights", json!("uniform")), ("add_indicator", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "PolynomialFeatures",
                "Polynomial Features",
                G_FEAT,
                "PolynomialFeatures",
                "Generates polynomial and interaction feature combinations up to degree d.",
                &[("min_degree", json!(1)), ("degree", json!(2)), ("interaction_only", json!(false)), ("include_bias", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "RBFSampler",
                "RBF Sampler",
                G_FEAT,
                "RBFSampler",
                "Approximates an RBF kernel feature map via Random Kitchen Sinks.",
                &[("n_components", json!(16)), ("gamma_mode", json!("scale")), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "VarianceThreshold",
                "Variance Threshold",
                G_FEAT,
                "VarianceThreshold",
                "Removes low-variance features below threshold.",
                &[("threshold", json!(0.0)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "SelectKBest",
                "Select K Best",
                G_FEAT,
                "SelectKBest",
                "Selects top k features using f_regression, f_classif, or mutual_info.",
                &[("score_func", json!("f_regression")), ("k", json!(2)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "SelectPercentile",
                "Select Percentile",
                G_FEAT,
                "SelectPercentile",
                "Selects top percentile of features by univariate score.",
                &[("score_func", json!("f_regression")), ("percentile", json!(50.0)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "KernelCenterer",
                "Kernel Centerer",
                G_FEAT,
                "KernelCenterer",
                "Centers an arbitrary Gram/kernel matrix in feature space without explicit mapping.",
                &[("device", json!("cpu"))],
            ),
            prep_tpl(
                "SplineTransformer",
                "Spline Transformer",
                G_FEAT,
                "SplineTransformer",
                "Generates univariate B-spline basis functions for smooth non-linear feature expansion.",
                &[("n_knots", json!(5)), ("degree", json!(3)), ("knots", json!("uniform")), ("extrapolation", json!("constant")), ("include_bias", json!(true)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "MissingIndicator",
                "Missing Indicator",
                G_FEAT,
                "MissingIndicator",
                "Creates binary indicator features marking NaN or sentinel missing values.",
                &[("features", json!("all")), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 3b. Encoders & Text Feature Extraction (12)
            // =================================================================
            prep_tpl(
                "OneHotEncoder",
                "One-Hot Encoder",
                G_ENC,
                "OneHotEncoder",
                "Encodes discrete feature buckets/categories as binary one-hot indicator columns.",
                &[("handle_unknown", json!("ignore")), ("max_categories", json!(16)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "OrdinalEncoder",
                "Ordinal Encoder",
                G_ENC,
                "OrdinalEncoder",
                "Maps discrete feature categories to dense integer codes.",
                &[("handle_unknown", json!("use_encoded_value")), ("unknown_value", json!(-1.0)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "LabelEncoder",
                "Label Encoder",
                G_ENC,
                "LabelEncoder",
                "Encodes target labels into contiguous 0..K-1 integer class indices.",
                &[("device", json!("cpu"))],
            ),
            prep_tpl(
                "LabelBinarizer",
                "Label Binarizer",
                G_ENC,
                "LabelBinarizer",
                "Binarizes categorical targets in one-vs-all matrix representation.",
                &[("neg_label", json!(0)), ("pos_label", json!(1)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "MultiLabelBinarizer",
                "Multi-Label Binarizer",
                G_ENC,
                "MultiLabelBinarizer",
                "Transforms multi-label sets into binary indicator columns.",
                &[("device", json!("cpu"))],
            ),
            prep_tpl(
                "TargetEncoder",
                "Target Encoder",
                G_ENC,
                "TargetEncoder",
                "Cross-fitted smoothed target mean encoder for high-cardinality categories.",
                &[("cv", json!(5)), ("target_type", json!("continuous")), ("shuffle", json!(true)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "CountVectorizer",
                "Count Vectorizer",
                G_ENC,
                "CountVectorizer",
                "Converts tokenized text/feature documents into bag-of-words count matrices.",
                &[("lowercase", json!(true)), ("max_features", json!(32)), ("binary", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "TfidfTransformer",
                "TF-IDF Transformer",
                G_ENC,
                "TfidfTransformer",
                "Applies Term Frequency-Inverse Document Frequency weighting to count matrices.",
                &[("norm", json!("l2")), ("use_idf", json!(true)), ("smooth_idf", json!(true)), ("sublinear_tf", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "TfidfVectorizer",
                "TF-IDF Vectorizer",
                G_ENC,
                "TfidfVectorizer",
                "End-to-end tokenization, count vectorization, and TF-IDF weighting.",
                &[("lowercase", json!(true)), ("max_features", json!(32)), ("norm", json!("l2")), ("use_idf", json!(true)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "HashingVectorizer",
                "Hashing Vectorizer",
                G_ENC,
                "HashingVectorizer",
                "Stateless MurmurHash3 streaming text vectorizer with fixed output dimension.",
                &[("n_features", json!(32)), ("lowercase", json!(true)), ("norm", json!("l2")), ("alternate_sign", json!(true)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "DictVectorizer",
                "Dict Vectorizer",
                G_ENC,
                "DictVectorizer",
                "Transforms key-value feature dictionaries into structured numeric matrices.",
                &[("separator", json!("=")), ("sort", json!(true)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "FeatureHasher",
                "Feature Hasher",
                G_ENC,
                "FeatureHasher",
                "Applies the hashing trick to map feature name-value pairs into fixed dimensions.",
                &[("n_features", json!(16)), ("input_type", json!("dict")), ("alternate_sign", json!(true)), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 4. Decomposition & Manifold (6)
            // =================================================================
            prep_tpl(
                "PCA",
                "PCA",
                G_DEC,
                "PCA",
                "Principal Component Analysis dimensionality reduction via ochreml SVD.",
                &[("n_components", json!(2)), ("whiten", json!(false)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "TruncatedSVD",
                "Truncated SVD",
                G_DEC,
                "TruncatedSVD",
                "Linear dimensionality reduction via randomized/truncated SVD (LSA).",
                &[("n_components", json!(2)), ("n_iter", json!(5)), ("algorithm", json!("randomized")), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "KernelPCA",
                "Kernel PCA",
                G_DEC,
                "KernelPCA",
                "Non-linear dimensionality reduction using RBF, poly, or sigmoid kernels.",
                &[("n_components", json!(2)), ("kernel", json!("rbf")), ("degree", json!(3)), ("coef0", json!(1.0)), ("alpha", json!(1.0)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "NMF",
                "NMF",
                G_DEC,
                "NMF",
                "Non-negative Matrix Factorization into non-negative latent components.",
                &[("n_components", json!(2)), ("max_iter", json!(200)), ("tol", json!(1e-4)), ("l1_ratio", json!(0.0)), ("alpha_w", json!(0.0)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "TSNE",
                "t-SNE",
                G_DEC,
                "TSNE",
                "t-distributed Stochastic Neighbor Embedding for low-dimensional visualization.",
                &[("n_components", json!(2)), ("perplexity", json!(15.0)), ("max_iter", json!(250)), ("init", json!("pca")), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "MDS",
                "MDS",
                G_DEC,
                "MDS",
                "Multidimensional Scaling embedding preserving pairwise distances.",
                &[("n_components", json!(2)), ("metric", json!(true)), ("n_init", json!(1)), ("max_iter", json!(200)), ("eps", json!(1e-3)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            prep_tpl(
                "CCA",
                "CCA",
                G_DEC,
                "CCA",
                "Canonical Correlation Analysis projecting X and Y into maximally correlated components.",
                &[("n_components", json!(1)), ("scale", json!(true)), ("max_iter", json!(500)), ("tol", json!(1e-6)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "PLSRegression",
                "PLS Regression",
                G_DEC,
                "Partial Least Squares latent-factor regression for collinear features.",
                &[("n_components", json!(2)), ("scale", json!(true)), ("max_iter", json!(500)), ("tol", json!(1e-6)), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 5. Linear, Sparse & GLM (11)
            // =================================================================
            supervised_tpl(
                "LinearRegression",
                "Linear Regression",
                G_LIN,
                "Ordinary least squares linear regressor.",
                &[("fit_intercept", json!(true)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "Ridge",
                "Ridge Regression",
                G_LIN,
                "L2-regularized linear least squares regressor.",
                &[("alpha", json!(1.0)), ("fit_intercept", json!(true)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "RidgeClassifier",
                "Ridge Classifier",
                G_LIN,
                "Linear classifier using Ridge least-squares targets.",
                &[("alpha", json!(1.0)), ("fit_intercept", json!(true)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "RidgeCV",
                "Ridge CV",
                G_LIN,
                "Ridge regression with built-in cross-validation over candidate alphas.",
                &[("alphas", json!([0.1, 1.0, 10.0])), ("fit_intercept", json!(true)), ("cv", json!(5)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "Lasso",
                "Lasso",
                G_LIN,
                "L1-regularized sparse linear regressor trained with coordinate descent.",
                &[("alpha", json!(0.1)), ("fit_intercept", json!(true)), ("max_iter", json!(1000)), ("tol", json!(1e-4)), ("positive", json!(false)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "ElasticNet",
                "ElasticNet",
                G_LIN,
                "Linear regression with combined L1 and L2 penalties.",
                &[("alpha", json!(0.1)), ("l1_ratio", json!(0.5)), ("fit_intercept", json!(true)), ("max_iter", json!(1000)), ("tol", json!(1e-4)), ("positive", json!(false)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "LogisticRegression",
                "Logistic Regression",
                G_LIN,
                "L-BFGS regularized binary or multiclass logistic classifier.",
                &[("c", json!(1.0)), ("fit_intercept", json!(true)), ("max_iter", json!(200)), ("tol", json!(1e-4)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "SGDModel",
                "SGD Classifier / Regressor",
                G_LIN,
                "Stochastic Gradient Descent linear classifier or regressor.",
                &[("task", json!("classification")), ("loss", json!("auto")), ("penalty", json!("l2")), ("alpha", json!(1e-4)), ("l1_ratio", json!(0.15)), ("max_iter", json!(1000)), ("eta0", json!(0.01)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "HuberRegressor",
                "Huber Regressor",
                G_LIN,
                "Outlier-robust linear regression optimizing Huber loss.",
                &[("epsilon", json!(1.35)), ("max_iter", json!(100)), ("alpha", json!(1e-4)), ("fit_intercept", json!(true)), ("tol", json!(1e-5)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "PoissonRegressor",
                "Poisson GLM",
                G_LIN,
                "Generalized Linear Model with Poisson distribution & log link.",
                &[("alpha", json!(1.0)), ("fit_intercept", json!(true)), ("max_iter", json!(100)), ("tol", json!(1e-4)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "QuantileRegressor",
                "Quantile Regressor",
                G_LIN,
                "Linear regression predicting a chosen conditional quantile via pinball loss.",
                &[("quantile", json!(0.5)), ("alpha", json!(0.1)), ("fit_intercept", json!(true)), ("max_iter", json!(200)), ("tol", json!(1e-4)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "GammaRegressor",
                "Gamma GLM",
                G_LIN,
                "Generalized Linear Model with Gamma distribution & log link for positive targets.",
                &[("alpha", json!(1.0)), ("fit_intercept", json!(true)), ("max_iter", json!(100)), ("tol", json!(1e-4)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "TweedieRegressor",
                "Tweedie GLM",
                G_LIN,
                "Generalized Linear Model with flexible Tweedie variance power (0=Normal, 1=Poisson, 2=Gamma).",
                &[("power", json!(1.5)), ("alpha", json!(1.0)), ("link", json!("auto")), ("fit_intercept", json!(true)), ("max_iter", json!(100)), ("tol", json!(1e-4)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "LinearDiscriminantAnalysis",
                "Linear Discriminant (LDA)",
                G_LIN,
                "Gaussian generative classifier with linear decision boundary.",
                &[("solver", json!("svd")), ("shrinkage_auto", json!(false)), ("tol", json!(1e-4)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "QuadraticDiscriminantAnalysis",
                "Quadratic Discriminant (QDA)",
                G_LIN,
                "Per-class covariance generative classifier with quadratic boundary.",
                &[("reg_param", json!(0.0)), ("tol", json!(1e-4)), ("store_covariance", json!(false)), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 6. SVM & Kernel Models (5)
            // =================================================================
            supervised_tpl(
                "LinearSVC",
                "Linear SVC",
                G_SVM,
                "Fast primal/dual Linear Support Vector Classifier.",
                &[("c", json!(1.0)), ("loss", json!("squared_hinge")), ("penalty", json!("l2")), ("dual", json!(false)), ("max_iter", json!(1000)), ("tol", json!(1e-4)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "LinearSVR",
                "Linear SVR",
                G_SVM,
                "Fast Linear Support Vector Regressor.",
                &[("c", json!(1.0)), ("epsilon", json!(0.1)), ("loss", json!("epsilon_insensitive")), ("dual", json!(true)), ("max_iter", json!(1000)), ("tol", json!(1e-4)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "SVC",
                "Kernel SVC",
                G_SVM,
                "Support Vector Classifier supporting RBF, linear, poly, and sigmoid kernels.",
                &[("c", json!(1.0)), ("kernel", json!("rbf")), ("degree", json!(3)), ("gamma_mode", json!("scale")), ("coef0", json!(0.0)), ("tol", json!(1e-3)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "SVR",
                "Kernel SVR",
                G_SVM,
                "Support Vector Regressor supporting RBF, linear, poly, and sigmoid kernels.",
                &[("c", json!(1.0)), ("epsilon", json!(0.1)), ("kernel", json!("rbf")), ("degree", json!(3)), ("gamma_mode", json!("scale")), ("coef0", json!(0.0)), ("tol", json!(1e-3)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "KernelRidge",
                "Kernel Ridge",
                G_SVM,
                "Dual L2-regularized regression in RBF/linear/polynomial kernel space.",
                &[("alpha", json!(1.0)), ("kernel", json!("rbf")), ("degree", json!(3)), ("coef0", json!(1.0)), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 7. Neighbors, NB & GP (5)
            // =================================================================
            supervised_tpl(
                "KNeighbors",
                "K-Nearest Neighbors",
                G_NB,
                "Non-parametric k-nearest neighbors classifier or regressor.",
                &[("task", json!("classification")), ("n_neighbors", json!(5)), ("weights", json!("uniform")), ("metric", json!("minkowski")), ("p", json!(2.0)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "RadiusNeighbors",
                "Radius Neighbors",
                G_NB,
                "Radius-based nearest neighbors classifier or regressor.",
                &[("task", json!("classification")), ("radius", json!(5.0)), ("weights", json!("uniform")), ("metric", json!("minkowski")), ("p", json!(2.0)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "GaussianNB",
                "Gaussian Naive Bayes",
                G_NB,
                "Continuous Gaussian Naive Bayes classifier.",
                &[("var_smoothing", json!(1e-9)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "BernoulliNB",
                "Bernoulli Naive Bayes",
                G_NB,
                "Binary feature Naive Bayes classifier with optional threshold binarization.",
                &[("alpha", json!(1.0)), ("binarize", json!(0.0)), ("fit_prior", json!(true)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "MultinomialNB",
                "Multinomial Naive Bayes",
                G_NB,
                "Multinomial event Naive Bayes classifier for non-negative counts/TF-IDF.",
                &[("alpha", json!(1.0)), ("fit_prior", json!(true)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "ComplementNB",
                "Complement Naive Bayes",
                G_NB,
                "Complement Naive Bayes classifier suited for imbalanced text and count datasets.",
                &[("alpha", json!(1.0)), ("fit_prior", json!(true)), ("norm", json!(false)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "GaussianProcess",
                "Gaussian Process",
                G_NB,
                "Bayesian Gaussian Process classifier or regressor with RBF/Matern kernel.",
                &[("task", json!("regression")), ("kernel", json!("rbf")), ("length_scale", json!(1.0)), ("constant_value", json!(1.0)), ("nu", json!(1.5)), ("alpha", json!(1e-6)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 8. Trees & Ensembles (6)
            // =================================================================
            supervised_tpl(
                "DecisionTree",
                "Decision Tree",
                G_TREE,
                "CART Decision Tree classifier or regressor.",
                &[("task", json!("classification")), ("criterion", json!("auto")), ("max_depth", json!(6)), ("min_samples_split", json!(2)), ("min_samples_leaf", json!(1)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "RandomForest",
                "Random Forest",
                G_TREE,
                "Parallel Random Forest ensemble supporting classification and regression.",
                &[
                    ("task", json!("classification")),
                    ("n_estimators", json!(32)),
                    ("max_depth", json!(8)),
                    ("min_samples_split", json!(2)),
                    ("min_samples_leaf", json!(1)),
                    ("random_state", json!(42)),
                    ("device", json!("cpu")),
                ],
            ),
            supervised_tpl(
                "ExtraTrees",
                "Extra Trees",
                G_TREE,
                "Extremely Randomized Trees ensemble for classification or regression.",
                &[("task", json!("classification")), ("n_estimators", json!(32)), ("max_depth", json!(8)), ("min_samples_split", json!(2)), ("min_samples_leaf", json!(1)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "GradientBoosting",
                "Gradient Boosting",
                G_TREE,
                "Stagewise additive Gradient Boosted Decision Trees.",
                &[("task", json!("classification")), ("learning_rate", json!(0.1)), ("n_estimators", json!(30)), ("subsample", json!(1.0)), ("max_depth", json!(3)), ("min_samples_split", json!(2)), ("min_samples_leaf", json!(1)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "AdaBoost",
                "AdaBoost",
                G_TREE,
                "Adaptive Boosting SAMME/R2 ensemble over shallow decision trees.",
                &[("task", json!("classification")), ("n_estimators", json!(25)), ("learning_rate", json!(1.0)), ("max_depth", json!(2)), ("loss", json!("linear")), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            supervised_tpl(
                "HistGradientBoosting",
                "Hist Gradient Boosting",
                G_TREE,
                "Histogram-based gradient boosted trees for fast tabular classification or regression.",
                &[
                    ("task", json!("classification")),
                    ("learning_rate", json!(0.1)),
                    ("max_iter", json!(50)),
                    ("max_leaf_nodes", json!(31)),
                    ("max_depth", json!(6)),
                    ("min_samples_leaf", json!(5)),
                    ("l2_regularization", json!(0.0)),
                    ("random_state", json!(42)),
                    ("device", json!("cpu")),
                ],
            ),

            // =================================================================
            // 9. Clustering & Anomaly (8)
            // =================================================================
            cluster_tpl(
                "KMeans",
                "K-Means",
                "Lloyd/Elkan K-Means centroid clustering with k-means++ initialization.",
                &[("n_clusters", json!(3)), ("init", json!("k-means++")), ("n_init", json!(5)), ("max_iter", json!(100)), ("tol", json!(1e-4)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "MiniBatchKMeans",
                "MiniBatch K-Means",
                "Fast stochastic mini-batch K-Means clustering for large datasets.",
                &[("n_clusters", json!(3)), ("init", json!("k-means++")), ("max_iter", json!(100)), ("batch_size", json!(64)), ("n_init", json!(3)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "GaussianMixture",
                "Gaussian Mixture (GMM)",
                "Expectation-Maximization Gaussian Mixture density & soft clustering.",
                &[("n_components", json!(3)), ("covariance_type", json!("full")), ("max_iter", json!(100)), ("n_init", json!(1)), ("tol", json!(1e-3)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "DBSCAN",
                "DBSCAN",
                "Density-Based Spatial Clustering of Applications with Noise.",
                &[("eps", json!(1.5)), ("min_samples", json!(4)), ("metric", json!("euclidean")), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "OPTICS",
                "OPTICS",
                "Ordering Points To Identify the Clustering Structure across varying densities.",
                &[("min_samples", json!(5)), ("max_eps", json!(10.0)), ("metric", json!("euclidean")), ("xi", json!(0.05)), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "SpectralClustering",
                "Spectral Clustering",
                "Graph Laplacian spectral embedding followed by k-means clustering.",
                &[("n_clusters", json!(3)), ("affinity", json!("rbf")), ("gamma", json!(1.0)), ("n_neighbors", json!(10)), ("n_init", json!(5)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "AgglomerativeClustering",
                "Agglomerative Clustering",
                "Hierarchical bottom-up linkage clustering (ward, complete, average, single).",
                &[("n_clusters", json!(3)), ("metric", json!("euclidean")), ("linkage", json!("ward")), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "IsolationForest",
                "Isolation Forest",
                "Tree-based unsupervised anomaly & outlier detector (+1 inlier, -1 outlier).",
                &[("n_estimators", json!(50)), ("contamination", json!(0.1)), ("random_state", json!(42)), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "LocalOutlierFactor",
                "Local Outlier Factor",
                "Local density ratio outlier detector with novelty mode support.",
                &[("n_neighbors", json!(10)), ("contamination", json!(0.1)), ("novelty", json!(true)), ("metric", json!("euclidean")), ("device", json!("cpu"))],
            ),
            cluster_tpl(
                "OneClassSVM",
                "One-Class SVM",
                "Unsupervised kernel boundary outlier detector.",
                &[("kernel", json!("rbf")), ("nu", json!(0.1)), ("degree", json!(3)), ("gamma_mode", json!("scale")), ("coef0", json!(0.0)), ("tol", json!(1e-3)), ("device", json!("cpu"))],
            ),

            // =================================================================
            // 10. Neural Nets & LLM (8)
            // =================================================================
            NodeTemplate {
                kind: "MLP".to_string(),
                title: "MLP Neural Net".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Multi-layer Perceptron neural classifier or regressor trained with Adam/SGD.".to_string(),
                inputs: vec![PortSpec::input("data", "Train Dataset", PortType::Dataset, true)],
                outputs: vec![PortSpec::output("model", "Model", PortType::Model)],
                default_params: params_map(&[
                    ("task", json!("classification")),
                    ("hidden_layer_sizes", json!([32, 16])),
                    ("activation", json!("relu")),
                    ("solver", json!("adam")),
                    ("alpha", json!(1e-4)),
                    ("learning_rate_init", json!(1e-3)),
                    ("max_iter", json!(100)),
                    ("random_state", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },
            NodeTemplate {
                kind: "PretrainedModelLoader".to_string(),
                title: "Pretrained Model Loader".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Loads a CausalLM from GGUF, SafeTensors, .dit, or a synthetic tiny config.".to_string(),
                inputs: vec![],
                outputs: vec![PortSpec::output("model", "Base Model", PortType::Model)],
                default_params: params_map(&[
                    ("source", json!("synthetic")),
                    ("format", json!("auto")),
                    ("vocab_size", json!(256)),
                    ("d_model", json!(64)),
                    ("num_layers", json!(2)),
                    ("num_heads", json!(4)),
                    ("num_kv_heads", json!(4)),
                    ("ffn_hidden_dim", json!(128)),
                    ("max_seq_len", json!(64)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },
            NodeTemplate {
                kind: "QuantizeNode".to_string(),
                title: "Quantize Base Model".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Quantizes CausalLM weights to NF4, Q4_K, or BF16 compact storage.".to_string(),
                inputs: vec![PortSpec::input("model", "Base Model", PortType::Model, true)],
                outputs: vec![PortSpec::output("model", "Quantized Model", PortType::Model)],
                default_params: params_map(&[("quant_type", json!("NF4"))]),
            },
            NodeTemplate {
                kind: "TokenDatasetNode".to_string(),
                title: "Token Dataset".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Prepares streaming TokenDataset batches from .bin, .jsonl, .txt, or synthetic tokens.".to_string(),
                inputs: vec![],
                outputs: vec![PortSpec::output("tokens", "Token Dataset", PortType::TokenDataset)],
                default_params: params_map(&[
                    ("source", json!("synthetic")),
                    ("tokenizer_path", json!("")),
                    ("text_field", json!("text")),
                    ("seq_len", json!(16)),
                    ("batch_size", json!(2)),
                    ("vocab_size", json!(256)),
                    ("shuffle", json!(true)),
                    ("seed", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "AttachLoRANode".to_string(),
                title: "Attach LoRA".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Attaches frozen-base low-rank LoRA adapters (A, B) to attention/FFN projections.".to_string(),
                inputs: vec![PortSpec::input("model", "Model", PortType::Model, true)],
                outputs: vec![
                    PortSpec::output("model", "LoRA Model", PortType::Model),
                    PortSpec::output("adapter", "LoRA Adapter", PortType::LoRAAdapter),
                ],
                default_params: params_map(&[
                    ("rank", json!(8)),
                    ("alpha", json!(16.0)),
                    ("target_modules", json!(["q_proj", "k_proj", "v_proj", "o_proj"])),
                    ("seed", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "TrainLoRANode".to_string(),
                title: "Train QLoRA".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Fine-tunes attached LoRA adapters with AdamW8bit or Muon and activation checkpointing.".to_string(),
                inputs: vec![
                    PortSpec::input("model", "LoRA Model", PortType::Model, true),
                    PortSpec::input("tokens", "Token Dataset", PortType::TokenDataset, true),
                ],
                outputs: vec![
                    PortSpec::output("model", "Trained Model", PortType::Model),
                    PortSpec::output("adapter", "Trained Adapter", PortType::LoRAAdapter),
                    PortSpec::output("metrics", "Loss Metrics", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("optimizer", json!("AdamW8bit")),
                    ("steps", json!(6)),
                    ("lr", json!(2e-4)),
                    ("warmup_steps", json!(1)),
                    ("weight_decay", json!(0.01)),
                    ("grad_clip", json!(1.0)),
                    ("checkpoint", json!(true)),
                    ("grad_accum_steps", json!(1)),
                    ("chunk_tokens", json!(32)),
                ]),
            },
            NodeTemplate {
                kind: "SaveAdapterNode".to_string(),
                title: "Save LoRA Adapter".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::Io,
                description: "Persists trained LoRA adapter weights as a compact TAG 102 .dit file.".to_string(),
                inputs: vec![
                    PortSpec::input("model", "Trained Model", PortType::Model, false),
                    PortSpec::input("adapter", "LoRA Adapter", PortType::LoRAAdapter, false),
                ],
                outputs: vec![],
                default_params: params_map(&[("output_path", json!("artifacts/lora_adapter.dit"))]),
            },
            NodeTemplate {
                kind: "PromptEvalNode".to_string(),
                title: "Prompt Eval".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Runs autoregressive CausalLM generation on a prompt to verify adapter behavior.".to_string(),
                inputs: vec![PortSpec::input("model", "Model", PortType::Model, true)],
                outputs: vec![PortSpec::output("metrics", "Generation Output", PortType::Metrics)],
                default_params: params_map(&[
                    ("prompt", json!("Hello Okure")),
                    ("max_new_tokens", json!(12)),
                    ("temperature", json!(0.7)),
                    ("top_k", json!(40)),
                    ("top_p", json!(0.9)),
                    ("seed", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "SequentialNN".to_string(),
                title: "Sequential NN".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Custom deep ochreml::nn::Sequential network with LayerNorm/RMSNorm, Dropout, and AdamW/SGD.".to_string(),
                inputs: vec![PortSpec::input("data", "Train Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("model", "Model", PortType::Model),
                    PortSpec::output("metrics", "Loss Curve", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("task", json!("classification")),
                    ("hidden_dims", json!([64, 32])),
                    ("activation", json!("gelu")),
                    ("norm", json!("layernorm")),
                    ("dropout", json!(0.1)),
                    ("optimizer", json!("AdamW")),
                    ("lr", json!(1e-3)),
                    ("epochs", json!(15)),
                    ("batch_size", json!(32)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },
            NodeTemplate {
                kind: "ConvNetNode".to_string(),
                title: "ConvNet (CNN)".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Pure-Rust Conv2d + BatchNorm2d + GlobalAvgPool2d neural network via ochreml::nn::cnn.".to_string(),
                inputs: vec![PortSpec::input("data", "Train Dataset", PortType::Dataset, true)],
                outputs: vec![
                    PortSpec::output("model", "Model", PortType::Model),
                    PortSpec::output("metrics", "Loss Curve", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("task", json!("classification")),
                    ("out_channels", json!(8)),
                    ("kernel_size", json!(3)),
                    ("optimizer", json!("AdamW")),
                    ("lr", json!(2e-3)),
                    ("epochs", json!(10)),
                    ("batch_size", json!(32)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },
            NodeTemplate {
                kind: "RecurrentNetNode".to_string(),
                title: "Recurrent Net (RNN/GRU/LSTM)".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Sequence modeling with pure-Rust ochreml::nn::rnn (RNN, GRU, or LSTM).".to_string(),
                inputs: vec![PortSpec::input("data", "Sequence Dataset", PortType::Dataset, true)],
                outputs: vec![PortSpec::output("metrics", "Loss Curve", PortType::Metrics)],
                default_params: params_map(&[
                    ("rnn_kind", json!("GRU")),
                    ("hidden_size", json!(16)),
                    ("num_layers", json!(1)),
                    ("bidirectional", json!(false)),
                    ("steps", json!(10)),
                    ("lr", json!(5e-3)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },
            NodeTemplate {
                kind: "BpeTokenizerNode".to_string(),
                title: "BPE Tokenizer".to_string(),
                group: G_NN.to_string(),
                category: NodeCategory::LlmQlora,
                description: "Encodes text prompts using HuggingFace tokenizer.json via ochreml::nn::BpeTokenizer.".to_string(),
                inputs: vec![],
                outputs: vec![PortSpec::output("tokens", "Token Dataset", PortType::TokenDataset)],
                default_params: params_map(&[
                    ("tokenizer_path", json!("")),
                    ("sample_text", json!("Hello Okure pure-Rust ML engine")),
                    ("seq_len", json!(16)),
                    ("batch_size", json!(2)),
                    ("vocab_size", json!(256)),
                ]),
            },

            // =================================================================
            // 11. Reinforcement Learning (4)
            // =================================================================
            NodeTemplate {
                kind: "RlEnvNode".to_string(),
                title: "RL Environment".to_string(),
                group: G_RL.to_string(),
                category: NodeCategory::ReinforcementLearning,
                description: "Constructs a pure-Rust ochreml RL environment (CartPole, Pendulum, or GridWorld).".to_string(),
                inputs: vec![],
                outputs: vec![PortSpec::output("env", "RL Env", PortType::RlEnv)],
                default_params: params_map(&[
                    ("env_kind", json!("CartPole")),
                    ("max_steps", json!(200)),
                    ("num_envs", json!(1)),
                    ("seed", json!(42)),
                    ("grid_rows", json!(5)),
                    ("grid_cols", json!(5)),
                ]),
            },
            NodeTemplate {
                kind: "RlAgentNode".to_string(),
                title: "Deep RL Agent".to_string(),
                group: G_RL.to_string(),
                category: NodeCategory::ReinforcementLearning,
                description: "Builds PPO, DQN, DoubleDQN, DuelingDQN, REINFORCE, A2C, SAC, or TD3 agent.".to_string(),
                inputs: vec![PortSpec::input("env", "RL Env", PortType::RlEnv, true)],
                outputs: vec![PortSpec::output("agent", "RL Agent", PortType::RlAgent)],
                default_params: params_map(&[
                    ("algorithm", json!("PPO")),
                    ("hidden_sizes", json!([64, 64])),
                    ("lr", json!(3e-4)),
                    ("gamma", json!(0.99)),
                    ("n_steps", json!(64)),
                    ("batch_size", json!(32)),
                    ("n_epochs", json!(4)),
                    ("clip_range", json!(0.2)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },
            NodeTemplate {
                kind: "RlTabularAgentNode".to_string(),
                title: "Tabular RL Agent".to_string(),
                group: G_RL.to_string(),
                category: NodeCategory::ReinforcementLearning,
                description: "Builds QLearning, SARSA, or ExpectedSARSA discrete tabular RL agent.".to_string(),
                inputs: vec![PortSpec::input("env", "RL Env", PortType::RlEnv, true)],
                outputs: vec![PortSpec::output("agent", "RL Agent", PortType::RlAgent)],
                default_params: params_map(&[
                    ("algorithm", json!("QLearning")),
                    ("lr", json!(0.15)),
                    ("gamma", json!(0.99)),
                    ("epsilon", json!(1.0)),
                    ("epsilon_decay", json!(0.995)),
                    ("min_epsilon", json!(0.05)),
                    ("seed", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "RlTrainEvalNode".to_string(),
                title: "RL Train & Eval".to_string(),
                group: G_RL.to_string(),
                category: NodeCategory::ReinforcementLearning,
                description: "Trains any Deep or Tabular RL agent against RustEnv and evaluates rollouts.".to_string(),
                inputs: vec![
                    PortSpec::input("env", "RL Env", PortType::RlEnv, true),
                    PortSpec::input("agent", "RL Agent", PortType::RlAgent, true),
                ],
                outputs: vec![
                    PortSpec::output("agent", "Trained Agent", PortType::RlAgent),
                    PortSpec::output("metrics", "Reward Metrics", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("total_timesteps", json!(512)),
                    ("eval_episodes", json!(5)),
                    ("seed", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "RlBanditNode".to_string(),
                title: "Multi-Armed Bandit".to_string(),
                group: G_RL.to_string(),
                category: NodeCategory::ReinforcementLearning,
                description: "Trains EpsilonGreedy, UCB1, or ThompsonSampling bandits on pure-Rust BanditEnv.".to_string(),
                inputs: vec![],
                outputs: vec![
                    PortSpec::output("agent", "Bandit Agent", PortType::RlAgent),
                    PortSpec::output("metrics", "Reward Metrics", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("bandit_algorithm", json!("UCB1")),
                    ("n_arms", json!(5)),
                    ("steps", json!(300)),
                    ("epsilon", json!(0.1)),
                    ("ucb_c", json!(1.414)),
                    ("reward_type", json!("bernoulli")),
                    ("seed", json!(42)),
                ]),
            },
            NodeTemplate {
                kind: "SpatialPPONode".to_string(),
                title: "Spatial PPO (UNet)".to_string(),
                group: G_RL.to_string(),
                category: NodeCategory::ReinforcementLearning,
                description: "3-scale ResNet-UNet SpatialPPO agent for grid/strategy games with .dit persistence.".to_string(),
                inputs: vec![],
                outputs: vec![
                    PortSpec::output("agent", "SpatialPPO Agent", PortType::RlAgent),
                    PortSpec::output("metrics", "Policy Metrics", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("in_channels", json!(4)),
                    ("grid_size", json!(8)),
                    ("scalar_dim", json!(4)),
                    ("num_actions", json!(4)),
                    ("num_spatial_slots", json!(2)),
                    ("base_channels", json!(8)),
                    ("lr", json!(3e-4)),
                    ("n_epochs", json!(2)),
                    ("batch_size", json!(4)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ]),
            },

            // =================================================================
            // 12. Experimental (OchreML v1.0.1) (4)
            // =================================================================
            supervised_tpl(
                "ResoHDClassifier",
                "ResoHD Classifier",
                G_EXP,
                "Resonant Boosted Hyperdimensional Machine classifier (experimental ochreml v1.0.1).",
                &[
                    ("n_stages", json!(4)),
                    ("probe_dim", json!(128)),
                    ("stage_dim", json!(256)),
                    ("z_threshold", json!(2.5)),
                    ("enable_3rd_order", json!(false)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ],
            ),
            supervised_tpl(
                "ResoHDRegressor",
                "ResoHD Regressor",
                G_EXP,
                "Resonant Boosted Hyperdimensional Machine regressor with Huber/MSE loss (experimental).",
                &[
                    ("loss", json!("huber")),
                    ("huber_k", json!(1.5)),
                    ("n_stages", json!(4)),
                    ("probe_dim", json!(128)),
                    ("stage_dim", json!(256)),
                    ("z_threshold", json!(2.5)),
                    ("seed", json!(42)),
                    ("device", json!("cpu")),
                ],
            ),
            supervised_tpl(
                "EntroSketchClassifier",
                "EntroSketch Classifier",
                G_EXP,
                "Linear-time multi-order byte/entropy context-sketch classifier (experimental ochreml v1.0.1).",
                &[
                    ("max_order", json!(3)),
                    ("sketch_bits", json!(12)),
                    ("numeric_aware", json!(true)),
                    ("max_bytes", json!(512)),
                    ("calibrate", json!(true)),
                    ("device", json!("cpu")),
                ],
            ),
            NodeTemplate {
                kind: "EntroSketchAnomalyDetector".to_string(),
                title: "EntroSketch Anomaly".to_string(),
                group: G_EXP.to_string(),
                category: NodeCategory::ClassicalMl,
                description: "Linear-time byte/entropy context-sketch unsupervised anomaly detector (experimental).".to_string(),
                inputs: vec![
                    PortSpec::input("data", "Dataset", PortType::Dataset, true),
                    PortSpec::input("test", "Test Dataset", PortType::Dataset, false),
                ],
                outputs: vec![
                    PortSpec::output("data", "Labeled Dataset", PortType::Dataset),
                    PortSpec::output("model", "Model", PortType::Model),
                    PortSpec::output("metrics", "Anomaly Metrics", PortType::Metrics),
                ],
                default_params: params_map(&[
                    ("max_order", json!(3)),
                    ("sketch_bits", json!(12)),
                    ("numeric_aware", json!(true)),
                    ("max_bytes", json!(512)),
                    ("window_size", json!(32)),
                ]),
            },
        ];

        Self { templates }
    }

    /// Returns all registered node templates.
    pub fn all(&self) -> &[NodeTemplate] {
        &self.templates
    }

    /// Returns templates grouped in canonical module order.
    pub fn groups(&self) -> Vec<(&str, Vec<&NodeTemplate>)> {
        let mut grouped: Vec<(&str, Vec<&NodeTemplate>)> = Vec::new();
        for tpl in &self.templates {
            if let Some((_, list)) = grouped.iter_mut().find(|(g, _)| *g == tpl.group) {
                list.push(tpl);
            } else {
                grouped.push((tpl.group.as_str(), vec![tpl]));
            }
        }
        grouped
    }

    /// Case-insensitive substring search across node `kind`, `title`, `group`, and `description`.
    pub fn search(&self, query: &str) -> Vec<&NodeTemplate> {
        let q = query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return self.templates.iter().collect();
        }
        self.templates
            .iter()
            .filter(|t| {
                t.kind.to_ascii_lowercase().contains(&q)
                    || t.title.to_ascii_lowercase().contains(&q)
                    || t.group.to_ascii_lowercase().contains(&q)
                    || t.description.to_ascii_lowercase().contains(&q)
            })
            .collect()
    }

    /// Returns all templates belonging to `category`.
    pub fn by_category(&self, category: NodeCategory) -> Vec<&NodeTemplate> {
        self.templates
            .iter()
            .filter(|t| t.category == category)
            .collect()
    }

    /// Looks up a template by exact node `kind`.
    pub fn get(&self, kind: &str) -> Option<&NodeTemplate> {
        self.templates.iter().find(|t| t.kind == kind)
    }

    /// Instantiates a node by `kind` at `position`.
    pub fn instantiate(&self, kind: &str, position: [f32; 2]) -> Option<NodeSpec> {
        self.get(kind).map(|t| t.instantiate(position))
    }
}

fn params_map(entries: &[(&str, Value)]) -> Map<String, Value> {
    let mut map = Map::with_capacity(entries.len());
    for (k, v) in entries {
        map.insert((*k).to_string(), v.clone());
    }
    map
}

fn add_from_catalog(
    graph: &mut CanvasGraph,
    catalog: &NodeCatalog,
    kind: &str,
    position: [f32; 2],
) -> NodeId {
    if let Some(node) = catalog.instantiate(kind, position)
        && let Ok(id) = graph.add_node(node)
    {
        return id;
    }
    NodeId::new()
}

/// Builds a minimal 4-node beginner demo DAG:
/// `CsvParquetLoader -> TrainTestSplit -> Ridge -> MetricsEval`.
pub fn quick_demo_starter() -> CanvasGraph {
    let catalog = NodeCatalog::builtin();
    let mut graph = CanvasGraph::new("Quick Demo: Tabular Prediction");
    graph.description = "4-step beginner pipeline: loads built-in sample data, splits 80/20, trains Ridge Regression natively in Rust (ochreml), and scores R² & RMSE.".to_string();

    let loader = add_from_catalog(&mut graph, &catalog, "CsvParquetLoader", [40.0, 140.0]);
    let split = add_from_catalog(&mut graph, &catalog, "TrainTestSplit", [320.0, 140.0]);
    let ridge = add_from_catalog(&mut graph, &catalog, "Ridge", [600.0, 100.0]);
    let eval = add_from_catalog(&mut graph, &catalog, "MetricsEval", [880.0, 140.0]);

    let _ = graph.connect(loader, "data", split, "data");
    let _ = graph.connect(split, "train", ridge, "data");
    let _ = graph.connect(ridge, "model", eval, "model");
    let _ = graph.connect(split, "test", eval, "data");

    graph
}

/// Builds a complete Classical ML starter DAG:
/// `CsvParquetLoader -> ColumnSelect -> TrainTestSplit -> StandardScaler -> Ridge -> MetricsEval` + `SaveDit`.
pub fn classical_ml_starter() -> CanvasGraph {
    let catalog = NodeCatalog::builtin();
    let mut graph = CanvasGraph::new("Classical ML Starter");
    graph.description =
        "Tabular regression pipeline with scaling, Ridge regression, evaluation, and .dit export."
            .to_string();

    let loader = add_from_catalog(&mut graph, &catalog, "CsvParquetLoader", [40.0, 140.0]);
    let select = add_from_catalog(&mut graph, &catalog, "ColumnSelect", [280.0, 140.0]);
    let split = add_from_catalog(&mut graph, &catalog, "TrainTestSplit", [520.0, 140.0]);
    let scaler = add_from_catalog(&mut graph, &catalog, "StandardScaler", [760.0, 140.0]);
    let ridge = add_from_catalog(&mut graph, &catalog, "Ridge", [1000.0, 100.0]);
    let eval = add_from_catalog(&mut graph, &catalog, "MetricsEval", [1260.0, 160.0]);
    let save = add_from_catalog(&mut graph, &catalog, "SaveDit", [1260.0, 40.0]);

    let _ = graph.connect(loader, "data", select, "data");
    let _ = graph.connect(select, "data", split, "data");
    let _ = graph.connect(split, "train", scaler, "data");
    let _ = graph.connect(split, "test", scaler, "test");
    let _ = graph.connect(scaler, "data", ridge, "data");
    let _ = graph.connect(ridge, "model", eval, "model");
    let _ = graph.connect(scaler, "test", eval, "data");
    let _ = graph.connect(ridge, "model", save, "model");

    graph
}

/// Builds an Unsupervised Clustering starter DAG:
/// `CsvParquetLoader -> StandardScaler -> KMeans` + `SaveDit`.
pub fn clustering_starter() -> CanvasGraph {
    let catalog = NodeCatalog::builtin();
    let mut graph = CanvasGraph::new("Clustering Starter");
    graph.description =
        "Unsupervised tabular clustering pipeline with StandardScaler, KMeans, and .dit export."
            .to_string();

    let loader = add_from_catalog(&mut graph, &catalog, "CsvParquetLoader", [60.0, 140.0]);
    let scaler = add_from_catalog(&mut graph, &catalog, "StandardScaler", [340.0, 140.0]);
    let kmeans = add_from_catalog(&mut graph, &catalog, "KMeans", [640.0, 140.0]);
    let save = add_from_catalog(&mut graph, &catalog, "SaveDit", [940.0, 140.0]);

    let _ = graph.connect(loader, "data", scaler, "data");
    let _ = graph.connect(scaler, "data", kmeans, "data");
    let _ = graph.connect(kmeans, "model", save, "model");

    graph
}

/// Builds a complete LLM QLoRA fine-tuning starter DAG:
/// `PretrainedModelLoader -> QuantizeNode(NF4) -> AttachLoRANode -> TrainLoRANode(AdamW8bit)`
/// fed by `TokenDatasetNode`, outputting to `SaveAdapterNode` and `PromptEvalNode`.
pub fn qlora_finetune_starter() -> CanvasGraph {
    let catalog = NodeCatalog::builtin();
    let mut graph = CanvasGraph::new("QLoRA Fine-Tuning Starter");
    graph.description =
        "NF4 quantized CausalLM QLoRA fine-tuning with AdamW8bit, adapter export, and prompt eval."
            .to_string();

    let model = add_from_catalog(&mut graph, &catalog, "PretrainedModelLoader", [40.0, 80.0]);
    let quant = add_from_catalog(&mut graph, &catalog, "QuantizeNode", [290.0, 80.0]);
    let lora = add_from_catalog(&mut graph, &catalog, "AttachLoRANode", [540.0, 80.0]);
    let tokens = add_from_catalog(&mut graph, &catalog, "TokenDatasetNode", [540.0, 260.0]);
    let train = add_from_catalog(&mut graph, &catalog, "TrainLoRANode", [820.0, 140.0]);
    let save = add_from_catalog(&mut graph, &catalog, "SaveAdapterNode", [1100.0, 80.0]);
    let eval = add_from_catalog(&mut graph, &catalog, "PromptEvalNode", [1100.0, 220.0]);

    let _ = graph.connect(model, "model", quant, "model");
    let _ = graph.connect(quant, "model", lora, "model");
    let _ = graph.connect(lora, "model", train, "model");
    let _ = graph.connect(tokens, "tokens", train, "tokens");
    let _ = graph.connect(train, "model", save, "model");
    let _ = graph.connect(train, "adapter", save, "adapter");
    let _ = graph.connect(train, "model", eval, "model");

    graph
}

/// Builds a complete RL CartPole starter DAG:
/// `RlEnvNode(CartPole) -> RlAgentNode(PPO) -> RlTrainEvalNode -> SaveDit`.
pub fn rl_cartpole_starter() -> CanvasGraph {
    let catalog = NodeCatalog::builtin();
    let mut graph = CanvasGraph::new("RL CartPole PPO Starter");
    graph.description =
        "Pure-Rust CartPole training and evaluation with PPO and .dit policy checkpointing."
            .to_string();

    let env = add_from_catalog(&mut graph, &catalog, "RlEnvNode", [60.0, 140.0]);
    let agent = add_from_catalog(&mut graph, &catalog, "RlAgentNode", [340.0, 80.0]);
    let train = add_from_catalog(&mut graph, &catalog, "RlTrainEvalNode", [640.0, 140.0]);
    let save = add_from_catalog(&mut graph, &catalog, "SaveDit", [920.0, 140.0]);

    let _ = graph.connect(env, "env", agent, "env");
    let _ = graph.connect(env, "env", train, "env");
    let _ = graph.connect(agent, "agent", train, "agent");
    let _ = graph.connect(train, "agent", save, "agent");

    graph
}
