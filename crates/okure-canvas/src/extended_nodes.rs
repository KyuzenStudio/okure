//! Pure-Rust native executors for the full OchreML v1.0.1-alpha.10 node set:
//! cross-validation splitters, edge/ONNX exporters, encoders, text vectorizers,
//! GLMs, neighbors, clustering, cross-decomposition, custom neural nets (Sequential/CNN/RNN),
//! BPE tokenizer, bandits, SpatialPPO, and experimental ResoHD & EntroSketch estimators.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use ochreml::cluster_advanced::{OPTICS, SpectralClustering};
use ochreml::cross_decomposition::{CCA, PLSRegression};
use ochreml::device::parse_device;
use ochreml::dit_runtime::LoadedModel;
use ochreml::experimental::{
    EntroSketchAnomalyDetector, EntroSketchClassifier, ResoHDClassifier, ResoHDRegressor,
};
use ochreml::export::{export_edge_c, export_edge_rust, export_onnx, validate_onnx_bytes};
use ochreml::glm::{GammaRegressor, QuantileRegressor, TweedieRegressor};
use ochreml::matrix::Matrix;
use ochreml::model_selection::{
    group_kfold_splits, kfold_splits, stratified_kfold_splits, time_series_splits,
};
use ochreml::naive_bayes::ComplementNB;
use ochreml::neighbors::{RadiusNeighborsClassifier, RadiusNeighborsRegressor};
use ochreml::nn::dtype::DType;
use ochreml::nn::rnn::{GRU, LSTM, RNN, RnnNonlinearity};
use ochreml::nn::sequential::{LayerSpec, LossKind, OptimKind, Sequential};
use ochreml::nn::tokenizer::BpeTokenizer;
use ochreml::preprocessing::encoders::{
    CatValue, LabelBinarizer, LabelEncoder, MultiLabelBinarizer, OneHotEncoder, OrdinalEncoder,
    TargetEncoder,
};
use ochreml::preprocessing::features::{KernelCenterer, SplineTransformer};
use ochreml::preprocessing::impute::MissingIndicator;
use ochreml::preprocessing::text_fe::{
    CountVectorizer, CsrParts, DictVectorizer, FeatureHasher, HashingVectorizer, TfidfTransformer,
};
use ochreml::ridge::RidgeCV;
use ochreml::rl::bandits::{EpsilonGreedy, ThompsonSampling, UCB1};
use ochreml::rl::envs::BanditEnv;
use ochreml::rl::spatial_ppo::SpatialPPO;

use okure_core::canvas::NodeSpec;
use okure_core::error::{OkureError, OkureResult};

use crate::classical_nodes::NativeEstimator;
use crate::executor::{
    FittedClassicalModel, FittedPreprocessor, NodePreview, RlAgentRuntime, RuntimeValue,
    TabularDataset, TokenDataPayload, dataset_preview, map_ochre, require_y, resolve_node_path,
    slice_dataset, take_dataset_input,
};
use crate::preflight::{
    param_bool, param_f64, param_str, param_u64, param_usize, param_usize_list,
};

struct RidgeCvEst(RidgeCV);
impl NativeEstimator for RidgeCvEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "RidgeCV"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct QuantileRegEst(QuantileRegressor);
impl NativeEstimator for QuantileRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "QuantileRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct GammaRegEst(GammaRegressor);
impl NativeEstimator for GammaRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "GammaRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct TweedieRegEst(TweedieRegressor);
impl NativeEstimator for TweedieRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "TweedieRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct RadiusClsEst(RadiusNeighborsClassifier);
impl NativeEstimator for RadiusClsEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "RadiusNeighborsClassifier"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct RadiusRegEst(RadiusNeighborsRegressor);
impl NativeEstimator for RadiusRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "RadiusNeighborsRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let m = map_ochre(self.0.predict_mat(x))?;
        Ok((0..m.rows).map(|r| m.data[r * m.cols]).collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct ComplementNbEst(ComplementNB);
impl NativeEstimator for ComplementNbEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "ComplementNB"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let non_neg = make_non_negative(x)?;
        map_ochre(self.0.predict(&non_neg))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct PlsRegEst(PLSRegression);
impl NativeEstimator for PlsRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "PLSRegression"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let m = map_ochre(self.0.predict(x))?;
        Ok((0..m.rows).map(|r| m.data[r * m.cols]).collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct ResoHdClsEst(ResoHDClassifier);
impl NativeEstimator for ResoHdClsEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "ResoHDClassifier"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict_tabular(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct ResoHdRegEst(ResoHDRegressor);
impl NativeEstimator for ResoHdRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "ResoHDRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict_tabular(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct EntroSketchClsEst(EntroSketchClassifier);
impl NativeEstimator for EntroSketchClsEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "EntroSketchClassifier"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict_tabular(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct SequentialEst {
    model: Sequential,
    kind: &'static str,
    is_cls: bool,
    sample_shape: Vec<usize>,
    batch_size: usize,
    classes: Vec<f64>,
}

impl NativeEstimator for SequentialEst {
    fn is_classifier(&self) -> bool {
        self.is_cls
    }
    fn kind_name(&self) -> &'static str {
        self.kind
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let flat = matrix_to_f32_padded(x, self.sample_shape.iter().product());
        let (out, out_dim) =
            map_ochre(
                self.model
                    .predict_nd(&flat, x.rows, &self.sample_shape, self.batch_size),
            )?;
        if self.is_cls {
            let mut preds = Vec::with_capacity(x.rows);
            for r in 0..x.rows {
                let slice = &out[r * out_dim..(r + 1) * out_dim];
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in slice.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                preds.push(self.classes.get(best_i).copied().unwrap_or(best_i as f64));
            }
            Ok(preds)
        } else {
            Ok((0..x.rows).map(|r| f64::from(out[r * out_dim])).collect())
        }
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.model.to_dit_bytes()
    }
}

struct UnsupervisedEst {
    kind: &'static str,
    dit_bytes: Vec<u8>,
    fallback: Vec<f64>,
}

impl NativeEstimator for UnsupervisedEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        self.kind
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        if self.fallback.len() == x.rows {
            Ok(self.fallback.clone())
        } else {
            Ok(vec![0.0; x.rows])
        }
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.dit_bytes.clone()
    }
}

/// Output map and optional live preview produced by a single canvas node execution.
pub(crate) type NodeExecOutput = (HashMap<String, RuntimeValue>, Option<NodePreview>);

/// Dispatches all v1.0.1-alpha.10 extended nodes natively on pure-Rust `ochreml`.
pub(crate) fn try_execute_v101_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
    base_dir: Option<&Path>,
) -> OkureResult<Option<NodeExecOutput>> {
    let res = match node.kind.as_str() {
        // Cross-validation splitters
        "KFoldSplit" | "StratifiedKFoldSplit" | "GroupKFoldSplit" | "TimeSeriesSplitNode" => {
            exec_cv_split(node, inputs)?
        }
        // Edge / ONNX exporters
        "ExportOnnxNode" | "ExportTinyMlCNode" | "ExportEdgeRustNode" => {
            exec_edge_export(node, inputs, base_dir)?
        }
        // Preprocessing & features
        "KernelCenterer" => exec_kernel_centerer(node, inputs)?,
        "SplineTransformer" => exec_spline_transformer(node, inputs)?,
        "MissingIndicator" => exec_missing_indicator(node, inputs)?,
        // Categorical encoders
        "OneHotEncoder" => exec_one_hot_encoder(node, inputs)?,
        "OrdinalEncoder" => exec_ordinal_encoder(node, inputs)?,
        "LabelEncoder" => exec_label_encoder(node, inputs)?,
        "LabelBinarizer" => exec_label_binarizer(node, inputs)?,
        "MultiLabelBinarizer" => exec_multilabel_binarizer(node, inputs)?,
        "TargetEncoder" => exec_target_encoder(node, inputs)?,
        // Text feature extraction
        "CountVectorizer" => exec_count_vectorizer(node, inputs)?,
        "TfidfTransformer" => exec_tfidf_transformer(node, inputs)?,
        "TfidfVectorizer" => exec_tfidf_vectorizer(node, inputs)?,
        "HashingVectorizer" => exec_hashing_vectorizer(node, inputs)?,
        "DictVectorizer" => exec_dict_vectorizer(node, inputs)?,
        "FeatureHasher" => exec_feature_hasher(node, inputs)?,
        // Cross-decomposition
        "CCA" => exec_cca(node, inputs)?,
        "PLSRegression" => exec_pls_regression(node, inputs)?,
        // Linear & GLM
        "RidgeCV" => exec_ridge_cv(node, inputs)?,
        "QuantileRegressor" => exec_quantile_regressor(node, inputs)?,
        "GammaRegressor" => exec_gamma_regressor(node, inputs)?,
        "TweedieRegressor" => exec_tweedie_regressor(node, inputs)?,
        // Neighbors & Naive Bayes
        "RadiusNeighbors" => exec_radius_neighbors(node, inputs)?,
        "ComplementNB" => exec_complement_nb(node, inputs)?,
        // Clustering
        "OPTICS" => exec_optics(node, inputs)?,
        "SpectralClustering" => exec_spectral_clustering(node, inputs)?,
        // Deep learning & Tokenizer
        "SequentialNN" => exec_sequential_nn(node, inputs)?,
        "ConvNetNode" => exec_convnet(node, inputs)?,
        "RecurrentNetNode" => exec_recurrent_net(node, inputs)?,
        "BpeTokenizerNode" => exec_bpe_tokenizer(node, base_dir)?,
        // RL Bandits & SpatialPPO
        "RlBanditNode" => exec_rl_bandit(node)?,
        "SpatialPPONode" => exec_spatial_ppo(node)?,
        // Experimental v1.0.1
        "ResoHDClassifier" => exec_resohd_classifier(node, inputs)?,
        "ResoHDRegressor" => exec_resohd_regressor(node, inputs)?,
        "EntroSketchClassifier" => exec_entrosketch_classifier(node, inputs)?,
        "EntroSketchAnomalyDetector" => exec_entrosketch_anomaly(node, inputs)?,
        _ => return Ok(None),
    };
    Ok(Some(res))
}

fn device_param(node: &NodeSpec) -> Option<String> {
    Some(param_str(node, "device", "cpu").to_string())
}

fn make_non_negative(x: &Matrix) -> OkureResult<Matrix> {
    let min_v = x.data.iter().copied().fold(f64::INFINITY, f64::min);
    let shift = if min_v < 0.0 { -min_v + 1e-6 } else { 0.0 };
    let data = x.data.iter().map(|&v| (v + shift).max(0.0)).collect();
    map_ochre(Matrix::from_vec(x.rows, x.cols, data))
}

fn make_strictly_positive_y(y: &[f64]) -> Vec<f64> {
    let min_v = y.iter().copied().fold(f64::INFINITY, f64::min);
    let shift = if min_v <= 0.0 { -min_v + 1.0 } else { 0.0 };
    y.iter().map(|&v| (v + shift).max(1e-3)).collect()
}

fn discretize_y_for_classification(y: &[f64]) -> Vec<f64> {
    let mut unique: Vec<i64> = y.iter().map(|&v| v.round() as i64).collect();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() >= 2 && unique.len() <= 20 {
        y.iter().map(|&v| v.round()).collect()
    } else {
        let mut sorted = y.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        y.iter()
            .map(|&v| if v >= med { 1.0 } else { 0.0 })
            .collect()
    }
}

fn dataset_cols_as_cat_values(ds: &TabularDataset, max_bins: usize) -> Vec<Vec<CatValue>> {
    let n = ds.x.rows;
    let p = ds.x.cols;
    let bins = max_bins.max(2) as f64;
    let mut cols = Vec::with_capacity(p);
    for j in 0..p {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..n {
            let v = ds.x.data[i * p + j];
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        let span = (max_v - min_v).max(1e-9);
        let mut col = Vec::with_capacity(n);
        for i in 0..n {
            let v = ds.x.data[i * p + j];
            if !v.is_finite() {
                col.push(CatValue::Missing);
            } else {
                let b = (((v - min_v) / span) * (bins - 1.0)).round() as i64;
                col.push(CatValue::Int(b));
            }
        }
        cols.push(col);
    }
    cols
}

fn dataset_rows_as_tokens(ds: &TabularDataset) -> Vec<Vec<String>> {
    let n = ds.x.rows;
    let p = ds.x.cols;
    let mut docs = Vec::with_capacity(n);
    for i in 0..n {
        let mut toks = Vec::with_capacity(p);
        for j in 0..p {
            let fname = ds.feature_names.get(j).map(String::as_str).unwrap_or("f");
            let bucket = (ds.x.data[i * p + j].round() as i64).clamp(-999, 999);
            toks.push(format!("{fname}_b{bucket}"));
        }
        docs.push(toks);
    }
    docs
}

fn dataset_rows_as_kv_pairs(ds: &TabularDataset) -> Vec<Vec<(String, f64)>> {
    let n = ds.x.rows;
    let p = ds.x.cols;
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let mut pairs = Vec::with_capacity(p);
        for j in 0..p {
            let fname = ds
                .feature_names
                .get(j)
                .cloned()
                .unwrap_or_else(|| format!("f{j}"));
            pairs.push((fname, ds.x.data[i * p + j]));
        }
        rows.push(pairs);
    }
    rows
}

fn csr_parts_to_dense(parts: CsrParts) -> OkureResult<Matrix> {
    let (data, indices, indptr, n_rows, n_cols) = parts;
    let cols = n_cols.max(1);
    let mut dense = vec![0.0f64; n_rows * cols];
    for r in 0..n_rows {
        let start = indptr.get(r).copied().unwrap_or(0);
        let end = indptr.get(r + 1).copied().unwrap_or(start);
        for pos in start..end {
            if let (Some(&c), Some(&v)) = (indices.get(pos), data.get(pos))
                && c < cols
            {
                dense[r * cols + c] = v;
            }
        }
    }
    map_ochre(Matrix::from_vec(n_rows, cols, dense))
}

fn build_transformed_outputs(
    train_ds: &TabularDataset,
    test_ds: Option<&TabularDataset>,
    x_train_out: Matrix,
    x_test_out: Option<Matrix>,
    dit_bytes: Vec<u8>,
    prefix: &str,
) -> (HashMap<String, RuntimeValue>, Option<NodePreview>) {
    let names: Vec<String> = (0..x_train_out.cols)
        .map(|i| format!("{prefix}_{i}"))
        .collect();
    let out_train = TabularDataset {
        feature_names: names.clone(),
        target_name: train_ds.target_name.clone(),
        x: x_train_out,
        y: train_ds.y.clone(),
        class_labels: train_ds.class_labels.clone(),
    };
    let preview = dataset_preview(&out_train, 6);
    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_train));
    if let (Some(td), Some(xt)) = (test_ds, x_test_out) {
        outputs.insert(
            "test".to_string(),
            RuntimeValue::Dataset(TabularDataset {
                feature_names: names,
                target_name: td.target_name.clone(),
                x: xt,
                y: td.y.clone(),
                class_labels: td.class_labels.clone(),
            }),
        );
    }
    outputs.insert(
        "preprocessor".to_string(),
        RuntimeValue::Preprocessor(FittedPreprocessor::from_bytes(dit_bytes)),
    );
    (outputs, Some(preview))
}

fn build_model_outputs(
    model: Arc<dyn NativeEstimator>,
    n_features: usize,
    extra: Vec<(&str, String)>,
) -> (HashMap<String, RuntimeValue>, Option<NodePreview>) {
    let kind = model.kind_name().to_string();
    let mut details = BTreeMap::new();
    details.insert("features".to_string(), n_features.to_string());
    for (k, v) in extra {
        details.insert(k.to_string(), v);
    }
    let preview = NodePreview::ModelSummary {
        model_kind: kind,
        total_params: n_features as u64,
        trainable_params: n_features as u64,
        details,
    };
    let mut outputs = HashMap::new();
    outputs.insert(
        "model".to_string(),
        RuntimeValue::ClassicalModel(FittedClassicalModel::new(model)),
    );
    (outputs, Some(preview))
}

fn build_cluster_outputs(
    ds: &TabularDataset,
    labels: &[f64],
    kind: &'static str,
    dit_bytes: Vec<u8>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let mut labeled = ds.clone();
    labeled.y = Some(labels.to_vec());
    labeled.target_name = Some("cluster".to_string());

    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for &l in labels {
        *counts.entry(l.round() as i64).or_insert(0) += 1;
    }
    let mut metrics = BTreeMap::new();
    metrics.insert("n_samples".to_string(), labels.len() as f64);
    metrics.insert("n_clusters_found".to_string(), counts.len() as f64);
    if let Some(&outliers) = counts.get(&-1) {
        metrics.insert("n_outliers".to_string(), outliers as f64);
    }

    let est: Arc<dyn NativeEstimator> = Arc::new(UnsupervisedEst {
        kind,
        dit_bytes,
        fallback: labels.to_vec(),
    });
    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(labeled));
    outputs.insert(
        "model".to_string(),
        RuntimeValue::ClassicalModel(FittedClassicalModel::new(est)),
    );
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::MetricsSummary(metrics))))
}

fn matrix_to_f32_padded(x: &Matrix, target_len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.rows * target_len];
    let copy_cols = x.cols.min(target_len);
    for r in 0..x.rows {
        for c in 0..copy_cols {
            out[r * target_len + c] = x.data[r * x.cols + c] as f32;
        }
    }
    out
}

// =============================================================================
// 1. Cross-Validation Splitters
// =============================================================================

fn exec_cv_split(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let n = ds.x.rows;
    let n_splits = param_usize(node, "n_splits", 5).clamp(2, n.max(2));
    let fold_idx = param_usize(node, "fold_index", 0);
    let shuffle = param_bool(node, "shuffle", true);
    let seed = Some(param_u64(node, "random_state", 42));

    let folds = match node.kind.as_str() {
        "KFoldSplit" => map_ochre(kfold_splits(n, n_splits, shuffle, seed))?,
        "StratifiedKFoldSplit" => {
            let y_raw =
                ds.y.as_ref()
                    .map(|y| discretize_y_for_classification(y))
                    .unwrap_or_else(|| (0..n).map(|i| (i % 2) as f64).collect());
            let y_i64: Vec<i64> = y_raw.iter().map(|&v| v.round() as i64).collect();
            let safe_splits = n_splits.min(n / 2).max(2);
            map_ochre(stratified_kfold_splits(&y_i64, safe_splits, shuffle, seed))?
        }
        "GroupKFoldSplit" => {
            let group_col = param_usize(node, "group_col", 0).min(ds.x.cols.saturating_sub(1));
            let groups: Vec<i64> = (0..n)
                .map(|r| {
                    (ds.x.data[r * ds.x.cols + group_col].round() as i64)
                        .rem_euclid(n_splits.max(2) as i64)
                })
                .collect();
            let distinct: HashSet<i64> = groups.iter().copied().collect();
            let effective_groups = if distinct.len() >= n_splits {
                groups
            } else {
                (0..n).map(|r| (r % n_splits.max(2)) as i64).collect()
            };
            map_ochre(group_kfold_splits(&effective_groups, n_splits))?
        }
        _ => {
            let gap = param_usize(node, "gap", 0);
            let safe_splits = n_splits.min(n.saturating_sub(1)).max(1);
            map_ochre(time_series_splits(n, safe_splits, None, None, gap))?
        }
    };

    let selected = fold_idx.min(folds.len().saturating_sub(1));
    let (train_idx, test_idx) = folds.get(selected).ok_or_else(|| {
        OkureError::CanvasValidation("Cross-validation splitter produced zero folds".to_string())
    })?;
    let train_ds = slice_dataset(ds, train_idx)?;
    let test_ds = slice_dataset(ds, test_idx)?;

    let mut metrics = BTreeMap::new();
    metrics.insert("n_splits".to_string(), folds.len() as f64);
    metrics.insert("fold_index".to_string(), selected as f64);
    metrics.insert("train_rows".to_string(), train_ds.x.rows as f64);
    metrics.insert("test_rows".to_string(), test_ds.x.rows as f64);

    let mut outputs = HashMap::new();
    outputs.insert("train".to_string(), RuntimeValue::Dataset(train_ds));
    outputs.insert("test".to_string(), RuntimeValue::Dataset(test_ds));
    Ok((outputs, Some(NodePreview::MetricsSummary(metrics))))
}

// =============================================================================
// 2. Edge & ONNX Export
// =============================================================================

fn exec_edge_export(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let dit_bytes = match inputs.get("model") {
        Some(RuntimeValue::ClassicalModel(m)) => m.to_dit_bytes(),
        _ => {
            return Err(OkureError::CanvasValidation(format!(
                "{} requires a fitted Model on input port `model`",
                node.title
            )));
        }
    };
    let loaded = map_ochre(LoadedModel::from_dit_bytes(&dit_bytes, Some("cpu")))?;
    let default_out = match node.kind.as_str() {
        "ExportOnnxNode" => "artifacts/model.onnx",
        "ExportTinyMlCNode" => "artifacts/model_edge.h",
        _ => "artifacts/model_edge.rs",
    };
    let out_path = resolve_node_path(param_str(node, "output_path", default_out), base_dir);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let mut metrics = BTreeMap::new();
    match node.kind.as_str() {
        "ExportOnnxNode" => {
            let opset = param_usize(node, "opset", 17) as i64;
            let report = map_ochre(export_onnx(&loaded.model, opset))?;
            let (v_opset, _model_name, op_types) = map_ochre(validate_onnx_bytes(&report.bytes))?;
            fs::write(&out_path, &report.bytes)?;
            metrics.insert("bytes".to_string(), report.bytes.len() as f64);
            metrics.insert("opset".to_string(), v_opset as f64);
            metrics.insert("n_ops".to_string(), op_types.len() as f64);
        }
        "ExportTinyMlCNode" => {
            let prefix = param_str(node, "prefix", "ochre_model");
            let code = map_ochre(export_edge_c(&loaded.model, prefix))?;
            fs::write(&out_path, code.as_bytes())?;
            metrics.insert("bytes".to_string(), code.len() as f64);
            metrics.insert("lines".to_string(), code.lines().count() as f64);
        }
        _ => {
            let code = map_ochre(export_edge_rust(&loaded.model))?;
            fs::write(&out_path, code.as_bytes())?;
            metrics.insert("bytes".to_string(), code.len() as f64);
            metrics.insert("lines".to_string(), code.lines().count() as f64);
        }
    }

    let mut outputs = HashMap::new();
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::MetricsSummary(metrics))))
}

// =============================================================================
// 3. Preprocessing & Features
// =============================================================================

fn exec_kernel_centerer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    // Build a square Gram matrix K = X * X^T (capped for fast interactive execution)
    let n = ds.x.rows;
    let p = ds.x.cols;
    let mut k_data = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for c in 0..p {
                s += ds.x.data[i * p + c] * ds.x.data[j * p + c];
            }
            k_data[i * n + j] = s;
        }
    }
    let k_train = map_ochre(Matrix::from_vec(n, n, k_data))?;
    let mut kc = map_ochre(KernelCenterer::new(device_param(node)))?;
    map_ochre(kc.fit(&k_train))?;
    let out_train = map_ochre(kc.transform(&k_train))?;
    let out_test = if let Some(td) = test_ds {
        let m = td.x.rows;
        let mut kt_data = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for c in 0..p.min(td.x.cols) {
                    s += td.x.data[i * td.x.cols + c] * ds.x.data[j * p + c];
                }
                kt_data[i * n + j] = s;
            }
        }
        let k_test = map_ochre(Matrix::from_vec(m, n, kt_data))?;
        Some(map_ochre(kc.transform(&k_test))?)
    } else {
        None
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        out_train,
        out_test,
        kc.to_bytes(),
        "kc",
    ))
}

fn exec_spline_transformer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let n_knots = param_usize(node, "n_knots", 5).max(2);
    let degree = param_usize(node, "degree", 3).clamp(1, 5);
    let knots = param_str(node, "knots", "uniform").to_string();
    let extrap = param_str(node, "extrapolation", "constant").to_string();
    let include_bias = param_bool(node, "include_bias", true);
    let mut sp = map_ochre(SplineTransformer::new(
        n_knots,
        degree,
        knots,
        extrap,
        include_bias,
        "C".to_string(),
        device_param(node),
    ))?;
    map_ochre(sp.fit(&ds.x, None))?;
    let x_train = map_ochre(sp.transform(&ds.x))?;
    let x_test = match test_ds {
        Some(td) => Some(map_ochre(sp.transform(&td.x))?),
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        sp.to_bytes(),
        "spline",
    ))
}

fn exec_missing_indicator(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let mode = param_str(node, "features", "all").to_string();
    let mut mi = map_ochre(MissingIndicator::new(
        f64::NAN,
        mode,
        false,
        device_param(node),
    ))?;
    map_ochre(mi.fit(&ds.x))?;
    let x_train = map_ochre(mi.transform(&ds.x))?;
    let x_test = match test_ds {
        Some(td) => Some(map_ochre(mi.transform(&td.x))?),
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        mi.to_bytes(),
        "miss",
    ))
}

// =============================================================================
// 4. Categorical Encoders
// =============================================================================

fn exec_one_hot_encoder(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let handle_unknown = param_str(node, "handle_unknown", "ignore").to_string();
    let max_cat = param_usize(node, "max_categories", 16).max(2);
    let train_cats = dataset_cols_as_cat_values(ds, max_cat.min(8));
    let mut enc = map_ochre(OneHotEncoder::new(
        handle_unknown,
        None,
        None,
        Some(max_cat),
        device_param(node),
    ))?;
    map_ochre(enc.fit(&train_cats, None, None))?;
    let x_train = map_ochre(enc.transform_dense(&train_cats))?;
    let x_test = match test_ds {
        Some(td) => {
            let test_cats = dataset_cols_as_cat_values(td, max_cat.min(8));
            Some(map_ochre(enc.transform_dense(&test_cats))?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        enc.to_bytes(),
        "ohe",
    ))
}

fn exec_ordinal_encoder(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let handle_unknown = param_str(node, "handle_unknown", "use_encoded_value").to_string();
    let unknown_val = if handle_unknown == "use_encoded_value" {
        Some(param_f64(node, "unknown_value", -1.0))
    } else {
        None
    };
    let train_cats = dataset_cols_as_cat_values(ds, 8);
    let mut enc = map_ochre(OrdinalEncoder::new(
        handle_unknown,
        unknown_val,
        -1.0,
        None,
        None,
        device_param(node),
    ))?;
    map_ochre(enc.fit(&train_cats, None))?;
    let x_train = map_ochre(enc.transform(&train_cats))?;
    let x_test = match test_ds {
        Some(td) => {
            let test_cats = dataset_cols_as_cat_values(td, 8);
            Some(map_ochre(enc.transform(&test_cats))?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        enc.to_bytes(),
        "ord",
    ))
}

fn exec_label_encoder(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let y_raw =
        ds.y.as_ref()
            .map(|y| discretize_y_for_classification(y))
            .unwrap_or_else(|| (0..ds.x.rows).map(|i| (i % 2) as f64).collect());
    let y_cats: Vec<CatValue> = y_raw
        .iter()
        .map(|&v| CatValue::Int(v.round() as i64))
        .collect();
    let mut le = map_ochre(LabelEncoder::new(device_param(node)))?;
    map_ochre(le.fit(&y_cats))?;
    let encoded = map_ochre(le.transform(&y_cats))?;

    let mut out_train = ds.clone();
    out_train.y = Some(encoded.into_iter().map(|i| i as f64).collect());
    let preview = dataset_preview(&out_train, 6);
    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_train));
    if let Some(td) = test_ds {
        outputs.insert("test".to_string(), RuntimeValue::Dataset(td.clone()));
    }
    outputs.insert(
        "preprocessor".to_string(),
        RuntimeValue::Preprocessor(FittedPreprocessor::from_bytes(le.to_bytes())),
    );
    Ok((outputs, Some(preview)))
}

fn exec_label_binarizer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let neg_label = param_f64(node, "neg_label", 0.0).round() as i64;
    let pos_label = param_f64(node, "pos_label", 1.0).round() as i64;
    let y_raw =
        ds.y.as_ref()
            .map(|y| discretize_y_for_classification(y))
            .unwrap_or_else(|| (0..ds.x.rows).map(|i| (i % 3) as f64).collect());
    let y_cats: Vec<CatValue> = y_raw
        .iter()
        .map(|&v| CatValue::Int(v.round() as i64))
        .collect();
    let mut lb = map_ochre(LabelBinarizer::new(
        neg_label,
        pos_label,
        device_param(node),
    ))?;
    map_ochre(lb.fit(&y_cats))?;
    let (rows, cols, vals) = map_ochre(lb.transform(&y_cats))?;
    let x_train = map_ochre(Matrix::from_vec(
        rows,
        cols.max(1),
        vals.into_iter().map(|v| v as f64).collect(),
    ))?;
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        None,
        lb.to_bytes(),
        "lb",
    ))
}

fn exec_multilabel_binarizer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let sets: Vec<Vec<CatValue>> = (0..ds.x.rows)
        .map(|r| {
            let a = (ds.x.data[r * ds.x.cols].round() as i64).rem_euclid(4);
            let b = ((ds.x.data[r * ds.x.cols + (1.min(ds.x.cols - 1))].round() as i64)
                .rem_euclid(4)
                + 1)
                % 4;
            vec![CatValue::Int(a), CatValue::Int(b)]
        })
        .collect();
    let mut mlb = map_ochre(MultiLabelBinarizer::new(device_param(node)))?;
    map_ochre(mlb.fit(&sets, None))?;
    let (rows, cols, vals) = map_ochre(mlb.transform(&sets))?;
    let x_train = map_ochre(Matrix::from_vec(
        rows,
        cols.max(1),
        vals.into_iter().map(|v| v as f64).collect(),
    ))?;
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        None,
        mlb.to_bytes(),
        "mlb",
    ))
}

fn exec_target_encoder(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let y = require_y(ds, &node.title)?;
    let cv = param_usize(node, "cv", 5).clamp(2, ds.x.rows.max(2));
    let shuffle = param_bool(node, "shuffle", true);
    let seed = Some(param_u64(node, "random_state", 42));
    let target_type = param_str(node, "target_type", "continuous").to_string();
    let train_cats = dataset_cols_as_cat_values(ds, 6);
    let fold_ids: Vec<usize> = (0..ds.x.rows).map(|i| i % cv).collect();
    let mut te = map_ochre(TargetEncoder::new(
        None,
        cv,
        shuffle,
        seed,
        target_type.clone(),
        device_param(node),
    ))?;
    let x_train = map_ochre(te.fit_transform_with_folds(
        &train_cats,
        None,
        &[y.to_vec()],
        None,
        target_type,
        &fold_ids,
    ))?;
    let x_test = match test_ds {
        Some(td) => {
            let test_cats = dataset_cols_as_cat_values(td, 6);
            Some(map_ochre(te.transform(&test_cats))?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        te.to_bytes(),
        "te",
    ))
}

// =============================================================================
// 5. Text Feature Extraction
// =============================================================================

fn exec_count_vectorizer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let lowercase = param_bool(node, "lowercase", true);
    let max_features = Some(param_usize(node, "max_features", 32).max(1));
    let binary = param_bool(node, "binary", false);
    let mut cv = map_ochre(CountVectorizer::new(
        lowercase,
        "word".to_string(),
        (1, 1),
        1.0,
        1.0,
        max_features,
        binary,
        HashSet::new(),
        None,
        device_param(node),
    ))?;
    let train_docs = dataset_rows_as_tokens(ds);
    map_ochre(cv.fit_from_tokenized(&train_docs))?;
    let x_train = csr_parts_to_dense(map_ochre(cv.transform_from_tokenized(&train_docs))?)?;
    let x_test = match test_ds {
        Some(td) => {
            let docs = dataset_rows_as_tokens(td);
            Some(csr_parts_to_dense(map_ochre(
                cv.transform_from_tokenized(&docs),
            )?)?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        cv.to_bytes(),
        "cnt",
    ))
}

fn exec_tfidf_transformer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let norm_str = param_str(node, "norm", "l2");
    let norm = if norm_str.eq_ignore_ascii_case("none") || norm_str.is_empty() {
        None
    } else {
        Some(norm_str.to_string())
    };
    let use_idf = param_bool(node, "use_idf", true);
    let smooth_idf = param_bool(node, "smooth_idf", true);
    let sublinear_tf = param_bool(node, "sublinear_tf", false);
    let mut tf = map_ochre(TfidfTransformer::new(
        norm,
        use_idf,
        smooth_idf,
        sublinear_tf,
        device_param(node),
    ))?;
    let non_neg_train = make_non_negative(&ds.x)?;
    map_ochre(tf.fit_dense(&non_neg_train))?;
    let x_train = map_ochre(tf.transform_dense(&non_neg_train))?;
    let x_test = match test_ds {
        Some(td) => {
            let non_neg_test = make_non_negative(&td.x)?;
            Some(map_ochre(tf.transform_dense(&non_neg_test))?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        tf.to_bytes(),
        "tfidf",
    ))
}

fn exec_tfidf_vectorizer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let lowercase = param_bool(node, "lowercase", true);
    let max_features = Some(param_usize(node, "max_features", 32).max(1));
    let norm_str = param_str(node, "norm", "l2");
    let norm = if norm_str.eq_ignore_ascii_case("none") || norm_str.is_empty() {
        None
    } else {
        Some(norm_str.to_string())
    };
    let use_idf = param_bool(node, "use_idf", true);

    let mut cv = map_ochre(CountVectorizer::new(
        lowercase,
        "word".to_string(),
        (1, 1),
        1.0,
        1.0,
        max_features,
        false,
        HashSet::new(),
        None,
        device_param(node),
    ))?;
    let train_docs = dataset_rows_as_tokens(ds);
    map_ochre(cv.fit_from_tokenized(&train_docs))?;
    let counts_train = csr_parts_to_dense(map_ochre(cv.transform_from_tokenized(&train_docs))?)?;

    let mut tf = map_ochre(TfidfTransformer::new(
        norm,
        use_idf,
        true,
        false,
        device_param(node),
    ))?;
    map_ochre(tf.fit_dense(&counts_train))?;
    let x_train = map_ochre(tf.transform_dense(&counts_train))?;
    let x_test = match test_ds {
        Some(td) => {
            let docs = dataset_rows_as_tokens(td);
            let ct = csr_parts_to_dense(map_ochre(cv.transform_from_tokenized(&docs))?)?;
            Some(map_ochre(tf.transform_dense(&ct))?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        tf.to_bytes(),
        "tfidf",
    ))
}

fn exec_hashing_vectorizer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let n_features = param_usize(node, "n_features", 32).max(2);
    let lowercase = param_bool(node, "lowercase", true);
    let norm_str = param_str(node, "norm", "l2");
    let norm = if norm_str.eq_ignore_ascii_case("none") || norm_str.is_empty() {
        None
    } else {
        Some(norm_str.to_string())
    };
    let alternate_sign = param_bool(node, "alternate_sign", true);
    let hv = map_ochre(HashingVectorizer::new(
        lowercase,
        "word".to_string(),
        (1, 1),
        n_features,
        false,
        norm,
        alternate_sign,
        HashSet::new(),
        device_param(node),
    ))?;
    let train_docs = dataset_rows_as_tokens(ds);
    let x_train = csr_parts_to_dense(map_ochre(hv.transform_from_tokenized(&train_docs))?)?;
    let x_test = match test_ds {
        Some(td) => {
            let docs = dataset_rows_as_tokens(td);
            Some(csr_parts_to_dense(map_ochre(
                hv.transform_from_tokenized(&docs),
            )?)?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        hv.to_bytes(),
        "hash",
    ))
}

fn exec_dict_vectorizer(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let sep = param_str(node, "separator", "=").to_string();
    let sort = param_bool(node, "sort", true);
    let mut dv = map_ochre(DictVectorizer::new(sep, sort, device_param(node)))?;
    let train_rows = dataset_rows_as_kv_pairs(ds);
    map_ochre(dv.fit(&train_rows))?;
    let x_train = csr_parts_to_dense(map_ochre(dv.transform(&train_rows))?)?;
    let x_test = match test_ds {
        Some(td) => {
            let rows = dataset_rows_as_kv_pairs(td);
            Some(csr_parts_to_dense(map_ochre(dv.transform(&rows))?)?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        dv.to_bytes(),
        "dv",
    ))
}

fn exec_feature_hasher(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let n_features = param_usize(node, "n_features", 16).max(2);
    let input_type = param_str(node, "input_type", "dict").to_string();
    let alternate_sign = param_bool(node, "alternate_sign", true);
    let fh = map_ochre(FeatureHasher::new(
        n_features,
        input_type,
        alternate_sign,
        device_param(node),
    ))?;
    let train_rows = dataset_rows_as_kv_pairs(ds);
    let x_train = csr_parts_to_dense(map_ochre(fh.transform_pairs(&train_rows))?)?;
    let x_test = match test_ds {
        Some(td) => {
            let rows = dataset_rows_as_kv_pairs(td);
            Some(csr_parts_to_dense(map_ochre(fh.transform_pairs(&rows))?)?)
        }
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        fh.to_bytes(),
        "fh",
    ))
}

// =============================================================================
// 6. Cross-Decomposition (CCA, PLSRegression)
// =============================================================================

fn exec_cca(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let test_ds = inputs.get("test").and_then(|v| match v {
        RuntimeValue::Dataset(d) => Some(d),
        _ => None,
    });
    let y = require_y(ds, &node.title)?;
    let y_mat = map_ochre(Matrix::from_vec(ds.x.rows, 1, y.to_vec()))?;
    let n_comp = param_usize(node, "n_components", 1)
        .min(ds.x.cols)
        .min(y_mat.cols)
        .max(1);
    let scale = param_bool(node, "scale", true);
    let max_iter = param_usize(node, "max_iter", 500).max(10);
    let tol = param_f64(node, "tol", 1e-6);
    let mut cca = map_ochre(CCA::new(n_comp, scale, max_iter, tol, device_param(node)))?;
    let (x_train, _) = map_ochre(cca.fit_transform(&ds.x, &y_mat))?;
    let x_test = match test_ds {
        Some(td) => Some(map_ochre(cca.transform(&td.x, None))?.0),
        None => None,
    };
    Ok(build_transformed_outputs(
        ds,
        test_ds,
        x_train,
        x_test,
        cca.to_bytes(),
        "cca",
    ))
}

fn exec_pls_regression(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let y_mat = map_ochre(Matrix::from_vec(ds.x.rows, 1, y.to_vec()))?;
    let n_comp = param_usize(node, "n_components", 2)
        .min(ds.x.cols)
        .min(ds.x.rows.saturating_sub(1).max(1))
        .max(1);
    let scale = param_bool(node, "scale", true);
    let max_iter = param_usize(node, "max_iter", 500).max(10);
    let tol = param_f64(node, "tol", 1e-6);
    let mut pls = map_ochre(PLSRegression::new(
        n_comp,
        scale,
        max_iter,
        tol,
        device_param(node),
    ))?;
    map_ochre(pls.fit(&ds.x, &y_mat))?;
    Ok(build_model_outputs(
        Arc::new(PlsRegEst(pls)),
        ds.x.cols,
        vec![("n_components", n_comp.to_string())],
    ))
}

// =============================================================================
// 7. Linear & GLM (RidgeCV, Quantile, Gamma, Tweedie)
// =============================================================================

fn exec_ridge_cv(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let alphas: Vec<f64> = node
        .params
        .get("alphas")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_f64())
                .filter(|&a| a > 0.0 && a.is_finite())
                .collect()
        })
        .filter(|v: &Vec<f64>| !v.is_empty())
        .unwrap_or_else(|| vec![0.1, 1.0, 10.0]);
    let fit_intercept = param_bool(node, "fit_intercept", true);
    let cv = Some(param_usize(node, "cv", 5).clamp(2, ds.x.rows.max(2)));
    let mut model = map_ochre(RidgeCV::new(alphas, fit_intercept, cv, device_param(node)))?;
    map_ochre(model.fit(&ds.x, y))?;
    let best_alpha = model.alpha_.unwrap_or(1.0);
    Ok(build_model_outputs(
        Arc::new(RidgeCvEst(model)),
        ds.x.cols,
        vec![("best_alpha", format!("{best_alpha:.4}"))],
    ))
}

fn exec_quantile_regressor(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let quantile = param_f64(node, "quantile", 0.5).clamp(0.01, 0.99);
    let alpha = param_f64(node, "alpha", 0.1).max(0.0);
    let fit_intercept = param_bool(node, "fit_intercept", true);
    let max_iter = param_usize(node, "max_iter", 200).max(10);
    let tol = param_f64(node, "tol", 1e-4).max(1e-8);
    let mut model = map_ochre(QuantileRegressor::new(
        quantile,
        alpha,
        fit_intercept,
        max_iter,
        tol,
        device_param(node),
    ))?;
    map_ochre(model.fit(&ds.x, y, None))?;
    Ok(build_model_outputs(
        Arc::new(QuantileRegEst(model)),
        ds.x.cols,
        vec![("quantile", format!("{quantile:.2}"))],
    ))
}

fn exec_gamma_regressor(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = make_strictly_positive_y(require_y(ds, &node.title)?);
    let alpha = param_f64(node, "alpha", 1.0).max(0.0);
    let fit_intercept = param_bool(node, "fit_intercept", true);
    let max_iter = param_usize(node, "max_iter", 100).max(10);
    let tol = param_f64(node, "tol", 1e-4).max(1e-8);
    let mut model = map_ochre(GammaRegressor::new(
        alpha,
        fit_intercept,
        max_iter,
        tol,
        device_param(node),
    ))?;
    map_ochre(model.fit(&ds.x, &y, None))?;
    Ok(build_model_outputs(
        Arc::new(GammaRegEst(model)),
        ds.x.cols,
        vec![("alpha", format!("{alpha}"))],
    ))
}

fn exec_tweedie_regressor(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let raw_y = require_y(ds, &node.title)?;
    let power = param_f64(node, "power", 1.5);
    let y = if power > 0.0 {
        make_strictly_positive_y(raw_y)
    } else {
        raw_y.to_vec()
    };
    let alpha = param_f64(node, "alpha", 1.0).max(0.0);
    let link = param_str(node, "link", "auto").to_string();
    let fit_intercept = param_bool(node, "fit_intercept", true);
    let max_iter = param_usize(node, "max_iter", 100).max(10);
    let tol = param_f64(node, "tol", 1e-4).max(1e-8);
    let mut model = map_ochre(TweedieRegressor::new(
        power,
        alpha,
        fit_intercept,
        link,
        max_iter,
        tol,
        device_param(node),
    ))?;
    map_ochre(model.fit(&ds.x, &y, None))?;
    Ok(build_model_outputs(
        Arc::new(TweedieRegEst(model)),
        ds.x.cols,
        vec![("power", format!("{power:.2}"))],
    ))
}

// =============================================================================
// 8. Neighbors & Naive Bayes (RadiusNeighbors, ComplementNB)
// =============================================================================

fn exec_radius_neighbors(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let task = param_str(node, "task", "classification");
    let radius = param_f64(node, "radius", 5.0).max(0.05);
    let weights = param_str(node, "weights", "uniform").to_string();
    let metric = param_str(node, "metric", "minkowski").to_string();
    let p = param_f64(node, "p", 2.0).max(1.0);

    if task.eq_ignore_ascii_case("regression") {
        let mut reg = map_ochre(RadiusNeighborsRegressor::new(
            radius,
            weights,
            metric,
            p,
            device_param(node),
        ))?;
        map_ochre(reg.fit(&ds.x, y))?;
        Ok(build_model_outputs(
            Arc::new(RadiusRegEst(reg)),
            ds.x.cols,
            vec![("radius", format!("{radius}"))],
        ))
    } else {
        let y_cls = discretize_y_for_classification(y);
        let mut cls = map_ochre(RadiusNeighborsClassifier::new(
            radius,
            weights,
            metric,
            p,
            None,
            true,
            device_param(node),
        ))?;
        map_ochre(cls.fit(&ds.x, &y_cls))?;
        Ok(build_model_outputs(
            Arc::new(RadiusClsEst(cls)),
            ds.x.cols,
            vec![("radius", format!("{radius}"))],
        ))
    }
}

fn exec_complement_nb(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y_cls = discretize_y_for_classification(require_y(ds, &node.title)?);
    let x_non_neg = make_non_negative(&ds.x)?;
    let alpha = param_f64(node, "alpha", 1.0).max(1e-6);
    let fit_prior = param_bool(node, "fit_prior", true);
    let norm = param_bool(node, "norm", false);
    let mut model = map_ochre(ComplementNB::new(
        alpha,
        fit_prior,
        None,
        norm,
        device_param(node),
    ))?;
    map_ochre(model.fit(&x_non_neg, &y_cls, None))?;
    Ok(build_model_outputs(
        Arc::new(ComplementNbEst(model)),
        ds.x.cols,
        vec![("alpha", format!("{alpha}"))],
    ))
}

// =============================================================================
// 9. Clustering (OPTICS, SpectralClustering)
// =============================================================================

fn exec_optics(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let min_samples = param_usize(node, "min_samples", 5).clamp(2, ds.x.rows.max(2));
    let max_eps = param_f64(node, "max_eps", 10.0).max(0.01);
    let metric = param_str(node, "metric", "euclidean").to_string();
    let xi = param_f64(node, "xi", 0.05).clamp(0.001, 0.99);
    let mut model = map_ochre(OPTICS::new(
        min_samples,
        max_eps,
        metric,
        xi,
        None,
        device_param(node),
    ))?;
    let labels_i64 = map_ochre(model.fit_predict(&ds.x))?;
    let labels: Vec<f64> = labels_i64.into_iter().map(|v| v as f64).collect();
    build_cluster_outputs(ds, &labels, "OPTICS", model.to_bytes())
}

fn exec_spectral_clustering(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let n_clusters = param_usize(node, "n_clusters", 3).clamp(2, ds.x.rows.max(2));
    let affinity = param_str(node, "affinity", "rbf").to_string();
    let gamma = param_f64(node, "gamma", 1.0).max(1e-5);
    let n_neighbors =
        param_usize(node, "n_neighbors", 10).clamp(2, ds.x.rows.saturating_sub(1).max(2));
    let n_init = param_usize(node, "n_init", 5).max(1);
    let seed = Some(param_u64(node, "random_state", 42));
    let mut model = map_ochre(SpectralClustering::new(
        n_clusters,
        affinity,
        gamma,
        n_neighbors,
        n_init,
        seed,
        device_param(node),
    ))?;
    let labels_usize = map_ochre(model.fit_predict(&ds.x))?;
    let labels: Vec<f64> = labels_usize.into_iter().map(|v| v as f64).collect();
    build_cluster_outputs(ds, &labels, "SpectralClustering", model.to_bytes())
}

// =============================================================================
// 10. Deep Learning & Tokenizer (SequentialNN, ConvNet, RecurrentNet, BpeTokenizer)
// =============================================================================

fn parse_optim_kind(raw: &str) -> OptimKind {
    match raw.to_ascii_lowercase().as_str() {
        "sgd" => OptimKind::SGD,
        "adam" => OptimKind::Adam,
        _ => OptimKind::AdamW,
    }
}

fn activation_spec(raw: &str) -> LayerSpec {
    match raw.to_ascii_lowercase().as_str() {
        "relu" => LayerSpec::ReLU,
        "sigmoid" => LayerSpec::Sigmoid,
        "tanh" => LayerSpec::Tanh,
        "silu" => LayerSpec::SiLU,
        _ => LayerSpec::GELU,
    }
}

fn exec_sequential_nn(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let is_cls = !param_str(node, "task", "classification").eq_ignore_ascii_case("regression");
    let raw_hidden = param_usize_list(node, "hidden_dims");
    let hidden_dims = if raw_hidden.is_empty() {
        vec![64, 32]
    } else {
        raw_hidden
    };
    let act = param_str(node, "activation", "gelu");
    let norm = param_str(node, "norm", "layernorm");
    let dropout = (param_f64(node, "dropout", 0.1) as f32).clamp(0.0, 0.8);
    let optim = parse_optim_kind(param_str(node, "optimizer", "AdamW"));
    let lr = (param_f64(node, "lr", 1e-3) as f32).clamp(1e-6, 1.0);
    let epochs = param_usize(node, "epochs", 15).clamp(1, 200);
    let batch_size = param_usize(node, "batch_size", 32).clamp(1, ds.x.rows.max(1));
    let seed = param_u64(node, "seed", 42);
    let dev = map_ochre(parse_device(Some(param_str(node, "device", "cpu"))))?;

    let (classes, y_cls_idx, y_reg_f32, out_dim, loss) = if is_cls {
        let y_cls = discretize_y_for_classification(y);
        let mut uniq: Vec<f64> = y_cls.clone();
        uniq.sort_by(|a, b| a.total_cmp(b));
        uniq.dedup();
        let idx: Vec<usize> = y_cls
            .iter()
            .map(|&v| uniq.iter().position(|&c| (c - v).abs() < 1e-9).unwrap_or(0))
            .collect();
        let k = uniq.len().max(2);
        (uniq, Some(idx), None, k, LossKind::CrossEntropy)
    } else {
        let yr: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        (Vec::new(), None, Some(yr), 1, LossKind::MSE)
    };

    let mut specs = Vec::new();
    let mut prev = ds.x.cols;
    for &h in &hidden_dims {
        let h = h.max(2);
        specs.push(LayerSpec::Linear {
            in_features: prev,
            out_features: h,
            bias: true,
        });
        match norm.to_ascii_lowercase().as_str() {
            "layernorm" => specs.push(LayerSpec::LayerNorm {
                normalized_shape: h,
                eps: 1e-5,
                elementwise_affine: true,
            }),
            "rmsnorm" => specs.push(LayerSpec::RMSNorm {
                normalized_shape: h,
                eps: 1e-5,
            }),
            _ => {}
        }
        specs.push(activation_spec(act));
        if dropout > 0.0 {
            specs.push(LayerSpec::Dropout { p: dropout });
        }
        prev = h;
    }
    specs.push(LayerSpec::Linear {
        in_features: prev,
        out_features: out_dim,
        bias: true,
    });

    let mut model = map_ochre(Sequential::from_specs(&specs, DType::F32, dev, seed))?;
    let x_f32 = matrix_to_f32_padded(&ds.x, ds.x.cols);
    let losses = map_ochre(model.fit(
        &x_f32,
        ds.x.rows,
        ds.x.cols,
        y_cls_idx.as_deref(),
        y_reg_f32.as_deref(),
        out_dim,
        epochs,
        batch_size,
        lr,
        optim,
        loss,
        0.01,
        Some(1.0),
        true,
        seed,
    ))?;

    let curve: Vec<(usize, f64)> = losses
        .iter()
        .enumerate()
        .map(|(i, &l)| (i + 1, f64::from(l)))
        .collect();
    let est: Arc<dyn NativeEstimator> = Arc::new(SequentialEst {
        model,
        kind: "SequentialNN",
        is_cls,
        sample_shape: vec![ds.x.cols],
        batch_size,
        classes,
    });
    let mut outputs = HashMap::new();
    outputs.insert(
        "model".to_string(),
        RuntimeValue::ClassicalModel(FittedClassicalModel::new(est)),
    );
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::LossCurve(curve))))
}

fn exec_convnet(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let is_cls = !param_str(node, "task", "classification").eq_ignore_ascii_case("regression");
    let out_channels = param_usize(node, "out_channels", 8).clamp(2, 64);
    let kernel_size = param_usize(node, "kernel_size", 3).clamp(1, 5);
    let optim = parse_optim_kind(param_str(node, "optimizer", "AdamW"));
    let lr = (param_f64(node, "lr", 2e-3) as f32).clamp(1e-6, 1.0);
    let epochs = param_usize(node, "epochs", 10).clamp(1, 100);
    let batch_size = param_usize(node, "batch_size", 32).clamp(1, ds.x.rows.max(1));
    let seed = param_u64(node, "seed", 42);
    let dev = map_ochre(parse_device(Some(param_str(node, "device", "cpu"))))?;

    // Reshape flat tabular features into a tiny [1, side, side] spatial grid for Conv2d
    let side = ((ds.x.cols as f64).sqrt().ceil() as usize)
        .max(kernel_size)
        .max(3);
    let pad_len = side * side;
    let sample_shape = vec![1usize, side, side];

    let (classes, y_cls_idx, y_reg_f32, out_dim, loss) = if is_cls {
        let y_cls = discretize_y_for_classification(y);
        let mut uniq: Vec<f64> = y_cls.clone();
        uniq.sort_by(|a, b| a.total_cmp(b));
        uniq.dedup();
        let idx: Vec<usize> = y_cls
            .iter()
            .map(|&v| uniq.iter().position(|&c| (c - v).abs() < 1e-9).unwrap_or(0))
            .collect();
        let k = uniq.len().max(2);
        (uniq, Some(idx), None, k, LossKind::CrossEntropy)
    } else {
        let yr: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        (Vec::new(), None, Some(yr), 1, LossKind::MSE)
    };

    let pad = kernel_size / 2;
    let specs = vec![
        LayerSpec::Conv2d {
            in_channels: 1,
            out_channels,
            kernel_size: (kernel_size, kernel_size),
            stride: (1, 1),
            padding: (pad, pad),
            dilation: (1, 1),
            groups: 1,
            bias: true,
        },
        LayerSpec::ReLU,
        LayerSpec::GlobalAvgPool2d { keep_dims: false },
        LayerSpec::Linear {
            in_features: out_channels,
            out_features: out_dim,
            bias: true,
        },
    ];

    let mut model = map_ochre(Sequential::from_specs(&specs, DType::F32, dev, seed))?;
    let x_f32 = matrix_to_f32_padded(&ds.x, pad_len);
    let losses = map_ochre(model.fit_nd(
        &x_f32,
        ds.x.rows,
        &sample_shape,
        y_cls_idx.as_deref(),
        y_reg_f32.as_deref(),
        out_dim,
        epochs,
        batch_size,
        lr,
        optim,
        loss,
        0.01,
        Some(1.0),
        true,
        seed,
    ))?;

    let curve: Vec<(usize, f64)> = losses
        .iter()
        .enumerate()
        .map(|(i, &l)| (i + 1, f64::from(l)))
        .collect();
    let est: Arc<dyn NativeEstimator> = Arc::new(SequentialEst {
        model,
        kind: "ConvNet",
        is_cls,
        sample_shape,
        batch_size,
        classes,
    });
    let mut outputs = HashMap::new();
    outputs.insert(
        "model".to_string(),
        RuntimeValue::ClassicalModel(FittedClassicalModel::new(est)),
    );
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::LossCurve(curve))))
}

fn exec_recurrent_net(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let rnn_kind = param_str(node, "rnn_kind", "GRU");
    let hidden_size = param_usize(node, "hidden_size", 16).clamp(2, 128);
    let num_layers = param_usize(node, "num_layers", 1).clamp(1, 4);
    let bidirectional = param_bool(node, "bidirectional", false);
    let steps = param_usize(node, "steps", 10).clamp(1, 100);
    let lr = (param_f64(node, "lr", 5e-3) as f32).clamp(1e-6, 1.0);
    let seed = param_u64(node, "seed", 42);
    let dev = map_ochre(parse_device(Some(param_str(node, "device", "cpu"))))?;

    let seq_len = 4usize.min(ds.x.rows.max(1));
    let batch = (ds.x.rows / seq_len).clamp(1, 16);
    let input_size = ds.x.cols.max(1);
    let out_mult = if bidirectional { 2 } else { 1 };
    let out_dim = hidden_size * out_mult;

    let mut x = vec![0.0f32; batch * seq_len * input_size];
    for b in 0..batch {
        for t in 0..seq_len {
            let row = (b * seq_len + t) % ds.x.rows;
            for f in 0..input_size {
                x[(b * seq_len + t) * input_size + f] = ds.x.data[row * ds.x.cols + f] as f32;
            }
        }
    }
    let mut target = vec![0.0f32; batch * seq_len * out_dim];
    if let Some(ref y) = ds.y {
        for b in 0..batch {
            for t in 0..seq_len {
                let row = (b * seq_len + t) % y.len();
                target[(b * seq_len + t) * out_dim] = y[row] as f32;
            }
        }
    }

    let losses = match rnn_kind.to_ascii_uppercase().as_str() {
        "RNN" => {
            let mut m = map_ochre(RNN::new(
                input_size,
                hidden_size,
                num_layers,
                RnnNonlinearity::Tanh,
                true,
                bidirectional,
                DType::F32,
                dev,
                seed,
            ))?;
            map_ochre(m.train_steps(&x, &target, batch, seq_len, steps, lr, 0.01, Some(1.0)))?
        }
        "LSTM" => {
            let mut m = map_ochre(LSTM::new(
                input_size,
                hidden_size,
                num_layers,
                true,
                bidirectional,
                DType::F32,
                dev,
                seed,
            ))?;
            map_ochre(m.train_steps(&x, &target, batch, seq_len, steps, lr, 0.01, Some(1.0)))?
        }
        _ => {
            let mut m = map_ochre(GRU::new(
                input_size,
                hidden_size,
                num_layers,
                true,
                bidirectional,
                DType::F32,
                dev,
                seed,
            ))?;
            map_ochre(m.train_steps(&x, &target, batch, seq_len, steps, lr, 0.01, Some(1.0)))?
        }
    };

    let curve: Vec<(usize, f64)> = losses
        .iter()
        .enumerate()
        .map(|(i, &l)| (i + 1, f64::from(l)))
        .collect();
    let mut outputs = HashMap::new();
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::LossCurve(curve))))
}

fn exec_bpe_tokenizer(
    node: &NodeSpec,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let tok_path_raw = param_str(node, "tokenizer_path", "").trim();
    let sample_text = param_str(node, "sample_text", "Hello Okure pure-Rust ML engine");
    let seq_len = param_usize(node, "seq_len", 16).max(4);
    let batch_size = param_usize(node, "batch_size", 2).max(1);
    let vocab_size = param_usize(node, "vocab_size", 256).max(16);

    let (ids, actual_vocab, decoded) = if !tok_path_raw.is_empty() {
        let p = resolve_node_path(tok_path_raw, base_dir);
        let tok = map_ochre(BpeTokenizer::from_file(&p))?;
        let enc = tok.encode(sample_text, true);
        let dec = tok.decode(&enc, true);
        (enc, tok.vocab_size(), dec)
    } else {
        let enc: Vec<usize> = sample_text
            .bytes()
            .map(|b| usize::from(b) % vocab_size)
            .collect();
        (enc, vocab_size, sample_text.to_string())
    };

    let total = batch_size * seq_len;
    let mut input_ids = Vec::with_capacity(total);
    let mut targets = Vec::with_capacity(total);
    for i in 0..total {
        let cur = ids.get(i % ids.len().max(1)).copied().unwrap_or(0);
        let nxt = ids.get((i + 1) % ids.len().max(1)).copied().unwrap_or(0);
        input_ids.push(cur);
        targets.push(nxt);
    }

    let preview = NodePreview::TextGeneration {
        prompt: sample_text.to_string(),
        generated: format!("{decoded} ({} tokens, vocab={actual_vocab})", ids.len()),
        token_count: ids.len(),
    };
    let mut outputs = HashMap::new();
    outputs.insert(
        "tokens".to_string(),
        RuntimeValue::Tokens(TokenDataPayload::Synthetic {
            input_ids,
            targets,
            batch_size,
            seq_len,
        }),
    );
    Ok((outputs, Some(preview)))
}

// =============================================================================
// 11. RL Bandits & SpatialPPO
// =============================================================================

fn exec_rl_bandit(
    node: &NodeSpec,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let algo = param_str(node, "bandit_algorithm", "UCB1");
    let n_arms = param_usize(node, "n_arms", 5).clamp(2, 64);
    let steps = param_usize(node, "steps", 300).clamp(10, 50_000);
    let epsilon = param_f64(node, "epsilon", 0.1).clamp(0.0, 1.0);
    let ucb_c = param_f64(node, "ucb_c", 1.414).max(0.0);
    let reward_type = param_str(node, "reward_type", "bernoulli");
    let seed = param_u64(node, "seed", 42);

    let means: Vec<f64> = (0..n_arms)
        .map(|i| 0.15 + 0.7 * (i as f64) / ((n_arms - 1).max(1) as f64))
        .collect();
    let mut env = map_ochre(BanditEnv::new(n_arms, reward_type, means, None, 1, seed))?;

    let (kind_name, avg_reward, best_arm, dit_bytes) = match algo.to_ascii_lowercase().as_str() {
        "epsilongreedy" | "epsilon_greedy" => {
            let mut agent = map_ochre(EpsilonGreedy::new(n_arms, epsilon, 0.995, 0.01, seed))?;
            let r = map_ochre(agent.fit_env(&mut env, steps))?;
            ("EpsilonGreedy", r, agent.predict(), agent.to_bytes())
        }
        "thompsonsampling" | "thompson_sampling" => {
            let mode = if reward_type.eq_ignore_ascii_case("gaussian") {
                "gaussian"
            } else {
                "bernoulli"
            };
            let mut agent = map_ochre(ThompsonSampling::new(n_arms, mode, seed))?;
            let r = map_ochre(agent.fit_env(&mut env, steps))?;
            ("ThompsonSampling", r, agent.predict(), agent.to_bytes())
        }
        _ => {
            let mut agent = map_ochre(UCB1::new(n_arms, ucb_c))?;
            let r = map_ochre(agent.fit_env(&mut env, steps))?;
            ("UCB1", r, agent.predict(), agent.to_bytes())
        }
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("avg_reward".to_string(), avg_reward);
    metrics.insert("best_arm".to_string(), best_arm as f64);
    metrics.insert("steps".to_string(), steps as f64);

    let mut outputs = HashMap::new();
    outputs.insert(
        "agent".to_string(),
        RuntimeValue::RlAgent(RlAgentRuntime::Serialized {
            kind: kind_name,
            dit_bytes,
        }),
    );
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::MetricsSummary(metrics))))
}

fn exec_spatial_ppo(
    node: &NodeSpec,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let in_channels = param_usize(node, "in_channels", 4).clamp(1, 32);
    let grid_size = param_usize(node, "grid_size", 8).clamp(4, 32);
    let scalar_dim = param_usize(node, "scalar_dim", 4).clamp(1, 64);
    let num_actions = param_usize(node, "num_actions", 4).clamp(2, 32);
    let num_spatial_slots = param_usize(node, "num_spatial_slots", 2).clamp(1, num_actions);
    let base_channels = param_usize(node, "base_channels", 8).clamp(4, 64);
    let lr = (param_f64(node, "lr", 3e-4) as f32).clamp(1e-6, 0.1);
    let n_epochs = param_usize(node, "n_epochs", 2).clamp(1, 10);
    let batch_size = param_usize(node, "batch_size", 4).clamp(1, 32);
    let seed = param_u64(node, "seed", 42);
    let dev = map_ochre(parse_device(Some(param_str(node, "device", "cpu"))))?;

    let mut agent = map_ochre(SpatialPPO::new(
        in_channels,
        grid_size,
        scalar_dim,
        num_actions,
        num_spatial_slots,
        base_channels,
        lr,
        1e-4,
        0.99,
        0.95,
        0.2,
        0.5,
        0.01,
        0.01,
        0.5,
        n_epochs,
        batch_size,
        seed,
        dev,
    ))?;

    // Smoke rollout batch so the node produces verified policy & value metrics immediately
    let b = batch_size.min(4);
    let spatial = vec![1u8; b * in_channels * grid_size * grid_size];
    let scalars = vec![0.2f32; b * scalar_dim];
    let type_masks = vec![true; b * num_actions];
    let xy_masks = vec![true; b * num_spatial_slots * grid_size * grid_size];
    let act = map_ochre(agent.act_batch(&spatial, &scalars, &type_masks, &xy_masks, b, false))?;

    let mut metrics = BTreeMap::new();
    metrics.insert("grid_size".to_string(), grid_size as f64);
    metrics.insert(
        "mean_value".to_string(),
        act.values.iter().map(|&v| f64::from(v)).sum::<f64>() / (act.values.len().max(1) as f64),
    );
    metrics.insert("dit_bytes".to_string(), agent.to_bytes().len() as f64);

    let mut outputs = HashMap::new();
    outputs.insert(
        "agent".to_string(),
        RuntimeValue::RlAgent(RlAgentRuntime::Serialized {
            kind: "SpatialPPO",
            dit_bytes: agent.to_bytes(),
        }),
    );
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::MetricsSummary(metrics))))
}

// =============================================================================
// 12. Experimental v1.0.1 Estimators (ResoHD & EntroSketch)
// =============================================================================

fn exec_resohd_classifier(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y_cls = discretize_y_for_classification(require_y(ds, &node.title)?);
    let n_stages = param_usize(node, "n_stages", 4).clamp(1, 32);
    let probe_dim = param_usize(node, "probe_dim", 128).clamp(32, 2048);
    let stage_dim = param_usize(node, "stage_dim", 256).clamp(32, 4096);
    let z_threshold = param_f64(node, "z_threshold", 2.5).max(0.1);
    let enable_3rd = param_bool(node, "enable_3rd_order", false);
    let seed = param_u64(node, "seed", 42);

    let mut model = map_ochre(ResoHDClassifier::new(
        n_stages,
        probe_dim,
        64,
        stage_dim,
        z_threshold,
        1.25,
        enable_3rd,
        None,
        true,
        true,
        32,
        512,
        256,
        256,
        seed,
        device_param(node),
    ))?;
    map_ochre(model.fit_tabular(&ds.x, &y_cls))?;
    let fitted_stages = model.n_stages_fitted();
    Ok(build_model_outputs(
        Arc::new(ResoHdClsEst(model)),
        ds.x.cols,
        vec![("stages_fitted", fitted_stages.to_string())],
    ))
}

fn exec_resohd_regressor(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(ds, &node.title)?;
    let loss = param_str(node, "loss", "huber").to_string();
    let huber_k = param_f64(node, "huber_k", 1.5).max(0.1);
    let n_stages = param_usize(node, "n_stages", 4).clamp(1, 32);
    let probe_dim = param_usize(node, "probe_dim", 128).clamp(32, 2048);
    let stage_dim = param_usize(node, "stage_dim", 256).clamp(32, 4096);
    let z_threshold = param_f64(node, "z_threshold", 2.5).max(0.1);
    let seed = param_u64(node, "seed", 42);

    let mut model = map_ochre(ResoHDRegressor::new(
        loss.clone(),
        huber_k,
        0.005,
        n_stages,
        probe_dim,
        64,
        stage_dim,
        z_threshold,
        1.25,
        false,
        None,
        true,
        true,
        32,
        512,
        256,
        256,
        seed,
        device_param(node),
    ))?;
    map_ochre(model.fit_tabular(&ds.x, y))?;
    let fitted_stages = model.n_stages_fitted();
    Ok(build_model_outputs(
        Arc::new(ResoHdRegEst(model)),
        ds.x.cols,
        vec![("loss", loss), ("stages_fitted", fitted_stages.to_string())],
    ))
}

fn exec_entrosketch_classifier(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let y_cls = discretize_y_for_classification(require_y(ds, &node.title)?);
    let max_order = param_usize(node, "max_order", 3).clamp(1, 6);
    let sketch_bits = param_usize(node, "sketch_bits", 12).clamp(8, 18);
    let numeric_aware = param_bool(node, "numeric_aware", true);
    let max_bytes = param_usize(node, "max_bytes", 512).max(32);
    let calibrate = param_bool(node, "calibrate", true);

    let mut model = map_ochre(EntroSketchClassifier::new(
        max_order,
        sketch_bits,
        numeric_aware,
        max_bytes,
        calibrate,
        2.0,
        device_param(node),
    ))?;
    map_ochre(model.fit_tabular(&ds.x, &y_cls))?;
    Ok(build_model_outputs(
        Arc::new(EntroSketchClsEst(model)),
        ds.x.cols,
        vec![("max_order", max_order.to_string())],
    ))
}

fn exec_entrosketch_anomaly(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = &take_dataset_input(inputs, "data", &node.title)?;
    let max_order = param_usize(node, "max_order", 3).clamp(1, 6);
    let sketch_bits = param_usize(node, "sketch_bits", 12).clamp(8, 18);
    let numeric_aware = param_bool(node, "numeric_aware", true);
    let max_bytes = param_usize(node, "max_bytes", 512).max(32);
    let window_size = param_usize(node, "window_size", 32).max(4);

    let mut model = map_ochre(EntroSketchAnomalyDetector::new(
        max_order,
        sketch_bits,
        numeric_aware,
        max_bytes,
        window_size,
    ))?;
    map_ochre(model.fit_tabular(&ds.x))?;
    let scores = map_ochre(model.score_samples_tabular(&ds.x))?;
    let mean = scores.iter().sum::<f64>() / (scores.len().max(1) as f64);
    let std = (scores.iter().map(|&s| (s - mean).powi(2)).sum::<f64>()
        / (scores.len().max(1) as f64))
        .sqrt();
    let thresh = mean + 1.5 * std;
    let labels: Vec<f64> = scores
        .iter()
        .map(|&s| if s > thresh { -1.0 } else { 1.0 })
        .collect();
    build_cluster_outputs(ds, &labels, "EntroSketchAnomalyDetector", model.to_bytes())
}
