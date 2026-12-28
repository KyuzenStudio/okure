//! Extended pure-Rust classical ML, preprocessing, decomposition, clustering, anomaly,
//! and neural-network node executors backed directly by `ochreml`.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use ochreml::boosting::{
    AdaBoostClassifier, AdaBoostRegressor, GradientBoostingClassifier, GradientBoostingRegressor,
};
use ochreml::cluster::{KMeans, MiniBatchKMeans};
use ochreml::cluster_advanced::{AgglomerativeClustering, DBSCAN, LocalOutlierFactor};
use ochreml::cross_decomposition::NMF;
use ochreml::decision_tree::{DecisionTreeClassifier, DecisionTreeRegressor};
use ochreml::decomposition::TruncatedSVD;
use ochreml::discriminant::{LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis};
use ochreml::feature_selection::{SelectKBest, SelectPercentile, VarianceThreshold};
use ochreml::forest::{
    ExtraTreesClassifier, ExtraTreesRegressor, IsolationForest, RandomForestClassifier,
    RandomForestRegressor,
};
use ochreml::gaussian_process::{GaussianProcessClassifier, GaussianProcessRegressor};
use ochreml::glm::{HuberRegressor, PoissonRegressor};
use ochreml::hist_gradient_boosting::{
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
};
use ochreml::kernel_approx::RBFSampler;
use ochreml::kernel_models::{KernelPCA, KernelRidge, OneClassSVM, SVC, SVR};
use ochreml::linear_regression::LinearRegression;
use ochreml::linear_svm::{LinearSVC, LinearSVR};
use ochreml::logistic_regression::LogisticRegression;
use ochreml::manifold::{MDS, TSNE};
use ochreml::matrix::Matrix;
use ochreml::mixture::GaussianMixture;
use ochreml::naive_bayes::{BernoulliNB, GaussianNB, MultinomialNB};
use ochreml::neighbors::{KNeighborsClassifier, KNeighborsRegressor};
use ochreml::neural_network::{MLPClassifier, MLPRegressor};
use ochreml::preprocessing::encoders::CatValue;
use ochreml::preprocessing::features::PolynomialFeatures;
use ochreml::preprocessing::impute::{KNNImputer, SimpleImputer};
use ochreml::preprocessing::scalers::{MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler};
use ochreml::preprocessing::transforms::{
    Binarizer, KBinsDiscretizer, PowerTransformer, QuantileTransformer,
};
use ochreml::ridge::{Ridge, RidgeClassifier};
use ochreml::sgd::{SGDClassifier, SGDRegressor};
use ochreml::sparse_linear::{ElasticNet, Lasso};

use okure_core::canvas::NodeSpec;
use okure_core::error::{OkureError, OkureResult};

use crate::executor::{
    FittedClassicalModel, FittedPreprocessor, NodePreview, RuntimeValue, TabularDataset,
    dataset_preview, map_ochre, require_y, take_dataset_input,
};
use crate::preflight::{
    param_bool, param_f64, param_str, param_u64, param_usize, param_usize_list,
};

/// Trait implemented by all fitted pure-Rust estimators so `SaveDit` and `MetricsEval`
/// handle all 116 canvas node algorithms uniformly.
pub(crate) trait NativeEstimator: Send + Sync {
    fn is_classifier(&self) -> bool;
    fn kind_name(&self) -> &'static str;
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>>;
    fn to_dit_bytes(&self) -> Vec<u8>;
}

macro_rules! wrap_estimator {
    ($name:ident, $inner:ty, $is_cls:expr, $kind:expr) => {
        struct $name($inner);

        impl NativeEstimator for $name {
            fn is_classifier(&self) -> bool {
                $is_cls
            }

            fn kind_name(&self) -> &'static str {
                $kind
            }

            fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
                map_ochre(self.0.predict(x))
            }

            fn to_dit_bytes(&self) -> Vec<u8> {
                self.0.to_bytes()
            }
        }
    };
}

wrap_estimator!(RidgeEst, Ridge, false, "Ridge");
wrap_estimator!(LogRegEst, LogisticRegression, true, "LogisticRegression");
wrap_estimator!(
    RfClsEst,
    RandomForestClassifier,
    true,
    "RandomForestClassifier"
);
wrap_estimator!(
    RfRegEst,
    RandomForestRegressor,
    false,
    "RandomForestRegressor"
);
wrap_estimator!(
    HistGbClsEst,
    HistGradientBoostingClassifier,
    true,
    "HistGradientBoostingClassifier"
);
wrap_estimator!(
    HistGbRegEst,
    HistGradientBoostingRegressor,
    false,
    "HistGradientBoostingRegressor"
);
wrap_estimator!(LinRegEst, LinearRegression, false, "LinearRegression");
wrap_estimator!(RidgeClsEst, RidgeClassifier, true, "RidgeClassifier");
wrap_estimator!(LassoEst, Lasso, false, "Lasso");
wrap_estimator!(ElasticNetEst, ElasticNet, false, "ElasticNet");
wrap_estimator!(SgdClsEst, SGDClassifier, true, "SGDClassifier");
wrap_estimator!(SgdRegEst, SGDRegressor, false, "SGDRegressor");
wrap_estimator!(HuberEst, HuberRegressor, false, "HuberRegressor");
wrap_estimator!(PoissonEst, PoissonRegressor, false, "PoissonRegressor");
wrap_estimator!(
    LdaEst,
    LinearDiscriminantAnalysis,
    true,
    "LinearDiscriminantAnalysis"
);
wrap_estimator!(
    QdaEst,
    QuadraticDiscriminantAnalysis,
    true,
    "QuadraticDiscriminantAnalysis"
);
wrap_estimator!(LinSvcEst, LinearSVC, true, "LinearSVC");
wrap_estimator!(LinSvrEst, LinearSVR, false, "LinearSVR");
wrap_estimator!(SvcEst, SVC, true, "SVC");
wrap_estimator!(SvrEst, SVR, false, "SVR");
wrap_estimator!(
    KnnClsEst,
    KNeighborsClassifier,
    true,
    "KNeighborsClassifier"
);
wrap_estimator!(GnbEst, GaussianNB, true, "GaussianNB");
wrap_estimator!(BnbEst, BernoulliNB, true, "BernoulliNB");
wrap_estimator!(MnbEst, MultinomialNB, true, "MultinomialNB");
wrap_estimator!(
    GpClsEst,
    GaussianProcessClassifier,
    true,
    "GaussianProcessClassifier"
);
wrap_estimator!(
    GpRegEst,
    GaussianProcessRegressor,
    false,
    "GaussianProcessRegressor"
);
wrap_estimator!(
    DtClsEst,
    DecisionTreeClassifier,
    true,
    "DecisionTreeClassifier"
);
wrap_estimator!(
    DtRegEst,
    DecisionTreeRegressor,
    false,
    "DecisionTreeRegressor"
);
wrap_estimator!(EtClsEst, ExtraTreesClassifier, true, "ExtraTreesClassifier");
wrap_estimator!(EtRegEst, ExtraTreesRegressor, false, "ExtraTreesRegressor");
wrap_estimator!(
    GbClsEst,
    GradientBoostingClassifier,
    true,
    "GradientBoostingClassifier"
);
wrap_estimator!(
    GbRegEst,
    GradientBoostingRegressor,
    false,
    "GradientBoostingRegressor"
);
wrap_estimator!(AdaClsEst, AdaBoostClassifier, true, "AdaBoostClassifier");
wrap_estimator!(AdaRegEst, AdaBoostRegressor, false, "AdaBoostRegressor");
wrap_estimator!(MlpClsEst, MLPClassifier, true, "MLPClassifier");

struct KernelRidgeEst(KernelRidge);
impl NativeEstimator for KernelRidgeEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "KernelRidge"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let m = map_ochre(self.0.predict(x))?;
        Ok(first_col_vec(&m))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct KnnRegEst(KNeighborsRegressor);
impl NativeEstimator for KnnRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "KNeighborsRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let m = map_ochre(self.0.predict_mat(x))?;
        Ok(first_col_vec(&m))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct MlpRegEst(MLPRegressor);
impl NativeEstimator for MlpRegEst {
    fn is_classifier(&self) -> bool {
        false
    }
    fn kind_name(&self) -> &'static str {
        "MLPRegressor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let m = map_ochre(self.0.predict(x))?;
        Ok(first_col_vec(&m))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct KMeansEst(KMeans);
impl NativeEstimator for KMeansEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "KMeans"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        Ok(map_ochre(self.0.predict(x))?
            .into_iter()
            .map(|c| c as f64)
            .collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct MiniBatchKMeansEst(MiniBatchKMeans);
impl NativeEstimator for MiniBatchKMeansEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "MiniBatchKMeans"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        Ok(map_ochre(self.0.predict(x))?
            .into_iter()
            .map(|c| c as f64)
            .collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct GmmEst(GaussianMixture);
impl NativeEstimator for GmmEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "GaussianMixture"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        Ok(map_ochre(self.0.predict(x))?
            .into_iter()
            .map(|c| c as f64)
            .collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct IsoForestEst(IsolationForest);
impl NativeEstimator for IsoForestEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "IsolationForest"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        Ok(map_ochre(self.0.predict(x))?
            .into_iter()
            .map(|c| c as f64)
            .collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct LofNoveltyEst(LocalOutlierFactor);
impl NativeEstimator for LofNoveltyEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "LocalOutlierFactor"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        Ok(map_ochre(self.0.predict(x))?
            .into_iter()
            .map(|c| c as f64)
            .collect())
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

struct OneClassSvmEst(OneClassSVM);
impl NativeEstimator for OneClassSvmEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        "OneClassSVM"
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        map_ochre(self.0.predict(x))
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_bytes()
    }
}

/// Nearest-centroid predictor for transductive clusterers/outlier detectors that lack `.predict()`.
struct CentroidFallbackEst {
    kind: &'static str,
    centroids: Vec<(f64, Vec<f64>)>,
    dit_bytes: Vec<u8>,
}

impl CentroidFallbackEst {
    fn from_labels(kind: &'static str, x: &Matrix, labels: &[f64], dit_bytes: Vec<u8>) -> Self {
        let mut sums: BTreeMap<i64, (usize, Vec<f64>)> = BTreeMap::new();
        for (row, &lbl) in labels.iter().enumerate() {
            let key = lbl.round() as i64;
            let entry = sums.entry(key).or_insert_with(|| (0, vec![0.0; x.cols]));
            entry.0 += 1;
            for (col, sum) in entry.1.iter_mut().enumerate().take(x.cols) {
                *sum += x.get(row, col);
            }
        }
        let mut centroids = Vec::with_capacity(sums.len());
        for (lbl, (cnt, mut vec)) in sums {
            let denom = (cnt.max(1)) as f64;
            for v in &mut vec {
                *v /= denom;
            }
            centroids.push((lbl as f64, vec));
        }
        Self {
            kind,
            centroids,
            dit_bytes,
        }
    }
}

impl NativeEstimator for CentroidFallbackEst {
    fn is_classifier(&self) -> bool {
        true
    }
    fn kind_name(&self) -> &'static str {
        self.kind
    }
    fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        let mut out = Vec::with_capacity(x.rows);
        for row in 0..x.rows {
            let mut best_label = 0.0;
            let mut best_dist = f64::INFINITY;
            for (lbl, center) in &self.centroids {
                let mut dist = 0.0;
                for (col, &cv) in center.iter().enumerate().take(x.cols) {
                    let d = x.get(row, col) - cv;
                    dist += d * d;
                }
                if dist < best_dist {
                    best_dist = dist;
                    best_label = *lbl;
                }
            }
            out.push(best_label);
        }
        Ok(out)
    }
    fn to_dit_bytes(&self) -> Vec<u8> {
        self.dit_bytes.clone()
    }
}

pub(crate) fn wrap_ridge(m: Ridge) -> FittedClassicalModel {
    FittedClassicalModel::new(Arc::new(RidgeEst(m)))
}

pub(crate) fn wrap_logistic_regression(m: LogisticRegression) -> FittedClassicalModel {
    FittedClassicalModel::new(Arc::new(LogRegEst(m)))
}

pub(crate) fn wrap_rf_cls(m: RandomForestClassifier) -> FittedClassicalModel {
    FittedClassicalModel::new(Arc::new(RfClsEst(m)))
}

pub(crate) fn wrap_rf_reg(m: RandomForestRegressor) -> FittedClassicalModel {
    FittedClassicalModel::new(Arc::new(RfRegEst(m)))
}

pub(crate) fn wrap_hgb_cls(m: HistGradientBoostingClassifier) -> FittedClassicalModel {
    FittedClassicalModel::new(Arc::new(HistGbClsEst(m)))
}

pub(crate) fn wrap_hgb_reg(m: HistGradientBoostingRegressor) -> FittedClassicalModel {
    FittedClassicalModel::new(Arc::new(HistGbRegEst(m)))
}

fn first_col_vec(m: &Matrix) -> Vec<f64> {
    if m.cols <= 1 {
        return m.data.clone();
    }
    let mut out = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        out.push(m.get(r, 0));
    }
    out
}

fn make_col_matrix(y: &[f64]) -> OkureResult<Matrix> {
    map_ochre(Matrix::from_vec(y.len(), 1, y.to_vec()))
}

fn build_prep_outputs(
    train_ds: &TabularDataset,
    x_train: Matrix,
    x_test: Option<(&TabularDataset, Matrix)>,
    feature_names: Vec<String>,
    dit_bytes: Vec<u8>,
) -> (HashMap<String, RuntimeValue>, Option<NodePreview>) {
    let out_train = TabularDataset {
        feature_names: feature_names.clone(),
        target_name: train_ds.target_name.clone(),
        x: x_train,
        y: train_ds.y.clone(),
        class_labels: train_ds.class_labels.clone(),
    };
    let preview = dataset_preview(&out_train, 6);
    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_train));

    if let Some((test_ds, test_mat)) = x_test {
        outputs.insert(
            "test".to_string(),
            RuntimeValue::Dataset(TabularDataset {
                feature_names,
                target_name: test_ds.target_name.clone(),
                x: test_mat,
                y: test_ds.y.clone(),
                class_labels: test_ds.class_labels.clone(),
            }),
        );
    }

    outputs.insert(
        "preprocessor".to_string(),
        RuntimeValue::Preprocessor(FittedPreprocessor::from_bytes(dit_bytes)),
    );
    (outputs, Some(preview))
}

fn make_model_outputs(
    fitted: FittedClassicalModel,
    details: BTreeMap<String, String>,
    total_params: u64,
) -> (HashMap<String, RuntimeValue>, Option<NodePreview>) {
    let preview = NodePreview::ModelSummary {
        model_kind: fitted.kind_name().to_string(),
        total_params,
        trainable_params: total_params,
        details,
    };
    let mut outputs = HashMap::new();
    outputs.insert("model".to_string(), RuntimeValue::ClassicalModel(fitted));
    (outputs, Some(preview))
}

fn make_cluster_outputs(
    train_ds: &TabularDataset,
    labels: Vec<f64>,
    test_ds: Option<&TabularDataset>,
    fitted: FittedClassicalModel,
    mut metrics: BTreeMap<String, f64>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let mut unique_clusters = BTreeMap::<i64, usize>::new();
    let mut noise_or_outliers = 0usize;
    for &lbl in &labels {
        let code = lbl.round() as i64;
        if code < 0 {
            noise_or_outliers += 1;
        }
        *unique_clusters.entry(code).or_insert(0) += 1;
    }
    metrics.insert("n_samples".to_string(), labels.len() as f64);
    metrics.insert("n_clusters_found".to_string(), unique_clusters.len() as f64);
    if noise_or_outliers > 0 {
        metrics.insert("outliers_or_noise".to_string(), noise_or_outliers as f64);
    }

    let out_train = TabularDataset {
        feature_names: train_ds.feature_names.clone(),
        target_name: Some("cluster".to_string()),
        x: train_ds.x.clone(),
        y: Some(labels),
        class_labels: unique_clusters.keys().map(|k| k.to_string()).collect(),
    };

    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_train));
    if let Some(tds) = test_ds {
        let pred_test = fitted.predict(&tds.x)?;
        let out_test = TabularDataset {
            feature_names: tds.feature_names.clone(),
            target_name: Some("cluster".to_string()),
            x: tds.x.clone(),
            y: Some(pred_test),
            class_labels: unique_clusters.keys().map(|k| k.to_string()).collect(),
        };
        outputs.insert("test".to_string(), RuntimeValue::Dataset(out_test));
    }
    outputs.insert("model".to_string(), RuntimeValue::ClassicalModel(fitted));
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::MetricsSummary(metrics))))
}

fn ensure_non_negative_matrix(x: &Matrix, node_title: &str) -> OkureResult<()> {
    if x.data.iter().any(|&v| v < 0.0 || !v.is_finite()) {
        return Err(OkureError::CanvasValidation(format!(
            "Node `{node_title}` requires non-negative finite features (apply MinMaxScaler first)"
        )));
    }
    Ok(())
}

fn ensure_positive_targets(y: &[f64], node_title: &str) -> OkureResult<()> {
    if y.iter().any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err(OkureError::CanvasValidation(format!(
            "Node `{node_title}` requires strictly positive targets (y > 0)"
        )));
    }
    Ok(())
}

/// Output tuple produced by executing a single node (`(outputs, optional_preview)`).
pub(crate) type NodeExecOutput = (HashMap<String, RuntimeValue>, Option<NodePreview>);

/// Executes any of the extended 53 canvas nodes backed by pure-Rust `ochreml`.
/// Returns `Ok(None)` if `node.kind` is handled elsewhere.
pub(crate) fn try_execute_extended_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<Option<NodeExecOutput>> {
    let device = Some(param_str(node, "device", "cpu").to_string());
    let opt_test = match inputs.get("test") {
        Some(RuntimeValue::Dataset(t)) => Some(t),
        _ => None,
    };

    match node.kind.as_str() {
        // =====================================================================
        // Preprocessing & Scaling (8 new)
        // =====================================================================
        "MinMaxScaler" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let fmin = param_f64(node, "feature_min", 0.0);
            let fmax = param_f64(node, "feature_max", 1.0);
            let clip = param_bool(node, "clip", false);
            let mut s = map_ochre(MinMaxScaler::new((fmin, fmax), clip, device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "MaxAbsScaler" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let mut s = map_ochre(MaxAbsScaler::new(device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "RobustScaler" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let with_centering = param_bool(node, "with_centering", true);
            let with_scaling = param_bool(node, "with_scaling", true);
            let q_low = param_f64(node, "q_low", 25.0);
            let q_high = param_f64(node, "q_high", 75.0);
            let unit_variance = param_bool(node, "unit_variance", false);
            let mut s = map_ochre(RobustScaler::new(
                with_centering,
                with_scaling,
                (q_low, q_high),
                unit_variance,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "Normalizer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let norm = param_str(node, "norm", "l2").to_string();
            let mut s = map_ochre(Normalizer::new(norm, device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "Binarizer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let threshold = param_f64(node, "threshold", 0.0);
            let mut s = map_ochre(Binarizer::new(threshold, device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "PowerTransformer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let method = param_str(node, "method", "yeo-johnson").to_string();
            let standardize = param_bool(node, "standardize", true);
            let mut s = map_ochre(PowerTransformer::new(method, standardize, device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "QuantileTransformer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let n_quantiles =
                param_usize(node, "n_quantiles", 100).clamp(2, train_ds.x.rows.max(2));
            let dist = param_str(node, "output_distribution", "uniform").to_string();
            let seed = Some(param_u64(node, "random_state", 42));
            let mut s = map_ochre(QuantileTransformer::new(
                n_quantiles,
                dist,
                false,
                100_000,
                seed,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                train_ds.feature_names.clone(),
                s.to_bytes(),
            )))
        }
        "KBinsDiscretizer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let n_bins = param_usize(node, "n_bins", 5).max(2);
            let encode = param_str(node, "encode", "ordinal").to_string();
            let strategy = param_str(node, "strategy", "quantile").to_string();
            let bins_vec = vec![n_bins];
            let mut s = map_ochre(KBinsDiscretizer::new(
                bins_vec,
                encode.clone(),
                strategy,
                None,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let use_dense = encode.eq_ignore_ascii_case("onehot-dense");
            let x_tr = if use_dense {
                map_ochre(s.transform_dense(&train_ds.x))?
            } else {
                map_ochre(s.transform_ordinal(&train_ds.x))?
            };
            let names: Vec<String> = (0..x_tr.cols)
                .map(|i| {
                    train_ds
                        .feature_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("bin_{i}"))
                })
                .collect();
            let x_te = opt_test
                .map(|t| {
                    let res = if use_dense {
                        s.transform_dense(&t.x)
                    } else {
                        s.transform_ordinal(&t.x)
                    };
                    map_ochre(res).map(|m| (t, m))
                })
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }

        // =====================================================================
        // Imputation & Feature Engineering / Selection (7)
        // =====================================================================
        "SimpleImputer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let strategy = param_str(node, "strategy", "mean").to_string();
            let fill_val = param_f64(node, "fill_value", 0.0);
            let add_indicator = param_bool(node, "add_indicator", false);
            let mut s = map_ochre(SimpleImputer::new(
                CatValue::Missing,
                strategy,
                Some(CatValue::from_f64(fill_val)),
                add_indicator,
                false,
                device,
            ))?;
            map_ochre(s.fit_numeric(&train_ds.x))?;
            let x_tr = map_ochre(s.transform_numeric(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols)
                .map(|i| {
                    train_ds
                        .feature_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("imp_ind_{i}"))
                })
                .collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform_numeric(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "KNNImputer" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let n_neighbors = param_usize(node, "n_neighbors", 5).clamp(1, train_ds.x.rows.max(1));
            let weights = param_str(node, "weights", "uniform").to_string();
            let add_indicator = param_bool(node, "add_indicator", false);
            let mut s = map_ochre(KNNImputer::new(
                f64::NAN,
                n_neighbors,
                weights,
                add_indicator,
                false,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols)
                .map(|i| {
                    train_ds
                        .feature_names
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| format!("knn_ind_{i}"))
                })
                .collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "PolynomialFeatures" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let min_deg = param_usize(node, "min_degree", 1).max(1);
            let max_deg = param_usize(node, "degree", 2).max(min_deg);
            let interaction_only = param_bool(node, "interaction_only", false);
            let include_bias = param_bool(node, "include_bias", false);
            let mut s = map_ochre(PolynomialFeatures::new(
                min_deg,
                max_deg,
                interaction_only,
                include_bias,
                "C".to_string(),
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("poly_{i}")).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "RBFSampler" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let n_comp = param_usize(node, "n_components", 16).max(2);
            let gamma_mode = param_str(node, "gamma_mode", "scale").to_string();
            let seed = Some(param_u64(node, "random_state", 42));
            let mut s = map_ochre(RBFSampler::new(
                None,
                Some(gamma_mode),
                n_comp,
                seed,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("rbf_{i}")).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "VarianceThreshold" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let threshold = param_f64(node, "threshold", 0.0);
            let mut s = map_ochre(VarianceThreshold::new(threshold, device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("vt_{i}")).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "SelectKBest" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&train_ds, &node.title)?;
            let score_func = param_str(node, "score_func", "f_regression").to_string();
            let k = param_usize(node, "k", 2).clamp(1, train_ds.x.cols.max(1));
            let mut s = map_ochre(SelectKBest::new(score_func, Some(k), device))?;
            map_ochre(s.fit(&train_ds.x, y))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("kbest_{i}")).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "SelectPercentile" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&train_ds, &node.title)?;
            let score_func = param_str(node, "score_func", "f_regression").to_string();
            let pct = param_f64(node, "percentile", 50.0).clamp(1.0, 100.0);
            let mut s = map_ochre(SelectPercentile::new(score_func, pct, device))?;
            map_ochre(s.fit(&train_ds.x, y))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("pct_{i}")).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }

        // =====================================================================
        // Decomposition & Manifold (5 new)
        // =====================================================================
        "TruncatedSVD" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_components", 2)
                .clamp(1, train_ds.x.cols.saturating_sub(1).max(1));
            let n_iter = param_usize(node, "n_iter", 5).max(1);
            let algo = param_str(node, "algorithm", "randomized").to_string();
            let seed = Some(param_u64(node, "random_state", 42));
            let mut s = map_ochre(TruncatedSVD::new(k, n_iter, seed, algo, device))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("SVD{}", i + 1)).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "KernelPCA" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_components", 2).clamp(1, train_ds.x.rows.max(1));
            let kernel = param_str(node, "kernel", "rbf").to_string();
            let degree = param_usize(node, "degree", 3).max(1);
            let coef0 = param_f64(node, "coef0", 1.0);
            let alpha = param_f64(node, "alpha", 1.0);
            let mut s = map_ochre(KernelPCA::new(
                Some(k),
                kernel,
                None,
                degree,
                coef0,
                false,
                alpha,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("KPCA{}", i + 1)).collect();
            let x_te = opt_test
                .map(|t| map_ochre(s.transform(&t.x)).map(|m| (t, m)))
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "NMF" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            ensure_non_negative_matrix(&train_ds.x, &node.title)?;
            let max_k = train_ds.x.rows.min(train_ds.x.cols).max(1);
            let k = param_usize(node, "n_components", 2).clamp(1, max_k);
            let max_iter = param_usize(node, "max_iter", 200).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let l1_ratio = param_f64(node, "l1_ratio", 0.0);
            let alpha_w = param_f64(node, "alpha_w", 0.0);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut s = map_ochre(NMF::new(
                Some(k),
                None,
                max_iter,
                tol,
                l1_ratio,
                alpha_w,
                None,
                seed,
                device,
            ))?;
            map_ochre(s.fit(&train_ds.x))?;
            let x_tr = map_ochre(s.transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("NMF{}", i + 1)).collect();
            let x_te = opt_test
                .map(|t| {
                    ensure_non_negative_matrix(&t.x, &node.title)?;
                    map_ochre(s.transform(&t.x)).map(|m| (t, m))
                })
                .transpose()?;
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "TSNE" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_components", 2).clamp(1, 3);
            let max_perp = ((train_ds.x.rows.saturating_sub(1)) as f64).max(1.0);
            let perplexity = param_f64(node, "perplexity", 15.0).clamp(1.0, max_perp);
            let max_iter = param_usize(node, "max_iter", 250).max(50);
            let init = param_str(node, "init", "pca").to_string();
            let seed = Some(param_u64(node, "random_state", 42));
            let mut s = map_ochre(TSNE::new(
                k, perplexity, 12.0, None, max_iter, init, seed, device,
            ))?;
            let x_tr = map_ochre(s.fit_transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("tSNE{}", i + 1)).collect();
            let x_te = opt_test.map(|t| (t, t.x.clone()));
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }
        "MDS" => {
            let train_ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_components", 2).clamp(1, train_ds.x.cols.max(1));
            let metric = param_bool(node, "metric", true);
            let n_init = param_usize(node, "n_init", 1).max(1);
            let max_iter = param_usize(node, "max_iter", 200).max(1);
            let eps = param_f64(node, "eps", 1e-3);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut s = map_ochre(MDS::new(
                k,
                metric,
                n_init,
                max_iter,
                eps,
                "euclidean".to_string(),
                seed,
                device,
            ))?;
            let x_tr = map_ochre(s.fit_transform(&train_ds.x))?;
            let names: Vec<String> = (0..x_tr.cols).map(|i| format!("MDS{}", i + 1)).collect();
            let x_te = opt_test.map(|t| (t, t.x.clone()));
            Ok(Some(build_prep_outputs(
                &train_ds,
                x_tr,
                x_te,
                names,
                s.to_bytes(),
            )))
        }

        // =====================================================================
        // Linear, Sparse & GLM Models (9 new)
        // =====================================================================
        "LinearRegression" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let mut m = map_ochre(LinearRegression::new(fit_intercept, device))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("features".to_string(), ds.x.cols.to_string());
            d.insert("fit_intercept".to_string(), fit_intercept.to_string());
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(LinRegEst(m))),
                d,
                (ds.x.cols + usize::from(fit_intercept)) as u64,
            )))
        }
        "RidgeClassifier" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let alpha = param_f64(node, "alpha", 1.0);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let mut m = map_ochre(RidgeClassifier::new(alpha, fit_intercept, device))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            d.insert("features".to_string(), ds.x.cols.to_string());
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(RidgeClsEst(m))),
                d,
                (ds.x.cols + usize::from(fit_intercept)) as u64,
            )))
        }
        "Lasso" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let alpha = param_f64(node, "alpha", 0.1);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let max_iter = param_usize(node, "max_iter", 1000).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let positive = param_bool(node, "positive", false);
            let mut m = map_ochre(Lasso::new(
                alpha,
                fit_intercept,
                max_iter,
                tol,
                positive,
                device,
            ))?;
            map_ochre(m.fit_weighted_1d(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            d.insert("features".to_string(), ds.x.cols.to_string());
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(LassoEst(m))),
                d,
                (ds.x.cols + usize::from(fit_intercept)) as u64,
            )))
        }
        "ElasticNet" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let alpha = param_f64(node, "alpha", 0.1);
            let l1_ratio = param_f64(node, "l1_ratio", 0.5);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let max_iter = param_usize(node, "max_iter", 1000).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let positive = param_bool(node, "positive", false);
            let mut m = map_ochre(ElasticNet::new(
                alpha,
                l1_ratio,
                fit_intercept,
                max_iter,
                tol,
                positive,
                device,
            ))?;
            map_ochre(m.fit_weighted_1d(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            d.insert("l1_ratio".to_string(), format!("{l1_ratio}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(ElasticNetEst(m))),
                d,
                (ds.x.cols + usize::from(fit_intercept)) as u64,
            )))
        }
        "SGDModel" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let raw_loss = param_str(node, "loss", "auto").to_ascii_lowercase();
            let penalty = param_str(node, "penalty", "l2").to_string();
            let alpha = param_f64(node, "alpha", 1e-4);
            let l1_ratio = param_f64(node, "l1_ratio", 0.15);
            let max_iter = param_usize(node, "max_iter", 1000).max(1);
            let eta0 = param_f64(node, "eta0", 0.01);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("alpha".to_string(), format!("{alpha}"));

            let fitted = if task == "regression" {
                let loss = if raw_loss == "auto" {
                    "squared_error".to_string()
                } else {
                    raw_loss
                };
                let mut m = map_ochre(SGDRegressor::new(
                    loss,
                    penalty,
                    alpha,
                    l1_ratio,
                    true,
                    max_iter,
                    Some(1e-3),
                    true,
                    "invscaling".to_string(),
                    eta0,
                    0.25,
                    0.1,
                    seed,
                    device,
                ))?;
                map_ochre(m.fit_weighted(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(SgdRegEst(m)))
            } else {
                let loss = if raw_loss == "auto" {
                    "log_loss".to_string()
                } else {
                    raw_loss
                };
                let mut m = map_ochre(SGDClassifier::new(
                    loss,
                    penalty,
                    alpha,
                    l1_ratio,
                    true,
                    max_iter,
                    Some(1e-3),
                    true,
                    "optimal".to_string(),
                    eta0,
                    0.5,
                    seed,
                    None,
                    None,
                    device,
                ))?;
                map_ochre(m.fit_weighted(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(SgdClsEst(m)))
            };
            Ok(Some(make_model_outputs(fitted, d, (ds.x.cols + 1) as u64)))
        }
        "HuberRegressor" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let eps = param_f64(node, "epsilon", 1.35);
            let max_iter = param_usize(node, "max_iter", 100).max(1);
            let alpha = param_f64(node, "alpha", 1e-4);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let tol = param_f64(node, "tol", 1e-5);
            let mut m = map_ochre(HuberRegressor::new(
                eps,
                max_iter,
                alpha,
                fit_intercept,
                tol,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("epsilon".to_string(), format!("{eps}"));
            d.insert("alpha".to_string(), format!("{alpha}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(HuberEst(m))),
                d,
                (ds.x.cols + usize::from(fit_intercept)) as u64,
            )))
        }
        "PoissonRegressor" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            ensure_positive_targets(y, &node.title)?;
            let alpha = param_f64(node, "alpha", 1.0);
            let fit_intercept = param_bool(node, "fit_intercept", true);
            let max_iter = param_usize(node, "max_iter", 100).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let mut m = map_ochre(PoissonRegressor::new(
                alpha,
                fit_intercept,
                max_iter,
                tol,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(PoissonEst(m))),
                d,
                (ds.x.cols + usize::from(fit_intercept)) as u64,
            )))
        }
        "LinearDiscriminantAnalysis" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let solver = param_str(node, "solver", "svd").to_string();
            let shrinkage_auto = param_bool(node, "shrinkage_auto", false) && solver != "svd";
            let tol = param_f64(node, "tol", 1e-4);
            let mut m = map_ochre(LinearDiscriminantAnalysis::new(
                solver.clone(),
                None,
                shrinkage_auto,
                None,
                None,
                tol,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("solver".to_string(), solver);
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(LdaEst(m))),
                d,
                (ds.x.cols * 2) as u64,
            )))
        }
        "QuadraticDiscriminantAnalysis" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let reg_param = param_f64(node, "reg_param", 0.0).clamp(0.0, 1.0);
            let tol = param_f64(node, "tol", 1e-4);
            let store_cov = param_bool(node, "store_covariance", false);
            let mut m = map_ochre(QuadraticDiscriminantAnalysis::new(
                None, reg_param, tol, store_cov, device,
            ))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("reg_param".to_string(), format!("{reg_param}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(QdaEst(m))),
                d,
                (ds.x.cols * ds.x.cols) as u64,
            )))
        }

        // =====================================================================
        // SVM & Kernel Models (5)
        // =====================================================================
        "LinearSVC" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let c = param_f64(node, "c", 1.0);
            let loss = param_str(node, "loss", "squared_hinge").to_string();
            let penalty = param_str(node, "penalty", "l2").to_string();
            let dual = param_bool(node, "dual", false);
            let max_iter = param_usize(node, "max_iter", 1000).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(LinearSVC::new(
                c, loss, penalty, dual, tol, true, 1.0, None, None, max_iter, seed, device,
            ))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("C".to_string(), format!("{c}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(LinSvcEst(m))),
                d,
                (ds.x.cols + 1) as u64,
            )))
        }
        "LinearSVR" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let c = param_f64(node, "c", 1.0);
            let eps = param_f64(node, "epsilon", 0.1);
            let loss = param_str(node, "loss", "epsilon_insensitive").to_string();
            let dual = param_bool(node, "dual", true);
            let max_iter = param_usize(node, "max_iter", 1000).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(LinearSVR::new(
                eps, tol, c, loss, true, 1.0, dual, max_iter, seed, device,
            ))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("C".to_string(), format!("{c}"));
            d.insert("epsilon".to_string(), format!("{eps}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(LinSvrEst(m))),
                d,
                (ds.x.cols + 1) as u64,
            )))
        }
        "SVC" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let c = param_f64(node, "c", 1.0);
            let kernel = param_str(node, "kernel", "rbf").to_string();
            let degree = param_usize(node, "degree", 3).max(1);
            let gamma_mode = param_str(node, "gamma_mode", "scale").to_string();
            let coef0 = param_f64(node, "coef0", 0.0);
            let tol = param_f64(node, "tol", 1e-3);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(SVC::new(
                c,
                kernel.clone(),
                degree,
                gamma_mode,
                None,
                coef0,
                false,
                tol,
                None,
                seed,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("C".to_string(), format!("{c}"));
            d.insert("kernel".to_string(), kernel);
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(SvcEst(m))),
                d,
                (ds.x.rows * ds.x.cols) as u64,
            )))
        }
        "SVR" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let c = param_f64(node, "c", 1.0);
            let eps = param_f64(node, "epsilon", 0.1);
            let kernel = param_str(node, "kernel", "rbf").to_string();
            let degree = param_usize(node, "degree", 3).max(1);
            let gamma_mode = param_str(node, "gamma_mode", "scale").to_string();
            let coef0 = param_f64(node, "coef0", 0.0);
            let tol = param_f64(node, "tol", 1e-3);
            let mut m = map_ochre(SVR::new(
                kernel.clone(),
                degree,
                gamma_mode,
                None,
                coef0,
                tol,
                c,
                eps,
                None,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, y))?;
            let mut d = BTreeMap::new();
            d.insert("C".to_string(), format!("{c}"));
            d.insert("kernel".to_string(), kernel);
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(SvrEst(m))),
                d,
                (ds.x.rows * ds.x.cols) as u64,
            )))
        }
        "KernelRidge" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let y_mat = make_col_matrix(y)?;
            let alpha = param_f64(node, "alpha", 1.0);
            let kernel = param_str(node, "kernel", "rbf").to_string();
            let degree = param_usize(node, "degree", 3).max(1);
            let coef0 = param_f64(node, "coef0", 1.0);
            let mut m = map_ochre(KernelRidge::new(
                alpha,
                kernel.clone(),
                None,
                degree,
                coef0,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, &y_mat, None))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            d.insert("kernel".to_string(), kernel);
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(KernelRidgeEst(m))),
                d,
                ds.x.rows as u64,
            )))
        }

        // =====================================================================
        // Neighbors, Naive Bayes & Gaussian Process (5)
        // =====================================================================
        "KNeighbors" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let k = param_usize(node, "n_neighbors", 5).clamp(1, ds.x.rows.max(1));
            let weights = param_str(node, "weights", "uniform").to_string();
            let metric = param_str(node, "metric", "minkowski").to_string();
            let p = param_f64(node, "p", 2.0);
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("n_neighbors".to_string(), k.to_string());
            let fitted = if task == "regression" {
                let mut m = map_ochre(KNeighborsRegressor::new(k, weights, metric, p, device))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(KnnRegEst(m)))
            } else {
                let mut m = map_ochre(KNeighborsClassifier::new(k, weights, metric, p, device))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(KnnClsEst(m)))
            };
            Ok(Some(make_model_outputs(
                fitted,
                d,
                (ds.x.rows * ds.x.cols) as u64,
            )))
        }
        "GaussianNB" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let var_smoothing = param_f64(node, "var_smoothing", 1e-9);
            let mut m = map_ochre(GaussianNB::new(None, var_smoothing, device))?;
            map_ochre(m.fit(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("var_smoothing".to_string(), format!("{var_smoothing}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(GnbEst(m))),
                d,
                (ds.x.cols * 4) as u64,
            )))
        }
        "BernoulliNB" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let alpha = param_f64(node, "alpha", 1.0);
            let binarize = param_f64(node, "binarize", 0.0);
            let fit_prior = param_bool(node, "fit_prior", true);
            let mut m = map_ochre(BernoulliNB::new(
                alpha,
                Some(binarize),
                fit_prior,
                None,
                device,
            ))?;
            map_ochre(m.fit(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(BnbEst(m))),
                d,
                (ds.x.cols * 2) as u64,
            )))
        }
        "MultinomialNB" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            ensure_non_negative_matrix(&ds.x, &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let alpha = param_f64(node, "alpha", 1.0);
            let fit_prior = param_bool(node, "fit_prior", true);
            let mut m = map_ochre(MultinomialNB::new(alpha, fit_prior, None, device))?;
            map_ochre(m.fit(&ds.x, y, None))?;
            let mut d = BTreeMap::new();
            d.insert("alpha".to_string(), format!("{alpha}"));
            Ok(Some(make_model_outputs(
                FittedClassicalModel::new(Arc::new(MnbEst(m))),
                d,
                (ds.x.cols * 2) as u64,
            )))
        }
        "GaussianProcess" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "regression").to_ascii_lowercase();
            let kernel = param_str(node, "kernel", "rbf").to_string();
            let length_scale = param_f64(node, "length_scale", 1.0);
            let constant_value = param_f64(node, "constant_value", 1.0);
            let nu = param_f64(node, "nu", 1.5);
            let alpha = param_f64(node, "alpha", 1e-6);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("kernel".to_string(), kernel.clone());
            let fitted = if task == "classification" {
                let mut m = map_ochre(GaussianProcessClassifier::new(
                    kernel,
                    length_scale,
                    constant_value,
                    nu,
                    1e-5,
                    1.0,
                    100,
                    false,
                    0,
                    seed,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(GpClsEst(m)))
            } else {
                let mut m = map_ochre(GaussianProcessRegressor::new(
                    kernel,
                    length_scale,
                    constant_value,
                    nu,
                    alpha,
                    1e-5,
                    1.0,
                    false,
                    0,
                    true,
                    seed,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(GpRegEst(m)))
            };
            Ok(Some(make_model_outputs(
                fitted,
                d,
                (ds.x.rows * ds.x.rows) as u64,
            )))
        }

        // =====================================================================
        // Trees, Ensembles & Neural Networks (5 new)
        // =====================================================================
        "DecisionTree" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let raw_crit = param_str(node, "criterion", "auto").to_ascii_lowercase();
            let max_depth = Some(param_usize(node, "max_depth", 6).max(1));
            let min_split = Some(param_usize(node, "min_samples_split", 2).max(2));
            let min_leaf = Some(param_usize(node, "min_samples_leaf", 1).max(1));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            let fitted = if task == "regression" {
                let crit = if raw_crit == "auto" {
                    "squared_error".to_string()
                } else {
                    raw_crit
                };
                let mut m = map_ochre(DecisionTreeRegressor::new(
                    Some(crit),
                    max_depth,
                    min_split,
                    min_leaf,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(DtRegEst(m)))
            } else {
                let crit = if raw_crit == "auto" {
                    "gini".to_string()
                } else {
                    raw_crit
                };
                let mut m = map_ochre(DecisionTreeClassifier::new(
                    Some(crit),
                    max_depth,
                    min_split,
                    min_leaf,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(DtClsEst(m)))
            };
            Ok(Some(make_model_outputs(fitted, d, 64)))
        }
        "ExtraTrees" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let n_est = param_usize(node, "n_estimators", 32).max(1);
            let max_depth = Some(param_usize(node, "max_depth", 8).max(1));
            let min_split = Some(param_usize(node, "min_samples_split", 2).max(2));
            let min_leaf = Some(param_usize(node, "min_samples_leaf", 1).max(1));
            let seed = Some(param_u64(node, "random_state", 42));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("n_estimators".to_string(), n_est.to_string());
            let fitted = if task == "regression" {
                let mut m = map_ochre(ExtraTreesRegressor::new(
                    Some(n_est),
                    None,
                    max_depth,
                    min_split,
                    min_leaf,
                    None,
                    Some(false),
                    seed,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(EtRegEst(m)))
            } else {
                let mut m = map_ochre(ExtraTreesClassifier::new(
                    Some(n_est),
                    None,
                    max_depth,
                    min_split,
                    min_leaf,
                    None,
                    Some(false),
                    seed,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(EtClsEst(m)))
            };
            Ok(Some(make_model_outputs(fitted, d, (n_est * 32) as u64)))
        }
        "GradientBoosting" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let lr = param_f64(node, "learning_rate", 0.1);
            let n_est = param_usize(node, "n_estimators", 30).max(1);
            let subsample = param_f64(node, "subsample", 1.0);
            let max_depth = param_usize(node, "max_depth", 3).max(1);
            let min_split = param_usize(node, "min_samples_split", 2).max(2);
            let min_leaf = param_usize(node, "min_samples_leaf", 1).max(1);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("n_estimators".to_string(), n_est.to_string());
            let fitted = if task == "regression" {
                let mut m = map_ochre(GradientBoostingRegressor::new(
                    "squared_error".to_string(),
                    lr,
                    n_est,
                    subsample,
                    min_split,
                    min_leaf,
                    max_depth,
                    0.9,
                    seed,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(GbRegEst(m)))
            } else {
                let mut m = map_ochre(GradientBoostingClassifier::new(
                    "log_loss".to_string(),
                    lr,
                    n_est,
                    subsample,
                    min_split,
                    min_leaf,
                    max_depth,
                    seed,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(GbClsEst(m)))
            };
            Ok(Some(make_model_outputs(fitted, d, (n_est * 16) as u64)))
        }
        "AdaBoost" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let n_est = param_usize(node, "n_estimators", 25).max(1);
            let lr = param_f64(node, "learning_rate", 1.0);
            let max_depth = param_usize(node, "max_depth", 2).max(1);
            let loss = param_str(node, "loss", "linear").to_string();
            let seed = Some(param_u64(node, "random_state", 42));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("n_estimators".to_string(), n_est.to_string());
            let fitted = if task == "regression" {
                let mut m = map_ochre(AdaBoostRegressor::new(
                    n_est, lr, loss, max_depth, seed, device,
                ))?;
                map_ochre(m.fit(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(AdaRegEst(m)))
            } else {
                let mut m = map_ochre(AdaBoostClassifier::new(n_est, lr, max_depth, seed, device))?;
                map_ochre(m.fit(&ds.x, y, None))?;
                FittedClassicalModel::new(Arc::new(AdaClsEst(m)))
            };
            Ok(Some(make_model_outputs(fitted, d, (n_est * 8) as u64)))
        }
        "MLP" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let y = require_y(&ds, &node.title)?;
            let task = param_str(node, "task", "classification").to_ascii_lowercase();
            let raw_hidden = param_usize_list(node, "hidden_layer_sizes");
            let hidden = if raw_hidden.is_empty() {
                vec![32, 16]
            } else {
                raw_hidden
            };
            let activation = param_str(node, "activation", "relu").to_string();
            let solver = param_str(node, "solver", "adam").to_string();
            let alpha = param_f64(node, "alpha", 1e-4);
            let lr_init = param_f64(node, "learning_rate_init", 1e-3);
            let max_iter = param_usize(node, "max_iter", 100).max(5);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut d = BTreeMap::new();
            d.insert("task".to_string(), task.clone());
            d.insert("hidden".to_string(), format!("{hidden:?}"));
            let approx_params = hidden
                .windows(2)
                .map(|w| (w[0] * w[1]) as u64)
                .sum::<u64>()
                .saturating_add((ds.x.cols * hidden.first().copied().unwrap_or(16)) as u64);

            let fitted = if task == "regression" {
                let y_mat = make_col_matrix(y)?;
                let mut m = map_ochre(MLPRegressor::new(
                    Some(hidden),
                    Some(activation),
                    Some(solver),
                    Some(alpha),
                    None,
                    None,
                    Some(lr_init),
                    None,
                    Some(max_iter),
                    Some(true),
                    seed,
                    Some(1e-4),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, &y_mat))?;
                FittedClassicalModel::new(Arc::new(MlpRegEst(m)))
            } else {
                let mut m = map_ochre(MLPClassifier::new(
                    Some(hidden),
                    Some(activation),
                    Some(solver),
                    Some(alpha),
                    None,
                    None,
                    Some(lr_init),
                    None,
                    Some(max_iter),
                    Some(true),
                    seed,
                    Some(1e-4),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    device,
                ))?;
                map_ochre(m.fit(&ds.x, y))?;
                FittedClassicalModel::new(Arc::new(MlpClsEst(m)))
            };
            Ok(Some(make_model_outputs(fitted, d, approx_params)))
        }

        // =====================================================================
        // Clustering & Anomaly Detection (8)
        // =====================================================================
        "KMeans" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_clusters", 3).clamp(1, ds.x.rows.max(1));
            let init = param_str(node, "init", "k-means++").to_string();
            let n_init = param_usize(node, "n_init", 5).max(1);
            let max_iter = param_usize(node, "max_iter", 100).max(1);
            let tol = param_f64(node, "tol", 1e-4);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(KMeans::new(k, init, n_init, max_iter, tol, seed, device))?;
            let labels: Vec<f64> = map_ochre(m.fit_predict(&ds.x, None))?
                .into_iter()
                .map(|c| c as f64)
                .collect();
            let mut metrics = BTreeMap::new();
            if let Some(inertia) = m.inertia_ {
                metrics.insert("inertia".to_string(), inertia);
            }
            let fitted = FittedClassicalModel::new(Arc::new(KMeansEst(m)));
            Ok(Some(make_cluster_outputs(
                &ds, labels, opt_test, fitted, metrics,
            )?))
        }
        "MiniBatchKMeans" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_clusters", 3).clamp(1, ds.x.rows.max(1));
            let init = param_str(node, "init", "k-means++").to_string();
            let max_iter = param_usize(node, "max_iter", 100).max(1);
            let batch_size = param_usize(node, "batch_size", 64).max(1);
            let n_init = param_usize(node, "n_init", 3).max(1);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(MiniBatchKMeans::new(
                k, init, max_iter, batch_size, 0.0, 10, n_init, 0.01, seed, device,
            ))?;
            let labels: Vec<f64> = map_ochre(m.fit_predict(&ds.x, None))?
                .into_iter()
                .map(|c| c as f64)
                .collect();
            let mut metrics = BTreeMap::new();
            if let Some(inertia) = m.inertia_ {
                metrics.insert("inertia".to_string(), inertia);
            }
            let fitted = FittedClassicalModel::new(Arc::new(MiniBatchKMeansEst(m)));
            Ok(Some(make_cluster_outputs(
                &ds, labels, opt_test, fitted, metrics,
            )?))
        }
        "GaussianMixture" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_components", 3).clamp(1, ds.x.rows.max(1));
            let cov_type = param_str(node, "covariance_type", "full").to_string();
            let tol = param_f64(node, "tol", 1e-3);
            let max_iter = param_usize(node, "max_iter", 100).max(1);
            let n_init = param_usize(node, "n_init", 1).max(1);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(GaussianMixture::new(
                k,
                cov_type,
                tol,
                1e-6,
                max_iter,
                n_init,
                "kmeans".to_string(),
                seed,
                device,
            ))?;
            let labels: Vec<f64> = map_ochre(m.fit_predict(&ds.x))?
                .into_iter()
                .map(|c| c as f64)
                .collect();
            let metrics = BTreeMap::new();
            let fitted = FittedClassicalModel::new(Arc::new(GmmEst(m)));
            Ok(Some(make_cluster_outputs(
                &ds, labels, opt_test, fitted, metrics,
            )?))
        }
        "DBSCAN" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let eps = param_f64(node, "eps", 1.5).max(1e-6);
            let min_samples = param_usize(node, "min_samples", 4).max(1);
            let metric = param_str(node, "metric", "euclidean").to_string();
            let mut m = map_ochre(DBSCAN::new(eps, min_samples, metric, device))?;
            let labels: Vec<f64> = map_ochre(m.fit_predict(&ds.x))?
                .into_iter()
                .map(|c| c as f64)
                .collect();
            let fitted = FittedClassicalModel::new(Arc::new(CentroidFallbackEst::from_labels(
                "DBSCAN",
                &ds.x,
                &labels,
                m.to_bytes(),
            )));
            Ok(Some(make_cluster_outputs(
                &ds,
                labels,
                opt_test,
                fitted,
                BTreeMap::new(),
            )?))
        }
        "AgglomerativeClustering" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let k = param_usize(node, "n_clusters", 3).clamp(1, ds.x.rows.max(1));
            let metric = param_str(node, "metric", "euclidean").to_string();
            let linkage = param_str(node, "linkage", "ward").to_string();
            let mut m = map_ochre(AgglomerativeClustering::new(k, metric, linkage, device))?;
            let labels: Vec<f64> = map_ochre(m.fit_predict(&ds.x))?
                .into_iter()
                .map(|c| c as f64)
                .collect();
            let fitted = FittedClassicalModel::new(Arc::new(CentroidFallbackEst::from_labels(
                "AgglomerativeClustering",
                &ds.x,
                &labels,
                m.to_bytes(),
            )));
            Ok(Some(make_cluster_outputs(
                &ds,
                labels,
                opt_test,
                fitted,
                BTreeMap::new(),
            )?))
        }
        "IsolationForest" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let n_est = param_usize(node, "n_estimators", 50).max(1);
            let contamination = param_f64(node, "contamination", 0.1).clamp(0.001, 0.49);
            let seed = Some(param_u64(node, "random_state", 42));
            let mut m = map_ochre(IsolationForest::new(
                Some(n_est),
                None,
                Some(contamination),
                None,
                None,
                seed,
                device,
            ))?;
            map_ochre(m.fit(&ds.x))?;
            let labels: Vec<f64> = map_ochre(m.predict(&ds.x))?
                .into_iter()
                .map(|c| c as f64)
                .collect();
            let fitted = FittedClassicalModel::new(Arc::new(IsoForestEst(m)));
            Ok(Some(make_cluster_outputs(
                &ds,
                labels,
                opt_test,
                fitted,
                BTreeMap::new(),
            )?))
        }
        "LocalOutlierFactor" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let n_neighbors =
                param_usize(node, "n_neighbors", 10).clamp(1, ds.x.rows.saturating_sub(1).max(1));
            let contamination = param_f64(node, "contamination", 0.1).clamp(0.001, 0.49);
            let novelty = param_bool(node, "novelty", true);
            let metric = param_str(node, "metric", "euclidean").to_string();
            let mut m = map_ochre(LocalOutlierFactor::new(
                n_neighbors,
                Some(contamination),
                novelty,
                metric,
                device,
            ))?;
            let (labels, fitted) = if novelty {
                map_ochre(m.fit(&ds.x))?;
                let lbls: Vec<f64> = map_ochre(m.predict(&ds.x))?
                    .into_iter()
                    .map(|c| c as f64)
                    .collect();
                (lbls, FittedClassicalModel::new(Arc::new(LofNoveltyEst(m))))
            } else {
                let lbls: Vec<f64> = map_ochre(m.fit_predict(&ds.x))?
                    .into_iter()
                    .map(|c| c as f64)
                    .collect();
                let bytes = m.to_bytes();
                let est =
                    CentroidFallbackEst::from_labels("LocalOutlierFactor", &ds.x, &lbls, bytes);
                (lbls, FittedClassicalModel::new(Arc::new(est)))
            };
            Ok(Some(make_cluster_outputs(
                &ds,
                labels,
                opt_test,
                fitted,
                BTreeMap::new(),
            )?))
        }
        "OneClassSVM" => {
            let ds = take_dataset_input(inputs, "data", &node.title)?;
            let kernel = param_str(node, "kernel", "rbf").to_string();
            let nu = param_f64(node, "nu", 0.1).clamp(0.001, 0.999);
            let degree = param_usize(node, "degree", 3).max(1);
            let gamma_mode = param_str(node, "gamma_mode", "scale").to_string();
            let coef0 = param_f64(node, "coef0", 0.0);
            let tol = param_f64(node, "tol", 1e-3);
            let mut m = map_ochre(OneClassSVM::new(
                kernel, degree, gamma_mode, None, coef0, tol, nu, None, device,
            ))?;
            map_ochre(m.fit(&ds.x))?;
            let labels = map_ochre(m.predict(&ds.x))?;
            let fitted = FittedClassicalModel::new(Arc::new(OneClassSvmEst(m)));
            Ok(Some(make_cluster_outputs(
                &ds,
                labels,
                opt_test,
                fitted,
                BTreeMap::new(),
            )?))
        }

        _ => Ok(None),
    }
}
