use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use ochreml::decision_tree::TreeNode;
use ochreml::device::DeviceType;
use ochreml::dit_io::{DIT_MAGIC, strip_omfn_trailer};
use ochreml::dit_runtime::LoadedModel;
use ochreml::nn::gguf::GgufFile;
use ochreml::nn::lora::{LoRAAdapterState, TAG_NN_STATE_DICT};
use ochreml::nn::quant::QuantType;
use ochreml::nn::safetensors::SafeTensorsArchive;
use ochreml::nn::transformer::CausalLMWeights;
use okure_core::error::{OkureError, OkureResult};
use serde::{Deserialize, Serialize};

const MAX_TOP_FEATURES: usize = 32;
const MAX_GGUF_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: usize = 2_000_000;
const MAX_GGUF_KV_COUNT: usize = 1_000_000;
const MAX_GGUF_TENSOR_COUNT: usize = 200_000;
const MAX_SAFETENSORS_HEADER_BYTES: u64 = 64 * 1024 * 1024;

/// Supported native model artifact formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Dit,
    Gguf,
    SafeTensors,
}

/// Feature coefficient or importance entry extracted from a `.dit` model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureWeight {
    pub name: String,
    pub weight: f64,
}

/// Summary descriptor for an individual tensor inside a GGUF or SafeTensors archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSummary {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub num_params: u64,
    pub size_bytes: u64,
}

/// Aggregated tensor statistics grouped by quantization / scalar dtype.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantBreakdown {
    pub dtype: String,
    pub tensor_count: usize,
    pub param_count: u64,
    pub byte_size: u64,
}

/// Detailed inspection payload for an OchreML `.dit` (`DIT\x01`) artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DitInspection {
    pub model_name: String,
    pub tag: u8,
    pub n_features_in: Option<usize>,
    pub n_outputs: usize,
    pub feature_names: Option<Vec<String>>,
    pub param_count: usize,
    pub top_features: Vec<FeatureWeight>,
    pub extra_metadata: BTreeMap<String, String>,
}

/// Detailed inspection payload for a GGUF v2/v3 model file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufInspection {
    pub version: u32,
    pub architecture: Option<String>,
    pub alignment: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensor_count: usize,
    pub total_params: u64,
    pub quantization_breakdown: Vec<QuantBreakdown>,
    pub estimated_memory_bytes: u64,
    pub tensors: Vec<TensorSummary>,
}

/// Detailed inspection payload for a single or sharded `.safetensors` archive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafeTensorsInspection {
    pub shard_count: usize,
    pub metadata: BTreeMap<String, String>,
    pub tensor_count: usize,
    pub total_params: u64,
    pub byte_footprint: u64,
    pub tensors: Vec<TensorSummary>,
}

/// Format-specific inspection details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelDetails {
    Dit(DitInspection),
    Gguf(GgufInspection),
    SafeTensors(SafeTensorsInspection),
}

/// Unified inspection result returned by [`inspect_model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelInspection {
    pub path: PathBuf,
    pub format: ModelFormat,
    pub file_size_bytes: u64,
    pub details: ModelDetails,
}

/// Inspects a native `.dit`, `.gguf`, or `.safetensors` model file (or HuggingFace safetensors directory).
pub fn inspect_model(path: &Path) -> OkureResult<ModelInspection> {
    if !path.exists() {
        return Err(OkureError::Model(format!(
            "Model path does not exist: {}",
            path.display()
        )));
    }

    let format = detect_format(path)?;
    match format {
        ModelFormat::Dit => inspect_dit(path),
        ModelFormat::Gguf => inspect_gguf(path),
        ModelFormat::SafeTensors => inspect_safetensors(path),
    }
}

fn detect_format(path: &Path) -> OkureResult<ModelFormat> {
    if path.is_dir() {
        if path.join("model.safetensors").is_file()
            || path.join("model.safetensors.index.json").is_file()
        {
            return Ok(ModelFormat::SafeTensors);
        }
        return Err(OkureError::Model(format!(
            "Directory '{}' does not contain model.safetensors or model.safetensors.index.json",
            path.display()
        )));
    }

    let lower_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if lower_name.ends_with(".dit") {
        return Ok(ModelFormat::Dit);
    }
    if lower_name.ends_with(".gguf") {
        return Ok(ModelFormat::Gguf);
    }
    if lower_name.ends_with(".safetensors") || lower_name.ends_with(".safetensors.index.json") {
        return Ok(ModelFormat::SafeTensors);
    }

    // Fallback to magic-byte sniffing.
    let mut file = File::open(path)?;
    let mut magic = [0u8; 4];
    if file.read_exact(&mut magic).is_ok() {
        if &magic == DIT_MAGIC {
            return Ok(ModelFormat::Dit);
        }
        if &magic == b"GGUF" {
            return Ok(ModelFormat::Gguf);
        }
    }

    Err(OkureError::Model(format!(
        "Unsupported model format for '{}' (expected .dit, .gguf, or .safetensors)",
        path.display()
    )))
}

fn inspect_dit(path: &Path) -> OkureResult<ModelInspection> {
    let raw_bytes = std::fs::read(path)?;
    let file_size_bytes = raw_bytes.len() as u64;
    let (clean, trailer_names) = strip_omfn_trailer(&raw_bytes);

    if clean.len() < 5 || &clean[..4] != DIT_MAGIC {
        return Err(OkureError::Model(format!(
            "Invalid DIT\\x01 header in '{}'",
            path.display()
        )));
    }
    let raw_tag = clean[4];

    // Special-case TAG_NN_STATE_DICT (102) LoRA adapter files which LoadedModel does not wrap.
    if raw_tag == TAG_NN_STATE_DICT {
        let state = LoRAAdapterState::from_dit_bytes(clean, DeviceType::Cpu)
            .map_err(|e| OkureError::Model(format!("Failed to parse LoRA .dit file: {e}")))?;
        let param_count: usize = state
            .adapters
            .iter()
            .map(|a| a.lora_a.numel() + a.lora_b.numel())
            .sum();
        let mut extra_metadata = BTreeMap::new();
        extra_metadata.insert("adapter_count".to_owned(), state.adapters.len().to_string());
        if let Some(first) = state.adapters.first() {
            extra_metadata.insert("lora_rank".to_owned(), first.rank.to_string());
            extra_metadata.insert("lora_alpha".to_owned(), format!("{:.4}", first.alpha));
        }
        let target_names: Vec<String> = state.adapters.iter().map(|a| a.name.clone()).collect();
        extra_metadata.insert(
            "adapters_preview".to_owned(),
            target_names
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
        );

        return Ok(ModelInspection {
            path: path.to_path_buf(),
            format: ModelFormat::Dit,
            file_size_bytes,
            details: ModelDetails::Dit(DitInspection {
                model_name: "LoRAAdapterState".to_owned(),
                tag: raw_tag,
                n_features_in: None,
                n_outputs: 0,
                feature_names: trailer_names,
                param_count,
                top_features: Vec::new(),
                extra_metadata,
            }),
        });
    }

    let path_str = path.to_str().ok_or_else(|| {
        OkureError::Model(format!(
            "Model path '{}' is not valid UTF-8",
            path.display()
        ))
    })?;

    let loaded = LoadedModel::from_dit_path(path_str, Some("cpu"))
        .map_err(|e| OkureError::Model(format!("Failed to load .dit model: {e}")))?;

    let feature_names = loaded.feature_names.or(trailer_names);
    let model_name = loaded.model.model_name().to_owned();
    let n_features_in = loaded.model.n_features_in();
    let n_outputs = loaded.model.n_outputs();

    let mut extra_metadata = BTreeMap::new();
    let (param_count, top_features) =
        extract_dit_metrics(&loaded.model, feature_names.as_deref(), &mut extra_metadata);

    Ok(ModelInspection {
        path: path.to_path_buf(),
        format: ModelFormat::Dit,
        file_size_bytes,
        details: ModelDetails::Dit(DitInspection {
            model_name,
            tag: raw_tag,
            n_features_in,
            n_outputs,
            feature_names,
            param_count,
            top_features,
            extra_metadata,
        }),
    })
}

fn feature_label(names: Option<&[String]>, index: usize) -> String {
    names
        .and_then(|slice| slice.get(index))
        .cloned()
        .unwrap_or_else(|| format!("feature_{index}"))
}

fn top_weights_from_slice(weights: &[f64], names: Option<&[String]>) -> Vec<FeatureWeight> {
    let mut items: Vec<FeatureWeight> = weights
        .iter()
        .enumerate()
        .map(|(idx, &w)| FeatureWeight {
            name: feature_label(names, idx),
            weight: w,
        })
        .collect();
    items.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
    items.truncate(MAX_TOP_FEATURES);
    items
}

fn top_weights_from_matrix_cols(
    rows: usize,
    cols: usize,
    data: &[f64],
    names: Option<&[String]>,
) -> Vec<FeatureWeight> {
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let mut aggregated = vec![0.0f64; cols];
    for r in 0..rows {
        for (c, slot) in aggregated.iter_mut().enumerate() {
            let v = data[r * cols + c];
            if v.abs() > slot.abs() {
                *slot = v;
            }
        }
    }
    top_weights_from_slice(&aggregated, names)
}

fn count_tree_nodes_and_splits(node: &TreeNode, splits: &mut BTreeMap<usize, usize>) -> usize {
    match node {
        TreeNode::Leaf { .. } => 1,
        TreeNode::Internal {
            feature_index,
            left,
            right,
            ..
        } => {
            *splits.entry(*feature_index).or_insert(0) += 1;
            1 + count_tree_nodes_and_splits(left, splits)
                + count_tree_nodes_and_splits(right, splits)
        }
    }
}

fn extract_dit_metrics(
    model: &LoadedModel,
    feature_names: Option<&[String]>,
    extra: &mut BTreeMap<String, String>,
) -> (usize, Vec<FeatureWeight>) {
    match model {
        LoadedModel::LinearRegression(m) => {
            extra.insert("fit_intercept".to_owned(), m.fit_intercept.to_string());
            if let Some(ref coef) = m.coef_ {
                let params = coef.len() + usize::from(m.intercept_.is_some());
                (params, top_weights_from_slice(coef, feature_names))
            } else if let Some(ref mat) = m.coef_multi_ {
                let intercept_len = m.intercept_multi_.as_ref().map_or(0, Vec::len);
                let params = mat.data.len() + intercept_len;
                let top =
                    top_weights_from_matrix_cols(mat.rows, mat.cols, &mat.data, feature_names);
                (params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::Ridge(m) => {
            extra.insert("alpha".to_owned(), format!("{:.6}", m.alpha));
            extra.insert("fit_intercept".to_owned(), m.fit_intercept.to_string());
            if let Some(ref coef) = m.coef_ {
                let params = coef.len() + usize::from(m.intercept_.is_some());
                (params, top_weights_from_slice(coef, feature_names))
            } else if let Some(ref mat) = m.coef_multi_ {
                let intercept_len = m.intercept_multi_.as_ref().map_or(0, Vec::len);
                let params = mat.data.len() + intercept_len;
                let top =
                    top_weights_from_matrix_cols(mat.rows, mat.cols, &mat.data, feature_names);
                (params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::RidgeClassifier(m) => {
            extra.insert("alpha".to_owned(), format!("{:.6}", m.alpha));
            extra.insert("n_classes".to_owned(), m.classes_.len().to_string());
            if let Some(ref coef) = m.coef_ {
                let params = coef.len() + usize::from(m.intercept_.is_some());
                (params, top_weights_from_slice(coef, feature_names))
            } else if let Some(ref mat) = m.coef_multi_ {
                let intercept_len = m.intercept_multi_.as_ref().map_or(0, Vec::len);
                let params = mat.data.len() + intercept_len;
                let top =
                    top_weights_from_matrix_cols(mat.rows, mat.cols, &mat.data, feature_names);
                (params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::LogisticRegression(m) => {
            extra.insert("c".to_owned(), format!("{:.6}", m.c));
            extra.insert("n_classes".to_owned(), m.classes_.len().to_string());
            extra.insert("n_iter".to_owned(), m.n_iter_.to_string());
            if let Some(ref coef) = m.coef_ {
                let params = coef.len() + usize::from(m.intercept_.is_some());
                (params, top_weights_from_slice(coef, feature_names))
            } else if let Some(ref mat) = m.coef_multi_ {
                let intercept_len = m.intercept_multi_.as_ref().map_or(0, Vec::len);
                let params = mat.data.len() + intercept_len;
                let top =
                    top_weights_from_matrix_cols(mat.rows, mat.cols, &mat.data, feature_names);
                (params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::LinearSVC(m) => {
            extra.insert("c".to_owned(), format!("{:.6}", m.c));
            extra.insert("loss".to_owned(), m.loss.clone());
            extra.insert("n_classes".to_owned(), m.classes_.len().to_string());
            if let Some(ref mat) = m.coef_ {
                let intercept_len = m.intercept_.as_ref().map_or(0, Vec::len);
                let params = mat.data.len() + intercept_len;
                let top =
                    top_weights_from_matrix_cols(mat.rows, mat.cols, &mat.data, feature_names);
                (params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::DecisionTreeClassifier(m) => {
            extra.insert("criterion".to_owned(), m.criterion.clone());
            extra.insert("n_classes".to_owned(), m.classes_.len().to_string());
            if let Some(ref root) = m.root {
                let mut splits = BTreeMap::new();
                let nodes = count_tree_nodes_and_splits(root, &mut splits);
                extra.insert("tree_nodes".to_owned(), nodes.to_string());
                let total_splits: usize = splits.values().sum();
                let mut top: Vec<FeatureWeight> = splits
                    .into_iter()
                    .map(|(feat_idx, count)| FeatureWeight {
                        name: feature_label(feature_names, feat_idx),
                        weight: if total_splits > 0 {
                            (count as f64) / (total_splits as f64)
                        } else {
                            0.0
                        },
                    })
                    .collect();
                top.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
                top.truncate(MAX_TOP_FEATURES);
                (nodes, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::DecisionTreeRegressor(m) => {
            extra.insert("criterion".to_owned(), m.criterion.clone());
            if let Some(ref root) = m.root {
                let mut splits = BTreeMap::new();
                let nodes = count_tree_nodes_and_splits(root, &mut splits);
                extra.insert("tree_nodes".to_owned(), nodes.to_string());
                let total_splits: usize = splits.values().sum();
                let mut top: Vec<FeatureWeight> = splits
                    .into_iter()
                    .map(|(feat_idx, count)| FeatureWeight {
                        name: feature_label(feature_names, feat_idx),
                        weight: if total_splits > 0 {
                            (count as f64) / (total_splits as f64)
                        } else {
                            0.0
                        },
                    })
                    .collect();
                top.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
                top.truncate(MAX_TOP_FEATURES);
                (nodes, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::RandomForestClassifier(m) => {
            extra.insert("ensemble".to_owned(), "random_forest_classifier".to_owned());
            (m.n_features_in().unwrap_or(0), Vec::new())
        }
        LoadedModel::RandomForestRegressor(m) => {
            extra.insert("ensemble".to_owned(), "random_forest_regressor".to_owned());
            (m.n_features_in().unwrap_or(0), Vec::new())
        }
        LoadedModel::MLPClassifier(m) => {
            extra.insert("activation".to_owned(), m.activation_name().to_owned());
            if let Some((coefs, intercepts)) = m.coefs_and_intercepts() {
                let w_params: usize = coefs.iter().map(|c| c.data.len()).sum();
                let b_params: usize = intercepts.iter().map(Vec::len).sum();
                extra.insert("n_weight_matrices".to_owned(), coefs.len().to_string());
                let top = coefs
                    .first()
                    .map(|first| {
                        let mut norms = vec![0.0f64; first.rows];
                        for (r, norm_slot) in norms.iter_mut().enumerate() {
                            let row_slice = &first.data[r * first.cols..(r + 1) * first.cols];
                            let sq_sum: f64 = row_slice.iter().map(|v| v * v).sum();
                            *norm_slot = sq_sum.sqrt();
                        }
                        top_weights_from_slice(&norms, feature_names)
                    })
                    .unwrap_or_default();
                (w_params + b_params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::MLPRegressor(m) => {
            extra.insert("activation".to_owned(), m.activation_name().to_owned());
            if let Some((coefs, intercepts)) = m.coefs_and_intercepts() {
                let w_params: usize = coefs.iter().map(|c| c.data.len()).sum();
                let b_params: usize = intercepts.iter().map(Vec::len).sum();
                extra.insert("n_weight_matrices".to_owned(), coefs.len().to_string());
                let top = coefs
                    .first()
                    .map(|first| {
                        let mut norms = vec![0.0f64; first.rows];
                        for (r, norm_slot) in norms.iter_mut().enumerate() {
                            let row_slice = &first.data[r * first.cols..(r + 1) * first.cols];
                            let sq_sum: f64 = row_slice.iter().map(|v| v * v).sum();
                            *norm_slot = sq_sum.sqrt();
                        }
                        top_weights_from_slice(&norms, feature_names)
                    })
                    .unwrap_or_default();
                (w_params + b_params, top)
            } else {
                (0, Vec::new())
            }
        }
        LoadedModel::MultinomialNB(m) => {
            extra.insert("alpha".to_owned(), format!("{:.6}", m.alpha));
            if let Some(ref classes) = m.classes_ {
                extra.insert("n_classes".to_owned(), classes.len().to_string());
            }
            let p_feat = m.feature_log_prob_.as_ref().map_or(0, |mat| mat.data.len());
            let p_prior = m.class_log_prior_.as_ref().map_or(0, Vec::len);
            (p_feat + p_prior, Vec::new())
        }
        LoadedModel::BernoulliNB(m) => {
            extra.insert("alpha".to_owned(), format!("{:.6}", m.alpha));
            if let Some(ref classes) = m.classes_ {
                extra.insert("n_classes".to_owned(), classes.len().to_string());
            }
            let p_feat = m.feature_log_prob_.as_ref().map_or(0, |mat| mat.data.len());
            let p_prior = m.class_log_prior_.as_ref().map_or(0, Vec::len);
            (p_feat + p_prior, Vec::new())
        }
        LoadedModel::ComplementNB(m) => {
            extra.insert("alpha".to_owned(), format!("{:.6}", m.alpha));
            if let Some(ref classes) = m.classes_ {
                extra.insert("n_classes".to_owned(), classes.len().to_string());
            }
            let p_feat = m.feature_log_prob_.as_ref().map_or(0, |mat| mat.data.len());
            let p_prior = m.class_log_prior_.as_ref().map_or(0, Vec::len);
            (p_feat + p_prior, Vec::new())
        }
        LoadedModel::Sequential(m) => {
            extra.insert("num_layers".to_owned(), m.layers.len().to_string());
            (m.num_parameters(), Vec::new())
        }
        LoadedModel::CausalLM(lm) => {
            extra.insert("vocab_size".to_owned(), lm.config.vocab_size.to_string());
            extra.insert("d_model".to_owned(), lm.config.d_model.to_string());
            extra.insert("num_layers".to_owned(), lm.config.num_layers.to_string());
            extra.insert("num_heads".to_owned(), lm.config.num_heads.to_string());
            extra.insert(
                "num_kv_heads".to_owned(),
                lm.config.num_kv_heads.to_string(),
            );
            extra.insert("max_seq_len".to_owned(), lm.config.max_seq_len.to_string());
            extra.insert("weight_bytes".to_owned(), lm.weight_bytes().to_string());
            extra.insert("quant_summary".to_owned(), lm.quant_summary());

            let params = match &lm.weights {
                CausalLMWeights::Trainable(t) => {
                    let mut total = t.tok_embeddings.weight.numel()
                        + t.final_norm.gamma.numel()
                        + t.lm_head.weight.numel()
                        + t.lm_head.bias.as_ref().map_or(0, |b| b.numel());
                    for layer in &t.layers {
                        for p in layer.parameters() {
                            total += p.numel();
                        }
                    }
                    total
                }
                CausalLMWeights::Compact(c) => {
                    let mut total = c.tok_embeddings.rows * c.tok_embeddings.cols
                        + c.final_norm.len()
                        + c.lm_head.as_ref().map_or(0, |h| h.rows * h.cols);
                    for layer in &c.layers {
                        total += layer.attn_norm.len()
                            + layer.q_proj.rows * layer.q_proj.cols
                            + layer.q_bias.as_ref().map_or(0, Vec::len)
                            + layer.k_proj.rows * layer.k_proj.cols
                            + layer.k_bias.as_ref().map_or(0, Vec::len)
                            + layer.v_proj.rows * layer.v_proj.cols
                            + layer.v_bias.as_ref().map_or(0, Vec::len)
                            + layer.o_proj.rows * layer.o_proj.cols
                            + layer.o_bias.as_ref().map_or(0, Vec::len)
                            + layer.q_norm.as_ref().map_or(0, Vec::len)
                            + layer.k_norm.as_ref().map_or(0, Vec::len)
                            + layer.ffn_norm.len()
                            + layer.w_gate.rows * layer.w_gate.cols
                            + layer.w_up.rows * layer.w_up.cols
                            + layer.w_down.rows * layer.w_down.cols;
                    }
                    total
                }
            };
            (params, Vec::new())
        }
    }
}

fn inspect_gguf(path: &Path) -> OkureResult<ModelInspection> {
    let file_size_bytes = std::fs::metadata(path)?.len();

    // Validate and open using ochreml's native GGUF reader.
    let gguf = GgufFile::open(path)
        .map_err(|e| OkureError::Model(format!("Failed to parse GGUF file: {e}")))?;

    let architecture = gguf
        .kv("general.architecture")
        .and_then(|v| v.as_str())
        .map(str::to_owned);

    // Enumerate the complete KV metadata table and tensor directory from the GGUF header.
    let (metadata, tensors) = parse_gguf_directory(path, &gguf)?;

    let mut total_params = 0u64;
    let mut estimated_memory_bytes = 0u64;
    let mut breakdown_map: BTreeMap<String, QuantBreakdown> = BTreeMap::new();

    for t in &tensors {
        total_params = total_params.saturating_add(t.num_params);
        estimated_memory_bytes = estimated_memory_bytes.saturating_add(t.size_bytes);
        let entry = breakdown_map
            .entry(t.dtype.clone())
            .or_insert_with(|| QuantBreakdown {
                dtype: t.dtype.clone(),
                tensor_count: 0,
                param_count: 0,
                byte_size: 0,
            });
        entry.tensor_count += 1;
        entry.param_count = entry.param_count.saturating_add(t.num_params);
        entry.byte_size = entry.byte_size.saturating_add(t.size_bytes);
    }

    let mut quantization_breakdown: Vec<QuantBreakdown> = breakdown_map.into_values().collect();
    quantization_breakdown.sort_by_key(|a| std::cmp::Reverse(a.byte_size));

    Ok(ModelInspection {
        path: path.to_path_buf(),
        format: ModelFormat::Gguf,
        file_size_bytes,
        details: ModelDetails::Gguf(GgufInspection {
            version: gguf.version,
            architecture,
            alignment: gguf.alignment,
            metadata,
            tensor_count: tensors.len(),
            total_params,
            quantization_breakdown,
            estimated_memory_bytes,
            tensors,
        }),
    })
}

fn parse_gguf_directory(
    path: &Path,
    gguf: &GgufFile,
) -> OkureResult<(BTreeMap<String, String>, Vec<TensorSummary>)> {
    let file = File::open(path)?;
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(OkureError::Model("Invalid GGUF magic".to_owned()));
    }
    let _version = read_u32_le(&mut r)?;
    let tensor_count = usize::try_from(read_u64_le(&mut r)?)
        .map_err(|_| OkureError::Model("GGUF tensor_count overflow".to_owned()))?;
    let kv_count = usize::try_from(read_u64_le(&mut r)?)
        .map_err(|_| OkureError::Model("GGUF kv_count overflow".to_owned()))?;

    if kv_count > MAX_GGUF_KV_COUNT || tensor_count > MAX_GGUF_TENSOR_COUNT {
        return Err(OkureError::Model(
            "GGUF header counts exceed safety limits".to_owned(),
        ));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut r)?;
        let val_type = read_u32_le(&mut r)?;
        let val_display = read_gguf_value_summary(&mut r, val_type, 0)?;
        metadata.insert(key, val_display);
    }

    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut r)?;
        let n_dims = read_u32_le(&mut r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let d = usize::try_from(read_u64_le(&mut r)?)
                .map_err(|_| OkureError::Model(format!("GGUF tensor '{name}' dim overflow")))?;
            dims.push(d);
        }
        let ggml_type = read_u32_le(&mut r)?;
        let _offset = read_u64_le(&mut r)?;

        // Cross-check with ochreml's parsed GgufTensorInfo when available.
        let (dtype, size_bytes) = if let Some(info) = gguf.tensor_info(&name) {
            let bytes = compute_quant_tensor_bytes(info.qtype, &info.dims);
            (format!("{}", info.qtype), bytes)
        } else {
            let dtype_name = ggml_type_name(ggml_type);
            let elems = dims
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            (dtype_name.to_owned(), elems.saturating_mul(2))
        };

        let num_params = dims
            .iter()
            .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));

        tensors.push(TensorSummary {
            name,
            shape: dims,
            dtype,
            num_params,
            size_bytes,
        });
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((metadata, tensors))
}

fn compute_quant_tensor_bytes(qtype: QuantType, dims: &[usize]) -> u64 {
    if dims.is_empty() {
        return 0;
    }
    let innermost = dims[0];
    let outer_rows = dims[1..]
        .iter()
        .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
    let row_bytes = qtype.row_bytes(innermost).unwrap_or(innermost * 4) as u64;
    outer_rows.saturating_mul(row_bytes)
}

fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

fn read_u8_le(r: &mut impl Read) -> OkureResult<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16_le(r: &mut impl Read) -> OkureResult<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le(r: &mut impl Read) -> OkureResult<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(r: &mut impl Read) -> OkureResult<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut impl Read) -> OkureResult<String> {
    let len = usize::try_from(read_u64_le(r)?)
        .map_err(|_| OkureError::Model("GGUF string length overflow".to_owned()))?;
    if len > MAX_GGUF_STR_BYTES {
        return Err(OkureError::Model(format!(
            "GGUF string length {len} exceeds safety limit"
        )));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_gguf_value_summary(r: &mut impl Read, val_type: u32, depth: usize) -> OkureResult<String> {
    if depth > 4 {
        return Err(OkureError::Model("GGUF array nesting too deep".to_owned()));
    }
    match val_type {
        0 => Ok(read_u8_le(r)?.to_string()),
        1 => Ok((read_u8_le(r)? as i8).to_string()),
        2 => Ok(read_u16_le(r)?.to_string()),
        3 => Ok((read_u16_le(r)? as i16).to_string()),
        4 => Ok(read_u32_le(r)?.to_string()),
        5 => Ok((read_u32_le(r)? as i32).to_string()),
        6 => {
            let bits = read_u32_le(r)?;
            Ok(format!("{}", f32::from_bits(bits)))
        }
        7 => Ok((read_u8_le(r)? != 0).to_string()),
        8 => read_gguf_string(r),
        9 => {
            let elem_type = read_u32_le(r)?;
            let len = usize::try_from(read_u64_le(r)?)
                .map_err(|_| OkureError::Model("GGUF array length overflow".to_owned()))?;
            if len > MAX_GGUF_ARRAY_LEN {
                return Err(OkureError::Model(format!(
                    "GGUF array length {len} exceeds safety limit"
                )));
            }
            let mut preview = Vec::new();
            for i in 0..len {
                let item = read_gguf_value_summary(r, elem_type, depth + 1)?;
                if i < 6 {
                    preview.push(item);
                }
            }
            if len <= 6 {
                Ok(format!("[{}]", preview.join(", ")))
            } else {
                Ok(format!("[{}, ... ({len} items)]", preview.join(", ")))
            }
        }
        10 => Ok(read_u64_le(r)?.to_string()),
        11 => Ok((read_u64_le(r)? as i64).to_string()),
        12 => {
            let bits = read_u64_le(r)?;
            Ok(format!("{}", f64::from_bits(bits)))
        }
        other => Err(OkureError::Model(format!(
            "Unsupported GGUF metadata value type {other}"
        ))),
    }
}

fn inspect_safetensors(path: &Path) -> OkureResult<ModelInspection> {
    // Open and validate via ochreml's native SafeTensorsArchive.
    let archive = SafeTensorsArchive::open(path)
        .map_err(|e| OkureError::Model(format!("Failed to parse SafeTensors archive: {e}")))?;

    let shard_paths = resolve_safetensors_shards(path)?;
    let mut file_size_bytes = 0u64;
    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::new();
    let mut total_params = 0u64;
    let mut byte_footprint = 0u64;

    for shard in &shard_paths {
        file_size_bytes = file_size_bytes.saturating_add(std::fs::metadata(shard)?.len());
        let (shard_meta, shard_tensors) = parse_safetensors_header(shard, &archive)?;
        for (k, v) in shard_meta {
            metadata.entry(k).or_insert(v);
        }
        for t in shard_tensors {
            total_params = total_params.saturating_add(t.num_params);
            byte_footprint = byte_footprint.saturating_add(t.size_bytes);
            tensors.push(t);
        }
    }

    tensors.sort_by(|a, b| a.name.cmp(&b.name));

    Ok(ModelInspection {
        path: path.to_path_buf(),
        format: ModelFormat::SafeTensors,
        file_size_bytes,
        details: ModelDetails::SafeTensors(SafeTensorsInspection {
            shard_count: shard_paths.len(),
            metadata,
            tensor_count: tensors.len(),
            total_params,
            byte_footprint,
            tensors,
        }),
    })
}

fn resolve_safetensors_shards(path: &Path) -> OkureResult<Vec<PathBuf>> {
    if path.is_dir() {
        let single = path.join("model.safetensors");
        if single.is_file() {
            return Ok(vec![single]);
        }
        let index = path.join("model.safetensors.index.json");
        if index.is_file() {
            return resolve_index_shards(&index);
        }
        return Err(OkureError::Model(format!(
            "No model.safetensors or index JSON found in '{}'",
            path.display()
        )));
    }

    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if name.ends_with(".index.json") || name.ends_with(".json") {
        resolve_index_shards(path)
    } else {
        Ok(vec![path.to_path_buf()])
    }
}

fn resolve_index_shards(index_path: &Path) -> OkureResult<Vec<PathBuf>> {
    let text = std::fs::read_to_string(index_path)?;
    let root: serde_json::Value = serde_json::from_str(&text)?;
    let weight_map = root
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| {
            OkureError::Model("SafeTensors index JSON missing 'weight_map'".to_owned())
        })?;
    let parent = index_path.parent().unwrap_or_else(|| Path::new("."));
    let mut shard_names = BTreeSet::new();
    for val in weight_map.values() {
        let shard_file = val.as_str().ok_or_else(|| {
            OkureError::Model("SafeTensors weight_map entry must be a string".to_owned())
        })?;
        if shard_file.is_empty() || shard_file.contains("..") {
            return Err(OkureError::Model(format!(
                "Invalid SafeTensors shard path '{shard_file}'"
            )));
        }
        shard_names.insert(shard_file.to_owned());
    }
    Ok(shard_names.into_iter().map(|s| parent.join(s)).collect())
}

fn parse_safetensors_header(
    shard_path: &Path,
    archive: &SafeTensorsArchive,
) -> OkureResult<(BTreeMap<String, String>, Vec<TensorSummary>)> {
    let mut file = File::open(shard_path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(OkureError::Model(format!(
            "Invalid SafeTensors header length {header_len}"
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let root: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let obj = root
        .as_object()
        .ok_or_else(|| OkureError::Model("SafeTensors header must be a JSON object".to_owned()))?;

    let mut metadata = BTreeMap::new();
    let mut tensors = Vec::with_capacity(obj.len());

    for (key, val) in obj {
        if key == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    let display = mv
                        .as_str()
                        .map_or_else(|| mv.to_string(), ToOwned::to_owned);
                    metadata.insert(mk.clone(), display);
                }
            }
            continue;
        }

        if let Some(meta) = archive.tensor_info(key) {
            let num_params = meta
                .shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            tensors.push(TensorSummary {
                name: key.clone(),
                shape: meta.shape.clone(),
                dtype: meta.dtype.as_hf_str().to_owned(),
                num_params,
                size_bytes: meta.byte_len as u64,
            });
        } else if let Some(entry_obj) = val.as_object() {
            let dtype = entry_obj
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("UNKNOWN")
                .to_owned();
            let shape: Vec<usize> = entry_obj
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|n| usize::try_from(n).ok()))
                        .collect()
                })
                .unwrap_or_default();
            let size_bytes = entry_obj
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| {
                    if arr.len() == 2 {
                        let start = arr[0].as_u64()?;
                        let end = arr[1].as_u64()?;
                        end.checked_sub(start)
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            let num_params = shape
                .iter()
                .fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
            tensors.push(TensorSummary {
                name: key.clone(),
                shape,
                dtype,
                num_params,
                size_bytes,
            });
        }
    }

    Ok((metadata, tensors))
}
