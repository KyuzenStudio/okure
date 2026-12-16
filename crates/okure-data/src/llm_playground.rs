use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ochreml::device::DeviceType;
use ochreml::dit_runtime::LoadedModel;
use ochreml::nn::attention::KVCacheDType;
use ochreml::nn::dtype::DType;
use ochreml::nn::gguf::load_causal_lm_from_gguf;
use ochreml::nn::lora::CausalLMLoRA;
use ochreml::nn::quant::QuantType;
use ochreml::nn::safetensors::load_causal_lm_from_safetensors;
use ochreml::nn::tokenizer::{BpeTokenizer, StreamDecoder};
use ochreml::nn::transformer::{CausalLM, CausalLMConfig};
use okure_core::error::{OkureError, OkureResult};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

/// Configuration for loading a local [`CausalLM`] session.
#[derive(Debug, Clone)]
pub struct LlmLoadOptions {
    pub device: DeviceType,
    pub dtype: DType,
    pub quant: Option<QuantType>,
    pub max_seq_len: Option<usize>,
    pub kv_dtype: KVCacheDType,
    pub tokenizer_path: Option<PathBuf>,
}

impl Default for LlmLoadOptions {
    fn default() -> Self {
        Self {
            device: DeviceType::Cpu,
            dtype: DType::F32,
            quant: None,
            max_seq_len: None,
            kv_dtype: KVCacheDType::F16,
            tokenizer_path: None,
        }
    }
}

/// Sampling and decoding parameters for local LLM generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_token_ids: Vec<usize>,
    pub skip_special_tokens: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 128,
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
            stop_token_ids: Vec::new(),
            skip_special_tokens: true,
        }
    }
}

/// Events emitted over the async stream during local LLM token generation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum LlmStreamEvent {
    Token(String),
    Stats {
        ttft_ms: f64,
        tokens_per_sec: f64,
        total_tokens: usize,
    },
    Done,
    Error(String),
}

#[derive(Clone)]
enum SessionTokenizer {
    Bpe(Box<BpeTokenizer>),
    ByteLevel { vocab_size: usize },
}

impl SessionTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        match self {
            Self::Bpe(tok) => {
                let ids = tok.encode(text, true);
                if ids.is_empty() {
                    vec![tok.bos_token_id.unwrap_or(0)]
                } else {
                    ids
                }
            }
            Self::ByteLevel { vocab_size } => {
                let modulus = (*vocab_size).max(1);
                if text.is_empty() {
                    return vec![0];
                }
                text.as_bytes()
                    .iter()
                    .map(|&b| usize::from(b) % modulus)
                    .collect()
            }
        }
    }

    fn stop_tokens(&self, extra: &[usize]) -> Vec<usize> {
        let mut stops = extra.to_vec();
        if let Self::Bpe(tok) = self {
            for &id in &tok.stop_token_ids {
                if !stops.contains(&id) {
                    stops.push(id);
                }
            }
            if let Some(eos) = tok.eos_token_id
                && !stops.contains(&eos)
            {
                stops.push(eos);
            }
        }
        stops
    }

    fn new_stream_decoder(&self) -> StreamDecoder {
        match self {
            Self::Bpe(tok) => StreamDecoder::for_tokenizer(tok),
            Self::ByteLevel { .. } => StreamDecoder::new(),
        }
    }

    fn decode_token(
        &self,
        decoder: &mut StreamDecoder,
        token_id: usize,
        skip_special_tokens: bool,
    ) -> String {
        match self {
            Self::Bpe(tok) => decoder.push_token(tok, token_id, skip_special_tokens),
            Self::ByteLevel { .. } => {
                let byte = (token_id & 0xFF) as u8;
                decoder.push_bytes(&[byte])
            }
        }
    }

    fn is_bpe(&self) -> bool {
        matches!(self, Self::Bpe(_))
    }
}

/// Interactive local LLM playground session powered by pure-Rust [`ochreml::nn::transformer::CausalLM`].
///
/// Supports loading `.dit`, `.gguf`, and `.safetensors` models, optional `tokenizer.json`
/// with automatic byte-level fallback, hot attach/detach toggling of `.dit` LoRA adapters,
/// and async token-by-token streaming with TTFT and throughput telemetry.
pub struct LocalLlmSession {
    model: CausalLM,
    tokenizer: SessionTokenizer,
    model_path: Option<PathBuf>,
    cached_lora: Option<CausalLMLoRA>,
    lora_path: Option<PathBuf>,
    lora_enabled: bool,
}

impl LocalLlmSession {
    /// Loads a `CausalLM` from `.dit`, `.gguf`, or `.safetensors` (or HF directory) along with an
    /// optional `tokenizer.json`, falling back to a byte-level tokenizer if none is found.
    pub fn load(model_path: impl AsRef<Path>, opts: LlmLoadOptions) -> OkureResult<Self> {
        let path = model_path.as_ref();
        if !path.exists() {
            return Err(OkureError::Model(format!(
                "LLM model path does not exist: {}",
                path.display()
            )));
        }

        let lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();

        let (model, embedded_tok) = if path.is_dir()
            || lower.ends_with(".safetensors")
            || lower.ends_with(".safetensors.index.json")
        {
            let lm = load_causal_lm_from_safetensors(
                path,
                None,
                opts.device,
                opts.dtype,
                opts.quant,
                opts.max_seq_len,
                opts.kv_dtype,
            )
            .map_err(|e| OkureError::Model(format!("Failed to load SafeTensors CausalLM: {e}")))?;
            let tok = lm.embedded_tokenizer.clone();
            (lm, tok)
        } else if lower.ends_with(".gguf") {
            load_causal_lm_from_gguf(path, opts.device, opts.max_seq_len, opts.kv_dtype)
                .map_err(|e| OkureError::Model(format!("Failed to load GGUF CausalLM: {e}")))?
        } else if lower.ends_with(".dit") {
            let path_str = path.to_str().ok_or_else(|| {
                OkureError::Model(format!(
                    "Model path '{}' is not valid UTF-8",
                    path.display()
                ))
            })?;
            let dev_str = opts.device.to_string();
            let loaded = LoadedModel::from_dit_path(path_str, Some(&dev_str))
                .map_err(|e| OkureError::Model(format!("Failed to load .dit model: {e}")))?;
            let LoadedModel::CausalLM(lm) = loaded.model else {
                return Err(OkureError::Model(format!(
                    "Expected CausalLM .dit file, found '{}'",
                    loaded.model.model_name()
                )));
            };
            let tok = lm.embedded_tokenizer.clone();
            (*lm, tok)
        } else {
            return Err(OkureError::Model(format!(
                "Unsupported LLM file format '{}' (expected .dit, .gguf, or .safetensors)",
                path.display()
            )));
        };

        let tokenizer = resolve_tokenizer(
            path,
            opts.tokenizer_path.as_deref(),
            embedded_tok,
            model.config.vocab_size,
        )?;

        let cached_lora = model.lora.clone();
        let lora_enabled = cached_lora.is_some();

        Ok(Self {
            model,
            tokenizer,
            model_path: Some(path.to_path_buf()),
            cached_lora,
            lora_path: None,
            lora_enabled,
        })
    }

    /// Constructs a session directly from an in-memory [`CausalLM`] and optional [`BpeTokenizer`].
    pub fn from_model(model: CausalLM, tokenizer: Option<BpeTokenizer>) -> Self {
        let vocab_size = model.config.vocab_size;
        let resolved_tok = tokenizer
            .or_else(|| model.embedded_tokenizer.clone())
            .map_or(SessionTokenizer::ByteLevel { vocab_size }, |t| {
                SessionTokenizer::Bpe(Box::new(t))
            });
        let cached_lora = model.lora.clone();
        let lora_enabled = cached_lora.is_some();
        Self {
            model,
            tokenizer: resolved_tok,
            model_path: None,
            cached_lora,
            lora_path: None,
            lora_enabled,
        }
    }

    /// Returns the loaded model architecture configuration.
    pub fn config(&self) -> &CausalLMConfig {
        &self.model.config
    }

    /// Returns the backing model path if loaded from disk.
    pub fn model_path(&self) -> Option<&Path> {
        self.model_path.as_deref()
    }

    /// Returns whether a BPE tokenizer is active (`false` means byte-level fallback is active).
    pub fn uses_bpe_tokenizer(&self) -> bool {
        self.tokenizer.is_bpe()
    }

    /// Loads and attaches a LoRA adapter from a `DIT\x01` (`TAG_NN_STATE_DICT = 102`) `.dit` file.
    pub fn attach_lora_from_dit(&mut self, adapter_path: impl AsRef<Path>) -> OkureResult<()> {
        let path = adapter_path.as_ref();
        let path_str = path.to_str().ok_or_else(|| {
            OkureError::Model(format!(
                "LoRA adapter path '{}' is not valid UTF-8",
                path.display()
            ))
        })?;
        self.model
            .load_lora(path_str)
            .map_err(|e| OkureError::Model(format!("Failed to attach LoRA adapter: {e}")))?;
        self.cached_lora = self.model.lora.clone();
        self.lora_path = Some(path.to_path_buf());
        self.lora_enabled = true;
        Ok(())
    }

    /// Attaches an in-memory [`CausalLMLoRA`] adapter to the session.
    pub fn attach_lora(&mut self, adapter: CausalLMLoRA) -> OkureResult<()> {
        if adapter.layers.len() != self.model.config.num_layers {
            return Err(OkureError::Model(format!(
                "LoRA adapter layer count {} does not match model num_layers {}",
                adapter.layers.len(),
                self.model.config.num_layers
            )));
        }
        self.model.lora = Some(adapter.clone());
        self.cached_lora = Some(adapter);
        self.lora_enabled = true;
        Ok(())
    }

    /// Detaches any active LoRA adapter from inference (keeping it cached for quick re-enabling).
    pub fn detach_lora(&mut self) -> Option<CausalLMLoRA> {
        self.lora_enabled = false;
        self.model.lora.take()
    }

    /// Toggles the loaded LoRA adapter on or off without reloading weights from disk.
    pub fn set_lora_enabled(&mut self, enabled: bool) -> OkureResult<bool> {
        if enabled {
            let Some(adapter) = self.cached_lora.clone() else {
                return Err(OkureError::Model(
                    "No LoRA adapter loaded to enable".to_owned(),
                ));
            };
            self.model.lora = Some(adapter);
            self.lora_enabled = true;
        } else {
            self.model.lora = None;
            self.lora_enabled = false;
        }
        Ok(self.lora_enabled)
    }

    /// Returns `true` when a LoRA adapter is currently attached and active for inference.
    pub fn is_lora_enabled(&self) -> bool {
        self.lora_enabled && self.model.has_lora()
    }

    /// Returns `true` if a LoRA adapter is cached (whether currently enabled or toggled off).
    pub fn has_cached_lora(&self) -> bool {
        self.cached_lora.is_some()
    }

    /// Returns the number of active LoRA parameters (`0` if detached).
    pub fn lora_num_parameters(&self) -> usize {
        self.model.lora_num_parameters()
    }

    /// Returns the loaded LoRA adapter path if loaded from disk.
    pub fn lora_path(&self) -> Option<&Path> {
        self.lora_path.as_deref()
    }

    /// Encodes `prompt` into token IDs using the active tokenizer.
    pub fn encode_prompt(&self, prompt: &str) -> Vec<usize> {
        self.tokenizer.encode(prompt)
    }

    /// Starts asynchronous token generation and returns an unbounded receiver of [`LlmStreamEvent`]s.
    pub fn generate_stream(
        &self,
        prompt: impl Into<String>,
        config: GenerationConfig,
        cancel: Arc<AtomicBool>,
    ) -> mpsc::UnboundedReceiver<LlmStreamEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.generate_stream_into(prompt, config, cancel, tx);
        rx
    }

    /// Runs asynchronous token generation in a blocking worker task, forwarding [`LlmStreamEvent`]s into `tx`.
    pub fn generate_stream_into(
        &self,
        prompt: impl Into<String>,
        config: GenerationConfig,
        cancel: Arc<AtomicBool>,
        tx: mpsc::UnboundedSender<LlmStreamEvent>,
    ) {
        let model = self.model.clone();
        let tokenizer = self.tokenizer.clone();
        let prompt_str = prompt.into();

        tokio::task::spawn_blocking(move || {
            run_decode_loop(model, tokenizer, &prompt_str, &config, &cancel, &tx);
        });
    }
}

fn resolve_tokenizer(
    model_path: &Path,
    explicit_path: Option<&Path>,
    embedded: Option<BpeTokenizer>,
    vocab_size: usize,
) -> OkureResult<SessionTokenizer> {
    if let Some(tok_path) = explicit_path {
        let tok = BpeTokenizer::from_file(tok_path)
            .map_err(|e| OkureError::Model(format!("Failed to load tokenizer.json: {e}")))?;
        return Ok(SessionTokenizer::Bpe(Box::new(tok)));
    }

    if let Some(tok) = embedded {
        return Ok(SessionTokenizer::Bpe(Box::new(tok)));
    }

    let candidate_dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or_else(|| Path::new("."))
    };
    let sibling_tok = candidate_dir.join("tokenizer.json");
    if sibling_tok.is_file()
        && let Ok(tok) = BpeTokenizer::from_file(&sibling_tok)
    {
        return Ok(SessionTokenizer::Bpe(Box::new(tok)));
    }

    Ok(SessionTokenizer::ByteLevel { vocab_size })
}

fn run_decode_loop(
    model: CausalLM,
    tokenizer: SessionTokenizer,
    prompt: &str,
    config: &GenerationConfig,
    cancel: &AtomicBool,
    tx: &mpsc::UnboundedSender<LlmStreamEvent>,
) {
    let prompt_ids = tokenizer.encode(prompt);
    let stop_ids = tokenizer.stop_tokens(&config.stop_token_ids);
    let available_ctx = model.config.max_seq_len.saturating_sub(prompt_ids.len());
    let effective_max_new_tokens = if prompt_ids.len() < model.config.max_seq_len {
        config.max_new_tokens.min(available_ctx)
    } else {
        config.max_new_tokens
    };

    let start = Instant::now();
    let mut session = match model.begin_decode(
        &prompt_ids,
        effective_max_new_tokens,
        config.temperature,
        config.top_k,
        config.top_p,
        &stop_ids,
        None,
        config.seed,
    ) {
        Ok(s) => s,
        Err(err) => {
            let _ = tx.send(LlmStreamEvent::Error(format!(
                "Failed to initialize decode session: {err}"
            )));
            return;
        }
    };

    let mut decoder = tokenizer.new_stream_decoder();
    let mut ttft_ms: Option<f64> = None;
    let mut total_tokens = 0usize;

    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        match session.next_token() {
            Ok(Some(token_id)) => {
                if ttft_ms.is_none() {
                    ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
                total_tokens += 1;
                let piece =
                    tokenizer.decode_token(&mut decoder, token_id, config.skip_special_tokens);
                if !piece.is_empty() && tx.send(LlmStreamEvent::Token(piece)).is_err() {
                    return;
                }
            }
            Ok(None) => break,
            Err(err) => {
                let _ = tx.send(LlmStreamEvent::Error(format!(
                    "Token generation failed: {err}"
                )));
                return;
            }
        }
    }

    let tail = decoder.flush();
    if !tail.is_empty() {
        let _ = tx.send(LlmStreamEvent::Token(tail));
    }

    let elapsed_secs = start.elapsed().as_secs_f64();
    let tokens_per_sec = if total_tokens > 0 && elapsed_secs > 0.0 {
        (total_tokens as f64) / elapsed_secs
    } else {
        0.0
    };

    let _ = tx.send(LlmStreamEvent::Stats {
        ttft_ms: ttft_ms.unwrap_or(0.0),
        tokens_per_sec,
        total_tokens,
    });
    let _ = tx.send(LlmStreamEvent::Done);
}
