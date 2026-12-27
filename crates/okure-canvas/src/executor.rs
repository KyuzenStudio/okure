//! Pure-Rust native DAG executor running directly on `ochreml` (zero Python).

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use arrow_array::Array;
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
    UInt32Type, UInt64Type,
};
use arrow_schema::DataType;
use ochreml::decomposition::PCA;
use ochreml::device::{DeviceType, parse_device};
use ochreml::error::OchreError;
use ochreml::forest::{RandomForestClassifier, RandomForestRegressor};
use ochreml::hist_gradient_boosting::{
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
};
use ochreml::logistic_regression::LogisticRegression;
use ochreml::matrix::Matrix;
use ochreml::metrics::{
    accuracy_score_core, confusion_matrix_core, mean_absolute_error_core, mean_squared_error_core,
    prf_core, r2_score_core, root_mean_squared_error_core,
};
use ochreml::model_selection::compute_train_test_split_indices;
use ochreml::nn::attention::{KVCacheDType, RoPE};
use ochreml::nn::dataset::{TokenBinDType, TokenDataset};
use ochreml::nn::dtype::DType;
use ochreml::nn::gguf::load_causal_lm_from_gguf;
use ochreml::nn::lora::LoRAAdapterState;
use ochreml::nn::qlora_train::{LoRAOptimizerKind, LoRATrainOptions};
use ochreml::nn::quant::{QuantType, QuantizedMatrix, resolve_tensor_quant};
use ochreml::nn::safetensors::load_causal_lm_from_safetensors;
use ochreml::nn::tokenizer::BpeTokenizer;
use ochreml::nn::transformer::{
    CausalLM, CausalLMConfig, CausalLMWeights, CompactBlock, CompactWeights,
};
use ochreml::preprocessing::scalers::StandardScaler;
use ochreml::ridge::Ridge;
use ochreml::rl::envs::{CartPole, GridWorld, Pendulum, RustEnv};
use ochreml::rl::offpolicy_ac::{SAC, TD3};
use ochreml::rl::policy_gradient::{A2C, PPO, REINFORCE};
use ochreml::rl::tabular::{ExpectedSARSA, QLearning, SARSA};
use ochreml::rl::value_based::{DQN, DoubleDQN, DuelingDQN};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc::UnboundedSender;

use okure_core::canvas::{CanvasGraph, NodeId, NodeSpec};
use okure_core::error::{OkureError, OkureResult};

use crate::classical_nodes::{
    NativeEstimator, try_execute_extended_node, wrap_hgb_cls, wrap_hgb_reg,
    wrap_logistic_regression, wrap_rf_cls, wrap_rf_reg, wrap_ridge,
};
use crate::extended_nodes::try_execute_v101_node;
use crate::preflight::{
    param_bool, param_f64, param_str, param_str_list, param_u64, param_usize, param_usize_list,
};

/// Lifecycle status of an executing canvas node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Idle,
    Running,
    Done,
    Error,
}

/// Rich structured output preview attached to a node execution event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodePreview {
    TableSnapshot {
        columns: Vec<String>,
        rows: Vec<Vec<String>>,
        total_rows: usize,
    },
    MetricsSummary(BTreeMap<String, f64>),
    ConfusionMatrix {
        labels: Vec<String>,
        matrix: Vec<Vec<usize>>,
        metrics: BTreeMap<String, f64>,
    },
    LossCurve(Vec<(usize, f64)>),
    TextGeneration {
        prompt: String,
        generated: String,
        token_count: usize,
    },
    ModelSummary {
        model_kind: String,
        total_params: u64,
        trainable_params: u64,
        details: BTreeMap<String, String>,
    },
}

/// Streaming execution telemetry emitted for each node transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasExecEvent {
    pub node_id: NodeId,
    pub kind: String,
    pub status: NodeStatus,
    pub progress: f32,
    pub elapsed_ms: u64,
    pub preview: Option<NodePreview>,
    pub message: Option<String>,
}

/// Final summary returned when a [`CanvasGraph`] completes execution.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionSummary {
    pub completed_nodes: usize,
    pub total_elapsed_ms: u64,
    pub node_previews: HashMap<NodeId, NodePreview>,
}

/// Pure-Rust native canvas executor backed directly by `ochreml`.
#[derive(Debug, Clone, Default)]
pub struct NativeCanvasExecutor {
    base_dir: Option<PathBuf>,
}

impl NativeCanvasExecutor {
    /// Creates a new native pure-Rust executor using the current working directory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an executor resolving relative node paths against `base_dir`.
    pub fn with_base_dir(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            base_dir: Some(base_dir.into()),
        }
    }

    /// Executes `graph` synchronously in topological order on `ochreml`.
    pub fn execute(
        &self,
        graph: &CanvasGraph,
        cancel: Arc<AtomicBool>,
        event_tx: UnboundedSender<CanvasExecEvent>,
    ) -> OkureResult<ExecutionSummary> {
        let overall_start = Instant::now();
        let topo = graph.topological_sort()?;

        // Emit initial Idle state for all scheduled nodes.
        for &node_id in &topo {
            if let Some(node) = graph.node(node_id) {
                let _ = event_tx.send(CanvasExecEvent {
                    node_id,
                    kind: node.kind.clone(),
                    status: NodeStatus::Idle,
                    progress: 0.0,
                    elapsed_ms: 0,
                    preview: None,
                    message: None,
                });
            }
        }

        let mut port_store: HashMap<(NodeId, String), RuntimeValue> = HashMap::new();
        let mut node_previews: HashMap<NodeId, NodePreview> = HashMap::new();
        let mut completed_nodes = 0usize;

        for &node_id in &topo {
            if cancel.load(Ordering::Relaxed) {
                return Err(OkureError::Cancelled);
            }

            let node = graph.node(node_id).ok_or_else(|| {
                OkureError::CanvasValidation(format!("Node `{node_id}` not found in graph"))
            })?;
            let node_start = Instant::now();

            let _ = event_tx.send(CanvasExecEvent {
                node_id,
                kind: node.kind.clone(),
                status: NodeStatus::Running,
                progress: 0.05,
                elapsed_ms: 0,
                preview: None,
                message: Some(format!("Executing {}", node.title)),
            });

            let incoming = graph.incoming_edges(node_id);
            let mut inputs: HashMap<String, RuntimeValue> = HashMap::new();
            for edge in incoming {
                if let Some(val) = port_store.get(&(edge.from_node, edge.from_port.clone())) {
                    inputs.insert(edge.to_port.clone(), val.clone());
                }
            }

            match execute_single_node(node, &mut inputs, &cancel, self.base_dir.as_deref()) {
                Ok((outputs, preview)) => {
                    let elapsed_ms = u64::try_from(node_start.elapsed().as_millis()).unwrap_or(0);
                    for (port_id, val) in outputs {
                        port_store.insert((node_id, port_id), val);
                    }
                    if let Some(prev) = preview.clone() {
                        node_previews.insert(node_id, prev);
                    }
                    completed_nodes += 1;
                    let _ = event_tx.send(CanvasExecEvent {
                        node_id,
                        kind: node.kind.clone(),
                        status: NodeStatus::Done,
                        progress: 1.0,
                        elapsed_ms,
                        preview,
                        message: None,
                    });
                }
                Err(err) => {
                    let elapsed_ms = u64::try_from(node_start.elapsed().as_millis()).unwrap_or(0);
                    let _ = event_tx.send(CanvasExecEvent {
                        node_id,
                        kind: node.kind.clone(),
                        status: NodeStatus::Error,
                        progress: 0.0,
                        elapsed_ms,
                        preview: None,
                        message: Some(err.to_string()),
                    });
                    return Err(err);
                }
            }
        }

        Ok(ExecutionSummary {
            completed_nodes,
            total_elapsed_ms: u64::try_from(overall_start.elapsed().as_millis()).unwrap_or(0),
            node_previews,
        })
    }

    /// Executes `graph` on a blocking Tokio worker thread without stalling the async runtime.
    pub async fn execute_async(
        self,
        graph: CanvasGraph,
        cancel: Arc<AtomicBool>,
        event_tx: UnboundedSender<CanvasExecEvent>,
    ) -> OkureResult<ExecutionSummary> {
        tokio::task::spawn_blocking(move || self.execute(&graph, cancel, event_tx))
            .await
            .map_err(|err| {
                OkureError::CanvasValidation(format!("Executor task join failed: {err}"))
            })?
    }
}

#[derive(Clone)]
pub(crate) struct TabularDataset {
    pub(crate) feature_names: Vec<String>,
    pub(crate) target_name: Option<String>,
    pub(crate) x: Matrix,
    pub(crate) y: Option<Vec<f64>>,
    pub(crate) class_labels: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct FittedPreprocessor {
    dit_bytes: Vec<u8>,
}

impl FittedPreprocessor {
    pub(crate) fn from_bytes(dit_bytes: Vec<u8>) -> Self {
        Self { dit_bytes }
    }

    pub(crate) fn to_dit_bytes(&self) -> Vec<u8> {
        self.dit_bytes.clone()
    }
}

#[derive(Clone)]
pub(crate) struct FittedClassicalModel(Arc<dyn NativeEstimator>);

impl FittedClassicalModel {
    pub(crate) fn new(inner: Arc<dyn NativeEstimator>) -> Self {
        Self(inner)
    }

    pub(crate) fn is_classifier(&self) -> bool {
        self.0.is_classifier()
    }

    pub(crate) fn kind_name(&self) -> &'static str {
        self.0.kind_name()
    }

    pub(crate) fn predict(&self, x: &Matrix) -> OkureResult<Vec<f64>> {
        self.0.predict(x)
    }

    pub(crate) fn to_dit_bytes(&self) -> Vec<u8> {
        self.0.to_dit_bytes()
    }
}

#[derive(Clone)]
pub(crate) enum TokenDataPayload {
    Synthetic {
        input_ids: Vec<usize>,
        targets: Vec<usize>,
        batch_size: usize,
        seq_len: usize,
    },
    FileBacked {
        source: String,
        tokenizer_path: String,
        text_field: String,
        seq_len: usize,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
    },
}

#[derive(Clone)]
pub(crate) enum RlEnvRuntime {
    CartPole {
        max_steps: usize,
        num_envs: usize,
        seed: u64,
    },
    Pendulum {
        max_steps: usize,
        num_envs: usize,
        seed: u64,
    },
    GridWorld {
        rows: usize,
        cols: usize,
        max_steps: usize,
        num_envs: usize,
        seed: u64,
    },
}

impl RlEnvRuntime {
    fn obs_dim(&self) -> usize {
        match self {
            Self::CartPole { .. } => 4,
            Self::Pendulum { .. } => 3,
            Self::GridWorld { rows, cols, .. } => rows * cols,
        }
    }

    fn act_dim(&self) -> usize {
        match self {
            Self::CartPole { .. } => 2,
            Self::Pendulum { .. } => 1,
            Self::GridWorld { .. } => 4,
        }
    }

    fn is_discrete(&self) -> bool {
        !matches!(self, Self::Pendulum { .. })
    }

    fn action_bounds(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        match self {
            Self::Pendulum { .. } => Some((vec![-2.0], vec![2.0])),
            _ => None,
        }
    }

    fn kind_name(&self) -> &'static str {
        match self {
            Self::CartPole { .. } => "CartPole",
            Self::Pendulum { .. } => "Pendulum",
            Self::GridWorld { .. } => "GridWorld",
        }
    }
}

#[derive(Clone)]
pub(crate) enum RlAgentRuntime {
    Ppo(Box<PPO>),
    Reinforce(Box<REINFORCE>),
    A2c(Box<A2C>),
    Dqn(Box<DQN>),
    DoubleDqn(Box<DoubleDQN>),
    DuelingDqn(Box<DuelingDQN>),
    Sac(Box<SAC>),
    Td3(Box<TD3>),
    QLearning {
        agent: QLearning,
        n_states: usize,
    },
    Sarsa {
        agent: SARSA,
        n_states: usize,
    },
    ExpectedSarsa {
        agent: ExpectedSARSA,
        n_states: usize,
    },
    Serialized {
        kind: &'static str,
        dit_bytes: Vec<u8>,
    },
}

fn obs_to_state_idx(obs: &[f32], n_states: usize) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in obs.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i % n_states.max(1)
}

impl RlAgentRuntime {
    fn kind_name(&self) -> &'static str {
        match self {
            Self::Ppo(_) => "PPO",
            Self::Reinforce(_) => "REINFORCE",
            Self::A2c(_) => "A2C",
            Self::Dqn(_) => "DQN",
            Self::DoubleDqn(_) => "DoubleDQN",
            Self::DuelingDqn(_) => "DuelingDQN",
            Self::Sac(_) => "SAC",
            Self::Td3(_) => "TD3",
            Self::QLearning { .. } => "QLearning",
            Self::Sarsa { .. } => "SARSA",
            Self::ExpectedSarsa { .. } => "ExpectedSARSA",
            Self::Serialized { kind, .. } => kind,
        }
    }

    fn to_dit_bytes(&self) -> Vec<u8> {
        match self {
            Self::Ppo(a) => a.to_bytes(),
            Self::Reinforce(a) => a.to_bytes(),
            Self::A2c(a) => a.to_bytes(),
            Self::Dqn(a) => a.to_bytes(),
            Self::DoubleDqn(a) => a.to_bytes(),
            Self::DuelingDqn(a) => a.to_bytes(),
            Self::Sac(a) => a.to_bytes(),
            Self::Td3(a) => a.to_bytes(),
            Self::QLearning { agent, .. } => agent.to_bytes(),
            Self::Sarsa { agent, .. } => agent.to_bytes(),
            Self::ExpectedSarsa { agent, .. } => agent.to_bytes(),
            Self::Serialized { dit_bytes, .. } => dit_bytes.clone(),
        }
    }

    fn train_tabular_on_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        total_timesteps: usize,
        seed: u64,
    ) -> OkureResult<Vec<f64>> {
        let mut episode_rewards = Vec::new();
        let mut obs = env.reset(Some(seed));
        let mut ep_reward = 0.0;
        let mut step_count = 0usize;

        while step_count < total_timesteps {
            match self {
                Self::QLearning { agent, n_states } => {
                    let s = obs_to_state_idx(&obs, *n_states);
                    let act = map_ochre(agent.select_action(s, false))?;
                    let (next_obs, reward, terminated, truncated) =
                        map_ochre(env.step_discrete(act))?;
                    let ns = obs_to_state_idx(&next_obs, *n_states);
                    let done = terminated || truncated;
                    map_ochre(agent.update(s, act, reward, ns, done))?;
                    ep_reward += reward;
                    step_count += 1;
                    if done {
                        agent.decay_epsilon();
                        episode_rewards.push(ep_reward);
                        ep_reward = 0.0;
                        obs = env.reset(Some(seed.wrapping_add(step_count as u64)));
                    } else {
                        obs = next_obs;
                    }
                }
                Self::ExpectedSarsa { agent, n_states } => {
                    let s = obs_to_state_idx(&obs, *n_states);
                    let act = map_ochre(agent.select_action(s, false))?;
                    let (next_obs, reward, terminated, truncated) =
                        map_ochre(env.step_discrete(act))?;
                    let ns = obs_to_state_idx(&next_obs, *n_states);
                    let done = terminated || truncated;
                    map_ochre(agent.update(s, act, reward, ns, done))?;
                    ep_reward += reward;
                    step_count += 1;
                    if done {
                        agent.decay_epsilon();
                        episode_rewards.push(ep_reward);
                        ep_reward = 0.0;
                        obs = env.reset(Some(seed.wrapping_add(step_count as u64)));
                    } else {
                        obs = next_obs;
                    }
                }
                Self::Sarsa { agent, n_states } => {
                    let s = obs_to_state_idx(&obs, *n_states);
                    let act = map_ochre(agent.select_action(s, false))?;
                    let (next_obs, reward, terminated, truncated) =
                        map_ochre(env.step_discrete(act))?;
                    let ns = obs_to_state_idx(&next_obs, *n_states);
                    let next_act = map_ochre(agent.select_action(ns, false))?;
                    let done = terminated || truncated;
                    map_ochre(agent.update(s, act, reward, ns, next_act, done))?;
                    ep_reward += reward;
                    step_count += 1;
                    if done {
                        agent.decay_epsilon();
                        episode_rewards.push(ep_reward);
                        ep_reward = 0.0;
                        obs = env.reset(Some(seed.wrapping_add(step_count as u64)));
                    } else {
                        obs = next_obs;
                    }
                }
                _ => break,
            }
        }
        if ep_reward != 0.0 || episode_rewards.is_empty() {
            episode_rewards.push(ep_reward);
        }
        Ok(episode_rewards)
    }

    fn train_on_env(
        &mut self,
        env: &RlEnvRuntime,
        total_timesteps: usize,
    ) -> OkureResult<Vec<f64>> {
        match env {
            RlEnvRuntime::CartPole {
                max_steps,
                num_envs,
                seed,
            } => {
                let mut e = map_ochre(CartPole::new(*max_steps, *num_envs, *seed))?;
                match self {
                    Self::Ppo(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Reinforce(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::A2c(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Dqn(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::DoubleDqn(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::DuelingDqn(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Sac(_) | Self::Td3(_) => Err(OkureError::CanvasValidation(
                        "SAC and TD3 require a continuous environment such as Pendulum".to_string(),
                    )),
                    Self::Serialized { kind, .. } => Err(OkureError::CanvasValidation(format!(
                        "{kind} trains directly inside its own node and connects directly to SaveDit"
                    ))),
                    Self::QLearning { .. } | Self::Sarsa { .. } | Self::ExpectedSarsa { .. } => {
                        Err(OkureError::CanvasValidation(
                            "Tabular RL agents require GridWorld discrete state environment"
                                .to_string(),
                        ))
                    }
                }
            }
            RlEnvRuntime::Pendulum {
                max_steps,
                num_envs,
                seed,
            } => {
                let mut e = map_ochre(Pendulum::new(*max_steps, *num_envs, *seed))?;
                match self {
                    Self::Ppo(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Reinforce(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::A2c(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Sac(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Td3(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    _ => Err(OkureError::CanvasValidation(
                        "Value-based and tabular RL agents require a discrete environment"
                            .to_string(),
                    )),
                }
            }
            RlEnvRuntime::GridWorld {
                rows,
                cols,
                max_steps,
                num_envs,
                seed,
            } => {
                let goal = (rows * cols).saturating_sub(1);
                let mut e = map_ochre(GridWorld::new(
                    *rows,
                    *cols,
                    0,
                    goal,
                    Vec::new(),
                    -0.01,
                    1.0,
                    *max_steps,
                    *num_envs,
                    *seed,
                ))?;
                match self {
                    Self::Ppo(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Reinforce(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::A2c(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::Dqn(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::DoubleDqn(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::DuelingDqn(a) => map_ochre(a.learn_rust_env(&mut e, total_timesteps)),
                    Self::QLearning { .. } | Self::Sarsa { .. } | Self::ExpectedSarsa { .. } => {
                        self.train_tabular_on_env(&mut e, total_timesteps, *seed)
                    }
                    Self::Sac(_) | Self::Td3(_) => Err(OkureError::CanvasValidation(
                        "SAC and TD3 require a continuous environment such as Pendulum".to_string(),
                    )),
                    Self::Serialized { kind, .. } => Err(OkureError::CanvasValidation(format!(
                        "{kind} trains directly inside its own node and connects directly to SaveDit"
                    ))),
                }
            }
        }
    }

    fn eval_on_env(
        &mut self,
        env: &RlEnvRuntime,
        eval_episodes: usize,
        seed: u64,
    ) -> OkureResult<f64> {
        let episodes = eval_episodes.max(1);
        match env {
            RlEnvRuntime::CartPole {
                max_steps,
                num_envs,
                ..
            } => {
                let mut e = map_ochre(CartPole::new(*max_steps, *num_envs, seed))?;
                self.eval_rust_env(&mut e, episodes, *max_steps, seed)
            }
            RlEnvRuntime::Pendulum {
                max_steps,
                num_envs,
                ..
            } => {
                let mut e = map_ochre(Pendulum::new(*max_steps, *num_envs, seed))?;
                self.eval_rust_env(&mut e, episodes, *max_steps, seed)
            }
            RlEnvRuntime::GridWorld {
                rows,
                cols,
                max_steps,
                num_envs,
                ..
            } => {
                let goal = (rows * cols).saturating_sub(1);
                let mut e = map_ochre(GridWorld::new(
                    *rows,
                    *cols,
                    0,
                    goal,
                    Vec::new(),
                    -0.01,
                    1.0,
                    *max_steps,
                    *num_envs,
                    seed,
                ))?;
                self.eval_rust_env(&mut e, episodes, *max_steps, seed)
            }
        }
    }

    fn eval_rust_env<E: RustEnv>(
        &mut self,
        env: &mut E,
        episodes: usize,
        max_steps: usize,
        base_seed: u64,
    ) -> OkureResult<f64> {
        let mut total_return = 0.0;
        for ep in 0..episodes {
            let mut obs = env.reset(Some(base_seed.wrapping_add(ep as u64)));
            let mut ep_reward = 0.0;
            for _ in 0..max_steps {
                let (next_obs, reward, terminated, truncated) = match self {
                    Self::Ppo(a) => {
                        let (act, _, _) = map_ochre(a.select_action_and_value(&obs, true))?;
                        if env.is_discrete() {
                            let idx = act.first().copied().unwrap_or(0.0).max(0.0) as usize;
                            map_ochre(env.step_discrete(idx))?
                        } else {
                            map_ochre(env.step_continuous(&act))?
                        }
                    }
                    Self::Reinforce(a) => {
                        let (act, _) = map_ochre(a.select_action(&obs, true))?;
                        if env.is_discrete() {
                            let idx = act.first().copied().unwrap_or(0.0).max(0.0) as usize;
                            map_ochre(env.step_discrete(idx))?
                        } else {
                            map_ochre(env.step_continuous(&act))?
                        }
                    }
                    Self::A2c(a) => {
                        let (act, _, _) = map_ochre(a.select_action_and_value(&obs, true))?;
                        if env.is_discrete() {
                            let idx = act.first().copied().unwrap_or(0.0).max(0.0) as usize;
                            map_ochre(env.step_discrete(idx))?
                        } else {
                            map_ochre(env.step_continuous(&act))?
                        }
                    }
                    Self::Dqn(a) => {
                        let idx = map_ochre(a.select_action(&obs, true))?;
                        map_ochre(env.step_discrete(idx))?
                    }
                    Self::DoubleDqn(a) => {
                        let idx = map_ochre(a.select_action(&obs, true))?;
                        map_ochre(env.step_discrete(idx))?
                    }
                    Self::DuelingDqn(a) => {
                        let idx = map_ochre(a.select_action(&obs, true))?;
                        map_ochre(env.step_discrete(idx))?
                    }
                    Self::Sac(a) => {
                        let act = map_ochre(a.select_action(&obs, true))?;
                        map_ochre(env.step_continuous(&act))?
                    }
                    Self::Td3(a) => {
                        let act = map_ochre(a.select_action(&obs, true))?;
                        map_ochre(env.step_continuous(&act))?
                    }
                    Self::QLearning { agent, n_states } => {
                        let s = obs_to_state_idx(&obs, *n_states);
                        let idx = map_ochre(agent.select_action(s, true))?;
                        map_ochre(env.step_discrete(idx))?
                    }
                    Self::Sarsa { agent, n_states } => {
                        let s = obs_to_state_idx(&obs, *n_states);
                        let idx = map_ochre(agent.select_action(s, true))?;
                        map_ochre(env.step_discrete(idx))?
                    }
                    Self::ExpectedSarsa { agent, n_states } => {
                        let s = obs_to_state_idx(&obs, *n_states);
                        let idx = map_ochre(agent.select_action(s, true))?;
                        map_ochre(env.step_discrete(idx))?
                    }
                    Self::Serialized { kind, .. } => {
                        return Err(OkureError::CanvasValidation(format!(
                            "{kind} is already trained and does not evaluate on RustEnv"
                        )));
                    }
                };
                ep_reward += reward;
                obs = next_obs;
                if terminated || truncated {
                    break;
                }
            }
            total_return += ep_reward;
        }
        Ok(total_return / (episodes as f64))
    }
}

#[derive(Clone)]
pub(crate) enum RuntimeValue {
    Dataset(TabularDataset),
    Preprocessor(FittedPreprocessor),
    ClassicalModel(FittedClassicalModel),
    LlmModel(Box<CausalLM>),
    Tokens(TokenDataPayload),
    LoRAAdapter(LoRAAdapterState),
    RlEnv(RlEnvRuntime),
    RlAgent(RlAgentRuntime),
    Metrics,
}

pub(crate) fn map_ochre<T>(res: Result<T, OchreError>) -> OkureResult<T> {
    res.map_err(|err| OkureError::CanvasValidation(format!("ochreml error: {err}")))
}

pub(crate) fn resolve_node_path(raw: &str, base_dir: Option<&Path>) -> PathBuf {
    let p = Path::new(raw.trim());
    if p.is_absolute() {
        p.to_path_buf()
    } else if let Some(base) = base_dir {
        base.join(p)
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(p))
            .unwrap_or_else(|_| p.to_path_buf())
    }
}

fn execute_single_node(
    node: &NodeSpec,
    inputs: &mut HashMap<String, RuntimeValue>,
    cancel: &Arc<AtomicBool>,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    if cancel.load(Ordering::Relaxed) {
        return Err(OkureError::Cancelled);
    }

    match node.kind.as_str() {
        "CsvParquetLoader" => exec_csv_parquet_loader(node, base_dir),
        "ColumnSelect" => exec_column_select(node, inputs),
        "TrainTestSplit" => exec_train_test_split(node, inputs),
        "StandardScaler" => exec_standard_scaler(node, inputs),
        "PCA" => exec_pca(node, inputs),
        "Ridge" => exec_ridge(node, inputs),
        "LogisticRegression" => exec_logistic_regression(node, inputs),
        "RandomForest" => exec_random_forest(node, inputs),
        "HistGradientBoosting" => exec_hist_gb(node, inputs),
        "MetricsEval" => exec_metrics_eval(node, inputs),
        "SaveDit" => exec_save_dit(node, inputs, base_dir),
        "PretrainedModelLoader" => exec_pretrained_model_loader(node, base_dir),
        "QuantizeNode" => exec_quantize_node(node, inputs),
        "TokenDatasetNode" => exec_token_dataset_node(node, base_dir),
        "AttachLoRANode" => exec_attach_lora_node(node, inputs),
        "TrainLoRANode" => exec_train_lora_node(node, inputs, cancel),
        "SaveAdapterNode" => exec_save_adapter_node(node, inputs, base_dir),
        "PromptEvalNode" => exec_prompt_eval_node(node, inputs),
        "RlEnvNode" => exec_rl_env_node(node),
        "RlAgentNode" => exec_rl_agent_node(node, inputs),
        "RlTabularAgentNode" => exec_rl_tabular_agent_node(node, inputs),
        "RlTrainEvalNode" => exec_rl_train_eval_node(node, inputs),
        other => {
            if let Some(res) = try_execute_extended_node(node, inputs)? {
                Ok(res)
            } else if let Some(res) = try_execute_v101_node(node, inputs, base_dir)? {
                Ok(res)
            } else {
                Err(OkureError::CanvasValidation(format!(
                    "Unsupported canvas node kind `{other}`"
                )))
            }
        }
    }
}

// =============================================================================
// Classical ML Nodes
// =============================================================================

fn exec_csv_parquet_loader(
    node: &NodeSpec,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let path_str = param_str(node, "path", "synthetic");
    let format = param_str(node, "format", "auto").to_ascii_lowercase();
    let target_col = param_str(node, "target_column", "target");

    let dataset = if path_str.is_empty() || path_str.eq_ignore_ascii_case("synthetic") {
        build_synthetic_tabular(node)?
    } else {
        let path = resolve_node_path(path_str, base_dir);
        if !path.exists() {
            return Err(OkureError::CanvasValidation(format!(
                "Dataset file not found: {}",
                path.display()
            )));
        }
        let is_parquet = format == "parquet"
            || (format == "auto"
                && path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("parquet")));
        if is_parquet {
            load_parquet_dataset(&path, target_col)?
        } else {
            let has_header = param_bool(node, "has_header", true);
            let delim = param_str(node, "delimiter", ",")
                .as_bytes()
                .first()
                .copied()
                .unwrap_or(b',');
            load_csv_dataset(&path, has_header, delim, target_col)?
        }
    };

    let preview = dataset_preview(&dataset, 8);
    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(dataset));
    Ok((outputs, Some(preview)))
}

fn build_synthetic_tabular(node: &NodeSpec) -> OkureResult<TabularDataset> {
    let rows = param_usize(node, "synthetic_rows", 120).max(8);
    let cols = param_usize(node, "synthetic_features", 4).max(1);
    let task = param_str(node, "synthetic_task", "regression").to_ascii_lowercase();
    let target_name = param_str(node, "target_column", "target").to_string();

    let feature_names: Vec<String> = (0..cols).map(|c| format!("f{c}")).collect();
    let mut x_data = Vec::with_capacity(rows * cols);
    let mut y_data = Vec::with_capacity(rows);

    for r in 0..rows {
        let mut linear = 0.0;
        for c in 0..cols {
            let angle = ((r * 7 + c * 13 + 1) as f64) * 0.17;
            let val = angle.sin() * 2.0 + ((r % 11) as f64 - 5.0) * 0.15;
            x_data.push(val);
            linear += val * ((c + 1) as f64 * 0.75);
        }
        if task == "classification" {
            y_data.push(if linear >= 0.0 { 1.0 } else { 0.0 });
        } else {
            y_data.push(linear + 0.5);
        }
    }

    let x = map_ochre(Matrix::from_vec(rows, cols, x_data))?;
    let class_labels = if task == "classification" {
        vec!["0".to_string(), "1".to_string()]
    } else {
        Vec::new()
    };

    Ok(TabularDataset {
        feature_names,
        target_name: Some(target_name),
        x,
        y: Some(y_data),
        class_labels,
    })
}

fn load_csv_dataset(
    path: &Path,
    has_header: bool,
    delimiter: u8,
    target_column: &str,
) -> OkureResult<TabularDataset> {
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(has_header)
        .delimiter(delimiter)
        .from_path(path)
        .map_err(|err| {
            OkureError::Table(format!("Failed to open CSV `{}`: {err}", path.display()))
        })?;

    let raw_headers: Vec<String> = if has_header {
        reader
            .headers()
            .map_err(|err| OkureError::Table(format!("Failed reading CSV headers: {err}")))?
            .iter()
            .map(ToString::to_string)
            .collect()
    } else {
        Vec::new()
    };

    let mut raw_rows: Vec<Vec<String>> = Vec::new();
    for rec in reader.records() {
        let rec = rec.map_err(|err| OkureError::Table(format!("CSV row parse error: {err}")))?;
        raw_rows.push(rec.iter().map(ToString::to_string).collect());
    }

    if raw_rows.is_empty() {
        return Err(OkureError::Table(format!(
            "CSV file `{}` contains zero data rows",
            path.display()
        )));
    }

    let total_cols = raw_rows[0].len();
    let headers: Vec<String> = if raw_headers.len() == total_cols {
        raw_headers
    } else {
        (0..total_cols).map(|i| format!("col_{i}")).collect()
    };

    let target_idx = if target_column.is_empty() {
        None
    } else {
        headers.iter().position(|h| h == target_column)
    };

    let mut feature_indices = Vec::new();
    let mut feature_names = Vec::new();
    for (idx, name) in headers.iter().enumerate() {
        if Some(idx) == target_idx {
            continue;
        }
        // Keep numeric feature columns.
        let is_numeric = raw_rows.iter().take(16).all(|row| {
            row.get(idx)
                .and_then(|s| s.trim().parse::<f64>().ok())
                .is_some()
        });
        if is_numeric {
            feature_indices.push(idx);
            feature_names.push(name.clone());
        }
    }

    if feature_indices.is_empty() {
        return Err(OkureError::Table(format!(
            "No numeric feature columns found in CSV `{}`",
            path.display()
        )));
    }

    let n_rows = raw_rows.len();
    let n_feats = feature_indices.len();
    let mut x_data = Vec::with_capacity(n_rows * n_feats);
    for (row_i, row) in raw_rows.iter().enumerate() {
        for &col_i in &feature_indices {
            let cell = row.get(col_i).map_or("", String::as_str).trim();
            let val = cell.parse::<f64>().map_err(|_| {
                OkureError::Table(format!(
                    "Non-numeric feature value `{cell}` at row {row_i}, col {col_i}"
                ))
            })?;
            x_data.push(val);
        }
    }

    let (y, target_name, class_labels) = if let Some(t_idx) = target_idx {
        let mut parsed_numeric = Vec::with_capacity(n_rows);
        let mut all_numeric = true;
        for row in &raw_rows {
            let cell = row.get(t_idx).map_or("", String::as_str).trim();
            if let Ok(v) = cell.parse::<f64>() {
                parsed_numeric.push(v);
            } else {
                all_numeric = false;
                break;
            }
        }
        if all_numeric {
            (
                Some(parsed_numeric),
                Some(headers[t_idx].clone()),
                Vec::new(),
            )
        } else {
            // Map categorical target strings deterministically to sorted indices.
            let mut label_set: Vec<String> = raw_rows
                .iter()
                .map(|r| r.get(t_idx).map_or("", String::as_str).trim().to_string())
                .collect();
            label_set.sort();
            label_set.dedup();
            let mut encoded = Vec::with_capacity(n_rows);
            for row in &raw_rows {
                let cell = row.get(t_idx).map_or("", String::as_str).trim();
                let pos = label_set.iter().position(|l| l == cell).unwrap_or(0);
                encoded.push(pos as f64);
            }
            (Some(encoded), Some(headers[t_idx].clone()), label_set)
        }
    } else {
        (None, None, Vec::new())
    };

    let x = map_ochre(Matrix::from_vec(n_rows, n_feats, x_data))?;
    Ok(TabularDataset {
        feature_names,
        target_name,
        x,
        y,
        class_labels,
    })
}

fn load_parquet_dataset(path: &Path, target_column: &str) -> OkureResult<TabularDataset> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|err| {
        OkureError::Table(format!(
            "Failed to open Parquet `{}`: {err}",
            path.display()
        ))
    })?;
    let schema = builder.schema().clone();
    let reader = builder
        .build()
        .map_err(|err| OkureError::Table(format!("Failed building Parquet reader: {err}")))?;

    let mut col_names: Vec<String> = Vec::new();
    let mut numeric_col_indices: Vec<usize> = Vec::new();
    for (idx, field) in schema.fields().iter().enumerate() {
        if is_numeric_arrow_type(field.data_type()) {
            col_names.push(field.name().clone());
            numeric_col_indices.push(idx);
        }
    }

    if numeric_col_indices.is_empty() {
        return Err(OkureError::Table(format!(
            "No numeric columns found in Parquet `{}`",
            path.display()
        )));
    }

    let mut cols_data: Vec<Vec<f64>> = vec![Vec::new(); numeric_col_indices.len()];
    for batch in reader {
        let batch = batch
            .map_err(|err| OkureError::Table(format!("Failed reading Parquet batch: {err}")))?;
        for (slot, &col_idx) in numeric_col_indices.iter().enumerate() {
            let arr = batch.column(col_idx);
            append_arrow_numeric(arr.as_ref(), &mut cols_data[slot])?;
        }
    }

    let n_rows = cols_data.first().map_or(0, Vec::len);
    if n_rows == 0 {
        return Err(OkureError::Table(format!(
            "Parquet file `{}` has zero rows",
            path.display()
        )));
    }

    let target_slot = if target_column.is_empty() {
        None
    } else {
        col_names.iter().position(|n| n == target_column)
    };

    let mut feature_names = Vec::new();
    let mut feature_slots = Vec::new();
    for (slot, name) in col_names.iter().enumerate() {
        if Some(slot) != target_slot {
            feature_names.push(name.clone());
            feature_slots.push(slot);
        }
    }

    let n_feats = feature_slots.len();
    if n_feats == 0 {
        return Err(OkureError::Table(
            "Parquet dataset has no feature columns after separating target".to_string(),
        ));
    }

    let mut x_data = Vec::with_capacity(n_rows * n_feats);
    for r in 0..n_rows {
        for &slot in &feature_slots {
            if let Some(col) = cols_data.get(slot)
                && let Some(&v) = col.get(r)
            {
                x_data.push(v);
            }
        }
    }

    let (y, target_name) = match target_slot {
        Some(slot) => (Some(cols_data[slot].clone()), Some(col_names[slot].clone())),
        None => (None, None),
    };

    let x = map_ochre(Matrix::from_vec(n_rows, n_feats, x_data))?;
    Ok(TabularDataset {
        feature_names,
        target_name,
        x,
        y,
        class_labels: Vec::new(),
    })
}

fn is_numeric_arrow_type(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Float64
            | DataType::Float32
            | DataType::Int64
            | DataType::Int32
            | DataType::Int16
            | DataType::Int8
            | DataType::UInt64
            | DataType::UInt32
            | DataType::UInt16
            | DataType::UInt8
    )
}

fn append_arrow_numeric(arr: &dyn arrow_array::Array, out: &mut Vec<f64>) -> OkureResult<()> {
    match arr.data_type() {
        DataType::Float64 => {
            let a = arr.as_primitive::<Float64Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) { 0.0 } else { a.value(i) });
            }
        }
        DataType::Float32 => {
            let a = arr.as_primitive::<Float32Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        DataType::Int64 => {
            let a = arr.as_primitive::<Int64Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) { 0.0 } else { a.value(i) as f64 });
            }
        }
        DataType::Int32 => {
            let a = arr.as_primitive::<Int32Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        DataType::Int16 => {
            let a = arr.as_primitive::<Int16Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        DataType::Int8 => {
            let a = arr.as_primitive::<Int8Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        DataType::UInt64 => {
            let a = arr.as_primitive::<UInt64Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) { 0.0 } else { a.value(i) as f64 });
            }
        }
        DataType::UInt32 => {
            let a = arr.as_primitive::<UInt32Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        DataType::UInt16 => {
            let a = arr.as_primitive::<UInt16Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        DataType::UInt8 => {
            let a = arr.as_primitive::<UInt8Type>();
            for i in 0..a.len() {
                out.push(if a.is_null(i) {
                    0.0
                } else {
                    f64::from(a.value(i))
                });
            }
        }
        other => {
            return Err(OkureError::Table(format!(
                "Unsupported Arrow numeric column type: {other:?}"
            )));
        }
    }
    Ok(())
}

pub(crate) fn take_dataset_input(
    inputs: &HashMap<String, RuntimeValue>,
    port: &str,
    node_title: &str,
) -> OkureResult<TabularDataset> {
    match inputs.get(port) {
        Some(RuntimeValue::Dataset(ds)) => Ok(ds.clone()),
        _ => Err(OkureError::CanvasValidation(format!(
            "Node `{node_title}` expected Dataset on input port `{port}`"
        ))),
    }
}

pub(crate) fn dataset_preview(ds: &TabularDataset, max_rows: usize) -> NodePreview {
    let mut columns = ds.feature_names.clone();
    if let Some(ref t) = ds.target_name {
        columns.push(t.clone());
    }
    let show = ds.x.rows.min(max_rows);
    let mut rows = Vec::with_capacity(show);
    for r in 0..show {
        let mut row = Vec::with_capacity(columns.len());
        for c in 0..ds.x.cols {
            row.push(format!("{:.4}", ds.x.get(r, c)));
        }
        if let Some(ref y) = ds.y {
            row.push(format!("{:.4}", y[r]));
        }
        rows.push(row);
    }
    NodePreview::TableSnapshot {
        columns,
        rows,
        total_rows: ds.x.rows,
    }
}

fn exec_column_select(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let requested = param_str_list(node, "feature_columns");
    let dropped = param_str_list(node, "drop_columns");
    let target_override = param_str(node, "target_column", "");

    // Allow selecting a column from features to become the new target if needed.
    let (mut selected_indices, mut selected_names) = if requested.is_empty() {
        let mut idxs = Vec::new();
        let mut names = Vec::new();
        for (i, name) in ds.feature_names.iter().enumerate() {
            if !dropped.iter().any(|d| d == name) {
                idxs.push(i);
                names.push(name.clone());
            }
        }
        (idxs, names)
    } else {
        let mut idxs = Vec::new();
        let mut names = Vec::new();
        for req in &requested {
            let pos = ds
                .feature_names
                .iter()
                .position(|n| n == req)
                .ok_or_else(|| {
                    OkureError::CanvasValidation(format!(
                        "ColumnSelect could not find feature column `{req}`"
                    ))
                })?;
            idxs.push(pos);
            names.push(req.clone());
        }
        (idxs, names)
    };

    let mut y = ds.y.clone();
    let mut target_name = ds.target_name.clone();
    if !target_override.is_empty()
        && target_name.as_deref() != Some(target_override)
        && let Some(pos) = ds.feature_names.iter().position(|n| n == target_override)
    {
        let mut new_y = Vec::with_capacity(ds.x.rows);
        for r in 0..ds.x.rows {
            new_y.push(ds.x.get(r, pos));
        }
        y = Some(new_y);
        target_name = Some(target_override.to_string());
        if let Some(rm) = selected_indices.iter().position(|&idx| idx == pos) {
            selected_indices.remove(rm);
            selected_names.remove(rm);
        }
    }

    if selected_indices.is_empty() {
        return Err(OkureError::CanvasValidation(
            "ColumnSelect left zero feature columns".to_string(),
        ));
    }

    let mut data = Vec::with_capacity(ds.x.rows * selected_indices.len());
    for r in 0..ds.x.rows {
        for &c in &selected_indices {
            data.push(ds.x.get(r, c));
        }
    }
    let out_x = map_ochre(Matrix::from_vec(ds.x.rows, selected_indices.len(), data))?;
    let out_ds = TabularDataset {
        feature_names: selected_names,
        target_name,
        x: out_x,
        y,
        class_labels: ds.class_labels,
    };

    let preview = dataset_preview(&out_ds, 8);
    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_ds));
    Ok((outputs, Some(preview)))
}

pub(crate) fn slice_dataset(ds: &TabularDataset, indices: &[usize]) -> OkureResult<TabularDataset> {
    let cols = ds.x.cols;
    let mut data = Vec::with_capacity(indices.len() * cols);
    for &row_idx in indices {
        let start = row_idx * cols;
        data.extend_from_slice(&ds.x.data[start..start + cols]);
    }
    let x = map_ochre(Matrix::from_vec(indices.len(), cols, data))?;
    let y =
        ds.y.as_ref()
            .map(|yv| indices.iter().map(|&idx| yv[idx]).collect());
    Ok(TabularDataset {
        feature_names: ds.feature_names.clone(),
        target_name: ds.target_name.clone(),
        x,
        y,
        class_labels: ds.class_labels.clone(),
    })
}

fn exec_train_test_split(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let n = ds.x.rows;
    if n < 2 {
        return Err(OkureError::CanvasValidation(
            "TrainTestSplit requires at least 2 rows".to_string(),
        ));
    }

    let test_size = param_f64(node, "test_size", 0.2).clamp(0.05, 0.95);
    let shuffle = param_bool(node, "shuffle", true);
    let random_state = Some(param_u64(node, "random_state", 42));
    let stratify_flag = param_bool(node, "stratify", false);

    let n_test = ((n as f64) * test_size).round().max(1.0) as usize;
    let n_test = n_test.min(n - 1);
    let n_train = n - n_test;

    let stratify_labels: Option<Vec<i64>> = if stratify_flag {
        ds.y.as_ref()
            .map(|yv| yv.iter().map(|&v| v.round() as i64).collect())
    } else {
        None
    };

    let (train_idx, test_idx) = map_ochre(compute_train_test_split_indices(
        n,
        n_test,
        n_train,
        shuffle,
        random_state,
        stratify_labels.as_deref(),
    ))?;

    let train_ds = slice_dataset(&ds, &train_idx)?;
    let test_ds = slice_dataset(&ds, &test_idx)?;

    let mut summary = BTreeMap::new();
    summary.insert("total_rows".to_string(), n as f64);
    summary.insert("train_rows".to_string(), train_ds.x.rows as f64);
    summary.insert("test_rows".to_string(), test_ds.x.rows as f64);

    let mut outputs = HashMap::new();
    outputs.insert("train".to_string(), RuntimeValue::Dataset(train_ds));
    outputs.insert("test".to_string(), RuntimeValue::Dataset(test_ds));
    Ok((outputs, Some(NodePreview::MetricsSummary(summary))))
}

fn exec_standard_scaler(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let train_ds = take_dataset_input(inputs, "data", &node.title)?;
    let with_mean = param_bool(node, "with_mean", true);
    let with_std = param_bool(node, "with_std", true);
    let device = Some(param_str(node, "device", "cpu").to_string());

    let mut scaler = map_ochre(StandardScaler::new(with_mean, with_std, device))?;
    map_ochre(scaler.fit(&train_ds.x, None))?;
    let scaled_train_x = map_ochre(scaler.transform(&train_ds.x))?;

    let out_train = TabularDataset {
        feature_names: train_ds.feature_names.clone(),
        target_name: train_ds.target_name.clone(),
        x: scaled_train_x,
        y: train_ds.y.clone(),
        class_labels: train_ds.class_labels.clone(),
    };
    let preview = dataset_preview(&out_train, 6);

    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_train));

    if let Some(RuntimeValue::Dataset(test_ds)) = inputs.get("test") {
        let scaled_test_x = map_ochre(scaler.transform(&test_ds.x))?;
        outputs.insert(
            "test".to_string(),
            RuntimeValue::Dataset(TabularDataset {
                feature_names: test_ds.feature_names.clone(),
                target_name: test_ds.target_name.clone(),
                x: scaled_test_x,
                y: test_ds.y.clone(),
                class_labels: test_ds.class_labels.clone(),
            }),
        );
    }

    outputs.insert(
        "preprocessor".to_string(),
        RuntimeValue::Preprocessor(FittedPreprocessor::from_bytes(scaler.to_bytes())),
    );
    Ok((outputs, Some(preview)))
}

fn exec_pca(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let train_ds = take_dataset_input(inputs, "data", &node.title)?;
    let max_k = train_ds.x.rows.min(train_ds.x.cols).max(1);
    let k = param_usize(node, "n_components", 2).clamp(1, max_k);
    let whiten = param_bool(node, "whiten", false);
    let device = Some(param_str(node, "device", "cpu").to_string());

    let mut pca = map_ochre(PCA::new(Some(k), None, whiten, device))?;
    map_ochre(pca.fit(&train_ds.x))?;
    let proj_train = map_ochre(pca.transform(&train_ds.x))?;
    let pc_names: Vec<String> = (0..proj_train.cols)
        .map(|i| format!("PC{}", i + 1))
        .collect();

    let out_train = TabularDataset {
        feature_names: pc_names.clone(),
        target_name: train_ds.target_name.clone(),
        x: proj_train,
        y: train_ds.y.clone(),
        class_labels: train_ds.class_labels.clone(),
    };
    let preview = dataset_preview(&out_train, 6);

    let mut outputs = HashMap::new();
    outputs.insert("data".to_string(), RuntimeValue::Dataset(out_train));

    if let Some(RuntimeValue::Dataset(test_ds)) = inputs.get("test") {
        let proj_test = map_ochre(pca.transform(&test_ds.x))?;
        outputs.insert(
            "test".to_string(),
            RuntimeValue::Dataset(TabularDataset {
                feature_names: pc_names,
                target_name: test_ds.target_name.clone(),
                x: proj_test,
                y: test_ds.y.clone(),
                class_labels: test_ds.class_labels.clone(),
            }),
        );
    }

    outputs.insert(
        "preprocessor".to_string(),
        RuntimeValue::Preprocessor(FittedPreprocessor::from_bytes(pca.to_bytes())),
    );
    Ok((outputs, Some(preview)))
}

pub(crate) fn require_y<'a>(ds: &'a TabularDataset, node_title: &str) -> OkureResult<&'a [f64]> {
    ds.y.as_deref().ok_or_else(|| {
        OkureError::CanvasValidation(format!(
            "Node `{node_title}` requires a target column `y` on the input Dataset"
        ))
    })
}

fn exec_ridge(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(&ds, &node.title)?;
    let alpha = param_f64(node, "alpha", 1.0);
    let fit_intercept = param_bool(node, "fit_intercept", true);
    let device = Some(param_str(node, "device", "cpu").to_string());

    let mut model = map_ochre(Ridge::new(alpha, fit_intercept, device))?;
    map_ochre(model.fit(&ds.x, y))?;

    let params = (ds.x.cols + usize::from(fit_intercept)) as u64;
    let mut details = BTreeMap::new();
    details.insert("alpha".to_string(), format!("{alpha}"));
    details.insert("features".to_string(), ds.x.cols.to_string());
    details.insert("train_rows".to_string(), ds.x.rows.to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: "Ridge".to_string(),
        total_params: params,
        trainable_params: params,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert(
        "model".to_string(),
        RuntimeValue::ClassicalModel(wrap_ridge(model)),
    );
    Ok((outputs, Some(preview)))
}

fn exec_logistic_regression(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(&ds, &node.title)?;
    let c = param_f64(node, "c", 1.0);
    let fit_intercept = param_bool(node, "fit_intercept", true);
    let max_iter = param_usize(node, "max_iter", 200);
    let tol = param_f64(node, "tol", 1e-4);
    let device = Some(param_str(node, "device", "cpu").to_string());

    let mut model = map_ochre(LogisticRegression::new(
        c,
        fit_intercept,
        max_iter,
        tol,
        None,
        None,
        device,
    ))?;
    map_ochre(model.fit_weighted(&ds.x, y, None))?;

    let params = (ds.x.cols + usize::from(fit_intercept)) as u64;
    let mut details = BTreeMap::new();
    details.insert("C".to_string(), format!("{c}"));
    details.insert("features".to_string(), ds.x.cols.to_string());
    details.insert("train_rows".to_string(), ds.x.rows.to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: "LogisticRegression".to_string(),
        total_params: params,
        trainable_params: params,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert(
        "model".to_string(),
        RuntimeValue::ClassicalModel(wrap_logistic_regression(model)),
    );
    Ok((outputs, Some(preview)))
}

fn exec_random_forest(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(&ds, &node.title)?;
    let task = param_str(node, "task", "classification").to_ascii_lowercase();
    let n_estimators = param_usize(node, "n_estimators", 32).max(1);
    let max_depth = Some(param_usize(node, "max_depth", 8).max(1));
    let min_samples_split = Some(param_usize(node, "min_samples_split", 2).max(2));
    let min_samples_leaf = Some(param_usize(node, "min_samples_leaf", 1).max(1));
    let random_state = Some(param_u64(node, "random_state", 42));
    let device = Some(param_str(node, "device", "cpu").to_string());

    let fitted = if task == "regression" {
        let mut rf = map_ochre(RandomForestRegressor::new(
            Some(n_estimators),
            None,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            None,
            Some(true),
            random_state,
            device,
        ))?;
        map_ochre(rf.fit(&ds.x, y, None))?;
        wrap_rf_reg(rf)
    } else {
        let mut rf = map_ochre(RandomForestClassifier::new(
            Some(n_estimators),
            None,
            max_depth,
            min_samples_split,
            min_samples_leaf,
            None,
            Some(true),
            random_state,
            device,
        ))?;
        map_ochre(rf.fit(&ds.x, y, None))?;
        wrap_rf_cls(rf)
    };

    let mut details = BTreeMap::new();
    details.insert("task".to_string(), task);
    details.insert("n_estimators".to_string(), n_estimators.to_string());
    details.insert("features".to_string(), ds.x.cols.to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: fitted.kind_name().to_string(),
        total_params: (n_estimators as u64) * 32,
        trainable_params: (n_estimators as u64) * 32,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("model".to_string(), RuntimeValue::ClassicalModel(fitted));
    Ok((outputs, Some(preview)))
}

fn exec_hist_gb(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let y = require_y(&ds, &node.title)?;
    let task = param_str(node, "task", "classification").to_ascii_lowercase();
    let learning_rate = Some(param_f64(node, "learning_rate", 0.1));
    let max_iter = param_usize(node, "max_iter", 50).max(1);
    let max_leaf_nodes = param_usize(node, "max_leaf_nodes", 31).max(2);
    let max_depth = Some(param_usize(node, "max_depth", 6).max(1));
    let min_samples_leaf = Some(param_usize(node, "min_samples_leaf", 5).max(1));
    let l2_regularization = Some(param_f64(node, "l2_regularization", 0.0));
    let random_state = Some(param_u64(node, "random_state", 42));
    let device = Some(param_str(node, "device", "cpu").to_string());

    let fitted = if task == "regression" {
        let mut hgb = map_ochre(HistGradientBoostingRegressor::new(
            None,
            learning_rate,
            Some(max_iter),
            Some(max_leaf_nodes),
            max_depth,
            min_samples_leaf,
            l2_regularization,
            Some(255),
            random_state,
            device,
        ))?;
        map_ochre(hgb.fit(&ds.x, y, None))?;
        wrap_hgb_reg(hgb)
    } else {
        let mut hgb = map_ochre(HistGradientBoostingClassifier::new(
            learning_rate,
            Some(max_iter),
            Some(max_leaf_nodes),
            max_depth,
            min_samples_leaf,
            l2_regularization,
            Some(255),
            random_state,
            device,
        ))?;
        map_ochre(hgb.fit(&ds.x, y, None))?;
        wrap_hgb_cls(hgb)
    };

    let mut details = BTreeMap::new();
    details.insert("task".to_string(), task);
    details.insert("max_iter".to_string(), max_iter.to_string());
    details.insert("features".to_string(), ds.x.cols.to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: fitted.kind_name().to_string(),
        total_params: (max_iter * max_leaf_nodes) as u64,
        trainable_params: (max_iter * max_leaf_nodes) as u64,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("model".to_string(), RuntimeValue::ClassicalModel(fitted));
    Ok((outputs, Some(preview)))
}

fn exec_metrics_eval(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let model = match inputs.get("model") {
        Some(RuntimeValue::ClassicalModel(m)) => m,
        _ => {
            return Err(OkureError::CanvasValidation(
                "MetricsEval requires a Classical ML Model on input port `model`".to_string(),
            ));
        }
    };
    let ds = take_dataset_input(inputs, "data", &node.title)?;
    let y_true = require_y(&ds, &node.title)?;
    let y_pred = model.predict(&ds.x)?;

    let task_param = param_str(node, "task", "auto").to_ascii_lowercase();
    let is_classification = match task_param.as_str() {
        "classification" => true,
        "regression" => false,
        _ => model.is_classifier(),
    };

    let mut metrics = BTreeMap::new();
    let preview = if is_classification {
        let mut uniq: Vec<i64> = y_true
            .iter()
            .chain(y_pred.iter())
            .map(|&v| v.round() as i64)
            .collect();
        uniq.sort_unstable();
        uniq.dedup();
        let n_labels = uniq.len().max(1);

        let encode = |slice: &[f64]| -> Vec<i64> {
            slice
                .iter()
                .map(|&v| {
                    let key = v.round() as i64;
                    uniq.iter().position(|&u| u == key).unwrap_or(0) as i64
                })
                .collect()
        };
        let yt = encode(y_true);
        let yp = encode(&y_pred);

        let acc = map_ochre(accuracy_score_core(&yt, &yp, true, None))?;
        let prf = map_ochre(prf_core(
            &yt,
            &yp,
            n_labels,
            1.0,
            0,
            Some("macro"),
            None,
            0.0,
        ))?;
        let cm_flat = map_ochre(confusion_matrix_core(&yt, &yp, n_labels, None, None))?;

        metrics.insert("accuracy".to_string(), acc);
        metrics.insert(
            "precision_macro".to_string(),
            prf.precision.first().copied().unwrap_or(0.0),
        );
        metrics.insert(
            "recall_macro".to_string(),
            prf.recall.first().copied().unwrap_or(0.0),
        );
        metrics.insert(
            "f1_macro".to_string(),
            prf.fscore.first().copied().unwrap_or(0.0),
        );

        let mut matrix = vec![vec![0usize; n_labels]; n_labels];
        for (r, row) in matrix.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = cm_flat[r * n_labels + c].round().max(0.0) as usize;
            }
        }
        let labels: Vec<String> = if ds.class_labels.len() == n_labels {
            ds.class_labels.clone()
        } else {
            uniq.iter().map(ToString::to_string).collect()
        };

        NodePreview::ConfusionMatrix {
            labels,
            matrix,
            metrics: metrics.clone(),
        }
    } else {
        let yt_mat = map_ochre(Matrix::from_vec(y_true.len(), 1, y_true.to_vec()))?;
        let yp_mat = map_ochre(Matrix::from_vec(y_pred.len(), 1, y_pred))?;
        let mse = map_ochre(mean_squared_error_core(
            &yt_mat,
            &yp_mat,
            None,
            "uniform_average",
        ))?;
        let rmse = map_ochre(root_mean_squared_error_core(
            &yt_mat,
            &yp_mat,
            None,
            "uniform_average",
        ))?;
        let mae = map_ochre(mean_absolute_error_core(
            &yt_mat,
            &yp_mat,
            None,
            "uniform_average",
        ))?;
        let r2 = map_ochre(r2_score_core(&yt_mat, &yp_mat, None, "uniform_average"))?;

        metrics.insert("mse".to_string(), mse.first().copied().unwrap_or(0.0));
        metrics.insert("rmse".to_string(), rmse.first().copied().unwrap_or(0.0));
        metrics.insert("mae".to_string(), mae.first().copied().unwrap_or(0.0));
        metrics.insert("r2".to_string(), r2.first().copied().unwrap_or(0.0));
        NodePreview::MetricsSummary(metrics.clone())
    };

    let mut outputs = HashMap::new();
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(preview)))
}

fn exec_save_dit(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let out_path_str = param_str(node, "output_path", "artifacts/model.dit");
    let out_path = resolve_node_path(out_path_str, base_dir);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let (bytes, artifact_kind) = if let Some(RuntimeValue::ClassicalModel(m)) = inputs.get("model")
    {
        (m.to_dit_bytes(), m.kind_name().to_string())
    } else if let Some(RuntimeValue::LlmModel(lm)) = inputs.get("model") {
        (lm.to_dit_bytes(), "CausalLM".to_string())
    } else if let Some(RuntimeValue::Preprocessor(p)) = inputs.get("preprocessor") {
        (p.to_dit_bytes(), "Preprocessor".to_string())
    } else if let Some(RuntimeValue::RlAgent(a)) = inputs.get("agent") {
        (a.to_dit_bytes(), a.kind_name().to_string())
    } else {
        return Err(OkureError::CanvasValidation(
            "SaveDit requires at least one connected model, preprocessor, or agent input"
                .to_string(),
        ));
    };

    fs::write(&out_path, &bytes)?;

    let mut details = BTreeMap::new();
    details.insert("path".to_string(), out_path.display().to_string());
    details.insert("bytes_written".to_string(), bytes.len().to_string());
    details.insert("magic".to_string(), "DIT\\x01".to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: format!("SavedDit({artifact_kind})"),
        total_params: 0,
        trainable_params: 0,
        details,
    };

    Ok((HashMap::new(), Some(preview)))
}

// =============================================================================
// LLM & QLoRA Nodes
// =============================================================================

fn exec_pretrained_model_loader(
    node: &NodeSpec,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let source = param_str(node, "source", "synthetic");
    let format = param_str(node, "format", "auto").to_ascii_lowercase();
    let device_str = param_str(node, "device", "cpu");
    let device = map_ochre(parse_device(Some(device_str)))?;
    let max_seq_len = param_usize(node, "max_seq_len", 64).max(8);

    let resolved_source_str;
    let model =
        if source.is_empty() || source.eq_ignore_ascii_case("synthetic") || format == "synthetic" {
            let vocab_size = param_usize(node, "vocab_size", 256).max(16);
            let d_model = param_usize(node, "d_model", 64).max(16);
            let num_layers = param_usize(node, "num_layers", 2).max(1);
            let num_heads = param_usize(node, "num_heads", 4).max(1);
            let num_kv_heads = param_usize(node, "num_kv_heads", num_heads)
                .max(1)
                .min(num_heads);
            let ffn_hidden_dim = param_usize(node, "ffn_hidden_dim", d_model * 2).max(16);
            let seed = param_u64(node, "seed", 42);

            let config = CausalLMConfig {
                vocab_size,
                d_model,
                num_layers,
                num_heads,
                num_kv_heads,
                head_dim: 0,
                ffn_hidden_dim,
                max_seq_len,
                dtype: DType::F32,
                ..CausalLMConfig::default()
            };
            map_ochre(CausalLM::new(config, device, seed))?
        } else {
            let resolved_path = resolve_node_path(source, base_dir);
            resolved_source_str = resolved_path.to_string_lossy().into_owned();
            let path = resolved_path.as_path();
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let effective_fmt = if format == "auto" {
                ext.as_str()
            } else {
                format.as_str()
            };

            match effective_fmt {
                "gguf" => {
                    let (mut lm, tok) = map_ochre(load_causal_lm_from_gguf(
                        path,
                        device,
                        Some(max_seq_len),
                        KVCacheDType::F32,
                    ))?;
                    if lm.embedded_tokenizer.is_none() {
                        lm.embedded_tokenizer = tok;
                    }
                    lm
                }
                "safetensors" => map_ochre(load_causal_lm_from_safetensors(
                    path,
                    None,
                    device,
                    DType::F32,
                    None,
                    Some(max_seq_len),
                    KVCacheDType::F32,
                ))?,
                "dit" => map_ochre(CausalLM::load_from_path(&resolved_source_str, device))?,
                _ if path.is_dir() => map_ochre(load_causal_lm_from_safetensors(
                    path,
                    None,
                    device,
                    DType::F32,
                    None,
                    Some(max_seq_len),
                    KVCacheDType::F32,
                ))?,
                other => {
                    return Err(OkureError::Model(format!(
                        "Unsupported LLM weight format `{other}` for `{source}`"
                    )));
                }
            }
        };

    let weight_bytes = model.weight_bytes();
    let total_params = count_causal_lm_params(&model.config);
    let mut details = BTreeMap::new();
    details.insert("source".to_string(), source.to_string());
    details.insert("layers".to_string(), model.config.num_layers.to_string());
    details.insert("d_model".to_string(), model.config.d_model.to_string());
    details.insert(
        "vocab_size".to_string(),
        model.config.vocab_size.to_string(),
    );
    details.insert("quant".to_string(), model.quant_summary());
    details.insert("weight_bytes".to_string(), weight_bytes.to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: "CausalLM".to_string(),
        total_params,
        trainable_params: total_params,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("model".to_string(), RuntimeValue::LlmModel(Box::new(model)));
    Ok((outputs, Some(preview)))
}

fn quantize_matrix_f32(
    data: &[f32],
    rows: usize,
    cols: usize,
    requested: QuantType,
) -> OkureResult<QuantizedMatrix> {
    let resolved = resolve_tensor_quant(requested, cols);
    map_ochre(QuantizedMatrix::quantize_from_f32(
        data, rows, cols, resolved,
    ))
}

fn requantize_compact_matrix(
    mat: &QuantizedMatrix,
    requested: QuantType,
) -> OkureResult<QuantizedMatrix> {
    let mut buf = vec![0.0f32; mat.rows * mat.cols];
    map_ochre(mat.dequantize_row_slice(0, mat.rows, &mut buf))?;
    quantize_matrix_f32(&buf, mat.rows, mat.cols, requested)
}

fn quantize_causal_lm(lm: &CausalLM, requested: QuantType) -> OkureResult<CausalLM> {
    let cfg = lm.config.clone();
    let head_dim = cfg.effective_head_dim();
    let q_dim = cfg.num_heads * head_dim;
    let kv_dim = cfg.num_kv_heads * head_dim;

    let rope = map_ochre(RoPE::new_with_options(
        head_dim,
        cfg.max_seq_len,
        cfg.rope_theta,
        cfg.rope_scaling.clone(),
        cfg.rope_interleaved,
    ))?;

    let compact = match &lm.weights {
        CausalLMWeights::Trainable(t) => {
            let tok_embeddings = quantize_matrix_f32(
                &t.tok_embeddings.weight.data,
                cfg.vocab_size,
                cfg.d_model,
                requested,
            )?;
            let mut layers = Vec::with_capacity(t.layers.len());
            for blk in &t.layers {
                layers.push(CompactBlock {
                    attn_norm: blk.attn_norm.gamma.data.clone(),
                    q_proj: quantize_matrix_f32(
                        &blk.attn.q_proj.weight.data,
                        q_dim,
                        cfg.d_model,
                        requested,
                    )?,
                    q_bias: blk.attn.q_proj.bias.as_ref().map(|b| b.data.clone()),
                    k_proj: quantize_matrix_f32(
                        &blk.attn.k_proj.weight.data,
                        kv_dim,
                        cfg.d_model,
                        requested,
                    )?,
                    k_bias: blk.attn.k_proj.bias.as_ref().map(|b| b.data.clone()),
                    v_proj: quantize_matrix_f32(
                        &blk.attn.v_proj.weight.data,
                        kv_dim,
                        cfg.d_model,
                        requested,
                    )?,
                    v_bias: blk.attn.v_proj.bias.as_ref().map(|b| b.data.clone()),
                    o_proj: quantize_matrix_f32(
                        &blk.attn.o_proj.weight.data,
                        cfg.d_model,
                        q_dim,
                        requested,
                    )?,
                    o_bias: blk.attn.o_proj.bias.as_ref().map(|b| b.data.clone()),
                    q_norm: None,
                    k_norm: None,
                    ffn_norm: blk.ffn_norm.gamma.data.clone(),
                    w_gate: quantize_matrix_f32(
                        &blk.ffn.w_gate.weight.data,
                        cfg.ffn_hidden_dim,
                        cfg.d_model,
                        requested,
                    )?,
                    w_up: quantize_matrix_f32(
                        &blk.ffn.w_up.weight.data,
                        cfg.ffn_hidden_dim,
                        cfg.d_model,
                        requested,
                    )?,
                    w_down: quantize_matrix_f32(
                        &blk.ffn.w_down.weight.data,
                        cfg.d_model,
                        cfg.ffn_hidden_dim,
                        requested,
                    )?,
                });
            }
            let lm_head = if cfg.tie_word_embeddings {
                None
            } else {
                Some(quantize_matrix_f32(
                    &t.lm_head.weight.data,
                    cfg.vocab_size,
                    cfg.d_model,
                    requested,
                )?)
            };
            CompactWeights {
                tok_embeddings,
                layers,
                final_norm: t.final_norm.gamma.data.clone(),
                lm_head,
                rope,
            }
        }
        CausalLMWeights::Compact(c) => {
            let tok_embeddings = requantize_compact_matrix(&c.tok_embeddings, requested)?;
            let mut layers = Vec::with_capacity(c.layers.len());
            for blk in &c.layers {
                layers.push(CompactBlock {
                    attn_norm: blk.attn_norm.clone(),
                    q_proj: requantize_compact_matrix(&blk.q_proj, requested)?,
                    q_bias: blk.q_bias.clone(),
                    k_proj: requantize_compact_matrix(&blk.k_proj, requested)?,
                    k_bias: blk.k_bias.clone(),
                    v_proj: requantize_compact_matrix(&blk.v_proj, requested)?,
                    v_bias: blk.v_bias.clone(),
                    o_proj: requantize_compact_matrix(&blk.o_proj, requested)?,
                    o_bias: blk.o_bias.clone(),
                    q_norm: blk.q_norm.clone(),
                    k_norm: blk.k_norm.clone(),
                    ffn_norm: blk.ffn_norm.clone(),
                    w_gate: requantize_compact_matrix(&blk.w_gate, requested)?,
                    w_up: requantize_compact_matrix(&blk.w_up, requested)?,
                    w_down: requantize_compact_matrix(&blk.w_down, requested)?,
                });
            }
            let lm_head = match &c.lm_head {
                Some(h) => Some(requantize_compact_matrix(h, requested)?),
                None => None,
            };
            CompactWeights {
                tok_embeddings,
                layers,
                final_norm: c.final_norm.clone(),
                lm_head,
                rope,
            }
        }
    };

    let mut quantized = map_ochre(CausalLM::from_compact(
        cfg,
        compact,
        lm.device.clone(),
        lm.embedded_tokenizer.clone(),
    ))?;
    quantized.lora = lm.lora.clone();
    Ok(quantized)
}

fn exec_quantize_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let model = match inputs.get("model") {
        Some(RuntimeValue::LlmModel(m)) => m,
        _ => {
            return Err(OkureError::CanvasValidation(
                "QuantizeNode requires a CausalLM on input port `model`".to_string(),
            ));
        }
    };

    let q_str = param_str(node, "quant_type", "NF4");
    let qtype = map_ochre(QuantType::from_str_name(q_str))?;
    let before_bytes = model.weight_bytes();
    let quantized = quantize_causal_lm(model, qtype)?;
    let after_bytes = quantized.weight_bytes();

    let mut details = BTreeMap::new();
    details.insert("quant_type".to_string(), qtype.to_string());
    details.insert("before_bytes".to_string(), before_bytes.to_string());
    details.insert("after_bytes".to_string(), after_bytes.to_string());
    details.insert("summary".to_string(), quantized.quant_summary());

    let preview = NodePreview::ModelSummary {
        model_kind: format!("CausalLM({qtype})"),
        total_params: count_causal_lm_params(&quantized.config),
        trainable_params: quantized.lora_num_parameters() as u64,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert(
        "model".to_string(),
        RuntimeValue::LlmModel(Box::new(quantized)),
    );
    Ok((outputs, Some(preview)))
}

fn exec_token_dataset_node(
    node: &NodeSpec,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let source = param_str(node, "source", "synthetic");
    let seq_len = param_usize(node, "seq_len", 16).max(2);
    let batch_size = param_usize(node, "batch_size", 2).max(1);
    let vocab_size = param_usize(node, "vocab_size", 256).max(8);
    let shuffle = param_bool(node, "shuffle", true);
    let seed = param_u64(node, "seed", 42);

    let (payload, total_tokens) = if source.is_empty() || source.eq_ignore_ascii_case("synthetic") {
        let total = batch_size * seq_len;
        let mut input_ids = Vec::with_capacity(total);
        let mut targets = Vec::with_capacity(total);
        for i in 0..total {
            let tok = (i * 13 + (seed as usize)) % vocab_size;
            let next = ((i + 1) * 13 + (seed as usize)) % vocab_size;
            input_ids.push(tok);
            targets.push(next);
        }
        (
            TokenDataPayload::Synthetic {
                input_ids,
                targets,
                batch_size,
                seq_len,
            },
            total,
        )
    } else {
        let resolved_src = resolve_node_path(source, base_dir)
            .to_string_lossy()
            .into_owned();
        let raw_tok = param_str(node, "tokenizer_path", "");
        let tokenizer_path = if raw_tok.trim().is_empty() {
            String::new()
        } else {
            resolve_node_path(raw_tok, base_dir)
                .to_string_lossy()
                .into_owned()
        };
        let text_field = param_str(node, "text_field", "text").to_string();
        let payload = TokenDataPayload::FileBacked {
            source: resolved_src,
            tokenizer_path,
            text_field,
            seq_len,
            batch_size,
            shuffle,
            seed,
        };
        // Validate eagerly by constructing the TokenDataset once.
        let ds = open_token_dataset(&payload, None)?;
        let total = ds.len();
        (payload, total)
    };

    let mut summary = BTreeMap::new();
    summary.insert("batch_size".to_string(), batch_size as f64);
    summary.insert("seq_len".to_string(), seq_len as f64);
    summary.insert("tokens_ready".to_string(), total_tokens as f64);

    let mut outputs = HashMap::new();
    outputs.insert("tokens".to_string(), RuntimeValue::Tokens(payload));
    Ok((outputs, Some(NodePreview::MetricsSummary(summary))))
}

fn open_token_dataset(
    payload: &TokenDataPayload,
    embedded_tok: Option<&BpeTokenizer>,
) -> OkureResult<TokenDataset> {
    match payload {
        TokenDataPayload::FileBacked {
            source,
            tokenizer_path,
            text_field,
            seq_len,
            batch_size,
            shuffle,
            seed,
        } => {
            let path = Path::new(source);
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if ext == "bin" {
                map_ochre(TokenDataset::from_bin(
                    path,
                    TokenBinDType::U32,
                    *seq_len,
                    *batch_size,
                    *shuffle,
                    *seed,
                ))
            } else {
                let tokenizer = if !tokenizer_path.is_empty() {
                    map_ochre(BpeTokenizer::from_file(Path::new(tokenizer_path)))?
                } else if let Some(tok) = embedded_tok {
                    tok.clone()
                } else {
                    return Err(OkureError::CanvasValidation(
                        "Text/JSONL TokenDataset requires `tokenizer_path` or a model with an embedded tokenizer".to_string(),
                    ));
                };
                if ext == "jsonl" {
                    let tf = if text_field.is_empty() {
                        None
                    } else {
                        Some(text_field.as_str())
                    };
                    map_ochre(TokenDataset::from_jsonl(
                        path,
                        tokenizer,
                        *seq_len,
                        *batch_size,
                        tf,
                        *shuffle,
                        *seed,
                    ))
                } else {
                    map_ochre(TokenDataset::from_text(
                        path,
                        tokenizer,
                        *seq_len,
                        *batch_size,
                        *shuffle,
                        *seed,
                    ))
                }
            }
        }
        TokenDataPayload::Synthetic { .. } => Err(OkureError::CanvasValidation(
            "Internal error: synthetic token payload does not open a file-backed TokenDataset"
                .to_string(),
        )),
    }
}

fn exec_attach_lora_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let mut model = match inputs.get("model") {
        Some(RuntimeValue::LlmModel(m)) => (**m).clone(),
        _ => {
            return Err(OkureError::CanvasValidation(
                "AttachLoRANode requires a CausalLM on input port `model`".to_string(),
            ));
        }
    };

    let rank = param_usize(node, "rank", 8).max(1);
    let alpha = param_f64(node, "alpha", 16.0) as f32;
    let seed = param_u64(node, "seed", 42);
    let targets = param_str_list(node, "target_modules");
    let target_slice = if targets.is_empty() {
        None
    } else {
        Some(targets.as_slice())
    };

    map_ochre(model.attach_lora(rank, alpha, target_slice, seed))?;
    let adapter_state = match &model.lora {
        Some(lora) => map_ochre(lora.to_adapter_state())?,
        None => LoRAAdapterState::new(),
    };

    let trainable = model.lora_num_parameters() as u64;
    let total = count_causal_lm_params(&model.config) + trainable;
    let mut details = BTreeMap::new();
    details.insert("rank".to_string(), rank.to_string());
    details.insert("alpha".to_string(), format!("{alpha}"));
    details.insert(
        "targets".to_string(),
        if targets.is_empty() {
            "all_linear".to_string()
        } else {
            targets.join(", ")
        },
    );

    let preview = NodePreview::ModelSummary {
        model_kind: "CausalLM+LoRA".to_string(),
        total_params: total,
        trainable_params: trainable,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("model".to_string(), RuntimeValue::LlmModel(Box::new(model)));
    outputs.insert(
        "adapter".to_string(),
        RuntimeValue::LoRAAdapter(adapter_state),
    );
    Ok((outputs, Some(preview)))
}

fn exec_train_lora_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
    cancel: &Arc<AtomicBool>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    if cancel.load(Ordering::Relaxed) {
        return Err(OkureError::Cancelled);
    }

    let mut model = match inputs.get("model") {
        Some(RuntimeValue::LlmModel(m)) => (**m).clone(),
        _ => {
            return Err(OkureError::CanvasValidation(
                "TrainLoRANode requires a CausalLM with LoRA on input port `model`".to_string(),
            ));
        }
    };
    let tokens = match inputs.get("tokens") {
        Some(RuntimeValue::Tokens(t)) => t,
        _ => {
            return Err(OkureError::CanvasValidation(
                "TrainLoRANode requires a TokenDataset on input port `tokens`".to_string(),
            ));
        }
    };

    let optimizer = match param_str(node, "optimizer", "AdamW8bit")
        .to_ascii_lowercase()
        .as_str()
    {
        "muon" => LoRAOptimizerKind::Muon,
        "adamw" => LoRAOptimizerKind::AdamW,
        _ => LoRAOptimizerKind::AdamW8bit,
    };

    let opts = LoRATrainOptions {
        steps: param_usize(node, "steps", 6).max(1),
        lr: param_f64(node, "lr", 2e-4) as f32,
        min_lr: None,
        warmup_steps: param_usize(node, "warmup_steps", 1),
        weight_decay: param_f64(node, "weight_decay", 0.01) as f32,
        grad_clip: Some(param_f64(node, "grad_clip", 1.0) as f32),
        checkpoint: param_bool(node, "checkpoint", true),
        grad_accum_steps: param_usize(node, "grad_accum_steps", 1).max(1),
        chunk_tokens: param_usize(node, "chunk_tokens", 32).max(1),
        optimizer,
        use_loss_scaler: false,
    };

    let losses = match tokens {
        TokenDataPayload::Synthetic {
            input_ids,
            targets,
            batch_size,
            seq_len,
            ..
        } => {
            let vocab = model.config.vocab_size.max(1);
            let clamped_in: Vec<usize> = input_ids.iter().map(|&id| id % vocab).collect();
            let clamped_tgt: Vec<usize> = targets.iter().map(|&id| id % vocab).collect();
            map_ochre(model.train_lora_steps(
                &clamped_in,
                &clamped_tgt,
                *batch_size,
                *seq_len,
                &opts,
            ))?
        }
        TokenDataPayload::FileBacked { .. } => {
            let mut ds = open_token_dataset(tokens, model.embedded_tokenizer.as_ref())?;
            map_ochre(model.train_lora_dataset(&mut ds, &opts))?
        }
    };

    let adapter_state = match &model.lora {
        Some(lora) => map_ochre(lora.to_adapter_state())?,
        None => LoRAAdapterState::new(),
    };

    let curve: Vec<(usize, f64)> = losses
        .iter()
        .enumerate()
        .map(|(step, &loss)| (step + 1, f64::from(loss)))
        .collect();

    let mut metrics = BTreeMap::new();
    metrics.insert("steps".to_string(), losses.len() as f64);
    if let Some(&first) = losses.first() {
        metrics.insert("initial_loss".to_string(), f64::from(first));
    }
    if let Some(&last) = losses.last() {
        metrics.insert("final_loss".to_string(), f64::from(last));
    }

    let mut outputs = HashMap::new();
    outputs.insert("model".to_string(), RuntimeValue::LlmModel(Box::new(model)));
    outputs.insert(
        "adapter".to_string(),
        RuntimeValue::LoRAAdapter(adapter_state),
    );
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::LossCurve(curve))))
}

fn exec_save_adapter_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
    base_dir: Option<&Path>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let out_path_str = param_str(node, "output_path", "artifacts/lora_adapter.dit");
    let out_path = resolve_node_path(out_path_str, base_dir);
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let bytes_written = if let Some(RuntimeValue::LoRAAdapter(adapter)) = inputs.get("adapter") {
        let bytes = adapter.to_dit_bytes();
        fs::write(&out_path, &bytes)?;
        bytes.len()
    } else if let Some(RuntimeValue::LlmModel(lm)) = inputs.get("model") {
        let out_str = out_path.to_string_lossy();
        map_ochre(lm.save_lora(out_str.as_ref()))?;
        fs::metadata(&out_path)
            .map(|m| m.len() as usize)
            .unwrap_or(0)
    } else {
        return Err(OkureError::CanvasValidation(
            "SaveAdapterNode requires a connected `adapter` or `model` with attached LoRA"
                .to_string(),
        ));
    };

    let mut details = BTreeMap::new();
    details.insert("path".to_string(), out_path.display().to_string());
    details.insert("bytes_written".to_string(), bytes_written.to_string());
    details.insert("tag".to_string(), "102 (LoRA StateDict)".to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: "SavedLoRAAdapter".to_string(),
        total_params: 0,
        trainable_params: 0,
        details,
    };
    Ok((HashMap::new(), Some(preview)))
}

fn exec_prompt_eval_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let model = match inputs.get("model") {
        Some(RuntimeValue::LlmModel(m)) => m,
        _ => {
            return Err(OkureError::CanvasValidation(
                "PromptEvalNode requires a CausalLM on input port `model`".to_string(),
            ));
        }
    };

    let prompt = param_str(node, "prompt", "Hello Okure").to_string();
    let max_new_tokens = param_usize(node, "max_new_tokens", 12).max(1);
    let temperature = param_f64(node, "temperature", 0.7) as f32;
    let top_k = param_usize(node, "top_k", 40);
    let top_p = param_f64(node, "top_p", 0.9) as f32;
    let seed = param_u64(node, "seed", 42);
    let vocab = model.config.vocab_size.max(2);

    let prompt_ids: Vec<usize> = if let Some(ref tok) = model.embedded_tokenizer {
        let encoded = tok.encode(&prompt, true);
        if encoded.is_empty() {
            vec![1 % vocab]
        } else {
            encoded.into_iter().map(|id| id % vocab).collect()
        }
    } else {
        let bytes: Vec<usize> = prompt.bytes().map(|b| (b as usize) % vocab).collect();
        if bytes.is_empty() {
            vec![1 % vocab]
        } else {
            bytes
        }
    };

    let generated_ids =
        map_ochre(model.generate(&prompt_ids, max_new_tokens, temperature, top_k, top_p, seed))?;

    let new_tokens = generated_ids.get(prompt_ids.len()..).unwrap_or(&[]);
    let generated_text = if let Some(ref tok) = model.embedded_tokenizer {
        tok.decode(new_tokens, true)
    } else {
        new_tokens
            .iter()
            .map(|id| format!("<t{id}>"))
            .collect::<Vec<_>>()
            .join(" ")
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("prompt_tokens".to_string(), prompt_ids.len() as f64);
    metrics.insert("generated_tokens".to_string(), new_tokens.len() as f64);

    let preview = NodePreview::TextGeneration {
        prompt,
        generated: generated_text,
        token_count: new_tokens.len(),
    };

    let mut outputs = HashMap::new();
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(preview)))
}

fn count_causal_lm_params(cfg: &CausalLMConfig) -> u64 {
    let head_dim = cfg.effective_head_dim();
    let q_dim = cfg.num_heads * head_dim;
    let kv_dim = cfg.num_kv_heads * head_dim;
    let emb = (cfg.vocab_size as u64).saturating_mul(cfg.d_model as u64);
    let head = if cfg.tie_word_embeddings { 0 } else { emb };
    let per_layer = (q_dim as u64 * cfg.d_model as u64)
        + 2 * (kv_dim as u64 * cfg.d_model as u64)
        + (cfg.d_model as u64 * q_dim as u64)
        + 3 * (cfg.ffn_hidden_dim as u64 * cfg.d_model as u64)
        + 2 * (cfg.d_model as u64);
    emb + head + (cfg.num_layers as u64) * per_layer + (cfg.d_model as u64)
}

// =============================================================================
// Reinforcement Learning Nodes
// =============================================================================

fn exec_rl_env_node(
    node: &NodeSpec,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let env_kind = param_str(node, "env_kind", "CartPole");
    let max_steps = param_usize(node, "max_steps", 200).max(10);
    let num_envs = param_usize(node, "num_envs", 1).max(1);
    let seed = param_u64(node, "seed", 42);

    let env_runtime = match env_kind.to_ascii_lowercase().as_str() {
        "pendulum" => {
            let _ = map_ochre(Pendulum::new(max_steps, num_envs, seed))?;
            RlEnvRuntime::Pendulum {
                max_steps,
                num_envs,
                seed,
            }
        }
        "gridworld" => {
            let rows = param_usize(node, "grid_rows", 5).max(2);
            let cols = param_usize(node, "grid_cols", 5).max(2);
            let _ = map_ochre(GridWorld::new(
                rows,
                cols,
                0,
                rows * cols - 1,
                Vec::new(),
                -0.01,
                1.0,
                max_steps,
                num_envs,
                seed,
            ))?;
            RlEnvRuntime::GridWorld {
                rows,
                cols,
                max_steps,
                num_envs,
                seed,
            }
        }
        _ => {
            let _ = map_ochre(CartPole::new(max_steps, num_envs, seed))?;
            RlEnvRuntime::CartPole {
                max_steps,
                num_envs,
                seed,
            }
        }
    };

    let mut details = BTreeMap::new();
    details.insert("obs_dim".to_string(), env_runtime.obs_dim().to_string());
    details.insert("act_dim".to_string(), env_runtime.act_dim().to_string());
    details.insert(
        "action_space".to_string(),
        if env_runtime.is_discrete() {
            "discrete".to_string()
        } else {
            "continuous".to_string()
        },
    );

    let preview = NodePreview::ModelSummary {
        model_kind: env_runtime.kind_name().to_string(),
        total_params: 0,
        trainable_params: 0,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("env".to_string(), RuntimeValue::RlEnv(env_runtime));
    Ok((outputs, Some(preview)))
}

fn exec_rl_agent_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let env = match inputs.get("env") {
        Some(RuntimeValue::RlEnv(e)) => e,
        _ => {
            return Err(OkureError::CanvasValidation(
                "RlAgentNode requires an RL Env on input port `env`".to_string(),
            ));
        }
    };

    let algo = param_str(node, "algorithm", "PPO").to_ascii_uppercase();
    let hidden_raw = param_usize_list(node, "hidden_sizes");
    let hidden_sizes = if hidden_raw.is_empty() {
        vec![64, 64]
    } else {
        hidden_raw
    };
    let lr = param_f64(node, "lr", 3e-4) as f32;
    let gamma = param_f64(node, "gamma", 0.99) as f32;
    let n_steps = param_usize(node, "n_steps", 64).max(8);
    let batch_size = param_usize(node, "batch_size", 32).clamp(4, n_steps);
    let n_epochs = param_usize(node, "n_epochs", 4).max(1);
    let clip_range = param_f64(node, "clip_range", 0.2) as f32;
    let seed = param_u64(node, "seed", 42);
    let device_str = param_str(node, "device", "cpu");
    let device: DeviceType = map_ochre(parse_device(Some(device_str)))?;

    let obs_dim = env.obs_dim();
    let act_dim = env.act_dim();
    let is_discrete = env.is_discrete();
    let bounds = env.action_bounds();

    let agent = match algo.as_str() {
        "DQN" => {
            if !is_discrete {
                return Err(OkureError::CanvasValidation(
                    "DQN requires a discrete action environment".to_string(),
                ));
            }
            let dqn = map_ochre(DQN::new(
                obs_dim,
                act_dim,
                hidden_sizes.clone(),
                lr,
                gamma,
                1.0,
                0.05,
                0.995,
                4096,
                batch_size,
                batch_size.min(64),
                50,
                1.0,
                true,
                false,
                0.6,
                0.4,
                Some(1.0),
                false,
                seed,
                device,
            ))?;
            RlAgentRuntime::Dqn(Box::new(dqn))
        }
        "DOUBLEDQN" => {
            if !is_discrete {
                return Err(OkureError::CanvasValidation(
                    "DoubleDQN requires a discrete action environment".to_string(),
                ));
            }
            let dqn = map_ochre(DoubleDQN::new(
                obs_dim,
                act_dim,
                hidden_sizes.clone(),
                lr,
                gamma,
                1.0,
                0.05,
                0.995,
                4096,
                batch_size,
                batch_size.min(64),
                50,
                1.0,
                true,
                false,
                0.6,
                0.4,
                Some(1.0),
                false,
                seed,
                device,
            ))?;
            RlAgentRuntime::DoubleDqn(Box::new(dqn))
        }
        "DUELINGDQN" => {
            if !is_discrete {
                return Err(OkureError::CanvasValidation(
                    "DuelingDQN requires a discrete action environment".to_string(),
                ));
            }
            let dqn = map_ochre(DuelingDQN::new(
                obs_dim,
                act_dim,
                hidden_sizes.clone(),
                lr,
                gamma,
                1.0,
                0.05,
                0.995,
                4096,
                batch_size,
                batch_size.min(64),
                50,
                1.0,
                true,
                false,
                0.6,
                0.4,
                Some(1.0),
                false,
                seed,
                device,
            ))?;
            RlAgentRuntime::DuelingDqn(Box::new(dqn))
        }
        "REINFORCE" => {
            let (action_low, action_high) = match bounds {
                Some((l, h)) => (Some(l), Some(h)),
                None => (None, None),
            };
            let r = map_ochre(REINFORCE::new(
                obs_dim,
                act_dim,
                is_discrete,
                hidden_sizes.clone(),
                lr,
                gamma,
                0.01,
                true,
                Some(0.5),
                false,
                action_low,
                action_high,
                seed,
                device,
            ))?;
            RlAgentRuntime::Reinforce(Box::new(r))
        }
        "A2C" => {
            let (action_low, action_high) = match bounds {
                Some((l, h)) => (Some(l), Some(h)),
                None => (None, None),
            };
            let a2c = map_ochre(A2C::new(
                obs_dim,
                act_dim,
                is_discrete,
                hidden_sizes.clone(),
                lr,
                gamma,
                0.95,
                n_steps,
                0.5,
                0.01,
                Some(0.5),
                false,
                action_low,
                action_high,
                seed,
                device,
            ))?;
            RlAgentRuntime::A2c(Box::new(a2c))
        }
        "SAC" => {
            let (low, high) = bounds.ok_or_else(|| {
                OkureError::CanvasValidation(
                    "SAC requires a continuous action environment (e.g., Pendulum)".to_string(),
                )
            })?;
            let sac = map_ochre(SAC::new(
                obs_dim,
                act_dim,
                low,
                high,
                hidden_sizes.clone(),
                lr,
                lr,
                lr,
                gamma,
                0.005,
                0.2,
                true,
                4096,
                batch_size,
                batch_size.min(64),
                Some(1.0),
                false,
                seed,
                device,
            ))?;
            RlAgentRuntime::Sac(Box::new(sac))
        }
        "TD3" => {
            let (low, high) = bounds.ok_or_else(|| {
                OkureError::CanvasValidation(
                    "TD3 requires a continuous action environment (e.g., Pendulum)".to_string(),
                )
            })?;
            let td3 = map_ochre(TD3::new(
                obs_dim,
                act_dim,
                low,
                high,
                hidden_sizes.clone(),
                lr,
                lr,
                gamma,
                0.005,
                0.2,
                0.5,
                0.1,
                2,
                4096,
                batch_size,
                batch_size.min(64),
                Some(1.0),
                false,
                seed,
                device,
            ))?;
            RlAgentRuntime::Td3(Box::new(td3))
        }
        _ => {
            let (action_low, action_high) = match bounds {
                Some((l, h)) => (Some(l), Some(h)),
                None => (None, None),
            };
            let ppo = map_ochre(PPO::new(
                obs_dim,
                act_dim,
                is_discrete,
                hidden_sizes.clone(),
                lr,
                gamma,
                0.95,
                n_steps,
                batch_size,
                n_epochs,
                clip_range,
                0.5,
                0.01,
                None,
                Some(0.5),
                false,
                action_low,
                action_high,
                seed,
                device,
            ))?;
            RlAgentRuntime::Ppo(Box::new(ppo))
        }
    };

    let mut details = BTreeMap::new();
    details.insert("algorithm".to_string(), agent.kind_name().to_string());
    details.insert("env".to_string(), env.kind_name().to_string());
    details.insert("hidden_sizes".to_string(), format!("{hidden_sizes:?}"));

    let preview = NodePreview::ModelSummary {
        model_kind: agent.kind_name().to_string(),
        total_params: 0,
        trainable_params: 0,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("agent".to_string(), RuntimeValue::RlAgent(agent));
    Ok((outputs, Some(preview)))
}

fn exec_rl_tabular_agent_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let env = match inputs.get("env") {
        Some(RuntimeValue::RlEnv(e)) => e,
        _ => {
            return Err(OkureError::CanvasValidation(
                "RlTabularAgentNode requires an RL Env on input port `env`".to_string(),
            ));
        }
    };
    let n_states = match env {
        RlEnvRuntime::GridWorld { rows, cols, .. } => rows * cols,
        _ => {
            return Err(OkureError::CanvasValidation(
                "RlTabularAgentNode requires a discrete tabular environment (GridWorld)"
                    .to_string(),
            ));
        }
    };
    let n_actions = env.act_dim();
    let algo = param_str(node, "algorithm", "QLearning").to_ascii_uppercase();
    let lr = param_f64(node, "lr", 0.15);
    let gamma = param_f64(node, "gamma", 0.99);
    let epsilon = param_f64(node, "epsilon", 1.0);
    let epsilon_decay = param_f64(node, "epsilon_decay", 0.995);
    let min_epsilon = param_f64(node, "min_epsilon", 0.05);
    let seed = param_u64(node, "seed", 42);

    let agent = match algo.as_str() {
        "SARSA" => RlAgentRuntime::Sarsa {
            agent: map_ochre(SARSA::new(
                n_states,
                n_actions,
                lr,
                gamma,
                epsilon,
                epsilon_decay,
                min_epsilon,
                seed,
            ))?,
            n_states,
        },
        "EXPECTEDSARSA" | "EXPECTED_SARSA" => RlAgentRuntime::ExpectedSarsa {
            agent: map_ochre(ExpectedSARSA::new(
                n_states,
                n_actions,
                lr,
                gamma,
                epsilon,
                epsilon_decay,
                min_epsilon,
                seed,
            ))?,
            n_states,
        },
        _ => RlAgentRuntime::QLearning {
            agent: map_ochre(QLearning::new(
                n_states,
                n_actions,
                lr,
                gamma,
                epsilon,
                epsilon_decay,
                min_epsilon,
                seed,
            ))?,
            n_states,
        },
    };

    let mut details = BTreeMap::new();
    details.insert("algorithm".to_string(), agent.kind_name().to_string());
    details.insert("n_states".to_string(), n_states.to_string());
    details.insert("n_actions".to_string(), n_actions.to_string());

    let preview = NodePreview::ModelSummary {
        model_kind: agent.kind_name().to_string(),
        total_params: (n_states * n_actions) as u64,
        trainable_params: (n_states * n_actions) as u64,
        details,
    };

    let mut outputs = HashMap::new();
    outputs.insert("agent".to_string(), RuntimeValue::RlAgent(agent));
    Ok((outputs, Some(preview)))
}

fn exec_rl_train_eval_node(
    node: &NodeSpec,
    inputs: &HashMap<String, RuntimeValue>,
) -> OkureResult<(HashMap<String, RuntimeValue>, Option<NodePreview>)> {
    let env = match inputs.get("env") {
        Some(RuntimeValue::RlEnv(e)) => e,
        _ => {
            return Err(OkureError::CanvasValidation(
                "RlTrainEvalNode requires an RL Env on input port `env`".to_string(),
            ));
        }
    };
    let mut agent = match inputs.get("agent") {
        Some(RuntimeValue::RlAgent(a)) => a.clone(),
        _ => {
            return Err(OkureError::CanvasValidation(
                "RlTrainEvalNode requires an RL Agent on input port `agent`".to_string(),
            ));
        }
    };

    let total_timesteps = param_usize(node, "total_timesteps", 512).max(16);
    let eval_episodes = param_usize(node, "eval_episodes", 5).max(1);
    let seed = param_u64(node, "seed", 42);

    let episode_rewards = agent.train_on_env(env, total_timesteps)?;
    let eval_mean_reward = agent.eval_on_env(env, eval_episodes, seed.wrapping_add(777))?;

    let reward_curve: Vec<(usize, f64)> = if episode_rewards.is_empty() {
        vec![(1, eval_mean_reward)]
    } else {
        episode_rewards
            .iter()
            .enumerate()
            .map(|(i, &r)| (i + 1, r))
            .collect()
    };

    let mean_train_reward = if episode_rewards.is_empty() {
        eval_mean_reward
    } else {
        episode_rewards.iter().sum::<f64>() / (episode_rewards.len() as f64)
    };

    let mut metrics = BTreeMap::new();
    metrics.insert("total_timesteps".to_string(), total_timesteps as f64);
    metrics.insert(
        "episodes_completed".to_string(),
        episode_rewards.len() as f64,
    );
    metrics.insert("mean_train_reward".to_string(), mean_train_reward);
    metrics.insert("eval_mean_reward".to_string(), eval_mean_reward);

    let mut outputs = HashMap::new();
    outputs.insert("agent".to_string(), RuntimeValue::RlAgent(agent));
    outputs.insert("metrics".to_string(), RuntimeValue::Metrics);
    Ok((outputs, Some(NodePreview::LossCurve(reward_curve))))
}
