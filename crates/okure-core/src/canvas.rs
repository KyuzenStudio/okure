use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::error::{OkureError, OkureResult};

/// Strongly typed unique identifier for a node in a [`CanvasGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct NodeId(pub Uuid);

impl NodeId {
    /// Generates a new random [`NodeId`].
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for NodeId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Strongly typed unique identifier for an edge in a [`CanvasGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EdgeId(pub Uuid);

impl EdgeId {
    /// Generates a new random [`EdgeId`].
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for EdgeId {
    fn default() -> Self {
        Self::new()
    }
}

/// Direction of a node port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PortDirection {
    Input,
    Output,
}

/// Typed data flowing across canvas wires (enforced during connection & execution).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PortType {
    Dataset,
    Preprocessor,
    Model,
    Metrics,
    TokenDataset,
    LoRAAdapter,
    RlEnv,
    RlAgent,
}

impl PortType {
    /// Human-readable label for tooltips and diagnostics.
    pub fn label(self) -> &'static str {
        match self {
            Self::Dataset => "Dataset",
            Self::Preprocessor => "Preprocessor",
            Self::Model => "Model",
            Self::Metrics => "Metrics",
            Self::TokenDataset => "TokenDataset",
            Self::LoRAAdapter => "LoRAAdapter",
            Self::RlEnv => "RlEnv",
            Self::RlAgent => "RlAgent",
        }
    }
}

/// Port declaration on a canvas node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortSpec {
    pub id: String,
    pub label: String,
    pub direction: PortDirection,
    pub port_type: PortType,
    #[serde(default)]
    pub required: bool,
}

impl PortSpec {
    /// Convenience constructor for an input port.
    pub fn input(
        id: impl Into<String>,
        label: impl Into<String>,
        port_type: PortType,
        required: bool,
    ) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            direction: PortDirection::Input,
            port_type,
            required,
        }
    }

    /// Convenience constructor for an output port.
    pub fn output(id: impl Into<String>, label: impl Into<String>, port_type: PortType) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            direction: PortDirection::Output,
            port_type,
            required: false,
        }
    }
}

/// Logical palette grouping for canvas nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeCategory {
    ClassicalMl,
    LlmQlora,
    ReinforcementLearning,
    Io,
}

/// Specification of a single node stored inside `.ochre.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeSpec {
    pub id: NodeId,
    pub kind: String,
    pub title: String,
    pub category: NodeCategory,
    pub position: [f32; 2],
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<PortSpec>,
    #[serde(default)]
    pub params: Map<String, Value>,
}

impl NodeSpec {
    /// Finds an input port by its port id.
    pub fn input_port(&self, port_id: &str) -> Option<&PortSpec> {
        self.inputs.iter().find(|p| p.id == port_id)
    }

    /// Finds an output port by its port id.
    pub fn output_port(&self, port_id: &str) -> Option<&PortSpec> {
        self.outputs.iter().find(|p| p.id == port_id)
    }
}

/// Directed typed edge connecting an output port to an input port.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge {
    pub id: EdgeId,
    pub from_node: NodeId,
    pub from_port: String,
    pub to_node: NodeId,
    pub to_port: String,
    pub port_type: PortType,
}

/// Serializable visual ML/LLM/RL DAG persisted as `.ochre.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanvasGraph {
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub nodes: Vec<NodeSpec>,
    pub edges: Vec<Edge>,
}

impl Default for CanvasGraph {
    fn default() -> Self {
        Self::new("Untitled Pipeline")
    }
}

impl CanvasGraph {
    /// Creates an empty [`CanvasGraph`] with schema version 1.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema_version: 1,
            name: name.into(),
            description: String::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Looks up a node by [`NodeId`].
    pub fn node(&self, id: NodeId) -> Option<&NodeSpec> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Looks up a mutable node by [`NodeId`].
    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut NodeSpec> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    /// Adds a node to the graph and returns its [`NodeId`].
    pub fn add_node(&mut self, node: NodeSpec) -> OkureResult<NodeId> {
        if self.node(node.id).is_some() {
            return Err(OkureError::CanvasValidation(format!(
                "Duplicate node id `{}`",
                node.id
            )));
        }
        let id = node.id;
        self.nodes.push(node);
        Ok(id)
    }

    /// Removes a node and cascades removal of all connected edges.
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.id != id);
        self.edges.retain(|e| e.from_node != id && e.to_node != id);
        self.nodes.len() != before
    }

    /// Validates and adds a typed edge between an output port and an input port.
    pub fn connect(
        &mut self,
        from_node: NodeId,
        from_port: impl Into<String>,
        to_node: NodeId,
        to_port: impl Into<String>,
    ) -> OkureResult<EdgeId> {
        let from_port = from_port.into();
        let to_port = to_port.into();

        if from_node == to_node {
            return Err(OkureError::CanvasValidation(
                "Self-loop edges are not permitted".to_string(),
            ));
        }

        let src = self.node(from_node).ok_or_else(|| {
            OkureError::CanvasValidation(format!("Source node `{from_node}` not found"))
        })?;
        let dst = self.node(to_node).ok_or_else(|| {
            OkureError::CanvasValidation(format!("Target node `{to_node}` not found"))
        })?;

        let src_port = src.output_port(&from_port).ok_or_else(|| {
            OkureError::CanvasValidation(format!(
                "Output port `{from_port}` not found on node `{}`",
                src.title
            ))
        })?;
        let dst_port = dst.input_port(&to_port).ok_or_else(|| {
            OkureError::CanvasValidation(format!(
                "Input port `{to_port}` not found on node `{}`",
                dst.title
            ))
        })?;

        if src_port.port_type != dst_port.port_type {
            return Err(OkureError::PortTypeMismatch {
                from: src_port.port_type.label().to_string(),
                to: dst_port.port_type.label().to_string(),
            });
        }

        if self.edges.iter().any(|e| {
            e.from_node == from_node
                && e.from_port == from_port
                && e.to_node == to_node
                && e.to_port == to_port
        }) {
            return Err(OkureError::CanvasValidation(
                "Identical edge already exists".to_string(),
            ));
        }

        let edge = Edge {
            id: EdgeId::new(),
            from_node,
            from_port,
            to_node,
            to_port,
            port_type: src_port.port_type,
        };
        let id = edge.id;
        self.edges.push(edge);

        // Reject edges that introduce a cycle immediately.
        if let Err(err) = self.topological_sort() {
            self.edges.retain(|e| e.id != id);
            return Err(err);
        }

        Ok(id)
    }

    /// Removes an edge by [`EdgeId`].
    pub fn disconnect(&mut self, edge_id: EdgeId) -> bool {
        let before = self.edges.len();
        self.edges.retain(|e| e.id != edge_id);
        self.edges.len() != before
    }

    /// Returns all incoming edges connected to a given node.
    pub fn incoming_edges(&self, node_id: NodeId) -> Vec<&Edge> {
        self.edges.iter().filter(|e| e.to_node == node_id).collect()
    }

    /// Returns all outgoing edges originating from a given node.
    pub fn outgoing_edges(&self, node_id: NodeId) -> Vec<&Edge> {
        self.edges
            .iter()
            .filter(|e| e.from_node == node_id)
            .collect()
    }

    /// Deterministic Kahn's topological sort with explicit cycle detection.
    ///
    /// Ready nodes are ordered deterministically by `(position[0], position[1], NodeId)`
    /// so generated notebooks and execution order remain reproducible.
    pub fn topological_sort(&self) -> OkureResult<Vec<NodeId>> {
        let mut indegree: HashMap<NodeId, usize> = HashMap::with_capacity(self.nodes.len());
        let mut adjacency: HashMap<NodeId, Vec<NodeId>> = HashMap::with_capacity(self.nodes.len());
        let mut order_keys: HashMap<NodeId, (i64, i64, NodeId)> =
            HashMap::with_capacity(self.nodes.len());

        for node in &self.nodes {
            indegree.insert(node.id, 0);
            adjacency.insert(node.id, Vec::new());
            order_keys.insert(
                node.id,
                (
                    (node.position[0] * 100.0) as i64,
                    (node.position[1] * 100.0) as i64,
                    node.id,
                ),
            );
        }

        // Deduplicate multi-edges between the same pair of nodes when computing DAG degree.
        let mut seen_pairs: HashSet<(NodeId, NodeId)> = HashSet::new();
        for edge in &self.edges {
            if !indegree.contains_key(&edge.from_node) || !indegree.contains_key(&edge.to_node) {
                return Err(OkureError::CanvasValidation(
                    "Edge references missing node".to_string(),
                ));
            }
            if seen_pairs.insert((edge.from_node, edge.to_node)) {
                if let Some(neighbors) = adjacency.get_mut(&edge.from_node) {
                    neighbors.push(edge.to_node);
                }
                if let Some(deg) = indegree.get_mut(&edge.to_node) {
                    *deg += 1;
                }
            }
        }

        let mut ready: BTreeMap<(i64, i64, NodeId), NodeId> = BTreeMap::new();
        for (&id, &deg) in &indegree {
            if deg == 0
                && let Some(&key) = order_keys.get(&id)
            {
                ready.insert(key, id);
            }
        }

        let mut queue = VecDeque::new();
        let mut result = Vec::with_capacity(self.nodes.len());

        while let Some((_, next_id)) = ready.pop_first() {
            queue.push_back(next_id);
            while let Some(current) = queue.pop_front() {
                result.push(current);
                if let Some(neighbors) = adjacency.get(&current) {
                    for &neighbor in neighbors {
                        if let Some(deg) = indegree.get_mut(&neighbor) {
                            *deg -= 1;
                            if *deg == 0
                                && let Some(&key) = order_keys.get(&neighbor)
                            {
                                ready.insert(key, neighbor);
                            }
                        }
                    }
                }
            }
        }

        if result.len() != self.nodes.len() {
            return Err(OkureError::CanvasCycle(self.nodes.len() - result.len()));
        }

        Ok(result)
    }

    /// Automatically lays out nodes left-to-right by topological layer so edges flow cleanly.
    pub fn auto_layout_dag(&mut self) {
        if self.nodes.is_empty() {
            return;
        }
        let order = self
            .topological_sort()
            .unwrap_or_else(|_| self.nodes.iter().map(|n| n.id).collect());

        let mut layer_of: HashMap<NodeId, usize> = HashMap::with_capacity(self.nodes.len());
        for &id in &order {
            let max_parent = self
                .edges
                .iter()
                .filter(|e| e.to_node == id)
                .filter_map(|e| layer_of.get(&e.from_node).copied())
                .max();
            let layer = max_parent.map_or(0, |l| l + 1);
            layer_of.insert(id, layer);
        }

        let mut columns: BTreeMap<usize, Vec<NodeId>> = BTreeMap::new();
        for &id in &order {
            let layer = layer_of.get(&id).copied().unwrap_or(0);
            columns.entry(layer).or_default().push(id);
        }

        // Order nodes within each column by average parent Y (or prior Y) to minimize crossings.
        let mut y_hint: HashMap<NodeId, f32> =
            self.nodes.iter().map(|n| (n.id, n.position[1])).collect();

        const COL_STEP: f32 = 360.0;
        const ROW_STEP: f32 = 270.0;

        for (col_idx, col_nodes) in &mut columns {
            col_nodes.sort_by(|a, b| {
                let ya = self.avg_parent_y(*a, &y_hint);
                let yb = self.avg_parent_y(*b, &y_hint);
                ya.total_cmp(&yb).then_with(|| a.cmp(b))
            });

            let count = col_nodes.len() as f32;
            let start_y = -((count - 1.0) * ROW_STEP) * 0.5;
            let x = (*col_idx as f32) * COL_STEP;
            for (row_idx, &id) in col_nodes.iter().enumerate() {
                let y = start_y + (row_idx as f32) * ROW_STEP;
                y_hint.insert(id, y);
                if let Some(node) = self.node_mut(id) {
                    node.position = [x, y];
                }
            }
        }
    }

    fn avg_parent_y(&self, id: NodeId, y_hint: &HashMap<NodeId, f32>) -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0_usize;
        for edge in &self.edges {
            if edge.to_node == id
                && let Some(&py) = y_hint.get(&edge.from_node)
            {
                sum += py;
                count += 1;
            }
        }
        if count > 0 {
            sum / (count as f32)
        } else {
            y_hint.get(&id).copied().unwrap_or(0.0)
        }
    }

    /// Duplicates `ids` (preserving params and internal edges between them) shifted by `offset`.
    pub fn duplicate_nodes(&mut self, ids: &[NodeId], offset: [f32; 2]) -> Vec<NodeId> {
        let wanted: HashSet<NodeId> = ids.iter().copied().collect();
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
        let mut new_nodes: Vec<NodeSpec> = Vec::new();
        let mut created_ids: Vec<NodeId> = Vec::new();

        for node in &self.nodes {
            if !wanted.contains(&node.id) {
                continue;
            }
            let mut cloned = node.clone();
            let new_id = NodeId::new();
            cloned.id = new_id;
            cloned.position = [node.position[0] + offset[0], node.position[1] + offset[1]];
            id_map.insert(node.id, new_id);
            created_ids.push(new_id);
            new_nodes.push(cloned);
        }

        let mut new_edges: Vec<Edge> = Vec::new();
        for edge in &self.edges {
            if let (Some(&new_from), Some(&new_to)) =
                (id_map.get(&edge.from_node), id_map.get(&edge.to_node))
            {
                new_edges.push(Edge {
                    id: EdgeId::new(),
                    from_node: new_from,
                    from_port: edge.from_port.clone(),
                    to_node: new_to,
                    to_port: edge.to_port.clone(),
                    port_type: edge.port_type,
                });
            }
        }

        self.nodes.extend(new_nodes);
        self.edges.extend(new_edges);
        created_ids
    }

    /// Extracts the minimal ancestor subgraph leading up to (and including) `target`.
    pub fn subgraph_up_to(&self, target: NodeId) -> Self {
        let mut keep: HashSet<NodeId> = HashSet::new();
        if self.node(target).is_none() {
            return Self::new(self.name.clone());
        }
        let mut stack = vec![target];
        while let Some(cur) = stack.pop() {
            if !keep.insert(cur) {
                continue;
            }
            for edge in &self.edges {
                if edge.to_node == cur && !keep.contains(&edge.from_node) {
                    stack.push(edge.from_node);
                }
            }
        }

        Self {
            schema_version: self.schema_version,
            name: self.name.clone(),
            description: self.description.clone(),
            nodes: self
                .nodes
                .iter()
                .filter(|n| keep.contains(&n.id))
                .cloned()
                .collect(),
            edges: self
                .edges
                .iter()
                .filter(|e| keep.contains(&e.from_node) && keep.contains(&e.to_node))
                .cloned()
                .collect(),
        }
    }

    /// Parses a `.ochre.json` string into a [`CanvasGraph`].
    pub fn from_ochre_json(json_str: &str) -> OkureResult<Self> {
        let graph: Self = serde_json::from_str(json_str)?;
        if graph.schema_version != 1 {
            return Err(OkureError::CanvasValidation(format!(
                "Unsupported .ochre.json schema_version {} (expected 1)",
                graph.schema_version
            )));
        }
        Ok(graph)
    }

    /// Serializes this [`CanvasGraph`] into pretty-printed `.ochre.json`.
    pub fn to_ochre_json(&self) -> OkureResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

/// Target environment when exporting a [`CanvasGraph`] to a notebook.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodegenTarget {
    PythonLocal,
    PythonKaggleOvernight,
    PythonColab,
    RustEvcxr,
}

/// Context passed to [`NodeCodegen`] implementations during deterministic notebook export.
#[derive(Debug, Clone)]
pub struct CodegenContext<'a> {
    pub target: CodegenTarget,
    pub graph: &'a CanvasGraph,
    pub input_vars: HashMap<String, String>,
    pub output_var: String,
}

/// Generated code fragment for a single node stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedCell {
    pub title: String,
    pub code: String,
}

/// Trait implemented by canvas node code generators to emit clean notebook cells.
pub trait NodeCodegen: Send + Sync {
    /// Import lines required by this node (deduplicated across the exported notebook).
    fn imports(&self, node: &NodeSpec, target: CodegenTarget) -> Vec<String>;

    /// Emits a self-contained cell for this pipeline stage.
    fn emit_cell(&self, node: &NodeSpec, ctx: &CodegenContext<'_>) -> OkureResult<GeneratedCell>;

    /// Optional short Markdown summary line included in the notebook overview cell.
    fn markdown_summary(&self, node: &NodeSpec) -> String {
        format!("- **{}** (`{}`)", node.title, node.kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_node(
        title: &str,
        x: f32,
        y: f32,
        inputs: Vec<PortSpec>,
        outputs: Vec<PortSpec>,
    ) -> NodeSpec {
        NodeSpec {
            id: NodeId::new(),
            kind: title.to_string(),
            title: title.to_string(),
            category: NodeCategory::ClassicalMl,
            position: [x, y],
            inputs,
            outputs,
            params: Map::new(),
        }
    }

    #[test]
    fn topological_sort_is_deterministic_and_validates_types() {
        let mut graph = CanvasGraph::new("Classical ML Demo");
        let loader = graph
            .add_node(sample_node(
                "CsvLoader",
                0.0,
                0.0,
                vec![],
                vec![PortSpec::output("data", "Dataset", PortType::Dataset)],
            ))
            .unwrap();
        let scaler = graph
            .add_node(sample_node(
                "StandardScaler",
                200.0,
                0.0,
                vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                vec![
                    PortSpec::output("data", "Scaled", PortType::Dataset),
                    PortSpec::output("prep", "Scaler", PortType::Preprocessor),
                ],
            ))
            .unwrap();
        let model = graph
            .add_node(sample_node(
                "Ridge",
                400.0,
                0.0,
                vec![PortSpec::input("data", "Dataset", PortType::Dataset, true)],
                vec![PortSpec::output("model", "Model", PortType::Model)],
            ))
            .unwrap();

        graph.connect(loader, "data", scaler, "data").unwrap();
        graph.connect(scaler, "data", model, "data").unwrap();

        // Incompatible port type must fail.
        let mismatch = graph.connect(scaler, "prep", model, "data");
        assert!(matches!(mismatch, Err(OkureError::PortTypeMismatch { .. })));

        let sorted = graph.topological_sort().unwrap();
        assert_eq!(sorted, vec![loader, scaler, model]);

        // Roundtrip through .ochre.json.
        let json = graph.to_ochre_json().unwrap();
        let loaded = CanvasGraph::from_ochre_json(&json).unwrap();
        assert_eq!(loaded, graph);
    }

    #[test]
    fn cycle_detection_blocks_cyclic_graphs() {
        let mut graph = CanvasGraph::new("Cycle Test");
        let a = graph
            .add_node(sample_node(
                "A",
                0.0,
                0.0,
                vec![PortSpec::input("in", "In", PortType::Dataset, false)],
                vec![PortSpec::output("out", "Out", PortType::Dataset)],
            ))
            .unwrap();
        let b = graph
            .add_node(sample_node(
                "B",
                100.0,
                0.0,
                vec![PortSpec::input("in", "In", PortType::Dataset, false)],
                vec![PortSpec::output("out", "Out", PortType::Dataset)],
            ))
            .unwrap();

        graph.connect(a, "out", b, "in").unwrap();
        let cyclic = graph.connect(b, "out", a, "in");
        assert!(matches!(cyclic, Err(OkureError::CanvasCycle(2))));
        // Graph must remain acyclic after rejected edge.
        assert_eq!(graph.edges.len(), 1);
    }
}
