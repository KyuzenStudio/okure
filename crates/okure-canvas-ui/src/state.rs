use okure_canvas::{CanvasGraph, EdgeId, NodeId, NodeSpec, PortDirection, PortSpec, PortType};
use okure_core::error::{OkureError, OkureResult};

/// Minimum allowed canvas zoom factor (25%).
pub const MIN_ZOOM: f32 = 0.25;
/// Maximum allowed canvas zoom factor (250%).
pub const MAX_ZOOM: f32 = 2.5;
/// Default world-space width of a node card.
pub const DEFAULT_NODE_WIDTH: f32 = 236.0;
/// World-space height of the node header strip.
pub const NODE_HEADER_HEIGHT: f32 = 34.0;
/// World-space vertical spacing per port row.
pub const PORT_ROW_HEIGHT: f32 = 24.0;
/// World-space height reserved for live preview / parameter summary.
pub const NODE_PREVIEW_HEIGHT: f32 = 38.0;
/// World-space bottom padding inside a node card.
pub const NODE_BOTTOM_PADDING: f32 = 10.0;
/// World-space visual radius of a port circle.
pub const PORT_DRAW_RADIUS_WORLD: f32 = 5.5;
/// World-space base hit-testing radius around a port anchor.
pub const PORT_HIT_RADIUS_WORLD: f32 = 12.0;
/// World-space minor grid spacing.
pub const GRID_SPACING_WORLD: f32 = 24.0;

/// Axis-aligned rectangle in world coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl WorldRect {
    /// Right edge X coordinate in world space.
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    /// Bottom edge Y coordinate in world space.
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    /// Center `[x, y]` in world space.
    pub fn center(self) -> [f32; 2] {
        [self.x + self.width * 0.5, self.y + self.height * 0.5]
    }

    /// Returns `true` if `point` lies within `[x, right] x [y, bottom]`.
    pub fn contains(self, point: [f32; 2]) -> bool {
        point[0] >= self.x
            && point[0] <= self.right()
            && point[1] >= self.y
            && point[1] <= self.bottom()
    }
}

/// Hit-test result for a node input or output port.
#[derive(Debug, Clone, PartialEq)]
pub struct PortHit {
    pub node_id: NodeId,
    pub port_id: String,
    pub direction: PortDirection,
    pub port_type: PortType,
    pub anchor_world: [f32; 2],
}

/// Interactive drag state when wiring an output port toward an input port.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingWire {
    pub from_node: NodeId,
    pub from_port: String,
    pub port_type: PortType,
    pub start_world: [f32; 2],
    pub cursor_world: [f32; 2],
    pub hovered_target: Option<PortHit>,
    pub is_compatible: bool,
}

impl PendingWire {
    /// Creates a new [`PendingWire`] starting from an output port anchor.
    pub fn new(
        from_node: NodeId,
        from_port: impl Into<String>,
        port_type: PortType,
        start_world: [f32; 2],
    ) -> Self {
        Self {
            from_node,
            from_port: from_port.into(),
            port_type,
            start_world,
            cursor_world: start_world,
            hovered_target: None,
            is_compatible: false,
        }
    }

    /// Validates whether connecting `(from_node, from_port) -> (to_node, to_port)`
    /// satisfies all [`CanvasGraph::connect`] invariants (type match, no self-loop, no duplicate, acyclic).
    pub fn can_connect(
        graph: &CanvasGraph,
        from_node: NodeId,
        from_port: &str,
        to_node: NodeId,
        to_port: &str,
    ) -> bool {
        let mut scratch = graph.clone();
        scratch
            .connect(from_node, from_port, to_node, to_port)
            .is_ok()
    }

    /// Updates cursor position and evaluates compatibility with any port under the cursor.
    pub fn update_cursor(
        &mut self,
        graph: &CanvasGraph,
        viewport: &CanvasViewportState,
        screen_pos: [f32; 2],
    ) {
        self.cursor_world = viewport.screen_to_world(screen_pos);
        if let Some(hit) = viewport.hit_test_port(graph, screen_pos)
            && hit.direction == PortDirection::Input
        {
            let valid = Self::can_connect(
                graph,
                self.from_node,
                &self.from_port,
                hit.node_id,
                &hit.port_id,
            );
            self.is_compatible = valid;
            self.hovered_target = Some(hit);
            return;
        }
        self.hovered_target = None;
        self.is_compatible = false;
    }

    /// Commits the wire into `graph` if a compatible input port is hovered.
    pub fn commit(&self, graph: &mut CanvasGraph) -> OkureResult<EdgeId> {
        let target = self.hovered_target.as_ref().ok_or_else(|| {
            OkureError::CanvasValidation("No target input port under cursor".to_string())
        })?;
        if target.direction != PortDirection::Input {
            return Err(OkureError::CanvasValidation(
                "Target port must be an input port".to_string(),
            ));
        }
        graph.connect(
            self.from_node,
            self.from_port.clone(),
            target.node_id,
            target.port_id.clone(),
        )
    }
}

/// Pure-Rust pan/zoom viewport state and coordinate/geometry helpers for the node canvas.
///
/// Screen coordinates are canvas-local logical pixels relative to the canvas viewport origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanvasViewportState {
    pub pan: [f32; 2],
    pub zoom: f32,
}

impl Default for CanvasViewportState {
    fn default() -> Self {
        Self::new()
    }
}

impl CanvasViewportState {
    /// Creates a default viewport centered near the top-left origin at 100% zoom.
    pub const fn new() -> Self {
        Self {
            pan: [40.0, 40.0],
            zoom: 1.0,
        }
    }

    /// Sets zoom clamped to `0.25..=2.5`.
    pub fn set_zoom(&mut self, zoom: f32) {
        if zoom.is_finite() {
            self.zoom = zoom.clamp(MIN_ZOOM, MAX_ZOOM);
        }
    }

    /// Integer zoom percentage readout (e.g. `100` for `1.0`).
    pub fn zoom_percent(&self) -> u32 {
        (self.zoom * 100.0).round().max(1.0) as u32
    }

    /// Converts canvas-local screen coordinates to world coordinates.
    pub fn screen_to_world(&self, screen: [f32; 2]) -> [f32; 2] {
        [
            (screen[0] - self.pan[0]) / self.zoom,
            (screen[1] - self.pan[1]) / self.zoom,
        ]
    }

    /// Converts world coordinates to canvas-local screen coordinates.
    pub fn world_to_screen(&self, world: [f32; 2]) -> [f32; 2] {
        [
            world[0] * self.zoom + self.pan[0],
            world[1] * self.zoom + self.pan[1],
        ]
    }

    /// Adjusts zoom by `factor` while keeping the world point under `screen_anchor` stationary.
    pub fn zoom_at_point(&mut self, screen_anchor: [f32; 2], factor: f32) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let world_before = self.screen_to_world(screen_anchor);
        let next_zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        self.zoom = next_zoom;
        self.pan = [
            screen_anchor[0] - world_before[0] * next_zoom,
            screen_anchor[1] - world_before[1] * next_zoom,
        ];
    }

    /// Pans the viewport by a screen-space delta `[dx, dy]`.
    pub fn pan_by(&mut self, delta_screen: [f32; 2]) {
        if delta_screen[0].is_finite() && delta_screen[1].is_finite() {
            self.pan[0] += delta_screen[0];
            self.pan[1] += delta_screen[1];
        }
    }

    /// Fits and centers all nodes of `graph` inside `viewport_size` with `padding` pixels on each side.
    pub fn fit_to_graph(&mut self, graph: &CanvasGraph, viewport_size: [f32; 2], padding: f32) {
        if graph.nodes.is_empty()
            || !viewport_size[0].is_finite()
            || !viewport_size[1].is_finite()
            || viewport_size[0] <= 1.0
            || viewport_size[1] <= 1.0
        {
            *self = Self::new();
            return;
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for node in &graph.nodes {
            let rect = node_bounds_world(node);
            min_x = min_x.min(rect.x);
            min_y = min_y.min(rect.y);
            max_x = max_x.max(rect.right());
            max_y = max_y.max(rect.bottom());
        }

        let world_w = (max_x - min_x).max(1.0);
        let world_h = (max_y - min_y).max(1.0);
        let pad = padding.max(0.0);
        let avail_w = (viewport_size[0] - pad * 2.0).max(32.0);
        let avail_h = (viewport_size[1] - pad * 2.0).max(32.0);

        let zoom_x = avail_w / world_w;
        let zoom_y = avail_h / world_h;
        let next_zoom = zoom_x.min(zoom_y).clamp(MIN_ZOOM, MAX_ZOOM);

        let world_center = [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5];
        self.zoom = next_zoom;
        self.pan = [
            viewport_size[0] * 0.5 - world_center[0] * next_zoom,
            viewport_size[1] * 0.5 - world_center[1] * next_zoom,
        ];
    }

    /// Returns the topmost node under `screen_pos`, if any.
    pub fn hit_test_node(&self, graph: &CanvasGraph, screen_pos: [f32; 2]) -> Option<NodeId> {
        let world = self.screen_to_world(screen_pos);
        graph
            .nodes
            .iter()
            .rev()
            .find(|node| node_bounds_world(node).contains(world))
            .map(|node| node.id)
    }

    /// Returns the closest port anchor within hit radius of `screen_pos`, checking topmost nodes first.
    pub fn hit_test_port(&self, graph: &CanvasGraph, screen_pos: [f32; 2]) -> Option<PortHit> {
        let world = self.screen_to_world(screen_pos);
        let hit_radius = PORT_HIT_RADIUS_WORLD.max(10.0 / self.zoom);
        let max_dist_sq = hit_radius * hit_radius;

        let mut best: Option<(f32, PortHit)> = None;

        for node in graph.nodes.iter().rev() {
            for (idx, port) in node.outputs.iter().enumerate() {
                if let Some(anchor) = output_port_anchor_world(node, idx) {
                    let dx = world[0] - anchor[0];
                    let dy = world[1] - anchor[1];
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq <= max_dist_sq
                        && best.as_ref().is_none_or(|(best_sq, _)| dist_sq < *best_sq)
                    {
                        best = Some((
                            dist_sq,
                            PortHit {
                                node_id: node.id,
                                port_id: port.id.clone(),
                                direction: PortDirection::Output,
                                port_type: port.port_type,
                                anchor_world: anchor,
                            },
                        ));
                    }
                }
            }

            for (idx, port) in node.inputs.iter().enumerate() {
                if let Some(anchor) = input_port_anchor_world(node, idx) {
                    let dx = world[0] - anchor[0];
                    let dy = world[1] - anchor[1];
                    let dist_sq = dx * dx + dy * dy;
                    if dist_sq <= max_dist_sq
                        && best.as_ref().is_none_or(|(best_sq, _)| dist_sq < *best_sq)
                    {
                        best = Some((
                            dist_sq,
                            PortHit {
                                node_id: node.id,
                                port_id: port.id.clone(),
                                direction: PortDirection::Input,
                                port_type: port.port_type,
                                anchor_world: anchor,
                            },
                        ));
                    }
                }
            }
        }

        best.map(|(_, hit)| hit)
    }
}

/// Returns `[width, height]` of `node` in world space.
pub fn node_size_world(node: &NodeSpec) -> [f32; 2] {
    let port_rows = node.inputs.len().max(node.outputs.len()).max(1);
    let height = NODE_HEADER_HEIGHT
        + (port_rows as f32) * PORT_ROW_HEIGHT
        + NODE_PREVIEW_HEIGHT
        + NODE_BOTTOM_PADDING;
    [DEFAULT_NODE_WIDTH, height]
}

/// Returns the world-space bounding [`WorldRect`] for `node`.
pub fn node_bounds_world(node: &NodeSpec) -> WorldRect {
    let [width, height] = node_size_world(node);
    WorldRect {
        x: node.position[0],
        y: node.position[1],
        width,
        height,
    }
}

/// Returns the world-space anchor `[x, y]` of input port `port_index` on `node`.
pub fn input_port_anchor_world(node: &NodeSpec, port_index: usize) -> Option<[f32; 2]> {
    if port_index >= node.inputs.len() {
        return None;
    }
    Some([
        node.position[0],
        node.position[1] + NODE_HEADER_HEIGHT + (port_index as f32 + 0.5) * PORT_ROW_HEIGHT,
    ])
}

/// Returns the world-space anchor `[x, y]` of output port `port_index` on `node`.
pub fn output_port_anchor_world(node: &NodeSpec, port_index: usize) -> Option<[f32; 2]> {
    if port_index >= node.outputs.len() {
        return None;
    }
    Some([
        node.position[0] + DEFAULT_NODE_WIDTH,
        node.position[1] + NODE_HEADER_HEIGHT + (port_index as f32 + 0.5) * PORT_ROW_HEIGHT,
    ])
}

/// Looks up a port's world-space anchor and [`PortSpec`] by direction and port id.
pub fn find_port_anchor_world<'a>(
    node: &'a NodeSpec,
    direction: PortDirection,
    port_id: &str,
) -> Option<([f32; 2], &'a PortSpec)> {
    match direction {
        PortDirection::Input => node
            .inputs
            .iter()
            .enumerate()
            .find(|(_, p)| p.id == port_id)
            .and_then(|(idx, p)| input_port_anchor_world(node, idx).map(|pt| (pt, p))),
        PortDirection::Output => node
            .outputs
            .iter()
            .enumerate()
            .find(|(_, p)| p.id == port_id)
            .and_then(|(idx, p)| output_port_anchor_world(node, idx).map(|pt| (pt, p))),
    }
}

/// Computes horizontal cubic Bezier control points `(ctrl_a, ctrl_b)` between `start` and `end`.
pub fn bezier_control_points(start: [f32; 2], end: [f32; 2]) -> ([f32; 2], [f32; 2]) {
    let dx = ((end[0] - start[0]).abs() * 0.5).max(48.0);
    ([start[0] + dx, start[1]], [end[0] - dx, end[1]])
}
