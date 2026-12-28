use std::collections::HashSet;

use okure_canvas::{CanvasGraph, EdgeId, NodeId, NodeSpec, PortDirection, PortSpec, PortType};
use okure_core::error::{OkureError, OkureResult};

/// Minimum allowed canvas zoom factor (25%).
pub const MIN_ZOOM: f32 = 0.25;
/// Maximum allowed canvas zoom factor (250%).
pub const MAX_ZOOM: f32 = 2.5;
/// Default world-space width of a node card.
pub const DEFAULT_NODE_WIDTH: f32 = 272.0;
/// World-space height of the node header strip.
pub const NODE_HEADER_HEIGHT: f32 = 38.0;
/// World-space vertical spacing per port row.
pub const PORT_ROW_HEIGHT: f32 = 24.0;
/// World-space vertical height per inline parameter row inside a node card.
pub const PARAM_ROW_HEIGHT: f32 = 26.0;
/// World-space vertical padding above/below the inline parameter section.
pub const PARAM_SECTION_GAP: f32 = 8.0;
/// Maximum number of inline parameter rows shown before showing a "+N more" toggle.
pub const MAX_COLLAPSED_PARAMS: usize = 4;
/// World-space height of the "+N more" / "Show less" expand row.
pub const EXPAND_ROW_HEIGHT: f32 = 22.0;
/// World-space height reserved for live execution preview / error output strip (shown when active).
pub const NODE_PREVIEW_HEIGHT: f32 = 28.0;
/// World-space bottom padding inside a node card.
pub const NODE_BOTTOM_PADDING: f32 = 10.0;
/// Minimum zoom at which inline parameter widgets become directly clickable.
pub const MIN_INLINE_PARAM_ZOOM: f32 = 0.55;
/// Horizontal split ratio (0..1) where the inline parameter value pill starts inside a node card.
pub const PARAM_VALUE_SPLIT: f32 = 0.44;
/// World-space visual radius of a port circle.
pub const PORT_DRAW_RADIUS_WORLD: f32 = 5.0;
/// World-space base hit-testing radius around a port anchor.
pub const PORT_HIT_RADIUS_WORLD: f32 = 13.0;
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

/// Interactive action corresponding to a direct click inside an inline node parameter row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamWidgetAction {
    RunNode,
    ToggleBool,
    OpenEnumMenu,
    StepMinus,
    StepPlus,
    EditText,
    BrowsePath { is_save: bool },
    ToggleExpand,
}

/// Hit-test result for an interactive inline parameter widget inside a node block.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamHit {
    pub node_id: NodeId,
    pub key: String,
    pub action: ParamWidgetAction,
    /// Canvas-local screen rectangle `[x, y, width, height]` of the parameter value pill.
    pub value_rect_screen: [f32; 4],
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
        self.fit_to_graph_expanded(graph, &HashSet::new(), viewport_size, padding);
    }

    /// Fits and centers all nodes of `graph` accounting for expanded inline parameter blocks.
    pub fn fit_to_graph_expanded(
        &mut self,
        graph: &CanvasGraph,
        expanded_nodes: &HashSet<NodeId>,
        viewport_size: [f32; 2],
        padding: f32,
    ) {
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
            let rect = node_bounds_world_expanded(node, expanded_nodes.contains(&node.id));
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
        self.hit_test_node_expanded(graph, &HashSet::new(), screen_pos)
    }

    /// Returns the topmost node under `screen_pos`, accounting for expanded parameter blocks.
    pub fn hit_test_node_expanded(
        &self,
        graph: &CanvasGraph,
        expanded_nodes: &HashSet<NodeId>,
        screen_pos: [f32; 2],
    ) -> Option<NodeId> {
        let world = self.screen_to_world(screen_pos);
        graph
            .nodes
            .iter()
            .rev()
            .find(|node| {
                node_bounds_world_expanded(node, expanded_nodes.contains(&node.id)).contains(world)
            })
            .map(|node| node.id)
    }

    /// Hit-tests interactive inline parameter controls inside node blocks at `screen_pos`.
    pub fn hit_test_param(
        &self,
        graph: &CanvasGraph,
        expanded_nodes: &HashSet<NodeId>,
        screen_pos: [f32; 2],
    ) -> Option<ParamHit> {
        if self.zoom < MIN_INLINE_PARAM_ZOOM {
            return None;
        }
        let world = self.screen_to_world(screen_pos);
        for node in graph.nodes.iter().rev() {
            let expanded = expanded_nodes.contains(&node.id);
            let card = node_bounds_world_expanded(node, expanded);
            if !card.contains(world) {
                continue;
            }

            let run_rect = node_header_run_rect_world(node);
            if run_rect.contains(world) {
                let tl = self.world_to_screen([run_rect.x, run_rect.y]);
                let br = self.world_to_screen([run_rect.right(), run_rect.bottom()]);
                return Some(ParamHit {
                    node_id: node.id,
                    key: "__run__".to_string(),
                    action: ParamWidgetAction::RunNode,
                    value_rect_screen: [
                        tl[0],
                        tl[1],
                        (br[0] - tl[0]).max(1.0),
                        (br[1] - tl[1]).max(1.0),
                    ],
                });
            }

            if let Some(toggle_rect) = expand_toggle_rect_world(node, expanded)
                && toggle_rect.contains(world)
            {
                let tl = self.world_to_screen([toggle_rect.x, toggle_rect.y]);
                let br = self.world_to_screen([toggle_rect.right(), toggle_rect.bottom()]);
                return Some(ParamHit {
                    node_id: node.id,
                    key: String::new(),
                    action: ParamWidgetAction::ToggleExpand,
                    value_rect_screen: [
                        tl[0],
                        tl[1],
                        (br[0] - tl[0]).max(1.0),
                        (br[1] - tl[1]).max(1.0),
                    ],
                });
            }

            let (visible_keys, _) = visible_param_keys(node, expanded);
            for (row_idx, key) in visible_keys.iter().enumerate() {
                let value_rect = param_value_rect_world(node, row_idx);
                if !value_rect.contains(world) {
                    continue;
                }
                let Some(val) = node.params.get(key) else {
                    continue;
                };
                let tl = self.world_to_screen([value_rect.x, value_rect.y]);
                let br = self.world_to_screen([value_rect.right(), value_rect.bottom()]);
                let value_rect_screen = [
                    tl[0],
                    tl[1],
                    (br[0] - tl[0]).max(1.0),
                    (br[1] - tl[1]).max(1.0),
                ];

                let action = if val.is_boolean() {
                    ParamWidgetAction::ToggleBool
                } else if !param_enum_choices(&node.kind, key).is_empty() {
                    ParamWidgetAction::OpenEnumMenu
                } else if val.is_number() {
                    let step_w = 18.0_f32.min(value_rect.width * 0.25);
                    if world[0] <= value_rect.x + step_w {
                        ParamWidgetAction::StepMinus
                    } else if world[0] >= value_rect.right() - step_w {
                        ParamWidgetAction::StepPlus
                    } else {
                        ParamWidgetAction::EditText
                    }
                } else if is_path_param_key(key) {
                    let browse_w = 20.0_f32.min(value_rect.width * 0.28);
                    if world[0] >= value_rect.right() - browse_w {
                        ParamWidgetAction::BrowsePath {
                            is_save: key == "output_path",
                        }
                    } else {
                        ParamWidgetAction::EditText
                    }
                } else {
                    ParamWidgetAction::EditText
                };

                return Some(ParamHit {
                    node_id: node.id,
                    key: key.clone(),
                    action,
                    value_rect_screen,
                });
            }

            // Cursor is inside this topmost card, so don't pierce through to cards underneath.
            return None;
        }
        None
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

    /// Returns the closest Bezier edge within `threshold_px` screen pixels of `screen_pos`.
    pub fn hit_test_edge(
        &self,
        graph: &CanvasGraph,
        screen_pos: [f32; 2],
        threshold_px: f32,
    ) -> Option<EdgeId> {
        let max_dist_sq = threshold_px * threshold_px;
        let mut best: Option<(f32, EdgeId)> = None;

        for edge in &graph.edges {
            let Some(src_node) = graph.node(edge.from_node) else {
                continue;
            };
            let Some(dst_node) = graph.node(edge.to_node) else {
                continue;
            };
            let Some((start_world, _)) =
                find_port_anchor_world(src_node, PortDirection::Output, &edge.from_port)
            else {
                continue;
            };
            let Some((end_world, _)) =
                find_port_anchor_world(dst_node, PortDirection::Input, &edge.to_port)
            else {
                continue;
            };

            let (ctrl_a_world, ctrl_b_world) = bezier_control_points(start_world, end_world);
            let p0 = self.world_to_screen(start_world);
            let p1 = self.world_to_screen(ctrl_a_world);
            let p2 = self.world_to_screen(ctrl_b_world);
            let p3 = self.world_to_screen(end_world);

            let mut prev = p0;
            const STEPS: usize = 16;
            for step in 1..=STEPS {
                let t = (step as f32) / (STEPS as f32);
                let cur = eval_cubic_bezier(p0, p1, p2, p3, t);
                let dist_sq = point_to_segment_dist_sq(screen_pos, prev, cur);
                if dist_sq <= max_dist_sq
                    && best.as_ref().is_none_or(|(best_sq, _)| dist_sq < *best_sq)
                {
                    best = Some((dist_sq, edge.id));
                }
                prev = cur;
            }
        }

        best.map(|(_, id)| id)
    }

    /// Returns all nodes whose screen bounding boxes intersect the screen rectangle `[x0, y0, x1, y1]`.
    pub fn nodes_in_screen_rect(&self, graph: &CanvasGraph, rect_screen: [f32; 4]) -> Vec<NodeId> {
        self.nodes_in_screen_rect_expanded(graph, &HashSet::new(), rect_screen)
    }

    /// Returns all nodes intersecting `rect_screen`, accounting for expanded parameter blocks.
    pub fn nodes_in_screen_rect_expanded(
        &self,
        graph: &CanvasGraph,
        expanded_nodes: &HashSet<NodeId>,
        rect_screen: [f32; 4],
    ) -> Vec<NodeId> {
        let min_x = rect_screen[0].min(rect_screen[2]);
        let max_x = rect_screen[0].max(rect_screen[2]);
        let min_y = rect_screen[1].min(rect_screen[3]);
        let max_y = rect_screen[1].max(rect_screen[3]);

        graph
            .nodes
            .iter()
            .filter_map(|node| {
                let world = node_bounds_world_expanded(node, expanded_nodes.contains(&node.id));
                let tl = self.world_to_screen([world.x, world.y]);
                let br = self.world_to_screen([world.right(), world.bottom()]);
                let intersects =
                    br[0] >= min_x && tl[0] <= max_x && br[1] >= min_y && tl[1] <= max_y;
                intersects.then_some(node.id)
            })
            .collect()
    }
}

/// Snaps a world-space `[x, y]` coordinate to the nearest `grid_step` multiple.
pub fn snap_world_pos(pos: [f32; 2], grid_step: f32) -> [f32; 2] {
    if !grid_step.is_finite() || grid_step <= 0.0 {
        return pos;
    }
    [
        (pos[0] / grid_step).round() * grid_step,
        (pos[1] / grid_step).round() * grid_step,
    ]
}

fn eval_cubic_bezier(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    let tt = t * t;
    let uu = u * u;
    let uuu = uu * u;
    let ttt = tt * t;
    [
        uuu * p0[0] + 3.0 * uu * t * p1[0] + 3.0 * u * tt * p2[0] + ttt * p3[0],
        uuu * p0[1] + 3.0 * uu * t * p1[1] + 3.0 * u * tt * p2[1] + ttt * p3[1],
    ]
}

fn point_to_segment_dist_sq(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-6 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return dx * dx + dy * dy;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let proj_x = a[0] + t * abx;
    let proj_y = a[1] + t * aby;
    let dx = p[0] - proj_x;
    let dy = p[1] - proj_y;
    dx * dx + dy * dy
}

/// Returns `[width, height]` of `node` in world space (collapsed parameter view).
pub fn node_size_world(node: &NodeSpec) -> [f32; 2] {
    node_size_world_expanded(node, false)
}

/// Returns `[width, height]` of `node` in world space, including inline parameter rows.
pub fn node_size_world_expanded(node: &NodeSpec, expanded: bool) -> [f32; 2] {
    node_size_world_with_footer(node, expanded, false)
}

/// Returns `[width, height]` of `node` in world space, optionally reserving space for live output.
pub fn node_size_world_with_footer(node: &NodeSpec, expanded: bool, has_footer: bool) -> [f32; 2] {
    let port_rows = node.inputs.len().max(node.outputs.len()).max(1);
    let (visible, hidden) = visible_param_keys(node, expanded);
    let params_h = if visible.is_empty() {
        0.0
    } else {
        PARAM_SECTION_GAP + (visible.len() as f32) * PARAM_ROW_HEIGHT + PARAM_SECTION_GAP * 0.5
    };
    let expand_h = if hidden > 0 || (expanded && node.params.len() > MAX_COLLAPSED_PARAMS) {
        EXPAND_ROW_HEIGHT
    } else {
        0.0
    };
    let footer_h = if has_footer { NODE_PREVIEW_HEIGHT } else { 0.0 };
    let height = NODE_HEADER_HEIGHT
        + (port_rows as f32) * PORT_ROW_HEIGHT
        + params_h
        + expand_h
        + footer_h
        + NODE_BOTTOM_PADDING;
    [DEFAULT_NODE_WIDTH, height]
}

/// Returns the world-space bounding [`WorldRect`] for `node` (collapsed parameter view).
pub fn node_bounds_world(node: &NodeSpec) -> WorldRect {
    node_bounds_world_expanded(node, false)
}

/// Returns the world-space bounding [`WorldRect`] for `node`, accounting for expansion state.
pub fn node_bounds_world_expanded(node: &NodeSpec, expanded: bool) -> WorldRect {
    node_bounds_world_with_footer(node, expanded, false)
}

/// Returns the world-space bounding [`WorldRect`] for `node`, accounting for expansion and output strip.
pub fn node_bounds_world_with_footer(
    node: &NodeSpec,
    expanded: bool,
    has_footer: bool,
) -> WorldRect {
    let [width, height] = node_size_world_with_footer(node, expanded, has_footer);
    WorldRect {
        x: node.position[0],
        y: node.position[1],
        width,
        height,
    }
}

/// Returns the world-space rectangle for the subtle inline Run button in a node's header.
pub fn node_header_run_rect_world(node: &NodeSpec) -> WorldRect {
    WorldRect {
        x: node.position[0] + DEFAULT_NODE_WIDTH - 46.0,
        y: node.position[1] + 9.0,
        width: 20.0,
        height: 20.0,
    }
}

/// Returns the world-space Y coordinate where the inline parameter section begins.
pub fn param_section_top_world(node: &NodeSpec) -> f32 {
    let port_rows = node.inputs.len().max(node.outputs.len()).max(1);
    node.position[1] + NODE_HEADER_HEIGHT + (port_rows as f32) * PORT_ROW_HEIGHT + PARAM_SECTION_GAP
}

/// Returns the world-space rectangle for inline parameter row `row_index`.
pub fn param_row_rect_world(node: &NodeSpec, row_index: usize) -> WorldRect {
    let y = param_section_top_world(node) + (row_index as f32) * PARAM_ROW_HEIGHT;
    WorldRect {
        x: node.position[0] + 12.0,
        y: y + 1.5,
        width: DEFAULT_NODE_WIDTH - 24.0,
        height: PARAM_ROW_HEIGHT - 3.0,
    }
}

/// Returns the world-space rectangle for the interactive value pill of parameter row `row_index`.
pub fn param_value_rect_world(node: &NodeSpec, row_index: usize) -> WorldRect {
    let row = param_row_rect_world(node, row_index);
    let value_x = row.x + row.width * PARAM_VALUE_SPLIT;
    WorldRect {
        x: value_x,
        y: row.y + 1.0,
        width: (row.right() - value_x).max(28.0),
        height: (row.height - 2.0).max(16.0),
    }
}

/// Returns the world-space rectangle for the "+N more" / "Show less" toggle row, if present.
pub fn expand_toggle_rect_world(node: &NodeSpec, expanded: bool) -> Option<WorldRect> {
    let (visible, hidden) = visible_param_keys(node, expanded);
    if hidden == 0 && !(expanded && node.params.len() > MAX_COLLAPSED_PARAMS) {
        return None;
    }
    let y = param_section_top_world(node)
        + (visible.len() as f32) * PARAM_ROW_HEIGHT
        + PARAM_SECTION_GAP * 0.35;
    Some(WorldRect {
        x: node.position[0] + 12.0,
        y,
        width: DEFAULT_NODE_WIDTH - 24.0,
        height: EXPAND_ROW_HEIGHT - 2.0,
    })
}

/// Returns the world-space Y coordinate where the live execution preview footer begins.
pub fn preview_section_top_world(node: &NodeSpec, expanded: bool) -> f32 {
    let [_, total_h] = node_size_world_with_footer(node, expanded, true);
    node.position[1] + total_h - NODE_PREVIEW_HEIGHT - NODE_BOTTOM_PADDING + 2.0
}

/// Orders parameter keys so primary hyperparameters surface first inside compact node blocks.
pub fn ordered_node_param_keys(node: &NodeSpec) -> Vec<String> {
    let mut keys: Vec<String> = node.params.keys().cloned().collect();
    keys.sort_by_key(|k| (param_display_priority(k), k.clone()));
    keys
}

/// Returns `(visible_keys, hidden_count)` for inline parameter rendering on a node block.
pub fn visible_param_keys(node: &NodeSpec, expanded: bool) -> (Vec<String>, usize) {
    let ordered = ordered_node_param_keys(node);
    if expanded || ordered.len() <= MAX_COLLAPSED_PARAMS {
        (ordered, 0)
    } else {
        let hidden = ordered.len() - MAX_COLLAPSED_PARAMS;
        (
            ordered.into_iter().take(MAX_COLLAPSED_PARAMS).collect(),
            hidden,
        )
    }
}

fn param_display_priority(key: &str) -> u8 {
    match key {
        "path" | "source" | "output_path" => 0,
        "env_kind" | "algorithm" | "quant_type" | "optimizer" | "task" | "synthetic_task" => 1,
        "test_size" | "alpha" | "lr" | "learning_rate" | "learning_rate_init" | "steps"
        | "rank" | "n_components" | "n_clusters" | "n_estimators" | "max_depth" | "C" | "k"
        | "n_neighbors" | "eps" | "hidden_layer_sizes" | "target_column" => 2,
        "batch_size" | "seq_len" | "max_iter" | "episodes" | "gamma" | "kernel" | "activation"
        | "solver" | "with_mean" | "with_std" | "shuffle" | "synthetic_rows"
        | "synthetic_features" => 3,
        "device" | "seed" | "random_state" => 9,
        _ => 5,
    }
}

/// Formats a snake_case parameter key into a clean short display label for node blocks.
pub fn pretty_param_label(key: &str) -> String {
    match key {
        "learning_rate_init" => "LR Init".to_string(),
        "hidden_layer_sizes" => "Hidden Layers".to_string(),
        "synthetic_rows" => "Rows".to_string(),
        "synthetic_features" => "Features".to_string(),
        "synthetic_task" => "Task".to_string(),
        "n_components" => "Components".to_string(),
        "n_clusters" => "Clusters".to_string(),
        "n_estimators" => "Estimators".to_string(),
        "n_neighbors" => "Neighbors".to_string(),
        "output_path" => "Output".to_string(),
        "target_column" => "Target Col".to_string(),
        "target_modules" => "Targets".to_string(),
        "random_state" => "Seed".to_string(),
        "grad_accum_steps" => "Grad Accum".to_string(),
        "tokenizer_path" => "Tokenizer".to_string(),
        _ => key
            .split('_')
            .filter(|s| !s.is_empty())
            .map(|word| {
                let mut chars = word.chars();
                match chars.next() {
                    Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                    None => String::new(),
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
    }
}

/// Returns `true` for parameter keys that accept a filesystem path (enables inline file picker).
pub fn is_path_param_key(key: &str) -> bool {
    matches!(key, "path" | "output_path" | "source" | "tokenizer_path")
}

/// Returns predefined enum choices for known categorical node parameters.
pub fn param_enum_choices(kind: &str, key: &str) -> &'static [&'static str] {
    match (kind, key) {
        (_, "device") => &["cpu", "cuda", "wgpu", "tpu"],
        ("MetricsEval", "task") => &["auto", "regression", "classification"],
        (_, "task") | ("CsvParquetLoader", "synthetic_task") => &["regression", "classification"],
        ("CsvParquetLoader", "format") | ("PretrainedModelLoader", "format") => {
            &["auto", "csv", "parquet"]
        }
        ("QuantizeNode", "quant_type") => &["NF4", "Q4_K", "BF16"],
        ("TrainLoRANode", "optimizer") => &["AdamW8bit", "Muon", "AdamW"],
        ("SequentialNN", "optimizer") | ("ConvNetNode", "optimizer") => &["AdamW", "Adam", "SGD"],
        ("SequentialNN", "norm") => &["layernorm", "rmsnorm", "none"],
        ("SequentialNN", "activation") => &["gelu", "relu", "silu", "tanh", "sigmoid"],
        ("RecurrentNetNode", "rnn_kind") => &["GRU", "LSTM", "RNN"],
        ("RlEnvNode", "env_kind") => &["CartPole", "Pendulum", "GridWorld"],
        ("RlAgentNode", "algorithm") => &[
            "PPO",
            "DQN",
            "DoubleDQN",
            "DuelingDQN",
            "A2C",
            "REINFORCE",
            "SAC",
            "TD3",
        ],
        ("RlTabularAgentNode", "algorithm") => &["QLearning", "SARSA", "ExpectedSARSA"],
        ("RlBanditNode", "bandit_algorithm") => &["UCB1", "EpsilonGreedy", "ThompsonSampling"],
        ("RlBanditNode", "reward_type") => &["bernoulli", "gaussian"],
        ("ResoHDRegressor", "loss") => &["huber", "mse"],
        ("TweedieRegressor", "link") => &["auto", "identity", "log"],
        ("SpectralClustering", "affinity") => &["rbf", "nearest_neighbors"],
        ("SplineTransformer", "knots") => &["uniform", "quantile"],
        ("SplineTransformer", "extrapolation") => &["constant", "linear", "periodic", "continue"],
        ("MissingIndicator", "features") => &["all", "missing-only"],
        (_, "kernel") => &["rbf", "linear", "poly"],
        (_, "activation") => &["relu", "tanh", "logistic"],
        (_, "solver") => &["adam", "sgd"],
        (_, "norm") => &["l2", "l1", "max"],
        (_, "strategy") => &["mean", "median", "most_frequent"],
        _ => &[],
    }
}

/// Increments or decrements a numeric JSON parameter by a context-aware step size.
pub fn step_numeric_value(val: &serde_json::Value, delta_sign: i32) -> serde_json::Value {
    if let Some(i) = val.as_i64() {
        let step = if i.abs() >= 100 {
            10
        } else if i.abs() >= 20 {
            5
        } else {
            1
        };
        let next = (i + i64::from(delta_sign) * step).max(0);
        return serde_json::json!(next);
    }
    if let Some(f) = val.as_f64() {
        let step = if f.abs() < 0.005 {
            0.0001
        } else if f.abs() < 0.05 {
            0.01
        } else if f.abs() <= 1.0 {
            0.05
        } else if f.abs() >= 10.0 {
            1.0
        } else {
            0.1
        };
        let next = ((f + f64::from(delta_sign) * step) * 100_000.0).round() / 100_000.0;
        let clamped = if f >= 0.0 { next.max(0.0) } else { next };
        return serde_json::json!(clamped);
    }
    val.clone()
}

/// Formats a parameter JSON value into a compact string for inline display or editing.
pub fn format_param_value(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(f) = n.as_f64() {
                if f != 0.0 && f.abs() < 1e-3 {
                    format!("{f:.1e}")
                } else {
                    let s = format!("{f:.4}");
                    s.trim_end_matches('0').trim_end_matches('.').to_string()
                }
            } else {
                n.to_string()
            }
        }
        other => other.to_string(),
    }
}

/// Parses an inline-edited text string back into a typed JSON value matching `previous`.
pub fn parse_inline_param_value(raw: &str, previous: &serde_json::Value) -> serde_json::Value {
    let trimmed = raw.trim();
    match previous {
        serde_json::Value::Bool(_) => match trimmed.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => serde_json::Value::Bool(true),
            "false" | "0" | "no" | "off" => serde_json::Value::Bool(false),
            _ => previous.clone(),
        },
        serde_json::Value::Number(prev_n) => {
            if (prev_n.is_i64() || prev_n.is_u64())
                && let Ok(i) = trimmed.parse::<i64>()
            {
                return serde_json::json!(i);
            }
            if let Ok(f) = trimmed.parse::<f64>()
                && f.is_finite()
            {
                return serde_json::json!(f);
            }
            previous.clone()
        }
        serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) {
                return parsed;
            }
            previous.clone()
        }
        serde_json::Value::String(_) => serde_json::Value::String(raw.to_string()),
        serde_json::Value::Null => serde_json::from_str(trimmed)
            .unwrap_or_else(|_| serde_json::Value::String(raw.to_string())),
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
