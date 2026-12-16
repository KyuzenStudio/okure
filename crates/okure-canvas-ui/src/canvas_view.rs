use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use gpui_kit::component::ActiveTheme;
use gpui_kit::component::StyledExt;
use gpui_kit::component::label::Label;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    App, BorderStyle, Bounds, Context, Corners, Edges, EventEmitter, FocusHandle, Focusable, Font,
    Hsla, InteractiveElement, IntoElement, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, PinchEvent, Pixels, Point, Render,
    ScrollDelta, ScrollEvent, ShapedLine, SharedString, StatefulInteractiveElement, Styled,
    TextAlign, TextRun, Window, anchored, canvas, div, fill, hsla, point, px, quad, size,
};
use okure_canvas::{
    CanvasExecEvent, CanvasGraph, CodegenTarget, NodeCatalog, NodeId, NodePreview, NodeSpec,
    NodeStatus, NodeTemplate, PortDirection, PortType, PreflightEstimator, PreflightReport,
    WarningSeverity,
};

use crate::colors::{CanvasPalette, category_accent, port_color, status_color};
use crate::state::{
    CanvasViewportState, DEFAULT_NODE_WIDTH, GRID_SPACING_WORLD, NODE_HEADER_HEIGHT,
    NODE_PREVIEW_HEIGHT, PORT_DRAW_RADIUS_WORLD, PORT_ROW_HEIGHT, PendingWire,
    bezier_control_points, find_port_anchor_world, input_port_anchor_world, node_bounds_world,
    output_port_anchor_world,
};

/// Minimum on-screen grid spacing in pixels before LOD doubles world step size.
const MIN_GRID_STEP_PX: f32 = 24.0;
const MAX_SHAPED_TEXT_CACHE_ENTRIES: usize = 512;

/// Events emitted by [`CanvasView`] for the host application (`okure-app`).
#[derive(Debug, Clone)]
pub enum CanvasViewEvent {
    RunNativeRequested(CanvasGraph),
    StopRequested,
    ExportNotebookRequested(CanvasGraph, CodegenTarget),
    RunKaggleOvernightRequested(CanvasGraph),
    SelectionChanged(Option<NodeId>),
    GraphChanged(CanvasGraph),
}

#[derive(Debug, Clone)]
enum DragMode {
    Pan {
        last_screen: [f32; 2],
    },
    MoveNode {
        node_id: NodeId,
        last_world: [f32; 2],
        moved: bool,
    },
    Wire(PendingWire),
}

/// Shared scene state stored in `Rc<RefCell<_>>` so `render()` avoids cloning the graph every frame.
struct CanvasSceneData {
    graph: CanvasGraph,
    node_statuses: HashMap<NodeId, NodeStatus>,
    node_previews: HashMap<NodeId, NodePreview>,
    node_messages: HashMap<NodeId, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TextCacheKey {
    text: String,
    half_px_size: u16,
    packed_rgba: u32,
}

#[derive(Default)]
struct ShapedLineCache {
    entries: HashMap<TextCacheKey, ShapedLine>,
}

impl ShapedLineCache {
    fn get_or_shape(
        &mut self,
        text: &str,
        font_size: f32,
        color: Hsla,
        font: &Font,
        window: &mut Window,
    ) -> ShapedLine {
        let half_px_size = quantize_font_half_px(font_size);
        let packed_rgba = pack_hsla(color);
        let key = TextCacheKey {
            text: text.to_string(),
            half_px_size,
            packed_rgba,
        };
        if let Some(cached) = self.entries.get(&key) {
            return cached.clone();
        }
        if self.entries.len() >= MAX_SHAPED_TEXT_CACHE_ENTRIES {
            self.entries.clear();
        }
        let clean = text.replace(['\n', '\r'], " ");
        let run = TextRun {
            len: clean.len(),
            font: font.clone(),
            color,
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let quantized_px = (f32::from(half_px_size)) * 0.5;
        let shaped = window.text_system().shape_line(
            SharedString::from(clean),
            px(quantized_px),
            &[run],
            None,
        );
        self.entries.insert(key, shaped.clone());
        shaped
    }
}

/// Interactive 120 FPS GPUI pan/zoom Bezier node canvas and compact top execution bar.
pub struct CanvasView {
    focus_handle: FocusHandle,
    scene: Rc<RefCell<CanvasSceneData>>,
    text_cache: Rc<RefCell<ShapedLineCache>>,
    viewport: CanvasViewportState,
    selected_node: Option<NodeId>,
    preflight: PreflightReport,
    is_running: bool,
    export_target: CodegenTarget,
    export_menu_open: bool,
    drag_mode: Option<DragMode>,
    right_press_screen: Option<[f32; 2]>,
    context_menu_pos: Option<[f32; 2]>,
    context_menu_group: Option<String>,
    canvas_bounds: Rc<Cell<Bounds<Pixels>>>,
    needs_initial_fit: bool,
}

impl EventEmitter<CanvasViewEvent> for CanvasView {}

impl Focusable for CanvasView {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl CanvasView {
    /// Creates a new [`CanvasView`] initialized with `graph` and live pre-flight estimation.
    pub fn new(graph: CanvasGraph, cx: &mut Context<Self>) -> Self {
        let preflight = estimate_preflight_safe(&graph);
        Self {
            focus_handle: cx.focus_handle(),
            scene: Rc::new(RefCell::new(CanvasSceneData {
                graph,
                node_statuses: HashMap::new(),
                node_previews: HashMap::new(),
                node_messages: HashMap::new(),
            })),
            text_cache: Rc::new(RefCell::new(ShapedLineCache::default())),
            viewport: CanvasViewportState::new(),
            selected_node: None,
            preflight,
            is_running: false,
            export_target: CodegenTarget::PythonLocal,
            export_menu_open: false,
            drag_mode: None,
            right_press_screen: None,
            context_menu_pos: None,
            context_menu_group: None,
            canvas_bounds: Rc::new(Cell::new(Bounds::default())),
            needs_initial_fit: true,
        }
    }

    /// Returns a cloned snapshot of the current [`CanvasGraph`].
    pub fn graph(&self) -> CanvasGraph {
        self.scene.borrow().graph.clone()
    }

    /// Runs a closure with immutable access to the underlying [`CanvasGraph`].
    pub fn with_graph<R>(&self, f: impl FnOnce(&CanvasGraph) -> R) -> R {
        let guard = self.scene.borrow();
        f(&guard.graph)
    }

    /// Replaces the active [`CanvasGraph`], resets runtime previews/statuses, and refreshes pre-flight.
    pub fn set_graph(&mut self, graph: CanvasGraph, cx: &mut Context<Self>) {
        let emitted = {
            let mut scene = self.scene.borrow_mut();
            scene.graph = graph;
            scene.node_statuses.clear();
            scene.node_previews.clear();
            scene.node_messages.clear();
            scene.graph.clone()
        };
        self.selected_node = None;
        self.drag_mode = None;
        self.needs_initial_fit = true;
        self.refresh_preflight();
        cx.emit(CanvasViewEvent::SelectionChanged(None));
        cx.emit(CanvasViewEvent::GraphChanged(emitted));
        cx.notify();
    }

    /// Instantiates a node from `template` near the viewport center and selects it.
    pub fn add_node_from_template(&mut self, template: &NodeTemplate, cx: &mut Context<Self>) {
        let bounds = self.canvas_bounds.get();
        let center_screen = [
            f32::from(bounds.size.width).max(640.0) * 0.5,
            f32::from(bounds.size.height).max(400.0) * 0.5,
        ];
        self.add_node_at_screen(template, center_screen, true, cx);
    }

    fn add_node_at_screen(
        &mut self,
        template: &NodeTemplate,
        screen: [f32; 2],
        staggered: bool,
        cx: &mut Context<Self>,
    ) {
        let target_world = self.viewport.screen_to_world(screen);

        let added = {
            let mut scene = self.scene.borrow_mut();
            let stagger = if staggered {
                ((scene.graph.nodes.len() % 5) as f32) * 26.0
            } else {
                0.0
            };
            let pos = [
                target_world[0] - DEFAULT_NODE_WIDTH * 0.5 + stagger,
                target_world[1] - 40.0 + stagger,
            ];
            let node = template.instantiate(pos);
            let node_id = node.id;
            if scene.graph.add_node(node).is_ok() {
                scene.node_statuses.insert(node_id, NodeStatus::Idle);
                Some((node_id, scene.graph.clone()))
            } else {
                None
            }
        };

        if let Some((node_id, emitted)) = added {
            self.selected_node = Some(node_id);
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::SelectionChanged(Some(node_id)));
            cx.emit(CanvasViewEvent::GraphChanged(emitted));
            cx.notify();
        }
    }

    /// Updates a parameter on node `id`, recomputes pre-flight estimates, and notifies listeners.
    pub fn update_node_param(
        &mut self,
        id: NodeId,
        key: &str,
        val: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        let emitted = {
            let mut scene = self.scene.borrow_mut();
            if let Some(node) = scene.graph.node_mut(id) {
                node.params.insert(key.to_string(), val);
                Some(scene.graph.clone())
            } else {
                None
            }
        };
        if let Some(graph_copy) = emitted {
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::GraphChanged(graph_copy));
            cx.notify();
        }
    }

    /// Applies a streaming [`CanvasExecEvent`] from `NativeCanvasExecutor`.
    pub fn apply_exec_event(&mut self, event: CanvasExecEvent, cx: &mut Context<Self>) {
        {
            let mut scene = self.scene.borrow_mut();
            scene.node_statuses.insert(event.node_id, event.status);
            if let Some(preview) = event.preview {
                scene.node_previews.insert(event.node_id, preview);
            }
            if let Some(msg) = event.message {
                scene.node_messages.insert(event.node_id, msg);
            } else if event.status == NodeStatus::Done {
                scene.node_messages.remove(&event.node_id);
            }
        }
        cx.notify();
    }

    /// Updates the running state controlling the `"Run Native"` / `"Stop"` toolbar button.
    pub fn set_running(&mut self, running: bool, cx: &mut Context<Self>) {
        self.is_running = running;
        if running {
            self.scene.borrow_mut().node_messages.clear();
        }
        cx.notify();
    }

    /// Returns the latest static [`PreflightReport`] for the active graph.
    pub fn preflight(&self) -> &PreflightReport {
        &self.preflight
    }

    /// Returns the currently selected [`NodeId`], if any.
    pub fn selected_node(&self) -> Option<NodeId> {
        self.selected_node
    }

    /// Returns the execution [`NodeStatus`] of `id` (defaults to [`NodeStatus::Idle`]).
    pub fn node_status(&self, id: NodeId) -> NodeStatus {
        self.scene
            .borrow()
            .node_statuses
            .get(&id)
            .copied()
            .unwrap_or(NodeStatus::Idle)
    }

    /// Returns `true` when the native DAG runner is currently executing.
    pub fn is_running(&self) -> bool {
        self.is_running
    }

    /// Returns the active notebook export target selected in the canvas HUD.
    pub fn export_target(&self) -> CodegenTarget {
        self.export_target
    }

    /// Fits all graph nodes comfortably into the active canvas viewport.
    pub fn fit_to_view(&mut self, cx: &mut Context<Self>) {
        self.fit_view(cx);
    }

    /// Adjusts zoom smoothly around the center of the canvas viewport.
    pub fn zoom_step(&mut self, factor: f32, cx: &mut Context<Self>) {
        let c = self.current_viewport_size();
        self.viewport
            .zoom_at_point([c[0] * 0.5, c[1] * 0.5], factor);
        cx.notify();
    }

    /// Deletes `id` and all attached edges from the active graph.
    pub fn delete_node(&mut self, id: NodeId, cx: &mut Context<Self>) {
        self.delete_node_by_id(id, cx);
    }

    /// Resets `id`'s parameter map to `defaults`, updating preflight and emitting change state.
    pub fn reset_node_params(
        &mut self,
        id: NodeId,
        defaults: serde_json::Map<String, serde_json::Value>,
        cx: &mut Context<Self>,
    ) {
        let emitted = {
            let mut scene = self.scene.borrow_mut();
            if let Some(node) = scene.graph.node_mut(id) {
                node.params = defaults;
                Some(scene.graph.clone())
            } else {
                None
            }
        };
        if let Some(graph_copy) = emitted {
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::GraphChanged(graph_copy));
            cx.notify();
        }
    }

    /// Returns the latest status or error message recorded for `id`.
    pub fn node_message(&self, id: NodeId) -> Option<String> {
        self.scene.borrow().node_messages.get(&id).cloned()
    }

    /// Returns a cloned snapshot of the latest [`NodePreview`] captured for `id`, if available.
    pub fn node_preview(&self, id: NodeId) -> Option<NodePreview> {
        self.scene.borrow().node_previews.get(&id).cloned()
    }

    fn refresh_preflight(&mut self) {
        let scene = self.scene.borrow();
        self.preflight = estimate_preflight_safe(&scene.graph);
    }

    fn local_screen_pos(&self, window_pos: Point<Pixels>) -> [f32; 2] {
        let bounds = self.canvas_bounds.get();
        [
            f32::from(window_pos.x - bounds.origin.x),
            f32::from(window_pos.y - bounds.origin.y),
        ]
    }

    fn current_viewport_size(&self) -> [f32; 2] {
        let bounds = self.canvas_bounds.get();
        [
            f32::from(bounds.size.width).max(640.0),
            f32::from(bounds.size.height).max(400.0),
        ]
    }

    fn set_selection(&mut self, next: Option<NodeId>, cx: &mut Context<Self>) {
        if self.selected_node != next {
            self.selected_node = next;
            cx.emit(CanvasViewEvent::SelectionChanged(next));
        }
    }

    fn fit_view(&mut self, cx: &mut Context<Self>) {
        let size = self.current_viewport_size();
        {
            let scene = self.scene.borrow();
            self.viewport.fit_to_graph(&scene.graph, size, 48.0);
        }
        self.needs_initial_fit = false;
        cx.notify();
    }

    fn handle_left_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.focus_handle.focus(window, cx);
        self.export_menu_open = false;
        self.context_menu_pos = None;
        self.context_menu_group = None;
        let screen = self.local_screen_pos(event.position);

        enum HitOutcome {
            StartOutputWire(PendingWire, NodeId),
            RerouteInputWire(PendingWire, CanvasGraph),
            MoveNode(NodeId),
            Pan,
        }

        let outcome = {
            let mut scene = self.scene.borrow_mut();
            if let Some(port_hit) = self.viewport.hit_test_port(&scene.graph, screen) {
                match port_hit.direction {
                    PortDirection::Output => HitOutcome::StartOutputWire(
                        PendingWire::new(
                            port_hit.node_id,
                            port_hit.port_id,
                            port_hit.port_type,
                            port_hit.anchor_world,
                        ),
                        port_hit.node_id,
                    ),
                    PortDirection::Input => {
                        let existing = scene
                            .graph
                            .edges
                            .iter()
                            .find(|e| {
                                e.to_node == port_hit.node_id && e.to_port == port_hit.port_id
                            })
                            .cloned();
                        if let Some(edge) = existing {
                            let start_world = scene
                                .graph
                                .node(edge.from_node)
                                .and_then(|n| {
                                    find_port_anchor_world(
                                        n,
                                        PortDirection::Output,
                                        &edge.from_port,
                                    )
                                })
                                .map(|(pt, _)| pt)
                                .unwrap_or(port_hit.anchor_world);
                            scene.graph.disconnect(edge.id);
                            let mut wire = PendingWire::new(
                                edge.from_node,
                                edge.from_port,
                                edge.port_type,
                                start_world,
                            );
                            wire.update_cursor(&scene.graph, &self.viewport, screen);
                            HitOutcome::RerouteInputWire(wire, scene.graph.clone())
                        } else if let Some(node_id) =
                            self.viewport.hit_test_node(&scene.graph, screen)
                        {
                            HitOutcome::MoveNode(node_id)
                        } else {
                            HitOutcome::Pan
                        }
                    }
                }
            } else if let Some(node_id) = self.viewport.hit_test_node(&scene.graph, screen) {
                HitOutcome::MoveNode(node_id)
            } else {
                HitOutcome::Pan
            }
        };

        match outcome {
            HitOutcome::StartOutputWire(wire, node_id) => {
                self.set_selection(Some(node_id), cx);
                self.drag_mode = Some(DragMode::Wire(wire));
            }
            HitOutcome::RerouteInputWire(wire, updated_graph) => {
                self.refresh_preflight();
                cx.emit(CanvasViewEvent::GraphChanged(updated_graph));
                self.drag_mode = Some(DragMode::Wire(wire));
            }
            HitOutcome::MoveNode(node_id) => {
                self.set_selection(Some(node_id), cx);
                let world = self.viewport.screen_to_world(screen);
                self.drag_mode = Some(DragMode::MoveNode {
                    node_id,
                    last_world: world,
                    moved: false,
                });
            }
            HitOutcome::Pan => {
                self.set_selection(None, cx);
                self.drag_mode = Some(DragMode::Pan {
                    last_screen: screen,
                });
            }
        }
        cx.notify();
    }

    fn handle_pan_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.focus_handle.focus(window, cx);
        self.export_menu_open = false;
        self.context_menu_pos = None;
        self.context_menu_group = None;
        let screen = self.local_screen_pos(event.position);
        if event.button == MouseButton::Right {
            self.right_press_screen = Some(screen);
        }
        self.drag_mode = Some(DragMode::Pan {
            last_screen: screen,
        });
        cx.notify();
    }

    fn handle_right_mouse_up(
        &mut self,
        event: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let press = self.right_press_screen.take();
        let screen = self.local_screen_pos(event.position);
        self.finish_drag(cx);
        if let Some(start) = press {
            let dx = screen[0] - start[0];
            let dy = screen[1] - start[1];
            if dx * dx + dy * dy < 16.0 {
                let hit_node = {
                    let scene = self.scene.borrow();
                    self.viewport.hit_test_node(&scene.graph, screen)
                };
                if let Some(node_id) = hit_node {
                    self.set_selection(Some(node_id), cx);
                }
                self.context_menu_pos = Some(screen);
                self.context_menu_group = None;
                cx.notify();
            }
        }
    }

    fn handle_mouse_move(
        &mut self,
        event: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(mode) = self.drag_mode.take() else {
            return;
        };
        let screen = self.local_screen_pos(event.position);

        match mode {
            DragMode::Pan { last_screen } => {
                let delta = [screen[0] - last_screen[0], screen[1] - last_screen[1]];
                self.viewport.pan_by(delta);
                self.drag_mode = Some(DragMode::Pan {
                    last_screen: screen,
                });
                cx.notify();
            }
            DragMode::MoveNode {
                node_id,
                last_world,
                mut moved,
            } => {
                let world = self.viewport.screen_to_world(screen);
                let dx = world[0] - last_world[0];
                let dy = world[1] - last_world[1];
                if dx.abs() > 0.01 || dy.abs() > 0.01 {
                    let mut scene = self.scene.borrow_mut();
                    if let Some(node) = scene.graph.node_mut(node_id) {
                        node.position[0] += dx;
                        node.position[1] += dy;
                        moved = true;
                    }
                }
                self.drag_mode = Some(DragMode::MoveNode {
                    node_id,
                    last_world: world,
                    moved,
                });
                cx.notify();
            }
            DragMode::Wire(mut wire) => {
                {
                    let scene = self.scene.borrow();
                    wire.update_cursor(&scene.graph, &self.viewport, screen);
                }
                self.drag_mode = Some(DragMode::Wire(wire));
                cx.notify();
            }
        }
    }

    fn finish_drag(&mut self, cx: &mut Context<Self>) {
        let Some(mode) = self.drag_mode.take() else {
            return;
        };
        match mode {
            DragMode::Pan { .. } => {}
            DragMode::MoveNode { moved, .. } => {
                if moved {
                    self.refresh_preflight();
                    let snapshot = self.scene.borrow().graph.clone();
                    cx.emit(CanvasViewEvent::GraphChanged(snapshot));
                }
            }
            DragMode::Wire(wire) => {
                if wire.is_compatible {
                    let committed = {
                        let mut scene = self.scene.borrow_mut();
                        if wire.commit(&mut scene.graph).is_ok() {
                            Some(scene.graph.clone())
                        } else {
                            None
                        }
                    };
                    if let Some(snapshot) = committed {
                        self.refresh_preflight();
                        cx.emit(CanvasViewEvent::GraphChanged(snapshot));
                    }
                }
            }
        }
        cx.notify();
    }

    fn handle_scroll(&mut self, event: &ScrollEvent, _window: &mut Window, cx: &mut Context<Self>) {
        let screen = self.local_screen_pos(event.position);
        let dy = match event.delta {
            ScrollDelta::Pixels(pt) => f32::from(pt.y),
            ScrollDelta::Lines(pt) => pt.y * 24.0,
        };
        if dy.abs() < f32::EPSILON {
            return;
        }
        let factor = (1.0 + dy * 0.0025).clamp(0.75, 1.35);
        self.viewport.zoom_at_point(screen, factor);
        cx.notify();
    }

    fn handle_pinch(&mut self, event: &PinchEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if !event.delta.is_finite() || event.delta.abs() < f32::EPSILON {
            return;
        }
        let screen = self.local_screen_pos(event.position);
        let factor = (1.0 + event.delta).clamp(0.7, 1.4);
        self.viewport.zoom_at_point(screen, factor);
        cx.notify();
    }

    fn delete_node_by_id(&mut self, node_id: NodeId, cx: &mut Context<Self>) {
        let removed_graph = {
            let mut scene = self.scene.borrow_mut();
            if scene.graph.remove_node(node_id) {
                scene.node_statuses.remove(&node_id);
                scene.node_previews.remove(&node_id);
                scene.node_messages.remove(&node_id);
                Some(scene.graph.clone())
            } else {
                None
            }
        };
        if let Some(snapshot) = removed_graph {
            if self.selected_node == Some(node_id) {
                self.selected_node = None;
                cx.emit(CanvasViewEvent::SelectionChanged(None));
            }
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::GraphChanged(snapshot));
            cx.notify();
        }
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        if key == "escape" {
            self.drag_mode = None;
            self.right_press_screen = None;
            self.export_menu_open = false;
            self.context_menu_pos = None;
            self.context_menu_group = None;
            cx.notify();
            return;
        }
        if (key == "delete" || key == "backspace")
            && !event.keystroke.modifiers.control
            && !event.keystroke.modifiers.platform
            && !event.keystroke.modifiers.alt
            && let Some(node_id) = self.selected_node
        {
            self.delete_node_by_id(node_id, cx);
            cx.stop_propagation();
        }
    }

    fn render_floating_run_hud(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let theme_colors = cx.theme().colors;
        let is_dark = cx.theme().is_dark();
        let target_label = codegen_target_short_label(self.export_target);
        let run_dot_color = if self.is_running {
            status_color(NodeStatus::Error, is_dark)
        } else {
            status_color(NodeStatus::Done, is_dark)
        };

        div()
            .id("canvas-floating-run-hud")
            .absolute()
            .top(px(12.0))
            .left(px(12.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .h_flex()
            .h(px(30.0))
            .px(px(8.0))
            .gap(px(4.0))
            .items_center()
            .rounded(px(6.0))
            .bg(theme_colors.popover.opacity(0.96))
            .border_1()
            .border_color(theme_colors.border)
            .child(
                div()
                    .id("canvas-hud-run")
                    .h(px(22.0))
                    .px(px(9.0))
                    .gap(px(6.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(4.0))
                    .bg(if self.is_running {
                        theme_colors.danger.opacity(0.16)
                    } else {
                        theme_colors.primary.opacity(0.18)
                    })
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.primary.opacity(0.28)))
                    .on_click(cx.listener(|this, _, _, cx| {
                        if this.is_running {
                            cx.emit(CanvasViewEvent::StopRequested);
                        } else {
                            let g = this.scene.borrow().graph.clone();
                            cx.emit(CanvasViewEvent::RunNativeRequested(g));
                        }
                    }))
                    .child(
                        div()
                            .w(px(6.0))
                            .h(px(6.0))
                            .rounded(px(3.0))
                            .bg(run_dot_color),
                    )
                    .child(div().text_xs().text_color(theme_colors.foreground).child(
                        if self.is_running {
                            "Stop"
                        } else {
                            "Run Native"
                        },
                    )),
            )
            .child(
                div()
                    .w(px(1.0))
                    .h(px(12.0))
                    .mx(px(2.0))
                    .bg(theme_colors.border),
            )
            .child(
                div()
                    .relative()
                    .h_flex()
                    .items_center()
                    .child(
                        div()
                            .id("canvas-hud-export")
                            .h(px(20.0))
                            .px(px(6.0))
                            .h_flex()
                            .items_center()
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme_colors.accent))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.export_menu_open = false;
                                let g = this.scene.borrow().graph.clone();
                                cx.emit(CanvasViewEvent::ExportNotebookRequested(
                                    g,
                                    this.export_target,
                                ));
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme_colors.foreground)
                                    .child("Export .ipynb"),
                            ),
                    )
                    .child(
                        div()
                            .id("canvas-hud-target")
                            .h(px(20.0))
                            .px(px(5.0))
                            .h_flex()
                            .items_center()
                            .rounded(px(3.0))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme_colors.accent))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.export_menu_open = !this.export_menu_open;
                                cx.notify();
                            }))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme_colors.muted_foreground)
                                    .child(format!("{target_label} v")),
                            ),
                    )
                    .when(self.export_menu_open, |container| {
                        container.child(
                            anchored().snap_to_window().child(
                                div()
                                    .v_flex()
                                    .mt_7()
                                    .min_w(px(156.0))
                                    .p_1()
                                    .gap(px(1.0))
                                    .rounded(px(4.0))
                                    .bg(theme_colors.popover)
                                    .border_1()
                                    .border_color(theme_colors.border)
                                    .children(all_codegen_targets().into_iter().map(
                                        |(target, label)| {
                                            let active = target == self.export_target;
                                            div()
                                                .id(SharedString::from(format!("target-{label}")))
                                                .h(px(22.0))
                                                .px_2()
                                                .h_flex()
                                                .items_center()
                                                .rounded(px(2.0))
                                                .cursor_pointer()
                                                .when(active, |d| d.bg(theme_colors.list_active))
                                                .hover(|s| s.bg(theme_colors.accent))
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    this.export_target = target;
                                                    this.export_menu_open = false;
                                                    cx.notify();
                                                }))
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(if active {
                                                            theme_colors.foreground
                                                        } else {
                                                            theme_colors.muted_foreground
                                                        })
                                                        .child(label),
                                                )
                                        },
                                    )),
                            ),
                        )
                    }),
            )
            .child(
                div()
                    .w(px(1.0))
                    .h(px(12.0))
                    .mx(px(2.0))
                    .bg(theme_colors.border),
            )
            .child(
                div()
                    .id("canvas-hud-kaggle")
                    .h(px(20.0))
                    .px(px(6.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        let g = this.scene.borrow().graph.clone();
                        cx.emit(CanvasViewEvent::RunKaggleOvernightRequested(g));
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme_colors.muted_foreground)
                            .child("Kaggle"),
                    ),
            )
    }

    fn render_floating_viewport_hud(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let is_dark = cx.theme().is_dark();
        let theme_colors = cx.theme().colors;
        let mono_font = cx.theme().mono_font_family.clone();

        let max_severity = self
            .preflight
            .warnings
            .iter()
            .map(|w| match w.severity {
                WarningSeverity::Critical => 2u8,
                WarningSeverity::Warning => 1u8,
                WarningSeverity::Info => 0u8,
            })
            .max()
            .unwrap_or(0);

        let dot_color = match max_severity {
            2 => status_color(NodeStatus::Error, is_dark),
            1 => port_color(PortType::TokenDataset, is_dark),
            _ => status_color(NodeStatus::Done, is_dark),
        };

        let warn_count = self.preflight.warnings.len();
        let preflight_label = if warn_count > 0 {
            format!(
                "RAM {:.0}MB  VRAM {:.0}MB  {}  ({}w)",
                self.preflight.peak_ram_mb,
                self.preflight.peak_vram_mb,
                format_param_count(self.preflight.total_params),
                warn_count,
            )
        } else {
            format!(
                "RAM {:.0}MB  VRAM {:.0}MB  {}",
                self.preflight.peak_ram_mb,
                self.preflight.peak_vram_mb,
                format_param_count(self.preflight.total_params),
            )
        };

        div()
            .id("canvas-floating-viewport-hud")
            .absolute()
            .bottom(px(10.0))
            .right(px(10.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .h_flex()
            .h(px(24.0))
            .px(px(8.0))
            .gap(px(6.0))
            .items_center()
            .rounded(px(4.0))
            .bg(theme_colors.tab_bar.opacity(0.95))
            .border_1()
            .border_color(theme_colors.border)
            .child(
                div()
                    .h_flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(div().w(px(6.0)).h(px(6.0)).rounded(px(3.0)).bg(dot_color))
                    .child(
                        Label::new(preflight_label)
                            .font_family(mono_font.clone())
                            .text_xs()
                            .text_color(theme_colors.muted_foreground),
                    ),
            )
            .child(div().w(px(1.0)).h(px(12.0)).bg(theme_colors.border))
            .child(
                div()
                    .id("canvas-zoom-out")
                    .px(px(4.0))
                    .h(px(18.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        let c = this.current_viewport_size();
                        this.viewport.zoom_at_point([c[0] * 0.5, c[1] * 0.5], 0.85);
                        cx.notify();
                    }))
                    .child(
                        div()
                            .font_family(mono_font.clone())
                            .text_xs()
                            .text_color(theme_colors.muted_foreground)
                            .child("-"),
                    ),
            )
            .child(
                Label::new(format!("{}%", self.viewport.zoom_percent()))
                    .font_family(mono_font.clone())
                    .text_xs()
                    .text_color(theme_colors.foreground),
            )
            .child(
                div()
                    .id("canvas-zoom-in")
                    .px(px(4.0))
                    .h(px(18.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        let c = this.current_viewport_size();
                        this.viewport.zoom_at_point([c[0] * 0.5, c[1] * 0.5], 1.18);
                        cx.notify();
                    }))
                    .child(
                        div()
                            .font_family(mono_font)
                            .text_xs()
                            .text_color(theme_colors.muted_foreground)
                            .child("+"),
                    ),
            )
            .child(
                div()
                    .id("canvas-fit-view")
                    .px(px(5.0))
                    .h(px(18.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.fit_view(cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme_colors.muted_foreground)
                            .child("Fit"),
                    ),
            )
    }

    fn render_context_menu(&self, pos: [f32; 2], cx: &mut Context<Self>) -> impl IntoElement {
        let theme_colors = cx.theme().colors;
        let is_dark = cx.theme().is_dark();
        let catalog = NodeCatalog::builtin();
        let bounds_sz = self.current_viewport_size();
        let left_px = pos[0].clamp(8.0, (bounds_sz[0] - 246.0).max(8.0));
        let top_px = pos[1].clamp(8.0, (bounds_sz[1] - 320.0).max(8.0));
        let selected_id = self.selected_node;
        let active_group = self.context_menu_group.clone();
        let groups = catalog.groups();

        let mut menu = div()
            .id("canvas-ctx-menu")
            .absolute()
            .left(px(left_px))
            .top(px(top_px))
            .w(px(236.0))
            .v_flex()
            .p(px(4.0))
            .gap(px(1.0))
            .rounded(px(4.0))
            .bg(theme_colors.popover)
            .border_1()
            .border_color(theme_colors.border)
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation());

        if let Some(ref group_name) = active_group {
            let group_templates: Vec<NodeTemplate> = catalog
                .all()
                .iter()
                .filter(|t| &t.group == group_name)
                .cloned()
                .collect();
            menu = menu
                .child(
                    div()
                        .id("ctx-back-groups")
                        .h(px(22.0))
                        .px_2()
                        .h_flex()
                        .items_center()
                        .rounded(px(2.0))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme_colors.accent))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.context_menu_group = None;
                            cx.notify();
                        }))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme_colors.muted_foreground)
                                .child("<- All Groups"),
                        ),
                )
                .child(
                    div()
                        .px_2()
                        .py(px(3.0))
                        .text_xs()
                        .text_color(theme_colors.muted_foreground)
                        .child(group_name.to_ascii_uppercase()),
                )
                .children(group_templates.into_iter().enumerate().map(|(ix, tpl)| {
                    let dot = category_accent(tpl.category, is_dark);
                    let title = tpl.title.clone();
                    div()
                        .id(("ctx-add-node", ix))
                        .h(px(22.0))
                        .px_2()
                        .gap_2()
                        .h_flex()
                        .items_center()
                        .rounded(px(2.0))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme_colors.accent))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.context_menu_pos = None;
                            this.context_menu_group = None;
                            this.add_node_at_screen(&tpl, pos, false, cx);
                        }))
                        .child(div().w(px(6.0)).h(px(6.0)).rounded(px(3.0)).bg(dot))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme_colors.foreground)
                                .truncate()
                                .child(title),
                        )
                }));
        } else {
            menu = menu
                .child(
                    div()
                        .px_2()
                        .py(px(3.0))
                        .text_xs()
                        .text_color(theme_colors.muted_foreground)
                        .child("ADD NODE GROUP (74)"),
                )
                .children(groups.into_iter().enumerate().map(|(ix, (grp, items))| {
                    let grp_name = grp.to_string();
                    let count = items.len();
                    let dot = items.first().map_or(theme_colors.muted_foreground, |t| {
                        category_accent(t.category, is_dark)
                    });
                    div()
                        .id(("ctx-group", ix))
                        .h(px(22.0))
                        .px_2()
                        .gap_2()
                        .h_flex()
                        .justify_between()
                        .items_center()
                        .rounded(px(2.0))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme_colors.accent))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.context_menu_group = Some(grp_name.clone());
                            cx.notify();
                        }))
                        .child(
                            div()
                                .h_flex()
                                .gap_2()
                                .items_center()
                                .min_w_0()
                                .child(div().w(px(6.0)).h(px(6.0)).rounded(px(3.0)).bg(dot))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme_colors.foreground)
                                        .truncate()
                                        .child(grp.to_string()),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme_colors.muted_foreground)
                                .child(format!("{count} >")),
                        )
                }));
        }

        menu.child(
            div()
                .w_full()
                .h(px(1.0))
                .my(px(2.0))
                .bg(theme_colors.border),
        )
        .child(
            div()
                .id("ctx-fit-view")
                .h(px(22.0))
                .px_2()
                .h_flex()
                .items_center()
                .rounded(px(2.0))
                .cursor_pointer()
                .hover(|s| s.bg(theme_colors.accent))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.context_menu_pos = None;
                    this.context_menu_group = None;
                    this.fit_view(cx);
                }))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme_colors.foreground)
                        .child("Fit Graph to View"),
                ),
        )
        .when_some(selected_id, |menu, node_id| {
            menu.child(
                div()
                    .id("ctx-delete-node")
                    .h(px(22.0))
                    .px_2()
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.context_menu_pos = None;
                        this.delete_node_by_id(node_id, cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(status_color(NodeStatus::Error, is_dark))
                            .child("Delete Selected Node"),
                    ),
            )
        })
    }
}

impl Render for CanvasView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_dark = cx.theme().is_dark();
        let palette = CanvasPalette::for_theme(is_dark);

        let scene_rc = Rc::clone(&self.scene);
        let text_cache_rc = Rc::clone(&self.text_cache);
        let mut viewport_snapshot = self.viewport;
        let selected_node = self.selected_node;
        let pending_wire_snapshot = match &self.drag_mode {
            Some(DragMode::Wire(wire)) => Some(wire.clone()),
            _ => None,
        };
        let canvas_bounds_cell = Rc::clone(&self.canvas_bounds);

        if self.needs_initial_fit {
            let bounds = canvas_bounds_cell.get();
            if f32::from(bounds.size.width) > 10.0 && f32::from(bounds.size.height) > 10.0 {
                {
                    let scene = scene_rc.borrow();
                    viewport_snapshot.fit_to_graph(
                        &scene.graph,
                        [f32::from(bounds.size.width), f32::from(bounds.size.height)],
                        48.0,
                    );
                }
                self.viewport = viewport_snapshot;
                self.needs_initial_fit = false;
            }
        }

        let context_menu_pos = self.context_menu_pos;

        div()
            .id("okure-canvas-surface")
            .track_focus(&self.focus_handle)
            .relative()
            .size_full()
            .overflow_hidden()
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::handle_left_mouse_down))
            .on_mouse_down(
                MouseButton::Middle,
                cx.listener(Self::handle_pan_mouse_down),
            )
            .on_mouse_down(MouseButton::Right, cx.listener(Self::handle_pan_mouse_down))
            .on_mouse_move(cx.listener(Self::handle_mouse_move))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _ev, _window, cx| {
                    this.finish_drag(cx);
                }),
            )
            .on_mouse_up(
                MouseButton::Middle,
                cx.listener(|this, _ev, _window, cx| {
                    this.finish_drag(cx);
                }),
            )
            .on_mouse_up(MouseButton::Right, cx.listener(Self::handle_right_mouse_up))
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|this, _ev, _window, cx| {
                    this.finish_drag(cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Middle,
                cx.listener(|this, _ev, _window, cx| {
                    this.finish_drag(cx);
                }),
            )
            .on_mouse_up_out(
                MouseButton::Right,
                cx.listener(|this, _ev, _window, cx| {
                    this.right_press_screen = None;
                    this.finish_drag(cx);
                }),
            )
            .on_scroll(cx.listener(Self::handle_scroll))
            .on_pinch(cx.listener(Self::handle_pinch))
            .child(
                canvas(
                    move |bounds, _window, _cx| {
                        canvas_bounds_cell.set(bounds);
                    },
                    move |bounds, (), window, cx| {
                        let scene = scene_rc.borrow();
                        let mut text_cache = text_cache_rc.borrow_mut();
                        paint_canvas_scene(
                            bounds,
                            &scene,
                            &viewport_snapshot,
                            selected_node,
                            pending_wire_snapshot.as_ref(),
                            &palette,
                            &mut text_cache,
                            window,
                            cx,
                        );
                    },
                )
                .size_full(),
            )
            .child(self.render_floating_run_hud(cx))
            .child(self.render_floating_viewport_hud(cx))
            .when_some(context_menu_pos, |surface, pos| {
                surface.child(self.render_context_menu(pos, cx))
            })
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_canvas_scene(
    bounds: Bounds<Pixels>,
    scene: &CanvasSceneData,
    viewport: &CanvasViewportState,
    selected_node: Option<NodeId>,
    pending_wire: Option<&PendingWire>,
    palette: &CanvasPalette,
    text_cache: &mut ShapedLineCache,
    window: &mut Window,
    cx: &mut App,
) {
    // 1. Matte graphite or studio light canvas background
    window.paint_quad(fill(bounds, palette.canvas_bg));

    let origin_x = f32::from(bounds.origin.x);
    let origin_y = f32::from(bounds.origin.y);
    let width = f32::from(bounds.size.width);
    let height = f32::from(bounds.size.height);
    if width <= 1.0 || height <= 1.0 {
        return;
    }

    let to_window_pt = |world: [f32; 2]| -> Point<Pixels> {
        let local = viewport.world_to_screen(world);
        point(px(origin_x + local[0]), px(origin_y + local[1]))
    };

    // 2. Adaptive LOD architectural dot grid
    paint_world_grid(bounds, viewport, palette, window);

    // 3. Depth-separated batched Bezier edges grouped by PortType
    paint_batched_edges(
        bounds,
        &scene.graph,
        selected_node,
        palette,
        &to_window_pt,
        window,
    );

    // 4. Dashed preview wire during port drag
    if let Some(wire) = pending_wire {
        let end_world = wire
            .hovered_target
            .as_ref()
            .map(|h| h.anchor_world)
            .unwrap_or(wire.cursor_world);
        let (ctrl_a_world, ctrl_b_world) = bezier_control_points(wire.start_world, end_world);
        let wire_color = if wire.hovered_target.is_some() && !wire.is_compatible {
            palette.wire_invalid
        } else {
            port_color(wire.port_type, palette.is_dark)
        };

        let mut builder = PathBuilder::stroke(px(2.0)).dash_array(&[px(6.0), px(4.0)]);
        builder.move_to(to_window_pt(wire.start_world));
        builder.cubic_bezier_to(
            to_window_pt(end_world),
            to_window_pt(ctrl_a_world),
            to_window_pt(ctrl_b_world),
        );
        if let Ok(path) = builder.build() {
            window.paint_path(path, wire_color);
        }

        if let Some(target) = &wire.hovered_target {
            let center = to_window_pt(target.anchor_world);
            let ring_r = (PORT_DRAW_RADIUS_WORLD + 4.0) * viewport.zoom;
            let ring_color = if wire.is_compatible {
                port_color(wire.port_type, palette.is_dark)
            } else {
                palette.wire_invalid
            };
            let ring_bounds = Bounds {
                origin: point(center.x - px(ring_r), center.y - px(ring_r)),
                size: size(px(ring_r * 2.0), px(ring_r * 2.0)),
            };
            window.paint_quad(quad(
                ring_bounds,
                Corners::all(px(ring_r)),
                hsla(0.0, 0.0, 0.0, 0.0),
                Edges::all(px(1.5)),
                ring_color,
                BorderStyle::Solid,
            ));
        }
    }

    // 5. Physical frustum-culled node cards with cached text shaping & socket states
    let mut connected_inputs: HashSet<(NodeId, &str)> =
        HashSet::with_capacity(scene.graph.edges.len());
    let mut connected_outputs: HashSet<(NodeId, &str)> =
        HashSet::with_capacity(scene.graph.edges.len());
    for edge in &scene.graph.edges {
        connected_outputs.insert((edge.from_node, edge.from_port.as_str()));
        connected_inputs.insert((edge.to_node, edge.to_port.as_str()));
    }

    let base_font = window.text_style().font();
    for node in &scene.graph.nodes {
        let is_selected = selected_node == Some(node.id);
        let status = scene
            .node_statuses
            .get(&node.id)
            .copied()
            .unwrap_or(NodeStatus::Idle);
        let preview = scene.node_previews.get(&node.id);
        let message = scene.node_messages.get(&node.id).map(String::as_str);

        paint_node_card(
            bounds,
            node,
            viewport,
            is_selected,
            status,
            preview,
            message,
            &connected_inputs,
            &connected_outputs,
            palette,
            &base_font,
            text_cache,
            window,
            cx,
        );
    }
}

/// Computes an adaptive world-space grid step so on-screen grid spacing is always `>= 28px`.
pub fn compute_grid_step_world(zoom: f32) -> f32 {
    let safe_zoom = zoom.max(0.05);
    let mut step = GRID_SPACING_WORLD;
    while step * safe_zoom < MIN_GRID_STEP_PX {
        step *= 2.0;
    }
    step
}

/// Quantizes font size to `0.5px` steps so zooming does not thrash the text-shaping cache.
pub fn quantize_font_half_px(font_size: f32) -> u16 {
    (font_size * 2.0).round().clamp(10.0, 128.0) as u16
}

fn pack_hsla(c: Hsla) -> u32 {
    let rgba = c.to_rgb();
    let r = (rgba.r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (rgba.g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (rgba.b.clamp(0.0, 1.0) * 255.0).round() as u32;
    let a = (rgba.a.clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 24) | (g << 16) | (b << 8) | a
}

fn paint_world_grid(
    bounds: Bounds<Pixels>,
    viewport: &CanvasViewportState,
    palette: &CanvasPalette,
    window: &mut Window,
) {
    let origin_x = f32::from(bounds.origin.x);
    let origin_y = f32::from(bounds.origin.y);
    let width = f32::from(bounds.size.width);
    let height = f32::from(bounds.size.height);

    let step_world = compute_grid_step_world(viewport.zoom);
    let top_left_world = viewport.screen_to_world([0.0, 0.0]);
    let bottom_right_world = viewport.screen_to_world([width, height]);

    let start_ix = (top_left_world[0] / step_world).floor() as i32;
    let end_ix = ((bottom_right_world[0] / step_world).ceil() as i32).min(start_ix + 96);
    let start_iy = (top_left_world[1] / step_world).floor() as i32;
    let end_iy = ((bottom_right_world[1] / step_world).ceil() as i32).min(start_iy + 64);

    for iy in start_iy..=end_iy {
        let wy = (iy as f32) * step_world;
        let sy = origin_y + viewport.world_to_screen([0.0, wy])[1];
        let y_major = iy.rem_euclid(4) == 0;
        for ix in start_ix..=end_ix {
            let wx = (ix as f32) * step_world;
            let sx = origin_x + viewport.world_to_screen([wx, 0.0])[0];
            let is_major = y_major && ix.rem_euclid(4) == 0;
            let (sz, color) = if is_major {
                (2.2, palette.grid_major)
            } else {
                (1.4, palette.grid_minor)
            };
            let half = sz * 0.5;
            window.paint_quad(fill(
                Bounds {
                    origin: point(px(sx - half), px(sy - half)),
                    size: size(px(sz), px(sz)),
                },
                color,
            ));
        }
    }
}

fn paint_batched_edges(
    bounds: Bounds<Pixels>,
    graph: &CanvasGraph,
    selected_node: Option<NodeId>,
    palette: &CanvasPalette,
    to_window_pt: &dyn Fn([f32; 2]) -> Point<Pixels>,
    window: &mut Window,
) {
    if graph.edges.is_empty() {
        return;
    }
    let min_x = f32::from(bounds.origin.x) - 120.0;
    let min_y = f32::from(bounds.origin.y) - 120.0;
    let max_x = f32::from(bounds.origin.x + bounds.size.width) + 120.0;
    let max_y = f32::from(bounds.origin.y + bounds.size.height) + 120.0;

    let mut casing_builder = PathBuilder::stroke(px(4.2));
    let mut normal_builders: HashMap<PortType, PathBuilder> = HashMap::with_capacity(8);
    let mut highlight_builders: HashMap<PortType, PathBuilder> = HashMap::with_capacity(4);
    let mut has_visible = false;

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

        let p0 = to_window_pt(start_world);
        let p3 = to_window_pt(end_world);
        let edge_min_x = f32::from(p0.x).min(f32::from(p3.x));
        let edge_max_x = f32::from(p0.x).max(f32::from(p3.x));
        let edge_min_y = f32::from(p0.y).min(f32::from(p3.y));
        let edge_max_y = f32::from(p0.y).max(f32::from(p3.y));
        if edge_max_x < min_x || edge_min_x > max_x || edge_max_y < min_y || edge_min_y > max_y {
            continue;
        }

        has_visible = true;
        let (ctrl_a_world, ctrl_b_world) = bezier_control_points(start_world, end_world);
        let c1 = to_window_pt(ctrl_a_world);
        let c2 = to_window_pt(ctrl_b_world);

        casing_builder.move_to(p0);
        casing_builder.cubic_bezier_to(p3, c1, c2);

        let is_selected_edge =
            selected_node == Some(edge.from_node) || selected_node == Some(edge.to_node);
        let builder = if is_selected_edge {
            highlight_builders
                .entry(edge.port_type)
                .or_insert_with(|| PathBuilder::stroke(px(2.5)))
        } else {
            normal_builders
                .entry(edge.port_type)
                .or_insert_with(|| PathBuilder::stroke(px(1.8)))
        };
        builder.move_to(p0);
        builder.cubic_bezier_to(p3, c1, c2);
    }

    if !has_visible {
        return;
    }

    if let Ok(casing_path) = casing_builder.build() {
        window.paint_path(casing_path, palette.canvas_bg.opacity(0.85));
    }
    for (port_type, builder) in normal_builders {
        if let Ok(path) = builder.build() {
            window.paint_path(path, port_color(port_type, palette.is_dark));
        }
    }
    for (port_type, builder) in highlight_builders {
        if let Ok(path) = builder.build() {
            window.paint_path(path, port_color(port_type, palette.is_dark));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_node_card(
    canvas_bounds: Bounds<Pixels>,
    node: &NodeSpec,
    viewport: &CanvasViewportState,
    is_selected: bool,
    status: NodeStatus,
    preview: Option<&NodePreview>,
    message: Option<&str>,
    connected_inputs: &HashSet<(NodeId, &str)>,
    connected_outputs: &HashSet<(NodeId, &str)>,
    palette: &CanvasPalette,
    base_font: &Font,
    text_cache: &mut ShapedLineCache,
    window: &mut Window,
    cx: &mut App,
) {
    let origin_x = f32::from(canvas_bounds.origin.x);
    let origin_y = f32::from(canvas_bounds.origin.y);
    let zoom = viewport.zoom;

    let rect_world = node_bounds_world(node);
    let top_left = viewport.world_to_screen([rect_world.x, rect_world.y]);
    let bottom_right = viewport.world_to_screen([rect_world.right(), rect_world.bottom()]);

    let card_x = origin_x + top_left[0];
    let card_y = origin_y + top_left[1];
    let card_w = (bottom_right[0] - top_left[0]).max(1.0);
    let card_h = (bottom_right[1] - top_left[1]).max(1.0);

    // Frustum cull offscreen nodes
    if card_x + card_w < origin_x
        || card_y + card_h < origin_y
        || card_x > origin_x + f32::from(canvas_bounds.size.width)
        || card_y > origin_y + f32::from(canvas_bounds.size.height)
    {
        return;
    }

    let card_bounds = Bounds {
        origin: point(px(card_x), px(card_y)),
        size: size(px(card_w), px(card_h)),
    };
    let radius = px((6.0 * zoom).clamp(2.5, 10.0));
    let border_color = if is_selected {
        palette.node_selected_border
    } else if status == NodeStatus::Error {
        status_color(NodeStatus::Error, palette.is_dark)
    } else {
        palette.node_border
    };
    let border_w = if is_selected { 1.5 } else { 1.0 };

    // Subtle 2-layer physical elevation shadow
    for (ox, oy, alpha_scale) in [(4.0_f32, 6.0_f32, 0.45_f32), (2.0_f32, 3.0_f32, 0.85_f32)] {
        window.paint_quad(quad(
            Bounds {
                origin: point(px(card_x + ox * zoom), px(card_y + oy * zoom)),
                size: size(px(card_w), px(card_h)),
            },
            Corners::all(radius),
            palette.node_shadow.opacity(alpha_scale),
            Edges::default(),
            palette.node_shadow,
            BorderStyle::Solid,
        ));
    }

    window.paint_quad(quad(
        card_bounds,
        Corners::all(radius),
        palette.node_bg,
        Edges::all(px(border_w)),
        border_color,
        BorderStyle::Solid,
    ));

    // Category-tinted header fill + 2px top edge highlight + 1px bottom divider
    let header_h = NODE_HEADER_HEIGHT * zoom;
    let accent_color = category_accent(node.category, palette.is_dark);
    let header_bounds = Bounds {
        origin: point(px(card_x + 1.0), px(card_y + 1.0)),
        size: size(px((card_w - 2.0).max(1.0)), px(header_h)),
    };
    window.paint_quad(quad(
        header_bounds,
        Corners {
            top_left: radius,
            top_right: radius,
            bottom_left: px(0.0),
            bottom_right: px(0.0),
        },
        palette.node_header_bg,
        Edges::default(),
        palette.node_border,
        BorderStyle::Solid,
    ));
    window.paint_quad(quad(
        header_bounds,
        Corners {
            top_left: radius,
            top_right: radius,
            bottom_left: px(0.0),
            bottom_right: px(0.0),
        },
        accent_color.opacity(0.04),
        Edges::default(),
        palette.node_border,
        BorderStyle::Solid,
    ));
    window.paint_quad(fill(
        Bounds {
            origin: point(px(card_x + 1.0), px(card_y + 1.0)),
            size: size(
                px((card_w - 2.0).max(1.0)),
                px((2.0 * zoom).clamp(1.5, 3.0)),
            ),
        },
        accent_color,
    ));
    window.paint_quad(fill(
        Bounds {
            origin: point(px(card_x + 1.0), px(card_y + header_h)),
            size: size(px((card_w - 2.0).max(1.0)), px(1.0)),
        },
        palette.node_border,
    ));

    // Crisp status dot + compact title (text status shown only when Running or Error)
    let status_fg = status_color(status, palette.is_dark);
    if zoom >= 0.4 {
        let dot_d = (7.0 * zoom).clamp(4.0, 10.0);
        let dot_x = card_x + card_w - dot_d - 10.0 * zoom;
        let dot_y = card_y + (header_h - dot_d) * 0.5 + 1.0;

        window.paint_quad(quad(
            Bounds {
                origin: point(px(dot_x), px(dot_y)),
                size: size(px(dot_d), px(dot_d)),
            },
            Corners::all(px(dot_d * 0.5)),
            status_fg,
            Edges::default(),
            status_fg,
            BorderStyle::Solid,
        ));

        let title_font_sz = (12.0 * zoom).clamp(7.0, 20.0);
        let title_text = truncate_single_line(&node.title, 22);
        let _ = paint_cached_line(
            &title_text,
            point(px(card_x + 10.0 * zoom), px(card_y + 9.0 * zoom)),
            title_font_sz,
            palette.text_primary,
            base_font,
            text_cache,
            window,
            cx,
        );

        if matches!(status, NodeStatus::Running | NodeStatus::Error) && zoom >= 0.6 {
            let label = match status {
                NodeStatus::Running => "running",
                NodeStatus::Error => "error",
                _ => "",
            };
            let status_sz = (9.5 * zoom).clamp(6.5, 14.0);
            let approx_x = dot_x - (label.len() as f32) * status_sz * 0.58 - 6.0 * zoom;
            let _ = paint_cached_line(
                label,
                point(px(approx_x), px(card_y + 10.5 * zoom)),
                status_sz,
                status_fg,
                base_font,
                text_cache,
                window,
                cx,
            );
        }
    }

    // Ports & port labels
    let port_r = (PORT_DRAW_RADIUS_WORLD * zoom).max(3.0);
    let port_font_sz = (10.5 * zoom).clamp(6.5, 18.0);

    for (idx, port) in node.inputs.iter().enumerate() {
        let Some(anchor_world) = input_port_anchor_world(node, idx) else {
            continue;
        };
        let anchor_screen = viewport.world_to_screen(anchor_world);
        let px_x = origin_x + anchor_screen[0];
        let px_y = origin_y + anchor_screen[1];
        let color = port_color(port.port_type, palette.is_dark);
        let is_connected = connected_inputs.contains(&(node.id, port.id.as_str()));

        paint_port_circle(
            px_x,
            px_y,
            port_r,
            is_connected,
            color,
            palette.node_bg,
            palette.port_ring_bg,
            window,
        );

        if zoom >= 0.45 {
            let _ = paint_cached_line(
                &truncate_single_line(&port.label, 14),
                point(
                    px(px_x + port_r + 6.0 * zoom),
                    px(px_y - port_font_sz * 0.6),
                ),
                port_font_sz,
                palette.text_secondary,
                base_font,
                text_cache,
                window,
                cx,
            );
        }
    }

    for (idx, port) in node.outputs.iter().enumerate() {
        let Some(anchor_world) = output_port_anchor_world(node, idx) else {
            continue;
        };
        let anchor_screen = viewport.world_to_screen(anchor_world);
        let px_x = origin_x + anchor_screen[0];
        let px_y = origin_y + anchor_screen[1];
        let color = port_color(port.port_type, palette.is_dark);
        let is_connected = connected_outputs.contains(&(node.id, port.id.as_str()));

        paint_port_circle(
            px_x,
            px_y,
            port_r,
            is_connected,
            color,
            palette.node_bg,
            palette.port_ring_bg,
            window,
        );

        if zoom >= 0.45 {
            let label = truncate_single_line(&port.label, 14);
            let shaped = text_cache.get_or_shape(
                &label,
                port_font_sz,
                palette.text_secondary,
                base_font,
                window,
            );
            let exact_w = f32::from(shaped.width());
            let _ = shaped.paint(
                point(
                    px(px_x - port_r - 6.0 * zoom - exact_w),
                    px(px_y - port_font_sz * 0.6),
                ),
                px(port_font_sz * 1.25),
                TextAlign::Left,
                None,
                window,
                cx,
            );
        }
    }

    // Quiet hairline footer instead of boxed preview pill
    let port_rows = node.inputs.len().max(node.outputs.len()).max(1);
    let preview_top_world =
        node.position[1] + NODE_HEADER_HEIGHT + (port_rows as f32) * PORT_ROW_HEIGHT + 2.0;
    let preview_top_screen = viewport.world_to_screen([node.position[0], preview_top_world]);
    let preview_y = origin_y + preview_top_screen[1];
    let preview_h = ((NODE_PREVIEW_HEIGHT - 4.0) * zoom).max(8.0);

    window.paint_quad(fill(
        Bounds {
            origin: point(px(card_x + 1.0), px(preview_y)),
            size: size(px((card_w - 2.0).max(1.0)), px(1.0)),
        },
        palette.node_border.opacity(0.65),
    ));

    if zoom >= 0.45 {
        let summary = summarize_node_preview(node, status, preview, message);
        let summary_font_sz = (10.0 * zoom).clamp(6.5, 16.0);
        let summary_color = if status == NodeStatus::Error {
            status_color(NodeStatus::Error, palette.is_dark)
        } else if preview.is_some() {
            palette.text_primary
        } else {
            palette.text_secondary
        };
        let _ = paint_cached_line(
            &truncate_single_line(&summary, 30),
            point(
                px(card_x + 10.0 * zoom),
                px(preview_y + (preview_h - summary_font_sz) * 0.45),
            ),
            summary_font_sz,
            summary_color,
            base_font,
            text_cache,
            window,
            cx,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_port_circle(
    cx_px: f32,
    cy_px: f32,
    radius: f32,
    is_connected: bool,
    port_color: Hsla,
    node_bg: Hsla,
    ring_color: Hsla,
    window: &mut Window,
) {
    let bounds = Bounds {
        origin: point(px(cx_px - radius), px(cy_px - radius)),
        size: size(px(radius * 2.0), px(radius * 2.0)),
    };
    if is_connected {
        window.paint_quad(quad(
            bounds,
            Corners::all(px(radius)),
            port_color,
            Edges::all(px(1.5)),
            ring_color,
            BorderStyle::Solid,
        ));
    } else {
        window.paint_quad(quad(
            bounds,
            Corners::all(px(radius)),
            node_bg,
            Edges::all(px(1.75)),
            port_color,
            BorderStyle::Solid,
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_cached_line(
    text: &str,
    origin: Point<Pixels>,
    font_size: f32,
    color: Hsla,
    font: &Font,
    text_cache: &mut ShapedLineCache,
    window: &mut Window,
    cx: &mut App,
) -> Pixels {
    if text.is_empty() || font_size < 5.0 {
        return px(0.0);
    }
    let shaped = text_cache.get_or_shape(text, font_size, color, font, window);
    let width = shaped.width();
    let _ = shaped.paint(
        origin,
        px(font_size * 1.25),
        TextAlign::Left,
        None,
        window,
        cx,
    );
    width
}

fn summarize_node_preview(
    node: &NodeSpec,
    status: NodeStatus,
    preview: Option<&NodePreview>,
    message: Option<&str>,
) -> String {
    if status == NodeStatus::Error
        && let Some(err) = message
    {
        return format!("Err: {err}");
    }
    if let Some(prev) = preview {
        return match prev {
            NodePreview::TableSnapshot {
                columns,
                total_rows,
                ..
            } => format!("{total_rows} rows x {} cols", columns.len()),
            NodePreview::MetricsSummary(map) => {
                let parts: Vec<String> = map
                    .iter()
                    .take(2)
                    .map(|(k, v)| format!("{k}={v:.3}"))
                    .collect();
                if parts.is_empty() {
                    "Metrics ready".to_string()
                } else {
                    parts.join(", ")
                }
            }
            NodePreview::ConfusionMatrix {
                labels, metrics, ..
            } => {
                let acc = metrics
                    .get("accuracy")
                    .map(|v| format!("acc={v:.3}"))
                    .unwrap_or_else(|| "cm".to_string());
                format!("{acc} ({} classes)", labels.len())
            }
            NodePreview::LossCurve(pts) => {
                if let Some((step, val)) = pts.last() {
                    format!("Curve({} pts) #{step}={val:.3}", pts.len())
                } else {
                    "Curve(0 pts)".to_string()
                }
            }
            NodePreview::TextGeneration {
                generated,
                token_count,
                ..
            } => format!("Gen({token_count} tok): {generated}"),
            NodePreview::ModelSummary {
                model_kind,
                trainable_params,
                ..
            } => format!("{model_kind} ({})", format_param_count(*trainable_params)),
        };
    }
    if status == NodeStatus::Running {
        return message.unwrap_or("Executing...").to_string();
    }
    summarize_node_params(node)
}

fn summarize_node_params(node: &NodeSpec) -> String {
    let get_str = |key: &str| node.params.get(key).and_then(|v| v.as_str());
    match node.kind.as_str() {
        "CsvParquetLoader" => {
            let path = get_str("path").unwrap_or("synthetic");
            if path.is_empty() || path.eq_ignore_ascii_case("synthetic") {
                let rows = node
                    .params
                    .get("synthetic_rows")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(200);
                let feats = node
                    .params
                    .get("synthetic_features")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(4);
                format!("synthetic ({rows}x{feats})")
            } else {
                let fname = std::path::Path::new(path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(path);
                format!("file: {fname}")
            }
        }
        "SaveDit" | "SaveAdapterNode" => {
            let fallback = if node.kind == "SaveAdapterNode" {
                "artifacts/lora_adapter.dit"
            } else {
                "artifacts/model.dit"
            };
            let out = get_str("output_path").unwrap_or(fallback);
            format!("out: {out}")
        }
        "TrainTestSplit" => {
            let ts = node
                .params
                .get("test_size")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.2);
            let seed = node
                .params
                .get("random_state")
                .and_then(|v| v.as_u64())
                .unwrap_or(42);
            format!("test={ts}, seed={seed}")
        }
        "Ridge" | "RidgeClassifier" | "Lasso" | "ElasticNet" => {
            let alpha = node
                .params
                .get("alpha")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            format!("alpha={alpha}")
        }
        "PCA" | "TruncatedSVD" | "KernelPCA" | "NMF" | "TSNE" | "MDS" => {
            let k = node
                .params
                .get("n_components")
                .and_then(|v| v.as_u64())
                .unwrap_or(2);
            format!("n_components={k}")
        }
        "KMeans" | "MiniBatchKMeans" | "AgglomerativeClustering" => {
            let k = node
                .params
                .get("n_clusters")
                .and_then(|v| v.as_u64())
                .unwrap_or(3);
            format!("k={k}")
        }
        "RlEnvNode" => get_str("env_kind").unwrap_or("CartPole").to_string(),
        "RlAgentNode" | "RlTabularAgentNode" => {
            get_str("algorithm").unwrap_or(&node.kind).to_string()
        }
        _ => {
            let parts: Vec<String> = node
                .params
                .iter()
                .filter(|(k, _)| k.as_str() != "device")
                .take(2)
                .map(|(k, v)| match v {
                    serde_json::Value::String(s) => format!("{k}={s}"),
                    other => format!("{k}={other}"),
                })
                .collect();
            if parts.is_empty() {
                node.kind.clone()
            } else {
                parts.join(", ")
            }
        }
    }
}

fn truncate_single_line(text: &str, max_chars: usize) -> String {
    let single = text.replace(['\n', '\r'], " ");
    let mut chars = single.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}...")
    } else {
        collected
    }
}

fn format_param_count(params: u64) -> String {
    if params >= 1_000_000_000 {
        format!("{:.2}B", (params as f64) / 1e9)
    } else if params >= 1_000_000 {
        format!("{:.2}M", (params as f64) / 1e6)
    } else if params >= 1_000 {
        format!("{:.1}K", (params as f64) / 1e3)
    } else {
        format!("{params}p")
    }
}

fn estimate_preflight_safe(graph: &CanvasGraph) -> PreflightReport {
    PreflightEstimator::default()
        .estimate(graph)
        .unwrap_or_else(|err| PreflightReport {
            topological_order: Vec::new(),
            nodes: Vec::new(),
            total_params: 0,
            trainable_params: 0,
            peak_ram_mb: 0.0,
            peak_vram_mb: 0.0,
            warnings: vec![okure_canvas::PreflightWarning {
                node_id: None,
                severity: WarningSeverity::Critical,
                message: err.to_string(),
            }],
        })
}

fn all_codegen_targets() -> [(CodegenTarget, &'static str); 4] {
    [
        (CodegenTarget::PythonLocal, "Python Local"),
        (CodegenTarget::PythonKaggleOvernight, "Kaggle Overnight"),
        (CodegenTarget::PythonColab, "Google Colab"),
        (CodegenTarget::RustEvcxr, "Rust evcxr"),
    ]
}

fn codegen_target_short_label(target: CodegenTarget) -> &'static str {
    match target {
        CodegenTarget::PythonLocal => "Python",
        CodegenTarget::PythonKaggleOvernight => "Kaggle",
        CodegenTarget::PythonColab => "Colab",
        CodegenTarget::RustEvcxr => "evcxr",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_grid_step_doubles_when_zoomed_out() {
        let base = compute_grid_step_world(1.0);
        assert!((base - GRID_SPACING_WORLD).abs() < f32::EPSILON);

        let zoomed_out = compute_grid_step_world(0.25);
        assert!(zoomed_out * 0.25 >= MIN_GRID_STEP_PX);
        assert!(zoomed_out > GRID_SPACING_WORLD);
    }

    #[test]
    fn font_quantization_snaps_to_half_px() {
        assert_eq!(quantize_font_half_px(12.0), 24);
        assert_eq!(quantize_font_half_px(12.24), 24);
        assert_eq!(quantize_font_half_px(12.26), 25);
        assert_eq!(quantize_font_half_px(2.0), 10);
    }
}
