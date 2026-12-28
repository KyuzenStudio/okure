use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use gpui_kit::component::ActiveTheme;
use gpui_kit::component::Sizable;
use gpui_kit::component::StyledExt;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::label::Label;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::{
    App, AppContext, BorderStyle, Bounds, Context, Corners, Edges, Entity, EventEmitter,
    FocusHandle, Focusable, Font, Hsla, InteractiveElement, IntoElement, KeyDownEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, PinchEvent, Pixels,
    Point, Render, ScrollDelta, ScrollEvent, ShapedLine, SharedString, StatefulInteractiveElement,
    Styled, Subscription, TextAlign, TextRun, Window, canvas, div, fill, hsla, point, px, quad,
    size,
};
use okure_canvas::{
    CanvasExecEvent, CanvasGraph, CodegenTarget, EdgeId, NodeCatalog, NodeId, NodePreview,
    NodeSpec, NodeStatus, NodeTemplate, PortDirection, PortType, PreflightEstimator,
    PreflightReport, WarningSeverity,
};

use crate::colors::{CanvasPalette, category_accent, port_color, status_color};
use crate::state::{
    CanvasViewportState, DEFAULT_NODE_WIDTH, GRID_SPACING_WORLD, MAX_COLLAPSED_PARAMS,
    NODE_HEADER_HEIGHT, NODE_PREVIEW_HEIGHT, PORT_DRAW_RADIUS_WORLD, ParamWidgetAction,
    PendingWire, PortHit, bezier_control_points, expand_toggle_rect_world, find_port_anchor_world,
    format_param_value, input_port_anchor_world, is_path_param_key, node_bounds_world_expanded,
    node_bounds_world_with_footer, node_header_run_rect_world, output_port_anchor_world,
    param_enum_choices, param_row_rect_world, param_value_rect_world, parse_inline_param_value,
    pretty_param_label, preview_section_top_world, snap_world_pos, step_numeric_value,
    visible_param_keys,
};

/// Minimum on-screen grid spacing in pixels before LOD doubles world step size.
const MIN_GRID_STEP_PX: f32 = 24.0;
const MAX_SHAPED_TEXT_CACHE_ENTRIES: usize = 512;
const MAX_UNDO_HISTORY: usize = 50;
const EDGE_HIT_THRESHOLD_PX: f32 = 8.0;
const MINIMAP_WIDTH: f32 = 164.0;
const MINIMAP_HEIGHT: f32 = 104.0;

/// Events emitted by [`CanvasView`] for the host application (`okure-app`).
#[derive(Debug, Clone)]
pub enum CanvasViewEvent {
    RunNativeRequested(CanvasGraph),
    RunSubgraphRequested(CanvasGraph),
    StopRequested,
    ExportNotebookRequested(CanvasGraph, CodegenTarget),
    RunKaggleOvernightRequested(CanvasGraph),
    SelectionChanged(Option<NodeId>),
    GraphChanged(CanvasGraph),
    BrowseParamPathRequested {
        node_id: NodeId,
        key: String,
        is_save: bool,
        current_value: String,
    },
}

struct InlineParamEdit {
    node_id: NodeId,
    key: String,
    input: Entity<InputState>,
    _sub: Subscription,
}

#[derive(Debug, Clone)]
struct EnumParamPopup {
    node_id: NodeId,
    key: String,
    choices: &'static [&'static str],
    selected_idx: usize,
}

#[derive(Debug, Clone)]
enum DragMode {
    Pan {
        last_screen: [f32; 2],
    },
    MoveNodes {
        origins: Vec<(NodeId, [f32; 2])>,
        start_world: [f32; 2],
        moved: bool,
        snapshot_before: CanvasGraph,
    },
    Marquee {
        start_screen: [f32; 2],
        cur_screen: [f32; 2],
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

/// Interactive 120 FPS GPUI pan/zoom Bezier node canvas.
pub struct CanvasView {
    focus_handle: FocusHandle,
    scene: Rc<RefCell<CanvasSceneData>>,
    text_cache: Rc<RefCell<ShapedLineCache>>,
    viewport: CanvasViewportState,
    target_viewport: Option<CanvasViewportState>,
    camera_anim_scheduled: bool,
    selected_nodes: HashSet<NodeId>,
    primary_selected: Option<NodeId>,
    selected_edge: Option<EdgeId>,
    hovered_node: Option<NodeId>,
    hovered_port: Option<PortHit>,
    hovered_edge: Option<EdgeId>,
    expanded_nodes: HashSet<NodeId>,
    hovered_param: Option<(NodeId, String)>,
    inline_edit: Option<InlineParamEdit>,
    enum_popup: Option<EnumParamPopup>,
    undo_stack: Vec<CanvasGraph>,
    redo_stack: Vec<CanvasGraph>,
    snap_to_grid: bool,
    show_minimap: bool,
    preflight: PreflightReport,
    is_running: bool,
    export_target: CodegenTarget,
    drag_mode: Option<DragMode>,
    right_press_screen: Option<[f32; 2]>,
    context_menu_pos: Option<[f32; 2]>,
    context_menu_group: Option<String>,
    context_menu_edge: Option<EdgeId>,
    quick_add_pos: Option<[f32; 2]>,
    quick_add_query: String,
    quick_add_selected: usize,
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
            target_viewport: None,
            camera_anim_scheduled: false,
            selected_nodes: HashSet::new(),
            primary_selected: None,
            selected_edge: None,
            hovered_node: None,
            hovered_port: None,
            hovered_edge: None,
            expanded_nodes: HashSet::new(),
            hovered_param: None,
            inline_edit: None,
            enum_popup: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            snap_to_grid: true,
            show_minimap: false,
            preflight,
            is_running: false,
            export_target: CodegenTarget::PythonLocal,
            drag_mode: None,
            right_press_screen: None,
            context_menu_pos: None,
            context_menu_group: None,
            context_menu_edge: None,
            quick_add_pos: None,
            quick_add_query: String::new(),
            quick_add_selected: 0,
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
        self.selected_nodes.clear();
        self.primary_selected = None;
        self.selected_edge = None;
        self.hovered_node = None;
        self.hovered_port = None;
        self.hovered_edge = None;
        self.target_viewport = None;
        self.expanded_nodes.clear();
        self.hovered_param = None;
        self.inline_edit = None;
        self.enum_popup = None;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.drag_mode = None;
        self.needs_initial_fit = true;
        self.refresh_preflight();
        cx.emit(CanvasViewEvent::SelectionChanged(None));
        cx.emit(CanvasViewEvent::GraphChanged(emitted));
        cx.notify();
    }

    fn push_undo_snapshot(&mut self, snapshot: CanvasGraph) {
        if self.undo_stack.len() >= MAX_UNDO_HISTORY {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(snapshot);
        self.redo_stack.clear();
    }

    /// Returns `true` when at least one undo step is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// Returns `true` when at least one redo step is available.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Restores the previous graph snapshot from the undo stack.
    pub fn undo(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        let current = self.scene.borrow().graph.clone();
        self.redo_stack.push(current);
        self.apply_restored_graph(prev, cx);
        true
    }

    /// Re-applies the next graph snapshot from the redo stack.
    pub fn redo(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let current = self.scene.borrow().graph.clone();
        self.undo_stack.push(current);
        self.apply_restored_graph(next, cx);
        true
    }

    fn apply_restored_graph(&mut self, restored: CanvasGraph, cx: &mut Context<Self>) {
        let emitted = {
            let mut scene = self.scene.borrow_mut();
            scene.graph = restored;
            let live_ids: HashSet<NodeId> = scene.graph.nodes.iter().map(|n| n.id).collect();
            scene.node_statuses.retain(|id, _| live_ids.contains(id));
            scene.node_previews.retain(|id, _| live_ids.contains(id));
            scene.node_messages.retain(|id, _| live_ids.contains(id));
            scene.graph.clone()
        };
        self.selected_nodes.retain(|id| emitted.node(*id).is_some());
        if self
            .primary_selected
            .is_some_and(|id| !self.selected_nodes.contains(&id))
        {
            self.primary_selected = self.selected_nodes.iter().next().copied();
            cx.emit(CanvasViewEvent::SelectionChanged(self.primary_selected));
        }
        self.selected_edge = None;
        self.hovered_edge = None;
        self.expanded_nodes.retain(|id| emitted.node(*id).is_some());
        self.hovered_param = None;
        self.inline_edit = None;
        self.enum_popup = None;
        self.refresh_preflight();
        cx.emit(CanvasViewEvent::GraphChanged(emitted));
        cx.notify();
    }

    /// Automatically lays out all nodes left-to-right by topological layer and fits the viewport.
    pub fn auto_layout(&mut self, cx: &mut Context<Self>) {
        let snapshot = self.scene.borrow().graph.clone();
        if snapshot.nodes.is_empty() {
            return;
        }
        self.push_undo_snapshot(snapshot);
        let emitted = {
            let mut scene = self.scene.borrow_mut();
            scene.graph.auto_layout_dag();
            scene.graph.clone()
        };
        self.refresh_preflight();
        self.fit_view(cx);
        cx.emit(CanvasViewEvent::GraphChanged(emitted));
    }

    /// Duplicates all currently selected nodes (including internal edges) and selects the copies.
    pub fn duplicate_selected(&mut self, cx: &mut Context<Self>) -> usize {
        let ids: Vec<NodeId> = self.selected_nodes.iter().copied().collect();
        if ids.is_empty() {
            return 0;
        }
        let snapshot = self.scene.borrow().graph.clone();
        self.push_undo_snapshot(snapshot);
        let (created, emitted) = {
            let mut scene = self.scene.borrow_mut();
            let offset = if self.snap_to_grid {
                [GRID_SPACING_WORLD * 2.0, GRID_SPACING_WORLD * 2.0]
            } else {
                [36.0, 36.0]
            };
            let created = scene.graph.duplicate_nodes(&ids, offset);
            for &id in &created {
                scene.node_statuses.insert(id, NodeStatus::Idle);
            }
            (created, scene.graph.clone())
        };
        if created.is_empty() {
            return 0;
        }
        self.selected_nodes = created.iter().copied().collect();
        self.primary_selected = created.first().copied();
        self.selected_edge = None;
        self.refresh_preflight();
        cx.emit(CanvasViewEvent::SelectionChanged(self.primary_selected));
        cx.emit(CanvasViewEvent::GraphChanged(emitted));
        cx.notify();
        created.len()
    }

    /// Opens the floating Quick-Add node search palette at the viewport center.
    pub fn open_quick_add_at_center(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.focus_handle.focus(window, cx);
        let sz = self.current_viewport_size();
        self.open_quick_add_at([sz[0] * 0.5, sz[1] * 0.35], cx);
    }

    fn open_quick_add_at(&mut self, screen: [f32; 2], cx: &mut Context<Self>) {
        self.context_menu_pos = None;
        self.context_menu_group = None;
        self.context_menu_edge = None;
        self.quick_add_pos = Some(screen);
        self.quick_add_query.clear();
        self.quick_add_selected = 0;
        cx.notify();
    }

    /// Toggles snap-to-grid alignment during node dragging and insertion.
    pub fn toggle_snap_to_grid(&mut self, cx: &mut Context<Self>) {
        self.snap_to_grid = !self.snap_to_grid;
        cx.notify();
    }

    /// Toggles the floating bottom-left minimap overlay.
    pub fn toggle_minimap(&mut self, cx: &mut Context<Self>) {
        self.show_minimap = !self.show_minimap;
        cx.notify();
    }

    /// Cycles the active notebook export target (`Python Local` -> `Rust Evcxr` -> `Kaggle`).
    pub fn cycle_export_target(&mut self, cx: &mut Context<Self>) -> CodegenTarget {
        self.export_target = match self.export_target {
            CodegenTarget::PythonLocal => CodegenTarget::RustEvcxr,
            CodegenTarget::RustEvcxr => CodegenTarget::PythonKaggleOvernight,
            CodegenTarget::PythonKaggleOvernight | CodegenTarget::PythonColab => {
                CodegenTarget::PythonLocal
            }
        };
        cx.notify();
        self.export_target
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
        let snapshot_before = self.scene.borrow().graph.clone();

        let added = {
            let mut scene = self.scene.borrow_mut();
            let stagger = if staggered {
                ((scene.graph.nodes.len() % 5) as f32) * 26.0
            } else {
                0.0
            };
            let raw_pos = [
                target_world[0] - DEFAULT_NODE_WIDTH * 0.5 + stagger,
                target_world[1] - 40.0 + stagger,
            ];
            let pos = if self.snap_to_grid {
                snap_world_pos(raw_pos, GRID_SPACING_WORLD)
            } else {
                raw_pos
            };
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
            self.push_undo_snapshot(snapshot_before);
            self.selected_nodes.clear();
            self.selected_nodes.insert(node_id);
            self.primary_selected = Some(node_id);
            self.selected_edge = None;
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
        let snapshot_before = self.scene.borrow().graph.clone();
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
            self.push_undo_snapshot(snapshot_before);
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

    /// Returns the primary selected [`NodeId`], if any.
    pub fn selected_node(&self) -> Option<NodeId> {
        self.primary_selected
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

    /// Returns the active notebook export target.
    pub fn export_target(&self) -> CodegenTarget {
        self.export_target
    }

    /// Updates the active notebook export target.
    pub fn set_export_target(&mut self, target: CodegenTarget, cx: &mut Context<Self>) {
        self.export_target = target;
        cx.notify();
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
        self.selected_nodes.clear();
        if let Some(id) = next {
            self.selected_nodes.insert(id);
        }
        if self.primary_selected != next {
            self.primary_selected = next;
            cx.emit(CanvasViewEvent::SelectionChanged(next));
        }
    }

    fn toggle_node_selection(&mut self, id: NodeId, cx: &mut Context<Self>) {
        if self.selected_nodes.contains(&id) {
            self.selected_nodes.remove(&id);
            if self.primary_selected == Some(id) {
                self.primary_selected = self.selected_nodes.iter().next().copied();
                cx.emit(CanvasViewEvent::SelectionChanged(self.primary_selected));
            }
        } else {
            self.selected_nodes.insert(id);
            self.primary_selected = Some(id);
            cx.emit(CanvasViewEvent::SelectionChanged(Some(id)));
        }
    }

    fn delete_selected_nodes(&mut self, cx: &mut Context<Self>) {
        let ids: Vec<NodeId> = self.selected_nodes.iter().copied().collect();
        if ids.is_empty() {
            return;
        }
        let snapshot_before = self.scene.borrow().graph.clone();
        let removed_any = {
            let mut scene = self.scene.borrow_mut();
            let mut any = false;
            for id in &ids {
                if scene.graph.remove_node(*id) {
                    scene.node_statuses.remove(id);
                    scene.node_previews.remove(id);
                    scene.node_messages.remove(id);
                    any = true;
                }
            }
            any.then(|| scene.graph.clone())
        };
        if let Some(snapshot) = removed_any {
            self.push_undo_snapshot(snapshot_before);
            self.selected_nodes.clear();
            self.primary_selected = None;
            self.selected_edge = None;
            cx.emit(CanvasViewEvent::SelectionChanged(None));
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::GraphChanged(snapshot));
            cx.notify();
        }
    }

    fn disconnect_edge_by_id(&mut self, edge_id: EdgeId, cx: &mut Context<Self>) {
        let snapshot_before = self.scene.borrow().graph.clone();
        let updated = {
            let mut scene = self.scene.borrow_mut();
            scene.graph.disconnect(edge_id).then(|| scene.graph.clone())
        };
        if let Some(snapshot) = updated {
            self.push_undo_snapshot(snapshot_before);
            if self.selected_edge == Some(edge_id) {
                self.selected_edge = None;
            }
            if self.hovered_edge == Some(edge_id) {
                self.hovered_edge = None;
            }
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::GraphChanged(snapshot));
            cx.notify();
        }
    }

    fn run_up_to_node(&mut self, node_id: NodeId, cx: &mut Context<Self>) {
        let sub = self.scene.borrow().graph.subgraph_up_to(node_id);
        if !sub.nodes.is_empty() {
            cx.emit(CanvasViewEvent::RunSubgraphRequested(sub));
        }
    }

    fn fit_view(&mut self, cx: &mut Context<Self>) {
        self.target_viewport = None;
        let size = self.current_viewport_size();
        {
            let scene = self.scene.borrow();
            self.viewport
                .fit_to_graph_expanded(&scene.graph, &self.expanded_nodes, size, 48.0);
        }
        self.needs_initial_fit = false;
        cx.notify();
    }

    fn animate_fit_view(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let size = self.current_viewport_size();
        let mut target = self.viewport;
        {
            let scene = self.scene.borrow();
            target.fit_to_graph_expanded(&scene.graph, &self.expanded_nodes, size, 48.0);
        }
        self.needs_initial_fit = false;
        self.animate_viewport_to(target, window, cx);
    }

    fn animate_viewport_to(
        &mut self,
        target: CanvasViewportState,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if cx.reduce_motion() {
            self.viewport = target;
            self.target_viewport = None;
            cx.notify();
            return;
        }
        self.target_viewport = Some(target);
        self.schedule_camera_animation(window, cx);
    }

    fn schedule_camera_animation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.camera_anim_scheduled {
            return;
        }
        self.camera_anim_scheduled = true;
        let weak = cx.weak_entity();
        window.on_next_frame(move |window, cx| {
            let _ = weak.update(cx, |this, cx| {
                this.camera_anim_scheduled = false;
                this.tick_camera_animation(window, cx);
            });
        });
    }

    fn tick_camera_animation(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(target) = self.target_viewport else {
            return;
        };
        let dx = target.pan[0] - self.viewport.pan[0];
        let dy = target.pan[1] - self.viewport.pan[1];
        let dz = target.zoom - self.viewport.zoom;

        if dx.abs() < 0.35 && dy.abs() < 0.35 && dz.abs() < 0.0015 {
            self.viewport = target;
            self.target_viewport = None;
            cx.notify();
            return;
        }

        // Smooth critically-damped feel (~28% per frame at 60-120fps)
        const ALPHA: f32 = 0.28;
        self.viewport.pan[0] += dx * ALPHA;
        self.viewport.pan[1] += dy * ALPHA;
        self.viewport.zoom += dz * ALPHA;
        cx.notify();
        self.schedule_camera_animation(window, cx);
    }

    fn commit_inline_edit(
        &mut self,
        refocus_canvas: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(edit) = self.inline_edit.take() else {
            return;
        };
        let raw = edit.input.read(cx).value().to_string();
        let prev = self
            .scene
            .borrow()
            .graph
            .node(edit.node_id)
            .and_then(|n| n.params.get(&edit.key).cloned());
        if let Some(prev_val) = prev {
            let next_val = parse_inline_param_value(&raw, &prev_val);
            if next_val != prev_val {
                self.update_node_param(edit.node_id, &edit.key, next_val, cx);
            }
        }
        if refocus_canvas {
            self.focus_handle.focus(window, cx);
        }
        cx.notify();
    }

    fn cancel_inline_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.inline_edit.take().is_some() {
            self.focus_handle.focus(window, cx);
            cx.notify();
        }
    }

    fn begin_inline_edit(
        &mut self,
        node_id: NodeId,
        key: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_inline_edit(false, window, cx);
        self.enum_popup = None;
        let initial = self
            .scene
            .borrow()
            .graph
            .node(node_id)
            .and_then(|n| n.params.get(&key))
            .map(format_param_value)
            .unwrap_or_default();

        let input = cx.new(|cx| InputState::new(window, cx));
        input.update(cx, |state, cx| {
            state.set_value(initial, window, cx);
        });
        let sub = cx.subscribe_in(&input, window, |this, _, event, window, cx| match event {
            InputEvent::PressEnter { .. } => {
                this.commit_inline_edit(true, window, cx);
            }
            InputEvent::Blur => {
                this.commit_inline_edit(false, window, cx);
            }
            _ => {}
        });
        let focus = input.read(cx).focus_handle(cx).clone();
        focus.focus(window, cx);
        self.inline_edit = Some(InlineParamEdit {
            node_id,
            key,
            input,
            _sub: sub,
        });
        cx.notify();
    }

    fn advance_inline_edit(&mut self, backward: bool, window: &mut Window, cx: &mut Context<Self>) {
        let Some((node_id, current_key)) = self
            .inline_edit
            .as_ref()
            .map(|e| (e.node_id, e.key.clone()))
        else {
            return;
        };
        self.commit_inline_edit(false, window, cx);
        let next_key = {
            let scene = self.scene.borrow();
            scene.graph.node(node_id).and_then(|node| {
                let (vis, _) = visible_param_keys(node, self.expanded_nodes.contains(&node_id));
                let editable: Vec<String> = vis
                    .into_iter()
                    .filter(|k| {
                        node.params.get(k).is_some_and(|v| !v.is_boolean())
                            && param_enum_choices(&node.kind, k).is_empty()
                    })
                    .collect();
                if editable.len() <= 1 {
                    return None;
                }
                let pos = editable.iter().position(|k| k == &current_key)?;
                let next_ix = if backward {
                    if pos == 0 {
                        editable.len() - 1
                    } else {
                        pos - 1
                    }
                } else {
                    (pos + 1) % editable.len()
                };
                editable.get(next_ix).cloned()
            })
        };
        if let Some(key) = next_key {
            self.begin_inline_edit(node_id, key, window, cx);
        } else {
            self.focus_handle.focus(window, cx);
        }
    }

    fn param_value_screen_rect(&self, node_id: NodeId, key: &str) -> Option<[f32; 4]> {
        let scene = self.scene.borrow();
        let node = scene.graph.node(node_id)?;
        let expanded = self.expanded_nodes.contains(&node_id);
        let (vis, _) = visible_param_keys(node, expanded);
        let row_idx = vis.iter().position(|k| k == key)?;
        let r = param_value_rect_world(node, row_idx);
        let tl = self.viewport.world_to_screen([r.x, r.y]);
        let br = self.viewport.world_to_screen([r.right(), r.bottom()]);
        Some([
            tl[0],
            tl[1],
            (br[0] - tl[0]).max(48.0),
            (br[1] - tl[1]).max(18.0),
        ])
    }

    fn handle_left_mouse_down(
        &mut self,
        event: &MouseDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.commit_inline_edit(false, window, cx);
        self.enum_popup = None;
        self.target_viewport = None;
        self.focus_handle.focus(window, cx);
        self.context_menu_pos = None;
        self.context_menu_group = None;
        self.context_menu_edge = None;
        self.quick_add_pos = None;
        let screen = self.local_screen_pos(event.position);
        let shift = event.modifiers.shift;
        let alt = event.modifiers.alt;

        enum HitOutcome {
            StartOutputWire(PendingWire, NodeId),
            RerouteInputWire(PendingWire, CanvasGraph, CanvasGraph),
            ParamWidget(crate::state::ParamHit),
            MoveNode(NodeId),
            SelectEdge(EdgeId),
            EmptyCanvas,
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
                            let before = scene.graph.clone();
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
                            HitOutcome::RerouteInputWire(wire, before, scene.graph.clone())
                        } else if let Some(node_id) = self.viewport.hit_test_node_expanded(
                            &scene.graph,
                            &self.expanded_nodes,
                            screen,
                        ) {
                            HitOutcome::MoveNode(node_id)
                        } else {
                            HitOutcome::EmptyCanvas
                        }
                    }
                }
            } else if !shift
                && !alt
                && let Some(param_hit) =
                    self.viewport
                        .hit_test_param(&scene.graph, &self.expanded_nodes, screen)
            {
                HitOutcome::ParamWidget(param_hit)
            } else if let Some(node_id) =
                self.viewport
                    .hit_test_node_expanded(&scene.graph, &self.expanded_nodes, screen)
            {
                HitOutcome::MoveNode(node_id)
            } else if let Some(edge_id) =
                self.viewport
                    .hit_test_edge(&scene.graph, screen, EDGE_HIT_THRESHOLD_PX)
            {
                HitOutcome::SelectEdge(edge_id)
            } else {
                HitOutcome::EmptyCanvas
            }
        };

        match outcome {
            HitOutcome::StartOutputWire(wire, node_id) => {
                self.selected_edge = None;
                self.set_selection(Some(node_id), cx);
                self.drag_mode = Some(DragMode::Wire(wire));
            }
            HitOutcome::RerouteInputWire(wire, before_graph, updated_graph) => {
                self.selected_edge = None;
                self.push_undo_snapshot(before_graph);
                self.refresh_preflight();
                cx.emit(CanvasViewEvent::GraphChanged(updated_graph));
                self.drag_mode = Some(DragMode::Wire(wire));
            }
            HitOutcome::ParamWidget(hit) => {
                self.selected_edge = None;
                self.set_selection(Some(hit.node_id), cx);
                self.drag_mode = None;
                match hit.action {
                    ParamWidgetAction::RunNode => {
                        self.run_up_to_node(hit.node_id, cx);
                    }
                    ParamWidgetAction::ToggleExpand => {
                        if !self.expanded_nodes.remove(&hit.node_id) {
                            self.expanded_nodes.insert(hit.node_id);
                        }
                    }
                    ParamWidgetAction::ToggleBool => {
                        let next = self
                            .scene
                            .borrow()
                            .graph
                            .node(hit.node_id)
                            .and_then(|n| n.params.get(&hit.key))
                            .and_then(|v| v.as_bool())
                            .map(|b| serde_json::Value::Bool(!b));
                        if let Some(val) = next {
                            self.update_node_param(hit.node_id, &hit.key, val, cx);
                        }
                    }
                    ParamWidgetAction::StepMinus | ParamWidgetAction::StepPlus => {
                        let sign = if hit.action == ParamWidgetAction::StepPlus {
                            1
                        } else {
                            -1
                        };
                        let next = self
                            .scene
                            .borrow()
                            .graph
                            .node(hit.node_id)
                            .and_then(|n| n.params.get(&hit.key))
                            .map(|v| step_numeric_value(v, sign));
                        if let Some(val) = next {
                            self.update_node_param(hit.node_id, &hit.key, val, cx);
                        }
                    }
                    ParamWidgetAction::OpenEnumMenu => {
                        let info = self.scene.borrow().graph.node(hit.node_id).map(|n| {
                            let choices = param_enum_choices(&n.kind, &hit.key);
                            let cur = n
                                .params
                                .get(&hit.key)
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let idx = choices.iter().position(|c| *c == cur).unwrap_or(0);
                            (choices, idx)
                        });
                        if let Some((choices, selected_idx)) = info
                            && !choices.is_empty()
                        {
                            self.enum_popup = Some(EnumParamPopup {
                                node_id: hit.node_id,
                                key: hit.key,
                                choices,
                                selected_idx,
                            });
                        }
                    }
                    ParamWidgetAction::EditText => {
                        self.begin_inline_edit(hit.node_id, hit.key, window, cx);
                        return;
                    }
                    ParamWidgetAction::BrowsePath { is_save } => {
                        let current_value = self
                            .scene
                            .borrow()
                            .graph
                            .node(hit.node_id)
                            .and_then(|n| n.params.get(&hit.key))
                            .map(format_param_value)
                            .unwrap_or_default();
                        cx.emit(CanvasViewEvent::BrowseParamPathRequested {
                            node_id: hit.node_id,
                            key: hit.key,
                            is_save,
                            current_value,
                        });
                    }
                }
            }
            HitOutcome::MoveNode(node_id) => {
                self.selected_edge = None;
                if shift {
                    self.toggle_node_selection(node_id, cx);
                } else if !self.selected_nodes.contains(&node_id) {
                    self.set_selection(Some(node_id), cx);
                } else if self.primary_selected != Some(node_id) {
                    self.primary_selected = Some(node_id);
                    cx.emit(CanvasViewEvent::SelectionChanged(Some(node_id)));
                }
                let world = self.viewport.screen_to_world(screen);
                let (origins, snapshot_before) = {
                    let scene = self.scene.borrow();
                    let origins = self
                        .selected_nodes
                        .iter()
                        .filter_map(|&id| scene.graph.node(id).map(|n| (id, n.position)))
                        .collect();
                    (origins, scene.graph.clone())
                };
                self.drag_mode = Some(DragMode::MoveNodes {
                    origins,
                    start_world: world,
                    moved: false,
                    snapshot_before,
                });
            }
            HitOutcome::SelectEdge(edge_id) => {
                self.set_selection(None, cx);
                self.selected_edge = Some(edge_id);
                self.drag_mode = None;
            }
            HitOutcome::EmptyCanvas => {
                self.selected_edge = None;
                if event.click_count >= 2 && !alt && !shift {
                    self.open_quick_add_at(screen, cx);
                    return;
                }
                if alt {
                    self.drag_mode = Some(DragMode::Pan {
                        last_screen: screen,
                    });
                } else {
                    if !shift {
                        self.set_selection(None, cx);
                    }
                    self.drag_mode = Some(DragMode::Marquee {
                        start_screen: screen,
                        cur_screen: screen,
                    });
                }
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
        self.commit_inline_edit(false, window, cx);
        self.enum_popup = None;
        self.target_viewport = None;
        self.focus_handle.focus(window, cx);
        self.context_menu_pos = None;
        self.context_menu_group = None;
        self.context_menu_edge = None;
        self.quick_add_pos = None;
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
                let (hit_node, hit_edge) = {
                    let scene = self.scene.borrow();
                    let n = self.viewport.hit_test_node_expanded(
                        &scene.graph,
                        &self.expanded_nodes,
                        screen,
                    );
                    let e = if n.is_none() {
                        self.viewport
                            .hit_test_edge(&scene.graph, screen, EDGE_HIT_THRESHOLD_PX)
                    } else {
                        None
                    };
                    (n, e)
                };
                if let Some(node_id) = hit_node {
                    if !self.selected_nodes.contains(&node_id) {
                        self.set_selection(Some(node_id), cx);
                    }
                    self.selected_edge = None;
                    self.context_menu_edge = None;
                } else if let Some(edge_id) = hit_edge {
                    self.selected_edge = Some(edge_id);
                    self.context_menu_edge = Some(edge_id);
                } else {
                    self.context_menu_edge = None;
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
        let screen = self.local_screen_pos(event.position);
        let Some(mode) = self.drag_mode.take() else {
            let (next_hovered_node, next_hovered_port, next_hovered_edge, next_hovered_param) = {
                let scene = self.scene.borrow();
                let port = self.viewport.hit_test_port(&scene.graph, screen);
                let param = if port.is_none() {
                    self.viewport
                        .hit_test_param(&scene.graph, &self.expanded_nodes, screen)
                        .map(|h| (h.node_id, h.key))
                } else {
                    None
                };
                let node = self.viewport.hit_test_node_expanded(
                    &scene.graph,
                    &self.expanded_nodes,
                    screen,
                );
                let edge = if port.is_none() && param.is_none() && node.is_none() {
                    self.viewport
                        .hit_test_edge(&scene.graph, screen, EDGE_HIT_THRESHOLD_PX)
                } else {
                    None
                };
                (node, port, edge, param)
            };
            if self.hovered_node != next_hovered_node
                || self.hovered_port != next_hovered_port
                || self.hovered_edge != next_hovered_edge
                || self.hovered_param != next_hovered_param
            {
                self.hovered_node = next_hovered_node;
                self.hovered_port = next_hovered_port;
                self.hovered_edge = next_hovered_edge;
                self.hovered_param = next_hovered_param;
                cx.notify();
            }
            return;
        };

        match mode {
            DragMode::Pan { last_screen } => {
                let delta = [screen[0] - last_screen[0], screen[1] - last_screen[1]];
                self.viewport.pan_by(delta);
                self.drag_mode = Some(DragMode::Pan {
                    last_screen: screen,
                });
                cx.notify();
            }
            DragMode::MoveNodes {
                origins,
                start_world,
                mut moved,
                snapshot_before,
            } => {
                let world = self.viewport.screen_to_world(screen);
                let dx = world[0] - start_world[0];
                let dy = world[1] - start_world[1];
                if dx.abs() > 0.5 || dy.abs() > 0.5 {
                    let mut scene = self.scene.borrow_mut();
                    for &(node_id, origin_pos) in &origins {
                        if let Some(node) = scene.graph.node_mut(node_id) {
                            // Drag smoothly 1:1 with the cursor; snap gently on drop when Snap is enabled.
                            node.position = [origin_pos[0] + dx, origin_pos[1] + dy];
                            moved = true;
                        }
                    }
                }
                self.drag_mode = Some(DragMode::MoveNodes {
                    origins,
                    start_world,
                    moved,
                    snapshot_before,
                });
                cx.notify();
            }
            DragMode::Marquee { start_screen, .. } => {
                let rect = [start_screen[0], start_screen[1], screen[0], screen[1]];
                let hits = {
                    let scene = self.scene.borrow();
                    self.viewport.nodes_in_screen_rect_expanded(
                        &scene.graph,
                        &self.expanded_nodes,
                        rect,
                    )
                };
                self.selected_nodes = hits.iter().copied().collect();
                let next_primary = hits.first().copied();
                if self.primary_selected != next_primary {
                    self.primary_selected = next_primary;
                    cx.emit(CanvasViewEvent::SelectionChanged(next_primary));
                }
                self.drag_mode = Some(DragMode::Marquee {
                    start_screen,
                    cur_screen: screen,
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
            DragMode::Pan { .. } | DragMode::Marquee { .. } => {}
            DragMode::MoveNodes {
                origins,
                moved,
                snapshot_before,
                ..
            } => {
                if moved {
                    if self.snap_to_grid {
                        let mut scene = self.scene.borrow_mut();
                        for &(node_id, _) in &origins {
                            if let Some(node) = scene.graph.node_mut(node_id) {
                                node.position = snap_world_pos(node.position, GRID_SPACING_WORLD);
                            }
                        }
                    }
                    self.push_undo_snapshot(snapshot_before);
                    self.refresh_preflight();
                    let snapshot = self.scene.borrow().graph.clone();
                    cx.emit(CanvasViewEvent::GraphChanged(snapshot));
                }
            }
            DragMode::Wire(wire) => {
                if wire.is_compatible {
                    let snapshot_before = self.scene.borrow().graph.clone();
                    let committed = {
                        let mut scene = self.scene.borrow_mut();
                        if wire.commit(&mut scene.graph).is_ok() {
                            Some(scene.graph.clone())
                        } else {
                            None
                        }
                    };
                    if let Some(snapshot) = committed {
                        self.push_undo_snapshot(snapshot_before);
                        self.refresh_preflight();
                        cx.emit(CanvasViewEvent::GraphChanged(snapshot));
                    }
                }
            }
        }
        cx.notify();
    }

    fn handle_scroll(&mut self, event: &ScrollEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_inline_edit(false, window, cx);
        self.enum_popup = None;
        let screen = self.local_screen_pos(event.position);
        let dy = match event.delta {
            ScrollDelta::Pixels(pt) => f32::from(pt.y),
            ScrollDelta::Lines(pt) => pt.y * 24.0,
        };
        if dy.abs() < f32::EPSILON {
            return;
        }
        let factor = (1.0 + dy * 0.0022).clamp(0.78, 1.28);
        let mut target = self.target_viewport.unwrap_or(self.viewport);
        target.zoom_at_point(screen, factor);
        self.animate_viewport_to(target, window, cx);
    }

    fn handle_pinch(&mut self, event: &PinchEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.commit_inline_edit(false, window, cx);
        self.enum_popup = None;
        self.target_viewport = None;
        if !event.delta.is_finite() || event.delta.abs() < f32::EPSILON {
            return;
        }
        let screen = self.local_screen_pos(event.position);
        let factor = (1.0 + event.delta).clamp(0.7, 1.4);
        self.viewport.zoom_at_point(screen, factor);
        cx.notify();
    }

    fn delete_node_by_id(&mut self, node_id: NodeId, cx: &mut Context<Self>) {
        let snapshot_before = self.scene.borrow().graph.clone();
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
            self.push_undo_snapshot(snapshot_before);
            self.selected_nodes.remove(&node_id);
            if self.primary_selected == Some(node_id) {
                self.primary_selected = self.selected_nodes.iter().next().copied();
                cx.emit(CanvasViewEvent::SelectionChanged(self.primary_selected));
            }
            self.refresh_preflight();
            cx.emit(CanvasViewEvent::GraphChanged(snapshot));
            cx.notify();
        }
    }

    fn filtered_quick_add_templates(&self) -> Vec<NodeTemplate> {
        let catalog = NodeCatalog::builtin();
        let q = self.quick_add_query.trim();
        let items: Vec<NodeTemplate> = if q.is_empty() {
            catalog.all().iter().take(12).cloned().collect()
        } else {
            catalog.search(q).into_iter().take(12).cloned().collect()
        };
        items
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let ctrl_or_cmd = event.keystroke.modifiers.control || event.keystroke.modifiers.platform;
        let shift = event.keystroke.modifiers.shift;
        let alt = event.keystroke.modifiers.alt;

        // While editing an inline parameter input, let the Input widget handle typing;
        // only intercept Escape (cancel) and Tab (jump to next param on this block).
        if self.inline_edit.is_some() {
            match key {
                "escape" => {
                    self.cancel_inline_edit(window, cx);
                    cx.stop_propagation();
                }
                "tab" => {
                    self.advance_inline_edit(shift, window, cx);
                    cx.stop_propagation();
                }
                _ => {}
            }
            return;
        }

        // Inline enum dropdown keyboard navigation.
        if let Some(mut popup) = self.enum_popup.clone() {
            match key {
                "escape" => {
                    self.enum_popup = None;
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "down" => {
                    if !popup.choices.is_empty() {
                        popup.selected_idx = (popup.selected_idx + 1) % popup.choices.len();
                        self.enum_popup = Some(popup);
                    }
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "up" => {
                    if !popup.choices.is_empty() {
                        popup.selected_idx = if popup.selected_idx == 0 {
                            popup.choices.len() - 1
                        } else {
                            popup.selected_idx - 1
                        };
                        self.enum_popup = Some(popup);
                    }
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "enter" => {
                    if let Some(&choice) = popup.choices.get(popup.selected_idx) {
                        self.enum_popup = None;
                        self.update_node_param(
                            popup.node_id,
                            &popup.key,
                            serde_json::Value::String(choice.to_string()),
                            cx,
                        );
                    }
                    cx.stop_propagation();
                    return;
                }
                _ => {}
            }
        }

        // Quick-Add Search Overlay captures typing and navigation while open.
        if let Some(pos) = self.quick_add_pos {
            match key {
                "escape" => {
                    self.quick_add_pos = None;
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "down" => {
                    let len = self.filtered_quick_add_templates().len();
                    if len > 0 {
                        self.quick_add_selected = (self.quick_add_selected + 1) % len;
                    }
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "up" => {
                    let len = self.filtered_quick_add_templates().len();
                    if len > 0 {
                        self.quick_add_selected = if self.quick_add_selected == 0 {
                            len - 1
                        } else {
                            self.quick_add_selected - 1
                        };
                    }
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                "enter" => {
                    let matches = self.filtered_quick_add_templates();
                    if let Some(tpl) = matches.get(self.quick_add_selected) {
                        self.quick_add_pos = None;
                        self.add_node_at_screen(tpl, pos, false, cx);
                    }
                    cx.stop_propagation();
                    return;
                }
                "backspace" => {
                    self.quick_add_query.pop();
                    self.quick_add_selected = 0;
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                _ => {
                    if !ctrl_or_cmd
                        && !alt
                        && let Some(ref ch_str) = event.keystroke.key_char
                        && !ch_str.chars().any(char::is_control)
                    {
                        self.quick_add_query.push_str(ch_str);
                        self.quick_add_selected = 0;
                        cx.stop_propagation();
                        cx.notify();
                        return;
                    }
                }
            }
        }

        if key == "escape" {
            self.drag_mode = None;
            self.right_press_screen = None;
            self.context_menu_pos = None;
            self.context_menu_group = None;
            self.context_menu_edge = None;
            self.quick_add_pos = None;
            self.selected_edge = None;
            cx.notify();
            return;
        }

        if ctrl_or_cmd && !alt {
            match key {
                "z" if shift => {
                    self.redo(cx);
                    cx.stop_propagation();
                    return;
                }
                "z" => {
                    self.undo(cx);
                    cx.stop_propagation();
                    return;
                }
                "y" => {
                    self.redo(cx);
                    cx.stop_propagation();
                    return;
                }
                "d" => {
                    self.duplicate_selected(cx);
                    cx.stop_propagation();
                    return;
                }
                "a" => {
                    let ids: Vec<NodeId> = self
                        .scene
                        .borrow()
                        .graph
                        .nodes
                        .iter()
                        .map(|n| n.id)
                        .collect();
                    self.selected_nodes = ids.iter().copied().collect();
                    self.primary_selected = ids.first().copied();
                    self.selected_edge = None;
                    cx.emit(CanvasViewEvent::SelectionChanged(self.primary_selected));
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                _ => {}
            }
        }

        if !ctrl_or_cmd && !alt {
            match key {
                "delete" | "backspace" => {
                    if let Some(edge_id) = self.selected_edge {
                        self.disconnect_edge_by_id(edge_id, cx);
                        cx.stop_propagation();
                    } else if !self.selected_nodes.is_empty() {
                        self.delete_selected_nodes(cx);
                        cx.stop_propagation();
                    }
                }
                "a" if shift => {
                    let sz = self.current_viewport_size();
                    self.open_quick_add_at([sz[0] * 0.5, sz[1] * 0.35], cx);
                    cx.stop_propagation();
                }
                "space" => {
                    let sz = self.current_viewport_size();
                    self.open_quick_add_at([sz[0] * 0.5, sz[1] * 0.35], cx);
                    cx.stop_propagation();
                }
                "l" => {
                    self.auto_layout(cx);
                    cx.stop_propagation();
                }
                "g" => {
                    self.toggle_snap_to_grid(cx);
                    cx.stop_propagation();
                }
                "m" => {
                    self.toggle_minimap(cx);
                    cx.stop_propagation();
                }
                "f" => {
                    self.animate_fit_view(window, cx);
                    cx.stop_propagation();
                }
                _ => {}
            }
        }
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
            format!("{:.0}MB · {}w", self.preflight.peak_ram_mb, warn_count)
        } else {
            format!("{:.0}MB", self.preflight.peak_ram_mb)
        };
        let snap_on = self.snap_to_grid;
        let map_on = self.show_minimap;

        div()
            .id("canvas-floating-viewport-hud")
            .absolute()
            .bottom(px(12.0))
            .right(px(12.0))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .h_flex()
            .h(px(30.0))
            .px(px(10.0))
            .gap(px(6.0))
            .items_center()
            .rounded(px(999.0))
            .bg(theme_colors.tab_bar.opacity(0.92))
            .border_1()
            .border_color(theme_colors.border.opacity(0.55))
            .shadow_sm()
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
            .child(
                div()
                    .w(px(1.0))
                    .h(px(12.0))
                    .bg(theme_colors.border.opacity(0.55)),
            )
            .child(
                div()
                    .id("canvas-zoom-out")
                    .px(px(6.0))
                    .h(px(20.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(999.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, window, cx| {
                        let c = this.current_viewport_size();
                        let mut target = this.target_viewport.unwrap_or(this.viewport);
                        target.zoom_at_point([c[0] * 0.5, c[1] * 0.5], 0.85);
                        this.animate_viewport_to(target, window, cx);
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
                    .px(px(6.0))
                    .h(px(20.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(999.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, window, cx| {
                        let c = this.current_viewport_size();
                        let mut target = this.target_viewport.unwrap_or(this.viewport);
                        target.zoom_at_point([c[0] * 0.5, c[1] * 0.5], 1.18);
                        this.animate_viewport_to(target, window, cx);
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
                    .px(px(6.0))
                    .h(px(20.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(999.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.animate_fit_view(window, cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme_colors.muted_foreground)
                            .child("Fit"),
                    ),
            )
            .child(
                div()
                    .w(px(1.0))
                    .h(px(12.0))
                    .bg(theme_colors.border.opacity(0.55)),
            )
            .child(
                div()
                    .id("canvas-toggle-snap")
                    .px(px(6.0))
                    .h(px(20.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(999.0))
                    .cursor_pointer()
                    .when(snap_on, |d| d.bg(theme_colors.accent.opacity(0.75)))
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_snap_to_grid(cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(if snap_on {
                                theme_colors.foreground
                            } else {
                                theme_colors.muted_foreground
                            })
                            .child("Snap"),
                    ),
            )
            .child(
                div()
                    .id("canvas-toggle-map")
                    .px(px(6.0))
                    .h(px(20.0))
                    .h_flex()
                    .items_center()
                    .rounded(px(999.0))
                    .cursor_pointer()
                    .when(map_on, |d| d.bg(theme_colors.accent.opacity(0.75)))
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_minimap(cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(if map_on {
                                theme_colors.foreground
                            } else {
                                theme_colors.muted_foreground
                            })
                            .child("Map"),
                    ),
            )
    }

    fn render_quick_add_overlay(&self, pos: [f32; 2], cx: &mut Context<Self>) -> impl IntoElement {
        let theme_colors = cx.theme().colors;
        let mono_font = cx.theme().mono_font_family.clone();
        let is_dark = cx.theme().is_dark();
        let bounds_sz = self.current_viewport_size();
        let left_px = (pos[0] - 135.0).clamp(12.0, (bounds_sz[0] - 282.0).max(12.0));
        let top_px = (pos[1] - 20.0).clamp(12.0, (bounds_sz[1] - 320.0).max(12.0));
        let matches = self.filtered_quick_add_templates();
        let selected_ix = self.quick_add_selected.min(matches.len().saturating_sub(1));
        let query_display = if self.quick_add_query.is_empty() {
            format!(
                "Search {} nodes (e.g. Ridge, PCA, LoRA)...",
                NodeCatalog::builtin().all().len()
            )
        } else {
            self.quick_add_query.clone()
        };
        let query_empty = self.quick_add_query.is_empty();

        div()
            .id("canvas-quick-add-overlay")
            .absolute()
            .left(px(left_px))
            .top(px(top_px))
            .w(px(270.0))
            .v_flex()
            .p(px(8.0))
            .gap(px(4.0))
            .rounded(px(10.0))
            .bg(theme_colors.popover)
            .border_1()
            .border_color(theme_colors.border.opacity(0.65))
            .shadow_md()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .w_full()
                    .h(px(26.0))
                    .px_2()
                    .h_flex()
                    .items_center()
                    .justify_between()
                    .rounded(px(4.0))
                    .bg(theme_colors.background)
                    .border_1()
                    .border_color(theme_colors.border)
                    .child(
                        div()
                            .text_xs()
                            .text_color(if query_empty {
                                theme_colors.muted_foreground
                            } else {
                                theme_colors.foreground
                            })
                            .truncate()
                            .child(query_display),
                    )
                    .child(
                        div()
                            .font_family(mono_font)
                            .text_size(px(9.5))
                            .text_color(theme_colors.muted_foreground)
                            .child("Enter"),
                    ),
            )
            .when(matches.is_empty(), |box_el| {
                box_el.child(
                    div()
                        .px_2()
                        .py_2()
                        .text_xs()
                        .text_color(theme_colors.muted_foreground)
                        .child("No matching node found."),
                )
            })
            .children(matches.into_iter().enumerate().map(|(ix, tpl)| {
                let is_sel = ix == selected_ix;
                let dot = category_accent(tpl.category, is_dark);
                let title = tpl.title.clone();
                let group = tpl.group.clone();
                div()
                    .id(("quick-add-item", ix))
                    .h(px(24.0))
                    .px_2()
                    .gap_2()
                    .h_flex()
                    .items_center()
                    .justify_between()
                    .rounded(px(3.0))
                    .cursor_pointer()
                    .when(is_sel, |d| d.bg(theme_colors.accent))
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.quick_add_pos = None;
                        this.add_node_at_screen(&tpl, pos, false, cx);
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
                                    .child(title),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(theme_colors.muted_foreground)
                            .truncate()
                            .child(group),
                    )
            }))
    }

    fn render_inline_param_editor(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let edit = self.inline_edit.as_ref()?;
        let rect = self.param_value_screen_rect(edit.node_id, &edit.key)?;
        let theme_colors = cx.theme().colors;
        let input = edit.input.clone();
        let w = rect[2].max(96.0);
        let h = rect[3].max(22.0);
        let left_px = rect[0] - 2.0;
        let top_px = rect[1] - 2.0;

        Some(
            div()
                .id("canvas-inline-param-editor")
                .absolute()
                .left(px(left_px))
                .top(px(top_px))
                .w(px(w + 4.0))
                .min_h(px(h + 4.0))
                .rounded(px(4.0))
                .bg(theme_colors.popover)
                .border_1()
                .border_color(theme_colors.ring)
                .shadow_sm()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
                .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                    match ev.keystroke.key.as_str() {
                        "escape" => {
                            this.cancel_inline_edit(window, cx);
                            cx.stop_propagation();
                        }
                        "tab" => {
                            this.advance_inline_edit(ev.keystroke.modifiers.shift, window, cx);
                            cx.stop_propagation();
                        }
                        _ => {}
                    }
                }))
                .child(Input::new(&input).xsmall().cleanable(false)),
        )
    }

    fn render_enum_popup(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let popup = self.enum_popup.as_ref()?;
        let rect = self.param_value_screen_rect(popup.node_id, &popup.key)?;
        let theme_colors = cx.theme().colors;
        let bounds_sz = self.current_viewport_size();
        let menu_w = rect[2].max(132.0);
        let menu_h = (popup.choices.len() as f32) * 24.0 + 10.0;
        let left_px = rect[0].clamp(8.0, (bounds_sz[0] - menu_w - 8.0).max(8.0));
        let top_px = (rect[1] + rect[3] + 3.0).clamp(8.0, (bounds_sz[1] - menu_h - 8.0).max(8.0));
        let node_id = popup.node_id;
        let key = popup.key.clone();
        let selected_idx = popup.selected_idx;

        Some(
            div()
                .id("canvas-inline-enum-popup")
                .absolute()
                .left(px(left_px))
                .top(px(top_px))
                .w(px(menu_w))
                .v_flex()
                .p(px(4.0))
                .gap(px(2.0))
                .rounded(px(6.0))
                .bg(theme_colors.popover)
                .border_1()
                .border_color(theme_colors.border)
                .shadow_md()
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_mouse_down(MouseButton::Right, |_, _, cx| cx.stop_propagation())
                .children(popup.choices.iter().enumerate().map(|(ix, &choice)| {
                    let is_sel = ix == selected_idx;
                    let key_c = key.clone();
                    let choice_str = choice.to_string();
                    div()
                        .id(("canvas-enum-choice", ix))
                        .h(px(22.0))
                        .px_2()
                        .h_flex()
                        .items_center()
                        .rounded(px(3.0))
                        .cursor_pointer()
                        .when(is_sel, |d| d.bg(theme_colors.accent))
                        .hover(|s| s.bg(theme_colors.accent))
                        .on_click(cx.listener(move |this, _, window, cx| {
                            this.enum_popup = None;
                            this.update_node_param(
                                node_id,
                                &key_c,
                                serde_json::Value::String(choice_str.clone()),
                                cx,
                            );
                            this.focus_handle.focus(window, cx);
                        }))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme_colors.foreground)
                                .truncate()
                                .child(choice),
                        )
                })),
        )
    }

    fn render_minimap(&self, palette: &CanvasPalette, cx: &mut Context<Self>) -> impl IntoElement {
        let theme_colors = cx.theme().colors;
        let scene_rc = Rc::clone(&self.scene);
        let viewport = self.viewport;
        let viewport_sz = self.current_viewport_size();
        let palette_copy = *palette;
        let expanded_copy = self.expanded_nodes.clone();

        div()
            .id("canvas-minimap")
            .absolute()
            .bottom(px(12.0))
            .left(px(12.0))
            .w(px(MINIMAP_WIDTH))
            .h(px(MINIMAP_HEIGHT))
            .rounded(px(6.0))
            .bg(theme_colors.tab_bar.opacity(0.92))
            .border_1()
            .border_color(theme_colors.border)
            .overflow_hidden()
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    let bounds = this.canvas_bounds.get();
                    let local_x = f32::from(ev.position.x - bounds.origin.x) - 12.0;
                    let local_y = f32::from(ev.position.y - bounds.origin.y)
                        - (f32::from(bounds.size.height) - 12.0 - MINIMAP_HEIGHT);
                    let target = {
                        let scene = this.scene.borrow();
                        compute_minimap_transform(&scene.graph).map(
                            |(min_x, min_y, scale, pad_x, pad_y)| {
                                let world_x = min_x + (local_x - pad_x) / scale;
                                let world_y = min_y + (local_y - pad_y) / scale;
                                let vs = this.current_viewport_size();
                                CanvasViewportState {
                                    pan: [
                                        vs[0] * 0.5 - world_x * this.viewport.zoom,
                                        vs[1] * 0.5 - world_y * this.viewport.zoom,
                                    ],
                                    zoom: this.viewport.zoom,
                                }
                            },
                        )
                    };
                    if let Some(target_vp) = target {
                        this.animate_viewport_to(target_vp, window, cx);
                    }
                }),
            )
            .child(
                canvas(
                    |_, _, _| {},
                    move |bounds, (), window, _| {
                        let scene = scene_rc.borrow();
                        let Some((min_x, min_y, scale, pad_x, pad_y)) =
                            compute_minimap_transform(&scene.graph)
                        else {
                            return;
                        };
                        let ox = f32::from(bounds.origin.x);
                        let oy = f32::from(bounds.origin.y);

                        for node in &scene.graph.nodes {
                            let rect =
                                node_bounds_world_expanded(node, expanded_copy.contains(&node.id));
                            let nx = ox + pad_x + (rect.x - min_x) * scale;
                            let ny = oy + pad_y + (rect.y - min_y) * scale;
                            let nw = (rect.width * scale).max(4.0);
                            let nh = (rect.height * scale).max(3.0);
                            let accent = category_accent(node.category, palette_copy.is_dark);
                            window.paint_quad(fill(
                                Bounds {
                                    origin: point(px(nx), px(ny)),
                                    size: size(px(nw), px(nh)),
                                },
                                accent.opacity(0.85),
                            ));
                        }

                        // Paint current viewport rectangle
                        let vp_tl = viewport.screen_to_world([0.0, 0.0]);
                        let vp_br = viewport.screen_to_world(viewport_sz);
                        let vx = ox + pad_x + (vp_tl[0] - min_x) * scale;
                        let vy = oy + pad_y + (vp_tl[1] - min_y) * scale;
                        let vw = ((vp_br[0] - vp_tl[0]) * scale).clamp(8.0, MINIMAP_WIDTH);
                        let vh = ((vp_br[1] - vp_tl[1]) * scale).clamp(8.0, MINIMAP_HEIGHT);
                        window.paint_quad(quad(
                            Bounds {
                                origin: point(px(vx), px(vy)),
                                size: size(px(vw), px(vh)),
                            },
                            Corners::all(px(2.0)),
                            palette_copy.node_selected_border.opacity(0.12),
                            Edges::all(px(1.0)),
                            palette_copy.node_selected_border.opacity(0.85),
                            BorderStyle::Solid,
                        ));
                    },
                )
                .size_full(),
            )
    }

    fn render_context_menu(&self, pos: [f32; 2], cx: &mut Context<Self>) -> impl IntoElement {
        let theme_colors = cx.theme().colors;
        let is_dark = cx.theme().is_dark();
        let catalog = NodeCatalog::builtin();
        let bounds_sz = self.current_viewport_size();
        let left_px = pos[0].clamp(8.0, (bounds_sz[0] - 246.0).max(8.0));
        let top_px = pos[1].clamp(8.0, (bounds_sz[1] - 360.0).max(8.0));
        let selected_id = self.primary_selected;
        let selected_edge = self.context_menu_edge;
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
                        .child(format!("ADD NODE GROUP ({})", catalog.all().len())),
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
                .id("ctx-quick-add")
                .h(px(22.0))
                .px_2()
                .h_flex()
                .items_center()
                .rounded(px(2.0))
                .cursor_pointer()
                .hover(|s| s.bg(theme_colors.accent))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.open_quick_add_at(pos, cx);
                }))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme_colors.foreground)
                        .child("Search & Add Node (Shift+A)"),
                ),
        )
        .child(
            div()
                .id("ctx-auto-layout")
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
                    this.auto_layout(cx);
                }))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme_colors.foreground)
                        .child("Auto-Layout DAG (L)"),
                ),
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
                        .child("Fit Graph to View (F)"),
                ),
        )
        .when_some(selected_edge, |menu, edge_id| {
            menu.child(
                div()
                    .id("ctx-disconnect-edge")
                    .h(px(22.0))
                    .px_2()
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.context_menu_pos = None;
                        this.context_menu_edge = None;
                        this.disconnect_edge_by_id(edge_id, cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(status_color(NodeStatus::Error, is_dark))
                            .child("Disconnect Edge (Del)"),
                    ),
            )
        })
        .when_some(selected_id, |menu, node_id| {
            menu.child(
                div()
                    .id("ctx-run-up-to")
                    .h(px(22.0))
                    .px_2()
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.context_menu_pos = None;
                        this.run_up_to_node(node_id, cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(status_color(NodeStatus::Done, is_dark))
                            .child("Run Up To Here"),
                    ),
            )
            .child(
                div()
                    .id("ctx-dup-node")
                    .h(px(22.0))
                    .px_2()
                    .h_flex()
                    .items_center()
                    .rounded(px(2.0))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme_colors.accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.context_menu_pos = None;
                        this.duplicate_selected(cx);
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme_colors.foreground)
                            .child("Duplicate Selection (Ctrl+D)"),
                    ),
            )
            .child(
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
                        if this.selected_nodes.len() > 1 {
                            this.delete_selected_nodes(cx);
                        } else {
                            this.delete_node_by_id(node_id, cx);
                        }
                    }))
                    .child(
                        div()
                            .text_xs()
                            .text_color(status_color(NodeStatus::Error, is_dark))
                            .child("Delete Selection (Del)"),
                    ),
            )
        })
    }
}

fn compute_minimap_transform(graph: &CanvasGraph) -> Option<(f32, f32, f32, f32, f32)> {
    if graph.nodes.is_empty() {
        return None;
    }
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for node in &graph.nodes {
        let r = node_bounds_world_expanded(node, false);
        min_x = min_x.min(r.x);
        min_y = min_y.min(r.y);
        max_x = max_x.max(r.right());
        max_y = max_y.max(r.bottom());
    }
    let pad = 8.0;
    let gw = (max_x - min_x).max(200.0);
    let gh = (max_y - min_y).max(140.0);
    let scale = ((MINIMAP_WIDTH - pad * 2.0) / gw).min((MINIMAP_HEIGHT - pad * 2.0) / gh);
    let pad_x = (MINIMAP_WIDTH - gw * scale) * 0.5;
    let pad_y = (MINIMAP_HEIGHT - gh * scale) * 0.5;
    Some((min_x, min_y, scale, pad_x, pad_y))
}

impl Render for CanvasView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_dark = cx.theme().is_dark();
        let palette = CanvasPalette::for_theme(is_dark);

        let scene_rc = Rc::clone(&self.scene);
        let text_cache_rc = Rc::clone(&self.text_cache);
        let mut viewport_snapshot = self.viewport;
        let selected_nodes = self.selected_nodes.clone();
        let selected_edge = self.selected_edge;
        let hovered_node = self.hovered_node;
        let hovered_port = self.hovered_port.clone();
        let hovered_edge = self.hovered_edge;
        let expanded_nodes = self.expanded_nodes.clone();
        let hovered_param = self.hovered_param.clone();
        let editing_param = self
            .inline_edit
            .as_ref()
            .map(|e| (e.node_id, e.key.clone()));
        let is_empty_graph = self.scene.borrow().graph.nodes.is_empty();
        let pending_wire_snapshot = match &self.drag_mode {
            Some(DragMode::Wire(wire)) => Some(wire.clone()),
            _ => None,
        };
        let marquee_snapshot = match &self.drag_mode {
            Some(DragMode::Marquee {
                start_screen,
                cur_screen,
            }) => Some([
                start_screen[0],
                start_screen[1],
                cur_screen[0],
                cur_screen[1],
            ]),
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
        let quick_add_pos = self.quick_add_pos;
        let show_minimap = self.show_minimap && !is_empty_graph;
        let muted_fg = cx.theme().colors.muted_foreground;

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
                            &selected_nodes,
                            hovered_node,
                            hovered_port.as_ref(),
                            &expanded_nodes,
                            hovered_param.as_ref(),
                            editing_param.as_ref(),
                            selected_edge,
                            hovered_edge,
                            pending_wire_snapshot.as_ref(),
                            marquee_snapshot,
                            &palette,
                            &mut text_cache,
                            window,
                            cx,
                        );
                    },
                )
                .size_full(),
            )
            .when(is_empty_graph && quick_add_pos.is_none(), |surface| {
                surface.child(
                    div()
                        .absolute()
                        .inset_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .child(
                            div()
                                .text_xs()
                                .text_color(muted_fg)
                                .child("Double-click or press Shift+A to add your first node"),
                        ),
                )
            })
            .when(show_minimap, |surface| {
                surface.child(self.render_minimap(&palette, cx))
            })
            .child(self.render_floating_viewport_hud(cx))
            .when_some(self.render_inline_param_editor(cx), |surface, editor| {
                surface.child(editor)
            })
            .when_some(self.render_enum_popup(cx), |surface, popup| {
                surface.child(popup)
            })
            .when_some(quick_add_pos, |surface, pos| {
                surface.child(self.render_quick_add_overlay(pos, cx))
            })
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
    selected_nodes: &HashSet<NodeId>,
    hovered_node: Option<NodeId>,
    hovered_port: Option<&PortHit>,
    expanded_nodes: &HashSet<NodeId>,
    hovered_param: Option<&(NodeId, String)>,
    editing_param: Option<&(NodeId, String)>,
    selected_edge: Option<EdgeId>,
    hovered_edge: Option<EdgeId>,
    pending_wire: Option<&PendingWire>,
    marquee_rect: Option<[f32; 4]>,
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
        selected_nodes,
        hovered_node,
        selected_edge,
        hovered_edge,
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
        let is_selected = selected_nodes.contains(&node.id);
        let is_hovered = hovered_node == Some(node.id);
        let is_expanded = expanded_nodes.contains(&node.id);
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
            is_hovered,
            is_expanded,
            hovered_port,
            hovered_param,
            editing_param,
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

    // 6. Marquee box-select overlay
    if let Some(rect) = marquee_rect {
        let min_x = origin_x + rect[0].min(rect[2]);
        let max_x = origin_x + rect[0].max(rect[2]);
        let min_y = origin_y + rect[1].min(rect[3]);
        let max_y = origin_y + rect[1].max(rect[3]);
        let rw = max_x - min_x;
        let rh = max_y - min_y;
        if rw > 2.0 && rh > 2.0 {
            window.paint_quad(quad(
                Bounds {
                    origin: point(px(min_x), px(min_y)),
                    size: size(px(rw), px(rh)),
                },
                Corners::all(px(3.0)),
                palette.node_selected_border.opacity(0.12),
                Edges::all(px(1.0)),
                palette.node_selected_border.opacity(0.85),
                BorderStyle::Solid,
            ));
        }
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

#[allow(clippy::too_many_arguments)]
fn paint_batched_edges(
    bounds: Bounds<Pixels>,
    graph: &CanvasGraph,
    selected_nodes: &HashSet<NodeId>,
    hovered_node: Option<NodeId>,
    selected_edge: Option<EdgeId>,
    hovered_edge: Option<EdgeId>,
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

    let mut casing_builder = PathBuilder::stroke(px(4.0));
    let mut normal_builders: HashMap<PortType, PathBuilder> = HashMap::with_capacity(8);
    let mut highlight_builders: HashMap<PortType, PathBuilder> = HashMap::with_capacity(4);
    let mut active_edge_halo: Option<PathBuilder> = None;
    let mut active_edge_builder: Option<PathBuilder> = None;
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

        if selected_edge == Some(edge.id) || hovered_edge == Some(edge.id) {
            let stroke_w = if selected_edge == Some(edge.id) {
                px(2.8)
            } else {
                px(2.4)
            };
            let halo = active_edge_halo.get_or_insert_with(|| PathBuilder::stroke(px(7.0)));
            halo.move_to(p0);
            halo.cubic_bezier_to(p3, c1, c2);
            let b = active_edge_builder.get_or_insert_with(|| PathBuilder::stroke(stroke_w));
            b.move_to(p0);
            b.cubic_bezier_to(p3, c1, c2);
            continue;
        }

        let is_emphasized = selected_nodes.contains(&edge.from_node)
            || selected_nodes.contains(&edge.to_node)
            || hovered_node == Some(edge.from_node)
            || hovered_node == Some(edge.to_node);
        let builder = if is_emphasized {
            highlight_builders
                .entry(edge.port_type)
                .or_insert_with(|| PathBuilder::stroke(px(2.3)))
        } else {
            normal_builders
                .entry(edge.port_type)
                .or_insert_with(|| PathBuilder::stroke(px(1.7)))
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
            window.paint_path(path, port_color(port_type, palette.is_dark).opacity(0.58));
        }
    }
    for (port_type, builder) in highlight_builders {
        if let Ok(path) = builder.build() {
            window.paint_path(path, port_color(port_type, palette.is_dark));
        }
    }
    if let Some(halo_builder) = active_edge_halo
        && let Ok(path) = halo_builder.build()
    {
        window.paint_path(path, palette.wire_valid_halo);
    }
    if let Some(builder) = active_edge_builder
        && let Ok(path) = builder.build()
    {
        window.paint_path(path, palette.node_selected_border);
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_node_card(
    canvas_bounds: Bounds<Pixels>,
    node: &NodeSpec,
    viewport: &CanvasViewportState,
    is_selected: bool,
    is_hovered: bool,
    is_expanded: bool,
    hovered_port: Option<&PortHit>,
    hovered_param: Option<&(NodeId, String)>,
    editing_param: Option<&(NodeId, String)>,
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
    let has_output_strip =
        preview.is_some() || matches!(status, NodeStatus::Running | NodeStatus::Error);

    let rect_world = node_bounds_world_with_footer(node, is_expanded, has_output_strip);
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
    let radius = px((10.0 * zoom).clamp(4.0, 14.0));
    let border_color = if is_selected {
        palette.node_selected_border.opacity(0.92)
    } else if status == NodeStatus::Error {
        status_color(NodeStatus::Error, palette.is_dark).opacity(0.85)
    } else if is_hovered {
        palette.node_border
    } else {
        palette.node_border.opacity(0.58)
    };
    let border_w = if is_selected { 1.5 } else { 1.0 };

    // Soft diffused editorial shadow (lightweight & airy like Notebook cards)
    window.paint_quad(quad(
        Bounds {
            origin: point(px(card_x + 1.0 * zoom), px(card_y + 4.0 * zoom)),
            size: size(px(card_w), px(card_h)),
        },
        Corners::all(radius),
        palette.node_shadow,
        Edges::default(),
        palette.node_shadow,
        BorderStyle::Solid,
    ));

    // Unified warm editorial card surface (no separate dark header box or divider walls)
    window.paint_quad(quad(
        card_bounds,
        Corners::all(radius),
        palette.node_bg,
        Edges::all(px(border_w)),
        border_color,
        BorderStyle::Solid,
    ));

    // Notebook-style subtle left Ochre focus rail when selected or running
    if is_selected || status == NodeStatus::Running {
        let rail_w = (3.0 * zoom).clamp(2.0, 4.5);
        let rail_pad = (10.0 * zoom).min(card_h * 0.25);
        let rail_color = if status == NodeStatus::Running {
            status_color(NodeStatus::Running, palette.is_dark)
        } else {
            palette.node_selected_border
        };
        window.paint_quad(quad(
            Bounds {
                origin: point(px(card_x + 2.0 * zoom), px(card_y + rail_pad)),
                size: size(px(rail_w), px((card_h - rail_pad * 2.0).max(6.0))),
            },
            Corners::all(px(rail_w * 0.5)),
            rail_color,
            Edges::default(),
            rail_color,
            BorderStyle::Solid,
        ));
    }

    // Airy unified header: soft category dot + title + hover/select Run pill + quiet status dot
    let header_h = NODE_HEADER_HEIGHT * zoom;
    let accent_color = category_accent(node.category, palette.is_dark);
    let status_fg = status_color(status, palette.is_dark);
    if zoom >= 0.4 {
        let cat_d = (7.0 * zoom).clamp(4.0, 10.0);
        let cat_x = card_x + 13.0 * zoom;
        let cat_y = card_y + (header_h - cat_d) * 0.5;
        window.paint_quad(quad(
            Bounds {
                origin: point(px(cat_x), px(cat_y)),
                size: size(px(cat_d), px(cat_d)),
            },
            Corners::all(px(cat_d * 0.5)),
            accent_color.opacity(0.9),
            Edges::default(),
            accent_color,
            BorderStyle::Solid,
        ));

        let title_font_sz = (12.5 * zoom).clamp(7.5, 21.0);
        let title_text = truncate_single_line(&node.title, 20);
        let _ = paint_cached_line(
            &title_text,
            point(
                px(cat_x + cat_d + 7.0 * zoom),
                px(card_y + (header_h - title_font_sz) * 0.46),
            ),
            title_font_sz,
            palette.text_primary,
            base_font,
            text_cache,
            window,
            cx,
        );

        // Subtle Notebook-style Run action revealed on hover or selection
        if (is_hovered || is_selected) && zoom >= 0.55 {
            let run_w = node_header_run_rect_world(node);
            let rtl = viewport.world_to_screen([run_w.x, run_w.y]);
            let rbr = viewport.world_to_screen([run_w.right(), run_w.bottom()]);
            let rx = origin_x + rtl[0];
            let ry = origin_y + rtl[1];
            let rw = (rbr[0] - rtl[0]).max(12.0);
            let rh = (rbr[1] - rtl[1]).max(12.0);
            let is_run_hovered =
                hovered_param.is_some_and(|(nid, k)| *nid == node.id && k == "__run__");
            window.paint_quad(quad(
                Bounds {
                    origin: point(px(rx), px(ry)),
                    size: size(px(rw), px(rh)),
                },
                Corners::all(px(rh * 0.5)),
                if is_run_hovered {
                    palette.node_selected_border.opacity(0.22)
                } else {
                    palette.node_header_bg.opacity(0.9)
                },
                Edges::default(),
                palette.node_border,
                BorderStyle::Solid,
            ));
            let play_sz = (9.5 * zoom).clamp(6.0, 14.0);
            let _ = paint_cached_line(
                "▶",
                point(px(rx + rw * 0.32), px(ry + (rh - play_sz) * 0.42)),
                play_sz,
                if is_run_hovered {
                    palette.node_selected_border
                } else {
                    status_color(NodeStatus::Done, palette.is_dark)
                },
                base_font,
                text_cache,
                window,
                cx,
            );
        }

        // Status indicator dot on far right (quiet when idle, luminous when active)
        let dot_d = (6.5 * zoom).clamp(3.5, 9.0);
        let dot_x = card_x + card_w - dot_d - 12.0 * zoom;
        let dot_y = card_y + (header_h - dot_d) * 0.5;
        let dot_fill = if status == NodeStatus::Idle {
            status_fg.opacity(0.45)
        } else {
            status_fg
        };
        window.paint_quad(quad(
            Bounds {
                origin: point(px(dot_x), px(dot_y)),
                size: size(px(dot_d), px(dot_d)),
            },
            Corners::all(px(dot_d * 0.5)),
            dot_fill,
            Edges::default(),
            dot_fill,
            BorderStyle::Solid,
        ));
    }

    // Ports & port labels (with magnetic hover halo)
    let port_r = (PORT_DRAW_RADIUS_WORLD * zoom).max(3.0);
    let port_font_sz = (11.0 * zoom).clamp(6.5, 18.0);

    for (idx, port) in node.inputs.iter().enumerate() {
        let Some(anchor_world) = input_port_anchor_world(node, idx) else {
            continue;
        };
        let anchor_screen = viewport.world_to_screen(anchor_world);
        let px_x = origin_x + anchor_screen[0];
        let px_y = origin_y + anchor_screen[1];
        let color = port_color(port.port_type, palette.is_dark);
        let is_connected = connected_inputs.contains(&(node.id, port.id.as_str()));
        let is_port_hovered = hovered_port.is_some_and(|h| {
            h.node_id == node.id && h.direction == PortDirection::Input && h.port_id == port.id
        });

        if is_port_hovered {
            let halo_r = port_r + 4.0 * zoom;
            window.paint_quad(quad(
                Bounds {
                    origin: point(px(px_x - halo_r), px(px_y - halo_r)),
                    size: size(px(halo_r * 2.0), px(halo_r * 2.0)),
                },
                Corners::all(px(halo_r)),
                color.opacity(0.24),
                Edges::default(),
                color,
                BorderStyle::Solid,
            ));
        }

        paint_port_circle(
            px_x,
            px_y,
            if is_port_hovered {
                port_r + 1.0 * zoom
            } else {
                port_r
            },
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
                    px(px_x + port_r + 7.0 * zoom),
                    px(px_y - port_font_sz * 0.58),
                ),
                port_font_sz,
                if is_port_hovered {
                    palette.text_primary
                } else {
                    palette.text_secondary
                },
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
        let is_port_hovered = hovered_port.is_some_and(|h| {
            h.node_id == node.id && h.direction == PortDirection::Output && h.port_id == port.id
        });

        if is_port_hovered {
            let halo_r = port_r + 4.0 * zoom;
            window.paint_quad(quad(
                Bounds {
                    origin: point(px(px_x - halo_r), px(px_y - halo_r)),
                    size: size(px(halo_r * 2.0), px(halo_r * 2.0)),
                },
                Corners::all(px(halo_r)),
                color.opacity(0.24),
                Edges::default(),
                color,
                BorderStyle::Solid,
            ));
        }

        paint_port_circle(
            px_x,
            px_y,
            if is_port_hovered {
                port_r + 1.0 * zoom
            } else {
                port_r
            },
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
                if is_port_hovered {
                    palette.text_primary
                } else {
                    palette.text_secondary
                },
                base_font,
                window,
            );
            let exact_w = f32::from(shaped.width());
            let _ = shaped.paint(
                point(
                    px(px_x - port_r - 7.0 * zoom - exact_w),
                    px(px_y - port_font_sz * 0.58),
                ),
                px(port_font_sz * 1.25),
                TextAlign::Left,
                None,
                window,
                cx,
            );
        }
    }

    // Airy, borderless inline parameter rows (soft tinted pills that lift smoothly on hover)
    let (visible_params, hidden_params) = visible_param_keys(node, is_expanded);
    if !visible_params.is_empty() && zoom >= 0.45 {
        let label_sz = (11.0 * zoom).clamp(6.5, 17.0);
        let value_sz = (11.0 * zoom).clamp(6.5, 17.0);
        let pill_r = px((6.0 * zoom).clamp(2.5, 9.0));

        for (row_idx, key) in visible_params.iter().enumerate() {
            let Some(val) = node.params.get(key) else {
                continue;
            };
            let row_w = param_row_rect_world(node, row_idx);
            let val_w = param_value_rect_world(node, row_idx);

            let row_tl = viewport.world_to_screen([row_w.x, row_w.y]);
            let val_tl = viewport.world_to_screen([val_w.x, val_w.y]);
            let val_br = viewport.world_to_screen([val_w.right(), val_w.bottom()]);

            let vx = origin_x + val_tl[0];
            let vy = origin_y + val_tl[1];
            let vw = (val_br[0] - val_tl[0]).max(14.0);
            let vh = (val_br[1] - val_tl[1]).max(10.0);

            let is_hovered = hovered_param.is_some_and(|(nid, k)| *nid == node.id && k == key);
            let is_editing = editing_param.is_some_and(|(nid, k)| *nid == node.id && k == key);

            // Clean editorial parameter label on left
            let lbl = truncate_single_line(&pretty_param_label(key), 14);
            let _ = paint_cached_line(
                &lbl,
                point(px(origin_x + row_tl[0]), px(vy + (vh - label_sz) * 0.44)),
                label_sz,
                if is_hovered || is_editing {
                    palette.text_primary
                } else {
                    palette.text_secondary
                },
                base_font,
                text_cache,
                window,
                cx,
            );

            if let Some(b) = val.as_bool() {
                // Soft rounded boolean switch pill (no extra boxy chrome)
                let track_w = (30.0 * zoom).clamp(16.0, 48.0);
                let track_h = (15.0 * zoom).clamp(9.0, 24.0);
                let track_x = vx + vw - track_w;
                let track_y = vy + (vh - track_h) * 0.5;
                let track_bg = if b {
                    status_color(NodeStatus::Done, palette.is_dark).opacity(0.88)
                } else {
                    palette.node_header_bg
                };
                window.paint_quad(quad(
                    Bounds {
                        origin: point(px(track_x), px(track_y)),
                        size: size(px(track_w), px(track_h)),
                    },
                    Corners::all(px(track_h * 0.5)),
                    track_bg,
                    Edges::all(px(if is_hovered { 1.0 } else { 0.0 })),
                    palette.node_selected_border.opacity(0.75),
                    BorderStyle::Solid,
                ));
                let thumb_d = (track_h - 3.5 * zoom).max(5.0);
                let thumb_x = if b {
                    track_x + track_w - thumb_d - 1.75 * zoom
                } else {
                    track_x + 1.75 * zoom
                };
                let thumb_y = track_y + (track_h - thumb_d) * 0.5;
                window.paint_quad(quad(
                    Bounds {
                        origin: point(px(thumb_x), px(thumb_y)),
                        size: size(px(thumb_d), px(thumb_d)),
                    },
                    Corners::all(px(thumb_d * 0.5)),
                    palette.node_bg,
                    Edges::default(),
                    palette.node_bg,
                    BorderStyle::Solid,
                ));
                let state_lbl = if b { "On" } else { "Off" };
                let _ = paint_cached_line(
                    state_lbl,
                    point(px(vx + 4.0 * zoom), px(vy + (vh - value_sz) * 0.44)),
                    value_sz,
                    if b {
                        palette.text_primary
                    } else {
                        palette.text_secondary
                    },
                    base_font,
                    text_cache,
                    window,
                    cx,
                );
            } else {
                // Soft borderless tinted pill; subtle Ochre hairline appears only on hover or active edit
                let pill_bg = if is_hovered || is_editing {
                    palette.node_header_bg
                } else {
                    palette.node_header_bg.opacity(0.68)
                };
                window.paint_quad(quad(
                    Bounds {
                        origin: point(px(vx), px(vy)),
                        size: size(px(vw), px(vh)),
                    },
                    Corners::all(pill_r),
                    pill_bg,
                    Edges::all(px(if is_hovered || is_editing { 1.0 } else { 0.0 })),
                    palette.node_selected_border.opacity(0.75),
                    BorderStyle::Solid,
                ));

                if is_editing {
                    continue;
                }

                let choices = param_enum_choices(&node.kind, key);
                if !choices.is_empty() {
                    let txt = truncate_single_line(&format_param_value(val), 13);
                    let _ = paint_cached_line(
                        &txt,
                        point(px(vx + 7.0 * zoom), px(vy + (vh - value_sz) * 0.44)),
                        value_sz,
                        palette.text_primary,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                    let _ = paint_cached_line(
                        "▾",
                        point(px(vx + vw - 12.0 * zoom), px(vy + (vh - value_sz) * 0.44)),
                        (value_sz * 0.9).max(6.0),
                        palette.text_secondary,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                } else if val.is_number() {
                    let step_w = (18.0 * zoom).min(vw * 0.24);
                    let step_color = if is_hovered {
                        palette.text_primary
                    } else {
                        palette.text_secondary.opacity(0.65)
                    };
                    let _ = paint_cached_line(
                        "−",
                        point(px(vx + step_w * 0.32), px(vy + (vh - value_sz) * 0.42)),
                        value_sz,
                        step_color,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                    let _ = paint_cached_line(
                        "+",
                        point(px(vx + vw - step_w * 0.72), px(vy + (vh - value_sz) * 0.42)),
                        value_sz,
                        step_color,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                    let num_txt = truncate_single_line(&format_param_value(val), 10);
                    let shaped = text_cache.get_or_shape(
                        &num_txt,
                        value_sz,
                        palette.text_primary,
                        base_font,
                        window,
                    );
                    let tw = f32::from(shaped.width());
                    let center_x = vx + step_w + ((vw - step_w * 2.0) - tw) * 0.5;
                    let _ = shaped.paint(
                        point(
                            px(center_x.max(vx + step_w + 2.0)),
                            px(vy + (vh - value_sz) * 0.44),
                        ),
                        px(value_sz * 1.25),
                        TextAlign::Left,
                        None,
                        window,
                        cx,
                    );
                } else if is_path_param_key(key) {
                    let browse_w = (20.0 * zoom).min(vw * 0.26);
                    let raw = format_param_value(val);
                    let compact = if raw.is_empty() || raw.eq_ignore_ascii_case("synthetic") {
                        raw
                    } else {
                        std::path::Path::new(&raw)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&raw)
                            .to_string()
                    };
                    let _ = paint_cached_line(
                        &truncate_single_line(&compact, 12),
                        point(px(vx + 7.0 * zoom), px(vy + (vh - value_sz) * 0.44)),
                        value_sz,
                        palette.text_primary,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                    let _ = paint_cached_line(
                        "…",
                        point(
                            px(vx + vw - browse_w + 6.0 * zoom),
                            px(vy + (vh - value_sz) * 0.44),
                        ),
                        value_sz,
                        palette.node_selected_border,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                } else {
                    let txt = truncate_single_line(&format_param_value(val), 14);
                    let _ = paint_cached_line(
                        &txt,
                        point(px(vx + 7.0 * zoom), px(vy + (vh - value_sz) * 0.44)),
                        value_sz,
                        palette.text_primary,
                        base_font,
                        text_cache,
                        window,
                        cx,
                    );
                }
            }
        }

        // Optional "+N more" / "Show less" expand toggle row
        if let Some(toggle_w) = expand_toggle_rect_world(node, is_expanded) {
            let tl = viewport.world_to_screen([toggle_w.x, toggle_w.y]);
            let br = viewport.world_to_screen([toggle_w.right(), toggle_w.bottom()]);
            let tx = origin_x + tl[0];
            let ty = origin_y + tl[1];
            let tw = (br[0] - tl[0]).max(12.0);
            let th = (br[1] - tl[1]).max(8.0);
            let is_toggle_hovered =
                hovered_param.is_some_and(|(nid, k)| *nid == node.id && k.is_empty());
            if is_toggle_hovered {
                window.paint_quad(quad(
                    Bounds {
                        origin: point(px(tx), px(ty)),
                        size: size(px(tw), px(th)),
                    },
                    Corners::all(pill_r),
                    palette.node_header_bg.opacity(0.75),
                    Edges::default(),
                    palette.node_border,
                    BorderStyle::Solid,
                ));
            }
            let toggle_label = if hidden_params > 0 {
                format!("+{hidden_params} more ▾")
            } else if is_expanded && node.params.len() > MAX_COLLAPSED_PARAMS {
                "Show less ▴".to_string()
            } else {
                String::new()
            };
            if !toggle_label.is_empty() {
                let toggle_sz = (10.0 * zoom).clamp(6.0, 15.0);
                let shaped = text_cache.get_or_shape(
                    &toggle_label,
                    toggle_sz,
                    if is_toggle_hovered {
                        palette.node_selected_border
                    } else {
                        palette.text_secondary
                    },
                    base_font,
                    window,
                );
                let lw = f32::from(shaped.width());
                let _ = shaped.paint(
                    point(px(tx + (tw - lw) * 0.5), px(ty + (th - toggle_sz) * 0.42)),
                    px(toggle_sz * 1.25),
                    TextAlign::Left,
                    None,
                    window,
                    cx,
                );
            }
        }
    }

    // Progressive output strip: only shown when Running, Error, or Preview exists (just like Notebook cell outputs!)
    if has_output_strip && zoom >= 0.45 {
        let preview_top_world = preview_section_top_world(node, is_expanded);
        let preview_top_screen = viewport.world_to_screen([node.position[0], preview_top_world]);
        let preview_y = origin_y + preview_top_screen[1];
        let preview_h = ((NODE_PREVIEW_HEIGHT - 4.0) * zoom).max(12.0);
        let strip_r = px((6.0 * zoom).clamp(2.5, 9.0));
        let strip_bg = if status == NodeStatus::Error {
            palette.badge_critical_bg
        } else if status == NodeStatus::Running {
            palette.badge_warning_bg
        } else {
            palette.node_header_bg.opacity(0.72)
        };
        window.paint_quad(quad(
            Bounds {
                origin: point(px(card_x + 12.0 * zoom), px(preview_y)),
                size: size(px((card_w - 24.0 * zoom).max(12.0)), px(preview_h)),
            },
            Corners::all(strip_r),
            strip_bg,
            Edges::default(),
            palette.node_border,
            BorderStyle::Solid,
        ));
        let summary = summarize_node_preview(node, status, preview, message);
        let summary_font_sz = (10.5 * zoom).clamp(6.5, 16.0);
        let summary_color = if status == NodeStatus::Error {
            status_color(NodeStatus::Error, palette.is_dark)
        } else if status == NodeStatus::Running {
            status_color(NodeStatus::Running, palette.is_dark)
        } else {
            palette.text_primary
        };
        let _ = paint_cached_line(
            &truncate_single_line(&summary, 30),
            point(
                px(card_x + 19.0 * zoom),
                px(preview_y + (preview_h - summary_font_sz) * 0.44),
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
