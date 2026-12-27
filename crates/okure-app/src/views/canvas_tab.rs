use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{ActiveTheme, Disableable, Icon, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, Entity, EventEmitter, Focusable, InteractiveElement, IntoElement,
    ParentElement, Render, StatefulInteractiveElement, Styled, Subscription, Window, div,
    prelude::FluentBuilder, px, rems,
};
use okure_canvas::{
    CanvasExecEvent, CanvasGraph, CodegenTarget, NativeCanvasExecutor, NodeCatalog, NodeId,
    NodeTemplate, export_to_notebook,
};
use okure_canvas_ui::{CanvasView, CanvasViewEvent};
use okure_core::notebook::NotebookDoc;

use crate::runtime::spawn_tokio_channel;
use crate::theme::OkurePalette;

/// Events emitted by [`CanvasTabView`] to `OkureShell`.
#[derive(Debug, Clone)]
pub enum CanvasTabEvent {
    DirtyChanged(bool),
    Saved(PathBuf),
    SaveAsRequested,
    SelectionChanged(Option<NodeId>),
    BrowseParamPathRequested {
        node_id: NodeId,
        key: String,
        is_save: bool,
        current_value: String,
    },
    ExecutionEvent(CanvasExecEvent),
    ExportedNotebook {
        title: String,
        notebook: NotebookDoc,
    },
    RunKaggleOvernight {
        title: String,
        notebook: NotebookDoc,
    },
    StatusMessage(String),
}

enum ExecChannelMsg {
    Event(CanvasExecEvent),
    Finished(Result<usize, String>),
}

/// Workspace tab wrapping [`okure_canvas_ui::CanvasView`] and bridging native execution & codegen.
pub struct CanvasTabView {
    file_path: Option<PathBuf>,
    workspace_root: PathBuf,
    canvas: Entity<CanvasView>,
    dirty: bool,
    cancel_flag: Option<Arc<AtomicBool>>,
    status_hint: Option<String>,
    _sub: Subscription,
}

impl EventEmitter<CanvasTabEvent> for CanvasTabView {}

impl CanvasTabView {
    /// Creates a [`CanvasTabView`] hosting `graph` with an optional backing `.ochre` file path.
    pub fn new(
        file_path: Option<PathBuf>,
        workspace_root: PathBuf,
        graph: CanvasGraph,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let canvas = cx.new(|cx| CanvasView::new(graph, cx));
        let sub = cx.subscribe_in(&canvas, window, |this, _, event, window, cx| {
            this.handle_canvas_event(event, window, cx);
        });

        Self {
            file_path,
            workspace_root,
            canvas,
            dirty: false,
            cancel_flag: None,
            status_hint: None,
            _sub: sub,
        }
    }

    pub fn set_workspace_root(&mut self, root: PathBuf) {
        self.workspace_root = root;
    }

    pub fn base_dir(&self) -> PathBuf {
        self.file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(PathBuf::from)
            .unwrap_or_else(|| self.workspace_root.clone())
    }

    pub fn canvas(&self) -> &Entity<CanvasView> {
        &self.canvas
    }

    pub fn add_node_from_template(&mut self, template: &NodeTemplate, cx: &mut Context<Self>) {
        self.canvas.update(cx, |cv, cx| {
            cv.add_node_from_template(template, cx);
        });
    }

    pub fn update_node_param(
        &mut self,
        node_id: NodeId,
        key: &str,
        value: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        self.canvas.update(cx, |cv, cx| {
            cv.update_node_param(node_id, key, value, cx);
        });
    }

    pub fn is_running(&self, cx: &gpui_kit::App) -> bool {
        self.canvas.read(cx).is_running()
    }

    pub fn trigger_run(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_running(cx) {
            return;
        }
        let graph = self.canvas.read(cx).graph();
        self.start_native_execution(graph, window, cx);
    }

    pub fn trigger_stop(&mut self, cx: &mut Context<Self>) {
        if let Some(ref flag) = self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
        }
        self.status_hint = Some("Stopping execution...".to_string());
        cx.notify();
    }

    pub fn trigger_export_notebook(&mut self, cx: &mut Context<Self>) {
        let (graph, target) = {
            let cv = self.canvas.read(cx);
            (cv.graph(), cv.export_target())
        };
        match export_to_notebook(&graph, target) {
            Ok(notebook) => {
                let title = format!("{} ({:?}).ipynb", graph.name, target);
                self.status_hint = Some(format!("Exported {title}"));
                cx.emit(CanvasTabEvent::ExportedNotebook { title, notebook });
            }
            Err(err) => {
                let msg = format!("Codegen error: {err}");
                self.status_hint = Some(msg.clone());
                cx.emit(CanvasTabEvent::StatusMessage(msg));
                cx.notify();
            }
        }
    }

    pub fn delete_node(&mut self, node_id: NodeId, cx: &mut Context<Self>) {
        self.canvas.update(cx, |cv, cx| cv.delete_node(node_id, cx));
    }

    pub fn focus_canvas(&self, window: &mut Window, cx: &mut gpui_kit::App) {
        self.canvas.read(cx).focus_handle(cx).focus(window, cx);
    }

    pub fn delete_selected_node(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(node_id) = self.canvas.read(cx).selected_node() else {
            return false;
        };
        self.delete_node(node_id, cx);
        true
    }

    pub fn reset_node_defaults(&mut self, node_id: NodeId, cx: &mut Context<Self>) {
        let defaults = self.canvas.read(cx).with_graph(|g| {
            g.node(node_id).and_then(|n| {
                NodeCatalog::builtin()
                    .get(&n.kind)
                    .map(|tpl| tpl.default_params.clone())
            })
        });
        if let Some(params) = defaults {
            self.canvas.update(cx, |cv, cx| {
                cv.reset_node_params(node_id, params, cx);
            });
        }
    }

    /// Saves the current [`CanvasGraph`] as `.ochre` JSON, requesting Save As when untitled.
    pub fn save(&mut self, cx: &mut Context<Self>) {
        let Some(ref path) = self.file_path else {
            cx.emit(CanvasTabEvent::SaveAsRequested);
            return;
        };

        let json_res = self.canvas.read(cx).graph().to_ochre_json();
        match json_res {
            Ok(body) => match fs::write(path, body) {
                Ok(()) => {
                    self.dirty = false;
                    self.status_hint = Some("Saved".to_string());
                    cx.emit(CanvasTabEvent::DirtyChanged(false));
                    cx.emit(CanvasTabEvent::Saved(path.clone()));
                    cx.notify();
                }
                Err(err) => {
                    let msg = format!("Save failed: {err}");
                    self.status_hint = Some(msg.clone());
                    cx.emit(CanvasTabEvent::StatusMessage(msg));
                    cx.notify();
                }
            },
            Err(err) => {
                let msg = format!("Serialize failed: {err}");
                self.status_hint = Some(msg.clone());
                cx.emit(CanvasTabEvent::StatusMessage(msg));
                cx.notify();
            }
        }
    }

    /// Assigns `path` (appending `.ochre` if needed) and saves the canvas graph to disk.
    pub fn save_to_path(&mut self, mut path: PathBuf, cx: &mut Context<Self>) {
        let has_ochre_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ochre"));
        if !has_ochre_ext {
            path.set_extension("ochre");
        }
        self.file_path = Some(path);
        self.save(cx);
    }

    fn handle_canvas_event(
        &mut self,
        event: &CanvasViewEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            CanvasViewEvent::RunNativeRequested(graph)
            | CanvasViewEvent::RunSubgraphRequested(graph) => {
                self.start_native_execution(graph.clone(), window, cx);
            }
            CanvasViewEvent::StopRequested => {
                if let Some(ref flag) = self.cancel_flag {
                    flag.store(true, Ordering::Relaxed);
                }
                self.status_hint = Some("Stopping execution...".to_string());
                cx.notify();
            }
            CanvasViewEvent::ExportNotebookRequested(graph, target) => {
                match export_to_notebook(graph, *target) {
                    Ok(notebook) => {
                        let title = format!("{} ({:?}).ipynb", graph.name, target);
                        self.status_hint = Some(format!("Exported {title}"));
                        cx.emit(CanvasTabEvent::ExportedNotebook { title, notebook });
                        cx.notify();
                    }
                    Err(err) => {
                        let msg = format!("Codegen error: {err}");
                        self.status_hint = Some(msg.clone());
                        cx.emit(CanvasTabEvent::StatusMessage(msg));
                        cx.notify();
                    }
                }
            }
            CanvasViewEvent::RunKaggleOvernightRequested(graph) => {
                match export_to_notebook(graph, CodegenTarget::PythonKaggleOvernight) {
                    Ok(notebook) => {
                        let title = graph.name.clone();
                        cx.emit(CanvasTabEvent::RunKaggleOvernight { title, notebook });
                    }
                    Err(err) => {
                        let msg = format!("Kaggle export failed: {err}");
                        self.status_hint = Some(msg.clone());
                        cx.emit(CanvasTabEvent::StatusMessage(msg));
                        cx.notify();
                    }
                }
            }
            CanvasViewEvent::SelectionChanged(node_id) => {
                cx.emit(CanvasTabEvent::SelectionChanged(*node_id));
            }
            CanvasViewEvent::BrowseParamPathRequested {
                node_id,
                key,
                is_save,
                current_value,
            } => {
                cx.emit(CanvasTabEvent::BrowseParamPathRequested {
                    node_id: *node_id,
                    key: key.clone(),
                    is_save: *is_save,
                    current_value: current_value.clone(),
                });
            }
            CanvasViewEvent::GraphChanged(_) => {
                if !self.dirty {
                    self.dirty = true;
                    cx.emit(CanvasTabEvent::DirtyChanged(true));
                }
                cx.notify();
            }
        }
    }

    fn start_native_execution(
        &mut self,
        graph: CanvasGraph,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_flag = Some(cancel.clone());
        self.canvas.update(cx, |cv, cx| cv.set_running(true, cx));
        self.status_hint = Some("Executing DAG natively on ochreml...".to_string());

        let base_dir = self
            .file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(PathBuf::from)
            .unwrap_or_else(|| self.workspace_root.clone());

        let rx_res = spawn_tokio_channel(move |tx| async move {
            let (mpsc_tx, mut mpsc_rx) = tokio::sync::mpsc::unbounded_channel();
            let exec_fut =
                NativeCanvasExecutor::with_base_dir(base_dir).execute_async(graph, cancel, mpsc_tx);
            tokio::pin!(exec_fut);

            let mut summary_res: Option<okure_core::OkureResult<okure_canvas::ExecutionSummary>> =
                None;
            loop {
                tokio::select! {
                    maybe_ev = mpsc_rx.recv() => {
                        match maybe_ev {
                            Some(ev) => {
                                let _ = tx.send(ExecChannelMsg::Event(ev)).await;
                            }
                            None if summary_res.is_some() => break,
                            None => {}
                        }
                    }
                    res = &mut exec_fut, if summary_res.is_none() => {
                        summary_res = Some(res);
                        while let Ok(ev) = mpsc_rx.try_recv() {
                            let _ = tx.send(ExecChannelMsg::Event(ev)).await;
                        }
                        if mpsc_rx.is_empty() {
                            break;
                        }
                    }
                }
            }

            let final_msg = match summary_res {
                Some(Ok(summary)) => Ok(summary.completed_nodes),
                Some(Err(err)) => Err(err.to_string()),
                None => Ok(0),
            };
            let _ = tx.send(ExecChannelMsg::Finished(final_msg)).await;
        });

        match rx_res {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    while let Ok(msg) = rx.recv().await {
                        let mut done = false;
                        let _ = entity.update(cx, |view, cx| match msg {
                            ExecChannelMsg::Event(ev) => {
                                view.canvas.update(cx, |cv, cx| {
                                    cv.apply_exec_event(ev.clone(), cx);
                                });
                                cx.emit(CanvasTabEvent::ExecutionEvent(ev));
                            }
                            ExecChannelMsg::Finished(res) => {
                                done = true;
                                view.cancel_flag = None;
                                view.canvas.update(cx, |cv, cx| cv.set_running(false, cx));
                                match res {
                                    Ok(count) => {
                                        let msg = format!("Done ({count} nodes)");
                                        view.status_hint = Some(msg.clone());
                                        cx.emit(CanvasTabEvent::StatusMessage(msg));
                                    }
                                    Err(err) => {
                                        let msg = format!("DAG execution stopped: {err}");
                                        view.status_hint = Some(msg.clone());
                                        cx.emit(CanvasTabEvent::StatusMessage(msg));
                                    }
                                }
                                cx.notify();
                            }
                        });
                        if done {
                            break;
                        }
                    }
                })
                .detach();
            }
            Err(err) => {
                self.canvas.update(cx, |cv, cx| cv.set_running(false, cx));
                self.status_hint = Some(err.to_string());
            }
        }
        cx.notify();
    }
}

impl Render for CanvasTabView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let palette = OkurePalette::from_theme(theme);
        let (is_running, can_undo, can_redo, export_target) = {
            let cv = self.canvas.read(cx);
            (
                cv.is_running(),
                cv.can_undo(),
                cv.can_redo(),
                cv.export_target(),
            )
        };
        let target_label = match export_target {
            CodegenTarget::PythonLocal => "Python",
            CodegenTarget::RustEvcxr => "Rust",
            CodegenTarget::PythonKaggleOvernight => "Kaggle",
            CodegenTarget::PythonColab => "Colab",
        };

        v_flex()
            .size_full()
            .bg(theme.background)
            .child(
                // Whisper-quiet editorial canvas toolbar matching NotebookView
                h_flex()
                    .w_full()
                    .h(rems(2.25))
                    .px_3()
                    .gap(px(2.))
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border.opacity(0.45))
                    .bg(theme.background)
                    .child(
                        h_flex()
                            .gap(px(2.))
                            .items_center()
                            .child(
                                Button::new("cv-add-node")
                                    .small()
                                    .ghost()
                                    .icon(IconName::Plus)
                                    .label("Node")
                                    .tooltip("Search & Add Node (Shift+A / Double-click)")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.canvas.update(cx, |cv, cx| {
                                            cv.open_quick_add_at_center(window, cx);
                                        });
                                    })),
                            )
                            .child(
                                div()
                                    .w(px(1.))
                                    .h(px(12.))
                                    .mx_1()
                                    .bg(theme.border.opacity(0.75)),
                            )
                            .child(
                                h_flex()
                                    .id("cv-run-toggle")
                                    .h(rems(1.5))
                                    .px(px(6.))
                                    .gap(px(5.))
                                    .items_center()
                                    .rounded(px(4.))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        if is_running {
                                            this.trigger_stop(cx);
                                        } else {
                                            this.trigger_run(window, cx);
                                        }
                                    }))
                                    .child(
                                        Icon::new(if is_running {
                                            IconName::Square
                                        } else {
                                            IconName::Play
                                        })
                                        .size(rems(0.8))
                                        .text_color(
                                            if is_running {
                                                palette.badge_err_fg
                                            } else {
                                                palette.badge_ok_fg
                                            },
                                        ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.foreground)
                                            .child(if is_running { "Stop" } else { "Run" }),
                                    ),
                            )
                            .child(
                                Button::new("cv-tidy")
                                    .small()
                                    .ghost()
                                    .label("Tidy")
                                    .tooltip("Auto-Layout DAG (L)")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.canvas.update(cx, |cv, cx| cv.auto_layout(cx));
                                    })),
                            )
                            .child(
                                div()
                                    .w(px(1.))
                                    .h(px(12.))
                                    .mx_1()
                                    .bg(theme.border.opacity(0.75)),
                            )
                            .child(
                                Button::new("cv-undo")
                                    .small()
                                    .ghost()
                                    .label("Undo")
                                    .tooltip("Undo (Ctrl+Z)")
                                    .disabled(!can_undo)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.canvas.update(cx, |cv, cx| {
                                            cv.undo(cx);
                                        });
                                    })),
                            )
                            .child(
                                Button::new("cv-redo")
                                    .small()
                                    .ghost()
                                    .label("Redo")
                                    .tooltip("Redo (Ctrl+Shift+Z)")
                                    .disabled(!can_redo)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.canvas.update(cx, |cv, cx| {
                                            cv.redo(cx);
                                        });
                                    })),
                            ),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .when_some(self.status_hint.clone(), |row, hint| {
                                row.child(
                                    div()
                                        .max_w(px(180.))
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(hint),
                                )
                                .child(div().w(px(1.)).h(px(12.)).bg(theme.border.opacity(0.75)))
                            })
                            .child(
                                Button::new("cv-target")
                                    .small()
                                    .ghost()
                                    .label(target_label)
                                    .tooltip("Switch Export Target (Python / Rust / Kaggle)")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.canvas.update(cx, |cv, cx| {
                                            cv.cycle_export_target(cx);
                                        });
                                    })),
                            )
                            .child(
                                Button::new("cv-export-ipynb")
                                    .small()
                                    .ghost()
                                    .icon(IconName::BookOpen)
                                    .label(".ipynb")
                                    .tooltip("Export Graph to Notebook")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.trigger_export_notebook(cx);
                                    })),
                            )
                            .when(self.dirty || self.file_path.is_none(), |row| {
                                row.child(
                                    Button::new("cv-save")
                                        .small()
                                        .ghost()
                                        .label("Save")
                                        .tooltip("Save Pipeline (Ctrl+S)")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.save(cx);
                                        })),
                                )
                            }),
                    ),
            )
            .child(div().flex_1().min_h_0().w_full().child(self.canvas.clone()))
    }
}
