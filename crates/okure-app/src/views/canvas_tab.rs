use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::{ActiveTheme, Icon, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, Entity, EventEmitter, Focusable, FontWeight, InteractiveElement,
    IntoElement, ParentElement, Render, StatefulInteractiveElement, Styled, Subscription, Window,
    div, prelude::FluentBuilder, px,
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
    SelectionChanged(Option<NodeId>),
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
    show_guide_banner: bool,
    has_completed_run: bool,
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
        let show_guide_banner = file_path.is_none() || !graph.description.trim().is_empty();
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
            show_guide_banner,
            has_completed_run: false,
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

    pub fn export_target(&self, cx: &gpui_kit::App) -> CodegenTarget {
        self.canvas.read(cx).export_target()
    }

    pub fn set_export_target(&mut self, target: CodegenTarget, cx: &mut Context<Self>) {
        self.canvas
            .update(cx, |cv, cx| cv.set_export_target(target, cx));
        cx.notify();
    }

    pub fn cycle_export_target(&mut self, cx: &mut Context<Self>) {
        let next = match self.export_target(cx) {
            CodegenTarget::PythonLocal => CodegenTarget::PythonKaggleOvernight,
            CodegenTarget::PythonKaggleOvernight => CodegenTarget::PythonColab,
            CodegenTarget::PythonColab => CodegenTarget::RustEvcxr,
            CodegenTarget::RustEvcxr => CodegenTarget::PythonLocal,
        };
        self.set_export_target(next, cx);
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

    pub fn trigger_kaggle_overnight(&mut self, cx: &mut Context<Self>) {
        let graph = self.canvas.read(cx).graph();
        match export_to_notebook(&graph, CodegenTarget::PythonKaggleOvernight) {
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

    /// Saves the current [`CanvasGraph`] as `.ochre` JSON.
    pub fn save(&mut self, cx: &mut Context<Self>) {
        let Some(ref path) = self.file_path else {
            self.status_hint = Some("No .ochre path assigned".to_string());
            cx.notify();
            return;
        };

        let json_res = self.canvas.read(cx).graph().to_ochre_json();
        match json_res {
            Ok(body) => match fs::write(path, body) {
                Ok(()) => {
                    self.dirty = false;
                    self.status_hint = Some("Saved .ochre graph".to_string());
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

    fn handle_canvas_event(
        &mut self,
        event: &CanvasViewEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match event {
            CanvasViewEvent::RunNativeRequested(graph) => {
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
                                        view.has_completed_run = true;
                                        let msg =
                                            format!("Native ochreml DAG completed ({count} nodes)");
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
        let path_label = self
            .file_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "Unsaved Pipeline".to_string());

        let (graph_name, graph_desc, node_count) = self
            .canvas
            .read(cx)
            .with_graph(|g| (g.name.clone(), g.description.clone(), g.nodes.len()));
        let is_running = self.is_running(cx);
        let has_completed = self.has_completed_run;
        let show_meta_bar = (self.file_path.is_some() && self.dirty) || self.status_hint.is_some();

        v_flex()
            .size_full()
            .bg(theme.background)
            .when(self.show_guide_banner, |col| {
                let subtitle = if has_completed {
                    "Finished natively in Rust (ochreml). Click any node to inspect metrics/outputs, or click View Code (.ipynb) to open the generated notebook side-by-side."
                        .to_string()
                } else if !graph_desc.trim().is_empty() {
                    graph_desc.clone()
                } else {
                    "Connect nodes left-to-right, click any node to edit parameters or pick a CSV/Parquet file, then click Run Pipeline."
                        .to_string()
                };

                col.child(
                    h_flex()
                        .w_full()
                        .px_3()
                        .py(px(7.))
                        .gap_3()
                        .items_center()
                        .justify_between()
                        .border_b_1()
                        .border_color(theme.border)
                        .bg(if has_completed {
                            palette.surface_card
                        } else {
                            theme.tab_bar
                        })
                        .child(
                            v_flex()
                                .flex_1()
                                .min_w_0()
                                .gap(px(2.))
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .items_center()
                                        .child(
                                            div()
                                                .w(px(6.))
                                                .h(px(6.))
                                                .rounded(px(3.))
                                                .bg(if has_completed {
                                                    palette.badge_ok_fg
                                                } else {
                                                    palette.ochre_accent
                                                }),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.foreground)
                                                .truncate()
                                                .child(if has_completed {
                                                    format!("{graph_name} — Ready!")
                                                } else {
                                                    format!("{graph_name} ({node_count} nodes)")
                                                }),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child(subtitle),
                                )
                                .when(!has_completed, |guide| {
                                    guide.child(
                                        h_flex()
                                            .w_full()
                                            .flex_wrap()
                                            .gap_3()
                                            .pt(px(2.))
                                            .items_center()
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .text_color(theme.foreground)
                                                    .child("1. Run Pipeline (sample data built-in)"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .text_color(theme.muted_foreground)
                                                    .child("2. Click a node to pick your CSV / tune params"),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .text_color(theme.muted_foreground)
                                                    .child("3. Export .ipynb for Python / Rust code"),
                                            ),
                                    )
                                }),
                        )
                        .child(
                            h_flex()
                                .gap(px(6.))
                                .items_center()
                                .flex_shrink_0()
                                .when(!has_completed, |actions| {
                                    actions.child(
                                        Button::new("guide-run-now")
                                            .xsmall()
                                            .primary()
                                            .icon(IconName::Play)
                                            .label(if is_running { "Running..." } else { "Run Now" })
                                            .on_click(cx.listener(|this, _, window, cx| {
                                                this.trigger_run(window, cx);
                                            })),
                                    )
                                })
                                .when(has_completed, |actions| {
                                    actions.child(
                                        Button::new("guide-view-code")
                                            .xsmall()
                                            .primary()
                                            .icon(IconName::BookOpen)
                                            .label("View Code (.ipynb)")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.trigger_export_notebook(cx);
                                            })),
                                    )
                                })
                                .child(
                                    h_flex()
                                        .id("guide-dismiss-btn")
                                        .w(px(20.))
                                        .h(px(20.))
                                        .items_center()
                                        .justify_center()
                                        .rounded(px(3.))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(theme.accent))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.show_guide_banner = false;
                                            cx.notify();
                                        }))
                                        .child(
                                            Icon::new(IconName::Close)
                                                .size(px(11.))
                                                .text_color(theme.muted_foreground),
                                        ),
                                ),
                        ),
                )
            })
            .child(div().flex_1().min_h_0().w_full().child(self.canvas.clone()))
            .when(show_meta_bar, |col| {
                col.child(
                    h_flex()
                        .w_full()
                        .h(px(22.))
                        .px_3()
                        .gap_2()
                        .items_center()
                        .justify_between()
                        .border_t_1()
                        .border_color(theme.border)
                        .bg(theme.tab_bar)
                        .child(
                            h_flex()
                                .gap_3()
                                .items_center()
                                .min_w_0()
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(path_label),
                                )
                                .when_some(self.status_hint.clone(), |row, hint| {
                                    row.child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child(hint),
                                    )
                                }),
                        )
                        .when(self.file_path.is_some(), |bar| {
                            bar.child(
                                Button::new("canvas-save")
                                    .xsmall()
                                    .ghost()
                                    .label(if self.dirty { "Save *" } else { "Saved" })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.save(cx);
                                    })),
                            )
                        }),
                )
            })
    }
}
