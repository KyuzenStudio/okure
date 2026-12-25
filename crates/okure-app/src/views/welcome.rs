use std::path::PathBuf;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::{ActiveTheme, Icon, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    Context, EventEmitter, FontWeight, InteractiveElement, IntoElement, ParentElement, Render,
    SharedString, StatefulInteractiveElement, Styled, Window, div, prelude::FluentBuilder, px,
};
use okure_core::settings::WorkspaceRecord;

use crate::theme::OkurePalette;

/// Starter pipeline preset selectable directly from the Welcome screen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WelcomeStarterKind {
    QuickDemo,
    ClassicalMl,
    Clustering,
    Qlora,
    RlCartPole,
}

/// Quick-open file summary shown in the Welcome workspace strip.
#[derive(Debug, Clone)]
pub struct WelcomeQuickFile {
    pub path: PathBuf,
    pub label: String,
    pub badge: &'static str,
}

/// Events emitted by [`WelcomeView`] back to `OkureShell`.
#[derive(Debug, Clone)]
pub enum WelcomeViewEvent {
    RunQuickDemo,
    OpenStarter(WelcomeStarterKind),
    NewNotebook,
    OpenFile,
    OpenFolder,
    OpenModels,
    OpenWorkspace(PathBuf),
    OpenWorkspaceFile(PathBuf),
    OpenSettings,
}

/// Intent-first Welcome Home tab shown on cold launch so first-time users immediately know what Okure can do.
pub struct WelcomeView {
    workspace_root: PathBuf,
    recent_workspaces: Vec<WorkspaceRecord>,
    quick_files: Vec<WelcomeQuickFile>,
}

impl EventEmitter<WelcomeViewEvent> for WelcomeView {}

impl WelcomeView {
    pub fn new(
        workspace_root: PathBuf,
        recent_workspaces: Vec<WorkspaceRecord>,
        quick_files: Vec<WelcomeQuickFile>,
    ) -> Self {
        Self {
            workspace_root,
            recent_workspaces,
            quick_files,
        }
    }

    pub fn update_workspace_context(
        &mut self,
        workspace_root: PathBuf,
        recent_workspaces: Vec<WorkspaceRecord>,
        quick_files: Vec<WelcomeQuickFile>,
        cx: &mut Context<Self>,
    ) {
        self.workspace_root = workspace_root;
        self.recent_workspaces = recent_workspaces;
        self.quick_files = quick_files;
        cx.notify();
    }
}

impl Render for WelcomeView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let palette = OkurePalette::from_theme(theme);

        let ws_display = self
            .workspace_root
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.workspace_root.display().to_string());

        let intent_card = |id: &'static str,
                           icon: IconName,
                           title: &'static str,
                           desc: &'static str,
                           cta: &'static str,
                           event: WelcomeViewEvent| {
            let ev = event.clone();
            v_flex()
                .id(id)
                .flex_1()
                .min_w(px(220.))
                .p(px(14.))
                .gap(px(8.))
                .rounded(px(7.))
                .bg(palette.surface_card)
                .border_1()
                .border_color(theme.border)
                .cursor_pointer()
                .hover(|s| {
                    s.border_color(palette.ochre_accent)
                        .bg(palette.surface_elevated)
                })
                .on_click(cx.listener(move |_, _, _, cx| {
                    cx.emit(ev.clone());
                }))
                .child(
                    h_flex()
                        .gap_2()
                        .items_center()
                        .child(
                            h_flex()
                                .w(px(26.))
                                .h(px(26.))
                                .rounded(px(5.))
                                .bg(palette.ochre_soft_bg)
                                .items_center()
                                .justify_center()
                                .child(
                                    Icon::new(icon)
                                        .size(px(14.))
                                        .text_color(palette.ochre_accent),
                                ),
                        )
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.foreground)
                                .child(title),
                        ),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(desc),
                )
                .child(
                    div()
                        .pt(px(2.))
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette.ochre_accent)
                        .child(cta),
                )
        };

        let starter_row = |id: &'static str,
                           title: &'static str,
                           desc: &'static str,
                           badge: &'static str,
                           kind: WelcomeStarterKind| {
            h_flex()
                .id(id)
                .w_full()
                .px(px(12.))
                .py(px(9.))
                .gap_3()
                .items_center()
                .justify_between()
                .rounded(px(6.))
                .bg(palette.surface_card)
                .border_1()
                .border_color(theme.border)
                .cursor_pointer()
                .hover(|s| {
                    s.border_color(palette.ochre_accent)
                        .bg(palette.surface_elevated)
                })
                .on_click(cx.listener(move |_, _, _, cx| {
                    cx.emit(WelcomeViewEvent::OpenStarter(kind));
                }))
                .child(
                    v_flex()
                        .flex_1()
                        .min_w_0()
                        .gap(px(2.))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(theme.foreground)
                                .child(title),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(desc),
                        ),
                )
                .child(
                    div()
                        .px(px(7.))
                        .py(px(2.))
                        .rounded(px(4.))
                        .bg(theme.tab_bar)
                        .border_1()
                        .border_color(theme.border)
                        .text_size(px(10.5))
                        .text_color(theme.muted_foreground)
                        .flex_shrink_0()
                        .child(badge),
                )
        };

        v_flex()
            .size_full()
            .bg(theme.background)
            .overflow_y_scrollbar()
            .child(
                v_flex()
                    .w_full()
                    .min_w_0()
                    .max_w(px(860.))
                    .mx_auto()
                    .px(px(28.))
                    .py(px(28.))
                    .gap(px(22.))
                    // Header
                    .child(
                        h_flex()
                            .w_full()
                            .flex_wrap()
                            .justify_between()
                            .items_center()
                            .gap_3()
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_w_0()
                                    .gap(px(4.))
                                    .child(
                                        h_flex()
                                            .flex_wrap()
                                            .gap_2()
                                            .items_center()
                                            .child(
                                                div()
                                                    .text_size(px(22.))
                                                    .font_weight(FontWeight::BOLD)
                                                    .text_color(theme.foreground)
                                                    .child("Okure (^v^)"),
                                            )
                                            .child(
                                                div()
                                                    .px(px(7.))
                                                    .py(px(2.))
                                                    .rounded(px(4.))
                                                    .bg(palette.ochre_soft_bg)
                                                    .text_size(px(11.))
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(palette.ochre_accent)
                                                    .child("Native Rust AI & Data IDE"),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w_full()
                                            .text_sm()
                                            .text_color(theme.muted_foreground)
                                            .child("Pick a workflow below — write notebooks, inspect CSV/Parquet tables, explore models, or build visual ML pipelines."),
                                    ),
                            )
                            .child(
                                div().flex_shrink_0().child(
                                    Button::new("welcome-settings-btn")
                                        .xsmall()
                                        .ghost()
                                        .icon(IconName::Settings2)
                                        .label("Settings")
                                        .on_click(cx.listener(|_, _, _, cx| {
                                            cx.emit(WelcomeViewEvent::OpenSettings);
                                        })),
                                ),
                            ),
                    )
                    // 5-Second Interactive Quickstart Hero
                    .child(
                        v_flex()
                            .w_full()
                            .min_w_0()
                            .overflow_hidden()
                            .p(px(16.))
                            .gap(px(10.))
                            .rounded(px(8.))
                            .bg(palette.surface_card)
                            .border_1()
                            .border_color(palette.ochre_accent.opacity(0.65))
                            .child(
                                h_flex()
                                    .w_full()
                                    .flex_wrap()
                                    .justify_between()
                                    .items_center()
                                    .gap_3()
                                    .child(
                                        v_flex()
                                            .flex_1()
                                            .min_w(px(220.))
                                            .gap(px(4.))
                                            .child(
                                                div()
                                                    .w_full()
                                                    .text_sm()
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(theme.foreground)
                                                    .child("New to Okure? Try the 5-Second Visual ML Demo"),
                                            )
                                            .child(
                                                div()
                                                    .w_full()
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .child("Opens a simple 4-node pipeline, trains Ridge Regression natively in Rust (no Python setup needed), and lets you export clean .ipynb notebook code in one click."),
                                            ),
                                    )
                                    .child(
                                        div().flex_shrink_0().child(
                                            Button::new("welcome-run-demo")
                                                .small()
                                                .primary()
                                                .icon(IconName::Play)
                                                .label("Run 5-Second Demo")
                                                .on_click(cx.listener(|_, _, _, cx| {
                                                    cx.emit(WelcomeViewEvent::RunQuickDemo);
                                                })),
                                        ),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .w_full()
                                    .flex_wrap()
                                    .gap_3()
                                    .items_center()
                                    .pt(px(2.))
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .child("Step 1: Load built-in sample data"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .child("->  Step 2: Train & score natively"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .child("->  Step 3: Export to Python / Rust notebook"),
                                    ),
                            ),
                    )
                    // Core Intents (2x2)
                    .child(
                        v_flex()
                            .w_full()
                            .gap(px(10.))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.muted_foreground)
                                    .child("START WORKING"),
                            )
                            .child(
                                h_flex()
                                    .w_full()
                                    .flex_wrap()
                                    .gap(px(10.))
                                    .child(intent_card(
                                        "welcome-intent-notebook",
                                        IconName::BookOpen,
                                        "Write a Notebook (.ipynb)",
                                        "Create a polyglot Python, R, Julia, or Rust notebook with streaming cell outputs and a live Variable Explorer.",
                                        "New Notebook ->",
                                        WelcomeViewEvent::NewNotebook,
                                    ))
                                    .child(intent_card(
                                        "welcome-intent-data",
                                        IconName::ChartPie,
                                        "Explore a Dataset (.csv / .parquet)",
                                        "Open local CSV, TSV, or Parquet files in a fast virtualized table viewer without writing boilerplate.",
                                        "Open File... ->",
                                        WelcomeViewEvent::OpenFile,
                                    )),
                            )
                            .child(
                                h_flex()
                                    .w_full()
                                    .flex_wrap()
                                    .gap(px(10.))
                                    .child(intent_card(
                                        "welcome-intent-models",
                                        IconName::Bot,
                                        "Inspect Models & LLM Playground",
                                        "Inspect .dit, .gguf, and .safetensors weights or chat with local models and hot-swap LoRA adapters.",
                                        "Open Models ->",
                                        WelcomeViewEvent::OpenModels,
                                    ))
                                    .child(intent_card(
                                        "welcome-intent-folder",
                                        IconName::FolderOpen,
                                        "Open Project Folder",
                                        "Switch workspace directory to browse files, view Git status, and auto-detect local virtualenvs & kernels.",
                                        "Choose Directory... ->",
                                        WelcomeViewEvent::OpenFolder,
                                    )),
                            ),
                    )
                    // Visual Pipeline Templates
                    .child(
                        v_flex()
                            .w_full()
                            .gap(px(8.))
                            .child(
                                h_flex()
                                    .w_full()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.muted_foreground)
                                            .child("VISUAL ML PIPELINE TEMPLATES"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("Drag-and-drop DAGs -> run in Rust -> export to .ipynb"),
                                    ),
                            )
                            .child(starter_row(
                                "welcome-tpl-quick",
                                "Quick Demo: Tabular Prediction",
                                "4 nodes: sample data -> train/test split -> Ridge Regression -> R² & RMSE score.",
                                "Beginner · 4 nodes",
                                WelcomeStarterKind::QuickDemo,
                            ))
                            .child(starter_row(
                                "welcome-tpl-classical",
                                "Classical ML Regression (Full)",
                                "Load CSV/Parquet, select columns, standardize features, train Ridge, evaluate & export .dit model.",
                                "Tabular · 7 nodes",
                                WelcomeStarterKind::ClassicalMl,
                            ))
                            .child(starter_row(
                                "welcome-tpl-cluster",
                                "Unsupervised Clustering (KMeans)",
                                "Standardize features and group unlabeled data into clusters automatically.",
                                "Clustering · 4 nodes",
                                WelcomeStarterKind::Clustering,
                            ))
                            .child(starter_row(
                                "welcome-tpl-qlora",
                                "LLM Fine-Tuning (QLoRA)",
                                "Load CausalLM, quantize to NF4, attach LoRA adapters, fine-tune, and run prompt eval.",
                                "LLM · 7 nodes",
                                WelcomeStarterKind::Qlora,
                            ))
                            .child(starter_row(
                                "welcome-tpl-rl",
                                "Reinforcement Learning (CartPole PPO)",
                                "Train a PPO policy on CartPole natively in Rust and inspect the reward curve.",
                                "RL · 4 nodes",
                                WelcomeStarterKind::RlCartPole,
                            )),
                    )
                    // Recent Workspaces + Quick Files in current workspace
                    .child(
                        h_flex()
                            .w_full()
                            .flex_wrap()
                            .gap(px(16.))
                            .items_start()
                            .when(!self.recent_workspaces.is_empty(), |row| {
                                row.child(
                                    v_flex()
                                        .flex_1()
                                        .min_w(px(220.))
                                        .gap(px(6.))
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.muted_foreground)
                                                .child("RECENT WORKSPACES"),
                                        )
                                        .children(
                                            self.recent_workspaces
                                                .iter()
                                                .take(5)
                                                .enumerate()
                                                .map(|(ix, ws)| {
                                                    let path = ws.path.clone();
                                                    let path_label = ws.path.display().to_string();
                                                    let name = ws.name.clone();
                                                    h_flex()
                                                        .id(("welcome-recent-ws", ix))
                                                        .w_full()
                                                        .px(px(10.))
                                                        .py(px(6.))
                                                        .gap_2()
                                                        .items_center()
                                                        .rounded(px(5.))
                                                        .bg(palette.surface_card)
                                                        .border_1()
                                                        .border_color(theme.border)
                                                        .cursor_pointer()
                                                        .hover(|s| {
                                                            s.border_color(palette.ochre_accent)
                                                                .bg(palette.surface_elevated)
                                                        })
                                                        .on_click(cx.listener(
                                                            move |_, _, _, cx| {
                                                                cx.emit(
                                                                    WelcomeViewEvent::OpenWorkspace(
                                                                        path.clone(),
                                                                    ),
                                                                );
                                                            },
                                                        ))
                                                        .child(
                                                            Icon::new(IconName::Folder)
                                                                .size(px(13.))
                                                                .text_color(
                                                                    theme.muted_foreground,
                                                                ),
                                                        )
                                                        .child(
                                                            v_flex()
                                                                .flex_1()
                                                                .min_w_0()
                                                                .child(
                                                                    div()
                                                                        .text_xs()
                                                                        .font_weight(
                                                                            FontWeight::MEDIUM,
                                                                        )
                                                                        .text_color(
                                                                            theme.foreground,
                                                                        )
                                                                        .truncate()
                                                                        .child(name),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .text_size(px(10.5))
                                                                        .text_color(
                                                                            theme.muted_foreground,
                                                                        )
                                                                        .truncate()
                                                                        .child(path_label),
                                                                ),
                                                        )
                                                }),
                                        ),
                                )
                            })
                            .when(!self.quick_files.is_empty(), |row| {
                                row.child(
                                    v_flex()
                                        .flex_1()
                                        .min_w(px(220.))
                                        .gap(px(6.))
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.muted_foreground)
                                                .child(format!(
                                                    "FILES IN {}",
                                                    ws_display.to_ascii_uppercase()
                                                )),
                                        )
                                        .children(
                                            self.quick_files
                                                .iter()
                                                .take(5)
                                                .enumerate()
                                                .map(|(ix, file)| {
                                                    let path = file.path.clone();
                                                    let label = file.label.clone();
                                                    let badge = SharedString::from(file.badge);
                                                    h_flex()
                                                        .id(("welcome-quick-file", ix))
                                                        .w_full()
                                                        .px(px(10.))
                                                        .py(px(6.))
                                                        .gap_2()
                                                        .items_center()
                                                        .justify_between()
                                                        .rounded(px(5.))
                                                        .bg(palette.surface_card)
                                                        .border_1()
                                                        .border_color(theme.border)
                                                        .cursor_pointer()
                                                        .hover(|s| {
                                                            s.border_color(palette.ochre_accent)
                                                                .bg(palette.surface_elevated)
                                                        })
                                                        .on_click(cx.listener(
                                                            move |_, _, _, cx| {
                                                                cx.emit(
                                                                    WelcomeViewEvent::OpenWorkspaceFile(
                                                                        path.clone(),
                                                                    ),
                                                                );
                                                            },
                                                        ))
                                                        .child(
                                                            h_flex()
                                                                .flex_1()
                                                                .min_w_0()
                                                                .gap_2()
                                                                .items_center()
                                                                .child(
                                                                    Icon::new(IconName::FileText)
                                                                        .size(px(13.))
                                                                        .text_color(
                                                                            theme.muted_foreground,
                                                                        ),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .text_xs()
                                                                        .text_color(
                                                                            theme.foreground,
                                                                        )
                                                                        .truncate()
                                                                        .child(label),
                                                                ),
                                                        )
                                                        .child(
                                                            div()
                                                                .px(px(5.))
                                                                .py(px(1.))
                                                                .rounded(px(3.))
                                                                .bg(theme.tab_bar)
                                                                .text_size(px(10.))
                                                                .text_color(
                                                                    theme.muted_foreground,
                                                                )
                                                                .flex_shrink_0()
                                                                .child(badge),
                                                        )
                                                }),
                                        ),
                                )
                            }),
                    ),
            )
    }
}
