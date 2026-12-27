use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ide_dap::{
    DapClient, DapUiEvent, DebugBreakpoint, DebugSessionStatus, DebugStackFrame, DebugVariable,
};
use crate::ide_session::{WorkspaceFileWatcher, WorkspaceSessionState, load_session, save_session};
use crate::ide_terminal::{
    InteractiveTerminalSession, TerminalRenderRow, TerminalStreamEvent, TerminalTabState,
    keystroke_to_pty_bytes,
};
use crate::ide_tools::{
    GitGraphRow, GitRemoteOp, GitRepoSnapshot, ProcessStreamEvent, compute_git_graph_layout,
    git_checkout_branch, git_commit, git_create_branch, git_diff_file, git_discard_file,
    git_remote_op_channel, git_stage_file, git_stash_pop, git_stash_push, git_status_snapshot,
    git_status_snapshot_channel, git_unstage_file, is_runnable_script, resolve_script_command,
    spawn_streaming_command,
};
use crate::ide_workspace::{
    SearchMatch, SearchOptions, create_file, create_folder, delete_entry, duplicate_file,
    fuzzy_find_workspace_files, move_entry, rename_entry, replace_in_workspace_channel,
    search_workspace_channel, validate_search_query,
};
use crate::lsp_client::{
    CodeActionEntry, DocumentSymbolEntry, LspManager, apply_workspace_edits_on_disk,
};
use crate::runtime::spawn_tokio_channel;
use crate::state::{
    ColabConnectionState, GitFileStatus, KernelEntry, SshTunnelEntry, WorkspaceNode, WorkspaceScan,
    cancel_kaggle_job_channel, chain_resume_kaggle_channel, discover_local_kernels_channel,
    fetch_kaggle_logs_channel, install_ipykernel_channel, job_status_label, open_local_store_safe,
    poll_kaggle_jobs_channel, pull_kaggle_artifacts_channel, refresh_git_status_channel,
    scan_workspace_tree, spawn_telemetry_channel, start_local_kernel_channel,
    submit_kaggle_job_channel,
};
use crate::theme::{
    DEFAULT_UI_ZOOM_PCT, OkurePalette, ansi_color_to_hsla, apply_theme_mode, apply_ui_zoom,
    clamp_ui_zoom_pct, init_ochre_themes, step_ui_zoom_pct,
};
use crate::views::{
    CanvasTabEvent, CanvasTabView, DataFrameView, DataFrameViewEvent, EditorView, EditorViewEvent,
    FileTabRoute, ModelHubView, ModelHubViewEvent, NotebookView, NotebookViewEvent, SettingsView,
    SettingsViewEvent, TabItem, TabKind, WelcomeQuickFile, WelcomeStarterKind, WelcomeView,
    WelcomeViewEvent, route_file_extension,
};
use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::menu::{AppMenuBar, ContextMenuExt, PopupMenuItem};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::{
    ActiveTheme, Disableable, Icon, IconName, Sizable, StyledExt, TitleBar, h_flex, h_resizable,
    resizable_panel, v_flex, v_resizable,
};
use gpui_kit::{
    AnyElement, AppContext, Bounds, Context, Corners, Edges, Entity, EventEmitter, FocusHandle,
    Focusable, FontWeight, Hsla, InteractiveElement, IntoElement, KeyDownEvent, Menu, MenuItem,
    MouseButton, OwnedMenu, ParentElement, PathBuilder, PathPromptOptions, Render, ScrollHandle,
    StatefulInteractiveElement, Styled, Subscription, UniformListScrollHandle, Window, actions,
    canvas, div, hsla, point, prelude::FluentBuilder, px, quad, rems, size, uniform_list,
};
use lsp_types::DiagnosticSeverity;
use okure_canvas::{
    CanvasGraph, CodegenTarget, NodeCatalog, NodeId, NodePreview, NodeStatus, NodeTemplate,
    WarningSeverity, classical_ml_starter, clustering_starter, qlora_finetune_starter,
    quick_demo_starter, rl_cartpole_starter,
};
use okure_compute::{
    Accelerator, BatchJobRecord, BatchJobSpec, ChainResumeSpec, ColabProvider, SshTunnelManager,
};
use okure_core::notebook::{Cell, NotebookDoc, ScriptLanguage};
use okure_core::settings::{AppSettings, LocalStore, ThemeMode};
use okure_data::TelemetrySnapshot;
use okure_kernels::{
    KernelSession, KernelSpecInfo, KernelStatus, LocalPythonEnv, RemoteWsConfig,
    RemoteWsKernelSession, VariableInfo,
};

actions!(
    okure,
    [
        ToggleCommandPalette,
        ToggleQuickOpenAction,
        FocusSearchAction,
        FocusSearchReplaceAction,
        FocusGitAction,
        FocusProblemsAction,
        ToggleOutlineAction,
        CodeActionsAction,
        RenameSymbolAction,
        FindReferencesAction,
        FormatDocumentAction,
        ToggleMarkdownPreviewAction,
        ToggleMarkdownSplitAction,
        ToggleBreakpointAction,
        DebugActiveFileAction,
        RunActiveFileAction,
        ToggleAutoSaveAction,
        ToggleBottomDrawer,
        ToggleSidebarAction,
        ToggleInspectorAction,
        ToggleSplitPaneAction,
        OpenWelcomeAction,
        NewNotebookAction,
        NewCanvasAction,
        NewCanvasQloraAction,
        NewCanvasRlAction,
        OpenFileAction,
        OpenDirectoryAction,
        ExportCanvasAction,
        SaveActiveTabAction,
        CloseActiveTabAction,
        OpenSettingsAction,
        ToggleThemeAction,
        ZoomInAction,
        ZoomOutAction,
        ZoomResetAction,
        RefreshWorkspaceAction,
        DiscoverKernelsAction,
        ClosePaletteAction,
        QuitAction,
    ]
);

fn build_app_menus() -> Vec<OwnedMenu> {
    vec![
        Menu::new("File")
            .items([
                MenuItem::action("New Notebook", NewNotebookAction),
                MenuItem::action("New Canvas: Classical ML", NewCanvasAction),
                MenuItem::action("New Canvas: QLoRA Finetune", NewCanvasQloraAction),
                MenuItem::action("New Canvas: RL CartPole", NewCanvasRlAction),
                MenuItem::separator(),
                MenuItem::action("Open File...", OpenFileAction),
                MenuItem::action("Open Directory...", OpenDirectoryAction),
                MenuItem::separator(),
                MenuItem::action("Save Active Tab", SaveActiveTabAction),
                MenuItem::action("Toggle Auto Save", ToggleAutoSaveAction),
                MenuItem::action("Run Active Script", RunActiveFileAction),
                MenuItem::action("Close Active Tab", CloseActiveTabAction),
                MenuItem::separator(),
                MenuItem::action("Settings...", OpenSettingsAction),
                MenuItem::action("Quit Okure", QuitAction),
            ])
            .owned(),
        Menu::new("View")
            .items([
                MenuItem::action("Welcome Home", OpenWelcomeAction),
                MenuItem::action("Command Palette...", ToggleCommandPalette),
                MenuItem::action("Quick Open File...", ToggleQuickOpenAction),
                MenuItem::action("Search in Workspace", FocusSearchAction),
                MenuItem::action("Search & Replace", FocusSearchReplaceAction),
                MenuItem::action("Document Outline...", ToggleOutlineAction),
                MenuItem::action("Source Control (Git)", FocusGitAction),
                MenuItem::action("Problems", FocusProblemsAction),
                MenuItem::separator(),
                MenuItem::action("Code Actions / Quick Fix...", CodeActionsAction),
                MenuItem::action("Rename Symbol...", RenameSymbolAction),
                MenuItem::action("Find All References", FindReferencesAction),
                MenuItem::action("Format Document", FormatDocumentAction),
                MenuItem::action("Toggle Markdown Preview", ToggleMarkdownPreviewAction),
                MenuItem::action("Toggle Markdown Split Preview", ToggleMarkdownSplitAction),
                MenuItem::separator(),
                MenuItem::action("Toggle Left Sidebar", ToggleSidebarAction),
                MenuItem::action("Toggle Right Inspector", ToggleInspectorAction),
                MenuItem::action("Toggle Bottom Drawer", ToggleBottomDrawer),
                MenuItem::action("Toggle Split Pane", ToggleSplitPaneAction),
                MenuItem::separator(),
                MenuItem::action("Switch Theme (Dark / Light)", ToggleThemeAction),
                MenuItem::separator(),
                MenuItem::action("Zoom In", ZoomInAction),
                MenuItem::action("Zoom Out", ZoomOutAction),
                MenuItem::action("Reset Zoom (100%)", ZoomResetAction),
            ])
            .owned(),
        Menu::new("Debug")
            .items([
                MenuItem::action("Debug Active File", DebugActiveFileAction),
                MenuItem::action("Toggle Breakpoint", ToggleBreakpointAction),
            ])
            .owned(),
        Menu::new("Canvas")
            .items([MenuItem::action(
                "Export Active Canvas to .ipynb",
                ExportCanvasAction,
            )])
            .owned(),
        Menu::new("Compute")
            .items([
                MenuItem::action("Discover Local Kernels", DiscoverKernelsAction),
                MenuItem::action("Refresh Workspace & Git", RefreshWorkspaceAction),
            ])
            .owned(),
    ]
}

/// Returns indices into `nodes` for entries whose ancestor folders are all expanded.
pub fn visible_workspace_node_indices(
    nodes: &[WorkspaceNode],
    root: &Path,
    expanded: &BTreeSet<PathBuf>,
) -> Vec<usize> {
    nodes
        .iter()
        .enumerate()
        .filter_map(|(idx, node)| {
            if !node.path.starts_with(root) {
                return None;
            }
            let mut cur = node.path.parent();
            while let Some(dir) = cur {
                if dir == root {
                    return Some(idx);
                }
                if !expanded.contains(dir) {
                    return None;
                }
                cur = dir.parent();
            }
            None
        })
        .collect()
}

/// Filters flattened [`WorkspaceNode`] entries so children are only shown when every ancestor folder is expanded.
#[cfg(test)]
pub fn visible_workspace_nodes<'a>(
    nodes: &'a [WorkspaceNode],
    root: &Path,
    expanded: &BTreeSet<PathBuf>,
) -> Vec<&'a WorkspaceNode> {
    visible_workspace_node_indices(nodes, root, expanded)
        .into_iter()
        .filter_map(|idx| nodes.get(idx))
        .collect()
}

/// Active sidebar section in the left activity bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SidebarSection {
    Files,
    Search,
    Git,
    ComputeAndJobs,
    Models,
    Nodes,
}

#[derive(Debug, Clone)]
enum ExplorerPrompt {
    NewFile(PathBuf),
    NewFolder(PathBuf),
    Rename(PathBuf),
    Move(PathBuf),
}

#[derive(Debug, Clone)]
enum PendingUnsavedAction {
    CloseTab { pane: PaneTarget, idx: usize },
    CloseOtherTabs { pane: PaneTarget, keep_idx: usize },
    Quit,
}

/// Active tab inside the bottom drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomDrawerTab {
    Terminal,
    Problems,
    Debug,
    Telemetry,
    Logs,
}

/// Target center pane for multi-tab / split-view hosting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaneTarget {
    Left,
    Right,
}

/// Command Palette action descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaletteCommandId {
    OpenWelcome,
    OpenWorkspaceFolder,
    QuickOpenFile,
    SearchWorkspace,
    SearchReplace,
    OpenSourceControl,
    ToggleOutline,
    CodeActions,
    RenameSymbol,
    FindReferences,
    FormatDocument,
    FocusProblems,
    ToggleBreakpoint,
    DebugActiveFile,
    RunActiveFile,
    ToggleAutoSave,
    NewNotebook,
    NewCanvasQuickDemo,
    NewCanvasClassicalMl,
    NewCanvasQlora,
    NewCanvasRl,
    SwitchTheme,
    ZoomIn,
    ZoomOut,
    ZoomReset,
    ToggleBottomDrawer,
    ToggleSplitPane,
    OpenSettings,
    ExportActiveCanvasToIpynb,
    RefreshWorkspace,
    DiscoverKernels,
}

/// Metadata for one Command Palette entry.
#[derive(Debug, Clone)]
pub struct PaletteCommand {
    pub id: PaletteCommandId,
    pub title: &'static str,
    pub subtitle: &'static str,
    pub shortcut: &'static str,
}

pub fn builtin_palette_commands() -> Vec<PaletteCommand> {
    vec![
        PaletteCommand {
            id: PaletteCommandId::OpenWelcome,
            title: "Open Welcome Home",
            subtitle: "Show Okure start page with quick workflows, templates, and recent folders",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::OpenWorkspaceFolder,
            title: "Open Directory / Switch Workspace",
            subtitle: "Choose a workspace directory to open in Project Files",
            shortcut: "Ctrl+K Ctrl+O",
        },
        PaletteCommand {
            id: PaletteCommandId::QuickOpenFile,
            title: "Quick Open File...",
            subtitle: "Fuzzy-find and open a file in the current workspace",
            shortcut: "Ctrl+P",
        },
        PaletteCommand {
            id: PaletteCommandId::SearchWorkspace,
            title: "Search in Workspace",
            subtitle: "Find text across files in the workspace",
            shortcut: "Ctrl+Shift+F",
        },
        PaletteCommand {
            id: PaletteCommandId::SearchReplace,
            title: "Search & Replace in Workspace",
            subtitle: "Find and replace across files with regex, whole word, and globs",
            shortcut: "Ctrl+Shift+H",
        },
        PaletteCommand {
            id: PaletteCommandId::OpenSourceControl,
            title: "Source Control (Git)",
            subtitle: "Stage, unstage, diff, discard, branch, stash, and commit Git changes",
            shortcut: "Ctrl+Shift+G",
        },
        PaletteCommand {
            id: PaletteCommandId::ToggleOutline,
            title: "Go to Symbol in Editor (Document Outline)",
            subtitle: "List and jump to LSP symbols in the active file",
            shortcut: "Ctrl+Shift+O",
        },
        PaletteCommand {
            id: PaletteCommandId::CodeActions,
            title: "Code Actions / Quick Fix",
            subtitle: "Request LSP quick fixes and refactors at cursor",
            shortcut: "Ctrl+.",
        },
        PaletteCommand {
            id: PaletteCommandId::RenameSymbol,
            title: "Rename Symbol",
            subtitle: "Rename the symbol under the cursor via LSP",
            shortcut: "F2",
        },
        PaletteCommand {
            id: PaletteCommandId::FindReferences,
            title: "Find All References",
            subtitle: "List all LSP references in the Search sidebar",
            shortcut: "Shift+F12",
        },
        PaletteCommand {
            id: PaletteCommandId::FormatDocument,
            title: "Format Document",
            subtitle: "Format the active file using the attached LSP server",
            shortcut: "Shift+Alt+F",
        },
        PaletteCommand {
            id: PaletteCommandId::FocusProblems,
            title: "View Problems (Diagnostics)",
            subtitle: "Open the Problems panel with workspace errors and warnings",
            shortcut: "Ctrl+Shift+M",
        },
        PaletteCommand {
            id: PaletteCommandId::ToggleBreakpoint,
            title: "Toggle Breakpoint",
            subtitle: "Toggle a debug breakpoint at the active editor cursor line",
            shortcut: "F9",
        },
        PaletteCommand {
            id: PaletteCommandId::DebugActiveFile,
            title: "Debug Active File",
            subtitle: "Launch a DAP debug session for the active script",
            shortcut: "Ctrl+F5",
        },
        PaletteCommand {
            id: PaletteCommandId::RunActiveFile,
            title: "Run Active Script",
            subtitle: "Execute the active script in the streaming Terminal drawer",
            shortcut: "Ctrl+Alt+R",
        },
        PaletteCommand {
            id: PaletteCommandId::ToggleAutoSave,
            title: "Toggle Auto Save",
            subtitle: "Enable or disable debounced automatic saving for editors",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::NewNotebook,
            title: "New Polyglot Notebook (.ipynb)",
            subtitle: "Create a fresh Python/R/Julia/Rust notebook tab",
            shortcut: "Ctrl+N",
        },
        PaletteCommand {
            id: PaletteCommandId::NewCanvasQuickDemo,
            title: "Run 5-Second Visual ML Demo",
            subtitle: "Open & run a simple 4-node Ridge Regression pipeline natively on ochreml",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::NewCanvasClassicalMl,
            title: "New Canvas: Classical ML Starter",
            subtitle: "Open visual Ridge Regression DAG on ochreml",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::NewCanvasQlora,
            title: "New Canvas: QLoRA Finetune Starter",
            subtitle: "Open visual CausalLM + NF4 + LoRA + Muon DAG",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::NewCanvasRl,
            title: "New Canvas: RL CartPole PPO Starter",
            subtitle: "Open visual CartPole PPO training DAG",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::SwitchTheme,
            title: "Switch Theme (Ochre Dark / Ochre Light)",
            subtitle: "Toggle between Ochre Dark and Ochre Light",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::ToggleBottomDrawer,
            title: "Toggle Bottom Drawer (Terminal / Telemetry / Logs)",
            subtitle: "Show or hide the bottom panel",
            shortcut: "Ctrl+`",
        },
        PaletteCommand {
            id: PaletteCommandId::ToggleSplitPane,
            title: "Toggle Right Split Pane",
            subtitle: "Open or close the side-by-side split pane",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::ExportActiveCanvasToIpynb,
            title: "Export Active Canvas to .ipynb in Split Pane",
            subtitle: "Generate deterministic nbformat v4 notebook beside Canvas",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::OpenSettings,
            title: "Open Settings (Kaggle / Colab / SSH / Theme)",
            subtitle: "Configure credentials, OAuth loopback, and SSH tunnels",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::RefreshWorkspace,
            title: "Refresh Workspace Tree & Git Status",
            subtitle: "Re-scan files and run git status --porcelain",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::DiscoverKernels,
            title: "Discover Local Jupyter Kernels",
            subtitle: "Scan Python, R, Julia, and Rust (evcxr) kernelspecs",
            shortcut: "",
        },
        PaletteCommand {
            id: PaletteCommandId::ZoomIn,
            title: "View: Zoom In",
            subtitle: "Increase UI and editor zoom level",
            shortcut: "Ctrl+=",
        },
        PaletteCommand {
            id: PaletteCommandId::ZoomOut,
            title: "View: Zoom Out",
            subtitle: "Decrease UI and editor zoom level",
            shortcut: "Ctrl+-",
        },
        PaletteCommand {
            id: PaletteCommandId::ZoomReset,
            title: "View: Reset Zoom (100%)",
            subtitle: "Restore default UI and editor zoom level",
            shortcut: "Ctrl+0",
        },
    ]
}

/// Fuzzy subsequence + substring filter for Command Palette actions.
pub fn filter_palette_commands<'a>(
    query: &str,
    commands: &'a [PaletteCommand],
) -> Vec<&'a PaletteCommand> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return commands.iter().collect();
    }

    let mut scored: Vec<(i32, &'a PaletteCommand)> = commands
        .iter()
        .filter_map(|cmd| {
            let haystack = format!("{} {}", cmd.title, cmd.subtitle).to_ascii_lowercase();
            fuzzy_score(&q, &haystack).map(|score| (score, cmd))
        })
        .collect();
    scored.sort_by_key(|a| std::cmp::Reverse(a.0));
    scored.into_iter().map(|(_, c)| c).collect()
}

fn fuzzy_score(needle: &str, haystack: &str) -> Option<i32> {
    if haystack.contains(needle) {
        return Some(1000 - haystack.len() as i32);
    }
    let mut h_chars = haystack.chars();
    let mut score = 0i32;
    let mut streak = 0i32;
    for nc in needle.chars() {
        let mut found = false;
        for hc in h_chars.by_ref() {
            if hc == nc {
                streak += 1;
                score += 10 + streak * 5;
                found = true;
                break;
            } else {
                streak = 0;
            }
        }
        if !found {
            return None;
        }
    }
    Some(score)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LogFilter {
    All,
    Errors,
    Warnings,
}

#[derive(Debug, Clone)]
pub(crate) struct LogEntry {
    timestamp: String,
    level: LogLevel,
    source: String,
    message: String,
}

fn current_hms_string() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() % 86_400)
        .unwrap_or(0);
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn infer_log_level(msg: &str) -> LogLevel {
    let lc = msg.to_ascii_lowercase();
    if lc.contains("error")
        || lc.contains("failed")
        || lc.contains("stopped:")
        || lc.contains("cannot ")
        || lc.contains("not found")
    {
        LogLevel::Error
    } else if lc.contains("warn") || lc.contains("cancelled") {
        LogLevel::Warn
    } else {
        LogLevel::Info
    }
}

fn filter_log_entries(logs: &VecDeque<LogEntry>, filter: LogFilter) -> Vec<&LogEntry> {
    logs.iter()
        .filter(|entry| match filter {
            LogFilter::All => true,
            LogFilter::Errors => entry.level == LogLevel::Error,
            LogFilter::Warnings => matches!(entry.level, LogLevel::Warn | LogLevel::Error),
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum StatusBarEvent {
    Problems,
    Logs,
    Theme,
    ZoomReset,
}

/// Isolated native status bar entity so 1 Hz telemetry updates never re-render the canvas or workbench.
struct StatusBarView {
    telemetry: Option<TelemetrySnapshot>,
    active_kernels: usize,
    total_kernels: usize,
    error_count: usize,
    warn_count: usize,
    diag_errors: usize,
    diag_warnings: usize,
    ui_zoom_pct: u16,
    status_message: String,
}

impl EventEmitter<StatusBarEvent> for StatusBarView {}

impl StatusBarView {
    fn new(status_message: impl Into<String>) -> Self {
        Self {
            telemetry: None,
            active_kernels: 0,
            total_kernels: 0,
            error_count: 0,
            warn_count: 0,
            diag_errors: 0,
            diag_warnings: 0,
            ui_zoom_pct: DEFAULT_UI_ZOOM_PCT,
            status_message: status_message.into(),
        }
    }
}

impl Render for StatusBarView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let palette = OkurePalette::from_theme(theme);
        let telem_text = if let Some(ref s) = self.telemetry {
            format!(
                "CPU {:.0}%  RAM {:.0}/{:.0} MB",
                s.cpu_usage_pct, s.ram_used_mb, s.ram_total_mb
            )
        } else {
            "Telemetry...".to_string()
        };

        h_flex()
            .w_full()
            .h(rems(1.5))
            .px_2()
            .justify_between()
            .items_center()
            .bg(theme.status_bar)
            .border_t_1()
            .border_color(theme.status_bar_border)
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(
                        if self.active_kernels > 0 {
                            palette.badge_ok_fg
                        } else {
                            theme.muted_foreground
                        },
                    ))
                    .child(
                        div()
                            .text_size(rems(0.72))
                            .text_color(theme.foreground)
                            .child(format!(
                                "Kernels {}/{}",
                                self.active_kernels, self.total_kernels
                            )),
                    )
                    .child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                    .child(
                        div()
                            .id("sb-problems-btn")
                            .px(px(5.))
                            .h(rems(1.15))
                            .gap_1()
                            .h_flex()
                            .items_center()
                            .rounded(px(3.))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.accent))
                            .on_click(cx.listener(|_, _, _, cx| {
                                cx.emit(StatusBarEvent::Problems);
                            }))
                            .child(
                                Icon::new(LucideIcon::CircleAlert)
                                    .size(rems(0.72))
                                    .text_color(if self.diag_errors > 0 {
                                        palette.badge_err_fg
                                    } else {
                                        theme.muted_foreground
                                    }),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.72))
                                    .text_color(if self.diag_errors > 0 {
                                        palette.badge_err_fg
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(format!("E:{}", self.diag_errors)),
                            )
                            .child(
                                Icon::new(LucideIcon::TriangleAlert)
                                    .size(rems(0.72))
                                    .text_color(if self.diag_warnings > 0 {
                                        palette.badge_warn_fg
                                    } else {
                                        theme.muted_foreground
                                    }),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.72))
                                    .text_color(if self.diag_warnings > 0 {
                                        palette.badge_warn_fg
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(format!("W:{}", self.diag_warnings)),
                            ),
                    )
                    .child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                    .child(
                        div()
                            .id("sb-logs-btn")
                            .px(px(5.))
                            .h(rems(1.15))
                            .gap_1()
                            .h_flex()
                            .items_center()
                            .rounded(px(3.))
                            .when(self.error_count > 0, |d| d.bg(palette.badge_err_bg))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.accent))
                            .on_click(cx.listener(|_, _, _, cx| {
                                cx.emit(StatusBarEvent::Logs);
                            }))
                            .when(self.error_count > 0, |row| {
                                row.child(
                                    div()
                                        .w(px(5.))
                                        .h(px(5.))
                                        .rounded(px(2.5))
                                        .bg(palette.badge_err_fg),
                                )
                            })
                            .child(
                                div()
                                    .text_size(rems(0.72))
                                    .text_color(if self.error_count > 0 {
                                        palette.badge_err_fg
                                    } else if self.warn_count > 0 {
                                        palette.badge_warn_fg
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(if self.error_count > 0 {
                                        format!("Errors: {}", self.error_count)
                                    } else {
                                        "Logs".to_string()
                                    }),
                            ),
                    )
                    .child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                    .child(
                        div()
                            .text_size(rems(0.72))
                            .text_color(theme.muted_foreground)
                            .truncate()
                            .child(self.status_message.clone()),
                    ),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .child(
                        div()
                            .font_family(theme.mono_font_family.clone())
                            .text_size(rems(0.72))
                            .text_color(theme.muted_foreground)
                            .child(telem_text),
                    )
                    .when(self.ui_zoom_pct != DEFAULT_UI_ZOOM_PCT, |row| {
                        row.child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                            .child(
                                div()
                                    .id("sb-zoom-reset-btn")
                                    .px(px(5.))
                                    .h(rems(1.15))
                                    .h_flex()
                                    .items_center()
                                    .rounded(px(3.))
                                    .bg(palette.ochre_soft_bg)
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_click(cx.listener(|_, _, _, cx| {
                                        cx.emit(StatusBarEvent::ZoomReset);
                                    }))
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(rems(0.72))
                                            .text_color(palette.ochre_accent)
                                            .child(format!("{}%", self.ui_zoom_pct)),
                                    ),
                            )
                    })
                    .child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                    .child(
                        div()
                            .id("sb-theme-btn")
                            .px(px(5.))
                            .h(rems(1.15))
                            .h_flex()
                            .items_center()
                            .rounded(px(2.))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.accent))
                            .on_click(cx.listener(|_, _, _, cx| {
                                cx.emit(StatusBarEvent::Theme);
                            }))
                            .child(
                                div()
                                    .text_size(rems(0.72))
                                    .text_color(theme.muted_foreground)
                                    .child(if palette.is_dark { "Dark" } else { "Light" }),
                            ),
                    ),
            )
    }
}

/// Hybrid Zed + DataSpell Okure IDE shell.
pub struct OkureShell {
    focus_handle: FocusHandle,
    menu_bar: Entity<AppMenuBar>,
    store: Option<LocalStore>,
    settings: AppSettings,
    workspace_root: PathBuf,
    workspace_scan: WorkspaceScan,
    visible_file_indices: Vec<usize>,
    files_scroll_handle: UniformListScrollHandle,
    recent_workspaces: Vec<okure_core::settings::WorkspaceRecord>,
    expanded_dirs: BTreeSet<PathBuf>,
    explorer_prompt: Option<ExplorerPrompt>,
    explorer_prompt_input: Entity<InputState>,
    node_search_input: Entity<InputState>,
    expanded_node_groups: BTreeSet<String>,
    starters_open: bool,
    compute_remote_open: bool,
    selected_file: Option<PathBuf>,
    git_map: BTreeMap<String, GitFileStatus>,
    git_snapshot: GitRepoSnapshot,
    git_commit_input: Entity<InputState>,
    git_selected_diff: Option<(String, bool, String)>,
    git_branches_open: bool,
    git_new_branch_open: bool,
    git_new_branch_input: Entity<InputState>,
    git_remote_running: bool,
    lsp_manager: Arc<LspManager>,
    search_input: Entity<InputState>,
    search_replace_open: bool,
    search_replace_input: Entity<InputState>,
    search_use_regex: bool,
    search_whole_word: bool,
    search_filters_open: bool,
    search_include_input: Entity<InputState>,
    search_exclude_input: Entity<InputState>,
    search_error: Option<String>,
    search_case_sensitive: bool,
    search_running: bool,
    search_replace_running: bool,
    search_results: Vec<SearchMatch>,
    search_scroll_handle: UniformListScrollHandle,
    search_generation: u64,
    search_executed_query: String,
    active_sidebar: SidebarSection,
    sidebar_visible: bool,
    inspector_visible: bool,
    focus_mode: bool,
    auto_save: bool,
    _file_watcher: Option<WorkspaceFileWatcher>,

    // Center Multi-Tab + Split View
    left_tabs: Vec<TabItem>,
    left_active: usize,
    right_tabs: Vec<TabItem>,
    right_active: usize,
    split_visible: bool,
    focused_pane: PaneTarget,

    // Right Context Inspector data
    active_variables: Vec<VariableInfo>,
    inspector_param_key: Entity<InputState>,
    inspector_param_val: Entity<InputState>,

    // Compute & Overnight Jobs
    kernels: Vec<KernelEntry>,
    workspace_python_envs: Vec<LocalPythonEnv>,
    installing_ipykernel_env: Option<PathBuf>,
    jobs: Vec<BatchJobRecord>,
    colab_state: ColabConnectionState,
    colab_status: String,
    ssh_tunnels: Vec<SshTunnelEntry>,

    // Bottom Drawer: Terminal, Problems, Debug, Telemetry, Logs
    drawer_open: bool,
    drawer_tab: BottomDrawerTab,
    terminal_focus_handle: FocusHandle,
    terminal_scroll_handles: BTreeMap<usize, ScrollHandle>,
    terminal_tabs: Vec<TerminalTabState>,
    active_terminal_tab: usize,
    next_terminal_id: usize,
    terminal_script_running: bool,
    terminal_script_tab_id: Option<usize>,
    terminal_cancel: Option<Arc<AtomicBool>>,
    terminal_run_id: u64,
    debug_client: Option<Arc<DapClient>>,
    debug_status: DebugSessionStatus,
    debug_stack: Vec<DebugStackFrame>,
    debug_selected_frame: Option<i64>,
    debug_variables: Vec<DebugVariable>,
    debug_watches: Vec<(String, String)>,
    debug_watch_input: Entity<InputState>,
    debug_output: Vec<(String, String)>,
    debug_breakpoints: Vec<DebugBreakpoint>,
    debug_active_location: Option<(PathBuf, usize)>,
    telemetry: Option<TelemetrySnapshot>,
    telemetry_cpu_history: VecDeque<f32>,
    logs: VecDeque<LogEntry>,
    log_filter: LogFilter,

    // Command Palette, Quick Open, Outline, Code Actions, Rename, Confirm modals
    palette_open: bool,
    palette_input: Entity<InputState>,
    palette_selected: usize,
    all_commands: Vec<PaletteCommand>,
    quick_open_open: bool,
    quick_open_input: Entity<InputState>,
    quick_open_selected: usize,
    outline_open: bool,
    outline_input: Entity<InputState>,
    outline_symbols: Vec<DocumentSymbolEntry>,
    outline_loading: bool,
    outline_selected: usize,
    outline_error: Option<String>,
    code_actions_open: bool,
    code_actions: Vec<CodeActionEntry>,
    code_actions_loading: bool,
    code_actions_selected: usize,
    code_actions_error: Option<String>,
    rename_open: bool,
    rename_input: Entity<InputState>,
    rename_target: Option<(PathBuf, usize, usize)>,
    rename_running: bool,
    rename_error: Option<String>,
    pending_confirm: Option<PendingUnsavedAction>,

    status_bar: Entity<StatusBarView>,
    ui_zoom_pct: u16,
    status_message: String,
    _subscriptions: Vec<Subscription>,
}

impl Focusable for OkureShell {
    fn focus_handle(&self, _cx: &gpui_kit::App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl OkureShell {
    /// Initializes `OkureShell`, loads `LocalStore` settings/jobs, registers Ochre themes, and starts telemetry.
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let store = open_local_store_safe();
        let settings = store
            .as_ref()
            .and_then(|s| s.load_settings().ok())
            .unwrap_or_default();
        let jobs = store
            .as_ref()
            .and_then(|s| s.load_jobs().ok())
            .unwrap_or_default();

        init_ochre_themes(&settings, cx);
        gpui_kit::base::GlobalState::global_mut(cx).set_app_menus(build_app_menus());
        let menu_bar = AppMenuBar::new(cx);

        let restored_session = load_session().filter(|s| s.workspace_root.is_dir());
        let ui_zoom_pct = restored_session
            .as_ref()
            .map(|s| clamp_ui_zoom_pct(s.ui_zoom_pct))
            .unwrap_or(DEFAULT_UI_ZOOM_PCT);
        apply_ui_zoom(
            ui_zoom_pct,
            settings.ui_font_size,
            settings.editor_font_size,
            window,
            cx,
        );
        let workspace_root = restored_session
            .as_ref()
            .map(|s| s.workspace_root.clone())
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let recent_workspaces = if let Some(ref st) = store {
            st.record_workspace(&workspace_root).unwrap_or_default()
        } else {
            Vec::new()
        };

        let terminal_focus_handle = cx.focus_handle();
        let palette_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Type a command or action..."));
        let quick_open_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Go to file in workspace..."));
        let outline_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Filter document symbols..."));
        let rename_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("New symbol name..."));
        let explorer_prompt_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Enter name..."));
        let search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search in workspace (Enter)..."));
        let search_replace_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Replace with..."));
        let search_include_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("e.g. *.rs, src/**/*.py"));
        let search_exclude_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("e.g. *.lock, tests/**"));
        let git_commit_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Commit message..."));
        let git_new_branch_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("New branch name..."));
        let debug_watch_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Watch expression (Enter)..."));
        let inspector_param_key = cx.new(|cx| InputState::new(window, cx).placeholder("param key"));
        let inspector_param_val =
            cx.new(|cx| InputState::new(window, cx).placeholder("JSON value"));
        let node_search_input = cx.new(|cx| {
            InputState::new(window, cx).placeholder(format!(
                "Search {} nodes...",
                okure_canvas::NodeCatalog::builtin().all().len()
            ))
        });

        let mut subscriptions = Vec::new();
        subscriptions.push(cx.subscribe_in(
            &debug_watch_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.evaluate_debug_watch(window, cx);
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &palette_input,
            window,
            |this, _, event, window, cx| match event {
                InputEvent::Change => {
                    this.palette_selected = 0;
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.execute_selected_palette_command(window, cx);
                }
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &quick_open_input,
            window,
            |this, _, event, window, cx| match event {
                InputEvent::Change => {
                    this.quick_open_selected = 0;
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.execute_selected_quick_open(window, cx);
                }
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &outline_input,
            window,
            |this, _, event, window, cx| match event {
                InputEvent::Change => {
                    this.outline_selected = 0;
                    cx.notify();
                }
                InputEvent::PressEnter { .. } => {
                    this.execute_selected_outline_symbol(window, cx);
                }
                _ => {}
            },
        ));
        subscriptions.push(
            cx.subscribe_in(&rename_input, window, |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.confirm_rename_symbol(window, cx);
                }
            }),
        );
        subscriptions.push(cx.subscribe_in(
            &explorer_prompt_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.confirm_explorer_prompt(window, cx);
                }
            },
        ));
        subscriptions.push(
            cx.subscribe_in(
                &search_input,
                window,
                |this, _, event, window, cx| match event {
                    InputEvent::PressEnter { .. } => this.run_workspace_search(window, cx),
                    InputEvent::Change => this.schedule_workspace_search(window, cx),
                    _ => {}
                },
            ),
        );
        subscriptions.push(cx.subscribe_in(
            &search_replace_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.run_workspace_replace(window, cx);
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &search_include_input,
            window,
            |this, _, event, window, cx| match event {
                InputEvent::PressEnter { .. } => this.run_workspace_search(window, cx),
                InputEvent::Change => this.schedule_workspace_search(window, cx),
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &search_exclude_input,
            window,
            |this, _, event, window, cx| match event {
                InputEvent::PressEnter { .. } => this.run_workspace_search(window, cx),
                InputEvent::Change => this.schedule_workspace_search(window, cx),
                _ => {}
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &git_commit_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.commit_git_changes(window, cx);
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &git_new_branch_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.create_git_branch(window, cx);
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &node_search_input,
            window,
            |_, _, event, _window, cx| {
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            },
        ));
        subscriptions.push(cx.subscribe_in(
            &inspector_param_val,
            window,
            |this, _, event, _window, cx| {
                if matches!(event, InputEvent::PressEnter { .. })
                    && let Some(TabKind::Canvas(cv)) = this.active_tab().map(|t| t.kind.clone())
                    && let Some(node_id) = cv.read(cx).canvas().read(cx).selected_node()
                {
                    this.apply_inspector_node_param(node_id, cx);
                }
            },
        ));

        let git_map = BTreeMap::new();
        let workspace_scan = scan_workspace_tree(&workspace_root, &git_map, 4);
        let expanded_dirs = BTreeSet::new();
        let visible_file_indices =
            visible_workspace_node_indices(&workspace_scan.nodes, &workspace_root, &expanded_dirs);
        let ssh_tunnels = settings
            .ssh_profiles
            .iter()
            .cloned()
            .map(SshTunnelEntry::from_profile)
            .collect();

        let status_bar = cx.new(|_| StatusBarView::new("Ready"));
        subscriptions.push(
            cx.subscribe_in(
                &status_bar,
                window,
                |this, _, event, window, cx| match event {
                    StatusBarEvent::Problems => {
                        this.drawer_open =
                            !this.drawer_open || this.drawer_tab != BottomDrawerTab::Problems;
                        this.drawer_tab = BottomDrawerTab::Problems;
                        this.persist_session();
                        cx.notify();
                    }
                    StatusBarEvent::Logs => {
                        this.drawer_open =
                            !this.drawer_open || this.drawer_tab != BottomDrawerTab::Logs;
                        this.drawer_tab = BottomDrawerTab::Logs;
                        this.persist_session();
                        cx.notify();
                    }
                    StatusBarEvent::Theme => {
                        this.toggle_theme(cx);
                    }
                    StatusBarEvent::ZoomReset => {
                        this.set_ui_zoom(DEFAULT_UI_ZOOM_PCT, window, cx);
                    }
                },
            ),
        );

        let lsp_manager = LspManager::new(workspace_root.clone());
        let initial_term_tab = TerminalTabState::new(1, "Shell 1", workspace_root.clone());
        let mut terminal_scroll_handles = BTreeMap::new();
        terminal_scroll_handles.insert(1, ScrollHandle::new());

        let (sidebar_visible, inspector_visible, drawer_open, split_visible, auto_save) =
            if let Some(ref s) = restored_session {
                (
                    s.sidebar_visible,
                    s.inspector_visible,
                    s.drawer_open,
                    s.split_visible,
                    s.auto_save,
                )
            } else {
                // Hidden-until-summoned editorial defaults so research content owns the screen.
                (false, false, false, false, false)
            };

        let mut shell = Self {
            focus_handle: cx.focus_handle(),
            menu_bar,
            store,
            settings,
            workspace_root,
            workspace_scan,
            visible_file_indices,
            files_scroll_handle: UniformListScrollHandle::new(),
            recent_workspaces,
            expanded_dirs,
            explorer_prompt: None,
            explorer_prompt_input,
            node_search_input,
            expanded_node_groups: BTreeSet::from(["Data, Split & Eval".to_string()]),
            starters_open: false,
            compute_remote_open: false,
            selected_file: None,
            git_map,
            git_snapshot: GitRepoSnapshot::default(),
            git_commit_input,
            git_selected_diff: None,
            git_branches_open: false,
            git_new_branch_open: false,
            git_new_branch_input,
            git_remote_running: false,
            lsp_manager,
            search_input,
            search_replace_open: false,
            search_replace_input,
            search_use_regex: false,
            search_whole_word: false,
            search_filters_open: false,
            search_include_input,
            search_exclude_input,
            search_error: None,
            search_case_sensitive: false,
            search_running: false,
            search_replace_running: false,
            search_results: Vec::new(),
            search_scroll_handle: UniformListScrollHandle::new(),
            search_generation: 0,
            search_executed_query: String::new(),
            active_sidebar: SidebarSection::Files,
            sidebar_visible,
            inspector_visible,
            focus_mode: false,
            auto_save,
            _file_watcher: None,
            left_tabs: Vec::new(),
            left_active: 0,
            right_tabs: Vec::new(),
            right_active: 0,
            split_visible,
            focused_pane: PaneTarget::Left,
            active_variables: Vec::new(),
            inspector_param_key,
            inspector_param_val,
            kernels: Vec::new(),
            workspace_python_envs: Vec::new(),
            installing_ipykernel_env: None,
            jobs,
            colab_state: ColabConnectionState::Disconnected,
            colab_status: "Not connected".to_string(),
            ssh_tunnels,
            drawer_open,
            drawer_tab: BottomDrawerTab::Logs,
            terminal_focus_handle,
            terminal_scroll_handles,
            terminal_tabs: vec![initial_term_tab],
            active_terminal_tab: 0,
            next_terminal_id: 2,
            terminal_script_running: false,
            terminal_script_tab_id: None,
            terminal_cancel: None,
            terminal_run_id: 0,
            debug_client: None,
            debug_status: DebugSessionStatus::Idle,
            debug_stack: Vec::new(),
            debug_selected_frame: None,
            debug_variables: Vec::new(),
            debug_watches: Vec::new(),
            debug_watch_input,
            debug_output: Vec::new(),
            debug_breakpoints: Vec::new(),
            debug_active_location: None,
            telemetry: None,
            telemetry_cpu_history: VecDeque::with_capacity(40),
            logs: VecDeque::from([LogEntry {
                timestamp: current_hms_string(),
                level: LogLevel::Info,
                source: "Studio".to_string(),
                message: "Okure Studio initialized (^v^)".to_string(),
            }]),
            log_filter: LogFilter::All,
            palette_open: false,
            palette_input,
            palette_selected: 0,
            all_commands: builtin_palette_commands(),
            quick_open_open: false,
            quick_open_input,
            quick_open_selected: 0,
            outline_open: false,
            outline_input,
            outline_symbols: Vec::new(),
            outline_loading: false,
            outline_selected: 0,
            outline_error: None,
            code_actions_open: false,
            code_actions: Vec::new(),
            code_actions_loading: false,
            code_actions_selected: 0,
            code_actions_error: None,
            rename_open: false,
            rename_input,
            rename_target: None,
            rename_running: false,
            rename_error: None,
            pending_confirm: None,
            status_bar,
            ui_zoom_pct,
            status_message: "Ready".to_string(),
            _subscriptions: subscriptions,
        };

        // Restore session open tabs if available; otherwise show the calm Okure Editorial Launchpad.
        let mut restored_any_tab = false;
        if let Some(sess) = restored_session {
            for path in sess.left_tabs {
                if path.is_file() {
                    shell.open_file(path, PaneTarget::Left, window, cx);
                    restored_any_tab = true;
                }
            }
            if !shell.left_tabs.is_empty() {
                shell.left_active = sess.left_active.min(shell.left_tabs.len() - 1);
            }
            for path in sess.right_tabs {
                if path.is_file() {
                    shell.open_file(path, PaneTarget::Right, window, cx);
                    restored_any_tab = true;
                }
            }
            if !shell.right_tabs.is_empty() {
                shell.right_active = sess.right_active.min(shell.right_tabs.len() - 1);
                shell.split_visible = sess.split_visible;
            } else {
                shell.split_visible = false;
            }
            if restored_any_tab {
                shell.status_message =
                    format!("Restored session: {}", shell.workspace_root.display());
            }
        }
        if !restored_any_tab {
            // Show the calm Okure Editorial Launchpad on a fresh window.
            shell.status_message = "Ready".to_string();
        }

        shell.start_file_watcher(window, cx);
        shell.refresh_git_status(window, cx);
        shell.discover_kernels(window, cx);
        shell.start_telemetry_loop(window, cx);
        shell.sync_status_bar_counts(cx);

        shell
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        let message = msg.into();
        let level = infer_log_level(&message);
        self.push_log_entry(level, "System", message);
    }

    fn push_log_entry(&mut self, level: LogLevel, source: &str, msg: impl Into<String>) {
        if self.logs.len() >= 300 {
            self.logs.pop_front();
        }
        self.logs.push_back(LogEntry {
            timestamp: current_hms_string(),
            level,
            source: source.to_string(),
            message: msg.into(),
        });
    }

    fn sync_status_bar_counts(&self, cx: &mut Context<Self>) {
        let err_cnt = self
            .logs
            .iter()
            .filter(|l| l.level == LogLevel::Error)
            .count();
        let warn_cnt = self
            .logs
            .iter()
            .filter(|l| l.level == LogLevel::Warn)
            .count();
        let problems = self.lsp_manager.all_diagnostics();
        let diag_errors = problems
            .iter()
            .filter(|p| p.severity == DiagnosticSeverity::ERROR)
            .count();
        let diag_warnings = problems
            .iter()
            .filter(|p| p.severity == DiagnosticSeverity::WARNING)
            .count();
        let status_msg = self.status_message.clone();
        let zoom_pct = self.ui_zoom_pct;
        self.status_bar.update(cx, |sb, cx| {
            sb.error_count = err_cnt;
            sb.warn_count = warn_cnt;
            sb.diag_errors = diag_errors;
            sb.diag_warnings = diag_warnings;
            sb.ui_zoom_pct = zoom_pct;
            sb.status_message = status_msg;
            cx.notify();
        });
    }

    fn build_session_state(&self) -> WorkspaceSessionState {
        WorkspaceSessionState {
            workspace_root: self.workspace_root.clone(),
            left_tabs: self
                .left_tabs
                .iter()
                .filter_map(|t| t.path.clone())
                .filter(|p| p.exists())
                .collect(),
            left_active: self.left_active,
            right_tabs: self
                .right_tabs
                .iter()
                .filter_map(|t| t.path.clone())
                .filter(|p| p.exists())
                .collect(),
            right_active: self.right_active,
            split_visible: self.split_visible,
            sidebar_visible: self.sidebar_visible,
            inspector_visible: self.inspector_visible,
            drawer_open: self.drawer_open,
            auto_save: self.auto_save,
            ui_zoom_pct: self.ui_zoom_pct,
        }
    }

    fn persist_session(&self) {
        let _ = save_session(&self.build_session_state());
    }

    fn start_file_watcher(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self._file_watcher = None;
        match WorkspaceFileWatcher::watch(self.workspace_root.clone()) {
            Ok((watcher, rx)) => {
                self._file_watcher = Some(watcher);
                cx.spawn_in(window, async move |entity, cx| {
                    while let Ok(changed_paths) = rx.recv().await {
                        if changed_paths.is_empty() {
                            continue;
                        }
                        let updated = entity.update_in(cx, |shell, window, cx| {
                            shell.rescan_workspace_tree();
                            shell.reload_clean_editors_for_paths(&changed_paths, window, cx);
                            shell.refresh_git_status(window, cx);
                            cx.notify();
                        });
                        if updated.is_err() {
                            break;
                        }
                    }
                })
                .detach();
            }
            Err(err) => {
                self.push_log_entry(LogLevel::Warn, "Watcher", err);
            }
        }
    }

    fn reload_clean_editors_for_paths(
        &self,
        paths: &[PathBuf],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let all_editors: Vec<Entity<EditorView>> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Editor(ed) => {
                    let matches = ed.read(cx).file_path().is_some_and(|ep| {
                        paths.is_empty() || paths.iter().any(|cp| paths_equal(ep, cp))
                    });
                    if matches { Some(ed.clone()) } else { None }
                }
                _ => None,
            })
            .collect();
        for ed in all_editors {
            ed.update(cx, |view, cx| view.reload_if_clean(window, cx));
        }
    }

    fn reload_all_clean_editors(&self, window: &mut Window, cx: &mut Context<Self>) {
        let all_editors: Vec<Entity<EditorView>> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Editor(ed) => Some(ed.clone()),
                _ => None,
            })
            .collect();
        for ed in all_editors {
            ed.update(cx, |view, cx| view.reload_if_clean(window, cx));
        }
    }

    fn toggle_auto_save(&mut self, cx: &mut Context<Self>) {
        self.auto_save = !self.auto_save;
        let enabled = self.auto_save;
        let all_editors: Vec<Entity<EditorView>> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Editor(ed) => Some(ed.clone()),
                _ => None,
            })
            .collect();
        for ed in all_editors {
            ed.update(cx, |view, _| view.set_auto_save(enabled));
        }
        self.status_message = format!("Auto Save: {}", if enabled { "On" } else { "Off" });
        self.push_log_entry(LogLevel::Info, "Editor", self.status_message.clone());
        self.sync_status_bar_counts(cx);
        self.persist_session();
        cx.notify();
    }

    fn toggle_focus_mode(&mut self, cx: &mut Context<Self>) {
        self.focus_mode = !self.focus_mode;
        if self.focus_mode {
            self.sidebar_visible = false;
            self.inspector_visible = false;
            self.drawer_open = false;
        } else {
            self.sidebar_visible = true;
            self.inspector_visible = true;
        }
        cx.notify();
    }

    fn open_file_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Open File in Okure (.csv, .parquet, .ipynb, .ochre, .dit)".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(mut paths))) = receiver.await else {
                return;
            };
            let Some(chosen) = paths.pop() else {
                return;
            };
            let _ = this.update_in(cx, |shell, window, cx| {
                shell.open_file(chosen, PaneTarget::Left, window, cx);
            });
        })
        .detach();
    }

    fn open_folder_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let receiver = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Open Directory in Okure".into()),
        });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(Some(mut paths))) = receiver.await else {
                return;
            };
            let Some(chosen) = paths.pop() else {
                return;
            };
            let _ = this.update_in(cx, |shell, window, cx| {
                shell.switch_workspace(chosen, window, cx);
            });
        })
        .detach();
    }

    fn switch_workspace(&mut self, new_root: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if !new_root.exists() || !new_root.is_dir() {
            self.status_message = format!("Not a directory: {}", new_root.display());
            cx.notify();
            return;
        }
        self.workspace_root = new_root.clone();
        self.expanded_dirs.clear();
        self.selected_file = None;
        self.explorer_prompt = None;
        self.git_selected_diff = None;
        self.git_snapshot = GitRepoSnapshot::default();
        self.search_results.clear();
        self.search_running = false;
        self.search_error = None;
        if let Some(tab) = self.terminal_tabs.get_mut(self.active_terminal_tab) {
            tab.cwd = new_root.clone();
        }
        self.lsp_manager.set_workspace_root(new_root.clone());
        if let Some(ref st) = self.store
            && let Ok(list) = st.record_workspace(&new_root)
        {
            self.recent_workspaces = list;
        }
        self.git_map.clear();
        let canvas_tabs: Vec<Entity<CanvasTabView>> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Canvas(cv) => Some(cv.clone()),
                _ => None,
            })
            .collect();
        for cv in canvas_tabs {
            cv.update(cx, |v, _| v.set_workspace_root(new_root.clone()));
        }
        self.rescan_workspace_tree();
        self.refresh_welcome_tabs(cx);
        self.status_message = format!("Workspace: {}", self.workspace_root.display());
        self.push_log(format!(
            "Switched workspace to {}",
            self.workspace_root.display()
        ));
        self.start_file_watcher(window, cx);
        self.refresh_git_status(window, cx);
        self.discover_kernels(window, cx);
        self.persist_session();
        cx.notify();
    }

    fn rebuild_visible_file_indices(&mut self) {
        self.visible_file_indices = visible_workspace_node_indices(
            &self.workspace_scan.nodes,
            &self.workspace_root,
            &self.expanded_dirs,
        );
    }

    fn rescan_workspace_tree(&mut self) {
        self.workspace_scan = scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
        self.rebuild_visible_file_indices();
    }

    fn refresh_workspace_and_git(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.rescan_workspace_tree();
        self.refresh_git_status(window, cx);
        self.discover_kernels(window, cx);
        cx.notify();
    }

    fn refresh_git_status(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Ok(rx) = refresh_git_status_channel(self.workspace_root.clone()) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(map) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        shell.git_map = map;
                        shell.rescan_workspace_tree();
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        if let Ok(rx) = git_status_snapshot_channel(self.workspace_root.clone()) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(snapshot) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        if !snapshot.is_repo {
                            shell.git_selected_diff = None;
                        }
                        shell.git_snapshot = snapshot;
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn default_explorer_parent(&self) -> PathBuf {
        self.selected_file
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|p| p.starts_with(&self.workspace_root))
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.workspace_root.clone())
    }

    fn begin_explorer_prompt(
        &mut self,
        prompt: ExplorerPrompt,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.active_sidebar = SidebarSection::Files;
        self.sidebar_visible = true;
        let initial_value = match &prompt {
            ExplorerPrompt::NewFile(parent) | ExplorerPrompt::NewFolder(parent) => {
                if parent != &self.workspace_root {
                    self.expanded_dirs.insert(parent.clone());
                }
                String::new()
            }
            ExplorerPrompt::Rename(path) => path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            ExplorerPrompt::Move(path) => path
                .parent()
                .and_then(|p| p.strip_prefix(&self.workspace_root).ok())
                .map(|p| {
                    let s = p.to_string_lossy().replace('\\', "/");
                    if s.is_empty() { ".".to_string() } else { s }
                })
                .unwrap_or_else(|| ".".to_string()),
        };
        self.explorer_prompt = Some(prompt);
        self.explorer_prompt_input
            .update(cx, |state, cx| state.set_value(initial_value, window, cx));
        let focus = self.explorer_prompt_input.read(cx).focus_handle(cx).clone();
        focus.focus(window, cx);
        cx.notify();
    }

    fn confirm_explorer_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(prompt) = self.explorer_prompt.clone() else {
            return;
        };
        let raw_name = self.explorer_prompt_input.read(cx).value().to_string();
        let name = raw_name.trim().to_string();
        if name.is_empty() {
            self.explorer_prompt = None;
            cx.notify();
            return;
        }

        match prompt {
            ExplorerPrompt::NewFile(parent) => {
                match create_file(&parent, &name, &self.workspace_root) {
                    Ok(created) => {
                        self.explorer_prompt = None;
                        if parent != self.workspace_root {
                            self.expanded_dirs.insert(parent);
                        }
                        self.selected_file = Some(created.clone());
                        self.rescan_workspace_tree();
                        self.status_message = format!("Created file {name}");
                        self.push_log_entry(
                            LogLevel::Info,
                            "Files",
                            format!("Created file {}", created.display()),
                        );
                        self.sync_status_bar_counts(cx);
                        self.open_file(created, PaneTarget::Left, window, cx);
                        self.refresh_git_status(window, cx);
                    }
                    Err(err) => {
                        self.status_message = err.clone();
                        self.push_log_entry(LogLevel::Error, "Files", err);
                        self.sync_status_bar_counts(cx);
                    }
                }
            }
            ExplorerPrompt::NewFolder(parent) => {
                match create_folder(&parent, &name, &self.workspace_root) {
                    Ok(created) => {
                        self.explorer_prompt = None;
                        if parent != self.workspace_root {
                            self.expanded_dirs.insert(parent);
                        }
                        self.expanded_dirs.insert(created.clone());
                        self.rescan_workspace_tree();
                        self.status_message = format!("Created folder {name}");
                        self.push_log_entry(
                            LogLevel::Info,
                            "Files",
                            format!("Created folder {}", created.display()),
                        );
                        self.sync_status_bar_counts(cx);
                        self.refresh_git_status(window, cx);
                    }
                    Err(err) => {
                        self.status_message = err.clone();
                        self.push_log_entry(LogLevel::Error, "Files", err);
                        self.sync_status_bar_counts(cx);
                    }
                }
            }
            ExplorerPrompt::Rename(old_path) => {
                match rename_entry(&old_path, &name, &self.workspace_root) {
                    Ok(new_path) => {
                        self.explorer_prompt = None;
                        if self
                            .selected_file
                            .as_ref()
                            .is_some_and(|p| paths_equal(p, &old_path))
                        {
                            self.selected_file = Some(new_path.clone());
                        }
                        let new_title = new_path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| name.clone());
                        for tab in self.left_tabs.iter_mut().chain(self.right_tabs.iter_mut()) {
                            if tab.path.as_ref().is_some_and(|p| paths_equal(p, &old_path)) {
                                tab.path = Some(new_path.clone());
                                tab.title = new_title.clone().into();
                            }
                        }
                        self.rescan_workspace_tree();
                        self.status_message = format!("Renamed to {name}");
                        self.push_log_entry(
                            LogLevel::Info,
                            "Files",
                            format!("Renamed {} -> {}", old_path.display(), new_path.display()),
                        );
                        self.sync_status_bar_counts(cx);
                        self.refresh_git_status(window, cx);
                    }
                    Err(err) => {
                        self.status_message = err.clone();
                        self.push_log_entry(LogLevel::Error, "Files", err);
                        self.sync_status_bar_counts(cx);
                    }
                }
            }
            ExplorerPrompt::Move(src_path) => {
                let dest_dir = if name == "." || name == "/" {
                    self.workspace_root.clone()
                } else {
                    let candidate = PathBuf::from(&name);
                    if candidate.is_absolute() {
                        candidate
                    } else {
                        self.workspace_root.join(candidate)
                    }
                };
                match move_entry(&src_path, &dest_dir, &self.workspace_root) {
                    Ok(new_path) => {
                        self.explorer_prompt = None;
                        self.expanded_dirs.insert(dest_dir);
                        if self
                            .selected_file
                            .as_ref()
                            .is_some_and(|p| paths_equal(p, &src_path) || p.starts_with(&src_path))
                        {
                            let updated = self
                                .selected_file
                                .as_ref()
                                .and_then(|p| p.strip_prefix(&src_path).ok())
                                .map(|rel| new_path.join(rel))
                                .unwrap_or_else(|| new_path.clone());
                            self.selected_file = Some(updated);
                        }
                        for tab in self.left_tabs.iter_mut().chain(self.right_tabs.iter_mut()) {
                            if let Some(ref tp) = tab.path {
                                if paths_equal(tp, &src_path) {
                                    tab.path = Some(new_path.clone());
                                    if let Some(fname) = new_path.file_name() {
                                        tab.title = fname.to_string_lossy().into_owned().into();
                                    }
                                } else if let Ok(rel) = tp.strip_prefix(&src_path) {
                                    tab.path = Some(new_path.join(rel));
                                }
                            }
                        }
                        self.rescan_workspace_tree();
                        self.status_message = format!(
                            "Moved to {}",
                            shorten_path_for_display(&new_path, &self.workspace_root)
                        );
                        self.push_log_entry(LogLevel::Info, "Files", self.status_message.clone());
                        self.sync_status_bar_counts(cx);
                        self.refresh_git_status(window, cx);
                        self.persist_session();
                    }
                    Err(err) => {
                        self.status_message = err.clone();
                        self.push_log_entry(LogLevel::Error, "Files", err);
                        self.sync_status_bar_counts(cx);
                    }
                }
            }
        }
        cx.notify();
    }

    fn delete_workspace_entry(
        &mut self,
        path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match delete_entry(&path, &self.workspace_root) {
            Ok(()) => {
                if self
                    .selected_file
                    .as_ref()
                    .is_some_and(|p| paths_equal(p, &path) || p.starts_with(&path))
                {
                    self.selected_file = None;
                }
                self.expanded_dirs.remove(&path);
                let label = path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string());
                self.rescan_workspace_tree();
                self.status_message = format!("Deleted {label}");
                self.push_log_entry(
                    LogLevel::Info,
                    "Files",
                    format!("Deleted {}", path.display()),
                );
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Files", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn duplicate_workspace_file(
        &mut self,
        path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match duplicate_file(&path, &self.workspace_root) {
            Ok(dup_path) => {
                let label = dup_path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| dup_path.display().to_string());
                self.selected_file = Some(dup_path.clone());
                self.rescan_workspace_tree();
                self.status_message = format!("Duplicated as {label}");
                self.push_log_entry(
                    LogLevel::Info,
                    "Files",
                    format!("Duplicated {} -> {}", path.display(), dup_path.display()),
                );
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Files", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn current_search_options(&self, cx: &gpui_kit::App) -> SearchOptions {
        SearchOptions {
            case_sensitive: self.search_case_sensitive,
            max_results: 300,
            use_regex: self.search_use_regex,
            whole_word: self.search_whole_word,
            include_glob: self
                .search_include_input
                .read(cx)
                .value()
                .trim()
                .to_string(),
            exclude_glob: self
                .search_exclude_input
                .read(cx)
                .value()
                .trim()
                .to_string(),
        }
    }

    fn schedule_workspace_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let query = self.search_input.read(cx).value().to_string();
        if query.trim().is_empty() {
            self.search_generation = self.search_generation.wrapping_add(1);
            self.search_results.clear();
            self.search_executed_query.clear();
            self.search_running = false;
            self.search_error = None;
            cx.notify();
            return;
        }
        self.search_generation = self.search_generation.wrapping_add(1);
        let generation = self.search_generation;
        self.search_running = true;
        cx.spawn_in(window, async move |entity, cx| {
            cx.background_executor()
                .timer(std::time::Duration::from_millis(180))
                .await;
            let _ = entity.update_in(cx, |shell, window, cx| {
                if shell.search_generation == generation {
                    shell.run_workspace_search(window, cx);
                }
            });
        })
        .detach();
        cx.notify();
    }

    fn run_workspace_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let query = self.search_input.read(cx).value().to_string();
        let trimmed = query.trim();
        if trimmed.is_empty() {
            self.search_generation = self.search_generation.wrapping_add(1);
            self.search_results.clear();
            self.search_executed_query.clear();
            self.search_running = false;
            self.search_error = None;
            cx.notify();
            return;
        }
        let opts = self.current_search_options(cx);
        if let Err(err) = validate_search_query(trimmed, &opts) {
            self.search_running = false;
            self.search_error = Some(err);
            cx.notify();
            return;
        }
        self.search_error = None;
        self.search_generation = self.search_generation.wrapping_add(1);
        let generation = self.search_generation;
        let query_owned = trimmed.to_string();
        self.search_running = true;
        match search_workspace_channel(self.workspace_root.clone(), query_owned.clone(), opts) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    if let Ok(results) = rx.recv().await {
                        let _ = entity.update(cx, |shell, cx| {
                            if shell.search_generation != generation {
                                return;
                            }
                            shell.search_results = results;
                            shell.search_executed_query = query_owned;
                            shell.search_running = false;
                            cx.notify();
                        });
                    } else {
                        let _ = entity.update(cx, |shell, cx| {
                            if shell.search_generation == generation {
                                shell.search_running = false;
                                cx.notify();
                            }
                        });
                    }
                })
                .detach();
            }
            Err(err) => {
                self.search_running = false;
                let msg = format!("Search failed: {err}");
                self.search_error = Some(msg.clone());
                self.status_message = msg.clone();
                self.push_log_entry(LogLevel::Error, "Search", msg);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn run_workspace_replace(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let query = self.search_input.read(cx).value().trim().to_string();
        if query.is_empty() {
            self.search_error = Some("Enter a search query before replacing.".to_string());
            cx.notify();
            return;
        }
        let replacement = self.search_replace_input.read(cx).value().to_string();
        let opts = self.current_search_options(cx);
        if let Err(err) = validate_search_query(&query, &opts) {
            self.search_error = Some(err);
            cx.notify();
            return;
        }
        self.search_error = None;
        self.search_replace_running = true;
        match replace_in_workspace_channel(self.workspace_root.clone(), query, replacement, opts) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update_in(cx, |shell, window, cx| {
                        shell.search_replace_running = false;
                        match received {
                            Ok(Ok(summary)) => {
                                let msg = format!(
                                    "Replaced {} occurrence(s) in {} file(s)",
                                    summary.replacements, summary.files_modified
                                );
                                shell.status_message = msg.clone();
                                shell.push_log_entry(LogLevel::Info, "Search", msg);
                                shell.rescan_workspace_tree();
                                shell.reload_all_clean_editors(window, cx);
                                shell.refresh_git_status(window, cx);
                                shell.run_workspace_search(window, cx);
                            }
                            Ok(Err(err)) => {
                                shell.search_error = Some(err.clone());
                                shell.status_message = err.clone();
                                shell.push_log_entry(LogLevel::Error, "Search", err);
                            }
                            Err(_) => {
                                shell.status_message = "Replace task cancelled.".to_string();
                            }
                        }
                        shell.sync_status_bar_counts(cx);
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.search_replace_running = false;
                let msg = format!("Replace failed: {err}");
                self.search_error = Some(msg.clone());
                self.status_message = msg.clone();
                self.push_log_entry(LogLevel::Error, "Search", msg);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn select_git_diff(&mut self, relative_path: String, staged: bool, cx: &mut Context<Self>) {
        let diff = git_diff_file(&self.workspace_root, &relative_path, staged);
        self.git_selected_diff = Some((relative_path, staged, diff));
        cx.notify();
    }

    fn stage_git_file(
        &mut self,
        relative_path: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match git_stage_file(&self.workspace_root, &relative_path) {
            Ok(()) => {
                self.status_message = format!("Staged {relative_path}");
                self.push_log_entry(LogLevel::Info, "Git", self.status_message.clone());
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn unstage_git_file(
        &mut self,
        relative_path: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match git_unstage_file(&self.workspace_root, &relative_path) {
            Ok(()) => {
                self.status_message = format!("Unstaged {relative_path}");
                self.push_log_entry(LogLevel::Info, "Git", self.status_message.clone());
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn discard_git_file(
        &mut self,
        relative_path: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match git_discard_file(&self.workspace_root, &relative_path) {
            Ok(()) => {
                if self
                    .git_selected_diff
                    .as_ref()
                    .is_some_and(|(p, staged, _)| p == &relative_path && !*staged)
                {
                    self.git_selected_diff = None;
                }
                self.status_message = format!("Discarded changes in {relative_path}");
                self.push_log_entry(LogLevel::Info, "Git", self.status_message.clone());
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn commit_git_changes(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let message = self.git_commit_input.read(cx).value().trim().to_string();
        if message.is_empty() {
            self.status_message = "Enter a commit message first".to_string();
            cx.notify();
            return;
        }
        match git_commit(&self.workspace_root, &message) {
            Ok(summary) => {
                self.git_commit_input
                    .update(cx, |state, cx| state.set_value("", window, cx));
                self.git_selected_diff = None;
                let headline = summary.lines().next().unwrap_or("Commit created");
                self.status_message = headline.to_string();
                self.push_log_entry(LogLevel::Info, "Git", summary);
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn checkout_git_branch(
        &mut self,
        branch_name: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match git_checkout_branch(&self.workspace_root, &branch_name) {
            Ok(msg) => {
                self.git_branches_open = false;
                self.git_selected_diff = None;
                self.status_message = msg.clone();
                self.push_log_entry(LogLevel::Info, "Git", msg);
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.reload_all_clean_editors(window, cx);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn create_git_branch(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let name = self
            .git_new_branch_input
            .read(cx)
            .value()
            .trim()
            .to_string();
        if name.is_empty() {
            self.git_new_branch_open = false;
            cx.notify();
            return;
        }
        match git_create_branch(&self.workspace_root, &name) {
            Ok(msg) => {
                self.git_new_branch_input
                    .update(cx, |s, cx| s.set_value("", window, cx));
                self.git_new_branch_open = false;
                self.status_message = msg.clone();
                self.push_log_entry(LogLevel::Info, "Git", msg);
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn stash_git_push(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match git_stash_push(&self.workspace_root, None) {
            Ok(msg) => {
                self.git_selected_diff = None;
                self.status_message = if msg.is_empty() {
                    "Stashed working changes".to_string()
                } else {
                    msg.clone()
                };
                self.push_log_entry(LogLevel::Info, "Git", self.status_message.clone());
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.reload_all_clean_editors(window, cx);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn stash_git_pop(&mut self, index: usize, window: &mut Window, cx: &mut Context<Self>) {
        match git_stash_pop(&self.workspace_root, index) {
            Ok(msg) => {
                self.status_message = if msg.is_empty() {
                    format!("Popped stash@{{{index}}}")
                } else {
                    msg.clone()
                };
                self.push_log_entry(LogLevel::Info, "Git", self.status_message.clone());
                self.git_snapshot = git_status_snapshot(&self.workspace_root);
                self.reload_all_clean_editors(window, cx);
                self.sync_status_bar_counts(cx);
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Git", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn run_git_remote_op(&mut self, op: GitRemoteOp, window: &mut Window, cx: &mut Context<Self>) {
        if self.git_remote_running {
            return;
        }
        let op_label = match op {
            GitRemoteOp::Push => "Push",
            GitRemoteOp::Pull => "Pull",
            GitRemoteOp::Fetch => "Fetch",
        };
        self.git_remote_running = true;
        self.status_message = format!("Git {op_label}...");
        match git_remote_op_channel(self.workspace_root.clone(), op) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update_in(cx, |shell, window, cx| {
                        shell.git_remote_running = false;
                        match received {
                            Ok(Ok(out)) => {
                                let msg = if out.is_empty() {
                                    format!("Git {op_label} completed")
                                } else {
                                    out.lines().next().unwrap_or("Done").to_string()
                                };
                                shell.status_message = msg.clone();
                                shell.push_log_entry(LogLevel::Info, "Git", msg);
                                shell.reload_all_clean_editors(window, cx);
                                shell.refresh_git_status(window, cx);
                            }
                            Ok(Err(err)) => {
                                shell.status_message = err.clone();
                                shell.push_log_entry(LogLevel::Error, "Git", err);
                            }
                            Err(_) => {
                                shell.status_message = format!("Git {op_label} cancelled");
                            }
                        }
                        shell.sync_status_bar_counts(cx);
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.git_remote_running = false;
                let msg = format!("Git {op_label} failed: {err}");
                self.status_message = msg.clone();
                self.push_log_entry(LogLevel::Error, "Git", msg);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn discover_kernels(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Ok(rx) = discover_local_kernels_channel(Some(self.workspace_root.clone())) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(report) => {
                                shell.workspace_python_envs = report.workspace_envs;

                                // Preserve active sessions already started and avoid duplicating
                                // entries when a running session matches a newly discovered spec.
                                let mut active_sessions: Vec<KernelEntry> = shell
                                    .kernels
                                    .iter()
                                    .filter(|k| k.session.is_some())
                                    .cloned()
                                    .collect();
                                let mut next = Vec::new();
                                for spec in report.specs {
                                    let endpoint_label =
                                        format_kernel_endpoint_label(&spec, &shell.workspace_root);
                                    let matched_idx = active_sessions.iter().position(|existing| {
                                        existing.id == spec.id
                                            || (existing.display_name == spec.display_name
                                                && existing.endpoint_label.as_deref()
                                                    == Some(endpoint_label.as_str()))
                                            || existing
                                                .spec
                                                .as_ref()
                                                .is_some_and(|s| s.argv == spec.argv)
                                    });
                                    if let Some(pos) = matched_idx {
                                        let mut existing = active_sessions.remove(pos);
                                        existing.spec = Some(spec);
                                        existing.endpoint_label = Some(endpoint_label);
                                        next.push(existing);
                                    } else {
                                        next.push(KernelEntry {
                                            id: spec.id.clone(),
                                            display_name: spec.display_name.clone(),
                                            language: spec.language,
                                            spec: Some(spec),
                                            session: None,
                                            status: KernelStatus::Idle,
                                            endpoint_label: Some(endpoint_label),
                                        });
                                    }
                                }
                                for entry in active_sessions {
                                    if !next.iter().any(|k| k.id == entry.id) {
                                        next.push(entry);
                                    }
                                }
                                let count = next.len();
                                shell.kernels = next;
                                shell.sync_kernels_to_notebooks(cx);
                                shell.push_log_entry(
                                    LogLevel::Info,
                                    "Kernels",
                                    format!(
                                        "Discovered {count} local Jupyter kernels for {}",
                                        shorten_home_path(&shell.workspace_root)
                                    ),
                                );
                                let missing_env_warnings: Vec<String> = shell
                                    .workspace_python_envs
                                    .iter()
                                    .filter(|env| !env.has_ipykernel)
                                    .map(|env| {
                                        format!(
                                            "Found local Python env ({}) without ipykernel: {}",
                                            env.kind,
                                            shorten_path_for_display(
                                                &env.env_dir,
                                                &shell.workspace_root
                                            )
                                        )
                                    })
                                    .collect();
                                for warning in missing_env_warnings {
                                    shell.push_log_entry(LogLevel::Warn, "Kernels", warning);
                                }
                                shell.sync_status_bar_counts(cx);
                            }
                            Err(err) => {
                                shell.push_log_entry(
                                    LogLevel::Error,
                                    "Kernels",
                                    format!("Kernel discovery error: {err}"),
                                );
                                shell.sync_status_bar_counts(cx);
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn install_ipykernel_for_env(
        &mut self,
        env: LocalPythonEnv,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.installing_ipykernel_env.is_some() {
            return;
        }
        let env_dir = env.env_dir.clone();
        let rel_label = shorten_path_for_display(&env_dir, &self.workspace_root);
        self.installing_ipykernel_env = Some(env_dir.clone());
        self.status_message = format!("Installing ipykernel in {rel_label}...");
        self.push_log_entry(
            LogLevel::Info,
            "Kernels",
            format!("Installing ipykernel in {rel_label} ({})...", env.kind),
        );
        self.sync_status_bar_counts(cx);

        if let Ok(rx) =
            install_ipykernel_channel(env.python_exe, env.kind, self.workspace_root.clone())
        {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let should_rediscover = res.is_ok();
                    let _ = entity.update(cx, |shell, cx| {
                        shell.installing_ipykernel_env = None;
                        match res {
                            Ok(msg) => {
                                shell.status_message =
                                    format!("ipykernel installed in {rel_label}");
                                shell.push_log_entry(LogLevel::Info, "Kernels", msg);
                            }
                            Err(err) => {
                                shell.status_message =
                                    format!("ipykernel install failed in {rel_label}");
                                shell.push_log_entry(
                                    LogLevel::Error,
                                    "Kernels",
                                    format!("Failed to install ipykernel in {rel_label}: {err}"),
                                );
                            }
                        }
                        shell.sync_status_bar_counts(cx);
                        cx.notify();
                    });
                    if should_rediscover {
                        let _ = entity.update_in(cx, |shell, window, cx| {
                            shell.discover_kernels(window, cx);
                        });
                    }
                }
            })
            .detach();
        } else {
            self.installing_ipykernel_env = None;
        }
        cx.notify();
    }

    fn sync_kernels_to_notebooks(&self, cx: &mut gpui_kit::App) {
        let kernels = self.kernels.clone();
        for tab in self.left_tabs.iter().chain(self.right_tabs.iter()) {
            if let TabKind::Notebook(nb) = &tab.kind {
                nb.update(cx, |view, cx| {
                    view.set_available_kernels(kernels.clone(), cx)
                });
            }
        }
    }

    fn start_kernel_at(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(entry) = self.kernels.get(idx).cloned() else {
            return;
        };
        let Some(spec) = entry.spec.clone() else {
            return;
        };
        let workdir = self.workspace_root.clone();
        self.status_message = format!("Starting kernel {}...", entry.display_name);
        if let Ok(rx) = start_local_kernel_channel(spec, workdir) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(session) => {
                                if let Some(k) = shell.kernels.get_mut(idx) {
                                    k.session = Some(session);
                                    k.status = KernelStatus::Idle;
                                    shell.status_message =
                                        format!("Kernel {} started", k.display_name);
                                    shell.push_log(shell.status_message.clone());
                                }
                                shell.sync_kernels_to_notebooks(cx);
                            }
                            Err(err) => {
                                shell.status_message = format!("Kernel start failed: {err}");
                                shell.push_log(shell.status_message.clone());
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn start_telemetry_loop(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Ok(rx) = spawn_telemetry_channel(1000) {
            cx.spawn_in(window, async move |entity, cx| {
                while let Ok(snap) = rx.recv().await {
                    let updated = entity.update(cx, |shell, cx| {
                        let active_k = shell.kernels.iter().filter(|k| k.session.is_some()).count();
                        let total_k = shell.kernels.len();
                        let status_msg = shell.status_message.clone();
                        let err_cnt = shell
                            .logs
                            .iter()
                            .filter(|l| l.level == LogLevel::Error)
                            .count();
                        let warn_cnt = shell
                            .logs
                            .iter()
                            .filter(|l| l.level == LogLevel::Warn)
                            .count();
                        let snap_for_bar = snap.clone();

                        shell.status_bar.update(cx, |sb, cx| {
                            sb.telemetry = Some(snap_for_bar);
                            sb.active_kernels = active_k;
                            sb.total_kernels = total_k;
                            sb.error_count = err_cnt;
                            sb.warn_count = warn_cnt;
                            sb.status_message = status_msg;
                            cx.notify();
                        });

                        if shell.telemetry_cpu_history.len() >= 40 {
                            shell.telemetry_cpu_history.pop_front();
                        }
                        shell.telemetry_cpu_history.push_back(snap.cpu_usage_pct);
                        shell.telemetry = Some(snap);

                        // Only re-render the shell if the Telemetry drawer tab is actively visible.
                        if shell.drawer_open && shell.drawer_tab == BottomDrawerTab::Telemetry {
                            cx.notify();
                        }
                    });
                    if updated.is_err() {
                        break;
                    }
                }
            })
            .detach();
        }
    }

    fn open_file(
        &mut self,
        path: PathBuf,
        target: PaneTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Focus existing tab if already open
        if let Some(ix) = self
            .left_tabs
            .iter()
            .position(|t| t.path.as_ref() == Some(&path))
        {
            self.left_active = ix;
            self.focused_pane = PaneTarget::Left;
            cx.notify();
            return;
        }
        if let Some(ix) = self
            .right_tabs
            .iter()
            .position(|t| t.path.as_ref() == Some(&path))
        {
            self.right_active = ix;
            self.split_visible = true;
            self.focused_pane = PaneTarget::Right;
            cx.notify();
            return;
        }

        let title = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());

        match route_file_extension(&path) {
            FileTabRoute::Notebook => match fs::read_to_string(&path) {
                Ok(raw) => match NotebookDoc::from_ipynb_str(&raw) {
                    Ok(doc) => {
                        self.open_notebook_doc(doc, Some(path), false, title, target, window, cx);
                    }
                    Err(err) => {
                        self.status_message = format!("Failed to parse .ipynb: {err}");
                        self.push_log(self.status_message.clone());
                    }
                },
                Err(err) => {
                    self.status_message = format!("Failed to read file: {err}");
                }
            },
            FileTabRoute::Canvas => match fs::read_to_string(&path) {
                Ok(raw) => match CanvasGraph::from_ochre_json(&raw) {
                    Ok(graph) => {
                        self.open_new_canvas(graph, Some(path), target, window, cx);
                    }
                    Err(err) => {
                        self.status_message = format!("Failed to parse .ochre: {err}");
                        self.push_log(self.status_message.clone());
                    }
                },
                Err(err) => {
                    self.status_message = format!("Failed to read file: {err}");
                }
            },
            FileTabRoute::DataFrame => {
                let view = cx.new(|cx| DataFrameView::new(path.clone(), window, cx));
                let sub = cx.subscribe_in(&view, window, |this, _, event, _w, cx| {
                    let DataFrameViewEvent::StatusMessage(msg) = event;
                    this.status_message = msg.clone();
                    this.push_log(msg.clone());
                    cx.notify();
                });
                self._subscriptions.push(sub);
                if self.active_sidebar == SidebarSection::Nodes {
                    self.active_sidebar = SidebarSection::Files;
                }
                self.insert_tab(
                    target,
                    TabItem::new(title, Some(path), TabKind::DataFrame(view)),
                    cx,
                );
            }
            FileTabRoute::ModelHub => {
                let view = cx.new(|cx| ModelHubView::new(path.clone(), window, cx));
                let sub = cx.subscribe_in(&view, window, |this, _, event, _w, cx| {
                    let ModelHubViewEvent::StatusMessage(msg) = event;
                    this.status_message = msg.clone();
                    this.push_log(msg.clone());
                    cx.notify();
                });
                self._subscriptions.push(sub);
                self.insert_tab(
                    target,
                    TabItem::new(title, Some(path), TabKind::ModelHub(view)),
                    cx,
                );
            }
            FileTabRoute::Editor => match fs::read_to_string(&path) {
                Ok(content) => {
                    let lsp = self.lsp_manager.clone();
                    let auto_save = self.auto_save;
                    let view = cx.new(|cx| {
                        let mut ed = EditorView::new(Some(path.clone()), content, window, cx);
                        ed.set_auto_save(auto_save);
                        ed.attach_lsp(lsp, window, cx);
                        ed
                    });
                    let tab_title = title.clone();
                    let sub =
                        cx.subscribe_in(&view, window, move |this, emitter, event, window, cx| {
                            match event {
                                EditorViewEvent::DirtyChanged(dirty) => {
                                    this.set_entity_dirty(emitter.entity_id(), *dirty);
                                }
                                EditorViewEvent::Saved(p) => {
                                    this.status_message = format!("Saved {}", p.display());
                                    this.refresh_git_status(window, cx);
                                }
                                EditorViewEvent::OpenAsNotebookRequested {
                                    path,
                                    content,
                                    language,
                                } => {
                                    let doc = NotebookDoc::from_percent_script(content, *language);
                                    let nb_title = format!("{tab_title} (# %%)");
                                    this.open_notebook_doc(
                                        doc,
                                        path.clone(),
                                        true,
                                        nb_title,
                                        PaneTarget::Right,
                                        window,
                                        cx,
                                    );
                                }
                                EditorViewEvent::RunFileRequested(p) => {
                                    this.run_script_file(p.clone(), window, cx);
                                }
                                EditorViewEvent::DebugFileRequested(p) => {
                                    this.start_debug_file(p.clone(), window, cx);
                                }
                                EditorViewEvent::OpenLocationRequested { path, line, col } => {
                                    this.open_file_at_location(
                                        path.clone(),
                                        *line,
                                        *col,
                                        window,
                                        cx,
                                    );
                                }
                                EditorViewEvent::DiagnosticsUpdated { path, problems } => {
                                    let errs = problems
                                        .iter()
                                        .filter(|p| p.severity == DiagnosticSeverity::ERROR)
                                        .count();
                                    let warns = problems
                                        .iter()
                                        .filter(|p| p.severity == DiagnosticSeverity::WARNING)
                                        .count();
                                    if errs > 0 || warns > 0 {
                                        this.status_message = format!(
                                            "{}: {errs} error(s), {warns} warning(s)",
                                            shorten_path_for_display(path, &this.workspace_root)
                                        );
                                    }
                                    this.sync_status_bar_counts(cx);
                                }
                                EditorViewEvent::BreakpointToggled {
                                    path,
                                    line,
                                    enabled,
                                } => {
                                    this.sync_breakpoint_change(path.clone(), *line, *enabled);
                                }
                                EditorViewEvent::StatusMessage(msg) => {
                                    this.status_message = msg.clone();
                                }
                            }
                            cx.notify();
                        });
                    self._subscriptions.push(sub);
                    if self.active_sidebar == SidebarSection::Nodes {
                        self.active_sidebar = SidebarSection::Files;
                    }
                    self.insert_tab(
                        target,
                        TabItem::new(title, Some(path), TabKind::Editor(view)),
                        cx,
                    );
                }
                Err(err) => {
                    self.status_message = format!("Failed to read file: {err}");
                }
            },
        }
        cx.notify();
    }

    fn open_file_at_location(
        &mut self,
        path: PathBuf,
        line: usize,
        col: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(ix) = self
            .left_tabs
            .iter()
            .position(|t| t.path.as_ref().is_some_and(|p| paths_equal(p, &path)))
        {
            self.left_active = ix;
            self.focused_pane = PaneTarget::Left;
            if let TabKind::Editor(ed) = self.left_tabs[ix].kind.clone() {
                ed.update(cx, |view, cx| view.jump_to_line_col(line, col, window, cx));
            }
            cx.notify();
            return;
        }
        if let Some(ix) = self
            .right_tabs
            .iter()
            .position(|t| t.path.as_ref().is_some_and(|p| paths_equal(p, &path)))
        {
            self.right_active = ix;
            self.split_visible = true;
            self.focused_pane = PaneTarget::Right;
            if let TabKind::Editor(ed) = self.right_tabs[ix].kind.clone() {
                ed.update(cx, |view, cx| view.jump_to_line_col(line, col, window, cx));
            }
            cx.notify();
            return;
        }

        self.selected_file = Some(path.clone());
        self.open_file(path.clone(), PaneTarget::Left, window, cx);
        if let Some(tab) = self.left_tabs.get(self.left_active)
            && tab.path.as_ref().is_some_and(|p| paths_equal(p, &path))
            && let TabKind::Editor(ed) = tab.kind.clone()
        {
            ed.update(cx, |view, cx| view.jump_to_line_col(line, col, window, cx));
        }
        cx.notify();
    }

    #[allow(clippy::too_many_arguments)]
    fn open_notebook_doc(
        &mut self,
        doc: NotebookDoc,
        path: Option<PathBuf>,
        is_percent_script: bool,
        title: String,
        target: PaneTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let kernels = self.kernels.clone();
        let view = cx
            .new(|cx| NotebookView::new(doc, path.clone(), is_percent_script, kernels, window, cx));
        let lsp = Arc::clone(&self.lsp_manager);
        let ws_root = self.workspace_root.clone();
        view.update(cx, |nb, cx| {
            nb.attach_lsp(lsp, ws_root, window, cx);
        });
        let sub = cx.subscribe_in(&view, window, |this, emitter, event, window, cx| {
            match event {
                NotebookViewEvent::DirtyChanged(dirty) => {
                    this.set_entity_dirty(emitter.entity_id(), *dirty);
                }
                NotebookViewEvent::Saved(p) => {
                    let entity_id = emitter.entity_id();
                    let new_title = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "notebook.ipynb".to_string());
                    for tab in this.left_tabs.iter_mut().chain(this.right_tabs.iter_mut()) {
                        if matches!(&tab.kind, TabKind::Notebook(nb) if nb.entity_id() == entity_id)
                        {
                            tab.path = Some(p.clone());
                            tab.title = new_title.clone().into();
                            tab.dirty = false;
                        }
                    }
                    this.rescan_workspace_tree();
                    this.status_message = format!("Saved {}", p.display());
                    this.refresh_git_status(window, cx);
                    this.persist_session();
                }
                NotebookViewEvent::SaveAsRequested => {
                    this.prompt_save_notebook_as(emitter.clone(), window, cx);
                }
                NotebookViewEvent::OpenLocationRequested { path, line, col } => {
                    this.open_file_at_location(path.clone(), *line, *col, window, cx);
                }
                NotebookViewEvent::VariablesUpdated(vars) => {
                    this.active_variables = vars.clone();
                }
                NotebookViewEvent::RunOvernightKaggleRequested { title, notebook } => {
                    this.submit_kaggle_overnight(title.clone(), (**notebook).clone(), window, cx);
                }
                NotebookViewEvent::ActiveKernelChanged(name) => {
                    if let Some(n) = name {
                        this.status_message = format!("Kernel: {n}");
                    }
                }
            }
            cx.notify();
        });
        self._subscriptions.push(sub);
        if self.active_sidebar == SidebarSection::Nodes {
            self.active_sidebar = SidebarSection::Files;
        }
        self.insert_tab(
            target,
            TabItem::new(title, path, TabKind::Notebook(view)),
            cx,
        );
    }

    fn prompt_save_canvas_as(
        &mut self,
        canvas: Entity<CanvasTabView>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let suggested = suggest_new_canvas_filename(&self.workspace_root);
        let receiver = cx.prompt_for_new_path(&self.workspace_root, Some(&suggested));
        cx.spawn_in(window, async move |_this, cx| {
            let Ok(Ok(Some(chosen))) = receiver.await else {
                return;
            };
            canvas.update(cx, |cv, cx| {
                cv.save_to_path(chosen, cx);
            });
        })
        .detach();
    }

    fn prompt_save_notebook_as(
        &mut self,
        notebook: Entity<NotebookView>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let suggested = suggest_new_notebook_filename(&self.workspace_root);
        let receiver = cx.prompt_for_new_path(&self.workspace_root, Some(&suggested));
        cx.spawn_in(window, async move |_this, cx| {
            let Ok(Ok(Some(chosen))) = receiver.await else {
                return;
            };
            let _ = notebook.update_in(cx, |nb, window, cx| {
                nb.save_to_path(chosen, window, cx);
            });
        })
        .detach();
    }

    fn collect_welcome_quick_files(&self) -> Vec<WelcomeQuickFile> {
        self.workspace_scan
            .nodes
            .iter()
            .filter(|node| !node.is_dir)
            .filter_map(|node| {
                let badge = match node.extension.as_deref() {
                    Some("ipynb") => "Notebook",
                    Some("csv" | "tsv" | "parquet") => "Data",
                    Some("ochre") => "Pipeline",
                    Some("dit" | "gguf" | "safetensors") => "Model",
                    _ => return None,
                };
                Some(WelcomeQuickFile {
                    path: node.path.clone(),
                    label: node.relative_path.clone(),
                    badge,
                })
            })
            .take(5)
            .collect()
    }

    fn refresh_welcome_tabs(&self, cx: &mut Context<Self>) {
        let recent = self
            .store
            .as_ref()
            .and_then(|s| s.load_workspaces().ok())
            .unwrap_or_default();
        let quick_files = self.collect_welcome_quick_files();
        let root = self.workspace_root.clone();
        for tab in self.left_tabs.iter().chain(self.right_tabs.iter()) {
            if let TabKind::Welcome(wv) = &tab.kind {
                wv.update(cx, |view, cx| {
                    view.update_workspace_context(
                        root.clone(),
                        recent.clone(),
                        quick_files.clone(),
                        cx,
                    );
                });
            }
        }
    }

    fn open_welcome_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(ix) = self
            .left_tabs
            .iter()
            .position(|t| matches!(t.kind, TabKind::Welcome(_)))
        {
            self.left_active = ix;
            self.focused_pane = PaneTarget::Left;
            self.refresh_welcome_tabs(cx);
            cx.notify();
            return;
        }
        let recent = self
            .store
            .as_ref()
            .and_then(|s| s.load_workspaces().ok())
            .unwrap_or_default();
        let quick_files = self.collect_welcome_quick_files();
        let root = self.workspace_root.clone();
        let view = cx.new(|_| WelcomeView::new(root, recent, quick_files));
        let sub = cx.subscribe_in(&view, window, |this, _, event, window, cx| {
            match event {
                WelcomeViewEvent::RunQuickDemo => {
                    this.open_quick_demo_and_run(window, cx);
                }
                WelcomeViewEvent::OpenStarter(kind) => {
                    let graph = match kind {
                        WelcomeStarterKind::QuickDemo => quick_demo_starter(),
                        WelcomeStarterKind::ClassicalMl => classical_ml_starter(),
                        WelcomeStarterKind::Clustering => clustering_starter(),
                        WelcomeStarterKind::Qlora => qlora_finetune_starter(),
                        WelcomeStarterKind::RlCartPole => rl_cartpole_starter(),
                    };
                    let _ = this.open_new_canvas(graph, None, PaneTarget::Left, window, cx);
                }
                WelcomeViewEvent::NewNotebook => {
                    this.run_palette_command(PaletteCommandId::NewNotebook, window, cx);
                }
                WelcomeViewEvent::OpenFile => {
                    this.open_file_dialog(window, cx);
                }
                WelcomeViewEvent::OpenFolder => {
                    this.run_palette_command(PaletteCommandId::OpenWorkspaceFolder, window, cx);
                }
                WelcomeViewEvent::OpenModels => {
                    this.active_sidebar = SidebarSection::Models;
                    this.sidebar_visible = true;
                    if let Some(first_model) = this.workspace_scan.model_files.first().cloned() {
                        this.open_file(first_model, PaneTarget::Left, window, cx);
                    } else {
                        this.open_file_dialog(window, cx);
                    }
                }
                WelcomeViewEvent::OpenWorkspace(path) => {
                    this.active_sidebar = SidebarSection::Files;
                    this.sidebar_visible = true;
                    this.switch_workspace(path.clone(), window, cx);
                }
                WelcomeViewEvent::OpenWorkspaceFile(path) => {
                    this.open_file(path.clone(), PaneTarget::Left, window, cx);
                }
                WelcomeViewEvent::OpenSettings => {
                    this.open_settings_tab(window, cx);
                }
            }
            cx.notify();
        });
        self._subscriptions.push(sub);
        self.insert_tab(
            PaneTarget::Left,
            TabItem::new("Welcome", None, TabKind::Welcome(view)),
            cx,
        );
    }

    fn open_quick_demo_and_run(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let canvas_tab =
            self.open_new_canvas(quick_demo_starter(), None, PaneTarget::Left, window, cx);
        canvas_tab.update(cx, |tab, cx| {
            tab.trigger_run(window, cx);
        });
        self.status_message = "Running 5-second quick demo natively on ochreml...".to_string();
        cx.notify();
    }

    fn open_new_canvas(
        &mut self,
        graph: CanvasGraph,
        path: Option<PathBuf>,
        target: PaneTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Entity<CanvasTabView> {
        let title = path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("{}.ochre", graph.name));

        let ws_root = self.workspace_root.clone();
        let view = cx.new(|cx| CanvasTabView::new(path.clone(), ws_root, graph, window, cx));
        let sub = cx.subscribe_in(&view, window, |this, emitter, event, window, cx| {
            match event {
                CanvasTabEvent::DirtyChanged(dirty) => {
                    this.set_entity_dirty(emitter.entity_id(), *dirty);
                }
                CanvasTabEvent::Saved(p) => {
                    let eid = emitter.entity_id();
                    for tab in this.left_tabs.iter_mut().chain(this.right_tabs.iter_mut()) {
                        if matches!(&tab.kind, TabKind::Canvas(cv) if cv.entity_id() == eid) {
                            tab.path = Some(p.clone());
                            if let Some(fname) = p.file_name() {
                                tab.title = fname.to_string_lossy().into_owned().into();
                            }
                        }
                    }
                    this.rescan_workspace_tree();
                    this.status_message = format!("Saved {}", p.display());
                    this.refresh_git_status(window, cx);
                }
                CanvasTabEvent::SaveAsRequested => {
                    this.prompt_save_canvas_as(emitter.clone(), window, cx);
                }
                CanvasTabEvent::BrowseParamPathRequested {
                    node_id,
                    key,
                    is_save,
                    current_value,
                } => {
                    this.browse_inspector_path(
                        *node_id,
                        key.clone(),
                        *is_save,
                        current_value.clone(),
                        window,
                        cx,
                    );
                }
                CanvasTabEvent::SelectionChanged(node_id) => {
                    if let Some(id) = node_id {
                        this.status_message = format!("Selected node {}", id);
                        let primary_param = emitter.read(cx).canvas().read(cx).with_graph(|g| {
                            g.node(*id).and_then(|node| {
                                let preferred = [
                                    "path",
                                    "output_path",
                                    "source",
                                    "alpha",
                                    "test_size",
                                    "n_components",
                                    "n_clusters",
                                    "env_kind",
                                    "algorithm",
                                ]
                                .into_iter()
                                .find_map(|k| {
                                    node.params.get(k).map(|v| (k.to_string(), v.clone()))
                                });
                                preferred.or_else(|| {
                                    node.params
                                        .iter()
                                        .next()
                                        .map(|(k, v)| (k.clone(), v.clone()))
                                })
                            })
                        });
                        if let Some((k, v)) = primary_param {
                            let val_str = format_param_for_input(&v);
                            this.inspector_param_key
                                .update(cx, |s, cx| s.set_value(k, window, cx));
                            this.inspector_param_val
                                .update(cx, |s, cx| s.set_value(val_str, window, cx));
                        }
                    }
                }
                CanvasTabEvent::ExecutionEvent(ev) => match ev.status {
                    NodeStatus::Error => {
                        let detail = ev
                            .message
                            .clone()
                            .unwrap_or_else(|| "Execution failed".to_string());
                        this.push_log_entry(
                            LogLevel::Error,
                            "Canvas",
                            format!("[{}] {detail}", ev.kind),
                        );
                        this.status_message = format!("Node `{}` error: {detail}", ev.kind);
                        this.drawer_open = true;
                        this.drawer_tab = BottomDrawerTab::Logs;
                        this.sync_status_bar_counts(cx);
                    }
                    NodeStatus::Done => {
                        if matches!(ev.kind.as_str(), "SaveDit" | "SaveAdapterNode") {
                            this.rescan_workspace_tree();
                            if let Some(NodePreview::ModelSummary { details, .. }) = &ev.preview
                                && let Some(saved_path) = details.get("path")
                            {
                                this.status_message = format!("Exported .dit -> {saved_path}");
                                this.push_log_entry(
                                    LogLevel::Info,
                                    "Canvas",
                                    format!("[{}] Exported .dit -> {saved_path}", ev.kind),
                                );
                            }
                        } else {
                            this.push_log_entry(
                                LogLevel::Info,
                                "Canvas",
                                format!("[{}] Done ({} ms)", ev.kind, ev.elapsed_ms),
                            );
                        }
                    }
                    _ => {}
                },
                CanvasTabEvent::ExportedNotebook { title, notebook } => {
                    // Open exported .ipynb right next to the Canvas in the Right Split Pane!
                    this.open_notebook_doc(
                        notebook.clone(),
                        None,
                        false,
                        title.clone(),
                        PaneTarget::Right,
                        window,
                        cx,
                    );
                    this.status_message = format!("Opened {title} in Right Split Pane");
                    this.push_log_entry(LogLevel::Info, "Codegen", this.status_message.clone());
                }
                CanvasTabEvent::RunKaggleOvernight { title, notebook } => {
                    this.submit_kaggle_overnight(title.clone(), notebook.clone(), window, cx);
                }
                CanvasTabEvent::StatusMessage(msg) => {
                    this.status_message = msg.clone();
                    let lvl = infer_log_level(msg);
                    this.push_log_entry(lvl, "Canvas", msg.clone());
                    if lvl == LogLevel::Error {
                        this.drawer_open = true;
                        this.drawer_tab = BottomDrawerTab::Logs;
                    }
                    this.sync_status_bar_counts(cx);
                }
            }
            cx.notify();
        });
        self._subscriptions.push(sub);
        self.active_sidebar = SidebarSection::Nodes;
        self.sidebar_visible = true;
        self.inspector_visible = true;
        self.insert_tab(
            target,
            TabItem::new(title, path, TabKind::Canvas(view.clone())),
            cx,
        );
        view
    }

    fn open_settings_tab(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(ix) = self
            .left_tabs
            .iter()
            .position(|t| matches!(t.kind, TabKind::Settings(_)))
        {
            self.left_active = ix;
            self.focused_pane = PaneTarget::Left;
            cx.notify();
            return;
        }
        let settings = self.settings.clone();
        let view = cx.new(|cx| SettingsView::new(settings, window, cx));
        let sub = cx.subscribe_in(&view, window, |this, _, event, window, cx| {
            match event {
                SettingsViewEvent::SettingsSaved(updated) => {
                    this.settings = (**updated).clone();
                    apply_ui_zoom(
                        this.ui_zoom_pct,
                        this.settings.ui_font_size,
                        this.settings.editor_font_size,
                        window,
                        cx,
                    );
                    if let Some(ref st) = this.store {
                        let _ = st.save_settings(updated);
                    }
                    this.ssh_tunnels = updated
                        .ssh_profiles
                        .iter()
                        .cloned()
                        .map(SshTunnelEntry::from_profile)
                        .collect();
                    this.status_message = "Settings saved".to_string();
                }
                SettingsViewEvent::ThemeToggled(mode) => {
                    this.settings.theme = *mode;
                    if let Some(ref st) = this.store {
                        let _ = st.save_settings(&this.settings);
                    }
                }
                SettingsViewEvent::ColabAuthenticated { access_token } => {
                    this.colab_state = ColabConnectionState::Authenticated {
                        access_token: access_token.clone(),
                    };
                    this.colab_status = "Authenticated (ready to assign GPU/TPU)".to_string();
                    this.push_log("Google Colab OAuth authenticated");
                }
            }
            cx.notify();
        });
        self._subscriptions.push(sub);
        self.insert_tab(
            PaneTarget::Left,
            TabItem::new("Settings", None, TabKind::Settings(view)),
            cx,
        );
    }

    fn insert_tab(&mut self, target: PaneTarget, tab: TabItem, cx: &mut Context<Self>) {
        match target {
            PaneTarget::Left => {
                self.left_tabs.push(tab);
                self.left_active = self.left_tabs.len() - 1;
                self.focused_pane = PaneTarget::Left;
            }
            PaneTarget::Right => {
                self.right_tabs.push(tab);
                self.right_active = self.right_tabs.len() - 1;
                self.split_visible = true;
                self.focused_pane = PaneTarget::Right;
            }
        }
        cx.notify();
    }

    fn save_tab_item(tab: &TabItem, cx: &mut Context<Self>) {
        match &tab.kind {
            TabKind::Notebook(nb) => nb.update(cx, |v, cx| v.save(cx)),
            TabKind::Editor(ed) => ed.update(cx, |v, cx| v.save(cx)),
            TabKind::Canvas(cv) => cv.update(cx, |v, cx| v.save(cx)),
            _ => {}
        }
    }

    fn is_tab_dirty(&self, tab: &TabItem, cx: &gpui_kit::App) -> bool {
        match &tab.kind {
            TabKind::Editor(ed) => tab.dirty || ed.read(cx).is_dirty(),
            _ => tab.dirty,
        }
    }

    fn close_tab(&mut self, pane: PaneTarget, idx: usize, cx: &mut Context<Self>) {
        let is_dirty = match pane {
            PaneTarget::Left => self
                .left_tabs
                .get(idx)
                .is_some_and(|t| self.is_tab_dirty(t, cx)),
            PaneTarget::Right => self
                .right_tabs
                .get(idx)
                .is_some_and(|t| self.is_tab_dirty(t, cx)),
        };
        if is_dirty {
            self.pending_confirm = Some(PendingUnsavedAction::CloseTab { pane, idx });
            cx.notify();
            return;
        }
        self.close_tab_force(pane, idx, cx);
    }

    fn close_tab_force(&mut self, pane: PaneTarget, idx: usize, cx: &mut Context<Self>) {
        match pane {
            PaneTarget::Left => {
                if idx < self.left_tabs.len() {
                    self.left_tabs.remove(idx);
                    if self.left_active >= self.left_tabs.len() && !self.left_tabs.is_empty() {
                        self.left_active = self.left_tabs.len() - 1;
                    }
                }
            }
            PaneTarget::Right => {
                if idx < self.right_tabs.len() {
                    self.right_tabs.remove(idx);
                    if self.right_active >= self.right_tabs.len() && !self.right_tabs.is_empty() {
                        self.right_active = self.right_tabs.len() - 1;
                    }
                    if self.right_tabs.is_empty() {
                        self.split_visible = false;
                        self.focused_pane = PaneTarget::Left;
                    }
                }
            }
        }
        self.persist_session();
        cx.notify();
    }

    fn close_active_tab(&mut self, cx: &mut Context<Self>) {
        match self.focused_pane {
            PaneTarget::Right if self.split_visible && !self.right_tabs.is_empty() => {
                let idx = self.right_active;
                self.close_tab(PaneTarget::Right, idx, cx);
            }
            _ if !self.left_tabs.is_empty() => {
                let idx = self.left_active;
                self.close_tab(PaneTarget::Left, idx, cx);
            }
            _ => {}
        }
    }

    fn close_other_tabs(&mut self, pane: PaneTarget, keep_idx: usize, cx: &mut Context<Self>) {
        let tabs = match pane {
            PaneTarget::Left => &self.left_tabs,
            PaneTarget::Right => &self.right_tabs,
        };
        let has_dirty_other = tabs
            .iter()
            .enumerate()
            .any(|(i, t)| i != keep_idx && self.is_tab_dirty(t, cx));
        if has_dirty_other {
            self.pending_confirm = Some(PendingUnsavedAction::CloseOtherTabs { pane, keep_idx });
            cx.notify();
            return;
        }
        self.close_other_tabs_force(pane, keep_idx, cx);
    }

    fn close_other_tabs_force(
        &mut self,
        pane: PaneTarget,
        keep_idx: usize,
        cx: &mut Context<Self>,
    ) {
        match pane {
            PaneTarget::Left => {
                if let Some(kept) = self.left_tabs.get(keep_idx).cloned() {
                    self.left_tabs = vec![kept];
                    self.left_active = 0;
                    self.focused_pane = PaneTarget::Left;
                }
            }
            PaneTarget::Right => {
                if let Some(kept) = self.right_tabs.get(keep_idx).cloned() {
                    self.right_tabs = vec![kept];
                    self.right_active = 0;
                    self.focused_pane = PaneTarget::Right;
                }
            }
        }
        self.persist_session();
        cx.notify();
    }

    fn request_quit(&mut self, cx: &mut Context<Self>) {
        let any_dirty = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .any(|t| self.is_tab_dirty(t, cx));
        if any_dirty {
            self.pending_confirm = Some(PendingUnsavedAction::Quit);
            cx.notify();
            return;
        }
        self.persist_session();
        cx.quit();
    }

    fn resolve_pending_unsaved(&mut self, save_first: bool, cx: &mut Context<Self>) {
        let Some(action) = self.pending_confirm.take() else {
            return;
        };
        match action {
            PendingUnsavedAction::CloseTab { pane, idx } => {
                if save_first {
                    let tab = match pane {
                        PaneTarget::Left => self.left_tabs.get(idx).cloned(),
                        PaneTarget::Right => self.right_tabs.get(idx).cloned(),
                    };
                    if let Some(t) = tab {
                        Self::save_tab_item(&t, cx);
                    }
                }
                self.close_tab_force(pane, idx, cx);
            }
            PendingUnsavedAction::CloseOtherTabs { pane, keep_idx } => {
                if save_first {
                    let to_save: Vec<TabItem> = match pane {
                        PaneTarget::Left => self
                            .left_tabs
                            .iter()
                            .enumerate()
                            .filter(|(i, t)| *i != keep_idx && t.dirty)
                            .map(|(_, t)| t.clone())
                            .collect(),
                        PaneTarget::Right => self
                            .right_tabs
                            .iter()
                            .enumerate()
                            .filter(|(i, t)| *i != keep_idx && t.dirty)
                            .map(|(_, t)| t.clone())
                            .collect(),
                    };
                    for t in to_save {
                        Self::save_tab_item(&t, cx);
                    }
                }
                self.close_other_tabs_force(pane, keep_idx, cx);
            }
            PendingUnsavedAction::Quit => {
                if save_first {
                    let to_save: Vec<TabItem> = self
                        .left_tabs
                        .iter()
                        .chain(self.right_tabs.iter())
                        .filter(|t| t.dirty)
                        .cloned()
                        .collect();
                    for t in to_save {
                        Self::save_tab_item(&t, cx);
                    }
                }
                self.persist_session();
                cx.quit();
            }
        }
    }

    fn move_tab_to_other_pane(
        &mut self,
        from_pane: PaneTarget,
        idx: usize,
        cx: &mut Context<Self>,
    ) {
        match from_pane {
            PaneTarget::Left if idx < self.left_tabs.len() => {
                let tab = self.left_tabs.remove(idx);
                if self.left_active >= self.left_tabs.len() && !self.left_tabs.is_empty() {
                    self.left_active = self.left_tabs.len() - 1;
                }
                self.insert_tab(PaneTarget::Right, tab, cx);
            }
            PaneTarget::Right if idx < self.right_tabs.len() => {
                let tab = self.right_tabs.remove(idx);
                if self.right_active >= self.right_tabs.len() && !self.right_tabs.is_empty() {
                    self.right_active = self.right_tabs.len() - 1;
                }
                if self.right_tabs.is_empty() {
                    self.split_visible = false;
                }
                self.insert_tab(PaneTarget::Left, tab, cx);
            }
            _ => {}
        }
        self.persist_session();
    }

    fn set_entity_dirty(&mut self, entity_id: gpui_kit::EntityId, dirty: bool) {
        for tab in self.left_tabs.iter_mut().chain(self.right_tabs.iter_mut()) {
            let matches = match &tab.kind {
                TabKind::Welcome(e) => e.entity_id() == entity_id,
                TabKind::Notebook(e) => e.entity_id() == entity_id,
                TabKind::Editor(e) => e.entity_id() == entity_id,
                TabKind::Canvas(e) => e.entity_id() == entity_id,
                TabKind::DataFrame(e) => e.entity_id() == entity_id,
                TabKind::ModelHub(e) => e.entity_id() == entity_id,
                TabKind::Settings(e) => e.entity_id() == entity_id,
            };
            if matches {
                tab.dirty = dirty;
            }
        }
    }

    fn active_tab(&self) -> Option<&TabItem> {
        match self.focused_pane {
            PaneTarget::Right if self.split_visible && !self.right_tabs.is_empty() => {
                self.right_tabs.get(self.right_active)
            }
            _ => self
                .left_tabs
                .get(self.left_active)
                .or_else(|| self.right_tabs.get(self.right_active)),
        }
    }

    fn save_active_tab(&mut self, cx: &mut Context<Self>) {
        let Some(tab) = self.active_tab().cloned() else {
            return;
        };
        match tab.kind {
            TabKind::Notebook(nb) => nb.update(cx, |v, cx| v.save(cx)),
            TabKind::Editor(ed) => ed.update(cx, |v, cx| v.save(cx)),
            TabKind::Canvas(cv) => cv.update(cx, |v, cx| v.save(cx)),
            _ => {}
        }
    }

    fn toggle_theme(&mut self, cx: &mut Context<Self>) {
        let next = match self.settings.theme {
            ThemeMode::OchreDark => ThemeMode::OchreLight,
            ThemeMode::OchreLight => ThemeMode::OchreDark,
        };
        self.settings.theme = next;
        apply_theme_mode(next, cx);
        if let Some(ref st) = self.store {
            let _ = st.save_settings(&self.settings);
        }
        cx.notify();
    }

    fn set_ui_zoom(&mut self, next_pct: u16, window: &mut Window, cx: &mut Context<Self>) {
        let clamped = clamp_ui_zoom_pct(next_pct);
        self.ui_zoom_pct = clamped;
        apply_ui_zoom(
            clamped,
            self.settings.ui_font_size,
            self.settings.editor_font_size,
            window,
            cx,
        );
        self.status_message = format!("Zoom: {clamped}%");
        let status_msg = self.status_message.clone();
        self.status_bar.update(cx, |sb, cx| {
            sb.ui_zoom_pct = clamped;
            sb.status_message = status_msg;
            cx.notify();
        });
        self.persist_session();
        cx.notify();
    }

    fn close_all_modals(&mut self) {
        self.palette_open = false;
        self.quick_open_open = false;
        self.outline_open = false;
        self.code_actions_open = false;
        self.rename_open = false;
    }

    fn active_editor_location(
        &self,
        cx: &gpui_kit::App,
    ) -> Option<(Entity<EditorView>, PathBuf, usize, usize)> {
        let TabKind::Editor(ed) = self.active_tab()?.kind.clone() else {
            return None;
        };
        let path = ed.read(cx).file_path()?.to_path_buf();
        let (line, col) = ed.read(cx).cursor_line_col(cx);
        Some((ed, path, line, col))
    }

    fn toggle_command_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let next = !self.palette_open;
        self.close_all_modals();
        self.palette_open = next;
        if self.palette_open {
            self.palette_selected = 0;
            self.palette_input
                .update(cx, |state, cx| state.set_value("", window, cx));
            let focus = self.palette_input.read(cx).focus_handle(cx).clone();
            focus.focus(window, cx);
        }
        cx.notify();
    }

    fn toggle_quick_open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let next = !self.quick_open_open;
        self.close_all_modals();
        self.quick_open_open = next;
        if self.quick_open_open {
            self.quick_open_selected = 0;
            self.quick_open_input
                .update(cx, |state, cx| state.set_value("", window, cx));
            let focus = self.quick_open_input.read(cx).focus_handle(cx).clone();
            focus.focus(window, cx);
        }
        cx.notify();
    }

    fn toggle_document_outline(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.outline_open {
            self.outline_open = false;
            cx.notify();
            return;
        }
        let Some((_, path, _, _)) = self.active_editor_location(cx) else {
            self.status_message = "Focus a saved editor tab to view its outline".to_string();
            cx.notify();
            return;
        };
        self.close_all_modals();
        self.outline_open = true;
        self.outline_loading = true;
        self.outline_error = None;
        self.outline_selected = 0;
        self.outline_symbols.clear();
        self.outline_input
            .update(cx, |s, cx| s.set_value("", window, cx));
        let focus = self.outline_input.read(cx).focus_handle(cx).clone();
        focus.focus(window, cx);

        match self.lsp_manager.document_symbols_channel(path) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update(cx, |shell, cx| {
                        shell.outline_loading = false;
                        match received {
                            Ok(Ok(symbols)) => shell.outline_symbols = symbols,
                            Ok(Err(err)) => shell.outline_error = Some(err),
                            Err(_) => {
                                shell.outline_error = Some("Outline request cancelled.".to_string())
                            }
                        }
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.outline_loading = false;
                self.outline_error = Some(err.to_string());
            }
        }
        cx.notify();
    }

    fn filtered_outline_symbols(&self, cx: &gpui_kit::App) -> Vec<DocumentSymbolEntry> {
        let q = self
            .outline_input
            .read(cx)
            .value()
            .trim()
            .to_ascii_lowercase();
        if q.is_empty() {
            return self.outline_symbols.clone();
        }
        self.outline_symbols
            .iter()
            .filter(|s| {
                s.name.to_ascii_lowercase().contains(&q) || s.kind.to_ascii_lowercase().contains(&q)
            })
            .cloned()
            .collect()
    }

    fn execute_selected_outline_symbol(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let list = self.filtered_outline_symbols(cx);
        let chosen = list
            .get(self.outline_selected)
            .or_else(|| list.first())
            .cloned();
        self.outline_open = false;
        if let Some(sym) = chosen
            && let Some(TabKind::Editor(ed)) = self.active_tab().map(|t| t.kind.clone())
        {
            ed.update(cx, |view, cx| {
                view.jump_to_line_col(sym.line, sym.col, window, cx)
            });
        }
        cx.notify();
    }

    fn open_code_actions(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((_, path, line, col)) = self.active_editor_location(cx) else {
            self.status_message = "Focus a saved editor tab for code actions".to_string();
            cx.notify();
            return;
        };
        self.close_all_modals();
        self.code_actions_open = true;
        self.code_actions_loading = true;
        self.code_actions_error = None;
        self.code_actions_selected = 0;
        self.code_actions.clear();

        match self.lsp_manager.code_actions_channel(path, line, col) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update(cx, |shell, cx| {
                        shell.code_actions_loading = false;
                        match received {
                            Ok(Ok(actions)) => shell.code_actions = actions,
                            Ok(Err(err)) => shell.code_actions_error = Some(err),
                            Err(_) => {
                                shell.code_actions_error =
                                    Some("Code actions request cancelled.".to_string())
                            }
                        }
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.code_actions_loading = false;
                self.code_actions_error = Some(err.to_string());
            }
        }
        cx.notify();
    }

    fn apply_code_action_at(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(action) = self.code_actions.get(idx).cloned() else {
            return;
        };
        self.code_actions_open = false;
        if action.edits.is_empty() {
            self.status_message = format!("Action '{}' has no workspace edits", action.title);
            cx.notify();
            return;
        }
        match apply_workspace_edits_on_disk(&action.edits, &self.workspace_root) {
            Ok(changed) => {
                self.reload_clean_editors_for_paths(&changed, window, cx);
                self.status_message =
                    format!("Applied '{}' ({} file(s))", action.title, changed.len());
                self.push_log_entry(LogLevel::Info, "LSP", self.status_message.clone());
                self.refresh_git_status(window, cx);
            }
            Err(err) => {
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "LSP", err);
            }
        }
        self.sync_status_bar_counts(cx);
        cx.notify();
    }

    fn open_rename_symbol(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((_, path, line, col)) = self.active_editor_location(cx) else {
            self.status_message = "Focus a saved editor tab to rename a symbol".to_string();
            cx.notify();
            return;
        };
        self.close_all_modals();
        self.rename_open = true;
        self.rename_running = false;
        self.rename_error = None;
        self.rename_target = Some((path, line, col));
        self.rename_input
            .update(cx, |s, cx| s.set_value("", window, cx));
        let focus = self.rename_input.read(cx).focus_handle(cx).clone();
        focus.focus(window, cx);
        cx.notify();
    }

    fn confirm_rename_symbol(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let new_name = self.rename_input.read(cx).value().trim().to_string();
        if new_name.is_empty() {
            self.rename_error = Some("Enter a new symbol name.".to_string());
            cx.notify();
            return;
        }
        let Some((path, line, col)) = self.rename_target.clone() else {
            self.rename_open = false;
            cx.notify();
            return;
        };
        self.rename_running = true;
        self.rename_error = None;
        match self
            .lsp_manager
            .rename_symbol_channel(path, line, col, new_name.clone())
        {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update_in(cx, |shell, window, cx| {
                        shell.rename_running = false;
                        match received {
                            Ok(Ok(edits)) if edits.is_empty() => {
                                shell.rename_open = false;
                                shell.status_message =
                                    "No rename edits returned by LSP".to_string();
                            }
                            Ok(Ok(edits)) => {
                                match apply_workspace_edits_on_disk(&edits, &shell.workspace_root) {
                                    Ok(changed) => {
                                        shell.rename_open = false;
                                        shell.reload_clean_editors_for_paths(&changed, window, cx);
                                        shell.status_message = format!(
                                            "Renamed symbol to '{new_name}' in {} file(s)",
                                            changed.len()
                                        );
                                        shell.push_log_entry(
                                            LogLevel::Info,
                                            "LSP",
                                            shell.status_message.clone(),
                                        );
                                        shell.refresh_git_status(window, cx);
                                    }
                                    Err(err) => {
                                        shell.rename_error = Some(err.clone());
                                        shell.push_log_entry(LogLevel::Error, "LSP", err);
                                    }
                                }
                            }
                            Ok(Err(err)) => {
                                shell.rename_error = Some(err.clone());
                                shell.push_log_entry(LogLevel::Error, "LSP", err);
                            }
                            Err(_) => {
                                shell.rename_error = Some("Rename request cancelled.".to_string());
                            }
                        }
                        shell.sync_status_bar_counts(cx);
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.rename_running = false;
                self.rename_error = Some(err.to_string());
            }
        }
        cx.notify();
    }

    fn find_references_at_cursor(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((_, path, line, col)) = self.active_editor_location(cx) else {
            self.status_message = "Focus a saved editor tab to find references".to_string();
            cx.notify();
            return;
        };
        self.active_sidebar = SidebarSection::Search;
        self.sidebar_visible = true;
        self.focus_mode = false;
        self.search_running = true;
        self.search_error = None;
        self.search_generation = self.search_generation.wrapping_add(1);
        let generation = self.search_generation;

        match self.lsp_manager.references_channel(path, line, col) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update(cx, |shell, cx| {
                        if shell.search_generation != generation {
                            return;
                        }
                        shell.search_running = false;
                        match received {
                            Ok(Ok(locs)) => {
                                let count = locs.len();
                                shell.search_results = locs
                                    .into_iter()
                                    .map(|loc| {
                                        let rel = shorten_path_for_display(
                                            &loc.path,
                                            &shell.workspace_root,
                                        );
                                        SearchMatch {
                                            path: loc.path,
                                            relative_path: rel,
                                            line: loc.line,
                                            column: loc.col,
                                            line_text: loc.preview,
                                        }
                                    })
                                    .collect();
                                shell.status_message = format!("Found {count} reference(s)");
                            }
                            Ok(Err(err)) => {
                                shell.search_error = Some(err.clone());
                                shell.status_message = err;
                            }
                            Err(_) => {
                                shell.status_message = "References request cancelled".to_string();
                            }
                        }
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.search_running = false;
                self.search_error = Some(err.to_string());
                self.status_message = err.to_string();
            }
        }
        cx.notify();
    }

    fn toggle_active_markdown_mode(&mut self, split: bool, cx: &mut Context<Self>) {
        let Some(TabKind::Editor(ed)) = self.active_tab().map(|t| t.kind.clone()) else {
            self.status_message = "Open a Markdown (.md) file to toggle preview".to_string();
            cx.notify();
            return;
        };
        if !ed.read(cx).is_markdown() {
            self.status_message = "Open a Markdown (.md) file to toggle preview".to_string();
            cx.notify();
            return;
        }
        let next = ed.update(cx, |view, cx| {
            if split {
                view.toggle_markdown_split(cx)
            } else {
                view.toggle_markdown_preview(cx)
            }
        });
        let label = match next {
            crate::views::editor::MarkdownViewMode::Edit => "Edit",
            crate::views::editor::MarkdownViewMode::Split => "Split",
            crate::views::editor::MarkdownViewMode::Preview => "Preview",
        };
        self.status_message = format!("Markdown: {label}");
        cx.notify();
    }

    fn format_active_document(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((ed, path, _, _)) = self.active_editor_location(cx) else {
            self.status_message = "Focus a saved editor tab to format".to_string();
            cx.notify();
            return;
        };
        match self.lsp_manager.format_document_channel(path, 4, true) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    let received = rx.recv().await;
                    let _ = entity.update_in(cx, |shell, window, cx| {
                        match received {
                            Ok(Ok(edits)) if edits.is_empty() => {
                                shell.status_message = "Document already formatted".to_string();
                            }
                            Ok(Ok(edits)) => {
                                let count = edits.len();
                                ed.update(cx, |view, cx| {
                                    view.apply_text_edits(&edits, window, cx);
                                });
                                shell.status_message =
                                    format!("Formatted document ({count} edit(s))");
                            }
                            Ok(Err(err)) => {
                                shell.status_message = err.clone();
                                shell.push_log_entry(LogLevel::Error, "LSP", err);
                            }
                            Err(_) => {
                                shell.status_message = "Format request cancelled".to_string();
                            }
                        }
                        shell.sync_status_bar_counts(cx);
                        cx.notify();
                    });
                })
                .detach();
            }
            Err(err) => {
                self.status_message = format!("Format failed: {err}");
            }
        }
        cx.notify();
    }

    fn execute_selected_quick_open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let q = self.quick_open_input.read(cx).value().to_string();
        let matches = fuzzy_find_workspace_files(&q, &self.workspace_scan.nodes, 50);
        let chosen = matches
            .get(self.quick_open_selected)
            .or_else(|| matches.first())
            .map(|m| m.path.clone());
        self.quick_open_open = false;
        if let Some(path) = chosen {
            self.selected_file = Some(path.clone());
            self.open_file(path, PaneTarget::Left, window, cx);
        }
        cx.notify();
    }

    fn execute_selected_palette_command(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let q = self.palette_input.read(cx).value().to_string();
        let matches = filter_palette_commands(&q, &self.all_commands);
        let cmd_id = matches
            .get(self.palette_selected)
            .or_else(|| matches.first())
            .map(|c| c.id);
        self.palette_open = false;
        if let Some(id) = cmd_id {
            self.run_palette_command(id, window, cx);
        }
        cx.notify();
    }

    fn run_palette_command(
        &mut self,
        id: PaletteCommandId,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match id {
            PaletteCommandId::OpenWelcome => {
                self.open_welcome_tab(window, cx);
            }
            PaletteCommandId::OpenWorkspaceFolder => {
                self.active_sidebar = SidebarSection::Files;
                self.sidebar_visible = true;
                self.open_folder_dialog(window, cx);
            }
            PaletteCommandId::QuickOpenFile => {
                self.toggle_quick_open(window, cx);
            }
            PaletteCommandId::SearchWorkspace => {
                self.active_sidebar = SidebarSection::Search;
                self.sidebar_visible = true;
                self.focus_mode = false;
                let focus = self.search_input.read(cx).focus_handle(cx).clone();
                focus.focus(window, cx);
            }
            PaletteCommandId::SearchReplace => {
                self.active_sidebar = SidebarSection::Search;
                self.sidebar_visible = true;
                self.search_replace_open = true;
                self.focus_mode = false;
                let focus = self.search_input.read(cx).focus_handle(cx).clone();
                focus.focus(window, cx);
            }
            PaletteCommandId::OpenSourceControl => {
                self.active_sidebar = SidebarSection::Git;
                self.sidebar_visible = true;
                self.focus_mode = false;
                self.refresh_git_status(window, cx);
            }
            PaletteCommandId::ToggleOutline => {
                self.toggle_document_outline(window, cx);
            }
            PaletteCommandId::CodeActions => {
                self.open_code_actions(window, cx);
            }
            PaletteCommandId::RenameSymbol => {
                self.open_rename_symbol(window, cx);
            }
            PaletteCommandId::FindReferences => {
                self.find_references_at_cursor(window, cx);
            }
            PaletteCommandId::FormatDocument => {
                self.format_active_document(window, cx);
            }
            PaletteCommandId::FocusProblems => {
                self.drawer_open = true;
                self.drawer_tab = BottomDrawerTab::Problems;
                self.focus_mode = false;
                self.persist_session();
            }
            PaletteCommandId::ToggleBreakpoint => {
                self.toggle_breakpoint_active_editor(cx);
            }
            PaletteCommandId::DebugActiveFile => {
                self.debug_active_file(window, cx);
            }
            PaletteCommandId::RunActiveFile => {
                self.run_active_file(window, cx);
            }
            PaletteCommandId::ToggleAutoSave => {
                self.toggle_auto_save(cx);
            }
            PaletteCommandId::NewNotebook => {
                let mut doc = NotebookDoc::new_for_language(ScriptLanguage::Python);
                doc.push_cell(Cell::code("import ochreml\nprint('Hello Okure')"));
                self.open_notebook_doc(
                    doc,
                    None,
                    false,
                    "Untitled.ipynb".to_string(),
                    PaneTarget::Left,
                    window,
                    cx,
                );
            }
            PaletteCommandId::NewCanvasQuickDemo => {
                self.open_quick_demo_and_run(window, cx);
            }
            PaletteCommandId::NewCanvasClassicalMl => {
                let _ = self.open_new_canvas(
                    classical_ml_starter(),
                    None,
                    PaneTarget::Left,
                    window,
                    cx,
                );
            }
            PaletteCommandId::NewCanvasQlora => {
                let _ = self.open_new_canvas(
                    qlora_finetune_starter(),
                    None,
                    PaneTarget::Left,
                    window,
                    cx,
                );
            }
            PaletteCommandId::NewCanvasRl => {
                let _ =
                    self.open_new_canvas(rl_cartpole_starter(), None, PaneTarget::Left, window, cx);
            }
            PaletteCommandId::SwitchTheme => {
                self.toggle_theme(cx);
            }
            PaletteCommandId::ZoomIn => {
                self.set_ui_zoom(step_ui_zoom_pct(self.ui_zoom_pct, 1), window, cx);
            }
            PaletteCommandId::ZoomOut => {
                self.set_ui_zoom(step_ui_zoom_pct(self.ui_zoom_pct, -1), window, cx);
            }
            PaletteCommandId::ZoomReset => {
                self.set_ui_zoom(DEFAULT_UI_ZOOM_PCT, window, cx);
            }
            PaletteCommandId::ToggleBottomDrawer => {
                self.drawer_open = !self.drawer_open;
                if self.drawer_open && self.drawer_tab == BottomDrawerTab::Terminal {
                    if let Some(t) = self.terminal_tabs.get(self.active_terminal_tab) {
                        let tid = t.id;
                        self.ensure_terminal_session(tid, window, cx);
                    }
                    self.terminal_focus_handle.focus(window, cx);
                }
            }
            PaletteCommandId::ToggleSplitPane => {
                self.split_visible = !self.split_visible;
            }
            PaletteCommandId::ExportActiveCanvasToIpynb => {
                if let Some(TabKind::Canvas(cv)) = self.active_tab().map(|t| t.kind.clone()) {
                    let graph = cv.read(cx).canvas().read(cx).graph();
                    if let Ok(notebook) =
                        okure_canvas::export_to_notebook(&graph, CodegenTarget::PythonLocal)
                    {
                        let title = format!("{}.ipynb", graph.name);
                        self.open_notebook_doc(
                            notebook,
                            None,
                            false,
                            title,
                            PaneTarget::Right,
                            window,
                            cx,
                        );
                    }
                } else {
                    self.status_message = "Focus a Canvas tab to export".to_string();
                }
            }
            PaletteCommandId::OpenSettings => {
                self.open_settings_tab(window, cx);
            }
            PaletteCommandId::RefreshWorkspace => {
                self.refresh_workspace_and_git(window, cx);
            }
            PaletteCommandId::DiscoverKernels => {
                self.active_sidebar = SidebarSection::ComputeAndJobs;
                self.sidebar_visible = true;
                self.discover_kernels(window, cx);
            }
        }
        cx.notify();
    }

    // --- Kaggle, Colab, SSH actions ---

    fn submit_kaggle_overnight(
        &mut self,
        title: String,
        notebook: NotebookDoc,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let slug = title
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect::<String>();
        let spec = BatchJobSpec {
            title: title.clone(),
            slug,
            notebook,
            accelerator: Accelerator::GpuT4x2,
            dataset_sources: Vec::new(),
            kernel_sources: Vec::new(),
            auto_checkpoint: true,
            enable_internet: self.settings.kaggle.default_internet,
            is_private: self.settings.kaggle.default_private,
            checkpoint_interval_secs: 900,
        };
        self.status_message = format!("Submitting Kaggle overnight job `{title}`...");
        self.push_log(self.status_message.clone());
        self.active_sidebar = SidebarSection::ComputeAndJobs;
        self.sidebar_visible = true;

        if let Ok(rx) = submit_kaggle_job_channel(self.settings.clone(), spec) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(record) => {
                                if let Some(ref st) = shell.store
                                    && let Ok(updated) = st.upsert_job(record.clone())
                                {
                                    shell.jobs = updated;
                                } else {
                                    shell.jobs.insert(0, record.clone());
                                }
                                shell.status_message =
                                    format!("Kaggle job queued: {}", record.remote_ref);
                                shell.push_log(shell.status_message.clone());
                            }
                            Err(err) => {
                                shell.status_message = format!("Kaggle submit failed: {err}");
                                shell.push_log(shell.status_message.clone());
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn poll_kaggle_jobs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.jobs.is_empty() {
            return;
        }
        let settings = self.settings.clone();
        let jobs = self.jobs.clone();
        if let Ok(rx) = poll_kaggle_jobs_channel(settings, jobs) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(updated) => {
                                shell.jobs = updated;
                                if let Some(ref st) = shell.store {
                                    let _ = st.save_jobs(&shell.jobs);
                                }
                                shell.push_log("Polled Kaggle overnight jobs");
                            }
                            Err(err) => {
                                shell.push_log(format!("Kaggle poll error: {err}"));
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn pull_job_artifacts(
        &mut self,
        job: BatchJobRecord,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let dest_dir = self
            .workspace_root
            .join("artifacts")
            .join(job.id.simple().to_string());
        self.status_message = format!("Pulling artifacts for {}...", job.title);
        if let Ok(rx) =
            pull_kaggle_artifacts_channel(self.settings.clone(), job.clone(), dest_dir.clone())
        {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(files) => {
                                let mut updated_job = job;
                                updated_job.local_artifacts_dir = Some(dest_dir.clone());
                                if let Some(ref st) = shell.store
                                    && let Ok(list) = st.upsert_job(updated_job)
                                {
                                    shell.jobs = list;
                                }
                                shell.status_message = format!(
                                    "Pulled {} artifacts to {}",
                                    files.len(),
                                    dest_dir.display()
                                );
                                shell.push_log(shell.status_message.clone());
                                shell.rescan_workspace_tree();
                            }
                            Err(err) => {
                                shell.status_message = format!("Pull artifacts failed: {err}");
                                shell.push_log(shell.status_message.clone());
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn fetch_job_logs(&mut self, job: BatchJobRecord, window: &mut Window, cx: &mut Context<Self>) {
        self.drawer_open = true;
        self.drawer_tab = BottomDrawerTab::Logs;
        if let Ok(rx) = fetch_kaggle_logs_channel(self.settings.clone(), job.clone()) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(logs) => {
                                shell.push_log(format!("=== Logs: {} ===\n{logs}", job.title));
                            }
                            Err(err) => {
                                shell.push_log(format!("Fetch logs error: {err}"));
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn chain_resume_job(
        &mut self,
        job: BatchJobRecord,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let spec = ChainResumeSpec::default();
        if let Ok(rx) = chain_resume_kaggle_channel(self.settings.clone(), job, spec) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(chained) => {
                                if let Some(ref st) = shell.store
                                    && let Ok(list) = st.upsert_job(chained.clone())
                                {
                                    shell.jobs = list;
                                }
                                shell.status_message =
                                    format!("Chained follow-up job: {}", chained.remote_ref);
                                shell.push_log(shell.status_message.clone());
                            }
                            Err(err) => {
                                shell.status_message = format!("Chain resume failed: {err}");
                                shell.push_log(shell.status_message.clone());
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn cancel_job(&mut self, job: BatchJobRecord, window: &mut Window, cx: &mut Context<Self>) {
        if let Ok(rx) = cancel_kaggle_job_channel(self.settings.clone(), job.clone()) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(()) => {
                                shell.status_message = format!("Cancelled {}", job.title);
                                shell.push_log(shell.status_message.clone());
                            }
                            Err(err) => {
                                shell.push_log(format!("Cancel error: {err}"));
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
    }

    fn assign_colab_runtime(
        &mut self,
        accelerator: Accelerator,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let token = match &self.colab_state {
            ColabConnectionState::Authenticated { access_token }
            | ColabConnectionState::Connected { access_token } => access_token.clone(),
            _ => {
                self.colab_status = "Authenticate Colab OAuth in Settings first".to_string();
                cx.notify();
                return;
            }
        };
        let settings = self.settings.colab.clone();
        self.colab_status = format!("Assigning Colab {:?} runtime...", accelerator);
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = async {
                let provider = ColabProvider::new(settings)?;
                let endpoint = provider.assign_runtime(accelerator, &token).await?;
                let ws_cfg =
                    RemoteWsConfig::colab_proxy(&endpoint.proxy_url, &endpoint.proxy_token);
                let session = RemoteWsKernelSession::start(ws_cfg).await?;
                Ok::<_, okure_core::OkureError>((endpoint, Arc::new(session)))
            }
            .await
            .map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok((endpoint, session)) => {
                                let label = format!("Colab {:?}", endpoint.accelerator);
                                let spec = session.spec().clone();
                                shell.kernels.insert(
                                    0,
                                    KernelEntry {
                                        id: format!("colab-{}", endpoint.runtime_id),
                                        display_name: label.clone(),
                                        language: spec.language,
                                        spec: Some(spec),
                                        session: Some(session),
                                        status: KernelStatus::Idle,
                                        endpoint_label: Some(endpoint.proxy_url.clone()),
                                    },
                                );
                                if let ColabConnectionState::Authenticated { access_token } =
                                    &shell.colab_state
                                {
                                    shell.colab_state = ColabConnectionState::Connected {
                                        access_token: access_token.clone(),
                                    };
                                }
                                shell.colab_status = format!("Connected: {label}");
                                shell.sync_kernels_to_notebooks(cx);
                                shell.push_log(format!("Colab runtime connected: {label}"));
                            }
                            Err(err) => {
                                shell.colab_status = format!("Colab assign error: {err}");
                                shell.push_log(shell.colab_status.clone());
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn connect_ssh_tunnel(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(entry) = self.ssh_tunnels.get(idx).cloned() else {
            return;
        };
        let profile = entry.profile.clone();
        self.ssh_tunnels[idx].status_message = "Starting SSH tunnel...".to_string();

        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = async {
                let manager = SshTunnelManager::new();
                let handle = manager.spawn(profile.clone())?;
                let cfg = handle.jupyter_config();
                let mut ws_cfg = RemoteWsConfig::from_jupyter_url(&cfg.base_url, "python3")?;
                if let Some(ref tok) = cfg.token {
                    ws_cfg = ws_cfg.with_token(tok);
                }
                let session = RemoteWsKernelSession::start(ws_cfg).await?;
                // Keep tunnel alive in background task until session ends or app exits.
                tokio::spawn(async move {
                    let _keep = handle;
                    std::future::pending::<()>().await;
                });
                Ok::<_, okure_core::OkureError>((profile.name, Arc::new(session)))
            }
            .await
            .map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok((name, session)) => {
                                if let Some(t) = shell.ssh_tunnels.get_mut(idx) {
                                    t.is_running = true;
                                    t.status_message = "Tunnel & WS connected".to_string();
                                }
                                let spec = session.spec().clone();
                                shell.kernels.insert(
                                    0,
                                    KernelEntry {
                                        id: format!("ssh-{name}"),
                                        display_name: format!("SSH: {name}"),
                                        language: spec.language,
                                        spec: Some(spec),
                                        session: Some(session),
                                        status: KernelStatus::Idle,
                                        endpoint_label: Some(name.clone()),
                                    },
                                );
                                shell.sync_kernels_to_notebooks(cx);
                                shell.push_log(format!("SSH remote kernel `{name}` connected"));
                            }
                            Err(err) => {
                                if let Some(t) = shell.ssh_tunnels.get_mut(idx) {
                                    t.status_message = format!("Error: {err}");
                                }
                                shell.push_log(format!("SSH tunnel error: {err}"));
                            }
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    // --- Script Runner, Interactive Multi-Tab Terminal & DAP Debugger ---

    fn spawn_terminal_tab(
        &mut self,
        open_drawer: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let id = self.next_terminal_id;
        self.next_terminal_id += 1;
        let cwd = self.workspace_root.clone();
        let tab = TerminalTabState::new(id, format!("Shell {id}"), cwd);
        self.terminal_scroll_handles.insert(id, ScrollHandle::new());
        self.terminal_tabs.push(tab);
        self.active_terminal_tab = self.terminal_tabs.len() - 1;
        if open_drawer {
            self.drawer_open = true;
            self.drawer_tab = BottomDrawerTab::Terminal;
            self.focus_mode = false;
        }
        self.ensure_terminal_session(id, window, cx);
        if open_drawer {
            self.terminal_focus_handle.focus(window, cx);
        }
        cx.notify();
    }

    fn close_terminal_tab(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.terminal_tabs.len() <= 1 {
            if let Some(tab) = self.terminal_tabs.get_mut(0) {
                if let Some(session) = tab.session.take() {
                    session.close();
                }
                tab.clear();
            }
            cx.notify();
            return;
        }
        if idx < self.terminal_tabs.len() {
            let mut removed = self.terminal_tabs.remove(idx);
            self.terminal_scroll_handles.remove(&removed.id);
            if let Some(session) = removed.session.take() {
                session.close();
            }
            if self.active_terminal_tab >= self.terminal_tabs.len() {
                self.active_terminal_tab = self.terminal_tabs.len() - 1;
            }
        }
        cx.notify();
    }

    fn ensure_terminal_session(
        &mut self,
        tab_id: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(pos) = self.terminal_tabs.iter().position(|t| t.id == tab_id) else {
            return false;
        };
        if self.terminal_tabs[pos].session.is_some() {
            return true;
        }
        self.terminal_scroll_handles.entry(tab_id).or_default();
        let cwd = self.terminal_tabs[pos].cwd.clone();
        match InteractiveTerminalSession::spawn(cwd) {
            Ok((session, rx)) => {
                self.terminal_tabs[pos].session = Some(session);
                cx.spawn_in(window, async move |entity, cx| {
                    while let Ok(ev) = rx.recv().await {
                        let updated = entity.update(cx, |shell, cx| {
                            if let Some(tab) =
                                shell.terminal_tabs.iter_mut().find(|t| t.id == tab_id)
                            {
                                match ev {
                                    TerminalStreamEvent::Output(chunk) => {
                                        tab.push_chunk(&chunk);
                                        if let Some(sh) = shell.terminal_scroll_handles.get(&tab_id)
                                        {
                                            sh.scroll_to_bottom();
                                        }
                                    }
                                    TerminalStreamEvent::Exited(code) => {
                                        tab.session = None;
                                        tab.push_line(format!("[shell exited with code {code}]"));
                                    }
                                    TerminalStreamEvent::Error(err) => {
                                        tab.session = None;
                                        tab.push_line(format!("[error: {err}]"));
                                    }
                                }
                            }
                            cx.notify();
                        });
                        if updated.is_err() {
                            break;
                        }
                    }
                })
                .detach();
                true
            }
            Err(err) => {
                self.terminal_tabs[pos].push_line(format!("[failed to start shell: {err}]"));
                false
            }
        }
    }

    fn send_terminal_interrupt(&mut self, cx: &mut Context<Self>) {
        if let Some(tab) = self.terminal_tabs.get(self.active_terminal_tab)
            && let Some(ref session) = tab.session
        {
            let _ = session.send_interrupt();
            self.status_message = "Sent Ctrl+C to terminal".to_string();
            cx.notify();
        }
    }

    fn stop_terminal_command(&mut self, cx: &mut Context<Self>) {
        if let Some(cancel) = self.terminal_cancel.take() {
            cancel.store(true, Ordering::Release);
            self.status_message = "Stopping running process...".to_string();
            cx.notify();
        }
    }

    fn append_terminal_line_to_tab(&mut self, tab_id: usize, text: String) {
        if let Some(tab) = self.terminal_tabs.iter_mut().find(|t| t.id == tab_id) {
            tab.push_line(text);
        } else if let Some(tab) = self.terminal_tabs.get_mut(self.active_terminal_tab) {
            tab.push_line(text);
        }
        if let Some(sh) = self.terminal_scroll_handles.get(&tab_id) {
            sh.scroll_to_bottom();
        }
    }

    fn stream_process_events(
        &mut self,
        rx: async_channel::Receiver<ProcessStreamEvent>,
        run_id: u64,
        tab_id: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        cx.spawn_in(window, async move |entity, cx| {
            while let Ok(event) = rx.recv().await {
                let updated = entity.update(cx, |shell, cx| {
                    if shell.terminal_run_id != run_id {
                        return;
                    }
                    match event {
                        ProcessStreamEvent::Stdout(line) => {
                            shell.append_terminal_line_to_tab(tab_id, line);
                        }
                        ProcessStreamEvent::Stderr(line) => {
                            shell.append_terminal_line_to_tab(tab_id, line);
                        }
                        ProcessStreamEvent::Exited(code) => {
                            if code != 0 {
                                shell.append_terminal_line_to_tab(
                                    tab_id,
                                    format!("[exit status: {code}]"),
                                );
                            }
                        }
                        ProcessStreamEvent::Failed(err) => {
                            shell.append_terminal_line_to_tab(tab_id, err);
                        }
                    }
                    cx.notify();
                });
                if updated.is_err() {
                    break;
                }
            }
            let _ = entity.update(cx, |shell, cx| {
                if shell.terminal_run_id == run_id {
                    shell.terminal_script_running = false;
                    shell.terminal_script_tab_id = None;
                    shell.terminal_cancel = None;
                    if let Some(tab) = shell.terminal_tabs.iter_mut().find(|t| t.id == tab_id) {
                        tab.running_label.clear();
                    }
                    cx.notify();
                }
            });
        })
        .detach();
    }

    fn run_script_file(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        let preferred_python = self
            .workspace_python_envs
            .first()
            .map(|e| e.python_exe.as_path());
        let Some(cmd) = resolve_script_command(&path, &self.workspace_root, preferred_python)
        else {
            self.status_message = format!("File type is not runnable: {}", path.display());
            cx.notify();
            return;
        };

        if let Some(prev_cancel) = self.terminal_cancel.take() {
            prev_cancel.store(true, Ordering::Release);
        }
        self.drawer_open = true;
        self.drawer_tab = BottomDrawerTab::Terminal;
        self.focus_mode = false;

        if self.terminal_tabs.is_empty() {
            let id = self.next_terminal_id;
            self.next_terminal_id += 1;
            self.terminal_tabs.push(TerminalTabState::new(
                id,
                format!("Shell {id}"),
                self.workspace_root.clone(),
            ));
            self.active_terminal_tab = 0;
        }
        let tab_idx = self.active_terminal_tab.min(self.terminal_tabs.len() - 1);
        let tab_id = self.terminal_tabs[tab_idx].id;
        let cwd = self.terminal_tabs[tab_idx].cwd.clone();
        self.terminal_tabs[tab_idx].running_label = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "script".to_string());
        self.terminal_tabs[tab_idx].push_line(format!("$ {}", cmd.display));

        let cancel = Arc::new(AtomicBool::new(false));
        self.terminal_run_id = self.terminal_run_id.wrapping_add(1);
        let run_id = self.terminal_run_id;
        self.terminal_script_running = true;
        self.terminal_script_tab_id = Some(tab_id);
        self.terminal_cancel = Some(Arc::clone(&cancel));

        match spawn_streaming_command(cmd.program, cmd.args, cwd, cancel) {
            Ok(rx) => {
                self.stream_process_events(rx, run_id, tab_id, window, cx);
            }
            Err(err) => {
                self.terminal_script_running = false;
                self.terminal_script_tab_id = None;
                self.terminal_cancel = None;
                self.append_terminal_line_to_tab(tab_id, format!("Failed to start script: {err}"));
            }
        }
        cx.notify();
    }

    fn run_active_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let target_path = self.active_tab().and_then(|tab| match &tab.kind {
            TabKind::Editor(ed) => ed.read(cx).file_path().map(Path::to_path_buf),
            _ => None,
        });
        match target_path {
            Some(path) if is_runnable_script(&path) => {
                self.run_script_file(path, window, cx);
            }
            Some(path) => {
                self.status_message = format!("Not a runnable script: {}", path.display());
                cx.notify();
            }
            None => {
                self.status_message = "Focus a saved script editor tab to run it".to_string();
                cx.notify();
            }
        }
    }

    fn send_terminal_bytes(&mut self, bytes: &[u8], window: &mut Window, cx: &mut Context<Self>) {
        if self.terminal_tabs.is_empty() {
            self.spawn_terminal_tab(true, window, cx);
        }
        let tab_idx = self.active_terminal_tab.min(self.terminal_tabs.len() - 1);
        let tab_id = self.terminal_tabs[tab_idx].id;
        if !self.ensure_terminal_session(tab_id, window, cx) {
            cx.notify();
            return;
        }
        if let Some(tab) = self.terminal_tabs.iter_mut().find(|t| t.id == tab_id)
            && let Some(ref session) = tab.session
            && let Err(err) = session.send_bytes(bytes)
        {
            tab.push_line(format!("[stdin error: {err}]"));
        }
        if let Some(sh) = self.terminal_scroll_handles.get(&tab_id) {
            sh.scroll_to_bottom();
        }
        cx.notify();
    }

    // --- DAP Debugger integration ---

    fn toggle_breakpoint_active_editor(&mut self, cx: &mut Context<Self>) {
        let Some(TabKind::Editor(ed)) = self.active_tab().map(|t| t.kind.clone()) else {
            self.status_message = "Focus an editor tab to toggle a breakpoint".to_string();
            cx.notify();
            return;
        };
        let toggled = ed.update(cx, |view, cx| view.toggle_breakpoint_at_cursor(cx));
        if let Some((path, line, enabled)) = toggled {
            self.sync_breakpoint_change(path, line, enabled);
        }
        cx.notify();
    }

    fn sync_breakpoint_change(&mut self, path: PathBuf, line: usize, enabled: bool) {
        self.debug_breakpoints
            .retain(|bp| !(paths_equal(&bp.path, &path) && bp.line == line));
        if enabled {
            self.debug_breakpoints.push(DebugBreakpoint {
                path: path.clone(),
                line,
                enabled: true,
            });
            self.debug_breakpoints
                .sort_by(|a, b| a.path.cmp(&b.path).then(a.line.cmp(&b.line)));
        }
        if let Some(ref client) = self.debug_client {
            let lines: Vec<usize> = self
                .debug_breakpoints
                .iter()
                .filter(|bp| bp.enabled && paths_equal(&bp.path, &path))
                .map(|bp| bp.line)
                .collect();
            client.set_breakpoints(path, lines);
        }
    }

    fn remove_breakpoint_entry(&mut self, path: PathBuf, line: usize, cx: &mut Context<Self>) {
        self.sync_breakpoint_change(path.clone(), line, false);
        let matching_editors: Vec<Entity<EditorView>> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Editor(ed)
                    if ed
                        .read(cx)
                        .file_path()
                        .is_some_and(|p| paths_equal(p, &path)) =>
                {
                    Some(ed.clone())
                }
                _ => None,
            })
            .collect();
        for ed in matching_editors {
            ed.update(cx, |view, cx| view.remove_breakpoint(line, cx));
        }
        cx.notify();
    }

    fn apply_debug_line_highlight(
        &self,
        target: Option<(&Path, usize)>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let editors: Vec<Entity<EditorView>> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Editor(ed) => Some(ed.clone()),
                _ => None,
            })
            .collect();
        for ed in editors {
            let match_line = match target {
                Some((tp, line)) => ed
                    .read(cx)
                    .file_path()
                    .is_some_and(|ep| paths_equal(ep, tp))
                    .then_some(line),
                None => None,
            };
            ed.update(cx, |view, cx| view.set_debug_line(match_line, window, cx));
        }
    }

    fn debug_active_file(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let target_path = self.active_tab().and_then(|tab| match &tab.kind {
            TabKind::Editor(ed) => ed.read(cx).file_path().map(Path::to_path_buf),
            _ => None,
        });
        let Some(path) = target_path else {
            self.status_message = "Focus a saved .py or .rs editor tab to debug".to_string();
            cx.notify();
            return;
        };
        self.start_debug_file(path, window, cx);
    }

    fn start_debug_file(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(prev) = self.debug_client.take() {
            prev.stop();
        }
        self.debug_stack.clear();
        self.debug_selected_frame = None;
        self.debug_variables.clear();
        self.debug_output.clear();
        self.debug_active_location = None;
        self.apply_debug_line_highlight(None, window, cx);

        // Ensure breakpoints from currently open editors are included.
        let open_bps: Vec<(PathBuf, Vec<usize>)> = self
            .left_tabs
            .iter()
            .chain(self.right_tabs.iter())
            .filter_map(|t| match &t.kind {
                TabKind::Editor(ed) => {
                    let r = ed.read(cx);
                    Some((r.file_path()?.to_path_buf(), r.breakpoints()))
                }
                _ => None,
            })
            .collect();
        for (ep, lines) in open_bps {
            for line in lines {
                if !self
                    .debug_breakpoints
                    .iter()
                    .any(|bp| paths_equal(&bp.path, &ep) && bp.line == line)
                {
                    self.debug_breakpoints.push(DebugBreakpoint {
                        path: ep.clone(),
                        line,
                        enabled: true,
                    });
                }
            }
        }

        self.drawer_open = true;
        self.drawer_tab = BottomDrawerTab::Debug;
        self.focus_mode = false;

        let preferred_python = self
            .workspace_python_envs
            .first()
            .map(|e| e.python_exe.clone());
        match DapClient::launch(
            path.clone(),
            self.workspace_root.clone(),
            self.debug_breakpoints.clone(),
            preferred_python,
        ) {
            Ok((client, rx)) => {
                self.debug_client = Some(client);
                self.debug_status = DebugSessionStatus::Launching;
                self.status_message = format!("Launching debugger for {}...", path.display());
                cx.spawn_in(window, async move |entity, cx| {
                    while let Ok(event) = rx.recv().await {
                        let updated = entity.update_in(cx, |shell, window, cx| {
                            match event {
                                DapUiEvent::StatusChanged(status) => {
                                    let clear_line = matches!(
                                        status,
                                        DebugSessionStatus::Running
                                            | DebugSessionStatus::Idle
                                            | DebugSessionStatus::Terminated
                                    );
                                    if matches!(status, DebugSessionStatus::Terminated) {
                                        shell.debug_client = None;
                                        shell.debug_stack.clear();
                                        shell.debug_selected_frame = None;
                                    }
                                    if clear_line {
                                        shell.debug_active_location = None;
                                        shell.apply_debug_line_highlight(None, window, cx);
                                    }
                                    shell.debug_status = status;
                                }
                                DapUiEvent::StackUpdated(frames) => {
                                    if let Some(top) = frames.first() {
                                        shell.debug_selected_frame = Some(top.id);
                                        if let Some(ref fpath) = top.path {
                                            shell.debug_active_location =
                                                Some((fpath.clone(), top.line));
                                            shell.open_file_at_location(
                                                fpath.clone(),
                                                top.line,
                                                top.col.max(1),
                                                window,
                                                cx,
                                            );
                                            shell.apply_debug_line_highlight(
                                                Some((fpath.as_path(), top.line)),
                                                window,
                                                cx,
                                            );
                                        }
                                    }
                                    shell.debug_stack = frames;
                                }
                                DapUiEvent::VariablesUpdated(vars) => {
                                    shell.debug_variables = vars;
                                }
                                DapUiEvent::Output { category, text } => {
                                    shell.debug_output.push((category, text));
                                    if shell.debug_output.len() > 500 {
                                        let excess = shell.debug_output.len() - 500;
                                        shell.debug_output.drain(0..excess);
                                    }
                                }
                                DapUiEvent::WatchResult { expr, result } => {
                                    if let Some(existing) =
                                        shell.debug_watches.iter_mut().find(|(e, _)| e == &expr)
                                    {
                                        existing.1 = result;
                                    } else {
                                        shell.debug_watches.push((expr, result));
                                    }
                                }
                                DapUiEvent::Error(err) => {
                                    shell.debug_output.push(("error".to_string(), err.clone()));
                                    shell.status_message = err.clone();
                                    shell.push_log_entry(LogLevel::Error, "Debug", err);
                                    shell.sync_status_bar_counts(cx);
                                }
                            }
                            cx.notify();
                        });
                        if updated.is_err() {
                            break;
                        }
                    }
                })
                .detach();
            }
            Err(err) => {
                self.debug_status = DebugSessionStatus::Idle;
                self.debug_output.push(("error".to_string(), err.clone()));
                self.status_message = err.clone();
                self.push_log_entry(LogLevel::Error, "Debug", err);
                self.sync_status_bar_counts(cx);
            }
        }
        cx.notify();
    }

    fn evaluate_debug_watch(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let expr = self.debug_watch_input.read(cx).value().trim().to_string();
        if expr.is_empty() {
            return;
        }
        self.debug_watch_input
            .update(cx, |s, cx| s.set_value("", window, cx));
        if let Some(ref client) = self.debug_client {
            client.evaluate_watch(expr, self.debug_selected_frame);
        } else {
            self.debug_watches
                .push((expr, "(no active debug session)".to_string()));
        }
        cx.notify();
    }

    fn stop_debug_session(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(client) = self.debug_client.take() {
            client.stop();
        }
        self.debug_status = DebugSessionStatus::Terminated;
        self.debug_stack.clear();
        self.debug_selected_frame = None;
        self.debug_active_location = None;
        self.apply_debug_line_highlight(None, window, cx);
        cx.notify();
    }

    fn apply_inspector_node_param(&mut self, node_id: NodeId, cx: &mut Context<Self>) {
        let key = self.inspector_param_key.read(cx).value().trim().to_string();
        let raw_val = self.inspector_param_val.read(cx).value().trim().to_string();
        if key.is_empty() {
            return;
        }
        let val = serde_json::from_str::<serde_json::Value>(&raw_val)
            .unwrap_or_else(|_| serde_json::Value::String(raw_val));
        self.apply_inspector_value(node_id, &key, val, cx);
    }

    fn apply_inspector_value(
        &mut self,
        node_id: NodeId,
        key: &str,
        val: serde_json::Value,
        cx: &mut Context<Self>,
    ) {
        if let Some(TabKind::Canvas(cv)) = self.active_tab().map(|t| t.kind.clone()) {
            cv.update(cx, |view, cx| {
                view.update_node_param(node_id, key, val, cx);
            });
            self.status_message = format!("Updated node param `{key}`");
            cx.notify();
        }
    }

    fn browse_inspector_path(
        &mut self,
        node_id: NodeId,
        key: String,
        is_save: bool,
        current_raw: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let ws_root = self.workspace_root.clone();
        let active_canvas_base = self
            .active_tab()
            .and_then(|t| match &t.kind {
                TabKind::Canvas(cv) => Some(cv.read(cx).base_dir()),
                _ => None,
            })
            .unwrap_or_else(|| ws_root.clone());

        let rx = if is_save {
            let suggested_name = Path::new(current_raw.trim())
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("model.dit")
                .to_string();
            let initial_dir = active_canvas_base
                .join(current_raw.trim())
                .parent()
                .filter(|p| p.exists())
                .map(PathBuf::from)
                .unwrap_or_else(|| active_canvas_base.clone());
            let receiver = cx.prompt_for_new_path(&initial_dir, Some(&suggested_name));
            cx.spawn_in(window, async move |this, cx| {
                let Ok(Ok(Some(chosen))) = receiver.await else {
                    return;
                };
                let display_val = format_picked_path(&chosen, &active_canvas_base);
                let _ = this.update_in(cx, |shell, window, cx| {
                    shell
                        .inspector_param_key
                        .update(cx, |s, cx| s.set_value(key.clone(), window, cx));
                    shell
                        .inspector_param_val
                        .update(cx, |s, cx| s.set_value(display_val.clone(), window, cx));
                    shell.apply_inspector_value(
                        node_id,
                        &key,
                        serde_json::Value::String(display_val),
                        cx,
                    );
                });
            })
        } else {
            let receiver = cx.prompt_for_paths(PathPromptOptions {
                files: true,
                directories: false,
                multiple: false,
                prompt: Some("Select CSV, Parquet, or Model File".into()),
            });
            cx.spawn_in(window, async move |this, cx| {
                let Ok(Ok(Some(mut paths))) = receiver.await else {
                    return;
                };
                let Some(chosen) = paths.pop() else {
                    return;
                };
                let display_val = format_picked_path(&chosen, &active_canvas_base);
                let _ = this.update_in(cx, |shell, window, cx| {
                    shell
                        .inspector_param_key
                        .update(cx, |s, cx| s.set_value(key.clone(), window, cx));
                    shell
                        .inspector_param_val
                        .update(cx, |s, cx| s.set_value(display_val.clone(), window, cx));
                    shell.apply_inspector_value(
                        node_id,
                        &key,
                        serde_json::Value::String(display_val),
                        cx,
                    );
                });
            })
        };
        rx.detach();
    }
}

impl Render for OkureShell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let palette = OkurePalette::from_theme(&theme);
        let ws_name = self
            .workspace_root
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| self.workspace_root.display().to_string());

        v_flex()
            .id("okure-shell-root")
            .key_context("OkureShell")
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(|this, _: &ToggleCommandPalette, window, cx| {
                this.toggle_command_palette(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleQuickOpenAction, window, cx| {
                this.toggle_quick_open(window, cx);
            }))
            .on_action(cx.listener(|this, _: &FocusSearchAction, window, cx| {
                this.run_palette_command(PaletteCommandId::SearchWorkspace, window, cx);
            }))
            .on_action(
                cx.listener(|this, _: &FocusSearchReplaceAction, window, cx| {
                    this.run_palette_command(PaletteCommandId::SearchReplace, window, cx);
                }),
            )
            .on_action(cx.listener(|this, _: &FocusGitAction, window, cx| {
                this.run_palette_command(PaletteCommandId::OpenSourceControl, window, cx);
            }))
            .on_action(cx.listener(|this, _: &FocusProblemsAction, window, cx| {
                this.run_palette_command(PaletteCommandId::FocusProblems, window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleOutlineAction, window, cx| {
                this.toggle_document_outline(window, cx);
            }))
            .on_action(cx.listener(|this, _: &CodeActionsAction, window, cx| {
                this.open_code_actions(window, cx);
            }))
            .on_action(cx.listener(|this, _: &RenameSymbolAction, window, cx| {
                this.open_rename_symbol(window, cx);
            }))
            .on_action(cx.listener(|this, _: &FindReferencesAction, window, cx| {
                this.find_references_at_cursor(window, cx);
            }))
            .on_action(cx.listener(|this, _: &FormatDocumentAction, window, cx| {
                this.format_active_document(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleMarkdownPreviewAction, _, cx| {
                this.toggle_active_markdown_mode(false, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleMarkdownSplitAction, _, cx| {
                this.toggle_active_markdown_mode(true, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleBreakpointAction, _, cx| {
                this.toggle_breakpoint_active_editor(cx);
            }))
            .on_action(cx.listener(|this, _: &DebugActiveFileAction, window, cx| {
                this.debug_active_file(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleAutoSaveAction, _, cx| {
                this.toggle_auto_save(cx);
            }))
            .on_action(cx.listener(|this, _: &RunActiveFileAction, window, cx| {
                this.run_active_file(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleBottomDrawer, window, cx| {
                this.drawer_open = !this.drawer_open;
                if this.drawer_open && this.drawer_tab == BottomDrawerTab::Terminal {
                    if let Some(t) = this.terminal_tabs.get(this.active_terminal_tab) {
                        let tid = t.id;
                        this.ensure_terminal_session(tid, window, cx);
                    }
                    this.terminal_focus_handle.focus(window, cx);
                }
                this.persist_session();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleSidebarAction, _, cx| {
                this.sidebar_visible = !this.sidebar_visible;
                this.persist_session();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleInspectorAction, _, cx| {
                this.inspector_visible = !this.inspector_visible;
                this.persist_session();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleSplitPaneAction, _, cx| {
                this.split_visible = !this.split_visible;
                this.persist_session();
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &OpenWelcomeAction, window, cx| {
                this.open_welcome_tab(window, cx);
            }))
            .on_action(cx.listener(|this, _: &NewNotebookAction, window, cx| {
                this.run_palette_command(PaletteCommandId::NewNotebook, window, cx);
            }))
            .on_action(cx.listener(|this, _: &NewCanvasAction, window, cx| {
                this.run_palette_command(PaletteCommandId::NewCanvasClassicalMl, window, cx);
            }))
            .on_action(cx.listener(|this, _: &NewCanvasQloraAction, window, cx| {
                this.run_palette_command(PaletteCommandId::NewCanvasQlora, window, cx);
            }))
            .on_action(cx.listener(|this, _: &NewCanvasRlAction, window, cx| {
                this.run_palette_command(PaletteCommandId::NewCanvasRl, window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenFileAction, window, cx| {
                this.open_file_dialog(window, cx);
            }))
            .on_action(cx.listener(|this, _: &OpenDirectoryAction, window, cx| {
                this.run_palette_command(PaletteCommandId::OpenWorkspaceFolder, window, cx);
            }))
            .on_action(cx.listener(|this, _: &ExportCanvasAction, window, cx| {
                this.run_palette_command(PaletteCommandId::ExportActiveCanvasToIpynb, window, cx);
            }))
            .on_action(cx.listener(|this, _: &SaveActiveTabAction, _, cx| {
                this.save_active_tab(cx);
            }))
            .on_action(cx.listener(|this, _: &CloseActiveTabAction, _, cx| {
                this.close_active_tab(cx);
            }))
            .on_action(cx.listener(|this, _: &OpenSettingsAction, window, cx| {
                this.open_settings_tab(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleThemeAction, _, cx| {
                this.toggle_theme(cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomInAction, window, cx| {
                this.set_ui_zoom(step_ui_zoom_pct(this.ui_zoom_pct, 1), window, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomOutAction, window, cx| {
                this.set_ui_zoom(step_ui_zoom_pct(this.ui_zoom_pct, -1), window, cx);
            }))
            .on_action(cx.listener(|this, _: &ZoomResetAction, window, cx| {
                this.set_ui_zoom(DEFAULT_UI_ZOOM_PCT, window, cx);
            }))
            .on_action(cx.listener(|this, _: &RefreshWorkspaceAction, window, cx| {
                this.refresh_workspace_and_git(window, cx);
            }))
            .on_action(cx.listener(|this, _: &DiscoverKernelsAction, window, cx| {
                this.run_palette_command(PaletteCommandId::DiscoverKernels, window, cx);
            }))
            .on_action(cx.listener(|this, _: &ClosePaletteAction, _, cx| {
                let mut changed = false;
                if this.palette_open
                    || this.quick_open_open
                    || this.outline_open
                    || this.code_actions_open
                    || this.rename_open
                {
                    this.close_all_modals();
                    changed = true;
                }
                if this.pending_confirm.take().is_some() {
                    changed = true;
                }
                if this.explorer_prompt.take().is_some() {
                    changed = true;
                }
                if changed {
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|this, _: &QuitAction, _, cx| {
                this.request_quit(cx);
            }))
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                if this.pending_confirm.is_some() && ev.keystroke.key.as_str() == "escape" {
                    this.pending_confirm = None;
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                if this.explorer_prompt.is_some() && ev.keystroke.key.as_str() == "escape" {
                    this.explorer_prompt = None;
                    cx.stop_propagation();
                    cx.notify();
                    return;
                }
                if this.outline_open {
                    match ev.keystroke.key.as_str() {
                        "escape" => {
                            this.outline_open = false;
                            cx.stop_propagation();
                            cx.notify();
                        }
                        "down" => {
                            let len = this.filtered_outline_symbols(cx).len();
                            if len > 0 {
                                this.outline_selected = (this.outline_selected + 1) % len;
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }
                        "up" => {
                            let len = this.filtered_outline_symbols(cx).len();
                            if len > 0 {
                                this.outline_selected = if this.outline_selected == 0 {
                                    len - 1
                                } else {
                                    this.outline_selected - 1
                                };
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                if this.code_actions_open {
                    match ev.keystroke.key.as_str() {
                        "escape" => {
                            this.code_actions_open = false;
                            cx.stop_propagation();
                            cx.notify();
                        }
                        "down" => {
                            let len = this.code_actions.len();
                            if len > 0 {
                                this.code_actions_selected = (this.code_actions_selected + 1) % len;
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }
                        "up" => {
                            let len = this.code_actions.len();
                            if len > 0 {
                                this.code_actions_selected = if this.code_actions_selected == 0 {
                                    len - 1
                                } else {
                                    this.code_actions_selected - 1
                                };
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }
                        "enter" => {
                            let idx = this.code_actions_selected;
                            this.apply_code_action_at(idx, window, cx);
                            cx.stop_propagation();
                        }
                        _ => {}
                    }
                    return;
                }
                if this.rename_open {
                    if ev.keystroke.key.as_str() == "escape" {
                        this.rename_open = false;
                        cx.stop_propagation();
                        cx.notify();
                    }
                    return;
                }
                if this.quick_open_open {
                    match ev.keystroke.key.as_str() {
                        "escape" => {
                            this.quick_open_open = false;
                            cx.stop_propagation();
                            cx.notify();
                        }
                        "down" => {
                            let q = this.quick_open_input.read(cx).value().to_string();
                            let len =
                                fuzzy_find_workspace_files(&q, &this.workspace_scan.nodes, 50)
                                    .len();
                            if len > 0 {
                                this.quick_open_selected = (this.quick_open_selected + 1) % len;
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }
                        "up" => {
                            let q = this.quick_open_input.read(cx).value().to_string();
                            let len =
                                fuzzy_find_workspace_files(&q, &this.workspace_scan.nodes, 50)
                                    .len();
                            if len > 0 {
                                this.quick_open_selected = if this.quick_open_selected == 0 {
                                    len - 1
                                } else {
                                    this.quick_open_selected - 1
                                };
                                cx.stop_propagation();
                                cx.notify();
                            }
                        }
                        _ => {}
                    }
                    return;
                }
                if !this.palette_open {
                    let key = ev.keystroke.key.as_str();
                    let mods = &ev.keystroke.modifiers;
                    if (key == "delete" || key == "backspace")
                        && !mods.control
                        && !mods.platform
                        && !mods.alt
                        && this.focus_handle.is_focused(window)
                        && let Some(TabKind::Canvas(cv)) = this.active_tab().map(|t| t.kind.clone())
                    {
                        let deleted = cv.update(cx, |tab, cx| tab.delete_selected_node(cx));
                        if deleted {
                            cx.stop_propagation();
                        }
                    }
                    return;
                }
                match ev.keystroke.key.as_str() {
                    "escape" => {
                        this.palette_open = false;
                        cx.notify();
                    }
                    "down" => {
                        let q = this.palette_input.read(cx).value().to_string();
                        let len = filter_palette_commands(&q, &this.all_commands).len();
                        if len > 0 {
                            this.palette_selected = (this.palette_selected + 1) % len;
                            cx.notify();
                        }
                    }
                    "up" => {
                        let q = this.palette_input.read(cx).value().to_string();
                        let len = filter_palette_commands(&q, &this.all_commands).len();
                        if len > 0 {
                            this.palette_selected = if this.palette_selected == 0 {
                                len - 1
                            } else {
                                this.palette_selected - 1
                            };
                            cx.notify();
                        }
                    }
                    _ => {}
                }
            }))
            .size_full()
            .relative()
            .bg(theme.background)
            .text_color(theme.foreground)
            .child(self.render_title_bar(&ws_name, &theme, &palette, cx))
            .child(
                // Main workbench area (vertical split when bottom drawer open)
                div().flex_1().min_h_0().w_full().child(
                    v_resizable("okure-main-v")
                        .child(resizable_panel().child(self.render_workbench(&theme, &palette, cx)))
                        .when(self.drawer_open, |grp| {
                            grp.child(
                                resizable_panel()
                                    .size(px(165.))
                                    .size_range(px(110.)..px(480.))
                                    .child(self.render_bottom_drawer(&theme, &palette, window, cx)),
                            )
                        }),
                ),
            )
            .child(self.render_status_bar())
            .when(self.palette_open, |root| {
                root.child(self.render_command_palette(&theme, &palette, cx))
            })
            .when(self.quick_open_open, |root| {
                root.child(self.render_quick_open(&theme, &palette, cx))
            })
            .when(self.outline_open, |root| {
                root.child(self.render_outline_modal(&theme, &palette, cx))
            })
            .when(self.code_actions_open, |root| {
                root.child(self.render_code_actions_modal(&theme, &palette, cx))
            })
            .when(self.rename_open, |root| {
                root.child(self.render_rename_modal(&theme, &palette, cx))
            })
            .when(self.pending_confirm.is_some(), |root| {
                root.child(self.render_unsaved_confirm_modal(&theme, &palette, cx))
            })
    }
}

impl OkureShell {
    fn render_title_bar(
        &self,
        ws_name: &str,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let tab_label = match self.active_tab() {
            Some(tab) => tab.title.clone(),
            None => "Studio".into(),
        };

        TitleBar::new()
            .h(rems(2.5))
            .bg(theme.background)
            .border_b_1()
            .border_color(theme.border.opacity(0.55))
            .child(
                h_flex()
                    .w_full()
                    .h_full()
                    .px_3()
                    .items_center()
                    .justify_between()
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(
                                h_flex()
                                    .gap(px(5.))
                                    .items_center()
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(11.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(palette.ochre_accent)
                                            .child("(^v^)"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.foreground)
                                            .child("Okure"),
                                    ),
                            )
                            .child(div().w(px(1.)).h(px(12.)).bg(theme.border.opacity(0.75)))
                            .child(self.menu_bar.clone()),
                    )
                    .child(
                        // Calm clickable editorial Command Center pill
                        h_flex()
                            .id("hdr-command-center")
                            .h(rems(1.65))
                            .px_3()
                            .gap_2()
                            .items_center()
                            .rounded(px(6.))
                            .bg(palette.surface_card)
                            .border_1()
                            .border_color(theme.border.opacity(0.75))
                            .cursor_pointer()
                            .hover(|s| s.bg(palette.ochre_soft_bg))
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.toggle_command_palette(window, cx);
                            }))
                            .child(
                                Icon::new(IconName::Search)
                                    .size(rems(0.8))
                                    .text_color(theme.muted_foreground),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.75))
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.foreground)
                                    .truncate()
                                    .child(ws_name.to_string()),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.75))
                                    .text_color(theme.muted_foreground)
                                    .child("·"),
                            )
                            .child(
                                div()
                                    .text_size(rems(0.75))
                                    .text_color(theme.muted_foreground)
                                    .truncate()
                                    .child(tab_label),
                            ),
                    )
                    .child(
                        h_flex()
                            .gap(px(2.))
                            .items_center()
                            .child(title_toggle_btn(
                                "hdr-toggle-sidebar",
                                IconName::PanelLeft,
                                self.sidebar_visible,
                                "Toggle Left Sidebar (Ctrl+B)",
                                theme,
                                cx.listener(|this, _, _, cx| {
                                    this.sidebar_visible = !this.sidebar_visible;
                                    this.focus_mode = false;
                                    cx.notify();
                                }),
                            ))
                            .child(title_toggle_btn(
                                "hdr-toggle-drawer",
                                IconName::PanelBottom,
                                self.drawer_open,
                                "Toggle Bottom Panel (Ctrl+`)",
                                theme,
                                cx.listener(|this, _, _, cx| {
                                    this.drawer_open = !this.drawer_open;
                                    this.focus_mode = false;
                                    cx.notify();
                                }),
                            ))
                            .child(title_toggle_btn(
                                "hdr-toggle-inspector",
                                IconName::Inspector,
                                self.inspector_visible,
                                "Toggle Right Inspector (Ctrl+Shift+I)",
                                theme,
                                cx.listener(|this, _, _, cx| {
                                    this.inspector_visible = !this.inspector_visible;
                                    this.focus_mode = false;
                                    cx.notify();
                                }),
                            ))
                            .child(div().w(px(1.)).h(px(12.)).mx_1().bg(theme.border))
                            .child(
                                Button::new("hdr-focus-mode")
                                    .small()
                                    .label(if self.focus_mode {
                                        "Exit Reading"
                                    } else {
                                        "Reading"
                                    })
                                    .map(|b| {
                                        if self.focus_mode {
                                            b.primary()
                                        } else {
                                            b.ghost()
                                        }
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.toggle_focus_mode(cx);
                                    })),
                            ),
                    ),
            )
    }

    fn render_workbench(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        h_flex()
            .size_full()
            .child(self.render_activity_bar(theme, palette, cx))
            .child(
                div().flex_1().min_w_0().h_full().child(
                    h_resizable("okure-workbench-h")
                        .when(self.sidebar_visible, |grp| {
                            grp.child(
                                resizable_panel()
                                    .size(px(230.))
                                    .size_range(px(180.)..px(420.))
                                    .child(self.render_sidebar(theme, palette, cx)),
                            )
                        })
                        .child(
                            resizable_panel().child(self.render_center_panes(theme, palette, cx)),
                        )
                        .when(self.inspector_visible, |grp| {
                            grp.child(
                                resizable_panel()
                                    .size(px(270.))
                                    .size_range(px(200.)..px(460.))
                                    .child(self.render_right_inspector(theme, palette, cx)),
                            )
                        }),
                ),
            )
    }

    fn render_activity_bar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let lab_items = [
            (
                SidebarSection::Nodes,
                Icon::new(IconName::LayoutDashboard),
                "Pipeline Studio",
            ),
            (
                SidebarSection::Models,
                Icon::new(IconName::Bot),
                "Model Inspector",
            ),
            (
                SidebarSection::ComputeAndJobs,
                Icon::new(IconName::Cpu),
                "Kernels & Cloud",
            ),
        ];
        let ide_items = [
            (
                SidebarSection::Files,
                Icon::new(IconName::FolderOpen),
                "Project Files",
            ),
            (
                SidebarSection::Search,
                Icon::new(IconName::Search),
                "Search (Ctrl+Shift+F)",
            ),
            (
                SidebarSection::Git,
                Icon::new(LucideIcon::GitBranch),
                "Source Control (Ctrl+Shift+G)",
            ),
        ];

        let render_act_btn = |(section, icon, label): (SidebarSection, Icon, &'static str),
                              cx: &mut Context<Self>| {
            let active = self.sidebar_visible && self.active_sidebar == section;
            div()
                .w(rems(2.0))
                .h(rems(2.0))
                .h_flex()
                .items_center()
                .justify_center()
                .relative()
                .rounded(px(6.))
                .when(active, |el| {
                    el.bg(palette.ochre_soft_bg).child(
                        div()
                            .absolute()
                            .left(px(-6.))
                            .top(px(6.))
                            .bottom(px(6.))
                            .w(px(2.5))
                            .rounded(px(1.5))
                            .bg(palette.ochre_accent),
                    )
                })
                .child(
                    Button::new(("act", section as usize))
                        .small()
                        .ghost()
                        .icon(icon)
                        .tooltip(label)
                        .on_click(cx.listener(move |this, _, window, cx| {
                            if this.active_sidebar == section && this.sidebar_visible {
                                this.sidebar_visible = false;
                            } else {
                                this.active_sidebar = section;
                                this.sidebar_visible = true;
                                if section == SidebarSection::Git {
                                    this.refresh_git_status(window, cx);
                                } else if section == SidebarSection::Search {
                                    let focus = this.search_input.read(cx).focus_handle(cx).clone();
                                    focus.focus(window, cx);
                                }
                            }
                            this.focus_mode = false;
                            cx.notify();
                        })),
                )
        };

        v_flex()
            .w(rems(2.75))
            .flex_none()
            .h_full()
            .py_2()
            .gap(px(4.))
            .items_center()
            .border_r_1()
            .border_color(theme.sidebar_border.opacity(0.65))
            .bg(theme.sidebar)
            .children(lab_items.into_iter().map(|item| render_act_btn(item, cx)))
            .child(
                div()
                    .w(px(18.))
                    .h(px(1.))
                    .my_1()
                    .bg(theme.border.opacity(0.7)),
            )
            .children(ide_items.into_iter().map(|item| render_act_btn(item, cx)))
            .child(div().flex_1())
            .child(
                Button::new("act-settings")
                    .small()
                    .ghost()
                    .icon(IconName::Settings2)
                    .tooltip("Settings (Ctrl+,)")
                    .on_click(cx.listener(|this, _, window, cx| {
                        this.open_settings_tab(window, cx);
                    })),
            )
    }

    fn render_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        v_flex()
            .size_full()
            .bg(theme.sidebar)
            .border_r_1()
            .border_color(theme.sidebar_border)
            .map(|panel| match self.active_sidebar {
                SidebarSection::Files => panel.child(self.render_files_sidebar(theme, palette, cx)),
                SidebarSection::Search => {
                    panel.child(self.render_search_sidebar(theme, palette, cx))
                }
                SidebarSection::Git => panel.child(self.render_git_sidebar(theme, palette, cx)),
                SidebarSection::ComputeAndJobs => {
                    panel.child(self.render_compute_sidebar(theme, palette, cx))
                }
                SidebarSection::Models => {
                    panel.child(self.render_models_sidebar(theme, palette, cx))
                }
                SidebarSection::Nodes => panel.child(self.render_nodes_sidebar(theme, palette, cx)),
            })
    }

    fn render_files_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let workspace_name = self
            .workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| shorten_home_path(&self.workspace_root));

        v_flex()
            .size_full()
            .px_2()
            .pt_2()
            .pb_2()
            .gap(px(2.))
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_2()
                    .gap_2()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.foreground)
                            .truncate()
                            .child(workspace_name),
                    )
                    .child(
                        h_flex()
                            .gap(px(1.))
                            .items_center()
                            .child(
                                Button::new("files-new-file")
                                    .xsmall()
                                    .ghost()
                                    .icon(LucideIcon::FilePlus)
                                    .tooltip("New File")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        let parent = this.default_explorer_parent();
                                        this.begin_explorer_prompt(
                                            ExplorerPrompt::NewFile(parent),
                                            window,
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new("files-new-folder")
                                    .xsmall()
                                    .ghost()
                                    .icon(LucideIcon::FolderPlus)
                                    .tooltip("New Folder")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        let parent = this.default_explorer_parent();
                                        this.begin_explorer_prompt(
                                            ExplorerPrompt::NewFolder(parent),
                                            window,
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new("files-open-dir")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::FolderOpen)
                                    .tooltip("Open Directory... (Ctrl+K Ctrl+O)")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.open_folder_dialog(window, cx);
                                    })),
                            )
                            .child(
                                Button::new("files-refresh")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::RefreshCw)
                                    .tooltip("Refresh Tree & Git Status")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.refresh_workspace_and_git(window, cx);
                                    })),
                            ),
                    ),
            )
            .when_some(self.explorer_prompt.clone(), |col, prompt| {
                let (icon, label) = match prompt {
                    ExplorerPrompt::NewFile(_) => (Icon::new(LucideIcon::FilePlus), "New file"),
                    ExplorerPrompt::NewFolder(_) => {
                        (Icon::new(LucideIcon::FolderPlus), "New folder")
                    }
                    ExplorerPrompt::Rename(_) => (Icon::new(IconName::FileText), "Rename"),
                    ExplorerPrompt::Move(_) => (Icon::new(LucideIcon::FolderInput), "Move to"),
                };
                col.child(
                    h_flex()
                        .w_full()
                        .px_2()
                        .py(px(4.))
                        .gap_1()
                        .items_center()
                        .rounded(px(5.))
                        .bg(theme.sidebar_accent.opacity(0.6))
                        .child(icon.size(px(12.)).text_color(palette.ochre_accent))
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(theme.muted_foreground)
                                .child(label),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(Input::new(&self.explorer_prompt_input).xsmall()),
                        )
                        .child(
                            Button::new("files-prompt-cancel")
                                .xsmall()
                                .ghost()
                                .icon(IconName::Close)
                                .tooltip("Cancel (Esc)")
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.explorer_prompt = None;
                                    cx.notify();
                                })),
                        ),
                )
            })
            .child({
                let visible_count = self.visible_file_indices.len();
                let theme_for_list = theme.clone();
                let palette_for_list = *palette;
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .relative()
                    .child(
                        uniform_list(
                            "ws-files-list",
                            visible_count,
                            cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
                                range
                                    .filter_map(|visible_idx| {
                                        let node_idx =
                                            *this.visible_file_indices.get(visible_idx)?;
                                        let node = this.workspace_scan.nodes.get(node_idx)?;
                                        Some(
                                            this.render_file_row(
                                                node_idx,
                                                node,
                                                &theme_for_list,
                                                &palette_for_list,
                                                cx,
                                            )
                                            .into_any_element(),
                                        )
                                    })
                                    .collect()
                            }),
                        )
                        .size_full()
                        .track_scroll(&self.files_scroll_handle),
                    )
                    .vertical_scrollbar(&self.files_scroll_handle)
            })
    }

    fn render_file_row(
        &self,
        idx: usize,
        node: &WorkspaceNode,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let indent = px((node.depth as f32) * 12.0 + 8.0);
        let path = node.path.clone();
        let is_dir = node.is_dir;
        let is_expanded = is_dir && self.expanded_dirs.contains(&node.path);
        let is_selected = !is_dir && self.selected_file.as_ref() == Some(&node.path);
        let icon = if is_dir {
            if is_expanded {
                IconName::FolderOpen
            } else {
                IconName::Folder
            }
        } else {
            match node.extension.as_deref() {
                Some("ipynb" | "ochre") => IconName::BookOpen,
                Some("csv" | "tsv" | "parquet") => IconName::ChartPie,
                Some("dit" | "gguf" | "safetensors") => IconName::Bot,
                _ => IconName::FileText,
            }
        };

        let chevron = if is_dir {
            Some(
                Icon::new(if is_expanded {
                    IconName::ChevronDown
                } else {
                    IconName::ChevronRight
                })
                .size(px(11.))
                .text_color(theme.muted_foreground),
            )
        } else {
            None
        };

        let ctx_path = path.clone();
        let ctx_ext = node.extension.clone();
        let shell_entity = cx.entity();

        h_flex()
            .id(("ws-file", idx))
            .w_full()
            .h(px(24.))
            .pl(indent)
            .pr_2()
            .gap_2()
            .items_center()
            .justify_between()
            .rounded(px(5.))
            .when(is_selected, |row| row.bg(theme.list_active))
            .cursor_pointer()
            .hover(|s| s.bg(theme.sidebar_accent))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, window, cx| {
                    if is_dir {
                        if this.expanded_dirs.contains(&path) {
                            this.expanded_dirs.remove(&path);
                        } else {
                            this.expanded_dirs.insert(path.clone());
                        }
                        this.rebuild_visible_file_indices();
                        cx.notify();
                    } else {
                        this.selected_file = Some(path.clone());
                        this.open_file(path.clone(), PaneTarget::Left, window, cx);
                    }
                }),
            )
            .context_menu(move |menu, _, _| {
                if is_dir {
                    let p_nf = ctx_path.clone();
                    let sh_nf = shell_entity.clone();
                    let p_nd = ctx_path.clone();
                    let sh_nd = shell_entity.clone();
                    let p_ren = ctx_path.clone();
                    let sh_ren = shell_entity.clone();
                    let p_mov = ctx_path.clone();
                    let sh_mov = shell_entity.clone();
                    let p_del = ctx_path.clone();
                    let sh_del = shell_entity.clone();
                    return menu
                        .item(
                            PopupMenuItem::new("New File...").on_click(move |_, window, cx| {
                                let p = p_nf.clone();
                                sh_nf.update(cx, |this, cx| {
                                    this.begin_explorer_prompt(
                                        ExplorerPrompt::NewFile(p),
                                        window,
                                        cx,
                                    );
                                });
                            }),
                        )
                        .item(
                            PopupMenuItem::new("New Folder...").on_click(move |_, window, cx| {
                                let p = p_nd.clone();
                                sh_nd.update(cx, |this, cx| {
                                    this.begin_explorer_prompt(
                                        ExplorerPrompt::NewFolder(p),
                                        window,
                                        cx,
                                    );
                                });
                            }),
                        )
                        .separator()
                        .item(
                            PopupMenuItem::new("Rename...").on_click(move |_, window, cx| {
                                let p = p_ren.clone();
                                sh_ren.update(cx, |this, cx| {
                                    this.begin_explorer_prompt(
                                        ExplorerPrompt::Rename(p),
                                        window,
                                        cx,
                                    );
                                });
                            }),
                        )
                        .item(
                            PopupMenuItem::new("Move to...").on_click(move |_, window, cx| {
                                let p = p_mov.clone();
                                sh_mov.update(cx, |this, cx| {
                                    this.begin_explorer_prompt(ExplorerPrompt::Move(p), window, cx);
                                });
                            }),
                        )
                        .item(PopupMenuItem::new("Delete").on_click(move |_, window, cx| {
                            let p = p_del.clone();
                            sh_del.update(cx, |this, cx| {
                                this.delete_workspace_entry(p, window, cx);
                            });
                        }));
                }
                let p_left = ctx_path.clone();
                let sh_left = shell_entity.clone();
                let p_right = ctx_path.clone();
                let sh_right = shell_entity.clone();
                let p_ren = ctx_path.clone();
                let sh_ren = shell_entity.clone();
                let p_mov = ctx_path.clone();
                let sh_mov = shell_entity.clone();
                let p_dup = ctx_path.clone();
                let sh_dup = shell_entity.clone();
                let p_del = ctx_path.clone();
                let sh_del = shell_entity.clone();
                let mut m = menu
                    .item(PopupMenuItem::new("Open").on_click(move |_, window, cx| {
                        let p = p_left.clone();
                        sh_left.update(cx, |this, cx| {
                            this.selected_file = Some(p.clone());
                            this.open_file(p, PaneTarget::Left, window, cx);
                        });
                    }))
                    .item(PopupMenuItem::new("Open in Split Pane").on_click(
                        move |_, window, cx| {
                            let p = p_right.clone();
                            sh_right.update(cx, |this, cx| {
                                this.selected_file = Some(p.clone());
                                this.open_file(p, PaneTarget::Right, window, cx);
                            });
                        },
                    ))
                    .separator()
                    .item(
                        PopupMenuItem::new("Rename...").on_click(move |_, window, cx| {
                            let p = p_ren.clone();
                            sh_ren.update(cx, |this, cx| {
                                this.begin_explorer_prompt(ExplorerPrompt::Rename(p), window, cx);
                            });
                        }),
                    )
                    .item(
                        PopupMenuItem::new("Move to...").on_click(move |_, window, cx| {
                            let p = p_mov.clone();
                            sh_mov.update(cx, |this, cx| {
                                this.begin_explorer_prompt(ExplorerPrompt::Move(p), window, cx);
                            });
                        }),
                    )
                    .item(
                        PopupMenuItem::new("Duplicate").on_click(move |_, window, cx| {
                            let p = p_dup.clone();
                            sh_dup.update(cx, |this, cx| {
                                this.duplicate_workspace_file(p, window, cx);
                            });
                        }),
                    )
                    .item(PopupMenuItem::new("Delete").on_click(move |_, window, cx| {
                        let p = p_del.clone();
                        sh_del.update(cx, |this, cx| {
                            this.delete_workspace_entry(p, window, cx);
                        });
                    }));
                if let Some(ext) = ctx_ext.as_deref()
                    && let Some(lang) = ScriptLanguage::from_extension(ext)
                {
                    let p_nb = ctx_path.clone();
                    let sh_nb = shell_entity.clone();
                    m = m
                        .separator()
                        .item(PopupMenuItem::new("Open as Notebook").on_click(
                            move |_, window, cx| {
                                if let Ok(content) = fs::read_to_string(&p_nb) {
                                    let doc = NotebookDoc::from_percent_script(&content, lang);
                                    let title = p_nb
                                        .file_name()
                                        .map(|n| format!("{} (# %%)", n.to_string_lossy()))
                                        .unwrap_or_else(|| "Script.ipynb".to_string());
                                    let p_owned = p_nb.clone();
                                    sh_nb.update(cx, |this, cx| {
                                        this.open_notebook_doc(
                                            doc,
                                            Some(p_owned),
                                            true,
                                            title,
                                            PaneTarget::Right,
                                            window,
                                            cx,
                                        );
                                    });
                                }
                            },
                        ));
                }
                m
            })
            .child(
                h_flex()
                    .gap(px(5.))
                    .items_center()
                    .min_w_0()
                    .when_some(chevron, |row, chev| row.child(chev))
                    .when(!is_dir, |row| row.child(div().w(px(11.))))
                    .child(Icon::new(icon).size(px(13.)).text_color(if is_dir {
                        palette.ochre_accent
                    } else {
                        theme.muted_foreground
                    }))
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(if is_selected {
                                theme.foreground
                            } else {
                                theme.sidebar_foreground
                            })
                            .truncate()
                            .child(node.name.clone()),
                    ),
            )
            .when_some(node.git_status, |row, st| {
                let color = match st {
                    GitFileStatus::Modified => palette.git_modified,
                    GitFileStatus::Added | GitFileStatus::Renamed => palette.git_added,
                    GitFileStatus::Deleted | GitFileStatus::Conflicted => palette.git_deleted,
                    GitFileStatus::Untracked => palette.git_untracked,
                };
                row.child(
                    div()
                        .font_family(theme.mono_font_family.clone())
                        .text_size(px(11.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(color)
                        .child(st.badge()),
                )
            })
    }

    fn render_search_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let count = self.search_results.len();
        v_flex()
            .size_full()
            .px_2()
            .pt_2()
            .pb_2()
            .gap(px(4.))
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_2()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.foreground)
                            .child("Search"),
                    )
                    .when(count > 0 && !self.search_running, |row| {
                        row.child(
                            div()
                                .font_family(theme.mono_font_family.clone())
                                .text_size(px(10.5))
                                .text_color(theme.muted_foreground.opacity(0.75))
                                .child(format!("{count}")),
                        )
                    }),
            )
            .child(
                v_flex()
                    .w_full()
                    .gap(px(6.))
                    .pb_1()
                    .child(
                        h_flex()
                            .w_full()
                            .gap_1()
                            .items_center()
                            .child(
                                Button::new("search-replace-toggle")
                                    .xsmall()
                                    .ghost()
                                    .icon(if self.search_replace_open {
                                        IconName::ChevronDown
                                    } else {
                                        IconName::ChevronRight
                                    })
                                    .tooltip("Toggle Replace")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.search_replace_open = !this.search_replace_open;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.search_input).xsmall()),
                            )
                            .child(
                                Button::new("search-run-btn")
                                    .xsmall()
                                    .ghost()
                                    .loading(self.search_running)
                                    .icon(IconName::Search)
                                    .tooltip("Search Workspace (Enter)")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.run_workspace_search(window, cx);
                                    })),
                            ),
                    )
                    .child(
                        h_flex()
                            .w_full()
                            .pl(px(22.))
                            .gap_1()
                            .items_center()
                            .justify_between()
                            .child(
                                h_flex()
                                    .gap(px(2.))
                                    .items_center()
                                    .child({
                                        let btn = Button::new("search-regex-toggle")
                                            .xsmall()
                                            .compact()
                                            .label(".*")
                                            .tooltip("Use Regular Expression");
                                        let btn = if self.search_use_regex {
                                            btn.primary()
                                        } else {
                                            btn.ghost()
                                        };
                                        btn.on_click(cx.listener(|this, _, window, cx| {
                                            this.search_use_regex = !this.search_use_regex;
                                            if !this.search_input.read(cx).value().trim().is_empty()
                                            {
                                                this.run_workspace_search(window, cx);
                                            } else {
                                                cx.notify();
                                            }
                                        }))
                                    })
                                    .child({
                                        let btn = Button::new("search-word-toggle")
                                            .xsmall()
                                            .compact()
                                            .label("Ab")
                                            .tooltip("Match Whole Word");
                                        let btn = if self.search_whole_word {
                                            btn.primary()
                                        } else {
                                            btn.ghost()
                                        };
                                        btn.on_click(cx.listener(|this, _, window, cx| {
                                            this.search_whole_word = !this.search_whole_word;
                                            if !this.search_input.read(cx).value().trim().is_empty()
                                            {
                                                this.run_workspace_search(window, cx);
                                            } else {
                                                cx.notify();
                                            }
                                        }))
                                    })
                                    .child({
                                        let btn = Button::new("search-case-toggle")
                                            .xsmall()
                                            .compact()
                                            .label("Aa")
                                            .tooltip("Toggle Case Sensitive");
                                        let btn = if self.search_case_sensitive {
                                            btn.primary()
                                        } else {
                                            btn.ghost()
                                        };
                                        btn.on_click(cx.listener(|this, _, window, cx| {
                                            this.search_case_sensitive =
                                                !this.search_case_sensitive;
                                            if !this.search_input.read(cx).value().trim().is_empty()
                                            {
                                                this.run_workspace_search(window, cx);
                                            } else {
                                                cx.notify();
                                            }
                                        }))
                                    }),
                            )
                            .child({
                                let btn = Button::new("search-filters-toggle")
                                    .xsmall()
                                    .compact()
                                    .label("Globs")
                                    .tooltip("Include / Exclude file globs");
                                let btn = if self.search_filters_open {
                                    btn.primary()
                                } else {
                                    btn.ghost()
                                };
                                btn.on_click(cx.listener(|this, _, _, cx| {
                                    this.search_filters_open = !this.search_filters_open;
                                    cx.notify();
                                }))
                            }),
                    )
                    .when(self.search_replace_open, |col| {
                        col.child(
                            h_flex()
                                .w_full()
                                .pl(px(22.))
                                .gap_1()
                                .items_center()
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .child(Input::new(&self.search_replace_input).xsmall()),
                                )
                                .child(
                                    Button::new("search-replace-all-btn")
                                        .xsmall()
                                        .ghost()
                                        .icon(LucideIcon::Replace)
                                        .label("All")
                                        .loading(self.search_replace_running)
                                        .tooltip("Replace All in Workspace")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.run_workspace_replace(window, cx);
                                        })),
                                ),
                        )
                    })
                    .when(self.search_filters_open, |col| {
                        col.child(
                            v_flex()
                                .w_full()
                                .pl(px(22.))
                                .gap(px(6.))
                                .child(
                                    v_flex()
                                        .gap(px(2.))
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(theme.muted_foreground)
                                                .child("Include"),
                                        )
                                        .child(Input::new(&self.search_include_input).xsmall()),
                                )
                                .child(
                                    v_flex()
                                        .gap(px(2.))
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(theme.muted_foreground)
                                                .child("Exclude"),
                                        )
                                        .child(Input::new(&self.search_exclude_input).xsmall()),
                                ),
                        )
                    })
                    .when_some(self.search_error.as_ref(), |col, err| {
                        col.child(
                            div()
                                .w_full()
                                .px_2()
                                .py(px(4.))
                                .rounded(px(5.))
                                .bg(palette.badge_err_bg)
                                .text_size(px(11.))
                                .text_color(palette.badge_err_fg)
                                .child(err.clone()),
                        )
                    }),
            )
            .child({
                if self.search_running {
                    div()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .px_2()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("Searching…")
                        .into_any_element()
                } else if self.search_results.is_empty() {
                    let trimmed = self.search_input.read(cx).value().trim().to_string();
                    let searched_current =
                        !trimmed.is_empty() && self.search_executed_query == trimmed;
                    div()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .px_2()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(if searched_current {
                            "No matches in workspace."
                        } else if !trimmed.is_empty() {
                            "Press Enter to search."
                        } else {
                            "Type to search across files."
                        })
                        .into_any_element()
                } else {
                    let theme_for_search = theme.clone();
                    let palette_for_search = *palette;
                    div()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .relative()
                        .child(
                            uniform_list(
                                "ws-search-list",
                                count,
                                cx.processor(move |this, range: std::ops::Range<usize>, _, cx| {
                                    range
                                        .filter_map(|idx| {
                                            let m = this.search_results.get(idx)?;
                                            let target_path = m.path.clone();
                                            let line = m.line;
                                            let col = m.column;
                                            let snippet = m.line_text.trim().to_string();
                                            let loc = format!("{}:{}", m.relative_path, m.line);
                                            Some(
                                                v_flex()
                                                    .id(("search-hit", idx))
                                                    .w_full()
                                                    .h(px(40.))
                                                    .px_2()
                                                    .py(px(4.))
                                                    .gap(px(1.))
                                                    .justify_center()
                                                    .rounded(px(5.))
                                                    .cursor_pointer()
                                                    .hover(|s| {
                                                        s.bg(theme_for_search.sidebar_accent)
                                                    })
                                                    .on_click(cx.listener(
                                                        move |this, _, window, cx| {
                                                            this.open_file_at_location(
                                                                target_path.clone(),
                                                                line,
                                                                col,
                                                                window,
                                                                cx,
                                                            );
                                                        },
                                                    ))
                                                    .child(
                                                        div()
                                                            .text_size(px(11.))
                                                            .text_color(
                                                                palette_for_search.ochre_accent,
                                                            )
                                                            .truncate()
                                                            .child(loc),
                                                    )
                                                    .child(
                                                        div()
                                                            .font_family(
                                                                theme_for_search
                                                                    .mono_font_family
                                                                    .clone(),
                                                            )
                                                            .text_size(px(11.))
                                                            .text_color(theme_for_search.foreground)
                                                            .truncate()
                                                            .child(snippet),
                                                    )
                                                    .into_any_element(),
                                            )
                                        })
                                        .collect()
                                }),
                            )
                            .size_full()
                            .track_scroll(&self.search_scroll_handle),
                        )
                        .vertical_scrollbar(&self.search_scroll_handle)
                        .into_any_element()
                }
            })
    }

    fn render_git_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let is_dark = theme.is_dark();
        let staged_entries: Vec<(usize, &crate::ide_tools::GitChangeEntry)> = self
            .git_snapshot
            .changes
            .iter()
            .enumerate()
            .filter(|(_, e)| e.staged.is_some())
            .collect();
        let unstaged_entries: Vec<(usize, &crate::ide_tools::GitChangeEntry)> = self
            .git_snapshot
            .changes
            .iter()
            .enumerate()
            .filter(|(_, e)| e.unstaged.is_some())
            .collect();
        let graph_layout = compute_git_graph_layout(&self.git_snapshot.recent_commits);
        let graph_lane_count = graph_layout.max_lanes.clamp(1, 6);
        let graph_col_w = (graph_lane_count as f32) * 12.0 + 10.0;
        let branch_label = if self.git_snapshot.branch.is_empty() {
            "HEAD".to_string()
        } else {
            self.git_snapshot.branch.clone()
        };

        v_flex()
            .size_full()
            .px_2()
            .pt_2()
            .pb_2()
            .gap(px(4.))
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_2()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.foreground)
                            .child("Source Control"),
                    )
                    .child(
                        h_flex()
                            .gap(px(1.))
                            .items_center()
                            .when(self.git_snapshot.is_repo, |row| {
                                row.child(
                                    Button::new("git-pull-btn")
                                        .xsmall()
                                        .ghost()
                                        .icon(LucideIcon::Download)
                                        .disabled(self.git_remote_running)
                                        .tooltip("Pull")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.run_git_remote_op(GitRemoteOp::Pull, window, cx);
                                        })),
                                )
                                .child(
                                    Button::new("git-push-btn")
                                        .xsmall()
                                        .ghost()
                                        .icon(LucideIcon::Upload)
                                        .disabled(self.git_remote_running)
                                        .tooltip("Push")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.run_git_remote_op(GitRemoteOp::Push, window, cx);
                                        })),
                                )
                                .child(
                                    Button::new("git-fetch-btn")
                                        .xsmall()
                                        .ghost()
                                        .icon(IconName::RefreshCw)
                                        .disabled(self.git_remote_running)
                                        .tooltip("Fetch & Refresh")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.run_git_remote_op(GitRemoteOp::Fetch, window, cx);
                                            this.refresh_git_status(window, cx);
                                        })),
                                )
                            })
                            .when(!self.git_snapshot.is_repo, |row| {
                                row.child(
                                    Button::new("git-refresh")
                                        .xsmall()
                                        .ghost()
                                        .icon(IconName::RefreshCw)
                                        .tooltip("Refresh")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.refresh_git_status(window, cx);
                                        })),
                                )
                            }),
                    ),
            )
            .when(!self.git_snapshot.is_repo, |col| {
                col.child(
                    div()
                        .px_2()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("Not a Git repository."),
                )
            })
            .when(self.git_snapshot.is_repo, |col| {
                col.child(
                    h_flex()
                        .w_full()
                        .px_1()
                        .justify_between()
                        .items_center()
                        .child(
                            h_flex()
                                .gap(px(2.))
                                .items_center()
                                .min_w_0()
                                .child(
                                    Button::new("git-branch-toggle")
                                        .xsmall()
                                        .ghost()
                                        .icon(LucideIcon::GitBranch)
                                        .label(branch_label)
                                        .tooltip("Switch Branch")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.git_branches_open = !this.git_branches_open;
                                            cx.notify();
                                        })),
                                )
                                .child(
                                    Button::new("git-new-branch-toggle")
                                        .xsmall()
                                        .ghost()
                                        .icon(IconName::Plus)
                                        .tooltip("New Branch")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.git_new_branch_open = !this.git_new_branch_open;
                                            if this.git_new_branch_open {
                                                let f = this
                                                    .git_new_branch_input
                                                    .read(cx)
                                                    .focus_handle(cx)
                                                    .clone();
                                                f.focus(window, cx);
                                            }
                                            cx.notify();
                                        })),
                                ),
                        )
                        .child(
                            Button::new("git-stash-push")
                                .xsmall()
                                .ghost()
                                .icon(LucideIcon::Archive)
                                .tooltip("Stash changes")
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.stash_git_push(window, cx);
                                })),
                        ),
                )
                .when(self.git_new_branch_open, |col| {
                    col.child(
                        h_flex()
                            .w_full()
                            .px_1()
                            .gap_1()
                            .items_center()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.git_new_branch_input).xsmall()),
                            )
                            .child(
                                Button::new("git-create-branch-confirm")
                                    .xsmall()
                                    .ghost()
                                    .label("Create")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.create_git_branch(window, cx);
                                    })),
                            ),
                    )
                })
                .when(self.git_branches_open, |col| {
                    col.child(
                        v_flex()
                            .w_full()
                            .max_h(px(120.))
                            .p(px(2.))
                            .rounded(px(6.))
                            .overflow_y_scrollbar()
                            .bg(palette.surface_card)
                            .children(self.git_snapshot.branches.iter().enumerate().map(
                                |(idx, br)| {
                                    let bname = br.name.clone();
                                    let is_cur = br.is_current;
                                    h_flex()
                                        .id(("git-branch-item", idx))
                                        .w_full()
                                        .h(px(24.))
                                        .px_2()
                                        .gap_2()
                                        .items_center()
                                        .rounded(px(4.))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(theme.sidebar_accent))
                                        .when(is_cur, |r| r.bg(theme.list_active))
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            if !is_cur {
                                                this.checkout_git_branch(bname.clone(), window, cx);
                                            }
                                        }))
                                        .child(
                                            Icon::new(if is_cur {
                                                LucideIcon::Check
                                            } else {
                                                LucideIcon::GitBranch
                                            })
                                            .size(px(11.))
                                            .text_color(if is_cur {
                                                palette.ochre_accent
                                            } else {
                                                theme.muted_foreground
                                            }),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.5))
                                                .text_color(theme.foreground)
                                                .truncate()
                                                .child(br.name.clone()),
                                        )
                                },
                            )),
                    )
                })
                .child(
                    h_flex()
                        .w_full()
                        .px_1()
                        .pb_1()
                        .gap_1()
                        .items_center()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(Input::new(&self.git_commit_input).xsmall()),
                        )
                        .child(
                            Button::new("git-commit-btn")
                                .xsmall()
                                .primary()
                                .label("Commit")
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.commit_git_changes(window, cx);
                                })),
                        ),
                )
                .child(
                    v_flex()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .gap(px(2.))
                        .overflow_y_scrollbar()
                        .when(
                            staged_entries.is_empty() && unstaged_entries.is_empty(),
                            |list| {
                                list.child(
                                    div()
                                        .px_2()
                                        .py_1()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("Working tree clean"),
                                )
                            },
                        )
                        .when(!staged_entries.is_empty(), |list| {
                            list.child(
                                h_flex()
                                    .w_full()
                                    .h(px(24.))
                                    .px_2()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.muted_foreground)
                                            .child("Staged"),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground.opacity(0.75))
                                            .child(format!("{}", staged_entries.len())),
                                    ),
                            )
                            .children(staged_entries.into_iter().map(|(idx, entry)| {
                                let rel = entry.relative_path.clone();
                                let rel_diff = rel.clone();
                                let rel_unstage = rel.clone();
                                let code = entry.staged.unwrap_or('M');
                                let code_color = match code {
                                    'A' | 'R' | 'C' => palette.git_added,
                                    'D' => palette.git_deleted,
                                    _ => palette.git_modified,
                                };
                                let is_selected = self
                                    .git_selected_diff
                                    .as_ref()
                                    .is_some_and(|(p, st, _)| p == &rel && *st);
                                h_flex()
                                    .id(("git-staged", idx))
                                    .w_full()
                                    .h(px(24.))
                                    .px_2()
                                    .gap_1()
                                    .items_center()
                                    .justify_between()
                                    .rounded(px(5.))
                                    .when(is_selected, |r| r.bg(theme.list_active))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.sidebar_accent))
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.select_git_diff(rel_diff.clone(), true, cx);
                                    }))
                                    .child(
                                        h_flex()
                                            .gap_1()
                                            .items_center()
                                            .flex_1()
                                            .min_w_0()
                                            .child(
                                                div()
                                                    .w(px(12.))
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_size(px(11.))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(code_color)
                                                    .child(code.to_string()),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.5))
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(rel),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                                cx.stop_propagation();
                                            })
                                            .child(
                                                Button::new(("git-unstage", idx))
                                                    .xsmall()
                                                    .compact()
                                                    .ghost()
                                                    .icon(IconName::Minus)
                                                    .tooltip("Unstage")
                                                    .on_click(cx.listener(
                                                        move |this, _, window, cx| {
                                                            this.unstage_git_file(
                                                                rel_unstage.clone(),
                                                                window,
                                                                cx,
                                                            );
                                                        },
                                                    )),
                                            ),
                                    )
                            }))
                        })
                        .when(!unstaged_entries.is_empty(), |list| {
                            list.child(
                                h_flex()
                                    .w_full()
                                    .h(px(24.))
                                    .px_2()
                                    .mt_1()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.muted_foreground)
                                            .child("Changes"),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground.opacity(0.75))
                                            .child(format!("{}", unstaged_entries.len())),
                                    ),
                            )
                            .children(
                                unstaged_entries.into_iter().map(|(idx, entry)| {
                                    let rel = entry.relative_path.clone();
                                    let rel_diff = rel.clone();
                                    let rel_stage = rel.clone();
                                    let rel_discard = rel.clone();
                                    let code = entry.unstaged.unwrap_or('M');
                                    let code_color = match code {
                                        '?' => palette.git_untracked,
                                        'D' => palette.git_deleted,
                                        _ => palette.git_modified,
                                    };
                                    let is_selected = self
                                        .git_selected_diff
                                        .as_ref()
                                        .is_some_and(|(p, st, _)| p == &rel && !*st);
                                    h_flex()
                                        .id(("git-change", idx))
                                        .w_full()
                                        .h(px(24.))
                                        .px_2()
                                        .gap_1()
                                        .items_center()
                                        .justify_between()
                                        .rounded(px(5.))
                                        .when(is_selected, |r| r.bg(theme.list_active))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(theme.sidebar_accent))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.select_git_diff(rel_diff.clone(), false, cx);
                                        }))
                                        .child(
                                            h_flex()
                                                .gap_1()
                                                .items_center()
                                                .flex_1()
                                                .min_w_0()
                                                .child(
                                                    div()
                                                        .w(px(12.))
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_size(px(11.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(code_color)
                                                        .child(code.to_string()),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.5))
                                                        .text_color(theme.foreground)
                                                        .truncate()
                                                        .child(rel),
                                                ),
                                        )
                                        .child(
                                            h_flex()
                                                .gap(px(1.))
                                                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                                    cx.stop_propagation();
                                                })
                                                .child(
                                                    Button::new(("git-discard", idx))
                                                        .xsmall()
                                                        .compact()
                                                        .ghost()
                                                        .icon(IconName::Undo2)
                                                        .tooltip("Discard Changes")
                                                        .on_click(cx.listener(
                                                            move |this, _, window, cx| {
                                                                this.discard_git_file(
                                                                    rel_discard.clone(),
                                                                    window,
                                                                    cx,
                                                                );
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new(("git-stage", idx))
                                                        .xsmall()
                                                        .compact()
                                                        .ghost()
                                                        .icon(IconName::Plus)
                                                        .tooltip("Stage")
                                                        .on_click(cx.listener(
                                                            move |this, _, window, cx| {
                                                                this.stage_git_file(
                                                                    rel_stage.clone(),
                                                                    window,
                                                                    cx,
                                                                );
                                                            },
                                                        )),
                                                ),
                                        )
                                }),
                            )
                        })
                        .when(!self.git_snapshot.stashes.is_empty(), |list| {
                            list.child(
                                h_flex()
                                    .w_full()
                                    .h(px(24.))
                                    .px_2()
                                    .mt_1()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.muted_foreground)
                                            .child("Stashes"),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground.opacity(0.75))
                                            .child(format!("{}", self.git_snapshot.stashes.len())),
                                    ),
                            )
                            .children(
                                self.git_snapshot.stashes.iter().map(|st| {
                                    let st_idx = st.index;
                                    h_flex()
                                        .id(("git-stash", st_idx))
                                        .w_full()
                                        .h(px(24.))
                                        .px_2()
                                        .gap_1()
                                        .items_center()
                                        .justify_between()
                                        .rounded(px(5.))
                                        .hover(|s| s.bg(theme.sidebar_accent))
                                        .child(
                                            h_flex()
                                                .gap_1()
                                                .items_center()
                                                .flex_1()
                                                .min_w_0()
                                                .child(
                                                    div()
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_size(px(10.))
                                                        .text_color(palette.ochre_accent)
                                                        .child(st.reference.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.))
                                                        .text_color(theme.foreground)
                                                        .truncate()
                                                        .child(st.message.clone()),
                                                ),
                                        )
                                        .child(
                                            Button::new(("git-stash-pop", st_idx))
                                                .xsmall()
                                                .compact()
                                                .ghost()
                                                .label("Pop")
                                                .tooltip("Pop this stash")
                                                .on_click(cx.listener(
                                                    move |this, _, window, cx| {
                                                        this.stash_git_pop(st_idx, window, cx);
                                                    },
                                                )),
                                        )
                                }),
                            )
                        })
                        .when(!self.git_snapshot.recent_commits.is_empty(), |list| {
                            let commits = &self.git_snapshot.recent_commits;
                            let surface_bg = theme.sidebar;
                            list.child(
                                h_flex()
                                    .w_full()
                                    .h(px(24.))
                                    .px_2()
                                    .mt_2()
                                    .justify_between()
                                    .items_center()
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::MEDIUM)
                                            .text_color(theme.muted_foreground)
                                            .child("Graph"),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground.opacity(0.75))
                                            .child(format!("{}", commits.len())),
                                    ),
                            )
                            .children(
                                commits.iter().zip(graph_layout.rows).enumerate().map(
                                    |(idx, (c, row))| {
                                        let ref_badge = short_git_ref_label(&c.refs);
                                        let lane_color =
                                            git_graph_lane_color(row.color_idx, is_dark);
                                        let msg_color = if row.is_merge {
                                            theme.muted_foreground
                                        } else {
                                            theme.foreground
                                        };
                                        h_flex()
                                            .id(("git-commit-row", idx))
                                            .w_full()
                                            .h(px(26.))
                                            .pr_2()
                                            .gap(px(4.))
                                            .items_center()
                                            .rounded(px(5.))
                                            .hover(|s| s.bg(theme.sidebar_accent))
                                            .child(render_git_graph_cell(
                                                row,
                                                graph_col_w,
                                                26.0,
                                                is_dark,
                                                surface_bg,
                                            ))
                                            .child(
                                                h_flex()
                                                    .flex_1()
                                                    .min_w_0()
                                                    .gap(px(5.))
                                                    .items_center()
                                                    .when_some(ref_badge, |r, badge| {
                                                        r.child(
                                                            div()
                                                                .px(px(4.))
                                                                .py(px(1.))
                                                                .rounded(px(3.))
                                                                .bg(lane_color.opacity(0.18))
                                                                .text_size(px(10.))
                                                                .font_weight(FontWeight::MEDIUM)
                                                                .text_color(lane_color)
                                                                .child(badge),
                                                        )
                                                    })
                                                    .child(
                                                        div()
                                                            .flex_1()
                                                            .min_w_0()
                                                            .text_size(px(11.5))
                                                            .text_color(msg_color)
                                                            .truncate()
                                                            .child(c.message.clone()),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_size(px(10.))
                                                    .text_color(theme.muted_foreground.opacity(0.7))
                                                    .child(c.short_hash.clone()),
                                            )
                                    },
                                ),
                            )
                        }),
                )
                .when_some(
                    self.git_selected_diff.as_ref(),
                    |col, (rel, staged, diff)| {
                        let stage_label = if *staged { "staged" } else { "unstaged" };
                        let diff_lines: Vec<String> =
                            diff.lines().take(200).map(str::to_string).collect();
                        col.child(
                            v_flex()
                                .w_full()
                                .h(px(200.))
                                .border_t_1()
                                .border_color(theme.border)
                                .bg(palette.surface_card)
                                .child(
                                    h_flex()
                                        .w_full()
                                        .h(px(24.))
                                        .px_2()
                                        .justify_between()
                                        .items_center()
                                        .border_b_1()
                                        .border_color(theme.border)
                                        .child(
                                            div()
                                                .text_size(px(10.5))
                                                .text_color(theme.muted_foreground)
                                                .truncate()
                                                .child(format!("{rel} ({stage_label})")),
                                        )
                                        .child(
                                            Button::new("git-diff-close")
                                                .xsmall()
                                                .compact()
                                                .ghost()
                                                .icon(IconName::Close)
                                                .tooltip("Close Diff")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.git_selected_diff = None;
                                                    cx.notify();
                                                })),
                                        ),
                                )
                                .child(
                                    v_flex()
                                        .flex_1()
                                        .min_h_0()
                                        .w_full()
                                        .p_1()
                                        .overflow_y_scrollbar()
                                        .font_family(theme.mono_font_family.clone())
                                        .text_size(px(10.5))
                                        .when(diff_lines.is_empty(), |box_el| {
                                            box_el.child(
                                                div()
                                                    .px_1()
                                                    .text_color(theme.muted_foreground)
                                                    .child("(no diff output)"),
                                            )
                                        })
                                        .children(diff_lines.into_iter().map(|line| {
                                            let color = if line.starts_with("@@") {
                                                palette.ochre_accent
                                            } else if line.starts_with("+++")
                                                || line.starts_with("---")
                                                || line.starts_with("diff ")
                                                || line.starts_with("index ")
                                                || line.starts_with("new file ")
                                            {
                                                theme.muted_foreground
                                            } else if line.starts_with('+') {
                                                palette.git_added
                                            } else if line.starts_with('-') {
                                                palette.git_deleted
                                            } else {
                                                theme.foreground
                                            };
                                            div().px_1().text_color(color).child(line)
                                        })),
                                ),
                        )
                    },
                )
            })
    }

    fn render_compute_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let workspace_name = self
            .workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace")
            .to_string();
        let running_count = self.kernels.iter().filter(|k| k.session.is_some()).count();
        let remote_active_count = self.ssh_tunnels.iter().filter(|t| t.is_running).count()
            + self.jobs.iter().filter(|j| !j.status.is_terminal()).count()
            + usize::from(matches!(
                self.colab_state,
                ColabConnectionState::Connected { .. }
            ));
        let remote_open = self.compute_remote_open || remote_active_count > 0;

        v_flex()
            .size_full()
            .px_2()
            .pt_2()
            .pb_3()
            .gap(px(2.))
            .overflow_y_scrollbar()
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_2()
                    .justify_between()
                    .items_center()
                    .child(
                        h_flex()
                            .gap(px(6.))
                            .items_center()
                            .min_w_0()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.foreground)
                                    .child("Kernels"),
                            )
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(10.5))
                                    .text_color(theme.muted_foreground.opacity(0.75))
                                    .truncate()
                                    .child(if running_count > 0 {
                                        format!("{workspace_name} · {running_count} active")
                                    } else {
                                        workspace_name
                                    }),
                            ),
                    )
                    .child(
                        Button::new("compute-scan-kernels")
                            .xsmall()
                            .ghost()
                            .icon(IconName::RefreshCw)
                            .tooltip("Rescan Kernels")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.discover_kernels(window, cx);
                            })),
                    ),
            )
            .children(
                self.workspace_python_envs
                    .iter()
                    .filter(|env| !env.has_ipykernel)
                    .enumerate()
                    .map(|(env_idx, env)| {
                        let installing = self
                            .installing_ipykernel_env
                            .as_ref()
                            .is_some_and(|p| p == &env.env_dir);
                        let env_clone = env.clone();
                        let rel_python =
                            shorten_path_for_display(&env.python_exe, &self.workspace_root);
                        h_flex()
                            .w_full()
                            .px_2()
                            .py(px(6.))
                            .gap_2()
                            .justify_between()
                            .items_center()
                            .rounded(px(5.))
                            .hover(|s| s.bg(theme.sidebar_accent))
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .flex_1()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .w(px(6.))
                                            .h(px(6.))
                                            .rounded(px(3.))
                                            .bg(palette.badge_warn_fg),
                                    )
                                    .child(
                                        v_flex()
                                            .flex_1()
                                            .min_w_0()
                                            .gap(px(1.))
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(format!(
                                                        "Python 3 ({}: {})",
                                                        env.kind, env.label
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(11.))
                                                    .text_color(theme.muted_foreground)
                                                    .truncate()
                                                    .child(format!(
                                                        "missing ipykernel · {rel_python}"
                                                    )),
                                            ),
                                    ),
                            )
                            .child(
                                Button::new(("k-install-ipykernel", env_idx))
                                    .xsmall()
                                    .ghost()
                                    .disabled(installing)
                                    .label(if installing {
                                        "Installing…"
                                    } else {
                                        "Install"
                                    })
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.install_ipykernel_for_env(
                                            env_clone.clone(),
                                            window,
                                            cx,
                                        );
                                    })),
                            )
                    }),
            )
            .when(
                self.kernels.is_empty()
                    && self
                        .workspace_python_envs
                        .iter()
                        .all(|env| env.has_ipykernel),
                |col| {
                    col.child(
                        div()
                            .px_2()
                            .py_2()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child("No local kernels detected."),
                    )
                },
            )
            .children(self.kernels.iter().enumerate().map(|(idx, k)| {
                let running = k.session.is_some();
                let is_local = k
                    .spec
                    .as_ref()
                    .is_some_and(|s| is_spec_in_workspace(s, &self.workspace_root));
                let endpoint = k.endpoint_label.as_deref().unwrap_or("local");
                let lang = k.language.label();
                let subtitle = if is_local {
                    format!("local · {endpoint}")
                } else if k
                    .display_name
                    .to_ascii_lowercase()
                    .contains(&lang.to_ascii_lowercase())
                {
                    endpoint.to_string()
                } else {
                    format!("{lang} · {endpoint}")
                };

                h_flex()
                    .w_full()
                    .px_2()
                    .py(px(6.))
                    .gap_2()
                    .justify_between()
                    .items_center()
                    .rounded(px(5.))
                    .hover(|s| s.bg(theme.sidebar_accent))
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .flex_1()
                            .min_w_0()
                            .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(if running {
                                palette.badge_ok_fg
                            } else if is_local {
                                theme.primary.opacity(0.85)
                            } else {
                                theme.muted_foreground.opacity(0.55)
                            }))
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_w_0()
                                    .gap(px(1.))
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(if running {
                                                FontWeight::MEDIUM
                                            } else {
                                                FontWeight::NORMAL
                                            })
                                            .text_color(theme.foreground)
                                            .truncate()
                                            .child(k.display_name.clone()),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .truncate()
                                            .child(subtitle),
                                    ),
                            ),
                    )
                    .when(running, |r| {
                        r.child(
                            div()
                                .px_1()
                                .font_family(theme.mono_font_family.clone())
                                .text_size(px(10.5))
                                .text_color(palette.badge_ok_fg)
                                .child("Active"),
                        )
                    })
                    .when(!running && k.spec.is_some(), |r| {
                        r.child(
                            Button::new(("k-start", idx))
                                .xsmall()
                                .ghost()
                                .label("Start")
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.start_kernel_at(idx, window, cx);
                                })),
                        )
                    })
            }))
            .child(
                h_flex()
                    .id("compute-remote-toggle")
                    .w_full()
                    .mt_2()
                    .h(px(28.))
                    .px_2()
                    .justify_between()
                    .items_center()
                    .rounded(px(5.))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme.sidebar_accent))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.compute_remote_open = !this.compute_remote_open;
                        cx.notify();
                    }))
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .min_w_0()
                            .child(
                                Icon::new(if remote_open {
                                    IconName::ChevronDown
                                } else {
                                    IconName::ChevronRight
                                })
                                .size(px(12.))
                                .text_color(theme.muted_foreground),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(theme.muted_foreground)
                                    .child("Remote & Cloud"),
                            ),
                    )
                    .when(remote_active_count > 0, |row| {
                        row.child(
                            div()
                                .font_family(theme.mono_font_family.clone())
                                .text_size(px(10.5))
                                .text_color(palette.badge_ok_fg)
                                .child(format!("{remote_active_count}")),
                        )
                    }),
            )
            .when(remote_open, |col| {
                col.child(
                    v_flex()
                        .w_full()
                        .pl(px(12.))
                        .pr_1()
                        .pt_1()
                        .gap_2()
                        // Google Colab
                        .child(
                            h_flex()
                                .w_full()
                                .px_2()
                                .py(px(4.))
                                .justify_between()
                                .items_center()
                                .rounded(px(5.))
                                .child(
                                    v_flex()
                                        .min_w_0()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.foreground)
                                                .child("Google Colab"),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.))
                                                .text_color(theme.muted_foreground)
                                                .truncate()
                                                .child(self.colab_status.clone()),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .gap(px(2.))
                                        .child(
                                            Button::new("colab-t4")
                                                .xsmall()
                                                .ghost()
                                                .label("T4")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.assign_colab_runtime(
                                                        Accelerator::GpuT4x2,
                                                        window,
                                                        cx,
                                                    );
                                                })),
                                        )
                                        .child(
                                            Button::new("colab-a100")
                                                .xsmall()
                                                .ghost()
                                                .label("A100")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.assign_colab_runtime(
                                                        Accelerator::GpuA100,
                                                        window,
                                                        cx,
                                                    );
                                                })),
                                        ),
                                ),
                        )
                        // SSH GPU Tunnels
                        .child(
                            v_flex()
                                .w_full()
                                .gap(px(2.))
                                .child(
                                    h_flex()
                                        .w_full()
                                        .px_2()
                                        .justify_between()
                                        .items_center()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.foreground)
                                                .child("SSH Tunnels"),
                                        )
                                        .when(self.ssh_tunnels.is_empty(), |row| {
                                            row.child(
                                                Button::new("ssh-open-settings")
                                                    .xsmall()
                                                    .ghost()
                                                    .label("Configure")
                                                    .on_click(cx.listener(
                                                        |this, _, window, cx| {
                                                            this.open_settings_tab(window, cx);
                                                        },
                                                    )),
                                            )
                                        }),
                                )
                                .children(self.ssh_tunnels.iter().enumerate().map(|(idx, t)| {
                                    h_flex()
                                        .w_full()
                                        .px_2()
                                        .py(px(4.))
                                        .justify_between()
                                        .items_center()
                                        .rounded(px(5.))
                                        .hover(|s| s.bg(theme.sidebar_accent))
                                        .child(
                                            v_flex()
                                                .min_w_0()
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .text_color(theme.foreground)
                                                        .truncate()
                                                        .child(t.profile.name.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(11.))
                                                        .text_color(theme.muted_foreground)
                                                        .truncate()
                                                        .child(t.status_message.clone()),
                                                ),
                                        )
                                        .child(
                                            Button::new(("ssh-conn", idx))
                                                .xsmall()
                                                .ghost()
                                                .label(if t.is_running {
                                                    "Active"
                                                } else {
                                                    "Connect"
                                                })
                                                .on_click(cx.listener(
                                                    move |this, _, window, cx| {
                                                        this.connect_ssh_tunnel(idx, window, cx);
                                                    },
                                                )),
                                        )
                                })),
                        )
                        // Kaggle Overnight
                        .child(
                            v_flex()
                                .w_full()
                                .gap(px(2.))
                                .child(
                                    h_flex()
                                        .w_full()
                                        .px_2()
                                        .justify_between()
                                        .items_center()
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.foreground)
                                                .child("Kaggle Overnight"),
                                        )
                                        .child(
                                            Button::new("kaggle-poll")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::RefreshCw)
                                                .tooltip("Poll Kaggle Jobs")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.poll_kaggle_jobs(window, cx);
                                                })),
                                        ),
                                )
                                .when(self.jobs.is_empty(), |c| {
                                    c.child(
                                        div()
                                            .px_2()
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .child("No jobs yet"),
                                    )
                                })
                                .children(self.jobs.iter().enumerate().map(|(idx, job)| {
                                    let job_logs = job.clone();
                                    let job_pull = job.clone();
                                    let job_chain = job.clone();
                                    let job_cancel = job.clone();
                                    v_flex()
                                        .w_full()
                                        .px_2()
                                        .py(px(5.))
                                        .gap_1()
                                        .rounded(px(5.))
                                        .hover(|s| s.bg(theme.sidebar_accent))
                                        .child(
                                            h_flex()
                                                .w_full()
                                                .justify_between()
                                                .items_center()
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_weight(FontWeight::MEDIUM)
                                                        .text_color(theme.foreground)
                                                        .truncate()
                                                        .child(job.title.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .text_size(px(10.5))
                                                        .text_color(palette.badge_info_fg)
                                                        .child(job_status_label(job.status)),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(11.))
                                                .text_color(theme.muted_foreground)
                                                .truncate()
                                                .child(format!(
                                                    "{} · {}",
                                                    job.remote_ref,
                                                    job.accelerator.label()
                                                )),
                                        )
                                        .child(
                                            h_flex()
                                                .flex_wrap()
                                                .gap(px(2.))
                                                .child(
                                                    Button::new(("job-pull", idx))
                                                        .xsmall()
                                                        .ghost()
                                                        .label("Pull")
                                                        .on_click(cx.listener(
                                                            move |this, _, window, cx| {
                                                                this.pull_job_artifacts(
                                                                    job_pull.clone(),
                                                                    window,
                                                                    cx,
                                                                );
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new(("job-logs", idx))
                                                        .xsmall()
                                                        .ghost()
                                                        .label("Logs")
                                                        .on_click(cx.listener(
                                                            move |this, _, window, cx| {
                                                                this.fetch_job_logs(
                                                                    job_logs.clone(),
                                                                    window,
                                                                    cx,
                                                                );
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new(("job-chain", idx))
                                                        .xsmall()
                                                        .ghost()
                                                        .label("Chain")
                                                        .on_click(cx.listener(
                                                            move |this, _, window, cx| {
                                                                this.chain_resume_job(
                                                                    job_chain.clone(),
                                                                    window,
                                                                    cx,
                                                                );
                                                            },
                                                        )),
                                                )
                                                .when(!job.status.is_terminal(), |r| {
                                                    r.child(
                                                        Button::new(("job-cancel", idx))
                                                            .xsmall()
                                                            .ghost()
                                                            .label("Cancel")
                                                            .on_click(cx.listener(
                                                                move |this, _, window, cx| {
                                                                    this.cancel_job(
                                                                        job_cancel.clone(),
                                                                        window,
                                                                        cx,
                                                                    );
                                                                },
                                                            )),
                                                    )
                                                }),
                                        )
                                })),
                        ),
                )
            })
    }

    fn render_models_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let count = self.workspace_scan.model_files.len();
        v_flex()
            .size_full()
            .px_2()
            .pt_2()
            .pb_3()
            .gap(px(2.))
            .overflow_y_scrollbar()
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_2()
                    .justify_between()
                    .items_center()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(theme.foreground)
                            .child("Models"),
                    )
                    .when(count > 0, |row| {
                        row.child(
                            div()
                                .font_family(theme.mono_font_family.clone())
                                .text_size(px(10.5))
                                .text_color(theme.muted_foreground.opacity(0.75))
                                .child(format!("{count}")),
                        )
                    }),
            )
            .when(count == 0, |col| {
                col.child(
                    div()
                        .px_2()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("No model files (.dit, .gguf, .safetensors)"),
                )
            })
            .children(
                self.workspace_scan
                    .model_files
                    .iter()
                    .enumerate()
                    .map(|(idx, path)| {
                        let p = path.clone();
                        let name = path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| path.display().to_string());
                        let rel_parent = path
                            .parent()
                            .and_then(|parent| {
                                parent
                                    .strip_prefix(&self.workspace_root)
                                    .ok()
                                    .map(|rel| rel.to_string_lossy().into_owned())
                                    .or_else(|| Some(shorten_home_path(parent)))
                            })
                            .filter(|s| !s.is_empty());
                        let ext = path
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let dot_color = match ext.as_str() {
                            "dit" => theme.primary.opacity(0.9),
                            "gguf" => palette.badge_info_fg,
                            "safetensors" => palette.badge_ok_fg,
                            _ => theme.muted_foreground.opacity(0.6),
                        };
                        h_flex()
                            .id(("model-item", idx))
                            .w_full()
                            .px_2()
                            .py(px(6.))
                            .gap_2()
                            .items_center()
                            .rounded(px(5.))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.sidebar_accent))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.open_file(p.clone(), PaneTarget::Left, window, cx);
                                }),
                            )
                            .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(dot_color))
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_w_0()
                                    .gap(px(1.))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.foreground)
                                            .truncate()
                                            .child(name),
                                    )
                                    .when_some(rel_parent, |col, dir| {
                                        col.child(
                                            div()
                                                .text_size(px(11.))
                                                .text_color(theme.muted_foreground)
                                                .truncate()
                                                .child(dir),
                                        )
                                    }),
                            )
                    }),
            )
    }

    fn render_node_template_row(
        &self,
        id_prefix: &'static str,
        idx: usize,
        tpl: &NodeTemplate,
        subtitle: Option<String>,
        theme: &gpui_kit::component::theme::Theme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let tpl_clone = tpl.clone();
        let dot_color = okure_canvas_ui::category_accent(tpl.category, theme.is_dark());
        h_flex()
            .id((id_prefix, idx))
            .w_full()
            .h(px(if subtitle.is_some() { 34. } else { 26. }))
            .px_2()
            .rounded(px(5.))
            .items_center()
            .cursor_pointer()
            .hover(|s| s.bg(theme.sidebar_accent))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, window, cx| {
                    if let Some(TabKind::Canvas(cv)) = this.active_tab().map(|t| t.kind.clone()) {
                        cv.update(cx, |v, cx| {
                            v.add_node_from_template(&tpl_clone, cx);
                            v.focus_canvas(window, cx);
                        });
                    } else {
                        let mut g = CanvasGraph::new("Custom Pipeline");
                        let _ = g.add_node(tpl_clone.instantiate([180.0, 140.0]));
                        this.open_new_canvas(g, None, PaneTarget::Left, window, cx);
                    }
                }),
            )
            .child(
                h_flex()
                    .gap_2()
                    .items_center()
                    .min_w_0()
                    .pl_3()
                    .child(div().w(px(5.)).h(px(5.)).rounded(px(3.)).bg(dot_color))
                    .child(
                        v_flex()
                            .min_w_0()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.foreground)
                                    .truncate()
                                    .child(tpl.title.clone()),
                            )
                            .when_some(subtitle, |col, sub| {
                                col.child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(sub),
                                )
                            }),
                    ),
            )
    }

    fn render_nodes_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        _palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let catalog = NodeCatalog::builtin();
        let query = self.node_search_input.read(cx).value().trim().to_string();

        let mut panel = v_flex()
            .size_full()
            .px_2()
            .pt_2()
            .pb_3()
            .gap(px(2.))
            .overflow_y_scrollbar()
            .child(
                div()
                    .w_full()
                    .pb_2()
                    .child(Input::new(&self.node_search_input).xsmall()),
            );

        if query.is_empty() {
            // Collapsible starters group (collapsed by default to keep palette calm)
            panel = panel
                .child(
                    h_flex()
                        .id("node-starters-toggle")
                        .w_full()
                        .h(px(28.))
                        .px_2()
                        .justify_between()
                        .items_center()
                        .rounded(px(5.))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.sidebar_accent))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.starters_open = !this.starters_open;
                            cx.notify();
                        }))
                        .child(
                            h_flex()
                                .gap_1()
                                .items_center()
                                .min_w_0()
                                .child(
                                    Icon::new(if self.starters_open {
                                        IconName::ChevronDown
                                    } else {
                                        IconName::ChevronRight
                                    })
                                    .size(px(12.))
                                    .text_color(theme.muted_foreground),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.muted_foreground)
                                        .child("Starters"),
                                ),
                        )
                        .child(
                            div()
                                .font_family(theme.mono_font_family.clone())
                                .text_size(px(10.5))
                                .text_color(theme.muted_foreground.opacity(0.65))
                                .child("5"),
                        ),
                )
                .when(self.starters_open, |col| {
                    col.children(
                        [
                            (
                                "tpl-quick-demo",
                                "Quick Demo",
                                WelcomeStarterKind::QuickDemo,
                            ),
                            (
                                "tpl-classical",
                                "Classical ML (Ridge)",
                                WelcomeStarterKind::ClassicalMl,
                            ),
                            (
                                "tpl-clustering",
                                "Clustering (KMeans)",
                                WelcomeStarterKind::Clustering,
                            ),
                            ("tpl-qlora", "QLoRA Fine-Tune", WelcomeStarterKind::Qlora),
                            ("tpl-rl", "RL CartPole PPO", WelcomeStarterKind::RlCartPole),
                        ]
                        .into_iter()
                        .map(|(id, title, kind)| {
                            h_flex()
                                .id(id)
                                .w_full()
                                .h(px(26.))
                                .px_2()
                                .pl(px(22.))
                                .items_center()
                                .rounded(px(5.))
                                .cursor_pointer()
                                .hover(|s| s.bg(theme.sidebar_accent))
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    let graph = match kind {
                                        WelcomeStarterKind::QuickDemo => quick_demo_starter(),
                                        WelcomeStarterKind::ClassicalMl => classical_ml_starter(),
                                        WelcomeStarterKind::Clustering => clustering_starter(),
                                        WelcomeStarterKind::Qlora => qlora_finetune_starter(),
                                        WelcomeStarterKind::RlCartPole => rl_cartpole_starter(),
                                    };
                                    let _ = this.open_new_canvas(
                                        graph,
                                        None,
                                        PaneTarget::Left,
                                        window,
                                        cx,
                                    );
                                }))
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.foreground)
                                        .truncate()
                                        .child(title),
                                )
                        }),
                    )
                })
                .child(div().w_full().h(px(6.)));

            let mut global_idx = 0usize;
            for (g_ix, (group_name, items)) in catalog.groups().into_iter().enumerate() {
                let is_open = self.expanded_node_groups.contains(group_name);
                let group_key = group_name.to_string();
                let count = items.len();
                panel = panel.child(
                    h_flex()
                        .id(("node-grp", g_ix))
                        .w_full()
                        .h(px(28.))
                        .px_2()
                        .justify_between()
                        .items_center()
                        .rounded(px(5.))
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.sidebar_accent))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if this.expanded_node_groups.contains(&group_key) {
                                this.expanded_node_groups.remove(&group_key);
                            } else {
                                this.expanded_node_groups.insert(group_key.clone());
                            }
                            cx.notify();
                        }))
                        .child(
                            h_flex()
                                .gap_1()
                                .items_center()
                                .min_w_0()
                                .child(
                                    Icon::new(if is_open {
                                        IconName::ChevronDown
                                    } else {
                                        IconName::ChevronRight
                                    })
                                    .size(px(12.))
                                    .text_color(theme.muted_foreground),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(if is_open {
                                            theme.foreground
                                        } else {
                                            theme.muted_foreground
                                        })
                                        .truncate()
                                        .child(group_name.to_string()),
                                ),
                        )
                        .child(
                            div()
                                .font_family(theme.mono_font_family.clone())
                                .text_size(px(10.5))
                                .text_color(theme.muted_foreground.opacity(0.65))
                                .child(format!("{count}")),
                        ),
                );
                if is_open {
                    for tpl in items {
                        let row = self
                            .render_node_template_row("node-tpl", global_idx, tpl, None, theme, cx);
                        global_idx += 1;
                        panel = panel.child(row);
                    }
                }
            }
        } else {
            let matches = catalog.search(&query);
            if matches.is_empty() {
                panel = panel.child(
                    div()
                        .px_2()
                        .py_6()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("No matching nodes"),
                );
            } else {
                for (idx, tpl) in matches.into_iter().enumerate() {
                    let row = self.render_node_template_row(
                        "node-search",
                        idx,
                        tpl,
                        Some(tpl.group.clone()),
                        theme,
                        cx,
                    );
                    panel = panel.child(row);
                }
            }
        }

        panel
    }

    fn render_center_panes(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        if self.split_visible {
            div()
                .size_full()
                .child(
                    h_resizable("okure-split-h")
                        .child(resizable_panel().child(self.render_tab_pane(
                            PaneTarget::Left,
                            &self.left_tabs,
                            self.left_active,
                            theme,
                            palette,
                            cx,
                        )))
                        .child(resizable_panel().child(self.render_tab_pane(
                            PaneTarget::Right,
                            &self.right_tabs,
                            self.right_active,
                            theme,
                            palette,
                            cx,
                        ))),
                )
                .into_any_element()
        } else {
            self.render_tab_pane(
                PaneTarget::Left,
                &self.left_tabs,
                self.left_active,
                theme,
                palette,
                cx,
            )
            .into_any_element()
        }
    }

    fn render_tab_pane(
        &self,
        pane: PaneTarget,
        tabs: &[TabItem],
        active_idx: usize,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let pane_focused = self.focused_pane == pane;
        let pane_ix = match pane {
            PaneTarget::Left => 0usize,
            PaneTarget::Right => 1usize,
        };
        let active_tab = tabs.get(active_idx);
        let shell_entity = cx.entity();

        v_flex()
            .size_full()
            .bg(theme.background)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, _, _, cx| {
                    this.focused_pane = pane;
                    cx.notify();
                }),
            )
            .child(
                h_flex()
                    .w_full()
                    .h(rems(2.125))
                    .px_2()
                    .bg(theme.background)
                    .border_b_1()
                    .border_color(theme.border.opacity(0.55))
                    .items_center()
                    .child(
                        h_flex()
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .gap(px(2.))
                            .items_center()
                            .overflow_hidden()
                            .children(tabs.iter().enumerate().map(|(idx, tab)| {
                                let is_active = idx == active_idx;
                                let tab_icon = match &tab.kind {
                                    TabKind::Welcome(_) => IconName::Globe,
                                    TabKind::Notebook(_) => IconName::BookOpen,
                                    TabKind::Editor(_) => IconName::FileText,
                                    TabKind::Canvas(_) => IconName::LayoutDashboard,
                                    TabKind::DataFrame(_) => IconName::ChartPie,
                                    TabKind::ModelHub(_) => IconName::Bot,
                                    TabKind::Settings(_) => IconName::Settings,
                                };
                                let sh_close = shell_entity.clone();
                                let sh_others = shell_entity.clone();
                                let sh_split = shell_entity.clone();
                                let split_label = match pane {
                                    PaneTarget::Left => "Move to Right Split",
                                    PaneTarget::Right => "Move to Left Pane",
                                };

                                h_flex()
                                    .id(("ide-tab", pane_ix * 1024 + idx))
                                    .relative()
                                    .h_full()
                                    .px(px(10.))
                                    .gap(px(6.))
                                    .items_center()
                                    .flex_shrink_0()
                                    .bg(theme.transparent)
                                    .cursor_pointer()
                                    .when(!is_active, |row| {
                                        row.hover(|s| s.bg(theme.accent.opacity(0.4)))
                                    })
                                    .when(is_active, |row| {
                                        row.child(
                                            div()
                                                .absolute()
                                                .bottom_0()
                                                .left(px(8.))
                                                .right(px(8.))
                                                .h(px(2.))
                                                .rounded(px(1.))
                                                .bg(if pane_focused {
                                                    palette.ochre_accent
                                                } else {
                                                    theme.muted_foreground.opacity(0.4)
                                                }),
                                        )
                                    })
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            match pane {
                                                PaneTarget::Left => this.left_active = idx,
                                                PaneTarget::Right => this.right_active = idx,
                                            }
                                            this.focused_pane = pane;
                                            cx.notify();
                                        }),
                                    )
                                    .context_menu(move |menu, _, _| {
                                        let sc = sh_close.clone();
                                        let so = sh_others.clone();
                                        let ss = sh_split.clone();
                                        menu.item(PopupMenuItem::new("Close").on_click(
                                            move |_, _, cx| {
                                                sc.update(cx, |this, cx| {
                                                    this.close_tab(pane, idx, cx);
                                                });
                                            },
                                        ))
                                        .item(PopupMenuItem::new("Close Others").on_click(
                                            move |_, _, cx| {
                                                so.update(cx, |this, cx| {
                                                    this.close_other_tabs(pane, idx, cx);
                                                });
                                            },
                                        ))
                                        .separator()
                                        .item(
                                            PopupMenuItem::new(split_label).on_click(
                                                move |_, _, cx| {
                                                    ss.update(cx, |this, cx| {
                                                        this.move_tab_to_other_pane(pane, idx, cx);
                                                    });
                                                },
                                            ),
                                        )
                                    })
                                    .child(Icon::new(tab_icon).size(px(13.)).text_color(
                                        if is_active {
                                            theme.foreground
                                        } else {
                                            theme.muted_foreground
                                        },
                                    ))
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(if is_active {
                                                theme.tab_active_foreground
                                            } else {
                                                theme.tab_foreground
                                            })
                                            .child(tab.title.clone()),
                                    )
                                    .when(tab.dirty, |row| {
                                        row.child(
                                            div()
                                                .w(px(5.))
                                                .h(px(5.))
                                                .rounded(px(2.5))
                                                .bg(palette.ochre_accent),
                                        )
                                    })
                                    .child(
                                        div()
                                            .id(("ide-tab-close", pane_ix * 1024 + idx))
                                            .w(rems(1.25))
                                            .h(rems(1.25))
                                            .h_flex()
                                            .items_center()
                                            .justify_center()
                                            .rounded(px(4.))
                                            .hover(|s| s.bg(theme.accent))
                                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                                cx.stop_propagation();
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.close_tab(pane, idx, cx);
                                            }))
                                            .child(
                                                Icon::new(IconName::Close)
                                                    .size(rems(0.75))
                                                    .text_color(theme.muted_foreground),
                                            ),
                                    )
                            })),
                    )
                    .child(
                        h_flex()
                            .px_1()
                            .gap(px(2.))
                            .items_center()
                            .child(
                                Button::new(("tab-strip-new-nb", pane_ix))
                                    .small()
                                    .ghost()
                                    .icon(IconName::Plus)
                                    .tooltip("New Notebook (Ctrl+N)")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.run_palette_command(
                                            PaletteCommandId::NewNotebook,
                                            window,
                                            cx,
                                        );
                                    })),
                            )
                            .child(
                                Button::new(("tab-strip-split", pane_ix))
                                    .small()
                                    .ghost()
                                    .icon(IconName::PanelRight)
                                    .tooltip("Toggle Split Pane (Ctrl+\\)")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.split_visible = !this.split_visible;
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
            .child(div().flex_1().min_h_0().w_full().map(|area| {
                let Some(tab) = active_tab else {
                    return area
                        .child(self.render_editorial_launchpad(pane_ix, theme, palette, cx));
                };
                match &tab.kind {
                    TabKind::Welcome(e) => area.child(e.clone()),
                    TabKind::Notebook(e) => area.child(e.clone()),
                    TabKind::Editor(e) => area.child(e.clone()),
                    TabKind::Canvas(e) => area.child(e.clone()),
                    TabKind::DataFrame(e) => area.child(e.clone()),
                    TabKind::ModelHub(e) => area.child(e.clone()),
                    TabKind::Settings(e) => area.child(e.clone()),
                }
            }))
    }

    fn render_editorial_launchpad(
        &self,
        pane_ix: usize,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let launch_card = |id: (&'static str, usize),
                           icon: IconName,
                           title: &'static str,
                           desc: &'static str,
                           shortcut: &'static str| {
            v_flex()
                .id(id)
                .flex_1()
                .min_w(px(220.))
                .p_4()
                .gap(px(6.))
                .rounded(px(8.))
                .bg(palette.surface_card)
                .border_1()
                .border_color(theme.border.opacity(0.65))
                .cursor_pointer()
                .hover(|s| s.bg(palette.ochre_soft_bg))
                .child(
                    h_flex()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .child(
                            Icon::new(icon)
                                .size(px(16.))
                                .text_color(palette.ochre_accent),
                        )
                        .when(!shortcut.is_empty(), |r| {
                            r.child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(10.))
                                    .text_color(theme.muted_foreground)
                                    .child(shortcut),
                            )
                        }),
                )
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.foreground)
                        .child(title),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child(desc),
                )
        };

        let recent: Vec<_> = self.recent_workspaces.iter().take(4).cloned().collect();

        div()
            .size_full()
            .bg(theme.background)
            .flex()
            .items_center()
            .justify_center()
            .child(
                v_flex()
                    .w_full()
                    .max_w(px(540.))
                    .mx_auto()
                    .px_6()
                    .gap_6()
                    .child(
                        v_flex()
                            .gap_2()
                            .child(
                                h_flex()
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_lg()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(palette.ochre_accent)
                                            .child("(^v^)"),
                                    )
                                    .child(
                                        div()
                                            .text_xl()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.foreground)
                                            .child("Okure"),
                                    ),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(theme.muted_foreground)
                                    .child("Minimalist Polyglot Research Studio · Rust & OchreML"),
                            ),
                    )
                    .child(
                        v_flex()
                            .gap_3()
                            .child(
                                h_flex()
                                    .gap_3()
                                    .child(
                                        launch_card(
                                            ("launch-nb", pane_ix),
                                            IconName::BookOpen,
                                            "New Research Notebook",
                                            "Interactive Python, R, Julia, or Rust notes",
                                            "Ctrl+N",
                                        )
                                        .on_click(
                                            cx.listener(|this, _, window, cx| {
                                                this.run_palette_command(
                                                    PaletteCommandId::NewNotebook,
                                                    window,
                                                    cx,
                                                );
                                            }),
                                        ),
                                    )
                                    .child(
                                        launch_card(
                                            ("launch-canvas", pane_ix),
                                            IconName::LayoutDashboard,
                                            "New Visual Pipeline",
                                            "Pure-Rust OchreML DAG with notebook export",
                                            "",
                                        )
                                        .on_click(
                                            cx.listener(|this, _, window, cx| {
                                                this.run_palette_command(
                                                    PaletteCommandId::NewCanvasClassicalMl,
                                                    window,
                                                    cx,
                                                );
                                            }),
                                        ),
                                    ),
                            )
                            .child(
                                h_flex()
                                    .gap_3()
                                    .child(
                                        launch_card(
                                            ("launch-dir", pane_ix),
                                            IconName::FolderOpen,
                                            "Open Directory",
                                            "Switch active research workspace",
                                            "Ctrl+K Ctrl+O",
                                        )
                                        .on_click(
                                            cx.listener(|this, _, window, cx| {
                                                this.open_folder_dialog(window, cx);
                                            }),
                                        ),
                                    )
                                    .child(
                                        launch_card(
                                            ("launch-quick", pane_ix),
                                            IconName::Search,
                                            "Quick Open File",
                                            "Jump to any file in your workspace",
                                            "Ctrl+P",
                                        )
                                        .on_click(
                                            cx.listener(|this, _, window, cx| {
                                                this.toggle_quick_open(window, cx);
                                            }),
                                        ),
                                    ),
                            ),
                    )
                    .when(!recent.is_empty(), |col| {
                        col.child(
                            v_flex()
                                .gap_1()
                                .pt_1()
                                .border_t_1()
                                .border_color(theme.border.opacity(0.45))
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.muted_foreground)
                                        .pb_1()
                                        .child("Recent Workspaces"),
                                )
                                .children(recent.into_iter().enumerate().map(|(r_ix, rec)| {
                                    let target_path = rec.path.clone();
                                    let display_path = shorten_home_path(&rec.path);
                                    h_flex()
                                        .id(("launch-recent", pane_ix * 32 + r_ix))
                                        .w_full()
                                        .px_2()
                                        .py_1()
                                        .gap_2()
                                        .items_center()
                                        .justify_between()
                                        .rounded(px(5.))
                                        .cursor_pointer()
                                        .hover(|s| s.bg(palette.ochre_soft_bg))
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.switch_workspace(target_path.clone(), window, cx);
                                        }))
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(theme.foreground)
                                                .child(rec.name),
                                        )
                                        .child(
                                            div()
                                                .font_family(theme.mono_font_family.clone())
                                                .text_size(px(10.5))
                                                .text_color(theme.muted_foreground)
                                                .truncate()
                                                .child(display_path),
                                        )
                                })),
                        )
                    })
                    .child(
                        div()
                            .font_family(theme.mono_font_family.clone())
                            .text_size(px(10.5))
                            .text_color(theme.muted_foreground)
                            .child(
                                "Ctrl+Shift+P Command Palette · Ctrl+B Sidebar · Ctrl+` Terminal",
                            ),
                    ),
            )
    }

    fn render_right_inspector(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let _ = palette;
        v_flex()
            .size_full()
            .border_l_1()
            .border_color(theme.border)
            .bg(theme.sidebar)
            .overflow_y_scrollbar()
            .map(|panel| match self.active_tab().map(|t| &t.kind) {
                Some(TabKind::Canvas(cv_tab)) => {
                    let canvas_base_dir = cv_tab.read(cx).base_dir();
                    let canvas = cv_tab.read(cx).canvas().read(cx);
                    let (graph_name, graph_desc, node_count, edge_count) =
                        canvas.with_graph(|g| {
                            (
                                g.name.clone(),
                                g.description.clone(),
                                g.nodes.len(),
                                g.edges.len(),
                            )
                        });
                    let is_running = canvas.is_running();
                    let preflight = canvas.preflight().clone();
                    let selected_id = canvas.selected_node();
                    let selected_node =
                        selected_id.and_then(|id| canvas.with_graph(|g| g.node(id).cloned()));
                    let preview = selected_id.and_then(|id| canvas.node_preview(id));
                    let node_status = selected_id
                        .map(|id| canvas.node_status(id))
                        .unwrap_or(NodeStatus::Idle);
                    let node_msg = selected_id.and_then(|id| canvas.node_message(id));
                    let editing_key = self.inspector_param_key.read(cx).value().trim().to_string();
                    let active_cv_for_run = cv_tab.clone();
                    let active_cv_for_exp = cv_tab.clone();
                    let active_cv_for_reset = cv_tab.clone();
                    let active_cv_for_del = cv_tab.clone();

                    let preflight_block = v_flex()
                        .w_full()
                        .child(
                            v_flex()
                                .w_full()
                                .px_3()
                                .py(px(6.))
                                .gap(px(1.))
                                .border_b_1()
                                .border_color(theme.sidebar_border)
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.muted_foreground)
                                        .child("PRE-FLIGHT ESTIMATES"),
                                )
                                .child(
                                    div()
                                        .text_size(px(10.5))
                                        .text_color(theme.muted_foreground)
                                        .child("Estimated RAM, VRAM & parameters before running"),
                                ),
                        )
                        .child(
                            v_flex()
                                .w_full()
                                .px_3()
                                .py_2()
                                .gap_1()
                                .border_b_1()
                                .border_color(theme.sidebar_border)
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .child(
                                            div()
                                                .flex_1()
                                                .p(px(6.))
                                                .rounded(px(4.))
                                                .bg(palette.surface_card)
                                                .border_1()
                                                .border_color(theme.sidebar_border)
                                                .child(kv_card(
                                                    "Parameters",
                                                    preflight.total_params.to_string(),
                                                    theme,
                                                    palette,
                                                )),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .p(px(6.))
                                                .rounded(px(4.))
                                                .bg(palette.surface_card)
                                                .border_1()
                                                .border_color(theme.sidebar_border)
                                                .child(kv_card(
                                                    "Trainable",
                                                    preflight.trainable_params.to_string(),
                                                    theme,
                                                    palette,
                                                )),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .gap_2()
                                        .child(
                                            div()
                                                .flex_1()
                                                .p(px(6.))
                                                .rounded(px(4.))
                                                .bg(palette.surface_card)
                                                .border_1()
                                                .border_color(theme.sidebar_border)
                                                .child(kv_card(
                                                    "Peak RAM",
                                                    format!("{:.1} MB", preflight.peak_ram_mb),
                                                    theme,
                                                    palette,
                                                )),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .p(px(6.))
                                                .rounded(px(4.))
                                                .bg(palette.surface_card)
                                                .border_1()
                                                .border_color(theme.sidebar_border)
                                                .child(kv_card(
                                                    "Peak VRAM",
                                                    format!("{:.1} MB", preflight.peak_vram_mb),
                                                    theme,
                                                    palette,
                                                )),
                                        ),
                                ),
                        )
                        .when(!preflight.warnings.is_empty(), |p| {
                            p.child(
                                v_flex()
                                    .w_full()
                                    .px_3()
                                    .py_2()
                                    .gap_1()
                                    .border_b_1()
                                    .border_color(theme.sidebar_border)
                                    .children(preflight.warnings.iter().take(4).map(|w| {
                                        let (bg, fg) = match w.severity {
                                            WarningSeverity::Critical => {
                                                (palette.badge_err_bg, palette.badge_err_fg)
                                            }
                                            WarningSeverity::Warning => {
                                                (palette.badge_warn_bg, palette.badge_warn_fg)
                                            }
                                            WarningSeverity::Info => {
                                                (palette.badge_info_bg, palette.badge_info_fg)
                                            }
                                        };
                                        div()
                                            .px_2()
                                            .py_1()
                                            .rounded(px(4.))
                                            .bg(bg)
                                            .text_xs()
                                            .text_color(fg)
                                            .child(w.message.clone())
                                    })),
                            )
                        });

                    panel
                        .when(selected_node.is_none(), |p| {
                            let cv_run = active_cv_for_run.clone();
                            let cv_exp = active_cv_for_exp.clone();
                            let desc_text = if !graph_desc.trim().is_empty() {
                                graph_desc.clone()
                            } else {
                                "Visual ML pipeline executed natively on pure-Rust ochreml."
                                    .to_string()
                            };
                            p.child(
                                v_flex()
                                    .w_full()
                                    .px_3()
                                    .py_3()
                                    .gap_2()
                                    .border_b_1()
                                    .border_color(theme.sidebar_border)
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.muted_foreground)
                                            .child("PIPELINE OVERVIEW"),
                                    )
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.foreground)
                                            .child(graph_name.clone()),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child(desc_text),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .child(format!(
                                                "{node_count} nodes · {edge_count} connections"
                                            )),
                                    )
                                    .child(
                                        h_flex()
                                            .pt_1()
                                            .gap_2()
                                            .child(
                                                Button::new("insp-run-pipeline")
                                                    .xsmall()
                                                    .primary()
                                                    .icon(if is_running {
                                                        IconName::Square
                                                    } else {
                                                        IconName::Play
                                                    })
                                                    .label(if is_running {
                                                        "Stop"
                                                    } else {
                                                        "Run Pipeline"
                                                    })
                                                    .on_click(cx.listener(
                                                        move |_, _, window, cx| {
                                                            cv_run.update(cx, |tab, cx| {
                                                                if tab.is_running(cx) {
                                                                    tab.trigger_stop(cx);
                                                                } else {
                                                                    tab.trigger_run(window, cx);
                                                                }
                                                            });
                                                        },
                                                    )),
                                            )
                                            .child(
                                                Button::new("insp-export-pipeline")
                                                    .xsmall()
                                                    .outline()
                                                    .icon(IconName::BookOpen)
                                                    .label("Export .ipynb")
                                                    .on_click(cx.listener(move |_, _, _, cx| {
                                                        cv_exp.update(cx, |tab, cx| {
                                                            tab.trigger_export_notebook(cx);
                                                        });
                                                    })),
                                            ),
                                    ),
                            )
                            .child(
                                v_flex()
                                    .w_full()
                                    .px_3()
                                    .py_2()
                                    .gap(px(4.))
                                    .border_b_1()
                                    .border_color(theme.sidebar_border)
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.muted_foreground)
                                            .child("HOW TO EDIT"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("• Click any node to edit params or pick a CSV/Parquet file."),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("• Drag from a right dot to a left dot to connect nodes."),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("• Right-click empty canvas or use the Nodes sidebar to add nodes."),
                                    ),
                            )
                        })
                        .when_some(selected_node.clone(), |p, node| {
                            let node_id = node.id;
                            let node_kind = node.kind.clone();
                            let node_desc = NodeCatalog::builtin()
                                .get(&node_kind)
                                .map(|t| t.description.clone())
                                .unwrap_or_default();
                            let current_path_str = node
                                .params
                                .get("path")
                                .and_then(|v| v.as_str())
                                .unwrap_or("synthetic")
                                .to_string();
                            let is_synthetic_src = current_path_str.is_empty()
                                || current_path_str.eq_ignore_ascii_case("synthetic");

                            let resolved_export_path =
                                matches!(node.kind.as_str(), "SaveDit" | "SaveAdapterNode").then(
                                    || {
                                        let fallback = if node.kind == "SaveAdapterNode" {
                                            "artifacts/lora_adapter.dit"
                                        } else {
                                            "artifacts/model.dit"
                                        };
                                        let raw = node
                                            .params
                                            .get("output_path")
                                            .and_then(|v| v.as_str())
                                            .unwrap_or(fallback);
                                        let p = Path::new(raw.trim());
                                        if p.is_absolute() {
                                            p.to_path_buf()
                                        } else {
                                            canvas_base_dir.join(p)
                                        }
                                    },
                                );

                            p.child(
                                v_flex()
                                    .w_full()
                                    .px_3()
                                    .py_2()
                                    .gap_1()
                                    .border_b_1()
                                    .border_color(theme.sidebar_border)
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .justify_between()
                                            .items_center()
                                            .child(
                                                div()
                                                    .text_sm()
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(node.title.clone()),
                                            )
                                            .child(
                                                h_flex()
                                                    .gap_1()
                                                    .child(
                                                        Button::new("insp-reset-node")
                                                            .xsmall()
                                                            .ghost()
                                                            .icon(IconName::RotateCw)
                                                            .tooltip("Reset to Defaults")
                                                            .on_click(cx.listener(
                                                                move |_, _, _, cx| {
                                                                    active_cv_for_reset.update(
                                                                        cx,
                                                                        |tab, cx| {
                                                                            tab.reset_node_defaults(
                                                                                node_id, cx,
                                                                            );
                                                                        },
                                                                    );
                                                                },
                                                            )),
                                                    )
                                                    .child(
                                                        Button::new("insp-del-node")
                                                            .xsmall()
                                                            .ghost()
                                                            .icon(IconName::Delete)
                                                            .tooltip("Delete Node")
                                                            .on_click(cx.listener(
                                                                move |_, _, _, cx| {
                                                                    active_cv_for_del.update(
                                                                        cx,
                                                                        |tab, cx| {
                                                                            tab.delete_node(
                                                                                node_id, cx,
                                                                            );
                                                                        },
                                                                    );
                                                                },
                                                            )),
                                                    ),
                                            ),
                                    )
                                    .when(!node_desc.is_empty(), |col| {
                                        col.child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child(node_desc),
                                        )
                                    }),
                            )
                            .when(node_status == NodeStatus::Error, |col| {
                                let err_text = node_msg
                                    .clone()
                                    .unwrap_or_else(|| "Execution failed".to_string());
                                col.child(
                                    v_flex()
                                        .w_full()
                                        .px_3()
                                        .py_2()
                                        .gap_1()
                                        .bg(palette.badge_err_bg)
                                        .border_b_1()
                                        .border_color(theme.sidebar_border)
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(palette.badge_err_fg)
                                                .child("NODE EXECUTION ERROR"),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .text_color(palette.badge_err_fg)
                                                .child(err_text),
                                        ),
                                )
                            })
                            .when(node_kind == "CsvParquetLoader", |col| {
                                let cur_raw = current_path_str.clone();
                                col.child(
                                    v_flex()
                                        .w_full()
                                        .px_3()
                                        .py_2()
                                        .gap(px(6.))
                                        .border_b_1()
                                        .border_color(theme.sidebar_border)
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.muted_foreground)
                                                .child("DATA SOURCE"),
                                        )
                                        .child(
                                            h_flex()
                                                .gap_1()
                                                .child({
                                                    let b = Button::new("src-synth")
                                                        .xsmall()
                                                        .label("Synthetic");
                                                    let b = if is_synthetic_src {
                                                        b.primary()
                                                    } else {
                                                        b.outline()
                                                    };
                                                    b.on_click(cx.listener(
                                                        move |this, _, window, cx| {
                                                            this.inspector_param_key.update(
                                                                cx,
                                                                |s, cx| {
                                                                    s.set_value(
                                                                        "path",
                                                                        window,
                                                                        cx,
                                                                    )
                                                                },
                                                            );
                                                            this.inspector_param_val.update(
                                                                cx,
                                                                |s, cx| {
                                                                    s.set_value(
                                                                        "synthetic",
                                                                        window,
                                                                        cx,
                                                                    )
                                                                },
                                                            );
                                                            this.apply_inspector_value(
                                                                node_id,
                                                                "path",
                                                                serde_json::Value::String(
                                                                    "synthetic".to_string(),
                                                                ),
                                                                cx,
                                                            );
                                                        },
                                                    ))
                                                })
                                                .child({
                                                    let raw_pick = cur_raw.clone();
                                                    let b = Button::new("src-file")
                                                        .xsmall()
                                                        .icon(IconName::FolderOpen)
                                                        .label("Choose CSV / Parquet...");
                                                    let b = if !is_synthetic_src {
                                                        b.primary()
                                                    } else {
                                                        b.outline()
                                                    };
                                                    b.on_click(cx.listener(
                                                        move |this, _, window, cx| {
                                                            this.browse_inspector_path(
                                                                node_id,
                                                                "path".to_string(),
                                                                false,
                                                                raw_pick.clone(),
                                                                window,
                                                                cx,
                                                            );
                                                        },
                                                    ))
                                                }),
                                        ),
                                )
                            })
                            .child(
                                v_flex()
                                    .w_full()
                                    .px_3()
                                    .py_2()
                                    .gap(px(6.))
                                    .border_b_1()
                                    .border_color(theme.sidebar_border)
                                    .children(node.params.iter().enumerate().map(|(ix, (k, v))| {
                                        let key_str = k.clone();
                                        let pretty_lbl = pretty_param_label(k);
                                        let val_clone = v.clone();
                                        let val_input_str = format_param_for_input(v);
                                        let val_display = match v {
                                            serde_json::Value::String(s) => s.clone(),
                                            other => other.to_string(),
                                        };
                                        let is_path_key = matches!(
                                            k.as_str(),
                                            "path" | "output_path" | "source" | "tokenizer_path"
                                        );
                                        let is_save_key = k == "output_path";
                                        let enum_choices = param_enum_choices(&node_kind, k);
                                        let is_selected_key = editing_key == key_str;

                                        v_flex()
                                            .w_full()
                                            .gap(px(4.))
                                            .child(
                                                h_flex()
                                                    .id(("insp-param-row", ix))
                                                    .w_full()
                                                    .justify_between()
                                                    .items_center()
                                                    .gap_1()
                                                    .px(px(5.))
                                                    .py(px(3.))
                                                    .rounded(px(4.))
                                                    .when(is_selected_key, |r| {
                                                        r.bg(palette.ochre_soft_bg)
                                                    })
                                                    .cursor_pointer()
                                                    .hover(|s| s.bg(theme.sidebar_accent))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener({
                                                            let key_set = key_str.clone();
                                                            let val_set = val_input_str.clone();
                                                            move |this, _, window, cx| {
                                                                this.inspector_param_key.update(
                                                                    cx,
                                                                    |s, cx| {
                                                                        s.set_value(
                                                                            key_set.clone(),
                                                                            window,
                                                                            cx,
                                                                        )
                                                                    },
                                                                );
                                                                this.inspector_param_val.update(
                                                                    cx,
                                                                    |s, cx| {
                                                                        s.set_value(
                                                                            val_set.clone(),
                                                                            window,
                                                                            cx,
                                                                        )
                                                                    },
                                                                );
                                                            }
                                                        }),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(if is_selected_key {
                                                                theme.foreground
                                                            } else {
                                                                theme.muted_foreground
                                                            })
                                                            .child(pretty_lbl),
                                                    )
                                                    .child(match val_clone {
                                                        serde_json::Value::Bool(b) => {
                                                            let key_t = key_str.clone();
                                                            let btn = Button::new(("insp-bool", ix))
                                                                .xsmall()
                                                                .label(if b {
                                                                    "Enabled"
                                                                } else {
                                                                    "Disabled"
                                                                });
                                                            let btn = if b {
                                                                btn.primary()
                                                            } else {
                                                                btn.outline()
                                                            };
                                                            btn.on_click(cx.listener(
                                                                move |this, _, _, cx| {
                                                                    this.apply_inspector_value(
                                                                        node_id,
                                                                        &key_t,
                                                                        serde_json::Value::Bool(
                                                                            !b,
                                                                        ),
                                                                        cx,
                                                                    );
                                                                },
                                                            ))
                                                            .into_any_element()
                                                        }
                                                        serde_json::Value::Number(ref num) => {
                                                            let n_val =
                                                                serde_json::Value::Number(num.clone());
                                                            let key_dec = key_str.clone();
                                                            let key_inc = key_str.clone();
                                                            let dec_v =
                                                                step_numeric_value(&n_val, -1);
                                                            let inc_v =
                                                                step_numeric_value(&n_val, 1);
                                                            h_flex()
                                                                .gap(px(3.))
                                                                .items_center()
                                                                .child(
                                                                    Button::new(("insp-dec", ix))
                                                                        .xsmall()
                                                                        .ghost()
                                                                        .label("-")
                                                                        .on_click(cx.listener(
                                                                            move |this,
                                                                                  _,
                                                                                  window,
                                                                                  cx| {
                                                                                let d_str =
                                                                                    format_param_for_input(&dec_v);
                                                                                this.inspector_param_key.update(cx, |s, cx| {
                                                                                    s.set_value(key_dec.clone(), window, cx)
                                                                                });
                                                                                this.inspector_param_val.update(cx, |s, cx| {
                                                                                    s.set_value(d_str, window, cx)
                                                                                });
                                                                                this.apply_inspector_value(node_id, &key_dec, dec_v.clone(), cx);
                                                                            },
                                                                        )),
                                                                )
                                                                .child(
                                                                    div()
                                                                        .px(px(4.))
                                                                        .font_family(
                                                                            theme
                                                                                .mono_font_family
                                                                                .clone(),
                                                                        )
                                                                        .text_xs()
                                                                        .text_color(
                                                                            theme.foreground,
                                                                        )
                                                                        .child(val_display),
                                                                )
                                                                .child(
                                                                    Button::new(("insp-inc", ix))
                                                                        .xsmall()
                                                                        .ghost()
                                                                        .label("+")
                                                                        .on_click(cx.listener(
                                                                            move |this,
                                                                                  _,
                                                                                  window,
                                                                                  cx| {
                                                                                let i_str =
                                                                                    format_param_for_input(&inc_v);
                                                                                this.inspector_param_key.update(cx, |s, cx| {
                                                                                    s.set_value(key_inc.clone(), window, cx)
                                                                                });
                                                                                this.inspector_param_val.update(cx, |s, cx| {
                                                                                    s.set_value(i_str, window, cx)
                                                                                });
                                                                                this.apply_inspector_value(node_id, &key_inc, inc_v.clone(), cx);
                                                                            },
                                                                        )),
                                                                )
                                                                .into_any_element()
                                                        }
                                                        _ if is_path_key => {
                                                            let key_b = key_str.clone();
                                                            let raw_b = val_display.clone();
                                                            h_flex()
                                                                .gap_1()
                                                                .items_center()
                                                                .min_w_0()
                                                                .child(
                                                                    div()
                                                                        .max_w(px(100.))
                                                                        .font_family(
                                                                            theme
                                                                                .mono_font_family
                                                                                .clone(),
                                                                        )
                                                                        .text_xs()
                                                                        .text_color(
                                                                            theme.foreground,
                                                                        )
                                                                        .truncate()
                                                                        .child(val_display),
                                                                )
                                                                .child(
                                                                    Button::new((
                                                                        "insp-browse",
                                                                        ix,
                                                                    ))
                                                                    .xsmall()
                                                                    .outline()
                                                                    .label("Browse...")
                                                                    .on_click(cx.listener(
                                                                        move |this,
                                                                              _,
                                                                              window,
                                                                              cx| {
                                                                            this.browse_inspector_path(
                                                                                node_id,
                                                                                key_b.clone(),
                                                                                is_save_key,
                                                                                raw_b.clone(),
                                                                                window,
                                                                                cx,
                                                                            );
                                                                        },
                                                                    )),
                                                                )
                                                                .into_any_element()
                                                        }
                                                        _ => div()
                                                            .font_family(
                                                                theme.mono_font_family.clone(),
                                                            )
                                                            .text_xs()
                                                            .text_color(theme.foreground)
                                                            .truncate()
                                                            .child(val_display)
                                                            .into_any_element(),
                                                    }),
                                            )
                                            .when(!enum_choices.is_empty(), |col| {
                                                col.child(
                                                    h_flex().gap_1().flex_wrap().px(px(4.)).children(
                                                        enum_choices.iter().enumerate().map(
                                                            |(cix, choice)| {
                                                                let choice_str =
                                                                    (*choice).to_string();
                                                                let key_c = key_str.clone();
                                                                let is_cur =
                                                                    val_input_str
                                                                        .eq_ignore_ascii_case(
                                                                            choice,
                                                                        );
                                                                let btn = Button::new((
                                                                    "insp-opt",
                                                                    ix * 32 + cix,
                                                                ))
                                                                .xsmall()
                                                                .label(*choice);
                                                                let btn = if is_cur {
                                                                    btn.primary()
                                                                } else {
                                                                    btn.ghost()
                                                                };
                                                                btn.on_click(cx.listener(
                                                                    move |this, _, window, cx| {
                                                                        this.inspector_param_key
                                                                            .update(cx, |s, cx| {
                                                                                s.set_value(
                                                                                    key_c.clone(),
                                                                                    window,
                                                                                    cx,
                                                                                )
                                                                            });
                                                                        this.inspector_param_val
                                                                            .update(cx, |s, cx| {
                                                                                s.set_value(
                                                                                    choice_str
                                                                                        .clone(),
                                                                                    window,
                                                                                    cx,
                                                                                )
                                                                            });
                                                                        this.apply_inspector_value(
                                                                            node_id,
                                                                            &key_c,
                                                                            serde_json::Value::String(
                                                                                choice_str.clone(),
                                                                            ),
                                                                            cx,
                                                                        );
                                                                    },
                                                                ))
                                                            },
                                                        ),
                                                    ),
                                                )
                                            })
                                    }))
                                    .child(
                                        v_flex()
                                            .w_full()
                                            .pt_2()
                                            .gap_1()
                                            .border_t_1()
                                            .border_color(theme.sidebar_border)
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(theme.muted_foreground)
                                                    .child(if editing_key.is_empty() {
                                                        "EDIT VALUE (CLICK PROPERTY ABOVE)".to_string()
                                                    } else {
                                                        format!(
                                                            "EDIT: {}",
                                                            pretty_param_label(&editing_key)
                                                                .to_ascii_uppercase()
                                                        )
                                                    }),
                                            )
                                            .child(
                                                h_flex()
                                                    .gap_1()
                                                    .child(
                                                        div().flex_1().child(
                                                            Input::new(&self.inspector_param_val)
                                                                .xsmall(),
                                                        ),
                                                    )
                                                    .child(
                                                        Button::new("insp-set-param")
                                                            .xsmall()
                                                            .primary()
                                                            .label("Apply")
                                                            .on_click(cx.listener(
                                                                move |this, _, _, cx| {
                                                                    this.apply_inspector_node_param(
                                                                        node_id, cx,
                                                                    );
                                                                },
                                                            )),
                                                    ),
                                            ),
                                    )
                                    .when_some(resolved_export_path, |col, export_path| {
                                        let exists = export_path.exists();
                                        let open_p = export_path.clone();
                                        let reveal_p = export_path.clone();
                                        col.child(
                                            v_flex()
                                                .w_full()
                                                .mt_1()
                                                .p_2()
                                                .gap(px(6.))
                                                .rounded(px(5.))
                                                .bg(palette.surface_card)
                                                .border_1()
                                                .border_color(theme.sidebar_border)
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.muted_foreground)
                                                        .child("EXPORT .DIT ARTIFACT"),
                                                )
                                                .child(
                                                    div()
                                                        .text_xs()
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_color(theme.foreground)
                                                        .child(export_path.display().to_string()),
                                                )
                                                .child(
                                                    h_flex()
                                                        .gap_1()
                                                        .child({
                                                            let btn = Button::new("insp-open-dit")
                                                                .xsmall()
                                                                .label(if exists {
                                                                    "Open Inspector"
                                                                } else {
                                                                    "Not exported yet"
                                                                });
                                                            let btn = if exists {
                                                                btn.primary()
                                                            } else {
                                                                btn.outline()
                                                            };
                                                            btn.on_click(cx.listener(
                                                                move |this, _, window, cx| {
                                                                    if open_p.exists() {
                                                                        this.open_file(
                                                                            open_p.clone(),
                                                                            PaneTarget::Right,
                                                                            window,
                                                                            cx,
                                                                        );
                                                                    } else {
                                                                        this.status_message = format!(
                                                                            "Click Run Pipeline first to write {}",
                                                                            open_p.display()
                                                                        );
                                                                        cx.notify();
                                                                    }
                                                                },
                                                            ))
                                                        })
                                                        .child(
                                                            Button::new("insp-reveal-dit")
                                                                .xsmall()
                                                                .ghost()
                                                                .label("Show Folder")
                                                                .on_click(cx.listener(
                                                                    move |this, _, _, cx| {
                                                                        let target = if reveal_p
                                                                            .exists()
                                                                        {
                                                                            reveal_p.clone()
                                                                        } else {
                                                                            reveal_p
                                                                                .parent()
                                                                                .map(PathBuf::from)
                                                                                .unwrap_or_else(|| {
                                                                                    this.workspace_root
                                                                                        .clone()
                                                                                })
                                                                        };
                                                                        cx.reveal_path(&target);
                                                                    },
                                                                )),
                                                        ),
                                                ),
                                        )
                                    }),
                            )
                        })
                        .when_some(preview, |p, prev| {
                            p.child(render_node_preview(&prev, theme, palette))
                        })
                        .child(preflight_block)
                }
                _ => {
                    let var_count = self.active_variables.len();
                    panel
                        .px_2()
                        .pt_2()
                        .pb_3()
                        .gap(px(2.))
                        .child(
                            h_flex()
                                .w_full()
                                .h(px(28.))
                                .px_2()
                                .justify_between()
                                .items_center()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::MEDIUM)
                                        .text_color(theme.foreground)
                                        .child("Variables"),
                                )
                                .when(var_count > 0, |row| {
                                    row.child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground.opacity(0.75))
                                            .child(format!("{var_count}")),
                                    )
                                }),
                        )
                        .when(self.active_variables.is_empty(), |p| {
                            p.child(
                                div()
                                    .px_2()
                                    .py_2()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child("Run a cell to inspect live variables."),
                            )
                        })
                        .when(!self.active_variables.is_empty(), |p| {
                            p.children(self.active_variables.iter().map(|v| {
                                let type_label = match &v.shape {
                                    Some(sh) => format!("{} {sh}", v.type_name),
                                    None => v.type_name.clone(),
                                };
                                v_flex()
                                    .w_full()
                                    .px_2()
                                    .py(px(5.))
                                    .gap(px(2.))
                                    .rounded(px(5.))
                                    .hover(|s| s.bg(theme.sidebar_accent))
                                    .child(
                                        h_flex()
                                            .w_full()
                                            .gap_2()
                                            .justify_between()
                                            .items_center()
                                            .child(
                                                div()
                                                    .flex_1()
                                                    .min_w_0()
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_xs()
                                                    .font_weight(FontWeight::MEDIUM)
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(v.name.clone()),
                                            )
                                            .child(
                                                div()
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_size(px(10.5))
                                                    .text_color(theme.muted_foreground.opacity(0.8))
                                                    .child(type_label),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .w_full()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(11.))
                                            .text_color(theme.muted_foreground)
                                            .truncate()
                                            .child(v.preview.clone()),
                                    )
                            }))
                        })
                }
            })
    }

    fn render_bottom_drawer(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let err_count = self
            .logs
            .iter()
            .filter(|l| l.level == LogLevel::Error)
            .count();
        let warn_count = self
            .logs
            .iter()
            .filter(|l| l.level == LogLevel::Warn)
            .count();

        let (diag_err_count, diag_warn_count) = self.lsp_manager.diagnostics_counts();

        let drawer_tabs = [
            (BottomDrawerTab::Problems, "Problems"),
            (BottomDrawerTab::Terminal, "Terminal"),
            (BottomDrawerTab::Debug, "Debug"),
            (BottomDrawerTab::Logs, "Logs"),
            (BottomDrawerTab::Telemetry, "Telemetry"),
        ];
        v_flex()
            .size_full()
            .border_t_1()
            .border_color(theme.border)
            .bg(theme.background)
            .child(
                h_flex()
                    .w_full()
                    .h(rems(2.0))
                    .px_2()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.tab_bar)
                    .child(h_flex().h_full().gap(px(6.)).items_center().children(
                        drawer_tabs.into_iter().map(|(tab_kind, label)| {
                            let active = self.drawer_tab == tab_kind;
                            h_flex()
                                .id(("drw-tab", tab_kind as usize))
                                .relative()
                                .h_full()
                                .px_2()
                                .gap(px(5.))
                                .items_center()
                                .cursor_pointer()
                                .hover(|s| s.bg(theme.accent.opacity(0.4)))
                                .when(active, |el| {
                                    el.child(
                                        div()
                                            .absolute()
                                            .bottom_0()
                                            .left_0()
                                            .right_0()
                                            .h(px(1.5))
                                            .bg(palette.ochre_accent),
                                    )
                                })
                                .on_click(cx.listener(move |this, _, window, cx| {
                                    this.drawer_tab = tab_kind;
                                    if tab_kind == BottomDrawerTab::Terminal {
                                        if let Some(t) =
                                            this.terminal_tabs.get(this.active_terminal_tab)
                                        {
                                            let tid = t.id;
                                            this.ensure_terminal_session(tid, window, cx);
                                        }
                                        this.terminal_focus_handle.focus(window, cx);
                                    }
                                    cx.notify();
                                }))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(if active {
                                            theme.foreground
                                        } else {
                                            theme.muted_foreground
                                        })
                                        .child(label),
                                )
                                .when(
                                    tab_kind == BottomDrawerTab::Problems
                                        && (diag_err_count > 0 || diag_warn_count > 0),
                                    |el| {
                                        el.child(
                                            div()
                                                .px(px(5.))
                                                .py(px(1.))
                                                .rounded(px(4.))
                                                .bg(if diag_err_count > 0 {
                                                    palette.badge_err_bg
                                                } else {
                                                    palette.badge_warn_bg
                                                })
                                                .text_size(px(10.))
                                                .text_color(if diag_err_count > 0 {
                                                    palette.badge_err_fg
                                                } else {
                                                    palette.badge_warn_fg
                                                })
                                                .child(format!(
                                                    "{}",
                                                    diag_err_count + diag_warn_count
                                                )),
                                        )
                                    },
                                )
                                .when(tab_kind == BottomDrawerTab::Logs && err_count > 0, |el| {
                                    el.child(
                                        div()
                                            .px(px(5.))
                                            .py(px(1.))
                                            .rounded(px(4.))
                                            .bg(palette.badge_err_bg)
                                            .text_size(px(10.))
                                            .text_color(palette.badge_err_fg)
                                            .child(format!("{err_count}")),
                                    )
                                })
                                .when(tab_kind == BottomDrawerTab::Logs && warn_count > 0, |el| {
                                    el.child(
                                        div()
                                            .px(px(5.))
                                            .py(px(1.))
                                            .rounded(px(4.))
                                            .bg(palette.badge_warn_bg)
                                            .text_size(px(10.))
                                            .text_color(palette.badge_warn_fg)
                                            .child(format!("{warn_count}")),
                                    )
                                })
                        }),
                    ))
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .when(self.drawer_tab == BottomDrawerTab::Logs, |bar| {
                                let filters = [
                                    (LogFilter::All, "All"),
                                    (LogFilter::Errors, "Errors"),
                                    (LogFilter::Warnings, "Warnings"),
                                ];
                                bar.children(filters.into_iter().map(|(f, label)| {
                                    let active = self.log_filter == f;
                                    let btn =
                                        Button::new(("log-flt", f as usize)).xsmall().label(label);
                                    let btn = if active { btn.primary() } else { btn.ghost() };
                                    btn.on_click(cx.listener(move |this, _, _, cx| {
                                        this.log_filter = f;
                                        cx.notify();
                                    }))
                                }))
                                .child(div().w(px(1.)).h(px(12.)).mx_1().bg(theme.border))
                                .child(
                                    Button::new("log-clear")
                                        .xsmall()
                                        .ghost()
                                        .label("Clear")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.logs.clear();
                                            this.sync_status_bar_counts(cx);
                                            cx.notify();
                                        })),
                                )
                            })
                            .child(
                                Button::new("drw-close")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::Close)
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.drawer_open = false;
                                        cx.notify();
                                    })),
                            ),
                    ),
            )
            .child(div().flex_1().min_h_0().w_full().map(|body| {
                match self.drawer_tab {
                    BottomDrawerTab::Terminal => {
                        let active_tab_idx = self
                            .active_terminal_tab
                            .min(self.terminal_tabs.len().saturating_sub(1));
                        let active_tab_ref = self.terminal_tabs.get(active_tab_idx);
                        let is_pty = active_tab_ref
                            .and_then(|t| t.session.as_ref())
                            .is_some_and(|s| s.is_pty());
                        let active_cwd = active_tab_ref
                            .map(|t| t.cwd.as_path())
                            .unwrap_or(self.workspace_root.as_path());
                        let active_tab_id = active_tab_ref.map(|t| t.id).unwrap_or(0);
                        let active_rows: Vec<TerminalRenderRow> = active_tab_ref
                            .map(|t| t.screen.render_rows())
                            .unwrap_or_default();
                        let scroll_handle = self
                            .terminal_scroll_handles
                            .get(&active_tab_id)
                            .cloned()
                            .unwrap_or_else(ScrollHandle::new);
                        let tab_count = self.terminal_tabs.len();

                        body.child(
                            v_flex()
                                .size_full()
                                .child(
                                    h_flex()
                                        .w_full()
                                        .h(rems(2.0))
                                        .px_2()
                                        .gap_1()
                                        .justify_between()
                                        .items_center()
                                        .border_b_1()
                                        .border_color(theme.border)
                                        .bg(palette.surface_card)
                                        .child(
                                            h_flex()
                                                .gap_1()
                                                .items_center()
                                                .overflow_hidden()
                                                .children(self.terminal_tabs.iter().enumerate().map(
                                                    |(idx, tab)| {
                                                        let is_sel = idx == active_tab_idx;
                                                        h_flex()
                                                            .id(("term-tab-pill", tab.id))
                                                            .h(rems(1.35))
                                                            .px_2()
                                                            .gap_1()
                                                            .items_center()
                                                            .rounded(px(3.))
                                                            .bg(if is_sel {
                                                                palette.ochre_soft_bg
                                                            } else {
                                                                theme.transparent
                                                            })
                                                            .cursor_pointer()
                                                            .hover(|s| {
                                                                s.bg(theme.accent.opacity(0.6))
                                                            })
                                                            .on_click(cx.listener(
                                                                move |this, _, window, cx| {
                                                                    this.active_terminal_tab = idx;
                                                                    if let Some(t) = this
                                                                        .terminal_tabs
                                                                        .get(idx)
                                                                    {
                                                                        let tid = t.id;
                                                                        this.ensure_terminal_session(
                                                                            tid, window, cx,
                                                                        );
                                                                    }
                                                                    this.terminal_focus_handle
                                                                        .focus(window, cx);
                                                                    cx.notify();
                                                                },
                                                            ))
                                                            .child(
                                                                Icon::new(LucideIcon::Terminal)
                                                                    .size(rems(0.75))
                                                                    .text_color(if is_sel {
                                                                        palette.ochre_accent
                                                                    } else {
                                                                        theme.muted_foreground
                                                                    }),
                                                            )
                                                            .child(
                                                                div()
                                                                    .text_size(rems(0.72))
                                                                    .text_color(if is_sel {
                                                                        theme.foreground
                                                                    } else {
                                                                        theme.muted_foreground
                                                                    })
                                                                    .child(tab.title.clone()),
                                                            )
                                                            .when(tab_count > 1, |pill| {
                                                                pill.child(
                                                                    div()
                                                                        .id(("term-tab-x", tab.id))
                                                                        .on_mouse_down(
                                                                            MouseButton::Left,
                                                                            |_, _, cx| {
                                                                                cx.stop_propagation();
                                                                            },
                                                                        )
                                                                        .on_click(cx.listener(
                                                                            move |this, _, _, cx| {
                                                                                this.close_terminal_tab(
                                                                                    idx, cx,
                                                                                );
                                                                            },
                                                                        ))
                                                                        .child(
                                                                            Icon::new(
                                                                                IconName::Close,
                                                                            )
                                                                            .size(rems(0.7))
                                                                            .text_color(
                                                                                theme
                                                                                    .muted_foreground,
                                                                            ),
                                                                        ),
                                                                )
                                                            })
                                                    },
                                                ))
                                                .child(
                                                    Button::new("new-term-tab")
                                                        .small()
                                                        .ghost()
                                                        .icon(IconName::Plus)
                                                        .tooltip("New Interactive Terminal")
                                                        .on_click(cx.listener(
                                                            |this, _, window, cx| {
                                                                this.spawn_terminal_tab(
                                                                    true, window, cx,
                                                                );
                                                            },
                                                        )),
                                                ),
                                        )
                                        .child(
                                            h_flex()
                                                .gap_1()
                                                .items_center()
                                                .child(
                                                    div()
                                                        .max_w(px(200.))
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_size(rems(0.68))
                                                        .text_color(theme.muted_foreground)
                                                        .truncate()
                                                        .child(shorten_path_for_display(
                                                            active_cwd,
                                                            &self.workspace_root,
                                                        )),
                                                )
                                                .when(is_pty, |row| {
                                                    row.child(
                                                        div()
                                                            .px(px(4.))
                                                            .py(px(1.))
                                                            .rounded(px(3.))
                                                            .bg(palette.badge_ok_fg.opacity(0.18))
                                                            .text_size(rems(0.64))
                                                            .text_color(palette.badge_ok_fg)
                                                            .child("PTY"),
                                                    )
                                                })
                                                .child(
                                                    Button::new("term-ctrl-c")
                                                        .small()
                                                        .ghost()
                                                        .label("Ctrl+C")
                                                        .tooltip("Send interrupt (\\x03) to shell")
                                                        .on_click(cx.listener(|this, _, _, cx| {
                                                            this.send_terminal_interrupt(cx);
                                                        })),
                                                )
                                                .when(self.terminal_script_running, |row| {
                                                    row.child(
                                                        Button::new("term-stop")
                                                            .small()
                                                            .ghost()
                                                            .icon(IconName::Square)
                                                            .label("Stop")
                                                            .tooltip("Stop Running Script")
                                                            .on_click(cx.listener(
                                                                |this, _, _, cx| {
                                                                    this.stop_terminal_command(cx);
                                                                },
                                                            )),
                                                    )
                                                })
                                                .child(
                                                    Button::new("term-clear")
                                                        .small()
                                                        .ghost()
                                                        .icon(IconName::Delete)
                                                        .tooltip("Clear Active Terminal")
                                                        .on_click(cx.listener(|this, _, _, cx| {
                                                            if let Some(tab) = this
                                                                .terminal_tabs
                                                                .get_mut(this.active_terminal_tab)
                                                            {
                                                                tab.clear();
                                                                if let Some(ref session) =
                                                                    tab.session
                                                                {
                                                                    let _ =
                                                                        session.send_bytes(b"\x0c");
                                                                }
                                                            }
                                                            cx.notify();
                                                        })),
                                                ),
                                        ),
                                )
                                .child({
                                    let is_focused_pred = self.terminal_focus_handle.clone();
                                    let focus_border = palette.ochre_accent.opacity(0.45);
                                    div()
                                        .id(("term-viewport", active_tab_id))
                                        .flex_1()
                                        .min_h_0()
                                        .w_full()
                                        .px_3()
                                        .py_2()
                                        .bg(theme.background)
                                        .border_l_2()
                                        .border_color(theme.transparent)
                                        .focus(|s| s.border_color(focus_border))
                                        .track_focus(&self.terminal_focus_handle)
                                        .track_scroll(&scroll_handle)
                                        .overflow_y_scroll()
                                        .cursor_text()
                                        .font_family(theme.mono_font_family.clone())
                                        .text_size(theme.mono_font_size)
                                        .line_height(rems(1.35))
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(move |this, _, window, cx| {
                                                this.ensure_terminal_session(
                                                    active_tab_id,
                                                    window,
                                                    cx,
                                                );
                                                this.terminal_focus_handle.focus(window, cx);
                                                cx.notify();
                                            }),
                                        )
                                        .on_key_down(cx.listener(
                                            |this, ev: &KeyDownEvent, window, cx| {
                                                let ks = &ev.keystroke;
                                                let key = ks.key.as_str();
                                                let m = &ks.modifiers;
                                                // Let global IDE shortcuts pass through.
                                                let is_app_shortcut = (m.control || m.platform)
                                                    && (matches!(key, "`" | "=" | "+" | "-" | "0")
                                                        || (m.shift
                                                            && key.eq_ignore_ascii_case("p")));
                                                if is_app_shortcut {
                                                    return;
                                                }
                                                // Support Ctrl+Shift+V / Cmd+V paste.
                                                if (m.control
                                                    && m.shift
                                                    && key.eq_ignore_ascii_case("v"))
                                                    || (m.platform
                                                        && key.eq_ignore_ascii_case("v"))
                                                {
                                                    if let Some(text) = cx
                                                        .read_from_clipboard()
                                                        .and_then(|item| item.text())
                                                        .filter(|s| !s.is_empty())
                                                    {
                                                        this.send_terminal_bytes(
                                                            text.as_bytes(),
                                                            window,
                                                            cx,
                                                        );
                                                        cx.stop_propagation();
                                                    }
                                                    return;
                                                }
                                                if let Some(bytes) = keystroke_to_pty_bytes(
                                                    key,
                                                    ks.key_char.as_deref(),
                                                    m.control,
                                                    m.alt,
                                                    m.shift,
                                                    m.platform,
                                                ) {
                                                    this.send_terminal_bytes(&bytes, window, cx);
                                                    cx.stop_propagation();
                                                }
                                            },
                                        ))
                                        .child(
                                            v_flex()
                                                .w_full()
                                                .min_h_full()
                                                .children(active_rows.into_iter().map(|row| {
                                                    render_terminal_row(
                                                        &row,
                                                        is_focused_pred.is_focused(window),
                                                        theme,
                                                        palette,
                                                    )
                                                })),
                                        )
                                }),
                        )
                    }
                    BottomDrawerTab::Problems => {
                        let problems = self.lsp_manager.all_diagnostics();
                        body.child(
                        v_flex()
                            .size_full()
                            .p_2()
                            .gap(px(2.))
                            .overflow_y_scrollbar()
                            .when(problems.is_empty(), |col| {
                                col.child(
                                    div()
                                        .px_2()
                                        .py_2()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("No problems detected in workspace."),
                                )
                            })
                            .children(problems.into_iter().enumerate().map(|(idx, prob)| {
                                let is_err = prob.severity == DiagnosticSeverity::ERROR;
                                let is_warn = prob.severity == DiagnosticSeverity::WARNING;
                                let color = if is_err {
                                    palette.badge_err_fg
                                } else if is_warn {
                                    palette.badge_warn_fg
                                } else {
                                    theme.muted_foreground
                                };
                                let icon = if is_err {
                                    LucideIcon::CircleAlert
                                } else {
                                    LucideIcon::TriangleAlert
                                };
                                let loc_label = format!(
                                    "{}:{}:{}",
                                    shorten_path_for_display(&prob.path, &self.workspace_root),
                                    prob.line,
                                    prob.col
                                );
                                let p_path = prob.path.clone();
                                let p_line = prob.line;
                                let p_col = prob.col;
                                h_flex()
                                    .id(("prob-row", idx))
                                    .w_full()
                                    .px_2()
                                    .py(px(3.))
                                    .gap_2()
                                    .items_center()
                                    .rounded(px(3.))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent.opacity(0.6)))
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.open_file_at_location(
                                            p_path.clone(),
                                            p_line,
                                            p_col,
                                            window,
                                            cx,
                                        );
                                    }))
                                    .child(Icon::new(icon).size(px(12.)).text_color(color))
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .text_xs()
                                            .text_color(theme.foreground)
                                            .truncate()
                                            .child(prob.message),
                                    )
                                    .when_some(prob.source, |r, src| {
                                        r.child(
                                            div()
                                                .text_size(px(10.))
                                                .text_color(theme.muted_foreground)
                                                .child(src),
                                        )
                                    })
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(palette.ochre_accent)
                                            .child(loc_label),
                                    )
                            })),
                    )
                    }
                    BottomDrawerTab::Debug => {
                        let (status_label, status_bg, status_fg, stopped_tid, is_active) =
                            match &self.debug_status {
                                DebugSessionStatus::Idle => (
                                    "Idle".to_string(),
                                    palette.badge_info_bg,
                                    theme.muted_foreground,
                                    None,
                                    false,
                                ),
                                DebugSessionStatus::Launching => (
                                    "Launching".to_string(),
                                    palette.badge_warn_bg,
                                    palette.badge_warn_fg,
                                    None,
                                    true,
                                ),
                                DebugSessionStatus::Running => (
                                    "Running".to_string(),
                                    palette.badge_ok_fg.opacity(0.18),
                                    palette.badge_ok_fg,
                                    None,
                                    true,
                                ),
                                DebugSessionStatus::Stopped { thread_id, reason } => (
                                    format!("Stopped ({reason})"),
                                    palette.badge_warn_bg,
                                    palette.badge_warn_fg,
                                    Some(*thread_id),
                                    true,
                                ),
                                DebugSessionStatus::Terminated => (
                                    "Terminated".to_string(),
                                    palette.badge_info_bg,
                                    theme.muted_foreground,
                                    None,
                                    false,
                                ),
                            };
                        let is_stopped = stopped_tid.is_some();

                        body.child(
                            v_flex()
                                .size_full()
                                .child(
                                    h_flex()
                                        .w_full()
                                        .h(rems(2.0))
                                        .px_2()
                                        .gap_1()
                                        .justify_between()
                                        .items_center()
                                        .border_b_1()
                                        .border_color(theme.border)
                                        .bg(palette.surface_card)
                                        .child(
                                            h_flex()
                                                .gap_1()
                                                .items_center()
                                                .child(
                                                    Button::new("dbg-launch")
                                                        .small()
                                                        .ghost()
                                                        .icon(LucideIcon::Bug)
                                                        .label("Debug File")
                                                        .tooltip("Debug Active File (Ctrl+F5)")
                                                        .on_click(cx.listener(
                                                            |this, _, window, cx| {
                                                                this.debug_active_file(window, cx);
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new("dbg-continue")
                                                        .small()
                                                        .ghost()
                                                        .icon(IconName::Play)
                                                        .disabled(!is_stopped)
                                                        .tooltip("Continue")
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                if let (Some(cl), Some(tid)) = (
                                                                    this.debug_client.as_ref(),
                                                                    stopped_tid,
                                                                ) {
                                                                    cl.continue_exec(tid);
                                                                    cx.notify();
                                                                }
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new("dbg-pause")
                                                        .small()
                                                        .ghost()
                                                        .icon(LucideIcon::Pause)
                                                        .disabled(
                                                            !matches!(
                                                                self.debug_status,
                                                                DebugSessionStatus::Running
                                                            ),
                                                        )
                                                        .tooltip("Pause")
                                                        .on_click(cx.listener(
                                                            |this, _, _, cx| {
                                                                if let Some(ref cl) =
                                                                    this.debug_client
                                                                {
                                                                    cl.pause(1);
                                                                    cx.notify();
                                                                }
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new("dbg-step-over")
                                                        .small()
                                                        .ghost()
                                                        .icon(LucideIcon::StepForward)
                                                        .disabled(!is_stopped)
                                                        .tooltip("Step Over")
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                if let (Some(cl), Some(tid)) = (
                                                                    this.debug_client.as_ref(),
                                                                    stopped_tid,
                                                                ) {
                                                                    cl.step_over(tid);
                                                                    cx.notify();
                                                                }
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new("dbg-step-into")
                                                        .small()
                                                        .ghost()
                                                        .icon(LucideIcon::SkipForward)
                                                        .disabled(!is_stopped)
                                                        .tooltip("Step Into")
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                if let (Some(cl), Some(tid)) = (
                                                                    this.debug_client.as_ref(),
                                                                    stopped_tid,
                                                                ) {
                                                                    cl.step_into(tid);
                                                                    cx.notify();
                                                                }
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new("dbg-step-out")
                                                        .small()
                                                        .ghost()
                                                        .icon(LucideIcon::Undo2)
                                                        .disabled(!is_stopped)
                                                        .tooltip("Step Out")
                                                        .on_click(cx.listener(
                                                            move |this, _, _, cx| {
                                                                if let (Some(cl), Some(tid)) = (
                                                                    this.debug_client.as_ref(),
                                                                    stopped_tid,
                                                                ) {
                                                                    cl.step_out(tid);
                                                                    cx.notify();
                                                                }
                                                            },
                                                        )),
                                                )
                                                .child(
                                                    Button::new("dbg-stop")
                                                        .small()
                                                        .ghost()
                                                        .icon(IconName::Square)
                                                        .disabled(!is_active)
                                                        .tooltip("Stop Debug Session")
                                                        .on_click(cx.listener(
                                                            |this, _, window, cx| {
                                                                this.stop_debug_session(window, cx);
                                                            },
                                                        )),
                                                ),
                                        )
                                        .child(
                                            div()
                                                .px(px(6.))
                                                .py(px(1.))
                                                .rounded(px(3.))
                                                .bg(status_bg)
                                                .text_size(px(10.5))
                                                .text_color(status_fg)
                                                .child(status_label),
                                        ),
                                )
                                .child(
                                    h_flex()
                                        .flex_1()
                                        .min_h_0()
                                        .w_full()
                                        .child(
                                            // Call Stack + Breakpoints column
                                            v_flex()
                                                .w(px(230.))
                                                .h_full()
                                                .border_r_1()
                                                .border_color(theme.border)
                                                .overflow_y_scrollbar()
                                                .p_2()
                                                .gap_1()
                                                .child(
                                                    div()
                                                        .text_size(px(10.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.muted_foreground)
                                                        .child("CALL STACK"),
                                                )
                                                .when(self.debug_stack.is_empty(), |c| {
                                                    c.child(
                                                        div()
                                                            .text_size(px(10.5))
                                                            .text_color(theme.muted_foreground)
                                                            .child("(not stopped)"),
                                                    )
                                                })
                                                .children(self.debug_stack.iter().enumerate().map(
                                                    |(idx, fr)| {
                                                        let fid = fr.id;
                                                        let fpath = fr.path.clone();
                                                        let fline = fr.line;
                                                        let fcol = fr.col.max(1);
                                                        let is_sel =
                                                            self.debug_selected_frame == Some(fid);
                                                        v_flex()
                                                            .id(("dbg-frame", idx))
                                                            .px_1()
                                                            .py(px(2.))
                                                            .rounded(px(2.))
                                                            .when(is_sel, |r| {
                                                                r.bg(theme.list_active)
                                                            })
                                                            .cursor_pointer()
                                                            .hover(|s| s.bg(theme.accent))
                                                            .on_click(cx.listener(
                                                                move |this, _, window, cx| {
                                                                    this.debug_selected_frame =
                                                                        Some(fid);
                                                                    if let Some(ref cl) =
                                                                        this.debug_client
                                                                    {
                                                                        cl.select_frame_variables(
                                                                            fid,
                                                                        );
                                                                    }
                                                                    if let Some(ref p) = fpath {
                                                                        this.open_file_at_location(
                                                                            p.clone(),
                                                                            fline,
                                                                            fcol,
                                                                            window,
                                                                            cx,
                                                                        );
                                                                    }
                                                                    cx.notify();
                                                                },
                                                            ))
                                                            .child(
                                                                div()
                                                                    .text_size(px(11.))
                                                                    .text_color(theme.foreground)
                                                                    .truncate()
                                                                    .child(fr.name.clone()),
                                                            )
                                                            .when_some(fr.path.as_ref(), |col, p| {
                                                                col.child(
                                                                    div()
                                                                        .text_size(px(10.))
                                                                        .text_color(
                                                                            theme.muted_foreground,
                                                                        )
                                                                        .truncate()
                                                                        .child(format!(
                                                                            "{}:{}",
                                                                            shorten_path_for_display(
                                                                                p,
                                                                                &self
                                                                                    .workspace_root
                                                                            ),
                                                                            fline
                                                                        )),
                                                                )
                                                            })
                                                    },
                                                ))
                                                .child(
                                                    div()
                                                        .pt_2()
                                                        .text_size(px(10.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.muted_foreground)
                                                        .child(format!(
                                                            "BREAKPOINTS ({})",
                                                            self.debug_breakpoints.len()
                                                        )),
                                                )
                                                .children(
                                                    self.debug_breakpoints.iter().enumerate().map(
                                                        |(idx, bp)| {
                                                            let bp_path = bp.path.clone();
                                                            let bp_path_rm = bp.path.clone();
                                                            let bp_line = bp.line;
                                                            h_flex()
                                                                .id(("dbg-bp", idx))
                                                                .justify_between()
                                                                .items_center()
                                                                .gap_1()
                                                                .px_1()
                                                                .rounded(px(2.))
                                                                .cursor_pointer()
                                                                .hover(|s| s.bg(theme.accent))
                                                                .on_click(cx.listener(
                                                                    move |this, _, window, cx| {
                                                                        this.open_file_at_location(
                                                                            bp_path.clone(),
                                                                            bp_line,
                                                                            1,
                                                                            window,
                                                                            cx,
                                                                        );
                                                                    },
                                                                ))
                                                                .child(
                                                                    div()
                                                                        .font_family(
                                                                            theme
                                                                                .mono_font_family
                                                                                .clone(),
                                                                        )
                                                                        .text_size(px(10.5))
                                                                        .text_color(
                                                                            theme.foreground,
                                                                        )
                                                                        .truncate()
                                                                        .child(format!(
                                                                            "{}:{}",
                                                                            shorten_path_for_display(
                                                                                &bp.path,
                                                                                &self
                                                                                    .workspace_root
                                                                            ),
                                                                            bp_line
                                                                        )),
                                                                )
                                                                .child(
                                                                    Button::new(("dbg-bp-rm", idx))
                                                                        .small()
                                                                        .ghost()
                                                                        .icon(IconName::Close)
                                                                        .tooltip(
                                                                            "Remove Breakpoint",
                                                                        )
                                                                        .on_click(cx.listener(
                                                                            move |this, _, _, cx| {
                                                                                this.remove_breakpoint_entry(
                                                                                    bp_path_rm
                                                                                        .clone(),
                                                                                    bp_line,
                                                                                    cx,
                                                                                );
                                                                            },
                                                                        )),
                                                                )
                                                        },
                                                    ),
                                                ),
                                        )
                                        .child(
                                            // Variables + Watch column
                                            v_flex()
                                                .w(px(260.))
                                                .h_full()
                                                .border_r_1()
                                                .border_color(theme.border)
                                                .p_2()
                                                .gap_1()
                                                .overflow_y_scrollbar()
                                                .child(
                                                    div()
                                                        .text_size(px(10.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.muted_foreground)
                                                        .child("VARIABLES"),
                                                )
                                                .children(self.debug_variables.iter().map(|v| {
                                                    h_flex()
                                                        .gap_1()
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_size(px(10.5))
                                                        .child(
                                                            div()
                                                                .text_color(palette.ochre_accent)
                                                                .child(format!("{}:", v.name)),
                                                        )
                                                        .child(
                                                            div()
                                                                .flex_1()
                                                                .min_w_0()
                                                                .text_color(theme.foreground)
                                                                .truncate()
                                                                .child(v.value.clone()),
                                                        )
                                                }))
                                                .child(
                                                    div()
                                                        .pt_2()
                                                        .text_size(px(10.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.muted_foreground)
                                                        .child("WATCH"),
                                                )
                                                .child(Input::new(&self.debug_watch_input).xsmall())
                                                .children(self.debug_watches.iter().map(
                                                    |(expr, res)| {
                                                        h_flex()
                                                            .gap_1()
                                                            .font_family(
                                                                theme.mono_font_family.clone(),
                                                            )
                                                            .text_size(px(10.5))
                                                            .child(
                                                                div()
                                                                    .text_color(
                                                                        palette.ochre_accent,
                                                                    )
                                                                    .child(format!("{expr} =")),
                                                            )
                                                            .child(
                                                                div()
                                                                    .flex_1()
                                                                    .min_w_0()
                                                                    .text_color(theme.foreground)
                                                                    .truncate()
                                                                    .child(res.clone()),
                                                            )
                                                    },
                                                )),
                                        )
                                        .child(
                                            // Debug output log
                                            v_flex()
                                                .flex_1()
                                                .min_w_0()
                                                .h_full()
                                                .p_2()
                                                .gap(px(1.))
                                                .overflow_y_scrollbar()
                                                .font_family(theme.mono_font_family.clone())
                                                .text_xs()
                                                .child(
                                                    div()
                                                        .text_size(px(10.))
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.muted_foreground)
                                                        .child("DEBUG OUTPUT"),
                                                )
                                                .children(self.debug_output.iter().map(
                                                    |(cat, text)| {
                                                        let col = if cat == "stderr"
                                                            || cat == "error"
                                                        {
                                                            palette.badge_err_fg
                                                        } else {
                                                            theme.foreground
                                                        };
                                                        div()
                                                            .text_color(col)
                                                            .child(text.trim_end().to_string())
                                                    },
                                                )),
                                        ),
                                ),
                        )
                    }
                    BottomDrawerTab::Telemetry => body.child(
                        v_flex()
                            .size_full()
                            .p_3()
                            .gap_3()
                            .overflow_y_scrollbar()
                            .map(|col| {
                                let Some(ref snap) = self.telemetry else {
                                    return col.child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("Waiting for telemetry probe..."),
                                    );
                                };
                                col.child(
                                    h_flex()
                                        .w_full()
                                        .pb_2()
                                        .gap_6()
                                        .border_b_1()
                                        .border_color(theme.border)
                                        .children([
                                            kv_card(
                                                "CPU",
                                                format!("{:.1}%", snap.cpu_usage_pct),
                                                theme,
                                                palette,
                                            ),
                                            kv_card(
                                                "RAM",
                                                format!(
                                                    "{:.0} / {:.0} MB",
                                                    snap.ram_used_mb, snap.ram_total_mb
                                                ),
                                                theme,
                                                palette,
                                            ),
                                            kv_card(
                                                "Process VmRSS",
                                                format!("{:.1} MB", snap.process_rss_mb),
                                                theme,
                                                palette,
                                            ),
                                            kv_card(
                                                "GPU",
                                                snap.gpu_name.clone().unwrap_or_else(|| {
                                                    "CPU / Fallback".to_string()
                                                }),
                                                theme,
                                                palette,
                                            ),
                                        ]),
                                )
                                .child(
                                    h_flex()
                                        .w_full()
                                        .h(px(56.))
                                        .gap(px(2.))
                                        .items_end()
                                        .p_1()
                                        .border_1()
                                        .border_color(theme.border)
                                        .bg(palette.surface_card)
                                        .children(self.telemetry_cpu_history.iter().map(|cpu| {
                                            let h = ((cpu / 100.0) * 44.0).max(2.0);
                                            div()
                                                .flex_1()
                                                .h(px(h))
                                                .rounded(px(1.))
                                                .bg(palette.ochre_accent)
                                        })),
                                )
                            }),
                    ),
                    BottomDrawerTab::Logs => {
                        let visible = filter_log_entries(&self.logs, self.log_filter);
                        body.child(
                            v_flex()
                                .size_full()
                                .p_2()
                                .gap(px(3.))
                                .overflow_y_scrollbar()
                                .font_family(theme.mono_font_family.clone())
                                .text_xs()
                                .when(visible.is_empty(), |col| {
                                    col.child(
                                        div()
                                            .px_2()
                                            .py_2()
                                            .text_color(theme.muted_foreground)
                                            .child(
                                                "No log or error entries matching active filter.",
                                            ),
                                    )
                                })
                                .children(visible.into_iter().map(|entry| {
                                    let (lvl_lbl, lvl_bg, lvl_fg) = match entry.level {
                                        LogLevel::Error => {
                                            ("ERR", palette.badge_err_bg, palette.badge_err_fg)
                                        }
                                        LogLevel::Warn => {
                                            ("WRN", palette.badge_warn_bg, palette.badge_warn_fg)
                                        }
                                        LogLevel::Info => {
                                            ("INF", palette.badge_info_bg, palette.badge_info_fg)
                                        }
                                    };
                                    h_flex()
                                        .w_full()
                                        .px_2()
                                        .py(px(3.))
                                        .gap_2()
                                        .items_start()
                                        .rounded(px(4.))
                                        .when(entry.level == LogLevel::Error, |r| {
                                            r.bg(palette.badge_err_bg.opacity(0.35))
                                        })
                                        .when(entry.level == LogLevel::Warn, |r| {
                                            r.bg(palette.badge_warn_bg.opacity(0.25))
                                        })
                                        .child(
                                            div()
                                                .text_color(theme.muted_foreground)
                                                .child(entry.timestamp.clone()),
                                        )
                                        .child(
                                            div()
                                                .px(px(4.))
                                                .rounded(px(3.))
                                                .bg(lvl_bg)
                                                .text_size(px(10.))
                                                .text_color(lvl_fg)
                                                .child(lvl_lbl),
                                        )
                                        .child(
                                            div()
                                                .text_color(palette.ochre_accent)
                                                .child(format!("[{}]", entry.source)),
                                        )
                                        .child(
                                            div()
                                                .flex_1()
                                                .min_w_0()
                                                .text_color(if entry.level == LogLevel::Error {
                                                    palette.badge_err_fg
                                                } else {
                                                    theme.foreground
                                                })
                                                .child(entry.message.clone()),
                                        )
                                })),
                        )
                    }
                }
            }))
    }

    fn render_status_bar(&self) -> impl IntoElement {
        self.status_bar.clone()
    }

    fn render_command_palette(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let query = self.palette_input.read(cx).value().to_string();
        let filtered = filter_palette_commands(&query, &self.all_commands);

        div()
            .id("command-palette-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .justify_center()
            .pt(px(46.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.palette_open = false;
                    cx.notify();
                }),
            )
            .child(
                v_flex()
                    .id("command-palette-box")
                    .w(px(500.))
                    .max_h(px(340.))
                    .rounded(px(4.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.popover)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .p(px(6.))
                            .border_b_1()
                            .border_color(theme.border)
                            .child(Input::new(&self.palette_input).xsmall()),
                    )
                    .child(
                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scrollbar()
                            .py_1()
                            .children(filtered.into_iter().enumerate().map(|(idx, cmd)| {
                                let cmd_id = cmd.id;
                                let is_sel = idx == self.palette_selected;
                                h_flex()
                                    .id(("pal-cmd", idx))
                                    .w_full()
                                    .h(px(26.))
                                    .px_3()
                                    .justify_between()
                                    .items_center()
                                    .bg(if is_sel {
                                        palette.ochre_soft_bg
                                    } else {
                                        theme.popover
                                    })
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, window, cx| {
                                            this.palette_open = false;
                                            this.run_palette_command(cmd_id, window, cx);
                                        }),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(theme.foreground)
                                            .truncate()
                                            .child(cmd.title),
                                    )
                                    .when(!cmd.shortcut.is_empty(), |r| {
                                        r.child(
                                            div()
                                                .font_family(theme.mono_font_family.clone())
                                                .text_size(px(11.))
                                                .text_color(theme.muted_foreground)
                                                .child(cmd.shortcut),
                                        )
                                    })
                            })),
                    ),
            )
    }

    fn render_quick_open(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let query = self.quick_open_input.read(cx).value().to_string();
        let matches = fuzzy_find_workspace_files(&query, &self.workspace_scan.nodes, 50);

        div()
            .id("quick-open-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .justify_center()
            .pt(px(46.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.quick_open_open = false;
                    cx.notify();
                }),
            )
            .child(
                v_flex()
                    .id("quick-open-box")
                    .w(px(520.))
                    .max_h(px(360.))
                    .rounded(px(4.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.popover)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .child(
                        div()
                            .p(px(6.))
                            .border_b_1()
                            .border_color(theme.border)
                            .child(Input::new(&self.quick_open_input).xsmall()),
                    )
                    .child(
                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scrollbar()
                            .py_1()
                            .when(matches.is_empty(), |list| {
                                list.child(
                                    div()
                                        .px_3()
                                        .py_3()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("No matching files"),
                                )
                            })
                            .children(matches.into_iter().enumerate().map(|(idx, m)| {
                                let path = m.path.clone();
                                let is_sel = idx == self.quick_open_selected;
                                h_flex()
                                    .id(("qo-item", idx))
                                    .w_full()
                                    .h(px(26.))
                                    .px_3()
                                    .gap_2()
                                    .justify_between()
                                    .items_center()
                                    .bg(if is_sel {
                                        palette.ochre_soft_bg
                                    } else {
                                        theme.popover
                                    })
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, window, cx| {
                                            this.quick_open_open = false;
                                            this.selected_file = Some(path.clone());
                                            this.open_file(
                                                path.clone(),
                                                PaneTarget::Left,
                                                window,
                                                cx,
                                            );
                                        }),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(theme.foreground)
                                            .child(m.name),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground)
                                            .truncate()
                                            .child(m.relative_path),
                                    )
                            })),
                    ),
            )
    }

    fn render_outline_modal(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let symbols = self.filtered_outline_symbols(cx);
        div()
            .id("outline-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .justify_center()
            .pt(px(46.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.outline_open = false;
                    cx.notify();
                }),
            )
            .child(
                v_flex()
                    .id("outline-box")
                    .w(px(500.))
                    .max_h(px(360.))
                    .rounded(px(4.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.popover)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .p(px(6.))
                            .gap_2()
                            .items_center()
                            .border_b_1()
                            .border_color(theme.border)
                            .child(
                                Icon::new(LucideIcon::ListTree)
                                    .size(px(13.))
                                    .text_color(palette.ochre_accent),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.outline_input).xsmall()),
                            ),
                    )
                    .child(
                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scrollbar()
                            .py_1()
                            .when(self.outline_loading, |list| {
                                list.child(
                                    div()
                                        .px_3()
                                        .py_3()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("Loading document symbols..."),
                                )
                            })
                            .when_some(self.outline_error.as_ref(), |list, err| {
                                list.child(
                                    div()
                                        .px_3()
                                        .py_3()
                                        .text_xs()
                                        .text_color(palette.badge_err_fg)
                                        .child(err.clone()),
                                )
                            })
                            .when(
                                !self.outline_loading
                                    && self.outline_error.is_none()
                                    && symbols.is_empty(),
                                |list| {
                                    list.child(
                                        div()
                                            .px_3()
                                            .py_3()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("No symbols found"),
                                    )
                                },
                            )
                            .children(symbols.into_iter().enumerate().map(|(idx, sym)| {
                                let is_sel = idx == self.outline_selected;
                                let line = sym.line;
                                let col = sym.col;
                                let indent = px((sym.depth as f32) * 12.0);
                                h_flex()
                                    .id(("outline-sym", idx))
                                    .w_full()
                                    .h(px(24.))
                                    .pl(px(12.) + indent)
                                    .pr_3()
                                    .justify_between()
                                    .items_center()
                                    .bg(if is_sel {
                                        palette.ochre_soft_bg
                                    } else {
                                        theme.popover
                                    })
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, window, cx| {
                                            this.outline_open = false;
                                            if let Some(TabKind::Editor(ed)) =
                                                this.active_tab().map(|t| t.kind.clone())
                                            {
                                                ed.update(cx, |v, cx| {
                                                    v.jump_to_line_col(line, col, window, cx)
                                                });
                                            }
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        h_flex()
                                            .gap_2()
                                            .items_center()
                                            .min_w_0()
                                            .child(
                                                div()
                                                    .text_size(px(10.))
                                                    .text_color(palette.ochre_accent)
                                                    .child(sym.kind),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(12.))
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(sym.name),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground)
                                            .child(format!(":{line}")),
                                    )
                            })),
                    ),
            )
    }

    fn render_code_actions_modal(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id("code-actions-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .justify_center()
            .pt(px(46.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.code_actions_open = false;
                    cx.notify();
                }),
            )
            .child(
                v_flex()
                    .id("code-actions-box")
                    .w(px(480.))
                    .max_h(px(300.))
                    .rounded(px(4.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.popover)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .px_3()
                            .py_2()
                            .gap_2()
                            .items_center()
                            .border_b_1()
                            .border_color(theme.border)
                            .child(
                                Icon::new(LucideIcon::Sparkles)
                                    .size(px(13.))
                                    .text_color(palette.ochre_accent),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.foreground)
                                    .child("Code Actions / Quick Fix"),
                            ),
                    )
                    .child(
                        v_flex()
                            .flex_1()
                            .min_h_0()
                            .overflow_y_scrollbar()
                            .py_1()
                            .when(self.code_actions_loading, |list| {
                                list.child(
                                    div()
                                        .px_3()
                                        .py_3()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("Fetching code actions..."),
                                )
                            })
                            .when_some(self.code_actions_error.as_ref(), |list, err| {
                                list.child(
                                    div()
                                        .px_3()
                                        .py_3()
                                        .text_xs()
                                        .text_color(palette.badge_err_fg)
                                        .child(err.clone()),
                                )
                            })
                            .when(
                                !self.code_actions_loading
                                    && self.code_actions_error.is_none()
                                    && self.code_actions.is_empty(),
                                |list| {
                                    list.child(
                                        div()
                                            .px_3()
                                            .py_3()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("No code actions available at cursor"),
                                    )
                                },
                            )
                            .children(self.code_actions.iter().enumerate().map(|(idx, act)| {
                                let is_sel = idx == self.code_actions_selected;
                                h_flex()
                                    .id(("ca-item", idx))
                                    .w_full()
                                    .h(px(26.))
                                    .px_3()
                                    .justify_between()
                                    .items_center()
                                    .bg(if is_sel {
                                        palette.ochre_soft_bg
                                    } else {
                                        theme.popover
                                    })
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, window, cx| {
                                            this.apply_code_action_at(idx, window, cx);
                                        }),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(12.))
                                            .text_color(theme.foreground)
                                            .truncate()
                                            .child(act.title.clone()),
                                    )
                                    .when_some(act.kind.clone(), |r, kind| {
                                        r.child(
                                            div()
                                                .text_size(px(10.))
                                                .text_color(theme.muted_foreground)
                                                .child(kind),
                                        )
                                    })
                            })),
                    ),
            )
    }

    fn render_rename_modal(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id("rename-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .flex()
            .justify_center()
            .pt(px(90.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.rename_open = false;
                    cx.notify();
                }),
            )
            .child(
                v_flex()
                    .id("rename-box")
                    .w(px(380.))
                    .p_3()
                    .gap_2()
                    .rounded(px(4.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.popover)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.foreground)
                            .child("Rename Symbol"),
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .child(Input::new(&self.rename_input).xsmall()),
                            )
                            .child(
                                Button::new("rename-confirm")
                                    .xsmall()
                                    .primary()
                                    .loading(self.rename_running)
                                    .label("Rename")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.confirm_rename_symbol(window, cx);
                                    })),
                            ),
                    )
                    .when_some(self.rename_error.as_ref(), |col, err| {
                        col.child(
                            div()
                                .text_xs()
                                .text_color(palette.badge_err_fg)
                                .child(err.clone()),
                        )
                    }),
            )
    }

    fn render_unsaved_confirm_modal(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let message = match &self.pending_confirm {
            Some(PendingUnsavedAction::CloseTab { pane, idx }) => {
                let title = match pane {
                    PaneTarget::Left => self.left_tabs.get(*idx),
                    PaneTarget::Right => self.right_tabs.get(*idx),
                }
                .map(|t| t.title.to_string())
                .unwrap_or_else(|| "this tab".to_string());
                format!("Do you want to save changes to '{title}' before closing?")
            }
            Some(PendingUnsavedAction::CloseOtherTabs { .. }) => {
                "One or more other tabs have unsaved changes. Save them before closing?".to_string()
            }
            Some(PendingUnsavedAction::Quit) => {
                "One or more open tabs have unsaved changes. Save them before quitting?".to_string()
            }
            None => String::new(),
        };

        div()
            .id("unsaved-backdrop")
            .absolute()
            .top_0()
            .left_0()
            .size_full()
            .bg(theme.overlay)
            .flex()
            .justify_center()
            .items_center()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.pending_confirm = None;
                    cx.notify();
                }),
            )
            .child(
                v_flex()
                    .id("unsaved-box")
                    .w(px(400.))
                    .p_4()
                    .gap_3()
                    .rounded(px(6.))
                    .border_1()
                    .border_color(theme.border)
                    .bg(theme.popover)
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(
                                Icon::new(LucideIcon::TriangleAlert)
                                    .size(px(15.))
                                    .text_color(palette.badge_warn_fg),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.foreground)
                                    .child("Unsaved Changes"),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(message),
                    )
                    .child(
                        h_flex()
                            .w_full()
                            .justify_end()
                            .gap_2()
                            .child(
                                Button::new("unsaved-cancel")
                                    .xsmall()
                                    .ghost()
                                    .label("Cancel")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.pending_confirm = None;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("unsaved-discard")
                                    .xsmall()
                                    .ghost()
                                    .label("Don't Save")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.resolve_pending_unsaved(false, cx);
                                    })),
                            )
                            .child(
                                Button::new("unsaved-save")
                                    .xsmall()
                                    .primary()
                                    .label("Save")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.resolve_pending_unsaved(true, cx);
                                    })),
                            ),
                    ),
            )
    }
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn title_toggle_btn(
    id: &'static str,
    icon: IconName,
    active: bool,
    tooltip: &'static str,
    theme: &gpui_kit::component::theme::Theme,
    on_click: impl Fn(&gpui_kit::ClickEvent, &mut Window, &mut gpui_kit::App) + 'static,
) -> impl IntoElement {
    div()
        .rounded(px(3.))
        .when(active, |d| d.bg(theme.accent))
        .child(
            Button::new(id)
                .small()
                .ghost()
                .icon(icon)
                .tooltip(tooltip)
                .on_click(on_click),
        )
}

fn pretty_param_label(key: &str) -> String {
    key.split('_')
        .filter(|s| !s.is_empty())
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn step_numeric_value(val: &serde_json::Value, delta_sign: i32) -> serde_json::Value {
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
        let step = if f.abs() < 0.05 {
            0.01
        } else if f.abs() <= 1.0 {
            0.05
        } else if f.abs() >= 10.0 {
            1.0
        } else {
            0.1
        };
        let next = ((f + f64::from(delta_sign) * step) * 10_000.0).round() / 10_000.0;
        let clamped = if f >= 0.0 { next.max(0.0) } else { next };
        return serde_json::json!(clamped);
    }
    val.clone()
}

fn format_param_for_input(val: &serde_json::Value) -> String {
    match val {
        serde_json::Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn format_picked_path(chosen: &Path, base_dir: &Path) -> String {
    if let Ok(rel) = chosen.strip_prefix(base_dir) {
        rel.to_string_lossy().replace('\\', "/")
    } else {
        chosen.to_string_lossy().into_owned()
    }
}

fn param_enum_choices(kind: &str, key: &str) -> &'static [&'static str] {
    okure_canvas_ui::param_enum_choices(kind, key)
}

fn kv_line(k: &str, v: String, theme: &gpui_kit::component::theme::Theme) -> gpui_kit::AnyElement {
    h_flex()
        .w_full()
        .justify_between()
        .text_xs()
        .gap_2()
        .child(
            div()
                .text_color(theme.muted_foreground)
                .child(k.to_string()),
        )
        .child(
            div()
                .font_family(theme.mono_font_family.clone())
                .text_color(theme.foreground)
                .truncate()
                .child(v),
        )
        .into_any_element()
}

fn kv_card(
    k: &str,
    v: String,
    theme: &gpui_kit::component::theme::Theme,
    _palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    v_flex()
        .gap(px(2.))
        .child(
            div()
                .text_xs()
                .text_color(theme.muted_foreground)
                .child(k.to_string()),
        )
        .child(
            div()
                .font_family(theme.mono_font_family.clone())
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(theme.foreground)
                .child(v),
        )
        .into_any_element()
}

fn render_node_preview(
    preview: &NodePreview,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    v_flex()
        .w_full()
        .child(
            h_flex()
                .w_full()
                .h(px(28.))
                .px_3()
                .items_center()
                .border_b_1()
                .border_color(theme.sidebar_border)
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.muted_foreground)
                        .child("LIVE PREVIEW"),
                ),
        )
        .child(v_flex().w_full().px_3().py_2().gap_2().map(|box_el| {
            match preview {
                NodePreview::MetricsSummary(map) => box_el.children(
                    map.iter()
                        .map(|(k, v)| kv_line(k, format!("{v:.4}"), theme)),
                ),
                NodePreview::LossCurve(points) => {
                    let max_val = points
                        .iter()
                        .map(|(_, y)| *y)
                        .fold(0.0_f64, f64::max)
                        .max(1e-6);
                    box_el
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(format!("{} steps logged", points.len())),
                        )
                        .child(
                            h_flex()
                                .w_full()
                                .h(px(64.))
                                .gap(px(2.))
                                .items_end()
                                .p_1()
                                .rounded(px(4.))
                                .bg(palette.surface_elevated)
                                .children(points.iter().take(32).map(|(_, y)| {
                                    let h = ((*y / max_val) * 52.0).clamp(2.0, 52.0) as f32;
                                    div()
                                        .flex_1()
                                        .h(px(h))
                                        .rounded(px(2.))
                                        .bg(palette.ochre_accent)
                                })),
                        )
                }
                NodePreview::ConfusionMatrix {
                    labels,
                    matrix,
                    metrics,
                } => box_el
                    .child(div().text_xs().text_color(theme.foreground).child(format!(
                        "Classes: {} | Rows: {}",
                        labels.join(", "),
                        matrix.len()
                    )))
                    .children(
                        metrics
                            .iter()
                            .map(|(k, v)| kv_line(k, format!("{v:.4}"), theme)),
                    ),
                NodePreview::TableSnapshot {
                    columns,
                    rows,
                    total_rows,
                } => box_el.child(div().text_xs().text_color(theme.foreground).child(format!(
                    "{} rows x {} cols (showing {})",
                    total_rows,
                    columns.len(),
                    rows.len()
                ))),
                NodePreview::TextGeneration {
                    prompt,
                    generated,
                    token_count,
                } => box_el
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(format!("Prompt ({token_count} toks): {prompt}")),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.foreground)
                            .child(generated.clone()),
                    ),
                NodePreview::ModelSummary {
                    model_kind,
                    total_params,
                    trainable_params,
                    ..
                } => box_el
                    .child(kv_line("Model", model_kind.clone(), theme))
                    .child(kv_line("Total", total_params.to_string(), theme))
                    .child(kv_line("Trainable", trainable_params.to_string(), theme)),
            }
        }))
        .into_any_element()
}

fn is_path_inside_workspace(path: &Path, workspace_root: &Path) -> bool {
    let norm_path = if path.is_dir() {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else if let (Some(parent), Some(name)) = (path.parent(), path.file_name())
        && !parent.as_os_str().is_empty()
    {
        fs::canonicalize(parent)
            .unwrap_or_else(|_| parent.to_path_buf())
            .join(name)
    } else {
        path.to_path_buf()
    };
    let canonical_ws =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    path.starts_with(workspace_root)
        || norm_path.starts_with(workspace_root)
        || path.starts_with(&canonical_ws)
        || norm_path.starts_with(&canonical_ws)
}

fn is_spec_in_workspace(spec: &KernelSpecInfo, workspace_root: &Path) -> bool {
    spec.resource_dir
        .as_deref()
        .is_some_and(|dir| is_path_inside_workspace(dir, workspace_root))
        || spec
            .argv
            .first()
            .is_some_and(|exe| is_path_inside_workspace(Path::new(exe), workspace_root))
}

fn shorten_home_path(path: &Path) -> String {
    if let Some(home) = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        && let Ok(rel) = path.strip_prefix(&home)
    {
        let rel_str = rel.to_string_lossy();
        if rel_str.is_empty() {
            return "~".to_string();
        }
        return format!("~/{rel_str}");
    }
    path.display().to_string()
}

fn shorten_path_for_display(path: &Path, workspace_root: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(workspace_root) {
        let rel_str = rel.to_string_lossy();
        if !rel_str.is_empty() {
            return rel_str.into_owned();
        }
    }
    let canonical_ws =
        fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    if let Ok(rel) = path.strip_prefix(&canonical_ws) {
        let rel_str = rel.to_string_lossy();
        if !rel_str.is_empty() {
            return rel_str.into_owned();
        }
    }
    shorten_home_path(path)
}

fn format_kernel_endpoint_label(spec: &KernelSpecInfo, workspace_root: &Path) -> String {
    if is_spec_in_workspace(spec, workspace_root) {
        let target = spec
            .argv
            .first()
            .map(PathBuf::from)
            .or_else(|| spec.resource_dir.clone());
        if let Some(path) = target {
            return shorten_path_for_display(&path, workspace_root);
        }
        return "workspace".to_string();
    }

    if let Some(exe) = spec.argv.first() {
        return shorten_home_path(Path::new(exe));
    }

    spec.environment_hint
        .clone()
        .unwrap_or_else(|| "global".to_string())
}

fn short_git_ref_label(refs: &[String]) -> Option<String> {
    for raw in refs {
        if let Some(branch) = raw.strip_prefix("HEAD -> ") {
            let trimmed = branch.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    for raw in refs {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed == "HEAD" || trimmed.starts_with("origin/HEAD") {
            continue;
        }
        if let Some(tag) = trimmed.strip_prefix("tag: ") {
            return Some(tag.trim().to_string());
        }
        return Some(trimmed.to_string());
    }
    None
}

fn git_graph_lane_color(color_idx: usize, is_dark: bool) -> Hsla {
    const DARK_LANES: [(f32, f32, f32); 6] = [
        (0.71, 0.62, 0.64), // violet (main)
        (0.47, 0.56, 0.54), // teal
        (0.36, 0.54, 0.54), // emerald
        (0.62, 0.62, 0.62), // indigo-blue
        (0.08, 0.72, 0.58), // ochre
        (0.84, 0.54, 0.64), // orchid
    ];
    const LIGHT_LANES: [(f32, f32, f32); 6] = [
        (0.71, 0.54, 0.46), // violet (main)
        (0.47, 0.62, 0.36), // teal
        (0.36, 0.56, 0.36), // emerald
        (0.62, 0.58, 0.46), // indigo-blue
        (0.08, 0.74, 0.42), // ochre
        (0.84, 0.52, 0.46), // orchid
    ];
    let palette = if is_dark { &DARK_LANES } else { &LIGHT_LANES };
    let (h, s, l) = palette[color_idx % palette.len()];
    hsla(h, s, l, 1.0)
}

fn render_git_graph_cell(
    row: GitGraphRow,
    width: f32,
    height: f32,
    is_dark: bool,
    surface_bg: Hsla,
) -> AnyElement {
    canvas(
        move |_, _, _| {},
        move |bounds: Bounds<gpui_kit::Pixels>, _, window, _| {
            let origin_x: f32 = bounds.origin.x.into();
            let origin_y: f32 = bounds.origin.y.into();
            let h: f32 = bounds.size.height.into();
            let lane_x = |lane: usize| origin_x + 8.0 + (lane.min(5) as f32) * 12.0;
            let top = origin_y;
            let mid = origin_y + h * 0.5;
            let bot = origin_y + h;

            for &(lane, c_idx) in &row.pass_through {
                let x = lane_x(lane);
                let mut builder = PathBuilder::stroke(px(1.5));
                builder.move_to(point(px(x), px(top)));
                builder.line_to(point(px(x), px(bot)));
                if let Ok(path) = builder.build() {
                    window.paint_path(path, git_graph_lane_color(c_idx, is_dark));
                }
            }

            for &(from_lane, to_lane, c_idx) in &row.in_edges {
                let x0 = lane_x(from_lane);
                let x1 = lane_x(to_lane);
                let mut builder = PathBuilder::stroke(px(1.5));
                builder.move_to(point(px(x0), px(top)));
                if from_lane != to_lane {
                    builder.line_to(point(px(x0), px(top + 2.0)));
                }
                builder.line_to(point(px(x1), px(mid)));
                if let Ok(path) = builder.build() {
                    window.paint_path(path, git_graph_lane_color(c_idx, is_dark));
                }
            }

            for &(from_lane, to_lane, c_idx) in &row.out_edges {
                let x0 = lane_x(from_lane);
                let x1 = lane_x(to_lane);
                let mut builder = PathBuilder::stroke(px(1.5));
                builder.move_to(point(px(x0), px(mid)));
                if from_lane != to_lane {
                    builder.line_to(point(px(x1), px(bot - 2.0)));
                }
                builder.line_to(point(px(x1), px(bot)));
                if let Ok(path) = builder.build() {
                    window.paint_path(path, git_graph_lane_color(c_idx, is_dark));
                }
            }

            let cx = lane_x(row.lane);
            let dot_color = git_graph_lane_color(row.color_idx, is_dark);
            if row.is_head {
                let r = 4.25;
                window.paint_quad(quad(
                    Bounds::new(
                        point(px(cx - r), px(mid - r)),
                        size(px(r * 2.0), px(r * 2.0)),
                    ),
                    Corners::all(px(r)),
                    surface_bg,
                    Edges::all(px(2.0)),
                    dot_color,
                    Default::default(),
                ));
            } else {
                let r = 3.5;
                window.paint_quad(quad(
                    Bounds::new(
                        point(px(cx - r), px(mid - r)),
                        size(px(r * 2.0), px(r * 2.0)),
                    ),
                    Corners::all(px(r)),
                    dot_color,
                    Edges::all(px(1.0)),
                    surface_bg,
                    Default::default(),
                ));
            }
        },
    )
    .w(px(width))
    .h(px(height))
    .flex_shrink_0()
    .into_any_element()
}

fn suggest_new_notebook_filename(dir: &Path) -> String {
    let first = "untitled.ipynb".to_string();
    if !dir.join(&first).exists() {
        return first;
    }
    for n in 1..1000 {
        let candidate = format!("untitled_{n}.ipynb");
        if !dir.join(&candidate).exists() {
            return candidate;
        }
    }
    first
}

fn suggest_new_canvas_filename(dir: &Path) -> String {
    let first = "pipeline.ochre".to_string();
    if !dir.join(&first).exists() {
        return first;
    }
    for n in 1..1000 {
        let candidate = format!("pipeline_{n}.ochre");
        if !dir.join(&candidate).exists() {
            return candidate;
        }
    }
    first
}

fn render_terminal_row(
    row: &TerminalRenderRow,
    is_focused: bool,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> AnyElement {
    let cursor_col = row.cursor_col;
    if row.spans.is_empty() && cursor_col.is_none() {
        return div()
            .w_full()
            .min_h(rems(1.35))
            .child(" ")
            .into_any_element();
    }

    let mut col_offset = 0usize;
    let mut children: Vec<AnyElement> = Vec::with_capacity(row.spans.len() + 2);
    for span in &row.spans {
        let span_chars: Vec<char> = span.text.chars().collect();
        let span_len = span_chars.len();
        let mut fg = span
            .style
            .fg
            .map(|c| ansi_color_to_hsla(c, palette.is_dark))
            .unwrap_or(theme.foreground);
        let mut bg = span
            .style
            .bg
            .map(|c| ansi_color_to_hsla(c, palette.is_dark));
        if span.style.inverse {
            let old_fg = fg;
            fg = bg.unwrap_or(theme.background);
            bg = Some(old_fg);
        }
        if span.style.dim {
            fg = fg.opacity(0.62);
        }

        let make_piece = |text: String, is_cursor: bool| -> AnyElement {
            let mut el = div().whitespace_nowrap().flex_none().child(text);
            if is_cursor {
                if is_focused {
                    el = el.bg(palette.ochre_accent).text_color(theme.background);
                } else {
                    el = el
                        .border_1()
                        .border_color(palette.ochre_accent.opacity(0.7))
                        .text_color(fg);
                }
            } else {
                el = el.text_color(fg);
                if let Some(bg_color) = bg {
                    el = el.bg(bg_color);
                }
            }
            if span.style.bold {
                el = el.font_weight(FontWeight::SEMIBOLD);
            }
            if span.style.italic {
                el = el.italic();
            }
            if span.style.underline {
                el = el.underline();
            }
            el.into_any_element()
        };

        if let Some(c_col) = cursor_col
            && c_col >= col_offset
            && c_col < col_offset + span_len
        {
            let rel = c_col - col_offset;
            if rel > 0 {
                children.push(make_piece(span_chars[..rel].iter().collect(), false));
            }
            children.push(make_piece(span_chars[rel].to_string(), true));
            if rel + 1 < span_len {
                children.push(make_piece(span_chars[rel + 1..].iter().collect(), false));
            }
        } else {
            children.push(make_piece(span.text.clone(), false));
        }

        col_offset += span_len;
    }

    h_flex()
        .w_full()
        .min_h(rems(1.35))
        .items_center()
        .children(children)
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggest_new_notebook_filename_avoids_existing_files() {
        let dir = std::env::temp_dir().join(format!("okure-nb-suggest-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        assert_eq!(suggest_new_notebook_filename(&dir), "untitled.ipynb");
        fs::write(dir.join("untitled.ipynb"), "{}").unwrap();
        assert_eq!(suggest_new_notebook_filename(&dir), "untitled_1.ipynb");
        fs::write(dir.join("untitled_1.ipynb"), "{}").unwrap();
        assert_eq!(suggest_new_notebook_filename(&dir), "untitled_2.ipynb");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn log_level_inference_and_filtering_work_correctly() {
        assert_eq!(
            infer_log_level("Node execution failed: Dataset file not found"),
            LogLevel::Error
        );
        assert_eq!(
            infer_log_level("DAG execution stopped: cycle detected"),
            LogLevel::Error
        );
        assert_eq!(
            infer_log_level("Warning: n_components clamped"),
            LogLevel::Warn
        );
        assert_eq!(
            infer_log_level("Exported .dit -> artifacts/model.dit"),
            LogLevel::Info
        );

        let logs = VecDeque::from([
            LogEntry {
                timestamp: "00:00:01".to_string(),
                level: LogLevel::Info,
                source: "Studio".to_string(),
                message: "Ready".to_string(),
            },
            LogEntry {
                timestamp: "00:00:02".to_string(),
                level: LogLevel::Warn,
                source: "Preflight".to_string(),
                message: "Clamped n_components".to_string(),
            },
            LogEntry {
                timestamp: "00:00:03".to_string(),
                level: LogLevel::Error,
                source: "Canvas".to_string(),
                message: "CSV missing".to_string(),
            },
        ]);

        assert_eq!(filter_log_entries(&logs, LogFilter::All).len(), 3);
        let errs = filter_log_entries(&logs, LogFilter::Errors);
        assert_eq!(errs.len(), 1);
        assert_eq!(errs[0].source, "Canvas");
        assert_eq!(filter_log_entries(&logs, LogFilter::Warnings).len(), 2);
    }

    #[test]
    fn pretty_param_labels_and_numeric_stepper_work() {
        assert_eq!(pretty_param_label("n_estimators"), "N Estimators");
        assert_eq!(pretty_param_label("output_path"), "Output Path");
        assert_eq!(
            step_numeric_value(&serde_json::json!(50), 1),
            serde_json::json!(55)
        );
        assert_eq!(
            step_numeric_value(&serde_json::json!(1), -1),
            serde_json::json!(0)
        );
        assert_eq!(
            step_numeric_value(&serde_json::json!(0.2), 1),
            serde_json::json!(0.25)
        );
    }
}
