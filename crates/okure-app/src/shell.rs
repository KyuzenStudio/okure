use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::ide_tools::{
    GitRepoSnapshot, ProcessStreamEvent, TerminalSessionState, git_commit, git_diff_file,
    git_discard_file, git_stage_file, git_status_snapshot, git_status_snapshot_channel,
    git_unstage_file, is_runnable_script, resolve_script_command, spawn_shell_command,
    spawn_streaming_command,
};
use crate::ide_workspace::{
    SearchMatch, SearchOptions, create_file, create_folder, delete_entry, duplicate_file,
    fuzzy_find_workspace_files, rename_entry, search_workspace_channel,
};
use crate::lsp_client::LspManager;
use crate::runtime::spawn_tokio_channel;
use crate::state::{
    ColabConnectionState, GitFileStatus, KernelEntry, SshTunnelEntry, WorkspaceNode, WorkspaceScan,
    cancel_kaggle_job_channel, chain_resume_kaggle_channel, discover_local_kernels_channel,
    fetch_kaggle_logs_channel, install_ipykernel_channel, job_status_label, open_local_store_safe,
    poll_kaggle_jobs_channel, pull_kaggle_artifacts_channel, refresh_git_status_channel,
    scan_workspace_tree, spawn_telemetry_channel, start_local_kernel_channel,
    submit_kaggle_job_channel,
};
use crate::theme::{OkurePalette, apply_theme_mode, init_ochre_themes};
use crate::views::notebook::render_ansi_spans;
use crate::views::{
    CanvasTabEvent, CanvasTabView, DataFrameView, DataFrameViewEvent, EditorView, EditorViewEvent,
    FileTabRoute, ModelHubView, ModelHubViewEvent, NotebookView, NotebookViewEvent, SettingsView,
    SettingsViewEvent, TabItem, TabKind, route_file_extension,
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
    AnyElement, AppContext, Context, Entity, EventEmitter, FocusHandle, Focusable, FontWeight,
    InteractiveElement, IntoElement, KeyDownEvent, Menu, MenuItem, MouseButton, OwnedMenu,
    ParentElement, PathPromptOptions, Render, StatefulInteractiveElement, Styled, Subscription,
    Window, actions, div, prelude::FluentBuilder, px,
};
use okure_canvas::{
    CanvasGraph, CodegenTarget, NodeCatalog, NodeId, NodePreview, NodeStatus, NodeTemplate,
    WarningSeverity, classical_ml_starter, clustering_starter, qlora_finetune_starter,
    rl_cartpole_starter,
};
use okure_compute::{
    Accelerator, BatchJobRecord, BatchJobSpec, ChainResumeSpec, ColabProvider, SshTunnelManager,
};
use okure_core::notebook::{Cell, NotebookDoc, ScriptLanguage};
use okure_core::settings::{AppSettings, LocalStore, ThemeMode};
use okure_data::TelemetrySnapshot;
use okure_kernels::{
    KernelSession, KernelSpecInfo, KernelStatus, LocalPythonEnv, RemoteWsConfig,
    RemoteWsKernelSession, VariableInfo, parse_ansi,
};

actions!(
    okure,
    [
        ToggleCommandPalette,
        ToggleQuickOpenAction,
        FocusSearchAction,
        FocusGitAction,
        RunActiveFileAction,
        ToggleBottomDrawer,
        ToggleSidebarAction,
        ToggleInspectorAction,
        ToggleSplitPaneAction,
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
                MenuItem::action("Run Active Script", RunActiveFileAction),
                MenuItem::action("Close Active Tab", CloseActiveTabAction),
                MenuItem::separator(),
                MenuItem::action("Settings...", OpenSettingsAction),
                MenuItem::action("Quit Okure", QuitAction),
            ])
            .owned(),
        Menu::new("View")
            .items([
                MenuItem::action("Command Palette...", ToggleCommandPalette),
                MenuItem::action("Quick Open File...", ToggleQuickOpenAction),
                MenuItem::action("Search in Workspace", FocusSearchAction),
                MenuItem::action("Source Control (Git)", FocusGitAction),
                MenuItem::separator(),
                MenuItem::action("Toggle Left Sidebar", ToggleSidebarAction),
                MenuItem::action("Toggle Right Inspector", ToggleInspectorAction),
                MenuItem::action("Toggle Bottom Drawer", ToggleBottomDrawer),
                MenuItem::action("Toggle Split Pane", ToggleSplitPaneAction),
                MenuItem::separator(),
                MenuItem::action("Switch Theme (Dark / Light)", ToggleThemeAction),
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

/// Filters flattened [`WorkspaceNode`] entries so children are only shown when every ancestor folder is expanded.
pub fn visible_workspace_nodes<'a>(
    nodes: &'a [WorkspaceNode],
    root: &Path,
    expanded: &BTreeSet<PathBuf>,
) -> Vec<&'a WorkspaceNode> {
    nodes
        .iter()
        .filter(|node| {
            if !node.path.starts_with(root) {
                return false;
            }
            let mut cur = node.path.parent();
            while let Some(dir) = cur {
                if dir == root {
                    return true;
                }
                if !expanded.contains(dir) {
                    return false;
                }
                cur = dir.parent();
            }
            false
        })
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
}

/// Active tab inside the bottom drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomDrawerTab {
    Terminal,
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
    OpenWorkspaceFolder,
    QuickOpenFile,
    SearchWorkspace,
    OpenSourceControl,
    RunActiveFile,
    NewNotebook,
    NewCanvasClassicalMl,
    NewCanvasQlora,
    NewCanvasRl,
    SwitchTheme,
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
            id: PaletteCommandId::OpenSourceControl,
            title: "Source Control (Git)",
            subtitle: "Stage, unstage, diff, discard, and commit Git changes",
            shortcut: "Ctrl+Shift+G",
        },
        PaletteCommand {
            id: PaletteCommandId::RunActiveFile,
            title: "Run Active Script",
            subtitle: "Execute the active script in the streaming Terminal drawer",
            shortcut: "Ctrl+Alt+R",
        },
        PaletteCommand {
            id: PaletteCommandId::NewNotebook,
            title: "New Polyglot Notebook (.ipynb)",
            subtitle: "Create a fresh Python/R/Julia/Rust notebook tab",
            shortcut: "Ctrl+N",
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

#[derive(Debug, Clone)]
struct TerminalLine {
    text: String,
    is_stderr: bool,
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
    Logs,
    Theme,
}

/// Isolated 22px native status bar entity so 1 Hz telemetry updates never re-render the canvas or workbench.
struct StatusBarView {
    telemetry: Option<TelemetrySnapshot>,
    active_kernels: usize,
    total_kernels: usize,
    error_count: usize,
    warn_count: usize,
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
            .h(px(22.))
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
                            .text_size(px(11.))
                            .text_color(theme.foreground)
                            .child(format!(
                                "Kernels {}/{}",
                                self.active_kernels, self.total_kernels
                            )),
                    )
                    .child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                    .child(
                        div()
                            .id("sb-logs-btn")
                            .px(px(5.))
                            .h(px(17.))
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
                                    .text_size(px(11.))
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
                            .text_size(px(11.))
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
                            .text_size(px(11.))
                            .text_color(theme.muted_foreground)
                            .child(telem_text),
                    )
                    .child(div().w(px(1.)).h(px(11.)).bg(theme.border))
                    .child(
                        div()
                            .id("sb-theme-btn")
                            .px(px(5.))
                            .h(px(17.))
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
                                    .text_size(px(11.))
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
    expanded_dirs: BTreeSet<PathBuf>,
    explorer_prompt: Option<ExplorerPrompt>,
    explorer_prompt_input: Entity<InputState>,
    node_search_input: Entity<InputState>,
    expanded_node_groups: BTreeSet<String>,
    selected_file: Option<PathBuf>,
    git_map: BTreeMap<String, GitFileStatus>,
    git_snapshot: GitRepoSnapshot,
    git_commit_input: Entity<InputState>,
    git_selected_diff: Option<(String, bool, String)>,
    lsp_manager: Arc<LspManager>,
    search_input: Entity<InputState>,
    search_case_sensitive: bool,
    search_running: bool,
    search_results: Vec<SearchMatch>,
    search_generation: u64,
    active_sidebar: SidebarSection,
    sidebar_visible: bool,
    inspector_visible: bool,
    focus_mode: bool,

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

    // Bottom Drawer: Terminal, Telemetry, Logs
    drawer_open: bool,
    drawer_tab: BottomDrawerTab,
    terminal_input: Entity<InputState>,
    terminal_lines: Vec<TerminalLine>,
    terminal_running: bool,
    terminal_session: TerminalSessionState,
    terminal_cancel: Option<Arc<AtomicBool>>,
    terminal_run_id: u64,
    telemetry: Option<TelemetrySnapshot>,
    telemetry_cpu_history: VecDeque<f32>,
    logs: VecDeque<LogEntry>,
    log_filter: LogFilter,

    // Command Palette & Quick Open overlays
    palette_open: bool,
    palette_input: Entity<InputState>,
    palette_selected: usize,
    all_commands: Vec<PaletteCommand>,
    quick_open_open: bool,
    quick_open_input: Entity<InputState>,
    quick_open_selected: usize,

    status_bar: Entity<StatusBarView>,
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

        let workspace_root = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        if let Some(ref st) = store {
            let _ = st.record_workspace(&workspace_root);
        }

        let terminal_input = cx.new(|cx| {
            InputState::new(window, cx).placeholder("Run shell command in workspace (Enter)...")
        });
        let palette_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Type a command or action..."));
        let quick_open_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Go to file in workspace..."));
        let explorer_prompt_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Enter name..."));
        let search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search in workspace (Enter)..."));
        let git_commit_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Commit message..."));
        let inspector_param_key = cx.new(|cx| InputState::new(window, cx).placeholder("param key"));
        let inspector_param_val =
            cx.new(|cx| InputState::new(window, cx).placeholder("JSON value"));
        let node_search_input =
            cx.new(|cx| InputState::new(window, cx).placeholder("Search 74 nodes..."));

        let mut subscriptions = Vec::new();
        subscriptions.push(cx.subscribe_in(
            &terminal_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.run_terminal_command(window, cx);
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
            &explorer_prompt_input,
            window,
            |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.confirm_explorer_prompt(window, cx);
                }
            },
        ));
        subscriptions.push(
            cx.subscribe_in(&search_input, window, |this, _, event, window, cx| {
                if matches!(event, InputEvent::PressEnter { .. }) {
                    this.run_workspace_search(window, cx);
                }
            }),
        );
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
                |this, _, event, _window, cx| match event {
                    StatusBarEvent::Logs => {
                        this.drawer_open =
                            !this.drawer_open || this.drawer_tab != BottomDrawerTab::Logs;
                        this.drawer_tab = BottomDrawerTab::Logs;
                        cx.notify();
                    }
                    StatusBarEvent::Theme => {
                        this.toggle_theme(cx);
                    }
                },
            ),
        );

        let terminal_session = TerminalSessionState::new(workspace_root.clone());
        let lsp_manager = LspManager::new(workspace_root.clone());

        let mut shell = Self {
            focus_handle: cx.focus_handle(),
            menu_bar,
            store,
            settings,
            workspace_root,
            workspace_scan,
            expanded_dirs: BTreeSet::new(),
            explorer_prompt: None,
            explorer_prompt_input,
            node_search_input,
            expanded_node_groups: BTreeSet::from([
                "Data, Split & Eval".to_string(),
                "Linear, Sparse & GLM".to_string(),
            ]),
            selected_file: None,
            git_map,
            git_snapshot: GitRepoSnapshot::default(),
            git_commit_input,
            git_selected_diff: None,
            lsp_manager,
            search_input,
            search_case_sensitive: false,
            search_running: false,
            search_results: Vec::new(),
            search_generation: 0,
            active_sidebar: SidebarSection::Nodes,
            sidebar_visible: true,
            inspector_visible: true,
            focus_mode: false,
            left_tabs: Vec::new(),
            left_active: 0,
            right_tabs: Vec::new(),
            right_active: 0,
            split_visible: false,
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
            drawer_open: false,
            drawer_tab: BottomDrawerTab::Logs,
            terminal_input,
            terminal_lines: vec![TerminalLine {
                text: "Okure async terminal ready. Enter a command below.".to_string(),
                is_stderr: false,
            }],
            terminal_running: false,
            terminal_session,
            terminal_cancel: None,
            terminal_run_id: 0,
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
            status_bar,
            status_message: "Ready".to_string(),
            _subscriptions: subscriptions,
        };

        // Open a helpful default Classical ML Canvas + welcome Notebook if workspace has none open.
        shell.open_new_canvas(classical_ml_starter(), None, PaneTarget::Left, window, cx);
        shell.refresh_git_status(window, cx);
        shell.discover_kernels(window, cx);
        shell.start_telemetry_loop(window, cx);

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
        let status_msg = self.status_message.clone();
        self.status_bar.update(cx, |sb, cx| {
            sb.error_count = err_cnt;
            sb.warn_count = warn_cnt;
            sb.status_message = status_msg;
            cx.notify();
        });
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
        self.terminal_session.set_cwd(new_root.clone());
        self.lsp_manager.set_workspace_root(new_root.clone());
        if let Some(ref st) = self.store {
            let _ = st.record_workspace(&new_root);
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
        self.workspace_scan = scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
        self.status_message = format!("Workspace: {}", self.workspace_root.display());
        self.push_log(format!(
            "Switched workspace to {}",
            self.workspace_root.display()
        ));
        self.refresh_git_status(window, cx);
        self.discover_kernels(window, cx);
        cx.notify();
    }

    fn refresh_workspace_and_git(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.workspace_scan = scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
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
                        shell.workspace_scan =
                            scan_workspace_tree(&shell.workspace_root, &shell.git_map, 4);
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
                        self.workspace_scan =
                            scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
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
                        self.workspace_scan =
                            scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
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
                        self.workspace_scan =
                            scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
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
                self.workspace_scan = scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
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
                self.workspace_scan = scan_workspace_tree(&self.workspace_root, &self.git_map, 4);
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

    fn run_workspace_search(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let query = self.search_input.read(cx).value().trim().to_string();
        if query.is_empty() {
            self.search_generation = self.search_generation.wrapping_add(1);
            self.search_results.clear();
            self.search_running = false;
            cx.notify();
            return;
        }
        self.search_generation = self.search_generation.wrapping_add(1);
        let generation = self.search_generation;
        self.search_running = true;
        let opts = SearchOptions {
            case_sensitive: self.search_case_sensitive,
            max_results: 300,
        };
        match search_workspace_channel(self.workspace_root.clone(), query, opts) {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    if let Ok(results) = rx.recv().await {
                        let _ = entity.update(cx, |shell, cx| {
                            if shell.search_generation != generation {
                                return;
                            }
                            shell.search_results = results;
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

    fn discover_kernels(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Ok(rx) = discover_local_kernels_channel(Some(self.workspace_root.clone())) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |shell, cx| {
                        match res {
                            Ok(report) => {
                                shell.workspace_python_envs = report.workspace_envs;

                                // Preserve active sessions already started.
                                let active_sessions: BTreeMap<String, KernelEntry> = shell
                                    .kernels
                                    .iter()
                                    .filter(|k| k.session.is_some())
                                    .map(|k| (k.id.clone(), k.clone()))
                                    .collect();
                                let mut next = Vec::new();
                                for spec in report.specs {
                                    if let Some(existing) = active_sessions.get(&spec.id) {
                                        next.push(existing.clone());
                                    } else {
                                        let endpoint_label = format_kernel_endpoint_label(
                                            &spec,
                                            &shell.workspace_root,
                                        );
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
                                for (id, entry) in active_sessions {
                                    if !next.iter().any(|k| k.id == id) {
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
                    let view = cx.new(|cx| {
                        let mut ed = EditorView::new(Some(path.clone()), content, window, cx);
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
                                EditorViewEvent::OpenLocationRequested { path, line, col } => {
                                    this.open_file_at_location(
                                        path.clone(),
                                        *line,
                                        *col,
                                        window,
                                        cx,
                                    );
                                }
                                EditorViewEvent::StatusMessage(msg) => {
                                    this.status_message = msg.clone();
                                }
                            }
                            cx.notify();
                        });
                    self._subscriptions.push(sub);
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
        let sub = cx.subscribe_in(&view, window, |this, emitter, event, window, cx| {
            match event {
                NotebookViewEvent::DirtyChanged(dirty) => {
                    this.set_entity_dirty(emitter.entity_id(), *dirty);
                }
                NotebookViewEvent::Saved(p) => {
                    this.status_message = format!("Saved {}", p.display());
                    this.refresh_git_status(window, cx);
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
        self.insert_tab(
            target,
            TabItem::new(title, path, TabKind::Notebook(view)),
            cx,
        );
    }

    fn open_new_canvas(
        &mut self,
        graph: CanvasGraph,
        path: Option<PathBuf>,
        target: PaneTarget,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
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
                    this.status_message = format!("Saved {}", p.display());
                    this.refresh_git_status(window, cx);
                }
                CanvasTabEvent::SelectionChanged(node_id) => {
                    if let Some(id) = node_id {
                        this.inspector_visible = true;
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
                            this.workspace_scan =
                                scan_workspace_tree(&this.workspace_root, &this.git_map, 4);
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
        self.insert_tab(target, TabItem::new(title, path, TabKind::Canvas(view)), cx);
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
        let sub = cx.subscribe_in(&view, window, |this, _, event, _w, cx| {
            match event {
                SettingsViewEvent::SettingsSaved(updated) => {
                    this.settings = (**updated).clone();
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

    fn close_tab(&mut self, pane: PaneTarget, idx: usize, cx: &mut Context<Self>) {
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
        cx.notify();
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
    }

    fn set_entity_dirty(&mut self, entity_id: gpui_kit::EntityId, dirty: bool) {
        for tab in self.left_tabs.iter_mut().chain(self.right_tabs.iter_mut()) {
            let matches = match &tab.kind {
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

    fn toggle_command_palette(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.palette_open = !self.palette_open;
        if self.palette_open {
            self.quick_open_open = false;
            self.palette_selected = 0;
            self.palette_input
                .update(cx, |state, cx| state.set_value("", window, cx));
            let focus = self.palette_input.read(cx).focus_handle(cx).clone();
            focus.focus(window, cx);
        }
        cx.notify();
    }

    fn toggle_quick_open(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.quick_open_open = !self.quick_open_open;
        if self.quick_open_open {
            self.palette_open = false;
            self.quick_open_selected = 0;
            self.quick_open_input
                .update(cx, |state, cx| state.set_value("", window, cx));
            let focus = self.quick_open_input.read(cx).focus_handle(cx).clone();
            focus.focus(window, cx);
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
            PaletteCommandId::OpenSourceControl => {
                self.active_sidebar = SidebarSection::Git;
                self.sidebar_visible = true;
                self.focus_mode = false;
                self.refresh_git_status(window, cx);
            }
            PaletteCommandId::RunActiveFile => {
                self.run_active_file(window, cx);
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
            PaletteCommandId::NewCanvasClassicalMl => {
                self.open_new_canvas(classical_ml_starter(), None, PaneTarget::Left, window, cx);
            }
            PaletteCommandId::NewCanvasQlora => {
                self.open_new_canvas(qlora_finetune_starter(), None, PaneTarget::Left, window, cx);
            }
            PaletteCommandId::NewCanvasRl => {
                self.open_new_canvas(rl_cartpole_starter(), None, PaneTarget::Left, window, cx);
            }
            PaletteCommandId::SwitchTheme => {
                self.toggle_theme(cx);
            }
            PaletteCommandId::ToggleBottomDrawer => {
                self.drawer_open = !self.drawer_open;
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
                                shell.workspace_scan =
                                    scan_workspace_tree(&shell.workspace_root, &shell.git_map, 4);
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

    // --- Script Runner & Persistent Terminal ---

    fn stop_terminal_command(&mut self, cx: &mut Context<Self>) {
        if let Some(cancel) = self.terminal_cancel.take() {
            cancel.store(true, Ordering::Release);
            self.status_message = "Stopping running process...".to_string();
            cx.notify();
        }
    }

    fn append_terminal_line(&mut self, text: String, is_stderr: bool) {
        self.terminal_lines.push(TerminalLine { text, is_stderr });
        if self.terminal_lines.len() > 500 {
            let excess = self.terminal_lines.len() - 500;
            self.terminal_lines.drain(..excess);
        }
    }

    fn stream_process_events(
        &mut self,
        rx: async_channel::Receiver<ProcessStreamEvent>,
        run_id: u64,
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
                            shell.append_terminal_line(line, false);
                        }
                        ProcessStreamEvent::Stderr(line) => {
                            shell.append_terminal_line(line, true);
                        }
                        ProcessStreamEvent::Exited(code) => {
                            if code != 0 {
                                shell.append_terminal_line(format!("[exit status: {code}]"), true);
                            }
                        }
                        ProcessStreamEvent::Failed(err) => {
                            shell.append_terminal_line(err, true);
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
                    shell.terminal_running = false;
                    shell.terminal_cancel = None;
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
        self.append_terminal_line(format!("$ {}", cmd.display), false);

        let cancel = Arc::new(AtomicBool::new(false));
        self.terminal_run_id = self.terminal_run_id.wrapping_add(1);
        let run_id = self.terminal_run_id;
        self.terminal_running = true;
        self.terminal_cancel = Some(Arc::clone(&cancel));
        let cwd = self.terminal_session.cwd().to_path_buf();

        match spawn_streaming_command(cmd.program, cmd.args, cwd, cancel) {
            Ok(rx) => {
                self.stream_process_events(rx, run_id, window, cx);
            }
            Err(err) => {
                self.terminal_running = false;
                self.terminal_cancel = None;
                self.append_terminal_line(format!("Failed to start script: {err}"), true);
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

    fn run_terminal_command(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let cmd_text = self.terminal_input.read(cx).value().to_string();
        let trimmed = cmd_text.trim().to_string();
        if trimmed.is_empty() || self.terminal_running {
            return;
        }
        self.terminal_input
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.terminal_session.push_history(trimmed.clone());
        self.append_terminal_line(format!("$ {trimmed}"), false);

        if let Some(cd_result) = self.terminal_session.try_handle_cd(&trimmed) {
            match cd_result {
                Ok(new_cwd) => {
                    self.append_terminal_line(shorten_home_path(&new_cwd), false);
                }
                Err(err) => {
                    self.append_terminal_line(err, true);
                }
            }
            cx.notify();
            return;
        }

        let cancel = Arc::new(AtomicBool::new(false));
        self.terminal_run_id = self.terminal_run_id.wrapping_add(1);
        let run_id = self.terminal_run_id;
        self.terminal_running = true;
        self.terminal_cancel = Some(Arc::clone(&cancel));
        let cwd = self.terminal_session.cwd().to_path_buf();

        match spawn_shell_command(trimmed, cwd, cancel) {
            Ok(rx) => {
                self.stream_process_events(rx, run_id, window, cx);
            }
            Err(err) => {
                self.terminal_running = false;
                self.terminal_cancel = None;
                self.append_terminal_line(format!("Failed to spawn: {err}"), true);
            }
        }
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
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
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
            .on_action(cx.listener(|this, _: &FocusGitAction, window, cx| {
                this.run_palette_command(PaletteCommandId::OpenSourceControl, window, cx);
            }))
            .on_action(cx.listener(|this, _: &RunActiveFileAction, window, cx| {
                this.run_active_file(window, cx);
            }))
            .on_action(cx.listener(|this, _: &ToggleBottomDrawer, _, cx| {
                this.drawer_open = !this.drawer_open;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleSidebarAction, _, cx| {
                this.sidebar_visible = !this.sidebar_visible;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleInspectorAction, _, cx| {
                this.inspector_visible = !this.inspector_visible;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleSplitPaneAction, _, cx| {
                this.split_visible = !this.split_visible;
                cx.notify();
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
            .on_action(cx.listener(|this, _: &RefreshWorkspaceAction, window, cx| {
                this.refresh_workspace_and_git(window, cx);
            }))
            .on_action(cx.listener(|this, _: &DiscoverKernelsAction, window, cx| {
                this.run_palette_command(PaletteCommandId::DiscoverKernels, window, cx);
            }))
            .on_action(cx.listener(|this, _: &ClosePaletteAction, _, cx| {
                let mut changed = false;
                if this.palette_open {
                    this.palette_open = false;
                    changed = true;
                }
                if this.quick_open_open {
                    this.quick_open_open = false;
                    changed = true;
                }
                if this.explorer_prompt.is_some() {
                    this.explorer_prompt = None;
                    changed = true;
                }
                if changed {
                    cx.notify();
                }
            }))
            .on_action(cx.listener(|_this, _: &QuitAction, _, cx| {
                cx.quit();
            }))
            .on_key_down(cx.listener(|this, ev: &KeyDownEvent, window, cx| {
                if this.explorer_prompt.is_some() && ev.keystroke.key.as_str() == "escape" {
                    this.explorer_prompt = None;
                    cx.stop_propagation();
                    cx.notify();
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
            .child(self.render_title_bar(&ws_name, &theme, cx))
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
                                    .child(self.render_bottom_drawer(&theme, &palette, cx)),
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
    }
}

impl OkureShell {
    fn render_title_bar(
        &self,
        ws_name: &str,
        theme: &gpui_kit::component::theme::Theme,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let tab_label = match self.active_tab() {
            Some(tab) => tab.title.clone(),
            None => "Studio".into(),
        };

        TitleBar::new().h(px(34.)).bg(theme.title_bar).child(
            h_flex()
                .w_full()
                .h_full()
                .px_2()
                .items_center()
                .justify_between()
                .child(div().h_flex().items_center().child(self.menu_bar.clone()))
                .child(
                    // VS Code-style clickable Command Center pill
                    h_flex()
                        .id("hdr-command-center")
                        .h(px(22.))
                        .px_3()
                        .gap_2()
                        .items_center()
                        .rounded(px(6.))
                        .bg(theme.sidebar)
                        .border_1()
                        .border_color(theme.border)
                        .cursor_pointer()
                        .hover(|s| s.bg(theme.accent.opacity(0.6)))
                        .on_click(cx.listener(|this, _, window, cx| {
                            this.toggle_command_palette(window, cx);
                        }))
                        .child(
                            Icon::new(IconName::Search)
                                .size(px(11.))
                                .text_color(theme.muted_foreground),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(theme.foreground)
                                .truncate()
                                .child(ws_name.to_string()),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
                                .text_color(theme.muted_foreground)
                                .child("/"),
                        )
                        .child(
                            div()
                                .text_size(px(11.))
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
                                .xsmall()
                                .label(if self.focus_mode {
                                    "Exit Focus"
                                } else {
                                    "Focus"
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
        let items = [
            (
                SidebarSection::Nodes,
                Icon::new(IconName::LayoutDashboard),
                "Nodes",
            ),
            (
                SidebarSection::Files,
                Icon::new(IconName::FolderOpen),
                "Files",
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
            (SidebarSection::Models, Icon::new(IconName::Bot), "Models"),
            (
                SidebarSection::ComputeAndJobs,
                Icon::new(IconName::Cpu),
                "Compute",
            ),
        ];

        v_flex()
            .w(px(44.))
            .flex_none()
            .h_full()
            .py_2()
            .gap(px(4.))
            .items_center()
            .border_r_1()
            .border_color(theme.sidebar_border)
            .bg(theme.sidebar)
            .children(items.into_iter().map(|(section, icon, label)| {
                let active = self.sidebar_visible && self.active_sidebar == section;
                div()
                    .w(px(32.))
                    .h(px(32.))
                    .h_flex()
                    .items_center()
                    .justify_center()
                    .relative()
                    .rounded(px(6.))
                    .when(active, |el| {
                        el.bg(theme.sidebar_accent).child(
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
                                        let focus =
                                            this.search_input.read(cx).focus_handle(cx).clone();
                                        focus.focus(window, cx);
                                    }
                                }
                                this.focus_mode = false;
                                cx.notify();
                            })),
                    )
            }))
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
        v_flex()
            .size_full()
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.muted_foreground)
                            .child("PROJECT FILES"),
                    )
                    .child(
                        h_flex()
                            .gap(px(2.))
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
            .child(
                div()
                    .w_full()
                    .px_3()
                    .py(px(4.))
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .border_b_1()
                    .border_color(theme.sidebar_border.opacity(0.6))
                    .truncate()
                    .child(shorten_home_path(&self.workspace_root)),
            )
            .when_some(self.explorer_prompt.clone(), |col, prompt| {
                let (icon, label) = match prompt {
                    ExplorerPrompt::NewFile(_) => (Icon::new(LucideIcon::FilePlus), "New file"),
                    ExplorerPrompt::NewFolder(_) => {
                        (Icon::new(LucideIcon::FolderPlus), "New folder")
                    }
                    ExplorerPrompt::Rename(_) => (Icon::new(IconName::FileText), "Rename"),
                };
                col.child(
                    h_flex()
                        .w_full()
                        .px_2()
                        .py(px(4.))
                        .gap_1()
                        .items_center()
                        .bg(theme.sidebar_accent.opacity(0.5))
                        .border_b_1()
                        .border_color(theme.sidebar_border)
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
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scrollbar()
                    .child({
                        let visible = visible_workspace_nodes(
                            &self.workspace_scan.nodes,
                            &self.workspace_root,
                            &self.expanded_dirs,
                        );
                        let mut file_rows: Vec<AnyElement> = Vec::with_capacity(visible.len());
                        for (idx, node) in visible.into_iter().enumerate() {
                            file_rows.push(
                                self.render_file_row(idx, node, theme, palette, cx)
                                    .into_any_element(),
                            );
                        }
                        v_flex().w_full().py_1().children(file_rows)
                    }),
            )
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
            .h(px(21.))
            .pl(indent)
            .pr_2()
            .gap_2()
            .items_center()
            .justify_between()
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
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.muted_foreground)
                            .child("SEARCH"),
                    )
                    .when(count > 0 && !self.search_running, |row| {
                        row.child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child(format!("{count}")),
                        )
                    }),
            )
            .child(
                h_flex()
                    .w_full()
                    .px_2()
                    .py_1()
                    .gap_1()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(Input::new(&self.search_input).xsmall()),
                    )
                    .child({
                        let btn = Button::new("search-case-toggle")
                            .xsmall()
                            .label("Aa")
                            .tooltip("Toggle Case Sensitive");
                        let btn = if self.search_case_sensitive {
                            btn.primary()
                        } else {
                            btn.ghost()
                        };
                        btn.on_click(cx.listener(|this, _, window, cx| {
                            this.search_case_sensitive = !this.search_case_sensitive;
                            if !this.search_input.read(cx).value().trim().is_empty() {
                                this.run_workspace_search(window, cx);
                            } else {
                                cx.notify();
                            }
                        }))
                    })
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
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scrollbar()
                    .when(self.search_running, |col| {
                        col.child(
                            div()
                                .px_3()
                                .py_2()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child("Searching..."),
                        )
                    })
                    .when(
                        !self.search_running && self.search_results.is_empty(),
                        |col| {
                            let has_query = !self.search_input.read(cx).value().trim().is_empty();
                            col.child(
                                div()
                                    .px_3()
                                    .py_2()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(if has_query {
                                        "No results found."
                                    } else {
                                        "Enter a query and press Enter."
                                    }),
                            )
                        },
                    )
                    .children(self.search_results.iter().enumerate().map(|(idx, m)| {
                        let target_path = m.path.clone();
                        let line = m.line;
                        let col = m.column;
                        let snippet = m.line_text.trim().to_string();
                        v_flex()
                            .id(("search-hit", idx))
                            .w_full()
                            .px_3()
                            .py(px(4.))
                            .gap(px(1.))
                            .border_b_1()
                            .border_color(theme.sidebar_border.opacity(0.5))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.sidebar_accent))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.open_file_at_location(
                                    target_path.clone(),
                                    line,
                                    col,
                                    window,
                                    cx,
                                );
                            }))
                            .child(
                                h_flex().gap_1().items_center().min_w_0().child(
                                    div()
                                        .text_size(px(11.))
                                        .text_color(palette.ochre_accent)
                                        .truncate()
                                        .child(format!("{}:{}", m.relative_path, m.line)),
                                ),
                            )
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(11.))
                                    .text_color(theme.foreground)
                                    .truncate()
                                    .child(snippet),
                            )
                    })),
            )
    }

    fn render_git_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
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

        v_flex()
            .size_full()
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .min_w_0()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.muted_foreground)
                                    .child("SOURCE CONTROL"),
                            )
                            .when(
                                self.git_snapshot.is_repo && !self.git_snapshot.branch.is_empty(),
                                |row| {
                                    row.child(
                                        h_flex()
                                            .gap(px(3.))
                                            .px(px(5.))
                                            .py(px(1.))
                                            .rounded(px(3.))
                                            .bg(palette.badge_info_bg)
                                            .items_center()
                                            .child(
                                                Icon::new(LucideIcon::GitBranch)
                                                    .size(px(10.))
                                                    .text_color(palette.badge_info_fg),
                                            )
                                            .child(
                                                div()
                                                    .text_size(px(10.5))
                                                    .text_color(palette.badge_info_fg)
                                                    .truncate()
                                                    .child(self.git_snapshot.branch.clone()),
                                            ),
                                    )
                                },
                            ),
                    )
                    .child(
                        Button::new("git-refresh")
                            .xsmall()
                            .ghost()
                            .icon(IconName::RefreshCw)
                            .tooltip("Refresh Git Status")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.refresh_git_status(window, cx);
                            })),
                    ),
            )
            .when(!self.git_snapshot.is_repo, |col| {
                col.child(
                    div()
                        .px_3()
                        .py_3()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("Not a Git repository."),
                )
            })
            .when(self.git_snapshot.is_repo, |col| {
                col.child(
                    h_flex()
                        .w_full()
                        .px_2()
                        .py_2()
                        .gap_1()
                        .items_center()
                        .border_b_1()
                        .border_color(theme.sidebar_border)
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
                                .icon(IconName::Check)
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
                        .overflow_y_scrollbar()
                        .when(
                            staged_entries.is_empty() && unstaged_entries.is_empty(),
                            |list| {
                                list.child(
                                    div()
                                        .px_3()
                                        .py_3()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("Working tree clean."),
                                )
                            },
                        )
                        .when(!staged_entries.is_empty(), |list| {
                            list.child(
                                h_flex()
                                    .w_full()
                                    .h(px(22.))
                                    .px_3()
                                    .justify_between()
                                    .items_center()
                                    .bg(theme.sidebar_accent.opacity(0.35))
                                    .border_b_1()
                                    .border_color(theme.sidebar_border.opacity(0.6))
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.muted_foreground)
                                            .child("STAGED"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground)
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
                                    .h(px(22.))
                                    .px_2()
                                    .gap_1()
                                    .items_center()
                                    .justify_between()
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
                                    .h(px(22.))
                                    .px_3()
                                    .justify_between()
                                    .items_center()
                                    .bg(theme.sidebar_accent.opacity(0.35))
                                    .border_b_1()
                                    .border_color(theme.sidebar_border.opacity(0.6))
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.muted_foreground)
                                            .child("CHANGES"),
                                    )
                                    .child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(theme.muted_foreground)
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
                                        .h(px(22.))
                                        .px_2()
                                        .gap_1()
                                        .items_center()
                                        .justify_between()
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
        v_flex()
            .size_full()
            .overflow_y_scrollbar()
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.muted_foreground)
                            .child("KERNELS"),
                    )
                    .child(
                        Button::new("compute-scan-kernels")
                            .xsmall()
                            .ghost()
                            .icon(IconName::RefreshCw)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.discover_kernels(window, cx);
                            })),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .px_3()
                    .py(px(4.))
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .border_b_1()
                    .border_color(theme.sidebar_border.opacity(0.6))
                    .truncate()
                    .child(format!(
                        "Workspace: {}",
                        shorten_home_path(&self.workspace_root)
                    )),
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
                            .px_3()
                            .py(px(5.))
                            .gap_2()
                            .justify_between()
                            .items_center()
                            .border_b_1()
                            .border_color(theme.sidebar_border.opacity(0.6))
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
                                            .child(
                                                h_flex()
                                                    .gap_1()
                                                    .items_center()
                                                    .min_w_0()
                                                    .child(
                                                        div()
                                                            .px(px(4.))
                                                            .py(px(1.))
                                                            .rounded(px(2.))
                                                            .bg(palette.badge_info_bg)
                                                            .text_xs()
                                                            .font_weight(FontWeight::SEMIBOLD)
                                                            .text_color(palette.badge_info_fg)
                                                            .child("LOCAL"),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .text_color(theme.foreground)
                                                            .truncate()
                                                            .child(format!(
                                                                "Python 3 ({}: {})",
                                                                env.kind, env.label
                                                            )),
                                                    ),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .truncate()
                                                    .child(format!(
                                                        "{rel_python} | Missing ipykernel"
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
                                        "Installing..."
                                    } else {
                                        "Install ipykernel"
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
            .children(self.kernels.iter().enumerate().map(|(idx, k)| {
                let running = k.session.is_some();
                let is_local = k
                    .spec
                    .as_ref()
                    .is_some_and(|s| is_spec_in_workspace(s, &self.workspace_root));
                h_flex()
                    .w_full()
                    .px_3()
                    .py(px(5.))
                    .gap_2()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border.opacity(0.6))
                    .hover(|s| s.bg(theme.sidebar_accent))
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .flex_1()
                            .min_w_0()
                            .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(if running {
                                palette.badge_ok_fg
                            } else {
                                theme.muted_foreground
                            }))
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_w_0()
                                    .child(
                                        h_flex()
                                            .gap_1()
                                            .items_center()
                                            .min_w_0()
                                            .when(is_local, |row| {
                                                row.child(
                                                    div()
                                                        .px(px(4.))
                                                        .py(px(1.))
                                                        .rounded(px(2.))
                                                        .bg(palette.badge_info_bg)
                                                        .text_xs()
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(palette.badge_info_fg)
                                                        .child("LOCAL"),
                                                )
                                            })
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(k.display_name.clone()),
                                            ),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .truncate()
                                            .child(format!(
                                                "{} | {}",
                                                k.language.label(),
                                                k.endpoint_label.as_deref().unwrap_or("Local")
                                            )),
                                    ),
                            ),
                    )
                    .when(k.session.is_none() && k.spec.is_some(), |r| {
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
                            .child("GOOGLE COLAB"),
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
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(self.colab_status.clone()),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .child(
                                Button::new("colab-t4")
                                    .xsmall()
                                    .ghost()
                                    .label("T4")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.assign_colab_runtime(Accelerator::GpuT4x2, window, cx);
                                    })),
                            )
                            .child(
                                Button::new("colab-a100")
                                    .xsmall()
                                    .ghost()
                                    .label("A100")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.assign_colab_runtime(Accelerator::GpuA100, window, cx);
                                    })),
                            ),
                    ),
            )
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
                            .child("SSH GPU TUNNELS"),
                    ),
            )
            .when(self.ssh_tunnels.is_empty(), |c| {
                c.child(
                    div()
                        .px_3()
                        .py_2()
                        .border_b_1()
                        .border_color(theme.sidebar_border)
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("Configure Campus/RunPod/Vast in Settings"),
                )
            })
            .children(self.ssh_tunnels.iter().enumerate().map(|(idx, t)| {
                h_flex()
                    .w_full()
                    .px_3()
                    .py(px(5.))
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border.opacity(0.6))
                    .child(
                        v_flex()
                            .min_w_0()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.foreground)
                                    .child(t.profile.name.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(t.status_message.clone()),
                            ),
                    )
                    .child(
                        Button::new(("ssh-conn", idx))
                            .xsmall()
                            .ghost()
                            .label(if t.is_running { "Active" } else { "Connect" })
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.connect_ssh_tunnel(idx, window, cx);
                            })),
                    )
            }))
            .child(
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .justify_between()
                    .items_center()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(theme.muted_foreground)
                            .child("KAGGLE OVERNIGHT"),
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
                        .px_3()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("No overnight Kaggle jobs yet."),
                )
            })
            .children(self.jobs.iter().enumerate().map(|(idx, job)| {
                let job_logs = job.clone();
                let job_pull = job.clone();
                let job_chain = job.clone();
                let job_cancel = job.clone();
                v_flex()
                    .w_full()
                    .px_3()
                    .py_2()
                    .gap_1()
                    .border_b_1()
                    .border_color(theme.sidebar_border.opacity(0.6))
                    .child(
                        h_flex()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.foreground)
                                    .truncate()
                                    .child(job.title.clone()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(palette.badge_info_fg)
                                    .child(job_status_label(job.status)),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child(format!("{} | {}", job.remote_ref, job.accelerator.label())),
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
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.pull_job_artifacts(job_pull.clone(), window, cx);
                                    })),
                            )
                            .child(
                                Button::new(("job-logs", idx))
                                    .xsmall()
                                    .ghost()
                                    .label("Logs")
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.fetch_job_logs(job_logs.clone(), window, cx);
                                    })),
                            )
                            .child(
                                Button::new(("job-chain", idx))
                                    .xsmall()
                                    .ghost()
                                    .label("Chain")
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        this.chain_resume_job(job_chain.clone(), window, cx);
                                    })),
                            )
                            .when(!job.status.is_terminal(), |r| {
                                r.child(
                                    Button::new(("job-cancel", idx))
                                        .xsmall()
                                        .ghost()
                                        .label("Cancel")
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.cancel_job(job_cancel.clone(), window, cx);
                                        })),
                                )
                            }),
                    )
            }))
    }

    fn render_models_sidebar(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        _palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        v_flex()
            .size_full()
            .overflow_y_scrollbar()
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
                            .child("MODELS (.dit / .gguf / .safetensors)"),
                    ),
            )
            .when(self.workspace_scan.model_files.is_empty(), |col| {
                col.child(
                    div()
                        .px_3()
                        .py_2()
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .child("No .dit, .gguf, or .safetensors files in workspace."),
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
                        h_flex()
                            .id(("model-item", idx))
                            .w_full()
                            .px_3()
                            .py(px(5.))
                            .gap_2()
                            .items_center()
                            .border_b_1()
                            .border_color(theme.sidebar_border.opacity(0.6))
                            .cursor_pointer()
                            .hover(|s| s.bg(theme.sidebar_accent))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, window, cx| {
                                    this.open_file(p.clone(), PaneTarget::Left, window, cx);
                                }),
                            )
                            .child(IconName::Bot)
                            .child(
                                v_flex()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.foreground)
                                            .truncate()
                                            .child(name),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .truncate()
                                            .child(path.display().to_string()),
                                    ),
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
            .h(px(if subtitle.is_some() { 30. } else { 22. }))
            .px_3()
            .justify_between()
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
                    .child(div().w(px(6.)).h(px(6.)).rounded(px(3.)).bg(dot_color))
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
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(sub),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme.muted_foreground)
                    .child("+"),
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
        let total_count = catalog.all().len();

        let mut panel = v_flex()
            .size_full()
            .overflow_y_scrollbar()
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
                            .child("STARTER PIPELINES"),
                    ),
            )
            .child(
                v_flex()
                    .w_full()
                    .py_1()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(
                        Button::new("tpl-classical")
                            .xsmall()
                            .ghost()
                            .label("Classical ML (Ridge)")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_new_canvas(
                                    classical_ml_starter(),
                                    None,
                                    PaneTarget::Left,
                                    window,
                                    cx,
                                );
                            })),
                    )
                    .child(
                        Button::new("tpl-clustering")
                            .xsmall()
                            .ghost()
                            .label("Clustering (KMeans)")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_new_canvas(
                                    clustering_starter(),
                                    None,
                                    PaneTarget::Left,
                                    window,
                                    cx,
                                );
                            })),
                    )
                    .child(
                        Button::new("tpl-qlora")
                            .xsmall()
                            .ghost()
                            .label("QLoRA Fine-Tune")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_new_canvas(
                                    qlora_finetune_starter(),
                                    None,
                                    PaneTarget::Left,
                                    window,
                                    cx,
                                );
                            })),
                    )
                    .child(
                        Button::new("tpl-rl")
                            .xsmall()
                            .ghost()
                            .label("RL CartPole PPO")
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.open_new_canvas(
                                    rl_cartpole_starter(),
                                    None,
                                    PaneTarget::Left,
                                    window,
                                    cx,
                                );
                            })),
                    ),
            )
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
                            .child(format!("NODE PALETTE ({total_count})")),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .px_2()
                    .py_1()
                    .border_b_1()
                    .border_color(theme.sidebar_border)
                    .child(Input::new(&self.node_search_input).xsmall()),
            );

        if query.is_empty() {
            let mut global_idx = 0usize;
            for (g_ix, (group_name, items)) in catalog.groups().into_iter().enumerate() {
                let is_open = self.expanded_node_groups.contains(group_name);
                let group_key = group_name.to_string();
                let count = items.len();
                panel = panel.child(
                    h_flex()
                        .id(("node-grp", g_ix))
                        .w_full()
                        .h(px(24.))
                        .px_2()
                        .justify_between()
                        .items_center()
                        .cursor_pointer()
                        .bg(theme.sidebar_accent.opacity(0.35))
                        .border_b_1()
                        .border_color(theme.sidebar_border)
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
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.foreground)
                                        .truncate()
                                        .child(group_name.to_string()),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.muted_foreground)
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
                        .px_3()
                        .py_3()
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
                    .h(px(28.))
                    .bg(theme.tab_bar)
                    .border_b_1()
                    .border_color(theme.border)
                    .items_center()
                    .child(
                        h_flex()
                            .flex_1()
                            .h_full()
                            .min_w_0()
                            .items_center()
                            .overflow_hidden()
                            .children(tabs.iter().enumerate().map(|(idx, tab)| {
                                let is_active = idx == active_idx;
                                let tab_icon = match &tab.kind {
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
                                    .px(px(9.))
                                    .gap(px(6.))
                                    .items_center()
                                    .flex_shrink_0()
                                    .border_r_1()
                                    .border_color(theme.border)
                                    .bg(if is_active {
                                        theme.background
                                    } else {
                                        theme.transparent
                                    })
                                    .cursor_pointer()
                                    .when(!is_active, |row| {
                                        row.hover(|s| s.bg(theme.accent.opacity(0.45)))
                                    })
                                    .when(is_active, |row| {
                                        row.child(
                                            div()
                                                .absolute()
                                                .top_0()
                                                .left_0()
                                                .right_0()
                                                .h(px(1.5))
                                                .bg(if pane_focused {
                                                    palette.ochre_accent
                                                } else {
                                                    theme.muted_foreground.opacity(0.45)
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
                                            .w(px(15.))
                                            .h(px(15.))
                                            .h_flex()
                                            .items_center()
                                            .justify_center()
                                            .rounded(px(2.))
                                            .hover(|s| s.bg(theme.accent))
                                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                                cx.stop_propagation();
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.close_tab(pane, idx, cx);
                                            }))
                                            .child(
                                                Icon::new(IconName::Close)
                                                    .size(px(10.))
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
                                    .xsmall()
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
                                    .xsmall()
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
                    return area.child(
                        v_flex()
                            .size_full()
                            .items_center()
                            .justify_center()
                            .gap_2()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.muted_foreground)
                                    .child("Empty Pane"),
                            )
                            .child(
                                div().text_xs().text_color(theme.muted_foreground).child(
                                    "Open a file from the left sidebar or press Ctrl+Shift+P",
                                ),
                            ),
                    );
                };
                match &tab.kind {
                    TabKind::Notebook(e) => area.child(e.clone()),
                    TabKind::Editor(e) => area.child(e.clone()),
                    TabKind::Canvas(e) => area.child(e.clone()),
                    TabKind::DataFrame(e) => area.child(e.clone()),
                    TabKind::ModelHub(e) => area.child(e.clone()),
                    TabKind::Settings(e) => area.child(e.clone()),
                }
            }))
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
                    let active_cv_for_reset = cv_tab.clone();
                    let active_cv_for_del = cv_tab.clone();

                    let preflight_block = v_flex()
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
                                        .child("PRE-FLIGHT SUMMARY"),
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
                            p.child(
                                v_flex()
                                    .w_full()
                                    .px_3()
                                    .py_3()
                                    .gap_1()
                                    .border_b_1()
                                    .border_color(theme.sidebar_border)
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.foreground)
                                            .child("PROPERTIES"),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child(
                                                "Select any node on the canvas to configure parameters, choose CSV/Parquet files, or open exported .dit artifacts.",
                                            ),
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
                _ => panel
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
                                    .child("VARIABLE EXPLORER"),
                            ),
                    )
                    .when(self.active_variables.is_empty(), |p| {
                        p.child(
                            div()
                                .px_3()
                                .py_2()
                                .text_xs()
                                .text_color(theme.muted_foreground)
                                .child("Run a Notebook cell to inspect live Python / R / Julia / Rust variables."),
                        )
                    })
                    .when(!self.active_variables.is_empty(), |p| {
                        p.child(
                            h_flex()
                                .w_full()
                                .h(px(22.))
                                .px_3()
                                .gap_2()
                                .items_center()
                                .border_b_1()
                                .border_color(theme.sidebar_border)
                                .bg(theme.table_head)
                                .child(
                                    div()
                                        .w(px(80.))
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.muted_foreground)
                                        .child("Name"),
                                )
                                .child(
                                    div()
                                        .w(px(64.))
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.muted_foreground)
                                        .child("Type"),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme.muted_foreground)
                                        .child("Value"),
                                ),
                        )
                        .children(self.active_variables.iter().map(|v| {
                            let type_label = match &v.shape {
                                Some(sh) => format!("{} {sh}", v.type_name),
                                None => v.type_name.clone(),
                            };
                            h_flex()
                                .w_full()
                                .h(px(22.))
                                .px_3()
                                .gap_2()
                                .items_center()
                                .border_b_1()
                                .border_color(theme.sidebar_border.opacity(0.55))
                                .child(
                                    div()
                                        .w(px(80.))
                                        .font_family(theme.mono_font_family.clone())
                                        .text_xs()
                                        .text_color(theme.foreground)
                                        .truncate()
                                        .child(v.name.clone()),
                                )
                                .child(
                                    div()
                                        .w(px(64.))
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(type_label),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .font_family(theme.mono_font_family.clone())
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(v.preview.clone()),
                                )
                        }))
                    }),
            })
    }

    fn render_bottom_drawer(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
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

        let drawer_tabs = [
            (BottomDrawerTab::Logs, "Logs & Errors"),
            (BottomDrawerTab::Terminal, "Terminal"),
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
                    .h(px(28.))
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
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.drawer_tab = tab_kind;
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
                    BottomDrawerTab::Terminal => body.child(
                        v_flex()
                            .size_full()
                            .px_3()
                            .py_2()
                            .gap_1()
                            .child(
                                v_flex()
                                    .flex_1()
                                    .min_h_0()
                                    .w_full()
                                    .overflow_y_scrollbar()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_xs()
                                    .gap(px(2.))
                                    .children(self.terminal_lines.iter().map(|line| {
                                        let spans = parse_ansi(&line.text);
                                        div()
                                            .when(line.is_stderr, |d| d.bg(palette.badge_err_bg))
                                            .child(render_ansi_spans(
                                                &spans,
                                                theme,
                                                palette.is_dark,
                                            ))
                                    })),
                            )
                            .child(
                                h_flex()
                                    .pt_1()
                                    .border_t_1()
                                    .border_color(theme.border)
                                    .gap_2()
                                    .items_center()
                                    .child(
                                        div()
                                            .max_w(px(160.))
                                            .font_family(theme.mono_font_family.clone())
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .truncate()
                                            .child(shorten_path_for_display(
                                                self.terminal_session.cwd(),
                                                &self.workspace_root,
                                            )),
                                    )
                                    .child(
                                        div()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_xs()
                                            .text_color(palette.ochre_accent)
                                            .child("$"),
                                    )
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .capture_key_down(cx.listener(
                                                |this, ev: &KeyDownEvent, window, cx| {
                                                    match ev.keystroke.key.as_str() {
                                                        "up" => {
                                                            if let Some(cmd) =
                                                                this.terminal_session.history_up()
                                                            {
                                                                let val = cmd.to_string();
                                                                this.terminal_input.update(
                                                                    cx,
                                                                    |s, cx| {
                                                                        s.set_value(
                                                                            val, window, cx,
                                                                        );
                                                                    },
                                                                );
                                                                cx.stop_propagation();
                                                                cx.notify();
                                                            }
                                                        }
                                                        "down" => {
                                                            let val = this
                                                                .terminal_session
                                                                .history_down()
                                                                .unwrap_or("")
                                                                .to_string();
                                                            this.terminal_input.update(
                                                                cx,
                                                                |s, cx| {
                                                                    s.set_value(val, window, cx);
                                                                },
                                                            );
                                                            cx.stop_propagation();
                                                            cx.notify();
                                                        }
                                                        _ => {}
                                                    }
                                                },
                                            ))
                                            .child(Input::new(&self.terminal_input).xsmall()),
                                    )
                                    .when(self.terminal_running, |row| {
                                        row.child(
                                            Button::new("term-stop")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::Square)
                                                .tooltip("Stop Running Process")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.stop_terminal_command(cx);
                                                })),
                                        )
                                    })
                                    .when(!self.terminal_running, |row| {
                                        row.child(
                                            Button::new("term-run")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::Play)
                                                .tooltip("Run Command")
                                                .on_click(cx.listener(|this, _, window, cx| {
                                                    this.run_terminal_command(window, cx);
                                                })),
                                        )
                                    })
                                    .child(
                                        Button::new("term-clear")
                                            .xsmall()
                                            .ghost()
                                            .icon(IconName::Delete)
                                            .tooltip("Clear Terminal")
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.terminal_lines.clear();
                                                cx.notify();
                                            })),
                                    ),
                            ),
                    ),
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
                .xsmall()
                .compact()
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
    match (kind, key) {
        (_, "device") => &["cpu", "cuda"],
        (_, "task") | ("CsvParquetLoader", "synthetic_task") => &["regression", "classification"],
        ("CsvParquetLoader", "format") => &["auto", "csv", "parquet"],
        ("QuantizeNode", "quant_type") => &["NF4", "Q4_K", "BF16"],
        ("TrainLoRANode", "optimizer") => &["AdamW8bit", "Muon", "AdamW"],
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
        (_, "kernel") => &["rbf", "linear", "poly"],
        _ => &[],
    }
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
        return "Workspace env".to_string();
    }

    if let Some(ref hint) = spec.environment_hint {
        if let Some(exe) = spec.argv.first() {
            return format!("Global ({hint}) | {}", shorten_home_path(Path::new(exe)));
        }
        return format!("Global ({hint})");
    }

    spec.argv
        .first()
        .map(|exe| format!("Global | {}", shorten_home_path(Path::new(exe))))
        .unwrap_or_else(|| "Global ZMQ".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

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
