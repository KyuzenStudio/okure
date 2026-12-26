#![forbid(unsafe_code)]
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

mod ide_dap;
mod ide_session;
mod ide_terminal;
mod ide_tools;
mod ide_workspace;
mod lsp_client;
mod runtime;
mod shell;
mod state;
mod theme;
mod views;

use gpui_kit::component::TitleBar;
use gpui_kit::component::input::ShowCompletions;
use gpui_kit::{AppContext, KeyBinding, WindowOptions, px, size};
use tracing_subscriber::EnvFilter;

use crate::shell::{
    CloseActiveTabAction, ClosePaletteAction, CodeActionsAction, DebugActiveFileAction,
    DiscoverKernelsAction, ExportCanvasAction, FindReferencesAction, FocusGitAction,
    FocusProblemsAction, FocusSearchAction, FocusSearchReplaceAction, FormatDocumentAction,
    NewCanvasAction, NewCanvasQloraAction, NewCanvasRlAction, NewNotebookAction, OkureShell,
    OpenDirectoryAction, OpenFileAction, OpenSettingsAction, OpenWelcomeAction, QuitAction,
    RefreshWorkspaceAction, RenameSymbolAction, RunActiveFileAction, SaveActiveTabAction,
    ToggleBottomDrawer, ToggleBreakpointAction, ToggleCommandPalette, ToggleInspectorAction,
    ToggleMarkdownPreviewAction, ToggleMarkdownSplitAction, ToggleOutlineAction,
    ToggleQuickOpenAction, ToggleSidebarAction, ToggleSplitPaneAction, ToggleThemeAction,
    ZoomInAction, ZoomOutAction, ZoomResetAction,
};

fn main() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();

    gpui_kit::application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(|cx| {
            gpui_kit::init(cx);
            cx.bind_keys([
                KeyBinding::new("ctrl-shift-p", ToggleCommandPalette, Some("OkureShell")),
                KeyBinding::new("cmd-shift-p", ToggleCommandPalette, Some("OkureShell")),
                KeyBinding::new("ctrl-p", ToggleQuickOpenAction, Some("OkureShell")),
                KeyBinding::new("cmd-p", ToggleQuickOpenAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-f", FocusSearchAction, Some("OkureShell")),
                KeyBinding::new("cmd-shift-f", FocusSearchAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-h", FocusSearchReplaceAction, Some("OkureShell")),
                KeyBinding::new("cmd-shift-h", FocusSearchReplaceAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-g", FocusGitAction, Some("OkureShell")),
                KeyBinding::new("cmd-shift-g", FocusGitAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-o", ToggleOutlineAction, Some("OkureShell")),
                KeyBinding::new("cmd-shift-o", ToggleOutlineAction, Some("OkureShell")),
                KeyBinding::new("ctrl-.", CodeActionsAction, Some("OkureShell")),
                KeyBinding::new("cmd-.", CodeActionsAction, Some("OkureShell")),
                KeyBinding::new("f2", RenameSymbolAction, Some("OkureShell")),
                KeyBinding::new("shift-f12", FindReferencesAction, Some("OkureShell")),
                KeyBinding::new("shift-alt-f", FormatDocumentAction, Some("OkureShell")),
                KeyBinding::new(
                    "ctrl-shift-v",
                    ToggleMarkdownPreviewAction,
                    Some("OkureShell"),
                ),
                KeyBinding::new(
                    "cmd-shift-v",
                    ToggleMarkdownPreviewAction,
                    Some("OkureShell"),
                ),
                KeyBinding::new("ctrl-k v", ToggleMarkdownSplitAction, Some("OkureShell")),
                KeyBinding::new(
                    "ctrl-k ctrl-v",
                    ToggleMarkdownSplitAction,
                    Some("OkureShell"),
                ),
                KeyBinding::new("cmd-k v", ToggleMarkdownSplitAction, Some("OkureShell")),
                KeyBinding::new("cmd-k cmd-v", ToggleMarkdownSplitAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-m", FocusProblemsAction, Some("OkureShell")),
                KeyBinding::new("cmd-shift-m", FocusProblemsAction, Some("OkureShell")),
                KeyBinding::new("f9", ToggleBreakpointAction, Some("OkureShell")),
                KeyBinding::new("ctrl-f5", DebugActiveFileAction, Some("OkureShell")),
                KeyBinding::new("cmd-f5", DebugActiveFileAction, Some("OkureShell")),
                KeyBinding::new("ctrl-alt-r", RunActiveFileAction, Some("OkureShell")),
                KeyBinding::new("cmd-alt-r", RunActiveFileAction, Some("OkureShell")),
                KeyBinding::new("ctrl-`", ToggleBottomDrawer, Some("OkureShell")),
                KeyBinding::new("ctrl-b", ToggleSidebarAction, Some("OkureShell")),
                KeyBinding::new("ctrl-\\", ToggleSplitPaneAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-i", ToggleInspectorAction, Some("OkureShell")),
                KeyBinding::new("ctrl-alt-h", OpenWelcomeAction, Some("OkureShell")),
                KeyBinding::new("cmd-alt-h", OpenWelcomeAction, Some("OkureShell")),
                KeyBinding::new("ctrl-n", NewNotebookAction, Some("OkureShell")),
                KeyBinding::new("cmd-n", NewNotebookAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-c", NewCanvasAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-l", NewCanvasQloraAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-r", NewCanvasRlAction, Some("OkureShell")),
                KeyBinding::new("ctrl-o", OpenFileAction, Some("OkureShell")),
                KeyBinding::new("cmd-o", OpenFileAction, Some("OkureShell")),
                KeyBinding::new("ctrl-k ctrl-o", OpenDirectoryAction, Some("OkureShell")),
                KeyBinding::new("ctrl-k o", OpenDirectoryAction, Some("OkureShell")),
                KeyBinding::new("cmd-k cmd-o", OpenDirectoryAction, Some("OkureShell")),
                KeyBinding::new("cmd-k o", OpenDirectoryAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-e", ExportCanvasAction, Some("OkureShell")),
                KeyBinding::new("ctrl-s", SaveActiveTabAction, Some("OkureShell")),
                KeyBinding::new("cmd-s", SaveActiveTabAction, Some("OkureShell")),
                KeyBinding::new("ctrl-w", CloseActiveTabAction, Some("OkureShell")),
                KeyBinding::new("ctrl-,", OpenSettingsAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-t", ToggleThemeAction, Some("OkureShell")),
                KeyBinding::new("ctrl-=", ZoomInAction, Some("OkureShell")),
                KeyBinding::new("ctrl-+", ZoomInAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-=", ZoomInAction, Some("OkureShell")),
                KeyBinding::new("cmd-=", ZoomInAction, Some("OkureShell")),
                KeyBinding::new("cmd-+", ZoomInAction, Some("OkureShell")),
                KeyBinding::new("cmd-shift-=", ZoomInAction, Some("OkureShell")),
                KeyBinding::new("ctrl--", ZoomOutAction, Some("OkureShell")),
                KeyBinding::new("cmd--", ZoomOutAction, Some("OkureShell")),
                KeyBinding::new("ctrl-0", ZoomResetAction, Some("OkureShell")),
                KeyBinding::new("cmd-0", ZoomResetAction, Some("OkureShell")),
                KeyBinding::new("ctrl-shift-k", DiscoverKernelsAction, Some("OkureShell")),
                KeyBinding::new("f5", RefreshWorkspaceAction, Some("OkureShell")),
                KeyBinding::new(
                    "ctrl-space",
                    ShowCompletions,
                    Some("Input && mode == editor"),
                ),
                KeyBinding::new("ctrl-q", QuitAction, Some("OkureShell")),
                KeyBinding::new("escape", ClosePaletteAction, Some("OkureShell")),
            ]);

            let options = WindowOptions {
                window_min_size: Some(size(px(960.), px(640.))),
                ..TitleBar::window_options()
            };

            if let Err(err) = gpui_kit::open_window(options, cx, |window, cx| {
                cx.new(|cx| OkureShell::new(window, cx))
            }) {
                tracing::error!("Failed to open Okure IDE window: {err}");
            }
        });
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    use crate::shell::{
        PaletteCommandId, builtin_palette_commands, filter_palette_commands,
        visible_workspace_nodes,
    };
    use crate::state::{GitFileStatus, WorkspaceNode, parse_git_status_porcelain};
    use crate::views::{FileTabRoute, route_file_extension};

    #[test]
    fn command_palette_fuzzy_filtering_matches_substrings_and_subsequences() {
        let commands = builtin_palette_commands();
        assert_eq!(filter_palette_commands("", &commands).len(), commands.len());

        let qlora = filter_palette_commands("qlora", &commands);
        assert!(!qlora.is_empty());
        assert_eq!(qlora[0].id, PaletteCommandId::NewCanvasQlora);

        let fuzzy = filter_palette_commands("kgl", &commands);
        assert!(!fuzzy.is_empty());

        let theme = filter_palette_commands("ochre light", &commands);
        assert!(theme.iter().any(|c| c.id == PaletteCommandId::SwitchTheme));

        let welcome = filter_palette_commands("welcome", &commands);
        assert!(
            welcome
                .iter()
                .any(|c| c.id == PaletteCommandId::OpenWelcome)
        );

        let demo = filter_palette_commands("5-second", &commands);
        assert!(
            demo.iter()
                .any(|c| c.id == PaletteCommandId::NewCanvasQuickDemo)
        );
    }

    #[test]
    fn tab_routing_maps_extensions_correctly() {
        assert_eq!(
            route_file_extension(Path::new("analysis.ipynb")),
            FileTabRoute::Notebook
        );
        assert_eq!(
            route_file_extension(Path::new("pipeline.ochre")),
            FileTabRoute::Canvas
        );
        assert_eq!(
            route_file_extension(Path::new("housing.csv")),
            FileTabRoute::DataFrame
        );
        assert_eq!(
            route_file_extension(Path::new("train.parquet")),
            FileTabRoute::DataFrame
        );
        assert_eq!(
            route_file_extension(Path::new("metrics.tsv")),
            FileTabRoute::DataFrame
        );
        assert_eq!(
            route_file_extension(Path::new("ridge.dit")),
            FileTabRoute::ModelHub
        );
        assert_eq!(
            route_file_extension(Path::new("qwen.gguf")),
            FileTabRoute::ModelHub
        );
        assert_eq!(
            route_file_extension(Path::new("model.safetensors")),
            FileTabRoute::ModelHub
        );
        assert_eq!(
            route_file_extension(Path::new("train.py")),
            FileTabRoute::Editor
        );
        assert_eq!(
            route_file_extension(Path::new("lib.rs")),
            FileTabRoute::Editor
        );
    }

    #[test]
    fn workspace_git_status_parsing_handles_porcelain_flags() {
        let porcelain = concat!(
            " M src/shell.rs\n",
            "A  src/theme.rs\n",
            "?? notes.ipynb\n",
            "D  deprecated.py\n",
            "R  old.rs -> new.rs\n",
        );
        let parsed = parse_git_status_porcelain(porcelain);
        assert_eq!(parsed.get("src/shell.rs"), Some(&GitFileStatus::Modified));
        assert_eq!(parsed.get("src/theme.rs"), Some(&GitFileStatus::Added));
        assert_eq!(parsed.get("notes.ipynb"), Some(&GitFileStatus::Untracked));
        assert_eq!(parsed.get("deprecated.py"), Some(&GitFileStatus::Deleted));
        assert_eq!(parsed.get("new.rs"), Some(&GitFileStatus::Renamed));
    }

    #[test]
    fn visible_workspace_nodes_respects_collapsed_and_expanded_dirs() {
        let root = PathBuf::from("/ws");
        let make_node = |rel: &str, is_dir: bool, depth: usize| WorkspaceNode {
            path: root.join(rel),
            name: rel.rsplit('/').next().unwrap().to_string(),
            relative_path: rel.to_string(),
            is_dir,
            depth,
            git_status: None,
            extension: None,
        };
        let nodes = vec![
            make_node("README.md", false, 0),
            make_node("src", true, 0),
            make_node("src/lib.rs", false, 1),
            make_node("src/views", true, 1),
            make_node("src/views/mod.rs", false, 2),
        ];

        let mut expanded = BTreeSet::new();
        let top_only: Vec<&str> = visible_workspace_nodes(&nodes, &root, &expanded)
            .into_iter()
            .map(|n| n.relative_path.as_str())
            .collect();
        assert_eq!(top_only, vec!["README.md", "src"]);

        expanded.insert(root.join("src"));
        let one_level: Vec<&str> = visible_workspace_nodes(&nodes, &root, &expanded)
            .into_iter()
            .map(|n| n.relative_path.as_str())
            .collect();
        assert_eq!(
            one_level,
            vec!["README.md", "src", "src/lib.rs", "src/views"]
        );

        expanded.insert(root.join("src/views"));
        let all_visible: Vec<&str> = visible_workspace_nodes(&nodes, &root, &expanded)
            .into_iter()
            .map(|n| n.relative_path.as_str())
            .collect();
        assert_eq!(
            all_visible,
            vec![
                "README.md",
                "src",
                "src/lib.rs",
                "src/views",
                "src/views/mod.rs"
            ]
        );
    }

    #[test]
    fn zoom_keybindings_parse_cleanly() {
        let bindings = [
            "ctrl-=",
            "ctrl-+",
            "ctrl-shift-=",
            "cmd-=",
            "cmd-+",
            "cmd-shift-=",
            "ctrl--",
            "cmd--",
            "ctrl-0",
            "cmd-0",
        ];
        for spec in bindings {
            assert!(
                gpui_kit::Keystroke::parse(spec).is_ok(),
                "expected keystroke `{spec}` to parse"
            );
        }
    }
}
