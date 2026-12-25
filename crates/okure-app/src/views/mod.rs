pub mod canvas_tab;
pub mod dataframe;
pub mod editor;
pub mod model_hub;
pub mod notebook;
pub mod rich_markdown;
pub mod settings;
pub mod smooth_scroll;
pub mod welcome;

use std::path::{Path, PathBuf};

use gpui_kit::{Entity, SharedString};

pub use canvas_tab::{CanvasTabEvent, CanvasTabView};
pub use dataframe::{DataFrameView, DataFrameViewEvent};
pub use editor::{EditorView, EditorViewEvent};
pub use model_hub::{ModelHubView, ModelHubViewEvent};
pub use notebook::{NotebookView, NotebookViewEvent};
pub use settings::{SettingsView, SettingsViewEvent};
pub use welcome::{WelcomeQuickFile, WelcomeStarterKind, WelcomeView, WelcomeViewEvent};

/// High-level route used to decide which view opens a workspace file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileTabRoute {
    Notebook,
    Editor,
    Canvas,
    DataFrame,
    ModelHub,
}

/// Routes a file path to its corresponding Okure tab kind by file extension.
pub fn route_file_extension(path: &Path) -> FileTabRoute {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("ipynb") => FileTabRoute::Notebook,
        Some("ochre") => FileTabRoute::Canvas,
        Some("csv" | "tsv" | "parquet") => FileTabRoute::DataFrame,
        Some("dit" | "gguf" | "safetensors") => FileTabRoute::ModelHub,
        _ => FileTabRoute::Editor,
    }
}

/// Typed view entity hosted inside an editor/workspace tab.
#[derive(Clone)]
pub enum TabKind {
    Welcome(Entity<WelcomeView>),
    Notebook(Entity<NotebookView>),
    Editor(Entity<EditorView>),
    Canvas(Entity<CanvasTabView>),
    DataFrame(Entity<DataFrameView>),
    ModelHub(Entity<ModelHubView>),
    Settings(Entity<SettingsView>),
}

/// Metadata + entity handle for an open workspace tab.
#[derive(Clone)]
pub struct TabItem {
    pub title: SharedString,
    pub path: Option<PathBuf>,
    pub dirty: bool,
    pub kind: TabKind,
}

impl TabItem {
    pub fn new(title: impl Into<SharedString>, path: Option<PathBuf>, kind: TabKind) -> Self {
        Self {
            title: title.into(),
            path,
            dirty: false,
            kind,
        }
    }
}
