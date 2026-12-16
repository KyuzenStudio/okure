use std::fs;
use std::path::{Path, PathBuf};

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Editor, EditorState, InputEvent};
use gpui_kit::component::{ActiveTheme, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, EventEmitter, IntoElement, ParentElement, Render, SharedString, Styled,
    Subscription, Window, div, prelude::FluentBuilder, px,
};
use okure_core::notebook::ScriptLanguage;

/// Events emitted by [`EditorView`] to `OkureShell`.
#[derive(Debug, Clone)]
pub enum EditorViewEvent {
    DirtyChanged(bool),
    Saved(PathBuf),
    OpenAsNotebookRequested {
        path: Option<PathBuf>,
        content: String,
        language: ScriptLanguage,
    },
    StatusMessage(String),
}

/// Maps a file extension to the `gpui_component::highlighter` language identifier.
pub fn highlighter_language_for_path(path: Option<&Path>) -> &'static str {
    let ext = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    match ext.as_deref() {
        Some("py" | "pyi") => "python",
        Some("rs") => "rust",
        Some("sql") => "sql",
        Some("md" | "markdown") => "markdown",
        Some("toml") => "toml",
        Some("yaml" | "yml") => "yaml",
        Some("json") => "json",
        Some("sh" | "bash") => "bash",
        Some("r") => "python",
        Some("jl") => "python",
        _ => "text",
    }
}

/// Multi-language source code editor view with save & `# %%` notebook promotion.
pub struct EditorView {
    file_path: Option<PathBuf>,
    language_name: &'static str,
    script_language: Option<ScriptLanguage>,
    editor_state: gpui_kit::Entity<EditorState>,
    dirty: bool,
    status_hint: Option<String>,
    _sub: Subscription,
}

impl EventEmitter<EditorViewEvent> for EditorView {}

impl EditorView {
    /// Creates an [`EditorView`] pre-loaded with `content` and optional backing `file_path`.
    pub fn new(
        file_path: Option<PathBuf>,
        content: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let language_name = highlighter_language_for_path(file_path.as_deref());
        let script_language = file_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .and_then(ScriptLanguage::from_extension);

        let editor_state = cx.new(|cx| {
            EditorState::new(window, cx)
                .language(language_name)
                .default_value(content)
        });

        let sub = cx.subscribe_in(&editor_state, window, |this, _, event, _window, cx| {
            if matches!(event, InputEvent::Change) && !this.dirty {
                this.dirty = true;
                cx.emit(EditorViewEvent::DirtyChanged(true));
                cx.notify();
            }
        });

        Self {
            file_path,
            language_name,
            script_language,
            editor_state,
            dirty: false,
            status_hint: None,
            _sub: sub,
        }
    }

    /// Saves the current buffer to disk if a backing path exists.
    pub fn save(&mut self, cx: &mut Context<Self>) {
        let Some(ref path) = self.file_path else {
            let msg = "No file path assigned; open a workspace file to save".to_string();
            self.status_hint = Some(msg.clone());
            cx.emit(EditorViewEvent::StatusMessage(msg));
            cx.notify();
            return;
        };

        let content = self.editor_state.read(cx).value().to_string();
        match fs::write(path, content) {
            Ok(()) => {
                self.dirty = false;
                self.status_hint = Some("Saved".to_string());
                cx.emit(EditorViewEvent::DirtyChanged(false));
                cx.emit(EditorViewEvent::Saved(path.clone()));
                cx.notify();
            }
            Err(err) => {
                let msg = format!("Save failed: {err}");
                self.status_hint = Some(msg.clone());
                cx.emit(EditorViewEvent::StatusMessage(msg));
                cx.notify();
            }
        }
    }

    fn reload_from_disk(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ref path) = self.file_path else {
            return;
        };
        match fs::read_to_string(path) {
            Ok(content) => {
                self.editor_state.update(cx, |state, cx| {
                    state.set_value(content, window, cx);
                });
                self.dirty = false;
                self.status_hint = Some("Reloaded".to_string());
                cx.emit(EditorViewEvent::DirtyChanged(false));
                cx.notify();
            }
            Err(err) => {
                let msg = format!("Reload failed: {err}");
                self.status_hint = Some(msg.clone());
                cx.emit(EditorViewEvent::StatusMessage(msg));
                cx.notify();
            }
        }
    }

    fn open_as_notebook(&mut self, cx: &mut Context<Self>) {
        let lang = self.script_language.unwrap_or(ScriptLanguage::Python);
        let content = self.editor_state.read(cx).value().to_string();
        cx.emit(EditorViewEvent::OpenAsNotebookRequested {
            path: self.file_path.clone(),
            content,
            language: lang,
        });
    }
}

impl Render for EditorView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme();
        let path_label: SharedString = self
            .file_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "Untitled buffer".to_string())
            .into();

        v_flex()
            .size_full()
            .bg(theme.background)
            .child(
                h_flex()
                    .w_full()
                    .h(px(26.))
                    .px_3()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.tab_bar)
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .min_w_0()
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(self.language_name.to_ascii_lowercase()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .truncate()
                                    .child(path_label),
                            )
                            .when(self.dirty, |row| {
                                row.child(
                                    div().text_xs().text_color(theme.primary).child("modified"),
                                )
                            })
                            .when_some(self.status_hint.clone(), |row, hint| {
                                row.child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child(hint),
                                )
                            }),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .when(self.script_language.is_some(), |row| {
                                row.child(
                                    Button::new("editor-open-notebook")
                                        .xsmall()
                                        .ghost()
                                        .label("Open # %% Notebook")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.open_as_notebook(cx);
                                        })),
                                )
                            })
                            .when(self.file_path.is_some(), |row| {
                                row.child(
                                    Button::new("editor-reload")
                                        .xsmall()
                                        .ghost()
                                        .label("Reload")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.reload_from_disk(window, cx);
                                        })),
                                )
                            })
                            .child(
                                Button::new("editor-save")
                                    .xsmall()
                                    .ghost()
                                    .label("Save")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.save(cx);
                                    })),
                            ),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .p_2()
                    .child(Editor::new(&self.editor_state).h_full().bordered(false)),
            )
    }
}
