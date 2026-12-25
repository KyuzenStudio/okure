use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Editor, EditorState, InputEvent};
use gpui_kit::component::{ActiveTheme, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, EventEmitter, IntoElement, ParentElement, Render, ScrollEvent,
    SharedString, Styled, Subscription, Window, div, point, prelude::FluentBuilder, px,
};
use okure_core::notebook::ScriptLanguage;

use crate::views::smooth_scroll::{
    SmoothScrollAnimator, SmoothScrollCapture, discrete_wheel_pixel_delta,
};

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
    smooth_scroll: SmoothScrollAnimator,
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
            smooth_scroll: SmoothScrollAnimator::new(),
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

    fn handle_smooth_scroll(
        &mut self,
        event: &ScrollEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if cx.reduce_motion() {
            self.smooth_scroll.cancel();
            return;
        }
        let line_height = self
            .editor_state
            .read(cx)
            .line_height()
            .unwrap_or_else(|| window.line_height());
        let Some((dx, dy)) = discrete_wheel_pixel_delta(event, line_height) else {
            self.smooth_scroll.cancel();
            return;
        };

        self.smooth_scroll.push_delta(dx, dy, Instant::now());
        self.schedule_smooth_scroll(window, cx);
        cx.stop_propagation();
    }

    fn schedule_smooth_scroll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.smooth_scroll.mark_scheduled() {
            return;
        }
        let weak = cx.weak_entity();
        window.on_next_frame(move |window, cx| {
            let _ = weak.update(cx, |this, cx| {
                this.smooth_scroll.clear_scheduled();
                this.tick_smooth_scroll(window, cx);
            });
        });
    }

    fn tick_smooth_scroll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (step_x, step_y) = self.smooth_scroll.step(Instant::now());
        if step_x == 0.0 && step_y == 0.0 {
            return;
        }

        let hit_y_edge = self.editor_state.update(cx, |state, cx| {
            if step_x.abs() > f64::EPSILON {
                let current = state.scroll_offset();
                let next_y = state.scroll_y_f64() + step_y;
                state
                    .set_scroll_offset(point(current.x + px(step_x as f32), px(next_y as f32)), cx);
                false
            } else {
                let before_y = state.scroll_y_f64();
                state.scroll_by_y_f64(step_y, cx);
                let after_y = state.scroll_y_f64();
                step_y.abs() > 0.0 && (after_y - before_y).abs() < 1e-4
            }
        });

        if hit_y_edge {
            self.smooth_scroll.clear_y();
        }
        if self.smooth_scroll.has_remaining() {
            self.schedule_smooth_scroll(window, cx);
        }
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
                // Quiet VS Code-style breadcrumb & contextual action strip
                h_flex()
                    .w_full()
                    .h(px(26.))
                    .px_3()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border.opacity(0.65))
                    .bg(theme.background)
                    .child(
                        h_flex()
                            .gap_2()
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
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(10.5))
                                    .text_color(theme.muted_foreground)
                                    .px_1()
                                    .child(self.language_name.to_ascii_lowercase()),
                            )
                            .when(self.script_language.is_some(), |row| {
                                row.child(
                                    Button::new("editor-open-notebook")
                                        .xsmall()
                                        .ghost()
                                        .label("Notebook")
                                        .tooltip("Open # %% Script as Interactive Notebook")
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
                                        .icon(IconName::RotateCw)
                                        .tooltip("Reload from Disk")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.reload_from_disk(window, cx);
                                        })),
                                )
                            })
                            .when(self.dirty, |row| {
                                row.child(
                                    Button::new("editor-save")
                                        .xsmall()
                                        .ghost()
                                        .label("Save")
                                        .tooltip("Save File (Ctrl+S)")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.save(cx);
                                        })),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(SmoothScrollCapture::new(
                        div()
                            .size_full()
                            .p_2()
                            .child(Editor::new(&self.editor_state).h_full().bordered(false)),
                        cx.listener(|this, event: &ScrollEvent, window, cx| {
                            this.handle_smooth_scroll(event, window, cx);
                        }),
                    )),
            )
    }
}
