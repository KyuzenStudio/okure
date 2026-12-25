use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Editor, EditorState, InputEvent, ShowDocumentHandler};
use gpui_kit::component::{ActiveTheme, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, EventEmitter, IntoElement, ParentElement, Render, ScrollEvent,
    SharedString, Styled, Subscription, Task, Window, div, point, prelude::FluentBuilder, px,
};
use okure_core::notebook::ScriptLanguage;

use crate::ide_tools::is_runnable_script;
use crate::lsp_client::{
    LspLanguage, LspManager, convert_lsp_diagnostics, lsp_language_for_path, lsp_uri_to_path,
};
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
    RunFileRequested(PathBuf),
    OpenLocationRequested {
        path: PathBuf,
        line: usize,
        col: usize,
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

fn paths_match(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(ca), Ok(cb)) => ca == cb,
        _ => false,
    }
}

fn lsp_position_to_line_col(pos: lsp_types::Position) -> (usize, usize) {
    (
        (pos.line as usize).saturating_add(1),
        (pos.character as usize).saturating_add(1),
    )
}

fn count_diagnostics(diags: &[lsp_types::Diagnostic]) -> (usize, usize) {
    let mut errors = 0_usize;
    let mut warnings = 0_usize;
    for diag in diags {
        match diag.severity {
            Some(lsp_types::DiagnosticSeverity::ERROR) => errors = errors.saturating_add(1),
            Some(lsp_types::DiagnosticSeverity::WARNING) => warnings = warnings.saturating_add(1),
            _ => {}
        }
    }
    (errors, warnings)
}

/// Multi-language source code editor view with save, LSP integration & `# %%` notebook promotion.
pub struct EditorView {
    file_path: Option<PathBuf>,
    language_name: &'static str,
    script_language: Option<ScriptLanguage>,
    editor_state: gpui_kit::Entity<EditorState>,
    smooth_scroll: SmoothScrollAnimator,
    lsp_manager: Option<Arc<LspManager>>,
    lsp_language: Option<LspLanguage>,
    error_count: usize,
    warn_count: usize,
    dirty: bool,
    status_hint: Option<String>,
    _sub: Subscription,
    _diag_task: Option<Task<()>>,
}

impl EventEmitter<EditorViewEvent> for EditorView {}

impl Drop for EditorView {
    fn drop(&mut self) {
        if let (Some(lsp), Some(path)) = (&self.lsp_manager, &self.file_path) {
            lsp.did_close(path);
        }
    }
}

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

        let sub = cx.subscribe_in(&editor_state, window, |this, state, event, _window, cx| {
            if matches!(event, InputEvent::Change) {
                if let (Some(lsp), Some(path)) = (&this.lsp_manager, &this.file_path) {
                    let text = state.read(cx).value().to_string();
                    lsp.did_change(path, text);
                }
                if !this.dirty {
                    this.dirty = true;
                    cx.emit(EditorViewEvent::DirtyChanged(true));
                    cx.notify();
                }
            }
        });

        Self {
            file_path,
            language_name,
            script_language,
            editor_state,
            smooth_scroll: SmoothScrollAnimator::new(),
            lsp_manager: None,
            lsp_language: None,
            error_count: 0,
            warn_count: 0,
            dirty: false,
            status_hint: None,
            _sub: sub,
            _diag_task: None,
        }
    }

    /// Returns the backing filesystem path for this editor buffer, if any.
    pub fn file_path(&self) -> Option<&Path> {
        self.file_path.as_deref()
    }

    /// Attaches an [`LspManager`] for completions, hover, go-to-definition, lifecycle sync,
    /// and live diagnostics when the backing file uses a supported LSP language.
    pub fn attach_lsp(
        &mut self,
        lsp: Arc<LspManager>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let Some(path) = self.file_path.clone() else {
            return;
        };
        let Some(lang) = lsp_language_for_path(&path) else {
            return;
        };

        if let Some(prev) = self.lsp_manager.replace(Arc::clone(&lsp)) {
            prev.did_close(&path);
        }
        self.lsp_language = Some(lang);
        self.error_count = 0;
        self.warn_count = 0;

        let provider = lsp.provider_for_file(path.clone());
        let weak = cx.weak_entity();
        let current_path = path.clone();
        let show_document: ShowDocumentHandler = Rc::new(move |params, window, cx| {
            let Some(target_path) = lsp_uri_to_path(&params.uri) else {
                return false;
            };
            let (line, col) = params
                .selection
                .map(|range| lsp_position_to_line_col(range.start))
                .unwrap_or((1, 1));
            let is_same_file = paths_match(&target_path, &current_path);
            let weak = weak.clone();
            window.defer(cx, move |window, cx| {
                let _ = weak.update(cx, |this, cx| {
                    if is_same_file {
                        this.jump_to_line_col(line, col, window, cx);
                    } else {
                        cx.emit(EditorViewEvent::OpenLocationRequested {
                            path: target_path,
                            line,
                            col,
                        });
                    }
                });
            });
            true
        });

        self.editor_state.update(cx, |state, cx| {
            let lsp_cfg = state.lsp_mut();
            lsp_cfg.completion_provider = Some(provider.clone());
            lsp_cfg.hover_provider = Some(provider.clone());
            lsp_cfg.definition_provider = Some(provider);
            lsp_cfg.show_document = Some(show_document);
            state.refresh(cx);
        });

        let text = self.editor_state.read(cx).value().to_string();
        lsp.did_open(&path, text);

        let rx = lsp.subscribe_diagnostics();
        let diag_path = path;
        self._diag_task = Some(cx.spawn_in(window, async move |this, cx| {
            while let Ok((event_path, diags)) = rx.recv().await {
                if !paths_match(&event_path, &diag_path) {
                    continue;
                }
                let (error_count, warn_count) = count_diagnostics(&diags);
                let converted = convert_lsp_diagnostics(&diags);
                let updated = this.update(cx, |view, cx| {
                    view.error_count = error_count;
                    view.warn_count = warn_count;
                    view.editor_state.update(cx, |state, cx| {
                        if let Some(set) = state.diagnostics_mut() {
                            set.clear();
                            set.extend(converted);
                        }
                        cx.notify();
                    });
                    cx.notify();
                });
                if updated.is_err() {
                    break;
                }
            }
        }));
    }

    /// Moves the cursor to a 1-based `(line, col)` position, scrolls it into view, and focuses the editor.
    pub fn jump_to_line_col(
        &mut self,
        line: usize,
        col: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let line_zero = line.max(1).saturating_sub(1);
        let col_zero = col.max(1).saturating_sub(1);
        let pos = lsp_types::Position::new(
            u32::try_from(line_zero).unwrap_or(u32::MAX),
            u32::try_from(col_zero).unwrap_or(u32::MAX),
        );
        self.editor_state.update(cx, |state, cx| {
            state.set_cursor_position(pos, window, cx);
        });
        cx.notify();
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
                if let Some(lsp) = &self.lsp_manager {
                    lsp.did_save(path);
                }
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
                if let Some(lsp) = &self.lsp_manager {
                    lsp.did_change(path, content.clone());
                }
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
        let runnable_path = self
            .file_path
            .as_ref()
            .filter(|p| is_runnable_script(p))
            .cloned();
        let lang_label: SharedString = match self
            .lsp_manager
            .as_ref()
            .zip(self.lsp_language)
            .and_then(|(lsp, lang)| lsp.server_status_label(lang))
        {
            Some(server) => {
                format!("{} · {server}", self.language_name.to_ascii_lowercase()).into()
            }
            None => self.language_name.to_ascii_lowercase().into(),
        };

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
                            .when(self.error_count > 0 || self.warn_count > 0, |row| {
                                row.child(
                                    h_flex()
                                        .gap_1()
                                        .items_center()
                                        .px_1()
                                        .font_family(theme.mono_font_family.clone())
                                        .text_size(px(10.5))
                                        .when(self.error_count > 0, |b| {
                                            b.child(
                                                div()
                                                    .text_color(theme.danger)
                                                    .child(format!("E:{}", self.error_count)),
                                            )
                                        })
                                        .when(self.warn_count > 0, |b| {
                                            b.child(
                                                div()
                                                    .text_color(theme.warning)
                                                    .child(format!("W:{}", self.warn_count)),
                                            )
                                        }),
                                )
                            })
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(10.5))
                                    .text_color(theme.muted_foreground)
                                    .px_1()
                                    .child(lang_label),
                            )
                            .when_some(runnable_path, |row, path| {
                                row.child(
                                    Button::new("editor-run-script")
                                        .xsmall()
                                        .ghost()
                                        .icon(IconName::Play)
                                        .tooltip("Run Script (Ctrl+Alt+R)")
                                        .on_click(cx.listener(move |_, _, _, cx| {
                                            cx.emit(EditorViewEvent::RunFileRequested(
                                                path.clone(),
                                            ));
                                        })),
                                )
                            })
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

#[cfg(test)]
mod tests {
    use lsp_types::{DiagnosticSeverity, Position, Range};

    use super::*;

    #[test]
    fn lsp_position_converts_to_one_based_line_col() {
        assert_eq!(lsp_position_to_line_col(Position::new(0, 0)), (1, 1));
        assert_eq!(lsp_position_to_line_col(Position::new(4, 9)), (5, 10));
    }

    #[test]
    fn count_diagnostics_counts_errors_and_warnings() {
        let make = |severity| lsp_types::Diagnostic {
            range: Range::new(Position::new(0, 0), Position::new(0, 1)),
            severity,
            message: "msg".to_string(),
            ..Default::default()
        };
        let diags = vec![
            make(Some(DiagnosticSeverity::ERROR)),
            make(Some(DiagnosticSeverity::WARNING)),
            make(Some(DiagnosticSeverity::ERROR)),
            make(Some(DiagnosticSeverity::INFORMATION)),
            make(Some(DiagnosticSeverity::HINT)),
            make(None),
        ];
        assert_eq!(count_diagnostics(&diags), (2, 1));
    }

    #[test]
    fn paths_match_handles_equal_and_distinct_paths() {
        assert!(paths_match(Path::new("/tmp/a.py"), Path::new("/tmp/a.py")));
        assert!(!paths_match(Path::new("/tmp/a.py"), Path::new("/tmp/b.py")));
    }
}
