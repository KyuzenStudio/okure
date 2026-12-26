use std::collections::BTreeSet;
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use gpui_kit::assets::IconName as LucideIcon;
use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{
    Editor, EditorState, GutterDecoration, GutterDecorationCollection, InputEvent, RangeDecoration,
    RangeDecorationCollection, RangeDecorationStyle, Rope, RopeExt, ShowDocumentHandler,
};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::{ActiveTheme, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    App, AppContext, Context, EventEmitter, InteractiveElement, IntoElement, ListAlignment,
    ListState, MouseButton, MouseDownEvent, ParentElement, Render, ScrollEvent, SharedString,
    Styled, Subscription, Task, Window, div, list, point, prelude::FluentBuilder, px, rems,
};
use okure_core::notebook::ScriptLanguage;

use crate::ide_tools::is_runnable_script;
use crate::lsp_client::{
    DiagnosticProblem, LspLanguage, LspManager, convert_lsp_diagnostics, lsp_language_for_path,
    lsp_uri_to_path, okure_completion_highlighter,
};
use crate::theme::OkurePalette;
use crate::views::rich_markdown::{
    ParsedRichMarkdown, parse_rich_markdown_chunked, render_cached_markdown_block,
};
use crate::views::smooth_scroll::{
    SmoothScrollAnimator, SmoothScrollCapture, discrete_wheel_pixel_delta,
};

const AUTO_SAVE_DEBOUNCE: Duration = Duration::from_millis(800);
const LSP_DID_CHANGE_DEBOUNCE: Duration = Duration::from_millis(150);
const PREVIEW_REFRESH_DEBOUNCE: Duration = Duration::from_millis(120);
const MARKDOWN_CHUNK_LINES: usize = 16;
static EDITOR_PREVIEW_COUNTER: AtomicUsize = AtomicUsize::new(1);

fn text_fingerprint(text: &str) -> (u64, usize) {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    (hasher.finish(), text.len())
}

/// Display mode for Markdown files inside [`EditorView`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkdownViewMode {
    Edit,
    Split,
    Preview,
}

impl MarkdownViewMode {
    /// Toggles between full Preview and Edit mode.
    pub fn toggle_preview(self) -> Self {
        if self == Self::Preview {
            Self::Edit
        } else {
            Self::Preview
        }
    }

    /// Toggles between side-by-side Split and Edit mode.
    pub fn toggle_split(self) -> Self {
        if self == Self::Split {
            Self::Edit
        } else {
            Self::Split
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Edit => "Edit",
            Self::Split => "Split",
            Self::Preview => "Preview",
        }
    }
}

/// Returns `true` when `path` has a Markdown extension (`.md`, `.markdown`, `.mdx`, `.mkd`).
pub fn is_markdown_path(path: Option<&Path>) -> bool {
    path.and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "md" | "markdown" | "mdx" | "mkd"
            )
        })
}

fn default_markdown_mode(is_markdown: bool, content: &str) -> MarkdownViewMode {
    if !is_markdown {
        MarkdownViewMode::Edit
    } else if content.trim().is_empty() {
        MarkdownViewMode::Split
    } else {
        MarkdownViewMode::Preview
    }
}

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
    DebugFileRequested(PathBuf),
    OpenLocationRequested {
        path: PathBuf,
        line: usize,
        col: usize,
    },
    DiagnosticsUpdated {
        path: PathBuf,
        problems: Vec<DiagnosticProblem>,
    },
    BreakpointToggled {
        path: PathBuf,
        line: usize,
        enabled: bool,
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
        Some("md" | "markdown" | "mdx" | "mkd") => "markdown",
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

fn build_diagnostic_problems(
    path: &Path,
    diags: &[lsp_types::Diagnostic],
) -> Vec<DiagnosticProblem> {
    diags
        .iter()
        .map(|diag| {
            let (line, col) = lsp_position_to_line_col(diag.range.start);
            DiagnosticProblem {
                path: path.to_path_buf(),
                line,
                col,
                severity: diag
                    .severity
                    .unwrap_or(lsp_types::DiagnosticSeverity::INFORMATION),
                message: diag.message.clone(),
                source: diag.source.clone(),
            }
        })
        .collect()
}

fn is_debuggable_script(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("py") || ext.eq_ignore_ascii_case("rs"))
}

fn line_byte_range(rope: &Rope, line_one_based: usize) -> Option<Range<usize>> {
    let row = line_one_based.checked_sub(1)?;
    if row >= rope.lines_len() {
        return None;
    }
    let start = rope.line_start_offset(row);
    let end = rope.line_end_offset(row).max(start);
    Some(start..end)
}

fn sort_lsp_edits_reverse(edits: &[lsp_types::TextEdit]) -> Vec<lsp_types::TextEdit> {
    let mut sorted = edits.to_vec();
    sorted.sort_by(|a, b| {
        (
            b.range.end.line,
            b.range.end.character,
            b.range.start.line,
            b.range.start.character,
        )
            .cmp(&(
                a.range.end.line,
                a.range.end.character,
                a.range.start.line,
                a.range.start.character,
            ))
    });
    sorted
}

/// Multi-language source code editor view with save, LSP integration & `# %%` notebook promotion.
pub struct EditorView {
    file_path: Option<PathBuf>,
    language_name: &'static str,
    script_language: Option<ScriptLanguage>,
    is_markdown: bool,
    markdown_mode: MarkdownViewMode,
    preview_id: usize,
    parsed_markdown: Arc<ParsedRichMarkdown>,
    parsed_markdown_fp: (u64, usize),
    editor_state: gpui_kit::Entity<EditorState>,
    gutter_decorations: GutterDecorationCollection,
    debug_line_decorations: RangeDecorationCollection,
    smooth_scroll: SmoothScrollAnimator,
    preview_list_state: ListState,
    preview_smooth_scroll: SmoothScrollAnimator,
    lsp_manager: Option<Arc<LspManager>>,
    lsp_language: Option<LspLanguage>,
    error_count: usize,
    warn_count: usize,
    breakpoints: BTreeSet<usize>,
    debug_line: Option<usize>,
    dirty: bool,
    auto_save: bool,
    status_hint: Option<String>,
    _sub: Subscription,
    _diag_task: Option<Task<()>>,
    _auto_save_task: Option<Task<()>>,
    _lsp_sync_task: Option<Task<()>>,
    _preview_refresh_task: Option<Task<()>>,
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
        let is_markdown = is_markdown_path(file_path.as_deref());
        let markdown_mode = default_markdown_mode(is_markdown, &content);
        let preview_id = EDITOR_PREVIEW_COUNTER.fetch_add(1, Ordering::Relaxed);
        let (parsed_markdown, parsed_markdown_fp) = if is_markdown {
            let fp = text_fingerprint(&content);
            (
                Arc::new(parse_rich_markdown_chunked(&content, MARKDOWN_CHUNK_LINES)),
                fp,
            )
        } else {
            (Arc::new(ParsedRichMarkdown::default()), (0, 0))
        };
        let preview_list_state =
            ListState::new(parsed_markdown.blocks.len(), ListAlignment::Top, px(240.));
        let script_language = file_path
            .as_deref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .and_then(ScriptLanguage::from_extension);

        let editor_state = cx.new(|cx| {
            EditorState::new(window, cx)
                .language(language_name)
                .soft_wrap(is_markdown)
                .gutter_decorations_width(px(4.))
                .default_value(content)
        });
        let (gutter_decorations, debug_line_decorations) = editor_state.update(cx, |state, cx| {
            (
                state.create_gutter_decorations_collection(Vec::new(), cx),
                state.create_range_decorations_collection(Vec::new(), cx),
            )
        });

        let sub = cx.subscribe_in(&editor_state, window, |this, _state, event, window, cx| {
            if matches!(event, InputEvent::Change) {
                if this.lsp_manager.is_some() && this.file_path.is_some() {
                    this._lsp_sync_task = Some(cx.spawn_in(window, async move |weak, cx| {
                        cx.background_executor()
                            .timer(LSP_DID_CHANGE_DEBOUNCE)
                            .await;
                        let _ = weak.update(cx, |view, cx| {
                            if let (Some(lsp), Some(path)) = (&view.lsp_manager, &view.file_path) {
                                let text = view.editor_state.read(cx).value().to_string();
                                lsp.did_change(path, text);
                            }
                        });
                    }));
                }
                if !this.dirty {
                    this.dirty = true;
                    cx.emit(EditorViewEvent::DirtyChanged(true));
                    cx.notify();
                }
                if this.is_markdown && this.markdown_mode != MarkdownViewMode::Edit {
                    this._preview_refresh_task =
                        Some(cx.spawn_in(window, async move |weak, cx| {
                            cx.background_executor()
                                .timer(PREVIEW_REFRESH_DEBOUNCE)
                                .await;
                            let _ = weak.update(cx, |view, cx| {
                                let text = view.editor_state.read(cx).value();
                                if view.refresh_parsed_markdown(&text) {
                                    cx.notify();
                                }
                            });
                        }));
                }
                if this.auto_save && this.file_path.is_some() {
                    this._auto_save_task = Some(cx.spawn_in(window, async move |weak, cx| {
                        cx.background_executor().timer(AUTO_SAVE_DEBOUNCE).await;
                        let _ = weak.update(cx, |view, cx| {
                            if view.auto_save && view.dirty {
                                view.save(cx);
                            }
                        });
                    }));
                }
            }
        });

        Self {
            file_path,
            language_name,
            script_language,
            is_markdown,
            markdown_mode,
            preview_id,
            parsed_markdown,
            parsed_markdown_fp,
            editor_state,
            gutter_decorations,
            debug_line_decorations,
            smooth_scroll: SmoothScrollAnimator::new(),
            preview_list_state,
            preview_smooth_scroll: SmoothScrollAnimator::new(),
            lsp_manager: None,
            lsp_language: None,
            error_count: 0,
            warn_count: 0,
            breakpoints: BTreeSet::new(),
            debug_line: None,
            dirty: false,
            auto_save: false,
            status_hint: None,
            _sub: sub,
            _diag_task: None,
            _auto_save_task: None,
            _lsp_sync_task: None,
            _preview_refresh_task: None,
        }
    }

    /// Returns the backing filesystem path for this editor buffer, if any.
    pub fn file_path(&self) -> Option<&Path> {
        self.file_path.as_deref()
    }

    /// Returns whether the editor buffer has unsaved changes.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns whether this buffer is a Markdown file with rich preview support.
    pub fn is_markdown(&self) -> bool {
        self.is_markdown
    }

    /// Switches the Markdown display mode (`Edit`, `Split`, or `Preview`).
    pub fn set_markdown_mode(&mut self, mode: MarkdownViewMode, cx: &mut Context<Self>) {
        if !self.is_markdown || self.markdown_mode == mode {
            return;
        }
        if mode == MarkdownViewMode::Edit {
            self.preview_smooth_scroll.cancel();
        } else {
            let text = self.editor_state.read(cx).value();
            self.refresh_parsed_markdown(&text);
        }
        self.markdown_mode = mode;
        cx.notify();
    }

    fn refresh_parsed_markdown(&mut self, text: &str) -> bool {
        if !self.is_markdown {
            return false;
        }
        let fp = text_fingerprint(text);
        if fp == self.parsed_markdown_fp {
            return false;
        }
        let old_len = self.parsed_markdown.blocks.len();
        let parsed = Arc::new(parse_rich_markdown_chunked(text, MARKDOWN_CHUNK_LINES));
        let new_len = parsed.blocks.len();
        self.parsed_markdown = parsed;
        self.parsed_markdown_fp = fp;
        if old_len != new_len {
            self.preview_list_state.reset(new_len);
        } else {
            self.preview_list_state.remeasure();
        }
        true
    }

    /// Toggles between full Preview and Edit mode, returning the new mode.
    pub fn toggle_markdown_preview(&mut self, cx: &mut Context<Self>) -> MarkdownViewMode {
        let next = self.markdown_mode.toggle_preview();
        self.set_markdown_mode(next, cx);
        self.markdown_mode
    }

    /// Toggles between Split and Edit mode, returning the new mode.
    pub fn toggle_markdown_split(&mut self, cx: &mut Context<Self>) -> MarkdownViewMode {
        let next = self.markdown_mode.toggle_split();
        self.set_markdown_mode(next, cx);
        self.markdown_mode
    }

    /// Enables or disables debounced auto-save (~800 ms after edits).
    pub fn set_auto_save(&mut self, enabled: bool) {
        self.auto_save = enabled;
        if !enabled {
            self._auto_save_task = None;
        }
    }

    /// Returns the 1-based `(line, col)` cursor position in the active editor buffer.
    pub fn cursor_line_col(&self, cx: &App) -> (usize, usize) {
        lsp_position_to_line_col(self.editor_state.read(cx).cursor_position())
    }

    /// Returns the sorted list of 1-based breakpoint lines set in this buffer.
    pub fn breakpoints(&self) -> Vec<usize> {
        self.breakpoints.iter().copied().collect()
    }

    /// Toggles a breakpoint at the current cursor line and emits [`EditorViewEvent::BreakpointToggled`]
    /// when a backing file path exists.
    pub fn toggle_breakpoint_at_cursor(
        &mut self,
        cx: &mut Context<Self>,
    ) -> Option<(PathBuf, usize, bool)> {
        let line = self.cursor_line_col(cx).0;
        let enabled = if self.breakpoints.remove(&line) {
            false
        } else {
            self.breakpoints.insert(line);
            true
        };
        self.sync_debug_decorations(cx);
        let result = self.file_path.clone().map(|path| (path, line, enabled));
        if let Some((ref path, line, enabled)) = result {
            cx.emit(EditorViewEvent::BreakpointToggled {
                path: path.clone(),
                line,
                enabled,
            });
        }
        cx.notify();
        result
    }

    /// Removes a 1-based breakpoint line, refreshes decorations, and notifies listeners.
    pub fn remove_breakpoint(&mut self, line: usize, cx: &mut Context<Self>) {
        if self.breakpoints.remove(&line) {
            self.sync_debug_decorations(cx);
            if let Some(path) = self.file_path.clone() {
                cx.emit(EditorViewEvent::BreakpointToggled {
                    path,
                    line,
                    enabled: false,
                });
            }
            cx.notify();
        }
    }

    /// Updates the active debug execution line (1-based), highlights it, and jumps the cursor there.
    pub fn set_debug_line(
        &mut self,
        line: Option<usize>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.debug_line = line;
        self.sync_debug_decorations(cx);
        if let Some(target_line) = line {
            self.jump_to_line_col(target_line, 1, window, cx);
        } else {
            cx.notify();
        }
    }

    fn sync_debug_decorations(&self, cx: &mut Context<Self>) {
        let danger = cx.theme().danger;
        let warning = cx.theme().warning;
        let (gutter_marks, range_marks) = {
            let rope = self.editor_state.read(cx).text();
            let mut gutter_marks =
                Vec::with_capacity(self.breakpoints.len() + usize::from(self.debug_line.is_some()));
            for &line in &self.breakpoints {
                if let Some(range) = line_byte_range(rope, line) {
                    gutter_marks.push(GutterDecoration::new(range).with_color(danger));
                }
            }
            let mut range_marks = Vec::new();
            if let Some(line) = self.debug_line
                && let Some(range) = line_byte_range(rope, line)
            {
                gutter_marks.push(GutterDecoration::new(range.clone()).with_color(warning));
                if !range.is_empty() {
                    range_marks.push(
                        RangeDecoration::new(range)
                            .with_style(RangeDecorationStyle::Fill)
                            .with_color(warning.opacity(0.22)),
                    );
                }
            }
            (gutter_marks, range_marks)
        };
        self.gutter_decorations.set(gutter_marks, cx);
        self.debug_line_decorations.set(range_marks, cx);
    }

    /// Applies LSP [`lsp_types::TextEdit`] values to the active editor buffer.
    pub fn apply_text_edits(
        &mut self,
        edits: &[lsp_types::TextEdit],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if edits.is_empty() {
            return;
        }
        let ordered = sort_lsp_edits_reverse(edits);
        self.editor_state.update(cx, |state, cx| {
            state.apply_lsp_edits(&ordered, window, cx);
        });
        cx.notify();
    }

    /// Reloads the buffer from disk if it has no unsaved edits and disk contents differ.
    pub fn reload_if_clean(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.dirty {
            return;
        }
        let Some(ref path) = self.file_path else {
            return;
        };
        let Ok(disk_content) = fs::read_to_string(path) else {
            return;
        };
        if self.editor_state.read(cx).value().as_ref() == disk_content.as_str() {
            return;
        }
        if let Some(lsp) = &self.lsp_manager {
            lsp.did_change(path, disk_content.clone());
        }
        self.editor_state.update(cx, |state, cx| {
            state.set_value(disk_content, window, cx);
        });
        self.dirty = false;
        self.sync_debug_decorations(cx);
        self.status_hint = Some("Reloaded".to_string());
        cx.notify();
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
            lsp_cfg.set_completion_highlighter(okure_completion_highlighter());
            lsp_cfg.completion_menu.max_width = px(440.);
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
                let problems = build_diagnostic_problems(&diag_path, &diags);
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
                    cx.emit(EditorViewEvent::DiagnosticsUpdated {
                        path: diag_path.clone(),
                        problems,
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
                self._auto_save_task = None;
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
                if self.is_markdown {
                    self.refresh_parsed_markdown(&content);
                }
                self.editor_state.update(cx, |state, cx| {
                    state.set_value(content, window, cx);
                });
                self.dirty = false;
                self.sync_debug_decorations(cx);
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
        self.tick_smooth_scroll(window, cx);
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

    fn handle_preview_smooth_scroll(
        &mut self,
        event: &ScrollEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if cx.reduce_motion() {
            self.preview_smooth_scroll.cancel();
            return;
        }
        let Some((_, dy)) = discrete_wheel_pixel_delta(event, window.line_height()) else {
            self.preview_smooth_scroll.cancel();
            return;
        };
        if dy.abs() <= f64::EPSILON {
            return;
        }

        self.preview_smooth_scroll
            .push_delta(0.0, dy, Instant::now());
        self.tick_preview_smooth_scroll(window, cx);
        cx.stop_propagation();
    }

    fn schedule_preview_smooth_scroll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.preview_smooth_scroll.mark_scheduled() {
            return;
        }
        let weak = cx.weak_entity();
        window.on_next_frame(move |window, cx| {
            let _ = weak.update(cx, |this, cx| {
                this.preview_smooth_scroll.clear_scheduled();
                this.tick_preview_smooth_scroll(window, cx);
            });
        });
    }

    fn tick_preview_smooth_scroll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (_, step_y) = self.preview_smooth_scroll.step(Instant::now());
        if step_y == 0.0 {
            return;
        }

        let before_y = self.preview_list_state.scroll_px_offset_for_scrollbar().y;
        self.preview_list_state.scroll_by(px(-step_y as f32));
        let after_y = self.preview_list_state.scroll_px_offset_for_scrollbar().y;

        if (after_y - before_y).abs() < px(0.01) {
            self.preview_smooth_scroll.clear_y();
        } else {
            cx.notify();
        }

        if self.preview_smooth_scroll.has_remaining() {
            self.schedule_preview_smooth_scroll(window, cx);
        }
    }

    fn render_markdown_preview_pane(
        &self,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        is_split: bool,
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let block_count = self.parsed_markdown.blocks.len();
        if block_count == 0 {
            return h_flex()
                .size_full()
                .min_h_0()
                .justify_center()
                .items_start()
                .bg(theme.background)
                .child(
                    div()
                        .w_full()
                        .max_w(px(if is_split { 720. } else { 780. }))
                        .px_6()
                        .py_5()
                        .text_sm()
                        .text_color(theme.muted_foreground)
                        .child("Empty Markdown file — switch to Split or Edit to start writing"),
                )
                .into_any_element();
        }

        let parsed = self.parsed_markdown.clone();
        let preview_id = self.preview_id;
        let theme_for_list = theme.clone();
        let palette_for_list = *palette;
        let max_col_w = if is_split { 720. } else { 780. };

        div()
            .relative()
            .size_full()
            .min_h_0()
            .bg(theme.background)
            .when(!is_split, |container| {
                container.on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, ev: &MouseDownEvent, _, cx| {
                        if ev.click_count >= 2 {
                            this.set_markdown_mode(MarkdownViewMode::Split, cx);
                        }
                    }),
                )
            })
            .child(SmoothScrollCapture::new(
                list(self.preview_list_state.clone(), move |ix, _window, _cx| {
                    let Some(block) = parsed.blocks.get(ix) else {
                        return div().into_any_element();
                    };
                    h_flex()
                        .w_full()
                        .justify_center()
                        .child(
                            div()
                                .w_full()
                                .max_w(px(max_col_w))
                                .px_6()
                                .when(ix == 0, |d| d.pt_5())
                                .pb(if ix + 1 == block_count {
                                    px(32.)
                                } else {
                                    px(8.)
                                })
                                .child(render_cached_markdown_block(
                                    ("ed-md-preview", preview_id),
                                    ix,
                                    block,
                                    &theme_for_list,
                                    &palette_for_list,
                                )),
                        )
                        .into_any_element()
                })
                .size_full(),
                cx.listener(|this, event: &ScrollEvent, window, cx| {
                    this.handle_preview_smooth_scroll(event, window, cx);
                }),
            ))
            .vertical_scrollbar(&self.preview_list_state)
            .into_any_element()
    }
}

impl Render for EditorView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let theme = &theme;
        let palette = OkurePalette::from_theme(theme);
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
        let debuggable_path = self
            .file_path
            .as_ref()
            .filter(|p| is_debuggable_script(p))
            .cloned();
        let breakpoint_count = self.breakpoints.len();
        let debug_line = self.debug_line;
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
                // Quiet editorial breadcrumb & contextual action strip
                h_flex()
                    .w_full()
                    .h(rems(2.125))
                    .px_4()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border.opacity(0.5))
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
                            .when(
                                self.error_count > 0
                                    || self.warn_count > 0
                                    || breakpoint_count > 0
                                    || debug_line.is_some(),
                                |row| {
                                    row.child(
                                        h_flex()
                                            .gap_1()
                                            .items_center()
                                            .px_1()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_size(px(10.5))
                                            .when(breakpoint_count > 0, |b| {
                                                b.child(
                                                    div()
                                                        .text_color(theme.danger)
                                                        .child(format!("BP:{breakpoint_count}")),
                                                )
                                            })
                                            .when_some(debug_line, |b, line| {
                                                b.child(
                                                    div()
                                                        .text_color(theme.warning)
                                                        .child(format!("D:{line}")),
                                                )
                                            })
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
                                },
                            )
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(10.5))
                                    .text_color(theme.muted_foreground)
                                    .px_1()
                                    .child(lang_label),
                            )
                            .when(self.is_markdown, |row| {
                                let mode = self.markdown_mode;
                                let mode_btn =
                                    |id: &'static str,
                                     target: MarkdownViewMode,
                                     tooltip: &'static str| {
                                        let active = mode == target;
                                        Button::new(id)
                                            .small()
                                            .ghost()
                                            .label(target.label())
                                            .tooltip(tooltip)
                                            .when(active, |b| {
                                                b.bg(palette.ochre_soft_bg)
                                                    .text_color(palette.ochre_accent)
                                            })
                                            .when(!active, |b| b.text_color(theme.muted_foreground))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.set_markdown_mode(target, cx);
                                            }))
                                    };
                                row.child(
                                    h_flex()
                                        .gap(px(2.))
                                        .p(px(2.))
                                        .rounded(px(5.))
                                        .bg(palette.surface_card)
                                        .border_1()
                                        .border_color(theme.border.opacity(0.6))
                                        .child(mode_btn(
                                            "editor-md-edit",
                                            MarkdownViewMode::Edit,
                                            "Markdown Source Only",
                                        ))
                                        .child(mode_btn(
                                            "editor-md-split",
                                            MarkdownViewMode::Split,
                                            "Side-by-Side Preview (Ctrl+K V)",
                                        ))
                                        .child(mode_btn(
                                            "editor-md-preview",
                                            MarkdownViewMode::Preview,
                                            "Markdown Preview (Ctrl+Shift+V)",
                                        )),
                                )
                            })
                            .when_some(debuggable_path, |row, path| {
                                row.child(
                                    Button::new("editor-debug-script")
                                        .small()
                                        .ghost()
                                        .icon(LucideIcon::Bug)
                                        .tooltip("Debug Script (Ctrl+F5)")
                                        .on_click(cx.listener(move |_, _, _, cx| {
                                            cx.emit(EditorViewEvent::DebugFileRequested(
                                                path.clone(),
                                            ));
                                        })),
                                )
                            })
                            .when_some(runnable_path, |row, path| {
                                row.child(
                                    Button::new("editor-run-script")
                                        .small()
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
                                        .small()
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
                                        .small()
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
                                        .small()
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
            .child(match self.markdown_mode {
                MarkdownViewMode::Edit => div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(SmoothScrollCapture::new(
                        div()
                            .size_full()
                            .px_4()
                            .py_2()
                            .child(Editor::new(&self.editor_state).h_full().bordered(false)),
                        cx.listener(|this, event: &ScrollEvent, window, cx| {
                            this.handle_smooth_scroll(event, window, cx);
                        }),
                    ))
                    .into_any_element(),
                MarkdownViewMode::Preview => div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(self.render_markdown_preview_pane(theme, &palette, false, cx))
                    .into_any_element(),
                MarkdownViewMode::Split => {
                    h_flex()
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .h_full()
                                .border_r_1()
                                .border_color(theme.border.opacity(0.6))
                                .child(SmoothScrollCapture::new(
                                    div().size_full().px_4().py_2().child(
                                        Editor::new(&self.editor_state).h_full().bordered(false),
                                    ),
                                    cx.listener(|this, event: &ScrollEvent, window, cx| {
                                        this.handle_smooth_scroll(event, window, cx);
                                    }),
                                )),
                        )
                        .child(
                            div().flex_1().min_w_0().h_full().child(
                                self.render_markdown_preview_pane(theme, &palette, true, cx),
                            ),
                        )
                        .into_any_element()
                }
            })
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

    #[test]
    fn build_diagnostic_problems_converts_one_based_coords_and_defaults_severity() {
        let diags = vec![
            lsp_types::Diagnostic {
                range: Range::new(Position::new(2, 4), Position::new(2, 8)),
                severity: Some(DiagnosticSeverity::ERROR),
                source: Some("pyright".to_string()),
                message: "undefined name".to_string(),
                ..Default::default()
            },
            lsp_types::Diagnostic {
                range: Range::new(Position::new(0, 0), Position::new(0, 1)),
                severity: None,
                source: None,
                message: "info item".to_string(),
                ..Default::default()
            },
        ];
        let path = Path::new("/tmp/script.py");
        let problems = build_diagnostic_problems(path, &diags);
        assert_eq!(problems.len(), 2);
        assert_eq!(problems[0].path, path);
        assert_eq!(problems[0].line, 3);
        assert_eq!(problems[0].col, 5);
        assert_eq!(problems[0].severity, DiagnosticSeverity::ERROR);
        assert_eq!(problems[0].source.as_deref(), Some("pyright"));
        assert_eq!(problems[0].message, "undefined name");
        assert_eq!(problems[1].line, 1);
        assert_eq!(problems[1].col, 1);
        assert_eq!(problems[1].severity, DiagnosticSeverity::INFORMATION);
        assert!(problems[1].source.is_none());
    }

    #[test]
    fn is_debuggable_script_matches_py_and_rs_case_insensitively() {
        assert!(is_debuggable_script(Path::new("main.py")));
        assert!(is_debuggable_script(Path::new("MAIN.PY")));
        assert!(is_debuggable_script(Path::new("lib.rs")));
        assert!(is_debuggable_script(Path::new("mod.RS")));
        assert!(!is_debuggable_script(Path::new("query.sql")));
        assert!(!is_debuggable_script(Path::new("notes.md")));
        assert!(!is_debuggable_script(Path::new("noext")));
    }

    #[test]
    fn line_byte_range_computes_expected_offsets_and_bounds() {
        let rope = Rope::from("abc\ndefg\n\nhi");
        assert_eq!(line_byte_range(&rope, 0), None);
        assert_eq!(line_byte_range(&rope, 1), Some(0..3));
        assert_eq!(line_byte_range(&rope, 2), Some(4..8));
        assert_eq!(line_byte_range(&rope, 3), Some(9..9));
        assert_eq!(line_byte_range(&rope, 4), Some(10..12));
        assert_eq!(line_byte_range(&rope, 5), None);
    }

    #[test]
    fn sort_lsp_edits_reverse_orders_descending_by_range() {
        let make = |sl, sc, el, ec, text: &str| lsp_types::TextEdit {
            range: Range::new(Position::new(sl, sc), Position::new(el, ec)),
            new_text: text.to_string(),
        };
        let edits = vec![
            make(0, 0, 0, 3, "first"),
            make(2, 1, 2, 5, "third"),
            make(1, 0, 1, 2, "second"),
        ];
        let ordered = sort_lsp_edits_reverse(&edits);
        let labels: Vec<&str> = ordered.iter().map(|e| e.new_text.as_str()).collect();
        assert_eq!(labels, vec!["third", "second", "first"]);
    }

    #[test]
    fn is_markdown_path_recognizes_markdown_extensions() {
        assert!(is_markdown_path(Some(Path::new("README.md"))));
        assert!(is_markdown_path(Some(Path::new("notes.MARKDOWN"))));
        assert!(is_markdown_path(Some(Path::new("doc.mdx"))));
        assert!(is_markdown_path(Some(Path::new("page.mkd"))));
        assert!(!is_markdown_path(Some(Path::new("main.py"))));
        assert!(!is_markdown_path(None));
    }

    #[test]
    fn markdown_view_mode_toggle_transitions() {
        assert_eq!(
            MarkdownViewMode::Edit.toggle_preview(),
            MarkdownViewMode::Preview
        );
        assert_eq!(
            MarkdownViewMode::Split.toggle_preview(),
            MarkdownViewMode::Preview
        );
        assert_eq!(
            MarkdownViewMode::Preview.toggle_preview(),
            MarkdownViewMode::Edit
        );
        assert_eq!(
            MarkdownViewMode::Edit.toggle_split(),
            MarkdownViewMode::Split
        );
        assert_eq!(
            MarkdownViewMode::Preview.toggle_split(),
            MarkdownViewMode::Split
        );
        assert_eq!(
            MarkdownViewMode::Split.toggle_split(),
            MarkdownViewMode::Edit
        );
    }

    #[test]
    fn default_markdown_mode_opens_non_empty_in_preview_and_empty_in_split() {
        assert_eq!(
            default_markdown_mode(false, "# Title"),
            MarkdownViewMode::Edit
        );
        assert_eq!(
            default_markdown_mode(true, "   \n  "),
            MarkdownViewMode::Split
        );
        assert_eq!(
            default_markdown_mode(true, "# Hello\nBody"),
            MarkdownViewMode::Preview
        );
    }
}
