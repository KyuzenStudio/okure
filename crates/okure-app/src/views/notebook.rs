use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{
    Editor, EditorState, Escape, InputEvent, RopeExt, ShowDocumentHandler,
};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::{ActiveTheme, Icon, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    App, AppContext, Context, Entity, EventEmitter, FocusHandle, Focusable, FontWeight, Image,
    ImageFormat, InteractiveElement, IntoElement, KeyDownEvent, ListAlignment, ListState,
    MouseDownEvent, ObjectFit, ParentElement, Render, ScrollEvent, SharedString,
    StatefulInteractiveElement, Styled, StyledImage, Subscription, Task, Window, div, img, list,
    prelude::FluentBuilder, px, rems,
};
use lsp_types::DiagnosticSeverity;
use okure_core::notebook::{Cell, CellKind, CellOutput, NotebookDoc, ScriptLanguage};
use okure_kernels::{
    AnsiSpan, ExecuteRequest, KernelEvent, KernelLanguage, KernelSession, KernelStatus,
    LocalZmqKernelSession, parse_ansi, try_parse_html_table,
};
use serde_json::Value;

use crate::lsp_client::{
    LspManager, NotebookVirtualDoc, convert_lsp_diagnostics, lsp_uri_to_path,
    okure_completion_highlighter,
};
use crate::runtime::spawn_tokio_channel;
use crate::state::KernelEntry;
use crate::theme::{OkurePalette, ansi_color_to_hsla};
use crate::views::rich_markdown::{
    ParsedRichMarkdown, parse_rich_markdown, render_display_math, render_parsed_rich_markdown,
    render_rich_markdown,
};
use crate::views::smooth_scroll::{
    SmoothScrollAnimator, SmoothScrollCapture, discrete_wheel_pixel_delta,
};

const NB_LSP_SYNC_DEBOUNCE: Duration = Duration::from_millis(180);
const MAX_RENDERED_ANSI_LINES: usize = 400;

struct CachedPlotImage {
    fingerprint: u64,
    image: Arc<Image>,
    natural_width: f32,
    natural_height: f32,
}

#[derive(Clone)]
struct ExpandedPlot {
    image: Arc<Image>,
    natural_width: f32,
    natural_height: f32,
}

struct CachedAnsiLines {
    fingerprint: (u64, usize),
    lines: Arc<Vec<Vec<AnsiSpan>>>,
}

struct CachedMarkdown {
    fingerprint: (u64, usize),
    parsed: Arc<ParsedRichMarkdown>,
}

fn content_fingerprint(text: &str) -> (u64, usize) {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    (hasher.finish(), text.len())
}

static VIRTUAL_NB_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Events emitted by [`NotebookView`] to `OkureShell`.
#[derive(Debug, Clone)]
pub enum NotebookViewEvent {
    DirtyChanged(bool),
    Saved(PathBuf),
    SaveAsRequested,
    OpenLocationRequested {
        path: PathBuf,
        line: usize,
        col: usize,
    },
    VariablesUpdated(Vec<okure_kernels::VariableInfo>),
    RunOvernightKaggleRequested {
        title: String,
        notebook: Box<NotebookDoc>,
    },
    ActiveKernelChanged(Option<String>),
}

struct CellEntry {
    id: String,
    kind: CellKind,
    execution_count: Option<u32>,
    outputs: Vec<CellOutput>,
    editor: Entity<EditorState>,
    last_editor_height: f32,
    markdown_editing: bool,
    running: bool,
    queued: bool,
    elapsed_ms: Option<u64>,
    error_count: usize,
    warn_count: usize,
    metadata: serde_json::Map<String, Value>,
    _sub: Subscription,
}

enum ExecutionStreamMsg {
    Kernel(KernelEvent),
    SessionStarted(Arc<dyn KernelSession>),
    Variables(Vec<okure_kernels::VariableInfo>),
    Finished(Result<(), String>),
}

/// Polyglot interactive notebook view supporting `.ipynb` v4 and `# %%` / `// %%` percent scripts.
pub struct NotebookView {
    focus_handle: FocusHandle,
    file_path: Option<PathBuf>,
    script_language: ScriptLanguage,
    is_percent_script: bool,
    metadata: okure_core::notebook::NotebookMetadata,
    cells: Vec<CellEntry>,
    selected_cell: usize,
    hovered_cell: Option<usize>,
    available_kernels: Vec<KernelEntry>,
    selected_kernel_idx: Option<usize>,
    exec_queue: VecDeque<usize>,
    is_executing: bool,
    active_cell_idx: Option<usize>,
    active_run_started: Option<Instant>,
    dirty: bool,
    status_message: Option<String>,
    copied_cell: Option<(CellKind, String)>,
    pending_chord: Option<(char, Instant)>,
    cell_list_state: ListState,
    smooth_scroll: SmoothScrollAnimator,
    plot_cache: RefCell<HashMap<(String, usize), CachedPlotImage>>,
    expanded_plot: Option<ExpandedPlot>,
    markdown_cache: RefCell<HashMap<String, CachedMarkdown>>,
    ansi_cache: RefCell<HashMap<(String, usize), CachedAnsiLines>>,
    lsp_manager: Option<Arc<LspManager>>,
    virtual_doc: Option<Arc<Mutex<NotebookVirtualDoc>>>,
    workspace_root: PathBuf,
    _diag_task: Option<Task<()>>,
    _lsp_sync_task: Option<Task<()>>,
}

impl EventEmitter<NotebookViewEvent> for NotebookView {}

impl Drop for NotebookView {
    fn drop(&mut self) {
        if let (Some(lsp), Some(vdoc)) = (&self.lsp_manager, &self.virtual_doc) {
            let vpath = vdoc
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .virtual_path
                .clone();
            lsp.did_close(&vpath);
        }
    }
}

impl Focusable for NotebookView {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl NotebookView {
    /// Creates a [`NotebookView`] from an existing [`NotebookDoc`] and optional file path.
    pub fn new(
        doc: NotebookDoc,
        file_path: Option<PathBuf>,
        is_percent_script: bool,
        available_kernels: Vec<KernelEntry>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let script_language = infer_script_language(&doc, file_path.as_deref());
        let mut cells = Vec::with_capacity(doc.cells.len().max(1));
        for cell in doc.cells {
            cells.push(Self::build_cell_entry(cell, script_language, window, cx));
        }
        if cells.is_empty() {
            cells.push(Self::build_cell_entry(
                Cell::code(""),
                script_language,
                window,
                cx,
            ));
        }

        let selected_kernel_idx =
            pick_matching_kernel(&available_kernels, script_language.kernel_language());
        let cell_list_state = ListState::new(cells.len() + 2, ListAlignment::Top, px(280.));

        Self {
            focus_handle: cx.focus_handle(),
            file_path,
            script_language,
            is_percent_script,
            metadata: doc.metadata,
            cells,
            selected_cell: 0,
            hovered_cell: None,
            available_kernels,
            selected_kernel_idx,
            exec_queue: VecDeque::new(),
            is_executing: false,
            active_cell_idx: None,
            active_run_started: None,
            dirty: false,
            status_message: None,
            copied_cell: None,
            pending_chord: None,
            cell_list_state,
            smooth_scroll: SmoothScrollAnimator::new(),
            plot_cache: RefCell::new(HashMap::new()),
            expanded_plot: None,
            markdown_cache: RefCell::new(HashMap::new()),
            ansi_cache: RefCell::new(HashMap::new()),
            lsp_manager: None,
            virtual_doc: None,
            workspace_root: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            _diag_task: None,
            _lsp_sync_task: None,
        }
    }

    fn comment_prefix_for(lang: ScriptLanguage) -> &'static str {
        match lang {
            ScriptLanguage::Rust => "//",
            _ => "#",
        }
    }

    fn virtual_ext_for(lang: ScriptLanguage) -> Option<&'static str> {
        match lang {
            ScriptLanguage::Python => Some("py"),
            ScriptLanguage::Rust => Some("rs"),
            _ => None,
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

    fn code_cell_sources(&self, cx: &App) -> Vec<(String, String)> {
        self.cells
            .iter()
            .filter(|c| c.kind == CellKind::Code)
            .map(|c| (c.id.clone(), c.editor.read(cx).value().to_string()))
            .collect()
    }

    fn attach_lsp_to_cell_editor(
        &self,
        editor: &Entity<EditorState>,
        cell_id: String,
        cx: &mut Context<Self>,
    ) {
        let (Some(lsp), Some(vdoc)) = (&self.lsp_manager, &self.virtual_doc) else {
            return;
        };
        let comment_prefix = Self::comment_prefix_for(self.script_language);
        let provider = lsp.provider_for_notebook_cell(Arc::clone(vdoc), cell_id, comment_prefix);
        let virtual_path = vdoc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .virtual_path
            .clone();
        let vdoc_for_nav = Arc::clone(vdoc);
        let weak = cx.weak_entity();
        let show_document: ShowDocumentHandler = Rc::new(move |params, window, cx| {
            let Some(target_path) = lsp_uri_to_path(&params.uri) else {
                return false;
            };
            let pos = params
                .selection
                .map(|r| r.start)
                .unwrap_or_else(|| lsp_types::Position::new(0, 0));
            let is_virtual = Self::paths_match(&target_path, &virtual_path);
            let mapped = if is_virtual {
                vdoc_for_nav
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .map_virtual_position(pos)
                    .map(|(cid, lpos)| (cid.to_string(), lpos))
            } else {
                None
            };
            let weak = weak.clone();
            window.defer(cx, move |window, cx| {
                let _ = weak.update(cx, |this, cx| {
                    if let Some((target_cell_id, local_pos)) = mapped {
                        if let Some(cell_idx) =
                            this.cells.iter().position(|c| c.id == target_cell_id)
                        {
                            this.selected_cell = cell_idx;
                            let editor = this.cells[cell_idx].editor.clone();
                            let fh = editor.read(cx).focus_handle(cx);
                            fh.focus(window, cx);
                            editor.update(cx, |state, cx| {
                                state.set_cursor_position(local_pos, window, cx);
                            });
                            cx.notify();
                        }
                    } else if !is_virtual {
                        cx.emit(NotebookViewEvent::OpenLocationRequested {
                            path: target_path,
                            line: (pos.line as usize).saturating_add(1),
                            col: (pos.character as usize).saturating_add(1),
                        });
                    }
                });
            });
            true
        });

        editor.update(cx, |state, cx| {
            let lsp_cfg = state.lsp_mut();
            lsp_cfg.completion_provider = Some(provider.clone());
            lsp_cfg.hover_provider = Some(provider.clone());
            lsp_cfg.definition_provider = Some(provider);
            lsp_cfg.show_document = Some(show_document);
            lsp_cfg.set_completion_highlighter(okure_completion_highlighter());
            lsp_cfg.completion_menu.max_width = px(440.);
            state.refresh(cx);
        });
    }

    fn sync_virtual_lsp_doc(&self, cx: &App) {
        let (Some(lsp), Some(vdoc)) = (&self.lsp_manager, &self.virtual_doc) else {
            return;
        };
        let comment_prefix = Self::comment_prefix_for(self.script_language);
        let code_cells = self.code_cell_sources(cx);
        let (virtual_path, full_source) = {
            let mut guard = vdoc.lock().unwrap_or_else(|e| e.into_inner());
            let vp = guard.virtual_path.clone();
            *guard = NotebookVirtualDoc::build(vp.clone(), &code_cells, comment_prefix);
            (vp, guard.source.clone())
        };
        lsp.did_change(&virtual_path, full_source);
    }

    /// Attaches an [`LspManager`] backed by a virtual concatenated source file so code cells get
    /// completions, hover, go-to-definition, and live diagnostics across cells.
    pub fn attach_lsp(
        &mut self,
        lsp: Arc<LspManager>,
        workspace_root: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.workspace_root = workspace_root;
        let Some(ext) = Self::virtual_ext_for(self.script_language) else {
            return;
        };
        if let (Some(prev_lsp), Some(prev_vdoc)) =
            (self.lsp_manager.take(), self.virtual_doc.take())
        {
            let prev_path = prev_vdoc
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .virtual_path
                .clone();
            prev_lsp.did_close(&prev_path);
        }

        let seq = VIRTUAL_NB_COUNTER.fetch_add(1, Ordering::Relaxed);
        let base_dir = self
            .file_path
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|p| p.exists())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.workspace_root.clone());
        let virtual_path = base_dir.join(format!(".okure_nb_{seq}.{ext}"));
        let comment_prefix = Self::comment_prefix_for(self.script_language);
        let code_cells = self.code_cell_sources(cx);
        let doc = NotebookVirtualDoc::build(virtual_path.clone(), &code_cells, comment_prefix);
        let initial_source = doc.source.clone();
        let vdoc = Arc::new(Mutex::new(doc));

        self.lsp_manager = Some(Arc::clone(&lsp));
        self.virtual_doc = Some(Arc::clone(&vdoc));

        for idx in 0..self.cells.len() {
            if self.cells[idx].kind == CellKind::Code {
                let editor = self.cells[idx].editor.clone();
                let cell_id = self.cells[idx].id.clone();
                self.attach_lsp_to_cell_editor(&editor, cell_id, cx);
            }
        }

        lsp.did_open(&virtual_path, initial_source);

        let rx = lsp.subscribe_diagnostics();
        let diag_vpath = virtual_path;
        let diag_vdoc = Arc::clone(&vdoc);
        self._diag_task = Some(cx.spawn_in(window, async move |this, cx| {
            while let Ok((event_path, diags)) = rx.recv().await {
                if !Self::paths_match(&event_path, &diag_vpath) {
                    continue;
                }
                let grouped = {
                    let guard = diag_vdoc.lock().unwrap_or_else(|e| e.into_inner());
                    guard.split_diagnostics_by_cell(&diags)
                };
                let updated = this.update(cx, |view, cx| {
                    for cell in &mut view.cells {
                        if cell.kind != CellKind::Code {
                            continue;
                        }
                        let cell_diags = grouped.get(&cell.id).map(Vec::as_slice).unwrap_or(&[]);
                        let mut errs = 0_usize;
                        let mut warns = 0_usize;
                        for d in cell_diags {
                            match d.severity {
                                Some(DiagnosticSeverity::ERROR) => errs = errs.saturating_add(1),
                                Some(DiagnosticSeverity::WARNING) => {
                                    warns = warns.saturating_add(1)
                                }
                                _ => {}
                            }
                        }
                        cell.error_count = errs;
                        cell.warn_count = warns;
                        let converted = convert_lsp_diagnostics(cell_diags);
                        cell.editor.update(cx, |state, cx| {
                            if let Some(set) = state.diagnostics_mut() {
                                set.clear();
                                set.extend(converted);
                            }
                            cx.notify();
                        });
                    }
                    cx.notify();
                });
                if updated.is_err() {
                    break;
                }
            }
        }));
    }

    fn build_cell_entry(
        cell: Cell,
        script_language: ScriptLanguage,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> CellEntry {
        let lang_name = match cell.kind {
            CellKind::Code => match script_language {
                ScriptLanguage::Python => "python",
                ScriptLanguage::Rust => "rust",
                _ => "python",
            },
            CellKind::Markdown => "markdown",
            CellKind::Raw => "text",
        };
        let is_code = cell.kind == CellKind::Code;
        let markdown_editing = cell.kind == CellKind::Markdown && cell.source.trim().is_empty();
        let source = cell.source;
        let editor = cx.new(|cx| {
            EditorState::new(window, cx)
                .language(lang_name)
                .line_number(is_code)
                .scroll_beyond_last_line(Some(0))
                .default_value(source)
        });
        let initial_height = compute_cell_editor_height(editor.read(cx));
        let cell_id = cell.id.clone();
        let cell_id_for_sub = cell_id.clone();
        let sub = cx.subscribe_in(&editor, window, move |this, state, event, window, cx| {
            if matches!(event, InputEvent::Change) {
                let mut needs_notify = false;
                if !this.dirty {
                    this.dirty = true;
                    cx.emit(NotebookViewEvent::DirtyChanged(true));
                    needs_notify = true;
                }
                let new_height = compute_cell_editor_height(state.read(cx));
                if let Some((cell_idx, entry)) = this
                    .cells
                    .iter_mut()
                    .enumerate()
                    .find(|(_, c)| c.id == cell_id_for_sub)
                    && (entry.last_editor_height - new_height).abs() > 0.5
                {
                    entry.last_editor_height = new_height;
                    this.cell_list_state
                        .remeasure_items((cell_idx + 1)..(cell_idx + 2));
                    needs_notify = true;
                }
                if is_code && this.lsp_manager.is_some() {
                    this._lsp_sync_task = Some(cx.spawn_in(window, async move |weak, cx| {
                        cx.background_executor().timer(NB_LSP_SYNC_DEBOUNCE).await;
                        let _ = weak.update(cx, |nb, cx| {
                            nb.sync_virtual_lsp_doc(cx);
                        });
                    }));
                }
                if needs_notify {
                    cx.notify();
                }
            }
        });
        CellEntry {
            id: cell_id,
            kind: cell.kind,
            execution_count: cell.execution_count,
            outputs: cell.outputs,
            editor,
            last_editor_height: initial_height,
            markdown_editing,
            running: false,
            queued: false,
            elapsed_ms: None,
            error_count: 0,
            warn_count: 0,
            metadata: cell.metadata,
            _sub: sub,
        }
    }

    /// Updates the list of discovered/active kernels known to the notebook picker.
    pub fn set_available_kernels(&mut self, kernels: Vec<KernelEntry>, cx: &mut Context<Self>) {
        let prev_id = self
            .selected_kernel_idx
            .and_then(|i| self.available_kernels.get(i))
            .map(|k| k.id.clone());
        self.available_kernels = kernels;
        self.selected_kernel_idx = prev_id
            .and_then(|id| self.available_kernels.iter().position(|k| k.id == id))
            .or_else(|| {
                pick_matching_kernel(
                    &self.available_kernels,
                    self.script_language.kernel_language(),
                )
            });
        cx.notify();
    }

    /// Snapshots the notebook cells into an [`okure_core::notebook::NotebookDoc`].
    pub fn to_notebook_doc(&self, cx: &gpui_kit::App) -> NotebookDoc {
        let mut doc = NotebookDoc::new_for_language(self.script_language);
        doc.metadata = self.metadata.clone();
        doc.cells = self
            .cells
            .iter()
            .map(|entry| Cell {
                id: entry.id.clone(),
                kind: entry.kind,
                source: entry.editor.read(cx).value().to_string(),
                execution_count: entry.execution_count,
                outputs: entry.outputs.clone(),
                metadata: entry.metadata.clone(),
            })
            .collect();
        doc
    }

    /// Saves the notebook to disk in `.ipynb` v4 or `# %%` / `// %%` percent-script format.
    pub fn save(&mut self, cx: &mut Context<Self>) {
        let Some(ref path) = self.file_path else {
            cx.emit(NotebookViewEvent::SaveAsRequested);
            return;
        };

        let doc = self.to_notebook_doc(cx);
        let serialized = if self.is_percent_script {
            Ok(doc.to_percent_script(self.script_language))
        } else {
            doc.to_ipynb_string().map_err(|e| e.to_string())
        };

        match serialized {
            Ok(body) => match fs::write(path, body) {
                Ok(()) => {
                    self.dirty = false;
                    self.status_message = Some("Saved".to_string());
                    cx.emit(NotebookViewEvent::DirtyChanged(false));
                    cx.emit(NotebookViewEvent::Saved(path.clone()));
                    cx.notify();
                }
                Err(err) => {
                    self.status_message = Some(format!("Save error: {err}"));
                    cx.notify();
                }
            },
            Err(err) => {
                self.status_message = Some(format!("Serialize error: {err}"));
                cx.notify();
            }
        }
    }

    /// Assigns `path` to this notebook (appending `.ipynb` when omitted), writes it to disk,
    /// and re-binds virtual LSP paths if the parent directory changed.
    pub fn save_to_path(&mut self, mut path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_percent_script && path.extension().is_none() {
            path.set_extension("ipynb");
        }
        let prev_parent = self
            .file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf);
        let next_parent = path.parent().map(Path::to_path_buf);
        let parent_changed = prev_parent != next_parent;
        self.file_path = Some(path);
        self.save(cx);
        if parent_changed && let Some(lsp) = self.lsp_manager.clone() {
            self.attach_lsp(lsp, self.workspace_root.clone(), window, cx);
        }
    }

    fn add_cell(&mut self, kind: CellKind, window: &mut Window, cx: &mut Context<Self>) {
        let insert_idx = (self.selected_cell + 1).min(self.cells.len());
        self.insert_cell_at(insert_idx, kind, window, cx);
    }

    fn add_cell_at_end(&mut self, kind: CellKind, window: &mut Window, cx: &mut Context<Self>) {
        let insert_idx = self.cells.len();
        self.insert_cell_at(insert_idx, kind, window, cx);
    }

    fn insert_cell_at(
        &mut self,
        insert_idx: usize,
        kind: CellKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let cell = match kind {
            CellKind::Code => Cell::code(""),
            CellKind::Markdown => Cell::markdown("## Section"),
            CellKind::Raw => Cell::raw(""),
        };
        let mut entry = Self::build_cell_entry(cell, self.script_language, window, cx);
        if kind == CellKind::Markdown {
            entry.markdown_editing = true;
        } else if kind == CellKind::Code {
            self.attach_lsp_to_cell_editor(&entry.editor, entry.id.clone(), cx);
        }
        let editor_focus = entry.editor.read(cx).focus_handle(cx);
        let idx = insert_idx.min(self.cells.len());
        self.cells.insert(idx, entry);
        self.cell_list_state.splice((idx + 1)..(idx + 1), 1);
        self.selected_cell = idx;
        self.cell_list_state.scroll_to_reveal_item(idx + 1);
        self.dirty = true;
        if kind == CellKind::Code {
            self.sync_virtual_lsp_doc(cx);
        }
        editor_focus.focus(window, cx);
        cx.emit(NotebookViewEvent::DirtyChanged(true));
        cx.notify();
    }

    fn clear_cell_outputs(&mut self, idx: usize, cx: &mut Context<Self>) {
        if let Some(cell) = self.cells.get_mut(idx) {
            if cell.outputs.is_empty() && cell.elapsed_ms.is_none() {
                return;
            }
            let cell_id = cell.id.clone();
            cell.outputs.clear();
            cell.elapsed_ms = None;
            self.plot_cache
                .borrow_mut()
                .retain(|(cid, _), _| cid != &cell_id);
            self.ansi_cache
                .borrow_mut()
                .retain(|(cid, _), _| cid != &cell_id);
            self.cell_list_state.remeasure_items((idx + 1)..(idx + 2));
            self.dirty = true;
            cx.emit(NotebookViewEvent::DirtyChanged(true));
            cx.notify();
        }
    }

    fn clear_all_outputs(&mut self, cx: &mut Context<Self>) {
        let mut changed = false;
        for cell in &mut self.cells {
            if !cell.outputs.is_empty()
                || cell.elapsed_ms.is_some()
                || cell.execution_count.is_some()
            {
                cell.outputs.clear();
                cell.elapsed_ms = None;
                cell.execution_count = None;
                changed = true;
            }
        }
        if changed {
            self.plot_cache.borrow_mut().clear();
            self.ansi_cache.borrow_mut().clear();
            self.cell_list_state.remeasure();
            self.dirty = true;
            cx.emit(NotebookViewEvent::DirtyChanged(true));
            cx.notify();
        }
    }

    fn delete_cell(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.cells.len() <= 1 || idx >= self.cells.len() {
            return;
        }
        let removed_id = self.cells[idx].id.clone();
        let removed_code = self.cells[idx].kind == CellKind::Code;
        self.cells.remove(idx);
        self.cell_list_state.splice((idx + 1)..(idx + 2), 0);
        self.plot_cache
            .borrow_mut()
            .retain(|(cid, _), _| cid != &removed_id);
        self.ansi_cache
            .borrow_mut()
            .retain(|(cid, _), _| cid != &removed_id);
        self.markdown_cache.borrow_mut().remove(&removed_id);
        if self.selected_cell >= self.cells.len() {
            self.selected_cell = self.cells.len() - 1;
        }
        if self.hovered_cell == Some(idx) {
            self.hovered_cell = None;
        }
        if removed_code {
            self.sync_virtual_lsp_doc(cx);
        }
        self.dirty = true;
        cx.emit(NotebookViewEvent::DirtyChanged(true));
        cx.notify();
    }

    fn move_cell(&mut self, idx: usize, delta: isize, cx: &mut Context<Self>) {
        let target = idx as isize + delta;
        if target < 0 || (target as usize) >= self.cells.len() || idx >= self.cells.len() {
            return;
        }
        let target = target as usize;
        self.cells.swap(idx, target);
        let lo = idx.min(target) + 1;
        let hi = idx.max(target) + 2;
        self.cell_list_state.remeasure_items(lo..hi);
        self.selected_cell = target;
        self.cell_list_state.scroll_to_reveal_item(target + 1);
        self.sync_virtual_lsp_doc(cx);
        self.dirty = true;
        cx.emit(NotebookViewEvent::DirtyChanged(true));
        cx.notify();
    }

    fn enqueue_cell(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.cells.len() {
            return;
        }
        if self.cells[idx].kind != CellKind::Code {
            if self.cells[idx].kind == CellKind::Markdown {
                let next_editing = !self.cells[idx].markdown_editing;
                self.cells[idx].markdown_editing = next_editing;
                if next_editing {
                    let fh = self.cells[idx].editor.read(cx).focus_handle(cx);
                    fh.focus(window, cx);
                } else {
                    self.focus_handle.focus(window, cx);
                }
            }
            cx.notify();
            return;
        }
        if !self.exec_queue.contains(&idx) && self.active_cell_idx != Some(idx) {
            self.cells[idx].queued = true;
            self.exec_queue.push_back(idx);
        }
        self.pump_execution_queue(window, cx);
    }

    fn focused_editor_cell_idx(&self, window: &Window, cx: &App) -> Option<usize> {
        self.cells
            .iter()
            .position(|c| c.editor.read(cx).focus_handle(cx).is_focused(window))
    }

    fn enter_markdown_edit(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(cell) = self.cells.get_mut(idx)
            && cell.kind == CellKind::Markdown
        {
            self.selected_cell = idx;
            cell.markdown_editing = true;
            let fh = cell.editor.read(cx).focus_handle(cx);
            fh.focus(window, cx);
            cx.notify();
        }
    }

    fn enter_edit_mode(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(cell) = self.cells.get_mut(idx) else {
            return;
        };
        self.selected_cell = idx;
        self.pending_chord = None;
        if cell.kind == CellKind::Markdown {
            cell.markdown_editing = true;
        }
        let fh = cell.editor.read(cx).focus_handle(cx);
        fh.focus(window, cx);
        cx.notify();
    }

    fn enter_command_mode(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.pending_chord = None;
        self.focus_handle.focus(window, cx);
        cx.notify();
    }

    fn run_cell_in_place(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.cells.len() {
            return;
        }
        match self.cells[idx].kind {
            CellKind::Code => {
                if !self.exec_queue.contains(&idx) && self.active_cell_idx != Some(idx) {
                    self.cells[idx].queued = true;
                    self.exec_queue.push_back(idx);
                }
                self.pump_execution_queue(window, cx);
            }
            CellKind::Markdown => {
                self.cells[idx].markdown_editing = false;
                self.focus_handle.focus(window, cx);
            }
            CellKind::Raw => {}
        }
        cx.notify();
    }

    fn run_cell_and_insert_below(
        &mut self,
        idx: usize,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if idx >= self.cells.len() {
            return;
        }
        match self.cells[idx].kind {
            CellKind::Code => {
                if !self.exec_queue.contains(&idx) && self.active_cell_idx != Some(idx) {
                    self.cells[idx].queued = true;
                    self.exec_queue.push_back(idx);
                }
                self.pump_execution_queue(window, cx);
            }
            CellKind::Markdown => {
                self.cells[idx].markdown_editing = false;
            }
            CellKind::Raw => {}
        }
        self.insert_cell_at(idx + 1, CellKind::Code, window, cx);
    }

    fn set_cell_kind(
        &mut self,
        idx: usize,
        kind: CellKind,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if idx >= self.cells.len() || self.cells[idx].kind == kind {
            return;
        }
        let id = self.cells[idx].id.clone();
        let source = self.cells[idx].editor.read(cx).value().to_string();
        let metadata = self.cells[idx].metadata.clone();
        let mut cell = Cell {
            id,
            kind,
            source,
            execution_count: None,
            outputs: Vec::new(),
            metadata,
        };
        if kind == CellKind::Markdown {
            cell.execution_count = None;
        }
        let mut entry = Self::build_cell_entry(cell, self.script_language, window, cx);
        entry.markdown_editing = false;
        if kind == CellKind::Code {
            self.attach_lsp_to_cell_editor(&entry.editor, entry.id.clone(), cx);
        }
        self.cells[idx] = entry;
        self.sync_virtual_lsp_doc(cx);
        self.dirty = true;
        self.status_message = Some(match kind {
            CellKind::Markdown => "Converted to Markdown".to_string(),
            CellKind::Code => "Converted to Code".to_string(),
            CellKind::Raw => "Converted to Raw".to_string(),
        });
        self.focus_handle.focus(window, cx);
        cx.emit(NotebookViewEvent::DirtyChanged(true));
        cx.notify();
    }

    fn copy_selected_cell(&mut self, cx: &mut Context<Self>) {
        if let Some(cell) = self.cells.get(self.selected_cell) {
            self.copied_cell = Some((cell.kind, cell.editor.read(cx).value().to_string()));
            self.status_message = Some("Copied cell".to_string());
            cx.notify();
        }
    }

    fn cut_selected_cell(&mut self, cx: &mut Context<Self>) {
        if let Some(cell) = self.cells.get(self.selected_cell) {
            self.copied_cell = Some((cell.kind, cell.editor.read(cx).value().to_string()));
            if self.cells.len() > 1 {
                self.delete_cell(self.selected_cell, cx);
            }
            self.status_message = Some("Cut cell".to_string());
            cx.notify();
        }
    }

    fn paste_cell_below(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some((kind, source)) = self.copied_cell.clone() else {
            return;
        };
        let insert_idx = (self.selected_cell + 1).min(self.cells.len());
        let cell = match kind {
            CellKind::Code => Cell::code(source),
            CellKind::Markdown => Cell::markdown(source),
            CellKind::Raw => Cell::raw(source),
        };
        let mut entry = Self::build_cell_entry(cell, self.script_language, window, cx);
        entry.markdown_editing = false;
        if kind == CellKind::Code {
            self.attach_lsp_to_cell_editor(&entry.editor, entry.id.clone(), cx);
        }
        self.cells.insert(insert_idx, entry);
        self.cell_list_state
            .splice((insert_idx + 1)..(insert_idx + 1), 1);
        self.selected_cell = insert_idx;
        self.cell_list_state.scroll_to_reveal_item(insert_idx + 1);
        if kind == CellKind::Code {
            self.sync_virtual_lsp_doc(cx);
        }
        self.dirty = true;
        self.status_message = Some("Pasted cell".to_string());
        self.focus_handle.focus(window, cx);
        cx.emit(NotebookViewEvent::DirtyChanged(true));
        cx.notify();
    }

    fn run_cell_and_advance(&mut self, idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        if idx >= self.cells.len() {
            return;
        }
        match self.cells[idx].kind {
            CellKind::Code => {
                if !self.exec_queue.contains(&idx) && self.active_cell_idx != Some(idx) {
                    self.cells[idx].queued = true;
                    self.exec_queue.push_back(idx);
                }
                self.pump_execution_queue(window, cx);
            }
            CellKind::Markdown => {
                self.cells[idx].markdown_editing = false;
            }
            CellKind::Raw => {}
        }

        if idx + 1 < self.cells.len() {
            self.selected_cell = idx + 1;
        } else {
            let entry = Self::build_cell_entry(Cell::code(""), self.script_language, window, cx);
            self.attach_lsp_to_cell_editor(&entry.editor, entry.id.clone(), cx);
            let old_len = self.cells.len();
            self.cells.push(entry);
            self.cell_list_state.splice((old_len + 1)..(old_len + 1), 1);
            self.selected_cell = self.cells.len() - 1;
            self.sync_virtual_lsp_doc(cx);
            self.dirty = true;
            cx.emit(NotebookViewEvent::DirtyChanged(true));
        }
        self.cell_list_state
            .scroll_to_reveal_item(self.selected_cell + 1);

        if let Some(next_cell) = self.cells.get(self.selected_cell) {
            if next_cell.kind == CellKind::Code || next_cell.markdown_editing {
                let fh = next_cell.editor.read(cx).focus_handle(cx);
                fh.focus(window, cx);
            } else {
                self.focus_handle.focus(window, cx);
            }
        }
        cx.notify();
    }

    fn handle_capture_key_down(
        &mut self,
        event: &KeyDownEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let mods = &event.keystroke.modifiers;
        let focused_idx = self.focused_editor_cell_idx(window, cx);
        let active_idx = focused_idx.unwrap_or(self.selected_cell);

        // Shortcuts available in both Edit and Command modes.
        if key == "enter" && mods.shift && !mods.control && !mods.platform && !mods.alt {
            self.pending_chord = None;
            cx.stop_propagation();
            self.run_cell_and_advance(active_idx, window, cx);
            return;
        }
        if key == "enter" && (mods.control || mods.platform) && !mods.shift && !mods.alt {
            self.pending_chord = None;
            cx.stop_propagation();
            self.run_cell_in_place(active_idx, window, cx);
            return;
        }
        if key == "enter" && mods.alt && !mods.control && !mods.platform && !mods.shift {
            self.pending_chord = None;
            cx.stop_propagation();
            self.run_cell_and_insert_below(active_idx, window, cx);
            return;
        }
        if key == "up" && mods.alt && !mods.control && !mods.platform && !mods.shift {
            self.pending_chord = None;
            cx.stop_propagation();
            self.move_cell(active_idx, -1, cx);
            return;
        }
        if key == "down" && mods.alt && !mods.control && !mods.platform && !mods.shift {
            self.pending_chord = None;
            cx.stop_propagation();
            self.move_cell(active_idx, 1, cx);
            return;
        }

        // Command-mode-only Jupyter / VS Code notebook shortcuts.
        if focused_idx.is_some() || mods.control || mods.platform || mods.alt {
            return;
        }

        let now = Instant::now();
        match key {
            "enter" if !mods.shift => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.enter_edit_mode(self.selected_cell, window, cx);
            }
            "up" | "k" => {
                self.pending_chord = None;
                self.selected_cell = self.selected_cell.saturating_sub(1);
                cx.stop_propagation();
                cx.notify();
            }
            "down" | "j" => {
                self.pending_chord = None;
                self.selected_cell =
                    (self.selected_cell + 1).min(self.cells.len().saturating_sub(1));
                cx.stop_propagation();
                cx.notify();
            }
            "a" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.insert_cell_at(self.selected_cell, CellKind::Code, window, cx);
                self.focus_handle.focus(window, cx);
            }
            "b" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.insert_cell_at(self.selected_cell + 1, CellKind::Code, window, cx);
                self.focus_handle.focus(window, cx);
            }
            "m" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.set_cell_kind(self.selected_cell, CellKind::Markdown, window, cx);
            }
            "y" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.set_cell_kind(self.selected_cell, CellKind::Code, window, cx);
            }
            "d" => {
                cx.stop_propagation();
                if check_double_tap_chord(&mut self.pending_chord, 'd', now) {
                    self.delete_cell(self.selected_cell, cx);
                } else {
                    self.status_message = Some("Press D again to delete cell".to_string());
                    cx.notify();
                }
            }
            "c" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.copy_selected_cell(cx);
            }
            "x" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.cut_selected_cell(cx);
            }
            "v" => {
                self.pending_chord = None;
                cx.stop_propagation();
                self.paste_cell_below(window, cx);
            }
            "i" => {
                cx.stop_propagation();
                if check_double_tap_chord(&mut self.pending_chord, 'i', now) {
                    self.interrupt_kernel(cx);
                } else {
                    self.status_message = Some("Press I again to interrupt kernel".to_string());
                    cx.notify();
                }
            }
            "0" => {
                cx.stop_propagation();
                if check_double_tap_chord(&mut self.pending_chord, '0', now) {
                    self.restart_kernel(cx);
                } else {
                    self.status_message = Some("Press 0 again to restart kernel".to_string());
                    cx.notify();
                }
            }
            _ => {
                if self.pending_chord.take().is_some() {
                    cx.notify();
                }
            }
        }
    }

    fn run_all_cells(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        for (idx, cell) in self.cells.iter_mut().enumerate() {
            if cell.kind == CellKind::Code
                && !self.exec_queue.contains(&idx)
                && self.active_cell_idx != Some(idx)
            {
                cell.queued = true;
                self.exec_queue.push_back(idx);
            }
        }
        self.pump_execution_queue(window, cx);
    }

    fn pump_execution_queue(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.is_executing {
            return;
        }
        let Some(cell_idx) = self.exec_queue.pop_front() else {
            return;
        };
        if cell_idx >= self.cells.len() {
            self.pump_execution_queue(window, cx);
            return;
        }

        let Some(kernel_idx) = self.selected_kernel_idx else {
            self.cells[cell_idx].queued = false;
            self.status_message =
                Some("No kernel available. Discover or connect a kernel first.".to_string());
            for c in &mut self.cells {
                c.queued = false;
            }
            self.exec_queue.clear();
            cx.notify();
            return;
        };

        let Some(kernel) = self.available_kernels.get(kernel_idx).cloned() else {
            return;
        };

        let cell_id = self.cells[cell_idx].id.clone();
        let code = self.cells[cell_idx].editor.read(cx).value().to_string();
        self.cells[cell_idx].queued = false;
        self.cells[cell_idx].running = true;
        self.cells[cell_idx].outputs.clear();
        self.cells[cell_idx].elapsed_ms = None;
        self.plot_cache
            .borrow_mut()
            .retain(|(cid, _), _| cid != &cell_id);
        self.ansi_cache
            .borrow_mut()
            .retain(|(cid, _), _| cid != &cell_id);
        self.cell_list_state
            .remeasure_items((cell_idx + 1)..(cell_idx + 2));
        self.is_executing = true;
        self.active_cell_idx = Some(cell_idx);
        self.active_run_started = Some(Instant::now());
        self.status_message = Some(format!("Executing on {}...", kernel.display_name));

        let workdir = self
            .file_path
            .as_ref()
            .and_then(|p| p.parent())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let rx_res = spawn_tokio_channel(move |tx| async move {
            let session: Arc<dyn KernelSession> = if let Some(s) = kernel.session {
                s
            } else if let Some(spec) = kernel.spec {
                match LocalZmqKernelSession::start_in_dir(spec, Some(workdir)).await {
                    Ok(started) => {
                        let arc: Arc<dyn KernelSession> = Arc::new(started);
                        let _ = tx
                            .send(ExecutionStreamMsg::SessionStarted(arc.clone()))
                            .await;
                        arc
                    }
                    Err(err) => {
                        let _ = tx
                            .send(ExecutionStreamMsg::Finished(Err(err.to_string())))
                            .await;
                        return;
                    }
                }
            } else {
                let _ = tx
                    .send(ExecutionStreamMsg::Finished(Err(
                        "Selected kernel has no active session or kernelspec".to_string(),
                    )))
                    .await;
                return;
            };

            let (ev_tx, mut ev_rx) = tokio::sync::mpsc::unbounded_channel();
            let req = ExecuteRequest::interactive(cell_id, code);
            let exec_fut = session.execute_cell(req, ev_tx);
            tokio::pin!(exec_fut);

            let mut exec_result: Option<okure_core::OkureResult<()>> = None;
            loop {
                tokio::select! {
                    maybe_ev = ev_rx.recv() => {
                        match maybe_ev {
                            Some(ev) => {
                                let _ = tx.send(ExecutionStreamMsg::Kernel(ev)).await;
                            }
                            None if exec_result.is_some() => break,
                            None => {}
                        }
                    }
                    res = &mut exec_fut, if exec_result.is_none() => {
                        exec_result = Some(res);
                        while let Ok(ev) = ev_rx.try_recv() {
                            let _ = tx.send(ExecutionStreamMsg::Kernel(ev)).await;
                        }
                        if ev_rx.is_empty() {
                            break;
                        }
                    }
                }
            }

            if let Ok(vars) = session.inspect_variables().await {
                let _ = tx.send(ExecutionStreamMsg::Variables(vars)).await;
            }

            let final_res = match exec_result {
                Some(Ok(())) => Ok(()),
                Some(Err(err)) => Err(err.to_string()),
                None => Ok(()),
            };
            let _ = tx.send(ExecutionStreamMsg::Finished(final_res)).await;
        });

        match rx_res {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    while let Ok(msg) = rx.recv().await {
                        let mut finished = false;
                        let _ = entity.update_in(cx, |view, window, cx| match msg {
                            ExecutionStreamMsg::SessionStarted(session) => {
                                if let Some(entry) = view.available_kernels.get_mut(kernel_idx) {
                                    entry.session = Some(session);
                                    entry.status = KernelStatus::Idle;
                                    cx.emit(NotebookViewEvent::ActiveKernelChanged(Some(
                                        entry.display_name.clone(),
                                    )));
                                }
                            }
                            ExecutionStreamMsg::Kernel(ev) => {
                                view.apply_kernel_event(cell_idx, ev, cx);
                            }
                            ExecutionStreamMsg::Variables(vars) => {
                                cx.emit(NotebookViewEvent::VariablesUpdated(vars));
                            }
                            ExecutionStreamMsg::Finished(res) => {
                                finished = true;
                                if let Some(cell) = view.cells.get_mut(cell_idx) {
                                    cell.running = false;
                                    if cell.elapsed_ms.is_none()
                                        && let Some(started) = view.active_run_started
                                    {
                                        cell.elapsed_ms =
                                            Some(started.elapsed().as_millis() as u64);
                                    }
                                    if let Err(err) = res {
                                        cell.outputs.push(CellOutput::Error {
                                            ename: "KernelExecutionError".to_string(),
                                            evalue: err.clone(),
                                            traceback: Vec::new(),
                                        });
                                        view.status_message = Some(err);
                                    } else {
                                        view.status_message = Some("Ready".to_string());
                                    }
                                }
                                view.is_executing = false;
                                view.active_cell_idx = None;
                                view.active_run_started = None;
                                view.pump_execution_queue(window, cx);
                                cx.notify();
                            }
                        });
                        if finished {
                            break;
                        }
                    }
                })
                .detach();
            }
            Err(err) => {
                self.cells[cell_idx].running = false;
                self.is_executing = false;
                self.active_cell_idx = None;
                self.status_message = Some(err.to_string());
            }
        }
        cx.notify();
    }

    fn apply_kernel_event(&mut self, cell_idx: usize, event: KernelEvent, cx: &mut Context<Self>) {
        let Some(cell) = self.cells.get_mut(cell_idx) else {
            return;
        };
        match event {
            KernelEvent::Started { .. } => {
                cell.running = true;
            }
            KernelEvent::Stdout(text) => {
                append_stream_output(&mut cell.outputs, "stdout", &text);
            }
            KernelEvent::Stderr(text) => {
                append_stream_output(&mut cell.outputs, "stderr", &text);
            }
            KernelEvent::DisplayData { mime, data } => {
                let mut map = serde_json::Map::new();
                map.insert(mime, Value::String(data));
                cell.outputs.push(CellOutput::DisplayData {
                    data: map,
                    metadata: serde_json::Map::new(),
                });
            }
            KernelEvent::TablePreview(preview) => {
                let html = format_table_preview_as_html(&preview);
                let mut map = serde_json::Map::new();
                map.insert("text/html".to_string(), Value::String(html));
                cell.outputs.push(CellOutput::DisplayData {
                    data: map,
                    metadata: serde_json::Map::new(),
                });
            }
            KernelEvent::Error {
                ename,
                evalue,
                traceback,
            } => {
                cell.outputs.push(CellOutput::Error {
                    ename,
                    evalue,
                    traceback,
                });
            }
            KernelEvent::ExecutionCount(cnt) => {
                cell.execution_count = Some(cnt);
            }
            KernelEvent::Status(status) => {
                if let Some(idx) = self.selected_kernel_idx
                    && let Some(k) = self.available_kernels.get_mut(idx)
                {
                    k.status = status;
                }
            }
            KernelEvent::Completed { elapsed_ms } => {
                cell.elapsed_ms = Some(elapsed_ms);
                cell.running = false;
            }
        }
        cx.notify();
    }

    fn interrupt_kernel(&mut self, cx: &mut Context<Self>) {
        self.exec_queue.clear();
        for cell in &mut self.cells {
            cell.queued = false;
        }
        let Some(session) = self
            .selected_kernel_idx
            .and_then(|i| self.available_kernels.get(i))
            .and_then(|k| k.session.clone())
        else {
            self.status_message = Some("No running kernel to interrupt".to_string());
            cx.notify();
            return;
        };

        self.status_message = Some("Sending interrupt...".to_string());
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = session.interrupt().await.map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        }) {
            cx.spawn(async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        view.status_message = Some(match res {
                            Ok(()) => "Kernel interrupted".to_string(),
                            Err(err) => format!("Interrupt failed: {err}"),
                        });
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn restart_kernel(&mut self, cx: &mut Context<Self>) {
        self.exec_queue.clear();
        let Some(session) = self
            .selected_kernel_idx
            .and_then(|i| self.available_kernels.get(i))
            .and_then(|k| k.session.clone())
        else {
            self.status_message = Some("No active kernel to restart".to_string());
            cx.notify();
            return;
        };

        self.status_message = Some("Restarting kernel...".to_string());
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = session.restart().await.map_err(|e| e.to_string());
            let _ = tx.send(res).await;
        }) {
            cx.spawn(async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        view.is_executing = false;
                        view.active_cell_idx = None;
                        for c in &mut view.cells {
                            c.running = false;
                            c.queued = false;
                        }
                        view.status_message = Some(match res {
                            Ok(()) => "Kernel restarted".to_string(),
                            Err(err) => format!("Restart failed: {err}"),
                        });
                        cx.emit(NotebookViewEvent::VariablesUpdated(Vec::new()));
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn cycle_kernel(&mut self, cx: &mut Context<Self>) {
        if self.available_kernels.is_empty() {
            return;
        }
        let next = match self.selected_kernel_idx {
            Some(i) => (i + 1) % self.available_kernels.len(),
            None => 0,
        };
        self.selected_kernel_idx = Some(next);
        let name = self.available_kernels[next].display_name.clone();
        cx.emit(NotebookViewEvent::ActiveKernelChanged(Some(name)));
        cx.notify();
    }

    fn run_overnight_kaggle(&mut self, cx: &mut Context<Self>) {
        let doc = self.to_notebook_doc(cx);
        let title = self
            .file_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "okure-overnight-run".to_string());
        cx.emit(NotebookViewEvent::RunOvernightKaggleRequested {
            title,
            notebook: Box::new(doc),
        });
    }
}

impl Render for NotebookView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let palette = OkurePalette::from_theme(&theme);
        let is_edit_mode = self.focused_editor_cell_idx(window, cx).is_some();

        let kernel_active = self
            .selected_kernel_idx
            .and_then(|i| self.available_kernels.get(i))
            .is_some_and(|k| k.session.is_some());

        let kernel_label: SharedString = self
            .selected_kernel_idx
            .and_then(|i| self.available_kernels.get(i))
            .map(|k| k.display_name.clone())
            .unwrap_or_else(|| "Select kernel".to_string())
            .into();

        let has_any_outputs = self
            .cells
            .iter()
            .any(|c| !c.outputs.is_empty() || c.execution_count.is_some());

        let doc_title: SharedString = self
            .file_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Untitled Research Note".to_string())
            .into();
        let doc_meta: SharedString = format!(
            "{} · {} {} · {}",
            self.script_language.kernel_language().label(),
            self.cells.len(),
            if self.cells.len() == 1 {
                "cell"
            } else {
                "cells"
            },
            kernel_label
        )
        .into();

        let entity = cx.entity();
        let theme_for_list = theme.clone();
        let palette_for_list = palette;
        let doc_title_for_list = doc_title.clone();
        let doc_meta_for_list = doc_meta.clone();

        let viewport_w = {
            let w = f32::from(self.cell_list_state.viewport_bounds().size.width);
            if w > 100.0 { w } else { 1040.0 }
        };
        let viewport_h = {
            let h = f32::from(self.cell_list_state.viewport_bounds().size.height);
            if h > 100.0 { h } else { 720.0 }
        };

        v_flex()
            .id("notebook-view-root")
            .relative()
            .track_focus(&self.focus_handle)
            .capture_key_down(cx.listener(Self::handle_capture_key_down))
            .on_action(cx.listener(|this, _: &Escape, window, cx| {
                if this.expanded_plot.take().is_some() {
                    cx.notify();
                } else if this.focused_editor_cell_idx(window, cx).is_some() {
                    this.enter_command_mode(window, cx);
                }
            }))
            .size_full()
            .bg(theme.background)
            .child(
                // Whisper-quiet editorial notebook toolbar
                h_flex()
                    .w_full()
                    .h(rems(2.25))
                    .px_3()
                    .gap(px(2.))
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border.opacity(0.45))
                    .bg(theme.background)
                    .child(
                        h_flex()
                            .gap(px(2.))
                            .items_center()
                            .child(
                                Button::new("nb-add-code")
                                    .small()
                                    .ghost()
                                    .icon(IconName::Plus)
                                    .label("Code")
                                    .tooltip("Insert Code Cell Below (B)")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.add_cell(CellKind::Code, window, cx);
                                    })),
                            )
                            .child(
                                Button::new("nb-add-md")
                                    .small()
                                    .ghost()
                                    .icon(IconName::Plus)
                                    .label("Markdown")
                                    .tooltip("Insert Markdown Cell Below")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.add_cell(CellKind::Markdown, window, cx);
                                    })),
                            )
                            .child(
                                div()
                                    .w(px(1.))
                                    .h(px(12.))
                                    .mx_1()
                                    .bg(theme.border.opacity(0.75)),
                            )
                            .child(
                                h_flex()
                                    .id("nb-run-all")
                                    .h(rems(1.5))
                                    .px(px(6.))
                                    .gap(px(5.))
                                    .items_center()
                                    .rounded(px(4.))
                                    .cursor_pointer()
                                    .hover(|s| s.bg(theme.accent))
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.run_all_cells(window, cx);
                                    }))
                                    .child(
                                        Icon::new(IconName::Play)
                                            .size(rems(0.8))
                                            .text_color(palette.badge_ok_fg),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.foreground)
                                            .child("Run All"),
                                    ),
                            )
                            .when(self.is_executing, |row| {
                                row.child(
                                    Button::new("nb-interrupt")
                                        .small()
                                        .ghost()
                                        .icon(IconName::Square)
                                        .tooltip("Interrupt Kernel (I, I)")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.interrupt_kernel(cx);
                                        })),
                                )
                            })
                            .child(
                                Button::new("nb-restart")
                                    .small()
                                    .ghost()
                                    .icon(IconName::RotateCw)
                                    .tooltip("Restart Kernel (0, 0)")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.restart_kernel(cx);
                                    })),
                            )
                            .when(has_any_outputs, |row| {
                                row.child(
                                    Button::new("nb-clear-all-outputs")
                                        .small()
                                        .ghost()
                                        .label("Clear All Outputs")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.clear_all_outputs(cx);
                                        })),
                                )
                            }),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(
                                div()
                                    .px(px(5.))
                                    .py(px(1.))
                                    .rounded(px(3.))
                                    .bg(if is_edit_mode {
                                        palette.ochre_soft_bg
                                    } else {
                                        theme.secondary
                                    })
                                    .font_family(theme.mono_font_family.clone())
                                    .text_size(px(10.))
                                    .text_color(if is_edit_mode {
                                        palette.ochre_accent
                                    } else {
                                        theme.muted_foreground
                                    })
                                    .child(if is_edit_mode { "EDIT" } else { "CMD" }),
                            )
                            .when_some(self.status_message.clone(), |row, msg| {
                                row.child(
                                    div()
                                        .max_w(px(180.))
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .truncate()
                                        .child(msg),
                                )
                                .child(div().w(px(1.)).h(px(12.)).bg(theme.border.opacity(0.75)))
                            })
                            .child(
                                div()
                                    .w(px(6.))
                                    .h(px(6.))
                                    .rounded(px(3.))
                                    .bg(if kernel_active {
                                        palette.badge_ok_fg
                                    } else {
                                        theme.muted_foreground
                                    }),
                            )
                            .child(
                                Button::new("nb-kernel-picker")
                                    .small()
                                    .ghost()
                                    .label(kernel_label)
                                    .tooltip("Switch Kernel")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.cycle_kernel(cx);
                                    })),
                            )
                            .child(
                                Button::new("nb-kaggle-overnight")
                                    .small()
                                    .ghost()
                                    .icon(IconName::Globe)
                                    .tooltip("Run Overnight on Kaggle")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.run_overnight_kaggle(cx);
                                    })),
                            )
                            .when(self.dirty || self.file_path.is_none(), |row| {
                                row.child(
                                    Button::new("nb-save")
                                        .small()
                                        .ghost()
                                        .label("Save")
                                        .tooltip("Save Notebook (Ctrl+S)")
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.save(cx);
                                        })),
                                )
                            }),
                    ),
            )
            .child(
                // Virtualized smooth-scrollable cell stack
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .relative()
                    .overflow_hidden()
                    .child(SmoothScrollCapture::new(
                        list(self.cell_list_state.clone(), move |item_ix, _window, cx| {
                            entity.update(cx, |this, cx| {
                                if item_ix == 0 {
                                    // Editorial document title & metadata rule
                                    h_flex()
                                        .w_full()
                                        .justify_center()
                                        .child(
                                            div()
                                                .w_full()
                                                .max_w(px(880.))
                                                .px_6()
                                                .pt_5()
                                                .pb(px(14.))
                                                .child(
                                                    v_flex()
                                                        .w_full()
                                                        .pl(px(48.))
                                                        .pb_3()
                                                        .gap(px(4.))
                                                        .border_b_1()
                                                        .border_color(
                                                            theme_for_list.border.opacity(0.45),
                                                        )
                                                        .child(
                                                            div()
                                                                .text_lg()
                                                                .font_weight(FontWeight::SEMIBOLD)
                                                                .text_color(
                                                                    theme_for_list.foreground,
                                                                )
                                                                .child(doc_title_for_list.clone()),
                                                        )
                                                        .child(
                                                            div()
                                                                .text_xs()
                                                                .text_color(
                                                                    theme_for_list.muted_foreground,
                                                                )
                                                                .child(doc_meta_for_list.clone()),
                                                        ),
                                                ),
                                        )
                                        .into_any_element()
                                } else if item_ix <= this.cells.len() {
                                    let cell_idx = item_ix - 1;
                                    this.render_cell_card(
                                        cell_idx,
                                        viewport_w,
                                        &theme_for_list,
                                        &palette_for_list,
                                        cx,
                                    )
                                    .into_any_element()
                                } else {
                                    // Quiet bottom cell-insert strip
                                    h_flex()
                                        .w_full()
                                        .justify_center()
                                        .child(
                                            div().w_full().max_w(px(880.)).px_6().child(
                                                h_flex()
                                                    .w_full()
                                                    .flex_none()
                                                    .pl(px(48.))
                                                    .pt_1()
                                                    .pb_8()
                                                    .gap_2()
                                                    .items_center()
                                                    .child(
                                                        Button::new("nb-bottom-add-code")
                                                            .small()
                                                            .ghost()
                                                            .icon(IconName::Plus)
                                                            .label("Code")
                                                            .on_click(cx.listener(
                                                                |this, _, window, cx| {
                                                                    this.add_cell_at_end(
                                                                        CellKind::Code,
                                                                        window,
                                                                        cx,
                                                                    );
                                                                },
                                                            )),
                                                    )
                                                    .child(
                                                        Button::new("nb-bottom-add-md")
                                                            .small()
                                                            .ghost()
                                                            .icon(IconName::Plus)
                                                            .label("Markdown")
                                                            .on_click(cx.listener(
                                                                |this, _, window, cx| {
                                                                    this.add_cell_at_end(
                                                                        CellKind::Markdown,
                                                                        window,
                                                                        cx,
                                                                    );
                                                                },
                                                            )),
                                                    ),
                                            ),
                                        )
                                        .into_any_element()
                                }
                            })
                        })
                        .size_full(),
                        cx.listener(|this, event: &ScrollEvent, window, cx| {
                            this.handle_notebook_smooth_scroll(event, window, cx);
                        }),
                    ))
                    .vertical_scrollbar(&self.cell_list_state),
            )
            .when_some(self.expanded_plot.clone(), |root, plot| {
                let max_lb_w = (viewport_w * 0.92).max(480.0);
                let max_lb_h = (viewport_h * 0.84).max(320.0);
                let (lb_w, lb_h) = fit_plot_dimensions(
                    plot.natural_width,
                    plot.natural_height,
                    max_lb_w,
                    max_lb_h,
                );
                let res_label = format!(
                    "{:.0} × {:.0} px · Click outside or press Esc to close",
                    plot.natural_width, plot.natural_height
                );
                root.child(
                    div()
                        .id("nb-plot-lightbox")
                        .absolute()
                        .inset_0()
                        .bg(gpui_kit::hsla(0.0, 0.0, 0.0, 0.76))
                        .flex()
                        .items_center()
                        .justify_center()
                        .p_6()
                        .on_mouse_down(
                            gpui_kit::MouseButton::Left,
                            cx.listener(|this, _, _, cx| {
                                this.expanded_plot = None;
                                cx.notify();
                            }),
                        )
                        .child(
                            v_flex()
                                .max_w_full()
                                .max_h_full()
                                .p_3()
                                .gap_2()
                                .rounded(px(8.))
                                .bg(palette.surface_card)
                                .border_1()
                                .border_color(theme.border)
                                .on_mouse_down(gpui_kit::MouseButton::Left, |_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .child(
                                    h_flex()
                                        .w_full()
                                        .justify_between()
                                        .items_center()
                                        .gap_4()
                                        .child(
                                            div()
                                                .font_family(theme.mono_font_family.clone())
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child(res_label),
                                        )
                                        .child(
                                            Button::new("nb-plot-lightbox-close")
                                                .small()
                                                .ghost()
                                                .icon(IconName::Close)
                                                .tooltip("Close (Esc)")
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.expanded_plot = None;
                                                    cx.notify();
                                                })),
                                        ),
                                )
                                .child(
                                    div().max_w_full().overflow_x_scrollbar().child(
                                        img(plot.image)
                                            .w(px(lb_w))
                                            .h(px(lb_h))
                                            .flex_none()
                                            .object_fit(ObjectFit::Contain),
                                    ),
                                ),
                        ),
                )
            })
    }
}

impl NotebookView {
    fn handle_notebook_smooth_scroll(
        &mut self,
        event: &ScrollEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if cx.reduce_motion() {
            self.smooth_scroll.cancel();
            return;
        }
        let Some((_, dy)) = discrete_wheel_pixel_delta(event, window.line_height()) else {
            self.smooth_scroll.cancel();
            return;
        };
        if dy.abs() <= f64::EPSILON {
            return;
        }

        self.smooth_scroll.push_delta(0.0, dy, Instant::now());
        self.tick_notebook_smooth_scroll(window, cx);
        cx.stop_propagation();
    }

    fn schedule_notebook_smooth_scroll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.smooth_scroll.mark_scheduled() {
            return;
        }
        let weak = cx.weak_entity();
        window.on_next_frame(move |window, cx| {
            let _ = weak.update(cx, |this, cx| {
                this.smooth_scroll.clear_scheduled();
                this.tick_notebook_smooth_scroll(window, cx);
            });
        });
    }

    fn tick_notebook_smooth_scroll(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let (_, step_y) = self.smooth_scroll.step(Instant::now());
        if step_y == 0.0 {
            return;
        }

        let before_y = self.cell_list_state.scroll_px_offset_for_scrollbar().y;
        self.cell_list_state.scroll_by(px(-step_y as f32));
        let after_y = self.cell_list_state.scroll_px_offset_for_scrollbar().y;

        if (after_y - before_y).abs() < px(0.01) {
            self.smooth_scroll.clear_y();
        } else {
            cx.notify();
        }

        if self.smooth_scroll.has_remaining() {
            self.schedule_notebook_smooth_scroll(window, cx);
        }
    }

    fn cached_markdown(&self, cell_id: &str, text: &str) -> Arc<ParsedRichMarkdown> {
        let fp = content_fingerprint(text);
        if let Some(entry) = self.markdown_cache.borrow().get(cell_id)
            && entry.fingerprint == fp
        {
            return entry.parsed.clone();
        }
        let parsed = Arc::new(parse_rich_markdown(text));
        self.markdown_cache.borrow_mut().insert(
            cell_id.to_string(),
            CachedMarkdown {
                fingerprint: fp,
                parsed: parsed.clone(),
            },
        );
        parsed
    }

    fn render_cell_card(
        &self,
        idx: usize,
        viewport_w: f32,
        theme: &gpui_kit::component::theme::Theme,
        palette: &OkurePalette,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let cell = &self.cells[idx];
        let is_selected = self.selected_cell == idx;
        let is_hovered = self.hovered_cell == Some(idx);
        let show_actions = is_selected || is_hovered;
        let editor_height = compute_cell_editor_height(cell.editor.read(cx));

        let exec_badge: Option<String> = match (cell.running, cell.queued, cell.execution_count) {
            (true, _, _) => Some("[*]".to_string()),
            (false, true, _) => Some("[Q]".to_string()),
            (false, false, Some(n)) => Some(format!("[{n}]")),
            (false, false, None) => None,
        };

        let kind_tag = match cell.kind {
            CellKind::Code => self.script_language.kernel_language().label(),
            CellKind::Markdown => "Markdown",
            CellKind::Raw => "Raw",
        };

        let focus_rail_color = if cell.running || is_selected {
            palette.ochre_accent
        } else if is_hovered {
            theme.border
        } else {
            theme.border.opacity(0.0)
        };

        let markdown_preview_text = if cell.kind == CellKind::Markdown && !cell.markdown_editing {
            Some(cell.editor.read(cx).value())
        } else {
            None
        };
        let is_markdown_preview = markdown_preview_text.is_some();
        let has_outputs = !cell.outputs.is_empty();
        let can_delete = self.cells.len() > 1;
        let can_move_up = idx > 0;
        let can_move_down = idx + 1 < self.cells.len();

        let floating_toolbar = show_actions.then(|| {
            h_flex()
                .absolute()
                .top(rems(-0.85))
                .right(px(8.))
                .h(rems(1.75))
                .px(px(3.))
                .gap(px(1.))
                .items_center()
                .rounded(px(5.))
                .bg(theme.tab_bar)
                .border_1()
                .border_color(theme.border)
                .when(cell.kind == CellKind::Markdown, |bar| {
                    let is_editing = cell.markdown_editing;
                    bar.child(
                        Button::new(("cell-md-toggle", idx))
                            .small()
                            .ghost()
                            .icon(if is_editing {
                                IconName::Check
                            } else {
                                IconName::Eye
                            })
                            .tooltip(if is_editing {
                                "Render Markdown (Shift+Enter)"
                            } else {
                                "Edit Markdown (Double-click / Enter)"
                            })
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.enqueue_cell(idx, window, cx);
                            })),
                    )
                })
                .when(can_move_up, |bar| {
                    bar.child(
                        Button::new(("cell-up", idx))
                            .small()
                            .ghost()
                            .icon(IconName::ChevronUp)
                            .tooltip("Move Cell Up (Alt+Up)")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.move_cell(idx, -1, cx);
                            })),
                    )
                })
                .when(can_move_down, |bar| {
                    bar.child(
                        Button::new(("cell-down", idx))
                            .small()
                            .ghost()
                            .icon(IconName::ChevronDown)
                            .tooltip("Move Cell Down (Alt+Down)")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.move_cell(idx, 1, cx);
                            })),
                    )
                })
                .when(has_outputs, |bar| {
                    bar.child(
                        Button::new(("cell-clear-out", idx))
                            .small()
                            .ghost()
                            .icon(IconName::Close)
                            .tooltip("Clear Cell Output")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.clear_cell_outputs(idx, cx);
                            })),
                    )
                })
                .when(can_delete, |bar| {
                    bar.child(
                        Button::new(("cell-del", idx))
                            .small()
                            .ghost()
                            .icon(IconName::Delete)
                            .tooltip("Delete Cell (D, D)")
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.delete_cell(idx, cx);
                            })),
                    )
                })
        });

        let status_footer_visible = cell.kind == CellKind::Code
            && (show_actions
                || cell.running
                || cell.queued
                || cell.elapsed_ms.is_some()
                || cell.error_count > 0
                || cell.warn_count > 0);

        let cell_has_image_output = cell.outputs.iter().any(|out| match out {
            CellOutput::DisplayData { data, .. } | CellOutput::ExecuteResult { data, .. } => {
                data.contains_key("image/png")
                    || data.contains_key("image/jpeg")
                    || data.contains_key("image/webp")
                    || data.contains_key("image/svg+xml")
            }
            _ => false,
        });
        let wide_container_w = viewport_w.min(MAX_WIDE_PLOT_CONTAINER);
        let available_plot_w = if cell_has_image_output {
            (wide_container_w - 84.0).max(480.0)
        } else {
            (viewport_w.min(880.0) - 112.0).max(420.0)
        };
        let nb_entity = cx.entity();

        v_flex()
            .id(("nb-cell", idx))
            .w_full()
            .flex_none()
            .pb(px(14.))
            .child(
                h_flex().w_full().justify_center().child(
                    v_flex()
                        .id(("nb-cell-body", idx))
                        .w_full()
                        .max_w(px(880.))
                        .px_6()
                        .flex_none()
                        .relative()
                        .py(px(2.))
                        .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                            let next = if *hovered {
                                Some(idx)
                            } else if this.hovered_cell == Some(idx) {
                                None
                            } else {
                                return;
                            };
                            if this.hovered_cell != next {
                                this.hovered_cell = next;
                                cx.notify();
                            }
                        }))
                        .on_mouse_down(
                            gpui_kit::MouseButton::Left,
                            cx.listener(move |this, _, window, cx| {
                                this.selected_cell = idx;
                                if this.cells.get(idx).is_some_and(|c| {
                                    c.kind == CellKind::Markdown && !c.markdown_editing
                                }) {
                                    this.focus_handle.focus(window, cx);
                                }
                                cx.notify();
                            }),
                        )
                        .child(
                            // VS Code 3px vertical left focus rail
                            div()
                                .absolute()
                                .left(px(24.))
                                .top(px(2.))
                                .bottom(px(2.))
                                .w(px(3.))
                                .rounded(px(2.))
                                .bg(focus_rail_color),
                        )
            .map(|row| {
                if let Some(md_text) = markdown_preview_text {
                    let preview_content = if md_text.trim().is_empty() {
                        div()
                            .text_xs()
                            .text_color(theme.muted_foreground)
                            .child("Empty Markdown cell (double-click or press Enter to edit)")
                            .into_any_element()
                    } else {
                        let parsed = self.cached_markdown(&cell.id, &md_text);
                        render_parsed_rich_markdown(("nb-md-view", idx), &parsed, theme, palette)
                    };
                    row.child(
                        div()
                            .w_full()
                            .flex_none()
                            .pl(px(48.))
                            .pr_2()
                            .relative()
                            .child(
                                div()
                                    .id(("nb-md-preview", idx))
                                    .w_full()
                                    .flex_none()
                                    .px_2()
                                    .py_1()
                                    .rounded(px(6.))
                                    .border_1()
                                    .border_color(if is_selected {
                                        palette.ochre_accent.opacity(0.45)
                                    } else {
                                        theme.border.opacity(0.0)
                                    })
                                    .cursor_text()
                                    .on_mouse_down(
                                        gpui_kit::MouseButton::Left,
                                        cx.listener(
                                            move |this, ev: &MouseDownEvent, window, cx| {
                                                this.selected_cell = idx;
                                                if ev.click_count >= 2 {
                                                    this.enter_markdown_edit(idx, window, cx);
                                                } else {
                                                    this.focus_handle.focus(window, cx);
                                                    cx.notify();
                                                }
                                            },
                                        ),
                                    )
                                    .child(preview_content),
                            )
                            .when_some(floating_toolbar, |container, bar| container.child(bar)),
                    )
                } else {
                    row.child(
                        h_flex()
                            .w_full()
                            .pl(px(8.))
                            .gap(px(6.))
                            .items_start()
                            .child(
                                // Quiet VS Code left gutter: Play trigger + execution count
                                v_flex()
                                    .w(rems(2.35))
                                    .flex_none()
                                    .pt(px(4.))
                                    .gap(px(4.))
                                    .items_center()
                                    .when(cell.kind == CellKind::Code, |gutter| {
                                        gutter
                                            .child(
                                                div()
                                                    .opacity(if show_actions || cell.running {
                                                        1.0
                                                    } else {
                                                        0.45
                                                    })
                                                    .child(
                                                        Button::new(("cell-run", idx))
                                                            .small()
                                                            .ghost()
                                                            .icon(if cell.running {
                                                                IconName::Square
                                                            } else {
                                                                IconName::Play
                                                            })
                                                            .tooltip(if cell.running {
                                                                "Interrupt Kernel (I, I)"
                                                            } else {
                                                                "Run Cell (Ctrl+Enter / Shift+Enter)"
                                                            })
                                                            .on_click(cx.listener(
                                                                move |this, _, window, cx| {
                                                                    if this
                                                                        .cells
                                                                        .get(idx)
                                                                        .is_some_and(|c| c.running)
                                                                    {
                                                                        this.interrupt_kernel(cx);
                                                                    } else {
                                                                        this.enqueue_cell(
                                                                            idx, window, cx,
                                                                        );
                                                                    }
                                                                },
                                                            )),
                                                    ),
                                            )
                                            .when_some(exec_badge, |g, badge| {
                                                g.child(
                                                    div()
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_size(px(10.))
                                                        .text_color(if cell.running {
                                                            palette.ochre_accent
                                                        } else {
                                                            theme.muted_foreground
                                                        })
                                                        .child(badge),
                                                )
                                            })
                                    }),
                            )
                            .child(
                                // Rounded VS Code code cell container + floating toolbar
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .relative()
                                    .child(
                                        v_flex()
                                            .w_full()
                                            .rounded(px(6.))
                                            .bg(palette.surface_card)
                                            .border_1()
                                            .border_color(if is_selected {
                                                palette.ochre_accent.opacity(0.6)
                                            } else if is_hovered {
                                                theme.border
                                            } else {
                                                theme.border.opacity(0.65)
                                            })
                                            .child(
                                                div().w_full().px_1().child(
                                                    SmoothScrollCapture::new(
                                                        Editor::new(&cell.editor)
                                                            .h(px(editor_height))
                                                            .bordered(false),
                                                        cx.listener(
                                                            |this,
                                                             event: &ScrollEvent,
                                                             window,
                                                             cx| {
                                                                this.handle_notebook_smooth_scroll(
                                                                    event, window, cx,
                                                                );
                                                            },
                                                        ),
                                                    ),
                                                ),
                                            )
                                            .when(status_footer_visible, |card| {
                                                card.child(
                                                    h_flex()
                                                        .w_full()
                                                        .h(px(20.))
                                                        .px_2()
                                                        .justify_between()
                                                        .items_center()
                                                        .border_t_1()
                                                        .border_color(theme.border.opacity(0.35))
                                                        .child(
                                                            h_flex()
                                                                .gap_1()
                                                                .items_center()
                                                                .when(cell.running, |s| {
                                                                    s.child(
                                                                        div()
                                                                            .text_size(px(10.))
                                                                            .text_color(
                                                                                palette
                                                                                    .ochre_accent,
                                                                            )
                                                                            .child("Running..."),
                                                                    )
                                                                })
                                                                .when(
                                                                    !cell.running && cell.queued,
                                                                    |s| {
                                                                        s.child(
                                                                            div()
                                                                                .text_size(px(10.))
                                                                                .text_color(
                                                                                    theme
                                                                                        .muted_foreground,
                                                                                )
                                                                                .child("Queued"),
                                                                        )
                                                                    },
                                                                )
                                                                .when_some(
                                                                    (!cell.running)
                                                                        .then_some(cell.elapsed_ms)
                                                                        .flatten(),
                                                                    |s, ms| {
                                                                        s.child(
                                                                            Icon::new(
                                                                                IconName::Check,
                                                                            )
                                                                            .size(px(10.))
                                                                            .text_color(
                                                                                palette.badge_ok_fg,
                                                                            ),
                                                                        )
                                                                        .child(
                                                                            div()
                                                                                .font_family(
                                                                                    theme
                                                                                        .mono_font_family
                                                                                        .clone(),
                                                                                )
                                                                                .text_size(px(10.))
                                                                                .text_color(
                                                                                    theme
                                                                                        .muted_foreground,
                                                                                )
                                                                                .child(format!(
                                                                                    "{ms}ms"
                                                                                )),
                                                                        )
                                                                    },
                                                                )
                                                                .when(cell.error_count > 0, |s| {
                                                                    s.child(
                                                                        div()
                                                                            .font_family(
                                                                                theme
                                                                                    .mono_font_family
                                                                                    .clone(),
                                                                            )
                                                                            .text_size(px(10.))
                                                                            .text_color(
                                                                                theme.danger,
                                                                            )
                                                                            .child(format!(
                                                                                "E:{}",
                                                                                cell.error_count
                                                                            )),
                                                                    )
                                                                })
                                                                .when(cell.warn_count > 0, |s| {
                                                                    s.child(
                                                                        div()
                                                                            .font_family(
                                                                                theme
                                                                                    .mono_font_family
                                                                                    .clone(),
                                                                            )
                                                                            .text_size(px(10.))
                                                                            .text_color(
                                                                                theme.warning,
                                                                            )
                                                                            .child(format!(
                                                                                "W:{}",
                                                                                cell.warn_count
                                                                            )),
                                                                    )
                                                                }),
                                                        )
                                                        .child(
                                                            div()
                                                                .text_size(px(10.))
                                                                .text_color(
                                                                    theme.muted_foreground,
                                                                )
                                                                .child(kind_tag),
                                                        ),
                                                )
                                            }),
                                    )
                                    .when_some(floating_toolbar, |container, bar| {
                                        container.child(bar)
                                    }),
                            ),
                    )
                }
            }),
            ))
            .when(!is_markdown_preview && has_outputs, |card| {
                // Embedded research exhibit output block; widens smoothly for multi-subplot figures
                let output_max_w = if cell_has_image_output {
                    MAX_WIDE_PLOT_CONTAINER
                } else {
                    880.0
                };
                card.child(
                    h_flex().w_full().justify_center().child(
                        div()
                            .w_full()
                            .max_w(px(output_max_w))
                            .flex_none()
                            .px_6()
                            .pt(px(8.))
                            .pb(px(2.))
                            .child(
                                div()
                                    .w_full()
                                    .when(!cell_has_image_output, |d| d.pl(px(48.)).pr_1())
                                    .child(
                                        v_flex()
                                            .w_full()
                                            .when(!cell_has_image_output, |d| {
                                                d.pl_3()
                                                    .py_1()
                                                    .border_l_2()
                                                    .border_color(theme.border.opacity(0.65))
                                            })
                                            .gap_2()
                                            .children(cell.outputs.iter().enumerate().map(
                                                |(out_ix, out)| {
                                                    render_cell_output(
                                                        out,
                                                        &cell.id,
                                                        idx,
                                                        out_ix,
                                                        available_plot_w,
                                                        Some(&self.plot_cache),
                                                        Some(&self.ansi_cache),
                                                        Some(&nb_entity),
                                                        theme,
                                                        palette,
                                                    )
                                                },
                                            )),
                                    ),
                            ),
                    ),
                )
            })
    }
}

fn check_double_tap_chord(pending: &mut Option<(char, Instant)>, key: char, now: Instant) -> bool {
    const CHORD_WINDOW: Duration = Duration::from_millis(600);
    if let Some((prev, at)) = *pending
        && prev == key
        && now.saturating_duration_since(at) <= CHORD_WINDOW
    {
        *pending = None;
        return true;
    }
    *pending = Some((key, now));
    false
}

fn compute_cell_editor_height(state: &EditorState) -> f32 {
    let raw_lines = state.text().lines_len();
    let display_rows = state.display_map().display_row_count();
    let line_h = state
        .line_height()
        .map(f32::from)
        .filter(|h| *h > 1.0)
        .unwrap_or(21.0);
    compute_cell_editor_height_for_rows(raw_lines.max(display_rows), line_h)
}

fn compute_cell_editor_height_for_rows(rows: usize, line_height: f32) -> f32 {
    let rows = rows.max(2);
    // Size::Medium editor has 8px top + 8px bottom padding (16px); add 8px
    // cushion so cells always fit their full content without inner scrolling.
    ((rows as f32) * line_height + 24.0).ceil().max(64.0)
}

const MAX_WIDE_PLOT_CONTAINER: f32 = 1280.0;
const MAX_PLOT_HEIGHT: f32 = 560.0;
const MIN_WIDE_PLOT_HEIGHT: f32 = 300.0;

fn cached_plot_image(
    plot_cache: Option<&RefCell<HashMap<(String, usize), CachedPlotImage>>>,
    cell_id: &str,
    out_idx: usize,
    format: ImageFormat,
    raw_key: &str,
    decode: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<(Arc<Image>, f32, f32)> {
    let mut hasher = DefaultHasher::new();
    std::mem::discriminant(&format).hash(&mut hasher);
    raw_key.hash(&mut hasher);
    let fingerprint = hasher.finish();

    if let Some(cache) = plot_cache
        && let Some(entry) = cache.borrow().get(&(cell_id.to_string(), out_idx))
        && entry.fingerprint == fingerprint
    {
        return Some((
            entry.image.clone(),
            entry.natural_width,
            entry.natural_height,
        ));
    }

    let bytes = decode()?;
    let (natural_width, natural_height) =
        parse_image_dimensions(format, &bytes).unwrap_or((640.0, 420.0));
    let image = Arc::new(Image::from_bytes(format, bytes));

    if let Some(cache) = plot_cache {
        cache.borrow_mut().insert(
            (cell_id.to_string(), out_idx),
            CachedPlotImage {
                fingerprint,
                image: image.clone(),
                natural_width,
                natural_height,
            },
        );
    }

    Some((image, natural_width, natural_height))
}

fn fit_plot_dimensions(nat_w: f32, nat_h: f32, max_w: f32, max_h: f32) -> (f32, f32) {
    if !nat_w.is_finite() || !nat_h.is_finite() || nat_w <= 0.0 || nat_h <= 0.0 {
        return (560.0, 360.0);
    }
    let max_w = max_w.max(1.0);
    let max_h = max_h.max(1.0);
    let scale = (max_w / nat_w).min(max_h / nat_h).min(1.0);
    ((nat_w * scale).max(1.0), (nat_h * scale).max(1.0))
}

/// Computes responsive `(display_w, display_h, needs_h_scroll)` for notebook plots.
///
/// Wide multi-subplot figures (`aspect >= 2.0`) preserve at least `MIN_WIDE_PLOT_HEIGHT`
/// (clamped to `nat_h`) and enable horizontal scrolling instead of shrinking labels into
/// unreadable tiny text on narrower viewports.
fn fit_plot_dimensions_responsive(
    nat_w: f32,
    nat_h: f32,
    avail_w: f32,
    max_h: f32,
) -> (f32, f32, bool) {
    if !nat_w.is_finite() || !nat_h.is_finite() || nat_w <= 0.0 || nat_h <= 0.0 {
        return (560.0, 360.0, false);
    }
    let avail_w = avail_w.max(240.0);
    let max_h = max_h.max(160.0);
    let (fit_w, fit_h) = fit_plot_dimensions(nat_w, nat_h, avail_w, max_h);
    let aspect = nat_w / nat_h;
    let min_readable_h = MIN_WIDE_PLOT_HEIGHT.min(nat_h).min(max_h);
    if aspect >= 2.0 && fit_h < min_readable_h {
        let disp_h = min_readable_h;
        let disp_w = (disp_h * aspect).min(nat_w).max(1.0);
        return (disp_w, disp_h, disp_w > avail_w + 1.0);
    }
    (fit_w, fit_h, false)
}

fn parse_image_dimensions(format: ImageFormat, bytes: &[u8]) -> Option<(f32, f32)> {
    match format {
        ImageFormat::Png => parse_png_dimensions(bytes),
        ImageFormat::Jpeg => parse_jpeg_dimensions(bytes),
        ImageFormat::Webp => parse_webp_dimensions(bytes),
        ImageFormat::Svg => parse_svg_dimensions(bytes),
        _ => None,
    }
}

fn parse_png_dimensions(bytes: &[u8]) -> Option<(f32, f32)> {
    const SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if bytes.len() < 24 || bytes[0..8] != SIG || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    (w > 0 && h > 0).then_some((w as f32, h as f32))
}

fn parse_jpeg_dimensions(bytes: &[u8]) -> Option<(f32, f32)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 3 < bytes.len() {
        if bytes[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < bytes.len() && bytes[i] == 0xFF {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let marker = bytes[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if i + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[i], bytes[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > bytes.len() {
            break;
        }
        if matches!(marker, 0xC0..=0xC3) && seg_len >= 7 {
            let h = u16::from_be_bytes([bytes[i + 3], bytes[i + 4]]);
            let w = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]);
            if w > 0 && h > 0 {
                return Some((w as f32, h as f32));
            }
        }
        i += seg_len;
    }
    None
}

fn parse_webp_dimensions(bytes: &[u8]) -> Option<(f32, f32)> {
    if bytes.len() < 30 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return None;
    }
    match &bytes[12..16] {
        b"VP8X" => {
            let w = 1 + u32::from_le_bytes([bytes[24], bytes[25], bytes[26], 0]);
            let h = 1 + u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]);
            Some((w as f32, h as f32))
        }
        b"VP8 " => {
            let w = u16::from_le_bytes([bytes[26], bytes[27]]) & 0x3FFF;
            let h = u16::from_le_bytes([bytes[28], bytes[29]]) & 0x3FFF;
            (w > 0 && h > 0).then_some((w as f32, h as f32))
        }
        b"VP8L" => {
            let bits = u32::from_le_bytes([bytes[21], bytes[22], bytes[23], bytes[24]]);
            let w = (bits & 0x3FFF) + 1;
            let h = ((bits >> 14) & 0x3FFF) + 1;
            Some((w as f32, h as f32))
        }
        _ => None,
    }
}

fn parse_svg_dimensions(bytes: &[u8]) -> Option<(f32, f32)> {
    let text = std::str::from_utf8(bytes).ok()?;
    let tag_start = text.find("<svg")?;
    let tag_end = text[tag_start..].find('>')? + tag_start;
    let header = &text[tag_start..tag_end];

    if let Some(vb) = extract_xml_attr(header, "viewBox") {
        let nums: Vec<f32> = vb
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse::<f32>().ok())
            .collect();
        if nums.len() == 4 && nums[2] > 0.0 && nums[3] > 0.0 {
            return Some((nums[2], nums[3]));
        }
    }

    let w = extract_xml_attr(header, "width").and_then(parse_svg_length)?;
    let h = extract_xml_attr(header, "height").and_then(parse_svg_length)?;
    (w > 0.0 && h > 0.0).then_some((w, h))
}

fn extract_xml_attr<'a>(header: &'a str, name: &str) -> Option<&'a str> {
    let mut rest = header;
    while let Some(pos) = rest.find(name) {
        let valid_prefix = pos == 0 || rest.as_bytes()[pos - 1].is_ascii_whitespace();
        let after = &rest[pos + name.len()..];
        let trimmed = after.trim_start();
        if valid_prefix && let Some(after_eq) = trimmed.strip_prefix('=') {
            let val_start = after_eq.trim_start();
            let quote = val_start.chars().next()?;
            if quote == '"' || quote == '\'' {
                let inner = &val_start[1..];
                let end = inner.find(quote)?;
                return Some(&inner[..end]);
            }
        }
        rest = after;
    }
    None
}

fn parse_svg_length(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    let (num_str, unit) = match trimmed.find(|c: char| c.is_ascii_alphabetic() || c == '%') {
        Some(idx) => (&trimmed[..idx], trimmed[idx..].trim()),
        None => (trimmed, ""),
    };
    let val = num_str.trim().parse::<f32>().ok()?;
    let px_val = match unit {
        "" | "px" => val,
        "pt" => val * (96.0 / 72.0),
        "in" => val * 96.0,
        "cm" => val * (96.0 / 2.54),
        "mm" => val * (96.0 / 25.4),
        _ => return None,
    };
    (px_val > 0.0).then_some(px_val)
}

#[allow(clippy::too_many_arguments)]
fn render_plot_frame(
    image: Arc<Image>,
    nat_w: f32,
    nat_h: f32,
    avail_w: f32,
    cell_idx: usize,
    out_idx: usize,
    nb_entity: Option<&Entity<NotebookView>>,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    let (disp_w, disp_h, needs_h_scroll) =
        fit_plot_dimensions_responsive(nat_w, nat_h, avail_w, MAX_PLOT_HEIGHT);
    let img_for_lightbox = image.clone();
    let entity_for_click = nb_entity.cloned();

    let plot_el = div()
        .id(("nb-plot-img", cell_idx * 1024 + out_idx))
        .flex_none()
        .cursor_pointer()
        .when_some(entity_for_click, |el, entity| {
            el.on_mouse_down(gpui_kit::MouseButton::Left, move |_, _, cx| {
                cx.stop_propagation();
                let expanded = ExpandedPlot {
                    image: img_for_lightbox.clone(),
                    natural_width: nat_w,
                    natural_height: nat_h,
                };
                entity.update(cx, |this, cx| {
                    this.expanded_plot = Some(expanded);
                    cx.notify();
                });
            })
        })
        .child(
            img(image)
                .w(px(disp_w))
                .h(px(disp_h))
                .flex_none()
                .object_fit(ObjectFit::Contain),
        );

    let frame_inner = if needs_h_scroll {
        div()
            .w_full()
            .overflow_x_scrollbar()
            .child(h_flex().w(px(disp_w)).child(plot_el))
            .into_any_element()
    } else {
        h_flex()
            .w_full()
            .justify_center()
            .child(plot_el)
            .into_any_element()
    };

    v_flex()
        .w_full()
        .flex_none()
        .p_2()
        .gap_1()
        .rounded(px(6.))
        .bg(palette.surface_card)
        .border_1()
        .border_color(theme.border.opacity(0.6))
        .overflow_hidden()
        .child(frame_inner)
        .child(
            h_flex().w_full().justify_end().child(
                div()
                    .font_family(theme.mono_font_family.clone())
                    .text_size(px(10.))
                    .text_color(theme.muted_foreground.opacity(0.75))
                    .child(if needs_h_scroll {
                        format!("{nat_w:.0}×{nat_h:.0} · scroll ↔ or click to expand")
                    } else {
                        format!("{nat_w:.0}×{nat_h:.0} · click to expand")
                    }),
            ),
        )
        .into_any_element()
}

fn cached_ansi_lines(
    ansi_cache: Option<&RefCell<HashMap<(String, usize), CachedAnsiLines>>>,
    cell_id: &str,
    out_idx: usize,
    text: &str,
) -> Arc<Vec<Vec<AnsiSpan>>> {
    let fp = content_fingerprint(text);
    if let Some(cache) = ansi_cache
        && let Some(entry) = cache.borrow().get(&(cell_id.to_string(), out_idx))
        && entry.fingerprint == fp
    {
        return entry.lines.clone();
    }
    let spans = parse_ansi(text);
    let lines = Arc::new(split_ansi_spans_by_line(&spans));
    if let Some(cache) = ansi_cache {
        cache.borrow_mut().insert(
            (cell_id.to_string(), out_idx),
            CachedAnsiLines {
                fingerprint: fp,
                lines: lines.clone(),
            },
        );
    }
    lines
}

#[allow(clippy::too_many_arguments)]
fn render_cell_output(
    output: &CellOutput,
    cell_id: &str,
    cell_idx: usize,
    out_idx: usize,
    available_plot_w: f32,
    plot_cache: Option<&RefCell<HashMap<(String, usize), CachedPlotImage>>>,
    ansi_cache: Option<&RefCell<HashMap<(String, usize), CachedAnsiLines>>>,
    nb_entity: Option<&Entity<NotebookView>>,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    match output {
        CellOutput::Stream { name, text } => {
            let is_err = name == "stderr";
            let lines = cached_ansi_lines(ansi_cache, cell_id, out_idx, text);
            div()
                .w_full()
                .flex_none()
                .px_2()
                .py_1()
                .when(is_err, |d| d.bg(palette.badge_err_bg).rounded(px(4.)))
                .font_family(theme.mono_font_family.clone())
                .text_xs()
                .child(render_ansi_lines(&lines, theme, palette.is_dark))
                .into_any_element()
        }
        CellOutput::DisplayData { data, .. } | CellOutput::ExecuteResult { data, .. } => {
            render_mime_bundle(
                data,
                cell_id,
                cell_idx,
                out_idx,
                available_plot_w,
                plot_cache,
                ansi_cache,
                nb_entity,
                theme,
                palette,
            )
        }
        CellOutput::Error {
            ename,
            evalue,
            traceback,
        } => {
            let tb_text = traceback.join("\n");
            let tb_lines = cached_ansi_lines(ansi_cache, cell_id, out_idx, &tb_text);
            v_flex()
                .w_full()
                .flex_none()
                .p_2()
                .gap_1()
                .rounded(px(4.))
                .border_l_2()
                .border_color(palette.badge_err_fg)
                .bg(palette.badge_err_bg)
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(palette.badge_err_fg)
                        .child(format!("{ename}: {evalue}")),
                )
                .when(!traceback.is_empty(), |box_el| {
                    box_el.child(
                        div()
                            .font_family(theme.mono_font_family.clone())
                            .text_xs()
                            .child(render_ansi_lines(&tb_lines, theme, palette.is_dark)),
                    )
                })
                .into_any_element()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_mime_bundle(
    data: &serde_json::Map<String, Value>,
    cell_id: &str,
    cell_idx: usize,
    out_idx: usize,
    available_plot_w: f32,
    plot_cache: Option<&RefCell<HashMap<(String, usize), CachedPlotImage>>>,
    ansi_cache: Option<&RefCell<HashMap<(String, usize), CachedAnsiLines>>>,
    nb_entity: Option<&Entity<NotebookView>>,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    for (mime, format) in [
        ("image/png", ImageFormat::Png),
        ("image/jpeg", ImageFormat::Jpeg),
        ("image/webp", ImageFormat::Webp),
    ] {
        if let Some(b64) = data.get(mime).and_then(Value::as_str) {
            if let Some((image, nat_w, nat_h)) =
                cached_plot_image(plot_cache, cell_id, out_idx, format, b64, || {
                    decode_base64_bytes(b64)
                })
            {
                return render_plot_frame(
                    image,
                    nat_w,
                    nat_h,
                    available_plot_w,
                    cell_idx,
                    out_idx,
                    nb_entity,
                    theme,
                    palette,
                );
            }
            return div()
                .p_2()
                .flex_none()
                .rounded(px(6.))
                .bg(palette.badge_info_bg)
                .text_xs()
                .text_color(palette.badge_info_fg)
                .child(format!("[{mime} output: {} chars base64]", b64.len()))
                .into_any_element();
        }
    }

    if let Some(svg_text) = data.get("image/svg+xml").and_then(Value::as_str)
        && let Some((image, nat_w, nat_h)) = cached_plot_image(
            plot_cache,
            cell_id,
            out_idx,
            ImageFormat::Svg,
            svg_text,
            || Some(svg_text.as_bytes().to_vec()),
        )
    {
        return render_plot_frame(
            image,
            nat_w,
            nat_h,
            available_plot_w,
            cell_idx,
            out_idx,
            nb_entity,
            theme,
            palette,
        );
    }

    if let Some(latex) = data.get("text/latex").and_then(Value::as_str) {
        let stripped = latex
            .trim()
            .strip_prefix("$$")
            .and_then(|s| s.strip_suffix("$$"))
            .unwrap_or(latex);
        return render_display_math(stripped, theme, palette);
    }

    if let Some(html) = data.get("text/html").and_then(Value::as_str)
        && let Some(table) = try_parse_html_table(html)
    {
        return render_inline_table(&table, theme, palette);
    }

    if let Some(md) = data.get("text/markdown").and_then(Value::as_str) {
        return div()
            .w_full()
            .flex_none()
            .p_2()
            .rounded(px(6.))
            .bg(palette.surface_elevated)
            .child(render_rich_markdown(
                ("nb-out-md", cell_idx * 1024 + out_idx),
                md,
                theme,
                palette,
            ))
            .into_any_element();
    }

    if let Some(plain) = data.get("text/plain").and_then(Value::as_str) {
        let lines = cached_ansi_lines(ansi_cache, cell_id, out_idx, plain);
        return div()
            .w_full()
            .flex_none()
            .p_2()
            .rounded(px(6.))
            .bg(palette.surface_elevated)
            .font_family(theme.mono_font_family.clone())
            .text_xs()
            .child(render_ansi_lines(&lines, theme, palette.is_dark))
            .into_any_element();
    }

    div()
        .p_2()
        .flex_none()
        .text_xs()
        .text_color(theme.muted_foreground)
        .child(format!(
            "[MIME bundle: {}]",
            data.keys().cloned().collect::<Vec<_>>().join(", ")
        ))
        .into_any_element()
}

fn render_inline_table(
    table: &okure_kernels::TablePreviewData,
    theme: &gpui_kit::component::theme::Theme,
    palette: &OkurePalette,
) -> gpui_kit::AnyElement {
    v_flex()
        .w_full()
        .rounded(px(6.))
        .border_1()
        .border_color(theme.border)
        .overflow_hidden()
        .child(
            h_flex()
                .w_full()
                .bg(palette.surface_elevated)
                .border_b_1()
                .border_color(theme.border)
                .children(table.columns.iter().take(8).map(|col| {
                    div()
                        .flex_1()
                        .px_2()
                        .py_1()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme.foreground)
                        .truncate()
                        .child(col.clone())
                })),
        )
        .children(table.rows.iter().take(12).enumerate().map(|(r_ix, row)| {
            h_flex()
                .w_full()
                .bg(if r_ix % 2 == 0 {
                    theme.background
                } else {
                    palette.surface_card
                })
                .children(row.iter().take(8).map(|cell| {
                    div()
                        .flex_1()
                        .px_2()
                        .py(px(3.))
                        .font_family(theme.mono_font_family.clone())
                        .text_xs()
                        .text_color(theme.muted_foreground)
                        .truncate()
                        .child(cell.clone())
                }))
        }))
        .into_any_element()
}

/// Splits ANSI spans on `\n` (stripping `\r`) so multiline tracebacks and stdout render line-by-line.
fn split_ansi_spans_by_line(spans: &[AnsiSpan]) -> Vec<Vec<AnsiSpan>> {
    let mut lines: Vec<Vec<AnsiSpan>> = vec![Vec::new()];

    for span in spans {
        let cleaned = span.text.replace('\r', "");
        let mut parts = cleaned.split('\n');
        if let Some(first) = parts.next()
            && !first.is_empty()
            && let Some(cur) = lines.last_mut()
        {
            cur.push(AnsiSpan {
                text: first.to_string(),
                style: span.style,
            });
        }
        for part in parts {
            let mut next_line = Vec::new();
            if !part.is_empty() {
                next_line.push(AnsiSpan {
                    text: part.to_string(),
                    style: span.style,
                });
            }
            lines.push(next_line);
        }
    }

    lines
}

fn render_ansi_lines(
    lines: &[Vec<AnsiSpan>],
    theme: &gpui_kit::component::theme::Theme,
    is_dark: bool,
) -> gpui_kit::AnyElement {
    let truncated = lines.len().saturating_sub(MAX_RENDERED_ANSI_LINES);
    v_flex()
        .w_full()
        .gap(px(1.))
        .children(lines.iter().take(MAX_RENDERED_ANSI_LINES).map(|line| {
            if line.is_empty() {
                div().h(px(14.)).child(" ").into_any_element()
            } else {
                h_flex()
                    .w_full()
                    .flex_wrap()
                    .children(line.iter().map(|span| {
                        let fg = span
                            .style
                            .fg
                            .map(|c| ansi_color_to_hsla(c, is_dark))
                            .unwrap_or(theme.foreground);
                        let mut el = div()
                            .text_color(fg)
                            .when(span.style.bold, |d| d.font_weight(FontWeight::BOLD));
                        if let Some(bg) = span.style.bg {
                            el = el.bg(ansi_color_to_hsla(bg, is_dark));
                        }
                        el.child(span.text.clone())
                    }))
                    .into_any_element()
            }
        }))
        .when(truncated > 0, |col| {
            col.child(
                div()
                    .pt_1()
                    .text_color(theme.muted_foreground)
                    .child(format!("... ({truncated} more output lines omitted)")),
            )
        })
        .into_any_element()
}

fn append_stream_output(outputs: &mut Vec<CellOutput>, stream_name: &str, chunk: &str) {
    if let Some(CellOutput::Stream { name, text }) = outputs.last_mut()
        && name == stream_name
    {
        text.push_str(chunk);
        return;
    }
    outputs.push(CellOutput::Stream {
        name: stream_name.to_string(),
        text: chunk.to_string(),
    });
}

fn format_table_preview_as_html(preview: &okure_kernels::TablePreviewData) -> String {
    let mut html = String::from("<table><thead><tr>");
    for col in &preview.columns {
        html.push_str(&format!("<th>{col}</th>"));
    }
    html.push_str("</tr></thead><tbody>");
    for row in &preview.rows {
        html.push_str("<tr>");
        for cell in row {
            html.push_str(&format!("<td>{cell}</td>"));
        }
        html.push_str("</tr>");
    }
    html.push_str("</tbody></table>");
    html
}

fn infer_script_language(doc: &NotebookDoc, path: Option<&Path>) -> ScriptLanguage {
    if let Some(ext) = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .and_then(ScriptLanguage::from_extension)
    {
        return ext;
    }
    match doc
        .metadata
        .kernelspec
        .as_ref()
        .map(|k| KernelLanguage::from_spec_str(&k.language))
    {
        Some(KernelLanguage::R) => ScriptLanguage::R,
        Some(KernelLanguage::Julia) => ScriptLanguage::Julia,
        Some(KernelLanguage::Rust) => ScriptLanguage::Rust,
        _ => ScriptLanguage::Python,
    }
}

fn pick_matching_kernel(kernels: &[KernelEntry], lang: KernelLanguage) -> Option<usize> {
    kernels
        .iter()
        .position(|k| k.language == lang && k.session.is_some())
        .or_else(|| kernels.iter().position(|k| k.language == lang))
        .or_else(|| (!kernels.is_empty()).then_some(0))
}

fn decode_base64_bytes(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u8 = 0;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use okure_kernels::{AnsiColor, AnsiStyle};

    #[test]
    fn cell_editor_height_expands_without_line_cap() {
        let short = compute_cell_editor_height_for_rows(1, 21.0);
        let medium = compute_cell_editor_height_for_rows(24, 21.0);
        let tall = compute_cell_editor_height_for_rows(60, 21.0);

        assert!(short >= 64.0);
        assert!(medium > short);
        assert!(
            tall > medium * 2.0,
            "60-line cell should grow freely beyond 24 lines (medium={medium}, tall={tall})"
        );
    }

    #[test]
    fn split_ansi_spans_preserves_newlines_styles_and_blank_lines() {
        let red_bold = AnsiStyle {
            fg: Some(AnsiColor::Red),
            bold: true,
            ..Default::default()
        };
        let plain = AnsiStyle::default();
        let spans = vec![
            AnsiSpan {
                text: "Traceback:\r\n\nline ".to_string(),
                style: red_bold,
            },
            AnsiSpan {
                text: "2\nline 3".to_string(),
                style: plain,
            },
        ];

        let lines = split_ansi_spans_by_line(&spans);
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].len(), 1);
        assert_eq!(lines[0][0].text, "Traceback:");
        assert_eq!(lines[0][0].style, red_bold);
        assert!(lines[1].is_empty());
        assert_eq!(lines[2].len(), 2);
        assert_eq!(lines[2][0].text, "line ");
        assert_eq!(lines[2][0].style, red_bold);
        assert_eq!(lines[2][1].text, "2");
        assert_eq!(lines[2][1].style, plain);
        assert_eq!(lines[3].len(), 1);
        assert_eq!(lines[3][0].text, "line 3");
        assert_eq!(lines[3][0].style, plain);
    }

    #[test]
    fn double_tap_chord_triggers_within_window_and_resets_on_timeout_or_other_key() {
        let mut pending = None;
        let t0 = Instant::now();

        assert!(!check_double_tap_chord(&mut pending, 'd', t0));
        assert!(check_double_tap_chord(
            &mut pending,
            'd',
            t0 + Duration::from_millis(250)
        ));
        assert!(pending.is_none());

        // Timeout > 600ms requires a fresh double tap
        assert!(!check_double_tap_chord(&mut pending, 'i', t0));
        assert!(!check_double_tap_chord(
            &mut pending,
            'i',
            t0 + Duration::from_millis(800)
        ));
        assert!(check_double_tap_chord(
            &mut pending,
            'i',
            t0 + Duration::from_millis(1000)
        ));

        // Different key resets the chord
        assert!(!check_double_tap_chord(&mut pending, '0', t0));
        assert!(!check_double_tap_chord(
            &mut pending,
            'd',
            t0 + Duration::from_millis(100)
        ));
        assert!(check_double_tap_chord(
            &mut pending,
            'd',
            t0 + Duration::from_millis(200)
        ));
    }

    #[test]
    fn parse_image_dimensions_reads_png_jpeg_and_svg() {
        // Minimal PNG header with IHDR width=640, height=480
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&640u32.to_be_bytes());
        png.extend_from_slice(&480u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0]);
        assert_eq!(
            parse_image_dimensions(ImageFormat::Png, &png),
            Some((640.0, 480.0))
        );

        // Minimal JPEG header with SOF0 height=300, width=400
        let jpeg = [
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x01, 0x2C, 0x01, 0x90, 0x01, 0x01, 0x11,
            0x00, 0xFF, 0xD9,
        ];
        assert_eq!(
            parse_image_dimensions(ImageFormat::Jpeg, &jpeg),
            Some((400.0, 300.0))
        );

        // SVG viewBox and width/height fallback
        let svg_vb = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 500"></svg>"#;
        assert_eq!(
            parse_image_dimensions(ImageFormat::Svg, svg_vb),
            Some((800.0, 500.0))
        );
        let svg_wh = br#"<svg width="320pt" height="240pt"></svg>"#;
        let (sw, sh) = parse_image_dimensions(ImageFormat::Svg, svg_wh).expect("svg dims");
        assert!((sw - 426.6667).abs() < 0.5);
        assert!((sh - 320.0).abs() < 0.5);
    }

    #[test]
    fn fit_plot_dimensions_preserves_aspect_without_upscaling() {
        assert_eq!(
            fit_plot_dimensions(400.0, 300.0, 720.0, 420.0),
            (400.0, 300.0)
        );
        let (w, h) = fit_plot_dimensions(1280.0, 960.0, 720.0, 420.0);
        assert!((w - 560.0).abs() < 0.1);
        assert!((h - 420.0).abs() < 0.1);
        assert_eq!(
            fit_plot_dimensions(0.0, 100.0, 720.0, 420.0),
            (560.0, 360.0)
        );
    }

    #[test]
    fn fit_plot_dimensions_responsive_keeps_multi_subplot_figures_readable() {
        // Normal 4:3 single plot stays 1:1 with no horizontal scroll.
        let (w1, h1, scroll1) = fit_plot_dimensions_responsive(640.0, 480.0, 1100.0, 560.0);
        assert_eq!((w1, h1, scroll1), (640.0, 480.0, false));

        // 3-subplot wide figure (1500x400) on a wide pane fits cleanly without crushing.
        let (w2, h2, scroll2) = fit_plot_dimensions_responsive(1500.0, 400.0, 1180.0, 560.0);
        assert!((w2 - 1180.0).abs() < 0.5);
        assert!(h2 >= 300.0);
        assert!(!scroll2);

        // Same 3-subplot figure on a narrow pane (700px) preserves readable 300px height + h-scroll.
        let (w3, h3, scroll3) = fit_plot_dimensions_responsive(1500.0, 400.0, 700.0, 560.0);
        assert!((h3 - 300.0).abs() < 0.5);
        assert!((w3 - 1125.0).abs() < 0.5);
        assert!(scroll3);
    }
}
