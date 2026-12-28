use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::{ActiveTheme, Disableable, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, Entity, EventEmitter, FontWeight, InteractiveElement, IntoElement,
    MouseButton, ParentElement, Render, SharedString, Styled, Subscription, Window, div,
    prelude::FluentBuilder, px, rems,
};
use okure_data::{
    ColumnSchema, ColumnStats, ColumnType, CsvOptions, CsvTableSource, FilterOp, FilterPredicate,
    ParquetTableSource, SortDirection, SortOrder, TableCellValue, TableQuery, TableSource,
    TableWindow,
};

use crate::runtime::spawn_tokio_channel;
use crate::theme::OkurePalette;

const PAGE_SIZE: usize = 50;

struct LoadedTableData {
    source: Arc<dyn TableSource>,
    window: TableWindow,
    stats: Option<ColumnStats>,
}

/// Events emitted by [`DataFrameView`] to `OkureShell`.
#[derive(Debug, Clone)]
pub enum DataFrameViewEvent {
    StatusMessage(String),
}

/// Minimalist CSV/TSV/Parquet data viewer with collapsible filter and column stats.
pub struct DataFrameView {
    file_path: PathBuf,
    source: Option<Arc<dyn TableSource>>,
    window_data: Option<TableWindow>,
    offset: usize,
    sort: Option<SortOrder>,
    filter_open: bool,
    filter_col_idx: usize,
    filter_op: FilterOp,
    filter_input: Entity<InputState>,
    stats_open: bool,
    selected_col: usize,
    col_stats: Option<ColumnStats>,
    loading: bool,
    error_message: Option<String>,
    _sub: Subscription,
}

impl EventEmitter<DataFrameViewEvent> for DataFrameView {}

impl DataFrameView {
    /// Opens a CSV, TSV, or Parquet file asynchronously via Tokio `spawn_blocking`.
    pub fn new(file_path: PathBuf, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let filter_input = cx.new(|cx| InputState::new(window, cx).placeholder("Filter rows..."));
        let sub = cx.subscribe_in(&filter_input, window, |this, _, event, window, cx| {
            if matches!(event, InputEvent::PressEnter { .. }) {
                this.offset = 0;
                this.fetch_current_window(window, cx);
            }
        });

        let mut view = Self {
            file_path: file_path.clone(),
            source: None,
            window_data: None,
            offset: 0,
            sort: None,
            filter_open: false,
            filter_col_idx: 0,
            filter_op: FilterOp::Contains,
            filter_input,
            stats_open: false,
            selected_col: 0,
            col_stats: None,
            loading: true,
            error_message: None,
            _sub: sub,
        };
        view.load_source(file_path, window, cx);
        view
    }

    fn load_source(&mut self, path: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        self.loading = true;
        self.error_message = None;
        let rx_res = spawn_tokio_channel(move |tx| async move {
            let res = tokio::task::spawn_blocking(move || open_table_source(&path))
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r);
            let _ = tx.send(res).await;
        });

        match rx_res {
            Ok(rx) => {
                cx.spawn_in(window, async move |entity, cx| {
                    if let Ok(res) = rx.recv().await {
                        let _ = entity.update_in(cx, |view, window, cx| {
                            view.loading = false;
                            match res {
                                Ok(loaded) => {
                                    view.source = Some(loaded.source);
                                    view.window_data = Some(loaded.window);
                                    view.col_stats = loaded.stats;
                                    cx.emit(DataFrameViewEvent::StatusMessage(format!(
                                        "Loaded {}",
                                        view.file_path.display()
                                    )));
                                }
                                Err(err) => {
                                    view.error_message = Some(err.clone());
                                    cx.emit(DataFrameViewEvent::StatusMessage(err));
                                }
                            }
                            cx.notify();
                            let _ = window;
                        });
                    }
                })
                .detach();
            }
            Err(err) => {
                self.loading = false;
                self.error_message = Some(err.to_string());
            }
        }
    }

    fn build_query(&self, cx: &gpui_kit::App) -> TableQuery {
        let filter_val = self.filter_input.read(cx).value().to_string();
        let filter = if !filter_val.trim().is_empty()
            || matches!(self.filter_op, FilterOp::IsNull | FilterOp::IsNotNull)
        {
            Some(FilterPredicate {
                column_index: self.filter_col_idx,
                op: self.filter_op,
                value: filter_val,
            })
        } else {
            None
        };
        TableQuery {
            offset: self.offset,
            limit: PAGE_SIZE,
            sort: self.sort,
            filter,
        }
    }

    fn fetch_current_window(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(src) = self.source.clone() else {
            return;
        };
        let query = self.build_query(cx);
        self.loading = true;
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = tokio::task::spawn_blocking(move || {
                src.fetch_window(&query).map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r);
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        view.loading = false;
                        match res {
                            Ok(win) => {
                                view.window_data = Some(win);
                                view.error_message = None;
                            }
                            Err(err) => {
                                view.error_message = Some(err);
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

    fn select_column_stats(&mut self, col_idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.selected_col = col_idx;
        let Some(src) = self.source.clone() else {
            return;
        };
        if let Ok(rx) = spawn_tokio_channel(move |tx| async move {
            let res = tokio::task::spawn_blocking(move || {
                src.column_stats(col_idx).map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r);
            let _ = tx.send(res).await;
        }) {
            cx.spawn_in(window, async move |entity, cx| {
                if let Ok(res) = rx.recv().await {
                    let _ = entity.update(cx, |view, cx| {
                        if let Ok(stats) = res {
                            view.col_stats = Some(stats);
                        }
                        cx.notify();
                    });
                }
            })
            .detach();
        }
        cx.notify();
    }

    fn toggle_sort(&mut self, col_idx: usize, window: &mut Window, cx: &mut Context<Self>) {
        self.sort = match self.sort {
            Some(s) if s.column_index == col_idx && s.direction == SortDirection::Asc => {
                Some(SortOrder {
                    column_index: col_idx,
                    direction: SortDirection::Desc,
                })
            }
            Some(s) if s.column_index == col_idx && s.direction == SortDirection::Desc => None,
            _ => Some(SortOrder {
                column_index: col_idx,
                direction: SortDirection::Asc,
            }),
        };
        self.offset = 0;
        self.fetch_current_window(window, cx);
    }

    fn cycle_filter_col(&mut self, cx: &mut Context<Self>) {
        let len = self.source.as_ref().map(|s| s.schema().len()).unwrap_or(0);
        if len > 0 {
            self.filter_col_idx = (self.filter_col_idx + 1) % len;
            cx.notify();
        }
    }

    fn cycle_filter_op(&mut self, cx: &mut Context<Self>) {
        self.filter_op = match self.filter_op {
            FilterOp::Contains => FilterOp::Equals,
            FilterOp::Equals => FilterOp::GreaterThan,
            FilterOp::GreaterThan => FilterOp::LessThan,
            FilterOp::LessThan => FilterOp::IsNull,
            FilterOp::IsNull => FilterOp::IsNotNull,
            FilterOp::IsNotNull => FilterOp::Contains,
        };
        cx.notify();
    }

    fn has_active_filter(&self, cx: &gpui_kit::App) -> bool {
        matches!(self.filter_op, FilterOp::IsNull | FilterOp::IsNotNull)
            || !self.filter_input.read(cx).value().trim().is_empty()
    }

    fn reset_view(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.sort = None;
        self.offset = 0;
        self.filter_op = FilterOp::Contains;
        self.filter_input
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.fetch_current_window(window, cx);
    }

    fn toggle_stats(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.stats_open = !self.stats_open;
        if self.stats_open
            && self.col_stats.as_ref().is_none_or(|s| {
                self.source
                    .as_ref()
                    .and_then(|src| src.schema().columns.get(self.selected_col))
                    .is_some_and(|col| col.name != s.column_name)
            })
        {
            self.select_column_stats(self.selected_col, window, cx);
            return;
        }
        cx.notify();
    }
}

impl Render for DataFrameView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let theme = cx.theme().clone();
        let palette = OkurePalette::from_theme(&theme);

        let total_source_rows = self.source.as_ref().map(|s| s.num_rows()).unwrap_or(0);
        let schema_cols = self
            .source
            .as_ref()
            .map(|s| s.schema().columns.clone())
            .unwrap_or_default();
        let col_widths: Vec<f32> = schema_cols.iter().map(column_width_px).collect();

        let filter_col_name: SharedString = schema_cols
            .get(self.filter_col_idx)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "Column".to_string())
            .into();

        let has_filter = self.has_active_filter(cx);
        let show_filter_bar = self.filter_open || has_filter;
        let has_reset = has_filter || self.sort.is_some();

        let total_matching = self
            .window_data
            .as_ref()
            .map(|w| w.total_matching_rows)
            .unwrap_or(0);
        let shown_rows = self
            .window_data
            .as_ref()
            .map(|w| w.rows.clone())
            .unwrap_or_default();
        let shown_count = shown_rows.len();
        let start_row = if shown_count == 0 { 0 } else { self.offset + 1 };
        let end_row = self.offset + shown_count;
        let total_pages = total_matching.div_ceil(PAGE_SIZE).max(1);
        let current_page = (self.offset / PAGE_SIZE) + 1;
        let show_pagination = total_matching > PAGE_SIZE;

        let summary_text = if has_filter {
            format!(
                "{} / {} rows · {} cols",
                format_count(total_matching),
                format_count(total_source_rows),
                schema_cols.len()
            )
        } else {
            format!(
                "{} rows · {} cols",
                format_count(total_source_rows),
                schema_cols.len()
            )
        };

        let needs_value_input = !matches!(self.filter_op, FilterOp::IsNull | FilterOp::IsNotNull);

        v_flex()
            .size_full()
            .bg(theme.background)
            .child(
                // Whisper-quiet editorial toolbar matching Notebook & Canvas
                h_flex()
                    .w_full()
                    .h(rems(2.25))
                    .px_4()
                    .gap(px(4.))
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border.opacity(0.45))
                    .bg(theme.background)
                    .child(
                        h_flex()
                            .gap(px(4.))
                            .items_center()
                            .child(
                                Button::new("df-toggle-filter")
                                    .small()
                                    .ghost()
                                    .icon(IconName::Search)
                                    .label("Filter")
                                    .when(show_filter_bar, |b| {
                                        b.bg(palette.ochre_soft_bg).text_color(palette.ochre_accent)
                                    })
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.filter_open = !this.filter_open;
                                        cx.notify();
                                    })),
                            )
                            .child(
                                Button::new("df-toggle-stats")
                                    .small()
                                    .ghost()
                                    .label("Stats")
                                    .when(self.stats_open, |b| {
                                        b.bg(palette.ochre_soft_bg).text_color(palette.ochre_accent)
                                    })
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.toggle_stats(window, cx);
                                    })),
                            )
                            .when(has_reset, |row| {
                                row.child(
                                    Button::new("df-filter-clear")
                                        .small()
                                        .ghost()
                                        .label("Reset")
                                        .on_click(cx.listener(|this, _, window, cx| {
                                            this.reset_view(window, cx);
                                        })),
                                )
                            }),
                    )
                    .child(
                        h_flex()
                            .gap_2()
                            .items_center()
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(summary_text),
                            )
                            .when(show_pagination, |row| {
                                row.child(div().w(px(1.)).h(px(12.)).bg(theme.border.opacity(0.65)))
                                    .child(
                                        h_flex()
                                            .gap(px(2.))
                                            .items_center()
                                            .child(
                                                Button::new("df-prev")
                                                    .xsmall()
                                                    .ghost()
                                                    .icon(IconName::ChevronLeft)
                                                    .disabled(self.offset == 0)
                                                    .on_click(cx.listener(
                                                        |this, _, window, cx| {
                                                            this.offset = this
                                                                .offset
                                                                .saturating_sub(PAGE_SIZE);
                                                            this.fetch_current_window(window, cx);
                                                        },
                                                    )),
                                            )
                                            .child(
                                                div()
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .px_1()
                                                    .child(format!(
                                                        "{current_page} / {total_pages}"
                                                    )),
                                            )
                                            .child(
                                                Button::new("df-next")
                                                    .xsmall()
                                                    .ghost()
                                                    .icon(IconName::ChevronRight)
                                                    .disabled(
                                                        self.offset + PAGE_SIZE >= total_matching,
                                                    )
                                                    .on_click(cx.listener(
                                                        move |this, _, window, cx| {
                                                            if this.offset + PAGE_SIZE
                                                                < total_matching
                                                            {
                                                                this.offset += PAGE_SIZE;
                                                                this.fetch_current_window(
                                                                    window, cx,
                                                                );
                                                            }
                                                        },
                                                    )),
                                            ),
                                    )
                            }),
                    ),
            )
            .when(show_filter_bar, |col| {
                col.child(
                    // Sleek collapsible filter strip
                    h_flex()
                        .w_full()
                        .h(px(36.))
                        .px_4()
                        .gap_2()
                        .items_center()
                        .border_b_1()
                        .border_color(theme.border.opacity(0.4))
                        .bg(theme.background)
                        .child(
                            Button::new("df-filter-col")
                                .xsmall()
                                .outline()
                                .label(filter_col_name)
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cycle_filter_col(cx);
                                })),
                        )
                        .child(
                            Button::new("df-filter-op")
                                .xsmall()
                                .ghost()
                                .label(filter_op_label(self.filter_op))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.cycle_filter_op(cx);
                                })),
                        )
                        .when(needs_value_input, |row| {
                            row.child(
                                div()
                                    .w(px(220.))
                                    .child(Input::new(&self.filter_input).xsmall()),
                            )
                        })
                        .child(
                            Button::new("df-filter-apply")
                                .xsmall()
                                .ghost()
                                .label("Apply")
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.offset = 0;
                                    this.fetch_current_window(window, cx);
                                })),
                        )
                        .when(shown_count > 0, |row| {
                            row.child(
                                div()
                                    .ml_auto()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(format!(
                                        "{}–{}",
                                        format_count(start_row),
                                        format_count(end_row)
                                    )),
                            )
                        }),
                )
            })
            .when_some(self.error_message.clone(), |col, err| {
                col.child(
                    div()
                        .w_full()
                        .px_4()
                        .py_2()
                        .bg(palette.badge_err_bg)
                        .text_xs()
                        .text_color(palette.badge_err_fg)
                        .child(err),
                )
            })
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(
                        // Borderless airy data table
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .overflow_scrollbar()
                            .when(!schema_cols.is_empty(), |table| {
                                table.child(
                                    h_flex()
                                        .w_full()
                                        .min_w_full()
                                        .h(px(34.))
                                        .px_2()
                                        .items_center()
                                        .border_b_1()
                                        .border_color(theme.border.opacity(0.65))
                                        .bg(theme.background)
                                        .child(
                                            div()
                                                .w(px(52.))
                                                .flex_none()
                                                .px_3()
                                                .text_right()
                                                .font_family(theme.mono_font_family.clone())
                                                .text_xs()
                                                .text_color(theme.muted_foreground.opacity(0.7))
                                                .child("#"),
                                        )
                                        .children(schema_cols.iter().enumerate().map(
                                            |(c_ix, col)| {
                                                let width = col_widths[c_ix];
                                                let is_numeric = is_numeric_type(col.col_type);
                                                let sort_arrow = match self.sort {
                                                    Some(s) if s.column_index == c_ix => {
                                                        match s.direction {
                                                            SortDirection::Asc => Some("↑"),
                                                            SortDirection::Desc => Some("↓"),
                                                        }
                                                    }
                                                    _ => None,
                                                };
                                                let is_inspected =
                                                    self.stats_open && self.selected_col == c_ix;

                                                h_flex()
                                                    .id(("df-col-hdr", c_ix))
                                                    .w(px(width))
                                                    .h_full()
                                                    .flex_none()
                                                    .px_3()
                                                    .gap(px(5.))
                                                    .items_center()
                                                    .when(is_numeric, |r| r.justify_end())
                                                    .when(!is_numeric, |r| r.justify_between())
                                                    .when(is_inspected, |r| {
                                                        r.border_b_2()
                                                            .border_color(palette.ochre_accent)
                                                    })
                                                    .cursor_pointer()
                                                    .hover(|s| s.bg(theme.accent.opacity(0.45)))
                                                    .on_mouse_down(
                                                        MouseButton::Left,
                                                        cx.listener(move |this, _, window, cx| {
                                                            this.selected_col = c_ix;
                                                            if this.stats_open {
                                                                this.select_column_stats(
                                                                    c_ix, window, cx,
                                                                );
                                                            }
                                                            this.toggle_sort(c_ix, window, cx);
                                                        }),
                                                    )
                                                    .child(
                                                        div()
                                                            .text_xs()
                                                            .font_weight(FontWeight::MEDIUM)
                                                            .text_color(theme.foreground)
                                                            .truncate()
                                                            .child(col.name.clone()),
                                                    )
                                                    .child(
                                                        h_flex()
                                                            .gap(px(4.))
                                                            .items_center()
                                                            .flex_none()
                                                            .when_some(sort_arrow, |r, arrow| {
                                                                r.child(
                                                                    div()
                                                                        .text_xs()
                                                                        .text_color(
                                                                            palette.ochre_accent,
                                                                        )
                                                                        .child(arrow),
                                                                )
                                                            })
                                                            .child(
                                                                div()
                                                                    .text_size(px(10.))
                                                                    .text_color(
                                                                        theme
                                                                            .muted_foreground
                                                                            .opacity(0.65),
                                                                    )
                                                                    .child(
                                                                        col.col_type.short_label(),
                                                                    ),
                                                            ),
                                                    )
                                            },
                                        )),
                                )
                            })
                            .when(self.loading && shown_rows.is_empty(), |table| {
                                table.child(
                                    div()
                                        .w_full()
                                        .py_12()
                                        .flex()
                                        .justify_center()
                                        .text_xs()
                                        .text_color(theme.muted_foreground)
                                        .child("Loading dataset..."),
                                )
                            })
                            .when(
                                !self.loading && shown_rows.is_empty() && !schema_cols.is_empty(),
                                |table| {
                                    table.child(
                                        v_flex()
                                            .w_full()
                                            .py_12()
                                            .gap_2()
                                            .items_center()
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .child(if has_filter {
                                                        "No rows match the current filter."
                                                    } else {
                                                        "This file has no rows."
                                                    }),
                                            )
                                            .when(has_filter, |col| {
                                                col.child(
                                                    Button::new("df-empty-reset")
                                                        .small()
                                                        .ghost()
                                                        .label("Clear filter")
                                                        .on_click(cx.listener(
                                                            |this, _, window, cx| {
                                                                this.reset_view(window, cx);
                                                            },
                                                        )),
                                                )
                                            }),
                                    )
                                },
                            )
                            .children(shown_rows.into_iter().enumerate().map(|(r_ix, row)| {
                                h_flex()
                                    .id(("df-row", r_ix))
                                    .w_full()
                                    .min_w_full()
                                    .px_2()
                                    .items_center()
                                    .border_b_1()
                                    .border_color(theme.border.opacity(0.3))
                                    .hover(|s| s.bg(theme.accent.opacity(0.45)))
                                    .child(
                                        div()
                                            .w(px(52.))
                                            .flex_none()
                                            .px_3()
                                            .py(px(7.))
                                            .text_right()
                                            .font_family(theme.mono_font_family.clone())
                                            .text_xs()
                                            .text_color(theme.muted_foreground.opacity(0.6))
                                            .child((row.row_index + 1).to_string()),
                                    )
                                    .children(row.cells.into_iter().enumerate().map(
                                        |(c_ix, cell)| {
                                            let width =
                                                col_widths.get(c_ix).copied().unwrap_or(140.0);
                                            let is_null = matches!(cell, TableCellValue::Null);
                                            let is_numeric = matches!(
                                                cell,
                                                TableCellValue::Int(_) | TableCellValue::Float(_)
                                            );
                                            let is_bool_false =
                                                matches!(cell, TableCellValue::Bool(false));
                                            let is_bool_true =
                                                matches!(cell, TableCellValue::Bool(true));
                                            let display_text = format_cell_display(&cell);
                                            let text_color = if is_null || is_bool_false {
                                                theme.muted_foreground.opacity(0.65)
                                            } else if is_bool_true {
                                                palette.ochre_accent
                                            } else {
                                                theme.foreground
                                            };

                                            div()
                                                .id(("df-cell", r_ix * 1024 + c_ix))
                                                .w(px(width))
                                                .flex_none()
                                                .px_3()
                                                .py(px(7.))
                                                .when(is_numeric, |d| d.text_right())
                                                .font_family(theme.mono_font_family.clone())
                                                .text_xs()
                                                .text_color(text_color)
                                                .truncate()
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, window, cx| {
                                                        this.selected_col = c_ix;
                                                        if this.stats_open {
                                                            this.select_column_stats(
                                                                c_ix, window, cx,
                                                            );
                                                        }
                                                    }),
                                                )
                                                .child(display_text)
                                        },
                                    ))
                            })),
                    )
                    .when(self.stats_open, |split| {
                        split.child(
                            // Optional calm Column Stats drawer
                            v_flex()
                                .w(px(240.))
                                .flex_none()
                                .h_full()
                                .border_l_1()
                                .border_color(theme.border.opacity(0.45))
                                .bg(theme.background)
                                .p_4()
                                .gap_3()
                                .overflow_y_scrollbar()
                                .child(
                                    h_flex()
                                        .w_full()
                                        .justify_between()
                                        .items_center()
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(theme.muted_foreground)
                                                .child("Column stats"),
                                        )
                                        .child(
                                            Button::new("df-stats-close")
                                                .xsmall()
                                                .ghost()
                                                .icon(IconName::Close)
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.stats_open = false;
                                                    cx.notify();
                                                })),
                                        ),
                                )
                                .map(|panel| {
                                    if self.loading && self.col_stats.is_none() {
                                        return panel.child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child("Computing..."),
                                        );
                                    }
                                    let Some(ref stats) = self.col_stats else {
                                        return panel.child(
                                            div()
                                                .text_xs()
                                                .text_color(theme.muted_foreground)
                                                .child("Click a column to inspect"),
                                        );
                                    };
                                    let max_bin = stats
                                        .histogram
                                        .iter()
                                        .map(|b| b.count)
                                        .max()
                                        .unwrap_or(1)
                                        .max(1);

                                    panel
                                        .child(
                                            h_flex()
                                                .gap_2()
                                                .items_baseline()
                                                .child(
                                                    div()
                                                        .text_sm()
                                                        .font_weight(FontWeight::SEMIBOLD)
                                                        .text_color(theme.foreground)
                                                        .truncate()
                                                        .child(stats.column_name.clone()),
                                                )
                                                .child(
                                                    div()
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_size(px(10.))
                                                        .text_color(theme.muted_foreground)
                                                        .child(stats.col_type.short_label()),
                                                ),
                                        )
                                        .child(
                                            v_flex()
                                                .gap(px(6.))
                                                .child(stat_kv(
                                                    "Rows",
                                                    format_count(stats.total_count),
                                                    &theme,
                                                ))
                                                .child(stat_kv(
                                                    "Nulls",
                                                    format_count(stats.null_count),
                                                    &theme,
                                                ))
                                                .when_some(stats.distinct_estimate, |p, d| {
                                                    p.child(stat_kv(
                                                        "Distinct",
                                                        format!("~{}", format_count(d)),
                                                        &theme,
                                                    ))
                                                })
                                                .when_some(stats.min, |p, v| {
                                                    p.child(stat_kv(
                                                        "Min",
                                                        format_number_compact(v),
                                                        &theme,
                                                    ))
                                                })
                                                .when_some(stats.max, |p, v| {
                                                    p.child(stat_kv(
                                                        "Max",
                                                        format_number_compact(v),
                                                        &theme,
                                                    ))
                                                })
                                                .when_some(stats.mean, |p, v| {
                                                    p.child(stat_kv(
                                                        "Mean",
                                                        format_number_compact(v),
                                                        &theme,
                                                    ))
                                                })
                                                .when_some(stats.std_dev, |p, v| {
                                                    p.child(stat_kv(
                                                        "Std dev",
                                                        format_number_compact(v),
                                                        &theme,
                                                    ))
                                                }),
                                        )
                                        .when(!stats.histogram.is_empty(), |p| {
                                            p.child(
                                                v_flex()
                                                    .pt_2()
                                                    .gap(px(6.))
                                                    .border_t_1()
                                                    .border_color(theme.border.opacity(0.4))
                                                    .child(
                                                        div()
                                                            .text_size(px(10.5))
                                                            .text_color(theme.muted_foreground)
                                                            .child("Distribution"),
                                                    )
                                                    .child(
                                                        h_flex()
                                                            .w_full()
                                                            .h(px(64.))
                                                            .gap(px(2.))
                                                            .items_end()
                                                            .children(stats.histogram.iter().map(
                                                                |bin| {
                                                                    let h = ((bin.count as f32
                                                                        / max_bin as f32)
                                                                        * 60.0)
                                                                        .max(2.0);
                                                                    div()
                                                                        .flex_1()
                                                                        .h(px(h))
                                                                        .rounded(px(2.))
                                                                        .bg(palette
                                                                            .ochre_accent
                                                                            .opacity(0.85))
                                                                },
                                                            )),
                                                    ),
                                            )
                                        })
                                }),
                        )
                    }),
            )
    }
}

fn stat_kv(
    key: &str,
    val: String,
    theme: &gpui_kit::component::theme::Theme,
) -> gpui_kit::AnyElement {
    h_flex()
        .w_full()
        .justify_between()
        .text_xs()
        .child(
            div()
                .text_color(theme.muted_foreground)
                .child(key.to_string()),
        )
        .child(
            div()
                .font_family(theme.mono_font_family.clone())
                .text_color(theme.foreground)
                .child(val),
        )
        .into_any_element()
}

fn filter_op_label(op: FilterOp) -> &'static str {
    match op {
        FilterOp::Contains => "contains",
        FilterOp::Equals => "=",
        FilterOp::GreaterThan => ">",
        FilterOp::LessThan => "<",
        FilterOp::IsNull => "is null",
        FilterOp::IsNotNull => "not null",
    }
}

fn is_numeric_type(col_type: ColumnType) -> bool {
    matches!(col_type, ColumnType::Int64 | ColumnType::Float64)
}

fn column_width_px(col: &ColumnSchema) -> f32 {
    let min_for_type = match col.col_type {
        ColumnType::Bool => 84.0,
        ColumnType::Int64 => 112.0,
        ColumnType::Float64 => 128.0,
        ColumnType::Timestamp => 176.0,
        ColumnType::Utf8 => 172.0,
        ColumnType::Null => 96.0,
    };
    let name_px = (col.name.chars().count() as f32) * 7.8 + 56.0;
    name_px.max(min_for_type).clamp(84.0, 260.0)
}

fn format_number_compact(v: f64) -> String {
    if !v.is_finite() {
        return v.to_string();
    }
    if v.abs() >= 1e6 || (v.abs() > 0.0 && v.abs() < 1e-4) {
        return format!("{v:.3e}");
    }
    let s = format!("{v:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn format_cell_display(cell: &TableCellValue) -> String {
    match cell {
        TableCellValue::Null => "—".to_string(),
        TableCellValue::Bool(b) => {
            if *b {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        TableCellValue::Int(i) => i.to_string(),
        TableCellValue::Float(v) => format_number_compact(*v),
        TableCellValue::Text(s) => s.clone(),
    }
}

fn format_count(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (idx, ch) in s.chars().rev().enumerate() {
        if idx > 0 && idx % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn open_table_source(path: &PathBuf) -> Result<LoadedTableData, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let src: Arc<dyn TableSource> = match ext.as_str() {
        "parquet" => Arc::new(ParquetTableSource::open(path).map_err(|e| e.to_string())?),
        "tsv" => Arc::new(
            CsvTableSource::open_with_options(
                path,
                CsvOptions {
                    delimiter: b'\t',
                    ..CsvOptions::default()
                },
            )
            .map_err(|e| e.to_string())?,
        ),
        _ => Arc::new(CsvTableSource::open(path).map_err(|e| e.to_string())?),
    };
    let win = src
        .fetch_window(&TableQuery::window(0, PAGE_SIZE))
        .map_err(|e| e.to_string())?;
    let stats = if !src.schema().is_empty() {
        src.column_stats(0).ok()
    } else {
        None
    };
    Ok(LoadedTableData {
        source: src,
        window: win,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_helpers_keep_values_clean_and_minimal() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(42), "42");
        assert_eq!(format_count(12_500), "12,500");
        assert_eq!(format_count(1_234_567), "1,234,567");

        assert_eq!(format_cell_display(&TableCellValue::Null), "—");
        assert_eq!(format_cell_display(&TableCellValue::Float(12.5)), "12.5");
        assert_eq!(format_cell_display(&TableCellValue::Float(3.0)), "3");
        assert_eq!(
            format_cell_display(&TableCellValue::Float(0.123456)),
            "0.1235"
        );
        assert_eq!(format_cell_display(&TableCellValue::Int(99)), "99");
    }

    #[test]
    fn column_width_scales_with_type_and_header() {
        let bool_col = ColumnSchema {
            name: "ok".to_string(),
            col_type: ColumnType::Bool,
            nullable: false,
        };
        let text_col = ColumnSchema {
            name: "description".to_string(),
            col_type: ColumnType::Utf8,
            nullable: true,
        };
        let long_col = ColumnSchema {
            name: "a_very_long_feature_column_name_for_regression".to_string(),
            col_type: ColumnType::Float64,
            nullable: false,
        };
        assert!(column_width_px(&bool_col) < column_width_px(&text_col));
        assert!((column_width_px(&long_col) - 260.0).abs() < f32::EPSILON);
    }
}
