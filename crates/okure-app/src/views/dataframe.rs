use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::component::button::{Button, ButtonVariants};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::scroll::ScrollableElement;
use gpui_kit::component::{ActiveTheme, Disableable, IconName, Sizable, h_flex, v_flex};
use gpui_kit::{
    AppContext, Context, Entity, EventEmitter, FontWeight, InteractiveElement, IntoElement,
    MouseButton, ParentElement, Render, SharedString, Styled, Subscription, Window, div,
    prelude::FluentBuilder, px,
};
use okure_data::{
    ColumnStats, CsvOptions, CsvTableSource, FilterOp, FilterPredicate, ParquetTableSource,
    SortDirection, SortOrder, TableQuery, TableSource, TableWindow,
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

/// Virtualized CSV/TSV/Parquet data viewer with sorting, filtering, and column stats inspector.
pub struct DataFrameView {
    file_path: PathBuf,
    source: Option<Arc<dyn TableSource>>,
    window_data: Option<TableWindow>,
    offset: usize,
    sort: Option<SortOrder>,
    filter_col_idx: usize,
    filter_op: FilterOp,
    filter_input: Entity<InputState>,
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
        let filter_input = cx
            .new(|cx| InputState::new(window, cx).placeholder("Filter value (Enter to apply)..."));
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
            filter_col_idx: 0,
            filter_op: FilterOp::Contains,
            filter_input,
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
        let filter_col_name: SharedString = schema_cols
            .get(self.filter_col_idx)
            .map(|c| c.name.clone())
            .unwrap_or_else(|| "col".to_string())
            .into();

        let total_matching = self
            .window_data
            .as_ref()
            .map(|w| w.total_matching_rows)
            .unwrap_or(0);
        let shown_count = self.window_data.as_ref().map(|w| w.rows.len()).unwrap_or(0);
        let start_row = if shown_count == 0 { 0 } else { self.offset + 1 };
        let end_row = self.offset + shown_count;

        v_flex()
            .size_full()
            .bg(theme.background)
            .child(
                // Toolbar: Dataset summary, Filter bar, Pagination
                h_flex()
                    .w_full()
                    .h(px(28.))
                    .px_3()
                    .gap_2()
                    .items_center()
                    .justify_between()
                    .border_b_1()
                    .border_color(theme.border)
                    .bg(theme.tab_bar)
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(
                                Button::new("df-filter-col")
                                    .xsmall()
                                    .ghost()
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
                            .child(div().w(px(180.)).child(Input::new(&self.filter_input).xsmall()))
                            .child(
                                Button::new("df-filter-apply")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::Search)
                                    .label("Filter")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.offset = 0;
                                        this.fetch_current_window(window, cx);
                                    })),
                            )
                            .child(
                                Button::new("df-filter-clear")
                                    .xsmall()
                                    .ghost()
                                    .label("Reset")
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.sort = None;
                                        this.offset = 0;
                                        this.filter_input
                                            .update(cx, |s, cx| s.set_value("", window, cx));
                                        this.fetch_current_window(window, cx);
                                    })),
                            ),
                    )
                    .child(
                        h_flex()
                            .gap_1()
                            .items_center()
                            .child(
                                div()
                                    .font_family(theme.mono_font_family.clone())
                                    .text_xs()
                                    .text_color(theme.muted_foreground)
                                    .child(format!(
                                        "{start_row}..{end_row} / {total_matching} ({total_source_rows} total, {} cols)",
                                        schema_cols.len()
                                    )),
                            )
                            .child(
                                Button::new("df-prev")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::ChevronLeft)
                                    .disabled(self.offset == 0)
                                    .on_click(cx.listener(|this, _, window, cx| {
                                        this.offset = this.offset.saturating_sub(PAGE_SIZE);
                                        this.fetch_current_window(window, cx);
                                    })),
                            )
                            .child(
                                Button::new("df-next")
                                    .xsmall()
                                    .ghost()
                                    .icon(IconName::ChevronRight)
                                    .disabled(self.offset + PAGE_SIZE >= total_matching)
                                    .on_click(cx.listener(move |this, _, window, cx| {
                                        if this.offset + PAGE_SIZE < total_matching {
                                            this.offset += PAGE_SIZE;
                                            this.fetch_current_window(window, cx);
                                        }
                                    })),
                            ),
                    ),
            )
            .when_some(self.error_message.clone(), |col, err| {
                col.child(
                    div()
                        .w_full()
                        .p_3()
                        .bg(palette.badge_err_bg)
                        .text_xs()
                        .text_color(palette.badge_err_fg)
                        .child(err),
                )
            })
            .child(
                // Main split: Virtualized table + Column Stats Inspector
                h_flex()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .child(
                        // Table grid
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .overflow_scrollbar()
                            .child(
                                // Header row
                                h_flex()
                                    .w_full()
                                    .border_b_1()
                                    .border_color(theme.border)
                                    .bg(theme.table_head)
                                    .child(
                                        div()
                                            .w(px(64.))
                                            .flex_none()
                                            .px_2()
                                            .py_1()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.table_head_foreground)
                                            .child("#"),
                                    )
                                    .children(schema_cols.iter().enumerate().map(|(c_ix, col)| {
                                        let sort_marker = match self.sort {
                                            Some(s) if s.column_index == c_ix => match s.direction {
                                                SortDirection::Asc => " [asc]",
                                                SortDirection::Desc => " [desc]",
                                            },
                                            _ => "",
                                        };
                                        let is_selected = self.selected_col == c_ix;
                                        h_flex()
                                            .id(("df-col-hdr", c_ix))
                                            .w(px(150.))
                                            .flex_none()
                                            .px_2()
                                            .py_1()
                                            .gap_1()
                                            .items_center()
                                            .justify_between()
                                            .border_l_1()
                                            .border_color(theme.table_row_border)
                                            .bg(if is_selected {
                                                palette.ochre_soft_bg
                                            } else {
                                                theme.table_head
                                            })
                                            .cursor_pointer()
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, _, window, cx| {
                                                    this.select_column_stats(c_ix, window, cx);
                                                    this.toggle_sort(c_ix, window, cx);
                                                }),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_color(theme.foreground)
                                                    .truncate()
                                                    .child(format!("{}{}", col.name, sort_marker)),
                                            )
                                            .child(
                                                div()
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .child(col.col_type.short_label()),
                                            )
                                    })),
                            )
                            .children(
                                self.window_data
                                    .as_ref()
                                    .map(|w| w.rows.clone())
                                    .unwrap_or_default()
                                    .into_iter()
                                    .enumerate()
                                    .map(|(r_ix, row)| {
                                        h_flex()
                                            .w_full()
                                            .border_b_1()
                                            .border_color(theme.table_row_border)
                                            .bg(if r_ix % 2 == 0 {
                                                theme.table
                                            } else {
                                                theme.table_even
                                            })
                                            .child(
                                                div()
                                                    .w(px(64.))
                                                    .flex_none()
                                                    .px_2()
                                                    .py_1()
                                                    .font_family(theme.mono_font_family.clone())
                                                    .text_xs()
                                                    .text_color(theme.muted_foreground)
                                                    .child(row.row_index.to_string()),
                                            )
                                            .children(row.cells.into_iter().enumerate().map(
                                                |(c_ix, cell)| {
                                                    div()
                                                        .id(("df-cell", r_ix * 1024 + c_ix))
                                                        .w(px(150.))
                                                        .flex_none()
                                                        .px_2()
                                                        .py_1()
                                                        .border_l_1()
                                                        .border_color(theme.table_row_border)
                                                        .font_family(theme.mono_font_family.clone())
                                                        .text_xs()
                                                        .text_color(theme.foreground)
                                                        .truncate()
                                                        .on_mouse_down(
                                                            MouseButton::Left,
                                                            cx.listener(move |this, _, window, cx| {
                                                                this.select_column_stats(
                                                                    c_ix, window, cx,
                                                                );
                                                            }),
                                                        )
                                                        .child(cell.to_string())
                                                },
                                            ))
                                    }),
                            ),
                    )
                    .child(
                        // Column stats + 16-bin histogram sidebar
                        v_flex()
                            .w(px(268.))
                            .flex_none()
                            .h_full()
                            .border_l_1()
                            .border_color(theme.border)
                            .bg(theme.sidebar)
                            .p_3()
                            .gap_2()
                            .overflow_y_scrollbar()
                            .child(
                                div()
                                    .pb_1()
                                    .border_b_1()
                                    .border_color(theme.border)
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(theme.muted_foreground)
                                    .child("COLUMN INSPECTOR"),
                            )
                            .map(|panel| {
                                if self.loading && self.col_stats.is_none() {
                                    return panel.child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("Computing stats..."),
                                    );
                                }
                                let Some(ref stats) = self.col_stats else {
                                    return panel.child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.muted_foreground)
                                            .child("Click a column header or cell to inspect"),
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
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(theme.foreground)
                                            .child(format!(
                                                "{} ({})",
                                                stats.column_name,
                                                stats.col_type.short_label()
                                            )),
                                    )
                                    .child(stat_kv("Rows", stats.total_count.to_string(), &theme))
                                    .child(stat_kv("Nulls", stats.null_count.to_string(), &theme))
                                    .when_some(stats.distinct_estimate, |p, d| {
                                        p.child(stat_kv("Distinct (~)", d.to_string(), &theme))
                                    })
                                    .when_some(stats.min, |p, v| {
                                        p.child(stat_kv("Min", format!("{v:.4}"), &theme))
                                    })
                                    .when_some(stats.max, |p, v| {
                                        p.child(stat_kv("Max", format!("{v:.4}"), &theme))
                                    })
                                    .when_some(stats.mean, |p, v| {
                                        p.child(stat_kv("Mean", format!("{v:.4}"), &theme))
                                    })
                                    .when_some(stats.std_dev, |p, v| {
                                        p.child(stat_kv("Std Dev", format!("{v:.4}"), &theme))
                                    })
                                    .when(!stats.histogram.is_empty(), |p| {
                                        p.child(
                                            div()
                                                .pt_2()
                                                .text_xs()
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_color(theme.muted_foreground)
                                                .child("16-Bin Distribution"),
                                        )
                                        .child(
                                            h_flex()
                                                .w_full()
                                                .h(px(72.))
                                                .gap(px(2.))
                                                .items_end()
                                                .p_1()
                                                .rounded(px(6.))
                                                .bg(palette.surface_elevated)
                                                .children(stats.histogram.iter().map(|bin| {
                                                    let h = ((bin.count as f32 / max_bin as f32)
                                                        * 58.0)
                                                        .max(2.0);
                                                    div()
                                                        .flex_1()
                                                        .h(px(h))
                                                        .rounded(px(2.))
                                                        .bg(palette.ochre_accent)
                                                })),
                                        )
                                    })
                            }),
                    ),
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
        FilterOp::Contains => "Contains",
        FilterOp::Equals => "Equals",
        FilterOp::GreaterThan => ">",
        FilterOp::LessThan => "<",
        FilterOp::IsNull => "Is Null",
        FilterOp::IsNotNull => "Not Null",
    }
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
