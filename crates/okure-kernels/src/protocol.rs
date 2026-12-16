//! Shared Jupyter messaging protocol to [`KernelEvent`] translation helpers.

use jupyter_protocol::media::TabularDataResource;
use jupyter_protocol::{
    ExecutionState, JupyterMessage, JupyterMessageContent, Media, MediaType, ReplyStatus, Stdio,
};
use okure_core::kernel::{KernelEvent, KernelStatus, TablePreviewData};
use serde_json::Value;

/// Maximum number of preview rows extracted from inline table payloads.
const MAX_PREVIEW_ROWS: usize = 200;

/// Maps a Jupyter protocol [`ExecutionState`] onto an Okure [`KernelStatus`].
pub fn map_execution_state(state: &ExecutionState) -> Option<KernelStatus> {
    match state {
        ExecutionState::Starting => Some(KernelStatus::Starting),
        ExecutionState::Idle => Some(KernelStatus::Idle),
        ExecutionState::Busy => Some(KernelStatus::Busy),
        ExecutionState::Restarting | ExecutionState::AutoRestarting => {
            Some(KernelStatus::Restarting)
        }
        ExecutionState::Dead | ExecutionState::Terminating => Some(KernelStatus::Dead),
        ExecutionState::Unknown | ExecutionState::Other(_) => None,
    }
}

/// Converts a single [`JupyterMessage`] into zero or more [`KernelEvent`] items.
///
/// `already_emitted_error` prevents duplicate [`KernelEvent::Error`] messages when
/// both IOPub (`error`) and Shell (`execute_reply` with `status = "error"`) report
/// the same exception.
pub fn map_jupyter_message_to_events(
    msg: &JupyterMessage,
    already_emitted_error: bool,
) -> Vec<KernelEvent> {
    let mut events = Vec::new();

    match &msg.content {
        JupyterMessageContent::StreamContent(stream) => match stream.name {
            Stdio::Stdout => events.push(KernelEvent::Stdout(stream.text.clone())),
            Stdio::Stderr => events.push(KernelEvent::Stderr(stream.text.clone())),
        },
        JupyterMessageContent::DisplayData(dd) => {
            if let Some(ev) = map_media_bundle(&dd.data) {
                events.push(ev);
            }
        }
        JupyterMessageContent::UpdateDisplayData(udd) => {
            if let Some(ev) = map_media_bundle(&udd.data) {
                events.push(ev);
            }
        }
        JupyterMessageContent::ExecuteResult(res) => {
            let count = res.execution_count.value();
            if count > 0 {
                events.push(KernelEvent::ExecutionCount(count as u32));
            }
            if let Some(ev) = map_media_bundle(&res.data) {
                events.push(ev);
            }
        }
        JupyterMessageContent::ExecuteInput(inp) => {
            let count = inp.execution_count.value();
            if count > 0 {
                events.push(KernelEvent::ExecutionCount(count as u32));
            }
        }
        JupyterMessageContent::ErrorOutput(err) => {
            events.push(KernelEvent::Error {
                ename: err.ename.clone(),
                evalue: err.evalue.clone(),
                traceback: err.traceback.clone(),
            });
        }
        JupyterMessageContent::Status(status) => {
            if let Some(mapped) = map_execution_state(&status.execution_state) {
                events.push(KernelEvent::Status(mapped));
            }
        }
        JupyterMessageContent::ExecuteReply(reply) => {
            let count = reply.execution_count.value();
            if count > 0 {
                events.push(KernelEvent::ExecutionCount(count as u32));
            }
            if reply.status == ReplyStatus::Error
                && !already_emitted_error
                && let Some(err) = &reply.error
            {
                events.push(KernelEvent::Error {
                    ename: err.ename.clone(),
                    evalue: err.evalue.clone(),
                    traceback: err.traceback.clone(),
                });
            }
        }
        _ => {}
    }

    events
}

/// Selects the best representation from a Jupyter MIME [`Media`] bundle for Okure's
/// zero-WebView native UI:
///
/// 1. `application/vnd.dataresource+json` -> [`KernelEvent::TablePreview`]
/// 2. `image/png`, `image/svg+xml`, `image/jpeg`, `image/gif` -> [`KernelEvent::DisplayData`]
/// 3. `text/markdown` -> [`KernelEvent::DisplayData`]
/// 4. `text/html` -> [`KernelEvent::TablePreview`] if an HTML `<table>` is detected,
///    otherwise [`KernelEvent::DisplayData`] (`text/html` fallback)
/// 5. `text/latex`, `application/json`, `text/plain`, or other MIME fallback.
pub fn map_media_bundle(media: &Media) -> Option<KernelEvent> {
    let richest = media.richest(|mt| match mt {
        MediaType::DataTable(_) => 100,
        MediaType::Png(_) => 90,
        MediaType::Svg(_) => 85,
        MediaType::Jpeg(_) => 80,
        MediaType::Gif(_) => 75,
        MediaType::Markdown(_) => 60,
        MediaType::Html(_) => 50,
        MediaType::Latex(_) => 40,
        MediaType::Json(_) => 30,
        MediaType::Plain(_) => 10,
        MediaType::Other(_) => 5,
        _ => 1,
    })?;

    match richest {
        MediaType::DataTable(dt) => Some(KernelEvent::TablePreview(datatable_to_preview(dt))),
        MediaType::Png(data) => Some(KernelEvent::DisplayData {
            mime: "image/png".to_string(),
            data: data.clone(),
        }),
        MediaType::Svg(data) => Some(KernelEvent::DisplayData {
            mime: "image/svg+xml".to_string(),
            data: data.clone(),
        }),
        MediaType::Jpeg(data) => Some(KernelEvent::DisplayData {
            mime: "image/jpeg".to_string(),
            data: data.clone(),
        }),
        MediaType::Gif(data) => Some(KernelEvent::DisplayData {
            mime: "image/gif".to_string(),
            data: data.clone(),
        }),
        MediaType::Markdown(data) => Some(KernelEvent::DisplayData {
            mime: "text/markdown".to_string(),
            data: data.clone(),
        }),
        MediaType::Html(html) => {
            if let Some(table) = try_parse_html_table(html) {
                Some(KernelEvent::TablePreview(table))
            } else {
                Some(KernelEvent::DisplayData {
                    mime: "text/html".to_string(),
                    data: html.clone(),
                })
            }
        }
        MediaType::Latex(data) => Some(KernelEvent::DisplayData {
            mime: "text/latex".to_string(),
            data: data.clone(),
        }),
        MediaType::Json(val) => Some(KernelEvent::DisplayData {
            mime: "application/json".to_string(),
            data: val.to_string(),
        }),
        MediaType::Plain(text) => Some(KernelEvent::DisplayData {
            mime: "text/plain".to_string(),
            data: text.clone(),
        }),
        MediaType::Other((mime, val)) => Some(KernelEvent::DisplayData {
            mime: mime.clone(),
            data: value_to_display_string(val),
        }),
        other => Some(KernelEvent::DisplayData {
            mime: other.mime_type().to_string(),
            data: serde_json::to_string(other).unwrap_or_default(),
        }),
    }
}

/// Converts a Frictionless [`TabularDataResource`] into an Okure [`TablePreviewData`].
pub fn datatable_to_preview(table: &TabularDataResource) -> TablePreviewData {
    let columns: Vec<String> = table.schema.fields.iter().map(|f| f.name.clone()).collect();

    let raw_rows = table.data.as_deref().unwrap_or(&[]);
    let total_rows = Some(raw_rows.len());
    let mut rows = Vec::with_capacity(raw_rows.len().min(MAX_PREVIEW_ROWS));

    for row_val in raw_rows.iter().take(MAX_PREVIEW_ROWS) {
        if let Some(obj) = row_val.as_object() {
            let row = columns
                .iter()
                .map(|col| {
                    obj.get(col)
                        .map(value_to_display_string)
                        .unwrap_or_default()
                })
                .collect();
            rows.push(row);
        } else if let Some(arr) = row_val.as_array() {
            let row = arr.iter().map(value_to_display_string).collect();
            rows.push(row);
        }
    }

    TablePreviewData {
        columns,
        rows,
        total_rows,
    }
}

/// Attempts to extract a lightweight [`TablePreviewData`] from an HTML `<table>`
/// (such as pandas `DataFrame._repr_html_()`).
pub fn try_parse_html_table(html: &str) -> Option<TablePreviewData> {
    let lower = html.to_ascii_lowercase();
    let table_start = lower.find("<table")?;
    let table_end = lower[table_start..].find("</table>")? + table_start + 8;
    let table_html = &html[table_start..table_end];
    let table_lower = &lower[table_start..table_end];

    let mut columns: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut cursor = 0;

    while let Some(rel_tr) = table_lower[cursor..].find("<tr") {
        let tr_start = cursor + rel_tr;
        let Some(rel_end) = table_lower[tr_start..].find("</tr>") else {
            break;
        };
        let row_slice = &table_html[tr_start..tr_start + rel_end];
        let th_cells = extract_tag_cells(row_slice, "th");
        let td_cells = extract_tag_cells(row_slice, "td");

        if columns.is_empty() && !th_cells.is_empty() && td_cells.is_empty() {
            columns = th_cells;
        } else if !td_cells.is_empty() {
            let mut row = Vec::with_capacity(th_cells.len() + td_cells.len());
            // Preserve pandas row-index `<th>` cell when the header also has an index column.
            if !th_cells.is_empty() && columns.len() == th_cells.len() + td_cells.len() {
                row.extend(th_cells);
            }
            row.extend(td_cells);
            if rows.len() < MAX_PREVIEW_ROWS {
                rows.push(row);
            }
        }

        cursor = tr_start + rel_end + 5;
    }

    if columns.is_empty() && rows.is_empty() {
        return None;
    }
    if columns.is_empty()
        && let Some(first_row) = rows.first()
    {
        columns = (0..first_row.len()).map(|i| format!("col_{i}")).collect();
    }

    let total_rows = Some(rows.len());
    Some(TablePreviewData {
        columns,
        rows,
        total_rows,
    })
}

/// Extracts whether a received [`JupyterMessage`] belongs to a given parent request `msg_id`.
pub fn matches_parent_msg_id(msg: &JupyterMessage, parent_msg_id: &str) -> bool {
    msg.parent_header
        .as_ref()
        .is_some_and(|hdr| hdr.msg_id == parent_msg_id)
}

fn extract_tag_cells(row_html: &str, tag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let lower = row_html.to_ascii_lowercase();
    let open_pat = format!("<{tag}");
    let close_pat = format!("</{tag}>");
    let mut cursor = 0;

    while let Some(rel_open) = lower[cursor..].find(&open_pat) {
        let pos = cursor + rel_open;
        let after_tag = pos + open_pat.len();
        if let Some(next_byte) = lower.as_bytes().get(after_tag)
            && !matches!(next_byte, b'>' | b' ' | b'\t' | b'\n' | b'\r')
        {
            cursor = after_tag;
            continue;
        }
        let Some(rel_gt) = lower[pos..].find('>') else {
            break;
        };
        let content_start = pos + rel_gt + 1;
        let Some(rel_close) = lower[content_start..].find(&close_pat) else {
            break;
        };
        let raw = &row_html[content_start..content_start + rel_close];
        out.push(clean_html_text(raw));
        cursor = content_start + rel_close + close_pat.len();
    }

    out
}

fn clean_html_text(raw: &str) -> String {
    let mut stripped = String::with_capacity(raw.len());
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => stripped.push(ch),
            _ => {}
        }
    }
    stripped
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn value_to_display_string(val: &Value) -> String {
    match val {
        Value::Null => "null".to_string(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jupyter_protocol::media::datatable::{FieldType, TableSchema, TableSchemaField};
    use jupyter_protocol::{
        DisplayData, ErrorOutput, ExecuteReply, ExecuteResult, ExecutionCount, ReplyError, Status,
        StreamContent,
    };
    use serde_json::json;

    #[test]
    fn maps_stream_error_and_status_messages() {
        let out_msg: JupyterMessage = StreamContent::stdout("hello\n").into();
        assert_eq!(
            map_jupyter_message_to_events(&out_msg, false),
            vec![KernelEvent::Stdout("hello\n".to_string())]
        );

        let err_stream: JupyterMessage = StreamContent::stderr("warn\n").into();
        assert_eq!(
            map_jupyter_message_to_events(&err_stream, false),
            vec![KernelEvent::Stderr("warn\n".to_string())]
        );

        let status_msg: JupyterMessage = Status::busy().into();
        assert_eq!(
            map_jupyter_message_to_events(&status_msg, false),
            vec![KernelEvent::Status(KernelStatus::Busy)]
        );

        let error_msg: JupyterMessage = ErrorOutput {
            ename: "ValueError".to_string(),
            evalue: "bad shape".to_string(),
            traceback: vec!["line 1".to_string()],
        }
        .into();
        assert_eq!(
            map_jupyter_message_to_events(&error_msg, false),
            vec![KernelEvent::Error {
                ename: "ValueError".to_string(),
                evalue: "bad shape".to_string(),
                traceback: vec!["line 1".to_string()],
            }]
        );
    }

    #[test]
    fn maps_png_svg_markdown_html_fallback_and_tables() {
        let png_bundle = DisplayData::new(Media::new(vec![
            MediaType::Plain("<Figure>".to_string()),
            MediaType::Png("iVBORw0KGgo=".to_string()),
        ]));
        let png_msg: JupyterMessage = png_bundle.into();
        assert_eq!(
            map_jupyter_message_to_events(&png_msg, false),
            vec![KernelEvent::DisplayData {
                mime: "image/png".to_string(),
                data: "iVBORw0KGgo=".to_string(),
            }]
        );

        let svg_msg: JupyterMessage = DisplayData::new(Media::new(vec![
            MediaType::Plain("<SVG>".to_string()),
            MediaType::Svg("<svg/>".to_string()),
        ]))
        .into();
        assert_eq!(
            map_jupyter_message_to_events(&svg_msg, false),
            vec![KernelEvent::DisplayData {
                mime: "image/svg+xml".to_string(),
                data: "<svg/>".to_string(),
            }]
        );

        let md_msg: JupyterMessage = DisplayData::new(Media::new(vec![MediaType::Markdown(
            "**bold**".to_string(),
        )]))
        .into();
        assert_eq!(
            map_jupyter_message_to_events(&md_msg, false),
            vec![KernelEvent::DisplayData {
                mime: "text/markdown".to_string(),
                data: "**bold**".to_string(),
            }]
        );

        let html_fallback_msg: JupyterMessage =
            DisplayData::new(Media::new(vec![MediaType::Html(
                "<div>hi</div>".to_string(),
            )]))
            .into();
        assert_eq!(
            map_jupyter_message_to_events(&html_fallback_msg, false),
            vec![KernelEvent::DisplayData {
                mime: "text/html".to_string(),
                data: "<div>hi</div>".to_string(),
            }]
        );

        let html_table_msg: JupyterMessage = ExecuteResult::new(
            ExecutionCount::new(3),
            Media::new(vec![MediaType::Html(
                "<table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td>2</td></tr></tbody></table>".to_string(),
            )]),
        )
        .into();
        let events = map_jupyter_message_to_events(&html_table_msg, false);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], KernelEvent::ExecutionCount(3));
        assert_eq!(
            events[1],
            KernelEvent::TablePreview(TablePreviewData {
                columns: vec!["a".to_string(), "b".to_string()],
                rows: vec![vec!["1".to_string(), "2".to_string()]],
                total_rows: Some(1),
            })
        );
    }

    #[test]
    fn maps_frictionless_datatable_and_deduplicates_reply_errors() {
        let dt = TabularDataResource {
            data: Some(vec![
                json!({"epoch": 1, "loss": 0.42}),
                json!({"epoch": 2, "loss": 0.19}),
            ]),
            schema: TableSchema {
                fields: vec![
                    TableSchemaField {
                        name: "epoch".to_string(),
                        field_type: FieldType::Integer,
                        ..Default::default()
                    },
                    TableSchemaField {
                        name: "loss".to_string(),
                        field_type: FieldType::Number,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
            ..Default::default()
        };
        let msg: JupyterMessage =
            DisplayData::new(Media::new(vec![MediaType::DataTable(Box::new(dt))])).into();
        assert_eq!(
            map_jupyter_message_to_events(&msg, false),
            vec![KernelEvent::TablePreview(TablePreviewData {
                columns: vec!["epoch".to_string(), "loss".to_string()],
                rows: vec![
                    vec!["1".to_string(), "0.42".to_string()],
                    vec!["2".to_string(), "0.19".to_string()],
                ],
                total_rows: Some(2),
            })]
        );

        let reply_err: JupyterMessage = ExecuteReply {
            status: ReplyStatus::Error,
            execution_count: ExecutionCount::new(4),
            error: Some(Box::new(ReplyError {
                ename: "RuntimeError".to_string(),
                evalue: "boom".to_string(),
                traceback: vec![],
            })),
            ..Default::default()
        }
        .into();

        // When IOPub already emitted the error, only ExecutionCount is emitted.
        assert_eq!(
            map_jupyter_message_to_events(&reply_err, true),
            vec![KernelEvent::ExecutionCount(4)]
        );
        // Otherwise the reply error is forwarded.
        assert_eq!(map_jupyter_message_to_events(&reply_err, false).len(), 2);
    }
}
