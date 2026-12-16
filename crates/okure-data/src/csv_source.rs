use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use csv::{ByteRecord, Position, ReaderBuilder};
use okure_core::error::{OkureError, OkureResult};
use okure_core::table::{
    ColumnSchema, ColumnStats, ColumnType, TableCellValue, TableQuery, TableRow, TableSchema,
    TableSource, TableWindow,
};

use crate::table_util::{
    HistogramBuilder, StatsAccumulator, cell_as_f64, compare_cells, matches_filter, parse_bool_ci,
};

/// Default number of rows between sparse byte-offset index checkpoints.
pub const DEFAULT_CSV_BLOCK_ROWS: usize = 1024;

/// Maximum number of leading rows inspected during automatic schema type inference.
const TYPE_INFER_SAMPLE_ROWS: usize = 2048;

#[derive(Debug, Clone, Copy)]
struct CsvBlockCheckpoint {
    byte: u64,
    line: u64,
    record: u64,
}

impl CsvBlockCheckpoint {
    fn from_position(pos: &Position) -> Self {
        Self {
            byte: pos.byte(),
            line: pos.line(),
            record: pos.record(),
        }
    }

    fn to_position(self) -> Position {
        let mut pos = Position::new();
        pos.set_byte(self.byte);
        pos.set_line(self.line);
        pos.set_record(self.record);
        pos
    }
}

/// Options for opening a [`CsvTableSource`].
#[derive(Debug, Clone, Copy)]
pub struct CsvOptions {
    pub delimiter: u8,
    pub has_headers: bool,
    pub block_rows: usize,
}

impl Default for CsvOptions {
    fn default() -> Self {
        Self {
            delimiter: b',',
            has_headers: true,
            block_rows: DEFAULT_CSV_BLOCK_ROWS,
        }
    }
}

/// Virtualized CSV table source backed by a sparse block byte-offset index.
///
/// Only stores one byte offset per `block_rows` (default 1,024 rows), keeping memory overhead
/// minimal (~24 KB per million rows) while supporting O(1) seek-to-block window pagination.
#[derive(Debug, Clone)]
pub struct CsvTableSource {
    path: PathBuf,
    options: CsvOptions,
    schema: TableSchema,
    num_rows: usize,
    checkpoints: Vec<CsvBlockCheckpoint>,
}

impl CsvTableSource {
    /// Opens a CSV file with default options (comma delimiter, header row, 1,024-row index blocks).
    pub fn open(path: impl AsRef<Path>) -> OkureResult<Self> {
        Self::open_with_options(path, CsvOptions::default())
    }

    /// Opens a CSV file with custom [`CsvOptions`].
    pub fn open_with_options(path: impl AsRef<Path>, options: CsvOptions) -> OkureResult<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let block_rows = options.block_rows.max(1);
        let effective_options = CsvOptions {
            block_rows,
            ..options
        };

        let file = File::open(&path_buf)?;
        let mut reader = ReaderBuilder::new()
            .delimiter(effective_options.delimiter)
            .has_headers(effective_options.has_headers)
            .flexible(true)
            .from_reader(file);

        let mut col_names: Vec<String> = if effective_options.has_headers {
            let headers = reader
                .headers()
                .map_err(|e| OkureError::Table(format!("Failed to read CSV headers: {e}")))?;
            headers
                .iter()
                .enumerate()
                .map(|(idx, name)| {
                    let trimmed = name.trim();
                    if trimmed.is_empty() {
                        format!("column_{idx}")
                    } else {
                        trimmed.to_owned()
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut inferred_types: Vec<InferredCol> =
            col_names.iter().map(|_| InferredCol::default()).collect();

        let mut checkpoints = Vec::new();
        let mut record = ByteRecord::new();
        let mut num_rows = 0usize;

        while reader
            .read_byte_record(&mut record)
            .map_err(|e| OkureError::Table(format!("Failed to scan CSV row {num_rows}: {e}")))?
        {
            if num_rows.is_multiple_of(block_rows)
                && let Some(pos) = record.position()
            {
                checkpoints.push(CsvBlockCheckpoint::from_position(pos));
            }

            if col_names.is_empty() && !record.is_empty() {
                for idx in 0..record.len() {
                    col_names.push(format!("column_{idx}"));
                    inferred_types.push(InferredCol::default());
                }
            } else if record.len() > col_names.len() {
                for idx in col_names.len()..record.len() {
                    col_names.push(format!("column_{idx}"));
                    inferred_types.push(InferredCol::default());
                }
            }

            if num_rows < TYPE_INFER_SAMPLE_ROWS {
                for (col_idx, state) in inferred_types.iter_mut().enumerate() {
                    let raw = record
                        .get(col_idx)
                        .map(|b| String::from_utf8_lossy(b))
                        .unwrap_or_default();
                    state.observe(&raw);
                }
            }

            num_rows += 1;
        }

        let columns = col_names
            .into_iter()
            .zip(inferred_types)
            .map(|(name, inf)| ColumnSchema {
                name,
                col_type: inf.finalize(),
                nullable: inf.nullable,
            })
            .collect();

        Ok(Self {
            path: path_buf,
            options: effective_options,
            schema: TableSchema { columns },
            num_rows,
            checkpoints,
        })
    }

    /// Backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of sparse index checkpoints stored in memory.
    pub fn checkpoint_count(&self) -> usize {
        self.checkpoints.len()
    }

    /// Configured rows per sparse index block.
    pub fn block_rows(&self) -> usize {
        self.options.block_rows
    }

    fn reader_at_checkpoint(&self, checkpoint_idx: usize) -> OkureResult<csv::Reader<File>> {
        let checkpoint = self
            .checkpoints
            .get(checkpoint_idx)
            .copied()
            .ok_or_else(|| {
                OkureError::Table(format!("CSV checkpoint {checkpoint_idx} out of range"))
            })?;
        let file = File::open(&self.path)?;
        let mut reader = ReaderBuilder::new()
            .delimiter(self.options.delimiter)
            .has_headers(false)
            .flexible(true)
            .from_reader(file);
        reader
            .seek(checkpoint.to_position())
            .map_err(|e| OkureError::Table(format!("Failed to seek CSV checkpoint: {e}")))?;
        Ok(reader)
    }

    fn parse_record_cells(&self, record: &ByteRecord) -> Vec<TableCellValue> {
        let mut cells = Vec::with_capacity(self.schema.columns.len());
        for (idx, col) in self.schema.columns.iter().enumerate() {
            let cell = match record.get(idx) {
                Some(bytes) => {
                    let text = String::from_utf8_lossy(bytes);
                    parse_cell_value(&text, col.col_type)
                }
                None => TableCellValue::Null,
            };
            cells.push(cell);
        }
        cells
    }

    fn parse_single_cell(&self, record: &ByteRecord, col_index: usize) -> TableCellValue {
        let col_type = self
            .schema
            .columns
            .get(col_index)
            .map_or(ColumnType::Utf8, |c| c.col_type);
        match record.get(col_index) {
            Some(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                parse_cell_value(&text, col_type)
            }
            None => TableCellValue::Null,
        }
    }

    fn fetch_rows_by_indices(&self, row_indices: &[usize]) -> OkureResult<Vec<TableRow>> {
        if row_indices.is_empty() || self.checkpoints.is_empty() {
            return Ok(Vec::new());
        }

        // Group requested row indices by sparse block so we perform minimal forward seeks.
        let mut by_block: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (out_pos, &row_idx) in row_indices.iter().enumerate() {
            let block_idx = row_idx / self.options.block_rows;
            by_block
                .entry(block_idx)
                .or_default()
                .push((row_idx, out_pos));
        }

        let mut sorted_blocks: Vec<usize> = by_block.keys().copied().collect();
        sorted_blocks.sort_unstable();

        let mut hydrated: Vec<Option<TableRow>> = vec![None; row_indices.len()];
        let mut record = ByteRecord::new();

        for block_idx in sorted_blocks {
            let Some(mut targets) = by_block.remove(&block_idx) else {
                continue;
            };
            targets.sort_unstable_by_key(|&(row_idx, _)| row_idx);

            let mut reader = self.reader_at_checkpoint(block_idx)?;
            let mut cur_row = block_idx * self.options.block_rows;
            let mut target_cursor = 0usize;

            while target_cursor < targets.len() {
                let has_next = reader.read_byte_record(&mut record).map_err(|e| {
                    OkureError::Table(format!("Failed to read CSV row {cur_row}: {e}"))
                })?;
                if !has_next {
                    break;
                }
                while target_cursor < targets.len() && targets[target_cursor].0 == cur_row {
                    let out_pos = targets[target_cursor].1;
                    hydrated[out_pos] = Some(TableRow {
                        row_index: cur_row,
                        cells: self.parse_record_cells(&record),
                    });
                    target_cursor += 1;
                }
                cur_row += 1;
            }
        }

        Ok(hydrated.into_iter().flatten().collect())
    }
}

impl TableSource for CsvTableSource {
    fn num_rows(&self) -> usize {
        self.num_rows
    }

    fn schema(&self) -> &TableSchema {
        &self.schema
    }

    fn fetch_window(&self, query: &TableQuery) -> OkureResult<TableWindow> {
        if let Some(ref filter) = query.filter
            && filter.column_index >= self.schema.len()
        {
            return Err(OkureError::Table(format!(
                "Filter column index {} out of bounds ({} columns)",
                filter.column_index,
                self.schema.len()
            )));
        }
        if let Some(sort) = query.sort
            && sort.column_index >= self.schema.len()
        {
            return Err(OkureError::Table(format!(
                "Sort column index {} out of bounds ({} columns)",
                sort.column_index,
                self.schema.len()
            )));
        }

        if self.num_rows == 0 || self.checkpoints.is_empty() {
            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows: 0,
                rows: Vec::new(),
            });
        }

        // Fast path: unfiltered and unsorted direct sparse-block seek.
        if query.filter.is_none() && query.sort.is_none() {
            if query.offset >= self.num_rows || query.limit == 0 {
                return Ok(TableWindow {
                    offset: query.offset,
                    total_matching_rows: self.num_rows,
                    rows: Vec::new(),
                });
            }

            let block_idx = query.offset / self.options.block_rows;
            let skip_in_block = query.offset % self.options.block_rows;
            let mut reader = self.reader_at_checkpoint(block_idx)?;
            let mut record = ByteRecord::new();

            for _ in 0..skip_in_block {
                if !reader
                    .read_byte_record(&mut record)
                    .map_err(|e| OkureError::Table(format!("Failed to skip CSV row: {e}")))?
                {
                    return Ok(TableWindow {
                        offset: query.offset,
                        total_matching_rows: self.num_rows,
                        rows: Vec::new(),
                    });
                }
            }

            let mut rows = Vec::with_capacity(query.limit.min(self.num_rows - query.offset));
            let mut row_index = query.offset;
            while rows.len() < query.limit {
                if !reader
                    .read_byte_record(&mut record)
                    .map_err(|e| OkureError::Table(format!("Failed to read CSV row: {e}")))?
                {
                    break;
                }
                rows.push(TableRow {
                    row_index,
                    cells: self.parse_record_cells(&record),
                });
                row_index += 1;
            }

            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows: self.num_rows,
                rows,
            });
        }

        // Filter-only streaming path: O(limit) memory.
        if let Some(ref filter) = query.filter
            && query.sort.is_none()
        {
            let mut reader = self.reader_at_checkpoint(0)?;
            let mut record = ByteRecord::new();
            let mut rows = Vec::with_capacity(query.limit);
            let mut matching = 0usize;
            let mut row_index = 0usize;
            let end_rank = query.offset.saturating_add(query.limit);

            while reader
                .read_byte_record(&mut record)
                .map_err(|e| OkureError::Table(format!("Failed to filter CSV: {e}")))?
            {
                let cell = self.parse_single_cell(&record, filter.column_index);
                if matches_filter(&cell, filter) {
                    if matching >= query.offset && matching < end_rank {
                        rows.push(TableRow {
                            row_index,
                            cells: self.parse_record_cells(&record),
                        });
                    }
                    matching += 1;
                }
                row_index += 1;
            }

            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows: matching,
                rows,
            });
        }

        // Sorted (with optional filter) path: collect only (row_index, sort_cell) keys,
        // sort keys, then hydrate only the requested [offset, offset + limit) rows via block seeks.
        if let Some(sort) = query.sort {
            let mut reader = self.reader_at_checkpoint(0)?;
            let mut record = ByteRecord::new();
            let mut keys: Vec<(usize, TableCellValue)> = Vec::new();
            let mut row_index = 0usize;

            while reader
                .read_byte_record(&mut record)
                .map_err(|e| OkureError::Table(format!("Failed to scan CSV for sort: {e}")))?
            {
                let keep = match query.filter {
                    Some(ref filter) => {
                        let cell = self.parse_single_cell(&record, filter.column_index);
                        matches_filter(&cell, filter)
                    }
                    None => true,
                };
                if keep {
                    let key_cell = self.parse_single_cell(&record, sort.column_index);
                    keys.push((row_index, key_cell));
                }
                row_index += 1;
            }

            let total_matching_rows = keys.len();
            keys.sort_by(|(idx_a, val_a), (idx_b, val_b)| {
                compare_cells(val_a, val_b, sort.direction).then_with(|| idx_a.cmp(idx_b))
            });

            if query.offset >= total_matching_rows || query.limit == 0 {
                return Ok(TableWindow {
                    offset: query.offset,
                    total_matching_rows,
                    rows: Vec::new(),
                });
            }

            let end = query
                .offset
                .saturating_add(query.limit)
                .min(total_matching_rows);
            let selected_indices: Vec<usize> = keys[query.offset..end]
                .iter()
                .map(|(idx, _)| *idx)
                .collect();
            let rows = self.fetch_rows_by_indices(&selected_indices)?;

            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows,
                rows,
            });
        }

        Ok(TableWindow {
            offset: query.offset,
            total_matching_rows: self.num_rows,
            rows: Vec::new(),
        })
    }

    fn column_stats(&self, col_index: usize) -> OkureResult<ColumnStats> {
        let col_schema = self.schema.columns.get(col_index).ok_or_else(|| {
            OkureError::Table(format!(
                "Column index {col_index} out of bounds ({} columns)",
                self.schema.len()
            ))
        })?;

        let mut acc = StatsAccumulator::new();
        if self.num_rows == 0 || self.checkpoints.is_empty() {
            return Ok(acc.finish(col_schema.name.clone(), col_schema.col_type, Vec::new()));
        }

        let mut reader = self.reader_at_checkpoint(0)?;
        let mut record = ByteRecord::new();
        while reader
            .read_byte_record(&mut record)
            .map_err(|e| OkureError::Table(format!("Failed to compute CSV column stats: {e}")))?
        {
            let cell = self.parse_single_cell(&record, col_index);
            acc.push(&cell);
        }

        let histogram = if let Some((min, max, _)) = acc.numeric_bounds() {
            let mut hist = HistogramBuilder::new(min, max);
            let mut reader2 = self.reader_at_checkpoint(0)?;
            let mut record2 = ByteRecord::new();
            while reader2.read_byte_record(&mut record2).map_err(|e| {
                OkureError::Table(format!("Failed to compute CSV column histogram: {e}"))
            })? {
                let cell = self.parse_single_cell(&record2, col_index);
                if let Some(v) = cell_as_f64(&cell) {
                    hist.push(v);
                }
            }
            hist.finish()
        } else {
            Vec::new()
        };

        Ok(acc.finish(col_schema.name.clone(), col_schema.col_type, histogram))
    }
}

#[derive(Debug, Default)]
struct InferredCol {
    kind: Option<ColumnType>,
    nullable: bool,
}

impl InferredCol {
    fn observe(&mut self, raw: &str) {
        let trimmed = raw.trim();
        if is_null_literal(trimmed) {
            self.nullable = true;
            return;
        }
        let observed = infer_literal_type(trimmed);
        self.kind = Some(match self.kind {
            None => observed,
            Some(prev) => widen_type(prev, observed),
        });
    }

    fn finalize(&self) -> ColumnType {
        self.kind.unwrap_or(ColumnType::Utf8)
    }
}

fn is_null_literal(trimmed: &str) -> bool {
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("null")
        || trimmed.eq_ignore_ascii_case("na")
        || trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("nan")
        || trimmed.eq_ignore_ascii_case("none")
}

fn infer_literal_type(trimmed: &str) -> ColumnType {
    if parse_bool_ci(trimmed).is_some() {
        ColumnType::Bool
    } else if trimmed.parse::<i64>().is_ok() {
        ColumnType::Int64
    } else if trimmed.parse::<f64>().is_ok_and(f64::is_finite) {
        ColumnType::Float64
    } else {
        ColumnType::Utf8
    }
}

fn widen_type(a: ColumnType, b: ColumnType) -> ColumnType {
    if a == b {
        return a;
    }
    match (a, b) {
        (ColumnType::Int64, ColumnType::Float64) | (ColumnType::Float64, ColumnType::Int64) => {
            ColumnType::Float64
        }
        _ => ColumnType::Utf8,
    }
}

fn parse_cell_value(raw: &str, col_type: ColumnType) -> TableCellValue {
    let trimmed = raw.trim();
    if is_null_literal(trimmed) {
        return TableCellValue::Null;
    }
    match col_type {
        ColumnType::Int64 => {
            if let Ok(v) = trimmed.parse::<i64>() {
                TableCellValue::Int(v)
            } else if let Ok(v) = trimmed.parse::<f64>() {
                TableCellValue::Float(v)
            } else {
                TableCellValue::Text(raw.to_owned())
            }
        }
        ColumnType::Float64 => {
            if let Ok(v) = trimmed.parse::<f64>() {
                TableCellValue::Float(v)
            } else {
                TableCellValue::Text(raw.to_owned())
            }
        }
        ColumnType::Bool => {
            if let Some(b) = parse_bool_ci(trimmed) {
                TableCellValue::Bool(b)
            } else {
                TableCellValue::Text(raw.to_owned())
            }
        }
        ColumnType::Utf8 | ColumnType::Timestamp | ColumnType::Null => {
            TableCellValue::Text(raw.to_owned())
        }
    }
}
