use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

use arrow_array::{
    Array, BooleanArray, Date32Array, Date64Array, Float32Array, Float64Array, Int8Array,
    Int16Array, Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::DataType;
use okure_core::error::{OkureError, OkureResult};
use okure_core::table::{
    ColumnSchema, ColumnStats, ColumnType, TableCellValue, TableQuery, TableRow, TableSchema,
    TableSource, TableWindow,
};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::table_util::{
    HistogramBuilder, StatsAccumulator, cell_as_f64, compare_cells, matches_filter,
};

#[derive(Debug, Clone, Copy)]
struct RowGroupRange {
    index: usize,
    start_row: usize,
    num_rows: usize,
}

impl RowGroupRange {
    fn end_row(self) -> usize {
        self.start_row.saturating_add(self.num_rows)
    }

    fn intersects(self, start: usize, end: usize) -> bool {
        self.num_rows > 0 && self.start_row < end && self.end_row() > start
    }
}

/// Virtualized Apache Parquet table source using row-group metadata pruning and column projection.
///
/// Opening a Parquet file reads only the Parquet footer metadata (zero row data loaded).
/// Unfiltered/unsorted window queries decode only row groups intersecting `[offset, offset + limit)`.
/// Column statistics use [`ProjectionMask`] to read only the requested column from disk.
#[derive(Debug, Clone)]
pub struct ParquetTableSource {
    path: PathBuf,
    schema: TableSchema,
    num_rows: usize,
    row_groups: Vec<RowGroupRange>,
}

impl ParquetTableSource {
    /// Opens a Parquet file by inspecting only its footer metadata and Arrow schema.
    pub fn open(path: impl AsRef<Path>) -> OkureResult<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| OkureError::Table(format!("Failed to open Parquet metadata: {e}")))?;

        let metadata = builder.metadata();
        let file_meta = metadata.file_metadata();
        let total_rows = usize::try_from(file_meta.num_rows()).map_err(|_| {
            OkureError::Table(format!(
                "Invalid negative Parquet num_rows: {}",
                file_meta.num_rows()
            ))
        })?;

        let mut row_groups = Vec::with_capacity(metadata.num_row_groups());
        let mut start_row = 0usize;
        for (rg_idx, rg) in metadata.row_groups().iter().enumerate() {
            let rg_rows = usize::try_from(rg.num_rows()).map_err(|_| {
                OkureError::Table(format!(
                    "Invalid negative Parquet row group {rg_idx} num_rows: {}",
                    rg.num_rows()
                ))
            })?;
            row_groups.push(RowGroupRange {
                index: rg_idx,
                start_row,
                num_rows: rg_rows,
            });
            start_row = start_row.saturating_add(rg_rows);
        }

        let arrow_schema = builder.schema();
        let columns = arrow_schema
            .fields()
            .iter()
            .map(|field| ColumnSchema {
                name: field.name().clone(),
                col_type: map_arrow_type(field.data_type()),
                nullable: field.is_nullable(),
            })
            .collect();

        Ok(Self {
            path: path_buf,
            schema: TableSchema { columns },
            num_rows: total_rows,
            row_groups,
        })
    }

    /// Backing file path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of Parquet row groups in the file.
    pub fn row_group_count(&self) -> usize {
        self.row_groups.len()
    }

    fn row_group_for_row(&self, row_index: usize) -> Option<usize> {
        self.row_groups
            .binary_search_by(|rg| {
                if row_index < rg.start_row {
                    std::cmp::Ordering::Greater
                } else if row_index >= rg.end_row() {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .ok()
    }

    fn hydrate_rows_by_indices(&self, row_indices: &[usize]) -> OkureResult<Vec<TableRow>> {
        if row_indices.is_empty() {
            return Ok(Vec::new());
        }

        let mut rg_targets: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        let mut needed_rgs: BTreeSet<usize> = BTreeSet::new();
        for (out_pos, &row_idx) in row_indices.iter().enumerate() {
            if let Some(rg_pos) = self.row_group_for_row(row_idx) {
                let rg_id = self.row_groups[rg_pos].index;
                needed_rgs.insert(rg_id);
                rg_targets
                    .entry(rg_id)
                    .or_default()
                    .push((row_idx, out_pos));
            }
        }

        if needed_rgs.is_empty() {
            return Ok(Vec::new());
        }

        let rg_list: Vec<usize> = needed_rgs.into_iter().collect();
        let mut hydrated: Vec<Option<TableRow>> = vec![None; row_indices.len()];

        // Read each needed row group so we always know its exact starting global row index.
        for rg_id in rg_list {
            let Some(mut targets) = rg_targets.remove(&rg_id) else {
                continue;
            };
            targets.sort_unstable_by_key(|&(row_idx, _)| row_idx);

            let rg_start = self.row_groups[rg_id].start_row;
            let rg_file = File::open(&self.path)?;
            let rg_reader = ParquetRecordBatchReaderBuilder::try_new(rg_file)
                .map_err(|e| OkureError::Table(format!("Failed to open Parquet row group: {e}")))?
                .with_row_groups(vec![rg_id])
                .build()
                .map_err(|e| {
                    OkureError::Table(format!("Failed to build Parquet row group reader: {e}"))
                })?;

            let mut cur_row = rg_start;
            let mut cursor = 0usize;
            for batch_res in rg_reader {
                let batch = batch_res.map_err(|e| {
                    OkureError::Table(format!("Failed to decode Parquet batch: {e}"))
                })?;
                let batch_end = cur_row.saturating_add(batch.num_rows());
                while cursor < targets.len() && targets[cursor].0 < batch_end {
                    let (target_row, out_pos) = targets[cursor];
                    if target_row >= cur_row {
                        let local_row = target_row - cur_row;
                        hydrated[out_pos] = Some(TableRow {
                            row_index: target_row,
                            cells: extract_batch_row(&batch, local_row),
                        });
                    }
                    cursor += 1;
                }
                cur_row = batch_end;
                if cursor >= targets.len() {
                    break;
                }
            }
        }

        Ok(hydrated.into_iter().flatten().collect())
    }
}

impl TableSource for ParquetTableSource {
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

        if self.num_rows == 0 {
            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows: 0,
                rows: Vec::new(),
            });
        }

        // Fast path: unfiltered and unsorted row-group pruning.
        if query.filter.is_none() && query.sort.is_none() {
            if query.offset >= self.num_rows || query.limit == 0 {
                return Ok(TableWindow {
                    offset: query.offset,
                    total_matching_rows: self.num_rows,
                    rows: Vec::new(),
                });
            }

            let window_start = query.offset;
            let window_end = query.offset.saturating_add(query.limit).min(self.num_rows);

            let selected_rgs: Vec<RowGroupRange> = self
                .row_groups
                .iter()
                .copied()
                .filter(|rg| rg.intersects(window_start, window_end))
                .collect();

            if selected_rgs.is_empty() {
                return Ok(TableWindow {
                    offset: query.offset,
                    total_matching_rows: self.num_rows,
                    rows: Vec::new(),
                });
            }

            let rg_indices: Vec<usize> = selected_rgs.iter().map(|rg| rg.index).collect();
            let first_rg_start = selected_rgs[0].start_row;

            let file = File::open(&self.path)?;
            let batch_size = query.limit.clamp(256, 8192);
            let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| OkureError::Table(format!("Failed to open Parquet reader: {e}")))?
                .with_row_groups(rg_indices)
                .with_batch_size(batch_size)
                .build()
                .map_err(|e| OkureError::Table(format!("Failed to build Parquet reader: {e}")))?;

            let mut rows = Vec::with_capacity(window_end - window_start);
            let mut cur_row = first_rg_start;

            for batch_res in reader {
                let batch = batch_res
                    .map_err(|e| OkureError::Table(format!("Failed to read Parquet batch: {e}")))?;
                let batch_rows = batch.num_rows();
                let batch_end = cur_row.saturating_add(batch_rows);

                if batch_end > window_start && cur_row < window_end {
                    let local_start = window_start.saturating_sub(cur_row);
                    let local_end = (window_end - cur_row).min(batch_rows);
                    for local_idx in local_start..local_end {
                        rows.push(TableRow {
                            row_index: cur_row + local_idx,
                            cells: extract_batch_row(&batch, local_idx),
                        });
                    }
                }

                cur_row = batch_end;
                if cur_row >= window_end {
                    break;
                }
            }

            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows: self.num_rows,
                rows,
            });
        }

        // Filter-only streaming path (reads full batches sequentially, keeps only [offset, offset + limit)).
        if let Some(ref filter) = query.filter
            && query.sort.is_none()
        {
            let file = File::open(&self.path)?;
            let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| OkureError::Table(format!("Failed to open Parquet reader: {e}")))?
                .build()
                .map_err(|e| OkureError::Table(format!("Failed to build Parquet reader: {e}")))?;

            let mut rows = Vec::with_capacity(query.limit);
            let mut matching = 0usize;
            let mut global_row = 0usize;
            let end_rank = query.offset.saturating_add(query.limit);

            for batch_res in reader {
                let batch = batch_res
                    .map_err(|e| OkureError::Table(format!("Failed to read Parquet batch: {e}")))?;
                let filter_col = batch.column(filter.column_index);
                for local_idx in 0..batch.num_rows() {
                    let cell = extract_cell(filter_col.as_ref(), local_idx);
                    if matches_filter(&cell, filter) {
                        if matching >= query.offset && matching < end_rank {
                            rows.push(TableRow {
                                row_index: global_row,
                                cells: extract_batch_row(&batch, local_idx),
                            });
                        }
                        matching += 1;
                    }
                    global_row += 1;
                }
            }

            return Ok(TableWindow {
                offset: query.offset,
                total_matching_rows: matching,
                rows,
            });
        }

        // Sorted (with optional filter) path using column projection for the key scan,
        // then targeted row-group hydration for only the winning page rows.
        if let Some(sort) = query.sort {
            let file = File::open(&self.path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| OkureError::Table(format!("Failed to open Parquet reader: {e}")))?;

            let mut projected_cols = BTreeSet::new();
            projected_cols.insert(sort.column_index);
            if let Some(ref filter) = query.filter {
                projected_cols.insert(filter.column_index);
            }
            let projected_list: Vec<usize> = projected_cols.iter().copied().collect();
            let sort_proj_pos = projected_list
                .iter()
                .position(|&c| c == sort.column_index)
                .ok_or_else(|| OkureError::Table("Internal sort projection error".to_owned()))?;
            let filter_proj_pos = match query.filter {
                Some(ref f) => Some(
                    projected_list
                        .iter()
                        .position(|&c| c == f.column_index)
                        .ok_or_else(|| {
                            OkureError::Table("Internal filter projection error".to_owned())
                        })?,
                ),
                None => None,
            };

            let mask = ProjectionMask::roots(builder.parquet_schema(), projected_list);
            let reader = builder
                .with_projection(mask)
                .build()
                .map_err(|e| OkureError::Table(format!("Failed to build projected reader: {e}")))?;

            let mut keys: Vec<(usize, TableCellValue)> = Vec::new();
            let mut global_row = 0usize;

            for batch_res in reader {
                let batch = batch_res.map_err(|e| {
                    OkureError::Table(format!("Failed to read projected Parquet batch: {e}"))
                })?;
                let sort_col = batch.column(sort_proj_pos);
                let filter_col = filter_proj_pos.map(|p| batch.column(p));

                for local_idx in 0..batch.num_rows() {
                    let keep = match (&query.filter, &filter_col) {
                        (Some(predicate), Some(col)) => {
                            let cell = extract_cell(col.as_ref(), local_idx);
                            matches_filter(&cell, predicate)
                        }
                        _ => true,
                    };
                    if keep {
                        let key_cell = extract_cell(sort_col.as_ref(), local_idx);
                        keys.push((global_row, key_cell));
                    }
                    global_row += 1;
                }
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
            let rows = self.hydrate_rows_by_indices(&selected_indices)?;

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
        if self.num_rows == 0 {
            return Ok(acc.finish(col_schema.name.clone(), col_schema.col_type, Vec::new()));
        }

        // Pass 1: single-column projection scan for summary statistics.
        {
            let file = File::open(&self.path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file)
                .map_err(|e| OkureError::Table(format!("Failed to open Parquet for stats: {e}")))?;
            let mask = ProjectionMask::roots(builder.parquet_schema(), [col_index]);
            let reader = builder.with_projection(mask).build().map_err(|e| {
                OkureError::Table(format!("Failed to build Parquet stats reader: {e}"))
            })?;

            for batch_res in reader {
                let batch = batch_res.map_err(|e| {
                    OkureError::Table(format!("Failed to read Parquet stats batch: {e}"))
                })?;
                let col = batch.column(0);
                for row_idx in 0..batch.num_rows() {
                    let cell = extract_cell(col.as_ref(), row_idx);
                    acc.push(&cell);
                }
            }
        }

        // Pass 2: single-column projection scan for 16-bin numeric histogram.
        let histogram = if let Some((min, max, _)) = acc.numeric_bounds() {
            let mut hist = HistogramBuilder::new(min, max);
            let file = File::open(&self.path)?;
            let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| {
                OkureError::Table(format!("Failed to open Parquet for histogram: {e}"))
            })?;
            let mask = ProjectionMask::roots(builder.parquet_schema(), [col_index]);
            let reader = builder.with_projection(mask).build().map_err(|e| {
                OkureError::Table(format!("Failed to build Parquet histogram reader: {e}"))
            })?;

            for batch_res in reader {
                let batch = batch_res.map_err(|e| {
                    OkureError::Table(format!("Failed to read Parquet histogram batch: {e}"))
                })?;
                let col = batch.column(0);
                for row_idx in 0..batch.num_rows() {
                    let cell = extract_cell(col.as_ref(), row_idx);
                    if let Some(v) = cell_as_f64(&cell) {
                        hist.push(v);
                    }
                }
            }
            hist.finish()
        } else {
            Vec::new()
        };

        Ok(acc.finish(col_schema.name.clone(), col_schema.col_type, histogram))
    }
}

fn map_arrow_type(dt: &DataType) -> ColumnType {
    match dt {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => ColumnType::Int64,
        DataType::Float16 | DataType::Float32 | DataType::Float64 => ColumnType::Float64,
        DataType::Boolean => ColumnType::Bool,
        DataType::Timestamp(_, _)
        | DataType::Date32
        | DataType::Date64
        | DataType::Time32(_)
        | DataType::Time64(_) => ColumnType::Timestamp,
        DataType::Null => ColumnType::Null,
        _ => ColumnType::Utf8,
    }
}

fn extract_batch_row(batch: &RecordBatch, row_idx: usize) -> Vec<TableCellValue> {
    let mut cells = Vec::with_capacity(batch.num_columns());
    for col_idx in 0..batch.num_columns() {
        cells.push(extract_cell(batch.column(col_idx).as_ref(), row_idx));
    }
    cells
}

fn extract_cell(array: &dyn Array, row_idx: usize) -> TableCellValue {
    if row_idx >= array.len() || array.is_null(row_idx) {
        return TableCellValue::Null;
    }

    match array.data_type() {
        DataType::Boolean => array
            .as_any()
            .downcast_ref::<BooleanArray>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Bool(a.value(row_idx))
            }),
        DataType::Int8 => array
            .as_any()
            .downcast_ref::<Int8Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::Int16 => array
            .as_any()
            .downcast_ref::<Int16Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::Int32 => array
            .as_any()
            .downcast_ref::<Int32Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::Int64 => array
            .as_any()
            .downcast_ref::<Int64Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(a.value(row_idx))
            }),
        DataType::UInt8 => array
            .as_any()
            .downcast_ref::<UInt8Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::UInt16 => array
            .as_any()
            .downcast_ref::<UInt16Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::UInt32 => array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::UInt64 => {
            array
                .as_any()
                .downcast_ref::<UInt64Array>()
                .map_or(TableCellValue::Null, |a| {
                    let v = a.value(row_idx);
                    if let Ok(signed) = i64::try_from(v) {
                        TableCellValue::Int(signed)
                    } else {
                        TableCellValue::Text(v.to_string())
                    }
                })
        }
        DataType::Float32 => array
            .as_any()
            .downcast_ref::<Float32Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Float(f64::from(a.value(row_idx)))
            }),
        DataType::Float64 => array
            .as_any()
            .downcast_ref::<Float64Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Float(a.value(row_idx))
            }),
        DataType::Utf8 => array
            .as_any()
            .downcast_ref::<StringArray>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Text(a.value(row_idx).to_owned())
            }),
        DataType::LargeUtf8 => array
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Text(a.value(row_idx).to_owned())
            }),
        DataType::Utf8View => array
            .as_any()
            .downcast_ref::<StringViewArray>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Text(a.value(row_idx).to_owned())
            }),
        DataType::Date32 => array
            .as_any()
            .downcast_ref::<Date32Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(i64::from(a.value(row_idx)))
            }),
        DataType::Date64 => array
            .as_any()
            .downcast_ref::<Date64Array>()
            .map_or(TableCellValue::Null, |a| {
                TableCellValue::Int(a.value(row_idx))
            }),
        DataType::Timestamp(unit, _) => match unit {
            arrow_schema::TimeUnit::Second => array
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .map_or(TableCellValue::Null, |a| {
                    TableCellValue::Int(a.value(row_idx))
                }),
            arrow_schema::TimeUnit::Millisecond => array
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .map_or(TableCellValue::Null, |a| {
                    TableCellValue::Int(a.value(row_idx))
                }),
            arrow_schema::TimeUnit::Microsecond => array
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .map_or(TableCellValue::Null, |a| {
                    TableCellValue::Int(a.value(row_idx))
                }),
            arrow_schema::TimeUnit::Nanosecond => array
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .map_or(TableCellValue::Null, |a| {
                    TableCellValue::Int(a.value(row_idx))
                }),
        },
        DataType::Null => TableCellValue::Null,
        other => TableCellValue::Text(format!("<{other}>")),
    }
}
