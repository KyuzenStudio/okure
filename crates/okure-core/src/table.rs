use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::OkureResult;

/// Logical column type for virtualized tabular viewing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnType {
    Int64,
    Float64,
    Utf8,
    Bool,
    Timestamp,
    Null,
}

impl ColumnType {
    /// Short badge label for table headers.
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Int64 => "i64",
            Self::Float64 => "f64",
            Self::Utf8 => "str",
            Self::Bool => "bool",
            Self::Timestamp => "time",
            Self::Null => "null",
        }
    }
}

/// Column definition inside a [`TableSchema`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnSchema {
    pub name: String,
    pub col_type: ColumnType,
    pub nullable: bool,
}

/// Schema describing all columns of a [`TableSource`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableSchema {
    pub columns: Vec<ColumnSchema>,
}

impl TableSchema {
    /// Number of columns in this table.
    pub fn len(&self) -> usize {
        self.columns.len()
    }

    /// Whether the schema has no columns.
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }
}

/// Typed cell value returned inside a virtualized [`TableRow`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TableCellValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
}

impl fmt::Display for TableCellValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => write!(f, "null"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(v) => {
                if (v.abs() >= 1e6 || (v.abs() > 0.0 && v.abs() < 1e-4)) && v.is_finite() {
                    write!(f, "{v:.4e}")
                } else {
                    write!(f, "{v:.4}")
                }
            }
            Self::Text(s) => write!(f, "{s}"),
        }
    }
}

/// Single row inside a fetched window, tagged with its 0-based source row index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableRow {
    pub row_index: usize,
    pub cells: Vec<TableCellValue>,
}

/// Sort direction for virtualized table queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SortDirection {
    Asc,
    Desc,
}

/// Column sorting specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SortOrder {
    pub column_index: usize,
    pub direction: SortDirection,
}

/// Filter comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterOp {
    Contains,
    Equals,
    GreaterThan,
    LessThan,
    IsNull,
    IsNotNull,
}

/// Row filter predicate applied to a specific column.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterPredicate {
    pub column_index: usize,
    pub op: FilterOp,
    pub value: String,
}

/// Windowed query parameters for virtualized scrolling over millions of rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableQuery {
    pub offset: usize,
    pub limit: usize,
    pub sort: Option<SortOrder>,
    pub filter: Option<FilterPredicate>,
}

impl TableQuery {
    /// Creates an unfiltered, unsorted window query.
    pub fn window(offset: usize, limit: usize) -> Self {
        Self {
            offset,
            limit,
            sort: None,
            filter: None,
        }
    }
}

/// Result of a virtualized [`TableSource::fetch_window`] call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableWindow {
    pub offset: usize,
    pub total_matching_rows: usize,
    pub rows: Vec<TableRow>,
}

/// Single bin inside a column histogram.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistogramBin {
    pub low: f64,
    pub high: f64,
    pub count: usize,
}

/// Summary statistics for a single column (DataSpell-grade column inspector).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnStats {
    pub column_name: String,
    pub col_type: ColumnType,
    pub total_count: usize,
    pub null_count: usize,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub std_dev: Option<f64>,
    pub distinct_estimate: Option<usize>,
    pub histogram: Vec<HistogramBin>,
}

/// Virtualized tabular data contract supporting multi-million-row CSV/Parquet/DataFrame viewing.
pub trait TableSource: Send + Sync {
    /// Total number of rows in the backing dataset.
    fn num_rows(&self) -> usize;

    /// Schema of the backing dataset.
    fn schema(&self) -> &TableSchema;

    /// Fetches only the requested slice `[offset, offset + limit)` after optional filter & sort.
    fn fetch_window(&self, query: &TableQuery) -> OkureResult<TableWindow>;

    /// Computes summary statistics and optional histogram for `col_index`.
    fn column_stats(&self, col_index: usize) -> OkureResult<ColumnStats>;
}
