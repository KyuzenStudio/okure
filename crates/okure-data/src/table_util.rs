use std::cmp::Ordering;
use std::collections::HashSet;

use okure_core::table::{
    ColumnStats, ColumnType, FilterOp, FilterPredicate, HistogramBin, SortDirection, TableCellValue,
};

/// Default number of bins for numeric column histograms.
pub(crate) const HISTOGRAM_BINS: usize = 16;

/// Upper cap on tracked distinct hashes to keep memory strictly bounded on multi-million-row tables.
const MAX_DISTINCT_TRACKED: usize = 100_000;

/// Evaluates whether `cell` satisfies `predicate`.
pub(crate) fn matches_filter(cell: &TableCellValue, predicate: &FilterPredicate) -> bool {
    match predicate.op {
        FilterOp::IsNull => matches!(cell, TableCellValue::Null),
        FilterOp::IsNotNull => !matches!(cell, TableCellValue::Null),
        FilterOp::Contains => match cell {
            TableCellValue::Null => false,
            other => {
                let hay = cell_to_raw_string(other).to_lowercase();
                let needle = predicate.value.to_lowercase();
                hay.contains(&needle)
            }
        },
        FilterOp::Equals => match cell {
            TableCellValue::Null => false,
            TableCellValue::Bool(b) => parse_bool_ci(&predicate.value) == Some(*b),
            TableCellValue::Int(i) => {
                if let Ok(target) = predicate.value.trim().parse::<i64>() {
                    *i == target
                } else if let Ok(target) = predicate.value.trim().parse::<f64>() {
                    (*i as f64 - target).abs() <= 1e-9
                } else {
                    false
                }
            }
            TableCellValue::Float(v) => {
                if let Ok(target) = predicate.value.trim().parse::<f64>() {
                    (*v - target).abs() <= 1e-9
                } else {
                    false
                }
            }
            TableCellValue::Text(s) => s.eq_ignore_ascii_case(predicate.value.trim()),
        },
        FilterOp::GreaterThan => compare_cell_to_filter_value(cell, &predicate.value)
            .is_some_and(|ord| ord == Ordering::Greater),
        FilterOp::LessThan => compare_cell_to_filter_value(cell, &predicate.value)
            .is_some_and(|ord| ord == Ordering::Less),
    }
}

fn compare_cell_to_filter_value(cell: &TableCellValue, raw_value: &str) -> Option<Ordering> {
    let trimmed = raw_value.trim();
    match cell {
        TableCellValue::Null => None,
        TableCellValue::Int(i) => {
            if let Ok(target) = trimmed.parse::<i64>() {
                Some(i.cmp(&target))
            } else if let Ok(target) = trimmed.parse::<f64>() {
                Some((*i as f64).total_cmp(&target))
            } else {
                None
            }
        }
        TableCellValue::Float(v) => trimmed.parse::<f64>().ok().map(|t| v.total_cmp(&t)),
        TableCellValue::Bool(b) => parse_bool_ci(trimmed).map(|t| b.cmp(&t)),
        TableCellValue::Text(s) => Some(s.as_str().cmp(trimmed)),
    }
}

/// Compares two [`TableCellValue`]s for sorting. Nulls always sort last.
pub(crate) fn compare_cells(
    a: &TableCellValue,
    b: &TableCellValue,
    direction: SortDirection,
) -> Ordering {
    match (a, b) {
        (TableCellValue::Null, TableCellValue::Null) => Ordering::Equal,
        (TableCellValue::Null, _) => Ordering::Greater,
        (_, TableCellValue::Null) => Ordering::Less,
        _ => {
            let base = match (a, b) {
                (TableCellValue::Int(x), TableCellValue::Int(y)) => x.cmp(y),
                (TableCellValue::Float(x), TableCellValue::Float(y)) => x.total_cmp(y),
                (TableCellValue::Int(x), TableCellValue::Float(y)) => (*x as f64).total_cmp(y),
                (TableCellValue::Float(x), TableCellValue::Int(y)) => x.total_cmp(&(*y as f64)),
                (TableCellValue::Bool(x), TableCellValue::Bool(y)) => x.cmp(y),
                (TableCellValue::Text(x), TableCellValue::Text(y)) => x.cmp(y),
                _ => cell_to_raw_string(a).cmp(&cell_to_raw_string(b)),
            };
            match direction {
                SortDirection::Asc => base,
                SortDirection::Desc => base.reverse(),
            }
        }
    }
}

/// Parses case-insensitive boolean literals (`true`/`false`).
pub(crate) fn parse_bool_ci(s: &str) -> Option<bool> {
    let t = s.trim();
    if t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

/// Converts a cell into a canonical string without display truncation (suitable for filtering/hashing).
pub(crate) fn cell_to_raw_string(cell: &TableCellValue) -> String {
    match cell {
        TableCellValue::Null => String::new(),
        TableCellValue::Bool(b) => b.to_string(),
        TableCellValue::Int(i) => i.to_string(),
        TableCellValue::Float(v) => v.to_string(),
        TableCellValue::Text(s) => s.clone(),
    }
}

/// Extracts a finite `f64` value from numeric cells.
pub(crate) fn cell_as_f64(cell: &TableCellValue) -> Option<f64> {
    match cell {
        TableCellValue::Int(i) => Some(*i as f64),
        TableCellValue::Float(v) if v.is_finite() => Some(*v),
        _ => None,
    }
}

/// Online single-pass streaming accumulator for column descriptive statistics.
pub(crate) struct StatsAccumulator {
    total_count: usize,
    null_count: usize,
    numeric_count: usize,
    min: Option<f64>,
    max: Option<f64>,
    mean: f64,
    m2: f64,
    distinct_hashes: HashSet<u64>,
    distinct_saturated: bool,
}

impl StatsAccumulator {
    pub(crate) fn new() -> Self {
        Self {
            total_count: 0,
            null_count: 0,
            numeric_count: 0,
            min: None,
            max: None,
            mean: 0.0,
            m2: 0.0,
            distinct_hashes: HashSet::new(),
            distinct_saturated: false,
        }
    }

    pub(crate) fn push(&mut self, cell: &TableCellValue) {
        self.total_count += 1;
        if matches!(cell, TableCellValue::Null) {
            self.null_count += 1;
            return;
        }

        if !self.distinct_saturated {
            let h = fnv1a_cell(cell);
            self.distinct_hashes.insert(h);
            if self.distinct_hashes.len() >= MAX_DISTINCT_TRACKED {
                self.distinct_saturated = true;
            }
        }

        if let Some(v) = cell_as_f64(cell) {
            self.numeric_count += 1;
            self.min = Some(match self.min {
                Some(cur) => cur.min(v),
                None => v,
            });
            self.max = Some(match self.max {
                Some(cur) => cur.max(v),
                None => v,
            });
            let n = self.numeric_count as f64;
            let delta = v - self.mean;
            self.mean += delta / n;
            let delta2 = v - self.mean;
            self.m2 += delta * delta2;
        }
    }

    pub(crate) fn numeric_bounds(&self) -> Option<(f64, f64, usize)> {
        match (self.min, self.max) {
            (Some(lo), Some(hi)) if self.numeric_count > 0 => Some((lo, hi, self.numeric_count)),
            _ => None,
        }
    }

    pub(crate) fn finish(
        self,
        column_name: String,
        col_type: ColumnType,
        histogram: Vec<HistogramBin>,
    ) -> ColumnStats {
        let (mean, std_dev) = if self.numeric_count > 0 {
            let variance = (self.m2 / (self.numeric_count as f64)).max(0.0);
            (Some(self.mean), Some(variance.sqrt()))
        } else {
            (None, None)
        };

        ColumnStats {
            column_name,
            col_type,
            total_count: self.total_count,
            null_count: self.null_count,
            min: self.min,
            max: self.max,
            mean,
            std_dev,
            distinct_estimate: Some(self.distinct_hashes.len()),
            histogram,
        }
    }
}

/// Fixed-bin streaming histogram builder.
pub(crate) struct HistogramBuilder {
    min: f64,
    max: f64,
    width: f64,
    counts: [usize; HISTOGRAM_BINS],
}

impl HistogramBuilder {
    pub(crate) fn new(min: f64, max: f64) -> Self {
        let span = max - min;
        let width = if span > 0.0 {
            span / (HISTOGRAM_BINS as f64)
        } else {
            0.0
        };
        Self {
            min,
            max,
            width,
            counts: [0; HISTOGRAM_BINS],
        }
    }

    pub(crate) fn push(&mut self, value: f64) {
        if !value.is_finite() {
            return;
        }
        if self.width <= 0.0 {
            self.counts[0] += 1;
            return;
        }
        let raw_idx = ((value - self.min) / self.width).floor();
        let idx = if raw_idx <= 0.0 {
            0
        } else if raw_idx >= (HISTOGRAM_BINS as f64) {
            HISTOGRAM_BINS - 1
        } else {
            raw_idx as usize
        };
        self.counts[idx] += 1;
    }

    pub(crate) fn finish(self) -> Vec<HistogramBin> {
        if self.width <= 0.0 {
            return vec![HistogramBin {
                low: self.min,
                high: self.max,
                count: self.counts[0],
            }];
        }
        let mut bins = Vec::with_capacity(HISTOGRAM_BINS);
        for (i, &count) in self.counts.iter().enumerate() {
            let low = self.min + (i as f64) * self.width;
            let high = if i + 1 == HISTOGRAM_BINS {
                self.max
            } else {
                self.min + ((i + 1) as f64) * self.width
            };
            bins.push(HistogramBin { low, high, count });
        }
        bins
    }
}

fn fnv1a_cell(cell: &TableCellValue) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    match cell {
        TableCellValue::Null => feed(&[0]),
        TableCellValue::Bool(b) => {
            feed(&[1]);
            feed(&[u8::from(*b)]);
        }
        TableCellValue::Int(i) => {
            feed(&[2]);
            feed(&i.to_le_bytes());
        }
        TableCellValue::Float(v) => {
            feed(&[3]);
            // Normalize -0.0 to 0.0 so distinct hashes match numeric equality.
            let norm = if *v == 0.0 { 0.0f64 } else { *v };
            feed(&norm.to_bits().to_le_bytes());
        }
        TableCellValue::Text(s) => {
            feed(&[4]);
            feed(s.as_bytes());
        }
    }
    hash
}
