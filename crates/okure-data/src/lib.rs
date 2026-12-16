#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! Virtualized CSV/Parquet table engine, `.dit`/`.gguf`/`.safetensors` model inspector,
//! local LLM playground bridge, and hardware telemetry for Okure.

pub mod csv_source;
pub mod inspector;
pub mod llm_playground;
pub mod parquet_source;
mod table_util;
pub mod telemetry;

pub use csv_source::{CsvOptions, CsvTableSource, DEFAULT_CSV_BLOCK_ROWS};
pub use inspector::{
    DitInspection, FeatureWeight, GgufInspection, ModelDetails, ModelFormat, ModelInspection,
    QuantBreakdown, SafeTensorsInspection, TensorSummary, inspect_model,
};
pub use llm_playground::{GenerationConfig, LlmLoadOptions, LlmStreamEvent, LocalLlmSession};
pub use okure_core::table::{
    ColumnSchema, ColumnStats, ColumnType, FilterOp, FilterPredicate, HistogramBin, SortDirection,
    SortOrder, TableCellValue, TableQuery, TableRow, TableSchema, TableSource, TableWindow,
};
pub use parquet_source::ParquetTableSource;
pub use telemetry::{HardwareTelemetryProbe, TelemetrySnapshot};

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::{BufWriter, Write};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use arrow_array::{BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use ochreml::decision_tree::DecisionTreeRegressor;
    use ochreml::device::DeviceType;
    use ochreml::dit_io::append_omfn_trailer;
    use ochreml::matrix::Matrix;
    use ochreml::nn::attention::{KVCacheDType, RopeScaling};
    use ochreml::nn::dtype::DType;
    use ochreml::nn::gguf::{GgufValue, write_gguf_v3};
    use ochreml::nn::quant::{QuantType, QuantizedMatrix};
    use ochreml::nn::safetensors::write_safetensors;
    use ochreml::nn::transformer::{CausalLM, CausalLMConfig};
    use ochreml::ridge::Ridge;
    use parquet::arrow::ArrowWriter;
    use parquet::basic::{Compression, ZstdLevel};
    use parquet::file::properties::WriterProperties;

    use super::*;

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_file_path(label: &str, ext: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "okure_data_{label}_{}_{nanos}_{seq}.{ext}",
            std::process::id()
        ))
    }

    #[test]
    fn test_csv_10k_virtualized_pagination_filter_sort_and_stats() {
        let path = temp_file_path("big_csv", "csv");
        let total_rows = 12_500usize;

        {
            let file = File::create(&path).unwrap();
            let mut w = BufWriter::new(file);
            writeln!(w, "id,score,active,label").unwrap();
            for i in 0..total_rows {
                let score_str = if i % 100 == 0 {
                    String::new()
                } else {
                    format!("{:.3}", (i as f64) * 0.5)
                };
                let active = if i % 2 == 0 { "true" } else { "false" };
                let bucket = i % 5;
                writeln!(w, "{i},{score_str},{active},group_{bucket}").unwrap();
            }
            w.flush().unwrap();
        }

        let src = CsvTableSource::open(&path).unwrap();
        assert_eq!(src.num_rows(), total_rows);
        assert_eq!(
            src.checkpoint_count(),
            total_rows.div_ceil(DEFAULT_CSV_BLOCK_ROWS)
        );
        assert_eq!(src.schema().len(), 4);
        assert_eq!(src.schema().columns[0].col_type, ColumnType::Int64);
        assert_eq!(src.schema().columns[1].col_type, ColumnType::Float64);
        assert!(src.schema().columns[1].nullable);
        assert_eq!(src.schema().columns[2].col_type, ColumnType::Bool);
        assert_eq!(src.schema().columns[3].col_type, ColumnType::Utf8);

        // Deep virtualized window seek across sparse block boundary (block 9 -> row 9,995..10,045)
        let win = src.fetch_window(&TableQuery::window(9_995, 50)).unwrap();
        assert_eq!(win.offset, 9_995);
        assert_eq!(win.total_matching_rows, total_rows);
        assert_eq!(win.rows.len(), 50);
        assert_eq!(win.rows[0].row_index, 9_995);
        assert_eq!(win.rows[0].cells[0], TableCellValue::Int(9_995));
        assert_eq!(win.rows[49].row_index, 10_044);
        assert_eq!(win.rows[49].cells[0], TableCellValue::Int(10_044));

        // Filter: active == true AND label contains group_3? Test filter + descending sort.
        let filtered_sorted = src
            .fetch_window(&TableQuery {
                offset: 0,
                limit: 10,
                sort: Some(SortOrder {
                    column_index: 0,
                    direction: SortDirection::Desc,
                }),
                filter: Some(FilterPredicate {
                    column_index: 3,
                    op: FilterOp::Equals,
                    value: "group_3".to_owned(),
                }),
            })
            .unwrap();
        assert_eq!(filtered_sorted.total_matching_rows, total_rows / 5);
        assert_eq!(filtered_sorted.rows.len(), 10);
        // Largest i < 12_500 with i % 5 == 3 is 12_498.
        assert_eq!(
            filtered_sorted.rows[0].cells[0],
            TableCellValue::Int(12_498)
        );
        assert_eq!(
            filtered_sorted.rows[1].cells[0],
            TableCellValue::Int(12_493)
        );

        // Filter: IsNull on score column (every 100th row => 125 nulls).
        let null_win = src
            .fetch_window(&TableQuery {
                offset: 5,
                limit: 10,
                sort: None,
                filter: Some(FilterPredicate {
                    column_index: 1,
                    op: FilterOp::IsNull,
                    value: String::new(),
                }),
            })
            .unwrap();
        assert_eq!(null_win.total_matching_rows, 125);
        assert_eq!(null_win.rows.len(), 10);
        assert_eq!(null_win.rows[0].row_index, 500);
        assert_eq!(null_win.rows[0].cells[1], TableCellValue::Null);

        // Column stats + 16-bin histogram on score column.
        let stats = src.column_stats(1).unwrap();
        assert_eq!(stats.column_name, "score");
        assert_eq!(stats.total_count, total_rows);
        assert_eq!(stats.null_count, 125);
        assert_eq!(stats.histogram.len(), 16);
        let hist_sum: usize = stats.histogram.iter().map(|b| b.count).sum();
        assert_eq!(hist_sum, total_rows - 125);
        assert!(stats.min.unwrap() > 0.0);
        assert!(stats.max.unwrap() > 6_200.0);
        assert!(stats.mean.unwrap() > 3_000.0);
        assert!(stats.std_dev.unwrap() > 1_000.0);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_parquet_zstd_virtualized_row_group_pagination_and_stats() {
        let path = temp_file_path("zstd_table", "parquet");
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("metric", DataType::Float64, true),
            Field::new("flag", DataType::Boolean, false),
            Field::new("tag", DataType::Utf8, false),
        ]));

        let props = WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .set_max_row_group_row_count(Some(1_000))
            .build();

        let total_rows = 5_000usize;
        {
            let file = File::create(&path).unwrap();
            let mut writer = ArrowWriter::try_new(file, schema.clone(), Some(props)).unwrap();
            for chunk in 0..5 {
                let start = chunk * 1_000;
                let ids: Vec<i64> = (start..start + 1_000).map(|i| i as i64).collect();
                let metrics: Vec<Option<f64>> = (start..start + 1_000)
                    .map(|i| {
                        if i % 50 == 0 {
                            None
                        } else {
                            Some((i as f64) * 1.25)
                        }
                    })
                    .collect();
                let flags: Vec<bool> = (start..start + 1_000).map(|i| i % 3 == 0).collect();
                let tags: Vec<String> = (start..start + 1_000)
                    .map(|i| format!("cat_{}", i % 4))
                    .collect();

                let batch = RecordBatch::try_new(
                    schema.clone(),
                    vec![
                        Arc::new(Int64Array::from(ids)),
                        Arc::new(Float64Array::from(metrics)),
                        Arc::new(BooleanArray::from(flags)),
                        Arc::new(StringArray::from(tags)),
                    ],
                )
                .unwrap();
                writer.write(&batch).unwrap();
                writer.flush().unwrap();
            }
            writer.close().unwrap();
        }

        let src = ParquetTableSource::open(&path).unwrap();
        assert_eq!(src.num_rows(), total_rows);
        assert!(src.row_group_count() >= 5);
        assert_eq!(src.schema().columns[0].col_type, ColumnType::Int64);
        assert_eq!(src.schema().columns[1].col_type, ColumnType::Float64);
        assert_eq!(src.schema().columns[2].col_type, ColumnType::Bool);
        assert_eq!(src.schema().columns[3].col_type, ColumnType::Utf8);

        // Fetch window spanning across row groups 2 and 3 (rows 2,980..3,020).
        let win = src.fetch_window(&TableQuery::window(2_980, 40)).unwrap();
        assert_eq!(win.total_matching_rows, total_rows);
        assert_eq!(win.rows.len(), 40);
        assert_eq!(win.rows[0].row_index, 2_980);
        assert_eq!(win.rows[0].cells[0], TableCellValue::Int(2_980));
        assert_eq!(win.rows[39].row_index, 3_019);
        assert_eq!(win.rows[39].cells[0], TableCellValue::Int(3_019));

        // Filter + Sort on Parquet (tag == cat_2 AND id > 4_000, sorted Desc by id).
        let q = TableQuery {
            offset: 0,
            limit: 5,
            sort: Some(SortOrder {
                column_index: 0,
                direction: SortDirection::Desc,
            }),
            filter: Some(FilterPredicate {
                column_index: 3,
                op: FilterOp::Equals,
                value: "cat_2".to_owned(),
            }),
        };
        let sorted_win = src.fetch_window(&q).unwrap();
        assert_eq!(sorted_win.total_matching_rows, 1_250);
        assert_eq!(sorted_win.rows.len(), 5);
        assert_eq!(sorted_win.rows[0].cells[0], TableCellValue::Int(4_998));
        assert_eq!(sorted_win.rows[1].cells[0], TableCellValue::Int(4_994));

        // Column stats + 16-bin histogram via single-column projection.
        let stats = src.column_stats(1).unwrap();
        assert_eq!(stats.total_count, total_rows);
        assert_eq!(stats.null_count, 100);
        assert_eq!(stats.histogram.len(), 16);
        let hist_total: usize = stats.histogram.iter().map(|b| b.count).sum();
        assert_eq!(hist_total, total_rows - 100);
        assert!(stats.mean.unwrap() > 3_000.0);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_dit_roundtrip_save_and_inspect_ridge_and_tree() {
        // Ridge regression with OMFN feature names trailer.
        let x = Matrix::from_vec(
            6,
            3,
            vec![
                1.0, 2.0, 0.5, 2.0, 1.0, 1.5, 3.0, 4.0, 2.0, 4.0, 3.0, 2.5, 5.0, 6.0, 3.0, 6.0,
                5.0, 3.5,
            ],
        )
        .unwrap();
        let y = vec![10.0, 14.0, 25.0, 29.0, 40.0, 44.0];

        let mut ridge = Ridge::new(0.1, true, Some("cpu".to_owned())).unwrap();
        ridge.fit(&x, &y).unwrap();
        let raw = ridge.to_bytes();
        let names = vec![
            "bedrooms".to_owned(),
            "sqft".to_owned(),
            "lot_size".to_owned(),
        ];
        let with_omfn = append_omfn_trailer(&raw, &names);

        let ridge_path = temp_file_path("ridge_model", "dit");
        std::fs::write(&ridge_path, &with_omfn).unwrap();

        let inspected = inspect_model(&ridge_path).unwrap();
        assert_eq!(inspected.format, ModelFormat::Dit);
        assert_eq!(inspected.file_size_bytes, with_omfn.len() as u64);
        let ModelDetails::Dit(dit) = inspected.details else {
            panic!("expected Dit inspection");
        };
        assert_eq!(dit.model_name, "Ridge");
        assert_eq!(dit.n_features_in, Some(3));
        assert_eq!(dit.feature_names, Some(names));
        assert_eq!(dit.param_count, 4); // 3 coefs + 1 intercept
        assert_eq!(dit.top_features.len(), 3);

        // DecisionTreeRegressor inspection checks split importances.
        let mut tree =
            DecisionTreeRegressor::new(None, Some(3), None, None, Some("cpu".to_owned())).unwrap();
        tree.fit(&x, &y).unwrap();
        let tree_path = temp_file_path("tree_model", "dit");
        std::fs::write(&tree_path, tree.to_bytes()).unwrap();

        let tree_inspected = inspect_model(&tree_path).unwrap();
        let ModelDetails::Dit(tree_dit) = tree_inspected.details else {
            panic!("expected Dit inspection for tree");
        };
        assert_eq!(tree_dit.model_name, "DecisionTreeRegressor");
        assert_eq!(tree_dit.n_features_in, Some(3));
        assert!(tree_dit.param_count >= 3);
        assert!(!tree_dit.top_features.is_empty());

        let _ = std::fs::remove_file(&ridge_path);
        let _ = std::fs::remove_file(&tree_path);
    }

    #[test]
    fn test_synthetic_safetensors_and_gguf_inspection() {
        // Synthetic SafeTensors archive.
        let st_path = temp_file_path("synth", "safetensors");
        let w1: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let w2: Vec<u8> = vec![0u8; 4 * 2]; // 4 BF16 elements
        let shape1 = [2usize, 3];
        let shape2 = [4usize];
        write_safetensors(
            &st_path,
            &[
                ("model.layers.0.weight", "F32", &shape1, &w1),
                ("model.norm.weight", "BF16", &shape2, &w2),
            ],
        )
        .unwrap();

        let st_inspected = inspect_model(&st_path).unwrap();
        assert_eq!(st_inspected.format, ModelFormat::SafeTensors);
        let ModelDetails::SafeTensors(st) = st_inspected.details else {
            panic!("expected SafeTensors inspection");
        };
        assert_eq!(st.shard_count, 1);
        assert_eq!(st.tensor_count, 2);
        assert_eq!(st.total_params, 10);
        assert_eq!(st.byte_footprint, (w1.len() + w2.len()) as u64);

        // Synthetic GGUF v3 file with mixed F32 + Q8_0 quantized tensors.
        let gguf_path = temp_file_path("synth", "gguf");
        let cols = 64usize;
        let rows = 8usize;
        let f32_vals: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let qm =
            QuantizedMatrix::quantize_from_f32(&f32_vals, rows, cols, QuantType::Q8_0).unwrap();
        let norm_bytes: Vec<u8> = vec![1.0f32; cols]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let kvs = vec![
            (
                "general.architecture",
                GgufValue::String("llama".to_owned()),
            ),
            ("general.alignment", GgufValue::UInt32(32)),
            ("llama.block_count", GgufValue::UInt32(1)),
            ("llama.embedding_length", GgufValue::UInt32(cols as u32)),
        ];
        let d_2d = [cols, rows];
        let d_1d = [cols];
        let tensors = vec![
            (
                "blk.0.attn_q.weight",
                QuantType::Q8_0,
                &d_2d[..],
                qm.data.as_slice(),
            ),
            (
                "output_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
        ];
        write_gguf_v3(&gguf_path, &kvs, &tensors).unwrap();

        let gguf_inspected = inspect_model(&gguf_path).unwrap();
        assert_eq!(gguf_inspected.format, ModelFormat::Gguf);
        let ModelDetails::Gguf(g) = gguf_inspected.details else {
            panic!("expected Gguf inspection");
        };
        assert_eq!(g.version, 3);
        assert_eq!(g.architecture.as_deref(), Some("llama"));
        assert_eq!(g.tensor_count, 2);
        assert_eq!(g.total_params, (rows * cols + cols) as u64);
        assert_eq!(g.quantization_breakdown.len(), 2);
        assert_eq!(
            g.estimated_memory_bytes,
            (qm.data.len() + norm_bytes.len()) as u64
        );
        assert_eq!(
            g.metadata.get("llama.block_count").map(String::as_str),
            Some("1")
        );

        let _ = std::fs::remove_file(&st_path);
        let _ = std::fs::remove_file(&gguf_path);
    }

    #[tokio::test]
    async fn test_local_llm_session_dit_stream_and_lora_toggle() {
        let cfg = CausalLMConfig {
            vocab_size: 256,
            d_model: 32,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 16,
            ffn_hidden_dim: 64,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            dtype: DType::F32,
            tie_word_embeddings: true,
            qkv_bias: false,
            qk_norm: false,
            rope_scaling: RopeScaling::None,
            rope_interleaved: false,
            kv_dtype: KVCacheDType::F32,
        };

        let mut base_lm = CausalLM::new(cfg, DeviceType::Cpu, 7).unwrap();
        let lm_path = temp_file_path("tiny_lm", "dit");
        base_lm.save_to_path(lm_path.to_str().unwrap()).unwrap();

        // Save a matching LoRA .dit adapter.
        base_lm
            .attach_lora(
                4,
                8.0,
                Some(&["q_proj".to_owned(), "v_proj".to_owned()]),
                13,
            )
            .unwrap();
        let lora_path = temp_file_path("tiny_lora", "dit");
        base_lm.save_lora(lora_path.to_str().unwrap()).unwrap();

        // Inspect both the CausalLM .dit and the LoRA adapter .dit.
        let lm_info = inspect_model(&lm_path).unwrap();
        let ModelDetails::Dit(lm_dit) = lm_info.details else {
            panic!("expected Dit inspection for CausalLM");
        };
        assert_eq!(lm_dit.model_name, "CausalLM");
        assert!(lm_dit.param_count > 0);

        let lora_info = inspect_model(&lora_path).unwrap();
        let ModelDetails::Dit(lora_dit) = lora_info.details else {
            panic!("expected Dit inspection for LoRA");
        };
        assert_eq!(lora_dit.model_name, "LoRAAdapterState");
        assert!(lora_dit.param_count > 0);

        // Load into LocalLlmSession (fallback byte-level tokenizer).
        let mut session = LocalLlmSession::load(&lm_path, LlmLoadOptions::default()).unwrap();
        assert!(!session.uses_bpe_tokenizer());
        assert!(!session.is_lora_enabled());
        assert_eq!(session.lora_num_parameters(), 0);

        // Attach LoRA adapter and verify toggle on/off/on.
        session.attach_lora_from_dit(&lora_path).unwrap();
        assert!(session.is_lora_enabled());
        let lora_params = session.lora_num_parameters();
        assert!(lora_params > 0);

        assert!(!session.set_lora_enabled(false).unwrap());
        assert!(!session.is_lora_enabled());
        assert_eq!(session.lora_num_parameters(), 0);
        assert!(session.has_cached_lora());

        assert!(session.set_lora_enabled(true).unwrap());
        assert!(session.is_lora_enabled());
        assert_eq!(session.lora_num_parameters(), lora_params);

        // Stream tokens asynchronously.
        let cancel = Arc::new(AtomicBool::new(false));
        let mut rx = session.generate_stream(
            "hi",
            GenerationConfig {
                max_new_tokens: 4,
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                seed: 42,
                stop_token_ids: Vec::new(),
                skip_special_tokens: true,
            },
            cancel,
        );

        let mut saw_stats = false;
        let mut saw_done = false;
        let mut stats_tokens = 0usize;
        while let Some(evt) = rx.recv().await {
            match evt {
                LlmStreamEvent::Token(_) => {}
                LlmStreamEvent::Stats {
                    ttft_ms,
                    tokens_per_sec,
                    total_tokens,
                } => {
                    saw_stats = true;
                    stats_tokens = total_tokens;
                    assert!(ttft_ms >= 0.0);
                    assert!(tokens_per_sec >= 0.0);
                }
                LlmStreamEvent::Done => {
                    saw_done = true;
                    break;
                }
                LlmStreamEvent::Error(e) => panic!("unexpected stream error: {e}"),
            }
        }
        assert!(saw_stats);
        assert!(saw_done);
        assert_eq!(stats_tokens, 4);

        let _ = std::fs::remove_file(&lm_path);
        let _ = std::fs::remove_file(&lora_path);
    }

    #[test]
    fn test_hardware_telemetry_probe_snapshot() {
        let mut probe = HardwareTelemetryProbe::new();
        let snap = probe.sample();

        assert!(snap.cpu_usage_pct.is_finite());
        assert!((0.0..=100.0).contains(&snap.cpu_usage_pct));
        assert!(snap.ram_total_mb > 0.0);
        assert!(snap.ram_used_mb >= 0.0);
        assert!(snap.process_rss_mb >= 0.0);
        assert!(snap.timestamp_ms > 0);

        let json = serde_json::to_string(&snap).unwrap();
        let decoded: TelemetrySnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, snap);
    }

    #[test]
    fn test_csv_tsv_headerless_and_filter_operators() {
        let path = temp_file_path("tsv_no_hdr", "tsv");
        std::fs::write(
            &path,
            "10\talpha\t1.5\n20\tbeta\t2.5\n30\tgamma\t\n40\talphabet\t4.5\n",
        )
        .unwrap();

        let src = CsvTableSource::open_with_options(
            &path,
            CsvOptions {
                delimiter: b'\t',
                has_headers: false,
                block_rows: 2,
            },
        )
        .unwrap();
        assert_eq!(src.num_rows(), 4);
        assert_eq!(src.checkpoint_count(), 2);
        assert_eq!(src.schema().columns[0].name, "column_0");
        assert_eq!(src.schema().columns[0].col_type, ColumnType::Int64);
        assert_eq!(src.schema().columns[2].col_type, ColumnType::Float64);

        let contains_win = src
            .fetch_window(&TableQuery {
                offset: 0,
                limit: 10,
                sort: None,
                filter: Some(FilterPredicate {
                    column_index: 1,
                    op: FilterOp::Contains,
                    value: "ALP".to_owned(),
                }),
            })
            .unwrap();
        assert_eq!(contains_win.total_matching_rows, 2);

        let gt_win = src
            .fetch_window(&TableQuery {
                offset: 0,
                limit: 10,
                sort: None,
                filter: Some(FilterPredicate {
                    column_index: 0,
                    op: FilterOp::GreaterThan,
                    value: "20".to_owned(),
                }),
            })
            .unwrap();
        assert_eq!(gt_win.total_matching_rows, 2);
        assert_eq!(gt_win.rows[0].cells[0], TableCellValue::Int(30));

        let not_null_win = src
            .fetch_window(&TableQuery {
                offset: 0,
                limit: 10,
                sort: None,
                filter: Some(FilterPredicate {
                    column_index: 2,
                    op: FilterOp::IsNotNull,
                    value: String::new(),
                }),
            })
            .unwrap();
        assert_eq!(not_null_win.total_matching_rows, 3);

        // Out-of-bounds column index returns OkureError::Table.
        assert!(src.column_stats(99).is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn test_local_llm_session_gguf_with_embedded_tokenizer_and_cancel() {
        let gguf_path = temp_file_path("tiny_llm_bpe", "gguf");
        let vocab = 16usize;
        let d_model = 64usize;
        let kv_rows = 32usize;
        let ffn_hidden = 64usize;

        let make_qm = |rows: usize, cols: usize, seed: usize| -> QuantizedMatrix {
            let vals: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 31 + seed * 17) % 89) as f32 / 89.0 - 0.5) * 0.2)
                .collect();
            QuantizedMatrix::quantize_from_f32(&vals, rows, cols, QuantType::Q8_0).unwrap()
        };

        let emb = make_qm(vocab, d_model, 1);
        let q_w = make_qm(d_model, d_model, 2);
        let k_w = make_qm(kv_rows, d_model, 3);
        let v_w = make_qm(kv_rows, d_model, 4);
        let o_w = make_qm(d_model, d_model, 5);
        let gate_w = make_qm(ffn_hidden, d_model, 6);
        let up_w = make_qm(ffn_hidden, d_model, 7);
        let down_w = make_qm(d_model, ffn_hidden, 8);
        let norm_bytes: Vec<u8> = vec![1.0f32; d_model]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();

        let tokens = (0..vocab)
            .map(|i| {
                let s = match i {
                    0 => "<unk>".to_owned(),
                    1 => "<s>".to_owned(),
                    2 => "</s>".to_owned(),
                    3 => "\u{2581}hello".to_owned(),
                    _ => format!("tok{i}"),
                };
                GgufValue::String(s)
            })
            .collect();

        let kvs = vec![
            (
                "general.architecture",
                GgufValue::String("llama".to_owned()),
            ),
            ("general.alignment", GgufValue::UInt32(32)),
            ("llama.embedding_length", GgufValue::UInt32(d_model as u32)),
            ("llama.block_count", GgufValue::UInt32(1)),
            ("llama.attention.head_count", GgufValue::UInt32(4)),
            ("llama.attention.head_count_kv", GgufValue::UInt32(2)),
            (
                "llama.feed_forward_length",
                GgufValue::UInt32(ffn_hidden as u32),
            ),
            ("llama.context_length", GgufValue::UInt32(32)),
            ("llama.rope.freq_base", GgufValue::Float32(10_000.0)),
            (
                "llama.attention.layer_norm_rms_epsilon",
                GgufValue::Float32(1e-5),
            ),
            (
                "tokenizer.ggml.model",
                GgufValue::String("llama".to_owned()),
            ),
            ("tokenizer.ggml.tokens", GgufValue::Array(tokens)),
            ("tokenizer.ggml.bos_token_id", GgufValue::UInt32(1)),
            ("tokenizer.ggml.eos_token_id", GgufValue::UInt32(2)),
        ];

        let d_emb = [d_model, vocab];
        let d_1d = [d_model];
        let d_sq = [d_model, d_model];
        let d_kv = [d_model, kv_rows];
        let d_gate = [d_model, ffn_hidden];
        let d_down = [ffn_hidden, d_model];
        let tensors = vec![
            (
                "token_embd.weight",
                QuantType::Q8_0,
                &d_emb[..],
                emb.data.as_slice(),
            ),
            (
                "blk.0.attn_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
            (
                "blk.0.attn_q.weight",
                QuantType::Q8_0,
                &d_sq[..],
                q_w.data.as_slice(),
            ),
            (
                "blk.0.attn_k.weight",
                QuantType::Q8_0,
                &d_kv[..],
                k_w.data.as_slice(),
            ),
            (
                "blk.0.attn_v.weight",
                QuantType::Q8_0,
                &d_kv[..],
                v_w.data.as_slice(),
            ),
            (
                "blk.0.attn_output.weight",
                QuantType::Q8_0,
                &d_sq[..],
                o_w.data.as_slice(),
            ),
            (
                "blk.0.ffn_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
            (
                "blk.0.ffn_gate.weight",
                QuantType::Q8_0,
                &d_gate[..],
                gate_w.data.as_slice(),
            ),
            (
                "blk.0.ffn_up.weight",
                QuantType::Q8_0,
                &d_gate[..],
                up_w.data.as_slice(),
            ),
            (
                "blk.0.ffn_down.weight",
                QuantType::Q8_0,
                &d_down[..],
                down_w.data.as_slice(),
            ),
            (
                "output_norm.weight",
                QuantType::F32,
                &d_1d[..],
                norm_bytes.as_slice(),
            ),
        ];
        write_gguf_v3(&gguf_path, &kvs, &tensors).unwrap();

        let session = LocalLlmSession::load(&gguf_path, LlmLoadOptions::default()).unwrap();
        assert!(session.uses_bpe_tokenizer());
        assert_eq!(session.encode_prompt("hello"), vec![1, 3]);

        // Uncancelled stream generates tokens on the GGUF model with embedded BPE tokenizer.
        let active_cancel = Arc::new(AtomicBool::new(false));
        let mut rx_gen = session.generate_stream(
            "hello",
            GenerationConfig {
                max_new_tokens: 3,
                temperature: 0.0,
                top_k: 1,
                top_p: 1.0,
                seed: 7,
                stop_token_ids: Vec::new(),
                skip_special_tokens: false,
            },
            active_cancel,
        );
        let mut gen_done = false;
        let mut gen_count = 0usize;
        while let Some(evt) = rx_gen.recv().await {
            match evt {
                LlmStreamEvent::Stats { total_tokens, .. } => gen_count = total_tokens,
                LlmStreamEvent::Done => {
                    gen_done = true;
                    break;
                }
                LlmStreamEvent::Error(e) => panic!("unexpected error: {e}"),
                LlmStreamEvent::Token(_) => {}
            }
        }
        assert!(gen_done);
        assert!(gen_count > 0 && gen_count <= 3);

        // Pre-cancelled stream stops cleanly with 0 generated tokens and emits Stats + Done.
        let cancel = Arc::new(AtomicBool::new(true));
        let mut rx = session.generate_stream("hello", GenerationConfig::default(), cancel);
        let mut done = false;
        let mut count = 99usize;
        while let Some(evt) = rx.recv().await {
            match evt {
                LlmStreamEvent::Stats { total_tokens, .. } => count = total_tokens,
                LlmStreamEvent::Done => {
                    done = true;
                    break;
                }
                LlmStreamEvent::Error(e) => panic!("unexpected error: {e}"),
                LlmStreamEvent::Token(_) => {}
            }
        }
        assert!(done);
        assert_eq!(count, 0);

        let _ = std::fs::remove_file(&gguf_path);
    }
}
