#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

//! Dual-mode cloud compute providers (Kaggle Overnight, Google Colab, Remote Jupyter/SSH) for Okure.

pub mod colab;
pub mod kaggle;
pub mod ssh;

pub use colab::{
    COLAB_CLIENT_AGENT, COLAB_OAUTH_SCOPES, ColabAcceleratorParams, ColabAuthSession,
    ColabCallbackResult, ColabLoopbackListener, ColabProvider, ColabRuntimeEndpoint,
    ColabTokenResponse, compute_pkce_s256_challenge, strip_xssi_prefix,
};
pub use kaggle::{
    DEFAULT_KAGGLE_API_BASE_URL, KaggleCredentials, KaggleKernelMetadata,
    KaggleKernelStatusResponse, KaggleProvider, OKURE_AUTO_CHECKPOINT_MARKER,
    OKURE_CHAIN_RESUME_MARKER, extract_zip_safely, map_kaggle_status, sanitize_relative_path,
};
pub use okure_core::compute::{
    Accelerator, ArtifactFile, BatchComputeProvider, BatchJobRecord, BatchJobSpec, BatchJobStatus,
    ChainResumeSpec, RemoteDatasetInfo,
};
pub use ssh::{RemoteJupyterConfig, SshPresets, SshTunnelHandle, SshTunnelManager};

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use okure_core::notebook::{Cell, NotebookDoc, ScriptLanguage};
    use okure_core::settings::ColabSettings;
    use serde_json::{Value, json};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use url::Url;
    use uuid::Uuid;
    use zip::write::SimpleFileOptions;

    use super::*;

    #[derive(Debug, Clone)]
    struct RecordedRequest {
        method: String,
        path: String,
        query: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl RecordedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(name))
                .map(|(_, v)| v.as_str())
        }
    }

    struct MockResponse {
        status: u16,
        content_type: &'static str,
        body: Vec<u8>,
    }

    impl MockResponse {
        fn json(status: u16, value: &Value) -> Self {
            Self {
                status,
                content_type: "application/json",
                body: serde_json::to_vec(value).unwrap(),
            }
        }

        fn text(status: u16, body: impl Into<Vec<u8>>) -> Self {
            Self {
                status,
                content_type: "text/plain",
                body: body.into(),
            }
        }

        fn bytes(status: u16, content_type: &'static str, body: Vec<u8>) -> Self {
            Self {
                status,
                content_type,
                body,
            }
        }
    }

    async fn start_mock_http_server<F>(handler: F) -> (String, Arc<Mutex<Vec<RecordedRequest>>>)
    where
        F: Fn(&RecordedRequest) -> MockResponse + Send + Sync + 'static,
    {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_bg = Arc::clone(&recorded);
        let handler = Arc::new(handler);

        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let recorded_req = Arc::clone(&recorded_bg);
                let handler_fn = Arc::clone(&handler);
                tokio::spawn(async move {
                    if let Some(req) = read_http_request(&mut socket).await {
                        let resp = handler_fn(&req);
                        if let Ok(mut guard) = recorded_req.lock() {
                            guard.push(req);
                        }
                        let reason = match resp.status {
                            200 => "OK",
                            400 => "Bad Request",
                            401 => "Unauthorized",
                            404 => "Not Found",
                            _ => "Status",
                        };
                        let header = format!(
                            "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            resp.status,
                            resp.content_type,
                            resp.body.len()
                        );
                        let _ = socket.write_all(header.as_bytes()).await;
                        let _ = socket.write_all(&resp.body).await;
                        let _ = socket.shutdown().await;
                    }
                });
            }
        });

        (format!("http://127.0.0.1:{port}"), recorded)
    }

    async fn read_http_request(socket: &mut tokio::net::TcpStream) -> Option<RecordedRequest> {
        let mut raw = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end;
        loop {
            let n = socket.read(&mut chunk).await.ok()?;
            if n == 0 {
                return None;
            }
            raw.extend_from_slice(&chunk[..n]);
            if let Some(pos) = find_header_end(&raw) {
                header_end = pos;
                break;
            }
        }

        let header_bytes = &raw[..header_end];
        let header_text = String::from_utf8_lossy(header_bytes);
        let mut lines = header_text.split("\r\n");
        let request_line = lines.next()?;
        let mut parts = request_line.split_whitespace();
        let method = parts.next()?.to_string();
        let target = parts.next()?;

        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target.to_string(), String::new()),
        };

        let mut headers = Vec::new();
        let mut content_length: usize = 0;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_string();
                let val = v.trim().to_string();
                if key.eq_ignore_ascii_case("content-length") {
                    content_length = val.parse().unwrap_or(0);
                }
                headers.push((key, val));
            }
        }

        let mut body = raw[header_end + 4..].to_vec();
        while body.len() < content_length {
            let n = socket.read(&mut chunk).await.ok()?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..n]);
        }
        body.truncate(content_length);

        Some(RecordedRequest {
            method,
            path,
            query,
            headers,
            body,
        })
    }

    fn find_header_end(buf: &[u8]) -> Option<usize> {
        buf.windows(4).position(|w| w == b"\r\n\r\n")
    }

    fn make_zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        let opts = SimpleFileOptions::default();
        for (name, data) in entries {
            writer.start_file(*name, opts).unwrap();
            writer.write_all(data).unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    #[test]
    fn kaggle_credentials_load_from_custom_file_default_file_and_env() {
        let dir =
            std::env::temp_dir().join(format!("okure_kaggle_creds_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let custom_file = dir.join("custom_kaggle.json");
        std::fs::write(
            &custom_file,
            r#"{"username": "arufa_custom", "key": "secret_custom_key"}"#,
        )
        .unwrap();

        let default_file = dir.join("default_kaggle.json");
        std::fs::write(
            &default_file,
            r#"{"username": "arufa_default", "key": "secret_default_key"}"#,
        )
        .unwrap();

        let from_custom =
            KaggleCredentials::load_with(Some(&custom_file), Some(&default_file), |_| None)
                .unwrap();
        assert_eq!(from_custom.username, "arufa_custom");
        assert_eq!(from_custom.key, "secret_custom_key");
        assert!(!format!("{from_custom:?}").contains("secret_custom_key"));

        let from_default =
            KaggleCredentials::load_with(None, Some(&default_file), |_| None).unwrap();
        assert_eq!(from_default.username, "arufa_default");

        let missing_default = dir.join("missing.json");
        let from_env = KaggleCredentials::load_with(None, Some(&missing_default), |k| match k {
            "KAGGLE_USERNAME" => Some("arufa_env".to_string()),
            "KAGGLE_KEY" => Some("secret_env_key".to_string()),
            _ => None,
        })
        .unwrap();
        assert_eq!(from_env.username, "arufa_env");
        assert_eq!(from_env.key, "secret_env_key");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kaggle_accelerator_mapping_and_zip_traversal_blocked() {
        let creds = KaggleCredentials::new("arufa", "test_key").unwrap();
        let provider = KaggleProvider::new(creds).unwrap();
        let nb = NotebookDoc::new_for_language(ScriptLanguage::Python);

        for (acc, gpu, tpu, shape) in [
            (Accelerator::Cpu, false, false, None),
            (Accelerator::GpuT4x2, true, false, Some("GpuT4x2")),
            (Accelerator::GpuP100, true, false, Some("GpuP100")),
            (Accelerator::TpuV3_8, false, true, Some("TpuV3_8")),
        ] {
            let spec = BatchJobSpec {
                title: "Test Run".to_string(),
                slug: "Test Run!".to_string(),
                notebook: nb.clone(),
                accelerator: acc,
                dataset_sources: vec!["owner/ds".to_string(), "owner/ds".to_string()],
                kernel_sources: vec![],
                auto_checkpoint: false,
                enable_internet: true,
                is_private: true,
                checkpoint_interval_secs: 900,
            };
            let meta = provider.build_kernel_metadata(&spec).unwrap();
            assert_eq!(meta.id, "arufa/test-run");
            assert_eq!(meta.enable_gpu, gpu);
            assert_eq!(meta.enable_tpu, tpu);
            assert_eq!(meta.machine_shape.as_deref(), shape);
            assert_eq!(meta.dataset_sources, vec!["owner/ds".to_string()]);
        }

        // Verify malicious ZIP traversal is blocked
        let evil_zip = make_zip_bytes(&[("../../escape.txt", b"nope")]);
        let dest = std::env::temp_dir().join(format!("okure_evil_zip_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dest).unwrap();
        let res = extract_zip_safely(&evil_zip, &dest);
        assert!(res.is_err());
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[tokio::test]
    async fn kaggle_push_status_logs_zip_pull_cancel_chain_and_datasets_mock() {
        let zip_payload = make_zip_bytes(&[
            ("checkpoints/model.dit", b"DIT_WEIGHTS_V1"),
            ("metrics/loss.json", b"{\"loss\": 0.12}"),
        ]);
        let zip_for_server = zip_payload.clone();

        let (base_url, recorded) = start_mock_http_server(move |req| {
            let expected_auth = format!("Basic {}", STANDARD.encode("arufa:secret_key"));
            if req.header("authorization") != Some(expected_auth.as_str()) {
                return MockResponse::json(401, &json!({ "error": "unauthorized" }));
            }

            match (req.method.as_str(), req.path.as_str()) {
                ("POST", "/kernels/push") => {
                    let body: Value = serde_json::from_slice(&req.body).unwrap();
                    let id = body["id"].as_str().unwrap().to_string();
                    MockResponse::json(
                        200,
                        &json!({
                            "ref": id,
                            "url": "https://www.kaggle.com/code/arufa/overnight-qlora",
                            "versionNumber": 1
                        }),
                    )
                }
                ("GET", "/kernels/status") => MockResponse::json(
                    200,
                    &json!({
                        "status": "complete",
                        "failureMessage": "",
                        "log": "epoch 10 loss=0.12"
                    }),
                ),
                ("GET", "/kernels/output") => MockResponse::json(
                    200,
                    &json!({
                        "files": [
                            { "fileName": "outputs.zip", "url": "/download/outputs.zip" },
                            { "fileName": "summary.txt", "url": "/download/summary.txt" }
                        ],
                        "log": "saved checkpoints"
                    }),
                ),
                ("GET", "/download/outputs.zip") => {
                    MockResponse::bytes(200, "application/zip", zip_for_server.clone())
                }
                ("GET", "/download/summary.txt") => {
                    MockResponse::text(200, b"okure summary".to_vec())
                }
                ("POST", "/kernels/cancel") => {
                    MockResponse::json(200, &json!({ "cancelled": true }))
                }
                ("GET", "/datasets/list") => MockResponse::json(
                    200,
                    &json!([
                        {
                            "ref": "arufa/ochre-corpus",
                            "title": "Ochre Corpus",
                            "subtitle": "Clean training set",
                            "totalBytes": 1048576,
                            "downloadCount": 42
                        }
                    ]),
                ),
                _ => MockResponse::json(404, &json!({ "error": "not found" })),
            }
        })
        .await;

        let creds = KaggleCredentials::new("arufa", "secret_key").unwrap();
        let provider = KaggleProvider::with_base_url(creds, base_url).unwrap();

        let mut nb = NotebookDoc::new_for_language(ScriptLanguage::Python);
        nb.push_cell(Cell::code("print('training step')"));

        let job = provider
            .submit_job(BatchJobSpec {
                title: "Overnight QLoRA".to_string(),
                slug: "overnight-qlora".to_string(),
                notebook: nb,
                accelerator: Accelerator::GpuT4x2,
                dataset_sources: vec!["arufa/ochre-corpus".to_string()],
                kernel_sources: vec![],
                auto_checkpoint: true,
                enable_internet: true,
                is_private: true,
                checkpoint_interval_secs: 600,
            })
            .await
            .unwrap();

        assert_eq!(job.provider, "kaggle");
        assert_eq!(job.remote_ref, "arufa/overnight-qlora");
        assert_eq!(job.status, BatchJobStatus::Queued);
        assert_eq!(job.chain_index, 0);

        // Verify pushed payload had kernel-metadata fields + auto-checkpoint helper cell
        {
            let reqs = recorded.lock().unwrap();
            let push_req = reqs.iter().find(|r| r.path == "/kernels/push").unwrap();
            let payload: Value = serde_json::from_slice(&push_req.body).unwrap();
            assert_eq!(payload["id"], "arufa/overnight-qlora");
            assert_eq!(payload["enable_gpu"], true);
            assert_eq!(payload["enable_tpu"], false);
            assert_eq!(payload["machine_shape"], "GpuT4x2");
            let pushed_nb = NotebookDoc::from_ipynb_str(payload["text"].as_str().unwrap()).unwrap();
            assert_eq!(pushed_nb.cells.len(), 2);
            assert!(pushed_nb.cells[0].source.contains("_okure_save_checkpoint"));
            assert!(
                pushed_nb.cells[0]
                    .source
                    .contains("_okure_load_latest_checkpoint")
            );
            assert!(pushed_nb.cells[0].source.contains("/kaggle/working"));
        }

        // Poll status & fetch logs
        let status = provider.poll_status(&job).await.unwrap();
        assert_eq!(status, BatchJobStatus::Complete);
        let logs = provider.fetch_logs(&job).await.unwrap();
        assert!(logs.contains("epoch 10 loss=0.12"));

        // Pull artifacts including ZIP extraction
        let dest_dir =
            std::env::temp_dir().join(format!("okure_kaggle_pull_{}", Uuid::new_v4().simple()));
        let artifacts = provider.pull_artifacts(&job, &dest_dir).await.unwrap();
        assert_eq!(artifacts.len(), 3);
        assert_eq!(
            std::fs::read(dest_dir.join("checkpoints/model.dit")).unwrap(),
            b"DIT_WEIGHTS_V1"
        );
        assert_eq!(
            std::fs::read(dest_dir.join("summary.txt")).unwrap(),
            b"okure summary"
        );
        let _ = std::fs::remove_dir_all(&dest_dir);

        // Cancel job
        provider.cancel_job(&job).await.unwrap();

        // Chain resume
        let chained = provider
            .chain_resume(
                &job,
                ChainResumeSpec {
                    notebook_override: None,
                    accelerator_override: Some(Accelerator::GpuP100),
                    checkpoint_filename: "step_5000.dit".to_string(),
                    extra_dataset_sources: vec!["arufa/extra-ds".to_string()],
                },
            )
            .await
            .unwrap();
        assert_eq!(chained.parent_job_id, Some(job.id));
        assert_eq!(chained.chain_index, 1);
        assert_eq!(chained.remote_ref, "arufa/overnight-qlora-chain-1");
        assert_eq!(chained.accelerator, Accelerator::GpuP100);

        {
            let reqs = recorded.lock().unwrap();
            let chain_push = reqs
                .iter()
                .filter(|r| r.path == "/kernels/push")
                .nth(1)
                .unwrap();
            let payload: Value = serde_json::from_slice(&chain_push.body).unwrap();
            assert_eq!(payload["kernel_sources"], json!(["arufa/overnight-qlora"]));
            assert_eq!(
                payload["dataset_sources"],
                json!(["arufa/ochre-corpus", "arufa/extra-ds"])
            );
            assert_eq!(payload["machine_shape"], "GpuP100");
            let pushed_nb = NotebookDoc::from_ipynb_str(payload["text"].as_str().unwrap()).unwrap();
            assert!(pushed_nb.cells.iter().any(|c| {
                c.source
                    .contains("OKURE_RESUME_FROM = \"arufa/overnight-qlora\"")
            }));
            assert!(
                pushed_nb
                    .cells
                    .iter()
                    .any(|c| c.source.contains("step_5000.dit"))
            );
        }

        // Dataset search & user dataset listing
        let search_results = provider.search_datasets("ochre", 1).await.unwrap();
        assert_eq!(search_results.len(), 1);
        assert_eq!(search_results[0].ref_slug, "arufa/ochre-corpus");
        assert_eq!(search_results[0].download_count, Some(42));

        let user_results = provider.list_user_datasets().await.unwrap();
        assert_eq!(user_results.len(), 1);
        let reqs = recorded.lock().unwrap();
        let list_req = reqs
            .iter()
            .rev()
            .find(|r| r.method == "GET" && r.path == "/datasets/list")
            .unwrap();
        assert_eq!(list_req.query, "group=my");
        assert!(!list_req.query.contains("mine="));
        assert!(!list_req.query.contains("user="));
    }

    #[tokio::test]
    async fn colab_pkce_loopback_token_exchange_and_runtime_lifecycle() {
        let (mock_base, recorded) = start_mock_http_server(|req| {
            match (req.method.as_str(), req.path.as_str()) {
                ("POST", "/token") => {
                    let body = String::from_utf8_lossy(&req.body);
                    if body.contains("grant_type=authorization_code") {
                        MockResponse::json(
                            200,
                            &json!({
                                "access_token": "colab_access_123",
                                "refresh_token": "colab_refresh_456",
                                "expires_in": 3600,
                                "token_type": "Bearer",
                                "scope": COLAB_OAUTH_SCOPES
                            }),
                        )
                    } else if body.contains("grant_type=refresh_token") {
                        MockResponse::json(
                            200,
                            &json!({
                                "access_token": "colab_access_refreshed",
                                "expires_in": 3600,
                                "token_type": "Bearer"
                            }),
                        )
                    } else {
                        MockResponse::json(400, &json!({ "error": "unsupported_grant_type" }))
                    }
                }
                ("GET", "/tun/m/assign") => {
                    // Authentic Colab XSSI-prefixed XSRF handshake step 1
                    let payload = format!(")]}}'\n{}", json!({ "token": "xsrf_assign_tok_99" }));
                    MockResponse::text(200, payload.into_bytes())
                }
                ("POST", "/tun/m/assign") => {
                    assert_eq!(req.header("x-goog-colab-token"), Some("xsrf_assign_tok_99"));
                    let payload = format!(
                        ")]}}'\n{}",
                        json!({
                            "endpoint": "m-s-abc123",
                            "runtimeProxyInfo": {
                                "url": "https://8080-m-s-abc123.prod.colab.dev/",
                                "token": "proxy_tok_xyz"
                            }
                        })
                    );
                    MockResponse::text(200, payload.into_bytes())
                }
                ("GET", "/tun/m/keep-alive") => MockResponse::text(200, b")]}'\n{}".to_vec()),
                ("GET", "/tun/m/unassign/m-s-abc123") => {
                    MockResponse::text(200, b")]}'\n{\"token\":\"xsrf_unassign_1\"}".to_vec())
                }
                ("POST", "/tun/m/unassign/m-s-abc123") => {
                    assert_eq!(req.header("x-goog-colab-token"), Some("xsrf_unassign_1"));
                    MockResponse::text(200, b")]}'\n{}".to_vec())
                }
                _ => MockResponse::json(404, &json!({ "error": "not found" })),
            }
        })
        .await;

        let listener = ColabLoopbackListener::bind(0).await.unwrap();
        let callback_port = listener.local_port();

        let settings = ColabSettings {
            client_id: "okure-colab-client".to_string(),
            client_secret: Some("optional-secret".to_string()),
            redirect_port: callback_port,
            auth_endpoint: "https://accounts.google.com/o/oauth2/v2/auth".to_string(),
            token_endpoint: format!("{mock_base}/token"),
            backend_url: mock_base.clone(),
        };

        let provider = ColabProvider::new(settings).unwrap();
        let session = provider.build_auth_session().unwrap();
        assert_eq!(session.code_challenge_method, "S256");
        assert_eq!(
            session.code_challenge,
            compute_pkce_s256_challenge(&session.code_verifier)
        );
        assert_eq!(
            session.redirect_uri,
            format!("http://127.0.0.1:{callback_port}/callback")
        );

        let parsed_auth_url = Url::parse(&session.authorization_url).unwrap();
        let params: std::collections::HashMap<_, _> = parsed_auth_url
            .query_pairs()
            .map(|(k, v)| (k.into_owned(), v.into_owned()))
            .collect();
        assert_eq!(
            params.get("code_challenge_method").map(String::as_str),
            Some("S256")
        );
        assert_eq!(params.get("state"), Some(&session.state));
        assert_eq!(params.get("code_challenge"), Some(&session.code_challenge));

        // Exercise loopback callback listener with a real local HTTP GET
        let expected_state = session.state.clone();
        let wait_task = tokio::spawn(async move {
            listener
                .wait_for_callback(&expected_state, Duration::from_secs(5))
                .await
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let cb_url = format!(
            "http://127.0.0.1:{callback_port}/callback?code=auth_code_777&state={}",
            session.state
        );
        let cb_resp = client.get(&cb_url).send().await.unwrap();
        assert_eq!(cb_resp.status(), 200);
        let cb_result = wait_task.await.unwrap().unwrap();
        assert_eq!(cb_result.code, "auth_code_777");
        assert_eq!(cb_result.state, session.state);

        // State mismatch must be rejected
        assert!(
            provider
                .exchange_code(&session, &cb_result.code, "wrong_state")
                .await
                .is_err()
        );

        // Valid code exchange + refresh
        let tokens = provider
            .exchange_code(&session, &cb_result.code, &cb_result.state)
            .await
            .unwrap();
        assert_eq!(tokens.access_token, "colab_access_123");
        assert_eq!(tokens.refresh_token.as_deref(), Some("colab_refresh_456"));
        assert!(!tokens.is_expired());

        let refreshed = provider
            .refresh_token(tokens.refresh_token.as_deref().unwrap())
            .await
            .unwrap();
        assert_eq!(refreshed.access_token, "colab_access_refreshed");

        // Provision A100 runtime, keepalive, unassign
        let endpoint = provider
            .assign_runtime(Accelerator::GpuA100, &refreshed.access_token)
            .await
            .unwrap();
        assert_eq!(endpoint.proxy_url, "https://8080-m-s-abc123.prod.colab.dev");
        assert_eq!(endpoint.proxy_token, "proxy_tok_xyz");
        assert_eq!(endpoint.runtime_id, "m-s-abc123");
        assert_eq!(endpoint.accelerator, Accelerator::GpuA100);
        assert!(
            endpoint
                .extra_headers
                .iter()
                .any(|(k, v)| { k == "X-Colab-Runtime-Proxy-Token" && v == "proxy_tok_xyz" })
        );

        provider
            .keepalive(&endpoint, &refreshed.access_token)
            .await
            .unwrap();
        provider
            .unassign_runtime(&endpoint, &refreshed.access_token)
            .await
            .unwrap();

        // Confirm assign query included variant=GPU and accelerator=A100
        let reqs = recorded.lock().unwrap();
        let assign_get = reqs
            .iter()
            .find(|r| r.method == "GET" && r.path == "/tun/m/assign")
            .unwrap();
        assert!(assign_get.query.contains("variant=GPU"));
        assert!(assign_get.query.contains("accelerator=A100"));
    }

    #[test]
    fn colab_accelerator_mapping_covers_cpu_gpu_and_tpu() {
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::Cpu).variant,
            "DEFAULT"
        );
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::Cpu).accelerator,
            None
        );
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::GpuT4x2).accelerator,
            Some("T4")
        );
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::GpuL4).accelerator,
            Some("L4")
        );
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::GpuA100).accelerator,
            Some("A100")
        );
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::GpuG4).accelerator,
            Some("G4")
        );
        assert_eq!(
            ColabProvider::accelerator_params(Accelerator::TpuV5e).variant,
            "TPU"
        );
    }

    #[test]
    fn ssh_args_presets_and_remote_jupyter_url_parsing() {
        let cfg =
            RemoteJupyterConfig::parse("https://gpu.campus.edu:8888/lab?token=my_tok_42").unwrap();
        assert_eq!(cfg.base_url, "https://gpu.campus.edu:8888");
        assert_eq!(cfg.websocket_base_url(), "wss://gpu.campus.edu:8888");
        assert_eq!(cfg.token.as_deref(), Some("my_tok_42"));
        assert!(
            cfg.auth_headers()
                .contains(&("Authorization".to_string(), "token my_tok_42".to_string()))
        );

        let sub =
            RemoteJupyterConfig::parse("http://127.0.0.1:8888/user/arufa/tree?token=abc").unwrap();
        assert_eq!(sub.base_url, "http://127.0.0.1:8888/user/arufa");
        assert_eq!(sub.websocket_base_url(), "ws://127.0.0.1:8888/user/arufa");

        assert!(RemoteJupyterConfig::parse("ftp://bad.host:8888").is_err());

        let manager = SshTunnelManager::new().with_server_alive_interval(45);

        let campus = SshPresets::campus_office(
            "Lab Box",
            "gpu01.campus.edu",
            "arufa",
            Some(PathBuf::from("/home/arufa/.ssh/id_ed25519")),
        );
        let campus_args = manager.build_args(&campus).unwrap();
        assert_eq!(
            campus_args,
            vec![
                "-N",
                "-o",
                "ServerAliveInterval=45",
                "-o",
                "ServerAliveCountMax=3",
                "-o",
                "ExitOnForwardFailure=yes",
                "-i",
                "/home/arufa/.ssh/id_ed25519",
                "-L",
                "8888:127.0.0.1:8888",
                "arufa@gpu01.campus.edu",
            ]
        );

        let runpod = SshPresets::runpod("A100 Pod", "194.68.245.10", 22123, None);
        let runpod_args = manager.build_args(&runpod).unwrap();
        assert!(runpod_args.windows(2).any(|w| w == ["-p", "22123"]));
        assert!(
            runpod_args
                .windows(2)
                .any(|w| w == ["-L", "18888:127.0.0.1:8888"])
        );
        assert_eq!(
            runpod_args.last().map(String::as_str),
            Some("root@194.68.245.10")
        );

        let vast = SshPresets::vast_ai("Vast 4090", "ssh4.vast.ai", 31022, None);
        let vast_args = manager.build_args(&vast).unwrap();
        assert!(vast_args.windows(2).any(|w| w == ["-p", "31022"]));
        assert!(
            vast_args
                .windows(2)
                .any(|w| w == ["-L", "18080:127.0.0.1:8080"])
        );

        // Option injection attempt must be rejected
        let mut bad_profile = campus;
        bad_profile.host = "-oProxyCommand=evil".to_string();
        assert!(manager.build_args(&bad_profile).is_err());
    }

    #[test]
    fn kaggle_status_mapping_and_auto_checkpoint_idempotency() {
        assert_eq!(map_kaggle_status("queued"), BatchJobStatus::Queued);
        assert_eq!(map_kaggle_status("Running"), BatchJobStatus::Running);
        assert_eq!(map_kaggle_status("COMPLETE"), BatchJobStatus::Complete);
        assert_eq!(
            map_kaggle_status("cancelAcknowledged"),
            BatchJobStatus::Cancelled
        );
        assert_eq!(map_kaggle_status("error"), BatchJobStatus::Error);

        let mut nb = NotebookDoc::new_for_language(ScriptLanguage::Python);
        nb.push_cell(Cell::code("x = 1"));
        KaggleProvider::inject_auto_checkpoint_cell(&mut nb, 300);
        assert_eq!(nb.cells.len(), 2);
        // Second call must not duplicate the injected cell
        KaggleProvider::inject_auto_checkpoint_cell(&mut nb, 300);
        assert_eq!(nb.cells.len(), 2);

        // Path traversal rejection on raw artifact paths
        assert!(sanitize_relative_path("../secret.txt").is_err());
        assert!(sanitize_relative_path("/etc/passwd").is_err());
        assert_eq!(
            sanitize_relative_path("./checkpoints/run1/weights.dit").unwrap(),
            PathBuf::from("checkpoints/run1/weights.dit")
        );
    }

    #[tokio::test]
    async fn kaggle_cancel_gracefully_handles_404_endpoint() {
        let (base_url, _) = start_mock_http_server(|_req| {
            MockResponse::json(404, &json!({ "error": "cancel unsupported" }))
        })
        .await;

        let creds = KaggleCredentials::new("arufa", "secret_key").unwrap();
        let provider = KaggleProvider::with_base_url(creds, base_url).unwrap();
        let job = BatchJobRecord {
            id: Uuid::new_v4(),
            provider: "kaggle".to_string(),
            remote_ref: "arufa/overnight-test".to_string(),
            title: "Overnight Test".to_string(),
            accelerator: Accelerator::GpuT4x2,
            status: BatchJobStatus::Running,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
            error_message: None,
            local_artifacts_dir: None,
            parent_job_id: None,
            chain_index: 0,
        };
        provider.cancel_job(&job).await.unwrap();
    }

    #[tokio::test]
    async fn colab_loopback_rejects_csrf_state_mismatch() {
        let listener = ColabLoopbackListener::bind(0).await.unwrap();
        let port = listener.local_port();

        let wait_task = tokio::spawn(async move {
            listener
                .wait_for_callback("expected_csrf_state", Duration::from_secs(5))
                .await
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let resp = client
            .get(format!(
                "http://127.0.0.1:{port}/callback?code=abc&state=tampered_state"
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 400);
        let err = wait_task.await.unwrap().unwrap_err();
        assert!(err.to_string().contains("CSRF state mismatch"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ssh_tunnel_spawn_and_graceful_shutdown() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("okure_mock_ssh_{}", Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        let mock_ssh = dir.join("mock_ssh.sh");
        std::fs::write(&mock_ssh, "#!/bin/sh\nsleep 30\n").unwrap();
        let mut perms = std::fs::metadata(&mock_ssh).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&mock_ssh, perms).unwrap();

        let manager = SshTunnelManager::new().with_ssh_binary(mock_ssh.to_string_lossy());
        let mut profile = SshPresets::campus_office("Mock", "gpu.local", "arufa", None);
        profile.jupyter_token = Some("tok123".to_string());

        let mut handle = manager.spawn(profile).unwrap();
        assert!(handle.pid().is_some());
        assert!(handle.is_running().unwrap());
        assert_eq!(handle.jupyter_config().base_url, "http://127.0.0.1:8888");
        assert_eq!(handle.jupyter_config().token.as_deref(), Some("tok123"));

        handle.shutdown().await.unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
