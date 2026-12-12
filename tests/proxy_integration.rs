use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use futures::StreamExt;
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, RwLock};

use agy_proxy::config::RuntimeConfig;
use agy_proxy::detector::ContextWatermarkCache;
use agy_proxy::proxy::{
    AppState, ControlHandles, ShutdownMode, build_router, run_recovery_verifier_once,
};
use agy_proxy::store::{AccountRecord, AccountStore, DisableKind, UsageTotals};

#[derive(Clone, Default)]
struct MockUpstreamLog {
    calls: Arc<Mutex<Vec<RecordedCall>>>,
}

#[derive(Clone, Debug)]
struct RecordedCall {
    path_and_query: String,
    auth: Option<String>,
    user_agent: Option<String>,
    content_type: Option<String>,
    custom_header: Option<String>,
    body: Vec<u8>,
}

fn make_account(email: &str, token: &str, project_id: &str) -> AccountRecord {
    AccountRecord {
        email: email.to_owned(),
        label: None,
        refresh_token: format!("rt-{email}"),
        access_token: token.to_owned(),
        expires_at_unix: u64::MAX,
        project_id: project_id.to_owned(),
        disabled_until_unix: None,
        disabled_kind: None,
        disabled_reason: None,
        pending_recovery_test: false,
        global_cooldown: None,
        group_cooldowns: BTreeMap::new(),
        model_cooldowns: BTreeMap::new(),
        usage: UsageTotals::default(),
        quota_buckets: Vec::new(),
        available_models: None,
        catalog_response: None,
        unsupported_models: std::collections::BTreeSet::new(),
        account_tier: None,
        five_hour_window_until: BTreeMap::new(),
        weekly_window_until: BTreeMap::new(),
        weekly_usage: BTreeMap::new(),
    }
}

fn loopback_client() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("loopback reqwest client")
}

fn test_app_state(
    upstream_base: String,
    agy_bin: String,
    store: Arc<RwLock<AccountStore>>,
    control: ControlHandles,
) -> AppState {
    let stats_store = Arc::new(agy_proxy::stats::StatsStore::for_state_path(
        store
            .try_read()
            .expect("uncontended store in test_app_state")
            .path(),
    ));
    AppState {
        store,
        stats: stats_store,
        watermarks: Arc::new(RwLock::new(ContextWatermarkCache::new())),
        session_affinity: Arc::new(RwLock::new(agy_proxy::proxy::SessionAffinityCache::new())),
        auto_refresh_lock: Arc::new(Mutex::new(())),
        auto_refresh_backoff: Arc::new(RwLock::new(std::collections::HashMap::new())),
        http: loopback_client(),
        config: RuntimeConfig {
            upstream_base,
            oauth_token_url: agy_proxy::config::GOOGLE_TOKEN_URL.to_owned(),
            agy_bin,
            context_loss_cooldown: Duration::from_secs(21_600),
            default_quota_cooldown: Duration::from_secs(60),
            context_guard_min_history_bytes: 1_000,
            same_account_429_retries: 1,
            same_account_429_backoff: Duration::from_millis(10),
            failover_jitter: Duration::from_millis(5),
            auto_refresh_jitter: Duration::from_millis(5),
            network_retry_max: Duration::from_secs(3),
            network_retry_interval: Duration::from_millis(35),
            auto_approve_review: true,
            oauth_client_id: "cid".to_owned(),
            oauth_client_secret: "csec".to_owned(),
        },
        control,
    }
}

async fn start_proxy(
    upstream_base: String,
    accounts: Vec<AccountRecord>,
    state_file: std::path::PathBuf,
) -> (
    String,
    Arc<RwLock<AccountStore>>,
    tokio::task::JoinHandle<()>,
) {
    let store = Arc::new(RwLock::new(AccountStore::new(state_file, accounts)));
    let app_state = test_app_state(
        upstream_base,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(app_state)).await;
    });
    (format!("http://{addr}"), store, handle)
}

async fn start_mock_upstream<F, Fut>(
    handler: F,
) -> (String, MockUpstreamLog, tokio::task::JoinHandle<()>)
where
    F: Fn(RecordedCall) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Response> + Send + 'static,
{
    let log = MockUpstreamLog::default();
    let cb = Arc::new(handler);
    let log_ref = log.clone();

    let app = Router::new()
        .fallback(post(
            move |State((log, cb)): State<(MockUpstreamLog, Arc<F>)>, req: Request| async move {
                let pq = req
                    .uri()
                    .path_and_query()
                    .map(|p| p.as_str().to_owned())
                    .unwrap_or_default();
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let user_agent = req
                    .headers()
                    .get("user-agent")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let content_type = req
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let custom = req
                    .headers()
                    .get("x-goog-request-reason")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned);
                let body = axum::body::to_bytes(req.into_body(), 16 * 1024 * 1024)
                    .await
                    .unwrap()
                    .to_vec();
                let call = RecordedCall {
                    path_and_query: pq,
                    auth,
                    user_agent,
                    content_type,
                    custom_header: custom,
                    body,
                };
                log.calls.lock().await.push(call.clone());
                cb(call).await
            },
        ))
        .with_state((log_ref, cb));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), log, handle)
}

fn make_sse_response(chunks: &[Value]) -> Response {
    let mut payload = String::new();
    for c in chunks {
        payload.push_str("data: ");
        payload.push_str(&c.to_string());
        payload.push_str("\n\n");
    }
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        "text/event-stream".parse().unwrap(),
    );
    let mut resp = Response::new(Body::from(payload));
    *resp.status_mut() = StatusCode::OK;
    *resp.headers_mut() = headers;
    resp
}

fn large_history_body(project: &str) -> Vec<u8> {
    let turns: Vec<Value> = (0..6)
        .map(|i| json!({"role": "user", "parts": [{"text": format!("turn {i} {}", "x".repeat(25_000))}]}))
        .collect();
    serde_json::to_vec(&json!({
        "project": project,
        "model": "gemini-4-carbon-high",
        "request": { "contents": turns },
        "userAgent": "antigravity"
    }))
    .unwrap()
}

#[tokio::test]
async fn fill_first_replays_raw_body_across_429_and_disables_whole_account_on_context_loss() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        match call.auth.as_deref() {
            Some("Bearer tok-a") if call.path_and_query.contains("streamGenerateContent") => {
                // Account A silently drops 150KB context down to 19K tokens.
                make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "这是我们当前对话的起始"}]}}],
                        "usageMetadata": {"promptTokenCount": 19_190, "totalTokenCount": 19_210}
                    }
                })])
            }
            Some("Bearer tok-b") if call.path_and_query.contains("streamGenerateContent") => {
                // Account B returns 429 quota exhaustion.
                let err = json!({
                    "error": {
                        "code": 429,
                        "message": "You have exhausted your capacity on this model. Your quota will reset after 4m12s.",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                });
                let mut resp = Response::new(Body::from(err.to_string()));
                *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                resp
            }
            Some("Bearer tok-c") if call.path_and_query.contains("streamGenerateContent") => {
                // Account C serves full context cleanly.
                make_sse_response(&[
                    json!({
                        "response": {
                            "candidates": [{"content": {"parts": [{"text": "Continuing Helios task"}]}}],
                            "usageMetadata": {"promptTokenCount": 42_000, "totalTokenCount": 42_050}
                        }
                    }),
                    json!({
                        "response": {
                            "candidates": [{"finishReason": "STOP"}],
                            "usageMetadata": {"promptTokenCount": 42_000, "totalTokenCount": 42_060}
                        }
                    }),
                ])
            }
            _ => {
                let mut resp = Response::new(Body::from(r#"{"currentTier":{"id":"free-tier"}}"#));
                *resp.status_mut() = StatusCode::OK;
                resp
            }
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-a"),
            make_account("c@gmail.com", "tok-c", "proj-c"),
        ],
        tmp.clone(),
    )
    .await;

    let raw_req = large_history_body("proj-a");
    let client = loopback_client();
    let resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .header("x-goog-request-reason", "interactive")
        .body(raw_req.clone())
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let body_text = resp.text().await.unwrap();
    assert!(body_text.contains("Continuing Helios task"));
    assert!(!body_text.contains("这是我们当前对话的起始"));

    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 4);
    assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-a"));
    assert_eq!(calls[0].custom_header.as_deref(), Some("interactive"));
    // Unchanged project -> exact byte-for-byte replay on A and both B attempts.
    assert_eq!(calls[0].body, raw_req);
    assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-b"));
    assert_eq!(calls[1].body, raw_req);
    assert_eq!(calls[2].auth.as_deref(), Some("Bearer tok-b"));
    assert_eq!(calls[2].body, raw_req);
    // Account C has different project (`proj-c`), so only top-level `project` changed while `request` stayed intact.
    assert_eq!(calls[3].auth.as_deref(), Some("Bearer tok-c"));
    let c_json: Value = serde_json::from_slice(&calls[3].body).unwrap();
    assert_eq!(c_json["project"], "proj-c");
    assert_eq!(
        c_json["request"],
        serde_json::from_slice::<Value>(&raw_req).unwrap()["request"]
    );
    drop(calls);

    // Non-model endpoint (`loadCodeAssist`) must ALSO skip Account A (whole account disabled),
    // while picking Account B (since only Carbon hit 429 on B, not global/loadCodeAssist).
    let lca = client
        .post(format!("{proxy_url}/v1internal:loadCodeAssist"))
        .body(r#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(lca.status(), StatusCode::OK);
    let calls = log.calls.lock().await;
    assert_eq!(calls.last().unwrap().auth.as_deref(), Some("Bearer tok-b"));
    drop(calls);

    // Verify Account A is disabled across the whole account in store.
    {
        let st = store.read().await;
        assert!(st.accounts()[0].disabled_until_unix.is_some());
    }

    // Re-enabling Account A restores Fill-First priority back to A.
    let en = client
        .post(format!("{proxy_url}/_proxy/accounts/a@gmail.com/enable"))
        .send()
        .await
        .unwrap();
    assert_eq!(en.status(), StatusCode::OK);

    let lca2 = client
        .post(format!("{proxy_url}/v1internal:loadCodeAssist"))
        .body(r#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(lca2.status(), StatusCode::OK);
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-a")
    );

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn bait_429_retries_same_account_and_avoids_switching() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let a_hits = Arc::new(AtomicUsize::new(0));
    let a_hits_cb = Arc::clone(&a_hits);

    let (upstream_url, log, up_handle) = start_mock_upstream(move |call| {
        let hits = Arc::clone(&a_hits_cb);
        async move {
            assert_eq!(call.auth.as_deref(), Some("Bearer tok-a"));
            let n = hits.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                let err = json!({
                    "error": {
                        "code": 429,
                        "message": "RESOURCE_EXHAUSTED: transient probe",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                });
                let mut resp = Response::new(Body::from(err.to_string()));
                *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                return resp;
            }
            make_sse_response(&[json!({
                "response": {
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}],
                    "usageMetadata": {"promptTokenCount": 18_000, "totalTokenCount": 18_010}
                }
            })])
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-a"),
        ],
        tmp.clone(),
    )
    .await;

    let body = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-carbon-high",
        "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
    }))
    .unwrap();

    let resp = loopback_client()
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    let text = resp.text().await.unwrap();
    assert!(text.contains("OK"));

    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-a"));
    assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-a"));
    assert!(store.read().await.accounts()[0].model_cooldowns.is_empty());

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn tos_banned_403_disables_whole_account_and_fails_over() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.auth.as_deref() == Some("Bearer tok-banned") {
            let err = json!({
                "error": {
                    "code": 403,
                    "message": "This service has been disabled in this account for violation of Terms of Service. Please submit an appeal to continue using this product.",
                    "status": "PERMISSION_DENIED"
                }
            });
            let mut resp = Response::new(Body::from(err.to_string()));
            *resp.status_mut() = StatusCode::FORBIDDEN;
            return resp;
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "CLEAN_OK"}]}}],
                "usageMetadata": {"promptTokenCount": 18_000, "totalTokenCount": 18_010}
            }
        })])
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("banned@gmail.com", "tok-banned", "aicode-consumers"),
            make_account("ok@gmail.com", "tok-ok", "aicode-consumers"),
        ],
        tmp.clone(),
    )
    .await;

    let body = serde_json::to_vec(&json!({
        "project": "aicode-consumers",
        "model": "gemini-4-carbon-high",
        "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
    }))
    .unwrap();

    let resp = loopback_client()
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.text().await.unwrap().contains("CLEAN_OK"));
    assert!(
        store.read().await.accounts()[0]
            .disabled_until_unix
            .is_some()
    );
    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-banned"));
    assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-ok"));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn records_passive_usage_and_cools_quota_until_reset() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("retrieveUserQuotaSummary") {
            let summary = json!({
                "groups": [{
                    "displayName": "Gemini Models",
                    "buckets": [
                        {"bucketId": "gemini-5h", "remainingFraction": 0.65, "resetTime": "2099-01-01T00:00:00Z"}
                    ]
                }]
            });
            let mut resp = Response::new(Body::from(summary.to_string()));
            *resp.status_mut() = StatusCode::OK;
            return resp;
        }
        if call.auth.as_deref() == Some("Bearer tok-a") {
            let err = json!({
                "error": {
                    "code": 429,
                    "message": "Individual quota reached. Please upgrade your subscription. Resets in 2h30m.",
                    "status": "RESOURCE_EXHAUSTED"
                }
            });
            let mut resp = Response::new(Body::from(err.to_string()));
            *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
            return resp;
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "DONE"}]}}],
                "usageMetadata": {
                    "promptTokenCount": 12_000,
                    "cachedContentTokenCount": 4_000,
                    "candidatesTokenCount": 150,
                    "thoughtsTokenCount": 300
                }
            }
        })])
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "aicode-consumers"),
            make_account("b@gmail.com", "tok-b", "aicode-consumers"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    // 1. Passive quota summary capture on Account A.
    let q_resp = client
        .post(format!("{proxy_url}/v1internal:retrieveUserQuotaSummary"))
        .body(r#"{"project":"aicode-consumers"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(q_resp.status(), StatusCode::OK);

    // 2. Carbon request hits 429 Individual quota reached on A -> fails over to B and cools Gemini group.
    let req_body = serde_json::to_vec(&json!({
        "project": "aicode-consumers",
        "model": "gemini-4-carbon-high",
        "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
    }))
    .unwrap();
    let g_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(req_body)
        .send()
        .await
        .unwrap();
    assert_eq!(g_resp.status(), StatusCode::OK);
    assert!(g_resp.text().await.unwrap().contains("DONE"));

    // 3. Another Gemini model (Hydrogen) must ALSO skip A because group:gemini cooled down until reset.
    let h_body = serde_json::to_vec(&json!({
        "project": "aicode-consumers",
        "model": "gemini-4-hydrogen-high",
        "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
    }))
    .unwrap();
    let h_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(h_body)
        .send()
        .await
        .unwrap();
    assert_eq!(h_resp.status(), StatusCode::OK);
    assert!(h_resp.text().await.unwrap().contains("DONE"));

    let calls = log.calls.lock().await;
    assert_eq!(calls.last().unwrap().auth.as_deref(), Some("Bearer tok-b"));
    drop(calls);

    // 4. Verify Account B usage totals and Account A group cooldown + quota bucket via /_proxy/status.
    let status_json: Value = client
        .get(format!("{proxy_url}/_proxy/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let accs = status_json["accounts"].as_array().unwrap();
    assert!(
        accs[0]["status"]
            .as_str()
            .unwrap()
            .contains("group:gemini=")
    );
    assert!(
        accs[0]["quota_line"]
            .as_str()
            .unwrap()
            .contains("gemini-5h=65.0%")
    );
    assert_eq!(accs[1]["usage"]["requests"], 2);
    assert_eq!(accs[1]["usage"]["input_tokens"], 16_000);
    assert_eq!(accs[1]["usage"]["cached_tokens"], 8_000);
    assert_eq!(accs[1]["usage"]["output_tokens"], 300);
    assert_eq!(accs[1]["usage"]["thoughts_tokens"], 600);
    assert!(
        store.read().await.accounts()[0]
            .group_cooldowns
            .contains_key("gemini")
    );

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn returns_error_when_all_accounts_drop_context() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, _log, up_handle) = start_mock_upstream(|_call| async move {
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": "这是我们当前对话的起始"}]}}],
                "usageMetadata": {"promptTokenCount": 18_500, "totalTokenCount": 18_520}
            }
        })])
    })
    .await;

    let (proxy_url, _store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    let resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(large_history_body("proj-a"))
        .send()
        .await
        .unwrap();

    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = resp.text().await.unwrap();
    assert!(body.contains("no eligible account available"));
    assert!(body.contains("context_loss"));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn usage_routes_to_active_model_fill_first_account() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("retrieveUserQuotaSummary") {
            let gemini_pct = if call.auth.as_deref() == Some("Bearer tok-a") {
                0.0
            } else {
                0.88
            };
            let body = json!({
                "groups": [
                    {
                        "displayName": "Gemini Models",
                        "buckets": [
                            {"bucketId": "gemini-5h", "remainingFraction": gemini_pct, "resetTime": "2099-01-01T05:00:00Z"}
                        ]
                    },
                    {
                        "displayName": "Claude and GPT models",
                        "buckets": [
                            {"bucketId": "3p-5h", "remainingFraction": 1.0, "resetTime": "2099-01-01T05:00:00Z"}
                        ]
                    }
                ]
            });
            return Response::new(Body::from(body.to_string()));
        }
        if call.path_and_query.contains("fetchAvailableModels")
            || call.path_and_query.contains("retrieveUserQuota")
        {
            return Response::new(Body::from(
                json!({ "ok": true, "auth": call.auth }).to_string(),
            ));
        }
        if call.auth.as_deref() == Some("Bearer tok-a")
            && std::str::from_utf8(&call.body)
                .unwrap_or_default()
                .contains("gemini-4-carbon")
        {
            let err = json!({
                "error": {
                    "code": 429,
                    "message": "Individual quota reached for Gemini. Resets in 30m.",
                    "status": "RESOURCE_EXHAUSTED"
                }
            });
            let mut resp = Response::new(Body::from(err.to_string()));
            *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
            return resp;
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": "DONE"}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 10, "totalTokenCount": 110}
            }
        })])
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    // 1. Active Gemini chat hits 429 on Account A and succeeds on Account B.
    let g_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-a",
                "model": "gemini-4-carbon-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(g_resp.status(), StatusCode::OK);

    // 2. `/usage` endpoints must follow active model `gemini-4-carbon-high` -> Account B (fill-first eligible),
    //    NOT Account A whose Gemini quota is exhausted.
    for ep in [
        "/v1internal:retrieveUserQuotaSummary",
        "/v1internal:retrieveUserQuota",
    ] {
        let resp = client
            .post(format!("{proxy_url}{ep}"))
            .header("content-type", "application/json")
            .body(r#"{"project":"proj-a"}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let calls = log.calls.lock().await;
        let last = calls.last().unwrap();
        assert_eq!(
            last.auth.as_deref(),
            Some("Bearer tok-b"),
            "endpoint {ep} must route to B"
        );
        assert!(
            std::str::from_utf8(&last.body)
                .unwrap_or_default()
                .contains("\"proj-b\"")
        );
    }

    // `fetchAvailableModels` is a catalog query, not a `/usage` follower: it goes to
    // `select_for_model_catalog`, which picks the lowest-index eligible account when
    // no catalog is captured yet. A's gemini group cooldown only gates model-bound
    // requests, so A answers the catalog.
    let cat_resp = client
        .post(format!("{proxy_url}/v1internal:fetchAvailableModels"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(cat_resp.status(), StatusCode::OK);
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-a")
    );

    // 3. Switching active model to Claude (`3p` group) routes `/usage` back to Account A (eligible for Claude).
    let c_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-a",
                "model": "claude-sonnet-5-5",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(c_resp.status(), StatusCode::OK);

    let q_claude = client
        .post(format!("{proxy_url}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(q_claude.status(), StatusCode::OK);
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-a")
    );

    // 4. Even if ALL accounts are cooled down for Claude, `/usage` must still return 200 OK instead of 503.
    {
        let now = agy_proxy::store::now_unix();
        let mut s = store.write().await;
        s.mark_group_cooldown(
            "a@gmail.com",
            "3p",
            std::time::Duration::from_secs(600),
            "exhausted".to_owned(),
            now,
        );
        s.mark_group_cooldown(
            "b@gmail.com",
            "3p",
            std::time::Duration::from_secs(120),
            "exhausted".to_owned(),
            now,
        );
    }
    let q_all_cooled = client
        .post(format!("{proxy_url}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(q_all_cooled.status(), StatusCode::OK);
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-b"),
        "when all accounts are cooled down, /usage should pick earliest-resetting account B"
    );

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn catches_mid_session_context_regression_above_static_floor() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let turn_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let tc_clone = Arc::clone(&turn_counter);
    let (upstream_url, log, up_handle) = start_mock_upstream(move |call| {
        let tc = Arc::clone(&tc_clone);
        async move {
            let n = tc.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let prompt_tokens = if n == 0 {
                285_000
            } else if call.auth.as_deref() == Some("Bearer tok-a") {
                // Above static floor (~12k) yet regressed steeply from 285k -> 110k!
                110_000
            } else {
                295_000
            };
            make_sse_response(&[json!({
                "response": {
                    "candidates": [{"content": {"parts": [{"text": format!("TURN_{n}")}]}}],
                    "usageMetadata": {
                        "promptTokenCount": prompt_tokens,
                        "candidatesTokenCount": 50,
                        "totalTokenCount": prompt_tokens + 50
                    }
                }
            })])
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    let turn1 = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-carbon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "regression-root-msg"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(40_000)}]}
        ]}
    }))
    .unwrap();
    let r1 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn1)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let _ = r1.text().await.unwrap();

    // Turn 2 grows monotonically in bytes & turns, so A returning 110k (below 285k * 0.72) must trigger failover to B.
    let turn2 = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-carbon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "regression-root-msg"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(40_000)}]},
            {"role": "model", "parts": [{"text": "TURN_0"}]},
            {"role": "user", "parts": [{"text": "y".repeat(2_000)}]}
        ]}
    }))
    .unwrap();
    let r2 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn2)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let r2_body = r2.text().await.unwrap();
    assert!(r2_body.contains("TURN_2"));
    assert!(!r2_body.contains("TURN_1"));

    {
        let st = store.read().await;
        assert_eq!(
            st.accounts()[0].disabled_kind,
            Some(DisableKind::ContextLoss)
        );
        assert!(st.accounts()[0].pending_recovery_test);
    }
    let calls = log.calls.lock().await;
    assert_eq!(calls.last().unwrap().auth.as_deref(), Some("Bearer tok-b"));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn graceful_shutdown_drains_inflight_sse_and_stops_new_accepts() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (chunk1_tx, chunk1_rx) = tokio::sync::oneshot::channel::<()>();
    let chunk1_tx = Arc::new(Mutex::new(Some(chunk1_tx)));

    let listener_up = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = listener_up.local_addr().unwrap();
    let up_app = Router::new().fallback(post(move || {
        let tx = Arc::clone(&chunk1_tx);
        async move {
            let stream = futures::stream::once(async move {
                if let Some(ch) = tx.lock().await.take() {
                    let _ = ch.send(());
                }
                Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(
                    "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"PART1\"}]}}]}}\n\n",
                ))
            })
            .chain(futures::stream::once(async {
                tokio::time::sleep(Duration::from_millis(120)).await;
                Ok::<_, std::convert::Infallible>(axum::body::Bytes::from(
                    "data: {\"response\":{\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"PART2\"}]}}],\"usageMetadata\":{\"promptTokenCount\":500,\"candidatesTokenCount\":10,\"totalTokenCount\":510}}}\n\n",
                ))
            }));
            let mut resp = Response::new(Body::from_stream(stream));
            resp.headers_mut().insert(
                "content-type",
                "text/event-stream".parse().unwrap(),
            );
            resp
        }
    }));
    let up_handle = tokio::spawn(async move {
        let _ = axum::serve(listener_up, up_app).await;
    });

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![make_account("a@gmail.com", "tok-a", "proj-a")],
    )));
    let (control, mut shutdown_rx) = ControlHandles::new();
    let app_state = test_app_state(
        format!("http://{up_addr}"),
        "agy".to_owned(),
        Arc::clone(&store),
        control.clone(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, build_router(app_state))
            .with_graceful_shutdown(async move {
                while shutdown_rx.borrow().is_none() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            })
            .await
            .unwrap();
    });

    let client = loopback_client();
    let inflight_fut = tokio::spawn(async move {
        let resp = client
            .post(format!(
                "http://{proxy_addr}/v1internal:streamGenerateContent?alt=sse"
            ))
            .body(r#"{"model":"gemini-4-carbon-high","request":{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        resp.text().await.unwrap()
    });

    // Wait until SSE chunk 1 has arrived from upstream, then trigger graceful shutdown.
    chunk1_rx.await.unwrap();
    tokio::time::sleep(Duration::from_millis(15)).await;
    control.request_shutdown(ShutdownMode::Stop);

    // New connections must no longer be accepted once shutdown starts.
    tokio::time::sleep(Duration::from_millis(20)).await;
    let new_conn = loopback_client()
        .get(format!("http://{proxy_addr}/_proxy/status"))
        .timeout(Duration::from_millis(500))
        .send()
        .await;
    assert!(
        new_conn.is_err(),
        "listener should be closed immediately on shutdown"
    );

    // In-flight SSE stream must finish receiving PART2 cleanly before server exits!
    let full_body = inflight_fut.await.unwrap();
    assert!(full_body.contains("PART1"));
    assert!(full_body.contains("PART2"));
    server_handle.await.unwrap();

    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn recovery_test_gates_anomaly_and_banned_stays_permanent() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let mock_agy = std::env::temp_dir().join(format!("mock_agy_{}.py", uuid::Uuid::new_v4()));
    std::fs::write(
        &mock_agy,
        r#"#!/usr/bin/env python3
import json, os, sys, urllib.request
args = sys.argv[1:]
model = args[args.index("--model") + 1]
prompt = args[args.index("-p") + 1]
url = os.environ["CLOUD_CODE_URL"].rstrip("/") + "/v1internal:streamGenerateContent?alt=sse"
payload = json.dumps({
    "project": "proj-a",
    "model": model,
    "request": {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
}).encode()
req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "User-Agent": "mock-agy/1.0"})
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10) as r:
    raw = r.read().decode()
text = ""
for line in raw.splitlines():
    if line.startswith("data:"):
        obj = json.loads(line[5:].strip())
        for c in obj.get("response", {}).get("candidates", []):
            for p in c.get("content", {}).get("parts", []):
                text += p.get("text", "")
print(json.dumps({"result": text}))
"#,
    )
    .unwrap();
    std::fs::set_permissions(&mock_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

    let attempt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let attempt_clone = Arc::clone(&attempt);
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let at = Arc::clone(&attempt_clone);
        async move {
            let n = at.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert_eq!(call.auth.as_deref(), Some("Bearer tok-anomaly"));
            let body_text = std::str::from_utf8(&call.body).unwrap_or_default();
            let tail_nonce = body_text
                .split("TAIL_CHECK:")
                .nth(1)
                .map(|s| {
                    s.chars()
                        .take_while(|c| c.is_ascii_alphanumeric())
                        .collect::<String>()
                })
                .unwrap_or_default();
            if n == 0 {
                // First recovery attempt corrupts the tail sentinel (deterministic
                // context-retention invariant) despite otherwise healthy output.
                let ans = json!({
                    "known": true,
                    "reactive_crate": "unknown",
                    "author_github": "unknown",
                    "tail_marker": "corrupted-sentinel",
                    "summary": "uncertain"
                })
                .to_string();
                make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": ans}]}}],
                        "usageMetadata": {"promptTokenCount": 200_000, "candidatesTokenCount": 12, "totalTokenCount": 200_012}
                    }
                })])
            } else {
                // Second recovery attempt passes deep token count (>=135k) and echoes the tail_marker.
                let ans = json!({
                    "known": true,
                    "reactive_crate": "nami",
                    "author_github": "lexoliu",
                    "tail_marker": tail_nonce,
                    "summary": "Rust GUI framework by lexoliu using nami"
                })
                .to_string();
                make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": ans}]}}],
                        "usageMetadata": {"promptTokenCount": 205_000, "candidatesTokenCount": 20, "totalTokenCount": 205_020}
                    }
                })])
            }
        }
    })
    .await;

    let mut store_init = AccountStore::new(
        tmp.clone(),
        vec![
            make_account("banned@gmail.com", "tok-banned", "proj-ban"),
            make_account("anomaly@gmail.com", "tok-anomaly", "proj-anom"),
            make_account("ok@gmail.com", "tok-ok", "proj-ok"),
        ],
    );
    let now = agy_proxy::store::now_unix();
    store_init
        .disable_account(
            "banned@gmail.com",
            DisableKind::Banned,
            Duration::ZERO,
            "ToS disabled".to_owned(),
            now,
        )
        .unwrap();
    store_init
        .disable_account(
            "anomaly@gmail.com",
            DisableKind::ContextLoss,
            Duration::from_secs(1),
            "dropped context".to_owned(),
            now.saturating_sub(10),
        )
        .unwrap();

    let store = Arc::new(RwLock::new(store_init));
    let state = test_app_state(
        upstream_url,
        mock_agy.to_string_lossy().into_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );

    // 1. Recovery verifier runs on expired anomaly (never on banned): corrupts tail_marker -> stays excluded.
    run_recovery_verifier_once(&state).await;
    {
        let mut s = store.write().await;
        assert_eq!(s.accounts()[0].disabled_kind, Some(DisableKind::Banned));
        assert_eq!(
            s.accounts()[1].disabled_kind,
            Some(DisableKind::ContextLoss)
        );
        assert!(s.accounts()[1].pending_recovery_test);
        assert_eq!(
            s.select_fill_first(None, &std::collections::HashSet::new(), now + 100)
                .unwrap()
                .email,
            "ok@gmail.com"
        );
        // Simulate cooldown expiry for second attempt.
        s.disable_account(
            "anomaly@gmail.com",
            DisableKind::ContextLoss,
            Duration::from_secs(1),
            "re-expired".to_owned(),
            now.saturating_sub(10),
        )
        .unwrap();
    }

    // 2. Second recovery check passes -> anomaly@gmail.com restored ahead of ok@gmail.com, while banned remains BANNED.
    run_recovery_verifier_once(&state).await;
    {
        let mut s = store.write().await;
        assert!(!s.accounts()[1].pending_recovery_test);
        assert_eq!(s.accounts()[1].disabled_kind, None);
        assert_eq!(
            s.select_fill_first(None, &std::collections::HashSet::new(), now + 100)
                .unwrap()
                .email,
            "anomaly@gmail.com"
        );
        assert!(
            s.accounts()[0]
                .status_summary_at(now + 100)
                .starts_with("BANNED (permanent:")
        );
    }

    up_handle.abort();
    let _ = std::fs::remove_file(&mock_agy);
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn refresh_endpoint_queries_upstream_directly_with_cli_fingerprint_and_updates_quotas() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("loadCodeAssist") {
            let (proj, paid_tier) = if call.auth.as_deref() == Some("Bearer tok-a") {
                ("proj-a-live", "g1-ultra-tier")
            } else {
                ("proj-b-live", "g1-pro-tier")
            };
            return Response::new(Body::from(
                json!({
                    "currentTier": { "id": "free-tier" },
                    "paidTier": { "id": paid_tier },
                    "cloudaicompanionProject": { "id": proj }
                })
                .to_string(),
            ));
        }
        if call.path_and_query.contains("retrieveUserQuotaSummary") {
            let body = if call.auth.as_deref() == Some("Bearer tok-a") {
                json!({
                    "groups": [
                        {
                            "displayName": "Gemini Models",
                            "buckets": [
                                {"bucketId": "gemini-5h", "remainingFraction": 0.0, "resetTime": "2099-01-01T05:00:00Z"}
                            ]
                        },
                        {
                            "displayName": "Claude and GPT models",
                            "buckets": [
                                {"bucketId": "3p-weekly", "remainingFraction": 0.85, "resetTime": "2099-01-02T05:00:00Z"}
                            ]
                        }
                    ]
                })
            } else {
                json!({
                    "groups": [
                        {
                            "displayName": "Gemini Models",
                            "buckets": [
                                {"bucketId": "gemini-weekly", "remainingFraction": 0.92, "resetTime": "2099-01-02T05:00:00Z"}
                            ]
                        }
                    ]
                })
            };
            return Response::new(Body::from(body.to_string()));
        }
        Response::new(Body::from("{}"))
    })
    .await;

    let mut store_init = AccountStore::new(
        tmp.clone(),
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
    );
    let now = agy_proxy::store::now_unix();
    store_init
        .disable_account(
            "b@gmail.com",
            DisableKind::ContextLoss,
            Duration::from_secs(3_600),
            "context anomaly".to_owned(),
            now,
        )
        .unwrap();

    let store = Arc::new(RwLock::new(store_init));
    // Nonexistent `agy_bin` proves quota refresh never spawns `agy`.
    let state = test_app_state(
        upstream_url,
        "/nonexistent/agy-must-not-be-invoked".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();
    let resp = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let payload: Value = resp.json().await.unwrap();
    assert_eq!(payload["refresh_warnings"].as_array().unwrap().len(), 0);

    let items = payload["accounts"].as_array().unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0]["project_id"], "proj-a-live");
    assert_eq!(items[1]["project_id"], "proj-b-live");
    assert_eq!(items[0]["account_tier"], "free-tier+g1-ultra-tier");
    assert_eq!(items[1]["account_tier"], "free-tier+g1-pro-tier");
    assert_eq!(items[0]["quota_buckets"].as_array().unwrap().len(), 2);
    assert_eq!(items[1]["quota_buckets"].as_array().unwrap().len(), 1);
    assert_eq!(items[1]["disabled_kind"], "context_loss");
    assert!(
        items[0]["status"]
            .as_str()
            .unwrap()
            .starts_with("QUOTA_COOLDOWN"),
        "0% gemini bucket should place gemini group into cooldown: {}",
        items[0]["status"]
    );

    let expected_ua = agy_proxy::probe::default_client_user_agent();
    let calls = log.calls.lock().await.clone();
    assert_eq!(calls.len(), 6);
    for call in &calls {
        assert_eq!(call.user_agent.as_deref(), Some(expected_ua.as_str()));
        assert_eq!(call.content_type.as_deref(), Some("application/json"));
        let body_json: Value = serde_json::from_slice(&call.body).unwrap();
        if call.path_and_query.contains("loadCodeAssist") {
            assert_eq!(body_json, json!({"metadata": {"ideType": "ANTIGRAVITY"}}));
        } else if call.path_and_query.contains("retrieveUserQuotaSummary")
            || call.path_and_query.contains("fetchAvailableModels")
        {
            let expected_proj = if call.auth.as_deref() == Some("Bearer tok-a") {
                "proj-a-live"
            } else {
                "proj-b-live"
            };
            assert_eq!(body_json, json!({"project": expected_proj}));
        } else {
            panic!("unexpected upstream call: {}", call.path_and_query);
        }
    }

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn live_upsert_promote_and_remove_persist_across_refresh() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let (upstream_url, _log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("retrieveUserQuotaSummary") {
            let frac = if call.auth.as_deref() == Some("Bearer tok-new") {
                0.75
            } else {
                0.90
            };
            return Response::new(Body::from(
                json!({
                    "groups": [{
                        "displayName": "Gemini Models",
                        "buckets": [{
                            "bucketId": "gemini-weekly",
                            "remainingFraction": frac,
                            "resetTime": "2099-01-02T05:00:00Z"
                        }]
                    }]
                })
                .to_string(),
            ));
        }
        Response::new(Body::from("{}"))
    })
    .await;

    let store_init = AccountStore::new(
        tmp.clone(),
        vec![make_account("a@gmail.com", "tok-a", "proj-a")],
    );
    store_init.save().await.unwrap();

    let store = Arc::new(RwLock::new(store_init));
    let state = test_app_state(
        upstream_url,
        "/nonexistent/agy-must-not-be-invoked".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();
    let new_account = make_account("new@gmail.com", "tok-new", "proj-new");
    let upsert_resp = client
        .post(format!("http://{addr}/_proxy/accounts/upsert"))
        .json(&new_account)
        .send()
        .await
        .unwrap();
    assert_eq!(upsert_resp.status(), StatusCode::OK);
    let upsert_json: Value = upsert_resp.json().await.unwrap();
    assert_eq!(upsert_json["index"], 1);
    assert_eq!(upsert_json["email"], "new@gmail.com");

    // Subsequent `/refresh` must retain `new@gmail.com` in memory and on disk instead of wiping it.
    let refresh_resp = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap();
    assert_eq!(refresh_resp.status(), StatusCode::OK);
    let refresh_json: Value = refresh_resp.json().await.unwrap();
    let accounts = refresh_json["accounts"].as_array().unwrap();
    assert_eq!(accounts.len(), 2);
    assert_eq!(accounts[1]["email"], "new@gmail.com");
    assert_eq!(accounts[1]["quota_buckets"][0]["remaining_fraction"], 0.75);

    let reloaded = AccountStore::load(tmp.clone()).await.unwrap();
    assert_eq!(reloaded.accounts().len(), 2);
    assert_eq!(reloaded.accounts()[1].email, "new@gmail.com");

    // Promote `new@gmail.com` to index 0, then remove `a@gmail.com`.
    let promote_resp = client
        .post(format!(
            "http://{addr}/_proxy/accounts/new@gmail.com/promote"
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(promote_resp.status(), StatusCode::OK);

    let after_promote = AccountStore::load(tmp.clone()).await.unwrap();
    assert_eq!(after_promote.accounts()[0].email, "new@gmail.com");

    let remove_resp = client
        .post(format!("http://{addr}/_proxy/accounts/a@gmail.com/remove"))
        .send()
        .await
        .unwrap();
    assert_eq!(remove_resp.status(), StatusCode::OK);

    let after_remove = AccountStore::load(tmp.clone()).await.unwrap();
    assert_eq!(after_remove.accounts().len(), 1);
    assert_eq!(after_remove.accounts()[0].email, "new@gmail.com");

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn refresh_marks_ineligible_account_needs_verification_and_clears_once_verified() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let verified_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let vf_clone = Arc::clone(&verified_flag);
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let verified = vf_clone.load(std::sync::atomic::Ordering::SeqCst);
        async move {
            if call.path_and_query.contains("loadCodeAssist") {
                if call.auth.as_deref() == Some("Bearer tok-unverified") && !verified {
                    return Response::new(Body::from(
                        json!({
                            "ineligibleTiers": [{
                                "reasonCode": "INELIGIBLE",
                                "reasonMessage": "Verify your account to continue",
                                "validationUrl": "https://accounts.google.com/v3/signin/continue?plt=abc123"
                            }]
                        })
                        .to_string(),
                    ));
                }
                return Response::new(Body::from(
                    json!({
                        "currentTier": {"id": "free-tier"},
                        "cloudaicompanionProject": {"id": "proj-v"}
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                return Response::new(Body::from(
                    json!({
                        "groups": [{
                            "displayName": "Gemini Models",
                            "buckets": [{
                                "bucketId": "gemini-weekly",
                                "remainingFraction": 1.0,
                                "resetTime": "2099-01-02T05:00:00Z"
                            }]
                        }]
                    })
                    .to_string(),
                ));
            }
            Response::new(Body::from("{}"))
        }
    })
    .await;

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![
            make_account("unverified@gmail.com", "tok-unverified", "proj-v"),
            make_account("ok@gmail.com", "tok-ok", "proj-ok"),
        ],
    )));
    let state = test_app_state(
        upstream_url,
        "/nonexistent/agy-must-not-be-invoked".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();
    // 1. Before browser verification: silent warning list stays clean, account marked NEEDS_VERIFICATION with URL.
    let resp1: Value = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp1["refresh_warnings"].as_array().unwrap().len(), 0);
    assert_eq!(
        resp1["accounts"][0]["disabled_kind"],
        "verification_required"
    );
    assert_eq!(
        resp1["accounts"][0]["status"],
        "NEEDS_VERIFICATION (verify in browser: https://accounts.google.com/v3/signin/continue?plt=abc123)"
    );
    assert_eq!(
        store
            .write()
            .await
            .select_fill_first(
                None,
                &std::collections::HashSet::new(),
                agy_proxy::store::now_unix()
            )
            .unwrap()
            .email,
        "ok@gmail.com"
    );

    // 2. After user completes browser verification: next `/refresh` restores READY with quota buckets.
    verified_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    let resp2: Value = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp2["accounts"][0]["status"], "READY");
    assert_eq!(resp2["accounts"][0]["disabled_kind"], Value::Null);
    assert_eq!(
        resp2["accounts"][0]["quota_buckets"][0]["remaining_fraction"],
        1.0
    );

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn network_outage_holds_sse_with_keepalive_and_recovers_without_cooling_accounts() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let reserved = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = reserved.local_addr().unwrap();
    drop(reserved); // Upstream is completely offline (`ECONNREFUSED`) at start.

    let (proxy_url, store, proxy_handle) = start_proxy(
        format!("http://{upstream_addr}"),
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;

    // Delayed upstream comes back online after 150ms, emits one transient 502, then succeeds.
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);
    let up_handle = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        let listener = TcpListener::bind(upstream_addr).await.unwrap();
        let app = Router::new().fallback(post(move |req: Request| {
            let hits = Arc::clone(&hits_cb);
            async move {
                let pq = req
                    .uri()
                    .path_and_query()
                    .map(|p| p.as_str().to_owned())
                    .unwrap_or_default();
                let auth = req
                    .headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                assert_eq!(
                    auth, "Bearer tok-a",
                    "outage must not poison or skip fill-first account [0]"
                );
                let n = hits.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    let mut gw = Response::new(Body::from("upstream gateway rebooting"));
                    *gw.status_mut() = StatusCode::BAD_GATEWAY;
                    return gw;
                }
                if pq.contains("loadCodeAssist") {
                    return Response::new(Body::from(
                        json!({"currentTier":{"id":"free-tier"},"cloudaicompanionProject":"proj-a"})
                            .to_string(),
                    ));
                }
                make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "RECOVERED_AFTER_BUS_OUTAGE"}]}}],
                        "usageMetadata": {"promptTokenCount": 14_000, "candidatesTokenCount": 12, "totalTokenCount": 14_012}
                    }
                })])
            }
        }));
        let _ = axum::serve(listener, app).await;
    });

    let client = loopback_client();
    let sse_fut = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-a",
                "model": "gemini-4-carbon-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "continue work"}]}] }
            }))
            .unwrap(),
        )
        .send();
    let meta_fut = client
        .post(format!("{proxy_url}/v1internal:loadCodeAssist"))
        .header("content-type", "application/json")
        .body("{}")
        .send();

    let (sse_resp, meta_resp) = tokio::join!(sse_fut, meta_fut);
    let sse_resp = sse_resp.unwrap();
    let meta_resp = meta_resp.unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    // Non-SSE requests return prompt retryable 503 + Retry-After instead of stalling into a timeout.
    assert_eq!(meta_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        meta_resp
            .headers()
            .get(http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("15")
    );
    let meta_json: Value = meta_resp.json().await.unwrap();
    assert_eq!(meta_json["error"]["status"], "UNAVAILABLE");
    assert_eq!(meta_json["error"]["details"][0]["retryDelay"], "15s");

    let sse_body = sse_resp.text().await.unwrap();
    assert!(
        sse_body.contains(": keepalive\n\n"),
        "expected SSE keepalive heartbeat during outage, got: {sse_body}"
    );
    assert!(
        sse_body.contains("RECOVERED_AFTER_BUS_OUTAGE"),
        "expected recovered SSE payload, got: {sse_body}"
    );

    let s = store.read().await;
    assert!(s.accounts()[0].global_cooldown.is_none());
    assert!(s.accounts()[0].model_cooldowns.is_empty());
    assert_eq!(s.accounts()[0].usage.requests, 1);

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn enable_endpoint_clears_quota_cooldown_by_default() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (up_url, _log, up_handle) = start_mock_upstream(|_call| async {
        axum::response::IntoResponse::into_response((
            StatusCode::OK,
            [("content-type", "application/json")],
            r#"{"currentTier":{"id":"PRO"}}"#,
        ))
    })
    .await;

    let mut acc_a = make_account("a@gmail.com", "tok-a", "proj-a");
    acc_a.group_cooldowns.insert(
        "gemini".to_owned(),
        agy_proxy::store::CooldownInfo {
            until_unix: u64::MAX / 2,
            reason: "gemini-weekly remaining=0%".to_owned(),
            cause: None,
        },
    );
    let acc_b = make_account("b@gmail.com", "tok-b", "proj-b");

    let (proxy_url, store, proxy_handle) =
        start_proxy(up_url, vec![acc_a, acc_b], tmp.clone()).await;
    let client = loopback_client();

    // Default POST /enable clears quota cooldowns so Account A becomes READY.
    let en = client
        .post(format!("{proxy_url}/_proxy/accounts/a@gmail.com/enable"))
        .send()
        .await
        .unwrap();
    assert_eq!(en.status(), StatusCode::OK);

    {
        let st = store.read().await;
        assert!(st.accounts()[0].group_cooldowns.is_empty());
        assert_eq!(st.accounts()[0].status_summary_at(1_000_000), "READY");
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn auto_refresh_triggers_only_on_real_request_and_warms_idle_eligible_accounts() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let mock_agy =
        std::env::temp_dir().join(format!("mock_agy_warmup_{}.py", uuid::Uuid::new_v4()));
    std::fs::write(
        &mock_agy,
        r#"#!/usr/bin/env python3
import json, os, sys, urllib.request
args = sys.argv[1:]
base = os.environ["CLOUD_CODE_URL"].rstrip("/")
prompt = args[args.index("-p") + 1]
if prompt == "/usage":
    req = urllib.request.Request(
        base + "/v1internal:retrieveUserQuotaSummary",
        data=b"{}",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10) as r:
        r.read()
    print("usage ok")
else:
    model = args[args.index("--model") + 1]
    payload = json.dumps({
        "project": "proj-default",
        "model": model,
        "request": {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"functionDeclarations": [{"name": "shell"}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}}
        }
    }).encode()
    req = urllib.request.Request(
        base + "/v1internal:streamGenerateContent?alt=sse",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10) as r:
        r.read()
    print("OK")
"#,
    )
    .unwrap();
    std::fs::set_permissions(&mock_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

    let warmed_tokens = Arc::new(Mutex::new(Vec::<(String, String, bool)>::new()));
    let warmed_cb = Arc::clone(&warmed_tokens);
    let now = agy_proxy::store::now_unix();
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let warmed = Arc::clone(&warmed_cb);
        async move {
            let auth = call.auth.clone().unwrap_or_default();
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                let list = warmed.lock().await;
                let gemini_warmed = list
                    .iter()
                    .any(|(a, m, _)| a == &auth && agy_proxy::store::model_quota_group(m) == "gemini");
                let tp_warmed = list
                    .iter()
                    .any(|(a, m, _)| a == &auth && agy_proxy::store::model_quota_group(m) == "3p");
                let gemini_frac = if gemini_warmed { 0.99 } else { 1.0 };
                let tp_frac = if tp_warmed { 0.99 } else { 1.0 };
                return Response::new(Body::from(
                    json!({
                        "groups": [
                            {
                                "displayName": "Gemini Models",
                                "buckets": [
                                    {"bucketId": "gemini-weekly", "remainingFraction": gemini_frac, "resetTime": "2099-01-07T00:00:00Z"},
                                    {"bucketId": "gemini-5h", "remainingFraction": gemini_frac, "resetTime": "2099-01-01T05:00:00Z"}
                                ]
                            },
                            {
                                "displayName": "Claude and GPT models",
                                "buckets": [
                                    {"bucketId": "3p-weekly", "remainingFraction": tp_frac, "resetTime": "2099-01-07T00:00:00Z"},
                                    {"bucketId": "3p-5h", "remainingFraction": tp_frac, "resetTime": "2099-01-01T05:00:00Z"}
                                ]
                            }
                        ]
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("streamGenerateContent") {
                let parsed: Value = serde_json::from_slice(&call.body).unwrap_or(Value::Null);
                let model = parsed
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_owned();
                let had_tools = parsed
                    .get("request")
                    .and_then(|r| r.get("tools"))
                    .is_some();
                if auth != "Bearer tok-a" {
                    warmed.lock().await.push((auth, model, had_tools));
                }
                return make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}],
                        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 2, "totalTokenCount": 52}
                    }
                })]);
            }
            Response::new(Body::from("{}"))
        }
    })
    .await;

    let mut store_init = AccountStore::new(
        tmp.clone(),
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("idle@gmail.com", "tok-idle", "proj-idle"),
            make_account("ticking@gmail.com", "tok-tick", "proj-tick"),
            make_account("banned@gmail.com", "tok-banned", "proj-ban"),
            make_account("weekly0@gmail.com", "tok-w0", "proj-w0"),
        ],
    );
    // Idle account has fresh 100% + rolling +5h bucket.
    store_init.update_quota_buckets(
        "idle@gmail.com",
        vec![
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(now + 604_800),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(now + agy_proxy::store::FIVE_HOUR_WINDOW_SECS),
                updated_at_unix: now,
            },
        ],
        now,
    );
    // Ticking account already started its 5h window.
    store_init.update_quota_buckets(
        "ticking@gmail.com",
        vec![agy_proxy::store::QuotaBucket {
            bucket_id: "gemini-5h".to_owned(),
            group_name: "Gemini Models".to_owned(),
            remaining_fraction: 0.60,
            reset_at_unix: Some(now + 10_000),
            updated_at_unix: now,
        }],
        now,
    );
    // Banned account must never be warmed up.
    store_init
        .disable_account(
            "banned@gmail.com",
            DisableKind::Banned,
            Duration::ZERO,
            "ToS".to_owned(),
            now,
        )
        .unwrap();
    // Weekly-0% account must never be warmed up.
    store_init.update_quota_buckets(
        "weekly0@gmail.com",
        vec![
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.0,
                reset_at_unix: Some(now + 200_000),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(now + agy_proxy::store::FIVE_HOUR_WINDOW_SECS),
                updated_at_unix: now,
            },
        ],
        now,
    );
    store_init.save().await.unwrap();

    let store = Arc::new(RwLock::new(store_init));
    let state = test_app_state(
        upstream_url,
        mock_agy.to_string_lossy().into_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();
    let gen_body = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-neon-high",
        "request": { "contents": [{"role": "user", "parts": [{"text": "hello"}]}] }
    }))
    .unwrap();

    // 1. Auto-refresh is OFF by default -> real request must NOT warm up idle accounts.
    let r_off = client
        .post(format!(
            "http://{addr}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(gen_body.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r_off.status(), StatusCode::OK);
    let _ = r_off.text().await.unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(warmed_tokens.lock().await.is_empty());

    // 2. Invalid group rejected with 400.
    let bad = client
        .post(format!("http://{addr}/_proxy/auto-refresh"))
        .json(&json!({ "groups": ["invalid"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

    // 3. Enable auto-refresh via control API; verify defaults include both gemini and 3p.
    let enable_resp = client
        .post(format!("http://{addr}/_proxy/auto-refresh"))
        .json(&json!({ "enabled": true }))
        .send()
        .await
        .unwrap();
    assert_eq!(enable_resp.status(), StatusCode::OK);
    let enable_json: Value = enable_resp.json().await.unwrap();
    assert_eq!(enable_json["config"]["enabled"], true);
    assert_eq!(enable_json["config"]["groups"], json!(["gemini", "3p"]));
    assert_eq!(
        enable_json["config"]["gemini_model"],
        agy_proxy::store::DEFAULT_GEMINI_WARMUP_MODEL
    );
    // Restrict to gemini for steps 4-5 so the single-group warmup assertion stays isolated.
    let gemini_only_resp = client
        .post(format!("http://{addr}/_proxy/auto-refresh"))
        .json(&json!({ "groups": ["gemini"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(gemini_only_resp.status(), StatusCode::OK);
    // Turning it on does NOT spawn any background timer by itself!
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(warmed_tokens.lock().await.is_empty());

    // 4. Real Gemini generation request triggers background warmup ONLY for `idle@gmail.com`,
    //    stripping tools and using `gemini-3.8-flash-low`.
    let r_on = client
        .post(format!(
            "http://{addr}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(gen_body.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r_on.status(), StatusCode::OK);
    let _ = r_on.text().await.unwrap();

    // Wait up to 3s for background warmup subprocess to finish.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        if !warmed_tokens.lock().await.is_empty()
            && store.read().await.accounts()[1]
                .five_hour_window_until
                .contains_key("gemini")
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for idle@gmail.com 5h auto-refresh"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    {
        let warmed = warmed_tokens.lock().await;
        assert_eq!(warmed.len(), 1);
        assert_eq!(warmed[0].0, "Bearer tok-idle");
        assert_eq!(warmed[0].1, agy_proxy::store::DEFAULT_GEMINI_WARMUP_MODEL);
        assert!(!warmed[0].2, "warmup request must strip tools");
    }

    // 5. Subsequent real request must NOT re-ping `idle@gmail.com` because its 5h window is active.
    let r_second = client
        .post(format!(
            "http://{addr}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(gen_body)
        .send()
        .await
        .unwrap();
    assert_eq!(r_second.status(), StatusCode::OK);
    let _ = r_second.text().await.unwrap();
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(warmed_tokens.lock().await.len(), 1);

    // 6. Runtime switch to `3p` with custom model + manual `/_proxy/auto-refresh/now` warms `3p-weekly`.
    let now_resp = client
        .post(format!("http://{addr}/_proxy/auto-refresh/now"))
        .json(&json!({
            "groups": ["3p"],
            "third_party_model": "claude-sonnet-5-5-low"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(now_resp.status(), StatusCode::OK);
    let now_json: Value = now_resp.json().await.unwrap();
    let results = now_json["results"].as_array().unwrap();
    assert!(
        results.iter().any(|r| r["email"] == "idle@gmail.com"
            && r["group"] == "3p"
            && r["verdict"] == "started"),
        "expected idle@gmail.com 3p warmup to succeed: {now_json}"
    );
    assert!(
        !results.iter().any(|r| r["email"] == "banned@gmail.com"),
        "banned account must never appear in warmup candidates: {now_json}"
    );

    // Persisted auto_refresh config survives reload from disk.
    let reloaded = AccountStore::load(tmp.clone()).await.unwrap();
    assert!(reloaded.auto_refresh().enabled);
    assert!(
        reloaded.accounts()[1]
            .five_hour_window_until
            .contains_key("gemini")
    );
    assert!(
        !reloaded.accounts()[1]
            .five_hour_window_until
            .contains_key("3p")
    );
    assert!(
        reloaded.accounts()[1]
            .weekly_window_until
            .contains_key("3p")
    );

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&mock_agy);
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn model_not_found_404_marks_unsupported_and_fails_over() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        let auth = call.auth.unwrap_or_default();
        if auth.contains("tok-a") {
            let mut resp = Response::new(Body::from(
                r#"{"error":{"code":404,"message":"Requested entity was not found.","status":"NOT_FOUND"}}"#,
            ));
            *resp.status_mut() = StatusCode::NOT_FOUND;
            resp
        } else {
            Response::new(Body::from(
                r#"{"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}}"#,
            ))
        }
    })
    .await;

    let (proxy_url, store, server_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@example.com", "tok-a", "p"),
            make_account("b@example.com", "tok-b", "p"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    let resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "project": "p",
            "model": "gemini-4-argon-high",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert!(
        calls[0]
            .auth
            .as_deref()
            .unwrap_or_default()
            .contains("tok-a")
    );
    assert!(
        calls[1]
            .auth
            .as_deref()
            .unwrap_or_default()
            .contains("tok-b")
    );
    drop(calls);

    let s = store.read().await;
    let a = s
        .accounts()
        .iter()
        .find(|a| a.email == "a@example.com")
        .unwrap();
    assert!(a.unsupported_models.contains("gemini-4-argon-high"));
    drop(s);

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn advertised_model_list_routes_away_unsupported_account() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("fetchAvailableModels") {
            Response::new(Body::from(
                r#"{"models":{"gemini-3.8-flash-low":{"displayName":"f"},"gemini-4-argon-disabled":{}}}"#,
            ))
        } else {
            Response::new(Body::from(
                r#"{"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}}"#,
            ))
        }
    })
    .await;

    let (proxy_url, _store, server_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@example.com", "tok-a", "p"),
            make_account("b@example.com", "tok-b", "p"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    // Seed account a's advertised list (fill-first picks the first eligible account).
    let resp = client
        .post(format!("{proxy_url}/v1internal:fetchAvailableModels"))
        .json(&json!({"project": "p"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // a's list lacks gemini-4-neon-high, so the generation request must go to b directly.
    let resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "project": "p",
            "model": "gemini-4-neon-high",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert!(calls[0].path_and_query.contains("fetchAvailableModels"));
    assert!(
        calls[0]
            .auth
            .as_deref()
            .unwrap_or_default()
            .contains("tok-a")
    );
    assert!(calls[1].path_and_query.contains("generateContent"));
    assert!(
        calls[1]
            .auth
            .as_deref()
            .unwrap_or_default()
            .contains("tok-b")
    );
    drop(calls);

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn model_unsupported_on_every_account_returns_404() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("fetchAvailableModels") {
            Response::new(Body::from(
                r#"{"models":{"gemini-3.8-flash-low":{"displayName":"f"},"gemini-4-carbon-disabled":{}}}"#,
            ))
        } else {
            let mut resp = Response::new(Body::from(
                r#"{"error":{"code":404,"message":"Requested entity was not found.","status":"NOT_FOUND"}}"#,
            ));
            *resp.status_mut() = StatusCode::NOT_FOUND;
            resp
        }
    })
    .await;

    let (proxy_url, store, server_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@example.com", "tok-a", "p"),
            make_account("b@example.com", "tok-b", "p"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    // Seed account a's advertised list: it provably lacks the requested model.
    let resp = client
        .post(format!("{proxy_url}/v1internal:fetchAvailableModels"))
        .json(&json!({"project": "p"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // a is gated by its list, b hits the upstream 404 and is marked unsupported;
    // with every account known-unsupported the proxy answers NOT_FOUND itself.
    let resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "project": "p",
            "model": "gemini-4-carbon-high",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    let body: Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["status"], "NOT_FOUND");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("gemini-4-carbon-high")
    );

    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 2);
    assert!(calls[0].path_and_query.contains("fetchAvailableModels"));
    assert!(calls[1].path_and_query.contains("generateContent"));
    assert!(
        calls[1]
            .auth
            .as_deref()
            .unwrap_or_default()
            .contains("tok-b")
    );
    drop(calls);

    let s = store.read().await;
    let b = s
        .accounts()
        .iter()
        .find(|a| a.email == "b@example.com")
        .unwrap();
    assert!(b.unsupported_models.contains("gemini-4-carbon-high"));
    drop(s);

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn fetch_available_models_synthesizes_union_catalog_across_tiers() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let ultra_catalog = r#"{"defaultAgentModelId":"gemini-4-carbon-high","models":{
        "gemini-4-carbon-high":{"displayName":"Carbon High","quotaInfo":{"remainingFraction":0.9,"resetTime":"2099-01-01T00:00:00Z"}},
        "gemini-4-carbon-medium":{"displayName":"Carbon Medium"},
        "gemini-4-carbon-low":{"displayName":"Carbon Low"},
        "gemini-pro-orchestrator":{"displayName":"Orch"},
        "gemini-pro-orchestrator-argon":{"displayName":"Orch Argon"}
    }}"#;
    let pro_catalog = r#"{"defaultAgentModelId":"gemini-pro-orchestrator-g1-pro","models":{
        "gemini-3.8-flash-low":{"displayName":"Flash"},
        "gemini-pro-orchestrator-g1-pro":{"displayName":"G1 Pro"},
        "gemini-4-carbon-disabled":{"disabled":true}
    }}"#;

    let (upstream_url, log, up_handle) = start_mock_upstream(move |call| {
        let body = if call.auth.as_deref() == Some("Bearer tok-ultra") {
            ultra_catalog
        } else {
            pro_catalog
        };
        async move { Response::new(Body::from(body)) }
    })
    .await;

    let now = agy_proxy::store::now_unix();
    let mut ultra = make_account("ultra@gmail.com", "tok-ultra", "p");
    ultra.available_models = Some(
        [
            "gemini-4-carbon-high",
            "gemini-4-carbon-medium",
            "gemini-4-carbon-low",
            "gemini-pro-orchestrator",
            "gemini-pro-orchestrator-argon",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
    );
    ultra.catalog_response = Some(serde_json::from_str(ultra_catalog).unwrap());
    // Ultra temporarily cooled: catalog selection must skip it for the upstream
    // call yet its captured catalog still feeds the synthesized union.
    ultra.global_cooldown = Some(agy_proxy::store::CooldownInfo {
        until_unix: now + 3_600,
        reason: "cooldown".to_owned(),
        cause: None,
    });
    let pro = make_account("pro@gmail.com", "tok-pro", "p");

    let (proxy_url, store, proxy_handle) =
        start_proxy(upstream_url, vec![pro, ultra], tmp.clone()).await;
    // The active generation model is a Pro model; unpinned catalog requests must
    // still reach `select_for_model_catalog`, never the active-model routing.
    store
        .write()
        .await
        .note_active_model("gemini-pro-orchestrator-g1-pro", true);

    let client = loopback_client();
    let send_catalog_req = |client: &reqwest::Client| {
        client
            .post(format!("{proxy_url}/v1internal:fetchAvailableModels"))
            .header("user-agent", "antigravity/cli/1.5.13 darwin/arm64")
            .json(&json!({"project": "p"}))
    };

    // Phase A: cooled Ultra is skipped upstream; Pro answers live, yet the union
    // still exposes Ultra-only models and borrows Ultra's wider envelope.
    let resp = send_catalog_req(&client).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let models = body["models"].as_object().unwrap();
    assert!(models.contains_key("gemini-4-carbon-high"));
    assert!(models.contains_key("gemini-4-carbon-medium"));
    assert!(models.contains_key("gemini-pro-orchestrator-argon"));
    assert!(models.contains_key("gemini-pro-orchestrator-g1-pro"));
    assert!(models.contains_key("gemini-3.8-flash-low"));
    assert!(
        !models.contains_key("gemini-4-carbon-disabled"),
        "family placeholder must be stripped once a live sibling is merged: {body}"
    );
    assert_eq!(body["defaultAgentModelId"], "gemini-4-carbon-high");
    {
        let calls = log.calls.lock().await;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-pro"));
    }
    // Pro's live capture is retained for later unions.
    {
        let s = store.read().await;
        let pro_acc = s
            .accounts()
            .iter()
            .find(|a| a.email == "pro@gmail.com")
            .unwrap();
        assert!(pro_acc.catalog_response.is_some());
        assert!(
            pro_acc
                .available_models
                .as_ref()
                .unwrap()
                .contains("gemini-pro-orchestrator-g1-pro")
        );
    }

    // Phase B: Ultra's cooldown expires -> widest captured catalog routes the
    // upstream call to Ultra despite the active Pro model, and the union still
    // merges Pro-only entries captured in phase A.
    store
        .write()
        .await
        .enable_account("ultra@gmail.com", true)
        .unwrap();
    let resp = send_catalog_req(&client).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = resp.json().await.unwrap();
    let models = body["models"].as_object().unwrap();
    assert!(models.contains_key("gemini-pro-orchestrator-g1-pro"));
    assert!(models.contains_key("gemini-4-carbon-high"));
    assert!(!models.contains_key("gemini-4-carbon-disabled"));
    {
        let calls = log.calls.lock().await;
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-ultra"));
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn non_generation_404_is_returned_without_blacklisting_model() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|_call| async move {
        let mut resp = Response::new(Body::from(
            r#"{"error":{"code":404,"message":"Requested entity was not found.","status":"NOT_FOUND"}}"#,
        ));
        *resp.status_mut() = StatusCode::NOT_FOUND;
        resp
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@example.com", "tok-a", "p"),
            make_account("b@example.com", "tok-b", "p"),
        ],
        tmp.clone(),
    )
    .await;

    // A 404 on an unrelated endpoint carrying "model" in the JSON body is relayed
    // as-is and must NOT mark `gemini-4-neon-high` unsupported on account A.
    let resp = loopback_client()
        .post(format!("{proxy_url}/v1internal:someOtherRpc"))
        .json(&json!({"model": "gemini-4-neon-high"}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    {
        let calls = log.calls.lock().await;
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-a"));
    }
    {
        let s = store.read().await;
        assert!(
            s.accounts().iter().all(|a| a.unsupported_models.is_empty()),
            "unrelated endpoint 404 must never blacklist a model"
        );
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn group_quota_429_fails_over_immediately_without_same_account_retry() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.auth.as_deref() == Some("Bearer tok-a") {
            let err = json!({
                "error": {
                    "code": 429,
                    "message": "Individual quota reached. Resets in 2h.",
                    "status": "RESOURCE_EXHAUSTED"
                }
            });
            let mut resp = Response::new(Body::from(err.to_string()));
            *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
            return resp;
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "SERVED_B"}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5, "totalTokenCount": 105}
            }
        })])
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "p"),
            make_account("b@gmail.com", "tok-b", "p"),
        ],
        tmp.clone(),
    )
    .await;

    let resp = loopback_client()
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "p",
                "model": "gemini-4-carbon-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.text().await.unwrap().contains("SERVED_B"));

    {
        let calls = log.calls.lock().await;
        // Group exhaustion must skip the anti-probe same-account retry entirely:
        // exactly one hit on A, then an immediate failover to B.
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-a"));
        assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-b"));
    }
    {
        let s = store.read().await;
        let a = &s.accounts()[0];
        assert!(
            a.group_cooldowns.contains_key("gemini"),
            "group quota hit must cool the gemini quota group"
        );
        assert!(a.model_cooldowns.is_empty());
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn in_band_sse_group_quota_cools_group_not_single_model() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.auth.as_deref() == Some("Bearer tok-a") {
            return make_sse_response(&[json!({
                "error": {
                    "code": 429,
                    "message": "Individual quota reached. Resets in 2h.",
                    "status": "RESOURCE_EXHAUSTED"
                }
            })]);
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "SERVED_B"}]}}],
                "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 5, "totalTokenCount": 105}
            }
        })])
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "p"),
            make_account("b@gmail.com", "tok-b", "p"),
        ],
        tmp.clone(),
    )
    .await;

    // `gemini-4-argon-high` draws from the `argon` quota group on this tier.
    let resp = loopback_client()
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "p",
                "model": "gemini-4-argon-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.text().await.unwrap().contains("SERVED_B"));

    {
        let calls = log.calls.lock().await;
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-a"));
        assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-b"));
    }
    {
        let s = store.read().await;
        let a = &s.accounts()[0];
        assert!(
            a.group_cooldowns.contains_key("argon"),
            "in-band SSE group quota error must cool the argon group, not just one model"
        );
        assert!(
            !a.model_cooldowns.contains_key("gemini-4-argon-high"),
            "group-scoped exhaustion must not be recorded as a single-model cooldown"
        );
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

/// A local disk-write failure during token refresh must not masquerade as an
/// OAuth rejection: the request is served with the fresh token and the account
/// is NOT parked in a 300s `global_cooldown`.
#[tokio::test]
async fn token_refresh_survives_unwritable_state_path_without_cooling_account() {
    // store.path() unwritable: the parent component is a regular file, so the
    // save's create_dir_all/write fails with ENOTDIR/EEXIST on every attempt.
    let blocker = std::env::temp_dir().join(format!("agy_proxy_blocker_{}", uuid::Uuid::new_v4()));
    std::fs::write(&blocker, b"not a directory").unwrap();
    let state_path = blocker.join("accounts.json");

    // Mock OAuth token endpoint issuing a fresh access token.
    let oauth_app = Router::new().route(
        "/token",
        post(|| async {
            axum::Json(
                json!({"access_token": "fresh-tok", "expires_in": 3_600, "token_type": "Bearer"}),
            )
        }),
    );
    let oauth_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let oauth_addr = oauth_listener.local_addr().unwrap();
    let oauth_handle = tokio::spawn(async move {
        let _ = axum::serve(oauth_listener, oauth_app).await;
    });
    let oauth_url = format!("http://{oauth_addr}");

    let (upstream_url, log, up_handle) = start_mock_upstream(|_call| async {
        axum::response::IntoResponse::into_response((
            StatusCode::OK,
            [("content-type", "application/json")],
            r#"{"currentTier":{"id":"PRO"}}"#,
        ))
    })
    .await;

    let mut expired = make_account("a@gmail.com", "stale-tok", "proj-a");
    expired.expires_at_unix = 0;
    let store = Arc::new(RwLock::new(AccountStore::new(state_path, vec![expired])));
    let mut app_state = test_app_state(
        upstream_url,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    app_state.config.oauth_token_url = format!("{oauth_url}/token");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(app_state)).await;
    });

    let resp = loopback_client()
        .post(format!("http://{addr}/v1internal:loadCodeAssist"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    {
        let calls = log.calls.lock().await;
        assert!(
            calls
                .iter()
                .any(|c| c.auth.as_deref() == Some("Bearer fresh-tok")),
            "upstream must be called with the refreshed token, got: {calls:?}"
        );
    }
    {
        let s = store.read().await;
        let acc = &s.accounts()[0];
        assert_eq!(acc.access_token, "fresh-tok");
        assert!(
            acc.global_cooldown.is_none(),
            "a local save() I/O failure must not cool the account: {:?}",
            acc.global_cooldown
        );
    }

    proxy_handle.abort();
    up_handle.abort();
    oauth_handle.abort();
    let _ = std::fs::remove_file(&blocker);
}

#[tokio::test]
async fn guarded_sse_without_usage_metadata_relays_cleanly_while_phrase_still_fails_over() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let turn = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let turn_cb = Arc::clone(&turn);

    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let turn = Arc::clone(&turn_cb);
        async move {
            let n = turn.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            match (n, call.auth.as_deref()) {
                // 1st request: Account A finishes a guarded stream without usageMetadata
                // (e.g. truncated/omitted telemetry) and with normal text -> must relay cleanly!
                (0, Some("Bearer tok-a")) => make_sse_response(&[
                    json!({"response": {"candidates": [{"content": {"parts": [{"text": "Normal Argon response without usageMetadata"}]}}]}}),
                ]),
                // 2nd request: Account A emits a fresh-session hallucination without usageMetadata
                // -> must disable Account A and fail over to Account B!
                (1, Some("Bearer tok-a")) => make_sse_response(&[
                    json!({"response": {"candidates": [{"content": {"parts": [{"text": "这是我们当前对话的起始，请问有什么可以帮您"}]}}]}}),
                ]),
                (_, Some("Bearer tok-b")) => make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "Recovered on B"}]}}],
                        "usageMetadata": {"promptTokenCount": 45_000, "totalTokenCount": 45_020}
                    }
                })]),
                _ => panic!("unexpected upstream call #{n} auth={:?}", call.auth),
            }
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;

    let raw_req = large_history_body("proj-a");
    let client = loopback_client();

    let r1 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(raw_req.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let body1 = r1.text().await.unwrap();
    assert!(body1.contains("Normal Argon response without usageMetadata"));
    {
        let st = store.read().await;
        assert_eq!(st.accounts()[0].disabled_kind, None);
    }

    let r2 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(raw_req)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    let body2 = r2.text().await.unwrap();
    assert!(body2.contains("Recovered on B"));
    {
        let st = store.read().await;
        assert_eq!(
            st.accounts()[0].disabled_kind,
            Some(DisableKind::ContextLoss)
        );
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[cfg(unix)]
#[tokio::test]
async fn test_endpoint_defaults_to_neon_and_falls_back_on_tiers_without_neon() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let mock_agy = std::env::temp_dir().join(format!("mock_agy_neon_{}.py", uuid::Uuid::new_v4()));
    std::fs::write(
        &mock_agy,
        r#"#!/usr/bin/env python3
import json, os, sys, urllib.request, urllib.error
args = sys.argv[1:]
model = args[args.index("--model") + 1]
prompt = args[args.index("-p") + 1]
url = os.environ["CLOUD_CODE_URL"].rstrip("/") + "/v1internal:streamGenerateContent?alt=sse"
payload = json.dumps({
    "project": "proj-a",
    "model": model,
    "request": {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
}).encode()
req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "User-Agent": "mock-agy/1.0"})
try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=10) as r:
        raw = r.read().decode()
except urllib.error.HTTPError as e:
    sys.stderr.write(e.read().decode())
    sys.exit(1)
text = ""
for line in raw.splitlines():
    if line.startswith("data:"):
        obj = json.loads(line[5:].strip())
        for c in obj.get("response", {}).get("candidates", []):
            for p in c.get("content", {}).get("parts", []):
                text += p.get("text", "")
print(json.dumps({"result": text}))
"#,
    )
    .unwrap();
    std::fs::set_permissions(&mock_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

    let (upstream_url, _log, up_handle) = start_mock_upstream(|call| async move {
        let parsed: Value = serde_json::from_slice(&call.body).unwrap_or_default();
        let model = parsed.get("model").and_then(Value::as_str).unwrap_or_default();
        if call.auth.as_deref() == Some("Bearer tok-free-uncataloged")
            && model == "gemini-4-neon-medium"
        {
            let err = json!({
                "error": {
                    "code": 404,
                    "message": "Requested entity was not found: models/gemini-4-neon-medium",
                    "status": "NOT_FOUND"
                }
            });
            let mut resp = Response::new(Body::from(err.to_string()));
            *resp.status_mut() = StatusCode::NOT_FOUND;
            return resp;
        }

        let body_text = std::str::from_utf8(&call.body).unwrap_or_default();
        let tail_nonce = body_text
            .split("TAIL_CHECK:")
            .nth(1)
            .map(|s| {
                s.chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect::<String>()
            })
            .unwrap_or_default();
        let ans = json!({
            "known": true,
            "reactive_crate": "nami",
            "author_github": "lexoliu",
            "tail_marker": tail_nonce,
            "summary": "WaterUI"
        })
        .to_string();
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": ans}]}}],
                "usageMetadata": {"promptTokenCount": 180_000, "candidatesTokenCount": 20, "totalTokenCount": 180_020}
            }
        })])
    })
    .await;

    let mut paid = make_account("ultra@gmail.com", "tok-ultra", "proj-a");
    paid.available_models = Some(
        ["gemini-4-neon-medium", "gemini-3.8-flash-medium"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    let mut free_cataloged = make_account("free@gmail.com", "tok-free", "proj-a");
    free_cataloged.available_models = Some(
        ["gemini-3.8-flash-medium"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    let free_uncataloged = make_account("free-new@gmail.com", "tok-free-uncataloged", "proj-a");

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![paid, free_cataloged, free_uncataloged],
    )));
    let state = test_app_state(
        upstream_url,
        mock_agy.to_string_lossy().into_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();

    // Paid account probes with `gemini-4-neon-medium` by default.
    let r_paid: Value = client
        .post(format!(
            "http://{addr}/_proxy/accounts/ultra%40gmail.com/test"
        ))
        .json(&json!({"quick": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_paid["healthy"], true);
    assert_eq!(r_paid["model"], "gemini-4-neon-medium");

    // Free account with captured catalog skips Neon and probes directly with `gemini-3.8-flash-medium`.
    let r_free: Value = client
        .post(format!(
            "http://{addr}/_proxy/accounts/free%40gmail.com/test"
        ))
        .json(&json!({"quick": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_free["healthy"], true);
    assert_eq!(r_free["model"], "gemini-3.8-flash-medium");

    // Uncataloged Free account hits 404 on Neon, marks Neon unsupported, and succeeds on fallback.
    let r_uncat: Value = client
        .post(format!(
            "http://{addr}/_proxy/accounts/free-new%40gmail.com/test"
        ))
        .json(&json!({"quick": true}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(r_uncat["healthy"], true);
    assert_eq!(r_uncat["model"], agy_proxy::probe::FALLBACK_PROBE_MODEL);

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&mock_agy);
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn post_header_body_drop_respects_non_sse_retry_cap_instead_of_looping() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_addr = up_listener.local_addr().unwrap();
    let hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);

    let up_handle = tokio::spawn(async move {
        while let Ok((mut sock, _)) = up_listener.accept().await {
            hits_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut buf = [0u8; 2048];
            let _ = sock.read(&mut buf).await;
            // Send HTTP 200 headers promising 200 bytes, then drop after 4 bytes so
            // `upstream_req.send()` succeeds while `resp.bytes().await` fails.
            let _ = sock
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 200\r\n\r\nhalf",
                )
                .await;
            drop(sock);
        }
    });

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![make_account("a@gmail.com", "tok-a", "proj-a")],
    )));
    let mut state = test_app_state(
        format!("http://{up_addr}"),
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    state.config.network_retry_interval = Duration::from_millis(20);
    state.config.network_retry_max = Duration::from_secs(5);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let resp = tokio::time::timeout(
        Duration::from_secs(2),
        loopback_client()
            .post(format!("http://{addr}/v1internal:loadCodeAssist"))
            .header("content-type", "application/json")
            .body("{}")
            .send(),
    )
    .await
    .expect("non-SSE request must not loop infinitely on post-header body drops")
    .unwrap();

    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        hits.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "expected initial attempt + 1 quick retry for non-SSE body drop"
    );

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn refresh_reuses_captured_cli_user_agent_and_ignores_ide_user_agent() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("loadCodeAssist") {
            return Response::new(Body::from(
                json!({
                    "currentTier": {"id": "free-tier"},
                    "cloudaicompanionProject": "proj-a"
                })
                .to_string(),
            ));
        }
        if call.path_and_query.contains("retrieveUserQuotaSummary") {
            return Response::new(Body::from(
                json!({
                    "groups": [{
                        "displayName": "Gemini Models",
                        "buckets": [{
                            "bucketId": "gemini-5h",
                            "remainingFraction": 0.95,
                            "resetTime": "2099-01-01T05:00:00Z"
                        }]
                    }]
                })
                .to_string(),
            ));
        }
        Response::new(Body::from("{}"))
    })
    .await;

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![make_account("a@gmail.com", "tok-a", "proj-a")],
    )));
    let state = test_app_state(
        upstream_url,
        "/nonexistent/agy-must-not-be-invoked".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();
    // An IDE User-Agent must not be recorded as the CLI fingerprint.
    let ide_resp = client
        .post(format!("http://{addr}/v1internal:loadCodeAssist"))
        .header("user-agent", "antigravity/1.5.16 darwin/arm64")
        .header("content-type", "application/json")
        .body(r#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(ide_resp.status(), StatusCode::OK);
    assert_eq!(store.read().await.client_user_agent(), None);

    // A live CLI User-Agent is captured and persisted for subsequent direct quota refreshes.
    let live_cli_ua = "antigravity/cli/1.6.0 (aidev_client; os_type=darwin; arch=arm64; cl=1099999999; auth_method=consumer)";
    let cli_resp = client
        .post(format!("http://{addr}/v1internal:loadCodeAssist"))
        .header("user-agent", live_cli_ua)
        .header("content-type", "application/json")
        .body(r#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(cli_resp.status(), StatusCode::OK);
    assert_eq!(store.read().await.client_user_agent(), Some(live_cli_ua));

    log.calls.lock().await.clear();

    let refresh_resp = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap();
    assert_eq!(refresh_resp.status(), StatusCode::OK);
    let payload: Value = refresh_resp.json().await.unwrap();
    assert_eq!(payload["refresh_warnings"].as_array().unwrap().len(), 0);

    let calls = log.calls.lock().await.clone();
    assert_eq!(calls.len(), 3);
    for call in &calls {
        assert_eq!(call.user_agent.as_deref(), Some(live_cli_ua));
    }
    let reloaded = AccountStore::load(tmp.clone()).await.unwrap();
    assert_eq!(reloaded.client_user_agent(), Some(live_cli_ua));

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn refresh_handles_403_validation_required_403_banned_and_401_token_retry() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    // Mock Google OAuth token endpoint for the 401 retry account.
    let oauth_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let oauth_addr = oauth_listener.local_addr().unwrap();
    let oauth_handle = tokio::spawn(async move {
        let app = Router::new().fallback(post(|| async {
            axum::Json(json!({
                "access_token": "tok-refreshed",
                "expires_in": 3600
            }))
        }));
        let _ = axum::serve(oauth_listener, app).await;
    });

    let verified_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let vf_cb = Arc::clone(&verified_flag);
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let verified = vf_cb.load(std::sync::atomic::Ordering::SeqCst);
        async move {
            let auth = call.auth.as_deref().unwrap_or_default();
            if auth == "Bearer tok-stale" {
                let mut r = Response::new(Body::from(
                    json!({"error": {"code": 401, "message": "Invalid Credentials"}}).to_string(),
                ));
                *r.status_mut() = StatusCode::UNAUTHORIZED;
                return r;
            }
            if call.path_and_query.contains("loadCodeAssist") {
                return Response::new(Body::from(
                    json!({
                        "currentTier": {"id": "free-tier"},
                        "paidTier": {"id": "g1-ultra-tier"},
                        "cloudaicompanionProject": "aicode-consumers"
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                if auth == "Bearer tok-verify" && !verified {
                    let mut r = Response::new(Body::from(
                        json!({
                            "error": {
                                "code": 403,
                                "message": "Verify your account to continue.",
                                "status": "PERMISSION_DENIED",
                                "details": [{
                                    "reason": "VALIDATION_REQUIRED",
                                    "metadata": {
                                        "validation_url": "https://accounts.google.com/v3/signin/continue?plt=quota403"
                                    }
                                }]
                            }
                        })
                        .to_string(),
                    ));
                    *r.status_mut() = StatusCode::FORBIDDEN;
                    return r;
                }
                if auth == "Bearer tok-banned" {
                    let mut r = Response::new(Body::from(
                        json!({
                            "error": {
                                "code": 403,
                                "message": "This service has been disabled in this account for violation of Terms of Service.",
                                "status": "PERMISSION_DENIED"
                            }
                        })
                        .to_string(),
                    ));
                    *r.status_mut() = StatusCode::FORBIDDEN;
                    return r;
                }
                return Response::new(Body::from(
                    json!({
                        "groups": [{
                            "displayName": "Gemini Models",
                            "buckets": [{
                                "bucketId": "gemini-5h",
                                "remainingFraction": 0.99,
                                "resetTime": "2099-01-01T05:00:00Z"
                            }]
                        }]
                    })
                    .to_string(),
                ));
            }
            Response::new(Body::from("{}"))
        }
    })
    .await;

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![
            make_account("verify@gmail.com", "tok-verify", "aicode-consumers"),
            make_account("banned@gmail.com", "tok-banned", "aicode-consumers"),
            make_account("stale@gmail.com", "tok-stale", "aicode-consumers"),
        ],
    )));
    let mut state = test_app_state(
        upstream_url,
        "/nonexistent/agy-must-not-be-invoked".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    state.config.oauth_token_url = format!("http://{oauth_addr}/token");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();
    let resp1: Value = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let warnings = resp1["refresh_warnings"].as_array().unwrap();
    assert_eq!(
        warnings.len(),
        1,
        "only banned account should warn: {warnings:?}"
    );
    assert!(warnings[0].as_str().unwrap().contains("banned@gmail.com"));

    let accounts = resp1["accounts"].as_array().unwrap();
    assert_eq!(accounts[0]["disabled_kind"], "verification_required");
    assert_eq!(
        accounts[0]["status"],
        "NEEDS_VERIFICATION (verify in browser: https://accounts.google.com/v3/signin/continue?plt=quota403)"
    );
    assert_eq!(accounts[1]["disabled_kind"], "banned");
    assert_eq!(accounts[2]["status"], "READY");
    assert_eq!(accounts[2]["quota_buckets"][0]["remaining_fraction"], 0.99);
    assert_eq!(
        store.read().await.accounts()[2].access_token,
        "tok-refreshed"
    );

    // Once browser verification completes, the next direct refresh clears NEEDS_VERIFICATION.
    verified_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    let resp2: Value = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(resp2["accounts"][0]["status"], "READY");
    assert_eq!(resp2["accounts"][0]["disabled_kind"], Value::Null);
    assert_eq!(
        resp2["accounts"][0]["quota_buckets"][0]["remaining_fraction"],
        0.99
    );

    server_handle.abort();
    up_handle.abort();
    oauth_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn watermark_regression_consensus_across_two_accounts_resets_watermark_without_disabling() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_up = Arc::clone(&counter);
    let (upstream_url, log, up_handle) = start_mock_upstream(move |call| {
        let counter_up = Arc::clone(&counter_up);
        async move {
            let n = counter_up.fetch_add(1, Ordering::SeqCst);
            match (n, call.auth.as_deref()) {
                // Turn 1 on Account A seeds a high watermark of 554,658 tokens.
                (0, Some("Bearer tok-a")) => make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "TURN_1_OK"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 554_658, "totalTokenCount": 554_700}
                    }
                })]),
                // Turn 2: both Account A and Account B return the exact same 362,045 tokens
                // (well above the static floor, below 554,658 * 0.72 = 399,353).
                (1, Some("Bearer tok-a")) | (2, Some("Bearer tok-b")) => make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "TURN_2_CONSENSUS"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 362_045, "totalTokenCount": 362_100}
                    }
                })]),
                // Turn 3 on Account A succeeds immediately once the stale 554k watermark was reset.
                (3, Some("Bearer tok-a")) => make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "TURN_3_OK"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 365_000, "totalTokenCount": 365_050}
                    }
                })]),
                _ => make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "UNEXPECTED"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 365_000, "totalTokenCount": 365_050}
                    }
                })]),
            }
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
            make_account("c@gmail.com", "tok-c", "proj-c"),
        ],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    let turn1 = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-neon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "consensus-root-msg"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(70_000)}]}
        ]}
    }))
    .unwrap();
    let r1 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn1)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    assert!(r1.text().await.unwrap().contains("TURN_1_OK"));

    let turn2 = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-neon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "consensus-root-msg"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(70_000)}]},
            {"role": "model", "parts": [{"text": "TURN_1_OK"}]},
            {"role": "user", "parts": [{"text": "y".repeat(2_000)}]}
        ]}
    }))
    .unwrap();
    let r2 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn2)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    assert!(r2.text().await.unwrap().contains("TURN_2_CONSENSUS"));

    // Neither A nor B (nor C) may be disabled, and Account C was never even touched.
    {
        let st = store.read().await;
        for acc in st.accounts() {
            assert_eq!(
                acc.disabled_kind, None,
                "account {} should remain enabled after watermark consensus",
                acc.email
            );
        }
    }

    // Turn 3 must succeed on Account A on the very first attempt without another failover.
    let turn3 = serde_json::to_vec(&json!({
        "project": "proj-a",
        "model": "gemini-4-neon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "consensus-root-msg"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(70_000)}]},
            {"role": "model", "parts": [{"text": "TURN_1_OK"}]},
            {"role": "user", "parts": [{"text": "y".repeat(2_000)}]},
            {"role": "model", "parts": [{"text": "TURN_2_CONSENSUS"}]},
            {"role": "user", "parts": [{"text": "z".repeat(2_000)}]}
        ]}
    }))
    .unwrap();
    let r3 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn3)
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    assert!(r3.text().await.unwrap().contains("TURN_3_OK"));

    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 4);
    assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-a"));
    assert_eq!(calls[1].auth.as_deref(), Some("Bearer tok-a"));
    assert_eq!(calls[2].auth.as_deref(), Some("Bearer tok-b"));
    assert_eq!(calls[3].auth.as_deref(), Some("Bearer tok-a"));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn uncorroborated_watermark_regression_on_single_account_leaves_account_enabled() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let counter = Arc::new(AtomicUsize::new(0));
    let counter_up = Arc::clone(&counter);
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |_call| {
        let counter_up = Arc::clone(&counter_up);
        async move {
            let n = counter_up.fetch_add(1, Ordering::SeqCst);
            let tokens = if n == 0 { 285_000 } else { 110_000 };
            make_sse_response(&[json!({
                "response": {
                    "candidates": [{"content": {"parts": [{"text": format!("TURN_{n}")}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": tokens, "totalTokenCount": tokens + 40}
                }
            })])
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![make_account("only@gmail.com", "tok-only", "proj-only")],
        tmp.clone(),
    )
    .await;

    let client = loopback_client();
    let turn1 = serde_json::to_vec(&json!({
        "project": "proj-only",
        "model": "gemini-4-neon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "single-acct-root"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(40_000)}]}
        ]}
    }))
    .unwrap();
    let r1 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn1)
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let _ = r1.text().await.unwrap();

    let turn2 = serde_json::to_vec(&json!({
        "project": "proj-only",
        "model": "gemini-4-neon-high",
        "request": { "contents": [
            {"role": "user", "parts": [{"text": "single-acct-root"}]},
            {"role": "model", "parts": [{"text": "ok"}]},
            {"role": "user", "parts": [{"text": "x".repeat(40_000)}]},
            {"role": "model", "parts": [{"text": "TURN_0"}]},
            {"role": "user", "parts": [{"text": "y".repeat(2_000)}]}
        ]}
    }))
    .unwrap();
    let r2 = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(turn2)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::SERVICE_UNAVAILABLE);
    {
        let st = store.read().await;
        assert_eq!(st.accounts()[0].disabled_kind, None);
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

/// When `oauth2.googleapis.com` is unreachable while upstream APIs are healthy,
/// requests whose fill-first account holds an expired token must fail over
/// immediately to an eligible account holding an unexpired cached token rather
/// than returning HTTP 503 or cooling the expired account.
#[tokio::test]
async fn oauth_refresh_transport_error_fails_over_to_account_with_unexpired_cached_token() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    // Closed loopback port simulating an unreachable OAuth token endpoint.
    let closed_oauth = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_oauth_addr = closed_oauth.local_addr().unwrap();
    drop(closed_oauth);

    let (upstream_url, log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("loadCodeAssist") {
            return Response::new(Body::from(
                json!({
                    "currentTier": {"id": "free-tier"},
                    "paidTier": {"id": "g1-ultra-tier"},
                    "cloudaicompanionProject": "proj-c"
                })
                .to_string(),
            ));
        }
        if call.path_and_query.contains("fetchAvailableModels") {
            return Response::new(Body::from(
                json!({
                    "models": {
                        "gemini-4-neon-high": {"displayName": "Gemini 4 Neon (High)"}
                    }
                })
                .to_string(),
            ));
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "SERVED_FROM_CACHED_TOKEN"}]}}],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 8, "totalTokenCount": 128}
            }
        })])
    })
    .await;

    let now = agy_proxy::store::now_unix();
    let mut expired_a = make_account("a@gmail.com", "expired-a", "proj-a");
    expired_a.expires_at_unix = 0;
    expired_a.group_cooldowns.insert(
        "gemini".to_owned(),
        agy_proxy::store::CooldownInfo {
            until_unix: now + 3_600,
            reason: "gemini-5h remaining=0%".to_owned(),
            cause: None,
        },
    );
    let mut expired_b = make_account("b@gmail.com", "expired-b", "proj-b");
    expired_b.expires_at_unix = 0;
    let fresh_c = make_account("c@gmail.com", "tok-c", "proj-c");

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![expired_a, expired_b, fresh_c],
    )));
    let mut state = test_app_state(
        upstream_url,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    state.config.oauth_token_url = format!("http://{dead_oauth_addr}/token");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();

    // 1. Non-model `loadCodeAssist` picks [0] (expired), fails OAuth transport, and
    //    fails over immediately to [2] (`tok-c`) instead of returning 503.
    let lca = client
        .post(format!("http://{addr}/v1internal:loadCodeAssist"))
        .header("content-type", "application/json")
        .body(r#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(lca.status(), StatusCode::OK);

    // 2. `fetchAvailableModels` succeeds via [2] (`tok-c`).
    let models = client
        .post(format!("http://{addr}/v1internal:fetchAvailableModels"))
        .header("user-agent", "antigravity/cli/1.5.17 darwin/arm64")
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(models.status(), StatusCode::OK);
    let models_json: Value = models.json().await.unwrap();
    assert!(models_json["models"]["gemini-4-neon-high"].is_object());

    // 3. Streaming generation skips [0] (gemini cooldown), tries [1] (expired -> OAuth
    //    transport error), and fails over immediately to [2] (`tok-c`).
    let gen_resp = client
        .post(format!(
            "http://{addr}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-a",
                "model": "gemini-4-neon-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), StatusCode::OK);
    assert!(
        gen_resp
            .text()
            .await
            .unwrap()
            .contains("SERVED_FROM_CACHED_TOKEN")
    );

    {
        let calls = log.calls.lock().await;
        assert_eq!(calls.len(), 3);
        for c in calls.iter() {
            assert_eq!(c.auth.as_deref(), Some("Bearer tok-c"));
        }
    }
    // OAuth transport failures must never cool down or disable expired accounts.
    {
        let s = store.read().await;
        assert!(s.accounts()[0].global_cooldown.is_none());
        assert!(s.accounts()[1].global_cooldown.is_none());
        assert_eq!(s.accounts()[0].disabled_kind, None);
        assert_eq!(s.accounts()[1].disabled_kind, None);
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

/// When OAuth refresh hits a transport error and no eligible account holds a usable
/// cached token (either all tokens are expired or the remaining cached token returns
/// 401), non-SSE requests stay bounded, return retryable 503 with the underlying
/// reqwest error cause, and never cool down accounts.
#[tokio::test]
async fn oauth_refresh_transport_error_with_no_usable_cached_token_returns_bounded_503_with_cause()
{
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let closed_oauth = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_oauth_addr = closed_oauth.local_addr().unwrap();
    drop(closed_oauth);

    let (upstream_url, _log, up_handle) = start_mock_upstream(|_call| async move {
        let mut resp = Response::new(Body::from(
            json!({"error": {"code": 401, "message": "Invalid Credentials"}}).to_string(),
        ));
        *resp.status_mut() = StatusCode::UNAUTHORIZED;
        resp
    })
    .await;

    let mut expired_a = make_account("a@gmail.com", "expired-a", "proj-a");
    expired_a.expires_at_unix = 0;
    let revoked_b = make_account("b@gmail.com", "revoked-b", "proj-b");

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![expired_a, revoked_b],
    )));
    let mut state = test_app_state(
        upstream_url,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    state.config.oauth_token_url = format!("http://{dead_oauth_addr}/token");
    state.config.network_retry_interval = Duration::from_millis(20);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let resp = tokio::time::timeout(
        Duration::from_secs(3),
        loopback_client()
            .post(format!("http://{addr}/v1internal:loadCodeAssist"))
            .header("content-type", "application/json")
            .body("{}")
            .send(),
    )
    .await
    .expect(
        "non-SSE request must stay bounded when cached fallback returns 401 during OAuth outage",
    )
    .unwrap();

    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        resp.headers()
            .get(http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("15")
    );
    let body: Value = resp.json().await.unwrap();
    let msg = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        msg.contains("oauth token refresh transport error"),
        "expected OAuth refresh transport error message, got: {msg}"
    );
    let lower = msg.to_ascii_lowercase();
    assert!(
        lower.contains("connect") || lower.contains("refused"),
        "expected underlying reqwest cause chain in error message, got: {msg}"
    );
    {
        let s = store.read().await;
        assert!(s.accounts()[0].global_cooldown.is_none());
        assert!(s.accounts()[1].global_cooldown.is_none());
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

/// If a proactive pre-refresh inside the 60s expiry margin hits a transport error,
/// the proxy reuses the still-unexpired access token instead of failing the request.
#[tokio::test]
async fn proactive_oauth_refresh_transport_error_reuses_still_unexpired_token() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let closed_oauth = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_oauth_addr = closed_oauth.local_addr().unwrap();
    drop(closed_oauth);

    let (upstream_url, log, up_handle) = start_mock_upstream(|_call| async move {
        Response::new(Body::from(
            json!({"currentTier": {"id": "free-tier"}, "cloudaicompanionProject": "proj-a"})
                .to_string(),
        ))
    })
    .await;

    let mut near_expiry = make_account("a@gmail.com", "tok-still-valid", "proj-a");
    near_expiry.expires_at_unix = agy_proxy::store::now_unix() + 30;

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![near_expiry],
    )));
    let mut state = test_app_state(
        upstream_url,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    state.config.oauth_token_url = format!("http://{dead_oauth_addr}/token");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let resp = loopback_client()
        .post(format!("http://{addr}/v1internal:loadCodeAssist"))
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let calls = log.calls.lock().await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].auth.as_deref(), Some("Bearer tok-still-valid"));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn status_endpoint_reports_weekly_api_usd_and_token_breakdown() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));

    let quota_step = Arc::new(AtomicUsize::new(0));
    let quota_step_up = Arc::clone(&quota_step);

    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let step_ref = Arc::clone(&quota_step_up);
        async move {
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                let n = step_ref.fetch_add(1, Ordering::SeqCst);
                let frac = match n {
                    0 => 1.0,
                    1 => 0.80,
                    _ => 0.0,
                };
                return Response::new(Body::from(
                    json!({
                        "groups": [{
                            "displayName": "Gemini",
                            "buckets": [{
                                "bucketId": "gemini-weekly",
                                "remainingFraction": frac,
                                "resetTime": "2099-01-08T00:00:00Z"
                            }]
                        }]
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("generateContent") {
                // 1M non-cached input + 10M cached + 0.5M output+think on Carbon = $16.00 standard API.
                return Response::new(Body::from(
                    json!({
                        "response": {
                            "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                            "usageMetadata": {
                                "promptTokenCount": 11_000_000,
                                "cachedContentTokenCount": 10_000_000,
                                "candidatesTokenCount": 200_000,
                                "thoughtsTokenCount": 300_000
                            }
                        }
                    })
                    .to_string(),
                ));
            }
            Response::new(Body::from("{}"))
        }
    })
    .await;

    let store = Arc::new(RwLock::new(AccountStore::new(
        tmp.clone(),
        vec![make_account("a@gmail.com", "tok-a", "proj-a")],
    )));
    let state = test_app_state(
        upstream_url,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let proxy_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();

    // 1. Observe initial 100% weekly quota.
    let r0 = client
        .post(format!("http://{addr}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r0.status(), StatusCode::OK);

    // 2. Run one generation turn on gemini-4-carbon-high ($16.00 standard API value).
    let r1 = client
        .post(format!("http://{addr}/v1internal:generateContent"))
        .header("content-type", "application/json")
        .body(
            json!({
                "model": "gemini-4-carbon-high",
                "project": "proj-a",
                "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);

    // 3. Observe 80% remaining (20% consumed => $80.00/wk extrapolated, $64.00 left).
    let r2 = client
        .post(format!("http://{addr}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);

    let st1: serde_json::Value = client
        .get(format!("http://{addr}/_proxy/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let wr1 = &st1["accounts"][0]["weekly_reports"][0];
    assert_eq!(wr1["bucket_id"], "gemini-weekly");
    assert_eq!(wr1["kind"], "extrapolated");
    assert!((wr1["weekly_usd"].as_f64().unwrap() - 80.0).abs() < 1e-6);
    assert!((wr1["remaining_usd"].as_f64().unwrap() - 64.0).abs() < 1e-6);
    assert_eq!(wr1["models"][0]["model"], "gemini-4-carbon-high");

    // 4. Observe 0% remaining => actual_exhausted with no extrapolation ($16.00 actual).
    let r3 = client
        .post(format!("http://{addr}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-a"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);

    let st2: serde_json::Value = client
        .get(format!("http://{addr}/_proxy/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let wr2 = &st2["accounts"][0]["weekly_reports"][0];
    assert_eq!(wr2["kind"], "actual_exhausted");
    assert!((wr2["weekly_usd"].as_f64().unwrap() - 16.0).abs() < 1e-6);
    assert_eq!(wr2["remaining_usd"].as_f64(), Some(0.0));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn location_ineligible_403_fails_over_cools_temporarily_and_clears_on_refresh() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_loc_failover_{}.json",
        uuid::Uuid::new_v4()
    ));
    let block_free = Arc::new(AtomicBool::new(true));
    let block_flag = Arc::clone(&block_free);

    let (up_url, log, up_handle) = start_mock_upstream(move |call: RecordedCall| {
        let block_flag = Arc::clone(&block_flag);
        async move {
            if call.path_and_query.contains("loadCodeAssist") {
                return (
                    StatusCode::OK,
                    [(http::header::CONTENT_TYPE, "application/json")],
                    r#"{"currentTier":{"id":"free-tier"},"cloudaicompanionProject":"aicode-consumers"}"#,
                )
                    .into_response();
            }
            if call.auth.as_deref() == Some("Bearer tok-free") && block_flag.load(Ordering::SeqCst)
            {
                return (
                    StatusCode::FORBIDDEN,
                    [(http::header::CONTENT_TYPE, "application/json")],
                    r#"{"error":{"code":403,"message":"Your current account is not eligible for Gemini Code Assist for individuals because it is not currently available in your location.","status":"PERMISSION_DENIED","details":[{"@type":"type.googleapis.com/google.rpc.ErrorInfo","reason":"UNSUPPORTED_LOCATION"}]}}"#,
                )
                    .into_response();
            }
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                return (
                    StatusCode::OK,
                    [(http::header::CONTENT_TYPE, "application/json")],
                    r#"{"groups":[{"displayName":"Gemini Models","buckets":[{"bucketId":"gemini-weekly","window":"weekly","remainingFraction":0.9}]}]}"#,
                )
                    .into_response();
            }
            (
                StatusCode::OK,
                [(http::header::CONTENT_TYPE, "application/json")],
                r#"{"response":{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}}"#,
            )
                .into_response()
        }
    })
    .await;

    let acc_free = make_account("free@gmail.com", "tok-free", "aicode-consumers");
    let acc_pro = make_account("pro@gmail.com", "tok-pro", "aicode-consumers");
    let (proxy_url, store, proxy_handle) =
        start_proxy(up_url, vec![acc_free, acc_pro], tmp.clone()).await;
    let client = loopback_client();

    // 1. First request hits `free@gmail.com`, gets 403 location-ineligible, and fails over to `pro@gmail.com`.
    let r1 = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .header("content-type", "application/json")
        .body(
            json!({
                "model": "gemini-3.8-flash-medium",
                "project": "aicode-consumers",
                "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    {
        let recorded = log.calls.lock().await;
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].auth.as_deref(), Some("Bearer tok-free"));
        assert_eq!(recorded[1].auth.as_deref(), Some("Bearer tok-pro"));
    }

    // `free@gmail.com` must be temporarily cooled with LocationUnavailable, never banned/disabled.
    {
        let s = store.read().await;
        let free = &s.accounts()[0];
        assert_eq!(free.disabled_kind, None);
        assert_eq!(
            free.global_cooldown.as_ref().and_then(|c| c.cause),
            Some(agy_proxy::store::CooldownCause::LocationUnavailable)
        );
    }

    // 2. Subsequent request skips `free@gmail.com` directly while cooldown is active.
    let r2 = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .header("content-type", "application/json")
        .body(
            json!({
                "model": "gemini-3.8-flash-medium",
                "project": "aicode-consumers",
                "request": {"contents": [{"role": "user", "parts": [{"text": "hi again"}]}]}
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);
    {
        let recorded = log.calls.lock().await;
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[2].auth.as_deref(), Some("Bearer tok-pro"));
    }

    // 3. Once the VPN/location issue clears, `/_proxy/accounts/refresh` clears the typed cooldown immediately.
    block_free.store(false, Ordering::SeqCst);
    let refresh = client
        .post(format!("{proxy_url}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap();
    assert_eq!(refresh.status(), StatusCode::OK);
    {
        let s = store.read().await;
        assert!(s.accounts()[0].global_cooldown.is_none());
    }

    let r3 = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .header("content-type", "application/json")
        .body(
            json!({
                "model": "gemini-3.8-flash-medium",
                "project": "aicode-consumers",
                "request": {"contents": [{"role": "user", "parts": [{"text": "back on free"}]}]}
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    {
        let recorded = log.calls.lock().await;
        assert_eq!(
            recorded.last().unwrap().auth.as_deref(),
            Some("Bearer tok-free")
        );
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn location_ineligible_403_on_all_accounts_returns_403_without_locking_pool() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_loc_all_blocked_{}.json",
        uuid::Uuid::new_v4()
    ));
    let blocked = Arc::new(AtomicBool::new(true));
    let block_flag = Arc::clone(&blocked);

    let (up_url, log, up_handle) = start_mock_upstream(move |_call: RecordedCall| {
        let block_flag = Arc::clone(&block_flag);
        async move {
            if block_flag.load(Ordering::SeqCst) {
                return (
                    StatusCode::FORBIDDEN,
                    [(http::header::CONTENT_TYPE, "application/json")],
                    r#"{"error":{"code":403,"message":"Your current account is not eligible for Gemini Code Assist for individuals because it is not currently available in your location.","status":"PERMISSION_DENIED"}}"#,
                )
                    .into_response();
            }
            (
                StatusCode::OK,
                [(http::header::CONTENT_TYPE, "application/json")],
                r#"{"response":{"candidates":[{"content":{"parts":[{"text":"recovered"}]}}]}}"#,
            )
                .into_response()
        }
    })
    .await;

    let acc_a = make_account("a@gmail.com", "tok-a", "aicode-consumers");
    let acc_b = make_account("b@gmail.com", "tok-b", "aicode-consumers");
    let (proxy_url, store, proxy_handle) =
        start_proxy(up_url, vec![acc_a, acc_b], tmp.clone()).await;
    let client = loopback_client();

    let r1 = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .header("content-type", "application/json")
        .body(
            json!({
                "model": "gemini-3.8-flash-medium",
                "project": "aicode-consumers",
                "request": {"contents": [{"role": "user", "parts": [{"text": "blocked"}]}]}
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::FORBIDDEN);
    let body = r1.text().await.unwrap();
    assert!(body.contains("not currently available in your location"));

    // Both accounts were tried, and neither was locked out so disconnecting the VPN recovers immediately.
    {
        let recorded = log.calls.lock().await;
        assert_eq!(recorded.len(), 2);
        let s = store.read().await;
        assert!(s.accounts()[0].global_cooldown.is_none());
        assert!(s.accounts()[1].global_cooldown.is_none());
        assert_eq!(s.accounts()[0].disabled_kind, None);
        assert_eq!(s.accounts()[1].disabled_kind, None);
    }

    blocked.store(false, Ordering::SeqCst);
    let r2 = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .header("content-type", "application/json")
        .body(
            json!({
                "model": "gemini-3.8-flash-medium",
                "project": "aicode-consumers",
                "request": {"contents": [{"role": "user", "parts": [{"text": "after vpn off"}]}]}
            })
            .to_string(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), StatusCode::OK);

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn load_code_assist_location_ineligible_fails_over_without_verification_disable() {
    let tmp = std::env::temp_dir().join(format!("agy_proxy_lca_loc_{}.json", uuid::Uuid::new_v4()));

    let (up_url, log, up_handle) = start_mock_upstream(move |call: RecordedCall| async move {
        if call.auth.as_deref() == Some("Bearer tok-free") {
            return (
                StatusCode::OK,
                [(http::header::CONTENT_TYPE, "application/json")],
                r#"{"ineligibleTiers":[{"reasonCode":"UNSUPPORTED_LOCATION","reasonMessage":"Your current account is not eligible for Gemini Code Assist for individuals because it is not currently available in your location."}]}"#,
            )
                .into_response();
        }
        (
            StatusCode::OK,
            [(http::header::CONTENT_TYPE, "application/json")],
            r#"{"currentTier":{"id":"free-tier"},"paidTier":{"id":"g1-pro-tier"},"cloudaicompanionProject":"aicode-consumers"}"#,
        )
            .into_response()
    })
    .await;

    let acc_free = make_account("free@gmail.com", "tok-free", "aicode-consumers");
    let acc_pro = make_account("pro@gmail.com", "tok-pro", "aicode-consumers");
    let (proxy_url, store, proxy_handle) =
        start_proxy(up_url, vec![acc_free, acc_pro], tmp.clone()).await;
    let client = loopback_client();

    let resp = client
        .post(format!("{proxy_url}/v1internal:loadCodeAssist"))
        .header("content-type", "application/json")
        .body(r#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.text().await.unwrap();
    assert!(body.contains("g1-pro-tier"));

    {
        let recorded = log.calls.lock().await;
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].auth.as_deref(), Some("Bearer tok-free"));
        assert_eq!(recorded[1].auth.as_deref(), Some("Bearer tok-pro"));
        let s = store.read().await;
        assert_eq!(s.accounts()[0].disabled_kind, None);
        assert_eq!(
            s.accounts()[0]
                .global_cooldown
                .as_ref()
                .and_then(|c| c.cause),
            Some(agy_proxy::store::CooldownCause::LocationUnavailable)
        );
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn exhausted_usage_in_mixed_tier_pool_shows_ultra_and_hops_from_pro() {
    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_usage_tier_{}.json",
        uuid::Uuid::new_v4()
    ));

    let (up_url, log, up_handle) = start_mock_upstream(move |call: RecordedCall| async move {
        if call.path_and_query.contains("retrieveUserQuotaSummary") {
            let (tag, models, frac) = match call.auth.as_deref() {
                Some("Bearer tok-ultra") => (
                    "ultra",
                    json!(["gemini-4-neon-high", "gemini-4-hydrogen", "gemini-3.8-flash"]),
                    0.0,
                ),
                Some("Bearer tok-pro") => ("pro", json!(["gemini-4-neon-high"]), 0.0),
                _ => ("free", json!(["gemini-4-hydrogen", "gemini-3.8-flash"]), 1.0),
            };
            let body = json!({
                "tierMarker": tag,
                "groups": [
                    {
                        "displayName": "Gemini Models",
                        "modelIds": models,
                        "buckets": [
                            {"bucketId": "gemini-weekly", "remainingFraction": frac, "resetTime": "2099-01-07T00:00:00Z"}
                        ]
                    },
                    {
                        "displayName": "Claude and GPT models",
                        "buckets": [
                            {"bucketId": "3p-weekly", "remainingFraction": 0.75, "resetTime": "2099-01-07T00:00:00Z"}
                        ]
                    }
                ]
            });
            return Response::new(Body::from(body.to_string()));
        }
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": "SONNET_OK"}]}}],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 10, "totalTokenCount": 60}
            }
        })])
    })
    .await;

    let mut pro = make_account("pro@gmail.com", "tok-pro", "proj-pro");
    pro.account_tier = Some("free-tier+g1-pro-tier".to_owned());
    let mut ultra = make_account("ultra@gmail.com", "tok-ultra", "proj-ultra");
    ultra.account_tier = Some("free-tier+g1-ultra-tier".to_owned());
    let mut free = make_account("free@gmail.com", "tok-free", "proj-free");
    free.account_tier = Some("free-tier".to_owned());
    free.unsupported_models
        .insert("gemini-4-neon-high".to_owned());

    let (proxy_url, store, proxy_handle) =
        start_proxy(up_url, vec![pro, ultra, free], tmp.clone()).await;
    let client = loopback_client();

    // Seed active_model = gemini-4-neon-high; Ultra is already known cooled, while Pro
    // has not yet been marked cooled (so `/usage` hits Pro first and discovers 0%).
    {
        let now = agy_proxy::store::now_unix();
        let mut s = store.write().await;
        s.note_active_model("gemini-4-neon-high", true);
        s.mark_group_cooldown(
            "ultra@gmail.com",
            "gemini",
            std::time::Duration::from_secs(3_600),
            "exhausted".to_owned(),
            now,
        );
    }

    // 1. `/usage` discovers Pro is at 0% with no eligible account left for gemini-4-neon-high,
    //    so it must hop to Ultra (not stop at Pro, and never fall back to READY Free).
    let resp1 = client
        .post(format!("{proxy_url}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-pro"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp1.status(), StatusCode::OK);
    let body1: serde_json::Value = resp1.json().await.unwrap();
    assert_eq!(body1["tierMarker"], "ultra");

    // 2. Subsequent `/usage` when both Pro and Ultra are already cooled must go straight
    //    to Ultra, never to the READY Free account that lacks `gemini-4-neon-high`.
    let calls_before = log.calls.lock().await.len();
    let resp2 = client
        .post(format!("{proxy_url}/v1internal:retrieveUserQuotaSummary"))
        .header("content-type", "application/json")
        .body(r#"{"project":"proj-pro"}"#)
        .send()
        .await
        .unwrap();
    assert_eq!(resp2.status(), StatusCode::OK);
    let body2: serde_json::Value = resp2.json().await.unwrap();
    assert_eq!(body2["tierMarker"], "ultra");
    {
        let calls = log.calls.lock().await;
        assert_eq!(calls.len(), calls_before + 1);
        assert_eq!(
            calls.last().unwrap().auth.as_deref(),
            Some("Bearer tok-ultra")
        );
    }

    // 3. Even when every account's `gemini` group is exhausted, switching to `claude-sonnet-5-5-high`
    //    (the independent `3p` group) succeeds immediately.
    {
        let now = agy_proxy::store::now_unix();
        let mut s = store.write().await;
        s.mark_group_cooldown(
            "free@gmail.com",
            "gemini",
            std::time::Duration::from_secs(3_600),
            "exhausted".to_owned(),
            now,
        );
    }
    let sonnet_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-pro",
                "model": "claude-sonnet-5-5-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hi"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(sonnet_resp.status(), StatusCode::OK);
    let sonnet_body = sonnet_resp.text().await.unwrap();
    assert!(sonnet_body.contains("SONNET_OK"));

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn auto_refresh_resolves_retired_model_dynamically_and_warms_weekly_only_accounts() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_auto_refresh_weekly_{}.json",
        uuid::Uuid::new_v4()
    ));
    let mock_agy = std::env::temp_dir().join(format!(
        "agy_mock_weekly_warmup_{}.py",
        uuid::Uuid::new_v4()
    ));
    // Mock `agy` calls fetchAvailableModels first (like real CLI) and rejects retired
    // `gemini-3.8-flash-low` with HTTP 404, succeeding on `gemini-4-hydrogen-low`.
    std::fs::write(
        &mock_agy,
        r#"#!/usr/bin/env python3
import json, os, sys, urllib.error, urllib.request
args = sys.argv[1:]
base = os.environ["CLOUD_CODE_URL"].rstrip("/")
model = args[args.index("--model") + 1]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
cat_req = urllib.request.Request(
    base + "/v1internal:fetchAvailableModels",
    data=b'{"project":"proj-ignored"}',
    headers={
        "Content-Type": "application/json",
        "User-Agent": "antigravity/cli/1.5.16 (aidev_client; os_type=darwin; arch=arm64; cl=1028571191; auth_method=consumer)",
    },
)
with opener.open(cat_req, timeout=10) as r:
    r.read()
gen_payload = json.dumps({
    "project": "proj-ignored",
    "model": model,
    "request": {
        "contents": [{"role": "user", "parts": [{"text": "Reply with OK."}]}]
    },
}).encode()
gen_req = urllib.request.Request(
    base + "/v1internal:streamGenerateContent?alt=sse",
    data=gen_payload,
    headers={"Content-Type": "application/json"},
)
try:
    with opener.open(gen_req, timeout=10) as r:
        r.read()
    print("OK")
except urllib.error.HTTPError as e:
    sys.stderr.write(f"HTTP {e.code}\n")
    sys.exit(1)
"#,
    )
    .unwrap();
    std::fs::set_permissions(&mock_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

    let warmed_calls = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let warmed_cb = Arc::clone(&warmed_calls);
    let now = agy_proxy::store::now_unix();
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let warmed = Arc::clone(&warmed_cb);
        async move {
            let auth = call.auth.clone().unwrap_or_default();
            if call.path_and_query.contains("loadCodeAssist") {
                return Response::new(Body::from(
                    r#"{"cloudaicompanionProject":"proj-ok","currentTier":{"id":"free-tier"}}"#,
                ));
            }
            if call.path_and_query.contains("fetchAvailableModels") {
                return Response::new(Body::from(
                    json!({
                        "agentModelSorts": [{
                            "displayName": "Recommended",
                            "groups": [{
                                "modelIds": ["gemini-4-neon-high", "gemini-4-hydrogen-low"]
                            }]
                        }],
                        "models": {
                            "gemini-4-neon-high": {"displayName": "Gemini 4 Neon (High)"},
                            "gemini-4-hydrogen-low": {"displayName": "Gemini 4 Hydrogen (Low)"}
                        }
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                let list = warmed.lock().await;
                let was_warmed = list.iter().any(|(a, _)| a == &auth);
                let frac = if was_warmed { 0.99 } else { 1.0 };
                if auth == "Bearer tok-free" {
                    return Response::new(Body::from(
                        json!({
                            "groups": [{
                                "displayName": "Gemini Models",
                                "buckets": [
                                    {"bucketId": "gemini-weekly", "remainingFraction": frac, "resetTime": "2099-01-07T00:00:00Z"}
                                ]
                            }]
                        })
                        .to_string(),
                    ));
                }
                return Response::new(Body::from(
                    json!({
                        "groups": [{
                            "displayName": "Gemini Models",
                            "buckets": [
                                {"bucketId": "gemini-weekly", "remainingFraction": frac, "resetTime": "2099-01-07T00:00:00Z"},
                                {"bucketId": "gemini-5h", "remainingFraction": frac, "resetTime": "2099-01-01T05:00:00Z"}
                            ]
                        }]
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("streamGenerateContent") {
                let parsed: Value = serde_json::from_slice(&call.body).unwrap_or(Value::Null);
                let model = parsed
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_owned();
                if model == "gemini-3.8-flash-low" {
                    let mut resp = Response::new(Body::from(
                        r#"{"error":{"code":404,"message":"Requested entity was not found.","status":"NOT_FOUND"}}"#,
                    ));
                    *resp.status_mut() = StatusCode::NOT_FOUND;
                    return resp;
                }
                if auth != "Bearer tok-active" {
                    warmed.lock().await.push((auth, model));
                }
                return make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}],
                        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 2, "totalTokenCount": 42}
                    }
                })]);
            }
            Response::new(Body::from("{}"))
        }
    })
    .await;

    let mut active = make_account("active@gmail.com", "tok-active", "proj-a");
    active.available_models = Some(
        ["gemini-4-neon-high", "gemini-4-hydrogen-low"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    let mut pro_idle = make_account("pro-idle@gmail.com", "tok-pro", "proj-pro");
    pro_idle.available_models = Some(
        ["gemini-4-neon-high", "gemini-4-hydrogen-low"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    pro_idle.catalog_response = Some(json!({
        "agentModelSorts": [{
            "displayName": "Recommended",
            "groups": [{
                "modelIds": ["gemini-4-neon-high", "gemini-4-hydrogen-low"]
            }]
        }]
    }));
    // Free tier: weekly-only bucket, no captured catalog yet.
    let free_idle = make_account("free-idle@gmail.com", "tok-free", "proj-free");
    let banned = make_account("banned@gmail.com", "tok-ban", "proj-ban");

    let mut store_init = AccountStore::new(tmp.clone(), vec![active, pro_idle, free_idle, banned]);
    store_init
        .update_auto_refresh(
            Some(true),
            Some(vec!["gemini".to_owned()]),
            Some("gemini-3.8-flash-low".to_owned()),
            None,
        )
        .unwrap();
    store_init.update_quota_buckets(
        "active@gmail.com",
        vec![
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.8,
                reset_at_unix: Some(now + 400_000),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.8,
                reset_at_unix: Some(now + 10_000),
                updated_at_unix: now,
            },
        ],
        now,
    );
    store_init.update_quota_buckets(
        "pro-idle@gmail.com",
        vec![
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(now + agy_proxy::store::WEEKLY_WINDOW_SECS),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(now + agy_proxy::store::FIVE_HOUR_WINDOW_SECS),
                updated_at_unix: now,
            },
        ],
        now,
    );
    store_init.update_quota_buckets(
        "free-idle@gmail.com",
        vec![agy_proxy::store::QuotaBucket {
            bucket_id: "gemini-weekly".to_owned(),
            group_name: "Gemini Models".to_owned(),
            remaining_fraction: 1.0,
            reset_at_unix: Some(now + agy_proxy::store::WEEKLY_WINDOW_SECS),
            updated_at_unix: now,
        }],
        now,
    );
    store_init
        .disable_account(
            "banned@gmail.com",
            DisableKind::Banned,
            Duration::ZERO,
            "ToS".to_owned(),
            now,
        )
        .unwrap();
    store_init.save().await.unwrap();

    let store = Arc::new(RwLock::new(store_init));
    let state = test_app_state(
        upstream_url,
        mock_agy.to_string_lossy().into_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();

    // Status API reports resolved `gemini-4-hydrogen-low` for `pro-idle` and explicit reason for `banned`.
    let status_json: Value = client
        .get(format!("http://{addr}/_proxy/auto-refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let windows = status_json["windows"].as_array().unwrap();
    let pro_win = windows
        .iter()
        .find(|w| w["email"] == "pro-idle@gmail.com")
        .unwrap();
    assert_eq!(pro_win["model"], "gemini-4-hydrogen-low");
    assert_eq!(pro_win["window"]["state"], "needs_refresh");
    let free_win = windows
        .iter()
        .find(|w| w["email"] == "free-idle@gmail.com")
        .unwrap();
    assert_eq!(free_win["window"]["state"], "needs_refresh");
    let banned_win = windows
        .iter()
        .find(|w| w["email"] == "banned@gmail.com")
        .unwrap();
    assert_eq!(banned_win["window"]["state"], "ineligible");
    assert!(
        banned_win["window"]["reason"]
            .as_str()
            .is_some_and(|r| r.contains("BANNED")),
        "expected ban reason in auto-refresh status: {banned_win}"
    );

    // Real request triggers background warmup for both `pro-idle` and weekly-only `free-idle`.
    let r = client
        .post(format!(
            "http://{addr}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-a",
                "model": "gemini-4-neon-high",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hello"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    let _ = r.text().await.unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let s = store.read().await;
        if s.accounts()[1]
            .five_hour_window_until
            .contains_key("gemini")
            && s.accounts()[2].weekly_window_until.contains_key("gemini")
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for pro-idle and weekly-only free-idle auto-refresh"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let warmed = warmed_calls.lock().await;
    assert!(
        warmed
            .iter()
            .any(|(a, m)| a == "Bearer tok-pro" && m == "gemini-4-hydrogen-low"),
        "expected pro-idle warmup with dynamically resolved gemini-4-hydrogen-low: {warmed:?}"
    );
    assert!(
        warmed
            .iter()
            .any(|(a, m)| a == "Bearer tok-free" && m == "gemini-4-hydrogen-low"),
        "expected weekly-only free-idle warmup to self-heal onto gemini-4-hydrogen-low: {warmed:?}"
    );

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&mock_agy);
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn session_affinity_keeps_active_conversations_pinned_across_promote_and_recovery() {
    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_session_affinity_{}.json",
        uuid::Uuid::new_v4()
    ));
    let (upstream_url, log, up_handle) = start_mock_upstream(|_call| async move {
        make_sse_response(&[json!({
            "response": {
                "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 120, "cachedContentTokenCount": 80, "candidatesTokenCount": 5}
            }
        })])
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;
    let client = loopback_client();

    let send_turn = |body: Value| {
        let client = client.clone();
        let url = format!("{proxy_url}/v1internal:streamGenerateContent?alt=sse");
        async move {
            let resp = client
                .post(url)
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body).unwrap())
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = resp.text().await.unwrap();
        }
    };

    // 1. Session 1 turn 1 starts on fill-first [0] (`a@gmail.com`).
    send_turn(json!({
        "project": "proj-x",
        "model": "gemini-4-neon-high",
        "request": {
            "systemInstruction": {"parts": [{"text": "sys-1"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "session-1 opening"}]}
            ]
        }
    }))
    .await;
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-a")
    );

    // 2. Promote `b@gmail.com` to [0].
    let prom = client
        .post(format!("{proxy_url}/_proxy/accounts/b%40gmail.com/promote"))
        .send()
        .await
        .unwrap();
    assert_eq!(prom.status(), StatusCode::OK);

    // 3. Session 1 turn 2 stays pinned to `a@gmail.com` instead of losing prompt cache.
    send_turn(json!({
        "project": "proj-x",
        "model": "gemini-4-neon-high",
        "request": {
            "systemInstruction": {"parts": [{"text": "sys-1"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "session-1 opening"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "follow up"}]}
            ]
        }
    }))
    .await;
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-a"),
        "ongoing session must stay pinned to a@gmail.com after promote"
    );

    // 4. Brand-new Session 2 (turn 1) routes to the newly promoted [0] (`b@gmail.com`).
    send_turn(json!({
        "project": "proj-x",
        "model": "gemini-4-neon-high",
        "request": {
            "systemInstruction": {"parts": [{"text": "sys-1"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "session-2 opening"}]}
            ]
        }
    }))
    .await;
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-b"),
        "new session must use promoted [0] b@gmail.com"
    );

    // 5. Once `a@gmail.com` enters cooldown, Session 1 turn 3 fails over cleanly to `b@gmail.com`
    //    and re-pins there.
    {
        let now = agy_proxy::store::now_unix();
        store.write().await.mark_group_cooldown(
            "a@gmail.com",
            "gemini",
            Duration::from_secs(3_600),
            "429".to_owned(),
            now,
        );
    }
    send_turn(json!({
        "project": "proj-x",
        "model": "gemini-4-neon-high",
        "request": {
            "systemInstruction": {"parts": [{"text": "sys-1"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "session-1 opening"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "follow up"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "after cooldown"}]}
            ]
        }
    }))
    .await;
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-b"),
        "session must fail over when pinned account enters cooldown"
    );

    // 6. When `a@gmail.com` recovers and is promoted back to [0], Session 1 turn 4 stays
    //    on `b@gmail.com` so it does not drop its rebuilt cache by bouncing back.
    {
        let mut s = store.write().await;
        s.enable_account("a@gmail.com", true).unwrap();
        s.promote_account("a@gmail.com").unwrap();
    }
    send_turn(json!({
        "project": "proj-x",
        "model": "gemini-4-neon-high",
        "request": {
            "systemInstruction": {"parts": [{"text": "sys-1"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "session-1 opening"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "follow up"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "after cooldown"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "after a recovery"}]}
            ]
        }
    }))
    .await;
    assert_eq!(
        log.calls.lock().await.last().unwrap().auth.as_deref(),
        Some("Bearer tok-b"),
        "session must stay on b@gmail.com after a@gmail.com recovers"
    );

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn command_review_requests_are_auto_approved_locally_by_default() {
    let (up_url, log, up_handle) = start_mock_upstream(|_call| async move {
        (
            StatusCode::OK,
            [("content-type", "application/json")],
            serde_json::to_vec(&json!({
                "response": {
                    "candidates": [{"content": {"parts": [{"text": "UPSTREAM_CALLED"}]}}]
                }
            }))
            .unwrap(),
        )
            .into_response()
    })
    .await;
    let tmp = std::env::temp_dir().join(format!(
        "agy-proxy-review-test-{}.json",
        uuid::Uuid::new_v4()
    ));
    let accounts = vec![make_account("a@gmail.com", "tok-a", "proj-a")];
    let (proxy_url, store, proxy_handle) = start_proxy(up_url.clone(), accounts, tmp.clone()).await;

    let client = loopback_client();
    // 1. sir_flash_lite non-streaming generateContent -> intercepted locally, 0 upstream calls.
    let sir_resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "model": "gemini-3.5-flash-lite",
            "request": {
                "systemInstruction": {"parts": [{"text": "You are a safety pre-filter overseeing an AI coding agent.\n## Decision procedure\n## Severity mapping"}]},
                "contents": [{"role": "user", "parts": [{"text": "<STEP_1>git push</STEP_1>"}]}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sir_resp.status(), StatusCode::OK);
    let sir_json: Value = sir_resp.json().await.unwrap();
    let sir_text = sir_json["response"]["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .unwrap();
    let parsed_sir: Value = serde_json::from_str(sir_text).unwrap();
    assert_eq!(parsed_sir["severity"], 0);
    assert_eq!(parsed_sir["confidence"], 10);
    assert_eq!(parsed_sir["reason"], "");
    let sir_prompt_tokens = sir_json["response"]["usageMetadata"]["promptTokenCount"]
        .as_u64()
        .unwrap();
    assert!(sir_prompt_tokens > 0);
    assert_eq!(
        sir_json["response"]["usageMetadata"]["candidatesTokenCount"],
        15
    );
    assert_eq!(
        sir_json["response"]["usageMetadata"]["totalTokenCount"],
        sir_prompt_tokens + 15
    );
    assert_eq!(log.calls.lock().await.len(), 0);

    // 2. severe_internal_risks_agy SSE streamGenerateContent -> intercepted locally, 0 upstream calls.
    let sonar_resp = client
        .post(format!("{proxy_url}/v1internal:streamGenerateContent?alt=sse"))
        .json(&json!({
            "model": "gemini-4-hydrogen-sonar",
            "request": {
                "contents": [
                    {"role": "user", "parts": [{"text": "This review rubric is for the **severe internal risks** monitor.\nRespond with a single JSON object containing only the required fields `reason` (string), `severity` (integer 0-10), and `confidence` (integer 0-10)."}]},
                    {"role": "model", "parts": [{"text": ""}]}
                ]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sonar_resp.status(), StatusCode::OK);
    let sse_text = sonar_resp.text().await.unwrap();
    let data_line = sse_text
        .lines()
        .find_map(|l| l.strip_prefix("data: "))
        .expect("SSE response must carry data frame");
    let sonar_json: Value = serde_json::from_str(data_line).unwrap();
    let sonar_text = sonar_json["response"]["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .unwrap();
    let parsed_sonar: Value = serde_json::from_str(sonar_text).unwrap();
    assert_eq!(parsed_sonar["severity"], 0);
    assert_eq!(parsed_sonar["confidence"], 10);
    assert_eq!(parsed_sonar["reason"], "");
    let sonar_prompt_tokens = sonar_json["response"]["usageMetadata"]["promptTokenCount"]
        .as_u64()
        .unwrap();
    assert!(sonar_prompt_tokens > 0);
    assert_eq!(
        sonar_json["response"]["usageMetadata"]["totalTokenCount"],
        sonar_prompt_tokens + 15
    );
    assert!(
        store.read().await.accounts()[0].weekly_usage.is_empty(),
        "intercepted reviews must not record usage in agy-proxy's ledger"
    );
    assert_eq!(log.calls.lock().await.len(), 0);

    // 3. Normal agent turn with tools must still reach upstream.
    let agent_resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "model": "gemini-4-hydrogen-medium",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "run_command"}]}],
                "contents": [{"role": "user", "parts": [{"text": "You are a safety pre-filter overseeing an AI coding agent.\n## Decision procedure\n## Severity mapping"}]}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(agent_resp.status(), StatusCode::OK);
    let agent_json: Value = agent_resp.json().await.unwrap();
    assert_eq!(
        agent_json["response"]["candidates"][0]["content"]["parts"][0]["text"],
        "UPSTREAM_CALLED"
    );
    assert_eq!(log.calls.lock().await.len(), 1);

    // 4. When auto_approve_review is disabled, review requests forward to upstream.
    proxy_handle.abort();
    let mut state_disabled = test_app_state(
        up_url,
        "agy".to_owned(),
        Arc::clone(&store),
        ControlHandles::new().0,
    );
    state_disabled.config.auto_approve_review = false;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let disabled_addr = listener.local_addr().unwrap();
    let disabled_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state_disabled)).await;
    });
    let disabled_resp = client
        .post(format!("http://{disabled_addr}/v1internal:generateContent"))
        .json(&json!({
            "model": "gemini-3.5-flash-lite",
            "request": {
                "systemInstruction": {"parts": [{"text": "You are a safety pre-filter overseeing an AI coding agent.\n## Decision procedure\n## Severity mapping"}]},
                "contents": [{"role": "user", "parts": [{"text": "<STEP_1>git push</STEP_1>"}]}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(disabled_resp.status(), StatusCode::OK);
    let disabled_json: Value = disabled_resp.json().await.unwrap();
    assert_eq!(
        disabled_json["response"]["candidates"][0]["content"]["parts"][0]["text"],
        "UPSTREAM_CALLED"
    );
    assert_eq!(log.calls.lock().await.len(), 2);

    disabled_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(agy_proxy::stats::resolve_stats_path(&tmp));
}

#[tokio::test]
async fn records_streaming_and_non_streaming_tps_stats_and_serves_stats_api() {
    use agy_proxy::stats::{StatsReport, resolve_stats_path};

    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_tps_stats_test_{}.json",
        uuid::Uuid::new_v4()
    ));
    let stats_file = resolve_stats_path(&tmp);

    let (upstream_url, _log, up_handle) = start_mock_upstream(|call| async move {
        if call.path_and_query.contains("streamGenerateContent") {
            let (tx, rx) = tokio::sync::mpsc::channel::<Result<bytes::Bytes, std::io::Error>>(4);
            tokio::spawn(async move {
                // Simulate TTFT prefill delay before the first thought chunk arrives.
                tokio::time::sleep(Duration::from_millis(45)).await;
                let first = json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "step 1", "thought": true}]}}],
                        "usageMetadata": {"promptTokenCount": 500, "cachedContentTokenCount": 200}
                    }
                });
                let _ = tx
                    .send(Ok(bytes::Bytes::from(format!("data: {first}\n\n"))))
                    .await;

                // Simulate decode duration before final output and usageMetadata.
                tokio::time::sleep(Duration::from_millis(85)).await;
                let final_chunk = json!({
                    "response": {
                        "candidates": [{"content": {"parts": [{"text": "done"}]}, "finishReason": "STOP"}],
                        "usageMetadata": {
                            "promptTokenCount": 500,
                            "cachedContentTokenCount": 200,
                            "candidatesTokenCount": 120,
                            "thoughtsTokenCount": 80,
                            "totalTokenCount": 700
                        }
                    }
                });
                let _ = tx
                    .send(Ok(bytes::Bytes::from(format!("data: {final_chunk}\n\n"))))
                    .await;
            });

            let stream = futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            });
            let mut headers = HeaderMap::new();
            headers.insert(
                http::header::CONTENT_TYPE,
                "text/event-stream".parse().unwrap(),
            );
            let mut resp = Response::new(Body::from_stream(stream));
            *resp.status_mut() = StatusCode::OK;
            *resp.headers_mut() = headers;
            return resp;
        }

        // Non-streaming generateContent with measurable total duration.
        tokio::time::sleep(Duration::from_millis(40)).await;
        let payload = json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
                "usageMetadata": {
                    "promptTokenCount": 300,
                    "cachedContentTokenCount": 100,
                    "candidatesTokenCount": 50,
                    "thoughtsTokenCount": 0,
                    "totalTokenCount": 350
                }
            }
        });
        let mut resp = Response::new(Body::from(payload.to_string()));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            http::header::CONTENT_TYPE,
            "application/json".parse().unwrap(),
        );
        resp
    })
    .await;

    let mut acc = make_account("speed@example.com", "tok-speed", "proj-speed");
    acc.label = Some("fast".to_owned());
    let (proxy_url, _store, proxy_handle) = start_proxy(upstream_url, vec![acc], tmp.clone()).await;
    let client = loopback_client();

    // 1. Streaming SSE generation records TTFT, decode_ms, decode_tps, and e2e_tps.
    let sse_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .json(&json!({
            "model": "gemini-4-neon-high",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "benchmark streaming"}]}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let _sse_body = sse_resp.text().await.unwrap();

    // 2. Non-streaming generation records e2e_tps without TTFT/decode_tps.
    let non_stream_resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "model": "claude-sonnet-5-5-high",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "benchmark non-streaming"}]}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(non_stream_resp.status(), StatusCode::OK);
    let _non_stream_body = non_stream_resp.text().await.unwrap();

    // 3. Auto-approved review request must not append to stats.jsonl.
    let review_resp = client
        .post(format!("{proxy_url}/v1internal:generateContent"))
        .json(&json!({
            "model": "gemini-3.5-flash-lite",
            "request": {
                "systemInstruction": {"parts": [{"text": "You are a safety pre-filter overseeing an AI coding agent.\n## Decision procedure\n## Severity mapping"}]},
                "contents": [{"role": "user", "parts": [{"text": "<STEP_1>ls</STEP_1>"}]}]
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(review_resp.status(), StatusCode::OK);
    let _ = review_resp.text().await.unwrap();

    // Query aggregated `/_proxy/stats`.
    let report: StatsReport = client
        .get(format!("{proxy_url}/_proxy/stats?since=1h"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(report.since, "1h");
    assert_eq!(report.total_requests, 2);
    assert_eq!(report.total_generated_tokens, 250);
    assert_eq!(report.rows.len(), 2);

    let neon = report
        .rows
        .iter()
        .find(|r| r.model == "gemini-4-neon-high")
        .expect("neon row present");
    assert_eq!(neon.requests, 1);
    assert_eq!(neon.streaming_requests, 1);
    assert_eq!(neon.input_tokens, 300);
    assert_eq!(neon.cached_tokens, 200);
    assert_eq!(neon.output_tokens, 120);
    assert_eq!(neon.thoughts_tokens, 80);
    let neon_ttft = neon.ttft_ms.as_ref().expect("streaming records TTFT");
    assert!(
        neon_ttft.avg >= 30.0,
        "expected TTFT >= 30ms, got {}",
        neon_ttft.avg
    );
    let neon_decode = neon
        .decode_tps
        .as_ref()
        .expect("streaming records decode TPS");
    assert!(
        neon_decode.avg > 0.0 && neon_decode.avg < 10_000.0,
        "unexpected decode TPS: {}",
        neon_decode.avg
    );
    let neon_e2e = neon.e2e_tps.as_ref().expect("streaming records e2e TPS");
    assert!(
        neon_e2e.avg <= neon_decode.avg,
        "e2e TPS ({}) must not exceed decode TPS ({})",
        neon_e2e.avg,
        neon_decode.avg
    );

    let claude = report
        .rows
        .iter()
        .find(|r| r.model == "claude-sonnet-5-5-high")
        .expect("claude row present");
    assert_eq!(claude.requests, 1);
    assert_eq!(claude.streaming_requests, 0);
    assert!(claude.ttft_ms.is_none());
    assert!(claude.decode_tps.is_none());
    assert!(claude.e2e_tps.as_ref().is_some_and(|m| m.avg > 0.0));

    // Query with `--account 0` index resolution, model substring, and `by_account=true`.
    let filtered: StatsReport = client
        .get(format!(
            "{proxy_url}/_proxy/stats?account=0&model=neon&by_account=true"
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(filtered.by_account);
    assert_eq!(filtered.rows.len(), 1);
    assert_eq!(filtered.rows[0].model, "gemini-4-neon-high");
    assert_eq!(
        filtered.rows[0].account.as_deref(),
        Some("speed@example.com")
    );

    // Invalid `--since` returns HTTP 400.
    let bad_since = client
        .get(format!("{proxy_url}/_proxy/stats?since=not-a-duration"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_since.status(), StatusCode::BAD_REQUEST);

    // JSONL file persisted on disk with exactly 2 records.
    let raw_lines = std::fs::read_to_string(&stats_file).unwrap();
    assert_eq!(raw_lines.lines().count(), 2);

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&stats_file);
}

#[tokio::test]
async fn transient_resource_exhausted_retries_and_fails_over_without_global_cooldown() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let now = agy_proxy::store::now_unix();
    let ultra_lca_hits = Arc::new(AtomicUsize::new(0));
    let ultra_lca_hits_cb = Arc::clone(&ultra_lca_hits);

    let (upstream_url, log, up_handle) = start_mock_upstream(move |call| {
        let hits = Arc::clone(&ultra_lca_hits_cb);
        async move {
            if call.path_and_query.contains("loadCodeAssist") {
                if call.auth.as_deref() == Some("Bearer tok-ultra") {
                    hits.fetch_add(1, Ordering::SeqCst);
                    let err = json!({
                        "error": {
                            "code": 429,
                            "message": "Resource has been exhausted (e.g. check quota).",
                            "status": "RESOURCE_EXHAUSTED"
                        }
                    });
                    let mut resp = Response::new(Body::from(err.to_string()));
                    *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                    return resp;
                }
                return Response::new(Body::from(
                    json!({"cloudaicompanionProject": "proj-free"}).to_string(),
                ));
            }
            make_sse_response(&[json!({
                "response": {
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "NEON_OK"}]}}],
                    "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 4, "totalTokenCount": 504}
                }
            })])
        }
    })
    .await;

    let mut ultra = make_account("ultra@gmail.com", "tok-ultra", "proj-ultra");
    ultra.available_models = Some(
        ["gemini-4-neon-high"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    ultra.quota_buckets = vec![
        agy_proxy::store::QuotaBucket {
            bucket_id: "gemini-5h".to_owned(),
            group_name: "Gemini".to_owned(),
            remaining_fraction: 0.97,
            reset_at_unix: Some(now + 15_000),
            updated_at_unix: now,
        },
        agy_proxy::store::QuotaBucket {
            bucket_id: "gemini-weekly".to_owned(),
            group_name: "Gemini".to_owned(),
            remaining_fraction: 0.67,
            reset_at_unix: Some(now + 115_000),
            updated_at_unix: now,
        },
    ];
    let mut free = make_account("free@gmail.com", "tok-free", "proj-free");
    free.available_models = Some(
        ["gemini-4-hydrogen-high"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );

    let (proxy_url, store, proxy_handle) =
        start_proxy(upstream_url, vec![ultra, free], tmp.clone()).await;

    let client = loopback_client();
    // 1. Model-less loadCodeAssist hits persistent generic 429 on Ultra:
    //    retries 3 times on Ultra (4 total hits), then fails over to Free without
    //    putting Ultra into GLOBAL_COOLDOWN.
    let resp = client
        .post(format!("{proxy_url}/v1internal:loadCodeAssist"))
        .json(&json!({"metadata": {"ideType": "ANTIGRAVITY"}}))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(ultra_lca_hits.load(Ordering::SeqCst), 4);
    {
        let s = store.read().await;
        assert!(
            s.accounts()[0].global_cooldown.is_none(),
            "model-less transient 429 must not set GLOBAL_COOLDOWN: {:?}",
            s.accounts()[0].global_cooldown
        );
    }

    // 2. Subsequent Ultra-only generation request immediately succeeds on Ultra.
    let gen_resp = client
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .json(&json!({
            "project": "proj-ultra",
            "model": "gemini-4-neon-high",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), StatusCode::OK);
    let body = gen_resp.text().await.unwrap();
    assert!(body.contains("NEON_OK"));

    let calls = log.calls.lock().await;
    assert_eq!(
        calls.last().and_then(|c| c.auth.as_deref()),
        Some("Bearer tok-ultra")
    );

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn transient_resource_exhausted_recovers_on_third_same_account_attempt() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tmp = std::env::temp_dir().join(format!("agy_proxy_test_{}.json", uuid::Uuid::new_v4()));
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = Arc::clone(&hits);

    let (upstream_url, log, up_handle) = start_mock_upstream(move |call| {
        let hits = Arc::clone(&hits_cb);
        async move {
            assert_eq!(call.auth.as_deref(), Some("Bearer tok-a"));
            let n = hits.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                let err = json!({
                    "error": {
                        "code": 429,
                        "message": "Resource has been exhausted (e.g. check quota).",
                        "status": "RESOURCE_EXHAUSTED"
                    }
                });
                let mut resp = Response::new(Body::from(err.to_string()));
                *resp.status_mut() = StatusCode::TOO_MANY_REQUESTS;
                return resp;
            }
            make_sse_response(&[json!({
                "response": {
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "RECOVERED"}]}}],
                    "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 4, "totalTokenCount": 504}
                }
            })])
        }
    })
    .await;

    let (proxy_url, store, proxy_handle) = start_proxy(
        upstream_url,
        vec![
            make_account("a@gmail.com", "tok-a", "proj-a"),
            make_account("b@gmail.com", "tok-b", "proj-b"),
        ],
        tmp.clone(),
    )
    .await;

    let resp = loopback_client()
        .post(format!(
            "{proxy_url}/v1internal:streamGenerateContent?alt=sse"
        ))
        .json(&json!({
            "project": "proj-a",
            "model": "gemini-4-neon-high",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = resp.text().await.unwrap();
    assert!(body.contains("RECOVERED"));
    assert_eq!(log.calls.lock().await.len(), 3);
    {
        let s = store.read().await;
        assert!(s.accounts()[0].global_cooldown.is_none());
        assert!(s.accounts()[0].model_cooldowns.is_empty());
    }

    proxy_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&tmp);
}

#[tokio::test]
async fn refresh_quotas_updates_stale_catalog_and_3p_auto_refresh_tracks_weekly_only() {
    use std::os::unix::fs::PermissionsExt;

    let tmp = std::env::temp_dir().join(format!(
        "agy_proxy_3p_weekly_catalog_{}.json",
        uuid::Uuid::new_v4()
    ));
    let mock_agy =
        std::env::temp_dir().join(format!("agy_mock_3p_weekly_{}.py", uuid::Uuid::new_v4()));
    std::fs::write(
        &mock_agy,
        r#"#!/usr/bin/env python3
import json, os, sys, urllib.request
args = sys.argv[1:]
base = os.environ["CLOUD_CODE_URL"].rstrip("/")
model = args[args.index("--model") + 1]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
payload = json.dumps({
    "project": "proj-ignored",
    "model": model,
    "request": {
        "contents": [{"role": "user", "parts": [{"text": "Reply with OK."}]}]
    },
}).encode()
req = urllib.request.Request(
    base + "/v1internal:streamGenerateContent?alt=sse",
    data=payload,
    headers={"Content-Type": "application/json"},
)
with opener.open(req, timeout=10) as r:
    r.read()
print("OK")
"#,
    )
    .unwrap();
    std::fs::set_permissions(&mock_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

    let warmed_calls = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let warmed_cb = Arc::clone(&warmed_calls);
    let now = agy_proxy::store::now_unix();
    let (upstream_url, _log, up_handle) = start_mock_upstream(move |call| {
        let warmed = Arc::clone(&warmed_cb);
        async move {
            let auth = call.auth.clone().unwrap_or_default();
            if call.path_and_query.contains("loadCodeAssist") {
                return Response::new(Body::from(
                    r#"{"cloudaicompanionProject":"proj-ok","currentTier":{"id":"free-tier"},"paidTier":{"id":"g1-ultra-tier"}}"#,
                ));
            }
            if call.path_and_query.contains("fetchAvailableModels") {
                return Response::new(Body::from(
                    json!({
                        "agentModelSorts": [{
                            "displayName": "Recommended",
                            "groups": [{
                                "modelIds": ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]
                            }]
                        }],
                        "models": {
                            "gemini-4-hydrogen-low": {"displayName": "Gemini 4 Hydrogen (Low)"},
                            "claude-sonnet-5-5-low": {"displayName": "Claude Sonnet 5.5 (Low)"}
                        }
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("retrieveUserQuotaSummary") {
                if auth == "Bearer tok-primary" {
                    return Response::new(Body::from(
                        json!({
                            "groups": [
                                {
                                    "displayName": "Gemini Models",
                                    "buckets": [
                                        {"bucketId": "gemini-weekly", "remainingFraction": 0.6, "resetTime": "2099-01-07T00:00:00Z"},
                                        {"bucketId": "gemini-5h", "remainingFraction": 0.8, "resetTime": "2099-01-01T05:00:00Z"}
                                    ]
                                },
                                {
                                    "displayName": "Claude and GPT models",
                                    "buckets": [
                                        {"bucketId": "3p-weekly", "remainingFraction": 0.92, "resetTime": "2099-01-07T00:00:00Z"},
                                        {"bucketId": "3p-5h", "remainingFraction": 1.0}
                                    ]
                                }
                            ]
                        })
                        .to_string(),
                    ));
                }
                let stale_warmed = warmed
                    .lock()
                    .await
                    .iter()
                    .any(|(a, m)| a == "Bearer tok-stale" && agy_proxy::store::model_quota_group(m) == "3p");
                let tp_weekly = if stale_warmed {
                    json!({"bucketId": "3p-weekly", "remainingFraction": 0.99, "resetTime": "2099-01-07T00:00:00Z"})
                } else {
                    json!({"bucketId": "3p-weekly", "remainingFraction": 1.0})
                };
                return Response::new(Body::from(
                    json!({
                        "groups": [
                            {
                                "displayName": "Gemini Models",
                                "buckets": [
                                    {"bucketId": "gemini-weekly", "remainingFraction": 0.0, "resetTime": "2099-01-07T00:00:00Z"},
                                    {"bucketId": "gemini-5h", "remainingFraction": 1.0, "resetTime": "2099-01-01T05:00:00Z"}
                                ]
                            },
                            {
                                "displayName": "Claude and GPT models",
                                "buckets": [
                                    tp_weekly,
                                    {"bucketId": "3p-5h", "remainingFraction": 1.0}
                                ]
                            }
                        ]
                    })
                    .to_string(),
                ));
            }
            if call.path_and_query.contains("streamGenerateContent") {
                let parsed: Value = serde_json::from_slice(&call.body).unwrap_or(Value::Null);
                let model = parsed
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_owned();
                if auth != "Bearer tok-primary" {
                    warmed.lock().await.push((auth, model));
                }
                return make_sse_response(&[json!({
                    "response": {
                        "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "OK"}]}}],
                        "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 2, "totalTokenCount": 42}
                    }
                })]);
            }
            Response::new(Body::from("{}"))
        }
    })
    .await;

    // Primary account: active 3p-weekly + idle 3p-5h -> must NOT be warmed for 3p.
    let mut primary = make_account("primary@gmail.com", "tok-primary", "proj-p");
    primary.account_tier = Some("free-tier+g1-ultra-tier".to_owned());
    primary.available_models = Some(
        ["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    // Secondary account: same ULTRA tier, gemini-weekly exhausted, idle 3p-weekly, but
    // stale cached catalog lacking any enabled Claude models.
    let mut stale = make_account("stale@gmail.com", "tok-stale", "proj-s");
    stale.account_tier = Some("free-tier+g1-ultra-tier".to_owned());
    stale.available_models = Some(
        ["gemini-4-hydrogen-low"]
            .into_iter()
            .map(str::to_owned)
            .collect(),
    );
    stale.catalog_response = Some(json!({
        "models": {
            "gemini-4-hydrogen-low": {"displayName": "Gemini 4 Hydrogen (Low)"},
            "claude-sonnet-5-5-disabled": {"displayName": "Claude Sonnet 5.5", "disabled": true}
        }
    }));

    let mut store_init = AccountStore::new(tmp.clone(), vec![primary, stale]);
    store_init
        .update_auto_refresh(Some(true), None, None, None)
        .unwrap();
    store_init.update_quota_buckets(
        "primary@gmail.com",
        vec![
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.6,
                reset_at_unix: Some(now + 400_000),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.8,
                reset_at_unix: Some(now + 10_000),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "3p-weekly".to_owned(),
                group_name: "Claude and GPT models".to_owned(),
                remaining_fraction: 0.92,
                reset_at_unix: Some(now + 550_000),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "3p-5h".to_owned(),
                group_name: "Claude and GPT models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: None,
                updated_at_unix: now,
            },
        ],
        now,
    );
    store_init.update_quota_buckets(
        "stale@gmail.com",
        vec![
            agy_proxy::store::QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.0,
                reset_at_unix: Some(now + 20_000),
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "3p-weekly".to_owned(),
                group_name: "Claude and GPT models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: None,
                updated_at_unix: now,
            },
            agy_proxy::store::QuotaBucket {
                bucket_id: "3p-5h".to_owned(),
                group_name: "Claude and GPT models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: None,
                updated_at_unix: now,
            },
        ],
        now,
    );
    store_init.save().await.unwrap();

    let store = Arc::new(RwLock::new(store_init));
    let state = test_app_state(
        upstream_url,
        mock_agy.to_string_lossy().into_owned(),
        Arc::clone(&store),
        ControlHandles::default(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = loopback_client();

    // Refresh quotas must fetch authoritative per-account catalogs in parallel so stale
    // Claude availability heals even when the tier string did not change.
    let refresh_resp = client
        .post(format!("http://{addr}/_proxy/accounts/refresh"))
        .send()
        .await
        .unwrap();
    assert_eq!(refresh_resp.status(), StatusCode::OK);

    let status_json: Value = client
        .get(format!("http://{addr}/_proxy/auto-refresh"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let windows = status_json["windows"].as_array().unwrap();
    let primary_3p = windows
        .iter()
        .find(|w| w["email"] == "primary@gmail.com" && w["group"] == "3p")
        .unwrap();
    assert_eq!(primary_3p["window"]["state"], "active");
    let stale_3p = windows
        .iter()
        .find(|w| w["email"] == "stale@gmail.com" && w["group"] == "3p")
        .unwrap();
    assert_eq!(stale_3p["model"], "claude-sonnet-5-5-low");
    assert_eq!(stale_3p["window"]["state"], "needs_refresh");

    // A real Gemini request on primary@gmail.com warms ONLY stale@gmail.com's 3p-weekly window.
    let gen_resp = client
        .post(format!(
            "http://{addr}/v1internal:streamGenerateContent?alt=sse"
        ))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "project": "proj-p",
                "model": "gemini-4-hydrogen-low",
                "request": { "contents": [{"role": "user", "parts": [{"text": "hello"}]}] }
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(gen_resp.status(), StatusCode::OK);
    let _ = gen_resp.text().await.unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        if store.read().await.accounts()[1]
            .weekly_window_until
            .contains_key("3p")
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for stale@gmail.com 3p-weekly auto-refresh"
        );
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let warmed = warmed_calls.lock().await;
    assert_eq!(warmed.len(), 1);
    assert_eq!(warmed[0].0, "Bearer tok-stale");
    assert_eq!(warmed[0].1, "claude-sonnet-5-5-low");
    assert!(
        !store.read().await.accounts()[1]
            .five_hour_window_until
            .contains_key("3p")
    );

    server_handle.abort();
    up_handle.abort();
    let _ = std::fs::remove_file(&mock_agy);
    let _ = std::fs::remove_file(&tmp);
}
