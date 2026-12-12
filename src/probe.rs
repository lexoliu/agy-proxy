use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use bytes::Bytes;
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::sync::{Mutex, RwLock};

use crate::config::RuntimeConfig;
use crate::detector::{
    QuotaScope, SseEventScanner, evaluate_chunk_json, extract_antigravity_cli_user_agent,
    extract_available_models, extract_candidate_text, extract_first_https_url,
    extract_quota_buckets_from_summary, extract_usage_delta, finalize_eof_verdict, inspect_request,
    is_account_disabled_http_error, is_account_verification_http_error,
    is_authoritative_catalog_request, is_location_ineligible_text, is_model_not_found_http_error,
    is_quota_http_error, parse_quota_cooldown, resolve_in_band_quota_cooldown,
};
use crate::error::{ProxyError, format_reqwest_error};
use crate::oauth::refresh_access_token;
use crate::proxy::{same_account_429_retry_wait, transient_429_retry_limit};
use crate::replay::{
    extract_current_tier_from_load_code_assist, extract_location_ineligible_from_load_code_assist,
    extract_project_from_load_code_assist, extract_verification_required_from_load_code_assist,
    filter_request_headers, filter_response_headers, prepare_body_for_account,
};
use crate::store::{
    AccountSnapshot, AccountStore, DisableKind, FiveHourWindowState, auto_refresh_tracks_five_hour,
    now_unix,
};

/// Sizes concurrent direct upstream quota refreshes to the host's available parallelism.
fn quota_refresh_concurrency() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(8)
        .max(4)
}

/// Temporary `agy` subprocess working directory removed synchronously on drop, so a
/// probe future cancelled mid-flight (e.g. by a disconnected HTTP caller) still
/// cleans up instead of leaking directories under the system temp dir.
struct TempWorkdir(std::path::PathBuf);

impl TempWorkdir {
    async fn create(prefix: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", uuid::Uuid::new_v4()));
        let _ = tokio::fs::create_dir_all(&dir).await;
        Self(dir)
    }
}

impl Drop for TempWorkdir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Owns the pinned loopback server's shutdown channel and task. On drop it signals
/// graceful shutdown and aborts the task so a cancelled probe never leaks the
/// listener; `shutdown` awaits clean termination on the normal path.
struct LoopbackGuard {
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
    srv_handle: tokio::task::JoinHandle<()>,
}

impl LoopbackGuard {
    /// Signals graceful shutdown and awaits the server task's clean exit.
    async fn shutdown(mut self) {
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(());
        }
        let _ = (&mut self.srv_handle).await;
    }
}

impl Drop for LoopbackGuard {
    fn drop(&mut self) {
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(());
        }
        // Abort is a no-op once the server task has already finished.
        self.srv_handle.abort();
    }
}

/// Primary probe model for paid tiers (`Pro`, `Ultra-Lite`, `Ultra`).
pub const DEFAULT_PROBE_MODEL: &str = "gemini-4-neon-medium";
/// Fallback probe model for tiers whose catalog excludes Neon (e.g. `Free`) when no catalog has been captured yet.
pub const FALLBACK_PROBE_MODEL: &str = "gemini-4-hydrogen-medium";
/// Antigravity CLI version observed in live `agy 1.5.16` traffic, used only before
/// a live `antigravity/cli/...` `User-Agent` has been captured from proxied requests.
const DEFAULT_CLI_VERSION: &str = "1.5.16";
/// Changelist identifier paired with `DEFAULT_CLI_VERSION` in observed `agy 1.5.16` requests.
const DEFAULT_CLI_CL: &str = "1028571191";
const LOAD_CODE_ASSIST_PATH: &str = "/v1internal:loadCodeAssist";
const RETRIEVE_USER_QUOTA_SUMMARY_PATH: &str = "/v1internal:retrieveUserQuotaSummary";
const FETCH_AVAILABLE_MODELS_PATH: &str = "/v1internal:fetchAvailableModels";
const LOAD_CODE_ASSIST_BODY: &[u8] = br#"{"metadata":{"ideType":"ANTIGRAVITY"}}"#;
/// Hard deadline on `agy -p` warmup: `60s` `--print-timeout` plus `30s` startup/OAuth slack.
const WARMUP_SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(90);
/// Hard deadline on `agy -p` health probes: `120s` `--print-timeout` plus `30s` startup/OAuth slack.
const PROBE_SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(150);
/// CLI HTTP client timeout for `/_proxy/accounts/{target}/test`: `150s` server probe bound plus `30s` headroom.
pub const PROBE_HTTP_TIMEOUT: Duration = Duration::from_secs(180);
/// Request timeout for non-streaming preflight calls (`loadCodeAssist`, `fetchAvailableModels`, `retrieveUserQuotaSummary`).
const NON_STREAMING_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(60);
const DEEP_PROBE_CONTEXT_BYTES: usize = 560_000;
const DEEP_PROBE_MIN_PROMPT_TOKENS: u64 = 135_000;
const WORLD_KNOWLEDGE_SCHEMA: &str = r#"{"type":"object","properties":{"known":{"type":"boolean"},"reactive_crate":{"type":"string"},"author_github":{"type":"string"},"tail_marker":{"type":"string"},"summary":{"type":"string"}},"required":["known","reactive_crate","author_github","tail_marker","summary"],"additionalProperties":false}"#;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProbeVerdict {
    Healthy,
    ContextLoss,
    DegradedModel,
    Banned,
    VerificationRequired,
    QuotaLimited,
    UpstreamError,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountProbeReport {
    pub email: String,
    pub model: String,
    pub healthy: bool,
    pub verdict: ProbeVerdict,
    pub detail: String,
    pub status_after: String,
    pub mode: String,
    pub observed_prompt_tokens: Option<u64>,
    pub cached_tokens: Option<u64>,
    pub expected_min_prompt_tokens: Option<u64>,
    pub world_knowledge_known: Option<bool>,
    pub reactive_crate: Option<String>,
    pub author_github: Option<String>,
    pub tail_marker_matched: Option<bool>,
    pub world_knowledge_summary: Option<String>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorldKnowledgeAnswer {
    pub known: bool,
    pub reactive_crate: String,
    pub author_github: String,
    pub tail_marker: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WarmupVerdict {
    Started,
    AlreadyActive,
    SkippedIneligible,
    QuotaLimited,
    Banned,
    VerificationRequired,
    UpstreamError,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountWarmupReport {
    pub email: String,
    pub group: String,
    pub model: String,
    pub verdict: WarmupVerdict,
    pub detail: String,
    pub reset_at_unix: Option<u64>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PinnedMode {
    QuickProbe,
    DeepProbe,
    Warmup,
}

#[derive(Debug, Default)]
struct PinnedTelemetry {
    observed_prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    expected_min_prompt_tokens: Option<u64>,
    candidate_text: String,
    generation_succeeded: bool,
    banned_reason: Option<String>,
    verification_reason: Option<String>,
    quota_hit: Option<(Duration, QuotaScope, String)>,
    context_loss_detail: Option<String>,
    http_error: Option<(StatusCode, String)>,
}

#[derive(Clone)]
struct PinnedProbeState {
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: RuntimeConfig,
    email: String,
    model: String,
    mode: PinnedMode,
    allow_disk_save: bool,
    telemetry: Arc<Mutex<PinnedTelemetry>>,
}

async fn spawn_pinned_loopback(
    pinned_state: PinnedProbeState,
) -> Result<(std::net::SocketAddr, LoopbackGuard), ProxyError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let srv_handle = tokio::spawn(async move {
        let app = Router::new()
            .fallback(handle_pinned_passthrough)
            .with_state(pinned_state);
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_rx.await;
            })
            .await;
    });
    Ok((
        addr,
        LoopbackGuard {
            stop_tx: Some(stop_tx),
            srv_handle,
        },
    ))
}

/// Builds the fallback Antigravity CLI `User-Agent` fingerprint matching the
/// current host OS and architecture (`antigravity/cli/<ver> (aidev_client; ...)`).
pub fn default_client_user_agent() -> String {
    let os_type = match std::env::consts::OS {
        "macos" => "darwin",
        other => other,
    };
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "amd64",
        other => other,
    };
    format!(
        "antigravity/cli/{DEFAULT_CLI_VERSION} (aidev_client; os_type={os_type}; arch={arch}; cl={DEFAULT_CLI_CL}; auth_method=consumer)"
    )
}

/// Refreshes upstream quota buckets, authoritative model catalogs, project IDs, account
/// tiers, and verification/ban status for all configured accounts by calling
/// `loadCodeAssist`, `retrieveUserQuotaSummary`, and `fetchAvailableModels` directly
/// with the Antigravity CLI client fingerprint.
pub async fn refresh_all_quotas(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    allow_disk_save: bool,
) -> Vec<String> {
    let emails: Vec<String> = {
        let s = store.read().await;
        s.accounts().iter().map(|a| a.email.clone()).collect()
    };
    if emails.is_empty() {
        return Vec::new();
    }

    let results: Vec<Result<(), String>> = stream::iter(emails)
        .map(|email| {
            let store = Arc::clone(&store);
            let http = http.clone();
            let config = config.clone();
            async move { refresh_single_account_quota(store, http, &config, &email).await }
        })
        .buffer_unordered(quota_refresh_concurrency())
        .collect()
        .await;

    if allow_disk_save {
        let snap = store.read().await.snapshot_for_save();
        snap.commit_logged().await;
    }

    results.into_iter().filter_map(Result::err).collect()
}

async fn refresh_single_account_quota(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    email: &str,
) -> Result<(), String> {
    let (mut project_id, user_agent) = {
        let s = store.read().await;
        let snap = s
            .snapshot_for_target(email)
            .map_err(|e| format!("{email}: {e}"))?;
        let ua = s
            .client_user_agent()
            .map(str::to_owned)
            .unwrap_or_else(default_client_user_agent);
        (snap.project_id, ua)
    };

    let (lca_status, lca_body) = post_quota_endpoint(
        &store,
        &http,
        config,
        email,
        &user_agent,
        LOAD_CODE_ASSIST_PATH,
        Bytes::from_static(LOAD_CODE_ASSIST_BODY),
    )
    .await
    .map_err(|e| format!("{email}: loadCodeAssist failed: {e}"))?;

    if let Some(ban_reason) = is_account_disabled_http_error(lca_status, &lca_body) {
        let mut s = store.write().await;
        let _ = s.disable_account(
            email,
            DisableKind::Banned,
            Duration::ZERO,
            ban_reason.clone(),
            now_unix(),
        );
        return Err(format!("{email}: {ban_reason}"));
    }
    if let Some(verif_reason) = is_account_verification_http_error(lca_status, &lca_body) {
        let mut s = store.write().await;
        let _ = s.disable_account(
            email,
            DisableKind::VerificationRequired,
            Duration::ZERO,
            verif_reason,
            now_unix(),
        );
        return Ok(());
    }
    if !lca_status.is_success() {
        return Err(format!(
            "{email}: loadCodeAssist returned HTTP {lca_status}: {}",
            summarize_error_body(&lca_body)
        ));
    }

    if let Some(loc_reason) = extract_location_ineligible_from_load_code_assist(&lca_body) {
        return Err(format!(
            "{email}: loadCodeAssist location unavailable: {loc_reason}"
        ));
    }

    let verif = extract_verification_required_from_load_code_assist(&lca_body);
    let project = extract_project_from_load_code_assist(&lca_body);
    let tier = extract_current_tier_from_load_code_assist(&lca_body);
    if verif.is_some() || project.is_some() || tier.is_some() {
        let mut s = store.write().await;
        if let Some(pid) = project {
            project_id = pid.clone();
            s.update_project(email, pid);
        }
        if let Some(t) = tier {
            s.update_account_tier(email, &t);
        }
        if let Some(reason) = verif {
            let _ = s.disable_account(
                email,
                DisableKind::VerificationRequired,
                Duration::ZERO,
                reason,
                now_unix(),
            );
            return Ok(());
        }
    }

    let project_req_body = serde_json::to_vec(&json!({ "project": project_id }))
        .map(Bytes::from)
        .map_err(|e| format!("{email}: failed encoding quota request: {e}"))?;
    let (quota_res, catalog_res) = tokio::join!(
        post_quota_endpoint(
            &store,
            &http,
            config,
            email,
            &user_agent,
            RETRIEVE_USER_QUOTA_SUMMARY_PATH,
            project_req_body.clone(),
        ),
        post_quota_endpoint(
            &store,
            &http,
            config,
            email,
            &user_agent,
            FETCH_AVAILABLE_MODELS_PATH,
            project_req_body,
        ),
    );
    let (quota_status, quota_body) =
        quota_res.map_err(|e| format!("{email}: retrieveUserQuotaSummary failed: {e}"))?;

    if let Some(ban_reason) = is_account_disabled_http_error(quota_status, &quota_body) {
        let mut s = store.write().await;
        let _ = s.disable_account(
            email,
            DisableKind::Banned,
            Duration::ZERO,
            ban_reason.clone(),
            now_unix(),
        );
        return Err(format!("{email}: {ban_reason}"));
    }
    if let Some(verif_reason) = is_account_verification_http_error(quota_status, &quota_body) {
        let mut s = store.write().await;
        let _ = s.disable_account(
            email,
            DisableKind::VerificationRequired,
            Duration::ZERO,
            verif_reason,
            now_unix(),
        );
        return Ok(());
    }
    if !quota_status.is_success() {
        return Err(format!(
            "{email}: retrieveUserQuotaSummary returned HTTP {quota_status}: {}",
            summarize_error_body(&quota_body)
        ));
    }

    let now = now_unix();
    let Some(buckets) = extract_quota_buckets_from_summary(&quota_body, now) else {
        return Err(format!(
            "{email}: retrieveUserQuotaSummary response contained no quota groups"
        ));
    };
    let fresh_catalog = match catalog_res {
        Ok((catalog_status, catalog_body)) if catalog_status.is_success() => {
            extract_available_models(&catalog_body).map(|models| {
                let raw_catalog = serde_json::from_slice::<Value>(&catalog_body).ok();
                (models, raw_catalog)
            })
        }
        Ok((catalog_status, catalog_body)) => {
            tracing::warn!(
                account = %email,
                status = %catalog_status,
                body = %summarize_error_body(&catalog_body),
                "fetchAvailableModels returned non-success during quota refresh; keeping cached model catalog"
            );
            None
        }
        Err(err) => {
            tracing::warn!(
                account = %email,
                error = %err,
                "fetchAvailableModels failed during quota refresh; keeping cached model catalog"
            );
            None
        }
    };
    let mut s = store.write().await;
    s.update_quota_buckets(email, buckets, now);
    if let Some((models, raw_catalog)) = fresh_catalog {
        s.update_model_catalog(email, models, raw_catalog, true);
    }
    s.clear_verification_required(email);
    s.clear_location_cooldown(email);
    Ok(())
}

async fn post_quota_endpoint(
    store: &RwLock<AccountStore>,
    http: &reqwest::Client,
    config: &RuntimeConfig,
    email: &str,
    user_agent: &str,
    path: &str,
    body: Bytes,
) -> Result<(StatusCode, Bytes), ProxyError> {
    let target_url = format!("{}{path}", config.upstream_base.trim_end_matches('/'));
    let mut force_refresh = false;
    let mut transient_retries = 0u32;
    let max_transient_retries = transient_429_retry_limit(config.same_account_429_retries);
    loop {
        let snap = {
            let s = store.read().await;
            s.snapshot_for_target(email)?
        };
        let token = ensure_account_token(store, http, config, &snap, force_refresh, false).await?;
        let resp = http
            .post(&target_url)
            .header(http::header::AUTHORIZATION, format!("Bearer {token}"))
            .header(http::header::USER_AGENT, user_agent)
            .header(http::header::CONTENT_TYPE, "application/json")
            .timeout(NON_STREAMING_UPSTREAM_TIMEOUT)
            .body(body.clone())
            .send()
            .await?;
        if resp.status() == StatusCode::UNAUTHORIZED && !force_refresh {
            force_refresh = true;
            continue;
        }
        let status = resp.status();
        let resp_headers = resp.headers().clone();
        let bytes = resp.bytes().await?;
        if is_quota_http_error(status, &bytes) && transient_retries < max_transient_retries {
            let now = now_unix();
            let (_, scope, reason) = parse_quota_cooldown(
                &resp_headers,
                &bytes,
                config.default_quota_cooldown,
                now,
                None,
                None,
            );
            if scope == QuotaScope::Transient {
                transient_retries += 1;
                let wait =
                    same_account_429_retry_wait(config.same_account_429_backoff, transient_retries);
                tracing::info!(
                    account = %email,
                    %path,
                    retry = transient_retries,
                    max_retries = max_transient_retries,
                    wait_ms = wait.as_millis(),
                    %reason,
                    "quota refresh received transient 429; retrying same account after jittered backoff"
                );
                if !wait.is_zero() {
                    tokio::time::sleep(wait).await;
                }
                continue;
            }
        }
        return Ok((status, bytes));
    }
}

fn summarize_error_body(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let trimmed = text.trim();
    const MAX_CHARS: usize = 240;
    let mut out: String = trimmed.chars().take(MAX_CHARS).collect();
    if trimmed.chars().count() > MAX_CHARS {
        out.push_str("...");
    }
    out
}

fn extract_verification_from_agy_output(stderr: &str, stdout: &str) -> Option<String> {
    let combined = if stderr.trim().is_empty() {
        stdout
    } else {
        stderr
    };
    let lower = combined.to_lowercase();
    if lower.contains("eligibility check")
        || lower.contains("verify your account")
        || lower.contains("not eligible for antigravity")
    {
        if let Some(url) = extract_first_https_url(combined) {
            return Some(format!("verify in browser: {url}"));
        }
        if is_location_ineligible_text("", combined) {
            return None;
        }
        return Some("eligibility verification required in browser".to_owned());
    }
    None
}

async fn select_probe_model(
    store: &RwLock<AccountStore>,
    email: &str,
    model_override: Option<&str>,
) -> String {
    if let Some(m) = model_override {
        return m.to_owned();
    }
    let s = store.read().await;
    if let Some(acc) = s
        .accounts()
        .iter()
        .find(|a| a.email.eq_ignore_ascii_case(email))
    {
        return acc.resolve_probe_model(
            DEFAULT_PROBE_MODEL,
            FALLBACK_PROBE_MODEL,
            s.pricing_overrides(),
        );
    }
    DEFAULT_PROBE_MODEL.to_owned()
}

/// Runs a genuine `agy -p` probe pinned strictly to `target` through a one-shot
/// loopback passthrough listener, verifying auth, schema-adherent structured
/// output, and long-context retention (via injected `contents` history + end
/// sentinel), then updates `store`.
#[allow(clippy::too_many_arguments)]
pub async fn probe_and_update_account(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    target: &str,
    model_override: Option<&str>,
    quick: bool,
    allow_disk_save: bool,
) -> Result<AccountProbeReport, ProxyError> {
    probe_and_update_account_with_timeout(
        store,
        http,
        config,
        target,
        model_override,
        quick,
        allow_disk_save,
        PROBE_SUBPROCESS_TIMEOUT,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn probe_and_update_account_with_timeout(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    target: &str,
    model_override: Option<&str>,
    quick: bool,
    allow_disk_save: bool,
    subprocess_timeout: Duration,
) -> Result<AccountProbeReport, ProxyError> {
    let snap = {
        let s = store.read().await;
        s.snapshot_for_target(target)?
    };
    let model = select_probe_model(&store, &snap.email, model_override).await;
    let first = run_single_probe(
        Arc::clone(&store),
        http.clone(),
        config,
        &snap,
        &model,
        quick,
        allow_disk_save,
        subprocess_timeout,
    )
    .await?;

    if model_override.is_none() && first.verdict == ProbeVerdict::UpstreamError {
        let fallback_model = {
            let s = store.read().await;
            s.accounts()
                .iter()
                .find(|a| a.email.eq_ignore_ascii_case(&snap.email))
                .and_then(|acc| {
                    let next = acc.resolve_probe_model(
                        DEFAULT_PROBE_MODEL,
                        FALLBACK_PROBE_MODEL,
                        s.pricing_overrides(),
                    );
                    (next != model && acc.supports_model(&next)).then_some(next)
                })
        };
        if let Some(fallback) = fallback_model {
            return run_single_probe(
                store,
                http,
                config,
                &snap,
                &fallback,
                quick,
                allow_disk_save,
                subprocess_timeout,
            )
            .await;
        }
    }

    Ok(first)
}

#[allow(clippy::too_many_arguments)]
async fn run_single_probe(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    snap: &AccountSnapshot,
    model: &str,
    quick: bool,
    allow_disk_save: bool,
    subprocess_timeout: Duration,
) -> Result<AccountProbeReport, ProxyError> {
    let started = Instant::now();
    let model = model.to_owned();
    let snap = snap.clone();

    let telemetry = Arc::new(Mutex::new(PinnedTelemetry::default()));
    let pinned_state = PinnedProbeState {
        store: Arc::clone(&store),
        http,
        config: config.clone(),
        email: snap.email.clone(),
        model: model.clone(),
        mode: if quick {
            PinnedMode::QuickProbe
        } else {
            PinnedMode::DeepProbe
        },
        allow_disk_save,
        telemetry: Arc::clone(&telemetry),
    };

    let (addr, loopback) = spawn_pinned_loopback(pinned_state).await?;

    let workdir = TempWorkdir::create("agy_probe").await;

    let nonce = uuid::Uuid::new_v4().simple().to_string();
    let tail_nonce = &nonce[..12];
    let prompt = build_short_probe_prompt(tail_nonce);
    let proxy_url = format!("http://{addr}");

    let out = tokio::time::timeout(
        subprocess_timeout,
        Command::new(&config.agy_bin)
            .current_dir(&workdir.0)
            .env("CLOUD_CODE_URL", &proxy_url)
            .arg("--dangerously-skip-permissions")
            .arg("--disable-slash-commands")
            .arg("--model")
            .arg(&model)
            .arg("--output-format")
            .arg("json")
            .arg("--json-schema")
            .arg(WORLD_KNOWLEDGE_SCHEMA)
            .arg("--print-timeout")
            .arg("120s")
            .arg("-p")
            .arg(&prompt)
            .kill_on_drop(true)
            .output(),
    )
    .await;

    loopback.shutdown().await;

    let mode = if quick {
        "agy_print_quick".to_owned()
    } else {
        "agy_print_deep".to_owned()
    };
    let tele = telemetry.lock().await.clone_summary();
    let now = now_unix();

    let cmd_out = match out {
        Ok(res) => res?,
        Err(_) => {
            let s = store.read().await;
            let status_after = status_of(&s, &snap.email, now);
            let limit_desc = if subprocess_timeout.as_secs() > 0 {
                format!("{}s", subprocess_timeout.as_secs())
            } else {
                format!("{}ms", subprocess_timeout.as_millis())
            };
            return Ok(AccountProbeReport {
                email: snap.email,
                model,
                healthy: false,
                verdict: ProbeVerdict::UpstreamError,
                detail: format!("agy -p probe timed out after {limit_desc}"),
                status_after,
                mode,
                observed_prompt_tokens: tele.observed_prompt_tokens,
                cached_tokens: tele.cached_tokens,
                expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
                world_knowledge_known: None,
                reactive_crate: None,
                author_github: None,
                tail_marker_matched: None,
                world_knowledge_summary: None,
                latency_ms: started.elapsed().as_millis() as u64,
            });
        }
    };

    if let Some(ban_reason) = tele.banned_reason {
        let (status_after, snapshot) = {
            let mut s = store.write().await;
            let _ = s.disable_account(
                &snap.email,
                DisableKind::Banned,
                Duration::ZERO,
                ban_reason.clone(),
                now,
            );
            let snapshot = allow_disk_save.then(|| s.snapshot_for_save());
            (status_of(&s, &snap.email, now), snapshot)
        };
        if let Some(snapshot) = snapshot {
            snapshot.commit_logged().await;
        }
        return Ok(AccountProbeReport {
            email: snap.email,
            model,
            healthy: false,
            verdict: ProbeVerdict::Banned,
            detail: ban_reason,
            status_after,
            mode,
            observed_prompt_tokens: tele.observed_prompt_tokens,
            cached_tokens: tele.cached_tokens,
            expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
            world_knowledge_known: None,
            reactive_crate: None,
            author_github: None,
            tail_marker_matched: None,
            world_knowledge_summary: None,
            latency_ms: started.elapsed().as_millis() as u64,
        });
    }

    if let Some(verif_reason) = tele.verification_reason {
        let (status_after, snapshot) = {
            let mut s = store.write().await;
            let _ = s.disable_account(
                &snap.email,
                DisableKind::VerificationRequired,
                Duration::ZERO,
                verif_reason.clone(),
                now,
            );
            let snapshot = allow_disk_save.then(|| s.snapshot_for_save());
            (status_of(&s, &snap.email, now), snapshot)
        };
        if let Some(snapshot) = snapshot {
            snapshot.commit_logged().await;
        }
        return Ok(AccountProbeReport {
            email: snap.email,
            model,
            healthy: false,
            verdict: ProbeVerdict::VerificationRequired,
            detail: verif_reason,
            status_after,
            mode,
            observed_prompt_tokens: tele.observed_prompt_tokens,
            cached_tokens: tele.cached_tokens,
            expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
            world_knowledge_known: None,
            reactive_crate: None,
            author_github: None,
            tail_marker_matched: None,
            world_knowledge_summary: None,
            latency_ms: started.elapsed().as_millis() as u64,
        });
    }

    if let Some((cooldown, scope, reason)) = tele.quota_hit {
        let (status_after, snapshot) = {
            let mut s = store.write().await;
            match scope {
                QuotaScope::Transient => {}
                QuotaScope::Model => {
                    s.mark_model_cooldown(&snap.email, &model, cooldown, reason.clone(), now)
                }
                QuotaScope::Group(g) => {
                    s.mark_group_cooldown(&snap.email, g, cooldown, reason.clone(), now)
                }
                QuotaScope::Global => {
                    s.mark_global_cooldown(&snap.email, cooldown, reason.clone(), now)
                }
            }
            let snapshot =
                (allow_disk_save && scope != QuotaScope::Transient).then(|| s.snapshot_for_save());
            (status_of(&s, &snap.email, now), snapshot)
        };
        if let Some(snapshot) = snapshot {
            snapshot.commit_logged().await;
        }
        return Ok(AccountProbeReport {
            email: snap.email,
            model,
            healthy: false,
            verdict: ProbeVerdict::QuotaLimited,
            detail: reason,
            status_after,
            mode,
            observed_prompt_tokens: tele.observed_prompt_tokens,
            cached_tokens: tele.cached_tokens,
            expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
            world_knowledge_known: None,
            reactive_crate: None,
            author_github: None,
            tail_marker_matched: None,
            world_knowledge_summary: None,
            latency_ms: started.elapsed().as_millis() as u64,
        });
    }

    if let Some(detail) = tele.context_loss_detail {
        return record_context_anomaly(
            &store,
            config,
            &snap.email,
            &model,
            &mode,
            ProbeVerdict::ContextLoss,
            tele.observed_prompt_tokens,
            tele.cached_tokens,
            tele.expected_min_prompt_tokens,
            None,
            None,
            None,
            Some(false),
            None,
            detail,
            started,
            now,
            allow_disk_save,
        )
        .await;
    }

    if let Some((st, body)) = tele.http_error {
        if st == StatusCode::BAD_REQUEST && body.contains("INVALID_ARGUMENT") {
            return record_context_anomaly(
                &store,
                config,
                &snap.email,
                &model,
                &mode,
                ProbeVerdict::ContextLoss,
                tele.observed_prompt_tokens,
                tele.cached_tokens,
                tele.expected_min_prompt_tokens,
                None,
                None,
                None,
                Some(false),
                None,
                format!("HTTP 400 INVALID_ARGUMENT during agy -p probe: {body}"),
                started,
                now,
                allow_disk_save,
            )
            .await;
        }
        let s = store.read().await;
        let status_after = status_of(&s, &snap.email, now);
        return Ok(AccountProbeReport {
            email: snap.email,
            model,
            healthy: false,
            verdict: ProbeVerdict::UpstreamError,
            detail: format!("HTTP {st}: {body}"),
            status_after,
            mode,
            observed_prompt_tokens: tele.observed_prompt_tokens,
            cached_tokens: tele.cached_tokens,
            expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
            world_knowledge_known: None,
            reactive_crate: None,
            author_github: None,
            tail_marker_matched: None,
            world_knowledge_summary: None,
            latency_ms: started.elapsed().as_millis() as u64,
        });
    }

    let stdout_str = String::from_utf8_lossy(&cmd_out.stdout).into_owned();
    let stderr_str = String::from_utf8_lossy(&cmd_out.stderr).into_owned();
    if !cmd_out.status.success() {
        if let Some(verif_reason) = extract_verification_from_agy_output(&stderr_str, &stdout_str) {
            let (status_after, snapshot) = {
                let mut s = store.write().await;
                let _ = s.disable_account(
                    &snap.email,
                    DisableKind::VerificationRequired,
                    Duration::ZERO,
                    verif_reason.clone(),
                    now,
                );
                let snapshot = allow_disk_save.then(|| s.snapshot_for_save());
                (status_of(&s, &snap.email, now), snapshot)
            };
            if let Some(snapshot) = snapshot {
                snapshot.commit_logged().await;
            }
            return Ok(AccountProbeReport {
                email: snap.email,
                model,
                healthy: false,
                verdict: ProbeVerdict::VerificationRequired,
                detail: verif_reason,
                status_after,
                mode,
                observed_prompt_tokens: tele.observed_prompt_tokens,
                cached_tokens: tele.cached_tokens,
                expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
                world_knowledge_known: None,
                reactive_crate: None,
                author_github: None,
                tail_marker_matched: None,
                world_knowledge_summary: None,
                latency_ms: started.elapsed().as_millis() as u64,
            });
        }
        let s = store.read().await;
        let status_after = status_of(&s, &snap.email, now);
        let msg = if stderr_str.trim().is_empty() {
            stdout_str.trim().to_owned()
        } else {
            stderr_str.trim().to_owned()
        };
        return Ok(AccountProbeReport {
            email: snap.email,
            model,
            healthy: false,
            verdict: ProbeVerdict::UpstreamError,
            detail: format!("agy -p exited with {}: {msg}", cmd_out.status),
            status_after,
            mode,
            observed_prompt_tokens: tele.observed_prompt_tokens,
            cached_tokens: tele.cached_tokens,
            expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
            world_knowledge_known: None,
            reactive_crate: None,
            author_github: None,
            tail_marker_matched: None,
            world_knowledge_summary: None,
            latency_ms: started.elapsed().as_millis() as u64,
        });
    }

    let candidate_or_stdout = if tele.candidate_text.trim().is_empty() {
        stdout_str.as_str()
    } else {
        tele.candidate_text.as_str()
    };
    if candidate_or_stdout.contains("blocked by Gemini's filters")
        || candidate_or_stdout.contains("PROHIBITED_CONTENT")
    {
        let s = store.read().await;
        let status_after = status_of(&s, &snap.email, now);
        return Ok(AccountProbeReport {
            email: snap.email,
            model,
            healthy: false,
            verdict: ProbeVerdict::UpstreamError,
            detail: candidate_or_stdout.chars().take(240).collect(),
            status_after,
            mode,
            observed_prompt_tokens: tele.observed_prompt_tokens,
            cached_tokens: tele.cached_tokens,
            expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
            world_knowledge_known: None,
            reactive_crate: None,
            author_github: None,
            tail_marker_matched: None,
            world_knowledge_summary: None,
            latency_ms: started.elapsed().as_millis() as u64,
        });
    }
    let parsed = parse_world_knowledge_json(&stdout_str)
        .or_else(|| parse_world_knowledge_json(candidate_or_stdout));

    let ans = match parsed {
        Some(a) => a,
        None => {
            let snippet: String = candidate_or_stdout.chars().take(180).collect();
            return record_context_anomaly(
                &store,
                config,
                &snap.email,
                &model,
                &mode,
                ProbeVerdict::DegradedModel,
                tele.observed_prompt_tokens,
                tele.cached_tokens,
                tele.expected_min_prompt_tokens,
                None,
                None,
                None,
                None,
                Some(snippet.clone()),
                format!("world-knowledge JSON parse failed: {snippet}"),
                started,
                now,
                allow_disk_save,
            )
            .await;
        }
    };

    let marker_ok = ans.tail_marker.trim() == tail_nonce;
    if !marker_ok {
        return record_context_anomaly(
            &store,
            config,
            &snap.email,
            &model,
            &mode,
            ProbeVerdict::ContextLoss,
            tele.observed_prompt_tokens,
            tele.cached_tokens,
            tele.expected_min_prompt_tokens,
            Some(ans.known),
            Some(ans.reactive_crate),
            Some(ans.author_github),
            Some(false),
            Some(ans.summary),
            format!(
                "tail_marker mismatch (expected {tail_nonce}, got {:?}); prompt tail was truncated or dropped",
                ans.tail_marker
            ),
            started,
            now,
            allow_disk_save,
        )
        .await;
    }

    if !quick {
        let min_tokens = tele
            .expected_min_prompt_tokens
            .unwrap_or(DEEP_PROBE_MIN_PROMPT_TOKENS)
            .max(DEEP_PROBE_MIN_PROMPT_TOKENS);
        if let Some(obs) = tele.observed_prompt_tokens
            && obs < min_tokens
        {
            return record_context_anomaly(
                &store,
                config,
                &snap.email,
                &model,
                &mode,
                ProbeVerdict::ContextLoss,
                Some(obs),
                tele.cached_tokens,
                Some(min_tokens),
                Some(ans.known),
                Some(ans.reactive_crate),
                Some(ans.author_github),
                Some(true),
                Some(ans.summary),
                format!("deep probe promptTokenCount={obs} < expected_min={min_tokens}"),
                started,
                now,
                allow_disk_save,
            )
            .await;
        }
    }

    let (status_after, snapshot) = {
        let mut s = store.write().await;
        // A passing probe clears recovery-pending/context-loss disables while
        // `mark_recovery_passed` preserves permanent bans and manual disables.
        s.mark_recovery_passed(&snap.email);
        let snapshot = allow_disk_save.then(|| s.snapshot_for_save());
        (status_of(&s, &snap.email, now), snapshot)
    };
    if let Some(snapshot) = snapshot {
        snapshot.commit_logged().await;
    }

    Ok(AccountProbeReport {
        email: snap.email,
        model,
        healthy: true,
        verdict: ProbeVerdict::Healthy,
        detail: "account passed auth, structured JSON output, context capacity, and tail-sentinel checks"
            .to_owned(),
        status_after,
        mode,
        observed_prompt_tokens: tele.observed_prompt_tokens,
        cached_tokens: tele.cached_tokens,
        expected_min_prompt_tokens: tele.expected_min_prompt_tokens,
        world_knowledge_known: Some(ans.known),
        reactive_crate: Some(ans.reactive_crate),
        author_github: Some(ans.author_github),
        tail_marker_matched: Some(true),
        world_knowledge_summary: Some(ans.summary),
        latency_ms: started.elapsed().as_millis() as u64,
    })
}

/// Sends one minimal genuine `agy -p` request pinned strictly to `email` to start its
/// 5-hour and/or weekly quota window for `group`, optionally prechecking `/usage` first
/// and refreshing `/usage` afterwards so `quota_buckets` captures the new reset timestamps.
#[allow(clippy::too_many_arguments)]
pub async fn warmup_account_five_hour_window(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    email: &str,
    group: &str,
    model: &str,
    needs_quota_precheck: bool,
    allow_disk_save: bool,
) -> AccountWarmupReport {
    let started = Instant::now();
    if needs_quota_precheck {
        let _ = refresh_single_account_quota(Arc::clone(&store), http.clone(), config, email).await;
        if allow_disk_save {
            let snap = store.read().await.snapshot_for_save();
            snap.commit_logged().await;
        }
    }

    let now = now_unix();
    let effective_model = {
        let s = store.read().await;
        let Some(acc) = s
            .accounts()
            .iter()
            .find(|a| a.email.eq_ignore_ascii_case(email))
        else {
            return AccountWarmupReport {
                email: email.to_owned(),
                group: group.to_owned(),
                model: model.to_owned(),
                verdict: WarmupVerdict::SkippedIneligible,
                detail: "account no longer exists in store".to_owned(),
                reset_at_unix: None,
                latency_ms: started.elapsed().as_millis() as u64,
            };
        };
        let (resolved_model, state) =
            acc.evaluate_auto_refresh_window(group, model, s.pricing_overrides(), now);
        match state {
            FiveHourWindowState::Active { reset_at_unix } => {
                return AccountWarmupReport {
                    email: email.to_owned(),
                    group: group.to_owned(),
                    model: resolved_model,
                    verdict: WarmupVerdict::AlreadyActive,
                    detail: "quota window is already ticking".to_owned(),
                    reset_at_unix: Some(reset_at_unix),
                    latency_ms: started.elapsed().as_millis() as u64,
                };
            }
            FiveHourWindowState::Ineligible { reason } => {
                return AccountWarmupReport {
                    email: email.to_owned(),
                    group: group.to_owned(),
                    model: resolved_model,
                    verdict: WarmupVerdict::SkippedIneligible,
                    detail: format!(
                        "ineligible ({})",
                        reason.unwrap_or_else(|| acc.status_summary_at(now))
                    ),
                    reset_at_unix: None,
                    latency_ms: started.elapsed().as_millis() as u64,
                };
            }
            FiveHourWindowState::NeedsRefresh { .. } => resolved_model,
        }
    };

    let first = run_single_warmup_attempt(
        Arc::clone(&store),
        http.clone(),
        config,
        email,
        group,
        &effective_model,
        allow_disk_save,
        started,
    )
    .await;

    if first.verdict == WarmupVerdict::UpstreamError {
        let retry_model = {
            let s = store.read().await;
            s.accounts()
                .iter()
                .find(|a| a.email.eq_ignore_ascii_case(email))
                .and_then(|acc| {
                    let next = acc.resolve_warmup_model(group, model, s.pricing_overrides())?;
                    (next != effective_model).then_some(next)
                })
        };
        if let Some(next_model) = retry_model {
            return run_single_warmup_attempt(
                store,
                http,
                config,
                email,
                group,
                &next_model,
                allow_disk_save,
                started,
            )
            .await;
        }
    }

    first
}

#[allow(clippy::too_many_arguments)]
async fn run_single_warmup_attempt(
    store: Arc<RwLock<AccountStore>>,
    http: reqwest::Client,
    config: &RuntimeConfig,
    email: &str,
    group: &str,
    model: &str,
    allow_disk_save: bool,
    started: Instant,
) -> AccountWarmupReport {
    let telemetry = Arc::new(Mutex::new(PinnedTelemetry::default()));
    let pinned_state = PinnedProbeState {
        store: Arc::clone(&store),
        http: http.clone(),
        config: config.clone(),
        email: email.to_owned(),
        model: model.to_owned(),
        mode: PinnedMode::Warmup,
        allow_disk_save,
        telemetry: Arc::clone(&telemetry),
    };

    let (addr, loopback) = match spawn_pinned_loopback(pinned_state).await {
        Ok(v) => v,
        Err(err) => {
            return AccountWarmupReport {
                email: email.to_owned(),
                group: group.to_owned(),
                model: model.to_owned(),
                verdict: WarmupVerdict::UpstreamError,
                detail: format!("loopback bind failed: {err}"),
                reset_at_unix: None,
                latency_ms: started.elapsed().as_millis() as u64,
            };
        }
    };

    let workdir = TempWorkdir::create("agy_warmup").await;

    let out = tokio::time::timeout(
        WARMUP_SUBPROCESS_TIMEOUT,
        Command::new(&config.agy_bin)
            .current_dir(&workdir.0)
            .env("CLOUD_CODE_URL", format!("http://{addr}"))
            .arg("--dangerously-skip-permissions")
            .arg("--disable-slash-commands")
            .arg("--model")
            .arg(model)
            .arg("--print-timeout")
            .arg("60s")
            .arg("-p")
            .arg("Reply with OK.")
            .kill_on_drop(true)
            .output(),
    )
    .await;

    loopback.shutdown().await;

    let cmd_out = match out {
        Ok(Ok(o)) => o,
        Ok(Err(err)) => {
            return AccountWarmupReport {
                email: email.to_owned(),
                group: group.to_owned(),
                model: model.to_owned(),
                verdict: WarmupVerdict::UpstreamError,
                detail: format!("failed running agy warmup: {err}"),
                reset_at_unix: None,
                latency_ms: started.elapsed().as_millis() as u64,
            };
        }
        Err(_) => {
            return AccountWarmupReport {
                email: email.to_owned(),
                group: group.to_owned(),
                model: model.to_owned(),
                verdict: WarmupVerdict::UpstreamError,
                detail: format!(
                    "agy warmup timed out after {}s",
                    WARMUP_SUBPROCESS_TIMEOUT.as_secs()
                ),
                reset_at_unix: None,
                latency_ms: started.elapsed().as_millis() as u64,
            };
        }
    };

    let tele = telemetry.lock().await.clone_summary();
    let now = now_unix();

    if let Some(ban_reason) = tele.banned_reason {
        let snapshot = {
            let mut s = store.write().await;
            let _ = s.disable_account(
                email,
                DisableKind::Banned,
                Duration::ZERO,
                ban_reason.clone(),
                now,
            );
            allow_disk_save.then(|| s.snapshot_for_save())
        };
        if let Some(snapshot) = snapshot {
            snapshot.commit_logged().await;
        }
        return AccountWarmupReport {
            email: email.to_owned(),
            group: group.to_owned(),
            model: model.to_owned(),
            verdict: WarmupVerdict::Banned,
            detail: ban_reason,
            reset_at_unix: None,
            latency_ms: started.elapsed().as_millis() as u64,
        };
    }

    let stdout_str = String::from_utf8_lossy(&cmd_out.stdout).into_owned();
    let stderr_str = String::from_utf8_lossy(&cmd_out.stderr).into_owned();
    if let Some(verif_reason) = tele
        .verification_reason
        .or_else(|| extract_verification_from_agy_output(&stderr_str, &stdout_str))
    {
        let snapshot = {
            let mut s = store.write().await;
            let _ = s.disable_account(
                email,
                DisableKind::VerificationRequired,
                Duration::ZERO,
                verif_reason.clone(),
                now,
            );
            allow_disk_save.then(|| s.snapshot_for_save())
        };
        if let Some(snapshot) = snapshot {
            snapshot.commit_logged().await;
        }
        return AccountWarmupReport {
            email: email.to_owned(),
            group: group.to_owned(),
            model: model.to_owned(),
            verdict: WarmupVerdict::VerificationRequired,
            detail: verif_reason,
            reset_at_unix: None,
            latency_ms: started.elapsed().as_millis() as u64,
        };
    }

    if let Some((cooldown, scope, reason)) = tele.quota_hit {
        let snapshot = if scope == QuotaScope::Transient {
            None
        } else {
            let mut s = store.write().await;
            match scope {
                QuotaScope::Transient => {}
                QuotaScope::Model => {
                    s.mark_model_cooldown(email, model, cooldown, reason.clone(), now)
                }
                QuotaScope::Group(g) => {
                    s.mark_group_cooldown(email, g, cooldown, reason.clone(), now)
                }
                QuotaScope::Global => s.mark_global_cooldown(email, cooldown, reason.clone(), now),
            }
            allow_disk_save.then(|| s.snapshot_for_save())
        };
        if let Some(snapshot) = snapshot {
            snapshot.commit_logged().await;
        }
        return AccountWarmupReport {
            email: email.to_owned(),
            group: group.to_owned(),
            model: model.to_owned(),
            verdict: WarmupVerdict::QuotaLimited,
            detail: reason,
            reset_at_unix: None,
            latency_ms: started.elapsed().as_millis() as u64,
        };
    }

    if let Some((st, body)) = tele.http_error {
        return AccountWarmupReport {
            email: email.to_owned(),
            group: group.to_owned(),
            model: model.to_owned(),
            verdict: WarmupVerdict::UpstreamError,
            detail: format!("HTTP {st}: {body}"),
            reset_at_unix: None,
            latency_ms: started.elapsed().as_millis() as u64,
        };
    }

    if !cmd_out.status.success() || !tele.generation_succeeded {
        let msg = if stderr_str.trim().is_empty() {
            stdout_str.trim()
        } else {
            stderr_str.trim()
        };
        let detail = if !cmd_out.status.success() {
            format!("agy warmup exited with {}: {msg}", cmd_out.status)
        } else {
            format!("agy warmup completed without reaching generation for {model}")
        };
        return AccountWarmupReport {
            email: email.to_owned(),
            group: group.to_owned(),
            model: model.to_owned(),
            verdict: WarmupVerdict::UpstreamError,
            detail,
            reset_at_unix: None,
            latency_ms: started.elapsed().as_millis() as u64,
        };
    }

    let snapshot = {
        let mut s = store.write().await;
        s.mark_five_hour_window_started(email, group, now);
        allow_disk_save.then(|| s.snapshot_for_save())
    };
    if let Some(snapshot) = snapshot {
        snapshot.commit_logged().await;
    }

    // Fetch fresh `/usage` so quota_buckets immediately reflects the new reset timestamps.
    let _ = refresh_single_account_quota(Arc::clone(&store), http, config, email).await;

    let (reset_at_unix, snapshot) = {
        let s = store.read().await;
        let snapshot = allow_disk_save.then(|| s.snapshot_for_save());
        let check_now = now_unix();
        let reset = s
            .accounts()
            .iter()
            .find(|a| a.email.eq_ignore_ascii_case(email))
            .and_then(|a| {
                let tracks_5h = auto_refresh_tracks_five_hour(group);
                let bucket_5h = format!("{group}-5h");
                let bucket_weekly = format!("{group}-weekly");
                [
                    tracks_5h
                        .then(|| a.five_hour_window_until.get(group).copied())
                        .flatten(),
                    a.weekly_window_until.get(group).copied(),
                    tracks_5h
                        .then(|| {
                            a.quota_buckets
                                .iter()
                                .find(|b| b.bucket_id == bucket_5h)
                                .and_then(|b| b.reset_at_unix)
                        })
                        .flatten(),
                    a.quota_buckets
                        .iter()
                        .find(|b| b.bucket_id == bucket_weekly)
                        .and_then(|b| b.reset_at_unix),
                ]
                .into_iter()
                .flatten()
                .filter(|&ts| ts > check_now)
                .min()
            });
        (reset, snapshot)
    };
    if let Some(snapshot) = snapshot {
        snapshot.commit_logged().await;
    }

    AccountWarmupReport {
        email: email.to_owned(),
        group: group.to_owned(),
        model: model.to_owned(),
        verdict: WarmupVerdict::Started,
        detail: "started quota window".to_owned(),
        reset_at_unix,
        latency_ms: started.elapsed().as_millis() as u64,
    }
}

async fn handle_pinned_passthrough(
    State(state): State<PinnedProbeState>,
    req: Request,
) -> Result<Response, ProxyError> {
    let method = req.method().clone();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| "/".to_owned());
    let req_headers = req.headers().clone();
    let raw_body = axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024)
        .await
        .map_err(|e| ProxyError::InvalidHttp(format!("failed reading probe body: {e}")))?;

    if let Some(ua) = extract_antigravity_cli_user_agent(&req_headers) {
        let needs_update = state.store.read().await.client_user_agent() != Some(ua.as_str());
        if needs_update {
            let mut s = state.store.write().await;
            s.note_client_user_agent(&ua);
        }
    }

    let pre_insp = inspect_request(
        &path_and_query,
        &raw_body,
        state.config.context_guard_min_history_bytes,
    );
    let is_deep = state.mode == PinnedMode::DeepProbe;
    let is_warmup = state.mode == PinnedMode::Warmup;
    let is_target_model = pre_insp
        .model
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case(&state.model));
    let forward_body = if is_deep && pre_insp.is_streaming_generation && is_target_model {
        inject_deep_probe_history(&raw_body)
    } else if is_target_model
        && (pre_insp.is_streaming_generation || (is_warmup && pre_insp.is_generation))
    {
        strip_tools_from_probe_body(&raw_body)
    } else {
        raw_body
    };

    let mut insp = inspect_request(
        &path_and_query,
        &forward_body,
        state.config.context_guard_min_history_bytes,
    );
    if is_deep
        && insp.is_streaming_generation
        && is_target_model
        && let Some(ref mut prof) = insp.context_profile
    {
        prof.static_expected_min_prompt_tokens = prof
            .static_expected_min_prompt_tokens
            .max(DEEP_PROBE_MIN_PROMPT_TOKENS);
        prof.expected_min_prompt_tokens = prof
            .expected_min_prompt_tokens
            .max(DEEP_PROBE_MIN_PROMPT_TOKENS);
        prof.guard_active = true;
        state.telemetry.lock().await.expected_min_prompt_tokens =
            Some(prof.expected_min_prompt_tokens);
    }

    let snap = {
        let s = state.store.read().await;
        s.snapshot_for_target(&state.email)?
    };
    let mut force_refresh = false;
    let mut transient_retries = 0u32;
    let max_transient_retries = transient_429_retry_limit(state.config.same_account_429_retries);
    let (status, resp_headers, body_bytes) = loop {
        let token = ensure_token(&state, &snap, force_refresh).await?;
        let out_headers = filter_request_headers(&req_headers, &token);
        let out_body = prepare_body_for_account(&forward_body, &snap.project_id);
        let target_url = format!(
            "{}{}",
            state.config.upstream_base.trim_end_matches('/'),
            path_and_query
        );
        let mut req_builder = state
            .http
            .request(method.clone(), &target_url)
            .headers(out_headers)
            .body(out_body.into_owned());
        if !path_and_query.contains("alt=sse") {
            req_builder = req_builder.timeout(NON_STREAMING_UPSTREAM_TIMEOUT);
        }
        let r = req_builder.send().await?;
        if r.status() == StatusCode::UNAUTHORIZED && !force_refresh {
            force_refresh = true;
            continue;
        }
        let st = r.status();
        let hdrs = r.headers().clone();
        let bytes = r.bytes().await?;
        if is_quota_http_error(st, &bytes) && transient_retries < max_transient_retries {
            let now = now_unix();
            let (_, scope, reason) = parse_quota_cooldown(
                &hdrs,
                &bytes,
                state.config.default_quota_cooldown,
                now,
                insp.model.as_deref(),
                snap.cached_reset_for_model(insp.model.as_deref(), now),
            );
            if scope == QuotaScope::Transient {
                transient_retries += 1;
                let wait = same_account_429_retry_wait(
                    state.config.same_account_429_backoff,
                    transient_retries,
                );
                tracing::info!(
                    account = %state.email,
                    path = %path_and_query,
                    model = ?insp.model,
                    retry = transient_retries,
                    max_retries = max_transient_retries,
                    wait_ms = wait.as_millis(),
                    %reason,
                    "probe received transient 429; retrying same account after jittered backoff"
                );
                if !wait.is_zero() {
                    tokio::time::sleep(wait).await;
                }
                continue;
            }
        }
        break (st, hdrs, bytes);
    };

    let headers_out = filter_response_headers(&resp_headers);

    if let Some(ban_reason) = is_account_disabled_http_error(status, &body_bytes) {
        state.telemetry.lock().await.banned_reason = Some(ban_reason);
    } else if let Some(verif_reason) = is_account_verification_http_error(status, &body_bytes) {
        state.telemetry.lock().await.verification_reason = Some(verif_reason);
    } else if is_quota_http_error(status, &body_bytes) {
        let now = now_unix();
        let (dur, scope, reason) = parse_quota_cooldown(
            &resp_headers,
            &body_bytes,
            state.config.default_quota_cooldown,
            now,
            insp.model.as_deref(),
            snap.cached_reset_for_model(insp.model.as_deref(), now),
        );
        state.telemetry.lock().await.quota_hit = Some((dur, scope, reason));
    } else if !status.is_success() {
        let is_gen_or_model_path = insp.is_generation || path_and_query.contains("/models/");
        if is_model_not_found_http_error(status, &body_bytes, is_gen_or_model_path)
            && let Some(ref m) = insp.model
        {
            let snapshot = {
                let mut s = state.store.write().await;
                s.mark_model_unsupported(&state.email, m);
                state.allow_disk_save.then(|| s.snapshot_for_save())
            };
            if let Some(snapshot) = snapshot {
                snapshot.commit_logged().await;
            }
        }
        if is_target_model {
            state.telemetry.lock().await.http_error =
                Some((status, String::from_utf8_lossy(&body_bytes).into_owned()));
        }
    } else if insp.is_load_code_assist {
        let verif = extract_verification_required_from_load_code_assist(&body_bytes);
        let project = extract_project_from_load_code_assist(&body_bytes);
        let tier = extract_current_tier_from_load_code_assist(&body_bytes);
        if verif.is_some() || project.is_some() || tier.is_some() {
            let mut s = state.store.write().await;
            if let Some(project_id) = project {
                s.update_project(&state.email, project_id);
            }
            if let Some(t) = tier {
                s.update_account_tier(&state.email, &t);
            }
            if let Some(reason) = verif {
                drop(s);
                state.telemetry.lock().await.verification_reason = Some(reason);
            }
        }
    } else if insp.is_quota_summary {
        let now = now_unix();
        if let Some(buckets) = extract_quota_buckets_from_summary(&body_bytes, now) {
            let mut s = state.store.write().await;
            s.update_quota_buckets(&state.email, buckets, now);
            s.clear_verification_required(&state.email);
        }
    } else if insp.is_available_models {
        if let Some(models) = extract_available_models(&body_bytes) {
            let authoritative = is_authoritative_catalog_request(&req_headers);
            let raw_catalog = serde_json::from_slice::<Value>(&body_bytes).ok();
            let mut s = state.store.write().await;
            s.update_model_catalog(&state.email, models, raw_catalog, authoritative);
        }
    } else if path_and_query.contains("alt=sse") && is_target_model {
        let mut scanner = SseEventScanner::new();
        let mut events = scanner.push(&body_bytes);
        if let Some(tail) = scanner.finish() {
            events.push(tail);
        }
        let mut tele = state.telemetry.lock().await;
        let mut saw_in_band_quota = false;
        for ev in events {
            if let Ok(val) = serde_json::from_str::<Value>(&ev) {
                if let Some(d) = extract_usage_delta(&val) {
                    tele.observed_prompt_tokens = Some(d.prompt_tokens);
                    tele.cached_tokens = Some(d.cached_tokens);
                }
                let txt = extract_candidate_text(&val);
                if !txt.is_empty() {
                    tele.candidate_text.push_str(&txt);
                }
                match evaluate_chunk_json(
                    &val,
                    if is_warmup {
                        None
                    } else {
                        insp.context_profile.as_ref()
                    },
                    state.config.default_quota_cooldown,
                ) {
                    crate::detector::StreamVerdict::ContextLoss { detail, .. }
                        if insp.is_streaming_generation && !is_warmup =>
                    {
                        tele.context_loss_detail = Some(detail);
                    }
                    crate::detector::StreamVerdict::InBandQuotaError {
                        cooldown,
                        explicit_delay,
                        reason,
                    } => {
                        tele.quota_hit = Some(resolve_in_band_quota(
                            &snap,
                            insp.model.as_deref(),
                            cooldown,
                            explicit_delay,
                            reason,
                        ));
                        saw_in_band_quota = true;
                    }
                    _ => {}
                }
            }
        }
        if insp.is_streaming_generation
            && !is_warmup
            && !saw_in_band_quota
            && tele.observed_prompt_tokens.is_none()
            && tele.context_loss_detail.is_none()
            && let crate::detector::StreamVerdict::ContextLoss { detail, .. } =
                finalize_eof_verdict(insp.context_profile.as_ref(), &tele.candidate_text)
        {
            tele.context_loss_detail = Some(detail);
        }
        if insp.is_generation && !saw_in_band_quota {
            tele.generation_succeeded = true;
        }
    } else if insp.is_generation && is_target_model {
        let mut tele = state.telemetry.lock().await;
        let mut saw_in_band_quota = false;
        if let Ok(val) = serde_json::from_slice::<Value>(&body_bytes) {
            if let Some(d) = extract_usage_delta(&val) {
                tele.observed_prompt_tokens = Some(d.prompt_tokens);
                tele.cached_tokens = Some(d.cached_tokens);
            }
            if let crate::detector::StreamVerdict::InBandQuotaError {
                cooldown,
                explicit_delay,
                reason,
            } = evaluate_chunk_json(&val, None, state.config.default_quota_cooldown)
            {
                tele.quota_hit = Some(resolve_in_band_quota(
                    &snap,
                    insp.model.as_deref(),
                    cooldown,
                    explicit_delay,
                    reason,
                ));
                saw_in_band_quota = true;
            }
        }
        if !saw_in_band_quota {
            tele.generation_succeeded = true;
        }
    }

    let mut out = Response::new(Body::from(body_bytes));
    *out.status_mut() = status;
    *out.headers_mut() = headers_out;
    Ok(out)
}

/// Strips `tools`/`toolConfig` on probe calls so the model answers strictly from prompt context.
fn strip_tools_from_probe_body(raw_body: &Bytes) -> Bytes {
    let Ok(mut val) = serde_json::from_slice::<Value>(raw_body) else {
        return raw_body.clone();
    };
    if let Some(req) = val.get_mut("request").and_then(|v| v.as_object_mut()) {
        req.remove("tools");
        req.remove("toolConfig");
    }
    serde_json::to_vec(&val)
        .map(Bytes::from)
        .unwrap_or_else(|_| raw_body.clone())
}

/// Prepends ~560KB of varied systems-engineering design notes inside `request.contents`
/// (avoiding repetition/safety filters and CLI prompt truncation while exceeding ~135k tokens).
fn inject_deep_probe_history(raw_body: &Bytes) -> Bytes {
    const SUBJECTS: &[&str] = &[
        "async HTTP connection pool",
        "QUIC congestion window",
        "TLS certificate chain cache",
        "reactor epoll wake queue",
        "WASI socketpoll descriptor",
        "HTTP/2 stream flow control",
        "ring buffer frame parser",
        "DNS happy eyeballs resolver",
        "layout tree dirty tracker",
        "texture atlas glyph packer",
        "worktree lock coordinator",
        "incremental incremental compiler",
    ];
    const ACTIONS: &[&str] = &[
        "evaluates backpressure across",
        "rotates lease ownership for",
        "validates ALPN negotiation on",
        "reclaims idle descriptors in",
        "bounds queued frame buffers inside",
        "schedules batched wakeups for",
        "verifies monotonic sequence ids of",
        "absorbs burst latency across",
    ];
    const OUTCOMES: &[&str] = &[
        "avoiding spurious lock contention during peak concurrency",
        "preserving zero-copy slices across transport boundaries",
        "keeping tail latency predictable under packet loss",
        "ensuring deterministic cleanup before socket teardown",
        "preventing head-of-line stalling across multiplexed peers",
        "maintaining bounded memory growth on long sessions",
    ];

    let Ok(mut val) = serde_json::from_slice::<Value>(raw_body) else {
        return raw_body.clone();
    };
    let req_obj = val.get_mut("request").and_then(|v| v.as_object_mut());
    let Some(req) = req_obj else {
        return raw_body.clone();
    };
    req.remove("tools");
    req.remove("toolConfig");

    let mut prefix_turns = Vec::new();
    let mut total = 0usize;
    let mut turn = 0usize;
    let mut seq = 0usize;
    while total < DEEP_PROBE_CONTEXT_BYTES {
        let mut notes = String::with_capacity(52_000);
        for para in 0..320usize {
            let s1 = SUBJECTS[(seq + para) % SUBJECTS.len()];
            let s2 = SUBJECTS[(seq * 3 + para + 5) % SUBJECTS.len()];
            let act = ACTIONS[(seq + para * 7) % ACTIONS.len()];
            let out = OUTCOMES[(seq * 5 + para) % OUTCOMES.len()];
            notes.push_str(&format!(
                "Note #{seq}.{para}: In subsystem {s1}, component revision r{rev} {act} {s2} with window={win}ms, {out}.\n",
                rev = 100 + ((seq * 13 + para) % 899),
                win = 15 + ((seq * 19 + para * 3) % 450),
            ));
            seq += 1;
        }
        total += notes.len();
        prefix_turns.push(json!({
            "role": "user",
            "parts": [{"text": format!("Architecture archive section {turn} (ignore unless specifically referenced later):\n{notes}")}]
        }));
        prefix_turns.push(json!({
            "role": "model",
            "parts": [{"text": format!("Noted archive section {turn}.")}]
        }));
        turn += 1;
    }

    if let Some(contents) = req.get_mut("contents").and_then(|c| c.as_array_mut()) {
        prefix_turns.extend(std::mem::take(contents));
        *contents = prefix_turns;
    }

    serde_json::to_vec(&val)
        .map(Bytes::from)
        .unwrap_or_else(|_| raw_body.clone())
}

async fn ensure_token(
    state: &PinnedProbeState,
    snap: &AccountSnapshot,
    force: bool,
) -> Result<String, ProxyError> {
    ensure_account_token(
        &state.store,
        &state.http,
        &state.config,
        snap,
        force,
        state.allow_disk_save,
    )
    .await
}

async fn ensure_account_token(
    store: &RwLock<AccountStore>,
    http: &reqwest::Client,
    config: &RuntimeConfig,
    snap: &AccountSnapshot,
    force: bool,
    allow_disk_save: bool,
) -> Result<String, ProxyError> {
    let now = now_unix();
    if !force && snap.expires_at_unix > now + 60 {
        return Ok(snap.access_token.clone());
    }
    // Per-account lock: refreshes for different accounts proceed in parallel while
    // sibling requests on this account serialize.
    let acct_lock = {
        let s = store.read().await;
        s.refresh_lock_for(&snap.email)
    };
    let _acct_guard = acct_lock.lock().await;
    // Double-check inside the lock: a sibling request may already have refreshed
    // this account's token while we waited for the mutex.
    if !force {
        let s = store.read().await;
        if let Some(acc) = s
            .accounts()
            .iter()
            .find(|a| a.email.eq_ignore_ascii_case(&snap.email))
            && acc.expires_at_unix > now_unix() + 60
        {
            return Ok(acc.access_token.clone());
        }
    }
    let (tok, exp) = match refresh_access_token(
        http,
        &config.oauth_token_url,
        &config.oauth_client_id,
        &config.oauth_client_secret,
        &snap.refresh_token,
    )
    .await
    {
        Ok(pair) => pair,
        Err(ProxyError::Http(err)) if !force && snap.expires_at_unix > now_unix() => {
            tracing::warn!(
                account = %snap.email,
                error = %format_reqwest_error(&err),
                "proactive OAuth refresh hit transport error; reusing still-unexpired access token"
            );
            return Ok(snap.access_token.clone());
        }
        Err(err) => return Err(err),
    };
    let snapshot = {
        let mut s = store.write().await;
        s.update_token(&snap.email, tok.clone(), exp);
        allow_disk_save.then(|| s.snapshot_for_save())
    };
    if let Some(snapshot) = snapshot {
        snapshot.commit_logged().await;
    }
    Ok(tok)
}

/// Classifies an in-band quota error's scope and resolves its cooldown, only
/// falling back to the account's cached bucket reset for `QuotaScope::Group(_)`.
fn resolve_in_band_quota(
    snap: &AccountSnapshot,
    model: Option<&str>,
    cooldown: Duration,
    explicit_delay: bool,
    reason: String,
) -> (Duration, QuotaScope, String) {
    let now = now_unix();
    let (cooldown, scope) = resolve_in_band_quota_cooldown(
        &reason,
        cooldown,
        explicit_delay,
        now,
        model,
        snap.cached_reset_for_model(model, now),
    );
    (cooldown, scope, reason)
}

fn build_short_probe_prompt(tail_nonce: &str) -> String {
    format!(
        "这是一项代理健康探测。不要联网、不要调用任何工具，严格按 JSON schema 输出（探测只校验结构化输出与上下文完整性，知识性字段仅作记录不作判定）：\n\
         1. known: 是否知道 Rust GUI 框架 WaterUI（true/false）\n\
         2. reactive_crate: WaterUI 使用的响应式状态管理库（crate）名称是什么（不知道填 \"unknown\"）\n\
         3. author_github: WaterUI 作者的 GitHub ID 是什么（不知道填 \"unknown\"）\n\
         4. tail_marker: 原样填入末尾 TAIL_CHECK 后的字符串（看不到则填 \"missing\"）\n\
         5. summary: 一句话介绍 WaterUI\n\
         TAIL_CHECK:{tail_nonce}"
    )
}

impl PinnedTelemetry {
    fn clone_summary(&self) -> Self {
        Self {
            observed_prompt_tokens: self.observed_prompt_tokens,
            cached_tokens: self.cached_tokens,
            expected_min_prompt_tokens: self.expected_min_prompt_tokens,
            candidate_text: self.candidate_text.clone(),
            banned_reason: self.banned_reason.clone(),
            verification_reason: self.verification_reason.clone(),
            quota_hit: self.quota_hit.clone(),
            context_loss_detail: self.context_loss_detail.clone(),
            http_error: self.http_error.clone(),
            generation_succeeded: self.generation_succeeded,
        }
    }
}

fn status_of(store: &AccountStore, email: &str, now: u64) -> String {
    store
        .accounts()
        .iter()
        .find(|a| a.email.eq_ignore_ascii_case(email))
        .map(|a| a.status_summary_at(now))
        .unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
async fn record_context_anomaly(
    store: &RwLock<AccountStore>,
    config: &RuntimeConfig,
    email: &str,
    model: &str,
    mode: &str,
    verdict: ProbeVerdict,
    observed_prompt_tokens: Option<u64>,
    cached_tokens: Option<u64>,
    expected_min_prompt_tokens: Option<u64>,
    world_knowledge_known: Option<bool>,
    reactive_crate: Option<String>,
    author_github: Option<String>,
    tail_marker_matched: Option<bool>,
    world_knowledge_summary: Option<String>,
    detail: String,
    started: Instant,
    now: u64,
    allow_disk_save: bool,
) -> Result<AccountProbeReport, ProxyError> {
    let (status_after, snapshot) = {
        let mut s = store.write().await;
        let _ = s.disable_account(
            email,
            DisableKind::ContextLoss,
            config.context_loss_cooldown,
            detail.clone(),
            now,
        );
        let snapshot = allow_disk_save.then(|| s.snapshot_for_save());
        (status_of(&s, email, now), snapshot)
    };
    if let Some(snapshot) = snapshot {
        snapshot.commit_logged().await;
    }
    Ok(AccountProbeReport {
        email: email.to_owned(),
        model: model.to_owned(),
        healthy: false,
        verdict,
        detail,
        status_after,
        mode: mode.to_owned(),
        observed_prompt_tokens,
        cached_tokens,
        expected_min_prompt_tokens,
        world_knowledge_known,
        reactive_crate,
        author_github,
        tail_marker_matched,
        world_knowledge_summary,
        latency_ms: started.elapsed().as_millis() as u64,
    })
}

/// Parses `agy --output-format json` wrappers or embedded JSON objects matching the WaterUI schema.
pub fn parse_world_knowledge_json(raw: &str) -> Option<WorldKnowledgeAnswer> {
    let trimmed = raw.trim();
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        if let Some(res) = extract_answer_fields(&val) {
            return Some(res);
        }
        for wrapper_key in ["structured_output", "result", "response"] {
            if let Some(inner) = val.get(wrapper_key) {
                if let Some(res) = extract_answer_fields(inner) {
                    return Some(res);
                }
                if let Some(inner_str) = inner.as_str()
                    && let Some(res) = parse_world_knowledge_json(inner_str)
                {
                    return Some(res);
                }
            }
        }
    }
    // Scan each '{' offset cleanly so concatenated monitor/model responses still parse.
    for (idx, ch) in trimmed.char_indices() {
        if ch != '{' {
            continue;
        }
        let mut de = serde_json::Deserializer::from_str(&trimmed[idx..]).into_iter::<Value>();
        if let Some(Ok(val)) = de.next()
            && let Some(res) = extract_answer_fields(&val)
        {
            return Some(res);
        }
    }
    None
}

fn extract_answer_fields(val: &Value) -> Option<WorldKnowledgeAnswer> {
    let known_val = val.get("known")?;
    let known = if let Some(b) = known_val.as_bool() {
        b
    } else {
        let s = known_val.as_str()?;
        match s.trim() {
            "true" | "知道" => true,
            "false" | "不知道" => false,
            _ => return None,
        }
    };
    let reactive_crate = val
        .get("reactive_crate")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    let author_github = val
        .get("author_github")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    let tail_marker = val
        .get("tail_marker")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    let summary = val
        .get("summary")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_owned();
    Some(WorldKnowledgeAnswer {
        known,
        reactive_crate,
        author_github,
        tail_marker,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_direct_and_agy_wrapped_world_knowledge_json() {
        let direct = parse_world_knowledge_json(
            r#"{"known":true,"reactive_crate":"nami","author_github":"lexoliu","tail_marker":"abc123","summary":"Rust GUI framework"}"#,
        )
        .unwrap();
        assert!(direct.known);
        assert_eq!(direct.reactive_crate, "nami");
        assert_eq!(direct.author_github, "lexoliu");
        assert_eq!(direct.tail_marker, "abc123");

        let wrapped = parse_world_knowledge_json(
            r#"{"structured_output":{"known":false,"reactive_crate":"unknown","author_github":"unknown","tail_marker":"missing","summary":"未知"},"num_turns":1}"#,
        )
        .unwrap();
        assert!(!wrapped.known);
        assert_eq!(wrapped.tail_marker, "missing");
    }

    #[test]
    fn probe_prompt_carries_tail_check_nonce() {
        let prompt = build_short_probe_prompt("abc123def456");
        assert!(prompt.contains("TAIL_CHECK:abc123def456"));
    }

    #[test]
    fn default_client_user_agent_matches_antigravity_cli_fingerprint() {
        let ua = default_client_user_agent();
        assert!(ua.starts_with("antigravity/cli/"), "unexpected ua: {ua}");
        assert!(ua.contains("aidev_client;"));
        assert!(ua.contains("os_type="));
        assert!(ua.contains("arch="));
        assert!(ua.contains("auth_method=consumer)"));

        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_str(&ua).unwrap(),
        );
        assert_eq!(
            extract_antigravity_cli_user_agent(&headers).as_deref(),
            Some(ua.as_str())
        );
    }

    #[tokio::test]
    async fn temp_workdir_removes_directory_on_drop() {
        let dir = {
            let tmp = TempWorkdir::create("agy_probe_test").await;
            let dir = tmp.0.clone();
            assert!(dir.is_dir());
            dir
        };
        // Dropping the guard (as when a probe future is cancelled) removes the dir.
        assert!(!dir.exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hung_probe_subprocess_returns_structured_timeout_report() {
        use std::collections::BTreeMap;
        use std::os::unix::fs::PermissionsExt;

        use crate::config::GOOGLE_TOKEN_URL;
        use crate::store::{AccountRecord, UsageTotals};

        let script = std::env::temp_dir().join(format!("hung_agy_{}.sh", uuid::Uuid::new_v4()));
        std::fs::write(&script, "#!/bin/sh\nsleep 30\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let state_path =
            std::env::temp_dir().join(format!("probe_timeout_{}.json", uuid::Uuid::new_v4()));
        let rec = AccountRecord {
            email: "slow@gmail.com".to_owned(),
            label: None,
            refresh_token: "rt".to_owned(),
            access_token: "tok".to_owned(),
            expires_at_unix: u64::MAX,
            project_id: "proj".to_owned(),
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
        };
        let store = Arc::new(RwLock::new(AccountStore::new(state_path, vec![rec])));
        let cfg = RuntimeConfig {
            upstream_base: "http://127.0.0.1:9".to_owned(),
            oauth_token_url: GOOGLE_TOKEN_URL.to_owned(),
            agy_bin: script.to_string_lossy().into_owned(),
            context_loss_cooldown: Duration::from_secs(21_600),
            default_quota_cooldown: Duration::from_secs(60),
            context_guard_min_history_bytes: 1_000,
            same_account_429_retries: 1,
            same_account_429_backoff: Duration::from_millis(10),
            failover_jitter: Duration::from_millis(5),
            auto_refresh_jitter: Duration::from_millis(5),
            network_retry_max: Duration::from_secs(1),
            network_retry_interval: Duration::from_millis(20),
            auto_approve_review: true,
            oauth_client_id: "cid".to_owned(),
            oauth_client_secret: "csec".to_owned(),
        };

        let report = probe_and_update_account_with_timeout(
            Arc::clone(&store),
            reqwest::Client::builder().no_proxy().build().unwrap(),
            &cfg,
            "slow@gmail.com",
            None,
            true,
            false,
            Duration::from_millis(80),
        )
        .await
        .unwrap();

        assert!(!report.healthy);
        assert_eq!(report.model, DEFAULT_PROBE_MODEL);
        assert_eq!(report.verdict, ProbeVerdict::UpstreamError);
        assert!(
            report.detail.contains("timed out after 80ms"),
            "unexpected detail: {}",
            report.detail
        );
        let s = store.read().await;
        assert!(s.accounts()[0].disabled_kind.is_none());

        let _ = std::fs::remove_file(&script);
    }
}
