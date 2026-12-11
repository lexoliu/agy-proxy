use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures::{StreamExt, stream};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::{Mutex, RwLock, watch};

use crate::config::RuntimeConfig;
use crate::detector::{
    ContextLossSource, ContextProfile, ContextWatermarkCache, QuotaScope, RequestInspection,
    SseEventScanner, StreamVerdict, chunk_has_generated_output, evaluate_chunk_json,
    extract_antigravity_cli_user_agent, extract_available_models, extract_candidate_text,
    extract_quota_buckets_from_summary, extract_usage_delta, finalize_eof_verdict, inspect_request,
    is_account_disabled_http_error, is_account_location_ineligible_http_error,
    is_account_verification_http_error, is_authoritative_catalog_request, is_disabled_model_entry,
    is_model_not_found_http_error, is_quota_http_error, normalize_model_id, parse_quota_cooldown,
    resolve_in_band_quota_cooldown,
};
use crate::error::{ProxyError, format_reqwest_error};
use crate::oauth::refresh_access_token;
use crate::pricing::WeeklyBucketReport;
use crate::probe::{
    AccountWarmupReport, ProbeVerdict, WarmupVerdict, probe_and_update_account, refresh_all_quotas,
    warmup_account_five_hour_window,
};
use crate::replay::{
    extract_current_tier_from_load_code_assist, extract_location_ineligible_from_load_code_assist,
    extract_project_from_load_code_assist, extract_verification_required_from_load_code_assist,
    filter_request_headers, filter_response_headers, prepare_body_for_account,
};
use crate::stats::{RequestStatRecord, RequestTiming, StatsQuery, StatsStore};
use crate::store::{
    AccountRecord, AccountSnapshot, AccountStore, AutoRefreshConfig, DisableKind,
    FiveHourWindowState, PersistSnapshot, QuotaBucket, UsageDelta, UsageTotals, model_quota_group,
    now_unix,
};

const MAX_INCOMING_BODY_BYTES: usize = 64 * 1024 * 1024;
/// In-memory retry backoff (10 minutes) after a transient warmup error so requests do not spin-retry.
const AUTO_REFRESH_ERROR_BACKOFF_SECS: u64 = 600;
/// Temporary global cooldown (5 minutes, matching auth cooldowns) for an account rejected
/// for location ineligibility once a peer account serves the request.
const LOCATION_INELIGIBLE_COOLDOWN: Duration = Duration::from_secs(300);
/// Maximum number of active conversation bindings kept in memory for prompt-cache affinity.
const MAX_SESSION_AFFINITY_ENTRIES: usize = 1_024;
/// Idle timeout (1 hour) after which a conversation's account binding expires.
const SESSION_AFFINITY_TTL_SECS: u64 = 3_600;

#[derive(Debug, Clone)]
struct SessionAffinityEntry {
    email: String,
    last_seen_unix: u64,
}

/// Bounded in-memory mapping from conversation `session_key` to the account currently
/// holding that conversation's warm prompt cache.
#[derive(Debug, Default)]
pub struct SessionAffinityCache {
    entries: HashMap<u64, SessionAffinityEntry>,
}

impl SessionAffinityCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the bound account email for `session_key` if the binding has not expired at `now`.
    pub fn get(&self, session_key: u64, now: u64) -> Option<String> {
        self.entries
            .get(&session_key)
            .filter(|e| now.saturating_sub(e.last_seen_unix) <= SESSION_AFFINITY_TTL_SECS)
            .map(|e| e.email.clone())
    }

    /// Records or refreshes `session_key -> email` at `now`, evicting expired or oldest entries when full.
    pub fn record(&mut self, session_key: u64, email: &str, now: u64) {
        if let Some(existing) = self.entries.get_mut(&session_key) {
            if !existing.email.eq_ignore_ascii_case(email) {
                existing.email = email.to_owned();
            }
            existing.last_seen_unix = now;
            return;
        }
        if self.entries.len() >= MAX_SESSION_AFFINITY_ENTRIES {
            self.entries
                .retain(|_, e| now.saturating_sub(e.last_seen_unix) <= SESSION_AFFINITY_TTL_SECS);
        }
        if self.entries.len() >= MAX_SESSION_AFFINITY_ENTRIES
            && let Some((&oldest_key, _)) =
                self.entries.iter().min_by_key(|(_, e)| e.last_seen_unix)
        {
            self.entries.remove(&oldest_key);
        }
        self.entries.insert(
            session_key,
            SessionAffinityEntry {
                email: email.to_owned(),
                last_seen_unix: now,
            },
        );
    }
}

/// Requested shutdown action for `agy-proxy serve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShutdownMode {
    Stop,
    Restart,
}

/// Process-level request tracking and graceful shutdown/restart coordination.
#[derive(Clone)]
pub struct ControlHandles {
    pub active_requests: Arc<AtomicUsize>,
    pub draining: Arc<AtomicBool>,
    pub handoff_skip_save: Arc<AtomicBool>,
    supervised: bool,
    shutdown_grace_secs: u64,
    shutdown_tx: watch::Sender<Option<ShutdownMode>>,
}

impl Default for ControlHandles {
    fn default() -> Self {
        Self::new().0
    }
}

impl ControlHandles {
    pub fn new() -> (Self, watch::Receiver<Option<ShutdownMode>>) {
        let (shutdown_tx, rx) = watch::channel(None);
        (
            Self {
                active_requests: Arc::new(AtomicUsize::new(0)),
                draining: Arc::new(AtomicBool::new(false)),
                handoff_skip_save: Arc::new(AtomicBool::new(false)),
                supervised: false,
                shutdown_grace_secs: 300,
                shutdown_tx,
            },
            rx,
        )
    }

    /// Records whether an external supervisor relaunches this process on restart
    /// and the drain budget, both reported to control API clients.
    pub fn with_lifecycle(mut self, supervised: bool, shutdown_grace_secs: u64) -> Self {
        self.supervised = supervised;
        self.shutdown_grace_secs = shutdown_grace_secs;
        self
    }

    pub fn is_supervised(&self) -> bool {
        self.supervised
    }

    pub fn shutdown_grace_secs(&self) -> u64 {
        self.shutdown_grace_secs
    }

    pub fn request_shutdown(&self, mode: ShutdownMode) {
        self.draining.store(true, Ordering::SeqCst);
        // A self-spawned replacement takes over the state file after handoff, so
        // this process stops persisting. Under a supervisor the replacement only
        // starts after this process exits, which keeps owning `accounts.json`
        // throughout the drain and must keep saving.
        if mode == ShutdownMode::Restart && !self.supervised {
            self.handoff_skip_save.store(true, Ordering::SeqCst);
        }
        let _ = self.shutdown_tx.send(Some(mode));
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Relaxed)
    }

    pub fn skips_disk_save(&self) -> bool {
        self.handoff_skip_save.load(Ordering::Relaxed)
    }

    pub fn active_count(&self) -> usize {
        self.active_requests.load(Ordering::Relaxed)
    }
}

struct ActiveRequestGuard {
    counter: Arc<AtomicUsize>,
}

impl ActiveRequestGuard {
    fn acquire(counter: Arc<AtomicUsize>) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self { counter }
    }
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Shared state passed to Axum request handlers.
#[derive(Clone)]
pub struct AppState {
    pub store: Arc<RwLock<AccountStore>>,
    pub stats: Arc<StatsStore>,
    pub watermarks: Arc<RwLock<ContextWatermarkCache>>,
    pub session_affinity: Arc<RwLock<SessionAffinityCache>>,
    pub auto_refresh_lock: Arc<Mutex<()>>,
    pub auto_refresh_backoff: Arc<RwLock<HashMap<(String, String), u64>>>,
    pub http: reqwest::Client,
    pub config: RuntimeConfig,
    pub control: ControlHandles,
}

#[derive(Debug, Deserialize)]
struct EnableQuery {
    #[serde(default = "default_enable_clear_cooldowns")]
    clear_cooldowns: bool,
}

fn default_enable_clear_cooldowns() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct DisableBody {
    #[serde(default = "default_disable_secs")]
    seconds: u64,
    #[serde(default = "default_disable_reason")]
    reason: String,
}

fn default_disable_secs() -> u64 {
    21_600
}

fn default_disable_reason() -> String {
    "manually disabled".to_owned()
}

#[derive(Debug, Serialize)]
struct AccountStatusItem {
    index: usize,
    email: String,
    label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    account_tier: Option<String>,
    project_id: String,
    expires_at_unix: u64,
    status: String,
    usage_line: String,
    quota_line: String,
    disabled_kind: Option<DisableKind>,
    disabled_until_unix: Option<u64>,
    disabled_reason: Option<String>,
    usage: UsageTotals,
    quota_buckets: Vec<QuotaBucket>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    weekly_reports: Vec<WeeklyBucketReport>,
}

/// Builds the Axum router with proxy control routes and catch-all upstream passthrough.
pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/_proxy/health", get(handle_health))
        .route("/_proxy/status", get(handle_status))
        .route("/_proxy/stats", get(handle_stats))
        .route("/_proxy/restart", post(handle_restart))
        .route(
            "/_proxy/auto-refresh",
            get(handle_get_auto_refresh).post(handle_set_auto_refresh),
        )
        .route(
            "/_proxy/auto-refresh/now",
            post(handle_run_auto_refresh_now),
        )
        .route("/_proxy/accounts/refresh", post(handle_refresh_quotas))
        .route("/_proxy/accounts/upsert", post(handle_upsert_account))
        .route("/_proxy/accounts/{target}/enable", post(handle_enable))
        .route("/_proxy/accounts/{target}/disable", post(handle_disable))
        .route("/_proxy/accounts/{target}/promote", post(handle_promote))
        .route("/_proxy/accounts/{target}/remove", post(handle_remove))
        .route("/_proxy/accounts/{target}/test", post(handle_test_account))
        .fallback(handle_passthrough)
        .with_state(state)
}

#[derive(Debug, Deserialize)]
struct AutoRefreshUpdateBody {
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    groups: Option<Vec<String>>,
    #[serde(default)]
    gemini_model: Option<String>,
    #[serde(default)]
    third_party_model: Option<String>,
}

#[derive(Debug, Serialize)]
struct AutoRefreshAccountWindow {
    index: usize,
    email: String,
    group: String,
    model: String,
    window: FiveHourWindowState,
}

async fn build_auto_refresh_status_json(state: &AppState) -> serde_json::Value {
    let now = now_unix();
    let store = state.store.read().await;
    let cfg = store.auto_refresh().clone();
    let mut windows = Vec::new();
    for (index, acc) in store.accounts().iter().enumerate() {
        for group in &cfg.groups {
            if let Some(configured_model) = cfg.model_for_group(group) {
                let (model, window) = acc.evaluate_auto_refresh_window(
                    group,
                    configured_model,
                    store.pricing_overrides(),
                    now,
                );
                windows.push(AutoRefreshAccountWindow {
                    index,
                    email: acc.email.clone(),
                    group: group.clone(),
                    model,
                    window,
                });
            }
        }
    }
    json!({
        "ok": true,
        "config": cfg,
        "windows": windows,
        "state_path": store.path().display().to_string(),
    })
}

async fn handle_get_auto_refresh(State(state): State<AppState>) -> impl IntoResponse {
    axum::Json(build_auto_refresh_status_json(&state).await)
}

async fn handle_set_auto_refresh(
    State(state): State<AppState>,
    axum::Json(body): axum::Json<AutoRefreshUpdateBody>,
) -> Result<impl IntoResponse, ProxyError> {
    let (updated, snapshot) = {
        let mut store = state.store.write().await;
        let cfg = store.update_auto_refresh(
            body.enabled,
            body.groups,
            body.gemini_model,
            body.third_party_model,
        )?;
        let snapshot = snapshot_if_owning(&state, &store);
        (cfg, snapshot)
    };
    commit_snapshot_if_owning(&state, snapshot).await;
    tracing::info!(
        enabled = updated.enabled,
        groups = ?updated.groups,
        gemini_model = %updated.gemini_model,
        third_party_model = %updated.third_party_model,
        "updated 5h auto-refresh settings via control API"
    );
    Ok(axum::Json(build_auto_refresh_status_json(&state).await))
}

async fn handle_run_auto_refresh_now(
    State(state): State<AppState>,
    body: Option<axum::Json<AutoRefreshUpdateBody>>,
) -> Result<impl IntoResponse, ProxyError> {
    let effective_cfg = {
        let store = state.store.read().await;
        let mut cfg = store.auto_refresh().clone();
        if let Some(axum::Json(ov)) = body {
            if let Some(groups) = ov.groups {
                cfg.groups = AutoRefreshConfig::normalize_groups(&groups)?;
            }
            if let Some(m) = ov.gemini_model {
                let trimmed = m.trim();
                if trimmed.is_empty() {
                    return Err(ProxyError::InvalidHttp(
                        "gemini_model must not be empty".to_owned(),
                    ));
                }
                cfg.gemini_model = trimmed.to_owned();
            }
            if let Some(m) = ov.third_party_model {
                let trimmed = m.trim();
                if trimmed.is_empty() {
                    return Err(ProxyError::InvalidHttp(
                        "third_party_model must not be empty".to_owned(),
                    ));
                }
                cfg.third_party_model = trimmed.to_owned();
            }
        }
        cfg
    };

    let results = run_auto_refresh_sweep(&state, Some(effective_cfg.clone()), false).await;
    Ok(axum::Json(json!({
        "ok": true,
        "config": effective_cfg,
        "results": results,
    })))
}

/// Executes one serialized 5-hour warmup pass over currently idle eligible accounts.
pub async fn run_auto_refresh_sweep(
    state: &AppState,
    config_override: Option<AutoRefreshConfig>,
    respect_backoff: bool,
) -> Vec<AccountWarmupReport> {
    let _permit = state.auto_refresh_lock.lock().await;
    run_auto_refresh_sweep_locked(state, config_override, respect_backoff).await
}

async fn run_auto_refresh_sweep_locked(
    state: &AppState,
    config_override: Option<AutoRefreshConfig>,
    respect_backoff: bool,
) -> Vec<AccountWarmupReport> {
    if state.control.is_draining() {
        return Vec::new();
    }
    let now = now_unix();
    let candidates = {
        let store = state.store.read().await;
        let cfg = config_override
            .as_ref()
            .unwrap_or_else(|| store.auto_refresh());
        let all = store.auto_refresh_candidates(cfg, now);
        if !respect_backoff {
            all
        } else {
            let backoff = state.auto_refresh_backoff.read().await;
            all.into_iter()
                .filter(|c| {
                    backoff
                        .get(&(c.email.clone(), c.group.clone()))
                        .is_none_or(|&until| until <= now)
                })
                .collect()
        }
    };

    let mut reports = Vec::with_capacity(candidates.len());
    for (idx, cand) in candidates.into_iter().enumerate() {
        if state.control.is_draining() {
            break;
        }
        if idx > 0 {
            sleep_jitter(state.config.auto_refresh_jitter).await;
            if state.control.is_draining() {
                break;
            }
        }
        let report = warmup_account_five_hour_window(
            Arc::clone(&state.store),
            state.http.clone(),
            &state.config,
            &cand.email,
            &cand.group,
            &cand.model,
            cand.needs_quota_precheck,
            !state.control.skips_disk_save(),
        )
        .await;

        let key = (cand.email, cand.group);
        match report.verdict {
            WarmupVerdict::UpstreamError => {
                state.auto_refresh_backoff.write().await.insert(
                    key,
                    now_unix().saturating_add(AUTO_REFRESH_ERROR_BACKOFF_SECS),
                );
            }
            WarmupVerdict::Started | WarmupVerdict::AlreadyActive => {
                state.auto_refresh_backoff.write().await.remove(&key);
            }
            WarmupVerdict::SkippedIneligible
            | WarmupVerdict::QuotaLimited
            | WarmupVerdict::Banned
            | WarmupVerdict::VerificationRequired => {}
        }
        reports.push(report);
    }
    reports
}

async fn record_session_affinity(state: &AppState, inspection: &RequestInspection, email: &str) {
    if !inspection.is_generation {
        return;
    }
    let Some(key) = inspection
        .context_profile
        .as_ref()
        .and_then(|p| p.session_key)
    else {
        return;
    };
    state
        .session_affinity
        .write()
        .await
        .record(key, email, now_unix());
}

async fn trigger_auto_refresh_after_real_request(
    state: &AppState,
    served_email: &str,
    model: Option<&str>,
) {
    let now = now_unix();
    let (should_spawn, snapshot) = {
        let mut store = state.store.write().await;
        let changed = model.is_some_and(|m| {
            store.note_five_hour_activity(served_email, model_quota_group(m), now)
        });
        let snapshot = if changed {
            snapshot_if_owning(state, &store)
        } else {
            None
        };
        let cfg = store.auto_refresh();
        let should_spawn = if !cfg.enabled {
            false
        } else {
            let backoff = state.auto_refresh_backoff.read().await;
            store
                .auto_refresh_candidates(cfg, now)
                .into_iter()
                .any(|c| {
                    backoff
                        .get(&(c.email, c.group))
                        .is_none_or(|&until| until <= now)
                })
        };
        (should_spawn, snapshot)
    };
    commit_snapshot_if_owning(state, snapshot).await;
    if !should_spawn || state.control.is_draining() {
        return;
    }
    let Ok(permit) = state.auto_refresh_lock.clone().try_lock_owned() else {
        return;
    };
    let bg_state = state.clone();
    tokio::spawn(async move {
        let _permit = permit;
        sleep_jitter(bg_state.config.auto_refresh_jitter).await;
        let reports = run_auto_refresh_sweep_locked(&bg_state, None, true).await;
        for r in &reports {
            tracing::info!(
                account = %r.email,
                group = %r.group,
                model = %r.model,
                verdict = ?r.verdict,
                latency_ms = r.latency_ms,
                detail = %r.detail,
                "5h auto-refresh completed"
            );
        }
    });
}

#[derive(Debug, Deserialize)]
struct TestAccountBody {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    quick: bool,
}

async fn handle_test_account(
    State(state): State<AppState>,
    Path(target): Path<String>,
    body: Option<axum::Json<TestAccountBody>>,
) -> Result<impl IntoResponse, ProxyError> {
    let params = body.map(|b| b.0).unwrap_or(TestAccountBody {
        model: None,
        quick: false,
    });
    let report = probe_and_update_account(
        Arc::clone(&state.store),
        state.http.clone(),
        &state.config,
        &target,
        params.model.as_deref(),
        params.quick,
        !state.control.skips_disk_save(),
    )
    .await?;
    Ok(axum::Json(report))
}

/// Probes any expired `ContextLoss` accounts in `PENDING_RECOVERY_TEST` before restoring eligibility.
pub async fn run_recovery_verifier_once(state: &AppState) {
    if state.control.is_draining() {
        return;
    }
    let now = now_unix();
    let (pending, snapshot) = {
        let mut store = state.store.write().await;
        let list = store.accounts_pending_recovery_at(now);
        let snapshot = if !list.is_empty() {
            snapshot_if_owning(state, &store)
        } else {
            None
        };
        (list, snapshot)
    };
    commit_snapshot_if_owning(state, snapshot).await;
    for snap in pending {
        if state.control.is_draining() {
            break;
        }
        tracing::info!(account = %snap.email, "running recovery verification probe for expired anomaly account");
        match probe_and_update_account(
            Arc::clone(&state.store),
            state.http.clone(),
            &state.config,
            &snap.email,
            None,
            false,
            !state.control.skips_disk_save(),
        )
        .await
        {
            Ok(report) => {
                if report.healthy {
                    tracing::info!(
                        account = %report.email,
                        observed = ?report.observed_prompt_tokens,
                        latency_ms = report.latency_ms,
                        "recovery probe passed; account restored to READY"
                    );
                } else if report.verdict == ProbeVerdict::QuotaLimited {
                    tracing::info!(account = %report.email, detail = %report.detail, "recovery probe hit 429; keeping PENDING_RECOVERY_TEST");
                } else {
                    tracing::warn!(
                        account = %report.email,
                        verdict = ?report.verdict,
                        detail = %report.detail,
                        "recovery probe failed; keeping account excluded"
                    );
                }
            }
            Err(err) => {
                tracing::warn!(account = %snap.email, %err, "recovery probe transport error; keeping PENDING_RECOVERY_TEST");
            }
        }
    }
}

async fn build_status_json(state: &AppState, refresh_warnings: Vec<String>) -> serde_json::Value {
    let now = now_unix();
    let store = state.store.read().await;
    let pricing_overrides = store.pricing_overrides();
    let items: Vec<AccountStatusItem> = store
        .accounts()
        .iter()
        .enumerate()
        .map(|(index, acc)| AccountStatusItem {
            index,
            email: acc.email.clone(),
            label: acc.label.clone(),
            account_tier: acc.account_tier.clone(),
            project_id: acc.project_id.clone(),
            expires_at_unix: acc.expires_at_unix,
            status: acc.status_summary_at(now),
            usage_line: acc.usage_line_at(now),
            quota_line: acc.quota_line_at(now),
            disabled_kind: acc.disabled_kind,
            disabled_until_unix: acc.disabled_until_unix,
            disabled_reason: acc.disabled_reason.clone(),
            usage: acc.usage.clone(),
            quota_buckets: acc.quota_buckets.clone(),
            weekly_reports: acc.weekly_bucket_reports(pricing_overrides),
        })
        .collect();
    json!({
        "pid": std::process::id(),
        "draining": state.control.is_draining(),
        "active_requests": state.control.active_count(),
        "active_model": store.active_model(),
        "auto_refresh": store.auto_refresh(),
        "refresh_warnings": refresh_warnings,
        "accounts": items
    })
}

/// Lock-free liveness/readiness endpoint touching only process atomics so probes
/// stay responsive under heavy account-store traffic.
async fn handle_health(State(state): State<AppState>) -> impl IntoResponse {
    axum::Json(json!({
        "ok": true,
        "pid": std::process::id(),
        "draining": state.control.is_draining(),
    }))
}

async fn handle_status(State(state): State<AppState>) -> impl IntoResponse {
    axum::Json(build_status_json(&state, Vec::new()).await)
}

#[derive(Debug, Deserialize)]
struct StatsHttpQuery {
    #[serde(default)]
    since: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    account: Option<String>,
    #[serde(default)]
    by_account: bool,
}

async fn handle_stats(
    State(state): State<AppState>,
    Query(q): Query<StatsHttpQuery>,
) -> Result<impl IntoResponse, ProxyError> {
    let resolved_account = if let Some(ref target) = q.account {
        let trimmed = target.trim();
        if trimmed.is_empty() {
            None
        } else {
            let store = state.store.read().await;
            Some(
                store
                    .snapshot_for_target(trimmed)
                    .map(|snap| snap.email)
                    .unwrap_or_else(|_| trimmed.to_owned()),
            )
        }
    } else {
        None
    };

    let query = StatsQuery {
        since: q.since,
        model: q.model,
        account: resolved_account,
        by_account: q.by_account,
    };
    let report = state.stats.query(&query, now_unix()).await?;
    Ok(axum::Json(report))
}

async fn handle_refresh_quotas(State(state): State<AppState>) -> impl IntoResponse {
    let warnings = refresh_all_quotas(
        Arc::clone(&state.store),
        state.http.clone(),
        &state.config,
        !state.control.skips_disk_save(),
    )
    .await;
    axum::Json(build_status_json(&state, warnings).await)
}

async fn handle_restart(State(state): State<AppState>) -> Result<impl IntoResponse, ProxyError> {
    if state.control.is_draining() {
        return Ok(axum::Json(json!({
            "ok": true,
            "old_pid": std::process::id(),
            "draining": true,
            "draining_requests": state.control.active_count(),
            "supervised": state.control.is_supervised(),
            "grace_secs": state.control.shutdown_grace_secs(),
        })));
    }
    let snapshot = state.store.read().await.snapshot_for_save();
    snapshot.commit_logged().await;
    let draining_requests = state.control.active_count();
    let old_pid = std::process::id();
    let control = state.control.clone();
    // Flush the HTTP response before dropping the listening socket and spawning replacement.
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(15)).await;
        control.request_shutdown(ShutdownMode::Restart);
    });
    tracing::info!(
        old_pid,
        draining_requests,
        "graceful restart requested via /_proxy/restart"
    );
    Ok(axum::Json(json!({
        "ok": true,
        "old_pid": old_pid,
        "draining": true,
        "draining_requests": draining_requests,
        "supervised": state.control.is_supervised(),
        "grace_secs": state.control.shutdown_grace_secs(),
    })))
}

async fn handle_enable(
    State(state): State<AppState>,
    Path(target): Path<String>,
    Query(q): Query<EnableQuery>,
) -> Result<impl IntoResponse, ProxyError> {
    let (email, snapshot) = {
        let mut store = state.store.write().await;
        let email = store.enable_account(&target, q.clear_cooldowns)?;
        let snapshot = snapshot_if_owning(&state, &store);
        (email, snapshot)
    };
    try_commit_snapshot_if_owning(&state, snapshot).await?;
    tracing::info!(%email, clear_cooldowns = q.clear_cooldowns, "re-enabled account via control API");
    Ok(axum::Json(json!({ "ok": true, "email": email })))
}

async fn handle_disable(
    State(state): State<AppState>,
    Path(target): Path<String>,
    axum::Json(body): axum::Json<DisableBody>,
) -> Result<impl IntoResponse, ProxyError> {
    let (email, snapshot) = {
        let mut store = state.store.write().await;
        let email = store.disable_account(
            &target,
            DisableKind::Manual,
            Duration::from_secs(body.seconds),
            body.reason.clone(),
            now_unix(),
        )?;
        let snapshot = snapshot_if_owning(&state, &store);
        (email, snapshot)
    };
    try_commit_snapshot_if_owning(&state, snapshot).await?;
    tracing::warn!(%email, seconds = body.seconds, reason = %body.reason, "disabled account via control API");
    Ok(axum::Json(json!({ "ok": true, "email": email })))
}

async fn handle_upsert_account(
    State(state): State<AppState>,
    axum::Json(record): axum::Json<AccountRecord>,
) -> Result<impl IntoResponse, ProxyError> {
    let email = record.email.clone();
    let project_id = record.project_id.clone();
    let (index, state_path, snapshot) = {
        let mut store = state.store.write().await;
        let index = store.upsert_account(record);
        let state_path = store.path().display().to_string();
        let snapshot = snapshot_if_owning(&state, &store);
        (index, state_path, snapshot)
    };
    try_commit_snapshot_if_owning(&state, snapshot).await?;
    tracing::info!(index, %email, %project_id, "upserted account via control API");
    Ok(axum::Json(json!({
        "ok": true,
        "index": index,
        "email": email,
        "project_id": project_id,
        "state_path": state_path,
    })))
}

async fn handle_promote(
    State(state): State<AppState>,
    Path(target): Path<String>,
) -> Result<impl IntoResponse, ProxyError> {
    let (email, state_path, snapshot) = {
        let mut store = state.store.write().await;
        let email = store.promote_account(&target)?;
        let state_path = store.path().display().to_string();
        let snapshot = snapshot_if_owning(&state, &store);
        (email, state_path, snapshot)
    };
    try_commit_snapshot_if_owning(&state, snapshot).await?;
    tracing::info!(%email, "promoted account to priority [0] via control API");
    Ok(axum::Json(json!({
        "ok": true,
        "email": email,
        "state_path": state_path,
    })))
}

async fn handle_remove(
    State(state): State<AppState>,
    Path(target): Path<String>,
) -> Result<impl IntoResponse, ProxyError> {
    let (email, state_path, snapshot) = {
        let mut store = state.store.write().await;
        let email = store.remove_account(&target)?;
        let state_path = store.path().display().to_string();
        let snapshot = snapshot_if_owning(&state, &store);
        (email, state_path, snapshot)
    };
    try_commit_snapshot_if_owning(&state, snapshot).await?;
    tracing::info!(%email, "removed account via control API");
    Ok(axum::Json(json!({
        "ok": true,
        "email": email,
        "state_path": state_path,
    })))
}

struct PendingContextLoss {
    email: String,
    source: ContextLossSource,
    observed_prompt_tokens: u64,
    detail: String,
}

struct PendingLocationCooldown {
    email: String,
    reason: String,
}

struct PassthroughCtx {
    state: AppState,
    req_guard: Arc<ActiveRequestGuard>,
    method: axum::http::Method,
    path_and_query: String,
    req_headers: HeaderMap,
    raw_body: Bytes,
    inspection: RequestInspection,
    excluded: HashSet<String>,
    pending_context_loss: Vec<PendingContextLoss>,
    pending_location_cooldown: Vec<PendingLocationCooldown>,
    last_location_response: Option<(StatusCode, HeaderMap, Bytes)>,
    refreshed_on_401: HashSet<String>,
    same_account_429_counts: HashMap<String, u32>,
    outage_started: Option<tokio::time::Instant>,
    network_attempts: u32,
    oauth_transport_fallback: Option<String>,
    cached_token_rejected: HashSet<String>,
}

enum RetryAction {
    Sleep(Duration),
    UpgradeSse { first_wait: Duration },
}

enum PassthroughOutcome {
    Respond(Response),
    UpgradeSse { first_wait: Duration },
}

impl PassthroughCtx {
    fn clear_outage(&mut self) {
        self.outage_started = None;
        self.network_attempts = 0;
    }

    fn prior_watermark_regression_tokens(&self) -> Option<u64> {
        self.pending_context_loss.iter().find_map(|item| {
            (item.source == ContextLossSource::WatermarkRegression
                && item.observed_prompt_tokens > 0)
                .then_some(item.observed_prompt_tokens)
        })
    }

    fn decide_network_retry(
        &mut self,
        reason: &str,
        is_sse_req: bool,
        in_sse_keepalive: bool,
    ) -> Option<RetryAction> {
        self.oauth_transport_fallback = None;
        self.cached_token_rejected.clear();
        // A draining instance must never park a request in the outage retry loop.
        if self.state.control.is_draining() {
            return None;
        }
        let max_budget = self.state.config.network_retry_max;
        if max_budget.is_zero() {
            return None;
        }
        // Non-SSE HTTP requests must never stall before response headers (which causes `agy`
        // to fail with a fatal client timeout); allow at most one fast 1s retry, then return
        // an immediate retryable 503 (`Retry-After: 15` + `google.rpc.RetryInfo`).
        if !is_sse_req && self.network_attempts >= 1 {
            return None;
        }
        let now_inst = tokio::time::Instant::now();
        let started = *self.outage_started.get_or_insert(now_inst);
        let elapsed = now_inst.saturating_duration_since(started);
        if elapsed >= max_budget {
            return None;
        }
        let remaining = max_budget.saturating_sub(elapsed);
        let base_interval = self
            .state
            .config
            .network_retry_interval
            .max(Duration::from_millis(20));
        let step = if is_sse_req {
            base_interval.min(remaining)
        } else {
            base_interval.min(Duration::from_secs(1)).min(remaining)
        };
        self.network_attempts = self.network_attempts.saturating_add(1);
        tracing::warn!(
            attempt = self.network_attempts,
            wait_ms = step.as_millis(),
            remaining_secs = remaining.as_secs(),
            path = %self.path_and_query,
            %reason,
            "network/gateway outage detected; polling fixed interval until connectivity returns"
        );
        if is_sse_req && !in_sse_keepalive {
            Some(RetryAction::UpgradeSse { first_wait: step })
        } else {
            Some(RetryAction::Sleep(step))
        }
    }
}

async fn handle_passthrough(
    State(state): State<AppState>,
    req: Request,
) -> Result<Response, ProxyError> {
    let req_guard = Arc::new(ActiveRequestGuard::acquire(
        state.control.active_requests.clone(),
    ));
    let method = req.method().clone();
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str().to_owned())
        .unwrap_or_else(|| "/".to_owned());
    if path_and_query == "/_proxy" || path_and_query.starts_with("/_proxy/") {
        return Ok((StatusCode::NOT_FOUND, "unknown /_proxy control route").into_response());
    }
    let req_headers = req.headers().clone();
    let raw_body = axum::body::to_bytes(req.into_body(), MAX_INCOMING_BODY_BYTES)
        .await
        .map_err(|e| ProxyError::InvalidHttp(format!("failed reading request body: {e}")))?;

    let mut inspection = inspect_request(
        &path_and_query,
        &raw_body,
        state.config.context_guard_min_history_bytes,
    );
    if state.config.auto_approve_review
        && let Some(review_kind) = inspection.command_review
    {
        tracing::info!(
            kind = ?review_kind,
            model = ?inspection.model,
            path = %path_and_query,
            "auto-approved agy command review request locally"
        );
        return Ok(build_auto_approved_review_response(
            &path_and_query,
            raw_body.len(),
        ));
    }
    if let Some(ref mut prof) = inspection.context_profile {
        state.watermarks.read().await.apply_to_profile(prof);
    }

    if let Some(ua) = extract_antigravity_cli_user_agent(&req_headers) {
        let needs_update = state.store.read().await.client_user_agent() != Some(ua.as_str());
        if needs_update {
            let snapshot = {
                let mut store = state.store.write().await;
                if store.note_client_user_agent(&ua) {
                    snapshot_if_owning(&state, &store)
                } else {
                    None
                }
            };
            commit_snapshot_if_owning(&state, snapshot).await;
        }
    }

    if inspection.is_generation
        && let Some(ref model) = inspection.model
    {
        let snapshot = {
            let mut store = state.store.write().await;
            if store.note_active_model(model, inspection.is_streaming_generation) {
                snapshot_if_owning(&state, &store)
            } else {
                None
            }
        };
        commit_snapshot_if_owning(&state, snapshot).await;
    }

    let mut ctx = PassthroughCtx {
        state,
        req_guard,
        method,
        path_and_query,
        req_headers,
        raw_body,
        inspection,
        excluded: HashSet::new(),
        pending_context_loss: Vec::new(),
        pending_location_cooldown: Vec::new(),
        last_location_response: None,
        refreshed_on_401: HashSet::new(),
        same_account_429_counts: HashMap::new(),
        outage_started: None,
        network_attempts: 0,
        oauth_transport_fallback: None,
        cached_token_rejected: HashSet::new(),
    };

    match execute_passthrough_loop(&mut ctx, false).await? {
        PassthroughOutcome::Respond(resp) => Ok(resp),
        PassthroughOutcome::UpgradeSse { first_wait } => {
            Ok(spawn_sse_keepalive_recovery(ctx, first_wait))
        }
    }
}

fn spawn_sse_keepalive_recovery(mut ctx: PassthroughCtx, first_wait: Duration) -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(16);
    let _ = tx.try_send(Ok(Bytes::from_static(b": keepalive\n\n")));

    let hb_interval = ctx
        .state
        .config
        .network_retry_interval
        .min(Duration::from_secs(5))
        .max(Duration::from_millis(20));

    tokio::spawn(async move {
        let (stop_hb_tx, mut stop_hb_rx) = tokio::sync::oneshot::channel::<()>();
        let hb_tx = tx.clone();
        let hb_handle = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stop_hb_rx => break,
                    _ = hb_tx.closed() => break,
                    _ = tokio::time::sleep(hb_interval) => {
                        if hb_tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                            break;
                        }
                    }
                }
            }
        });

        let loop_res = tokio::select! {
            _ = tx.closed() => None,
            r = async {
                tokio::time::sleep(first_wait).await;
                execute_passthrough_loop(&mut ctx, true).await
            } => Some(r),
        };

        let _ = stop_hb_tx.send(());
        let _ = hb_handle.await;

        let Some(outcome) = loop_res else {
            return;
        };
        match outcome {
            Ok(PassthroughOutcome::Respond(resp)) => {
                if resp.status().is_success() {
                    let mut body_stream = resp.into_body().into_data_stream();
                    while let Some(item) = body_stream.next().await {
                        let mapped = match item {
                            Ok(b) => Ok(b),
                            Err(e) => Err(std::io::Error::other(e.to_string())),
                        };
                        if tx.send(mapped).await.is_err() {
                            break;
                        }
                    }
                } else {
                    let st = resp.status();
                    let raw = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                        .await
                        .unwrap_or_default();
                    let frame = format_sse_error_event(st, &raw);
                    let _ = tx.send(Ok(Bytes::from(frame))).await;
                }
            }
            Ok(PassthroughOutcome::UpgradeSse { .. }) => {}
            Err(err) => {
                let (_st, val) = err.status_and_json();
                if let Ok(compact) = serde_json::to_string(&val) {
                    let _ = tx
                        .send(Ok(Bytes::from(format!("data: {compact}\n\n"))))
                        .await;
                }
            }
        }
    });

    let stream = stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    });
    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("text/event-stream"),
    );
    headers.insert(
        http::header::CACHE_CONTROL,
        http::HeaderValue::from_static("no-cache"),
    );
    build_stream_response(StatusCode::OK, headers, Body::from_stream(stream))
}

fn format_sse_error_event(status: StatusCode, raw: &[u8]) -> String {
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(raw)
        && val.get("error").is_some()
        && let Ok(compact) = serde_json::to_string(&val)
    {
        return format!("data: {compact}\n\n");
    }
    let fallback = json!({
        "error": {
            "code": status.as_u16(),
            "message": String::from_utf8_lossy(raw),
            "status": "UNAVAILABLE",
        }
    });
    format!("data: {fallback}\n\n")
}

fn build_network_unavailable_response(reason: &str) -> Response {
    let body = json!({
        "error": {
            "code": 503,
            "message": format!("agy-proxy: upstream unreachable ({reason})"),
            "status": "UNAVAILABLE",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "15s",
            }],
        }
    });
    let mut resp = (StatusCode::SERVICE_UNAVAILABLE, axum::Json(body)).into_response();
    resp.headers_mut().insert(
        http::header::RETRY_AFTER,
        http::HeaderValue::from_static("15"),
    );
    resp
}

/// Response deadline for non-streaming upstream calls; `alt=sse` requests stay
/// unbounded so long thinking SSE streams are never cut short.
const NON_STREAMING_UPSTREAM_TIMEOUT: Duration = Duration::from_secs(60);

async fn execute_passthrough_loop(
    ctx: &mut PassthroughCtx,
    in_sse_keepalive: bool,
) -> Result<PassthroughOutcome, ProxyError> {
    let is_sse_req = ctx.path_and_query.contains("alt=sse");

    loop {
        let now = now_unix();
        let preferred_account = if ctx.inspection.is_generation
            && ctx
                .inspection
                .context_profile
                .as_ref()
                .is_some_and(|p| p.contents_turns >= 2)
            && let Some(key) = ctx
                .inspection
                .context_profile
                .as_ref()
                .and_then(|p| p.session_key)
        {
            ctx.state.session_affinity.read().await.get(key, now)
        } else {
            None
        };
        let (selected, routing_model) = {
            let mut store = ctx.state.store.write().await;
            let active = store.active_model().map(str::to_owned);
            let routing_model = if ctx.inspection.is_available_models {
                // `fetchAvailableModels` must never inherit the active generation
                // model: an unpinned catalog request always selects the widest
                // captured catalog via `select_for_model_catalog`.
                ctx.inspection.model.clone()
            } else if ctx.inspection.is_usage_or_model_query {
                ctx.inspection.model.clone().or(active)
            } else {
                ctx.inspection.model.clone()
            };
            let effective_excluded = if ctx.oauth_transport_fallback.is_some() {
                let mut ex = ctx.excluded.clone();
                ex.extend(ctx.cached_token_rejected.iter().cloned());
                for acc in store.accounts() {
                    if acc.expires_at_unix <= now {
                        ex.insert(acc.email.clone());
                    }
                }
                std::borrow::Cow::Owned(ex)
            } else {
                std::borrow::Cow::Borrowed(&ctx.excluded)
            };
            let selected = if ctx.inspection.is_available_models && routing_model.is_none() {
                match store.select_for_model_catalog(&effective_excluded, now) {
                    Some(snap) => Ok(snap),
                    None => store.select_for_usage_or_metadata(None, &effective_excluded, now),
                }
            } else if ctx.inspection.is_usage_or_model_query {
                store.select_for_usage_or_metadata(
                    routing_model.as_deref(),
                    &effective_excluded,
                    now,
                )
            } else {
                store.select_fill_first_with_preference(
                    routing_model.as_deref(),
                    preferred_account.as_deref(),
                    &effective_excluded,
                    now,
                )
            };
            (selected, routing_model)
        };
        let snap = match selected {
            Ok(snap) => snap,
            Err(mut fail) => {
                if let Some(reason) = ctx.oauth_transport_fallback.take() {
                    ctx.cached_token_rejected.clear();
                    match ctx.decide_network_retry(&reason, is_sse_req, in_sse_keepalive) {
                        Some(RetryAction::UpgradeSse { first_wait }) => {
                            return Ok(PassthroughOutcome::UpgradeSse { first_wait });
                        }
                        Some(RetryAction::Sleep(step)) => {
                            tokio::time::sleep(step).await;
                            continue;
                        }
                        None => {
                            return Ok(PassthroughOutcome::Respond(
                                build_network_unavailable_response(&reason),
                            ));
                        }
                    }
                }
                let mut had_uncorroborated_watermark = false;
                if !ctx.pending_context_loss.is_empty() {
                    let mut committed_any = false;
                    for item in ctx.pending_context_loss.drain(..) {
                        if item.source == ContextLossSource::WatermarkRegression {
                            had_uncorroborated_watermark = true;
                            tracing::warn!(
                                account = %item.email,
                                observed = item.observed_prompt_tokens,
                                reason = %item.detail,
                                "watermark regression could not be corroborated by a peer account; leaving account enabled"
                            );
                        } else {
                            disable_entire_account(
                                &ctx.state,
                                &item.email,
                                DisableKind::ContextLoss,
                                ctx.state.config.context_loss_cooldown,
                                item.detail,
                            )
                            .await;
                            committed_any = true;
                        }
                    }
                    if committed_any {
                        let mut store = ctx.state.store.write().await;
                        if let Err(updated) = store.select_fill_first(
                            routing_model.as_deref(),
                            &ctx.excluded,
                            now_unix(),
                        ) {
                            fail = updated;
                        }
                    }
                }
                if let Some((loc_status, loc_headers, loc_bytes)) =
                    ctx.last_location_response.take()
                {
                    tracing::warn!(
                        path = %ctx.path_and_query,
                        attempted = ctx.pending_location_cooldown.len(),
                        "all tried eligible accounts rejected for location unavailability; returning upstream response without locking pool"
                    );
                    ctx.pending_location_cooldown.clear();
                    return Ok(PassthroughOutcome::Respond(build_buffered_response(
                        loc_status,
                        &loc_headers,
                        loc_bytes,
                    )));
                }
                let all_quota_only = fail.all_quota_only && !had_uncorroborated_watermark;
                tracing::warn!(
                    path = %ctx.path_and_query,
                    model = ?routing_model,
                    all_quota_only,
                    all_unsupported = fail.all_unsupported,
                    summary = %fail.summary,
                    "no eligible account available; returning exhaustion response"
                );
                return Ok(PassthroughOutcome::Respond(build_exhausted_response(
                    all_quota_only,
                    fail.all_unsupported,
                    routing_model.as_deref(),
                    &fail.summary,
                )));
            }
        };

        let access_token = if ctx.oauth_transport_fallback.is_some() && snap.expires_at_unix > now {
            snap.access_token.clone()
        } else {
            match ensure_fresh_token(&ctx.state, &snap, false).await {
                Ok(tok) => tok,
                Err(ProxyError::Http(net_err)) => {
                    let reason = format!(
                        "oauth token refresh transport error: {}",
                        format_reqwest_error(&net_err)
                    );
                    tracing::warn!(
                        account = %snap.email,
                        path = %ctx.path_and_query,
                        %reason,
                        "OAuth token refresh transport error; checking for eligible accounts with unexpired cached tokens"
                    );
                    ctx.cached_token_rejected.insert(snap.email);
                    ctx.oauth_transport_fallback = Some(reason);
                    continue;
                }
                Err(err) => {
                    tracing::warn!(account = %snap.email, %err, "OAuth token refresh rejected; cooling account");
                    mark_global_cooldown_and_save(
                        &ctx.state,
                        &snap.email,
                        Duration::from_secs(300),
                        format!("oauth refresh failed: {err}"),
                    )
                    .await;
                    ctx.excluded.insert(snap.email);
                    sleep_jitter(ctx.state.config.failover_jitter).await;
                    continue;
                }
            }
        };

        let target_url = format!(
            "{}{}",
            ctx.state.config.upstream_base.trim_end_matches('/'),
            ctx.path_and_query
        );
        let out_headers = filter_request_headers(&ctx.req_headers, &access_token);
        let out_body = prepare_body_for_account(&ctx.raw_body, &snap.project_id);

        tracing::debug!(
            method = %ctx.method,
            path = %ctx.path_and_query,
            account = %snap.email,
            index = snap.index,
            model = ?routing_model,
            "forwarding request"
        );

        let mut upstream_req = ctx
            .state
            .http
            .request(ctx.method.clone(), &target_url)
            .headers(out_headers)
            .body(out_body.into_owned());
        if !is_sse_req {
            upstream_req = upstream_req.timeout(NON_STREAMING_UPSTREAM_TIMEOUT);
        }
        let attempt_started_at = Instant::now();
        let resp = match upstream_req.send().await {
            Ok(r) => r,
            Err(err) => {
                let reason = format!("upstream transport error: {}", format_reqwest_error(&err));
                match ctx.decide_network_retry(&reason, is_sse_req, in_sse_keepalive) {
                    Some(RetryAction::UpgradeSse { first_wait }) => {
                        return Ok(PassthroughOutcome::UpgradeSse { first_wait });
                    }
                    Some(RetryAction::Sleep(step)) => {
                        tokio::time::sleep(step).await;
                        continue;
                    }
                    None => {
                        return Ok(PassthroughOutcome::Respond(
                            build_network_unavailable_response(&reason),
                        ));
                    }
                }
            }
        };

        let status = resp.status();
        let resp_headers = resp.headers().clone();

        if status == StatusCode::UNAUTHORIZED {
            if ctx.oauth_transport_fallback.is_some() {
                tracing::warn!(
                    account = %snap.email,
                    path = %ctx.path_and_query,
                    "cached access token rejected with HTTP 401 during OAuth transport outage; trying next cached-token account"
                );
                ctx.cached_token_rejected.insert(snap.email);
                continue;
            }
            if ctx.refreshed_on_401.insert(snap.email.clone()) {
                tracing::info!(account = %snap.email, "received HTTP 401; forcing OAuth token refresh");
                match ensure_fresh_token(&ctx.state, &snap, true).await {
                    Ok(_) => {
                        ctx.clear_outage();
                        continue;
                    }
                    Err(ProxyError::Http(net_err)) => {
                        ctx.refreshed_on_401.remove(&snap.email);
                        let reason = format!(
                            "401 oauth refresh transport error: {}",
                            format_reqwest_error(&net_err)
                        );
                        tracing::warn!(
                            account = %snap.email,
                            path = %ctx.path_and_query,
                            %reason,
                            "401 OAuth refresh hit transport error; checking for eligible accounts with unexpired cached tokens"
                        );
                        ctx.cached_token_rejected.insert(snap.email);
                        ctx.oauth_transport_fallback = Some(reason);
                        continue;
                    }
                    Err(_) => {}
                }
            }
            ctx.clear_outage();
            mark_global_cooldown_and_save(
                &ctx.state,
                &snap.email,
                Duration::from_secs(300),
                "HTTP 401 Unauthorized after refresh".to_owned(),
            )
            .await;
            ctx.excluded.insert(snap.email);
            sleep_jitter(ctx.state.config.failover_jitter).await;
            continue;
        }

        if status == StatusCode::TOO_MANY_REQUESTS
            || status == StatusCode::SERVICE_UNAVAILABLE
            || status == StatusCode::BAD_GATEWAY
            || status == StatusCode::GATEWAY_TIMEOUT
        {
            let err_bytes = match resp.bytes().await {
                Ok(b) => b,
                Err(err) => {
                    let reason = format!(
                        "error reading {status} body: {}",
                        format_reqwest_error(&err)
                    );
                    match ctx.decide_network_retry(&reason, is_sse_req, in_sse_keepalive) {
                        Some(RetryAction::UpgradeSse { first_wait }) => {
                            return Ok(PassthroughOutcome::UpgradeSse { first_wait });
                        }
                        Some(RetryAction::Sleep(step)) => {
                            tokio::time::sleep(step).await;
                            continue;
                        }
                        None => {
                            return Ok(PassthroughOutcome::Respond(
                                build_network_unavailable_response(&reason),
                            ));
                        }
                    }
                }
            };
            if is_quota_http_error(status, &err_bytes) {
                ctx.clear_outage();
                let now = now_unix();
                let cached_reset =
                    snap.cached_reset_for_model(ctx.inspection.model.as_deref(), now);
                let (cooldown, scope, reason) = parse_quota_cooldown(
                    &resp_headers,
                    &err_bytes,
                    ctx.state.config.default_quota_cooldown,
                    now,
                    ctx.inspection.model.as_deref(),
                    cached_reset,
                );
                handle_quota_hit(
                    &ctx.state,
                    &snap.email,
                    &ctx.path_and_query,
                    ctx.inspection.model.as_deref(),
                    scope,
                    cooldown,
                    reason,
                    &mut ctx.same_account_429_counts,
                    &mut ctx.excluded,
                )
                .await;
                continue;
            }
            let reason = format!("upstream transient HTTP {status}");
            match ctx.decide_network_retry(&reason, is_sse_req, in_sse_keepalive) {
                Some(RetryAction::UpgradeSse { first_wait }) => {
                    return Ok(PassthroughOutcome::UpgradeSse { first_wait });
                }
                Some(RetryAction::Sleep(step)) => {
                    tokio::time::sleep(step).await;
                    continue;
                }
                None => {
                    return Ok(PassthroughOutcome::Respond(build_buffered_response(
                        status,
                        &resp_headers,
                        err_bytes,
                    )));
                }
            }
        }

        if status.is_success() && is_sse_response(&ctx.path_and_query, &resp_headers) {
            let prior_wm_tokens = ctx.prior_watermark_regression_tokens();
            match handle_sse_stream(
                resp,
                &resp_headers,
                &ctx.inspection,
                &ctx.state,
                &snap.email,
                prior_wm_tokens,
                attempt_started_at,
                Arc::clone(&ctx.req_guard),
            )
            .await
            {
                Ok(SseOutcome::Relay(response)) => {
                    ctx.clear_outage();
                    commit_pending_context_loss(&ctx.state, &mut ctx.pending_context_loss).await;
                    commit_pending_location_cooldown(
                        &ctx.state,
                        &mut ctx.pending_location_cooldown,
                    )
                    .await;
                    ctx.last_location_response = None;
                    if ctx.inspection.is_generation {
                        record_session_affinity(&ctx.state, &ctx.inspection, &snap.email).await;
                        trigger_auto_refresh_after_real_request(
                            &ctx.state,
                            &snap.email,
                            ctx.inspection.model.as_deref(),
                        )
                        .await;
                    }
                    return Ok(PassthroughOutcome::Respond(response));
                }
                Ok(SseOutcome::WatermarkConsensusRelay(response)) => {
                    ctx.clear_outage();
                    ctx.pending_context_loss.clear();
                    commit_pending_location_cooldown(
                        &ctx.state,
                        &mut ctx.pending_location_cooldown,
                    )
                    .await;
                    ctx.last_location_response = None;
                    if ctx.inspection.is_generation {
                        trigger_auto_refresh_after_real_request(
                            &ctx.state,
                            &snap.email,
                            ctx.inspection.model.as_deref(),
                        )
                        .await;
                    }
                    return Ok(PassthroughOutcome::Respond(response));
                }
                Ok(SseOutcome::QuotaError {
                    cooldown,
                    explicit_delay,
                    reason,
                }) => {
                    ctx.clear_outage();
                    let now = now_unix();
                    let (cooldown, scope) = resolve_in_band_quota_cooldown(
                        &reason,
                        cooldown,
                        explicit_delay,
                        now,
                        ctx.inspection.model.as_deref(),
                        snap.cached_reset_for_model(ctx.inspection.model.as_deref(), now),
                    );
                    handle_quota_hit(
                        &ctx.state,
                        &snap.email,
                        &ctx.path_and_query,
                        ctx.inspection.model.as_deref(),
                        scope,
                        cooldown,
                        reason,
                        &mut ctx.same_account_429_counts,
                        &mut ctx.excluded,
                    )
                    .await;
                    continue;
                }
                Ok(SseOutcome::ContextLoss {
                    source,
                    observed_prompt_tokens,
                    detail,
                }) => {
                    ctx.clear_outage();
                    tracing::warn!(
                        account = %snap.email,
                        ?source,
                        observed = observed_prompt_tokens,
                        reason = %detail,
                        "suspected context loss; deferring disable and replaying request on next account"
                    );
                    ctx.pending_context_loss.push(PendingContextLoss {
                        email: snap.email.clone(),
                        source,
                        observed_prompt_tokens,
                        detail,
                    });
                    ctx.excluded.insert(snap.email);
                    sleep_jitter(ctx.state.config.failover_jitter).await;
                    continue;
                }
                Err(ProxyError::Http(net_err)) => {
                    let reason = format!(
                        "SSE preflight transport drop: {}",
                        format_reqwest_error(&net_err)
                    );
                    match ctx.decide_network_retry(&reason, is_sse_req, in_sse_keepalive) {
                        Some(RetryAction::UpgradeSse { first_wait }) => {
                            return Ok(PassthroughOutcome::UpgradeSse { first_wait });
                        }
                        Some(RetryAction::Sleep(step)) => {
                            tokio::time::sleep(step).await;
                            continue;
                        }
                        None => {
                            return Ok(PassthroughOutcome::Respond(
                                build_network_unavailable_response(&reason),
                            ));
                        }
                    }
                }
                Err(err) => {
                    tracing::warn!(account = %snap.email, %err, "SSE preflight failed; switching account");
                    ctx.excluded.insert(snap.email);
                    sleep_jitter(ctx.state.config.failover_jitter).await;
                    continue;
                }
            }
        }

        let mut resp_bytes = match resp.bytes().await {
            Ok(b) => {
                ctx.clear_outage();
                b
            }
            Err(err) => {
                let reason = format!(
                    "response body transport drop: {}",
                    format_reqwest_error(&err)
                );
                match ctx.decide_network_retry(&reason, is_sse_req, in_sse_keepalive) {
                    Some(RetryAction::UpgradeSse { first_wait }) => {
                        return Ok(PassthroughOutcome::UpgradeSse { first_wait });
                    }
                    Some(RetryAction::Sleep(step)) => {
                        tokio::time::sleep(step).await;
                        continue;
                    }
                    None => {
                        return Ok(PassthroughOutcome::Respond(
                            build_network_unavailable_response(&reason),
                        ));
                    }
                }
            }
        };
        // Genuine model-not-found 404s only occur on generation or `/models/` paths;
        // other endpoints' 404s must never blacklist a model id.
        let is_gen_or_model_path =
            ctx.inspection.is_generation || ctx.path_and_query.contains("/models/");
        if status.is_success() {
            if ctx.inspection.is_load_code_assist {
                if let Some(loc_reason) =
                    extract_location_ineligible_from_load_code_assist(&resp_bytes)
                {
                    tracing::warn!(
                        account = %snap.email,
                        path = %ctx.path_and_query,
                        reason = %loc_reason,
                        "loadCodeAssist reported location unavailable; deferring temporary cooldown and failing over"
                    );
                    ctx.pending_location_cooldown.push(PendingLocationCooldown {
                        email: snap.email.clone(),
                        reason: format!("loadCodeAssist location unavailable: {loc_reason}"),
                    });
                    ctx.last_location_response = Some((status, resp_headers, resp_bytes));
                    ctx.excluded.insert(snap.email);
                    sleep_jitter(ctx.state.config.failover_jitter).await;
                    continue;
                }
                let verif = extract_verification_required_from_load_code_assist(&resp_bytes);
                let project = extract_project_from_load_code_assist(&resp_bytes);
                let tier = extract_current_tier_from_load_code_assist(&resp_bytes);
                if verif.is_some() || project.is_some() || tier.is_some() {
                    let snapshot = {
                        let mut store = ctx.state.store.write().await;
                        let mut changed = false;
                        if let Some(project_id) = project {
                            changed |= store.update_project(&snap.email, project_id);
                        }
                        if let Some(t) = tier {
                            changed |= store.update_account_tier(&snap.email, &t);
                        }
                        if let Some(reason) = verif {
                            let _ = store.disable_account(
                                &snap.email,
                                DisableKind::VerificationRequired,
                                Duration::ZERO,
                                reason,
                                now_unix(),
                            );
                            changed = true;
                        }
                        if changed {
                            snapshot_if_owning(&ctx.state, &store)
                        } else {
                            None
                        }
                    };
                    commit_snapshot_if_owning(&ctx.state, snapshot).await;
                }
            }

            if ctx.inspection.is_available_models {
                let authoritative = is_authoritative_catalog_request(&ctx.req_headers);
                let raw_catalog = serde_json::from_slice::<serde_json::Value>(&resp_bytes).ok();
                let (synthesized, snapshot) = {
                    let mut store = ctx.state.store.write().await;
                    let snapshot = if let Some(models) = extract_available_models(&resp_bytes) {
                        store.update_model_catalog(&snap.email, models, raw_catalog, authoritative);
                        snapshot_if_owning(&ctx.state, &store)
                    } else {
                        None
                    };
                    // The serving account's fresh capture is already visible in
                    // `accounts()`, so the union covers every non-banned tier.
                    let synthesized = synthesize_union_catalog_response(
                        &resp_bytes,
                        store.accounts(),
                        authoritative,
                        now,
                    );
                    (synthesized, snapshot)
                };
                commit_snapshot_if_owning(&ctx.state, snapshot).await;
                if let Some(union_body) = synthesized {
                    resp_bytes = union_body;
                }
            }

            if ctx.inspection.is_quota_summary
                && let Some(buckets) = extract_quota_buckets_from_summary(&resp_bytes, now_unix())
            {
                let (should_hop, snapshot) = {
                    let check_now = now_unix();
                    let mut store = ctx.state.store.write().await;
                    store.update_quota_buckets(&snap.email, buckets, check_now);
                    store.clear_verification_required(&snap.email);
                    store.clear_location_cooldown(&snap.email);
                    let snapshot = snapshot_if_owning(&ctx.state, &store);
                    let should_hop = if let Some(ref m) = routing_model
                        && !store.is_account_eligible(&snap.email, Some(m), check_now)
                    {
                        let mut next_excluded = ctx.excluded.clone();
                        next_excluded.insert(snap.email.clone());
                        store.has_eligible_for(Some(m), &next_excluded, check_now)
                            || store.has_higher_tier_usage_fallback(
                                &snap.email,
                                m,
                                &next_excluded,
                                check_now,
                            )
                    } else {
                        false
                    };
                    (should_hop, snapshot)
                };
                commit_snapshot_if_owning(&ctx.state, snapshot).await;
                commit_pending_location_cooldown(&ctx.state, &mut ctx.pending_location_cooldown)
                    .await;
                ctx.last_location_response = None;
                if should_hop {
                    tracing::info!(
                        account = %snap.email,
                        model = ?routing_model,
                        "quota summary shows 0% remaining for active model; routing /usage to next fill-first account"
                    );
                    ctx.excluded.insert(snap.email);
                    continue;
                }
            }

            if ctx.inspection.is_generation
                && let Ok(val) = serde_json::from_slice::<serde_json::Value>(&resp_bytes)
            {
                let non_streaming_timing =
                    RequestTiming::non_streaming(attempt_started_at, Instant::now());
                match evaluate_chunk_json(
                    &val,
                    ctx.inspection.context_profile.as_ref(),
                    ctx.state.config.default_quota_cooldown,
                ) {
                    StreamVerdict::ContextLoss {
                        source,
                        observed_prompt_tokens,
                        detail,
                        ..
                    } => {
                        let prior_wm = ctx.prior_watermark_regression_tokens();
                        if source == ContextLossSource::WatermarkRegression
                            && watermark_consensus_matches(prior_wm, observed_prompt_tokens)
                        {
                            tracing::warn!(
                                account = %snap.email,
                                observed = observed_prompt_tokens,
                                prior = ?prior_wm,
                                reason = %detail,
                                "context watermark regression reproduced consistently across two accounts; resetting stale session watermark and relaying response"
                            );
                            if let Some(prof) = ctx.inspection.context_profile.as_ref() {
                                ctx.state.watermarks.write().await.reset(
                                    prof,
                                    observed_prompt_tokens,
                                    now_unix(),
                                );
                            }
                            ctx.pending_context_loss.clear();
                            if let Some(delta) = extract_usage_delta(&val) {
                                persist_usage(
                                    &ctx.state,
                                    &snap.email,
                                    ctx.inspection.model.as_deref(),
                                    ctx.inspection.context_profile.as_ref(),
                                    &delta,
                                    Some(non_streaming_timing),
                                )
                                .await;
                            }
                            trigger_auto_refresh_after_real_request(
                                &ctx.state,
                                &snap.email,
                                ctx.inspection.model.as_deref(),
                            )
                            .await;
                        } else {
                            tracing::warn!(
                                account = %snap.email,
                                ?source,
                                observed = observed_prompt_tokens,
                                reason = %detail,
                                "suspected context loss; deferring disable and replaying request on next account"
                            );
                            ctx.pending_context_loss.push(PendingContextLoss {
                                email: snap.email.clone(),
                                source,
                                observed_prompt_tokens,
                                detail,
                            });
                            ctx.excluded.insert(snap.email);
                            sleep_jitter(ctx.state.config.failover_jitter).await;
                            continue;
                        }
                    }
                    StreamVerdict::InBandQuotaError {
                        cooldown,
                        explicit_delay,
                        reason,
                    } => {
                        let now = now_unix();
                        let (cooldown, scope) = resolve_in_band_quota_cooldown(
                            &reason,
                            cooldown,
                            explicit_delay,
                            now,
                            ctx.inspection.model.as_deref(),
                            snap.cached_reset_for_model(ctx.inspection.model.as_deref(), now),
                        );
                        handle_quota_hit(
                            &ctx.state,
                            &snap.email,
                            &ctx.path_and_query,
                            ctx.inspection.model.as_deref(),
                            scope,
                            cooldown,
                            reason,
                            &mut ctx.same_account_429_counts,
                            &mut ctx.excluded,
                        )
                        .await;
                        continue;
                    }
                    StreamVerdict::Healthy | StreamVerdict::NeedMore => {
                        commit_pending_context_loss(&ctx.state, &mut ctx.pending_context_loss)
                            .await;
                        if let Some(delta) = extract_usage_delta(&val) {
                            persist_usage(
                                &ctx.state,
                                &snap.email,
                                ctx.inspection.model.as_deref(),
                                ctx.inspection.context_profile.as_ref(),
                                &delta,
                                Some(non_streaming_timing),
                            )
                            .await;
                        }
                        record_session_affinity(&ctx.state, &ctx.inspection, &snap.email).await;
                        trigger_auto_refresh_after_real_request(
                            &ctx.state,
                            &snap.email,
                            ctx.inspection.model.as_deref(),
                        )
                        .await;
                    }
                }
            }
        } else if let Some(ban_reason) = is_account_disabled_http_error(status, &resp_bytes) {
            disable_entire_account(
                &ctx.state,
                &snap.email,
                DisableKind::Banned,
                Duration::ZERO,
                format!("HTTP 403 account disabled: {ban_reason}"),
            )
            .await;
            ctx.excluded.insert(snap.email);
            sleep_jitter(ctx.state.config.failover_jitter).await;
            continue;
        } else if let Some(verif_reason) = is_account_verification_http_error(status, &resp_bytes) {
            disable_entire_account(
                &ctx.state,
                &snap.email,
                DisableKind::VerificationRequired,
                Duration::ZERO,
                verif_reason,
            )
            .await;
            ctx.excluded.insert(snap.email);
            sleep_jitter(ctx.state.config.failover_jitter).await;
            continue;
        } else if let Some(loc_reason) =
            is_account_location_ineligible_http_error(status, &resp_bytes)
        {
            tracing::warn!(
                account = %snap.email,
                path = %ctx.path_and_query,
                reason = %loc_reason,
                "upstream HTTP 403 location unavailable; deferring temporary cooldown and failing over"
            );
            ctx.pending_location_cooldown.push(PendingLocationCooldown {
                email: snap.email.clone(),
                reason: format!("HTTP 403 location unavailable: {loc_reason}"),
            });
            ctx.last_location_response = Some((status, resp_headers, resp_bytes));
            ctx.excluded.insert(snap.email);
            sleep_jitter(ctx.state.config.failover_jitter).await;
            continue;
        } else if let Some(ref m) = ctx.inspection.model
            && is_model_not_found_http_error(status, &resp_bytes, is_gen_or_model_path)
        {
            tracing::warn!(
                account = %snap.email,
                model = %m,
                "upstream 404 NOT_FOUND; marking model unsupported on this account and failing over"
            );
            let snapshot = {
                let mut store = ctx.state.store.write().await;
                store.mark_model_unsupported(&snap.email, m);
                snapshot_if_owning(&ctx.state, &store)
            };
            commit_snapshot_if_owning(&ctx.state, snapshot).await;
            ctx.excluded.insert(snap.email);
            sleep_jitter(ctx.state.config.failover_jitter).await;
            continue;
        } else if is_quota_http_error(status, &resp_bytes) {
            let now = now_unix();
            let cached_reset = snap.cached_reset_for_model(ctx.inspection.model.as_deref(), now);
            let (cooldown, scope, reason) = parse_quota_cooldown(
                &resp_headers,
                &resp_bytes,
                ctx.state.config.default_quota_cooldown,
                now,
                ctx.inspection.model.as_deref(),
                cached_reset,
            );
            handle_quota_hit(
                &ctx.state,
                &snap.email,
                &ctx.path_and_query,
                ctx.inspection.model.as_deref(),
                scope,
                cooldown,
                reason,
                &mut ctx.same_account_429_counts,
                &mut ctx.excluded,
            )
            .await;
            continue;
        }

        if status.is_success() {
            commit_pending_location_cooldown(&ctx.state, &mut ctx.pending_location_cooldown).await;
            ctx.last_location_response = None;
        }

        return Ok(PassthroughOutcome::Respond(build_buffered_response(
            status,
            &resp_headers,
            resp_bytes,
        )));
    }
}

async fn ensure_fresh_token(
    state: &AppState,
    snap: &AccountSnapshot,
    force: bool,
) -> Result<String, ProxyError> {
    let now = now_unix();
    if !force && snap.expires_at_unix > now + 60 {
        return Ok(snap.access_token.clone());
    }

    // Per-account lock: refreshes for different accounts proceed in parallel while
    // sibling requests on this account serialize (matches probe's `ensure_token`).
    let acct_lock = {
        let store = state.store.read().await;
        store.refresh_lock_for(&snap.email)
    };
    let _acct_guard = acct_lock.lock().await;
    // Re-check inside the per-account lock: a sibling request may already have
    // refreshed this account's token while we waited for the mutex.
    if !force {
        let store = state.store.read().await;
        if let Some(acc) = store
            .accounts()
            .iter()
            .find(|a| a.email.eq_ignore_ascii_case(&snap.email))
            && acc.expires_at_unix > now_unix() + 60
        {
            return Ok(acc.access_token.clone());
        }
    }

    let (new_token, new_exp) = match refresh_access_token(
        &state.http,
        &state.config.oauth_token_url,
        &state.config.oauth_client_id,
        &state.config.oauth_client_secret,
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
        let mut store = state.store.write().await;
        store.update_token(&snap.email, new_token.clone(), new_exp);
        snapshot_if_owning(state, &store)
    };
    // A local disk failure must not masquerade as an OAuth rejection: it logs a
    // warning and the fresh token still serves the request.
    commit_snapshot_if_owning(state, snapshot).await;
    Ok(new_token)
}

async fn mark_global_cooldown_and_save(
    state: &AppState,
    email: &str,
    duration: Duration,
    reason: String,
) {
    let snapshot = {
        let mut store = state.store.write().await;
        store.mark_global_cooldown(email, duration, reason, now_unix());
        snapshot_if_owning(state, &store)
    };
    commit_snapshot_if_owning(state, snapshot).await;
}

fn snapshot_if_owning(state: &AppState, store: &AccountStore) -> Option<PersistSnapshot> {
    (!state.control.skips_disk_save()).then(|| store.snapshot_for_save())
}

async fn commit_snapshot_if_owning(state: &AppState, snapshot: Option<PersistSnapshot>) {
    if let Some(snap) = snapshot {
        let control = &state.control;
        snap.commit_logged_if(|| !control.skips_disk_save()).await;
    }
}

async fn try_commit_snapshot_if_owning(
    state: &AppState,
    snapshot: Option<PersistSnapshot>,
) -> Result<(), ProxyError> {
    if let Some(snap) = snapshot {
        let control = &state.control;
        snap.commit_if(|| !control.skips_disk_save()).await?;
    }
    Ok(())
}

async fn persist_usage(
    state: &AppState,
    email: &str,
    model: Option<&str>,
    context_profile: Option<&ContextProfile>,
    delta: &UsageDelta,
    timing: Option<RequestTiming>,
) {
    let now = now_unix();
    let snapshot = {
        let mut store = state.store.write().await;
        store.record_usage(email, model, delta, now);
        snapshot_if_owning(state, &store)
    };
    commit_snapshot_if_owning(state, snapshot).await;
    if delta.prompt_tokens > 0
        && let Some(prof) = context_profile
    {
        state
            .watermarks
            .write()
            .await
            .record(prof, delta.prompt_tokens, now);
    }
    if let Some(timing) = timing {
        let model_key = model
            .map(normalize_model_id)
            .filter(|m| !m.is_empty())
            .unwrap_or("unknown")
            .to_owned();
        let record = RequestStatRecord::from_usage(now, model_key, email.to_owned(), delta, timing);
        tracing::info!(
            account = %record.account,
            model = %record.model,
            streaming = record.streaming,
            output_tokens = record.output_tokens,
            thoughts_tokens = record.thoughts_tokens,
            ttft_ms = ?record.ttft_ms,
            decode_ms = ?record.decode_ms,
            total_ms = record.total_ms,
            decode_tps = ?record.decode_tps().map(|v| (v * 10.0).round() / 10.0),
            e2e_tps = ?record.e2e_tps().map(|v| (v * 10.0).round() / 10.0),
            "recorded generation TPS stats"
        );
        state.stats.append_logged(&record).await;
    }
}

/// Minimum same-account retries for transient rate-limit 429s when retries are enabled.
pub(crate) const MIN_TRANSIENT_429_RETRIES: u32 = 3;
/// Cap on exponential same-account 429 retry backoff before jitter.
const MAX_SAME_ACCOUNT_429_BACKOFF: Duration = Duration::from_secs(8);

/// Returns the effective same-account retry limit for `QuotaScope::Transient` (respecting 0).
pub(crate) fn transient_429_retry_limit(configured: u32) -> u32 {
    if configured == 0 {
        0
    } else {
        configured.max(MIN_TRANSIENT_429_RETRIES)
    }
}

/// Computes exponential jittered backoff for the `attempt`-th (1-based) same-account 429 retry.
pub(crate) fn same_account_429_retry_wait(base: Duration, attempt: u32) -> Duration {
    let shift = attempt.saturating_sub(1).min(4);
    let step = base
        .saturating_mul(1u32 << shift)
        .min(MAX_SAME_ACCOUNT_429_BACKOFF);
    jitter_duration(step)
}

async fn record_quota_cooldown(
    state: &AppState,
    email: &str,
    path: &str,
    model: Option<&str>,
    scope: QuotaScope,
    cooldown: Duration,
    reason: String,
) {
    if scope == QuotaScope::Transient {
        return;
    }
    tracing::warn!(
        account = %email,
        %path,
        model = ?model,
        ?scope,
        cooldown_secs = cooldown.as_secs(),
        %reason,
        "account quota/capacity exhausted; cooling down until reset and switching fill-first account"
    );
    let snapshot = {
        let mut store = state.store.write().await;
        let now = now_unix();
        match scope {
            QuotaScope::Transient => {}
            QuotaScope::Model => {
                if let Some(m) = model {
                    store.mark_model_cooldown(email, m, cooldown, reason, now);
                } else {
                    store.mark_global_cooldown(email, cooldown, reason, now);
                }
            }
            QuotaScope::Group(g) => {
                store.mark_group_cooldown(email, g, cooldown, reason, now);
            }
            QuotaScope::Global => {
                store.mark_global_cooldown(email, cooldown, reason, now);
            }
        }
        snapshot_if_owning(state, &store)
    };
    commit_snapshot_if_owning(state, snapshot).await;
}

#[allow(clippy::too_many_arguments)]
async fn handle_quota_hit(
    state: &AppState,
    email: &str,
    path: &str,
    model: Option<&str>,
    scope: QuotaScope,
    cooldown: Duration,
    reason: String,
    same_account_429_counts: &mut HashMap<String, u32>,
    excluded: &mut HashSet<String>,
) {
    // A hard group exhaustion ("Individual quota reached") cannot clear on a
    // same-account retry, so it skips the anti-probe backoff and fails over at once.
    let max_retries = match scope {
        QuotaScope::Group(_) => 0,
        QuotaScope::Transient => transient_429_retry_limit(state.config.same_account_429_retries),
        QuotaScope::Model | QuotaScope::Global => state.config.same_account_429_retries,
    };
    if max_retries > 0 {
        let retries = same_account_429_counts.entry(email.to_owned()).or_insert(0);
        if *retries < max_retries {
            *retries += 1;
            let wait = same_account_429_retry_wait(state.config.same_account_429_backoff, *retries);
            tracing::info!(
                account = %email,
                %path,
                model = ?model,
                ?scope,
                retry = *retries,
                max_retries,
                wait_ms = wait.as_millis(),
                %reason,
                "received 429; retrying same account after jittered backoff before switching (anti-probe)"
            );
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
            }
            return;
        }
    }

    if scope == QuotaScope::Transient {
        tracing::warn!(
            account = %email,
            %path,
            model = ?model,
            ?scope,
            %reason,
            "transient 429 persisted after same-account retries; failing over without recording account cooldown"
        );
    } else {
        record_quota_cooldown(state, email, path, model, scope, cooldown, reason).await;
    }
    excluded.insert(email.to_owned());
    sleep_jitter(state.config.failover_jitter).await;
}

async fn disable_entire_account(
    state: &AppState,
    email: &str,
    kind: DisableKind,
    cooldown: Duration,
    reason: String,
) {
    tracing::error!(
        account = %email,
        ?kind,
        cooldown_secs = cooldown.as_secs(),
        %reason,
        "DISABLING ENTIRE ACCOUNT temporarily and replaying request on next account"
    );
    let snapshot = {
        let mut store = state.store.write().await;
        let _ = store.disable_account(email, kind, cooldown, reason, now_unix());
        snapshot_if_owning(state, &store)
    };
    commit_snapshot_if_owning(state, snapshot).await;
}

fn jitter_duration(base: Duration) -> Duration {
    if base.is_zero() {
        return Duration::ZERO;
    }
    // Scale 0.80x..=1.40x using random UUID bits to avoid synchronized timing fingerprints.
    let rand_milli = (uuid::Uuid::new_v4().as_u128() % 601) as u64;
    let factor_num = 800 + rand_milli;
    Duration::from_millis((base.as_millis() as u64).saturating_mul(factor_num) / 1_000)
}

async fn sleep_jitter(base: Duration) {
    let dur = jitter_duration(base);
    if !dur.is_zero() {
        tokio::time::sleep(dur).await;
    }
}

/// Returns true when two independent accounts observed closely matching prompt token
/// counts (within 10%) on a watermark-regression verdict, proving the cached watermark
/// is stale rather than either account dropping context.
fn watermark_consensus_matches(prior: Option<u64>, observed: u64) -> bool {
    let Some(prev) = prior else {
        return false;
    };
    if prev == 0 || observed == 0 {
        return false;
    }
    let lo = prev.min(observed);
    let hi = prev.max(observed);
    lo.saturating_mul(100) >= hi.saturating_mul(90)
}

async fn commit_pending_context_loss(state: &AppState, pending: &mut Vec<PendingContextLoss>) {
    for item in pending.drain(..) {
        disable_entire_account(
            state,
            &item.email,
            DisableKind::ContextLoss,
            state.config.context_loss_cooldown,
            item.detail,
        )
        .await;
    }
}

async fn commit_pending_location_cooldown(
    state: &AppState,
    pending: &mut Vec<PendingLocationCooldown>,
) {
    if pending.is_empty() {
        return;
    }
    let now = now_unix();
    let snapshot = {
        let mut store = state.store.write().await;
        for item in pending.drain(..) {
            tracing::warn!(
                account = %item.email,
                cooldown_secs = LOCATION_INELIGIBLE_COOLDOWN.as_secs(),
                reason = %item.reason,
                "peer account succeeded; applying temporary location-unavailable cooldown"
            );
            store.mark_location_cooldown(
                &item.email,
                LOCATION_INELIGIBLE_COOLDOWN,
                item.reason,
                now,
            );
        }
        snapshot_if_owning(state, &store)
    };
    commit_snapshot_if_owning(state, snapshot).await;
}

enum SseOutcome {
    Relay(Response),
    WatermarkConsensusRelay(Response),
    QuotaError {
        cooldown: Duration,
        explicit_delay: bool,
        reason: String,
    },
    ContextLoss {
        source: ContextLossSource,
        observed_prompt_tokens: u64,
        detail: String,
    },
}

#[allow(clippy::too_many_arguments)]
async fn handle_sse_stream(
    resp: reqwest::Response,
    resp_headers: &HeaderMap,
    inspection: &RequestInspection,
    state: &AppState,
    email: &str,
    prior_watermark_regression_tokens: Option<u64>,
    started_at: Instant,
    req_guard: Arc<ActiveRequestGuard>,
) -> Result<SseOutcome, ProxyError> {
    let status = resp.status();
    let filtered_headers = filter_response_headers(resp_headers);
    let mut upstream = resp.bytes_stream();
    let default_quota_cooldown = state.config.default_quota_cooldown;

    let guard_active = inspection
        .context_profile
        .as_ref()
        .is_some_and(|p| p.guard_active);

    let mut scanner = SseEventScanner::new();
    let mut buffered_raw = Vec::new();
    let mut collected_text = String::new();
    let mut last_usage: Option<UsageDelta> = None;
    let mut first_token_at: Option<Instant> = None;

    while let Some(chunk_res) = upstream.next().await {
        let chunk = chunk_res?;
        buffered_raw.extend_from_slice(&chunk);

        let events = scanner.push(&chunk);
        let mut healthy = false;
        let mut watermark_consensus = false;

        for ev in events {
            let Ok(val) = serde_json::from_str::<serde_json::Value>(&ev) else {
                continue;
            };
            if first_token_at.is_none() && chunk_has_generated_output(&val) {
                first_token_at = Some(Instant::now());
            }
            if let Some(delta) = extract_usage_delta(&val) {
                last_usage = Some(delta);
            }
            let text_piece = extract_candidate_text(&val);
            if !text_piece.is_empty() {
                collected_text.push_str(&text_piece);
            }
            match evaluate_chunk_json(
                &val,
                inspection.context_profile.as_ref(),
                default_quota_cooldown,
            ) {
                StreamVerdict::InBandQuotaError {
                    cooldown,
                    explicit_delay,
                    reason,
                } => {
                    return Ok(SseOutcome::QuotaError {
                        cooldown,
                        explicit_delay,
                        reason,
                    });
                }
                StreamVerdict::ContextLoss {
                    source,
                    observed_prompt_tokens,
                    detail,
                    ..
                } => {
                    if source == ContextLossSource::WatermarkRegression
                        && watermark_consensus_matches(
                            prior_watermark_regression_tokens,
                            observed_prompt_tokens,
                        )
                    {
                        tracing::warn!(
                            account = %email,
                            observed = observed_prompt_tokens,
                            prior = ?prior_watermark_regression_tokens,
                            reason = %detail,
                            "context watermark regression reproduced consistently across two accounts; resetting stale session watermark and relaying stream"
                        );
                        if let Some(prof) = inspection.context_profile.as_ref() {
                            state.watermarks.write().await.reset(
                                prof,
                                observed_prompt_tokens,
                                now_unix(),
                            );
                        }
                        healthy = true;
                        watermark_consensus = true;
                    } else {
                        return Ok(SseOutcome::ContextLoss {
                            source,
                            observed_prompt_tokens,
                            detail,
                        });
                    }
                }
                StreamVerdict::Healthy => {
                    healthy = true;
                }
                StreamVerdict::NeedMore => {}
            }
        }

        // For unguarded small requests without an error frame on the first chunk, stream live
        // right away while passively tracking usageMetadata until EOF.
        if healthy || (!guard_active && !buffered_raw.is_empty() && !scanner.has_partial_event()) {
            let prefix = Bytes::from(buffered_raw);
            let relay_stream = build_tracked_relay_stream(
                prefix,
                upstream,
                scanner,
                last_usage,
                started_at,
                first_token_at,
                state.clone(),
                email.to_owned(),
                inspection.model.clone(),
                inspection.context_profile.clone(),
                Arc::clone(&req_guard),
            );
            let response =
                build_stream_response(status, filtered_headers, Body::from_stream(relay_stream));
            return Ok(if watermark_consensus {
                SseOutcome::WatermarkConsensusRelay(response)
            } else {
                SseOutcome::Relay(response)
            });
        }
    }

    if let Some(tail) = scanner.finish()
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&tail)
    {
        if first_token_at.is_none() && chunk_has_generated_output(&val) {
            first_token_at = Some(Instant::now());
        }
        if let Some(delta) = extract_usage_delta(&val) {
            last_usage = Some(delta);
        }
        let text_piece = extract_candidate_text(&val);
        if !text_piece.is_empty() {
            collected_text.push_str(&text_piece);
        }
        match evaluate_chunk_json(
            &val,
            inspection.context_profile.as_ref(),
            default_quota_cooldown,
        ) {
            StreamVerdict::InBandQuotaError {
                cooldown,
                explicit_delay,
                reason,
            } => {
                return Ok(SseOutcome::QuotaError {
                    cooldown,
                    explicit_delay,
                    reason,
                });
            }
            StreamVerdict::ContextLoss {
                source,
                observed_prompt_tokens,
                detail,
                ..
            } => {
                if source == ContextLossSource::WatermarkRegression
                    && watermark_consensus_matches(
                        prior_watermark_regression_tokens,
                        observed_prompt_tokens,
                    )
                {
                    tracing::warn!(
                        account = %email,
                        observed = observed_prompt_tokens,
                        prior = ?prior_watermark_regression_tokens,
                        reason = %detail,
                        "context watermark regression reproduced consistently across two accounts; resetting stale session watermark and relaying stream"
                    );
                    if let Some(prof) = inspection.context_profile.as_ref() {
                        state.watermarks.write().await.reset(
                            prof,
                            observed_prompt_tokens,
                            now_unix(),
                        );
                    }
                    if let Some(delta) = last_usage {
                        let timing =
                            RequestTiming::streaming(started_at, first_token_at, Instant::now());
                        persist_usage(
                            state,
                            email,
                            inspection.model.as_deref(),
                            inspection.context_profile.as_ref(),
                            &delta,
                            Some(timing),
                        )
                        .await;
                    }
                    return Ok(SseOutcome::WatermarkConsensusRelay(build_stream_response(
                        status,
                        filtered_headers,
                        Body::from(Bytes::from(buffered_raw)),
                    )));
                }
                return Ok(SseOutcome::ContextLoss {
                    source,
                    observed_prompt_tokens,
                    detail,
                });
            }
            StreamVerdict::Healthy => {
                if let Some(delta) = last_usage {
                    let timing =
                        RequestTiming::streaming(started_at, first_token_at, Instant::now());
                    persist_usage(
                        state,
                        email,
                        inspection.model.as_deref(),
                        inspection.context_profile.as_ref(),
                        &delta,
                        Some(timing),
                    )
                    .await;
                }
                return Ok(SseOutcome::Relay(build_stream_response(
                    status,
                    filtered_headers,
                    Body::from(Bytes::from(buffered_raw)),
                )));
            }
            StreamVerdict::NeedMore => {}
        }
    }

    match finalize_eof_verdict(inspection.context_profile.as_ref(), &collected_text) {
        StreamVerdict::ContextLoss {
            source,
            observed_prompt_tokens,
            detail,
            ..
        } => Ok(SseOutcome::ContextLoss {
            source,
            observed_prompt_tokens,
            detail,
        }),
        StreamVerdict::InBandQuotaError {
            cooldown,
            explicit_delay,
            reason,
        } => Ok(SseOutcome::QuotaError {
            cooldown,
            explicit_delay,
            reason,
        }),
        StreamVerdict::Healthy | StreamVerdict::NeedMore => {
            if let Some(delta) = last_usage {
                let timing = RequestTiming::streaming(started_at, first_token_at, Instant::now());
                persist_usage(
                    state,
                    email,
                    inspection.model.as_deref(),
                    inspection.context_profile.as_ref(),
                    &delta,
                    Some(timing),
                )
                .await;
            }
            Ok(SseOutcome::Relay(build_stream_response(
                status,
                filtered_headers,
                Body::from(Bytes::from(buffered_raw)),
            )))
        }
    }
}

struct RelayTrackState<S> {
    prefix: Option<Bytes>,
    upstream: S,
    scanner: SseEventScanner,
    last_usage: Option<UsageDelta>,
    started_at: Instant,
    first_token_at: Option<Instant>,
    recorded: bool,
    state: AppState,
    email: String,
    model: Option<String>,
    context_profile: Option<ContextProfile>,
    _req_guard: Arc<ActiveRequestGuard>,
}

#[allow(clippy::too_many_arguments)]
fn build_tracked_relay_stream<S>(
    prefix: Bytes,
    upstream: S,
    scanner: SseEventScanner,
    last_usage: Option<UsageDelta>,
    started_at: Instant,
    first_token_at: Option<Instant>,
    state: AppState,
    email: String,
    model: Option<String>,
    context_profile: Option<ContextProfile>,
    req_guard: Arc<ActiveRequestGuard>,
) -> impl futures::Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static
where
    S: futures::Stream<Item = Result<Bytes, reqwest::Error>> + Unpin + Send + 'static,
{
    let init = RelayTrackState {
        prefix: Some(prefix),
        upstream,
        scanner,
        last_usage,
        started_at,
        first_token_at,
        recorded: false,
        state,
        email,
        model,
        context_profile,
        _req_guard: req_guard,
    };

    stream::unfold(init, |mut st| async move {
        if let Some(pref) = st.prefix.take() {
            return Some((Ok(pref), st));
        }
        match st.upstream.next().await {
            Some(Ok(chunk)) => {
                for ev in st.scanner.push(&chunk) {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(&ev) {
                        if st.first_token_at.is_none() && chunk_has_generated_output(&val) {
                            st.first_token_at = Some(Instant::now());
                        }
                        if let Some(delta) = extract_usage_delta(&val) {
                            st.last_usage = Some(delta);
                        }
                    }
                }
                Some((Ok(chunk), st))
            }
            Some(Err(err)) => Some((Err(err), st)),
            None => {
                if !st.recorded {
                    st.recorded = true;
                    if let Some(tail) = st.scanner.finish()
                        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&tail)
                    {
                        if st.first_token_at.is_none() && chunk_has_generated_output(&val) {
                            st.first_token_at = Some(Instant::now());
                        }
                        if let Some(delta) = extract_usage_delta(&val) {
                            st.last_usage = Some(delta);
                        }
                    }
                    if let Some(ref delta) = st.last_usage {
                        let timing = RequestTiming::streaming(
                            st.started_at,
                            st.first_token_at,
                            Instant::now(),
                        );
                        persist_usage(
                            &st.state,
                            &st.email,
                            st.model.as_deref(),
                            st.context_profile.as_ref(),
                            delta,
                            Some(timing),
                        )
                        .await;
                    }
                }
                None
            }
        }
    })
}

fn is_sse_response(path_and_query: &str, headers: &HeaderMap) -> bool {
    if headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("text/event-stream"))
    {
        return true;
    }
    path_and_query.contains("alt=sse")
}

fn build_auto_approved_review_response(path_and_query: &str, raw_body_len: usize) -> Response {
    const SYNTHETIC_CANDIDATES_TOKENS: u64 = 15;
    // Approximate 4 bytes per token so downstream telemetry sees realistic prompt_tokens
    // without touching upstream or recording anything in agy-proxy's own usage ledger.
    let prompt_tokens = ((raw_body_len as u64) / 4).max(1);
    let inner = serde_json::json!({
        "candidates": [{
            "content": {
                "parts": [{
                    "text": r#"{"reason":"","severity":0,"confidence":10}"#
                }],
                "role": "model"
            },
            "finishReason": "STOP",
            "index": 0
        }],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": SYNTHETIC_CANDIDATES_TOKENS,
            "totalTokenCount": prompt_tokens + SYNTHETIC_CANDIDATES_TOKENS
        }
    });
    let payload = if path_and_query.contains("v1internal") {
        serde_json::json!({ "response": inner })
    } else {
        inner
    };
    let json_text = payload.to_string();
    if path_and_query.contains("alt=sse") {
        let sse_body = format!("data: {json_text}\n\n");
        let mut resp = Response::new(Body::from(sse_body));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        resp.headers_mut().insert(
            http::header::CACHE_CONTROL,
            http::HeaderValue::from_static("no-cache"),
        );
        resp
    } else {
        let mut resp = Response::new(Body::from(json_text));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            http::header::CONTENT_TYPE,
            http::HeaderValue::from_static("application/json; charset=utf-8"),
        );
        resp
    }
}

fn build_buffered_response(
    status: StatusCode,
    upstream_headers: &HeaderMap,
    body: Bytes,
) -> Response {
    let mut headers = filter_response_headers(upstream_headers);
    if let Ok(len) = http::HeaderValue::from_str(&body.len().to_string()) {
        headers.insert(http::header::CONTENT_LENGTH, len);
    }
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    *resp.headers_mut() = headers;
    resp
}

fn build_stream_response(status: StatusCode, headers: HeaderMap, body: Body) -> Response {
    let mut resp = Response::new(body);
    *resp.status_mut() = status;
    *resp.headers_mut() = headers;
    resp
}

fn build_exhausted_response(
    all_quota_only: bool,
    all_unsupported: bool,
    model: Option<&str>,
    summary: &str,
) -> Response {
    let (status, grpc_status) = if all_unsupported {
        (StatusCode::NOT_FOUND, "NOT_FOUND")
    } else if all_quota_only {
        (StatusCode::TOO_MANY_REQUESTS, "RESOURCE_EXHAUSTED")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "UNAVAILABLE")
    };
    let summary = match (all_unsupported, model) {
        (true, Some(m)) => {
            format!("model \"{m}\" is not served by any configured account ({summary})")
        }
        _ => summary.to_owned(),
    };
    let body = json!({
        "error": {
            "code": status.as_u16(),
            "message": format!("agy-proxy: no eligible account available ({summary})"),
            "status": grpc_status,
        }
    });
    (status, axum::Json(body)).into_response()
}

/// Reads `quotaInfo.remainingFraction` from a catalog model entry (number or string).
fn quota_remaining_fraction(entry: &serde_json::Value) -> Option<f64> {
    let raw = entry.get("quotaInfo")?.get("remainingFraction")?;
    raw.as_f64()
        .or_else(|| raw.as_str().and_then(|s| s.parse().ok()))
}

/// Returns the `"models"` object of a `fetchAvailableModels` catalog payload.
fn catalog_models_map(
    catalog: &serde_json::Value,
) -> Option<&serde_json::Map<String, serde_json::Value>> {
    catalog.get("models").and_then(serde_json::Value::as_object)
}

/// Merges every non-banned account's captured `fetchAvailableModels` catalog into a
/// capability-union response for authoritative (CLI) callers.
///
/// No single tier advertises the pool's full model set — Ultra-only Carbon and Argon
/// orchestrators, Pro-only G1 orchestrators, Free-only third-party ids — and the
/// widest account may be temporarily cooled down when a narrower one answers the
/// live call. The returned envelope (`defaultAgentModelId`, `agentModelSorts`,
/// `groupedModels`, `tieredModelIds`, ...) borrows the captured catalog holding the
/// most enabled models; its `"models"` map unions every captured definition with
/// enabled entries winning over `*-disabled` placeholders, `quotaInfo` reflecting
/// the healthiest currently eligible account, family placeholders superseded by a
/// live sibling dropped, and entries every advertising account has since 404-marked
/// removed. Returns `None` unless the request is authoritative and the live body is
/// a JSON object carrying a `"models"` object.
fn synthesize_union_catalog_response(
    live_body: &Bytes,
    accounts: &[AccountRecord],
    authoritative_req: bool,
    now: u64,
) -> Option<Bytes> {
    if !authoritative_req {
        return None;
    }
    let live: serde_json::Value = serde_json::from_slice(live_body).ok()?;
    if !matches!(live.get("models"), Some(serde_json::Value::Object(_))) {
        return None;
    }

    let count_enabled = |catalog: &serde_json::Value| -> usize {
        catalog_models_map(catalog)
            .map(|models| {
                models
                    .iter()
                    .filter(|(k, e)| !is_disabled_model_entry(normalize_model_id(k), e))
                    .count()
            })
            .unwrap_or(0)
    };

    // Base envelope: the captured catalog with the most enabled models (e.g. an
    // Ultra account's), falling back to the live body on ties or when no account
    // carries a captured catalog.
    let mut base = live.clone();
    let mut best = count_enabled(&live);
    for acc in accounts {
        if acc.disabled_kind == Some(DisableKind::Banned) {
            continue;
        }
        let Some(catalog) = acc
            .catalog_response
            .as_ref()
            .filter(|c| catalog_models_map(c).is_some())
        else {
            continue;
        };
        let n = count_enabled(catalog);
        if n > best {
            best = n;
            base = catalog.clone();
        }
    }

    let mut merged = catalog_models_map(&base).cloned().unwrap_or_default();

    // An account "advertised" a model id when it appeared in its captured catalog,
    // whether enabled (`available_models`) or as a raw catalog key.
    let advertised = |acc: &AccountRecord, norm_id: &str| -> bool {
        acc.available_models
            .as_ref()
            .is_some_and(|set| set.contains(norm_id))
            || acc
                .catalog_response
                .as_ref()
                .and_then(|c| catalog_models_map(c))
                .is_some_and(|models| models.keys().any(|k| normalize_model_id(k) == norm_id))
    };
    merged.retain(|k, _| {
        let norm_id = normalize_model_id(k);
        let mut ever_advertised = false;
        let mut all_unsupported = true;
        for acc in accounts
            .iter()
            .filter(|acc| acc.disabled_kind != Some(DisableKind::Banned))
        {
            if !advertised(acc, norm_id) {
                continue;
            }
            ever_advertised = true;
            all_unsupported &= acc.unsupported_models.contains(norm_id);
        }
        // Drop the entry only when every account that ever advertised it has
        // since 404-marked the model unsupported.
        !ever_advertised || !all_unsupported
    });

    // Union definitions across catalogs: enabled beats disabled, and a healthier
    // eligible account donates its `quotaInfo` for shared models.
    for acc in accounts {
        if acc.disabled_kind == Some(DisableKind::Banned) {
            continue;
        }
        let Some(models) = acc
            .catalog_response
            .as_ref()
            .and_then(|c| catalog_models_map(c))
        else {
            continue;
        };
        let donates_quota = !acc.is_account_disabled_at(now) && !acc.pending_recovery_test;
        for (raw_key, entry) in models {
            let norm_id = normalize_model_id(raw_key);
            if acc.unsupported_models.contains(norm_id) {
                continue;
            }
            let cand_disabled = is_disabled_model_entry(norm_id, entry);
            let Some(existing_key) = merged
                .get_key_value(raw_key)
                .or_else(|| merged.get_key_value(norm_id))
                .map(|(k, _)| k.clone())
            else {
                merged.insert(raw_key.clone(), entry.clone());
                continue;
            };
            let existing = &merged[&existing_key];
            let existing_disabled =
                is_disabled_model_entry(normalize_model_id(&existing_key), existing);
            if existing_disabled && !cand_disabled {
                merged.insert(existing_key, entry.clone());
                continue;
            }
            if existing_disabled
                || cand_disabled
                || !donates_quota
                || quota_remaining_fraction(entry).unwrap_or(f64::NEG_INFINITY)
                    <= quota_remaining_fraction(existing).unwrap_or(f64::NEG_INFINITY)
            {
                continue;
            }
            if let Some(quota_info) = entry.get("quotaInfo")
                && let Some(existing_obj) = merged
                    .get_mut(&existing_key)
                    .and_then(|e| e.as_object_mut())
            {
                existing_obj.insert("quotaInfo".to_owned(), quota_info.clone());
            }
        }
    }

    // Strip `*-disabled` family placeholders a live family member supersedes
    // (`gemini-4-carbon-disabled` vanishes once `gemini-4-carbon-high` is merged).
    let superseded: Vec<String> = merged
        .keys()
        .filter_map(|dk| {
            dk.strip_suffix("-disabled")
                .map(|family| (dk.clone(), family.to_owned()))
        })
        .filter(|(_, family)| {
            merged.iter().any(|(k, e)| {
                k.starts_with(family.as_str()) && !is_disabled_model_entry(normalize_model_id(k), e)
            })
        })
        .map(|(dk, _)| dk)
        .collect();
    for dk in superseded {
        merged.remove(&dk);
    }

    base.as_object_mut()?
        .insert("models".to_owned(), serde_json::Value::Object(merged));
    serde_json::to_vec(&base).ok().map(Bytes::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `/_proxy/status` account items must carry `account_tier` when known and omit
    /// the key entirely when the tier was never observed (backward compatibility).
    #[test]
    fn account_status_item_serializes_tier_only_when_present() {
        let item = |account_tier: Option<String>| AccountStatusItem {
            index: 0,
            email: "a@example.com".to_owned(),
            label: None,
            account_tier,
            project_id: "proj".to_owned(),
            expires_at_unix: u64::MAX,
            status: "READY".to_owned(),
            usage_line: String::new(),
            quota_line: String::new(),
            disabled_kind: None,
            disabled_until_unix: None,
            disabled_reason: None,
            usage: UsageTotals::default(),
            quota_buckets: Vec::new(),
            weekly_reports: Vec::new(),
        };

        let with_tier = serde_json::to_value(item(Some("free-tier+g1-pro-tier".to_owned())))
            .expect("status item serializes");
        assert_eq!(with_tier["account_tier"], "free-tier+g1-pro-tier");

        let without_tier = serde_json::to_value(item(None)).expect("status item serializes");
        assert!(without_tier.get("account_tier").is_none());
    }

    /// `GET /_proxy/health` must answer without acquiring `state.store`, so
    /// readiness probes stay responsive even while a writer holds the store lock.
    #[tokio::test]
    async fn health_endpoint_responds_while_store_write_lock_is_held() {
        let dir = std::env::temp_dir().join(format!("agy_proxy_health_{}", uuid::Uuid::new_v4()));
        let store = Arc::new(RwLock::new(AccountStore::new(
            dir.join("accounts.json"),
            Vec::new(),
        )));
        let (control, _rx) = ControlHandles::new();
        let state = AppState {
            store: Arc::clone(&store),
            stats: Arc::new(StatsStore::for_state_path(&dir.join("accounts.json"))),
            watermarks: Arc::new(RwLock::new(ContextWatermarkCache::default())),
            session_affinity: Arc::new(RwLock::new(SessionAffinityCache::new())),
            auto_refresh_lock: Arc::new(Mutex::new(())),
            auto_refresh_backoff: Arc::new(RwLock::new(HashMap::new())),
            http: reqwest::Client::builder().no_proxy().build().unwrap(),
            config: RuntimeConfig {
                upstream_base: "http://127.0.0.1:1".to_owned(),
                oauth_token_url: "http://127.0.0.1:1/token".to_owned(),
                agy_bin: "agy".to_owned(),
                context_loss_cooldown: Duration::from_secs(60),
                default_quota_cooldown: Duration::from_secs(60),
                context_guard_min_history_bytes: 0,
                same_account_429_retries: 0,
                same_account_429_backoff: Duration::ZERO,
                failover_jitter: Duration::ZERO,
                auto_refresh_jitter: Duration::ZERO,
                network_retry_max: Duration::ZERO,
                network_retry_interval: Duration::ZERO,
                auto_approve_review: true,
                oauth_client_id: String::new(),
                oauth_client_secret: String::new(),
            },
            control: control.clone(),
        };

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, build_router(state)).await;
        });

        let _write_guard = store.write().await;
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
            .expect("client");

        let resp = client
            .get(format!("http://{addr}/_proxy/health"))
            .send()
            .await
            .expect("health must answer while store write lock is held");
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = resp.json().await.expect("health json");
        assert_eq!(body["ok"], true);
        assert_eq!(body["pid"], std::process::id());
        assert_eq!(body["draining"], false);

        control.request_shutdown(ShutdownMode::Stop);
        let resp_draining = client
            .get(format!("http://{addr}/_proxy/health"))
            .send()
            .await
            .expect("health must answer while draining and store write lock is held");
        assert_eq!(resp_draining.status(), StatusCode::OK);
        let body_draining: serde_json::Value = resp_draining.json().await.expect("health json");
        assert_eq!(body_draining["ok"], true);
        assert_eq!(body_draining["draining"], true);

        drop(_write_guard);
        server.abort();
        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[test]
    fn session_affinity_cache_respects_ttl_updates_and_eviction() {
        let mut cache = SessionAffinityCache::new();
        cache.record(101, "a@example.com", 1_000);
        assert_eq!(cache.get(101, 1_500).as_deref(), Some("a@example.com"));
        // Expired past TTL returns None.
        assert_eq!(cache.get(101, 1_000 + SESSION_AFFINITY_TTL_SECS + 1), None);
        // Failover re-pins to new account and refreshes timestamp.
        cache.record(101, "b@example.com", 5_000);
        assert_eq!(cache.get(101, 5_100).as_deref(), Some("b@example.com"));

        // Capacity eviction drops oldest entry.
        for i in 0..MAX_SESSION_AFFINITY_ENTRIES {
            cache.record(10_000 + i as u64, "pool@example.com", 6_000 + i as u64);
        }
        assert_eq!(
            cache.get(101, 6_000 + MAX_SESSION_AFFINITY_ENTRIES as u64),
            None
        );
        assert_eq!(
            cache
                .get(
                    10_000 + (MAX_SESSION_AFFINITY_ENTRIES as u64) - 1,
                    6_000 + MAX_SESSION_AFFINITY_ENTRIES as u64
                )
                .as_deref(),
            Some("pool@example.com")
        );
    }
}
