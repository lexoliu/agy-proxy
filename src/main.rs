use std::collections::HashMap;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, RwLock, watch};
use tracing_subscriber::EnvFilter;

use agy_proxy::config::{
    AutoRefreshAction, Cli, Command, GOOGLE_TOKEN_URL, RuntimeConfig, detect_process_supervisor,
    resolve_agy_bin, resolve_state_path,
};
use agy_proxy::detector::ContextWatermarkCache;
use agy_proxy::error::ProxyError;
use agy_proxy::oauth;
use agy_proxy::pricing::{
    WeeklyBucketReport, WeeklyEstimateKind, format_accounts_weekly_usd_summary, format_usd,
};
use agy_proxy::probe::{
    AccountProbeReport, AccountWarmupReport, PROBE_HTTP_TIMEOUT, probe_and_update_account,
    refresh_all_quotas,
};
use agy_proxy::proxy::{
    AppState, ControlHandles, SessionAffinityCache, ShutdownMode, build_router,
    run_auto_refresh_sweep, run_recovery_verifier_once,
};
use agy_proxy::stats::{MetricSummary, StatsQuery, StatsReport, StatsStore};
use agy_proxy::store::{
    AccountStore, AutoRefreshConfig, DisableKind, FiveHourWindowState, QuotaBucket, TokenCounters,
    UsageTotals, format_account_meta_line, format_compact_tokens, format_duration_compact,
    format_quota_bar, format_tier_label, is_weekly_bucket, now_unix,
};

const RECOVERY_POLL_INTERVAL: Duration = Duration::from_secs(60);
const RECOVERY_INITIAL_DELAY: Duration = Duration::from_secs(5);
const REBIND_WAIT_ENV: &str = "AGY_PROXY_REBIND_WAIT_MS";

#[tokio::main]
async fn main() {
    init_tracing();
    if let Err(err) = run().await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn init_tracing() {
    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("agy_proxy=info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
}

async fn run() -> Result<(), ProxyError> {
    let cli = Cli::parse();
    let state_path = resolve_state_path(cli.state);
    let state_display = state_path.display().to_string();
    let agy_bin = resolve_agy_bin(cli.agy_bin);
    let (oauth_client_id, oauth_client_secret) = RuntimeConfig::oauth_credentials_from_env();
    let http = build_http_client()?;

    match cli.command {
        Command::Serve {
            listen,
            context_loss_cooldown_secs,
            default_quota_cooldown_secs,
            context_guard_min_history_bytes,
            same_account_429_retries,
            same_account_429_backoff_ms,
            failover_jitter_ms,
            network_retry_max_secs,
            network_retry_interval_ms,
            shutdown_grace_secs,
            supervised,
            auto_refresh,
            auto_refresh_jitter_ms,
            auto_approve_review,
        } => {
            let supervised = detect_process_supervisor(supervised);
            let mut store = AccountStore::load(state_path).await?;
            if let Some(enabled) = auto_refresh {
                store.update_auto_refresh(Some(enabled), None, None, None)?;
                store.save().await?;
            }
            let count = store.accounts().len();
            let auto_refresh_enabled = store.auto_refresh().enabled;
            let config = RuntimeConfig {
                upstream_base: cli.upstream,
                oauth_token_url: GOOGLE_TOKEN_URL.to_owned(),
                agy_bin,
                context_loss_cooldown: Duration::from_secs(context_loss_cooldown_secs),
                default_quota_cooldown: Duration::from_secs(default_quota_cooldown_secs),
                context_guard_min_history_bytes,
                same_account_429_retries,
                same_account_429_backoff: Duration::from_millis(same_account_429_backoff_ms),
                failover_jitter: Duration::from_millis(failover_jitter_ms),
                auto_refresh_jitter: Duration::from_millis(auto_refresh_jitter_ms),
                network_retry_max: Duration::from_secs(network_retry_max_secs),
                network_retry_interval: Duration::from_millis(network_retry_interval_ms),
                auto_approve_review,
                oauth_client_id,
                oauth_client_secret,
            };

            let listener = bind_with_restart_retry(listen).await?;
            tracing::info!(
                pid = std::process::id(),
                %listen,
                upstream = %config.upstream_base,
                agy_bin = %config.agy_bin,
                accounts = count,
                auto_refresh_5h = auto_refresh_enabled,
                auto_approve_review,
                supervised,
                state_path = %store.path().display(),
                "starting agy-proxy (set CLOUD_CODE_URL=http://{listen})"
            );

            let (control, shutdown_rx) = ControlHandles::new();
            let control = control.with_lifecycle(supervised, shutdown_grace_secs.max(1));
            let stats_store = Arc::new(StatsStore::for_state_path(store.path()));
            let app_state = AppState {
                store: Arc::new(RwLock::new(store)),
                stats: stats_store,
                watermarks: Arc::new(RwLock::new(ContextWatermarkCache::new())),
                session_affinity: Arc::new(RwLock::new(SessionAffinityCache::new())),
                auto_refresh_lock: Arc::new(Mutex::new(())),
                auto_refresh_backoff: Arc::new(RwLock::new(HashMap::new())),
                http,
                config,
                control: control.clone(),
            };

            let recovery_state = app_state.clone();
            let mut recovery_rx = shutdown_rx.clone();
            tokio::spawn(async move {
                let initial = tokio::time::sleep(RECOVERY_INITIAL_DELAY);
                tokio::pin!(initial);
                tokio::select! {
                    _ = &mut initial => {}
                    _ = wait_for_shutdown_signal(&mut recovery_rx) => return,
                }
                loop {
                    run_recovery_verifier_once(&recovery_state).await;
                    let tick = tokio::time::sleep(RECOVERY_POLL_INTERVAL);
                    tokio::pin!(tick);
                    tokio::select! {
                        _ = &mut tick => {}
                        _ = wait_for_shutdown_signal(&mut recovery_rx) => break,
                    }
                }
            });

            run_serve_with_graceful_shutdown(
                listener,
                app_state,
                shutdown_rx,
                Duration::from_secs(shutdown_grace_secs.max(1)),
            )
            .await?;
        }

        Command::Login {
            label,
            no_browser,
            proxy_url,
        } => {
            let record = oauth::login_interactive(
                &http,
                &oauth_client_id,
                &oauth_client_secret,
                label,
                no_browser,
            )
            .await?;
            let base = proxy_url.trim_end_matches('/');
            let upsert_url = format!("{base}/_proxy/accounts/upsert");
            if let Some(v) = send_live_control_json(
                http.post(&upsert_url)
                    .json(&record)
                    .timeout(Duration::from_secs(5)),
            )
            .await?
            {
                let idx = v.get("index").and_then(|x| x.as_u64()).unwrap_or(0);
                let email = v
                    .get("email")
                    .and_then(|x| x.as_str())
                    .unwrap_or(&record.email);
                let project_id = v
                    .get("project_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or(&record.project_id);
                let saved = v
                    .get("state_path")
                    .and_then(|x| x.as_str())
                    .unwrap_or(&state_display);
                println!(
                    "Logged in account [{idx}] {email} (project={project_id}), added to live proxy ({saved})"
                );
                return Ok(());
            }

            // `Ok(None)`: connection refused, so no live proxy owns `accounts.json`.
            let mut store = AccountStore::load(state_path).await?;
            let email = record.email.clone();
            let project_id = record.project_id.clone();
            let idx = store.upsert_account(record);
            store.save().await?;
            println!(
                "Logged in account [{idx}] {email} (project={project_id}), saved to {}",
                store.path().display()
            );
        }

        Command::Accounts { proxy_url, cached } => {
            let (items, auto_refresh_cfg, warnings) = load_account_display_items(
                &http,
                &proxy_url,
                cached,
                state_path,
                cli.upstream,
                agy_bin,
                oauth_client_id,
                oauth_client_secret,
            )
            .await?;
            for w in &warnings {
                eprintln!("warning: {w}");
            }
            if items.is_empty() {
                println!("No accounts configured in {state_display}. Run `agy-proxy login`.");
                return Ok(());
            }
            print_accounts_view(&items, auto_refresh_cfg.as_ref(), now_unix());
        }

        Command::Usage {
            target,
            proxy_url,
            cached,
            json,
        } => {
            let (items, _auto_refresh_cfg, warnings) = load_account_display_items(
                &http,
                &proxy_url,
                cached,
                state_path,
                cli.upstream,
                agy_bin,
                oauth_client_id,
                oauth_client_secret,
            )
            .await?;
            for w in &warnings {
                eprintln!("warning: {w}");
            }
            if items.is_empty() {
                println!("No accounts configured in {state_display}. Run `agy-proxy login`.");
                return Ok(());
            }
            let selected = select_display_items(&items, target.as_deref())?;
            if json {
                let rendered = serde_json::to_string_pretty(&selected)?;
                println!("{rendered}");
            } else {
                print_usage_breakdown_view(&selected, now_unix());
            }
        }

        Command::Stats {
            since,
            model,
            account,
            by_account,
            json,
            proxy_url,
        } => {
            let report = load_stats_report(
                &http, &proxy_url, state_path, since, model, account, by_account,
            )
            .await?;
            if json {
                let rendered = serde_json::to_string_pretty(&report)?;
                println!("{rendered}");
            } else {
                print_stats_report_view(&report);
            }
        }

        Command::Enable {
            target,
            keep_cooldowns,
            proxy_url,
        } => {
            let clear_cooldowns = !keep_cooldowns;
            let url = format!(
                "{}/_proxy/accounts/{}/enable?clear_cooldowns={}",
                proxy_url.trim_end_matches('/'),
                url::form_urlencoded::byte_serialize(target.as_bytes()).collect::<String>(),
                clear_cooldowns
            );
            if let Some(v) =
                send_live_control_json(http.post(&url).timeout(Duration::from_secs(3))).await?
            {
                println!("Enabled live account: {v}");
                return Ok(());
            }

            let mut store = AccountStore::load(state_path).await?;
            let email = store.enable_account(&target, clear_cooldowns)?;
            store.save().await?;
            println!("Enabled account {email} in {}", store.path().display());
        }

        Command::Disable {
            target,
            seconds,
            reason,
            proxy_url,
        } => {
            let url = format!(
                "{}/_proxy/accounts/{}/disable",
                proxy_url.trim_end_matches('/'),
                url::form_urlencoded::byte_serialize(target.as_bytes()).collect::<String>(),
            );
            let payload = serde_json::json!({ "seconds": seconds, "reason": reason });
            if let Some(v) = send_live_control_json(
                http.post(&url)
                    .json(&payload)
                    .timeout(Duration::from_secs(3)),
            )
            .await?
            {
                println!("Disabled live account: {v}");
                return Ok(());
            }

            let mut store = AccountStore::load(state_path).await?;
            let email = store.disable_account(
                &target,
                DisableKind::Manual,
                Duration::from_secs(seconds),
                reason,
                now_unix(),
            )?;
            store.save().await?;
            println!(
                "Disabled account {email} for {seconds}s in {}",
                store.path().display()
            );
        }

        Command::Promote { target, proxy_url } => {
            let base = proxy_url.trim_end_matches('/');
            let url = format!(
                "{base}/_proxy/accounts/{}/promote",
                url::form_urlencoded::byte_serialize(target.as_bytes()).collect::<String>(),
            );
            if let Some(v) =
                send_live_control_json(http.post(&url).timeout(Duration::from_secs(3))).await?
            {
                println!("Promoted live account to priority [0]: {v}");
                return Ok(());
            }

            let mut store = AccountStore::load(state_path).await?;
            let email = store.promote_account(&target)?;
            store.save().await?;
            println!(
                "Promoted {email} to priority [0] in {}",
                store.path().display()
            );
        }

        Command::Remove { target, proxy_url } => {
            let base = proxy_url.trim_end_matches('/');
            let url = format!(
                "{base}/_proxy/accounts/{}/remove",
                url::form_urlencoded::byte_serialize(target.as_bytes()).collect::<String>(),
            );
            if let Some(v) =
                send_live_control_json(http.post(&url).timeout(Duration::from_secs(3))).await?
            {
                println!("Removed live account: {v}");
                return Ok(());
            }

            let mut store = AccountStore::load(state_path).await?;
            let email = store.remove_account(&target)?;
            store.save().await?;
            println!("Removed {email} from {}", store.path().display());
        }

        Command::Restart { proxy_url } => {
            let base = proxy_url.trim_end_matches('/');
            let restart_url = format!("{base}/_proxy/restart");
            let health_url = format!("{base}/_proxy/health");
            let resp = http
                .post(&restart_url)
                .timeout(Duration::from_secs(5))
                .send()
                .await?;
            if !resp.status().is_success() {
                let code = resp.status();
                let msg = resp.text().await.unwrap_or_default();
                return Err(ProxyError::Control(format!(
                    "restart failed with HTTP {code}: {msg}"
                )));
            }
            let ack: serde_json::Value = resp.json().await?;
            let old_pid = ack.get("old_pid").and_then(|v| v.as_u64()).unwrap_or(0);
            let draining_reqs = ack
                .get("draining_requests")
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            let grace_secs = ack.get("grace_secs").and_then(|v| v.as_u64()).unwrap_or(30);
            let supervised = ack
                .get("supervised")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            // An idle process relaunches quickly — 15s covers launchd's default 10s
            // ThrottleInterval for jobs that ran under 10s. A draining process can
            // hold the listener for its full shutdown grace before the replacement
            // binds and answers `/_proxy/health`.
            let readiness_budget = if draining_reqs == 0 {
                Duration::from_secs(15)
            } else {
                Duration::from_secs(grace_secs.saturating_add(15))
            };
            let deadline = Instant::now() + readiness_budget;
            let mut new_pid = None;
            while Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(50)).await;
                if let Ok(r) = http
                    .get(&health_url)
                    .timeout(Duration::from_secs(2))
                    .send()
                    .await
                    && r.status().is_success()
                    && let Ok(v) = r.json::<serde_json::Value>().await
                    && let Some(pid) = v.get("pid").and_then(|x| x.as_u64())
                    && pid != old_pid
                {
                    new_pid = Some(pid);
                    break;
                }
            }
            match new_pid {
                Some(pid) => println!(
                    "Restarted agy-proxy gracefully on {base} (old_pid={old_pid} -> new_pid={pid}, draining_old_requests={draining_reqs}, supervised={supervised})"
                ),
                None => {
                    return Err(ProxyError::Control(format!(
                        "triggered restart on old_pid={old_pid}, but replacement did not answer on {health_url} within {}s (supervised={supervised})",
                        readiness_budget.as_secs()
                    )));
                }
            }
        }

        Command::Test {
            target,
            model,
            quick,
            proxy_url,
        } => {
            let url = format!(
                "{}/_proxy/accounts/{}/test",
                proxy_url.trim_end_matches('/'),
                url::form_urlencoded::byte_serialize(target.as_bytes()).collect::<String>(),
            );
            let payload = serde_json::json!({ "model": model, "quick": quick });
            let live_report: Option<AccountProbeReport> =
                match send_live_control_json(
                    http.post(&url).json(&payload).timeout(PROBE_HTTP_TIMEOUT),
                )
                .await?
                {
                    Some(v) => Some(serde_json::from_value(v).map_err(|e| {
                        ProxyError::Control(format!("invalid probe report JSON: {e}"))
                    })?),
                    None => None,
                };

            let report: AccountProbeReport = if let Some(r) = live_report {
                r
            } else {
                let store = Arc::new(RwLock::new(AccountStore::load(state_path).await?));
                let cfg = offline_runtime_config(
                    cli.upstream,
                    agy_bin,
                    oauth_client_id,
                    oauth_client_secret,
                );
                probe_and_update_account(
                    store,
                    http.clone(),
                    &cfg,
                    &target,
                    model.as_deref(),
                    quick,
                    true,
                )
                .await?
            };

            print_probe_report(&report);
            if !report.healthy {
                std::process::exit(2);
            }
        }

        Command::AutoRefresh { action, proxy_url } => {
            let base = proxy_url.trim_end_matches('/');
            match action {
                AutoRefreshAction::On {
                    groups,
                    gemini_model,
                    third_party_model,
                } => {
                    let parsed_groups = groups
                        .as_deref()
                        .map(AutoRefreshConfig::parse_groups_spec)
                        .transpose()?;
                    apply_auto_refresh_update(
                        &http,
                        base,
                        state_path,
                        Some(true),
                        parsed_groups,
                        gemini_model,
                        third_party_model,
                    )
                    .await?;
                }
                AutoRefreshAction::Off => {
                    apply_auto_refresh_update(
                        &http,
                        base,
                        state_path,
                        Some(false),
                        None,
                        None,
                        None,
                    )
                    .await?;
                }
                AutoRefreshAction::Set {
                    groups,
                    gemini_model,
                    third_party_model,
                } => {
                    let parsed_groups = groups
                        .as_deref()
                        .map(AutoRefreshConfig::parse_groups_spec)
                        .transpose()?;
                    apply_auto_refresh_update(
                        &http,
                        base,
                        state_path,
                        None,
                        parsed_groups,
                        gemini_model,
                        third_party_model,
                    )
                    .await?;
                }
                AutoRefreshAction::Status => {
                    let url = format!("{base}/_proxy/auto-refresh");
                    let live = match send_live_control_json(
                        http.get(&url).timeout(Duration::from_secs(3)),
                    )
                    .await?
                    {
                        Some(v) => Some(
                            serde_json::from_value::<AutoRefreshStatusResponse>(v).map_err(
                                |e| {
                                    ProxyError::InvalidHttp(format!(
                                        "invalid auto-refresh status JSON: {e}"
                                    ))
                                },
                            )?,
                        ),
                        None => None,
                    };
                    if let Some(status) = live {
                        print_auto_refresh_status(&status.config, &status.windows, now_unix());
                    } else {
                        let store = AccountStore::load(state_path).await?;
                        let now = now_unix();
                        let cfg = store.auto_refresh().clone();
                        let windows = build_local_auto_refresh_windows(&store, &cfg, now);
                        print_auto_refresh_status(&cfg, &windows, now);
                    }
                }
                AutoRefreshAction::Now {
                    groups,
                    gemini_model,
                    third_party_model,
                } => {
                    let parsed_groups = groups
                        .as_deref()
                        .map(AutoRefreshConfig::parse_groups_spec)
                        .transpose()?;
                    let url = format!("{base}/_proxy/auto-refresh/now");
                    let payload = serde_json::json!({
                        "groups": parsed_groups,
                        "gemini_model": gemini_model,
                        "third_party_model": third_party_model,
                    });
                    let live_reports: Option<Vec<AccountWarmupReport>> =
                        match send_live_control_json(
                            http.post(&url)
                                .json(&payload)
                                .timeout(Duration::from_secs(300)),
                        )
                        .await?
                        {
                            Some(v) => Some(
                                v.get("results")
                                    .cloned()
                                    .map(serde_json::from_value)
                                    .transpose()
                                    .map_err(|e| {
                                        ProxyError::InvalidHttp(format!("invalid warmup JSON: {e}"))
                                    })?
                                    .unwrap_or_default(),
                            ),
                            None => None,
                        };

                    let reports = if let Some(r) = live_reports {
                        r
                    } else {
                        let store = AccountStore::load(state_path).await?;
                        let mut effective = store.auto_refresh().clone();
                        if let Some(g) = parsed_groups {
                            effective.groups = g;
                        }
                        if let Some(m) = gemini_model {
                            let t = m.trim();
                            if t.is_empty() {
                                return Err(ProxyError::InvalidHttp(
                                    "gemini_model must not be empty".to_owned(),
                                ));
                            }
                            effective.gemini_model = t.to_owned();
                        }
                        if let Some(m) = third_party_model {
                            let t = m.trim();
                            if t.is_empty() {
                                return Err(ProxyError::InvalidHttp(
                                    "third_party_model must not be empty".to_owned(),
                                ));
                            }
                            effective.third_party_model = t.to_owned();
                        }
                        let cfg = offline_runtime_config(
                            cli.upstream,
                            agy_bin,
                            oauth_client_id,
                            oauth_client_secret,
                        );
                        let stats_store = Arc::new(StatsStore::for_state_path(store.path()));
                        let state = AppState {
                            store: Arc::new(RwLock::new(store)),
                            stats: stats_store,
                            watermarks: Arc::new(RwLock::new(ContextWatermarkCache::new())),
                            session_affinity: Arc::new(RwLock::new(SessionAffinityCache::new())),
                            auto_refresh_lock: Arc::new(Mutex::new(())),
                            auto_refresh_backoff: Arc::new(RwLock::new(HashMap::new())),
                            http: http.clone(),
                            config: cfg,
                            control: ControlHandles::default(),
                        };
                        run_auto_refresh_sweep(&state, Some(effective), false).await
                    };

                    print_warmup_reports(&reports, now_unix());
                }
            }
        }
    }

    Ok(())
}

#[derive(Debug, Deserialize)]
struct AutoRefreshStatusResponse {
    config: AutoRefreshConfig,
    #[serde(default)]
    windows: Vec<AutoRefreshWindowItem>,
}

#[derive(Debug, Deserialize)]
struct AutoRefreshWindowItem {
    index: usize,
    email: String,
    group: String,
    model: String,
    window: FiveHourWindowState,
}

fn build_local_auto_refresh_windows(
    store: &AccountStore,
    cfg: &AutoRefreshConfig,
    now: u64,
) -> Vec<AutoRefreshWindowItem> {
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
                windows.push(AutoRefreshWindowItem {
                    index,
                    email: acc.email.clone(),
                    group: group.clone(),
                    model,
                    window,
                });
            }
        }
    }
    windows
}

async fn apply_auto_refresh_update(
    http: &reqwest::Client,
    base: &str,
    state_path: std::path::PathBuf,
    enabled: Option<bool>,
    groups: Option<Vec<String>>,
    gemini_model: Option<String>,
    third_party_model: Option<String>,
) -> Result<(), ProxyError> {
    let url = format!("{base}/_proxy/auto-refresh");
    let payload = serde_json::json!({
        "enabled": enabled,
        "groups": groups,
        "gemini_model": gemini_model,
        "third_party_model": third_party_model,
    });
    if let Some(v) = send_live_control_json(
        http.post(&url)
            .json(&payload)
            .timeout(Duration::from_secs(3)),
    )
    .await?
    {
        let status: AutoRefreshStatusResponse = serde_json::from_value(v).map_err(|e| {
            ProxyError::InvalidHttp(format!("invalid auto-refresh status JSON: {e}"))
        })?;
        print_auto_refresh_status(&status.config, &status.windows, now_unix());
        return Ok(());
    }

    // `Ok(None)`: connection refused, so no live proxy owns `accounts.json`.
    let mut store = AccountStore::load(state_path).await?;
    let cfg = store.update_auto_refresh(enabled, groups, gemini_model, third_party_model)?;
    store.save().await?;
    let now = now_unix();
    let windows = build_local_auto_refresh_windows(&store, &cfg, now);
    print_auto_refresh_status(&cfg, &windows, now);
    Ok(())
}

fn format_auto_refresh_summary(cfg: &AutoRefreshConfig) -> String {
    let state = if cfg.enabled {
        "ON (on-request)"
    } else {
        "OFF"
    };
    let groups = cfg.groups.join(",");
    format!(
        "auto-refresh: {state} · groups={groups} · gemini={} · 3p={}",
        cfg.gemini_model, cfg.third_party_model
    )
}

fn print_auto_refresh_status(cfg: &AutoRefreshConfig, windows: &[AutoRefreshWindowItem], now: u64) {
    let s = AnsiStyle::detect();
    let summary = format_auto_refresh_summary(cfg);
    if cfg.enabled {
        println!("{}", s.paint("1;32", &summary));
    } else {
        println!("{}", s.dim(&summary));
    }
    if windows.is_empty() {
        return;
    }
    for w in windows {
        let state_str = match &w.window {
            FiveHourWindowState::Active { reset_at_unix } if *reset_at_unix > now => s.paint(
                "32",
                &format!(
                    "ACTIVE (resets in {})",
                    format_duration_compact(*reset_at_unix - now)
                ),
            ),
            FiveHourWindowState::Active { .. } => s.paint("33", "RESET_PASSED"),
            FiveHourWindowState::NeedsRefresh { .. } => {
                s.paint("36", "IDLE (will refresh on next request)")
            }
            FiveHourWindowState::Ineligible { reason: Some(r) } => {
                s.dim(&format!("INELIGIBLE ({r})"))
            }
            FiveHourWindowState::Ineligible { reason: None } => s.dim("INELIGIBLE"),
        };
        println!(
            "  [{}] {}  group={}  model={}  {state_str}",
            w.index, w.email, w.group, w.model
        );
    }
}

fn print_warmup_reports(reports: &[AccountWarmupReport], now: u64) {
    if reports.is_empty() {
        println!("No idle eligible accounts needed a quota refresh.");
        return;
    }
    for r in reports {
        let reset = r
            .reset_at_unix
            .filter(|&ts| ts > now)
            .map(|ts| format!("  resets_in={}", format_duration_compact(ts - now)))
            .unwrap_or_default();
        println!(
            "{:?}: {}  group={}  model={}  latency={}ms{reset}  ({})",
            r.verdict, r.email, r.group, r.model, r.latency_ms, r.detail
        );
    }
}

fn print_probe_report(r: &AccountProbeReport) {
    let verdict = if r.healthy { "PASS" } else { "FAIL" };
    println!(
        "{verdict}: {}  model={}  mode={}  latency={}ms  verdict={:?}",
        r.email, r.model, r.mode, r.latency_ms, r.verdict
    );
    println!(
        "    tokens: observed={:?}  cached={:?}  expected_min={:?}",
        r.observed_prompt_tokens, r.cached_tokens, r.expected_min_prompt_tokens
    );
    println!(
        "    world_knowledge: known={:?}  reactive_crate={}  author_github={}  tail_marker_ok={:?}  summary={}",
        r.world_knowledge_known,
        r.reactive_crate.as_deref().unwrap_or("-"),
        r.author_github.as_deref().unwrap_or("-"),
        r.tail_marker_matched,
        r.world_knowledge_summary.as_deref().unwrap_or("-")
    );
    println!("    status_after: {}", r.status_after);
    if !r.healthy {
        println!("    detail: {}", r.detail);
    }
}

/// Returns true only when `err` indicates no proxy is listening (`is_connect()`),
/// never on request timeouts or mid-response transport errors against a live server.
fn is_proxy_offline_error(err: &reqwest::Error) -> bool {
    err.is_connect()
}

/// Sends a control request to a live proxy and classifies the outcome:
/// `Ok(Some(json))` on 2xx, `Err(Control)` on any other status, `Ok(None)`
/// only when the connection was refused (no proxy listening — the offline disk
/// fallback is safe), and `Err(Http)` on timeouts/transport errors so CLI
/// commands never rewrite `accounts.json` behind a live-but-slow proxy.
async fn send_live_control_json(
    req: reqwest::RequestBuilder,
) -> Result<Option<serde_json::Value>, ProxyError> {
    match req.send().await {
        Ok(resp) if resp.status().is_success() => Ok(Some(resp.json().await?)),
        Ok(resp) => {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            Err(ProxyError::Control(format!(
                "live proxy returned HTTP {status}: {body}"
            )))
        }
        Err(err) if is_proxy_offline_error(&err) => Ok(None),
        Err(err) => Err(ProxyError::Http(err)),
    }
}

fn offline_runtime_config(
    upstream_base: String,
    agy_bin: String,
    oauth_client_id: String,
    oauth_client_secret: String,
) -> RuntimeConfig {
    RuntimeConfig {
        upstream_base,
        oauth_token_url: GOOGLE_TOKEN_URL.to_owned(),
        agy_bin,
        context_loss_cooldown: Duration::from_secs(21_600),
        default_quota_cooldown: Duration::from_secs(60),
        context_guard_min_history_bytes: 60_000,
        same_account_429_retries: 1,
        same_account_429_backoff: Duration::from_millis(1_500),
        failover_jitter: Duration::from_millis(800),
        auto_refresh_jitter: Duration::from_millis(3_000),
        network_retry_max: Duration::from_secs(1_800),
        network_retry_interval: Duration::from_millis(2_000),
        auto_approve_review: true,
        oauth_client_id,
        oauth_client_secret,
    }
}

#[allow(clippy::too_many_arguments)]
async fn load_account_display_items(
    http: &reqwest::Client,
    proxy_url: &str,
    cached: bool,
    state_path: std::path::PathBuf,
    upstream: String,
    agy_bin: String,
    oauth_client_id: String,
    oauth_client_secret: String,
) -> Result<
    (
        Vec<AccountDisplayItem>,
        Option<AutoRefreshConfig>,
        Vec<String>,
    ),
    ProxyError,
> {
    let base = proxy_url.trim_end_matches('/');
    let mut warnings: Vec<String> = Vec::new();
    let live_json: Option<serde_json::Value> = if cached {
        let status_url = format!("{base}/_proxy/status");
        send_live_control_json(http.get(&status_url).timeout(Duration::from_secs(2))).await?
    } else {
        let refresh_url = format!("{base}/_proxy/accounts/refresh");
        send_live_control_json(http.post(&refresh_url).timeout(Duration::from_secs(120))).await?
    };

    let (items, auto_refresh_cfg): (Vec<AccountDisplayItem>, Option<AutoRefreshConfig>) =
        if let Some(v) = live_json {
            if let Some(arr) = v.get("refresh_warnings").and_then(|w| w.as_array()) {
                warnings.extend(arr.iter().filter_map(|x| x.as_str().map(str::to_owned)));
            }
            let cfg = v
                .get("auto_refresh")
                .cloned()
                .and_then(|val| serde_json::from_value::<AutoRefreshConfig>(val).ok());
            let list = v
                .get("accounts")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .map_err(|e| ProxyError::Control(format!("invalid accounts JSON: {e}")))?
                .unwrap_or_default();
            (list, cfg)
        } else {
            let store = AccountStore::load(state_path).await?;
            let cfg = Some(store.auto_refresh().clone());
            let list = if !store.accounts().is_empty() && !cached {
                let store_arc = Arc::new(RwLock::new(store));
                let runtime_cfg =
                    offline_runtime_config(upstream, agy_bin, oauth_client_id, oauth_client_secret);
                warnings =
                    refresh_all_quotas(Arc::clone(&store_arc), http.clone(), &runtime_cfg, true)
                        .await;
                let guard = store_arc.read().await;
                AccountDisplayItem::from_store(&guard, now_unix())
            } else {
                AccountDisplayItem::from_store(&store, now_unix())
            };
            (list, cfg)
        };

    Ok((items, auto_refresh_cfg, warnings))
}

fn select_display_items(
    items: &[AccountDisplayItem],
    target: Option<&str>,
) -> Result<Vec<AccountDisplayItem>, ProxyError> {
    let Some(t) = target else {
        return Ok(items.to_vec());
    };
    if let Ok(idx) = t.parse::<usize>()
        && let Some(item) = items.iter().find(|i| i.index == idx)
    {
        return Ok(vec![item.clone()]);
    }
    items
        .iter()
        .find(|i| {
            i.email.eq_ignore_ascii_case(t)
                || i.label
                    .as_deref()
                    .is_some_and(|l| l.eq_ignore_ascii_case(t))
        })
        .cloned()
        .map(|i| vec![i])
        .ok_or_else(|| ProxyError::AccountNotFound(t.to_owned()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AccountDisplayItem {
    index: usize,
    email: String,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    account_tier: Option<String>,
    #[serde(default)]
    project_id: String,
    #[serde(default)]
    expires_at_unix: u64,
    status: String,
    #[serde(default)]
    usage: UsageTotals,
    #[serde(default)]
    quota_buckets: Vec<QuotaBucket>,
    #[serde(default)]
    weekly_reports: Vec<WeeklyBucketReport>,
}

impl AccountDisplayItem {
    fn from_store(store: &AccountStore, now: u64) -> Vec<Self> {
        let overrides = store.pricing_overrides();
        store
            .accounts()
            .iter()
            .enumerate()
            .map(|(index, acc)| Self {
                index,
                email: acc.email.clone(),
                label: acc.label.clone(),
                account_tier: acc.account_tier.clone(),
                project_id: acc.project_id.clone(),
                expires_at_unix: acc.expires_at_unix,
                status: acc.status_summary_at(now),
                usage: acc.usage.clone(),
                quota_buckets: acc.quota_buckets.clone(),
                weekly_reports: acc.weekly_bucket_reports(overrides),
            })
            .collect()
    }
}

struct AnsiStyle {
    color: bool,
}

impl AnsiStyle {
    fn detect() -> Self {
        let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        let force = std::env::var_os("FORCE_COLOR").is_some_and(|v| !v.is_empty());
        let color = force || (!no_color && std::io::stdout().is_terminal());
        Self { color }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }

    fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }
}

fn format_status_badge(status: &str, s: &AnsiStyle) -> String {
    let (icon, code) = if status == "READY" || status.starts_with("READY ") {
        ("●", "1;32")
    } else if status.starts_with("NEEDS_VERIFICATION") {
        ("🔐", "1;35")
    } else if status.starts_with("PENDING_RECOVERY_TEST") {
        ("↻", "1;36")
    } else if status.starts_with("QUOTA_COOLDOWN") || status.starts_with("GLOBAL_COOLDOWN") {
        ("⏳", "1;33")
    } else if status.starts_with("BANNED") {
        ("⛔", "1;31")
    } else if status.starts_with("ANOMALY") || status.starts_with("DISABLED") {
        ("⚠", "1;33")
    } else {
        ("•", "1")
    };
    s.paint(code, &format!("{icon} {status}"))
}

/// Renders a ` [TIER]` badge for the account header line, styled by tier; empty when unknown.
fn format_tier_badge(raw_tier: Option<&str>, s: &AnsiStyle) -> String {
    match raw_tier.and_then(format_tier_label) {
        None => String::new(),
        Some(label) => {
            let badge = match label.as_str() {
                "ULTRA" => s.paint("1;35", "[ULTRA]"),
                "ULTRA-LITE" => s.paint("35", "[ULTRA-LITE]"),
                "PRO" => s.paint("1;34", "[PRO]"),
                "FREE" => s.dim("[FREE]"),
                _ => s.paint("36", &format!("[{label}]")),
            };
            format!(" {badge}")
        }
    }
}

fn format_bucket_reset(bucket: &QuotaBucket, now: u64, depleted: bool, s: &AnsiStyle) -> String {
    match bucket.reset_at_unix {
        Some(ts) if ts > now && depleted => s.paint(
            "33",
            &format!("cooling down {}", format_duration_compact(ts - now)),
        ),
        Some(ts) if ts > now => s.dim(&format!("resets in {}", format_duration_compact(ts - now))),
        Some(_) => s.dim("reset passed"),
        None => s.dim("-"),
    }
}

fn format_styled_meta(item: &AccountDisplayItem, now: u64, s: &AnsiStyle) -> String {
    let raw = format_account_meta_line(
        &item.usage,
        &item.project_id,
        item.expires_at_unix,
        &item.quota_buckets,
        now,
    );
    let styled_parts: Vec<String> = raw
        .trim_start()
        .split(" · ")
        .map(|part| {
            let icon = if part.starts_with("reqs=") {
                "📊 "
            } else if part.starts_with("used ") {
                "🕒 "
            } else if part.starts_with("project=") {
                "📁 "
            } else if part.starts_with("token ") {
                "🔑 "
            } else if part.starts_with("probed ") {
                "⏱ "
            } else {
                ""
            };
            format!("{icon}{part}")
        })
        .collect();
    format!("  {}", s.dim(&styled_parts.join(" · ")))
}

fn format_bucket_bar_line(
    bucket: &QuotaBucket,
    bucket_width: usize,
    now: u64,
    usd_suffix: Option<&str>,
    s: &AnsiStyle,
) -> String {
    let frac = bucket.remaining_fraction.clamp(0.0, 1.0);
    let pct = frac * 100.0;
    let (icon, icon_code) = if bucket.bucket_id.starts_with("gemini") {
        ("✦", "36")
    } else {
        ("◈", "35")
    };
    let (bar_color, pct_color) = if frac >= 0.60 {
        ("32", "1;32")
    } else if frac >= 0.20 {
        ("33", "1;33")
    } else {
        ("31", "1;31")
    };
    let bar = format_quota_bar(frac);
    let split = bar.find('░').unwrap_or(bar.len());
    let (filled, empty) = bar.split_at(split);
    let bar_rendered = format!(
        "{}{}",
        if filled.is_empty() {
            String::new()
        } else {
            s.paint(bar_color, filled)
        },
        if empty.is_empty() {
            String::new()
        } else {
            s.paint("90", empty)
        },
    );
    let name = s.bold(&format!("{:<bucket_width$}", bucket.bucket_id));
    let reset = format_bucket_reset(bucket, now, frac <= 0.0, s);
    let suffix = usd_suffix
        .map(|text| format!("  {} {text}", s.dim("·")))
        .unwrap_or_default();
    format!(
        "  {} {name}  {bar_rendered} {}  {reset}{suffix}",
        s.paint(icon_code, icon),
        s.paint(pct_color, &format!("{pct:5.1}%")),
    )
}

fn format_styled_weekly_usd(report: &WeeklyBucketReport, s: &AnsiStyle) -> Option<String> {
    let raw = format_accounts_weekly_usd_summary(report)?;
    Some(match report.kind {
        WeeklyEstimateKind::ActualExhausted => s.paint("1;36", &raw),
        WeeklyEstimateKind::Extrapolated => s.paint("36", &raw),
        WeeklyEstimateKind::Pending | WeeklyEstimateKind::Empty => s.dim(&raw),
    })
}

fn render_accounts_view(
    items: &[AccountDisplayItem],
    auto_refresh: Option<&AutoRefreshConfig>,
    now: u64,
    s: &AnsiStyle,
) -> String {
    let mut lines = Vec::new();
    if let Some(cfg) = auto_refresh {
        let line = format_auto_refresh_summary(cfg);
        if cfg.enabled {
            lines.push(s.paint("32", &line));
        } else {
            lines.push(s.dim(&line));
        }
        lines.push(String::new());
    }
    let bucket_width = items
        .iter()
        .flat_map(|item| item.quota_buckets.iter())
        .map(|b| b.bucket_id.len())
        .max()
        .unwrap_or(13)
        .max(13);

    for (pos, item) in items.iter().enumerate() {
        if pos > 0 {
            lines.push(String::new());
        }
        let idx_tag = s.paint("36", &format!("[{}]", item.index));
        let email = s.bold(&item.email);
        let label = item
            .label
            .as_deref()
            .map(|l| format!(" {}", s.dim(&format!("[{l}]"))))
            .unwrap_or_default();
        let status = format_status_badge(&item.status, s);
        let tier = format_tier_badge(item.account_tier.as_deref(), s);
        lines.push(format!("{idx_tag} {email}{tier}{label}  {status}"));

        if item.quota_buckets.is_empty() {
            if item.status.starts_with("NEEDS_VERIFICATION") {
                lines.push(format!(
                    "  {}",
                    s.paint(
                        "35",
                        "○ browser verification required before quota can be fetched"
                    )
                ));
            } else {
                lines.push(format!("  {}", s.dim("○ quota not yet observed")));
            }
        } else {
            for b in &item.quota_buckets {
                let usd_suffix = is_weekly_bucket(&b.bucket_id)
                    .then(|| {
                        item.weekly_reports
                            .iter()
                            .find(|r| r.bucket_id == b.bucket_id)
                            .and_then(|r| format_styled_weekly_usd(r, s))
                    })
                    .flatten();
                lines.push(format_bucket_bar_line(
                    b,
                    bucket_width,
                    now,
                    usd_suffix.as_deref(),
                    s,
                ));
            }
        }
        lines.push(format_styled_meta(item, now, s));
    }
    lines.join("\n")
}

fn print_accounts_view(
    items: &[AccountDisplayItem],
    auto_refresh: Option<&AutoRefreshConfig>,
    now: u64,
) {
    let s = AnsiStyle::detect();
    println!("{}", render_accounts_view(items, auto_refresh, now, &s));
}

fn format_token_summary_line(c: &TokenCounters, prefix: &str) -> String {
    format!(
        "{prefix}{} total (non-cached {} · in {} · cache {} · out {} · think {} · reqs {})",
        format_compact_tokens(c.total_tokens()),
        format_compact_tokens(c.non_cached_tokens()),
        format_compact_tokens(c.input_tokens),
        format_compact_tokens(c.cached_tokens),
        format_compact_tokens(c.output_tokens),
        format_compact_tokens(c.thoughts_tokens),
        c.requests,
    )
}

fn format_est_token_summary_line(c: &TokenCounters) -> String {
    format!(
        "~{} total (non-cached ~{} · in ~{} · cache ~{} · out ~{} · think ~{})",
        format_compact_tokens(c.total_tokens()),
        format_compact_tokens(c.non_cached_tokens()),
        format_compact_tokens(c.input_tokens),
        format_compact_tokens(c.cached_tokens),
        format_compact_tokens(c.output_tokens),
        format_compact_tokens(c.thoughts_tokens),
    )
}

fn render_usage_breakdown_view(items: &[AccountDisplayItem], now: u64, s: &AnsiStyle) -> String {
    let mut lines = Vec::new();
    let bucket_width = items
        .iter()
        .flat_map(|item| item.weekly_reports.iter())
        .map(|r| r.bucket_id.len())
        .max()
        .unwrap_or(13)
        .max(13);

    for (pos, item) in items.iter().enumerate() {
        if pos > 0 {
            lines.push(String::new());
        }
        let idx_tag = s.paint("36", &format!("[{}]", item.index));
        let email = s.bold(&item.email);
        let label = item
            .label
            .as_deref()
            .map(|l| format!(" {}", s.dim(&format!("[{l}]"))))
            .unwrap_or_default();
        let status = format_status_badge(&item.status, s);
        let tier = format_tier_badge(item.account_tier.as_deref(), s);
        lines.push(format!("{idx_tag} {email}{tier}{label}  {status}"));

        if item.weekly_reports.is_empty() {
            lines.push(format!(
                "  {}",
                s.dim("○ no weekly quota buckets or usage observed yet")
            ));
        } else {
            for r in &item.weekly_reports {
                let bucket = item
                    .quota_buckets
                    .iter()
                    .find(|b| b.bucket_id == r.bucket_id)
                    .cloned()
                    .unwrap_or(QuotaBucket {
                        bucket_id: r.bucket_id.clone(),
                        group_name: String::new(),
                        remaining_fraction: r.remaining_fraction,
                        reset_at_unix: r.reset_at_unix,
                        updated_at_unix: 0,
                    });
                let usd_suffix = format_styled_weekly_usd(r, s);
                lines.push(format_bucket_bar_line(
                    &bucket,
                    bucket_width,
                    now,
                    usd_suffix.as_deref(),
                    s,
                ));

                let plus = if r.unpriced_tokens > 0 { "+" } else { "" };
                match r.kind {
                    WeeklyEstimateKind::Empty => {
                        lines.push(format!(
                            "    {}",
                            s.dim("(no proxy usage recorded in this weekly cycle)")
                        ));
                    }
                    WeeklyEstimateKind::ActualExhausted => {
                        lines.push(format!(
                            "    {}  {}",
                            s.dim("mode:     "),
                            s.paint(
                                "1;36",
                                "actual (100% exhausted, full cycle tracked — no extrapolation)"
                            )
                        ));
                        let actual_usd = r.weekly_usd.unwrap_or(r.used_usd);
                        lines.push(format!(
                            "    {}  {}{plus} actual",
                            s.dim("API USD:  "),
                            s.bold(&format_usd(actual_usd)),
                        ));
                        lines.push(format!(
                            "    {}  {}",
                            s.dim("actual:   "),
                            format_token_summary_line(&r.used_tokens, ""),
                        ));
                    }
                    WeeklyEstimateKind::Extrapolated => {
                        let base_pct = r.baseline_fraction.unwrap_or(1.0) * 100.0;
                        let sync_pct = r.synced_fraction.unwrap_or(r.remaining_fraction) * 100.0;
                        let drop_pct = r.observed_fraction_drop * 100.0;
                        let cycle_scope = if r.full_cycle_observed {
                            "full cycle"
                        } else {
                            "partial cycle"
                        };
                        let mode_desc = format!(
                            "extrapolated ({cycle_scope}: {base_pct:.1}% -> {sync_pct:.1}%, Δ{drop_pct:.1}% observed)"
                        );
                        lines.push(format!("    {}  {mode_desc}", s.dim("mode:     ")));

                        if let Some(wk_usd) = r.weekly_usd {
                            let usd_line = if r.exhausted {
                                format!(
                                    "~{}{plus}/wk ({}{plus} tracked across {drop_pct:.0}%, exhausted)",
                                    format_usd(wk_usd),
                                    format_usd(r.used_usd),
                                )
                            } else {
                                let rem_usd = r.remaining_usd.unwrap_or(0.0);
                                let verb = if r.full_cycle_observed {
                                    "used"
                                } else {
                                    "tracked"
                                };
                                format!(
                                    "~{}{plus}/wk ({verb} {}{plus} · ~{} left)",
                                    format_usd(wk_usd),
                                    format_usd(r.used_usd),
                                    format_usd(rem_usd),
                                )
                            };
                            lines.push(format!("    {}  {usd_line}", s.dim("API USD:  ")));
                        }

                        let used_label = if r.full_cycle_observed {
                            "used:     "
                        } else {
                            "tracked:  "
                        };
                        lines.push(format!(
                            "    {}  {}",
                            s.dim(used_label),
                            format_token_summary_line(&r.used_tokens, ""),
                        ));
                        if let Some(ref wk_tok) = r.weekly_tokens {
                            lines.push(format!(
                                "    {}  {}",
                                s.dim("est./wk:  "),
                                format_est_token_summary_line(wk_tok),
                            ));
                        }
                        if !r.exhausted
                            && let Some(ref rem_tok) = r.remaining_tokens
                        {
                            lines.push(format!(
                                "    {}  {}",
                                s.dim("est. left:"),
                                format_est_token_summary_line(rem_tok),
                            ));
                        }
                    }
                    WeeklyEstimateKind::Pending => {
                        lines.push(format!(
                            "    {}  {}",
                            s.dim("mode:     "),
                            s.dim("pending extrapolation (<0.5% quota drop synced)")
                        ));
                        if r.used_usd > 0.0 {
                            lines.push(format!(
                                "    {}  {}{plus} used",
                                s.dim("API USD:  "),
                                format_usd(r.used_usd),
                            ));
                        }
                        lines.push(format!(
                            "    {}  {}",
                            s.dim("used:     "),
                            format_token_summary_line(&r.used_tokens, ""),
                        ));
                    }
                }

                if r.unpriced_tokens > 0 {
                    lines.push(format!(
                        "    {}  unpriced models excluded from USD: {} ({} tokens)",
                        s.paint("33", "note:     "),
                        r.unpriced_models.join(", "),
                        format_compact_tokens(r.unpriced_tokens),
                    ));
                }

                if !r.models.is_empty() {
                    let show_sole = r.kind == WeeklyEstimateKind::Extrapolated && !r.exhausted;
                    let model_w = r
                        .models
                        .iter()
                        .map(|m| m.model.len())
                        .max()
                        .unwrap_or(5)
                        .max(5);
                    if show_sole {
                        lines.push(format!(
                            "    {}",
                            s.dim(&format!(
                                "{:<model_w$}  {:>5}  {:>8}  {:>9}  {:>8}  {:>8}  {:>7}  {:>7}  {:>8}  {:>5}  {}",
                                "model",
                                "reqs",
                                "total",
                                "non-cache",
                                "in",
                                "cache",
                                "out",
                                "think",
                                "API USD",
                                "share",
                                "sole-model (left / wk)",
                            ))
                        ));
                    } else {
                        lines.push(format!(
                            "    {}",
                            s.dim(&format!(
                                "{:<model_w$}  {:>5}  {:>8}  {:>9}  {:>8}  {:>8}  {:>7}  {:>7}  {:>8}  {:>5}",
                                "model",
                                "reqs",
                                "total",
                                "non-cache",
                                "in",
                                "cache",
                                "out",
                                "think",
                                "API USD",
                                "share",
                            ))
                        ));
                    }
                    for m in &r.models {
                        let usd_col = m
                            .used_usd
                            .map(format_usd)
                            .unwrap_or_else(|| "unpriced".to_owned());
                        let share_col = m
                            .cost_share
                            .map(|sh| format!("{:4.0}%", sh * 100.0))
                            .unwrap_or_else(|| "   -".to_owned());
                        if show_sole {
                            let sole_col =
                                match (m.sole_model_remaining_tokens, m.sole_model_weekly_tokens) {
                                    (Some(rem), Some(wk)) => format!(
                                        "~{} / ~{}",
                                        format_compact_tokens(rem),
                                        format_compact_tokens(wk),
                                    ),
                                    _ => "-".to_owned(),
                                };
                            lines.push(format!(
                                "    {:<model_w$}  {:>5}  {:>8}  {:>9}  {:>8}  {:>8}  {:>7}  {:>7}  {:>8}  {:>5}  {sole_col}",
                                m.model,
                                m.tokens.requests,
                                format_compact_tokens(m.tokens.total_tokens()),
                                format_compact_tokens(m.tokens.non_cached_tokens()),
                                format_compact_tokens(m.tokens.input_tokens),
                                format_compact_tokens(m.tokens.cached_tokens),
                                format_compact_tokens(m.tokens.output_tokens),
                                format_compact_tokens(m.tokens.thoughts_tokens),
                                usd_col,
                                share_col,
                            ));
                        } else {
                            lines.push(format!(
                                "    {:<model_w$}  {:>5}  {:>8}  {:>9}  {:>8}  {:>8}  {:>7}  {:>7}  {:>8}  {:>5}",
                                m.model,
                                m.tokens.requests,
                                format_compact_tokens(m.tokens.total_tokens()),
                                format_compact_tokens(m.tokens.non_cached_tokens()),
                                format_compact_tokens(m.tokens.input_tokens),
                                format_compact_tokens(m.tokens.cached_tokens),
                                format_compact_tokens(m.tokens.output_tokens),
                                format_compact_tokens(m.tokens.thoughts_tokens),
                                usd_col,
                                share_col,
                            ));
                        }
                    }
                }
            }
        }

        let lifetime_total = item
            .usage
            .input_tokens
            .saturating_add(item.usage.cached_tokens)
            .saturating_add(item.usage.output_tokens)
            .saturating_add(item.usage.thoughts_tokens);
        let lifetime_non_cached = item
            .usage
            .input_tokens
            .saturating_add(item.usage.output_tokens)
            .saturating_add(item.usage.thoughts_tokens);
        lines.push(format!(
            "  {}",
            s.dim(&format!(
                "lifetime: reqs={} total={} (non-cached {} · in={} cache={} out={} think={})",
                item.usage.requests,
                format_compact_tokens(lifetime_total),
                format_compact_tokens(lifetime_non_cached),
                format_compact_tokens(item.usage.input_tokens),
                format_compact_tokens(item.usage.cached_tokens),
                format_compact_tokens(item.usage.output_tokens),
                format_compact_tokens(item.usage.thoughts_tokens),
            ))
        ));
    }
    lines.join("\n")
}

fn print_usage_breakdown_view(items: &[AccountDisplayItem], now: u64) {
    let s = AnsiStyle::detect();
    println!("{}", render_usage_breakdown_view(items, now, &s));
}

async fn load_stats_report(
    http: &reqwest::Client,
    proxy_url: &str,
    state_path: std::path::PathBuf,
    since: String,
    model: Option<String>,
    account: Option<String>,
    by_account: bool,
) -> Result<StatsReport, ProxyError> {
    let base = proxy_url.trim_end_matches('/');
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    serializer.append_pair("since", &since);
    if let Some(ref m) = model {
        serializer.append_pair("model", m);
    }
    if let Some(ref a) = account {
        serializer.append_pair("account", a);
    }
    if by_account {
        serializer.append_pair("by_account", "true");
    }
    let url = format!("{base}/_proxy/stats?{}", serializer.finish());
    if let Some(v) = send_live_control_json(http.get(&url).timeout(Duration::from_secs(5))).await? {
        return serde_json::from_value(v)
            .map_err(|e| ProxyError::Control(format!("invalid stats JSON: {e}")));
    }

    let resolved_account = if let Some(ref target) = account {
        let trimmed = target.trim();
        if trimmed.is_empty() {
            None
        } else {
            let store = AccountStore::load(state_path.clone()).await?;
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

    let stats_store = StatsStore::for_state_path(&state_path);
    stats_store
        .query(
            &StatsQuery {
                since: Some(since),
                model,
                account: resolved_account,
                by_account,
            },
            now_unix(),
        )
        .await
}

fn format_latency_ms(ms: f64) -> String {
    if ms >= 10_000.0 {
        format!("{:.1}s", ms / 1_000.0)
    } else if ms >= 1_000.0 {
        format!("{:.2}s", ms / 1_000.0)
    } else {
        format!("{:.0}ms", ms)
    }
}

fn format_tps_triple(summary: Option<&MetricSummary>) -> String {
    match summary {
        Some(m) => format!("{:5.1} / {:5.1} / {:5.1}", m.avg, m.p50, m.p95),
        None => "-".to_owned(),
    }
}

fn format_ttft_triple(summary: Option<&MetricSummary>) -> String {
    match summary {
        Some(m) => format!(
            "{:>6} / {:>6} / {:>6}",
            format_latency_ms(m.avg),
            format_latency_ms(m.p50),
            format_latency_ms(m.p95),
        ),
        None => "-".to_owned(),
    }
}

fn render_stats_report_view(report: &StatsReport, s: &AnsiStyle) -> String {
    let mut lines = Vec::new();
    let header = format!(
        "Model TPS stats · window={} · reqs={} · gen={} tokens",
        report.since,
        report.total_requests,
        format_compact_tokens(report.total_generated_tokens),
    );
    lines.push(s.bold(&header));

    if report.rows.is_empty() {
        lines.push(format!(
            "  {}",
            s.dim(&format!(
                "○ no generation TPS records matched (window={})",
                report.since
            ))
        ));
        return lines.join("\n");
    }

    lines.push(String::new());

    let model_w = report
        .rows
        .iter()
        .map(|r| r.model.len())
        .max()
        .unwrap_or(5)
        .max(5);
    let acct_w = report
        .rows
        .iter()
        .filter_map(|r| r.account.as_deref().map(str::len))
        .max()
        .unwrap_or(7)
        .max(7);

    const DECODE_HDR: &str = "decode TPS (avg/p50/p95)";
    const E2E_HDR: &str = "e2e TPS (avg/p50/p95)";
    const TTFT_HDR: &str = "TTFT (avg/p50/p95)";

    let decode_w = DECODE_HDR.len();
    let e2e_w = E2E_HDR.len();
    let ttft_w = TTFT_HDR.len().max(24);

    if report.by_account {
        lines.push(s.dim(&format!(
            "{:<model_w$}  {:<acct_w$}  {:>5}  {:>8}  {:>decode_w$}  {:>e2e_w$}  {:>ttft_w$}",
            "model", "account", "reqs", "gen tok", DECODE_HDR, E2E_HDR, TTFT_HDR,
        )));
    } else {
        lines.push(s.dim(&format!(
            "{:<model_w$}  {:>5}  {:>8}  {:>decode_w$}  {:>e2e_w$}  {:>ttft_w$}",
            "model", "reqs", "gen tok", DECODE_HDR, E2E_HDR, TTFT_HDR,
        )));
    }

    for row in &report.rows {
        let decode_col = format!("{:>decode_w$}", format_tps_triple(row.decode_tps.as_ref()));
        let decode_styled = if row.decode_tps.is_some() {
            s.paint("36", &decode_col)
        } else {
            s.dim(&decode_col)
        };
        let e2e_col = format!("{:>e2e_w$}", format_tps_triple(row.e2e_tps.as_ref()));
        let ttft_col = format!("{:>ttft_w$}", format_ttft_triple(row.ttft_ms.as_ref()));
        let gen_col = format_compact_tokens(row.generated_tokens());

        if report.by_account {
            let acct = row.account.as_deref().unwrap_or("-");
            lines.push(format!(
                "{}  {:<acct_w$}  {:>5}  {:>8}  {decode_styled}  {e2e_col}  {ttft_col}",
                s.bold(&format!("{:<model_w$}", row.model)),
                acct,
                row.requests,
                gen_col,
            ));
        } else {
            lines.push(format!(
                "{}  {:>5}  {:>8}  {decode_styled}  {e2e_col}  {ttft_col}",
                s.bold(&format!("{:<model_w$}", row.model)),
                row.requests,
                gen_col,
            ));
        }
    }

    lines.join("\n")
}

fn print_stats_report_view(report: &StatsReport) {
    let s = AnsiStyle::detect();
    println!("{}", render_stats_report_view(report, &s));
}

fn build_http_client() -> Result<reqwest::Client, ProxyError> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .pool_idle_timeout(Duration::from_secs(90))
        .tcp_keepalive(Duration::from_secs(20))
        .http2_keep_alive_interval(Some(Duration::from_secs(20)))
        .http2_keep_alive_timeout(Duration::from_secs(10))
        .http2_keep_alive_while_idle(true)
        .build()
        .map_err(ProxyError::Http)
}

async fn bind_with_restart_retry(listen: SocketAddr) -> Result<TcpListener, ProxyError> {
    let wait_ms = std::env::var(REBIND_WAIT_ENV)
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let deadline = Instant::now() + Duration::from_millis(wait_ms);
    loop {
        match TcpListener::bind(listen).await {
            Ok(l) => return Ok(l),
            Err(err)
                if err.kind() == std::io::ErrorKind::AddrInUse && Instant::now() < deadline =>
            {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(err) => return Err(ProxyError::Io(err)),
        }
    }
}

async fn run_serve_with_graceful_shutdown(
    listener: TcpListener,
    state: AppState,
    mut shutdown_rx: watch::Receiver<Option<ShutdownMode>>,
    grace_timeout: Duration,
) -> Result<(), ProxyError> {
    let (graceful_tx, graceful_rx) = tokio::sync::oneshot::channel::<()>();
    let state_for_signal = state.clone();

    let sig_handle = tokio::spawn(async move {
        let mode = wait_for_shutdown_signal(&mut shutdown_rx).await;
        let active = state_for_signal.control.active_count();
        tracing::info!(
            ?mode,
            active_requests = active,
            grace_secs = grace_timeout.as_secs(),
            "initiating graceful shutdown; stopping new accepts and draining in-flight requests"
        );
        let snap = state_for_signal.store.read().await.snapshot_for_save();
        snap.commit_logged().await;
        state_for_signal.control.request_shutdown(mode);
        let _ = graceful_tx.send(());

        if mode == ShutdownMode::Restart {
            if state_for_signal.control.is_supervised() {
                tracing::info!(
                    "supervised mode active; draining in-flight requests and exiting for supervisor relaunch"
                );
            } else {
                // Yield slightly so Axum drops the listening TcpListener before child binds.
                tokio::time::sleep(Duration::from_millis(20)).await;
                if let Err(err) = spawn_replacement_process(grace_timeout) {
                    tracing::error!(%err, "failed spawning replacement agy-proxy process");
                }
            }
        }
        mode
    });

    let server = axum::serve(listener, build_router(state.clone())).with_graceful_shutdown(async {
        let _ = graceful_rx.await;
    });

    tokio::select! {
        res = server => {
            res?;
        }
        _ = async {
            // Wait until shutdown starts, then bound remaining drain by grace_timeout.
            while !state.control.is_draining() {
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
            tokio::time::sleep(grace_timeout).await;
        } => {
            tracing::warn!(
                remaining_requests = state.control.active_count(),
                grace_secs = grace_timeout.as_secs(),
                "graceful drain timeout reached; exiting"
            );
        }
    }

    let mode = sig_handle.await.unwrap_or(ShutdownMode::Stop);
    // A supervised restart still owns the state file through the drain (the
    // supervisor only launches the replacement after this process exits), so it
    // persists every mutation observed while draining right before exiting 0.
    if mode == ShutdownMode::Stop || state.control.is_supervised() {
        let snap = state.store.read().await.snapshot_for_save();
        snap.commit_logged().await;
    }
    tracing::info!(?mode, "agy-proxy exited cleanly");
    Ok(())
}

fn replacement_log_stdio() -> (Stdio, Stdio) {
    let path = std::env::var_os("AGY_PROXY_LOG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::var_os("TMPDIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from("/tmp"))
                .join("agy-proxy.log")
        });
    match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(f) => match f.try_clone() {
            Ok(f2) => (Stdio::from(f), Stdio::from(f2)),
            Err(_) => (Stdio::null(), Stdio::from(f)),
        },
        Err(_) => (Stdio::null(), Stdio::null()),
    }
}

fn spawn_replacement_process(drain_grace: Duration) -> Result<(), ProxyError> {
    let exe = resolve_self_executable()?;
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let (stdout, stderr) = replacement_log_stdio();
    // The listen socket stays bound until the old process finishes draining, so the
    // child's bind retry window must cover the whole grace period plus startup slack.
    let rebind_wait_ms = drain_grace.as_millis() as u64 + 30_000;
    let mut cmd = std::process::Command::new(&exe);
    cmd.args(&args)
        .env(REBIND_WAIT_ENV, rebind_wait_ms.to_string())
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr);
    let child = cmd.spawn()?;
    tracing::info!(
        new_pid = child.id(),
        exe = %exe.display(),
        "spawned replacement agy-proxy serve process"
    );
    Ok(())
}

fn resolve_self_executable() -> Result<std::path::PathBuf, ProxyError> {
    if let Some(arg0) = std::env::args_os().next() {
        let p = std::path::PathBuf::from(&arg0);
        if p.components().count() > 1 && p.exists() {
            return Ok(p);
        }
        if p.components().count() == 1
            && let Some(paths) = std::env::var_os("PATH")
        {
            for dir in std::env::split_paths(&paths) {
                let candidate = dir.join(&p);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }
    Ok(std::env::current_exe()?)
}

async fn wait_for_shutdown_signal(rx: &mut watch::Receiver<Option<ShutdownMode>>) -> ShutdownMode {
    if let Some(mode) = *rx.borrow() {
        return mode;
    }

    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        let mut sigusr1 = signal(SignalKind::user_defined1()).ok();
        let mut sighup = signal(SignalKind::hangup()).ok();

        tokio::select! {
            _ = tokio::signal::ctrl_c() => ShutdownMode::Stop,
            _ = async {
                match sigterm.as_mut() {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => ShutdownMode::Stop,
            _ = async {
                match sigusr1.as_mut() {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => ShutdownMode::Restart,
            _ = async {
                match sighup.as_mut() {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => ShutdownMode::Restart,
            res = rx.changed() => {
                if res.is_ok() {
                    rx.borrow().unwrap_or(ShutdownMode::Stop)
                } else {
                    ShutdownMode::Stop
                }
            }
        }
    }

    #[cfg(not(unix))]
    {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => ShutdownMode::Stop,
            res = rx.changed() => {
                if res.is_ok() {
                    rx.borrow().unwrap_or(ShutdownMode::Stop)
                } else {
                    ShutdownMode::Stop
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use agy_proxy::config::detect_process_supervisor_from_env;

    use super::*;

    #[test]
    fn supervised_flag_accepts_optional_value() {
        let parse = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Command::Serve { supervised, .. } => supervised,
            _ => panic!("expected serve command"),
        };
        assert_eq!(parse(&["agy-proxy", "serve", "--supervised"]), Some(true));
        assert_eq!(
            parse(&["agy-proxy", "serve", "--supervised=true"]),
            Some(true)
        );
        assert_eq!(
            parse(&["agy-proxy", "serve", "--supervised=false"]),
            Some(false)
        );
        assert_eq!(parse(&["agy-proxy", "serve"]), None);
    }

    #[test]
    fn auto_approve_review_defaults_true_and_accepts_override() {
        let parse = |args: &[&str]| match Cli::try_parse_from(args).unwrap().command {
            Command::Serve {
                auto_approve_review,
                ..
            } => auto_approve_review,
            _ => panic!("expected serve command"),
        };
        assert!(parse(&["agy-proxy", "serve"]));
        assert!(parse(&["agy-proxy", "serve", "--auto-approve-review"]));
        assert!(parse(&["agy-proxy", "serve", "--auto-approve-review=true"]));
        assert!(!parse(&[
            "agy-proxy",
            "serve",
            "--auto-approve-review=false"
        ]));
    }

    #[test]
    fn detects_launchd_supervision_via_xpc_service_name() {
        assert!(detect_process_supervisor_from_env(
            None,
            Some("com.lexo.agy-proxy"),
            None
        ));
    }

    #[test]
    fn detects_systemd_supervision_via_invocation_id() {
        assert!(detect_process_supervisor_from_env(None, None, Some("abc")));
    }

    #[test]
    fn rejects_interactive_xpc_service_names() {
        for name in ["0", "application.com.apple.Terminal", ""] {
            assert!(!detect_process_supervisor_from_env(None, Some(name), None));
        }
        assert!(!detect_process_supervisor_from_env(None, None, None));
    }

    #[test]
    fn explicit_supervised_flag_overrides_detection() {
        assert!(detect_process_supervisor_from_env(
            Some(true),
            Some("0"),
            None
        ));
        assert!(!detect_process_supervisor_from_env(
            Some(false),
            Some("com.lexo.agy-proxy"),
            Some("abc")
        ));
    }

    #[test]
    fn supervised_restart_keeps_disk_saves() {
        let (control, _rx) = ControlHandles::new();
        let control = control.with_lifecycle(true, 300);
        control.request_shutdown(ShutdownMode::Restart);
        assert!(!control.skips_disk_save());
        assert!(control.is_supervised());
        assert_eq!(control.shutdown_grace_secs(), 300);
    }

    #[test]
    fn standalone_restart_skips_disk_saves() {
        let (control, _rx) = ControlHandles::new();
        let control = control.with_lifecycle(false, 300);
        control.request_shutdown(ShutdownMode::Restart);
        assert!(control.skips_disk_save());
    }

    #[test]
    fn stop_always_keeps_disk_saves() {
        for supervised in [false, true] {
            let (control, _rx) = ControlHandles::new();
            let control = control.with_lifecycle(supervised, 300);
            control.request_shutdown(ShutdownMode::Stop);
            assert!(!control.skips_disk_save());
        }
    }

    /// CLI commands may fall back to direct disk writes only when no proxy is
    /// listening (`ECONNREFUSED` → `Ok(None)`): a hung server past the client
    /// timeout is `Err(Http)` and a live non-2xx answer is `Err(InvalidHttp)`.
    #[tokio::test]
    async fn send_live_control_json_distinguishes_offline_timeout_and_http_errors() {
        let http = reqwest::Client::builder().no_proxy().build().unwrap();

        // Hung live proxy: accepts the connection then stalls past the timeout.
        let stall_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stall_addr = stall_listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((sock, _)) = stall_listener.accept().await {
                tokio::spawn(async move {
                    let _hold = sock;
                    tokio::time::sleep(Duration::from_secs(10)).await;
                });
            }
        });
        let timed_out = send_live_control_json(
            http.get(format!("http://{stall_addr}/_proxy/status"))
                .timeout(Duration::from_millis(100)),
        )
        .await;
        assert!(
            matches!(timed_out, Err(ProxyError::Http(_))),
            "timeout on a live proxy must be Err(Http), got {timed_out:?}"
        );

        // Live proxy answering non-2xx → Control, never the offline fallback or "HTTP header/URI error".
        let err_app = axum::Router::new().route(
            "/_proxy/missing",
            axum::routing::get(|| async { (axum::http::StatusCode::NOT_FOUND, "gone") }),
        );
        let err_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let err_addr = err_listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(err_listener, err_app).await;
        });
        let http_err = send_live_control_json(
            http.get(format!("http://{err_addr}/_proxy/missing"))
                .timeout(Duration::from_secs(2)),
        )
        .await;
        let err = http_err.expect_err("HTTP 404 on a live proxy must fail");
        assert!(
            matches!(err, ProxyError::Control(_)),
            "HTTP 404 on a live proxy must be Err(Control), got {err:?}"
        );
        assert!(!err.to_string().contains("HTTP header/URI error"));

        // Closed port → ECONNREFUSED → Ok(None) (safe offline fallback).
        let refused_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let refused_addr = refused_listener.local_addr().unwrap();
        drop(refused_listener);
        let refused = send_live_control_json(
            http.get(format!("http://{refused_addr}/_proxy/status"))
                .timeout(Duration::from_secs(2)),
        )
        .await
        .unwrap();
        assert!(
            refused.is_none(),
            "connection refused must map to Ok(None), got {refused:?}"
        );
    }

    /// `account_tier` is optional in status JSON so older proxies and saved-state
    /// fallbacks without the field still deserialize.
    #[test]
    fn account_display_item_tier_deserializes_optionally() {
        let without: AccountDisplayItem =
            serde_json::from_str(r#"{"index":0,"email":"a@example.com","status":"READY"}"#)
                .unwrap();
        assert_eq!(without.account_tier, None);

        let with: AccountDisplayItem = serde_json::from_str(
            r#"{"index":0,"email":"a@example.com","status":"READY","account_tier":"free-tier+g1-pro-tier"}"#,
        )
        .unwrap();
        assert_eq!(with.account_tier.as_deref(), Some("free-tier+g1-pro-tier"));

        let null: AccountDisplayItem = serde_json::from_str(
            r#"{"index":0,"email":"a@example.com","status":"READY","account_tier":null}"#,
        )
        .unwrap();
        assert_eq!(null.account_tier, None);
    }

    #[test]
    fn format_tier_badge_styles_known_tiers() {
        let plain = AnsiStyle { color: false };
        assert_eq!(format_tier_badge(None, &plain), "");
        assert_eq!(format_tier_badge(Some(""), &plain), "");
        assert_eq!(
            format_tier_badge(Some("free-tier+g1-pro-tier"), &plain),
            " [PRO]"
        );
        assert_eq!(
            format_tier_badge(Some("free-tier+g1-ultra-tier"), &plain),
            " [ULTRA]"
        );
        assert_eq!(
            format_tier_badge(Some("free-tier+g1-ultra-lite-tier"), &plain),
            " [ULTRA-LITE]"
        );
        assert_eq!(format_tier_badge(Some("free-tier"), &plain), " [FREE]");
        assert_eq!(
            format_tier_badge(Some("standard-tier"), &plain),
            " [STANDARD]"
        );

        let colored = AnsiStyle { color: true };
        assert_eq!(format_tier_badge(None, &colored), "");
        assert_eq!(
            format_tier_badge(Some("free-tier+g1-pro-tier"), &colored),
            " \u{1b}[1;34m[PRO]\u{1b}[0m"
        );
        assert_eq!(
            format_tier_badge(Some("free-tier+g1-ultra-tier"), &colored),
            " \u{1b}[1;35m[ULTRA]\u{1b}[0m"
        );
        assert_eq!(
            format_tier_badge(Some("free-tier+g1-ultra-lite-tier"), &colored),
            " \u{1b}[35m[ULTRA-LITE]\u{1b}[0m"
        );
        assert_eq!(
            format_tier_badge(Some("free-tier"), &colored),
            " \u{1b}[2m[FREE]\u{1b}[0m"
        );
        assert_eq!(
            format_tier_badge(Some("standard-tier"), &colored),
            " \u{1b}[36m[STANDARD]\u{1b}[0m"
        );
    }

    #[test]
    fn usage_cli_parses_optional_target_and_flags() {
        let parsed = Cli::try_parse_from(["agy-proxy", "usage", "0", "--cached", "--json"])
            .unwrap()
            .command;
        match parsed {
            Command::Usage {
                target,
                cached,
                json,
                ..
            } => {
                assert_eq!(target.as_deref(), Some("0"));
                assert!(cached);
                assert!(json);
            }
            other => panic!("expected Usage command, got {other:?}"),
        }

        let all = Cli::try_parse_from(["agy-proxy", "usage"]).unwrap().command;
        match all {
            Command::Usage {
                target,
                cached,
                json,
                ..
            } => {
                assert_eq!(target, None);
                assert!(!cached);
                assert!(!json);
            }
            other => panic!("expected Usage command, got {other:?}"),
        }
    }

    #[test]
    fn accounts_and_usage_views_render_api_usd_and_token_breakdowns() {
        use agy_proxy::pricing::evaluate_weekly_bucket;
        use agy_proxy::store::WeeklyCycleUsage;
        use std::collections::BTreeMap;

        let now = 1_700_000_000u64;
        let overrides = BTreeMap::new();
        let plain = AnsiStyle { color: false };

        let b_in_progress = QuotaBucket {
            bucket_id: "gemini-weekly".to_owned(),
            group_name: "Gemini".to_owned(),
            remaining_fraction: 0.75,
            reset_at_unix: Some(now + 4 * 86_400),
            updated_at_unix: now,
        };
        let mut neon_map = BTreeMap::new();
        neon_map.insert(
            "gemini-4-neon-high".to_owned(),
            TokenCounters {
                requests: 10,
                input_tokens: 1_000_000,
                cached_tokens: 20_000_000,
                output_tokens: 100_000,
                thoughts_tokens: 100_000,
            },
        );
        let in_prog_tracker = WeeklyCycleUsage {
            reset_at_unix: Some(now + 4 * 86_400),
            baseline_fraction: Some(1.0),
            baseline_by_model: BTreeMap::new(),
            synced_fraction: Some(0.75),
            synced_at_unix: Some(now),
            synced_by_model: neon_map.clone(),
            by_model: neon_map,
        };
        let r_in_prog = evaluate_weekly_bucket(&b_in_progress, Some(&in_prog_tracker), &overrides);

        let b_exhausted = QuotaBucket {
            bucket_id: "gemini-weekly".to_owned(),
            group_name: "Gemini".to_owned(),
            remaining_fraction: 0.0,
            reset_at_unix: Some(now + 2 * 86_400),
            updated_at_unix: now,
        };
        let mut carbon_map = BTreeMap::new();
        carbon_map.insert(
            "gemini-4-carbon-high".to_owned(),
            TokenCounters {
                requests: 20,
                input_tokens: 2_000_000,
                cached_tokens: 40_000_000,
                output_tokens: 500_000,
                thoughts_tokens: 500_000,
            },
        );
        let exhausted_tracker = WeeklyCycleUsage {
            reset_at_unix: Some(now + 2 * 86_400),
            baseline_fraction: Some(1.0),
            baseline_by_model: BTreeMap::new(),
            synced_fraction: Some(0.0),
            synced_at_unix: Some(now),
            synced_by_model: carbon_map.clone(),
            by_model: carbon_map,
        };
        let r_exhausted =
            evaluate_weekly_bucket(&b_exhausted, Some(&exhausted_tracker), &overrides);

        let items = vec![
            AccountDisplayItem {
                index: 0,
                email: "inprog@example.com".to_owned(),
                label: None,
                account_tier: Some("free-tier+g1-ultra-tier".to_owned()),
                project_id: "proj-a".to_owned(),
                expires_at_unix: now + 3_600,
                status: "READY".to_owned(),
                usage: UsageTotals::default(),
                quota_buckets: vec![b_in_progress],
                weekly_reports: vec![r_in_prog],
            },
            AccountDisplayItem {
                index: 1,
                email: "full@example.com".to_owned(),
                label: Some("main".to_owned()),
                account_tier: Some("free-tier+g1-pro-tier".to_owned()),
                project_id: "proj-b".to_owned(),
                expires_at_unix: now + 3_600,
                status: "QUOTA_COOLDOWN [group:gemini=2d]".to_owned(),
                usage: UsageTotals::default(),
                quota_buckets: vec![b_exhausted],
                weekly_reports: vec![r_exhausted],
            },
        ];

        let accounts_out = render_accounts_view(&items, None, now, &plain);
        assert!(
            accounts_out.contains("~$36.00/wk (used $9.00, ~$27.00 left)"),
            "accounts view should show extrapolated API USD:\n{accounts_out}"
        );
        assert!(
            accounts_out.contains("actual $36.00"),
            "accounts view should show actual API USD on exhausted full cycle:\n{accounts_out}"
        );

        let usage_out = render_usage_breakdown_view(&items, now, &plain);
        assert!(usage_out.contains("gemini-4-neon-high"));
        assert!(usage_out.contains("sole-model (left / wk)"));
        assert!(usage_out.contains("est. left:"));
        assert!(usage_out.contains("gemini-4-carbon-high"));
        assert!(
            usage_out.contains("actual (100% exhausted, full cycle tracked — no extrapolation)")
        );

        let only_main = select_display_items(&items, Some("main")).unwrap();
        assert_eq!(only_main.len(), 1);
        assert_eq!(only_main[0].email, "full@example.com");
    }

    #[test]
    fn stats_cli_parses_filters_and_renders_tables() {
        use agy_proxy::stats::StatsRow;

        let parsed = Cli::try_parse_from([
            "agy-proxy",
            "stats",
            "--since",
            "24h",
            "--model",
            "neon",
            "--account",
            "0",
            "--by-account",
            "--json",
        ])
        .unwrap()
        .command;
        match parsed {
            Command::Stats {
                since,
                model,
                account,
                by_account,
                json,
                ..
            } => {
                assert_eq!(since, "24h");
                assert_eq!(model.as_deref(), Some("neon"));
                assert_eq!(account.as_deref(), Some("0"));
                assert!(by_account);
                assert!(json);
            }
            other => panic!("expected Stats command, got {other:?}"),
        }

        let plain = AnsiStyle { color: false };
        let report = StatsReport {
            since: "24h".to_owned(),
            since_unix: Some(1_700_000_000),
            generated_at_unix: 1_700_086_400,
            total_requests: 12,
            total_generated_tokens: 48_000,
            by_account: false,
            rows: vec![StatsRow {
                model: "gemini-4-neon-high".to_owned(),
                account: None,
                requests: 12,
                streaming_requests: 12,
                input_tokens: 10_000,
                cached_tokens: 50_000,
                output_tokens: 18_000,
                thoughts_tokens: 30_000,
                decode_tps: Some(MetricSummary {
                    samples: 12,
                    avg: 95.4,
                    p50: 98.0,
                    p95: 120.5,
                }),
                e2e_tps: Some(MetricSummary {
                    samples: 12,
                    avg: 64.2,
                    p50: 66.0,
                    p95: 80.1,
                }),
                ttft_ms: Some(MetricSummary {
                    samples: 12,
                    avg: 1_250.0,
                    p50: 950.0,
                    p95: 2_400.0,
                }),
                last_seen_unix: Some(1_700_086_000),
            }],
        };
        let rendered = render_stats_report_view(&report, &plain);
        assert!(rendered.contains("window=24h · reqs=12 · gen=48.0k tokens"));
        assert!(rendered.contains("gemini-4-neon-high"));
        assert!(rendered.contains("95.4 /  98.0 / 120.5"));
        assert!(rendered.contains("1.25s /  950ms /  2.40s"));

        let empty = StatsReport {
            since: "1h".to_owned(),
            since_unix: Some(1_700_082_800),
            generated_at_unix: 1_700_086_400,
            total_requests: 0,
            total_generated_tokens: 0,
            by_account: false,
            rows: Vec::new(),
        };
        let empty_out = render_stats_report_view(&empty, &plain);
        assert!(empty_out.contains("no generation TPS records matched (window=1h)"));
    }
}
