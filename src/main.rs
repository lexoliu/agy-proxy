use std::collections::HashMap;
use std::io::IsTerminal;
use std::net::SocketAddr;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::Parser;
use serde::Deserialize;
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
use agy_proxy::probe::{
    AccountProbeReport, AccountWarmupReport, PROBE_HTTP_TIMEOUT, probe_and_update_account,
    refresh_all_quotas_via_agy,
};
use agy_proxy::proxy::{
    AppState, ControlHandles, ShutdownMode, build_router, run_auto_refresh_sweep,
    run_recovery_verifier_once,
};
use agy_proxy::store::{
    AccountStore, AutoRefreshConfig, DisableKind, FiveHourWindowState, QuotaBucket, UsageTotals,
    format_account_meta_line, format_duration_compact, format_quota_bar, format_tier_label,
    now_unix,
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
                supervised,
                state_path = %store.path().display(),
                "starting agy-proxy (set CLOUD_CODE_URL=http://{listen})"
            );

            let (control, shutdown_rx) = ControlHandles::new();
            let control = control.with_lifecycle(supervised, shutdown_grace_secs.max(1));
            let app_state = AppState {
                store: Arc::new(RwLock::new(store)),
                watermarks: Arc::new(RwLock::new(ContextWatermarkCache::new())),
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
            let base = proxy_url.trim_end_matches('/');
            let mut warnings: Vec<String> = Vec::new();
            let live_json: Option<serde_json::Value> = if cached {
                let status_url = format!("{base}/_proxy/status");
                send_live_control_json(http.get(&status_url).timeout(Duration::from_secs(2)))
                    .await?
            } else {
                let refresh_url = format!("{base}/_proxy/accounts/refresh");
                send_live_control_json(http.post(&refresh_url).timeout(Duration::from_secs(120)))
                    .await?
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
                        let runtime_cfg = offline_runtime_config(
                            cli.upstream,
                            agy_bin,
                            oauth_client_id,
                            oauth_client_secret,
                        );
                        warnings = refresh_all_quotas_via_agy(
                            Arc::clone(&store_arc),
                            http.clone(),
                            &runtime_cfg,
                            true,
                        )
                        .await;
                        let guard = store_arc.read().await;
                        AccountDisplayItem::from_store(&guard, now_unix())
                    } else {
                        AccountDisplayItem::from_store(&store, now_unix())
                    };
                    (list, cfg)
                };

            for w in &warnings {
                eprintln!("warning: {w}");
            }
            if items.is_empty() {
                println!("No accounts configured in {state_display}. Run `agy-proxy login`.");
                return Ok(());
            }
            print_accounts_view(&items, auto_refresh_cfg.as_ref(), now_unix());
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
                        let state = AppState {
                            store: Arc::new(RwLock::new(store)),
                            watermarks: Arc::new(RwLock::new(ContextWatermarkCache::new())),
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
            if let Some(model) = cfg.model_for_group(group) {
                windows.push(AutoRefreshWindowItem {
                    index,
                    email: acc.email.clone(),
                    group: group.clone(),
                    model: model.to_owned(),
                    window: acc.five_hour_window_state(group, model, now),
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
        "auto-refresh 5h: {state} · groups={groups} · gemini={} · 3p={}",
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
        let state_str = match w.window {
            FiveHourWindowState::Active { reset_at_unix } if reset_at_unix > now => s.paint(
                "32",
                &format!(
                    "ACTIVE (resets in {})",
                    format_duration_compact(reset_at_unix - now)
                ),
            ),
            FiveHourWindowState::Active { .. } => s.paint("33", "RESET_PASSED"),
            FiveHourWindowState::NeedsRefresh { .. } => {
                s.paint("36", "IDLE (will refresh on next request)")
            }
            FiveHourWindowState::Ineligible => s.dim("INELIGIBLE"),
        };
        println!(
            "  [{}] {}  group={}  model={}  {state_str}",
            w.index, w.email, w.group, w.model
        );
    }
}

fn print_warmup_reports(reports: &[AccountWarmupReport], now: u64) {
    if reports.is_empty() {
        println!("No idle eligible accounts needed a 5h refresh.");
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
        oauth_client_id,
        oauth_client_secret,
    }
}

#[derive(Debug, Deserialize)]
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
}

impl AccountDisplayItem {
    fn from_store(store: &AccountStore, now: u64) -> Vec<Self> {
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

fn print_accounts_view(
    items: &[AccountDisplayItem],
    auto_refresh: Option<&AutoRefreshConfig>,
    now: u64,
) {
    let s = AnsiStyle::detect();
    if let Some(cfg) = auto_refresh {
        let line = format_auto_refresh_summary(cfg);
        if cfg.enabled {
            println!("{}\n", s.paint("32", &line));
        } else {
            println!("{}\n", s.dim(&line));
        }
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
            println!();
        }
        let idx_tag = s.paint("36", &format!("[{}]", item.index));
        let email = s.bold(&item.email);
        let label = item
            .label
            .as_deref()
            .map(|l| format!(" {}", s.dim(&format!("[{l}]"))))
            .unwrap_or_default();
        let status = format_status_badge(&item.status, &s);
        let tier = format_tier_badge(item.account_tier.as_deref(), &s);
        println!("{idx_tag} {email}{tier}{label}  {status}");

        if item.quota_buckets.is_empty() {
            if item.status.starts_with("NEEDS_VERIFICATION") {
                println!(
                    "  {}",
                    s.paint(
                        "35",
                        "○ browser verification required before quota can be fetched"
                    )
                );
            } else {
                println!("  {}", s.dim("○ quota not yet observed via agy"));
            }
        } else {
            for b in &item.quota_buckets {
                let frac = b.remaining_fraction.clamp(0.0, 1.0);
                let pct = frac * 100.0;
                let (icon, icon_code) = if b.bucket_id.starts_with("gemini") {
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
                let name = s.bold(&format!("{:<bucket_width$}", b.bucket_id));
                let reset = format_bucket_reset(b, now, frac <= 0.0, &s);
                println!(
                    "  {} {name}  {bar_rendered} {}  {reset}",
                    s.paint(icon_code, icon),
                    s.paint(pct_color, &format!("{pct:5.1}%")),
                );
            }
        }
        println!("{}", format_styled_meta(item, now, &s));
    }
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
        let http = reqwest::Client::new();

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
}
