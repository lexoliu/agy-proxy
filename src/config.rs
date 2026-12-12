use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use clap::{Parser, Subcommand};

/// Default Google installed-app OAuth client ID matching `agy` consumer login.
pub const DEFAULT_OAUTH_CLIENT_ID: &str =
    "1071006060591-tmhssin2h21lcre235vtolojh4g403ep.apps.googleusercontent.com";

/// Default Google installed-app OAuth client secret matching `agy` consumer login.
pub const DEFAULT_OAUTH_CLIENT_SECRET: &str = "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";

/// OAuth scopes requested by `agy` consumer authentication.
pub const DEFAULT_OAUTH_SCOPES: &[&str] = &[
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/cclog",
    "https://www.googleapis.com/auth/experimentsandconfigs",
    "https://www.googleapis.com/auth/aicode",
    "openid",
];

pub const GOOGLE_AUTH_URL: &str = "https://accounts.google.com/o/oauth2/auth";
pub const GOOGLE_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
pub const GOOGLE_USERINFO_URL: &str = "https://www.googleapis.com/oauth2/v2/userinfo";
pub const DEFAULT_UPSTREAM_URL: &str = "https://daily-cloudcode-pa.googleapis.com";
pub const DEFAULT_PROJECT_ID: &str = "aicode-consumers";

/// Command-line interface for `agy-proxy`.
#[derive(Debug, Parser)]
#[command(name = "agy-proxy", version, about)]
pub struct Cli {
    /// Path to the persistent multi-account state file.
    #[arg(long, env = "AGY_PROXY_STATE", global = true)]
    pub state: Option<PathBuf>,

    /// Upstream Google Cloud Code base URL.
    #[arg(
        long,
        env = "AGY_PROXY_UPSTREAM",
        default_value = DEFAULT_UPSTREAM_URL,
        global = true
    )]
    pub upstream: String,

    /// Path or executable name of the `agy` CLI used for warmups and health probes.
    #[arg(long, env = "AGY_PROXY_AGY_BIN", global = true)]
    pub agy_bin: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Start the local HTTP reverse proxy for `CLOUD_CODE_URL`.
    Serve {
        /// Loopback address to listen on.
        #[arg(long, env = "AGY_PROXY_LISTEN", default_value = "127.0.0.1:18787")]
        listen: SocketAddr,

        /// Seconds to disable an entire account after upstream context loss (default: 6 hours).
        #[arg(long, default_value_t = 21_600)]
        context_loss_cooldown_secs: u64,

        /// Fallback cooldown in seconds when HTTP 429 omits a reset duration.
        #[arg(long, default_value_t = 60)]
        default_quota_cooldown_secs: u64,

        /// Minimum history byte threshold (excluding inline base64 blobs) to guard against context drops.
        #[arg(long, default_value_t = 60_000)]
        context_guard_min_history_bytes: usize,

        /// Number of jittered retries on the same account after a 429 before switching accounts (anti-probe).
        #[arg(long, default_value_t = 1)]
        same_account_429_retries: u32,

        /// Base backoff in milliseconds before a same-account 429 retry (jittered 0.8x..1.4x).
        #[arg(long, default_value_t = 1_500)]
        same_account_429_backoff_ms: u64,

        /// Base jittered delay in milliseconds when switching to a different account on failover.
        #[arg(long, default_value_t = 800)]
        failover_jitter_ms: u64,

        /// Maximum seconds to hold SSE streaming requests with keepalives across network outages (0 disables).
        #[arg(
            long,
            env = "AGY_PROXY_NETWORK_RETRY_MAX_SECS",
            default_value_t = 1_800
        )]
        network_retry_max_secs: u64,

        /// Fixed polling interval in milliseconds while waiting for network connectivity to return.
        #[arg(
            long,
            env = "AGY_PROXY_NETWORK_RETRY_INTERVAL_MS",
            default_value_t = 2_000
        )]
        network_retry_interval_ms: u64,

        /// Maximum seconds to drain active in-flight SSE/HTTP requests during shutdown or restart.
        #[arg(long, default_value_t = 300)]
        shutdown_grace_secs: u64,

        /// Delegate process relaunch on restart to an external supervisor (`launchd`/`systemd`); auto-detected when omitted.
        #[arg(
            long,
            env = "AGY_PROXY_SUPERVISED",
            num_args = 0..=1,
            default_missing_value = "true"
        )]
        supervised: Option<bool>,

        /// Override persisted 5-hour auto-refresh toggle (`true`/`false`); when omitted, uses state file.
        #[arg(
            long,
            env = "AGY_PROXY_AUTO_REFRESH",
            num_args = 0..=1,
            default_missing_value = "true"
        )]
        auto_refresh: Option<bool>,

        /// Base jittered delay in milliseconds between auto-refresh warmup pings across accounts.
        #[arg(long, default_value_t = 3_000)]
        auto_refresh_jitter_ms: u64,

        /// Automatically intercept and approve `agy` command review monitor requests (`sir_flash_lite`, `severe_internal_risks_agy`) locally without consuming upstream tokens.
        #[arg(
            long,
            env = "AGY_PROXY_AUTO_APPROVE_REVIEW",
            default_value_t = true,
            num_args = 0..=1,
            default_missing_value = "true",
            action = clap::ArgAction::Set
        )]
        auto_approve_review: bool,
    },

    /// Log into a Google account via OAuth and append/update it in fill-first order.
    Login {
        /// Optional human-readable label for this account.
        #[arg(long)]
        label: Option<String>,

        /// Do not auto-open the system browser; print the URL and wait for callback or pasted code.
        #[arg(long)]
        no_browser: bool,

        /// Base URL of a running `agy-proxy serve` instance to register into immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// List configured accounts, live quota progress bars, usage, and health status.
    Accounts {
        /// Base URL of a running `agy-proxy serve` instance for live in-memory state.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,

        /// Show cached state without fetching live quota from upstream.
        #[arg(long)]
        cached: bool,
    },

    /// Show per-account weekly token breakdown, API USD equivalent, and extrapolated or actual capacity.
    Usage {
        /// Optional account email, label, or 0-based index (shows all accounts when omitted).
        target: Option<String>,

        /// Base URL of a running `agy-proxy serve` instance for live in-memory state.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,

        /// Show cached state without fetching live quota from upstream.
        #[arg(long)]
        cached: bool,

        /// Emit machine-readable JSON instead of the formatted breakdown table.
        #[arg(long)]
        json: bool,
    },

    /// Show per-model generation speed (TPS) and latency (TTFT) statistics.
    Stats {
        /// Time window filter (`1h`, `24h`, `7d`, `30d`, or `all`).
        #[arg(long, default_value = "all")]
        since: String,

        /// Filter by model id (case-insensitive substring match).
        #[arg(long)]
        model: Option<String>,

        /// Filter by account email, label, or 0-based index.
        #[arg(long)]
        account: Option<String>,

        /// Break down statistics by `(model, account)` instead of aggregating across accounts.
        #[arg(long)]
        by_account: bool,

        /// Emit machine-readable JSON instead of the formatted table.
        #[arg(long)]
        json: bool,

        /// Base URL of a running `agy-proxy serve` instance.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Re-enable a disabled or cooled-down account (clears active quota cooldowns by default).
    Enable {
        /// Account email or 0-based index.
        target: String,

        /// Keep active global, group, and per-model quota cooldowns instead of clearing them.
        #[arg(long)]
        keep_cooldowns: bool,

        /// Base URL of a running `agy-proxy serve` instance to notify immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Temporarily disable an entire account.
    Disable {
        /// Account email or 0-based index.
        target: String,

        /// Disable duration in seconds (default: 6 hours).
        #[arg(long, default_value_t = 21_600)]
        seconds: u64,

        /// Optional reason recorded on the account.
        #[arg(long, default_value = "manually disabled")]
        reason: String,

        /// Base URL of a running `agy-proxy serve` instance to notify immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Move an account to index 0 (highest fill-first priority).
    Promote {
        /// Account email or 0-based index.
        target: String,

        /// Base URL of a running `agy-proxy serve` instance to notify immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Remove an account from the state file.
    Remove {
        /// Account email or 0-based index.
        target: String,

        /// Base URL of a running `agy-proxy serve` instance to notify immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Gracefully restart a running `agy-proxy serve` instance without dropping in-flight requests.
    Restart {
        /// Base URL of a running `agy-proxy serve` instance.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Test whether an account is healthy (auth + long-context capacity) and update its state.
    Test {
        /// Account email, label, or 0-based index.
        target: String,

        /// Model to probe with (defaults to `gemini-4-neon-medium`, falling back to `gemini-4-hydrogen-medium` or another supported catalog model on tiers without Neon).
        #[arg(long)]
        model: Option<String>,

        /// Run a fast lightweight smoke check (~8KB) instead of long-context verification.
        #[arg(long)]
        quick: bool,

        /// Base URL of a running `agy-proxy serve` instance to execute through and update immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },

    /// Configure or manually trigger automatic 5-hour and weekly quota window refresh for idle accounts.
    AutoRefresh {
        #[command(subcommand)]
        action: AutoRefreshAction,

        /// Base URL of a running `agy-proxy serve` instance to update immediately.
        #[arg(long, env = "AGY_PROXY_URL", default_value = "http://127.0.0.1:18787")]
        proxy_url: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum AutoRefreshAction {
    /// Enable on-request automatic quota window refresh (optionally updating groups/models).
    On {
        /// Quota groups to refresh: `gemini`, `3p`, `all`, or comma-separated (e.g. `gemini,3p`).
        #[arg(long)]
        groups: Option<String>,

        /// Minimal model used when starting a `gemini` (5-hour / weekly) window.
        #[arg(long)]
        gemini_model: Option<String>,

        /// Minimal model used when starting a `3p-weekly` window.
        #[arg(long = "3p-model")]
        third_party_model: Option<String>,
    },

    /// Disable automatic quota window refresh.
    Off,

    /// Update auto-refresh groups or warmup models without changing enabled state.
    Set {
        /// Quota groups to refresh: `gemini`, `3p`, `all`, or comma-separated (e.g. `gemini,3p`).
        #[arg(long)]
        groups: Option<String>,

        /// Minimal model used when starting a `gemini` (5-hour / weekly) window.
        #[arg(long)]
        gemini_model: Option<String>,

        /// Minimal model used when starting a `3p-weekly` window.
        #[arg(long = "3p-model")]
        third_party_model: Option<String>,
    },

    /// Show current auto-refresh settings and per-account window status.
    Status,

    /// Manually run one warmup pass now for all currently idle eligible accounts.
    Now {
        /// Optional one-shot group override (`gemini`, `3p`, `all`, or comma-separated).
        #[arg(long)]
        groups: Option<String>,

        /// Optional one-shot Gemini warmup model override.
        #[arg(long)]
        gemini_model: Option<String>,

        /// Optional one-shot 3p warmup model override.
        #[arg(long = "3p-model")]
        third_party_model: Option<String>,
    },
}

/// Runtime settings shared by proxy handlers.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub upstream_base: String,
    /// OAuth2 token endpoint used for access-token refreshes (overridable for tests).
    pub oauth_token_url: String,
    pub agy_bin: String,
    pub context_loss_cooldown: Duration,
    pub default_quota_cooldown: Duration,
    pub context_guard_min_history_bytes: usize,
    pub same_account_429_retries: u32,
    pub same_account_429_backoff: Duration,
    pub failover_jitter: Duration,
    pub auto_refresh_jitter: Duration,
    pub network_retry_max: Duration,
    pub network_retry_interval: Duration,
    pub auto_approve_review: bool,
    pub oauth_client_id: String,
    pub oauth_client_secret: String,
}

impl RuntimeConfig {
    /// Resolves OAuth client overrides from environment variables if set.
    pub fn oauth_credentials_from_env() -> (String, String) {
        let client_id = std::env::var("AGY_PROXY_OAUTH_CLIENT_ID")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_OAUTH_CLIENT_ID.to_owned());
        let client_secret = std::env::var("AGY_PROXY_OAUTH_CLIENT_SECRET")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_OAUTH_CLIENT_SECRET.to_owned());
        (client_id, client_secret)
    }
}

/// Resolves the persistent account state file path.
pub fn resolve_state_path(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(path) = explicit {
        return path;
    }
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("agy-proxy")
        .join("accounts.json")
}

/// Resolves the `agy` executable path, honoring an explicit `--agy-bin` /
/// `AGY_PROXY_AGY_BIN` override first and otherwise searching `PATH` plus
/// standard user/Homebrew bin directories (`~/.local/bin`, `~/.cargo/bin`,
/// `/opt/homebrew/bin`, `/usr/local/bin`) so supervised daemons started with a
/// minimal `PATH` still locate `agy`.
pub fn resolve_agy_bin(explicit: Option<PathBuf>) -> String {
    resolve_agy_bin_with_env(
        explicit,
        std::env::var_os("PATH").as_deref(),
        dirs::home_dir().as_deref(),
    )
}

/// Pure form of [`resolve_agy_bin`] taking the probed `PATH` and home directory.
pub fn resolve_agy_bin_with_env(
    explicit: Option<PathBuf>,
    path_env: Option<&std::ffi::OsStr>,
    home_dir: Option<&std::path::Path>,
) -> String {
    if let Some(p) = explicit {
        let s = p.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }

    let exe_name = if cfg!(windows) { "agy.exe" } else { "agy" };
    let mut search_dirs: Vec<PathBuf> = path_env
        .map(std::env::split_paths)
        .into_iter()
        .flatten()
        .collect();
    if let Some(home) = home_dir {
        search_dirs.push(home.join(".local").join("bin"));
        search_dirs.push(home.join(".cargo").join("bin"));
    }
    #[cfg(unix)]
    {
        search_dirs.push(PathBuf::from("/opt/homebrew/bin"));
        search_dirs.push(PathBuf::from("/usr/local/bin"));
    }

    for dir in search_dirs {
        let candidate = dir.join(exe_name);
        if is_executable_file(&candidate) {
            return candidate.to_string_lossy().into_owned();
        }
    }

    "agy".to_owned()
}

fn is_executable_file(path: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Detects whether this process runs under a supervisor (`launchd` `KeepAlive`,
/// `systemd` `Restart=`) that relaunches it after exit. An explicit
/// `--supervised`/`AGY_PROXY_SUPERVISED` setting always wins over auto-detection.
pub fn detect_process_supervisor(explicit: Option<bool>) -> bool {
    detect_process_supervisor_from_env(
        explicit,
        std::env::var("XPC_SERVICE_NAME").ok().as_deref(),
        std::env::var("INVOCATION_ID").ok().as_deref(),
    )
}

/// Pure form of [`detect_process_supervisor`] taking the probed environment values:
/// `xpc_service` is `XPC_SERVICE_NAME` and `invocation_id` is `INVOCATION_ID`.
///
/// `systemd` sets a non-empty `INVOCATION_ID` per service invocation. macOS `launchd`
/// sets `XPC_SERVICE_NAME` to the job's `Label` (e.g. `com.lexo.agy-proxy`), while
/// interactive shells and apps see `"0"`, `"application.*"`, or nothing at all.
pub fn detect_process_supervisor_from_env(
    explicit: Option<bool>,
    xpc_service: Option<&str>,
    invocation_id: Option<&str>,
) -> bool {
    if let Some(flag) = explicit {
        return flag;
    }
    if invocation_id.is_some_and(|s| !s.is_empty()) {
        return true;
    }
    xpc_service.is_some_and(|s| !s.is_empty() && s != "0" && !s.starts_with("application."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn resolve_agy_bin_finds_local_bin_under_minimal_launchd_path() {
        use std::os::unix::fs::PermissionsExt;

        let root = std::env::temp_dir().join(format!("agy_bin_test_{}", uuid::Uuid::new_v4()));
        let local_bin = root.join(".local").join("bin");
        let path_bin = root.join("custom_path");
        std::fs::create_dir_all(&local_bin).unwrap();
        std::fs::create_dir_all(&path_bin).unwrap();

        let local_agy = local_bin.join("agy");
        std::fs::write(&local_agy, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&local_agy, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Minimal launchd PATH without `~/.local/bin` still resolves `~/.local/bin/agy`.
        let resolved = resolve_agy_bin_with_env(
            None,
            Some(std::ffi::OsStr::new("/usr/bin:/bin")),
            Some(&root),
        );
        assert_eq!(resolved, local_agy.to_string_lossy());

        // An executable earlier in `PATH` takes precedence over `~/.local/bin`.
        let path_agy = path_bin.join("agy");
        std::fs::write(&path_agy, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&path_agy, std::fs::Permissions::from_mode(0o755)).unwrap();
        let resolved_path = resolve_agy_bin_with_env(None, Some(path_bin.as_os_str()), Some(&root));
        assert_eq!(resolved_path, path_agy.to_string_lossy());

        // Explicit `--agy-bin` / `AGY_PROXY_AGY_BIN` always wins.
        let explicit = PathBuf::from("/custom/opt/agy");
        assert_eq!(
            resolve_agy_bin_with_env(Some(explicit), Some(path_bin.as_os_str()), Some(&root)),
            "/custom/opt/agy"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
