use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::fs;

use crate::config::DEFAULT_PROJECT_ID;
use crate::detector::normalize_model_id;
use crate::error::ProxyError;
use crate::pricing::{
    FULL_CYCLE_BASELINE_MIN, ModelPricing, WeeklyBucketReport, evaluate_weekly_bucket,
    pricing_for_model,
};

/// Upstream 5-hour rolling quota window duration in seconds (5 * 3600).
pub const FIVE_HOUR_WINDOW_SECS: u64 = 5 * 3_600;
/// Upstream 7-day rolling weekly quota window duration in seconds (7 * 86400).
pub const WEEKLY_WINDOW_SECS: u64 = 7 * 86_400;
/// Default lowest-cost Gemini model used to start a `gemini` quota window when catalog has not been captured yet.
pub const DEFAULT_GEMINI_WARMUP_MODEL: &str = "gemini-4-hydrogen-low";
/// Default lowest-cost 3p model used to start a `3p` quota window when catalog has not been captured yet.
pub const DEFAULT_3P_WARMUP_MODEL: &str = "claude-sonnet-5-5-low";
/// Margin in seconds for distinguishing an unstarted rolling `+5h` reset timestamp from a ticking window.
const FIVE_HOUR_IDLE_TOLERANCE_SECS: u64 = 60;
/// Margin in seconds for distinguishing an unstarted rolling `+7d` weekly reset timestamp from a ticking window.
const WEEKLY_IDLE_TOLERANCE_SECS: u64 = 300;
/// Grace period in seconds after starting a quota window so an immediate `/usage` check keeps it active.
const WINDOW_POST_START_GRACE_SECS: u64 = 120;
/// Max age in seconds before a cached idle quota bucket triggers a `/usage` precheck prior to warmup.
const WINDOW_PRECHECK_STALE_SECS: u64 = 60;
/// Jitter tolerance in seconds when comparing weekly `reset_at_unix` timestamps within the same cycle.
const WEEKLY_RESET_JITTER_SECS: u64 = 3_600;
/// Minimum upward jump in weekly `remaining_fraction` treated as a weekly quota replenishment.
const WEEKLY_REPLENISH_JUMP: f64 = 0.05;

/// Runtime operator settings for automatic 5-hour and weekly quota window refresh triggered on real traffic.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AutoRefreshConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_auto_refresh_groups")]
    pub groups: Vec<String>,
    #[serde(default = "default_gemini_warmup_model")]
    pub gemini_model: String,
    #[serde(default = "default_3p_warmup_model")]
    pub third_party_model: String,
}

fn default_auto_refresh_groups() -> Vec<String> {
    vec!["gemini".to_owned(), "3p".to_owned()]
}

/// Returns whether auto-refresh monitors the 5-hour rolling window for `group` in
/// addition to its weekly window. `3p` (Claude/GPT) tracks only its weekly window so
/// idle 5-hour rollovers do not spend weekly 3p quota on warmup pings.
pub fn auto_refresh_tracks_five_hour(group: &str) -> bool {
    group != "3p"
}

fn default_gemini_warmup_model() -> String {
    DEFAULT_GEMINI_WARMUP_MODEL.to_owned()
}

fn default_3p_warmup_model() -> String {
    DEFAULT_3P_WARMUP_MODEL.to_owned()
}

impl Default for AutoRefreshConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            groups: default_auto_refresh_groups(),
            gemini_model: default_gemini_warmup_model(),
            third_party_model: default_3p_warmup_model(),
        }
    }
}

impl AutoRefreshConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Parses a comma-separated group spec (`"gemini"`, `"3p"`, `"all"`, or `"gemini,3p"`).
    pub fn parse_groups_spec(spec: &str) -> Result<Vec<String>, ProxyError> {
        let tokens: Vec<String> = spec
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        Self::normalize_groups(&tokens)
    }

    /// Validates and canonicalizes a list of quota group names (`"gemini"`, `"3p"`, `"all"`).
    pub fn normalize_groups(raw: &[String]) -> Result<Vec<String>, ProxyError> {
        if raw.is_empty() {
            return Err(ProxyError::InvalidHttp(
                "auto-refresh groups must not be empty (expected `gemini`, `3p`, or `all`)"
                    .to_owned(),
            ));
        }
        let mut has_gemini = false;
        let mut has_3p = false;
        for entry in raw {
            match entry.trim().to_ascii_lowercase().as_str() {
                "gemini" => has_gemini = true,
                "3p" | "claude" | "gpt" => has_3p = true,
                "all" | "both" => {
                    has_gemini = true;
                    has_3p = true;
                }
                other => {
                    return Err(ProxyError::InvalidHttp(format!(
                        "unknown quota group `{other}` (expected `gemini`, `3p`, or `all`)"
                    )));
                }
            }
        }
        let mut out = Vec::new();
        if has_gemini {
            out.push("gemini".to_owned());
        }
        if has_3p {
            out.push("3p".to_owned());
        }
        Ok(out)
    }

    /// Returns the configured warmup model for `group` (`"gemini"` or `"3p"`).
    pub fn model_for_group(&self, group: &str) -> Option<&str> {
        match group {
            "gemini" => Some(self.gemini_model.as_str()),
            "3p" => Some(self.third_party_model.as_str()),
            _ => None,
        }
    }
}

/// Classification of an account's 5-hour / weekly quota window for a given quota group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum FiveHourWindowState {
    /// All tracked quota windows for this group are active; `reset_at_unix` is the earliest reset.
    Active { reset_at_unix: u64 },
    /// At least one quota window (5h or weekly) is idle/unstarted (or expired) and eligible for warmup.
    NeedsRefresh { needs_quota_precheck: bool },
    /// Account/group is disabled, pending recovery, cooled down, missing a supported model, or out of weekly quota.
    Ineligible {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
}

/// An `(account, group, model)` tuple ready to be warmed up by auto-refresh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoRefreshCandidate {
    pub email: String,
    pub group: String,
    pub model: String,
    pub needs_quota_precheck: bool,
}

/// Structured cause for a cooldown when recovery depends on the failure class.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CooldownCause {
    LocationUnavailable,
}

/// Active cooldown recorded on a model, quota group, or whole account.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CooldownInfo {
    pub until_unix: u64,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<CooldownCause>,
}

/// Classification of an account-wide disablement.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DisableKind {
    Banned,
    VerificationRequired,
    ContextLoss,
    Manual,
}

impl DisableKind {
    pub fn tag(self) -> &'static str {
        match self {
            Self::Banned => "BANNED",
            Self::VerificationRequired => "NEEDS_VERIFICATION",
            Self::ContextLoss => "ANOMALY[context_loss]",
            Self::Manual => "DISABLED[manual]",
        }
    }
}

/// Cumulative token & request usage observed passively by the proxy for one account.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UsageTotals {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub thoughts_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_model: Option<String>,
}

/// Single-turn usage increment extracted from upstream `usageMetadata`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UsageDelta {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub thoughts_tokens: u64,
}

/// Token and request counters for one model or aggregated bucket.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenCounters {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub thoughts_tokens: u64,
}

impl TokenCounters {
    /// Total tokens across all categories (`input + cached + output + thoughts`).
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cached_tokens)
            .saturating_add(self.output_tokens)
            .saturating_add(self.thoughts_tokens)
    }

    /// Non-cached tokens (`input + output + thoughts`).
    pub fn non_cached_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.thoughts_tokens)
    }

    pub fn add_delta(&mut self, delta: &UsageDelta) {
        self.requests = self.requests.saturating_add(1);
        let non_cached = delta.prompt_tokens.saturating_sub(delta.cached_tokens);
        self.input_tokens = self.input_tokens.saturating_add(non_cached);
        self.cached_tokens = self.cached_tokens.saturating_add(delta.cached_tokens);
        self.output_tokens = self.output_tokens.saturating_add(delta.output_tokens);
        self.thoughts_tokens = self.thoughts_tokens.saturating_add(delta.thoughts_tokens);
    }

    pub fn add_counters(&mut self, other: &Self) {
        self.requests = self.requests.saturating_add(other.requests);
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(other.cached_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.thoughts_tokens = self.thoughts_tokens.saturating_add(other.thoughts_tokens);
    }

    pub fn sub_saturating(&self, earlier: &Self) -> Self {
        Self {
            requests: self.requests.saturating_sub(earlier.requests),
            input_tokens: self.input_tokens.saturating_sub(earlier.input_tokens),
            cached_tokens: self.cached_tokens.saturating_sub(earlier.cached_tokens),
            output_tokens: self.output_tokens.saturating_sub(earlier.output_tokens),
            thoughts_tokens: self.thoughts_tokens.saturating_sub(earlier.thoughts_tokens),
        }
    }
}

/// Per-weekly-bucket token usage anchored to upstream `retrieveUserQuotaSummary` snapshots.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct WeeklyCycleUsage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_at_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub baseline_by_model: BTreeMap<String, TokenCounters>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced_at_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub synced_by_model: BTreeMap<String, TokenCounters>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_model: BTreeMap<String, TokenCounters>,
}

/// Upstream quota bucket snapshot captured passively from `retrieveUserQuotaSummary`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct QuotaBucket {
    pub bucket_id: String,
    pub group_name: String,
    pub remaining_fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_at_unix: Option<u64>,
    #[serde(default)]
    pub updated_at_unix: u64,
}

/// Persisted Google account credentials and scheduling state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccountRecord {
    pub email: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub refresh_token: String,
    pub access_token: String,
    pub expires_at_unix: u64,
    #[serde(default = "default_project_id")]
    pub project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disabled_until_unix: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disabled_kind: Option<DisableKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub disabled_reason: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub pending_recovery_test: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub global_cooldown: Option<CooldownInfo>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub group_cooldowns: BTreeMap<String, CooldownInfo>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_cooldowns: BTreeMap<String, CooldownInfo>,
    #[serde(default)]
    pub usage: UsageTotals,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub quota_buckets: Vec<QuotaBucket>,
    /// Model ids this account advertised via `fetchAvailableModels` (`None` = not yet observed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_models: Option<BTreeSet<String>>,
    /// Raw `fetchAvailableModels` JSON payload from the last authoritative catalog
    /// capture, kept for downstream union catalog synthesis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog_response: Option<serde_json::Value>,
    /// Model ids that returned upstream 404 NOT_FOUND on this account's tier.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub unsupported_models: BTreeSet<String>,
    /// Tier id last seen in `loadCodeAssist` (`currentTier.id`); the captured
    /// `available_models` catalog is only valid under this tier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account_tier: Option<String>,
    /// Confirmed or locally observed end timestamps for active 5h quota windows, keyed by quota group.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub five_hour_window_until: BTreeMap<String, u64>,
    /// Confirmed or locally observed end timestamps for active 7-day weekly quota windows, keyed by quota group.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub weekly_window_until: BTreeMap<String, u64>,
    /// Per-weekly-bucket usage and quota-sync baselines, keyed by weekly `bucket_id` (e.g. `"gemini-weekly"`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub weekly_usage: BTreeMap<String, WeeklyCycleUsage>,
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_project_id() -> String {
    DEFAULT_PROJECT_ID.to_owned()
}

/// Maps a model identifier to its upstream quota bucket group (`"gemini"`, `"argon"`, or `"3p"`).
/// Argon models draw from a separate weekly WTU pool on paid tiers; `orchestrator-g1-pro` is
/// the Argon-tier orchestrator and draws from the same pool.
pub fn model_quota_group(model: &str) -> &'static str {
    let lower = model.to_ascii_lowercase();
    if lower.contains("claude")
        || lower.contains("gpt")
        || lower.contains("opus")
        || lower.contains("sonnet")
        || lower.contains("haiku")
    {
        "3p"
    } else if lower.contains("argon") || lower.contains("orchestrator-g1-pro") {
        "argon"
    } else {
        "gemini"
    }
}

/// Maps a quota bucket identifier (e.g. `"gemini-5h"`, `"gemini-argon-wtu-weekly"`, `"3p-weekly"`)
/// to its quota group.
pub fn bucket_quota_group(bucket_id: &str) -> &'static str {
    if bucket_id.starts_with("3p") {
        "3p"
    } else if bucket_id.contains("argon") {
        "argon"
    } else {
        "gemini"
    }
}

/// All upstream quota bucket groups tracked for per-group cooldowns.
pub const QUOTA_GROUPS: &[&str] = &["gemini", "argon", "3p"];

/// Returns true when the observed `buckets` carry a dedicated Argon pool
/// (`gemini-argon-wtu-weekly`). Only Pro accounts have one; on Ultra and Free
/// tiers Argon models draw from the shared `gemini` buckets instead.
pub fn has_dedicated_argon_bucket(buckets: &[QuotaBucket]) -> bool {
    buckets
        .iter()
        .any(|b| bucket_quota_group(&b.bucket_id) == "argon")
}

/// Returns the quota group that actually serves `model` given the account's observed
/// `buckets`. Argon models map to `gemini` once `/usage` has shown the account's tier
/// carries no dedicated Argon bucket; before any bucket observation the raw group is
/// kept so Argon eligibility is not confused with `gemini` exhaustion.
pub fn effective_quota_group_for_buckets(model: &str, buckets: &[QuotaBucket]) -> &'static str {
    let raw = model_quota_group(model);
    if raw == "argon" && !buckets.is_empty() && !has_dedicated_argon_bucket(buckets) {
        "gemini"
    } else {
        raw
    }
}

/// Returns true when `bucket_id` represents a weekly quota pool (`*-weekly`).
pub fn is_weekly_bucket(bucket_id: &str) -> bool {
    bucket_id.ends_with("-weekly")
}

/// Resolves the weekly `bucket_id` serving `model` given the account's observed `buckets`.
pub fn weekly_bucket_id_for_model(model: &str, buckets: &[QuotaBucket]) -> String {
    let group = effective_quota_group_for_buckets(model, buckets);
    if let Some(existing) = buckets
        .iter()
        .find(|b| is_weekly_bucket(&b.bucket_id) && bucket_quota_group(&b.bucket_id) == group)
    {
        return existing.bucket_id.clone();
    }
    match group {
        "argon" => "gemini-argon-wtu-weekly".to_owned(),
        "3p" => "3p-weekly".to_owned(),
        _ => "gemini-weekly".to_owned(),
    }
}

/// Formats a duration in seconds compactly (`6d22h`, `4h25m`, `12m30s`, `42s`).
pub fn format_duration_compact(secs: u64) -> String {
    if secs >= 86_400 {
        let days = secs / 86_400;
        let hours = (secs % 86_400) / 3_600;
        return if hours > 0 {
            format!("{days}d{hours}h")
        } else {
            format!("{days}d")
        };
    }
    if secs >= 3_600 {
        let hours = secs / 3_600;
        let mins = (secs % 3_600) / 60;
        return if mins > 0 {
            format!("{hours}h{mins}m")
        } else {
            format!("{hours}h")
        };
    }
    if secs >= 60 {
        let mins = secs / 60;
        let rem = secs % 60;
        return if rem > 0 {
            format!("{mins}m{rem}s")
        } else {
            format!("{mins}m")
        };
    }
    format!("{secs}s")
}

pub fn format_compact_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

impl AccountRecord {
    /// Returns true if the entire account is banned, pending verification, or temporarily disabled at `now`.
    pub fn is_account_disabled_at(&self, now: u64) -> bool {
        matches!(
            self.disabled_kind,
            Some(DisableKind::Banned | DisableKind::VerificationRequired)
        ) || self.disabled_until_unix.is_some_and(|until| until > now)
    }

    /// Returns the latest active cooldown timestamp for `model` on this account, if any.
    pub fn cooldown_until_for(&self, model: &str, now: u64) -> Option<u64> {
        let raw_group = model_quota_group(model);
        let effective_group = effective_quota_group_for_buckets(model, &self.quota_buckets);
        let group_until = [raw_group, effective_group]
            .into_iter()
            .filter_map(|g| self.group_cooldowns.get(g))
            .map(|c| c.until_unix)
            .filter(|&u| u > now)
            .max();
        let model_until = self
            .model_cooldowns
            .get(model)
            .map(|c| c.until_unix)
            .filter(|&u| u > now);
        match (group_until, model_until) {
            (Some(g), Some(m)) => Some(g.max(m)),
            (Some(g), None) => Some(g),
            (None, Some(m)) => Some(m),
            (None, None) => None,
        }
    }

    /// Returns true if the account can serve `model` (or non-model endpoints when `None`) at `now`.
    pub fn is_eligible_at(&self, model: Option<&str>, now: u64) -> bool {
        if self.is_account_disabled_at(now) || self.pending_recovery_test {
            return false;
        }
        if self
            .global_cooldown
            .as_ref()
            .is_some_and(|c| c.until_unix > now)
        {
            return false;
        }
        if let Some(m) = model {
            if !self.supports_model(m) {
                return false;
            }
            if self.cooldown_until_for(m, now).is_some() {
                return false;
            }
        }
        true
    }

    /// Returns true if this account can serve `model`: not 404-marked and, once the upstream
    /// `fetchAvailableModels` list has been observed, present in that advertised set.
    pub fn supports_model(&self, model: &str) -> bool {
        if self.unsupported_models.contains(model) {
            return false;
        }
        self.available_models
            .as_ref()
            .is_none_or(|set| set.contains(model))
    }

    /// Ranks the observed subscription tier (`ULTRA` > `ULTRA-LITE` > `PRO`/other paid >
    /// unobserved > `FREE`) so exhausted `/usage` fallbacks and uncaptured catalog queries
    /// prefer the pool's highest tier.
    pub(crate) fn tier_rank(&self) -> u8 {
        match self
            .account_tier
            .as_deref()
            .and_then(format_tier_label)
            .as_deref()
        {
            Some("ULTRA") => 4,
            Some("ULTRA-LITE") => 3,
            Some("PRO") => 2,
            Some("FREE") => 0,
            Some(_) => 2,
            None => 1,
        }
    }

    /// Clears expired cooldowns and temporary disables at `now` (permanent bans and verification holds remain).
    pub fn prune_expired(&mut self, now: u64) {
        if !matches!(
            self.disabled_kind,
            Some(DisableKind::Banned | DisableKind::VerificationRequired)
        ) && self.disabled_until_unix.is_some_and(|until| until <= now)
        {
            self.disabled_until_unix = None;
            self.disabled_kind = None;
            self.disabled_reason = None;
        }
        if self
            .global_cooldown
            .as_ref()
            .is_some_and(|c| c.until_unix <= now)
        {
            self.global_cooldown = None;
        }
        self.group_cooldowns.retain(|_, info| info.until_unix > now);
        self.model_cooldowns.retain(|_, info| info.until_unix > now);
        self.five_hour_window_until.retain(|_, until| *until > now);
        self.weekly_window_until.retain(|_, until| *until > now);
    }

    /// Extracts CLI-selectable model IDs from `catalog_response.agentModelSorts` in catalog order.
    fn catalog_agent_model_ids(&self) -> Vec<String> {
        let Some(sorts) = self
            .catalog_response
            .as_ref()
            .and_then(|c| c.get("agentModelSorts"))
            .and_then(|v| v.as_array())
        else {
            return Vec::new();
        };
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for sort in sorts {
            let Some(groups) = sort.get("groups").and_then(|v| v.as_array()) else {
                continue;
            };
            for group in groups {
                let Some(ids) = group.get("modelIds").and_then(|v| v.as_array()) else {
                    continue;
                };
                for raw in ids {
                    let Some(id) = raw.as_str().map(normalize_model_id) else {
                        continue;
                    };
                    if !id.is_empty() && seen.insert(id.to_owned()) {
                        out.push(id.to_owned());
                    }
                }
            }
        }
        out
    }

    /// Resolves the lowest-cost supported warmup model for `group` on this account.
    /// Honors `preferred` when supported; otherwise picks dynamically from the account's
    /// captured `catalog_response` (`agentModelSorts`) or `available_models` so retired
    /// upstream models never silently disable auto-refresh.
    pub fn resolve_warmup_model(
        &self,
        group: &str,
        preferred: &str,
        pricing_overrides: &BTreeMap<String, ModelPricing>,
    ) -> Option<String> {
        if self.supports_model(preferred)
            && effective_quota_group_for_buckets(preferred, &self.quota_buckets) == group
        {
            return Some(preferred.to_owned());
        }

        let catalog_ids = self.catalog_agent_model_ids();
        if let Some(best) = catalog_ids
            .iter()
            .filter(|id| {
                self.supports_model(id)
                    && effective_quota_group_for_buckets(id, &self.quota_buckets) == group
            })
            .min_by_key(|id| warmup_model_rank(id, pricing_overrides))
        {
            return Some(best.clone());
        }

        if let Some(ref available) = self.available_models {
            if let Some(best) = available
                .iter()
                .filter(|id| {
                    self.supports_model(id)
                        && !is_auxiliary_model(id)
                        && effective_quota_group_for_buckets(id, &self.quota_buckets) == group
                })
                .min_by_key(|id| warmup_model_rank(id, pricing_overrides))
            {
                return Some(best.clone());
            }
            return None;
        }

        let fallback = match group {
            "gemini" => Some(DEFAULT_GEMINI_WARMUP_MODEL),
            "3p" => Some(DEFAULT_3P_WARMUP_MODEL),
            _ => None,
        };
        fallback
            .filter(|m| self.supports_model(m))
            .map(str::to_owned)
    }

    /// Resolves the probe model for this account: `default_model` if supported, then
    /// `fallback_model`, then the best non-auxiliary Gemini model from the captured catalog.
    pub fn resolve_probe_model(
        &self,
        default_model: &str,
        fallback_model: &str,
        pricing_overrides: &BTreeMap<String, ModelPricing>,
    ) -> String {
        if self.supports_model(default_model) {
            return default_model.to_owned();
        }
        if self.supports_model(fallback_model) {
            return fallback_model.to_owned();
        }

        let catalog_ids = self.catalog_agent_model_ids();
        if let Some(best) = catalog_ids
            .iter()
            .filter(|id| {
                self.supports_model(id)
                    && !is_auxiliary_model(id)
                    && effective_quota_group_for_buckets(id, &self.quota_buckets) == "gemini"
            })
            .min_by_key(|id| probe_fallback_model_rank(id, pricing_overrides))
        {
            return best.clone();
        }

        if let Some(ref available) = self.available_models
            && let Some(best) = available
                .iter()
                .filter(|id| {
                    self.supports_model(id)
                        && !is_auxiliary_model(id)
                        && effective_quota_group_for_buckets(id, &self.quota_buckets) == "gemini"
                })
                .min_by_key(|id| probe_fallback_model_rank(id, pricing_overrides))
        {
            return best.clone();
        }

        default_model.to_owned()
    }

    /// Resolves the effective warmup model and evaluates whether this account's 5-hour
    /// or weekly quota windows for `group` are active, idle/expired, or ineligible at `now`.
    pub fn evaluate_auto_refresh_window(
        &self,
        group: &str,
        preferred_warmup_model: &str,
        pricing_overrides: &BTreeMap<String, ModelPricing>,
        now: u64,
    ) -> (String, FiveHourWindowState) {
        if self.is_account_disabled_at(now) {
            return (
                preferred_warmup_model.to_owned(),
                FiveHourWindowState::Ineligible {
                    reason: Some(self.status_summary_at(now)),
                },
            );
        }
        if self.pending_recovery_test {
            return (
                preferred_warmup_model.to_owned(),
                FiveHourWindowState::Ineligible {
                    reason: Some("pending recovery test".to_owned()),
                },
            );
        }
        if let Some(ref c) = self.global_cooldown
            && c.until_unix > now
        {
            return (
                preferred_warmup_model.to_owned(),
                FiveHourWindowState::Ineligible {
                    reason: Some(format!("global cooldown: {}", c.reason)),
                },
            );
        }
        if let Some(c) = self.group_cooldowns.get(group)
            && c.until_unix > now
        {
            return (
                preferred_warmup_model.to_owned(),
                FiveHourWindowState::Ineligible {
                    reason: Some(format!("group:{group} cooldown: {}", c.reason)),
                },
            );
        }

        let Some(model) =
            self.resolve_warmup_model(group, preferred_warmup_model, pricing_overrides)
        else {
            return (
                preferred_warmup_model.to_owned(),
                FiveHourWindowState::Ineligible {
                    reason: Some(format!("no supported {group} warmup model in catalog")),
                },
            );
        };

        if let Some(c) = self.model_cooldowns.get(&model)
            && c.until_unix > now
        {
            return (
                model,
                FiveHourWindowState::Ineligible {
                    reason: Some(format!("model cooldown: {}", c.reason)),
                },
            );
        }

        let weekly_id = format!("{group}-weekly");
        let bucket_weekly = self.quota_buckets.iter().find(|b| b.bucket_id == weekly_id);
        if let Some(weekly) = bucket_weekly
            && weekly.remaining_fraction <= 0.0
            && weekly.reset_at_unix.is_none_or(|ts| ts > now)
        {
            return (
                model,
                FiveHourWindowState::Ineligible {
                    reason: Some(format!("{weekly_id} exhausted")),
                },
            );
        }

        let tracks_5h = auto_refresh_tracks_five_hour(group);
        let bucket_5h_id = format!("{group}-5h");
        let bucket_5h = tracks_5h
            .then(|| {
                self.quota_buckets
                    .iter()
                    .find(|b| b.bucket_id == bucket_5h_id)
            })
            .flatten();

        if bucket_5h.is_none() && bucket_weekly.is_none() {
            if !self.quota_buckets.is_empty() {
                return (
                    model,
                    FiveHourWindowState::Ineligible {
                        reason: Some(format!("no {group} quota bucket on tier")),
                    },
                );
            }
            let tracked_until = [
                tracks_5h
                    .then(|| self.five_hour_window_until.get(group).copied())
                    .flatten(),
                self.weekly_window_until.get(group).copied(),
            ]
            .into_iter()
            .flatten()
            .filter(|&u| u > now)
            .min();
            return match tracked_until {
                Some(reset_at_unix) => (model, FiveHourWindowState::Active { reset_at_unix }),
                None => (
                    model,
                    FiveHourWindowState::NeedsRefresh {
                        needs_quota_precheck: true,
                    },
                ),
            };
        }

        let state_5h = bucket_5h.map(|b| {
            eval_rolling_bucket_state(
                b,
                self.five_hour_window_until.get(group).copied(),
                FIVE_HOUR_WINDOW_SECS,
                FIVE_HOUR_IDLE_TOLERANCE_SECS,
                now,
            )
        });
        let state_weekly = bucket_weekly.map(|b| {
            eval_rolling_bucket_state(
                b,
                self.weekly_window_until.get(group).copied(),
                WEEKLY_WINDOW_SECS,
                WEEKLY_IDLE_TOLERANCE_SECS,
                now,
            )
        });

        let mut needs_refresh = false;
        let mut needs_precheck = false;
        let mut earliest_reset: Option<u64> = None;
        for st in [state_5h, state_weekly].into_iter().flatten() {
            match st {
                RollingWindowState::NeedsRefresh {
                    needs_quota_precheck,
                } => {
                    needs_refresh = true;
                    needs_precheck |= needs_quota_precheck;
                }
                RollingWindowState::Active { reset_at_unix } => {
                    earliest_reset =
                        Some(earliest_reset.map_or(reset_at_unix, |cur| cur.min(reset_at_unix)));
                }
            }
        }

        let state = if needs_refresh {
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: needs_precheck,
            }
        } else {
            FiveHourWindowState::Active {
                reset_at_unix: earliest_reset.unwrap_or(now),
            }
        };
        (model, state)
    }

    /// Evaluates whether this account's 5-hour or weekly quota window for `group` is
    /// active, idle, or ineligible at `now`.
    pub fn five_hour_window_state(
        &self,
        group: &str,
        warmup_model: &str,
        now: u64,
    ) -> FiveHourWindowState {
        self.evaluate_auto_refresh_window(group, warmup_model, &BTreeMap::new(), now)
            .1
    }

    /// Formats a clear health/cooldown summary at `now`.
    pub fn status_summary_at(&self, now: u64) -> String {
        if self.disabled_kind == Some(DisableKind::Banned) {
            let reason = self.disabled_reason.as_deref().unwrap_or("banned");
            return format!("BANNED (permanent: {reason})");
        }
        if self.disabled_kind == Some(DisableKind::VerificationRequired) {
            let reason = self
                .disabled_reason
                .as_deref()
                .unwrap_or("verification required");
            return format!("NEEDS_VERIFICATION ({reason})");
        }
        if let Some(until) = self.disabled_until_unix
            && until > now
        {
            let rem = format_duration_compact(until - now);
            let tag = self
                .disabled_kind
                .map(DisableKind::tag)
                .unwrap_or("DISABLED");
            let reason = self.disabled_reason.as_deref().unwrap_or("disabled");
            return format!("{tag} ({rem} left: {reason})");
        }
        if self.pending_recovery_test {
            return "PENDING_RECOVERY_TEST (awaiting recovery check)".to_owned();
        }
        if let Some(ref c) = self.global_cooldown
            && c.until_unix > now
        {
            let rem = format_duration_compact(c.until_unix - now);
            return format!("GLOBAL_COOLDOWN ({rem} left: {})", c.reason);
        }

        let mut parts = Vec::new();
        for (g, c) in &self.group_cooldowns {
            if c.until_unix > now {
                parts.push(format!(
                    "group:{g}={}",
                    format_duration_compact(c.until_unix - now)
                ));
            }
        }
        for (m, c) in &self.model_cooldowns {
            if c.until_unix > now {
                parts.push(format!(
                    "{m}={}",
                    format_duration_compact(c.until_unix - now)
                ));
            }
        }
        if parts.is_empty() {
            "READY".to_owned()
        } else {
            format!("QUOTA_COOLDOWN [{}]", parts.join(", "))
        }
    }

    /// Formats tracked proxy token usage at `now`.
    pub fn usage_line_at(&self, now: u64) -> String {
        if self.usage.requests == 0 {
            return "usage: reqs=0".to_owned();
        }
        let last = self
            .usage
            .last_used_unix
            .map(|ts| {
                format!(
                    ", last={} ago",
                    format_duration_compact(now.saturating_sub(ts))
                )
            })
            .unwrap_or_default();
        let model = self
            .usage
            .last_model
            .as_deref()
            .map(|m| format!(", model={m}"))
            .unwrap_or_default();
        format!(
            "usage: reqs={} in={} cache={} out={} think={}{}{}",
            self.usage.requests,
            format_compact_tokens(self.usage.input_tokens),
            format_compact_tokens(self.usage.cached_tokens),
            format_compact_tokens(self.usage.output_tokens),
            format_compact_tokens(self.usage.thoughts_tokens),
            model,
            last,
        )
    }

    /// Formats the latest upstream quota buckets observed for this account at `now`.
    pub fn quota_line_at(&self, now: u64) -> String {
        if self.quota_buckets.is_empty() {
            return "quota: not yet observed".to_owned();
        }
        let items: Vec<String> = self
            .quota_buckets
            .iter()
            .map(|b| {
                let pct = (b.remaining_fraction.clamp(0.0, 1.0)) * 100.0;
                match b.reset_at_unix {
                    Some(ts) if ts > now => {
                        format!(
                            "{}={:.1}% (resets in {})",
                            b.bucket_id,
                            pct,
                            format_duration_compact(ts - now)
                        )
                    }
                    Some(_) => format!("{}={:.1}% (reset passed)", b.bucket_id, pct),
                    None => format!("{}={:.1}%", b.bucket_id, pct),
                }
            })
            .collect();
        format!("quota: {}", items.join(", "))
    }

    /// Returns metadata footer (`usage · project · token expiry · last quota probe`) at `now`.
    pub fn meta_line_at(&self, now: u64) -> String {
        format_account_meta_line(
            &self.usage,
            &self.project_id,
            self.expires_at_unix,
            &self.quota_buckets,
            now,
        )
    }

    /// Finds the earliest future reset timestamp among cached buckets matching `group`.
    /// `argon` falls back to `gemini` buckets on tiers with no dedicated Argon pool.
    pub fn cached_group_reset_at(&self, group: &str, now: u64) -> Option<u64> {
        cached_group_reset_in(&self.quota_buckets, group, now)
    }

    /// Returns the earliest future cached bucket reset for the quota group serving
    /// `model`, honoring the Argon tier fallback. Returns `None` when `model` is
    /// `None` so model-less RPCs never borrow a `gemini` bucket's reset timestamp.
    pub fn cached_reset_for_model(&self, model: Option<&str>, now: u64) -> Option<u64> {
        let model = model?;
        self.cached_group_reset_at(model_quota_group(model), now)
    }

    /// Evaluates API-USD and token capacity reports for every weekly quota bucket on this account.
    pub fn weekly_bucket_reports(
        &self,
        pricing_overrides: &BTreeMap<String, ModelPricing>,
    ) -> Vec<WeeklyBucketReport> {
        let mut reports = Vec::new();
        let mut seen = HashSet::new();

        for bucket in self
            .quota_buckets
            .iter()
            .filter(|b| is_weekly_bucket(&b.bucket_id))
        {
            seen.insert(bucket.bucket_id.as_str());
            let tracker = self.weekly_usage.get(&bucket.bucket_id);
            reports.push(evaluate_weekly_bucket(bucket, tracker, pricing_overrides));
        }

        for (bucket_id, tracker) in &self.weekly_usage {
            if seen.contains(bucket_id.as_str()) || tracker.by_model.is_empty() {
                continue;
            }
            let synthetic = QuotaBucket {
                bucket_id: bucket_id.clone(),
                group_name: bucket_quota_group(bucket_id).to_owned(),
                remaining_fraction: tracker.synced_fraction.unwrap_or(1.0),
                reset_at_unix: tracker.reset_at_unix,
                updated_at_unix: tracker.synced_at_unix.unwrap_or(0),
            };
            reports.push(evaluate_weekly_bucket(
                &synthetic,
                Some(tracker),
                pricing_overrides,
            ));
        }

        reports
    }
}

/// Finds the earliest future reset timestamp among `buckets` matching `group`,
/// mapping `argon` to `gemini` when the observed tier has no dedicated Argon bucket.
fn cached_group_reset_in(buckets: &[QuotaBucket], group: &str, now: u64) -> Option<u64> {
    let effective =
        if group == "argon" && !buckets.is_empty() && !has_dedicated_argon_bucket(buckets) {
            "gemini"
        } else {
            group
        };
    buckets
        .iter()
        .filter(|b| bucket_quota_group(&b.bucket_id) == effective)
        .filter_map(|b| b.reset_at_unix.filter(|&ts| ts > now))
        .min()
}

/// Renders a 14-cell quota progress bar (`████████████░░`) for `remaining_fraction` in `0.0..=1.0`.
pub fn format_quota_bar(remaining_fraction: f64) -> String {
    const WIDTH: usize = 14;
    let clamped = remaining_fraction.clamp(0.0, 1.0);
    let filled = ((clamped * WIDTH as f64).round() as usize).min(WIDTH);
    let empty = WIDTH - filled;
    format!("{}{}", "█".repeat(filled), "░".repeat(empty))
}

/// Formats quota buckets with aligned progress bars, percentages, and reset countdowns.
pub fn format_quota_bucket_lines(buckets: &[QuotaBucket], now: u64) -> Vec<String> {
    if buckets.is_empty() {
        return vec!["  (quota not yet observed)".to_owned()];
    }
    let width = buckets
        .iter()
        .map(|b| b.bucket_id.len())
        .max()
        .unwrap_or(13)
        .max(13);
    buckets
        .iter()
        .map(|b| {
            let pct = b.remaining_fraction.clamp(0.0, 1.0) * 100.0;
            let bar = format_quota_bar(b.remaining_fraction);
            let reset = match b.reset_at_unix {
                Some(ts) if ts > now => format!("resets in {}", format_duration_compact(ts - now)),
                Some(_) => "reset passed".to_owned(),
                None => "-".to_owned(),
            };
            format!("  {:<width$}  {bar} {:5.1}%  {reset}", b.bucket_id, pct)
        })
        .collect()
}

/// Formats the compact `·`-separated metadata line shared by live and cached `accounts` views.
pub fn format_account_meta_line(
    usage: &UsageTotals,
    project_id: &str,
    expires_at_unix: u64,
    quota_buckets: &[QuotaBucket],
    now: u64,
) -> String {
    let mut parts = Vec::new();
    if usage.requests == 0 {
        parts.push("reqs=0".to_owned());
    } else {
        parts.push(format!(
            "reqs={} in={} cache={} out={} think={}",
            usage.requests,
            format_compact_tokens(usage.input_tokens),
            format_compact_tokens(usage.cached_tokens),
            format_compact_tokens(usage.output_tokens),
            format_compact_tokens(usage.thoughts_tokens),
        ));
    }
    if let Some(ts) = usage.last_used_unix {
        parts.push(format!(
            "used {} ago",
            format_duration_compact(now.saturating_sub(ts))
        ));
    }
    parts.push(format!("project={project_id}"));
    if expires_at_unix > now && expires_at_unix != u64::MAX {
        parts.push(format!(
            "token expires in {}",
            format_duration_compact(expires_at_unix - now)
        ));
    } else if expires_at_unix <= now {
        parts.push("token expired".to_owned());
    }
    if let Some(probed_at) = quota_buckets.iter().map(|b| b.updated_at_unix).max()
        && probed_at > 0
    {
        parts.push(format!(
            "probed {} ago",
            format_duration_compact(now.saturating_sub(probed_at))
        ));
    }
    format!("  {}", parts.join(" · "))
}

/// Normalizes a raw upstream subscription tier id into a short display label.
///
/// Upstream reports composite `"{current}+{paid}"` ids (e.g. `"free-tier+g1-pro-tier"`);
/// the paid suffix wins when present. Known ids map to `FREE`/`PRO`/`ULTRA`/`ULTRA-LITE`;
/// anything else loses an optional `g1-` prefix and `-tier` suffix and uppercases
/// (`"standard-tier"` -> `"STANDARD"`). Returns `None` when nothing displayable remains.
pub fn format_tier_label(raw_tier: &str) -> Option<String> {
    let trimmed = raw_tier.trim();
    if trimmed.is_empty() {
        return None;
    }
    let token = if trimmed.contains('+') {
        let paid = trimmed.rsplit('+').next().unwrap_or_default().trim();
        if paid.is_empty() {
            trimmed.trim_end_matches('+').trim()
        } else {
            paid
        }
    } else {
        trimmed
    };
    let normalized = token.to_ascii_lowercase();
    let label = match normalized.as_str() {
        "free-tier" | "free" => "FREE".to_owned(),
        "g1-pro-tier" | "pro-tier" | "pro" => "PRO".to_owned(),
        "g1-ultra-tier" | "ultra-tier" | "ultra" => "ULTRA".to_owned(),
        "g1-ultra-lite-tier" | "ultra-lite-tier" | "ultra-lite" => "ULTRA-LITE".to_owned(),
        other => {
            let core = other.strip_prefix("g1-").unwrap_or(other);
            let core = core.strip_suffix("-tier").unwrap_or(core);
            if core.is_empty() {
                return None;
            }
            core.to_ascii_uppercase()
        }
    };
    Some(label)
}

/// On-disk JSON envelope for multi-account state.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StateFile {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_user_agent: Option<String>,
    #[serde(default, skip_serializing_if = "AutoRefreshConfig::is_default")]
    pub auto_refresh: AutoRefreshConfig,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub pricing_overrides: BTreeMap<String, ModelPricing>,
    #[serde(default)]
    pub accounts: Vec<AccountRecord>,
}

fn default_version() -> u32 {
    1
}

/// Immutable snapshot passed to a single request attempt.
#[derive(Debug, Clone)]
pub struct AccountSnapshot {
    pub index: usize,
    pub email: String,
    pub access_token: String,
    pub refresh_token: String,
    pub expires_at_unix: u64,
    pub project_id: String,
    pub quota_buckets: Vec<QuotaBucket>,
}

impl AccountSnapshot {
    fn from_record(index: usize, rec: &AccountRecord) -> Self {
        Self {
            index,
            email: rec.email.clone(),
            access_token: rec.access_token.clone(),
            refresh_token: rec.refresh_token.clone(),
            expires_at_unix: rec.expires_at_unix,
            project_id: rec.project_id.clone(),
            quota_buckets: rec.quota_buckets.clone(),
        }
    }

    /// Returns the earliest future cached bucket reset for the quota group serving
    /// `model`, honoring the Argon tier fallback. Returns `None` when `model` is
    /// `None` so model-less RPCs never borrow a `gemini` bucket's reset timestamp.
    pub fn cached_reset_for_model(&self, model: Option<&str>, now: u64) -> Option<u64> {
        let model = model?;
        cached_group_reset_in(&self.quota_buckets, model_quota_group(model), now)
    }
}

/// Reason no account could be selected for a request.
#[derive(Debug, Clone)]
pub struct SelectionFailure {
    pub all_quota_only: bool,
    /// True when every account is known not to serve the requested model (captured
    /// `fetchAvailableModels` list excludes it or it is 404-marked) — the honest answer
    /// is upstream-style NOT_FOUND, not quota exhaustion.
    pub all_unsupported: bool,
    pub summary: String,
}

/// In-memory and disk-backed fill-first account pool.
#[derive(Debug)]
pub struct AccountStore {
    path: PathBuf,
    active_model: Option<String>,
    client_user_agent: Option<String>,
    auto_refresh: AutoRefreshConfig,
    pricing_overrides: BTreeMap<String, ModelPricing>,
    accounts: Vec<AccountRecord>,
    /// Per-account async mutexes serializing OAuth token refreshes (in-memory only,
    /// keyed by lowercased email) shared by proxy and probe refresh paths.
    refresh_locks:
        std::sync::Mutex<std::collections::HashMap<String, std::sync::Arc<tokio::sync::Mutex<()>>>>,
    /// Monotonic generation bumped on every captured persistence snapshot so
    /// saves run after releasing the outer `RwLock` never overwrite newer commits.
    save_generation: AtomicU64,
    /// Serializes disk persistence and tracks the highest committed generation.
    save_gate: Arc<tokio::sync::Mutex<u64>>,
}

/// Detached point-in-time snapshot of [`AccountStore`] ready to serialize and
/// atomically rename to disk after the outer `RwLock` guard is released.
#[derive(Debug)]
pub struct PersistSnapshot {
    path: PathBuf,
    generation: u64,
    state: StateFile,
    save_gate: Arc<tokio::sync::Mutex<u64>>,
}

impl PersistSnapshot {
    /// Atomically writes this snapshot to disk unless a newer generation was
    /// already committed, running JSON serialization on a blocking worker thread.
    pub async fn commit(self) -> Result<(), ProxyError> {
        self.commit_if(|| true).await
    }

    /// Atomically writes this snapshot to disk when `should_write()` still
    /// holds under the persistence gate (e.g. the process still owns `accounts.json`).
    pub async fn commit_if(self, should_write: impl FnOnce() -> bool) -> Result<(), ProxyError> {
        let mut last_committed = self.save_gate.lock().await;
        if !should_write() || self.generation <= *last_committed {
            return Ok(());
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).await?;
        }
        let state = self.state;
        let data = tokio::task::spawn_blocking(move || {
            let mut buf = serde_json::to_vec_pretty(&state)?;
            buf.push(b'\n');
            Ok::<Vec<u8>, ProxyError>(buf)
        })
        .await
        .map_err(|err| ProxyError::Io(std::io::Error::other(err.to_string())))??;

        let name = self
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "accounts.json".to_owned());
        let tmp = self.path.with_file_name(format!(
            "{}.{}.{}.tmp",
            name,
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let outcome = async {
            fs::write(&tmp, &data).await?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let perm = std::fs::Permissions::from_mode(0o600);
                fs::set_permissions(&tmp, perm).await?;
            }
            fs::rename(&tmp, &self.path).await
        }
        .await;
        if let Err(err) = outcome {
            let _ = fs::remove_file(&tmp).await;
            return Err(err.into());
        }
        *last_committed = self.generation;
        Ok(())
    }

    /// Persists this snapshot atomically, logging a `tracing::warn!` on I/O failure.
    pub async fn commit_logged(self) {
        self.commit_logged_if(|| true).await;
    }

    /// Persists this snapshot when `should_write()` still holds under the gate,
    /// logging a `tracing::warn!` on I/O failure instead of failing the caller.
    pub async fn commit_logged_if(self, should_write: impl FnOnce() -> bool) {
        let path = self.path.clone();
        if let Err(err) = self.commit_if(should_write).await {
            tracing::warn!(path = %path.display(), %err, "failed persisting account store to disk");
        }
    }
}

impl AccountStore {
    /// Loads the account state from disk, returning an empty store if the file does not exist.
    pub async fn load(path: PathBuf) -> Result<Self, ProxyError> {
        match fs::read(&path).await {
            Ok(bytes) => {
                let state: StateFile = serde_json::from_slice(&bytes)?;
                Ok(Self {
                    path,
                    active_model: state.active_model,
                    client_user_agent: state.client_user_agent,
                    auto_refresh: state.auto_refresh,
                    pricing_overrides: state.pricing_overrides,
                    accounts: state.accounts,
                    refresh_locks: std::sync::Mutex::new(std::collections::HashMap::new()),
                    save_generation: AtomicU64::new(0),
                    save_gate: Arc::new(tokio::sync::Mutex::new(0)),
                })
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                path,
                active_model: None,
                client_user_agent: None,
                auto_refresh: AutoRefreshConfig::default(),
                pricing_overrides: BTreeMap::new(),
                accounts: Vec::new(),
                refresh_locks: std::sync::Mutex::new(std::collections::HashMap::new()),
                save_generation: AtomicU64::new(0),
                save_gate: Arc::new(tokio::sync::Mutex::new(0)),
            }),
            Err(err) => Err(ProxyError::Io(err)),
        }
    }

    /// Creates an in-memory store bound to `path` (useful for tests).
    pub fn new(path: PathBuf, accounts: Vec<AccountRecord>) -> Self {
        Self {
            path,
            active_model: None,
            client_user_agent: None,
            auto_refresh: AutoRefreshConfig::default(),
            pricing_overrides: BTreeMap::new(),
            accounts,
            refresh_locks: std::sync::Mutex::new(std::collections::HashMap::new()),
            save_generation: AtomicU64::new(0),
            save_gate: Arc::new(tokio::sync::Mutex::new(0)),
        }
    }

    /// Returns the per-account async mutex serializing OAuth token refreshes for `email`.
    pub fn refresh_lock_for(&self, email: &str) -> std::sync::Arc<tokio::sync::Mutex<()>> {
        let key = email.to_ascii_lowercase();
        let mut map = self.refresh_locks.lock().unwrap_or_else(|e| e.into_inner());
        std::sync::Arc::clone(map.entry(key).or_default())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn active_model(&self) -> Option<&str> {
        self.active_model.as_deref()
    }

    /// Returns the most recently observed Antigravity CLI `User-Agent` fingerprint, if any.
    pub fn client_user_agent(&self) -> Option<&str> {
        self.client_user_agent.as_deref()
    }

    /// Records the latest Antigravity CLI `User-Agent` observed from live traffic,
    /// returning `true` when the persisted fingerprint changed.
    pub fn note_client_user_agent(&mut self, ua: &str) -> bool {
        let trimmed = ua.trim();
        if trimmed.is_empty() || self.client_user_agent.as_deref() == Some(trimmed) {
            return false;
        }
        self.client_user_agent = Some(trimmed.to_owned());
        true
    }

    pub fn auto_refresh(&self) -> &AutoRefreshConfig {
        &self.auto_refresh
    }

    pub fn pricing_overrides(&self) -> &BTreeMap<String, ModelPricing> {
        &self.pricing_overrides
    }

    /// Updates persisted runtime settings for 5-hour quota auto-refresh.
    pub fn update_auto_refresh(
        &mut self,
        enabled: Option<bool>,
        groups: Option<Vec<String>>,
        gemini_model: Option<String>,
        third_party_model: Option<String>,
    ) -> Result<AutoRefreshConfig, ProxyError> {
        let mut next = self.auto_refresh.clone();
        if let Some(en) = enabled {
            next.enabled = en;
        }
        if let Some(raw_groups) = groups {
            next.groups = AutoRefreshConfig::normalize_groups(&raw_groups)?;
        }
        if let Some(m) = gemini_model {
            let trimmed = m.trim();
            if trimmed.is_empty() {
                return Err(ProxyError::InvalidHttp(
                    "gemini_model must not be empty".to_owned(),
                ));
            }
            next.gemini_model = trimmed.to_owned();
        }
        if let Some(m) = third_party_model {
            let trimmed = m.trim();
            if trimmed.is_empty() {
                return Err(ProxyError::InvalidHttp(
                    "third_party_model must not be empty".to_owned(),
                ));
            }
            next.third_party_model = trimmed.to_owned();
        }
        self.auto_refresh = next.clone();
        Ok(next)
    }

    /// Lists all `(account, group, model)` pairs whose 5-hour or weekly window is currently idle/unstarted at `now`.
    pub fn auto_refresh_candidates(
        &self,
        cfg: &AutoRefreshConfig,
        now: u64,
    ) -> Vec<AutoRefreshCandidate> {
        let mut out = Vec::new();
        for acc in &self.accounts {
            for group in &cfg.groups {
                let Some(configured_model) = cfg.model_for_group(group) else {
                    continue;
                };
                let (model, state) = acc.evaluate_auto_refresh_window(
                    group,
                    configured_model,
                    &self.pricing_overrides,
                    now,
                );
                if let FiveHourWindowState::NeedsRefresh {
                    needs_quota_precheck,
                } = state
                {
                    out.push(AutoRefreshCandidate {
                        email: acc.email.clone(),
                        group: group.clone(),
                        model,
                        needs_quota_precheck,
                    });
                }
            }
        }
        out
    }

    /// Records that a real generation request succeeded on `(email, group)` at `now`,
    /// marking idle tracked 5h and weekly windows active without extending already-ticking windows.
    pub fn note_five_hour_activity(&mut self, email: &str, group: &str, now: u64) -> bool {
        let Some(acc) = self.find_mut(email) else {
            return false;
        };
        let bucket_5h_id = format!("{group}-5h");
        let bucket_weekly_id = format!("{group}-weekly");
        let changed_5h = auto_refresh_tracks_five_hour(group)
            && note_rolling_window_activity(
                &mut acc.five_hour_window_until,
                &acc.quota_buckets,
                group,
                &bucket_5h_id,
                FIVE_HOUR_WINDOW_SECS,
                FIVE_HOUR_IDLE_TOLERANCE_SECS,
                now,
            );
        let changed_weekly = note_rolling_window_activity(
            &mut acc.weekly_window_until,
            &acc.quota_buckets,
            group,
            &bucket_weekly_id,
            WEEKLY_WINDOW_SECS,
            WEEKLY_IDLE_TOLERANCE_SECS,
            now,
        );
        changed_5h || changed_weekly
    }

    /// Marks `(email, group)` as having started fresh tracked 5-hour and/or weekly windows at `now`
    /// without overwriting any already-active window reset timestamp.
    pub fn mark_five_hour_window_started(&mut self, email: &str, group: &str, now: u64) {
        let Some(acc) = self.find_mut(email) else {
            return;
        };
        let bucket_5h_id = format!("{group}-5h");
        let bucket_weekly_id = format!("{group}-weekly");
        let has_5h = auto_refresh_tracks_five_hour(group)
            && (acc.quota_buckets.is_empty()
                || acc
                    .quota_buckets
                    .iter()
                    .any(|b| b.bucket_id == bucket_5h_id));
        if has_5h
            && acc
                .five_hour_window_until
                .get(group)
                .is_none_or(|&until| until <= now)
        {
            acc.five_hour_window_until
                .insert(group.to_owned(), now.saturating_add(FIVE_HOUR_WINDOW_SECS));
        }
        let has_weekly = acc.quota_buckets.is_empty()
            || acc
                .quota_buckets
                .iter()
                .any(|b| b.bucket_id == bucket_weekly_id);
        if has_weekly
            && acc
                .weekly_window_until
                .get(group)
                .is_none_or(|&until| until <= now)
        {
            acc.weekly_window_until
                .insert(group.to_owned(), now.saturating_add(WEEKLY_WINDOW_SECS));
        }
    }

    /// Records the most recent model in use, preferring streaming generation turns over background calls.
    pub fn note_active_model(&mut self, model: &str, is_streaming: bool) -> bool {
        if !is_streaming && self.active_model.is_some() {
            return false;
        }
        if self.active_model.as_deref() == Some(model) {
            return false;
        }
        self.active_model = Some(model.to_owned());
        true
    }

    pub fn accounts(&self) -> &[AccountRecord] {
        &self.accounts
    }

    /// Captures a detached snapshot with a monotonic generation so callers can
    /// release `RwLock<AccountStore>` before serializing and writing to disk.
    pub fn snapshot_for_save(&self) -> PersistSnapshot {
        let generation = self.save_generation.fetch_add(1, Ordering::SeqCst) + 1;
        PersistSnapshot {
            path: self.path.clone(),
            generation,
            state: StateFile {
                version: 1,
                active_model: self.active_model.clone(),
                client_user_agent: self.client_user_agent.clone(),
                auto_refresh: self.auto_refresh.clone(),
                pricing_overrides: self.pricing_overrides.clone(),
                accounts: self.accounts.clone(),
            },
            save_gate: Arc::clone(&self.save_gate),
        }
    }

    /// Atomically writes the current state to disk with restrictive permissions (`0600` on Unix).
    pub async fn save(&self) -> Result<(), ProxyError> {
        self.snapshot_for_save().commit().await
    }

    /// Persists state atomically, logging a `tracing::warn!` on I/O failure instead of failing the caller.
    pub async fn save_logged(&self) {
        self.snapshot_for_save().commit_logged().await;
    }

    /// Picks the eligible account with the widest captured model catalog for
    /// `fetchAvailableModels`-style requests, so the client's model list reflects the
    /// pool's full capability rather than whichever account happens to be fill-first
    /// (e.g. an Ultra account behind five Pro accounts still answers the catalog).
    /// When a strictly higher-tier account has no captured catalog yet (for instance
    /// after a plan upgrade invalidated its previous capture), it is selected first so
    /// its wider catalog can be captured. Equal-width ties prefer higher tier, then a
    /// fresh access token, then the lowest index; returns `None` when no account is
    /// currently usable at all.
    pub fn select_for_model_catalog(
        &mut self,
        excluded: &HashSet<String>,
        now: u64,
    ) -> Option<AccountSnapshot> {
        for acc in &mut self.accounts {
            acc.prune_expired(now);
        }
        let max_captured_tier = self
            .accounts
            .iter()
            .filter(|acc| {
                !excluded.contains(&acc.email)
                    && acc.is_eligible_at(None, now)
                    && acc.available_models.is_some()
            })
            .map(AccountRecord::tier_rank)
            .max();
        if let Some(captured_tier) = max_captured_tier {
            let mut uncaptured: Option<(usize, u8, bool)> = None;
            for (idx, acc) in self.accounts.iter().enumerate() {
                if excluded.contains(&acc.email)
                    || !acc.is_eligible_at(None, now)
                    || acc.available_models.is_some()
                {
                    continue;
                }
                let rank = acc.tier_rank();
                if rank <= captured_tier {
                    continue;
                }
                let fresh_token = acc.expires_at_unix > now.saturating_add(60);
                if uncaptured.is_none_or(|(_, best_rank, best_fresh)| {
                    (rank, fresh_token) > (best_rank, best_fresh)
                }) {
                    uncaptured = Some((idx, rank, fresh_token));
                }
            }
            if let Some((idx, _, _)) = uncaptured {
                return Some(AccountSnapshot::from_record(idx, &self.accounts[idx]));
            }
        }
        let mut best: Option<(usize, usize, u8, bool)> = None;
        for (idx, acc) in self.accounts.iter().enumerate() {
            if excluded.contains(&acc.email) || !acc.is_eligible_at(None, now) {
                continue;
            }
            let size = acc.available_models.as_ref().map_or(0, |m| m.len());
            let rank = acc.tier_rank();
            let fresh_token = acc.expires_at_unix > now.saturating_add(60);
            if best.is_none_or(|(_, best_size, best_rank, best_fresh)| {
                (size, rank, fresh_token) > (best_size, best_rank, best_fresh)
            }) {
                best = Some((idx, size, rank, fresh_token));
            }
        }
        best.map(|(idx, _, _, _)| AccountSnapshot::from_record(idx, &self.accounts[idx]))
    }

    /// Picks the lowest-index account eligible for `model` that is not in `excluded`.
    pub fn select_fill_first(
        &mut self,
        model: Option<&str>,
        excluded: &HashSet<String>,
        now: u64,
    ) -> Result<AccountSnapshot, SelectionFailure> {
        self.select_fill_first_with_preference(model, None, excluded, now)
    }

    /// Picks `preferred_email` when it is eligible for `model` and not in `excluded`,
    /// falling back to the lowest-index eligible account otherwise.
    pub fn select_fill_first_with_preference(
        &mut self,
        model: Option<&str>,
        preferred_email: Option<&str>,
        excluded: &HashSet<String>,
        now: u64,
    ) -> Result<AccountSnapshot, SelectionFailure> {
        for acc in &mut self.accounts {
            acc.prune_expired(now);
        }

        if let Some(preferred) = preferred_email
            && let Some((idx, acc)) = self
                .accounts
                .iter()
                .enumerate()
                .find(|(_, a)| a.email.eq_ignore_ascii_case(preferred))
            && !excluded.contains(&acc.email)
            && acc.is_eligible_at(model, now)
        {
            return Ok(AccountSnapshot::from_record(idx, acc));
        }

        for (idx, acc) in self.accounts.iter().enumerate() {
            if excluded.contains(&acc.email) {
                continue;
            }
            if acc.is_eligible_at(model, now) {
                return Ok(AccountSnapshot::from_record(idx, acc));
            }
        }

        if self.accounts.is_empty() {
            return Err(SelectionFailure {
                all_quota_only: false,
                all_unsupported: false,
                summary: "no Google accounts logged in; run `agy-proxy login` first".to_owned(),
            });
        }

        // Permanently banned accounts can never serve another request, so they must
        // not distort the error classification for the rest of the pool.
        let non_banned: Vec<&AccountRecord> = self
            .accounts
            .iter()
            .filter(|a| a.disabled_kind != Some(DisableKind::Banned))
            .collect();
        let all_unsupported = model.is_some_and(|m| {
            !non_banned.is_empty() && non_banned.iter().all(|a| !a.supports_model(m))
        });
        // Every capable non-banned account failed selection solely on quota cooldowns
        // (or exclusion): no disabled or recovery-pending account among them.
        let all_quota_only = {
            let mut capable = non_banned
                .iter()
                .filter(|a| model.is_none_or(|m| a.supports_model(m)))
                .peekable();
            capable.peek().is_some()
                && capable.all(|a| !a.is_account_disabled_at(now) && !a.pending_recovery_test)
        };
        let details: Vec<String> = self
            .accounts
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let unsupported = model
                    .filter(|m| !a.supports_model(m))
                    .map(|m| format!(" (no {m})"))
                    .unwrap_or_default();
                format!(
                    "[{i}] {}: {}{unsupported}",
                    a.email,
                    a.status_summary_at(now)
                )
            })
            .collect();

        Err(SelectionFailure {
            all_quota_only,
            all_unsupported,
            summary: details.join("; "),
        })
    }

    /// Returns whether `email` is eligible to serve `model` at `now`.
    pub fn is_account_eligible(&self, email: &str, model: Option<&str>, now: u64) -> bool {
        self.accounts
            .iter()
            .find(|a| a.email.eq_ignore_ascii_case(email))
            .is_some_and(|a| a.is_eligible_at(model, now))
    }

    /// Returns true if any non-excluded account is eligible for `model` at `now`.
    pub fn has_eligible_for(
        &self,
        model: Option<&str>,
        excluded: &HashSet<String>,
        now: u64,
    ) -> bool {
        self.accounts
            .iter()
            .any(|a| !excluded.contains(&a.email) && a.is_eligible_at(model, now))
    }

    /// Returns true if a non-excluded, non-disabled account supporting `model` has a
    /// strictly higher subscription tier than `current_email`.
    pub(crate) fn has_higher_tier_usage_fallback(
        &self,
        current_email: &str,
        model: &str,
        excluded: &HashSet<String>,
        now: u64,
    ) -> bool {
        let current_rank = self
            .accounts
            .iter()
            .find(|a| a.email.eq_ignore_ascii_case(current_email))
            .map_or(0, AccountRecord::tier_rank);
        self.accounts.iter().any(|a| {
            !excluded.contains(&a.email)
                && a.is_eligible_at(None, now)
                && a.supports_model(model)
                && a.tier_rank() > current_rank
        })
    }

    /// Routes `/usage` and metadata queries to the active model's fill-first account.
    /// When every account capable of serving `active_model` is cooled down, falls back
    /// to the highest-tier non-disabled account that supports `active_model` (preferring
    /// Ultra over Pro/Free, then earliest reset, then lowest index), only widening to
    /// accounts that do not support `active_model` if none support it at all.
    pub fn select_for_usage_or_metadata(
        &mut self,
        active_model: Option<&str>,
        excluded: &HashSet<String>,
        now: u64,
    ) -> Result<AccountSnapshot, SelectionFailure> {
        match self.select_fill_first(active_model, excluded, now) {
            Ok(snap) => Ok(snap),
            Err(err) => {
                let Some(model) = active_model else {
                    return Err(err);
                };
                let pick_best = |require_support: bool| {
                    self.accounts
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| {
                            !excluded.contains(&a.email)
                                && a.is_eligible_at(None, now)
                                && (!require_support || a.supports_model(model))
                        })
                        .min_by_key(|(idx, a)| {
                            (
                                std::cmp::Reverse(a.tier_rank()),
                                a.cooldown_until_for(model, now).unwrap_or(0),
                                *idx,
                            )
                        })
                };
                if let Some((idx, acc)) = pick_best(true).or_else(|| pick_best(false)) {
                    return Ok(AccountSnapshot::from_record(idx, acc));
                }
                Err(err)
            }
        }
    }

    /// Inserts or updates an account (preserving priority order, usage, and label for existing emails).
    pub fn upsert_account(&mut self, mut record: AccountRecord) -> usize {
        if let Some((idx, slot)) = self
            .accounts
            .iter_mut()
            .enumerate()
            .find(|(_, a)| a.email.eq_ignore_ascii_case(&record.email))
        {
            if record.label.is_none() {
                record.label = slot.label.clone();
            }
            record.usage = slot.usage.clone();
            record.quota_buckets = slot.quota_buckets.clone();
            // Catalog validity is scoped to the account tier: keep the old capture only
            // when the incoming record agrees on the tier, or when it carries no tier at
            // all (a fresh OAuth record adopts the slot's observed tier, so the next
            // loadCodeAssist still compares against it and invalidates on plan changes).
            // A slot whose tier was never observed leaves the old catalog's provenance
            // unverifiable, so it must not survive a re-login either.
            let keep_slot_catalog = match (&record.account_tier, &slot.account_tier) {
                (Some(new_tier), Some(old_tier)) => new_tier == old_tier,
                (None, Some(_)) => true,
                (_, None) => false,
            };
            if keep_slot_catalog {
                if record.account_tier.is_none() {
                    record.account_tier = slot.account_tier.clone();
                }
                record.available_models = slot.available_models.clone();
                record.catalog_response = slot.catalog_response.clone();
                record.unsupported_models = slot.unsupported_models.clone();
            }
            record.five_hour_window_until = slot.five_hour_window_until.clone();
            record.weekly_window_until = slot.weekly_window_until.clone();
            record.weekly_usage = slot.weekly_usage.clone();
            *slot = record;
            return idx;
        }
        self.accounts.push(record);
        self.accounts.len() - 1
    }

    pub fn update_token(&mut self, email: &str, access_token: String, expires_at_unix: u64) {
        if let Some(acc) = self.find_mut(email) {
            acc.access_token = access_token;
            acc.expires_at_unix = expires_at_unix;
        }
    }

    pub fn update_project(&mut self, email: &str, project_id: String) -> bool {
        if let Some(acc) = self.find_mut(email)
            && acc.project_id != project_id
        {
            acc.project_id = project_id;
            return true;
        }
        false
    }

    /// Records the tier `loadCodeAssist` reports for this account. When the tier
    /// changes (plan upgrade/downgrade), the captured model catalog is invalidated:
    /// `available_models` is reset to unknown so selection is permissive until the
    /// next `fetchAvailableModels` re-captures the catalog under the new tier.
    /// Returns `true` when the stored tier changed.
    pub fn update_account_tier(&mut self, email: &str, tier: &str) -> bool {
        let Some(acc) = self.find_mut(email) else {
            return false;
        };
        if acc.account_tier.as_deref() == Some(tier) {
            return false;
        }
        if let Some(old) = acc.account_tier.take() {
            tracing::info!(
                %email,
                old_tier = %old,
                new_tier = %tier,
                "account tier changed; invalidating captured model catalog"
            );
            acc.available_models = None;
            acc.catalog_response = None;
            acc.unsupported_models.clear();
        }
        acc.account_tier = Some(tier.to_owned());
        true
    }

    /// Updates the account's advertised model set from a `fetchAvailableModels` response,
    /// clearing any 404 marks for models the upstream now advertises again.
    ///
    /// An `authoritative` response (the CLI `User-Agent` receives the full catalog)
    /// replaces the captured set and stores `raw_catalog` as the catalog snapshot.
    /// A non-authoritative response (some IDE `User-Agent`s only receive a subset of
    /// their account's catalog) merges into an existing set so a narrow client list
    /// can never shrink a previously captured full catalog — and never replaces an
    /// existing `catalog_response` snapshot.
    pub fn update_model_catalog(
        &mut self,
        email: &str,
        models: BTreeSet<String>,
        raw_catalog: Option<serde_json::Value>,
        authoritative: bool,
    ) {
        let Some(acc) = self.find_mut(email) else {
            return;
        };
        acc.unsupported_models.retain(|m| !models.contains(m));
        if authoritative || acc.available_models.is_none() {
            acc.available_models = Some(models);
            if raw_catalog.is_some() {
                acc.catalog_response = raw_catalog;
            }
        } else {
            if let Some(existing) = acc.available_models.as_mut() {
                existing.extend(models);
            }
            if acc.catalog_response.is_none() {
                acc.catalog_response = raw_catalog;
            }
        }
    }

    /// Authoritatively replaces the account's advertised model set; shorthand for
    /// `update_model_catalog` without a raw payload.
    pub fn update_available_models(&mut self, email: &str, models: BTreeSet<String>) {
        self.update_model_catalog(email, models, None, true);
    }

    /// Permanently records `model` as unservable on this account's tier after an upstream 404.
    pub fn mark_model_unsupported(&mut self, email: &str, model: &str) {
        if let Some(acc) = self.find_mut(email) {
            acc.unsupported_models.insert(model.to_owned());
        }
    }

    pub fn record_usage(&mut self, email: &str, model: Option<&str>, delta: &UsageDelta, now: u64) {
        if let Some(acc) = self.find_mut(email) {
            acc.usage.requests = acc.usage.requests.saturating_add(1);
            let non_cached = delta.prompt_tokens.saturating_sub(delta.cached_tokens);
            acc.usage.input_tokens = acc.usage.input_tokens.saturating_add(non_cached);
            acc.usage.cached_tokens = acc.usage.cached_tokens.saturating_add(delta.cached_tokens);
            acc.usage.output_tokens = acc.usage.output_tokens.saturating_add(delta.output_tokens);
            acc.usage.thoughts_tokens = acc
                .usage
                .thoughts_tokens
                .saturating_add(delta.thoughts_tokens);
            acc.usage.last_used_unix = Some(now);
            if let Some(m) = model {
                acc.usage.last_model = Some(m.to_owned());
            }

            let model_key = model
                .map(normalize_model_id)
                .filter(|m| !m.is_empty())
                .unwrap_or("unknown")
                .to_owned();
            let bucket_id = match model {
                Some(m) => weekly_bucket_id_for_model(m, &acc.quota_buckets),
                None => "gemini-weekly".to_owned(),
            };
            let cached_fresh = acc
                .quota_buckets
                .iter()
                .find(|b| b.bucket_id == bucket_id)
                .filter(|b| {
                    b.remaining_fraction >= FULL_CYCLE_BASELINE_MIN
                        && b.reset_at_unix.is_none_or(|ts| ts > now)
                })
                .map(|b| b.reset_at_unix);

            let cycle = acc.weekly_usage.entry(bucket_id).or_default();
            if cycle.reset_at_unix.is_some_and(|r| r <= now) {
                *cycle = WeeklyCycleUsage {
                    baseline_fraction: Some(1.0),
                    ..WeeklyCycleUsage::default()
                };
            } else if cycle.baseline_fraction.is_none()
                && cycle.by_model.is_empty()
                && let Some(reset_at) = cached_fresh
            {
                cycle.baseline_fraction = Some(1.0);
                cycle.reset_at_unix = reset_at;
            }
            cycle
                .by_model
                .entry(model_key)
                .or_default()
                .add_delta(delta);
        }
    }

    /// Updates observed upstream quota buckets, sets each group's cooldown to the
    /// authoritative furthest `reset_at` among its currently exhausted buckets, clears
    /// group cooldowns (plus stale per-model cooldowns on reset) once every bucket in
    /// a group reports remaining quota again, and clears stale untyped `global_cooldown`
    /// once a non-empty live quota summary establishes authoritative per-group state.
    pub fn update_quota_buckets(&mut self, email: &str, buckets: Vec<QuotaBucket>, now: u64) {
        let Some(acc) = self.find_mut(email) else {
            return;
        };
        for &group in QUOTA_GROUPS {
            let mut saw_group = false;
            let mut has_exhausted = false;
            let mut max_exhausted_reset: Option<(u64, String)> = None;
            for b in buckets
                .iter()
                .filter(|b| bucket_quota_group(&b.bucket_id) == group)
            {
                saw_group = true;
                if b.remaining_fraction <= 0.0 {
                    has_exhausted = true;
                    if let Some(reset_at) = b.reset_at_unix
                        && reset_at > now
                        && max_exhausted_reset
                            .as_ref()
                            .is_none_or(|(ts, _)| reset_at > *ts)
                    {
                        max_exhausted_reset = Some((reset_at, b.bucket_id.clone()));
                    }
                }
            }
            if let Some((reset_at, exhausted_bucket_id)) = max_exhausted_reset {
                // The /usage reset timestamp is authoritative: overwrite whatever stale
                // longer or shorter cooldown was recorded for the group before.
                acc.group_cooldowns.insert(
                    group.to_owned(),
                    CooldownInfo {
                        until_unix: reset_at,
                        reason: format!("{exhausted_bucket_id} remaining=0%"),
                        cause: None,
                    },
                );
            } else if saw_group && !has_exhausted {
                let had_group_cooldown = acc.group_cooldowns.remove(group).is_some();
                let had_zero_bucket = acc.quota_buckets.iter().any(|b| {
                    bucket_quota_group(&b.bucket_id) == group && b.remaining_fraction <= 0.0
                });
                if had_group_cooldown || had_zero_bucket {
                    acc.model_cooldowns.retain(|m, _| {
                        effective_quota_group_for_buckets(m, &buckets) != group
                            && model_quota_group(m) != group
                    });
                }
            }
            if auto_refresh_tracks_five_hour(group) {
                let bucket_5h_id = format!("{group}-5h");
                sync_rolling_window_until(
                    &mut acc.five_hour_window_until,
                    &buckets,
                    group,
                    &bucket_5h_id,
                    FIVE_HOUR_WINDOW_SECS,
                    FIVE_HOUR_IDLE_TOLERANCE_SECS,
                    now,
                );
            } else {
                acc.five_hour_window_until.remove(group);
            }
            let bucket_weekly_id = format!("{group}-weekly");
            sync_rolling_window_until(
                &mut acc.weekly_window_until,
                &buckets,
                group,
                &bucket_weekly_id,
                WEEKLY_WINDOW_SECS,
                WEEKLY_IDLE_TOLERANCE_SECS,
                now,
            );
        }
        // Tiers without a dedicated Argon bucket (Ultra/Free) draw Argon usage from the
        // `gemini` pool, so `argon` never appears as its own group in the loop above and
        // a stranded `argon` group cooldown (captured under a Pro plan or an older
        // refresh) would linger forever. Drop it once the gemini buckets it actually
        // draws from are healthy again.
        if !buckets.is_empty()
            && !has_dedicated_argon_bucket(&buckets)
            && !buckets.iter().any(|b| {
                bucket_quota_group(&b.bucket_id) == "gemini" && b.remaining_fraction <= 0.0
            })
        {
            acc.group_cooldowns.remove("argon");
        }
        if !buckets.is_empty()
            && acc
                .global_cooldown
                .as_ref()
                .is_some_and(|c| c.cause.is_none())
        {
            acc.global_cooldown = None;
        }
        sync_weekly_usage_with_buckets(&mut acc.weekly_usage, &buckets, now);
        acc.quota_buckets = buckets;
    }

    pub fn mark_model_cooldown(
        &mut self,
        email: &str,
        model: &str,
        duration: Duration,
        reason: String,
        now: u64,
    ) {
        if let Some(acc) = self.find_mut(email) {
            let until = now.saturating_add(duration.as_secs().max(1));
            acc.model_cooldowns.insert(
                model.to_owned(),
                CooldownInfo {
                    until_unix: until,
                    reason,
                    cause: None,
                },
            );
        }
    }

    pub fn mark_group_cooldown(
        &mut self,
        email: &str,
        group: &str,
        duration: Duration,
        reason: String,
        now: u64,
    ) {
        if let Some(acc) = self.find_mut(email) {
            let until = now.saturating_add(duration.as_secs().max(1));
            acc.group_cooldowns.insert(
                group.to_owned(),
                CooldownInfo {
                    until_unix: until,
                    reason,
                    cause: None,
                },
            );
        }
    }

    pub fn mark_global_cooldown(
        &mut self,
        email: &str,
        duration: Duration,
        reason: String,
        now: u64,
    ) {
        if let Some(acc) = self.find_mut(email) {
            let until = now.saturating_add(duration.as_secs().max(1));
            acc.global_cooldown = Some(CooldownInfo {
                until_unix: until,
                reason,
                cause: None,
            });
        }
    }

    /// Temporarily cools an account after an upstream location-ineligibility rejection.
    pub fn mark_location_cooldown(
        &mut self,
        email: &str,
        duration: Duration,
        reason: String,
        now: u64,
    ) {
        if let Some(acc) = self.find_mut(email) {
            let until = now.saturating_add(duration.as_secs().max(1));
            acc.global_cooldown = Some(CooldownInfo {
                until_unix: until,
                reason,
                cause: Some(CooldownCause::LocationUnavailable),
            });
        }
    }

    /// Clears a location-ineligibility global cooldown once the account serves a quota
    /// summary successfully again.
    pub fn clear_location_cooldown(&mut self, email: &str) -> bool {
        if let Some(acc) = self.find_mut(email)
            && acc
                .global_cooldown
                .as_ref()
                .is_some_and(|c| c.cause == Some(CooldownCause::LocationUnavailable))
        {
            acc.global_cooldown = None;
            return true;
        }
        false
    }

    /// Permanently bans (`DisableKind::Banned`) or temporarily disables an account.
    /// Context-loss disables require passing a recovery probe once their cooldown expires.
    pub fn disable_account(
        &mut self,
        target: &str,
        kind: DisableKind,
        duration: Duration,
        reason: String,
        now: u64,
    ) -> Result<String, ProxyError> {
        let idx = self.resolve_index(target)?;
        let acc = &mut self.accounts[idx];
        match kind {
            DisableKind::Banned => {
                acc.disabled_until_unix = Some(u64::MAX);
                acc.pending_recovery_test = false;
            }
            DisableKind::VerificationRequired => {
                acc.disabled_until_unix = None;
                acc.pending_recovery_test = false;
            }
            DisableKind::ContextLoss => {
                acc.disabled_until_unix = Some(now.saturating_add(duration.as_secs().max(1)));
                acc.pending_recovery_test = true;
            }
            DisableKind::Manual => {
                acc.disabled_until_unix = Some(now.saturating_add(duration.as_secs().max(1)));
                acc.pending_recovery_test = false;
            }
        }
        acc.disabled_kind = Some(kind);
        acc.disabled_reason = Some(reason);
        Ok(acc.email.clone())
    }

    /// Clears `DisableKind::VerificationRequired` once an account passes `/usage` or eligibility.
    pub fn clear_verification_required(&mut self, email: &str) -> bool {
        if let Some(acc) = self.find_mut(email)
            && acc.disabled_kind == Some(DisableKind::VerificationRequired)
        {
            acc.disabled_until_unix = None;
            acc.disabled_kind = None;
            acc.disabled_reason = None;
            acc.pending_recovery_test = false;
            return true;
        }
        false
    }

    /// Re-enables a disabled account and optionally clears active cooldowns.
    pub fn enable_account(
        &mut self,
        target: &str,
        clear_cooldowns: bool,
    ) -> Result<String, ProxyError> {
        let idx = self.resolve_index(target)?;
        let acc = &mut self.accounts[idx];
        acc.disabled_until_unix = None;
        acc.disabled_kind = None;
        acc.disabled_reason = None;
        acc.pending_recovery_test = false;
        if clear_cooldowns {
            acc.global_cooldown = None;
            acc.group_cooldowns.clear();
            acc.model_cooldowns.clear();
        }
        Ok(acc.email.clone())
    }

    /// Returns an immutable snapshot for `target` (email, label, or 0-based index).
    pub fn snapshot_for_target(&self, target: &str) -> Result<AccountSnapshot, ProxyError> {
        let idx = self.resolve_index(target)?;
        Ok(AccountSnapshot::from_record(idx, &self.accounts[idx]))
    }

    /// Prunes expired disables/cooldowns and returns accounts awaiting a recovery verification test.
    pub fn accounts_pending_recovery_at(&mut self, now: u64) -> Vec<AccountSnapshot> {
        let mut out = Vec::new();
        for (idx, acc) in self.accounts.iter_mut().enumerate() {
            acc.prune_expired(now);
            if acc.pending_recovery_test
                && acc.disabled_kind != Some(DisableKind::Banned)
                && !acc.is_account_disabled_at(now)
            {
                out.push(AccountSnapshot::from_record(idx, acc));
            }
        }
        out
    }

    /// Marks a `PENDING_RECOVERY_TEST` account as verified healthy and eligible again.
    /// Permanent bans and manual disables are deliberate operator-visible states a
    /// passing probe must not clear; only the recovery flag drops in those cases.
    pub fn mark_recovery_passed(&mut self, email: &str) {
        if let Some(acc) = self.find_mut(email) {
            if !matches!(
                acc.disabled_kind,
                Some(DisableKind::Banned | DisableKind::Manual)
            ) {
                acc.disabled_until_unix = None;
                acc.disabled_kind = None;
                acc.disabled_reason = None;
            }
            acc.pending_recovery_test = false;
        }
    }

    /// Moves `target` to index 0 (highest fill-first priority).
    pub fn promote_account(&mut self, target: &str) -> Result<String, ProxyError> {
        let idx = self.resolve_index(target)?;
        let rec = self.accounts.remove(idx);
        let email = rec.email.clone();
        self.accounts.insert(0, rec);
        Ok(email)
    }

    pub fn remove_account(&mut self, target: &str) -> Result<String, ProxyError> {
        let idx = self.resolve_index(target)?;
        Ok(self.accounts.remove(idx).email)
    }

    fn find_mut(&mut self, email: &str) -> Option<&mut AccountRecord> {
        self.accounts
            .iter_mut()
            .find(|a| a.email.eq_ignore_ascii_case(email))
    }

    pub fn resolve_index(&self, target: &str) -> Result<usize, ProxyError> {
        if let Ok(idx) = target.parse::<usize>()
            && idx < self.accounts.len()
        {
            return Ok(idx);
        }
        self.accounts
            .iter()
            .position(|a| {
                a.email.eq_ignore_ascii_case(target)
                    || a.label
                        .as_deref()
                        .is_some_and(|l| l.eq_ignore_ascii_case(target))
            })
            .ok_or_else(|| ProxyError::AccountNotFound(target.to_owned()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RollingWindowState {
    Active { reset_at_unix: u64 },
    NeedsRefresh { needs_quota_precheck: bool },
}

fn eval_rolling_bucket_state(
    bucket: &QuotaBucket,
    tracked_until: Option<u64>,
    window_secs: u64,
    idle_tolerance_secs: u64,
    now: u64,
) -> RollingWindowState {
    if let Some(until) = tracked_until
        && until > now
    {
        return RollingWindowState::Active {
            reset_at_unix: until,
        };
    }

    if bucket.remaining_fraction < 1.0 {
        return match bucket.reset_at_unix {
            Some(reset_ts) if reset_ts > now => RollingWindowState::Active {
                reset_at_unix: reset_ts,
            },
            Some(_) => RollingWindowState::NeedsRefresh {
                needs_quota_precheck: true,
            },
            None => {
                let est_until = bucket.updated_at_unix.saturating_add(window_secs);
                if est_until > now {
                    RollingWindowState::Active {
                        reset_at_unix: est_until,
                    }
                } else {
                    RollingWindowState::NeedsRefresh {
                        needs_quota_precheck: true,
                    }
                }
            }
        };
    }

    match bucket.reset_at_unix {
        Some(reset_ts) if reset_ts <= now => RollingWindowState::NeedsRefresh {
            needs_quota_precheck: true,
        },
        Some(reset_ts) => {
            let window_delta = reset_ts.saturating_sub(bucket.updated_at_unix);
            if window_delta < window_secs - idle_tolerance_secs {
                RollingWindowState::Active {
                    reset_at_unix: reset_ts,
                }
            } else {
                let stale = now.saturating_sub(bucket.updated_at_unix) > WINDOW_PRECHECK_STALE_SECS;
                RollingWindowState::NeedsRefresh {
                    needs_quota_precheck: stale,
                }
            }
        }
        None => {
            let stale = now.saturating_sub(bucket.updated_at_unix) > WINDOW_PRECHECK_STALE_SECS;
            RollingWindowState::NeedsRefresh {
                needs_quota_precheck: stale,
            }
        }
    }
}

fn sync_rolling_window_until(
    tracked: &mut BTreeMap<String, u64>,
    buckets: &[QuotaBucket],
    group: &str,
    bucket_id: &str,
    window_secs: u64,
    idle_tolerance_secs: u64,
    now: u64,
) {
    let Some(b) = buckets.iter().find(|b| b.bucket_id == bucket_id) else {
        if !buckets.is_empty() {
            tracked.remove(group);
        }
        return;
    };
    let is_ticking = match b.reset_at_unix {
        Some(reset_ts) if reset_ts > now => {
            b.remaining_fraction < 1.0
                || reset_ts.saturating_sub(now) < window_secs - idle_tolerance_secs
        }
        _ => false,
    };
    if is_ticking && let Some(reset_ts) = b.reset_at_unix {
        tracked.insert(group.to_owned(), reset_ts);
    } else {
        let keep_recent = tracked.get(group).copied().is_some_and(|until| {
            until > now
                && b.reset_at_unix
                    .is_none_or(|ts| ts <= until.saturating_add(WINDOW_POST_START_GRACE_SECS))
        });
        if !keep_recent {
            tracked.remove(group);
        }
    }
}

fn note_rolling_window_activity(
    tracked: &mut BTreeMap<String, u64>,
    buckets: &[QuotaBucket],
    group: &str,
    bucket_id: &str,
    window_secs: u64,
    idle_tolerance_secs: u64,
    now: u64,
) -> bool {
    if tracked.get(group).is_some_and(|&until| until > now) {
        return false;
    }
    if let Some(b) = buckets.iter().find(|b| b.bucket_id == bucket_id) {
        if let Some(reset_ts) = b.reset_at_unix
            && reset_ts > now
            && (b.remaining_fraction < 1.0
                || reset_ts.saturating_sub(b.updated_at_unix) < window_secs - idle_tolerance_secs)
        {
            tracked.insert(group.to_owned(), reset_ts);
            return true;
        }
        tracked.insert(group.to_owned(), now.saturating_add(window_secs));
        return true;
    }
    if buckets.is_empty() {
        tracked.insert(group.to_owned(), now.saturating_add(window_secs));
        return true;
    }
    false
}

/// Identifies internal, multimodal, or orchestrator model IDs that should not be picked
/// as general text warmup/probe fallbacks when regular chat models exist.
fn is_auxiliary_model(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.contains("orchestrator")
        || lower.contains("image")
        || lower.contains("worker")
        || lower.contains("sonar")
        || lower.contains("tiered")
        || lower.starts_with("tab_")
        || lower.contains("audio")
        || lower.contains("embedding")
}

/// Ranks candidate warmup models lowest-cost first: non-auxiliary chat models,
/// then lowest known input price, then lightweight model family / `-low` effort tier.
fn warmup_model_rank<'a>(
    id: &'a str,
    pricing_overrides: &BTreeMap<String, ModelPricing>,
) -> (bool, u64, u8, u8, &'a str) {
    let lower = id.to_ascii_lowercase();
    let is_aux = is_auxiliary_model(id);
    let price_millicents = pricing_for_model(id, pricing_overrides)
        .map_or(u64::MAX, |p| (p.input_per_mtok * 1_000.0).round() as u64);
    let family_tier = if lower.contains("lite")
        || lower.contains("flash")
        || lower.contains("hydrogen")
        || lower.contains("haiku")
    {
        0
    } else if lower.contains("sonnet") || lower.contains("mini") {
        1
    } else {
        2
    };
    let effort_tier = if lower.ends_with("-low") {
        0
    } else if lower.ends_with("-medium") {
        1
    } else if lower.ends_with("-high") {
        3
    } else if lower.ends_with("-xhigh") || lower.ends_with("-max") {
        4
    } else {
        2
    };
    (is_aux, price_millicents, family_tier, effort_tier, id)
}

/// Ranks fallback probe models preferring standard `-medium` non-lite chat models.
fn probe_fallback_model_rank<'a>(
    id: &'a str,
    _pricing_overrides: &BTreeMap<String, ModelPricing>,
) -> (bool, u8, &'a str) {
    let lower = id.to_ascii_lowercase();
    let is_lite = lower.contains("lite");
    let effort_tier = if lower.ends_with("-medium") {
        0
    } else if lower.ends_with("-low") {
        2
    } else if lower.ends_with("-high") {
        3
    } else if lower.ends_with("-xhigh") || lower.ends_with("-max") {
        4
    } else {
        1
    };
    (is_lite, effort_tier, id)
}

/// Synchronizes per-bucket weekly cycle trackers against a fresh `retrieveUserQuotaSummary`
/// snapshot, handling cycle rollovers, mid-week baselines, and Argon-to-Gemini pool merging.
fn sync_weekly_usage_with_buckets(
    weekly_usage: &mut BTreeMap<String, WeeklyCycleUsage>,
    buckets: &[QuotaBucket],
    now: u64,
) {
    // On tiers without a dedicated Argon weekly bucket (Ultra/Free), any Argon traffic
    // recorded before the first `/usage` probe actually drew from `gemini-weekly`.
    if !buckets.is_empty()
        && !has_dedicated_argon_bucket(buckets)
        && buckets.iter().any(|b| b.bucket_id == "gemini-weekly")
        && let Some(orphaned) = weekly_usage.remove("gemini-argon-wtu-weekly")
        && orphaned.synced_fraction.is_none()
        && !orphaned.by_model.is_empty()
    {
        let gemini = weekly_usage.entry("gemini-weekly".to_owned()).or_default();
        for (model, counters) in orphaned.by_model {
            gemini
                .by_model
                .entry(model)
                .or_default()
                .add_counters(&counters);
        }
    }

    for b in buckets.iter().filter(|b| is_weekly_bucket(&b.bucket_id)) {
        let new_frac = b.remaining_fraction.clamp(0.0, 1.0);
        let entry = weekly_usage.entry(b.bucket_id.clone()).or_default();

        let replenished = entry
            .synced_fraction
            .is_some_and(|prev| new_frac > prev + WEEKLY_REPLENISH_JUMP);
        let was_ticking = entry
            .synced_fraction
            .is_some_and(|prev| prev < FULL_CYCLE_BASELINE_MIN);
        let reset_jumped = match (entry.reset_at_unix, b.reset_at_unix) {
            (Some(old_r), Some(new_r)) => {
                was_ticking && new_r > old_r.saturating_add(WEEKLY_RESET_JITTER_SECS)
            }
            _ => false,
        };
        let old_expired = entry.reset_at_unix.is_some_and(|old_r| old_r <= now)
            && b.reset_at_unix.is_some_and(|new_r| new_r > now);

        if replenished || reset_jumped || old_expired {
            *entry = WeeklyCycleUsage::default();
        }

        if entry.baseline_fraction.is_none() {
            if new_frac >= FULL_CYCLE_BASELINE_MIN {
                entry.baseline_fraction = Some(1.0);
                entry.baseline_by_model.clear();
            } else {
                entry.baseline_fraction = Some(new_frac);
                entry.baseline_by_model = entry.by_model.clone();
            }
        } else if entry.by_model.is_empty() && new_frac >= FULL_CYCLE_BASELINE_MIN {
            entry.baseline_fraction = Some(1.0);
            entry.baseline_by_model.clear();
        }

        entry.reset_at_unix = b.reset_at_unix.or(entry.reset_at_unix);
        entry.synced_fraction = Some(new_frac);
        entry.synced_at_unix = Some(now);
        entry.synced_by_model = entry.by_model.clone();
    }
}

/// Returns current Unix timestamp in seconds.
pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_account(email: &str) -> AccountRecord {
        AccountRecord {
            email: email.to_owned(),
            label: None,
            refresh_token: "rt".to_owned(),
            access_token: format!("at-{email}"),
            expires_at_unix: u64::MAX,
            project_id: DEFAULT_PROJECT_ID.to_owned(),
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
            unsupported_models: BTreeSet::new(),
            account_tier: None,
            five_hour_window_until: BTreeMap::new(),
            weekly_window_until: BTreeMap::new(),
            weekly_usage: BTreeMap::new(),
        }
    }

    #[test]
    fn fill_first_picks_lowest_eligible_and_recovers_after_cooldown() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );
        let empty = HashSet::new();

        let first = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, 1_000)
            .unwrap();
        assert_eq!(first.email, "a@example.com");

        store.mark_model_cooldown(
            "a@example.com",
            "gemini-4-carbon-high",
            Duration::from_secs(60),
            "429".to_owned(),
            1_000,
        );

        let fallback = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, 1_010)
            .unwrap();
        assert_eq!(fallback.email, "b@example.com");

        let other_model = store
            .select_fill_first(Some("gemini-3.5-flash"), &empty, 1_010)
            .unwrap();
        assert_eq!(other_model.email, "a@example.com");

        let recovered = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, 1_061)
            .unwrap();
        assert_eq!(recovered.email, "a@example.com");
    }

    #[test]
    fn whole_account_disable_blocks_all_models_and_endpoints() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );
        let empty = HashSet::new();

        store
            .disable_account(
                "a@example.com",
                DisableKind::ContextLoss,
                Duration::from_secs(3_600),
                "context loss".to_owned(),
                2_000,
            )
            .unwrap();

        assert_eq!(
            store.select_fill_first(None, &empty, 2_100).unwrap().email,
            "b@example.com"
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-3.5-flash"), &empty, 2_100)
                .unwrap()
                .email,
            "b@example.com"
        );

        store.enable_account("a@example.com", false).unwrap();
        assert_eq!(
            store.select_fill_first(None, &empty, 2_100).unwrap().email,
            "a@example.com"
        );
    }

    #[test]
    fn argon_exhaustion_cools_only_argon_group_not_gemini() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );
        let empty = HashSet::new();

        store.update_quota_buckets(
            "a@example.com",
            vec![
                QuotaBucket {
                    bucket_id: "gemini-weekly".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 0.6,
                    reset_at_unix: Some(9_000),
                    updated_at_unix: 2_000,
                },
                QuotaBucket {
                    bucket_id: "gemini-argon-wtu-weekly".to_owned(),
                    group_name: "Gemini 4 Argon".to_owned(),
                    remaining_fraction: 0.0,
                    reset_at_unix: Some(8_000),
                    updated_at_unix: 2_000,
                },
            ],
            2_000,
        );

        // Argon models are cooled on `a`, regular gemini models are not.
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-argon-high"), &empty, 2_500)
                .unwrap()
                .email,
            "b@example.com"
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-neon-high"), &empty, 2_500)
                .unwrap()
                .email,
            "a@example.com"
        );
        // Argon cooldown expiry restores argon eligibility on `a`.
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-argon-high"), &empty, 8_001)
                .unwrap()
                .email,
            "a@example.com"
        );
    }

    #[test]
    fn available_models_and_404_marks_gate_selection() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("free@example.com"),
                dummy_account("pro@example.com"),
            ],
        );
        let empty = HashSet::new();

        // No observed model list yet: permissive, lowest index wins.
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-neon-high"), &empty, 1_000)
                .unwrap()
                .email,
            "free@example.com"
        );

        // Observed free-tier list (gemini-4 only as *-disabled placeholders).
        store.update_available_models(
            "free@example.com",
            [
                "gemini-3.8-flash-low",
                "gemini-4-argon-disabled",
                "claude-sonnet-4-6",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-neon-high"), &empty, 1_100)
                .unwrap()
                .email,
            "pro@example.com"
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-3.8-flash-low"), &empty, 1_100)
                .unwrap()
                .email,
            "free@example.com"
        );

        // A 404 mark on `pro` routes the request to the remaining supporter, and a
        // refreshed advertised list re-admitting the model clears the mark.
        store.mark_model_unsupported("pro@example.com", "gemini-4-neon-high");
        assert!(!store.is_account_eligible("pro@example.com", Some("gemini-4-neon-high"), 1_200));
        store.update_available_models(
            "pro@example.com",
            ["gemini-4-neon-high"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert!(store.is_account_eligible("pro@example.com", Some("gemini-4-neon-high"), 1_200));

        // A model absent from every captured list is a hard NOT_FOUND, not exhaustion.
        let fail = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, 1_300)
            .unwrap_err();
        assert!(fail.all_unsupported);
        // Accounts that support the model but are all cooled down stay exhaustion-shaped.
        let mut store2 = AccountStore::new(
            PathBuf::from("/tmp/unused2.json"),
            vec![
                dummy_account("x@example.com"),
                dummy_account("y@example.com"),
            ],
        );
        for email in ["x@example.com", "y@example.com"] {
            store2.mark_global_cooldown(email, Duration::from_secs(600), "t".to_owned(), 1_300);
        }
        let fail2 = store2
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, 1_300)
            .unwrap_err();
        assert!(!fail2.all_unsupported);
    }

    #[test]
    fn model_catalog_queries_go_to_widest_captured_catalog() {
        let empty = HashSet::new();
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused4.json"),
            vec![
                dummy_account("pro@example.com"),
                dummy_account("ultra@example.com"),
                dummy_account("unknown@example.com"),
            ],
        );
        // No catalogs yet: lowest eligible index wins (fill-first semantics).
        assert_eq!(
            store.select_for_model_catalog(&empty, 1_000).unwrap().email,
            "pro@example.com"
        );
        store.update_available_models(
            "pro@example.com",
            ["m-a"].iter().map(|s| s.to_string()).collect(),
        );
        store.update_available_models(
            "ultra@example.com",
            ["m-a", "m-b", "m-c"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert_eq!(
            store.select_for_model_catalog(&empty, 1_000).unwrap().email,
            "ultra@example.com"
        );
        // Excluded/cooled-down widest accounts fall back to the next widest.
        store.mark_global_cooldown(
            "ultra@example.com",
            Duration::from_secs(600),
            "t".to_owned(),
            1_000,
        );
        assert_eq!(
            store.select_for_model_catalog(&empty, 1_000).unwrap().email,
            "pro@example.com"
        );
        assert!(store.select_for_model_catalog(&empty, 1_000).is_some());
    }

    #[test]
    fn model_catalog_tie_prefers_fresh_token_over_expired() {
        let empty = HashSet::new();
        let mut expired = dummy_account("pro-expired@example.com");
        expired.expires_at_unix = 900;
        let mut fresh = dummy_account("ultra-fresh@example.com");
        fresh.expires_at_unix = 2_000;
        let mut store = AccountStore::new(PathBuf::from("/tmp/unused5.json"), vec![expired, fresh]);
        let same_models: BTreeSet<String> = ["m-a", "m-b"].iter().map(|s| s.to_string()).collect();
        store.update_available_models("pro-expired@example.com", same_models.clone());
        store.update_available_models("ultra-fresh@example.com", same_models);

        // Equal catalog width prefers the account with a fresh token over an expired one.
        assert_eq!(
            store.select_for_model_catalog(&empty, 1_000).unwrap().email,
            "ultra-fresh@example.com"
        );

        // A strictly wider catalog still wins even if its token needs a refresh.
        store.update_available_models(
            "pro-expired@example.com",
            ["m-a", "m-b", "m-c"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert_eq!(
            store.select_for_model_catalog(&empty, 1_000).unwrap().email,
            "pro-expired@example.com"
        );
    }

    #[test]
    fn tier_change_invalidates_captured_model_catalog() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused3.json"),
            vec![dummy_account("a@example.com")],
        );
        store.update_available_models(
            "a@example.com",
            ["gemini-3.8-flash-low"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert!(store.update_account_tier("a@example.com", "free-tier"));
        // Same tier: catalog retained.
        assert!(!store.update_account_tier("a@example.com", "free-tier"));
        assert!(
            store
                .accounts()
                .iter()
                .any(|a| a.available_models.is_some())
        );
        // New tier: catalog invalidated until the next fetchAvailableModels capture.
        assert!(store.update_account_tier("a@example.com", "ultra-tier"));
        let acc = &store.accounts()[0];
        assert_eq!(acc.account_tier.as_deref(), Some("ultra-tier"));
        assert!(acc.available_models.is_none());
    }

    #[test]
    fn zero_remaining_quota_bucket_cools_group_until_reset() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );
        let empty = HashSet::new();

        store.update_quota_buckets(
            "a@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.0,
                reset_at_unix: Some(5_000),
                updated_at_unix: 2_000,
            }],
            2_000,
        );

        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-hydrogen-high"), &empty, 2_500)
                .unwrap()
                .email,
            "b@example.com"
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-hydrogen-high"), &empty, 5_001)
                .unwrap()
                .email,
            "a@example.com"
        );
    }

    #[test]
    fn usage_selection_follows_active_model_and_falls_back_when_all_cooled() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );
        let empty = HashSet::new();

        assert!(store.note_active_model("gemini-4-carbon-high", true));
        // Background non-streaming call must not overwrite streaming active model.
        assert!(!store.note_active_model("gemini-2.5-flash-lite", false));
        assert_eq!(store.active_model(), Some("gemini-4-carbon-high"));

        store.mark_group_cooldown(
            "a@example.com",
            "gemini",
            Duration::from_secs(300),
            "exhausted".to_owned(),
            1_000,
        );
        assert_eq!(
            store
                .select_for_usage_or_metadata(Some("gemini-4-carbon-high"), &empty, 1_010)
                .unwrap()
                .email,
            "b@example.com"
        );

        // Cooling B for shorter duration than A falls back to B when both are cooled.
        store.mark_group_cooldown(
            "b@example.com",
            "gemini",
            Duration::from_secs(60),
            "exhausted".to_owned(),
            1_000,
        );
        assert_eq!(
            store
                .select_for_usage_or_metadata(Some("gemini-4-carbon-high"), &empty, 1_010)
                .unwrap()
                .email,
            "b@example.com"
        );
    }

    #[test]
    fn banned_is_permanent_and_context_loss_requires_recovery_test() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("banned@example.com"),
                dummy_account("anomaly@example.com"),
                dummy_account("ok@example.com"),
            ],
        );
        let empty = HashSet::new();

        store
            .disable_account(
                "banned@example.com",
                DisableKind::Banned,
                Duration::from_secs(60),
                "ToS".to_owned(),
                1_000,
            )
            .unwrap();
        store
            .disable_account(
                "anomaly@example.com",
                DisableKind::ContextLoss,
                Duration::from_secs(60),
                "prompt dropped".to_owned(),
                1_000,
            )
            .unwrap();

        // Even far in the future, banned stays BANNED and anomaly awaits recovery verification.
        assert_eq!(
            store.select_fill_first(None, &empty, 10_000).unwrap().email,
            "ok@example.com"
        );
        assert!(
            store.accounts()[0]
                .status_summary_at(10_000)
                .starts_with("BANNED (permanent:")
        );
        assert!(
            store.accounts()[1]
                .status_summary_at(10_000)
                .starts_with("PENDING_RECOVERY_TEST")
        );

        let pending = store.accounts_pending_recovery_at(10_000);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].email, "anomaly@example.com");

        // Passing recovery test restores anomaly account back ahead of ok@example.com.
        store.mark_recovery_passed("anomaly@example.com");
        assert_eq!(
            store.select_fill_first(None, &empty, 10_000).unwrap().email,
            "anomaly@example.com"
        );
    }

    #[test]
    fn quota_bar_bucket_lines_and_meta_line_format_cleanly() {
        assert_eq!(format_quota_bar(1.0), "██████████████");
        assert_eq!(format_quota_bar(0.0), "░░░░░░░░░░░░░░");
        assert_eq!(format_quota_bar(0.5), "███████░░░░░░░");
        assert_eq!(format_quota_bar(-0.2), "░░░░░░░░░░░░░░");

        let buckets = vec![
            QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini".to_owned(),
                remaining_fraction: 0.86,
                reset_at_unix: Some(1_000 + 3_600 * 25),
                updated_at_unix: 990,
            },
            QuotaBucket {
                bucket_id: "3p-5h".to_owned(),
                group_name: "3P".to_owned(),
                remaining_fraction: 0.0,
                reset_at_unix: Some(1_000 + 180),
                updated_at_unix: 995,
            },
        ];
        let lines = format_quota_bucket_lines(&buckets, 1_000);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("gemini-weekly"));
        assert!(lines[0].contains("86.0%"));
        assert!(lines[0].contains("resets in 1d1h"));
        assert!(lines[1].contains("3p-5h"));
        assert!(lines[1].contains("░░░░░░░░░░░░░░"));
        assert!(lines[1].contains("0.0%"));
        assert!(lines[1].contains("resets in 3m"));

        let usage = UsageTotals {
            requests: 3,
            input_tokens: 12_500,
            output_tokens: 450,
            last_used_unix: Some(940),
            ..Default::default()
        };
        let meta = format_account_meta_line(&usage, "proj-x", 1_600, &buckets, 1_000);
        assert!(meta.contains("reqs=3 in=12.5k cache=0 out=450 think=0"));
        assert!(meta.contains("used 1m ago"));
        assert!(meta.contains("project=proj-x"));
        assert!(meta.contains("token expires in 10m"));
        assert!(meta.contains("probed 5s ago"));
    }

    #[test]
    fn format_tier_label_normalizes_known_composite_and_unknown_tiers() {
        // Bare ids.
        assert_eq!(format_tier_label("free-tier").as_deref(), Some("FREE"));
        assert_eq!(format_tier_label("g1-pro-tier").as_deref(), Some("PRO"));
        assert_eq!(format_tier_label("g1-ultra-tier").as_deref(), Some("ULTRA"));
        assert_eq!(
            format_tier_label("g1-ultra-lite-tier").as_deref(),
            Some("ULTRA-LITE")
        );
        // Composite `"{current}+{paid}"` ids resolve to the paid suffix.
        assert_eq!(
            format_tier_label("free-tier+g1-pro-tier").as_deref(),
            Some("PRO")
        );
        assert_eq!(format_tier_label("+g1-pro-tier").as_deref(), Some("PRO"));
        assert_eq!(
            format_tier_label("free-tier+g1-ultra-tier").as_deref(),
            Some("ULTRA")
        );
        assert_eq!(
            format_tier_label("free-tier+g1-ultra-lite-tier").as_deref(),
            Some("ULTRA-LITE")
        );
        // Unknown ids strip `g1-` / `-tier` and uppercase.
        assert_eq!(
            format_tier_label("standard-tier").as_deref(),
            Some("STANDARD")
        );
        assert_eq!(
            format_tier_label("g1-enterprise-tier").as_deref(),
            Some("ENTERPRISE")
        );
        // A dangling `+` falls back to the current tier; blank input yields no label.
        assert_eq!(format_tier_label("free-tier+").as_deref(), Some("FREE"));
        assert_eq!(format_tier_label(""), None);
        assert_eq!(format_tier_label("   "), None);
        assert_eq!(format_tier_label("+"), None);
    }

    #[test]
    fn verification_required_excludes_from_routing_until_cleared() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("verify@example.com"),
                dummy_account("ready@example.com"),
            ],
        );
        let empty = HashSet::new();

        store
            .disable_account(
                "verify@example.com",
                DisableKind::VerificationRequired,
                Duration::ZERO,
                "verify in browser: https://accounts.google.com/v3/signin/continue?plt=xyz"
                    .to_owned(),
                1_000,
            )
            .unwrap();

        assert_eq!(
            store
                .select_fill_first(None, &empty, 1_000_000)
                .unwrap()
                .email,
            "ready@example.com"
        );
        assert_eq!(
            store.accounts()[0].status_summary_at(1_000_000),
            "NEEDS_VERIFICATION (verify in browser: https://accounts.google.com/v3/signin/continue?plt=xyz)"
        );

        assert!(store.clear_verification_required("verify@example.com"));
        assert_eq!(
            store
                .select_fill_first(None, &empty, 1_000_000)
                .unwrap()
                .email,
            "verify@example.com"
        );
    }

    #[test]
    fn quota_reset_clears_group_and_stale_model_cooldowns() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );
        let empty = HashSet::new();

        // Exhaust gemini group and also record a per-model cooldown and an unrelated 3p cooldown.
        store.update_quota_buckets(
            "a@example.com",
            vec![
                QuotaBucket {
                    bucket_id: "gemini-weekly".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 0.0,
                    reset_at_unix: Some(500_000),
                    updated_at_unix: 1_000,
                },
                QuotaBucket {
                    bucket_id: "gemini-5h".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 0.0,
                    reset_at_unix: Some(18_000),
                    updated_at_unix: 1_000,
                },
            ],
            1_000,
        );
        store.mark_model_cooldown(
            "a@example.com",
            "gemini-4-carbon-high",
            Duration::from_secs(10_000),
            "429".to_owned(),
            1_000,
        );
        store.mark_group_cooldown(
            "a@example.com",
            "3p",
            Duration::from_secs(10_000),
            "3p exhausted".to_owned(),
            1_000,
        );

        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-carbon-high"), &empty, 2_000)
                .unwrap()
                .email,
            "b@example.com"
        );

        // Partial recovery (weekly 100%, 5h still 0%) must keep gemini group cooled down.
        store.update_quota_buckets(
            "a@example.com",
            vec![
                QuotaBucket {
                    bucket_id: "gemini-weekly".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 1.0,
                    reset_at_unix: Some(600_000),
                    updated_at_unix: 2_000,
                },
                QuotaBucket {
                    bucket_id: "gemini-5h".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 0.0,
                    reset_at_unix: Some(18_000),
                    updated_at_unix: 2_000,
                },
            ],
            2_000,
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-carbon-high"), &empty, 2_000)
                .unwrap()
                .email,
            "b@example.com"
        );

        // Full gemini reset (all gemini buckets > 0%) clears gemini group + stale gemini model cooldown,
        // while leaving unrelated 3p group cooldown intact.
        store.update_quota_buckets(
            "a@example.com",
            vec![
                QuotaBucket {
                    bucket_id: "gemini-weekly".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 1.0,
                    reset_at_unix: Some(600_000),
                    updated_at_unix: 2_500,
                },
                QuotaBucket {
                    bucket_id: "gemini-5h".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 1.0,
                    reset_at_unix: Some(20_000),
                    updated_at_unix: 2_500,
                },
            ],
            2_500,
        );
        assert_eq!(
            store
                .select_fill_first(Some("gemini-4-carbon-high"), &empty, 2_500)
                .unwrap()
                .email,
            "a@example.com"
        );
        assert_eq!(
            store
                .select_fill_first(Some("claude-4-5-sonnet"), &empty, 2_500)
                .unwrap()
                .email,
            "b@example.com"
        );
    }

    #[test]
    fn auto_refresh_config_parsing_and_five_hour_window_state_machine() {
        assert_eq!(
            AutoRefreshConfig::parse_groups_spec("gemini").unwrap(),
            vec!["gemini".to_owned()]
        );
        assert_eq!(
            AutoRefreshConfig::parse_groups_spec("all").unwrap(),
            vec!["gemini".to_owned(), "3p".to_owned()]
        );
        assert_eq!(
            AutoRefreshConfig::parse_groups_spec("3p, gemini, 3p").unwrap(),
            vec!["gemini".to_owned(), "3p".to_owned()]
        );
        assert!(AutoRefreshConfig::parse_groups_spec("unknown").is_err());
        assert!(AutoRefreshConfig::parse_groups_spec("").is_err());

        let now = 100_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("idle@example.com"),
                dummy_account("ticking@example.com"),
                dummy_account("banned@example.com"),
                dummy_account("weekly_empty@example.com"),
            ],
        );

        // Idle untouched 100% bucket with rolling +5h reset -> NeedsRefresh (no precheck needed when fresh).
        store.update_quota_buckets(
            "idle@example.com",
            vec![
                QuotaBucket {
                    bucket_id: "gemini-weekly".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 1.0,
                    reset_at_unix: Some(now + 604_800),
                    updated_at_unix: now,
                },
                QuotaBucket {
                    bucket_id: "gemini-5h".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 1.0,
                    reset_at_unix: Some(now + FIVE_HOUR_WINDOW_SECS),
                    updated_at_unix: now,
                },
            ],
            now,
        );
        assert_eq!(
            store.accounts()[0].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: false
            }
        );

        // Active ticking bucket (< 100% and reset in future) -> Active.
        store.update_quota_buckets(
            "ticking@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 0.42,
                reset_at_unix: Some(now + 12_000),
                updated_at_unix: now,
            }],
            now,
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::Active {
                reset_at_unix: now + 12_000
            }
        );

        // Banned account -> Ineligible with reason.
        store
            .disable_account(
                "banned@example.com",
                DisableKind::Banned,
                Duration::ZERO,
                "ToS".to_owned(),
                now,
            )
            .unwrap();
        assert!(matches!(
            store.accounts()[2].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::Ineligible { reason: Some(r) } if r.contains("BANNED")
        ));

        // Weekly bucket exhausted -> Ineligible even if 5h bucket is 100%.
        store.update_quota_buckets(
            "weekly_empty@example.com",
            vec![
                QuotaBucket {
                    bucket_id: "gemini-weekly".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 0.0,
                    reset_at_unix: Some(now + 200_000),
                    updated_at_unix: now,
                },
                QuotaBucket {
                    bucket_id: "gemini-5h".to_owned(),
                    group_name: "Gemini Models".to_owned(),
                    remaining_fraction: 1.0,
                    reset_at_unix: Some(now + FIVE_HOUR_WINDOW_SECS),
                    updated_at_unix: now,
                },
            ],
            now,
        );
        assert!(matches!(
            store.accounts()[3].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::Ineligible { reason: Some(r) } if r.contains("gemini-weekly")
        ));

        // Starting the 5h window on idle@example.com keeps it Active across an immediate /usage check
        // even if upstream rounds remaining_fraction to 1.0.
        store.mark_five_hour_window_started("idle@example.com", "gemini", now);
        store.update_quota_buckets(
            "idle@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-5h".to_owned(),
                group_name: "Gemini Models".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(now + FIVE_HOUR_WINDOW_SECS),
                updated_at_unix: now + 2,
            }],
            now + 2,
        );
        assert_eq!(
            store.accounts()[0].five_hour_window_state(
                "gemini",
                DEFAULT_GEMINI_WARMUP_MODEL,
                now + 5
            ),
            FiveHourWindowState::Active {
                reset_at_unix: now + FIVE_HOUR_WINDOW_SECS
            }
        );

        // Once the 5h window expires, it transitions back to NeedsRefresh (with precheck).
        assert_eq!(
            store.accounts()[0].five_hour_window_state(
                "gemini",
                DEFAULT_GEMINI_WARMUP_MODEL,
                now + FIVE_HOUR_WINDOW_SECS + 1
            ),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: true
            }
        );

        // Real-request activity on an already-ticking account must NOT extend its known reset time.
        assert!(!store.note_five_hour_activity("ticking@example.com", "gemini", now + 500));
        assert_eq!(
            store.accounts()[1].five_hour_window_until.get("gemini"),
            Some(&(now + 12_000))
        );
    }

    fn model_set(ids: &[&str]) -> BTreeSet<String> {
        ids.iter().map(|s| s.to_string()).collect()
    }

    fn quota_bucket(id: &str, remaining: f64, reset: Option<u64>, updated: u64) -> QuotaBucket {
        QuotaBucket {
            bucket_id: id.to_owned(),
            group_name: id.to_owned(),
            remaining_fraction: remaining,
            reset_at_unix: reset,
            updated_at_unix: updated,
        }
    }

    #[test]
    fn non_authoritative_catalog_update_merges_without_shrinking() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("a@example.com")],
        );

        // Authoritative CLI fetchAvailableModels captures the full 42-model catalog.
        let cli_models: BTreeSet<String> = (0..42).map(|i| format!("cli-model-{i}")).collect();
        let raw_full = serde_json::json!({"models": {"capture": "full"}});
        store.update_model_catalog(
            "a@example.com",
            cli_models.clone(),
            Some(raw_full.clone()),
            true,
        );
        assert_eq!(
            store.accounts()[0]
                .available_models
                .as_ref()
                .map(BTreeSet::len),
            Some(42)
        );
        assert_eq!(store.accounts()[0].catalog_response, Some(raw_full.clone()));

        // A non-authoritative IDE client only receives a 19-model subset: it merges
        // into the full catalog, never shrinks it, and never replaces the snapshot.
        let ide_models: BTreeSet<String> = (0..19).map(|i| format!("ide-model-{i}")).collect();
        let raw_partial = serde_json::json!({"models": {"capture": "partial"}});
        store.update_model_catalog(
            "a@example.com",
            ide_models.clone(),
            Some(raw_partial.clone()),
            false,
        );
        let captured = store.accounts()[0].available_models.as_ref().unwrap();
        assert!(cli_models.iter().all(|m| captured.contains(m)));
        assert!(ide_models.iter().all(|m| captured.contains(m)));
        assert_eq!(store.accounts()[0].catalog_response, Some(raw_full.clone()));

        // A partial update still clears stale 404 marks for re-advertised models.
        store.mark_model_unsupported("a@example.com", "ide-model-0");
        store.update_model_catalog("a@example.com", model_set(&["ide-model-0"]), None, false);
        assert!(
            !store.accounts()[0]
                .unsupported_models
                .contains("ide-model-0")
        );

        // The next authoritative capture replaces the set outright, snapshot included.
        let raw_new = serde_json::json!({"models": {"capture": "fresh"}});
        store.update_model_catalog(
            "a@example.com",
            model_set(&["only-model"]),
            Some(raw_new.clone()),
            true,
        );
        assert_eq!(
            store.accounts()[0].available_models.as_ref().unwrap(),
            &model_set(&["only-model"])
        );
        assert_eq!(store.accounts()[0].catalog_response, Some(raw_new));

        // A first observation is stored even when it arrives non-authoritatively.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused2.json"),
            vec![dummy_account("b@example.com")],
        );
        store.update_model_catalog(
            "b@example.com",
            model_set(&["m-1", "m-2"]),
            Some(raw_partial.clone()),
            false,
        );
        assert_eq!(
            store.accounts()[0].available_models.as_ref().unwrap(),
            &model_set(&["m-1", "m-2"])
        );
        assert_eq!(store.accounts()[0].catalog_response, Some(raw_partial));
    }

    #[test]
    fn upsert_preserves_tier_so_plan_change_still_invalidates() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("a@example.com")],
        );
        store.update_account_tier("a@example.com", "g1-pro-tier");
        store.update_model_catalog(
            "a@example.com",
            model_set(&["gemini-4-neon-high"]),
            Some(serde_json::json!({"models": {}})),
            true,
        );
        store.mark_model_unsupported("a@example.com", "gemini-4-carbon-high");

        // A re-login supplies a fresh record whose account_tier is None: the slot's
        // observed tier and its catalog must survive, or the next loadCodeAssist
        // would look like a first observation and never invalidate the stale capture.
        let mut relogin = dummy_account("a@example.com");
        relogin.access_token = "fresh-token".to_owned();
        store.upsert_account(relogin);
        let acc = &store.accounts()[0];
        assert_eq!(acc.account_tier.as_deref(), Some("g1-pro-tier"));
        assert_eq!(
            acc.available_models.as_ref().unwrap(),
            &model_set(&["gemini-4-neon-high"])
        );
        assert!(acc.catalog_response.is_some());
        assert!(acc.unsupported_models.contains("gemini-4-carbon-high"));

        // Same-tier observation keeps the catalog; a plan upgrade wipes it together
        // with the raw snapshot and the per-tier 404 marks.
        assert!(!store.update_account_tier("a@example.com", "g1-pro-tier"));
        assert!(store.update_account_tier("a@example.com", "g1-ultra-tier"));
        let acc = &store.accounts()[0];
        assert_eq!(acc.account_tier.as_deref(), Some("g1-ultra-tier"));
        assert!(acc.available_models.is_none());
        assert!(acc.catalog_response.is_none());
        assert!(acc.unsupported_models.is_empty());
    }

    #[test]
    fn upsert_drops_catalog_of_unknown_tier_provenance() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("a@example.com")],
        );
        // Legacy state: a catalog captured before tier tracking existed.
        store.update_model_catalog(
            "a@example.com",
            model_set(&["stale-model"]),
            Some(serde_json::json!({"models": {}})),
            true,
        );
        store.mark_model_unsupported("a@example.com", "stale-404");

        store.upsert_account(dummy_account("a@example.com"));
        let acc = &store.accounts()[0];
        assert!(acc.account_tier.is_none());
        assert!(acc.available_models.is_none());
        assert!(acc.catalog_response.is_none());
        assert!(acc.unsupported_models.is_empty());

        // An upserted record carrying a DIFFERENT tier must not inherit the old
        // tier's catalog either; the same tier keeps it.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused2.json"),
            vec![dummy_account("b@example.com")],
        );
        store.update_account_tier("b@example.com", "g1-pro-tier");
        store.update_available_models("b@example.com", model_set(&["pro-only"]));
        let mut upgraded = dummy_account("b@example.com");
        upgraded.account_tier = Some("g1-ultra-tier".to_owned());
        store.upsert_account(upgraded);
        let acc = &store.accounts()[0];
        assert_eq!(acc.account_tier.as_deref(), Some("g1-ultra-tier"));
        assert!(acc.available_models.is_none());
        assert!(acc.unsupported_models.is_empty());

        store.update_available_models("b@example.com", model_set(&["ultra-model"]));
        let mut same_tier = dummy_account("b@example.com");
        same_tier.account_tier = Some("g1-ultra-tier".to_owned());
        store.upsert_account(same_tier);
        assert_eq!(
            store.accounts()[0].available_models.as_ref().unwrap(),
            &model_set(&["ultra-model"])
        );
    }

    #[test]
    fn ultra_argon_models_inherit_gemini_cooldown_and_resets() {
        let now = 10_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("ultra@example.com"),
                dummy_account("pro@example.com"),
            ],
        );
        let ultra_low = vec![
            quota_bucket("gemini-weekly", 0.4, Some(now + 400_000), now),
            quota_bucket("gemini-5h", 0.0, Some(now + 1_800), now),
        ];
        store.update_quota_buckets("ultra@example.com", ultra_low.clone(), now);
        store.update_quota_buckets(
            "pro@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.4, Some(now + 400_000), now),
                quota_bucket("gemini-argon-wtu-weekly", 0.0, Some(now + 300_000), now),
            ],
            now,
        );

        let ultra = &store.accounts()[0];
        let pro = &store.accounts()[1];
        assert!(!has_dedicated_argon_bucket(&ultra.quota_buckets));
        assert!(has_dedicated_argon_bucket(&pro.quota_buckets));
        assert_eq!(
            effective_quota_group_for_buckets("gemini-4-argon-high", &ultra.quota_buckets),
            "gemini"
        );
        assert_eq!(
            effective_quota_group_for_buckets("gemini-4-argon-high", &pro.quota_buckets),
            "argon"
        );
        // Pre-observation (empty buckets) keeps the raw group mapping.
        assert_eq!(
            effective_quota_group_for_buckets("gemini-4-argon-high", &[]),
            "argon"
        );

        // The exhausted gemini-5h cools Argon models on Ultra through the shared pool.
        assert_eq!(
            ultra.cooldown_until_for("gemini-4-argon-high", now),
            Some(now + 1_800)
        );
        // On Pro, Argon draws only from its dedicated weekly pool.
        assert_eq!(
            pro.cooldown_until_for("gemini-4-argon-high", now),
            Some(now + 300_000)
        );
        assert_eq!(pro.cooldown_until_for("gemini-4-neon-high", now), None);

        // Cached reset lookup follows the same fallback on record and snapshot.
        assert_eq!(
            ultra.cached_reset_for_model(Some("gemini-4-argon-high"), now),
            Some(now + 1_800)
        );
        assert_eq!(ultra.cached_group_reset_at("argon", now), Some(now + 1_800));
        assert_eq!(
            pro.cached_reset_for_model(Some("gemini-4-argon-high"), now),
            Some(now + 300_000)
        );
        let snap = store.snapshot_for_target("ultra@example.com").unwrap();
        assert_eq!(
            snap.cached_reset_for_model(Some("gemini-4-argon-high"), now),
            Some(now + 1_800)
        );

        // A stranded `argon` group cooldown survives while the pool Argon really
        // draws from is still exhausted, then drops on a healthy gemini refresh.
        store.mark_group_cooldown(
            "ultra@example.com",
            "argon",
            Duration::from_secs(86_400),
            "stale".to_owned(),
            now,
        );
        store.update_quota_buckets("ultra@example.com", ultra_low, now + 10);
        assert!(store.accounts()[0].group_cooldowns.contains_key("argon"));

        // Per-model argon marks clear alongside the gemini pool they draw from;
        // unrelated group cooldowns are untouched.
        store.mark_model_cooldown(
            "ultra@example.com",
            "gemini-4-argon-high",
            Duration::from_secs(3_600),
            "429".to_owned(),
            now + 10,
        );
        store.mark_model_cooldown(
            "ultra@example.com",
            "claude-sonnet-5-5-low",
            Duration::from_secs(3_600),
            "429".to_owned(),
            now + 10,
        );
        store.update_quota_buckets(
            "ultra@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.9, Some(now + 400_000), now + 20),
                quota_bucket(
                    "gemini-5h",
                    1.0,
                    Some(now + FIVE_HOUR_WINDOW_SECS),
                    now + 20,
                ),
            ],
            now + 20,
        );
        let ultra = &store.accounts()[0];
        assert!(!ultra.group_cooldowns.contains_key("argon"));
        assert!(!ultra.group_cooldowns.contains_key("gemini"));
        assert!(!ultra.model_cooldowns.contains_key("gemini-4-argon-high"));
        assert!(ultra.model_cooldowns.contains_key("claude-sonnet-5-5-low"));
        assert!(
            ultra
                .cooldown_until_for("gemini-4-argon-high", now + 20)
                .is_none()
        );
    }

    #[test]
    fn quota_refresh_overwrites_stale_group_cooldown_with_bucket_reset() {
        let now = 10_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("a@example.com")],
        );
        // A stale six-day cooldown from an earlier weekly exhaustion is replaced by
        // the authoritative reset of the still-exhausted 5h bucket — never ratcheted
        // only upward.
        store.mark_group_cooldown(
            "a@example.com",
            "gemini",
            Duration::from_secs(6 * 86_400),
            "gemini-weekly remaining=0%".to_owned(),
            now.saturating_sub(100),
        );
        store.update_quota_buckets(
            "a@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.85, Some(now + 500_000), now),
                quota_bucket("gemini-5h", 0.0, Some(now + 1_800), now),
            ],
            now,
        );
        let cooldown = store.accounts()[0].group_cooldowns.get("gemini").unwrap();
        assert_eq!(cooldown.until_unix, now + 1_800);
        assert_eq!(cooldown.reason, "gemini-5h remaining=0%");

        // The furthest reset wins when several buckets in the group are exhausted.
        store.update_quota_buckets(
            "a@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.0, Some(now + 500_000), now),
                quota_bucket("gemini-5h", 0.0, Some(now + 1_800), now),
            ],
            now,
        );
        assert_eq!(
            store.accounts()[0]
                .group_cooldowns
                .get("gemini")
                .unwrap()
                .until_unix,
            now + 500_000
        );
    }

    #[test]
    fn selection_failure_classification_ignores_banned_accounts() {
        let empty = HashSet::new();
        let now = 10_000u64;

        // 1 permanently banned + 6 healthy accounts all quota-cooled -> 429, not 503.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            std::iter::once(dummy_account("banned@example.com"))
                .chain((0..6).map(|i| dummy_account(&format!("q{i}@example.com"))))
                .collect(),
        );
        store
            .disable_account(
                "banned@example.com",
                DisableKind::Banned,
                Duration::ZERO,
                "ToS".to_owned(),
                now,
            )
            .unwrap();
        for i in 0..6 {
            store.mark_global_cooldown(
                &format!("q{i}@example.com"),
                Duration::from_secs(600),
                "429".to_owned(),
                now,
            );
        }
        let fail = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, now)
            .unwrap_err();
        assert!(fail.all_quota_only);
        assert!(!fail.all_unsupported);

        // A capable account awaiting its recovery probe means the pool is degraded
        // (503), not merely exhausted.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused2.json"),
            std::iter::once(dummy_account("pending@example.com"))
                .chain((0..5).map(|i| dummy_account(&format!("q{i}@example.com"))))
                .collect(),
        );
        store
            .disable_account(
                "pending@example.com",
                DisableKind::ContextLoss,
                Duration::from_secs(1),
                "prompt dropped".to_owned(),
                now,
            )
            .unwrap();
        for i in 0..5 {
            store.mark_global_cooldown(
                &format!("q{i}@example.com"),
                Duration::from_secs(600),
                "429".to_owned(),
                now,
            );
        }
        let fail = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, now + 2)
            .unwrap_err();
        assert!(!fail.all_quota_only);
        assert!(!fail.all_unsupported);

        // Tiered capability: only the (cooled) Ultra account can serve `carbon`,
        // and the banned account's stale catalog does not count -> 429.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused3.json"),
            (0..5)
                .map(|i| dummy_account(&format!("pro{i}@example.com")))
                .chain(std::iter::once(dummy_account("ultra@example.com")))
                .chain(std::iter::once(dummy_account("banned@example.com")))
                .collect(),
        );
        for i in 0..5 {
            store.update_available_models(
                &format!("pro{i}@example.com"),
                model_set(&["gemini-3.8-flash-low"]),
            );
        }
        store.update_available_models("ultra@example.com", model_set(&["gemini-4-carbon-high"]));
        store.mark_global_cooldown(
            "ultra@example.com",
            Duration::from_secs(600),
            "429".to_owned(),
            now,
        );
        store.update_available_models("banned@example.com", model_set(&["gemini-4-carbon-high"]));
        store
            .disable_account(
                "banned@example.com",
                DisableKind::Banned,
                Duration::ZERO,
                "ToS".to_owned(),
                now,
            )
            .unwrap();
        let fail = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, now)
            .unwrap_err();
        assert!(fail.all_quota_only);
        assert!(!fail.all_unsupported);

        // When only the permanently banned account ever advertised the model, the
        // remaining pool genuinely cannot serve it -> 404.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused4.json"),
            vec![
                dummy_account("banned@example.com"),
                dummy_account("normal@example.com"),
            ],
        );
        store.update_available_models("banned@example.com", model_set(&["gemini-4-carbon-high"]));
        store
            .disable_account(
                "banned@example.com",
                DisableKind::Banned,
                Duration::ZERO,
                "ToS".to_owned(),
                now,
            )
            .unwrap();
        store.update_available_models("normal@example.com", model_set(&["gemini-3.8-flash-low"]));
        let fail = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, now)
            .unwrap_err();
        assert!(fail.all_unsupported);
        assert!(!fail.all_quota_only);

        // Every account banned: nothing remains to judge -> 503, not 404 or 429.
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused5.json"),
            vec![
                dummy_account("b1@example.com"),
                dummy_account("b2@example.com"),
            ],
        );
        for email in ["b1@example.com", "b2@example.com"] {
            store
                .disable_account(
                    email,
                    DisableKind::Banned,
                    Duration::ZERO,
                    "ToS".to_owned(),
                    now,
                )
                .unwrap();
        }
        let fail = store
            .select_fill_first(Some("gemini-4-carbon-high"), &empty, now)
            .unwrap_err();
        assert!(!fail.all_unsupported);
        assert!(!fail.all_quota_only);
    }

    #[test]
    fn weekly_only_tier_tracks_active_idle_and_missing_group_windows() {
        let now = 100_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("free-active@example.com"),
                dummy_account("free-idle@example.com"),
                dummy_account("unprobed@example.com"),
            ],
        );
        // Weekly-only tier with an active ticking gemini-weekly bucket -> Active;
        // missing `3p` group entirely -> Ineligible with reason.
        store.update_quota_buckets(
            "free-active@example.com",
            vec![quota_bucket("gemini-weekly", 0.7, Some(now + 500_000), now)],
            now,
        );
        assert_eq!(
            store.accounts()[0].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::Active {
                reset_at_unix: now + 500_000
            }
        );
        assert!(matches!(
            store.accounts()[0].five_hour_window_state("3p", DEFAULT_3P_WARMUP_MODEL, now),
            FiveHourWindowState::Ineligible { reason: Some(r) } if r.contains("no 3p quota bucket")
        ));

        // Weekly-only tier with an idle unstarted gemini-weekly bucket (+7d) -> NeedsRefresh,
        // and stays Active across an immediate rounded `/usage` check once started.
        store.update_quota_buckets(
            "free-idle@example.com",
            vec![quota_bucket(
                "gemini-weekly",
                1.0,
                Some(now + WEEKLY_WINDOW_SECS),
                now,
            )],
            now,
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: false
            }
        );
        store.mark_five_hour_window_started("free-idle@example.com", "gemini", now);
        assert!(
            !store.accounts()[1]
                .five_hour_window_until
                .contains_key("gemini")
        );
        assert_eq!(
            store.accounts()[1].weekly_window_until.get("gemini"),
            Some(&(now + WEEKLY_WINDOW_SECS))
        );
        store.update_quota_buckets(
            "free-idle@example.com",
            vec![quota_bucket(
                "gemini-weekly",
                1.0,
                Some(now + 2 + WEEKLY_WINDOW_SECS),
                now + 2,
            )],
            now + 2,
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state(
                "gemini",
                DEFAULT_GEMINI_WARMUP_MODEL,
                now + 5
            ),
            FiveHourWindowState::Active {
                reset_at_unix: now + WEEKLY_WINDOW_SECS
            }
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state(
                "gemini",
                DEFAULT_GEMINI_WARMUP_MODEL,
                now + WEEKLY_WINDOW_SECS + 1
            ),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: true
            }
        );

        // Never probed: still asks for a quota precheck before deciding.
        assert_eq!(
            store.accounts()[2].five_hour_window_state("gemini", DEFAULT_GEMINI_WARMUP_MODEL, now),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: true
            }
        );
    }

    #[test]
    fn auto_refresh_resolves_cheapest_catalog_model_when_configured_model_is_retired() {
        let now = 100_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("paid@example.com")],
        );
        let catalog = serde_json::json!({
            "agentModelSorts": [{
                "displayName": "Recommended",
                "groups": [{
                    "modelIds": [
                        "gemini-4-neon-high",
                        "gemini-4-carbon-low",
                        "gemini-4-hydrogen-medium",
                        "gemini-4-hydrogen-low",
                        "gemini-pro-orchestrator-neon",
                        "claude-opus-5-5-low",
                        "claude-sonnet-5-5-low"
                    ]
                }]
            }]
        });
        store.update_model_catalog(
            "paid@example.com",
            model_set(&[
                "gemini-4-neon-high",
                "gemini-4-carbon-low",
                "gemini-4-hydrogen-medium",
                "gemini-4-hydrogen-low",
                "gemini-pro-orchestrator-neon",
                "gemini-3.5-flash-lite",
                "claude-opus-5-5-low",
                "claude-sonnet-5-5-low",
            ]),
            Some(catalog),
            true,
        );
        store.update_quota_buckets(
            "paid@example.com",
            vec![
                quota_bucket("gemini-weekly", 1.0, Some(now + WEEKLY_WINDOW_SECS), now),
                quota_bucket("gemini-5h", 1.0, Some(now + FIVE_HOUR_WINDOW_SECS), now),
            ],
            now,
        );

        // Even with a retired model persisted in config, auto-refresh selects the
        // lowest-cost CLI-selectable Gemini model from `agentModelSorts`.
        let cfg = AutoRefreshConfig {
            enabled: true,
            groups: vec!["gemini".to_owned()],
            gemini_model: "gemini-3.8-flash-low".to_owned(),
            third_party_model: "claude-sonnet-4-6".to_owned(),
        };
        let candidates = store.auto_refresh_candidates(&cfg, now);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].email, "paid@example.com");
        assert_eq!(candidates[0].model, "gemini-4-hydrogen-low");

        // Same for 3p when an older Claude id is retired.
        assert_eq!(
            store.accounts()[0]
                .resolve_warmup_model("3p", "claude-sonnet-4-6", store.pricing_overrides())
                .as_deref(),
            Some("claude-sonnet-5-5-low")
        );

        // Mid-5h weekly rollover: active 5h window + expired weekly window still triggers refresh,
        // and marking started preserves the active 5h reset.
        store.update_quota_buckets(
            "paid@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.5, Some(now + 10), now),
                quota_bucket("gemini-5h", 0.8, Some(now + 10_000), now),
            ],
            now,
        );
        assert_eq!(
            store.accounts()[0].five_hour_window_state("gemini", "gemini-3.8-flash-low", now + 20),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: true
            }
        );
        store.mark_five_hour_window_started("paid@example.com", "gemini", now + 20);
        assert_eq!(
            store.accounts()[0].five_hour_window_until.get("gemini"),
            Some(&(now + 10_000))
        );
        assert_eq!(
            store.accounts()[0].weekly_window_until.get("gemini"),
            Some(&(now + 20 + WEEKLY_WINDOW_SECS))
        );
    }

    #[test]
    fn select_fill_first_with_preference_keeps_eligible_pinned_account_and_falls_back() {
        let now = 10_000u64;
        let empty = HashSet::new();
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        );

        // Preferred eligible account beats index [0].
        let picked = store
            .select_fill_first_with_preference(
                Some("gemini-4-neon-high"),
                Some("b@example.com"),
                &empty,
                now,
            )
            .unwrap();
        assert_eq!(picked.email, "b@example.com");

        // Cooling preferred account falls back to index [0].
        store.mark_group_cooldown(
            "b@example.com",
            "gemini",
            Duration::from_secs(600),
            "429".to_owned(),
            now,
        );
        let fallback = store
            .select_fill_first_with_preference(
                Some("gemini-4-neon-high"),
                Some("b@example.com"),
                &empty,
                now + 10,
            )
            .unwrap();
        assert_eq!(fallback.email, "a@example.com");
    }

    #[test]
    fn refresh_lock_for_is_per_account_and_case_insensitive() {
        let store = AccountStore::new(PathBuf::from("/tmp/unused.json"), Vec::new());
        let lock_a = store.refresh_lock_for("A@Example.com");
        let lock_a2 = store.refresh_lock_for("a@example.COM");
        let lock_b = store.refresh_lock_for("b@example.com");
        // Same email modulo case shares one mutex; different emails do not.
        assert!(std::sync::Arc::ptr_eq(&lock_a, &lock_a2));
        assert!(!std::sync::Arc::ptr_eq(&lock_a, &lock_b));
        // Holding one account's refresh lock never blocks another account's.
        let guard_a = lock_a.try_lock().unwrap();
        assert!(lock_b.try_lock().is_ok());
        drop(guard_a);
    }

    #[test]
    fn mark_recovery_passed_clears_context_loss_but_preserves_manual_and_banned() {
        let now = 10_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("ctx@example.com"),
                dummy_account("manual@example.com"),
                dummy_account("banned@example.com"),
            ],
        );
        store
            .disable_account(
                "ctx@example.com",
                DisableKind::ContextLoss,
                Duration::from_secs(60),
                "prompt dropped".to_owned(),
                now,
            )
            .unwrap();
        store
            .disable_account(
                "manual@example.com",
                DisableKind::Manual,
                Duration::from_secs(3_600),
                "operator hold".to_owned(),
                now,
            )
            .unwrap();
        store
            .disable_account(
                "banned@example.com",
                DisableKind::Banned,
                Duration::ZERO,
                "ToS".to_owned(),
                now,
            )
            .unwrap();

        store.mark_recovery_passed("ctx@example.com");
        store.mark_recovery_passed("manual@example.com");
        store.mark_recovery_passed("banned@example.com");

        // Context-loss disable + recovery flag fully cleared.
        let ctx = &store.accounts()[0];
        assert!(ctx.disabled_kind.is_none());
        assert!(ctx.disabled_until_unix.is_none());
        assert!(ctx.disabled_reason.is_none());
        assert!(!ctx.pending_recovery_test);

        // Manual disable preserved; only the recovery flag clears.
        let manual = &store.accounts()[1];
        assert_eq!(manual.disabled_kind, Some(DisableKind::Manual));
        assert_eq!(manual.disabled_until_unix, Some(now + 3_600));
        assert_eq!(manual.disabled_reason.as_deref(), Some("operator hold"));
        assert!(!manual.pending_recovery_test);

        // Permanent ban preserved.
        let banned = &store.accounts()[2];
        assert_eq!(banned.disabled_kind, Some(DisableKind::Banned));
        assert_eq!(banned.disabled_until_unix, Some(u64::MAX));
        assert_eq!(banned.disabled_reason.as_deref(), Some("ToS"));
        assert!(!banned.pending_recovery_test);
    }

    /// Sixteen concurrent `save()` calls per wave (matching `store.read().await.save()`
    /// callers) must all succeed through the save lock + unique temp files: no `.tmp`
    /// file leaks, and the reloaded state parses back with `0600` permissions.
    #[tokio::test]
    async fn concurrent_saves_serialize_and_leave_no_tmp_files() {
        let dir = std::env::temp_dir().join(format!("agy_store_save_{}", uuid::Uuid::new_v4()));
        let path = dir.join("accounts.json");
        let store = std::sync::Arc::new(tokio::sync::RwLock::new(AccountStore::new(
            path.clone(),
            vec![
                dummy_account("a@example.com"),
                dummy_account("b@example.com"),
            ],
        )));

        for wave in 0..3u64 {
            let mut handles = Vec::new();
            for _ in 0..16 {
                let store = std::sync::Arc::clone(&store);
                handles.push(tokio::spawn(async move { store.read().await.save().await }));
            }
            for h in handles {
                h.await.unwrap().unwrap();
            }
            store.write().await.update_token(
                "a@example.com",
                format!("tok-wave-{wave}"),
                u64::MAX - wave,
            );
        }

        let mut entries = tokio::fs::read_dir(&dir).await.unwrap();
        let mut names = Vec::new();
        while let Some(e) = entries.next_entry().await.unwrap() {
            names.push(e.file_name().to_string_lossy().into_owned());
        }
        names.sort();
        assert_eq!(names, ["accounts.json"], "no .tmp files may leak");

        let reloaded = AccountStore::load(path.clone()).await.unwrap();
        assert_eq!(reloaded.accounts().len(), 2);
        assert_eq!(reloaded.accounts()[0].email, "a@example.com");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "state file permissions");
        }

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    /// Snapshots committed out of order after releasing the outer `RwLock` must
    /// never overwrite a newer committed generation on disk.
    #[tokio::test]
    async fn out_of_order_snapshot_commits_preserve_latest_generation() {
        let dir = std::env::temp_dir().join(format!("agy_store_order_{}", uuid::Uuid::new_v4()));
        let path = dir.join("accounts.json");
        let mut store = AccountStore::new(path.clone(), vec![dummy_account("a@example.com")]);

        store.update_token("a@example.com", "tok-gen-1".to_owned(), u64::MAX - 1);
        let snap1 = store.snapshot_for_save();

        store.update_token("a@example.com", "tok-gen-2".to_owned(), u64::MAX);
        let snap2 = store.snapshot_for_save();

        // Newer snapshot commits first; older snapshot must skip without overwriting.
        snap2.commit().await.unwrap();
        snap1.commit().await.unwrap();

        let reloaded = AccountStore::load(path.clone()).await.unwrap();
        assert_eq!(reloaded.accounts()[0].access_token, "tok-gen-2");

        // A skipped conditional commit must not advance the committed generation.
        store.update_token("a@example.com", "tok-gen-3".to_owned(), u64::MAX);
        let skipped = store.snapshot_for_save();
        skipped.commit_if(|| false).await.unwrap();
        let reloaded_still_2 = AccountStore::load(path.clone()).await.unwrap();
        assert_eq!(reloaded_still_2.accounts()[0].access_token, "tok-gen-2");

        let snap4 = store.snapshot_for_save();
        snap4.commit().await.unwrap();
        let reloaded_final = AccountStore::load(path).await.unwrap();
        assert_eq!(reloaded_final.accounts()[0].access_token, "tok-gen-3");

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[tokio::test]
    async fn client_user_agent_persists_across_save_and_load() {
        let dir = std::env::temp_dir().join(format!("agy_store_ua_{}", uuid::Uuid::new_v4()));
        let path = dir.join("accounts.json");
        let mut store = AccountStore::new(path.clone(), vec![dummy_account("a@example.com")]);
        assert_eq!(store.client_user_agent(), None);
        assert!(!store.note_client_user_agent("   "));

        let ua1 = "antigravity/cli/1.5.16 (aidev_client; os_type=darwin; arch=arm64; cl=1028571191; auth_method=consumer)";
        assert!(store.note_client_user_agent(ua1));
        assert!(!store.note_client_user_agent(ua1));
        store.save().await.unwrap();

        let reloaded = AccountStore::load(path.clone()).await.unwrap();
        assert_eq!(reloaded.client_user_agent(), Some(ua1));

        let ua2 = "antigravity/cli/1.5.17 (aidev_client; os_type=darwin; arch=arm64; cl=1029000000; auth_method=consumer)";
        assert!(store.note_client_user_agent(ua2));
        store.save().await.unwrap();
        let reloaded2 = AccountStore::load(path).await.unwrap();
        assert_eq!(reloaded2.client_user_agent(), Some(ua2));

        let _ = tokio::fs::remove_dir_all(&dir).await;
    }

    #[test]
    fn weekly_usage_tracks_full_cycle_extrapolation_exhaustion_and_rollover() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("a@example.com")],
        );
        let t0 = 1_700_000_000u64;
        let reset1 = t0 + 604_800;

        // Fresh idle 100% weekly quota observed.
        store.update_quota_buckets(
            "a@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(reset1),
                updated_at_unix: t0,
            }],
            t0,
        );

        // First real traffic arrives 2 days later (rolling weekly window starts ticking then,
        // shifting reset_at forward by 2 days — must NOT wipe out the new requests).
        let t1 = t0 + 2 * 86_400;
        let reset1_ticking = t1 + 604_800;
        store.record_usage(
            "a@example.com",
            Some("gemini-4-carbon-high"),
            &UsageDelta {
                prompt_tokens: 11_000_000,
                cached_tokens: 10_000_000,
                output_tokens: 200_000,
                thoughts_tokens: 300_000,
            },
            t1,
        );
        // Carbon standard rate: 1M in ($4) + 10M cache ($2) + 0.5M out+think ($10) = $16.00.
        store.update_quota_buckets(
            "a@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini".to_owned(),
                remaining_fraction: 0.75,
                reset_at_unix: Some(reset1_ticking),
                updated_at_unix: t1 + 60,
            }],
            t1 + 60,
        );

        let reports = store.accounts()[0].weekly_bucket_reports(store.pricing_overrides());
        assert_eq!(reports.len(), 1);
        let r = &reports[0];
        assert_eq!(r.kind, crate::pricing::WeeklyEstimateKind::Extrapolated);
        assert!(r.full_cycle_observed);
        // $16.00 over 25% => $64.00/wk, $48.00 remaining.
        assert!((r.weekly_usd.unwrap() - 64.0).abs() < 1e-6);
        assert!((r.remaining_usd.unwrap() - 48.0).abs() < 1e-6);

        // Consume the rest of the weekly quota with Neon until 0% remaining.
        store.record_usage(
            "a@example.com",
            Some("gemini-4-neon-high"),
            &UsageDelta {
                prompt_tokens: 22_000_000,
                cached_tokens: 20_000_000,
                output_tokens: 1_000_000,
                thoughts_tokens: 1_000_000,
            },
            t1 + 1_000,
        );
        // Neon: 2M in ($6) + 20M cache ($3) + 2M out+think ($30) = $39.00. Total = $55.00 actual.
        store.update_quota_buckets(
            "a@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini".to_owned(),
                remaining_fraction: 0.0,
                reset_at_unix: Some(reset1_ticking),
                updated_at_unix: t1 + 1_100,
            }],
            t1 + 1_100,
        );

        let reports_full = store.accounts()[0].weekly_bucket_reports(store.pricing_overrides());
        let rf = &reports_full[0];
        assert_eq!(rf.kind, crate::pricing::WeeklyEstimateKind::ActualExhausted);
        assert!((rf.weekly_usd.unwrap() - 55.0).abs() < 1e-6);
        assert_eq!(rf.remaining_usd, Some(0.0));
        assert_eq!(rf.models.len(), 2);
        // Sorted by USD descending: Neon ($39) before Carbon ($16).
        assert_eq!(rf.models[0].model, "gemini-4-neon-high");
        assert_eq!(rf.models[1].model, "gemini-4-carbon-high");

        // Weekly reset rolls over cleanly to a new empty cycle.
        let t2 = reset1_ticking + 10;
        let reset2 = t2 + 604_800;
        store.update_quota_buckets(
            "a@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini".to_owned(),
                remaining_fraction: 1.0,
                reset_at_unix: Some(reset2),
                updated_at_unix: t2,
            }],
            t2,
        );
        let reports_reset = store.accounts()[0].weekly_bucket_reports(store.pricing_overrides());
        assert_eq!(
            reports_reset[0].kind,
            crate::pricing::WeeklyEstimateKind::Empty
        );
        assert_eq!(reports_reset[0].used_tokens.total_tokens(), 0);
    }

    #[test]
    fn weekly_usage_merges_pre_probe_argon_into_gemini_on_ultra_tiers() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("ultra@example.com")],
        );
        let now = 1_700_000_000u64;
        // Request recorded before `/usage` reveals Ultra has no dedicated argon bucket.
        store.record_usage(
            "ultra@example.com",
            Some("gemini-4-argon-high"),
            &UsageDelta {
                prompt_tokens: 1_000_000,
                cached_tokens: 0,
                output_tokens: 100_000,
                thoughts_tokens: 0,
            },
            now,
        );
        assert!(
            store.accounts()[0]
                .weekly_usage
                .contains_key("gemini-argon-wtu-weekly")
        );

        store.update_quota_buckets(
            "ultra@example.com",
            vec![QuotaBucket {
                bucket_id: "gemini-weekly".to_owned(),
                group_name: "Gemini".to_owned(),
                remaining_fraction: 0.90,
                reset_at_unix: Some(now + 604_800),
                updated_at_unix: now + 5,
            }],
            now + 5,
        );
        assert!(
            !store.accounts()[0]
                .weekly_usage
                .contains_key("gemini-argon-wtu-weekly")
        );
        let gemini = &store.accounts()[0].weekly_usage["gemini-weekly"];
        assert_eq!(gemini.by_model["gemini-4-argon-high"].requests, 1);
    }

    #[test]
    fn location_cooldown_clears_only_typed_location_cause() {
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("free@example.com")],
        );
        let now = 1_700_000_000u64;

        store.mark_location_cooldown(
            "free@example.com",
            Duration::from_secs(300),
            "HTTP 403 location unavailable".to_owned(),
            now,
        );
        assert!(!store.is_account_eligible("free@example.com", None, now + 10));
        assert_eq!(
            store.accounts()[0]
                .global_cooldown
                .as_ref()
                .and_then(|c| c.cause),
            Some(CooldownCause::LocationUnavailable)
        );
        assert!(store.clear_location_cooldown("free@example.com"));
        assert!(store.is_account_eligible("free@example.com", None, now + 10));

        // Non-location global cooldowns must not be cleared by `clear_location_cooldown`.
        store.mark_global_cooldown(
            "free@example.com",
            Duration::from_secs(300),
            "HTTP 401 Unauthorized".to_owned(),
            now,
        );
        assert!(!store.clear_location_cooldown("free@example.com"));
        assert!(!store.is_account_eligible("free@example.com", None, now + 10));
    }

    #[test]
    fn exhausted_usage_fallback_skips_unsupported_ready_account_and_prefers_ultra_over_pro() {
        let mut pro = dummy_account("pro@example.com");
        pro.account_tier = Some("free-tier+g1-pro-tier".to_owned());
        let mut ultra = dummy_account("ultra@example.com");
        ultra.account_tier = Some("free-tier+g1-ultra-tier".to_owned());
        let mut free = dummy_account("free@example.com");
        free.account_tier = Some("free-tier".to_owned());

        let mut store =
            AccountStore::new(PathBuf::from("/tmp/unused.json"), vec![pro, ultra, free]);
        let empty = HashSet::new();
        let now = 1_000u64;

        // Free account is READY but does not support `gemini-4-neon-high`.
        store.mark_model_unsupported("free@example.com", "gemini-4-neon-high");
        store.mark_group_cooldown(
            "pro@example.com",
            "gemini",
            Duration::from_secs(60),
            "exhausted".to_owned(),
            now,
        );
        store.mark_group_cooldown(
            "ultra@example.com",
            "gemini",
            Duration::from_secs(3_600),
            "exhausted".to_owned(),
            now,
        );

        // Must ignore the READY Free account that cannot serve the model, and pick Ultra
        // over Pro even though Pro has lower index and shorter cooldown.
        assert_eq!(
            store
                .select_for_usage_or_metadata(Some("gemini-4-neon-high"), &empty, now + 10)
                .unwrap()
                .email,
            "ultra@example.com"
        );

        // When all tiers support a shared model and every tier is exhausted, Ultra wins.
        store.mark_group_cooldown(
            "free@example.com",
            "gemini",
            Duration::from_secs(30),
            "exhausted".to_owned(),
            now,
        );
        assert_eq!(
            store
                .select_for_usage_or_metadata(Some("gemini-3.8-flash-medium"), &empty, now + 10)
                .unwrap()
                .email,
            "ultra@example.com"
        );

        // Within the same Ultra tier, the earliest-resetting Ultra account wins.
        let mut ultra2 = dummy_account("ultra2@example.com");
        ultra2.account_tier = Some("free-tier+g1-ultra-tier".to_owned());
        store.upsert_account(ultra2);
        store.mark_group_cooldown(
            "ultra2@example.com",
            "gemini",
            Duration::from_secs(120),
            "exhausted".to_owned(),
            now,
        );
        assert_eq!(
            store
                .select_for_usage_or_metadata(Some("gemini-4-neon-high"), &empty, now + 10)
                .unwrap()
                .email,
            "ultra2@example.com"
        );

        // When no account supports the active model at all, fallback still picks the
        // earliest-resetting Ultra account rather than dropping to Pro or Free.
        for email in [
            "pro@example.com",
            "ultra@example.com",
            "ultra2@example.com",
            "free@example.com",
        ] {
            store.mark_model_unsupported(email, "retired-model");
        }
        assert_eq!(
            store
                .select_for_usage_or_metadata(Some("retired-model"), &empty, now + 10)
                .unwrap()
                .email,
            "ultra2@example.com"
        );
    }

    #[test]
    fn model_catalog_selects_uncaptured_higher_tier_account_after_upgrade() {
        let mut ultra = dummy_account("ultra@example.com");
        ultra.account_tier = Some("free-tier+g1-ultra-tier".to_owned());
        let mut pro = dummy_account("pro@example.com");
        pro.account_tier = Some("free-tier+g1-pro-tier".to_owned());

        let mut store = AccountStore::new(PathBuf::from("/tmp/unused.json"), vec![pro, ultra]);
        let empty = HashSet::new();
        let now = 1_000u64;

        // Pro already has a captured catalog; upgraded Ultra has `available_models = None`.
        store.update_available_models(
            "pro@example.com",
            ["m-a", "m-b", "m-c"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        );
        assert_eq!(
            store.select_for_model_catalog(&empty, now).unwrap().email,
            "ultra@example.com"
        );

        // Once Ultra captures its catalog, standard widest-catalog selection applies.
        store.update_available_models(
            "ultra@example.com",
            ["m-a", "m-b", "m-c", "m-ultra"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
        );
        assert_eq!(
            store.select_for_model_catalog(&empty, now).unwrap().email,
            "ultra@example.com"
        );
    }

    #[test]
    fn cached_reset_for_model_none_returns_none_and_quota_refresh_clears_untyped_global_cooldown() {
        let now = 1_700_000_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![dummy_account("ultra@example.com")],
        );
        store.update_quota_buckets(
            "ultra@example.com",
            vec![
                quota_bucket("gemini-5h", 0.97, Some(now + 15_000), now),
                quota_bucket("gemini-weekly", 0.67, Some(now + 100_000), now),
                quota_bucket("3p-weekly", 1.0, None, now),
            ],
            now,
        );

        // Model-less lookup must never borrow a gemini bucket reset timestamp.
        assert_eq!(store.accounts()[0].cached_reset_for_model(None, now), None);
        let snap = store.snapshot_for_target("ultra@example.com").unwrap();
        assert_eq!(snap.cached_reset_for_model(None, now), None);
        assert_eq!(
            snap.cached_reset_for_model(Some("gemini-4-neon-high"), now),
            Some(now + 15_000)
        );

        // Stale untyped global_cooldown is cleared when a live quota refresh updates buckets;
        // exhausted groups get authoritative group_cooldowns while healthy groups recover.
        store.mark_global_cooldown(
            "ultra@example.com",
            Duration::from_secs(100_000),
            "Resource has been exhausted (e.g. check quota).".to_owned(),
            now,
        );
        assert!(!store.is_account_eligible("ultra@example.com", Some("claude-opus-5-5-high"), now));

        store.update_quota_buckets(
            "ultra@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.0, Some(now + 90_000), now + 5),
                quota_bucket("gemini-5h", 1.0, Some(now + 18_000), now + 5),
                quota_bucket("3p-weekly", 1.0, None, now + 5),
            ],
            now + 5,
        );
        assert!(store.accounts()[0].global_cooldown.is_none());
        assert!(!store.is_account_eligible(
            "ultra@example.com",
            Some("gemini-4-neon-high"),
            now + 5
        ));
        assert!(store.is_account_eligible(
            "ultra@example.com",
            Some("claude-opus-5-5-high"),
            now + 5
        ));

        // Typed LocationUnavailable global cooldown is preserved by update_quota_buckets alone
        // (cleared explicitly via clear_location_cooldown).
        store.mark_location_cooldown(
            "ultra@example.com",
            Duration::from_secs(300),
            "HTTP 403 location unavailable".to_owned(),
            now + 10,
        );
        store.update_quota_buckets(
            "ultra@example.com",
            vec![quota_bucket("gemini-5h", 1.0, Some(now + 18_000), now + 15)],
            now + 15,
        );
        assert_eq!(
            store.accounts()[0]
                .global_cooldown
                .as_ref()
                .and_then(|c| c.cause),
            Some(CooldownCause::LocationUnavailable)
        );
    }

    #[test]
    fn auto_refresh_defaults_include_3p_and_3p_tracks_weekly_only() {
        let defaults = AutoRefreshConfig::default();
        assert_eq!(defaults.groups, vec!["gemini".to_owned(), "3p".to_owned()]);
        assert!(auto_refresh_tracks_five_hour("gemini"));
        assert!(!auto_refresh_tracks_five_hour("3p"));

        let now = 200_000u64;
        let mut store = AccountStore::new(
            PathBuf::from("/tmp/unused.json"),
            vec![
                dummy_account("active-3p-weekly@example.com"),
                dummy_account("idle-3p-weekly@example.com"),
            ],
        );
        for email in ["active-3p-weekly@example.com", "idle-3p-weekly@example.com"] {
            store.update_available_models(
                email,
                model_set(&["gemini-4-hydrogen-low", "claude-sonnet-5-5-low"]),
            );
        }

        // Active 3p-weekly with idle 3p-5h (100%, no reset timestamp) must stay Active so
        // idle 5-hour rollovers never spend Claude weekly quota on warmup pings.
        store.update_quota_buckets(
            "active-3p-weekly@example.com",
            vec![
                quota_bucket("3p-weekly", 0.92, Some(now + 550_000), now),
                quota_bucket("3p-5h", 1.0, None, now),
            ],
            now,
        );
        assert_eq!(
            store.accounts()[0].five_hour_window_state("3p", DEFAULT_3P_WARMUP_MODEL, now),
            FiveHourWindowState::Active {
                reset_at_unix: now + 550_000
            }
        );

        // Idle 3p-weekly (100%, no reset timestamp) must trigger NeedsRefresh even while
        // the account's gemini group is cooled down.
        store.update_quota_buckets(
            "idle-3p-weekly@example.com",
            vec![
                quota_bucket("gemini-weekly", 0.0, Some(now + 10_000), now),
                quota_bucket("3p-weekly", 1.0, None, now),
                quota_bucket("3p-5h", 1.0, None, now),
            ],
            now,
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state("3p", DEFAULT_3P_WARMUP_MODEL, now),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: false
            }
        );

        // Starting 3p records only weekly_window_until, never five_hour_window_until, and
        // stays Active across an immediate rounded /usage snapshot until the 7-day cycle ends.
        store.mark_five_hour_window_started("idle-3p-weekly@example.com", "3p", now);
        assert!(
            !store.accounts()[1]
                .five_hour_window_until
                .contains_key("3p")
        );
        assert_eq!(
            store.accounts()[1].weekly_window_until.get("3p"),
            Some(&(now + WEEKLY_WINDOW_SECS))
        );
        store.update_quota_buckets(
            "idle-3p-weekly@example.com",
            vec![
                quota_bucket(
                    "3p-weekly",
                    1.0,
                    Some(now + 2 + WEEKLY_WINDOW_SECS),
                    now + 2,
                ),
                quota_bucket("3p-5h", 1.0, None, now + 2),
            ],
            now + 2,
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state(
                "3p",
                DEFAULT_3P_WARMUP_MODEL,
                now + FIVE_HOUR_WINDOW_SECS + 100
            ),
            FiveHourWindowState::Active {
                reset_at_unix: now + WEEKLY_WINDOW_SECS
            }
        );
        assert_eq!(
            store.accounts()[1].five_hour_window_state(
                "3p",
                DEFAULT_3P_WARMUP_MODEL,
                now + WEEKLY_WINDOW_SECS + 1
            ),
            FiveHourWindowState::NeedsRefresh {
                needs_quota_precheck: true
            }
        );
    }
}
