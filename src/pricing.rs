use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::detector::normalize_model_id;
use crate::store::{QuotaBucket, TokenCounters, WeeklyCycleUsage};

/// Minimum observed weekly quota drop (0.5%) required before extrapolating weekly capacity,
/// preventing division noise from single warmup pings or rounding jitter.
pub const MIN_EXTRAPOLATION_FRACTION_DROP: f64 = 0.005;

/// Remaining-fraction floor treated as a full 100% cycle baseline when tracking starts.
pub const FULL_CYCLE_BASELINE_MIN: f64 = 0.999;

/// Standard public API pricing in USD per 1,000,000 tokens (non-promotional tier).
/// `output_per_mtok` applies to both candidate output tokens and reasoning/thoughts tokens.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct ModelPricing {
    pub input_per_mtok: f64,
    pub cached_per_mtok: f64,
    pub output_per_mtok: f64,
}

impl ModelPricing {
    pub const fn new(input_per_mtok: f64, cached_per_mtok: f64, output_per_mtok: f64) -> Self {
        Self {
            input_per_mtok,
            cached_per_mtok,
            output_per_mtok,
        }
    }

    /// Computes equivalent public API cost in USD for `tokens`.
    pub fn cost_usd(self, tokens: &TokenCounters) -> f64 {
        let non_cached = tokens.input_tokens as f64 * self.input_per_mtok;
        let cached = tokens.cached_tokens as f64 * self.cached_per_mtok;
        let output = tokens.output_tokens.saturating_add(tokens.thoughts_tokens) as f64
            * self.output_per_mtok;
        (non_cached + cached + output) / 1_000_000.0
    }
}

/// Resolves standard public API pricing (non-promotional) for `model`, checking runtime
/// operator `overrides` (exact match, then longest prefix match) ahead of built-in rates.
/// Returns `None` for unrecognized models instead of fabricating a price.
pub fn pricing_for_model(
    model: &str,
    overrides: &BTreeMap<String, ModelPricing>,
) -> Option<ModelPricing> {
    let normalized = normalize_model_id(model).to_ascii_lowercase();
    if normalized.is_empty() {
        return None;
    }

    // Operator runtime overrides take precedence (exact match first, then longest prefix).
    let mut best_override: Option<(usize, ModelPricing)> = None;
    for (pattern, &rate) in overrides {
        let key = normalize_model_id(pattern).to_ascii_lowercase();
        if key.is_empty() {
            continue;
        }
        if key == normalized {
            return Some(rate);
        }
        if normalized.starts_with(&key)
            && best_override.is_none_or(|(best_len, _)| key.len() > best_len)
        {
            best_override = Some((key.len(), rate));
        }
    }
    if let Some((_, rate)) = best_override {
        return Some(rate);
    }

    default_pricing_for_normalized(&normalized)
}

/// Built-in standard (non-promotional) public API rates per 1M tokens.
fn default_pricing_for_normalized(lower: &str) -> Option<ModelPricing> {
    // Gemini 4 Carbon & Argon: standard Gemini API tier ($4 in / $0.20 cached 95% off / $20 out+think).
    // Excludes temporary API-only introductory promotional pricing.
    if lower.starts_with("gemini-4-carbon")
        || lower.starts_with("gemini-4-argon")
        || lower.starts_with("gemini-pro-orchestrator-argon")
        || lower.starts_with("orchestrator-g1-pro")
    {
        return Some(ModelPricing::new(4.00, 0.20, 20.00));
    }

    // Gemini 4 Neon: standard Gemini API tier ($3 in / $0.15 cached 95% off / $15 out+think).
    if lower.starts_with("gemini-4-neon")
        || lower.starts_with("gemini-pro-orchestrator-neon")
        || lower == "gemini-pro-orchestrator"
    {
        return Some(ModelPricing::new(3.00, 0.15, 15.00));
    }

    // Gemini 4 Hydrogen: standard Gemini API tier ($1.50 in / $0.075 cached 95% off / $7.50 out+think).
    if lower.starts_with("gemini-4-hydrogen") {
        return Some(ModelPricing::new(1.50, 0.075, 7.50));
    }

    // Gemini 3.8 Flash: standard non-promotional Gemini API tier ($1.50 in / $0.075 cached / $7.50 out+think).
    if lower.starts_with("gemini-3.8-flash") {
        return Some(ModelPricing::new(1.50, 0.075, 7.50));
    }

    // Gemini 3.5 Flash-Lite: standard Gemini API tier ($0.30 in / $0.03 cached / $2.50 out+think).
    if lower.starts_with("gemini-3.5-flash-lite") {
        return Some(ModelPricing::new(0.30, 0.03, 2.50));
    }

    // Gemini 3.1 Flash-Lite: standard Gemini API tier ($0.25 in / $0.025 cached / $1.50 out+think).
    if lower.starts_with("gemini-3.1-flash-lite") {
        return Some(ModelPricing::new(0.25, 0.025, 1.50));
    }

    // Gemini 3 / 3.1 Flash: standard Gemini API tier ($0.50 in / $0.05 cached / $3.00 out+think).
    if lower.starts_with("gemini-3-flash")
        || lower.starts_with("gemini-3.1-flash")
        || lower.starts_with("gemini-flash-worker")
    {
        return Some(ModelPricing::new(0.50, 0.05, 3.00));
    }

    // Gemini 2.5 Pro (<=200k standard tier): $1.25 in / $0.125 cached / $10.00 out+think.
    if lower.starts_with("gemini-2.5-pro") {
        return Some(ModelPricing::new(1.25, 0.125, 10.00));
    }

    // Gemini 2.5 Flash-Lite & tab-completion flash-lite previews: $0.10 in / $0.01 cached / $0.40 out+think.
    if lower.starts_with("gemini-2.5-flash-lite")
        || lower.starts_with("tab_flash_lite")
        || lower.starts_with("tab_jump_flash_lite")
    {
        return Some(ModelPricing::new(0.10, 0.01, 0.40));
    }

    // Gemini 2.5 Flash: $0.30 in / $0.03 cached / $2.50 out+think.
    if lower.starts_with("gemini-2.5-flash") {
        return Some(ModelPricing::new(0.30, 0.03, 2.50));
    }

    // Anthropic Claude Opus 5.5: $4.00 in / $0.20 cached / $20.00 out+think.
    if lower.starts_with("claude-opus-5-5") {
        return Some(ModelPricing::new(4.00, 0.20, 20.00));
    }

    // Anthropic Claude Opus 4.6: $5.00 in / $0.50 cached / $25.00 out+think.
    if lower.starts_with("claude-opus-4-6") {
        return Some(ModelPricing::new(5.00, 0.50, 25.00));
    }

    // Anthropic Claude Sonnet 5.5: $2.00 in / $0.10 cached / $10.00 out+think.
    if lower.starts_with("claude-sonnet-5-5") {
        return Some(ModelPricing::new(2.00, 0.10, 10.00));
    }

    // Anthropic Claude Sonnet 4.6: $3.00 in / $0.30 cached / $15.00 out+think.
    if lower.starts_with("claude-sonnet-4-6") {
        return Some(ModelPricing::new(3.00, 0.30, 15.00));
    }

    // Open-weight GPT-OSS 120B standard hosted reference rate: $0.15 in / $0.015 cached / $0.60 out.
    if lower.starts_with("gpt-oss-120b") {
        return Some(ModelPricing::new(0.15, 0.015, 0.60));
    }

    None
}

/// Classification of a weekly bucket's capacity computation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WeeklyEstimateKind {
    /// Weekly bucket is exhausted (`remaining_fraction == 0`) and was tracked from a full
    /// 100% baseline: numbers are exact actuals with no extrapolation.
    ActualExhausted,
    /// Weekly capacity is extrapolated from an observed quota drop (`>= 0.5%`).
    Extrapolated,
    /// Usage has been recorded, but observed quota drop is below threshold or not yet synced.
    Pending,
    /// No usage recorded in this weekly cycle yet.
    Empty,
}

/// Per-model usage breakdown inside one weekly quota bucket.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelWeeklyBreakdown {
    pub model: String,
    pub tokens: TokenCounters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pricing: Option<ModelPricing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_share: Option<f64>,
    /// Extrapolated total tokens for a full week if 100% of this bucket's weekly API USD were
    /// spent on this model at its observed token/cache mix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sole_model_weekly_tokens: Option<u64>,
    /// Extrapolated remaining tokens available on this model at its observed token/cache mix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sole_model_remaining_tokens: Option<u64>,
}

/// Evaluated API-USD and token capacity report for a single weekly quota bucket.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WeeklyBucketReport {
    pub bucket_id: String,
    pub remaining_fraction: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_at_unix: Option<u64>,
    pub kind: WeeklyEstimateKind,
    pub exhausted: bool,
    pub full_cycle_observed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_fraction: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced_fraction: Option<f64>,
    pub observed_fraction_drop: f64,
    /// Live tokens consumed in this weekly cycle across all models in the bucket.
    pub used_tokens: TokenCounters,
    /// Live API USD consumed in this weekly cycle across priced models.
    pub used_usd: f64,
    /// Tokens consumed on models without a pricing entry.
    pub unpriced_tokens: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unpriced_models: Vec<String>,
    /// Weekly API USD capacity: exact actual when `ActualExhausted`, extrapolated when `Extrapolated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weekly_usd: Option<f64>,
    /// Remaining API USD capacity (`0.0` when exhausted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_usd: Option<f64>,
    /// Weekly token capacity at current usage mix: exact actual when `ActualExhausted`, extrapolated when `Extrapolated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weekly_tokens: Option<TokenCounters>,
    /// Remaining token capacity at current usage mix (`0` when exhausted).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_tokens: Option<TokenCounters>,
    /// Per-model actual usage breakdown (sorted by API USD descending, then total tokens descending).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelWeeklyBreakdown>,
}

fn aggregate_model_map(
    by_model: &BTreeMap<String, TokenCounters>,
    overrides: &BTreeMap<String, ModelPricing>,
) -> (TokenCounters, f64, u64, Vec<String>) {
    let mut totals = TokenCounters::default();
    let mut usd = 0.0;
    let mut unpriced_tokens = 0u64;
    let mut unpriced_models = Vec::new();
    for (model, counters) in by_model {
        totals.add_counters(counters);
        match pricing_for_model(model, overrides) {
            Some(rate) => usd += rate.cost_usd(counters),
            None => {
                unpriced_tokens = unpriced_tokens.saturating_add(counters.total_tokens());
                unpriced_models.push(model.clone());
            }
        }
    }
    (totals, usd, unpriced_tokens, unpriced_models)
}

fn compute_observed_delta(
    tracker: &WeeklyCycleUsage,
    overrides: &BTreeMap<String, ModelPricing>,
) -> (TokenCounters, f64, TokenCounters, f64) {
    let mut synced_totals = TokenCounters::default();
    let mut synced_usd = 0.0;
    let mut observed_totals = TokenCounters::default();
    let mut observed_usd = 0.0;

    for (model, synced) in &tracker.synced_by_model {
        synced_totals.add_counters(synced);
        let base = tracker
            .baseline_by_model
            .get(model)
            .cloned()
            .unwrap_or_default();
        let delta = synced.sub_saturating(&base);
        observed_totals.add_counters(&delta);
        if let Some(rate) = pricing_for_model(model, overrides) {
            synced_usd += rate.cost_usd(synced);
            observed_usd += rate.cost_usd(&delta);
        }
    }

    (observed_totals, observed_usd, synced_totals, synced_usd)
}

fn scale_counters(counters: &TokenCounters, factor: f64) -> TokenCounters {
    let scale = |v: u64| ((v as f64) * factor).round().max(0.0) as u64;
    TokenCounters {
        requests: scale(counters.requests),
        input_tokens: scale(counters.input_tokens),
        cached_tokens: scale(counters.cached_tokens),
        output_tokens: scale(counters.output_tokens),
        thoughts_tokens: scale(counters.thoughts_tokens),
    }
}

/// Computes the API-USD and token capacity report for a single weekly quota bucket.
pub fn evaluate_weekly_bucket(
    bucket: &QuotaBucket,
    tracker: Option<&WeeklyCycleUsage>,
    overrides: &BTreeMap<String, ModelPricing>,
) -> WeeklyBucketReport {
    let rem_frac = bucket.remaining_fraction.clamp(0.0, 1.0);
    let exhausted = rem_frac <= 0.0;

    let Some(tracker) = tracker else {
        return WeeklyBucketReport {
            bucket_id: bucket.bucket_id.clone(),
            remaining_fraction: rem_frac,
            reset_at_unix: bucket.reset_at_unix,
            kind: WeeklyEstimateKind::Empty,
            exhausted,
            full_cycle_observed: false,
            baseline_fraction: None,
            synced_fraction: None,
            observed_fraction_drop: 0.0,
            used_tokens: TokenCounters::default(),
            used_usd: 0.0,
            unpriced_tokens: 0,
            unpriced_models: Vec::new(),
            weekly_usd: None,
            remaining_usd: None,
            weekly_tokens: None,
            remaining_tokens: None,
            models: Vec::new(),
        };
    };

    let (used_tokens, used_usd, unpriced_tokens, unpriced_models) =
        aggregate_model_map(&tracker.by_model, overrides);
    let full_cycle_observed = tracker
        .baseline_fraction
        .is_some_and(|bf| bf >= FULL_CYCLE_BASELINE_MIN);
    let observed_fraction_drop = match (tracker.baseline_fraction, tracker.synced_fraction) {
        (Some(bf), Some(sf)) => (bf - sf).clamp(0.0, 1.0),
        _ => 0.0,
    };

    let (observed_tokens, observed_usd, synced_totals, synced_usd) =
        compute_observed_delta(tracker, overrides);
    let unsynced_tokens = used_tokens.sub_saturating(&synced_totals);
    let unsynced_usd = (used_usd - synced_usd).max(0.0);

    let (kind, weekly_usd, remaining_usd, weekly_tokens, remaining_tokens) =
        if used_tokens.requests == 0 && used_tokens.total_tokens() == 0 {
            (WeeklyEstimateKind::Empty, None, None, None, None)
        } else if exhausted && full_cycle_observed {
            (
                WeeklyEstimateKind::ActualExhausted,
                (used_usd > 0.0 || unpriced_tokens == 0).then_some(used_usd),
                Some(0.0),
                Some(used_tokens.clone()),
                Some(TokenCounters::default()),
            )
        } else if observed_fraction_drop >= MIN_EXTRAPOLATION_FRACTION_DROP
            && observed_tokens.total_tokens() > 0
        {
            let inv_drop = 1.0 / observed_fraction_drop;
            let est_weekly_usd = (observed_usd > 0.0).then_some(observed_usd * inv_drop);
            let est_rem_usd = if exhausted {
                Some(0.0)
            } else {
                est_weekly_usd.map(|w| (w * rem_frac - unsynced_usd).max(0.0))
            };
            let est_weekly_tokens = scale_counters(&observed_tokens, inv_drop);
            let est_rem_tokens = if exhausted {
                TokenCounters::default()
            } else {
                scale_counters(&observed_tokens, rem_frac * inv_drop)
                    .sub_saturating(&unsynced_tokens)
            };
            (
                WeeklyEstimateKind::Extrapolated,
                est_weekly_usd,
                est_rem_usd,
                Some(est_weekly_tokens),
                Some(est_rem_tokens),
            )
        } else {
            (WeeklyEstimateKind::Pending, None, None, None, None)
        };

    let mut models: Vec<ModelWeeklyBreakdown> = tracker
        .by_model
        .iter()
        .map(|(model, counters)| {
            let pricing = pricing_for_model(model, overrides);
            let model_usd = pricing.map(|r| r.cost_usd(counters));
            let cost_share = match (model_usd, used_usd) {
                (Some(u), total) if total > 0.0 => Some((u / total).clamp(0.0, 1.0)),
                _ => None,
            };
            let (sole_wk, sole_rem) = if kind == WeeklyEstimateKind::Extrapolated
                && !exhausted
                && let (Some(u), Some(w_usd), Some(r_usd)) = (model_usd, weekly_usd, remaining_usd)
                && u > 0.0
                && counters.total_tokens() > 0
            {
                let usd_per_tok = u / counters.total_tokens() as f64;
                (
                    Some((w_usd / usd_per_tok).round().max(0.0) as u64),
                    Some((r_usd / usd_per_tok).round().max(0.0) as u64),
                )
            } else {
                (None, None)
            };
            ModelWeeklyBreakdown {
                model: model.clone(),
                tokens: counters.clone(),
                pricing,
                used_usd: model_usd,
                cost_share,
                sole_model_weekly_tokens: sole_wk,
                sole_model_remaining_tokens: sole_rem,
            }
        })
        .collect();

    models.sort_by(|a, b| {
        b.used_usd
            .unwrap_or(-1.0)
            .total_cmp(&a.used_usd.unwrap_or(-1.0))
            .then_with(|| b.tokens.total_tokens().cmp(&a.tokens.total_tokens()))
            .then_with(|| a.model.cmp(&b.model))
    });

    WeeklyBucketReport {
        bucket_id: bucket.bucket_id.clone(),
        remaining_fraction: rem_frac,
        reset_at_unix: bucket.reset_at_unix.or(tracker.reset_at_unix),
        kind,
        exhausted,
        full_cycle_observed,
        baseline_fraction: tracker.baseline_fraction,
        synced_fraction: tracker.synced_fraction,
        observed_fraction_drop,
        used_tokens,
        used_usd,
        unpriced_tokens,
        unpriced_models,
        weekly_usd,
        remaining_usd,
        weekly_tokens,
        remaining_tokens,
        models,
    }
}

/// Formats an API USD figure compactly (`$0.04`, `$12.50`, `$142.80`, `$1240`).
pub fn format_usd(amount: f64) -> String {
    let clamped = if amount.is_finite() && amount > 0.0 {
        amount
    } else {
        0.0
    };
    if clamped >= 1_000.0 {
        format!("${clamped:.0}")
    } else {
        format!("${clamped:.2}")
    }
}

/// Formats the compact API-USD annotation appended to weekly bucket rows in `agy-proxy accounts`.
/// Returns `None` when the weekly bucket has no recorded usage in the current cycle.
pub fn format_accounts_weekly_usd_summary(report: &WeeklyBucketReport) -> Option<String> {
    let plus = if report.unpriced_tokens > 0 { "+" } else { "" };
    match report.kind {
        WeeklyEstimateKind::Empty => None,
        WeeklyEstimateKind::ActualExhausted => {
            let actual = report.weekly_usd.unwrap_or(report.used_usd);
            Some(format!("actual {}{plus}", format_usd(actual)))
        }
        WeeklyEstimateKind::Extrapolated => {
            let weekly = report.weekly_usd?;
            if report.exhausted {
                let pct = report.observed_fraction_drop * 100.0;
                Some(format!(
                    "~{}{plus}/wk ({}{plus} tracked across {pct:.0}%)",
                    format_usd(weekly),
                    format_usd(report.used_usd),
                ))
            } else {
                let rem = report.remaining_usd.unwrap_or(0.0);
                let verb = if report.full_cycle_observed {
                    "used"
                } else {
                    "tracked"
                };
                Some(format!(
                    "~{}{plus}/wk ({verb} {}{plus}, ~{} left)",
                    format_usd(weekly),
                    format_usd(report.used_usd),
                    format_usd(rem),
                ))
            }
        }
        WeeklyEstimateKind::Pending => {
            if report.used_usd > 0.0 {
                Some(format!(
                    "{}{plus} used (est. pending)",
                    format_usd(report.used_usd)
                ))
            } else if report.unpriced_tokens > 0 {
                Some("unpriced usage".to_owned())
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counters(
        requests: u64,
        input: u64,
        cached: u64,
        output: u64,
        thoughts: u64,
    ) -> TokenCounters {
        TokenCounters {
            requests,
            input_tokens: input,
            cached_tokens: cached,
            output_tokens: output,
            thoughts_tokens: thoughts,
        }
    }

    fn weekly_bucket(bucket_id: &str, remaining_fraction: f64) -> QuotaBucket {
        QuotaBucket {
            bucket_id: bucket_id.to_owned(),
            group_name: "Gemini".to_owned(),
            remaining_fraction,
            reset_at_unix: Some(2_000_000),
            updated_at_unix: 1_000_000,
        }
    }

    #[test]
    fn carbon_uses_standard_non_promotional_pricing() {
        let overrides = BTreeMap::new();
        let carbon = pricing_for_model("gemini-4-carbon-high", &overrides).unwrap();
        assert_eq!(carbon, ModelPricing::new(4.00, 0.20, 20.00));
        let neon = pricing_for_model("gemini-4-neon-high", &overrides).unwrap();
        assert_eq!(neon, ModelPricing::new(3.00, 0.15, 15.00));
        let hydrogen = pricing_for_model("gemini-4-hydrogen-high", &overrides).unwrap();
        assert_eq!(hydrogen, ModelPricing::new(1.50, 0.075, 7.50));
        let argon = pricing_for_model("gemini-4-argon-high", &overrides).unwrap();
        assert_eq!(argon, ModelPricing::new(4.00, 0.20, 20.00));
        let flash38 = pricing_for_model("gemini-3.8-flash-medium", &overrides).unwrap();
        assert_eq!(flash38, ModelPricing::new(1.50, 0.075, 7.50));
        let opus55 = pricing_for_model("claude-opus-5-5-high", &overrides).unwrap();
        assert_eq!(opus55, ModelPricing::new(4.00, 0.20, 20.00));
        let sonnet55 = pricing_for_model("claude-sonnet-5-5-low", &overrides).unwrap();
        assert_eq!(sonnet55, ModelPricing::new(2.00, 0.10, 10.00));
        assert_eq!(pricing_for_model("unknown-future-model", &overrides), None);
    }

    #[test]
    fn operator_overrides_take_precedence_with_longest_prefix() {
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "gemini-4-carbon".to_owned(),
            ModelPricing::new(5.0, 0.25, 25.0),
        );
        overrides.insert(
            "gemini-4-carbon-high".to_owned(),
            ModelPricing::new(6.0, 0.30, 30.0),
        );
        assert_eq!(
            pricing_for_model("gemini-4-carbon-high", &overrides),
            Some(ModelPricing::new(6.0, 0.30, 30.0))
        );
        assert_eq!(
            pricing_for_model("gemini-4-carbon-low", &overrides),
            Some(ModelPricing::new(5.0, 0.25, 25.0))
        );
    }

    #[test]
    fn evaluates_in_progress_extrapolation_without_unsynced_inflation() {
        let overrides = BTreeMap::new();
        // 1M input ($3) + 20M cached ($3) + 0.1M out ($1.5) + 0.1M think ($1.5) = $9.00 on Neon.
        let synced_neon = counters(10, 1_000_000, 20_000_000, 100_000, 100_000);
        // Additional unsynced request after last /usage sync: 1M input ($3.00).
        let live_neon = counters(11, 2_000_000, 20_000_000, 100_000, 100_000);

        let mut synced_map = BTreeMap::new();
        synced_map.insert("gemini-4-neon-high".to_owned(), synced_neon);
        let mut live_map = BTreeMap::new();
        live_map.insert("gemini-4-neon-high".to_owned(), live_neon);

        let tracker = WeeklyCycleUsage {
            reset_at_unix: Some(2_000_000),
            baseline_fraction: Some(1.0),
            baseline_by_model: BTreeMap::new(),
            synced_fraction: Some(0.80),
            synced_at_unix: Some(1_000_000),
            synced_by_model: synced_map,
            by_model: live_map,
        };

        let report = evaluate_weekly_bucket(
            &weekly_bucket("gemini-weekly", 0.80),
            Some(&tracker),
            &overrides,
        );
        assert_eq!(report.kind, WeeklyEstimateKind::Extrapolated);
        assert!(report.full_cycle_observed);
        // Synced $9.00 over 20% drop => $45.00/wk (NOT inflated by the $3 unsynced request).
        assert!((report.weekly_usd.unwrap() - 45.0).abs() < 1e-6);
        // Live used is $12.00; remaining is 45 * 0.80 - 3.00 unsynced = $33.00.
        assert!((report.used_usd - 12.0).abs() < 1e-6);
        assert!((report.remaining_usd.unwrap() - 33.0).abs() < 1e-6);
        // Weekly token estimate: 21.2M / 0.20 = 106.0M total.
        assert_eq!(
            report.weekly_tokens.as_ref().unwrap().total_tokens(),
            106_000_000
        );
        // Remaining tokens: 21.2M * 4 - 1M unsynced = 83.8M total.
        assert_eq!(
            report.remaining_tokens.as_ref().unwrap().total_tokens(),
            83_800_000
        );
    }

    #[test]
    fn evaluates_exhausted_full_cycle_as_actual_without_extrapolation() {
        let overrides = BTreeMap::new();
        let carbon = counters(50, 2_000_000, 40_000_000, 500_000, 500_000);
        // $8 in + $8 cache + $20 out+think = $36.00
        let mut map = BTreeMap::new();
        map.insert("gemini-4-carbon-high".to_owned(), carbon.clone());

        let tracker = WeeklyCycleUsage {
            reset_at_unix: Some(2_000_000),
            baseline_fraction: Some(1.0),
            baseline_by_model: BTreeMap::new(),
            synced_fraction: Some(0.0),
            synced_at_unix: Some(1_000_000),
            synced_by_model: map.clone(),
            by_model: map,
        };

        let report = evaluate_weekly_bucket(
            &weekly_bucket("gemini-weekly", 0.0),
            Some(&tracker),
            &overrides,
        );
        assert_eq!(report.kind, WeeklyEstimateKind::ActualExhausted);
        assert!(report.exhausted);
        assert!(report.full_cycle_observed);
        assert!((report.weekly_usd.unwrap() - 36.0).abs() < 1e-6);
        assert_eq!(report.remaining_usd, Some(0.0));
        assert_eq!(report.weekly_tokens.as_ref(), Some(&carbon));
        assert_eq!(report.remaining_tokens, Some(TokenCounters::default()));
        assert_eq!(
            format_accounts_weekly_usd_summary(&report).as_deref(),
            Some("actual $36.00")
        );
        assert_eq!(report.models[0].sole_model_remaining_tokens, None);
    }

    #[test]
    fn mid_week_baseline_extrapolates_accurately_and_marks_partial() {
        let overrides = BTreeMap::new();
        let base = counters(5, 1_000_000, 0, 0, 0);
        let synced = counters(15, 3_000_000, 0, 0, 0); // delta = 2M neon input = $6.00
        let mut base_map = BTreeMap::new();
        base_map.insert("gemini-4-neon-high".to_owned(), base);
        let mut synced_map = BTreeMap::new();
        synced_map.insert("gemini-4-neon-high".to_owned(), synced);

        let tracker = WeeklyCycleUsage {
            reset_at_unix: Some(2_000_000),
            baseline_fraction: Some(0.60),
            baseline_by_model: base_map,
            synced_fraction: Some(0.40),
            synced_at_unix: Some(1_000_000),
            synced_by_model: synced_map.clone(),
            by_model: synced_map,
        };

        let report = evaluate_weekly_bucket(
            &weekly_bucket("gemini-weekly", 0.40),
            Some(&tracker),
            &overrides,
        );
        assert_eq!(report.kind, WeeklyEstimateKind::Extrapolated);
        assert!(!report.full_cycle_observed);
        // Delta $6.00 over 20% drop (0.60 -> 0.40) => $30.00/wk, remaining 40% => $12.00.
        assert!((report.weekly_usd.unwrap() - 30.0).abs() < 1e-6);
        assert!((report.remaining_usd.unwrap() - 12.0).abs() < 1e-6);
    }
}
