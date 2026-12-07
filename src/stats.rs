use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::fs;
use tokio::io::AsyncWriteExt;

use crate::detector::parse_duration_token;
use crate::error::ProxyError;
use crate::store::UsageDelta;

/// Resolves the JSONL stats log path beside `state_path`.
///
/// The standard `accounts.json` state file pairs with `stats.jsonl` in the same
/// directory; custom or test state files (e.g. `agy_proxy_test_<uuid>.json`) get
/// an isolated `<stem>.stats.jsonl` sibling so parallel runs never share a log.
pub fn resolve_stats_path(state_path: &Path) -> PathBuf {
    if state_path.file_name() == Some(OsStr::new("accounts.json")) {
        return state_path.with_file_name("stats.jsonl");
    }
    let stem = state_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "accounts".to_owned());
    state_path.with_file_name(format!("{stem}.stats.jsonl"))
}

/// Measured timing breakdown for one completed upstream generation attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestTiming {
    pub streaming: bool,
    pub ttft_ms: Option<u64>,
    pub decode_ms: Option<u64>,
    pub total_ms: u64,
}

impl RequestTiming {
    /// Builds timing for a single-shot non-streaming generation response.
    pub fn non_streaming(started_at: Instant, completed_at: Instant) -> Self {
        Self {
            streaming: false,
            ttft_ms: None,
            decode_ms: None,
            total_ms: duration_ms(completed_at.saturating_duration_since(started_at)),
        }
    }

    /// Builds timing for an SSE streaming generation response.
    ///
    /// `decode_ms` is recorded only when a positive interval elapsed between the
    /// first generated output/thought chunk and stream completion, avoiding
    /// zero-duration single-chunk division artifacts.
    pub fn streaming(
        started_at: Instant,
        first_token_at: Option<Instant>,
        completed_at: Instant,
    ) -> Self {
        let total_ms = duration_ms(completed_at.saturating_duration_since(started_at));
        let ttft_ms = first_token_at.map(|t| duration_ms(t.saturating_duration_since(started_at)));
        let decode_ms = first_token_at
            .map(|t| duration_ms(completed_at.saturating_duration_since(t)))
            .filter(|&ms| ms > 0);
        Self {
            streaming: true,
            ttft_ms,
            decode_ms,
            total_ms,
        }
    }
}

fn duration_ms(dur: std::time::Duration) -> u64 {
    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX)
}

/// One persisted generation request sample in `stats.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequestStatRecord {
    pub ts_unix: u64,
    pub model: String,
    pub account: String,
    pub streaming: bool,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub thoughts_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_ms: Option<u64>,
    pub total_ms: u64,
}

impl RequestStatRecord {
    /// Constructs a record from observed upstream `usageMetadata` and request timing.
    pub fn from_usage(
        ts_unix: u64,
        model: String,
        account: String,
        delta: &UsageDelta,
        timing: RequestTiming,
    ) -> Self {
        Self {
            ts_unix,
            model,
            account,
            streaming: timing.streaming,
            input_tokens: delta.prompt_tokens.saturating_sub(delta.cached_tokens),
            cached_tokens: delta.cached_tokens,
            output_tokens: delta.output_tokens,
            thoughts_tokens: delta.thoughts_tokens,
            ttft_ms: timing.ttft_ms,
            decode_ms: timing.decode_ms,
            total_ms: timing.total_ms,
        }
    }

    /// Total model-generated tokens (`output_tokens + thoughts_tokens`).
    pub fn generated_tokens(&self) -> u64 {
        self.output_tokens.saturating_add(self.thoughts_tokens)
    }

    /// Decode-phase throughput in tokens/sec, excluding TTFT prefill wait.
    pub fn decode_tps(&self) -> Option<f64> {
        let gen_tokens = self.generated_tokens();
        let decode_ms = self.decode_ms?;
        if gen_tokens == 0 || decode_ms == 0 {
            return None;
        }
        Some(gen_tokens as f64 / (decode_ms as f64 / 1_000.0))
    }

    /// End-to-end throughput in tokens/sec across total upstream duration.
    pub fn e2e_tps(&self) -> Option<f64> {
        let gen_tokens = self.generated_tokens();
        if gen_tokens == 0 || self.total_ms == 0 {
            return None;
        }
        Some(gen_tokens as f64 / (self.total_ms as f64 / 1_000.0))
    }
}

/// Summary distribution for a speed (TPS) or latency (ms) metric.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricSummary {
    pub samples: u64,
    pub avg: f64,
    pub p50: f64,
    pub p95: f64,
}

/// Aggregated TPS and TTFT statistics for one model (or `(model, account)` pair).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StatsRow {
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub account: Option<String>,
    pub requests: u64,
    pub streaming_requests: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub thoughts_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_tps: Option<MetricSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e2e_tps: Option<MetricSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttft_ms: Option<MetricSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_seen_unix: Option<u64>,
}

impl StatsRow {
    /// Total generated tokens (`output_tokens + thoughts_tokens`) in this row.
    pub fn generated_tokens(&self) -> u64 {
        self.output_tokens.saturating_add(self.thoughts_tokens)
    }
}

/// Query parameters for aggregating `stats.jsonl` records.
#[derive(Debug, Clone, Default)]
pub struct StatsQuery {
    pub since: Option<String>,
    pub model: Option<String>,
    pub account: Option<String>,
    pub by_account: bool,
}

/// Aggregated report returned by `/_proxy/stats` and `agy-proxy stats`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StatsReport {
    pub since: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_unix: Option<u64>,
    pub generated_at_unix: u64,
    pub total_requests: u64,
    pub total_generated_tokens: u64,
    pub by_account: bool,
    pub rows: Vec<StatsRow>,
}

/// Parses a `--since` window specification (`"all"` or a duration token such as `1h`, `24h`, `7d`).
pub fn parse_since_window(raw: &str, now_unix: u64) -> Result<(String, Option<u64>), ProxyError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(("all".to_owned(), None));
    }
    let dur = parse_duration_token(trimmed).ok_or_else(|| {
        ProxyError::InvalidHttp(format!(
            "invalid `--since` window `{trimmed}` (expected `all` or a duration like `1h`, `24h`, `7d`, `30d`)"
        ))
    })?;
    Ok((
        trimmed.to_owned(),
        Some(now_unix.saturating_sub(dur.as_secs())),
    ))
}

/// Computes an interpolated percentile (`p` in `0.0..=1.0`) over a non-empty sorted slice.
fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    if sorted.len() == 1 {
        return Some(sorted[0]);
    }
    let rank = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    Some(sorted[lo] + (sorted[hi] - sorted[lo]) * frac)
}

#[derive(Default)]
struct GroupAccumulator {
    requests: u64,
    streaming_requests: u64,
    input_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    thoughts_tokens: u64,
    last_seen_unix: Option<u64>,
    decode_tps_samples: Vec<f64>,
    decode_tokens_sum: u64,
    decode_ms_sum: u64,
    e2e_tps_samples: Vec<f64>,
    e2e_tokens_sum: u64,
    e2e_ms_sum: u64,
    ttft_samples: Vec<f64>,
    ttft_ms_sum: u64,
}

impl GroupAccumulator {
    fn push(&mut self, r: &RequestStatRecord) {
        self.requests = self.requests.saturating_add(1);
        if r.streaming {
            self.streaming_requests = self.streaming_requests.saturating_add(1);
        }
        self.input_tokens = self.input_tokens.saturating_add(r.input_tokens);
        self.cached_tokens = self.cached_tokens.saturating_add(r.cached_tokens);
        self.output_tokens = self.output_tokens.saturating_add(r.output_tokens);
        self.thoughts_tokens = self.thoughts_tokens.saturating_add(r.thoughts_tokens);
        self.last_seen_unix = Some(
            self.last_seen_unix
                .map_or(r.ts_unix, |prev| prev.max(r.ts_unix)),
        );

        let gen_tokens = r.generated_tokens();
        if let Some(tps) = r.decode_tps()
            && let Some(decode_ms) = r.decode_ms
        {
            self.decode_tps_samples.push(tps);
            self.decode_tokens_sum = self.decode_tokens_sum.saturating_add(gen_tokens);
            self.decode_ms_sum = self.decode_ms_sum.saturating_add(decode_ms);
        }
        if let Some(tps) = r.e2e_tps() {
            self.e2e_tps_samples.push(tps);
            self.e2e_tokens_sum = self.e2e_tokens_sum.saturating_add(gen_tokens);
            self.e2e_ms_sum = self.e2e_ms_sum.saturating_add(r.total_ms);
        }
        if let Some(ttft_ms) = r.ttft_ms {
            self.ttft_samples.push(ttft_ms as f64);
            self.ttft_ms_sum = self.ttft_ms_sum.saturating_add(ttft_ms);
        }
    }

    fn finish(mut self, model: String, account: Option<String>) -> StatsRow {
        let decode_tps = build_tps_summary(
            &mut self.decode_tps_samples,
            self.decode_tokens_sum,
            self.decode_ms_sum,
        );
        let e2e_tps = build_tps_summary(
            &mut self.e2e_tps_samples,
            self.e2e_tokens_sum,
            self.e2e_ms_sum,
        );
        let ttft_ms = build_latency_summary(&mut self.ttft_samples, self.ttft_ms_sum);

        StatsRow {
            model,
            account,
            requests: self.requests,
            streaming_requests: self.streaming_requests,
            input_tokens: self.input_tokens,
            cached_tokens: self.cached_tokens,
            output_tokens: self.output_tokens,
            thoughts_tokens: self.thoughts_tokens,
            decode_tps,
            e2e_tps,
            ttft_ms,
            last_seen_unix: self.last_seen_unix,
        }
    }
}

fn build_tps_summary(
    samples: &mut [f64],
    total_tokens: u64,
    total_ms: u64,
) -> Option<MetricSummary> {
    if samples.is_empty() || total_ms == 0 {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    let avg = total_tokens as f64 / (total_ms as f64 / 1_000.0);
    Some(MetricSummary {
        samples: samples.len() as u64,
        avg,
        p50: percentile(samples, 0.50)?,
        p95: percentile(samples, 0.95)?,
    })
}

fn build_latency_summary(samples: &mut [f64], total_ms: u64) -> Option<MetricSummary> {
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f64::total_cmp);
    let avg = total_ms as f64 / samples.len() as f64;
    Some(MetricSummary {
        samples: samples.len() as u64,
        avg,
        p50: percentile(samples, 0.50)?,
        p95: percentile(samples, 0.95)?,
    })
}

/// Filters and aggregates `records` according to `query` at `now_unix`.
pub fn aggregate_stats(
    records: &[RequestStatRecord],
    query: &StatsQuery,
    now_unix: u64,
) -> Result<StatsReport, ProxyError> {
    let (since, since_unix) =
        parse_since_window(query.since.as_deref().unwrap_or("all"), now_unix)?;
    let model_filter = query
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let account_filter = query
        .account
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);

    let mut groups: BTreeMap<(String, Option<String>), GroupAccumulator> = BTreeMap::new();
    let mut total_requests = 0u64;
    let mut total_generated_tokens = 0u64;

    for r in records {
        if let Some(cutoff) = since_unix
            && r.ts_unix < cutoff
        {
            continue;
        }
        if let Some(ref mf) = model_filter
            && !r.model.to_ascii_lowercase().contains(mf)
        {
            continue;
        }
        if let Some(ref af) = account_filter
            && !r.account.eq_ignore_ascii_case(af)
        {
            continue;
        }
        total_requests = total_requests.saturating_add(1);
        total_generated_tokens = total_generated_tokens.saturating_add(r.generated_tokens());

        let key = (r.model.clone(), query.by_account.then(|| r.account.clone()));
        groups.entry(key).or_default().push(r);
    }

    let mut rows: Vec<StatsRow> = groups
        .into_iter()
        .map(|((model, account), acc)| acc.finish(model, account))
        .collect();
    rows.sort_by(|a, b| {
        b.requests
            .cmp(&a.requests)
            .then_with(|| a.model.cmp(&b.model))
            .then_with(|| a.account.cmp(&b.account))
    });

    Ok(StatsReport {
        since,
        since_unix,
        generated_at_unix: now_unix,
        total_requests,
        total_generated_tokens,
        by_account: query.by_account,
        rows,
    })
}

/// Append-only JSONL store for per-request model TPS and latency records.
#[derive(Debug, Clone)]
pub struct StatsStore {
    path: PathBuf,
    write_lock: Arc<tokio::sync::Mutex<()>>,
}

impl StatsStore {
    /// Creates a store backed by `path`.
    pub fn new(path: PathBuf) -> Self {
        Self {
            path,
            write_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    /// Creates a store whose JSONL path sits beside `state_path`.
    pub fn for_state_path(state_path: &Path) -> Self {
        Self::new(resolve_stats_path(state_path))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends one serialized JSON line to the stats log with restrictive Unix permissions (`0600`).
    pub async fn append(&self, record: &RequestStatRecord) -> Result<(), ProxyError> {
        let mut line = serde_json::to_vec(record)?;
        line.push(b'\n');

        let _guard = self.write_lock.lock().await;
        if let Some(parent) = self.path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).await?;
        }
        let mut opts = fs::OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        opts.mode(0o600);
        let mut file = opts.open(&self.path).await?;
        file.write_all(&line).await?;
        file.flush().await?;
        Ok(())
    }

    /// Appends `record`, logging a warning on I/O failure rather than interrupting proxied traffic.
    pub async fn append_logged(&self, record: &RequestStatRecord) {
        if let Err(err) = self.append(record).await {
            tracing::warn!(path = %self.path.display(), %err, "failed appending request TPS stat");
        }
    }

    /// Loads all valid records from the JSONL log, returning an empty list if the file does not exist.
    pub async fn load_records(&self) -> Result<Vec<RequestStatRecord>, ProxyError> {
        let raw = match fs::read(&self.path).await {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => return Err(ProxyError::Io(err)),
        };
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || parse_jsonl_records(&raw, &path))
            .await
            .map_err(|err| ProxyError::Io(std::io::Error::other(err.to_string())))
    }

    /// Loads and aggregates records matching `query` at `now_unix`.
    pub async fn query(
        &self,
        query: &StatsQuery,
        now_unix: u64,
    ) -> Result<StatsReport, ProxyError> {
        let records = self.load_records().await?;
        aggregate_stats(&records, query, now_unix)
    }
}

fn parse_jsonl_records(raw: &[u8], path: &Path) -> Vec<RequestStatRecord> {
    let text = String::from_utf8_lossy(raw);
    let mut records = Vec::new();
    let mut skipped = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<RequestStatRecord>(trimmed) {
            Ok(rec) => records.push(rec),
            Err(_) => skipped += 1,
        }
    }
    if skipped > 0 {
        tracing::warn!(
            path = %path.display(),
            skipped,
            "skipped malformed line(s) while reading stats JSONL"
        );
    }
    records
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(
        ts_unix: u64,
        model: &str,
        account: &str,
        output_tokens: u64,
        thoughts_tokens: u64,
        timing: RequestTiming,
    ) -> RequestStatRecord {
        RequestStatRecord {
            ts_unix,
            model: model.to_owned(),
            account: account.to_owned(),
            streaming: timing.streaming,
            input_tokens: 1_000,
            cached_tokens: 5_000,
            output_tokens,
            thoughts_tokens,
            ttft_ms: timing.ttft_ms,
            decode_ms: timing.decode_ms,
            total_ms: timing.total_ms,
        }
    }

    #[test]
    fn resolve_stats_path_uses_stats_jsonl_for_default_and_isolated_sibling_for_custom() {
        assert_eq!(
            resolve_stats_path(Path::new("/Users/me/.config/agy-proxy/accounts.json")),
            PathBuf::from("/Users/me/.config/agy-proxy/stats.jsonl")
        );
        assert_eq!(
            resolve_stats_path(Path::new("/tmp/agy_proxy_test_1234.json")),
            PathBuf::from("/tmp/agy_proxy_test_1234.stats.jsonl")
        );
    }

    #[test]
    fn parse_since_window_handles_all_durations_and_errors() {
        let now = 1_700_000_000u64;
        assert_eq!(
            parse_since_window("all", now).unwrap(),
            ("all".to_owned(), None)
        );
        assert_eq!(
            parse_since_window("ALL", now).unwrap(),
            ("all".to_owned(), None)
        );
        assert_eq!(
            parse_since_window("24h", now).unwrap(),
            ("24h".to_owned(), Some(now - 86_400))
        );
        assert_eq!(
            parse_since_window("7d", now).unwrap(),
            ("7d".to_owned(), Some(now - 7 * 86_400))
        );
        assert!(parse_since_window("bogus", now).is_err());
    }

    #[test]
    fn aggregate_stats_computes_weighted_avg_percentiles_and_filters() {
        let now = 1_700_100_000u64;
        let records = vec![
            // Older than 24h: excluded when `--since 24h` is used.
            sample(
                now - 100_000,
                "gemini-4-neon-high",
                "a@example.com",
                100,
                100,
                RequestTiming {
                    streaming: true,
                    ttft_ms: Some(500),
                    decode_ms: Some(2_000),
                    total_ms: 2_500,
                },
            ),
            // Decode TPS = (100 + 300) / 4.0s = 100.0; E2E = 400 / 5.0s = 80.0; TTFT = 1000ms.
            sample(
                now - 3_600,
                "gemini-4-neon-high",
                "a@example.com",
                100,
                300,
                RequestTiming {
                    streaming: true,
                    ttft_ms: Some(1_000),
                    decode_ms: Some(4_000),
                    total_ms: 5_000,
                },
            ),
            // Decode TPS = (100 + 100) / 1.0s = 200.0; E2E = 200 / 2.0s = 100.0; TTFT = 1000ms.
            sample(
                now - 1_800,
                "gemini-4-neon-high",
                "b@example.com",
                100,
                100,
                RequestTiming {
                    streaming: true,
                    ttft_ms: Some(1_000),
                    decode_ms: Some(1_000),
                    total_ms: 2_000,
                },
            ),
            // Non-streaming request: contributes to e2e_tps only, not decode_tps or ttft.
            sample(
                now - 600,
                "gemini-4-neon-high",
                "b@example.com",
                100,
                0,
                RequestTiming {
                    streaming: false,
                    ttft_ms: None,
                    decode_ms: None,
                    total_ms: 2_000,
                },
            ),
            // Another model.
            sample(
                now - 300,
                "claude-sonnet-5-5-high",
                "a@example.com",
                500,
                0,
                RequestTiming {
                    streaming: true,
                    ttft_ms: Some(800),
                    decode_ms: Some(10_000),
                    total_ms: 10_800,
                },
            ),
        ];

        let report = aggregate_stats(
            &records,
            &StatsQuery {
                since: Some("24h".to_owned()),
                model: None,
                account: None,
                by_account: false,
            },
            now,
        )
        .unwrap();

        assert_eq!(report.total_requests, 4);
        assert_eq!(report.total_generated_tokens, 1_200);
        assert_eq!(report.rows.len(), 2);

        // Most-used model sorted first.
        let neon = &report.rows[0];
        assert_eq!(neon.model, "gemini-4-neon-high");
        assert_eq!(neon.account, None);
        assert_eq!(neon.requests, 3);
        assert_eq!(neon.streaming_requests, 2);

        // Token-weighted decode avg = (400 + 200) / (4s + 1s) = 120.0 TPS.
        // Per-request decode TPS samples = [100.0, 200.0] -> p50 = 150.0, p95 = 195.0.
        let decode = neon.decode_tps.as_ref().unwrap();
        assert_eq!(decode.samples, 2);
        assert!((decode.avg - 120.0).abs() < 1e-6);
        assert!((decode.p50 - 150.0).abs() < 1e-6);
        assert!((decode.p95 - 195.0).abs() < 1e-6);

        // Token-weighted e2e avg = (400 + 200 + 100) / (5s + 2s + 2s) = 700 / 9.
        let e2e = neon.e2e_tps.as_ref().unwrap();
        assert_eq!(e2e.samples, 3);
        assert!((e2e.avg - (700.0 / 9.0)).abs() < 1e-6);

        let ttft = neon.ttft_ms.as_ref().unwrap();
        assert_eq!(ttft.samples, 2);
        assert!((ttft.avg - 1_000.0).abs() < 1e-6);

        // Breakdown by account and model substring filter.
        let by_acct = aggregate_stats(
            &records,
            &StatsQuery {
                since: Some("24h".to_owned()),
                model: Some("NEON".to_owned()),
                account: None,
                by_account: true,
            },
            now,
        )
        .unwrap();
        assert_eq!(by_acct.rows.len(), 2);
        assert_eq!(by_acct.rows[0].account.as_deref(), Some("b@example.com"));
        assert_eq!(by_acct.rows[0].requests, 2);
        assert_eq!(by_acct.rows[1].account.as_deref(), Some("a@example.com"));
        assert_eq!(by_acct.rows[1].requests, 1);
    }

    #[tokio::test]
    async fn stats_store_appends_reads_and_skips_corrupted_lines() {
        let dir = std::env::temp_dir().join(format!("agy_stats_test_{}", uuid::Uuid::new_v4()));
        let store = StatsStore::new(dir.join("stats.jsonl"));

        // Non-existent file yields empty list cleanly.
        assert!(store.load_records().await.unwrap().is_empty());

        let r1 = sample(
            1_700_000_010,
            "gemini-4-neon-high",
            "a@example.com",
            200,
            50,
            RequestTiming {
                streaming: true,
                ttft_ms: Some(400),
                decode_ms: Some(2_000),
                total_ms: 2_400,
            },
        );
        let r2 = sample(
            1_700_000_020,
            "claude-sonnet-5-5-high",
            "b@example.com",
            300,
            0,
            RequestTiming {
                streaming: true,
                ttft_ms: Some(600),
                decode_ms: Some(3_000),
                total_ms: 3_600,
            },
        );
        store.append(&r1).await.unwrap();
        store.append(&r2).await.unwrap();

        // Inject a truncated line to verify resilient parsing.
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(store.path())
            .await
            .unwrap();
        f.write_all(b"{\"ts_unix\": 123, \"model\": \"broken\"\n")
            .await
            .unwrap();
        f.flush().await.unwrap();

        let loaded = store.load_records().await.unwrap();
        assert_eq!(loaded, vec![r1, r2]);

        let _ = fs::remove_dir_all(&dir).await;
    }
}
