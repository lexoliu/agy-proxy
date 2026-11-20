use std::collections::HashMap;
use std::time::Duration;

use http::{HeaderMap, StatusCode};
use serde_json::Value;

use crate::store::{QuotaBucket, UsageDelta, model_quota_group, now_unix};

/// Conservative baseline tokens for Antigravity system prompt and built-in tools.
const SYSTEM_BASELINE_TOKENS: u64 = 15_000;
/// Minimum conversation turns required before guarding against silent history drops.
const MIN_GUARD_TURNS: usize = 4;
/// Minimum conversation turns required before enforcing cross-turn regression guard.
const MIN_REGRESSION_TURNS: usize = 2;
/// Minimum previous prompt token watermark required before enforcing regression guard.
const MIN_REGRESSION_BASELINE_TOKENS: u64 = 20_000;
/// Minimum ratio of observed prompt tokens to previous high-watermark tokens on monotonic growth.
const MIN_REGRESSION_RATIO: f64 = 0.72;
/// Minimum absolute drop in prompt tokens before flagging a cross-turn regression.
const MIN_REGRESSION_DROP_TOKENS: u64 = 10_000;
/// Maximum number of tracked conversation high-watermarks held in memory.
const MAX_WATERMARK_ENTRIES: usize = 512;
/// Minimum ratio of observed prompt tokens to expected minimum prompt tokens.
const MIN_PROMPT_RATIO: f64 = 0.55;
/// Approximate token weight per inline image/binary attachment.
const TOKENS_PER_INLINE_MEDIA: u64 = 258;
/// Conservative bytes-per-token divisor for mixed code/English/CJK JSON text.
const CONSERVATIVE_BYTES_PER_TOKEN: usize = 6;

/// Summary of an outgoing request used for model routing and context-loss detection.
#[derive(Debug, Clone)]
pub struct RequestInspection {
    pub model: Option<String>,
    pub is_generation: bool,
    pub is_streaming_generation: bool,
    pub is_load_code_assist: bool,
    pub is_quota_summary: bool,
    pub is_available_models: bool,
    pub is_usage_or_model_query: bool,
    pub context_profile: Option<ContextProfile>,
}

/// Scope of a quota exhaustion cooldown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotaScope {
    Model,
    Group(&'static str),
    Global,
}

/// Expected prompt scale computed read-only from outgoing `request.contents`.
#[derive(Debug, Clone)]
pub struct ContextProfile {
    pub contents_turns: usize,
    pub history_text_bytes: usize,
    pub inline_media_count: usize,
    pub expected_min_prompt_tokens: u64,
    pub guard_active: bool,
    pub session_key: Option<u64>,
    pub regression_baseline_tokens: Option<u64>,
}

/// Decision reached after inspecting an SSE chunk or JSON response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamVerdict {
    /// Not enough signal yet; continue buffering SSE chunks before flushing to client.
    NeedMore,
    /// Upstream honored the full context; flush buffer and stream remaining chunks live.
    Healthy,
    /// Upstream silently dropped history or returned a fresh-session hallucination.
    ContextLoss {
        observed_prompt_tokens: u64,
        expected_min_prompt_tokens: u64,
        detail: String,
    },
    /// Upstream emitted an in-band quota/rate-limit JSON error frame.
    InBandQuotaError { cooldown: Duration, reason: String },
}

/// Extracts model name, endpoint kind, and context expectation from a request.
pub fn inspect_request(
    path_and_query: &str,
    raw_body: &[u8],
    min_history_bytes: usize,
) -> RequestInspection {
    let is_load_code_assist = path_and_query.contains("loadCodeAssist");
    let is_quota_summary = path_and_query.contains("retrieveUserQuotaSummary");
    let is_quota_query = is_quota_summary || path_and_query.contains("retrieveUserQuota");
    let is_available_models = path_and_query.contains("fetchAvailableModels");
    let is_usage_or_model_query = is_quota_query || is_available_models;
    let is_streaming_generation = path_and_query.contains("streamGenerateContent")
        || path_and_query.contains("streamGenerateChat");
    let is_generation = is_streaming_generation
        || path_and_query.contains("generateContent")
        || path_and_query.contains("generateChat");

    let model_from_path = extract_model_from_path(path_and_query);
    if !raw_body.trim_ascii_start().starts_with(b"{") {
        return RequestInspection {
            model: model_from_path,
            is_generation,
            is_streaming_generation,
            is_load_code_assist,
            is_quota_summary,
            is_available_models,
            is_usage_or_model_query,
            context_profile: None,
        };
    }

    let Ok(val) = serde_json::from_slice::<Value>(raw_body) else {
        return RequestInspection {
            model: model_from_path,
            is_generation,
            is_streaming_generation,
            is_load_code_assist,
            is_quota_summary,
            is_available_models,
            is_usage_or_model_query,
            context_profile: None,
        };
    };

    let model = val
        .get("model")
        .or_else(|| val.get("request").and_then(|r| r.get("model")))
        .and_then(|v| v.as_str())
        .map(str::to_owned)
        .or(model_from_path);

    let context_profile = if is_generation {
        build_context_profile(&val, min_history_bytes, model.as_deref())
    } else {
        None
    };

    RequestInspection {
        model,
        is_generation,
        is_streaming_generation,
        is_load_code_assist,
        is_quota_summary,
        is_available_models,
        is_usage_or_model_query,
        context_profile,
    }
}

/// Extracts the advertised model id set from a `fetchAvailableModels` response body.
/// Accepts both the observed `{"models": {"<id>": {...}}}` map and array forms under
/// `models`/`availableModels` with `modelId`/`model`/`id`/`name` entry fields.
pub fn extract_available_models(body: &[u8]) -> Option<std::collections::BTreeSet<String>> {
    let val: Value = serde_json::from_slice(body).ok()?;
    let mut out = std::collections::BTreeSet::new();
    for key in ["models", "availableModels"] {
        let Some(section) = val.get(key) else {
            continue;
        };
        match section {
            Value::Object(map) => {
                for id in map.keys() {
                    out.insert(normalize_model_id(id).to_owned());
                }
            }
            Value::Array(items) => {
                for item in items {
                    let id = ["modelId", "model", "id", "name"]
                        .iter()
                        .find_map(|k| item.get(k).and_then(|v| v.as_str()));
                    if let Some(id) = id {
                        out.insert(normalize_model_id(id).to_owned());
                    }
                }
            }
            _ => {}
        }
    }
    (!out.is_empty()).then_some(out)
}

fn normalize_model_id(id: &str) -> &str {
    id.strip_prefix("models/").unwrap_or(id)
}

fn extract_model_from_path(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let idx = path.find("/models/")?;
    let rest = &path[idx + "/models/".len()..];
    let model = rest.split(':').next()?.trim();
    if model.is_empty() {
        None
    } else {
        Some(model.to_owned())
    }
}

fn tokenizer_family(model: Option<&str>) -> &'static str {
    let Some(m) = model else {
        return "gemini";
    };
    let lower = m.to_ascii_lowercase();
    if lower.contains("flash") {
        "flash"
    } else if model_quota_group(m) == "3p" {
        "3p"
    } else {
        "gemini"
    }
}

fn fnv1a64_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

fn compute_session_key(model: Option<&str>, contents: &[Value]) -> Option<u64> {
    let first = contents.first()?;
    let encoded = serde_json::to_vec(first).ok()?;
    let mut h = 0xcbf29ce484222325u64;
    h = fnv1a64_update(h, tokenizer_family(model).as_bytes());
    h = fnv1a64_update(h, &[0xff]);
    h = fnv1a64_update(h, &encoded);
    Some(h)
}

fn build_context_profile(
    root: &Value,
    min_history_bytes: usize,
    model: Option<&str>,
) -> Option<ContextProfile> {
    let contents = root
        .get("request")
        .and_then(|r| r.get("contents"))
        .or_else(|| root.get("contents"))?
        .as_array()?;

    let mut text_bytes = 0usize;
    let mut media_count = 0usize;
    for item in contents {
        measure_content_node(item, &mut text_bytes, &mut media_count);
    }

    let estimated_history_tokens = (text_bytes / CONSERVATIVE_BYTES_PER_TOKEN) as u64
        + (media_count as u64).saturating_mul(TOKENS_PER_INLINE_MEDIA);
    let expected_floor =
        ((SYSTEM_BASELINE_TOKENS + estimated_history_tokens) as f64 * MIN_PROMPT_RATIO) as u64;
    let guard_active = contents.len() >= MIN_GUARD_TURNS && text_bytes >= min_history_bytes;

    Some(ContextProfile {
        contents_turns: contents.len(),
        history_text_bytes: text_bytes,
        inline_media_count: media_count,
        expected_min_prompt_tokens: expected_floor,
        guard_active,
        session_key: compute_session_key(model, contents),
        regression_baseline_tokens: None,
    })
}

#[derive(Debug, Clone, Copy)]
struct WatermarkEntry {
    contents_turns: usize,
    history_text_bytes: usize,
    max_prompt_tokens: u64,
    last_seen_unix: u64,
}

/// Bounded in-memory tracker of per-conversation upstream prompt token high-watermarks.
#[derive(Debug, Default)]
pub struct ContextWatermarkCache {
    entries: HashMap<u64, WatermarkEntry>,
}

impl ContextWatermarkCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Elevates `profile.expected_min_prompt_tokens` when history grew monotonically
    /// relative to the previous healthy turn for the same conversation prefix.
    pub fn apply_to_profile(&self, profile: &mut ContextProfile) {
        let Some(key) = profile.session_key else {
            return;
        };
        let Some(prev) = self.entries.get(&key) else {
            return;
        };
        if profile.contents_turns < MIN_REGRESSION_TURNS
            || profile.contents_turns < prev.contents_turns
            || profile.history_text_bytes < prev.history_text_bytes
            || prev.max_prompt_tokens < MIN_REGRESSION_BASELINE_TOKENS
        {
            return;
        }
        let ratio_floor = ((prev.max_prompt_tokens as f64) * MIN_REGRESSION_RATIO) as u64;
        let abs_floor = prev
            .max_prompt_tokens
            .saturating_sub(MIN_REGRESSION_DROP_TOKENS);
        let regression_floor = ratio_floor.min(abs_floor);
        if regression_floor > profile.expected_min_prompt_tokens {
            profile.expected_min_prompt_tokens = regression_floor;
            profile.regression_baseline_tokens = Some(prev.max_prompt_tokens);
            profile.guard_active = true;
        }
    }

    /// Updates the high-watermark after a healthy response confirms `observed_prompt_tokens`.
    pub fn record(&mut self, profile: &ContextProfile, observed_prompt_tokens: u64, now: u64) {
        if observed_prompt_tokens == 0 {
            return;
        }
        let Some(key) = profile.session_key else {
            return;
        };
        if let Some(entry) = self.entries.get_mut(&key) {
            // A large byte shrinkage (e.g. client compaction or rewind) resets the baseline cleanly.
            if profile.history_text_bytes < (entry.history_text_bytes * 6) / 10 {
                *entry = WatermarkEntry {
                    contents_turns: profile.contents_turns,
                    history_text_bytes: profile.history_text_bytes,
                    max_prompt_tokens: observed_prompt_tokens,
                    last_seen_unix: now,
                };
            } else {
                entry.contents_turns = entry.contents_turns.max(profile.contents_turns);
                entry.history_text_bytes = entry.history_text_bytes.max(profile.history_text_bytes);
                entry.max_prompt_tokens = entry.max_prompt_tokens.max(observed_prompt_tokens);
                entry.last_seen_unix = now;
            }
            return;
        }
        if self.entries.len() >= MAX_WATERMARK_ENTRIES
            && let Some((&oldest_key, _)) =
                self.entries.iter().min_by_key(|(_, e)| e.last_seen_unix)
        {
            self.entries.remove(&oldest_key);
        }
        self.entries.insert(
            key,
            WatermarkEntry {
                contents_turns: profile.contents_turns,
                history_text_bytes: profile.history_text_bytes,
                max_prompt_tokens: observed_prompt_tokens,
                last_seen_unix: now,
            },
        );
    }
}

fn measure_content_node(val: &Value, text_bytes: &mut usize, media_count: &mut usize) {
    match val {
        Value::String(s) => *text_bytes += s.len(),
        Value::Array(arr) => {
            for item in arr {
                measure_content_node(item, text_bytes, media_count);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if k == "inlineData" || k == "inline_data" {
                    *media_count += 1;
                    continue;
                }
                if k == "thoughtSignature" || k == "thought_signature" {
                    continue;
                }
                measure_content_node(v, text_bytes, media_count);
            }
        }
        Value::Number(n) => *text_bytes += n.to_string().len(),
        Value::Bool(_) | Value::Null => {}
    }
}

/// Inspects a parsed JSON chunk (`streamGenerateContent` SSE `data:` or `generateContent` body).
pub fn evaluate_chunk_json(
    chunk: &Value,
    profile: Option<&ContextProfile>,
    default_quota_cooldown: Duration,
) -> StreamVerdict {
    if let Some(err) = chunk.get("error")
        && is_quota_or_capacity_error(StatusCode::OK, err)
    {
        let cooldown =
            extract_retry_delay_from_json(err, now_unix()).unwrap_or(default_quota_cooldown);
        let msg = err
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("RESOURCE_EXHAUSTED")
            .to_owned();
        return StreamVerdict::InBandQuotaError {
            cooldown,
            reason: msg,
        };
    }

    let Some(prof) = profile else {
        return StreamVerdict::Healthy;
    };
    if !prof.guard_active {
        return StreamVerdict::Healthy;
    }

    let response = chunk.get("response").unwrap_or(chunk);
    if let Some(prompt_tokens) = extract_prompt_tokens(response) {
        if prompt_tokens < prof.expected_min_prompt_tokens {
            let hwm_tag = prof
                .regression_baseline_tokens
                .map(|b| format!(", prev_hwm={b}"))
                .unwrap_or_default();
            return StreamVerdict::ContextLoss {
                observed_prompt_tokens: prompt_tokens,
                expected_min_prompt_tokens: prof.expected_min_prompt_tokens,
                detail: format!(
                    "promptTokenCount={} < expected_min={} (turns={}, history_bytes={}{})",
                    prompt_tokens,
                    prof.expected_min_prompt_tokens,
                    prof.contents_turns,
                    prof.history_text_bytes,
                    hwm_tag
                ),
            };
        }
        return StreamVerdict::Healthy;
    }

    if response_contains_context_loss_phrase(response) {
        return StreamVerdict::ContextLoss {
            observed_prompt_tokens: 0,
            expected_min_prompt_tokens: prof.expected_min_prompt_tokens,
            detail: "matched server-restart/fresh-session response pattern without usageMetadata"
                .to_owned(),
        };
    }

    StreamVerdict::NeedMore
}

/// Inspects a complete response at EOF when no decisive `usageMetadata` appeared mid-stream.
pub fn finalize_eof_verdict(
    profile: Option<&ContextProfile>,
    collected_text: &str,
) -> StreamVerdict {
    let Some(prof) = profile else {
        return StreamVerdict::Healthy;
    };
    if !prof.guard_active {
        return StreamVerdict::Healthy;
    }
    if contains_context_loss_phrase(collected_text) {
        return StreamVerdict::ContextLoss {
            observed_prompt_tokens: 0,
            expected_min_prompt_tokens: prof.expected_min_prompt_tokens,
            detail: "matched fresh-session phrase at EOF with missing usageMetadata".to_owned(),
        };
    }
    StreamVerdict::ContextLoss {
        observed_prompt_tokens: 0,
        expected_min_prompt_tokens: prof.expected_min_prompt_tokens,
        detail: format!(
            "stream finished without usageMetadata on guarded history (turns={}, history_bytes={})",
            prof.contents_turns, prof.history_text_bytes
        ),
    }
}

/// Extracts candidate text parts from a Gemini response JSON object for heuristic fallback.
pub fn extract_candidate_text(chunk: &Value) -> String {
    let response = chunk.get("response").unwrap_or(chunk);
    let mut out = String::new();
    let Some(candidates) = response.get("candidates").and_then(|v| v.as_array()) else {
        return out;
    };
    for cand in candidates {
        let Some(parts) = cand
            .get("content")
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
        else {
            continue;
        };
        for part in parts {
            if part.get("thought").and_then(|t| t.as_bool()) == Some(true) {
                continue;
            }
            if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                out.push_str(t);
            }
        }
    }
    out
}

fn response_contains_context_loss_phrase(response: &Value) -> bool {
    let text = extract_candidate_text(response);
    !text.is_empty() && contains_context_loss_phrase(&text)
}

fn contains_context_loss_phrase(text: &str) -> bool {
    let lower = text.to_lowercase();
    const PATTERNS: &[&str] = &[
        "这是我们当前对话的起始",
        "看起来我们之前没有在这里进行过工作记录",
        "我们现在才刚刚开始这次会话",
        "由于服务器重启导致对话历史丢失",
        "由于系统重启导致之前的对话上下文丢失",
        "由于刚才服务器发生了重启，之前的对话记录已被清空",
        "我们还没有开始任何任务",
        "这是我们对话的开始",
        "this is the start of our conversation",
        "we just started this session",
        "previous conversation history was lost",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

fn extract_prompt_tokens(response: &Value) -> Option<u64> {
    let um = response.get("usageMetadata")?;
    let prompt = um
        .get("promptTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if prompt > 0 {
        return Some(prompt);
    }
    let total = um
        .get("totalTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let cands = um
        .get("candidatesTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let thoughts = um
        .get("thoughtsTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let derived = total.saturating_sub(cands + thoughts);
    (derived > 0).then_some(derived)
}

/// Extracts the first `https://` URL token from CLI or upstream error text.
pub fn extract_first_https_url(text: &str) -> Option<String> {
    let start = text.find("https://")?;
    let tail = &text[start..];
    let end = tail
        .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '>' | ','))
        .unwrap_or(tail.len());
    let candidate = tail[..end].trim_end_matches('.');
    (!candidate.is_empty()).then(|| candidate.to_owned())
}

/// Returns Some(reason) when HTTP 403 indicates the account requires interactive browser verification.
pub fn is_account_verification_http_error(status: StatusCode, body: &[u8]) -> Option<String> {
    if status != StatusCode::FORBIDDEN {
        return None;
    }
    let val = serde_json::from_slice::<Value>(body).ok()?;
    let err = val.get("error").unwrap_or(&val);
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let mut validation_url: Option<String> = extract_first_https_url(msg);
    let mut is_validation = false;

    if let Some(details) = err.get("details").and_then(|d| d.as_array()) {
        for detail in details {
            let reason = detail
                .get("reason")
                .and_then(|r| r.as_str())
                .unwrap_or_default();
            if reason.eq_ignore_ascii_case("VALIDATION_REQUIRED") {
                is_validation = true;
            }
            if validation_url.is_none() {
                validation_url = detail
                    .get("metadata")
                    .and_then(|m| m.get("validation_url").or_else(|| m.get("validationUrl")))
                    .and_then(|u| u.as_str())
                    .map(str::to_owned)
                    .or_else(|| {
                        detail
                            .get("links")
                            .and_then(|l| l.as_array())
                            .and_then(|arr| arr.first())
                            .and_then(|x| x.get("url"))
                            .and_then(|u| u.as_str())
                            .map(str::to_owned)
                    });
            }
        }
    }

    let lower = msg.to_lowercase();
    if is_validation
        || lower.contains("verify your account")
        || lower.contains("eligibility check")
        || lower.contains("validation_required")
    {
        return Some(match validation_url {
            Some(url) => format!("verify in browser: {url}"),
            None if !msg.trim().is_empty() => msg.trim().to_owned(),
            None => "browser verification required".to_owned(),
        });
    }
    None
}

/// Returns Some(reason) when HTTP 403 indicates the account itself is disabled or suspended.
pub fn is_account_disabled_http_error(status: StatusCode, body: &[u8]) -> Option<String> {
    if status != StatusCode::FORBIDDEN {
        return None;
    }
    let val = serde_json::from_slice::<Value>(body).ok()?;
    let err = val.get("error").unwrap_or(&val);
    let grpc_status = err
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    let lower = msg.to_lowercase();
    if grpc_status == "PERMISSION_DENIED"
        && (lower.contains("disabled in this account")
            || lower.contains("terms of service")
            || lower.contains("account has been disabled")
            || lower.contains("suspended"))
    {
        return Some(msg.to_owned());
    }
    None
}

/// Returns true if an HTTP status + body represents quota exhaustion or model capacity exhaustion.
pub fn is_quota_http_error(status: StatusCode, body: &[u8]) -> bool {
    if status == StatusCode::TOO_MANY_REQUESTS {
        return true;
    }
    if (status == StatusCode::SERVICE_UNAVAILABLE || status.is_client_error())
        && let Ok(val) = serde_json::from_slice::<Value>(body)
    {
        let err = val.get("error").unwrap_or(&val);
        return is_quota_or_capacity_error(status, err);
    }
    false
}

fn is_quota_or_capacity_error(status: StatusCode, err: &Value) -> bool {
    if status == StatusCode::TOO_MANY_REQUESTS {
        return true;
    }
    let code = err.get("code").and_then(|v| v.as_u64());
    if code == Some(429) {
        return true;
    }
    let st = err
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if matches!(st, "RESOURCE_EXHAUSTED" | "QUOTA_EXCEEDED") {
        return true;
    }
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    msg.contains("RESOURCE_EXHAUSTED")
        || msg.contains("MODEL_CAPACITY_EXHAUSTED")
        || msg.contains("Individual quota reached")
        || msg.contains("exhausted your capacity")
}

/// Parses retry/cooldown duration, cooldown scope, and reason from headers or Google error JSON.
pub fn parse_quota_cooldown(
    headers: &HeaderMap,
    body: &[u8],
    fallback: Duration,
    now: u64,
    model: Option<&str>,
    cached_reset_unix: Option<u64>,
) -> (Duration, QuotaScope, String) {
    if let Some(ra) = headers
        .get(http::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
    {
        if let Ok(secs) = ra.trim().parse::<u64>() {
            let scope = model
                .map(|_| QuotaScope::Model)
                .unwrap_or(QuotaScope::Global);
            return (
                Duration::from_secs(secs.max(1)),
                scope,
                format!("Retry-After {secs}s"),
            );
        }
        if let Some(target_unix) = parse_http_date_unix(ra.trim())
            && target_unix > now
        {
            let scope = model
                .map(|_| QuotaScope::Model)
                .unwrap_or(QuotaScope::Global);
            return (
                Duration::from_secs(target_unix - now),
                scope,
                format!("Retry-After {ra}"),
            );
        }
    }

    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        let scope = model
            .map(|_| QuotaScope::Model)
            .unwrap_or(QuotaScope::Global);
        let dur = cached_reset_unix
            .filter(|&ts| ts > now)
            .map(|ts| Duration::from_secs(ts - now))
            .unwrap_or(fallback);
        return (dur, scope, "HTTP 429".to_owned());
    };
    let err = val.get("error").unwrap_or(&val);
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or("RESOURCE_EXHAUSTED")
        .to_owned();

    let scope = classify_quota_scope(&msg, model);
    if let Some(d) = extract_retry_delay_from_json(err, now) {
        return (d, scope, msg);
    }
    let dur = cached_reset_unix
        .filter(|&ts| ts > now)
        .map(|ts| Duration::from_secs(ts - now))
        .unwrap_or(fallback);
    (dur, scope, msg)
}

fn classify_quota_scope(msg: &str, model: Option<&str>) -> QuotaScope {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("individual quota reached")
        || (lower.contains("quota reached") && !lower.contains("on this model"))
    {
        return match model {
            Some(m) => QuotaScope::Group(model_quota_group(m)),
            None => QuotaScope::Global,
        };
    }
    if model.is_some() {
        QuotaScope::Model
    } else {
        QuotaScope::Global
    }
}

fn extract_retry_delay_from_json(err: &Value, now: u64) -> Option<Duration> {
    if let Some(details) = err.get("details").and_then(|v| v.as_array()) {
        for detail in details {
            if let Some(s) = detail.get("retryDelay").and_then(|v| v.as_str())
                && let Some(d) = parse_duration_token(s)
            {
                return Some(d);
            }
            if let Some(meta) = detail.get("metadata") {
                if let Some(s) = meta.get("quotaResetDelay").and_then(|v| v.as_str())
                    && let Some(d) = parse_duration_token(s)
                {
                    return Some(d);
                }
                for key in ["quotaResetTimeStamp", "resetTime"] {
                    if let Some(s) = meta.get(key).and_then(|v| v.as_str())
                        && let Some(ts) = parse_rfc3339_unix(s)
                        && ts > now
                    {
                        return Some(Duration::from_secs(ts - now));
                    }
                }
            }
        }
    }
    let msg = err.get("message").and_then(|v| v.as_str())?;
    for marker in ["Resets in ", "reset after ", "retry after "] {
        if let Some(idx) = msg.find(marker) {
            let tail = &msg[idx + marker.len()..];
            let token = tail
                .split(|c: char| c.is_whitespace() || c == '.' || c == ',')
                .next()
                .unwrap_or_default();
            if let Some(d) = parse_duration_token(token) {
                return Some(d);
            }
        }
    }
    None
}

/// Extracts `UsageDelta` from a response or SSE chunk JSON object.
pub fn extract_usage_delta(chunk: &Value) -> Option<UsageDelta> {
    let response = chunk.get("response").unwrap_or(chunk);
    let um = response.get("usageMetadata")?;
    let prompt_tokens = extract_prompt_tokens(response).unwrap_or(0);
    let cached_tokens = um
        .get("cachedContentTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let output_tokens = um
        .get("candidatesTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let thoughts_tokens = um
        .get("thoughtsTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if prompt_tokens == 0 && output_tokens == 0 && thoughts_tokens == 0 {
        return None;
    }
    Some(UsageDelta {
        prompt_tokens,
        cached_tokens,
        output_tokens,
        thoughts_tokens,
    })
}

/// Extracts quota bucket snapshots from a `retrieveUserQuotaSummary` response body.
pub fn extract_quota_buckets_from_summary(body: &[u8], now: u64) -> Option<Vec<QuotaBucket>> {
    let val: Value = serde_json::from_slice(body).ok()?;
    let groups = val.get("groups")?.as_array()?;
    let mut out = Vec::new();
    for g in groups {
        let group_name = g
            .get("displayName")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_owned();
        let Some(buckets) = g.get("buckets").and_then(|v| v.as_array()) else {
            continue;
        };
        for b in buckets {
            let Some(bucket_id) = b.get("bucketId").and_then(|v| v.as_str()) else {
                continue;
            };
            let remaining_fraction = b
                .get("remainingFraction")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0);
            let reset_at_unix = b
                .get("resetTime")
                .and_then(|v| v.as_str())
                .and_then(parse_rfc3339_unix);
            out.push(QuotaBucket {
                bucket_id: bucket_id.to_owned(),
                group_name: group_name.clone(),
                remaining_fraction,
                reset_at_unix,
                updated_at_unix: now,
            });
        }
    }
    Some(out)
}

/// Parses an RFC3339 UTC/offset timestamp (e.g. `2026-11-18T05:48:03Z`) to Unix seconds.
pub fn parse_rfc3339_unix(raw: &str) -> Option<u64> {
    let s = raw.trim();
    let (date_part, time_and_tz) = s.split_once('T').or_else(|| s.split_once('t'))?;
    let mut dp = date_part.split('-');
    let year: i64 = dp.next()?.parse().ok()?;
    let month: u32 = dp.next()?.parse().ok()?;
    let day: u32 = dp.next()?.parse().ok()?;
    if dp.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }

    let (time_part, offset_secs): (&str, i64) = if let Some(t) = time_and_tz
        .strip_suffix('Z')
        .or_else(|| time_and_tz.strip_suffix('z'))
    {
        (t, 0)
    } else {
        let idx = time_and_tz.rfind(['+', '-'])?;
        let (t, tz) = time_and_tz.split_at(idx);
        let sign = if tz.starts_with('+') { 1i64 } else { -1i64 };
        let (hh_s, mm_s) = tz[1..].split_once(':')?;
        let hh: i64 = hh_s.parse().ok()?;
        let mm: i64 = mm_s.parse().ok()?;
        (t, sign * (hh * 3600 + mm * 60))
    };

    let main_time = time_part.split('.').next()?;
    let mut tp = main_time.split(':');
    let hour: i64 = tp.next()?.parse().ok()?;
    let minute: i64 = tp.next()?.parse().ok()?;
    let second: i64 = tp.next()?.parse().ok()?;
    if tp.next().is_some()
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let days = days_from_civil(year, month as i64, day as i64);
    let secs = days * 86_400 + hour * 3_600 + minute * 60 + second - offset_secs;
    u64::try_from(secs).ok()
}

fn parse_http_date_unix(raw: &str) -> Option<u64> {
    // IMF-fixdate: "Wed, 18 Nov 2026 05:48:03 GMT"
    let (_, rest) = raw.split_once(',')?;
    let parts: Vec<&str> = rest.split_whitespace().collect();
    if parts.len() != 5 || !parts[4].eq_ignore_ascii_case("GMT") {
        return None;
    }
    let day: i64 = parts[0].parse().ok()?;
    let month: i64 = match parts[1] {
        "Jan" => 1,
        "Feb" => 2,
        "Mar" => 3,
        "Apr" => 4,
        "May" => 5,
        "Jun" => 6,
        "Jul" => 7,
        "Aug" => 8,
        "Sep" => 9,
        "Oct" => 10,
        "Nov" => 11,
        "Dec" => 12,
        _ => return None,
    };
    let year: i64 = parts[2].parse().ok()?;
    let mut tp = parts[3].split(':');
    let hour: i64 = tp.next()?.parse().ok()?;
    let minute: i64 = tp.next()?.parse().ok()?;
    let second: i64 = tp.next()?.parse().ok()?;
    let days = days_from_civil(year, month, day);
    u64::try_from(days * 86_400 + hour * 3_600 + minute * 60 + second).ok()
}

/// Howard Hinnant civil-from-days algorithm returning days since 1970-01-01.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// Parses composite Go-style duration tokens like `5d19h`, `139h22m49s`, `4m12s`, `26s`, or `1.5s`.
pub fn parse_duration_token(raw: &str) -> Option<Duration> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let mut total_secs: f64 = 0.0;
    let mut num_start = None;
    let mut matched = false;

    for (idx, ch) in s.char_indices() {
        if ch.is_ascii_digit() || ch == '.' {
            if num_start.is_none() {
                num_start = Some(idx);
            }
            continue;
        }
        let start = num_start.take()?;
        let val: f64 = s[start..idx].parse().ok()?;
        let mult = match ch {
            'd' => 86_400.0,
            'h' => 3_600.0,
            'm' => 60.0,
            's' => 1.0,
            _ => return None,
        };
        total_secs += val * mult;
        matched = true;
    }

    if !matched || num_start.is_some() || total_secs <= 0.0 {
        return None;
    }
    Some(Duration::from_secs(total_secs.ceil() as u64))
}

/// Incremental SSE `data:` frame parser tolerant of arbitrary TCP chunk boundaries.
#[derive(Debug, Default)]
pub struct SseEventScanner {
    line_buf: Vec<u8>,
    data_lines: Vec<String>,
}

impl SseEventScanner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn has_partial_event(&self) -> bool {
        !self.line_buf.is_empty() || !self.data_lines.is_empty()
    }

    pub fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        let mut events = Vec::new();
        for &b in chunk {
            if b == b'\n' {
                let mut line = String::from_utf8_lossy(&self.line_buf).into_owned();
                self.line_buf.clear();
                if line.ends_with('\r') {
                    line.pop();
                }
                if line.is_empty() {
                    if !self.data_lines.is_empty() {
                        events.push(self.data_lines.join("\n"));
                        self.data_lines.clear();
                    }
                } else if let Some(rest) = line.strip_prefix("data:") {
                    self.data_lines.push(rest.trim_start().to_owned());
                }
            } else {
                self.line_buf.push(b);
            }
        }
        events
    }

    pub fn finish(&mut self) -> Option<String> {
        if !self.line_buf.is_empty() {
            let mut line = String::from_utf8_lossy(&self.line_buf).into_owned();
            self.line_buf.clear();
            if line.ends_with('\r') {
                line.pop();
            }
            if let Some(rest) = line.strip_prefix("data:") {
                self.data_lines.push(rest.trim_start().to_owned());
            }
        }
        if self.data_lines.is_empty() {
            None
        } else {
            let ev = self.data_lines.join("\n");
            self.data_lines.clear();
            Some(ev)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_google_reset_durations() {
        assert_eq!(
            parse_duration_token("5d2h"),
            Some(Duration::from_secs(5 * 86_400 + 2 * 3_600))
        );
        assert_eq!(
            parse_duration_token("139h22m49s"),
            Some(Duration::from_secs(139 * 3600 + 22 * 60 + 49))
        );
        assert_eq!(
            parse_duration_token("4m12s"),
            Some(Duration::from_secs(4 * 60 + 12))
        );
        assert_eq!(parse_duration_token("12.2s"), Some(Duration::from_secs(13)));
    }

    #[test]
    fn parses_rfc3339_timestamps_accurately() {
        assert_eq!(parse_rfc3339_unix("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_rfc3339_unix("2026-11-18T05:48:03Z"),
            Some(1_794_980_883)
        );
        assert_eq!(
            parse_rfc3339_unix("2026-11-18T00:48:03.456-05:00"),
            Some(1_794_980_883)
        );
    }

    #[test]
    fn parses_429_message_and_rfc3339_reset() {
        let body = br#"{"error":{"code":429,"message":"You have exhausted your capacity on this model. Your quota will reset after 4m12s.","status":"RESOURCE_EXHAUSTED"}}"#;
        let headers = HeaderMap::new();
        let (dur, scope, _) = parse_quota_cooldown(
            &headers,
            body,
            Duration::from_secs(60),
            1_000,
            Some("gemini-4-carbon-high"),
            None,
        );
        assert_eq!(dur, Duration::from_secs(252));
        assert_eq!(scope, QuotaScope::Model);

        let body_indiv = br#"{"error":{"code":429,"message":"Individual quota reached. Resets in 139h22m49s.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur2, scope2, _) = parse_quota_cooldown(
            &headers,
            body_indiv,
            Duration::from_secs(60),
            1_000,
            Some("gemini-4-carbon-high"),
            None,
        );
        assert_eq!(dur2, Duration::from_secs(139 * 3600 + 22 * 60 + 49));
        assert_eq!(scope2, QuotaScope::Group("gemini"));

        let body_ts = br#"{"error":{"code":429,"message":"Individual quota reached.","details":[{"metadata":{"quotaResetTimeStamp":"2026-11-18T05:48:03Z"}}]}}"#;
        let (dur3, scope3, _) = parse_quota_cooldown(
            &headers,
            body_ts,
            Duration::from_secs(60),
            1_794_980_000,
            Some("gemini-4-carbon-high"),
            None,
        );
        assert_eq!(dur3, Duration::from_secs(883));
        assert_eq!(scope3, QuotaScope::Group("gemini"));
    }

    #[test]
    fn extracts_available_models_from_map_and_array_forms() {
        let map_body = br#"{"models":{"gemini-3.8-flash-low":{"displayName":"x"},"gemini-4-argon-disabled":{}}}"#;
        let set = extract_available_models(map_body).unwrap();
        assert!(set.contains("gemini-3.8-flash-low"));
        assert!(set.contains("gemini-4-argon-disabled"));
        assert_eq!(set.len(), 2);

        let arr_body = br#"{"availableModels":[{"modelId":"gemini-4-neon-high"},{"name":"models/claude-sonnet-4-6"}]}"#;
        let set2 = extract_available_models(arr_body).unwrap();
        assert!(set2.contains("gemini-4-neon-high"));
        assert!(set2.contains("claude-sonnet-4-6"));

        assert!(extract_available_models(br#"{"models":{}}"#).is_none());
        assert!(extract_available_models(b"not json").is_none());
    }

    #[test]
    fn extracts_quota_buckets_from_summary() {
        let summary = br#"{"groups":[{"displayName":"Gemini Models","buckets":[{"bucketId":"gemini-5h","remainingFraction":0.75,"resetTime":"2026-11-18T05:48:03Z"}]}]}"#;
        let buckets = extract_quota_buckets_from_summary(summary, 1_000).unwrap();
        assert_eq!(buckets.len(), 1);
        assert_eq!(buckets[0].bucket_id, "gemini-5h");
        assert!((buckets[0].remaining_fraction - 0.75).abs() < 1e-6);
        assert_eq!(buckets[0].reset_at_unix, Some(1_794_980_883));
    }

    #[test]
    fn context_loss_detector_catches_cutoff_913_and_allows_cutoff_873() {
        let turns_873: Vec<Value> = (0..10)
            .map(|_| json!({"role": "user", "parts": [{"text": "a".repeat(18_000)}]}))
            .collect();
        let req_873 = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-hydrogen-high",
            "request": { "contents": turns_873 }
        }))
        .unwrap();
        let insp_873 = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_873,
            60_000,
        );
        let prof_873 = insp_873.context_profile.as_ref().unwrap();
        assert!(prof_873.guard_active);
        let healthy = json!({"response": {"usageMetadata": {"promptTokenCount": 59_716}}});
        assert_eq!(
            evaluate_chunk_json(&healthy, Some(prof_873), Duration::from_secs(60)),
            StreamVerdict::Healthy
        );

        let turns_913: Vec<Value> = (0..20)
            .map(|_| json!({"role": "user", "parts": [{"text": "a".repeat(24_000)}]}))
            .collect();
        let req_913 = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-hydrogen-high",
            "request": { "contents": turns_913 }
        }))
        .unwrap();
        let insp_913 = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_913,
            60_000,
        );
        let prof_913 = insp_913.context_profile.as_ref().unwrap();
        let dropped = json!({"response": {"usageMetadata": {"promptTokenCount": 19_190}}});
        assert!(matches!(
            evaluate_chunk_json(&dropped, Some(prof_913), Duration::from_secs(60)),
            StreamVerdict::ContextLoss { .. }
        ));
    }

    #[test]
    fn context_watermark_catches_mid_session_regression_and_resets_on_compaction() {
        let mut cache = ContextWatermarkCache::new();
        let req1 = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-carbon-high",
            "request": { "contents": [
                {"role": "user", "parts": [{"text": "start-session-xyz"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "x".repeat(70_000)}]}
            ]}
        }))
        .unwrap();
        let mut prof1 = inspect_request("/v1internal:streamGenerateContent?alt=sse", &req1, 60_000)
            .context_profile
            .unwrap();
        cache.apply_to_profile(&mut prof1);
        cache.record(&prof1, 285_000, 1_000);

        let req2 = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-carbon-high",
            "request": { "contents": [
                {"role": "user", "parts": [{"text": "start-session-xyz"}]},
                {"role": "model", "parts": [{"text": "ok"}]},
                {"role": "user", "parts": [{"text": "x".repeat(70_000)}]},
                {"role": "model", "parts": [{"text": "reply"}]},
                {"role": "user", "parts": [{"text": "y".repeat(2_000)}]}
            ]}
        }))
        .unwrap();
        let mut prof2 = inspect_request("/v1internal:streamGenerateContent?alt=sse", &req2, 60_000)
            .context_profile
            .unwrap();
        let static_min = prof2.expected_min_prompt_tokens;
        cache.apply_to_profile(&mut prof2);
        assert!(prof2.expected_min_prompt_tokens > static_min);

        // A mid-session drop from 285k to 110k (above static floor ~14.8k) is caught by regression guard.
        let regressed = json!({"response": {"usageMetadata": {"promptTokenCount": 110_000}}});
        assert!(matches!(
            evaluate_chunk_json(&regressed, Some(&prof2), Duration::from_secs(60)),
            StreamVerdict::ContextLoss { .. }
        ));

        // Client compaction shrinks history_bytes below 60% -> resets baseline cleanly.
        let req_compact = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-carbon-high",
            "request": { "contents": [
                {"role": "user", "parts": [{"text": "start-session-xyz"}]},
                {"role": "model", "parts": [{"text": "summary"}]},
                {"role": "user", "parts": [{"text": "z".repeat(10_000)}]}
            ]}
        }))
        .unwrap();
        let mut prof_compact = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_compact,
            60_000,
        )
        .context_profile
        .unwrap();
        cache.apply_to_profile(&mut prof_compact);
        assert_eq!(prof_compact.regression_baseline_tokens, None);
        cache.record(&prof_compact, 30_000, 1_100);
        assert_eq!(
            cache
                .entries
                .get(&prof_compact.session_key.unwrap())
                .unwrap()
                .max_prompt_tokens,
            30_000
        );
    }
}
