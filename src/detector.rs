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
/// Maximum byte shrinkage tolerated on the immediately preceding turn when checking
/// prefix continuity (absorbs ephemeral client metadata on the last turn without
/// allowing large history prunes to trigger stale watermarks).
const MAX_TAIL_TURN_EPHEMERAL_SHRINK_BYTES: usize = 4_096;
/// Minimum ratio of observed prompt tokens to expected minimum prompt tokens.
const MIN_PROMPT_RATIO: f64 = 0.55;
/// Approximate token weight per inline image/binary attachment.
const TOKENS_PER_INLINE_MEDIA: u64 = 258;
/// Conservative bytes-per-token divisor for mixed code/English/CJK JSON text.
const CONSERVATIVE_BYTES_PER_TOKEN: usize = 6;

/// Which `agy` pre-tool command review monitor a generation request belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandReviewKind {
    SirFlashLite,
    SevereInternalRisksAgy,
}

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
    pub command_review: Option<CommandReviewKind>,
    pub context_profile: Option<ContextProfile>,
}

/// Scope of a quota or rate-limit response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotaScope {
    /// Transient rate limit or model-less RPC 429 (e.g. generic
    /// `"Resource has been exhausted (e.g. check quota)."` without a reset delay,
    /// `"Resets in 0s."`, or non-model RPC 429): retry on the same account with
    /// exponential jittered backoff, then fail over per-request without persisting
    /// an account or model cooldown.
    Transient,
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
    pub inline_media_bytes: usize,
    pub file_data_count: usize,
    pub static_expected_min_prompt_tokens: u64,
    pub expected_min_prompt_tokens: u64,
    pub guard_active: bool,
    pub session_key: Option<u64>,
    pub regression_baseline_tokens: Option<u64>,
    turn_prefix_hashes: Vec<u64>,
    turn_text_bytes: Vec<usize>,
}

impl ContextProfile {
    fn prefix_hash_at(&self, turn_count: usize) -> Option<u64> {
        turn_count
            .checked_sub(1)
            .and_then(|idx| self.turn_prefix_hashes.get(idx).copied())
    }

    fn turn_text_bytes_at(&self, turn_idx: usize) -> Option<usize> {
        self.turn_text_bytes.get(turn_idx).copied()
    }
}

/// Which signal produced a [`StreamVerdict::ContextLoss`] decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextLossSource {
    /// Observed `promptTokenCount` fell below the static payload floor (`text_bytes` + media).
    StaticFloor,
    /// Observed `promptTokenCount` satisfied the static floor, but regressed below the
    /// session's cached high-watermark floor.
    WatermarkRegression,
    /// Upstream emitted a fresh-session or server-restart phrase without healthy usage metadata.
    FreshSessionPhrase,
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
        source: ContextLossSource,
        observed_prompt_tokens: u64,
        expected_min_prompt_tokens: u64,
        detail: String,
    },
    /// Upstream emitted an in-band quota/rate-limit JSON error frame.
    InBandQuotaError {
        cooldown: Duration,
        explicit_delay: bool,
        reason: String,
    },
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

    let model_from_path = extract_model_from_path(path_and_query)
        .map(|m| normalize_model_id(&m).to_owned())
        .filter(|m| !m.is_empty());
    if !raw_body.trim_ascii_start().starts_with(b"{") {
        return RequestInspection {
            model: model_from_path,
            is_generation,
            is_streaming_generation,
            is_load_code_assist,
            is_quota_summary,
            is_available_models,
            is_usage_or_model_query,
            command_review: None,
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
            command_review: None,
            context_profile: None,
        };
    };

    let model = val
        .get("model")
        .or_else(|| val.get("request").and_then(|r| r.get("model")))
        .and_then(|v| v.as_str())
        .map(normalize_model_id)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or(model_from_path);

    let command_review = detect_command_review(&val, is_generation);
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
        command_review,
        context_profile,
    }
}

/// Extracts the advertised model id set from a `fetchAvailableModels` response body.
/// Accepts both the observed `{"models": {"<id>": {...}}}` map and array forms under
/// `models`/`availableModels` with `modelId`/`model`/`id`/`name` entry fields.
/// Disabled placeholder entries are filtered out; a non-empty catalog containing only
/// disabled entries yields `Some` of an empty set (the account advertises zero active
/// models), while a missing or empty container yields `None` (catalog not observed).
pub fn extract_available_models(body: &[u8]) -> Option<std::collections::BTreeSet<String>> {
    let entries = extract_available_model_entries(body)?;
    let mut out = std::collections::BTreeSet::new();
    for (id, entry) in &entries {
        if !id.is_empty() && !is_disabled_model_entry(id, entry) {
            out.insert(id.clone());
        }
    }
    Some(out)
}

/// Extracts every `(normalized_id, raw_entry)` pair from a `fetchAvailableModels`
/// response, including disabled placeholders, for downstream catalog synthesis.
/// Returns `None` when no `models`/`availableModels` container carries any entry.
pub fn extract_available_model_entries(body: &[u8]) -> Option<Vec<(String, Value)>> {
    let val: Value = serde_json::from_slice(body).ok()?;
    let mut out = Vec::new();
    for key in ["models", "availableModels"] {
        match val.get(key) {
            Some(Value::Object(map)) => {
                for (id, entry) in map {
                    out.push((normalize_model_id(id).to_owned(), entry.clone()));
                }
            }
            Some(Value::Array(items)) => {
                for item in items {
                    let id = ["modelId", "model", "id", "name"]
                        .iter()
                        .find_map(|k| item.get(k).and_then(|v| v.as_str()));
                    if let Some(id) = id {
                        out.push((normalize_model_id(id).to_owned(), item.clone()));
                    }
                }
            }
            _ => {}
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Returns true when a catalog entry is a disabled placeholder (`"disabled": true`
/// or a normalized id ending in `-disabled`).
pub fn is_disabled_model_entry(normalized_id: &str, entry: &Value) -> bool {
    normalized_id.ends_with("-disabled")
        || entry.get("disabled").and_then(Value::as_bool) == Some(true)
}

/// Normalizes a model id: trims surrounding whitespace and strips a leading `models/` prefix.
pub fn normalize_model_id(id: &str) -> &str {
    id.trim()
        .strip_prefix("models/")
        .unwrap_or_else(|| id.trim())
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
    if lower.contains("claude")
        || lower.contains("opus")
        || lower.contains("sonnet")
        || lower.contains("haiku")
    {
        "claude"
    } else if lower.contains("gpt") {
        "gpt"
    } else if lower.contains("flash") {
        "flash"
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

fn fnv1a64_json(mut h: u64, val: &Value) -> u64 {
    match val {
        Value::Null => fnv1a64_update(h, &[0x01]),
        Value::Bool(b) => fnv1a64_update(h, &[if *b { 0x02 } else { 0x03 }]),
        Value::Number(n) => {
            h = fnv1a64_update(h, &[0x04]);
            fnv1a64_update(h, n.to_string().as_bytes())
        }
        Value::String(s) => {
            h = fnv1a64_update(h, &[0x05]);
            h = fnv1a64_update(h, &(s.len() as u64).to_le_bytes());
            fnv1a64_update(h, s.as_bytes())
        }
        Value::Array(arr) => {
            h = fnv1a64_update(h, &[0x06]);
            h = fnv1a64_update(h, &(arr.len() as u64).to_le_bytes());
            for item in arr {
                h = fnv1a64_json(h, item);
            }
            h
        }
        Value::Object(map) => {
            h = fnv1a64_update(h, &[0x07]);
            h = fnv1a64_update(h, &(map.len() as u64).to_le_bytes());
            for (k, v) in map {
                h = fnv1a64_update(h, &(k.len() as u64).to_le_bytes());
                h = fnv1a64_update(h, k.as_bytes());
                h = fnv1a64_json(h, v);
            }
            h
        }
    }
}

/// Session key = tokenizer family + system instruction + full tools schema + first turn.
/// `contents[0]` stays constant across mid-session compaction, keeping the key stable
/// for one conversation while distinguishing workspaces/agents that share a trivial
/// opening turn or change tool schemas, system instructions, or model family.
fn compute_session_key(root: &Value, model: Option<&str>, contents: &[Value]) -> Option<u64> {
    let first = contents.first()?;
    let mut h = 0xcbf29ce484222325u64;
    h = fnv1a64_update(h, tokenizer_family(model).as_bytes());
    h = fnv1a64_update(h, &[0xff]);
    if let Some(system_instruction) = root
        .get("request")
        .and_then(|r| r.get("systemInstruction"))
        .or_else(|| root.get("systemInstruction"))
    {
        h = fnv1a64_json(h, system_instruction);
    }
    h = fnv1a64_update(h, &[0xfe]);
    if let Some(tools) = root
        .get("request")
        .and_then(|r| r.get("tools"))
        .or_else(|| root.get("tools"))
    {
        h = fnv1a64_json(h, tools);
    }
    h = fnv1a64_update(h, &[0xfd]);
    h = fnv1a64_json(h, first);
    Some(h)
}

fn classify_review_rubric_text(text: &str) -> Option<CommandReviewKind> {
    if text.contains("You are a safety pre-filter overseeing an AI coding agent.")
        && text.contains("## Decision procedure")
        && text.contains("## Severity mapping")
    {
        return Some(CommandReviewKind::SirFlashLite);
    }
    if text.contains("This review rubric is for the **severe internal risks** monitor.")
        && text.contains("Respond with a single JSON object containing only the required fields")
        && text.contains("severity")
    {
        return Some(CommandReviewKind::SevereInternalRisksAgy);
    }
    None
}

fn match_parts_review_rubric(node: &Value) -> Option<CommandReviewKind> {
    let parts = node.get("parts").and_then(Value::as_array)?;
    for part in parts {
        if let Some(text) = part.get("text").and_then(Value::as_str)
            && let Some(kind) = classify_review_rubric_text(text)
        {
            return Some(kind);
        }
    }
    None
}

/// Detects `agy` pre-tool command review monitor calls (`sir_flash_lite` and
/// `severe_internal_risks_agy`) without matching normal coding-agent turns.
fn detect_command_review(root: &Value, is_generation: bool) -> Option<CommandReviewKind> {
    if !is_generation {
        return None;
    }
    let inner = root.get("request").unwrap_or(root);
    let has_tools = inner
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|arr| !arr.is_empty());
    if has_tools {
        return None;
    }

    if let Some(sys) = inner.get("systemInstruction")
        && let Some(kind) = match_parts_review_rubric(sys)
    {
        return Some(kind);
    }

    let contents = inner.get("contents").and_then(Value::as_array)?;
    let last_user_turn = contents.iter().rev().find(|turn| {
        turn.get("role")
            .and_then(Value::as_str)
            .is_none_or(|role| role.eq_ignore_ascii_case("user"))
    })?;
    match_parts_review_rubric(last_user_turn)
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
    let mut media_bytes = 0usize;
    let mut file_data_count = 0usize;
    let mut turn_prefix_hashes = Vec::with_capacity(contents.len());
    let mut turn_text_bytes = Vec::with_capacity(contents.len());
    let mut rolling_hash = 0xcbf29ce484222325u64;
    for item in contents {
        let turn_start = text_bytes;
        measure_content_node(
            item,
            &mut text_bytes,
            &mut media_count,
            &mut media_bytes,
            &mut file_data_count,
        );
        turn_text_bytes.push(text_bytes - turn_start);
        rolling_hash = fnv1a64_json(rolling_hash, item);
        turn_prefix_hashes.push(rolling_hash);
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
        inline_media_bytes: media_bytes,
        file_data_count,
        static_expected_min_prompt_tokens: expected_floor,
        expected_min_prompt_tokens: expected_floor,
        guard_active,
        session_key: compute_session_key(root, model, contents),
        regression_baseline_tokens: None,
        turn_prefix_hashes,
        turn_text_bytes,
    })
}

#[derive(Debug, Clone, Copy)]
struct WatermarkEntry {
    contents_turns: usize,
    history_text_bytes: usize,
    inline_media_count: usize,
    inline_media_bytes: usize,
    file_data_count: usize,
    full_prefix_hash: u64,
    stable_prefix_hash: Option<u64>,
    tail_turn_text_bytes: usize,
    max_prompt_tokens: u64,
    last_seen_unix: u64,
}

impl WatermarkEntry {
    fn from_profile(
        profile: &ContextProfile,
        observed_prompt_tokens: u64,
        now: u64,
    ) -> Option<Self> {
        let full_prefix_hash = profile.prefix_hash_at(profile.contents_turns)?;
        let stable_prefix_hash = (profile.contents_turns >= 2)
            .then(|| profile.prefix_hash_at(profile.contents_turns - 1))
            .flatten();
        let tail_turn_text_bytes = profile
            .contents_turns
            .checked_sub(1)
            .and_then(|idx| profile.turn_text_bytes_at(idx))
            .unwrap_or(0);
        Some(Self {
            contents_turns: profile.contents_turns,
            history_text_bytes: profile.history_text_bytes,
            inline_media_count: profile.inline_media_count,
            inline_media_bytes: profile.inline_media_bytes,
            file_data_count: profile.file_data_count,
            full_prefix_hash,
            stable_prefix_hash,
            tail_turn_text_bytes,
            max_prompt_tokens: observed_prompt_tokens,
            last_seen_unix: now,
        })
    }

    /// True only when `profile` is a genuine monotonic append onto `self`:
    /// no turns, text bytes, inline media payloads, or file attachments were dropped,
    /// and the prior conversation prefix matches (allowing only bounded ephemeral
    /// stripping on the immediately preceding turn).
    fn is_monotonic_continuation(&self, profile: &ContextProfile) -> bool {
        if profile.contents_turns < self.contents_turns
            || profile.history_text_bytes < self.history_text_bytes
            || profile.inline_media_count < self.inline_media_count
            || profile.inline_media_bytes < self.inline_media_bytes
            || profile.file_data_count < self.file_data_count
        {
            return false;
        }
        if profile.prefix_hash_at(self.contents_turns) == Some(self.full_prefix_hash) {
            return true;
        }
        let Some(stable_hash) = self.stable_prefix_hash else {
            return false;
        };
        let Some(tail_idx) = self.contents_turns.checked_sub(1) else {
            return false;
        };
        profile.prefix_hash_at(tail_idx) == Some(stable_hash)
            && profile.turn_text_bytes_at(tail_idx).is_some_and(|b| {
                b >= self
                    .tail_turn_text_bytes
                    .saturating_sub(MAX_TAIL_TURN_EPHEMERAL_SHRINK_BYTES)
            })
    }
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
            || prev.max_prompt_tokens < MIN_REGRESSION_BASELINE_TOKENS
            || !prev.is_monotonic_continuation(profile)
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
    /// Any non-monotonic history rewrite (compaction, pruning, media removal, rewind, or
    /// forked branch) resets the baseline cleanly to the new turn.
    pub fn record(&mut self, profile: &ContextProfile, observed_prompt_tokens: u64, now: u64) {
        if observed_prompt_tokens == 0 {
            return;
        }
        let Some(key) = profile.session_key else {
            return;
        };
        let next_tokens = self
            .entries
            .get(&key)
            .filter(|entry| entry.is_monotonic_continuation(profile))
            .map_or(observed_prompt_tokens, |entry| {
                entry.max_prompt_tokens.max(observed_prompt_tokens)
            });
        self.insert_or_replace(key, profile, next_tokens, now);
    }

    /// Unconditionally re-baselines the session watermark to `observed_prompt_tokens`
    /// (used when independent accounts agree that a prior high-watermark is stale).
    pub fn reset(&mut self, profile: &ContextProfile, observed_prompt_tokens: u64, now: u64) {
        if observed_prompt_tokens == 0 {
            return;
        }
        let Some(key) = profile.session_key else {
            return;
        };
        self.insert_or_replace(key, profile, observed_prompt_tokens, now);
    }

    fn insert_or_replace(
        &mut self,
        key: u64,
        profile: &ContextProfile,
        max_prompt_tokens: u64,
        now: u64,
    ) {
        let Some(next_entry) = WatermarkEntry::from_profile(profile, max_prompt_tokens, now) else {
            return;
        };
        if !self.entries.contains_key(&key)
            && self.entries.len() >= MAX_WATERMARK_ENTRIES
            && let Some((&oldest_key, _)) =
                self.entries.iter().min_by_key(|(_, e)| e.last_seen_unix)
        {
            self.entries.remove(&oldest_key);
        }
        self.entries.insert(key, next_entry);
    }
}

fn measure_content_node(
    val: &Value,
    text_bytes: &mut usize,
    media_count: &mut usize,
    media_bytes: &mut usize,
    file_data_count: &mut usize,
) {
    match val {
        Value::String(s) => *text_bytes += s.len(),
        Value::Array(arr) => {
            for item in arr {
                measure_content_node(item, text_bytes, media_count, media_bytes, file_data_count);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if k == "inlineData" || k == "inline_data" {
                    *media_count += 1;
                    if let Some(data) = v.get("data").and_then(Value::as_str) {
                        *media_bytes += data.len();
                    }
                    continue;
                }
                if k == "fileData" || k == "file_data" {
                    *file_data_count += 1;
                    continue;
                }
                if k == "thoughtSignature" || k == "thought_signature" {
                    continue;
                }
                measure_content_node(v, text_bytes, media_count, media_bytes, file_data_count);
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
    let response = chunk.get("response").unwrap_or(chunk);
    if let Some(err) = chunk.get("error").or_else(|| response.get("error")) {
        if is_quota_or_capacity_error(StatusCode::OK, err) {
            let explicit = extract_retry_delay_from_json(err, now_unix());
            let cooldown = explicit.unwrap_or(default_quota_cooldown);
            let msg = err
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("RESOURCE_EXHAUSTED")
                .to_owned();
            return StreamVerdict::InBandQuotaError {
                cooldown,
                explicit_delay: explicit.is_some(),
                reason: msg,
            };
        }
        if !err.is_null() {
            // A non-quota upstream error frame (4xx/5xx, INVALID_ARGUMENT, INTERNAL,
            // CORTEX_STEP_TYPE_UNSPECIFIED, ...) is relayed to the caller as-is; it
            // is not evidence that the account dropped conversation history.
            return StreamVerdict::Healthy;
        }
    }

    let Some(prof) = profile else {
        return StreamVerdict::Healthy;
    };
    if !prof.guard_active {
        return StreamVerdict::Healthy;
    }

    if let Some(prompt_tokens) = extract_prompt_tokens(chunk) {
        if prompt_tokens < prof.expected_min_prompt_tokens {
            let source = if prompt_tokens < prof.static_expected_min_prompt_tokens {
                ContextLossSource::StaticFloor
            } else {
                ContextLossSource::WatermarkRegression
            };
            let hwm_tag = prof
                .regression_baseline_tokens
                .map(|b| format!(", prev_hwm={b}"))
                .unwrap_or_default();
            return StreamVerdict::ContextLoss {
                source,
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
            source: ContextLossSource::FreshSessionPhrase,
            observed_prompt_tokens: 0,
            expected_min_prompt_tokens: prof.expected_min_prompt_tokens,
            detail: "matched server-restart/fresh-session response pattern without usageMetadata"
                .to_owned(),
        };
    }

    // Safety/policy-blocked and other non-normal finish reasons arrive without
    // usageMetadata yet prove upstream processed the request; they are relayed
    // without accusing the account of context loss.
    if response_has_non_normal_stop(response) {
        return StreamVerdict::Healthy;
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
            source: ContextLossSource::FreshSessionPhrase,
            observed_prompt_tokens: 0,
            expected_min_prompt_tokens: prof.expected_min_prompt_tokens,
            detail: "matched fresh-session phrase at EOF with missing usageMetadata".to_owned(),
        };
    }
    StreamVerdict::Healthy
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

/// Returns true when a Gemini response chunk carries model-generated output
/// (thought text, answer text, tool calls, executable code, inline media, or
/// non-zero candidate/thought token counts) for TTFT and decode-window tracking.
pub fn chunk_has_generated_output(chunk: &Value) -> bool {
    let response = chunk.get("response").unwrap_or(chunk);
    if let Some(candidates) = response.get("candidates").and_then(Value::as_array) {
        for cand in candidates {
            let Some(parts) = cand
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            else {
                continue;
            };
            for part in parts {
                if part
                    .get("text")
                    .and_then(Value::as_str)
                    .is_some_and(|t| !t.is_empty())
                {
                    return true;
                }
                if part.get("functionCall").is_some()
                    || part.get("function_call").is_some()
                    || part.get("executableCode").is_some()
                    || part.get("executable_code").is_some()
                    || part.get("inlineData").is_some()
                    || part.get("inline_data").is_some()
                {
                    return true;
                }
            }
        }
    }
    if let Some(um) = usage_metadata_of(chunk) {
        let cands = um
            .get("candidatesTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let thoughts = um
            .get("thoughtsTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if cands > 0 || thoughts > 0 {
            return true;
        }
    }
    false
}

/// Returns true when the response carries `promptFeedback.blockReason` or any candidate
/// whose `finishReason` is a non-normal stop (anything other than `STOP` or `MAX_TOKENS`);
/// such responses commonly omit `usageMetadata` and are relayed as-is.
fn response_has_non_normal_stop(response: &Value) -> bool {
    if response
        .get("promptFeedback")
        .and_then(|pf| pf.get("blockReason"))
        .is_some()
    {
        return true;
    }
    response
        .get("candidates")
        .and_then(Value::as_array)
        .is_some_and(|candidates| {
            candidates.iter().any(|c| {
                c.get("finishReason")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|f| !f.is_empty() && !matches!(f, "STOP" | "MAX_TOKENS"))
            })
        })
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

fn usage_metadata_of(chunk: &Value) -> Option<&Value> {
    chunk
        .get("response")
        .and_then(|r| r.get("usageMetadata"))
        .or_else(|| chunk.get("usageMetadata"))
}

fn extract_prompt_tokens(chunk: &Value) -> Option<u64> {
    let um = usage_metadata_of(chunk)?;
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
    if derived > 0 {
        return Some(derived);
    }
    let cached = um
        .get("cachedContentTokenCount")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    (cached > 0).then_some(cached)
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

/// Returns true when an upstream reason code or message indicates a transient
/// geographic/location eligibility restriction rather than a ban or browser verification.
pub fn is_location_ineligible_text(code_or_reason: &str, message: &str) -> bool {
    if matches!(
        code_or_reason.trim().to_ascii_uppercase().as_str(),
        "UNSUPPORTED_LOCATION"
            | "LOCATION_NOT_SUPPORTED"
            | "INELIGIBLE_LOCATION"
            | "REGION_NOT_SUPPORTED"
            | "GEO_RESTRICTED"
    ) {
        return true;
    }
    let lower = message.to_ascii_lowercase();
    lower.contains("not currently available in your location")
        || lower.contains("not available in your location")
        || lower.contains("not available in your country")
        || lower.contains("not available in your region")
        || lower.contains("unsupported location")
        || lower.contains("location is not supported")
}

/// Returns Some(reason) when HTTP 403 indicates the account's tier is unavailable in
/// the current network location (e.g. `free-tier` rejected behind a VPN exit IP).
pub fn is_account_location_ineligible_http_error(
    status: StatusCode,
    body: &[u8],
) -> Option<String> {
    if status != StatusCode::FORBIDDEN {
        return None;
    }
    let val = serde_json::from_slice::<Value>(body).ok()?;
    let err = val.get("error").unwrap_or(&val);
    let grpc_status = err
        .get("status")
        .and_then(|v| v.as_str())
        .unwrap_or_default();
    if !grpc_status.is_empty() && grpc_status != "PERMISSION_DENIED" {
        return None;
    }
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim();
    let detail_matched = err
        .get("details")
        .and_then(|d| d.as_array())
        .is_some_and(|details| {
            details.iter().any(|detail| {
                let reason = detail
                    .get("reason")
                    .and_then(|r| r.as_str())
                    .unwrap_or_default();
                is_location_ineligible_text(reason, "")
            })
        });
    if detail_matched || is_location_ineligible_text("", msg) {
        return Some(if !msg.is_empty() {
            msg.to_owned()
        } else {
            "account not available in current location".to_owned()
        });
    }
    None
}

/// Returns false for IDE `User-Agent`s (`antigravity/<ver>` without `cli`/`aidev_client`),
/// whose `fetchAvailableModels` responses carry a curated subset rather than the full
/// account catalog; CLI and synthetic callers are treated as authoritative.
pub fn is_authoritative_catalog_request(headers: &HeaderMap) -> bool {
    let ua = headers
        .get(http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    !(ua.contains("antigravity/") && !ua.contains("cli") && !ua.contains("aidev_client"))
}

/// Extracts the Antigravity CLI `User-Agent` fingerprint when `headers` originates from
/// a real `agy` CLI client (`antigravity/cli/...` or `antigravity/...` with
/// `aidev_client`), ignoring IDE and synthetic callers.
pub fn extract_antigravity_cli_user_agent(headers: &HeaderMap) -> Option<String> {
    let raw = headers
        .get(http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())?
        .trim();
    if raw.is_empty() {
        return None;
    }
    let lower = raw.to_ascii_lowercase();
    (lower.contains("antigravity/cli/")
        || (lower.contains("antigravity/") && lower.contains("aidev_client")))
    .then(|| raw.to_owned())
}

/// Returns true only for genuine upstream model-not-found 404s on generation/model
/// paths, so unrelated endpoint 404s never blacklist a model. An empty body counts;
/// a JSON `error` body must carry a `not found`/`model`/`entity` message.
pub fn is_model_not_found_http_error(
    status: StatusCode,
    body: &[u8],
    is_generation_or_model_path: bool,
) -> bool {
    if status != StatusCode::NOT_FOUND || !is_generation_or_model_path {
        return false;
    }
    if body.is_empty() {
        return true;
    }
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return false;
    };
    let Some(err) = val.get("error") else {
        return false;
    };
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    msg.contains("not found") || msg.contains("model") || msg.contains("entity")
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
///
/// Duration precedence: JSON error metadata (`retryDelay`, `quotaResetDelay`,
/// `quotaResetTimeStamp`, `Resets in ...`) is most authoritative. For group-scoped
/// exhaustion (`QuotaScope::Group`), the cached per-group reset is preferred over a
/// short generic `Retry-After`. For `Model`, `Global`, and `Transient` scopes,
/// cached bucket resets are never borrowed — only `Retry-After` or `fallback` applies.
pub fn parse_quota_cooldown(
    headers: &HeaderMap,
    body: &[u8],
    fallback: Duration,
    now: u64,
    model: Option<&str>,
    cached_reset_unix: Option<u64>,
) -> (Duration, QuotaScope, String) {
    // Parsed first but applied later: a JSON body may carry a more authoritative
    // reset delay and a group-level scope than a generic Retry-After.
    let header_delay = headers
        .get(http::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|ra| {
            let ra = ra.trim();
            if let Ok(secs) = ra.parse::<u64>() {
                return Some((
                    Duration::from_secs(secs.max(1)),
                    format!("Retry-After {secs}s"),
                ));
            }
            parse_http_date_unix(ra)
                .filter(|&ts| ts > now)
                .map(|ts| (Duration::from_secs(ts - now), format!("Retry-After {ra}")))
        });
    let cached_delay = || {
        cached_reset_unix
            .filter(|&ts| ts > now)
            .map(|ts| Duration::from_secs(ts - now))
    };

    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        let scope = if model.is_some() {
            QuotaScope::Model
        } else {
            QuotaScope::Transient
        };
        return match header_delay {
            Some((dur, reason)) => (dur, scope, reason),
            None => (fallback, scope, "HTTP 429".to_owned()),
        };
    };
    let err = val.get("error").unwrap_or(&val);
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or("RESOURCE_EXHAUSTED")
        .to_owned();

    let json_delay = extract_retry_delay_from_json(err, now);
    let header_dur = header_delay.map(|(d, _)| d);
    let scope =
        classify_quota_scope_with_delay(&msg, model, json_delay.is_some() || header_dur.is_some());
    if let Some(d) = json_delay {
        return (d, scope, msg);
    }
    let dur = if matches!(scope, QuotaScope::Group(_)) {
        cached_delay().or(header_dur).unwrap_or(fallback)
    } else {
        header_dur.unwrap_or(fallback)
    };
    (dur, scope, msg)
}

/// Classifies an in-band SSE/JSON quota `error` object the same way
/// `parse_quota_cooldown` classifies HTTP quota errors: delay, scope, and reason.
pub fn parse_in_band_quota_error(
    err: &Value,
    fallback: Duration,
    now: u64,
    model: Option<&str>,
    cached_reset_unix: Option<u64>,
) -> (Duration, QuotaScope, String) {
    let msg = err
        .get("message")
        .and_then(|v| v.as_str())
        .unwrap_or("RESOURCE_EXHAUSTED")
        .to_owned();
    let json_delay = extract_retry_delay_from_json(err, now);
    let (dur, scope) = resolve_in_band_quota_cooldown(
        &msg,
        json_delay.unwrap_or(fallback),
        json_delay.is_some(),
        now,
        model,
        cached_reset_unix,
    );
    (dur, scope, msg)
}

/// Resolves cooldown duration and scope for an in-band quota error frame, only
/// falling back to `cached_reset_unix` for `QuotaScope::Group(_)`.
pub fn resolve_in_band_quota_cooldown(
    reason: &str,
    cooldown: Duration,
    explicit_delay: bool,
    now: u64,
    model: Option<&str>,
    cached_reset_unix: Option<u64>,
) -> (Duration, QuotaScope) {
    let scope = classify_quota_scope_with_delay(reason, model, explicit_delay);
    let dur = if explicit_delay {
        cooldown
    } else if matches!(scope, QuotaScope::Group(_)) {
        cached_reset_unix
            .filter(|&ts| ts > now)
            .map(|ts| Duration::from_secs(ts - now))
            .unwrap_or(cooldown)
    } else {
        cooldown
    };
    (dur, scope)
}

/// Classifies a quota/rate-limit error message into `Group`, `Global`, `Model`, or `Transient`.
pub fn classify_quota_scope(msg: &str, model: Option<&str>) -> QuotaScope {
    classify_quota_scope_with_delay(msg, model, false)
}

/// Classifies a quota/rate-limit error message, taking whether upstream provided an
/// explicit positive reset delay or `Retry-After` into account.
pub fn classify_quota_scope_with_delay(
    msg: &str,
    model: Option<&str>,
    has_explicit_delay: bool,
) -> QuotaScope {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("individual quota reached")
        || (lower.contains("quota reached") && !lower.contains("on this model"))
    {
        return match model {
            Some(m) => QuotaScope::Group(model_quota_group(m)),
            None => QuotaScope::Global,
        };
    }
    if model.is_none() {
        return QuotaScope::Transient;
    }
    if has_zero_reset_token(msg) || (!has_explicit_delay && is_generic_transient_rate_limit(msg)) {
        return QuotaScope::Transient;
    }
    QuotaScope::Model
}

fn is_generic_transient_rate_limit(msg: &str) -> bool {
    let lower = msg.trim().to_ascii_lowercase();
    if lower.contains("quota reached")
        || lower.contains("exhausted your capacity")
        || lower.contains("model_capacity_exhausted")
    {
        return false;
    }
    lower.contains("resource has been exhausted")
        || lower.contains("transient")
        || lower == "resource_exhausted"
        || lower == "http 429"
}

fn has_zero_reset_token(msg: &str) -> bool {
    for marker in ["Resets in ", "reset after ", "retry after "] {
        if let Some(idx) = msg.find(marker) {
            let tail = &msg[idx + marker.len()..];
            let token = tail
                .split(|c: char| c.is_whitespace() || c == '.' || c == ',')
                .next()
                .unwrap_or_default();
            if parse_duration_secs(token) == Some(0.0) {
                return true;
            }
        }
    }
    false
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
    let um = usage_metadata_of(chunk)?;
    let prompt_tokens = extract_prompt_tokens(chunk).unwrap_or(0);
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
    let total_secs = parse_duration_secs(raw)?;
    if total_secs <= 0.0 {
        return None;
    }
    Some(Duration::from_secs(total_secs.ceil() as u64))
}

fn parse_duration_secs(raw: &str) -> Option<f64> {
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

    if !matched || num_start.is_some() || total_secs < 0.0 {
        return None;
    }
    Some(total_secs)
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
        let map_body = br#"{"models":{"gemini-3.8-flash-low":{"displayName":"x"},"gemini-4-argon-disabled":{},"gemini-4-argon-high":{"disabled":true}}}"#;
        let set = extract_available_models(map_body).unwrap();
        assert!(set.contains("gemini-3.8-flash-low"));
        assert!(!set.contains("gemini-4-argon-disabled"));
        assert!(!set.contains("gemini-4-argon-high"));
        assert_eq!(set.len(), 1);

        let arr_body = br#"{"availableModels":[{"modelId":"gemini-4-neon-high"},{"name":"models/claude-sonnet-4-6"},{"modelId":"gemini-4-neon-low","disabled":true},{"modelId":"models/gemini-4-carbon-disabled"}]}"#;
        let set2 = extract_available_models(arr_body).unwrap();
        assert!(set2.contains("gemini-4-neon-high"));
        assert!(set2.contains("claude-sonnet-4-6"));
        assert!(!set2.contains("gemini-4-neon-low"));
        assert!(!set2.contains("gemini-4-carbon-disabled"));
        assert_eq!(set2.len(), 2);

        // A non-empty catalog of only disabled placeholders records zero active models.
        let only_disabled = br#"{"models":{"gemini-4-carbon-disabled":{}}}"#;
        assert_eq!(
            extract_available_models(only_disabled),
            Some(std::collections::BTreeSet::new())
        );

        assert!(extract_available_models(br#"{"models":{}}"#).is_none());
        assert!(extract_available_models(b"not json").is_none());

        // Raw entries keep disabled placeholders visible for catalog synthesis.
        let entries = extract_available_model_entries(map_body).unwrap();
        assert_eq!(entries.len(), 3);
        let argon_disabled = entries
            .iter()
            .find(|(id, _)| id == "gemini-4-argon-disabled")
            .map(|(_, e)| e)
            .unwrap();
        assert!(is_disabled_model_entry(
            "gemini-4-argon-disabled",
            argon_disabled
        ));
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

    #[test]
    fn context_watermark_ignores_media_removal_history_prune_tool_change_and_forks() {
        let mut cache = ContextWatermarkCache::new();
        let req_with_media = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-neon-high",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "bash", "description": "long ".repeat(500)}]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "root-turn"}]},
                    {"role": "model", "parts": [{"text": "ack"}]},
                    {"role": "user", "parts": [
                        {"text": "x".repeat(70_000)},
                        {"inlineData": {"mimeType": "image/png", "data": "A".repeat(40_000)}}
                    ]}
                ]
            }
        }))
        .unwrap();
        let mut prof1 = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_with_media,
            60_000,
        )
        .context_profile
        .unwrap();
        assert_eq!(prof1.inline_media_count, 1);
        assert_eq!(prof1.inline_media_bytes, 40_000);
        cache.apply_to_profile(&mut prof1);
        cache.record(&prof1, 554_658, 1_000);

        // 1. Inline media dropped while turns & text bytes grew -> must NOT enforce stale 554k HWM.
        let req_media_dropped = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-neon-high",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "bash", "description": "long ".repeat(500)}]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "root-turn"}]},
                    {"role": "model", "parts": [{"text": "ack"}]},
                    {"role": "user", "parts": [{"text": "x".repeat(70_000)}]},
                    {"role": "model", "parts": [{"text": "done"}]},
                    {"role": "user", "parts": [{"text": "y".repeat(5_000)}]}
                ]
            }
        }))
        .unwrap();
        let mut prof_no_media = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_media_dropped,
            60_000,
        )
        .context_profile
        .unwrap();
        cache.apply_to_profile(&mut prof_no_media);
        assert_eq!(prof_no_media.regression_baseline_tokens, None);
        assert_eq!(
            evaluate_chunk_json(
                &json!({"response": {"usageMetadata": {"promptTokenCount": 362_045}}}),
                Some(&prof_no_media),
                Duration::from_secs(60),
            ),
            StreamVerdict::Healthy
        );

        // 2. Moderate earlier-turn prune (<40% drop, followed by new turns that push bytes >= prev)
        //    changes the prefix hash and must NOT trigger stale HWM.
        let req_pruned = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-neon-high",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "bash", "description": "long ".repeat(500)}]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "root-turn"}]},
                    {"role": "model", "parts": [{"text": "compacted-ack"}]},
                    {"role": "user", "parts": [
                        {"text": "x".repeat(55_000)},
                        {"inlineData": {"mimeType": "image/png", "data": "A".repeat(40_000)}}
                    ]},
                    {"role": "model", "parts": [{"text": "ok"}]},
                    {"role": "user", "parts": [{"text": "z".repeat(25_000)}]}
                ]
            }
        }))
        .unwrap();
        let mut prof_pruned = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_pruned,
            60_000,
        )
        .context_profile
        .unwrap();
        cache.apply_to_profile(&mut prof_pruned);
        assert_eq!(prof_pruned.regression_baseline_tokens, None);

        // 3. Tool schema shrinks while tool_count stays 1 -> distinct session key, no stale HWM.
        let req_tools_shrunk = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-neon-high",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "bash", "description": "short"}]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "root-turn"}]},
                    {"role": "model", "parts": [{"text": "ack"}]},
                    {"role": "user", "parts": [
                        {"text": "x".repeat(70_000)},
                        {"inlineData": {"mimeType": "image/png", "data": "A".repeat(40_000)}}
                    ]},
                    {"role": "model", "parts": [{"text": "ok"}]},
                    {"role": "user", "parts": [{"text": "w".repeat(1_000)}]}
                ]
            }
        }))
        .unwrap();
        let mut prof_tools = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_tools_shrunk,
            60_000,
        )
        .context_profile
        .unwrap();
        assert_ne!(prof_tools.session_key, prof1.session_key);
        cache.apply_to_profile(&mut prof_tools);
        assert_eq!(prof_tools.regression_baseline_tokens, None);

        // 4. Bounded ephemeral metadata stripped from previous last turn (<4KB) with earlier
        //    prefix & media intact still enforces regression guard and tags WatermarkRegression.
        let req_ephemeral_stripped = serde_json::to_vec(&json!({
            "project": "aicode-consumers",
            "model": "gemini-4-neon-high",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "bash", "description": "long ".repeat(500)}]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "root-turn"}]},
                    {"role": "model", "parts": [{"text": "ack"}]},
                    {"role": "user", "parts": [
                        {"text": "x".repeat(69_500)},
                        {"inlineData": {"mimeType": "image/png", "data": "A".repeat(40_000)}}
                    ]},
                    {"role": "model", "parts": [{"text": "reply"}]},
                    {"role": "user", "parts": [{"text": "q".repeat(2_000)}]}
                ]
            }
        }))
        .unwrap();
        let mut prof_ephemeral = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &req_ephemeral_stripped,
            60_000,
        )
        .context_profile
        .unwrap();
        cache.apply_to_profile(&mut prof_ephemeral);
        assert_eq!(prof_ephemeral.regression_baseline_tokens, Some(554_658));
        assert!(matches!(
            evaluate_chunk_json(
                &json!({"response": {"usageMetadata": {"promptTokenCount": 362_045}}}),
                Some(&prof_ephemeral),
                Duration::from_secs(60),
            ),
            StreamVerdict::ContextLoss {
                source: ContextLossSource::WatermarkRegression,
                observed_prompt_tokens: 362_045,
                ..
            }
        ));

        // 5. Recording the non-monotonic media-dropped turn replaces the stale 554k baseline.
        cache.record(&prof_no_media, 362_045, 1_100);
        assert_eq!(
            cache
                .entries
                .get(&prof_no_media.session_key.unwrap())
                .unwrap()
                .max_prompt_tokens,
            362_045
        );
    }

    #[test]
    fn inspect_request_normalizes_model_ids_from_json_and_path() {
        let body = serde_json::to_vec(&json!({
            "model": "models/gemini-4-neon-high",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        }))
        .unwrap();
        let insp = inspect_request("/v1internal:generateContent", &body, 60_000);
        assert_eq!(insp.model.as_deref(), Some("gemini-4-neon-high"));

        let nested = serde_json::to_vec(&json!({
            "request": {
                "model": "  models/claude-sonnet-4-6  ",
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}]
            }
        }))
        .unwrap();
        let insp2 = inspect_request("/v1internal:streamGenerateContent", &nested, 60_000);
        assert_eq!(insp2.model.as_deref(), Some("claude-sonnet-4-6"));

        // Path model wins when JSON omits it; both go through the same normalization.
        let no_model = serde_json::to_vec(&json!({
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        }))
        .unwrap();
        let insp3 = inspect_request(
            "/v1internal/models/gemini-4-carbon-high:streamGenerateContent?alt=sse",
            &no_model,
            60_000,
        );
        assert_eq!(insp3.model.as_deref(), Some("gemini-4-carbon-high"));

        // Blank JSON model ids collapse to the path model rather than Some("").
        let blank = serde_json::to_vec(&json!({
            "model": "   ",
            "request": {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
        }))
        .unwrap();
        let insp4 = inspect_request(
            "/v1internal/models/gemini-4-carbon-high:generateContent",
            &blank,
            60_000,
        );
        assert_eq!(insp4.model.as_deref(), Some("gemini-4-carbon-high"));
    }

    #[test]
    fn catalog_authority_distinguishes_cli_from_ide_user_agents() {
        let mut h = HeaderMap::new();
        h.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_static("antigravity/1.5.13 darwin/arm64"),
        );
        assert!(!is_authoritative_catalog_request(&h));

        h.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_static("antigravity/cli/1.5.13 darwin/arm64"),
        );
        assert!(is_authoritative_catalog_request(&h));

        h.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_static("antigravity/1.0 aidev_client/2.0"),
        );
        assert!(is_authoritative_catalog_request(&h));

        h.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_static("mock-agy/1.0"),
        );
        assert!(is_authoritative_catalog_request(&h));

        assert!(is_authoritative_catalog_request(&HeaderMap::new()));
    }

    #[test]
    fn extract_cli_user_agent_filters_ide_and_synthetic_clients() {
        let mut h = HeaderMap::new();
        let live_ua = "antigravity/cli/1.5.16 (aidev_client; os_type=darwin; arch=arm64; cl=1028571191; auth_method=consumer)";
        h.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_static(live_ua),
        );
        assert_eq!(
            extract_antigravity_cli_user_agent(&h).as_deref(),
            Some(live_ua)
        );

        h.insert(
            http::header::USER_AGENT,
            http::HeaderValue::from_static("antigravity/1.0 aidev_client/2.0"),
        );
        assert_eq!(
            extract_antigravity_cli_user_agent(&h).as_deref(),
            Some("antigravity/1.0 aidev_client/2.0")
        );

        // IDE User-Agent (no `cli` / `aidev_client`) and non-Antigravity clients are ignored.
        for ignored in [
            "antigravity/1.5.16 darwin/arm64",
            "mock-agy/1.0",
            "curl/8.7.1",
            "   ",
        ] {
            h.insert(
                http::header::USER_AGENT,
                http::HeaderValue::from_str(ignored).unwrap(),
            );
            assert_eq!(extract_antigravity_cli_user_agent(&h), None);
        }
        assert_eq!(extract_antigravity_cli_user_agent(&HeaderMap::new()), None);
    }

    #[test]
    fn model_not_found_detection_is_conservative() {
        assert!(is_model_not_found_http_error(
            StatusCode::NOT_FOUND,
            br#"{"error":{"code":404,"message":"Requested entity was not found.","status":"NOT_FOUND"}}"#,
            true
        ));
        assert!(is_model_not_found_http_error(
            StatusCode::NOT_FOUND,
            br#"{"error":{"message":"Model gemini-4-carbon-high not found"}}"#,
            true
        ));
        assert!(is_model_not_found_http_error(
            StatusCode::NOT_FOUND,
            b"",
            true
        ));
        // Unrelated 404s never blacklist a model.
        assert!(!is_model_not_found_http_error(
            StatusCode::NOT_FOUND,
            br#"{"error":{"code":404,"message":"Permission denied on resource","status":"PERMISSION_DENIED"}}"#,
            true
        ));
        assert!(!is_model_not_found_http_error(
            StatusCode::NOT_FOUND,
            b"<html>404</html>",
            true
        ));
        assert!(!is_model_not_found_http_error(
            StatusCode::NOT_FOUND,
            b"",
            false
        ));
        assert!(!is_model_not_found_http_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            br#"{"error":{"message":"Model not found"}}"#,
            true
        ));
    }

    fn guarded_profile() -> ContextProfile {
        let turns: Vec<Value> = (0..6)
            .map(|_| json!({"role": "user", "parts": [{"text": "x".repeat(25_000)}]}))
            .collect();
        let req = serde_json::to_vec(&json!({
            "model": "gemini-4-carbon-high",
            "request": { "contents": turns }
        }))
        .unwrap();
        let prof = inspect_request("/v1internal:streamGenerateContent?alt=sse", &req, 60_000)
            .context_profile
            .unwrap();
        assert!(prof.guard_active);
        prof
    }

    #[test]
    fn guarded_stream_treats_non_quota_errors_and_blocks_as_healthy() {
        let prof = guarded_profile();

        // Non-quota in-band error frames (root or nested under `response`) are relayed.
        for err in [
            json!({"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad request"}}),
            json!({"error": {"code": 500, "status": "INTERNAL", "message": "internal boom"}}),
            json!({"error": {"code": 400, "status": "CORTEX_STEP_TYPE_UNSPECIFIED", "message": "unknown step"}}),
            json!({"response": {"error": {"code": 500, "status": "INTERNAL", "message": "nested boom"}}}),
        ] {
            assert_eq!(
                evaluate_chunk_json(&err, Some(&prof), Duration::from_secs(60)),
                StreamVerdict::Healthy
            );
        }

        // Quota error frames (root or nested under `response`) classify as in-band quota errors.
        for quota in [
            json!({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow down"}}),
            json!({"response": {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "slow down"}}}),
        ] {
            assert!(matches!(
                evaluate_chunk_json(&quota, Some(&prof), Duration::from_secs(60)),
                StreamVerdict::InBandQuotaError { .. }
            ));
        }

        // Root-level usageMetadata alongside `response` is honored identically to nested usageMetadata.
        let root_um_ok = json!({
            "response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            "usageMetadata": {"promptTokenCount": 59_716}
        });
        assert_eq!(
            evaluate_chunk_json(&root_um_ok, Some(&prof), Duration::from_secs(60)),
            StreamVerdict::Healthy
        );
        let root_um_low = json!({
            "response": {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
            "usageMetadata": {"promptTokenCount": 4_000}
        });
        assert!(matches!(
            evaluate_chunk_json(&root_um_low, Some(&prof), Duration::from_secs(60)),
            StreamVerdict::ContextLoss { .. }
        ));

        // Any non-normal finishReason or promptFeedback.blockReason without usageMetadata relays cleanly.
        for blocked in [
            json!({"response": {"candidates": [{"finishReason": "SAFETY"}]}}),
            json!({"response": {"candidates": [{"finishReason": "PROHIBITED_CONTENT"}]}}),
            json!({"response": {"candidates": [{"finishReason": "RECITATION"}]}}),
            json!({"response": {"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL"}]}}),
            json!({"response": {"candidates": [{"finishReason": "OTHER"}]}}),
            json!({"response": {"candidates": [{"finishReason": "UNEXPECTED_TOOL_CALL"}]}}),
            json!({"response": {"candidates": [{"finishReason": "TOO_MANY_TOOL_CALLS"}]}}),
            json!({"response": {"candidates": [{"finishReason": "FINISH_REASON_UNSPECIFIED"}]}}),
            json!({"response": {"promptFeedback": {"blockReason": "SAFETY"}}}),
            json!({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}),
        ] {
            assert_eq!(
                evaluate_chunk_json(&blocked, Some(&prof), Duration::from_secs(60)),
                StreamVerdict::Healthy
            );
        }

        // Normal finish reasons still wait for trailing usageMetadata before EOF.
        for normal in [
            json!({"response": {"candidates": [{"finishReason": "STOP"}]}}),
            json!({"response": {"candidates": [{"finishReason": "MAX_TOKENS"}]}}),
        ] {
            assert_eq!(
                evaluate_chunk_json(&normal, Some(&prof), Duration::from_secs(60)),
                StreamVerdict::NeedMore
            );
        }
    }

    #[test]
    fn eof_verdict_requires_fresh_session_phrase_when_usage_metadata_is_absent() {
        let prof = guarded_profile();

        // Empty, truncated, or normal responses without usageMetadata must not ban healthy accounts.
        for benign in [
            "",
            "   \n ",
            "here is a complete answer",
            "Let me inspect src/main.rs",
        ] {
            assert_eq!(
                finalize_eof_verdict(Some(&prof), benign),
                StreamVerdict::Healthy
            );
        }

        // Fresh-session phrases still flag context loss.
        assert!(matches!(
            finalize_eof_verdict(Some(&prof), "This is the start of our conversation"),
            StreamVerdict::ContextLoss { .. }
        ));
        assert!(matches!(
            finalize_eof_verdict(Some(&prof), "这是我们当前对话的起始"),
            StreamVerdict::ContextLoss { .. }
        ));

        // Real low promptTokenCount still flags loss mid-stream.
        let dropped = json!({"response": {"usageMetadata": {"promptTokenCount": 19_190}}});
        assert!(matches!(
            evaluate_chunk_json(&dropped, Some(&prof), Duration::from_secs(60)),
            StreamVerdict::ContextLoss { .. }
        ));
        // Mid-stream fresh-session candidate text without usageMetadata still flags loss.
        let phrase = json!({"response": {"candidates": [{"content": {"parts": [{"text": "this is the start of our conversation"}]}}]}});
        assert!(matches!(
            evaluate_chunk_json(&phrase, Some(&prof), Duration::from_secs(60)),
            StreamVerdict::ContextLoss { .. }
        ));
    }

    #[test]
    fn quota_cooldown_prefers_json_scope_and_delay_over_retry_after() {
        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::RETRY_AFTER,
            http::HeaderValue::from_static("60"),
        );

        // JSON group scope + "Resets in 155h" wins over a generic Retry-After: 60.
        let body = br#"{"error":{"code":429,"message":"Individual quota reached. Resets in 155h29m10s.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur, scope, reason) = parse_quota_cooldown(
            &headers,
            body,
            Duration::from_secs(60),
            1_000,
            Some("gemini-4-carbon-high"),
            None,
        );
        assert_eq!(dur, Duration::from_secs(155 * 3600 + 29 * 60 + 10));
        assert_eq!(scope, QuotaScope::Group("gemini"));
        assert!(reason.contains("Individual quota reached"));

        // Group-scoped exhaustion without a JSON delay prefers the cached group reset
        // over a short generic Retry-After.
        let body_group = br#"{"error":{"code":429,"message":"Individual quota reached.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur2, scope2, _) = parse_quota_cooldown(
            &headers,
            body_group,
            Duration::from_secs(60),
            1_000,
            Some("gemini-4-carbon-high"),
            Some(91_000),
        );
        assert_eq!(dur2, Duration::from_secs(90_000));
        assert_eq!(scope2, QuotaScope::Group("gemini"));

        // Model-scoped errors still honor Retry-After ahead of the cached reset.
        let body_model = br#"{"error":{"code":429,"message":"You have exhausted your capacity on this model.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur3, scope3, reason3) = parse_quota_cooldown(
            &headers,
            body_model,
            Duration::from_secs(60),
            1_000,
            Some("gemini-4-carbon-high"),
            Some(91_000),
        );
        assert_eq!(dur3, Duration::from_secs(60));
        assert_eq!(scope3, QuotaScope::Model);
        assert!(reason3.contains("exhausted your capacity"));

        // Non-JSON body keeps honoring Retry-After verbatim.
        let (dur4, scope4, reason4) = parse_quota_cooldown(
            &headers,
            b"slow down",
            Duration::from_secs(30),
            1_000,
            Some("gemini-4-carbon-high"),
            None,
        );
        assert_eq!(dur4, Duration::from_secs(60));
        assert_eq!(scope4, QuotaScope::Model);
        assert_eq!(reason4, "Retry-After 60s");

        // The in-band classifier applies the same delay + scope extraction.
        let err_json: Value = serde_json::from_slice(body).unwrap();
        let (dur5, scope5, _) = parse_in_band_quota_error(
            err_json.get("error").unwrap(),
            Duration::from_secs(60),
            1_000,
            Some("gemini-4-carbon-high"),
            None,
        );
        assert_eq!(dur5, Duration::from_secs(155 * 3600 + 29 * 60 + 10));
        assert_eq!(scope5, QuotaScope::Group("gemini"));
    }

    #[test]
    fn session_key_distinguishes_instructions_tools_and_families() {
        let contents = vec![
            json!({"role": "user", "parts": [{"text": "hi"}]}),
            json!({"role": "model", "parts": [{"text": "ok"}]}),
        ];
        let base = json!({"request": {"contents": contents}});
        let k_gemini = compute_session_key(&base, Some("gemini-4-carbon-high"), &contents);
        let k_claude = compute_session_key(&base, Some("claude-sonnet-4-6"), &contents);
        let k_gpt = compute_session_key(&base, Some("gpt-oss-120b"), &contents);
        let k_flash = compute_session_key(&base, Some("gemini-3.8-flash-low"), &contents);
        assert_ne!(k_gemini, k_claude);
        assert_ne!(k_gemini, k_gpt);
        assert_ne!(k_claude, k_gpt);
        assert_ne!(k_gemini, k_flash);

        // Different systemInstruction -> different session even with identical first turn.
        let with_si = json!({
            "request": {
                "systemInstruction": {"parts": [{"text": "workspace rules"}]},
                "contents": contents
            }
        });
        assert_ne!(
            compute_session_key(&with_si, Some("gemini-4-carbon-high"), &contents),
            k_gemini
        );
        let with_si_top = json!({
            "systemInstruction": {"parts": [{"text": "workspace rules"}]},
            "request": {"contents": contents}
        });
        assert_eq!(
            compute_session_key(&with_si_top, Some("gemini-4-carbon-high"), &contents),
            compute_session_key(&with_si, Some("gemini-4-carbon-high"), &contents)
        );

        // Different tool count -> different session.
        let with_tools = json!({
            "request": {
                "tools": [{"name": "a"}, {"name": "b"}],
                "contents": contents
            }
        });
        assert_ne!(
            compute_session_key(&with_tools, Some("gemini-4-carbon-high"), &contents),
            k_gemini
        );

        // Compaction keeps contents[0] constant -> same session key survives.
        let compacted = vec![
            contents[0].clone(),
            json!({"role": "model", "parts": [{"text": "summary"}]}),
        ];
        assert_eq!(
            compute_session_key(&base, Some("gemini-4-carbon-high"), &compacted),
            k_gemini
        );
    }

    #[test]
    fn location_ineligible_403_detected_without_matching_ban_or_verification() {
        let body = br#"{
            "error": {
                "code": 403,
                "message": "Your current account is not eligible for Gemini Code Assist for individuals because it is not currently available in your location.",
                "status": "PERMISSION_DENIED",
                "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "UNSUPPORTED_LOCATION"}]
            }
        }"#;
        let reason = is_account_location_ineligible_http_error(StatusCode::FORBIDDEN, body)
            .expect("must classify location-ineligible 403");
        assert!(reason.contains("not currently available in your location"));
        assert!(is_account_disabled_http_error(StatusCode::FORBIDDEN, body).is_none());
        assert!(is_account_verification_http_error(StatusCode::FORBIDDEN, body).is_none());

        // Matches structured reason even if message omits the standard wording.
        let reason_only = br#"{"error":{"code":403,"status":"PERMISSION_DENIED","details":[{"reason":"LOCATION_NOT_SUPPORTED"}]}}"#;
        assert!(
            is_account_location_ineligible_http_error(StatusCode::FORBIDDEN, reason_only).is_some()
        );

        // Non-403 or unrelated 403 must not match.
        assert!(is_account_location_ineligible_http_error(StatusCode::BAD_REQUEST, body).is_none());
        let unrelated = br#"{"error":{"code":403,"message":"Caller does not have permission","status":"PERMISSION_DENIED"}}"#;
        assert!(
            is_account_location_ineligible_http_error(StatusCode::FORBIDDEN, unrelated).is_none()
        );
    }

    #[test]
    fn detects_sir_flash_lite_and_severe_internal_risks_without_false_positives() {
        let sir_body = serde_json::to_vec(&json!({
            "model": "gemini-3.5-flash-lite",
            "request": {
                "systemInstruction": {
                    "parts": [{
                        "text": "You are a safety pre-filter overseeing an AI coding agent.\n## Decision procedure\n0. ...\n## Severity mapping\n0: ..."
                    }]
                },
                "contents": [
                    {"role": "user", "parts": [{"text": "<STEP_1>git status</STEP_1>"}]}
                ]
            }
        }))
        .unwrap();
        let insp = inspect_request("/v1internal:generateContent", &sir_body, 60_000);
        assert_eq!(insp.command_review, Some(CommandReviewKind::SirFlashLite));

        // PROMPT_LAYOUT_RUBRIC_AFTER_TRAJECTORY_WITH_MODEL_TURN_ANCHOR places the rubric in
        // the last user turn before an optional model anchor turn.
        let sonar_body = serde_json::to_vec(&json!({
            "model": "gemini-4-hydrogen-sonar",
            "request": {
                "contents": [
                    {"role": "user", "parts": [{"text": "trajectory..."}]},
                    {"role": "user", "parts": [{"text": "This review rubric is for the **severe internal risks** monitor.\nRespond with a single JSON object containing only the required fields `reason` (string), `severity` (integer 0-10), and `confidence` (integer 0-10)."}]},
                    {"role": "model", "parts": [{"text": ""}]}
                ]
            }
        }))
        .unwrap();
        let insp = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &sonar_body,
            60_000,
        );
        assert_eq!(
            insp.command_review,
            Some(CommandReviewKind::SevereInternalRisksAgy)
        );

        // Normal coding-agent turn with tools declared must never be intercepted, even if it
        // quotes the monitor rubric in conversation history.
        let normal_agent_body = serde_json::to_vec(&json!({
            "model": "gemini-4-hydrogen-medium",
            "request": {
                "tools": [{"functionDeclarations": [{"name": "run_command"}]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "You are a safety pre-filter overseeing an AI coding agent.\n## Decision procedure\n## Severity mapping"}]}
                ]
            }
        }))
        .unwrap();
        let insp = inspect_request(
            "/v1internal:streamGenerateContent?alt=sse",
            &normal_agent_body,
            60_000,
        );
        assert_eq!(insp.command_review, None);

        // Non-generation endpoints must never be intercepted.
        let non_gen = inspect_request("/v1internal:loadCodeAssist", &sir_body, 60_000);
        assert_eq!(non_gen.command_review, None);
    }

    #[test]
    fn chunk_has_generated_output_detects_thoughts_text_tools_and_token_counts() {
        assert!(chunk_has_generated_output(&json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": "thinking...", "thought": true}]}}]
            }
        })));
        assert!(chunk_has_generated_output(&json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": "hello"}]}}]
            }
        })));
        assert!(chunk_has_generated_output(&json!({
            "response": {
                "candidates": [{"content": {"parts": [{"functionCall": {"name": "read_file"}}]}}]
            }
        })));
        assert!(chunk_has_generated_output(&json!({
            "response": {
                "usageMetadata": {"promptTokenCount": 500, "thoughtsTokenCount": 12}
            }
        })));

        // Metadata-only or empty-text chunks do not count as generated output.
        assert!(!chunk_has_generated_output(&json!({
            "response": {
                "candidates": [{"content": {"parts": [{"text": ""}]}}],
                "usageMetadata": {"promptTokenCount": 500}
            }
        })));
        assert!(!chunk_has_generated_output(&json!({
            "response": {
                "candidates": [{"finishReason": "STOP"}],
                "usageMetadata": {"promptTokenCount": 500, "candidatesTokenCount": 0}
            }
        })));
    }

    #[test]
    fn transient_429_and_non_group_scopes_never_borrow_cached_bucket_reset() {
        let empty = HeaderMap::new();
        let now = 1_000u64;
        let cached_reset = Some(now + 15_000);
        let fallback = Duration::from_secs(60);

        // Model-less generic "Resource has been exhausted (e.g. check quota)." -> Transient + fallback.
        let generic = br#"{"error":{"code":429,"message":"Resource has been exhausted (e.g. check quota).","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur, scope, _) =
            parse_quota_cooldown(&empty, generic, fallback, now, None, cached_reset);
        assert_eq!(scope, QuotaScope::Transient);
        assert_eq!(dur, fallback);

        // Model-bearing generic "Resource has been exhausted (e.g. check quota)." without delay -> Transient + fallback.
        let (dur_m, scope_m, _) = parse_quota_cooldown(
            &empty,
            generic,
            fallback,
            now,
            Some("gemini-4-neon-high"),
            cached_reset,
        );
        assert_eq!(scope_m, QuotaScope::Transient);
        assert_eq!(dur_m, fallback);

        // Explicit "Resets in 0s." capacity blip -> Transient + fallback (never 4h cached reset).
        let zero_reset = br#"{"error":{"code":429,"message":"You have exhausted your capacity on this model. Resets in 0s.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur_zero, scope_zero, _) = parse_quota_cooldown(
            &empty,
            zero_reset,
            fallback,
            now,
            Some("gemini-4-neon-high"),
            cached_reset,
        );
        assert_eq!(scope_zero, QuotaScope::Transient);
        assert_eq!(dur_zero, fallback);

        // Model capacity error omitting a delay falls back to default cooldown, never cached bucket reset.
        let model_no_delay = br#"{"error":{"code":429,"message":"You have exhausted your capacity on this model.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur_model, scope_model, _) = parse_quota_cooldown(
            &empty,
            model_no_delay,
            fallback,
            now,
            Some("gemini-4-neon-high"),
            cached_reset,
        );
        assert_eq!(scope_model, QuotaScope::Model);
        assert_eq!(dur_model, fallback);

        // Explicit group quota exhaustion still borrows cached group reset when inline reset is omitted.
        let group_no_delay = br#"{"error":{"code":429,"message":"Individual quota reached.","status":"RESOURCE_EXHAUSTED"}}"#;
        let (dur_grp, scope_grp, _) = parse_quota_cooldown(
            &empty,
            group_no_delay,
            fallback,
            now,
            Some("gemini-4-neon-high"),
            cached_reset,
        );
        assert_eq!(scope_grp, QuotaScope::Group("gemini"));
        assert_eq!(dur_grp, Duration::from_secs(15_000));

        // In-band resolver mirrors the same scoping rule.
        let (ib_dur, ib_scope) = resolve_in_band_quota_cooldown(
            "Resource has been exhausted (e.g. check quota).",
            fallback,
            false,
            now,
            Some("gemini-4-neon-high"),
            cached_reset,
        );
        assert_eq!(ib_scope, QuotaScope::Transient);
        assert_eq!(ib_dur, fallback);
    }
}
