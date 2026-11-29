use std::borrow::Cow;
use std::fmt;

use bytes::Bytes;
use http::{HeaderMap, HeaderName, HeaderValue, header};
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::value::RawValue;

use crate::config::DEFAULT_PROJECT_ID;

const HOP_BY_HOP_REQ: &[&str] = &[
    "host",
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "accept-encoding",
    "authorization",
];

const HOP_BY_HOP_RESP: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-encoding",
    "content-length",
];

/// Collects extra hop-by-hop header names declared by `Connection` tokens (RFC 9110 §7.6.1).
fn connection_declared_hop_headers(src: &HeaderMap) -> Vec<String> {
    let mut out = Vec::new();
    for val in src.get_all(header::CONNECTION) {
        let Ok(s) = val.to_str() else {
            continue;
        };
        for token in s.split(',') {
            let token = token.trim();
            if !token.is_empty() {
                out.push(token.to_ascii_lowercase());
            }
        }
    }
    out
}

/// Copies incoming headers verbatim except hop-by-hop headers, replacing `Authorization`.
pub fn filter_request_headers(src: &HeaderMap, access_token: &str) -> HeaderMap {
    let dynamic_hop = connection_declared_hop_headers(src);
    let mut out = HeaderMap::with_capacity(src.len() + 1);
    for (name, val) in src {
        if HOP_BY_HOP_REQ
            .iter()
            .any(|skip| name.as_str().eq_ignore_ascii_case(skip))
            || dynamic_hop
                .iter()
                .any(|skip| name.as_str().eq_ignore_ascii_case(skip))
        {
            continue;
        }
        out.append(name.clone(), val.clone());
    }
    if let Ok(auth) = HeaderValue::from_str(&format!("Bearer {access_token}")) {
        out.insert(header::AUTHORIZATION, auth);
    }
    out
}

/// Copies upstream response headers except hop-by-hop and transport-decoding headers.
pub fn filter_response_headers(src: &HeaderMap) -> HeaderMap {
    let dynamic_hop = connection_declared_hop_headers(src);
    let mut out = HeaderMap::with_capacity(src.len());
    for (name, val) in src {
        if HOP_BY_HOP_RESP
            .iter()
            .any(|skip| name.as_str().eq_ignore_ascii_case(skip))
            || dynamic_hop
                .iter()
                .any(|skip| name.as_str().eq_ignore_ascii_case(skip))
        {
            continue;
        }
        out.append(name.clone(), val.clone());
    }
    out
}

/// Preserves top-level JSON key order while keeping nested values as raw slices.
struct OrderedTopLevel<'a>(Vec<(String, &'a RawValue)>);

impl<'de: 'a, 'a> serde::Deserialize<'de> for OrderedTopLevel<'a> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct MapVisitor;
        impl<'de> Visitor<'de> for MapVisitor {
            type Value = OrderedTopLevel<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut entries = Vec::with_capacity(map.size_hint().unwrap_or(8));
                while let Some((k, v)) = map.next_entry::<String, &'de RawValue>()? {
                    entries.push((k, v));
                }
                Ok(OrderedTopLevel(entries))
            }
        }
        deserializer.deserialize_map(MapVisitor)
    }
}

/// Replays `raw_body` byte-for-byte unless top-level `"project"` differs from `target_project`.
pub fn prepare_body_for_account<'a>(raw_body: &'a Bytes, target_project: &str) -> Cow<'a, Bytes> {
    let trimmed = raw_body.trim_ascii_start();
    if !trimmed.starts_with(b"{") || !raw_body.windows(9).any(|w| w == b"\"project\"") {
        return Cow::Borrowed(raw_body);
    }

    let Ok(OrderedTopLevel(entries)) = serde_json::from_slice::<OrderedTopLevel<'_>>(raw_body)
    else {
        return Cow::Borrowed(raw_body);
    };

    let Some(pos) = entries.iter().position(|(k, _)| k == "project") else {
        return Cow::Borrowed(raw_body);
    };

    let Ok(current_project) = serde_json::from_str::<String>(entries[pos].1.get()) else {
        return Cow::Borrowed(raw_body);
    };

    if current_project == target_project {
        return Cow::Borrowed(raw_body);
    }

    let Ok(replacement) = serde_json::to_string(target_project) else {
        return Cow::Borrowed(raw_body);
    };

    let mut out = Vec::with_capacity(raw_body.len() + target_project.len());
    out.push(b'{');
    for (idx, (key, raw_val)) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(b',');
        }
        let Ok(encoded_key) = serde_json::to_string(key) else {
            return Cow::Borrowed(raw_body);
        };
        out.extend_from_slice(encoded_key.as_bytes());
        out.push(b':');
        if idx == pos {
            out.extend_from_slice(replacement.as_bytes());
        } else {
            out.extend_from_slice(raw_val.get().as_bytes());
        }
    }
    out.push(b'}');
    Cow::Owned(Bytes::from(out))
}

/// Extracts `cloudaicompanionProject` from a `loadCodeAssist` JSON response.
pub fn extract_project_from_load_code_assist(body: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    let field = val.get("cloudaicompanionProject")?;
    if let Some(s) = field.as_str() {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    if let Some(id) = field.get("id").and_then(|v| v.as_str()) {
        let trimmed = id.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    Some(DEFAULT_PROJECT_ID.to_owned())
}

/// Extracts the effective tier from a `loadCodeAssist` JSON response — used to detect
/// plan changes that invalidate the captured `available_models` catalog.
///
/// Upstream reports `currentTier: {"id": "free-tier"}` for every consumer account while
/// carrying the real subscription in `paidTier` (`g1-pro-tier`, `g1-ultra-tier`), so the
/// two are combined deterministically as `"{current}+{paid}"` (e.g. `"free-tier+g1-pro-tier"`).
/// Each tier resolves `id` first, falling back to `name`, trimmed and non-empty.
pub fn extract_current_tier_from_load_code_assist(body: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    let tier_label = |key: &str| -> Option<String> {
        let tier = val.get(key)?;
        for field in ["id", "name"] {
            if let Some(s) = tier.get(field).and_then(|v| v.as_str()) {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
        None
    };
    match (tier_label("currentTier"), tier_label("paidTier")) {
        (Some(current), Some(paid)) => Some(format!("{current}+{paid}")),
        (Some(current), None) => Some(current),
        (None, Some(paid)) => Some(format!("+{paid}")),
        (None, None) => None,
    }
}

/// Extracts a transient location-ineligibility notice from a `loadCodeAssist` JSON response.
pub fn extract_location_ineligible_from_load_code_assist(body: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    if val.get("currentTier").is_some_and(|v| !v.is_null()) {
        return None;
    }
    let ineligible = val.get("ineligibleTiers")?.as_array()?;
    for tier in ineligible {
        let code = tier
            .get("reasonCode")
            .or_else(|| tier.get("reason_code"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        let msg = tier
            .get("reasonMessage")
            .or_else(|| tier.get("validationMessage"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        if crate::detector::is_location_ineligible_text(code, msg) {
            return Some(if !msg.is_empty() {
                msg.to_owned()
            } else {
                code.to_owned()
            });
        }
    }
    None
}

/// Extracts an Antigravity eligibility / browser-verification notice from a `loadCodeAssist` JSON response.
pub fn extract_verification_required_from_load_code_assist(body: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    if val.get("currentTier").is_some_and(|v| !v.is_null()) {
        return None;
    }
    let ineligible = val.get("ineligibleTiers")?.as_array()?;
    for tier in ineligible {
        let url = tier
            .get("validationUrl")
            .or_else(|| tier.get("validation_url"))
            .and_then(|v| v.as_str())
            .and_then(crate::detector::extract_first_https_url);
        let code = tier
            .get("reasonCode")
            .or_else(|| tier.get("reason_code"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        let msg = tier
            .get("validationMessage")
            .or_else(|| tier.get("reasonMessage"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        if let Some(u) = url {
            return Some(format!("verify in browser: {u}"));
        }
        if crate::detector::is_location_ineligible_text(code, msg) {
            continue;
        }
        let lower = msg.to_lowercase();
        if lower.contains("verify") || lower.contains("eligible") {
            return Some(msg.to_owned());
        }
    }
    None
}

/// Normalizes a header name if valid, otherwise returns None.
pub fn parse_header_name(name: &str) -> Option<HeaderName> {
    HeaderName::from_bytes(name.as_bytes()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchanged_project_returns_borrowed_exact_bytes() {
        let raw = Bytes::from_static(
            br#"{"project": "aicode-consumers", "model": "gemini-4-carbon-high", "request": {"b": 1, "a": 2.0}}"#,
        );
        let prepared = prepare_body_for_account(&raw, "aicode-consumers");
        assert!(matches!(prepared, Cow::Borrowed(_)));
        assert_eq!(prepared.as_ref(), &raw);
    }

    #[test]
    fn changed_project_preserves_nested_raw_bytes_and_top_level_order() {
        let raw = Bytes::from_static(
            br#"{"model":"gemini-4","project":"proj-a","request":{"z":1.00,"a":2}}"#,
        );
        let prepared = prepare_body_for_account(&raw, "proj-b");
        assert_eq!(
            std::str::from_utf8(&prepared).unwrap(),
            r#"{"model":"gemini-4","project":"proj-b","request":{"z":1.00,"a":2}}"#
        );
    }

    #[test]
    fn extract_tier_combines_current_and_paid_tiers() {
        // Free accounts report only currentTier.
        assert_eq!(
            extract_current_tier_from_load_code_assist(br#"{"currentTier":{"id":"free-tier"}}"#),
            Some("free-tier".to_owned())
        );
        // Pro / Ultra report currentTier=free-tier plus the real subscription in paidTier.
        assert_eq!(
            extract_current_tier_from_load_code_assist(
                br#"{"currentTier":{"id":"free-tier"},"paidTier":{"id":"g1-pro-tier","name":"Google AI Pro"}}"#
            ),
            Some("free-tier+g1-pro-tier".to_owned())
        );
        assert_eq!(
            extract_current_tier_from_load_code_assist(
                br#"{"currentTier":{"id":"free-tier"},"paidTier":{"id":"g1-ultra-tier","name":"Google AI Ultra"}}"#
            ),
            Some("free-tier+g1-ultra-tier".to_owned())
        );
        // Falls back to `name` when `id` is missing, and tolerates paidTier alone.
        assert_eq!(
            extract_current_tier_from_load_code_assist(
                br#"{"currentTier":{"name":"standard-tier"}}"#
            ),
            Some("standard-tier".to_owned())
        );
        assert_eq!(
            extract_current_tier_from_load_code_assist(br#"{"paidTier":{"id":"g1-pro-tier"}}"#),
            Some("+g1-pro-tier".to_owned())
        );
        assert_eq!(
            extract_current_tier_from_load_code_assist(br#"{"cloudaicompanionProject":"p"}"#),
            None
        );
    }

    #[test]
    fn connection_tokens_strip_dynamic_hop_by_hop_headers() {
        let mut req = HeaderMap::new();
        req.insert(
            header::CONNECTION,
            HeaderValue::from_static("keep-alive, x-custom-hop"),
        );
        req.append(header::CONNECTION, HeaderValue::from_static("X-Second-Hop"));
        req.insert("x-custom-hop", HeaderValue::from_static("a"));
        req.insert("x-second-hop", HeaderValue::from_static("b"));
        req.insert("x-normal", HeaderValue::from_static("keep"));
        req.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer stale"),
        );
        let out = filter_request_headers(&req, "fresh-token");
        assert!(!out.contains_key("x-custom-hop"));
        assert!(!out.contains_key("x-second-hop"));
        assert!(!out.contains_key(header::CONNECTION));
        assert_eq!(out.get("x-normal").unwrap(), "keep");
        // The freshly inserted Authorization is never stripped.
        assert_eq!(
            out.get(header::AUTHORIZATION).unwrap(),
            "Bearer fresh-token"
        );

        let mut resp = HeaderMap::new();
        resp.insert(header::CONNECTION, HeaderValue::from_static("X-Hop-Resp"));
        resp.insert("x-hop-resp", HeaderValue::from_static("gone"));
        resp.insert("x-keep", HeaderValue::from_static("ok"));
        let out = filter_response_headers(&resp);
        assert!(!out.contains_key("x-hop-resp"));
        assert_eq!(out.get("x-keep").unwrap(), "ok");
    }

    #[test]
    fn extract_project_handles_string_object_and_missing() {
        assert_eq!(
            extract_project_from_load_code_assist(br#"{"cloudaicompanionProject":"gen-lang-1"}"#),
            Some("gen-lang-1".to_owned())
        );
        assert_eq!(
            extract_project_from_load_code_assist(
                br#"{"cloudaicompanionProject":{"id":"gen-lang-2"}}"#
            ),
            Some("gen-lang-2".to_owned())
        );
        assert_eq!(
            extract_project_from_load_code_assist(br#"{"currentTier":{"id":"free-tier"}}"#),
            None
        );
    }

    #[test]
    fn extract_verification_handles_ineligible_and_active_tiers() {
        assert_eq!(
            extract_verification_required_from_load_code_assist(
                br#"{"ineligibleTiers":[{"reasonCode":"INELIGIBLE","reasonMessage":"Verify your account","validationUrl":"https://accounts.google.com/v3/signin/continue?plt=123"}]}"#
            ),
            Some("verify in browser: https://accounts.google.com/v3/signin/continue?plt=123".to_owned())
        );
        assert_eq!(
            extract_verification_required_from_load_code_assist(
                br#"{"currentTier":{"id":"free-tier"},"ineligibleTiers":[{"validationUrl":"https://ignored"}]}"#
            ),
            None
        );
    }

    #[test]
    fn extract_location_ineligible_does_not_trigger_verification_required() {
        let body = br#"{"ineligibleTiers":[{"reasonCode":"UNSUPPORTED_LOCATION","reasonMessage":"Your current account is not eligible for Gemini Code Assist for individuals because it is not currently available in your location."}]}"#;
        let loc = extract_location_ineligible_from_load_code_assist(body)
            .expect("must extract location ineligibility");
        assert!(loc.contains("not currently available in your location"));
        assert_eq!(
            extract_verification_required_from_load_code_assist(body),
            None
        );

        // Ignored once `currentTier` is populated.
        let active = br#"{"currentTier":{"id":"free-tier"},"ineligibleTiers":[{"reasonCode":"UNSUPPORTED_LOCATION","reasonMessage":"not currently available in your location"}]}"#;
        assert_eq!(
            extract_location_ineligible_from_load_code_assist(active),
            None
        );
    }
}
