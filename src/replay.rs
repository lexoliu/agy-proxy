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

/// Copies incoming headers verbatim except hop-by-hop headers, replacing `Authorization`.
pub fn filter_request_headers(src: &HeaderMap, access_token: &str) -> HeaderMap {
    let mut out = HeaderMap::with_capacity(src.len() + 1);
    for (name, val) in src {
        if HOP_BY_HOP_REQ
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
    let mut out = HeaderMap::with_capacity(src.len());
    for (name, val) in src {
        if HOP_BY_HOP_RESP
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

/// Extracts the tier id (`currentTier.id`, falling back to `currentTier.name`) from a
/// `loadCodeAssist` JSON response — used to detect plan changes that invalidate the
/// captured `available_models` catalog.
pub fn extract_current_tier_from_load_code_assist(body: &[u8]) -> Option<String> {
    let val: serde_json::Value = serde_json::from_slice(body).ok()?;
    let tier = val.get("currentTier")?;
    for key in ["id", "name"] {
        if let Some(s) = tier.get(key).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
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
        let msg = tier
            .get("validationMessage")
            .or_else(|| tier.get("reasonMessage"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .trim();
        if let Some(u) = url {
            return Some(format!("verify in browser: {u}"));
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
}
