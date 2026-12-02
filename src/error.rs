use std::error::Error as StdError;
use std::fmt::Write as _;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use thiserror::Error;

/// Formats a `reqwest::Error` with its full `StdError::source()` chain so
/// outer `Display` messages (`"error sending request for url (...)"`) retain
/// the underlying timeout or I/O cause.
pub(crate) fn format_reqwest_error(err: &reqwest::Error) -> String {
    let mut out = err.to_string();
    let mut cur = err.source();
    while let Some(src) = cur {
        let msg = src.to_string();
        if !msg.is_empty() && !out.contains(&msg) {
            let _ = write!(out, ": {msg}");
        }
        cur = src.source();
    }
    if err.is_timeout() && !out.to_ascii_lowercase().contains("timed out") {
        out.push_str(": operation timed out");
    }
    out
}

/// Errors returned by the proxy runtime, OAuth flow, and account store.
#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP client error: {}", format_reqwest_error(.0))]
    Http(#[from] reqwest::Error),

    #[error("HTTP header/URI error: {0}")]
    InvalidHttp(String),

    #[error("{0}")]
    Control(String),

    #[error("OAuth error: {0}")]
    OAuth(String),

    #[error("account not found: {0}")]
    AccountNotFound(String),

    #[error("no available accounts ({0})")]
    NoAvailableAccounts(String),

    #[error("upstream stream ended unexpectedly without valid response")]
    BrokenUpstreamStream,
}

impl ProxyError {
    /// Converts the error into an HTTP status code and Google-compatible JSON error body.
    pub fn status_and_json(&self) -> (StatusCode, serde_json::Value) {
        let (status, grpc_status) = match self {
            Self::NoAvailableAccounts(_) => (StatusCode::SERVICE_UNAVAILABLE, "UNAVAILABLE"),
            Self::BrokenUpstreamStream => (StatusCode::BAD_GATEWAY, "UNAVAILABLE"),
            Self::InvalidHttp(_) => (StatusCode::BAD_REQUEST, "INVALID_ARGUMENT"),
            Self::AccountNotFound(_) => (StatusCode::NOT_FOUND, "NOT_FOUND"),
            Self::Io(_) | Self::Json(_) | Self::Http(_) | Self::Control(_) | Self::OAuth(_) => {
                (StatusCode::BAD_GATEWAY, "INTERNAL")
            }
        };
        let body = json!({
            "error": {
                "code": status.as_u16(),
                "message": self.to_string(),
                "status": grpc_status,
            }
        });
        (status, body)
    }
}

impl IntoResponse for ProxyError {
    fn into_response(self) -> Response {
        let (status, body) = self.status_and_json();
        (status, axum::Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use tokio::net::TcpListener;

    use super::*;

    #[tokio::test]
    async fn http_error_formats_timeout_source_chain() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hold = tokio::spawn(async move {
            let (_sock, _) = listener.accept().await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
        });

        let err = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{addr}/_proxy/accounts/test"))
            .timeout(Duration::from_millis(40))
            .send()
            .await
            .unwrap_err();
        let proxy_err = ProxyError::from(err);
        let msg = proxy_err.to_string().to_ascii_lowercase();
        assert!(
            msg.contains("timed out"),
            "expected timeout cause in formatted ProxyError::Http, got: {msg}"
        );
        hold.abort();
    }
}
