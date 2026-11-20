use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use thiserror::Error;

/// Errors returned by the proxy runtime, OAuth flow, and account store.
#[derive(Debug, Error)]
pub enum ProxyError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP client error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("HTTP header/URI error: {0}")]
    InvalidHttp(String),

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
            Self::Io(_) | Self::Json(_) | Self::Http(_) | Self::OAuth(_) => {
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
