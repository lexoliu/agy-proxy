use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::Duration;

use axum::Router;
use axum::extract::{Query, State};
use axum::response::Html;
use axum::routing::get;
use serde::Deserialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::{Mutex, oneshot};
use url::Url;
use uuid::Uuid;

use crate::config::{
    DEFAULT_OAUTH_SCOPES, DEFAULT_PROJECT_ID, GOOGLE_AUTH_URL, GOOGLE_TOKEN_URL,
    GOOGLE_USERINFO_URL,
};
use crate::error::ProxyError;
use crate::store::{AccountRecord, UsageTotals, now_unix};

#[derive(Debug, Deserialize)]
struct CallbackQuery {
    code: Option<String>,
    state: Option<String>,
    error: Option<String>,
}

type CallbackSender = std::sync::Arc<Mutex<Option<oneshot::Sender<Result<String, String>>>>>;

#[derive(Clone)]
struct CallbackState {
    expected_state: String,
    tx: CallbackSender,
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    access_token: String,
    expires_in: u64,
    #[serde(default)]
    refresh_token: Option<String>,
}

#[derive(Debug, Deserialize)]
struct UserInfoResponse {
    email: Option<String>,
}

/// Runs an interactive Google OAuth2 Desktop/Loopback login flow.
pub async fn login_interactive(
    http: &reqwest::Client,
    client_id: &str,
    client_secret: &str,
    label: Option<String>,
    no_browser: bool,
) -> Result<AccountRecord, ProxyError> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr: SocketAddr = listener.local_addr()?;
    let redirect_uri = format!("http://127.0.0.1:{}/oauth2callback", addr.port());
    let state = Uuid::new_v4().to_string();

    let (tx, rx) = oneshot::channel();
    let cb_state = CallbackState {
        expected_state: state.clone(),
        tx: std::sync::Arc::new(Mutex::new(Some(tx))),
    };

    let app = Router::new()
        .route("/oauth2callback", get(oauth_callback_handler))
        .with_state(cb_state);

    let server_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let auth_url = build_authorize_url(client_id, &redirect_uri, &state)?;
    println!("Open this URL in your browser to log into a Google account:\n\n  {auth_url}\n");
    if !no_browser {
        let _ = open_browser(&auth_url).await;
    } else {
        println!(
            "Waiting for OAuth callback on {redirect_uri}, or paste the redirected URL / `code` below:"
        );
    }

    let code = wait_for_code(rx, &state, no_browser).await;
    server_handle.abort();
    let code = code?;

    let token = exchange_code(http, client_id, client_secret, &code, &redirect_uri).await?;
    let refresh_token = token.refresh_token.ok_or_else(|| {
        ProxyError::OAuth(
            "Google did not return a refresh_token; revoke prior app access or retry".to_owned(),
        )
    })?;
    let expires_at_unix = now_unix().saturating_add(token.expires_in);

    let email = fetch_user_email(http, &token.access_token).await?;
    let project_id = DEFAULT_PROJECT_ID.to_owned();

    Ok(AccountRecord {
        email,
        label,
        refresh_token,
        access_token: token.access_token,
        expires_at_unix,
        project_id,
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
        unsupported_models: std::collections::BTreeSet::new(),
        account_tier: None,
        five_hour_window_until: BTreeMap::new(),
        weekly_window_until: BTreeMap::new(),
        weekly_usage: BTreeMap::new(),
    })
}

/// Refreshes an expired or near-expiry OAuth2 access token using `refresh_token`,
/// posting the grant to `token_url` (normally [`GOOGLE_TOKEN_URL`]).
pub async fn refresh_access_token(
    http: &reqwest::Client,
    token_url: &str,
    client_id: &str,
    client_secret: &str,
    refresh_token: &str,
) -> Result<(String, u64), ProxyError> {
    let body = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("client_id", client_id)
        .append_pair("client_secret", client_secret)
        .append_pair("refresh_token", refresh_token)
        .append_pair("grant_type", "refresh_token")
        .finish();

    let resp = http
        .post(token_url)
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(body)
        .timeout(Duration::from_secs(20))
        .send()
        .await?;

    let status = resp.status();
    let bytes = resp.bytes().await?;
    if !status.is_success() {
        let msg = String::from_utf8_lossy(&bytes);
        return Err(ProxyError::OAuth(format!(
            "token refresh failed (HTTP {status}): {msg}"
        )));
    }

    let parsed: TokenResponse = serde_json::from_slice(&bytes)?;
    let expires_at = now_unix().saturating_add(parsed.expires_in);
    Ok((parsed.access_token, expires_at))
}

async fn oauth_callback_handler(
    State(st): State<CallbackState>,
    Query(q): Query<CallbackQuery>,
) -> Html<&'static str> {
    let result = if let Some(err) = q.error {
        Err(format!("Google returned OAuth error: {err}"))
    } else if q.state.as_deref() != Some(st.expected_state.as_str()) {
        Err("OAuth state mismatch".to_owned())
    } else if let Some(code) = q.code {
        Ok(code)
    } else {
        Err("Missing authorization code in callback".to_owned())
    };

    let ok = result.is_ok();
    if let Some(tx) = st.tx.lock().await.take() {
        let _ = tx.send(result);
    }

    if ok {
        Html(
            "<html><body><h3>agy-proxy login succeeded.</h3><p>You can close this tab.</p></body></html>",
        )
    } else {
        Html(
            "<html><body><h3>agy-proxy login failed.</h3><p>Check your terminal for details.</p></body></html>",
        )
    }
}

async fn wait_for_code(
    rx: oneshot::Receiver<Result<String, String>>,
    expected_state: &str,
    allow_stdin: bool,
) -> Result<String, ProxyError> {
    if !allow_stdin {
        return rx
            .await
            .map_err(|_| ProxyError::OAuth("OAuth callback channel closed".to_owned()))?
            .map_err(ProxyError::OAuth);
    }

    let mut stdin_lines = BufReader::new(tokio::io::stdin()).lines();
    tokio::select! {
        res = rx => {
            res.map_err(|_| ProxyError::OAuth("OAuth callback channel closed".to_owned()))?
                .map_err(ProxyError::OAuth)
        }
        line = stdin_lines.next_line() => {
            let line = line?.ok_or_else(|| ProxyError::OAuth("stdin closed before OAuth code".to_owned()))?;
            parse_manual_code(line.trim(), expected_state)
        }
    }
}

fn parse_manual_code(input: &str, expected_state: &str) -> Result<String, ProxyError> {
    if input.starts_with("http://") || input.starts_with("https://") {
        let parsed =
            Url::parse(input).map_err(|e| ProxyError::OAuth(format!("invalid pasted URL: {e}")))?;
        let mut code = None;
        let mut state = None;
        for (k, v) in parsed.query_pairs() {
            if k == "code" {
                code = Some(v.into_owned());
            } else if k == "state" {
                state = Some(v.into_owned());
            }
        }
        if state.as_deref() != Some(expected_state) {
            return Err(ProxyError::OAuth(
                "OAuth state mismatch in pasted URL".to_owned(),
            ));
        }
        return code
            .ok_or_else(|| ProxyError::OAuth("no `code` parameter in pasted URL".to_owned()));
    }
    if input.is_empty() {
        return Err(ProxyError::OAuth("empty authorization code".to_owned()));
    }
    Ok(input.to_owned())
}

fn build_authorize_url(
    client_id: &str,
    redirect_uri: &str,
    state: &str,
) -> Result<String, ProxyError> {
    let mut url =
        Url::parse(GOOGLE_AUTH_URL).map_err(|e| ProxyError::OAuth(format!("bad auth URL: {e}")))?;
    let scope = DEFAULT_OAUTH_SCOPES.join(" ");
    url.query_pairs_mut()
        .append_pair("client_id", client_id)
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("response_type", "code")
        .append_pair("scope", &scope)
        .append_pair("access_type", "offline")
        .append_pair("prompt", "consent select_account")
        .append_pair("state", state);
    Ok(url.into())
}

async fn exchange_code(
    http: &reqwest::Client,
    client_id: &str,
    client_secret: &str,
    code: &str,
    redirect_uri: &str,
) -> Result<TokenResponse, ProxyError> {
    let body = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("code", code)
        .append_pair("client_id", client_id)
        .append_pair("client_secret", client_secret)
        .append_pair("redirect_uri", redirect_uri)
        .append_pair("grant_type", "authorization_code")
        .finish();

    let resp = http
        .post(GOOGLE_TOKEN_URL)
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(body)
        .timeout(Duration::from_secs(20))
        .send()
        .await?;

    let status = resp.status();
    let bytes = resp.bytes().await?;
    if !status.is_success() {
        let msg = String::from_utf8_lossy(&bytes);
        return Err(ProxyError::OAuth(format!(
            "code exchange failed (HTTP {status}): {msg}"
        )));
    }
    Ok(serde_json::from_slice(&bytes)?)
}

async fn fetch_user_email(
    http: &reqwest::Client,
    access_token: &str,
) -> Result<String, ProxyError> {
    let resp = http
        .get(GOOGLE_USERINFO_URL)
        .bearer_auth(access_token)
        .timeout(Duration::from_secs(15))
        .send()
        .await?;

    let status = resp.status();
    let bytes = resp.bytes().await?;
    if !status.is_success() {
        let msg = String::from_utf8_lossy(&bytes);
        return Err(ProxyError::OAuth(format!(
            "userinfo failed (HTTP {status}): {msg}"
        )));
    }
    let info: UserInfoResponse = serde_json::from_slice(&bytes)?;
    info.email
        .filter(|e| !e.is_empty())
        .ok_or_else(|| ProxyError::OAuth("Google userinfo returned empty email".to_owned()))
}

async fn open_browser(url: &str) -> Result<(), std::io::Error> {
    #[cfg(target_os = "macos")]
    let cmd = "open";
    #[cfg(not(target_os = "macos"))]
    let cmd = "xdg-open";

    tokio::process::Command::new(cmd).arg(url).spawn()?;
    Ok(())
}
