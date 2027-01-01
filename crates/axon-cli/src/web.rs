//! Embedded `axum 0.8` dark-terminal Web UI + SSE streaming API (`axon serve`, `docs/design.md` §7).
//!
//! Concurrency invariant: `ApprovalBroker` and `live_snapshot` live outside the turn `Mutex`
//! so `GET /api/state` and `POST /api/approve` respond immediately while `POST /api/chat` streams.

use std::{
    convert::Infallible,
    net::SocketAddr,
    sync::{Arc, RwLock},
    time::Duration,
};

use anyhow::{Context, Result};
use axon_core::{
    AgentSession, ApprovalBroker, ApprovalDecision, ApprovalMode, ReasoningEffort, SessionEvent,
    SessionSnapshot,
};
use axum::{
    Json, Router,
    extract::State,
    http::StatusCode,
    response::{
        Html, IntoResponse,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use tokio_stream::{StreamExt, wrappers::UnboundedReceiverStream};

const INDEX_HTML: &str = include_str!("../ui/index.html");

#[derive(Clone)]
pub struct WebState {
    session: Arc<AsyncMutex<AgentSession>>,
    approvals: ApprovalBroker,
    cached_snapshot: Arc<RwLock<SessionSnapshot>>,
}

impl WebState {
    pub fn new(session: AgentSession) -> Self {
        let approvals = session.approval_broker();
        let snap = session.snapshot();
        Self {
            session: Arc::new(AsyncMutex::new(session)),
            approvals,
            cached_snapshot: Arc::new(RwLock::new(snap)),
        }
    }
}

pub fn build_router(state: WebState) -> Router {
    Router::new()
        .route("/", get(handle_index))
        .route("/api/state", get(handle_state))
        .route("/api/chat", post(handle_chat))
        .route("/api/approve", post(handle_approve))
        .route("/api/config", post(handle_config))
        .route("/api/compact", post(handle_compact))
        .route("/api/clear", post(handle_clear))
        .with_state(state)
}

pub async fn run_web_server(session: AgentSession, host: &str, port: u16) -> Result<()> {
    let addr: SocketAddr = format!("{host}:{port}")
        .parse()
        .with_context(|| format!("invalid bind address '{host}:{port}'"))?;

    println!(
        "↯ Axon-RS Web UI listening on http://{addr}\n  session: {} · preset: {} · model: {} ({})\n  mcp: {} · prefix: ~{} tokens ({} tools)",
        session.session_id(),
        session.config().tool_preset,
        session.config().model,
        session.config().endpoint_url,
        session.sidecar_badge(),
        session.prefix_token_estimate(),
        session.tools().len()
    );

    let app = build_router(WebState::new(session));
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind {addr}"))?;

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("axum server exited with error")
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}

async fn handle_index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn handle_state(State(state): State<WebState>) -> Json<SessionSnapshot> {
    if let Ok(guard) = state.session.try_lock() {
        let snap = guard.snapshot();
        if let Ok(mut w) = state.cached_snapshot.write() {
            *w = snap.clone();
        }
        return Json(snap);
    }
    let mut snap = state
        .cached_snapshot
        .read()
        .expect("cached_snapshot poisoned")
        .clone();
    snap.pending_approval = state.approvals.pending_view();
    Json(snap)
}

#[derive(Deserialize)]
struct ChatPayload {
    message: String,
}

async fn handle_chat(
    State(state): State<WebState>,
    Json(body): Json<ChatPayload>,
) -> impl IntoResponse {
    let message = body.message.trim().to_string();
    if message.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": "message must not be empty"})),
        )
            .into_response();
    }

    let Ok(mut session_guard) = state.session.clone().try_lock_owned() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "another turn is already streaming"})),
        )
            .into_response();
    };

    let (tx, rx) = mpsc::unbounded_channel::<SessionEvent>();
    let cache = state.cached_snapshot.clone();

    tokio::spawn(async move {
        session_guard.run_turn(&message, tx).await;
        if let Ok(mut w) = cache.write() {
            *w = session_guard.snapshot();
        }
    });

    let stream = UnboundedReceiverStream::new(rx).map(|ev| {
        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
        Ok::<Event, Infallible>(Event::default().event("axon").data(data))
    });

    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response()
}

#[derive(Deserialize)]
struct ApprovePayload {
    approval_id: Option<String>,
    decision: Option<ApprovalDecision>,
    approved: Option<bool>,
}

async fn handle_approve(
    State(state): State<WebState>,
    Json(body): Json<ApprovePayload>,
) -> impl IntoResponse {
    let decision = body.decision.unwrap_or(match body.approved {
        Some(true) => ApprovalDecision::Approve,
        _ => ApprovalDecision::Deny,
    });
    let resolved = state
        .approvals
        .resolve(body.approval_id.as_deref(), decision);
    Json(json!({ "ok": resolved }))
}

#[derive(Deserialize)]
struct ConfigPatch {
    preset: Option<String>,
    model: Option<String>,
    endpoint_url: Option<String>,
    reasoning_effort: Option<ReasoningEffort>,
    max_think_chars: Option<usize>,
    approval_mode: Option<ApprovalMode>,
}

async fn handle_config(
    State(state): State<WebState>,
    Json(patch): Json<ConfigPatch>,
) -> impl IntoResponse {
    let Ok(mut guard) = state.session.try_lock() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "cannot change config while turn is streaming"})),
        )
            .into_response();
    };

    if let Some(ref p) = patch.preset {
        guard.config_mut().apply_preset_or_model(p);
    }
    if let Some(ref m) = patch.model {
        guard.config_mut().apply_preset_or_model(m);
    }
    if let Some(ref url) = patch.endpoint_url
        && !url.trim().is_empty()
    {
        guard.config_mut().endpoint_url = url.trim().trim_end_matches('/').to_string();
    }
    if let Some(e) = patch.reasoning_effort {
        guard.config_mut().reasoning_effort = e;
    }
    if let Some(mtc) = patch.max_think_chars {
        guard.config_mut().max_think_chars_override = Some(mtc);
    }
    if let Some(g) = patch.approval_mode {
        guard.config_mut().approval_mode = g;
    }

    let snap = guard.snapshot();
    if let Ok(mut w) = state.cached_snapshot.write() {
        *w = snap.clone();
    }
    Json(snap).into_response()
}

async fn handle_compact(State(state): State<WebState>) -> impl IntoResponse {
    let Ok(mut guard) = state.session.try_lock() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "cannot compact while turn is streaming"})),
        )
            .into_response();
    };
    let anchor = guard.compact_context(true, None).await;
    let snap = guard.snapshot();
    if let Ok(mut w) = state.cached_snapshot.write() {
        *w = snap.clone();
    }
    Json(json!({ "anchor_id": anchor, "state": snap })).into_response()
}

async fn handle_clear(State(state): State<WebState>) -> impl IntoResponse {
    let Ok(mut guard) = state.session.try_lock() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"error": "cannot clear while turn is streaming"})),
        )
            .into_response();
    };
    guard.clear_history();
    let snap = guard.snapshot();
    if let Ok(mut w) = state.cached_snapshot.write() {
        *w = snap.clone();
    }
    Json(snap).into_response()
}
