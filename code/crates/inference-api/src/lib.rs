//! Chapter 6 lab: an OpenAI-style inference API built with Axum.
//!
//! Endpoints
//!   GET  /healthz                 liveness
//!   GET  /readyz                  readiness (model loaded)
//!   POST /v1/completions          JSON response
//!   POST /v1/completions/stream   Server-Sent Events, one event per token
//!   GET  /v1/ws                   WebSocket chat session with cancellation
pub mod engine;
pub mod error;
pub mod routes;
pub mod ws;

use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::middleware;
use axum::routing::{get, post};
use tower_http::timeout::TimeoutLayer;
use tower_http::trace::TraceLayer;

use crate::engine::{EchoEngine, Engine};
use crate::routes::{
    RateLimiter, auth, completions, completions_stream, healthz, readyz,
};

/// Shared application state. Everything is behind `Arc`, so cloning the state
/// for each request is a pointer copy.
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<dyn Engine>,
    pub api_keys: Arc<Vec<String>>,
    pub limiter: Arc<RateLimiter>,
}

impl AppState {
    pub fn demo() -> Self {
        Self {
            engine: Arc::new(EchoEngine),
            api_keys: Arc::new(vec!["dev-key".to_string()]),
            limiter: Arc::new(RateLimiter::new(20.0, 10.0)),
        }
    }
}

pub fn app(state: AppState) -> Router {
    let api = Router::new()
        .route("/v1/completions", post(completions))
        .route("/v1/completions/stream", post(completions_stream))
        .route("/v1/ws", get(ws::ws_handler))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth));

    Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .merge(api)
        .layer(TimeoutLayer::with_status_code(
            axum::http::StatusCode::REQUEST_TIMEOUT,
            Duration::from_secs(60),
        ))
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
