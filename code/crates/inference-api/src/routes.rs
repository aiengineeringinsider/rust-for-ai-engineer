use std::convert::Infallible;
use std::time::Instant;

use axum::Json;
use axum::extract::{Request, State};
use axum::http::header::AUTHORIZATION;
use axum::middleware::Next;
use axum::response::Response;
use axum::response::sse::{Event, KeepAlive, Sse};
use dashmap::DashMap;
use futures::Stream;
use futures::stream::StreamExt;
use serde::{Deserialize, Serialize};

use crate::AppState;
use crate::error::ApiError;

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    pub prompt: String,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
}

fn default_max_tokens() -> usize {
    64
}

impl CompletionRequest {
    /// Validate at the edge: reject bad input before it reaches the GPU.
    pub fn validate(&self) -> Result<(), ApiError> {
        if self.prompt.trim().is_empty() {
            return Err(ApiError::BadRequest(
                "prompt must not be empty".into(),
            ));
        }
        if self.prompt.len() > 32_000 {
            return Err(ApiError::BadRequest(
                "prompt exceeds 32000 bytes".into(),
            ));
        }
        if !(1..=2048).contains(&self.max_tokens) {
            return Err(ApiError::BadRequest(
                "max_tokens must be in 1..=2048".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub model: String,
    pub text: String,
    pub latency_ms: u128,
}

pub async fn healthz() -> &'static str {
    "ok"
}

pub async fn readyz(
    State(state): State<AppState>,
) -> Result<&'static str, ApiError> {
    if state.engine.is_ready() { Ok("ready") } else { Err(ApiError::NotReady) }
}

pub async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Json<CompletionResponse>, ApiError> {
    req.validate()?;
    let started = Instant::now();
    let text = state.engine.generate(&req.prompt, req.max_tokens).await?;
    Ok(Json(CompletionResponse {
        model: state.engine.model_id().to_string(),
        text,
        latency_ms: started.elapsed().as_millis(),
    }))
}

/// Streams tokens as Server-Sent Events. If the client disconnects, Axum drops
/// the response stream, which drops the engine stream and stops generation.
pub async fn completions_stream(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, ApiError> {
    req.validate()?;
    let tokens = state.engine.generate_stream(&req.prompt, req.max_tokens);
    let events = tokens.map(|tok| Ok(Event::default().data(tok))).chain(
        futures::stream::once(async { Ok(Event::default().data("[DONE]")) }),
    );
    Ok(Sse::new(events).keep_alive(KeepAlive::default()))
}

/// Token-bucket rate limiter keyed by API key. DashMap shards its locks, so
/// concurrent keys rarely contend.
pub struct RateLimiter {
    capacity: f64,
    refill_per_sec: f64,
    buckets: DashMap<String, (f64, Instant)>,
}

impl RateLimiter {
    pub fn new(capacity: f64, refill_per_sec: f64) -> Self {
        Self { capacity, refill_per_sec, buckets: DashMap::new() }
    }

    pub fn try_acquire(&self, key: &str) -> bool {
        let now = Instant::now();
        let mut entry =
            self.buckets.entry(key.to_string()).or_insert((self.capacity, now));
        let (tokens, last) = *entry;
        let refilled = (tokens
            + now.duration_since(last).as_secs_f64() * self.refill_per_sec)
            .min(self.capacity);
        if refilled >= 1.0 {
            *entry = (refilled - 1.0, now);
            true
        } else {
            *entry = (refilled, now);
            false
        }
    }
}

/// Authentication + rate limiting middleware for the /v1 routes.
pub async fn auth(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response, ApiError> {
    let key = req
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .ok_or(ApiError::Unauthorized)?
        .to_string();
    if !state.api_keys.iter().any(|k| k == &key) {
        return Err(ApiError::Unauthorized);
    }
    if !state.limiter.try_acquire(&key) {
        return Err(ApiError::RateLimited);
    }
    Ok(next.run(req).await)
}
