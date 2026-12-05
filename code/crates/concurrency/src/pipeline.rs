//! An asynchronous inference request pipeline with bounded concurrency,
//! per-request timeouts, cancellation, and graceful shutdown.
use std::sync::Arc;
use std::time::Duration;

use thiserror::Error;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::{sleep, timeout};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct InferenceRequest {
    pub id: u64,
    pub prompt: String,
    pub max_tokens: usize,
}

#[derive(Debug)]
pub struct InferenceResponse {
    pub id: u64,
    pub text: String,
}

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("request {0} timed out")]
    Timeout(u64),
    #[error("request {0} cancelled during shutdown")]
    Cancelled(u64),
    #[error("backend error: {0}")]
    Backend(String),
}

/// The model backend. In production this is an HTTP/gRPC call to a model
/// server or an in-process engine; here it simulates per-token latency.
pub async fn call_backend(
    req: &InferenceRequest,
) -> Result<String, PipelineError> {
    if req.prompt.is_empty() {
        return Err(PipelineError::Backend("empty prompt".into()));
    }
    for _ in 0..req.max_tokens {
        sleep(Duration::from_millis(2)).await; // decode step
    }
    Ok(format!("completion for '{}' ({} tokens)", req.prompt, req.max_tokens))
}

pub struct Pipeline {
    permits: Arc<Semaphore>,
    per_request_timeout: Duration,
    shutdown: CancellationToken,
}

impl Pipeline {
    pub fn new(max_in_flight: usize, per_request_timeout: Duration) -> Self {
        Self {
            permits: Arc::new(Semaphore::new(max_in_flight)),
            per_request_timeout,
            shutdown: CancellationToken::new(),
        }
    }

    pub fn shutdown_token(&self) -> CancellationToken {
        self.shutdown.clone()
    }

    /// Run all requests with at most `max_in_flight` concurrently.
    pub async fn run(
        &self,
        requests: Vec<InferenceRequest>,
    ) -> Vec<Result<InferenceResponse, PipelineError>> {
        let mut set = JoinSet::new();
        for req in requests {
            // Acquire before spawning: the loop itself waits when the system
            // is saturated (backpressure), instead of spawning unbounded tasks.
            let permit = Arc::clone(&self.permits)
                .acquire_owned()
                .await
                .expect("semaphore closed");
            let limit = self.per_request_timeout;
            let token = self.shutdown.clone();
            set.spawn(async move {
                let _permit = permit; // released when the task ends
                tokio::select! {
                    // Cancellation wins: dropping the backend future aborts it.
                    _ = token.cancelled() => Err(PipelineError::Cancelled(req.id)),
                    res = timeout(limit, call_backend(&req)) => match res {
                        Err(_) => Err(PipelineError::Timeout(req.id)),
                        Ok(Err(e)) => Err(e),
                        Ok(Ok(text)) => Ok(InferenceResponse { id: req.id, text }),
                    },
                }
            });
        }
        let mut out = Vec::new();
        while let Some(joined) = set.join_next().await {
            out.push(joined.expect("task panicked"));
        }
        out
    }
}
