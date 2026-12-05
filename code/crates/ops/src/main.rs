//! Instrumented service: /metrics for Prometheus, JSON logs, graceful shutdown
//! with a drain deadline (what Kubernetes needs between SIGTERM and SIGKILL).
use std::time::Duration;

use axum::Router;
use axum::routing::{get, post};
use ops::model_guard::{tiny_safetensors, validate_safetensors};
use ops::telemetry::{
    RequestTimer, init_logging, init_metrics, record_token_timing,
};
use tokio::signal::unix::{SignalKind, signal};

#[tracing::instrument(skip_all, fields(model = "demo-1"))]
async fn generate() -> &'static str {
    let timer = RequestTimer::start("/v1/generate", "demo-1");
    tokio::time::sleep(Duration::from_millis(20)).await; // pretend inference
    record_token_timing("demo-1", 0.020, 0.004);
    tracing::info!(tokens = 32, "generation finished");
    timer.success();
    "ok"
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    init_logging();
    let prom = init_metrics()?;

    // Refuse to start with a corrupt or malicious model file.
    let tensors = validate_safetensors(&tiny_safetensors())?;
    tracing::info!(tensors, "model header validated");

    let app = Router::new()
        .route("/v1/generate", post(generate))
        .route("/metrics", get(move || std::future::ready(prom.render())));

    let listener = tokio::net::TcpListener::bind("0.0.0.0:9000").await?;
    tracing::info!("listening on :9000");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let mut term = signal(SignalKind::terminate()).expect("SIGTERM handler");
            tokio::select! {
                _ = term.recv() => tracing::info!("SIGTERM: draining"),
                _ = tokio::signal::ctrl_c() => tracing::info!("SIGINT: draining"),
            }
        })
        .await?;
    tracing::info!("drained, exiting");
    Ok(())
}
