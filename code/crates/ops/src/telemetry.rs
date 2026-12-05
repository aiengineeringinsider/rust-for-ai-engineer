//! Structured logs, RED metrics, and latency histograms.
use std::time::Instant;

use metrics::{counter, histogram};
use metrics_exporter_prometheus::{
    Matcher, PrometheusBuilder, PrometheusHandle,
};
use tracing_subscriber::EnvFilter;

/// JSON logs (one event per line) for log pipelines; level from RUST_LOG.
pub fn init_logging() {
    tracing_subscriber::fmt()
        .json()
        .with_current_span(true)
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();
}

/// Prometheus recorder with explicit histogram buckets. Default summaries
/// cannot be aggregated across replicas; histograms can.
pub fn init_metrics() -> anyhow::Result<PrometheusHandle> {
    let handle = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Suffix("_seconds".into()),
            &[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
        )?
        .install_recorder()?;
    Ok(handle)
}

/// Records request count, errors, and duration when dropped, so early returns
/// and `?` paths are measured too (RAII instrumentation).
pub struct RequestTimer {
    route: &'static str,
    model: String,
    started: Instant,
    ok: bool,
}

impl RequestTimer {
    pub fn start(route: &'static str, model: &str) -> Self {
        Self {
            route,
            model: model.to_string(),
            started: Instant::now(),
            ok: false,
        }
    }
    pub fn success(mut self) {
        self.ok = true;
    }
}

impl Drop for RequestTimer {
    fn drop(&mut self) {
        let status = if self.ok { "ok" } else { "error" };
        let labels = [
            ("route", self.route.to_string()),
            ("model", self.model.clone()),
            ("status", status.to_string()),
        ];
        counter!("inference_requests_total", &labels).increment(1);
        histogram!("inference_request_duration_seconds", &labels)
            .record(self.started.elapsed().as_secs_f64());
    }
}

/// Time-to-first-token and inter-token latency are the LLM-specific SLIs.
pub fn record_token_timing(model: &str, ttft_s: f64, itl_s: f64) {
    histogram!("llm_time_to_first_token_seconds", "model" => model.to_string())
        .record(ttft_s);
    histogram!("llm_inter_token_latency_seconds", "model" => model.to_string())
        .record(itl_s);
}
