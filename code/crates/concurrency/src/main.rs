use std::time::{Duration, Instant};

use concurrency::embed::EmbeddingService;
use concurrency::pipeline::{InferenceRequest, Pipeline};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_target(false).init();

    // Part 1: concurrent embedding service.
    let svc = EmbeddingService::start(64);
    let docs: Vec<String> = (0..2_000)
        .map(|i| {
            format!(
                "document {i} about rust tokio rayon inference batch {}",
                i % 7
            )
        })
        .collect();
    let started = Instant::now();
    let mut handles = Vec::new();
    for chunk in docs.chunks(250) {
        let svc = svc.clone();
        let chunk = chunk.to_vec();
        handles.push(tokio::spawn(async move { svc.embed(chunk).await }));
    }
    let mut total = 0;
    for h in handles {
        total += h.await??.len();
    }
    println!("embedded {total} documents in {:?}", started.elapsed());

    // Part 2: async inference pipeline with a concurrency limit and timeouts.
    let pipeline = Pipeline::new(8, Duration::from_millis(150));
    let requests: Vec<InferenceRequest> = (0..20)
        .map(|id| InferenceRequest {
            id,
            prompt: if id == 3 {
                String::new()
            } else {
                format!("prompt-{id}")
            },
            // request 7 asks for too many tokens and will hit the timeout
            max_tokens: if id == 7 { 500 } else { 16 },
        })
        .collect();
    let started = Instant::now();
    let results = pipeline.run(requests).await;
    let ok = results.iter().filter(|r| r.is_ok()).count();
    for r in results.iter().filter_map(|r| r.as_ref().err()) {
        println!("error: {r}");
    }
    println!(
        "{ok}/20 succeeded in {:?} with max 8 in flight",
        started.elapsed()
    );
    Ok(())
}
