use std::time::Duration;

use streaming::run_pipeline;
use tokio::sync::mpsc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_target(false).without_time().init();
    let out = std::env::temp_dir().join("embeddings");
    std::fs::create_dir_all(&out)?;

    let (tx, rx) = mpsc::channel::<Vec<u8>>(1024);
    // In-memory source standing in for Kafka: 10,000 events plus some bad ones.
    tokio::spawn(async move {
        for i in 0..10_000 {
            let ev = serde_json::json!({
                "event_id": format!("ev-{}", i % 9_990), // 10 duplicates
                "tenant": format!("tenant-{}", i % 3),
                "text": format!("support ticket {i} about rust inference latency"),
                "ts_ms": 1_765_000_000_000i64 + i as i64,
            });
            tx.send(serde_json::to_vec(&ev).unwrap()).await.unwrap();
        }
        tx.send(b"{not json".to_vec()).await.unwrap();
    });

    let mut committed = 0usize;
    let stats = run_pipeline(
        rx,
        out.clone(),
        2_000,
        Duration::from_millis(200),
        move |n| {
            committed += n;
            tracing::info!(committed, "offsets committed");
        },
    )
    .await?;
    println!("{stats:?} -> {}", out.display());
    Ok(())
}
