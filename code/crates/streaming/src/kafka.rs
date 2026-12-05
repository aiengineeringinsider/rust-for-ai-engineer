//! Kafka source (feature "kafka"). Consumes with auto-commit disabled and
//! forwards payloads into the bounded pipeline channel.
use rdkafka::ClientConfig;
use rdkafka::consumer::{Consumer, StreamConsumer};
use rdkafka::message::Message;
use tokio::sync::mpsc;

pub fn consumer(
    brokers: &str,
    group: &str,
    topic: &str,
) -> anyhow::Result<StreamConsumer> {
    let c: StreamConsumer = ClientConfig::new()
        .set("bootstrap.servers", brokers)
        .set("group.id", group)
        .set("enable.auto.commit", "false") // commit after durable writes only
        .set("auto.offset.reset", "earliest")
        .set("max.poll.interval.ms", "300000")
        .create()?;
    c.subscribe(&[topic])?;
    Ok(c)
}

/// Pump messages into the pipeline. `send().await` blocks when the channel is
/// full, so a slow sink pauses consumption instead of buffering unboundedly.
pub async fn pump(
    c: &StreamConsumer,
    tx: mpsc::Sender<Vec<u8>>,
) -> anyhow::Result<()> {
    loop {
        let msg = c.recv().await?;
        if let Some(payload) = msg.payload()
            && tx.send(payload.to_vec()).await.is_err()
        {
            return Ok(()); // pipeline shut down
        }
    }
}

use std::time::Duration;

use rdkafka::producer::{FutureProducer, FutureRecord};

/// Idempotent producer for the pipeline's output topic (for example the
/// "embeddings-ready" events that tell the indexer which Parquet files exist).
/// `enable.idempotence` makes the broker drop duplicates caused by producer
/// retries; `acks=all` waits for every in-sync replica before success.
pub fn producer(brokers: &str) -> anyhow::Result<FutureProducer> {
    Ok(ClientConfig::new()
        .set("bootstrap.servers", brokers)
        .set("enable.idempotence", "true")
        .set("acks", "all")
        .set("compression.type", "lz4")
        .set("linger.ms", "5") // small batching window: throughput vs latency
        .set("message.timeout.ms", "30000") // total delivery budget incl. retries
        .create()?)
}

/// Publish one event keyed by document id. The key decides the partition, so
/// all events for one document stay in order. Returns (partition, offset).
pub async fn publish(
    p: &FutureProducer,
    topic: &str,
    doc_id: &str,
    payload: &[u8],
) -> anyhow::Result<(i32, i64)> {
    let record = FutureRecord::to(topic).key(doc_id).payload(payload);
    // Wait at most 5 s for space in the local queue; delivery itself is bounded
    // by message.timeout.ms above.
    let delivery = p
        .send(record, Duration::from_secs(5))
        .await
        .map_err(|(e, _msg)| anyhow::anyhow!("kafka delivery failed: {e}"))?;
    Ok((delivery.partition, delivery.offset))
}
