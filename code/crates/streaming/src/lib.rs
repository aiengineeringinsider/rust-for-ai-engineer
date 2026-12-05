//! Chapter 13 lab: a bounded, staged ingestion pipeline.
//!
//!   source --(mpsc 1024)--> validate --(mpsc 256)--> embed+batch --> Parquet sink
//!
//! Every channel is bounded, so a slow sink slows the source down instead of
//! filling memory (backpressure). Offsets are committed only after a batch is
//! durably written (at-least-once delivery); `event_id` makes writes idempotent.
use std::collections::HashSet;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    ArrayRef, FixedSizeListArray, Float32Array, StringArray,
    TimestampMillisecondArray,
};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde::Deserialize;
use thiserror::Error;
use tokio::sync::mpsc;

#[cfg(feature = "kafka")]
pub mod kafka;

pub const DIM: i32 = 64;

/// Raw event as it arrives on the wire (JSON).
#[derive(Debug, Clone, Deserialize)]
pub struct DocEvent {
    pub event_id: String,
    pub tenant: String,
    pub text: String,
    pub ts_ms: i64,
}

#[derive(Debug, Error)]
pub enum RejectReason {
    #[error("malformed JSON: {0}")]
    Malformed(String),
    #[error("empty text")]
    Empty,
    #[error("text too long: {0} bytes")]
    TooLong(usize),
    #[error("duplicate event {0}")]
    Duplicate(String),
}

/// Validation is a pure function: easy to test, no I/O.
pub fn validate(
    raw: &[u8],
    seen: &mut HashSet<String>,
) -> Result<DocEvent, RejectReason> {
    let ev: DocEvent = serde_json::from_slice(raw)
        .map_err(|e| RejectReason::Malformed(e.to_string()))?;
    if ev.text.trim().is_empty() {
        return Err(RejectReason::Empty);
    }
    if ev.text.len() > 16_384 {
        return Err(RejectReason::TooLong(ev.text.len()));
    }
    if !seen.insert(ev.event_id.clone()) {
        return Err(RejectReason::Duplicate(ev.event_id));
    }
    Ok(ev)
}

pub fn embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM as usize];
    for t in text.split_whitespace() {
        let h = t.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        });
        v[(h % DIM as u64) as usize] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.into_iter().map(|x| x / n).collect()
}

pub fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("event_id", DataType::Utf8, false),
        Field::new("tenant", DataType::Utf8, false),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            false,
        ),
        Field::new(
            "embedding",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                DIM,
            ),
            false,
        ),
    ]))
}

/// Columnar batch: one Arrow array per field. The embedding column is a
/// FixedSizeList over one contiguous f32 buffer (no per-row allocation).
pub fn to_record_batch(
    rows: &[(DocEvent, Vec<f32>)],
) -> anyhow::Result<RecordBatch> {
    let ids = StringArray::from_iter_values(
        rows.iter().map(|(e, _)| e.event_id.as_str()),
    );
    let tenants = StringArray::from_iter_values(
        rows.iter().map(|(e, _)| e.tenant.as_str()),
    );
    let ts = TimestampMillisecondArray::from_iter_values(
        rows.iter().map(|(e, _)| e.ts_ms),
    );
    let flat = Float32Array::from_iter_values(
        rows.iter().flat_map(|(_, v)| v.iter().copied()),
    );
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let emb = FixedSizeListArray::try_new(item, DIM, Arc::new(flat), None)?;
    let cols: Vec<ArrayRef> =
        vec![Arc::new(ids), Arc::new(tenants), Arc::new(ts), Arc::new(emb)];
    Ok(RecordBatch::try_new(schema(), cols)?)
}

/// Write one Parquet file per batch. Write to a temp name, then rename: readers
/// never see a half-written file, and a retried batch overwrites the same name.
pub fn write_parquet(
    dir: &Path,
    batch_no: u64,
    batch: &RecordBatch,
) -> anyhow::Result<PathBuf> {
    let final_path = dir.join(format!("part-{batch_no:06}.parquet"));
    let tmp = dir.join(format!(".part-{batch_no:06}.tmp"));
    let props = WriterProperties::builder()
        .set_compression(Compression::SNAPPY)
        .build();
    let mut w =
        ArrowWriter::try_new(File::create(&tmp)?, batch.schema(), Some(props))?;
    w.write(batch)?;
    w.close()?;
    std::fs::rename(&tmp, &final_path)?;
    Ok(final_path)
}

#[derive(Debug, Default)]
pub struct PipelineStats {
    pub accepted: usize,
    pub rejected: usize,
    pub files: usize,
}

/// Run the pipeline over any source of raw messages. `commit` is called with
/// the count of messages covered by each durable write (offset commit point).
pub async fn run_pipeline(
    mut source: mpsc::Receiver<Vec<u8>>,
    out_dir: PathBuf,
    max_batch: usize,
    max_wait: Duration,
    mut commit: impl FnMut(usize) + Send + 'static,
) -> anyhow::Result<PipelineStats> {
    let (valid_tx, mut valid_rx) = mpsc::channel::<DocEvent>(256);

    // Stage 1: validation (cheap, single task).
    let validator = tokio::spawn(async move {
        let mut seen = HashSet::new();
        let mut rejected = 0usize;
        while let Some(raw) = source.recv().await {
            match validate(&raw, &mut seen) {
                Ok(ev) => {
                    if valid_tx.send(ev).await.is_err() {
                        break;
                    }
                }
                Err(reason) => {
                    rejected += 1;
                    tracing::warn!(%reason, "dead-lettered");
                }
            }
        }
        rejected
    });

    // Stage 2: micro-batching by size OR time, embedding on the blocking pool,
    // and durable write. Whichever limit is hit first flushes the batch.
    let mut stats = PipelineStats::default();
    let mut buf: Vec<DocEvent> = Vec::with_capacity(max_batch);
    let mut batch_no = 0u64;
    loop {
        let flush = match tokio::time::timeout(max_wait, valid_rx.recv()).await
        {
            Ok(Some(ev)) => {
                buf.push(ev);
                buf.len() >= max_batch
            }
            Ok(None) => {
                if !buf.is_empty() {
                    flush_batch(
                        &mut buf,
                        &out_dir,
                        &mut batch_no,
                        &mut stats,
                        &mut commit,
                    )
                    .await?;
                }
                break;
            }
            Err(_) => !buf.is_empty(), // timer fired
        };
        if flush {
            flush_batch(
                &mut buf,
                &out_dir,
                &mut batch_no,
                &mut stats,
                &mut commit,
            )
            .await?;
        }
    }
    stats.rejected = validator.await?;
    Ok(stats)
}

async fn flush_batch(
    buf: &mut Vec<DocEvent>,
    dir: &Path,
    batch_no: &mut u64,
    stats: &mut PipelineStats,
    commit: &mut (impl FnMut(usize) + Send),
) -> anyhow::Result<()> {
    let events = std::mem::take(buf);
    let n = events.len();
    let dir = dir.to_path_buf();
    let no = *batch_no;
    // Embedding and Parquet encoding are CPU work: keep them off async workers.
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let rows: Vec<(DocEvent, Vec<f32>)> = events
            .into_iter()
            .map(|e| {
                let v = embed(&e.text);
                (e, v)
            })
            .collect();
        write_parquet(&dir, no, &to_record_batch(&rows)?)?;
        Ok(())
    })
    .await??;
    *batch_no += 1;
    stats.accepted += n;
    stats.files += 1;
    commit(n); // only after the file is durable
    Ok(())
}
