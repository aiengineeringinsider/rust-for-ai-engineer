//! A concurrent embedding-processing service.
//!
//! Async tasks receive documents; CPU-heavy work (tokenizing, hashing,
//! normalizing) runs on Rayon's thread pool so it never blocks Tokio workers.
use rayon::prelude::*;
use tokio::sync::{mpsc, oneshot};

pub const DIM: usize = 256;

/// Deterministic "hashing trick" embedding: stands in for a real encoder so
/// the example runs anywhere. Swap `embed_one` for a Candle/ONNX model call.
pub fn embed_one(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    for token in text.split_whitespace() {
        let mut h: u64 = 0xcbf29ce484222325; // FNV-1a
        for b in token.to_lowercase().bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let idx = (h % DIM as u64) as usize;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        v[idx] += sign;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    v
}

/// Embed a batch in parallel on the Rayon pool (data parallelism).
pub fn embed_batch(texts: &[String]) -> Vec<Vec<f32>> {
    texts.par_iter().map(|t| embed_one(t)).collect()
}

/// A request to the embedding service carries its own reply channel.
pub struct EmbedJob {
    pub texts: Vec<String>,
    pub reply: oneshot::Sender<Vec<Vec<f32>>>,
}

/// Handle used by callers. Cloning it is cheap (it clones a channel sender).
#[derive(Clone)]
pub struct EmbeddingService {
    tx: mpsc::Sender<EmbedJob>,
}

impl EmbeddingService {
    /// `queue_depth` bounds the channel: when it is full, `embed` waits,
    /// which pushes backpressure to the caller instead of growing memory.
    pub fn start(queue_depth: usize) -> Self {
        let (tx, mut rx) = mpsc::channel::<EmbedJob>(queue_depth);
        tokio::spawn(async move {
            while let Some(job) = rx.recv().await {
                // Move CPU work off the async runtime. rayon::spawn + oneshot
                // keeps Tokio workers free to accept new requests.
                let (done_tx, done_rx) = oneshot::channel();
                let texts = job.texts;
                rayon::spawn(move || {
                    let _ = done_tx.send(embed_batch(&texts));
                });
                if let Ok(vectors) = done_rx.await {
                    let _ = job.reply.send(vectors);
                }
            }
        });
        Self { tx }
    }

    pub async fn embed(
        &self,
        texts: Vec<String>,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(EmbedJob { texts, reply })
            .await
            .map_err(|_| anyhow::anyhow!("embedding service stopped"))?;
        Ok(rx.await?)
    }
}
