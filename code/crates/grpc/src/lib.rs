//! Internal embedding service over gRPC (tonic). The gateway in
//! `inference-api` speaks HTTP and JSON to clients; services behind it speak
//! gRPC to each other: typed contracts, HTTP/2 multiplexing, and deadlines.
use std::pin::Pin;

use tokio_stream::Stream;
use tonic::{Request, Response, Status};

pub mod pb {
    tonic::include_proto!("embed.v1");
}

use pb::embedder_server::Embedder;
use pb::{EmbedRequest, EmbedResponse, Embedding};

pub const MAX_TEXTS: usize = 256;
pub const DIM: usize = 8;

/// Deterministic stand-in for a model: hashes bytes into DIM buckets and
/// L2-normalises. Swap in the Candle model from Chapter 8 for real vectors.
pub fn embed_one(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; DIM];
    for (i, b) in text.bytes().enumerate() {
        v[(i + b as usize) % DIM] += f32::from(b) / 255.0;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.iter_mut().for_each(|x| *x /= norm);
    v
}

fn validate(req: &EmbedRequest) -> Result<(), Status> {
    if req.texts.is_empty() {
        return Err(Status::invalid_argument("texts must not be empty"));
    }
    if req.texts.len() > MAX_TEXTS {
        return Err(Status::resource_exhausted(format!(
            "at most {MAX_TEXTS} texts per call"
        )));
    }
    Ok(())
}

#[derive(Default)]
pub struct EmbedService;

type EmbedStream =
    Pin<Box<dyn Stream<Item = Result<Embedding, Status>> + Send>>;

#[tonic::async_trait]
impl Embedder for EmbedService {
    async fn embed(
        &self,
        request: Request<EmbedRequest>,
    ) -> Result<Response<EmbedResponse>, Status> {
        let req = request.into_inner();
        validate(&req)?;
        let embeddings = req
            .texts
            .iter()
            .enumerate()
            .map(|(i, t)| Embedding { index: i as u32, values: embed_one(t) })
            .collect();
        Ok(Response::new(EmbedResponse { model: req.model, embeddings }))
    }

    type EmbedStreamStream = EmbedStream;

    async fn embed_stream(
        &self,
        request: Request<EmbedRequest>,
    ) -> Result<Response<Self::EmbedStreamStream>, Status> {
        let req = request.into_inner();
        validate(&req)?;
        // Bounded channel: if the client reads slowly, the producer waits
        // instead of buffering the whole batch in memory.
        let (tx, rx) = tokio::sync::mpsc::channel(16);
        tokio::spawn(async move {
            for (i, t) in req.texts.iter().enumerate() {
                let msg = Embedding { index: i as u32, values: embed_one(t) };
                if tx.send(Ok(msg)).await.is_err() {
                    break; // client went away: stop work
                }
            }
        });
        Ok(Response::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        )))
    }
}
