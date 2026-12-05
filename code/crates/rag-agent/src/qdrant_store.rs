//! Dense retrieval backed by Qdrant (feature "qdrant"). It replaces the
//! in-memory `DenseIndex` when the corpus outgrows one process: Qdrant keeps
//! an HNSW index on disk, filters on payload fields, and replicates.
//!
//! Run a server first, for example:
//!   docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
//! The Rust client talks gRPC on port 6334.
use qdrant_client::qdrant::{
    Condition, CreateCollectionBuilder, Distance, Filter, PointStruct,
    SearchPointsBuilder, UpsertPointsBuilder, VectorParamsBuilder,
};
use qdrant_client::{Payload, Qdrant};
use serde_json::json;

use crate::rag::Chunk;

pub struct QdrantIndex {
    client: Qdrant,
    collection: String,
}

impl QdrantIndex {
    pub async fn connect(
        url: &str,
        collection: &str,
        dim: u64,
    ) -> anyhow::Result<Self> {
        let client = Qdrant::from_url(url).build()?;
        if !client.collection_exists(collection).await? {
            client
                .create_collection(
                    CreateCollectionBuilder::new(collection).vectors_config(
                        VectorParamsBuilder::new(dim, Distance::Cosine),
                    ),
                )
                .await?;
        }
        Ok(Self { client, collection: collection.to_string() })
    }

    /// Upsert chunks in batches. Point ids are the chunk ids, so re-running
    /// ingestion overwrites instead of duplicating (idempotent writes).
    pub async fn upsert(
        &self,
        chunks: &[Chunk],
        embed: impl Fn(&str) -> Vec<f32>,
    ) -> anyhow::Result<()> {
        for batch in chunks.chunks(256) {
            let points: Vec<PointStruct> = batch
                .iter()
                .map(|c| {
                    let payload = json!({ "doc": c.doc, "text": c.text });
                    PointStruct::new(
                        c.id as u64,
                        embed(&c.text),
                        Payload::try_from(payload)
                            .expect("JSON object payload"),
                    )
                })
                .collect();
            // wait(true): return only after the points are searchable.
            self.client
                .upsert_points(
                    UpsertPointsBuilder::new(&self.collection, points)
                        .wait(true),
                )
                .await?;
        }
        Ok(())
    }

    /// Top-k by cosine similarity, optionally restricted to one document.
    /// Returns (chunk id, score), the same shape as `DenseIndex::search`,
    /// so `rrf` can fuse it with BM25 unchanged.
    pub async fn search(
        &self,
        query: Vec<f32>,
        k: u64,
        doc: Option<&str>,
    ) -> anyhow::Result<Vec<(usize, f32)>> {
        let mut req = SearchPointsBuilder::new(&self.collection, query, k);
        if let Some(d) = doc {
            req = req.filter(Filter::must([Condition::matches(
                "doc",
                d.to_string(),
            )]));
        }
        let res = self.client.search_points(req).await?;
        Ok(res
            .result
            .into_iter()
            .filter_map(|p| {
                let id = match p.id?.point_id_options? {
                    qdrant_client::qdrant::point_id::PointIdOptions::Num(n) => {
                        n as usize
                    }
                    _ => return None,
                };
                Some((id, p.score))
            })
            .collect())
    }
}
