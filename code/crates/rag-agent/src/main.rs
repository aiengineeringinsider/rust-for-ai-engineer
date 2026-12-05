//! Chapter 10 lab: hybrid RAG retrieval plus an agent that uses it as a tool.
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use rag_agent::agent::{Action, Executor, Planner, Step, Tool};
use rag_agent::rag::{
    Bm25, Chunk, DenseIndex, build_context, chunk_document, rrf, toy_embed,
};
use serde_json::{Value, json};

const DOCS: &[(&str, &str)] = &[
    (
        "tokio.md",
        "Tokio is an asynchronous runtime for Rust. It provides a multi-threaded work-stealing scheduler, async I/O, timers, and channels. Blocking calls inside async tasks stall the worker thread; use spawn_blocking for CPU-heavy work.",
    ),
    (
        "rayon.md",
        "Rayon is a data-parallelism library. par_iter splits work across a thread pool sized to the CPU count. It is the right tool for CPU-bound batch work such as tokenization and embedding.",
    ),
    (
        "kv.md",
        "The KV cache stores attention keys and values for past tokens so the decoder does not recompute them. Its size grows linearly with sequence length, batch size, layers, and KV heads.",
    ),
    (
        "rrf.md",
        "Reciprocal Rank Fusion combines ranked lists using only ranks. Each document scores the sum of one over k plus its rank, with k commonly set to 60.",
    ),
];

struct SearchTool {
    chunks: Vec<Chunk>,
    bm25: Bm25,
    dense: DenseIndex,
}

#[async_trait]
impl Tool for SearchTool {
    fn name(&self) -> &'static str {
        "search_docs"
    }
    fn description(&self) -> &'static str {
        "Hybrid search over internal docs. Args: {\"query\": string}"
    }
    async fn call(&self, args: Value) -> Result<Value, String> {
        let q = args["query"].as_str().ok_or("missing 'query'")?;
        let lexical = self.bm25.search(q, 5);
        let semantic = self.dense.search(&toy_embed(q), 5);
        let fused = rrf(&[lexical, semantic], 60.0, 3);
        Ok(json!({ "context": build_context(&self.chunks, &fused, 120) }))
    }
}

/// Scripted planner standing in for an LLM: search once, then answer.
struct ScriptedPlanner;

#[async_trait]
impl Planner for ScriptedPlanner {
    async fn next_action(&self, goal: &str, trace: &[Step]) -> Action {
        match trace.len() {
            0 => Action::CallTool {
                tool: "search_docs".into(),
                args: json!({ "query": goal }),
            },
            _ => {
                let ctx =
                    trace[0].observation["context"].as_str().unwrap_or("");
                let first_source = ctx.lines().next().unwrap_or("[no source]");
                Action::Finish {
                    answer: format!(
                        "Use spawn_blocking or Rayon for CPU work. Cited: {first_source}"
                    ),
                }
            }
        }
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut next_id = 0;
    let chunks: Vec<Chunk> = DOCS
        .iter()
        .flat_map(|(d, t)| chunk_document(d, t, 24, 6, &mut next_id))
        .collect();
    let tool = SearchTool {
        bm25: Bm25::build(&chunks),
        dense: DenseIndex::build(&chunks, toy_embed),
        chunks,
    };

    let executor =
        Executor::new(4, Duration::from_secs(2)).register(Arc::new(tool));
    let state = executor
        .run(&ScriptedPlanner, "why does blocking CPU work stall tokio")
        .await?;
    println!("answer: {}", state.answer.as_deref().unwrap_or("-"));
    println!("persisted state:\n{}", serde_json::to_string_pretty(&state)?);
    Ok(())
}
