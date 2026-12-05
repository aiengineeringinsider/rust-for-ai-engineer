//! The model engine abstraction. The API layer depends on this trait only,
//! so a Candle engine, an ONNX engine, or a remote vLLM client can be swapped in.
use std::time::Duration;

use async_trait::async_trait;
use futures::Stream;
use futures::stream::{self, StreamExt};
use std::pin::Pin;

pub type TokenStream = Pin<Box<dyn Stream<Item = String> + Send>>;

#[async_trait]
pub trait Engine: Send + Sync + 'static {
    fn model_id(&self) -> &str;
    fn is_ready(&self) -> bool;
    /// Generate a full completion.
    async fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
    ) -> anyhow::Result<String>;
    /// Generate token by token for streaming responses.
    fn generate_stream(&self, prompt: &str, max_tokens: usize) -> TokenStream;
}

/// Deterministic stand-in engine: echoes prompt words with a per-token delay.
#[derive(Default)]
pub struct EchoEngine;

#[async_trait]
impl Engine for EchoEngine {
    fn model_id(&self) -> &str {
        "echo-1"
    }

    fn is_ready(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
    ) -> anyhow::Result<String> {
        let tokens: Vec<String> =
            self.generate_stream(prompt, max_tokens).collect().await;
        Ok(tokens.concat())
    }

    fn generate_stream(&self, prompt: &str, max_tokens: usize) -> TokenStream {
        let words: Vec<String> = prompt
            .split_whitespace()
            .cycle()
            .take(max_tokens)
            .map(|w| format!("{w} "))
            .collect();
        Box::pin(stream::iter(words).then(|w| async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            w
        }))
    }
}
