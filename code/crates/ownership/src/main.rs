//! Chapter 3 lab: ownership, borrowing, and shared model state.
//!
//! Run with: cargo run -p ownership
use std::collections::HashMap;
use std::sync::Arc;

use parking_lot::RwLock;

/// A dense f32 tensor that owns its buffer. Moving a `Tensor` moves three
/// machine words (pointer, length, capacity) plus the shape; it never copies data.
#[derive(Debug, Clone)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Self {
        let len = shape.iter().product();
        Self { data: vec![0.0; len], shape: shape.to_vec() }
    }

    /// Borrow the data immutably: many readers may hold `&[f32]` at once.
    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    /// Borrow mutably: the borrow checker guarantees exclusive access.
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// Returns the larger of two token slices. The lifetime `'a` says the result
/// borrows from the inputs, so the caller cannot drop them while using it.
pub fn longest_prompt<'a>(a: &'a [u32], b: &'a [u32]) -> &'a [u32] {
    if a.len() >= b.len() { a } else { b }
}

/// A view into a batch that borrows the token buffer instead of copying it.
pub struct BatchView<'buf> {
    tokens: &'buf [u32],
    offsets: Vec<usize>,
}

impl<'buf> BatchView<'buf> {
    pub fn new(tokens: &'buf [u32], lengths: &[usize]) -> Self {
        let mut offsets = Vec::with_capacity(lengths.len() + 1);
        let mut acc = 0;
        offsets.push(0);
        for len in lengths {
            acc += len;
            offsets.push(acc);
        }
        Self { tokens, offsets }
    }

    /// Each sequence is a sub-slice of the shared buffer: zero copies.
    pub fn sequence(&self, i: usize) -> &'buf [u32] {
        &self.tokens[self.offsets[i]..self.offsets[i + 1]]
    }

    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Immutable model weights are shared by every request with `Arc`.
/// Mutable runtime config sits behind a `RwLock` because reads dominate.
pub struct ModelState {
    pub weights: Arc<HashMap<String, Tensor>>,
    pub config: RwLock<RuntimeConfig>,
}

#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    pub temperature: f32,
    pub max_new_tokens: usize,
}

impl ModelState {
    pub fn load() -> Arc<Self> {
        let mut weights = HashMap::new();
        weights.insert("embed".to_string(), Tensor::zeros(&[32_000, 64]));
        weights.insert("lm_head".to_string(), Tensor::zeros(&[64, 32_000]));
        Arc::new(Self {
            weights: Arc::new(weights),
            config: RwLock::new(RuntimeConfig {
                temperature: 0.7,
                max_new_tokens: 256,
            }),
        })
    }

    pub fn param_count(&self) -> usize {
        self.weights.values().map(|t| t.as_slice().len()).sum()
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 1. Moves: ownership transfers, the old binding becomes unusable.
    let t = Tensor::zeros(&[2, 3]);
    let moved = t; // `t` is moved; using it now is a compile error.
    println!("moved tensor shape = {:?}", moved.shape());

    // 2. Borrowing: a mutable borrow ends at its last use (non-lexical lifetimes).
    let mut logits = Tensor::zeros(&[4]);
    {
        let buf = logits.as_mut_slice();
        buf.copy_from_slice(&[0.1, 2.5, -1.0, 0.7]);
    }
    let max = logits.as_slice().iter().cloned().fold(f32::MIN, f32::max);
    println!("max logit = {max}");

    // 3. Lifetimes: the returned slice borrows from one of the inputs.
    let p1 = vec![101, 2023, 2003];
    let p2 = vec![101, 7592];
    println!("longest prompt has {} tokens", longest_prompt(&p1, &p2).len());

    // 4. Zero-copy batch views over one contiguous buffer.
    let flat: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 7];
    let batch = BatchView::new(&flat, &[3, 4]);
    for i in 0..batch.len() {
        println!("sequence {i}: {:?}", batch.sequence(i));
    }

    // 5. Shared state across concurrent requests.
    let state = ModelState::load();
    println!("model parameters: {}", state.param_count());
    let mut handles = Vec::new();
    for req_id in 0..4 {
        let state = Arc::clone(&state); // cheap: increments an atomic counter
        handles.push(tokio::spawn(async move {
            let cfg = state.config.read().clone(); // guard dropped at end of statement
            format!(
                "request {req_id}: temperature={} max_new_tokens={}",
                cfg.temperature, cfg.max_new_tokens
            )
        }));
    }
    state.config.write().temperature = 0.2; // a writer briefly takes exclusive access
    for h in handles {
        println!("{}", h.await?);
    }
    println!(
        "Arc strong count after requests finish: {}",
        Arc::strong_count(&state)
    );
    Ok(())
}
