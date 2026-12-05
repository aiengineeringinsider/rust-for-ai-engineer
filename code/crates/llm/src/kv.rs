//! KV-cache memory arithmetic. Every inference capacity plan starts here.

#[derive(Debug, Clone, Copy)]
pub struct ModelShape {
    pub layers: usize,
    pub kv_heads: usize, // equals attention heads without GQA
    pub head_dim: usize,
    pub bytes_per_elem: usize, // 2 for FP16/BF16, 1 for FP8
}

impl ModelShape {
    /// Bytes of K and V stored per token across all layers.
    pub fn kv_bytes_per_token(&self) -> usize {
        2 * self.layers * self.kv_heads * self.head_dim * self.bytes_per_elem
    }

    /// Bytes for `batch` sequences of `seq_len` tokens each.
    pub fn kv_bytes(&self, batch: usize, seq_len: usize) -> usize {
        self.kv_bytes_per_token() * batch * seq_len
    }
}

pub fn gib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}
