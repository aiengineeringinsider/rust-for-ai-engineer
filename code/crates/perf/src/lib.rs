//! Chapter 4 lab: performance techniques that matter in AI data paths.

/// Static dispatch: the compiler generates one copy of `score_all` per scorer
/// type and can inline `score`. No vtable, no indirect call.
pub trait Scorer {
    fn score(&self, a: &[f32], b: &[f32]) -> f32;
}

pub struct Dot;
pub struct Cosine;

impl Scorer for Dot {
    #[inline]
    fn score(&self, a: &[f32], b: &[f32]) -> f32 {
        dot(a, b)
    }
}

impl Scorer for Cosine {
    #[inline]
    fn score(&self, a: &[f32], b: &[f32]) -> f32 {
        let denom = (dot(a, a) * dot(b, b)).sqrt();
        if denom == 0.0 { 0.0 } else { dot(a, b) / denom }
    }
}

/// Generic (monomorphized) version.
pub fn score_all<S: Scorer>(
    s: &S,
    query: &[f32],
    docs: &[Vec<f32>],
) -> Vec<f32> {
    docs.iter().map(|d| s.score(query, d)).collect()
}

/// Dynamic dispatch: one compiled body, an indirect call per document.
pub fn score_all_dyn(
    s: &dyn Scorer,
    query: &[f32],
    docs: &[Vec<f32>],
) -> Vec<f32> {
    docs.iter().map(|d| s.score(query, d)).collect()
}

/// Dot product written so LLVM can auto-vectorize it: fixed-width chunks with
/// independent accumulators break the floating-point dependency chain.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem: f32 = chunks_a
        .remainder()
        .iter()
        .zip(chunks_b.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    acc.iter().sum::<f32>() + rem
}

/// Naive scalar dot product (single accumulator) for comparison.
pub fn dot_naive(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Embeddings stored as one contiguous row-major buffer ("structure of arrays"
/// for the batch). Iterating rows walks memory linearly: cache friendly.
pub struct EmbeddingMatrix {
    dim: usize,
    data: Vec<f32>,
}

impl EmbeddingMatrix {
    pub fn new(dim: usize, rows: usize) -> Self {
        Self { dim, data: vec![0.0; dim * rows] }
    }

    pub fn from_fn(
        dim: usize,
        rows: usize,
        f: impl Fn(usize, usize) -> f32,
    ) -> Self {
        let mut data = Vec::with_capacity(dim * rows);
        for r in 0..rows {
            for c in 0..dim {
                data.push(f(r, c));
            }
        }
        Self { dim, data }
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.dim..(i + 1) * self.dim]
    }

    pub fn rows(&self) -> usize {
        self.data.len() / self.dim
    }

    /// Top-k by dot product with a reusable scratch buffer (no per-call allocation).
    pub fn top_k(
        &self,
        query: &[f32],
        k: usize,
        scratch: &mut Vec<(f32, usize)>,
    ) -> Vec<usize> {
        scratch.clear();
        scratch.extend((0..self.rows()).map(|i| (dot(query, self.row(i)), i)));
        let k = k.min(scratch.len());
        if k == 0 {
            return Vec::new();
        }
        scratch.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
        let mut top: Vec<(f32, usize)> = scratch[..k].to_vec();
        top.sort_by(|a, b| b.0.total_cmp(&a.0));
        top.into_iter().map(|(_, i)| i).collect()
    }
}

/// Zero-copy line splitter for JSONL-like input: yields `&str` slices into the
/// original buffer instead of allocating a `String` per record.
pub fn split_records(buf: &str) -> impl Iterator<Item = &str> {
    buf.lines().map(str::trim).filter(|l| !l.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_matches_naive() {
        let a: Vec<f32> = (0..37).map(|i| i as f32 * 0.5).collect();
        let b: Vec<f32> = (0..37).map(|i| 1.0 - i as f32 * 0.25).collect();
        assert!((dot(&a, &b) - dot_naive(&a, &b)).abs() < 1e-2);
    }

    #[test]
    fn top_k_returns_best_rows() {
        let m = EmbeddingMatrix::from_fn(4, 10, |r, _| r as f32);
        let mut scratch = Vec::new();
        assert_eq!(m.top_k(&[1.0; 4], 3, &mut scratch), vec![9, 8, 7]);
    }

    #[test]
    fn split_is_zero_copy() {
        let input = "{\"a\":1}\n\n{\"b\":2}\n";
        let recs: Vec<&str> = split_records(input).collect();
        assert_eq!(recs.len(), 2);
        assert!(std::ptr::eq(recs[0].as_ptr(), input.as_ptr()));
    }
}
