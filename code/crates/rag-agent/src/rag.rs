//! Hybrid retrieval: BM25 (lexical) + dense vectors (semantic), fused with
//! Reciprocal Rank Fusion, then packed into a context window under a budget.
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Chunk {
    pub id: usize,
    pub doc: String,
    pub text: String,
}

pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() > 1)
        .map(|t| t.to_lowercase())
        .collect()
}

/// Chunk a document into windows of `size` words with `overlap` words shared.
pub fn chunk_document(
    doc: &str,
    text: &str,
    size: usize,
    overlap: usize,
    next_id: &mut usize,
) -> Vec<Chunk> {
    assert!(overlap < size, "overlap must be smaller than chunk size");
    let words: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();
    let mut start = 0;
    while start < words.len() {
        let end = (start + size).min(words.len());
        out.push(Chunk {
            id: *next_id,
            doc: doc.to_string(),
            text: words[start..end].join(" "),
        });
        *next_id += 1;
        if end == words.len() {
            break;
        }
        start = end - overlap;
    }
    out
}

/// Okapi BM25 with the usual k1 = 1.2, b = 0.75 defaults.
pub struct Bm25 {
    postings: HashMap<String, Vec<(usize, u32)>>, // term -> (chunk index, tf)
    doc_len: Vec<usize>,
    avg_len: f32,
    k1: f32,
    b: f32,
}

impl Bm25 {
    pub fn build(chunks: &[Chunk]) -> Self {
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut doc_len = Vec::with_capacity(chunks.len());
        for (i, c) in chunks.iter().enumerate() {
            let toks = tokenize(&c.text);
            doc_len.push(toks.len());
            let mut tf: HashMap<String, u32> = HashMap::new();
            for t in toks {
                *tf.entry(t).or_default() += 1;
            }
            for (t, f) in tf {
                postings.entry(t).or_default().push((i, f));
            }
        }
        let avg_len =
            doc_len.iter().sum::<usize>() as f32 / doc_len.len().max(1) as f32;
        Self { postings, doc_len, avg_len, k1: 1.2, b: 0.75 }
    }

    pub fn search(&self, query: &str, k: usize) -> Vec<(usize, f32)> {
        let n = self.doc_len.len() as f32;
        let mut scores: HashMap<usize, f32> = HashMap::new();
        for term in tokenize(query) {
            let Some(plist) = self.postings.get(&term) else {
                continue;
            };
            let df = plist.len() as f32;
            let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
            for &(i, tf) in plist {
                let tf = tf as f32;
                let norm = self.k1
                    * (1.0 - self.b
                        + self.b * self.doc_len[i] as f32 / self.avg_len);
                *scores.entry(i).or_default() +=
                    idf * tf * (self.k1 + 1.0) / (tf + norm);
            }
        }
        top_k(scores.into_iter().collect(), k)
    }
}

/// Brute-force dense index (exact cosine). Fine up to ~1e5 vectors per shard;
/// beyond that use an ANN index (HNSW) in Qdrant or pgvector.
pub struct DenseIndex {
    dim: usize,
    vectors: Vec<f32>,
}

impl DenseIndex {
    pub fn build(chunks: &[Chunk], embed: impl Fn(&str) -> Vec<f32>) -> Self {
        let mut vectors = Vec::new();
        let mut dim = 0;
        for c in chunks {
            let v = embed(&c.text);
            dim = v.len();
            vectors.extend(v);
        }
        Self { dim, vectors }
    }

    pub fn search(&self, q: &[f32], k: usize) -> Vec<(usize, f32)> {
        let scored = self
            .vectors
            .chunks_exact(self.dim)
            .enumerate()
            .map(|(i, v)| (i, v.iter().zip(q).map(|(a, b)| a * b).sum::<f32>()))
            .collect();
        top_k(scored, k)
    }
}

fn top_k(mut v: Vec<(usize, f32)>, k: usize) -> Vec<(usize, f32)> {
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(k);
    v
}

/// Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank(d)).
/// Uses ranks, not raw scores, so BM25 and cosine need no calibration.
pub fn rrf(
    lists: &[Vec<(usize, f32)>],
    k: f32,
    top: usize,
) -> Vec<(usize, f32)> {
    let mut fused: HashMap<usize, f32> = HashMap::new();
    for list in lists {
        for (rank, (id, _)) in list.iter().enumerate() {
            *fused.entry(*id).or_default() += 1.0 / (k + rank as f32 + 1.0);
        }
    }
    top_k(fused.into_iter().collect(), top)
}

/// Pack retrieved chunks into a prompt context without exceeding a budget
/// (approximated in words here; use the model tokenizer in production).
pub fn build_context(
    chunks: &[Chunk],
    ranked: &[(usize, f32)],
    budget_words: usize,
) -> String {
    let mut out = String::new();
    let mut used = 0;
    for (i, _) in ranked {
        let c = &chunks[*i];
        let n = c.text.split_whitespace().count();
        if used + n > budget_words {
            break;
        }
        out.push_str(&format!("[source: {} #{}]\n{}\n\n", c.doc, c.id, c.text));
        used += n;
    }
    out
}

/// Hashing-trick embedding used for the runnable demo. Replace with a real
/// embedding model (Candle BERT, ONNX via `ort`, or an embedding API).
pub fn toy_embed(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; 128];
    for t in tokenize(text) {
        let h = t.bytes().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ b as u64).wrapping_mul(0x100000001b3)
        });
        v[(h % 128) as usize] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    v.iter().map(|x| x / n).collect()
}
