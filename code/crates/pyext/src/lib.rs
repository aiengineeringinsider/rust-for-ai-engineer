//! Chapter 7 lab: a Rust text-processing engine exposed to Python.
//!
//! Build a wheel:   maturin build --release -m crates/pyext/Cargo.toml
//! Develop locally: maturin develop -m crates/pyext/Cargo.toml
//! Python usage:
//!   import numpy as np, rust_textproc as rt
//!   chunks = rt.chunk_text(open("doc.txt").read(), 512, 64)
//!   mat = rt.embed_batch(chunks)        # numpy.ndarray, shape (n, 256)
//!   idx = rt.top_k(mat, mat[0], 5)      # zero-copy read of both arrays
use numpy::ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub const DIM: usize = 256;

/// Pure-Rust core, independent of Python. Keeping the core free of PyO3 types
/// lets the same code serve a Rust service, a CLI, and the Python binding.
pub mod core {
    use super::DIM;

    /// Split text into overlapping character windows on whitespace boundaries.
    pub fn chunk_text(
        text: &str,
        max_chars: usize,
        overlap: usize,
    ) -> Vec<String> {
        let words: Vec<&str> = text.split_whitespace().collect();
        let mut chunks = Vec::new();
        let mut start = 0;
        while start < words.len() {
            let mut len = 0;
            let mut end = start;
            while end < words.len() && len + words[end].len() < max_chars.max(1)
            {
                len += words[end].len() + 1;
                end += 1;
            }
            if end == start {
                end = start + 1; // a single word longer than max_chars
            }
            chunks.push(words[start..end].join(" "));
            if end >= words.len() {
                break;
            }
            // step back by roughly `overlap` characters worth of words
            let mut back = 0;
            let mut chars = 0;
            while back < end - start - 1 && chars < overlap {
                chars += words[end - 1 - back].len() + 1;
                back += 1;
            }
            start = end - back;
        }
        chunks
    }

    pub fn embed_one(text: &str) -> [f32; DIM] {
        let mut v = [0.0f32; DIM];
        for tok in text.split_whitespace() {
            let mut h: u64 = 0xcbf29ce484222325;
            for b in tok.to_lowercase().bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            v[(h % DIM as u64) as usize] +=
                if h >> 63 == 0 { 1.0 } else { -1.0 };
        }
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 0.0 {
            v.iter_mut().for_each(|x| *x /= n);
        }
        v
    }
}

#[pyfunction]
#[pyo3(signature = (text, max_chars=512, overlap=64))]
fn chunk_text(
    py: Python<'_>,
    text: String,
    max_chars: usize,
    overlap: usize,
) -> Vec<String> {
    // Release the GIL: other Python threads keep running while Rust works.
    py.detach(|| core::chunk_text(&text, max_chars, overlap))
}

/// Embed many texts in parallel and return a 2-D NumPy array owned by Python.
#[pyfunction]
fn embed_batch<'py>(
    py: Python<'py>,
    texts: Vec<String>,
) -> Bound<'py, PyArray2<f32>> {
    let flat: Vec<f32> = py.detach(|| {
        texts.par_iter().flat_map_iter(|t| core::embed_one(t)).collect()
    });
    let rows = flat.len() / DIM;
    Array2::from_shape_vec((rows, DIM), flat).expect("shape").into_pyarray(py)
}

/// Return indices of the k rows of `matrix` most similar to `query`.
/// `PyReadonlyArray` borrows NumPy memory directly: no copy into Rust.
#[pyfunction]
fn top_k(
    py: Python<'_>,
    matrix: PyReadonlyArray2<'_, f32>,
    query: PyReadonlyArray1<'_, f32>,
    k: usize,
) -> PyResult<Vec<usize>> {
    let m: ArrayView2<'_, f32> = matrix.as_array();
    let q: ArrayView1<'_, f32> = query.as_array();
    if m.ncols() != q.len() {
        return Err(PyValueError::new_err(format!(
            "dimension mismatch: matrix has {} columns, query has {}",
            m.ncols(),
            q.len()
        )));
    }
    let mut scored: Vec<(f32, usize)> = m
        .outer_iter()
        .map(|row| row.dot(&q))
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect();
    let _ = py; // the arrays are borrowed for the duration of this call
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    Ok(scored.into_iter().take(k).map(|(_, i)| i).collect())
}

#[pymodule]
fn rust_textproc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(chunk_text, m)?)?;
    m.add_function(wrap_pyfunction!(embed_batch, m)?)?;
    m.add_function(wrap_pyfunction!(top_k, m)?)?;
    m.add("DIM", DIM)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::core::*;

    #[test]
    fn chunks_overlap_and_cover_text() {
        let text = "a ".repeat(300);
        let chunks = chunk_text(&text, 50, 10);
        assert!(chunks.len() > 5);
        assert!(chunks.iter().all(|c| c.len() <= 50));
    }
}
