//! Secure model loading: pin the artifact hash and validate the safetensors
//! header before any tensor bytes are trusted. A model file is untrusted input.
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use thiserror::Error;

const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

#[derive(Debug, Error, PartialEq)]
pub enum ModelError {
    #[error("file shorter than the 8-byte header length prefix")]
    Truncated,
    #[error("header length {0} exceeds limit or file size")]
    HeaderTooLarge(u64),
    #[error("header is not valid JSON: {0}")]
    BadHeader(String),
    #[error("tensor {0}: offsets out of bounds or overlapping")]
    BadOffsets(String),
    #[error("tensor {0}: shape and dtype do not match byte length")]
    ShapeMismatch(String),
    #[error("sha256 mismatch: expected {expected}, got {actual}")]
    HashMismatch { expected: String, actual: String },
}

#[derive(Debug, Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

fn dtype_size(d: &str) -> Option<u64> {
    Some(match d {
        "F64" | "I64" | "U64" => 8,
        "F32" | "I32" | "U32" => 4,
        "F16" | "BF16" | "I16" | "U16" => 2,
        "I8" | "U8" | "BOOL" | "F8_E4M3" | "F8_E5M2" => 1,
        _ => return None,
    })
}

/// Validate a safetensors buffer's header against its payload. Never panics,
/// whatever the input bytes are (property-tested).
pub fn validate_safetensors(bytes: &[u8]) -> Result<usize, ModelError> {
    if bytes.len() < 8 {
        return Err(ModelError::Truncated);
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if n > MAX_HEADER_BYTES || n > (bytes.len() as u64 - 8) {
        return Err(ModelError::HeaderTooLarge(n));
    }
    let header = &bytes[8..8 + n as usize];
    let mut map: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(header)
            .map_err(|e| ModelError::BadHeader(e.to_string()))?;
    map.remove("__metadata__");
    let payload_len = bytes.len() as u64 - 8 - n;
    let mut spans: Vec<(u64, u64, String)> = Vec::new();
    for (name, v) in map {
        let info: TensorInfo = serde_json::from_value(v)
            .map_err(|e| ModelError::BadHeader(e.to_string()))?;
        let [start, end] = info.data_offsets;
        if start > end || end > payload_len {
            return Err(ModelError::BadOffsets(name));
        }
        let elems =
            info.shape.iter().try_fold(1u64, |acc, d| acc.checked_mul(*d));
        let expected = dtype_size(&info.dtype)
            .zip(elems)
            .and_then(|(s, e)| s.checked_mul(e));
        if expected != Some(end - start) {
            return Err(ModelError::ShapeMismatch(name));
        }
        spans.push((start, end, name));
    }
    spans.sort();
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(ModelError::BadOffsets(w[1].2.clone()));
        }
    }
    Ok(spans.len())
}

/// Stream-hash a file and compare with the pinned digest from the model registry.
pub fn verify_sha256(path: &Path, expected_hex: &str) -> anyhow::Result<()> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let actual = hex::encode(h.finalize());
    if !actual.eq_ignore_ascii_case(expected_hex) {
        return Err(ModelError::HashMismatch {
            expected: expected_hex.into(),
            actual,
        }
        .into());
    }
    Ok(())
}

/// Build a minimal valid safetensors file in memory (used by tests and demo).
pub fn tiny_safetensors() -> Vec<u8> {
    let header =
        br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header);
    out.extend_from_slice(&[0u8; 16]);
    out
}
