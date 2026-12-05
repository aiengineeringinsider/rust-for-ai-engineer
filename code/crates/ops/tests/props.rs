use ops::model_guard::{ModelError, tiny_safetensors, validate_safetensors};
use proptest::prelude::*;

#[test]
fn accepts_valid_file() {
    assert_eq!(validate_safetensors(&tiny_safetensors()), Ok(1));
}

#[test]
fn rejects_out_of_bounds_offsets() {
    let header =
        br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,4096]}}"#;
    let mut f = (header.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(header);
    f.extend_from_slice(&[0u8; 16]);
    assert_eq!(
        validate_safetensors(&f),
        Err(ModelError::BadOffsets("w".into()))
    );
}

proptest! {
    // The validator must never panic on arbitrary bytes: attackers control them.
    #[test]
    fn never_panics_on_random_bytes(bytes in proptest::collection::vec(any::<u8>(), 0..512)) {
        let _ = validate_safetensors(&bytes);
    }

    // Flipping any single byte of a valid file must not be silently accepted
    // as a *different* valid layout with out-of-bounds data.
    #[test]
    fn mutations_are_safe(pos in 0usize..96, val in any::<u8>()) {
        let mut f = tiny_safetensors();
        let i = pos % f.len();
        f[i] = val;
        if let Ok(n) = validate_safetensors(&f) { prop_assert!(n <= 1); }
    }
}
