//! `Q8_0`: 32 values, one `f16` scale, 32 signed codes.

#![allow(clippy::cast_possible_truncation, reason = "the rounded code is clamped to i8")]
#![allow(clippy::cast_sign_loss, reason = "a negative code is stored as its bit pattern")]
#![allow(clippy::cast_possible_wrap, reason = "the stored byte is the i8 bit pattern")]

use super::half::f16_to_f32;
use mylodon_core::Error;

pub const BLOCK: usize = 32;

/// Reconstruct `n` values.
///
/// # Errors
/// [`Error::ShapeMismatch`] when the byte length is not a whole number of blocks.
pub fn dequantize(bytes: &[u8], n: usize) -> Result<Vec<f32>, Error> {
    let blocks = n.div_ceil(BLOCK);
    if bytes.len() != blocks * (2 + BLOCK) {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0.0; n];
    for (index, value) in out.iter_mut().enumerate() {
        let block = index / BLOCK;
        let lane = index % BLOCK;
        let at = block * (2 + BLOCK);
        let scale = f16_to_f32(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        let code = bytes[at + 2 + lane] as i8;
        *value = scale * f32::from(code);
    }
    Ok(out)
}

