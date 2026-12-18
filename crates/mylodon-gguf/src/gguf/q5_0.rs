//! `Q5_0` (read only): 32 values a block of 22 bytes -- an `f16` scale `d`, a `u32` of the 32
//! fifth bits, then 16 bytes of low nibbles; value `j` (of the first half) is the low nibble of
//! byte `j` with bit `j` as its fifth, value `j + 16` the high nibble with bit `j + 16`, each
//! `d · (code - 16)` (ggml's `dequantize_row_q5_0`).

use super::half::f16_to_f32;
use mylodon_core::Error;

pub const BLOCK: usize = 32;
const BYTES: usize = 22;

/// Reconstruct `n` values.
///
/// # Errors
/// [`Error::ShapeMismatch`] when the byte length is not a whole number of blocks for `n`.
pub fn dequantize(bytes: &[u8], n: usize) -> Result<Vec<f32>, Error> {
    if !n.is_multiple_of(BLOCK) || bytes.len() != n / BLOCK * BYTES {
        return Err(Error::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(n);
    for block in bytes.as_chunks::<BYTES>().0 {
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let high = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let low = &block[6..];
        let code = |j: usize, nibble: u8| i16::from(nibble | (((high >> j) & 1) as u8) << 4) - 16;
        let mut values = [0.0f32; BLOCK];
        for (j, &b) in low.iter().enumerate() {
            values[j] = d * f32::from(code(j, b & 0x0f));
            values[j + 16] = d * f32::from(code(j + 16, b >> 4));
        }
        out.extend_from_slice(&values);
    }
    Ok(out)
}

