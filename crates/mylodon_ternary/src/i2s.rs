//! `I2_S`: ternary weights at two bits each, as bitnet.cpp's `GGUF` files hold them.
//!
//! A weight is a code: `0` for −1, `1` for 0, `2` for +1 (`3` is not a weight). The tensor
//! `[rows, cols]`, row by row, is cut into blocks of [`BLOCK`] weights; a block is [`GROUP`]
//! bytes, and byte `p` of it holds the block's weights `p`, `32 + p`, `64 + p` and `96 + p` in
//! its bits 7–6, 5–4, 3–2 and 1–0. (So a 32-byte load, shifted by 6, 4, 2 and 0 and masked,
//! is four runs of 32 consecutive weights: the layout is the AVX2 kernel's.) After the
//! `rows · cols / 4` bytes of codes come [`TAIL`] bytes: the tensor's scale as a little-endian
//! `f32`, then 28 unused bytes.
//!
//! A row must be a whole number of blocks (`cols % 128 == 0`): the reference's kernels walk a
//! row block by block from `row · cols / 4`, and its own handling of a ragged row is not
//! consistent between its reader and its size rule. Every `BitNet` projection is.

use crate::Error;

/// Weights in a block.
pub const BLOCK: usize = 128;
/// Bytes in a block (four weights a byte).
pub const GROUP: usize = 32;
/// Bytes after the codes: the scale (`f32`, little-endian), then padding.
pub const TAIL: usize = 32;

/// The bytes an `I2_S` tensor of `n` weights takes (`ggml_nbytes`: `n / 4 + 32`).
#[must_use]
pub const fn packed_len(n: usize) -> usize {
    n / 4 + TAIL
}

fn check(rows: usize, cols: usize) -> Result<usize, Error> {
    if cols == 0 || !cols.is_multiple_of(BLOCK) {
        return Err(Error::Shape);
    }
    rows.checked_mul(cols).ok_or(Error::Shape)
}

/// Pack `trits` (`[rows, cols]`, each −1, 0 or +1) and their `scale`: [`packed_len`] bytes.
///
/// # Errors
/// [`Error::Shape`] when `trits` is not `rows · cols` long or `cols` is not a multiple of
/// [`BLOCK`]; [`Error::Code`] on a value that is not −1, 0 or +1.
pub fn pack(trits: &[i8], rows: usize, cols: usize, scale: f32) -> Result<Vec<u8>, Error> {
    let n = check(rows, cols)?;
    if trits.len() != n {
        return Err(Error::Shape);
    }
    let mut out = vec![0u8; packed_len(n)];
    for (bytes, codes) in out[..n / 4].as_chunks_mut::<GROUP>().0.iter_mut().zip(trits.as_chunks::<BLOCK>().0) {
        for (group, run) in codes.as_chunks::<GROUP>().0.iter().enumerate() {
            let shift = 6 - 2 * group;
            for (byte, &t) in bytes.iter_mut().zip(run) {
                if !(-1..=1).contains(&t) {
                    return Err(Error::Code);
                }
                *byte |= (t + 1).cast_unsigned() << shift;
            }
        }
    }
    out[n / 4..n / 4 + 4].copy_from_slice(&scale.to_le_bytes());
    Ok(out)
}

