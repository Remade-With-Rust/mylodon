//! llama.cpp `Q6_K` weights on the device: six bits a weight read in place by the decode product,
//! where a dense `bf16` copy was sixteen.
//!
//! A file block is 210 bytes for 256 weights: 128 bytes of low nibbles, 64 of high two-bit pairs,
//! sixteen `int8` scales and an `f16` `d`; a weight is `(d * sc) * (code - 32)`. 210 is not a whole
//! number of words, so the blocks are re-laid on 224 bytes ([`relay`]) for aligned reads: word 0
//! `d`, words 4-7 the scales, 8-23 the high bits, 24-55 the low ones.

use mylodon_core::{Error, F16};

use crate::backend::{Backend, Buffer};
use crate::wave1::Wave;

/// Weights in a block.
pub const VALUES: usize = 256;
/// Bytes in a file block.
pub const BLOCK: usize = 210;
/// Bytes in a device block.
pub const LAID: usize = 224;

/// `raw`'s file blocks as device blocks.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not whole blocks.
pub fn relay(raw: &[u8]) -> Result<Vec<u8>, Error> {
    if !raw.len().is_multiple_of(BLOCK) {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0u8; raw.len() / BLOCK * LAID];
    for (block, laid) in raw.as_chunks::<BLOCK>().0.iter().zip(out.as_chunks_mut::<LAID>().0) {
        laid[0..2].copy_from_slice(&block[208..210]);
        laid[16..32].copy_from_slice(&block[192..208]);
        laid[32..96].copy_from_slice(&block[128..192]);
        laid[96..224].copy_from_slice(&block[0..128]);
    }
    Ok(out)
}

/// `raw`'s (file blocks') weights as `f32`: the oracle of the device's entries, and llama.cpp's
/// `dequantize_row_q6_K` value for value.
///
/// # Errors
/// As [`relay`].
pub fn dequantize_host(raw: &[u8]) -> Result<Vec<f32>, Error> {
    if !raw.len().is_multiple_of(BLOCK) {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0.0f32; raw.len() / BLOCK * VALUES];
    for (block, w) in raw.as_chunks::<BLOCK>().0.iter().zip(out.as_chunks_mut::<VALUES>().0) {
        let d = F16::from_bits(u16::from_le_bytes([block[208], block[209]])).to_f32();
        for half in 0..2 {
            for l in 0..32 {
                let (ql0, ql1, qh) = (block[half * 64 + l], block[half * 64 + 32 + l], block[128 + half * 32 + l]);
                let codes = [
                    (ql0 & 15) | ((qh & 3) << 4),
                    (ql1 & 15) | (((qh >> 2) & 3) << 4),
                    (ql0 >> 4) | (((qh >> 4) & 3) << 4),
                    (ql1 >> 4) | (((qh >> 6) & 3) << 4),
                ];
                for (s, code) in codes.into_iter().enumerate() {
                    let sc = f32::from(i8::from_le_bytes([block[192 + half * 8 + l / 16 + 2 * s]]));
                    w[half * 128 + 32 * s + l] = d * sc * f32::from(i16::from(code) - 32);
                }
            }
        }
    }
    Ok(out)
}

/// A `Q6_K` tensor on a backend: its blocks as [`relay`] lays them, as words.
pub struct Kq6Buffers {
    pub(crate) raw: Buffer<i32>,
    numel: usize,
}

impl Kq6Buffers {
    /// Elements in the tensor.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// The blocks' words on the device (for a product written at an offset:
    /// [`crate::backend::Backend::try_gemv_kq_at`]).
    #[must_use]
    pub fn raw(&self) -> &crate::backend::Buffer<i32> {
        &self.raw
    }

    /// Bytes this state holds on the device.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.raw.bytes()
    }
}

/// Upload a `Q6_K` tensor of `numel` weights from its file bytes.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not `numel / 256` blocks, upload errors.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn upload(be: &Backend, raw: &[u8], numel: usize) -> Result<Kq6Buffers, Error> {
    if numel == 0 {
        return Err(Error::Empty);
    }
    if !numel.is_multiple_of(VALUES) || raw.len() != numel / VALUES * BLOCK {
        return Err(Error::ShapeMismatch);
    }
    Ok(Kq6Buffers { raw: be.upload_le_words(&relay(raw)?)?, numel })
}

/// `y = x · Wᵀ` for `m` tokens (`x` `[m, k]`, `y` `[m, n]`), `W` this `[n, k]` tensor read in place
/// ([`Backend::try_gemv_kq_many`]): each token's row the single-token product's bits. `Ok(false)`
/// where that does not run.
///
/// # Errors
/// Shape errors, launch errors.
#[allow(clippy::many_single_char_names, reason = "the names are the maths")]
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn gemv_many_on<T: Wave>(
    be: &Backend,
    q: &Kq6Buffers,
    (m, n, k): (usize, usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemv_kq_many((m, n, k), (&q.raw, true), x, y)
}

/// `y = x · Wᵀ` on tensor cores for `m` tokens, `W` this `[n, k]` tensor read in place
/// ([`Backend::try_gemm_tc_kq`]): each weight expanded inside the product to the `bf16`
/// [`dequantize_kq6_on`] writes. `Ok(false)` where that does not run.
///
/// # Errors
/// Shape errors, launch errors.
#[allow(clippy::many_single_char_names, reason = "the names are the maths")]
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn gemm_tc_on<T: Wave>(
    be: &Backend,
    q: &Kq6Buffers,
    (m, n, k): (usize, usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemm_tc_kq((m, n, k), (&q.raw, true), x, y)
}

/// The tensor expanded into `out` (`numel` elements of `T`), on the device.
///
/// # Errors
/// Shape errors, launch errors; [`Error::LoweringUnavailable`] off the CUDA tensor-core module.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn dequantize_kq6_on<T: Wave>(be: &Backend, q: &Kq6Buffers, out: &mut Buffer<T>) -> Result<(), Error> {
    if out.len() != q.numel {
        return Err(Error::ShapeMismatch);
    }
    if be.try_dq_kq6(q, out)? { Ok(()) } else { Err(Error::LoweringUnavailable) }
}
