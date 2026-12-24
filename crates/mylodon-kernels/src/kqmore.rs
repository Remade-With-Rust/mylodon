//! llama.cpp `Q8_0` and `Q5_K` weights on the device: read in place by the decode product, as
//! [`crate::kq4`] and [`crate::kq6`] read `Q4_K` and `Q6_K`, where they were expanded to `bf16` at
//! import and then quantised again to NF4 at load.
//!
//! - `Q8_0`: 32 weights a 34-byte block, an `f16` `d` then 32 `int8` codes; a weight is `d * q`.
//!   34 bytes is not a whole number of words, so the blocks are re-laid on 36 ([`relay_q8`]):
//!   word 0 `d` in its low half, words 1-8 the codes.
//! - `Q5_K`: 256 weights a 176-byte block (44 words, read as the file holds it): `Q4_K`'s header
//!   (`d`, `dmin`, twelve bytes of 6-bit scales and mins), 32 bytes of fifth bits, 128 of low
//!   nibbles; a weight is `d * sc * q - dmin * m`.
//!
//! A decode step and a prompt of a few tokens read the codes ([`gemv_many_on`]: the same sums for
//! every token count, so a prompt's rows are a decode step's bit for bit); a longer prompt the
//! tensor-core product reading them ([`gemm_tc_on`], `gemm_tc_kq8` / `gemm_tc_kq5`: each weight
//! expanded inside the product, no expanded copy).

use mylodon_core::{Error, F16};

pub use crate::backend::KqMore;
use crate::backend::{Backend, Buffer};
use crate::wave1::Wave;

/// Bytes in a file block.
#[must_use]
pub fn block_bytes(kind: KqMore) -> usize {
    match kind {
        KqMore::Q8 => 34,
        KqMore::Q5 => 176,
    }
}

/// `raw`'s `Q8_0` file blocks as device blocks (36 bytes: `d`, two bytes of padding, the codes).
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not whole blocks.
pub fn relay_q8(raw: &[u8]) -> Result<Vec<u8>, Error> {
    if !raw.len().is_multiple_of(34) {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0u8; raw.len() / 34 * 36];
    for (block, laid) in raw.as_chunks::<34>().0.iter().zip(out.as_chunks_mut::<36>().0) {
        laid[0..2].copy_from_slice(&block[0..2]);
        laid[4..36].copy_from_slice(&block[2..34]);
    }
    Ok(out)
}

/// llama.cpp's `get_scale_min_k4`: sub-block `j`'s 6-bit scale and min from the twelve bytes.
fn scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn half(lo: u8, hi: u8) -> f32 {
    F16::from_bits(u16::from_le_bytes([lo, hi])).to_f32()
}

/// `raw`'s (file blocks') weights as `f32`: the oracle of the device's entries, and llama.cpp's
/// `dequantize_row_q8_0` / `dequantize_row_q5_K` value for value.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not whole blocks.
pub fn dequantize_host(kind: KqMore, raw: &[u8]) -> Result<Vec<f32>, Error> {
    let bytes = block_bytes(kind);
    if !raw.len().is_multiple_of(bytes) {
        return Err(Error::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(raw.len() / bytes * kind.values());
    match kind {
        KqMore::Q8 => {
            for block in raw.as_chunks::<34>().0 {
                let d = half(block[0], block[1]);
                out.extend(block[2..].iter().map(|&q| f32::from(i8::from_le_bytes([q])) * d));
            }
        }
        KqMore::Q5 => {
            for block in raw.as_chunks::<176>().0 {
                let (d, dmin) = (half(block[0], block[1]), half(block[2], block[3]));
                let (scales, qh, ql) = (&block[4..16], &block[16..48], &block[48..176]);
                let mut w = [0.0f32; 256];
                for j in 0..4 {
                    let ((s0, m0), (s1, m1)) = (scale_min(2 * j, scales), scale_min(2 * j + 1, scales));
                    let (d1, n1, d2, n2) =
                        (d * f32::from(s0), dmin * f32::from(m0), d * f32::from(s1), dmin * f32::from(m1));
                    let (u1, u2) = (1u8 << (2 * j), 2u8 << (2 * j));
                    for l in 0..32 {
                        let q = ql[32 * j + l];
                        let lo = (q & 15) + if qh[l] & u1 != 0 { 16 } else { 0 };
                        let hi = (q >> 4) + if qh[l] & u2 != 0 { 16 } else { 0 };
                        w[64 * j + l] = d1 * f32::from(lo) - n1;
                        w[64 * j + 32 + l] = d2 * f32::from(hi) - n2;
                    }
                }
                out.extend_from_slice(&w);
            }
        }
    }
    Ok(out)
}

/// A `Q8_0` or `Q5_K` tensor on a backend: its blocks as words (`Q8_0` as [`relay_q8`] lays them),
/// and off CUDA a host copy of the file's blocks for the expansion there.
pub struct KqMoreBuffers {
    pub(crate) raw: Buffer<i32>,
    numel: usize,
    kind: KqMore,
    host: Option<Vec<u8>>,
}

impl KqMoreBuffers {
    /// Elements in the tensor.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// The block type.
    #[must_use]
    pub fn kind(&self) -> KqMore {
        self.kind
    }

    /// The blocks' device words.
    #[must_use]
    pub fn raw(&self) -> &Buffer<i32> {
        &self.raw
    }

    /// Bytes this state holds on the device.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.raw.bytes()
    }
}

/// Upload a `kind` tensor of `numel` weights from its file bytes.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not `numel` weights of whole blocks, upload errors.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn upload(be: &Backend, kind: KqMore, raw: &[u8], numel: usize) -> Result<KqMoreBuffers, Error> {
    if numel == 0 {
        return Err(Error::Empty);
    }
    if !numel.is_multiple_of(kind.values()) || raw.len() != numel / kind.values() * block_bytes(kind) {
        return Err(Error::ShapeMismatch);
    }
    let words = match kind {
        KqMore::Q8 => be.upload_le_words(&relay_q8(raw)?)?,
        KqMore::Q5 => be.upload_le_words(raw)?,
    };
    let cuda = matches!(be.lowering(), crate::Lowering::Nvptx | crate::Lowering::Nvvm);
    Ok(KqMoreBuffers { raw: words, numel, kind, host: (!cuda).then(|| raw.to_vec()) })
}

/// The tensor expanded into `out` (`numel` elements of `T`).
///
/// # Errors
/// [`Error::ShapeMismatch`] when `out` is not `numel` long; launch errors.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn dequantize_on<T: Wave>(be: &Backend, q: &KqMoreBuffers, out: &mut Buffer<T>) -> Result<(), Error> {
    if out.len() != q.numel {
        return Err(Error::ShapeMismatch);
    }
    if be.try_dq_kq_more(q.kind, &q.raw, q.numel, out)? {
        return Ok(());
    }
    let Some(host) = &q.host else { return Err(Error::LoweringUnavailable) };
    if be.lowering() == crate::Lowering::SpirV {
        crate::slow::note(
            "a weight unpacked on the CPU and sent to the card ({a} weights, {b} a block)",
            q.numel,
            q.kind.values(),
        );
    }
    let wide: Vec<T> = dequantize_host(q.kind, host)?.into_iter().map(T::from_f32).collect();
    be.write(out, &wide)
}

/// `y = W · x` for one token, `W` this `[n, k]` tensor read in place. `Ok(false)` where that does
/// not run (the CPU, exact mode on Vulkan, not `bf16`): the caller expands the weight.
///
/// # Errors
/// Shape errors, launch errors.
#[allow(clippy::many_single_char_names, reason = "the names are the maths")]
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn gemv_on<T: Wave>(
    be: &Backend,
    q: &KqMoreBuffers,
    (n, k): (usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemv_kq_more(q.kind, (1, n, k), (&q.raw, q.numel), x, y)
}

/// `y = x · Wᵀ` for a longer prompt's `m` tokens on tensor cores, `W` this `[n, k]` tensor read
/// in place: each weight expanded inside the product to the `bf16` [`dequantize_on`] writes, with
/// no expanded copy written or read. `Ok(false)` where that does not run: the caller expands the
/// weight.
///
/// # Errors
/// Shape errors, launch errors.
#[allow(clippy::many_single_char_names, reason = "the names are the maths")]
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn gemm_tc_on<T: Wave>(
    be: &Backend,
    q: &KqMoreBuffers,
    (m, n, k): (usize, usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemm_tc_kq_more(q.kind, (m, n, k), &q.raw, x, y)
}

/// `y = x · Wᵀ` for `m` tokens, `W` this `[n, k]` tensor read in place, each token's row
/// [`gemv_on`]'s bit for bit. `Ok(false)` where that does not run: the caller expands the weight.
///
/// # Errors
/// Shape errors, launch errors.
#[allow(clippy::many_single_char_names, reason = "the names are the maths")]
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn gemv_many_on<T: Wave>(
    be: &Backend,
    q: &KqMoreBuffers,
    (m, n, k): (usize, usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemv_kq_more(q.kind, (m, n, k), (&q.raw, q.numel), x, y)
}
