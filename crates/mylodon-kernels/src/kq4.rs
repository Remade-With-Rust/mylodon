//! llama.cpp `Q4_K` weights on the device, as the file holds them: a tensor's 144-byte blocks are
//! uploaded unchanged and nothing else is held. A weight is `scale * code + offset`, the `(scale,
//! offset)` pair of its 32-weight sub-block decoded from the block's own sixteen header bytes where
//! a product reads it -- llama.cpp's `d * sc * q - dmin * m`, with the same two roundings. (A first
//! version kept the pairs as `f32` beside the blocks: two more bits a weight on the device, and
//! 0.78 GB more read a token on Qwen3-4B.)
//!
//! A block is 256 weights: an `f16` `d`, an `f16` `dmin`, twelve bytes packing eight 6-bit scales
//! and eight 6-bit mins, then 128 bytes of codes (byte `l` of a 64-weight group holds weight `l` in
//! its low nibble and weight `32 + l` in its high one).

use mylodon_core::{Error, F16};

use crate::backend::{Backend, Buffer};
use crate::wave1::Wave;

/// Weights in a block.
pub const VALUES: usize = 256;
/// Bytes in a block.
pub const BLOCK: usize = 144;

/// Sub-block `j`'s 6-bit scale and min, from a block's twelve packed bytes (llama.cpp's
/// `get_scale_min_k4`).
fn scale_min(packed: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (packed[j] & 63, packed[j + 4] & 63)
    } else {
        ((packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4), (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4))
    }
}

/// The `(scale, offset)` pairs of `raw`'s sub-blocks, in order: sixteen `f32` a block, `scale =
/// d * sc` and `offset = -(dmin * m)`.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not whole blocks.
pub fn pairs(raw: &[u8]) -> Result<Vec<f32>, Error> {
    if !raw.len().is_multiple_of(BLOCK) {
        return Err(Error::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(raw.len() / BLOCK * 16);
    for block in raw.as_chunks::<BLOCK>().0 {
        let d = F16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let dmin = F16::from_bits(u16::from_le_bytes([block[2], block[3]])).to_f32();
        for j in 0..8 {
            let (sc, m) = scale_min(&block[4..16], j);
            out.push(d * f32::from(sc));
            out.push(-(dmin * f32::from(m)));
        }
    }
    Ok(out)
}

/// `raw`'s weights as `f32`, from the pairs: the oracle of the device's entries, and llama.cpp's
/// `dequantize_row_q4_K` value for value.
///
/// # Errors
/// As [`pairs`].
pub fn dequantize_host(raw: &[u8]) -> Result<Vec<f32>, Error> {
    let so = pairs(raw)?;
    let mut out = vec![0.0f32; raw.len() / BLOCK * VALUES];
    for (b, block) in raw.as_chunks::<BLOCK>().0.iter().enumerate() {
        for g in 0..4 {
            let p = &so[b * 16 + g * 4..b * 16 + g * 4 + 4];
            for l in 0..32 {
                let byte = block[16 + g * 32 + l];
                out[b * VALUES + g * 64 + l] = p[0] * f32::from(byte & 15) + p[1];
                out[b * VALUES + g * 64 + 32 + l] = p[2] * f32::from(byte >> 4) + p[3];
            }
        }
    }
    Ok(out)
}

/// A `Q4_K` tensor on a backend: the file's blocks, as words.
pub struct Kq4Buffers {
    pub(crate) raw: Buffer<i32>,
    numel: usize,
}

impl Kq4Buffers {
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

/// Upload a `Q4_K` tensor of `numel` weights from its file bytes.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `raw` is not `numel / 256` blocks, upload errors.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn upload(be: &Backend, raw: &[u8], numel: usize) -> Result<Kq4Buffers, Error> {
    if numel == 0 {
        return Err(Error::Empty);
    }
    if !numel.is_multiple_of(VALUES) || raw.len() != numel / VALUES * BLOCK {
        return Err(Error::ShapeMismatch);
    }
    Ok(Kq4Buffers { raw: be.upload_le_words(raw)?, numel })
}

/// Rows of a group in [`by_lane`]'s order.
pub const LANE_ROWS: usize = 16;

/// A `[n, k]` tensor's blocks in the order the Vulkan kernels' lanes read them: for each 16 rows and 256 of
/// `k`, the rows' 16 headers (16 bytes each), then for each 64 of `k` the rows' 32 code units of 16 bytes,
/// a row's two side by side. A subgroup of the prompt's product then loads 512 bytes in one piece, where the
/// file's order has them in 16 places. The same size and the same bytes, moved.
///
/// # Errors
/// [`Error::ShapeMismatch`] unless `raw` is `n · k / 256` blocks, `n` a multiple of 16 and `k` of 256.
pub fn by_lane(raw: &[u8], (n, k): (usize, usize)) -> Result<Vec<u8>, Error> {
    const UNIT: usize = 16;
    const UNITS: usize = BLOCK / UNIT;
    let blocks = k / VALUES;
    if !n.is_multiple_of(LANE_ROWS) || !k.is_multiple_of(VALUES) || n * blocks == 0 || raw.len() != n * blocks * BLOCK {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0u8; raw.len()];
    // A group of rows is one stretch of both, so the threads share nothing.
    let stretch = LANE_ROWS * blocks * BLOCK;
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(8);
    let share = (n / LANE_ROWS).div_ceil(threads) * stretch;
    std::thread::scope(|scope| {
        for (to, from) in out.chunks_mut(share).zip(raw.chunks(share)) {
            scope.spawn(move || {
                for (to, from) in to.chunks_exact_mut(stretch).zip(from.chunks_exact(stretch)) {
                    for (i, block) in from.as_chunks::<BLOCK>().0.iter().enumerate() {
                        let (r, b) = (i / blocks, i % blocks);
                        let group = &mut to[b * LANE_ROWS * BLOCK..][..LANE_ROWS * BLOCK];
                        for (u, unit) in block.as_chunks::<UNIT>().0.iter().enumerate().take(UNITS) {
                            let at = if u == 0 {
                                r
                            } else {
                                LANE_ROWS + (u - 1) / 2 * 2 * LANE_ROWS + 2 * r + (u - 1) % 2
                            };
                            group[at * UNIT..][..UNIT].copy_from_slice(unit);
                        }
                    }
                }
            });
        }
    });
    Ok(out)
}

/// Whether a block of `raw` (file blocks) has a `d` or a sub-block's scale `d · sc` of a quarter or more, in size:
/// past what the Vulkan prompt tiles' cheap unpacking carries (`2^18` times it must stay in `f16`). NaN counts.
#[must_use]
pub fn wide_scales(raw: &[u8]) -> bool {
    raw.as_chunks::<BLOCK>().0.iter().any(|b| {
        let d = F16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32().abs();
        // The scales are below 64: only a block whose `d` could pass needs its own looked at.
        let largest = |b: &[u8; BLOCK]| {
            (0..4).map(|j| (b[4 + j] & 63).max((b[12 + j] & 15) | ((b[4 + j] >> 6) << 4))).max().unwrap_or(0)
        };
        // Written so that a NaN is not small.
        let small = |v: f32| v < 0.2499;
        !small(d * 63.0) && !small(d * f32::from(largest(b)).max(1.0))
    })
}

/// [`upload`] of a `[n, k]` tensor, in the order its backend's kernels read best: [`by_lane`]'s on Vulkan where
/// [`Backend::reads_lane_order`], else the file's. Every Vulkan kernel that reads the blocks knows which by the
/// buffer itself, and one that cannot read it fails rather than misread it.
///
/// # Errors
/// As [`upload`].
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn upload_rows(be: &Backend, raw: &[u8], (n, k): (usize, usize)) -> Result<Kq4Buffers, Error> {
    let numel = n * k;
    if numel == 0 {
        return Err(Error::Empty);
    }
    if !numel.is_multiple_of(VALUES) || raw.len() != numel / VALUES * BLOCK {
        return Err(Error::ShapeMismatch);
    }
    // The prompt's product takes whole tiles of 64 columns, so a tensor without them stays as it is.
    if be.reads_lane_order()
        && crate::lora::served_by_codes()
        && n.is_multiple_of(64)
        && k.is_multiple_of(VALUES)
        && let Some(raw) = be.upload_lane_order(&by_lane(raw, (n, k))?, wide_scales(raw))?
    {
        return Ok(Kq4Buffers { raw, numel });
    }
    upload(be, raw, numel)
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
    q: &Kq4Buffers,
    (m, n, k): (usize, usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemv_kq_many((m, n, k), (&q.raw, false), x, y)
}

/// `y = x · Wᵀ` on tensor cores for `m` tokens, `W` this `[n, k]` tensor read in place
/// ([`Backend::try_gemm_tc_kq`]): each weight expanded inside the product to the `bf16`
/// [`dequantize_kq4_on`] writes. `Ok(false)` where that does not run.
///
/// # Errors
/// Shape errors, launch errors.
#[allow(clippy::many_single_char_names, reason = "the names are the maths")]
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn gemm_tc_on<T: Wave>(
    be: &Backend,
    q: &Kq4Buffers,
    (m, n, k): (usize, usize, usize),
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<bool, Error> {
    if q.numel != n * k {
        return Err(Error::ShapeMismatch);
    }
    be.try_gemm_tc_kq((m, n, k), (&q.raw, false), x, y)
}

/// The tensor expanded into `out` (`numel` elements of `T`), on the device.
///
/// # Errors
/// Shape errors, launch errors; [`Error::LoweringUnavailable`] off the CUDA tensor-core module.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn dequantize_kq4_on<T: Wave>(be: &Backend, q: &Kq4Buffers, out: &mut Buffer<T>) -> Result<(), Error> {
    if out.len() != q.numel {
        return Err(Error::ShapeMismatch);
    }
    if be.try_dq_kq4(q, out)? { Ok(()) } else { Err(Error::LoweringUnavailable) }
}

