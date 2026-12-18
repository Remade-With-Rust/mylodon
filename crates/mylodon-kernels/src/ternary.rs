//! Ternary (`BitNet` b1.58) projections on the device: the `I2_S` codes (`mylodon_ternary::i2s`, two
//! bits a weight) and the tensor's scale, expanded by the dequant row kernels
//! (`mylodon_core::kernel::bitnet::dequant_ternary` / `_t`) into exactly the values a dense
//! upload of the same weights holds -- `r(trit · scale)` -- so every product taken on them is the
//! one it was, at an eighth of a `bf16` weight's memory while it is not being multiplied.

use mylodon_core::Error;
use mylodon_core::kernel::bitnet::TERNARY_TILE;
use mylodon_core::kernel::row::DQ_TERNARY;

use crate::backend::{Backend, Buffer, RowArgs, RowOp};
use crate::census::DEQUANTIZE_TERNARY;
use crate::wave1::Wave;

/// A ternary `[rows, cols]` projection on the device.
pub struct TernaryBuffers {
    /// The `I2_S` codes, four bytes a word (little-endian), `rows · cols / 16` words.
    codes: Buffer<i32>,
    /// What a weight of magnitude one stands for.
    scale: f32,
    rows: usize,
    cols: usize,
}

impl TernaryBuffers {
    /// Elements in the tensor.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.rows * self.cols
    }

    /// The tensor's scale.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// `(rows, cols)`.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// The code words, as the fused products read them.
    #[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "read by the CUDA products only"))]
    pub(crate) fn codes(&self) -> &Buffer<i32> {
        &self.codes
    }

    /// Bytes this state holds on the device.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.codes.bytes()
    }
}

/// `w` (`[rows, cols]`, full precision) made ternary (`mylodon_ternary::quant::ternarize`: absmean,
/// ties to even) and its codes uploaded.
///
/// # Errors
/// [`Error::ShapeMismatch`] when `w` is not `rows · cols` long or a row is not a whole number of
/// `I2_S` blocks (128 weights); upload errors.
pub fn upload(be: &Backend, w: &[f32], rows: usize, cols: usize) -> Result<TernaryBuffers, Error> {
    if rows.checked_mul(cols) != Some(w.len()) {
        return Err(Error::ShapeMismatch);
    }
    let t = mylodon_ternary::quant::ternarize(w);
    let packed = mylodon_ternary::i2s::pack(&t.trits, rows, cols, t.scale).map_err(|_| Error::ShapeMismatch)?;
    let words: Vec<i32> = packed[..w.len() / 4].as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b)).collect();
    Ok(TernaryBuffers { codes: be.upload(&words)?, scale: t.scale, rows, cols })
}

fn u32w(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::Geometry)
}

/// `W` into `out` (`rows · cols` elements of `T`), on the device.
///
/// # Errors
/// Shape errors, launch errors.
pub fn dequantize_ternary_on<T: Wave>(be: &Backend, t: &TernaryBuffers, out: &mut Buffer<T>) -> Result<(), Error> {
    let n = t.numel();
    if out.len() != n {
        return Err(Error::ShapeMismatch);
    }
    u32w(n)?;
    let op = RowOp { p2: t.scale, ..RowOp::new(DQ_TERNARY, n, 1) };
    be.launch(n.div_ceil(TERNARY_TILE), op, RowArgs { ia: Some(&t.codes), d: Some(out), ..RowArgs::default() })?;
    DEQUANTIZE_TERNARY.record(
        be.lowering(),
        1,
        n as u64,
        (t.bytes() + n * <T as mylodon_core::Element>::BYTES) as u64,
    );
    Ok(())
}

