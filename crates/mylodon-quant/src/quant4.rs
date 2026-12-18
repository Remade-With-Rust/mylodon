//! `NF4` / `FP4` block quantise and dequantise, including double-quant.
//!
//! Packing matches `kQuantizeBlockwise`: two elements per byte, high nibble first.
//! `dequantize_4bit` is `lut[nibble] * absmax`. Double-quant subtracts the mean of the
//! absmax vector, then quantises that residual with the dynamic 8-bit map in blocks of 256
//! (`compress_statistics` in `functional.py`).

use mylodon_core::Error;

use crate::block::{self, NESTED_BLOCKSIZE};
use crate::codebook::{self, QuantType};

/// Block sizes `quantize_4bit` accepts.
pub const VALID_BLOCKSIZE: [usize; 8] = [32, 64, 128, 256, 512, 1024, 2048, 4096];

/// The absmax vector after it has itself been quantised.
#[derive(Debug, Clone, PartialEq)]
pub struct DoubleQuant {
    /// 8-bit codes of `absmax - offset`.
    pub codes: Vec<u8>,
    /// Per-block absmax of that residual.
    pub absmax: Vec<f32>,
    /// Mean that was subtracted before the nested quantise (`QuantState.offset`).
    pub offset: f32,
    /// Nested block size. bitsandbytes uses 256.
    pub blocksize: usize,
    /// The codebook the nested codes index. The dynamic map is 256 levels.
    pub code: Vec<f32>,
}

/// The dtype bitsandbytes dequantises into (`QuantState.dtype`, the model's compute dtype).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDtype {
    /// `torch.float32`.
    F32,
    /// `torch.float16`.
    F16,
    /// `torch.bfloat16`.
    Bf16,
}

impl ComputeDtype {
    /// The spelling in the `quant_state` JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F16 => "float16",
            Self::Bf16 => "bfloat16",
        }
    }

    /// Parse the JSON spelling.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "float32" => Some(Self::F32),
            "float16" => Some(Self::F16),
            "bfloat16" => Some(Self::Bf16),
            _ => None,
        }
    }
}

/// One 4-bit tensor: packed weights plus everything `dequantize_4bit` needs.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantState {
    /// Packed nibbles, high nibble first. Length is `numel.div_ceil(2)`.
    pub packed: Vec<u8>,
    /// Expanded per-block scales. Dequant multiplies by these, nested or not; empty for a nested
    /// state read without expanding (`bnb_format::read_with(.., false)`), whose scales stay in `nested`.
    pub absmax: Vec<f32>,
    /// `nf4` or `fp4`.
    pub quant_type: QuantType,
    /// Elements per absmax.
    pub blocksize: usize,
    /// Logical shape. The buffer is row-major.
    pub shape: Vec<usize>,
    /// Present when `compress_statistics` was set.
    pub nested: Option<DoubleQuant>,
    /// The dtype a dequant writes (the checkpoint's compute dtype).
    pub dtype: ComputeDtype,
    /// The 16-entry codebook as bitsandbytes stores it (`quant_map`). It equals the dequant
    /// table except that `FP4`'s index 8 is `+0.0` here and `-0.0` in the CUDA dequant.
    pub code: Vec<f32>,
}

impl QuantState {
    /// Element count implied by [`Self::shape`].
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().fold(1usize, usize::saturating_mul)
    }
}

fn check_blocksize(blocksize: usize) -> Result<(), Error> {
    if VALID_BLOCKSIZE.contains(&blocksize) { Ok(()) } else { Err(Error::Geometry) }
}

pub(crate) fn shape_numel(shape: &[usize]) -> Result<usize, Error> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(Error::Empty);
    }
    shape.iter().copied().try_fold(1usize, usize::checked_mul).ok_or(Error::Geometry)
}

fn block_absmax(block: &[f32]) -> f32 {
    let mut scale = 0f32;
    for &v in block {
        scale = scale.max(v.abs());
    }
    scale
}

fn pack_block(kind: QuantType, block: &[f32], scale: f32, dest: &mut [u8]) {
    if scale == 0.0 {
        dest.fill(0);
        return;
    }
    let inv = 1.0 / scale;
    if kind == QuantType::Nf4 {
        // Two codes a byte, branch-free (`nf4_index_count`): the loop vectorises.
        let (pairs, rest) = block.as_chunks::<2>();
        for (d, &[a, b]) in dest.iter_mut().zip(pairs) {
            *d = (codebook::nf4_index_count(a * inv) << 4) | codebook::nf4_index_count(b * inv);
        }
        if let ([a], Some(d)) = (rest, dest.get_mut(pairs.len())) {
            *d = codebook::nf4_index_count(a * inv) << 4;
        }
        return;
    }
    for (i, &v) in block.iter().enumerate() {
        let q = codebook::quantize_unit(kind, v * inv);
        let byte = i / 2;
        if i % 2 == 0 {
            dest[byte] = q << 4;
        } else {
            dest[byte] |= q;
        }
    }
}

/// Quantise `values` as `NF4` or `FP4`. `shape` must multiply to `values.len()`.
///
/// # Errors
/// [`Error::Empty`] on a zero dimension, [`Error::Geometry`] on a bad block size or an
/// overflowing shape, [`Error::ShapeMismatch`] when `values` is not the shape's element count.
pub fn quantize_4bit(
    values: &[f32],
    shape: &[usize],
    quant_type: QuantType,
    blocksize: usize,
    compress_statistics: bool,
) -> Result<QuantState, Error> {
    check_blocksize(blocksize)?;
    let n = shape_numel(shape)?;
    if values.len() != n {
        return Err(Error::ShapeMismatch);
    }
    let nblocks = n.div_ceil(blocksize);
    let mut absmax = vec![0f32; nblocks];
    let mut packed = vec![0u8; n.div_ceil(2)];
    for (b, chunk) in values.chunks(blocksize).enumerate() {
        let scale = block_absmax(chunk);
        absmax[b] = scale;
        let byte_start = (b * blocksize) / 2;
        let byte_end = byte_start + chunk.len().div_ceil(2);
        pack_block(quant_type, chunk, scale, &mut packed[byte_start..byte_end]);
    }
    // bitsandbytes drops the raw absmax and dequantises from the expanded nested form.
    let nested = if compress_statistics {
        let nested = compress_absmax(&absmax)?;
        absmax = expand_absmax(&nested)?;
        Some(nested)
    } else {
        None
    };
    Ok(QuantState {
        packed,
        absmax,
        quant_type,
        blocksize,
        shape: shape.to_vec(),
        nested,
        dtype: ComputeDtype::F32,
        code: codebook::stored_code(quant_type).to_vec(),
    })
}

fn mean(xs: &[f32]) -> f32 {
    let mut sum = 0f32;
    for &v in xs {
        sum += v;
    }
    sum / usize_f32(xs.len())
}

fn usize_f32(n: usize) -> f32 {
    #[allow(clippy::cast_precision_loss)]
    {
        n as f32
    }
}

/// The nested absmax. bitsandbytes takes `absmax.mean()` on the GPU; this is a sequential
/// `f32` sum, which reproduced six of eight golden offsets bit for bit and is one ulp off on
/// the other two (torch's CUDA reduction order is not reproduced).
fn compress_absmax(absmax: &[f32]) -> Result<DoubleQuant, Error> {
    let offset = mean(absmax);
    let residual: Vec<f32> = absmax.iter().map(|v| v - offset).collect();
    let code = block::dynamic_code().to_vec();
    let (codes, nested_absmax) = block::quantize_block(&residual, &code, NESTED_BLOCKSIZE)?;
    Ok(DoubleQuant { codes, absmax: nested_absmax, offset, blocksize: NESTED_BLOCKSIZE, code })
}

/// Expand a double-quant absmax back to one f32 per outer block.
///
/// # Errors
/// The nested blockwise dequant's [`Error`](mylodon_core::Error).
pub fn expand_absmax(nested: &DoubleQuant) -> Result<Vec<f32>, Error> {
    let mut scales = block::dequantize_block(&nested.codes, &nested.absmax, &nested.code, nested.blocksize)?;
    for s in &mut scales {
        *s += nested.offset;
    }
    Ok(scales)
}

