//! Blockwise 8-bit quantise / dequantise (the dynamic codebook).
//!
//! This is the exact nearest-code search in `cpu_ops.cpp` (`lookup_code_index`:
//! `lower_bound`, then the closer neighbour, ties keep the left one). The 65536-entry
//! LUT in that file is a speed twin of the same search; it is not this body.
//!
//! The dynamic map follows `create_dynamic_map(signed=True, max_exponent_bits=7, total_bits=8)`:
//! `linspace` is float32, `10**k` is a Python float cast to float32, the product is float32,
//! then the 256 levels are sorted.

use mylodon_core::Error;

/// Block sizes `quantize_blockwise` accepts.
pub const VALID_BLOCKSIZE: [usize; 7] = [64, 128, 256, 512, 1024, 2048, 4096];

/// Nested absmax block size (`compress_statistics` quantises absmax in blocks of 256).
pub const NESTED_BLOCKSIZE: usize = 256;

/// `torch.linspace(start, end, steps, dtype=float32)` on the CPU, bit for bit: the step is a
/// float, the first half counts up from `start` and the second half counts down from `end`
/// (`RangeFactoriesKernel.cpp`), so the two halves round differently.
fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 0 {
        return Vec::new();
    }
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / usize_f32(steps - 1);
    let halfway = steps / 2;
    (0..steps)
        .map(|i| if i < halfway { start + step * usize_f32(i) } else { end - step * usize_f32(steps - i - 1) })
        .collect()
}

fn usize_f32(n: usize) -> f32 {
    // `steps` here is at most 65. The cast is exact.
    #[allow(clippy::cast_precision_loss)]
    {
        n as f32
    }
}

/// The signed 256-level dynamic codebook (`create_dynamic_map(signed=True)`), sorted.
#[must_use]
pub fn dynamic_code() -> &'static [f32] {
    dynamic_map(true)
}

/// `create_dynamic_map(signed, max_exponent_bits=7, total_bits=8)`, sorted, bit for bit (the
/// golden `code` tensors of `blockwise8` and the 8-bit optimizer's `qmap1` / `qmap2`).
/// The unsigned map is the second moment's.
#[must_use]
pub fn dynamic_map(signed: bool) -> &'static [f32] {
    static SIGNED: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    static UNSIGNED: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    if signed {
        SIGNED.get_or_init(|| build_dynamic_map(true))
    } else {
        UNSIGNED.get_or_init(|| build_dynamic_map(false))
    }
}

fn build_dynamic_map(signed: bool) -> Vec<f32> {
    const MAX_EXPONENT_BITS: i32 = 7;
    let mut data = Vec::with_capacity(256);
    for i in 0..MAX_EXPONENT_BITS {
        // `fraction_items` = 2^i + 1 signed, 2^(i+1) + 1 unsigned (non_sign_bits = 7).
        let steps = if signed { (1usize << i) + 1 } else { (1usize << (i + 1)) + 1 };
        let boundaries = linspace(0.1, 1.0, steps);
        // `10**k` is a Python float, then cast to the tensor's float32.
        #[allow(clippy::cast_possible_truncation)]
        let scale = 10f64.powi(-(MAX_EXPONENT_BITS - 1) + i) as f32;
        for w in boundaries.windows(2) {
            // `(b[:-1] + b[1:]) / 2.0` in float32.
            #[expect(clippy::manual_midpoint, reason = "torch's float32 expression, as create_dynamic_map writes it")]
            let mean = (w[0] + w[1]) / 2.0;
            data.push(scale * mean);
        }
        if signed {
            for w in boundaries.windows(2) {
                #[expect(
                    clippy::manual_midpoint,
                    reason = "torch's float32 expression, as create_dynamic_map writes it"
                )]
                let mean = (w[0] + w[1]) / 2.0;
                data.push(-scale * mean);
            }
        }
    }
    data.push(0.0);
    data.push(1.0);
    data.resize(256, 0.0);
    data.sort_by(f32::total_cmp);
    data
}

/// Nearest codebook index. `code` must be sorted. Ties keep the left neighbour.
#[must_use]
pub fn nearest_code(code: &[f32], value: f32) -> u8 {
    let value = if value.is_nan() { 0.0 } else { value.clamp(-1.0, 1.0) };
    let right = code.partition_point(|&c| c < value);
    if right == 0 {
        return 0;
    }
    if right == code.len() {
        return u8::try_from(code.len().saturating_sub(1)).unwrap_or(u8::MAX);
    }
    let left = right - 1;
    let dist_left = (value - code[left]).abs();
    let dist_right = (code[right] - value).abs();
    let idx = if dist_right < dist_left { right } else { left };
    u8::try_from(idx).unwrap_or(u8::MAX)
}

fn check_blocksize(blocksize: usize) -> Result<(), Error> {
    if VALID_BLOCKSIZE.contains(&blocksize) { Ok(()) } else { Err(Error::Geometry) }
}

/// Quantise `values` in blocks. Returns `(codes, absmax)` with one absmax per block.
/// A block whose absmax is 0 stores index 0 for every element (the CPU special case).
///
/// # Errors
/// [`Error::Empty`] on an empty input, [`Error::Geometry`] when `blocksize` is not one of
/// [`VALID_BLOCKSIZE`] or `code` is empty or longer than 256.
pub fn quantize_block(values: &[f32], code: &[f32], blocksize: usize) -> Result<(Vec<u8>, Vec<f32>), Error> {
    check_blocksize(blocksize)?;
    if values.is_empty() {
        return Err(Error::Empty);
    }
    if code.is_empty() || code.len() > 256 {
        return Err(Error::Geometry);
    }
    let nblocks = values.len().div_ceil(blocksize);
    let mut absmax = vec![0f32; nblocks];
    let mut out = vec![0u8; values.len()];
    for (b, chunk) in values.chunks(blocksize).enumerate() {
        let mut scale = 0f32;
        for &v in chunk {
            scale = scale.max(v.abs());
        }
        absmax[b] = scale;
        if scale == 0.0 {
            continue;
        }
        let inv = 1.0 / scale;
        let start = b * blocksize;
        for (i, &v) in chunk.iter().enumerate() {
            out[start + i] = nearest_code(code, v * inv);
        }
    }
    Ok((out, absmax))
}

/// `code[index] * absmax[block]`. `codes.len()` is the element count.
///
/// # Errors
/// [`Error::Empty`] on an empty code buffer, [`Error::Geometry`] on a bad block size,
/// [`Error::ShapeMismatch`] when `absmax` does not have one entry per block,
/// [`Error::Format`] when a code indexes past `code`.
pub fn dequantize_block(codes: &[u8], absmax: &[f32], code: &[f32], blocksize: usize) -> Result<Vec<f32>, Error> {
    check_blocksize(blocksize)?;
    if codes.is_empty() {
        return Err(Error::Empty);
    }
    let nblocks = codes.len().div_ceil(blocksize);
    if absmax.len() != nblocks || code.is_empty() {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0f32; codes.len()];
    for (b, chunk) in codes.chunks(blocksize).enumerate() {
        let scale = absmax[b];
        let start = b * blocksize;
        for (i, &q) in chunk.iter().enumerate() {
            let idx = usize::from(q);
            let level = code.get(idx).copied().ok_or(Error::Format)?;
            out[start + i] = level * scale;
        }
    }
    Ok(out)
}
