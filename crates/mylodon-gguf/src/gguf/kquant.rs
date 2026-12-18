//! `Q4_K`, `Q5_K` and `Q6_K` blocks. Quantise and dequantise share one layout.
//!
//! `Q4_K` is 144 bytes per 256 values: `f16` scale, `f16` min, 12 scale bytes, 128 quant bytes.
//! `Q5_K` is 176 bytes: the same plus 32 high-bit bytes. `Q6_K` is 210 bytes.

#![allow(clippy::cast_possible_truncation, reason = "codes are narrowed into the ggml block")]
#![allow(clippy::cast_sign_loss, reason = "a negative i8 is stored as its bit pattern")]
#![allow(clippy::cast_possible_wrap, reason = "a stored byte is read back as a signed code")]
#![allow(clippy::cast_precision_loss, reason = "quant codes below 64 are exact in f32")]
#![allow(clippy::similar_names, reason = "d and m are the ggml scale and min")]
#![allow(clippy::trivially_copy_pass_by_ref, reason = "scale arrays are borrowed from the block being packed")]

use super::half::f16_to_f32;
use mylodon_core::Error;

const QK: usize = 256;

/// Super-block kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// 4-bit, 144-byte block.
    Q4,
    /// 5-bit, 176-byte block.
    Q5,
    /// 6-bit, 210-byte block.
    Q6,
}

impl Kind {
    fn block_bytes(self) -> usize {
        match self {
            Self::Q4 => 144,
            Self::Q5 => 176,
            Self::Q6 => 210,
        }
    }
}

/// Reconstruct `n` values.
///
/// # Errors
/// [`Error::ShapeMismatch`] when the blob is not whole blocks of `kind`.
pub fn dequantize(bytes: &[u8], kind: Kind, n: usize) -> Result<Vec<f32>, Error> {
    let blocks = n.div_ceil(QK);
    if bytes.len() != blocks * kind.block_bytes() {
        return Err(Error::ShapeMismatch);
    }
    let mut out = vec![0.0; n];
    for index in 0..blocks {
        let at = index * kind.block_bytes();
        let mut decoded = [0.0f32; QK];
        match kind {
            Kind::Q4 => decode_q4(&bytes[at..at + 144], &mut decoded),
            Kind::Q5 => decode_q5(&bytes[at..at + 176], &mut decoded),
            Kind::Q6 => decode_q6(&bytes[at..at + 210], &mut decoded),
        }
        let start = index * QK;
        let take = (n - start).min(QK);
        out[start..start + take].copy_from_slice(&decoded[..take]);
    }
    Ok(out)
}

fn decode_q4(block: &[u8], out: &mut [f32; QK]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    for g in 0..4 {
        let (s0, m0) = scale_pair(&block[4..16], g * 2);
        let (s1, m1) = scale_pair(&block[4..16], g * 2 + 1);
        for lane in 0..32 {
            let byte = block[16 + g * 32 + lane];
            out[g * 64 + lane] = d * f32::from(s0) * f32::from(byte & 0x0f) - m * f32::from(m0);
            out[g * 64 + 32 + lane] = d * f32::from(s1) * f32::from(byte >> 4) - m * f32::from(m1);
        }
    }
}

fn decode_q5(block: &[u8], out: &mut [f32; QK]) {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let m = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
    for g in 0..4 {
        let (s0, m0) = scale_pair(&block[4..16], g * 2);
        let (s1, m1) = scale_pair(&block[4..16], g * 2 + 1);
        let bit0 = 1u8 << (2 * g);
        let bit1 = 1u8 << (2 * g + 1);
        for lane in 0..32 {
            let byte = block[48 + g * 32 + lane];
            let high = block[16 + lane];
            let q0 = u32::from(byte & 0x0f) + u32::from(high & bit0 != 0) * 16;
            let q1 = u32::from(byte >> 4) + u32::from(high & bit1 != 0) * 16;
            out[g * 64 + lane] = d * f32::from(s0) * q0 as f32 - m * f32::from(m0);
            out[g * 64 + 32 + lane] = d * f32::from(s1) * q1 as f32 - m * f32::from(m1);
        }
    }
}

fn decode_q6(block: &[u8], out: &mut [f32; QK]) {
    let d = f16_to_f32(u16::from_le_bytes([block[208], block[209]]));
    let scales: [i8; 16] = core::array::from_fn(|i| block[192 + i] as i8);
    for half in 0..2 {
        for lane in 0..32 {
            let ql0 = block[half * 64 + lane];
            let ql1 = block[half * 64 + 32 + lane];
            let qh = block[128 + half * 32 + lane];
            let q1 = i32::from(ql0 & 0x0f) | (i32::from(qh & 3) << 4);
            let q2 = i32::from(ql1 & 0x0f) | (i32::from((qh >> 2) & 3) << 4);
            let q3 = i32::from(ql0 >> 4) | (i32::from((qh >> 4) & 3) << 4);
            let q4 = i32::from(ql1 >> 4) | (i32::from((qh >> 6) & 3) << 4);
            let is = lane / 16;
            let base = half * 8;
            out[half * 128 + lane] = d * f32::from(scales[base + is]) * (q1 - 32) as f32;
            out[half * 128 + 32 + lane] = d * f32::from(scales[base + is + 2]) * (q2 - 32) as f32;
            out[half * 128 + 64 + lane] = d * f32::from(scales[base + is + 4]) * (q3 - 32) as f32;
            out[half * 128 + 96 + lane] = d * f32::from(scales[base + is + 6]) * (q4 - 32) as f32;
        }
    }
}

fn scale_pair(packed: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (packed[j] & 63, packed[j + 4] & 63)
    } else {
        let d = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
        let m = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
        (d, m)
    }
}
