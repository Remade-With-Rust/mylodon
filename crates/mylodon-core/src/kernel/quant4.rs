//! bitsandbytes 4-bit weights on the device: the nested-absmax expansion, `dequantize_4bit`, and
//! `gemv_4bit`. `matmul_lora` is these plus the `gemm` bodies, composed on the host.
//!
//! Buffers: packed nibbles (and double-quant's 8-bit codes) travel as little-endian `i32` words
//! in the `i32` slot — byte `i` is bits `8·(i % 4)` of word `i / 4` — so no lowering needs
//! 8-bit storage. The 16-entry dequant table travels as an `f32` buffer (the `NF4` table, or
//! `FP4` with `-0.0` at index 8 as bitsandbytes' CUDA tree returns it).
//!
//! Arithmetic is bitsandbytes' own, checked byte for byte against it on the goldens:
//!
//! ```text
//! absmax[i] = code2[codes[i]] · absmax2[i / nested_blocksize] + offset     (f32, two roundings)
//! w[i]      = T( lut[nibble(i)] · absmax[i / blocksize] )                   (one rounding to T)
//! ```
//!
//! `nibble(i)` is the high nibble of byte `i / 2` for even `i`, the low one for odd `i`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "the names are the maths: w, x, y, a, b, s; absmax and absmax2"
)]

/// Elements per block of the element-wise quant bodies.
pub const TILE: usize = 2048;

