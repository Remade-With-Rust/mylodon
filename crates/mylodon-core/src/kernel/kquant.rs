//! llama.cpp K-quant weights (`Q4_K`, `Q6_K`) read in place by the row bodies: the expansion and
//! the one-token product, on every lowering that runs the row entry. The blocks are the device's as
//! `mylodon_kernels::kq4` / `kq6` upload them, as little-endian words:
//!
//! - `Q4_K`, the file's 144 bytes (36 words) for 256 weights: `f16` `d`, `f16` `dmin`, twelve
//!   bytes packing eight 6-bit scales and eight 6-bit mins, 128 bytes of codes (byte `l` of a
//!   64-weight group holds weight `l` in its low nibble, `32 + l` in its high one). A weight is
//!   `(d · sc) · code + -(dmin · m)`: llama.cpp's two roundings, then the add.
//! - `Q6_K`, re-laid on 224 bytes (56 words): bytes 0-1 `d`, 16-31 the sixteen `int8` scales,
//!   32-95 the high two-bit pairs, 96-223 the low nibbles. A weight is `(d · sc) · (code - 32)`.
//!
//! The expansions are the hosts' oracles (`kq4::dequantize_host`, `kq6::dequantize_host`) bit for
//! bit. A row's product sums in [`Isa::add`]'s order, term `j` a code word's (`Q4_K`) or a
//! 4-weight unit's (`Q6_K`) weights, so the CPU and a 32-lane GPU give the same bits.

#![allow(clippy::many_single_char_names, reason = "the names are llama.cpp's: d, m, q, l, s, g, x, y, k")]

/// Weights in a block.
pub const VALUES: usize = 256;
/// Words in a `Q4_K` block.
pub const KQ4_WORDS: usize = 36;
/// Words in a re-laid `Q6_K` block.
pub const KQ6_WORDS: usize = 56;

/// Tokens a many-token product's group holds.
pub const GROUP: usize = 4;

