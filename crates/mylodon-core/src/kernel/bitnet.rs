//! `BitNet` b1.58's activation quantiser (`transformers.integrations.bitnet.ActQuant.forward`),
//! one row (a token) at a time:
//!
//! ```text
//! s = 127 / max(max|x|, 1e-5);   y = r(clamp(round(x · s), -128, 127) / s)
//! ```
//!
//! in `f32`, where `r` is the round trip through the storage type and `round` is `torch.round`:
//! nearest, ties to even. Its backward is the identity (the straight-through estimator), so it
//! has no kernel of its own. The weights' quantiser runs once, on the host, at load
//! (`mylodon-models`): a frozen base does not change, so nothing recomputes it per call.
//!
//! And the weights' expansion: a projection held as `I2_S` codes (`mylodon_ternary::i2s`, two bits
//! a weight, packed into little-endian words) written out as `r(trit · scale)` in the storage
//! type, `W` (`dequant_ternary`) or `Wᵀ` (`dequant_ternary_t`) -- the values a dense upload of
//! the same weights holds, so every product taken on them is the one it was.

/// Elements a launch group of `dequant_ternary` / `dequant_ternary_t` writes.
pub const TERNARY_TILE: usize = 2048;

