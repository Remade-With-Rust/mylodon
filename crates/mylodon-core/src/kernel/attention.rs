//! Flash attention, forward and backward, one query row per lane group, online softmax.
//!
//! Layout is token-major, the way the projections produce it: `q` is `[tokens, heads, d]`, `k`
//! and `v` are `[tokens, kv_heads, d]` (grouped-query: query head `h` reads kv head
//! `h / (heads / kv_heads)`). Several sequences packed into one buffer are separated by
//! `cu_seqlens` (flash-attn's varlen convention: `n_seq + 1` offsets); with none, the whole
//! buffer is one sequence. A query at token `t` sees key `j` of its own sequence when
//!
//! ```text
//! causal:  j <= t          window w > 0:  t - j < w          (both optional, combinable)
//! s = scale · q_t · k_j;   softcap c > 0:  s = c · tanh(s / c)
//! o_t = Σ_j softmax(s)_j · v_j,   lse_t = log Σ_j exp(s_j)
//! ```
//!
//! Backward is FlashAttention-2's: `Δ_t = dO_t · O_t`, `p = exp(s - lse_t)`,
//! `dS = p · (dO_t · v_j - Δ_t)`, times `1 - (s/c)²` under a softcap; `dQ_t = scale Σ_j dS k_j`,
//! `dK_j = scale Σ_t dS q_t`, `dV_j = Σ_t p dO_t` (summed over the query heads of the group).
//!
//! Accumulators: each lane owns up to `ACC` elements of `d` at a time; a head dimension wider
//! than `ACC · lanes` runs the key loop once per chunk (the one-lane CPU for any `d > 8`), which
//! recomputes the same scores, so every lowering adds in the same order.

#![allow(clippy::many_single_char_names, reason = "the names are the maths: q, k, v, o, s, p, t, j, d")]

/// The launch words of an attention call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Query heads.
    pub heads: usize,
    /// Key / value heads (divides `heads`).
    pub kv_heads: usize,
    /// Head dimension.
    pub d: usize,
    /// Causal mask.
    pub causal: bool,
    /// Sliding window in tokens (0: none).
    pub window: usize,
    /// Score scale (usually `d^-1/2`).
    pub scale: f32,
    /// Softcap (0: none).
    pub softcap: f32,
}

impl Params {
    /// Pack `heads | kv_heads << 16` (the `p0` word).
    #[must_use]
    pub const fn heads_word(heads: u32, kv_heads: u32) -> u32 {
        heads | (kv_heads << 16)
    }

    /// Pack `window | causal << 31` (the `p1` word).
    #[must_use]
    pub const fn mask_word(window: u32, causal: bool) -> u32 {
        (window & 0x7FFF_FFFF) | ((causal as u32) << 31)
    }

}

