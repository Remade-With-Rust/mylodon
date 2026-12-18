//! ```text
//! SwiGLU       forward   f = r(e · σ(e));                         h = f·g
//!              backward  se = σ(e); f = r(se · e); h = f·g; dup = DW·f; dg = r(DW·g)
//!                        dgate = dg · se · (1 + e · (1 − se))
//! GeGLU exact  forward   f = r(0.5 · e · (erf(RSQRT2 · e) + 1));   h = f·g
//!              backward  fp = 0.5 · (erf(RSQRT2 · e) + 1); f = r(fp · e); …
//!                        dgate = dg · (fp + T_C · e · exp(−0.5 · e · e))
//! GeGLU approx forward   f = r(0.5 · e · (tanh(S · e · (1 + 0.044715 · e · e)) + 1)); h = f·g
//! ReLU²        forward   f = r(max(e, 0)²);                       h = f·g    (BitNet b1.58)
//!              backward  re = max(e, 0); f = r(re · re); …; dgate = dg · 2 · re
//!              backward  a = S·e; b = a·0.044715·e·e; T = 1 + tanh(a + b); T2 = 0.5·T
//!                        Q2 = −T2 · (T − 2) · (a + 3b); f = r(T2 · e); …
//!                        dgate = dg · (T2 + Q2)
//! ```

#![allow(clippy::many_single_char_names, reason = "the names are the maths: e, g, h, f, x, w, a, b, c")]

/// Which gate. One entry, three formulas — each written out below, not shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Gate {
    /// `silu`.
    Swiglu = 0,
    /// `erf` GELU.
    GegluExact = 1,
    /// `tanh` GELU.
    GegluApprox = 2,
    /// `relu(e)²` (`relu2`, `BitNet` b1.58's MLP).
    Relu2 = 3,
}

impl Gate {
    /// Decode a launch word. Anything else is `SwiGLU`; the host validates first.
    #[inline]
    #[must_use]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Gate::GegluExact,
            2 => Gate::GegluApprox,
            3 => Gate::Relu2,
            _ => Gate::Swiglu,
        }
    }
}

