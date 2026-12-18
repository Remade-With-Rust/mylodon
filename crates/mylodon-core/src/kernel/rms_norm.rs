//! `RMSNorm` forward — the kernel body.
//!
//! Shape of the body: the lane group cooperating on this row strides the columns from
//! `lane()` in steps of `lanes()`, accumulates its partial sum of squares, reduces it
//! across the group, computes `rstd`, and strides the columns again to write `Y`.
//! Lane 0 writes the row's `rstd`. No shared memory, no barrier — the reduction is the
//! only collective, and it is `Isa::reduce_sum`.
//!
//! The body addresses the whole `[rows, cols]` tensor plus a `row` index rather than a
//! pre-sliced row, so that every lowering — including SPIR-V, where a storage buffer is a
//! runtime array that can be indexed but not re-sliced — hands it the same thing.

use crate::Error;

/// Which weight convention the norm uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Variant {
    /// `Y = X * rstd * W` — Llama, Mistral, Qwen, Phi, …
    Llama = 0,
    /// `Y = X * rstd * (W + 1)` — Gemma stores the weight as an offset from one.
    Gemma = 1,
}

impl Variant {

    /// Decode the `u32` a launch passes (the `#[repr(u32)]` discriminant). Anything else is
    /// treated as Llama — a kernel cannot return an error, and the host side validates
    /// before it launches.
    #[inline]
    #[must_use]
    pub fn from_u32(v: u32) -> Self {
        if v == Variant::Gemma as u32 { Variant::Gemma } else { Variant::Llama }
    }
}

/// Validate a forward launch: `x`/`y` hold `rows * cols`, `w` holds `cols`, `rstd` holds
/// `rows`. Every lowering calls this before it touches memory — the kernel body itself has
/// no way to report an error, so the host must refuse first.
///
/// # Errors
/// [`Error::Empty`] if a dimension is zero, [`Error::Geometry`] if `rows * cols` overflows,
/// [`Error::ShapeMismatch`] if any length disagrees.
pub fn validate_forward(rows: usize, cols: usize, x: usize, w: usize, y: usize, rstd: usize) -> Result<(), Error> {
    if rows == 0 || cols == 0 {
        return Err(Error::Empty);
    }
    let n = rows.checked_mul(cols).ok_or(Error::Geometry)?;
    if x != n || y != n || w != cols || rstd != rows {
        return Err(Error::ShapeMismatch);
    }
    Ok(())
}

