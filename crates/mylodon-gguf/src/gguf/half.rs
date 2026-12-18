//! IEEE binary16, used as the `GGUF` scale type.

/// Expand an `f16` bit pattern to `f32` (exact).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    mylodon_core::F16::from_bits(bits).to_f32()
}
