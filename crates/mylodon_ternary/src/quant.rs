//! The two quantisers of `BitNet` b1.58 (`transformers.integrations.bitnet`).
//!
//! **Weights** (`WeightQuant`), once per tensor: `scale = max(mean|w|, 1e-5)`, and each weight
//! `clamp(round(w / scale), -1, 1)`, rounding ties to even. A frozen base does not change, so
//! this runs once, at load or at export, never per forward (the reference recomputes it every
//! call).
//!
//! **Activations** (`ActQuant`), once per token: `s = 127 / max(max|x|, 1e-5)`, and each value
//! `clamp(round(x · s), -128, 127)`, an `i8`.

/// A tensor's ternary weights: one of −1, 0, +1 each, and the scale they stand for
/// (`w ≈ trit · scale`).
#[derive(Clone, Debug, PartialEq)]
pub struct Ternary {
    /// Each weight, −1, 0 or +1, in the tensor's order.
    pub trits: Vec<i8>,
    /// What a weight of magnitude one stands for: `1 / s` in `f32`, where `s = 1 /
    /// max(mean|w|, 1e-5)` is the factor the weights were multiplied by (so within a last place
    /// of `mean|w|`, and exactly the magnitude transformers' quantised weights have).
    pub scale: f32,
}

/// The factor `s = 1 / max(mean|w|, 1e-5)` in `f32`, the mean summed in `f64` (torch sums `f32`
/// pairwise; the two can differ in `s`'s last place, the one place this is not the reference's
/// bits).
#[must_use]
pub fn factor(w: &[f32]) -> f32 {
    let n = w.len().max(1);
    #[expect(clippy::cast_precision_loss, reason = "a mean over a tensor's weights")]
    #[expect(clippy::cast_possible_truncation, reason = "the reference's mean is float32")]
    let mean = (w.iter().map(|&v| f64::from(v.abs())).sum::<f64>() / n as f64) as f32;
    1.0 / mean.max(1e-5)
}

/// One weight under the factor `s`: `clamp(round_ties_even(w · s), -1, 1)`, as a count of the
/// two thresholds passed. A tie (`|w · s|` exactly one half) rounds to even, which is zero, so
/// the comparisons are strict; anything past ±1.5 is clamped, so there is no third threshold.
/// A NaN is zero.
#[inline]
#[must_use]
pub fn trit(w: f32, s: f32) -> i8 {
    let r = w * s;
    i8::from(r > 0.5) - i8::from(r < -0.5)
}

/// A tensor's weights made ternary.
#[must_use]
pub fn ternarize(w: &[f32]) -> Ternary {
    let s = factor(w);
    Ternary { trits: w.iter().map(|&v| trit(v, s)).collect(), scale: 1.0 / s }
}

impl Ternary {
    /// The weights as floats, `trit · scale`: what a float kernel multiplies by (transformers'
    /// `clamp(round(w · s), -1, 1) / s`).
    #[must_use]
    pub fn dequantize(&self) -> Vec<f32> {
        self.trits.iter().map(|&t| f32::from(t) * self.scale).collect()
    }
}

