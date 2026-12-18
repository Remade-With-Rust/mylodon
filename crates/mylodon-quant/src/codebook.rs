#![allow(
    clippy::unreadable_literal,
    clippy::excessive_precision,
    reason = "these decimals are the published bitsandbytes coefficients; grouping or rounding them would change the codebook"
)]
#![allow(
    clippy::bool_to_int_with_if,
    reason = "the leaves are the published tree, including the 0b0000/0b0001 pair clippy reads as a bool cast"
)]

//! `NF4` and `FP4` codebooks and the quantise trees from bitsandbytes.
//!
//! Constants and branches are the scalar path in `csrc/kernels.cu` and `csrc/cpu_ops.cpp` at
//! `bitsandbytes-foundation/bitsandbytes` `83364904`. Dequant is `lut[nibble] * absmax`. The high
//! nibble is the first element. A zero block (`absmax == 0`) stores index 0, which is what the CUDA
//! tree returns for the `NaN` that `0 * (1/0)` produces.

/// `NF4` reconstruction levels, index 0..=15. Index 7 is the exact zero.
pub const NF4: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// `FP4` reconstruction levels, index 0..=15, already divided by the format absmax.
/// Index 8 is `-0.0` (sign bit set, magnitude zero), matching `fp4_lut` in `cpu_ops.cpp`.
pub const FP4: [f32; 16] = [
    0.0,
    0.005208333333,
    0.66666667,
    1.0,
    0.33333333,
    0.5,
    0.16666667,
    0.25,
    -0.0,
    -0.005208333333,
    -0.66666667,
    -1.0,
    -0.33333333,
    -0.5,
    -0.16666667,
    -0.25,
];

/// `FP4` as bitsandbytes stores it in `quant_map` (`get_4bit_type("fp4")`): index 8 is `+0.0`.
/// The CUDA dequant's tree returns `-0.0` there, which is why [`FP4`] keeps the sign.
pub const FP4_STORED: [f32; 16] = {
    let mut t = FP4;
    t[8] = 0.0;
    t
};

/// The codebook a checkpoint stores for `kind`.
#[must_use]
pub const fn stored_code(kind: QuantType) -> &'static [f32; 16] {
    match kind {
        QuantType::Nf4 => &NF4,
        QuantType::Fp4 => &FP4_STORED,
    }
}

/// Which 4-bit codebook a block uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    /// `NormalFloat`-4 (`QLoRA`).
    Nf4,
    /// The bitsandbytes `E2M1`-style 4-bit float.
    Fp4,
}

impl QuantType {
    /// The `safetensors` / `QuantState` spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nf4 => "nf4",
            Self::Fp4 => "fp4",
        }
    }

    /// Parse `nf4` or `fp4`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "nf4" => Some(Self::Nf4),
            "fp4" => Some(Self::Fp4),
            _ => None,
        }
    }

    /// The 16 reconstruction levels.
    #[must_use]
    pub const fn lut(self) -> &'static [f32; 16] {
        match self {
            Self::Nf4 => &NF4,
            Self::Fp4 => &FP4,
        }
    }
}

/// A decision threshold as the CUDA kernel holds it: the published decimal parsed to a
/// double, then rounded to float. Parsing the decimal straight to `f32` lands one ulp lower on
/// some of them (NF4's `0.8614784181118011` is `0x3f5c89d9` straight, `0x3f5c89da` through a
/// double), and the golden blocks show bitsandbytes uses the second.
#[inline]
#[expect(clippy::cast_possible_truncation, reason = "the double-to-float rounding is the point")]
const fn t(v: f64) -> f32 {
    v as f32
}

/// [`nf4_index`]'s fifteen thresholds, ascending.
const NF4_THRESHOLDS: [f32; 15] = [
    t(-0.8480964004993439),
    t(-0.6106329262256622),
    t(-0.4599952697753906),
    t(-0.33967943489551544),
    t(-0.23460740596055984),
    t(-0.13791173323988914),
    t(-0.045525018125772476),
    t(0.03979014977812767),
    t(0.1202552504837513),
    t(0.2035212516784668),
    t(0.2920137718319893),
    t(0.3893125355243683),
    t(0.5016634166240692),
    t(0.6427869200706482),
    t(0.8614784181118011),
];

/// [`nf4_index`] without its branches: the tree's codes are in threshold order, so a value's
/// code is the number of thresholds it exceeds (strictly; `NaN` exceeds none, as in the tree).
/// Fifteen compares and adds the compiler vectorises, where the tree's four data-dependent
/// branches mispredicted on real weights (11.5 ns an element quantising a checkpoint).
#[must_use]
#[inline]
pub fn nf4_index_count(x: f32) -> u8 {
    NF4_THRESHOLDS.iter().map(|&th| u8::from(x > th)).sum()
}

/// `dQuantizeNF4` — the published binary tree, strict `>`. The oracle of [`nf4_index_count`].
#[must_use]
pub fn nf4_index(x: f32) -> u8 {
    if x > t(0.03979014977812767) {
        if x > t(0.3893125355243683) {
            if x > t(0.6427869200706482) {
                if x > t(0.8614784181118011) { 0b1111 } else { 0b1110 }
            } else if x > t(0.5016634166240692) {
                0b1101
            } else {
                0b1100
            }
        } else if x > t(0.2035212516784668) {
            if x > t(0.2920137718319893) { 0b1011 } else { 0b1010 }
        } else if x > t(0.1202552504837513) {
            0b1001
        } else {
            0b1000
        }
    } else if x > t(-0.33967943489551544) {
        if x > t(-0.13791173323988914) {
            if x > t(-0.045525018125772476) { 0b0111 } else { 0b0110 }
        } else if x > t(-0.23460740596055984) {
            0b0101
        } else {
            0b0100
        }
    } else if x > t(-0.6106329262256622) {
        if x > t(-0.4599952697753906) { 0b0011 } else { 0b0010 }
    } else if x > t(-0.8480964004993439) {
        0b0001
    } else {
        0b0000
    }
}

/// `dQuantizeFP4` — magnitude tree, sign in bit 3. `-0.0` is not negative (`x < 0` is false).
#[must_use]
pub fn fp4_index(x: f32) -> u8 {
    let sign: u8 = if x < 0.0 { 0b1000 } else { 0 };
    let x = x.abs();
    let mag: u8 = if x > t(0.29166667) {
        if x > t(0.583333) {
            if x > t(0.8333333) { 0b0011 } else { 0b0010 }
        } else if x > t(0.4166667) {
            0b0101
        } else {
            0b0100
        }
    } else if x > t(0.0859375) {
        if x > t(0.20833333) { 0b0111 } else { 0b0110 }
    } else if x > t(0.00260417) {
        0b0001
    } else {
        0b0000
    };
    mag | sign
}

/// Index a normalised value with the tree for `kind`.
#[must_use]
pub fn quantize_unit(kind: QuantType, x: f32) -> u8 {
    match kind {
        QuantType::Nf4 => nf4_index(x),
        QuantType::Fp4 => fp4_index(x),
    }
}
