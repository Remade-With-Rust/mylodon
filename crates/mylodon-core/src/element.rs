//! Storage element types.

/// A tensor storage type the kernels can load from and store to.
pub trait Element: Copy + Default {
    const NAME: &'static str;
    /// Size of one element in bytes.
    const BYTES: usize;
    /// Load: widen to the compute type.
    fn to_f32(self) -> f32;
    /// Store: round to the storage type.
    fn from_f32(v: f32) -> Self;

    /// [`Element::from_f32`] for a `v` the caller knows is not NaN: the same bits, without the
    /// NaN case. For a whole op whose inputs are proven finite once (the 4-bit dequant, whose
    /// scales the host bounds at load), not for values it has not checked.
    #[inline]
    #[must_use]
    fn from_f32_finite(v: f32) -> Self {
        Self::from_f32(v)
    }

    /// The identity for `f32`.
    #[inline]
    #[must_use]
    fn round(v: f32) -> f32 {
        Self::from_f32(v).to_f32()
    }

    /// The oracles' `.to(X.dtype)`: round an `f64` value to a narrower storage type (through `f32`,
    /// the way a store of an `f32` intermediate would).
    #[inline]
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "the f64→f32 rounding is the point")]
    fn round64(v: f64) -> f64 {
        if Self::BYTES >= 4 { v } else { f64::from(Self::from_f32(v as f32).to_f32()) }
    }
}

impl Element for f32 {
    const NAME: &'static str = "f32";
    const BYTES: usize = 4;

    #[inline]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline]
    fn from_f32(v: f32) -> Self {
        v
    }
}

/// `bfloat16`: the top 16 bits of an IEEE binary32 — the same exponent range as `f32` with 8
/// bits of mantissa (7 stored). Conversions are exact bit operations, no library needed.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bf16(u16);

impl Bf16 {
    /// Wrap raw bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The raw bits (what lives in a device buffer of `u16`).
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Round-to-nearest-even from `f32` — the conversion `torch`/Triton use for `.to(bfloat16)`.
    #[inline]
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "the shift leaves 16 bits")]
    pub fn from_f32(v: f32) -> Self {
        let b = v.to_bits();
        if v.is_nan() {
            // Stay a (quiet) NaN whatever the discarded low bits were.
            return Self(((b >> 16) | 0x0040) as u16);
        }
        let lsb = (b >> 16) & 1;
        Self((b.wrapping_add(0x7FFF + lsb) >> 16) as u16)
    }

    /// Exact widening.
    #[inline]
    #[must_use]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits((self.0 as u32) << 16)
    }
}

impl core::fmt::Debug for Bf16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}bf16", self.to_f32())
    }
}

impl Element for Bf16 {
    const NAME: &'static str = "bf16";
    const BYTES: usize = 2;

    #[inline]
    fn to_f32(self) -> f32 {
        Bf16::to_f32(self)
    }

    #[inline]
    fn from_f32(v: f32) -> Self {
        Bf16::from_f32(v)
    }

    #[inline]
    fn from_f32_finite(v: f32) -> Self {
        // `Bf16::from_f32`'s round-to-nearest-even arm alone: its NaN arm never runs for a v
        // that is not NaN.
        let b = v.to_bits();
        let lsb = (b >> 16) & 1;
        Bf16((b.wrapping_add(0x7FFF + lsb) >> 16) as u16)
    }
}

/// IEEE `binary16` (`float16`, `torch.half`): 5 exponent bits, 10 stored mantissa bits, with
/// subnormals. Conversions are integer bit operations (round-to-nearest-even, the conversion
/// `torch`, CUDA's `__float2half_rn` and bitsandbytes' stores use), so every lowering computes
/// the same bits with no half-precision hardware or library.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct F16(u16);

impl F16 {
    /// Wrap raw bits.
    #[inline]
    #[must_use]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// The raw bits.
    #[inline]
    #[must_use]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Round-to-nearest-even from `f32`, with gradual underflow and overflow to infinity.
    #[inline]
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "every branch leaves at most 16 bits")]
    pub fn from_f32(v: f32) -> Self {
        let b = v.to_bits();
        let sign = (b >> 16) & 0x8000;
        let abs = b & 0x7FFF_FFFF;
        if abs > 0x7F80_0000 {
            // NaN: quiet, keeping the top of the payload.
            return Self((sign | 0x7E00 | ((abs >> 13) & 0x03FF)) as u16);
        }
        if abs >= 0x477F_F000 {
            // 65520 and above (and infinity): the tie between 65504 and 65536 goes to the even
            // one, which is past the largest finite half.
            return Self((sign | 0x7C00) as u16);
        }
        if abs >= 0x3880_0000 {
            // Normal: rebias the exponent, round the 13 dropped mantissa bits.
            let mut h = ((abs >> 23) - 112) << 10 | ((abs >> 13) & 0x03FF);
            let rem = abs & 0x1FFF;
            if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
                h += 1;
            }
            return Self((sign | h) as u16);
        }
        if abs <= 0x3300_0000 {
            // At most 2^-25, half the smallest subnormal: rounds to zero (the tie is even).
            return Self(sign as u16);
        }
        // Subnormal: the value in units of 2^-24 is `mant · 2^(e - 126)`.
        let e = abs >> 23;
        let mant = (abs & 0x007F_FFFF) | 0x0080_0000;
        let shift = 126 - e;
        let mut h = mant >> shift;
        let rem = mant & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && h & 1 == 1) {
            h += 1;
        }
        Self((sign | h) as u16)
    }

    /// Exact widening.
    #[inline]
    #[must_use]
    pub fn to_f32(self) -> f32 {
        let h = u32::from(self.0);
        let sign = (h & 0x8000) << 16;
        let e = (h >> 10) & 0x1F;
        let m = h & 0x03FF;
        if e == 0 {
            // Zero or subnormal: m · 2^-24, exact in f32.
            #[expect(clippy::cast_precision_loss, reason = "m < 1024 is exact in f32")]
            let mag = (m as f32) * f32::from_bits(0x3380_0000);
            return f32::from_bits(sign | mag.to_bits());
        }
        if e == 31 {
            return f32::from_bits(sign | 0x7F80_0000 | (m << 13));
        }
        f32::from_bits(sign | ((e + 112) << 23) | (m << 13))
    }
}

impl core::fmt::Debug for F16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}f16", self.to_f32())
    }
}

impl Element for F16 {
    const NAME: &'static str = "f16";
    const BYTES: usize = 2;

    #[inline]
    fn to_f32(self) -> f32 {
        F16::to_f32(self)
    }

    #[inline]
    fn from_f32(v: f32) -> Self {
        F16::from_f32(v)
    }
}

