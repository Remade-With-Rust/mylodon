//! A `LoRA` linear is `y = x·Wᵀ + s·(x·Aᵀ)·Bᵀ` with `W` `[out, in]` (NF4 or dense), `A` `[rank,
//! in]`, `B` `[out, rank]`, everything in the compute dtype. Its backward for upstream `dY`, as
//! `LoRA_W.backward` writes it:
//!
//! ```text
//! dA = r(s · (r(dY·B))ᵀ · x)          addmm_(X.t(), dY @ B.t(), alpha=s, beta=0), transposed
//! dB = r(s · dYᵀ · r(x·Aᵀ))           addmm_(A.t() @ X.t(), dY, alpha=s, beta=0), transposed
//! dX = r(dY·W)  — or r(dX + dY·W) when a previous projection already wrote dX (addmm_)
//! dX = r(dX + s · r(dY·B)·A)
//! ```

#![allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "`Backend`'s size depends on the compiled lowerings; the ops take it by reference on every build"
)]
#![allow(clippy::many_single_char_names, reason = "the formulas' names: x, w, a, b, s, e, g, h")]

use mylodon_core::kernel::activation::Gate;
use mylodon_core::kernel::rms_norm::Variant;
use mylodon_core::{Error, F16};

use crate::Lowering;
use crate::backend::{Backend, Buffer, NormAfter, TcKind};
use crate::census::{LORA_MLP_FORWARD, LORA_QKV_FORWARD, LORA_W_FORWARD};
use crate::kqmore::KqMore;
use crate::ops::{gemm_nt, gemm_nt_lora};
use crate::quant4::{Quant4Buffers, dequantize_4bit_on, gemv_4bit_on};
use crate::wave1::{self, Wave};

/// The frozen weight of a linear: 4-bit (dequantised per call, as `fast_dequantize` does) or
/// already in the compute dtype.
pub enum Weight<T: Wave> {
    /// NF4 / FP4 on the device.
    Quant(Quant4Buffers),
    /// Dense `[out, in]`.
    Dense(Buffer<T>),
    /// Ternary (`BitNet` b1.58): `I2_S` codes and a scale, expanded where a product needs them
    /// to the values a [`Weight::Dense`] of the same weights holds.
    Ternary(crate::ternary::TernaryBuffers),
    /// llama.cpp `Q4_K`, as the file holds it ([`crate::kq4`]): expanded where a product needs
    /// the values, read in place by the decode products.
    Kq4(crate::kq4::Kq4Buffers),
    /// llama.cpp `Q6_K` ([`crate::kq6`]), as [`Weight::Kq4`].
    Kq6(crate::kq6::Kq6Buffers),
    /// llama.cpp `Q8_0` or `Q5_K` ([`crate::kqmore`]): the one-token product reads the codes,
    /// anything longer expands the weight.
    KqMore(crate::kqmore::KqMoreBuffers),
}

/// A trainable adapter on one linear: `A` `[rank, in]`, `B` `[out, rank]`, scale `s`.
pub struct Adapter<T: Wave> {
    /// `lora_A.weight`.
    pub a: Buffer<T>,
    /// `lora_B.weight`.
    pub b: Buffer<T>,
    /// `lora_alpha / r` (or `/ √r` for rsLoRA).
    pub s: f32,
    /// Rank.
    pub rank: usize,
    /// `B` is zero (a fresh adapter, not yet trained or loaded): an inference forward's `x · Aᵀ` is
    /// not formed, and a zero one is read in its place — `s · xa · Bᵀ` is zero either way, and
    /// every product is the one it was. Whoever writes the adapter clears it.
    pub zero_b: bool,
}

/// One linear with its optional adapter.
pub struct Linear<T: Wave> {
    /// Output features.
    pub out_f: usize,
    /// Input features.
    pub in_f: usize,
    /// The frozen weight.
    pub w: Weight<T>,
    /// The adapter (`None`: a frozen base projection).
    pub lora: Option<Adapter<T>>,
}

/// Adapter products `x · Aᵀ` held from a training forward for the same Linear's backward, keyed
/// by the adapter's `A` buffer (whose identity lasts across steps: the optimiser writes into it).
mod products {
    use std::any::{Any, TypeId};
    use std::cell::{Cell, RefCell};

    use mylodon_core::{Bf16, F16};

    use crate::backend::Buffer;
    use crate::wave1::Wave;

    /// The held products, typed by element (a boxed `dyn Any` each before: one allocation every
    /// adapter product a training forward held).
    struct Held {
        f32s: Vec<(usize, Buffer<f32>)>,
        bf16s: Vec<(usize, Buffer<Bf16>)>,
        f16s: Vec<(usize, Buffer<F16>)>,
    }

    impl Held {
        /// The products of element `T` (one of the three [`Wave`] types).
        fn of<T: Wave>(&mut self) -> &mut Vec<(usize, Buffer<T>)> {
            let t = TypeId::of::<T>();
            let any: &mut dyn Any = if t == TypeId::of::<f32>() {
                &mut self.f32s
            } else if t == TypeId::of::<Bf16>() {
                &mut self.bf16s
            } else {
                &mut self.f16s
            };
            any.downcast_mut().expect("`Wave` is f32, Bf16 or F16")
        }
    }

    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static HELD: RefCell<Held> =
            const { RefCell::new(Held { f32s: Vec::new(), bf16s: Vec::new(), f16s: Vec::new() }) };
    }

    fn key<T: Wave>(a: &Buffer<T>) -> usize {
        std::ptr::from_ref(a) as usize
    }

    pub(super) fn holding() -> bool {
        ON.with(Cell::get)
    }

    /// Hold `xa`, replacing what an earlier forward of the same Linear held (a recompute).
    pub(super) fn put<T: Wave>(a: &Buffer<T>, xa: Buffer<T>) {
        HELD.with(|h| {
            let mut h = h.borrow_mut();
            let held = h.of::<T>();
            held.retain(|e| e.0 != key(a));
            held.push((key(a), xa));
        });
    }

}

/// Whether this thread holds adapter products (`hold_products`): a forward a backward follows.
#[must_use]
pub fn holding_products() -> bool {
    products::holding()
}

impl<T: Wave> Linear<T> {
    /// Bytes one pass over this linear moves for `m` tokens: `x`, the dense weight, the adapter
    /// and `y` (the census's byte model for the `LoRA` rows).
    #[must_use]
    pub fn bytes(&self, m: usize) -> u64 {
        let t = <T as mylodon_core::Element>::BYTES;
        let r = self.lora.as_ref().map_or(0, |l| l.rank);
        ((m * self.in_f + self.out_f * self.in_f + r * (self.in_f + self.out_f) + m * self.out_f) * t) as u64
    }

    /// The dense weight: dequantised into a scratch buffer, or borrowed. Inside
    /// [`holding_weights`] the expanded weight is kept for the scope and handed to every later
    /// product of the same weight (the same values: only the expansions are saved).
    #[doc(hidden)]
    pub fn with_weight<R>(&self, be: &Backend, f: impl FnOnce(&Buffer<T>) -> Result<R, Error>) -> Result<R, Error> {
        if let Weight::Dense(w) = &self.w {
            return f(w);
        }
        if !weights_held() {
            return f(&self.expanded(be)?);
        }
        let key = std::ptr::from_ref(&self.w) as usize;
        let found = HELD_WEIGHTS.with(|h| {
            h.borrow().iter().find(|(k, _)| *k == key).and_then(|(_, w)| w.clone().downcast::<Buffer<T>>().ok())
        });
        let w = if let Some(w) = found {
            w
        } else {
            let w = std::rc::Rc::new(self.expanded(be)?);
            HELD_WEIGHTS.with(|h| h.borrow_mut().push((key, w.clone())));
            w
        };
        f(&w)
    }

    /// A quantised weight expanded whole into a scratch buffer (every element written, so pooled
    /// scratch is safe); a dense one copied (not reached: [`Self::with_weight`] borrows it).
    fn expanded(&self, be: &Backend) -> Result<Buffer<T>, Error> {
        EXPANDED.with(|n| n.set(n.get() + 1));
        match &self.w {
            Weight::Dense(d) => {
                let mut w = be.scratch::<T>(d.len())?;
                be.copy(d, 0, &mut w, 0, d.len())?;
                Ok(w)
            }
            Weight::Quant(q) => {
                let mut w = be.scratch::<T>(q.numel())?;
                dequantize_4bit_on(be, q, &mut w)?;
                Ok(w)
            }
            Weight::Ternary(t) => {
                let mut w = be.scratch::<T>(t.numel())?;
                crate::ternary::dequantize_ternary_on(be, t, &mut w)?;
                Ok(w)
            }
            Weight::Kq4(q) => {
                let mut w = be.scratch::<T>(q.numel())?;
                crate::kq4::dequantize_kq4_on(be, q, &mut w)?;
                Ok(w)
            }
            Weight::Kq6(q) => {
                let mut w = be.scratch::<T>(q.numel())?;
                crate::kq6::dequantize_kq6_on(be, q, &mut w)?;
                Ok(w)
            }
            Weight::KqMore(q) => {
                let mut w = be.scratch::<T>(q.numel())?;
                crate::kqmore::dequantize_on(be, q, &mut w)?;
                Ok(w)
            }
        }
    }

    /// A served GGUF's projection (no adapter, fast mode, nothing held for a backward): the product
    /// read from the file's own codes where a path takes it, by `m` and the weight's type. `false`,
    /// having done nothing, where none does: the caller expands the weight and tiles.
    fn served(&self, be: &Backend, m: usize, x: &Buffer<T>, y: &mut Buffer<T>) -> Result<bool, Error> {
        let (paths, one) = (served_paths(), (self.out_f, self.in_f));
        let dims = (m, self.out_f, self.in_f);
        // Off CUDA the many-token launches give way at once where Vulkan has the `f16`
        // tensor-core prefill, and at 64 tokens where it does not (there the alternative tiles the
        // expanded weight without tensor cores): `served_many_rows`.
        let cuda = matches!(be.lowering(), Lowering::Nvptx | Lowering::Nvvm);
        let many = match (cuda, in_batched()) {
            (true, true) => served_many().max(16),
            (true, false) => served_many(),
            // Weights in the lane order have no row entry: past the few-token products, the tile.
            (false, _) if matches!(&self.w, Weight::Kq4(q) if be.in_lane_order(q.raw())) => be.few_tokens(),
            // `Q5_K` and `Q8_0` have no tensor-core product here: past the groups the weight is expanded.
            (false, _) if matches!(&self.w, Weight::KqMore(_)) && be.has_tensor_core_prefill() => 4,
            (false, _) => served_many_rows(be),
        };
        // The in-product expansion's ceiling is CUDA's (each block of rows expands the weight's
        // tiles again); Vulkan's `f16` path expands each weight once a pass, so it takes any `m`.
        let tiled = if cuda { tiled_ceiling() } else { usize::MAX };
        Ok(match &self.w {
            // `Q4_K` and `Q6_K` on the batch-invariant tensor-core products at every token count a
            // step takes (each token's row the same bits however many).
            Weight::Kq4(q) if decode_tc(be) && (m == 1 || m <= many) && paths & 1 != 0 => {
                be.try_gemv_kq_tc(dims, (q.raw(), TcKind::Q4), x, y)?
            }
            Weight::Kq6(q) if decode_tc(be) && (m == 1 || m <= many) && paths & 16 != 0 => {
                be.try_gemv_kq_tc(dims, (q.raw(), TcKind::Q6), x, y)?
            }
            Weight::KqMore(q) if decode_tc(be) && (m == 1 || m <= many) && paths & 64 != 0 => {
                be.try_gemv_kq_tc(dims, (q.raw(), more_kind(q.kind())), x, y)?
            }
            // One token (a decode step): the warp-a-row products.
            Weight::Dense(w) if m == 1 && paths & 8 != 0 => be.try_gemv(one, w, x, y)?,
            Weight::Kq6(q) if m == 1 && paths & 16 != 0 => be.try_gemv_kq6(one, q, x, y)?,
            Weight::Kq4(q) if m == 1 && paths & 1 != 0 => be.try_gemv_kq4(one, q, x, y)?,
            Weight::KqMore(q) if m == 1 && paths & 64 != 0 => crate::kqmore::gemv_on(be, q, one, x, y)?,
            // A few tokens (a short prompt, a turn's new tokens): the codes read once a launch
            // of up to sixteen, where the tiled product first expands the whole weight (~80 ms
            // a prefill on Qwen3-4B, however short).
            Weight::Kq4(q) if m > 1 && m <= many => crate::kq4::gemv_many_on(be, q, dims, x, y)?,
            Weight::Kq6(q) if m > 1 && m <= many => crate::kq6::gemv_many_on(be, q, dims, x, y)?,
            Weight::KqMore(q) if m > 1 && m <= many && paths & 64 != 0 => {
                crate::kqmore::gemv_many_on(be, q, dims, x, y)?
            }
            // More than that: the codes fed to the tensor-core product itself, each tile
            // expanded in shared memory (no expanded copy of the weight written and read back).
            Weight::Kq4(q) if m > many && m <= tiled && paths & 32 != 0 => crate::kq4::gemm_tc_on(be, q, dims, x, y)?,
            Weight::Kq6(q) if m > many && m <= tiled && paths & 32 != 0 => crate::kq6::gemm_tc_on(be, q, dims, x, y)?,
            Weight::KqMore(q) if m > many && m <= tiled && paths & 32 != 0 => {
                crate::kqmore::gemm_tc_on(be, q, dims, x, y)?
            }
            _ => false,
        })
    }

    /// The frozen product alone, `y = x · Wᵀ` for `m` rows. On Vulkan in fast mode, one token on a
    /// 4-bit weight reads the nibbles in one launch (`GEMV_4BIT`) where the weight was expanded
    /// whole and then multiplied (two launches, and the expanded weight written and read back every
    /// decode step); its sums run in another order, so not in exact mode.
    fn base(&self, be: &Backend, m: usize, x: &Buffer<T>, y: &mut Buffer<T>) -> Result<(), Error> {
        if let (1, Weight::Quant(q), Lowering::SpirV, true, false) =
            (m, &self.w, be.lowering(), crate::ops::tensor_cores(), products::holding())
        {
            return gemv_4bit_on(be, q, self.out_f, self.in_f, x, y);
        }
        let part = if self.out_f > 2 * self.in_f {
            1
        } else if self.in_f > 2 * self.out_f {
            4
        } else {
            2
        };
        if half_on(be, m, part) {
            let xh = half_input(be, m * self.in_f, x)?;
            let w = self.held_half(be)?;
            if be.try_gemm_half((m, self.in_f), &xh, &mut [(&*w, self.out_f, &mut *y)])? {
                return Ok(());
            }
        }
        self.with_weight(be, |w| gemm_nt(be, m, self.out_f, self.in_f, x, w, y))
    }

    /// The weight in `f16` ([`half_on`]'s products), expanded straight from the codes and kept for
    /// the [`holding_weights`] scope as [`Self::with_weight`] keeps the `bf16` one.
    fn held_half(&self, be: &Backend) -> Result<std::rc::Rc<Buffer<F16>>, Error> {
        // Beside the `bf16` copy's key: an odd address.
        let key = std::ptr::from_ref(&self.w) as usize + 1;
        let found = HELD_WEIGHTS.with(|h| {
            h.borrow().iter().find(|(a, _)| *a == key).and_then(|(_, w)| w.clone().downcast::<Buffer<F16>>().ok())
        });
        if let Some(w) = found {
            return Ok(w);
        }
        EXPANDED.with(|n| n.set(n.get() + 1));
        let mut w = be.scratch::<F16>(self.out_f * self.in_f)?;
        let done = match &self.w {
            Weight::Kq4(q) => be.try_dq_kq4(q, &mut w)?,
            Weight::Kq6(q) => be.try_dq_kq6(q, &mut w)?,
            Weight::KqMore(q) => be.try_dq_kq_more(q.kind(), q.raw(), self.out_f * self.in_f, &mut w)?,
            _ => false,
        };
        if !done && !be.try_to_f16(&self.expanded(be)?, self.out_f * self.in_f, &mut w)? {
            return Err(Error::LoweringUnavailable);
        }
        let w = std::rc::Rc::new(w);
        HELD_WEIGHTS.with(|h| h.borrow_mut().push((key, w.clone())));
        Ok(w)
    }

    /// `y = matmul_lora(x)` for `m` tokens.
    ///
    /// # Errors
    /// Shape errors, launch errors.
    pub fn forward(&self, be: &Backend, m: usize, x: &Buffer<T>, y: &mut Buffer<T>) -> Result<(), Error> {
        // Fast mode, one token (a cached decode step) on a 4-bit weight: two warp-a-row GEMVs,
        // the adapter's `x · Aᵀ` and the projection with `s · xa · Bᵀ` added, reading the
        // nibbles once, where the product refuses so few rows and the weight was dequantised
        // whole for one row.
        // A cached chunk of a few tokens takes the many-token GEMVs (`decoding`).
        if m > 1 && m <= 16 && in_decoding() && decode_grouped(be, m, x, &mut [(self, &mut *y, 0)])? {
            return Ok(());
        }
        if self.lora.is_none() && crate::ops::tensor_cores() && !products::holding() && self.served(be, m, x, y)? {
            return Ok(());
        }
        if self.lora.is_none()
            && !products::holding()
            && matches!(self.w, Weight::Kq4(_) | Weight::Kq6(_) | Weight::KqMore(_))
            // Past the ceiling the expanded road is the measured choice, not a fall.
            && m <= tiled_ceiling()
        {
            crate::slow::note(
                "a compressed weight expanded whole for its product (width {a}, {b} tokens)",
                self.in_f,
                m,
            );
        }
        if let (1, Weight::Quant(q), true, false) = (m, &self.w, crate::ops::tensor_cores(), products::holding()) {
            let dims = (self.out_f, self.in_f);
            match &self.lora {
                Some(l) => {
                    if l.zero_b {
                        // `B` zero: no `x · Aᵀ` formed; the GEMV reads zeros in its place.
                        if let Some(z) = be.view(be.zeros_kept::<T>(l.rank)?, 0, l.rank)?
                            && be.try_gemv_q4(dims, q, x, Some((&z, &l.b, l.s)), y)?
                        {
                            return Ok(());
                        }
                    } else {
                        let mut xa = be.scratch::<T>(l.rank)?;
                        if be.try_gemv((l.rank, self.in_f), &l.a, x, &mut xa)?
                            && be.try_gemv_q4(dims, q, x, Some((&xa, &l.b, l.s)), y)?
                        {
                            return Ok(());
                        }
                    }
                }
                None if be.try_gemv_q4(dims, q, x, None, y)? => return Ok(()),
                None => {}
            }
        }
        let Some(l) = &self.lora else {
            return self.base(be, m, x, y);
        };
        // `x · Aᵀ` first: the projection's GEMM then adds `s · xa · Bᵀ` itself (fast mode). An
        // inference forward of an adapter whose `B` is zero reads zeros instead.
        {
            let zero = if l.zero_b && !products::holding() {
                be.view(be.zeros_kept::<T>(m * l.rank)?, 0, m * l.rank)?
            } else {
                None
            };
            // `B` zero and no view to read zeros through (Vulkan): the adapter's term is zero, so
            // the base product alone -- not `x · Aᵀ`, the product, and an `addmm` adding zeros
            // (two launches a projection; a `-0.0` output then stays `-0.0` instead of `+0.0`).
            if zero.is_none() && l.zero_b && !products::holding() {
                return self.base(be, m, x, y);
            }
            let mut own = None;
            let xa: &Buffer<T> = if let Some(z) = &zero {
                z
            } else {
                let mut xa = be.scratch::<T>(m * l.rank)?;
                gemm_nt(be, m, l.rank, self.in_f, x, &l.a, &mut xa)?;
                own.insert(xa)
            };
            // Fast mode on a 4-bit weight: the product reads the nibbles itself (no dequant).
            let fused = match &self.w {
                Weight::Quant(q) if crate::ops::tensor_cores() && crate::ops::tc_q4() && l.rank == 16 => {
                    be.try_gemm_tc_q4(m, self.out_f, self.in_f, false, x, q, xa, &l.b, false, l.s, y)?
                }
                _ => false,
            };
            if !fused {
                self.with_weight(be, |w| {
                    gemm_nt_lora(be, m, self.out_f, self.in_f, false, x, w, (xa, &l.b, false, l.s), y)
                })?;
            }
            // A training forward keeps `x · Aᵀ` for this Linear's backward, which needs exactly
            // it (same `x`, same `A`: the adapters change only after the step).
            if products::holding()
                && let Some(xa) = own
            {
                products::put(&l.a, xa);
            }
        }
        Ok(())
    }

    /// [`Self::forward_quantized`] with `norm` fused after it in one launch
    /// ([`Backend::try_gemv_t2_norm`]): fast mode, one token (a decode step), a ternary weight
    /// whose row the fused norm holds -- the bits of the product then the norm's launch.
    /// `Ok(false)` elsewhere, with neither formed: the caller runs the product and the norm.
    ///
    /// # Errors
    /// Shape errors, launch errors.
    pub fn forward_quantized_norm(
        &self,
        be: &Backend,
        m: usize,
        x: &Buffer<T>,
        xq: &Buffer<T>,
        y: &mut Buffer<T>,
        norm: NormAfter<'_, T>,
    ) -> Result<bool, Error> {
        // The fused norm's bits are the fast-mode norm's (`rms_fwd_tc`): only where that runs.
        if let (1, Weight::Ternary(t), true, false) = (m, &self.w, crate::wave1::fast_elem(), products::holding()) {
            let dims = (self.out_f, self.in_f);
            return match &self.lora {
                Some(l) if !l.zero_b => {
                    let mut xa = be.scratch::<T>(l.rank)?;
                    Ok(be.try_gemv((l.rank, self.in_f), &l.a, x, &mut xa)?
                        && be.try_gemv_t2_norm(dims, t, xq, Some((&xa, &l.b, l.s)), y, norm)?)
                }
                _ => be.try_gemv_t2_norm(dims, t, xq, None, y, norm),
            };
        }
        Ok(false)
    }

    /// `BitNet` b1.58's `AutoBitLinear` under a PEFT adapter: the frozen product on `xq`, the
    /// activation-quantised input ([`wave1::act_quant_on`]), and the adapter's on `x`, the raw
    /// one -- PEFT's `base_layer(x) + lora_B(lora_A(x)) · s`, where the base layer quantises its
    /// own input. One GEMM adds both, as [`Linear::forward`] does. The quantiser's backward is
    /// the identity, so [`Linear::backward`] (on `x`) is this forward's backward.
    ///
    /// # Errors
    /// Shape errors, launch errors.
    pub fn forward_quantized(
        &self,
        be: &Backend,
        m: usize,
        x: &Buffer<T>,
        xq: &Buffer<T>,
        y: &mut Buffer<T>,
    ) -> Result<(), Error> {
        // Fast mode, one token (a decode step) on a ternary weight: the GEMV reads the codes, the
        // adapter's `xa` formed from the raw `x` (PEFT: the adapter does not see the quantiser).
        if let (1, Weight::Ternary(t), true, false) = (m, &self.w, crate::ops::tensor_cores(), products::holding()) {
            let dims = (self.out_f, self.in_f);
            match &self.lora {
                Some(l) if !l.zero_b => {
                    let mut xa = be.scratch::<T>(l.rank)?;
                    if be.try_gemv((l.rank, self.in_f), &l.a, x, &mut xa)?
                        && be.try_gemv_t2(dims, t, xq, Some((&xa, &l.b, l.s)), y)?
                    {
                        return Ok(());
                    }
                }
                // No adapter, or one whose `B` is zero: the base product alone.
                _ => {
                    if be.try_gemv_t2(dims, t, xq, None, y)? {
                        return Ok(());
                    }
                }
            }
        }
        let Some(l) = &self.lora else {
            return self.with_weight(be, |w| gemm_nt(be, m, self.out_f, self.in_f, xq, w, y));
        };
        let zero = if l.zero_b && !products::holding() {
            be.view(be.zeros_kept::<T>(m * l.rank)?, 0, m * l.rank)?
        } else {
            None
        };
        // `B` zero and no view of zeros (Vulkan): the base product alone, as in `forward`.
        if zero.is_none() && l.zero_b && !products::holding() {
            return self.with_weight(be, |w| gemm_nt(be, m, self.out_f, self.in_f, xq, w, y));
        }
        let mut own = None;
        let xa: &Buffer<T> = if let Some(z) = &zero {
            z
        } else {
            let mut xa = be.scratch::<T>(m * l.rank)?;
            gemm_nt(be, m, l.rank, self.in_f, x, &l.a, &mut xa)?;
            own.insert(xa)
        };
        // Fast mode on a ternary weight: the product reads the 2-bit codes itself (no expansion).
        let fused = match &self.w {
            Weight::Ternary(t) if crate::ops::tensor_cores() && l.rank == 16 => {
                be.try_gemm_tc_t2(m, self.out_f, self.in_f, false, xq, t, xa, &l.b, false, l.s, y)?
            }
            _ => false,
        };
        if !fused {
            self.with_weight(be, |w| {
                gemm_nt_lora(be, m, self.out_f, self.in_f, false, xq, w, (xa, &l.b, false, l.s), y)
            })?;
        }
        if products::holding()
            && let Some(xa) = own
        {
            products::put(&l.a, xa);
        }
        Ok(())
    }
}

// The adapter products above (`xa`, `ha`, `yb`), `Bᵀ` and the gradients `dA` / `dB` take pooled
// scratch: each is written whole by its GEMM (`nt` / `nn` without accumulating, or `tn`'s final
// store) or the transpose. Only `tn`'s own `f32` accumulator is zero-filled.

/// `LoRA_W.forward`.
///
/// # Errors
/// Shape errors, launch errors.
pub fn lora_w_forward<T: Wave>(
    be: &Backend,
    o: &Linear<T>,
    m: usize,
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<(), Error> {
    o.forward(be, m, x, y)?;
    LORA_W_FORWARD.record(be.lowering(), m as u64, (m * o.out_f) as u64, o.bytes(m));
    Ok(())
}

/// The three projections of attention.
pub struct Qkv<T: Wave> {
    /// Query.
    pub q: Linear<T>,
    /// Key.
    pub k: Linear<T>,
    /// Value.
    pub v: Linear<T>,
}

/// `LoRA_QKV.forward`: `(q, k, v)` for `m` tokens.
///
/// # Errors
/// Shape errors, launch errors.
pub fn lora_qkv_forward<T: Wave>(
    be: &Backend,
    p: &Qkv<T>,
    m: usize,
    x: &Buffer<T>,
    q: &mut Buffer<T>,
    k: &mut Buffer<T>,
    v: &mut Buffer<T>,
) -> Result<(), Error> {
    if !decode_grouped(be, m, x, &mut [(&p.q, q, 0), (&p.k, k, 0), (&p.v, v, 0)])?
        && !qkv_grouped(be, p, m, x, [q, k, v])?
        && !served_qkv_grouped(be, p, m, x, [q, k, v])?
        && !served_qkv_blk3(be, p, m, x, [q, k, v])?
    {
        p.q.forward(be, m, x, q)?;
        p.k.forward(be, m, x, k)?;
        p.v.forward(be, m, x, v)?;
    }
    LORA_QKV_FORWARD.record(
        be.lowering(),
        m as u64,
        (m * (p.q.out_f + p.k.out_f + p.v.out_f)) as u64,
        p.q.bytes(m) + p.k.bytes(m) + p.v.bytes(m),
    );
    Ok(())
}

/// The most tokens a served weight's product takes with its codes fed to the tensor-core product.
fn served_tiled() -> usize {
    512
}

/// [`served_tiled`] inside [`holding_weights`]: there a weight is expanded once for several passes,
/// so the expanded road is the cheaper sooner.
fn held_tiled() -> usize {
    384
}

/// The codes-fed products' ceiling here: [`held_tiled`] inside [`holding_weights`], else
/// [`served_tiled`].
fn tiled_ceiling() -> usize {
    if weights_held() { held_tiled() } else { served_tiled() }
}

/// The most tokens a served weight's product takes through the many-token launches. Measured on
/// Qwen3-4B (RTX 4060): they cost ~5 ms a token whatever the launch's width, the expand-and-tile
/// road ~80 ms flat to a few dozen tokens: 8 tokens 85 -> 44 ms, 16 tokens 99 -> 82, 29 tokens 78
/// -> 165 (so not taken there). [`set_served_many`] raises the default for a `Q4_K_M` file.
fn served_many() -> usize {
    static MANY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MANY.get_or_init(|| SERVED_MANY_DEFAULT.load(std::sync::atomic::Ordering::Relaxed))
}

static SERVED_MANY_DEFAULT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(12);

/// Read once, at the first prompt, so set it before.
pub fn set_served_many(tokens: usize) {
    SERVED_MANY_DEFAULT.store(tokens, std::sync::atomic::Ordering::Relaxed);
}

/// Rows a warp of the many-token `Q4_K` (`six` false) or `Q6_K` products on CUDA for a launch of
/// `tokens` (4, 8 or 16); 0 the warp-a-row entries. Every row's bits are the same either way. By
/// default as many rows as keep a lane's sums (`tokens` x rows) at 32: 4 at 4 and 8 tokens, 2 at
/// 16. Measured on Qwen3-4B `Q4_K` (16 chats, three interleaved rounds): rows 2 at 16 tokens 156.8
/// -> 194.5 tok/s aggregate (rows 4 176.3); rows 4 at 4 tokens 117.5 -> 140.5 (rows 2 132.6).
#[cfg(feature = "cuda")]
pub(crate) fn kq_many_rows(six: bool, tokens: usize) -> usize {
    let _ = six;
    if tokens >= 16 { 2 } else { 4 }
}

/// Rows a warp of a batched step's `bf16` head on CUDA. The same bits either way.
#[cfg(feature = "cuda")]
pub(crate) fn head_rows() -> usize {
    2
}

/// It was 4 while that prefill took ~240 ms however short the prompt. On the 64-row tile a cutoff
/// of 4 cost prompts of 2 / 3 / 4 tokens 33 / 37 / 41 ms against 26 / 24 / 26: no grouped products,
/// and every `Q6_K` weight on the row entry.
fn served_many_rows(be: &Backend) -> usize {
    if be.has_tensor_core_prefill() { be.few_tokens() } else { 64 }
}

/// A served GGUF's decode paths, a bit each: 1 the `Q4_K` product, 2 its grouped launch, 4 its
/// fused `SwiGLU`, 8 the dense GEMV of an adapterless weight, 16 the `Q6_K` product, 32 the
/// tensor-core `Q4_K` product of a prefill, 64 the `Q8_0` and `Q5_K` products. With a bit off the
/// step takes the path below it (the weight expanded, the tiled product): the arm to hold each
/// against. Whether a served `Q4_K` or `Q6_K` product of a decode step's size (up to 16 tokens)
/// takes the batch-invariant tensor-core products (`Backend::try_gemv_kq_tc`, grouped:
/// `Backend::try_gemv_kq_tc_group`): their own bits, the same for a token alone or among 16, where
/// the GEMVs' fused `SwiGLU` steps aside. Qwen3-4B: 16 chats 2.1x, 4 chats +30 %, one level; G1
/// 6/6.
///
/// CUDA only, where the products are: each caller takes this path INSTEAD of the GEMVs, so on for a
/// lowering without them it sent every Vulkan decode product to the expanded weight.
pub(crate) fn decode_tc(be: &Backend) -> bool {
    matches!(be.lowering(), Lowering::Nvptx | Lowering::Nvvm)
}

fn served_paths() -> u32 {
    127
}

/// Whether served `Q4_K` weights are read from their codes at every token count: the one-token
/// products (1) and the prompt's (32) both on ([`served_paths`]).
pub(crate) fn served_by_codes() -> bool {
    served_paths() & 1 != 0 && served_paths() & 32 != 0
}

/// `kind` as the tensor-core decode products name it.
fn more_kind(kind: KqMore) -> TcKind {
    match kind {
        KqMore::Q5 => TcKind::Q5,
        KqMore::Q8 => TcKind::Q8,
    }
}

/// `l`'s format where the tensor-core decode products read it.
fn tc_kind<T: Wave>(l: &Linear<T>) -> Option<TcKind> {
    match &l.w {
        Weight::Kq4(_) => Some(TcKind::Q4),
        Weight::KqMore(q) => Some(more_kind(q.kind())),
        Weight::Kq6(_) => Some(TcKind::Q6),
        _ => None,
    }
}

/// `l`'s device blocks where it is a `kind` weight, for `Backend::try_gemv_kq_tc_group`.
fn tc_raw<T: Wave>(l: &Linear<T>, kind: TcKind) -> Option<&Buffer<i32>> {
    match (&l.w, kind) {
        (Weight::Kq4(q), TcKind::Q4) => Some(q.raw()),
        (Weight::KqMore(q), _) if more_kind(q.kind()) == kind => Some(q.raw()),
        (Weight::Kq6(q), TcKind::Q6) => Some(q.raw()),
        _ => None,
    }
}

/// Fast mode, one token (a cached decode step), projections of the same `x`, each a 4-bit weight
/// with an adapter: every `x · Aᵀ` in one launch and every projection in one more
/// (`Backend::try_gemv_q4_group`), where each took two. `false`, having done nothing, otherwise.
fn decode_grouped<T: Wave>(
    be: &Backend,
    m: usize,
    x: &Buffer<T>,
    parts: &mut [(&Linear<T>, &mut Buffer<T>, usize)],
) -> Result<bool, Error> {
    if !(m == 1 || (m <= 16 && in_decoding())) || !crate::ops::tensor_cores() || products::holding() {
        return Ok(false);
    }
    let k = parts.first().map_or(0, |p| p.0.in_f);
    // `Q4_K` or `Q6_K` weights without adapters (a served GGUF), all of one kind, up to 16 tokens:
    // the batch-invariant tensor-core products in one launch.
    if decode_tc(be)
        && served_paths() & 2 != 0
        && parts.len() <= 3
        && parts.iter().all(|p| p.0.lora.is_none() && p.2 == 0 && p.0.in_f == k)
    {
        let raw = tc_raw::<T>;
        let Some(kind) = parts.first().and_then(|p| tc_kind(p.0)) else { return Ok(false) };
        let tc = (m, k, kind);
        // The groups in an array of their own length (no vector a step).
        return match parts {
            [p0] => {
                let Some(r0) = raw(p0.0, kind) else { return Ok(false) };
                be.try_gemv_kq_tc_group(tc, x, &mut [(r0, &mut *p0.1, p0.0.out_f)])
            }
            [p0, p1] => {
                let (Some(r0), Some(r1)) = (raw(p0.0, kind), raw(p1.0, kind)) else { return Ok(false) };
                be.try_gemv_kq_tc_group(tc, x, &mut [(r0, &mut *p0.1, p0.0.out_f), (r1, &mut *p1.1, p1.0.out_f)])
            }
            [p0, p1, p2] => {
                let (Some(r0), Some(r1), Some(r2)) = (raw(p0.0, kind), raw(p1.0, kind), raw(p2.0, kind)) else {
                    return Ok(false);
                };
                be.try_gemv_kq_tc_group(
                    tc,
                    x,
                    &mut [(r0, &mut *p0.1, p0.0.out_f), (r1, &mut *p1.1, p1.0.out_f), (r2, &mut *p2.1, p2.0.out_f)],
                )
            }
            _ => Ok(false),
        };
    }
    // `Q4_K` weights without adapters (a served GGUF), one token: one launch for the group.
    if m == 1
        && served_paths() & 2 != 0
        && !decode_tc(be)
        && parts.len() <= 3
        && parts.iter().all(|p| matches!(p.0.w, Weight::Kq4(_)) && p.0.lora.is_none() && p.2 == 0 && p.0.in_f == k)
    {
        // The groups in an array of their own length (cut 4; a vector a call before).
        #[cfg(feature = "vulkan")]
        let array = crate::vulkan::cut(4);
        #[cfg(not(feature = "vulkan"))]
        let array = true;
        if array {
            return match parts {
                [p0] => {
                    let Weight::Kq4(q0) = &p0.0.w else { return Ok(false) };
                    be.try_gemv_kq4_group(k, x, &mut [(q0, &mut *p0.1, p0.0.out_f)])
                }
                [p0, p1] => {
                    let (Weight::Kq4(q0), Weight::Kq4(q1)) = (&p0.0.w, &p1.0.w) else { return Ok(false) };
                    be.try_gemv_kq4_group(k, x, &mut [(q0, &mut *p0.1, p0.0.out_f), (q1, &mut *p1.1, p1.0.out_f)])
                }
                [p0, p1, p2] => {
                    let (Weight::Kq4(q0), Weight::Kq4(q1), Weight::Kq4(q2)) = (&p0.0.w, &p1.0.w, &p2.0.w) else {
                        return Ok(false);
                    };
                    be.try_gemv_kq4_group(
                        k,
                        x,
                        &mut [(q0, &mut *p0.1, p0.0.out_f), (q1, &mut *p1.1, p1.0.out_f), (q2, &mut *p2.1, p2.0.out_f)],
                    )
                }
                _ => Ok(false),
            };
        }
        let mut groups = Vec::with_capacity(parts.len());
        for (lin, y, _) in parts.iter_mut() {
            let Weight::Kq4(q) = &lin.w else { return Ok(false) };
            groups.push((q, &mut **y, lin.out_f));
        }
        return be.try_gemv_kq4_group(k, x, &mut groups);
    }
    // The groups in an array of their own length (a vector a call before).
    let r = match parts {
        [p0] => group(p0).map(|g0| be.try_gemv_q4_group((k, m), x, &mut [g0])),
        [p0, p1] => group(p0).zip(group(p1)).map(|(g0, g1)| be.try_gemv_q4_group((k, m), x, &mut [g0, g1])),
        [p0, p1, p2] => group(p0)
            .zip(group(p1))
            .zip(group(p2))
            .map(|((g0, g1), g2)| be.try_gemv_q4_group((k, m), x, &mut [g0, g1, g2])),
        _ => None,
    };
    r.unwrap_or(Ok(false))
}

/// One part of [`decode_grouped`] as the grouped launch takes it: `None` unless a 4-bit weight
/// with an adapter.
fn group<'a, T: Wave>(
    (lin, y, at): &'a mut (&Linear<T>, &mut Buffer<T>, usize),
) -> Option<crate::backend::Q4Gemv<'a, T>> {
    let (Weight::Quant(q), Some(l)) = (&lin.w, &lin.lora) else { return None };
    let zero = l.zero_b && !products::holding();
    Some(crate::backend::Q4Gemv { q, a: &l.a, b: &l.b, zero, s: l.s, y: &mut **y, at: *at, n: lin.out_f })
}

/// The most (token, expert) pairs [`moe_experts_batched`] takes: a decode step's (eight a token),
/// where every expert launch is launch-bound. Past it, each pair reads its expert's weights again,
/// and the expert-by-expert products share them across the expert's tokens.
pub const MOE_BATCHED_PAIRS: usize = 64;

/// A mixture-of-experts layer's routed experts, `SwiGLU` MLPs with 4-bit weights and no adapters,
/// for every pair at once in fast mode (inference, no products held): `pairs[p] = (token, expert)`
/// writes row `p` of `ye` (`[pairs, hidden]`) from the token's row of `x`, the bits of
/// [`lora_mlp_forward`] for that expert and row. `false`, having done nothing, where that does not
/// run (another lowering or mode, more than [`MOE_BATCHED_PAIRS`] pairs, a weight not 4-bit).
///
/// # Errors
/// Shape errors, launch errors.
pub fn moe_experts_batched<T: Wave>(
    be: &Backend,
    experts: &[Mlp<T>],
    pairs: &[(usize, usize)],
    x: &Buffer<T>,
    ye: &mut Buffer<T>,
) -> Result<bool, Error> {
    if pairs.is_empty()
        || pairs.len() > MOE_BATCHED_PAIRS
        || !crate::ops::tensor_cores()
        || products::holding()
    {
        return Ok(false);
    }
    let mut jobs = Vec::with_capacity(pairs.len());
    for &(token, e) in pairs {
        let Some(p) = experts.get(e) else { return Err(Error::ShapeMismatch) };
        let (Weight::Quant(gate), Weight::Quant(up), Weight::Quant(down), Gate::Swiglu) =
            (&p.gate.w, &p.up.w, &p.down.w, p.kind)
        else {
            return Ok(false);
        };
        if p.gate.lora.is_some() || p.up.lora.is_some() || p.down.lora.is_some() {
            return Ok(false);
        }
        jobs.push(crate::backend::MoePair { gate, up, down, token });
    }
    let p = &experts[pairs[0].1];
    be.try_moe_q4((p.gate.in_f, p.gate.out_f, p.down.out_f), x, &jobs, ye)
}

/// [`lora_mlp_forward`]'s gate, up and `SwiGLU` for one token in fast mode (inference, no
/// products held for a backward), both 4-bit with adapters: `h`, or `None` where that does not run.
fn decode_swiglu<T: Wave>(be: &Backend, p: &Mlp<T>, m: usize, x: &Buffer<T>) -> Result<Option<Buffer<T>>, Error> {
    if m != 1 || p.kind != Gate::Swiglu || !crate::ops::tensor_cores() || products::holding() {
        return Ok(None);
    }
    // `Q4_K` gate and up without adapters (a served GGUF).
    if let (Weight::Kq4(qg), None, Weight::Kq4(qu), None, true) =
        (&p.gate.w, &p.gate.lora, &p.up.w, &p.up.lora, served_paths() & 4 != 0 && !decode_tc(be))
    {
        let n = p.gate.out_f;
        let mut h = be.scratch::<T>(n)?;
        return Ok(be.try_gemv_kq4_swiglu((n, p.gate.in_f), x, (qg, qu), &mut h)?.then_some(h));
    }
    let (Weight::Quant(qg), Some(lg), Weight::Quant(qu), Some(lu)) = (&p.gate.w, &p.gate.lora, &p.up.w, &p.up.lora)
    else {
        return Ok(None);
    };
    let n = p.gate.out_f;
    let mut h = be.scratch::<T>(n)?;
    let gate = crate::backend::Q4Proj { q: qg, a: &lg.a, b: &lg.b, zero: lg.zero_b, s: lg.s, n };
    let up = crate::backend::Q4Proj { q: qu, a: &lu.a, b: &lu.b, zero: lu.zero_b, s: lu.s, n: p.up.out_f };
    Ok(be.try_gemv_q4_swiglu(p.gate.in_f, x, (gate, up), &mut h)?.then_some(h))
}

thread_local! {
    /// Inside [`decoding`].
    static DECODING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static BATCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Inside [`holding_weights`]: the weights expanded so far, keyed by the weight's address.
    static HELD_WEIGHTS: std::cell::RefCell<Vec<(usize, std::rc::Rc<dyn std::any::Any>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Inside [`sharing_half_input`].
    static SHARING_HALF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Inside [`sharing_half_input`]: the activations in `f16`, once a product has converted them.
    static HALF_INPUT: std::cell::RefCell<Option<std::rc::Rc<Buffer<F16>>>> = const { std::cell::RefCell::new(None) };
    static HOLDING_WEIGHTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static EXPANDED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Set once an `f16` sum overflowed ([`half_failed`]): this process keeps to `bf16` from then on.
static HALF_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the product `part` (`half_parts`) of `m` tokens runs on `f16` sums: inside
/// [`holding_weights`] only, the long prompts' passes.
fn half_on(be: &Backend, m: usize, part: u32) -> bool {
    let _ = part;
    m > 64
        && weights_held()
        && !HALF_OFF.load(std::sync::atomic::Ordering::Relaxed)
        && be.has_half_products()
}

/// Whether the `f16` sums of the prompt just run overflowed: they are then off for good, and the
/// caller runs it again (on `bf16`). Costs one read of a device word, and none where no product
/// takes them.
///
/// # Errors
/// Device errors.
pub fn half_failed(be: &Backend) -> Result<bool, Error> {
    use std::sync::atomic::Ordering::Relaxed;
    if HALF_OFF.load(Relaxed) || !be.has_half_products() || !be.half_overflowed()? {
        return Ok(false);
    }
    HALF_OFF.store(true, Relaxed);
    eprintln!("mylodon: this model's values are too large for half-precision sums; long prompts use bf16 from here on");
    Ok(true)
}

/// `x`'s `len` values in `f16`, converted once for the two products of [`sharing_half_input`].
fn half_input<T: Wave>(be: &Backend, len: usize, x: &Buffer<T>) -> Result<std::rc::Rc<Buffer<F16>>, Error> {
    if let Some(v) = HALF_INPUT.with(|h| h.borrow().clone()) {
        return Ok(v);
    }
    let mut v = be.scratch::<F16>(len)?;
    if !be.try_to_f16(x, len, &mut v)? {
        return Err(Error::LoweringUnavailable);
    }
    let v = std::rc::Rc::new(v);
    if SHARING_HALF.with(std::cell::Cell::get) {
        HALF_INPUT.with(|h| *h.borrow_mut() = Some(v.clone()));
    }
    Ok(v)
}

/// Run `f`, whose products all read the same activations (an MLP's gate and up).
fn sharing_half_input<R>(f: impl FnOnce() -> R) -> R {
    SHARING_HALF.with(|s| s.set(true));
    let r = f();
    SHARING_HALF.with(|s| s.set(false));
    HALF_INPUT.with(|h| *h.borrow_mut() = None);
    r
}

/// Run `f` with every weight it expands kept until it returns (a layer run over several passes
/// in turn: each weight expanded once, not once a pass). Inside, a projection of more than
/// [`held_tiled`] tokens takes the expanded weight, where outside past [`served_tiled`]: a
/// pass's bits depend on whether it ran inside, so a caller wanting a pass's bits to repeat runs
/// every such pass inside (the prefix-chunked prefill does, cold or warm).
pub fn holding_weights<R>(f: impl FnOnce() -> R) -> R {
    let before = HOLDING_WEIGHTS.with(|d| d.replace(true));
    let r = f();
    HOLDING_WEIGHTS.with(|d| d.set(before));
    if !before {
        HELD_WEIGHTS.with(|h| h.borrow_mut().clear());
    }
    r
}

fn weights_held() -> bool {
    HOLDING_WEIGHTS.with(std::cell::Cell::get)
}

pub fn batched<R>(f: impl FnOnce() -> R) -> R {
    let before = BATCHED.with(|d| d.replace(true));
    let r = decoding(f);
    BATCHED.with(|d| d.set(before));
    r
}

fn in_batched() -> bool {
    BATCHED.with(std::cell::Cell::get)
}

/// Run `f` as a cached chunk's forward: projections of up to 16 tokens take the many-token
/// decode GEMVs (fast mode), where they otherwise dequantise each weight whole for the bf16
/// product. Kept to the cache's chunks, so every other short forward keeps its numbers.
pub fn decoding<R>(f: impl FnOnce() -> R) -> R {
    let before = DECODING.with(|d| d.replace(true));
    let r = f();
    DECODING.with(|d| d.set(before));
    r
}

fn in_decoding() -> bool {
    DECODING.with(std::cell::Cell::get)
}

/// A decode step's (one token, fast mode) `q`, `k`, `v`, its value written at `v[at..]` (its
/// cache row) by the grouped GEMVs: `false`, having done nothing, where they do not run.
///
/// # Errors
/// Shape errors, launch errors.
pub fn lora_qkv_forward_v_at<T: Wave>(
    be: &Backend,
    p: &Qkv<T>,
    x: &Buffer<T>,
    q: &mut Buffer<T>,
    k: &mut Buffer<T>,
    (v, at): (&mut Buffer<T>, usize),
) -> Result<bool, Error> {
    if decode_grouped(be, 1, x, &mut [(&p.q, q, 0), (&p.k, k, 0), (&p.v, v, at)])? {
        return Ok(true);
    }
    // Vulkan: the value's product written into its cache row (a launch word, no view), then `q` and
    // `k` as they ran: the step's copy of its value into the cache gone. The value first, so a
    // refusal leaves nothing done.
    let on = true;
    if !on || be.lowering() != Lowering::SpirV || p.v.lora.is_some() || products::holding() {
        return Ok(false);
    }
    let (paths, one) = (served_paths(), (p.v.out_f, p.v.in_f));
    let kin = p.q.in_f;
    // `q` and `k` as one grouped launch where both are plain `Q4_K` of the same `x` (`None`: not).
    let qk = match (&p.q.w, &p.q.lora, &p.k.w, &p.k.lora) {
        (Weight::Kq4(wq), None, Weight::Kq4(wk), None) if paths & 2 != 0 && p.k.in_f == kin => Some((wq, wk)),
        _ => None,
    };
    // All three `Q4_K`: one launch, the value at its cache row.
    if let (Some((wq, wk)), Weight::Kq4(wv), true) = (qk, &p.v.w, p.v.in_f == kin) {
        let groups = &mut [
            Some((wq, &mut *q, p.q.out_f, 0)),
            Some((wk, &mut *k, p.k.out_f, 0)),
            Some((wv, &mut *v, p.v.out_f, at)),
        ];
        if be.try_gemv_kq4_group_at(kin, x, groups)? {
            return Ok(true);
        }
    }
    let wrote = match &p.v.w {
        Weight::Kq4(w) if paths & 1 != 0 => be.try_gemv_kq_at(false, one, &w.raw, x, (v, at))?,
        Weight::Kq6(w) if paths & 16 != 0 => be.try_gemv_kq_at(true, one, &w.raw, x, (v, at))?,
        _ => false,
    };
    if wrote {
        let grouped = match qk {
            Some((wq, wk)) => be.try_gemv_kq4_group_at(
                kin,
                x,
                &mut [Some((wq, &mut *q, p.q.out_f, 0)), Some((wk, &mut *k, p.k.out_f, 0))],
            )?,
            None => false,
        };
        if !grouped {
            p.q.forward(be, 1, x, q)?;
            p.k.forward(be, 1, x, k)?;
        }
    }
    Ok(wrote)
}

/// Fast mode, three 4-bit projections with rank-16 adapters: `q`, `k`, `v` in one 4-bit launch
/// (`gemm_tc_q4_group`, 96 blocks for 256 tokens) after their `x · Aᵀ`, where `k` and `v` alone
/// were too few blocks for the 4-bit product and were dequantised for the `bf16` one. `false`,
/// having done nothing, when it does not apply.
fn qkv_grouped<T: Wave>(
    be: &Backend,
    p: &Qkv<T>,
    m: usize,
    x: &Buffer<T>,
    out: [&mut Buffer<T>; 3],
) -> Result<bool, Error> {
    // `m <= 16` the grouped launch refuses (`try_gemm_tc_q4_group`): asked first, so a decode
    // step's three `x · Aᵀ` are not formed here and then again by each projection.
    if m <= 16
        || !(crate::ops::tensor_cores()
            && crate::ops::tc_q4())
    {
        return Ok(false);
    }
    let parts = [&p.q, &p.k, &p.v].map(|l| match (&l.w, &l.lora) {
        (Weight::Quant(w), Some(a)) if a.rank == 16 && l.in_f == p.q.in_f => Some((w, a, l.out_f)),
        _ => None,
    });
    let [Some(pq), Some(pk), Some(pv)] = parts else { return Ok(false) };
    let k = p.q.in_f;
    // An inference forward whose three `B` are zero reads zeros for each `x · Aᵀ`.
    let zero = if [pq, pk, pv].iter().all(|(_, a, _)| a.zero_b) && !products::holding() {
        be.view(be.zeros_kept::<T>(m * 16)?, 0, m * 16)?
    } else {
        None
    };
    let mut xa = [pq, pk, pv].map(|_| None::<Buffer<T>>);
    if zero.is_none() {
        for (slot, (_, a, _)) in xa.iter_mut().zip([pq, pk, pv]) {
            let mut b = be.scratch::<T>(m * a.rank)?;
            gemm_nt(be, m, a.rank, k, x, &a.a, &mut b)?;
            *slot = Some(b);
        }
    }
    let pick = |i: usize| -> Option<&Buffer<T>> { zero.as_deref().or(xa[i].as_ref()) };
    let (Some(xq), Some(xk), Some(xv)) = (pick(0), pick(1), pick(2)) else { return Ok(false) };
    let [oq, ok, ov] = out;
    let groups = [(pq, xq, oq), (pk, xk, ok), (pv, xv, ov)].map(|((w, a, n), ta, c)| crate::backend::Q4Group {
        w,
        n,
        ta,
        tb: &a.b,
        scale: a.s,
        c,
    });
    if !be.try_gemm_tc_q4_group((m, k), x, groups)? {
        return Ok(false);
    }
    // A training forward keeps each `x · Aᵀ` for its Linear's backward, as `Linear::forward` does.
    if products::holding()
        && let [Some(xq), Some(xk), Some(xv)] = xa
    {
        products::put(&pq.1.a, xq);
        products::put(&pk.1.a, xk);
        products::put(&pv.1.a, xv);
    }
    Ok(true)
}

/// How many served q / k / v forwards ran grouped ([`lora_qkv_forward`] on Vulkan): the tests'
/// witness.
#[doc(hidden)]
pub static SERVED_QKV_GROUPED_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A long served prefill's q / k / v on CUDA (no adapters, fast mode, past the codes-fed products'
/// ceiling, so each would expand its weight and tile it): the three weights expanded as each would
/// be, then one launch ([`Backend::try_gemm_tc_blk3`]) where three ran -- each output the bits of
/// its own product, k's and v's narrow grids filling q's last wave. `false`, having done nothing,
/// where it does not apply.
fn served_qkv_blk3<T: Wave>(
    be: &Backend,
    p: &Qkv<T>,
    m: usize,
    x: &Buffer<T>,
    out: [&mut Buffer<T>; 3],
) -> Result<bool, Error> {
    let layers = [&p.q, &p.k, &p.v];
    if !matches!(be.lowering(), Lowering::Nvptx | Lowering::Nvvm)
        || !crate::ops::tensor_cores()
        || products::holding()
        || m <= tiled_ceiling().max(served_many())
        || layers.iter().any(|l| l.lora.is_some() || l.in_f != p.q.in_f || !l.out_f.is_multiple_of(8))
    {
        return Ok(false);
    }
    let [oq, ok, ov] = out;
    let k = p.q.in_f;
    if half_on(be, m, 8) {
        let xh = half_input(be, m * k, x)?;
        let w = [p.q.held_half(be)?, p.k.held_half(be)?, p.v.held_half(be)?];
        let mut products =
            [(&*w[0], p.q.out_f, &mut *oq), (&*w[1], p.k.out_f, &mut *ok), (&*w[2], p.v.out_f, &mut *ov)];
        if be.try_gemm_half((m, k), &xh, &mut products)? {
            return Ok(true);
        }
    }
    p.q.with_weight(be, |wq| {
        p.k.with_weight(be, |wk| {
            p.v.with_weight(be, |wv| {
                if be.try_gemm_tc_blk3(
                    (m, k),
                    x,
                    [(wq, p.q.out_f, &mut *oq), (wk, p.k.out_f, &mut *ok), (wv, p.v.out_f, &mut *ov)],
                )? {
                    return Ok(true);
                }
                // Refused: each product as its own forward would form it from the same weights.
                gemm_nt(be, m, p.q.out_f, k, x, wq, oq)?;
                gemm_nt(be, m, p.k.out_f, k, x, wk, ok)?;
                gemm_nt(be, m, p.v.out_f, k, x, wv, ov)?;
                Ok(true)
            })
        })
    })
}

/// A served prefill's q / k / v (no adapters, fast mode, Vulkan's tensor-core path): those that are
/// `Q4_K` (two or three) in one launch ([`Backend::try_gemm_hq4_group`], the activations converted
/// once), the rest each its own [`Linear::forward`]. Every output is the bits its own product
/// writes. `false`, having done nothing, where fewer than two qualify.
fn served_qkv_grouped<T: Wave>(
    be: &Backend,
    p: &Qkv<T>,
    m: usize,
    x: &Buffer<T>,
    out: [&mut Buffer<T>; 3],
) -> Result<bool, Error> {
    if be.lowering() != Lowering::SpirV
        || !crate::ops::tensor_cores()
        || products::holding()
        || served_paths() & 32 == 0
        || m <= served_many_rows(be)
    {
        return Ok(false);
    }
    let layers = [&p.q, &p.k, &p.v];
    let four = layers.map(|l| match (&l.w, &l.lora) {
        (Weight::Kq4(w), None) if l.in_f == p.q.in_f => Some(&w.raw),
        _ => None,
    });
    if four.iter().flatten().count() < 2 {
        return Ok(false);
    }
    let [oq, ok, ov] = out;
    let mut outs = [Some(oq), Some(ok), Some(ov)];
    let mut groups = Vec::with_capacity(3);
    for (i, raw) in four.iter().enumerate() {
        // Only a grouped projection's output is taken: the rest stay for their own products.
        if let Some(raw) = raw
            && let Some(c) = outs[i].take()
        {
            groups.push((*raw, layers[i].out_f, c));
        }
    }
    if !be.try_gemm_hq4_group((m, p.q.in_f), x, &mut groups)? {
        return Ok(false);
    }
    drop(groups);
    for (layer, c) in layers.into_iter().zip(outs) {
        if let Some(c) = c {
            layer.forward(be, m, x, c)?;
        }
    }
    SERVED_QKV_GROUPED_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(true)
}

/// Whether a served prefill's gate and up, both `Q4_K`, run as ONE grouped launch
/// ([`Backend::try_gemm_hq4_group`]: each output its own product's bits) where they ran two. Their
/// workgroups are dealt to the SMs in waves and each launch's last wave is mostly idle; grouped,
/// gate's and up's tails share one (Qwen3-4B, 200 tokens: 152 + 152 workgroups on 24 SMs, 7 + 7
/// waves apart, 13 together). Off: on v10 +7 %; on the current kernel with split-k, the products
/// alone 13/20 rounds faster, -1.1 to -3.0 % (z 1.34): inside what the clock resolves. Prompts of
/// up to [`GATE_UP_GROUPED_ROWS`] tokens take it by default ([`SERVED_GATE_UP_GROUPED_SHORT`]).
#[doc(hidden)]
pub static SERVED_GATE_UP_GROUPED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The most tokens a prompt may have and take the grouped launch by default: the 64-row tile's.
/// Qwen3-4B at 64 tokens on that tile: 32.04-32.53 -> 31.39 ms, faster than both repeat arms in 4
/// of 4 rounds.
const GATE_UP_GROUPED_ROWS: usize = 64;

/// Whether prompts of up to [`GATE_UP_GROUPED_ROWS`] tokens run gate and up grouped.
#[doc(hidden)]
pub static SERVED_GATE_UP_GROUPED_SHORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How many served prefills ran gate and up as one grouped launch: the tests' witness.
#[doc(hidden)]
pub static SERVED_GATE_UP_GROUPED_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn gate_up_grouped(m: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static ENV: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {});
    SERVED_GATE_UP_GROUPED.load(Relaxed) || (m <= GATE_UP_GROUPED_ROWS && SERVED_GATE_UP_GROUPED_SHORT.load(Relaxed))
}

/// How many served prefills ran gate and up on one `f16` conversion: the tests' witness.
#[doc(hidden)]
pub static SERVED_GATE_UP_APART_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A served prefill's gate and up (both `Q4_K` / `Q6_K`, no adapters) on the activations
/// converted to `f16` once ([`Backend::try_gemm_hq_apart`]), each product its own launch (one
/// launch over both measured slower): each output the bits of its own [`Linear::forward`].
/// `false`, having done nothing, where that does not run (as [`served_qkv_grouped`]).
fn served_gate_up_apart<T: Wave>(
    be: &Backend,
    p: &Mlp<T>,
    m: usize,
    x: &Buffer<T>,
    e: &mut Buffer<T>,
    g: &mut Buffer<T>,
) -> Result<bool, Error> {
    fn codes<T: Wave>(l: &Linear<T>) -> Option<(&Buffer<i32>, bool)> {
        match (&l.w, &l.lora) {
            (Weight::Kq4(w), None) => Some((&w.raw, false)),
            (Weight::Kq6(w), None) => Some((&w.raw, true)),
            _ => None,
        }
    }
    if be.lowering() != Lowering::SpirV
        || !crate::ops::tensor_cores()
        || products::holding()
        || served_paths() & 32 == 0
        || m <= served_many_rows(be)
        || p.gate.in_f != p.up.in_f
    {
        return Ok(false);
    }
    let (Some((rg, sg)), Some((ru, su))) = (codes(&p.gate), codes(&p.up)) else { return Ok(false) };
    // Both `Q4_K`: one grouped launch where turned on ([`SERVED_GATE_UP_GROUPED`]).
    if !sg && !su && gate_up_grouped(m) {
        let mut groups = [(rg, p.gate.out_f, &mut *e), (ru, p.up.out_f, &mut *g)];
        if be.try_gemm_hq4_group((m, p.gate.in_f), x, &mut groups)? {
            SERVED_GATE_UP_GROUPED_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(true);
        }
    }
    let mut groups = [(rg, sg, p.gate.out_f, e), (ru, su, p.up.out_f, g)];
    if !be.try_gemm_hq_apart((m, p.gate.in_f), x, &mut groups)? {
        return Ok(false);
    }
    SERVED_GATE_UP_APART_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(true)
}

/// The gated MLP.
pub struct Mlp<T: Wave> {
    /// Gate projection (`e`).
    pub gate: Linear<T>,
    /// Up projection (`g`).
    pub up: Linear<T>,
    /// Down projection.
    pub down: Linear<T>,
    /// `SwiGLU` or `GeGLU`.
    pub kind: Gate,
}

/// What `LoRA_MLP` saves for backward.
pub struct MlpSaved<T: Wave> {
    /// Gate projection output.
    pub e: Buffer<T>,
    /// Up projection output.
    pub g: Buffer<T>,
}

/// What `lora_mlp_backward` needs from a forward, and nothing more: the gate and up
/// projections (`e`, `g`). The activation and the down projection are not run. For a checkpoint
/// recomputed before its backward, where the output `y` would be thrown away.
///
/// # Errors
/// Shape errors, launch errors.
pub fn lora_mlp_saved<T: Wave>(be: &Backend, p: &Mlp<T>, m: usize, x: &Buffer<T>) -> Result<MlpSaved<T>, Error> {
    let inter = p.gate.out_f;
    let (mut e, mut g) = (be.scratch::<T>(m * inter)?, be.scratch::<T>(m * inter)?);
    p.gate.forward(be, m, x, &mut e)?;
    p.up.forward(be, m, x, &mut g)?;
    Ok(MlpSaved { e, g })
}

/// `LoRA_MLP.forward`: `y = down(gate_fn(gate(x)) · up(x))`.
///
/// # Errors
/// Shape errors, launch errors.
pub fn lora_mlp_forward<T: Wave>(
    be: &Backend,
    p: &Mlp<T>,
    m: usize,
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<MlpSaved<T>, Error> {
    let inter = p.gate.out_f;
    // A decode step's (one token, inference) gate, up and SwiGLU in one launch after the adapters'
    // products: `e` and `g` are never stored, and nothing reads them after (no backward).
    if let Some(h) = decode_swiglu(be, p, m, x)? {
        p.down.forward(be, m, &h, y)?;
        return Ok(MlpSaved { e: be.scratch::<T>(0)?, g: be.scratch::<T>(0)? });
    }
    // Each is overwritten whole by its producer (the gate / up GEMM, the activation).
    let (mut e, mut g, mut h) = (be.scratch::<T>(m * inter)?, be.scratch::<T>(m * inter)?, be.scratch::<T>(m * inter)?);
    if !decode_grouped(be, m, x, &mut [(&p.gate, &mut e, 0), (&p.up, &mut g, 0)])?
        && !served_gate_up_apart(be, p, m, x, &mut e, &mut g)?
    {
        sharing_half_input(|| {
            p.gate.forward(be, m, x, &mut e)?;
            p.up.forward(be, m, x, &mut g)
        })?;
    }
    wave1::act_forward_on(be, p.kind, m, inter, &e, &g, &mut h)?;
    p.down.forward(be, m, &h, y)?;
    LORA_MLP_FORWARD.record(
        be.lowering(),
        m as u64,
        (m * p.down.out_f) as u64,
        p.gate.bytes(m) + p.up.bytes(m) + p.down.bytes(m),
    );
    Ok(MlpSaved { e, g })
}

/// A mixture-of-experts layer's routed experts (`SwiGLU` MLPs without adapters) over stacked
/// rows: segment `(p, at, n)` is expert `p` on rows `at..at + n` of `x` (`[rows, in]`), writing
/// the same rows of `y` (`[rows, out]`). Each expert's projections run as [`lora_mlp_forward`]
/// runs them, on device views of the stacked buffers, and ONE activation launch covers every
/// row (an expert at a time, one a chosen expert: the bits are the same, element-wise). The gate
/// and up products come back, stacked, for `moe_mlp_backward_stacked`. `None`, having done
/// nothing, where the backend has no views or an expert has an adapter or another gate.
///
/// # Errors
/// Shape errors, launch errors.
pub fn moe_mlp_forward_stacked<T: Wave>(
    be: &Backend,
    segs: &[(&Mlp<T>, usize, usize)],
    rows: usize,
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<Option<MlpSaved<T>>, Error> {
    let Some(&(first, _, _)) = segs.first() else { return Ok(None) };
    let (inter, hin, hout, kind) = (first.gate.out_f, first.gate.in_f, first.down.out_f, first.kind);
    if !be.has_views()
        || segs.iter().any(|&(p, _, _)| {
            p.kind != kind
                || p.gate.out_f != inter
                || p.gate.in_f != hin
                || p.down.out_f != hout
                || p.gate.lora.is_some()
                || p.up.lora.is_some()
                || p.down.lora.is_some()
        })
    {
        return Ok(None);
    }
    let (mut e, mut g, mut h) =
        (be.scratch::<T>(rows * inter)?, be.scratch::<T>(rows * inter)?, be.scratch::<T>(rows * inter)?);
    // Fast mode: each projection for every expert in one 4-bit launch (the same bits); else
    // expert by expert, each weight dequantised whole.
    let grouped = |pick: fn(&Mlp<T>) -> &Linear<T>| q4_jobs(segs, pick);
    let gate_jobs = grouped(|p| &p.gate);
    let up_jobs = grouped(|p| &p.up);
    let fused = match (&gate_jobs, &up_jobs) {
        (Some(gj), Some(uj)) => {
            be.try_gemm_tc_q4_moe((inter, hin), x, gj, &mut e)? && be.try_gemm_tc_q4_moe((inter, hin), x, uj, &mut g)?
        }
        _ => false,
    };
    if !fused {
        for &(p, at, n) in segs {
            let xv = be.part(x, at * hin, n * hin)?;
            let mut ev = be.view_mut(&mut e, at * inter, n * inter)?.ok_or(Error::LoweringUnavailable)?;
            p.gate.forward(be, n, &xv, &mut ev)?;
            let mut gv = be.view_mut(&mut g, at * inter, n * inter)?.ok_or(Error::LoweringUnavailable)?;
            p.up.forward(be, n, &xv, &mut gv)?;
        }
    }
    wave1::act_forward_on(be, kind, rows, inter, &e, &g, &mut h)?;
    let down_fused = match grouped(|p| &p.down) {
        Some(dj) => be.try_gemm_tc_q4_moe((hout, inter), &h, &dj, y)?,
        None => false,
    };
    if !down_fused {
        for &(p, at, n) in segs {
            let hv = be.part(&h, at * inter, n * inter)?;
            let mut yv = be.view_mut(y, at * hout, n * hout)?.ok_or(Error::LoweringUnavailable)?;
            p.down.forward(be, n, &hv, &mut yv)?;
        }
    }
    Ok(Some(MlpSaved { e, g }))
}

/// Fast mode's job table for one projection of every expert of `segs` (`(rows' start, rows,
/// 4-bit weight)`), or `None` (another mode, or a weight not 4-bit).
fn q4_jobs<'a, T: Wave>(
    segs: &[(&'a Mlp<T>, usize, usize)],
    pick: fn(&Mlp<T>) -> &Linear<T>,
) -> Option<Vec<(usize, usize, &'a Quant4Buffers)>> {
    if !(crate::ops::tensor_cores() && crate::ops::tc_q4()) {
        return None;
    }
    segs.iter()
        .map(|&(p, at, n)| match &pick(p).w {
            Weight::Quant(q) => Some((at, n, q)),
            Weight::Dense(_) | Weight::Ternary(_) | Weight::Kq4(_) | Weight::Kq6(_) | Weight::KqMore(_) => None,
        })
        .collect()
}

/// What [`bitnet_mlp_forward`] saves for its backward: the gate and up products, their gated
/// product `h`, its sub-norm `hn` (the down projection's input) and that norm's `rstd`.
pub struct BitMlpSaved<T: Wave> {
    /// Gate and up projection outputs.
    pub mlp: MlpSaved<T>,
    /// `relu2(e) · g`.
    pub h: Buffer<T>,
    /// `ffn_sub_norm(h)`.
    pub hn: Buffer<T>,
    /// The sub-norm's `rstd` a row.
    pub rstd: Buffer<f32>,
}

/// A decode step's ternary projections of one input in one launch
/// ([`Backend::try_gemv_t2_group`]): the bits of each one's [`Linear::forward_quantized`] (fast
/// mode, one token, not holding the adapters' products), where that took a launch each.
/// `Ok(false)`, having done nothing, where the group cannot take them together.
fn t2_group<T: Wave>(
    be: &Backend,
    m: usize,
    (x, xq): (&Buffer<T>, &Buffer<T>),
    projs: &mut [(&Linear<T>, &mut Buffer<T>)],
) -> Result<bool, Error> {
    if m != 1 || !crate::ops::tensor_cores() || products::holding() {
        return Ok(false);
    }
    let k = projs.first().map_or(0, |(l, _)| l.in_f);
    let mut groups = Vec::with_capacity(projs.len());
    for (lin, y) in projs.iter_mut() {
        let Weight::Ternary(w) = &lin.w else { return Ok(false) };
        let lora = match &lin.lora {
            Some(l) if !l.zero_b => Some((&l.a, &l.b, l.s)),
            _ => None,
        };
        groups.push(crate::backend::T2Gemv { w, lora, y: &mut **y });
    }
    be.try_gemv_t2_group(k, (x, xq), &mut groups)
}

/// The input to every projection of a `BitNet` b1.58 layer, quantised a token at a time once for
/// all the projections that read it (`q`, `k`, `v`; `gate`, `up`): each `AutoBitLinear` of the
/// reference quantises the same tensor to the same bits.
///
/// # Errors
/// Shape errors, launch errors.
pub fn act_quant<T: Wave>(be: &Backend, m: usize, cols: usize, x: &Buffer<T>) -> Result<Buffer<T>, Error> {
    // Written whole by the quantiser.
    let mut xq = be.scratch::<T>(m * cols)?;
    wave1::act_quant_on(be, m, cols, x, &mut xq)?;
    Ok(xq)
}

/// `BitNet` b1.58's attention projections (`BitNetAttention`): `q`, `k`, `v` of the quantised
/// input with the adapters on the raw one ([`Linear::forward_quantized`]). `xq`, where the norm
/// that made `x` quantised it in its own launch ([`wave1::rms_quant_forward_on`]), else
/// quantised here.
///
/// # Errors
/// Shape errors, launch errors.
pub fn bitnet_qkv_forward<T: Wave>(
    be: &Backend,
    p: &Qkv<T>,
    m: usize,
    (x, xq): (&Buffer<T>, Option<&Buffer<T>>),
    [q, k, v]: [&mut Buffer<T>; 3],
) -> Result<(), Error> {
    let own;
    let xq = if let Some(xq) = xq {
        xq
    } else {
        own = act_quant(be, m, p.q.in_f, x)?;
        &own
    };
    if !t2_group(be, m, (x, xq), &mut [(&p.q, &mut *q), (&p.k, &mut *k), (&p.v, &mut *v)])? {
        p.q.forward_quantized(be, m, x, xq, q)?;
        p.k.forward_quantized(be, m, x, xq, k)?;
        p.v.forward_quantized(be, m, x, xq, v)?;
    }
    LORA_QKV_FORWARD.record(
        be.lowering(),
        m as u64,
        (m * (p.q.out_f + p.k.out_f + p.v.out_f)) as u64,
        p.q.bytes(m) + p.k.bytes(m) + p.v.bytes(m),
    );
    Ok(())
}

/// `BitNet` b1.58's MLP (`BitNetMLP`): `y = down(ffn_sub_norm(relu2(gate(x)) · up(x)))`, every
/// projection on its quantised input, `sub` the sub-norm's weight; `xq` as in
/// [`bitnet_qkv_forward`]. With `y` `None`, only what the backward reads (a checkpoint's
/// recompute): the down projection is not run. With `y`'s norm (the residual add and the next
/// norm after `down`), that norm in `down`'s launch where it can be
/// ([`Linear::forward_quantized_norm`]): the second value says whether it was formed.
///
/// # Errors
/// Shape errors, launch errors.
pub fn bitnet_mlp_forward<T: Wave>(
    be: &Backend,
    p: &Mlp<T>,
    (sub, eps): (&Buffer<T>, f32),
    m: usize,
    (x, xq): (&Buffer<T>, Option<Buffer<T>>),
    y: Option<(&mut Buffer<T>, Option<NormAfter<'_, T>>)>,
) -> Result<(BitMlpSaved<T>, bool), Error> {
    let inter = p.gate.out_f;
    // Each is overwritten whole by its producer.
    let (mut e, mut g, mut h) = (be.scratch::<T>(m * inter)?, be.scratch::<T>(m * inter)?, be.scratch::<T>(m * inter)?);
    let xq = match xq {
        Some(xq) => xq,
        None => act_quant(be, m, p.gate.in_f, x)?,
    };
    if !t2_group(be, m, (x, &xq), &mut [(&p.gate, &mut e), (&p.up, &mut g)])? {
        p.gate.forward_quantized(be, m, x, &xq, &mut e)?;
        p.up.forward_quantized(be, m, x, &xq, &mut g)?;
    }
    drop(xq);
    let (mut hn, mut rstd) = (be.scratch::<T>(m * inter)?, be.scratch::<f32>(m)?);
    let mut normed = false;
    if let Some((y, after)) = y {
        // The gate, the sub-norm and the down projection's quantiser in one launch (fast mode).
        let mut hq = be.scratch::<T>(m * inter)?;
        if p.kind == Gate::Relu2 {
            wave1::relu2_rms_quant_on(be, (m, inter), (&e, &g), (sub, eps), &mut h, &mut hn, &mut rstd, Some(&mut hq))?;
        } else {
            wave1::act_forward_on(be, p.kind, m, inter, &e, &g, &mut h)?;
            wave1::rms_forward_on(be, Variant::Llama, m, inter, &h, sub, eps, &mut hn, &mut rstd)?;
            wave1::act_quant_on(be, m, inter, &hn, &mut hq)?;
        }
        if let Some(after) = after {
            normed = p.down.forward_quantized_norm(be, m, &hn, &hq, y, after)?;
        }
        if !normed {
            p.down.forward_quantized(be, m, &hn, &hq, y)?;
        }
        LORA_MLP_FORWARD.record(
            be.lowering(),
            m as u64,
            (m * p.down.out_f) as u64,
            p.gate.bytes(m) + p.up.bytes(m) + p.down.bytes(m),
        );
    } else if p.kind == Gate::Relu2 {
        wave1::relu2_rms_quant_on(be, (m, inter), (&e, &g), (sub, eps), &mut h, &mut hn, &mut rstd, None)?;
    } else {
        wave1::act_forward_on(be, p.kind, m, inter, &e, &g, &mut h)?;
        wave1::rms_forward_on(be, Variant::Llama, m, inter, &h, sub, eps, &mut hn, &mut rstd)?;
    }
    Ok((BitMlpSaved { mlp: MlpSaved { e, g }, h, hn, rstd }, normed))
}
