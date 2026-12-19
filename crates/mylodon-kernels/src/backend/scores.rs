//! A head's scores on CUDA left as the `f32` sums the products form, not rounded to `bf16` (whose
//! steps at scores of 16 to 32 are 0.125: the top two then often tie). One token or a batch, each
//! row's bits the same either way; greedy and sampled picks read the same scores.

use super::{Backend, Buffer, Element, Error, Store, Word, cuda_addr, go, timed, u};
use crate::profile::{GEMV_Q4_TC, GEMV_TC};

impl Backend {
    /// The first largest of `x` into `kept` on the device (`argmax_f32_wide`). `Ok(false)`, having
    /// done nothing, unless CUDA with the entries.
    pub(super) fn cuda_argmax_f32(&self, x: &Buffer<f32>, kept: &mut Option<Buffer<i32>>) -> Result<bool, Error> {
        let Backend::Cuda(dev) = self else { return Ok(false) };
        let Some(f) = dev.tc_scores() else { return Ok(false) };
        if x.is_empty() || x.len() > i32::MAX as usize {
            return Ok(false);
        }
        if kept.as_ref().is_none_or(|k| k.len() != 1) {
            *kept = Some(self.scratch::<i32>(1)?);
        }
        let out = kept.as_mut().ok_or(Error::Format)?;
        let blocks = Self::ARGMAX_BLOCKS;
        let mut work = self.zeros::<i32>(1 + 2 * blocks as usize)?;
        let (Store::Cuda(so), Store::Cuda(sw)) = (&mut out.store, &mut work.store) else {
            return Err(Error::LoweringUnavailable);
        };
        let (xa, n) = (cuda_addr(dev, x)?, u(x.len())?);
        // Read sixteen bytes at a time: a row of a batch may start off that.
        if !xa.is_multiple_of(16) {
            return Ok(false);
        }
        let mut l = crate::cuda::Launch::new(dev.stream(), f.argmax);
        l.arg(&xa).arg(&n).arg(so).arg(sw);
        go(l, blocks, 256)?;
        Ok(true)
    }

    /// `y = x · Wᵀ` (`[m, n]`) for the dense `bf16` head `w` (`[n, k]`), `f32`: up to sixteen tokens
    /// a launch. `Ok(false)`, having done nothing, unless CUDA with the entries, fast mode, `bf16`
    /// and `k % 8 == 0`.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if a buffer is too short, [`Error::Device`] if the launch is refused.
    pub(super) fn cuda_scores_dense<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        w: &Buffer<T>,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        let Backend::Cuda(dev) = self else { return Ok(false) };
        let Some(f) = dev.tc_scores().filter(|_| crate::ops::tensor_cores()) else { return Ok(false) };
        if <T as Element>::NAME != "bf16" || m == 0 || n == 0 || k == 0 || !k.is_multiple_of(8) {
            return Ok(false);
        }
        if w.len() < n * k || x.len() < m * k || y.len() < m * n {
            return Err(Error::ShapeMismatch);
        }
        let (wa, xa, ya) = (cuda_addr(dev, w)?, cuda_addr(dev, x)?, cuda_addr(dev, y)?);
        let (nn, kk) = (u(n)?, u(k)?);
        let mut t = 0usize;
        while t < m {
            let take = (m - t).min(16);
            let mm = u(take)?;
            // Token `t`'s rows: `x` two bytes an element, `y` four.
            let (xt, yt) = (xa + (t * k * 2) as u64, ya + (t * n * 4) as u64);
            timed(dev, GEMV_TC, &mut || {
                let one = take == 1;
                let mut l = crate::cuda::Launch::new(dev.stream(), if one { f.dense } else { f.dense_rows });
                l.arg(&wa).arg(&xt).arg(&yt).arg(&nn).arg(&kk);
                if !one {
                    l.arg(&mm);
                }
                go(l, nn.div_ceil(if one { 4 } else { 8 }), 128)
            })?;
            t += take;
        }
        Ok(true)
    }

    /// [`Self::cuda_scores_dense`]'s scores, bit for bit, from the `Q6_K` blocks `raw` the dense head
    /// was expanded from (`head_kq6_mr2_f32`: each weight rounded as that expansion rounds it), where
    /// [`Self::cuda_scores_q6`] multiplies the unrounded weights. `k % 256 == 0`.
    ///
    /// # Errors
    /// As [`Self::cuda_scores_dense`].
    pub(super) fn cuda_scores_table<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        raw: &Buffer<i32>,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        let Backend::Cuda(dev) = self else { return Ok(false) };
        let Some([_, _, func, _]) = dev.tc_table_kq6().filter(|_| crate::ops::tensor_cores()) else {
            return Ok(false);
        };
        if <T as Element>::NAME != "bf16" || m == 0 || n == 0 || k == 0 || !k.is_multiple_of(256) {
            return Ok(false);
        }
        if raw.len() != n * k / 256 * 56 || x.len() < m * k || y.len() < m * n {
            return Err(Error::ShapeMismatch);
        }
        let (wa, xa, ya) = (cuda_addr(dev, raw)?, cuda_addr(dev, x)?, cuda_addr(dev, y)?);
        let (nn, kk) = (u(n)?, u(k)?);
        for t in (0..m).step_by(16) {
            let mm = u((m - t).min(16))?;
            // Token `t`'s rows: `x` two bytes an element, `y` four.
            let (xt, yt) = (xa + (t * k * 2) as u64, ya + (t * n * 4) as u64);
            timed(dev, GEMV_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(&wa).arg(&xt).arg(&yt).arg(&nn).arg(&kk).arg(&mm);
                go(l, nn.div_ceil(8), 128)
            })?;
        }
        Ok(true)
    }

    /// [`Self::cuda_scores_dense`] for a `Q6_K` head's codes `raw`, any `m`: sixteen, eight and
    /// four tokens a launch, the rest one by one. `k % 128 == 0`.
    ///
    /// # Errors
    /// As [`Self::cuda_scores_dense`].
    pub(super) fn cuda_scores_q6<T: Word + Element>(
        &self,
        (m, n, k): (usize, usize, usize),
        raw: &Buffer<i32>,
        x: &Buffer<T>,
        y: &mut Buffer<f32>,
    ) -> Result<bool, Error> {
        let Backend::Cuda(dev) = self else { return Ok(false) };
        let Some(f) = dev.tc_scores().filter(|_| crate::ops::tensor_cores()) else { return Ok(false) };
        if <T as Element>::NAME != "bf16" || m == 0 || n == 0 || k == 0 || !k.is_multiple_of(128) {
            return Ok(false);
        }
        if x.len() < m * k || y.len() < m * n {
            return Err(Error::ShapeMismatch);
        }
        let (wa, xa, ya) = (cuda_addr(dev, raw)?, cuda_addr(dev, x)?, cuda_addr(dev, y)?);
        let (nn, kk) = (u(n)?, u(k)?);
        let mut t = 0usize;
        while t < m {
            // The entry, its rows a block, its tokens.
            let (func, per, take) = match m - t {
                16.. => (f.q6_many[2], 8, 16),
                8..=15 => (f.q6_many[1], 16, 8),
                4..=7 => (f.q6_many[0], 16, 4),
                _ => (f.q6, 4, 1),
            };
            // Token `t`'s rows: `x` two bytes an element, `y` four.
            let (xt, yt) = (xa + (t * k * 2) as u64, ya + (t * n * 4) as u64);
            timed(dev, GEMV_Q4_TC, &mut || {
                let mut l = crate::cuda::Launch::new(dev.stream(), func);
                l.arg(&wa).arg(&xt).arg(&yt).arg(&nn).arg(&kk);
                go(l, nn.div_ceil(per), 128)
            })?;
            t += take;
        }
        Ok(true)
    }
}
