//! `Q5_K` and `Q8_0` weights on Vulkan ([`crate::kqmore`]): expanded on the card, and one token's product read in
//! place. Before these, each product unpacked the whole weight on the CPU and sent it to the card again.
//!
//! Each kernel is built at its first use: most models have neither format.

use mylodon_core::Error;

use super::{Device, cut, dev, gpu_time};
use crate::backend::KqMore;

/// The kernels' `Q5_K` / `Q8_0` switch.
fn bits(kind: KqMore) -> u32 {
    match kind {
        KqMore::Q5 => 5,
        KqMore::Q8 => 8,
    }
}

fn word(v: usize) -> Result<u32, Error> {
    u32::try_from(v).map_err(|_| Error::Geometry)
}

impl Device {
    fn more(&self, label: &'static str, source: &'static str, storages: &[bool]) -> Result<super::WidePipeline, Error> {
        let mut map = self.lane_gemvs.lock().map_err(|_| dev(&"the kernels' lock is poisoned"))?;
        let built =
            map.entry(label).or_insert_with(|| Self::wgsl_pipelines(&self.handle, label, source, storages, ["main"]));
        Ok(built.clone())
    }

    /// `numel` weights of `kind` (`codes` as [`crate::kqmore::upload`] lays them) expanded into the `bf16` buffer
    /// `out`: the host oracle's values, rounded. `Ok(false)`, having recorded nothing, where the kernel did not
    /// build or `numel` is not whole runs of 256.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn dq_more(&self, kind: KqMore, numel: usize, codes: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<bool, Error> {
        if numel == 0 || !numel.is_multiple_of(256) || u32::try_from(numel).is_err() {
            return Ok(false);
        }
        let source = concat!(include_str!("../wgsl/dq_kqmore.wgsl"), "\n", include_str!("../wgsl/kquant.wgsl"));
        let Some((layout, pipelines)) = self.more("dq_kqmore", source, &[true, false])? else { return Ok(false) };
        let blocks = word(numel / 256)?;
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&blocks.to_le_bytes());
        params[4..8].copy_from_slice(&bits(kind).to_le_bytes());
        let bind_group = self.bind_group("dq_kqmore", &layout, &[codes, out], cut(8));
        // A workgroup for 256 weights, up to the most a launch has; past it each takes several.
        let grid = blocks.min(self.handle.limits().max_compute_workgroups_per_dimension);
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::DQ_KQMORE)?;
        Ok(true)
    }

    /// `y = x · Wᵀ` for `m` tokens (`x` `[m, k]`, `y` `[m, n]`, `bf16`), `W` `[n, k]` of `kind`, a launch a token, so
    /// each row's bits are that token's alone. `Ok(false)`, having recorded nothing, where the kernel did not build,
    /// subgroups are not of 32, `n` is odd, or a row is not whole blocks.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemv_more(
        &self,
        kind: KqMore,
        (m, n, k): (usize, usize, usize),
        codes: &wgpu::Buffer,
        (x, y): (&wgpu::Buffer, &wgpu::Buffer),
    ) -> Result<bool, Error> {
        // (`gemv_kq` is built only for subgroups of exactly 32.)
        if self.gemv_kq.is_none() || m == 0 || n == 0 || k == 0 || !n.is_multiple_of(2) {
            return Ok(false);
        }
        let grid = word(n.div_ceil(8))?;
        if !k.is_multiple_of(kind.values()) || grid > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let source = concat!(include_str!("../wgsl/gemv_kqmore.wgsl"), "\n", include_str!("../wgsl/kquant.wgsl"));
        let Some((layout, pipelines)) = self.more("gemv_kqmore", source, &[true, true, false])? else {
            return Ok(false);
        };
        let bind_group = self.bind_group("gemv_kqmore", &layout, &[x, codes, y], cut(8));
        for t in 0..m {
            let mut params = [0u8; 32];
            for (at, v) in [word(n)?, word(k)?, word(t * n / 2)?, word(t * k)?, bits(kind)].into_iter().enumerate() {
                params[4 * at..4 * at + 4].copy_from_slice(&v.to_le_bytes());
            }
            self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::GEMV_KQMORE)?;
        }
        Ok(true)
    }
}

