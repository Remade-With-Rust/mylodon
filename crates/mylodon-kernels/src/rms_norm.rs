//! `RMSNorm` forward, dispatched to a [`Lowering`].
//!
//! The CPU path validates, then runs `forward_row::<CpuIsa, T>` once per row. The GPU paths
//! live in [`crate::cuda`] (PTX and NVVM modules through the CUDA driver) and
//! [`crate::vulkan`] (SPIR-V through `wgpu`); this host-slice entry copies to the device and
//! back — the zero-copy entries take device buffers directly and are what a tensor library
//! calls.

use mylodon_core::kernel::rms_norm::Variant;
use mylodon_core::{Bf16, Element, Error};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for mylodon_core::Bf16 {}
}

/// An [`Element`] the runtime has an entry point for on every compiled-in lowering.
///
/// Sealed: exactly `f32` and [`Bf16`] — the two dtypes the PTX / NVVM / SPIR-V modules export.
pub trait Dtype: Element + sealed::Sealed {
    /// Run the PTX lowering on host slices (copies in and out).
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    fn nvptx_host(
        dev: &crate::cuda::Device,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[Self],
        w: &[Self],
        eps: f32,
        y: &mut [Self],
        rstd: &mut [f32],
    ) -> Result<(), Error>;

}

impl Dtype for f32 {
    #[cfg(feature = "cuda")]
    fn nvptx_host(
        dev: &crate::cuda::Device,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[f32],
        w: &[f32],
        eps: f32,
        y: &mut [f32],
        rstd: &mut [f32],
    ) -> Result<(), Error> {
        dev.rms_norm_forward_f32_host(variant, rows, cols, x, w, eps, y, rstd)
    }

}

impl Dtype for Bf16 {
    #[cfg(feature = "cuda")]
    fn nvptx_host(
        dev: &crate::cuda::Device,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[Bf16],
        w: &[Bf16],
        eps: f32,
        y: &mut [Bf16],
        rstd: &mut [f32],
    ) -> Result<(), Error> {
        dev.rms_norm_forward_bf16_host(variant, rows, cols, x, w, eps, y, rstd)
    }

}

/// Bytes a forward moves: `x` read, `y` written, `w` read, `rstd` written.
#[must_use]
pub fn traffic<T: Element>(rows: usize, cols: usize) -> u64 {
    ((2 * rows * cols + cols) * T::BYTES + rows * 4) as u64
}

