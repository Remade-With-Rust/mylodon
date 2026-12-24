//! `RMSNorm` forward, dispatched to a [`Lowering`].
//!
//! The CPU path validates, then runs `forward_row::<CpuIsa, T>` once per row. The GPU paths
//! live in [`crate::cuda`] (PTX and NVVM modules through the CUDA driver) and
//! [`crate::vulkan`] (SPIR-V through `wgpu`); this host-slice entry copies to the device and
//! back — the zero-copy entries take device buffers directly and are what a tensor library
//! calls.

use mylodon_core::kernel::rms_norm::Variant;
use mylodon_core::{Bf16, Element, Error};

#[cfg(feature = "vulkan")]
use crate::Lowering;
#[cfg(feature = "vulkan")]
use crate::census::RMS_NORM_FORWARD;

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

    /// Run the SPIR-V lowering on host slices (copies in and out).
    #[cfg(feature = "vulkan")]
    #[doc(hidden)]
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    fn spirv_host(
        dev: &'static crate::vulkan::Device,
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

    #[cfg(feature = "vulkan")]
    fn spirv_host(
        dev: &'static crate::vulkan::Device,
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

    /// The M1 SPIR-V entry is `f32` only; `bf16` runs the same body through the `row_bf16`
    /// entry's `RMS_FWD` opcode.
    #[cfg(feature = "vulkan")]
    fn spirv_host(
        dev: &'static crate::vulkan::Device,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[Bf16],
        w: &[Bf16],
        eps: f32,
        y: &mut [Bf16],
        rstd: &mut [f32],
    ) -> Result<(), Error> {
        use crate::backend::{Backend, RowArgs, RowOp};
        use mylodon_core::kernel::row::RMS_FWD;
        let be = Backend::Vulkan(dev);
        let (bx, bw) = (be.upload(x)?, be.upload(w)?);
        let (mut by, mut br) = (be.zeros::<Bf16>(y.len())?, be.zeros::<f32>(rstd.len())?);
        let op = RowOp { p0: variant as u32, p2: eps, ..RowOp::new(RMS_FWD, rows, cols) };
        be.launch(
            rows,
            op,
            RowArgs { a: Some(&bx), b: Some(&bw), d: Some(&mut by), fc: Some(&mut br), ..RowArgs::default() },
        )?;
        y.copy_from_slice(&be.download(&by)?);
        rstd.copy_from_slice(&be.download(&br)?);
        RMS_NORM_FORWARD.record(Lowering::SpirV, rows as u64, (rows * cols) as u64, traffic::<Bf16>(rows, cols));
        Ok(())
    }
}

/// Bytes a forward moves: `x` read, `y` written, `w` read, `rstd` written.
#[must_use]
pub fn traffic<T: Element>(rows: usize, cols: usize) -> u64 {
    ((2 * rows * cols + cols) * T::BYTES + rows * 4) as u64
}

