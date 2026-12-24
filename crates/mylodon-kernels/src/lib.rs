//! Mylodon's GPU runtime: buffers on the card, and the launches of the kernels compiled into the binary
//! (`kernels/*.ptx`), through the CUDA driver loaded at run time (feature `cuda`). Without the feature, or
//! on [`Lowering::Cpu`], buffers can be held but no kernel runs: every launch is refused.
//!
//! Every launch is counted by the [`census`].

pub mod backend;
pub mod census;
pub mod kq4;
pub mod kq6;
pub mod kqmore;
pub mod lora;
pub mod mapped;
pub mod ops;
pub mod profile;
pub mod quant4;
pub mod rms_norm;
pub mod slow;
pub mod ternary;
pub mod wave1;

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub mod cuda;

#[cfg(feature = "vulkan")]
#[allow(unsafe_code)]
pub mod vulkan;

pub use mylodon_core::{Bf16, Element, Error};

/// A way of running a kernel body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lowering {
    /// The host CPU, one lane, `mylodon-core` compiled for the host.
    Cpu,
    /// PTX from rustc's `nvptx64-nvidia-cuda` target, launched by the CUDA driver.
    Nvptx,
    /// PTX from Rust-CUDA's `rustc_codegen_nvvm`, launched by the CUDA driver.
    Nvvm,
    /// SPIR-V from rust-gpu's `rustc_codegen_spirv`, dispatched by `wgpu` on Vulkan.
    SpirV,
}

impl Lowering {
    /// Every lowering, in census order.
    pub const ALL: [Lowering; 4] = [Lowering::Cpu, Lowering::Nvptx, Lowering::Nvvm, Lowering::SpirV];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Lowering::Cpu => "cpu",
            Lowering::Nvptx => "nvptx",
            Lowering::Nvvm => "nvvm",
            Lowering::SpirV => "spirv",
        }
    }

    /// Parse a [`Lowering::name`].
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.name() == s)
    }

    /// Whether this build can run the lowering at all (a compile-time fact; whether a device
    /// is present is a run-time one the lowering reports as [`Error::Device`]).
    #[must_use]
    pub const fn compiled_in(self) -> bool {
        match self {
            Lowering::Cpu => true,
            Lowering::Nvptx => cfg!(feature = "cuda"),
            Lowering::Nvvm => false,
            Lowering::SpirV => cfg!(feature = "vulkan"),
        }
    }

    /// Index into the census counters.
    pub(crate) const fn index(self) -> usize {
        match self {
            Lowering::Cpu => 0,
            Lowering::Nvptx => 1,
            Lowering::Nvvm => 2,
            Lowering::SpirV => 3,
        }
    }
}
