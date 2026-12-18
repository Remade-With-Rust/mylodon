//! The `Isa` shim — the only surface a kernel body may touch.
//!
//! A kernel in `mylodon` is written **once**, as a plain Rust function generic over
//! `Isa`, and lowered as many times as there are backends: the CPU (`CpuIsa`, in
//! `mylodon-kernels`), PTX through rustc's `nvptx64-nvidia-cuda` target (`NvptxIsa`, in
//! `mylodon-kernels/ptx`), NVVM through Rust-CUDA (`mylodon-kernels/nvvm`), and SPIR-V
//! through rust-gpu (`mylodon-kernels/spirv`). The body never sees a thread index, a
//! shuffle instruction or a `#[cfg]`; it sees *lanes*, a *reduction* and *math*.
//!
//! The model is a **row per lane group**: a kernel processes one row of a `[rows, cols]` tensor
//! with `lanes()` cooperating lanes (1 on the CPU, a 32-lane warp / subgroup on a GPU), each lane
//! striding the columns from its own `lane()` index. Cross-lane reductions go through
//! `Isa::reduce_sum`.
//!
//! The shim is a value, not a type: a lowering whose lane index arrives as an entry-point argument
//! (SPIR-V's `SubgroupLocalInvocationId`) stores it in its `Isa` struct, one whose lanes can read a
//! special register (`%laneid`) keeps a zero-sized struct. Adding a primitive here is a deliberate
//! act: it must be implementable on every lowering, or carry a documented software fallback.

/// The lane-group width whose summation order [`Isa::add`] fixes: the warp / subgroup.
pub const WARP: usize = 32;

