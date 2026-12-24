//! The PTX lowerings, launched through the CUDA **driver** API.
//!
//! Both are compiled into this crate as strings, loaded with `cuModuleLoadData`, and their entries
//! launched with `cuLaunchKernel` on [`CudaSlice`]s — device memory the caller already owns, so the
//! `rms_norm_forward_*` entries are **zero-copy**: no staging, no host round trip. The `*_host`
//! variants are the priced convenience path for host slices (two uploads, two downloads) that the
//! tests and the CLI use.
//!
//! Run-time loading: only `libcuda` / `nvcuda.dll` is loaded, lazily, by `cudarc`'s
//! `dynamic-loading`. cudarc's `nvrtc` cargo feature is enabled only because its `load_module` API
//! lives behind it; `libnvrtc` is resolved on first *call* into NVRTC (`nvrtc::sys::culib()`), and
//! nothing in this crate calls NVRTC — verified by reading cudarc 0.19.9's `src/nvrtc/sys/mod.rs`.
//! No nvcc, no cuBLAS, no toolkit.

#![allow(clippy::many_single_char_names)]
#![allow(clippy::similar_names)]

use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{
    CudaContext, CudaSlice, CudaStream, DeviceRepr, DriverError, LaunchConfig, PinnedHostSlice, ValidAsZeroBits,
};
use mylodon_core::kernel::rms_norm::{Variant, validate_forward};
use mylodon_core::{Bf16, Error};

use crate::Lowering;
use crate::census::RMS_NORM_FORWARD;
use crate::rms_norm::traffic;

/// A module loaded by the driver's own calls (`cuModuleLoadData`), so its entries are raw handles:
/// a [`Launch`] passes their arguments from fixed arrays, where cudarc's launch builder grew a
/// vector of argument pointers every launch (two or three allocations a launch, ~90 % of a decode
/// token's host allocations). Unloaded when the last [`Kernel`] of it goes.
pub(crate) struct RawModule {
    cu: cudarc::driver::sys::CUmodule,
    ctx: Arc<CudaContext>,
}

// SAFETY: a `CUmodule` is a driver handle usable from any thread with its context bound (every
// use binds it first), as cudarc's own `CudaModule` is `Send` and `Sync`.
#[allow(unsafe_code)]
unsafe impl Send for RawModule {}
// SAFETY: as `Send`: the handle is only read.
#[allow(unsafe_code)]
unsafe impl Sync for RawModule {}

impl RawModule {
    /// Load `ptx` into `ctx` (JIT-compiled by the driver, as `CudaContext::load_module` does).
    #[allow(unsafe_code)]
    fn load(ctx: &Arc<CudaContext>, ptx: &str) -> Result<Arc<Self>, DriverError> {
        ctx.bind_to_thread()?;
        let src = std::ffi::CString::new(ptx).map_err(|_| invalid())?;
        // SAFETY: `src` is a NUL-terminated PTX image that outlives the call, the context is bound.
        let cu = unsafe { cudarc::driver::result::module::load_data(src.as_ptr().cast()) }?;
        Ok(Arc::new(Self { cu, ctx: Arc::clone(ctx) }))
    }

    /// The entry `name`.
    #[allow(unsafe_code)]
    fn function(self: &Arc<Self>, name: &str) -> Result<Kernel, DriverError> {
        let name = std::ffi::CString::new(name).map_err(|_| invalid())?;
        // SAFETY: `self.cu` is a loaded module (dropped only after every `Kernel` holding it).
        let f = unsafe { cudarc::driver::result::module::get_function(self.cu, name) }?;
        Ok(Kernel { f, module: Arc::clone(self) })
    }
}

impl Kernel {
    /// The entry's attribute `attr`.
    #[allow(unsafe_code)]
    pub(crate) fn get_attribute(
        &self,
        attr: cudarc::driver::sys::CUfunction_attribute_enum,
    ) -> Result<i32, DriverError> {
        // The queries need the context current on this thread (a cached device may have been
        // opened on another).
        self.module.ctx.bind_to_thread()?;
        // SAFETY: `self.f` is a function of a loaded module (held by `module`).
        unsafe { cudarc::driver::result::function::get_function_attribute(self.f, attr) }
    }

    /// The most threads a block of this entry can have (its register-limited maximum).
    pub(crate) fn max_threads_per_block(&self) -> Result<i32, DriverError> {
        self.get_attribute(cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
    }
}

impl Drop for RawModule {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() {
            // SAFETY: no `Kernel` of this module is left (each holds the `Arc`), so no launch can
            // name it again.
            let _ = unsafe { cudarc::driver::result::module::unload(self.cu) };
        }
    }
}

/// The driver's "invalid value" error, for an argument list or name this side refuses.
fn invalid() -> DriverError {
    DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_INVALID_VALUE)
}

/// One kernel entry of a [`RawModule`] (which it keeps loaded).
pub(crate) struct Kernel {
    f: cudarc::driver::sys::CUfunction,
    module: Arc<RawModule>,
}

// SAFETY: as `RawModule`: a `CUfunction` is a driver handle valid while its module is loaded,
// which the `Arc` guarantees; cudarc's `Kernel` is `Send` and `Sync` likewise.
#[allow(unsafe_code)]
unsafe impl Send for Kernel {}
// SAFETY: as `Send`.
#[allow(unsafe_code)]
unsafe impl Sync for Kernel {}

/// The most arguments a [`Launch`] takes (the widest entry has 24).
const MAX_ARGS: usize = 32;

/// One kernel argument: a device pointer (its value, held here) or a host value (borrowed).
#[derive(Clone, Copy)]
pub(crate) enum Arg<'a> {
    Ptr(cudarc::driver::sys::CUdeviceptr),
    Val(*const std::ffi::c_void, std::marker::PhantomData<&'a ()>),
}

/// A value [`Launch::arg`] takes: a device slice or view (its pointer), or a scalar (by reference).
pub(crate) trait KernelArg<'a> {
    /// The argument as `stream`'s launch passes it.
    fn arg(self, stream: &CudaStream) -> Arg<'a>;
}

/// A value passed to a kernel by value (its bytes copied at launch): scalars and the `repr(C)`
/// argument structs.
pub(crate) trait ByValue: DeviceRepr {}

impl ByValue for u32 {}
impl ByValue for i32 {}
impl ByValue for f32 {}
impl ByValue for u64 {}
impl ByValue for i64 {}
impl ByValue for Q4Rows {}
impl ByValue for T2Rows {}
impl ByValue for Kq4Rows {}
impl ByValue for DecodeMulti {}
impl ByValue for T2Norm {}

impl<'a, T: ByValue> KernelArg<'a> for &'a T {
    fn arg(self, _: &CudaStream) -> Arg<'a> {
        Arg::Val(std::ptr::from_ref(self).cast(), std::marker::PhantomData)
    }
}

impl<'a, T> KernelArg<'a> for &'a CudaSlice<T> {
    fn arg(self, stream: &CudaStream) -> Arg<'a> {
        use cudarc::driver::DevicePtr as _;
        Arg::Ptr(self.device_ptr(stream).0)
    }
}

impl<'a, T> KernelArg<'a> for &'a mut CudaSlice<T> {
    fn arg(self, stream: &CudaStream) -> Arg<'a> {
        use cudarc::driver::DevicePtrMut as _;
        Arg::Ptr(self.device_ptr_mut(stream).0)
    }
}

impl<'a, T> KernelArg<'a> for &'a cudarc::driver::CudaView<'_, T> {
    fn arg(self, stream: &CudaStream) -> Arg<'a> {
        use cudarc::driver::DevicePtr as _;
        Arg::Ptr(self.device_ptr(stream).0)
    }
}

impl<'a, T> KernelArg<'a> for &'a mut cudarc::driver::CudaViewMut<'_, T> {
    fn arg(self, stream: &CudaStream) -> Arg<'a> {
        use cudarc::driver::DevicePtrMut as _;
        Arg::Ptr(self.device_ptr_mut(stream).0)
    }
}

/// A kernel launch whose arguments live in fixed arrays: cudarc's `LaunchArgs` without its
/// per-launch vector. The same calls (`arg`, then the unsafe `launch`), on one stream.
pub(crate) struct Launch<'a> {
    stream: &'a CudaStream,
    f: cudarc::driver::sys::CUfunction,
    args: [Arg<'a>; MAX_ARGS],
    n: usize,
}

impl<'a> Launch<'a> {
    pub(crate) fn new(stream: &'a CudaStream, kernel: &'a Kernel) -> Self {
        Self { stream, f: kernel.f, args: [Arg::Ptr(0); MAX_ARGS], n: 0 }
    }

    /// Push the next argument.
    pub(crate) fn arg<A: KernelArg<'a>>(&mut self, a: A) -> &mut Self {
        if let Some(slot) = self.args.get_mut(self.n) {
            *slot = a.arg(self.stream);
        }
        self.n += 1;
        self
    }

    /// Launch with `cfg`.
    ///
    /// # Safety
    /// As `cudarc::driver::LaunchArgs::launch`: the arguments pushed are exactly the entry's
    /// parameters, in order and type, and every buffer is valid for what the kernel touches.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn launch(&mut self, cfg: LaunchConfig) -> Result<(), DriverError> {
        if self.n > MAX_ARGS {
            return Err(invalid());
        }
        self.stream.context().bind_to_thread()?;
        let mut words = [0u64; MAX_ARGS];
        for (w, a) in words.iter_mut().zip(&self.args[..self.n]) {
            if let Arg::Ptr(p) = a {
                *w = *p;
            }
        }
        let base = words.as_mut_ptr();
        let mut params = [std::ptr::null_mut::<std::ffi::c_void>(); MAX_ARGS];
        for (i, (p, a)) in params.iter_mut().zip(&self.args[..self.n]).enumerate() {
            *p = match a {
                // SAFETY: `i < self.n <= MAX_ARGS`, inside `words`, which outlives the launch.
                Arg::Ptr(_) => unsafe { base.add(i) }.cast(),
                Arg::Val(v, _) => v.cast_mut(),
            };
        }
        // SAFETY: the caller's contract for the arguments; `params[..n]` point at `words` (live
        // until the call returns; the driver copies the parameters at launch) or at the caller's
        // scalars (borrowed for `'a`).
        unsafe {
            cudarc::driver::result::launch_kernel(
                self.f,
                cfg.grid_dim,
                cfg.block_dim,
                cfg.shared_mem_bytes,
                self.stream.cu_stream(),
                &mut params[..self.n],
            )
        }
    }
}

/// A context for one stream: every launch, copy and allocation here goes on the one stream made
/// with it (`Device::open_all`, `Device::new`), so cudarc's event tracking (a read and a write event created with every device allocation, and
/// with every view, used only once a second stream exists) is turned off.
#[allow(unsafe_code)]
fn single_stream_context(ordinal: usize) -> Result<Arc<CudaContext>, Error> {
    let ctx = CudaContext::new(ordinal).map_err(dev)?;
    // SAFETY: cudarc makes this unsafe because slices used from several streams would then lose
    // the events that order them. Each context here has exactly one stream, made with it (the two
    // modules' `Device`s share it), which orders every access itself. It is a stream of its own,
    // not the legacy default one, because only such a stream can be captured into a graph
    // (`Device::graph_begin`); nothing here relies on the legacy stream's implicit ordering (the
    // one synchronous copy, `read_global`, waits for the stream first, and every free is
    // stream-ordered).
    unsafe { ctx.disable_event_tracking() };
    Ok(ctx)
}

pub const PTX: &str = include_str!("../../../kernels/mylodon.ptx");

/// The same module without its training entries: every entry it keeps is the full module's, byte
/// for byte.
pub const TC_PTX: &str = include_str!("../../../kernels/mylodon_tc.ptx");
/// The second is for `M ≤ 16`, the third for `M ≤ 8`, the fourth for `M > 16` with `N ≤ 16`.
pub const GEMM_TC: [(&str, (usize, usize)); 4] = [
    ("gemm_tc_bf16", (32, 64)),
    ("gemm_tc_bf16_m16", (16, 64)),
    ("gemm_tc_bf16_m8", (16, 64)),
    ("gemm_tc_bf16_n16", (32, 16)),
];

/// The tensor-core entries generic over the operands' layouts and their warp tiles: `nn` (`B`
/// stored `[K, N]`) for `N = 16` and otherwise, `tn` (`A` stored `[K, M]` too) for `M = 16`, for `N
/// = 16`, and otherwise, then `nt` (as [`GEMM_TC`]) for `N ≤ 16` and otherwise.
pub const GEMM_TC_LAY: [(&str, (usize, usize)); 7] = [
    ("gemm_tc_bf16_nn_n16", (32, 16)),
    ("gemm_tc_bf16_nn", (32, 64)),
    ("gemm_tc_bf16_tn_m16", (16, 64)),
    ("gemm_tc_bf16_tn_n16", (32, 16)),
    ("gemm_tc_bf16_tn", (32, 64)),
    ("gemm_tc_bf16_nt_n16", (32, 16)),
    ("gemm_tc_bf16_nt_k16", (32, 64)),
];

/// Fast mode's tensor-core flash attention: forward, `dQ`, `dK` / `dV`, each for head dimensions 64
/// and 128; the shared-memory forms; and the forward of a cache extension (`attn_tc_fwdx_*`).
/// Dimension 96 (Phi-3.5) has the two shared-memory forwards alone, 256 (Gemma 3) one windowed
/// extension that also runs a whole prompt.
pub const ATTN_TC: [&str; 17] = [
    "attn_tc_fwd_d64",
    "attn_tc_fwd_d128",
    "attn_tc_bwd_dq_d64",
    "attn_tc_bwd_dq_d128",
    "attn_tc_bwd_dkv_d64",
    "attn_tc_bwd_dkv_d128",
    "attn_tc_fwds_d64",
    "attn_tc_fwds_d128",
    "attn_tc_bwd_dqs_d64",
    "attn_tc_bwd_dqs_d128",
    "attn_tc_bwd_dkvs_d64",
    "attn_tc_bwd_dkvs_d128",
    "attn_tc_fwdx_d64",
    "attn_tc_fwdx_d128",
    "attn_tc_fwds_d96",
    "attn_tc_fwdx_d96",
    "attn_tc_fwdx_d256",
];

/// Fast mode's element-wise kernels: `RMSNorm` forward (with the residual add) and backward,
/// `SwiGLU` forward and backward, rotary embedding, the loss head's, and `BitNet`'s MLP tail
/// (`relu2 · up`, its sub-norm and quantiser in one launch).
pub const ELEM_TC: [&str; 9] = [
    "rms_fwd_tc",
    "rms_bwd_tc",
    "swiglu_fwd_tc",
    "swiglu_bwd_tc",
    "rope_tc",
    "ce_fwd_tc",
    "ce_bwd_tc",
    "ce_fused_tc",
    "relu2_rms_quant_tc",
];

/// Fast mode's `f16` loss head: the logits product, the `dX` product (its rows scaled), the `bf16`
/// to `f16` cast of their operands.
pub const H16_TC: [&str; 3] = ["gemm_tc_f16_blk_w64", "gemm_tc_f16_blk_nn_w64_ab_rs", "cvt_bf16_f16"];

/// A long prompt's products on `f16` sums: one product, and a layer's q / k / v.
pub const HALF_TC: [&str; 2] = ["gemm_tc_h16_blk_w64m", "gemm_tc_h16_blk_w64m_g3"];

/// The 4-bit forward's 128-register twin, its grouped form, and the adapters' scatter.
pub const MORE_TC: [&str; 139] = [
    "gemm_tc_q4_tail_r128",
    "gemm_tc_q4_group",
    "scatter_u16",
    "gather_u16",
    "argmax_bf16",
    "attn_decode_bf16",
    "gemv_bf16",
    "gemv_q4_lora_bf16",
    "gemv_bf16_x3",
    "gemv_q4_lora_x3",
    "gemv_bf16_x3m",
    "gemv_q4_lora_x3m",
    "gemv_q4_lora_x3m4",
    "gemv_q4_lora_x3m8",
    "dq_nested_batch",
    "gemv_q4_swiglu",
    "moe_combine_bf16",
    "moe_q4_swiglu",
    "moe_q4_down",
    "router_logits",
    "moe_bwd_pairs",
    "moe_bwd_sum",
    "gemm_tc_q4_moe",
    "gemm_tc_q4t_moe",
    "gemm_tc_q4_moe_s",
    "gemm_tc_q4t_moe_s",
    "gemm_tc_q4_moe_m",
    "gemm_tc_q4t_moe_m",
    "gemm_tc_t2_tail",
    "gemm_tc_t2t_tail",
    "gemm_tc_t2_tail_m3",
    "gemm_tc_t2_tail_m2",
    "gemm_tc_t2t_tail_m3",
    "gemm_tc_t2t_tail_m2",
    "gemv_t2_lora_bf16",
    "gemv_t2_i8",
    "gemm_t2_i8",
    "gemv_t2_x3",
    "argmax_bf16_wide",
    "embed_u16",
    "gemv_t2_norm",
    "quot_probe",
    "head_q8_prepare",
    "head_q8_screen",
    "head_q8_verify",
    "dq_kq4_bf16",
    "gemv_kq4_bf16",
    "gemv_kq4_x3",
    "gemv_kq4_swiglu",
    "dq_kq6_bf16",
    "gemv_kq6_bf16",
    "gemv_kq4_m4",
    "gemv_kq4_m8",
    "gemv_kq4_m16",
    "gemv_kq6_m4",
    "gemv_kq6_m8",
    "gemv_kq6_m16",
    "gemm_tc_kq4",
    "gemm_tc_kq4_m2",
    "gemm_tc_kq4_m1",
    "gemm_tc_kq6",
    "gemm_tc_kq6_m2",
    "gemm_tc_kq6_m1",
    "dq_kq8_bf16",
    "gemv_kq8_bf16",
    "dq_kq5_bf16",
    "gemv_kq5_bf16",
    "gemv_kq8_m4",
    "gemv_kq8_m8",
    "gemv_kq8_m16",
    "gemv_kq5_m4",
    "gemv_kq5_m8",
    "gemv_kq5_m16",
    "attn_decode_d256_bf16",
    "attn_decode_pad_bf16",
    "gemm_tc_kq5",
    "gemm_tc_kq5_m2",
    "gemm_tc_kq5_m1",
    "gemm_tc_kq8",
    "gemm_tc_kq8_m2",
    "gemm_tc_kq8_m1",
    "attn_decode_multi_bf16",
    "rope_tc_rows",
    "kv_store_rows",
    "gemv_kq4_m4r1",
    "gemv_kq4_m8r1",
    "gemv_kq4_m16r1",
    "gemv_kq4_m4r2",
    "gemv_kq4_m8r2",
    "gemv_kq4_m16r2",
    "gemv_kq4_m4r4",
    "gemv_kq4_m8r4",
    "gemv_kq4_m16r4",
    "gemv_kq6_m4r2",
    "gemv_kq6_m8r2",
    "gemv_kq6_m16r2",
    "gemv_kq6_m4r4",
    "gemv_kq6_m8r4",
    "gemv_kq6_m16r4",
    "gemv_bf16_mr2",
    "gemv_bf16_mr4",
    "gemv_kq4_tc8",
    "gemv_kq4_tc16",
    "gemv_kq6_tc8",
    "gemv_kq6_tc16",
    "gemv_kq4_tc8_g3",
    "gemv_kq4_tc16_g3",
    "gemv_kq6_tc8_g3",
    "gemv_kq6_tc16_g3",
    "head_q8_screen_m8",
    "head_q8_verify_m",
    "gemv_kq4_tc16w",
    "gemv_kq4_tc16w_g3",
    "head_q8_screen_tc16",
    "gemv_kq6_tc16w",
    "gemv_kq6_tc16w_g3",
    "argmax_f32_wide",
    "gemv_bf16_f32",
    "gemv_bf16_mr2_f32",
    "gemv_kq6_f32",
    "gemv_kq6_m4r4_f32",
    "gemv_kq6_m8r4_f32",
    "gemv_kq6_m16r2_f32",
    "gemv_kq5_tc8",
    "gemv_kq5_tc16",
    "gemv_kq5_tc8_g3",
    "gemv_kq5_tc16_g3",
    "gemv_kq5_tc16w",
    "gemv_kq5_tc16w_g3",
    "attn_decode_multi_pad_bf16",
    "gemv_kq8_tc8",
    "gemv_kq8_tc16w",
    "gemv_kq8_tc8_g3",
    "gemv_kq8_tc16w_g3",
    "head_q8_prepare_kq6",
    "head_q8_verify_kq6",
    "head_kq6_mr2_f32",
    "embed_kq6",
    "embed_kq4",
];

/// How many warp tiles a split [`GEMM_TC_LAY`] launch may have: one arrival counter each.
pub const TC_SPLIT_TILES: usize = 4096;

use crate::backend::{TcKind, TcLayout};

/// Name of the `RMSNorm` `f32` entry in both modules.
pub const RMS_NORM_FORWARD_F32: &str = "rms_norm_forward_f32";
/// Name of the `RMSNorm` `bf16` entry in both modules.
pub const RMS_NORM_FORWARD_BF16: &str = "rms_norm_forward_bf16";
/// M2 opcode entry, `f32` element buffers.
pub const ROW_F32: &str = "row_f32";
/// M2 opcode entry, `bf16` element buffers.
pub const ROW_BF16: &str = "row_bf16";
/// The M2/M3 opcode entry, `f16` storage.
pub const ROW_F16: &str = "row_f16";
/// The tiled-GEMM entries (`row::is_gemm` opcodes), per storage type.
pub const GEMM_ENTRIES: [&str; 3] = ["gemm_f32", "gemm_bf16", "gemm_f16"];
/// The attention entries (`row::is_attention` opcodes), per storage type.
pub const ATTN_ENTRIES: [&str; 3] = ["attn_f32", "attn_bf16", "attn_f16"];
/// The small-`k` GEMM entries (`gemm::SMALL`: a GEMM whose `k <= 32`), per storage type.
pub const GEMM_SMALL_ENTRIES: [&str; 3] = ["gemm_small_f32", "gemm_small_bf16", "gemm_small_f16"];

/// Whether a GEMM of `k` terms runs the small-`k` form (`gemm::small_k!`'s test).
#[must_use]
pub const fn small_k(k: usize) -> bool {
    k <= 32
}

/// Warp width — the block size every row kernel launches with.
pub const LANES: u32 = 32;

/// Largest `gridDim.x` the driver accepts.
const MAX_GRID_X: usize = 0x7FFF_FFFF;

static LAST_DRIVER_ERROR: Mutex<Option<String>> = Mutex::new(None);

/// A CUDA card as the driver describes it, read without a context or a module: what a caller
/// checks before loading anything, so a machine that cannot run the kernels gets a sentence
/// rather than a failure deep in a load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    /// The card's name (`NVIDIA GeForce RTX 4060 Laptop GPU`).
    pub name: String,
    /// Its compute capability, `(major, minor)`: `(8, 9)` for Ada.
    pub capability: (i32, i32),
    /// Its memory in bytes.
    pub total: usize,
    /// The driver's CUDA version as it reports it (`13030` for 13.3).
    pub driver: i32,
}

/// Why [`card`] found no card to describe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoCard {
    /// The CUDA driver library (`nvcuda.dll`, `libcuda.so`) is not installed.
    NoDriver,
    /// The driver loaded but reported this (no device at that ordinal, a driver error).
    Driver(String),
}

/// The card at `ordinal`, as the driver describes it (no context made, nothing loaded).
///
/// # Errors
/// [`NoCard::NoDriver`] when there is no CUDA driver to load; [`NoCard::Driver`] when it reports
/// an error (no such device, among them).
#[allow(unsafe_code)]
pub fn card(ordinal: usize) -> Result<Card, NoCard> {
    use cudarc::driver::{result, sys};
    use sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR as MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR as MINOR,
    };
    // SAFETY: only tries to load the library; nothing in it is called.
    if !unsafe { sys::is_culib_present() } {
        return Err(NoCard::NoDriver);
    }
    let said = |e: DriverError| NoCard::Driver(e.to_string());
    result::init().map_err(said)?;
    let mut driver = 0;
    // SAFETY: `driver` is a valid place for the one `int` the call writes.
    unsafe { sys::cuDriverGetVersion(&raw mut driver) }.result().map_err(said)?;
    let o = std::ffi::c_int::try_from(ordinal).map_err(|_| NoCard::Driver(format!("no device {ordinal}")))?;
    let d = result::device::get(o).map_err(said)?;
    let name = result::device::get_name(d).map_err(said)?;
    // SAFETY: `d` is a device the driver returned for `o`.
    let (major, minor, total) = unsafe {
        (
            result::device::get_attribute(d, MAJOR).map_err(said)?,
            result::device::get_attribute(d, MINOR).map_err(said)?,
            result::device::total_mem(d).map_err(said)?,
        )
    };
    Ok(Card { name, capability: (major, minor), total, driver })
}

/// The text of the most recent driver error, for diagnostics; [`Error::Device`] is the typed
/// summary callers match on.
#[must_use]
pub fn last_driver_error() -> Option<String> {
    LAST_DRIVER_ERROR.lock().ok().and_then(|g| g.clone())
}

/// Record a driver error and map it to [`Error::Device`].
pub(crate) fn dev_err(e: DriverError) -> Error {
    dev(e)
}

fn dev(e: DriverError) -> Error {
    if let Ok(mut g) = LAST_DRIVER_ERROR.lock() {
        *g = Some(e.to_string());
    }
    Error::Device
}

/// An opened device with one loaded module: context, default stream, and the entry points.
pub struct Device {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    lowering: Lowering,
    #[allow(dead_code, reason = "keeps the module alive for the functions below")]
    module: Arc<RawModule>,
    f32_entry: Kernel,
    bf16_entry: Kernel,
    row_f32: Kernel,
    row_bf16: Kernel,
    row_f16: Kernel,
    /// `gemm_f32`, `gemm_bf16`, `gemm_f16`.
    gemm: [Kernel; 3],
    /// `attn_f32`, `attn_bf16`, `attn_f16`, when the module has them.
    attn: Option<[Kernel; 3]>,
    /// [`GEMM_SMALL_ENTRIES`], when the module has them (rustc-NVPTX's does).
    gemm_small: Option<[Kernel; 3]>,
    /// The [`GEMM_TC`] entries, when the device is `sm_80` or newer (the module JITs, or not).
    tc: Option<(Arc<RawModule>, [Kernel; 4])>,
    /// The [`GEMM_TC_LAY`] entries, from the same module, and their split-`K` arrival counters
    /// ([`TC_SPLIT_TILES`] words, zero between launches: each tile's last block resets its own).
    tc_lay: Option<([Option<Kernel>; 7], CudaSlice<u32>)>,
    /// The [`ATTN_TC`] entries, from the same module.
    tc_attn: [Option<Kernel>; 17],
    /// `gemm_tc_bf16_tail`: the 32 × 64 entry with a rank-16 tail (`LoRA`'s term in the product).
    tc_tail: Option<Kernel>,
    /// `gemm_tc_q4_tail`: the same with `B` the 4-bit weight, expanded in registers.
    tc_q4: Option<Kernel>,
    /// `gemm_tc_q4t_tail`: `dX = dY * W` from the 4-bit weight.
    #[allow(dead_code, reason = "read by the backward (the `train` feature)")]
    tc_q4t: Option<Kernel>,
    /// `gemm_tc_q4_tail_r128`: [`Self::tc_q4`]'s product capped at 128 registers.
    tc_q4_r128: Option<Kernel>,
    /// `gemm_tc_q4_group`: the 4-bit forward of three projections in one launch.
    tc_q4_group: Option<Kernel>,
    /// `scatter_u16` (one packed buffer into many: the adapters' refresh), `gather_u16` (many
    /// into one: a backward's gradients), `argmax_bf16` (greedy decoding's next token).
    tc_util: [Option<Kernel>; 137],
    /// `gemm_tc_bf16_split`: the 32 x 64 entry with `K` split across blocks.
    tc_split: Option<Kernel>,
    /// `gemm_tc_bf16_blk`: 128 x 128 block tiles, both operands through shared memory.
    tc_blk: Option<Kernel>,
    /// `gemm_tc_bf16_blk_nn`: the same with `B` `[K, N]`.
    tc_blk_nn: Option<Kernel>,
    /// `gemm_tc_bf16_blk_w64` / `gemm_tc_bf16_blk_nn_w64`: the same on four 64 x 64 warps.
    tc_blk64: [Option<Kernel>; 2],
    /// `gemm_tc_bf16_blk_w64m`: `gemm_tc_bf16_blk_w64` with a last partial row block on 32-row tiles.
    tc_blk_w64m: Option<Kernel>,
    /// `gemm_tc_bf16_blk_w64m_g3`: up to three such products of one `A` in one launch.
    tc_blk_g3: Option<Kernel>,
    /// `gemm_tc_bf16_blk_nn_w64_ab`: the `[K, N]` block product reading `A` blocked.
    tc_blk_ab: Option<Kernel>,
    /// Fast mode's `f16` loss head: `gemm_tc_f16_blk_w64` (the logits), `gemm_tc_f16_blk_nn_w64_ab_rs`
    /// (the `dX`) and `cvt_bf16_f16` (their operands).
    tc_h16: [Option<Kernel>; 3],
    tc_half: [Option<Kernel>; 2],
    /// The [`ELEM_TC`] entries, from the same module.
    tc_elem: [Option<Kernel>; 9],
    dummies: Dummies,
    /// Streaming multiprocessors on the device (1 if the driver will not say).
    sms: usize,
    /// Pinned host buffers [`Parked`] has returned, for the next [`Device::park`] of their
    /// type and length (`PinnedHostSlice` synchronises on drop, so they are kept, not freed).
    pinned: Mutex<Vec<Box<dyn std::any::Any + Send>>>,
    /// [`Self::arrivals`].
    arrivals: CudaSlice<u32>,
    /// The stream a [`Device::graph_begin`] capture records on (nothing ever runs on it: its
    /// graph is launched on [`Self::stream`]).
    capture: Arc<CudaStream>,
    /// The last captured step, instantiated: each capture updates it in place when its nodes
    /// match ([`Device::graph_end`]).
    graph: Mutex<Option<GraphExec>>,
}

/// [`Device::graph_end`]'s launches so far: `[instances updated in place, instances made]` (a
/// census the profiler cannot take: it turns graphs off).
pub(crate) static GRAPH_COUNTS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

thread_local! {
    /// The [`Device`] (its address) whose capture this thread holds, or 0.
    static CAPTURING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// An instantiated graph, destroyed on drop.
struct GraphExec(cudarc::driver::sys::CUgraphExec);

// SAFETY: a `CUgraphExec` is a driver handle, usable from any thread that binds its context; the
// `Mutex` it lives in serialises every use, as the driver requires of graph objects.
#[allow(unsafe_code)]
unsafe impl Send for GraphExec {}

impl Drop for GraphExec {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the handle `cuGraphInstantiate` gave, destroyed once.
        let _ = unsafe { cudarc::driver::result::graph::exec_destroy(self.0) };
    }
}

/// A device buffer's words in pinned host memory: copied there on the stream, with no host
/// wait, and copied back the same way ([`Device::unpark`]). For data the host never reads (an
/// offloaded activation checkpoint). The pinned buffer returns to its device's pool on drop.
pub struct Parked<T: DeviceRepr + 'static> {
    host: Option<PinnedHostSlice<T>>,
    dev: &'static Device,
    /// Recorded after the copy: the context runs without cudarc's event tracking, so the pinned
    /// slice's own event is never recorded and waiting on it returns at once.
    landed: cudarc::driver::CudaEvent,
}

impl<T: DeviceRepr + ValidAsZeroBits + 'static> Parked<T> {
    /// The parked words, once the park's copy has landed (its event: a wait for that copy, not
    /// for the stream's later work).
    ///
    /// # Errors
    /// [`Error::Device`] if the wait fails.
    pub(crate) fn read(&self) -> Result<&[T], Error> {
        self.landed.synchronize().map_err(dev)?;
        self.host.as_ref().ok_or(Error::Format)?.as_slice().map_err(dev)
    }
}

impl<T: DeviceRepr + 'static> Drop for Parked<T> {
    fn drop(&mut self) {
        if let Some(h) = self.host.take() {
            self.dev.pinned.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(Box::new(h));
        }
    }
}

/// One-element device buffers bound, at length zero, to the slots a launch does not use.
pub struct Dummies {
    pub(crate) f32: CudaSlice<f32>,
    pub(crate) u16: CudaSlice<u16>,
    pub(crate) i32: CudaSlice<i32>,
    /// Not a dummy: set by an `f16` product whose sums overflowed ([`HALF_TC`]), never cleared.
    pub(crate) overflowed: CudaSlice<f32>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("ordinal", &self.ctx.ordinal())
            .field("lowering", &self.lowering)
            .finish_non_exhaustive()
    }
}

struct Devices {
    ptx: Device,
    /// The NVVM module's handle on the same context and stream, loaded the first time it is
    /// asked for: its JIT took ~30 s of an open with the driver's cache cold, for a lowering
    /// serving never uses.
    nvvm: OnceLock<Result<Device, Error>>,
}

static DEVICE0: OnceLock<Result<Devices, Error>> = OnceLock::new();

/// [`Device::tc_scores`]: the entries whose output is a head's `f32` scores, and their argmax.
pub(crate) struct Scores<'a> {
    /// `argmax_f32_wide`.
    pub(crate) argmax: &'a Kernel,
    /// `gemv_bf16_f32`: a dense head, one token.
    pub(crate) dense: &'a Kernel,
    /// `gemv_bf16_mr2_f32`: a dense head, up to 16 tokens, eight rows a block.
    pub(crate) dense_rows: &'a Kernel,
    /// `gemv_kq6_f32`: a `Q6_K` head, one token.
    pub(crate) q6: &'a Kernel,
    /// `gemv_kq6_m{4r4,8r4,16r2}_f32`: a `Q6_K` head, 4, 8 or 16 tokens.
    pub(crate) q6_many: [&'a Kernel; 3],
}

/// The [`ATTN_TC`] offset of head dimension `d`, for the two that have tensor-core entries.
fn attn_dim(d: usize) -> Option<usize> {
    match d {
        64 => Some(0),
        128 => Some(1),
        _ => None,
    }
}

/// The device's streaming multiprocessors (1 if the driver will not say).
fn sm_count(ctx: &CudaContext) -> usize {
    ctx.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .ok()
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(1)
}

impl Device {
    #[expect(clippy::too_many_lines, reason = "one table of the modules' entries and the device's buffers")]
    fn load(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>, lowering: Lowering, ptx: &str) -> Result<Self, Error> {
        let module = RawModule::load(ctx, ptx).map_err(dev)?;
        let f32_entry = module.function(RMS_NORM_FORWARD_F32).map_err(dev)?;
        let bf16_entry = module.function(RMS_NORM_FORWARD_BF16).map_err(dev)?;
        let row_f32 = module.function(ROW_F32).map_err(dev)?;
        let row_bf16 = module.function(ROW_BF16).map_err(dev)?;
        let row_f16 = module.function(ROW_F16).map_err(dev)?;
        let gemm = [
            module.function(GEMM_ENTRIES[0]).map_err(dev)?,
            module.function(GEMM_ENTRIES[1]).map_err(dev)?,
            module.function(GEMM_ENTRIES[2]).map_err(dev)?,
        ];
        let attn = (|| {
            Some([
                module.function(ATTN_ENTRIES[0]).ok()?,
                module.function(ATTN_ENTRIES[1]).ok()?,
                module.function(ATTN_ENTRIES[2]).ok()?,
            ])
        })();
        let gemm_small = (|| {
            Some([
                module.function(GEMM_SMALL_ENTRIES[0]).ok()?,
                module.function(GEMM_SMALL_ENTRIES[1]).ok()?,
                module.function(GEMM_SMALL_ENTRIES[2]).ok()?,
            ])
        })();
        let tc_module = RawModule::load(ctx, TC_PTX).ok();
        let one = |name: &str| tc_module.as_ref().and_then(|m| m.function(name).ok());
        let tc_lay = if tc_module.is_some() {
            stream
                .alloc_zeros::<u32>(TC_SPLIT_TILES)
                .ok()
                .map(|counts| (GEMM_TC_LAY.map(|(name, _)| one(name)), counts))
        } else {
            None
        };
        let (tc_attn, tc_elem) = (ATTN_TC.map(one), ELEM_TC.map(one));
        let [
            tc_tail,
            tc_q4,
            tc_q4t,
            tc_split,
            tc_blk,
            tc_blk_nn,
            tc_blk64_nt,
            tc_blk64_nn,
            tc_blk_ab,
            tc_blk_w64m,
            tc_blk_g3,
        ] = [
            "gemm_tc_bf16_tail",
            "gemm_tc_q4_tail",
            "gemm_tc_q4t_tail",
            "gemm_tc_bf16_split",
            "gemm_tc_bf16_blk",
            "gemm_tc_bf16_blk_nn",
            "gemm_tc_bf16_blk_w64",
            "gemm_tc_bf16_blk_nn_w64",
            "gemm_tc_bf16_blk_nn_w64_ab",
            "gemm_tc_bf16_blk_w64m",
            "gemm_tc_bf16_blk_w64m_g3",
        ]
        .map(one);
        let (tc_h16, [tc_q4_r128, tc_q4_group, tc_util @ ..]) = (H16_TC.map(one), MORE_TC.map(one));
        let tc_half = HALF_TC.map(one);
        let tc = tc_module.and_then(|m| {
            let big = m.function(GEMM_TC[0].0).ok()?;
            let small = m.function(GEMM_TC[1].0).ok()?;
            let tiny = m.function(GEMM_TC[2].0).ok()?;
            let narrow = m.function(GEMM_TC[3].0).ok()?;
            Some((m, [big, small, tiny, narrow]))
        });
        let dummies = Dummies {
            f32: stream.alloc_zeros::<f32>(1).map_err(dev)?,
            u16: stream.alloc_zeros::<u16>(1).map_err(dev)?,
            i32: stream.alloc_zeros::<i32>(1).map_err(dev)?,
            overflowed: stream.alloc_zeros::<f32>(1).map_err(dev)?,
        };
        Ok(Self {
            ctx: ctx.clone(),
            stream: stream.clone(),
            lowering,
            module,
            f32_entry,
            bf16_entry,
            row_f32,
            row_bf16,
            row_f16,
            gemm,
            attn,
            gemm_small,
            tc,
            tc_lay,
            tc_attn,
            tc_tail,
            tc_q4,
            tc_q4t,
            tc_q4_r128,
            tc_q4_group,
            tc_util,
            tc_split,
            tc_blk,
            tc_blk_nn,
            tc_blk64: [tc_blk64_nt, tc_blk64_nn],
            tc_blk_w64m,
            tc_blk_g3,
            tc_blk_ab,
            tc_h16,
            tc_half,
            tc_elem,
            dummies,
            sms: sm_count(ctx),
            pinned: Mutex::new(Vec::new()),
            arrivals: stream.alloc_zeros::<u32>(1).map_err(dev)?,
            capture: ctx.new_stream().map_err(dev)?,
            graph: Mutex::new(None),
        })
    }

    fn open_all() -> Result<Devices, Error> {
        let ctx = single_stream_context(0)?;
        let stream = ctx.new_stream().map_err(dev)?;
        let ptx = Self::load(&ctx, &stream, Lowering::Nvptx, PTX)?;
        Ok(Devices { ptx, nvvm: OnceLock::new() })
    }

    /// Open device `ordinal` with the rustc-NVPTX module (a fresh context, not the cached one).
    ///
    /// # Errors
    /// [`Error::Device`] if there is no driver, no device, or the module does not load
    /// (see [`last_driver_error`]).
    pub fn new(ordinal: usize) -> Result<Self, Error> {
        let ctx = single_stream_context(ordinal)?;
        let stream = ctx.new_stream().map_err(dev)?;
        Self::load(&ctx, &stream, Lowering::Nvptx, PTX)
    }

    /// The process-wide handle to device 0 with the rustc-NVPTX module, opened once (a context
    /// is expensive; a launch is not).
    ///
    /// # Errors
    /// As [`Device::new`]; the failure is cached too, so a machine without a GPU pays once.
    pub fn open(ordinal: usize) -> Result<&'static Device, Error> {
        Self::devices(ordinal).map(|d| &d.ptx)
    }

    /// The process-wide handle to device 0 with the Rust-CUDA NVVM module.
    ///
    /// # Errors
    /// As [`Device::open`], plus [`Error::LoweringUnavailable`] if this build has no NVVM PTX.
    pub fn open_nvvm(ordinal: usize) -> Result<&'static Device, Error> {
        let d = Self::devices(ordinal)?;
        d.nvvm
            .get_or_init(|| {
                Err(Error::LoweringUnavailable)
            })
            .as_ref()
            .map_err(|&e| e)
    }

    fn devices(ordinal: usize) -> Result<&'static Devices, Error> {
        if ordinal != 0 {
            // Multi-device arrives with the training loop; one cached handle for now.
            return Err(Error::Device);
        }
        DEVICE0.get_or_init(Self::open_all).as_ref().map_err(|&e| e)
    }

    /// Which toolchain built the module this handle launches.
    #[must_use]
    pub fn lowering(&self) -> Lowering {
        self.lowering
    }

    /// The PTX text this handle's module was loaded from.
    #[must_use]
    pub fn ptx(&self) -> &'static str {
        PTX
    }

    /// The device's name as the driver reports it.
    #[must_use]
    pub fn name(&self) -> String {
        self.ctx.name().unwrap_or_default()
    }

    /// `(free, total)` device memory in bytes, as the driver reports it now.
    #[must_use]
    pub fn mem_info(&self) -> Option<(usize, usize)> {
        self.ctx.mem_get_info().ok()
    }

    /// `(used, reserved)` bytes of the driver's stream-ordered pool, where this process's buffers
    /// are allocated (`cuMemAllocAsync`): this process's own device memory, which the device's
    /// free count (shared with every other process on the card) cannot say.
    #[must_use]
    #[allow(unsafe_code)]
    pub fn pool_bytes(&self) -> Option<(u64, u64)> {
        use cudarc::driver::sys::CUmemPool_attribute as A;
        if !self.ctx.has_async_alloc() {
            return None;
        }
        // SAFETY: the pool is this context's device's default pool, as the driver gives it; both
        // attributes are `cuuint64_t`, written into a `u64`.
        unsafe {
            let pool = cudarc::driver::result::device::get_default_mem_pool(self.ctx.cu_device()).ok()?;
            let read = |attr: A| -> Option<u64> {
                let mut v = 0u64;
                cudarc::driver::result::mem_pool::get_attribute(pool, attr, std::ptr::from_mut(&mut v).cast()).ok()?;
                Some(v)
            };
            Some((read(A::CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?, read(A::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?))
        }
    }

    /// Give the driver's stream-ordered pool's unused memory back to the device. Buffers here are
    /// allocated with `cuMemAllocAsync`, and what is freed stays reserved in the device's default
    /// pool: after a 7B teacher was done with and its buffers freed, the training that followed in
    /// the same process still found ~190 MB fewer free. The stream is waited for first, so frees
    /// still queued on it count.
    #[allow(unsafe_code)]
    pub fn trim_driver_pool(&self) {
        let _ = self.stream().synchronize();
        if !self.ctx.has_async_alloc() {
            return;
        }
        // SAFETY: `cu_device` is this context's device, as the driver gave it; its default pool
        // is the one `cuMemAllocAsync` on the default stream allocates from, and trimming it
        // frees only memory no allocation holds.
        unsafe {
            if let Ok(pool) = cudarc::driver::result::device::get_default_mem_pool(self.ctx.cu_device()) {
                let _ = cudarc::driver::result::mem_pool::trim_to(pool, 0);
            }
        }
    }

    /// `len` elements of the device memory at `base`, from element `at`, as a slice that must never
    /// be freed: a [`crate::backend::View`]'s storage, released by `leak` (its `Buffer` is marked
    /// an alias).
    #[allow(unsafe_code)]
    pub(crate) fn alias<T>(&self, base: cudarc::driver::sys::CUdeviceptr, at: usize, len: usize) -> CudaSlice<T> {
        let offset = (at * std::mem::size_of::<T>()) as u64;
        // SAFETY: the caller checked `at + len` within the parent buffer at `base` and holds a
        // borrow of it for the alias's life; the alias is never freed (its `Buffer` leaks it), so
        // the parent's allocation is freed once, by the parent.
        unsafe { self.stream().upgrade_device_ptr(base + offset, len) }
    }

    /// The stream this thread's launches go on: the device's one stream, or, while this thread
    /// holds a [`Self::graph_begin`] capture, the capture stream (other threads keep the device's
    /// stream meanwhile: their work runs, and is not swallowed into the graph).
    #[must_use]
    pub fn stream(&self) -> &Arc<CudaStream> {
        if self.capturing() { &self.capture } else { &self.stream }
    }

    /// Whether a [`Self::graph_begin`] capture is open: the stream's work is being recorded, not
    /// run.
    pub(crate) fn capturing(&self) -> bool {
        CAPTURING.get() == std::ptr::from_ref(self).addr()
    }

    /// A host-to-device copy refused inside a capture: the graph would read the host's words
    /// when it runs, after the borrow that held them has ended.
    fn uncaptured(&self) -> Result<(), Error> {
        if self.capturing() { Err(Error::Device) } else { Ok(()) }
    }

    /// Start recording the stream's work into a graph (relaxed mode: allocations stay legal).
    ///
    /// # Errors
    /// [`Error::Device`] if the driver refuses.
    #[allow(unsafe_code)]
    pub(crate) fn graph_begin(&self) -> Result<(), Error> {
        self.ctx.bind_to_thread().map_err(dev)?;
        // SAFETY: the capture stream, bound above; only this thread enqueues on it, one capture
        // at a time (`Backend::graph_step` checks).
        unsafe {
            cudarc::driver::result::stream::begin_capture(
                self.capture.cu_stream(),
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            )
        }
        .map_err(dev)?;
        CAPTURING.set(std::ptr::from_ref(self).addr());
        Ok(())
    }

    /// Close the capture [`Self::graph_begin`] opened and, when `run`, launch it: the kept
    /// instance updated in place with the new graph's parameters where its nodes match (a
    /// decode's steps differ only in arguments: positions, lengths, buffers), else a new
    /// instance. Each capture runs once, its launches in their order on the stream: the same
    /// kernels with the same arguments, so the same bits.
    ///
    /// # Errors
    /// [`Error::Device`] if the capture, the instantiation or the launch is refused.
    #[allow(unsafe_code)]
    pub(crate) fn graph_end(&self, run: bool) -> Result<(), Error> {
        use cudarc::driver::{result::graph, sys};
        /// The captured graph, destroyed when done with (an instance keeps what it needs).
        struct Captured(sys::CUgraph);
        impl Drop for Captured {
            fn drop(&mut self) {
                // SAFETY: the graph `cuStreamEndCapture` gave, destroyed once.
                let _ = unsafe { graph::destroy(self.0) };
            }
        }
        CAPTURING.set(0);
        self.ctx.bind_to_thread().map_err(dev)?;
        // SAFETY: the stream the capture was begun on.
        let g = unsafe { cudarc::driver::result::stream::end_capture(self.capture.cu_stream()) }.map_err(dev)?;
        if g.is_null() {
            return if run { Err(Error::Device) } else { Ok(()) };
        }
        let g = Captured(g);
        if !run {
            return Ok(());
        }
        let mut kept = self.graph.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let updated = kept.as_ref().is_some_and(|e| {
            let mut info = std::mem::MaybeUninit::<sys::CUgraphExecUpdateResultInfo>::zeroed();
            // SAFETY: a live instance and graph of this context; `info` is written by the call.
            let r = unsafe { sys::cuGraphExecUpdate_v2(e.0, g.0, info.as_mut_ptr()) };
            r == sys::CUresult::CUDA_SUCCESS
        });
        if updated {
            GRAPH_COUNTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            *kept = None;
            let mut e = std::mem::MaybeUninit::uninit();
            // SAFETY: a complete captured graph of this context; `e` is written on success.
            unsafe { sys::cuGraphInstantiateWithFlags(e.as_mut_ptr(), g.0, 0) }.result().map_err(dev)?;
            // SAFETY: written by the successful call above.
            *kept = Some(GraphExec(unsafe { e.assume_init() }));
            GRAPH_COUNTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let e = kept.as_ref().ok_or(Error::Device)?;
        // SAFETY: a live instance, launched on the device's stream: after every launch before the
        // capture, as its launches would have run.
        unsafe { graph::launch(e.0, self.stream.cu_stream()) }.map_err(dev)
    }

    /// `n` words allocated outside any capture (`cuMemAlloc`): inside one, the stream-ordered
    /// allocation would be the graph's own memory, not usable once the graph is done.
    #[allow(unsafe_code)]
    fn alloc_beside_capture<E: DeviceRepr>(&self, n: usize) -> Result<CudaSlice<E>, Error> {
        // SAFETY: a fresh allocation of `n` words, handed to one slice that frees it once.
        unsafe {
            let p = cudarc::driver::result::malloc_sync(n * std::mem::size_of::<E>()).map_err(dev)?;
            Ok(self.stream.upgrade_device_ptr(p, n))
        }
    }

    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    fn launch<E: DeviceRepr>(
        &self,
        func: &Kernel,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &CudaSlice<E>,
        w: &CudaSlice<E>,
        eps: f32,
        y: &mut CudaSlice<E>,
        rstd: &mut CudaSlice<f32>,
        bytes: u64,
    ) -> Result<(), Error> {
        validate_forward(rows, cols, x.len(), w.len(), y.len(), rstd.len())?;
        let cols_u32 = u32::try_from(cols).map_err(|_| Error::Geometry)?;
        if rows > MAX_GRID_X {
            return Err(Error::Geometry);
        }
        let rows_u32 = u32::try_from(rows).map_err(|_| Error::Geometry)?;
        let variant_u32 = variant as u32;
        let cfg = LaunchConfig { grid_dim: (rows_u32, 1, 1), block_dim: (LANES, 1, 1), shared_mem_bytes: 0 };
        let mut launch = Launch::new(self.stream(), func);
        launch.arg(x).arg(w).arg(y).arg(rstd).arg(&rows_u32).arg(&cols_u32).arg(&eps).arg(&variant_u32);
        // SAFETY: both modules' entries `rms_norm_forward_{f32,bf16}(x, w, y, rstd, rows, cols,
        // eps, variant)` take exactly these eight arguments in this order and these types
        // (ptx/src/lib.rs and nvvm/kernel/src/lib.rs are the single sources of the signature);
        // `validate_forward` proved every slice long enough for `rows` blocks of `cols` columns;
        // block `i` touches only row `i`.
        unsafe { launch.launch(cfg) }.map_err(dev)?;
        RMS_NORM_FORWARD.record(self.lowering, rows as u64, (rows * cols) as u64, bytes);
        Ok(())
    }

    /// `RMSNorm` forward, `f32`, on **device** memory — zero-copy. `x`,`y`: `rows * cols`;
    /// `w`: `cols`; `rstd`: `rows`. Launch geometry: `rows` blocks × one warp.
    ///
    /// # Errors
    /// Shape errors from [`validate_forward`]; [`Error::Geometry`] if `cols` exceeds `u32` or
    /// `rows` exceeds the grid; [`Error::Device`] if the launch is refused.
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    pub fn rms_norm_forward_f32(
        &self,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        eps: f32,
        y: &mut CudaSlice<f32>,
        rstd: &mut CudaSlice<f32>,
    ) -> Result<(), Error> {
        self.launch(&self.f32_entry, variant, rows, cols, x, w, eps, y, rstd, traffic::<f32>(rows, cols))
    }

    /// `RMSNorm` forward, `bf16`, on **device** memory — zero-copy. The `bf16` buffers are
    /// their raw `u16` bits (`Bf16` is `#[repr(transparent)]`); `rstd` stays `f32`.
    ///
    /// # Errors
    /// As [`Device::rms_norm_forward_f32`].
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    pub fn rms_norm_forward_bf16(
        &self,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &CudaSlice<u16>,
        w: &CudaSlice<u16>,
        eps: f32,
        y: &mut CudaSlice<u16>,
        rstd: &mut CudaSlice<f32>,
    ) -> Result<(), Error> {
        self.launch(&self.bf16_entry, variant, rows, cols, x, w, eps, y, rstd, traffic::<Bf16>(rows, cols))
    }

    /// `RMSNorm` forward, `f32`, on **host** slices: upload, launch, download, synchronise.
    /// This is the priced path (four copies); use [`Device::rms_norm_forward_f32`] when the
    /// data is already on the device.
    ///
    /// # Errors
    /// As [`Device::rms_norm_forward_f32`], plus [`Error::Device`] on a failed copy.
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    pub fn rms_norm_forward_f32_host(
        &self,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[f32],
        w: &[f32],
        eps: f32,
        y: &mut [f32],
        rstd: &mut [f32],
    ) -> Result<(), Error> {
        validate_forward(rows, cols, x.len(), w.len(), y.len(), rstd.len())?;
        let dx = self.stream().clone_htod(x).map_err(dev)?;
        let dw = self.stream().clone_htod(w).map_err(dev)?;
        let mut dy = self.stream().alloc_zeros::<f32>(rows * cols).map_err(dev)?;
        let mut dr = self.stream().alloc_zeros::<f32>(rows).map_err(dev)?;
        self.rms_norm_forward_f32(variant, rows, cols, &dx, &dw, eps, &mut dy, &mut dr)?;
        self.stream().memcpy_dtoh(&dy, y).map_err(dev)?;
        self.stream().memcpy_dtoh(&dr, rstd).map_err(dev)?;
        self.stream().synchronize().map_err(dev)
    }

    /// `RMSNorm` forward, `bf16`, on **host** slices — the priced path, plus a bit-cast to
    /// `u16` on each side.
    ///
    /// # Errors
    /// As [`Device::rms_norm_forward_f32_host`].
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    pub fn rms_norm_forward_bf16_host(
        &self,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[Bf16],
        w: &[Bf16],
        eps: f32,
        y: &mut [Bf16],
        rstd: &mut [f32],
    ) -> Result<(), Error> {
        validate_forward(rows, cols, x.len(), w.len(), y.len(), rstd.len())?;
        let xb: Vec<u16> = x.iter().map(|b| b.to_bits()).collect();
        let wb: Vec<u16> = w.iter().map(|b| b.to_bits()).collect();
        let dx = self.stream().clone_htod(&xb).map_err(dev)?;
        let dw = self.stream().clone_htod(&wb).map_err(dev)?;
        let mut dy = self.stream().alloc_zeros::<u16>(rows * cols).map_err(dev)?;
        let mut dr = self.stream().alloc_zeros::<f32>(rows).map_err(dev)?;
        self.rms_norm_forward_bf16(variant, rows, cols, &dx, &dw, eps, &mut dy, &mut dr)?;
        let yb = self.stream().clone_dtoh(&dy).map_err(dev)?;
        for (dst, bits) in y.iter_mut().zip(yb) {
            *dst = Bf16::from_bits(bits);
        }
        self.stream().memcpy_dtoh(&dr, rstd).map_err(dev)?;
        self.stream().synchronize().map_err(dev)
    }

    /// The tensor-core GEMM for an `m × n` output and its warp tile, if this device runs it.
    pub(crate) fn tc_function(&self, m: usize, n: usize) -> Option<(&Kernel, (usize, usize))> {
        let i = if m <= 8 {
            2
        } else if m <= 16 {
            1
        } else if n <= 16 {
            3
        } else {
            0
        };
        self.tc.as_ref().map(|(_, f)| (&f[i], GEMM_TC[i].1))
    }

    /// The [`GEMM_TC_LAY`] entry and its warp tile for an `m × n × k` product in `layout`, and the
    /// arrival counters.
    pub(crate) fn tc_lay_function(
        &self,
        layout: TcLayout,
        m: usize,
        n: usize,
        k: usize,
    ) -> Option<(&Kernel, (usize, usize), &CudaSlice<u32>)> {
        // The narrow `nn` / `tn` entries take the 16-wide `R`-contiguous operand's width as a
        // constant (the `LoRA` rank): exactly 16, else the wide entry, which takes any width.
        let i = match layout {
            TcLayout::Nt if n <= 16 => 5,
            TcLayout::Nt if k <= 64 => 6,
            TcLayout::Nt => return None,
            TcLayout::Nn if n == 16 => 0,
            TcLayout::Nn => 1,
            TcLayout::Tn if m == 16 => 2,
            TcLayout::Tn if n == 16 => 3,
            TcLayout::Tn => 4,
        };
        self.tc_lay.as_ref().and_then(|(f, counts)| Some((f[i].as_ref()?, GEMM_TC_LAY[i].1, counts)))
    }

    /// The [`ATTN_TC`] forward for head dimension `d` (64 or 128), when the module has it.
    pub(crate) fn tc_attn(&self, d: usize) -> Option<&Kernel> {
        let i = attn_dim(d)?;
        self.tc_attn[i].as_ref()
    }

    /// The shared-memory forward for head dimension `d` (`attn_tc_fwds_*`), when the module has it.
    pub(crate) fn tc_attn_s(&self, d: usize) -> Option<&Kernel> {
        if d == 96 {
            return self.tc_attn[14].as_ref();
        }
        let i = attn_dim(d)?;
        self.tc_attn[6 + i].as_ref()
    }

    /// The cache extension's attention entry for head dimension `d` (`attn_tc_fwdx_*`), when the
    /// module has it.
    pub(crate) fn tc_attn_x(&self, d: usize) -> Option<&Kernel> {
        if d == 96 {
            return self.tc_attn[15].as_ref();
        }
        let i = attn_dim(d)?;
        self.tc_attn[12 + i].as_ref()
    }

    /// The windowed attention for head dimension 256 (`attn_tc_fwdx_d256`), when the module has it.
    pub(crate) fn tc_attn_window(&self) -> Option<&Kernel> {
        self.tc_attn[16].as_ref()
    }

    /// `gemm_tc_bf16_tail` and its warp tile, when the module has it.
    pub(crate) fn tc_tail(&self) -> Option<(&Kernel, (usize, usize))> {
        self.tc_tail.as_ref().map(|f| (f, GEMM_TC[0].1))
    }

    /// `gemm_tc_bf16_split`, its warp tile and the per-tile arrival words (shared with the layout
    /// entries: each tile's last block leaves its word zero), when the module has them.
    pub(crate) fn tc_split(&self) -> Option<(&Kernel, (usize, usize), &CudaSlice<u32>)> {
        match (&self.tc_split, &self.tc_lay) {
            (Some(f), Some((_, counts))) => Some((f, GEMM_TC[0].1, counts)),
            _ => None,
        }
    }

    /// `gemm_tc_bf16_blk` and the per-tile arrival words (shared, as [`Self::tc_split`]'s).
    pub(crate) fn tc_blk(&self, kn: bool) -> Option<(&Kernel, &CudaSlice<u32>)> {
        match (if kn { &self.tc_blk_nn } else { &self.tc_blk }, &self.tc_lay) {
            (Some(f), Some((_, counts))) => Some((f, counts)),
            _ => None,
        }
    }

    /// `gemm_tc_bf16_blk_nn_w64_ab` and the arrival words (128 threads), when the module has them.
    pub(crate) fn tc_blk_ab(&self) -> Option<(&Kernel, &CudaSlice<u32>)> {
        match (&self.tc_blk_ab, &self.tc_lay) {
            (Some(f), Some((_, counts))) => Some((f, counts)),
            _ => None,
        }
    }

    /// Fast mode's `f16` loss-head entry `i` (0 the logits, 1 the `dX`, 2 the cast) and the arrival
    /// words, when the module has them.
    pub(crate) fn tc_h16(&self, i: usize) -> Option<(&Kernel, &CudaSlice<u32>)> {
        match (self.tc_h16.get(i).and_then(Option::as_ref), &self.tc_lay) {
            (Some(f), Some((_, counts))) => Some((f, counts)),
            _ => None,
        }
    }

    /// [`HALF_TC`]'s entry `i` (128 threads) and the arrival words, when the module has them.
    pub(crate) fn tc_half(&self, i: usize) -> Option<(&Kernel, &CudaSlice<u32>)> {
        self.tc_half[i].as_ref().zip(self.tc_lay.as_ref().map(|(_, counts)| counts))
    }

    /// Whether the `Q4_K` and `Q6_K` expansions are here (they store `f16` on request).
    pub(crate) fn dq_half_ready(&self) -> bool {
        self.tc_kq4().is_some() && self.tc_kq6().is_some()
    }

    /// The block-tiled entries on four 64 x 64 warps (128 threads), when the module has them.
    pub(crate) fn tc_blk64(&self, kn: bool) -> Option<(&Kernel, &CudaSlice<u32>)> {
        match (&self.tc_blk64[usize::from(kn)], &self.tc_lay) {
            (Some(f), Some((_, counts))) => Some((f, counts)),
            _ => None,
        }
    }

    /// `gemm_tc_bf16_blk_w64m` (128 threads), when the module has it.
    pub(crate) fn tc_blk_w64m(&self) -> Option<&Kernel> {
        self.tc_blk_w64m.as_ref()
    }

    /// `gemm_tc_bf16_blk_w64m_g3` and the arrival words (128 threads), when the module has them.
    pub(crate) fn tc_blk_g3(&self) -> Option<(&Kernel, &CudaSlice<u32>)> {
        match (&self.tc_blk_g3, &self.tc_lay) {
            (Some(f), Some((_, counts))) => Some((f, counts)),
            _ => None,
        }
    }

    /// Streaming multiprocessors on the device.
    pub(crate) fn sms(&self) -> usize {
        self.sms
    }

    /// `gemm_tc_q4_tail` and its block tile (four 64 x 32 warp tiles stacked along `M`; 128
    /// threads), when the module has it.
    pub(crate) fn tc_q4(&self) -> Option<(&Kernel, (usize, usize))> {
        self.tc_q4.as_ref().map(|f| (f, (256, 32)))
    }

    /// `gemm_tc_q4_tail_r128` (the same tile, 128 registers: four blocks an SM).
    pub(crate) fn tc_q4_r128(&self) -> Option<&Kernel> {
        self.tc_q4_r128.as_ref()
    }

    /// `gemm_tc_t2_tail` (`BitNet`'s ternary forward, [`Self::tc_q4`]'s tile), when the module
    /// has it.
    pub(crate) fn tc_t2(&self) -> Option<(&Kernel, (usize, usize))> {
        self.tc_util[26].as_ref().map(|f| (f, (256, 32)))
    }

    /// [`Self::tc_t2`]'s 192- and 128-row block tiles (`gemm_tc_t2_tail_m3`, `_m2`), when the
    /// module has them.
    pub(crate) fn tc_t2_rows(&self) -> [Option<(&Kernel, (usize, usize))>; 2] {
        [self.tc_util[28].as_ref().map(|f| (f, (192, 32))), self.tc_util[29].as_ref().map(|f| (f, (128, 32)))]
    }

    /// `gemv_t2_lora_bf16` (`BitNet`'s ternary decode-step projection), when the module has it.
    pub(crate) fn tc_gemv_t2(&self) -> Option<&Kernel> {
        self.tc_util[32].as_ref()
    }

    /// `gemv_t2_x3` (up to three ternary decode projections of one input in one launch), when the
    /// module has it.
    pub(crate) fn tc_gemv_t2_x3(&self) -> Option<&Kernel> {
        self.tc_util[35].as_ref()
    }

    /// `argmax_bf16_wide` (greedy decoding's next token over the whole GPU), when the module has it.
    pub(crate) fn tc_argmax_wide(&self) -> Option<&Kernel> {
        self.tc_util[36].as_ref()
    }

    /// A head's scores left as the `f32` sums they are, when the module has every entry of them.
    pub(crate) fn tc_scores(&self) -> Option<Scores<'_>> {
        let f = |i: usize| self.tc_util[i].as_ref();
        Some(Scores {
            argmax: f(114)?,
            dense: f(115)?,
            dense_rows: f(116)?,
            q6: f(117)?,
            q6_many: [f(118)?, f(119)?, f(120)?],
        })
    }

    /// A tied word table read from its `Q6_K` blocks: `head_q8_prepare_kq6`, `head_q8_verify_kq6`,
    /// `head_kq6_mr2_f32` and `embed_kq6`, when the module has all four.
    pub(crate) fn tc_table_kq6(&self) -> Option<[&Kernel; 4]> {
        let f = |i: usize| self.tc_util[132 + i].as_ref();
        Some([f(0)?, f(1)?, f(2)?, f(3)?])
    }

    /// `embed_kq4` (an untied word table's rows from its `Q4_K` blocks), when the module has it.
    pub(crate) fn tc_embed_kq4(&self) -> Option<&Kernel> {
        self.tc_util[136].as_ref()
    }

    /// `embed_u16` (the embedding lookup a 16-byte vector a thread), when the module has it.
    pub(crate) fn tc_embed(&self) -> Option<&Kernel> {
        self.tc_util[37].as_ref()
    }

    /// `gemv_t2_norm` (the ternary GEMV with its row's norm in the last block), when the module
    /// has it.
    pub(crate) fn tc_gemv_t2_norm(&self) -> Option<&Kernel> {
        self.tc_util[38].as_ref()
    }

    /// `head_q8_prepare`, `head_q8_screen` and `head_q8_verify` (greedy decoding's head screened
    /// by an `int8` copy, then its survivors recomputed), when the module has all three.
    pub(crate) fn tc_head_q8(&self) -> Option<(&Kernel, &Kernel, &Kernel)> {
        Some((self.tc_util[40].as_ref()?, self.tc_util[41].as_ref()?, self.tc_util[42].as_ref()?))
    }

    /// [`Self::tc_head_q8`]'s screen and verify for many tokens: `head_q8_screen_m8` (up to 8 tokens
    /// a launch) and `head_q8_verify_m`, when the module has them.
    /// The head screen for up to 16 tokens on the tensor cores (`head_q8_screen_tc16`), when the
    /// module has it.
    pub(crate) fn tc_head_q8_tc16(&self) -> Option<&Kernel> {
        self.tc_util[111].as_ref()
    }

    pub(crate) fn tc_head_q8_m(&self) -> Option<(&Kernel, &Kernel)> {
        self.tc_util[107].as_ref().zip(self.tc_util[108].as_ref())
    }

    /// The fused epilogues' arrival counter: one word, zero between launches (each launch's last
    /// block zeroes it), used by one launch at a time (the stream orders them).
    pub(crate) fn arrivals(&self) -> &CudaSlice<u32> {
        &self.arrivals
    }

    /// `scatter_u16`, when the module has it.
    pub(crate) fn tc_scatter(&self) -> Option<&Kernel> {
        self.tc_util[0].as_ref()
    }

    /// The `argmax_bf16` entry, when the module has it.
    pub(crate) fn tc_argmax(&self) -> Option<&Kernel> {
        self.tc_util[2].as_ref()
    }

    /// The `gemv_q4_swiglu` entry, when the module has it.
    pub(crate) fn tc_gemv_swiglu(&self) -> Option<&Kernel> {
        self.tc_util[13].as_ref()
    }

    /// The `moe_q4_swiglu` and `moe_q4_down` entries, when the module has them.
    pub(crate) fn tc_moe_q4(&self) -> Option<(&Kernel, &Kernel)> {
        self.tc_util[15].as_ref().zip(self.tc_util[16].as_ref())
    }

    /// The `gemm_tc_q4_moe` entry and its 64- and 128-row twins, when the module has them.
    pub(crate) fn tc_q4_moe(&self) -> Option<[&Kernel; 3]> {
        Some([self.tc_util[20].as_ref()?, self.tc_util[22].as_ref()?, self.tc_util[24].as_ref()?])
    }

    /// The `router_logits` entry, when the module has it.
    pub(crate) fn tc_router(&self) -> Option<&Kernel> {
        self.tc_util[17].as_ref()
    }

    /// The `moe_combine_bf16` entry, when the module has it.
    pub(crate) fn tc_moe_combine(&self) -> Option<&Kernel> {
        self.tc_util[14].as_ref()
    }

    /// The `dq_nested_batch` entry, when the module has it.
    pub(crate) fn tc_nested_batch(&self) -> Option<&Kernel> {
        self.tc_util[12].as_ref()
    }

    /// The `attn_decode_bf16` entry, when the module has it.
    pub(crate) fn tc_decode(&self) -> Option<&Kernel> {
        self.tc_util[3].as_ref()
    }

    /// One decode step's attention for several sessions of heads `d` wide: `attn_decode_multi_bf16`,
    /// or its padded twin where [`Self::decode_entry`] takes the padded entry; `None` for a width
    /// neither runs or a module without them.
    pub(crate) fn decode_multi_entry(&self, d: usize) -> Option<&Kernel> {
        if d == 0 || d > 128 || !d.is_multiple_of(8) {
            return None;
        }
        self.tc_util[if 32_usize.is_multiple_of(d / 8) { 79 } else { 127 }].as_ref()
    }

    /// The `rope_tc_rows` entry (a decode step's rope, each row at its session's position).
    pub(crate) fn tc_rope_rows(&self) -> Option<&Kernel> {
        self.tc_util[80].as_ref()
    }

    /// The `kv_store_rows` entry (a decode step's keys and values into their sessions' caches).
    pub(crate) fn tc_kv_store_rows(&self) -> Option<&Kernel> {
        self.tc_util[81].as_ref()
    }

    /// The batch-invariant tensor-core decode products of `kind` for up to 8 and 16 tokens
    /// (`gemv_kq{4,5,6,8}_tc{8,16}`), when the module has them.
    pub(crate) fn tc_kq_tc(&self, kind: TcKind) -> Option<[&Kernel; 2]> {
        let at = match kind {
            TcKind::Q4 => 99,
            TcKind::Q5 => 121,
            TcKind::Q6 => 101,
            TcKind::Q8 => 128,
        };
        Some([self.tc_util[at].as_ref()?, self.tc_util[at + 1].as_ref()?])
    }

    /// The 16-token products of `kind` on 256 threads, a half of the block for each 8 tokens
    /// (`gemv_kq{4,5,6,8}_tc16w`, `_g3`), when the module has them.
    pub(crate) fn tc_kq_split(&self, kind: TcKind) -> Option<[&Kernel; 2]> {
        let at = match kind {
            TcKind::Q4 => 109,
            TcKind::Q5 => 125,
            TcKind::Q6 => 112,
            // Its products for 8 and 16 tokens are already split (`tc_kq_tc`).
            TcKind::Q8 => return None,
        };
        Some([self.tc_util[at].as_ref()?, self.tc_util[at + 1].as_ref()?])
    }

    /// [`Self::tc_kq_tc`] for up to three weights of one input in one launch
    /// (`gemv_kq{4,5,6,8}_tc{8,16}_g3`).
    pub(crate) fn tc_kq_tc_g3(&self, kind: TcKind) -> Option<[&Kernel; 2]> {
        let at = match kind {
            TcKind::Q4 => 103,
            TcKind::Q5 => 123,
            TcKind::Q6 => 105,
            TcKind::Q8 => 130,
        };
        Some([self.tc_util[at].as_ref()?, self.tc_util[at + 1].as_ref()?])
    }

    /// The `bf16` product of up to 16 tokens with `r` rows a warp (2 or 4: `gemv_bf16_mr{r}`), when
    /// the module has it.
    pub(crate) fn tc_gemv_mr(&self, r: usize) -> Option<&Kernel> {
        match r {
            2 => self.tc_util[97].as_ref(),
            4 => self.tc_util[98].as_ref(),
            _ => None,
        }
    }

    /// The many-token `Q4_K` (`six` false: `r` 1, 2 or 4) or `Q6_K` (`r` 2 or 4) products with `r`
    /// rows a warp for 4, 8 and 16 tokens (`gemv_kq{4,6}_m{4,8,16}r{r}`), when the module has them.
    pub(crate) fn tc_kq_mr(&self, six: bool, r: usize) -> Option<[&Kernel; 3]> {
        let at = match (six, r) {
            (false, 1) => 82,
            (false, 2) => 85,
            (false, 4) => 88,
            (true, 2) => 91,
            (true, 4) => 94,
            _ => return None,
        };
        Some([self.tc_util[at].as_ref()?, self.tc_util[at + 1].as_ref()?, self.tc_util[at + 2].as_ref()?])
    }

    /// The `attn_decode_d256_bf16` entry (heads up to 256 wide: Gemma 3), when the module has it.
    pub(crate) fn tc_decode_wide(&self) -> Option<&Kernel> {
        self.tc_util[71].as_ref()
    }

    /// The decode attention entry for heads `d` wide: `attn_decode_bf16` where `d / 8` divides 32
    /// and `d <= 128`, its wide twin up to 256 (Gemma 3), the padded one for another multiple of 8
    /// up to 128 (Phi-3.5's 96); `None` for any other width.
    pub(crate) fn decode_entry(&self, d: usize) -> Option<&Kernel> {
        if d == 0 || !d.is_multiple_of(8) {
            return None;
        }
        match (d <= 128, 32_usize.is_multiple_of(d / 8)) {
            (true, true) => self.tc_decode(),
            (false, true) if d <= 256 => self.tc_decode_wide(),
            (true, false) => self.tc_decode_pad(),
            _ => None,
        }
    }

    /// The `attn_decode_pad_bf16` entry (a head whose `d / 8` is not a power of two: Phi-3.5's
    /// 96), when the module has it.
    pub(crate) fn tc_decode_pad(&self) -> Option<&Kernel> {
        self.tc_util[72].as_ref()
    }

    /// The tensor-core products reading `Q5_K` (`five`) or `Q8_0` codes in place, each with the
    /// rows of `A` a block it takes (`gemm_tc_kq5` / `gemm_tc_kq8`, then their `_m2` and `_m1`
    /// twins), when the module has them.
    pub(crate) fn tc_kq_more_gemm(&self, five: bool) -> Option<[(&Kernel, usize); 3]> {
        let at = if five { 73 } else { 76 };
        Some([
            (self.tc_util[at].as_ref()?, 256),
            (self.tc_util[at + 1].as_ref()?, 128),
            (self.tc_util[at + 2].as_ref()?, 64),
        ])
    }

    /// The `gemv_bf16` entry, when the module has it.
    pub(crate) fn tc_gemv(&self) -> Option<&Kernel> {
        self.tc_util[4].as_ref()
    }

    /// The `Q4_K` entries `(dq_kq4_bf16, gemv_kq4_bf16, gemv_kq4_x3, gemv_kq4_swiglu)`, when the
    /// module has them.
    pub(crate) fn tc_kq4(&self) -> Option<[&Kernel; 4]> {
        Some([
            self.tc_util[43].as_ref()?,
            self.tc_util[44].as_ref()?,
            self.tc_util[45].as_ref()?,
            self.tc_util[46].as_ref()?,
        ])
    }

    /// The many-token `Q4_K` (`six` false) or `Q6_K` products for 4, 8 and 16 tokens, when the
    /// module has them.
    pub(crate) fn tc_kq_m(&self, six: bool) -> Option<[&Kernel; 3]> {
        let at = if six { 52 } else { 49 };
        Some([self.tc_util[at].as_ref()?, self.tc_util[at + 1].as_ref()?, self.tc_util[at + 2].as_ref()?])
    }

    /// The tensor-core `Q4_K` (`six` false) or `Q6_K` products with the rows of `A` each takes a
    /// block (256, 128, 64), when the module has them.
    pub(crate) fn tc_kq_gemm(&self, six: bool) -> Option<[(&Kernel, usize); 3]> {
        let at = if six { 58 } else { 55 };
        Some([
            (self.tc_util[at].as_ref()?, 256),
            (self.tc_util[at + 1].as_ref()?, 128),
            (self.tc_util[at + 2].as_ref()?, 64),
        ])
    }

    /// The `Q6_K` entries `(dq_kq6_bf16, gemv_kq6_bf16)`, when the module has them.
    pub(crate) fn tc_kq6(&self) -> Option<[&Kernel; 2]> {
        Some([self.tc_util[47].as_ref()?, self.tc_util[48].as_ref()?])
    }

    /// The `Q8_0` entries `(dq_kq8_bf16, gemv_kq8_bf16)`, when the module has them.
    pub(crate) fn tc_kq8(&self) -> Option<[&Kernel; 2]> {
        Some([self.tc_util[61].as_ref()?, self.tc_util[62].as_ref()?])
    }

    /// The `Q5_K` entries `(dq_kq5_bf16, gemv_kq5_bf16)`, when the module has them.
    pub(crate) fn tc_kq5(&self) -> Option<[&Kernel; 2]> {
        Some([self.tc_util[63].as_ref()?, self.tc_util[64].as_ref()?])
    }

    /// The many-token `Q8_0` (`five` false) or `Q5_K` products for 4, 8 and 16 tokens, when the
    /// module has them.
    pub(crate) fn tc_kq_more_m(&self, five: bool) -> Option<[&Kernel; 3]> {
        let at = if five { 68 } else { 65 };
        Some([self.tc_util[at].as_ref()?, self.tc_util[at + 1].as_ref()?, self.tc_util[at + 2].as_ref()?])
    }

    /// The `gemv_q4_lora_bf16` entry, when the module has it.
    pub(crate) fn tc_gemv_q4(&self) -> Option<&Kernel> {
        self.tc_util[5].as_ref()
    }

    /// The grouped GEMVs `(gemv_bf16_x3, gemv_q4_lora_x3)`, when the module has them.
    pub(crate) fn tc_gemv_x3(&self) -> Option<(&Kernel, &Kernel)> {
        self.tc_util[6].as_ref().zip(self.tc_util[7].as_ref())
    }

    /// The many-token grouped GEMVs for `m` tokens, when the module has them: `gemv_bf16_x3m`, and
    /// the narrowest 4-bit entry that holds `m` (`gemv_q4_lora_x3m4`, `…_x3m8`, `…_x3m`: their
    /// registers grow with their width, 4 / 8 / 16 accumulators a lane).
    pub(crate) fn tc_gemv_x3m(&self, m: usize) -> Option<(&Kernel, &Kernel)> {
        let q4 = match m {
            0..=4 => 10,
            5..=8 => 11,
            _ => 9,
        };
        self.tc_util[8].as_ref().zip(self.tc_util[q4].as_ref())
    }

    /// `gemm_tc_q4_group` (three groups, [`Self::tc_q4`]'s tile), when the module has it.
    pub(crate) fn tc_q4_group(&self) -> Option<&Kernel> {
        self.tc_q4_group.as_ref()
    }

    /// The [`ELEM_TC`] entry `i`, when the module has it.
    pub(crate) fn tc_elem(&self, i: usize) -> Option<&Kernel> {
        self.tc_elem[i].as_ref()
    }

    /// The per-dtype entry for `op`: `gemm_*` for the tiled GEMMs, `attn_*` for attention, else
    /// `row_*`.
    pub(crate) fn row_function(&self, dtype: &str, op: u32, cols: usize) -> &Kernel {
        let i = match dtype {
            "bf16" => 1,
            "f16" => 2,
            _ => 0,
        };
        if mylodon_core::kernel::row::is_gemm(op) {
            if let Some(small) = &self.gemm_small
                && small_k(cols)
            {
                return &small[i];
            }
            return &self.gemm[i];
        }
        if let Some(attn) = &self.attn
            && mylodon_core::kernel::row::is_attention(op)
        {
            return &attn[i];
        }
        [&self.row_f32, &self.row_bf16, &self.row_f16][i]
    }

    /// Park `src` in pinned host memory (a pooled buffer of its length, or a new one): a
    /// stream-ordered device-to-host copy the host does not wait for.
    ///
    /// # Errors
    /// [`Error::Device`] if the allocation or the copy is refused.
    #[allow(unsafe_code)]
    pub(crate) fn park<T: DeviceRepr + ValidAsZeroBits + 'static>(
        &'static self,
        src: &CudaSlice<T>,
    ) -> Result<Parked<T>, Error> {
        let n = src.len();
        let pooled = {
            let mut pool = self.pinned.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let at = pool.iter().position(|b| b.downcast_ref::<PinnedHostSlice<T>>().is_some_and(|h| h.len() == n));
            at.map(|i| pool.swap_remove(i))
        };
        #[allow(
            clippy::redundant_closure_for_method_calls,
            reason = "`Box::downcast` is ambiguous for `dyn Any + Send`"
        )]
        let mut host = match pooled.map(|b| b.downcast::<PinnedHostSlice<T>>()) {
            Some(Ok(h)) => *h,
            _ => {
                // SAFETY: the memory is uninitialised, and nothing reads it before the copy below
                // writes all `n` words: the only reader is `unpark`'s host-to-device copy, which
                // the stream orders after it (and the pinned slice's event makes any later copy
                // into it wait for that read).
                unsafe { self.ctx.alloc_pinned::<T>(n) }.map_err(dev)?
            }
        };
        self.stream().memcpy_dtoh(src, &mut host).map_err(dev)?;
        let landed = self
            .stream()
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(dev)?;
        Ok(Parked { host: Some(host), dev: self, landed })
    }

    /// Zero-length stand-ins bound to a launch's unused slots.
    pub(crate) fn dummies(&self) -> &Dummies {
        &self.dummies
    }

    /// Copy host words to a new device buffer.
    pub(crate) fn upload<E: DeviceRepr + ValidAsZeroBits>(&self, src: &[E]) -> Result<CudaSlice<E>, Error> {
        self.uncaptured()?;
        self.stream().clone_htod(src).map_err(dev)
    }

    /// `bytes` as little-endian 32-bit words on the device (the last word zero-padded): copied
    /// straight into the words' memory, where they were first rebuilt as words on the host.
    ///
    /// # Errors
    /// [`Error::Device`] if the allocation or a copy is refused.
    #[allow(unsafe_code)]
    pub(crate) fn upload_le_words(&self, bytes: &[u8]) -> Result<CudaSlice<i32>, Error> {
        self.uncaptured()?;
        let n = bytes.len().div_ceil(4);
        let mut s = self.alloc_uninit::<i32>(n.max(1))?;
        let whole = bytes.len() - bytes.len() % 4;
        if whole > 0 {
            // SAFETY: every byte pattern is a valid `i32`, so viewing the words' memory as bytes
            // to fill it is sound; the view covers `whole <= 4 n` bytes of the allocation.
            let mut view = unsafe { s.transmute_mut::<u8>(whole) }.ok_or(Error::ShapeMismatch)?;
            self.stream().memcpy_htod(&bytes[..whole], &mut view).map_err(dev)?;
        }
        if whole < bytes.len() {
            let mut last = [0u8; 4];
            last[..bytes.len() - whole].copy_from_slice(&bytes[whole..]);
            self.stream().memcpy_htod(&[i32::from_le_bytes(last)], &mut s.slice_mut(n - 1..n)).map_err(dev)?;
        }
        Ok(s)
    }

    /// `bytes` (a whole number of `D`s, little-endian) as a new device buffer of `D`: copied
    /// straight into its memory.
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] if `bytes` is not whole `D`s, [`Error::Device`] if the allocation
    /// or the copy is refused.
    #[allow(unsafe_code)]
    pub(crate) fn upload_le<D: DeviceRepr>(&self, bytes: &[u8]) -> Result<CudaSlice<D>, Error> {
        let size = std::mem::size_of::<D>();
        if size == 0 || !bytes.len().is_multiple_of(size) {
            return Err(Error::ShapeMismatch);
        }
        let mut s = self.alloc_uninit::<D>((bytes.len() / size).max(1))?;
        if !bytes.is_empty() {
            // SAFETY: the plain-data words (`u16`, `f32`, `i32`) take every byte pattern, so
            // viewing their memory as bytes to fill it is sound; the view covers exactly them.
            let mut view = unsafe { s.transmute_mut::<u8>(bytes.len()) }.ok_or(Error::ShapeMismatch)?;
            self.stream().memcpy_htod(bytes, &mut view).map_err(dev)?;
        }
        Ok(s)
    }

    /// Copy host words into an existing device buffer of at least `src.len()` words.
    pub(crate) fn write<E: DeviceRepr>(&self, dst: &mut CudaSlice<E>, src: &[E]) -> Result<(), Error> {
        self.uncaptured()?;
        self.stream().memcpy_htod(src, dst).map_err(dev)
    }

    /// A new device buffer of `n` words with **unset** contents: the stream-ordered allocation
    /// `zeros` makes, without its memset. Only for [`crate::backend::Backend::scratch`], whose
    /// caller overwrites every element before reading any.
    pub(crate) fn alloc_uninit<E: DeviceRepr>(&self, n: usize) -> Result<CudaSlice<E>, Error> {
        if self.capturing() {
            return self.alloc_beside_capture(n);
        }
        // SAFETY: `alloc` is unsafe only because the memory is unset. The buffer is handed out as
        // scratch, whose contract is that the caller overwrites every element before reading it.
        // Even a read before that is not undefined behaviour on the host: device memory reaches
        // the host only through a copy into plain-data words (`f32`, `u16`, `i32`), and every
        // bit pattern is a valid value of each.
        unsafe { self.stream().alloc::<E>(n) }.map_err(dev)
    }

    /// A new zero-filled device buffer.
    pub(crate) fn zeros<E: DeviceRepr + ValidAsZeroBits>(&self, n: usize) -> Result<CudaSlice<E>, Error> {
        if self.capturing() {
            let mut s = self.alloc_beside_capture(n)?;
            self.zero(&mut s)?;
            return Ok(s);
        }
        self.stream().alloc_zeros::<E>(n).map_err(dev)
    }

    /// Every word of `s` zero, on the stream.
    pub(crate) fn zero<E: DeviceRepr + ValidAsZeroBits>(&self, s: &mut CudaSlice<E>) -> Result<(), Error> {
        self.stream().memset_zeros(s).map_err(dev)
    }

    /// Copy the words a view covers to the host; the stream orders it after every prior launch.
    pub(crate) fn download_view<E: DeviceRepr + ValidAsZeroBits>(
        &self,
        src: &cudarc::driver::CudaView<'_, E>,
    ) -> Result<Vec<E>, Error> {
        self.stream().clone_dtoh(src).map_err(dev)
    }

    /// [`Self::download_view`] into the caller's `dst` (as long as `src`), no vector.
    pub(crate) fn download_into<E: DeviceRepr>(
        &self,
        src: &cudarc::driver::CudaView<'_, E>,
        dst: &mut [E],
    ) -> Result<(), Error> {
        self.stream().memcpy_dtoh(src, dst).map_err(dev)
    }

    /// Device-to-device copy between two views of equal length.
    pub(crate) fn copy<E: DeviceRepr>(
        &self,
        src: &cudarc::driver::CudaView<'_, E>,
        dst: &mut cudarc::driver::CudaViewMut<'_, E>,
    ) -> Result<(), Error> {
        self.stream().memcpy_dtod(src, dst).map_err(dev)
    }

    /// Wait for the stream.
    pub(crate) fn sync(&self) -> Result<(), Error> {
        self.stream().synchronize().map_err(dev)
    }

    /// The GPU time of the work `f` puts on this device's stream, between two timing events: the
    /// kernel's own time, without the host's launch and synchronisation (what a GPU profiler
    /// reports).
    pub(crate) fn gpu_time<R>(&self, f: impl FnOnce() -> R) -> Result<(R, std::time::Duration), Error> {
        let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
        let start = self.stream().record_event(timing).map_err(dev)?;
        let r = f();
        let end = self.stream().record_event(timing).map_err(dev)?;
        let ms = start.elapsed_ms(&end).map_err(dev)?;
        Ok((r, std::time::Duration::from_secs_f64(f64::from(ms) / 1000.0)))
    }
}

/// One projection of `gemv_q4_lora_x3`, passed by value: the device's `Q4Rows`, field for field
/// (`repr(C)`: five addresses, `s`, the output's address, `n`).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Q4Rows {
    pub(crate) packed: u64,
    pub(crate) absmax: u64,
    pub(crate) lut: u64,
    pub(crate) xa: u64,
    pub(crate) b: u64,
    pub(crate) s: f32,
    pub(crate) y: u64,
    pub(crate) n: u32,
}

// SAFETY: plain data (addresses and numbers), laid out as the kernel's parameter (`repr(C)` on
// both sides).
unsafe impl cudarc::driver::DeviceRepr for Q4Rows {}

/// One projection of `gemv_kq4_x3` / `gemv_kq4_swiglu`, passed by value: the device's `Kq4Rows`,
/// field for field (`repr(C)`: the blocks' address, the output's, `n`).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Kq4Rows {
    pub(crate) raw: u64,
    pub(crate) y: u64,
    pub(crate) n: u32,
}

// SAFETY: plain data (addresses and a number), laid out as the kernel's parameter (`repr(C)` on
// both sides).
unsafe impl cudarc::driver::DeviceRepr for Kq4Rows {}

/// `attn_decode_multi_bf16`'s sessions, passed by value: the device's `Multi`, field for field
/// (`repr(C)`: the `K` bases' table, the `V` bases', the lengths, by address).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct DecodeMulti {
    pub(crate) k: u64,
    pub(crate) v: u64,
    pub(crate) keys: u64,
}

// SAFETY: plain data (three addresses), laid out as the kernel's parameter (`repr(C)` on both
// sides).
unsafe impl cudarc::driver::DeviceRepr for DecodeMulti {}

/// One projection of `gemv_t2_x3`, passed by value: the device's `T2Rows`, field for field
/// (`repr(C)`: the codes' address, `scale`, two addresses, `s`, the output's address, `n`).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct T2Rows {
    pub(crate) codes: u64,
    pub(crate) scale: f32,
    pub(crate) xa: u64,
    pub(crate) b: u64,
    pub(crate) s: f32,
    pub(crate) y: u64,
    pub(crate) n: u32,
}

// SAFETY: as `Q4Rows`.
unsafe impl cudarc::driver::DeviceRepr for T2Rows {}

/// `gemv_t2_norm`'s norm, passed by value: the device's `T2Norm`, field for field (`repr(C)`: seven
/// addresses, `eps`, `alpha`, `add`). A null `q` skips the quantiser.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct T2Norm {
    pub(crate) counter: u64,
    pub(crate) res: u64,
    pub(crate) w: u64,
    pub(crate) x_out: u64,
    pub(crate) h: u64,
    pub(crate) rstd: u64,
    pub(crate) q: u64,
    pub(crate) eps: f32,
    pub(crate) alpha: f32,
    pub(crate) add: u32,
}

// SAFETY: as `Q4Rows`.
unsafe impl cudarc::driver::DeviceRepr for T2Norm {}
