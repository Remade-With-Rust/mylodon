//! Wall time per row opcode, for finding where a training step goes. On CUDA each launch is timed
//! between two GPU timing events, so the time is the kernel's own, as a GPU profiler reports it;
//! elsewhere [`crate::backend::Backend::launch`] synchronises before and after and the time also
//! holds the launch and the synchronisation.

use std::sync::Mutex;
use std::time::Duration;

/// Row opcodes `0..SPECIAL` take their own slot (33 is the tensor-core GEMM's, reserved in
/// `row.rs`); the launches that are not row opcodes take the slots from [`SPECIAL`].
const ROW_NAMES: [&str; 54] = [
    "?",
    "rms_bwd_dx",
    "rms_bwd_dw",
    "ln_fwd",
    "ln_bwd_dx",
    "ln_bwd_dw",
    "rope",
    "rope_qk",
    "act_fwd",
    "act_bwd",
    "ce_chunk",
    "ce_combine",
    "ce_bwd",
    "gemm_nt",
    "gemm_nn",
    "gemm_tn",
    "gemm_store",
    "logits_fwd",
    "logits_bwd",
    "copy",
    "rms_fwd",
    "dq_nested",
    "dq_4bit",
    "gemv_4bit",
    "gemm_nt_addmm",
    "gemm_nn_addmm",
    "axpy",
    "embed",
    "attn_fwd",
    "attn_delta",
    "attn_bwd_dq",
    "attn_bwd_dkv",
    "transpose",
    "gemm_tc",
    "dq_4bit_t",
    "add",
    "adamw",
    "gemm_nt_fa",
    "widen",
    "embed_bwd",
    "attn_fwd_at",
    "rope_tables",
    "argmax",
    "act_quant",
    "dq_ternary",
    "dq_ternary_t",
    "dq_kq4",
    "gemv_kq4",
    "dq_kq6",
    "gemv_kq6",
    "gemv_kq4_m",
    "gemv_kq6_m",
    "attn_dec_part",
    "attn_dec_combine",
];

/// The first slot past the row opcodes.
const SPECIAL: u32 = 64;

const SLOTS: usize = SPECIAL as usize + 10;

// A new row opcode must stay under the special slots, or its time lands in one of theirs.
const _: () = assert!(mylodon_core::kernel::row::ATTN_DEC_COMBINE as usize + 1 == ROW_NAMES.len());
const _: () = assert!(ROW_NAMES.len() <= SPECIAL as usize);

/// The slot the tensor-core GEMM records into (it is not a row opcode).
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const GEMM_TC: u32 = 33;

/// The slot a decode step's dense GEMV (`gemv_bf16`) records into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const GEMV_TC: u32 = SPECIAL;

/// The slot a decode step's 4-bit GEMV (`gemv_q4_lora_bf16`) records into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const GEMV_Q4_TC: u32 = SPECIAL + 1;

/// The slot a GLM layer's batched experts (`moe_q4_swiglu`, `moe_q4_down`) record into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const MOE_Q4: u32 = SPECIAL + 2;

/// The slot a GLM layer's expert combine (`moe_combine_bf16`) records into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const MOE_COMBINE: u32 = SPECIAL + 3;

/// The slot a GLM router's logits (`router_logits`) record into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const ROUTER: u32 = SPECIAL + 4;

/// The slot `BitNet`'s fused ternary forward (`gemm_tc_t2_tail`) records into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const GEMM_T2: u32 = SPECIAL + 6;

/// The slot a decode step's ternary GEMV (`gemv_t2_lora_bf16`) records into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const GEMV_T2: u32 = SPECIAL + 8;

/// The slot the loss head's `f16` casts (`cvt_bf16_f16`) record into.
#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded by the CUDA path only"))]
pub(crate) const TO_F16: u32 = SPECIAL + 9;

static TIMES: Mutex<[(Duration, u64); SLOTS]> = Mutex::new([(Duration::ZERO, 0); SLOTS]);

/// Host-side plumbing counters, kept while profiling: zero-filled allocations, host→device
/// uploads, device→host downloads, and scratch taken from the pool (no allocation, no fill) —
/// each `(calls, bytes)` — and wall time inside them.
static PLUMBING: Mutex<[(u64, u64, Duration); 10]> = Mutex::new([(0, 0, Duration::ZERO); 10]);

/// Which plumbing counter.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Plumb {
    Alloc = 0,
    Upload = 1,
    Download = 2,
    Scratch = 3,
    Write = 4,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "only CUDA allocates unfilled"))]
    Fresh = 5,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "only CUDA stages words"))]
    Staged = 6,
    Copy = 7,
    /// A buffer parked in host memory ([`crate::backend::Backend::park`]); on CUDA a
    /// stream-ordered copy the host does not wait for.
    Park = 8,
}

pub(crate) fn plumb(kind: Plumb, bytes: usize, t: Duration) {
    let mut g = PLUMBING.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let e = &mut g[kind as usize];
    e.0 += 1;
    e.1 += bytes as u64;
    e.2 += t;
}

/// Zero-filled allocations by call site `(file, line)`: `(calls, bytes)`.
static SITES: Mutex<Vec<(&'static str, u32, u64, u64)>> = Mutex::new(Vec::new());

/// Uploads by call site `(file, line)`: `(calls, bytes)`.
static UPLOAD_SITES: Mutex<Vec<(&'static str, u32, u64, u64)>> = Mutex::new(Vec::new());

pub(crate) fn upload_site(at: &'static std::panic::Location<'static>, bytes: usize) {
    tally(&UPLOAD_SITES, at, bytes);
}

/// Copies, writes and downloads by `(kind, file, line)`: `(calls, bytes)`.
type KindSite = (&'static str, &'static str, u32, u64, u64);
static KIND_SITES: Mutex<Vec<KindSite>> = Mutex::new(Vec::new());

pub(crate) fn kind_site(kind: &'static str, at: &'static std::panic::Location<'static>, bytes: usize) {
    if !enabled() {
        return;
    }
    let mut g = KIND_SITES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (file, line) = (at.file(), at.line());
    if let Some(e) = g.iter_mut().find(|e| e.0 == kind && e.1 == file && e.2 == line) {
        e.3 += 1;
        e.4 += bytes as u64;
    } else {
        g.push((kind, file, line, 1, bytes as u64));
    }
}

pub(crate) fn alloc_site(at: &'static std::panic::Location<'static>, bytes: usize) {
    tally(&SITES, at, bytes);
}

fn tally(sites: &Mutex<Vec<(&'static str, u32, u64, u64)>>, at: &'static std::panic::Location<'static>, bytes: usize) {
    let mut g = sites.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (file, line) = (at.file(), at.line());
    if let Some(e) = g.iter_mut().find(|e| e.0 == file && e.1 == line) {
        e.2 += 1;
        e.3 += bytes as u64;
    } else {
        g.push((file, line, 1, bytes as u64));
    }
}

/// Named host-side event counts (forward passes, masters pulled, tokens sampled, …), kept while
/// profiling.
static TALLIES: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// Count `n` of the event `name` (only while profiling).
pub fn count(name: &'static str, n: u64) {
    if !enabled() {
        return;
    }
    let mut g = TALLIES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(e) = g.iter_mut().find(|e| e.0 == name) {
        e.1 += n;
    } else {
        g.push((name, n));
    }
}

/// Whether launches are being timed.
#[must_use]
pub fn enabled() -> bool {
    false
}

pub(crate) fn record(op: u32, t: Duration) {
    let i = usize::try_from(op).unwrap_or(0).min(SLOTS - 1);
    let mut g = TIMES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    g[i].0 += t;
    g[i].1 += 1;
}

/// Launches and time per `(opcode, rows, cols, p0)`: which shapes an opcode's time is made of
/// (for a GEMM the launch words carry `m`, `n` and `k`; the tensor-core path records `m, n, k`).
/// `(opcode, rows, cols, p0, launches, time)`.
type ShapeRow = (u32, usize, usize, u32, u64, Duration);
static SHAPES: Mutex<Vec<ShapeRow>> = Mutex::new(Vec::new());

#[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "recorded on the CUDA launch path only"))]
pub(crate) fn record_shape(slot: u32, rows: usize, cols: usize, p0: u32, t: Duration) {
    let mut g = SHAPES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(r) = g.iter_mut().find(|r| (r.0, r.1, r.2, r.3) == (slot, rows, cols, p0)) {
        r.4 += 1;
        r.5 += t;
    } else {
        g.push((slot, rows, cols, p0, 1, t));
    }
}

