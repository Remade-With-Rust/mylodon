//! A warp-tiled GEMM: one lane group computes a `TM × TN` tile of outputs, its lanes striding
//! the reduction and meeting in `reduce_sum` (`Isa::add` / `Isa::total`) once per output.
//! `f32` accumulation, one rounding to the storage type — what `F.linear` in `bf16` does on
//! cuBLAS.
//!
//! **Every output is summed in exactly the order of the one-output-per-group GEMM this replaced**
//! (lane `l` owns the terms `k ≡ l (mod lanes)`, then the butterfly), so the tile changes speed
//! and nothing else: each operand element a lane loads now feeds `TN` (or `TM`) products
//! instead of one. No tensor cores; the `mma.sync` GEMM is M1b's and replaces this body under
//! the same layouts.
//!
//! ```text
//! nt       C[m,n] = r(Σ_k A[m,k] · B[n,k] + bias[n])       X · Wᵀ   (logits, projections)
//! nt_addmm C[m,n] = r(α · Σ_k A[m,k] · B[n,k] + C[m,n])    LoRA's addmm_
//! nn       C[m,n] = r(Σ_k A[m,k] · B[k,n])                 G · W    (dX)
//! nn_addmm C[m,n] = r(α · Σ_k A[m,k] · B[k,n] + C[m,n])
//! tn       C[m,n] += Σ_k A[k,m] · B[k,n]       (f32)       Gᵀ · X   (dW, accumulated over chunks)
//! ```
//!
//! `index` is the tile: `index = (m / TM) · ceil(N / TN) + n / TN`; launch [`tiles`] groups.

#![allow(clippy::many_single_char_names, reason = "the names are the maths: e, g, h, f, x, w, a, b, c")]

use crate::isa::WARP;

/// Output rows per tile.
pub const TM: usize = 4;
/// Output columns per tile. (rustc-NVPTX ran 4 × 4 until its `tile_sums` was forced inline: left
/// to itself it outlined the `dX` instance, and the call took the entry to 168 registers.)
pub const TN: usize = 8;

// The tile loops are unrolled in the source: every array index below is then a constant,
// so the accumulators stay in registers on every row. LLVM would unroll them itself; rust-gpu
// does not, and a dynamically indexed accumulator array lands in local memory on the driver.
const _: () = assert!(TM <= 16 && TN <= 16 && WARP == 32, "each_i! / each_q! unroll to 16; each_slot! spells out WARP");

/// Lane groups to launch for an `m × n × k` product: [`WARP`] outputs per group when
/// `k ≤ WARP` (one lane each — see `small_sum`), else [`tiles`].
#[must_use]
pub const fn groups(m: usize, n: usize, k: usize) -> usize {
    groups_with(m, n, k, TM, TN, SMALL_OUTS)
}

/// [`groups`] for a row built with a `tm × tn` tile and `outs` [`SMALL_OUTS`].
#[must_use]
pub const fn groups_with(m: usize, n: usize, k: usize, tm: usize, tn: usize, outs: usize) -> usize {
    if k <= WARP { (m * n).div_ceil(WARP * outs) } else { m.div_ceil(tm) * n.div_ceil(tn) }
}

/// Outputs per lane in a `k ≤ WARP` group: a group is `WARP · SMALL_OUTS` consecutive outputs,
/// lanes `WARP` apart (so each store is still one coalesced run). One output per lane made
/// every 32 outputs pay a whole block's prologue and a division. 8 on rustc-NVPTX (the
/// `small-outs` feature), 1 elsewhere: NVVM compiles this path into its main GEMM entry, which
/// spilled at 8. The outputs and their bits are the same at any count.
#[cfg(feature = "small-outs")]
pub const SMALL_OUTS: usize = 8;
/// See the `small-outs-4` feature (NVVM).
#[cfg(all(feature = "small-outs-4", not(feature = "small-outs")))]
pub const SMALL_OUTS: usize = 4;
/// See the `small-outs` feature.
#[cfg(not(any(feature = "small-outs", feature = "small-outs-4")))]
pub const SMALL_OUTS: usize = 1;

