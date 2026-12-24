//! M4 ops over [`Backend`] buffers: the GEMM layouts as calls, the residual add, the embedding
//! gather, and flash attention forward and backward.

#![allow(clippy::many_single_char_names, reason = "the names are the maths: q, k, v, o, a, b, c")]
#![allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "`Backend`'s size depends on the compiled lowerings; the ops take it by reference on every build"
)]

use mylodon_core::kernel::attention::Params;
use mylodon_core::kernel::quant4::TILE;
use mylodon_core::kernel::row::{ADD, ATTN_FWD, EMBED, GEMM_NN_ADDMM, GEMM_NT, GEMM_NT_ADDMM};
use mylodon_core::{Element, Error};

use crate::backend::{Backend, Buffer, RowArgs, RowOp, TcLayout};
use crate::census::{ATTENTION_FORWARD, EMBEDDING, RESIDUAL_ADD};
use crate::wave1::Wave;

fn w32(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::Geometry)
}

fn want(ok: bool) -> Result<(), Error> {
    if ok { Ok(()) } else { Err(Error::ShapeMismatch) }
}

/// Fast mode's switch: 0 until first read (then from the environment), 1 off, 2 on.
static TENSOR_CORES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Fast mode: the GEMMs, the loss head, attention and the element-wise kernels on the tensor-core
/// path where the device and shape allow it (CUDA, `sm_80` and up; elsewhere every kernel falls
/// back and nothing changes).
pub fn set_tensor_cores(on: bool) {
    TENSOR_CORES.store(if on { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TcLayouts {
    /// [`tc_route`]'s rule.
    ByShape,
    /// None.
    Off,
    /// All.
    All,
}

/// The [`TcLayouts`] setting.
#[must_use]
pub fn tc_layouts() -> TcLayouts {
    static MODE: std::sync::OnceLock<TcLayouts> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| TcLayouts::ByShape)
}

/// A rank-16-shaped product: some dimension at most 16 (a `LoRA` product: `x · Aᵀ`, `xa · Bᵀ`,
/// `dY · B`, `yb · A`, `ybᵀ · x`, `dYᵀ · xa`).
#[must_use]
pub fn skinny(m: usize, n: usize, k: usize) -> bool {
    m.min(n).min(k) <= 16
}

/// Whether fast mode runs the [`skinny`] product `m × n × k` (operands in `layout`) on the tensor
/// cores. A kernel must never slow a product down, so this is the set where the layout entries
/// beat the CUDA-core GEMM on every one of three runs of `tests/lora_tc_bench.rs` (the six
/// adapter products × 256 / 1024 / 2048 tokens × 512 / 2048 / 8192-wide projections; black-honey
/// §10): `K > 16`, `m · n · k ≥ 2²³`, and `K ≥ 2048` for `nn` / `nt` (`x · Aᵀ`, `dY · B`: tall
/// and skinny with a short `K` is the CUDA cores' shape) or some dimension ≥ 2048 for `tn`
/// (`ybᵀ · x`, `dYᵀ · xa`). Worst run 0.99×, typically 0.2–0.8×. Everything else measured within
/// the ≈ 10 µs launch floor or slower on the tensor cores — `K = 16` (`yb · A`, `xa · Bᵀ`) is
/// bound by its stores, 0.93–1.32× — and stays on the CUDA cores.
#[must_use]
pub fn tc_route(layout: TcLayout, m: usize, n: usize, k: usize) -> bool {
    match tc_layouts() {
        TcLayouts::Off => false,
        TcLayouts::All => true,
        TcLayouts::ByShape => {
            k > 16
                && m.saturating_mul(n).saturating_mul(k) >= 1 << 23
                && match layout {
                    TcLayout::Tn => m.max(n).max(k) >= 2048,
                    TcLayout::Nn | TcLayout::Nt => k >= 2048,
                }
        }
    }
}

#[must_use]
pub fn tc_attention() -> bool {
    true
}

#[must_use]
pub fn tc_q4() -> bool {
    true
}

/// Whether fast mode is on.
#[must_use]
pub fn tensor_cores() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    match TENSOR_CORES.load(Relaxed) {
        0 => {
            let exact = false;
            // A racing first read resolves to the same value; an explicit setting already made wins.
            let _ = TENSOR_CORES.compare_exchange(0, if exact { 1 } else { 2 }, Relaxed, Relaxed);
            TENSOR_CORES.load(Relaxed) == 2
        }
        v => v == 2,
    }
}

/// `c = r(a · bᵀ)`: `a` `[m, k]`, `b` `[n, k]`.
///
/// # Errors
/// Shape errors, launch errors.
pub fn gemm_nt<T: Wave>(
    be: &Backend,
    m: usize,
    n: usize,
    k: usize,
    a: &Buffer<T>,
    b: &Buffer<T>,
    c: &mut Buffer<T>,
) -> Result<(), Error> {
    want(a.len() == m * k && b.len() == n * k && c.len() == m * n)?;
    if tensor_cores() && nt_on_tensor_cores(be, m, n, k, 1.0, false, a, b, c)? {
        return Ok(());
    }
    let op = RowOp { p0: w32(n)?, ..RowOp::new(GEMM_NT, m, k) };
    be.launch(be.gemm_groups(m, n, k), op, RowArgs { a: Some(a), b: Some(b), d: Some(c), ..RowArgs::default() })
}

/// Fast mode's `nt` product on the tensor cores, if it goes there: a [`skinny`] one on the layout
/// entry where [`tc_route`] says so (else `Ok(false)`, the CUDA cores), any other on `gemm`.
#[expect(clippy::too_many_arguments, reason = "a GEMM and its alpha")]
fn nt_on_tensor_cores<T: Wave>(
    be: &Backend,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    accumulate: bool,
    a: &Buffer<T>,
    b: &Buffer<T>,
    c: &mut Buffer<T>,
) -> Result<bool, Error> {
    if !skinny(m, n, k) || tc_layouts() == TcLayouts::Off {
        return be.try_gemm_tc(m, n, k, alpha, accumulate, a, b, c);
    }
    Ok(tc_route(TcLayout::Nt, m, n, k) && be.try_gemm_tc_lay(m, n, k, alpha, accumulate, TcLayout::Nt, a, b, c)?)
}

/// `c = r(a · bᵀ + scale · ta · tbᵀ)` (or `+ c` with `accumulate`): a projection and its `LoRA`
/// term, `ta` `[m, 16]` and `tb` `[n, 16]`, or with `tb_kn` `[16, n]`. In fast mode one tensor-core
/// launch writes `c` once ([`Backend::try_gemm_tc_tail`]); otherwise the product, then the rank-16
/// term added by [`gemm_nt_addmm`] / [`gemm_nn_addmm`] — the launches (and bits) the callers made
/// before.
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "a GEMM and its rank-16 term")]
pub fn gemm_nt_lora<T: Wave>(
    be: &Backend,
    m: usize,
    n: usize,
    k: usize,
    accumulate: bool,
    a: &Buffer<T>,
    b: &Buffer<T>,
    (ta, tb, tb_kn, scale): (&Buffer<T>, &Buffer<T>, bool, f32),
    c: &mut Buffer<T>,
) -> Result<(), Error> {
    let on = true;
    let rank = ta.len() / m.max(1);
    if tensor_cores()
        && on
        && rank == 16
        && ta.len() == m * 16
        && be.try_gemm_tc_tail(m, n, k, accumulate, a, b, ta, tb, tb_kn, scale, c)?
    {
        return Ok(());
    }
    if accumulate {
        gemm_nt_addmm(be, m, n, k, 1.0, a, b, c)?;
    } else {
        gemm_nt(be, m, n, k, a, b, c)?;
    }
    if tb_kn {
        gemm_nn_addmm(be, m, n, rank, scale, ta, tb, c)
    } else {
        gemm_nt_addmm(be, m, n, rank, scale, ta, tb, c)
    }
}

/// `out = c + alpha · a`, element-wise, into a new buffer: `axpy` on a copy of `c`, the same
/// bits, in one pass (the residual add).
///
/// # Errors
/// Shape errors, launch errors.
pub fn add<T: Wave>(be: &Backend, alpha: f32, a: &Buffer<T>, c: &Buffer<T>, out: &mut Buffer<T>) -> Result<(), Error> {
    want(a.len() == c.len() && out.len() == c.len())?;
    let n = out.len();
    let op = RowOp { p2: alpha, ..RowOp::new(ADD, n, 1) };
    be.launch(n.div_ceil(TILE), op, RowArgs { a: Some(a), c: Some(c), d: Some(out), ..RowArgs::default() })?;
    RESIDUAL_ADD.record(be.lowering(), 1, n as u64, (3 * n * <T as Element>::BYTES) as u64);
    Ok(())
}

/// `out[t, :] = table[ids[t], :]`. `ids` must be in `0..table.len() / hidden`; the host-slice
/// callers check, a bad id on the device is a bounds trap.
///
/// # Errors
/// Shape errors, launch errors.
pub fn embed<T: Wave>(
    be: &Backend,
    hidden: usize,
    ids: &Buffer<i32>,
    table: &Buffer<T>,
    out: &mut Buffer<T>,
) -> Result<(), Error> {
    let tokens = ids.len();
    want(hidden > 0 && table.len().is_multiple_of(hidden) && out.len() == tokens * hidden)?;
    // CUDA's 2-byte rows a 16-byte vector a thread (the same copy); the row kernel otherwise.
    if !be.try_embed(hidden, ids, table, out)? {
        be.launch(
            tokens,
            RowOp::new(EMBED, tokens, hidden),
            RowArgs { ia: Some(ids), a: Some(table), d: Some(out), ..RowArgs::default() },
        )?;
    }
    EMBEDDING.record(
        be.lowering(),
        tokens as u64,
        (tokens * hidden) as u64,
        (2 * tokens * hidden * <T as Element>::BYTES + tokens * 4) as u64,
    );
    Ok(())
}

/// An attention problem: `tokens` packed tokens, the mask and heads in [`Params`], sequence
/// boundaries in `cu_seqlens` (`None`: one sequence).
#[derive(Clone, Copy)]
pub struct Attention<'a> {
    /// Tokens in the packed buffer.
    pub tokens: usize,
    /// Heads, mask, scale, softcap.
    pub p: Params,
    /// `n_seq + 1` offsets, or `None`.
    pub cu_seqlens: Option<&'a Buffer<i32>>,
    /// With `cu_seqlens` `None`: this many sequences of `tokens / seqs` each, back to back (a
    /// padded batch); 1 for one sequence. The tensor-core attention runs them as one launch.
    pub seqs: usize,
    /// With `cu_seqlens`: the longest sequence's length, which lets the tensor-core attention
    /// run them (varlen, a padding-free pass) as one launch; 0 leaves them to the row kernels.
    pub longest: usize,
}

impl Attention<'_> {
    /// The tensor-core attention's sequences beside `seqs`: `cu_seqlens` with the longest, where
    /// both are known.
    fn varlen(&self) -> Option<(&Buffer<i32>, usize)> {
        self.cu_seqlens.filter(|_| self.longest > 0).map(|c| (c, self.longest))
    }
}

impl Attention<'_> {
    /// The offsets to bind: the caller's, or on Vulkan `[0, tokens]`. The body reads an empty
    /// offsets slot as one sequence, which is what the CPU and CUDA bind for an unused slot
    /// (length 0); on Vulkan an unused slot binds a 16-byte dummy, which the body would read as
    /// four zero offsets, so there the one sequence is uploaded.
    fn offsets(&self, be: &Backend) -> Result<Option<Buffer<i32>>, Error> {
        if self.cu_seqlens.is_some() || (self.seqs <= 1 && be.lowering() != crate::Lowering::SpirV) {
            return Ok(None);
        }
        // `seqs` equal sequences: their offsets `[0, L, 2L, …, tokens]`.
        let (n, per) = (self.seqs.max(1), self.tokens / self.seqs.max(1));
        let cu = (0..=n).map(|i| i32::try_from(i * per).map_err(|_| Error::Geometry)).collect::<Result<Vec<_>, _>>()?;
        Ok(Some(be.upload_scratch(&cu)?))
    }

    fn words(&self) -> Result<RowOp, Error> {
        let p = &self.p;
        if p.heads == 0
            || p.kv_heads == 0
            || !p.heads.is_multiple_of(p.kv_heads)
            || p.heads > 0xFFFF
            || p.kv_heads > 0xFFFF
            || p.d == 0
        {
            return Err(Error::Geometry);
        }
        Ok(RowOp {
            p0: Params::heads_word(w32(p.heads)?, w32(p.kv_heads)?),
            p1: Params::mask_word(w32(p.window)?, p.causal),
            p2: p.scale,
            p3: p.softcap,
            ..RowOp::new(ATTN_FWD, self.tokens, p.d)
        })
    }

    fn check<T: Wave>(&self, q: &Buffer<T>, k: &Buffer<T>, v: &Buffer<T>) -> Result<(), Error> {
        let p = &self.p;
        want(self.seqs >= 1 && self.tokens.is_multiple_of(self.seqs) && (self.seqs == 1 || self.cu_seqlens.is_none()))?;
        want(q.len() == self.tokens * p.heads * p.d && k.len() == self.tokens * p.kv_heads * p.d && v.len() == k.len())
    }
}

/// Flash attention forward: `out` `[tokens, heads, d]`, `lse` `[tokens · heads]`.
///
/// # Errors
/// Shape and geometry errors, launch errors.
pub fn attention_forward<T: Wave>(
    be: &Backend,
    at: &Attention<'_>,
    q: &Buffer<T>,
    k: &Buffer<T>,
    v: &Buffer<T>,
    out: &mut Buffer<T>,
    lse: &mut Buffer<f32>,
) -> Result<(), Error> {
    at.check(q, k, v)?;
    want(out.len() == q.len() && lse.len() == at.tokens * at.p.heads)?;
    let op = at.words()?;
    // Fast mode: the tensor-core flash attention, for sequences with no window or softcap.
    let p = &at.p;
    // Offsets of one sequence (`[0, tokens]`, which Vulkan binds where the others bind none): one
    // sequence to the tensor-core attention too.
    let single = be.lowering() == crate::Lowering::SpirV
        && at.longest == 0
        && at.seqs == 1
        && at.cu_seqlens.is_some_and(|c| c.len() == 2);
    // A window no shorter than the prompt hides nothing (Gemma 3's local layers, 512 or 1,024 keys). Vulkan has no
    // prompt kernel with a window; CUDA has one, and keeps its bits.
    let window = if be.lowering() == crate::Lowering::SpirV && p.window >= at.tokens { 0 } else { p.window };
    if tensor_cores()
        && tc_attention()
        && (at.cu_seqlens.is_none() || at.longest > 0 || single)
        && window == 0
        && p.softcap == 0.0
        && be.try_attn_tc_fwd(
            at.tokens,
            at.seqs,
            p.heads,
            p.kv_heads,
            p.d,
            p.scale,
            p.causal,
            if single { None } else { at.varlen() },
            q,
            k,
            v,
            out,
            lse,
        )?
    {
        let rows = at.tokens * p.heads;
        let t = <T as Element>::BYTES;
        ATTENTION_FORWARD.record(
            be.lowering(),
            rows as u64,
            q.len() as u64,
            ((2 * q.len() + 2 * k.len()) * t + rows * 4) as u64,
        );
        return Ok(());
    }
    let rows = at.tokens * at.p.heads;
    // Heads 256 wide (Gemma 3), one causal sequence, its window too.
    let wide = tensor_cores()
        && tc_attention()
        && at.cu_seqlens.is_none()
        && at.seqs == 1
        && p.causal
        && p.softcap == 0.0
        && be.try_attn_tc_window(
            (at.tokens, 0),
            (p.heads, p.kv_heads, p.d),
            (p.scale, p.window),
            q,
            (k, v),
            out,
            lse,
        )?;
    if !wide {
        if tensor_cores() {
            crate::slow::note("a prompt's attention on the exact kernel (head size {a}, window {b})", p.d, p.window);
        }
        let own = at.offsets(be)?;
        let cu = at.cu_seqlens.or(own.as_ref());
        be.launch(
            rows,
            op,
            RowArgs { a: Some(q), b: Some(k), c: Some(v), ia: cu, d: Some(out), fc: Some(lse), ..RowArgs::default() },
        )?;
    }
    let t = <T as Element>::BYTES;
    ATTENTION_FORWARD.record(
        be.lowering(),
        rows as u64,
        q.len() as u64,
        ((2 * q.len() + 2 * k.len()) * t + rows * 4) as u64,
    );
    Ok(())
}

/// `c = r(c + alpha · a · bᵀ)` in place.
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "a GEMM and its alpha")]
pub fn gemm_nt_addmm<T: Wave>(
    be: &Backend,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &Buffer<T>,
    b: &Buffer<T>,
    c: &mut Buffer<T>,
) -> Result<(), Error> {
    want(a.len() == m * k && b.len() == n * k && c.len() == m * n)?;
    if tensor_cores() && nt_on_tensor_cores(be, m, n, k, alpha, true, a, b, c)? {
        return Ok(());
    }
    let op = RowOp { p0: w32(n)?, p2: alpha, ..RowOp::new(GEMM_NT_ADDMM, m, k) };
    be.launch(be.gemm_groups(m, n, k), op, RowArgs { a: Some(a), b: Some(b), d: Some(c), ..RowArgs::default() })
}

/// `c = r(c + alpha · a · b)` in place.
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "a GEMM and its alpha")]
pub fn gemm_nn_addmm<T: Wave>(
    be: &Backend,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &Buffer<T>,
    b: &Buffer<T>,
    c: &mut Buffer<T>,
) -> Result<(), Error> {
    want(a.len() == m * k && b.len() == k * n && c.len() == m * n)?;
    if tensor_cores()
        && tc_route(TcLayout::Nn, m, n, k)
        && be.try_gemm_tc_lay(m, n, k, alpha, true, TcLayout::Nn, a, b, c)?
    {
        return Ok(());
    }
    let op = RowOp { p0: w32(n)?, p2: alpha, ..RowOp::new(GEMM_NN_ADDMM, m, k) };
    be.launch(be.gemm_groups(m, n, k), op, RowArgs { a: Some(a), b: Some(b), d: Some(c), ..RowArgs::default() })
}
