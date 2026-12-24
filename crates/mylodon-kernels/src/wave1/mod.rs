//! M2 ops — every dense kernel, written once over [`Backend`] buffers.
//!
//! Each op has a device form (`*_on`: a [`Backend`] and its [`Buffer`]s — zero-copy, every
//! intermediate stays on the device) and a host-slice form (upload, the device form, download)
//! for tests, the CLI and the CPU training toys. Both forms validate shapes before the first
//! launch; the host forms also validate label and position values, which the device forms take
//! as given (a bad index reaches a bounds check in the body, which traps).

#![allow(clippy::many_single_char_names)]
#![allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "`Backend`'s size depends on the compiled lowerings; the ops take it by reference on every build"
)]

use mylodon_core::kernel::activation::Gate;
use mylodon_core::kernel::rms_norm::Variant;
use mylodon_core::kernel::row::{ACT_FWD, RMS_FWD, ROPE};
pub use mylodon_core::oracle::rope::RopeShape;
use mylodon_core::{Bf16, Element, Error, F16};

use crate::Lowering;
use crate::backend::{Backend, Buffer, RowArgs, RowOp, Word};
use crate::census::{ACT_QUANT, GEGLU_APPROX_BACKWARD, GEGLU_APPROX_FORWARD, GEGLU_EXACT_BACKWARD, GEGLU_EXACT_FORWARD, KernelCensus, RELU2_BACKWARD, RELU2_FORWARD, ROPE_APPLY, SWIGLU_BACKWARD, SWIGLU_FORWARD};

/// The storage types every lowering has a row entry for (`bf16` on SPIR-V is refused at launch).
pub trait Wave: Element + Word {}
impl Wave for f32 {}
impl Wave for Bf16 {}
impl Wave for F16 {}

fn n_elems(rows: usize, cols: usize) -> Result<usize, Error> {
    if rows == 0 || cols == 0 {
        return Err(Error::Empty);
    }
    rows.checked_mul(cols).ok_or(Error::Geometry)
}

fn same(lens: &[(usize, usize)]) -> Result<(), Error> {
    if lens.iter().all(|&(got, want)| got == want) { Ok(()) } else { Err(Error::ShapeMismatch) }
}

fn record(census: &KernelCensus, be: &Backend, rows: usize, elements: usize, bytes: usize) {
    census.record(be.lowering(), rows as u64, elements as u64, bytes as u64);
}

// ------------------------------------------------------------------------------ RMSNorm

/// `RMSNorm` forward on the device, any storage type, through the row entry's `RMS_FWD` opcode
/// (the same body as M1's dedicated `rms_norm_forward_*` entries).
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature")]
pub fn rms_forward_on<T: Wave>(
    be: &Backend,
    variant: Variant,
    rows: usize,
    cols: usize,
    x: &Buffer<T>,
    w: &Buffer<T>,
    eps: f32,
    y: &mut Buffer<T>,
    rstd: &mut Buffer<f32>,
) -> Result<(), Error> {
    rms_quant_forward_on(be, variant, rows, cols, x, w, eps, y, rstd, None)
}

/// [`rms_forward_on`], and with `q`, `BitNet`'s activation quantiser of `y` into it: the bits of
/// [`act_quant_on`] on `y`, in the norm's launch where fast mode's kernel runs (else the two
/// launches as they were).
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "the norm's operands, then the quantiser's output")]
pub fn rms_quant_forward_on<T: Wave>(
    be: &Backend,
    variant: Variant,
    rows: usize,
    cols: usize,
    x: &Buffer<T>,
    w: &Buffer<T>,
    eps: f32,
    y: &mut Buffer<T>,
    rstd: &mut Buffer<f32>,
    mut q: Option<&mut Buffer<T>>,
) -> Result<(), Error> {
    let n = n_elems(rows, cols)?;
    same(&[(x.len(), n), (y.len(), n), (w.len(), cols), (rstd.len(), rows)])?;
    if let Some(q) = &q {
        same(&[(q.len(), n)])?;
    }
    let fused = fast_elem()
        && variant == Variant::Llama
        && be.try_rms_fwd_tc(rows, cols, eps, 1.0, x, None, w, y, rstd, q.as_deref_mut())?;
    if !fused {
        let op = RowOp { p0: variant as u32, p2: eps, ..RowOp::new(RMS_FWD, rows, cols) };
        be.launch(rows, op, RowArgs { a: Some(x), b: Some(w), d: Some(y), fc: Some(rstd), ..RowArgs::default() })?;
    }
    record(&crate::census::RMS_NORM_FORWARD, be, rows, n, (2 * n + cols) * <T as Word>::BYTES + rows * 4);
    quant_after(be, rows, cols, y, q, fused)
}

/// The quantiser's output where the norm's launch did not write it ([`act_quant_on`]), and its
/// census either way.
fn quant_after<T: Wave>(
    be: &Backend,
    rows: usize,
    cols: usize,
    y: &Buffer<T>,
    q: Option<&mut Buffer<T>>,
    fused: bool,
) -> Result<(), Error> {
    let Some(q) = q else { return Ok(()) };
    if fused {
        record(&ACT_QUANT, be, rows, rows * cols, rows * cols * <T as Word>::BYTES);
        Ok(())
    } else {
        act_quant_on(be, rows, cols, y, q)
    }
}

/// `add_rms_forward_on`, and with `q`, `BitNet`'s activation quantiser of `y` into it, as
/// [`rms_quant_forward_on`].
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "the add's operands, the norm's, then the quantiser's output")]
pub fn add_rms_quant_forward_on<T: Wave>(
    be: &Backend,
    variant: Variant,
    rows: usize,
    cols: usize,
    alpha: f32,
    a: &Buffer<T>,
    res: &Buffer<T>,
    w: &Buffer<T>,
    eps: f32,
    x: &mut Buffer<T>,
    y: &mut Buffer<T>,
    rstd: &mut Buffer<f32>,
    mut q: Option<&mut Buffer<T>>,
) -> Result<(), Error> {
    let n = n_elems(rows, cols)?;
    same(&[(a.len(), n), (res.len(), n), (x.len(), n), (y.len(), n), (w.len(), cols), (rstd.len(), rows)])?;
    if let Some(q) = &q {
        same(&[(q.len(), n)])?;
    }
    let fused = fast_elem()
        && variant == Variant::Llama
        && be.try_rms_fwd_tc(rows, cols, eps, alpha, a, Some((res, &mut *x)), w, y, rstd, q.as_deref_mut())?;
    if !fused {
        let op = RowOp { p0: variant as u32, p1: 1, p2: eps, p3: alpha, ..RowOp::new(RMS_FWD, rows, cols) };
        be.launch(
            rows,
            op,
            RowArgs {
                a: Some(a),
                c: Some(res),
                b: Some(w),
                e: Some(x),
                d: Some(y),
                fc: Some(rstd),
                ..RowArgs::default()
            },
        )?;
    }
    // Both bricks run, in one launch: the census counts each (the add's traffic is its own).
    crate::census::RESIDUAL_ADD.record(be.lowering(), 1, n as u64, (3 * n * <T as Word>::BYTES) as u64);
    record(&crate::census::RMS_NORM_FORWARD, be, rows, n, (2 * n + cols) * <T as Word>::BYTES + rows * 4);
    quant_after(be, rows, cols, y, q, fused)
}

// ------------------------------------------------------------------------------ LayerNorm

// ------------------------------------------------------------------------------ RoPE

/// `RoPE` on Q `[batch, seq, heads, head_dim]` and K `[batch, seq, heads_k, head_dim]` in one
/// launch: every head gets exactly `rope_on`'s arithmetic. `heads_k` must be `1..=heads`.
///
/// # Errors
/// As `rope_on`.
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
pub fn rope_pair_on<T: Wave>(
    be: &Backend,
    shape: RopeShape,
    backward: bool,
    q: &Buffer<T>,
    k: &Buffer<T>,
    cos: &Buffer<f32>,
    sin: &Buffer<f32>,
    out_q: &mut Buffer<T>,
    out_k: &mut Buffer<T>,
) -> Result<(), Error> {
    if shape.heads_k == 0 || shape.heads_k > shape.heads || shape.heads_k >= 0x1_0000 {
        return Err(Error::Geometry);
    }
    shape.check(cos.len().min(sin.len()), shape.seq)?;
    let k_len = shape.batch * shape.seq * shape.heads_k * shape.head_dim;
    same(&[(q.len(), shape.q_len()), (out_q.len(), shape.q_len()), (k.len(), k_len), (out_k.len(), k_len)])?;
    let grid = shape.batch * shape.seq * shape.heads;
    // The tensor-core rope takes the batch as rows, each at its position within its sequence.
    if !(fast_elem()
        && be.try_rope_tc(
            shape.batch * shape.seq,
            shape.seq,
            shape.heads,
            shape.heads_k,
            shape.head_dim,
            backward,
            q,
            k,
            cos,
            sin,
            out_q,
            out_k,
        )?)
    {
        let op = RowOp {
            p0: u32::try_from(shape.heads).map_err(|_| Error::Geometry)?,
            p1: u32::from(backward) | (u32::try_from(shape.heads_k).map_err(|_| Error::Geometry)? << 16),
            ..RowOp::new(ROPE, shape.seq, shape.head_dim)
        };
        be.launch(
            grid,
            op,
            RowArgs {
                a: Some(q),
                b: Some(k),
                fa: Some(cos),
                fb: Some(sin),
                d: Some(out_q),
                e: Some(out_k),
                ..RowArgs::default()
            },
        )?;
    }
    let n = shape.q_len() + k_len;
    record(&ROPE_APPLY, be, grid, n, 2 * n * <T as Word>::BYTES + shape.seq * shape.head_dim * 4);
    Ok(())
}

/// [`rope_pair_on`] for `rows` tokens at positions `pos..` of `cos` / `sin`, their rotated keys
/// written at `out_k[at..]`, on the tensor-core rope (fast mode): `Ok(false)`, having done
/// nothing, where that does not run.
///
/// # Errors
/// As [`Backend::try_rope_tc_at`].
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
pub fn rope_pair_at<T: Wave>(
    be: &Backend,
    pos: (usize, usize),
    shape: (usize, usize, usize),
    q: &Buffer<T>,
    k: &Buffer<T>,
    tables: (&Buffer<f32>, &Buffer<f32>),
    out_q: &mut Buffer<T>,
    out_k: (&mut Buffer<T>, usize),
) -> Result<bool, Error> {
    if !fast_elem() {
        return Ok(false);
    }
    be.try_rope_tc_at(pos, shape, q, k, tables, out_q, out_k)
}

/// [`rope_pair_at`] with each head of `q` and `k` first `RMSNorm`ed (Llama variant, weights `qn`,
/// `kn`, `eps`; Qwen3's `q_norm` / `k_norm`), in one launch where the backend has it (Vulkan, fast
/// mode): `Ok(false)`, having done nothing, elsewhere -- the caller runs the two norms and
/// [`rope_pair_at`].
///
/// # Errors
/// As [`Backend::try_rope_norm_at`].
#[expect(clippy::too_many_arguments, reason = "mirrors the kernel signature")]
pub fn rope_norm_at<T: Wave>(
    be: &Backend,
    pos: (usize, usize),
    shape: (usize, usize, usize),
    q: &Buffer<T>,
    k: &Buffer<T>,
    norms: (&Buffer<T>, &Buffer<T>, f32),
    tables: (&Buffer<f32>, &Buffer<f32>),
    out_q: &mut Buffer<T>,
    out_k: (&mut Buffer<T>, usize),
) -> Result<bool, Error> {
    if !fast_elem() {
        return Ok(false);
    }
    be.try_rope_norm_at(pos, shape, (q, k), norms, tables, out_q, out_k)
}

// ------------------------------------------------------------------------------ BitNet b1.58

/// `BitNet` b1.58's activation quantiser on the device, a row a token: `y = r(clamp(round(x · s),
/// -128, 127) / s)` with `s = 127 / max(max|x|, 1e-5)` (`ActQuant.forward`; its backward is
/// the identity). `x` and `y` may not alias.
///
/// # Errors
/// Shape errors, launch errors.
pub fn act_quant_on<T: Wave>(
    be: &Backend,
    rows: usize,
    cols: usize,
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<(), Error> {
    let n = n_elems(rows, cols)?;
    same(&[(x.len(), n), (y.len(), n)])?;
    let op = RowOp::new(mylodon_core::kernel::row::ACT_QUANT, rows, cols);
    be.launch(rows, op, RowArgs { a: Some(x), d: Some(y), ..RowArgs::default() })?;
    record(&ACT_QUANT, be, rows, n, 2 * n * <T as Word>::BYTES);
    Ok(())
}

// ------------------------------------------------------------------------------ SwiGLU / GeGLU

fn gate_census(kind: Gate, backward: bool) -> &'static KernelCensus {
    match (kind, backward) {
        (Gate::Swiglu, false) => &SWIGLU_FORWARD,
        (Gate::Swiglu, true) => &SWIGLU_BACKWARD,
        (Gate::GegluExact, false) => &GEGLU_EXACT_FORWARD,
        (Gate::GegluExact, true) => &GEGLU_EXACT_BACKWARD,
        (Gate::GegluApprox, false) => &GEGLU_APPROX_FORWARD,
        (Gate::GegluApprox, true) => &GEGLU_APPROX_BACKWARD,
        (Gate::Relu2, false) => &RELU2_FORWARD,
        (Gate::Relu2, true) => &RELU2_BACKWARD,
    }
}

/// The row width [`act_forward_on`] launches on Vulkan: eight elements a lane.
const ACT_SPLIT: usize = 256;

/// Gated activation forward on the device: `h = r(gate(e)) · g`.
///
/// # Errors
/// Shape errors, launch errors.
pub fn act_forward_on<T: Wave>(
    be: &Backend,
    kind: Gate,
    rows: usize,
    cols: usize,
    e: &Buffer<T>,
    g: &Buffer<T>,
    h: &mut Buffer<T>,
) -> Result<(), Error> {
    let n = n_elems(rows, cols)?;
    same(&[(e.len(), n), (g.len(), n), (h.len(), n)])?;
    if !(fast_elem() && kind == Gate::Swiglu && be.try_swiglu_tc((rows, cols), e, g, h, None)?) {
        // Element-wise, so any row width gives the same values. On Vulkan a decode step's one
        // row was one 32-lane workgroup walking every element (a 9,728-wide SwiGLU, ~0.76 ms of a
        // Qwen3-4B step's ~100): there it runs as rows of `ACT_SPLIT` where the width allows.
        let (lr, lc) = if be.lowering() == Lowering::SpirV && cols > ACT_SPLIT && n.is_multiple_of(ACT_SPLIT) {
            (n / ACT_SPLIT, ACT_SPLIT)
        } else {
            (rows, cols)
        };
        let op = RowOp { p0: kind as u32, ..RowOp::new(ACT_FWD, lr, lc) };
        be.launch(lr, op, RowArgs { a: Some(e), b: Some(g), d: Some(h), ..RowArgs::default() })?;
    }
    record(gate_census(kind, false), be, rows, n, 3 * n * <T as Word>::BYTES);
    Ok(())
}

/// `BitNet` b1.58's MLP tail: `h = relu2(e) · g` ([`act_forward_on`], `Relu2`), its sub-norm
/// `hn`, `rstd` ([`rms_forward_on`], Llama, weight `w`), and with `q` the activation quantiser of
/// `hn` ([`act_quant_on`]) -- in one launch where fast mode's kernel runs, the bits of the three
/// (each a launch of one warp a row: a decode step's 6,912-wide row in one warp on the GPU).
///
/// # Errors
/// Shape errors, launch errors.
#[expect(clippy::too_many_arguments, reason = "the shape, the gate's inputs, the norm's, three outputs")]
pub fn relu2_rms_quant_on<T: Wave>(
    be: &Backend,
    (rows, cols): (usize, usize),
    (e, g): (&Buffer<T>, &Buffer<T>),
    (w, eps): (&Buffer<T>, f32),
    h: &mut Buffer<T>,
    hn: &mut Buffer<T>,
    rstd: &mut Buffer<f32>,
    mut q: Option<&mut Buffer<T>>,
) -> Result<(), Error> {
    let n = n_elems(rows, cols)?;
    same(&[(e.len(), n), (g.len(), n), (h.len(), n), (hn.len(), n), (w.len(), cols), (rstd.len(), rows)])?;
    if let Some(q) = &q {
        same(&[(q.len(), n)])?;
    }
    if fast_elem() && be.try_relu2_rms_quant_tc((rows, cols, eps), e, g, w, h, hn, rstd, q.as_deref_mut())? {
        record(gate_census(Gate::Relu2, false), be, rows, n, 3 * n * <T as Word>::BYTES);
        record(&crate::census::RMS_NORM_FORWARD, be, rows, n, (2 * n + cols) * <T as Word>::BYTES + rows * 4);
        if q.is_some() {
            record(&ACT_QUANT, be, rows, n, n * <T as Word>::BYTES);
        }
        return Ok(());
    }
    act_forward_on(be, Gate::Relu2, rows, cols, e, g, h)?;
    rms_forward_on(be, Variant::Llama, rows, cols, h, w, eps, hn, rstd)?;
    match q {
        Some(q) => act_quant_on(be, rows, cols, hn, q),
        None => Ok(()),
    }
}

pub(crate) fn fast_elem() -> bool {
    crate::ops::tensor_cores()
}

// ------------------------------------------------------------------------------ cross-entropy

// ------------------------------------------------------------------------------ fused linear CE
