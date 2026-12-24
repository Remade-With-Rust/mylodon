//! The state is described by raw parts ([`Quant4`]) so this crate does not depend on
//! `mylodon-quant` (the formats crate sits above it).

#![allow(clippy::many_single_char_names, reason = "the formulas' names: x, q, a, b, s, w")]

use mylodon_core::Error;
use mylodon_core::kernel::quant4::TILE;
use mylodon_core::kernel::row::{DQ_4BIT, DQ_NESTED, GEMV_4BIT};

use crate::backend::{Backend, Buffer, RowArgs, RowOp};
use crate::census::{DEQUANTIZE_4BIT, GEMV_4BIT as GEMV_CENSUS};
use crate::wave1::Wave;

/// A double-quant absmax: 8-bit codes on a 256-entry map, one `f32` absmax per nested block,
/// and the offset added back.
#[derive(Debug, Clone, Copy)]
pub struct Nested<'a> {
    /// One code per outer block.
    pub codes: &'a [u8],
    /// One absmax per `blocksize` codes.
    pub absmax: &'a [f32],
    /// The 256-entry map.
    pub code: &'a [f32],
    /// Added after the nested dequant.
    pub offset: f32,
    /// Codes per nested absmax (256).
    pub blocksize: usize,
}

/// The per-block scales of a 4-bit tensor.
#[derive(Debug, Clone, Copy)]
pub enum Absmax<'a> {
    /// One `f32` per block.
    Plain(&'a [f32]),
    /// Double-quant.
    Nested(Nested<'a>),
}

/// A 4-bit tensor on the host, as raw parts.
#[derive(Debug, Clone, Copy)]
pub struct Quant4<'a> {
    /// Packed nibbles, high nibble first, `numel.div_ceil(2)` bytes.
    pub packed: &'a [u8],
    /// The block scales.
    pub absmax: Absmax<'a>,
    /// The 16-entry dequant table (`NF4`, or `FP4` with `-0.0` at index 8).
    pub lut: &'a [f32; 16],
    /// Elements per block.
    pub blocksize: usize,
    /// Element count.
    pub numel: usize,
}

/// A 4-bit tensor on a backend: packed words, the expanded `f32` absmax, the table.
pub struct Quant4Buffers {
    packed: Buffer<i32>,
    /// Shared with a load's [`Tables`] while its expansion is pending ([`finish`]).
    absmax: std::sync::Arc<Buffer<f32>>,
    lut: std::sync::Arc<Buffer<f32>>,
    blocksize: usize,
    numel: usize,
    /// Every dequantised value is finite (bounded at upload from the scales and the table), so
    /// the dequant launches may round without the NaN case (`Element::from_f32_finite`).
    finite: bool,
}

impl Quant4Buffers {
    /// The device state as the fused 4-bit GEMM reads it: packed nibbles, the expanded absmax,
    /// the 16-entry table, the blocksize, and whether every value is finite.
    #[cfg_attr(not(feature = "cuda"), expect(dead_code, reason = "read by the CUDA backend only"))]
    pub(crate) fn parts(&self) -> (&Buffer<i32>, &Buffer<f32>, &Buffer<f32>, usize, bool) {
        (&self.packed, &*self.absmax, &self.lut, self.blocksize, self.finite)
    }

    /// Elements in the tensor.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Bytes this state holds on the device.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.packed.bytes() + self.absmax.bytes() + self.lut.bytes()
    }
}

/// Bytes as little-endian `i32` words (the last word zero-padded).
#[must_use]
pub fn words(bytes: &[u8]) -> Vec<i32> {
    bytes.chunks(4).map(word).collect()
}

/// Up to four bytes as one little-endian `i32` word, zero-padded.
fn word(c: &[u8]) -> i32 {
    let mut w = [0u8; 4];
    w[..c.len()].copy_from_slice(c);
    i32::from_le_bytes(w)
}

fn u32w(n: usize) -> Result<u32, Error> {
    u32::try_from(n).map_err(|_| Error::Geometry)
}

/// Small `f32` tables already on the device, one per distinct content: a model's 4-bit tensors
/// share the dequant table (NF4 / FP4) and bitsandbytes' double-quant code map, so a load
/// through one [`Tables`] uploads each once instead of once per tensor.
#[derive(Default)]
pub struct Tables {
    f32s: Vec<(Vec<u32>, std::sync::Arc<Buffer<f32>>)>,
    /// Double-quant expansions deferred to [`finish`]: every tensor's code bytes and second-level
    /// scales, gathered for one upload each, and each tensor's job.
    nested: Option<NestedBatch>,
}

/// The double-quant expansions a load defers to one launch ([`finish`]).
#[derive(Default)]
struct NestedBatch {
    codes: Vec<i32>,
    absmax2: Vec<f32>,
    jobs: Vec<Pending>,
}

/// One deferred expansion: its output (held alive here until [`finish`]), shape, offset, code
/// map, and where its codes and scales start in the batch.
struct Pending {
    out: std::sync::Arc<Buffer<f32>>,
    n: usize,
    blocksize: usize,
    offset: f32,
    code2: std::sync::Arc<Buffer<f32>>,
    codes_at: usize,
    absmax2_at: usize,
}

/// Expand every double-quant scale [`upload_with`] deferred into `tables`: one upload of the code
/// bytes, one of the second-level scales and one launch (`dq_nested_batch`), where each tensor
/// took two uploads and a `DQ_NESTED` launch. Call it before the tensors are read.
///
/// # Errors
/// Upload and launch errors.
#[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
pub fn finish(be: &Backend, tables: &mut Tables) -> Result<(), Error> {
    let Some(batch) = tables.nested.take() else { return Ok(()) };
    if batch.jobs.is_empty() {
        return Ok(());
    }
    let (codes, absmax2) = (be.upload_scratch(&batch.codes)?, be.upload_scratch(&batch.absmax2)?);
    let jobs: Vec<crate::backend::NestedJob<'_>> = batch
        .jobs
        .iter()
        .map(|p| crate::backend::NestedJob {
            out: &p.out,
            n: p.n,
            blocksize: p.blocksize,
            offset: p.offset,
            code2: &p.code2,
            codes_at: p.codes_at,
            absmax2_at: p.absmax2_at,
        })
        .collect();
    if be.try_nested_batch(&codes, &absmax2, &jobs)? {
        crate::profile::count("nested expansions batched", jobs.len() as u64);
        Ok(())
    } else {
        Err(Error::LoweringUnavailable)
    }
}

impl Tables {
    /// Room for a load's deferred double-quant expansions: `code_words` words of code bytes and
    /// `scales` second-level scales in all, so the batch is gathered without growing (it doubled
    /// up to 16 MB on the 1B, 31 MB allocated for 15). Nothing where the batch is not used.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    pub fn reserve_nested(&mut self, be: &Backend, code_words: usize, scales: usize) {
        if be.nested_batch_ready() {
            let batch = self.nested.get_or_insert_with(NestedBatch::default);
            batch.codes.reserve(code_words);
            batch.absmax2.reserve(scales);
        }
    }

    /// `v` on the device: the buffer uploaded for the same bits before, or a new upload.
    ///
    /// # Errors
    /// Upload errors.
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "`Backend`'s size depends on the compiled lowerings")]
    fn get(&mut self, be: &Backend, v: &[f32]) -> Result<std::sync::Arc<Buffer<f32>>, Error> {
        let bits: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        if let Some((_, b)) = self.f32s.iter().find(|(k, _)| *k == bits) {
            return Ok(std::sync::Arc::clone(b));
        }
        let b = std::sync::Arc::new(be.upload(v)?);
        self.f32s.push((bits, std::sync::Arc::clone(&b)));
        Ok(b)
    }
}

/// [`upload`], its tables shared through `tables` with the other tensors of one load.
///
/// # Errors
/// As [`upload`].
pub fn upload_with<T: Wave>(be: &Backend, q: &Quant4<'_>, tables: &mut Tables) -> Result<Quant4Buffers, Error> {
    if q.numel == 0 || q.blocksize == 0 {
        return Err(Error::Empty);
    }
    if q.packed.len() != q.numel.div_ceil(2) {
        return Err(Error::ShapeMismatch);
    }
    let nblocks = q.numel.div_ceil(q.blocksize);
    let finite = bounded(q);
    let packed = be.upload_le_words(q.packed)?;
    let lut = tables.get(be, q.lut.as_slice())?;
    let absmax = match q.absmax {
        Absmax::Plain(a) => {
            if a.len() != nblocks {
                return Err(Error::ShapeMismatch);
            }
            be.upload(a)?
        }
        Absmax::Nested(n) => {
            if n.codes.len() != nblocks
                || n.blocksize == 0
                || n.absmax.len() != nblocks.div_ceil(n.blocksize)
                || n.code.len() != 256
            {
                return Err(Error::ShapeMismatch);
            }
            // Where one launch can expand every tensor's scales, this one's joins the load's batch
            // ([`finish`]): its codes and scales go up with the others', in two uploads.
            if be.nested_batch_ready() {
                let c2 = tables.get(be, n.code)?;
                let out = std::sync::Arc::new(be.scratch::<f32>(nblocks)?);
                let batch = tables.nested.get_or_insert_with(NestedBatch::default);
                let (codes_at, absmax2_at) = (batch.codes.len(), batch.absmax2.len());
                // Widened straight into the batch (a temporary vector a tensor before).
                batch.codes.extend(n.codes.chunks(4).map(word));
                batch.absmax2.extend_from_slice(n.absmax);
                batch.jobs.push(Pending {
                    out: std::sync::Arc::clone(&out),
                    n: nblocks,
                    blocksize: n.blocksize,
                    offset: n.offset,
                    code2: c2,
                    codes_at,
                    absmax2_at,
                });
                return Ok(Quant4Buffers { packed, absmax: out, lut, blocksize: q.blocksize, numel: q.numel, finite });
            }
            let codes = be.upload(&words(n.codes))?;
            let (a2, c2) = (be.upload(n.absmax)?, tables.get(be, n.code)?);
            // Every block's absmax is written by the expansion, so no zero fill (on CUDA a pool miss
            // is allocated unfilled).
            let mut out = be.scratch::<f32>(nblocks)?;
            // p1 = 0: the body's anti-contraction word (see `kernel::quant4::dequant_nested`).
            let op = RowOp { p0: u32w(n.blocksize)?, p1: 0, p2: n.offset, ..RowOp::new(DQ_NESTED, nblocks, 1) };
            be.launch::<T>(
                nblocks.div_ceil(TILE),
                op,
                RowArgs { ia: Some(&codes), fa: Some(&a2), fb: Some(&*c2), fc: Some(&mut out), ..RowArgs::default() },
            )?;
            out
        }
    };
    Ok(Quant4Buffers {
        packed,
        absmax: std::sync::Arc::new(absmax),
        lut,
        blocksize: q.blocksize,
        numel: q.numel,
        finite,
    })
}

/// Whether every value `lut[v] · absmax[b]` of `q` is finite, from a conservative bound in
/// `f64`: every table entry and scale finite, and `max|lut| · max|absmax|` well inside `f32`'s
/// range. A nested (double-quant) scale is `code2[c] · absmax2[j] + offset`, bounded the same
/// way from its parts. When this is `false` the dequant keeps the NaN case.
fn bounded(q: &Quant4<'_>) -> bool {
    let peak = |v: &[f32]| -> Option<f64> {
        v.iter().try_fold(0.0f64, |m, &x| x.is_finite().then(|| m.max(f64::from(x.abs()))))
    };
    let Some(lut) = peak(q.lut) else { return false };
    let scale = match q.absmax {
        Absmax::Plain(a) => peak(a),
        Absmax::Nested(n) => match (peak(n.code), peak(n.absmax)) {
            (Some(c), Some(a)) if n.offset.is_finite() => Some(c * a + f64::from(n.offset.abs())),
            _ => None,
        },
    };
    // Half of f32::MAX leaves room for the rounding of every product and sum on the way.
    scale.is_some_and(|s| lut * s < f64::from(f32::MAX) / 2.0)
}

/// `dequantize_4bit` into `out` (`numel` elements of `T`), on the device.
///
/// # Errors
/// Shape errors, launch errors.
pub fn dequantize_4bit_on<T: Wave>(be: &Backend, q: &Quant4Buffers, out: &mut Buffer<T>) -> Result<(), Error> {
    if out.len() != q.numel {
        return Err(Error::ShapeMismatch);
    }
    let op = RowOp { p0: u32w(q.blocksize)?, p1: u32::from(q.finite), ..RowOp::new(DQ_4BIT, q.numel, 1) };
    be.launch(
        q.numel.div_ceil(TILE),
        op,
        RowArgs { ia: Some(&q.packed), fa: Some(&*q.absmax), fb: Some(&*q.lut), d: Some(out), ..RowArgs::default() },
    )?;
    let n = q.numel as u64;
    DEQUANTIZE_4BIT.record(be.lowering(), 1, n, (q.bytes() + q.numel * <T as mylodon_core::Element>::BYTES) as u64);
    Ok(())
}

/// `gemv_4bit`: `y = W · x` with `W` the 4-bit `[rows, cols]` tensor, dequantised on the fly.
///
/// # Errors
/// Shape errors, launch errors.
pub fn gemv_4bit_on<T: Wave>(
    be: &Backend,
    q: &Quant4Buffers,
    rows: usize,
    cols: usize,
    x: &Buffer<T>,
    y: &mut Buffer<T>,
) -> Result<(), Error> {
    if rows.checked_mul(cols) != Some(q.numel) || x.len() != cols || y.len() != rows {
        return Err(Error::ShapeMismatch);
    }
    let op = RowOp { p0: u32w(q.blocksize)?, ..RowOp::new(GEMV_4BIT, rows, cols) };
    be.launch(
        rows,
        op,
        RowArgs {
            a: Some(x),
            ia: Some(&q.packed),
            fa: Some(&*q.absmax),
            fb: Some(&*q.lut),
            d: Some(y),
            ..RowArgs::default()
        },
    )?;
    let t = <T as mylodon_core::Element>::BYTES;
    GEMV_CENSUS.record(be.lowering(), rows as u64, q.numel as u64, (q.bytes() + (rows + cols) * t) as u64);
    Ok(())
}

