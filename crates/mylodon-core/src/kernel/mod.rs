//! What a launch and its kernel agree on: opcodes, tile sizes, block layouts and the checks made before
//! one. The kernels themselves are the compiled modules in `kernels/`.

pub mod activation;
pub mod attention;
pub mod bitnet;
pub mod gemm;
pub mod kquant;
pub mod quant4;
pub mod rms_norm;
pub mod row;

/// An output a body writes element by element: `d[i] = v`, `fc[i] += s`, and reads of the block's
/// own elements. Every GPU lowering, and the serial CPU grid, passes a `[T]`; the parallel CPU grid
/// passes a view that forms a reference to **one element** per access, so no worker ever holds a
/// reference over another block's elements. Bodies therefore take outputs as `&mut (impl ?Sized +
/// Out<T>)` and use nothing of them but indexing.
pub trait Out<T: Copy>: core::ops::IndexMut<usize, Output = T> {
    /// `self[i + k] = v[k]` for `k < N`: a run of the block's own elements in one write. The
    /// default is `N` indexed writes; a slice does one checked copy.
    #[inline]
    fn put<const N: usize>(&mut self, i: usize, v: [T; N]) {
        for (k, x) in v.into_iter().enumerate() {
            self[i + k] = x;
        }
    }

    /// Elements `[at, at + n)` for reading, as `(row, base)` to be indexed `row[base + i]` for
    /// `i < n` (an input that rides in an output slot, attention's `dO`). The default is
    /// `(self, at)`; a slice on the CUDA rows is its own row (`base = 0`), so each read is
    /// bounds-tested against `n` rather than paying an overflow-tested add and a whole-buffer
    /// bounds test per element.
    #[inline]
    fn row_of(&self, at: usize, n: usize) -> (&Self, usize) {
        let _ = n;
        (self, at)
    }
}

impl<T: Copy> Out<T> for [T] {
    #[inline]
    fn put<const N: usize>(&mut self, i: usize, v: [T; N]) {
        self[i..i + N].copy_from_slice(&v);
    }

}

