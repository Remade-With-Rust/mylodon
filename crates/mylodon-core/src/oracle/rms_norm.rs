//! ```text
//! row_var = sum(X * X) / n_cols          (fp32)
//! inv_var = rsqrt(row_var + eps)         (stored as `r`, the row's rstd, for backward)
//! Y       = X * inv_var * W              (Llama form)
//! Y       = X * inv_var * (W + 1)        (Gemma form — the weight is stored as an offset)
//! ```
//!
//! and the backward, per row, with `dY`:
//!
//! ```text
//! normed  = X * r
//! dY_W    = dY * W                       (Gemma: dY * (W + 1))
//! rowsum  = sum(dY_W * normed) / n_cols
//! dX      = r * (dY_W - normed * rowsum)
//! dW     += dY * normed                  (accumulated over rows)
//! ```
//!
//! The oracle computes all of it in **`f64`** from the `f32` values the kernels see and rounds once
//! at the end (to `f32`, then to the element type).

pub use crate::kernel::rms_norm::Variant;

