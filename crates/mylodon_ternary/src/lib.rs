//! # `mylodon_ternary`
//!
//! The format of ternary (`BitNet` b1.58) model weights, remade in Rust from Microsoft's
//! `BitNet` (bitnet.cpp, a llama.cpp fork) and transformers' `BitNet` integration:
//!
//! - [`quant`]: the weight quantiser (absmean, to −1 / 0 / +1 and one scale a tensor) and the
//!   activation quantiser (per token, to 8 bits);
//! - [`i2s`]: `I2_S`, the 2-bit packing bitnet.cpp's `GGUF` files hold the weights in;
//! - [`gguf`]: the `GGUF` tensor types involved and a strict reader;
//! - [`kernel`]: the integer products (2-bit weights × 8-bit activations), scalar. They are
//!   the definition: every faster kernel (SIMD, GPU) is checked against them with `assert_eq!`,
//!   which integer arithmetic allows and float arithmetic does not.
//!
//! No dependencies and no `unsafe`: `mylodon` trains and exports with it, and an inference
//! engine can be built on it.
//!
//! ## What was read from the reference, and where it disagrees with itself
//!
//! - **The layout on disk is the published file's and the reading side's** ([`i2s`]). The
//!   reference's writers do not agree with it or each other: `quantize_i2_s` exists in three
//!   layouts by build flag (`src/ggml-bitnet-mad.cpp`) and a fourth, plain one in the fork's
//!   `ggml-cpu/quants.c`. Its reader (`dequantize_row_i2_s`), its kernels and the file Microsoft
//!   ships all use the one here; unpacking and repacking that file reproduces its bytes.
//! - **The 28 bytes after a tensor's scale are uninitialised memory** in the reference (they
//!   differ from tensor to tensor in the published file). Written as zeros here: no writer can
//!   reproduce them, and no reader uses them.
//! - **Code 3 is not a weight.** The reference's reader maps it to 0 and its kernels to +2;
//!   `i2s::unpack` refuses it.
//! - **The published `GGUF` is not the `bf16` checkpoint's ternary model.** 0.6–1.2 % of a
//!   tensor's weights differ, every one at the single `bf16` value beside the rounding
//!   threshold: the file was made from masters of higher precision. An adapter trained on one
//!   base must be shipped with that base, not the other.
//! - **bitnet.cpp rounds activations half away from zero** (`roundf`) with no floor on the
//!   scale; transformers rounds ties to even with a `1e-5` floor. [`quant::act_quant`] is
//!   transformers' rule, the one a model is trained with here; the two differ only on an exact
//!   tie.

#![forbid(unsafe_code)]

pub mod gguf;
pub mod i2s;
pub mod quant;

/// What can be wrong with a tensor or a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A length that does not follow from the shape, or a shape `I2_S` does not take (a row
    /// that is not a multiple of [`i2s::BLOCK`] weights).
    Shape,
    /// A 2-bit code that is not a weight (3), or a weight that is not −1, 0 or +1.
    Code,
    /// A `GGUF` file that is not one: its magic, its version, a field that runs off the end,
    /// a type this reader does not know, text that is not UTF-8.
    Format,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Shape => "a length or shape the ternary format does not take",
            Self::Code => "a value that is not a ternary weight",
            Self::Format => "not a GGUF file this reader takes",
        })
    }
}

impl std::error::Error for Error {}
