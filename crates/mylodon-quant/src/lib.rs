//! # mylodon-quant
//!
//! - `NF4` / `FP4` quantise and dequantise, with double-quant. Dequant is byte-identical to
//!   bitsandbytes in `f32`, `bf16` and `f16`; `NF4` quantise is byte-identical; `FP4` quantise
//!   differs only on exact decision ties (bitsandbytes scales by `rcp.approx`).
//! - the `*-bnb-4bit` safetensors layout, read and write ([`bnb_format`]).
//! - blockwise 8-bit quant on the dynamic maps, and the 8-bit `AdamW` state layout.
//! - `LLM.int8()` row-wise quant, dequant, the `i32` matmul and its dequant.
//!
//! These are the host reference bodies. The device kernels (`dequantize_4bit`, `gemv_4bit`,
//! `matmul_lora` on every lowering) are one body each in `mylodon-core::kernel::quant`.

#![forbid(unsafe_code)]

mod block;
pub mod bnb_format;
mod codebook;
mod quant4;

pub use block::{NESTED_BLOCKSIZE, dequantize_block, dynamic_code, dynamic_map, nearest_code, quantize_block};
pub use codebook::{FP4, FP4_STORED, NF4, QuantType, fp4_index, nf4_index, nf4_index_count, stored_code};
pub use quant4::{ComputeDtype, DoubleQuant, QuantState, expand_absmax, quantize_4bit};

pub use mylodon_core::Error;
