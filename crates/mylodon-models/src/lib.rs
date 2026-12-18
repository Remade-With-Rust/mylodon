//! # mylodon-models
//!
//! Trainable architectures. `Llama` is the M4 model. M7 adds Mistral, Qwen2/2.5, Qwen3,
//! Gemma/2/3, Phi-3/4, Granite and Cohere behind [`FastModel`], plus the `RoPE` variants.
//!
//! Published shapes (`Llama-3.2-1B`, Gemma-2-2B, Llama-3.1-8B) are counts only. A forward
//! of those checkpoints waits on the weights, which are not in this tree.

#![forbid(unsafe_code)]

pub mod config;
pub mod hf;
pub mod qlora;

pub use config::Config;
pub use mylodon_core::Error;
