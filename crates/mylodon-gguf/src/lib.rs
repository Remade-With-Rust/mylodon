//! # mylodon-gguf
//!
//! `LoRA` merge, PEFT adapter files, sharded safetensors, a `GGUF` writer, an `Ollama` Modelfile,
//! and a disk-space check.
//!
//! Quantisation is ours. `llama-quantize` byte-identity, a live PEFT load, Hub upload, and
//! greedy-decode parity through mistral.rs are pending the rig.

#![forbid(unsafe_code)]

mod gguf;

pub use gguf::{ImportReport, import_gguf_as, import_gguf_with};
pub use mylodon_core::Error;
