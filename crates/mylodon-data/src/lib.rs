//! # mylodon-data
//!
//! Chat templates, a byte-level tokenizer, dataset standardisation and sequence packing. The full
//! Jinja corpus and the house tokenizer fork are the rig gate; the templates and tokenizer here are
//! the ones a CPU `SFT` run can render.

#![forbid(unsafe_code)]

mod chat;
mod dataset;
mod hf_tokenizer;
mod templates;

pub use chat::{ModelTemplate, RENDERS};
pub use dataset::{Encode, Message, tool_call_text};
pub use hf_tokenizer::{DECODED, ENCODED, ENCODES, HfTokenizer};
pub use mylodon_core::Error;
pub use templates::{ChatTemplate, apply, get, names};
