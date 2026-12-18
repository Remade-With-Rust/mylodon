//! # mylodon-engine
//!
//! `SFT` (on the CPU toy model, and `QLoRA` on the GPU engine: `run_gpu`), then the preference and
//! `RL` trainers: `DPO` and its loss variants, `ORPO`, `KTO`, `GRPO`, selective log-probabilities,
//! and distillation `JSD`. Reward functions are in-process. A WASM sandbox is M11. The GSM8K curve
//! is not this crate.

#![forbid(unsafe_code)]

pub mod convo;
pub mod generate;
mod load;
mod pool;
mod session;

pub use generate::TokenLogprob;
pub use pool::{Ask, Constraint, Done, Out, Pool, PoolStats, Sink, stats as pool_stats};
pub use session::{Finish, GpuSession, Parsed, Reply, ReplyOptions, ToolCall, parse_reply};

pub use load::GpuConfig;
#[doc(hidden)]
pub use load::{load_model, load_tokenizer};
pub use mylodon_core::Error;
