//! The vocabulary every crate of Mylodon shares: errors, the storage types (`f32`, `bf16`, `f16`), and
//! the layouts and constants its GPU kernels and their launches agree on. `no_std`, no dependencies,
//! no `unsafe`.

#![no_std]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod element;
pub mod error;
pub mod isa;
pub mod kernel;
pub mod oracle;

pub use element::{Bf16, Element, F16};
pub use error::Error;
