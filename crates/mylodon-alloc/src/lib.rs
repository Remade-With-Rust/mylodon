//! mylodon-alloc — the allocator seam.
//!
//! Deliverable crates (and only deliverables) declare:
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOC: mylodon_alloc::HouseAllocator = mylodon_alloc::house_allocator();
//! ```
//!
//! Libraries never touch this crate and never depend on `rusty_alloc-api` directly — the pin to the
//! house allocator lives here, once, so swapping it is a one-line change for every deliverable at
//! once. The GPU side of the project never sees an allocator at all: `mylodon-core` is `no_std`.

#![forbid(unsafe_code)]

/// The house allocator — `rusty_alloc`, the pure-Rust mimalloc remake.
pub use rusty_alloc_api::RustyAlloc as HouseAllocator;

/// Construct the allocator for a `#[global_allocator]` static.
#[must_use]
pub const fn house_allocator() -> HouseAllocator {
    rusty_alloc_api::RustyAlloc
}
