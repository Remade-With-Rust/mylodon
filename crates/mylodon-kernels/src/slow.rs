//! What ran on a slower path than the engine has, and why. Every fast path here takes a list of
//! shapes and formats and steps aside for the rest, and the slower one gives the right answer: so a
//! model that falls through is slow and nothing says so (Phi-3.5's and Gemma 3's prompts ran without
//! the tensor-core attention, and `Q5_K` without the batched products, until a race showed it). Each
//! such fall calls [`note`]; [`report`] lists them.
//!
//! Counted on the slow path alone, so the fast ones pay nothing.

use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

type Falls = BTreeMap<(&'static str, usize, usize), u64>;

static FALLS: Mutex<Falls> = Mutex::new(BTreeMap::new());

/// `what` ran, `{a}` and `{b}` in it standing for the two numbers that say why (a head size, a
/// window, a width).
pub fn note(what: &'static str, a: usize, b: usize) {
    *FALLS.lock().unwrap_or_else(PoisonError::into_inner).entry((what, a, b)).or_default() += 1;
}

/// Every fall since the process started, with how often, in the order of their text.
#[must_use]
pub fn report() -> Vec<(String, u64)> {
    let g = FALLS.lock().unwrap_or_else(PoisonError::into_inner);
    g.iter().map(|(&(w, a, b), &n)| (w.replace("{a}", &a.to_string()).replace("{b}", &b.to_string()), n)).collect()
}

