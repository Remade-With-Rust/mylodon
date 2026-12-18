//! Generation from the GPU model: greedy, or sampled with a temperature and a nucleus (`top_p`),
//! from a seeded generator so that a sample is reproducible.
//!
//! The order a token is chosen in is transformers' (its logits processors): the penalties on the
//! raw logits (repetition, then frequency and presence), the temperature, top-k, top-p, min-p,
//! then one seeded draw. Greedy (temperature 0) takes the most likely token after the penalties.

use mylodon_core::{Bf16, Error};
use mylodon_models::qlora::{KvCache, Model};

/// How each next token is chosen.
#[derive(Clone, Copy, Debug)]
pub struct Sampling {
    /// 0 for greedy; otherwise the logits are divided by it.
    pub temperature: f32,
    /// The smallest set of most likely tokens whose probability reaches `top_p` is sampled from.
    pub top_p: f32,
    /// The generator's seed.
    pub seed: u64,
    /// Only the `top_k` most likely tokens are kept before the nucleus (0: no limit).
    pub top_k: usize,
    /// After the nucleus, only tokens at least `min_p` times as likely as the most likely are
    /// kept (0: no floor).
    pub min_p: f32,
    /// transformers' repetition penalty (1: none): a token already in the window has its logit
    /// divided by it when positive, multiplied when negative.
    pub repetition_penalty: f32,
    /// `OpenAI`'s frequency penalty (0: none): a token's logit less this times its count in the
    /// window.
    pub frequency_penalty: f32,
    /// `OpenAI`'s presence penalty (0: none): a token's logit less this once it is in the window.
    pub presence_penalty: f32,
    /// The penalties' window: the last this many tokens of the prompt and the reply (0: all).
    pub penalty_last_n: usize,
}

impl Default for Sampling {
    fn default() -> Self {
        Self::GREEDY
    }
}

impl Sampling {
    /// Greedy: the most likely token every step, no penalty.
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        penalty_last_n: 0,
    };

    /// Temperature and nucleus sampling from `seed`, with no top-k, min-p or penalty.
    #[must_use]
    pub const fn nucleus(temperature: f32, top_p: f32, seed: u64) -> Self {
        Self { temperature, top_p, seed, ..Self::GREEDY }
    }

    /// Whether the draw is greedy: a temperature of 0, below, or not a number (NaN is taken as
    /// greedy rather than as a sampler that would draw from nothing).
    #[must_use]
    #[allow(clippy::neg_cmp_op_on_partial_ord, reason = "NaN must land on the greedy side")]
    pub fn greedy(&self) -> bool {
        !(self.temperature > 0.0)
    }

    /// Whether any penalty is set (choosing a token then needs the logits and the history).
    #[must_use]
    #[allow(clippy::float_cmp, reason = "1 and 0 are the exact values that mean 'no penalty'")]
    pub fn penalised(&self) -> bool {
        self.repetition_penalty != 1.0 || self.frequency_penalty != 0.0 || self.presence_penalty != 0.0
    }
}

/// A generated token's log-probability under the model (the log-softmax of its raw logits:
/// temperature 1, no penalty or filter), and the likeliest tokens' at that step.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLogprob {
    /// The token chosen.
    pub id: u32,
    /// Its log-probability.
    pub logprob: f32,
    /// The likeliest tokens and theirs, most likely first.
    pub top: Vec<(u32, f32)>,
}

/// `logits` with `s`'s penalties applied for `history` (the prompt and the reply so far), into
/// `out`. Nothing to apply: `out` is `logits`.
fn penalise(logits: &[f32], s: &Sampling, history: &[u32], out: &mut Vec<f32>) {
    out.clear();
    out.extend_from_slice(logits);
    if !s.penalised() {
        return;
    }
    let window = match s.penalty_last_n {
        0 => history,
        n => &history[history.len().saturating_sub(n)..],
    };
    let mut counts = std::collections::HashMap::<u32, u32>::new();
    for &t in window {
        *counts.entry(t).or_default() += 1;
    }
    for (&t, &n) in &counts {
        let Some(l) = out.get_mut(t as usize) else { continue };
        if s.repetition_penalty > 0.0 && (s.repetition_penalty - 1.0).abs() > f32::EPSILON {
            *l = if *l > 0.0 { *l / s.repetition_penalty } else { *l * s.repetition_penalty };
        }
        #[expect(clippy::cast_precision_loss, reason = "a count")]
        let count = n as f32;
        *l -= s.frequency_penalty * count + s.presence_penalty;
    }
}

/// [`candidates`] into the caller's buffers: `probs` is left with the candidates at its front,
/// most likely first, unnormalised; the count is returned.
fn candidates_into(
    logits: &[f32],
    s: &Sampling,
    history: &[u32],
    probs: &mut Vec<(usize, f64)>,
    scratch: &mut Vec<f32>,
) -> usize {
    penalise(logits, s, history, scratch);
    let logits = &scratch[..];
    probs.clear();
    if s.greedy() {
        let best =
            logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        probs.push((best, 1.0));
        return 1;
    }
    weights_into(logits, s.temperature, probs);
    // Top-k, then the nucleus over what is left (its mass renormalised). Every token tied with
    // the `k`-th is kept too (transformers' `TopKLogitsWarper`): which of a tie is dropped would
    // otherwise be the token ids' order, not the model's.
    if s.top_k > 0 && s.top_k < probs.len() {
        probs.select_nth_unstable_by(s.top_k - 1, likelier);
        let floor = probs[s.top_k - 1].1;
        let mut kept = s.top_k;
        for i in s.top_k..probs.len() {
            if probs[i].1 >= floor {
                probs.swap(kept, i);
                kept += 1;
            }
        }
        probs.truncate(kept);
        probs.sort_by(likelier);
    }
    let total: f64 = probs.iter().map(|p| p.1).sum();
    let mut kept = nucleus(probs, total, f64::from(top_p_of(s))).max(1);
    // Min-p over the nucleus (sorted, so its first is its most likely).
    if s.min_p > 0.0 {
        let floor = probs[0].1 * f64::from(s.min_p.min(1.0));
        kept = probs[..kept].iter().take_while(|p| p.1 >= floor).count().max(1);
    }
    kept
}

/// `logits`' log-softmax at `id`, and the `top` likeliest tokens' (most likely first).
pub(crate) fn logprob_of(logits: &[f32], id: u32, top: usize) -> TokenLogprob {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = f64::from(peak) + logits.iter().map(|&l| f64::from(l - peak).exp()).sum::<f64>().ln();
    #[expect(clippy::cast_possible_truncation, reason = "a log-probability")]
    let lp = |l: f32| (f64::from(l) - lse) as f32;
    let mut best: Vec<(usize, f32)> = Vec::new();
    if top > 0 {
        let mut all: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        let k = top.min(all.len());
        all.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        best = all;
    }
    TokenLogprob {
        id,
        logprob: logits.get(id as usize).map_or(f32::NEG_INFINITY, |&l| lp(l)),
        top: best.into_iter().map(|(i, l)| (u32::try_from(i).unwrap_or(u32::MAX), lp(l))).collect(),
    }
}

/// A uniform `[0, 1)` from a 64-bit LCG.
fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    #[expect(clippy::cast_precision_loss, reason = "53 bits")]
    let u = (*state >> 11) as f64 / (1u64 << 53) as f64;
    u
}

/// The most likely first order of `probs`: by probability, highest first, ties by index (the
/// order a stable sort of `probs` in index order gives).
fn likelier(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

/// Every token's unnormalised probability at `temperature` (`exp((l - peak) / t)`), in id order.
fn weights_into(logits: &[f32], temperature: f32, probs: &mut Vec<(usize, f64)>) {
    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    probs.extend(logits.iter().enumerate().map(|(i, &v)| (i, f64::from((v - peak) / temperature).exp())));
}

/// `s`'s `top_p` in `[0, 1]` (NaN: 1, no nucleus).
fn top_p_of(s: &Sampling) -> f32 {
    if s.top_p.is_nan() { 1.0 } else { s.top_p.clamp(0.0, 1.0) }
}

/// The token at `target` (in `[0, total)`) along `probs` most likely first, sorting only as far
/// as the walk goes: a head of the likeliest (every value at or above the `k`-th, ties of it
/// included, so it is the sorted order's prefix) is sorted and walked, and only a walk that
/// passes its end sorts the next. Where every token is a candidate (`top_p` 1, no top-k or
/// min-p) the walk ends in the first head almost always, where sorting the whole vocabulary cost
/// ~26 ms a token on Qwen3's 151,936 (the nucleus search sorts until its mass reaches 1).
fn walk_likeliest(probs: &mut [(usize, f64)], mut target: f64) -> usize {
    let n = probs.len();
    let (mut done, mut k) = (0, 256.min(n));
    loop {
        let rest = &mut probs[done..];
        let head = if k >= n {
            rest.sort_by(likelier);
            n
        } else {
            rest.select_nth_unstable_by(k - done - 1, likelier);
            let t = rest[k - done - 1].1;
            let first = k - done;
            let mut head = first;
            for j in first..rest.len() {
                if rest[j].1.total_cmp(&t).is_ge() {
                    rest.swap(head, j);
                    head += 1;
                }
            }
            rest[..head].sort_by(likelier);
            done + head
        };
        mylodon_kernels::profile::count("sampler entries sorted", (head - done) as u64);
        for &(i, p) in &probs[done..head] {
            if target < p {
                return i;
            }
            target -= p;
        }
        if head == n {
            return probs[n - 1].0;
        }
        (done, k) = (head, (head * 4).min(n));
    }
}

/// Order the head of `probs` most likely first and return how many of them make the nucleus: the
/// fewest whose mass (each over `total`, summed in that order) reaches `top_p`, or all of them.
///
/// Only that head is sorted, not the whole vocabulary (128,256 entries a sampled token on Llama
/// 3, where a nucleus is tens): every probability at or above the `k`-th largest is moved to the
/// front and sorted, and `k` widens until the nucleus ends inside it. Every value at or above the
/// threshold is in the head, so it is the sorted order's prefix, and the nucleus and its sums are
/// the full sort's.
fn nucleus(probs: &mut [(usize, f64)], total: f64, top_p: f64) -> usize {
    let n = probs.len();
    let mut k = 256.min(n);
    loop {
        let head = if k >= n {
            probs.sort_by(likelier);
            n
        } else {
            probs.select_nth_unstable_by(k - 1, likelier);
            let t = probs[k - 1].1;
            // Ties of the threshold beyond `k` join the head (the order breaks them by index).
            let mut head = k;
            for j in k..n {
                if probs[j].1.total_cmp(&t).is_ge() {
                    probs.swap(head, j);
                    head += 1;
                }
            }
            probs[..head].sort_by(likelier);
            head
        };
        mylodon_kernels::profile::count("sampler entries sorted", head as u64);
        let mut mass = 0.0f64;
        for (kept, (_, p)) in probs[..head].iter().enumerate() {
            mass += p / total;
            if mass >= top_p {
                return kept + 1;
            }
        }
        if head == n {
            return n;
        }
        k = (k * 4).min(n);
    }
}

/// [`choose`] with the caller's buffer for the probabilities (kept across a generation's tokens:
/// 2 MB a token on Llama 3's vocabulary, allocated afresh each before).
pub(crate) fn choose_with(
    logits: &[f32],
    s: Sampling,
    state: &mut u64,
    probs: &mut Vec<(usize, f64)>,
    history: &[u32],
) -> usize {
    let mut scratch = Vec::new();
    // Every token a candidate: drawn along the likeliest without the nucleus search's sort (the
    // same walk, from the same total, as the sorted nucleus's).
    if !s.greedy() && s.top_k == 0 && (s.min_p.is_nan() || s.min_p <= 0.0) && top_p_of(&s) >= 1.0 {
        penalise(logits, &s, history, &mut scratch);
        probs.clear();
        weights_into(&scratch, s.temperature, probs);
        let total: f64 = probs.iter().map(|p| p.1).sum();
        return walk_likeliest(probs, uniform(state) * total);
    }
    let kept = candidates_into(logits, &s, history, probs, &mut scratch);
    if s.greedy() {
        return probs[0].0;
    }
    let nucleus = &probs[..kept];
    let sum: f64 = nucleus.iter().map(|p| p.1).sum();
    let mut target = uniform(state) * sum;
    for &(i, p) in nucleus {
        if target < p {
            return i;
        }
        target -= p;
    }
    nucleus[nucleus.len() - 1].0
}

/// Up to `max_new` tokens after `prompt`, stopping at (and leaving out) any of `stop`.
///
/// # Errors
/// The model's errors (a prompt longer than its positions).
pub fn generate(m: &Model<Bf16>, prompt: &[u32], max_new: usize, s: Sampling, stop: &[u32]) -> Result<Vec<u32>, Error> {
    generate_with(m, prompt, max_new, s, stop, |_| {})
}

/// [`generate`], calling `on_token` with the reply so far after each token (to stream it).
///
/// # Errors
/// As [`generate`].
pub fn generate_with(
    m: &Model<Bf16>,
    prompt: &[u32],
    max_new: usize,
    s: Sampling,
    stop: &[u32],
    on_token: impl FnMut(&[u32]),
) -> Result<Vec<u32>, Error> {
    // Each token after the first runs one position through the cache, not the whole prefix.
    let mut cache = m.kv_cache(prompt.len() + max_new)?;
    generate_cached(m, &mut cache, prompt, max_new, s, stop, on_token)
}

/// [`generate_with`] through a caller's `cache` (kept across a conversation's turns: a turn whose
/// prompt extends what the cache holds runs only its new tokens), or none.
///
/// # Errors
/// As [`generate`].
pub fn generate_cached(
    m: &Model<Bf16>,
    cache: &mut Option<KvCache<Bf16>>,
    prompt: &[u32],
    max_new: usize,
    s: Sampling,
    stop: &[u32],
    mut on_token: impl FnMut(&[u32]),
) -> Result<Vec<u32>, Error> {
    generate_cached_until(m, cache, prompt, max_new, s, stop, |so_far| {
        on_token(so_far);
        true
    })
}

/// [`generate_cached`] with a way out: `on_token` returns whether to go on, and generation ends
/// after the token it refuses (a caller's cancel, a stop string found in the text so far). The
/// cache is left as a finished reply leaves it: it holds the prompt and the tokens returned, a
/// step queued past the last one dropped.
///
/// # Errors
/// As [`generate`].
pub fn generate_cached_until(
    m: &Model<Bf16>,
    cache: &mut Option<KvCache<Bf16>>,
    prompt: &[u32],
    max_new: usize,
    s: Sampling,
    stop: &[u32],
    mut on_token: impl FnMut(&[u32]) -> bool,
) -> Result<Vec<u32>, Error> {
    if s.penalised() {
        return generate_detailed(m, cache, prompt, max_new, s, stop, None, |so_far, _| on_token(so_far))
            .map(|(out, _)| out);
    }
    let mut ids: Vec<i32> = prompt.iter().map(|&t| i32::try_from(t).unwrap_or(0)).collect();
    // Greedy through a cache: each id read one step late, the next step queued first.
    if s.greedy()
        && let Some(c) = cache.as_mut()
        && let Some(out) = greedy_lag_one(m, c, &ids, max_new, stop, &mut on_token)?
    {
        return Ok(out);
    }
    let mut state = s.seed ^ 0x5851_f42d_4c95_7f2d;
    let mut out = Vec::new();
    let (mut probs, mut logits) = (Vec::new(), Vec::new());
    for _ in 0..max_new {
        // Greedy needs only the argmax: on the device, one word back instead of the vocabulary.
        let next = match (&mut *cache, s.greedy()) {
            (Some(c), true) if out.is_empty() => m.greedy_next_cached(c, &ids)?,
            (Some(c), true) => m.greedy_next_in_reply(c, &ids)?,
            (None, true) => m.greedy_next(&ids)?,
            (Some(c), false) => {
                if out.is_empty() {
                    m.last_logits_cached_into(c, &ids, &mut logits)?;
                } else {
                    m.last_logits_in_reply(c, &ids, &mut logits)?;
                }
                u32::try_from(choose_with(&logits, s, &mut state, &mut probs, &[])).map_err(|_| Error::Geometry)?
            }
            (None, false) => u32::try_from(choose_with(&m.last_logits(&ids)?, s, &mut state, &mut probs, &[]))
                .map_err(|_| Error::Geometry)?,
        };
        if stop.contains(&next) {
            break;
        }
        out.push(next);
        mylodon_kernels::profile::count("tokens generated", 1);
        if !on_token(&out) {
            break;
        }
        ids.push(i32::try_from(next).map_err(|_| Error::Geometry)?);
    }
    Ok(out)
}

/// [`generate_cached_until`] reading the whole distribution every step: the penalties applied
/// (they need the logits and the history), and with `top_logprobs` each token's log-probability
/// and the likeliest `top_logprobs` tokens' (`Some(0)`: its own only). `on_token` is also given
/// the step's [`TokenLogprob`] when they are asked for. The same draws as the plain loop when no
/// penalty is set (the same generator, the same candidates).
///
/// # Errors
/// As [`generate`].
#[expect(clippy::too_many_arguments, reason = "the loop's inputs")]
pub fn generate_detailed(
    m: &Model<Bf16>,
    cache: &mut Option<KvCache<Bf16>>,
    prompt: &[u32],
    max_new: usize,
    s: Sampling,
    stop: &[u32],
    top_logprobs: Option<usize>,
    mut on_token: impl FnMut(&[u32], Option<&TokenLogprob>) -> bool,
) -> Result<(Vec<u32>, Vec<TokenLogprob>), Error> {
    let mut ids: Vec<i32> = prompt.iter().map(|&t| i32::try_from(t).unwrap_or(0)).collect();
    let mut history: Vec<u32> = prompt.to_vec();
    let mut state = s.seed ^ 0x5851_f42d_4c95_7f2d;
    let (mut out, mut lps) = (Vec::new(), Vec::new());
    let (mut probs, mut logits) = (Vec::new(), Vec::new());
    for _ in 0..max_new {
        match &mut *cache {
            Some(c) if out.is_empty() => m.last_logits_cached_into(c, &ids, &mut logits)?,
            Some(c) => m.last_logits_in_reply(c, &ids, &mut logits)?,
            None => logits = m.last_logits(&ids)?,
        }
        let next =
            u32::try_from(choose_with(&logits, s, &mut state, &mut probs, &history)).map_err(|_| Error::Geometry)?;
        if stop.contains(&next) {
            break;
        }
        let lp = top_logprobs.map(|k| logprob_of(&logits, next, k));
        out.push(next);
        history.push(next);
        mylodon_kernels::profile::count("tokens generated", 1);
        let go_on = on_token(&out, lp.as_ref());
        if let Some(lp) = lp {
            lps.push(lp);
        }
        if !go_on {
            break;
        }
        ids.push(i32::try_from(next).map_err(|_| Error::Geometry)?);
    }
    Ok((out, lps))
}

/// Greedy generation with each id read one step late: step `t + 1` (its input, step `t`'s id,
/// embedded from the device) is queued before step `t`'s id comes back, so the device never drains
/// between tokens and the host's launches stay a step ahead. Every step was its argmax read back
/// before the next was queued: the device idle through that copy, the host's per-token work and the
/// next step's first launches (~1.9 ms of an 8.7 ms step, nsys at 64 in / 128 out). The same
/// kernels in the same order, so the same ids; a step queued past a stop id is dropped and its
/// cache position released, so the cache holds what the step-by-step loop leaves. `None`, having
/// run nothing, where the model cannot launch a step without reading its id.
fn greedy_lag_one(
    m: &Model<Bf16>,
    c: &mut KvCache<Bf16>,
    ids: &[i32],
    max_new: usize,
    stop: &[u32],
    on_token: &mut impl FnMut(&[u32]) -> bool,
) -> Result<Option<Vec<u32>>, Error> {
    if max_new == 0 {
        return Ok(Some(Vec::new()));
    }
    let Some(mut pending) = m.greedy_launch_cached(c, ids)? else { return Ok(None) };
    let mut out = Vec::with_capacity(max_new);
    loop {
        // The next step queued before this one's id is read, unless no more are wanted.
        let more = out.len() + 1 < max_new;
        let next = if more { Some(m.greedy_launch_next(c)?.ok_or(Error::Format)?) } else { None };
        let id = pending.wait()?;
        if more {
            // The position the queued step holds is this id's.
            m.settle_pending(c, id)?;
        }
        if stop.contains(&id) {
            if more {
                m.unhold_last(c);
            }
            break;
        }
        out.push(id);
        mylodon_kernels::profile::count("tokens generated", 1);
        if !on_token(&out) {
            // Told to stop: the step queued past this token is waited out and its position
            // released, as a step queued past a stop id is.
            if let Some(p) = next {
                p.wait()?;
                m.unhold_last(c);
            }
            break;
        }
        match next {
            Some(p) => pending = p,
            None => break,
        }
    }
    Ok(Some(out))
}

