//! Several replies on one model at once (Mylodon's M5, continuous batching): [`Pool`] holds a KV
//! cache a slot; a reply is admitted into a free slot (its prompt prefilled alone, in the slot
//! whose cache it extends furthest), and every reply in flight then moves one token a
//! [`Pool::step`], all of them in one batched decode step ([`Model::batch_logits`]).
//!
//! **A reply's tokens are the ones it gets alone** ([`crate::GpuSession::reply_with`]): each row
//! of the batched step is that session's own step's bits, the sampling is each reply's own (its
//! seed, its penalties, its history), and its text, stop strings and finish are worked out as the
//! one-reply path works them out ([`TextState`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use mylodon_core::{Bf16, Error};
use mylodon_data::{HfTokenizer, Message};
use mylodon_models::qlora::{DecodeBatch, KvCache, Model, PendingId};

use crate::convo::Chat;
use crate::generate::{Sampling, TokenLogprob, choose_with, logprob_of};
use crate::session::{Encoder, Finish, TextState};

/// What every [`Pool`] in this process has done since it started, for an instrument: where a
/// serving run's time and tokens went.
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolStats {
    /// Replies admitted.
    pub admits: u64,
    /// Their prompts' tokens, all told.
    pub prompt_tokens: u64,
    /// Prompt tokens a slot's cache already held and kept (not computed again).
    pub reused_tokens: u64,
    /// Prompt tokens a slot's cache shared with the prompt from position 0 (what reuse could keep).
    pub shared_tokens: u64,
    /// Prompt tokens run through the model at admission.
    pub prefill_tokens: u64,
    /// Time spent prefilling at admission.
    pub prefill_ns: u64,
    /// Each admission's prefill time once for every other reply in flight, waiting on it.
    pub stall_ns: u64,
    /// Batched decode steps.
    pub steps: u64,
    /// Their rows (replies moved one token), all told.
    pub step_rows: u64,
    /// Time spent in decode steps.
    pub step_ns: u64,
}

mod counts {
    use std::sync::atomic::AtomicU64;
    pub static ADMITS: AtomicU64 = AtomicU64::new(0);
    pub static PROMPT: AtomicU64 = AtomicU64::new(0);
    pub static REUSED: AtomicU64 = AtomicU64::new(0);
    pub static SHARED: AtomicU64 = AtomicU64::new(0);
    pub static PREFILL: AtomicU64 = AtomicU64::new(0);
    pub static PREFILL_NS: AtomicU64 = AtomicU64::new(0);
    pub static STALL_NS: AtomicU64 = AtomicU64::new(0);
    pub static STEPS: AtomicU64 = AtomicU64::new(0);
    pub static ROWS: AtomicU64 = AtomicU64::new(0);
    pub static STEP_NS: AtomicU64 = AtomicU64::new(0);
}

/// [`PoolStats`] now.
#[must_use]
pub fn stats() -> PoolStats {
    use counts::{ADMITS, PREFILL, PREFILL_NS, PROMPT, REUSED, ROWS, SHARED, STALL_NS, STEP_NS, STEPS};
    let g = |c: &std::sync::atomic::AtomicU64| c.load(Ordering::Relaxed);
    PoolStats {
        admits: g(&ADMITS),
        prompt_tokens: g(&PROMPT),
        reused_tokens: g(&REUSED),
        shared_tokens: g(&SHARED),
        prefill_tokens: g(&PREFILL),
        prefill_ns: g(&PREFILL_NS),
        stall_ns: g(&STALL_NS),
        steps: g(&STEPS),
        step_rows: g(&ROWS),
        step_ns: g(&STEP_NS),
    }
}

fn add(c: &std::sync::atomic::AtomicU64, n: u64) {
    c.fetch_add(n, Ordering::Relaxed);
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

/// A reply's output constraint (Mylodon's M6): which tokens may come next.
pub trait Constraint: Send {
    /// The tokens that may come next (`allowed[id]`, one a vocabulary entry); whether a stop token
    /// may (the output complete).
    fn allowed(&mut self, allowed: &mut Vec<bool>) -> bool;
    /// `token` was taken.
    fn accept(&mut self, token: u32);
    /// Whether the next token is unconstrained (any may come, a stop token too): the reply then
    /// steps as an unconstrained one would (greedy on the device where it is greedy), its masks
    /// not formed. A constraint that holds only part of a reply ([`Constraint::accept`] moving it
    /// in and out) says so here.
    fn free(&self) -> bool {
        false
    }
}

/// What a reply asks for ([`Pool::admit`]).
pub struct Ask {
    /// The conversation, its last message the one to answer.
    pub messages: Vec<Message>,
    /// The tools offered (the text of a JSON array of function signatures) and the thinking switch.
    pub tools: Option<String>,
    /// The template's thinking switch (`None`: its default).
    pub thinking: Option<bool>,
    /// The sampling.
    pub sampling: Sampling,
    /// The most tokens to generate.
    pub max_new: usize,
    /// Strings that end the reply where they appear.
    pub stop: Vec<String>,
    /// Each token's log-probability and its `n` likeliest alternatives'.
    pub logprobs: Option<usize>,
    /// Set from another thread to end the reply at its next token.
    pub cancel: Arc<AtomicBool>,
    /// Counted up a token generated, for another thread.
    pub generated: Arc<AtomicUsize>,
    /// What the output must be (a schema's JSON, a tool call), if constrained.
    pub constraint: Option<Box<dyn Constraint>>,
}

/// What a reply sends back as it goes ([`Pool::admit`]'s sink).
pub enum Out {
    /// The next piece of its text.
    Text(String),
    /// It is complete.
    Done(Done),
    /// It could not be answered.
    Failed(String),
}

/// A finished reply.
pub struct Done {
    /// Its text (stop strings cut).
    pub text: String,
    /// Tokens in its rendered prompt.
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub tokens: usize,
    /// From admission to its first token.
    pub first_token: Duration,
    /// From the first token to the last.
    pub decode: Duration,
    /// Why it ended.
    pub finish: Finish,
    /// Its tokens' log-probabilities, when asked for.
    pub logprobs: Vec<TokenLogprob>,
}

/// Where a reply's [`Out`]s go.
pub type Sink = Box<dyn FnMut(Out) + Send>;

/// A reply in flight.
struct Turn {
    ask: Ask,
    sink: Sink,
    prompt_tokens: usize,
    max_new: usize,
    out: Vec<u32>,
    history: Vec<u32>,
    state: u64,
    probs: Vec<(usize, f64)>,
    lps: Vec<TokenLogprob>,
    text: TextState,
    started: Instant,
    first: Option<Duration>,
    allowed: Vec<bool>,
    /// This step's mask, made ahead (with the others', in parallel): whether a stop may come.
    ready: Option<bool>,
}

struct Slot {
    cache: KvCache<Bf16>,
    encoder: Encoder,
    turn: Option<Turn>,
}

/// Replies on one model, up to a slot each, stepped together.
pub struct Pool<'m> {
    model: &'m Model<Bf16>,
    tokenizer: &'m HfTokenizer,
    chat: &'m mut Chat,
    slots: Vec<Slot>,
    max_seq: usize,
    /// The batch the last step ran (its slots, in order) and its tables, while they stay the same.
    batch: Option<(Vec<usize>, DecodeBatch)>,
    logits: Vec<f32>,
    /// A reply stepping alone on the one-reply path ([`Self::step_alone`]): its slot and the id
    /// its last launched step picks, not read yet (its cache already holds its last token).
    lag: Option<(usize, PendingId)>,
}

impl<'m> Pool<'m> {
    /// `slots` slots of `max_seq` positions each on `model`, or as many as the card has room for
    /// ([`Self::slots`]), at least one.
    ///
    /// # Errors
    /// No cache at all (memory, or a model that cannot step one), as text; device errors.
    pub fn new(
        model: &'m Model<Bf16>,
        tokenizer: &'m HfTokenizer,
        chat: &'m mut Chat,
        slots: usize,
        max_seq: usize,
    ) -> Result<Self, String> {
        let mut s = Vec::with_capacity(slots);
        for i in 0..slots {
            let Some(cache) = model.kv_cache(max_seq).map_err(|e| format!("cache {i}: {e}"))? else {
                if i == 0 {
                    return Err(format!("this model cannot hold a cache of {max_seq} positions"));
                }
                break;
            };
            s.push(Slot { cache, encoder: Encoder::new(tokenizer), turn: None });
        }
        Ok(Self { model, tokenizer, chat, slots: s, max_seq, batch: None, logits: Vec::new(), lag: None })
    }

    /// One slot on `cache`, with what it holds of an earlier conversation (`None`: a new one of
    /// `max_seq` positions). [`Self::into_cache`] gives it back.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub(crate) fn of_one(
        model: &'m Model<Bf16>,
        tokenizer: &'m HfTokenizer,
        chat: &'m mut Chat,
        cache: Option<KvCache<Bf16>>,
        max_seq: usize,
    ) -> Result<Self, String> {
        let Some(cache) = cache else { return Self::new(model, tokenizer, chat, 1, max_seq) };
        let slots = vec![Slot { cache, encoder: Encoder::new(tokenizer), turn: None }];
        Ok(Self { model, tokenizer, chat, slots, max_seq, batch: None, logits: Vec::new(), lag: None })
    }

    /// The first slot's cache, for the next conversation's turn ([`crate::GpuSession::keep`]): `None`
    /// while a reply is in flight.
    #[must_use]
    pub fn into_cache(mut self) -> Option<KvCache<Bf16>> {
        if self.busy() || self.lag.is_some() || self.slots.is_empty() {
            return None;
        }
        Some(self.slots.swap_remove(0).cache)
    }

    /// How many replies it holds at once.
    #[must_use]
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Whether a slot is free for [`Self::admit`].
    #[must_use]
    pub fn has_room(&self) -> bool {
        self.slots.iter().any(|s| s.turn.is_none())
    }

    /// Whether any reply is in flight.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.slots.iter().any(|s| s.turn.is_some())
    }

    /// Admit a reply: its prompt rendered and prefilled alone in the free slot whose cache it
    /// extends furthest, its first token chosen. A reply that cannot start is failed through its
    /// sink; one that ends at its first token is done.
    pub fn admit(&mut self, ask: Ask, mut sink: Sink) {
        let started = Instant::now();
        // A reply stepping alone takes its pending token first (a failure is told to its sink).
        let _ = self.drain();
        let Some(i) = self.pick(&ask) else {
            sink(Out::Failed("no free slot".to_owned()));
            return;
        };
        match self.start(i, ask, sink, started) {
            Ok(()) => {}
            Err((mut sink, why)) => sink(Out::Failed(why)),
        }
    }

    /// The free slot whose cache shares the longest prefix with `ask`'s prompt (any free one).
    fn pick(&mut self, ask: &Ask) -> Option<usize> {
        self.chat.serve_with(ask.tools.clone(), ask.thinking);
        let text = self.chat.prompt_text(&ask.messages).ok();
        let free = (0..self.slots.len()).filter(|&i| self.slots[i].turn.is_none());
        let shared = |i: usize| -> usize {
            let Some((t, _, _)) = &self.slots[i].encoder.last else { return 0 };
            text.as_deref().map_or(0, |n| t.bytes().zip(n.bytes()).take_while(|(a, b)| a == b).count())
        };
        free.max_by_key(|&i| shared(i))
    }

    fn start(&mut self, i: usize, ask: Ask, sink: Sink, started: Instant) -> Result<(), (Sink, String)> {
        self.chat.serve_with(ask.tools.clone(), ask.thinking);
        let slot = &mut self.slots[i];
        let ids = match slot.encoder.prompt(self.tokenizer, self.chat, &ask.messages) {
            Ok(ids) => ids,
            Err(e) => return Err((sink, e)),
        };
        if ids.is_empty() {
            return Err((sink, "the model's chat template rendered an empty prompt: nothing to answer".into()));
        }
        if ids.len() >= self.max_seq {
            let why = format!(
                "the context is full: the conversation is {} tokens and the context holds {}; drop earlier turns",
                ids.len(),
                self.max_seq
            );
            return Err((sink, why));
        }
        let max_new = ask.max_new.min(self.max_seq - ids.len());
        let mut turn = Turn {
            prompt_tokens: ids.len(),
            max_new,
            out: Vec::new(),
            history: ids.clone(),
            state: ask.sampling.seed ^ 0x5851_f42d_4c95_7f2d,
            probs: Vec::new(),
            lps: Vec::new(),
            text: TextState::default(),
            started,
            first: None,
            allowed: Vec::new(),
            ready: None,
            ask,
            sink,
        };
        // A slot changes the batch: its tables are rebuilt at the next step.
        self.batch = None;
        if max_new == 0 {
            Self::finish(self.tokenizer, turn);
            return Ok(());
        }
        let wide: Vec<i32> = ids.iter().map(|&t| i32::try_from(t).unwrap_or(0)).collect();
        // The instrument: what the slot's cache shares with this prompt, and what the prefill keeps
        // of it (`KvCache::keeps`).
        let held = self.slots[i].cache.ids();
        let shared = held.iter().zip(&wide).take_while(|(a, b)| a == b).count();
        let reused = self.slots[i].cache.keeps(&wide);
        let (others, prefill_from) = (self.slots.iter().filter(|s| s.turn.is_some()).count(), Instant::now());
        let slot = &mut self.slots[i];
        let next = if Self::on_device(&turn) {
            self.model.greedy_next_cached(&mut slot.cache, &wide).map_err(|e| e.to_string())
        } else {
            let stop = &self.chat.stop;
            self.model
                .last_logits_cached_into(&mut slot.cache, &wide, &mut self.logits)
                .map_err(|e| e.to_string())
                .and_then(|()| Self::choose(&mut turn, &mut self.logits, stop))
        };
        let next = match next {
            Ok(n) => n,
            Err(e) => return Err((turn.sink, format!("generate: {e}"))),
        };
        {
            use counts::{ADMITS, PREFILL, PREFILL_NS, PROMPT, REUSED, SHARED, STALL_NS};
            let took = nanos(prefill_from.elapsed());
            add(&ADMITS, 1);
            add(&PROMPT, wide.len() as u64);
            add(&REUSED, reused as u64);
            add(&SHARED, shared as u64);
            add(&PREFILL, (wide.len() - reused) as u64);
            add(&PREFILL_NS, took);
            add(&STALL_NS, took.saturating_mul(others as u64));
        }
        if self.accept(&mut turn, next) {
            self.slots[i].turn = Some(turn);
        } else {
            Self::finish(self.tokenizer, turn);
        }
        Ok(())
    }

    /// Whether `turn`'s next token is the device's argmax (greedy, nothing else asked: a penalty
    /// changes which token is the likeliest, so it needs the logits and the history).
    fn on_device(turn: &Turn) -> bool {
        turn.ask.sampling.greedy()
            && !turn.ask.sampling.penalised()
            && turn.ask.logprobs.is_none()
            && turn.ask.constraint.as_ref().is_none_or(|c| c.free())
    }

    /// `turn`'s next token from its logits: its own sampling (with its history where penalties
    /// apply, its log-probability where asked), as the one-reply loops choose it; a constrained
    /// reply's refused tokens masked out first (a stop token only where its output is complete).
    fn choose(turn: &mut Turn, logits: &mut [f32], stop: &[u32]) -> Result<u32, String> {
        if let Some(c) = turn.ask.constraint.as_mut().filter(|c| !c.free()) {
            let ends = match turn.ready.take() {
                Some(ends) => ends,
                None => c.allowed(&mut turn.allowed),
            };
            let mut any = false;
            for (id, l) in logits.iter_mut().enumerate() {
                let ok = if stop.iter().any(|&s| s as usize == id) {
                    ends
                } else {
                    turn.allowed.get(id).copied().unwrap_or(false)
                };
                any |= ok;
                if !ok {
                    *l = f32::NEG_INFINITY;
                }
            }
            if !any {
                // Nothing may come next (the output cannot go on): the reply ends.
                return Ok(stop.first().copied().unwrap_or(0));
            }
        }
        let s = turn.ask.sampling;
        let detailed = s.penalised() || turn.ask.logprobs.is_some();
        let history: &[u32] = if detailed { &turn.history } else { &[] };
        let next = u32::try_from(choose_with(logits, s, &mut turn.state, &mut turn.probs, history))
            .map_err(|_| "a token id past u32".to_owned())?;
        if let Some(k) = turn.ask.logprobs {
            turn.lps.push(logprob_of(logits, next, k));
        }
        Ok(next)
    }

    /// `next` taken by `turn` (a stop id ends it untaken): whether it goes on.
    fn accept(&self, turn: &mut Turn, next: u32) -> bool {
        if self.chat.stop.contains(&next) {
            // A stop id's log-probability is not the reply's (the one-reply loop drops it too).
            if turn.lps.len() > turn.out.len() {
                turn.lps.pop();
            }
            return false;
        }
        turn.first.get_or_insert_with(|| turn.started.elapsed());
        if let Some(c) = turn.ask.constraint.as_mut() {
            c.accept(next);
        }
        turn.out.push(next);
        turn.history.push(next);
        turn.ask.generated.store(turn.out.len(), Ordering::Relaxed);
        let sink = &mut turn.sink;
        let go_on =
            turn.text.step(self.tokenizer, &turn.out, &turn.ask.stop, Some(&turn.ask.cancel), &mut |t: &str| {
                sink(Out::Text(t.to_owned()));
            });
        go_on && turn.out.len() < turn.max_new
    }

    fn finish(tokenizer: &HfTokenizer, turn: Turn) {
        let Turn { mut sink, text, out, max_new, ask, prompt_tokens, started, first, lps, .. } = turn;
        let total = started.elapsed();
        let mut emit = |t: &str| sink(Out::Text(t.to_owned()));
        let done = text.end(tokenizer, &out, &ask.stop, max_new, &mut emit);
        match done {
            Ok((text, finish)) => {
                let first_token = first.unwrap_or(total);
                sink(Out::Done(Done {
                    text,
                    prompt_tokens,
                    tokens: out.len(),
                    first_token,
                    decode: total.saturating_sub(first_token),
                    finish,
                    logprobs: lps,
                }));
            }
            Err(e) => sink(Out::Failed(e)),
        }
    }

    /// Every reply in flight one token on, in one batched decode step: finished ones leave.
    ///
    /// # Errors
    /// A device error: every reply in flight is failed (its sink told) and the slots freed.
    pub fn step(&mut self) -> Result<(), Error> {
        let live: Vec<usize> = (0..self.slots.len()).filter(|&i| self.slots[i].turn.is_some()).collect();
        if live.is_empty() {
            return Ok(());
        }
        let from = Instant::now();
        let r = self.step_on(&live);
        add(&counts::STEPS, 1);
        add(&counts::ROWS, live.len() as u64);
        add(&counts::STEP_NS, nanos(from.elapsed()));
        if let Err(e) = &r {
            for &i in &live {
                if let Some(mut t) = self.slots[i].turn.take() {
                    (t.sink)(Out::Failed(format!("generate: {e}")));
                }
            }
            self.batch = None;
            self.lag = None;
        }
        r
    }

    /// One greedy reply in flight steps as the one-reply path steps it
    /// ([`crate::generate::generate_cached_until`]'s lag-one loop): the next step launched, as
    /// one graph, before this one's id is read. Its tokens are the batched step's (each row of
    /// that is this step's bits, `tests/batch_decode.rs`). `false`, having run nothing, where
    /// the reply is not greedy on the device or the model cannot launch so.
    fn step_alone(&mut self, i: usize) -> Result<bool, Error> {
        let Some(turn) = self.slots[i].turn.as_ref() else { return Ok(false) };
        if !Self::on_device(turn) {
            self.drain()?;
            return Ok(false);
        }
        let (more, last) = (turn.out.len() + 1 < turn.max_new, turn.out.last().copied());
        let pending = match self.lag.take() {
            Some((j, p)) if j == i => p,
            other => {
                self.lag = other;
                self.drain()?;
                // The batched path's footing: the last token picked, not in the cache yet.
                let Some(last) = last else { return Ok(false) };
                match self.model.greedy_launch_after(&mut self.slots[i].cache, last)? {
                    Some(p) => p,
                    None => return Ok(false),
                }
            }
        };
        self.batch = None;
        let cache = &mut self.slots[i].cache;
        let next = if more { Some(self.model.greedy_launch_next(cache)?.ok_or(Error::Format)?) } else { None };
        let id = pending.wait()?;
        if more {
            // The position the queued step holds is this id's.
            self.model.settle_pending(cache, id)?;
        }
        let mut turn = self.slots[i].turn.take().ok_or(Error::Format)?;
        if self.accept(&mut turn, id) {
            // A constraint this id brought into force (a tool call begun) holds the next token: the
            // step queued past it chose freely, so it is waited out and its position released, and
            // the reply goes on from this id on the masked path.
            let held = !Self::on_device(&turn);
            self.slots[i].turn = Some(turn);
            match next {
                Some(p) if held => {
                    p.wait()?;
                    self.model.unhold_last(&mut self.slots[i].cache);
                }
                next => self.lag = next.map(|p| (i, p)),
            }
        } else {
            Self::finish(self.tokenizer, turn);
            // The step queued past its last token waited out, its position released.
            if let Some(p) = next {
                p.wait()?;
                self.model.unhold_last(&mut self.slots[i].cache);
            }
        }
        Ok(true)
    }

    /// A reply stepping alone back on the batched path's footing: its pending id read and taken
    /// (the reply may end there).
    fn drain(&mut self) -> Result<(), Error> {
        let Some((i, pending)) = self.lag.take() else { return Ok(()) };
        let Some(mut turn) = self.slots[i].turn.take() else { return Ok(()) };
        let id = match pending.wait() {
            Ok(id) => id,
            Err(e) => {
                (turn.sink)(Out::Failed(format!("generate: {e}")));
                return Err(e);
            }
        };
        if self.accept(&mut turn, id) {
            self.slots[i].turn = Some(turn);
        } else {
            Self::finish(self.tokenizer, turn);
        }
        Ok(())
    }

    /// A step's greedy ids (`greedy[r]` live reply `live[r]`'s) taken, each reply accepting its
    /// own or ending.
    fn take_greedy(&mut self, live: &[usize], greedy: &[u32]) {
        let mut ended = Vec::new();
        for (&i, &next) in live.iter().zip(greedy) {
            let Some(mut turn) = self.slots[i].turn.take() else { continue };
            if self.accept(&mut turn, next) {
                self.slots[i].turn = Some(turn);
            } else {
                ended.push(turn);
            }
        }
        if !ended.is_empty() {
            self.batch = None;
        }
        for t in ended {
            Self::finish(self.tokenizer, t);
        }
    }

    /// Every live reply one token on, one after another on the one-reply path: a model the batched
    /// step cannot hold ([`Model::decode_batch`] is `None`: Gemma 3's windows and 256-wide heads).
    /// Each token is its conversation's alone, as in a batch.
    fn step_apart(&mut self, live: &[usize]) -> Result<(), Error> {
        for &i in live {
            let Some(mut turn) = self.slots[i].turn.take() else { continue };
            let cache = &mut self.slots[i].cache;
            // The last token picked, not in the cache yet.
            let id = turn.out.last().map_or(0, |&t| i32::try_from(t).unwrap_or(0));
            let next = if Self::on_device(&turn) {
                self.model.step_greedy(cache, id).map(Ok)
            } else {
                self.model
                    .step_logits_into(cache, id, &mut self.logits)
                    .map(|()| Self::choose(&mut turn, &mut self.logits, &self.chat.stop))
            };
            match next {
                Ok(Ok(n)) if self.accept(&mut turn, n) => self.slots[i].turn = Some(turn),
                Ok(Ok(_)) => Self::finish(self.tokenizer, turn),
                Ok(Err(e)) => (turn.sink)(Out::Failed(e)),
                Err(e) => {
                    // Failed with the others in flight, by [`Self::step`].
                    self.slots[i].turn = Some(turn);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn step_on(&mut self, live: &[usize]) -> Result<(), Error> {
        if let [i] = *live
            && self.step_alone(i)?
        {
            return Ok(());
        }
        self.drain()?;
        if self.batch.as_ref().is_none_or(|(s, _)| s != live) {
            let caches: Vec<&KvCache<Bf16>> = live.iter().map(|&i| &self.slots[i].cache).collect();
            let Some(b) = self.model.decode_batch(&caches)? else { return self.step_apart(live) };
            self.batch = Some((live.to_vec(), b));
        }
        let ids: Vec<i32> = live
            .iter()
            .map(|&i| {
                self.slots[i].turn.as_ref().and_then(|t| t.out.last()).map_or(0, |&t| i32::try_from(t).unwrap_or(0))
            })
            .collect();
        let need_rows = live.iter().any(|&i| self.slots[i].turn.as_ref().is_some_and(|t| !Self::on_device(t)));
        let (_, batch) = self.batch.as_ref().ok_or(Error::Format)?;
        let mut caches: Vec<&mut KvCache<Bf16>> = Vec::with_capacity(live.len());
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if live.contains(&i) {
                caches.push(&mut slot.cache);
            }
        }
        // Every reply greedy on the device: their ids from the head's screen, no logits formed.
        if !need_rows
            && let Some(greedy) = self.model.batch_greedy(batch, &mut caches, &ids)?
        {
            drop(caches);
            self.take_greedy(live, &greedy);
            return Ok(());
        }
        let logits = self.model.batch_logits(batch, &mut caches, &ids)?;
        drop(caches);
        // The constrained replies' masks, side by side on the host's cores.
        std::thread::scope(|scope| {
            for t in self.slots.iter_mut().filter_map(|s| s.turn.as_mut()) {
                if let Some(c) = t.ask.constraint.as_mut().filter(|c| !c.free()) {
                    let (allowed, ready) = (&mut t.allowed, &mut t.ready);
                    scope.spawn(move || *ready = Some(c.allowed(allowed)));
                }
            }
        });
        let greedy = self.model.first_largest_rows(&logits, live.len())?;
        let mut rows = if need_rows { Some(self.model.download_rows(&logits)?) } else { None };
        let vocab = self.model.vocab();
        let mut turns: Vec<(usize, usize, Turn)> =
            live.iter().enumerate().filter_map(|(r, &i)| self.slots[i].turn.take().map(|t| (r, i, t))).collect();
        // The host-sampled rows side by side on the host's cores (~3 ms a row on Qwen3's 152k
        // vocabulary, one after another before): each turn draws from its own state, so its
        // tokens are the ones it draws alone.
        let mut nexts: Vec<Result<u32, String>> = vec![Ok(0); turns.len()];
        let mut row_of: Vec<Option<&mut [f32]>> =
            rows.as_mut().map(|v| v.chunks_mut(vocab).map(Some).collect()).unwrap_or_default();
        let host = turns.iter().filter(|(_, _, t)| !Self::on_device(t)).count();
        let stop = &self.chat.stop;
        std::thread::scope(|scope| -> Result<(), Error> {
            for ((r, _, turn), next) in turns.iter_mut().zip(nexts.iter_mut()) {
                if Self::on_device(turn) {
                    *next = Ok(greedy[*r]);
                    continue;
                }
                let row = row_of.get_mut(*r).and_then(Option::take).ok_or(Error::Format)?;
                if host > 1 {
                    scope.spawn(move || *next = Self::choose(turn, row, stop));
                } else {
                    *next = Self::choose(turn, row, stop);
                }
            }
            Ok(())
        })?;
        drop(row_of);
        let mut ended = Vec::new();
        for ((_, i, mut turn), next) in turns.into_iter().zip(nexts) {
            match next {
                Ok(n) if self.accept(&mut turn, n) => self.slots[i].turn = Some(turn),
                Ok(_) => ended.push(turn),
                Err(e) => (turn.sink)(Out::Failed(e)),
            }
        }
        if !ended.is_empty() {
            self.batch = None;
        }
        for t in ended {
            Self::finish(self.tokenizer, t);
        }
        Ok(())
    }
}
