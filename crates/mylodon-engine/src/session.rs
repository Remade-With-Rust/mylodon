//! [`GpuSession`] owns the model, its tokenizer and chat template, and one KV cache: a turn whose
//! rendered prompt extends what the cache holds runs only its new tokens. [`GpuChat`] is the same
//! model behind `mylodon-serve`'s `ChatEngine` seam (token ids in, token ids out).

use std::path::Path;
use std::time::{Duration, Instant};

use mylodon_core::Bf16;
use mylodon_data::{HfTokenizer, Message};
use mylodon_models::qlora::{KvCache, Model};

use crate::convo::{Chat, Encoded};
use crate::generate::{Sampling, TokenLogprob, generate_cached_until, generate_detailed};
use crate::load::{GpuConfig, load_model, load_tokenizer, model_config};

/// A conversation's prompts, each encoded from the last one's: the ids up to the last clean special
/// token whose text the new prompt still starts with ([`HfTokenizer::clean_boundary_ids`]: the text
/// after one tokenizes as it would alone) are kept, and only the rest is encoded. Every turn
/// encoded the whole conversation again before (quadratic in its length).
pub(crate) struct Encoder {
    clean: Vec<u32>,
    pub(crate) last: Option<Encoded>,
}

impl Encoder {
    pub(crate) fn new(tokenizer: &HfTokenizer) -> Self {
        Self { clean: tokenizer.clean_boundary_ids(), last: None }
    }

    pub(crate) fn prompt(
        &mut self,
        tokenizer: &HfTokenizer,
        chat: &Chat,
        history: &[Message],
    ) -> Result<Vec<u32>, String> {
        let text = chat.prompt_text(history)?;
        let whole = false;
        let prev = self.last.as_ref().filter(|_| !whole).map(|(t, i, o)| (t.as_str(), i.as_slice(), o.as_slice()));
        let (ids, offsets) =
            tokenizer.encode_offsets_reusing(prev, &self.clean, &text).map_err(|e| format!("tokenize: {e}"))?;
        let prompt = chat.bos.into_iter().chain(ids.iter().copied()).collect();
        self.last = Some((text, ids, offsets));
        Ok(prompt)
    }
}

/// One reply, and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    /// The reply's text.
    pub text: String,
    /// Tokens in the rendered prompt (the whole conversation so far).
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub tokens: usize,
    /// From the request to the first token (the prompt's new tokens run, the first one chosen).
    pub first_token: Duration,
    /// From the first token to the last.
    pub decode: Duration,
    /// Why it ended.
    pub finish: Finish,
    /// Each generated token's log-probability and the likeliest alternatives', when asked for
    /// ([`ReplyOptions::logprobs`]); one a token generated, those past a stop string included.
    pub logprobs: Vec<TokenLogprob>,
}

/// Why a reply ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// The model ended its turn (a stop token of the template's).
    Stop,
    /// It reached `max_new` tokens, or the end of the context (`max_seq`).
    Length,
    /// One of the caller's stop strings appeared (it is not in the text).
    StopString,
    /// The caller cancelled it.
    Cancelled,
}

/// What a reply is asked for ([`GpuSession::reply_with`]).
#[derive(Debug, Clone, Copy)]
pub struct ReplyOptions<'a> {
    /// The sampling (temperature 0 is greedy; top-k, top-p and min-p as llama.cpp orders them).
    pub sampling: Sampling,
    /// The most tokens to generate.
    pub max_new: usize,
    /// A single exchange: the cache made when there is none holds this prompt and its reply only.
    pub one_shot: bool,
    /// Strings that end the reply where they appear; the reply's text stops before the first.
    pub stop: &'a [String],
    /// Set from another thread to end the reply at the next token.
    pub cancel: Option<&'a std::sync::atomic::AtomicBool>,
    /// Each token's log-probability and its `n` likeliest alternatives' (`Some(0)`: its own
    /// only); `None` for none (the faster path).
    pub logprobs: Option<usize>,
    /// Counted up by one a token generated (from 0 at the reply's start), for another thread to
    /// read the reply's progress.
    pub generated: Option<&'a std::sync::atomic::AtomicUsize>,
}

impl ReplyOptions<'_> {
    /// Options for `sampling` and `max_new` with nothing else set (a conversation's cache, no
    /// stop string, no cancel, no log-probabilities).
    #[must_use]
    pub fn new(sampling: Sampling, max_new: usize) -> Self {
        ReplyOptions { sampling, max_new, one_shot: false, stop: &[], cancel: None, logprobs: None, generated: None }
    }
}

/// A model on the GPU, ready to answer conversations.
pub struct GpuSession {
    model: Model<Bf16>,
    tokenizer: HfTokenizer,
    chat: Chat,
    cache: Option<KvCache<Bf16>>,
    encoder: Encoder,
    max_seq: usize,
}

impl GpuSession {
    /// Load the model directory `dir` as `c` says (its lowering, its adapter, its template, its
    /// `max_seq`), the tokenizer read on a thread while the model loads on this one (the device's
    /// context is this thread's).
    ///
    /// # Errors
    /// Model, tokenizer, template and device errors, as text.
    pub fn open(c: &GpuConfig, dir: &Path) -> Result<Self, String> {
        model_config(dir)?;
        let (tokenizer, model) = std::thread::scope(|s| {
            let tokenizer = s.spawn(|| load_tokenizer(dir));
            let model = load_model(c, dir, c.max_seq);
            (tokenizer.join(), model)
        });
        let tokenizer = tokenizer.map_err(|_| "tokenizer: its loading thread panicked".to_owned())??;
        #[allow(unused_mut, reason = "an adapter, under `train`, is loaded into it")]
        let mut model = model?;
        let chat = Chat::resolve(&c.template, c.chat_template.as_deref(), dir, &tokenizer)?;
        if c.adapter.is_some() {
            return Err("an adapter needs this build's `train` feature".to_owned());
        }
        let encoder = Encoder::new(&tokenizer);
        Ok(Self { model, tokenizer, chat, cache: None, encoder, max_seq: c.max_seq })
    }

    /// The chat template's name (as `--template` resolved it).
    #[must_use]
    pub fn template(&self) -> &str {
        &self.chat.name
    }

    /// Each vocabulary id's bytes (a grammar's matching, [`HfTokenizer::token_bytes`]).
    #[must_use]
    pub fn token_bytes(&self) -> Vec<Option<Vec<u8>>> {
        self.tokenizer.token_bytes()
    }

    /// The tools offered to the model (the text of a JSON array of function signatures, listed by the model's
    /// own template) and its thinking switch (`None`: the template's default), from the next
    /// turn on. The cache is kept: a prompt that no longer extends it runs whole.
    pub fn serve_with(&mut self, tools: Option<String>, thinking: Option<bool>) {
        self.chat.serve_with(tools, thinking);
    }

    /// The model as a [`crate::Pool`] of `slots` replies at once, each with a cache of `max_seq`
    /// positions (this session's own cache is dropped first, its memory the pool's).
    ///
    /// # Errors
    /// As [`crate::Pool::new`].
    pub fn pool(&mut self, slots: usize) -> Result<crate::Pool<'_>, String> {
        self.cache = None;
        crate::Pool::new(&self.model, &self.tokenizer, &mut self.chat, slots, self.max_seq)
    }

    /// The model as a pool of one reply on this session's own cache, with what it holds (made if there
    /// is none), so a conversation that goes back and forth between the two keeps its positions and
    /// the card holds one cache, not two. Give it back with [`crate::Pool::into_cache`] and
    /// [`Self::keep`]; a pool dropped instead takes the conversation with it.
    ///
    /// # Errors
    /// As [`crate::Pool::new`].
    pub fn pool_of_one(&mut self) -> Result<crate::Pool<'_>, String> {
        let cache = self.cache.take();
        crate::Pool::of_one(&self.model, &self.tokenizer, &mut self.chat, cache, self.max_seq)
    }

    /// Keep `cache` for the next turn.
    pub fn keep(&mut self, cache: Option<KvCache<Bf16>>) {
        self.cache = cache;
    }

    /// Forget the conversation the cache holds (the next turn runs its whole prompt).
    pub fn reset(&mut self) {
        self.cache = None;
    }

    /// The reply to `history` (its last message the one to answer), at most `max_new` tokens,
    /// stopped at the template's stop ids. `on_text` is given each piece of text as it is
    /// generated (whole characters only); the pieces together are the reply. With `one_shot` the
    /// cache made when there is none holds this prompt and its reply only (a single exchange);
    /// else it holds `max_seq` positions (a conversation).
    ///
    /// # Errors
    /// A conversation too long for `max_seq`, template, tokenizer and device errors, as text.
    pub fn reply(
        &mut self,
        history: &[Message],
        sampling: Sampling,
        max_new: usize,
        one_shot: bool,
        on_text: impl FnMut(&str),
    ) -> Result<Reply, String> {
        self.reply_with(history, &ReplyOptions { one_shot, ..ReplyOptions::new(sampling, max_new) }, on_text)
    }

    /// [`Self::reply`] with stop strings, a cancel flag and log-probabilities ([`ReplyOptions`]).
    /// Text that could still turn out to be the start of a stop string is held back until it
    /// cannot, so `on_text` never sees any of one; the reply's text ends before the first that
    /// appears.
    ///
    /// **When the context is full.** A conversation whose rendered prompt fills the context
    /// (`max_seq` positions or more) is refused with an error that says so; nothing is cut from
    /// it (which turns to drop is the caller's choice). A reply is cut where the context ends:
    /// `max_new` is lowered to the positions left, and a reply that reaches them ends with
    /// [`Finish::Length`].
    ///
    /// # Errors
    /// As [`Self::reply`].
    pub fn reply_with(
        &mut self,
        history: &[Message],
        o: &ReplyOptions<'_>,
        mut on_text: impl FnMut(&str),
    ) -> Result<Reply, String> {
        let started = Instant::now();
        let ids = self.encoder.prompt(&self.tokenizer, &self.chat, history)?;
        // A model's own chat template can render nothing (a hostile or broken one,
        // `{{ messages[99999] }}`): said so, not left to fail in a kernel's launch.
        if ids.is_empty() {
            return Err("the model's chat template rendered an empty prompt: nothing to answer".into());
        }
        if ids.len() >= self.max_seq {
            return Err(format!(
                "the context is full: the conversation is {} tokens and the context holds {}; drop earlier turns",
                ids.len(),
                self.max_seq
            ));
        }
        let max_new = o.max_new.min(self.max_seq - ids.len());
        if self.cache.is_none() {
            let cap = if o.one_shot { ids.len() + max_new } else { self.max_seq };
            self.cache = self.model.kv_cache(cap).map_err(|e| format!("cache: {e}"))?;
        }
        let tokenizer = &self.tokenizer;
        let mut first = None;
        let mut state = TextState::default();
        let mut step = |so_far: &[u32]| -> bool {
            first.get_or_insert_with(|| started.elapsed());
            if let Some(g) = o.generated {
                g.store(so_far.len(), std::sync::atomic::Ordering::Relaxed);
            }
            state.step(tokenizer, so_far, o.stop, o.cancel, &mut on_text)
        };
        let (model, cache, stop_ids) = (&self.model, &mut self.cache, &self.chat.stop);
        let (out, logprobs) = match o.logprobs {
            Some(k) => {
                generate_detailed(model, cache, &ids, max_new, o.sampling, stop_ids, Some(k), |so_far, _| step(so_far))
            }
            None => generate_cached_until(model, cache, &ids, max_new, o.sampling, stop_ids, &mut step)
                .map(|out| (out, Vec::new())),
        }
        .map_err(|e| format!("generate: {e}"))?;
        let total = started.elapsed();
        let (text, finish) = state.end(tokenizer, &out, o.stop, max_new, &mut on_text)?;
        let first_token = first.unwrap_or(total);
        Ok(Reply {
            text,
            prompt_tokens: ids.len(),
            tokens: out.len(),
            first_token,
            decode: total.saturating_sub(first_token),
            finish,
            logprobs,
        })
    }
}

/// A reply's text as its tokens arrive ([`GpuSession::reply_with`], and each reply of a batched
/// engine's, [`crate::Pool`]): decoded by a window, the caller's stop strings found and held back,
/// a cancel noticed, and how it ended.
#[derive(Default)]
pub(crate) struct TextState {
    /// The window: the tokens from the last boundary (`from`) on, against the same window without
    /// the new ones (`to`); its growth joins the text once it ends in a whole character.
    from: usize,
    to: usize,
    /// The text decoded so far and how much of it the caller has had.
    text: String,
    shown: usize,
    finish: Option<Finish>,
}

impl TextState {
    /// After a token (`so_far`, the reply's tokens): the text's growth, any stop string, any cancel;
    /// whether to go on.
    pub(crate) fn step(
        &mut self,
        tokenizer: &HfTokenizer,
        so_far: &[u32],
        stop: &[String],
        cancel: Option<&std::sync::atomic::AtomicBool>,
        on_text: &mut impl FnMut(&str),
    ) -> bool {
        if let (Ok(before), Ok(window)) =
            (tokenizer.decode(&so_far[self.from..self.to]), tokenizer.decode(&so_far[self.from..]))
            && window.len() > before.len()
            && window.is_char_boundary(before.len())
            && !window.ends_with('\u{fffd}')
            && window.starts_with(before.as_str())
        {
            self.text.push_str(&window[before.len()..]);
            (self.from, self.to) = (self.to, so_far.len());
            // A stop string: the text ends before it. Else what cannot be the start of one is shown.
            if let Some(at) = stop.iter().filter(|s| !s.is_empty()).filter_map(|s| self.text.find(s.as_str())).min() {
                self.text.truncate(at);
                self.finish = Some(Finish::StopString);
            }
            let held = if self.finish.is_some() { 0 } else { held_back(&self.text, stop) };
            let upto = self.text.len() - held;
            if upto > self.shown {
                on_text(&self.text[self.shown..upto]);
                self.shown = upto;
            }
        }
        if self.finish.is_none() && cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            self.finish = Some(Finish::Cancelled);
        }
        self.finish.is_none()
    }

    /// The reply's text and how it ended, once its tokens are all in (`out`, of at most `max_new`).
    pub(crate) fn end(
        mut self,
        tokenizer: &HfTokenizer,
        out: &[u32],
        stop: &[String],
        max_new: usize,
        on_text: &mut impl FnMut(&str),
    ) -> Result<(String, Finish), String> {
        if self.finish != Some(Finish::StopString) {
            // The whole reply, decoded once (a last incomplete character the window held back).
            let whole = tokenizer.decode(out).map_err(|e| format!("decode: {e}"))?;
            self.text = match stop.iter().filter(|s| !s.is_empty()).filter_map(|s| whole.find(s.as_str())).min() {
                Some(at) => {
                    self.finish = Some(Finish::StopString);
                    whole[..at].to_owned()
                }
                None => whole,
            };
        }
        if self.text.len() > self.shown && self.text.is_char_boundary(self.shown) {
            on_text(&self.text[self.shown..]);
        }
        let finish = self.finish.unwrap_or(if out.len() >= max_new { Finish::Length } else { Finish::Stop });
        Ok((self.text, finish))
    }
}

/// How many bytes at the end of `text` could still be the start of one of `stop` (so are not
/// shown yet): the longest suffix of `text` that is a proper prefix of a stop string.
fn held_back(text: &str, stop: &[String]) -> usize {
    let mut held = 0;
    for s in stop {
        for n in (1..s.len().min(text.len() + 1)).rev() {
            if s.is_char_boundary(n) && text.ends_with(&s[..n]) {
                held = held.max(n);
                break;
            }
        }
    }
    held
}

/// A tool the model asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// The function's name.
    pub name: String,
    /// Its arguments, as the model wrote them (a JSON object).
    pub arguments: serde_json::Value,
    /// The arguments' JSON text exactly as the model wrote it (its keys in its order, its
    /// spacing): what a server hands back, so a client's history returns the model's own tokens.
    pub arguments_text: String,
}

/// A reply's parts, as Qwen3-style templates write them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    /// The reasoning inside a leading `<think>` block, if there was one.
    pub thinking: Option<String>,
    /// The text for the user: the reply without its thinking and its tool-call blocks.
    pub content: String,
    /// Each `<tool_call>` block that held a JSON object with a `name`, in order.
    pub tool_calls: Vec<ToolCall>,
}

/// The text of member `key` of the JSON object `object` (valid JSON), as written: its value's span
/// at the object's top level, from its first byte to its last.
fn member_text<'a>(object: &'a str, key: &str) -> Option<&'a str> {
    let b = object.as_bytes();
    let ws = |mut i: usize| {
        while b.get(i).is_some_and(u8::is_ascii_whitespace) {
            i += 1;
        }
        i
    };
    // Past the string whose opening quote is at `i`.
    let string_end = |mut i: usize| -> Option<usize> {
        i += 1;
        while *b.get(i)? != b'"' {
            i += if b[i] == b'\\' { 2 } else { 1 };
        }
        Some(i + 1)
    };
    // Past the value starting at `i`.
    let value_end = |mut i: usize| -> Option<usize> {
        if b[i] == b'"' {
            return string_end(i);
        }
        let mut depth = 0usize;
        loop {
            match *b.get(i)? {
                b'"' => {
                    i = string_end(i)?;
                    continue;
                }
                b'{' | b'[' => depth += 1,
                b'}' | b']' | b',' if depth == 0 => return Some(i),
                b'}' | b']' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                }
                _ => {}
            }
            i += 1;
        }
    };
    let mut i = ws(0);
    if *b.get(i)? != b'{' {
        return None;
    }
    i += 1;
    loop {
        i = ws(i);
        if *b.get(i)? != b'"' {
            return None;
        }
        let k_end = string_end(i)?;
        let k: String = serde_json::from_str(&object[i..k_end]).ok()?;
        i = ws(k_end);
        if *b.get(i)? != b':' {
            return None;
        }
        i = ws(i + 1);
        let end = value_end(i)?;
        if k == key {
            return Some(object[i..end].trim_end());
        }
        i = ws(end);
        if *b.get(i)? != b',' {
            return None;
        }
        i += 1;
    }
}

/// Split a reply's text into its thinking, its content and its tool calls. A `<think>` left open
/// (the reply cut at its length) is all thinking; a `<tool_call>` block that is not such a JSON
/// object stays in the content, as written.
#[must_use]
pub fn parse_reply(text: &str) -> Parsed {
    let mut out = Parsed::default();
    let mut rest = text.trim_start();
    if let Some(after) = rest.strip_prefix("<think>") {
        let (thought, tail) = after.split_once("</think>").unwrap_or((after, ""));
        (out.thinking, rest) = (Some(thought.trim().to_owned()), tail);
    }
    while let Some((before, after)) = rest.split_once("<tool_call>") {
        out.content.push_str(before);
        let (body, tail) = after.split_once("</tool_call>").unwrap_or((after, ""));
        let call = serde_json::from_str::<serde_json::Value>(body.trim()).ok().and_then(|v| {
            let name = v["name"].as_str()?.to_owned();
            let arguments = v.get("arguments").cloned().unwrap_or(serde_json::Value::Null);
            let arguments_text =
                member_text(body.trim(), "arguments").map_or_else(|| arguments.to_string(), str::to_owned);
            Some(ToolCall { name, arguments, arguments_text })
        });
        if let Some(call) = call {
            out.tool_calls.push(call);
        } else {
            out.content.push_str("<tool_call>");
            out.content.push_str(body);
            if after.contains("</tool_call>") {
                out.content.push_str("</tool_call>");
            }
        }
        rest = tail;
    }
    out.content.push_str(rest);
    out.content = out.content.trim().to_owned();
    out
}

