//! # mylodon
//!
//! A GGUF chat model served on a GPU, behind one small interface: open the file, send a
//! conversation, receive the reply as it is generated, cancel it, offer tools.
//!
//! ```no_run
//! # fn main() -> Result<(), String> {
//! let model = mylodon::Model::open(std::path::Path::new("Qwen3-4B-Q4_K_M.gguf"), &mylodon::Options::default())?;
//! let request = mylodon::Request::new(vec![mylodon::Message { role: "user".into(), content: "Hello".into() }]);
//! for event in model.chat(request) {
//!     match event {
//!         mylodon::Event::Text(piece) => print!("{piece}"),
//!         mylodon::Event::Done(done) => println!("\n{} tokens, {:?}", done.completion_tokens, done.finish),
//!         mylodon::Event::Failed(why) => return Err(why),
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The model lives on a worker thread that owns the GPU context: [`Model`] is `Send` and `Sync`,
//! [`Model::chat`] returns at once with a channel of [`Event`]s ([`Model::chat_async`]: a stream
//! for any async runtime), and [`Model::cancel`] ends the reply in flight at its next token. One
//! reply runs at a time and requests queue, unless [`Options::sessions`] opens the model for
//! several at once: then up to that many replies are generated together, each one's tokens the
//! ones it gets alone (continuous batching), and the rest queue.
//!
//! **What a caller can rely on.** A request is checked before it is queued (a value out of range
//! is an [`Event::Failed`] that says which); a cancelled reply ends within one token and the
//! model answers the next request; the same request with the same seed gives the same reply; a
//! conversation longer than the context is refused, not cut ([`Options::max_seq`]), and a reply is
//! cut where the context ends ([`Finish::Length`]); a panic in the engine is caught, reported as
//! an [`Event::Failed`], and the model answers the next request.
//!
//! The file's `Q4_K` and `Q6_K` tensors are served where the file holds them; a small prepared
//! directory (the tokenizer, the chat template and the norm weights, read from the file once) is
//! kept beside it or in [`Options::cache_dir`].
//!
//! This crate is the interface only: the engine is `mylodon`'s.

use std::collections::VecDeque;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SendError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

pub mod grammar;
mod memory;
pub mod serve;
pub use memory::{MIN_CAPABILITY, MIN_DRIVER, Memory, Need, need};
pub use mylodon_data::Message;
use mylodon_kernels::Lowering;
use mylodon_engine::generate::Sampling;
use mylodon_engine::{Ask, Constraint, GpuConfig, GpuSession, Out, ReplyOptions, parse_reply};
pub use mylodon_engine::{Finish, TokenLogprob, ToolCall};

/// How a model is opened.
#[derive(Debug, Clone)]
pub struct Options {
    /// The most positions a conversation and its reply may take (the KV cache's size). A
    /// conversation that fills it is refused with an [`Event::Failed`] that says so (which turns
    /// to drop is the caller's choice); a reply that reaches it ends with [`Finish::Length`]. A
    /// model that reaches fewer (Phi-3.5's 4,096) opens with those ([`Model::max_seq`]).
    pub max_seq: usize,
    /// Where the prepared directory goes; `None` puts it beside the GGUF, as `<file>.mylodon`.
    pub cache_dir: Option<PathBuf>,
    /// The most of the card's memory this model may take, in bytes; `None`: what is free when it
    /// opens. A model whose estimate ([`Memory::need`]) exceeds it is refused before it loads.
    pub gpu_memory: Option<u64>,
    /// How many replies may be generated at once (each with its own KV cache of `max_seq`
    /// positions; the memory estimate counts them all). At 1 (the default) one reply runs at a
    /// time; above it, waiting requests start as replies finish, and the replies in flight move
    /// one token a step together, each giving the tokens it gives alone.
    pub sessions: usize,
    /// Where the card has no room for [`Options::sessions`] caches, open with the most it has room
    /// for ([`Model::sessions`] says how many) rather than refuse (`false`, the default: refuse).
    pub fewer_sessions: bool,
    /// Deterministic prefix reuse: every prompt runs in passes of this many tokens at fixed places,
    /// and a later turn keeps the whole passes its conversation shares, so a reply is the one its
    /// conversation gets cold (0, the default: off, every turn prefilled whole). Process-wide: the
    /// first model opened decides.
    pub prefix_chunk: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { max_seq: 4096, cache_dir: None, gpu_memory: None, sessions: 1, fewer_sessions: false, prefix_chunk: 0 }
    }
}

/// One chat request.
#[derive(Debug, Clone)]
pub struct Request {
    /// The conversation: `system`, `user`, `assistant` and `tool` turns, the last the one to
    /// answer. An assistant turn that called tools carries its `<tool_call>` text as written.
    pub messages: Vec<Message>,
    /// The tools offered: the text of a JSON array of function signatures (the model's own
    /// template lists them), or none.
    pub tools: Option<String>,
    /// The model's thinking switch, where its template has one (`None`: the template's default).
    pub thinking: Option<bool>,
    /// 0 is greedy (the filters and the seed then do nothing; the penalties still apply).
    pub temperature: f32,
    /// Nucleus sampling's mass.
    pub top_p: f32,
    /// Only the `top_k` most likely tokens are kept, before the nucleus (0: no limit).
    pub top_k: usize,
    /// Only tokens at least `min_p` times as likely as the most likely are kept, after the
    /// nucleus (0: no floor).
    pub min_p: f32,
    /// transformers' repetition penalty (1: none): a token already in the window has its logit
    /// divided by it when positive, multiplied by it when negative.
    pub repetition_penalty: f32,
    /// `OpenAI`'s frequency penalty (0: none): a token's logit less this times its count in the
    /// window.
    pub frequency_penalty: f32,
    /// `OpenAI`'s presence penalty (0: none): a token's logit less this once it is in the window.
    pub presence_penalty: f32,
    /// The penalties' window: the last this many tokens of the prompt and the reply (0: all).
    pub penalty_last_n: usize,
    /// The sampler's seed: the same request with the same seed gives the same reply.
    pub seed: u64,
    /// The most tokens to generate.
    pub max_tokens: usize,
    /// Strings that end the reply where they appear (they are not part of it).
    pub stop: Vec<String>,
    /// Each generated token's log-probability and its `n` likeliest alternatives' (`Some(0)`: its
    /// own only; at most [`MAX_TOP_LOGPROBS`]), in [`Completion::logprobs`]. `None`: none.
    pub logprobs: Option<usize>,
    /// What the reply must be: free text (the default), any JSON object, or JSON valid for a JSON
    /// Schema (its text). Valid by construction (`grammar`): every token that would break it is
    /// refused as it is generated.
    pub response_format: ResponseFormat,
    /// Whether the reply must be a tool call: the model's choice (the default), one of
    /// [`Self::tools`], or the one named. A required call is valid by construction, its
    /// arguments those of the tool's parameter schema.
    pub tool_choice: ToolChoice,
}

/// What a reply's text must be ([`Request::response_format`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ResponseFormat {
    /// Free text.
    #[default]
    Text,
    /// Any JSON object.
    JsonObject,
    /// JSON valid for this JSON Schema (its text).
    JsonSchema(String),
}

/// Whether a reply must call a tool ([`Request::tool_choice`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// One of the request's tools.
    Required,
    /// The tool of this name.
    Function(String),
}

impl Request {
    /// The grammar this request's reply is held to (`None`: unconstrained), and its key.
    fn grammar(&self) -> Result<Option<(String, grammar::Grammar)>, String> {
        let tools = || self.tools.as_deref().ok_or("tool_choice asks for a tool call, but the request offers no tools");
        Ok(match (&self.tool_choice, &self.response_format) {
            (ToolChoice::Required, _) => {
                Some((format!("tools\0{}", tools()?), grammar::Grammar::tool_call(tools()?, None)?))
            }
            (ToolChoice::Function(f), _) => {
                Some((format!("tool:{f}\0{}", tools()?), grammar::Grammar::tool_call(tools()?, Some(f))?))
            }
            (ToolChoice::Auto, ResponseFormat::Text) => None,
            (ToolChoice::Auto, ResponseFormat::JsonObject) => {
                Some(("object".to_owned(), grammar::Grammar::json_object()))
            }
            (ToolChoice::Auto, ResponseFormat::JsonSchema(schema)) => {
                Some((format!("schema\0{schema}"), grammar::Grammar::json_schema(schema)?))
            }
        })
    }

    /// Under `tool_choice` `auto` with tools offered and free text asked for, the call grammar a
    /// call the model opens is held to ([`grammar::Lazy`]), and its key: the text stays free; a
    /// tool whose schema makes no grammar is held to its name and a JSON object
    /// ([`grammar::Grammar::tool_call_loose`]). `None` where the reply has a grammar of its own or
    /// offers no tools; `MYLODON_TOOL_GRAMMAR=0` turns it off.
    fn call_grammar(&self) -> Option<(String, grammar::Grammar)> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("MYLODON_TOOL_GRAMMAR").as_deref() != Ok("0")) {
            return None;
        }
        let (ToolChoice::Auto, ResponseFormat::Text, Some(tools)) =
            (&self.tool_choice, &self.response_format, &self.tools)
        else {
            return None;
        };
        let (g, _) = grammar::Grammar::tool_call_loose(tools).ok()?;
        Some((format!("loose\0{tools}"), g))
    }

    /// Under `tool_choice` `auto`, which offered tools a call is held to (their schema), and which
    /// only to their name and a JSON object (a schema that makes no grammar, with why): `None` where
    /// no call grammar applies ([`Self::call_grammar`]).
    #[must_use]
    pub fn tool_hold(&self) -> Option<grammar::ToolHold> {
        self.call_grammar()?;
        let tools = self.tools.as_deref()?;
        grammar::Grammar::tool_call_loose(tools).ok().map(|(_, hold)| hold)
    }

    /// Whether the reply carries a constraint (its own grammar, or a tool call's).
    fn constrained(&self) -> bool {
        self.grammar().is_ok_and(|g| g.is_some()) || self.call_grammar().is_some()
    }
}

/// The most alternatives [`Request::logprobs`] may ask for (`OpenAI`'s limit).
pub const MAX_TOP_LOGPROBS: usize = 20;

/// The most stop strings a request may carry.
pub const MAX_STOPS: usize = 16;

/// The longest stop string, in bytes.
pub const MAX_STOP_BYTES: usize = 256;

impl Request {
    /// A request for `messages` with the defaults: temperature 0.7, top-p 0.9, no top-k or min-p,
    /// 512 tokens, no tools, the template's own thinking default.
    #[must_use]
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            tools: None,
            thinking: None,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_last_n: 64,
            seed: 3407,
            max_tokens: 512,
            stop: Vec::new(),
            logprobs: None,
            response_format: ResponseFormat::Text,
            tool_choice: ToolChoice::Auto,
        }
    }

    /// Whether the engine will take this request: the reason it will not, if not.
    ///
    /// # Errors
    /// No messages; a temperature, top-p, min-p or penalty that is not finite or is out of range
    /// (temperature at least 0, the repetition penalty above 0, top-p in (0, 1], min-p in [0, 1],
    /// the frequency and presence penalties in [-2, 2]); more than [`MAX_STOPS`] stop strings, an
    /// empty one or one over [`MAX_STOP_BYTES`]; more than [`MAX_TOP_LOGPROBS`] alternatives.
    pub fn check(&self) -> Result<(), String> {
        if self.messages.is_empty() {
            return Err("no messages: the conversation's last message is the one answered".to_owned());
        }
        for (name, v) in [
            ("temperature", self.temperature),
            ("top_p", self.top_p),
            ("min_p", self.min_p),
            ("repetition_penalty", self.repetition_penalty),
            ("frequency_penalty", self.frequency_penalty),
            ("presence_penalty", self.presence_penalty),
        ] {
            if !v.is_finite() {
                return Err(format!("{name} is {v}: not a finite number"));
            }
        }
        if self.temperature < 0.0 {
            return Err(format!("temperature {} is below 0 (0 is greedy)", self.temperature));
        }
        if self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(format!("top_p {} is outside (0, 1]", self.top_p));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return Err(format!("min_p {} is outside [0, 1]", self.min_p));
        }
        if self.repetition_penalty <= 0.0 {
            return Err(format!("repetition_penalty {} is not above 0 (1 is none)", self.repetition_penalty));
        }
        for (name, v) in [("frequency_penalty", self.frequency_penalty), ("presence_penalty", self.presence_penalty)] {
            if !(-2.0..=2.0).contains(&v) {
                return Err(format!("{name} {v} is outside [-2, 2]"));
            }
        }
        if self.stop.len() > MAX_STOPS {
            return Err(format!("{} stop strings: at most {MAX_STOPS}", self.stop.len()));
        }
        if let Some(s) = self.stop.iter().find(|s| s.is_empty() || s.len() > MAX_STOP_BYTES) {
            return Err(format!("a stop string of {} bytes: 1 to {MAX_STOP_BYTES}", s.len()));
        }
        if let Some(n) = self.logprobs.filter(|&n| n > MAX_TOP_LOGPROBS) {
            return Err(format!("logprobs {n}: at most {MAX_TOP_LOGPROBS} alternatives"));
        }
        self.grammar()?;
        Ok(())
    }
}

/// A finished reply.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    /// The reply as generated (its thinking and tool-call blocks included).
    pub text: String,
    /// The reasoning inside a leading `<think>` block, if there was one.
    pub thinking: Option<String>,
    /// The text for the user: without the thinking and the tool-call blocks.
    pub content: String,
    /// The tools the model asked for, in order.
    pub tool_calls: Vec<ToolCall>,
    /// Tokens in the rendered prompt.
    pub prompt_tokens: usize,
    /// Tokens generated.
    pub completion_tokens: usize,
    /// From the request to the first token.
    pub first_token: Duration,
    /// From the first token to the last.
    pub decode: Duration,
    /// Why it ended.
    pub finish: Finish,
    /// Each generated token's log-probability and the likeliest alternatives', when asked for
    /// ([`Request::logprobs`]): one a token generated (a stop string's tokens included).
    pub logprobs: Vec<TokenLogprob>,
}

/// What a chat sends back, in order: any number of [`Event::Text`], then one of the other two.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The next piece of the reply's text (whole characters; never part of a stop string).
    Text(String),
    /// The reply is complete.
    Done(Completion),
    /// The request could not be answered.
    Failed(String),
}

/// Where a job's events go: a channel ([`Model::chat`]) or a stream ([`Model::chat_async`]).
type Sink = Box<dyn FnMut(Event) + Send>;

struct Job {
    request: Request,
    events: Sink,
    cancel: Arc<AtomicBool>,
}

/// Ends one reply ([`Model::chat_cancellable`]): at its next token, or before it starts.
#[derive(Clone)]
pub struct Canceller(Arc<AtomicBool>);

impl Canceller {
    /// End the reply (its [`Event::Done`] then says [`Finish::Cancelled`]).
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// A model on the GPU, ready to answer.
pub struct Model {
    jobs: Option<Sender<Job>>,
    /// Every request's cancel flag that a job still holds ([`Model::cancel`] sets them all).
    live: Arc<Mutex<Vec<Arc<AtomicBool>>>>,
    generated: Arc<AtomicUsize>,
    worker: Option<std::thread::JoinHandle<()>>,
    memory: Memory,
    /// The tokenizer, for a token's text ([`Model::token_text`]).
    tokenizer: Arc<mylodon_data::HfTokenizer>,
    /// A conversation's most positions ([`Options::max_seq`]).
    max_seq: usize,
}

/// A reply's events as an async stream ([`Model::chat_async`]): runtime-agnostic (it wakes the
/// task that polled it; it has no executor of its own).
pub struct EventStream {
    shared: Arc<Mutex<Queue>>,
}

#[derive(Default)]
struct Queue {
    events: VecDeque<Event>,
    closed: bool,
    waker: Option<Waker>,
}

impl EventStream {
    /// The next event; `None` after the last ([`Event::Done`] or [`Event::Failed`]).
    pub fn recv(&mut self) -> Recv<'_> {
        Recv { stream: self }
    }

    /// The next event if one has arrived; else the task in `cx` is woken when one does.
    pub fn poll_event(&mut self, cx: &Context<'_>) -> Poll<Option<Event>> {
        let mut q = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = q.events.pop_front() {
            return Poll::Ready(Some(e));
        }
        if q.closed {
            return Poll::Ready(None);
        }
        q.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

/// The future [`EventStream::next`] returns.
pub struct Recv<'a> {
    stream: &'a mut EventStream,
}

impl Future for Recv<'_> {
    type Output = Option<Event>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Event>> {
        self.stream.poll_event(cx)
    }
}

/// The sending side of an [`EventStream`]: it closes the stream after the last event, or when
/// it is dropped without one.
struct StreamSink(Arc<Mutex<Queue>>);

impl StreamSink {
    fn push(&self, e: Event) {
        let mut q = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        q.closed |= !matches!(e, Event::Text(_));
        q.events.push_back(e);
        if let Some(w) = q.waker.take() {
            w.wake();
        }
    }
}

impl Drop for StreamSink {
    fn drop(&mut self) {
        let mut q = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        q.closed = true;
        if let Some(w) = q.waker.take() {
            w.wake();
        }
    }
}

impl Model {
    /// Open the GGUF at `gguf`: prepare its directory if it has none for this file, load it on
    /// the GPU on a worker thread, and return once it is ready to answer.
    ///
    /// # Errors
    /// A file that is not a GGUF this engine serves, no GPU lowering in this build, a model that
    /// does not load: as text.
    pub fn open(gguf: &Path, options: &Options) -> Result<Self, String> {
        // The card first: a machine that cannot run the model is told before anything is
        // prepared or loaded.
        let card = card()?;
        // Through Vulkan, one reply at a time: the kernels that move several on together are CUDA's.
        let single = card.lowering == Lowering::SpirV;
        if single && options.sessions > 1 && !options.fewer_sessions {
            return Err(format!("{}: one session at a time through Vulkan (`--sessions 1`)", card.name));
        }
        if single {
            let bytes = mylodon_kernels::mapped::map(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
            memory::vulkan_serves(&bytes).map_err(|e| format!("{}: {e}", gguf.display()))?;
            notice(&format!(
                "{}: through Vulkan (experimental), one reply at a time. The first start on a card compiles its \
                 kernels, which can take a minute or more; later ones are quicker",
                card.name
            ));
        }
        let dir = prepared(gguf, options)?;
        let tokenizer = Arc::new(
            mylodon_data::HfTokenizer::from_file(&dir.join("tokenizer.json"))
                .map_err(|e| format!("{}: the tokenizer: {e}", dir.display()))?,
        );
        // No more positions than the model's rope reaches: a conversation past them is refused as a
        // full context, and clients are told the length that holds.
        let max_seq = positions(&dir, options.max_seq)?;
        // A serving engine: an untied head (the 8B's) is read from its own blocks, with no dense
        // copy on the card (`memory::need` counts it so).
        mylodon_models::qlora::serve_heads_from_codes();
        mylodon_models::qlora::set_prefix_chunk(options.prefix_chunk);
        // Every session's cache counted (`need`'s cache term is per position): what was asked for
        // first, then each smaller count that may be opened in its place.
        let table;
        let needs: Vec<(usize, Need)> = {
            let bytes = mylodon_kernels::mapped::map(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
            table = memory::word_table(&bytes);
            let chunked = mylodon_models::qlora::prefix_chunk().is_some();
            let asked = if single { 1 } else { options.sessions.max(1) };
            let least = if options.fewer_sessions { 1 } else { asked };
            (least..=asked)
                .rev()
                .map(|n| memory::need_chunked(&bytes, max_seq.saturating_mul(n), chunked).map(|need| (n, need)))
                .collect::<Result<_, _>>()
                .map_err(|e| format!("{}: {e}", gguf.display()))?
        };
        let fewer = options.fewer_sessions;
        let (budget, file) = (options.gpu_memory, gguf.file_name().map(|n| n.to_string_lossy().into_owned()));
        let (jobs, inbox) = channel::<Job>();
        let (ready, opened) = channel::<Result<Memory, String>>();
        let generated = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&generated);
        let worker = std::thread::Builder::new()
            .name("mylodon".to_owned())
            .spawn(move || {
                let mut config = GpuConfig::defaults(dir.display().to_string(), PathBuf::new(), PathBuf::new());
                config.max_seq = max_seq;
                config.lowering = card.lowering;
                let fit = fits(&card, &needs, budget, file.as_deref().unwrap_or("the model"), max_seq);
                let (sessions, mut need, free_at_open) = match fit {
                    Ok(fit) => fit,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                // A model's own word table on the card, in room nothing else needs; else in host
                // memory.
                let room = budget.map_or(free_at_open, |b| b.min(free_at_open));
                let on_card = memory::table_fits(need, table, room);
                mylodon_models::qlora::hold_word_table_on_card(on_card);
                if on_card {
                    need.weights += table;
                }
                let mut session = match GpuSession::open(&config, &dir) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return;
                    }
                };
                let taken_at_open = free_at_open.saturating_sub(gpu_free(card.lowering).unwrap_or(free_at_open));
                let memory = Memory {
                    card: card.name.clone(),
                    capability: card.capability,
                    total: card.total as u64,
                    free_at_open,
                    need,
                    taken_at_open,
                    sessions,
                };
                // A card these kernels have not been tried on proves itself before it answers anyone.
                if !card.tested
                    && let Err(e) = known_answer(&mut session)
                {
                    let _ = ready.send(Err(format!("{}: {e}", card.name)));
                    return;
                }
                let mut constraints = Constraints::new(session.token_bytes(), dir.clone());
                if sessions > 1 {
                    run_pool(&mut session, (memory, fewer), &ready, &inbox, &count, &mut constraints);
                    return;
                }
                let _ = ready.send(Ok(memory));
                // One reply at a time, in the order asked, until every handle is dropped.
                for job in inbox {
                    count.store(0, Ordering::Relaxed);
                    let Some(Job { request, mut events, cancel: flag }) = wanted(job) else { continue };
                    // A constrained reply runs as a pool of one (the grammar's masks are applied
                    // there, token by token).
                    if request.constrained() {
                        let job = Job { request, events, cancel: flag };
                        answer_pooled(&mut session, job, &count, &mut constraints);
                        continue;
                    }
                    // A panic in the engine is this request's failure, not the thread's end: the
                    // conversation the cache held is forgotten, and the next request runs whole.
                    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        answer(&mut session, &request, &flag, &count, &mut events)
                    }))
                    .unwrap_or_else(|panic| {
                        session.reset();
                        let why = panic
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_default();
                        Err(format!("internal error (the model is still usable): {why}"))
                    });
                    events(match done {
                        Ok(c) => Event::Done(c),
                        Err(e) => Event::Failed(explained(e)),
                    });
                }
            })
            .map_err(|e| format!("the worker thread: {e}"))?;
        let memory = opened.recv().map_err(|_| "the worker thread ended before the model loaded".to_owned())??;
        Ok(Self { jobs: Some(jobs), live: Arc::default(), generated, worker: Some(worker), memory, tokenizer, max_seq })
    }

    /// Ask for a reply. Returns at once; the events arrive as the reply is generated, and the
    /// channel closes after its [`Event::Done`] or [`Event::Failed`]. A request that fails
    /// [`Request::check`] is answered with an [`Event::Failed`] at once, without queueing.
    #[must_use]
    pub fn chat(&self, request: Request) -> Receiver<Event> {
        self.chat_cancellable(request).0
    }

    /// [`Self::chat`] with a handle that ends this reply alone (a client gone, a timeout).
    #[must_use]
    pub fn chat_cancellable(&self, request: Request) -> (Receiver<Event>, Canceller) {
        let (events, stream) = channel();
        let cancel = self.submit(
            request,
            Box::new(move |e| {
                let _ = events.send(e);
            }),
        );
        (stream, Canceller(cancel))
    }

    /// [`Self::chat`] as an async stream, for any runtime: `while let Some(e) = s.recv().await`.
    #[must_use]
    pub fn chat_async(&self, request: Request) -> EventStream {
        let shared = Arc::new(Mutex::new(Queue::default()));
        let sink = StreamSink(Arc::clone(&shared));
        let _ = self.submit(request, Box::new(move |e| sink.push(e)));
        EventStream { shared }
    }

    fn submit(&self, request: Request, mut events: Sink) -> Arc<AtomicBool> {
        let cancel = Arc::new(AtomicBool::new(false));
        if let Err(why) = request.check() {
            events(Event::Failed(why));
            return cancel;
        }
        {
            let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
            // Flags no job holds any more (its reply ended) leave the list.
            live.retain(|f| Arc::strong_count(f) > 1);
            live.push(Arc::clone(&cancel));
        }
        let job = Job { request, events, cancel: Arc::clone(&cancel) };
        let sent = match &self.jobs {
            Some(j) => j.send(job),
            None => Err(SendError(job)),
        };
        if let Err(SendError(mut job)) = sent {
            (job.events)(Event::Failed("the model's worker thread has ended".to_owned()));
        }
        cancel
    }

    /// Token `id`'s text (a log-probability's token, as `OpenAI` reports it).
    #[must_use]
    pub fn token_text(&self, id: u32) -> String {
        self.tokenizer.decode(&[id]).unwrap_or_default()
    }

    /// The card, and what the model was estimated to need and took of it when it opened.
    #[must_use]
    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    /// How many replies may be generated at once: [`Options::sessions`], or fewer where
    /// [`Options::fewer_sessions`] let the model open with them.
    #[must_use]
    pub fn sessions(&self) -> usize {
        self.memory.sessions
    }

    /// A conversation's most positions, prompt and reply ([`Options::max_seq`]): the context a
    /// client sees (`context_length` on `/v1/models`).
    #[must_use]
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Tokens generated so far by the reply in flight (or the last one), for progress and for
    /// timing a cancel.
    #[must_use]
    pub fn generated(&self) -> usize {
        self.generated.load(Ordering::Relaxed)
    }

    /// End every reply in flight at its next token, and every queued one before it starts (each
    /// one's [`Event::Done`] then says [`Finish::Cancelled`]). Nothing happens when none is.
    pub fn cancel(&self) {
        for f in self.live.lock().unwrap_or_else(PoisonError::into_inner).iter() {
            f.store(true, Ordering::Relaxed);
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // The reply in flight is ended, the queue closed, and the thread (which owns the GPU
        // context and the model's memory) joined.
        self.cancel();
        self.jobs = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The card a model runs on, whichever driver reaches it.
struct Card {
    name: String,
    /// An NVIDIA card's compute capability; `(0, 0)` through Vulkan.
    capability: (i32, i32),
    /// Its memory in bytes; 0 where the driver does not say.
    total: usize,
    /// The CUDA version the NVIDIA driver is for; 0 through Vulkan.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code, reason = "read by the CUDA check"))]
    driver: i32,
    /// The kernels it runs.
    lowering: Lowering,
    /// Whether the kernels' answers were checked on this card: if not, a known question is asked
    /// before the model opens ([`known_answer`]).
    tested: bool,
}

/// Where [`notice`]s go.
static NOTICE: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

/// Have `show` told what a person waiting for [`Model::open`] would want to know, such as why a first
/// start takes long. The first call decides; without one, nothing is said.
pub fn on_notice(show: fn(&str)) {
    let _ = NOTICE.set(show);
}

fn notice(text: &str) {
    if let Some(show) = NOTICE.get() {
        show(text);
    }
}

/// The number [`known_answer`] hides in its question.
const KNOWN: &str = "4071";

/// Ask the model something with one right answer, in a prompt long enough for the kernels long prompts
/// take, and check the reply: wrong arithmetic gives fluent nonsense, not an error.
fn known_answer(session: &mut GpuSession) -> Result<(), String> {
    use std::fmt::Write as _;
    let mut text = "Here is a list of boxes and their codes.\n".to_owned();
    for (i, colour) in ["red", "blue", "white", "black", "pink", "brown", "grey", "orange"].into_iter().enumerate() {
        let _ = writeln!(text, "The code of the {colour} box is {}.", 1318 + i * 1103);
    }
    let _ = writeln!(text, "The code of the green box is {KNOWN}.");
    for (i, colour) in ["silver", "gold", "purple", "yellow"].into_iter().enumerate() {
        let _ = writeln!(text, "The code of the {colour} box is {}.", 2207 + i * 1709);
    }
    text.push_str("What is the code of the green box? Reply with the number only.");
    let message = Message { role: "user".to_owned(), content: text };
    let request = Request { temperature: 0.0, thinking: Some(false), max_tokens: 48, ..Request::new(vec![message]) };
    let mut unheard: Sink = Box::new(|_| {});
    let (cancel, count) = (AtomicBool::new(false), AtomicUsize::new(0));
    // Its cache is kept for the first conversation: a second beside one just dropped may not fit.
    let reply = answer(session, &request, &cancel, &count, &mut unheard)?;
    if reply.text.contains(KNOWN) {
        return Ok(());
    }
    let said: String = reply.text.chars().take(80).collect();
    Err(format!(
        "its Vulkan driver gives wrong answers on Mylodon's kernels (a question whose answer is {KNOWN} was answered \
         {said:?}): not served"
    ))
}

/// The kernels this process serves with, from its first model on ([`card`]).
static LOWERING: std::sync::OnceLock<Lowering> = std::sync::OnceLock::new();

/// The card to serve on, checked. In a build with both drivers, CUDA where it can run and Vulkan
/// where it cannot; `MYLODON_GPU=cuda` or `vulkan` asks for one.
fn card() -> Result<Card, String> {
    let asked = std::env::var("MYLODON_GPU").unwrap_or_default().to_lowercase();
    if !matches!(asked.as_str(), "" | "cuda" | "vulkan") {
        return Err(format!("MYLODON_GPU={asked}: it is cuda or vulkan"));
    }
    let mut why = Vec::new();
    for (name, open) in [("cuda", cuda_card as fn() -> Result<Card, String>), ("vulkan", vulkan_card)] {
        if !asked.is_empty() && asked != name {
            continue;
        }
        match open() {
            Ok(card) => {
                let _ = LOWERING.set(card.lowering);
                return Ok(card);
            }
            Err(e) if e.is_empty() => {}
            Err(e) => why.push(e),
        }
    }
    Err(if why.is_empty() {
        "this build of mylodon cannot use that GPU: build it with `--features cuda` (NVIDIA) or `--features vulkan`"
            .to_owned()
    } else {
        why.join("; and through Vulkan: ")
    })
}

/// The NVIDIA card at ordinal 0: a driver, a card, both new enough. An empty error where this build
/// has no CUDA kernels.
#[cfg(feature = "cuda")]
fn cuda_card() -> Result<Card, String> {
    use mylodon_kernels::cuda::NoCard;
    let card = mylodon_kernels::cuda::card(0).map_err(|e| match e {
        NoCard::NoDriver => {
            "no NVIDIA driver is installed (nvcuda.dll / libcuda.so was not found): Mylodon runs on NVIDIA cards \
             through their driver"
                .to_owned()
        }
        NoCard::Driver(why) => format!("the NVIDIA driver found no card to use: {why}"),
    })?;
    let card = Card {
        name: card.name,
        capability: card.capability,
        total: card.total,
        driver: card.driver,
        lowering: Lowering::Nvptx,
        tested: true,
    };
    check_card(&card)?;
    Ok(card)
}

#[cfg(not(feature = "cuda"))]
fn cuda_card() -> Result<Card, String> {
    Err(String::new())
}

/// The card Vulkan would open (the high-performance one, or the one asked for), looked at without
/// opening it, which compiles its kernels. An empty error where this build has no Vulkan kernels.
#[cfg(feature = "vulkan")]
fn vulkan_card() -> Result<Card, String> {
    use mylodon_kernels::vulkan;
    let card = vulkan::card().map_err(|e| {
        format!("no Vulkan card was found: {}", vulkan::last_vulkan_error().unwrap_or_else(|| e.to_string()))
    })?;
    if let Some(why) = card.refused {
        return Err(format!("{} ({} {}): not served: {why}", card.name, card.driver, card.driver_info));
    }
    if !card.fast {
        notice(&format!(
            "{}: its driver does not offer the matrix units Mylodon's fast Vulkan kernels use, so replies will be \
             many times slower",
            card.name
        ));
    }
    Ok(Card {
        name: card.name,
        capability: (0, 0),
        total: card.memory.map_or(0, |m| usize::try_from(m.total).unwrap_or(usize::MAX)),
        driver: 0,
        lowering: Lowering::SpirV,
        tested: card.tested,
    })
}

#[cfg(not(feature = "vulkan"))]
fn vulkan_card() -> Result<Card, String> {
    Err(String::new())
}

/// Whether `card` and its driver are new enough for the kernels: the sentence that says why
/// not, if not.
#[cfg(feature = "cuda")]
fn check_card(card: &Card) -> Result<(), String> {
    let (major, minor) = card.capability;
    if card.capability < MIN_CAPABILITY {
        return Err(format!(
            "{} (compute capability {major}.{minor}) is older than Mylodon serves: it needs an NVIDIA card of the \
             RTX 30 series or newer (compute capability {}.{} and up), for bf16 tensor cores",
            card.name, MIN_CAPABILITY.0, MIN_CAPABILITY.1
        ));
    }
    if card.driver < MIN_DRIVER {
        return Err(format!(
            "the NVIDIA driver is for CUDA {}.{}; Mylodon's kernels need one for CUDA {}.{} or newer: update the driver",
            card.driver / 1000,
            card.driver % 1000 / 10,
            MIN_DRIVER / 1000,
            MIN_DRIVER % 1000 / 10
        ));
    }
    Ok(())
}

/// This process's device memory now, `(used, reserved)` bytes of the driver's pool its buffers
/// come from: unlike the card's free count, no other process moves it. `None` through Vulkan.
#[must_use]
pub fn gpu_own_bytes() -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    if LOWERING.get() != Some(&Lowering::SpirV) {
        return mylodon_kernels::cuda::Device::open(0).ok()?.pool_bytes();
    }
    None
}

/// The passes deterministic prefix reuse runs prompts in, or `None` where it is off.
#[must_use]
pub fn prefix_chunk() -> Option<usize> {
    mylodon_models::qlora::prefix_chunk()
}

/// What has run on a slower path than the engine has since this process started, and why, with how
/// often: a model whose shapes or formats a fast path does not take gives the same answers slowly, and
/// this is where that shows (`/stats`, `slow_paths`).
#[must_use]
pub fn slow_paths() -> Vec<(String, u64)> {
    mylodon_kernels::slow::report()
}

/// What the several-replies engine has done since this process started (its admissions, prefills
/// and decode steps): where a serving run's time and tokens went.
#[must_use]
pub fn pool_stats() -> mylodon_engine::PoolStats {
    mylodon_engine::pool_stats()
}

/// The card's free memory now (its context and kernels loaded first), where its driver says.
fn gpu_free(lowering: Lowering) -> Option<u64> {
    let be = mylodon_kernels::backend::Backend::open(lowering).ok()?;
    be.card_memory().map(|(free, _)| free as u64)
}

/// `asked` positions, or the fewer the model prepared at `dir` reaches: Phi-3's longrope is served
/// within its original context (4,096 for the 128k files).
fn positions(dir: &Path, asked: usize) -> Result<usize, String> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let config = mylodon_models::qlora::Config::from_hf(&v).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(config.longrope.map_or(asked, |l| asked.min(l.original)))
}

/// The first of `needs` (sessions and what they take) that fits what is free on `card` (and under
/// `budget`), with what is free.
fn fits(
    card: &Card,
    needs: &[(usize, Need)],
    budget: Option<u64>,
    file: &str,
    max_seq: usize,
) -> Result<(usize, Need, u64), String> {
    let free = gpu_free(card.lowering);
    // Vulkan may not say what is free: the budget if one was given, else the least that was asked for,
    // and the driver refuses what it cannot hold.
    if free.is_none() && card.lowering == Lowering::SpirV {
        let least = needs.last().copied().ok_or("no sessions were asked for")?;
        let (n, need) = budget.and_then(|b| needs.iter().find(|(_, need)| need.total() <= b).copied()).unwrap_or(least);
        return Ok((n, need, 0));
    }
    let free = free.ok_or_else(|| {
        format!(
            "{}: its kernels did not load ({})",
            card.name,
            last_driver_error().unwrap_or_else(|| "the driver gave no reason".to_owned())
        )
    })?;
    let room = budget.map_or(free, |b| b.min(free));
    if let Some(&(n, need)) = needs.iter().find(|(_, need)| need.total() <= room) {
        return Ok((n, need, free));
    }
    // The least that was tried is the one to explain.
    let &(sessions, need) = needs.last().ok_or("no sessions were asked for")?;
    let per_k = need.kv_cache / (max_seq as u64).max(1) * 1024;
    let limit = match budget {
        Some(b) if b < free => format!("the {} it may use (Options::gpu_memory)", memory::size(b)),
        _ => format!("the {} free of its {}", memory::size(free), memory::size(card.total as u64)),
    };
    let fewer = if sessions > 1 { "fewer sessions (`--sessions`), " } else { "" };
    Err(format!(
        "{file} needs about {} of GPU memory for {sessions} session{} of {max_seq} positions (weights {}, KV cache \
         {}, working memory {}), more than {limit} on {}: close other programs using the GPU, or try {fewer}fewer \
         positions (`--max-seq`, {} per 1,024) or a smaller file",
        memory::size(need.total()),
        if sessions == 1 { "" } else { "s" },
        memory::size(need.weights),
        memory::size(need.kv_cache),
        memory::size(need.working),
        card.name,
        memory::size(per_k),
    ))
}

/// What the serving card's driver last said went wrong.
fn last_driver_error() -> Option<String> {
    #[cfg(feature = "vulkan")]
    if LOWERING.get() == Some(&Lowering::SpirV) {
        return mylodon_kernels::vulkan::last_vulkan_error();
    }
    #[cfg(feature = "cuda")]
    return mylodon_kernels::cuda::last_driver_error();
    #[cfg(not(feature = "cuda"))]
    None
}

/// `why`, with the driver's own words where it is the bare "device error" a failed launch or
/// allocation gives.
fn explained(why: String) -> String {
    match last_driver_error() {
        Some(said) if why.ends_with("device error") => format!("{why}: {said}"),
        _ => why,
    }
}

/// `r`'s sampling, as the engine takes it.
fn sampling_of(r: &Request) -> Sampling {
    Sampling {
        temperature: r.temperature,
        top_p: r.top_p,
        seed: r.seed,
        top_k: r.top_k,
        min_p: r.min_p,
        repetition_penalty: r.repetition_penalty,
        frequency_penalty: r.frequency_penalty,
        presence_penalty: r.presence_penalty,
        penalty_last_n: r.penalty_last_n,
    }
}

/// A reply's [`Event`]s from the pool's: its sink, sure to end with a last event (a reply the
/// engine drops unanswered, as after a panic, is failed when its sink goes).
struct PoolSink {
    events: Sink,
    ended: bool,
}

impl PoolSink {
    fn send(&mut self, o: Out) {
        let e = match o {
            Out::Text(t) => Event::Text(t),
            Out::Done(d) => {
                let parts = parse_reply(&d.text);
                Event::Done(Completion {
                    text: d.text,
                    thinking: parts.thinking,
                    content: parts.content,
                    tool_calls: parts.tool_calls,
                    prompt_tokens: d.prompt_tokens,
                    completion_tokens: d.tokens,
                    first_token: d.first_token,
                    decode: d.decode,
                    finish: d.finish,
                    logprobs: d.logprobs,
                })
            }
            Out::Failed(why) => Event::Failed(explained(why)),
        };
        self.ended |= !matches!(e, Event::Text(_));
        (self.events)(e);
    }
}

impl Drop for PoolSink {
    fn drop(&mut self) {
        if !self.ended {
            (self.events)(Event::Failed("internal error (the model is still usable)".to_owned()));
        }
    }
}

/// The worker with [`Options::sessions`] above 1: replies admitted while slots are free, the
/// ones in flight stepped together, until every handle is dropped and the last reply ends.
/// The worker's constraints: the vocabulary's bytes and trie (made on first need), the grammars
/// compiled so far (their masks kept in the prepared directory, `oxicode`).
struct Constraints {
    tokens: Arc<Vec<Option<Vec<u8>>>>,
    vocab: Option<Arc<grammar::Vocab>>,
    compiled: std::collections::HashMap<String, Arc<grammar::Compiled>>,
    dir: PathBuf,
}

impl Constraints {
    fn new(tokens: Vec<Option<Vec<u8>>>, dir: PathBuf) -> Self {
        Self { tokens: Arc::new(tokens), vocab: None, compiled: std::collections::HashMap::new(), dir }
    }

    /// `r`'s constraint, if it has one.
    fn make(&mut self, r: &Request) -> Result<Option<Box<dyn Constraint>>, String> {
        let (lazy, (key, g)) = match r.grammar()? {
            Some(own) => (false, own),
            None => match r.call_grammar() {
                Some(call) => (true, call),
                None => return Ok(None),
            },
        };
        let tokens = Arc::clone(&self.tokens);
        let vocab = Arc::clone(self.vocab.get_or_insert_with(|| Arc::new(grammar::Vocab::new(&tokens))));
        let compiled = if let Some(c) = self.compiled.get(&key) {
            Arc::clone(c)
        } else {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::hash::Hash::hash(&key, &mut h);
            let path = self.dir.join(format!("grammar-{:016x}.oxi", std::hash::Hasher::finish(&h)));
            let c = Arc::new(grammar::Compiled::new(g, &vocab, Some(path)));
            self.compiled.insert(key, Arc::clone(&c));
            c
        };
        Ok(Some(if lazy {
            Box::new(grammar::Lazy::new(compiled, vocab, tokens))
        } else {
            Box::new(grammar::Json::new(compiled, vocab, tokens))
        }))
    }
}

/// `job`, unless it was cancelled while it waited in line: then it is told so, and none of its prompt is read.
fn wanted(mut job: Job) -> Option<Job> {
    if !job.cancel.load(Ordering::Relaxed) {
        return Some(job);
    }
    (job.events)(Event::Done(Completion {
        text: String::new(),
        thinking: None,
        content: String::new(),
        tool_calls: Vec::new(),
        prompt_tokens: 0,
        completion_tokens: 0,
        first_token: Duration::ZERO,
        decode: Duration::ZERO,
        finish: Finish::Cancelled,
        logprobs: Vec::new(),
    }));
    None
}

/// `job`'s [`Ask`] for the pool (its constraint made), or `None`: cancelled, or its failure told.
fn ask_of(job: Job, generated: &Arc<AtomicUsize>, constraints: &mut Constraints) -> Option<(Ask, PoolSink)> {
    let Job { request: r, events, cancel } = wanted(job)?;
    let mut sink = PoolSink { events, ended: false };
    let constraint = match constraints.make(&r) {
        Ok(c) => c,
        Err(why) => {
            sink.send(Out::Failed(why));
            return None;
        }
    };
    let ask = Ask {
        messages: r.messages.clone(),
        tools: r.tools.clone(),
        thinking: r.thinking,
        sampling: sampling_of(&r),
        max_new: r.max_tokens,
        stop: r.stop.clone(),
        logprobs: r.logprobs,
        cancel,
        generated: Arc::clone(generated),
        constraint,
    };
    Some((ask, sink))
}

/// One constrained reply on a one-reply worker: a pool of one, stepped to its end.
fn answer_pooled(session: &mut GpuSession, job: Job, generated: &Arc<AtomicUsize>, constraints: &mut Constraints) {
    let Some((ask, mut sink)) = ask_of(job, generated, constraints) else { return };
    let mut pool = match session.pool_of_one() {
        Ok(p) => p,
        Err(why) => {
            sink.send(Out::Failed(why));
            return;
        }
    };
    pool.admit(ask, Box::new(move |o| sink.send(o)));
    while pool.busy() {
        // A step that failed or panicked: the reply has been told, and the conversation is forgotten.
        let stepped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.step()));
        if !matches!(stepped, Ok(Ok(()))) {
            return;
        }
    }
    let cache = pool.into_cache();
    session.keep(cache);
}

fn run_pool(
    session: &mut GpuSession,
    (mut memory, fewer): (Memory, bool),
    ready: &Sender<Result<Memory, String>>,
    inbox: &Receiver<Job>,
    generated: &Arc<AtomicUsize>,
    constraints: &mut Constraints,
) {
    use std::sync::mpsc::TryRecvError;
    // The caches opened before the model is called ready: the estimate that chose how many can be
    // short of what the card takes, and then every request failed on a server that said it was up.
    let asked = memory.sessions;
    let mut pool = match session.pool(asked) {
        Ok(p) => p,
        Err(why) => {
            let _ = ready.send(Err(why));
            return;
        }
    };
    let slots = pool.slots();
    if slots < asked && !fewer {
        let _ = ready.send(Err(format!(
            "the card has room for {slots} session{} of this length, not {asked}: ask for {slots} (`--sessions`), for \
             fewer positions (`--max-seq`), or close other programs using the GPU",
            if slots == 1 { "" } else { "s" }
        )));
        return;
    }
    memory.sessions = slots;
    let _ = ready.send(Ok(memory));
    let mut open = true;
    loop {
        while open && pool.has_room() {
            let job = if pool.busy() {
                match inbox.try_recv() {
                    Ok(j) => j,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                }
            } else if let Ok(j) = inbox.recv() {
                j
            } else {
                open = false;
                break;
            };
            if let Some((ask, mut sink)) = ask_of(job, generated, constraints) {
                pool.admit(ask, Box::new(move |o| sink.send(o)));
            }
        }
        if pool.busy() {
            // A panic in a step drops the replies in flight (each failed by its sink) and the
            // engine goes on with a fresh pool.
            let stepped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.step()));
            if stepped.is_err() {
                drop(pool);
                pool = match session.pool(slots) {
                    Ok(p) => p,
                    Err(why) => {
                        for mut job in inbox {
                            (job.events)(Event::Failed(why.clone()));
                        }
                        return;
                    }
                };
            }
        } else if !open {
            return;
        }
    }
}

/// One request on the worker's session.
fn answer(
    session: &mut GpuSession,
    r: &Request,
    cancel: &AtomicBool,
    generated: &AtomicUsize,
    events: &mut Sink,
) -> Result<Completion, String> {
    session.serve_with(r.tools.clone(), r.thinking);
    let sampling = sampling_of(r);
    let options = ReplyOptions {
        stop: &r.stop,
        cancel: Some(cancel),
        logprobs: r.logprobs,
        generated: Some(generated),
        ..ReplyOptions::new(sampling, r.max_tokens)
    };
    let reply = session.reply_with(&r.messages, &options, |piece| events(Event::Text(piece.to_owned())))?;
    let parts = parse_reply(&reply.text);
    Ok(Completion {
        text: reply.text,
        thinking: parts.thinking,
        content: parts.content,
        tool_calls: parts.tool_calls,
        prompt_tokens: reply.prompt_tokens,
        completion_tokens: reply.tokens,
        first_token: reply.first_token,
        decode: reply.decode,
        finish: reply.finish,
        logprobs: reply.logprobs,
    })
}

/// The prepared directory for `gguf` (made if it is missing or was made from another file of
/// that name): the tokenizer, the chat template and the norm weights read out of the file once,
/// and a note naming the file its tensors are served from.
fn prepared(gguf: &Path, options: &Options) -> Result<PathBuf, String> {
    let name = gguf.file_name().ok_or_else(|| format!("{}: not a file", gguf.display()))?;
    let mut leaf = name.to_owned();
    leaf.push(".mylodon");
    let dir = match &options.cache_dir {
        Some(root) => root.join(leaf),
        None => gguf.with_file_name(leaf),
    };
    let size = std::fs::metadata(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?.len();
    // The note's `bytes` and path are this file's: the directory is current.
    let note = std::fs::read_to_string(dir.join("gguf.json")).unwrap_or_default();
    let here = std::path::absolute(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
    let current = note.contains(&format!("\"bytes\":{size}"))
        && note.contains(&format!("{:?}", here.display().to_string()))
        && dir.join("config.json").is_file()
        && dir.join("model.safetensors").is_file()
        && dir.join("tokenizer.json").is_file();
    if !current {
        let bytes = mylodon_kernels::mapped::map(gguf).map_err(|e| format!("{}: {e}", gguf.display()))?;
        mylodon_gguf::import_gguf_with(&bytes, &dir, Some(gguf))
            .map_err(|e| format!("{}: {e} (Qwen3, Llama 3 and Mistral GGUFs are served)", gguf.display()))?;
    }
    Ok(dir)
}

