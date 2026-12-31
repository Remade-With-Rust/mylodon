//! `mylodon serve` (M7): `OpenAI`'s chat-completions API over HTTP/1.1, with streaming (server-sent
//! events), tools and the constrained modes, on the standard library alone (a thread a
//! connection, keep-alive). The public surface is JSON, as `OpenAI`'s clients speak it.
//!
//! Routes: `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, and `GET /stats` (an
//! instrument: this process's device memory and the engine's admissions, prefills and steps).

use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::{Completion, Event, Finish, Message, Model, Request, ResponseFormat, ToolChoice};

/// The longest request head (request line and headers), in bytes.
const HEAD_MAX: usize = 64 << 10;
/// The largest request body, in bytes.
const BODY_MAX: usize = 16 << 20;
/// The most connections open at once: one more is told so (503) and closed.
const CONNECTIONS_MAX: usize = 256;
/// How long a connection may send nothing while a request, or the next one, is waited for.
const QUIET_MAX: Duration = Duration::from_secs(120);
/// How often a reply being waited for or made looks whether its client is still there.
const LOOK: Duration = Duration::from_millis(500);

/// A reply's events, for as long as its client stays: waiting in line and a reply sent whole write
/// nothing, so a client that left would otherwise be answered in full.
struct Heard<'a> {
    events: Receiver<Event>,
    conn: &'a TcpStream,
    looked: Instant,
}

impl<'a> Heard<'a> {
    fn new(events: Receiver<Event>, conn: &'a TcpStream) -> Self {
        Self { events, conn, looked: Instant::now() }
    }

    /// The next event (`None`: the last has been), or the error that the client has gone.
    fn next(&mut self) -> std::io::Result<Option<Event>> {
        loop {
            if self.looked.elapsed() >= LOOK {
                self.looked = Instant::now();
                if gone(self.conn) {
                    return Err(ErrorKind::ConnectionAborted.into());
                }
            }
            match self.events.recv_timeout(LOOK) {
                Ok(e) => return Ok(Some(e)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(None),
            }
        }
    }
}

/// Whether the client closed `conn` (looked at without waiting; what it sent stays unread).
fn gone(conn: &TcpStream) -> bool {
    if conn.set_nonblocking(true).is_err() {
        return true;
    }
    let seen = conn.peek(&mut [0]);
    let back = conn.set_nonblocking(false);
    back.is_err()
        || match seen {
            Ok(n) => n == 0,
            Err(e) => !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted),
        }
}

static IDS: AtomicU64 = AtomicU64::new(1);
/// The connections open now.
static OPEN: AtomicUsize = AtomicUsize::new(0);

/// One open connection's place among [`CONNECTIONS_MAX`], given back when it ends, however it ends.
struct Place;

impl Place {
    fn take() -> Option<Self> {
        let place = Self;
        // (Past the limit `place` drops here, and its count with it.)
        (OPEN.fetch_add(1, Ordering::Relaxed) < CONNECTIONS_MAX).then_some(place)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        OPEN.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Serve `model` (called `name` in responses) on `listener` until it fails.
///
/// # Errors
/// The listener's failure, as text.
pub fn serve(model: &Arc<Model>, name: &str, listener: &TcpListener) -> Result<(), String> {
    let name: Arc<str> = Arc::from(name);
    for conn in listener.incoming() {
        let mut conn = match conn {
            Ok(c) => c,
            // A client that hung up before it was accepted: its own affair, not the server's end.
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted | ErrorKind::Interrupted
                ) =>
            {
                continue;
            }
            Err(e) => return Err(format!("accept: {e}")),
        };
        // Neither side of a connection may hold its thread for ever.
        let _ = conn.set_read_timeout(Some(QUIET_MAX));
        let _ = conn.set_write_timeout(Some(QUIET_MAX));
        let Some(place) = Place::take() else {
            let _ = respond(&mut conn, 503, &error_json("too many connections are open; try again later"));
            continue;
        };
        let (model, name) = (Arc::clone(model), Arc::clone(&name));
        // (A thread the system refuses closes this connection, not the server.)
        let _ = std::thread::Builder::new().spawn(move || {
            let _place = place;
            let _ = connection(conn, &model, &name);
        });
    }
    Ok(())
}

/// One connection's requests, until it closes.
fn connection(conn: TcpStream, model: &Model, name: &str) -> std::io::Result<()> {
    let _ = conn.set_nodelay(true);
    let mut reader = BufReader::new(conn.try_clone()?);
    let mut out = conn;
    loop {
        let Some((method, path, headers)) = head(&mut reader)? else { return Ok(()) };
        let header = |k: &str| headers.iter().find(|(h, _)| h.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str());
        let length: usize = header("content-length").and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        if length > BODY_MAX {
            respond(&mut out, 413, &error_json("the request body is too large"))?;
            return Ok(());
        }
        // Room as the body arrives, not for what its header promises.
        let mut body = Vec::new();
        if (&mut reader).take(length as u64).read_to_end(&mut body)? < length {
            return Ok(());
        }
        let close = header("connection").is_some_and(|v| v.eq_ignore_ascii_case("close"));
        match (method.as_str(), path.split('?').next().unwrap_or("")) {
            ("GET", "/health") => respond(&mut out, 200, &json!({"status": "ok"}))?,
            ("GET", "/stats") => respond(&mut out, 200, &stats_json())?,
            ("GET", "/v1/models") => respond(
                &mut out,
                200,
                &json!({"object": "list", "data": [{
                    "id": name,
                    "object": "model",
                    "created": now(),
                    "owned_by": "mylodon",
                    "context_length": model.max_seq(),
                }]}),
            )?,
            ("POST", "/v1/chat/completions") => match serde_json::from_slice::<Value>(&body) {
                Ok(v) => chat(&mut out, model, name, &v)?,
                Err(e) => respond(&mut out, 400, &error_json(&format!("the body is not JSON: {e}")))?,
            },
            _ => respond(&mut out, 404, &error_json(&format!("no route {method} {path}")))?,
        }
        if close {
            return Ok(());
        }
    }
}

type Head = (String, String, Vec<(String, String)>);

/// The next request's line and headers (`None`: the connection closed), of at most [`HEAD_MAX`]
/// bytes together: no more than that is read, or kept, of a line that does not end.
fn head(reader: &mut impl BufRead) -> std::io::Result<Option<Head>> {
    let mut reader = reader.take(HEAD_MAX as u64);
    let too_large = || std::io::Error::other("the request head is too large");
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return if reader.limit() == 0 { Err(too_large()) } else { Ok(None) };
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or("").to_owned(), parts.next().unwrap_or("").to_owned());
    let mut headers = Vec::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 {
            return if reader.limit() == 0 { Err(too_large()) } else { Ok(None) };
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
    Ok(Some((method, path, headers)))
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// `GET /stats`: this process's device memory (the driver pool its buffers come from) and what the
/// engine has done since it started.
fn stats_json() -> Value {
    let p = crate::pool_stats();
    let (used, reserved) = crate::gpu_own_bytes().map_or((Value::Null, Value::Null), |(u, r)| (json!(u), json!(r)));
    json!({
        "gpu_used_bytes": used,
        "gpu_reserved_bytes": reserved,
        "admits": p.admits,
        "prompt_tokens": p.prompt_tokens,
        "reused_tokens": p.reused_tokens,
        "shared_tokens": p.shared_tokens,
        "prefill_tokens": p.prefill_tokens,
        "prefill_ns": p.prefill_ns,
        "stall_ns": p.stall_ns,
        "steps": p.steps,
        "step_rows": p.step_rows,
        "step_ns": p.step_ns,
        "slow_paths": crate::slow_paths().into_iter().map(|(path, n)| json!({"path": path, "count": n})).collect::<Vec<_>>(),
    })
}

/// An error body as `OpenAI` writes one; a conversation longer than the context carries its code
/// (`context_length_exceeded`), which clients read to shorten it.
fn error_json(message: &str) -> Value {
    if message.contains("the context is full") {
        return json!({"error": {"message": message, "type": "invalid_request_error", "code": "context_length_exceeded"}});
    }
    json!({"error": {"message": message, "type": "invalid_request_error"}})
}

fn respond(out: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let text = body.to_string();
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        503 => "Service Unavailable",
        _ => "Error",
    };
    write!(
        out,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}",
        text.len()
    )?;
    out.flush()
}

/// A message's text: a string, or an array of `{"type": "text", "text": ...}` parts.
fn text_of(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect(),
        _ => String::new(),
    }
}

/// An `OpenAI` chat-completions body as a [`Request`].
#[allow(clippy::many_single_char_names, reason = "the body and its parts")]
fn request_of(v: &Value) -> Result<(Request, bool, bool), String> {
    let msgs = v.get("messages").and_then(Value::as_array).ok_or("messages: an array is required")?;
    let mut messages = Vec::with_capacity(msgs.len());
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).ok_or("a message without a role")?;
        let mut content = text_of(m.get("content"));
        // An assistant turn's tool calls: written back as the model wrote them (name first, its
        // spacing, the arguments as this server handed them out), so the history's tokens are the
        // ones the model made and the cached prefix still holds.
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                let f = c.get("function").unwrap_or(c);
                let name = f.get("name").and_then(Value::as_str).unwrap_or("");
                if !content.is_empty() {
                    content.push('\n');
                }
                content.push_str(&mylodon_data::tool_call_text(name, f.get("arguments")));
            }
        }
        let role = if role == "developer" { "system" } else { role };
        messages.push(Message { role: role.into(), content });
    }
    let mut r = Request::new(messages);
    let f = |k: &str| v.get(k).and_then(Value::as_f64);
    #[expect(clippy::cast_possible_truncation, reason = "sampling parameters")]
    {
        r.temperature = f("temperature").map_or(1.0, |t| t as f32);
        r.top_p = f("top_p").map_or(1.0, |t| t as f32);
        r.frequency_penalty = f("frequency_penalty").map_or(0.0, |t| t as f32);
        r.presence_penalty = f("presence_penalty").map_or(0.0, |t| t as f32);
        r.min_p = f("min_p").map_or(0.0, |t| t as f32);
        // Not OpenAI's, as `min_p` and `top_k` are not: the name vLLM and transformers give it.
        r.repetition_penalty = f("repetition_penalty").map_or(1.0, |t| t as f32);
    }
    if let Some(k) = v.get("top_k").and_then(Value::as_u64) {
        r.top_k = usize::try_from(k).unwrap_or(0);
    }
    if let Some(n) = v.get("max_completion_tokens").or_else(|| v.get("max_tokens")).and_then(Value::as_u64) {
        r.max_tokens = usize::try_from(n).unwrap_or(usize::MAX);
    } else {
        r.max_tokens = 2048;
    }
    if let Some(s) = v.get("seed").and_then(Value::as_u64) {
        r.seed = s;
    }
    r.stop = match v.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
        _ => Vec::new(),
    };
    if v.get("logprobs").and_then(Value::as_bool) == Some(true) {
        r.logprobs = Some(v.get("top_logprobs").and_then(Value::as_u64).map_or(0, |n| usize::try_from(n).unwrap_or(0)));
    }
    if v.get("n").and_then(Value::as_u64).is_some_and(|n| n != 1) {
        return Err("n: one choice a request".to_owned());
    }
    // The template's thinking switch: llama.cpp's `chat_template_kwargs`, or at the top.
    r.thinking = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .or_else(|| v.get("enable_thinking"))
        .and_then(Value::as_bool)
        // `OpenAI`'s `reasoning_effort`: `none` or `minimal` is no thinking (the others leave the
        // template's default; there is no budget yet).
        .or_else(|| match v.get("reasoning_effort").and_then(Value::as_str) {
            Some("none" | "minimal") => Some(false),
            _ => None,
        });
    let tools = v.get("tools").and_then(Value::as_array).filter(|t| !t.is_empty());
    r.tools = tools.map(|t| Value::Array(t.clone()).to_string());
    r.tool_choice = match v.get("tool_choice") {
        Some(Value::String(s)) if s == "required" => ToolChoice::Required,
        Some(Value::String(s)) if s == "none" => {
            r.tools = None;
            ToolChoice::Auto
        }
        Some(Value::Object(o)) => match o.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
            Some(n) => ToolChoice::Function(n.to_owned()),
            None => ToolChoice::Auto,
        },
        _ => ToolChoice::Auto,
    };
    r.response_format = match v.get("response_format").and_then(|f| f.get("type")).and_then(Value::as_str) {
        Some("json_object") => ResponseFormat::JsonObject,
        Some("json_schema") => {
            let schema = v
                .pointer("/response_format/json_schema/schema")
                .ok_or("response_format json_schema: json_schema.schema is required")?;
            ResponseFormat::JsonSchema(schema.to_string())
        }
        _ => ResponseFormat::Text,
    };
    let stream = v.get("stream").and_then(Value::as_bool) == Some(true);
    let usage = v.pointer("/stream_options/include_usage").and_then(Value::as_bool) == Some(true);
    r.check()?;
    Ok((r, stream, usage))
}

fn finish_reason(c: &Completion) -> &'static str {
    if !c.tool_calls.is_empty() {
        "tool_calls"
    } else if c.finish == Finish::Length {
        "length"
    } else {
        "stop"
    }
}

fn tool_calls_json(c: &Completion, id: u64) -> Vec<Value> {
    c.tool_calls
        .iter()
        .enumerate()
        .map(|(i, t)| {
            json!({"index": i, "id": format!("call_{id}_{i}"), "type": "function",
                   "function": {"name": t.name, "arguments": t.arguments_text}})
        })
        .collect()
}

fn logprobs_json(model: &Model, c: &Completion) -> Value {
    let one = |id: u32, lp: f32| {
        let t = model.token_text(id);
        json!({"token": t, "logprob": lp, "bytes": t.as_bytes()})
    };
    let content: Vec<Value> = c
        .logprobs
        .iter()
        .map(|l| {
            let mut e = one(l.id, l.logprob);
            e["top_logprobs"] = Value::Array(l.top.iter().map(|&(id, lp)| one(id, lp)).collect());
            e
        })
        .collect();
    json!({"content": content})
}

/// Under `tool_choice` `auto`, which tools a call is held to (`mylodon.tools_held`: their schema)
/// and which only to their name and a JSON object (`mylodon.tools_loose`: each with why its schema
/// made no grammar); an extension field, which `OpenAI` clients pass over.
fn hold_json(h: &crate::grammar::ToolHold) -> Value {
    let loose: Vec<Value> = h.loose.iter().map(|(n, why)| json!({"name": n, "why": why})).collect();
    json!({"tools_held": h.held, "tools_loose": loose})
}

/// `body`'s `mylodon` field: the tool hold, where there is one ([`hold_json`]).
fn add_hold(body: &mut Value, hold: Option<&Value>) {
    if let Some(h) = hold {
        body["mylodon"] = h.clone();
    }
}

fn usage(c: &Completion) -> Value {
    json!({"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
           "total_tokens": c.prompt_tokens + c.completion_tokens})
}

/// One chat completion, whole or streamed.
fn chat(out: &mut TcpStream, model: &Model, name: &str, v: &Value) -> std::io::Result<()> {
    let (request, stream, include_usage) = match request_of(v) {
        Ok(r) => r,
        Err(e) => return respond(out, 400, &error_json(&e)),
    };
    let logprobs = request.logprobs.is_some();
    let hold = request.tool_hold().map(|h| hold_json(&h));
    let id = IDS.fetch_add(1, Ordering::Relaxed);
    let (events, cancel) = model.chat_cancellable(request);
    if !stream {
        let conn = out.try_clone()?;
        let mut events = Heard::new(events, &conn);
        while let Some(e) = events.next().inspect_err(|_| cancel.cancel())? {
            match e {
                Event::Text(_) => {}
                Event::Failed(why) => return respond(out, 400, &error_json(&why)),
                Event::Done(c) => {
                    let calls = tool_calls_json(&c, id);
                    let mut message = json!({"role": "assistant",
                        "content": if c.content.is_empty() && !calls.is_empty() { Value::Null } else { Value::String(c.content.clone()) }});
                    if !calls.is_empty() {
                        message["tool_calls"] = Value::Array(calls);
                    }
                    if let Some(t) = &c.thinking {
                        message["reasoning_content"] = Value::String(t.clone());
                    }
                    let mut choice = json!({"index": 0, "message": message, "finish_reason": finish_reason(&c)});
                    if logprobs {
                        choice["logprobs"] = logprobs_json(model, &c);
                    }
                    let mut body = json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion", "created": now(),
                        "model": name, "choices": [choice], "usage": usage(&c)});
                    add_hold(&mut body, hold.as_ref());
                    return respond(out, 200, &body);
                }
            }
        }
        return respond(out, 400, &error_json("the reply ended without a result"));
    }
    write!(
        out,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"
    )?;
    let created = now();
    let send = |out: &mut TcpStream,
                delta: Value,
                finish: Option<&str>,
                extra: Option<(&str, Value)>|
     -> std::io::Result<()> {
        let mut chunk = json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion.chunk", "created": created,
            "model": name, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
        if let Some((k, x)) = extra {
            chunk[k] = x;
        }
        sse(out, &chunk.to_string())
    };
    let mut split = Splitter::default();
    let go = |out: &mut TcpStream| -> std::io::Result<()> {
        send(out, json!({"role": "assistant", "content": ""}), None, None)?;
        let conn = out.try_clone()?;
        let mut events = Heard::new(events, &conn);
        while let Some(e) = events.next()? {
            match e {
                Event::Text(piece) => {
                    for (field, text) in split.push(&piece) {
                        send(out, json!({ field: text }), None, None)?;
                    }
                }
                Event::Failed(why) => {
                    sse(out, &error_json(&why).to_string())?;
                    break;
                }
                Event::Done(c) => {
                    for (field, text) in split.end() {
                        send(out, json!({ field: text }), None, None)?;
                    }
                    let calls = tool_calls_json(&c, id);
                    if !calls.is_empty() {
                        send(out, json!({"tool_calls": calls}), None, None)?;
                    }
                    let lp = logprobs.then(|| ("logprobs", logprobs_json(model, &c)));
                    let mut last = json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion.chunk", "created": created,
                        "model": name, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason(&c)}]});
                    if let Some((_, l)) = lp {
                        last["choices"][0]["logprobs"] = l;
                    }
                    add_hold(&mut last, hold.as_ref());
                    sse(out, &last.to_string())?;
                    if include_usage {
                        let u = json!({"id": format!("chatcmpl-{id}"), "object": "chat.completion.chunk", "created": created,
                            "model": name, "choices": [], "usage": usage(&c)});
                        sse(out, &u.to_string())?;
                    }
                }
            }
        }
        sse(out, "[DONE]")?;
        out.write_all(b"0\r\n\r\n")?;
        out.flush()
    };
    let r = go(out);
    // A client gone: its reply ends at its next token, or never starts.
    if r.is_err() {
        cancel.cancel();
    }
    r
}

/// One server-sent event (`data: …`) as one chunk of the chunked body.
fn sse(out: &mut TcpStream, data: &str) -> std::io::Result<()> {
    let event = format!("data: {data}\n\n");
    write!(out, "{:x}\r\n{event}\r\n", event.len())?;
    out.flush()
}

/// A streamed reply's text routed as it comes: a leading `<think>` block to `reasoning_content`,
/// then `content`, until a `<tool_call>` begins (the calls go out parsed, at the end). A piece
/// that could be the start of a tag is held until it cannot.
#[derive(Default)]
struct Splitter {
    held: String,
    seen: usize,
    thinking: bool,
    tools: bool,
}

impl Splitter {
    fn push(&mut self, piece: &str) -> Vec<(&'static str, String)> {
        self.held.push_str(piece);
        self.drain(false)
    }

    fn end(&mut self) -> Vec<(&'static str, String)> {
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        loop {
            if self.tools {
                self.held.clear();
                return out;
            }
            // At the reply's start: a thinking block?
            if self.seen == 0 && !self.thinking {
                let t = self.held.trim_start();
                if t.starts_with("<think>") {
                    let at = self.held.find("<think>").unwrap_or(0) + "<think>".len();
                    self.held.drain(..at);
                    self.thinking = true;
                    continue;
                }
                if !last && "<think>".starts_with(t) && !t.is_empty() {
                    return out;
                }
            }
            let (tag, field) =
                if self.thinking { ("</think>", "reasoning_content") } else { ("<tool_call>", "content") };
            if let Some(at) = self.held.find(tag) {
                let before: String = self.held.drain(..at).collect();
                self.held.drain(..tag.len());
                if !before.is_empty() {
                    out.push((field, before));
                }
                self.seen += 1;
                if self.thinking {
                    self.thinking = false;
                } else {
                    self.tools = true;
                }
                continue;
            }
            // What could still be the tag's start stays held.
            let keep =
                if last { 0 } else { (1..tag.len()).rev().find(|&n| self.held.ends_with(&tag[..n])).unwrap_or(0) };
            let n = self.held.len() - keep;
            if n > 0 && self.held.is_char_boundary(n) {
                let text: String = self.held.drain(..n).collect();
                self.seen += text.len();
                out.push((field, text));
            }
            return out;
        }
    }
}

