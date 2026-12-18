//! A model's own chat template — the Jinja in its `tokenizer_config.json` — rendered as
//! `transformers`' `apply_chat_template` renders it (`trim_blocks`, `lstrip_blocks`, Python's
//! string methods, `raise_exception`, `strftime_now`), and the assistant's spans of a rendered
//! conversation found by the prefix rule TRL uses: the render up to an assistant turn with the
//! generation prompt, against the render through it.

use std::fmt::Write as _;
use std::path::Path;

use minijinja::value::Value as Jv;
use minijinja::{Environment, ErrorKind};
use serde_json::Value;

use crate::dataset::Message;

/// Template renders, for the work census.
pub static RENDERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A compiled chat template and the special tokens it may write.
pub struct ModelTemplate {
    env: Environment<'static>,
    bos: String,
    eos: String,
}

fn token_text(v: &Value) -> String {
    v.as_str().or_else(|| v["content"].as_str()).unwrap_or_default().to_owned()
}

/// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
fn civil(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = u32::try_from(doy - (153 * mp + 2) / 5 + 1).unwrap_or(1);
    let m = u32::try_from(if mp < 10 { mp + 3 } else { mp - 9 }).unwrap_or(1);
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// `strftime_now(format)` as templates use it (`%d`, `%b`, `%B`, `%Y`, `%m`), in UTC.
fn strftime_now(format: &str) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (y, m, d) = civil(i64::try_from(secs / 86_400).unwrap_or(0));
    let month = MONTHS[(m as usize).saturating_sub(1) % 12];
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(ch) = chars.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('d') => {
                let _ = write!(out, "{d:02}");
            }
            Some('m') => {
                let _ = write!(out, "{m:02}");
            }
            Some('Y') => out.push_str(&y.to_string()),
            Some('b') => out.push_str(&month[..3]),
            Some('B') => out.push_str(month),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

/// JSON text laid out as Python's `json.dumps(indent=n)` lays it out: each element and member
/// on its own line, `n` spaces a level, `": "` after a key, empty containers as `[]` / `{}`; keys
/// in the order given (re-indenting the text keeps it, where a parsed map would sort it).
fn indent_json(text: &str, n: usize) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    let (mut depth, mut chars) = (0usize, text.chars().peekable());
    let newline = |out: &mut String, depth: usize| {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', depth * n));
    };
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                out.push(c);
                while let Some(s) = chars.next() {
                    out.push(s);
                    match s {
                        '\\' => out.extend(chars.next()),
                        '"' => break,
                        _ => {}
                    }
                }
            }
            '{' | '[' => {
                let close = if c == '{' { '}' } else { ']' };
                while chars.peek().is_some_and(|c| c.is_whitespace()) {
                    chars.next();
                }
                if chars.peek() == Some(&close) {
                    chars.next();
                    out.push(c);
                    out.push(close);
                } else {
                    out.push(c);
                    depth += 1;
                    newline(&mut out, depth);
                }
            }
            '}' | ']' => {
                depth = depth.saturating_sub(1);
                newline(&mut out, depth);
                out.push(c);
            }
            ',' => {
                out.push(',');
                newline(&mut out, depth);
            }
            ':' => out.push_str(": "),
            c if c.is_whitespace() => {}
            c => out.push(c),
        }
    }
    out
}

/// `tojson`'s output, refused past the render's size limit (`minijinja::check_size`).
struct BoundedJson(Vec<u8>);

impl std::io::Write for BoundedJson {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        minijinja::check_size(self.0.len().saturating_add(buf.len()))
            .map_err(|_| std::io::Error::other("tojson: past the size limit"))?;
        self.0.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// One element of a served JSON array, as Python's `json.dumps` writes it: what `tojson` gives.
#[derive(Debug)]
struct PyJson(String);

impl minijinja::value::Object for PyJson {}

/// The elements of the JSON array `text`, each re-spaced as Python's `json.dumps` writes it
/// (`", "` and `": "` between tokens, nothing else added): the keys stay in the order given, and
/// a string is kept as written.
///
/// # Errors
/// Text that is not one JSON array (brackets that do not close, a string left open).
pub fn python_json_list(text: &str) -> Result<Vec<String>, String> {
    let bad = || "tools: not a JSON array".to_owned();
    let inner = text.trim().strip_prefix('[').and_then(|t| t.strip_suffix(']')).ok_or_else(bad)?;
    let (mut out, mut cur, mut depth) = (Vec::new(), String::new(), 0usize);
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                cur.push(c);
                loop {
                    let s = chars.next().ok_or_else(bad)?;
                    cur.push(s);
                    match s {
                        '\\' => cur.push(chars.next().ok_or_else(bad)?),
                        '"' => break,
                        _ => {}
                    }
                }
            }
            c if c.is_whitespace() => {}
            ',' if depth == 0 => out.push(std::mem::take(&mut cur)),
            ',' => cur.push_str(", "),
            ':' => cur.push_str(": "),
            '{' | '[' => {
                depth += 1;
                cur.push(c);
            }
            '}' | ']' => {
                depth = depth.checked_sub(1).ok_or_else(bad)?;
                cur.push(c);
            }
            c => cur.push(c),
        }
    }
    if depth != 0 {
        return Err(bad());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// The instructions one render of a model's chat template may take: Qwen3's renders a
/// 2,000-message conversation with tools well inside it (`tests::fuel_holds_a_long_conversation`).
pub const TEMPLATE_FUEL: u64 = 2_000_000;

/// What a template may write beyond eight bytes for each byte of the conversation and tools it
/// is given.
pub const TEMPLATE_OUTPUT_BASE: usize = 1 << 20;

/// A render's output, refused past `most` bytes (the write fails, and minijinja stops there).
struct Capped {
    bytes: Vec<u8>,
    most: usize,
}

impl std::io::Write for Capped {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.bytes.len().saturating_add(buf.len()) > self.most {
            return Err(std::io::Error::other("the chat template wrote past its bound"));
        }
        self.bytes.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl ModelTemplate {
    /// Compile `source` with the tokenizer's `bos` and `eos` text.
    ///
    /// # Errors
    /// The template's syntax error, as text.
    pub fn new(source: &str, bos: &str, eos: &str) -> Result<Self, String> {
        let mut env = Environment::new();
        // A template is code from the model's file: its loops are metered, so one that runs
        // away is an error ([`TEMPLATE_FUEL`]).
        env.set_fuel(Some(TEMPLATE_FUEL));
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<Jv, minijinja::Error> {
            Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |format: String| strftime_now(&format));
        // `tojson`, as transformers' templates have it (Python's `json.dumps`): a served tool is
        // given as its own JSON text ([`PyJson`]); any other value is written the same way.
        // `indent` as transformers' has it (`json.dumps(indent=n)`: the layout serde_json's pretty
        // printer writes). Serialized under the render's size limit (a lazily repeated list
        // given to it would otherwise be materialised whole).
        env.add_filter("tojson", |v: Jv, kwargs: minijinja::value::Kwargs| -> Result<String, minijinja::Error> {
            let indent: Option<usize> = kwargs.get("indent")?;
            kwargs.assert_all_used()?;
            if let (Some(raw), None) = (v.downcast_object_ref::<PyJson>(), indent) {
                return Ok(raw.0.clone());
            }
            let bad = |e: serde_json::Error| {
                if minijinja::overflowed() {
                    minijinja::check_size(usize::MAX).unwrap_err()
                } else {
                    minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string())
                }
            };
            let mut out = BoundedJson(Vec::new());
            let compact = if let Some(raw) = v.downcast_object_ref::<PyJson>() {
                raw.0.clone()
            } else {
                serde_json::to_writer(&mut out, &v).map_err(bad)?;
                String::from_utf8(std::mem::take(&mut out.0))
                    .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?
            };
            if let Some(n) = indent {
                minijinja::check_size(compact.len().saturating_mul(n.saturating_add(2)))?;
                return Ok(indent_json(&compact, n));
            }
            out.0 = compact.into_bytes();
            let text = String::from_utf8(out.0)
                .map_err(|e| minijinja::Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            python_json_list(&format!("[{text}]"))
                .ok()
                .and_then(|mut l| l.pop())
                .ok_or_else(|| minijinja::Error::new(ErrorKind::InvalidOperation, "tojson: not JSON"))
        });
        env.add_template_owned("chat", source.to_owned()).map_err(|e| format!("chat template: {e}"))?;
        Ok(Self { env, bos: bos.to_owned(), eos: eos.to_owned() })
    }

    /// The template in `dir/tokenizer_config.json` (`chat_template`: a string, or the list whose
    /// `default` entry is taken), else in `dir/chat_template.jinja` (where transformers now saves
    /// it: GLM-4.5's checkpoints), or `None` when there is none.
    ///
    /// # Errors
    /// A config that does not parse, a template that does not compile.
    pub fn from_dir(dir: &Path) -> Result<Option<Self>, String> {
        let Ok(text) = std::fs::read_to_string(dir.join("tokenizer_config.json")) else { return Ok(None) };
        let tc: Value = serde_json::from_str(&text).map_err(|e| format!("tokenizer_config.json: {e}"))?;
        let source = match &tc["chat_template"] {
            Value::String(s) => s.clone(),
            Value::Array(list) => match list.iter().find(|t| t["name"] == "default") {
                Some(t) => token_text(&t["template"]),
                None => return Ok(None),
            },
            _ => match std::fs::read_to_string(dir.join("chat_template.jinja")) {
                Ok(source) => source,
                Err(_) => return Ok(None),
            },
        };
        Self::new(&source, &token_text(&tc["bos_token"]), &token_text(&tc["eos_token"])).map(Some)
    }

    /// [`Self::new`] with the special tokens of `dir/tokenizer_config.json`.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_tokens_of(source: &str, dir: &Path) -> Result<Self, String> {
        let tc: Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or(Value::Null);
        Self::new(source, &token_text(&tc["bos_token"]), &token_text(&tc["eos_token"]))
    }

    /// [`Self::render`] with what a serving caller sets: `tools` (the text of a JSON array of
    /// function signatures a template lists for the model, as transformers'
    /// `apply_chat_template(tools=)`; each is written as Python's `json.dumps` writes it, its
    /// keys in the order given)
    /// and `enable_thinking` (Qwen3's switch; left undefined when `None`, as when it is not
    /// passed). A tool's result is a message of role `tool`; an assistant turn that called tools
    /// carries its `<tool_call>` text in its content, as the model wrote it.
    ///
    /// # Errors
    /// As [`Self::render`].
    pub fn render_with(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        tools: Option<&str>,
        enable_thinking: Option<bool>,
    ) -> Result<String, String> {
        RENDERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let msgs: Vec<Jv> = messages
            .iter()
            .map(|m| Jv::from_iter([("role", Jv::from(m.role.as_str())), ("content", Jv::from(m.content.as_str()))]))
            .collect();
        let mut ctx = vec![
            ("messages", Jv::from(msgs)),
            ("add_generation_prompt", Jv::from(add_generation_prompt)),
            ("bos_token", Jv::from(self.bos.as_str())),
            ("eos_token", Jv::from(self.eos.as_str())),
        ];
        if let Some(tools) = tools {
            let list: Vec<Jv> = python_json_list(tools)?.into_iter().map(|t| Jv::from_object(PyJson(t))).collect();
            ctx.push(("tools", Jv::from(list)));
        }
        if let Some(on) = enable_thinking {
            ctx.push(("enable_thinking", Jv::from(on)));
        }
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        // What a template adds to a conversation is its markup: a prompt far longer than what
        // went in is a template running away. The bound holds while it runs, not only on what it
        // returns: every value it makes, everything it prints, each capture (minijinja's size
        // limit, `vendor/README.md`), so a template built to exhaust memory stops at the bound.
        let given: usize =
            messages.iter().map(|m| m.content.len() + m.role.len()).sum::<usize>() + tools.map_or(0, str::len);
        let most = TEMPLATE_OUTPUT_BASE.saturating_add(given.saturating_mul(8));
        let mut out = Capped { bytes: Vec::new(), most };
        let previous = minijinja::set_size_limit(Some(most));
        let rendered = t.render_captured_to(Jv::from_iter(ctx), &mut out).map(drop);
        let overflowed = minijinja::overflowed();
        minijinja::set_size_limit(previous);
        if overflowed || out.bytes.len() > most {
            return Err(format!(
                "chat template: it made more than the {most} bytes a template may for a conversation of {given}"
            ));
        }
        rendered.map_err(|e| format!("chat template: {e}"))?;
        String::from_utf8(out.bytes).map_err(|e| format!("chat template: {e}"))
    }

}

