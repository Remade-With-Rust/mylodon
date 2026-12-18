//! JSONL conversations, standardised to role/content messages.
//!
//! Assistant content is the only span that keeps a label. Everything else is `-100`.

use mylodon_core::Error;
use serde_json::Value;

/// One turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    /// `system`, `user` or `assistant`.
    pub role: String,
    /// The turn text.
    pub content: String,
}

/// Text to token ids: the byte-level [`crate::Tokenizer`] and a model's own `tokenizer.json`
/// ([`crate::HfTokenizer`]). Special tokens written in the text are matched as themselves.
pub trait Encode {
    /// Encode `text` without adding any special token of the tokenizer's own.
    ///
    /// # Errors
    /// A tokenizer that cannot encode the text.
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error>;
}

/// A tool call as the model writes one (and its template does): `<tool_call>`, then
/// `{"name": …, "arguments": …}` in `json.dumps` spacing, name first, the arguments' keys in the
/// order given, then `</tool_call>`. `arguments` as an `OpenAI` call carries them: their JSON text
/// (a text that is not JSON kept as a string), or a JSON value; none is `{}`. Serving writes a
/// client's history with it, and training a row's calls, so both are the model's own tokens.
#[must_use]
pub fn tool_call_text(name: &str, arguments: Option<&Value>) -> String {
    let args = match arguments {
        Some(Value::String(s)) if serde_json::from_str::<Value>(s).is_ok() => s.clone(),
        Some(Value::String(s)) => Value::String(s.clone()).to_string(),
        Some(a) => a.to_string(),
        None => "{}".to_owned(),
    };
    let name = Value::String(name.to_owned()).to_string();
    let raw = format!("{{\"name\": {name}, \"arguments\": {args}}}");
    let call = crate::chat::python_json_list(&format!("[{raw}]")).ok().and_then(|mut v| v.pop()).unwrap_or(raw);
    format!("<tool_call>\n{call}\n</tool_call>")
}

