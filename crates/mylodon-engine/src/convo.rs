//! How a model's conversations are written: its own chat template (the Jinja in its
//! `tokenizer_config.json`, or one given with `--chat-template`), else a built-in one; the `BOS`
//! the tokenizer adds when the template writes none; and the tokens that end a reply.

use std::path::Path;

use mylodon_data::{ChatTemplate, HfTokenizer, Message, ModelTemplate, apply, get};

/// The template a run renders with.
pub enum Template {
    /// The model's own (or a file's) Jinja template.
    Model(Box<ModelTemplate>),
    /// A built-in one by name.
    Builtin(&'static ChatTemplate),
}

/// A model's conversation format.
pub struct Chat {
    /// The template.
    pub template: Template,
    /// Its name for the log and the run's fingerprint (`model`, `file:…`, or the built-in's).
    pub name: String,
    /// A `BOS` prepended to every sequence (a built-in template without one, when the tokenizer
    /// adds it).
    pub bos: Option<u32>,
    /// Tokens that end a reply: the tokenizer's `eos`, `generation_config.json`'s, and the
    /// end-of-turn tokens the vocabulary has.
    pub stop: Vec<u32>,
    /// The tools a served conversation offers ([`Self::serve_with`]).
    tools: Option<String>,
    /// The thinking switch a served conversation sets ([`Self::serve_with`]).
    thinking: Option<bool>,
}

fn json(path: &Path) -> serde_json::Value {
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(serde_json::Value::Null)
}

/// A render, its ids (no `BOS`) and their byte ranges in it: what a later encoding of a text
/// sharing its prefix reuses.
pub type Encoded = (String, Vec<u32>, Vec<(usize, usize)>);

impl Chat {
    /// Resolve `name` (`auto`, `model`, or a built-in), with `file` a template given explicitly.
    /// `auto` is the model's own template when it has one, else `llama-3` when the tokenizer has
    /// Llama 3's header tokens, else `chatml`.
    ///
    /// # Errors
    /// An unknown name, a template that does not compile, `model` for a model without one.
    pub fn resolve(name: &str, file: Option<&Path>, dir: &Path, tokenizer: &HfTokenizer) -> Result<Self, String> {
        let tc = json(&dir.join("tokenizer_config.json"));
        let mut stop: Vec<u32> = Vec::new();
        let mut add = |id: Option<u32>| {
            if let Some(id) = id
                && !stop.contains(&id)
            {
                stop.push(id);
            }
        };
        let text_of = |v: &serde_json::Value| v.as_str().or_else(|| v["content"].as_str()).map(str::to_owned);
        add(text_of(&tc["eos_token"]).and_then(|t| tokenizer.token_id(&t)));
        match &json(&dir.join("generation_config.json"))["eos_token_id"] {
            serde_json::Value::Array(ids) => {
                for v in ids {
                    add(v.as_u64().and_then(|n| u32::try_from(n).ok()));
                }
            }
            v => add(v.as_u64().and_then(|n| u32::try_from(n).ok())),
        }
        // (GLM ends a reply where the next turn opens: `<|user|>`, `<|observation|>`.)
        // (Llama 3 ends a message that calls a tool with `<|eom_id|>`, not its turn's `<|eot_id|>`.)
        for t in ["<|eot_id|>", "<|eom_id|>", "<|im_end|>", "</s>", "<|end|>", "<end_of_turn>", "<|user|>", "<|observation|>"] {
            add(tokenizer.token_id(t));
        }
        if let Some(path) = file {
            let source = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let t = ModelTemplate::with_tokens_of(&source, dir)?;
            return Ok(Self {
                template: Template::Model(Box::new(t)),
                name: format!("file:{}", path.display()),
                bos: None,
                stop,
                tools: None,
                thinking: None,
            });
        }
        if name == "auto" || name == "model" {
            if let Some(t) = ModelTemplate::from_dir(dir)? {
                return Ok(Self {
                    template: Template::Model(Box::new(t)),
                    name: "model".to_owned(),
                    bos: None,
                    stop,
                    tools: None,
                    thinking: None,
                });
            }
            if name == "model" {
                return Err(format!("--template model: {} has no chat_template", dir.display()));
            }
        }
        let name = if name == "auto" {
            if tokenizer.token_id("<|start_header_id|>").is_some() { "llama-3" } else { "chatml" }
        } else {
            name
        };
        let builtin = get(name).ok_or_else(|| {
            format!("unknown template {name} (auto, model, or one of {:?})", mylodon_data::names())
        })?;
        // A built-in template without a BOS: the tokenizer's, when its config adds one.
        let bos = if builtin.bos.is_empty() && tc["add_bos_token"].as_bool() == Some(true) {
            text_of(&tc["bos_token"]).and_then(|b| tokenizer.token_id(&b))
        } else {
            None
        };
        Ok(Self { template: Template::Builtin(builtin), name: name.to_owned(), bos, stop, tools: None, thinking: None })
    }

    /// The prompt for a reply to `messages`: rendered with the generation prompt and tokenized.
    ///
    /// # Errors
    /// The template's and the tokenizer's errors.
    pub fn prompt(&self, tokenizer: &HfTokenizer, messages: &[Message]) -> Result<Vec<u32>, String> {
        let text = self.prompt_text(messages)?;
        let ids = tokenizer.encode(&text).map_err(|e| format!("tokenize: {e}"))?;
        Ok(self.bos.into_iter().chain(ids).collect())
    }

    /// [`Self::prompt`]'s text, before tokenizing (its `BOS` id, if the template adds one, is
    /// [`Self::bos`]).
    ///
    /// # Errors
    /// The template's errors.
    pub fn prompt_text(&self, messages: &[Message]) -> Result<String, String> {
        Ok(match &self.template {
            Template::Model(t) => t.render_with(messages, true, self.tools.as_deref(), self.thinking)?,
            Template::Builtin(t) => apply(t, messages, true),
        })
    }

    /// The tools a served conversation offers the model (the text of a JSON array of function signatures, as
    /// the model's own template lists them), and its thinking switch (`None` leaves the
    /// template's default). A built-in template has neither.
    pub fn serve_with(&mut self, tools: Option<String>, thinking: Option<bool>) {
        (self.tools, self.thinking) = (tools, thinking);
    }
}
