//! Named chat templates as data. One renderer walks the table.

use crate::dataset::Message;

/// One chat template. The strings are the template, not a match arm per model.
pub struct ChatTemplate {
    /// Registry name.
    pub name: &'static str,
    /// Written once, before the first turn.
    pub bos: &'static str,
    /// Written before the role name.
    pub role_open: &'static str,
    /// Written after the role name, before the content.
    pub role_close: &'static str,
    /// Written after the content.
    pub turn_end: &'static str,
}

const TEMPLATES: &[ChatTemplate] = &[
    ChatTemplate {
        name: "llama-3",
        bos: "<|begin_of_text|>",
        role_open: "<|start_header_id|>",
        role_close: "<|end_header_id|>\n\n",
        turn_end: "<|eot_id|>",
    },
    ChatTemplate { name: "chatml", bos: "", role_open: "<|im_start|>", role_close: "\n", turn_end: "<|im_end|>\n" },
    ChatTemplate { name: "alpaca", bos: "", role_open: "### ", role_close: ":\n", turn_end: "\n\n" },
    ChatTemplate { name: "zephyr", bos: "", role_open: "<|", role_close: "|>\n", turn_end: "</s>\n" },
];

/// The template names in table order.
#[must_use]
pub fn names() -> Vec<&'static str> {
    TEMPLATES.iter().map(|template| template.name).collect()
}

/// Look up a template by name.
#[must_use]
pub fn get(name: &str) -> Option<&'static ChatTemplate> {
    TEMPLATES.iter().find(|template| template.name == name)
}

/// Render `messages`. `add_generation_prompt` appends an open assistant header.
#[must_use]
pub fn apply(template: &ChatTemplate, messages: &[Message], add_generation_prompt: bool) -> String {
    let mut out = String::from(template.bos);
    for message in messages {
        push_turn(&mut out, template, &message.role, &message.content);
    }
    if add_generation_prompt {
        out.push_str(template.role_open);
        out.push_str("assistant");
        out.push_str(template.role_close);
    }
    out
}

/// A turn's opening: `role_open`, the role, `role_close`.
pub(crate) fn push_turn_open(out: &mut String, template: &ChatTemplate, role: &str) {
    out.push_str(template.role_open);
    out.push_str(role);
    out.push_str(template.role_close);
}

pub(crate) fn push_turn(out: &mut String, template: &ChatTemplate, role: &str, content: &str) {
    push_turn_open(out, template, role);
    out.push_str(content);
    out.push_str(template.turn_end);
}
