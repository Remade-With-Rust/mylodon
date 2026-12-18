//! A llama.cpp `GGUF` (K-quants, `Q8_0`, `F16`, `BF16`, `F32`) read back into the directory the
//! loaders take: `config.json` and a `bf16` `model.safetensors` under Hugging Face names.
//!
//! The slow, correct road to serving a shipped `GGUF`: every tensor is dequantised on the host, by
//! the layout the writer here shares with llama-quantize, and rounded to `bf16`; `tokenizer.json`
//! and `tokenizer_config.json` (the chat template) are written from the file's own vocabulary.
//! Nothing but the one file is read.

use std::io::Write as _;
use std::path::Path;

use mylodon_core::{Bf16, Error, F16};
use mylodon_ternary::gguf::{
    Gguf, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q5_0, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0, TensorInfo, Value,
};

use super::kquant::{self, Kind};
use super::names::{GEMMA3, LLAMA, PHI3, Pair};
use super::{q5_0, q8};

/// What `import_gguf` wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportReport {
    /// `general.architecture`.
    pub arch: String,
    /// Tensors written.
    pub tensors: usize,
    /// Tensors by `GGML` type, `(type, count)`, ascending.
    pub types: Vec<(u32, usize)>,
    /// Bytes of `model.safetensors`.
    pub bytes: u64,
}

/// `hf_name` with an architecture's `extra` pairs ([`GEMMA3`]) taken before [`LLAMA`]'s.
fn hf_name_in(gguf: &str, extra: &[Pair]) -> Option<String> {
    let (prefix, rest) = match gguf.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
        Some((index, rest)) if index.parse::<usize>().is_ok() => (format!("model.layers.{index}."), rest),
        _ => (String::new(), gguf),
    };
    let pair = extra.iter().chain(LLAMA).find(|p| p.gguf == rest)?;
    Some(match pair.hf {
        "lm_head.weight" => pair.hf.to_owned(),
        hf if prefix.is_empty() => format!("model.{hf}"),
        hf => format!("{prefix}{hf}"),
    })
}

/// A tensor's values as `f32`, by its `GGML` type.
fn values(g: &Gguf<'_>, t: &TensorInfo) -> Result<Vec<f32>, Error> {
    let bytes = g.bytes_of(t).map_err(|_| Error::Format)?;
    let n = t.elements().ok_or(Error::Geometry)?;
    Ok(match t.ty {
        TYPE_F32 => bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        TYPE_F16 => bytes.as_chunks::<2>().0.iter().map(|c| F16::from_bits(u16::from_le_bytes(*c)).to_f32()).collect(),
        TYPE_BF16 => {
            bytes.as_chunks::<2>().0.iter().map(|c| Bf16::from_bits(u16::from_le_bytes(*c)).to_f32()).collect()
        }
        TYPE_Q5_0 => q5_0::dequantize(bytes, n)?,
        TYPE_Q8_0 => q8::dequantize(bytes, n)?,
        TYPE_Q4_K => kquant::dequantize(bytes, Kind::Q4, n)?,
        TYPE_Q5_K => kquant::dequantize(bytes, Kind::Q5, n)?,
        TYPE_Q6_K => kquant::dequantize(bytes, Kind::Q6, n)?,
        _ => return Err(Error::Format),
    })
}

/// `config.json` from the file's own keys, as the loaders read a Hugging Face one.
fn config_json(g: &Gguf<'_>, arch: &str, vocab: u64, tied: bool) -> Result<String, Error> {
    let key = |k: &str| g.get(&format!("{arch}.{k}")).ok_or(Error::Format);
    let int = |k: &str| key(k)?.as_u64().ok_or(Error::Format);
    let float = |k: &str| match key(k)? {
        Value::Float(v) => Ok(*v),
        _ => Err(Error::Format),
    };
    let (hidden, heads) = (int("embedding_length")?, int("attention.head_count")?);
    // The head width: its own key where the file has one (Qwen3's is not hidden / heads).
    let head_dim = int("attention.key_length").unwrap_or(hidden / heads.max(1));
    let mut config = serde_json::json!({
        "model_type": arch,
        "hidden_act": "silu",
        "attention_bias": false,
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": int("feed_forward_length")?,
        "num_hidden_layers": int("block_count")?,
        "num_attention_heads": heads,
        "num_key_value_heads": int("attention.head_count_kv").unwrap_or(heads),
        "head_dim": head_dim,
        "rms_norm_eps": float("attention.layer_norm_rms_epsilon")?,
        "rope_theta": float("rope.freq_base")?,
        "max_position_embeddings": int("context_length")?,
        "tie_word_embeddings": tied,
        "torch_dtype": "bfloat16",
    });
    if let Some(scaling) = llama3_rope(g, head_dim, float("rope.freq_base")?)? {
        config["rope_scaling"] = scaling;
    }
    if arch == "gemma3" {
        gemma3_config(&mut config, g, head_dim)?;
    }
    if arch == "phi3" {
        phi3_config(&mut config, g, head_dim)?;
    }
    for (name, k) in [("bos_token_id", "tokenizer.ggml.bos_token_id"), ("eos_token_id", "tokenizer.ggml.eos_token_id")]
    {
        if let Some(v) = g.get(k).and_then(Value::as_u64) {
            config[name] = serde_json::json!(v);
        }
    }
    serde_json::to_string_pretty(&config).map_err(|_| Error::Format)
}

/// The pairs an architecture names differently from Llama's.
fn extra_pairs(arch: &str) -> &'static [Pair] {
    match arch {
        "gemma3" => GEMMA3,
        "phi3" => PHI3,
        _ => &[],
    }
}

/// A tensor the converter wrote for the config, not the model: Llama 3's rope divisors, Phi-3's
/// longrope factors (each read into `config.json` where it is made).
fn config_tensor(arch: &str, name: &str) -> bool {
    match arch {
        "llama" => name == "rope_freqs.weight",
        "phi3" => matches!(name, "rope_factors_long.weight" | "rope_factors_short.weight"),
        _ => false,
    }
}

/// Phi-3's `config.json` (transformers' `phi3`): partial rotary from the rope's dimension count,
/// and its longrope -- the file's `rope_factors_short` / `rope_factors_long` (all ones where it has
/// none: Phi-4-mini's, as llama.cpp then runs it), the original context, the attention factor --
/// and no sliding window (the file's 262,144 is past any context).
fn phi3_config(config: &mut serde_json::Value, g: &Gguf<'_>, head_dim: u64) -> Result<(), Error> {
    let get = |k: &str| g.get(&format!("phi3.{k}"));
    let rotary = get("rope.dimension_count").and_then(Value::as_u64).unwrap_or(head_dim);
    if rotary == 0 || rotary > head_dim || !rotary.is_multiple_of(2) {
        return Err(Error::Format);
    }
    let original = get("rope.scaling.original_context_length").and_then(Value::as_u64).ok_or(Error::Format)?;
    let attn = match get("rope.scaling.attn_factor") {
        Some(Value::Float(f)) if f.is_finite() && *f > 0.0 => *f,
        None => 1.0,
        _ => return Err(Error::Format),
    };
    let pairs = usize::try_from(rotary / 2).map_err(|_| Error::Geometry)?;
    let factors = |name: &str| -> Result<Vec<f32>, Error> {
        let Some(t) = g.tensor(name) else { return Ok(vec![1.0; pairs]) };
        let v = values(g, t)?;
        if t.ty != TYPE_F32 || v.len() != pairs || v.iter().any(|f| !f.is_finite() || *f <= 0.0) {
            return Err(Error::ShapeMismatch);
        }
        Ok(v)
    };
    #[expect(clippy::cast_precision_loss, reason = "head widths are small")]
    let partial = rotary as f64 / head_dim as f64;
    let rope = serde_json::json!({
        "rope_type": "longrope", "type": "longrope", "rope_theta": config["rope_theta"],
        "short_factor": factors("rope_factors_short.weight")?, "long_factor": factors("rope_factors_long.weight")?,
        "original_max_position_embeddings": original, "attention_factor": attn, "partial_rotary_factor": partial,
    });
    config["model_type"] = "phi3".into();
    config["partial_rotary_factor"] = partial.into();
    config["original_max_position_embeddings"] = original.into();
    config["rope_scaling"] = rope.clone();
    config["rope_parameters"] = rope;
    config["sliding_window"] = serde_json::Value::Null;
    Ok(())
}

/// Gemma 3's `config.json` (transformers' `gemma3_text`) from a `gemma3` file's keys and what
/// llama.cpp fixes for the family where the file is silent: a full-attention layer every sixth
/// (`set_swa_pattern(6)`), the local layers' rope base 10,000, and attention scaled by
/// `head_dim^-1/2` (`hidden / heads` on the 27B, 62 layers).
fn gemma3_config(config: &mut serde_json::Value, g: &Gguf<'_>, head_dim: u64) -> Result<(), Error> {
    let get = |k: &str| g.get(&format!("gemma3.{k}"));
    let layers = config["num_hidden_layers"].as_u64().ok_or(Error::Format)?;
    let window = get("attention.sliding_window").and_then(Value::as_u64).ok_or(Error::Format)?;
    let theta = config["rope_theta"].clone();
    let mut full = serde_json::json!({"rope_type": "default", "rope_theta": theta});
    match get("rope.scaling.type").and_then(Value::as_str) {
        None | Some("none") => {}
        Some("linear") => {
            let factor = match get("rope.scaling.factor") {
                Some(Value::Float(f)) if *f >= 1.0 => *f,
                _ => return Err(Error::Format),
            };
            full = serde_json::json!({"rope_type": "linear", "factor": factor, "rope_theta": theta});
        }
        Some(_) => return Err(Error::Format),
    }
    let (hidden, heads) =
        (config["hidden_size"].as_u64().unwrap_or(0), config["num_attention_heads"].as_u64().unwrap_or(1));
    let scalar = if layers == 62 { hidden / heads.max(1) } else { head_dim };
    let types: Vec<&str> =
        (0..layers).map(|i| if (i + 1).is_multiple_of(6) { "full_attention" } else { "sliding_attention" }).collect();
    config["model_type"] = "gemma3_text".into();
    config["hidden_act"] = "gelu_pytorch_tanh".into();
    config["hidden_activation"] = "gelu_pytorch_tanh".into();
    config["sliding_window"] = window.into();
    config["sliding_window_pattern"] = 6.into();
    config["layer_types"] = serde_json::json!(types);
    config["query_pre_attn_scalar"] = scalar.into();
    config["rope_local_base_freq"] = 10_000.0.into();
    config["rope_parameters"] = serde_json::json!({
        "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        "full_attention": full,
    });
    config["final_logit_softcapping"] = serde_json::Value::Null;
    config["attn_logit_softcapping"] = serde_json::Value::Null;
    Ok(())
}

/// Llama 3's rope scaling, from the `rope_freqs.weight` the converter wrote in its place (each
/// frequency's divisor, `head_dim / 2` of them): the `rope_scaling` of the Llama 3.x releases
/// (`factor` 8 for 3.1, 32 for 3.2; `low_freq_factor` 1, `high_freq_factor` 4, 8192 positions)
/// whose divisors are the file's, each to `f32` rounding. `None` without the tensor; a tensor no
/// release's scaling gives is refused (a model read with the wrong rope would answer, wrongly).
fn llama3_rope(g: &Gguf<'_>, head_dim: u64, theta: f64) -> Result<Option<serde_json::Value>, Error> {
    let Some(t) = g.tensor("rope_freqs.weight") else { return Ok(None) };
    if t.ty != TYPE_F32 || t.dims.as_slice() != [head_dim / 2] || head_dim == 0 || head_dim > 1024 {
        return Err(Error::ShapeMismatch);
    }
    let stored = values(g, t)?;
    for factor in [8.0, 16.0, 32.0, 4.0, 2.0] {
        let config = serde_json::json!({
            "model_type": "llama", "hidden_size": head_dim, "num_attention_heads": 1, "head_dim": head_dim,
            "intermediate_size": 1, "num_hidden_layers": 1, "vocab_size": 1, "rms_norm_eps": 1e-5,
            "rope_theta": theta, "hidden_act": "silu",
            "rope_scaling": {"rope_type": "llama3", "factor": factor, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0, "original_max_position_embeddings": 8192},
        });
        let mut plain = config.clone();
        plain["rope_scaling"] = serde_json::Value::Null;
        let (Ok(scaled), Ok(base)) =
            (mylodon_models::qlora::Config::from_hf(&config), mylodon_models::qlora::Config::from_hf(&plain))
        else {
            return Err(Error::Format);
        };
        let ok = scaled.inv_freq().iter().zip(base.inv_freq()).zip(&stored).all(|((&s, b), &r)| {
            let want = f64::from(b) / f64::from(s);
            (f64::from(r) - want).abs() <= want * 1e-5
        });
        if ok {
            return Ok(Some(config["rope_scaling"].clone()));
        }
    }
    Err(Error::Format)
}

/// The pre-tokenizer split of a `tokenizer.ggml.pre` this reader knows (the tokenizers library's
/// regex for that family, as its `tokenizer.json` carries it).
fn pre_split(pre: &str) -> Option<&'static str> {
    match pre {
        // Qwen2 / Qwen3: digits one at a time.
        "qwen2" => Some(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        // Llama 3: digits in threes.
        "llama-bpe" => Some(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        // GPT-4o's (o200k; Phi-4-mini): cased words keep their case run, contractions attached.
        "gpt-4o" => Some(
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ),
        _ => None,
    }
}

/// `tokenizer.json` and `tokenizer_config.json` from the file's own vocabulary, merges, token
/// types and chat template: a byte-level BPE as the tokenizers library reads one. A normal token
/// (type 1) is the model's vocabulary; a control (3), user-defined (4) or unused (5) token is an
/// added token, special unless user-defined (`<think>` is text a reply shows).
fn tokenizer_files(g: &Gguf<'_>, out: &Path) -> Result<(), Error> {
    let text = |k: &str| g.get(k).and_then(Value::as_str);
    let tokens = g.strings("tokenizer.ggml.tokens").map_err(|_| Error::Format)?;
    let tokenizer = match text("tokenizer.ggml.model") {
        Some("gpt2") => byte_level_bpe(g, &tokens)?,
        Some("llama") => sentencepiece_bpe(g, &tokens)?,
        _ => return Err(Error::Format),
    };
    std::fs::write(out.join("tokenizer.json"), tokenizer.to_string()).map_err(|_| Error::Format)?;
    tokenizer_config(g, &tokens, out)
}

/// A `SentencePiece` BPE vocabulary (`tokenizer.ggml.model = "llama"`: Mistral, Llama 2, ...) as
/// the tokenizers library reads one: every piece in the vocabulary (bytes `<0xNN>` for the byte
/// fallback), the unknown and control pieces also added tokens, and the merges the file does not
/// store derived from the pieces' scores as transformers' converter derives them
/// (`generate_merges`): each split of a piece into two pieces of the vocabulary, ordered by the
/// piece's score, then the left and right parts' lengths in characters, all descending, ties in
/// vocabulary order (Mistral-7B-Instruct-v0.3: all 58,980 equal to its `tokenizer.json`'s, in
/// order). Metaspace (`▁`, prepended to the first piece), byte fallback, the decoder that undoes
/// both.
fn sentencepiece_bpe(g: &Gguf<'_>, tokens: &[&str]) -> Result<serde_json::Value, Error> {
    let scores = g.array("tokenizer.ggml.scores").map_err(|_| Error::Format)?;
    let types = g.array("tokenizer.ggml.token_type").map_err(|_| Error::Format)?;
    if types.len() != tokens.len() || scores.len() != tokens.len() {
        return Err(Error::ShapeMismatch);
    }
    let score: Vec<f64> = scores
        .iter()
        .map(|v| match v {
            Value::Float(f) if f.is_finite() => Ok(*f),
            _ => Err(Error::Format),
        })
        .collect::<Result<_, _>>()?;
    let mut ids = std::collections::HashMap::with_capacity(tokens.len());
    let mut vocab = serde_json::Map::with_capacity(tokens.len());
    let mut added = Vec::new();
    let mut unk = serde_json::Value::Null;
    for (id, (token, ty)) in tokens.iter().zip(&types).enumerate() {
        // A piece twice is refused (the vocabulary would map it to one id only).
        if ids.insert(*token, id).is_some() {
            return Err(Error::Format);
        }
        vocab.insert((*token).to_owned(), serde_json::json!(id));
        let ty = ty.as_u64().ok_or(Error::Format)?;
        if ty == 2 {
            unk = serde_json::json!(token);
        }
        if matches!(ty, 2..=4) {
            added.push(serde_json::json!({"id": id, "content": token, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": ty != 4}));
        }
    }
    // (left, right, the merged piece's score)
    let mut merges: Vec<(&str, &str, f64)> = Vec::new();
    for (piece, &s) in tokens.iter().zip(&score) {
        let start = merges.len();
        for (at, _) in piece.char_indices().skip(1) {
            let (l, r) = piece.split_at(at);
            if ids.contains_key(l) && ids.contains_key(r) {
                merges.push((l, r, s));
            }
        }
        merges[start..].sort_by_key(|(l, r, _)| (ids[l], ids[r]));
    }
    let chars = |t: &str| t.chars().count();
    merges.sort_by(|a, b| {
        b.2.total_cmp(&a.2).then_with(|| chars(b.0).cmp(&chars(a.0))).then_with(|| chars(b.1).cmp(&chars(a.1)))
    });
    // As pairs, not "left right" strings: a piece may hold a space (Gemma's runs of spaces), and
    // transformers' Gemma tokenizer takes only pairs.
    let merges: Vec<[&str; 2]> = merges.iter().map(|&(l, r, _)| [l, r]).collect();
    Ok(serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "first", "split": false},
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
        "model": {"type": "BPE", "dropout": null, "unk_token": unk, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": true, "byte_fallback": true, "ignore_merges": false,
            "vocab": vocab, "merges": merges},
    }))
}

/// A byte-level BPE vocabulary (`tokenizer.ggml.model = "gpt2"`: Qwen, Llama 3, ...) with its
/// merges and its family's pre-tokenizer split.
fn byte_level_bpe(g: &Gguf<'_>, tokens: &[&str]) -> Result<serde_json::Value, Error> {
    let text = |k: &str| g.get(k).and_then(Value::as_str);
    let split = text("tokenizer.ggml.pre").and_then(pre_split).ok_or(Error::Format)?;
    let merges = g.strings("tokenizer.ggml.merges").map_err(|_| Error::Format)?;
    let types = g.array("tokenizer.ggml.token_type").map_err(|_| Error::Format)?;
    if types.len() != tokens.len() {
        return Err(Error::ShapeMismatch);
    }
    let mut vocab = serde_json::Map::with_capacity(tokens.len());
    let mut added = Vec::new();
    for (id, (token, ty)) in tokens.iter().zip(&types).enumerate() {
        match ty.as_u64().ok_or(Error::Format)? {
            1 => {
                vocab.insert((*token).to_owned(), serde_json::json!(id));
            }
            ty => added.push(serde_json::json!({"id": id, "content": token, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": ty != 4})),
        }
    }
    // A merge whose pieces (or whose result) are not in the model's vocabulary can never apply
    // (llama.cpp never reaches it), and the tokenizers library refuses the whole file for it:
    // Phi-4-mini's file carries 17 such merges on `ï¿½`, a token of another type.
    let merges: Vec<&str> = merges
        .into_iter()
        .filter(|m| {
            m.split_once(' ').is_some_and(|(l, r)| {
                vocab.contains_key(l) && vocab.contains_key(r) && vocab.contains_key(&format!("{l}{r}"))
            })
        })
        .collect();
    let byte_level = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
        "use_regex": false});
    Ok(serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": split}, "behavior": "Isolated", "invert": false}, byte_level]},
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
            "end_of_word_suffix": "", "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
            "vocab": vocab, "merges": merges},
    }))
}

/// `tokenizer_config.json`: whether a BOS is added, the special tokens' text, the chat template.
fn tokenizer_config(g: &Gguf<'_>, tokens: &[&str], out: &Path) -> Result<(), Error> {
    let text = |k: &str| g.get(k).and_then(Value::as_str);
    let id_text = |k: &str| {
        let id = usize::try_from(g.get(k)?.as_u64()?).ok()?;
        tokens.get(id).map(|t| (*t).to_owned())
    };
    let mut config = serde_json::json!({
        "add_bos_token": matches!(g.get("tokenizer.ggml.add_bos_token"), Some(Value::Bool(true))),
        "clean_up_tokenization_spaces": false,
    });
    for (name, k) in [
        ("bos_token", "tokenizer.ggml.bos_token_id"),
        ("eos_token", "tokenizer.ggml.eos_token_id"),
        ("pad_token", "tokenizer.ggml.padding_token_id"),
    ] {
        if let Some(t) = id_text(k) {
            config[name] = serde_json::json!(t);
        }
    }
    if let Some(t) = text("tokenizer.chat_template") {
        config["chat_template"] = serde_json::json!(t);
    }
    let config = serde_json::to_string_pretty(&config).map_err(|_| Error::Format)?;
    std::fs::write(out.join("tokenizer_config.json"), config).map_err(|_| Error::Format)
}

/// The shape a tensor of `cfg`'s model has, Hugging Face's order (`[out, in]`), by its Hugging
/// Face name; `None` for a name the model does not have.
fn expected_shape(name: &str, cfg: &mylodon_models::qlora::Config) -> Option<Vec<u64>> {
    let (hid, inter, vocab) = (cfg.hidden as u64, cfg.inter as u64, cfg.vocab as u64);
    let (q, kv, head) = ((cfg.heads * cfg.head_dim) as u64, (cfg.kv_heads * cfg.head_dim) as u64, cfg.head_dim as u64);
    if let Some(rest) = name.strip_prefix("model.layers.") {
        let (index, rest) = rest.split_once('.')?;
        if index.parse::<usize>().ok()? >= cfg.layers {
            return None;
        }
        return Some(match rest {
            "input_layernorm.weight" | "post_attention_layernorm.weight" => vec![hid],
            "pre_feedforward_layernorm.weight" | "post_feedforward_layernorm.weight" if cfg.gemma.is_some() => {
                vec![hid]
            }
            "self_attn.q_proj.weight" => vec![q, hid],
            // Phi-3's fused projections: q, k, v rows back to back; gate then up.
            "self_attn.qkv_proj.weight" if cfg.longrope.is_some() => vec![q + 2 * kv, hid],
            "mlp.gate_up_proj.weight" if cfg.longrope.is_some() => vec![2 * inter, hid],
            "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => vec![kv, hid],
            "self_attn.o_proj.weight" => vec![hid, q],
            "self_attn.q_norm.weight" | "self_attn.k_norm.weight" if cfg.qk_norm => vec![head],
            "mlp.gate_proj.weight" | "mlp.up_proj.weight" => vec![inter, hid],
            "mlp.down_proj.weight" => vec![hid, inter],
            _ => return None,
        });
    }
    Some(match name {
        "model.embed_tokens.weight" | "lm_head.weight" => vec![vocab, hid],
        "model.norm.weight" => vec![hid],
        _ => return None,
    })
}

/// The file describes one model whole: its shape keys within bounds
/// ([`mylodon_models::qlora::Config::check_plausible`]), every tensor the shape the keys say,
/// in bounds, of a type read here with whole blocks to a row, none missing, none twice; its
/// vocabulary no longer than the embedding and its special ids inside it. A file from the
/// internet is refused here, before anything is written or sized from it.
fn check_whole(g: &Gguf<'_>, config: &str, extra: &[Pair]) -> Result<(), Error> {
    let v: serde_json::Value = serde_json::from_str(config).map_err(|_| Error::Format)?;
    let cfg = mylodon_models::qlora::Config::from_hf(&v)?;
    let mut seen = std::collections::HashSet::new();
    // The reader has checked the alignment is a power of two.
    let align = g.get("general.alignment").and_then(Value::as_u64).unwrap_or(32).max(1);
    for t in &g.tensors {
        // Llama 3's rope divisors, Phi-3's longrope factors: checked where the config is made.
        if (t.name == "rope_freqs.weight" && cfg.rope_scaling.is_some())
            || (cfg.longrope.is_some()
                && matches!(t.name.as_str(), "rope_factors_long.weight" | "rope_factors_short.weight"))
        {
            continue;
        }
        let name = hf_name_in(&t.name, extra).ok_or(Error::Format)?;
        let want = expected_shape(&name, &cfg).ok_or(Error::Format)?;
        let have: Vec<u64> = t.dims.iter().rev().copied().collect();
        if have != want || !seen.insert(name) {
            return Err(Error::ShapeMismatch);
        }
        let block = match t.ty {
            TYPE_F32 | TYPE_F16 | TYPE_BF16 => 1,
            TYPE_Q5_0 | TYPE_Q8_0 => 32,
            TYPE_Q4_K | TYPE_Q5_K | TYPE_Q6_K => 256,
            _ => return Err(Error::Format),
        };
        if !t.dims[0].is_multiple_of(block) {
            return Err(Error::ShapeMismatch);
        }
        // The format puts every tensor at a multiple of the file's alignment (llama.cpp refuses
        // one that is not; a misaligned offset is a file mangled or made to overlap another).
        if !t.offset.is_multiple_of(align) {
            return Err(Error::Format);
        }
        g.bytes_of(t).map_err(|_| Error::Format)?;
    }
    // No two tensors share bytes (a writer lays them one after another; overlapping data is a
    // file made so, and llama.cpp refuses it too).
    let mut spans: Vec<(u64, u64)> = g
        .tensors
        .iter()
        .map(|t| Ok((t.offset, u64::try_from(t.byte_len().ok_or(Error::Format)?).map_err(|_| Error::Format)?)))
        .collect::<Result<_, Error>>()?;
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].0.checked_add(w[0].1).is_none_or(|end| end > w[1].0)) {
        return Err(Error::Format);
    }
    // Gemma 3's two norms after attention and after the MLP besides.
    // (Phi-3: q / k / v one tensor, gate / up one.)
    let per_layer = 9 + 2 * usize::from(cfg.qk_norm) + 2 * usize::from(cfg.gemma.is_some())
        - 3 * usize::from(cfg.longrope.is_some());
    let tied = !seen.contains("lm_head.weight");
    if seen.len() != cfg.layers * per_layer + 2 + usize::from(!tied) {
        return Err(Error::ShapeMismatch);
    }
    if let Some(Value::Lazy(a)) = g.get("tokenizer.ggml.tokens")
        && a.len() > cfg.vocab
    {
        return Err(Error::ShapeMismatch);
    }
    for k in ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"] {
        if let Some(id) = g.get(k)
            && id.as_u64().is_none_or(|id| id >= cfg.vocab as u64)
        {
            return Err(Error::Format);
        }
    }
    Ok(())
}

/// `import_gguf`; with `codes` (the `GGUF`'s own path) the `Q4_K` projections are left where
/// the file holds them: `model.safetensors` gets every other tensor, and `gguf.json` names the
/// file, for a loader that serves those projections from its blocks
/// (`mylodon_models::qlora::Model::load_shards_kq4`).
///
/// # Errors
/// As `import_gguf`.
pub fn import_gguf_with(bytes: &[u8], out: &Path, codes: Option<&Path>) -> Result<ImportReport, Error> {
    import_gguf_as(bytes, out, codes, false)
}

/// [`import_gguf_with`] with `f32`: `model.safetensors` holds the weights unrounded, as the file's
/// readers give them -- the exact model, for a reference where loading the GGUF into transformers
/// would need the whole f32 model in host memory.
///
/// # Errors
/// As `import_gguf`.
#[expect(clippy::too_many_lines, reason = "one pass over the file: names, checks, then each tensor written")]
pub fn import_gguf_as(bytes: &[u8], out: &Path, codes: Option<&Path>, f32: bool) -> Result<ImportReport, Error> {
    let width = if f32 { 4 } else { 2 };
    let g = Gguf::parse_lazy(bytes).map_err(|_| Error::Format)?;
    let arch = g.get("general.architecture").and_then(Value::as_str).ok_or(Error::Format)?.to_owned();
    if !matches!(arch.as_str(), "qwen3" | "mistral" | "llama" | "gemma3" | "phi3") {
        return Err(Error::Format);
    }
    // A Llama's q / k rows as llama.cpp's converter permuted them: put back on the way out.
    let llama = arch == "llama";
    let count = |k: &str| g.get(&format!("llama.attention.{k}")).and_then(Value::as_u64);
    let heads = if llama {
        let q = count("head_count").ok_or(Error::Format)?;
        (q, count("head_count_kv").unwrap_or(q))
    } else {
        (0, 0)
    };
    let served = match codes {
        Some(_) => mylodon_models::qlora::kq4_source(bytes)?,
        None => std::collections::HashMap::new(),
    };
    let mut named = Vec::with_capacity(g.tensors.len());
    let mut types = std::collections::BTreeMap::<u32, usize>::new();
    for t in &g.tensors {
        if config_tensor(&arch, &t.name) {
            continue;
        }
        let name = hf_name_in(&t.name, extra_pairs(&arch)).ok_or(Error::Format)?;
        let n = t.elements().ok_or(Error::Geometry)?;
        t.byte_len().ok_or(Error::Format)?;
        *types.entry(t.ty).or_default() += 1;
        // Phi-3's fused projections are served as their parts (`kq4_source` splits them by rows).
        let part = name.replace("self_attn.qkv_proj", "self_attn.q_proj").replace("mlp.gate_up_proj", "mlp.gate_proj");
        if !served.contains_key(&name) && !served.contains_key(&part) {
            named.push((name, t, n));
        }
    }
    let embed = g.tensor("token_embd.weight").ok_or(Error::Format)?;
    let vocab = *embed.dims.last().ok_or(Error::Format)?;
    let tied = g.tensor("output.weight").is_none();
    let config = config_json(&g, &arch, vocab, tied)?;
    check_whole(&g, &config, extra_pairs(&arch))?;
    std::fs::create_dir_all(out).map_err(|_| Error::Format)?;
    std::fs::write(out.join("config.json"), config).map_err(|_| Error::Format)?;
    tokenizer_files(&g, out)?;
    if let Some(path) = codes {
        let path = std::path::absolute(path).map_err(|_| Error::Format)?;
        let note = serde_json::json!({"gguf": path, "bytes": bytes.len(), "q4_k_projections": served.len()});
        std::fs::write(out.join("gguf.json"), note.to_string()).map_err(|_| Error::Format)?;
    }

    let mut header = serde_json::Map::new();
    let mut at = 0usize;
    for (name, t, n) in &named {
        // GGUF writes the innermost dimension first.
        let shape: Vec<u64> = t.dims.iter().rev().copied().collect();
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": if f32 { "F32" } else { "BF16" }, "shape": shape,
                "data_offsets": [at, at + width * n]}),
        );
        at += width * n;
    }
    header.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let mut text = serde_json::Value::Object(header).to_string().into_bytes();
    text.resize(text.len().next_multiple_of(8), b' ');
    let file = std::fs::File::create(out.join("model.safetensors")).map_err(|_| Error::Format)?;
    let mut w = std::io::BufWriter::with_capacity(1 << 22, file);
    w.write_all(&(text.len() as u64).to_le_bytes()).map_err(|_| Error::Format)?;
    w.write_all(&text).map_err(|_| Error::Format)?;
    let mut buf = Vec::new();
    for (name, t, n) in &named {
        let mut wide = values(&g, t)?;
        if wide.len() != *n {
            return Err(Error::ShapeMismatch);
        }
        // llama.cpp's converter folds Gemma's `1 + w` into its norms (its graph multiplies by the
        // weight): taken back off, exactly (an f32 `w + 1` of a bf16 `w`), for the `gemma3_text`
        // modules that add it again.
        if arch == "gemma3" && name.ends_with("norm.weight") {
            for v in &mut wide {
                *v -= 1.0;
            }
        }
        let h = match name.rsplit('.').nth(1) {
            Some("q_proj") if llama => heads.0,
            Some("k_proj") if llama => heads.1,
            _ => 0,
        };
        if h > 0 {
            let rows = usize::try_from(t.dims[1]).map_err(|_| Error::Geometry)?;
            let h = usize::try_from(h).map_err(|_| Error::Geometry)?;
            let bytes: Vec<u8> = wide.iter().flat_map(|v| v.to_le_bytes()).collect();
            let back = mylodon_models::qlora::unpermute_rows(&bytes, rows, h)?;
            wide = back.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        }
        buf.clear();
        buf.reserve(width * n);
        for v in &wide {
            if f32 {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&Bf16::from_f32(*v).to_bits().to_le_bytes());
            }
        }
        w.write_all(&buf).map_err(|_| Error::Format)?;
    }
    w.flush().map_err(|_| Error::Format)?;
    Ok(ImportReport {
        arch,
        tensors: g.tensors.len(),
        types: types.into_iter().collect(),
        bytes: (8 + text.len() + at) as u64,
    })
}

