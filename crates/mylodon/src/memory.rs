//! What a model needs of the card, estimated from its GGUF before anything is loaded, and the
//! card checked before that: so a machine that cannot run the model is told why in a sentence,
//! and nothing is loaded only to fail half-way.

use mylodon_ternary::gguf::{Gguf, TYPE_BF16, TYPE_F16, TYPE_F32, TYPE_Q4_K, TYPE_Q5_0, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};

/// The oldest cards served: bf16 tensor cores (`mma.sync` on bf16) arrived with compute
/// capability 8.0 (Ampere: RTX 30 series, A100).
pub const MIN_CAPABILITY: (i32, i32) = (8, 0);

/// The oldest driver: the kernels' PTX is ISA 7.4, which a CUDA 11.4 driver is the first to read.
pub const MIN_DRIVER: i32 = 11_040;

/// What a model will take of the card's memory, in bytes, estimated from its file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Need {
    /// The weights as held on the card: `Q4_K`, `Q5_K`, `Q6_K` and `Q8_0` blocks as the file
    /// holds them (`Q6_K` and `Q8_0` re-laid on whole words), the rest as bf16.
    pub weights: u64,
    /// The KV cache for `max_seq` positions (bf16 keys and values, every layer).
    pub kv_cache: u64,
    /// Working memory: activations, logits, the step's buffers.
    pub working: u64,
}

impl Need {
    /// All of it.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.weights + self.kv_cache + self.working
    }
}

/// The card and what the model took of it, as measured when it opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Memory {
    /// The card's name.
    pub card: String,
    /// Its compute capability.
    pub capability: (i32, i32),
    /// Its memory, in bytes.
    pub total: u64,
    /// Free on it when the model began to load (its context and kernels already loaded).
    pub free_at_open: u64,
    /// The estimate the load was checked against.
    pub need: Need,
    /// What opening took, measured (the weights; the KV cache and working memory are made at the
    /// first reply).
    pub taken_at_open: u64,
    /// How many replies may be generated at once (each with its own KV cache).
    pub sessions: usize,
}

/// A size for a sentence: `5.1 GB`, `730 MB`.
pub(crate) fn size(bytes: u64) -> String {
    #[expect(clippy::cast_precision_loss, reason = "a size to print")]
    let b = bytes as f64;
    if b >= 1e9 { format!("{:.1} GB", b / 1e9) } else { format!("{:.0} MB", b / 1e6) }
}

/// What `file` (a GGUF's bytes) needs at `max_seq` positions.
///
/// # Errors
/// A file that does not parse, or lacks the shape keys (`block_count`, `head_count_kv`, …).
pub fn need(file: &[u8], max_seq: usize) -> Result<Need, String> {
    need_chunked(file, max_seq, false)
}

/// [`need`], with prefix-chunked prompts (`Options::prefix_chunk`) when `chunked`: those run layer
/// by layer, each layer's expanded weights held while its passes run, so the working memory
/// counts one layer's projections in bf16 past the largest (the one a pass expands anyway).
///
/// # Errors
/// As [`need`].
pub fn need_chunked(file: &[u8], max_seq: usize, chunked: bool) -> Result<Need, String> {
    let g = Gguf::parse_lazy(file).map_err(|e| format!("not a GGUF this engine reads: {e:?}"))?;
    let arch = g.get("general.architecture").and_then(|v| v.as_str()).ok_or("no general.architecture")?.to_owned();
    let int = |k: &str| g.get(&format!("{arch}.{k}")).and_then(mylodon_ternary::gguf::Value::as_u64);
    let layers = int("block_count").ok_or("no block_count")?;
    let hidden = int("embedding_length").ok_or("no embedding_length")?;
    let heads = int("attention.head_count").ok_or("no head_count")?;
    let kv_heads = int("attention.head_count_kv").unwrap_or(heads);
    let head_dim = int("attention.key_length").unwrap_or(hidden / heads.max(1));
    let inter = int("feed_forward_length").ok_or("no feed_forward_length")?;
    let tied = g.tensor("output.weight").is_none();
    // Checked throughout: the shape keys and dimensions are the file's, and a hostile one makes
    // them overflow rather than describe a model.
    let implausible = || "its shape keys and tensor sizes do not describe a model".to_owned();
    let mut weights = 0u64;
    let mut vocab = 0u64;
    for t in &g.tensors {
        let n = t.elements().ok_or_else(implausible)? as u64;
        let bytes = t.byte_len().unwrap_or(0) as u64;
        let held = match (t.name.as_str(), t.ty) {
            // The embedding: when it is also the head (tied), its `Q6_K` blocks as the engine holds
            // them, another type expanded to bf16; when the file has its own head, read on the host
            // row by row, or held on the card where there is room past all of this ([`word_table`]).
            ("token_embd.weight", ty) => {
                vocab = n / hidden.max(1);
                match (tied, ty) {
                    (false, _) => Some(0),
                    (true, TYPE_Q6_K) if hidden <= 4096 && hidden.is_multiple_of(256) => (bytes / 210).checked_mul(224),
                    (true, _) => n.checked_mul(2),
                }
            }
            // An untied head: read from its own blocks where they are `Q4_K` / `Q6_K` (the
            // engine serves heads from their codes), else bf16 on the card.
            ("output.weight", TYPE_Q4_K) => Some(bytes),
            ("output.weight", TYPE_Q6_K) => (bytes / 210).checked_mul(224),
            ("output.weight", _) => n.checked_mul(2),
            (_, TYPE_Q4_K | TYPE_Q5_K) => Some(bytes),
            // Re-laid from 34 to 36 bytes a block.
            (_, TYPE_Q8_0) => (bytes / 34).checked_mul(36),
            // Re-laid from 210 to 224 bytes a block.
            (_, TYPE_Q6_K) => (bytes / 210).checked_mul(224),
            _ => n.checked_mul(2),
        };
        weights = held.and_then(|h| weights.checked_add(h)).ok_or_else(implausible)?;
    }
    let kv_cache = [2, max_seq as u64, kv_heads, head_dim, 2]
        .into_iter()
        .try_fold(layers, u64::checked_mul)
        .ok_or_else(implausible)?;
    let mut working = working(hidden, inter, vocab).ok_or_else(implausible)?;
    if chunked {
        working = held_layer(hidden, (heads, kv_heads, head_dim), inter)
            .and_then(|h| working.checked_add(h))
            .ok_or_else(implausible)?;
    }
    let need = Need { weights, kv_cache, working };
    need.weights.checked_add(need.kv_cache).and_then(|w| w.checked_add(need.working)).ok_or_else(implausible)?;
    Ok(need)
}

/// The card memory `file`'s own word table takes as its blocks, where the engine can look words up
/// in them there: a model with separate input and output tables, the input one `Q4_K` with whole
/// blocks a row. 0 for any other file. Not part of [`need`]: a table that does not fit past it
/// stays in host memory (as bf16, seven times the bytes), and the replies are the same.
#[must_use]
pub fn word_table(file: &[u8]) -> u64 {
    let Ok(g) = Gguf::parse_lazy(file) else { return 0 };
    match (g.tensor("token_embd.weight"), g.tensor("output.weight")) {
        (Some(t), Some(_)) if t.ty == TYPE_Q4_K && t.dims.first().is_some_and(|k| k.is_multiple_of(256)) => {
            t.byte_len().unwrap_or(0) as u64
        }
        _ => 0,
    }
}

/// The model families served through Vulkan, as `general.architecture` names them.
const VULKAN_FAMILIES: [&str; 5] = ["qwen3", "llama", "mistral", "phi3", "gemma3"];

/// Whether `file` is one Mylodon serves through Vulkan: a family and weight formats that have their
/// kernels there. By the matrices a reply multiplies, so a word table of another format is no reason
/// to refuse (it is expanded once, and [`need`] counts it so), and nor is `Q5_0`, which every card
/// serves expanded to bf16.
///
/// # Errors
/// A sentence for the user: what the file has that is not served, and what is.
pub(crate) fn vulkan_serves(file: &[u8]) -> Result<(), String> {
    let g = Gguf::parse_lazy(file).map_err(|e| format!("not a GGUF this engine reads: {e:?}"))?;
    let arch = g.get("general.architecture").and_then(|v| v.as_str()).ok_or("no general.architecture")?;
    let matrices = g.tensors.iter().filter(|t| t.dims.len() > 1).map(|t| (t.name.as_str(), t.ty));
    vulkan_takes(arch, matrices)
}

/// [`vulkan_serves`] of a family and its matrices' names and types.
fn vulkan_takes<'a>(arch: &str, matrices: impl Iterator<Item = (&'a str, u32)>) -> Result<(), String> {
    if !VULKAN_FAMILIES.contains(&arch) {
        return Err(format!(
            "{arch:?} models are not served through Vulkan yet (Qwen3, Llama 3, Mistral, Phi-3 / Phi-4-mini and \
             Gemma 3 are)"
        ));
    }
    let other = matrices
        .filter(|(name, _)| *name != "token_embd.weight")
        .find(|(_, ty)| !matches!(*ty, TYPE_Q4_K | TYPE_Q5_0 | TYPE_Q5_K | TYPE_Q6_K | TYPE_Q8_0));
    other.map_or(Ok(()), |(name, ty)| {
        Err(format!(
            "some of its weights are {} ({name}), which has no Vulkan kernels: Q4_K_M, Q5_K_M, Q6_K and Q8_0 files are \
             served",
            type_name(ty)
        ))
    })
}

/// A GGUF tensor type as file names spell it.
fn type_name(ty: u32) -> String {
    match ty {
        TYPE_F32 => "F32".to_owned(),
        TYPE_F16 => "F16".to_owned(),
        TYPE_BF16 => "BF16".to_owned(),
        other => format!("GGUF type {other}"),
    }
}

/// Whether a word table of `table` bytes goes on the card beside a model that takes `need`, of the
/// `room` it may use.
pub(crate) fn table_fits(need: Need, table: u64, room: u64) -> bool {
    table > 0 && need.total().saturating_add(table) <= room
}

/// The new ids a pass takes at once (`mylodon`'s `PREFILL_CHUNK`): a longer prompt runs in
/// passes of this many, so working memory does not grow with the prompt.
const CHUNK: u64 = 512;

/// Working memory: the greedy head screen (a byte a head weight), one pass's activations (a chunk's
/// tokens), and a fixed part. Fitted to the peaks `examples/memory.rs` measured on Qwen3 0.6B, 4B
/// and 8B at prompts of 24 to 3,016 tokens (230, 582 and 928 MiB over the weights and the KV cache;
/// this gives 313, 661 and 961), on an RTX 4060.
fn working(hidden: u64, inter: u64, vocab: u64) -> Option<u64> {
    let pass = inter.checked_mul(24)?.checked_add(hidden.checked_mul(64)?)?.checked_mul(CHUNK)?;
    vocab.checked_mul(hidden)?.checked_add(pass)?.checked_add(96 << 20)
}

/// One layer's projections expanded to bf16, less the largest: what holding a layer's weights
/// adds over expanding each in turn.
fn held_layer(hidden: u64, (heads, kv_heads, head_dim): (u64, u64, u64), inter: u64) -> Option<u64> {
    let q = hidden.checked_mul(heads.checked_mul(head_dim)?)?;
    let kv = hidden.checked_mul(kv_heads.checked_mul(head_dim)?)?;
    let ffn = hidden.checked_mul(inter)?;
    let parts = [q, kv, kv, q, ffn, ffn, ffn];
    let sum = parts.iter().try_fold(0u64, |a, &p| a.checked_add(p))?;
    let largest = parts.into_iter().max()?;
    sum.checked_sub(largest)?.checked_mul(2)
}

