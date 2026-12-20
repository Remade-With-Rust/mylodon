//! Serving needs this module and not the trainer ([`crate::gpu`], the `train` feature).

use std::path::{Path, PathBuf};

use mylodon_core::Bf16;
use mylodon_data::HfTokenizer;
use mylodon_kernels::Lowering;
use mylodon_kernels::backend::Backend;
use mylodon_models::hf;
use mylodon_models::qlora::{AdapterInit, LoraConfig, Model};

#[derive(Clone, Debug)]
#[expect(clippy::struct_excessive_bools, reason = "independent command-line switches")]
pub struct GpuConfig {
    /// A model directory, or a Hugging Face repo id already in the local cache (`HF_HOME`).
    pub model: String,
    /// The dataset: JSONL, or one JSON array (`mylodon_data::standardize`'s formats).
    pub data: PathBuf,
    /// Where the adapter is written.
    pub out: PathBuf,
    /// Chat template: `auto` (the model's own when it has one, else `llama-3` when the tokenizer
    /// has Llama 3's header tokens, else `chatml`), `model`, or a built-in name.
    pub template: String,
    /// A Jinja chat template file, used instead (`--chat-template`).
    pub chat_template: Option<PathBuf>,
    /// The sample's temperature (0: greedy).
    pub temperature: f32,
    /// The sample's nucleus (`top_p`; 1: the whole distribution).
    pub top_p: f32,
    /// Longest sequence; longer examples are truncated.
    pub max_seq: usize,
    /// Optimiser steps; `None` runs `epochs` passes over the dataset.
    pub max_steps: Option<u32>,
    /// Passes over the dataset when `max_steps` is not given.
    pub epochs: u32,
    /// Peak learning rate.
    pub learning_rate: f32,
    /// Linear warmup steps.
    pub warmup_steps: u32,
    /// Sequences per pass over the weights (one forward and backward for all of them).
    pub batch: usize,
    /// Passes per optimiser step (`batch · grad_accum` sequences a step).
    pub grad_accum: usize,
    /// Order each epoch as Hugging Face's `group_by_length` does (shuffled, then sorted by
    /// length within megabatches of `50 · batch`), so a pass pads little.
    pub group_by_length: bool,
    /// A pass's sequences back to back without padding (varlen attention, each sequence's
    /// positions restarting), the pass's tail alone padded to the trainer's bucket; off: each
    /// sequence padded to the pass's longest.
    pub padding_free: bool,
    /// With `padding_free`: the most tokens a pass takes (whole sequences; one longer is a pass
    /// alone). The step's `batch · grad_accum` sequences fill as few passes as fit. `None`: what
    /// the device's free memory holds after the load, at most 4,096 (`Model::pass_tokens_fitting`).
    pub pass_tokens: Option<usize>,
    /// `AdamW` decoupled weight decay.
    pub weight_decay: f32,
    /// `LoRA` rank.
    pub rank: usize,
    /// `lora_alpha`.
    pub alpha: f32,
    /// Seed of the adapters' initialisation and of the shuffle.
    pub seed: u64,
    /// `nvptx` (default), `nvvm` or `spirv`.
    pub lowering: Lowering,
    /// Bit-identical mode (no tensor cores; slower).
    pub exact: bool,
    /// A user prompt answered greedily after training, to show the adapter at work.
    pub sample: Option<String>,
    /// Tokens the sample may generate.
    pub sample_tokens: usize,
    /// Examples held out (the dataset's first, in file order) for the eval loss before and after.
    pub eval: usize,
    /// A PEFT adapter to start from (its rank and alpha replace `rank` and `alpha`).
    pub adapter: Option<PathBuf>,
    /// Held-out loss every this many steps (0: only before and after); the best adapter is kept
    /// in `out/best`.
    pub eval_every: u32,
    /// A checkpoint every this many steps (0: none).
    pub save_every: u32,
    /// Checkpoints kept (the newest; 0 keeps every one).
    pub save_total_limit: usize,
    /// A checkpoint to resume, or `latest` (the newest under `out`).
    pub resume: Option<String>,
    /// Direct Preference Optimisation on `prompt` / `chosen` / `rejected` rows, not SFT.
    pub dpo: bool,
    /// DPO's `β`.
    pub beta: f32,
}

impl GpuConfig {
    /// The defaults every flag starts from, for `model`, a dataset and an output directory (a
    /// caller that only serves leaves the last two empty).
    #[must_use]
    pub fn defaults(model: String, data: PathBuf, out: PathBuf) -> Self {
        Self {
            model,
            data,
            out,
            template: "auto".to_owned(),
            chat_template: None,
            temperature: 0.0,
            top_p: 1.0,
            max_seq: 2048,
            max_steps: None,
            epochs: 1,
            learning_rate: 2e-4,
            warmup_steps: 5,
            batch: 2,
            grad_accum: 4,
            group_by_length: true,
            padding_free: true,
            pass_tokens: None,
            weight_decay: 0.01,
            rank: 16,
            alpha: 16.0,
            seed: 3407,
            lowering: Lowering::Nvptx,
            exact: false,
            sample: None,
            sample_tokens: 64,
            eval: 0,
            adapter: None,
            eval_every: 0,
            save_every: 0,
            save_total_limit: 2,
            resume: None,
            dpo: false,
            beta: 0.1,
        }
    }
}

/// The model directory's `tokenizer.json`, parsed from a mapping of the file (it was read into a
/// copy first: 9 MB for Llama 3, 11 MB for Qwen3).
///
/// # Errors
/// A missing or unreadable file, as text.
pub fn load_tokenizer(dir: &Path) -> Result<HfTokenizer, String> {
    let path = dir.join("tokenizer.json");
    let bytes = mylodon_kernels::mapped::map(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    HfTokenizer::from_bytes(&bytes).map_err(|e| format!("tokenizer.json: {e}"))
}

/// Load the checkpoint onto the GPU with fresh adapters; with `--adapter`, adapters for the
/// caller to fill with it next (`load_peft`).
///
/// # Errors
/// A lowering not compiled in, an unreadable or unsupported checkpoint, device errors, as text.
pub fn load_model(c: &GpuConfig, dir: &Path, max_len: usize) -> Result<Model<Bf16>, String> {
    if !c.lowering.compiled_in() {
        return Err(format!(
            "this build lacks the {} lowering (build with `--features cuda`)",
            c.lowering.name()
        ));
    }
    if c.exact {
        mylodon_kernels::ops::set_tensor_cores(false);
    }
    let config = model_config(dir)?;
    if config["model_type"] == "bitnet" {
        eprintln!("{}: BitNet b1.58 -- its projections are made ternary as it loads", dir.display());
    } else if dir.join("gguf.json").is_file() {
        // Said where it loads, below.
    } else if !config["quantization_config"].is_object() {
        eprintln!("{}: a full-precision checkpoint -- its projections are quantised to NF4 as it loads", dir.display());
    }
    // Each shard mapped, not read into a heap copy (1.03 GB on the 1B, 5.7 GB on the 8B): the
    // load uploads straight from the mapping.
    let mut blobs = Vec::new();
    for path in hf::checkpoint_files(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        blobs.push(mylodon_kernels::mapped::map(&path).map_err(|e| format!("{}: {e}", path.display()))?);
    }
    let shards: Vec<&[u8]> = blobs.iter().map(|b| &**b).collect();
    let be = Backend::open(c.lowering).map_err(|e| format!("GPU ({}): {e}", c.lowering.name()))?;
    let lora = LoraConfig { r: c.rank, alpha: c.alpha, seed: c.seed };
    // With `--adapter` the caller loads it next (`load_peft`): no fresh adapters made and sent first.
    let init = if c.adapter.is_some() { AdapterInit::Later } else { AdapterInit::Random };
    // A served GGUF: its `Q4_K` projections read where the file holds them (`gguf.json` names it),
    // the rest from the directory's safetensors.
    let served = dir.join("gguf.json");
    #[allow(unused_mut, reason = "its checkpoint settings, under `train`")]
    let mut m = if served.is_file() {
        let v: serde_json::Value = std::fs::read_to_string(&served)
            .map_err(|e| e.to_string())
            .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
            .map_err(|e| format!("{}: {e}", served.display()))?;
        let path = PathBuf::from(v["gguf"].as_str().ok_or_else(|| format!("{}: no gguf path", served.display()))?);
        let gguf = mylodon_kernels::mapped::map(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if v["bytes"].as_u64().is_some_and(|n| n != gguf.len() as u64) {
            return Err(format!("{}: not the file {} was made from (its size differs)", path.display(), dir.display()));
        }
        let kq4 = mylodon_models::qlora::kq4_source(&gguf).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut by_type = std::collections::BTreeMap::<&str, usize>::new();
        for &(_, ty) in kq4.values() {
            *by_type
                .entry(match ty {
                    12 => "Q4_K",
                    13 => "Q5_K",
                    14 => "Q6_K",
                    8 => "Q8_0",
                    _ => "other",
                })
                .or_default() += 1;
        }
        let types: Vec<String> = by_type.iter().map(|(t, n)| format!("{n} {t}")).collect();
        eprintln!("{}: {} tensors served from {} ({})", dir.display(), kq4.len(), path.display(), types.join(", "));
        // A `Q4_K_M` file's prompts of 13-16 tokens on the decode products: 0.58-0.68 of the time
        // (Qwen3-4B, RTX 4060), 500 sums of 16 tokens 497 right either way. `Q6_K` gained less and
        // its scores did not settle it: 12 there.
        if by_type.contains_key("Q4_K") {
            mylodon_kernels::lora::set_served_many(16);
        }
        Model::<Bf16>::load_shards_kq4(be, &config, &shards, &kq4, max_len)
            .map_err(|e| format!("load {} from {}: {e}", dir.display(), path.display()))?
    } else {
        Model::<Bf16>::load_shards_for(be, &config, &shards, lora, max_len, init).map_err(|e| {
            format!("load {}: {e} (a bitsandbytes 4-bit checkpoint of a supported family is expected)", dir.display())
        })?
    };
    Ok(m)
}

/// The model's `config.json`, refused here when its architecture is not implemented.
pub(crate) fn model_config(dir: &Path) -> Result<serde_json::Value, String> {
    let path = dir.join("config.json");
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?)
            .map_err(|e| format!("{}: {e}", path.display()))?;
    mylodon_models::qlora::check_supported(&config).map_err(|e| format!("{}: {e}", path.display()))?;
    let q = &config["quantization_config"];
    let bnb = q["load_in_4bit"].as_bool() == Some(true) || q["quant_method"].as_str() == Some("bitsandbytes");
    // BitNet's online `AutoBitLinear` (`check_supported` has checked the rest of it).
    let bitnet = config["model_type"] == "bitnet" && q["quant_method"] == "bitnet";
    if q.is_object() && !bnb && !bitnet {
        return Err(format!(
            "{}: quantised as {} -- bitsandbytes 4-bit or a full-precision checkpoint is read",
            path.display(),
            q["quant_method"]
        ));
    }
    Ok(config)
}

