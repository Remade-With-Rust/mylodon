//! A Llama-architecture model with `QLoRA` adapters, on any [`Backend`] — the first real model.
//!
//! Every tensor operation of the forward and backward is one of the kernel ops in `mylodon-kernels`
//! (the census counts each), so the same code trains on the CPU (S11), on CUDA through either PTX
//! module, and on Vulkan.
//!
//! ```text
//! h1 = rms(x);  q, k, v = LoRA_QKV(h1);  q, k = rope(q), rope(k)
//! a = flash_attention(q, k, v, causal);  x2 = x + LoRA_W(a)
//! h2 = rms(x2); x3 = x2 + LoRA_MLP(h2)                        (SwiGLU)
//! loss = fused_linear_cross_entropy(rms(x_L), lm_head)          (tied to the embedding)
//! ```
//!
//! Weights load from a `*-bnb-4bit` checkpoint (the M3 reader); the adapters follow PEFT's
//! initialisation (`A ~ U(±1/√in)`, `B = 0`), are kept as `f32` masters on the host, and are cast
//! to the compute dtype for every step. The optimiser is `AdamW` on the masters. Offloaded
//! checkpointing keeps only each layer's input — on the host — and recomputes the layer during
//! backward.

#![allow(clippy::many_single_char_names, reason = "the names are the maths: x, h, q, k, v, a, b, s")]
#![allow(
    clippy::trivially_copy_pass_by_ref,
    reason = "`Backend`'s size depends on the compiled lowerings; it is taken by reference on every build"
)]

use mylodon_core::kernel::activation::Gate;
use mylodon_core::kernel::attention::Params;
use mylodon_core::kernel::rms_norm::Variant;
use mylodon_core::{Bf16, Element, Error, F16};
use mylodon_kernels::Lowering;
use mylodon_kernels::backend::{Backend, Buffer, HeadScreen, HeadWeight, NormAfter, Parked, Part};
use mylodon_kernels::lora::{self, Adapter, Linear, Mlp, MlpSaved, Qkv, Weight};
use mylodon_kernels::ops::{self, Attention};
use mylodon_kernels::quant4::{self, Absmax, Nested, Quant4};
use mylodon_kernels::slow;
use mylodon_kernels::wave1::{self, RopeShape, Wave};
use mylodon_quant::bnb_format::Tensors;
use mylodon_quant::{FP4, NF4, QuantState, QuantType, bnb_format};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;

/// Llama 3's `RoPE` frequency scaling (`rope_scaling.rope_type = "llama3"`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Llama3Rope {
    /// `factor`.
    pub factor: f64,
    /// `low_freq_factor`.
    pub low_freq_factor: f64,
    /// `high_freq_factor`.
    pub high_freq_factor: f64,
    /// `original_max_position_embeddings`.
    pub original_max_positions: f64,
}

/// The decoder families this model implements: Llama's layer, and those that differ from it only
/// where [`Config`] says (Mistral: a sliding window and its own head; Qwen3: a per-head `RMSNorm`
/// on `q` and `k` before rope; GLM-4-MoE: biases on `q`, `k`, `v`, rope on part of each head, and
/// a mixture of experts in every layer past the first few).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// `LlamaForCausalLM` (Llama 2 / 3, `SmolLM`, …).
    Llama,
    /// `MistralForCausalLM`.
    Mistral,
    /// `Qwen3ForCausalLM`.
    Qwen3,
    /// `Glm4MoeForCausalLM` (GLM-4.5 / 4.6 and their smaller kin).
    Glm4Moe,
    /// `BitNetForCausalLM` (`BitNet` b1.58): Llama with ternary projections quantised from the
    /// checkpoint's weights at load, every projection's input quantised to 8 bits a token, a
    /// `relu2` gate, and an `RMSNorm` before `o_proj` and before `down_proj`.
    BitNet,
    /// `Gemma3ForCausalLM` (`gemma3_text`): [`Gemma3`]'s differences from Llama. Served, not
    /// trained (its backward is refused).
    Gemma3,
    /// `Phi3ForCausalLM` (Phi-3 / 3.5 / 4-mini): Llama with `q`, `k`, `v` as one projection and
    /// the gate and up as one (split at load), [`LongRope`] and, on Phi-4-mini, partial rotary.
    Phi3,
}

/// Phi-3's longrope: each turned pair's frequency divided by its `short_factor` (the factors for
/// a context within `original`; past it transformers takes `long_factor`, so the context is held
/// within it here), and the tables scaled by `attn`.
#[derive(Debug, Clone, PartialEq)]
pub struct LongRope {
    /// `short_factor`, one a turned pair.
    pub short: Vec<f32>,
    /// `long_factor`.
    pub long: Vec<f32>,
    /// `original_max_position_embeddings`.
    pub original: usize,
    /// `attention_factor`: cos and sin scaled by it.
    pub attn: f64,
}

/// Gemma 3's differences from Llama: `RMSNorm`s scaling by `1 + w` (q / k norms included), a norm
/// after attention and after the MLP as well as before each, the embedding scaled by
/// `sqrt(hidden)`, a `GELU`-tanh gate, attention scaled by `query_pre_attn_scalar^-1/2`, and
/// local layers attending to a `window` of positions with their own rope base, a full layer
/// every few.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma3 {
    /// Per layer: attends to every position (`full_attention`), else to the last `window`.
    pub full: Vec<bool>,
    /// `sliding_window`.
    pub window: usize,
    /// The local layers' rope base (`rope_local_base_freq`, or `rope_parameters`'
    /// `sliding_attention`).
    pub local_rope_theta: f64,
    /// The full layers' linear rope scaling factor (1 for none: the 1B; 8 for the 4B and up).
    pub full_rope_factor: f64,
    /// `query_pre_attn_scalar`.
    pub query_scalar: f64,
}

/// GLM-4-MoE's mixture of experts (`Glm4MoeMoE`): `experts` routed `SwiGLU` experts of width
/// `inter`, `top_k` chosen a token by a sigmoid router (its correction bias choosing, not weighing;
/// the choice limited to the best `topk_groups` of `groups` groups), the chosen weights normalised
/// when `norm_topk` and scaled by `scale`; and a shared expert of width `inter · shared` every
/// token takes. Layers before `first_dense` are dense.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeConfig {
    /// `n_routed_experts`.
    pub experts: usize,
    /// `num_experts_per_tok`.
    pub top_k: usize,
    /// `moe_intermediate_size`.
    pub inter: usize,
    /// `n_shared_experts`.
    pub shared: usize,
    /// `first_k_dense_replace`.
    pub first_dense: usize,
    /// `n_group`.
    pub groups: usize,
    /// `topk_group`.
    pub topk_groups: usize,
    /// `norm_topk_prob`.
    pub norm_topk: bool,
    /// `routed_scaling_factor`.
    pub scale: f32,
}

/// The architecture, from an HF `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// The decoder family (`model_type`).
    pub family: Family,
    /// `tie_word_embeddings`: the loss head is the embedding; otherwise `lm_head.weight`.
    pub tied: bool,
    /// `sliding_window` (Mistral), 0 for none.
    pub window: usize,
    /// `hidden_size`.
    pub hidden: usize,
    /// `intermediate_size`.
    pub inter: usize,
    /// `num_hidden_layers`.
    pub layers: usize,
    /// `num_attention_heads`.
    pub heads: usize,
    /// `num_key_value_heads`.
    pub kv_heads: usize,
    /// `head_dim`.
    pub head_dim: usize,
    /// `vocab_size`.
    pub vocab: usize,
    /// `rms_norm_eps`.
    pub rms_eps: f32,
    /// `rope_theta`.
    pub rope_theta: f64,
    /// `rope_scaling` when it is Llama 3's.
    pub rope_scaling: Option<Llama3Rope>,
    /// The head dimensions rope turns (`head_dim · partial_rotary_factor`); `head_dim` for all
    /// but GLM. With fewer, the model holds `q` and `k` with each head's dimensions reordered
    /// ([`rotary_order`]) so that the full-head rope (with the turned-off pairs left as they are)
    /// is GLM's partial one.
    pub rotary_dim: usize,
    /// `attention_bias`: biases on `q`, `k`, `v` (GLM).
    pub attn_bias: bool,
    /// A per-head `RMSNorm` on `q` and `k` before rope (Qwen3; GLM's `use_qk_norm`).
    pub qk_norm: bool,
    /// GLM-4-MoE's experts.
    pub moe: Option<MoeConfig>,
    /// Gemma 3's differences.
    pub gemma: Option<Gemma3>,
    /// Phi-3's longrope.
    pub longrope: Option<LongRope>,
}

fn field(v: &serde_json::Value, key: &str) -> Result<usize, Error> {
    v[key].as_u64().and_then(|n| usize::try_from(n).ok()).ok_or(Error::Format)
}

/// [`LongRope`] from a `phi3` config's `rope_scaling` (or `rope_parameters`): `None` without one.
fn longrope(v: &serde_json::Value, rotary_dim: usize) -> Result<Option<LongRope>, Error> {
    let r = if v["rope_parameters"]["rope_type"] == "longrope" { &v["rope_parameters"] } else { &v["rope_scaling"] };
    if !(r["rope_type"] == "longrope" || r["type"] == "longrope") {
        return Ok(None);
    }
    #[expect(clippy::cast_possible_truncation, reason = "float32 factors, as transformers holds them")]
    let factors = |k: &str| -> Result<Vec<f32>, Error> {
        let a = r[k].as_array().ok_or(Error::Format)?;
        let f: Vec<f32> = a.iter().map(|x| x.as_f64().map(|x| x as f32)).collect::<Option<_>>().ok_or(Error::Format)?;
        if f.len() != rotary_dim / 2 || f.iter().any(|x| !x.is_finite() || *x <= 0.0) {
            return Err(Error::Format);
        }
        Ok(f)
    };
    let original = r["original_max_position_embeddings"]
        .as_u64()
        .or_else(|| v["original_max_position_embeddings"].as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or(Error::Format)?;
    // transformers' default: from the context's growth past the original.
    #[expect(clippy::cast_precision_loss, reason = "position counts")]
    let orig = original as f64;
    let attn = match r["attention_factor"].as_f64() {
        Some(a) if a.is_finite() && a > 0.0 => a,
        Some(_) => return Err(Error::Format),
        None => {
            let factor = v["max_position_embeddings"].as_f64().unwrap_or(0.0) / orig;
            if factor <= 1.0 { 1.0 } else { (1.0 + factor.ln() / orig.ln()).sqrt() }
        }
    };
    Ok(Some(LongRope { short: factors("short_factor")?, long: factors("long_factor")?, original, attn }))
}

/// [`Gemma3`] from a `gemma3_text` config: transformers 5's `layer_types` and per-type
/// `rope_parameters`, or the older `sliding_window_pattern` / `rope_local_base_freq` /
/// `rope_scaling` keys.
fn gemma3(v: &serde_json::Value, layers: usize) -> Result<Gemma3, Error> {
    let full: Vec<bool> = if let Some(types) = v["layer_types"].as_array() {
        types
            .iter()
            .map(|t| match t.as_str() {
                Some("full_attention") => Ok(true),
                Some("sliding_attention") => Ok(false),
                _ => Err(Error::Format),
            })
            .collect::<Result<_, _>>()?
    } else {
        let every = field(v, "sliding_window_pattern").unwrap_or(6).max(1);
        (0..layers).map(|i| (i + 1).is_multiple_of(every)).collect()
    };
    if full.len() != layers {
        return Err(Error::Format);
    }
    let rope = &v["rope_parameters"];
    let (local, global) = (&rope["sliding_attention"], &rope["full_attention"]);
    let linear = |r: &serde_json::Value| match r["rope_type"].as_str().or_else(|| r["type"].as_str()) {
        None | Some("default") => Ok(1.0),
        Some("linear") => r["factor"].as_f64().filter(|f| *f >= 1.0).ok_or(Error::Format),
        Some(_) => Err(Error::Format),
    };
    let full_rope_factor = if global.is_object() { linear(global)? } else { linear(&v["rope_scaling"])? };
    // The local layers' rope is never scaled (a factor there is not Gemma 3's).
    if local.is_object() && linear(local)? > 1.0 {
        return Err(Error::Format);
    }
    let theta = |x: Option<f64>| x.filter(|t| t.is_finite() && *t > 0.0).ok_or(Error::Format);
    Ok(Gemma3 {
        full,
        window: field(v, "sliding_window")?,
        local_rope_theta: theta(local["rope_theta"].as_f64().or_else(|| v["rope_local_base_freq"].as_f64()))?,
        full_rope_factor,
        query_scalar: theta(v["query_pre_attn_scalar"].as_f64())?,
    })
}

/// Whether `config.json` describes a model this crate implements; the text says what does not
/// fit (so a checkpoint is refused, not silently run as the wrong architecture).
///
/// # Errors
/// The unsupported `model_type`, activation, bias or `rope_scaling`.
pub fn check_supported(v: &serde_json::Value) -> Result<Family, String> {
    let family = match v["model_type"].as_str() {
        Some("llama") => Family::Llama,
        Some("mistral") => Family::Mistral,
        Some("qwen3") => Family::Qwen3,
        Some("glm4_moe") => Family::Glm4Moe,
        Some("bitnet") => Family::BitNet,
        Some("gemma3_text") => Family::Gemma3,
        Some("phi3") => Family::Phi3,
        other => {
            return Err(format!(
                "model_type {}: not implemented (llama, mistral, qwen3, glm4_moe, bitnet and gemma3_text are)",
                other.map_or_else(|| "missing".to_owned(), |t| format!("{t:?}"))
            ));
        }
    };
    // BitNet's gate is `relu2`, Gemma's `GELU`-tanh; every other family's `silu`.
    let want = match family {
        Family::BitNet => "relu2",
        Family::Gemma3 => "gelu_pytorch_tanh",
        _ => "silu",
    };
    if family == Family::Gemma3 {
        for cap in ["final_logit_softcapping", "attn_logit_softcapping"] {
            if !v[cap].is_null() {
                return Err(format!("{cap}: soft-capping is not implemented"));
            }
        }
    }
    if let Some(act) = v["hidden_act"].as_str().or_else(|| v["hidden_activation"].as_str())
        && act != want
    {
        return Err(format!("hidden_act {act:?}: only {want} is implemented for this model_type"));
    }
    if family == Family::BitNet {
        // The weights quantised from full-precision ones as the model runs (`-bf16`
        // checkpoints): not one stored packed, nor `AutoBitLinear`'s optional input norm.
        let q = &v["quantization_config"];
        if q.is_object()
            && (q["quant_method"] != "bitnet"
                || q["linear_class"].as_str().is_some_and(|c| c != "autobitlinear")
                || q["quantization_mode"].as_str().is_some_and(|m| m != "online")
                || q["use_rms_norm"].as_bool() == Some(true))
        {
            return Err(format!(
                "quantization_config {q}: only BitNet's online AutoBitLinear (a -bf16 checkpoint) is implemented"
            ));
        }
    }
    for bias in ["attention_bias", "mlp_bias"] {
        // GLM-4-MoE's q / k / v biases are implemented (its o projection has none).
        if v[bias].as_bool() == Some(true) && !(family == Family::Glm4Moe && bias == "attention_bias") {
            return Err(format!("{bias}: biases are not implemented"));
        }
    }
    // transformers 5 writes rope's settings into `rope_parameters`.
    if let Some(t) = v["rope_parameters"]["rope_type"].as_str()
        && t != "default"
        && !(family == Family::Phi3 && t == "longrope")
    {
        return Err(format!("rope_parameters.rope_type {t:?}: only the default rope is implemented here"));
    }
    match &v["rope_scaling"] {
        serde_json::Value::Null => {}
        r if r["rope_type"] == "llama3" || r["type"] == "llama3" => {}
        r if r["rope_type"] == "default" || r["type"] == "default" => {}
        r if family == Family::Phi3 && (r["rope_type"] == "longrope" || r["type"] == "longrope") => {}
        r => return Err(format!("rope_scaling {r}: only Llama 3's (and Phi-3's longrope) is implemented")),
    }
    Ok(family)
}

impl Config {
    /// Parse an HF `config.json` of a [`Family`] ([`check_supported`]).
    ///
    /// # Errors
    /// [`Error::Format`] on a missing field or anything [`check_supported`] refuses.
    pub fn from_hf(v: &serde_json::Value) -> Result<Self, Error> {
        let family = check_supported(v).map_err(|_| Error::Format)?;
        let hidden = field(v, "hidden_size")?;
        let heads = field(v, "num_attention_heads")?;
        let rope_scaling = match &v["rope_scaling"] {
            serde_json::Value::Null => None,
            s if s["rope_type"] == "default" || s["type"] == "default" => None,
            s if family == Family::Phi3 && (s["rope_type"] == "longrope" || s["type"] == "longrope") => None,
            s if s["rope_type"] == "llama3" || s["type"] == "llama3" => Some(Llama3Rope {
                factor: s["factor"].as_f64().ok_or(Error::Format)?,
                low_freq_factor: s["low_freq_factor"].as_f64().ok_or(Error::Format)?,
                high_freq_factor: s["high_freq_factor"].as_f64().ok_or(Error::Format)?,
                original_max_positions: s["original_max_position_embeddings"].as_f64().ok_or(Error::Format)?,
            }),
            _ => return Err(Error::Format),
        };
        #[expect(clippy::cast_possible_truncation, reason = "rms_norm_eps is a float32 hyperparameter")]
        let rms_eps = v["rms_norm_eps"].as_f64().ok_or(Error::Format)? as f32;
        // Mistral's window, when it is one (`use_sliding_window: false` turns Qwen's off).
        // (Gemma 3's window is its local layers' alone: [`Gemma3::window`], not every layer's.)
        let window = if v["use_sliding_window"].as_bool() == Some(false) || family == Family::Gemma3 {
            0
        } else {
            field(v, "sliding_window").unwrap_or(0)
        };
        let head_dim = field(v, "head_dim").unwrap_or(hidden / heads.max(1));
        let rope = &v["rope_parameters"];
        let partial =
            v["partial_rotary_factor"].as_f64().or_else(|| rope["partial_rotary_factor"].as_f64()).unwrap_or(1.0);
        // HF's `int(head_dim * partial_rotary_factor)`.
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "a dimension count"
        )]
        let rotary_dim = (head_dim as f64 * partial) as usize;
        if rotary_dim == 0 || rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(Error::Format);
        }
        let moe = if family == Family::Glm4Moe {
            let c = MoeConfig {
                experts: field(v, "n_routed_experts")?,
                top_k: field(v, "num_experts_per_tok")?,
                inter: field(v, "moe_intermediate_size")?,
                shared: field(v, "n_shared_experts").unwrap_or(0),
                first_dense: field(v, "first_k_dense_replace").unwrap_or(0),
                groups: field(v, "n_group").unwrap_or(1),
                topk_groups: field(v, "topk_group").unwrap_or(1),
                norm_topk: v["norm_topk_prob"].as_bool().unwrap_or(true),
                #[expect(clippy::cast_possible_truncation, reason = "a float32 hyperparameter")]
                scale: v["routed_scaling_factor"].as_f64().unwrap_or(1.0) as f32,
            };
            if c.groups == 0
                || !c.experts.is_multiple_of(c.groups)
                || c.experts / c.groups < 2
                || c.topk_groups == 0
                || c.topk_groups > c.groups
                || c.top_k == 0
                || c.top_k > c.experts
            {
                return Err(Error::Format);
            }
            Some(c)
        } else {
            None
        };
        let layers = field(v, "num_hidden_layers")?;
        let gemma = if family == Family::Gemma3 { Some(gemma3(v, layers)?) } else { None };
        let longrope = if family == Family::Phi3 { longrope(v, rotary_dim)? } else { None };
        let cfg = Self {
            family,
            tied: v["tie_word_embeddings"].as_bool().unwrap_or(false),
            window,
            hidden,
            inter: field(v, "intermediate_size")?,
            layers,
            heads,
            kv_heads: field(v, "num_key_value_heads").unwrap_or(heads),
            head_dim,
            vocab: field(v, "vocab_size")?,
            rms_eps,
            rope_theta: v["rope_theta"]
                .as_f64()
                .or_else(|| rope["rope_theta"].as_f64())
                .or_else(|| rope["full_attention"]["rope_theta"].as_f64())
                .unwrap_or(10_000.0),
            rope_scaling,
            rotary_dim,
            attn_bias: family == Family::Glm4Moe && v["attention_bias"].as_bool() == Some(true),
            qk_norm: matches!(family, Family::Qwen3 | Family::Gemma3)
                || (family == Family::Glm4Moe && v["use_qk_norm"].as_bool() == Some(true)),
            moe,
            gemma,
            longrope,
        };
        cfg.check_plausible()?;
        Ok(cfg)
    }

    /// Every dimension within what a model of these families has (with room: twice the largest
    /// published), the heads dividing evenly, the norms' epsilon and rope's base finite and
    /// positive: so a hostile or corrupted `config.json` (or the GGUF it came from) is refused
    /// before anything is sized from it, rather than dividing by zero or asking for terabytes.
    ///
    /// # Errors
    /// [`Error::Format`] for a value outside those bounds.
    pub fn check_plausible(&self) -> Result<(), Error> {
        let within = |v: usize, most: usize| (1..=most).contains(&v);
        let ok = within(self.hidden, 1 << 16)
            && within(self.inter, 1 << 18)
            && within(self.layers, 1 << 10)
            && within(self.heads, 1 << 10)
            && within(self.kv_heads, self.heads)
            && self.heads.is_multiple_of(self.kv_heads)
            && within(self.head_dim, 1 << 10)
            && within(self.vocab, 1 << 21)
            && self.window <= 1 << 24
            && self.rms_eps.is_finite()
            && self.rms_eps > 0.0
            && self.rope_theta.is_finite()
            && self.rope_theta > 0.0
            && self.moe.as_ref().is_none_or(|m| within(m.experts, 1 << 12) && within(m.inter, 1 << 18));
        if ok { Ok(()) } else { Err(Error::Format) }
    }

    /// `inv_freq`, as HF computes it in `float32` (`_compute_default_rope_parameters`, then
    /// `_compute_llama3_parameters` when scaled).
    #[must_use]
    pub fn inv_freq(&self) -> Vec<f32> {
        // Over the dimensions rope turns (all of the head but in GLM).
        let d = self.rotary_dim;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            reason = "HF computes these in float32"
        )]
        let base: Vec<f32> = (0..d / 2)
            .map(|i| (1.0 / f64::from((self.rope_theta as f32).powf((2 * i) as f32 / d as f32))) as f32)
            .collect();
        // Phi-3's longrope within its original context: `1 / (short_factor · base^(2i / d))`, in
        // float32 as transformers forms it.
        if let Some(lr) = &self.longrope {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_precision_loss,
                reason = "HF computes these in float32"
            )]
            return lr
                .short
                .iter()
                .enumerate()
                .map(|(i, f)| 1.0 / (f * (self.rope_theta as f32).powf((2 * i) as f32 / d as f32)))
                .collect();
        }
        // Gemma 3's full layers: linear scaling (`inv_freq /= factor`, in float32).
        if let Some(g) = &self.gemma
            && g.full_rope_factor > 1.0
        {
            #[expect(clippy::cast_possible_truncation, reason = "float32 like HF")]
            let factor = g.full_rope_factor as f32;
            return base.iter().map(|f| f / factor).collect();
        }
        let Some(s) = self.rope_scaling else { return base };
        let low_wavelen = s.original_max_positions / s.low_freq_factor;
        let high_wavelen = s.original_max_positions / s.high_freq_factor;
        base.iter()
            .map(|&f| {
                let f = f64::from(f);
                let wavelen = 2.0 * std::f64::consts::PI / f;
                let scaled = if wavelen > low_wavelen { f / s.factor } else { f };
                let v = if wavelen < high_wavelen || wavelen > low_wavelen {
                    scaled
                } else {
                    let smooth = (s.original_max_positions / wavelen - s.low_freq_factor)
                        / (s.high_freq_factor - s.low_freq_factor);
                    (1.0 - smooth) * scaled / s.factor + smooth * scaled
                };
                #[expect(clippy::cast_possible_truncation, reason = "float32 like HF")]
                let v = v as f32;
                v
            })
            .collect()
    }

    /// `cos` / `sin` tables `[len, head_dim]` (`emb = cat(freqs, freqs)`), `f32`.
    #[must_use]
    pub fn rope_tables(&self, len: usize) -> (Vec<f32>, Vec<f32>) {
        let inv = self.inv_freq();
        let d = self.head_dim;
        // Pairs rope does not turn (GLM's, past `rotary_dim / 2`; see `rotary_order`) are the
        // identity: cos 1, sin 0.
        let (mut cos, mut sin) = (vec![1f32; len * d], vec![0f32; len * d]);
        for p in 0..len {
            for (i, &f) in inv.iter().enumerate() {
                #[expect(clippy::cast_precision_loss, reason = "positions are small")]
                let angle = f64::from(p as f32 * f);
                #[expect(clippy::cast_possible_truncation, reason = "float32 tables")]
                let (c, s) = (angle.cos() as f32, angle.sin() as f32);
                // Phi-3's longrope scales the turned pairs (`cos · attention_factor`, float32).
                #[expect(clippy::cast_possible_truncation, reason = "a float32 factor")]
                let (c, s) = match &self.longrope {
                    Some(lr) => (c * lr.attn as f32, s * lr.attn as f32),
                    None => (c, s),
                };
                for half in [0, d / 2] {
                    cos[p * d + half + i] = c;
                    sin[p * d + half + i] = s;
                }
            }
        }
        (cos, sin)
    }
}

/// GLM's rope turns the first `r` of a head's `d` dimensions, pairing `i` with `i + r/2`; the
/// rope here pairs `i` with `i + d/2`. Holding each head's dimensions in this order (position `n`
/// of the model's head is dimension `order[n]` of the checkpoint's) makes the two the same: the
/// turned pairs land on `(i, i + d/2)` for `i < r/2`, and the rest, which rope leaves as they are
/// (cos 1, sin 0), fill the other places. `q` and `k` both take it, so their products, and the
/// attention, are unchanged; `v` does not.
#[must_use]
pub fn rotary_order(d: usize, r: usize) -> Vec<usize> {
    let (half, rh) = (d / 2, r / 2);
    (0..d)
        .map(|n| {
            if n < rh {
                n
            } else if n < half {
                r + (n - rh)
            } else if n < half + rh {
                rh + (n - half)
            } else {
                r + (half - rh) + (n - half - rh)
            }
        })
        .collect()
}

/// [`route`], and every token's sigmoid scores (`[tokens, experts]`), which the router's backward
/// reads.
#[must_use]
pub fn route_scored(
    router: &[f32],
    bias: &[f32],
    c: &MoeConfig,
    h: &[f32],
    hidden: usize,
) -> (Vec<Vec<(usize, f32)>>, Vec<f32>) {
    route_rows(c, bias, h.len() / hidden.max(1), |t, logits| {
        let x = &h[t * hidden..(t + 1) * hidden];
        for (z, w) in logits.iter_mut().zip(router.chunks(hidden)) {
            *z = dot16(x, w);
        }
    })
}

/// [`route_scored`] from the router's logits (`[tokens, experts]`, as [`dot16`] forms them: the
/// device's `router_logits` does).
#[must_use]
pub fn route_logits(logits: &[f32], bias: &[f32], c: &MoeConfig) -> (Vec<Vec<(usize, f32)>>, Vec<f32>) {
    let e = c.experts;
    route_rows(c, bias, logits.len() / e.max(1), |t, z| z.copy_from_slice(&logits[t * e..(t + 1) * e]))
}

/// The routing of `tokens` tokens, `logits(t, row)` writing token `t`'s logits into `row`: the
/// rows across the host's cores, each token routed whole by one (the bits of one core). One core
/// took 16 of a 2.8B GLM training step's 31 s.
fn route_rows(
    c: &MoeConfig,
    bias: &[f32],
    tokens: usize,
    logits: impl Fn(usize, &mut [f32]) + Sync,
) -> (Vec<Vec<(usize, f32)>>, Vec<f32>) {
    let e = c.experts;
    let mut all = vec![0f32; tokens * e];
    let mut picks = vec![(0usize, 0f32); tokens * c.top_k];
    // (A decode step's token or a few stay on this thread: a spawn costs more than they do.)
    let threads = if tokens < 64 { 1 } else { std::thread::available_parallelism().map_or(1, std::num::NonZero::get) };
    let per = tokens.div_ceil(threads).max(1);
    let route_all = |first: usize, all: &mut [f32], picks: &mut [(usize, f32)]| {
        for (i, (scores, chosen)) in all.chunks_mut(e).zip(picks.chunks_mut(c.top_k)).enumerate() {
            logits(first + i, scores);
            route_token(bias, c, scores, chosen);
        }
    };
    if threads == 1 {
        route_all(0, &mut all, &mut picks);
    } else {
        std::thread::scope(|scope| {
            for (i, (scores, chosen)) in all.chunks_mut(per * e).zip(picks.chunks_mut(per * c.top_k)).enumerate() {
                let route_all = &route_all;
                scope.spawn(move || route_all(i * per, scores, chosen));
            }
        });
    }
    let mut out = vec![Vec::new(); e];
    for (t, chosen) in picks.chunks(c.top_k).enumerate() {
        for &(j, w) in chosen {
            out[j].push((t, w));
        }
    }
    (out, all)
}

/// One token's routing from its logits in `scores` (made its sigmoid scores, in place): its
/// chosen experts and weights into `chosen` (in rank order).
fn route_token(bias: &[f32], c: &MoeConfig, scores: &mut [f32], chosen: &mut [(usize, f32)]) {
    let per = c.experts / c.groups;
    let desc = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    for s in scores.iter_mut() {
        *s = 1.0 / (1.0 + (-*s).exp());
    }
    let choice: Vec<f32> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
    let mut groups: Vec<(usize, f32)> = (0..c.groups)
        .map(|g| {
            let mut v: Vec<f32> = choice[g * per..(g + 1) * per].to_vec();
            v.sort_by(|a, b| b.total_cmp(a));
            (g, v[0] + v[1])
        })
        .collect();
    groups.sort_by(desc);
    let mut candidates: Vec<(usize, f32)> =
        groups[..c.topk_groups].iter().flat_map(|&(g, _)| (g * per..(g + 1) * per).map(|j| (j, choice[j]))).collect();
    candidates.sort_by(desc);
    let picked = &candidates[..c.top_k];
    let total: f32 = picked.iter().map(|&(j, _)| scores[j]).sum::<f32>() + 1e-20;
    for (slot, &(j, _)) in chosen.iter_mut().zip(picked) {
        let w = if c.norm_topk { scores[j] / total } else { scores[j] };
        *slot = (j, w * c.scale);
    }
}

/// `Σ a · b` in `f32` over sixteen lanes, then the lanes summed in order: the compiler vectorises
/// it, where one running sum was a chain of dependent adds (latency-bound: 16 of a 2.8B GLM
/// training step's 31 s routed on one core). torch's `f32` product sums in blocks too.
fn dot16(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let (ac, ar) = a.as_chunks::<16>();
    let (bc, br) = b.as_chunks::<16>();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    let tail: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f32>() + tail
}

/// The adapter hyperparameters (`get_peft_model(r, lora_alpha, …)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoraConfig {
    /// Rank.
    pub r: usize,
    /// `lora_alpha`; the scale is `alpha / r`.
    pub alpha: f32,
    /// Seed of the `A` initialisation.
    pub seed: u64,
}

/// How a load starts the adapters ([`Model::load_shards_for`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterInit {
    /// PEFT's: `A` from the seed, `B` zero, sent to the device.
    Random,
    /// Left for the caller to fill before anything runs (a saved adapter loaded next,
    /// `Model::set_adapters` / `Model::set_adapters_with`): masters zero, the device adapters
    /// unwritten, no `A` generated and nothing sent.
    Later,
}

/// One adapter's `f32` masters and `AdamW` moments, on the host.
#[derive(Debug, Clone)]
#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
pub struct Master {
    /// `[r, in]`.
    pub a: Vec<f32>,
    /// `[out, r]`.
    pub b: Vec<f32>,
    m_a: Vec<f32>,
    v_a: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
}

struct Layer<T: Wave> {
    attn_norm: Buffer<T>,
    mlp_norm: Buffer<T>,
    /// Qwen3's per-head `RMSNorm` weights for `q` and `k` (`[head_dim]` each).
    qk_norm: Option<[Buffer<T>; 2]>,
    qkv: Qkv<T>,
    /// GLM's `q`, `k`, `v` biases (`q` / `k` in the rotary order).
    qkv_bias: Option<[Buffer<T>; 3]>,
    o: Linear<T>,
    /// The MLP; in a GLM mixture-of-experts layer, the shared expert.
    mlp: Mlp<T>,
    /// A GLM mixture-of-experts layer's routed experts and router.
    moe: Option<Moe<T>>,
    /// `BitNet`'s sub-norm weights: `attn_sub_norm` (before `o_proj`, `[heads · head_dim]`) and
    /// `ffn_sub_norm` (before `down_proj`, `[inter]`).
    sub_norms: Option<[Buffer<T>; 2]>,
    /// Gemma 3's per-layer parts.
    gemma: Option<GemmaLayer<T>>,
}

/// A Gemma 3 layer's norms after attention and after the MLP (`post_attention_layernorm`,
/// `post_feedforward_layernorm`; its `mlp_norm` is `pre_feedforward_layernorm`), and whether it
/// attends to every position (else to the last [`Gemma3::window`], with the local rope tables).
struct GemmaLayer<T: Wave> {
    post_attn: Buffer<T>,
    post_ffw: Buffer<T>,
    full: bool,
}

/// A GLM-4-MoE layer's routed experts (frozen, no adapters) and its router (`f32`, on the host:
/// `[experts, hidden]`, and the choice's correction bias).
struct Moe<T: Wave> {
    experts: Vec<Mlp<T>>,
    router: Vec<f32>,
    /// `router` on the device, for its logits there (`Backend::try_router_logits`).
    router_dev: Buffer<f32>,
    bias: Vec<f32>,
}

/// A cache position held for an id the host has not read yet ([`Model::greedy_launch_next`]).
const PENDING_ID: i32 = -1;

/// A launched greedy step's id on its way to the host ([`Model::greedy_launch_cached`]).
pub struct PendingId(mylodon_kernels::backend::Parked<i32>);

impl PendingId {
    /// The id, once its word has landed: a wait for that copy alone, while later launches run.
    ///
    /// # Errors
    /// [`Error::Device`] if the wait fails; [`Error::Geometry`] for a negative id.
    pub fn wait(&self) -> Result<u32, Error> {
        let w = self.0.read()?;
        u32::try_from(*w.first().ok_or(Error::Format)?).map_err(|_| Error::Geometry)
    }
}

/// Several sessions' caches stepped together (M5's batched decode, [`Model::decode_batch`]): each
/// layer's device table of the sessions' key and value caches. Built once while the batch's
/// sessions stay the same (their caches' buffers do not move).
pub struct DecodeBatch {
    tables: Vec<Buffer<i32>>,
    sessions: usize,
}

impl DecodeBatch {
    /// The sessions it steps.
    #[must_use]
    pub fn sessions(&self) -> usize {
        self.sessions
    }
}

/// What one layer's backward needs.
/// A layer's input: the residual stream `x`, or `x` with this layer's attention norm already
/// applied (`h`, `rstd`), when the previous layer formed `x` and its norm in one launch.
/// A generation's key / value cache: every layer's rotated keys and its values `[cap, kv_heads,
/// head_dim]` on the device, and the ids whose keys and values they hold. With it a generated
/// token runs one position through the model, where without it every token ran the whole prefix
/// again ([`Model::greedy_next_cached`], `Model::last_logits_cached`).
pub struct KvCache<T: Wave> {
    k: Vec<Buffer<T>>,
    v: Vec<Buffer<T>>,
    ids: Vec<i32>,
    cap: usize,
    /// The last greedy step's next id, as the device argmax left it there (and its value): the
    /// next step embeds it from there rather than uploading it.
    next: Option<(i32, Buffer<i32>)>,
    /// With [`prefix_chunk`]: how many leading positions were computed in whole chunks at their
    /// fixed places (`0..c`, `c..2c`, ...), as a cold prompt computes them: what may be kept.
    canon: usize,
}

impl<T: Wave> KvCache<T> {
    /// The ids whose keys and values the cache holds, in order.
    #[must_use]
    pub fn ids(&self) -> &[i32] {
        &self.ids
    }

    /// How many of `ids`' leading positions a cached prefill keeps from this cache (the rest run
    /// through the model): the longest prefix the two share, short of `ids`' last (its logits are
    /// the step's output). By default only a cache the prompt extends whole is kept.
    #[must_use]
    pub fn keeps(&self, ids: &[i32]) -> usize {
        let shared = self.ids.iter().zip(ids).take_while(|(a, b)| a == b).count();
        if let Some(c) = prefix_chunk() {
            // Whole chunks only, and only ones computed as a cold prompt computes them: the turn
            // runs the passes a cold prompt would, so its bits are a cold prompt's.
            (shared.min(ids.len().saturating_sub(1)) / c * c).min(self.canon)
        } else if !self.ids.is_empty() && ids.len() > self.ids.len() && shared == self.ids.len() {
            shared
        } else {
            0
        }
    }
}

/// The fewest new tokens a cached pass runs on the tensor-core extension attention
/// (`Backend::try_attn_tc_ext`); fewer take the decode attention.
fn ext_tc_min() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        17
    })
}

/// Every prompt runs in passes of `c` tokens at fixed places (`0..c`, `c..2c`, ...), cold or not,
/// and a cache keeps only whole chunks so computed ([`KvCache::keeps`]): a reply's bits are the
/// ones its prompt gets cold.
pub fn prefix_chunk() -> Option<usize> {
    static C: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *C.get_or_init(|| Some(PREFIX_CHUNK_DEFAULT.load(std::sync::atomic::Ordering::Relaxed)).filter(|&c| c > 0))
}

static PREFIX_CHUNK_DEFAULT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Read once, at the first prompt, so set it before.
pub fn set_prefix_chunk(c: usize) {
    PREFIX_CHUNK_DEFAULT.store(c, std::sync::atomic::Ordering::Relaxed);
}

/// What a layer does with a [`KvCache`].
enum Kv<'a, T: Wave> {
    /// A prefill over positions `0..m`: its keys and values written at position 0.
    Fill(&'a mut Buffer<T>, &'a mut Buffer<T>),
    /// New tokens from position `past`: their keys and values appended, their attention over the
    /// cache.
    Step { k: &'a mut Buffer<T>, v: &'a mut Buffer<T>, past: usize },
    /// One decode step of several sessions (M5): row `b` is session `b`'s new token, its keys and
    /// values stored into its own cache (`table`, the layer's [`Backend::decode_table`]) at
    /// `keys[b] - 1` and its attention over its own `keys[b]` keys.
    Batch { table: &'a Buffer<i32>, keys: &'a Buffer<i32> },
}

#[allow(
    clippy::large_enum_variant,
    reason = "one per layer, moved between layers, never stored in bulk; the size gap depends on the compiled backends"
)]
enum Input<T: Wave> {
    Plain(Buffer<T>),
    /// `q`: `h` quantised by `BitNet`'s activation quantiser in the norm's launch, for a `BitNet`
    /// layer's first projections.
    Normed {
        x: Buffer<T>,
        h: Buffer<T>,
        rstd: Buffer<f32>,
        q: Option<Buffer<T>>,
    },
}

/// Qwen3's `q` / `k` before their per-head norm, and its `rstd` per head row.
#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
struct QkSaved<T: Wave> {
    q0: Buffer<T>,
    rq: Buffer<f32>,
    k0: Buffer<T>,
    rk: Buffer<f32>,
}

#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
struct Saved<T: Wave> {
    qk: Option<QkSaved<T>>,
    x: Buffer<T>,
    rstd1: Buffer<f32>,
    h1: Buffer<T>,
    q: Buffer<T>,
    k: Buffer<T>,
    v: Buffer<T>,
    attn: Buffer<T>,
    lse: Buffer<f32>,
    x2: Buffer<T>,
    rstd2: Buffer<f32>,
    h2: Buffer<T>,
    mlp: MlpSaved<T>,
    /// A GLM mixture-of-experts layer's routed experts.
    moe: Option<MoeSaved<T>>,
    /// A `BitNet` layer's sub-norms (`mlp` is then empty: the MLP's are here).
    bit: Option<BitSaved<T>>,
}

/// What a `BitNet` layer's backward needs past the Llama layer's: the attention sub-norm's output
/// (`o_proj`'s input) and `rstd`, and the MLP's ([`lora::BitMlpSaved`]).
#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
struct BitSaved<T: Wave> {
    attn_n: Buffer<T>,
    rstd_a: Buffer<f32>,
    mlp: lora::BitMlpSaved<T>,
}

/// One GLM mixture-of-experts layer's routing ([`Model::moe_route`]): the (token, expert) pairs
/// stacked expert by expert, each token's `top_k` slots among them in expert order, and the
/// router's sigmoid scores.
#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
struct Routing {
    /// Each expert's tokens and weights.
    routes: Vec<Vec<(usize, f32)>>,
    /// Each expert's first pair.
    starts: Vec<usize>,
    /// Each pair's token.
    ids: Vec<i32>,
    /// Each token's pairs (`top_k` a token, in expert order) and their weights.
    slots: Vec<i32>,
    w: Vec<f32>,
    /// `[tokens, experts]`, `f32`.
    scores: Vec<f32>,
}

/// What a GLM mixture-of-experts layer's backward reads: its routing, every pair's input and
/// output rows (`[pairs, hidden]`), and each chosen expert's gate and up products.
#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
struct MoeSaved<T: Wave> {
    routing: Routing,
    xe: Buffer<T>,
    ye: Buffer<T>,
    experts: Vec<Option<MlpSaved<T>>>,
    /// Every pair's gate and up products, stacked (`lora::moe_mlp_forward_stacked`), in place of
    /// `experts`.
    stacked: Option<MlpSaved<T>>,
}

/// A layer's saved state: resident, or only its input, offloaded to the host.
#[expect(clippy::large_enum_variant, reason = "one per layer, built once per step; a box buys nothing")]
#[allow(dead_code, reason = "read by the backward (the `train` feature)")]
enum Checkpoint<T: Wave> {
    Resident(Saved<T>),
    /// The layer's input on the device, the layer recomputed in backward.
    Input(Buffer<T>),
    Offloaded(Parked<T>),
}

/// The device memory a [`KvCache`] leaves free beside it: a step's and a prefill's working set
/// (activations, the loss head's logits chunk).
const KV_CACHE_MARGIN: usize = 512 << 20;

/// The fewest new ids a cached pass is cut to ([`Model::last_logits_cached_into`] and the greedy
/// launches) when one pass over a long prompt would not fit the device's free memory: the
/// working memory a caller must leave room for (Mylodon's estimate prices this many).
pub const PREFILL_CHUNK: usize = 512;

/// The model on a backend.
pub struct Model<T: Wave> {
    /// Architecture.
    pub cfg: Config,
    /// Adapter hyperparameters.
    pub lora: LoraConfig,
    be: Backend,
    embed: Buffer<T>,
    /// An untied model's embedding, kept on the host: it is only ever gathered (`[m, hidden]`
    /// uploaded a pass), so the device does not hold it beside the head (1 GB on an 8B). The
    /// device `embed` is then a placeholder.
    embed_host: Option<Vec<T>>,
    /// The loss head when it is not the embedding (`tie_word_embeddings: false`). `None` for an
    /// untied served model whose head is held as its codes ([`Self::head_codes`]) instead.
    lm_head: Option<Buffer<T>>,
    /// A served model's head as the file's `Q4_K` / `Q6_K` blocks (the tied embedding's, or
    /// `output.weight`), read in place by the inference head ([`Self::head_by_codes`]): ~2.4x
    /// fewer bytes a token than the dense `bf16` head, and for an untied model no dense head held
    /// at all (1.24 GB on the 8B). Where [`head_codes_wanted`] says so.
    head_codes: Option<HeadCodes>,
    /// A tied word table held as the file's `Q6_K` blocks alone, with no dense copy ([`lean_table`]):
    /// the lookups, the greedy screen and the scores read it, each with the dense copy's bits. `embed`
    /// is then a placeholder.
    table: Option<mylodon_kernels::kq6::Kq6Buffers>,
    /// An untied model's own word table held on the card as the file's `Q4_K` blocks
    /// ([`embed_on_card`]): the lookups read them (`embed_kq4`), the same rows as `embed_host`'s.
    embed_codes: Option<mylodon_kernels::kq4::Kq4Buffers>,
    /// Greedy decoding's head screen ([`Backend::try_head_screen`], a byte a head weight): made
    /// beside the first KV cache with room for it, never inside a captured step; `None` where it
    /// does not run.
    head_screen: std::sync::OnceLock<Option<HeadScreen>>,
    norm: Buffer<T>,
    layers: Vec<Layer<T>>,
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    /// Gemma 3's local layers' rope tables (their own base, no scaling).
    local_rope: Option<(Buffer<f32>, Buffer<f32>)>,
    max_len: usize,
}

/// A varlen pass's sequences on the device: their offsets for the attention, the longest, and
/// the rope tables' rows at each token's position (each sequence's restarting at 0).
struct Varlen {
    cu: Buffer<i32>,
    longest: usize,
    rope: (Buffer<f32>, Buffer<f32>),
}

/// A pass's shape for the layers: its attention problem, and for a varlen pass the rope tables'
/// rows a token ([`Varlen::rope`]); else the model's tables over `at.seqs` equal sequences.
#[derive(Clone, Copy)]
struct Shape<'a> {
    at: Attention<'a>,
    rope: Option<&'a (Buffer<f32>, Buffer<f32>)>,
}

fn to_t<T: Element>(bits: &[u8], dtype: Dtype) -> Result<Vec<T>, Error> {
    match dtype {
        Dtype::BF16 => Ok(bits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| T::from_f32(Bf16::from_bits(u16::from_le_bytes(*c)).to_f32()))
            .collect()),
        Dtype::F16 => Ok(bits
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| T::from_f32(F16::from_bits(u16::from_le_bytes(*c)).to_f32()))
            .collect()),
        Dtype::F32 => Ok(bits.as_chunks::<4>().0.iter().map(|c| T::from_f32(f32::from_le_bytes(*c))).collect()),
        _ => Err(Error::Format),
    }
}

fn dense<T: Wave>(be: &Backend, file: &[SafeTensors<'_>], name: &str) -> Result<Buffer<T>, Error> {
    // Stored as the model's element type: its bytes are the words (no host decode and copy).
    let t = file.view(name).ok_or(Error::Format)?;
    let same =
        matches!((t.dtype(), <T as Element>::NAME), (Dtype::BF16, "bf16") | (Dtype::F16, "f16") | (Dtype::F32, "f32"));
    if same && let Some(b) = be.try_upload_le::<T>(t.data())? {
        return Ok(b);
    }
    be.upload(&dense_host::<T>(file, name)?)
}

fn dense_host<T: Wave>(file: &[SafeTensors<'_>], name: &str) -> Result<Vec<T>, Error> {
    let t = file.view(name).ok_or(Error::Format)?;
    to_t::<T>(t.data(), t.dtype())
}

/// Layer `layer`'s full-precision projections among `projs` (`(name, out_f, in_f, rotary)`, the
/// name under `model.layers.{layer}.` without `.weight`) quantised as `load_in_4bit=True` does
/// (NF4, blocks of 64, the scales double-quantised), across the host's cores; keyed by the
/// weight's full name. A checkpoint's own 4-bit projections are left out.
fn quantize_all(
    file: &[SafeTensors<'_>],
    layer: usize,
    projs: &[(String, usize, usize, bool)],
    reorder: &(dyn Fn(Vec<f32>, usize) -> Vec<f32> + Sync),
) -> Result<HashMap<String, QuantState>, Error> {
    let names: Vec<(String, usize, usize, bool)> = projs
        .iter()
        .map(|(p, o, i, r)| (format!("model.layers.{layer}.{p}.weight"), *o, *i, *r))
        .filter(|(name, ..)| {
            file.view(&format!("{name}.quant_state.bitsandbytes__nf4")).is_none()
                && file.view(&format!("{name}.quant_state.bitsandbytes__fp4")).is_none()
        })
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(names.len());
    let done: Vec<Vec<(usize, Result<QuantState, Error>)>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((name, out_f, in_f, rotary)) = names.get(j) else { return out };
                        let q = dense_host::<f32>(file, name).and_then(|w| {
                            let w = if *rotary { reorder(w, *in_f) } else { w };
                            mylodon_quant::quantize_4bit(&w, &[*out_f, *in_f], QuantType::Nf4, 64, true)
                        });
                        out.push((j, q));
                    }
                })
            })
            .collect();
        workers.into_iter().map(|w| w.join().unwrap_or_default()).collect()
    });
    let mut states = HashMap::with_capacity(names.len());
    for (j, q) in done.into_iter().flatten() {
        states.insert(names[j].0.clone(), q?);
    }
    if states.len() != names.len() {
        return Err(Error::Format);
    }
    Ok(states)
}

/// Small tensors of one load collected on the host and sent in one upload: each is handed out
/// as an unfilled buffer now and filled by a device copy from the packed upload in
/// [`Packed::fill`], one transfer instead of one per tensor (the norm weights, the rope tables,
/// the optimiser state).
#[derive(Default)]
struct Packed<T: Wave> {
    words: Vec<T>,
    at: Vec<usize>,
}

impl<T: Wave> Packed<T> {
    /// A buffer for the dense tensor `name`, unfilled until [`Packed::fill`].
    fn take(&mut self, be: &Backend, file: &[SafeTensors<'_>], name: &str) -> Result<Buffer<T>, Error> {
        self.put(be, &dense_host::<T>(file, name)?)
    }

    /// A buffer for `v`, unfilled until [`Packed::fill`].
    fn put(&mut self, be: &Backend, v: &[T]) -> Result<Buffer<T>, Error> {
        self.at.push(self.words.len());
        self.words.extend_from_slice(v);
        be.scratch::<T>(v.len())
    }

    /// Upload every taken tensor at once and copy each into `bufs`, given in the order taken.
    fn fill<'a>(self, be: &Backend, bufs: impl IntoIterator<Item = &'a mut Buffer<T>>) -> Result<(), Error>
    where
        T: 'a,
    {
        let words = be.upload_scratch(&self.words)?;
        let mut bufs: Vec<&mut Buffer<T>> = bufs.into_iter().collect();
        if bufs.len() != self.at.len() {
            return Err(Error::Format);
        }
        // Every tensor in one launch where the device has `scatter_u16`, else a copy each.
        let mut dsts: Vec<(&mut Buffer<T>, usize, usize)> = bufs
            .iter_mut()
            .zip(&self.at)
            .map(|(b, &at)| {
                let n = b.len();
                (&mut **b, at, n)
            })
            .collect();
        if be.try_scatter(&words, &mut dsts)? {
            return Ok(());
        }
        for (b, at, n) in dsts {
            be.copy(&words, at, b, 0, n)?;
        }
        Ok(())
    }
}

/// A served `GGUF`'s block-quantised tensors (`Q4_K`, `Q6_K`, `Q5_K`, `Q8_0`), by Hugging Face
/// tensor name: each tensor's blocks, where the (mapped) file holds them (or, for a Llama `q` /
/// `k`, a copy with its rows put back in Hugging Face's order, [`unpermute_rows`]), and its
/// `GGML` type.
pub type Kq4Source<'a> = HashMap<String, (std::borrow::Cow<'a, [u8]>, u32)>;

/// llama.cpp's converter stores a Llama's `q` and `k` rows permuted (`permute`: in each head of
/// `rows / heads`, the rows `[first half | second half]` interleaved, so its rope turns adjacent
/// pairs); this is the inverse, on whole rows of any layout (`raw.len() / rows` bytes a row, so
/// block-quantised codes move as they are). Hugging Face row `h*d + s*d/2 + j` is file row
/// `h*d + 2j + s`.
///
/// # Errors
/// [`Error::ShapeMismatch`] when the rows, the heads and the bytes do not divide.
pub fn unpermute_rows(raw: &[u8], rows: usize, heads: usize) -> Result<Vec<u8>, Error> {
    if rows == 0 || heads == 0 || !rows.is_multiple_of(heads) || !(rows / heads).is_multiple_of(2) {
        return Err(Error::ShapeMismatch);
    }
    if !raw.len().is_multiple_of(rows) {
        return Err(Error::ShapeMismatch);
    }
    let (d, row) = (rows / heads, raw.len() / rows);
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for s in 0..2 {
            for j in 0..d / 2 {
                let (hf, file) = (h * d + s * (d / 2) + j, h * d + 2 * j + s);
                out[hf * row..(hf + 1) * row].copy_from_slice(&raw[file * row..(file + 1) * row]);
            }
        }
    }
    Ok(out)
}

/// The `GGML` types a served `GGUF`'s tensors are read in place in.
fn served_type(ty: u32) -> bool {
    use mylodon_ternary::gguf::{TYPE_Q4_K, TYPE_Q5_K, TYPE_Q6_K, TYPE_Q8_0};
    matches!(ty, TYPE_Q4_K | TYPE_Q6_K | TYPE_Q5_K | TYPE_Q8_0)
}

/// The [`mylodon_kernels::kqmore`] kind of `ty`, where it is one (`Q8_0`, `Q5_K`).
fn kq_more(ty: u32) -> Option<mylodon_kernels::kqmore::KqMore> {
    use mylodon_kernels::kqmore::KqMore;
    match ty {
        mylodon_ternary::gguf::TYPE_Q8_0 => Some(KqMore::Q8),
        mylodon_ternary::gguf::TYPE_Q5_K => Some(KqMore::Q5),
        _ => None,
    }
}

/// A served tensor's weights on the host, by the device kernels' oracle for its type.
fn codes_host(raw: &[u8], ty: u32) -> Result<Vec<f32>, Error> {
    match (ty, kq_more(ty)) {
        (mylodon_ternary::gguf::TYPE_Q6_K, _) => mylodon_kernels::kq6::dequantize_host(raw),
        (mylodon_ternary::gguf::TYPE_Q4_K, _) => mylodon_kernels::kq4::dequantize_host(raw),
        (_, Some(kind)) => mylodon_kernels::kqmore::dequantize_host(kind, raw),
        _ => Err(Error::Format),
    }
}

/// A served tensor's weights expanded on the device into a dense buffer of `numel` (its blocks'
/// length checked first, in `upload`).
fn codes_expanded<T: Wave>(be: &Backend, raw: &[u8], ty: u32, numel: usize) -> Result<Buffer<T>, Error> {
    let mut table;
    match (ty, kq_more(ty)) {
        (mylodon_ternary::gguf::TYPE_Q6_K, _) => {
            let q = mylodon_kernels::kq6::upload(be, raw, numel)?;
            table = be.scratch::<T>(numel)?;
            mylodon_kernels::kq6::dequantize_kq6_on(be, &q, &mut table)?;
        }
        (mylodon_ternary::gguf::TYPE_Q4_K, _) => {
            let q = mylodon_kernels::kq4::upload(be, raw, numel)?;
            table = be.scratch::<T>(numel)?;
            mylodon_kernels::kq4::dequantize_kq4_on(be, &q, &mut table)?;
        }
        (_, Some(kind)) => {
            let q = mylodon_kernels::kqmore::upload(be, kind, raw, numel)?;
            table = be.scratch::<T>(numel)?;
            mylodon_kernels::kqmore::dequantize_on(be, &q, &mut table)?;
        }
        _ => return Err(Error::Format),
    }
    Ok(table)
}

/// Final scores on the device, a row of `[vocab]` a token (`Model::head_scores`,
/// [`Model::batch_logits`]).
pub enum Scores<T: Wave> {
    /// The head's `f32` sums as they are.
    Full(Buffer<f32>),
    /// The sums rounded to the model's element.
    Rounded(Buffer<T>),
}

/// The first largest of a row of scores on the host.
fn first_of_row(row: &[f32]) -> Result<u32, Error> {
    let first = *row.first().ok_or(Error::Geometry)?;
    let best = row.iter().enumerate().skip(1).fold((0, first), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
    u32::try_from(best.0).map_err(|_| Error::Geometry)
}

/// A served head's codes on the device ([`Model::head_by_codes`]).
enum HeadCodes {
    Q4(mylodon_kernels::kq4::Kq4Buffers),
    Q6(mylodon_kernels::kq6::Kq6Buffers),
}

impl HeadCodes {
    /// `None` for a type the head's codes are not read in (`Q8_0`, `Q5_K`: a dense head).
    fn upload(be: &Backend, raw: &[u8], ty: u32, numel: usize) -> Result<Option<Self>, Error> {
        Ok(match ty {
            mylodon_ternary::gguf::TYPE_Q6_K => Some(Self::Q6(mylodon_kernels::kq6::upload(be, raw, numel)?)),
            mylodon_ternary::gguf::TYPE_Q4_K => Some(Self::Q4(mylodon_kernels::kq4::upload(be, raw, numel)?)),
            _ => None,
        })
    }
}

/// Set by [`serve_heads_from_codes`]: a serving process's untied heads are held as their codes on
/// CUDA too.
static SERVING_HEADS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For a process that only serves (generation, logits; never a loss or a training step): an untied
/// served head (the 8B's `output.weight`) is held as its `Q4_K` / `Q6_K` blocks on CUDA as
/// elsewhere, with no dense head at all (on Qwen3-8B 0.78 GB less at open, decode 39.4 -> 38.8
/// tok/s, greedy tokens unchanged on the conformance prompts). The loss and the backward read a
/// dense head, so a trainer leaves this unset.
pub fn serve_heads_from_codes() {
    SERVING_HEADS.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// On CUDA a dense head is screened in `int8` and its logits are what the conformance gates hold,
/// so elsewhere there the codes head is the opt-in.
fn head_codes_wanted(be: &Backend, untied: bool) -> bool {
    !matches!(be.lowering(), Lowering::Nvptx | Lowering::Nvvm)
                || (untied && SERVING_HEADS.load(std::sync::atomic::Ordering::Relaxed))
}

/// For a serving process: whether the next model loaded holds its own `Q4_K` word table (an untied
/// model's) on the card as the file's blocks. Off until set: the caller knows whether they fit past
/// all the model needs (`mylodon`'s `memory::word_table`), and where they do not the table is
/// expanded in host memory, its rows uploaded, the same bits.
pub fn hold_word_table_on_card(yes: bool) {
    TABLE_ON_CARD.store(yes, std::sync::atomic::Ordering::Relaxed);
}

/// Set by [`hold_word_table_on_card`].
static TABLE_ON_CARD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether an untied model's own `Q4_K` word table goes on the card as its blocks: asked for
/// ([`hold_word_table_on_card`]), the backend gathers from them, and a row is whole blocks.
fn embed_on_card(be: &Backend, hidden: usize) -> bool {
    TABLE_ON_CARD.load(std::sync::atomic::Ordering::Relaxed)
        && be.embeds_from_kq4()
        && hidden.is_multiple_of(256)
}

/// Whether a serving process ([`serve_heads_from_codes`]) holds a tied `Q6_K` word table as its
/// blocks alone ([`Model::table`]): CUDA in fast mode, where every reader of it has an entry
/// ([`Backend::table_kq6_ready`]).
fn lean_table(be: &Backend, hidden: usize) -> bool {
    SERVING_HEADS.load(std::sync::atomic::Ordering::Relaxed)
        && ops::tensor_cores()
        && be.table_kq6_ready(hidden)
}

/// The block-quantised tensors of the `GGUF` `bytes` a loader serves from the file
/// ([`Model::load_shards_kq4`]'s `kq4`): every `blk.{i}.*` projection of `Q4_K`, `Q6_K`, `Q5_K`
/// or `Q8_0`, the embedding and an untied head, under their Hugging Face names.
///
/// # Errors
/// [`Error::Format`] when `bytes` is not a `GGUF`.
pub fn kq4_source(bytes: &[u8]) -> Result<Kq4Source<'_>, Error> {
    const NAMES: [(&str, &str); 7] = [
        ("attn_q", "self_attn.q_proj"),
        ("attn_k", "self_attn.k_proj"),
        ("attn_v", "self_attn.v_proj"),
        ("attn_output", "self_attn.o_proj"),
        ("ffn_gate", "mlp.gate_proj"),
        ("ffn_up", "mlp.up_proj"),
        ("ffn_down", "mlp.down_proj"),
    ];
    use std::borrow::Cow;
    let g = mylodon_ternary::gguf::Gguf::parse_lazy(bytes).map_err(|_| Error::Format)?;
    // A Llama's `q` / `k` rows as the converter permuted them: put back ([`unpermute_rows`]).
    let llama = g.get("general.architecture").and_then(|v| v.as_str()) == Some("llama");
    let count = |k: &str| {
        g.get(&format!("llama.attention.{k}"))
            .and_then(mylodon_ternary::gguf::Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
    };
    let heads = if llama {
        let q = count("head_count").ok_or(Error::Format)?;
        (q, count("head_count_kv").unwrap_or(q))
    } else {
        (0, 0)
    };
    // Phi-3's fused projections, split by rows (whole blocks a row): `q` / `k` / `v` row counts.
    let phi3 = g.get("general.architecture").and_then(|v| v.as_str()) == Some("phi3");
    let phi_rows = if phi3 {
        let key = |k: &str| {
            g.get(&format!("phi3.{k}"))
                .and_then(mylodon_ternary::gguf::Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
        };
        let (hidden, q) =
            (key("embedding_length").ok_or(Error::Format)?, key("attention.head_count").ok_or(Error::Format)?);
        let d = hidden / q.max(1);
        (q * d, key("attention.head_count_kv").unwrap_or(q) * d)
    } else {
        (0, 0)
    };
    let mut out = HashMap::new();
    for t in g.tensors.iter().filter(|t| served_type(t.ty)) {
        // The embedding (a tied model's head too): expanded on the device at load.
        if t.name == "token_embd.weight" {
            let raw = g.bytes_of(t).map_err(|_| Error::Format)?;
            out.insert("model.embed_tokens.weight".to_owned(), (Cow::Borrowed(raw), t.ty));
            continue;
        }
        // An untied model's own head (the 8B's `output.weight`), held as its codes where the
        // loader wants that (`head_codes_wanted`).
        if t.name == "output.weight" {
            let raw = g.bytes_of(t).map_err(|_| Error::Format)?;
            out.insert("lm_head.weight".to_owned(), (Cow::Borrowed(raw), t.ty));
            continue;
        }
        let Some((index, rest)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) else { continue };
        if phi3 && matches!(rest, "attn_qkv.weight" | "ffn_up.weight") {
            if index.parse::<usize>().is_err() {
                continue;
            }
            let raw = g.bytes_of(t).map_err(|_| Error::Format)?;
            let rows = t.dims.get(1).and_then(|&n| usize::try_from(n).ok()).ok_or(Error::Format)?;
            if rows == 0 || !raw.len().is_multiple_of(rows) {
                return Err(Error::Format);
            }
            let row = raw.len() / rows;
            let parts: &[(&str, usize)] = if rest == "attn_qkv.weight" {
                &[("self_attn.q_proj", phi_rows.0), ("self_attn.k_proj", phi_rows.1), ("self_attn.v_proj", phi_rows.1)]
            } else {
                // Gate rows first, then up (transformers' `chunk(2)`).
                &[("mlp.gate_proj", rows / 2), ("mlp.up_proj", rows / 2)]
            };
            if parts.iter().map(|&(_, n)| n).sum::<usize>() != rows {
                return Err(Error::ShapeMismatch);
            }
            let mut at = 0;
            for &(hf, n) in parts {
                let slice = raw.get(at * row..(at + n) * row).ok_or(Error::Format)?;
                out.insert(format!("model.layers.{index}.{hf}.weight"), (Cow::Borrowed(slice), t.ty));
                at += n;
            }
            continue;
        }
        let Some((_, hf)) = NAMES.iter().find(|(gguf, _)| rest.strip_suffix(".weight") == Some(gguf)) else { continue };
        if index.parse::<usize>().is_err() {
            continue;
        }
        let raw = g.bytes_of(t).map_err(|_| Error::Format)?;
        let rows = t.dims.get(1).and_then(|&n| usize::try_from(n).ok()).ok_or(Error::Format)?;
        let raw = match *hf {
            "self_attn.q_proj" if llama => Cow::Owned(unpermute_rows(raw, rows, heads.0)?),
            "self_attn.k_proj" if llama => Cow::Owned(unpermute_rows(raw, rows, heads.1)?),
            _ => Cow::Borrowed(raw),
        };
        out.insert(format!("model.layers.{index}.{hf}.weight"), (raw, t.ty));
    }
    Ok(out)
}

impl<T: Wave> Model<T> {
    /// Load a `*-bnb-4bit` Llama checkpoint (`config.json` + `model.safetensors`) and attach
    /// fresh adapters on all seven projections of every layer.
    ///
    /// # Errors
    /// [`Error::Format`] on a checkpoint this reader does not understand, device errors.
    pub fn load(
        be: Backend,
        config: &serde_json::Value,
        weights: &[u8],
        lora: LoraConfig,
        max_len: usize,
    ) -> Result<Self, Error> {
        Self::load_shards(be, config, &[weights], lora, max_len)
    }

    /// [`Self::load`] from a sharded checkpoint: every `model-0000i-of-0000n.safetensors`, in any
    /// order (each tensor is looked up in whichever holds it).
    ///
    /// # Errors
    /// As [`Self::load`].
    pub fn load_shards(
        be: Backend,
        config: &serde_json::Value,
        shards: &[&[u8]],
        lora: LoraConfig,
        max_len: usize,
    ) -> Result<Self, Error> {
        Self::load_shards_for(be, config, shards, lora, max_len, AdapterInit::Random)
    }

    /// [`Self::load_shards`] with the adapters started as `init` says: with
    /// [`AdapterInit::Later`] the caller fills them (a saved adapter) before anything runs.
    ///
    /// # Errors
    /// As [`Self::load`].
    pub fn load_shards_for(
        be: Backend,
        config: &serde_json::Value,
        shards: &[&[u8]],
        lora: LoraConfig,
        max_len: usize,
        init: AdapterInit,
    ) -> Result<Self, Error> {
        Self::load_impl(be, config, shards, lora, max_len, init, None)
    }

    /// A served llama.cpp `GGUF`: the projections `kq4` names are held as the file's `Q4_K` blocks
    /// ([`Weight::Kq4`]), every other tensor read from `shards` (the embedding, the norms and the
    /// projections of another type, dense), and no adapters.
    ///
    /// # Errors
    /// As [`Self::load`]; [`Error::Format`] when a named tensor is not its projection's size.
    pub fn load_shards_kq4(
        be: Backend,
        config: &serde_json::Value,
        shards: &[&[u8]],
        kq4: &Kq4Source<'_>,
        max_len: usize,
    ) -> Result<Self, Error> {
        let lora = LoraConfig { r: 16, alpha: 16.0, seed: 0 };
        Self::load_impl(be, config, shards, lora, max_len, AdapterInit::Later, Some(kq4))
    }

    #[expect(clippy::too_many_lines, reason = "one loader: the head, every layer, the adapters")]
    fn load_impl(
        be: Backend,
        config: &serde_json::Value,
        shards: &[&[u8]],
        lora: LoraConfig,
        max_len: usize,
        init: AdapterInit,
        kq4: Option<&Kq4Source<'_>>,
    ) -> Result<Self, Error> {
        let cfg = Config::from_hf(config)?;
        // Phi-3: its rope is longrope's short one within the original context only.
        let max_len = cfg.longrope.as_ref().map_or(max_len, |lr| max_len.min(lr.original));
        let files = shards
            .iter()
            .map(|w| SafeTensors::deserialize(w))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Error::Format)?;
        let file = files.as_slice();
        let served_embed = kq4.and_then(|k| k.get("model.embed_tokens.weight"));
        let codes_head = kq4.is_some() && head_codes_wanted(&be, false);
        let (mut head_codes, mut table) = (None, None);
        let mut embed_codes = None;
        let (embed, embed_host) = if let (Some(&(ref raw, mylodon_ternary::gguf::TYPE_Q4_K)), false, true) =
            (served_embed, cfg.tied, embed_on_card(&be, cfg.hidden))
        {
            // A served GGUF's own `Q4_K` embedding beside its own head (Llama 3.1 8B, Qwen3-8B,
            // Mistral, Phi-3.5): its blocks on the card, gathered there (a quarter of the bytes the
            // host's expansion held: 289 MB on the card against 1.05 GB of host memory on 8B).
            embed_codes = Some(mylodon_kernels::kq4::upload(&be, raw, cfg.vocab * cfg.hidden)?);
            (be.zeros::<T>(1)?, None)
        } else if let (Some(&(ref raw, ty)), false) = (served_embed, cfg.tied) {
            // A served GGUF's own embedding beside its own head (the 8B): the lookups read it on
            // the host, so it is decoded there from the file's blocks, by the device kernels'
            // oracle (the same values).
            let wide = codes_host(raw, ty)?;
            if wide.len() != cfg.vocab * cfg.hidden {
                return Err(Error::ShapeMismatch);
            }
            (be.zeros::<T>(1)?, Some(wide.iter().map(|&v| T::from_f32(v)).collect()))
        } else if let Some(&(ref raw, ty)) = served_embed {
            // A served GGUF's tied embedding: its blocks go up as the file holds them and are
            // expanded on the device into the dense table the lookups and the head read (the
            // dense copy in a companion file was 778 MB of the 4B's cold read; the blocks are
            // 319 MB). The blocks are freed once expanded.
            // The blocks' length is checked (in `upload`) before the table is sized from the
            // config: a stale or hostile config asks for nothing.
            // Where the head is held as codes, the blocks stay as the head's.
            let numel = cfg.vocab * cfg.hidden;
            match HeadCodes::upload(&be, raw, ty, numel)? {
                // A serving process: the blocks alone (on Qwen3-4B 324 MB, where the table is 778).
                Some(HeadCodes::Q6(q)) if !codes_head && lean_table(&be, cfg.hidden) => {
                    table = Some(q);
                    (be.zeros::<T>(1)?, None)
                }
                Some(codes) => {
                    let mut table = be.scratch::<T>(numel)?;
                    match &codes {
                        HeadCodes::Q6(q) => mylodon_kernels::kq6::dequantize_kq6_on(&be, q, &mut table)?,
                        HeadCodes::Q4(q) => mylodon_kernels::kq4::dequantize_kq4_on(&be, q, &mut table)?,
                    }
                    if codes_head {
                        head_codes = Some(codes);
                    }
                    (table, None)
                }
                // `Q8_0` / `Q5_K`: expanded, the head dense.
                None => {
                    slow::note(
                        "the word table held expanded on the card ({a} words, width {b})",
                        cfg.vocab,
                        cfg.hidden,
                    );
                    (codes_expanded::<T>(&be, raw, ty, numel)?, None)
                }
            }
        } else if cfg.tied {
            (dense::<T>(&be, file, "model.embed_tokens.weight")?, None)
        } else {
            (be.zeros::<T>(1)?, Some(dense_host::<T>(file, "model.embed_tokens.weight")?))
        };
        // An own head when the config says so (a checkpoint that also stores a tied copy is read
        // as tied).
        // A served untied head held as its codes: no dense head at all.
        // A served untied head of another type, or not wanted as codes, is expanded from its
        // blocks (the import leaves a served head out of the companion file).
        let served_head = kq4.and_then(|k| k.get("lm_head.weight")).filter(|_| !cfg.tied);
        let as_codes = match served_head {
            Some(&(ref raw, ty)) if head_codes_wanted(&be, true) => {
                HeadCodes::upload(&be, raw, ty, cfg.vocab * cfg.hidden)?
            }
            _ => None,
        };
        let lm_head = if as_codes.is_some() {
            head_codes = as_codes;
            None
        } else if cfg.tied {
            None
        } else if let Some(&(ref raw, ty)) = served_head {
            Some(codes_expanded::<T>(&be, raw, ty, cfg.vocab * cfg.hidden)?)
        } else {
            Some(dense::<T>(&be, file, "lm_head.weight")?)
        };
        // The norm weights (the final one and two per layer) go up in one packed upload.
        let mut small = Packed::<T>::default();
        let norm = small.take(&be, file, "model.norm.weight")?;
        let (cos, sin) = cfg.rope_tables(max_len);
        let mut rope = Packed::<f32>::default();
        let (mut cos, mut sin) = (rope.put(&be, &cos)?, rope.put(&be, &sin)?);
        // Gemma 3's local layers: their own base, no scaling.
        let mut local_rope = match &cfg.gemma {
            Some(g) => {
                let local = Config { rope_theta: g.local_rope_theta, rope_scaling: None, gemma: None, ..cfg.clone() };
                let (lc, ls) = local.rope_tables(max_len);
                Some((rope.put(&be, &lc)?, rope.put(&be, &ls)?))
            }
            None => None,
        };
        match &mut local_rope {
            Some((lc, ls)) => rope.fill(&be, [&mut cos, &mut sin, lc, ls])?,
            None => rope.fill(&be, [&mut cos, &mut sin])?,
        }
        let mut masters = Vec::new();
        // One upload per distinct dequant table and double-quant code map, not one per tensor.
        let mut tables = quant4::Tables::default();
        // The double-quant batch sized from the checkpoint: each weight's code bytes (`.absmax`
        // as `u8`) in words, and its second-level scales (`.nested_absmax`).
        let (mut code_words, mut scales) = (0, 0);
        for name in file.tensor_names() {
            let Some(t) = name.ends_with(".absmax").then(|| file.view(name)).flatten() else { continue };
            if name.ends_with(".nested_absmax") {
                scales += t.data().len() / 4;
            } else if t.dtype() == Dtype::U8 {
                code_words += t.data().len().div_ceil(4);
            }
        }
        tables.reserve_nested(&be, code_words, scales);
        let mut layers = Vec::new();
        let mut seed = lora.seed;
        // GLM's partial rope: `q` / `k` rows (and their biases and norms) in the rotary order.
        let order = (cfg.rotary_dim < cfg.head_dim).then(|| rotary_order(cfg.head_dim, cfg.rotary_dim));
        let reorder = |v: Vec<f32>, row: usize| -> Vec<f32> {
            let Some(order) = &order else { return v };
            let d = cfg.head_dim;
            let mut out = Vec::with_capacity(v.len());
            for head in v.chunks(d * row) {
                for &from in order {
                    out.extend_from_slice(&head[from * row..(from + 1) * row]);
                }
            }
            out
        };
        // A served GGUF's other projections (`Q6_K` in a `Q4_K_M` file) are dense too.
        let dense_weights = kq4.is_some();
        for i in 0..cfg.layers {
            let (h, kv) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
            // A GLM mixture-of-experts layer: its shared expert takes the MLP's place (and its
            // adapters); the routed experts are frozen.
            let moe_cfg = cfg.moe.as_ref().filter(|c| i >= c.first_dense);
            let (mlp_name, inter) = match moe_cfg {
                Some(c) => ("mlp.shared_experts", c.inter * c.shared),
                None => ("mlp", cfg.inter),
            };
            // The layer's projections: `(name, out_f, in_f, rotary)`.
            let mut projs = vec![
                ("self_attn.q_proj".to_owned(), h, cfg.hidden, true),
                ("self_attn.k_proj".to_owned(), kv, cfg.hidden, true),
                ("self_attn.v_proj".to_owned(), kv, cfg.hidden, false),
                ("self_attn.o_proj".to_owned(), cfg.hidden, h, false),
                (format!("{mlp_name}.gate_proj"), inter, cfg.hidden, false),
                (format!("{mlp_name}.up_proj"), inter, cfg.hidden, false),
                (format!("{mlp_name}.down_proj"), cfg.hidden, inter, false),
            ];
            for e in 0..moe_cfg.map_or(0, |c| c.experts) {
                let c = moe_cfg.ok_or(Error::Format)?;
                projs.push((format!("mlp.experts.{e}.gate_proj"), c.inter, cfg.hidden, false));
                projs.push((format!("mlp.experts.{e}.up_proj"), c.inter, cfg.hidden, false));
                projs.push((format!("mlp.experts.{e}.down_proj"), cfg.hidden, c.inter, false));
            }
            // A full-precision checkpoint's projections quantised across the host's cores first
            // (one at a time on one, 28 s of a 2.8B GLM's 32 s load); uploaded in order below.
            let bitnet = cfg.family == Family::BitNet;
            let mut quantized_here =
                if dense_weights || bitnet { HashMap::new() } else { quantize_all(file, i, &projs, &reorder)? };
            // A projection: `rotary` reorders its rows per head (GLM's `q` / `k`); `adapted` gives
            // it an adapter (a GLM layer's routed experts have none).
            let mut linear =
                |proj: &str, out_f: usize, in_f: usize, rotary: bool, adapted: bool| -> Result<Linear<T>, Error> {
                    let name = format!("model.layers.{i}.{proj}.weight");
                    let quantized = file.view(&format!("{name}.quant_state.bitsandbytes__nf4")).is_some()
                        || file.view(&format!("{name}.quant_state.bitsandbytes__fp4")).is_some();
                    // A served GGUF: the file's own blocks, no adapter.
                    if let Some(&(ref raw, ty)) = kq4.and_then(|k| k.get(name.as_str())) {
                        // Partial rope (Phi-4-mini): each head's `q` / `k` rows in the rotary order,
                        // moved as whole rows of blocks (a block never spans two rows).
                        let reordered;
                        let raw: &[u8] = match &order {
                            Some(order) if rotary => {
                                let d = cfg.head_dim;
                                if out_f == 0 || !raw.len().is_multiple_of(out_f) || !out_f.is_multiple_of(d) {
                                    return Err(Error::Format);
                                }
                                let row = raw.len() / out_f;
                                let mut out = Vec::with_capacity(raw.len());
                                for head in raw.chunks(d * row) {
                                    for &from in order {
                                        out.extend_from_slice(&head[from * row..(from + 1) * row]);
                                    }
                                }
                                reordered = out;
                                &reordered
                            }
                            _ => raw,
                        };
                        let w = match (ty, kq_more(ty)) {
                            (mylodon_ternary::gguf::TYPE_Q6_K, _) => {
                                Weight::Kq6(mylodon_kernels::kq6::upload(&be, raw, out_f * in_f)?)
                            }
                            (mylodon_ternary::gguf::TYPE_Q4_K, _) => {
                                Weight::Kq4(mylodon_kernels::kq4::upload_rows(&be, raw, (out_f, in_f))?)
                            }
                            (_, Some(kind)) => {
                                Weight::KqMore(mylodon_kernels::kqmore::upload(&be, kind, raw, out_f * in_f)?)
                            }
                            _ => return Err(Error::Format),
                        };
                        return Ok(Linear { out_f, in_f, w, lora: None });
                    }
                    let _ = adapted;
                    let adapter = |_: &mut Vec<Master>, _: &mut u64| -> Result<Option<Adapter<T>>, Error> { Ok(None) };
                    if rotary && order.is_some() && quantized {
                        // A pre-quantised GLM checkpoint's q / k rows would be reordered in 4-bit form.
                        return Err(Error::Format);
                    }
                    if bitnet && !dense_weights {
                        // BitNet: ternary, as `WeightQuant` forms it, once (the base is frozen),
                        // and held as its `I2_S` codes: two bits a weight on the device, expanded
                        // to the dense values where a product needs them (the same values, so the
                        // same products).
                        let dense = dense_host::<f32>(file, &name)?;
                        let w = {
                            Weight::Ternary(mylodon_kernels::ternary::upload(&be, &dense, out_f, in_f)?)
                        };
                        return Ok(Linear { out_f, in_f, w, lora: adapter(&mut masters, &mut seed)? });
                    }
                    if dense_weights && !quantized {
                        let w = dense_host::<f32>(file, &name)?;
                        let w = if rotary { reorder(w, in_f) } else { w };
                        let w: Vec<T> = w.iter().map(|&v| T::from_f32(v)).collect();
                        let w = Weight::Dense(be.upload(&w)?);
                        return Ok(Linear { out_f, in_f, w, lora: adapter(&mut masters, &mut seed)? });
                    }
                    // The nested scales are expanded on the device (`DQ_NESTED`), not here as well. A
                    // full-precision checkpoint's weight is quantised here, as `load_in_4bit=True` does:
                    // NF4, blocks of 64, the scales double-quantised (bitsandbytes' defaults).
                    // A checkpoint's packed nibbles and nested codes are read in place (uploaded from
                    // the file, not copied out of it first).
                    let (st, in_file) = if file.view(&format!("{name}.quant_state.bitsandbytes__nf4")).is_some()
                        || file.view(&format!("{name}.quant_state.bitsandbytes__fp4")).is_some()
                    {
                        let (st, packed, codes) = bnb_format::read_parts(file, &name, false)?;
                        (st, Some((packed, codes)))
                    } else if let Some(st) = quantized_here.remove(&name) {
                        (st, None)
                    } else {
                        let dense = dense_host::<f32>(file, &name)?;
                        let dense = if rotary { reorder(dense, in_f) } else { dense };
                        (mylodon_quant::quantize_4bit(&dense, &[out_f, in_f], QuantType::Nf4, 64, true)?, None)
                    };
                    let packed = in_file.map_or(st.packed.as_slice(), |(p, _)| p);
                    if st.shape != [out_f, in_f] {
                        return Err(Error::Format);
                    }
                    let lut = match st.quant_type {
                        QuantType::Nf4 => &NF4,
                        QuantType::Fp4 => &FP4,
                    };
                    let absmax = match &st.nested {
                        Some(n) => Absmax::Nested(Nested {
                            codes: in_file.and_then(|(_, c)| c).unwrap_or(&n.codes),
                            absmax: &n.absmax,
                            code: &n.code,
                            offset: n.offset,
                            blocksize: n.blocksize,
                        }),
                        None => Absmax::Plain(&st.absmax),
                    };
                    let q = Quant4 { packed, absmax, lut, blocksize: st.blocksize, numel: st.numel() };
                    let w = quant4::upload_with::<T>(&be, &q, &mut tables)?;
                    Ok(Linear { out_f, in_f, w: Weight::Quant(w), lora: adapter(&mut masters, &mut seed)? })
                };
            let q = linear("self_attn.q_proj", h, cfg.hidden, true, true)?;
            let k = linear("self_attn.k_proj", kv, cfg.hidden, true, true)?;
            let v = linear("self_attn.v_proj", kv, cfg.hidden, false, true)?;
            let o = linear("self_attn.o_proj", cfg.hidden, h, false, true)?;
            let gate = linear(&format!("{mlp_name}.gate_proj"), inter, cfg.hidden, false, true)?;
            let up = linear(&format!("{mlp_name}.up_proj"), inter, cfg.hidden, false, true)?;
            let down = linear(&format!("{mlp_name}.down_proj"), cfg.hidden, inter, false, true)?;
            let moe = match moe_cfg {
                Some(c) => {
                    let mut experts = Vec::with_capacity(c.experts);
                    for e in 0..c.experts {
                        let ex = format!("mlp.experts.{e}");
                        experts.push(Mlp {
                            gate: linear(&format!("{ex}.gate_proj"), c.inter, cfg.hidden, false, false)?,
                            up: linear(&format!("{ex}.up_proj"), c.inter, cfg.hidden, false, false)?,
                            down: linear(&format!("{ex}.down_proj"), cfg.hidden, c.inter, false, false)?,
                            kind: Gate::Swiglu,
                        });
                    }
                    let router = dense_host::<f32>(file, &format!("model.layers.{i}.mlp.gate.weight"))?;
                    let bias = dense_host::<f32>(file, &format!("model.layers.{i}.mlp.gate.e_score_correction_bias"))?;
                    if router.len() != c.experts * cfg.hidden || bias.len() != c.experts {
                        return Err(Error::Format);
                    }
                    let router_dev = be.upload(&router)?;
                    Some(Moe { experts, router, router_dev, bias })
                }
                None => None,
            };
            let attn_norm = small.take(&be, file, &format!("model.layers.{i}.input_layernorm.weight"))?;
            // Gemma's norm before the MLP has its own name; `post_attention_layernorm` is its norm
            // after attention (before the residual add).
            let mlp_norm_name =
                if cfg.gemma.is_some() { "pre_feedforward_layernorm" } else { "post_attention_layernorm" };
            let mlp_norm = small.take(&be, file, &format!("model.layers.{i}.{mlp_norm_name}.weight"))?;
            let qk_norm = if cfg.qk_norm {
                let norm =
                    |which: &str| dense_host::<f32>(file, &format!("model.layers.{i}.self_attn.{which}_norm.weight"));
                let (qn, kn) = (reorder(norm("q")?, 1), reorder(norm("k")?, 1));
                let as_t = |v: Vec<f32>| -> Vec<T> { v.iter().map(|&x| T::from_f32(x)).collect() };
                Some([small.put(&be, &as_t(qn))?, small.put(&be, &as_t(kn))?])
            } else {
                None
            };
            let qkv_bias = if cfg.attn_bias {
                let bias =
                    |which: &str| dense_host::<f32>(file, &format!("model.layers.{i}.self_attn.{which}_proj.bias"));
                let as_t = |v: Vec<f32>| -> Vec<T> { v.iter().map(|&x| T::from_f32(x)).collect() };
                let (bq, bk, bv) = (reorder(bias("q")?, 1), reorder(bias("k")?, 1), bias("v")?);
                Some([be.upload(&as_t(bq))?, be.upload(&as_t(bk))?, be.upload(&as_t(bv))?])
            } else {
                None
            };
            let sub_norms = if cfg.family == Family::BitNet {
                Some([
                    small.take(&be, file, &format!("model.layers.{i}.self_attn.attn_sub_norm.weight"))?,
                    small.take(&be, file, &format!("model.layers.{i}.mlp.ffn_sub_norm.weight"))?,
                ])
            } else {
                None
            };
            let gemma = match &cfg.gemma {
                Some(g) => Some(GemmaLayer {
                    post_attn: small.take(&be, file, &format!("model.layers.{i}.post_attention_layernorm.weight"))?,
                    post_ffw: small.take(&be, file, &format!("model.layers.{i}.post_feedforward_layernorm.weight"))?,
                    full: *g.full.get(i).ok_or(Error::Format)?,
                }),
                None => None,
            };
            let kind = match cfg.family {
                Family::BitNet => Gate::Relu2,
                // `gelu_pytorch_tanh`.
                Family::Gemma3 => Gate::GegluApprox,
                _ => Gate::Swiglu,
            };
            layers.push(Layer {
                attn_norm,
                mlp_norm,
                qk_norm,
                qkv: Qkv { q, k, v },
                qkv_bias,
                o,
                mlp: Mlp { gate, up, down, kind },
                moe,
                sub_norms,
                gemma,
            });
        }
        // Every tensor's double-quant scales in one launch (their expansions were deferred).
        quant4::finish(&be, &mut tables)?;
        let mut model = Self {
            cfg,
            lora,
            be,
            embed,
            embed_host,
            embed_codes,
            lm_head,
            head_codes,
            table,
            head_screen: std::sync::OnceLock::new(),
            norm,
            layers,
            cos,
            sin,
            local_rope,
            max_len,
        };
        if init == AdapterInit::Random {
            return Err(Error::Rejected);
        }
        // The norm weights, in the order they were taken: the final norm, then each layer's two
        // (and its q / k norms).
        let Self { be, norm, layers, .. } = &mut model;
        small.fill(
            be,
            std::iter::once(norm).chain(layers.iter_mut().flat_map(|l| {
                let mut v = vec![&mut l.attn_norm, &mut l.mlp_norm];
                if let Some([q, k]) = &mut l.qk_norm {
                    v.extend([q, k]);
                }
                if let Some([a, f]) = &mut l.sub_norms {
                    v.extend([a, f]);
                }
                if let Some(g) = &mut l.gemma {
                    v.extend([&mut g.post_attn, &mut g.post_ffw]);
                }
                v
            })),
        )?;
        Ok(model)
    }

    /// The backend this model runs on.
    #[must_use]
    pub fn backend(&self) -> Backend {
        self.be
    }

    /// The one sequence's offsets `[0, m]` where the attention needs them bound (Vulkan, whose
    /// unused slot would read as offsets), uploaded once per pass for every layer; elsewhere
    /// `None`, which the body reads as one sequence, with no upload at all.
    fn offsets(&self, m: usize) -> Result<Option<Buffer<i32>>, Error> {
        if self.be.lowering() != Lowering::SpirV {
            return Ok(None);
        }
        Ok(Some(self.be.upload_scratch(&[0, i32::try_from(m).map_err(|_| Error::Geometry)?])?))
    }

    /// The attention of a pass over `m` tokens: `seqs` equal sequences back to back (with
    /// `offsets` only for one sequence, where Vulkan needs them bound).
    fn attention<'a>(&self, m: usize, seqs: usize, offsets: Option<&'a Buffer<i32>>) -> Attention<'a> {
        #[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, reason = "head_dim is small")]
        let scale = (1.0 / (self.cfg.head_dim as f64).sqrt()) as f32;
        Attention {
            tokens: m,
            p: Params {
                heads: self.cfg.heads,
                kv_heads: self.cfg.kv_heads,
                d: self.cfg.head_dim,
                causal: true,
                window: self.cfg.window,
                scale,
                softcap: 0.0,
            },
            cu_seqlens: if seqs == 1 { offsets } else { None },
            seqs,
            longest: 0,
        }
    }

    /// [`Self::attention`] with a varlen pass's offsets and rope rows where it has them.
    fn shape<'a>(
        &self,
        m: usize,
        seqs: usize,
        offsets: Option<&'a Buffer<i32>>,
        varlen: Option<&'a Varlen>,
    ) -> Shape<'a> {
        match varlen {
            Some(v) => Shape {
                at: Attention { cu_seqlens: Some(&v.cu), seqs: 1, longest: v.longest, ..self.attention(m, 1, None) },
                rope: Some(&v.rope),
            },
            None => Shape { at: self.attention(m, seqs, offsets), rope: None },
        }
    }

    /// One layer forward. With `next_norm`, its closing residual add and the next norm (the
    /// next layer's attention norm, or the final one) run as one launch, and the next input
    /// arrives normalised.
    fn layer_forward(
        &self,
        l: &Layer<T>,
        at: &Shape<'_>,
        m: usize,
        x: Input<T>,
        next_norm: Option<&Buffer<T>>,
    ) -> Result<(Input<T>, Saved<T>), Error> {
        let (next, saved) = self.layer_run(l, at, m, x, next_norm, true, None)?;
        Ok((next.ok_or(Error::Format)?, saved))
    }

    /// One layer forward; with `output` false, only what the backward needs; with `kv`, filling
    /// or stepping a [`KvCache`].
    #[expect(clippy::too_many_arguments, reason = "the layer, its input, and what it is for")]
    #[expect(clippy::too_many_lines, reason = "one layer, in order")]
    fn layer_run(
        &self,
        l: &Layer<T>,
        sh: &Shape<'_>,
        m: usize,
        input: Input<T>,
        next_norm: Option<&Buffer<T>>,
        output: bool,
        kv: Option<Kv<'_, T>>,
    ) -> Result<(Option<Input<T>>, Saved<T>), Error> {
        let be = &self.be;
        let c = &self.cfg;
        let at = &sh.at;
        // Gemma 3: norms scaling by `1 + w`; a local layer's window and rope tables; the attention
        // scaled by `query_pre_attn_scalar^-1/2`.
        let var = if c.gemma.is_some() { Variant::Gemma } else { Variant::Llama };
        let local = l.gemma.as_ref().is_some_and(|g| !g.full);
        let gemma_at;
        let at = match &c.gemma {
            Some(g) => {
                let mut a = *at;
                a.p.window = if local { g.window } else { 0 };
                #[expect(clippy::cast_possible_truncation, reason = "a float32 scale")]
                let scale = (1.0 / g.query_scalar.sqrt()) as f32;
                a.p.scale = scale;
                gemma_at = a;
                &gemma_at
            }
            None => at,
        };
        let (tcos, tsin) = match (&self.local_rope, local) {
            (Some((lc, ls)), true) => (lc, ls),
            _ => (&self.cos, &self.sin),
        };
        // (A varlen pass carries the global tables' rows: not for a local layer.)
        if local && sh.rope.is_some() {
            return Err(Error::Rejected);
        }
        let (hq, hkv) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
        // Every buffer below is overwritten whole by its producer (a norm, a GEMM, rope,
        // attention, or a full copy) before anything reads it, so each takes pooled scratch.
        // BitNet: each norm feeding projections quantises its output in its own launch.
        let bit_layer = l.sub_norms.is_some();
        let (x, h1, rstd1, hq1) = match input {
            Input::Normed { x, h, rstd, q } => (x, h, rstd, q),
            Input::Plain(x) => {
                let (mut h1, mut rstd1) = (be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
                let mut hq1 = if bit_layer { Some(be.scratch::<T>(m * c.hidden)?) } else { None };
                wave1::rms_quant_forward_on(
                    be,
                    var,
                    m,
                    c.hidden,
                    &x,
                    &l.attn_norm,
                    c.rms_eps,
                    &mut h1,
                    &mut rstd1,
                    hq1.as_mut(),
                )?;
                (x, h1, rstd1, hq1)
            }
        };
        // The cache's two buffers apart, so a view of one can live beside a write into the other.
        let (mut ck, mut cv, past, filling, batch) = match kv {
            None => (None, None, 0, false, None),
            Some(Kv::Fill(k, v)) => (Some(k), Some(v), 0, true, None),
            Some(Kv::Step { k, v, past }) => (Some(k), Some(v), past, false, None),
            Some(Kv::Batch { table, keys }) => (None, None, 0, false, Some((table, keys))),
        };
        let stepping = ck.is_some() && !filling;
        let (mut q0, mut k0) = (be.scratch::<T>(m * hq)?, be.scratch::<T>(m * hkv)?);
        // A cached step of one token writes its value straight into its cache row where it can.
        let v_cached = match cv.as_deref_mut() {
            // (With a value bias the value is completed after its projection, in its row.)
            Some(cv) if stepping && m == 1 && l.qkv_bias.is_none() && l.sub_norms.is_none() => {
                lora::lora_qkv_forward_v_at(be, &l.qkv, &h1, &mut q0, &mut k0, (cv, past * hkv))?
            }
            _ => false,
        };
        // A prefill's values, or a cached chunk's of several tokens, written into the cache's rows
        // in place where the device has views (a copy into them after, before).
        let mut v_view = match cv.as_deref_mut() {
            Some(cv) if !v_cached => be.view_mut(cv, past * hkv, m * hkv)?,
            _ => None,
        };
        let mut v_own = None;
        if !v_cached {
            let v: &mut Buffer<T> = match &mut v_view {
                Some(view) => view,
                None => v_own.insert(be.scratch::<T>(m * hkv)?),
            };
            if l.sub_norms.is_some() {
                lora::bitnet_qkv_forward(be, &l.qkv, m, (&h1, hq1.as_ref()), [&mut q0, &mut k0, v])?;
            } else {
                lora::lora_qkv_forward(be, &l.qkv, m, &h1, &mut q0, &mut k0, v)?;
            }
            if let Some([_, _, bv]) = &l.qkv_bias {
                self.add_bias(m, bv, v)?;
            }
        }
        if let Some([bq, bk, _]) = &l.qkv_bias {
            self.add_bias(m, bq, &mut q0)?;
            self.add_bias(m, bk, &mut k0)?;
        }
        let mut q = be.scratch::<T>(m * hq)?;
        let shape = (c.heads, c.kv_heads, c.head_dim);
        let mut k_own = None;
        // A cached step (Llama-variant norms): each head's norm and the rope in one launch where the
        // device has it, the key into its cache row (no backward reads the norms' saved state).
        let fused = match (&l.qk_norm, ck.as_deref_mut()) {
            (Some([qn, kn]), Some(ck)) if stepping && var == Variant::Llama => wave1::rope_norm_at(
                be,
                (past, m),
                shape,
                &q0,
                &k0,
                (qn, kn, c.rms_eps),
                (tcos, tsin),
                &mut q,
                (ck, past * hkv),
            )?,
            // A prefill filling the cache, one sequence: the same launch from table row 0, the keys
            // into a buffer of their own (the attention reads it; it is copied into the cache below),
            // where the norms and the rope took three launches (no backward reads the saved state).
            (Some([qn, kn]), Some(_))
                if filling
                    && var == Variant::Llama
                    && batch.is_none()
                    && (sh.rope.is_some() || at.seqs == 1) =>
            {
                let mut k = be.scratch::<T>(m * hkv)?;
                let tables = sh.rope.map_or((tcos, tsin), |(c, s)| (c, s));
                let done =
                    wave1::rope_norm_at(be, (0, m), shape, &q0, &k0, (qn, kn, c.rms_eps), tables, &mut q, (&mut k, 0))?;
                // Kept only if the launch ran: elsewhere the keys go the usual way (a view or a copy).
                if done {
                    k_own = Some(k);
                }
                done
            }
            _ => false,
        };
        // Qwen3: each head's `q` and `k` normalised over `head_dim` before rope (rows of `d`).
        let qk = if fused {
            None
        } else if let Some([qn, kn]) = &l.qk_norm {
            let d = c.head_dim;
            let (mut q1, mut rq) = (be.scratch::<T>(m * hq)?, be.scratch::<f32>(m * c.heads)?);
            wave1::rms_forward_on(be, var, m * c.heads, d, &q0, qn, c.rms_eps, &mut q1, &mut rq)?;
            let (mut k1, mut rk) = (be.scratch::<T>(m * hkv)?, be.scratch::<f32>(m * c.kv_heads)?);
            wave1::rms_forward_on(be, var, m * c.kv_heads, d, &k0, kn, c.rms_eps, &mut k1, &mut rk)?;
            let saved = QkSaved { q0, rq, k0, rk };
            (q0, k0) = (q1, k1);
            Some(saved)
        } else {
            None
        };
        // A cached step's key: rotated at its position's table row and written into its cache row.
        let k_cached = fused
            || match ck.as_deref_mut() {
                Some(ck) if stepping => {
                    let tables = (tcos, tsin);
                    wave1::rope_pair_at(be, (past, m), shape, &q0, &k0, tables, &mut q, (ck, past * hkv))?
                }
                _ => false,
            };
        // A prefill's keys rotated straight into the cache's rows where the device has views.
        let mut k_view = match ck.as_deref_mut() {
            Some(ck) if filling => be.view_mut(ck, 0, m * hkv)?,
            _ => None,
        };
        if !k_cached {
            let k: &mut Buffer<T> = match &mut k_view {
                Some(view) => view,
                None => k_own.insert(be.scratch::<T>(m * hkv)?),
            };
            // A batched step: each row at its session's position (the bits of its own step).
            if let Some((_, keys)) = batch {
                let shape = (m, c.heads, c.kv_heads, c.head_dim);
                if !be.try_rope_rows(shape, &q0, &k0, (tcos, tsin), keys, &mut q, k)? {
                    return Err(Error::LoweringUnavailable);
                }
            }
            // A step otherwise takes its positions' rows of the tables, as one sequence.
            let rows = if stepping { Some(self.rope_rows_in((tcos, tsin), past, m)?) } else { None };
            // A varlen pass: its tables' rows a token, as one sequence.
            let (cos, sin, (seqs, seq)) = match (&rows, sh.rope) {
                (Some((cos, sin)), _) | (None, Some((cos, sin))) => (cos, sin, (1, m)),
                (None, None) => (tcos, tsin, (at.seqs, m / at.seqs)),
            };
            if batch.is_none() {
                wave1::rope_pair_on(
                    be,
                    RopeShape { batch: seqs, seq, heads: c.heads, heads_k: c.kv_heads, head_dim: c.head_dim },
                    false,
                    &q0,
                    &k0,
                    cos,
                    sin,
                    &mut q,
                    k,
                )?;
            }
        }
        let (mut attn, mut lse) = (be.scratch::<T>(m * hq)?, be.scratch::<f32>(m * c.heads)?);
        // Where the device has no views (Vulkan), a prefill's keys and values go into the cache and,
        // as the attention's `f16` operand, in one launch just before it; the copies are skipped.
        let mut stored = false;
        if !stepping && batch.is_none() {
            if filling && k_view.is_none() && v_view.is_none() {
                drop((k_view, v_view));
                if let (Some(ck), Some(cv), Some(k), Some(v)) = (ck.as_deref_mut(), cv.as_deref_mut(), &k_own, &v_own) {
                    let shape = (m, c.heads, c.kv_heads, c.head_dim);
                    stored = be.try_kv_store_half(shape, (k, v), (ck, cv), past * hkv)?;
                }
                let k: &Buffer<T> = k_own.as_ref().ok_or(Error::Format)?;
                let v: &Buffer<T> = v_own.as_ref().ok_or(Error::Format)?;
                ops::attention_forward(be, at, &q, k, v, &mut attn, &mut lse)?;
            } else {
                let k: &Buffer<T> = k_view.as_deref().or(k_own.as_ref()).ok_or(Error::Format)?;
                let v: &Buffer<T> = v_view.as_deref().or(v_own.as_ref()).ok_or(Error::Format)?;
                ops::attention_forward(be, at, &q, k, v, &mut attn, &mut lse)?;
                drop((k_view, v_view));
            }
        } else {
            drop((k_view, v_view));
        }
        // Keys and values copied into the cache where they were not written in place.
        if let (Some(ck), Some(k)) = (ck.as_deref_mut(), &k_own)
            && (filling || stepping)
            && !stored
        {
            be.copy(k, 0, ck, past * hkv, m * hkv)?;
        }
        if let (Some(cv), Some(v)) = (cv.as_deref_mut(), &v_own)
            && (filling || stepping)
            && !stored
        {
            be.copy(v, 0, cv, past * hkv, m * hkv)?;
        }
        if let Some((table, keys)) = batch {
            let (Some(k), Some(v)) = (&k_own, &v_own) else { return Err(Error::Format) };
            let unavailable = || Error::LoweringUnavailable;
            be.try_kv_store_rows((m, hkv), (k, v), table, keys)?.then_some(()).ok_or_else(unavailable)?;
            let shape = (c.heads, c.kv_heads, c.head_dim, m);
            be.try_attn_decode_multi(shape, at.p.scale, &q, table, keys, &mut attn)?
                .then_some(())
                .ok_or_else(unavailable)?;
        }
        if stepping {
            let (Some(ck), Some(cv)) = (ck, cv) else { return Err(Error::Format) };
            let window = at.p.window;
            // An extension of many tokens: the prefill's tensor-core attention with its queries at
            // `past ..` (a turn's tokens, a prompt's later chunks), where the decode attention ran
            // it a query at a time (~3.5x a prefill's time a token).
            let many = m >= ext_tc_min()
                && at.p.softcap == 0.0
                && mylodon_kernels::ops::tensor_cores()
                && mylodon_kernels::ops::tc_attention();
            let shape = (c.heads, c.kv_heads, c.head_dim);
            // Heads 256 wide (Gemma 3) have the windowed entry; the others need no window to reach back.
            let tc = many
                && (be.try_attn_tc_window(
                    (m, past),
                    shape,
                    (at.p.scale, window),
                    &q,
                    (ck, cv),
                    &mut attn,
                    &mut lse,
                )? || (window == 0 || past + m <= window)
                    && be.try_attn_tc_ext((m, past), shape, at.p.scale, &q, (ck, cv), &mut attn, &mut lse)?);
            if many && !tc {
                slow::note(
                    "a continued chat's attention one query at a time (head size {a}, window {b})",
                    c.head_dim,
                    window,
                );
            }
            if tc {
            } else if window == 0 || past + m <= window {
                let shape = (c.heads, c.kv_heads, c.head_dim, past + 1, m);
                if !be.try_attn_decode(shape, at.p.scale, &q, ck, cv, &mut attn)? {
                    return Err(Error::LoweringUnavailable);
                }
            } else if !be.try_attn_decode_window(
                (c.heads, c.kv_heads, c.head_dim, past + 1, m),
                (at.p.scale, window),
                &q,
                ck,
                cv,
                &mut attn,
            )? {
                // A local layer past its window (Gemma 3): each query against its own last `window`
                // keys, a view of the cache from there (query `i` sees keys `0..past + 1 + i`).
                let qd = c.heads * c.head_dim;
                for i in 0..m {
                    let keys = past + 1 + i;
                    let from = keys.saturating_sub(window);
                    let n = keys - from;
                    let unavailable = || Error::LoweringUnavailable;
                    let kw = be.view(ck, from * hkv, n * hkv)?.ok_or_else(unavailable)?;
                    let vw = be.view(cv, from * hkv, n * hkv)?.ok_or_else(unavailable)?;
                    let qi = be.view(&q, i * qd, qd)?.ok_or_else(unavailable)?;
                    let mut oi = be.view_mut(&mut attn, i * qd, qd)?.ok_or_else(unavailable)?;
                    let shape = (c.heads, c.kv_heads, c.head_dim, n, 1);
                    if !be.try_attn_decode(shape, at.p.scale, &qi, &kw, &vw, &mut oi)? {
                        return Err(Error::LoweringUnavailable);
                    }
                }
            }
        }
        // What the backward keeps (a training forward has no cache, so its own buffers); keys or
        // values written into a cache in place leave an empty stand-in.
        let k = match k_own {
            Some(k) => k,
            None => be.scratch::<T>(0)?,
        };
        let v = match v_own {
            Some(v) => v,
            None => be.scratch::<T>(0)?,
        };
        let mut o = be.scratch::<T>(m * c.hidden)?;
        // x2 = x + o and its norm, below (or fused into `o_proj`'s launch, a decode step's).
        let (mut x2, mut h2, mut rstd2) =
            (be.scratch::<T>(m * c.hidden)?, be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
        let mut h2q = if bit_layer { Some(be.scratch::<T>(m * c.hidden)?) } else { None };
        let mut normed = false;
        // BitNet: the attention normalised (`attn_sub_norm`), then `o_proj` on it quantised.
        let attn_sub = if let Some([sub, _]) = &l.sub_norms {
            let (mut attn_n, mut rstd_a) = (be.scratch::<T>(m * hq)?, be.scratch::<f32>(m)?);
            let mut aq = be.scratch::<T>(m * hq)?;
            let eps = c.rms_eps;
            wave1::rms_quant_forward_on(be, var, m, hq, &attn, sub, eps, &mut attn_n, &mut rstd_a, Some(&mut aq))?;
            // A decode step: `o_proj` with x2 and its norm in its last block (the same bits).
            let after = NormAfter {
                eps: c.rms_eps,
                alpha: 1.0,
                add: Some((&x, &mut x2)),
                w: &l.mlp_norm,
                y: &mut h2,
                rstd: &mut rstd2,
                q: h2q.as_mut(),
            };
            normed = l.o.forward_quantized_norm(be, m, &attn_n, &aq, &mut o, after)?;
            if !normed {
                l.o.forward_quantized(be, m, &attn_n, &aq, &mut o)?;
            }
            Some((attn_n, rstd_a))
        } else {
            lora::lora_w_forward(be, &l.o, m, &attn, &mut o)?;
            // Gemma 3: the attention output normalised before the residual add.
            if let Some(g) = &l.gemma {
                let (mut on, mut ro) = (be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
                wave1::rms_forward_on(be, var, m, c.hidden, &o, &g.post_attn, c.rms_eps, &mut on, &mut ro)?;
                o = on;
            }
            None
        };
        if !normed {
            // x2 = x + o and its norm in one launch (the bits of `ops::add` then `rms_forward_on`).
            wave1::add_rms_quant_forward_on(
                be,
                var,
                m,
                c.hidden,
                1.0,
                &o,
                &x,
                &l.mlp_norm,
                c.rms_eps,
                &mut x2,
                &mut h2,
                &mut rstd2,
                h2q.as_mut(),
            )?;
        }
        let (mut moe_saved, mut bit) = (None, None);
        let (y, mlp) = if let (Some([_, ffn_sub]), Some((attn_n, rstd_a))) = (&l.sub_norms, attn_sub) {
            // BitNet: the MLP with its sub-norm, every projection on its quantised input.
            let mut y = if output { Some(be.scratch::<T>(m * c.hidden)?) } else { None };
            // x3 = x2 + y and the next norm in `down`'s launch where it can be (a decode step).
            let mut tail = match (output, next_norm) {
                (true, Some(w)) => {
                    let final_norm = std::ptr::eq(w, &raw const self.norm);
                    let (x3, h, rstd) =
                        (be.scratch::<T>(m * c.hidden)?, be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
                    let nq = if final_norm { None } else { Some(be.scratch::<T>(m * c.hidden)?) };
                    Some((w, x3, h, rstd, nq))
                }
                _ => None,
            };
            let after = tail.as_mut().map(|(w, x3, h, rstd, nq)| NormAfter {
                eps: c.rms_eps,
                alpha: 1.0,
                add: Some((&x2, x3)),
                w,
                y: h,
                rstd,
                q: nq.as_mut(),
            });
            let (bm, normed) = lora::bitnet_mlp_forward(
                be,
                &l.mlp,
                (ffn_sub, c.rms_eps),
                m,
                (&h2, h2q.take()),
                y.as_mut().map(|y| (y, after)),
            )?;
            if normed && let Some((_, x3, h, rstd, nq)) = tail {
                let mlp = MlpSaved { e: be.scratch::<T>(0)?, g: be.scratch::<T>(0)? };
                bit = Some(BitSaved { attn_n, rstd_a, mlp: bm });
                let next = Input::Normed { x: x3, h, rstd, q: nq };
                return Ok((
                    Some(next),
                    Saved { qk, x, rstd1, h1, q, k, v, attn, lse, x2, rstd2, h2, mlp, moe: None, bit },
                ));
            }
            bit = Some(BitSaved { attn_n, rstd_a, mlp: bm });
            let mlp = MlpSaved { e: be.scratch::<T>(0)?, g: be.scratch::<T>(0)? };
            let Some(y) = y else {
                return Ok((None, Saved { qk, x, rstd1, h1, q, k, v, attn, lse, x2, rstd2, h2, mlp, moe: None, bit }));
            };
            (y, mlp)
        } else {
            if !output {
                let mlp = lora::lora_mlp_saved(be, &l.mlp, m, &h2)?;
                // A GLM layer's routed experts run whole: the backward reads their outputs too.
                let moe = match &l.moe {
                    Some(moe) => {
                        let routing = self.moe_route(moe, m, &h2)?;
                        Some(self.moe_experts(moe, routing, &h2, true)?)
                    }
                    None => None,
                };
                return Ok((None, Saved { qk, x, rstd1, h1, q, k, v, attn, lse, x2, rstd2, h2, mlp, moe, bit }));
            }
            let mut y = be.scratch::<T>(m * c.hidden)?;
            let mlp = lora::lora_mlp_forward(be, &l.mlp, m, &h2, &mut y)?;
            // Gemma 3: the MLP's output normalised before the residual add.
            if let Some(g) = &l.gemma {
                let (mut yn, mut ry) = (be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
                wave1::rms_forward_on(be, var, m, c.hidden, &y, &g.post_ffw, c.rms_eps, &mut yn, &mut ry)?;
                y = yn;
            }
            // GLM: the routed experts' sum, then the shared expert's output added (`Glm4MoeMoE`);
            // a training forward keeps what their backward reads.
            if let Some(moe) = &l.moe {
                (y, moe_saved) = self.moe_forward(moe, m, &h2, &y)?;
            }
            (y, mlp)
        };
        let mut x3 = be.scratch::<T>(m * c.hidden)?;
        let next = if let Some(w) = next_norm {
            // x3 = x2 + y and the next norm in one launch (the bits of `ops::add` then the norm).
            let (mut h, mut rstd) = (be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
            // The next layer's input quantised with its norm -- not the final norm's (the head's).
            let final_norm = std::ptr::eq(w, &raw const self.norm);
            let mut q = if bit_layer && !final_norm { Some(be.scratch::<T>(m * c.hidden)?) } else { None };
            wave1::add_rms_quant_forward_on(
                be,
                var,
                m,
                c.hidden,
                1.0,
                &y,
                &x2,
                w,
                c.rms_eps,
                &mut x3,
                &mut h,
                &mut rstd,
                q.as_mut(),
            )?;
            Input::Normed { x: x3, h, rstd, q }
        } else {
            ops::add(be, 1.0, &y, &x2, &mut x3)?;
            Input::Plain(x3)
        };
        Ok((Some(next), Saved { qk, x, rstd1, h1, q, k, v, attn, lse, x2, rstd2, h2, mlp, moe: moe_saved, bit }))
    }

    /// The final hidden state `[m, hidden]` for `ids` and its final norm, `(x, h, rstd)`, with
    /// every layer's checkpoint. The last layer forms the final norm with its closing add.
    #[expect(clippy::type_complexity, reason = "the checkpoints, then the final state and its norm")]
    fn trunk(&self, ids: &[i32]) -> Result<(Vec<Checkpoint<T>>, (Buffer<T>, Buffer<T>, Buffer<f32>)), Error> {
        self.check_ids(ids)?;
        let bids = self.be.upload_scratch(ids)?;
        // Only the logits and generation take this trunk: no backward follows.
        self.trunk_on(ids, &bids, (1, None), false)
    }

    /// The embedding rows of `ids` (also on the device as `bids`), `[m, hidden]`: gathered on the
    /// device, or for an untied model on the host and uploaded.
    fn embedded(&self, ids: &[i32], bids: &Buffer<i32>) -> Result<Buffer<T>, Error> {
        let hidden = self.cfg.hidden;
        if let Some(host) = &self.embed_host {
            let mut rows = Vec::with_capacity(ids.len() * hidden);
            for &t in ids {
                let t = usize::try_from(t).map_err(|_| Error::Geometry)?;
                rows.extend_from_slice(host.get(t * hidden..(t + 1) * hidden).ok_or(Error::Geometry)?);
            }
            return self.embed_scaled(self.be.upload_scratch(&rows)?);
        }
        let mut out = self.be.scratch::<T>(ids.len() * hidden)?;
        if let Some(q) = &self.embed_codes {
            self.be.try_embed_kq4(hidden, bids, q.raw(), &mut out)?.then_some(()).ok_or(Error::LoweringUnavailable)?;
        } else if let Some(q) = &self.table {
            self.be.try_embed_kq6(hidden, bids, q.raw(), &mut out)?.then_some(()).ok_or(Error::LoweringUnavailable)?;
        } else {
            ops::embed(&self.be, hidden, bids, &self.embed, &mut out)?;
        }
        self.embed_scaled(out)
    }

    /// Gemma 3's embedding scale: the rows times `sqrt(hidden)` rounded to the compute type (as
    /// `Gemma3TextScaledWordEmbedding` casts its normaliser), each product rounded; other
    /// families' rows as they are.
    fn embed_scaled(&self, rows: Buffer<T>) -> Result<Buffer<T>, Error> {
        if self.cfg.gemma.is_none() {
            return Ok(rows);
        }
        #[expect(clippy::cast_precision_loss, reason = "hidden is far below 2^24")]
        let normaliser = T::from_f32((self.cfg.hidden as f32).sqrt()).to_f32();
        let zero = self.be.zeros::<T>(rows.len())?;
        let mut out = self.be.scratch::<T>(rows.len())?;
        ops::add(&self.be, normaliser, &rows, &zero, &mut out)?;
        Ok(out)
    }

    /// The head as the greedy screen reads it: the word table's blocks where they are held alone, else
    /// [`Self::head_w`].
    fn head_weight(&self) -> HeadWeight<'_, T> {
        match &self.table {
            Some(q) => HeadWeight::Kq6(q.raw()),
            None => HeadWeight::Dense(self.head_w()),
        }
    }

    /// The loss head's weight `[vocab, hidden]`: `lm_head`, or the embedding when they are tied.
    fn head_w(&self) -> &Buffer<T> {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    /// The most new ids one cached pass takes: all of them while a pass that long fits the free
    /// memory (one pass is the fastest: the extension path is ~1.6x slower a token at 500-token
    /// segments, Qwen3-4B on an RTX 4060), else as many as fit, at least [`PREFILL_CHUNK`]. A
    /// token's activations are priced as a training pass's (`Self::pass_tokens_fitting`'s
    /// `per`, ~0.9x what an inference pass measured) with half again to spare, past
    /// [`KV_CACHE_MARGIN`].
    fn prefill_chunk(&self) -> usize {
        if let Some(c) = prefix_chunk() {
            return c;
        }
        let c = &self.cfg;
        let inter = c.moe.as_ref().map_or(c.inter, |e| c.inter.max((e.top_k + e.shared) * e.inter));
        let per = 3 * (4 * c.heads * c.head_dim + 4 * c.kv_heads * c.head_dim + 6 * inter + 8 * c.hidden);
        self.be
            .free_bytes()
            .map_or(PREFILL_CHUNK, |free| (free.saturating_sub(KV_CACHE_MARGIN) / per.max(1)).max(PREFILL_CHUNK))
    }

    /// `ids` fit the model: non-empty, at most `max_len`, every one in the vocabulary.
    fn check_ids(&self, ids: &[i32]) -> Result<(), Error> {
        let m = ids.len();
        if m == 0 || m > self.max_len {
            return Err(Error::Geometry);
        }
        let vocab = i32::try_from(self.cfg.vocab).map_err(|_| Error::Geometry)?;
        if ids.iter().any(|&t| !(0..vocab).contains(&t)) {
            return Err(Error::Geometry);
        }
        Ok(())
    }

    /// [`Self::trunk`] on ids already on the device (checked by [`Self::check_ids`]).
    #[expect(clippy::type_complexity, reason = "the checkpoints, then the final state and its norm")]
    fn trunk_on(
        &self,
        ids: &[i32],
        bids: &Buffer<i32>,
        (seqs, varlen): (usize, Option<&Varlen>),
        keep: bool,
    ) -> Result<(Vec<Checkpoint<T>>, (Buffer<T>, Buffer<T>, Buffer<f32>)), Error> {
        // Checkpoints are kept for a backward (the `train` feature); a build without one has nothing
        // to keep them for.
        if keep {
            return Err(Error::Rejected);
        }
        let be = &self.be;
        let m = bids.len();
        let mut x = Input::Plain(self.embedded(ids, bids)?);
        let cu = self.offsets(m)?;
        let at = self.shape(m, seqs, cu.as_ref(), varlen);
        #[allow(unused_mut, reason = "pushed to under `train`")]
        let mut checkpoints = Vec::with_capacity(self.layers.len());
        #[allow(unused_variables, reason = "the checkpoints' (under `train`)")]
        let last = self.layers.len().saturating_sub(1);
        for (i, l) in self.layers.iter().enumerate() {
            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.attn_norm);
            #[allow(unused_variables, reason = "the checkpoints' (under `train`)")]
            let (next, saved) = self.layer_forward(l, &at, m, x, Some(next_norm))?;
            // A forward no backward follows (eval, a reference, generation) keeps nothing.
            if !keep {
                x = next;
                continue;
            }
            x = next;
        }
        let c = &self.cfg;
        let normed = match x {
            Input::Normed { x, h, rstd, .. } => (x, h, rstd),
            Input::Plain(x) => {
                let (mut h, mut rstd) = (be.scratch::<T>(m * c.hidden)?, be.scratch::<f32>(m)?);
                let var = if c.gemma.is_some() { Variant::Gemma } else { Variant::Llama };
                wave1::rms_forward_on(be, var, m, c.hidden, &x, &self.norm, c.rms_eps, &mut h, &mut rstd)?;
                (x, h, rstd)
            }
        };
        Ok((checkpoints, normed))
    }

    /// Every intermediate of every layer, as `f32` on the host, named `"{layer}.{tensor}"` in
    /// execution order — for bisecting a disagreement between two lowerings to the first op.
    ///
    /// # Errors
    /// As [`Self::forward`].
    #[doc(hidden)]
    pub fn trace(&self, ids: &[i32]) -> Result<Vec<(String, Vec<f32>)>, Error> {
        let be = &self.be;
        let m = ids.len();
        let bids = be.upload(ids)?;
        let mut x = self.embedded(ids, &bids)?;
        let host =
            |b: &Buffer<T>| -> Result<Vec<f32>, Error> { Ok(be.download(b)?.iter().map(|v| v.to_f32()).collect()) };
        let mut out = vec![("embed".to_owned(), host(&x)?)];
        let cu = self.offsets(m)?;
        let at = self.shape(m, 1, cu.as_ref(), None);
        for (i, l) in self.layers.iter().enumerate() {
            let (next, s) = self.layer_forward(l, &at, m, Input::Plain(x), None)?;
            let Input::Plain(next) = next else { return Err(Error::Format) };
            let (e, g) = s.bit.as_ref().map_or((&s.mlp.e, &s.mlp.g), |b| (&b.mlp.mlp.e, &b.mlp.mlp.g));
            if let Some(b) = &s.bit {
                out.push((format!("{i}.attn_n"), host(&b.attn_n)?));
                out.push((format!("{i}.hn"), host(&b.mlp.hn)?));
            }
            for (name, b) in [
                ("h1", &s.h1),
                ("q", &s.q),
                ("k", &s.k),
                ("v", &s.v),
                ("attn", &s.attn),
                ("x2", &s.x2),
                ("h2", &s.h2),
                ("gate", e),
                ("up", g),
                ("out", &next),
            ] {
                out.push((format!("{i}.{name}"), host(b)?));
            }
            x = next;
        }
        Ok(out)
    }

    /// The next token of greedy decoding after `ids`: the last position's logits reduced to
    /// their first largest index on the device (one word comes back, not a vocabulary of them).
    ///
    /// # Errors
    /// As [`Self::last_logits`].
    pub fn greedy_next(&self, ids: &[i32]) -> Result<u32, Error> {
        let scores = self.next_scores(ids)?;
        match self.first_of(&scores, &mut None)? {
            Some(i) => Ok(i),
            None => self.host_first(&scores),
        }
    }

    /// The last position's scores `[vocab]` of `ids`, on the device.
    fn next_scores(&self, ids: &[i32]) -> Result<Scores<T>, Error> {
        mylodon_kernels::profile::count("greedy_next", 1);
        let be = &self.be;
        let m = ids.len();
        let (_, (_, hall, _)) = self.trunk(ids)?;
        let c = &self.cfg;
        let mut h = be.scratch::<T>(c.hidden)?;
        be.copy(&hall, (m - 1) * c.hidden, &mut h, 0, c.hidden)?;
        self.head_scores(&h)
    }

    /// The scores `[vocab]` of one final-normed hidden row `h`: `f32` where the head has that
    /// product ([`Self::head_row_f32`]), else [`Self::head_row`]'s. Every greedy and sampled pick
    /// of one token's scores comes through here, so the two pick from the same ones.
    fn head_scores(&self, h: &Buffer<T>) -> Result<Scores<T>, Error> {
        Ok(match self.head_row_f32(h)? {
            Some(y) => Scores::Full(y),
            None => Scores::Rounded(self.head_row(h)?),
        })
    }

    /// [`Self::head_row`]'s logits as the `f32` sums it rounds to `T` ([`Self::head_rows_f32`]).
    fn head_row_f32(&self, h: &Buffer<T>) -> Result<Option<Buffer<f32>>, Error> {
        self.head_rows_f32(h, 1)
    }

    /// The scores `[m, vocab]` of `m` final-normed rows `h` as `f32`, a row's bits the same alone or
    /// among others. `None`, having run nothing, for a head read from `Q4_K` codes, in exact mode,
    /// or where the lowering has no such product.
    fn head_rows_f32(&self, h: &Buffer<T>, m: usize) -> Result<Option<Buffer<f32>>, Error> {
        let (be, (n, k)) = (&self.be, (self.cfg.vocab, self.cfg.hidden));
        // Written whole by the product: pooled scratch, no zero fill.
        let mut y = be.scratch::<f32>(m * n)?;
        let done = match self.head_codes_read() {
            Some(HeadCodes::Q6(q)) if m == 1 => be.try_gemv_kq6_f32((n, k), q, h, &mut y)?,
            Some(HeadCodes::Q6(q)) => be.try_gemv_kq6_rows_f32((m, n, k), q, h, &mut y)?,
            Some(HeadCodes::Q4(_)) => false,
            None => match &self.table {
                Some(q) => be.try_table_rows_f32((m, n, k), q.raw(), h, &mut y)?,
                None => ops::tensor_cores() && be.try_gemv_rows_f32((m, n, k), self.head_w(), h, &mut y)?,
            },
        };
        Ok(done.then_some(y))
    }

    /// The first largest of `scores` into `kept` on the device. `Ok(false)`, having run nothing,
    /// where the device argmax does not run.
    fn launch_first(&self, scores: &Scores<T>, kept: &mut Option<Buffer<i32>>) -> Result<bool, Error> {
        match scores {
            Scores::Full(y) => self.be.try_argmax_f32_launch(y, kept),
            Scores::Rounded(y) => self.be.try_argmax_launch(y, kept),
        }
    }

    /// [`Self::launch_first`], the index read back too. `None` where it does not run.
    fn first_of(&self, scores: &Scores<T>, kept: &mut Option<Buffer<i32>>) -> Result<Option<u32>, Error> {
        if !self.launch_first(scores, kept)? {
            return Ok(None);
        }
        let mut id = [0i32; 1];
        self.be.download_into(kept.as_ref().ok_or(Error::Format)?, &mut id)?;
        u32::try_from(id[0]).map_err(|_| Error::Geometry).map(Some)
    }

    /// The first largest of `scores` scanned on the host, where the device argmax does not run.
    fn host_first(&self, scores: &Scores<T>) -> Result<u32, Error> {
        let mut host = Vec::new();
        self.host_scores(scores, &mut host)?;
        first_of_row(&host)
    }

    /// `scores` on the host, into `out` (its contents replaced, its allocation kept).
    fn host_scores(&self, scores: &Scores<T>, out: &mut Vec<f32>) -> Result<(), Error> {
        out.clear();
        match scores {
            Scores::Full(y) => out.extend_from_slice(&self.be.download(y)?),
            Scores::Rounded(y) => out.extend(self.be.download(y)?.iter().map(|v| v.to_f32())),
        }
        Ok(())
    }

    /// The logits `[vocab]` of one final-normed hidden row `h`.
    fn head_row(&self, h: &Buffer<T>) -> Result<Buffer<T>, Error> {
        let c = &self.cfg;
        // `gemm_nt` writes every element (`c = r(a · bᵀ)`): pooled scratch, no zero fill.
        let mut logits = self.be.scratch::<T>(c.vocab)?;
        if self.head_by_codes(1, h, &mut logits)? {
            return Ok(logits);
        }
        // Fast mode: one warp a vocabulary row, where the tiled product had one row of tiles.
        if !(ops::tensor_cores() && self.be.try_gemv((c.vocab, c.hidden), self.head_w(), h, &mut logits)?) {
            ops::gemm_nt(&self.be, 1, c.vocab, c.hidden, h, self.head_w(), &mut logits)?;
        }
        Ok(logits)
    }

    /// The head's codes where a product reads them: in fast mode, and in any mode where no dense
    /// head is held (an untied served model's).
    fn head_codes_read(&self) -> Option<&HeadCodes> {
        let dense_absent = !self.cfg.tied && self.lm_head.is_none();
        self.head_codes.as_ref().filter(|_| ops::tensor_cores() || dense_absent)
    }

    /// `logits` (`[m, vocab]`) of the final-normed rows `h` (`[m, hidden]`) read from the head's
    /// codes ([`Self::head_codes`]): in fast mode, and in any mode where no dense head is held (an
    /// untied served model's). `false`, having done nothing, without codes or where the product
    /// does not run; the caller takes the dense head.
    fn head_by_codes(&self, m: usize, h: &Buffer<T>, logits: &mut Buffer<T>) -> Result<bool, Error> {
        let Some(codes) = self.head_codes_read() else { return Ok(false) };
        let (be, c) = (&self.be, &self.cfg);
        let dims = (m, c.vocab, c.hidden);
        match (codes, m) {
            (HeadCodes::Q6(q), 1) => be.try_gemv_kq6((c.vocab, c.hidden), q, h, logits),
            (HeadCodes::Q4(q), 1) => be.try_gemv_kq4((c.vocab, c.hidden), q, h, logits),
            (HeadCodes::Q6(q), _) => mylodon_kernels::kq6::gemv_many_on(be, q, dims, h, logits),
            (HeadCodes::Q4(q), _) => mylodon_kernels::kq4::gemv_many_on(be, q, dims, h, logits),
        }
    }

    /// The first largest of `logits`: on the device where it can be, else on the host.
    fn first_largest(&self, logits: &Buffer<T>) -> Result<u32, Error> {
        let be = &self.be;
        if let Some(i) = be.try_argmax(logits)? {
            return Ok(i);
        }
        // Elsewhere the first largest on the host, as `last_logits` then a scan would give.
        let host = be.download(logits)?;
        Ok(host
            .iter()
            .enumerate()
            .skip(1)
            .fold((0u32, host[0].to_f32()), |b, (i, v)| {
                if v.to_f32() > b.1 { (u32::try_from(i).unwrap_or(0), v.to_f32()) } else { b }
            })
            .0)
    }

    /// A batch of `caches` to step together ([`Self::batch_logits`]), or `None` where this model
    /// cannot (off CUDA, Gemma's windows, heads wider than 128).
    ///
    /// # Errors
    /// Device errors.
    pub fn decode_batch(&self, caches: &[&KvCache<T>]) -> Result<Option<DecodeBatch>, Error> {
        let c = &self.cfg;
        if caches.is_empty() || c.gemma.is_some() || !self.be.decode_multi_ready(c.head_dim) {
            if caches.len() > 1 {
                slow::note(
                    "chats take turns, not one step together (head size {a}, {b} chats)",
                    c.head_dim,
                    caches.len(),
                );
            }
            return Ok(None);
        }
        let mut tables = Vec::with_capacity(self.layers.len());
        for i in 0..self.layers.len() {
            let pairs: Vec<_> = caches.iter().map(|k| (&k.k[i], &k.v[i])).collect();
            let Some(t) = self.be.decode_table(&pairs)? else { return Ok(None) };
            tables.push(t);
        }
        Ok(Some(DecodeBatch { tables, sessions: caches.len() }))
    }

    /// One decode step of the batch's sessions: `ids[b]` the next token of session `b` (its cache
    /// `caches[b]`, in the batch's order), appended at its next position; the logits of each
    /// (`[sessions, vocab]`, row `b` session `b`'s). Each row the bits of that session's step
    /// alone (the products row by row, the attention, rope and cache writes per session).
    ///
    /// # Errors
    /// [`Error::ShapeMismatch`] for counts that are not the batch's, [`Error::Geometry`] for a
    /// full cache, [`Error::Format`] for a cache holding an unread greedy id, device errors.
    pub fn batch_logits(
        &self,
        batch: &DecodeBatch,
        caches: &mut [&mut KvCache<T>],
        ids: &[i32],
    ) -> Result<Scores<T>, Error> {
        let h = self.batch_hidden(batch, caches, ids)?;
        self.batch_head(&h, batch.sessions)
    }

    /// [`Self::batch_logits`]' step, each session's greedy id in place of its logits: the first
    /// largest of its row, the id its step alone gives ([`Self::greedy_next_cached`]: the head's
    /// `int8` screen read once for every session, then each one's survivors recomputed,
    /// [`Backend::try_head_argmax_rows`]). `None`, having run nothing, without the screen or past
    /// 16 sessions.
    ///
    /// # Errors
    /// As [`Self::batch_logits`].
    pub fn batch_greedy(
        &self,
        batch: &DecodeBatch,
        caches: &mut [&mut KvCache<T>],
        ids: &[i32],
    ) -> Result<Option<Vec<u32>>, Error> {
        let b = batch.sessions;
        let Some(screen) = self.head_screen.get().and_then(Option::as_ref) else { return Ok(None) };
        if !ops::tensor_cores() || !(1..=16).contains(&b) || self.head_codes.is_some() {
            return Ok(None);
        }
        let h = self.batch_hidden(batch, caches, ids)?;
        let mut out = self.be.scratch::<i32>(b)?;
        if !self.be.try_head_argmax_rows(screen, self.head_weight(), &h, b, &mut out)? {
            // The step has run: its ids from the logits instead.
            let logits = self.batch_head(&h, b)?;
            return self.first_largest_rows(&logits, b).map(Some);
        }
        let mut got = vec![0i32; b];
        self.be.download_into(&out, &mut got)?;
        got.into_iter().map(|i| u32::try_from(i).map_err(|_| Error::Geometry)).collect::<Result<_, _>>().map(Some)
    }

    /// [`Self::batch_logits`]' trunk: the final-normed rows `[sessions, hidden]`, each cache holding
    /// its id.
    fn batch_hidden(
        &self,
        batch: &DecodeBatch,
        caches: &mut [&mut KvCache<T>],
        ids: &[i32],
    ) -> Result<Buffer<T>, Error> {
        let b = batch.sessions;
        if caches.len() != b || ids.len() != b {
            return Err(Error::ShapeMismatch);
        }
        self.check_ids(ids)?;
        let mut keys = Vec::with_capacity(b);
        for cache in caches.iter() {
            if cache.ids.len() >= cache.cap {
                return Err(Error::Geometry);
            }
            if cache.ids.contains(&PENDING_ID) {
                return Err(Error::Format);
            }
            keys.push(i32::try_from(cache.ids.len() + 1).map_err(|_| Error::Geometry)?);
        }
        let be = &self.be;
        let (bkeys, bids) = (be.upload_scratch(&keys)?, be.upload_scratch(ids)?);
        let at = self.attention(b, 1, None);
        let h = lora::batched(|| {
            let mut x = Input::Plain(self.embedded(ids, &bids)?);
            for (i, l) in self.layers.iter().enumerate() {
                let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.attn_norm);
                let kv = Kv::Batch { table: &batch.tables[i], keys: &bkeys };
                let (next, _) = self.layer_run(l, &Shape { at, rope: None }, b, x, Some(next_norm), true, Some(kv))?;
                x = next.ok_or(Error::Format)?;
            }
            match x {
                Input::Normed { h, .. } => Ok(h),
                Input::Plain(_) => Err(Error::Format),
            }
        })?;
        for (cache, &id) in caches.iter_mut().zip(ids) {
            cache.ids.push(id);
            cache.next = None;
        }
        Ok(h)
    }

    /// The logits `[b, vocab]` of the final-normed rows `h` (`[b, hidden]`), each row its one-row
    /// bits.
    fn batch_head(&self, h: &Buffer<T>, b: usize) -> Result<Scores<T>, Error> {
        if let Some(y) = self.head_rows_f32(h, b)? {
            return Ok(Scores::Full(y));
        }
        let be = &self.be;
        let (vocab, hidden) = (self.cfg.vocab, self.cfg.hidden);
        let mut logits = be.scratch::<T>(b * vocab)?;
        // A dense head: every row in one launch (each row's one-row bits), else each its own.
        let dense_rows = |logits: &mut Buffer<T>| -> Result<bool, Error> {
            Ok(ops::tensor_cores() && be.try_gemv_rows((b, vocab, hidden), self.head_w(), h, logits)?)
        };
        if !self.head_by_codes(b, h, &mut logits)? && !dense_rows(&mut logits)? {
            for r in 0..b {
                let unavailable = || Error::LoweringUnavailable;
                let hr = be.view(h, r * hidden, hidden)?.ok_or_else(unavailable)?;
                let mut lr = be.view_mut(&mut logits, r * vocab, vocab)?.ok_or_else(unavailable)?;
                if !(ops::tensor_cores() && be.try_gemv((vocab, hidden), self.head_w(), &hr, &mut lr)?) {
                    ops::gemm_nt(be, 1, vocab, hidden, &hr, self.head_w(), &mut lr)?;
                }
            }
        }
        Ok(Scores::Rounded(logits))
    }

    /// `logits` (a batched step's, [`Self::batch_logits`]) as `f32`, as
    /// [`Self::last_logits_cached_into`] gives a row.
    ///
    /// # Errors
    /// Device errors.
    pub fn download_rows(&self, logits: &Scores<T>) -> Result<Vec<f32>, Error> {
        let mut out = Vec::new();
        self.host_scores(logits, &mut out)?;
        Ok(out)
    }

    /// The vocabulary's size (a logits row's length).
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.cfg.vocab
    }

    /// The first largest of each of the `rows` rows of `logits` (`[rows, vocab]`): a batched step's
    /// greedy ids.
    ///
    /// # Errors
    /// Device errors.
    pub fn first_largest_rows(&self, logits: &Scores<T>, rows: usize) -> Result<Vec<u32>, Error> {
        let (be, vocab) = (&self.be, self.cfg.vocab);
        let full = |y: &Buffer<f32>, r: usize| -> Result<u32, Error> {
            let row = be.view(y, r * vocab, vocab)?.ok_or(Error::LoweringUnavailable)?;
            let mut kept = None;
            if be.try_argmax_f32_launch(&row, &mut kept)? {
                let mut id = [0i32; 1];
                be.download_into(kept.as_ref().ok_or(Error::Format)?, &mut id)?;
                return u32::try_from(id[0]).map_err(|_| Error::Geometry);
            }
            first_of_row(&be.download(&row)?)
        };
        (0..rows)
            .map(|r| match logits {
                Scores::Full(y) => full(y, r),
                Scores::Rounded(y) => {
                    self.first_largest(&*be.view(y, r * vocab, vocab)?.ok_or(Error::LoweringUnavailable)?)
                }
            })
            .collect()
    }

    /// A [`KvCache`] for generating up to `cap` positions (prompt and reply), or `None` where this
    /// model cannot step one (exact mode, no device decode attention, a sliding window, not `bf16`,
    /// not enough free device memory for it and 512 MiB more), and generation runs the whole prefix
    /// each token instead.
    ///
    /// # Errors
    /// Device errors.
    pub fn kv_cache(&self, cap: usize) -> Result<Option<KvCache<T>>, Error> {
        let c = &self.cfg;
        // Fast mode only: exact mode keeps the uncached forward, its every bit the same on every
        // lowering.
        if !ops::tensor_cores()
            || <T as Element>::NAME != "bf16"
            || c.window != 0
            || !self.be.attn_decode_ready(c.head_dim)
        {
            return Ok(None);
        }
        let cap = cap.min(self.max_len);
        let n = cap * c.kv_heads * c.head_dim;
        // Only where it fits with the forward's room to spare: past the free memory it would page
        // (or fail) where the uncached forward runs; generation falls back to that.
        let bytes = 2 * self.layers.len() * n * <T as Element>::BYTES;
        let need = bytes + KV_CACHE_MARGIN;
        // The scratch pool's idle buffers are room too (a last turn's cache, a long prefill's
        // activations): read alone, the device looked full on every turn after a long one, and
        // the 8B decoded a 898-token prompt's continuation uncached at 1.4 tok/s, not 36. Short
        // of room, the idle buffers go back -- to the device, not only to the driver's
        // stream-ordered pool, which keeps what is freed out of the free count -- before deciding
        // (the next forward allocates its scratch again; this path is taken only when short).
        if self.be.free_bytes().is_some_and(|free| free < need) {
            self.be.release_scratch();
            if self.be.free_bytes().is_some_and(|free| free < need) {
                return Ok(None);
            }
        }
        // Every row is written (a prefill, a step) before attention reads it: no zero fill.
        let (mut k, mut v) = (Vec::with_capacity(self.layers.len()), Vec::with_capacity(self.layers.len()));
        for _ in &self.layers {
            k.push(self.be.scratch::<T>(n)?);
            v.push(self.be.scratch::<T>(n)?);
        }
        self.make_head_screen()?;
        Ok(Some(KvCache { k, v, ids: Vec::new(), cap, next: None, canon: 0 }))
    }

    /// [`Self::greedy_next`] through `cache`: only the ids past the ones it holds run.
    ///
    /// # Errors
    /// As [`Self::forward`]; [`Error::Geometry`] past the cache's positions.
    pub fn greedy_next_cached(&self, cache: &mut KvCache<T>, ids: &[i32]) -> Result<u32, Error> {
        mylodon_kernels::profile::count("greedy_next", 1);
        let (h, m) = self.cached_hidden(cache, ids)?;
        // The id stays on the device for the next step (one word down, none back up).
        let mut kept = cache.next.take().map(|(_, b)| b);
        if self.screened_launch(&h, m, &mut kept)? {
            let mut id = [0i32; 1];
            self.be.download_into(kept.as_ref().ok_or(Error::Format)?, &mut id)?;
            cache.next = kept.map(|b| (id[0], b));
            return u32::try_from(id[0]).map_err(|_| Error::Geometry);
        }
        let scores = self.last_row_scores(&h, m)?;
        if let Some(i) = self.first_of(&scores, &mut kept)? {
            cache.next = kept.map(|b| (i32::try_from(i).unwrap_or(-1), b));
            return Ok(i);
        }
        self.host_first(&scores)
    }

    /// [`Self::greedy_next_cached`] without waiting for the id: the argmax stays on the device
    /// (the next step embeds it from there, [`Self::greedy_launch_next`]) and its word is
    /// [`Backend::park`]ed on its way to the host, so the host can queue the next step before
    /// this one's id is back. `None`, having run nothing, where the device argmax does not run or
    /// the embedding is gathered on the host (it needs the id's value).
    ///
    /// # Errors
    /// As [`Self::greedy_next_cached`].
    pub fn greedy_launch_cached(&self, cache: &mut KvCache<T>, ids: &[i32]) -> Result<Option<PendingId>, Error> {
        // Neither a screened head nor a device argmax (Vulkan): refused before the prefill, which
        // the caller's plain loop would otherwise run a second time.
        let screened = self.head_screen.get().is_some_and(Option::is_some);
        if self.embed_host.is_some() || !ops::tensor_cores() || !(screened || self.be.argmax_launch_ready()) {
            slow::note(
                "one chat waits out each step (width {a}, word table in the host's memory: {b})",
                self.cfg.hidden,
                usize::from(self.embed_host.is_some()),
            );
            return Ok(None);
        }
        mylodon_kernels::profile::count("greedy_next", 1);
        let (h, m) = self.cached_hidden(cache, ids)?;
        self.launch_greedy(cache, &h, m)
    }

    /// The step after a launched one whose id is not read yet: that id embedded from the device,
    /// at the next position, which the cache holds for it until [`Self::settle_pending`] writes
    /// its value. The kernels and their order are a [`Self::greedy_next_cached`] step's.
    /// `None`, having run nothing, without a launched step to follow.
    ///
    /// # Errors
    /// As [`Self::greedy_next_cached`]; [`Error::Geometry`] past the cache's positions.
    pub fn greedy_launch_next(&self, cache: &mut KvCache<T>) -> Result<Option<PendingId>, Error> {
        let past = cache.ids.len();
        if past >= cache.cap {
            return Err(Error::Geometry);
        }
        let Some((_, bids)) = cache.next.take() else { return Ok(None) };
        mylodon_kernels::profile::count("greedy_next", 1);
        mylodon_kernels::profile::count("kv steps", 1);
        mylodon_kernels::profile::count("kv step tokens", 1);
        let at = self.attention(1, 1, None);
        // The step's launches, through its argmax into `bids`, as one graph (`Backend::graph_step`:
        // nothing in it reads the host). The id's value is not read: `embedded` gathers from
        // `bids` (no host embedding here).
        let mut kept = Some(bids);
        let launched = self.be.graph_step(|| {
            let bids = kept.as_ref().ok_or(Error::Format)?;
            let h =
                lora::decoding(|| self.cached_trunk(cache, &[PENDING_ID], bids, &at, |k, v| Kv::Step { k, v, past }))?;
            if self.screened_launch(&h, 1, &mut kept)? {
                return Ok(true);
            }
            self.launch_first(&self.last_row_scores(&h, 1)?, &mut kept)
        })?;
        cache.ids.push(PENDING_ID);
        let kept = kept.ok_or(Error::Format)?;
        if !launched {
            return Ok(None);
        }
        let parked = self.be.park(&kept)?;
        cache.next = Some((PENDING_ID, kept));
        Ok(Some(PendingId(parked)))
    }

    /// [`Self::greedy_launch_next`] fed `id`, a token the host holds that the cache does not
    /// (a batched step's last pick, its device word gone): the id uploaded, then that step,
    /// whose position comes back settled to `id`. `None`, having run nothing, where
    /// [`Self::greedy_launch_cached`] would refuse.
    ///
    /// # Errors
    /// As [`Self::greedy_launch_next`].
    pub fn greedy_launch_after(&self, cache: &mut KvCache<T>, id: u32) -> Result<Option<PendingId>, Error> {
        let screened = self.head_screen.get().is_some_and(Option::is_some);
        if self.embed_host.is_some() || !ops::tensor_cores() || !(screened || self.be.argmax_launch_ready()) {
            slow::note(
                "one chat waits out each step (width {a}, word table in the host's memory: {b})",
                self.cfg.hidden,
                usize::from(self.embed_host.is_some()),
            );
            return Ok(None);
        }
        let id = i32::try_from(id).map_err(|_| Error::Geometry)?;
        let word = self.be.upload_scratch(&[id])?;
        cache.next = Some((id, word));
        let Some(pending) = self.greedy_launch_next(cache)? else {
            // Its position released: the cache as it was, the id still the caller's.
            self.unhold_last(cache);
            return Ok(None);
        };
        self.settle_pending(cache, u32::try_from(id).map_err(|_| Error::Geometry)?)?;
        Ok(Some(pending))
    }

    /// One decode step of `cache` alone, fed `id` at its next position: [`Self::greedy_launch_next`]'s
    /// launches, so its bits, for a caller that holds each id (several conversations in turn, where
    /// [`Self::decode_batch`] is `None`). The final-normed row.
    fn step_hidden(&self, cache: &mut KvCache<T>, id: i32) -> Result<Buffer<T>, Error> {
        self.check_ids(&[id])?;
        let past = cache.ids.len();
        if past >= cache.cap {
            return Err(Error::Geometry);
        }
        cache.next = None;
        mylodon_kernels::profile::count("kv steps", 1);
        mylodon_kernels::profile::count("kv step tokens", 1);
        let bids = self.be.upload_scratch(&[id])?;
        let cu = self.offsets(1)?;
        let at = self.attention(1, 1, cu.as_ref());
        let h = lora::decoding(|| self.cached_trunk(cache, &[id], &bids, &at, |k, v| Kv::Step { k, v, past }))?;
        cache.ids.push(id);
        Ok(h)
    }

    /// The greedy id after `id`, `cache` stepped alone by one token.
    ///
    /// # Errors
    /// [`Error::Geometry`] for a full cache, device errors.
    pub fn step_greedy(&self, cache: &mut KvCache<T>, id: i32) -> Result<u32, Error> {
        mylodon_kernels::profile::count("greedy_next", 1);
        let h = self.step_hidden(cache, id)?;
        let mut kept = None;
        if self.screened_launch(&h, 1, &mut kept)? || self.launch_first(&self.last_row_scores(&h, 1)?, &mut kept)? {
            let mut id = [0i32; 1];
            self.be.download_into(kept.as_ref().ok_or(Error::Format)?, &mut id)?;
            return u32::try_from(id[0]).map_err(|_| Error::Geometry);
        }
        let first = self.first_largest_rows(&self.last_row_scores(&h, 1)?, 1)?;
        first.first().copied().ok_or(Error::Format)
    }

    /// Whether `ids` is `cache`'s ids and one more, inside a reply, with [`prefix_chunk`] on: one
    /// step then, not the rule a new prompt follows ([`KvCache::keeps`]), which runs the last
    /// partial chunk again and so made each token of a reply cost up to a chunk.
    fn steps_on(cache: &KvCache<T>, ids: &[i32]) -> Option<i32> {
        let (&last, held) = ids.split_last()?;
        (prefix_chunk().is_some() && held == cache.ids).then_some(last)
    }

    /// [`Self::greedy_next_cached`] for a reply's tokens after its first: one step a token.
    ///
    /// # Errors
    /// As [`Self::greedy_next_cached`].
    pub fn greedy_next_in_reply(&self, cache: &mut KvCache<T>, ids: &[i32]) -> Result<u32, Error> {
        match Self::steps_on(cache, ids) {
            Some(id) => self.step_greedy(cache, id),
            None => self.greedy_next_cached(cache, ids),
        }
    }

    /// [`Self::last_logits_cached_into`] for a reply's tokens after its first: one step a token.
    ///
    /// # Errors
    /// As [`Self::last_logits_cached_into`].
    pub fn last_logits_in_reply(&self, cache: &mut KvCache<T>, ids: &[i32], out: &mut Vec<f32>) -> Result<(), Error> {
        match Self::steps_on(cache, ids) {
            Some(id) => self.step_logits_into(cache, id, out),
            None => self.last_logits_cached_into(cache, ids, out),
        }
    }

    /// The scores after `id` (`[vocab]`, into `out`), `cache` stepped alone by one token.
    ///
    /// # Errors
    /// As [`Self::step_greedy`].
    pub fn step_logits_into(&self, cache: &mut KvCache<T>, id: i32, out: &mut Vec<f32>) -> Result<(), Error> {
        mylodon_kernels::profile::count("last_logits", 1);
        let h = self.step_hidden(cache, id)?;
        self.host_scores(&self.last_row_scores(&h, 1)?, out)
    }

    /// A launched step's argmax into the cache's device word, parked for the host.
    fn launch_greedy(&self, cache: &mut KvCache<T>, h: &Buffer<T>, m: usize) -> Result<Option<PendingId>, Error> {
        let mut kept = cache.next.take().map(|(_, b)| b);
        if !self.screened_launch(h, m, &mut kept)? && !self.launch_first(&self.last_row_scores(h, m)?, &mut kept)? {
            return Ok(None);
        }
        let kept = kept.ok_or(Error::Format)?;
        let parked = self.be.park(&kept)?;
        // Its value unknown here: a later step that names an id uploads it rather than match.
        cache.next = Some((PENDING_ID, kept));
        Ok(Some(PendingId(parked)))
    }

    /// Write `id` into the first position the cache holds for an unread id.
    ///
    /// # Errors
    /// [`Error::Format`] if the cache holds no such position; [`Error::Geometry`] for an id past
    /// `i32`.
    pub fn settle_pending(&self, cache: &mut KvCache<T>, id: u32) -> Result<(), Error> {
        let slot = cache.ids.iter_mut().find(|t| **t == PENDING_ID).ok_or(Error::Format)?;
        *slot = i32::try_from(id).map_err(|_| Error::Geometry)?;
        Ok(())
    }

    /// Forget the last position the cache holds (a step launched past a stop id: its keys and
    /// values are overwritten by the next one written there).
    pub fn unhold_last(&self, cache: &mut KvCache<T>) {
        cache.ids.pop();
        cache.next = None;
    }

    /// `Self::last_logits_cached` into `out` (its contents replaced, its allocation kept: a
    /// generation's loop reuses one, where each token made a vector of the vocabulary).
    ///
    /// # Errors
    /// As [`Self::greedy_next_cached`].
    pub fn last_logits_cached_into(
        &self,
        cache: &mut KvCache<T>,
        ids: &[i32],
        out: &mut Vec<f32>,
    ) -> Result<(), Error> {
        mylodon_kernels::profile::count("last_logits", 1);
        let (h, m) = self.cached_hidden(cache, ids)?;
        self.host_scores(&self.last_row_scores(&h, m)?, out)
    }

    /// The final-normed rows of `ids`' new positions, and how many (the last is the next token's):
    /// a prefill when `cache` holds no prefix of them, else one cached step for each new id.
    fn cached_hidden(&self, cache: &mut KvCache<T>, ids: &[i32]) -> Result<(Buffer<T>, usize), Error> {
        self.check_ids(ids)?;
        if ids.len() > cache.cap {
            return Err(Error::Geometry);
        }
        // The shared prefix kept, the cache cut back to it (what follows is written over).
        let held = cache.keeps(ids);
        if held < cache.ids.len() {
            cache.ids.truncate(held);
            cache.next = None;
        }
        cache.canon = cache.canon.min(held);
        if let Some(c) = prefix_chunk().filter(|_| true) {
            if held == 0 {
                cache.ids.clear();
            }
            let hm = self.chunked_layers(cache, ids, held, c)?;
            cache.ids.extend_from_slice(&ids[held..]);
            // The whole chunks just run at their places (the last, if partial, is run again whole).
            cache.canon = ids.len() / c * c;
            return Ok(hm);
        }
        // A long run of new ids goes in chunks: the first through the prefill, the rest each one
        // extension of the cache. A pass's activations grow with its tokens (~80-370 KB a token
        // on Qwen3 0.6B-8B), so one pass over a 3,000-token prompt filled the 8B's card; in
        // chunks the working memory is one chunk's, whatever the prompt.
        let chunk = self.prefill_chunk();
        let (mut at, mut h, mut m) = if held == 0 {
            cache.ids.clear();
            let end = ids.len().min(chunk);
            let h = self.prefill(cache, &ids[..end])?;
            cache.ids.extend_from_slice(&ids[..end]);
            (end, h, end)
        } else {
            // Every new id from position `held` (one, when generating).
            let end = ids.len().min(held + chunk);
            let h = self.kv_extend(cache, &ids[held..end], held)?;
            cache.ids.extend_from_slice(&ids[held..end]);
            (end, h, end - held)
        };
        while at < ids.len() {
            let end = ids.len().min(at + chunk);
            h = self.kv_extend(cache, &ids[at..end], at)?;
            cache.ids.extend_from_slice(&ids[at..end]);
            (at, m) = (end, end - at);
        }
        // The whole chunks just run at their places (the last, if partial, is run again whole).
        if prefix_chunk().is_some() {
            cache.canon = ids.len() / chunk * chunk;
        }
        Ok((h, m))
    }

    /// [`Self::cached_hidden`]'s new ids from position `from` in [`prefix_chunk`]'s passes of `c`,
    /// layer by layer: each layer runs every pass in turn inside [`lora::holding_weights`], so a
    /// weight is expanded once a prompt where it was once a pass. Each pass does what it did run
    /// alone (the prefill's work for the one at 0, an extension's for the rest) over the keys and
    /// values its layer already holds from the passes before it. The last pass's final-normed
    /// rows, and how many.
    fn chunked_layers(
        &self,
        cache: &mut KvCache<T>,
        ids: &[i32],
        from: usize,
        c: usize,
    ) -> Result<(Buffer<T>, usize), Error> {
        use mylodon_kernels::profile::count;
        let be = &self.be;
        let mut spans = Vec::with_capacity((ids.len() - from).div_ceil(c));
        let mut s = from;
        while s < ids.len() {
            let e = ids.len().min(s + c);
            spans.push((s, e));
            s = e;
        }
        // The last greedy step's id is on the device already.
        let mut next = cache.next.take();
        let (mut bids, mut cus) = (Vec::with_capacity(spans.len()), Vec::with_capacity(spans.len()));
        for &(s, e) in &spans {
            let part = &ids[s..e];
            if s == 0 {
                count("kv prefill tokens", part.len() as u64);
                bids.push(be.upload_scratch(part)?);
                cus.push(self.offsets(e)?);
            } else {
                count("kv steps", 1);
                count("kv step tokens", part.len() as u64);
                bids.push(match next.take() {
                    Some((id, b)) if part == [id] => b,
                    _ => be.upload_scratch(part)?,
                });
                cus.push(None);
            }
        }
        let ats: Vec<Attention<'_>> =
            spans.iter().zip(&cus).map(|(&(s, e), cu)| self.attention(e - s, 1, cu.as_ref())).collect();
        let mut xs = Vec::with_capacity(spans.len());
        for (&(s, e), b) in spans.iter().zip(&bids) {
            xs.push(Some(Input::Plain(self.embedded(&ids[s..e], b)?)));
        }
        // A prompt shorter than a pass: no other pass would use the expanded weights, and reading
        // the codes in the product is quicker. Its place and length decide it, so a prompt's bits
        // repeat: a pass this short is never kept for a later turn.
        let alone = matches!(spans[..], [(0, e)] if e < c);
        for (i, (l, (ck, cv))) in self.layers.iter().zip(cache.k.iter_mut().zip(cache.v.iter_mut())).enumerate() {
            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.attn_norm);
            let mut passes = || -> Result<(), Error> {
                for (j, &(s, e)) in spans.iter().enumerate() {
                    let x = xs[j].take().ok_or(Error::Format)?;
                    let sh = Shape { at: ats[j], rope: None };
                    let (out, _) = if s == 0 {
                        self.layer_run(l, &sh, e, x, Some(next_norm), true, Some(Kv::Fill(&mut *ck, &mut *cv)))?
                    } else {
                        // As `kv_extend`: few new tokens take the many-token decode GEMVs.
                        lora::decoding(|| {
                            let kv = Kv::Step { k: &mut *ck, v: &mut *cv, past: s };
                            self.layer_run(l, &sh, e - s, x, Some(next_norm), true, Some(kv))
                        })?
                    };
                    xs[j] = Some(out.ok_or(Error::Format)?);
                }
                Ok(())
            };
            if alone { passes() } else { lora::holding_weights(passes) }?;
        }
        // An `f16` sum overflowed: the same passes again over the same positions, on `bf16`.
        if !alone && lora::half_failed(be)? {
            return self.chunked_layers(cache, ids, from, c);
        }
        let (s, e) = *spans.last().ok_or(Error::Geometry)?;
        match xs.pop().flatten() {
            Some(Input::Normed { h, .. }) => Ok((h, e - s)),
            _ => Err(Error::Format),
        }
    }

    /// # Errors
    /// Device errors.
    fn make_head_screen(&self) -> Result<(), Error> {
        if self.head_screen.get().is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let off = false;
        let room = self.be.free_bytes().is_none_or(|free| free >= c.vocab * c.hidden + KV_CACHE_MARGIN);
        // A head held as codes is read from them (`head_by_codes`): a screen of the dense head
        // would take the greedy steps around it.
        let screen = if off || !room || !ops::tensor_cores() || self.head_codes.is_some() {
            None
        } else {
            self.be.try_head_screen((c.vocab, c.hidden), self.head_weight())?
        };
        let _ = self.head_screen.set(screen);
        Ok(())
    }

    /// The next greedy id from the last of the `m` final-normed rows `h`, into `kept` on the device,
    /// through [`Self::head_screen`]: [`Self::last_row_scores`] then the device argmax to the bit,
    /// the logits never formed. `Ok(false)`, having run nothing, without a screen.
    ///
    /// # Errors
    /// Device errors.
    fn screened_launch(&self, h: &Buffer<T>, m: usize, kept: &mut Option<Buffer<i32>>) -> Result<bool, Error> {
        let Some(screen) = self.head_screen.get().and_then(Option::as_ref) else {
            slow::note(
                "a greedy pick from the full scores (vocabulary {a}, width {b})",
                self.cfg.vocab,
                self.cfg.hidden,
            );
            return Ok(false);
        };
        let hidden = self.cfg.hidden;
        let mut own = None;
        // One row (a decode step's): it is all of `h`, used as it is (it was copied off-CUDA).
        let row = if m == 1 && h.len() == hidden {
            Part::Whole(h)
        } else if let Some(v) = self.be.view(h, (m - 1) * hidden, hidden)? {
            Part::View(v)
        } else {
            let b = own.insert(self.be.scratch::<T>(hidden)?);
            self.be.copy(h, (m - 1) * hidden, b, 0, hidden)?;
            Part::Whole(&*b)
        };
        self.be.try_head_argmax_launch(screen, self.head_weight(), &row, kept)
    }

    /// The scores of the last of the `m` final-normed rows `h`.
    fn last_row_scores(&self, h: &Buffer<T>, m: usize) -> Result<Scores<T>, Error> {
        // The last row read in place (copied out before), where the device has views.
        let hidden = self.cfg.hidden;
        let mut own = None;
        // One row (a decode step's): it is all of `h`, used as it is (it was copied off-CUDA).
        let row = if m == 1 && h.len() == hidden {
            Part::Whole(h)
        } else if let Some(v) = self.be.view(h, (m - 1) * hidden, hidden)? {
            Part::View(v)
        } else {
            let b = own.insert(self.be.scratch::<T>(hidden)?);
            self.be.copy(h, (m - 1) * hidden, b, 0, hidden)?;
            Part::Whole(&*b)
        };
        self.head_scores(&row)
    }

    /// The forward over `ids` from position 0, every layer's keys and values written into
    /// `cache`: every row's final norm.
    fn prefill(&self, cache: &mut KvCache<T>, ids: &[i32]) -> Result<Buffer<T>, Error> {
        mylodon_kernels::profile::count("kv prefill tokens", ids.len() as u64);
        let be = &self.be;
        let m = ids.len();
        let bids = be.upload_scratch(ids)?;
        let cu = self.offsets(m)?;
        let at = self.attention(m, 1, cu.as_ref());
        self.cached_trunk(cache, ids, &bids, &at, |k, v| Kv::Fill(k, v))
    }

    /// New `ids` at positions `past..` through the cache in one pass: their final-normed rows.
    fn kv_extend(&self, cache: &mut KvCache<T>, ids: &[i32], past: usize) -> Result<Buffer<T>, Error> {
        mylodon_kernels::profile::count("kv steps", 1);
        mylodon_kernels::profile::count("kv step tokens", ids.len() as u64);
        let (be, m) = (&self.be, ids.len());
        // The last greedy step's id is on the device already.
        let bids = match cache.next.take() {
            Some((id, b)) if ids == [id] => b,
            _ => be.upload_scratch(ids)?,
        };
        let at = self.attention(m, 1, None);
        // Few new tokens take the many-token decode GEMVs (a turn's chunk), not a whole dequant.
        lora::decoding(|| self.cached_trunk(cache, ids, &bids, &at, |k, v| Kv::Step { k, v, past }))
    }

    /// `y[r] += bias` for each of the `m` rows of `y` (`[m, bias.len()]`): the bias gathered once a
    /// row (the embedding gather, every id 0) and added.
    fn add_bias(&self, m: usize, bias: &Buffer<T>, y: &mut Buffer<T>) -> Result<(), Error> {
        let (be, n) = (&self.be, bias.len());
        let zeros = be.upload_scratch(&vec![0i32; m])?;
        let mut rows = be.scratch::<T>(m * n)?;
        ops::embed(be, n, &zeros, bias, &mut rows)?;
        let mut sum = be.scratch::<T>(m * n)?;
        ops::add(be, 1.0, &rows, y, &mut sum)?;
        be.copy(&sum, 0, y, 0, m * n)
    }

    /// A GLM mixture-of-experts layer over the `m` normed rows `h`, its shared expert's output
    /// `shared` given: `shared + routed`, the routed experts summed as `Glm4MoeExperts` sums them
    /// (expert by expert, each weighted output rounded to the model's type, then added to the
    /// token's row, rounded). The routing is on the host (one download); the experts write their
    /// rows of one stacked buffer, and one launch combines them (`Backend::try_moe_combine`; the
    /// same sums on the host elsewhere). With products held (a training forward), what the
    /// backward reads comes back too.
    fn moe_forward(
        &self,
        moe: &Moe<T>,
        m: usize,
        h: &Buffer<T>,
        shared: &Buffer<T>,
    ) -> Result<(Buffer<T>, Option<MoeSaved<T>>), Error> {
        let keep = lora::holding_products();
        let routing = self.moe_route(moe, m, h)?;
        let saved = self.moe_experts(moe, routing, h, keep)?;
        let out = self.moe_combine(m, &saved.routing, &saved.ye, shared)?;
        Ok((out, keep.then_some(saved)))
    }

    /// A GLM layer's routing of the `m` rows `h` ([`route_scored`], on the host).
    fn moe_route(&self, moe: &Moe<T>, m: usize, h: &Buffer<T>) -> Result<Routing, Error> {
        let hidden = self.cfg.hidden;
        let mc = self.cfg.moe.as_ref().ok_or(Error::Format)?;
        let k = mc.top_k;
        // The logits formed on the device where it can (the host's sums, bit for bit): `experts`
        // words a token come back instead of the `hidden`-wide rows.
        let mut logits = self.be.scratch::<f32>(m * mc.experts)?;
        let (routes, scores) = if self.be.try_router_logits((m, mc.experts, hidden), h, &moe.router_dev, &mut logits)? {
            route_logits(&self.be.download(&logits)?, &moe.bias, mc)
        } else {
            let host: Vec<f32> = self.be.download(h)?.iter().map(|v| v.to_f32()).collect();
            route_scored(&moe.router, &moe.bias, mc, &host, hidden)
        };
        // The (token, expert) pairs stacked expert by expert; each token's `k` slots among them in
        // expert order, with their weights.
        let (mut ids, mut starts) = (Vec::with_capacity(m * k), Vec::with_capacity(routes.len()));
        let (mut slots, mut w, mut filled) = (vec![0i32; m * k], vec![0f32; m * k], vec![0usize; m]);
        for tokens in &routes {
            starts.push(ids.len());
            for &(t, wt) in tokens {
                let j = t * k + filled[t];
                (slots[j], w[j]) = (i32::try_from(ids.len()).map_err(|_| Error::Geometry)?, wt);
                filled[t] += 1;
                ids.push(i32::try_from(t).map_err(|_| Error::Geometry)?);
            }
        }
        if filled.iter().any(|&f| f != k) {
            return Err(Error::Format);
        }
        Ok(Routing { routes, starts, ids, slots, w, scores })
    }

    /// The routed experts' outputs `ye` (`[pairs, hidden]`) for `routing` of the rows `h`, in the
    /// saved state with the routing; with `keep`, everything else their backward reads too.
    fn moe_experts(&self, moe: &Moe<T>, routing: Routing, h: &Buffer<T>, keep: bool) -> Result<MoeSaved<T>, Error> {
        let (be, hidden) = (&self.be, self.cfg.hidden);
        let pairs = routing.ids.len();
        let mut ye = be.scratch::<T>(pairs * hidden)?;
        // A decode step's pairs in two launches (every expert's gate, up and `SwiGLU`, then every
        // down), each reading its token's row in place; else expert by expert. Only where no
        // expert has two tokens: an expert's rows are then each a one-token product either way (the
        // same bits; with more, its products would be a GEMM's, rounded otherwise).
        let single = routing.routes.iter().all(|tokens| tokens.len() <= 1);
        if !keep && single {
            let batched: Vec<(usize, usize)> = routing
                .routes
                .iter()
                .enumerate()
                .flat_map(|(e, tokens)| tokens.iter().map(move |&(t, _)| (t, e)))
                .collect();
            if lora::moe_experts_batched(be, &moe.experts, &batched, h, &mut ye)? {
                let xe = be.scratch::<T>(0)?;
                return Ok(MoeSaved { routing, xe, ye, experts: Vec::new(), stacked: None });
            }
        }
        let ids = be.upload_scratch(&routing.ids)?;
        let mut xe = be.scratch::<T>(pairs * hidden)?;
        ops::embed(be, hidden, &ids, h, &mut xe)?;
        // Every expert's projections on views of the stacked rows and one activation launch for
        // them all, where the device has views; else expert by expert.
        let segs: Vec<(&Mlp<T>, usize, usize)> = moe
            .experts
            .iter()
            .zip(&routing.routes)
            .zip(&routing.starts)
            .filter(|((_, tokens), _)| !tokens.is_empty())
            .map(|((expert, tokens), &start)| (expert, start, tokens.len()))
            .collect();
        let stacked = lora::moe_mlp_forward_stacked(be, &segs, pairs, &xe, &mut ye)?;
        let mut experts = Vec::with_capacity(moe.experts.len());
        for ((expert, tokens), &start) in moe.experts.iter().zip(&routing.routes).zip(&routing.starts) {
            if stacked.is_some() {
                break;
            }
            let (n, at) = (tokens.len(), start * hidden);
            if n == 0 {
                experts.push(None);
                continue;
            }
            let saved = if be.has_views() {
                let x = be.part(&xe, at, n * hidden)?;
                let mut y = be.view_mut(&mut ye, at, n * hidden)?.ok_or(Error::LoweringUnavailable)?;
                lora::lora_mlp_forward(be, expert, n, &x, &mut y)?
            } else {
                let mut x = be.scratch::<T>(n * hidden)?;
                be.copy(&xe, at, &mut x, 0, n * hidden)?;
                let mut y = be.scratch::<T>(n * hidden)?;
                let saved = lora::lora_mlp_forward(be, expert, n, &x, &mut y)?;
                be.copy(&y, 0, &mut ye, at, n * hidden)?;
                saved
            };
            experts.push(keep.then_some(saved));
        }
        if !keep {
            let xe = be.scratch::<T>(0)?;
            return Ok(MoeSaved { routing, xe, ye, experts: Vec::new(), stacked: None });
        }
        // The outputs kept as they are: the combine reads them, then the router's gradient (a copy
        // of them was kept, 5.8 GB over 5 steps of the 2.8B: every device copy of the run).
        Ok(MoeSaved { routing, xe, ye, experts, stacked })
    }

    /// `shared + routed` for the `m` tokens of `routing`: each token's experts' rows of `ye`
    /// weighted and summed in its slot order, each step rounded (`Glm4MoeExperts`), on the device
    /// where it can be (`Backend::try_moe_combine`), else the same sums on the host.
    fn moe_combine(&self, m: usize, r: &Routing, ye: &Buffer<T>, shared: &Buffer<T>) -> Result<Buffer<T>, Error> {
        let (be, hidden) = (&self.be, self.cfg.hidden);
        let k = r.slots.len() / m.max(1);
        let mut out = be.scratch::<T>(m * hidden)?;
        if be.try_moe_combine((m, k, hidden), ye, shared, &r.slots, &r.w, &mut out)? {
            return Ok(out);
        }
        let (ye, shared) = (be.download(ye)?, be.download(shared)?);
        let mut o = Vec::with_capacity(m * hidden);
        for (t, (slots, w)) in r.slots.chunks(k).zip(r.w.chunks(k)).enumerate() {
            for c in 0..hidden {
                let mut acc = T::from_f32(0.0);
                for (&slot, &wt) in slots.iter().zip(w) {
                    #[expect(clippy::cast_sign_loss, reason = "a slot is an index into the pairs")]
                    let add = T::from_f32(ye[slot as usize * hidden + c].to_f32() * wt);
                    acc = T::from_f32(acc.to_f32() + add.to_f32());
                }
                o.push(T::from_f32(shared[t * hidden + c].to_f32() + acc.to_f32()));
            }
        }
        be.upload_scratch(&o)
    }

    /// The rope tables' rows `pos..pos + rows` (`cos`, `sin`), for a step that cannot read them in
    /// place.
    /// From `tables`: the model's own, or Gemma 3's local layers'.
    fn rope_rows_in(
        &self,
        (tcos, tsin): (&Buffer<f32>, &Buffer<f32>),
        pos: usize,
        rows: usize,
    ) -> Result<(Buffer<f32>, Buffer<f32>), Error> {
        let (be, n) = (&self.be, rows * self.cfg.head_dim);
        let (mut cos, mut sin) = (be.scratch::<f32>(n)?, be.scratch::<f32>(n)?);
        be.copy(tcos, pos * self.cfg.head_dim, &mut cos, 0, n)?;
        be.copy(tsin, pos * self.cfg.head_dim, &mut sin, 0, n)?;
        Ok((cos, sin))
    }

    /// Every layer over `ids` with the layer's cache handed to `kv`: the final-normed rows.
    fn cached_trunk<'c>(
        &self,
        cache: &'c mut KvCache<T>,
        ids: &[i32],
        bids: &Buffer<i32>,
        at: &Attention<'_>,
        kv: impl Fn(&'c mut Buffer<T>, &'c mut Buffer<T>) -> Kv<'c, T>,
    ) -> Result<Buffer<T>, Error> {
        let m = ids.len();
        let mut x = Input::Plain(self.embedded(ids, bids)?);
        for (i, (l, (ck, cv))) in self.layers.iter().zip(cache.k.iter_mut().zip(cache.v.iter_mut())).enumerate() {
            let next_norm = self.layers.get(i + 1).map_or(&self.norm, |n| &n.attn_norm);
            let (next, _) =
                self.layer_run(l, &Shape { at: *at, rope: None }, m, x, Some(next_norm), true, Some(kv(ck, cv)))?;
            x = next.ok_or(Error::Format)?;
        }
        match x {
            Input::Normed { h, .. } => Ok(h),
            Input::Plain(_) => Err(Error::Format),
        }
    }

    /// Logits `[vocab]` for the last position of `ids` (the tied `lm_head` on the final norm).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn last_logits(&self, ids: &[i32]) -> Result<Vec<f32>, Error> {
        mylodon_kernels::profile::count("last_logits", 1);
        mylodon_kernels::profile::count("last_logits tokens", ids.len() as u64);
        let be = &self.be;
        let m = ids.len();
        // The norm is per row, so the last row of the trunk's final norm is that row's norm.
        let (_, (_, hall, _)) = self.trunk(ids)?;
        let c = &self.cfg;
        // Both written whole (a copy, then `c = r(a · bᵀ)`): pooled scratch, no zero fill.
        let mut h = be.scratch::<T>(c.hidden)?;
        be.copy(&hall, (m - 1) * c.hidden, &mut h, 0, c.hidden)?;
        if let Some(y) = self.head_row_f32(&h)? {
            return be.download(&y);
        }
        let mut logits = be.scratch::<T>(c.vocab)?;
        if !self.head_by_codes(1, &h, &mut logits)? {
            ops::gemm_nt(be, 1, c.vocab, c.hidden, &h, self.head_w(), &mut logits)?;
        }
        Ok(be.download(&logits)?.iter().map(|v| v.to_f32()).collect())
    }

    /// Logits `[m, vocab]` for every position of `ids`, in `f32`.
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn logits(&self, ids: &[i32]) -> Result<Vec<f32>, Error> {
        let be = &self.be;
        let m = ids.len();
        let (_, (_, h, _)) = self.trunk(ids)?;
        let c = &self.cfg;
        let mut logits = be.scratch::<T>(m * c.vocab)?;
        if !self.head_by_codes(m, &h, &mut logits)? {
            ops::gemm_nt(be, m, c.vocab, c.hidden, &h, self.head_w(), &mut logits)?;
        }
        Ok(be.download(&logits)?.iter().map(|v| v.to_f32()).collect())
    }

    /// Greedy decoding of `n` tokens (full recompute per token; no KV cache yet).
    ///
    /// # Errors
    /// As [`Self::forward`].
    pub fn generate(&self, ids: &[i32], n: usize) -> Result<Vec<i32>, Error> {
        let mut seq = ids.to_vec();
        for _ in 0..n {
            let logits = self.last_logits(&seq)?;
            let (best, _) = logits
                .iter()
                .enumerate()
                .fold((0, f32::NEG_INFINITY), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
            seq.push(i32::try_from(best).map_err(|_| Error::Geometry)?);
        }
        Ok(seq[ids.len()..].to_vec())
    }
}
