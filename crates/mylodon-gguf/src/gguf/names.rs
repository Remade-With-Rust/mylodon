//! Hugging Face suffix → `GGUF` suffix. The layer index is copied, not matched per tensor.

/// One rename. `hf` is the suffix after `layers.{i}.` or the whole name.
pub struct Pair {
    /// Hugging Face suffix.
    pub hf: &'static str,
    /// `GGUF` suffix.
    pub gguf: &'static str,
}

/// `Llama` name pairs. Order does not matter; the longest matching suffix wins.
pub const LLAMA: &[Pair] = &[
    Pair { hf: "embed_tokens.weight", gguf: "token_embd.weight" },
    Pair { hf: "norm.weight", gguf: "output_norm.weight" },
    Pair { hf: "lm_head.weight", gguf: "output.weight" },
    Pair { hf: "input_layernorm.weight", gguf: "attn_norm.weight" },
    Pair { hf: "post_attention_layernorm.weight", gguf: "ffn_norm.weight" },
    Pair { hf: "self_attn.q_proj.weight", gguf: "attn_q.weight" },
    Pair { hf: "self_attn.k_proj.weight", gguf: "attn_k.weight" },
    Pair { hf: "self_attn.v_proj.weight", gguf: "attn_v.weight" },
    Pair { hf: "self_attn.o_proj.weight", gguf: "attn_output.weight" },
    Pair { hf: "self_attn.q_norm.weight", gguf: "attn_q_norm.weight" },
    Pair { hf: "self_attn.k_norm.weight", gguf: "attn_k_norm.weight" },
    // BitNet b1.58: the norm before `o_proj` and the one before `down_proj`.
    Pair { hf: "self_attn.attn_sub_norm.weight", gguf: "attn_sub_norm.weight" },
    Pair { hf: "mlp.ffn_sub_norm.weight", gguf: "ffn_sub_norm.weight" },
    Pair { hf: "mlp.gate_proj.weight", gguf: "ffn_gate.weight" },
    Pair { hf: "mlp.up_proj.weight", gguf: "ffn_up.weight" },
    Pair { hf: "mlp.down_proj.weight", gguf: "ffn_down.weight" },
];

/// Gemma 3's pairs where they are not [`LLAMA`]'s (llama.cpp's `gemma3` names): four norms a
/// layer, so `ffn_norm` is the one before the MLP there, and the norms after attention and after
/// the MLP have their own names.
pub const GEMMA3: &[Pair] = &[
    Pair { hf: "post_attention_layernorm.weight", gguf: "post_attention_norm.weight" },
    Pair { hf: "pre_feedforward_layernorm.weight", gguf: "ffn_norm.weight" },
    Pair { hf: "post_feedforward_layernorm.weight", gguf: "post_ffw_norm.weight" },
];

/// Phi-3's pairs where they are not [`LLAMA`]'s (llama.cpp's `phi3` names): `q`, `k` and `v` as one
/// projection, and the gate and up as one (`ffn_up`, gate rows first), as transformers holds them.
pub const PHI3: &[Pair] = &[
    Pair { hf: "self_attn.qkv_proj.weight", gguf: "attn_qkv.weight" },
    Pair { hf: "mlp.gate_up_proj.weight", gguf: "ffn_up.weight" },
];

