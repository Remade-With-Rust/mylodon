//! `Llama` configs: the S11 toy, the `Llama-3.2-1B` registry entry, and a `config.json` reader.

/// Hyperparameters of one `Llama`.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    /// Vocabulary.
    pub vocab: usize,
    /// Residual width.
    pub hidden: usize,
    /// MLP intermediate width.
    pub intermediate: usize,
    /// Decoder layers.
    pub n_layers: usize,
    /// Query heads.
    pub n_heads: usize,
    /// Key/value heads.
    pub n_kv_heads: usize,
    /// `RMSNorm` epsilon.
    pub rms_eps: f32,
    /// `RoPE` base.
    pub rope_theta: f32,
    /// Maximum position the tables are built for.
    pub max_seq: usize,
}

impl Config {

    /// Head dimension.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.hidden / self.n_heads
    }

}

