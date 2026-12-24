//! The reach census — every kernel launch, counted, per lowering.
//!
//! A kernel that exists but is never reached is a defect (REACHABILITY.md discipline from the codec
//! suite), and the only way to know is to count.
//!
//! The M1 exit criterion — "`rms_norm` byte-census 100 % on a forward" — is checked by
//! comparing a kernel's counted elements against the elements the op was asked to process:
//! anything short of 100 % means some of the work took a path that is not the kernel.

use core::sync::atomic::{AtomicU64, Ordering};

use crate::Lowering;

/// One lowering's tally.
#[derive(Debug, Default)]
pub struct Counter {
    launches: AtomicU64,
    rows: AtomicU64,
    elements: AtomicU64,
    bytes: AtomicU64,
}

impl Counter {
    const fn new() -> Self {
        Self {
            launches: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            elements: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
        }
    }
}

/// A snapshot of one lowering's counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Tally {
    /// Launches (one per op call).
    pub launches: u64,
    /// Rows processed.
    pub rows: u64,
    /// Output elements produced.
    pub elements: u64,
    /// Bytes the kernel read and wrote.
    pub bytes: u64,
}

/// A kernel's row in the census.
#[derive(Debug)]
pub struct KernelCensus {
    /// The body's path in `mylodon-core::kernel`.
    pub name: &'static str,
    pub remakes: &'static [&'static str],
    /// Who is expected to call it. Empty means "nothing", which is the defect the census exists to find.
    pub callers: &'static [&'static str],
    counters: [Counter; 4],
}

impl KernelCensus {
    const fn new(name: &'static str, remakes: &'static [&'static str], callers: &'static [&'static str]) -> Self {
        Self { name, remakes, callers, counters: [Counter::new(), Counter::new(), Counter::new(), Counter::new()] }
    }

    /// Record one launch of `rows` rows producing `elements` elements and moving `bytes` bytes.
    pub fn record(&self, lowering: Lowering, rows: u64, elements: u64, bytes: u64) {
        let c = &self.counters[lowering.index()];
        c.launches.fetch_add(1, Ordering::Relaxed);
        c.rows.fetch_add(rows, Ordering::Relaxed);
        c.elements.fetch_add(elements, Ordering::Relaxed);
        c.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// The tally for one lowering.
    #[must_use]
    pub fn read(&self, lowering: Lowering) -> Tally {
        let c = &self.counters[lowering.index()];
        Tally {
            launches: c.launches.load(Ordering::Relaxed),
            rows: c.rows.load(Ordering::Relaxed),
            elements: c.elements.load(Ordering::Relaxed),
            bytes: c.bytes.load(Ordering::Relaxed),
        }
    }

    /// Elements processed across every lowering.
    #[must_use]
    pub fn elements(&self) -> u64 {
        Lowering::ALL.iter().map(|&l| self.read(l).elements).sum()
    }
}

pub static RMS_NORM_FORWARD: KernelCensus = KernelCensus::new(
    "rms_norm::forward",
    &[],
    &["mylodon_kernels::rms_norm::forward"],
);

/// `rope::apply` (forward and backward are one body; `sin` flips sign).
pub static ROPE_APPLY: KernelCensus = KernelCensus::new(
    "rope::apply",
    &[],
    &["mylodon_kernels::wave1::rope_on", "mylodon_kernels::wave1::rope_pair_on"],
);

/// `activation::swiglu_forward`.
pub static SWIGLU_FORWARD: KernelCensus = KernelCensus::new(
    "activation::swiglu_forward",
    &[],
    &["mylodon_kernels::wave1::act_forward_on"],
);

/// `activation::swiglu_backward`.
pub static SWIGLU_BACKWARD: KernelCensus = KernelCensus::new(
    "activation::swiglu_backward",
    &[],
    &["mylodon_kernels::wave1::act_backward_on"],
);

/// `activation::geglu_exact_forward`.
pub static GEGLU_EXACT_FORWARD: KernelCensus = KernelCensus::new(
    "activation::geglu_exact_forward",
    &[],
    &["mylodon_kernels::wave1::act_forward_on"],
);

/// `activation::geglu_exact_backward`.
pub static GEGLU_EXACT_BACKWARD: KernelCensus = KernelCensus::new(
    "activation::geglu_exact_backward",
    &[],
    &["mylodon_kernels::wave1::act_backward_on"],
);

/// `activation::geglu_approx_forward`.
pub static GEGLU_APPROX_FORWARD: KernelCensus = KernelCensus::new(
    "activation::geglu_approx_forward",
    &[],
    &["mylodon_kernels::wave1::act_forward_on"],
);

/// `activation::geglu_approx_backward`.
pub static GEGLU_APPROX_BACKWARD: KernelCensus = KernelCensus::new(
    "activation::geglu_approx_backward",
    &[],
    &["mylodon_kernels::wave1::act_backward_on"],
);

/// `activation::relu2_forward` (`BitNet` b1.58's MLP gate).
pub static RELU2_FORWARD: KernelCensus = KernelCensus::new(
    "activation::relu2_forward",
    &[],
    &["mylodon_kernels::wave1::act_forward_on"],
);

/// `activation::relu2_backward`.
pub static RELU2_BACKWARD: KernelCensus = KernelCensus::new(
    "activation::relu2_backward",
    &[],
    &["mylodon_kernels::wave1::act_backward_on"],
);

/// `bitnet::act_quant_row` (`BitNet` b1.58's activation quantiser).
pub static ACT_QUANT: KernelCensus = KernelCensus::new(
    "bitnet::act_quant",
    &[],
    &["mylodon_kernels::wave1::act_quant_on"],
);

pub static DEQUANTIZE_4BIT: KernelCensus = KernelCensus::new(
    "quant::dequantize_4bit",
    &[],
    &["mylodon_kernels::quant4::dequantize_4bit_on", "mylodon_kernels::quant4::matmul_lora_on"],
);

/// `bitnet::dequant_ternary` -- a `BitNet` b1.58 projection's `I2_S` codes expanded to `W` / `Wᵀ`
/// (transformers' `WeightQuant` output, formed once at load and held in two bits).
pub static DEQUANTIZE_TERNARY: KernelCensus = KernelCensus::new(
    "bitnet::dequant_ternary",
    &[],
    &["mylodon_kernels::ternary::dequantize_ternary_on", "mylodon_kernels::ternary::dequantize_ternary_t_on"],
);

pub static GEMV_4BIT: KernelCensus = KernelCensus::new(
    "quant::gemv_4bit",
    &[],
    &["mylodon_kernels::quant4::gemv_4bit_on"],
);

/// `attention::forward` — flash attention (causal, sliding, varlen, softcap, GQA).
pub static ATTENTION_FORWARD: KernelCensus = KernelCensus::new(
    "attention::forward",
    &[],
    &["mylodon_kernels::ops::attention_forward"],
);

/// `elementwise::embed` — the token embedding lookup.
pub static EMBEDDING: KernelCensus =
    KernelCensus::new("embedding::forward", &["torch.nn.Embedding.forward"], &["mylodon_kernels::ops::embed"]);

/// `elementwise::axpy` — the residual add.
pub static RESIDUAL_ADD: KernelCensus = KernelCensus::new(
    "elementwise::axpy",
    &[],
    &["mylodon_kernels::ops::axpy", "mylodon_kernels::ops::add"],
);

/// `LoRA_W` forward (the attention output projection).
pub static LORA_W_FORWARD: KernelCensus = KernelCensus::new(
    "lora::w_forward",
    &[],
    &["mylodon_kernels::lora::lora_w_forward"],
);

/// `LoRA_QKV` forward.
pub static LORA_QKV_FORWARD: KernelCensus = KernelCensus::new(
    "lora::qkv_forward",
    &[],
    &["mylodon_kernels::lora::lora_qkv_forward"],
);

/// `LoRA_MLP` forward.
pub static LORA_MLP_FORWARD: KernelCensus = KernelCensus::new(
    "lora::mlp_forward",
    &[],
    &["mylodon_kernels::lora::lora_mlp_forward"],
);

