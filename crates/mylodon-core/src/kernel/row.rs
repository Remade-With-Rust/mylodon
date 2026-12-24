//! One GPU entry, every M2 body.
//!
//! The three lowerings (`ptx`, `nvvm`, `spirv`) export one entry per dtype, `row_f32` / `row_bf16`,
//! and [`run`] selects a body by opcode. The maths stays in the named bodies; this function only
//! routes buffers to them.
//!
//! The ABI: `a b c` are storage-type inputs, `d e f` storage-type outputs, `fa fb` `f32`
//! inputs, `fc fd fe` `f32` outputs, `ia` an `i32` input; `rows cols p0 p1` are counts and
//! words, `p2 p3` `f32` parameters; `index` is the block id. Unused slices are empty and the
//! selected arm does not index them. Each opcode's doc lists what it reads and writes.

#![allow(clippy::many_single_char_names)]

/// `rope::apply` — `a`=q `b`=k `fa`=cos `fb`=sin → `d`=out `e`=`out_k`; `rows` = seq, `p0` =
/// heads, `cols` = `head_dim`, `p1` = backward | K heads `<< 16` (0: no K).
pub const ROPE: u32 = 6;
/// `activation::forward_row` — a=e b=g → d=h; p0 = [`Gate`].
pub const ACT_FWD: u32 = 8;
/// `activation::backward_row` — a=e b=g c=dw → d=h e=dup f=dgate; p0 = [`Gate`].
pub const ACT_BWD: u32 = 9;
/// `gemm::nt` — a=A[M,K] b=B[N,K] c=bias → d=C; p0 = N, cols = K, p1 = has bias; `index` is the tile ([`gemm::tiles`]).
pub const GEMM_NT: u32 = 13;
/// `gemm::nn` — a=A[M,K] b=B[K,N] → d=C; p0 = N, cols = K; `index` is the tile.
pub const GEMM_NN: u32 = 14;
/// `gemm::tn_acc` — a=A[K,M] b=B[K,N] → fc=C (accumulate, or with `p1 = 1` write what
/// accumulating into zeros would); with `p1 = 2`, `gemm::tn_store` → d = r(p2 · C) in the storage
/// type instead. rows = M, p0 = N, cols = K; `index` is the tile.
pub const GEMM_TN: u32 = 15;
/// Copy — a → d: `d[p1 + i] = a[p0 + i]` for `i < rows`; block `index` covers
/// [`COPY_TILE`] elements. Vulkan copies `bf16` slices that are not 4-byte aligned with it.
pub const COPY: u32 = 19;
/// Elements per block of [`COPY`].
pub const COPY_TILE: u32 = 1024;
/// `rms_norm::forward_row` — a=x b=w → d=y fc=rstd; p0 = variant, p2 = eps. The M1 forward
/// has its own entries; this opcode is how the SPIR-V `bf16` entry runs it. With p1 = 1,
/// `rms_norm::add_forward_row`: a=a c=res b=w, p3 = alpha → e=`r(res + alpha·a)` d=y fc=rstd.
pub const RMS_FWD: u32 = 20;
/// `quant4::dequant_nested` — ia=codes (bytes in words) fa=absmax2 fb=code2 → fc=absmax; rows =
/// element count, p0 = nested block size, p1 = 0 (the anti-contraction word), p2 = offset;
/// `index` is a [`quant4::TILE`].
pub const DQ_NESTED: u32 = 21;
/// `quant4::dequant_4bit` — ia=packed fa=absmax fb=lut → d=out; rows = element count, p0 = block
/// size; `index` is a [`quant4::TILE`].
pub const DQ_4BIT: u32 = 22;
/// `quant4::gemv_4bit` — a=x ia=packed fa=absmax fb=lut → d=y; cols = K, p0 = block size;
/// `index` is the output row.
pub const GEMV_4BIT: u32 = 23;
/// `gemm::nt_addmm` — a=A[M,K] b=B[N,K], d=C in place; p0 = N, cols = K, p2 = alpha; `index` is the tile.
pub const GEMM_NT_ADDMM: u32 = 24;
/// `gemm::nn_addmm` — a=A[M,K] b=B[K,N], d=C in place; p0 = N, cols = K, p2 = alpha; `index` is the tile.
pub const GEMM_NN_ADDMM: u32 = 25;
/// `elementwise::embed` — ia=ids a=table → d; cols = hidden; `index` is the token.
pub const EMBED: u32 = 27;
/// `attention::forward` — a=q b=k c=v ia=`cu_seqlens` → d=out fc=lse; rows = tokens, cols = d,
/// p0 = [`attention::Params::heads_word`], p1 = [`attention::Params::mask_word`], p2 = scale,
/// p3 = softcap; `index = token · heads + head`.
pub const ATTN_FWD: u32 = 28;
/// `attention::delta` — a=O b=dO → fc=Δ; cols = d; `index` is the (token, head) row.
pub const ATTN_DELTA: u32 = 29;
/// `attention::backward_dq` — a=q b=k c=v d=dO (read) f=O (read) fa=lse ia=cu → e=dQ fc=Δ;
/// words as [`ATTN_FWD`].
pub const ATTN_BWD_DQ: u32 = 30;
/// `attention::backward_dkv` — a=q b=k c=v d=dO (read) fa=lse fb=Δ ia=cu → e=dK f=dV; words
/// as [`ATTN_FWD`]; `index = token · kv_heads + kv_head`.
pub const ATTN_BWD_DKV: u32 = 31;
/// `elementwise::add` — a, c → d = r(c + p2 · a); rows = element count; `index` is a tile.
pub const ADD: u32 = 35;
/// `gemm::nt_fa` — fa=A[M,K] widened to `f32`, b=B[N,K] → d=C; p0 = N, cols = K; `index` is the
/// tile (the tiled form only, no bias).
pub const GEMM_NT_FA: u32 = 37;
/// `attention::forward` for queries that follow `ia[0]` keys already in `k` / `v` (a cached
/// decode step): a=q `[rows, heads, d]` b=k c=v `[ia[0] + rows, kv_heads, d]` → d=out fc=lse; the
/// [`ATTN_FWD`] words, no sequence offsets. The CPU and SPIR-V lowerings (the SPIR-V module reads
/// `ia` as `[past, 0, past + rows]`; see its arm).
pub const ATTN_FWD_AT: u32 = 40;
/// `elementwise::argmax` — a=logits `[rows, cols]` → fc[index] = the row's first largest index;
/// `index` is the row. The CPU lowering only.
pub const ARGMAX: u32 = 42;
/// `bitnet::act_quant_row` — a=x `[rows, cols]` → d=x quantised to 8 bits a row (`BitNet` b1.58's
/// `ActQuant`); `index` is the row.
pub const ACT_QUANT: u32 = 43;
/// `bitnet::dequant_ternary` — ia=`I2_S` code words → d=`W` (`rows` = elements), p2 = scale;
/// `index` is the tile ([`bitnet::TERNARY_TILE`] elements).
pub const DQ_TERNARY: u32 = 44;
/// `kquant::dequant_kq4` — ia=`Q4_K` block words → d=`W` (`rows` = elements); `index` is the tile.
/// The CPU and SPIR-V lowerings.
pub const DQ_KQ4: u32 = 46;
/// `kquant::gemv_kq4` — a=x ia=`Q4_K` block words → d=y; cols = K; `index` is the output row. The
/// CPU and SPIR-V lowerings.
pub const GEMV_KQ4: u32 = 47;
/// `kquant::dequant_kq6` — ia=re-laid `Q6_K` block words → d=`W`; `index` is the tile. The CPU and
/// SPIR-V lowerings.
pub const DQ_KQ6: u32 = 48;
/// `kquant::gemv_kq6` — a=x ia=re-laid `Q6_K` block words → d=y; cols = K; `index` is the output
/// row. The CPU and SPIR-V lowerings.
pub const GEMV_KQ6: u32 = 49;
/// `kquant::gemv_kq4_group` — a=x `[p0, cols]` ia=`Q4_K` block words → d=y `[p0, rows]`; rows =
/// N, cols = K, p0 = tokens; `index = group · rows + row` ([`kquant::GROUP`] tokens a group). The
/// CPU and SPIR-V lowerings.
pub const GEMV_KQ4_M: u32 = 50;
/// `kquant::gemv_kq6_group`, as [`GEMV_KQ4_M`] on re-laid `Q6_K` block words. The CPU and SPIR-V
/// lowerings.
pub const GEMV_KQ6_M: u32 = 51;
/// `attention::forward_part` — a=q b=k c=v `ia=[past, parts]` → fc=the parts' accumulators
/// `[rows · heads · parts, d]`, fd=their `(m, l)`; rows = tokens (queries), cols = d, the
/// [`ATTN_FWD`] words; `index = (token · heads + head) · parts + part`. The CPU and SPIR-V
/// lowerings.
pub const ATTN_DEC_PART: u32 = 52;
/// `attention::forward_combine` — fa=the parts' accumulators fb=their `(m, l)` → d=out; rows =
/// query rows (`tokens · heads`), cols = d, p0 = parts; `index` is the query row. The CPU and SPIR-V
/// lowerings.
pub const ATTN_DEC_COMBINE: u32 = 53;

/// Whether `op` is one of the tiled GEMMs, which the GPU rows compile into their own `gemm_*`
/// entry: a GPU entry is register-allocated as a whole, so the GEMM tile's accumulators would
/// otherwise set the register budget — and so the occupancy — of every elementwise op too.
#[inline]
#[must_use]
pub const fn is_gemm(op: u32) -> bool {
    matches!(op, GEMM_NT | GEMM_NN | GEMM_TN | GEMM_NT_ADDMM | GEMM_NN_ADDMM | GEMM_NT_FA)
}

/// Whether `op` is a one-token product reading quantised codes in place, which the SPIR-V module
/// compiles into its own `gemv_*` entry: in the `row_*` entry the whole opcode set's register
/// budget held these simple loops to a fraction of the bandwidth (`GEMV_KQ4` ~14 GB/s, where the
/// dense one-token GEMM in its own entry read ~53).
#[inline]
#[must_use]
pub const fn is_gemv(op: u32) -> bool {
    matches!(op, GEMV_4BIT | GEMV_KQ4 | GEMV_KQ6)
}

/// Whether `op` is a many-token product reading quantised codes in place (`gemvm_*`).
#[inline]
#[must_use]
pub const fn is_gemv_many(op: u32) -> bool {
    matches!(op, GEMV_KQ4_M | GEMV_KQ6_M)
}

/// Whether `op` is a forward attention the SPIR-V module compiles into its own `attn_*` entry
/// (in `row_*` it paid every opcode's register budget, as the products did).
#[inline]
#[must_use]
pub const fn is_attn_forward(op: u32) -> bool {
    matches!(op, ATTN_FWD | ATTN_FWD_AT | ATTN_DEC_PART | ATTN_DEC_COMBINE)
}

/// Whether `op` is attention, which the CUDA rows compile into their own `attn_*` entry: its bodies
/// need 111 registers, and in the one `row_*` entry that budget held every elementwise opcode to 16
/// resident blocks per SM instead of 24.
#[inline]
#[must_use]
pub const fn is_attention(op: u32) -> bool {
    matches!(op, ATTN_FWD | ATTN_DELTA | ATTN_BWD_DQ | ATTN_BWD_DKV)
}

