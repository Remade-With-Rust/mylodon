//! The SPIR-V lowering, dispatched through `wgpu` on the Vulkan driver.
//!
//! `kernels/mylodon.spv` — the same kernel bodies lowered by rust-gpu's `rustc_codegen_spirv` — is
//! compiled into this crate and handed to the driver **as is** (`Features::PASSTHROUGH_SHADERS`),
//! so no shader translator sits between the rustc output and the GPU. Compute pipelines run one
//! 32-invocation workgroup per row, the same geometry as the PTX rows.
//!
//! Zero-copy: [`Device::rms_norm_forward_f32`] takes [`Buffers`] the caller owns and only records a
//! dispatch; `*_host` stages host slices through them and reads back (the priced path). Run-time
//! loading: `wgpu` is pure Rust and loads the Vulkan loader (`vulkan-1.dll` / `libvulkan.so`)
//! dynamically; the ICD is the driver.

#![allow(clippy::many_single_char_names)]
#![allow(clippy::similar_names)]

mod card;
mod more;
mod tile;

use std::borrow::Cow;
use std::sync::{Mutex, OnceLock};

use mylodon_core::Error;
use mylodon_core::kernel::rms_norm::{Variant, validate_forward};
use mylodon_core::kernel::row;
use wgpu::util::DeviceExt as _;

use crate::Lowering;
use crate::census::RMS_NORM_FORWARD;
use crate::rms_norm::traffic;

pub use card::{Card, Memory, card};

pub const SPIRV: &[u8] = include_bytes!("../../../kernels/mylodon.spv");

/// Name of the `RMSNorm` `f32` entry point.
pub const RMS_NORM_FORWARD_F32: &str = "rms_norm_forward_f32";
/// Name of the M2 opcode entry, `f32` storage.
pub const ROW_F32: &str = "row_f32";
/// Name of the M2 opcode entry, `bf16` storage (16-bit storage buffers, `Int16`).
pub const ROW_BF16: &str = "row_bf16";
/// Name of the opcode entry, `f16` storage (16-bit storage buffers, `Int16`).
pub const ROW_F16: &str = "row_f16";
/// The tiled-GEMM entries (`row::is_gemm` opcodes), per storage type.
pub const GEMM_ENTRIES: [&str; 3] = ["gemm_f32", "gemm_bf16", "gemm_f16"];
/// The one-token product entries (`row::is_gemv` opcodes), per storage type.
pub const GEMV_ENTRIES: [&str; 3] = ["gemv_f32", "gemv_bf16", "gemv_f16"];
/// The many-token product entries (`row::is_gemv_many` opcodes), per storage type.
pub const GEMVM_ENTRIES: [&str; 3] = ["gemvm_f32", "gemvm_bf16", "gemvm_f16"];
/// The forward attention entries (`row::is_attn_forward` opcodes), per storage type.
pub const ATTN_ENTRIES: [&str; 3] = ["attn_f32", "attn_bf16", "attn_f16"];

/// How [`Device::gemm_coop`] reads its weight operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoopB {
    /// `bf16` words, `[n, k]`.
    Bf16 = 0,
    /// A served `Q4_K` tensor's blocks (36 words for 256 weights).
    Kq4 = 1,
    /// A served `Q6_K` tensor's re-laid blocks (56 words for 256 weights).
    Kq6 = 2,
}

/// Invocations per workgroup — the `threads(32)` of the entry.
pub const LANES: u32 = 32;

/// Uploads of at least this many bytes go up in pieces ([`Device::storage`]).
const STAGED_UPLOAD: usize = 1 << 20;
/// One piece of a large upload, a whole number of words.
const UPLOAD_PIECE: usize = 32 << 20;
/// Staged bytes held before a submit gives them back.
const STAGED_MAX: usize = 128 << 20;

static LAST_VULKAN_ERROR: Mutex<Option<String>> = Mutex::new(None);

/// The text of the most recent `wgpu` error, for diagnostics; [`Error::Device`] is the typed
/// summary callers match on.
#[must_use]
pub fn last_vulkan_error() -> Option<String> {
    LAST_VULKAN_ERROR.lock().ok().and_then(|g| g.clone())
}

fn dev(msg: &dyn std::fmt::Display) -> Error {
    if let Ok(mut g) = LAST_VULKAN_ERROR.lock() {
        *g = Some(msg.to_string());
    }
    Error::Device
}

/// The launch parameters as the shader's `Params` uniform (std140: four 4-byte scalars).
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    rows: u32,
    cols: u32,
    variant: u32,
    eps: f32,
}

impl Params {
    fn bytes(self) -> [u8; 16] {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&self.rows.to_le_bytes());
        b[4..8].copy_from_slice(&self.cols.to_le_bytes());
        b[8..12].copy_from_slice(&self.variant.to_le_bytes());
        b[12..16].copy_from_slice(&self.eps.to_le_bytes());
        b
    }
}

/// Device buffers for one `RMSNorm` problem: `x`, `w`, `y`, `rstd` and the params uniform.
/// Owned by the caller; a forward only binds and dispatches.
pub struct Buffers {
    rows: usize,
    cols: usize,
    x: wgpu::Buffer,
    w: wgpu::Buffer,
    y: wgpu::Buffer,
    rstd: wgpu::Buffer,
    params: wgpu::Buffer,
}

impl Buffers {
    /// The output tensor, `rows * cols` `f32`.
    #[must_use]
    pub fn y(&self) -> &wgpu::Buffer {
        &self.y
    }

    /// The per-row `rstd`, `rows` `f32`.
    #[must_use]
    pub fn rstd(&self) -> &wgpu::Buffer {
        &self.rstd
    }
}

/// How many norm-and-rope launches an attention folded in ([`HeldRopeNorm`]): the tests' witness
/// that the fold ran.
pub static ROPE_NORMS_FOLDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub static RMS_FOLD_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many decode norms a product folded in ([`HeldRms`]): the tests' witness that the fold ran.
pub static RMS_FOLDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The most columns a folded norm holds (`wgsl/rms_in.wgsl`'s `RN_MAX`).
const RN_MAX: usize = 4096;

/// A decode step's `RMSNorm` with its residual add held back ([`Device::rms_fwd`]): the product
/// that reads its `y` next folds it in (`wgsl/rms_in.wgsl`, the same bits and every output still
/// written); anything else recorded first, a submit or a readback records it as it was (in
/// [`Device::pending`]).
struct HeldRms {
    /// `a`, `res`, `w`, `x`, `y`, `rstd`.
    bufs: [wgpu::Buffer; 6],
    params: [u8; 32],
    cols: usize,
    eps: f32,
}

/// A product's source with a decode norm folded in (`wgsl/rms_in.wgsl`): its `xs_at` renamed, the
/// norm's bindings in its uniform's place (the uniform after them), the norm first in `main`, and
/// `rms_in.wgsl` and `ieee.wgsl` appended. `None` if the source lacks any of the three lines.
fn rn_variant(base: &str, uniform: &str, bindings: &str, prologue: &str) -> Option<&'static str> {
    const SIG: &str = "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {";
    if !base.contains(uniform) || !base.contains(SIG) || !base.contains("fn xs_at(") {
        return None;
    }
    let s = base
        .replacen("fn xs_at(", "fn xs_at_mem(", 1)
        .replacen(uniform, bindings, 1)
        .replacen(SIG, &format!("{SIG}\n    {prologue}"), 1);
    let full = format!("{s}\n{}\n{}", include_str!("wgsl/rms_in.wgsl"), include_str!("wgsl/ieee.wgsl"));
    // Built once a device, kept for the pipelines' life (the process's).
    Some(Box::leak(full.into_boxed_str()))
}

/// How many split decode attentions met their partials in their own launch
/// (`wgsl/attn_dec_cmb.wgsl`): the tests' witness that the fold ran.
pub static ATTN_COMBINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub static ATTN_CMB_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Off because it measured slower on the 4060 Laptop: the scores go through memory and the
/// softmax/values pass has only `kv_heads · tokens / (32 / g)` workgroups (200 here): ~7.6 ms
/// scores + ~13.3 ms softmax/values a prompt against ~19 ms for the row kernel.
pub static ATTN_TILED_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many prompt attentions ran tiled: the tests' witness.
pub static ATTN_TILED_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Deterministic (no atomics, fixed order: the same bits every run on one device), but its bits are
/// not `attn_pre`'s, so the served tokens are not nvptx's: Qwen3-4B `Q4_K_M`, 200-token prompt, 64
/// greedy tokens part from nvptx at token 30, for a prefill of ~122-129 ms against ~128-141 ms off
/// (4060 Laptop).
pub static ATTN_FLASH_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the prompt attention launches its query blocks heaviest first (`attn_flash`'s `p5`): a
/// causal block's keys grow with its position, and the blocks launched last (the heaviest, in grid
/// order) made the last wave the longest. Each workgroup's work and bits are unchanged.
pub static ATTN_HEAVY_FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the prompt attention holds each subgroup's query fragments in registers
/// (`wgsl/attn_flash_qr.wgsl`: the queries staged through the key and value tiles, 30 KB of shared
/// memory a workgroup where `attn_flash.wgsl` takes 48, so three fit an SM): the same bits.
pub static ATTN_QREG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the prompt attention walks its keys once (`wgsl/attn_flash_one.wgsl`: each chunk's
/// scores computed once, a row's exponentials against a reference that moves only when a score
/// passes it by 8, its sums then scaled), where the two-pass kernels compute every score twice to
/// know the exact max first. Deterministic, its own bits (not the two-pass kernels'), held to the
/// same `f64` softmax.
pub static ATTN_ONEPASS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the one-pass prompt attention loads its key and value fragments straight from memory
/// (`wgsl/attn_flash_dk.wgsl`, after `wgsl/attn_kv_h.wgsl` writes the keys and values once as
/// `f16`, rows padded to 32 by zeros) instead of staging every chunk through shared memory:
/// [`ATTN_ONEPASS`]'s bits. Alone 1.2 % slower a call; what it makes possible, [`ATTN_SG1`], is the
/// win.
pub static ATTN_DIRECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether [`ATTN_DIRECT`]'s keys and values are written as `f16` 16 bytes a lane
/// (`wgsl/attn_kv_h4.wgsl`) where `attn_kv_h.wgsl` moves 4: the same bits.
pub static ATTN_KVH4: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a prompt's keys and values go into the cache and into [`ATTN_DIRECT`]'s `f16` operand in
/// one launch before the attention (`wgsl/kv_store_h.wgsl`, [`Device::kv_store_half`]), where the
/// attention converted them and two copies put them in the cache after: the same bytes. Off: the
/// step itself is cheaper and the prefill is not: at 200 tokens its best is slower in 14/16 rounds
/// (1.033, its repeat arm 14/16, 1.027), at 512 level (5/16 and 9/16). Not the host's time (bind,
/// encode and submit equal); where the GPU loses it is not located.
pub static KV_STORE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Prompts of up to this many tokens take [`KV_STORE_ON`]'s one launch though it is off.
pub static KV_STORE_FEW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(64);

/// The note [`Device::kv_store_half`] leaves for the next prompt attention: the keys' and values'
/// buffers it converted and `(tokens, kv_heads, d)`.
type HalfNote = (wgpu::Buffer, wgpu::Buffer, (usize, usize, usize));

/// Whether a producer of a prefill product's input (the norm, `rms4`) also writes it as the
/// product's padded `f16` rows (its "twin"), so the product's `to_h` conversion is skipped
/// ([`Device::half_rows`]): the values `to_h` writes, the same bits.
pub static TWIN_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How many conversions a twin replaced ([`TWIN_ON`]): the tests' witness.
pub static TWIN_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a prefill's `SwiGLU` also writes its output's `f16` twin for the down projection
/// ([`TWIN_ON`]'s note, [`swiglu_twin_source`]): the same bits, one conversion fewer a layer.
pub static TWIN_ACT_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the one-subgroup prompt attention also writes its output's `f16` twin for the output
/// projection ([`TWIN_ON`]'s note, [`attn_sg_source`]'s flag 128): the same bits, one conversion
/// fewer a layer. Off, measured worse: with [`TWIN_ACT_ON`], a 200-token prefill 1.007 of that
/// alone (faster in 0/16 rounds): the attention loses more than its conversion cost.
pub static TWIN_ATTN_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many ways a prefill product with few workgroups splits its `k`: its workgroups are dealt to
/// the SMs in waves and a partial wave costs a whole one, so 40 workgroups (Qwen3-4B's o and down
/// at 200 tokens) run 2 waves of full `k` where 3 ways run 5 of a third. The partial sums go to a
/// scratch and one launch adds them in split order (`wgsl/splitk_reduce.wgsl`): deterministic, its
/// own bits (the sum's association changes). The tests set it.
pub static GEMM_SPLITK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(3);

/// Gate and up (152 workgroups at 200 tokens) lose with any split, 1 % at 2 ways and 9 % at 3.
pub static SPLITK_MAX_GROUPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(80);

/// How many products split their `k` ([`GEMM_SPLITK`]): the tests' witness.
pub static GEMM_SPLITK_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Which unsplit `Q4_K` prefill products hold their decoded weights in shared memory as `vec4<f16>`
/// ([`gemm_wide_source`], probe v37), where the base kernels hold single `f16`s: the same bits,
/// half the shared loads. Bit 1: a product of its own (gate, up; o and down where `k` is not
/// split), bit 2: the grouped q / k / v; either from [`GEMM_WIDE_MIN_N`] columns. In the probe: `n`
/// 9728 0.989 / 0.980 / 0.981 of the base at 200 / 256 / 512 rows, `n` 1024 1.039 / 1.040 / 1.00.
pub static GEMM_WIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(15);

/// The fewest columns a launch may have and take [`GEMM_WIDE`]'s kernel: `n` 1024 lost 4 % with it,
/// `n` 2560 did not lose more than 0.5 %. Nothing between was timed.
const GEMM_WIDE_MIN_N: usize = 2048;

/// The most rows a prefill product (or a grouped launch) of at least [`GEMM_WIDE_MIN_N`] columns
/// may have and take a 64-row tile ([`short_tile`]) or, past 64, a 128-row one ([`mid_tile`]): 128
/// at most. At 64 rows the 256-row tile leaves six of its eight subgroups without products. At 1024
/// columns it lost a third (probe `ab`). The 128-row tile is timed in the probe 0.79-0.84 of the
/// 256-row one's launches at 128 rows (four shapes, 13-16 of 16 rounds), and a 128-token prefill
/// 70.43 -> 57.96 ms (6/6 rounds; repeat arm 1.0045; CUDA 49.44), the same 64 greedy tokens.
pub static GEMM_SHORT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(128);

/// Whether products of more than 128 rows take the 128-row tile ([`mid_tile`]) where it pads less
/// than the 256-row one (`m % 256` in 1..=128 past 256: 257-384, 513-640, ..), and up to 256 rows
/// for launches of at least [`MID_WIDE_N`] columns. In the probe at 300 rows every product ran at
/// 0.84-0.93 of the 256-row tile's time (two 256-row tiles are 41 % padding, three 128-row ones 22
/// %); at 200 rows gate/up 0.911 (10/10) and the rest 0.97-1.07; at 512 rows nothing gained.
pub static GEMM_MID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// It was 8192, gate and up alone, from before the tile unpacked on `f16` pairs and the weights lay
/// in the lane order.
pub static MID_WIDE_N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2048);

/// The fewest columns a product of more than 64 rows takes [`mid_tile`] with; a narrower one (a
/// layer's value, 1024 on Qwen3-4B) pads to the 256-row tile. Never timed below 2048.
pub static MID_NARROW_N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2048);

/// How many products ran [`GEMM_SHORT`]'s tile: the tests' witness.
pub static GEMM_SHORT_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A multiply's source (`Q4_K`'s or `Q6_K`'s, whole, split or grouped, before [`widened`]) on a
/// tile of 64 rows x 64 columns and 128 lanes: four subgroups of 16 rows (one accumulator row: 71
/// registers and no spills, where 32-row subgroups held 125 and spilled 3 in the loop), each lane
/// unpacking one run of 16 weights a chunk of 32 `k`. The same products in the same order, so the
/// same bits. In the probe 0.82-0.86 of the 32-row subgroups' launches at 64 rows and 0.75-0.82 at
/// 29 (a subgroup of padding rows skips its products). `None` if a replacement does not apply.
fn short_tile(mut s: String) -> Option<String> {
    for (from, to, n) in [
        ("const KC: u32 = 64u;", "const KC: u32 = 32u;", 1),
        ("const LD: u32 = 72u;", "const LD: u32 = 40u;", 1),
        ("const HALF: u32 = 4608u;", "const HALF: u32 = 2560u;", 1),
        ("sb: array<f16, 9216>", "sb: array<f16, 5120>", 1),
        ("so: array<f32, 2048>", "so: array<f32, 1024>", 1),
        ("let n_row = col + t / 4u;", "let n_row = col + t / 2u;", 1),
        ("16u * (t % 4u)", "16u * (t % 2u)", 3),
        ("(t / 4u) * LD", "(t / 2u) * LD", 1),
        ("@workgroup_size(256)", "@workgroup_size(128)", 1),
    ] {
        swap_n(&mut s, from, to, n)?;
    }
    rows16(s, 64)
}

/// A tile's source with subgroups of 16 rows where they took 32 (one row of accumulators: half the
/// registers), the tile `rows` rows: the second accumulator row, its loads, products and drains go.
fn rows16(mut s: String, rows: u32) -> Option<String> {
    swap_n(&mut s, " * 256u + sg * 32u", &format!(" * {rows}u + sg * 16u"), 2)?;
    for j in 0..4 {
        swap_n(&mut s, &format!("    var c1{j}: coop_mat16x16<f32, C>;\n"), "", 1)?;
        swap_n(&mut s, &format!("                c1{j} = coopMultiplyAdd(a1, b{j}, c1{j});\n"), "", 1)?;
    }
    let at = s.find("                let a1 = coopLoadT")?;
    let end = at + s[at..].find('\n')? + 1;
    s.replace_range(at..end, "");
    // The second accumulator row's drains (`drain(..)` or the grouped `drain(g, n, ..)`).
    for j in 0..4 {
        let from = s.find(&format!("    coopStoreT(c1{j}, &so[at], 16u);\n"))?;
        let tail = format!("1u, {j}u);\n    workgroupBarrier();\n");
        let to = from + s[from..].find(&tail)? + tail.len();
        s.replace_range(from..to, "");
    }
    (!s.contains("c10") && !s.contains("let a1")).then_some(s)
}

/// As [`short_tile`], a tile of 128 rows x 64 columns on 256 lanes: eight subgroups of 16 rows (77
/// registers, no spills), each lane unpacking one run a chunk of 64 `k`, as the 256-row tile does.
/// In the probe 0.83-0.98 of the 32-row subgroups' launches at 128 rows (two runs a lane on 128
/// lanes, itself 0.79-0.84 of the 256-row tile's) and 0.85-0.97 at 300 (one shape, down in three
/// splits, 1.06: past 256 rows the engine does not split it).
fn mid_tile(s: String) -> Option<String> {
    rows16(s, 128)
}

/// A [`widened`] multiply (`six`: `Q6_K`'s; `grouped`: `gemm_hq4_g`'s) with cheaper unpacking, the
/// same values: a run's words come in aligned 16-byte loads (a `Q4_K` block is nine `vec4`s, a
/// re-laid `Q6_K` one fourteen) where there were eight or ten of 4 bytes, and `Q4_K`'s four codes a
/// word are masked at once. In the probe the 64-row tile's launches 0.868-0.895 of it (16/16 at
/// each of three shapes, repeat arm 0.993-1.009), the 256-row tile's at 200 rows 0.99 (11/16,
/// unresolved), so only the two short tiles take it. `None` if a replacement does not apply.
fn quad_fetch(mut s: String, six: bool, grouped: bool) -> Option<String> {
    if grouped {
        for g in 0..3 {
            swap_n(&mut s, &format!("read> b{g}: array<u32>;"), &format!("read> b{g}: array<vec4<u32>>;"), 1)?;
        }
        swap_n(&mut s, "fn wd(g: u32, i: u32) -> u32 {", "fn wd(g: u32, i: u32) -> vec4<u32> {", 1)?;
    } else {
        swap_n(&mut s, "read> b: array<u32>;", "read> b: array<vec4<u32>>;", 1)?;
    }
    if six {
        swap_n(&mut s, "* 56u;", "* 14u;", 1)?;
        swap_n(
            &mut s,
            "    let qa = base + (96u + h * 64u + (s & 1u) * 32u + l) / 4u;\n",
            "    let q = b[base + 6u + h * 4u + (s & 1u) * 2u + l / 16u];\n",
            1,
        )?;
        swap_n(
            &mut s,
            "    let ha = base + (32u + h * 32u + l) / 4u;\n",
            "    let hi = b[base + 2u + h * 2u + l / 16u];\n",
            1,
        )?;
        swap_n(
            &mut s,
            "Raw(b[base], b[base + sa / 4u], b[qa], b[qa + 1u], b[qa + 2u], b[qa + 3u], b[ha], b[ha + 1u], b[ha + 2u], b[ha + 3u])",
            "Raw(b[base].x, b[base + 1u][sa / 4u - 4u], q.x, q.y, q.z, q.w, hi.x, hi.y, hi.z, hi.w)",
            1,
        )?;
        return Some(s);
    }
    let word = |i: &str| if grouped { format!("wd(g, {i})") } else { format!("b[{i}]") };
    swap_n(&mut s, "* 36u;", "* 9u;", 1)?;
    swap_n(
        &mut s,
        "let q0 = base + 4u + (w / 64u) * 8u + (w % 32u) / 4u;",
        &format!("let d = {};\n    let q = {};", word("base"), word("base + 1u + (w / 64u) * 2u + (w % 32u) / 16u")),
        1,
    )?;
    let words = ["base", "base + 1u", "base + 2u", "base + 3u", "q0", "q0 + 1u", "q0 + 2u", "q0 + 3u"].map(word);
    swap_n(&mut s, &format!("Raw({})", words.join(", ")), "Raw(d.x, d.y, d.z, d.w, q.x, q.y, q.z, q.w)", 1)?;
    swap_n(
        &mut s,
        "    var v: vec4<f16>;\n",
        "    var v: vec4<f16>;\n    let codes = (word >> shift) & 0x0f0f0f0fu;\n",
        1,
    )?;
    swap_n(&mut s, "((word >> (8u * e)) >> shift) & 15u", "(codes >> (8u * e)) & 255u", 1)?;
    swap_n(&mut s, "((word >> (8u * e + 8u)) >> shift) & 15u", "(codes >> (8u * e + 8u)) & 255u", 1)?;
    Some(s)
}

/// How many launches ran [`GEMM_WIDE`]'s kernels: the tests' witness.
pub static GEMM_WIDE_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `wgsl/gemm_hq4.wgsl` (or `gemm_hq4_g`, `grouped`) with `sb` as `vec4<f16>` ([`GEMM_WIDE`]): each
/// `put4` one 8-byte store, the weight fragments loaded at offsets and a stride in `vec4`s. The
/// driver then loads 4 bytes at a time, where it loads an `f16` array 2 at a time and shuffles.
/// `None` if a replacement does not apply (the kernel changed).
fn gemm_wide_source(grouped: bool) -> Option<String> {
    let base = if grouped { include_str!("wgsl/gemm_hq4_g.wgsl") } else { include_str!("wgsl/gemm_hq4.wgsl") };
    widened(base.to_owned(), false)
}

/// A multiply's source (`Q4_K`'s, or with `six` `Q6_K`'s; whole or [`gemm_split_source`]'s) with `sb`
/// as `vec4<f16>`, as [`gemm_wide_source`] says. `None` if a replacement does not apply.
fn widened(mut s: String, six: bool) -> Option<String> {
    // The shared weights' size, whatever the tile: `sb: array<f16, N>` becomes `N / 4` `vec4`s.
    let at = s.find("sb: array<f16, ")? + "sb: array<f16, ".len();
    let len = s[at..].find('>')?;
    let halves: usize = s[at..at + len].parse().ok()?;
    let from = format!("sb: array<f16, {halves}>");
    swap_n(&mut s, &from, &format!("sb: array<vec4<f16>, {}>", halves / 4), 1)?;
    swap_n(
        &mut s,
        "    for (var e = 0u; e < 4u; e += 2u) {\n",
        "    // The four values in one store (`at` a multiple of 4).\n    var v: vec4<f16>;\n    for (var e = 0u; e < 4u; e += 2u) {\n",
        1,
    )?;
    let value = |c: &str| {
        if six {
            format!("f16(rounded(scale * f32(i32({c}) - 32)));")
        } else {
            format!("f16(rounded(s * f32({c}) + o));")
        }
    };
    let (v0, v1) = (value("c0"), value("c1"));
    swap_n(
        &mut s,
        &format!("        sb[at + e] = {v0}\n        sb[at + e + 1u] = {v1}\n    }}\n"),
        &format!("        v[e] = {v0}\n        v[e + 1u] = {v1}\n    }}\n    sb[at / 4u] = v;\n"),
        1,
    )?;
    for col in [0, 16, 32, 48] {
        let from = format!("&sb[cur + {col}u * LD + ks], LD)");
        swap_n(&mut s, &from, &format!("&sb[(cur + {col}u * LD + ks) / 4u], LD / 4u)"), 1)?;
    }
    Some(s)
}

/// `wgsl/gemm_hq4.wgsl` (or `gemm_hq6`, `six`) over one split of `k`: grid row `wg.y` is row
/// tile `wg.y % p7` of split `wg.y / p7`, the split covering `p6` chunks of 64 from its first,
/// its tile's sums drained as `f32` into `c` (`[splits, m, n]`) for `splitk_reduce` to add.
/// `None` if a replacement does not apply (the kernel changed).
fn gemm_split_source(six: bool) -> Option<String> {
    let mut s = if six { include_str!("wgsl/gemm_hq6.wgsl") } else { include_str!("wgsl/gemm_hq4.wgsl") }.to_owned();
    swap_n(
        &mut s,
        "@group(0) @binding(2) var<storage, read_write> c: array<u32>;",
        "@group(0) @binding(2) var<storage, read_write> c: array<f32>;",
        1,
    )?;
    swap_n(&mut s, "wg.y * 256u", "(wg.y % p.p7) * 256u", 2)?;
    swap_n(
        &mut s,
        "    store(t, 0u, 0u, fetch(t, col, 0u));",
        "    // This split's k: chunks of 64 from its first, `p6` of them (fewer in the last).\n    let k0 = (wg.y / p.p7) * p.p6 * 64u;\n    let k1 = min(k, k0 + p.p6 * 64u);\n    store(t, k0, 0u, fetch(t, col, k0));",
        1,
    )?;
    swap_n(&mut s, "    var kk: u32 = 0u;", "    var kk: u32 = k0;", 1)?;
    swap_n(&mut s, "        if kk >= k { break; }", "        if kk >= k1 { break; }", 1)?;
    swap_n(&mut s, "        if nxt < k {", "        if nxt < k1 {", 2)?;
    swap_n(
        &mut s,
        "            c[(gr * p.n + gc) / 2u] = bf(v0) | (bf(v1) << 16u);",
        "            let at = ((wg.y / p.p7) * p.m + gr) * p.n + gc;\n            c[at] = v0;\n            c[at + 1u] = v1;",
        1,
    )?;
    Some(s)
}

/// A kernel of [`GEMM_WIDE`]'s, or `None` where it did not build.
type WidePipeline = Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>;

/// Which text edits make a product's kernel ([`Device::gemm_kind`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[expect(clippy::struct_excessive_bools, reason = "independent edits of one source")]
struct GemmKind {
    /// `Q6_K`, else `Q4_K`.
    six: bool,
    /// Up to three `Q4_K` weights of one `a` (`gemm_hq4_g`); neither `six` nor `split`.
    grouped: bool,
    /// One split of `k` ([`gemm_split_source`]).
    split: bool,
    /// The tile's rows: 64 ([`short_tile`]), 128 ([`mid_tile`]) or 256.
    rows: u32,
    /// Shared weights as `vec4<f16>` ([`widened`]).
    wide: bool,
    /// Weights unpacked two at a time ([`paired`]); only with `wide`.
    pair: bool,
    /// 32 weights a lane a chunk, the inner loop written out ([`deep_tile`]); only with `pair` and 64 rows.
    deep: bool,
    /// `Q4_K` weights in [`crate::kq4::by_lane`]'s order ([`lane_fetch`]); only with `wide`.
    lanes: bool,
    /// The activations as [`HalfLayout::Tiles`]; only with `deep`.
    tiles: bool,
    /// Up to 16 rows of `a`, each subgroup on its own 16 columns ([`solo`]); only with `deep`.
    solo: bool,
}

impl GemmKind {
    /// The kernel's source; `None` if an edit does not apply.
    fn source(self) -> Option<String> {
        let mut s = if self.split {
            gemm_split_source(self.six)?
        } else if self.six {
            include_str!("wgsl/gemm_hq6.wgsl").to_owned()
        } else if self.grouped {
            include_str!("wgsl/gemm_hq4_g.wgsl").to_owned()
        } else {
            include_str!("wgsl/gemm_hq4.wgsl").to_owned()
        };
        s = match self.rows {
            64 if self.deep => deep_tile(s)?,
            64 => short_tile(s)?,
            128 => mid_tile(s)?,
            _ => s,
        };
        if self.wide {
            s = widened(s, self.six)?;
        }
        if (self.rows < 256 || self.lanes) && self.wide {
            s = quad_fetch(s, self.six, self.grouped)?;
        }
        if self.pair {
            s = paired(s, self.six)?;
        }
        if self.deep {
            s = whole_load(s, self.six, self.grouped)?;
        }
        if self.lanes {
            if self.six || !self.wide {
                return None;
            }
            s = lane_fetch(s, self.grouped, self.deep)?;
        }
        if self.deep {
            s = unrolled(s)?;
        }
        if self.tiles {
            if !self.deep {
                return None;
            }
            let (rows, tile) = ("[(row0 + 0u) * lda + ka], lda)", "[((row0 / 16u) * (k / 16u) + ka / 16u) * 256u], 16u)");
            swap_n(&mut s, rows, tile, 4)?;
        }
        if self.solo {
            if !self.deep {
                return None;
            }
            s = solo(&s)?;
        }
        Some(s)
    }
}

/// How the 64- and 128-row tiles unpack, by bit: 1, two weights at a time ([`paired`]); 2, with it,
/// the 64-row tile unpacks 32 weights a lane a chunk and its inner loop is written out
/// ([`deep_tile`]), and products of 1024 columns take that tile too. Qwen3-4B's prefill, 6 rounds
/// on a quiet machine, with the loop guards off: 64 tokens 37.56 -> 32.12 ms (CUDA 30.24), 29
/// tokens 34.29 -> 27.89 (CUDA 27.87). Accuracy, 57 prefills of 8 to 64 tokens against the exact
/// `f32` model: mean error 0.0076 against 0.0077 with it off and CUDA's 0.0069, level. Some replies
/// then part from CUDA's ids.
pub static GEMM_PAIR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(3);

fn gemm_pair(bit: u32) -> bool {
    GEMM_PAIR.load(std::sync::atomic::Ordering::Relaxed) & bit != 0
}

/// Whether a tile of `rows` rows is a [`deep_tile`].
fn gemm_deep(rows: u32) -> bool {
    rows == 64 && gemm_pair(1) && gemm_pair(2)
}

/// A multiply's source (before [`widened`]) on [`short_tile`]'s 64 rows x 64 columns and 128 lanes
/// with chunks of 64 `k`, each lane unpacking 32 weights of one ([`whole_load`]): half the barriers
/// a weight. In the probe, with [`paired`], [`whole_load`] and [`unrolled`], against the plain
/// 64-row tile at 64 rows: one split of down (2560 x 3328) 0.58, `Q6_K`'s 0.62; q | k | v (6144
/// columns) 0.76; gate 0.86, `Q6_K`'s 0.81; at 29 rows gate 0.73. The value product (1024 columns,
/// `Q6_K`, as three splits) 0.56 of the 256-row tile it took before. `None` if a replacement does
/// not apply.
fn deep_tile(mut s: String) -> Option<String> {
    swap_n(&mut s, "so: array<f32, 2048>", "so: array<f32, 1024>", 1)?;
    swap_n(&mut s, "@workgroup_size(256)", "@workgroup_size(128)", 1)?;
    rows16(s, 64)
}

/// The most rows of `a` a product takes [`solo`]'s tile with. At 2 and 4 tokens in place of
/// [`FEW_TOKENS`]' kernels it lost (1.045 and 1.030, 0/4).
pub static GEMM_SOLO: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(16);

/// How many products ran [`solo`]'s tile: the tests' witness.
pub static GEMM_SOLO_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a product of `m` rows on a tile of `rows` takes [`solo`]'s, counting it.
fn gemm_solo(m: usize, rows: u32) -> bool {
    let most = GEMM_SOLO.load(std::sync::atomic::Ordering::Relaxed).min(16) as usize;
    let on = m <= most && gemm_deep(rows);
    GEMM_SOLO_RUNS.fetch_add(u64::from(on), std::sync::atomic::Ordering::Relaxed);
    on
}

/// A [`deep_tile`]'s source (after [`unrolled`]) for at most 16 rows of `a`. There one of the four subgroups
/// had rows and multiplied all 64 columns while three waited at each chunk's barrier; here each multiplies the
/// 16 columns it unpacks itself. The same products in the same order, so the same bits, on the same grid.
/// `None` if an edit does not apply.
fn solo(s: &str) -> Option<String> {
    let gone = ["let b1 = ", "let b2 = ", "let b3 = ", "c01 = ", "c02 = ", "c03 = ", "var c01: ", "var c02: ", "var c03: "];
    let mut t = String::with_capacity(s.len());
    let mut cut = 0;
    for line in s.lines() {
        if gone.iter().any(|g| line.trim_start().starts_with(g)) {
            cut += 1;
        } else {
            t += line;
            t.push('\n');
        }
    }
    // Three accumulators, and in each of four steps three loads and three products.
    if cut != 27 {
        return None;
    }
    for j in 1..4 {
        let from = t.find(&format!("    coopStoreT(c0{j}, &so[at], 16u);\n"))?;
        let tail = format!("0u, {j}u);\n    workgroupBarrier();\n");
        let to = from + t[from..].find(&tail)? + tail.len();
        t.replace_range(from..to, "");
    }
    swap_n(&mut t, "col, 0u, 0u);", "col, 0u, sg);", 1)?;
    swap_n(&mut t, "cur + 0u * LD", "cur + sg * 16u * LD", 4)?;
    swap_n(&mut t, " * 64u + sg * 16u", " * 64u", 2)?;
    Some(t)
}

/// `s` with the function `name` replaced by `new`; `None` without it.
fn swap_fn(s: &mut String, name: &str, new: &str) -> Option<()> {
    let at = s.find(&format!("fn {name}("))?;
    let end = at + s[at..].find("\n}\n")? + 3;
    s.replace_range(at..end, new);
    Some(())
}

/// A [`deep_tile`]'s loads and scales (after [`quad_fetch`] and [`paired`]) with each lane unpacking all
/// it loads, its scales worked out in `f16` pairs from the header's own halves: the driver moved an `f16` to `f32`
/// conversion of them up beside the load, and every lane then waited for it at the top of a chunk. `Q4_K`: the 16 bytes of 32 codes, low nibbles at `k` `16 h ..` of the chunk and high ones 32
/// on, with one block header; `Q6_K`: the two runs of low bits whose high bits share 16 bytes. The
/// same weights at the same places, so the paired form's bits. `None` if a replacement does not apply.
fn whole_load(mut s: String, six: bool, grouped: bool) -> Option<String> {
    let at = s.find("struct Raw {")?;
    let end = at + s[at..].find('}')? + 1;
    if six {
        s.replace_range(at..end, "struct Raw { d: u32, sw: u32, a: vec4<u32>, c: vec4<u32>, hi: vec4<u32> }");
        swap_fn(
            &mut s,
            "fetch",
            "fn fetch(t: u32, col: u32, kk: u32) -> Raw {
    let base = ((col + t / 2u) * (p.k / 256u) + kk / 256u) * 14u;
    let h = (kk % 256u) / 128u;
    let up = (kk % 128u) / 64u;
    let at = base + 6u + h * 4u + (t & 1u);
    return Raw(b[base].x, b[base + 1u][h * 2u + up], b[at], b[at + 2u], b[base + 2u + h * 2u + (t & 1u)]);
}
",
        )?;
        swap_fn(
            &mut s,
            "store",
            "fn store(t: u32, kk: u32, half: u32, r: Raw) {
    let nib = ((kk % 128u) / 64u) * 4u;
    // Two signed 8-bit scales as `f16`s: 1024 + (v + 128), less 1152.
    let two = ((r.sw >> (8u * (t & 1u))) ^ 0x00800080u) & 0x00ff00ffu;
    let s = (h2(two | 0x64006400u) - 1152.0h) * h2(r.d).x;
    let s0 = s.xx;
    let s1 = s.yy;
    let so0 = half + (t / 2u) * LD + 16u * (t & 1u);
    put4(so0 + 0u, r.a.x, r.hi.x, nib, nib, s0);
    put4(so0 + 4u, r.a.y, r.hi.y, nib, nib, s0);
    put4(so0 + 8u, r.a.z, r.hi.z, nib, nib, s0);
    put4(so0 + 12u, r.a.w, r.hi.w, nib, nib, s0);
    put4(so0 + 32u, r.c.x, r.hi.x, nib, nib + 2u, s1);
    put4(so0 + 36u, r.c.y, r.hi.y, nib, nib + 2u, s1);
    put4(so0 + 40u, r.c.z, r.hi.z, nib, nib + 2u, s1);
    put4(so0 + 44u, r.c.w, r.hi.w, nib, nib + 2u, s1);
}
",
        )?;
        return Some(s);
    }
    let (arg, load) = if grouped { ("g: u32, ", "wd(g, ") } else { ("", "b[") };
    let close = if grouped { ")" } else { "]" };
    swap_fn(
        &mut s,
        "fetch",
        &format!(
            "fn fetch({arg}t: u32, col: u32, kk: u32) -> Raw {{
    let base = ((col + t / 2u) * (p.k / 256u) + kk / 256u) * 9u;
    let d = {load}base{close};
    let q = {load}base + 1u + ((kk % 256u) / 64u) * 2u + (t & 1u){close};
    return Raw(d.x, d.y, d.z, d.w, q.x, q.y, q.z, q.w);
}}
"
        ),
    )?;
    swap_fn(
        &mut s,
        "store",
        "fn store(t: u32, kk: u32, half: u32, r: Raw) {
    // Sub-blocks j and j + 1 (j even): their 6-bit scales and mins as `f16` pairs (`0x6400 | v` is 1024 + v), times
    // the header's own `f16` halves: one rounding, as the product in `f32` then narrowed had.
    let i = (((kk % 256u) / 32u) & 3u) * 8u;
    var sc: u32;
    var mn: u32;
    if (kk & 128u) == 0u {
        let a = r.s0 >> i;
        let b = r.s1 >> i;
        sc = (a & 63u) | ((a & 0x3f00u) << 8u);
        mn = (b & 63u) | ((b & 0x3f00u) << 8u);
    } else {
        let c = r.s2 >> i;
        let a = r.s0 >> (i + 2u);
        let b = r.s1 >> (i + 2u);
        sc = (c & 15u) | (a & 48u) | (((c & 0x0f00u) | (a & 0x3000u)) << 8u);
        mn = ((c >> 4u) & 15u) | (b & 48u) | ((((c >> 4u) & 0x0f00u) | (b & 0x3000u)) << 8u);
    }
    let dm = h2(r.dm);
    let s = (h2(sc | 0x64006400u) - 1024.0h) * dm.x;
    let o = (h2(mn | 0x64006400u) - 1024.0h) * -dm.y;
    let so0 = half + (t / 2u) * LD + 16u * (t & 1u);
    let s0 = s.xx;
    let o0 = o.xx;
    let s1 = s.yy;
    let o1 = o.yy;
    put4(so0 + 0u, r.q0, 0u, s0, o0);
    put4(so0 + 4u, r.q1, 0u, s0, o0);
    put4(so0 + 8u, r.q2, 0u, s0, o0);
    put4(so0 + 12u, r.q3, 0u, s0, o0);
    put4(so0 + 32u, r.q0, 4u, s1, o1);
    put4(so0 + 36u, r.q1, 4u, s1, o1);
    put4(so0 + 40u, r.q2, 4u, s1, o1);
    put4(so0 + 44u, r.q3, 4u, s1, o1);
}
",
    )?;
    Some(s)
}

/// A multiply's source with the `k` steps of a chunk of 64 written out, no loop around them. `None` if
/// the loop is not where it was.
fn unrolled(mut s: String) -> Option<String> {
    let at = s.find("        for (var ks = 0u; ks < KC; ks += 16u) {\n")?;
    let end = at + s[at..].find("        cur = HALF - cur;")?;
    let body = &s[at..end];
    let step = &body[body.find("                let b0")?..body.rfind("            }\n        }\n")?];
    if step.matches("+ ks").count() != 5 || !s.contains("const KC: u32 = 64u;") {
        return None;
    }
    let mut steps = String::new();
    for ks in ["+ 0u", "+ 16u", "+ 32u", "+ 48u"] {
        steps += "            {\n";
        steps += &step.replace("+ ks", ks);
        steps += "            }\n";
    }
    s.replace_range(at..end, &format!("        if live {{\n{steps}        }}\n"));
    Some(s)
}

/// A [`widened`] multiply whose unpacking runs on `f16` pairs: `0x6400 | code` in each half of a
/// word is the `f16` pair 1024 + code, so a mask, an exact subtraction and one multiply-add make
/// two weights with no integer conversion. **Not the bits of the plain form**: scale, offset and
/// weight are rounded once each to `f16` (11 bits), where the plain form rounds the weight to
/// `bf16` (8 bits) as CUDA does. In the probe 0.84-0.89 of the 64-row tile's launches at 64 rows
/// with the loop guards off, 0.74-0.81 at 29. `None` if a replacement does not apply.
fn paired(mut s: String, six: bool) -> Option<String> {
    let at = s.find("fn put4(")?;
    let end = at + s[at..].find("\n}\n")? + 3;
    let put4 = if six {
        "fn put4(at: u32, ql: u32, qh: u32, nib: u32, hs: u32, scale: vec2<f16>) {
    let lo = ql >> nib;
    let hi = (qh >> hs) << 4u;
    let e = h2((lo & 0x000f000fu) | (hi & 0x00300030u) | 0x64006400u) - 1056.0h;
    let d = h2(((lo >> 8u) & 0x000f000fu) | ((hi >> 8u) & 0x00300030u) | 0x64006400u) - 1056.0h;
    let ve = e * scale;
    let vd = d * scale;
    sb[at / 4u] = vec4<f16>(ve.x, vd.x, ve.y, vd.y);
}
"
    } else {
        "fn put4(at: u32, word: u32, shift: u32, s: vec2<f16>, o: vec2<f16>) {
    let codes = word >> shift;
    let e = h2((codes & 0x000f000fu) | 0x64006400u) - 1024.0h;
    let d = h2(((codes >> 8u) & 0x000f000fu) | 0x64006400u) - 1024.0h;
    let ve = fma(e, s, o);
    let vd = fma(d, s, o);
    sb[at / 4u] = vec4<f16>(ve.x, vd.x, ve.y, vd.y);
}
"
    };
    let halves = "// The two halves of `w` as they are ([`half_bits`] makes it one bitcast).
fn h2(w: u32) -> vec2<f16> {
    return vec2<f16>(unpack2x16float(w));
}

";
    s.replace_range(at..end, &format!("{halves}{put4}"));
    if six {
        swap_n(
            &mut s,
            "let scale = unpack2x16float(r.d).x * f32(sv);",
            "let scale = vec2<f16>(f16(unpack2x16float(r.d).x * f32(sv)));",
            1,
        )?;
    } else {
        swap_n(&mut s, "let s = dm.x * f32(sc);", "let s = vec2<f16>(f16(dm.x * f32(sc)));", 1)?;
        swap_n(&mut s, "let o = -(dm.y * f32(mn));", "let o = vec2<f16>(f16(-(dm.y * f32(mn))));", 1)?;
    }
    Some(s)
}

/// How a prefill product's `f16` copy of its activations is laid out: what its writer wrote is what its reader
/// must be told, so the two pass the same value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HalfLayout {
    /// Rows [`Device::half_stride`] apart.
    Rows,
    /// 16 x 16 tiles, each in one piece ([`Device::half_layout`]): a cooperative load's 512 bytes together.
    Tiles,
}

/// Whether short prompts' activations are copied as [`HalfLayout::Tiles`]. In the probe, with the
/// block scales worked out in `f16` pairs, 0.87-0.96 of the deep tile's launches with rows, 11 or
/// 12 of 12 on every shape. Whole prompts gain less: 0.988 at 29 tokens and 0.960 at 64. The same
/// bits.
pub static A_TILES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How many copies were written as [`HalfLayout::Tiles`], by the copy or a twin: the tests' witness.
pub static A_TILES_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether served `Q4_K` weights are kept in [`crate::kq4::by_lane`]'s order, set before a model
/// loads. In the probe the deep 64-row tile ran 0.78-0.89 of its launches with the file's order,
/// the one-token product about level. On: Qwen3-4B's prompts in 0.82 of CUDA's time at 29 tokens,
/// 0.95 at 64, 0.80 at 200 and 0.91 at 512, level at 128 and 300, the same words as the file's
/// order.
pub static LANE_WEIGHTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The mark of a buffer whose `Q4_K` blocks are in [`crate::kq4::by_lane`]'s order: a usage nothing here needs,
/// so the order travels with the buffer. [`Device::bind_group`] refuses one to a kernel not built for it.
const LANE_ORDER: wgpu::BufferUsages = wgpu::BufferUsages::VERTEX;

/// The mark of a [`LANE_ORDER`] buffer with a scale the lean tiles' subnormal codes cannot carry ([`tile`]): `d` or
/// `d · sc` at `2^-2` or more would leave `f16` with `2^18` on it (5 of 216 tensors of Qwen3-4B, 9 of 217 of the 8B,
/// the largest 31). A usage nothing here needs, as [`LANE_ORDER`].
const WIDE_SCALES: wgpu::BufferUsages = wgpu::BufferUsages::INDEX;

/// Which lean `Q4_K` tiles run ([`tile`]), by bit: 1, prompts of up to 16 tokens; 2, of 129 to 160.
/// The bits of the 64- and 128-row tiles, but where `k` is split; a product of 129 to 160 rows
/// under [`MID_WIDE_N`] columns took the 256-row tile, which rounds a weight differently.
pub static TILE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(3);

/// The fewest columns a product takes the 16-row lean tile with. One launch, each arm on fresh
/// weights: gate and up 0.73-0.81 of the tile before at 5-16 tokens, down (2560) 0.75-0.83, 4096
/// level, and 1024 columns, a launch of 17 us, 1.12-1.18.
const SHORT_TILE_MIN_N: usize = 2048;

/// The most columns a product on the 16-row lean tile, then on the 160-row one, splits `k` for
/// ([`GEMM_SPLITK`] ways, whole blocks): few workgroups, each a long chain.
pub static TILE_SPLIT: [std::sync::atomic::AtomicU32; 2] =
    [std::sync::atomic::AtomicU32::new(1024), std::sync::atomic::AtomicU32::new(2560)];

/// How many products ran on a lean tile, and how many of them in its safe form ([`WIDE_SCALES`]): the tests' witness.
pub static TILE_RUNS: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// At 5 and 8 tokens launches of eight lost to the tile: 25 ms with two rows a subgroup, 22.6 with
/// four, 26.5 with four and the activations copied to shared memory once a pass (fewer stops for
/// memory, more work), the tile 20 to 22. Accuracy, 24 texts read at 2 to 4 tokens against the
/// exact `f32` model: mean error 0.0060, the tile 0.0062, CUDA 0.0058: level.
pub static FEW_TOKENS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(4);

/// Which few-token launches give a subgroup four rows instead of two ([`few_source`]): bit 1 those
/// of four tokens, bit 2 those of eight.
pub static FEW_WIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whole prompts at 8 tokens 17.4 -> 16.2 ms.
pub static FEW_SIX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(12);

/// [`FEW_SIX`] for `Q6_K` weights of 2048 rows or more. 12, the same: at 16 tokens the products
/// alone read 0.89 and 0.94 of the tile, and whole prompts lost: 17.5 -> 19.0 ms (4/4), so what
/// reaches 16 tokens is not the kernel alone; the 16-token launch was slower in a second timing too
/// (1.39).
pub static FEW_SIX_WIDE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(12);

/// Whether `m` tokens on a `Q6_K` weight of `n` rows are within [`FEW_SIX`] or, wide enough, [`FEW_SIX_WIDE`].
pub(crate) fn few_six(m: usize, n: usize) -> bool {
    let (most, wide) =
        (FEW_SIX.load(std::sync::atomic::Ordering::Relaxed), FEW_SIX_WIDE.load(std::sync::atomic::Ordering::Relaxed));
    m <= most as usize || (n >= 2048 && m <= wide.max(most) as usize && most > 0)
}

/// Whether a prompt of two tokens takes its own few-token launch, where it ran as four with the
/// last token three times over. The same bits.
pub static FEW_TWO: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// As [`FEW_TWO`], prompts of three tokens: 16.5 -> 15.0 ms (4 rounds, 4/4), CUDA 13.6.
pub static FEW_THREE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// The ending of the label every kernel that reads [`LANE_ORDER`] buffers is bound under.
const LANES_LABEL: &str = "_lanes";

/// Whether `codes` is in [`crate::kq4::by_lane`]'s order.
pub(crate) fn in_lane_order(codes: &wgpu::Buffer) -> bool {
    codes.usage().contains(LANE_ORDER)
}

/// How the few-token products add up. Accuracy, 24 texts read at 2 to 8 tokens against the exact
/// `f32` model: mean error 0.0056, codes (0) 0.0061, CUDA 0.0059: level. Some words move.
pub static FEW_FORM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);

/// How many few-token products found the `f16` copy of their `x` already made: the tests' witness.
pub static FEW_HALF_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A few-token product's arithmetic ([`FEW_FORM`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FewForm {
    /// 0: codes times `x`, the offset taken off by each token's sum of `x` (`gemv_kq4m.wgsl`, `gemv_kq6m.wgsl`).
    Codes,
    /// 1: the offset in the weight, `f32` (`gemv_few_fold.wgsl`).
    Fold,
    /// 2: as `Fold`, 16 products at a time summed in `f16` pairs from the `f16` copy of `x`.
    Half,
    /// 3: `Codes` without naga's loop guards ([`loops_end`]): the same bits.
    Bare,
}

fn few_form() -> FewForm {
    match FEW_FORM.load(std::sync::atomic::Ordering::Relaxed) {
        1 => FewForm::Fold,
        2 => FewForm::Half,
        3 => FewForm::Bare,
        _ => FewForm::Codes,
    }
}

/// The cache's name for a few-token kernel of `label` without loop guards.
fn bare(label: &'static str) -> &'static str {
    match label {
        "gemv_kq4m2_lanes" => "gemv_kq4m2b_lanes",
        "gemv_kq6m2" => "gemv_kq6m2b",
        "gemv_kq4m3_lanes" => "gemv_kq4m3b_lanes",
        "gemv_kq6m3" => "gemv_kq6m3b",
        "gemv_kq4m4_lanes" => "gemv_kq4m4b_lanes",
        "gemv_kq6m4" => "gemv_kq6m4b",
        // The wide and the eight-token forms keep their guards.
        _ => label,
    }
}

/// The token counts `wgsl/gemv_few_fold.wgsl` is built for, each at its first use.
const FOLD_SIZES: [u32; 7] = [2, 3, 4, 6, 8, 12, 16];

/// Whether 9 to 16 tokens run as two halves of one launch, 8 tokens each over the same rows, where
/// a lane otherwise keeps every token's sums. The same bits.
pub static FEW_PAIR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `wgsl/gemv_few_fold.wgsl` for `tokens` a launch: the lines of one format (`six`: `Q6_K`) and one form (`half`:
/// `f16` sums); with `pair`, two halves of `tokens` each a launch; `rows` rows a subgroup. Its `main` is written here.
fn few_fold_source(six: bool, tokens: u32, half: bool, pair: bool, rows: u32) -> String {
    let not = [
        if six { "//4bit" } else { "//6bit" },
        if half { "//f32" } else { "//f16" },
        if pair { "//solo" } else { "//pair" },
    ];
    let mut s = String::new();
    for line in include_str!("wgsl/gemv_few_fold.wgsl").lines() {
        // A whole-line comment that names a mark is prose.
        if line.trim_start().starts_with("//") || not.iter().any(|n| line.contains(n)) {
            continue;
        }
        s += line;
        s.push('\n');
    }
    s + &few_fold_main(tokens, half, pair, rows)
}

/// [`few_fold_source`]'s `main`: `rows` rows a subgroup, four subgroups (eight with `pair`, the second four on tokens
/// 8 on), `tokens` tokens each; with `half`, rows whose `f16` sums overflowed formed again in `f32`.
fn few_fold_main(tokens: u32, half: bool, pair: bool, rows: u32) -> String {
    use std::fmt::Write as _;
    let all: Vec<(u32, u32)> = (0..tokens).flat_map(|t| (0..rows).map(move |r| (t, r))).collect();
    let each = |f: &dyn Fn(u32, u32) -> String| -> String { all.iter().map(|&(t, r)| f(t, r)).collect() };
    let pass = |sum: &str, pad: &str| -> String {
        let mut p = format!("{pad}    for (var i = l / 8u; i < blocks; i += 4u) {{\n{pad}        let c0 = i * 256u + col_of(w);\n");
        for r in 0..rows {
            let _ = writeln!(p, "{pad}        let r{r} = w_at(row0 + {r}u, i, w);");
        }
        for t in 0..tokens {
            let _ = writeln!(p, "{pad}        {{ let v = x_at(first + {t}u, c0);");
            for r in 0..rows {
                let _ = writeln!(p, "{pad}            a{t}_{r} = {sum}(r{r}, v, a{t}_{r});");
            }
            let _ = writeln!(p, "{pad}        }}");
        }
        p + pad + "    }\n"
    };
    let mut s = format!(
        "@compute @workgroup_size({})\nfn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{\n",
        if pair { 256 } else { 128 }
    );
    s += "    let l = t % 32u;\n    let w = l % 8u;\n    let blocks = p.k / 256u;\n";
    let _ = writeln!(s, "    let row0 = wg.x * {}u + ((t / 32u) % 4u) * {rows}u;", 4 * rows);
    s += "    let first = (t / 128u) * 8u;\n";
    if pair {
        s += "    if first >= p.tokens {\n        return;\n    }\n";
    }
    s += "    if row0 >= p.n {\n        return;\n    }\n";
    s += &each(&|t, r| format!("    var a{t}_{r} = 0.0;\n"));
    s += &pass("dot32", "");
    s += &each(&|t, r| format!("    var s{t}_{r} = subgroupAdd(a{t}_{r});\n"));
    if half {
        let lost: Vec<String> = all
            .iter()
            .filter(|(_, r)| r % 2 == 0)
            .map(|(t, r)| format!("lost(vec2<f32>(s{t}_{r}, s{t}_{}))", r + 1))
            .collect();
        let _ = writeln!(s, "    if {} {{", lost.join(" || "));
        s += &each(&|t, r| format!("        a{t}_{r} = 0.0;\n"));
        s += &pass("full", "    ");
        s += &each(&|t, r| format!("        s{t}_{r} = subgroupAdd(a{t}_{r});\n"));
        s += "    }\n";
    }
    s += "    if l == 0u {\n";
    for t in 0..tokens {
        for r in (0..rows).step_by(2) {
            let _ = writeln!(s, "        put(first + {t}u, row0 + {r}u, vec2<f32>(s{t}_{r}, s{t}_{}));", r + 1);
        }
    }
    s + "    }\n}\n"
}

/// Rows a subgroup of the few-token products on the offset-in-the-weight forms: a token's `x` is
/// loaded once for them all. The same bits whatever the rows. 2: against the tile, one process, 8
/// rounds, 4 and 8 rows won only Qwen3-4B's value at 4 tokens (0.63 / 0.77 against 2 rows' 0.82)
/// and lost elsewhere; for `Q4_K` past 4 tokens every count lost to the tile, 1.1-3.7x: loading `x`
/// was not what held them back.
pub static FEW_ROWS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(2);

/// As [`FEW_SIX`] for `Q4_K` in [`crate::kq4::by_lane`]'s order. Off: from 5 tokens the tile is
/// faster on every `Q4_K` shape (see [`FEW_ROWS`]).
pub static FEW_FOUR: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Whether `m` tokens on a weight (`six`: `Q6_K`) of `n` rows take the few-token products where the tile was asked.
pub(crate) fn few_route(six: bool, m: usize, n: usize) -> bool {
    if six { few_six(m, n) } else { m <= FEW_FOUR.load(std::sync::atomic::Ordering::Relaxed) as usize }
}

/// A few-token kernel's label for the pipelines' map, made once for each `(kind, tokens, rows, pair)`.
fn fold_label(kind: usize, tokens: u32, rows: u32, pair: bool) -> &'static str {
    type Labels = Vec<((usize, u32, u32, bool), &'static str)>;
    static LABELS: Mutex<Labels> = Mutex::new(Vec::new());
    let key = (kind, tokens, rows, pair);
    let Ok(mut labels) = LABELS.lock() else { return "few_fold" };
    if let Some((_, l)) = labels.iter().find(|(k, _)| *k == key) {
        return l;
    }
    let base = ["few_fold_4b", "few_half_4b", "few_fold_6b", "few_half_6b"][kind.min(3)];
    let lanes = if kind < 2 { "_lanes" } else { "" };
    // At most 4 kinds x 8 sizes x 3 rows: a bounded set, each made once for the process.
    let l: &'static str = String::leak(format!("{base}{tokens}{}r{rows}{lanes}", if pair { "p" } else { "" }));
    labels.push((key, l));
    l
}

/// `gemv_kq4m.wgsl` or `gemv_kq6m.wgsl` (`six`) for launches of `tokens` (2, 3, 4 or 8): the text is for eight. With `wide`
/// a subgroup takes four rows where the text gives it two, so a token's `x` is read and summed half as often. `None`
/// if an edit does not apply.
fn few_source(six: bool, tokens: u32, wide: bool) -> Option<String> {
    let source = if six { include_str!("wgsl/gemv_kq6m.wgsl") } else { include_str!("wgsl/gemv_kq4m.wgsl") };
    let mut s = String::with_capacity(source.len());
    for line in source.lines().filter(|l| ![3, 4, 8].iter().any(|cut| tokens < *cut && l.ends_with(&format!("//{cut}")))) {
        s += line;
        s.push('\n');
    }
    if wide {
        let (lane, all) = (if six { "lane6" } else { "lane4" }, tokens as usize);
        let second = if six {
            "            let r1 = ws_at((row0 + 1u) * blocks + i, ln);\n"
        } else {
            "            let r1 = ws_at(row0 + 1u, i, w);\n"
        };
        let more = [2, 3].map(|r| second.replace("r1", &format!("r{r}")).replace("+ 1u", &format!("+ {r}u"))).concat();
        swap_n(&mut s, second, &format!("{second}{more}"), 1)?;
        swap_n(&mut s, "wg.x * 8u + sg * 2u", "wg.x * 16u + sg * 4u", 1)?;
        swap_n(&mut s, " = vec2<f32>(0.0);", " = vec4<f32>(0.0);", all)?;
        swap_n(
            &mut s,
            &format!("vec2<f32>({lane}(r0, xs), {lane}(r1, xs))"),
            &format!("vec4<f32>({lane}(r0, xs), {lane}(r1, xs), {lane}(r2, xs), {lane}(r3, xs))"),
            all,
        )?;
        swap_n(&mut s, "row0: u32, pair: vec2<f32>) {", "row0: u32, pair: vec4<f32>) {", 1)?;
        let word = "        y[(tok * p.n + row0) / 2u] = bf(pair.x) | (bf(pair.y) << 16u);\n";
        let next = word.replace("/ 2u]", "/ 2u + 1u]").replace("pair.x", "pair.z").replace("pair.y", "pair.w");
        swap_n(&mut s, word, &format!("{word}{next}"), 1)?;
    }
    Some(s)
}

/// A one-token `Q4_K` product's source (`gemv_kq4v`, `gemv_kq4_x3`, `gemv_kq4_swiglu`) reading
/// [`crate::kq4::by_lane`]'s order: a lane's header and code unit are found from the row and the block in it, the
/// sums as they were, so the same bits. `None` if a replacement does not apply.
fn lane_gemv_source(source: &str) -> Option<String> {
    let mut s = source.to_owned();
    swap_n(&mut s, "blk: u32, xs: Xs, w: u32) -> f32 {\n", "row: u32, i: u32, xs: Xs, w: u32) -> f32 {\n    let group = ((row / 16u) * (p.k / 256u) + i) * 144u;\n    let r = row % 16u;\n", 1)?;
    swap_n(&mut s, "blk * 9u + 1u + w", "group + 16u + (w / 2u) * 32u + r * 2u + w % 2u", 1)?;
    swap_n(&mut s, "blk * 9u", "group + r", 1)?;
    let calls = s.matches("b0 + i, xs").count() + s.matches("b0r + i, xs").count();
    if calls == 0 {
        return None;
    }
    s = s.replace("b0r + i, xs", "row0, i, xs").replace("b1r + i, xs", "row0 + 1u, i, xs");
    s = s.replace("b0 + i, xs", "row0, i, xs").replace("b1 + i, xs", "row0 + 1u, i, xs");
    // (The comments still name a block; no index may.)
    (!s.contains("blk *") && !s.contains("blk +")).then_some(s)
}

/// A multiply's `fetch` (after [`quad_fetch`], and [`whole_load`] where `deep`) on [`crate::kq4::by_lane`]'s order:
/// the same sixteen bytes of header and of codes, from their place in the group of 16 rows. `None` if the source
/// has no such `fetch`.
fn lane_fetch(mut s: String, grouped: bool, deep: bool) -> Option<String> {
    let (arg, load, close) = if grouped { ("g: u32, ", "wd(g, ", ")") } else { ("", "b[", "]") };
    // The lanes a column of the tile has: each its own run of 16 (the deep tile's pairs share a header).
    let runs = if !deep && s.contains("16u * (t % 4u)") { 4 } else { 2 };
    swap_fn(
        &mut s,
        "fetch",
        &format!(
            "fn fetch({arg}t: u32, col: u32, kk: u32) -> Raw {{
    // Groups of 16 rows: 16 headers, then 32 units of 16 bytes for each 64 of `k`, a row's two together.
    let n_row = col + t / {runs}u;
    let kc = kk + 16u * (t % {runs}u);
    let base = ((n_row / 16u) * (p.k / 256u) + kc / 256u) * 144u;
    let r = n_row % 16u;
    let w = kc % 256u;
    let d = {load}base + r{close};
    let q = {load}base + 16u + (w / 64u) * 32u + r * 2u + (w % 32u) / 16u{close};
    return Raw(d.x, d.y, d.z, d.w, q.x, q.y, q.z, q.w);
}}
"
        ),
    )?;
    Some(s)
}

/// The note a few-token product leaves: [`Device::recorded`] after it, the `x` it read, `(m, k)`, and its `f16` copy.
type FewNote = (u64, wgpu::Buffer, (usize, usize), wgpu::Buffer);

/// The note a twin's producer leaves: the `bf16` buffer it wrote, `(rows, cols)`, and the twin.
type TwinNote = (wgpu::Buffer, (usize, usize), wgpu::Buffer, HalfLayout);

/// `wgsl/rms4.wgsl` that also writes `y` as padded `f16` rows into `twin` (binding 6, the uniform
/// moved to 7; `p5` the twin's row stride in `f16` pairs): each value `f16` of its `bf16`, as
/// `to_h` converts it (stored as `vec2<f16>`: naga refuses `bitcast<u32>` of one). `None` if a
/// replacement does not apply.
fn rms4_twin_source() -> Option<String> {
    let mut s = include_str!("wgsl/rms4.wgsl").to_owned();
    swap_n(
        &mut s,
        "@group(0) @binding(6) var<uniform> pr: P;",
        "@group(0) @binding(6) var<storage, read_write> twin: array<vec2<f16>>;\n@group(0) @binding(7) var<uniform> pr: P;\n\nfn half2(word: u32) -> vec2<f16> {\n    return vec2<f16>(f16(bitcast<f32>(word << 16u)), f16(bitcast<f32>(word & 0xffff0000u)));\n}",
        1,
    )?;
    swap_n(
        &mut s,
        "        y[base + i] = vec4<u32>(norm(ww.x, o, inv), norm(ww.y, o + 2u, inv), norm(ww.z, o + 4u, inv), norm(ww.w, o + 6u, inv));",
        "        let yv = vec4<u32>(norm(ww.x, o, inv), norm(ww.y, o + 2u, inv), norm(ww.z, o + 4u, inv), norm(ww.w, o + 6u, inv));\n        y[base + i] = yv;\n        let tw = row * pr.p5 + 4u * i;\n        twin[tw] = half2(yv.x);\n        twin[tw + 1u] = half2(yv.y);\n        twin[tw + 2u] = half2(yv.z);\n        twin[tw + 3u] = half2(yv.w);",
        1,
    )?;
    Some(format!("enable f16;\n{s}\n{}", include_str!("wgsl/ieee.wgsl")))
}

/// `wgsl/swiglu.wgsl` that also writes `h` as padded `f16` rows into `twin` (binding 3, the uniform
/// moved to 4; `p1` a row's 16-byte words, `p2` the twin's row stride in `f16` pairs), as
/// [`rms4_twin_source`]. `None` if a replacement does not apply.
fn swiglu_twin_source() -> Option<String> {
    let mut s = include_str!("wgsl/swiglu.wgsl").to_owned();
    swap_n(
        &mut s,
        "@group(0) @binding(3) var<uniform> pr: P;",
        "@group(0) @binding(3) var<storage, read_write> twin: array<vec2<f16>>;\n@group(0) @binding(4) var<uniform> pr: P;\n\nfn half2(word: u32) -> vec2<f16> {\n    return vec2<f16>(f16(bitcast<f32>(word << 16u)), f16(bitcast<f32>(word & 0xffff0000u)));\n}",
        1,
    )?;
    swap_n(
        &mut s,
        "    h[i] = vec4<u32>(word(ve.x, vg.x), word(ve.y, vg.y), word(ve.z, vg.z), word(ve.w, vg.w));",
        "    let hv = vec4<u32>(word(ve.x, vg.x), word(ve.y, vg.y), word(ve.z, vg.z), word(ve.w, vg.w));\n    h[i] = hv;\n    let row = i / pr.p1;\n    let at = i - row * pr.p1;\n    // `p3`: 16 x 16 tiles ([`HalfLayout::Tiles`]), else rows `p2` pairs apart.\n    let tw = select(row * pr.p2 + 4u * at, ((row / 16u) * (pr.p1 / 2u) + at / 2u) * 128u + (row % 16u) * 8u + (at % 2u) * 4u, pr.p3 == 1u);\n    twin[tw] = half2(hv.x);\n    twin[tw + 1u] = half2(hv.y);\n    twin[tw + 2u] = half2(hv.z);\n    twin[tw + 3u] = half2(hv.w);",
        1,
    )?;
    Some(format!("enable f16;\n{s}"))
}

/// How many prompt attentions took their `f16` operand from [`Device::kv_store_half`] (no
/// conversion of their own): the tests' witness.
pub static ATTN_HALF_REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many prompt attentions' keys and values were converted 16 bytes a lane ([`ATTN_KVH4`]).
pub static ATTN_KVH4_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many prompt attentions loaded their keys and values from memory ([`ATTN_DIRECT`]).
pub static ATTN_DIRECT_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the direct-load prompt attention ([`ATTN_DIRECT`]) runs one subgroup a workgroup
/// (`wgsl/attn_flash_sg.wgsl`: a workgroup per (query head, 16 queries), four times the workgroups
/// at a quarter of the shared memory): [`ATTN_ONEPASS`]'s bits. 0.108 -> 0.089 ms a call.
pub static ATTN_SG1: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How many prompt attentions ran one subgroup a workgroup ([`ATTN_SG1`]).
pub static ATTN_SG1_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the one-subgroup prompt attention ([`ATTN_SG1`]) holds a chunk's scaled scores in
/// registers between the row max and the exponentials (one shared read and one product a score
/// where it took two; the staged kernel's fused `s · scale - m` kept as an explicit `fma`):
/// [`ATTN_ONEPASS`]'s bits.
pub static ATTN_HELD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the one-subgroup prompt attention takes its exponentials base 2, the scale multiplied by
/// `log2 e` once (`exp2(s · scale · log2 e - m)`; references, slack and `lse` in the same base):
/// its own bits, deterministic, held to the `f64` softmax. -0.7 % a call.
pub static ATTN_EXP2: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the one-subgroup prompt attention walks its keys in chunks of 64 (four score blocks, 32
/// keys a lane: half the chunks' barriers, shuffles and reference checks): its own bits (a lane's
/// keys and the references' steps move), deterministic.
pub static ATTN_KC64: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the one-subgroup prompt attention loads its query fragments from shared memory every
/// chunk instead of holding them (32 registers a lane fewer, so more subgroups an SM where
/// registers bound them): [`ATTN_ONEPASS`]'s bits.
pub static ATTN_QSHARED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the one-subgroup prompt attention passes its scores and accumulators through shared
/// memory column-major (stride 16: a lane's reads of its row two lanes a bank, where row-major
/// stride 32 put the subgroup on two banks): [`ATTN_ONEPASS`]'s bits. 0.088 -> 0.079 ms a call. Not
/// with [`ATTN_KC64`].
pub static ATTN_COLMAJOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the one-subgroup prompt attention writes its probabilities column-major (loaded as the
/// `P · V` operand column-major: the same matrix, two lanes a bank where row-major stride 40 put
/// four): [`ATTN_ONEPASS`]'s bits. Not with [`ATTN_KC64`].
pub static ATTN_PCOL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the one-subgroup prompt attention's 16 rows are a kv head's `g` query heads times `16 /
/// g` queries (a workgroup per (kv head, `16 / g` queries)) where they were 16 queries of one head:
/// a block's causal keys end `16 / g` positions on, so fewer masked keys are computed, and a key
/// fragment serves the `g` heads that share it. Each row's arithmetic is the same:
/// [`ATTN_ONEPASS`]'s bits.
pub static ATTN_GQA_ROWS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many prompt attentions ran a variant of the one-subgroup kernel ([`ATTN_HELD`],
/// [`ATTN_EXP2`], [`ATTN_KC64`], [`ATTN_QSHARED`], [`ATTN_COLMAJOR`]): the tests' witness.
pub static ATTN_SG_VARIANT_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `wgsl/attn_flash_sg.wgsl` with the variants in `flags` (1: [`ATTN_HELD`], 2: [`ATTN_EXP2`], 4:
/// [`ATTN_KC64`], 8: [`ATTN_QSHARED`], 16: [`ATTN_COLMAJOR`], 32: [`ATTN_PCOL`], 64:
/// [`ATTN_GQA_ROWS`], 128: [`TWIN_ATTN_ON`]),
/// each a set of exact text replacements; `None` if one does not apply (the kernel changed).
#[expect(clippy::too_many_lines, reason = "one set of replacements a variant, in the order they compose")]
fn attn_sg_source(flags: u32) -> Option<String> {
    use std::fmt::Write as _;
    let mut s = include_str!("wgsl/attn_flash_sg.wgsl").to_owned();
    if flags & 1 != 0 {
        swap_n(
            &mut s,
            "        var mc = ninf;\n        for (var c = 0u; c < 16u; c++) {\n            let j = j0 + half * 16u + c;\n            if j <= query && j < p.tokens {\n                mc = max(mc, st[at + c] * p.scale);\n            }\n        }",
            "        var sv: array<f32, 16>;\n        var mc = ninf;\n        for (var c = 0u; c < 16u; c++) {\n            let j = j0 + half * 16u + c;\n            sv[c] = st[at + c];\n            if j <= query && j < p.tokens {\n                mc = max(mc, sv[c] * p.scale);\n            }\n        }",
            1,
        )?;
        // The staged kernel's `s · scale - m` is one fused product-sum on the driver: held, the
        // same `fma`, so the bits stay.
        swap_n(&mut s, "e = exp(st[at + c] * p.scale - mr);", "e = exp(fma(sv[c], p.scale, -mr));", 1)?;
    }
    if flags & 2 != 0 {
        // Base 2: every scaled score, reference and slack times `log2 e`; `lse` back to base e.
        swap_n(
            &mut s,
            "    let wide = d > 64u;",
            "    let wide = d > 64u;\n    let sc = p.scale * 1.4426950408889634;",
            1,
        )?;
        let scale =
            if flags & 1 != 0 { "mc = max(mc, sv[c] * p.scale);" } else { "mc = max(mc, st[at + c] * p.scale);" };
        swap_n(&mut s, scale, &scale.replace("p.scale", "sc"), 1)?;
        if flags & 1 == 0 {
            swap_n(&mut s, "e = exp(st[at + c] * p.scale - mr);", "e = exp2(st[at + c] * sc - mr);", 1)?;
        } else {
            swap_n(&mut s, "e = exp(fma(sv[c], p.scale, -mr));", "e = exp2(fma(sv[c], sc, -mr));", 1)?;
        }
        swap_n(&mut s, "if mc > mr + SLACK {", "if mc > mr + SLACK * 1.4426950408889634 {", 1)?;
        swap_n(&mut s, "alpha = exp(mr - mc);", "alpha = exp2(mr - mc);", 1)?;
        swap_n(&mut s, "= mr + log(l);", "= (mr + log2(l)) * 0.6931471805599453;", 1)?;
    }
    if flags & 4 != 0 {
        // Chunks of 64 keys: four score blocks, 32 keys a lane, half the chunk round trips.
        swap_n(&mut s, "const KC: u32 = 32u;\nconst LP: u32 = 40u;", "const KC: u32 = 64u;\nconst LP: u32 = 72u;", 1)?;
        swap_n(
            &mut s,
            "var<workgroup> st: array<f32, 512>;\nvar<workgroup> pt: array<f16, 640>;",
            "var<workgroup> st: array<f32, 1024>;\nvar<workgroup> pt: array<f16, 1152>;",
            1,
        )?;
        swap_n(
            &mut s,
            "        let k1 = k0 + 16u * kw;",
            "        let k1 = k0 + 16u * kw;\n        let k2 = k1 + 16u * kw;\n        let k3 = k2 + 16u * kw;",
            1,
        )?;
        let mut more =
            String::from("            var s2: coop_mat16x16<f32, C>;\n            var s3: coop_mat16x16<f32, C>;\n");
        for (i, kd) in [0u32, 16, 32, 48, 64, 80, 96, 112].into_iter().enumerate() {
            if i == 4 {
                more.push_str("            if wide {\n");
            }
            let pad = if i >= 4 { "    " } else { "" };
            for (acc, kk) in [("s2", "k2"), ("s3", "k3")] {
                let _ = writeln!(
                    more,
                    "{pad}            {acc} = coopMultiplyAdd(a{i}, coopLoad<coop_mat16x16<f16, B>>(&kh[{kk} + {kd}u], kw), {acc});"
                );
            }
        }
        more.push_str("            }\n");
        swap_n(
            &mut s,
            "            coopStoreT(s0, &st[sg * 512u], 32u);\n            coopStoreT(s1, &st[sg * 512u + 16u], 32u);\n        }\n        workgroupBarrier();",
            &format!(
                "{more}            coopStoreT(s0, &st[0u], 64u);\n            coopStoreT(s1, &st[16u], 64u);\n            coopStoreT(s2, &st[32u], 64u);\n            coopStoreT(s3, &st[48u], 64u);\n        }}\n        workgroupBarrier();"
            ),
            1,
        )?;
        swap_n(
            &mut s,
            "    let at = sg * 512u + row * 32u + half * 16u;\n    // Row `j`",
            "    let ao = sg * 512u + row * 32u + half * 16u;\n    let at = row * 64u + half * 32u;\n    // Row `j`",
            1,
        )?;
        swap_n(&mut s, "scale_row(at, alpha);", "scale_row(ao, alpha);", 4)?;
        swap_n(
            &mut s,
            "for (var c = 0u; c < 16u; c++) {\n            let j = j0 + half * 16u + c;",
            "for (var c = 0u; c < 32u; c++) {\n            let j = j0 + half * 32u + c;",
            2,
        )?;
        swap_n(
            &mut s,
            "pt[sg * 16u * LP + row * LP + half * 16u + c]",
            "pt[sg * 16u * LP + row * LP + half * 32u + c]",
            1,
        )?;
        if flags & 1 != 0 {
            swap_n(&mut s, "var sv: array<f32, 16>;", "var sv: array<f32, 32>;", 1)?;
        }
    }
    if flags & 16 != 0 {
        // Scores and accumulators through shared memory column-major, stride 16: a lane reads its
        // row's columns at `row + 16 c` (mod 32 banks: two lanes a bank) where row-major stride 32
        // put all 32 lanes on two banks. The same values, so the same bits.
        if flags & 4 != 0 {
            return None;
        }
        swap_n(&mut s, "coopStoreT(", "coopStore(", 18)?;
        swap_n(&mut s, "coopLoadT<coop_mat16x16<f32, C>>(", "coopLoad<coop_mat16x16<f32, C>>(", 8)?;
        swap_n(&mut s, "&st[sg * 512u + 16u], 32u)", "&st[256u], 16u)", 13)?;
        swap_n(&mut s, "&st[sg * 512u], 32u)", "&st[0u], 16u)", 13)?;
        swap_n(&mut s, "let at = sg * 512u + row * 32u + half * 16u;", "let at = half * 256u + row;", 2)?;
        swap_n(&mut s, "st[at + c]", "st[at + c * 16u]", if flags & 1 != 0 { 2 } else { 3 })?;
        swap_n(&mut s, "st[at + 2u * c + 1u]", "st[at + 32u * c + 16u]", 1)?;
        swap_n(&mut s, "st[at + 2u * c]", "st[at + 32u * c]", 1)?;
    }
    if flags & 64 != 0 {
        // Rows are the kv head's `g` query heads times `16 / g` queries (grid `(kv_heads,
        // ceil(tokens / (16 / g)))`): each block's causal keys end `16 / g` positions on, not 16.
        swap_n(
            &mut s,
            "    let head = wg.x;\n    let kvh = head / p.g;\n    // `p5 != 0`: the query blocks heaviest first (the last block has the most causal keys), so the\n    // grid's last wave is its lightest. Which workgroup takes a block changes nothing else.\n    let by = select(wg.y, (p.tokens + 15u) / 16u - 1u - wg.y, p.p5 != 0u);\n    let q0 = by * 16u;",
            "    // A workgroup is (kv head, block of `16 / g` queries): row `r` is query `q0 + r / g` of the\n    // kv head's query head `r % g`, so a key fragment serves the `g` heads that share it.\n    let kvh = wg.x;\n    let qb = 16u / p.g;\n    let by = select(wg.y, (p.tokens + qb - 1u) / qb - 1u - wg.y, p.p5 != 0u);\n    let q0 = by * qb;",
            1,
        )?;
        swap_n(
            &mut s,
            "    let query = q0 + row;\n    let kend = min(p.tokens, q0 + 16u);",
            "    let head = kvh * p.g + row % p.g;\n    let query = q0 + row / p.g;\n    let kend = min(p.tokens, q0 + qb);",
            1,
        )?;
        swap_n(&mut s, "        let qi = q0 + r;", "        let qi = q0 + r / p.g;", 1)?;
        swap_n(
            &mut s,
            "word = q[(qi * p.heads + head) * dw + w];",
            "word = q[(qi * p.heads + kvh * p.g + r % p.g) * dw + w];",
            1,
        )?;
    }
    if flags & 32 != 0 {
        // The probabilities column-major too (`P` loaded as `A` column-major: the same matrix):
        // a lane's writes `row + 16 key` halfwords, two lanes a bank where `row · 40 + key` put
        // four. Not with 64-key chunks.
        if flags & 4 != 0 {
            return None;
        }
        swap_n(&mut s, "pt[sg * 16u * LP + row * LP + half * 16u + c]", "pt[(half * 16u + c) * 16u + row]", 1)?;
        swap_n(
            &mut s,
            "coopLoadT<coop_mat16x16<f16, A>>(&pt[sg * 16u * LP + ks], LP)",
            "coopLoad<coop_mat16x16<f16, A>>(&pt[ks * 16u], 16u)",
            1,
        )?;
    }
    if flags & 8 != 0 {
        // The query fragments loaded from shared memory each chunk, not held: 32 registers a lane.
        let held = (0..8).fold(String::new(), |mut held, i| {
            let _ = writeln!(held, "    let a{i} = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + {}u], LD);", 16 * i);
            held
        });
        swap_n(&mut s, &held, "", 1)?;
        let anchor = "            var s1: coop_mat16x16<f32, C>;\n";
        swap_n(
            &mut s,
            anchor,
            &format!(
                "{anchor}{}",
                held.replace("\n    let", "\n            let").replacen("    let", "            let", 1)
            ),
            1,
        )?;
    }
    if flags & 128 != 0 {
        // The output also as the output projection's padded `f16` rows ([`TWIN_ATTN_ON`]): query
        // `query`'s row `pad` pairs a row further on than in `out`, each value `f16` of its `bf16`.
        let pad = (Device::half_stride(0) / 2).to_string();
        swap_n(
            &mut s,
            "@group(0) @binding(4) var<uniform> p: P;",
            "@group(0) @binding(4) var<storage, read_write> twin: array<vec2<f16>>;\n@group(0) @binding(5) var<uniform> p: P;\n// This lane's query's first pair in `twin`.\nvar<private> tb: u32;\n\nfn half2(word: u32) -> vec2<f16> {\n    return vec2<f16>(f16(bitcast<f32>(word << 16u)), f16(bitcast<f32>(word & 0xffff0000u)));\n}",
            1,
        )?;
        swap_n(
            &mut s,
            "    let ob = (query * p.heads + head) * dw;\n",
            &format!("    let ob = (query * p.heads + head) * dw;\n    tb = ob + query * {pad}u;\n"),
            1,
        )?;
        swap_n(&mut s, "        out[w0 + c] = ", "        let wv = ", 1)?;
        swap_n(
            &mut s,
            " << 16u);\n    }\n}\n\n// This lane's 16 floats",
            " << 16u);\n        out[w0 + c] = wv;\n        twin[tb + cb * 16u + half * 8u + c] = half2(wv);\n    }\n}\n\n// This lane's 16 floats",
            1,
        )?;
    }
    Some(s)
}

/// `from` in `s`, which must occur exactly `n` times, replaced by `to`.
fn swap_n(s: &mut String, from: &str, to: &str, n: usize) -> Option<()> {
    (s.matches(from).count() == n).then(|| *s = s.replace(from, to))
}

/// Whether a large copy between two buffers (a prefill's keys and values into the cache) runs as a
/// dispatch in the open compute pass, 16 bytes a lane (`wgsl/copy_v4.wgsl`), where a queue copy
/// ended the pass: the same bytes.
pub static COPY_V4_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How many copies ran as [`COPY_V4_ON`]'s dispatch: the tests' witness.
pub static COPY_V4_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many prompt attentions ran in one pass ([`ATTN_ONEPASS`]): the tests' witness.
pub static ATTN_ONEPASS_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many prompt attentions ran on the tensor cores: the tests' witness.
pub static ATTN_FLASH_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The keys a query sees of `keys`, its last `window` (0: all).
pub(crate) const fn in_window(keys: usize, window: usize) -> usize {
    if window > 0 && window < keys { window } else { keys }
}

/// The (query, kv head) counters `wgsl/attn_dec_cmb.wgsl` holds.
const ATTN_CMB_COUNTERS: usize = 4096;

/// `wgsl/attn_dec.wgsl` (its text `core`) and its step-1 `tail` with the partials met in the same
/// launch (`wgsl/attn_dec_cmb.wgsl`): `acc`, `ml` atomic words, their stores atomic, `combine_tail`
/// last in `main`, the counters at binding `cnt` in the params' place (the params after them), then
/// `rest` and the combine appended. `None` if any piece of text it rewrites is missing.
fn cmb_variant(core: &str, tail: &str, uniform: &str, cnt: u32, rest: &[&str]) -> Option<&'static str> {
    let mut c = core.replace("\r\n", "\n");
    let swaps = [
        (
            "@group(0) @binding(4) var<storage, read_write> acc: array<f32>;",
            "@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>>;",
        ),
        (
            "@group(0) @binding(5) var<storage, read_write> ml: array<f32>;",
            "@group(0) @binding(5) var<storage, read_write> ml: array<atomic<u32>>;",
        ),
        ("acc[at] = a0;", "atomicStore(&acc[at], bitcast<u32>(a0));"),
        ("acc[at + 1u] = a1;", "atomicStore(&acc[at + 1u], bitcast<u32>(a1));"),
        (
            "ml[(row * pr.parts + part) * 2u] = stat[hh];",
            "atomicStore(&ml[(row * pr.parts + part) * 2u], bitcast<u32>(stat[hh]));",
        ),
        (
            "ml[(row * pr.parts + part) * 2u + 1u] = stat[8u + hh];",
            "atomicStore(&ml[(row * pr.parts + part) * 2u + 1u], bitcast<u32>(stat[8u + hh]));",
        ),
    ];
    for (from, to) in swaps {
        if !c.contains(from) {
            return None;
        }
        c = c.replacen(from, to, 1);
    }
    // `main` is the core's last function: the combine before its closing brace.
    let end = c.trim_end().rfind('}')?;
    c.insert_str(end, "    combine_tail(t, tq, kvh, h0, g);\n");
    let tail = tail.replace("\r\n", "\n");
    if !tail.contains(uniform) {
        return None;
    }
    let tail = tail.replacen(
        uniform,
        &format!(
            "@group(0) @binding({cnt}) var<storage, read_write> cnt: array<atomic<u32>>;\n\
             @group(0) @binding({}) var<uniform> pr: P;",
            cnt + 1
        ),
        1,
    );
    let mut full = format!("{c}\n{tail}");
    for r in rest {
        full.push('\n');
        full.push_str(r);
    }
    full.push('\n');
    full.push_str(include_str!("wgsl/attn_dec_cmb.wgsl"));
    Some(Box::leak(full.into_boxed_str()))
}

/// `wgsl/attn_dec.wgsl` built for a prompt's attention ([`Device::attn_prefill`]): with one part,
/// each query row's `lse = m + ln(l)` (`-inf` where `l = 0`: `kernel::attention`'s) into the `ml`
/// binding beside its output, for a forward whose backward reads it. `None` if the text it extends
/// is missing.
fn lse_variant(core: &str, rest: &[&str]) -> Option<&'static str> {
    let c = core.replace("\r\n", "\n");
    let at = "out[row * dw + w] = bf(a0 / l) | (bf(a1 / l) << 16u);";
    if !c.contains(at) {
        return None;
    }
    let c = c.replacen(
        at,
        &format!(
            "{at}\n            if w == 0u {{\n                \
             ml[row] = select(bitcast<f32>(0xff800000u), stat[hh] + log(l), l > 0.0);\n            }}"
        ),
        1,
    );
    let mut full = c;
    for r in rest {
        full.push('\n');
        full.push_str(&r.replace("\r\n", "\n"));
    }
    Some(Box::leak(full.into_boxed_str()))
}

/// `wgsl/head_screen.wgsl`'s launch words: `n`, `k`, the keep pass's workgroups.
fn head_params(n: usize, k: usize) -> Result<[u8; 32], Error> {
    let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
    let mut params = [0u8; 32];
    for (i, v) in [w(n)?, w(k)?, HEAD_KEEP_GROUPS].into_iter().enumerate() {
        params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(params)
}

/// How many greedy steps took the head screen ([`Device::argmax`] folding a held head): the
/// tests' witness that it ran.
pub static HEAD_SCREENS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub static HEAD_SCREEN_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a served `Q6_K` head's scores leave the device as the `f32` sums they are
/// ([`Device::gemv_kq6_f32`], [`Device::argmax_f32`]), where they were rounded to `bf16` (steps of
/// 0.125 at scores of 16 to 32, 0.25 above: the top two tied on 39 of 1,393 steps of Qwen3-4B).
pub static HEAD_F32_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// How many head products wrote `f32` scores ([`HEAD_F32_ON`]): the tests' witness.
pub static HEAD_F32_RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `wgsl/gemv_kq6v.wgsl` storing its sums as they are: `y` `[n]` `f32`. `None` if a replacement
/// does not apply (the kernel changed).
fn gemv_kq6_f32_source() -> Option<String> {
    let mut s = include_str!("wgsl/gemv_kq6v.wgsl").to_owned();
    swap_n(
        &mut s,
        "@group(0) @binding(2) var<storage, read_write> y: array<u32>;",
        "@group(0) @binding(2) var<storage, read_write> y: array<f32>;",
        1,
    )?;
    swap_n(
        &mut s,
        "        y[p.p2 + row0 / 2u] = bf(pair.x) | (bf(pair.y) << 16u);",
        "        y[row0] = pair.x;\n        y[row0 + 1u] = pair.y;",
        1,
    )?;
    Some(s)
}

/// `wgsl/argmax.wgsl` over `f32` values: the same scan (a "word" still two values), tree and
/// tie rule. `None` if a replacement does not apply.
fn argmax_f32_source() -> Option<String> {
    let mut s = include_str!("wgsl/argmax.wgsl").to_owned();
    swap_n(
        &mut s,
        "@group(0) @binding(0) var<storage, read> x: array<u32>;",
        "@group(0) @binding(0) var<storage, read> x: array<f32>;",
        1,
    )?;
    swap_n(&mut s, "                let word = x[w];\n", "", 2)?;
    swap_n(&mut s, "let v0 = bitcast<f32>(word << 16u);", "let v0 = x[i0];", 2)?;
    swap_n(&mut s, "let v1 = bitcast<f32>(word & 0xffff0000u);", "let v1 = x[i0 + 1u];", 2)?;
    Some(s)
}

/// The workgroups of `head_screen.wgsl`'s `keep_exact` (and `pick`'s parts).
const HEAD_KEEP_GROUPS: u32 = 256;

/// The fewest rows a `Q6_K` product needs to be held as a head ([`HeldHead`]): a vocabulary, not a
/// layer's projection.
const HEAD_MIN_ROWS: usize = 32_768;

/// A one-token `Q6_K` product with a vocabulary's rows held back ([`Device::gemv_kq`]): an argmax
/// of its output next takes the head screen instead (`wgsl/head_screen.wgsl`, the same id), and
/// anything else recorded first, a submit or a readback records it as it was (in
/// [`Device::pending`]).
struct HeldHead {
    /// `x`, the codes, `y`.
    bufs: [wgpu::Buffer; 3],
    params: [u8; 32],
    /// The product's grid, as it would have been recorded.
    grid: u32,
    /// `(n, k)`.
    shape: (usize, usize),
}

/// A head's screen ([`HeldHead`]), prepared on its first greedy step: the codes' top-four-bit
/// plane, the per-row bound coefficients, and each step's scratch (its rows' upper ends, the
/// running maximum's key, the workgroups' answers).
struct HeadScreen {
    codes: wgpu::Buffer,
    shape: (usize, usize),
    plane: wgpu::Buffer,
    coef: wgpu::Buffer,
    hi: wgpu::Buffer,
    tkey: wgpu::Buffer,
    part: wgpu::Buffer,
}

/// A decode step's norm-and-rope launch held back ([`Device::rope_norm_at`]): the attention that
/// reads its outputs next ([`Device::attn_dec`]) folds it in (`wgsl/attn_dec_rn.wgsl`); anything
/// else recorded first, a submit or a readback records it as it was (in [`Device::pending`]).
struct HeldRopeNorm {
    /// `q`, `k`, `qn`, `kn`, `cos`, `sin`, `out_q`, `out_k`.
    bufs: [wgpu::Buffer; 8],
    params: [u8; 32],
    grid: u32,
    /// `(heads, heads_k, d, pos, at)`, and `eps`.
    shape: (usize, usize, usize, usize, usize),
    eps: f32,
}

/// The dispatches recorded and not yet submitted: one command encoder, and each dispatch's 32
/// launch bytes at its slot of the params ring (written to the device once, at the submit).
#[derive(Default)]
struct Pending {
    encoder: Option<wgpu::CommandEncoder>,
    /// The compute pass consecutive dispatches are recorded into (one pass, not one a dispatch:
    /// a pass begun and ended around every dispatch cost most of a decode step's launches). Ended
    /// before a copy is recorded and before the submit.
    pass: Option<wgpu::ComputePass<'static>>,
    params: Vec<u8>,
    dispatches: u32,
    /// With [`gpu_time`] on: each timed dispatch's kind, in recorded order (its two timestamps at
    /// query `2i` and `2i + 1`).
    timed: Vec<u16>,
}

impl Pending {
    /// Timestamps written so far (two a timed dispatch, at most [`gpu_time::QUERIES`]).
    fn queries(&self) -> u32 {
        u32::try_from(self.timed.len() * 2).unwrap_or(u32::MAX)
    }

    /// The encoder, any open pass ended first (for a copy, or the submit).
    fn encoder(&mut self, device: &wgpu::Device) -> &mut wgpu::CommandEncoder {
        self.pass = None;
        self.encoder.get_or_insert_with(|| {
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("batch") })
        })
    }

    /// The open compute pass, begun on the encoder if none is. The caller ends it after its
    /// dispatch when passes are not shared.
    fn pass(&mut self, device: &wgpu::Device) -> &mut wgpu::ComputePass<'static> {
        let encoder = &mut self.encoder;
        self.pass.get_or_insert_with(|| {
            encoder
                .get_or_insert_with(|| {
                    device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("batch") })
                })
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("batch"), timestamp_writes: None })
                .forget_lifetime()
        })
    }
}

/// Slots in the params ring: the most dispatches one submit holds (a decode step of a 36-layer
/// model is under a thousand).
const RING_SLOTS: u32 = 4096;

/// The largest host write [`Device::write_storage`] records as a copy into the pending encoder
/// instead of submitting first.
const INLINE_WRITE: usize = 64 * 1024;

/// The host-allocation cuts in force, a level each (the census instrument's arms; default all):
/// 1 the prefill test's switch read once, 2 the decode attention's, 3 its part knobs, 4 the
/// grouped one-token product's groups in an array, 5 a bind group's entries in an array, 6 bind
/// groups without labels, 7 none (two candidates measured flat and were reverted: readbacks
/// through one kept staging buffer, +5 a step; no `set_pipeline` for the pipeline the open pass
/// already had, +5), 8 the WGSL kernels' bind
/// groups cached, 9 the row entry's, 10 small aligned copies as a `COPY` dispatch inside the pass.
static CUTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// Whether host-allocation cut `n` is in force.
#[doc(hidden)]
#[must_use]
pub fn cut(n: u32) -> bool {
    CUTS.load(std::sync::atomic::Ordering::Relaxed) >= n
}

static BIND_HITS: AtomicU64Counter = AtomicU64Counter::new(0);
static BIND_MISSES: AtomicU64Counter = AtomicU64Counter::new(0);
type AtomicU64Counter = std::sync::atomic::AtomicU64;

/// A cached bind group's key: its layout and the buffers at its bindings (the launch words' ring
/// after them is the same buffer for every group). The handles compare by identity, and holding
/// them keeps each buffer alive, so a key never names a freed buffer's successor.
type BindKey = (wgpu::BindGroupLayout, [Option<wgpu::Buffer>; 16]);

/// Bind groups cached past this many are all dropped (a bound on the buffers they keep alive).
const BIND_CACHE_MAX: usize = 4096;

/// CPU-side timers: where the host's time goes per launch -- the row launches' bind groups, their
/// recording, the submits, the readbacks (these include the wait for the GPU). A line to standard
/// error every 100 submits.
mod cpu_time {
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub const BIND: usize = 0;
    pub const ENCODE: usize = 1;
    pub const SUBMIT: usize = 2;
    pub const READ: usize = 3;
    const NAMES: [&str; 4] = ["bind", "encode", "submit", "read"];
    static NS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

    pub fn on() -> bool {
        false
    }

    pub fn start() -> Option<std::time::Instant> {
        on().then(std::time::Instant::now)
    }

    pub fn stop(i: usize, t0: Option<std::time::Instant>) {
        if let Some(t0) = t0 {
            NS[i].fetch_add(u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX), Relaxed);
            let n = N[i].fetch_add(1, Relaxed) + 1;
            if i == SUBMIT && n.is_multiple_of(100) {
                let mut line = String::from("vk cpu:");
                for (j, name) in NAMES.iter().enumerate() {
                    let (ns, k) = (NS[j].load(Relaxed), N[j].load(Relaxed).max(1));
                    #[expect(clippy::cast_precision_loss, reason = "a diagnostic's microseconds")]
                    let (total, each) = (ns as f64 / 1e9, ns as f64 / 1e3 / k as f64);
                    let _ = write!(line, " {name} {total:.2} s ({k} x {each:.1} us)");
                }
                eprintln!("{line}");
            }
        }
    }
}

/// GPU timers: a timestamp before and after every dispatch (`TIMESTAMP_QUERY_INSIDE_PASSES`),
/// resolved at each submit and read back (the submit then waits, so host overlap is lost, but each
/// dispatch's GPU time is its own). Every `<submits>` submits, a table to standard error of the GPU
/// time per kernel kind over that window, then the window restarts: a decode-only window is a
/// decode step's GPU decomposition.
mod gpu_time {
    use std::collections::HashMap;
    use std::fmt::Write as _;

    /// Timestamps in one query set: 2048 timed dispatches a submit.
    pub const QUERIES: u32 = 4096;

    /// WGSL kinds are keyed from here (row opcodes below).
    pub const WGSL: u16 = 200;
    pub const COOP: u16 = WGSL;
    pub const DQ: u16 = WGSL + 3;
    pub const TO_H: u16 = WGSL + 7;
    pub const GEMV_KQ: u16 = WGSL + 8;
    pub const GEMM_H: u16 = WGSL + 10;
    pub const RMS: u16 = WGSL + 11;
    pub const ATTN_DEC: u16 = WGSL + 12;
    pub const GEMV_KQ4V: u16 = WGSL + 13;
    pub const ROPE_AT: u16 = WGSL + 14;
    pub const ARGMAX: u16 = WGSL + 15;
    pub const GEMV_KQ6V: u16 = WGSL + 16;
    pub const SWIGLU: u16 = WGSL + 17;
    pub const GEMV_X3: u16 = WGSL + 18;
    pub const ATTN_COMBINE: u16 = WGSL + 19;
    pub const ROPE_NORM: u16 = WGSL + 20;
    pub const RMS4: u16 = WGSL + 21;
    pub const ARGMAX_PART: u16 = WGSL + 22;
    pub const ATTN_DEC_RN: u16 = WGSL + 23;
    pub const HEAD_PREP: u16 = WGSL + 24;
    pub const HEAD_SCREEN: u16 = WGSL + 25;
    pub const HEAD_KEEP: u16 = WGSL + 26;
    pub const HEAD_PICK: u16 = WGSL + 27;
    pub const SWIGLU_ELEM: u16 = WGSL + 28;
    pub const GEMM_HQ4: u16 = WGSL + 29;
    pub const GEMM_HQ6: u16 = WGSL + 30;
    pub const RMS_ROWS: u16 = WGSL + 31;
    pub const ATTN_PRE_S: u16 = WGSL + 32;
    pub const ATTN_PRE_PV: u16 = WGSL + 33;
    pub const GEMM_HQ4_G: u16 = WGSL + 34;
    pub const ATTN_FLASH: u16 = WGSL + 35;
    pub const ATTN_KV_H: u16 = WGSL + 36;
    pub const COPY_V4: u16 = WGSL + 37;
    pub const KV_STORE_H: u16 = WGSL + 38;
    pub const SPLITK_REDUCE: u16 = WGSL + 39;
    pub const GEMV_KQ4M: u16 = WGSL + 40;
    pub const GEMV_KQ6M: u16 = WGSL + 41;
    pub const DQ_KQMORE: u16 = WGSL + 42;
    pub const GEMV_KQMORE: u16 = WGSL + 43;
    const WGSL_NAMES: [&str; 44] = [
        "coop_bf16",
        "coop_kq4",
        "coop_kq6",
        "dq_kq4",
        "dq_kq6",
        "dq_kq4_h",
        "dq_kq6_h",
        "to_h",
        "gemv_kq4",
        "gemv_kq6",
        "gemm_h",
        "rms",
        "attn_dec",
        "gemv_kq4v",
        "rope_at",
        "argmax",
        "gemv_kq6v",
        "gemv_kq4_swiglu",
        "gemv_kq4_x3",
        "attn_combine",
        "rope_norm_at",
        "rms4",
        "argmax_part",
        "attn_dec_rn",
        "head_prep",
        "head_screen",
        "head_keep",
        "head_pick",
        "swiglu",
        "gemm_hq4",
        "gemm_hq6",
        "rms_rows",
        "attn_pre_s",
        "attn_pre_pv",
        "gemm_hq4_g",
        "attn_flash",
        "attn_kv_h",
        "copy_v4",
        "kv_store_h",
        "splitk_reduce",
        "gemv_kq4m",
        "gemv_kq6m",
        "dq_kqmore",
        "gemv_kqmore",
    ];
    /// `kernel::row` opcodes by number.
    const ROW_NAMES: [&str; 54] = [
        "op0",
        "rms_bwd_dx",
        "rms_bwd_dw",
        "ln_fwd",
        "ln_bwd_dx",
        "ln_bwd_dw",
        "rope",
        "rope_qk",
        "act_fwd",
        "act_bwd",
        "ce_chunk",
        "ce_combine",
        "ce_bwd",
        "gemm_nt",
        "gemm_nn",
        "gemm_tn",
        "gemm_store",
        "logits_fwd",
        "logits_bwd",
        "copy",
        "rms_fwd",
        "dq_nested",
        "dq_4bit",
        "gemv_4bit",
        "gemm_nt_addmm",
        "gemm_nn_addmm",
        "axpy",
        "embed",
        "attn_fwd",
        "attn_delta",
        "attn_bwd_dq",
        "attn_bwd_dkv",
        "transpose",
        "op33",
        "dq_4bit_t",
        "add",
        "adamw",
        "gemm_nt_fa",
        "widen",
        "embed_bwd",
        "attn_fwd_at",
        "rope_tables",
        "argmax",
        "act_quant",
        "dq_ternary",
        "dq_ternary_t",
        "dq_kq4",
        "gemv_kq4(row)",
        "dq_kq6",
        "gemv_kq6(row)",
        "gemv_kq4_m",
        "gemv_kq6_m",
        "attn_dec_part",
        "attn_dec_combine",
    ];

    fn name(key: u16) -> String {
        if key >= WGSL {
            WGSL_NAMES.get(usize::from(key - WGSL)).map_or_else(|| format!("wgsl{key}"), |s| format!("wgsl:{s}"))
        } else {
            ROW_NAMES.get(usize::from(key)).map_or_else(|| format!("op{key}"), |s| (*s).to_string())
        }
    }

    pub struct Timer {
        pub set: wgpu::QuerySet,
        pub resolve: wgpu::Buffer,
        pub staging: wgpu::Buffer,
        /// Nanoseconds a timestamp tick.
        pub period: f64,
        pub every: u64,
        pub window: std::sync::Mutex<Window>,
    }

    #[derive(Default)]
    pub struct Window {
        /// Per kind: GPU nanoseconds, dispatches.
        kinds: HashMap<u16, (f64, u64)>,
        /// First timestamp to last, summed over submits (the GPU's span, gaps included).
        span: f64,
        submits: u64,
    }

    /// The window's submits taken from `ticks` (two a dispatch, `timed` kinds), printed and reset
    /// every `every` submits.
    pub fn add(timer: &Timer, timed: &[u16], ticks: &[u64]) {
        let Ok(mut w) = timer.window.lock() else { return };
        #[expect(clippy::cast_precision_loss, reason = "a diagnostic's nanoseconds")]
        let ns = |a: u64, b: u64| b.saturating_sub(a) as f64 * timer.period;
        for (i, &k) in timed.iter().enumerate() {
            let e = w.kinds.entry(k).or_default();
            e.0 += ns(ticks[2 * i], ticks[2 * i + 1]);
            e.1 += 1;
        }
        if let (Some(&first), Some(&last)) = (ticks.first(), ticks.last()) {
            w.span += ns(first, last);
        }
        w.submits += 1;
        if w.submits >= timer.every {
            let busy: f64 = w.kinds.values().map(|v| v.0).sum();
            let mut rows: Vec<_> = w.kinds.iter().map(|(&k, &v)| (k, v)).collect();
            rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
            let mut out = format!(
                "vk gpu: {} submits, dispatches {:.2} ms busy of {:.2} ms span\n",
                w.submits,
                busy / 1e6,
                w.span / 1e6
            );
            for (k, (t, n)) in rows {
                #[expect(clippy::cast_precision_loss, reason = "a diagnostic's counts")]
                let each = t / 1e3 / n as f64;
                let _ = writeln!(
                    out,
                    "  {:<18} {:>9.2} ms {:>5.1}% {:>7} x {:>8.1} us",
                    name(k),
                    t / 1e6,
                    100.0 * t / busy.max(1.0),
                    n,
                    each
                );
            }
            eprint!("{out}");
            *w = Window::default();
        }
    }
}

/// An opened Vulkan device: adapter, queue and the compute pipelines.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent environment switches, each the arm to hold one path against"
)]
pub struct Device {
    /// Kept to ask the driver about memory ([`Device::memory`]).
    adapter: wgpu::Adapter,
    handle: wgpu::Device,
    queue: wgpu::Queue,
    name: String,
    layout: wgpu::BindGroupLayout,
    row_layout: wgpu::BindGroupLayout,
    rms_norm_f32: wgpu::ComputePipeline,
    row_f32: wgpu::ComputePipeline,
    row_bf16: wgpu::ComputePipeline,
    row_f16: wgpu::ComputePipeline,
    /// `gemm_f32`, `gemm_bf16`, `gemm_f16`.
    gemm: [wgpu::ComputePipeline; 3],
    /// `gemv_f32`, `gemv_bf16`, `gemv_f16`.
    gemv: [wgpu::ComputePipeline; 3],
    /// `gemvm_f32`, `gemvm_bf16`, `gemvm_f16`.
    gemvm: [wgpu::ComputePipeline; 3],
    /// `attn_f32`, `attn_bf16`, `attn_f16`.
    attn: [wgpu::ComputePipeline; 3],
    /// The tensor-core `bf16` GEMM (`wgsl/gemm_coop.wgsl`, `VK_KHR_cooperative_matrix`), where the
    /// adapter has 16 x 16 x 16 `f16` -> `f32` cooperative matrices and subgroups of exactly 32.
    coop: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 3])>,
    /// The served blocks' expansions to `bf16` (`wgsl/dq_kquant.wgsl`: `dq_kq4`, `dq_kq6`), on
    /// every adapter.
    dq: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 6])>,
    /// The `f16` tensor-core GEMM of the served prefill (`wgsl/gemm_h.wgsl`), with `coop`.
    gemm_h: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `gemm_h` with a `Q4_K` weight decoded in the kernel (`wgsl/gemm_hq4.wgsl`, the same bits as
    /// expanding it first), with `gemm_h`.
    gemm_hq4: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// The same with a served re-laid `Q6_K` weight.
    gemm_hq6: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `gemm_hq4` over up to three weights of one `a` in one launch.
    gemm_hq4_g: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// One token's product with served blocks (`wgsl/gemv_kquant.wgsl`: `gemv_kq4`, `gemv_kq6`),
    /// where subgroups are exactly 32.
    gemv_kq: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 2])>,
    /// The `Q4_K` one-token product with 16-byte loads (`wgsl/gemv_kq4v.wgsl`), with `gemv_kq`.
    gemv_kq4v: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// The `Q6_K` one-token product with 16-byte loads (`wgsl/gemv_kq6v.wgsl`), with `gemv_kq`.
    gemv_kq6v: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `gemv_kq6v` with its sums stored as `f32` ([`HEAD_F32_ON`], [`gemv_kq6_f32_source`]).
    gemv_kq6_f32: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// A decode step's gate, up and `SwiGLU` on `Q4_K` in one launch (`wgsl/gemv_kq4_swiglu.wgsl`),
    /// with `gemv_kq`.
    gemv_swiglu: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// Up to three `Q4_K` one-token products of one `x` in one launch (`wgsl/gemv_kq4_x3.wgsl`),
    /// with `gemv_kq`.
    gemv_x3: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// Greedy decoding's head screen for a served `Q6_K` head (`wgsl/head_screen.wgsl`: `prepare`,
    /// `screen`, `keep_exact`, `pick`), with `gemv_kq6v`.
    head_screen_pl: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 4])>,
    /// Fast mode's element-wise `SwiGLU` (`wgsl/swiglu.wgsl`, `swiglu_fwd_tc`'s arithmetic), on
    /// every adapter.
    swiglu_elem: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `gemv_x3` and `gemv_swiglu` with a decode norm folded in (`wgsl/rms_in.wgsl`), taken where
    /// [`RMS_FOLD_ON`].
    x3_rn: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    swiglu_rn: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// The norm held for the product after it ([`HeldRms`]).
    held_rms: Mutex<Option<HeldRms>>,
    /// The head product held for the argmax after it ([`HeldHead`]).
    held_head: Mutex<Option<HeldHead>>,
    /// The prepared screen ([`HeadScreen`]), for one head at a time.
    head_screen: Mutex<Option<HeadScreen>>,
    /// A split decode attention's partials met (`wgsl/attn_combine.wgsl`), on every adapter.
    attn_combine: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// A decode step's per-head norms and rope in one launch (`wgsl/rope_norm_at.wgsl`), where
    /// subgroups are exactly 32.
    rope_norm: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// Fast mode's `RMSNorm` forward (`wgsl/rms.wgsl`: a row a 256-lane workgroup, the row opcode's
    /// bits), on every adapter.
    rms: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `rms`'s bits with 16-byte loads and the butterfly in registers (`wgsl/rms4.wgsl`), for rows
    /// whose `cols % 8 == 0` where subgroups are exactly 32.
    rms4: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `rms4`'s bits for rows of at most 256 (`wgsl/rms_rows.wgsl`: a subgroup a row, eight rows a
    /// workgroup), with `rms4`.
    rms_rows: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `rms4` that also writes its output's `f16` twin ([`TWIN_ON`], [`rms4_twin_source`]).
    rms4_twin: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `swiglu` that also writes its output's `f16` twin ([`TWIN_ACT_ON`], [`swiglu_twin_source`]).
    swiglu_twin: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// The twin buffer the producers write, grown as needed, and the note on what it holds.
    twin_buf: Mutex<Option<wgpu::Buffer>>,
    twin_note: Mutex<Option<TwinNote>>,
    /// Counts what goes to the GPU ([`Self::pending`]): a few-token product's `f16` copy of `x` stands for the
    /// next one's while nothing else has been recorded ([`Self::few_half`]).
    recorded: std::sync::atomic::AtomicU64,
    few_half_buf: Mutex<Option<wgpu::Buffer>>,
    few_half_note: Mutex<Option<FewNote>>,
    /// The columns of the last product of each width of activations ([`Self::note_fed`]).
    fed: Mutex<Vec<(usize, usize)>>,
    /// Fast mode's cached decode attention (`wgsl/attn_dec.wgsl`), on every adapter.
    attn_dec: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `attn_dec` with a decode step's per-head norm and rope folded in (`wgsl/attn_dec_rn.wgsl`,
    /// `rope_norm_at`'s bits), where subgroups are exactly 32.
    attn_dec_rn: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `attn_dec` and `attn_dec_rn` meeting their partials in the same launch, their (query, kv
    /// head) counters, and the partials just met (`acc`, `out`), for the [`Device::attn_combine`]
    /// after.
    attn_dec_c: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `attn_dec` for a prompt (`past = 0`), writing each row's `lse` too.
    attn_pre: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// `attn_pre` tiled: scores (`wgsl/attn_pre_s.wgsl`) then the softmax and values
    /// (`wgsl/attn_pre_pv.wgsl`), the same bits, taken where [`ATTN_TILED_ON`].
    #[expect(clippy::type_complexity, reason = "two entries, each a layout and its pipeline")]
    attn_tiled: Option<(
        (wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1]),
        (wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1]),
    )>,
    attn_dec_rnc: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// A prompt's attention on the tensor cores (`wgsl/attn_flash.wgsl`, taken where
    /// [`ATTN_FLASH_ON`], on by default).
    attn_flash: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// [`Device::attn_flash`] with the queries in registers (`wgsl/attn_flash_qr.wgsl`, [`ATTN_QREG`]).
    attn_flash_qr: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// [`Device::attn_flash`] in one pass over the keys (`wgsl/attn_flash_one.wgsl`, [`ATTN_ONEPASS`]).
    attn_flash_one: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// [`Device::attn_flash_one`] with its fragments loaded from memory (`wgsl/attn_flash_dk.wgsl`,
    /// [`ATTN_DIRECT`]), and the launch that writes them (`wgsl/attn_kv_h.wgsl`).
    attn_flash_dk: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    attn_kv_h: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// [`Device::attn_kv_h`] 16 bytes a lane (`wgsl/attn_kv_h4.wgsl`, [`ATTN_KVH4`]).
    attn_kv_h4: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// [`Device::attn_flash_dk`] one subgroup a workgroup (`wgsl/attn_flash_sg.wgsl`, [`ATTN_SG1`]).
    attn_flash_sg: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// [`Device::attn_flash_sg`]'s variants ([`attn_sg_source`]), built on first use by flags.
    attn_sg_variants: Mutex<std::collections::HashMap<u32, (wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>>,
    /// [`Device::kv_store_half`]'s launch (`wgsl/kv_store_h.wgsl`).
    kv_store_h: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// What [`Device::kv_store_half`] last wrote into [`Device::attn_half`] (the keys' and values'
    /// buffers and `(tokens, kv_heads, d)`), taken by the next prompt attention whatever it is.
    attn_half_ready: Mutex<Option<HalfNote>>,
    /// [`GEMM_SPLITK`]'s and [`GEMM_SHORT`]'s product variants by [`GemmKind`], built on first use,
    /// the splits' reduce, and the partial sums' scratch (grown as needed).
    gemm_kinds: Mutex<std::collections::HashMap<GemmKind, WidePipeline>>,
    /// [`Device::lane_gemv`]'s kernels by label.
    lane_gemvs: Mutex<std::collections::HashMap<&'static str, WidePipeline>>,
    /// The lean tiles' kernels ([`tile`]), each built at its first use.
    tiles: Mutex<std::collections::HashMap<tile::Tile, WidePipeline>>,
    /// [`GEMM_WIDE`]'s unsplit kernels by their bit, each built at its first use; `None`: it did not
    /// build.
    gemm_wide: Mutex<std::collections::HashMap<u32, WidePipeline>>,
    splitk_reduce: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    split_part: Mutex<Option<wgpu::Buffer>>,
    /// [`COPY_V4_ON`]'s copy dispatch (`wgsl/copy_v4.wgsl`).
    copy_v4: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// The prompt's keys and values as `f16` for [`Device::attn_flash_dk`], grown as needed.
    attn_half: Mutex<Option<wgpu::Buffer>>,
    attn_cnt: wgpu::Buffer,
    combined: Mutex<Option<(wgpu::Buffer, wgpu::Buffer)>>,
    /// The norm-and-rope launch held for the next attention ([`HeldRopeNorm`]).
    held: Mutex<Option<HeldRopeNorm>>,
    /// A decode step's rope at its position, keys into their cache rows (`wgsl/rope_at.wgsl`), on
    /// every adapter.
    rope_at: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>,
    /// The first largest of a `bf16` row on the device (`wgsl/argmax.wgsl`), on every adapter.
    argmax: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 3])>,
    /// `argmax` over an `f32` row ([`argmax_f32_source`]).
    argmax_f32: Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 3])>,
    /// The two-pass argmax's 64 answers (`wgsl/argmax.wgsl`'s `part`), and whether it runs.
    argmax_part: (wgpu::Buffer, bool),
    /// One per slot, bound when a launch leaves that slot unused (the body does not index
    /// it). One per slot, not one shared: `wgpu` refuses a buffer bound both read-only and
    /// writable in the same dispatch.
    dummies: [wgpu::Buffer; 11],
    /// The row entry's launch words: a ring of [`RING_SLOTS`] slots `stride` bytes apart, bound
    /// with a dynamic offset, so every dispatch recorded into one submit reads its own words (one
    /// uniform rewritten before each submit made a dispatch a submit).
    ring: wgpu::Buffer,
    stride: u32,
    pending: Mutex<Pending>,
    /// Record dispatches and submit them together.
    batch: bool,
    /// Consecutive dispatches in one compute pass.
    one_pass: bool,
    /// Small host writes recorded as copies into the pending encoder.
    inline_writes: bool,
    /// Bytes of large uploads staged since the last submit that gave them back.
    staged_bytes: std::sync::atomic::AtomicUsize,
    /// Dispatches a submit holds before it goes, so the GPU runs one chunk while the next is
    /// recorded.
    chunk: u32,
    /// The one-token products on their own `gemv_*` entry.
    split_gemv: bool,
    /// The forward attention on its own `attn_*` entry.
    split_attn: bool,
    /// GPU timestamps per dispatch, where the adapter has them.
    gpu_time: Option<gpu_time::Timer>,
    /// Bind groups by layout and buffers ([`BindKey`]): a decode step binds the same buffers every
    /// token (the weights, and the scratch pool's buffers by exact length), and a new bind group
    /// was most of the host's allocations a dispatch (~50).
    bind_cache: Mutex<std::collections::HashMap<BindKey, wgpu::BindGroup>>,
    /// A validation error the device reported since the last submit (its uncaptured-error
    /// handler); the next submit or wait returns it as [`Error::Device`].
    failed: std::sync::Arc<Mutex<Option<String>>>,
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device").field("name", &self.name).finish_non_exhaustive()
    }
}

static DEVICE: OnceLock<Result<Device, Error>> = OnceLock::new();

/// Whether every loop of `source` ends by its own counter: ours step a counter by a constant (or a
/// nonzero workgroup count) to a bound far below `u32::MAX`, all but the `while` loops, which wait for
/// a bit of a value (`ieee.wgsl`, `rope_norm_at.wgsl`, `head_screen.wgsl`) and keep naga's guards.
fn loops_end(source: &str) -> bool {
    !source.lines().any(|l| l.trim_start().starts_with("while "))
}

/// `vec2<f16>(unpack2x16float(w))`, the one way WGSL has to name the two halves of a word, as the
/// `OpBitcast` it means (naga refuses `bitcast<vec2<f16>>`): the same values without two conversions.
/// Edits the conversion in place: no ids, types or code added.
fn half_bits(words: &mut [u32]) {
    const OP_EXT_INST: u32 = 12;
    const UNPACK_HALF_2X16: u32 = 62;
    const OP_F_CONVERT: u32 = 115;
    const OP_BITCAST: u32 = 124;
    let mut halves = std::collections::HashMap::new();
    let mut at = 5;
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xffff);
        if len == 0 || at + len > words.len() {
            return; // not SPIR-V as naga writes it: left alone, for the driver to judge
        }
        if op == OP_EXT_INST && len == 6 && words[at + 4] == UNPACK_HALF_2X16 {
            halves.insert(words[at + 2], words[at + 5]);
        } else if op == OP_F_CONVERT && len == 4
            && let Some(&w) = halves.get(&words[at + 3])
        {
            words[at] = 4 << 16 | OP_BITCAST;
            words[at + 3] = w;
        }
        at += len;
    }
}

/// `source`'s SPIR-V for [`Device::wgsl_pipelines_sg`]: naga's WGSL front end, validated with every
/// check but control-flow uniformity, written with the options wgpu-hal gives a Vulkan 1.3 device
/// (SPIR-V 1.6, index accesses restricted, buffer accesses unchecked as under robust buffer access,
/// native workgroup zeroing). Interleaved A/B on the 4060 against the same shader
/// through wgpu: level (10/20 rounds, z 0.00), so this path costs nothing of its own.
///
/// With `exact`, every float product, sum and difference is decorated `NoContraction`
/// ([`no_contraction`]): the driver may not fuse them into an FMA, so the module rounds each as the
/// Rust oracle and the row entries do.
/// Also each entry's workgroup size, in `entries`' order, for the passthrough's entry points.
///
/// Loops carry no guard counters where every one ends by its own ([`loops_end`]): the guards (and
/// the copies of the accumulators that came with them) were 119 of the 518 instructions a lane ran
/// for a chunk of the 64-row multiply, and 0.91 of its time. The results do not change.
fn wgsl_spirv(source: &str, entries: &[&str], exact: bool) -> Result<(Vec<u32>, Vec<[u32; 3]>), String> {
    use wgpu::naga::{self, back::spv, valid};
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let flags = valid::ValidationFlags::all() - valid::ValidationFlags::CONTROL_FLOW_UNIFORMITY;
    let info = valid::Validator::new(flags, valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    let mut sizes = Vec::with_capacity(entries.len());
    for name in entries {
        let Some(ep) = module.entry_points.iter().find(|ep| ep.name == *name) else {
            return Err(format!("no entry point {name}"));
        };
        sizes.push(ep.workgroup_size);
    }
    let options = spv::Options {
        lang_version: (1, 6),
        capabilities: None,
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            // A kernel of ours that proves its indices of shared memory in range says so in its first line.
            index: if source.starts_with("// @index-unchecked") {
                naga::proc::BoundsCheckPolicy::Unchecked
            } else {
                naga::proc::BoundsCheckPolicy::Restrict
            },
            buffer: naga::proc::BoundsCheckPolicy::Unchecked,
            image_load: naga::proc::BoundsCheckPolicy::Unchecked,
            binding_array: naga::proc::BoundsCheckPolicy::Unchecked,
        },
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::Native,
        force_loop_bounding: !loops_end(source),
        ..Default::default()
    };
    let mut words = spv::write_vec(&module, &info, &options, None).map_err(|e| e.to_string())?;
    half_bits(&mut words);
    if exact {
        no_contraction(&mut words)?;
    }
    Ok((words, sizes))
}

thread_local! {
    /// The pipeline cache of the device being built on this thread, set for the length of
    /// [`Device::new`] ([`PipelineCacheFile::open`] to [`PipelineCacheFile::save`]): every compute
    /// pipeline of that device is created through it, and no other device's ever is.
    static CACHE: std::cell::RefCell<Option<wgpu::PipelineCache>> = const { std::cell::RefCell::new(None) };
}

/// The device's pipelines kept between runs: the rust-gpu row entries took 146 of `Device::new`'s
/// 155 s on a warm driver cache.
struct PipelineCacheFile {
    path: std::path::PathBuf,
    loaded: usize,
}

impl PipelineCacheFile {
    fn for_adapter(info: &wgpu::AdapterInfo) -> Option<Self> {
        let key = wgpu::util::pipeline_cache_key(info)?;
        let dir = std::env::var_os("MYLODON_VK_CACHE_DIR").map(std::path::PathBuf::from).or_else(|| {
            let base = std::env::var_os("LOCALAPPDATA")
                .or_else(|| std::env::var_os("XDG_CACHE_HOME"))
                .map(std::path::PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".cache")))?;
            Some(base.join("mylodon").join("vk-cache"))
        })?;
        Some(Self { path: dir.join(key), loaded: 0 })
    }

    /// Reads the file (a missing or unreadable one is an empty cache) and makes it this thread's
    /// [`CACHE`].
    fn open(mut self, device: &wgpu::Device) -> Self {
        let data = std::fs::read(&self.path).ok();
        self.loaded = data.as_ref().map_or(0, Vec::len);
        // SAFETY: the data is what `PipelineCache::get_data` returned for a cache of this adapter's
        // `pipeline_cache_key` (the file is named by it and written only by `save`); wgpu checks
        // its own header and, with `fallback`, ignores data it cannot use (another wgpu version,
        // adapter or driver).
        let cache = unsafe {
            device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                label: Some("mylodon pipelines"),
                data: data.as_deref(),
                fallback: true,
            })
        };
        CACHE.set(Some(cache));
        self
    }

    /// Takes this thread's [`CACHE`] and writes its data beside the file, then over it (a
    /// failure leaves the old file and is only reported); unchanged in size, not written.
    fn save(self) {
        let Some(cache) = CACHE.take() else { return };
        let Some(data) = cache.get_data() else { return };
        if data.len() == self.loaded {
            return;
        }
        let temp = self.path.with_extension("temp");
        let written = self
            .path
            .parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&temp, &data))
            .and_then(|()| std::fs::rename(&temp, &self.path));
        match written {
            Ok(()) if false => eprintln!("vk startup: pipeline cache saved ({} bytes)", data.len()),
            Ok(()) => {}
            Err(e) => eprintln!("vk: pipeline cache not saved to {}: {e}", self.path.display()),
        }
    }
}

/// Decorates the result of every `OpFMul`, `OpFAdd` and `OpFSub` in a SPIR-V module
/// `NoContraction`, inserted at the end of the annotation section (before the first type
/// declaration). SPIR-V lets a driver contract `a · b ± c` into a fused multiply-add unless the
/// result says otherwise, and naga never says so: the same WGSL `a1 * c0 - a2 * s0` rounded once in
/// one shader and twice in another.
fn no_contraction(words: &mut Vec<u32>) -> Result<(), String> {
    const OP_DECORATE: u32 = 71;
    const NO_CONTRACTION: u32 = 42;
    const OP_FADD: u32 = 129;
    const OP_FSUB: u32 = 131;
    const OP_FMUL: u32 = 133;
    let mut ids = Vec::new();
    let mut first_type = None;
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if count == 0 || at + count > words.len() {
            return Err(format!("malformed SPIR-V at word {at}"));
        }
        // OpTypeVoid .. OpTypeForwardPointer, and the cooperative-matrix type: the annotations end.
        if first_type.is_none() && ((19..=39).contains(&op) || op == 4456) {
            first_type = Some(at);
        }
        if matches!(op, OP_FADD | OP_FSUB | OP_FMUL) {
            ids.push(words[at + 2]);
        }
        at += count;
    }
    let at = first_type.ok_or("no type declarations")?;
    let decorations: Vec<u32> = ids.iter().flat_map(|&id| [(3 << 16) | OP_DECORATE, id, NO_CONTRACTION]).collect();
    words.splice(at..at, decorations);
    Ok(())
}

/// How [`Device::wgsl_pipelines_as`] builds a module.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Spirv {
    /// WGSL through wgpu (naga with every check).
    Wgpu,
    /// Naga without the workgroup-uniformity check, SPIR-V passed through ([`wgsl_spirv`]).
    SubgroupUniform,
    /// As `SubgroupUniform`, every float product, sum and difference `NoContraction`.
    Exact,
}

fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

impl Device {
    /// Open the first Vulkan adapter, create the device with passthrough shaders and subgroup
    /// operations, and build the pipelines from [`SPIRV`].
    ///
    /// # Errors
    /// [`Error::Device`] if there is no Vulkan adapter, or it lacks `PASSTHROUGH_SHADERS` /
    /// `SUBGROUP`, or the module is rejected (see [`last_vulkan_error`]).
    #[expect(clippy::too_many_lines, reason = "device bring-up is one sequence: instance, adapter, pipelines")]
    pub fn new() -> Result<Self, Error> {
        // No cache from a construction on this thread that failed part-way.
        CACHE.set(None);
        let adapter = card::adapter()?;
        let info = adapter.get_info();
        let name = format!("{} ({:?}, {})", info.name, info.backend, info.driver_info);
        let mut required = card::NEEDS;
        if !adapter.features().contains(required) {
            return Err(dev(&format!("{name}: missing {:?}", required.difference(adapter.features()))));
        }
        let want_coop = card::has_coop(&adapter);
        let experimental = if want_coop {
            required |= card::COOP;
            // SAFETY: the one experimental feature turned on is the cooperative-matrix extension,
            // used only by `wgsl/gemm_coop.wgsl` (validated by naga when its module is created, and
            // dropped with a recorded error if it is refused).
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };
        // A pipeline cache kept on disk ([`PipelineCacheFile`]) where the adapter has one.
        let cache_file = PipelineCacheFile::for_adapter(&info)
            .filter(|_| adapter.features().contains(wgpu::Features::PIPELINE_CACHE));
        if cache_file.is_some() {
            required |= wgpu::Features::PIPELINE_CACHE;
        }
        let gpu_every: Option<u64> = None;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mylodon"),
            required_features: required,
            required_limits: adapter.limits(),
            experimental_features: experimental,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| dev(&format!("{name}: request_device: {e}")))?;
        let cache_file = cache_file.map(|file| file.open(&device));

        let words: Vec<u32> = SPIRV.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        // SAFETY: the module is compiled ahead of time from our own kernel bodies, validated by
        // rust-gpu's `spirv-val` at build time; the entry point named here exists with a (32, 1, 1)
        // workgroup (spirv/src/lib.rs).
        let module = unsafe {
            device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                label: Some("mylodon_spirv"),
                entry_points: Cow::Borrowed(&[
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(RMS_NORM_FORWARD_F32),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint { name: Cow::Borrowed(ROW_F32), workgroup_size: (LANES, 1, 1) },
                    wgpu::PassthroughShaderEntryPoint { name: Cow::Borrowed(ROW_BF16), workgroup_size: (LANES, 1, 1) },
                    wgpu::PassthroughShaderEntryPoint { name: Cow::Borrowed(ROW_F16), workgroup_size: (LANES, 1, 1) },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMM_ENTRIES[0]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMM_ENTRIES[1]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMM_ENTRIES[2]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMV_ENTRIES[0]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMV_ENTRIES[1]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMV_ENTRIES[2]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMVM_ENTRIES[0]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMVM_ENTRIES[1]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(GEMVM_ENTRIES[2]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(ATTN_ENTRIES[0]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(ATTN_ENTRIES[1]),
                        workgroup_size: (LANES, 1, 1),
                    },
                    wgpu::PassthroughShaderEntryPoint {
                        name: Cow::Borrowed(ATTN_ENTRIES[2]),
                        workgroup_size: (LANES, 1, 1),
                    },
                ]),
                spirv: Some(Cow::Owned(words)),
                dxil: None,
                hlsl: None,
                metallib: None,
                msl: None,
                glsl: None,
                wgsl: None,
            })
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rms_norm"),
            entries: &[
                storage(0, true),
                storage(1, true),
                storage(2, false),
                storage(3, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rms_norm"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let rms_norm_f32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(RMS_NORM_FORWARD_F32),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some(RMS_NORM_FORWARD_F32),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: CACHE.with_borrow(Option::clone).as_ref(),
        });
        let row_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..11u32)
            .map(|binding| storage(binding, matches!(binding, 0 | 1 | 2 | 6 | 7 | 10)))
            .chain(core::iter::once(wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: core::num::NonZeroU64::new(32),
                },
                count: None,
            }))
            .collect();
        let row_layout = device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("row"), entries: &row_entries });
        let row_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("row"),
            bind_group_layouts: &[Some(&row_layout)],
            immediate_size: 0,
        });
        let row_f32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ROW_F32),
            layout: Some(&row_pipeline_layout),
            module: &module,
            entry_point: Some(ROW_F32),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: CACHE.with_borrow(Option::clone).as_ref(),
        });
        let row_f16 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ROW_F16),
            layout: Some(&row_pipeline_layout),
            module: &module,
            entry_point: Some(ROW_F16),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: CACHE.with_borrow(Option::clone).as_ref(),
        });
        let row_bf16 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(ROW_BF16),
            layout: Some(&row_pipeline_layout),
            module: &module,
            entry_point: Some(ROW_BF16),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: CACHE.with_borrow(Option::clone).as_ref(),
        });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&row_pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: CACHE.with_borrow(Option::clone).as_ref(),
            })
        };
        let gemm = GEMM_ENTRIES.map(pipeline);
        let gemv = GEMV_ENTRIES.map(pipeline);
        let gemvm = GEMVM_ENTRIES.map(pipeline);
        let attn = ATTN_ENTRIES.map(pipeline);
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(dev(&format!("{name}: pipeline: {e}")));
        }
        let coop = if want_coop { Self::coop_pipeline(&device) } else { None };
        let gemm_h = if want_coop {
            Self::wgsl_pipelines(&device, "gemm_h", include_str!("wgsl/gemm_h.wgsl"), &[true, true, false], ["main"])
        } else {
            None
        };
        // The fused GEMMs branch on their 32-lane subgroup ([`Device::wgsl_pipelines_sg`]): uniform on
        // a hardware subgroup of at most 32 lanes, not on a wider one.
        let sg_fits = info.subgroup_max_size <= 32;
        let gemm_hq4 = if gemm_h.is_some() && sg_fits {
            Self::wgsl_pipelines_sg(&device, "gemm_hq4", include_str!("wgsl/gemm_hq4.wgsl"), &[true, true, false], ["main"])
        } else {
            None
        };
        let gemm_hq6 = if gemm_h.is_some() && sg_fits {
            Self::wgsl_pipelines_sg(&device, "gemm_hq6", include_str!("wgsl/gemm_hq6.wgsl"), &[true, true, false], ["main"])
        } else {
            None
        };
        let gemm_hq4_g = if gemm_hq4.is_some() {
            Self::wgsl_pipelines_sg(
                &device,
                "gemm_hq4_g",
                include_str!("wgsl/gemm_hq4_g.wgsl"),
                &[true, true, true, true, false, false, false],
                ["main"],
            )
        } else {
            None
        };
        let dq = { Self::dq_pipeline(&device) };
        let gemv_kq = if info.subgroup_min_size == 32
            && info.subgroup_max_size == 32
        {
            let source = concat!(include_str!("wgsl/gemv_kquant.wgsl"), "\n", include_str!("wgsl/kquant.wgsl"));
            Self::wgsl_pipelines(&device, "gemv_kquant", source, &[true, true, false], ["gemv_kq4", "gemv_kq6"])
        } else {
            None
        };
        let gemv_kq4v = if gemv_kq.is_some() {
            Self::wgsl_pipelines(
                &device,
                "gemv_kq4v",
                include_str!("wgsl/gemv_kq4v.wgsl"),
                &[true, true, false],
                ["main"],
            )
        } else {
            None
        };
        let gemv_kq6v = if gemv_kq.is_some() {
            Self::wgsl_pipelines(
                &device,
                "gemv_kq6v",
                include_str!("wgsl/gemv_kq6v.wgsl"),
                &[true, true, false],
                ["main"],
            )
        } else {
            None
        };
        let gemv_kq6_f32 = match (&gemv_kq6v, gemv_kq6_f32_source()) {
            (Some(_), Some(source)) => Self::wgsl_pipelines_as(
                &device,
                "gemv_kq6_f32",
                Cow::Owned(source),
                &[true, true, false],
                ["main"],
                Spirv::Wgpu,
            ),
            _ => None,
        };
        let gemv_swiglu = if gemv_kq.is_some() {
            Self::wgsl_pipelines(
                &device,
                "gemv_kq4_swiglu",
                include_str!("wgsl/gemv_kq4_swiglu.wgsl"),
                &[true, true, true, false],
                ["main"],
            )
        } else {
            None
        };
        let swiglu_elem = {
            Self::wgsl_pipelines(&device, "swiglu", include_str!("wgsl/swiglu.wgsl"), &[true, true, false], ["main"])
        };
        let fold = gemv_kq.is_some();
        let x3_rn = rn_variant(
            include_str!("wgsl/gemv_kq4_x3.wgsl"),
            "@group(0) @binding(7) var<uniform> p: P;",
            "@group(0) @binding(7) var<storage, read> rn_res: array<vec4<u32>>;\n\
             @group(0) @binding(8) var<storage, read> rn_w: array<vec4<u32>>;\n\
             @group(0) @binding(9) var<storage, read_write> rn_xo: array<vec4<u32>>;\n\
             @group(0) @binding(10) var<storage, read_write> rn_yo: array<vec4<u32>>;\n\
             @group(0) @binding(11) var<storage, read_write> rn_rstd: array<f32>;\n\
             @group(0) @binding(12) var<uniform> p: P;",
            "rms_in(t, 128u, p.k, bitcast<f32>(p.p7), wg.x == 0u && wg.y == 0u);",
        )
        .filter(|_| fold)
        .and_then(|source| {
            Self::wgsl_pipelines(
                &device,
                "gemv_kq4_x3_rn",
                source,
                &[true, true, true, true, false, false, false, true, true, false, false, false],
                ["main"],
            )
        });
        let swiglu_rn = rn_variant(
            include_str!("wgsl/gemv_kq4_swiglu.wgsl"),
            "@group(0) @binding(4) var<uniform> p: P;",
            "@group(0) @binding(4) var<storage, read> rn_res: array<vec4<u32>>;\n\
             @group(0) @binding(5) var<storage, read> rn_w: array<vec4<u32>>;\n\
             @group(0) @binding(6) var<storage, read_write> rn_xo: array<vec4<u32>>;\n\
             @group(0) @binding(7) var<storage, read_write> rn_yo: array<vec4<u32>>;\n\
             @group(0) @binding(8) var<storage, read_write> rn_rstd: array<f32>;\n\
             @group(0) @binding(9) var<uniform> p: P;",
            "rms_in(t, 128u, p.k, bitcast<f32>(p.p2), wg.x == 0u);",
        )
        .filter(|_| fold)
        .and_then(|source| {
            Self::wgsl_pipelines(
                &device,
                "gemv_kq4_swiglu_rn",
                source,
                &[true, true, true, false, true, true, false, false, false],
                ["main"],
            )
        });
        let head_screen_pl = if gemv_kq6v.is_some() {
            Self::wgsl_pipelines(
                &device,
                "head_screen",
                include_str!("wgsl/head_screen.wgsl"),
                &[true, true, false, false, false, false, false, false],
                ["prepare", "screen", "keep_exact", "pick"],
            )
        } else {
            None
        };
        let gemv_x3 = if gemv_kq.is_some() {
            Self::wgsl_pipelines(
                &device,
                "gemv_kq4_x3",
                include_str!("wgsl/gemv_kq4_x3.wgsl"),
                &[true, true, true, true, false, false, false],
                ["main"],
            )
        } else {
            None
        };
        let attn_combine = {
            Self::wgsl_pipelines(
                &device,
                "attn_combine",
                include_str!("wgsl/attn_combine.wgsl"),
                &[true, true, false],
                ["main"],
            )
        };
        let rope_norm = if gemv_kq.is_some() {
            Self::wgsl_pipelines_exact(
                &device,
                "rope_norm_at",
                include_str!("wgsl/rope_norm_at.wgsl"),
                &[true, true, true, true, true, true, false, false],
                ["main"],
            )
        } else {
            None
        };
        let rms = {
            Self::wgsl_pipelines(
                &device,
                "rms",
                concat!(include_str!("wgsl/rms.wgsl"), "\n", include_str!("wgsl/ieee.wgsl")),
                &[true, true, true, false, false, false],
                ["main"],
            )
        };
        let rms4 = if rms.is_some() && gemv_kq.is_some() {
            Self::wgsl_pipelines(
                &device,
                "rms4",
                concat!(include_str!("wgsl/rms4.wgsl"), "\n", include_str!("wgsl/ieee.wgsl")),
                &[true, true, true, false, false, false],
                ["main"],
            )
        } else {
            None
        };
        let rms4_twin = match (&rms4, rms4_twin_source()) {
            (Some(_), Some(source)) if want_coop => Self::wgsl_pipelines_as(
                &device,
                "rms4_twin",
                Cow::Owned(source),
                &[true, true, true, false, false, false, false],
                ["main"],
                Spirv::Wgpu,
            ),
            _ => None,
        };
        let swiglu_twin = match (&swiglu_elem, swiglu_twin_source()) {
            (Some(_), Some(source)) if want_coop => Self::wgsl_pipelines_as(
                &device,
                "swiglu_twin",
                Cow::Owned(source),
                &[true, true, false, false],
                ["main"],
                Spirv::Wgpu,
            ),
            _ => None,
        };
        let rms_rows = if rms4.is_some() {
            Self::wgsl_pipelines(
                &device,
                "rms_rows",
                concat!(include_str!("wgsl/rms_rows.wgsl"), "\n", include_str!("wgsl/ieee.wgsl")),
                &[true, true, true, false, false, false],
                ["main"],
            )
        } else {
            None
        };
        let attn_dec = {
            // Step 3 on subgroups where they are exactly 32.
            let sg = info.subgroup_min_size == 32
                && info.subgroup_max_size == 32;
            let source = if sg {
                concat!(
                    include_str!("wgsl/attn_dec.wgsl"),
                    "\n",
                    include_str!("wgsl/attn_dec_q.wgsl"),
                    "\n",
                    include_str!("wgsl/attn_dec_sg.wgsl")
                )
            } else {
                concat!(
                    include_str!("wgsl/attn_dec.wgsl"),
                    "\n",
                    include_str!("wgsl/attn_dec_q.wgsl"),
                    "\n",
                    include_str!("wgsl/attn_dec_any.wgsl")
                )
            };
            Self::wgsl_pipelines(&device, "attn_dec", source, &[true, true, true, false, false, false], ["main"])
        };
        // The norm and rope folded into the attention: subgroups of 32, the norm-and-rope entry.
        let attn_dec_rn = if attn_dec.is_some()
            && rope_norm.is_some()
            && info.subgroup_min_size == 32
            && info.subgroup_max_size == 32
        {
            let source = concat!(
                include_str!("wgsl/attn_dec.wgsl"),
                "\n",
                include_str!("wgsl/attn_dec_rn.wgsl"),
                "\n",
                include_str!("wgsl/attn_dec_sg.wgsl"),
                "\n",
                include_str!("wgsl/ieee.wgsl")
            );
            // `q0`, `k` (written: the step's key), `v`, `out`, `acc`, `ml`, `k0`, `qn`, `kn`, `cos`, `sin`.
            let storages = [true, false, true, false, false, false, true, true, true, true, true];
            Self::wgsl_pipelines(&device, "attn_dec_rn", source, &storages, ["main"])
        } else {
            None
        };
        // The partials met in the attention's own launch (`wgsl/attn_dec_cmb.wgsl`).
        let cmb = true;
        let sg_tail = if info.subgroup_min_size == 32
            && info.subgroup_max_size == 32
        {
            include_str!("wgsl/attn_dec_sg.wgsl")
        } else {
            include_str!("wgsl/attn_dec_any.wgsl")
        };
        let attn_dec_c = if cmb && attn_dec.is_some() {
            cmb_variant(
                include_str!("wgsl/attn_dec.wgsl"),
                include_str!("wgsl/attn_dec_q.wgsl"),
                "@group(0) @binding(6) var<uniform> pr: P;",
                6,
                &[sg_tail],
            )
            .and_then(|source| {
                Self::wgsl_pipelines(
                    &device,
                    "attn_dec_c",
                    source,
                    &[true, true, true, false, false, false, false],
                    ["main"],
                )
            })
        } else {
            None
        };
        let attn_dec_rnc = if cmb && attn_dec_rn.is_some() {
            cmb_variant(
                include_str!("wgsl/attn_dec.wgsl"),
                include_str!("wgsl/attn_dec_rn.wgsl"),
                "@group(0) @binding(11) var<uniform> pr: P;",
                11,
                &[include_str!("wgsl/attn_dec_sg.wgsl"), include_str!("wgsl/ieee.wgsl")],
            )
            .and_then(|source| {
                let storages = [true, false, true, false, false, false, true, true, true, true, true, false];
                Self::wgsl_pipelines(&device, "attn_dec_rnc", source, &storages, ["main"])
            })
        } else {
            None
        };
        let attn_pre = if attn_dec.is_some() {
            lse_variant(include_str!("wgsl/attn_dec.wgsl"), &[include_str!("wgsl/attn_dec_q.wgsl"), sg_tail])
                .and_then(|source| {
                    Self::wgsl_pipelines(&device, "attn_pre", source, &[true, true, true, false, false, false], ["main"])
                })
        } else {
            None
        };
        let attn_tiled = if attn_pre.is_some()
            && info.subgroup_min_size == 32
            && info.subgroup_max_size == 32
        {
            let scores =
                Self::wgsl_pipelines(&device, "attn_pre_s", include_str!("wgsl/attn_pre_s.wgsl"), &[true, true, false], ["main"]);
            let values = Self::wgsl_pipelines(
                &device,
                "attn_pre_pv",
                include_str!("wgsl/attn_pre_pv.wgsl"),
                &[true, true, false, false],
                ["main"],
            );
            scores.zip(values)
        } else {
            None
        };
        let attn_flash = if gemm_h.is_some() && info.subgroup_min_size == 32 && info.subgroup_max_size == 32 {
            Self::wgsl_pipelines(
                &device,
                "attn_flash",
                include_str!("wgsl/attn_flash.wgsl"),
                &[true, true, true, false, false],
                ["main"],
            )
        } else {
            None
        };
        let attn_flash_qr = if attn_flash.is_some() {
            Self::wgsl_pipelines(
                &device,
                "attn_flash_qr",
                include_str!("wgsl/attn_flash_qr.wgsl"),
                &[true, true, true, false, false],
                ["main"],
            )
        } else {
            None
        };
        // Its branch on the moved flags (shared memory, read after a barrier) is uniform, which
        // naga cannot prove: built without its uniformity check.
        let attn_flash_one = if attn_flash.is_some() {
            Self::wgsl_pipelines_as(
                &device,
                "attn_flash_one",
                Cow::Borrowed(include_str!("wgsl/attn_flash_one.wgsl")),
                &[true, true, true, false, false],
                ["main"],
                Spirv::SubgroupUniform,
            )
        } else {
            None
        };
        let attn_flash_dk = if attn_flash_one.is_some() {
            Self::wgsl_pipelines_as(
                &device,
                "attn_flash_dk",
                Cow::Borrowed(include_str!("wgsl/attn_flash_dk.wgsl")),
                &[true, true, false, false],
                ["main"],
                Spirv::SubgroupUniform,
            )
        } else {
            None
        };
        let attn_flash_sg = if attn_flash_dk.is_some() {
            Self::wgsl_pipelines_as(
                &device,
                "attn_flash_sg",
                Cow::Borrowed(include_str!("wgsl/attn_flash_sg.wgsl")),
                &[true, true, false, false],
                ["main"],
                Spirv::SubgroupUniform,
            )
        } else {
            None
        };
        let attn_kv_h4 = if attn_flash_dk.is_some() {
            Self::wgsl_pipelines(
                &device,
                "attn_kv_h4",
                include_str!("wgsl/attn_kv_h4.wgsl"),
                &[true, true, false],
                ["main"],
            )
        } else {
            None
        };
        let splitk_reduce = if want_coop {
            Self::wgsl_pipelines(
                &device,
                "splitk_reduce",
                include_str!("wgsl/splitk_reduce.wgsl"),
                &[true, false],
                ["main"],
            )
        } else {
            None
        };
        let kv_store_h = if attn_flash_dk.is_some() {
            Self::wgsl_pipelines(
                &device,
                "kv_store_h",
                include_str!("wgsl/kv_store_h.wgsl"),
                &[true, true, false, false, false],
                ["main"],
            )
        } else {
            None
        };
        let copy_v4 =
            Self::wgsl_pipelines(&device, "copy_v4", include_str!("wgsl/copy_v4.wgsl"), &[true, false], ["main"]);
        let attn_kv_h = if attn_flash_dk.is_some() {
            Self::wgsl_pipelines(
                &device,
                "attn_kv_h",
                include_str!("wgsl/attn_kv_h.wgsl"),
                &[true, true, false],
                ["main"],
            )
        } else {
            None
        };
        // Zeroed at creation; each launch's last workgroup clears what it counted.
        let attn_cnt = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("attention part counters"),
            size: (ATTN_CMB_COUNTERS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let rope_at = {
            Self::wgsl_pipelines(
                &device,
                "rope_at",
                include_str!("wgsl/rope_at.wgsl"),
                &[true, true, true, true, false, false],
                ["main"],
            )
        };
        let argmax = {
            Self::wgsl_pipelines(
                &device,
                "argmax",
                include_str!("wgsl/argmax.wgsl"),
                &[true, false, false],
                ["main", "main_part", "main_final"],
            )
        };
        let argmax_f32 = match (&argmax, argmax_f32_source()) {
            (Some(_), Some(source)) => Self::wgsl_pipelines_as(
                &device,
                "argmax_f32",
                Cow::Owned(source),
                &[true, false, false],
                ["main", "main_part", "main_final"],
                Spirv::Wgpu,
            ),
            _ => None,
        };
        let argmax_part = (
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("argmax answers"),
                size: 64 * 8,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            true,
        );
        let dummies = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("unused slot"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });
        let stride = device.limits().min_uniform_buffer_offset_alignment.max(32);
        let ring = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("row params ring"),
            size: u64::from(stride) * u64::from(RING_SLOTS),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gpu_time = gpu_every.map(|every| {
            let bytes = u64::from(gpu_time::QUERIES) * 8;
            gpu_time::Timer {
                set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu_time"),
                    ty: wgpu::QueryType::Timestamp,
                    count: gpu_time::QUERIES,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu_time resolve"),
                    size: bytes,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                staging: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu_time staging"),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                period: f64::from(queue.get_timestamp_period()),
                every,
                window: Mutex::new(gpu_time::Window::default()),
            }
        });
        let failed = std::sync::Arc::new(Mutex::new(None::<String>));
        let sink = std::sync::Arc::clone(&failed);
        device.on_uncaptured_error(std::sync::Arc::new(move |e: wgpu::Error| {
            let text = e.to_string();
            if let Ok(mut g) = LAST_VULKAN_ERROR.lock() {
                *g = Some(text.clone());
            }
            if let Ok(mut g) = sink.lock() {
                g.get_or_insert(text);
            }
        }));
        if let Some(file) = cache_file {
            file.save();
        }
        Ok(Self {
            adapter,
            handle: device,
            queue,
            name,
            layout,
            row_layout,
            rms_norm_f32,
            row_f32,
            row_bf16,
            row_f16,
            gemm,
            gemv,
            gemvm,
            attn,
            coop,
            dq,
            gemm_h,
            gemm_hq4,
            gemm_hq6,
            gemm_hq4_g,
            gemv_kq,
            gemv_kq4v,
            gemv_kq6v,
            gemv_kq6_f32,
            gemv_swiglu,
            gemv_x3,
            head_screen_pl,
            swiglu_elem,
            x3_rn,
            swiglu_rn,
            held_rms: Mutex::new(None),
            held_head: Mutex::new(None),
            head_screen: Mutex::new(None),
            attn_combine,
            rope_norm,
            rms,
            rms4,
            rms_rows,
            rms4_twin,
            swiglu_twin,
            twin_buf: Mutex::new(None),
            twin_note: Mutex::new(None),
            recorded: std::sync::atomic::AtomicU64::new(0),
            few_half_buf: Mutex::new(None),
            few_half_note: Mutex::new(None),
            fed: Mutex::new(Vec::new()),
            attn_dec,
            attn_dec_rn,
            attn_dec_c,
            attn_pre,
            attn_tiled,
            attn_dec_rnc,
            attn_flash,
            attn_flash_qr,
            attn_flash_one,
            attn_flash_dk,
            attn_kv_h,
            attn_kv_h4,
            attn_flash_sg,
            attn_sg_variants: Mutex::new(std::collections::HashMap::new()),
            kv_store_h,
            attn_half_ready: Mutex::new(None),
            gemm_kinds: Mutex::new(std::collections::HashMap::new()),
            lane_gemvs: Mutex::new(std::collections::HashMap::new()),
            tiles: Mutex::new(std::collections::HashMap::new()),
            gemm_wide: Mutex::new(std::collections::HashMap::new()),
            splitk_reduce,
            split_part: Mutex::new(None),
            copy_v4,
            attn_half: Mutex::new(None),
            attn_cnt,
            combined: Mutex::new(None),
            held: Mutex::new(None),
            rope_at,
            argmax,
            argmax_f32,
            argmax_part,
            dummies,
            ring,
            stride,
            pending: Mutex::new(Pending::default()),
            batch: true,
            one_pass: true,
            inline_writes: true,
            staged_bytes: std::sync::atomic::AtomicUsize::new(0),
            chunk: 64,
            split_gemv: true,
            split_attn: true,
            gpu_time,
            bind_cache: Mutex::new(std::collections::HashMap::new()),
            failed,
        })
    }

    /// The process-wide handle, opened once.
    ///
    /// # Errors
    /// As [`Device::new`]; the failure is cached.
    pub fn open() -> Result<&'static Device, Error> {
        DEVICE.get_or_init(Self::new).as_ref().map_err(|&e| e)
    }

    /// The card's memory now; `None` where the driver cannot be asked.
    #[must_use]
    pub fn memory(&self) -> Option<Memory> {
        card::memory(&self.adapter)
    }

    /// Adapter name, backend and driver, as `wgpu` reports them.
    #[must_use]
    pub fn name(&self) -> String {
        self.name.clone()
    }

    /// A WGSL module's layout (read-only or writable storage at `storages`, then the launch words'
    /// ring at the next binding) and a pipeline for each of `entries`; `None` (the error recorded
    /// for [`last_vulkan_error`]) if naga or the driver refuses them, so the row entry stays the
    /// path.
    fn wgsl_pipelines<const N: usize>(
        device: &wgpu::Device,
        label: &str,
        source: &'static str,
        storages: &[bool],
        entries: [&str; N],
    ) -> Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; N])> {
        Self::wgsl_pipelines_as(device, label, Cow::Borrowed(source), storages, entries, Spirv::Wgpu)
    }

    /// [`Device::wgsl_pipelines`] with every float product, sum and difference uncontracted
    /// ([`no_contraction`]), the module handed to the driver as SPIR-V: for kernels whose bits must
    /// be the row entries' (`rope_norm_at`).
    fn wgsl_pipelines_exact<const N: usize>(
        device: &wgpu::Device,
        label: &str,
        source: &'static str,
        storages: &[bool],
        entries: [&str; N],
    ) -> Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; N])> {
        let how = { Spirv::Exact };
        Self::wgsl_pipelines_as(device, label, Cow::Borrowed(source), storages, entries, how)
    }

    /// [`Device::wgsl_pipelines`] for a shader that branches around its cooperative-matrix ops on
    /// the subgroup (`gemm_hq4`, `gemm_hq6`, `gemm_hq4_g`: a subgroup whose rows are all padding
    /// skips its products). `SPV_KHR_cooperative_matrix` asks for subgroup-uniform control flow,
    /// which such a branch is; naga can only prove workgroup-uniform, so the module is validated
    /// here with every check but that one ([`wgsl_spirv`]) and handed to the driver as SPIR-V.
    fn wgsl_pipelines_sg<const N: usize>(
        device: &wgpu::Device,
        label: &str,
        source: &'static str,
        storages: &[bool],
        entries: [&str; N],
    ) -> Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; N])> {
        Self::wgsl_pipelines_as(device, label, Cow::Borrowed(source), storages, entries, Spirv::SubgroupUniform)
    }

    fn wgsl_pipelines_as<const N: usize>(
        device: &wgpu::Device,
        label: &str,
        source: Cow<'static, str>,
        storages: &[bool],
        entries: [&str; N],
        how: Spirv,
    ) -> Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; N])> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let unguarded = false;
        let module = if how == Spirv::Wgpu {
            let shader =
                wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source) };
            if unguarded {
                let checks = wgpu::ShaderRuntimeChecks { force_loop_bounding: false, ..Default::default() };
                // SAFETY: our own WGSL, validated by naga; every other run-time check stays on, and
                // each of its loops ends by its own counter ([`loops_end`]).
                unsafe { device.create_shader_module_trusted(shader, checks) }
            } else {
                device.create_shader_module(shader)
            }
        } else {
            let how = { how };
            let (words, sizes) = match wgsl_spirv(&source, &entries, how == Spirv::Exact) {
                Ok(words) => words,
                Err(e) => {
                    drop(pollster::block_on(scope.pop()));
                    // As below: a kernel of ours that naga refuses is said, not hidden.
                    eprintln!("vulkan: {label} did not build; running without it: {e}");
                    let _ = dev(&format!("{label}: {e}"));
                    return None;
                }
            };
            let points: Vec<wgpu::PassthroughShaderEntryPoint<'_>> = entries
                .iter()
                .zip(&sizes)
                .map(|(&name, &[x, y, z])| wgpu::PassthroughShaderEntryPoint {
                    name: Cow::Borrowed(name),
                    workgroup_size: (x, y, z),
                })
                .collect();
            // SAFETY: the words are naga's SPIR-V of our own WGSL, validated by naga with every
            // check but workgroup-uniform control flow (the branches it would refuse are
            // subgroup-uniform, as SPV_KHR_cooperative_matrix requires), written with wgpu-hal's
            // Vulkan options and index accesses restricted, but for the lean tiles, whose indices
            // are proved in range where they are written ([`tile::Tile::source`]); the entries
            // named here exist. `Spirv::Exact` only adds `NoContraction` decorations on existing
            // results (no new ids or code).
            unsafe {
                device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
                    label: Some(label),
                    entry_points: Cow::Owned(points),
                    spirv: Some(Cow::Owned(words)),
                    ..Default::default()
                })
            }
        };
        let ring = u32::try_from(storages.len()).ok()?;
        let bindings: Vec<wgpu::BindGroupLayoutEntry> = (0u32..)
            .zip(storages)
            .map(|(binding, &read_only)| storage(binding, read_only))
            .chain(core::iter::once(wgpu::BindGroupLayoutEntry {
                binding: ring,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: core::num::NonZeroU64::new(32),
                },
                count: None,
            }))
            .collect();
        let layout = device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries: &bindings });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipelines = entries.map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: CACHE.with_borrow(Option::clone).as_ref(),
            })
        });
        match pollster::block_on(scope.pop()) {
            Some(e) => {
                // Our own WGSL, tried only where the device has what it needs: a refusal is a bug in
                // it, and the device silently runs without it. Say so (a kernel that never built
                // passed its tests by skipping, and its A/B measured nothing).
                eprintln!("vulkan: {label} did not build; running without it: {e}");
                let _ = dev(&format!("{label}: {e}"));
                None
            }
            None => Some((layout, pipelines)),
        }
    }

    /// The tensor-core GEMM's pipelines (`wgsl/gemm_coop.wgsl` with the shared decoders): `b` as
    /// `bf16` words, as `Q4_K` blocks, as re-laid `Q6_K` blocks.
    fn coop_pipeline(device: &wgpu::Device) -> Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 3])> {
        let source = concat!(include_str!("wgsl/gemm_coop.wgsl"), "\n", include_str!("wgsl/kquant.wgsl"));
        Self::wgsl_pipelines(device, "gemm_coop", source, &[true, true, false], ["main", "main_kq4", "main_kq6"])
    }

    /// The served blocks' expansions (`wgsl/dq_kquant.wgsl` with the shared decoders).
    fn dq_pipeline(device: &wgpu::Device) -> Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 6])> {
        let source = concat!(include_str!("wgsl/dq_kquant.wgsl"), "\n", include_str!("wgsl/kquant.wgsl"));
        Self::wgsl_pipelines(
            device,
            "dq_kquant",
            source,
            &[true, false],
            ["dq_kq4", "dq_kq6", "dq_kq4_h", "dq_kq6_h", "to_h", "to_h_tiles"],
        )
    }
    /// Whether this device has the tensor-core GEMM ([`Device::gemm_coop`]).
    #[must_use]
    pub fn has_coop(&self) -> bool {
        self.coop.is_some()
    }

    /// Tensor-core `c = r(alpha · a · bᵀ)`, or `r(alpha · a · bᵀ + c)` with `accumulate`: `a`
    /// `[m, k]` and `c` `[m, n]` `bf16` buffers holding at least those extents; `b` the `[n, k]`
    /// weight as `kind` says: [`CoopB::Bf16`] words, or a served tensor's blocks read in place
    /// ([`CoopB::Kq4`], [`CoopB::Kq6`]: `k % 256 == 0`, each weight the `bf16` the expansion
    /// writes, so the product is the expanded weight's bit for bit). `Ok(false)`, having
    /// recorded nothing, when the device has no such GEMM or the shape is not whole words (`n` or
    /// `k` odd).
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    #[expect(clippy::too_many_arguments, reason = "a GEMM, its alpha, its accumulate and the weight's kind")]
    pub fn gemm_coop(
        &self,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        accumulate: bool,
        a: &wgpu::Buffer,
        (b, kind): (&wgpu::Buffer, CoopB),
        c: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.coop else { return Ok(false) };
        if m == 0 || n == 0 || k == 0 || !n.is_multiple_of(2) || !k.is_multiple_of(2) {
            return Ok(false);
        }
        if kind != CoopB::Bf16 && !k.is_multiple_of(256) {
            return Ok(false);
        }
        let pipeline = &pipelines[kind as usize];
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let (gx, gy) = (w(n.div_ceil(64))?, w(m.div_ceil(64))?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, v) in [w(m)?, w(n)?, w(k)?, u32::from(accumulate), alpha.to_bits()].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group("gemm_coop", layout, &[a, b, c], cut(8));
        self.record(pipeline, &bind_group, &params, (gx, gy), gpu_time::COOP + kind as u16)?;
        Ok(true)
    }

    /// The ring binding a WGSL module's launch words are read through (32 bytes at a dynamic
    /// offset).
    fn ring_binding(&self, binding: u32) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.ring,
                offset: 0,
                size: core::num::NonZeroU64::new(32),
            }),
        }
    }

    /// [`Self::bind_group`] with buffer `i` bound from byte `starts[i]` on (a multiple of the device's
    /// `min_storage_buffer_offset_alignment`): the cached one where every start is 0, else made for this launch.
    fn bind_group_from(
        &self,
        label: &'static str,
        layout: &wgpu::BindGroupLayout,
        buffers: &[&wgpu::Buffer],
        starts: &[u64],
    ) -> wgpu::BindGroup {
        if starts.iter().all(|&s| s == 0) {
            return self.bind_group(label, layout, buffers, cut(8));
        }
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = (0u32..)
            .zip(buffers.iter().zip(starts))
            .map(|(binding, (&buffer, &offset))| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset, size: None }),
            })
            .collect();
        entries.push(self.ring_binding(u32::try_from(buffers.len()).unwrap_or(15)));
        self.handle.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
    }

    /// The bind group of `buffers` at bindings `0 ..` and the launch words' ring after them, in
    /// `layout`: from the cache when `cached` ([`BindKey`]), else created (its entries in an array
    /// with cut 5, without a label with cut 6).
    fn bind_group(
        &self,
        label: &'static str,
        layout: &wgpu::BindGroupLayout,
        buffers: &[&wgpu::Buffer],
        cached: bool,
    ) -> wgpu::BindGroup {
        // Weights in an order this kernel was not built for would be misread in silence: the next submit or wait
        // returns this instead, whatever path led here.
        if !label.ends_with(LANES_LABEL)
            && buffers.iter().any(|b| in_lane_order(b))
            && let Ok(mut failed) = self.failed.lock()
        {
            failed.get_or_insert_with(|| format!("{label} was given Q4_K weights in lane order, which it cannot read"));
        }
        let n = buffers.len().min(15);
        let make = || {
            let label = if cut(6) { None } else { Some(label) };
            let ring = u32::try_from(n).unwrap_or(15);
            if cut(5) {
                let entries: [wgpu::BindGroupEntry<'_>; 16] = std::array::from_fn(|i| match buffers.get(i) {
                    Some(b) if i < n => {
                        wgpu::BindGroupEntry { binding: u32::try_from(i).unwrap_or(0), resource: b.as_entire_binding() }
                    }
                    _ => self.ring_binding(ring),
                });
                self.handle.create_bind_group(&wgpu::BindGroupDescriptor { label, layout, entries: &entries[..=n] })
            } else {
                let mut entries: Vec<wgpu::BindGroupEntry<'_>> = buffers[..n]
                    .iter()
                    .zip(0u32..)
                    .map(|(b, binding)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
                    .collect();
                entries.push(self.ring_binding(ring));
                self.handle.create_bind_group(&wgpu::BindGroupDescriptor { label, layout, entries: &entries })
            }
        };
        if !cached {
            return make();
        }
        let mut held: [Option<wgpu::Buffer>; 16] = Default::default();
        for (slot, b) in held.iter_mut().zip(buffers) {
            *slot = Some((*b).clone());
        }
        let key = (layout.clone(), held);
        let Ok(mut cache) = self.bind_cache.lock() else { return make() };
        if let Some(g) = cache.get(&key) {
            BIND_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return g.clone();
        }
        BIND_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let g = make();
        if cache.len() >= BIND_CACHE_MAX {
            cache.clear();
        }
        cache.insert(key, g.clone());
        g
    }

    /// Drop every cached bind group, and with them the buffers they keep alive (the scratch pool
    /// released or trimmed: its memory must really go back).
    pub fn clear_bind_groups(&self) {
        if let Ok(mut cache) = self.bind_cache.lock() {
            cache.clear();
        }
    }

    /// Give back the memory of every buffer dropped so far: the cached bind groups that keep them alive go, and with
    /// `wait` the work recorded with them runs to its end (without, each goes when its work is done).
    ///
    /// # Errors
    /// As [`Self::flush`]; [`Error::Device`] if the device was lost.
    pub fn free_dropped(&self, wait: bool) -> Result<(), Error> {
        self.clear_bind_groups();
        let until = if wait {
            self.flush()?;
            wgpu::PollType::wait_indefinitely()
        } else {
            wgpu::PollType::Poll
        };
        self.handle.poll(until).map(|_| ()).map_err(|e| dev(&format!("poll: {e}")))
    }

    /// Record one dispatch of a WGSL pipeline: its 32 launch bytes at the next ring slot (bound
    /// as `bind_group`'s dynamic offset), in order with the row launches around it.
    fn record(
        &self,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        params: &[u8; 32],
        (gx, gy): (u32, u32),
        key: u16,
    ) -> Result<(), Error> {
        let mut p = self.pending()?;
        self.record_in(&mut p, pipeline, bind_group, params, (gx, gy), key)
    }

    /// [`Device::record`] into pending dispatches already locked.
    fn record_in(
        &self,
        p: &mut Pending,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        params: &[u8; 32],
        (gx, gy): (u32, u32),
        key: u16,
    ) -> Result<(), Error> {
        let stride = self.stride as usize;
        if self.full(p) {
            self.flush_locked(p)?;
        }
        let at = p.dispatches as usize * stride;
        p.params.resize(at + stride, 0);
        p.params[at..at + 32].copy_from_slice(params);
        let offset = u32::try_from(at).map_err(|_| Error::Geometry)?;
        self.dispatch_in_pass(p, pipeline, bind_group, offset, (gx, gy), key);
        self.after_dispatch(p)
    }

    /// Whether `p` must be submitted before another dispatch: the ring full, or (timed) the
    /// query set.
    fn full(&self, p: &Pending) -> bool {
        p.dispatches == RING_SLOTS || (self.gpu_time.is_some() && p.queries() == gpu_time::QUERIES)
    }

    /// One dispatch into the open pass (its timestamps around it when timed), the pass ended after
    /// it unless passes are shared.
    fn dispatch_in_pass(
        &self,
        p: &mut Pending,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        offset: u32,
        (gx, gy): (u32, u32),
        key: u16,
    ) {
        let q = p.queries();
        {
            let pass = p.pass(&self.handle);
            if let Some(t) = &self.gpu_time {
                pass.write_timestamp(&t.set, q);
            }
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[offset]);
            pass.dispatch_workgroups(gx, gy, 1);
            if let Some(t) = &self.gpu_time {
                pass.write_timestamp(&t.set, q + 1);
            }
        }
        if self.gpu_time.is_some() {
            p.timed.push(key);
        }
        if !self.one_pass {
            p.pass = None;
        }
        p.dispatches += 1;
    }

    /// Whether this device expands served blocks with the WGSL entries ([`Device::dq_kq`]).
    #[must_use]
    pub fn has_dq(&self) -> bool {
        self.dq.is_some()
    }

    /// A served tensor's `blocks` blocks (`Q4_K`, or re-laid `Q6_K` when `six`) expanded into the
    /// `bf16` buffer `out` (`256 · blocks` weights): `DQ_KQ4` / `DQ_KQ6`'s values bit for bit,
    /// one 128-lane workgroup a block (`wgsl/dq_kquant.wgsl`). `Ok(false)`, having recorded
    /// nothing, without the entries.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn dq_kq(&self, six: bool, blocks: usize, codes: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<bool, Error> {
        self.dq_kq_as(six, false, blocks, codes, out)
    }

    /// [`Device::dq_kq`] writing `f16` words when `half` (the same `bf16`-rounded values, for
    /// [`Device::gemm_h`]).
    ///
    /// # Errors
    /// As [`Device::dq_kq`].
    pub fn dq_kq_as(
        &self,
        six: bool,
        half: bool,
        blocks: usize,
        codes: &wgpu::Buffer,
        out: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.dq else { return Ok(false) };
        if blocks == 0 {
            return Ok(true);
        }
        let n = u32::try_from(blocks).map_err(|_| Error::Geometry)?;
        // `256 · blocks` must index in `u32` (the decoders' column).
        if n.checked_mul(256).is_none() {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&n.to_le_bytes());
        params[4..8].copy_from_slice(&(1 + u32::from(six)).to_le_bytes());
        let bind_group = self.bind_group("dq_kquant", layout, &[codes, out], cut(8));
        // A workgroup a block, up to the per-dimension limit; past it the workgroups loop.
        let grid = n.min(self.handle.limits().max_compute_workgroups_per_dimension);
        let i = usize::from(six) + 2 * usize::from(half);
        self.record(
            &pipelines[i],
            &bind_group,
            &params,
            (grid, 1),
            gpu_time::DQ + u16::from(six) + 2 * u16::from(half),
        )?;
        Ok(true)
    }

    /// The row stride, in `f16`, of the activations' `f16` copy that [`Device::to_half_rows`]
    /// writes and the tensor-core GEMMs read (`gemm_hq4`, `gemm_hq6`, `gemm_hq4_g`, `gemm_h`): `k`
    /// plus 16. A row stride that is a multiple of 128 bytes (every `k % 64 == 0`) puts a
    /// fragment's 16 rows on the same L1 sets; 32 bytes more apart, the `Q4_K` layer's products ran
    /// ~6 % faster. The products are the same either way.
    #[must_use]
    pub fn half_stride(k: usize) -> usize {
        static PAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        k + *PAD.get_or_init(|| {
            16
        })
    }

    /// The twin buffer for a producer's `rows x cols` output ([`TWIN_ON`]), and its row stride in
    /// `f16` ([`Device::half_stride`]): `None` where twins are off, for decode-sized rows (at most
    /// 4), or unless `cols % 8 == 0`. Grown as needed; one twin is live at a time (the note).
    fn twin_target(&self, rows: usize, cols: usize) -> Result<Option<(wgpu::Buffer, usize)>, Error> {
        if !TWIN_ON.load(std::sync::atomic::Ordering::Relaxed) || rows <= if few_form() == FewForm::Half { 1 } else { 4 } || !cols.is_multiple_of(8) {
            return Ok(None);
        }
        let stride = Self::half_stride(cols);
        if !stride.is_multiple_of(8) {
            return Ok(None);
        }
        let bytes = u64::try_from(rows.div_ceil(256) * 256 * stride * 2).map_err(|_| Error::Geometry)?;
        let mut slot = self.twin_buf.lock().map_err(|_| dev(&"the twin buffer's lock is poisoned"))?;
        let buf = match slot.as_ref() {
            Some(b) if b.size() >= bytes => b.clone(),
            _ => {
                let b = self.handle.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("f16 twin"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                *slot = Some(b.clone());
                b
            }
        };
        Ok(Some((buf, stride)))
    }

    /// The `f16` operand of a prefill product of `src` (`[m, k]` `bf16`): the twin its producer
    /// wrote where the note names `src` at this shape ([`TWIN_ON`]), else `src` converted into
    /// `out` ([`Device::to_half_rows`]). Every call takes the note, so none finds a twin left for
    /// another buffer. `Ok(None)`, having recorded nothing, where the conversion declines.
    ///
    /// # Errors
    /// As [`Device::to_half_rows`].
    pub fn half_rows(
        &self,
        (m, mp, k): (usize, usize, usize),
        src: &wgpu::Buffer,
        out: &wgpu::Buffer,
        layout: HalfLayout,
    ) -> Result<Option<wgpu::Buffer>, Error> {
        let note = self.twin_note.lock().map_err(|_| dev(&"the twin note's lock is poisoned"))?.take();
        if let Some((b, shape, twin, as_laid)) = note
            && as_laid == layout
            && b == *src
            && shape == (m, k)
            && mp == m.div_ceil(256) * 256
        {
            TWIN_REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(Some(twin));
        }
        let wrote = match layout {
            HalfLayout::Rows => self.to_half_rows((m, mp, k), src, out)?,
            HalfLayout::Tiles => self.to_half_tiles((m, k), src, out)?,
        };
        Ok(wrote.then(|| out.clone()))
    }

    /// The layout the products of `m` rows of `k` activations want, the narrowest of them `n` columns:
    /// [`HalfLayout::Tiles`] where each takes the deep 64-row tile ([`Device::gemm_rows`]) and [`A_TILES`] is on.
    #[must_use]
    pub fn half_layout(m: usize, k: usize, n: usize) -> HalfLayout {
        let few = few_form() == FewForm::Half && m <= FEW_TOKENS.load(std::sync::atomic::Ordering::Relaxed) as usize;
        let on = A_TILES.load(std::sync::atomic::Ordering::Relaxed) && !few;
        if on && m <= 64 && k.is_multiple_of(256) && Self::gemm_rows(m, n) == 64 && gemm_deep(64) {
            HalfLayout::Tiles
        } else {
            HalfLayout::Rows
        }
    }

    /// Remember that the product of `k` activations has `n` columns, for the kernel that writes the next ones'
    /// twin ([`Device::swiglu`]) before that product is known.
    pub fn note_fed(&self, k: usize, n: usize) {
        if let Ok(mut fed) = self.fed.lock() {
            match fed.iter_mut().find(|(have, _)| *have == k) {
                Some(slot) => slot.1 = n,
                None => fed.push((k, n)),
            }
        }
    }

    /// `src`'s `m` rows of `k` `bf16` as `f16` in `out` as [`HalfLayout::Tiles`] (`to_h_tiles`), the rows from `m` to
    /// the next multiple of 16 zero: the tiles past them belong to subgroups that skip their products. `Ok(false)`
    /// without the entries or unless `k` is a multiple of 16.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    fn to_half_tiles(&self, (m, k): (usize, usize), src: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.dq else { return Ok(false) };
        if m == 0 || k == 0 || !k.is_multiple_of(16) {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let tiles = w(m.div_ceil(16) * (k / 16))?;
        let mut params = [0u8; 32];
        for (i, v) in [0, 0, w(m)?, tiles, w(k / 2)?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group("to_h", layout, &[src, out], cut(8));
        let grid = tiles.min(self.handle.limits().max_compute_workgroups_per_dimension);
        self.record(&pipelines[5], &bind_group, &params, (grid, 1), gpu_time::TO_H)?;
        A_TILES_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// `src`'s first `m` rows of `k` `bf16` as `f16` in `out`, `[mp, Device::half_stride(k)]`:
    /// each row's gap and the rows from `m` to `mp` zero (`to_h`). `Ok(false)` without the
    /// entries or unless `k` is even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn to_half_rows(&self, (m, mp, k): (usize, usize, usize), src: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.dq else { return Ok(false) };
        if !k.is_multiple_of(2) {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let (row, stride) = (k / 2, Self::half_stride(k) / 2);
        let padded = mp * stride;
        let mut params = [0u8; 32];
        params[8..12].copy_from_slice(&w(m * row)?.to_le_bytes());
        params[12..16].copy_from_slice(&w(padded)?.to_le_bytes());
        params[16..20].copy_from_slice(&w(row)?.to_le_bytes());
        params[20..24].copy_from_slice(&w(stride)?.to_le_bytes());
        let bind_group = self.bind_group("to_h", layout, &[src, out], cut(8));
        let grid = w(padded.div_ceil(128).max(1))?.min(self.handle.limits().max_compute_workgroups_per_dimension);
        self.record(&pipelines[4], &bind_group, &params, (grid, 1), gpu_time::TO_H)?;
        Ok(true)
    }

    /// `y = W · x` for one token, `W` a served `[n, k]` tensor's blocks (`Q4_K`, or re-laid `Q6_K`
    /// when `six`), `x` `[k]` and `y` `[n]` `bf16` (`wgsl/gemv_kquant.wgsl`: a block across a
    /// subgroup, whole code words a lane), `y` written from element `y_at` (a cache row's, for a
    /// decode step's value). `Ok(false)`, having recorded nothing, without the entries or unless
    /// `k % 256 == 0` and `n` and `y_at` are even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemv_kq(
        &self,
        six: bool,
        (n, k): (usize, usize),
        codes: &wgpu::Buffer,
        x: &wgpu::Buffer,
        (y, y_at): (&wgpu::Buffer, usize),
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.gemv_kq else { return Ok(false) };
        if n == 0 || k == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(2) || !y_at.is_multiple_of(2) {
            return Ok(false);
        }
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let grid = w(n.div_ceil(8))?;
        if grid > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&w(n)?.to_le_bytes());
        params[4..8].copy_from_slice(&w(k)?.to_le_bytes());
        params[8..12].copy_from_slice(&w(y_at / 2)?.to_le_bytes());
        // `Q6_K`: likewise.
        if six && let Some((layout6, pipelines6)) = &self.gemv_kq6v {
            // A vocabulary's rows from element 0: held for an argmax next ([`HeldHead`]).
            if n >= HEAD_MIN_ROWS
                && y_at == 0
                && self.head_screen_pl.is_some()
                && HEAD_SCREEN_ON.load(std::sync::atomic::Ordering::Relaxed)
            {
                // Anything held before is recorded first (by `pending`).
                drop(self.pending()?);
                let held = HeldHead {
                    bufs: [x.clone(), codes.clone(), y.clone()],
                    params,
                    grid,
                    shape: (n, k),
                };
                *self.held_head.lock().map_err(|_| dev(&"the held head's lock is poisoned"))? = Some(held);
                return Ok(true);
            }
            let bind_group = self.bind_group("gemv_kq6v", layout6, &[x, codes, y], cut(8));
            self.record(&pipelines6[0], &bind_group, &params, (grid, 1), gpu_time::GEMV_KQ6V)?;
            return Ok(true);
        }
        // `Q4_K`: the 16-byte-load product where it built (same bindings, grid and output).
        if !six && in_lane_order(codes) {
            let source = include_str!("wgsl/gemv_kq4v.wgsl");
            let (layout4, pipelines4) = self.lane_gemv("gemv_kq4v_lanes", source, &[true, true, false])?;
            let bind_group = self.bind_group("gemv_kq4v_lanes", &layout4, &[x, codes, y], cut(8));
            self.record(&pipelines4[0], &bind_group, &params, (grid, 1), gpu_time::GEMV_KQ4V)?;
            return Ok(true);
        }
        if !six && let Some((layout4, pipelines4)) = &self.gemv_kq4v {
            let bind_group = self.bind_group("gemv_kq4v", layout4, &[x, codes, y], cut(8));
            self.record(&pipelines4[0], &bind_group, &params, (grid, 1), gpu_time::GEMV_KQ4V)?;
            return Ok(true);
        }
        let bind_group = self.bind_group("gemv_kquant", layout, &[x, codes, y], cut(8));
        self.record(&pipelines[usize::from(six)], &bind_group, &params, (grid, 1), gpu_time::GEMV_KQ + u16::from(six))?;
        Ok(true)
    }

    /// [`Device::gemv_kq`]'s `Q6_K` product with `y` `[n]` the `f32` sums it rounds to `bf16`: a
    /// head's scores ([`HEAD_F32_ON`]). `Ok(false)`, having recorded nothing, where that is off,
    /// without the entry or the device argmax over `f32`, where greedy steps take the head screen
    /// ([`HEAD_SCREEN_ON`]: it answers for the `bf16` scores), or outside the product's shapes.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemv_kq6_f32(
        &self,
        (n, k): (usize, usize),
        codes: &wgpu::Buffer,
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some((layout, pipelines)) = &self.gemv_kq6_f32 else { return Ok(false) };
        if !HEAD_F32_ON.load(Relaxed)
            || self.argmax_f32.is_none()
            || (self.head_screen_pl.is_some() && HEAD_SCREEN_ON.load(Relaxed))
            || n == 0
            || k == 0
            || !k.is_multiple_of(256)
            || !n.is_multiple_of(2)
        {
            return Ok(false);
        }
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let grid = w(n.div_ceil(8))?;
        if grid > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&w(n)?.to_le_bytes());
        params[4..8].copy_from_slice(&w(k)?.to_le_bytes());
        let bind_group = self.bind_group("gemv_kq6_f32", layout, &[x, codes, y], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::GEMV_KQ6V)?;
        HEAD_F32_RUNS.fetch_add(1, Relaxed);
        Ok(true)
    }

    /// A decode step's gate and up products on served `Q4_K` codes and their `SwiGLU`, `h` (`n`)
    /// from `x` (`k`), in one launch (`wgsl/gemv_kq4_swiglu.wgsl`). `Ok(false)`, having recorded
    /// nothing, without the entry or unless `k % 256 == 0` and `n` is even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemv_swiglu(
        &self,
        (n, k): (usize, usize),
        x: &wgpu::Buffer,
        (gate, up): (&wgpu::Buffer, &wgpu::Buffer),
        h: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.gemv_swiglu else { return Ok(false) };
        if n == 0 || k == 0 || !k.is_multiple_of(256) || !n.is_multiple_of(2) {
            return Ok(false);
        }
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let grid = w(n.div_ceil(8))?;
        if grid > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&w(n)?.to_le_bytes());
        params[4..8].copy_from_slice(&w(k)?.to_le_bytes());
        match (in_lane_order(gate), in_lane_order(up)) {
            (false, false) => {}
            (true, true) => {
                // (A norm held for this `x` is recorded first, by `pending`.)
                let source = include_str!("wgsl/gemv_kq4_swiglu.wgsl");
                let (l, p) = self.lane_gemv("gemv_kq4_swiglu_lanes", source, &[true, true, true, false])?;
                let bind_group = self.bind_group("gemv_kq4_swiglu_lanes", &l, &[x, gate, up, h], cut(8));
                self.record(&p[0], &bind_group, &params, (grid, 1), gpu_time::SWIGLU)?;
                return Ok(true);
            }
            _ => return Ok(false),
        }
        // The norm held for this `x` ([`HeldRms`]): folded in, the same bits.
        if let Some((layout_rn, pipelines_rn)) = &self.swiglu_rn
            && let Some(r) = self.take_rms(x, k)?
        {
            params[8..12].copy_from_slice(&r.eps.to_bits().to_le_bytes());
            let b = &r.bufs;
            let bind_group = self.bind_group(
                "gemv_kq4_swiglu_rn",
                layout_rn,
                &[&b[0], gate, up, h, &b[1], &b[2], &b[3], &b[4], &b[5]],
                cut(8),
            );
            self.record(&pipelines_rn[0], &bind_group, &params, (grid, 1), gpu_time::SWIGLU)?;
            RMS_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(true);
        }
        let bind_group = self.bind_group("gemv_kq4_swiglu", layout, &[x, gate, up, h], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::SWIGLU)?;
        Ok(true)
    }

    /// Up to three `Q4_K` one-token products of one `x` (`k` wide) in one launch
    /// (`wgsl/gemv_kq4_x3.wgsl`): each group `(codes, y, n, at)` writes its `n` outputs into `y`
    /// from element `at`, each `gemv_kq4v`'s bit for bit. `Ok(false)`, having recorded nothing,
    /// without the entry, with no group or more than three, or unless `k % 256 == 0` and every `n`
    /// and `at` is even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemv_kq4_group(
        &self,
        k: usize,
        x: &wgpu::Buffer,
        groups: &[(&wgpu::Buffer, &wgpu::Buffer, usize, usize)],
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.gemv_x3 else { return Ok(false) };
        if groups.is_empty()
            || groups.len() > 3
            || k == 0
            || !k.is_multiple_of(256)
            || groups.iter().any(|&(_, _, n, at)| n == 0 || !n.is_multiple_of(2) || !at.is_multiple_of(2))
        {
            return Ok(false);
        }
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let widest = groups.iter().map(|g| g.2).max().unwrap_or(0);
        let gx = w(widest.div_ceil(8))?;
        if gx > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let (mut ns, mut ats) = ([0u32; 3], [0u32; 3]);
        let mut codes: [&wgpu::Buffer; 3] = [&self.dummies[0], &self.dummies[1], &self.dummies[2]];
        let mut ys: [&wgpu::Buffer; 3] = [&self.dummies[4], &self.dummies[5], &self.dummies[6]];
        for (i, &(c, y, n, at)) in groups.iter().enumerate() {
            (codes[i], ys[i], ns[i], ats[i]) = (c, y, w(n)?, w(at / 2)?);
        }
        let mut params = [0u8; 32];
        for (i, v) in [ns[0], ns[1], ns[2], w(k)?, ats[0], ats[1], ats[2]].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let lanes = in_lane_order(groups[0].0);
        if groups.iter().any(|g| in_lane_order(g.0) != lanes) {
            return Ok(false);
        }
        if lanes {
            // The absent groups' bindings are dummies, never read. (A held norm is recorded by `pending`.)
            let source = include_str!("wgsl/gemv_kq4_x3.wgsl");
            let (l, p) = self.lane_gemv("gemv_kq4_x3_lanes", source, &[true, true, true, true, false, false, false])?;
            let buffers = [x, codes[0], codes[1], codes[2], ys[0], ys[1], ys[2]];
            let bind_group = self.bind_group("gemv_kq4_x3_lanes", &l, &buffers, cut(8));
            self.record(&p[0], &bind_group, &params, (gx, w(groups.len())?), gpu_time::GEMV_X3)?;
            return Ok(true);
        }
        // The norm held for this `x` ([`HeldRms`]): folded in, the same bits.
        if let Some((layout_rn, pipelines_rn)) = &self.x3_rn
            && let Some(r) = self.take_rms(x, k)?
        {
            params[28..32].copy_from_slice(&r.eps.to_bits().to_le_bytes());
            let b = &r.bufs;
            let bind_group = self.bind_group(
                "gemv_kq4_x3_rn",
                layout_rn,
                &[&b[0], codes[0], codes[1], codes[2], ys[0], ys[1], ys[2], &b[1], &b[2], &b[3], &b[4], &b[5]],
                cut(8),
            );
            self.record(&pipelines_rn[0], &bind_group, &params, (gx, w(groups.len())?), gpu_time::GEMV_X3)?;
            RMS_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(true);
        }
        let bind_group =
            self.bind_group("gemv_kq4_x3", layout, &[x, codes[0], codes[1], codes[2], ys[0], ys[1], ys[2]], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, w(groups.len())?), gpu_time::GEMV_X3)?;
        Ok(true)
    }

    /// The most columns [`Device::rms_fwd`] holds (its shared row, `f32`).
    pub const RMS_COLS: usize = 8192;

    /// `RMSNorm` forward, Llama variant, `bf16` (`wgsl/rms.wgsl`): `y` `[rows, cols]` and `rstd`
    /// `[rows]` of `x = a`, or with `add = Some((res, x))` of `x = r(res + alpha · a)`, written to
    /// `x` -- the row opcode `RMS_FWD`'s bits, a row a 256-lane workgroup. `Ok(false)`, having
    /// recorded nothing, without the entry or unless `cols` is even and at most [`Self::RMS_COLS`].
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    #[expect(clippy::too_many_arguments, reason = "the norm's operands, the residual add's, then the outputs")]
    pub fn rms_fwd(
        &self,
        (rows, cols): (usize, usize),
        eps: f32,
        alpha: f32,
        a: &wgpu::Buffer,
        add: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
        w: &wgpu::Buffer,
        y: &wgpu::Buffer,
        rstd: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.rms else { return Ok(false) };
        if rows == 0 || cols == 0 || !cols.is_multiple_of(2) || cols > Self::RMS_COLS {
            return Ok(false);
        }
        let w32 = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let grid = w32(rows)?;
        if grid > self.handle.limits().max_compute_workgroups_per_dimension || (rows * cols / 2) > u32::MAX as usize {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        let flag = u32::from(add.is_some());
        for (i, v) in [grid, w32(cols)?, flag, eps.to_bits(), alpha.to_bits()].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        // Without the add, its two operands are the unused-slot buffers (never read or written).
        let (res, x) = add.unwrap_or((&self.dummies[1], &self.dummies[3]));
        // Rows of whole 16-byte vectors: `rms4.wgsl`, the same bits.
        if cols.is_multiple_of(8)
            && let Some((layout4, pipelines4)) = &self.rms4
        {
            // A decode step's norm with its residual add: held for the product that reads its `y`
            // next ([`HeldRms`]).
            if rows == 1
                && cols <= RN_MAX
                && alpha.to_bits() == 1.0f32.to_bits()
                && let Some((res, x)) = add
                && (self.x3_rn.is_some() || self.swiglu_rn.is_some())
                && RMS_FOLD_ON.load(std::sync::atomic::Ordering::Relaxed)
            {
                // Anything held before is recorded first (by `pending`).
                drop(self.pending()?);
                let bufs = [a, res, w, x, y, rstd].map(Clone::clone);
                let held = HeldRms { bufs, params, cols, eps };
                *self.held_rms.lock().map_err(|_| dev(&"the held norm's lock is poisoned"))? = Some(held);
                return Ok(true);
            }
            // Short rows (the per-head norms), eight a workgroup: `rms_rows.wgsl`, the same bits.
            if cols <= 256
                && rows > 1
                && let Some((layout_r, pipelines_r)) = &self.rms_rows
            {
                let bind_group = self.bind_group("rms_rows", layout_r, &[a, res, w, x, y, rstd], cut(8));
                self.record(&pipelines_r[0], &bind_group, &params, (grid.div_ceil(8), 1), gpu_time::RMS_ROWS)?;
                return Ok(true);
            }
            // A prefill's norm also writes its output's `f16` twin for the product it feeds
            // ([`TWIN_ON`]); the note says which buffer it stands for.
            if let Some((layout_t, [pipeline_t])) = &self.rms4_twin
                && let Some((twin, stride)) = self.twin_target(rows, cols)?
            {
                params[20..24].copy_from_slice(&w32(stride / 2)?.to_le_bytes());
                let bind_group = self.bind_group("rms4_twin", layout_t, &[a, res, w, x, y, rstd, &twin], cut(8));
                self.record(pipeline_t, &bind_group, &params, (grid, 1), gpu_time::RMS4)?;
                *self.twin_note.lock().map_err(|_| dev(&"the twin note's lock is poisoned"))? =
                    Some((y.clone(), (rows, cols), twin, HalfLayout::Rows));
                return Ok(true);
            }
            let bind_group = self.bind_group("rms4", layout4, &[a, res, w, x, y, rstd], cut(8));
            self.record(&pipelines4[0], &bind_group, &params, (grid, 1), gpu_time::RMS4)?;
            return Ok(true);
        }
        let bind_group = self.bind_group("rms", layout, &[a, res, w, x, y, rstd], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::RMS)?;
        Ok(true)
    }

    /// A decode step's `RoPE` (`wgsl/rope_at.wgsl`, the row opcode `ROPE`'s arithmetic): `rows`
    /// tokens at table rows `pos ..`, `q` `[rows, heads, d]` into `out_q`, `k` `[rows, heads_k, d]`
    /// into `out_k` from element `at`. `Ok(false)`, having recorded nothing, without the entry or
    /// unless `d % 4 == 0` and `at` is even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn rope_at(
        &self,
        (rows, heads, heads_k, d): (usize, usize, usize, usize),
        (pos, at): (usize, usize),
        (q, k): (&wgpu::Buffer, &wgpu::Buffer),
        (cos, sin): (&wgpu::Buffer, &wgpu::Buffer),
        out_q: &wgpu::Buffer,
        out_k: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.rope_at else { return Ok(false) };
        if rows == 0 || d == 0 || !d.is_multiple_of(4) || !at.is_multiple_of(2) {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let units = rows * (heads + heads_k) * d / 4;
        let grid = w(units.div_ceil(256))?.min(self.handle.limits().max_compute_workgroups_per_dimension);
        let mut params = [0u8; 32];
        for (i, x) in [w(rows)?, w(heads)?, w(heads_k)?, w(d)?, w(pos)?, w(at)?, w(units)?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let bind_group = self.bind_group("rope_at", layout, &[q, k, cos, sin, out_q, out_k], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (grid.max(1), 1), gpu_time::ROPE_AT)?;
        Ok(true)
    }

    /// The first largest of the `n` `bf16` values of `x` into `out[0]` (`i32`; `wgsl/argmax.wgsl`):
    /// the host fold's index. `Ok(false)`, having recorded nothing, without the entry.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn argmax(&self, n: usize, x: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.argmax else { return Ok(false) };
        // The head product held for this argmax ([`HeldHead`]): the screen instead, the same id.
        let head = {
            let mut slot = self.held_head.lock().map_err(|_| dev(&"the held head's lock is poisoned"))?;
            if slot.as_ref().is_some_and(|h| h.bufs[2] == *x && h.shape.0 == n) { slot.take() } else { None }
        };
        if let Some(h) = head {
            if self.head_screened(&h, out)? {
                return Ok(true);
            }
            // No screen (it would not fit): the product as it was, then the argmax below.
            *self.held_head.lock().map_err(|_| dev(&"the held head's lock is poisoned"))? = Some(h);
        }
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&u32::try_from(n).map_err(|_| Error::Geometry)?.to_le_bytes());
        let bind_group = self.bind_group("argmax", layout, &[x, out, &self.argmax_part.0], cut(8));
        // Two passes: 64 workgroups' answers, then one meets them (the same answer).
        if self.argmax_part.1 {
            self.record(&pipelines[1], &bind_group, &params, (64, 1), gpu_time::ARGMAX_PART)?;
            self.record(&pipelines[2], &bind_group, &params, (1, 1), gpu_time::ARGMAX)?;
            return Ok(true);
        }
        self.record(&pipelines[0], &bind_group, &params, (1, 1), gpu_time::ARGMAX)?;
        Ok(true)
    }

    /// [`Device::argmax`] over the `n` `f32` values of `x`. `Ok(false)`, having recorded nothing,
    /// without the entry.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn argmax_f32(&self, n: usize, x: &wgpu::Buffer, out: &wgpu::Buffer) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.argmax_f32 else { return Ok(false) };
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&u32::try_from(n).map_err(|_| Error::Geometry)?.to_le_bytes());
        let bind_group = self.bind_group("argmax_f32", layout, &[x, out, &self.argmax_part.0], cut(8));
        if self.argmax_part.1 {
            self.record(&pipelines[1], &bind_group, &params, (64, 1), gpu_time::ARGMAX_PART)?;
            self.record(&pipelines[2], &bind_group, &params, (1, 1), gpu_time::ARGMAX)?;
            return Ok(true);
        }
        self.record(&pipelines[0], &bind_group, &params, (1, 1), gpu_time::ARGMAX)?;
        Ok(true)
    }

    /// The held head `h` then an argmax into `out`, as the head screen (`wgsl/head_screen.wgsl`):
    /// the screen, the kept rows exact, their first largest. `Ok(false)`, having recorded nothing,
    /// without a screen for the head.
    fn head_screened(&self, h: &HeldHead, out: &wgpu::Buffer) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.head_screen_pl else { return Ok(false) };
        let [x, codes, _] = &h.bufs;
        let (n, k) = h.shape;
        let Some(slot) = self.head_screen_for(codes, x, (n, k))? else { return Ok(false) };
        let Some(s) = slot.as_ref() else { return Ok(false) };
        let params = head_params(n, k)?;
        let bind_group = self.bind_group(
            "head_screen",
            layout,
            &[x, codes, &s.plane, &s.coef, &s.hi, &s.tkey, &s.part, out],
            cut(8),
        );
        let grid = u32::try_from(n.div_ceil(16)).map_err(|_| Error::Geometry)?;
        self.record(&pipelines[1], &bind_group, &params, (grid, 1), gpu_time::HEAD_SCREEN)?;
        self.record(&pipelines[2], &bind_group, &params, (HEAD_KEEP_GROUPS, 1), gpu_time::HEAD_KEEP)?;
        self.record(&pipelines[3], &bind_group, &params, (1, 1), gpu_time::HEAD_PICK)?;
        HEAD_SCREENS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(true)
    }

    /// A split decode attention's partials (`acc` `[rows · parts, d]`, `ml` `[rows · parts, 2]`) met
    /// into `out` from its byte `out_from` (`[rows, d]` `bf16`; `wgsl/attn_combine.wgsl`). `Ok(false)`, having recorded
    /// nothing, without the entry or unless `d` is even and at most 128.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn attn_combine(
        &self,
        (rows, parts, d): (usize, usize, usize),
        acc: &wgpu::Buffer,
        ml: &wgpu::Buffer,
        (out, out_from): (&wgpu::Buffer, u64),
    ) -> Result<bool, Error> {
        // Met already, in the attention's own launch ([`ATTN_CMB_ON`]): nothing to record.
        {
            let mut slot = self.combined.lock().map_err(|_| dev(&"the combined slot's lock is poisoned"))?;
            if slot.as_ref().is_some_and(|(a, o)| a == acc && o == out) {
                *slot = None;
                return Ok(true);
            }
            *slot = None;
        }
        let Some((layout, pipelines)) = &self.attn_combine else { return Ok(false) };
        if rows == 0 || parts == 0 || d == 0 || !d.is_multiple_of(2) || d > 128 {
            return Ok(false);
        }
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let grid = w(rows.div_ceil(4))?;
        if grid > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, v) in [w(rows)?, w(parts)?, w(d)?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group_from("attn_combine", layout, &[acc, ml, out], &[0, 0, out_from]);
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::ATTN_COMBINE)?;
        Ok(true)
    }

    /// A decode step's per-head `RMSNorm` (Llama variant, `qn`, `kn` `[d]`) and `RoPE` in one launch
    /// (`wgsl/rope_norm_at.wgsl`): `q` `[rows, heads, d]` into `out_q`, `k` `[rows, heads_k, d]` into
    /// `out_k` from element `at`, the tables at row `pos ..`; the norm `RMS_FWD`'s bits. `Ok(false)`,
    /// having recorded nothing, without the entry or unless `d % 4 == 0`, `d <= 256`, `at` even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    #[expect(clippy::too_many_arguments, reason = "the norm and rope problem, its weights, tables and outputs")]
    pub fn rope_norm_at(
        &self,
        (rows, heads, heads_k, d): (usize, usize, usize, usize),
        (pos, at, eps): (usize, usize, f32),
        (q, k): (&wgpu::Buffer, &wgpu::Buffer),
        (qn, kn): (&wgpu::Buffer, &wgpu::Buffer),
        (cos, sin): (&wgpu::Buffer, &wgpu::Buffer),
        out_q: &wgpu::Buffer,
        out_k: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.rope_norm else { return Ok(false) };
        if rows == 0 || d == 0 || !d.is_multiple_of(4) || d > 256 || !at.is_multiple_of(2) {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let grid = w(rows * (heads + heads_k).div_ceil(8))?;
        if grid > self.handle.limits().max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, x) in [w(rows)?, w(heads)?, w(heads_k)?, w(d)?, w(pos)?, w(at)?, eps.to_bits()].into_iter().enumerate()
        {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        // One row, an attention entry to fold it into (a spare subgroup: fewer than 8 query heads a
        // kv head): held for the attention that reads it next ([`HeldRopeNorm`]).
        if rows == 1
            && self.attn_dec_rn.is_some()
            && heads_k > 0
            && heads.is_multiple_of(heads_k)
            && heads / heads_k < 8
            && d.is_multiple_of(8)
        {
            // Anything held before is recorded first (by `pending`).
            drop(self.pending()?);
            let bufs = [q, k, qn, kn, cos, sin, out_q, out_k].map(Clone::clone);
            let held = HeldRopeNorm { bufs, params, grid, shape: (heads, heads_k, d, pos, at), eps };
            *self.held.lock().map_err(|_| dev(&"the held launch's lock is poisoned"))? = Some(held);
            return Ok(true);
        }
        let bind_group = self.bind_group("rope_norm_at", layout, &[q, k, qn, kn, cos, sin, out_q, out_k], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::ROPE_NORM)?;
        Ok(true)
    }

    /// The most workgroups a launch takes along one side of its grid, and the bytes a storage buffer's bound start
    /// must be a multiple of.
    #[must_use]
    pub fn grid_and_alignment(&self) -> (usize, usize) {
        let l = self.handle.limits();
        (l.max_compute_workgroups_per_dimension as usize, l.min_storage_buffer_offset_alignment as usize)
    }

    /// The most keys a part of [`Device::attn_dec`] walks (its shared score rows).
    pub const ATTN_PART_KEYS: usize = 512;

    /// A cached decode step's attention (`wgsl/attn_dec.wgsl`): `queries` `bf16` query rows of
    /// `heads` heads after `past` cached keys, causal, `k` / `v` `[keys, kv_heads, d]`, each row's
    /// keys cut into `parts` runs of `per`. With `parts == 1` the output into `out`; else the
    /// partials into `partials` (`acc`, `ml`, `ATTN_DEC_PART`'s layout) for `ATTN_DEC_COMBINE`.
    /// Each query attends to its last `window` keys (0: all of them), which are what the parts cut.
    /// `q` and `out` are read and written from byte `from` on (a run of a longer pass's queries).
    /// `Ok(false)`, having recorded nothing, without the entry or outside its shapes (`d % 8 == 0`,
    /// `d <= 256`, at most 8 query heads a kv head, `per <= ATTN_PART_KEYS`).
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    #[expect(clippy::too_many_arguments, reason = "the attention problem, its split, its operands")]
    pub fn attn_dec(
        &self,
        (heads, kv_heads, d): (usize, usize, usize),
        (past, queries): (usize, usize),
        (parts, per): (usize, usize),
        (scale, window): (f32, usize),
        (q, k, v): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        (out, from): (&wgpu::Buffer, u64),
        partials: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.attn_dec else { return Ok(false) };
        if kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || heads / kv_heads > 8
            || heads / kv_heads == 0
            || d == 0
            || !d.is_multiple_of(8)
            || d > 256
            || queries == 0
            || parts == 0
            || per == 0
            || per > Self::ATTN_PART_KEYS
            || window > 0xffff
            || parts * per < in_window(past + queries, window)
            || (parts > 1) != partials.is_some()
        {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let (gx, gy) = (w(kv_heads)?, w(queries * parts)?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, x) in
            [w(heads)?, w(kv_heads)?, w(d)?, w(past)?, w(parts)?, w(per | (window << 16))?, scale.to_bits()]
                .into_iter()
                .enumerate()
        {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let (acc, ml) = partials.unwrap_or((&self.dummies[4], &self.dummies[5]));
        // Split: the partials met in this launch where an entry does it ([`ATTN_CMB_ON`]), the
        // output written here and the combine after it a no-op ([`Device::attn_combine`]).
        let fold = parts > 1
            && queries * kv_heads <= ATTN_CMB_COUNTERS
            && d <= 128
            && ATTN_CMB_ON.load(std::sync::atomic::Ordering::Relaxed);
        let final_out = out;
        let out = if parts > 1 { &self.dummies[3] } else { out };
        let mark = |done: bool| -> Result<(), Error> {
            if done {
                *self.combined.lock().map_err(|_| dev(&"the combined slot's lock is poisoned"))? =
                    Some((acc.clone(), final_out.clone()));
                ATTN_COMBINED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        };
        // A held norm-and-rope launch whose outputs are this step's `q` and key: folded in (its
        // `q` never written, its key written by the attention's own workgroups).
        if queries == 1
            && from == 0
            && let Some((layout_rn, pipelines_rn)) = &self.attn_dec_rn
        {
            let held = {
                let mut slot = self.held.lock().map_err(|_| dev(&"the held launch's lock is poisoned"))?;
                let fits = slot.as_ref().is_some_and(|h| {
                    h.bufs[6] == *q && h.bufs[7] == *k && h.shape == (heads, kv_heads, d, past, past * kv_heads * d)
                });
                if fits { slot.take() } else { None }
            };
            if let Some(h) = held {
                params[28..32].copy_from_slice(&h.eps.to_bits().to_le_bytes());
                let b = &h.bufs;
                if fold && let Some((layout_c, pipelines_c)) = &self.attn_dec_rnc {
                    let slots =
                        [&b[0], k, v, final_out, acc, ml, &b[1], &b[2], &b[3], &b[4], &b[5], &self.attn_cnt];
                    let bind_group = self.bind_group("attn_dec_rnc", layout_c, &slots, cut(8));
                    self.record(&pipelines_c[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_DEC_RN)?;
                    ROPE_NORMS_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    mark(true)?;
                    return Ok(true);
                }
                let slots = [&b[0], k, v, out, acc, ml, &b[1], &b[2], &b[3], &b[4], &b[5]];
                let bind_group = self.bind_group("attn_dec_rn", layout_rn, &slots, cut(8));
                self.record(&pipelines_rn[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_DEC_RN)?;
                ROPE_NORMS_FOLDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(true);
            }
        }
        if fold && let Some((layout_c, pipelines_c)) = &self.attn_dec_c {
            let slots = [q, k, v, final_out, acc, ml, &self.attn_cnt];
            let bind_group = self.bind_group_from("attn_dec_c", layout_c, &slots, &[from, 0, 0, from, 0, 0, 0]);
            self.record(&pipelines_c[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_DEC)?;
            mark(true)?;
            return Ok(true);
        }
        // (Split, `out` is a stand-in of a few bytes: the combine writes the rows.)
        let out_from = if parts > 1 { 0 } else { from };
        let bind_group =
            self.bind_group_from("attn_dec", layout, &[q, k, v, out, acc, ml], &[from, 0, 0, out_from, 0, 0]);
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_DEC)?;
        Ok(true)
    }

    /// A prompt's causal attention, one sequence from position 0 (`wgsl/attn_dec.wgsl` with
    /// `past = 0` and every token a query, one part; fast mode, gated by tokens): `q`
    /// `[tokens, heads, d]`, `k` / `v` `[tokens, kv_heads, d]`, `out` like `q`, and each query row's
    /// `lse` (`[tokens · heads]`, `kernel::attention`'s `m + ln l`). The row entry's `ATTN_FWD`
    /// walked a row's keys on 32 lanes. Where the tensor-core entry takes the shape
    /// ([`ATTN_FLASH_ON`], `wgsl/attn_flash.wgsl`), it runs instead, at any length.
    /// `Ok(false)`, having recorded nothing, without the entry or
    /// outside its shapes (`d % 8 == 0`, `d <= 256`, at most 8 query heads a kv head, at most
    /// [`Self::ATTN_PART_KEYS`] tokens).
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn attn_prefill(
        &self,
        (tokens, heads, kv_heads, d): (usize, usize, usize, usize),
        scale: f32,
        (q, k, v): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        out: &wgpu::Buffer,
        lse: &wgpu::Buffer,
        scores: Option<&wgpu::Buffer>,
    ) -> Result<bool, Error> {
        if self.attn_flash_prefill((tokens, heads, kv_heads, d), scale, (q, k, v), out, lse)? {
            return Ok(true);
        }
        let Some((layout, pipelines)) = &self.attn_pre else { return Ok(false) };
        if tokens == 0
            || tokens > Self::ATTN_PART_KEYS
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || heads / kv_heads == 0
            || heads / kv_heads > 8
            || d == 0
            || !d.is_multiple_of(8)
            || d > 256
        {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let (gx, gy) = (w(kv_heads)?, w(tokens)?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        // Tiled: the scores into `scores` (`attn_scores_len` values), then the softmax and values.
        if let (Some(s), Some(((layout_s, pipelines_s), (layout_v, pipelines_v)))) = (scores, &self.attn_tiled)
            && self.attn_scores_len((tokens, heads, kv_heads, d)) > 0
        {
            let qpt = 32 / (heads / kv_heads);
            let (tiles, chunks) = (w(tokens.div_ceil(qpt))?, w(tokens.div_ceil(64))?);
            if tiles.checked_mul(chunks).is_none_or(|y| y > limit) {
                return Ok(false);
            }
            let mut params = [0u8; 32];
            for (i, x) in [w(heads)?, w(kv_heads)?, w(d)?, w(tokens)?, chunks, 0, scale.to_bits()].into_iter().enumerate() {
                params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            let bind_group = self.bind_group("attn_pre_s", layout_s, &[q, k, s], cut(8));
            self.record(&pipelines_s[0], &bind_group, &params, (gx, tiles * chunks), gpu_time::ATTN_PRE_S)?;
            let bind_group = self.bind_group("attn_pre_pv", layout_v, &[s, v, out, lse], cut(8));
            self.record(&pipelines_v[0], &bind_group, &params, (gx, tiles), gpu_time::ATTN_PRE_PV)?;
            ATTN_TILED_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(true);
        }
        let mut params = [0u8; 32];
        for (i, x) in [w(heads)?, w(kv_heads)?, w(d)?, 0, 1, w(tokens)?, scale.to_bits()].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let bind_group = self.bind_group("attn_pre", layout, &[q, k, v, out, &self.dummies[4], lse], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_DEC)?;
        Ok(true)
    }

    /// [`Device::attn_prefill`] on the tensor cores (`wgsl/attn_flash.wgsl`, fast mode, gated by
    /// tokens), any number of tokens. `Ok(false)`, having recorded nothing, off
    /// ([`ATTN_FLASH_ON`]), without the entry, or outside its shapes (`d` 64 or 128, 1, 2 or 4
    /// query heads a kv head).
    fn attn_flash_prefill(
        &self,
        (tokens, heads, kv_heads, d): (usize, usize, usize, usize),
        scale: f32,
        (q, k, v): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        out: &wgpu::Buffer,
        lse: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        // Every prompt attention takes the note, so none can find one left by another's keys.
        let ready = self.attn_half_ready.lock().map_err(|_| dev(&"the attention's note lock is poisoned"))?.take();
        let one = ATTN_ONEPASS.load(std::sync::atomic::Ordering::Relaxed);
        let qreg = ATTN_QREG.load(std::sync::atomic::Ordering::Relaxed);
        let Some((layout, pipelines)) = (if one { self.attn_flash_one.as_ref() } else { None })
            .or(if qreg { self.attn_flash_qr.as_ref() } else { None })
            .or(self.attn_flash.as_ref())
        else {
            return Ok(false);
        };
        if !ATTN_FLASH_ON.load(std::sync::atomic::Ordering::Relaxed)
            || tokens == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !matches!(heads / kv_heads, 1 | 2 | 4)
            || !matches!(d, 64 | 128)
        {
            return Ok(false);
        }
        let g = heads / kv_heads;
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let (gx, gy) = (w(kv_heads)?, w(tokens.div_ceil(64 / g))?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        let heavy_first = u32::from(ATTN_HEAVY_FIRST.load(std::sync::atomic::Ordering::Relaxed));
        for (i, x) in
            [w(heads)?, w(kv_heads)?, w(d)?, w(tokens)?, w(g)?, heavy_first, scale.to_bits()].into_iter().enumerate()
        {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        if one
            && ATTN_DIRECT.load(std::sync::atomic::Ordering::Relaxed)
            && self.attn_flash_direct(&mut params, (tokens, heads, kv_heads, d), (q, k, v), (out, lse), ready)?
        {
            ATTN_FLASH_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ATTN_ONEPASS_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ATTN_DIRECT_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(true);
        }
        let bind_group = self.bind_group("attn_flash", layout, &[q, k, v, out, lse], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_FLASH)?;
        ATTN_FLASH_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if one && self.attn_flash_one.is_some() {
            ATTN_ONEPASS_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(true)
    }

    /// The one-pass prompt attention with its `tokens` queries at `past ..`, over the first `past + tokens` rows of the
    /// cache's `k` and `v`: every key tile staged once for 64 query rows, where the decode attention reads the keys
    /// again for each query. `Ok(false)`, having recorded nothing, off ([`ATTN_FLASH_ON`], [`ATTN_ONEPASS`]), without
    /// the entry, or outside its shapes (`d` 64 or 128, 1, 2 or 4 query heads a kv head).
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn attn_flash_ext(
        &self,
        (tokens, past): (usize, usize),
        (heads, kv_heads, d): (usize, usize, usize),
        scale: f32,
        (q, k, v): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        (out, lse): (&wgpu::Buffer, &wgpu::Buffer),
    ) -> Result<bool, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some((layout, pipelines)) = &self.attn_flash_one else { return Ok(false) };
        if !ATTN_FLASH_ON.load(Relaxed)
            || !ATTN_ONEPASS.load(Relaxed)
            || tokens == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !matches!(heads / kv_heads, 1 | 2 | 4)
            || !matches!(d, 64 | 128)
        {
            return Ok(false);
        }
        let g = heads / kv_heads;
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        // Every word of the cache's index in `u32`.
        w((past + tokens) * kv_heads * d)?;
        let (gx, gy) = (w(kv_heads)?, w(tokens.div_ceil(64 / g))?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        let heavy_first = u32::from(ATTN_HEAVY_FIRST.load(Relaxed));
        let words = [w(heads)?, w(kv_heads)?, w(d)?, w(tokens)?, w(g)?, heavy_first, scale.to_bits(), w(past)?];
        for (i, x) in words.into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let bind_group = self.bind_group("attn_flash", layout, &[q, k, v, out, lse], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::ATTN_FLASH)?;
        Ok(true)
    }

    /// [`Device::attn_flash_prefill`]'s one pass with its fragments loaded from memory
    /// ([`ATTN_DIRECT`]): the keys and values written once as `f16` into [`Device::attn_half`]
    /// (rows padded to 32 by zeros), then `attn_flash_dk` on the same grid. `params` as the one
    /// pass's, `p7` set here. `Ok(false)`, having recorded nothing, without the entries or past one
    /// launch's grid.
    fn attn_flash_direct(
        &self,
        params: &mut [u8; 32],
        (tokens, heads, kv_heads, d): (usize, usize, usize, usize),
        (q, k, v): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        (out, lse): (&wgpu::Buffer, &wgpu::Buffer),
        ready: Option<HalfNote>,
    ) -> Result<bool, Error> {
        let (Some((layout, pipelines)), Some((layout_h, pipelines_h))) = (&self.attn_flash_dk, &self.attn_kv_h) else {
            return Ok(false);
        };
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let rows = tokens.div_ceil(32) * 32;
        let words = rows * kv_heads * d / 2;
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        let grid_h = w(words.div_ceil(256))?;
        if grid_h > limit {
            return Ok(false);
        }
        let half = self.attn_half_buffer(words)?;
        // Written already by [`Device::kv_store_half`] for these keys and values: no conversion.
        let fresh = ready.is_some_and(|(rk, rv, shape)| rk == *k && rv == *v && shape == (tokens, kv_heads, d));
        let mut params_h = [0u8; 32];
        params_h[0..4].copy_from_slice(&w(words)?.to_le_bytes());
        params_h[4..8].copy_from_slice(&w(tokens * kv_heads * d / 2)?.to_le_bytes());
        // 16 bytes a lane where built ([`ATTN_KVH4`]): `words` is a multiple of 4 (rows of 32).
        let four = if ATTN_KVH4.load(std::sync::atomic::Ordering::Relaxed) { self.attn_kv_h4.as_ref() } else { None };
        if fresh {
            ATTN_HALF_REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else if let Some((layout_4, [pipeline_4])) = four {
            let bind_group = self.bind_group("attn_kv_h4", layout_4, &[k, v, &half], cut(8));
            let grid = w(words.div_ceil(4 * 256))?;
            self.record(pipeline_4, &bind_group, &params_h, (grid, 1), gpu_time::ATTN_KV_H)?;
            ATTN_KVH4_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            let bind_group = self.bind_group("attn_kv_h", layout_h, &[k, v, &half], cut(8));
            self.record(&pipelines_h[0], &bind_group, &params_h, (grid_h, 1), gpu_time::ATTN_KV_H)?;
        }
        params[28..32].copy_from_slice(&w(rows)?.to_le_bytes());
        // One subgroup a workgroup ([`ATTN_SG1`]): a workgroup per (query head, 16 queries).
        if ATTN_SG1.load(std::sync::atomic::Ordering::Relaxed)
            && let Some((layout_s, pipelines_s)) = &self.attn_flash_sg
        {
            let gqa = ATTN_GQA_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            let (gx, gy) = if gqa {
                (w(kv_heads)?, w(tokens.div_ceil(16 / (heads / kv_heads)))?)
            } else {
                (w(heads)?, w(tokens.div_ceil(16))?)
            };
            let flags = u32::from(ATTN_HELD.load(std::sync::atomic::Ordering::Relaxed))
                | u32::from(ATTN_EXP2.load(std::sync::atomic::Ordering::Relaxed)) << 1
                | u32::from(ATTN_KC64.load(std::sync::atomic::Ordering::Relaxed)) << 2
                | u32::from(ATTN_QSHARED.load(std::sync::atomic::Ordering::Relaxed)) << 3
                | u32::from(ATTN_COLMAJOR.load(std::sync::atomic::Ordering::Relaxed)) << 4
                | u32::from(ATTN_PCOL.load(std::sync::atomic::Ordering::Relaxed)) << 5
                | u32::from(ATTN_GQA_ROWS.load(std::sync::atomic::Ordering::Relaxed)) << 6;
            // The output's `f16` twin for the output projection ([`TWIN_ATTN_ON`]).
            let twin = if TWIN_ATTN_ON.load(std::sync::atomic::Ordering::Relaxed) && gx <= limit && gy <= limit {
                self.twin_target(tokens, heads * d)?
            } else {
                None
            };
            let flags = flags | u32::from(twin.is_some()) << 7;
            let variant = if flags == 0 { None } else { self.attn_sg_variant(flags)? };
            if gx <= limit && gy <= limit && (flags == 0 || variant.is_some()) {
                let (layout_s, pipeline_s) = variant.as_ref().map_or((layout_s, &pipelines_s[0]), |(l, p)| (l, &p[0]));
                if let Some((twin, _)) = twin {
                    let bind_group =
                        self.bind_group("attn_flash_sg_twin", layout_s, &[q, &half, out, lse, &twin], cut(8));
                    self.record(pipeline_s, &bind_group, params, (gx, gy), gpu_time::ATTN_FLASH)?;
                    *self.twin_note.lock().map_err(|_| dev(&"the twin note's lock is poisoned"))? =
                        Some((out.clone(), (tokens, heads * d), twin, HalfLayout::Rows));
                } else {
                    let bind_group = self.bind_group("attn_flash_sg", layout_s, &[q, &half, out, lse], cut(8));
                    self.record(pipeline_s, &bind_group, params, (gx, gy), gpu_time::ATTN_FLASH)?;
                }
                if variant.is_some() {
                    ATTN_SG_VARIANT_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                ATTN_SG1_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(true);
            }
        }
        let g = heads / kv_heads;
        let (gx, gy) = (w(kv_heads)?, w(tokens.div_ceil(64 / g))?);
        let bind_group = self.bind_group("attn_flash_dk", layout, &[q, &half, out, lse], cut(8));
        self.record(&pipelines[0], &bind_group, params, (gx, gy), gpu_time::ATTN_FLASH)?;
        Ok(true)
    }

    /// [`Device::attn_half`], at least `words` 4-byte words of keys and as many of values.
    fn attn_half_buffer(&self, words: usize) -> Result<wgpu::Buffer, Error> {
        let bytes = u64::try_from(words * 2 * 4).map_err(|_| Error::Geometry)?;
        let mut slot = self.attn_half.lock().map_err(|_| dev(&"the attention's half buffer lock is poisoned"))?;
        Ok(match slot.as_ref() {
            Some(b) if b.size() >= bytes => b.clone(),
            _ => {
                let b = self.handle.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("attention keys and values (f16)"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                *slot = Some(b.clone());
                b
            }
        })
    }

    /// A prompt's keys and values (`[tokens, kv_heads, d]`, `bf16`) into the cache's buffers from
    /// element `dst_at`, and as `f16` into [`Device::attn_half`] for the next prompt attention
    /// ([`KV_STORE_ON`], `wgsl/kv_store_h.wgsl`): one launch for the conversion the attention made
    /// and the two copies after it, the same bytes. Leaves a note the next prompt attention takes;
    /// it skips its conversion only for these buffers and this shape. `Ok(false)`, having recorded
    /// nothing, unless that attention will run the direct one pass ([`ATTN_FLASH_ON`],
    /// [`ATTN_ONEPASS`], [`ATTN_DIRECT`], its shapes) and `dst_at` is even.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn kv_store_half(
        &self,
        (tokens, heads, kv_heads, d): (usize, usize, usize, usize),
        (k, v): (&wgpu::Buffer, &wgpu::Buffer),
        (ck, cv): (&wgpu::Buffer, &wgpu::Buffer),
        dst_at: usize,
    ) -> Result<bool, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some((layout, pipelines)) = &self.kv_store_h else { return Ok(false) };
        let on = (KV_STORE_ON.load(Relaxed) || tokens <= KV_STORE_FEW.load(Relaxed) as usize)
            && ATTN_FLASH_ON.load(Relaxed)
            && ATTN_ONEPASS.load(Relaxed)
            && ATTN_DIRECT.load(Relaxed);
        if !on
            || self.attn_flash_one.is_none()
            || tokens == 0
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || !matches!(heads / kv_heads, 1 | 2 | 4)
            || !matches!(d, 64 | 128)
            || !dst_at.is_multiple_of(2)
        {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        let words = tokens.div_ceil(32) * 32 * kv_heads * d / 2;
        let grid = w(words.div_ceil(256))?;
        if grid > limit || w(tokens.div_ceil(16))? > limit {
            return Ok(false);
        }
        let half = self.attn_half_buffer(words)?;
        let mut params = [0u8; 32];
        for (i, x) in [w(words)?, w(tokens * kv_heads * d / 2)?, w(dst_at / 2)?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let bind_group = self.bind_group("kv_store_h", layout, &[k, v, ck, cv, &half], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::KV_STORE_H)?;
        *self.attn_half_ready.lock().map_err(|_| dev(&"the attention's note lock is poisoned"))? =
            Some((k.clone(), v.clone(), (tokens, kv_heads, d)));
        Ok(true)
    }

    /// The one-subgroup prompt attention with the variants in `flags` ([`attn_sg_source`]), built
    /// on first use (through the pipeline cache) and kept. `Ok(None)` if it does not build.
    fn attn_sg_variant(
        &self,
        flags: u32,
    ) -> Result<Option<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1])>, Error> {
        let mut map = self.attn_sg_variants.lock().map_err(|_| dev(&"the attention variants' lock is poisoned"))?;
        if let Some(v) = map.get(&flags) {
            return Ok(Some(v.clone()));
        }
        let Some(source) = attn_sg_source(flags) else { return Ok(None) };
        let built = Self::wgsl_pipelines_as(
            &self.handle,
            "attn_flash_sg_v",
            Cow::Owned(source),
            if flags & 128 == 0 { &[true, true, false, false] } else { &[true, true, false, false, false] },
            ["main"],
            Spirv::SubgroupUniform,
        );
        if let Some(v) = &built {
            map.insert(flags, v.clone());
        }
        Ok(built)
    }

    /// How many `f32` scores [`Device::attn_prefill`]'s tiled path wants in its scratch
    /// (`tokens · heads · tokens`), or 0 where it will not run: off ([`ATTN_TILED_ON`]), no entry,
    /// or outside its shapes (`d % 8 == 0`, `d <= 128`, `heads / kv_heads` dividing 32).
    #[must_use]
    pub fn attn_scores_len(&self, (tokens, heads, kv_heads, d): (usize, usize, usize, usize)) -> usize {
        let on = ATTN_TILED_ON.load(std::sync::atomic::Ordering::Relaxed);
        if !on
            || self.attn_tiled.is_none()
            || tokens == 0
            || tokens > Self::ATTN_PART_KEYS
            || kv_heads == 0
            || !heads.is_multiple_of(kv_heads)
            || heads / kv_heads == 0
            || !32usize.is_multiple_of(heads / kv_heads)
            || d == 0
            || !d.is_multiple_of(8)
            || d > 128
        {
            return 0;
        }
        tokens * heads * tokens
    }

    /// Fast mode's `SwiGLU` over `rows x cols` `bf16` values (`wgsl/swiglu.wgsl`): `h = r(r(e · σ(e))
    /// · g)`, `swiglu_fwd_tc`'s arithmetic, and with [`TWIN_ACT_ON`] its `f16` twin for the product
    /// it feeds. `Ok(false)`, having recorded nothing, without the entry or unless the values are a
    /// multiple of 8.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn swiglu(
        &self,
        (rows, cols): (usize, usize),
        e: &wgpu::Buffer,
        g: &wgpu::Buffer,
        h: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let n = rows * cols;
        let Some((layout, pipelines)) = &self.swiglu_elem else { return Ok(false) };
        if n == 0 || !n.is_multiple_of(8) {
            return Ok(false);
        }
        let groups = u32::try_from(n.div_ceil(8 * 256)).map_err(|_| Error::Geometry)?;
        // Past one dimension's limit the groups go in rows of the limit (the kernel folds `y` in).
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        let (gx, gy) = if groups <= limit { (groups, 1) } else { (limit, groups.div_ceil(limit)) };
        let mut params = [0u8; 32];
        params[0..4].copy_from_slice(&u32::try_from(n).map_err(|_| Error::Geometry)?.to_le_bytes());
        if TWIN_ACT_ON.load(std::sync::atomic::Ordering::Relaxed)
            && let Some((layout_t, [pipeline_t])) = &self.swiglu_twin
            && let Some((twin, stride)) = self.twin_target(rows, cols)?
        {
            let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
            params[4..8].copy_from_slice(&w(cols / 8)?.to_le_bytes());
            params[8..12].copy_from_slice(&w(stride / 2)?.to_le_bytes());
            // As the product that reads it next (down) wants it: as wide as the last one of `cols`.
            let next = self.fed.lock().ok().and_then(|f| f.iter().find(|(k, _)| *k == cols).map(|(_, n)| *n));
            let layout = Self::half_layout(rows, cols, next.unwrap_or(1024));
            params[12..16].copy_from_slice(&u32::from(layout == HalfLayout::Tiles).to_le_bytes());
            A_TILES_RUNS.fetch_add(u64::from(layout == HalfLayout::Tiles), std::sync::atomic::Ordering::Relaxed);
            let bind_group = self.bind_group("swiglu_twin", layout_t, &[e, g, h, &twin], cut(8));
            self.record(pipeline_t, &bind_group, &params, (gx, gy), gpu_time::SWIGLU_ELEM)?;
            *self.twin_note.lock().map_err(|_| dev(&"the twin note's lock is poisoned"))? =
                Some((h.clone(), (rows, cols), twin, layout));
            return Ok(true);
        }
        let bind_group = self.bind_group("swiglu", layout, &[e, g, h], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::SWIGLU_ELEM)?;
        Ok(true)
    }

    /// Whether this device has the `f16` tensor-core GEMM ([`Device::gemm_h`]).
    #[must_use]
    pub fn has_gemm_h(&self) -> bool {
        self.gemm_h.is_some()
    }

    /// Whether this device has [`Device::gemm_hq`] for `Q6_K` (`six`) or `Q4_K` weights.
    #[must_use]
    pub fn has_gemm_hq(&self, six: bool) -> bool {
        if six { self.gemm_hq6.is_some() } else { self.gemm_hq4.is_some() }
    }

    /// [`Device::gemm_h`] with `b` a served `Q4_K` (or, with `six`, re-laid `Q6_K`) `[n, k]`
    /// decoded in the kernel (`wgsl/gemm_hq4.wgsl`, `wgsl/gemm_hq6.wgsl`): the products of
    /// `dq_kq4_h` / `dq_kq6_h` then `gemm_h`, bit for bit, without the `f16` copy. `Ok(false)`,
    /// having recorded nothing, without the entry or unless `n % 64 == 0` and `k % 256 == 0`.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemm_hq(
        &self,
        six: bool,
        (m, n, k): (usize, usize, usize),
        (a, a_layout): (&wgpu::Buffer, HalfLayout),
        codes: &wgpu::Buffer,
        c: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let (entry, name, key) = if six {
            (&self.gemm_hq6, "gemm_hq6", gpu_time::GEMM_HQ6)
        } else {
            (&self.gemm_hq4, "gemm_hq4", gpu_time::GEMM_HQ4)
        };
        let Some((layout, pipelines)) = entry else { return Ok(false) };
        if m == 0 || n == 0 || k == 0 || !n.is_multiple_of(64) || !k.is_multiple_of(256) {
            return Ok(false);
        }
        if !six && self.tile_products((m, k), (a, a_layout), &[(n, codes, c)], key)? {
            return Ok(true);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let rows = Self::gemm_rows(m, n);
        let short = rows < 256;
        let (gx, gy) = (w(n / 64)?, w(m.div_ceil(rows as usize))?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, v) in [w(m)?, w(n)?, w(k)?, 0, 1.0f32.to_bits(), w(Self::half_stride(k))?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let tiles = a_layout == HalfLayout::Tiles;
        if tiles && !gemm_deep(rows) {
            return Err(dev(&"activations in tiles for a product that reads rows"));
        }
        if self.gemm_hq_split((six, tiles), (m, n, k), (gx, gy, rows), &mut params, (a, codes, c), key)? {
            return Ok(true);
        }
        let lanes = in_lane_order(codes);
        let wide = if short || lanes {
            let (pair, deep) = (short && gemm_pair(1), gemm_deep(rows));
            self.gemm_kind(GemmKind { six, grouped: false, split: false, rows, wide: true, pair, deep, lanes, tiles, solo: gemm_solo(m, rows) })?
        } else {
            self.gemm_wide_for(if six { 4 } else { 1 }, n)?
        };
        if short && wide.is_some() {
            GEMM_SHORT_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let name = if lanes && wide.is_some() { "gemm_hq4_lanes" } else { name };
        let (layout, pipelines) = wide.as_ref().map_or((layout, pipelines), |(l, p)| (l, p));
        let bind_group = self.bind_group(name, layout, &[a, codes, c], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), key)?;
        Ok(true)
    }

    /// The rows of the tile a product of `m` rows and `n` columns takes ([`GEMM_SHORT`], [`GEMM_MID`]).
    fn gemm_rows(m: usize, n: usize) -> u32 {
        use std::sync::atomic::Ordering::Relaxed;
        let most = GEMM_SHORT.load(Relaxed) as usize;
        let mid = GEMM_MID.load(Relaxed) && most >= 128;
        match m {
            0..=64 if m <= most && n >= 1024 && gemm_deep(64) => 64,
            _ if n < if m > 64 { MID_NARROW_N.load(Relaxed) as usize } else { GEMM_WIDE_MIN_N } => 256,
            0..=64 if m <= most => 64,
            0..=128 if m <= most => 128,
            129..=256 if mid && n >= MID_WIDE_N.load(Relaxed) as usize => 128,
            _ if mid && m > 256 && (1..=128).contains(&(m % 256)) => 128,
            _ => 256,
        }
    }

    /// A one-token product's kernel on [`crate::kq4::by_lane`]'s order, built from `source` ([`lane_gemv_source`])
    /// under `label` at its first use.
    ///
    /// # Errors
    /// [`Error::Device`] where it does not build: there is no other reader of such a buffer.
    fn lane_gemv(
        &self,
        label: &'static str,
        source: &str,
        storages: &[bool],
    ) -> Result<(wgpu::BindGroupLayout, [wgpu::ComputePipeline; 1]), Error> {
        let mut map = self.lane_gemvs.lock().map_err(|_| dev(&"the lane-order kernels' lock is poisoned"))?;
        map.entry(label)
            .or_insert_with(|| {
                let source = Cow::Owned(lane_gemv_source(source)?);
                Self::wgsl_pipelines_as(&self.handle, label, source, storages, ["main"], Spirv::Wgpu)
            })
            .clone()
            .ok_or_else(|| dev(&format!("{label} did not build, and the weights are in its order")))
    }

    /// The `f16` copy of `x` (`[m, k]` `bf16`, rows [`Self::half_stride`] apart) for a few-token product: the last
    /// one's where it was of the same `x` and nothing has been recorded since (so nothing wrote either), else its
    /// producer's twin ([`TWIN_ON`]), else a conversion into a buffer kept for it.
    fn few_half(&self, (m, k): (usize, usize), x: &wgpu::Buffer) -> Result<Option<wgpu::Buffer>, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        let before = self.recorded.load(Relaxed);
        // A held launch goes first, and shows in the count.
        drop(self.pending()?);
        let quiet = self.recorded.load(Relaxed) == before + 1;
        let last = self.few_half_note.lock().map_err(|_| dev(&"the few-token note's lock is poisoned"))?.take();
        if let Some((at, src, shape, half)) = last
            && quiet
            && at == before
            && src == *x
            && shape == (m, k)
        {
            FEW_HALF_REUSED.fetch_add(1, Relaxed);
            return Ok(Some(half));
        }
        let twin = self.twin_note.lock().map_err(|_| dev(&"the twin note's lock is poisoned"))?.take();
        if let Some((src, shape, twin, HalfLayout::Rows)) = twin
            && src == *x
            && shape == (m, k)
        {
            TWIN_REUSED.fetch_add(1, Relaxed);
            return Ok(Some(twin));
        }
        let bytes = u64::try_from(m * Self::half_stride(k) * 2).map_err(|_| Error::Geometry)?;
        let buf = {
            let mut slot = self.few_half_buf.lock().map_err(|_| dev(&"the few-token copy's lock is poisoned"))?;
            match slot.as_ref() {
                Some(b) if b.size() >= bytes => b.clone(),
                _ => {
                    let b = self.handle.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("few-token f16 copy"),
                        size: bytes,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    });
                    *slot = Some(b.clone());
                    b
                }
            }
        };
        Ok(self.to_half_rows((m, m, k), x, &buf)?.then_some(buf))
    }

    /// `y = x · Wᵀ` for `m` tokens, each weight read once a launch of up to eight (`wgsl/gemv_kq4m.wgsl`,
    /// `wgsl/gemv_kq6m.wgsl`): `W` a served `[n, k]` tensor's blocks (`Q4_K` in [`crate::kq4::by_lane`]'s order, or
    /// with `six` re-laid `Q6_K`), `x` `[m, k]` and `y` `[m, n]` `bf16`. `Ok(false)`, having recorded nothing, past
    /// [`FEW_TOKENS`], for `Q4_K` in the file's order, without the kernels, or unless `n % 8 == 0` and
    /// `k % 256 == 0`.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemv_kq_few(
        &self,
        six: bool,
        (m, n, k): (usize, usize, usize),
        codes: &wgpu::Buffer,
        (x, y): (&wgpu::Buffer, &wgpu::Buffer),
    ) -> Result<bool, Error> {
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        let most_six = if six {
            FEW_SIX
                .load(std::sync::atomic::Ordering::Relaxed)
                .max(FEW_SIX_WIDE.load(std::sync::atomic::Ordering::Relaxed))
        } else {
            FEW_FOUR.load(std::sync::atomic::Ordering::Relaxed)
        };
        let form = few_form();
        let folds = matches!(form, FewForm::Fold | FewForm::Half);
        let few =
            FEW_TOKENS.load(std::sync::atomic::Ordering::Relaxed).min(8).max(most_six.min(if folds { 16 } else { 8 }));
        if self.gemv_kq.is_none() || m < 2 || w(m)? > few || n == 0 || k == 0 {
            return Ok(false);
        }
        let tokens = match m {
            2 if FEW_TWO.load(std::sync::atomic::Ordering::Relaxed) => 2,
            3 if FEW_THREE.load(std::sync::atomic::Ordering::Relaxed) => 3,
            ..=4 => 4,
            _ => 8,
        };
        let wide = FEW_WIDE.load(std::sync::atomic::Ordering::Relaxed) & (tokens / 4) != 0 && n.is_multiple_of(16);
        let grid = w(n / if wide { 16 } else { 8 })?;
        if !n.is_multiple_of(8)
            || !k.is_multiple_of(256)
            || (!six && !in_lane_order(codes))
            || grid > self.handle.limits().max_compute_workgroups_per_dimension
        {
            return Ok(false);
        }
        if folds {
            return self.gemv_few_fold(six, form == FewForm::Half, (m, n, k), codes, (x, y));
        }
        let label = match (six, tokens, wide) {
            (false, 2, _) => "gemv_kq4m2_lanes",
            (true, 2, _) => "gemv_kq6m2",
            (false, 3, _) => "gemv_kq4m3_lanes",
            (true, 3, _) => "gemv_kq6m3",
            (false, 4, false) => "gemv_kq4m4_lanes",
            (false, 4, true) => "gemv_kq4m4w_lanes",
            (false, _, false) => "gemv_kq4m8_lanes",
            (false, _, true) => "gemv_kq4m8w_lanes",
            (true, 4, false) => "gemv_kq6m4",
            (true, 4, true) => "gemv_kq6m4w",
            (true, _, false) => "gemv_kq6m8",
            (true, _, true) => "gemv_kq6m8w",
        };
        let built = {
            let mut map = self.lane_gemvs.lock().map_err(|_| dev(&"the lane-order kernels' lock is poisoned"))?;
            map.entry(if form == FewForm::Bare { bare(label) } else { label })
                .or_insert_with(|| {
                    let source = Cow::Owned(few_source(six, tokens, wide)?);
                    let bare = form == FewForm::Bare && tokens <= 4 && !wide;
                    let how = if bare { Spirv::SubgroupUniform } else { Spirv::Wgpu };
                    Self::wgsl_pipelines_as(&self.handle, label, source, &[true, true, false], ["main"], how)
                })
                .clone()
        };
        let Some((layout, [pipeline])) = built else { return Ok(false) };
        let mut params = [0u8; 32];
        for (i, v) in [w(n)?, w(k)?, w(m)?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group(label, &layout, &[x, codes, y], cut(8));
        let key = if six { gpu_time::GEMV_KQ6M } else { gpu_time::GEMV_KQ4M };
        self.record(&pipeline, &bind_group, &params, (grid, 1), key)?;
        Ok(true)
    }

    /// [`Self::gemv_kq_few`] with the offset in the weight (`wgsl/gemv_few_fold.wgsl`), in `f32` or with `half` in
    /// `f16` sums of 16. Its own rounding; a token's row does not depend on how many run with it.
    fn gemv_few_fold(
        &self,
        six: bool,
        half: bool,
        (m, n, k): (usize, usize, usize),
        codes: &wgpu::Buffer,
        (x, y): (&wgpu::Buffer, &wgpu::Buffer),
    ) -> Result<bool, Error> {
        let w = |v: usize| u32::try_from(v).map_err(|_| Error::Geometry);
        // The least size that holds them ([`FOLD_SIZES`]); tokens past `m` are worked out and not written.
        let Some(at) = FOLD_SIZES.iter().position(|size| *size as usize >= m) else { return Ok(false) };
        let kind = usize::from(six) * 2 + usize::from(half);
        let pair = m > 8 && FEW_PAIR.load(std::sync::atomic::Ordering::Relaxed);
        let tokens = if pair { 8 } else { FOLD_SIZES[at] };
        // Rows a subgroup: the most asked for that divide the weight's rows into whole workgroups.
        let asked = FEW_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        let Some(rows) = [8u32, 4, 2].into_iter().find(|r| *r <= asked && n.is_multiple_of(4 * *r as usize)) else {
            return Ok(false);
        };
        let label = fold_label(kind, tokens, rows, pair);
        let built = {
            let mut map = self.lane_gemvs.lock().map_err(|_| dev(&"the lane-order kernels' lock is poisoned"))?;
            map.entry(label)
                .or_insert_with(|| {
                    let source = Cow::Owned(few_fold_source(six, tokens, half, pair, rows));
                    let how = Spirv::SubgroupUniform;
                    Self::wgsl_pipelines_as(&self.handle, label, source, &[true, true, false], ["main"], how)
                })
                .clone()
        };
        let Some((layout, [pipeline])) = built else { return Ok(false) };
        let copy = if half {
            let Some(copy) = self.few_half((m, k), x)? else { return Ok(false) };
            Some(copy)
        } else {
            None
        };
        let stride = if half { Self::half_stride(k) } else { k };
        if !stride.is_multiple_of(8) {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, v) in [w(n)?, w(k)?, w(m)?, w(stride / 8)?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group(label, &layout, &[copy.as_ref().unwrap_or(x), codes, y], cut(8));
        let key = if six { gpu_time::GEMV_KQ6M } else { gpu_time::GEMV_KQ4M };
        self.record(&pipeline, &bind_group, &params, (w(n / (4 * rows as usize))?, 1), key)?;
        if let Some(copy) = copy {
            let at = self.recorded.load(std::sync::atomic::Ordering::Relaxed);
            *self.few_half_note.lock().map_err(|_| dev(&"the few-token note's lock is poisoned"))? =
                Some((at, x.clone(), (m, k), copy));
        }
        Ok(true)
    }

    /// Whether the kernels a served `Q4_K` model needs can read [`crate::kq4::by_lane`]'s order, and it is asked for
    /// ([`LANE_WEIGHTS`]).
    #[must_use]
    pub fn reads_lane_order(&self) -> bool {
        LANE_WEIGHTS.load(std::sync::atomic::Ordering::Relaxed)
            && self.gemm_hq4.is_some()
            && self.gemm_hq4_g.is_some()
            && self.gemv_kq4v.is_some()
            && self.gemv_x3.is_some()
            && self.gemv_swiglu.is_some()
    }

    /// [`Self::storage`] of `Q4_K` blocks in [`crate::kq4::by_lane`]'s order, marked so ([`LANE_ORDER`]), and with
    /// `wide` as holding scales past the lean tiles' subnormal codes ([`WIDE_SCALES`]).
    #[must_use]
    pub fn storage_lanes(&self, bytes: &[u8], wide: bool) -> wgpu::Buffer {
        self.storage_in_pieces(bytes, if wide { LANE_ORDER | WIDE_SCALES } else { LANE_ORDER })
    }

    /// The products of `m` rows of `a` with one weight, or two or three in one launch, on a lean tile ([`tile`]):
    /// `parts` are `(n, codes, c)`. `Ok(false)`, having recorded nothing, where none takes them.
    fn tile_products(
        &self,
        (m, k): (usize, usize),
        (a, a_layout): (&wgpu::Buffer, HalfLayout),
        parts: &[(usize, &wgpu::Buffer, &wgpu::Buffer)],
        key: u16,
    ) -> Result<bool, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        let on = TILE.load(Relaxed);
        let short = match m {
            1..=16 if on & 1 != 0 && a_layout == HalfLayout::Tiles => true,
            129..=160 if on & 2 != 0 && a_layout == HalfLayout::Rows => false,
            _ => return Ok(false),
        };
        let limits = self.handle.limits();
        let cols: usize = parts.iter().map(|p| p.0).sum();
        if parts.is_empty()
            || parts.len() > 3
            || cols < if short { SHORT_TILE_MIN_N } else { 1024 }
            || !k.is_multiple_of(256)
            || parts.iter().any(|(n, codes, _)| *n == 0 || !n.is_multiple_of(64) || !in_lane_order(codes))
            || !short && limits.max_compute_invocations_per_workgroup.min(limits.max_compute_workgroup_size_x) < 320
        {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let blocks = k / 256;
        let ways = GEMM_SPLITK.load(Relaxed) as usize;
        let grouped = parts.len() > 1;
        let split = !grouped
            && self.splitk_reduce.is_some()
            && ways > 1
            && blocks >= ways
            && cols <= TILE_SPLIT[usize::from(!short)].load(Relaxed) as usize;
        let safe = parts.iter().any(|(_, codes, _)| codes.usage().contains(WIDE_SCALES));
        let tile = tile::Tile { short, grouped, split, safe };
        let grid = w(cols)? / tile.columns();
        if w(m)? > tile.rows() || grid > limits.max_compute_workgroups_per_dimension {
            return Ok(false);
        }
        let label = tile.label();
        let built = {
            let mut map = self.tiles.lock().map_err(|_| dev(&"the lean tiles' lock is poisoned"))?;
            map.entry(tile)
                .or_insert_with(|| {
                    let storages: &[bool] =
                        if grouped { &[true, true, true, true, false, false, false] } else { &[true, true, false] };
                    let source = Cow::Owned(tile.source());
                    Self::wgsl_pipelines_as(&self.handle, label, source, storages, ["main"], Spirv::SubgroupUniform)
                })
                .clone()
        };
        let Some((layout, [pipeline])) = built else { return Ok(false) };
        let words = |v: [u32; 8]| {
            let mut p = [0u8; 32];
            for (i, x) in v.into_iter().enumerate() {
                p[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
            }
            p
        };
        let (one, lda) = (1.0f32.to_bits(), w(Self::half_stride(k))?);
        TILE_RUNS[0].fetch_add(1, Relaxed);
        TILE_RUNS[1].fetch_add(u64::from(safe), Relaxed);
        if grouped {
            // Absent groups: no columns, their bindings the first group's (never read or written).
            let at = |i: usize| parts.get(i).copied().unwrap_or((0, parts[0].1, parts[0].2));
            let (g0, g1, g2) = (at(0), at(1), at(2));
            let params = words([w(m)?, w(g0.0)?, w(k)?, 0, one, w(g1.0)?, w(g2.0)?, lda]);
            let bind_group = self.bind_group(label, &layout, &[a, g0.1, g1.1, g2.1, g0.2, g1.2, g2.2], cut(8));
            self.record(&pipeline, &bind_group, &params, (grid, 1), key)?;
            return Ok(true);
        }
        let (n, codes, c) = parts[0];
        if !split {
            let params = words([w(m)?, w(n)?, w(k)?, 0, one, lda, 0, 0]);
            let bind_group = self.bind_group(label, &layout, &[a, codes, c], cut(8));
            self.record(&pipeline, &bind_group, &params, (grid, 1), key)?;
            return Ok(true);
        }
        let Some((layout_r, [pipeline_r])) = &self.splitk_reduce else { return Ok(false) };
        let per = blocks.div_ceil(ways);
        let splits = blocks.div_ceil(per);
        let part = self.partial_sums(splits * m * n)?;
        let params = words([w(m)?, w(n)?, w(k)?, 0, one, lda, w(per)?, 0]);
        let bind_group = self.bind_group(label, &layout, &[a, codes, &part], cut(8));
        self.record(&pipeline, &bind_group, &params, (grid, w(splits)?), key)?;
        let pairs = w(m * n / 2)?;
        let params = words([pairs, w(splits)?, w(m * n)?, one, 0, 0, 0, 0]);
        let bind_group = self.bind_group("splitk_reduce", layout_r, &[&part, c], cut(8));
        self.record(pipeline_r, &bind_group, &params, (pairs.div_ceil(256), 1), gpu_time::SPLITK_REDUCE)?;
        Ok(true)
    }

    /// The split products' partial sums, at least `floats` of them: one buffer, grown as needed.
    fn partial_sums(&self, floats: usize) -> Result<wgpu::Buffer, Error> {
        let bytes = u64::try_from(floats * 4).map_err(|_| Error::Geometry)?;
        let mut slot = self.split_part.lock().map_err(|_| dev(&"the partial sums' lock is poisoned"))?;
        if let Some(b) = slot.as_ref().filter(|b| b.size() >= bytes) {
            return Ok(b.clone());
        }
        let b = self.handle.create_buffer(&wgpu::BufferDescriptor {
            label: Some("split-k partial sums"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        *slot = Some(b.clone());
        Ok(b)
    }

    /// The product kernel of `kind`, built at its first use; `None` where it did not build.
    fn gemm_kind(&self, kind: GemmKind) -> Result<WidePipeline, Error> {
        let mut map = self.gemm_kinds.lock().map_err(|_| dev(&"the product variants' lock is poisoned"))?;
        let built = map.entry(kind).or_insert_with(|| {
            let label = format!(
                "gemm_hq{}{}{}{}{}{}{}{}{}{}",
                if kind.six { 6 } else { 4 },
                if kind.grouped { "_g" } else { "" },
                if kind.split { "_split" } else { "" },
                match kind.rows {
                    64 => "_r64",
                    128 => "_r128",
                    _ => "",
                },
                if kind.wide { "_wide" } else { "" },
                if kind.pair { "_pair" } else { "" },
                if kind.deep { "_deep" } else { "" },
                if kind.tiles { "_tiles" } else { "" },
                if kind.solo { "_solo" } else { "" },
                if kind.lanes { LANES_LABEL } else { "" }
            );
            let source = Cow::Owned(kind.source()?);
            let storages: &[bool] =
                if kind.grouped { &[true, true, true, true, false, false, false] } else { &[true, true, false] };
            Self::wgsl_pipelines_as(&self.handle, &label, source, storages, ["main"], Spirv::SubgroupUniform)
        });
        Ok(built.clone())
    }

    /// [`GEMM_WIDE`]'s unsplit kernel of `bit` (1, 2 or 4) for a launch of `cols` columns, built at
    /// its first use; `None` where the base kernel runs.
    fn gemm_wide_for(&self, bit: u32, cols: usize) -> Result<WidePipeline, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        if GEMM_WIDE.load(Relaxed) & bit == 0 || cols < GEMM_WIDE_MIN_N {
            return Ok(None);
        }
        let mut map = self.gemm_wide.lock().map_err(|_| dev(&"the wide variants' lock is poisoned"))?;
        let found = map
            .entry(bit)
            .or_insert_with(|| {
                let (label, storages): (_, &[bool]) = match bit {
                    2 => ("gemm_hq4_g_wide", &[true, true, true, true, false, false, false]),
                    4 => ("gemm_hq6_wide", &[true, true, false]),
                    _ => ("gemm_hq4_wide", &[true, true, false]),
                };
                let source = Cow::Owned(if bit == 4 {
                    widened(include_str!("wgsl/gemm_hq6.wgsl").to_owned(), true)?
                } else {
                    gemm_wide_source(bit == 2)?
                });
                Self::wgsl_pipelines_as(&self.handle, label, source, storages, ["main"], Spirv::SubgroupUniform)
            })
            .clone();
        if found.is_some() {
            GEMM_WIDE_RUNS.fetch_add(1, Relaxed);
        }
        Ok(found)
    }

    /// [`Device::gemm_hq`] with `k` split [`GEMM_SPLITK`] ways where its grid has at most
    /// [`SPLITK_MAX_GROUPS`] workgroups: the split variant into the partial sums' scratch, then
    /// `splitk_reduce` into `c`. `Ok(false)`, having recorded nothing, where it does not apply.
    fn gemm_hq_split(
        &self,
        (six, tiles): (bool, bool),
        (m, n, k): (usize, usize, usize),
        (gx, gy, rows): (u32, u32, u32),
        params: &mut [u8; 32],
        (a, codes, c): (&wgpu::Buffer, &wgpu::Buffer, &wgpu::Buffer),
        key: u16,
    ) -> Result<bool, Error> {
        use std::sync::atomic::Ordering::Relaxed;
        let chunks = k / 64;
        let groups = gx as usize * gy as usize;
        let splits = match GEMM_SPLITK.load(Relaxed) as usize {
            fixed if fixed < 2 => return Ok(false),
            _ if groups > SPLITK_MAX_GROUPS.load(Relaxed) as usize => return Ok(false),
            fixed => fixed,
        };
        let Some((layout_r, [pipeline_r])) = &self.splitk_reduce else { return Ok(false) };
        if splits < 2 || chunks < splits || !(m * n).is_multiple_of(2) {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let per = chunks.div_ceil(splits);
        // Every split gets chunks (a last split with none would drain zeros: still right, but wasted).
        let splits = chunks.div_ceil(per);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        let gys = gy * w(splits)?;
        let pairs = w(m * n / 2)?;
        if gys > limit || pairs.div_ceil(256) > limit {
            return Ok(false);
        }
        let short = rows < 256;
        let lanes = in_lane_order(codes);
        let wide = short || lanes || (GEMM_WIDE.load(Relaxed) & 8 != 0 && n >= GEMM_WIDE_MIN_N);
        let pair = short && gemm_pair(1);
        let deep = gemm_deep(rows);
        let variant = self.gemm_kind(GemmKind { six, grouped: false, split: true, rows, wide, pair, deep, lanes, tiles, solo: gemm_solo(m, rows) })?;
        let Some(variant) = variant else { return Ok(false) };
        let part = self.partial_sums(splits * m * n)?;
        // The split's sums unscaled (alpha 1); the reduce applies the product's alpha once.
        let alpha = f32::from_le_bytes([params[16], params[17], params[18], params[19]]);
        params[16..20].copy_from_slice(&1.0f32.to_bits().to_le_bytes());
        params[24..28].copy_from_slice(&w(per)?.to_le_bytes());
        params[28..32].copy_from_slice(&gy.to_le_bytes());
        let (layout_s, [pipeline_s]) = &variant;
        let name = if lanes { "gemm_hq_split_lanes" } else { "gemm_hq_split" };
        let bind_group = self.bind_group(name, layout_s, &[a, codes, &part], cut(8));
        self.record(pipeline_s, &bind_group, params, (gx, gys), key)?;
        let mut rp = [0u8; 32];
        for (i, v) in [pairs, w(splits)?, w(m * n)?, alpha.to_bits()].into_iter().enumerate() {
            rp[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group("splitk_reduce", layout_r, &[&part, c], cut(8));
        self.record(pipeline_r, &bind_group, &rp, (pairs.div_ceil(256), 1), gpu_time::SPLITK_REDUCE)?;
        GEMM_SPLITK_RUNS.fetch_add(1, Relaxed);
        GEMM_WIDE_RUNS.fetch_add(u64::from(wide && !short), Relaxed);
        GEMM_SHORT_RUNS.fetch_add(u64::from(short), Relaxed);
        Ok(true)
    }

    /// Whether this device has [`Device::gemm_hq4_group`].
    #[must_use]
    pub fn has_gemm_hq4_group(&self) -> bool {
        self.gemm_hq4_g.is_some()
    }

    /// [`Device::gemm_hq`] (`Q4_K`) for up to three weights of one `a` in one launch
    /// (`wgsl/gemm_hq4_g.wgsl`): `groups` are `(n, codes, c)`, each output `gemm_hq4`'s bits.
    /// `Ok(false)`, having recorded nothing, without the entry, with no group or more than three,
    /// or unless every `n % 64 == 0` and `k % 256 == 0`.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemm_hq4_group(
        &self,
        (m, k): (usize, usize),
        (a, a_layout): (&wgpu::Buffer, HalfLayout),
        groups: &[(usize, &wgpu::Buffer, &wgpu::Buffer)],
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.gemm_hq4_g else { return Ok(false) };
        if m == 0
            || k == 0
            || !k.is_multiple_of(256)
            || groups.is_empty()
            || groups.len() > 3
            || groups.iter().any(|(n, _, _)| *n == 0 || !n.is_multiple_of(64))
        {
            return Ok(false);
        }
        if self.tile_products((m, k), (a, a_layout), groups, gpu_time::GEMM_HQ4_G)? {
            return Ok(true);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let cols: usize = groups.iter().map(|(n, _, _)| n).sum();
        let rows = Self::gemm_rows(m, cols);
        let short = rows < 256;
        let (gx, gy) = (w(cols / 64)?, w(m.div_ceil(rows as usize))?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        // Absent groups: zero columns, their bindings the first group's (never read or written).
        let at = |i: usize| groups.get(i).copied().unwrap_or((0, groups[0].1, groups[0].2));
        let (g0, g1, g2) = (at(0), at(1), at(2));
        let mut params = [0u8; 32];
        for (i, v) in [w(m)?, w(g0.0)?, w(k)?, 0, 1.0f32.to_bits(), w(g1.0)?, w(g2.0)?, w(Self::half_stride(k))?]
            .into_iter()
            .enumerate()
        {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let tiles = a_layout == HalfLayout::Tiles;
        if tiles && !gemm_deep(rows) {
            return Err(dev(&"activations in tiles for products that read rows"));
        }
        let lanes = in_lane_order(groups[0].1);
        if groups.iter().any(|g| in_lane_order(g.1) != lanes) {
            return Ok(false); // each product alone, by its own order
        }
        let wide = if short || lanes {
            let (pair, deep) = (short && gemm_pair(1), gemm_deep(rows));
            self.gemm_kind(GemmKind { six: false, grouped: true, split: false, rows, wide: true, pair, deep, lanes, tiles, solo: gemm_solo(m, rows) })?
        } else {
            self.gemm_wide_for(2, cols)?
        };
        if short && wide.is_some() {
            GEMM_SHORT_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let (layout, pipelines) = wide.as_ref().map_or((layout, pipelines), |(l, p)| (l, p));
        let name = if lanes && wide.is_some() { "gemm_hq4_g_lanes" } else { "gemm_hq4_g" };
        let bind_group = self.bind_group(name, layout, &[a, g0.1, g1.1, g2.1, g0.2, g1.2, g2.2], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::GEMM_HQ4_G)?;
        Ok(true)
    }

    /// `c = r(a · bᵀ)` on the tensor cores from `f16` operands (`wgsl/gemm_h.wgsl`): `a`
    /// `[mp, Device::half_stride(k)]` ([`Device::to_half_rows`]) with `mp` the rows rounded up to
    /// 256 (padded rows zero), `b` `[n, k]`, `c` `[m, n]` `bf16`.
    /// `Ok(false)`, having recorded nothing, without the entry or unless `n % 64 == 0` and
    /// `k % 16 == 0`.
    ///
    /// # Errors
    /// [`Error::Geometry`] past `u32`; [`Error::Device`] on a validation error.
    pub fn gemm_h(
        &self,
        (m, n, k): (usize, usize, usize),
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        c: &wgpu::Buffer,
    ) -> Result<bool, Error> {
        let Some((layout, pipelines)) = &self.gemm_h else { return Ok(false) };
        if m == 0 || n == 0 || k == 0 || !n.is_multiple_of(64) || !k.is_multiple_of(16) {
            return Ok(false);
        }
        let w = |x: usize| u32::try_from(x).map_err(|_| Error::Geometry);
        let (gx, gy) = (w(n / 64)?, w(m.div_ceil(256))?);
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        if gx > limit || gy > limit {
            return Ok(false);
        }
        let mut params = [0u8; 32];
        for (i, v) in [w(m)?, w(n)?, w(k)?, 0, 1.0f32.to_bits(), w(Self::half_stride(k))?].into_iter().enumerate() {
            params[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        let bind_group = self.bind_group("gemm_h", layout, &[a, b, c], cut(8));
        self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::GEMM_H)?;
        Ok(true)
    }

    /// After a dispatch is recorded: submit now when not batching, or when this submit holds
    /// `chunk` dispatches. The GPU then runs a chunk while the next is recorded and
    /// submitted: wgpu does most of a dispatch's host work (~40 us) at the submit, and one submit a
    /// decode step (~280 dispatches) left the GPU idle for those ~11 ms a token.
    fn after_dispatch(&self, p: &mut Pending) -> Result<(), Error> {
        if !self.batch || (self.chunk != 0 && p.dispatches >= self.chunk) {
            self.flush_locked(p)?;
        }
        Ok(())
    }

    /// Submit every recorded dispatch, then block until all have completed.    ///
    /// # Errors
    /// [`Error::Device`] if the device was lost or reported a validation error.
    pub fn wait(&self) -> Result<(), Error> {
        self.flush()?;
        self.handle.poll(wgpu::PollType::wait_indefinitely()).map(|_| ()).map_err(|e| dev(&format!("poll: {e}")))?;
        self.check()
    }

    /// The pending dispatches, locked, a held norm-and-rope launch ([`HeldRopeNorm`]) recorded
    /// first: whatever the caller records, submits or reads comes after it, as it would have.
    fn pending(&self) -> Result<std::sync::MutexGuard<'_, Pending>, Error> {
        let mut p = self.pending.lock().map_err(|_| dev(&"the pending dispatches' lock is poisoned"))?;
        self.recorded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let held = self.held.lock().map_err(|_| dev(&"the held launch's lock is poisoned"))?.take();
        if let Some(h) = held
            && let Some((layout, pipelines)) = &self.rope_norm
        {
            let b = &h.bufs;
            let bind_group = self.bind_group(
                "rope_norm_at",
                layout,
                &[&b[0], &b[1], &b[2], &b[3], &b[4], &b[5], &b[6], &b[7]],
                cut(8),
            );
            self.record_in(&mut p, &pipelines[0], &bind_group, &h.params, (h.grid, 1), gpu_time::ROPE_NORM)?;
        }
        // A held norm no product took: `rms4` as it was ([`HeldRms`]).
        let norm = self.held_rms.lock().map_err(|_| dev(&"the held norm's lock is poisoned"))?.take();
        if let Some(h) = norm
            && let Some((layout4, pipelines4)) = &self.rms4
        {
            let b = &h.bufs;
            let bind_group = self.bind_group("rms4", layout4, &[&b[0], &b[1], &b[2], &b[3], &b[4], &b[5]], cut(8));
            self.record_in(&mut p, &pipelines4[0], &bind_group, &h.params, (1, 1), gpu_time::RMS4)?;
        }
        // A held head no argmax took: the product as it was ([`HeldHead`]).
        let head = self.held_head.lock().map_err(|_| dev(&"the held head's lock is poisoned"))?.take();
        if let Some(h) = head
            && let Some((layout6, pipelines6)) = &self.gemv_kq6v
        {
            let b = &h.bufs;
            let bind_group = self.bind_group("gemv_kq6v", layout6, &[&b[0], &b[1], &b[2]], cut(8));
            self.record_in(&mut p, &pipelines6[0], &bind_group, &h.params, (h.grid, 1), gpu_time::GEMV_KQ6V)?;
        }
        Ok(p)
    }

    /// The held norm ([`HeldRms`]) if its `y` is `x` and its row `cols` wide, taken (a product folds
    /// it in); else `None`, the held norm left for [`Self::pending`].
    fn take_rms(&self, x: &wgpu::Buffer, cols: usize) -> Result<Option<HeldRms>, Error> {
        let mut slot = self.held_rms.lock().map_err(|_| dev(&"the held norm's lock is poisoned"))?;
        Ok(if slot.as_ref().is_some_and(|h| h.bufs[4] == *x && h.cols == cols) { slot.take() } else { None })
    }

    /// The prepared screen for the head `codes` (`[n, k]`), made (and its `prepare` recorded) on
    /// first use; another head replaces it. `None` where an allocation would not fit the limits.
    fn head_screen_for(
        &self,
        codes: &wgpu::Buffer,
        x: &wgpu::Buffer,
        (n, k): (usize, usize),
    ) -> Result<Option<std::sync::MutexGuard<'_, Option<HeadScreen>>>, Error> {
        let Some((layout, pipelines)) = &self.head_screen_pl else { return Ok(None) };
        let mut slot = self.head_screen.lock().map_err(|_| dev(&"the head screen's lock is poisoned"))?;
        if slot.as_ref().is_some_and(|s| s.codes == *codes && s.shape == (n, k)) {
            return Ok(Some(slot));
        }
        let blocks = (n * k / 256) as u64;
        let max = self.handle.limits().max_storage_buffer_binding_size;
        let plane_bytes = blocks * 128;
        if plane_bytes > max {
            return Ok(None);
        }
        let st = wgpu::BufferUsages::STORAGE;
        let rows = n as u64;
        let s = HeadScreen {
            codes: codes.clone(),
            shape: (n, k),
            plane: self.buffer("head screen plane", plane_bytes, st),
            coef: self.buffer("head screen coefficients", rows * 4, st),
            hi: self.buffer("head screen upper ends", rows * 4, st),
            // Zeroed at creation: the first step's maximum starts below every number.
            tkey: self.buffer("head screen maximum", 16, st),
            part: self.buffer("head screen answers", u64::from(HEAD_KEEP_GROUPS) * 8, st),
        };
        let params = head_params(n, k)?;
        let bind_group = self.bind_group(
            "head_screen",
            layout,
            &[x, codes, &s.plane, &s.coef, &s.hi, &s.tkey, &s.part, &self.dummies[7]],
            false,
        );
        let grid = u32::try_from(n.div_ceil(8)).map_err(|_| Error::Geometry)?;
        self.record(&pipelines[0], &bind_group, &params, (grid, 1), gpu_time::HEAD_PREP)?;
        *slot = Some(s);
        Ok(Some(slot))
    }

    /// Submit the dispatches recorded so far (their params ring written first, in the same
    /// submit), in the order they were recorded. A host write, a readback and a wait come after
    /// one: the host's operations on the queue are ordered against the submits, not against
    /// commands still being recorded.
    ///
    /// # Errors
    /// [`Error::Device`] on a validation error the device reported.
    pub fn flush(&self) -> Result<(), Error> {
        let mut p = self.pending()?;
        self.flush_locked(&mut p)
    }

    fn flush_locked(&self, p: &mut Pending) -> Result<(), Error> {
        // The pass ends before its encoder finishes.
        p.pass = None;
        if let Some(mut encoder) = p.encoder.take() {
            let t0 = cpu_time::start();
            if !p.params.is_empty() {
                self.queue.write_buffer(&self.ring, 0, &p.params);
            }
            let timed = match &self.gpu_time {
                Some(t) if !p.timed.is_empty() => {
                    let q = p.queries();
                    encoder.resolve_query_set(&t.set, 0..q, &t.resolve, 0);
                    encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.staging, 0, u64::from(q) * 8);
                    Some((t, q))
                }
                _ => None,
            };
            self.queue.submit([encoder.finish()]);
            cpu_time::stop(cpu_time::SUBMIT, t0);
            p.params.clear();
            p.dispatches = 0;
            if let Some((t, q)) = timed {
                self.read_timestamps(t, &p.timed, q)?;
            }
            p.timed.clear();
        }
        self.check()
    }

    /// The submit's timestamps read back (waiting for it) into the [`gpu_time`] window.
    fn read_timestamps(&self, t: &gpu_time::Timer, timed: &[u16], q: u32) -> Result<(), Error> {
        let (tx, rx) = std::sync::mpsc::channel();
        let size = u64::from(q) * 8;
        t.staging.map_async(wgpu::MapMode::Read, ..size, move |r| {
            let _ = tx.send(r);
        });
        self.handle.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| dev(&format!("poll: {e}")))?;
        rx.recv().map_err(|e| dev(&format!("map: {e}")))?.map_err(|e| dev(&format!("map: {e}")))?;
        let ticks: Vec<u64> = {
            let view = t.staging.get_mapped_range(..size).map_err(|e| dev(&format!("mapped range: {e}")))?;
            view.as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect()
        };
        t.staging.unmap();
        gpu_time::add(t, timed, &ticks);
        Ok(())
    }

    /// The validation error the device reported since the last check, as [`Error::Device`].
    fn check(&self) -> Result<(), Error> {
        let reported = self.failed.lock().map_err(|_| dev(&"the error slot's lock is poisoned"))?.take();
        match reported {
            Some(e) => Err(dev(&e)),
            None => Ok(()),
        }
    }

    fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.handle.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Allocate the device buffers for a `[rows, cols]` problem and upload `x` and `w`.
    ///
    /// # Errors
    /// Shape errors from [`validate_forward`].
    pub fn rms_norm_buffers_f32(&self, rows: usize, cols: usize, x: &[f32], w: &[f32]) -> Result<Buffers, Error> {
        validate_forward(rows, cols, x.len(), w.len(), rows * cols, rows)?;
        let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
        let init = |label: &str, data: &[u8]| {
            self.handle.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let out = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        Ok(Buffers {
            rows,
            cols,
            x: init("x", &bytes(x)),
            w: init("w", &bytes(w)),
            y: self.buffer("y", (rows * cols * 4) as u64, out),
            rstd: self.buffer("rstd", (rows * 4) as u64, out),
            params: self.buffer("params", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
        })
    }

    /// `RMSNorm` forward, `f32`, on device [`Buffers`] — zero-copy: writes the 16-byte params
    /// uniform, binds, and dispatches `rows` workgroups. Returns as soon as the work is
    /// submitted; [`Device::wait`] or a readback synchronises.
    ///
    /// # Errors
    /// Shape errors if `rows`/`cols` disagree with the buffers; [`Error::Device`] on a
    /// validation error from the driver.
    pub fn rms_norm_forward_f32(
        &self,
        variant: Variant,
        rows: usize,
        cols: usize,
        b: &Buffers,
        eps: f32,
    ) -> Result<(), Error> {
        if rows != b.rows || cols != b.cols {
            return Err(Error::ShapeMismatch);
        }
        let rows_u32 = u32::try_from(rows).map_err(|_| Error::Geometry)?;
        let cols_u32 = u32::try_from(cols).map_err(|_| Error::Geometry)?;
        if rows_u32 > self.handle.limits().max_compute_workgroups_per_dimension {
            return Err(Error::Geometry);
        }
        let params = Params { rows: rows_u32, cols: cols_u32, variant: variant as u32, eps };
        // Its own submit, after every dispatch recorded before it.
        self.flush()?;
        self.queue.write_buffer(&b.params, 0, &params.bytes());
        let bind_group = self.handle.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rms_norm"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: b.x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: b.w.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.y.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b.rstd.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b.params.as_entire_binding() },
            ],
        });
        let scope = self.handle.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder =
            self.handle.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rms_norm") });
        {
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("rms_norm"), timestamp_writes: None });
            pass.set_pipeline(&self.rms_norm_f32);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(rows_u32, 1, 1);
        }
        self.queue.submit([encoder.finish()]);
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(dev(&format!("dispatch: {e}")));
        }
        RMS_NORM_FORWARD.record(Lowering::SpirV, rows as u64, (rows * cols) as u64, traffic::<f32>(rows, cols));
        Ok(())
    }

    /// Read `len` `f32` back from a device buffer (a staging copy plus a map — the priced path).
    ///
    /// # Errors
    /// [`Error::Device`] if the map fails.
    pub fn read_f32(&self, src: &wgpu::Buffer, len: usize) -> Result<Vec<f32>, Error> {
        Ok(self.read(src, len * 4)?.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// Read `n` bytes back from a buffer (a staging copy plus a map — the priced path), after
    /// every dispatch submitted before it.
    ///
    /// # Errors
    /// [`Error::Device`] if the map fails.
    pub fn read(&self, src: &wgpu::Buffer, n: usize) -> Result<Vec<u8>, Error> {
        let t0 = cpu_time::start();
        let r = self.read_inner(src, n);
        cpu_time::stop(cpu_time::READ, t0);
        r
    }

    fn read_inner(&self, src: &wgpu::Buffer, n: usize) -> Result<Vec<u8>, Error> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let size = (n.next_multiple_of(4)) as u64;
        let staging = self.buffer("staging", size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        // The copy recorded after every pending dispatch, and submitted with them.
        {
            let mut p = self.pending()?;
            p.encoder(&self.handle).copy_buffer_to_buffer(src, 0, &staging, 0, size);
            self.flush_locked(&mut p)?;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, .., move |r| {
            let _ = tx.send(r);
        });
        self.wait()?;
        rx.recv().map_err(|e| dev(&format!("map: {e}")))?.map_err(|e| dev(&format!("map: {e}")))?;
        let out = {
            let view = staging.get_mapped_range(..).map_err(|e| dev(&format!("mapped range: {e}")))?;
            view[..n].to_vec()
        };
        staging.unmap();
        Ok(out)
    }

    /// Overwrite the start of storage buffer `dst` with `bytes` (padded to a whole word): after
    /// every dispatch recorded so far, before every later one.
    ///
    /// With dispatches pending, a small write (up to [`INLINE_WRITE`] bytes) is a staging buffer
    /// created holding the bytes and a copy recorded into the pending encoder, in order with the
    /// dispatches around it. A queue write lands before the commands of the submit it rides with,
    /// so it needed a submit first, and a decode step made one a layer (the attention's index
    /// words: 36 submits a token at ~195 us each, and the GPU drained between them).
    pub fn write_storage(&self, dst: &wgpu::Buffer, bytes: &[u8]) {
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().next_multiple_of(4).max(4), 0);
        if let Ok(mut p) = self.pending() {
            if p.encoder.is_some() && padded.len() <= INLINE_WRITE && self.inline_writes {
                let staging = self.handle.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("inline write"),
                    contents: &padded,
                    usage: wgpu::BufferUsages::COPY_SRC,
                });
                p.encoder(&self.handle).copy_buffer_to_buffer(&staging, 0, dst, 0, padded.len() as u64);
                return;
            }
            // A validation error stays reported: the next flush or wait returns it.
            if p.encoder.is_some()
                && let Err(e) = self.flush_locked(&mut p)
                && let Ok(mut g) = self.failed.lock()
            {
                g.get_or_insert(last_vulkan_error().unwrap_or_else(|| e.to_string()));
            }
        }
        self.queue.write_buffer(dst, 0, &padded);
    }

    /// A storage buffer holding `bytes` (padded to a whole word, at least one).
    #[must_use]
    pub fn storage(&self, bytes: &[u8]) -> wgpu::Buffer {
        if bytes.len() >= STAGED_UPLOAD {
            return self.storage_in_pieces(bytes, wgpu::BufferUsages::empty());
        }
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().next_multiple_of(4).max(4), 0);
        self.handle.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("storage"),
            contents: &padded,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        })
    }

    /// [`Self::storage`] for a large tensor, its staging memory given back as the load goes.
    ///
    /// `wgpu` keeps every upload's staging copy until a submit completes, and the driver puts
    /// those copies in the card's own memory: a model loaded without a submit held its weights
    /// twice (Qwen3-4B peaked 2 GB over its resting size, and the 8B ran out of an 8 GB card).
    /// A buffer the card cannot hold is reported by the next flush or wait, not by a panic.
    fn storage_in_pieces(&self, bytes: &[u8], mark: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = bytes.len().next_multiple_of(4);
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST | mark;
        let buffer = self.buffer("storage", size as u64, usage);
        let mut at = 0;
        for piece in bytes.chunks(UPLOAD_PIECE) {
            if piece.len().is_multiple_of(4) {
                self.queue.write_buffer(&buffer, at, piece);
            } else {
                let mut last = piece.to_vec();
                last.resize(piece.len().next_multiple_of(4), 0);
                self.queue.write_buffer(&buffer, at, &last);
            }
            at += piece.len() as u64;
            let relaxed = std::sync::atomic::Ordering::Relaxed;
            let held = self.staged_bytes.fetch_add(piece.len(), relaxed) + piece.len();
            if held >= STAGED_MAX {
                self.staged_bytes.store(0, relaxed);
                self.queue.submit([]);
                // A lost device is reported by the next flush or wait.
                let _ = self.handle.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        buffer
    }

    /// A zero-filled storage buffer of at least `n` bytes.
    ///
    /// # Errors
    /// [`Error::Device`] where the card has no room for it. Said here, not by the next submit: the caller can make room
    /// and ask again, and a buffer that was never made is not pooled and handed out for good.
    pub fn storage_zeros(&self, n: usize) -> Result<wgpu::Buffer, Error> {
        let scope = self.handle.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = self.buffer(
            "storage",
            (n.next_multiple_of(4).max(4)) as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        match pollster::block_on(scope.pop()) {
            Some(e) => Err(dev(&format!("no room on the card for {n} bytes: {e}"))),
            None => Ok(buffer),
        }
    }

    /// Copy `n` bytes of `word`-byte elements between storage buffers, on the queue. A copy of
    /// 2-byte words that is not 4-byte aligned (Vulkan's copy granularity) runs as a `COPY`
    /// dispatch of the `bf16` entry instead.
    ///
    /// # Errors
    /// [`Error::Geometry`] if a range is not aligned to its word size; [`Error::Device`] on a
    /// validation error.
    pub fn copy(
        &self,
        word: usize,
        src: &wgpu::Buffer,
        src_at: usize,
        dst: &wgpu::Buffer,
        dst_at: usize,
        n: usize,
    ) -> Result<(), Error> {
        if word == 0 || !src_at.is_multiple_of(word) || !dst_at.is_multiple_of(word) || !n.is_multiple_of(word) {
            return Err(Error::Geometry);
        }
        let unaligned = !src_at.is_multiple_of(4) || !dst_at.is_multiple_of(4) || !n.is_multiple_of(4);
        // Cut 10: a small copy between two buffers as the same `COPY` dispatch, recorded in the
        // open compute pass, where a queue copy ended the pass (and the next dispatch began
        // another: a pass's bookkeeping allocations each way).
        let in_pass = cut(10) && self.batch && self.one_pass && n <= INLINE_WRITE && src != dst;
        if unaligned || in_pass {
            if unaligned && word != 2 {
                return Err(Error::Geometry);
            }
            let words = |b: usize| u32::try_from(b / 2).map_err(|_| Error::Geometry);
            let count = words(n)?;
            let mut params = [0u8; 32];
            params[0..4].copy_from_slice(&row::COPY.to_le_bytes());
            params[4..8].copy_from_slice(&count.to_le_bytes());
            params[12..16].copy_from_slice(&words(src_at)?.to_le_bytes());
            params[16..20].copy_from_slice(&words(dst_at)?.to_le_bytes());
            let mut slots: [Option<&wgpu::Buffer>; 11] = [None; 11];
            slots[0] = Some(src);
            slots[3] = Some(dst);
            // A bit copy: either 16-bit entry moves the words unchanged.
            return self.row_dispatch("bf16", count.div_ceil(row::COPY_TILE), &params, slots);
        }
        // A large aligned copy as a dispatch in the open pass ([`COPY_V4_ON`]), where the queue copy
        // below ends it.
        if self.batch
            && self.one_pass
            && src != dst
            && src_at.is_multiple_of(16)
            && dst_at.is_multiple_of(16)
            && n.is_multiple_of(16)
            && COPY_V4_ON.load(std::sync::atomic::Ordering::Relaxed)
            && let Some((layout, pipelines)) = &self.copy_v4
        {
            let w = |b: usize| u32::try_from(b / 16).map_err(|_| Error::Geometry);
            let words = w(n)?;
            let limit = self.handle.limits().max_compute_workgroups_per_dimension;
            let groups = words.div_ceil(256);
            let (gx, gy) = (groups.min(limit), groups.div_ceil(limit.max(1)));
            if gy <= limit {
                let mut params = [0u8; 32];
                for (i, x) in [words, w(src_at)?, w(dst_at)?, gx * 256].into_iter().enumerate() {
                    params[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
                }
                let bind_group = self.bind_group("copy_v4", layout, &[src, dst], cut(8));
                self.record(&pipelines[0], &bind_group, &params, (gx, gy), gpu_time::COPY_V4)?;
                COPY_V4_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Ok(());
            }
        }
        // Recorded in order with the dispatches around it.
        let mut p = self.pending()?;
        p.encoder(&self.handle).copy_buffer_to_buffer(src, src_at as u64, dst, dst_at as u64, n as u64);
        if !self.batch {
            self.flush_locked(&mut p)?;
        }
        Ok(())
    }

    /// One launch of the SPIR-V `row_<dtype>` entry (`f32`, `bf16`, `f16`): `grid`
    /// workgroups, the eleven slots of `kernel::row` (`None` binds the unused-slot buffer) and
    /// the 32 launch bytes.
    ///
    /// # Errors
    /// [`Error::Device`] on a validation error.
    pub fn row_dispatch(
        &self,
        dtype: &str,
        grid: u32,
        params: &[u8; 32],
        slots: [Option<&wgpu::Buffer>; 11],
    ) -> Result<(), Error> {
        let limit = self.handle.limits().max_compute_workgroups_per_dimension;
        let t0 = cpu_time::start();
        let buffers: [&wgpu::Buffer; 11] = std::array::from_fn(|i| slots[i].unwrap_or(&self.dummies[i]));
        let bind_group = self.bind_group("row", &self.row_layout, &buffers, cut(9));
        cpu_time::stop(cpu_time::BIND, t0);
        let i = match dtype {
            "bf16" => 1,
            "f16" => 2,
            _ => 0,
        };
        let op = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
        let pipeline = if mylodon_core::kernel::row::is_gemm(op) {
            &self.gemm[i]
        } else if mylodon_core::kernel::row::is_gemv(op) && self.split_gemv {
            &self.gemv[i]
        } else if mylodon_core::kernel::row::is_gemv_many(op) && self.split_gemv {
            &self.gemvm[i]
        } else if mylodon_core::kernel::row::is_attn_forward(op) && self.split_attn {
            &self.attn[i]
        } else {
            [&self.row_f32, &self.row_bf16, &self.row_f16][i]
        };
        let stride = self.stride as usize;
        let mut p = self.pending()?;
        // A grid past the per-dimension limit runs as consecutive dispatches, each told its
        // first block in the params' last word, each with its own slot of the ring.
        let mut base = 0u32;
        while base < grid {
            let count = (grid - base).min(limit);
            if self.full(&p) {
                self.flush_locked(&mut p)?;
            }
            let at = p.dispatches as usize * stride;
            p.params.resize(at + stride, 0);
            p.params[at..at + 32].copy_from_slice(params);
            p.params[at + 28..at + 32].copy_from_slice(&base.to_le_bytes());
            let offset = u32::try_from(at).map_err(|_| Error::Geometry)?;
            let t0 = cpu_time::start();
            let key = u16::try_from(op).unwrap_or(u16::MAX).min(gpu_time::WGSL - 1);
            self.dispatch_in_pass(&mut p, pipeline, &bind_group, offset, (count, 1), key);
            cpu_time::stop(cpu_time::ENCODE, t0);
            base += count;
            self.after_dispatch(&mut p)?;
        }
        Ok(())
    }

    /// `RMSNorm` forward, `f32`, on **host** slices: upload, dispatch, read back. The priced
    /// path; use [`Device::rms_norm_forward_f32`] on [`Buffers`] you keep.
    ///
    /// # Errors
    /// As [`Device::rms_norm_buffers_f32`], [`Device::rms_norm_forward_f32`] and [`Device::read_f32`].
    #[expect(clippy::too_many_arguments, reason = "mirrors the Triton signature one-for-one")]
    pub fn rms_norm_forward_f32_host(
        &self,
        variant: Variant,
        rows: usize,
        cols: usize,
        x: &[f32],
        w: &[f32],
        eps: f32,
        y: &mut [f32],
        rstd: &mut [f32],
    ) -> Result<(), Error> {
        validate_forward(rows, cols, x.len(), w.len(), y.len(), rstd.len())?;
        let b = self.rms_norm_buffers_f32(rows, cols, x, w)?;
        self.rms_norm_forward_f32(variant, rows, cols, &b, eps)?;
        y.copy_from_slice(&self.read_f32(&b.y, rows * cols)?);
        rstd.copy_from_slice(&self.read_f32(&b.rstd, rows)?);
        Ok(())
    }
}

