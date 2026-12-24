//! The `Q4_K` prompt products' lean tiles: the bits of [`super::deep_tile`]'s and
//! [`super::mid_tile`]'s at 154 instructions a lane for 64 of `k` where the 16-row tile ran 317,
//! and 228 where the 128-row one ran 477.
//!
//! What went, counted in the driver's machine code: the clamps on indices of shared memory (each proved below); a
//! branch always taken, after which the driver merges a lane's shared loads and stores into 16-byte ones; an exact
//! conversion of each code (a code four bits up a half's mantissa is the subnormal `f16` `c · 2^-18`, so the scale
//! carries `2^18`); and the header read and address worked out again for each 64 of `k` (a whole block a pass).
//!
//! Two shapes. For at most 16 rows of `a`: one subgroup a workgroup, 16 columns, 5.6 KB of shared memory. For at most
//! 160: ten subgroups of 16 rows on 64 columns, so 129 to 160 tokens unpack each weight once where two tiles of 128
//! rows unpacked it twice.

use std::fmt::Write as _;

/// Which tile, and which of its forms.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[expect(clippy::struct_excessive_bools, reason = "independent forms of one kernel")]
pub(super) struct Tile {
    /// Up to 16 rows of `a` ([`super::HalfLayout::Tiles`]), else up to 160 ([`super::HalfLayout::Rows`]).
    pub short: bool,
    /// Up to three weights of one `a`, by the workgroup.
    pub grouped: bool,
    /// Grid row `y` sums blocks `y · per ..` of `k` into `f32` partial sums. Not with `grouped`.
    pub split: bool,
    /// A scale too large for the subnormal codes: they are converted ([`super::WIDE_SCALES`]).
    pub safe: bool,
}

/// `vec4<f16>`s from one column of the shared weights to the next: 64 weights and 8 more, so that columns do not
/// meet on a bank.
const STRIDE: u32 = 18;

/// Between one chunk's stores to shared memory and its loads.
const SYNC: &str = "workgroupBarrier();";

impl Tile {
    /// The most rows of `a` it takes.
    pub fn rows(self) -> u32 {
        if self.short { 16 } else { 160 }
    }

    /// Columns a workgroup.
    pub fn columns(self) -> u32 {
        if self.short { 16 } else { 64 }
    }

    /// Its label ([`super::LANES_LABEL`] last: every form reads that order).
    pub fn label(self) -> &'static str {
        match (self.short, self.grouped, self.split) {
            (true, false, false) => "tile16_lanes",
            (true, true, _) => "tile16_g_lanes",
            (true, false, true) => "tile16_split_lanes",
            (false, false, false) => "tile160_lanes",
            (false, true, _) => "tile160_g_lanes",
            (false, false, true) => "tile160_split_lanes",
        }
    }

    /// The kernel. Indices are not clamped (`@index-unchecked`): with `half` the `vec4`s of one of `sb`'s two buffers
    /// (`columns · STRIDE`), a store is at most `half + (columns - 1) · 18 + 15`, a cooperative load ends at the same,
    /// both below `2 · half`; `so` is 256 a subgroup, read and written below that.
    pub fn source(self) -> String {
        let (subgroups, columns) = if self.short { (1, 16) } else { (10, 64) };
        let half = columns * STRIDE;
        let mut s = String::from("// @index-unchecked\nenable f16;\nenable wgpu_cooperative_matrix;\n");
        self.bindings(&mut s);
        let _ = write!(
            s,
            "var<workgroup> sb: array<vec4<f16>, {}>;\nvar<workgroup> so: array<f32, {}>;\n{}",
            2 * half,
            256 * subgroups,
            include_str!("../wgsl/tile_q4.wgsl")
        );
        let (code, scale) = if self.safe {
            // Exact: 1024 + c, less 1024.
            (
                ["w", "(w >> 8u)", "(w >> 4u)", "(w >> 12u)"]
                    .map(|v| format!("h2(({v} & 0x000f000fu) | 0x64006400u) - 1024.0h")),
                "h2(h.x).x",
            )
        } else {
            // The subnormal `c · 2^-18`; the scale's `2^18` in `f32` (a constant past `f16`, and `d` may be subnormal).
            (
                ["(w << 6u)", "(w >> 2u)", "(w << 2u)", "(w >> 6u)"].map(|v| format!("h2({v} & 0x03c003c0u)")),
                "f16(unpack2x16float(h.x).x * 262144.0)",
            )
        };
        for (name, e, d) in [("lo4", &code[0], &code[1]), ("hi4", &code[2], &code[3])] {
            let _ = writeln!(
                s,
                "fn {name}(at: u32, w: u32, s: vec2<f16>, o: vec2<f16>) {{\n    let ve = fma({e}, s, o);\n    let vd = fma({d}, s, o);\n    sb[at] = vec4<f16>(ve.x, vd.x, ve.y, vd.y);\n}}"
            );
        }
        let _ = writeln!(
            s,
            "// Lane `t`'s 32 weights of chunk `ch` (64 of `k`) of its block.\nfn store(t: u32, ch: u32, half: u32, h: vec4<u32>, q: vec4<u32>) {{
    let sm = scales(h, ch);
    let s = (h2(sm.x | 0x64006400u) - 1024.0h) * {scale};
    let o = (h2(sm.y | 0x64006400u) - 1024.0h) * -h2(h.x).y;
    let at = half + (t / 2u) * {STRIDE}u + 4u * (t & 1u);
    lo4(at, q.x, s.xx, o.xx);
    lo4(at + 1u, q.y, s.xx, o.xx);
    lo4(at + 2u, q.z, s.xx, o.xx);
    lo4(at + 3u, q.w, s.xx, o.xx);
    hi4(at + 8u, q.x, s.yy, o.yy);
    hi4(at + 9u, q.y, s.yy, o.yy);
    hi4(at + 10u, q.z, s.yy, o.yy);
    hi4(at + 11u, q.w, s.yy, o.yy);
}}"
        );
        self.main(&mut s, subgroups, columns, half);
        s
    }

    fn bindings(self, s: &mut String) {
        *s += if self.grouped {
            // `gemm_hq4_g.wgsl`'s words and bindings.
            "struct P { m: u32, n0: u32, k: u32, acc: u32, alpha: f32, n1: u32, n2: u32, lda: u32 }
@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> b1: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> b2: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> c0: array<u32>;
@group(0) @binding(5) var<storage, read_write> c1: array<u32>;
@group(0) @binding(6) var<storage, read_write> c2: array<u32>;
@group(0) @binding(7) var<uniform> p: P;
fn wd(g: u32, i: u32) -> vec4<u32> {
    if g == 0u { return b0[i]; }
    if g == 1u { return b1[i]; }
    return b2[i];
}
fn put(g: u32, i: u32, v0: f32, v1: f32) {
    let v = bf(p.alpha * v0) | (bf(p.alpha * v1) << 16u);
    if g == 0u { c0[i / 2u] = v; } else if g == 1u { c1[i / 2u] = v; } else { c2[i / 2u] = v; }
}
"
        } else {
            "struct P { m: u32, n: u32, k: u32, acc: u32, alpha: f32, lda: u32, per: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> p: P;
fn wd(g: u32, i: u32) -> vec4<u32> {
    return b[i];
}
"
        };
        if !self.grouped {
            *s += if self.split {
                "@group(0) @binding(2) var<storage, read_write> c: array<f32>;
fn put(g: u32, i: u32, v0: f32, v1: f32) {
    c[i] = v0;
    c[i + 1u] = v1;
}
"
            } else {
                "@group(0) @binding(2) var<storage, read_write> c: array<u32>;
fn put(g: u32, i: u32, v0: f32, v1: f32) {
    c[i / 2u] = bf(p.alpha * v0) | (bf(p.alpha * v1) << 16u);
}
"
            };
        }
    }

    /// Which lanes unpack chunk `ch`: all 32, or lanes 0-127 the even ones and 128-255 the odd (the rest none).
    fn mine(self, ch: u32) -> String {
        if self.short { "true".to_owned() } else { format!("turn == {}u", ch % 2) }
    }

    /// The code words a lane holds of a block: its chunks' own, so two where the lanes take chunks in turn.
    fn held(self) -> u32 {
        if self.short { 4 } else { 2 }
    }

    /// A block's header and a lane's code words of it into `{to}h` and `{to}q0` on, by the lanes that unpack it.
    fn load(self, s: &mut String, pad: &str, to: &str) {
        let _ = writeln!(s, "{pad}if {} {{", if self.short { "true" } else { "turn < 2u" });
        let _ = writeln!(s, "{pad}    {to}h = wd(g, at + r);");
        for q in 0..self.held() {
            let unit = if self.short { format!("{}u", 16 + 32 * q) } else { format!("{}u + 32u * turn", 16 + 64 * q) };
            let _ = writeln!(s, "{pad}    {to}q{q} = wd(g, at + {unit} + u);");
        }
        let _ = writeln!(s, "{pad}}}");
    }

    /// `var`s for them.
    fn words(self, pad: &str, to: &str) -> String {
        let mut s = format!("{pad}var {to}h: vec4<u32>;\n");
        for q in 0..self.held() {
            let _ = writeln!(s, "{pad}var {to}q{q}: vec4<u32>;");
        }
        s
    }

    /// Chunk `ch`'s four steps of 16 along `k`, its weights in shared memory from `cur`; padding rows' subgroups skip.
    fn products(self, s: &mut String, ch: u32, blocks: u32, cur: u32) {
        if !self.short {
            *s += "        if live {\n";
        }
        for i in 0..4u32 {
            let from = if self.short {
                format!("(kk / 16u + {}u) * 256u], 16u", 4 * ch + i)
            } else {
                format!("row0 * lda + kk + {}u], lda", 64 * ch + 16 * i)
            };
            let _ = writeln!(s, "        {{\n            let a0 = coopLoadT<coop_mat16x16<f16, A>>(&a[{from});");
            for j in 0..blocks {
                let b = cur + 16 * STRIDE * j + 4 * i;
                let _ = writeln!(
                    s,
                    "            let b_{j} = coopLoad<coop_mat16x16<f16, B>>(&sb[{b}u], {STRIDE}u);\n            c_{j} = coopMultiplyAdd(a0, b_{j}, c_{j});"
                );
            }
            *s += "        }\n";
        }
        if !self.short {
            *s += "        }\n";
        }
    }

    fn main(self, s: &mut String, subgroups: u32, columns: u32, half: u32) {
        // The columns' accumulators a subgroup: its own 16, or the tile's 64.
        let blocks = columns / 16;
        let _ = writeln!(
            s,
            "@compute @workgroup_size({})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) ti: u32) {{
    let k = p.k;
    let sg = ti / 32u;
    let l = ti % 32u;
    let t = ti % 128u;
    let turn = ti / 128u;
    let row0 = sg * 16u;
    var g = 0u;
    var col = wg.x * {columns}u;",
            32 * subgroups
        );
        *s += if self.grouped {
            "    var n = p.n0;
    if col >= p.n0 {
        col -= p.n0;
        g = 1u;
        n = p.n1;
        if col >= p.n1 {
            col -= p.n1;
            g = 2u;
            n = p.n2;
        }
    }
"
        } else {
            "    let n = p.n;\n"
        };
        *s += if self.split {
            "    let k0 = wg.y * p.per * 256u;\n    let k1 = min(k, k0 + p.per * 256u);\n"
        } else {
            "    let k0 = 0u;\n    let k1 = k;\n"
        };
        let _ = writeln!(
            s,
            "    let row = col + t / 2u;
    let r = row % 16u;
    let u = r * 2u + (t & 1u);
    var at = ((row / 16u) * (k / 256u) + k0 / 256u) * 144u;"
        );
        if !self.short {
            *s += "    let live = row0 < p.m;\n    let lda = select(p.lda, k, p.lda == 0u);\n";
        }
        for j in 0..blocks {
            let _ = writeln!(s, "    var c_{j}: coop_mat16x16<f32, C>;");
        }
        *s += &self.words("    ", "");
        self.load(s, "    ", "");
        let _ = writeln!(s, "    if {} {{ store(t, 0u, 0u, h, q0); }}\n    {SYNC}", self.mine(0));
        *s += "    for (var kk = k0; kk < k1; kk += 256u) {\n";
        *s += &self.words("        ", "next_");
        *s += "        let more = kk + 256u < k1;\n        if more {\n            at += 144u;\n";
        self.load(s, "            ", "next_");
        *s += "        }\n";
        for ch in 0..4u32 {
            let (cur, next) = (half * (ch % 2), half * (1 - ch % 2));
            self.products(s, ch, blocks, cur);
            if ch < 3 {
                let _ = writeln!(
                    s,
                    "        if {} {{ store(t, {}u, {next}u, h, q{}); }}",
                    self.mine(ch + 1),
                    ch + 1,
                    (ch + 1) * self.held() / 4
                );
            } else {
                let _ = writeln!(
                    s,
                    "        if more {{ if {} {{ store(t, 0u, {next}u, next_h, next_q0); }} }}",
                    self.mine(0)
                );
            }
            let _ = writeln!(s, "        {SYNC}");
        }
        *s += "        h = next_h;\n";
        for q in 0..self.held() {
            let _ = writeln!(s, "        q{q} = next_q{q};");
        }
        *s += "    }\n";
        self.drain(s, blocks);
        *s += "}\n";
    }

    /// Each 16 x 16 block of sums out through its subgroup's 256 floats, two outputs a lane a turn.
    fn drain(self, s: &mut String, blocks: u32) {
        let out = if self.split { "((wg.y * p.m + row0 + rr) * n + gc)" } else { "((row0 + rr) * n + gc)" };
        for j in 0..blocks {
            let _ = writeln!(
                s,
                "    coopStoreT(c_{j}, &so[sg * 256u], 16u);
    {SYNC}
    for (var j = 0u; j < 4u; j++) {{
        let e = l + j * 32u;
        let rr = e / 8u;
        let wc = (e % 8u) * 2u;
        let gc = col + {}u + wc;
        if row0 + rr < p.m {{
            put(g, {out}, so[sg * 256u + rr * 16u + wc], so[sg * 256u + rr * 16u + wc + 1u]);
        }}
    }}
    {SYNC}",
                16 * j
            );
        }
    }
}

