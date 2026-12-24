
struct P {
    n: u32,
    k: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> x4: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn widen(w0: u32, w1: u32) -> vec4<f32> {
    return vec4<f32>(lo(w0), hi(w0), lo(w1), hi(w1));
}

fn xsum(v: vec4<f32>) -> f32 {
    return (v.x + v.y) + (v.z + v.w);
}

struct XRun {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
    s: vec4<f32>,
}

fn xrun(xi: u32) -> XRun {
    let xa = x4[xi];
    let xb = x4[xi + 1u];
    let v0 = widen(xa.x, xa.y);
    let v1 = widen(xa.z, xa.w);
    let v2 = widen(xb.x, xb.y);
    let v3 = widen(xb.z, xb.w);
    return XRun(v0, v1, v2, v3, vec4<f32>(xsum(v0), xsum(v1), xsum(v2), xsum(v3)));
}

fn word_dot(ql: u32, qh: u32, v: vec4<f32>, s: f32) -> vec2<f32> {
    let q = (ql & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4u);
    let d = f32(q & 63u) * v.x + f32((q >> 8u) & 63u) * v.y + f32((q >> 16u) & 63u) * v.z + f32(q >> 24u) * v.w;
    return vec2<f32>(d, s);
}

fn run_dot(ql: vec4<u32>, qh: vec4<u32>, nib: u32, sh: u32, r: XRun) -> vec2<f32> {
    return word_dot(ql.x >> nib, qh.x >> sh, r.v0, r.s.x) + word_dot(ql.y >> nib, qh.y >> sh, r.v1, r.s.y)
        + word_dot(ql.z >> nib, qh.z >> sh, r.v2, r.s.z) + word_dot(ql.w >> nib, qh.w >> sh, r.v3, r.s.w);
}

fn scale(sv: vec4<u32>, i: u32) -> f32 {
    let b = (sv[i / 4u] >> ((i % 4u) * 8u)) & 0xffu;
    return f32(i32(b) - select(0, 256, b >= 128u));
}

struct Lane {
    qh_at: u32,
    ql_at: u32,
    sc0: u32,
    sc1: u32,
    sh0: u32,
    sh1: u32,
    col: u32,
}

fn lane_of(w: u32) -> Lane {
    let h = w / 4u;
    let s_lo = (w % 4u) / 2u;
    let half16 = w % 2u;

    let sc0 = 8u * h + half16 + 2u * s_lo;
    return Lane(2u + 2u * h + half16, 6u + w, sc0, sc0 + 4u, 2u * s_lo, 2u * s_lo + 4u, h * 128u + s_lo * 32u + half16 * 16u);
}

fn lane6(blk: u32, ln: Lane, r0: XRun, r1: XRun) -> f32 {
    let base = blk * 14u;
    let d = unpack2x16float(b4[base].x).x;
    let sv = b4[base + 1u];
    let qh = b4[base + ln.qh_at];
    let ql = b4[base + ln.ql_at];
    let a = run_dot(ql, qh, 0u, ln.sh0, r0);
    let b = run_dot(ql, qh, 4u, ln.sh1, r1);
    return d * (scale(sv, ln.sc0) * (a.x - 32.0 * a.y) + scale(sv, ln.sc1) * (b.x - 32.0 * b.y));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let sg = t / 32u;
    let l = t % 32u;
    let bsub = l / 8u;
    let ln = lane_of(l % 8u);
    let blocks = p.k / 256u;
    let row0 = wg.x * 8u + sg * 2u;
    var acc0 = 0.0;
    var acc1 = 0.0;
    if row0 < p.n {
        let b0 = row0 * blocks;
        let b1 = b0 + blocks;
        for (var i = bsub; i < blocks; i += 4u) {
            let c0 = i * 256u + ln.col;
            let r0 = xrun(c0 / 8u);
            let r1 = xrun((c0 + 64u) / 8u);
            acc0 += lane6(b0 + i, ln, r0, r1);
            acc1 += lane6(b1 + i, ln, r0, r1);
        }
    }
    let pair = vec2<f32>(subgroupAdd(acc0), subgroupAdd(acc1));
    if l == 0u && row0 < p.n {
        y[p.p2 + row0 / 2u] = bf(pair.x) | (bf(pair.y) << 16u);
    }
}
