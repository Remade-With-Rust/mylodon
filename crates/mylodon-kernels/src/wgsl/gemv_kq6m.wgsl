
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

struct Run {
    q0: vec4<f32>,
    q1: vec4<f32>,
    q2: vec4<f32>,
    q3: vec4<f32>,
}

struct Ws {
    a: Run,
    b: Run,
    d: f32,
    sc: vec2<f32>,
}

fn codes(ql: u32, qh: u32) -> vec4<f32> {
    let q = (ql & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4u);
    return vec4<f32>(f32(q & 63u), f32((q >> 8u) & 63u), f32((q >> 16u) & 63u), f32(q >> 24u));
}

fn run_of(ql: vec4<u32>, qh: vec4<u32>, nib: u32, sh: u32) -> Run {
    return Run(codes(ql.x >> nib, qh.x >> sh), codes(ql.y >> nib, qh.y >> sh), codes(ql.z >> nib, qh.z >> sh),
        codes(ql.w >> nib, qh.w >> sh));
}

fn ws_at(blk: u32, ln: Lane) -> Ws {
    let base = blk * 14u;
    let d = unpack2x16float(b4[base].x).x;
    let sv = b4[base + 1u];
    let qh = b4[base + ln.qh_at];
    let ql = b4[base + ln.ql_at];
    return Ws(run_of(ql, qh, 0u, ln.sh0), run_of(ql, qh, 4u, ln.sh1), d, vec2<f32>(scale(sv, ln.sc0), scale(sv, ln.sc1)));
}

fn dot4(q: vec4<f32>, v: vec4<f32>) -> f32 {
    return q.x * v.x + q.y * v.y + q.z * v.z + q.w * v.w;
}

fn run_dot(q: Run, r: XRun) -> f32 {
    return ((dot4(q.q0, r.v0) + dot4(q.q1, r.v1)) + dot4(q.q2, r.v2)) + dot4(q.q3, r.v3);
}

fn run_sum(r: XRun) -> f32 {
    return ((r.s.x + r.s.y) + r.s.z) + r.s.w;
}

struct Xs {
    r0: XRun,
    r1: XRun,
    s: vec2<f32>,
}

fn xs_at(tok: u32, c0: u32) -> Xs {
    let at = (min(tok, p.p2 - 1u) * p.k + c0) / 8u;
    let r0 = xrun(at);
    let r1 = xrun(at + 8u);
    return Xs(r0, r1, vec2<f32>(run_sum(r0), run_sum(r1)));
}

fn lane6(w: Ws, x: Xs) -> f32 {
    return w.d * (w.sc.x * (run_dot(w.a, x.r0) - 32.0 * x.s.x) + w.sc.y * (run_dot(w.b, x.r1) - 32.0 * x.s.y));
}

fn put(tok: u32, row0: u32, pair: vec2<f32>) {
    if tok < p.p2 {
        y[(tok * p.n + row0) / 2u] = bf(pair.x) | (bf(pair.y) << 16u);
    }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let sg = t / 32u;
    let l = t % 32u;
    let ln = lane_of(l % 8u);
    let blocks = p.k / 256u;
    let row0 = wg.x * 8u + sg * 2u;
    var a0 = vec2<f32>(0.0);
    var a1 = vec2<f32>(0.0);
    var a2 = vec2<f32>(0.0); //3
    var a3 = vec2<f32>(0.0); //4
    var a4 = vec2<f32>(0.0); //8
    var a5 = vec2<f32>(0.0); //8
    var a6 = vec2<f32>(0.0); //8
    var a7 = vec2<f32>(0.0); //8
    if row0 < p.n {
        for (var i = l / 8u; i < blocks; i += 4u) {
            let c0 = i * 256u + ln.col;
            let r0 = ws_at(row0 * blocks + i, ln);
            let r1 = ws_at((row0 + 1u) * blocks + i, ln);
            { let xs = xs_at(0u, c0); a0 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); }
            { let xs = xs_at(1u, c0); a1 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); }
            { let xs = xs_at(2u, c0); a2 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); } //3
            { let xs = xs_at(3u, c0); a3 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); } //4
            { let xs = xs_at(4u, c0); a4 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); } //8
            { let xs = xs_at(5u, c0); a5 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); } //8
            { let xs = xs_at(6u, c0); a6 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); } //8
            { let xs = xs_at(7u, c0); a7 += vec2<f32>(lane6(r0, xs), lane6(r1, xs)); } //8
        }
    }
    let s0 = subgroupAdd(a0);
    let s1 = subgroupAdd(a1);
    let s2 = subgroupAdd(a2); //3
    let s3 = subgroupAdd(a3); //4
    let s4 = subgroupAdd(a4); //8
    let s5 = subgroupAdd(a5); //8
    let s6 = subgroupAdd(a6); //8
    let s7 = subgroupAdd(a7); //8
    if l == 0u && row0 < p.n {
        put(0u, row0, s0);
        put(1u, row0, s1);
        put(2u, row0, s2); //3
        put(3u, row0, s3); //4
        put(4u, row0, s4); //8
        put(5u, row0, s5); //8
        put(6u, row0, s6); //8
        put(7u, row0, s7); //8
    }
}
