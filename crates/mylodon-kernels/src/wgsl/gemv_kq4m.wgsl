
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

struct Xs {
    x0: vec4<f32>,
    x1: vec4<f32>,
    x2: vec4<f32>,
    x3: vec4<f32>,
    x4: vec4<f32>,
    x5: vec4<f32>,
    x6: vec4<f32>,
    x7: vec4<f32>,
    s0: f32,
    s1: f32,
}

fn widen(w0: u32, w1: u32) -> vec4<f32> {
    return vec4<f32>(lo(w0), hi(w0), lo(w1), hi(w1));
}

fn word_sum(v: vec4<f32>) -> f32 {
    return (v.x + v.y) + (v.z + v.w);
}

fn xs_at(tok: u32, kc0: u32, w: u32) -> Xs {
    let c0 = min(tok, p.p2 - 1u) * p.k + kc0 + (w / 2u) * 64u + (w % 2u) * 16u;
    let a0 = x4[c0 / 8u];
    let b0 = x4[c0 / 8u + 1u];
    let a1 = x4[(c0 + 32u) / 8u];
    let b1 = x4[(c0 + 32u) / 8u + 1u];
    let v0 = widen(a0.x, a0.y);
    let v1 = widen(a0.z, a0.w);
    let v2 = widen(b0.x, b0.y);
    let v3 = widen(b0.z, b0.w);
    let v4 = widen(a1.x, a1.y);
    let v5 = widen(a1.z, a1.w);
    let v6 = widen(b1.x, b1.y);
    let v7 = widen(b1.z, b1.w);
    let s0 = ((word_sum(v0) + word_sum(v1)) + word_sum(v2)) + word_sum(v3);
    let s1 = ((word_sum(v4) + word_sum(v5)) + word_sum(v6)) + word_sum(v7);
    return Xs(v0, v1, v2, v3, v4, v5, v6, v7, s0, s1);
}

fn sc_mn(sw: vec3<u32>, j: u32) -> vec2<f32> {
    let sh = (j % 4u) * 8u;
    let a = sw.x >> sh;
    let b = sw.y >> sh;
    let c = sw.z >> sh;
    let sc = select((c & 15u) | (((a >> 6u) & 3u) << 4u), a & 63u, j < 4u);
    let mn = select(((c >> 4u) & 15u) | (((b >> 6u) & 3u) << 4u), b & 63u, j < 4u);
    return vec2<f32>(f32(sc), f32(mn));
}

struct Ws {
    q0: vec4<f32>,
    q1: vec4<f32>,
    q2: vec4<f32>,
    q3: vec4<f32>,
    q4: vec4<f32>,
    q5: vec4<f32>,
    q6: vec4<f32>,
    q7: vec4<f32>,
    d: vec2<f32>,
    m: vec2<f32>,
}

fn codes(word: u32) -> vec4<f32> {
    return vec4<f32>(f32(word & 15u), f32((word >> 8u) & 15u), f32((word >> 16u) & 15u), f32((word >> 24u) & 15u));
}

fn ws_at(row: u32, i: u32, w: u32) -> Ws {
    let group = ((row / 16u) * (p.k / 256u) + i) * 144u;
    let r = row % 16u;
    let hdr = b4[group + r];
    let q = b4[group + 16u + (w / 2u) * 32u + r * 2u + w % 2u];
    let dm = unpack2x16float(hdr.x);
    let j0 = 2u * (w / 2u);
    let m0 = sc_mn(hdr.yzw, j0);
    let m1 = sc_mn(hdr.yzw, j0 + 1u);
    let h = q >> vec4<u32>(4u);
    return Ws(codes(q.x), codes(q.y), codes(q.z), codes(q.w), codes(h.x), codes(h.y), codes(h.z), codes(h.w),
        dm.x * vec2<f32>(m0.x, m1.x), dm.y * vec2<f32>(m0.y, m1.y));
}

fn dot4(q: vec4<f32>, v: vec4<f32>) -> f32 {
    return q.x * v.x + q.y * v.y + q.z * v.z + q.w * v.w;
}

fn lane4(s: Ws, xs: Xs) -> f32 {
    var acc = 0.0;
    acc += s.d.x * (((dot4(s.q0, xs.x0) + dot4(s.q1, xs.x1)) + dot4(s.q2, xs.x2)) + dot4(s.q3, xs.x3)) - s.m.x * xs.s0;
    acc += s.d.y * (((dot4(s.q4, xs.x4) + dot4(s.q5, xs.x5)) + dot4(s.q6, xs.x6)) + dot4(s.q7, xs.x7)) - s.m.y * xs.s1;
    return acc;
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
    let w = l % 8u;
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
            let r0 = ws_at(row0, i, w);
            let r1 = ws_at(row0 + 1u, i, w);
            { let xs = xs_at(0u, i * 256u, w); a0 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); }
            { let xs = xs_at(1u, i * 256u, w); a1 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); }
            { let xs = xs_at(2u, i * 256u, w); a2 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); } //3
            { let xs = xs_at(3u, i * 256u, w); a3 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); } //4
            { let xs = xs_at(4u, i * 256u, w); a4 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); } //8
            { let xs = xs_at(5u, i * 256u, w); a5 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); } //8
            { let xs = xs_at(6u, i * 256u, w); a6 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); } //8
            { let xs = xs_at(7u, i * 256u, w); a7 += vec2<f32>(lane4(r0, xs), lane4(r1, xs)); } //8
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
