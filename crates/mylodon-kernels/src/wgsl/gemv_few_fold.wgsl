enable f16; //f16

struct P { n: u32, k: u32, tokens: u32, stride: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> x4: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

alias Q = vec4<f32>; //f32
alias Q = vec4<f16>; //f16

struct Runs { v0: Q, v1: Q, v2: Q, v3: Q, v4: Q, v5: Q, v6: Q, v7: Q }

const GAP: u32 = 4u; //4bit
const GAP: u32 = 8u; //6bit

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn h2(w: u32) -> vec2<f16> { //f16
    return vec2<f16>(unpack2x16float(w)); //f16
} //f16

fn quad(a: u32, b: u32) -> Q {
    return Q(bitcast<f32>(a << 16u), bitcast<f32>(a & 0xffff0000u), bitcast<f32>(b << 16u), bitcast<f32>(b & 0xffff0000u)); //f32
    return Q(h2(a), h2(b)); //f16
}

fn x_at(tok: u32, c0: u32) -> Runs {
    let at = min(tok, p.tokens - 1u) * p.stride + c0 / 8u;
    let a = x4[at];
    let b = x4[at + 1u];
    let c = x4[at + GAP];
    let d = x4[at + GAP + 1u];
    return Runs(quad(a.x, a.y), quad(a.z, a.w), quad(b.x, b.y), quad(b.z, b.w), quad(c.x, c.y), quad(c.z, c.w), quad(d.x, d.y), quad(d.z, d.w));
}

fn four(codes: u32, s: f32, o: f32) -> Q {
    let v = vec4<f32>(f32(codes & 255u), f32((codes >> 8u) & 255u), f32((codes >> 16u) & 255u), f32(codes >> 24u)); //f32
    return fma(v, vec4<f32>(s), vec4<f32>(o)); //f32
    let e = h2((codes & 0x00ff00ffu) | 0x64006400u) - 1024.0h; //f16
    let d = h2(((codes >> 8u) & 0x00ff00ffu) | 0x64006400u) - 1024.0h; //f16
    let hs = vec2<f16>(f16(s)); //f16
    let ho = vec2<f16>(f16(o)); //f16
    let ve = fma(e, hs, ho); //f16
    let vd = fma(d, hs, ho); //f16
    return Q(ve.x, vd.x, ve.y, vd.y); //f16
}

fn sc_mn(sw: vec3<u32>, j: u32) -> vec2<f32> { //4bit
    let sh = (j % 4u) * 8u; //4bit
    let a = sw.x >> sh; //4bit
    let b = sw.y >> sh; //4bit
    let c = sw.z >> sh; //4bit
    let sc = select((c & 15u) | (((a >> 6u) & 3u) << 4u), a & 63u, j < 4u); //4bit
    let mn = select(((c >> 4u) & 15u) | (((b >> 6u) & 3u) << 4u), b & 63u, j < 4u); //4bit
    return vec2<f32>(f32(sc), f32(mn)); //4bit
} //4bit

fn col_of(w: u32) -> u32 {
    return (w / 2u) * 64u + (w % 2u) * 16u; //4bit
    return (w / 4u) * 128u + ((w % 4u) / 2u) * 32u + (w % 2u) * 16u; //6bit
}

fn scale6(sv: vec4<u32>, i: u32) -> f32 { //6bit
    let b = (sv[i / 4u] >> ((i % 4u) * 8u)) & 0xffu; //6bit
    return f32(i32(b) - select(0, 256, b >= 128u)); //6bit
} //6bit

fn w_at(row: u32, i: u32, w: u32) -> Runs {
    let group = ((row / 16u) * (p.k / 256u) + i) * 144u; //4bit
    let hdr = b4[group + row % 16u]; //4bit
    let q = b4[group + 16u + (w / 2u) * 32u + (row % 16u) * 2u + w % 2u]; //4bit
    let dm = unpack2x16float(hdr.x); //4bit
    let m0 = dm * sc_mn(hdr.yzw, 2u * (w / 2u)); //4bit
    let m1 = dm * sc_mn(hdr.yzw, 2u * (w / 2u) + 1u); //4bit
    let l = q & vec4<u32>(0x0f0f0f0fu); //4bit
    let h = (q >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu); //4bit
    let s0 = m0.x; //4bit
    let o0 = -m0.y; //4bit
    let s1 = m1.x; //4bit
    let o1 = -m1.y; //4bit
    let base = (row * (p.k / 256u) + i) * 14u; //6bit
    let half = w / 4u; //6bit
    let lo = (w % 4u) / 2u; //6bit
    let run = w % 2u; //6bit
    let d = unpack2x16float(b4[base].x).x; //6bit
    let sv = b4[base + 1u]; //6bit
    let qh = b4[base + 2u + 2u * half + run]; //6bit
    let ql = b4[base + 6u + w]; //6bit
    let l = (ql & vec4<u32>(0x0f0f0f0fu)) | (((qh >> vec4<u32>(2u * lo)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u)); //6bit
    let h = ((ql >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu)) | (((qh >> vec4<u32>(2u * lo + 4u)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u)); //6bit
    let s0 = d * scale6(sv, 8u * half + run + 2u * lo); //6bit
    let o0 = -32.0 * s0; //6bit
    let s1 = d * scale6(sv, 8u * half + run + 2u * lo + 4u); //6bit
    let o1 = -32.0 * s1; //6bit
    return Runs(four(l.x, s0, o0), four(l.y, s0, o0), four(l.z, s0, o0), four(l.w, s0, o0), four(h.x, s1, o1), four(h.y, s1, o1), four(h.z, s1, o1), four(h.w, s1, o1));
}

fn add4(q: vec4<f32>, v: vec4<f32>, acc: f32) -> f32 {
    return fma(q.w, v.w, fma(q.z, v.z, fma(q.y, v.y, fma(q.x, v.x, acc))));
}

fn full(q: Runs, v: Runs, acc: f32) -> f32 {
    let a = add4(vec4<f32>(q.v3), vec4<f32>(v.v3), add4(vec4<f32>(q.v2), vec4<f32>(v.v2), add4(vec4<f32>(q.v1), vec4<f32>(v.v1), add4(vec4<f32>(q.v0), vec4<f32>(v.v0), acc))));
    return add4(vec4<f32>(q.v7), vec4<f32>(v.v7), add4(vec4<f32>(q.v6), vec4<f32>(v.v6), add4(vec4<f32>(q.v5), vec4<f32>(v.v5), add4(vec4<f32>(q.v4), vec4<f32>(v.v4), a))));
}

fn pairs(q: Q, v: Q, acc: vec2<f16>) -> vec2<f16> { //f16
    return fma(q.zw, v.zw, fma(q.xy, v.xy, acc)); //f16
} //f16

fn dot32(q: Runs, v: Runs, acc: f32) -> f32 {
    return full(q, v, acc); //f32
    let a = pairs(q.v3, v.v3, pairs(q.v2, v.v2, pairs(q.v1, v.v1, pairs(q.v0, v.v0, vec2<f16>(0.0h))))); //f16
    let b = pairs(q.v7, v.v7, pairs(q.v6, v.v6, pairs(q.v5, v.v5, pairs(q.v4, v.v4, a)))); //f16
    return acc + f32(b.x) + f32(b.y); //f16
}

fn lost(v: vec2<f32>) -> bool { //f16
    let e = bitcast<vec2<u32>>(v) & vec2<u32>(0x7f800000u); //f16
    return e.x == 0x7f800000u || e.y == 0x7f800000u; //f16
} //f16

fn put(tok: u32, row0: u32, v: vec2<f32>) {
    if tok < p.tokens {
        y[(tok * p.n + row0) / 2u] = bf(v.x) | (bf(v.y) << 16u);
    }
}

