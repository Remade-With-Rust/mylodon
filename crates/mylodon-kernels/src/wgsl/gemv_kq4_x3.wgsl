

struct P {
    n0: u32,
    n1: u32,
    n2: u32,
    k: u32,
    at0: u32,
    at1: u32,
    at2: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> x4: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b0: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> b1: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> b2: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y0: array<u32>;
@group(0) @binding(5) var<storage, read_write> y1: array<u32>;
@group(0) @binding(6) var<storage, read_write> y2: array<u32>;
@group(0) @binding(7) var<uniform> p: P;

fn ld(g: u32, i: u32) -> vec4<u32> {
    if g == 0u {
        return b0[i];
    }
    if g == 1u {
        return b1[i];
    }
    return b2[i];
}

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

fn xs_at(kc0: u32, w: u32) -> Xs {
    let c0 = kc0 + (w / 2u) * 64u + (w % 2u) * 16u;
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

fn word_dot(word: u32, v: vec4<f32>) -> f32 {
    return f32(word & 15u) * v.x + f32((word >> 8u) & 15u) * v.y + f32((word >> 16u) & 15u) * v.z
        + f32((word >> 24u) & 15u) * v.w;
}

fn half_dot(q: vec4<u32>, sh: u32, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, v3: vec4<f32>) -> f32 {
    return ((word_dot(q.x >> sh, v0) + word_dot(q.y >> sh, v1)) + word_dot(q.z >> sh, v2)) + word_dot(q.w >> sh, v3);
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

fn lane4(grp: u32, blk: u32, xs: Xs, w: u32) -> f32 {
    let hdr = ld(grp, blk * 9u);
    let q = ld(grp, blk * 9u + 1u + w);
    let dm = unpack2x16float(hdr.x);
    let j0 = 2u * (w / 2u);
    let m0 = sc_mn(hdr.yzw, j0);
    let m1 = sc_mn(hdr.yzw, j0 + 1u);
    var acc = 0.0;
    acc += (dm.x * m0.x) * half_dot(q, 0u, xs.x0, xs.x1, xs.x2, xs.x3) - (dm.y * m0.y) * xs.s0;
    acc += (dm.x * m1.x) * half_dot(q, 4u, xs.x4, xs.x5, xs.x6, xs.x7) - (dm.y * m1.y) * xs.s1;
    return acc;
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let g = wg.y;
    let n = select(select(p.n2, p.n1, g == 1u), p.n0, g == 0u);
    let sg = t / 32u;
    let l = t % 32u;
    let bsub = l / 8u;
    let w = l % 8u;
    let blocks = p.k / 256u;
    let row0 = wg.x * 8u + sg * 2u;
    var acc0 = 0.0;
    var acc1 = 0.0;
    if row0 < n {
        let b0r = row0 * blocks;
        let b1r = b0r + blocks;
        for (var i = bsub; i < blocks; i += 4u) {
            let xs = xs_at(i * 256u, w);
            acc0 += lane4(g, b0r + i, xs, w);
            acc1 += lane4(g, b1r + i, xs, w);
        }
    }
    let pair = vec2<f32>(subgroupAdd(acc0), subgroupAdd(acc1));
    if l == 0u && row0 < n {
        let word = bf(pair.x) | (bf(pair.y) << 16u);
        if g == 0u {
            y0[p.at0 + row0 / 2u] = word;
        } else if g == 1u {
            y1[p.at1 + row0 / 2u] = word;
        } else {
            y2[p.at2 + row0 / 2u] = word;
        }
    }
}
