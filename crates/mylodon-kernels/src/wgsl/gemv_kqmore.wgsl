
struct P {
    n: u32,
    k: u32,

    y_at: u32,
    x_at: u32,
    bits: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

fn four(at: u32) -> vec4<f32> {
    let i = (p.x_at + at) / 2u;
    let u = vec2<u32>(x[i], x[i + 1u]);
    return bitcast<vec4<f32>>(vec4<u32>(u.x << 16u, u.x & 0xffff0000u, u.y << 16u, u.y & 0xffff0000u));
}

fn five(blk: u32, l: u32, x0: vec4<f32>, x1: vec4<f32>) -> f32 {
    let base = blk * 44u;
    let g = l / 8u;
    let dm = unpack2x16float(b[base]);
    let head = vec3<u32>(b[base + 1u], b[base + 2u], b[base + 3u]);
    let high = b[base + 4u + l % 8u] >> (2u * g);
    let low = b[base + 12u + l];

    let s = head >> vec3<u32>((g % 2u) * 16u);
    var sc = vec2<u32>(s.x, s.x >> 8u) & vec2<u32>(63u);
    var mn = vec2<u32>(s.y, s.y >> 8u) & vec2<u32>(63u);
    if g >= 2u {
        sc = (vec2<u32>(s.z, s.z >> 8u) & vec2<u32>(15u)) | ((vec2<u32>(s.x >> 2u, s.x >> 10u)) & vec2<u32>(48u));
        mn = (vec2<u32>(s.z >> 4u, s.z >> 12u) & vec2<u32>(15u)) | ((vec2<u32>(s.y >> 2u, s.y >> 10u)) & vec2<u32>(48u));
    }
    let q0 = (low & 0x0f0f0f0fu) | ((high & 0x01010101u) << 4u);
    let q1 = ((low >> 4u) & 0x0f0f0f0fu) | (((high >> 1u) & 0x01010101u) << 4u);
    let w0 = (dm.x * f32(sc.x)) * vec4<f32>(unpack4xU8(q0)) - vec4<f32>(dm.y * f32(mn.x));
    let w1 = (dm.x * f32(sc.y)) * vec4<f32>(unpack4xU8(q1)) - vec4<f32>(dm.y * f32(mn.y));
    return dot(w0, x0) + dot(w1, x1);
}

fn eight(blk: u32, l: u32, x0: vec4<f32>) -> f32 {
    let base = blk * 9u;
    return unpack2x16float(b[base]).x * dot(vec4<f32>(unpack4xI8(b[base + 1u + l % 8u])), x0);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let l = t % 32u;
    let row0 = wg.x * 8u + (t / 32u) * 2u;
    var acc = vec2<f32>(0.0);
    if row0 < p.n {
        if p.bits == 5u {
            let blocks = p.k / 256u;
            let b0 = row0 * blocks;
            for (var i = 0u; i < blocks; i++) {
                let at = i * 256u + (l / 8u) * 64u + (l % 8u) * 4u;
                let x0 = four(at);
                let x1 = four(at + 32u);
                acc += vec2<f32>(five(b0 + i, l, x0, x1), five(b0 + blocks + i, l, x0, x1));
            }
        } else {
            let blocks = p.k / 32u;
            let b0 = row0 * blocks;
            for (var i = l / 8u; i < blocks; i += 4u) {
                let x0 = four(i * 32u + (l % 8u) * 4u);
                acc += vec2<f32>(eight(b0 + i, l, x0), eight(b0 + blocks + i, l, x0));
            }
        }
    }
    let pair = vec2<f32>(subgroupAdd(acc.x), subgroupAdd(acc.y));
    if l == 0u && row0 < p.n {
        y[p.y_at + row0 / 2u] = bf(pair.x) | (bf(pair.y) << 16u);
    }
}
