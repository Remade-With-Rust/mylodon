
struct P {
    blocks: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> b: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

fn five(blk: u32, w: u32) -> vec2<f32> {
    let base = blk * 44u;
    let j = w / 32u;
    let l = w % 32u;
    let dm = unpack2x16float(b[base]);
    let sh = (j % 4u) * 8u;
    let s = b[base + 1u] >> sh;
    let m = b[base + 2u] >> sh;
    let t = b[base + 3u] >> sh;
    let sc = select((t & 15u) | (((s >> 6u) & 3u) << 4u), s & 63u, j < 4u);
    let mn = select(((t >> 4u) & 15u) | (((m >> 6u) & 3u) << 4u), m & 63u, j < 4u);
    let at = (l % 4u) * 8u;
    let low = b[base + 12u + (w / 64u) * 8u + l / 4u] >> (at + (j % 2u) * 4u);
    let high = b[base + 4u + l / 4u] >> (at + j);
    let q = vec2<u32>((low & 15u) | ((high & 1u) << 4u), ((low >> 8u) & 15u) | (((high >> 8u) & 1u) << 4u));
    return (dm.x * f32(sc)) * vec2<f32>(q) - vec2<f32>(dm.y * f32(mn));
}

fn eight(blk: u32, w: u32) -> vec2<f32> {
    let base = (blk * 8u + w / 32u) * 9u;
    let l = w % 32u;
    let word = bitcast<i32>(b[base + 1u + l / 4u]);
    let at = (l % 4u) * 8u;
    return unpack2x16float(b[base]).x * vec2<f32>(f32(extractBits(word, at, 8u)), f32(extractBits(word, at + 8u, 8u)));
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    for (var blk = wg.x; blk < p.blocks; blk += nw.x) {
        var v: vec2<f32>;
        if p.p1 == 5u {
            v = five(blk, 2u * t);
        } else {
            v = eight(blk, 2u * t);
        }
        out[blk * 128u + t] = bf(v.x) | (bf(v.y) << 16u);
    }
}
