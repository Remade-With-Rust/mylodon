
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

@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

fn xv(i: u32) -> f32 {
    let w = x[i / 2u];
    return select(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u), (i & 1u) == 1u);
}

fn sbyte(s: vec3<u32>, off: u32) -> u32 {
    let w = select(select(s.z, s.y, off < 12u), s.x, off < 8u);
    return (w >> ((off % 4u) * 8u)) & 0xffu;
}

fn kq4_lane(blk: u32, kc0: u32, l: u32) -> f32 {
    let base = blk * 36u;
    let dm = unpack2x16float(b[base]);
    let sw = vec3<u32>(b[base + 1u], b[base + 2u], b[base + 3u]);
    let word = b[base + 4u + l];
    let g = l / 8u;
    let off = (l % 8u) * 4u;

    var s: array<f32, 2>;
    var o: array<f32, 2>;
    for (var h = 0u; h < 2u; h++) {
        let j = 2u * g + h;
        var sc: u32;
        var mn: u32;
        if j < 4u {
            sc = sbyte(sw, 4u + j) & 63u;
            mn = sbyte(sw, 8u + j) & 63u;
        } else {
            sc = (sbyte(sw, 8u + j) & 15u) | ((sbyte(sw, j) >> 6u) << 4u);
            mn = (sbyte(sw, 8u + j) >> 4u) | ((sbyte(sw, 4u + j) >> 6u) << 4u);
        }
        s[h] = dm.x * f32(sc);
        o[h] = -(dm.y * f32(mn));
    }
    let col = kc0 + g * 64u + off;
    var acc = 0.0;
    for (var e = 0u; e < 4u; e++) {
        let byte = (word >> (8u * e)) & 0xffu;
        acc += (s[0] * f32(byte & 15u) + o[0]) * xv(col + e);
        acc += (s[1] * f32(byte >> 4u) + o[1]) * xv(col + 32u + e);
    }
    return acc;
}

fn kq6_lane(blk: u32, kc0: u32, l: u32) -> f32 {
    let base = blk * 56u;
    let d = unpack2x16float(b[base]).x;
    let h = l / 16u;
    let j = (l % 16u) * 4u;

    let s_lo = select(1u, 0u, j < 32u);
    let jj = j % 32u;
    let ql = b[base + 24u + l];
    let qh = b[base + 8u + h * 8u + jj / 4u];
    var acc = 0.0;
    for (var hi = 0u; hi < 2u; hi++) {
        let s = s_lo + 2u * hi;
        let sb = byte_at(base, 16u + h * 8u + jj / 16u + 2u * s);
        let scale = d * f32(select(i32(sb), i32(sb) - 256, sb >= 128u));
        let col = kc0 + h * 128u + s * 32u + jj;
        for (var e = 0u; e < 4u; e++) {
            let lo = ((ql >> (8u * e)) >> (4u * hi)) & 15u;
            let up = ((qh >> (8u * e)) >> (2u * s)) & 3u;
            acc += (scale * f32(i32(lo | (up << 4u)) - 32)) * xv(col + e);
        }
    }
    return acc;
}

fn lane(six: bool, blk: u32, kc0: u32, l: u32) -> f32 {
    if six {
        return kq6_lane(blk, kc0, l);
    }
    return kq4_lane(blk, kc0, l);
}

fn gemv(wg: vec3<u32>, t: u32, six: bool) {
    let sg = t / 32u;
    let l = t % 32u;
    let blocks = p.k / 256u;

    let row0 = wg.x * 8u + sg * 2u;
    var acc0 = 0.0;
    var acc1 = 0.0;
    if row0 < p.n {
        let b0 = row0 * blocks;
        let b1 = b0 + blocks;
        var i = 0u;
        for (; i + 1u < blocks; i += 2u) {
            acc0 += lane(six, b0 + i, i * 256u, l);
            acc1 += lane(six, b1 + i, i * 256u, l);
            acc0 += lane(six, b0 + i + 1u, (i + 1u) * 256u, l);
            acc1 += lane(six, b1 + i + 1u, (i + 1u) * 256u, l);
        }
        if i < blocks {
            acc0 += lane(six, b0 + i, i * 256u, l);
            acc1 += lane(six, b1 + i, i * 256u, l);
        }
    }
    let pair = vec2<f32>(subgroupAdd(acc0), subgroupAdd(acc1));
    if l == 0u && row0 < p.n {

        y[p.p2 + row0 / 2u] = bf(pair.x) | (bf(pair.y) << 16u);
    }
}

@compute @workgroup_size(128)
fn gemv_kq4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    gemv(wg, t, false);
}

@compute @workgroup_size(128)
fn gemv_kq6(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    gemv(wg, t, true);
}
