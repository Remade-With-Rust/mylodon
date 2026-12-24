fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn rounded(v: f32) -> f32 {
    return bitcast<f32>(bf(v) << 16u);
}

fn byte_at(base: u32, off: u32) -> u32 {
    return (b[base + off / 4u] >> ((off % 4u) * 8u)) & 0xffu;
}

fn kq4_pair(row: u32, kc: u32, k: u32) -> vec2<f32> {
    let base = (row * (k / 256u) + kc / 256u) * 36u;
    let w = kc % 256u;
    let j = w / 32u;
    let g = w / 64u;
    let l = w % 32u;
    let dm = unpack2x16float(b[base]);
    var sc: u32;
    var mn: u32;
    if j < 4u {
        sc = byte_at(base, 4u + j) & 63u;
        mn = byte_at(base, 8u + j) & 63u;
    } else {
        sc = (byte_at(base, 8u + j) & 15u) | ((byte_at(base, j) >> 6u) << 4u);
        mn = (byte_at(base, 8u + j) >> 4u) | ((byte_at(base, 4u + j) >> 6u) << 4u);
    }
    let s = dm.x * f32(sc);
    let o = -(dm.y * f32(mn));
    let at = 16u + g * 32u + l;
    let word = b[base + at / 4u] >> ((at % 4u) * 8u);
    let shift = select(0u, 4u, (w % 64u) >= 32u);
    let c0 = ((word & 0xffu) >> shift) & 15u;
    let c1 = (((word >> 8u) & 0xffu) >> shift) & 15u;
    return vec2<f32>(s * f32(c0) + o, s * f32(c1) + o);
}

fn kq6_pair(row: u32, kc: u32, k: u32) -> vec2<f32> {
    let base = (row * (k / 256u) + kc / 256u) * 56u;
    let w = kc % 256u;
    let h = w / 128u;
    let r = w % 128u;
    let s = r / 32u;
    let l = r % 32u;
    let d = unpack2x16float(b[base]).x;
    let sb = byte_at(base, 16u + h * 8u + l / 16u + 2u * s);
    let sv = select(i32(sb), i32(sb) - 256, sb >= 128u);
    let scale = d * f32(sv);
    let qa = 96u + h * 64u + (s & 1u) * 32u + l;
    let ql = b[base + qa / 4u] >> ((qa % 4u) * 8u);
    let ha = 32u + h * 32u + l;
    let qh = b[base + ha / 4u] >> ((ha % 4u) * 8u);
    let nib = (s >> 1u) * 4u;
    let c0 = ((ql >> nib) & 15u) | (((qh >> (2u * s)) & 3u) << 4u);
    let c1 = (((ql >> 8u) >> nib) & 15u) | ((((qh >> 8u) >> (2u * s)) & 3u) << 4u);
    return vec2<f32>(scale * f32(i32(c0) - 32), scale * f32(i32(c1) - 32));
}

