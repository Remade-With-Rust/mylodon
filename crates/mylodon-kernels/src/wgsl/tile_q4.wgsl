fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn h2(w: u32) -> vec2<f16> {
    return vec2<f16>(unpack2x16float(w));
}

fn scales(h: vec4<u32>, ch: u32) -> vec2<u32> {
    let i = (ch & 1u) * 16u;
    if ch < 2u {
        let a = h.y >> i;
        let b = h.z >> i;
        return vec2<u32>((a & 63u) | ((a & 0x3f00u) << 8u), (b & 63u) | ((b & 0x3f00u) << 8u));
    }
    let c = h.w >> i;
    let a = h.y >> (i + 2u);
    let b = h.z >> (i + 2u);
    return vec2<u32>((c & 15u) | (a & 48u) | (((c & 0x0f00u) | (a & 0x3000u)) << 8u), ((c >> 4u) & 15u) | (b & 48u) | ((((c >> 4u) & 0x0f00u) | (b & 0x3000u)) << 8u));
}
