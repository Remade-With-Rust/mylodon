
struct P {
    rows: u32,
    heads: u32,
    heads_k: u32,
    d: u32,
    pos: u32,
    at: u32,
    eps: f32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> k: array<u32>;
@group(0) @binding(2) var<storage, read> qn: array<u32>;
@group(0) @binding(3) var<storage, read> kn: array<u32>;
@group(0) @binding(4) var<storage, read> cs: array<f32>;
@group(0) @binding(5) var<storage, read> sn: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_q: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_k: array<u32>;
@group(0) @binding(8) var<uniform> pr: P;

var<workgroup> hv: array<f32, 2048>;

fn bfn(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    if (u & 0x7fffffffu) > 0x7f800000u {
        return (u >> 16u) | 0x40u;
    }
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn rnd(v: f32) -> f32 {
    return bitcast<f32>(bfn(v) << 16u);
}

const SIGN: u32 = 0x80000000u;
const INF: u32 = 0x7f800000u;
const QNAN: u32 = 0x7fc00000u;
const HIDDEN: u32 = 0x00800000u;
const FRAC: u32 = 0x007fffffu;

fn unpack(bits: u32) -> vec2<i32> {
    var e = i32((bits >> 23u) & 0xffu);
    var m = bits & FRAC;
    if e == 0 {
        e = 1;
        while (m & HIDDEN) == 0u {
            m = m << 1u;
            e = e - 1;
        }
    } else {
        m = m | HIDDEN;
    }
    return vec2<i32>(e, bitcast<i32>(m));
}

fn round_pack(sign: u32, e_in: i32, q_in: u32, guard: bool, sticky: bool) -> u32 {
    if e_in <= 0 {
        let ext = (q_in << 2u) | select(0u, 2u, guard) | select(0u, 1u, sticky);
        let sh = u32(1 - e_in);
        var shifted: u32;
        if sh >= 32u {
            shifted = select(0u, 1u, ext != 0u);
        } else {
            let lost = ext & ((1u << sh) - 1u);
            shifted = (ext >> sh) | select(0u, 1u, lost != 0u);
        }
        var m = shifted >> 2u;
        let g = (shifted >> 1u) & 1u;
        let s = shifted & 1u;
        if g == 1u && (s == 1u || (m & 1u) == 1u) {
            m = m + 1u;
        }
        return sign | m;
    }
    var e = e_in;
    var q = q_in;
    if guard && (sticky || (q & 1u) == 1u) {
        q = q + 1u;
        if q == (1u << 24u) {
            q = q >> 1u;
            e = e + 1;
        }
    }
    if e >= 255 {
        return sign | INF;
    }
    return sign | (u32(e) << 23u) | (q & FRAC);
}

fn div_rn(a: f32, b: f32) -> f32 {
    let ab = bitcast<u32>(a);
    let bb = bitcast<u32>(b);
    let sign = (ab ^ bb) & SIGN;
    let aa = ab & ~SIGN;
    let ba = bb & ~SIGN;
    if aa > INF || ba > INF || (aa == INF && ba == INF) || (aa == 0u && ba == 0u) {
        return bitcast<f32>(QNAN);
    }
    if aa == INF || ba == 0u {
        return bitcast<f32>(sign | INF);
    }
    if aa == 0u || ba == INF {
        return bitcast<f32>(sign);
    }
    let ua = unpack(aa);
    let ub = unpack(ba);
    var ma = bitcast<u32>(ua.y);
    let mb = bitcast<u32>(ub.y);
    var e = ua.x - ub.x + 127;
    if ma < mb {
        ma = ma << 1u;
        e = e - 1;
    }
    var q = 0u;
    var r = ma;
    for (var i = 0u; i < 24u; i = i + 1u) {
        q = q << 1u;
        if r >= mb {
            r = r - mb;
            q = q | 1u;
        }
        r = r << 1u;
    }
    let guard = r >= mb;
    if guard {
        r = r - mb;
    }
    return bitcast<f32>(round_pack(sign, e, q, guard, r != 0u));
}

fn sqrt_rn(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let mag = bits & ~SIGN;
    if mag == 0u {
        return x;
    }
    if mag > INF || (bits & SIGN) != 0u {
        return bitcast<f32>(QNAN);
    }
    if mag == INF {
        return x;
    }
    let u = unpack(mag);
    var m = bitcast<u32>(u.y);
    var ex = u.x - 127;
    if (ex & 1) != 0 {
        m = m << 1u;
        ex = ex - 1;
    }
    let h = m >> 7u;
    let l = (m & 0x7fu) << 25u;
    var rt = 0u;
    var rem = 0u;
    for (var k = 0u; k < 25u; k = k + 1u) {
        let pos = 48u - 2u * k;
        var two: u32;
        if pos >= 32u {
            two = (h >> (pos - 32u)) & 3u;
        } else {
            two = (l >> pos) & 3u;
        }
        rem = (rem << 2u) | two;
        let trial = (rt << 2u) | 1u;
        if rem >= trial {
            rem = rem - trial;
            rt = (rt << 1u) | 1u;
        } else {
            rt = rt << 1u;
        }
    }
    var mant = rt >> 1u;
    var nh = ex / 2;
    if (rt & 1u) == 1u {
        mant = mant + 1u;
        if mant == (1u << 24u) {
            mant = mant >> 1u;
            nh = nh + 1;
        }
    }
    return bitcast<f32>((u32(nh + 127) << 23u) | (mant & FRAC));
}


fn weight(is_k: bool, i: u32) -> f32 {
    var word: u32;
    if is_k {
        word = kn[i / 2u];
    } else {
        word = qn[i / 2u];
    }
    return select(lo(word), hi(word), (i & 1u) == 1u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let d = pr.d;
    let dw = d / 2u;
    let all = pr.heads + pr.heads_k;
    let groups = (all + 7u) / 8u;
    let row = wg.x / groups;
    let slot = t / 32u;
    let l = t % 32u;
    let head = (wg.x % groups) * 8u + slot;
    let live = row < pr.rows && head < all;
    let is_k = head >= pr.heads;

    var src = 0u;
    if live {
        if is_k {
            src = (row * pr.heads_k + head - pr.heads) * dw;
        } else {
            src = (row * pr.heads + head) * dw;
        }
        for (var i = l; i < dw; i += 32u) {
            var word: u32;
            if is_k {
                word = k[src + i];
            } else {
                word = q[src + i];
            }
            hv[slot * 256u + 2u * i] = lo(word);
            hv[slot * 256u + 2u * i + 1u] = hi(word);
        }
    }
    workgroupBarrier();

    var acc = 0.0;
    if live {
        for (var c = l; c < d; c += 32u) {
            let v = hv[slot * 256u + c];
            acc = acc + v * v;
        }
    }
    for (var mask = 16u; mask > 0u; mask = mask >> 1u) {
        acc = acc + subgroupShuffleXor(acc, mask);
    }
    if !live {
        return;
    }
    let inv = div_rn(1.0, sqrt_rn(div_rn(acc, f32(d)) + pr.eps));
    let half = d / 2u;

    for (var u = l; u < d / 4u; u += 32u) {
        let i = 2u * u;
        let a1 = rnd(rnd(hv[slot * 256u + i] * inv) * weight(is_k, i));
        let b1 = rnd(rnd(hv[slot * 256u + i + 1u] * inv) * weight(is_k, i + 1u));
        let a2 = rnd(rnd(hv[slot * 256u + half + i] * inv) * weight(is_k, half + i));
        let b2 = rnd(rnd(hv[slot * 256u + half + i + 1u] * inv) * weight(is_k, half + i + 1u));
        let tb = (pr.pos + row) * d + i;
        let c0 = cs[tb];
        let c1 = cs[tb + 1u];
        let s0 = sn[tb];
        let s1 = sn[tb + 1u];
        let w1 = bfn(a1 * c0 - a2 * s0) | (bfn(b1 * c1 - b2 * s1) << 16u);
        let w2 = bfn(a2 * c0 + a1 * s0) | (bfn(b2 * c1 + b1 * s1) << 16u);
        if is_k {
            out_k[(pr.at + 2u * src) / 2u + i / 2u] = w1;
            out_k[(pr.at + 2u * src) / 2u + (half + i) / 2u] = w2;
        } else {
            out_q[src + i / 2u] = w1;
            out_q[src + (half + i) / 2u] = w2;
        }
    }
}
