
@group(0) @binding(0) var<storage, read> q0: array<u32>;
@group(0) @binding(1) var<storage, read_write> k: array<u32>;
@group(0) @binding(6) var<storage, read> k0: array<u32>;
@group(0) @binding(7) var<storage, read> qn: array<u32>;
@group(0) @binding(8) var<storage, read> kn: array<u32>;
@group(0) @binding(9) var<storage, read> cs: array<f32>;
@group(0) @binding(10) var<storage, read> sn: array<f32>;
@group(0) @binding(11) var<uniform> pr: P;


fn rnd(v: f32) -> f32 {
    return bitcast<f32>(bfn(v) << 16u);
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

fn prep(t: u32, tq: u32, kvh: u32, h0: u32, g: u32, last: bool) {
    let d = pr.d;
    let dw = d / 2u;
    let s = t / 32u;
    let l = t % 32u;
    let is_k = last && s == g;
    let live = s < g || is_k;

    var src = 0u;
    if live {
        if is_k {
            src = (tq * pr.kv_heads + kvh) * dw;
        } else {
            src = (tq * pr.heads + h0 + s) * dw;
        }
        for (var i = l; i < dw; i += 32u) {
            var word: u32;
            if is_k {
                word = k0[src + i];
            } else {
                word = q0[src + i];
            }
            ss[s * 256u + 2u * i] = lo(word);
            ss[s * 256u + 2u * i + 1u] = hi(word);
        }
    }
    workgroupBarrier();

    var acc2 = 0.0;
    if live {
        for (var c = l; c < d; c += 32u) {
            let x = ss[s * 256u + c];
            acc2 = acc2 + x * x;
        }
    }
    for (var mask = 16u; mask > 0u; mask = mask >> 1u) {
        acc2 = acc2 + subgroupShuffleXor(acc2, mask);
    }
    if live {
        let inv = div_rn(1.0, sqrt_rn(div_rn(acc2, f32(d)) + pr.eps));
        let half = d / 2u;
        let row = pr.past + tq;
        for (var u = l; u < d / 4u; u += 32u) {
            let i = 2u * u;
            let a1 = rnd(rnd(ss[s * 256u + i] * inv) * weight(is_k, i));
            let b1 = rnd(rnd(ss[s * 256u + i + 1u] * inv) * weight(is_k, i + 1u));
            let a2 = rnd(rnd(ss[s * 256u + half + i] * inv) * weight(is_k, half + i));
            let b2 = rnd(rnd(ss[s * 256u + half + i + 1u] * inv) * weight(is_k, half + i + 1u));
            let tb = row * d + i;
            let c0 = cs[tb];
            let c1 = cs[tb + 1u];
            let s0 = sn[tb];
            let s1 = sn[tb + 1u];
            let w1 = bfn(a1 * c0 - a2 * s0) | (bfn(b1 * c1 - b2 * s1) << 16u);
            let w2 = bfn(a2 * c0 + a1 * s0) | (bfn(b2 * c1 + b1 * s1) << 16u);
            if is_k {
                let kr = (row * pr.kv_heads + kvh) * dw;
                k[kr + i / 2u] = w1;
                k[kr + (half + i) / 2u] = w2;
            } else {
                qs[s * d + i] = lo(w1);
                qs[s * d + i + 1u] = hi(w1);
                qs[s * d + half + i] = lo(w2);
                qs[s * d + half + i + 1u] = hi(w2);
            }
        }
    }
}
