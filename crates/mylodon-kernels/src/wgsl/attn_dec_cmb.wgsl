
var<workgroup> last_s: u32;

fn mlv(i: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&ml[i]));
}

fn accv(i: u32) -> f32 {
    return bitcast<f32>(atomicLoad(&acc[i]));
}

fn combine_tail(t: u32, tq: u32, kvh: u32, h0: u32, g: u32) {
    if pr.parts == 1u {
        return;
    }
    storageBarrier();
    workgroupBarrier();
    let at = tq * pr.kv_heads + kvh;
    if t == 0u {
        let before = atomicAdd(&cnt[at], 1u);
        last_s = select(0u, 1u, before + 1u == pr.parts);
    }
    if workgroupUniformLoad(&last_s) == 0u {
        return;
    }
    if t == 0u {
        atomicStore(&cnt[at], 0u);
    }
    let dw = pr.d / 2u;
    let ninf = bitcast<f32>(0xff800000u);
    for (var i = t; i < g * dw; i += 256u) {
        let hh = i / dw;
        let w = i % dw;
        let row = tq * pr.heads + h0 + hh;
        let base = row * pr.parts;
        var top = ninf;
        for (var p = 0u; p < pr.parts; p++) {
            top = max(top, mlv((base + p) * 2u));
        }
        var l = 0.0;
        var s0 = 0.0;
        var s1 = 0.0;
        for (var p = 0u; p < pr.parts; p++) {
            let m = mlv((base + p) * 2u);
            if m > ninf {
                let e = exp(m - top);
                l += mlv((base + p) * 2u + 1u) * e;
                let a = (base + p) * pr.d + 2u * w;
                s0 += accv(a) * e;
                s1 += accv(a + 1u) * e;
            }
        }
        let r0 = select(0.0, s0 / l, l > 0.0);
        let r1 = select(0.0, s1 / l, l > 0.0);
        out[row * dw + w] = bf(r0) | (bf(r1) << 16u);
    }
}
