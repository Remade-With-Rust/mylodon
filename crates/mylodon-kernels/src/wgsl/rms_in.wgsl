
const RN_MAX: u32 = 4096u;
var<workgroup> row_s: array<f32, RN_MAX>;
var<workgroup> inv_s: f32;

fn rn_take(wa: u32, wr: u32, at: u32) -> u32 {
    let v0 = lo(wa);
    let v1 = hi(wa);
    let x0 = bfn(lo(wr) + 1.0 * v0);
    let x1 = bfn(hi(wr) + 1.0 * v1);
    row_s[at] = bitcast<f32>(x0 << 16u);
    row_s[at + 1u] = bitcast<f32>(x1 << 16u);
    return x0 | (x1 << 16u);
}

fn rn_norm(ww: u32, at: u32, inv: f32) -> u32 {
    let y0 = bfn(bitcast<f32>(bfn(row_s[at] * inv) << 16u) * lo(ww));
    let y1 = bfn(bitcast<f32>(bfn(row_s[at + 1u] * inv) << 16u) * hi(ww));
    row_s[at] = bitcast<f32>(y0 << 16u);
    row_s[at + 1u] = bitcast<f32>(y1 << 16u);
    return y0 | (y1 << 16u);
}

fn rms_in(t: u32, nt: u32, cols: u32, eps: f32, first: bool) {
    let nq = cols / 8u;
    for (var i = t; i < nq; i = i + nt) {
        let va = x4[i];
        let vr = rn_res[i];
        let o = 8u * i;
        let xw = vec4<u32>(rn_take(va.x, vr.x, o), rn_take(va.y, vr.y, o + 2u), rn_take(va.z, vr.z, o + 4u), rn_take(va.w, vr.w, o + 6u));
        if first {
            rn_xo[i] = xw;
        }
    }
    workgroupBarrier();
    var acc = 0.0;
    if t < 32u {
        var c = t;
        for (; c + 224u < cols; c = c + 256u) {
            let v0 = row_s[c];
            let v1 = row_s[c + 32u];
            let v2 = row_s[c + 64u];
            let v3 = row_s[c + 96u];
            let v4 = row_s[c + 128u];
            let v5 = row_s[c + 160u];
            let v6 = row_s[c + 192u];
            let v7 = row_s[c + 224u];
            acc = acc + v0 * v0;
            acc = acc + v1 * v1;
            acc = acc + v2 * v2;
            acc = acc + v3 * v3;
            acc = acc + v4 * v4;
            acc = acc + v5 * v5;
            acc = acc + v6 * v6;
            acc = acc + v7 * v7;
        }
        for (; c < cols; c = c + 32u) {
            let v = row_s[c];
            acc = acc + v * v;
        }
    }
    for (var mask = 16u; mask > 0u; mask = mask >> 1u) {
        acc = acc + subgroupShuffleXor(acc, mask);
    }
    if t == 0u {
        let inv = div_rn(1.0, sqrt_rn(div_rn(acc, f32(cols)) + eps));
        inv_s = inv;
        if first {
            rn_rstd[0] = inv;
        }
    }
    workgroupBarrier();
    let inv = inv_s;
    for (var i = t; i < nq; i = i + nt) {
        let ww = rn_w[i];
        let o = 8u * i;
        let yw = vec4<u32>(rn_norm(ww.x, o, inv), rn_norm(ww.y, o + 2u, inv), rn_norm(ww.z, o + 4u, inv), rn_norm(ww.w, o + 6u, inv));
        if first {
            rn_yo[i] = yw;
        }
    }
    workgroupBarrier();
}

fn xs_at(kc0: u32, w: u32) -> Xs {
    let c0 = kc0 + (w / 2u) * 64u + (w % 2u) * 16u;
    let v0 = vec4<f32>(row_s[c0], row_s[c0 + 1u], row_s[c0 + 2u], row_s[c0 + 3u]);
    let v1 = vec4<f32>(row_s[c0 + 4u], row_s[c0 + 5u], row_s[c0 + 6u], row_s[c0 + 7u]);
    let v2 = vec4<f32>(row_s[c0 + 8u], row_s[c0 + 9u], row_s[c0 + 10u], row_s[c0 + 11u]);
    let v3 = vec4<f32>(row_s[c0 + 12u], row_s[c0 + 13u], row_s[c0 + 14u], row_s[c0 + 15u]);
    let c1 = c0 + 32u;
    let v4 = vec4<f32>(row_s[c1], row_s[c1 + 1u], row_s[c1 + 2u], row_s[c1 + 3u]);
    let v5 = vec4<f32>(row_s[c1 + 4u], row_s[c1 + 5u], row_s[c1 + 6u], row_s[c1 + 7u]);
    let v6 = vec4<f32>(row_s[c1 + 8u], row_s[c1 + 9u], row_s[c1 + 10u], row_s[c1 + 11u]);
    let v7 = vec4<f32>(row_s[c1 + 12u], row_s[c1 + 13u], row_s[c1 + 14u], row_s[c1 + 15u]);
    let s0 = ((word_sum(v0) + word_sum(v1)) + word_sum(v2)) + word_sum(v3);
    let s1 = ((word_sum(v4) + word_sum(v5)) + word_sum(v6)) + word_sum(v7);
    return Xs(v0, v1, v2, v3, v4, v5, v6, v7, s0, s1);
}
