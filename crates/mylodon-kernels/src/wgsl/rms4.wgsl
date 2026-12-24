
struct P {
    rows: u32,
    cols: u32,
    flag: u32,
    eps: f32,
    alpha: f32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> a: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> res: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> x: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> rstd: array<f32>;
@group(0) @binding(6) var<uniform> pr: P;

const MAXC: u32 = 8192u;
var<workgroup> row_s: array<f32, MAXC>;
var<workgroup> inv_s: f32;


fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn take(wa: u32, wr: u32, at: u32) -> u32 {
    var v0 = lo(wa);
    var v1 = hi(wa);
    var word = wa;
    if pr.flag != 0u {
        let x0 = bfn(lo(wr) + pr.alpha * v0);
        let x1 = bfn(hi(wr) + pr.alpha * v1);
        word = x0 | (x1 << 16u);
        v0 = bitcast<f32>(x0 << 16u);
        v1 = bitcast<f32>(x1 << 16u);
    }
    row_s[at] = v0;
    row_s[at + 1u] = v1;
    return word;
}

fn norm(ww: u32, at: u32, inv: f32) -> u32 {
    let y0 = bfn(bitcast<f32>(bfn(row_s[at] * inv) << 16u) * lo(ww));
    let y1 = bfn(bitcast<f32>(bfn(row_s[at + 1u] * inv) << 16u) * hi(ww));
    return y0 | (y1 << 16u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row = wg.x;
    let cols = pr.cols;
    let nq = cols / 8u;
    let base = row * nq;
    let add = pr.flag != 0u;
    for (var i = t; i < nq; i = i + 256u) {
        let va = a[base + i];
        var vr = vec4<u32>(0u);
        if add {
            vr = res[base + i];
        }
        let o = 8u * i;
        let xw = vec4<u32>(take(va.x, vr.x, o), take(va.y, vr.y, o + 2u), take(va.z, vr.z, o + 4u), take(va.w, vr.w, o + 6u));
        if add {
            x[base + i] = xw;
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
        let inv = div_rn(1.0, sqrt_rn(div_rn(acc, f32(cols)) + pr.eps));
        inv_s = inv;
        rstd[row] = inv;
    }
    workgroupBarrier();
    let inv = inv_s;
    for (var i = t; i < nq; i = i + 256u) {
        let ww = w[i];
        let o = 8u * i;
        y[base + i] = vec4<u32>(norm(ww.x, o, inv), norm(ww.y, o + 2u, inv), norm(ww.z, o + 4u, inv), norm(ww.w, o + 6u, inv));
    }
}
