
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

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> res: array<u32>;
@group(0) @binding(2) var<storage, read> w: array<u32>;
@group(0) @binding(3) var<storage, read_write> x: array<u32>;
@group(0) @binding(4) var<storage, read_write> y: array<u32>;
@group(0) @binding(5) var<storage, read_write> rstd: array<f32>;
@group(0) @binding(6) var<uniform> pr: P;

const MAXC: u32 = 8192u;
var<workgroup> row_s: array<f32, MAXC>;
var<workgroup> red: array<f32, 32>;


fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let row = wg.x;
    let cols = pr.cols;
    let nh = cols / 2u;
    let base = row * nh;

    for (var i = t; i < nh; i = i + 256u) {
        let wa = a[base + i];
        var v0 = lo(wa);
        var v1 = hi(wa);
        if pr.flag != 0u {
            let wr = res[base + i];
            let x0 = bfn(lo(wr) + pr.alpha * v0);
            let x1 = bfn(hi(wr) + pr.alpha * v1);
            x[base + i] = x0 | (x1 << 16u);
            v0 = bitcast<f32>(x0 << 16u);
            v1 = bitcast<f32>(x1 << 16u);
        }
        row_s[2u * i] = v0;
        row_s[2u * i + 1u] = v1;
    }
    workgroupBarrier();

    var acc = 0.0;
    if t < 32u {
        for (var c = t; c < cols; c = c + 32u) {
            let v = row_s[c];
            acc = acc + v * v;
        }
    }

    for (var mask = 16u; mask > 0u; mask = mask >> 1u) {
        if t < 32u {
            red[t] = acc;
        }
        workgroupBarrier();
        if t < 32u {
            acc = acc + red[t ^ mask];
        }
        workgroupBarrier();
    }
    if t == 0u {
        let inv = div_rn(1.0, sqrt_rn(div_rn(acc, f32(cols)) + pr.eps));
        red[0] = inv;
        rstd[row] = inv;
    }
    workgroupBarrier();
    let inv = red[0];
    for (var i = t; i < nh; i = i + 256u) {
        let ww = w[i];
        let y0 = bfn(bitcast<f32>(bfn(row_s[2u * i] * inv) << 16u) * lo(ww));
        let y1 = bfn(bitcast<f32>(bfn(row_s[2u * i + 1u] * inv) << 16u) * hi(ww));
        y[base + i] = y0 | (y1 << 16u);
    }
}
