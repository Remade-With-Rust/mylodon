
struct P {
    heads: u32,
    kv_heads: u32,
    d: u32,
    tokens: u32,
    p4: u32,
    p5: u32,
    scale: f32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> s: array<f32>;
@group(0) @binding(1) var<storage, read> v: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<storage, read_write> lse: array<f32>;
@group(0) @binding(4) var<uniform> pr: P;

const RT: u32 = 32u;
const KC: u32 = 64u;
var<workgroup> ps: array<f32, 2048>;
var<workgroup> mrow: array<f32, 32>;
var<workgroup> lrow: array<f32, 32>;

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn bf(x: f32) -> u32 {
    let u = bitcast<u32>(x);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let kvh = wg.x;
    let g = pr.heads / pr.kv_heads;
    let qpt = RT / g;
    let q0 = wg.y * qpt;
    let dw = pr.d / 2u;
    let tokens = pr.tokens;
    let h0 = kvh * g;
    let ninf = bitcast<f32>(0xff800000u);

    let sg = t / 32u;
    let lane = t % 32u;
    for (var rr = 0u; rr < 4u; rr++) {
        let r = sg * 4u + rr;
        let tq = q0 + r / g;
        var m = ninf;
        if tq < tokens {
            let base = (tq * pr.heads + h0 + r % g) * tokens;
            for (var j = lane; j <= tq; j += 32u) {
                m = max(m, s[base + j]);
            }
        }
        m = subgroupMax(m);
        if lane == 0u {
            mrow[r] = m;
        }
    }
    workgroupBarrier();

    let w = t % 64u;
    let rb = t / 64u;
    var a0: array<f32, 8>;
    var a1: array<f32, 8>;
    for (var i = 0u; i < 8u; i++) {
        a0[i] = 0.0;
        a1[i] = 0.0;
    }
    var l = 0.0;
    let jend = min(q0 + qpt, tokens);
    let stride = pr.kv_heads * dw;
    for (var jc = 0u; jc < jend; jc += KC) {
        for (var i = t; i < RT * KC; i += 256u) {
            let r = i / KC;
            let j = jc + i % KC;
            let tq = q0 + r / g;
            var p = 0.0;
            if tq < tokens && j <= tq {
                p = exp(s[(tq * pr.heads + h0 + r % g) * tokens + j] - mrow[r]);
            }
            ps[i] = p;
        }
        workgroupBarrier();
        let n = min(KC, jend - jc);
        if t < RT {
            let tq = q0 + t / g;
            if tq >= jc {
                let own = min(n, tq + 1u - jc);
                for (var jj = 0u; jj < own; jj++) {
                    l += ps[t * KC + jj];
                }
            }
        }
        if w < dw {
            var vi = (jc * pr.kv_heads + kvh) * dw + w;
            for (var jj = 0u; jj < n; jj++) {
                let vw = v[vi];
                let j = jc + jj;
                for (var i = 0u; i < 8u; i++) {
                    let r = rb + 4u * i;
                    if j <= q0 + r / g {
                        let p = ps[r * KC + jj];
                        a0[i] += p * lo(vw);
                        a1[i] += p * hi(vw);
                    }
                }
                vi += stride;
            }
        }
        workgroupBarrier();
    }
    if t < RT {
        lrow[t] = l;
    }
    workgroupBarrier();
    if w < dw {
        for (var i = 0u; i < 8u; i++) {
            let r = rb + 4u * i;
            let tq = q0 + r / g;
            if tq < tokens {
                let row = tq * pr.heads + h0 + r % g;
                let lr = lrow[r];
                out[row * dw + w] = bf(a0[i] / lr) | (bf(a1[i] / lr) << 16u);
                if w == 0u {
                    lse[row] = select(ninf, mrow[r] + log(lr), lr > 0.0);
                }
            }
        }
    }
}
