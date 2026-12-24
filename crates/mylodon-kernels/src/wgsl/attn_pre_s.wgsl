
struct P {
    heads: u32,
    kv_heads: u32,
    d: u32,
    tokens: u32,
    chunks: u32,
    p5: u32,
    scale: f32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> k: array<u32>;
@group(0) @binding(2) var<storage, read_write> s: array<f32>;
@group(0) @binding(3) var<uniform> pr: P;

const RT: u32 = 32u;
const KT: u32 = 64u;
const QS: u32 = 64u;
const KS: u32 = 65u;
var<workgroup> qw: array<u32, 2048>;
var<workgroup> kw: array<u32, 4160>;

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let kvh = wg.x;
    let g = pr.heads / pr.kv_heads;
    let qpt = RT / g;
    let q0 = (wg.y / pr.chunks) * qpt;
    let j0 = (wg.y % pr.chunks) * KT;
    if j0 > q0 + qpt - 1u {
        return;
    }
    let dw = pr.d / 2u;
    let tokens = pr.tokens;
    let h0 = kvh * g;
    for (var i = t; i < RT * dw; i += 256u) {
        let r = i / dw;
        let w = i % dw;
        let tq = q0 + r / g;
        var word = 0u;
        if tq < tokens {
            word = q[(tq * pr.heads + h0 + r % g) * dw + w];
        }
        qw[r * QS + w] = word;
    }
    for (var i = t; i < KT * dw; i += 256u) {
        let jj = i / dw;
        let w = i % dw;
        let j = j0 + jj;
        var word = 0u;
        if j < tokens {
            word = k[(j * pr.kv_heads + kvh) * dw + w];
        }
        kw[jj * KS + w] = word;
    }
    workgroupBarrier();

    let jj = t % KT;
    let rb = t / KT;
    var dot: array<f32, 8>;
    for (var i = 0u; i < 8u; i++) {
        dot[i] = 0.0;
    }
    let kb = jj * KS;
    for (var c = 0u; c < dw; c += 4u) {
        let k0 = kw[kb + c];
        let k1 = kw[kb + c + 1u];
        let k2 = kw[kb + c + 2u];
        let k3 = kw[kb + c + 3u];
        for (var i = 0u; i < 8u; i++) {
            let qb = (rb + 4u * i) * QS + c;
            let w0 = qw[qb];
            let w1 = qw[qb + 1u];
            let w2 = qw[qb + 2u];
            let w3 = qw[qb + 3u];
            var a = dot[i];
            a += lo(k0) * lo(w0) + hi(k0) * hi(w0);
            a += lo(k1) * lo(w1) + hi(k1) * hi(w1);
            a += lo(k2) * lo(w2) + hi(k2) * hi(w2);
            a += lo(k3) * lo(w3) + hi(k3) * hi(w3);
            dot[i] = a;
        }
    }
    let j = j0 + jj;
    for (var i = 0u; i < 8u; i++) {
        let r = rb + 4u * i;
        let tq = q0 + r / g;
        if tq < tokens && j <= tq {
            s[(tq * pr.heads + h0 + r % g) * tokens + j] = dot[i] * pr.scale;
        }
    }
}
