
struct P {
    heads: u32,
    kv_heads: u32,
    d: u32,
    past: u32,
    parts: u32,

    per: u32,
    scale: f32,
    eps: f32,
}

@group(0) @binding(2) var<storage, read> v: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
@group(0) @binding(4) var<storage, read_write> acc: array<f32>;
@group(0) @binding(5) var<storage, read_write> ml: array<f32>;

const KMAX: u32 = 512u;
var<workgroup> qs: array<f32, 2048>;
var<workgroup> ss: array<f32, 4096>;
var<workgroup> stat: array<f32, 16>;

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let kvh = wg.x;
    let tq = wg.y / pr.parts;
    let part = wg.y % pr.parts;
    let g = pr.heads / pr.kv_heads;
    let d = pr.d;
    let dw = d / 2u;
    let h0 = kvh * g;
    let hik = pr.past + tq + 1u;
    let per = pr.per & 0xffffu;
    let window = pr.per >> 16u;
    let first = select(0u, hik - window, window > 0u && hik > window);
    let plo = first + part * per;
    let phi = min(plo + per, hik);
    let cnt = select(0u, phi - plo, phi > plo);

    prep(t, tq, kvh, h0, g, plo < hik && hik - 1u < phi);
    storageBarrier();
    workgroupBarrier();

    for (var i = t; i < g * cnt; i += 256u) {
        let j = i / g;
        let hh = i % g;
        let kb = ((plo + j) * pr.kv_heads + kvh) * dw;
        let qo = hh * d;
        var dot = 0.0;
        for (var c = 0u; c < dw; c += 4u) {
            let w0 = k[kb + c];
            let w1 = k[kb + c + 1u];
            let w2 = k[kb + c + 2u];
            let w3 = k[kb + c + 3u];
            let o = qo + 2u * c;
            dot += lo(w0) * qs[o] + hi(w0) * qs[o + 1u];
            dot += lo(w1) * qs[o + 2u] + hi(w1) * qs[o + 3u];
            dot += lo(w2) * qs[o + 4u] + hi(w2) * qs[o + 5u];
            dot += lo(w3) * qs[o + 6u] + hi(w3) * qs[o + 7u];
        }
        ss[hh * KMAX + j] = dot * pr.scale;
    }
    workgroupBarrier();

    head_stats(t, g, cnt);

    let stride = pr.kv_heads * dw;
    for (var i = t; i < g * dw; i += 256u) {
        let hh = i / dw;
        let w = i % dw;
        let sb = hh * KMAX;
        var vi = (plo * pr.kv_heads + kvh) * dw + w;
        var a0 = 0.0;
        var a1 = 0.0;
        var j = 0u;
        for (; j + 4u <= cnt; j += 4u) {
            let v0 = v[vi];
            let v1 = v[vi + stride];
            let v2 = v[vi + 2u * stride];
            let v3 = v[vi + 3u * stride];
            let p0 = ss[sb + j];
            let p1 = ss[sb + j + 1u];
            let p2 = ss[sb + j + 2u];
            let p3 = ss[sb + j + 3u];
            a0 += p0 * lo(v0);
            a1 += p0 * hi(v0);
            a0 += p1 * lo(v1);
            a1 += p1 * hi(v1);
            a0 += p2 * lo(v2);
            a1 += p2 * hi(v2);
            a0 += p3 * lo(v3);
            a1 += p3 * hi(v3);
            vi += 4u * stride;
        }
        for (; j < cnt; j++) {
            let p = ss[sb + j];
            let vw = v[vi];
            a0 += p * lo(vw);
            a1 += p * hi(vw);
            vi += stride;
        }
        let row = tq * pr.heads + h0 + hh;
        if pr.parts == 1u {
            let l = stat[8u + hh];
            out[row * dw + w] = bf(a0 / l) | (bf(a1 / l) << 16u);
        } else {
            let at = (row * pr.parts + part) * d + 2u * w;
            acc[at] = a0;
            acc[at + 1u] = a1;
            if w == 0u {
                ml[(row * pr.parts + part) * 2u] = stat[hh];
                ml[(row * pr.parts + part) * 2u + 1u] = stat[8u + hh];
            }
        }
    }
}
