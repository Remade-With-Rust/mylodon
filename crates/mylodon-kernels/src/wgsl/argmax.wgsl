
struct P {
    n: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}


@group(0) @binding(0) var<storage, read> x: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<i32>;
@group(0) @binding(2) var<storage, read_write> part: array<u32>;
@group(0) @binding(3) var<uniform> pr: P;

const PARTS: u32 = 64u;

var<workgroup> best_v: array<f32, 256>;
var<workgroup> best_i: array<u32, 256>;

fn beats(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    return v > bv || (v == bv && i < bi);
}

fn scan(t: u32, lo_w: u32, hi_w: u32) -> vec2<u32> {
    var bv = bitcast<f32>(0xff800000u);
    var bi = 0xffffffffu;
    for (var c = lo_w + 4u * t; c < hi_w; c += 1024u) {
        for (var j = 0u; j < 4u; j++) {
            let w = c + j;
            if w < hi_w {
                let word = x[w];
                let i0 = 2u * w;
                let v0 = bitcast<f32>(word << 16u);
                if beats(v0, i0, bv, bi) {
                    bv = v0;
                    bi = i0;
                }
                let v1 = bitcast<f32>(word & 0xffff0000u);
                if i0 + 1u < pr.n && beats(v1, i0 + 1u, bv, bi) {
                    bv = v1;
                    bi = i0 + 1u;
                }
            }
        }
    }
    return vec2<u32>(bitcast<u32>(bv), bi);
}

fn meet(t: u32, b: vec2<u32>) {
    best_v[t] = bitcast<f32>(b.x);
    best_i[t] = b.y;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if t < s && beats(best_v[t + s], best_i[t + s], best_v[t], best_i[t]) {
            best_v[t] = best_v[t + s];
            best_i[t] = best_i[t + s];
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn main_part(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let words = (pr.n + 1u) / 2u;

    let run = ((words + PARTS - 1u) / PARTS + 3u) / 4u * 4u;
    let lo_w = min(wg.x * run, words);
    let hi_w = min(lo_w + run, words);
    meet(t, scan(t, lo_w, hi_w));
    if t == 0u {
        part[2u * wg.x] = bitcast<u32>(best_v[0]);
        part[2u * wg.x + 1u] = best_i[0];
    }
}

@compute @workgroup_size(256)
fn main_final(@builtin(local_invocation_index) t: u32) {
    var b = vec2<u32>(0xff800000u, 0xffffffffu);
    if t < PARTS {
        b = vec2<u32>(part[2u * t], part[2u * t + 1u]);
    }
    meet(t, b);
    if t == 0u {
        out[0] = select(i32(best_i[0]), 0, best_i[0] == 0xffffffffu);
    }
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
    let words = (pr.n + 1u) / 2u;
    var bv = bitcast<f32>(0xff800000u);
    var bi = 0xffffffffu;
    for (var c = 4u * t; c < words; c += 1024u) {
        for (var j = 0u; j < 4u; j++) {
            let w = c + j;
            if w < words {
                let word = x[w];
                let i0 = 2u * w;
                let v0 = bitcast<f32>(word << 16u);
                if beats(v0, i0, bv, bi) {
                    bv = v0;
                    bi = i0;
                }
                let v1 = bitcast<f32>(word & 0xffff0000u);
                if i0 + 1u < pr.n && beats(v1, i0 + 1u, bv, bi) {
                    bv = v1;
                    bi = i0 + 1u;
                }
            }
        }
    }
    best_v[t] = bv;
    best_i[t] = bi;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if t < s && beats(best_v[t + s], best_i[t + s], best_v[t], best_i[t]) {
            best_v[t] = best_v[t + s];
            best_i[t] = best_i[t + s];
        }
        workgroupBarrier();
    }
    if t == 0u {

        out[0] = select(i32(best_i[0]), 0, best_i[0] == 0xffffffffu);
    }
}
