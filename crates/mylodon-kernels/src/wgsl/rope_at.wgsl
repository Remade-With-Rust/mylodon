
struct P {
    rows: u32,
    heads: u32,
    heads_k: u32,
    d: u32,
    pos: u32,
    at: u32,
    units: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> k: array<u32>;
@group(0) @binding(2) var<storage, read> cs: array<f32>;
@group(0) @binding(3) var<storage, read> sn: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_q: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_k: array<u32>;
@group(0) @binding(6) var<uniform> pr: P;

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

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let half = pr.d / 2u;
    let pairs = half / 2u;
    let per_row = (pr.heads + pr.heads_k) * pairs;
    for (var u = gid.x; u < pr.units; u += nwg.x * 256u) {
        let row = u / per_row;
        let rem = u % per_row;
        let head = rem / pairs;
        let i = 2u * (rem % pairs);
        let t = (pr.pos + row) * pr.d + i;
        let c0 = cs[t];
        let c1 = cs[t + 1u];
        let s0 = sn[t];
        let s1 = sn[t + 1u];
        if head < pr.heads {
            let base = (row * pr.heads + head) * pr.d;
            let w1 = q[(base + i) / 2u];
            let w2 = q[(base + half + i) / 2u];
            let a1 = lo(w1);
            let b1 = hi(w1);
            let a2 = lo(w2);
            let b2 = hi(w2);
            out_q[(base + i) / 2u] = bfn(a1 * c0 - a2 * s0) | (bfn(b1 * c1 - b2 * s1) << 16u);
            out_q[(base + half + i) / 2u] = bfn(a2 * c0 + a1 * s0) | (bfn(b2 * c1 + b1 * s1) << 16u);
        } else {
            let base = (row * pr.heads_k + head - pr.heads) * pr.d;
            let w1 = k[(base + i) / 2u];
            let w2 = k[(base + half + i) / 2u];
            let a1 = lo(w1);
            let b1 = hi(w1);
            let a2 = lo(w2);
            let b2 = hi(w2);
            out_k[(pr.at + base + i) / 2u] = bfn(a1 * c0 - a2 * s0) | (bfn(b1 * c1 - b2 * s1) << 16u);
            out_k[(pr.at + base + half + i) / 2u] = bfn(a2 * c0 + a1 * s0) | (bfn(b2 * c1 + b1 * s1) << 16u);
        }
    }
}
