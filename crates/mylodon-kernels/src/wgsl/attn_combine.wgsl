
struct P {
    rows: u32,
    parts: u32,
    d: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> acc: array<f32>;
@group(0) @binding(1) var<storage, read> ml: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@group(0) @binding(3) var<uniform> pr: P;

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dw = pr.d / 2u;
    let row = gid.x / 64u;
    let w = gid.x % 64u;
    if row >= pr.rows || w >= dw {
        return;
    }
    let base = row * pr.parts;
    let ninf = bitcast<f32>(0xff800000u);
    var top = ninf;
    for (var i = 0u; i < pr.parts; i++) {
        top = max(top, ml[(base + i) * 2u]);
    }
    var l = 0.0;
    var s0 = 0.0;
    var s1 = 0.0;
    for (var i = 0u; i < pr.parts; i++) {
        let m = ml[(base + i) * 2u];
        if m > ninf {
            let e = exp(m - top);
            l += ml[(base + i) * 2u + 1u] * e;
            let a = (base + i) * pr.d + 2u * w;
            s0 += acc[a] * e;
            s1 += acc[a + 1u] * e;
        }
    }
    let r0 = select(0.0, s0 / l, l > 0.0);
    let r1 = select(0.0, s1 / l, l > 0.0);
    out[row * dw + w] = bf(r0) | (bf(r1) << 16u);
}
