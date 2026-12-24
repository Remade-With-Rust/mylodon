struct P { pairs: u32, splits: u32, stride: u32, alpha: f32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> c: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= p.pairs {
        return;
    }
    var s0 = 0.0;
    var s1 = 0.0;
    for (var s = 0u; s < p.splits; s++) {
        s0 = s0 + part[s * p.stride + 2u * i];
        s1 = s1 + part[s * p.stride + 2u * i + 1u];
    }
    c[i] = bf(p.alpha * s0) | (bf(p.alpha * s1) << 16u);
}
