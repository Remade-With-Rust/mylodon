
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

@group(0) @binding(0) var<storage, read> e: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> g: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> h: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> pr: P;

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn rounded(v: f32) -> f32 {
    return bitcast<f32>(bf(v) << 16u);
}

fn act(ev: f32, gv: f32) -> u32 {
    let sig = 1.0 / (1.0 + exp2(-ev * 1.4426950408889634));
    return bf(rounded(ev * sig) * gv);
}

fn word(we: u32, wg: u32) -> u32 {
    let lo = act(bitcast<f32>(we << 16u), bitcast<f32>(wg << 16u));
    let hi = act(bitcast<f32>(we & 0xffff0000u), bitcast<f32>(wg & 0xffff0000u));
    return lo | (hi << 16u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if i * 8u >= pr.n {
        return;
    }
    let ve = e[i];
    let vg = g[i];
    h[i] = vec4<u32>(word(ve.x, vg.x), word(ve.y, vg.y), word(ve.z, vg.z), word(ve.w, vg.w));
}
