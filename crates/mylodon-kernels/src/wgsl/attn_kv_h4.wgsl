enable f16;

struct P { words: u32, live: u32, p2: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> k: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> v: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec2<f16>>;
@group(0) @binding(3) var<uniform> p: P;

fn h(word: u32) -> vec2<f16> {
    return vec2<f16>(f16(bitcast<f32>(word << 16u)), f16(bitcast<f32>(word & 0xffff0000u)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let quads = p.words / 4u;
    if i >= quads {
        return;
    }
    var kw = vec4<u32>(0u);
    var vw = vec4<u32>(0u);
    if i < p.live / 4u {
        kw = k[i];
        vw = v[i];
    }

    out[4u * i] = h(kw.x);
    out[4u * i + 1u] = h(kw.y);
    out[4u * i + 2u] = h(kw.z);
    out[4u * i + 3u] = h(kw.w);
    out[p.words + 4u * i] = h(vw.x);
    out[p.words + 4u * i + 1u] = h(vw.y);
    out[p.words + 4u * i + 2u] = h(vw.z);
    out[p.words + 4u * i + 3u] = h(vw.w);
}
