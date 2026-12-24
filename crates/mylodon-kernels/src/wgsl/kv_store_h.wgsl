enable f16;

struct P { words: u32, live: u32, dst_at: u32, p3: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> k: array<u32>;
@group(0) @binding(1) var<storage, read> v: array<u32>;
@group(0) @binding(2) var<storage, read_write> ck: array<u32>;
@group(0) @binding(3) var<storage, read_write> cv: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<vec2<f16>>;
@group(0) @binding(5) var<uniform> p: P;

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= p.words {
        return;
    }
    var kw = 0u;
    var vw = 0u;
    if i < p.live {
        kw = k[i];
        vw = v[i];
        ck[p.dst_at + i] = kw;
        cv[p.dst_at + i] = vw;
    }
    out[i] = vec2<f16>(f16(lo(kw)), f16(hi(kw)));
    out[p.words + i] = vec2<f16>(f16(lo(vw)), f16(hi(vw)));
}
