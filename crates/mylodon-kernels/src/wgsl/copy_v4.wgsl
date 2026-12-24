struct P { words: u32, src_at: u32, dst_at: u32, row: u32, p4: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<u32>>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.y * p.row + id.x;
    if i < p.words {
        dst[p.dst_at + i] = src[p.src_at + i];
    }
}
