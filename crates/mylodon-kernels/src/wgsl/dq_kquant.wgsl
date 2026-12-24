
struct P {
    blocks: u32,
    kind: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> b: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<uniform> p: P;

fn expand(blk: u32, t: u32, kind: u32, half: bool) {
    let kc = blk * 256u + t * 2u;
    let k = p.blocks * 256u;
    var v: vec2<f32>;
    if kind == 1u {
        v = kq4_pair(0u, kc, k);
    } else {
        v = kq6_pair(0u, kc, k);
    }
    if half {
        out[blk * 128u + t] = pack2x16float(vec2<f32>(rounded(v.x), rounded(v.y)));
    } else {
        out[blk * 128u + t] = bf(v.x) | (bf(v.y) << 16u);
    }
}

fn blocks_of(wg: u32, nw: u32, t: u32, kind: u32, half: bool) {
    var blk = wg;
    loop {
        if blk >= p.blocks {
            break;
        }
        expand(blk, t, kind, half);
        blk += nw;
    }
}

@compute @workgroup_size(128)
fn dq_kq4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    blocks_of(wg.x, nw.x, t, 1u, false);
}

@compute @workgroup_size(128)
fn dq_kq6(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    blocks_of(wg.x, nw.x, t, 2u, false);
}

@compute @workgroup_size(128)
fn dq_kq4_h(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    blocks_of(wg.x, nw.x, t, 1u, true);
}

@compute @workgroup_size(128)
fn dq_kq6_h(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    blocks_of(wg.x, nw.x, t, 2u, true);
}

@compute @workgroup_size(128)
fn to_h_tiles(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let along = p.p4 / 8u;
    for (var tile = wg.x; tile < p.p3; tile += nw.x) {
        let row = tile / along * 16u + t / 8u;
        var w: u32 = 0u;
        if row < p.p2 {
            let x = b[row * p.p4 + tile % along * 8u + t % 8u];
            w = pack2x16float(vec2<f32>(bitcast<f32>(x << 16u), bitcast<f32>(x & 0xffff0000u)));
        }
        out[tile * 128u + t] = w;
    }
}

@compute @workgroup_size(128)
fn to_h(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    var i = wg.x * 128u + t;
    loop {
        if i >= p.p3 {
            break;
        }

        var src = i;
        var real = i < p.p2;
        if p.p5 != 0u {
            let r = i / p.p5;
            let c = i % p.p5;
            src = r * p.p4 + c;
            real = c < p.p4 && src < p.p2;
        }
        var w: u32 = 0u;
        if real {
            let x = b[src];
            w = pack2x16float(vec2<f32>(bitcast<f32>(x << 16u), bitcast<f32>(x & 0xffff0000u)));
        }
        out[i] = w;
        i += nw.x * 128u;
    }
}