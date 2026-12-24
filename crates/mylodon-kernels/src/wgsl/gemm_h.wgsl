
enable f16;
enable wgpu_cooperative_matrix;

struct P { m: u32, n: u32, k: u32, acc: u32, alpha: f32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<f16>;
@group(0) @binding(2) var<storage, read_write> c: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

var<workgroup> so: array<f32, 8192>;

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn drain(t: u32, wg: vec3<u32>, col: u32) {
    var j: u32 = 0u;
    loop {
        if j >= 32u { break; }
        let e = t + j * 128u;
        let r = e / 16u;
        let wcol = e % 16u;
        let gr = wg.y * 256u + r;
        let gc = col + wcol * 2u;
        if gr < p.m && gc < p.n {
            let v0 = p.alpha * so[r * 32u + wcol * 2u];
            let v1 = p.alpha * so[r * 32u + wcol * 2u + 1u];
            c[(gr * p.n + gc) / 2u] = bf(v0) | (bf(v1) << 16u);
        }
        j += 1u;
    }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let k = p.k;

    let lda = select(p.p5, k, p.p5 == 0u);
    let sg = t / 32u;
    let row0 = wg.y * 256u + sg * 64u;
    let col = wg.x * 64u;
    var c00: coop_mat16x16<f32, C>;
    var c01: coop_mat16x16<f32, C>;
    var c02: coop_mat16x16<f32, C>;
    var c03: coop_mat16x16<f32, C>;
    var c10: coop_mat16x16<f32, C>;
    var c11: coop_mat16x16<f32, C>;
    var c12: coop_mat16x16<f32, C>;
    var c13: coop_mat16x16<f32, C>;
    var c20: coop_mat16x16<f32, C>;
    var c21: coop_mat16x16<f32, C>;
    var c22: coop_mat16x16<f32, C>;
    var c23: coop_mat16x16<f32, C>;
    var c30: coop_mat16x16<f32, C>;
    var c31: coop_mat16x16<f32, C>;
    var c32: coop_mat16x16<f32, C>;
    var c33: coop_mat16x16<f32, C>;
    var kk: u32 = 0u;
    loop {
        if kk >= k { break; }
        let b0 = coopLoad<coop_mat16x16<f16, B>>(&b[(col + 0u) * k + kk], k);
        let b1 = coopLoad<coop_mat16x16<f16, B>>(&b[(col + 16u) * k + kk], k);
        let b2 = coopLoad<coop_mat16x16<f16, B>>(&b[(col + 32u) * k + kk], k);
        let b3 = coopLoad<coop_mat16x16<f16, B>>(&b[(col + 48u) * k + kk], k);
        let a0 = coopLoadT<coop_mat16x16<f16, A>>(&a[(row0 + 0u) * lda + kk], lda);
        c00 = coopMultiplyAdd(a0, b0, c00);
        c01 = coopMultiplyAdd(a0, b1, c01);
        c02 = coopMultiplyAdd(a0, b2, c02);
        c03 = coopMultiplyAdd(a0, b3, c03);
        let a1 = coopLoadT<coop_mat16x16<f16, A>>(&a[(row0 + 16u) * lda + kk], lda);
        c10 = coopMultiplyAdd(a1, b0, c10);
        c11 = coopMultiplyAdd(a1, b1, c11);
        c12 = coopMultiplyAdd(a1, b2, c12);
        c13 = coopMultiplyAdd(a1, b3, c13);
        let a2 = coopLoadT<coop_mat16x16<f16, A>>(&a[(row0 + 32u) * lda + kk], lda);
        c20 = coopMultiplyAdd(a2, b0, c20);
        c21 = coopMultiplyAdd(a2, b1, c21);
        c22 = coopMultiplyAdd(a2, b2, c22);
        c23 = coopMultiplyAdd(a2, b3, c23);
        let a3 = coopLoadT<coop_mat16x16<f16, A>>(&a[(row0 + 48u) * lda + kk], lda);
        c30 = coopMultiplyAdd(a3, b0, c30);
        c31 = coopMultiplyAdd(a3, b1, c31);
        c32 = coopMultiplyAdd(a3, b2, c32);
        c33 = coopMultiplyAdd(a3, b3, c33);
        kk += 16u;
    }
    let rs = sg * 64u;
    coopStoreT(c00, &so[(rs + 0u) * 32u + 0u], 32u);
    coopStoreT(c01, &so[(rs + 0u) * 32u + 16u], 32u);
    coopStoreT(c10, &so[(rs + 16u) * 32u + 0u], 32u);
    coopStoreT(c11, &so[(rs + 16u) * 32u + 16u], 32u);
    coopStoreT(c20, &so[(rs + 32u) * 32u + 0u], 32u);
    coopStoreT(c21, &so[(rs + 32u) * 32u + 16u], 32u);
    coopStoreT(c30, &so[(rs + 48u) * 32u + 0u], 32u);
    coopStoreT(c31, &so[(rs + 48u) * 32u + 16u], 32u);
    workgroupBarrier();
    drain(t, wg, col + 0u);
    workgroupBarrier();
    coopStoreT(c02, &so[(rs + 0u) * 32u + 0u], 32u);
    coopStoreT(c03, &so[(rs + 0u) * 32u + 16u], 32u);
    coopStoreT(c12, &so[(rs + 16u) * 32u + 0u], 32u);
    coopStoreT(c13, &so[(rs + 16u) * 32u + 16u], 32u);
    coopStoreT(c22, &so[(rs + 32u) * 32u + 0u], 32u);
    coopStoreT(c23, &so[(rs + 32u) * 32u + 16u], 32u);
    coopStoreT(c32, &so[(rs + 48u) * 32u + 0u], 32u);
    coopStoreT(c33, &so[(rs + 48u) * 32u + 16u], 32u);
    workgroupBarrier();
    drain(t, wg, col + 32u);
    workgroupBarrier();
}
