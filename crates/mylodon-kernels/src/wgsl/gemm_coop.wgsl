
enable f16;
enable wgpu_cooperative_matrix;

struct P {
    m: u32,
    n: u32,
    k: u32,
    acc: u32,
    alpha: f32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> c: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 32u;

const LD: u32 = 40u;

var<workgroup> sa: array<f16, 2560>;
var<workgroup> sb: array<f16, 2560>;
var<workgroup> so: array<f32, 4096>;

fn lo(w: u32) -> f32 {
    return bitcast<f32>(w << 16u);
}

fn hi(w: u32) -> f32 {
    return bitcast<f32>(w & 0xffff0000u);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    gemm(wg, t, 0u);
}

@compute @workgroup_size(128)
fn main_kq4(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    gemm(wg, t, 1u);
}

@compute @workgroup_size(128)
fn main_kq6(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    gemm(wg, t, 2u);
}

fn gemm(wg: vec3<u32>, t: u32, kind: u32) {
    let m = p.m;
    let n = p.n;
    let k = p.k;
    let kw = k / 2u;
    let row0 = wg.y * BM;
    let col0 = wg.x * BN;
    let warp = t / 32u;
    let wr = (warp / 2u) * 32u;
    let wc = (warp % 2u) * 32u;
    var c00: coop_mat16x16<f32, C>;
    var c01: coop_mat16x16<f32, C>;
    var c10: coop_mat16x16<f32, C>;
    var c11: coop_mat16x16<f32, C>;
    var kk: u32 = 0u;
    loop {
        if kk >= k {
            break;
        }

        var i: u32 = 0u;
        loop {
            if i >= 8u {
                break;
            }
            let e = t + i * 128u;
            let r = e / 16u;
            let wcol = e % 16u;
            let kc = kk + wcol * 2u;
            let s = r * LD + wcol * 2u;
            var wa: u32 = 0u;
            let gr = row0 + r;
            if gr < m && kc < k {
                wa = a[gr * kw + kc / 2u];
            }
            sa[s] = f16(lo(wa));
            sa[s + 1u] = f16(hi(wa));
            let gc = col0 + r;
            var v = vec2<f32>(0.0, 0.0);
            if gc < n && kc < k {
                if kind == 1u {
                    let q = kq4_pair(gc, kc, k);
                    v = vec2<f32>(rounded(q.x), rounded(q.y));
                } else if kind == 2u {
                    let q = kq6_pair(gc, kc, k);
                    v = vec2<f32>(rounded(q.x), rounded(q.y));
                } else {
                    let wb = b[gc * kw + kc / 2u];
                    v = vec2<f32>(lo(wb), hi(wb));
                }
            }
            sb[s] = f16(v.x);
            sb[s + 1u] = f16(v.y);
            i += 1u;
        }
        workgroupBarrier();
        var ks: u32 = 0u;
        loop {
            if ks >= BK {
                break;
            }
            let a0 = coopLoadT<coop_mat16x16<f16, A>>(&sa[wr * LD + ks], LD);
            let a1 = coopLoadT<coop_mat16x16<f16, A>>(&sa[(wr + 16u) * LD + ks], LD);

            let b0 = coopLoad<coop_mat16x16<f16, B>>(&sb[wc * LD + ks], LD);
            let b1 = coopLoad<coop_mat16x16<f16, B>>(&sb[(wc + 16u) * LD + ks], LD);
            c00 = coopMultiplyAdd(a0, b0, c00);
            c01 = coopMultiplyAdd(a0, b1, c01);
            c10 = coopMultiplyAdd(a1, b0, c10);
            c11 = coopMultiplyAdd(a1, b1, c11);
            ks += 16u;
        }
        workgroupBarrier();
        kk += BK;
    }
    coopStoreT(c00, &so[wr * BN + wc], BN);
    coopStoreT(c01, &so[wr * BN + wc + 16u], BN);
    coopStoreT(c10, &so[(wr + 16u) * BN + wc], BN);
    coopStoreT(c11, &so[(wr + 16u) * BN + wc + 16u], BN);
    workgroupBarrier();

    var j: u32 = 0u;
    loop {
        if j >= 16u {
            break;
        }
        let e = t + j * 128u;
        let r = e / 32u;
        let wcol = e % 32u;
        let gr = row0 + r;
        let gc = col0 + wcol * 2u;
        if gr < m && gc < n {
            var v0 = p.alpha * so[r * BN + wcol * 2u];
            var v1 = p.alpha * so[r * BN + wcol * 2u + 1u];
            let at = (gr * n + gc) / 2u;
            if p.acc != 0u {
                let old = c[at];
                v0 = v0 + lo(old);
                v1 = v1 + hi(old);
            }
            c[at] = bf(v0) | (bf(v1) << 16u);
        }
        j += 1u;
    }
}
