enable f16;
enable wgpu_cooperative_matrix;

struct P { m: u32, n: u32, k: u32, acc: u32, alpha: f32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read_write> c: array<u32>;
@group(0) @binding(3) var<uniform> p: P;

const KC: u32 = 64u;
const LD: u32 = 72u;
const HALF: u32 = 4608u;
var<workgroup> sb: array<f16, 9216>;
var<workgroup> so: array<f32, 2048>;

struct Raw { d: u32, sw: u32, l0: u32, l1: u32, l2: u32, l3: u32, h0: u32, h1: u32, h2: u32, h3: u32 }

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn rounded(v: f32) -> f32 {
    return bitcast<f32>(bf(v) << 16u);
}

fn fetch(t: u32, col: u32, kk: u32) -> Raw {
    let n_row = col + t / 4u;
    let kc = kk + 16u * (t % 4u);
    let base = (n_row * (p.k / 256u) + kc / 256u) * 56u;
    let w = kc % 256u;
    let h = w / 128u;
    let s = (w % 128u) / 32u;
    let l = w % 32u;
    let sa = 16u + h * 8u + l / 16u + 2u * s;
    let qa = base + (96u + h * 64u + (s & 1u) * 32u + l) / 4u;
    let ha = base + (32u + h * 32u + l) / 4u;
    return Raw(b[base], b[base + sa / 4u], b[qa], b[qa + 1u], b[qa + 2u], b[qa + 3u], b[ha], b[ha + 1u], b[ha + 2u], b[ha + 3u]);
}

fn put4(at: u32, ql: u32, qh: u32, nib: u32, hs: u32, scale: f32) {
    for (var e = 0u; e < 4u; e += 2u) {
        let c0 = ((ql >> (8u * e + nib)) & 15u) | (((qh >> (8u * e + hs)) & 3u) << 4u);
        let c1 = ((ql >> (8u * e + 8u + nib)) & 15u) | (((qh >> (8u * e + 8u + hs)) & 3u) << 4u);

        sb[at + e] = f16(rounded(scale * f32(i32(c0) - 32)));
        sb[at + e + 1u] = f16(rounded(scale * f32(i32(c1) - 32)));
    }
}

fn store(t: u32, kk: u32, half: u32, r: Raw) {
    let w = (kk + 16u * (t % 4u)) % 256u;
    let h = w / 128u;
    let s = (w % 128u) / 32u;
    let l = w % 32u;
    let sa = 16u + h * 8u + l / 16u + 2u * s;
    let sbyte = (r.sw >> ((sa % 4u) * 8u)) & 0xffu;
    let sv = select(i32(sbyte), i32(sbyte) - 256, sbyte >= 128u);
    let scale = unpack2x16float(r.d).x * f32(sv);
    let nib = (s >> 1u) * 4u;
    let hs = 2u * s;
    let so0 = half + (t / 4u) * LD + 16u * (t % 4u);
    put4(so0 + 0u, r.l0, r.h0, nib, hs, scale);
    put4(so0 + 4u, r.l1, r.h1, nib, hs, scale);
    put4(so0 + 8u, r.l2, r.h2, nib, hs, scale);
    put4(so0 + 12u, r.l3, r.h3, nib, hs, scale);
}

fn drain(t: u32, wg: vec3<u32>, col: u32, rr: u32, cc: u32) {
    let sg = t / 32u;
    let l = t % 32u;
    for (var j = 0u; j < 4u; j++) {
        let e = l + j * 32u;
        let r = e / 8u;
        let wcol = e % 8u;
        let gr = wg.y * 256u + sg * 32u + rr * 16u + r;
        let gc = col + cc * 16u + wcol * 2u;
        if gr < p.m && gc < p.n {
            let v0 = p.alpha * so[sg * 256u + r * 16u + wcol * 2u];
            let v1 = p.alpha * so[sg * 256u + r * 16u + wcol * 2u + 1u];
            c[(gr * p.n + gc) / 2u] = bf(v0) | (bf(v1) << 16u);
        }
    }
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let k = p.k;

    let lda = select(p.p5, k, p.p5 == 0u);
    let sg = t / 32u;
    let row0 = wg.y * 256u + sg * 32u;
    let live = row0 < p.m;
    let col = wg.x * 64u;
    var c00: coop_mat16x16<f32, C>;
    var c01: coop_mat16x16<f32, C>;
    var c02: coop_mat16x16<f32, C>;
    var c03: coop_mat16x16<f32, C>;
    var c10: coop_mat16x16<f32, C>;
    var c11: coop_mat16x16<f32, C>;
    var c12: coop_mat16x16<f32, C>;
    var c13: coop_mat16x16<f32, C>;
    store(t, 0u, 0u, fetch(t, col, 0u));
    workgroupBarrier();
    var cur: u32 = 0u;
    var kk: u32 = 0u;
    loop {
        if kk >= k { break; }
        let nxt = kk + KC;
        var raw: Raw;
        if nxt < k {
            raw = fetch(t, col, nxt);
        }
        for (var ks = 0u; ks < KC; ks += 16u) {

            if live {
                let b0 = coopLoad<coop_mat16x16<f16, B>>(&sb[cur + 0u * LD + ks], LD);
                let b1 = coopLoad<coop_mat16x16<f16, B>>(&sb[cur + 16u * LD + ks], LD);
                let b2 = coopLoad<coop_mat16x16<f16, B>>(&sb[cur + 32u * LD + ks], LD);
                let b3 = coopLoad<coop_mat16x16<f16, B>>(&sb[cur + 48u * LD + ks], LD);
                let ka = kk + ks;
                let a0 = coopLoadT<coop_mat16x16<f16, A>>(&a[(row0 + 0u) * lda + ka], lda);
                c00 = coopMultiplyAdd(a0, b0, c00);
                c01 = coopMultiplyAdd(a0, b1, c01);
                c02 = coopMultiplyAdd(a0, b2, c02);
                c03 = coopMultiplyAdd(a0, b3, c03);
                let a1 = coopLoadT<coop_mat16x16<f16, A>>(&a[(row0 + 16u) * lda + ka], lda);
                c10 = coopMultiplyAdd(a1, b0, c10);
                c11 = coopMultiplyAdd(a1, b1, c11);
                c12 = coopMultiplyAdd(a1, b2, c12);
                c13 = coopMultiplyAdd(a1, b3, c13);
            }
        }
        cur = HALF - cur;
        if nxt < k {
            store(t, nxt, cur, raw);
        }
        workgroupBarrier();
        kk = nxt;
    }
    let at = sg * 256u;
    coopStoreT(c00, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 0u, 0u);
    workgroupBarrier();
    coopStoreT(c10, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 1u, 0u);
    workgroupBarrier();
    coopStoreT(c01, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 0u, 1u);
    workgroupBarrier();
    coopStoreT(c11, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 1u, 1u);
    workgroupBarrier();
    coopStoreT(c02, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 0u, 2u);
    workgroupBarrier();
    coopStoreT(c12, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 1u, 2u);
    workgroupBarrier();
    coopStoreT(c03, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 0u, 3u);
    workgroupBarrier();
    coopStoreT(c13, &so[at], 16u);
    workgroupBarrier();
    drain(t, wg, col, 1u, 3u);
    workgroupBarrier();
}
