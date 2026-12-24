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

struct Raw { dm: u32, s0: u32, s1: u32, s2: u32, q0: u32, q1: u32, q2: u32, q3: u32 }

fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn rounded(v: f32) -> f32 {
    return bitcast<f32>(bf(v) << 16u);
}

fn byte3(w0: u32, w1: u32, w2: u32, off: u32) -> u32 {
    let w = select(select(w2, w1, off < 8u), w0, off < 4u);
    return (w >> ((off % 4u) * 8u)) & 0xffu;
}

fn fetch(t: u32, col: u32, kk: u32) -> Raw {
    let n_row = col + t / 4u;
    let kc = kk + 16u * (t % 4u);
    let base = (n_row * (p.k / 256u) + kc / 256u) * 36u;
    let w = kc % 256u;
    let q0 = base + 4u + (w / 64u) * 8u + (w % 32u) / 4u;
    return Raw(b[base], b[base + 1u], b[base + 2u], b[base + 3u], b[q0], b[q0 + 1u], b[q0 + 2u], b[q0 + 3u]);
}

fn put4(at: u32, word: u32, shift: u32, s: f32, o: f32) {
    for (var e = 0u; e < 4u; e += 2u) {
        let c0 = ((word >> (8u * e)) >> shift) & 15u;
        let c1 = ((word >> (8u * e + 8u)) >> shift) & 15u;

        sb[at + e] = f16(rounded(s * f32(c0) + o));
        sb[at + e + 1u] = f16(rounded(s * f32(c1) + o));
    }
}

fn store(t: u32, kk: u32, half: u32, r: Raw) {
    let w = (kk + 16u * (t % 4u)) % 256u;
    let j = w / 32u;
    let dm = unpack2x16float(r.dm);
    var sc: u32;
    var mn: u32;

    if j < 4u {
        sc = byte3(r.s0, r.s1, r.s2, j) & 63u;
        mn = byte3(r.s0, r.s1, r.s2, 4u + j) & 63u;
    } else {
        sc = (byte3(r.s0, r.s1, r.s2, 4u + j) & 15u) | ((byte3(r.s0, r.s1, r.s2, j - 4u) >> 6u) << 4u);
        mn = (byte3(r.s0, r.s1, r.s2, 4u + j) >> 4u) | ((byte3(r.s0, r.s1, r.s2, j) >> 6u) << 4u);
    }
    let s = dm.x * f32(sc);
    let o = -(dm.y * f32(mn));
    let shift = select(0u, 4u, (w % 64u) >= 32u);
    let so0 = half + (t / 4u) * LD + 16u * (t % 4u);
    put4(so0 + 0u, r.q0, shift, s, o);
    put4(so0 + 4u, r.q1, shift, s, o);
    put4(so0 + 8u, r.q2, shift, s, o);
    put4(so0 + 12u, r.q3, shift, s, o);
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
