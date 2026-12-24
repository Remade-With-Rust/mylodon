enable f16;
enable wgpu_cooperative_matrix;

struct P { heads: u32, kv_heads: u32, d: u32, tokens: u32, g: u32, p5: u32, scale: f32, past: u32 }
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> k: array<u32>;
@group(0) @binding(2) var<storage, read> v: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
@group(0) @binding(4) var<storage, read_write> lse: array<f32>;
@group(0) @binding(5) var<uniform> p: P;

const LD: u32 = 136u;
const KC: u32 = 32u;
const LP: u32 = 40u;

var<workgroup> kv: array<f16, 8704>;
const VT: u32 = 4352u;
var<workgroup> st: array<f32, 2048>;
var<workgroup> pt: array<f16, 2560>;

var<workgroup> moved: array<u32, 4>;

const SLACK: f32 = 8.0;

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn bf(x: f32) -> u32 {
    let u = bitcast<u32>(x);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn stage(t: u32, kvh: u32, j0: u32, both: bool) {
    let dw = p.d / 2u;
    for (var i = t; i < KC * dw; i += 128u) {
        let r = i / dw;
        let w = i % dw;
        let j = j0 + r;
        var kw = 0u;
        var vw = 0u;
        if j < p.past + p.tokens {
            let at = (j * p.kv_heads + kvh) * dw + w;
            kw = k[at];
            if both {
                vw = v[at];
            }
        }
        kv[r * LD + 2u * w] = f16(lo(kw));
        kv[r * LD + 2u * w + 1u] = f16(hi(kw));
        if both {
            kv[VT + r * LD + 2u * w] = f16(lo(vw));
            kv[VT + r * LD + 2u * w + 1u] = f16(hi(vw));
        }
    }
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let kvh = wg.x;
    let g = p.g;
    let qw = 64u / g;
    // `p5 != 0`: the query blocks heaviest first (the last block has the most causal keys), so the
    // grid's last wave is its lightest. Which workgroup takes a block changes nothing else.
    let by = select(wg.y, (p.tokens + qw - 1u) / qw - 1u - wg.y, p.p5 != 0u);
    let q0 = by * qw;
    let h0 = kvh * g;
    let d = p.d;
    let dw = d / 2u;
    let sg = t / 32u;
    let lane = t % 32u;

    let row = lane / 2u;
    let half = lane % 2u;
    let head = h0 + sg % g;
    let query = q0 + 16u * (sg / g) + row;
    let keys = p.past + p.tokens;
    let kend = min(keys, p.past + q0 + qw);

    let last = p.past + query;

    for (var i = t; i < 64u * dw; i += 128u) {
        let r = i / dw;
        let w = i % dw;
        let s = r / 16u;
        let qi = q0 + 16u * (s / g) + r % 16u;
        var word = 0u;
        if qi < p.tokens {
            word = q[(qi * p.heads + h0 + s % g) * dw + w];
        }
        kv[r * LD + 2u * w] = f16(lo(word));
        kv[r * LD + 2u * w + 1u] = f16(hi(word));
    }
    if t < 4u {
        moved[t] = 0u;
    }
    workgroupBarrier();

    let qa = sg * 16u * LD;
    let a0 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 0u], LD);
    let a1 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 16u], LD);
    let a2 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 32u], LD);
    let a3 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 48u], LD);
    let a4 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 64u], LD);
    let a5 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 80u], LD);
    let a6 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 96u], LD);
    let a7 = coopLoadT<coop_mat16x16<f16, A>>(&kv[qa + 112u], LD);

    let wide = d > 64u;
    let ninf = bitcast<f32>(0xff800000u);

    var mr = ninf;
    var l = 0.0;
    var o0: coop_mat16x16<f32, C>;
    var o1: coop_mat16x16<f32, C>;
    var o2: coop_mat16x16<f32, C>;
    var o3: coop_mat16x16<f32, C>;
    var o4: coop_mat16x16<f32, C>;
    var o5: coop_mat16x16<f32, C>;
    var o6: coop_mat16x16<f32, C>;
    var o7: coop_mat16x16<f32, C>;
    let at = sg * 512u + row * 32u + half * 16u;
    for (var j0 = 0u; j0 < kend; j0 += KC) {
        workgroupBarrier();
        stage(t, kvh, j0, true);
        workgroupBarrier();
        {

            var s0: coop_mat16x16<f32, C>;
            var s1: coop_mat16x16<f32, C>;
            s0 = coopMultiplyAdd(a0, coopLoad<coop_mat16x16<f16, B>>(&kv[0u], LD), s0);
            s1 = coopMultiplyAdd(a0, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 0u], LD), s1);
            s0 = coopMultiplyAdd(a1, coopLoad<coop_mat16x16<f16, B>>(&kv[16u], LD), s0);
            s1 = coopMultiplyAdd(a1, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 16u], LD), s1);
            s0 = coopMultiplyAdd(a2, coopLoad<coop_mat16x16<f16, B>>(&kv[32u], LD), s0);
            s1 = coopMultiplyAdd(a2, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 32u], LD), s1);
            s0 = coopMultiplyAdd(a3, coopLoad<coop_mat16x16<f16, B>>(&kv[48u], LD), s0);
            s1 = coopMultiplyAdd(a3, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 48u], LD), s1);
            if wide {
                s0 = coopMultiplyAdd(a4, coopLoad<coop_mat16x16<f16, B>>(&kv[64u], LD), s0);
                s1 = coopMultiplyAdd(a4, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 64u], LD), s1);
                s0 = coopMultiplyAdd(a5, coopLoad<coop_mat16x16<f16, B>>(&kv[80u], LD), s0);
                s1 = coopMultiplyAdd(a5, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 80u], LD), s1);
                s0 = coopMultiplyAdd(a6, coopLoad<coop_mat16x16<f16, B>>(&kv[96u], LD), s0);
                s1 = coopMultiplyAdd(a6, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 96u], LD), s1);
                s0 = coopMultiplyAdd(a7, coopLoad<coop_mat16x16<f16, B>>(&kv[112u], LD), s0);
                s1 = coopMultiplyAdd(a7, coopLoad<coop_mat16x16<f16, B>>(&kv[16u * LD + 112u], LD), s1);
            }
            coopStoreT(s0, &st[sg * 512u], 32u);
            coopStoreT(s1, &st[sg * 512u + 16u], 32u);
        }
        workgroupBarrier();

        var mc = ninf;
        for (var c = 0u; c < 16u; c++) {
            let j = j0 + half * 16u + c;
            if j <= last && j < keys {
                mc = max(mc, st[at + c] * p.scale);
            }
        }
        mc = max(mc, subgroupShuffleXor(mc, 1u));

        var alpha = 1.0;
        var moves = false;
        if mc > mr + SLACK {
            if mr != ninf {
                alpha = exp(mr - mc);
                moves = true;
            }
            mr = mc;
        }
        l *= alpha;
        for (var c = 0u; c < 16u; c++) {
            let j = j0 + half * 16u + c;
            var e = 0.0;
            if j <= last && j < keys {
                e = exp(st[at + c] * p.scale - mr);
            }
            l += e;
            pt[sg * 16u * LP + row * LP + half * 16u + c] = f16(e);
        }
        let any = subgroupAny(moves);
        if any && lane == 0u {
            moved[sg] = 1u;
        }
        workgroupBarrier();
        if (moved[0] | moved[1] | moved[2] | moved[3]) != 0u {

            workgroupBarrier();
            if t < 4u {
                moved[t] = 0u;
            }
            coopStoreT(o0, &st[sg * 512u], 32u);
            coopStoreT(o1, &st[sg * 512u + 16u], 32u);
            workgroupBarrier();
            scale_row(at, alpha);
            workgroupBarrier();
            o0 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u], 32u);
            o1 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u + 16u], 32u);
            workgroupBarrier();
            coopStoreT(o2, &st[sg * 512u], 32u);
            coopStoreT(o3, &st[sg * 512u + 16u], 32u);
            workgroupBarrier();
            scale_row(at, alpha);
            workgroupBarrier();
            o2 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u], 32u);
            o3 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u + 16u], 32u);
            if wide {
                workgroupBarrier();
                coopStoreT(o4, &st[sg * 512u], 32u);
                coopStoreT(o5, &st[sg * 512u + 16u], 32u);
                workgroupBarrier();
                scale_row(at, alpha);
                workgroupBarrier();
                o4 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u], 32u);
                o5 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u + 16u], 32u);
                workgroupBarrier();
                coopStoreT(o6, &st[sg * 512u], 32u);
                coopStoreT(o7, &st[sg * 512u + 16u], 32u);
                workgroupBarrier();
                scale_row(at, alpha);
                workgroupBarrier();
                o6 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u], 32u);
                o7 = coopLoadT<coop_mat16x16<f32, C>>(&st[sg * 512u + 16u], 32u);
            }
        }
        for (var ks = 0u; ks < KC; ks += 16u) {
            let a = coopLoadT<coop_mat16x16<f16, A>>(&pt[sg * 16u * LP + ks], LP);
            o0 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 0u], LD), o0);
            o1 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 16u], LD), o1);
            o2 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 32u], LD), o2);
            o3 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 48u], LD), o3);
            if wide {
                o4 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 64u], LD), o4);
                o5 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 80u], LD), o5);
                o6 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 96u], LD), o6);
                o7 = coopMultiplyAdd(a, coopLoadT<coop_mat16x16<f16, B>>(&kv[VT + ks * LD + 112u], LD), o7);
            }
        }
    }
    l += subgroupShuffleXor(l, 1u);
    let live = query < p.tokens;
    if live && half == 0u {
        lse[query * p.heads + head] = mr + log(l);
    }

    let ob = (query * p.heads + head) * dw;
    workgroupBarrier();
    coopStoreT(o0, &st[sg * 512u], 32u);
    coopStoreT(o1, &st[sg * 512u + 16u], 32u);
    workgroupBarrier();
    drain(sg, row, half, live, ob, 0u, l);
    workgroupBarrier();
    coopStoreT(o2, &st[sg * 512u], 32u);
    coopStoreT(o3, &st[sg * 512u + 16u], 32u);
    workgroupBarrier();
    drain(sg, row, half, live, ob, 1u, l);
    if wide {
        workgroupBarrier();
        coopStoreT(o4, &st[sg * 512u], 32u);
        coopStoreT(o5, &st[sg * 512u + 16u], 32u);
        workgroupBarrier();
        drain(sg, row, half, live, ob, 2u, l);
        workgroupBarrier();
        coopStoreT(o6, &st[sg * 512u], 32u);
        coopStoreT(o7, &st[sg * 512u + 16u], 32u);
        workgroupBarrier();
        drain(sg, row, half, live, ob, 3u, l);
    }
}

fn drain(sg: u32, row: u32, half: u32, live: bool, ob: u32, cb: u32, l: f32) {
    if !live {
        return;
    }
    let at = sg * 512u + row * 32u + half * 16u;
    let w0 = ob + cb * 16u + half * 8u;
    for (var c = 0u; c < 8u; c++) {
        out[w0 + c] = bf(st[at + 2u * c] / l) | (bf(st[at + 2u * c + 1u] / l) << 16u);
    }
}

// This lane's 16 floats
fn scale_row(at: u32, alpha: f32) {
    for (var c = 0u; c < 16u; c++) {
        st[at + c] *= alpha;
    }
}
