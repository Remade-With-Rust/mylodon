
struct P {
    n: u32,
    k: u32,

    g: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
}

@group(0) @binding(0) var<storage, read> x4: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b4: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> plane: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> coef: array<f32>;
@group(0) @binding(4) var<storage, read_write> hi: array<f32>;
@group(0) @binding(5) var<storage, read_write> tkey: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> part: array<u32>;
@group(0) @binding(7) var<storage, read_write> out: array<i32>;
@group(0) @binding(8) var<uniform> pr: P;


fn bf(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return (u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u;
}

fn lo(word: u32) -> f32 {
    return bitcast<f32>(word << 16u);
}

fn hi_f(word: u32) -> f32 {
    return bitcast<f32>(word & 0xffff0000u);
}

fn widen(w0: u32, w1: u32) -> vec4<f32> {
    return vec4<f32>(lo(w0), hi_f(w0), lo(w1), hi_f(w1));
}

fn xsum(v: vec4<f32>) -> f32 {
    return (v.x + v.y) + (v.z + v.w);
}

struct XRun {
    v0: vec4<f32>,
    v1: vec4<f32>,
    v2: vec4<f32>,
    v3: vec4<f32>,
    s: vec4<f32>,
}

fn xrun(xi: u32) -> XRun {
    let xa = x4[xi];
    let xb = x4[xi + 1u];
    let v0 = widen(xa.x, xa.y);
    let v1 = widen(xa.z, xa.w);
    let v2 = widen(xb.x, xb.y);
    let v3 = widen(xb.z, xb.w);
    return XRun(v0, v1, v2, v3, vec4<f32>(xsum(v0), xsum(v1), xsum(v2), xsum(v3)));
}

fn word_dot(ql: u32, qh: u32, v: vec4<f32>, s: f32) -> vec2<f32> {
    let q = (ql & 0x0f0f0f0fu) | ((qh & 0x03030303u) << 4u);
    let d = f32(q & 63u) * v.x + f32((q >> 8u) & 63u) * v.y + f32((q >> 16u) & 63u) * v.z + f32(q >> 24u) * v.w;
    return vec2<f32>(d, s);
}

fn run_dot(ql: vec4<u32>, qh: vec4<u32>, nib: u32, sh: u32, r: XRun) -> vec2<f32> {
    return word_dot(ql.x >> nib, qh.x >> sh, r.v0, r.s.x) + word_dot(ql.y >> nib, qh.y >> sh, r.v1, r.s.y)
        + word_dot(ql.z >> nib, qh.z >> sh, r.v2, r.s.z) + word_dot(ql.w >> nib, qh.w >> sh, r.v3, r.s.w);
}

fn scale(sv: vec4<u32>, i: u32) -> f32 {
    let b = (sv[i / 4u] >> ((i % 4u) * 8u)) & 0xffu;
    return f32(i32(b) - select(0, 256, b >= 128u));
}

struct Lane {
    qh_at: u32,
    ql_at: u32,
    sc0: u32,
    sc1: u32,
    sh0: u32,
    sh1: u32,
    col: u32,
}

fn lane_of(w: u32) -> Lane {
    let h = w / 4u;
    let s_lo = (w % 4u) / 2u;
    let half16 = w % 2u;
    let sc0 = 8u * h + half16 + 2u * s_lo;
    return Lane(2u + 2u * h + half16, 6u + w, sc0, sc0 + 4u, 2u * s_lo, 2u * s_lo + 4u, h * 128u + s_lo * 32u + half16 * 16u);
}

fn lane6(blk: u32, ln: Lane, r0: XRun, r1: XRun) -> f32 {
    let base = blk * 14u;
    let d = unpack2x16float(b4[base].x).x;
    let sv = b4[base + 1u];
    let qh = b4[base + ln.qh_at];
    let ql = b4[base + ln.ql_at];
    let a = run_dot(ql, qh, 0u, ln.sh0, r0);
    let b = run_dot(ql, qh, 4u, ln.sh1, r1);
    return d * (scale(sv, ln.sc0) * (a.x - 32.0 * a.y) + scale(sv, ln.sc1) * (b.x - 32.0 * b.y));
}


fn codes(ql: vec4<u32>, qh: vec4<u32>, nib: u32, sh: u32) -> vec4<u32> {
    return ((ql >> vec4<u32>(nib)) & vec4<u32>(0x0f0f0f0fu)) | (((qh >> vec4<u32>(sh)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u));
}

fn sq3(c: u32, m: f32) -> vec3<f32> {
    var s = vec3<f32>(0.0);
    for (var j = 0u; j < 4u; j++) {
        let q = (c >> (8u * j)) & 63u;
        let e = m * (f32(q & 3u) - 1.5);
        let w = m * (f32(q) - 32.0);
        let wa = m * (4.0 * f32(q >> 2u) - 30.5);
        s += vec3<f32>(e * e, w * w, wa * wa);
    }
    return s;
}

@compute @workgroup_size(128)
fn prepare(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let sg = t / 32u;
    let l = t % 32u;
    let bsub = l / 8u;
    let w = l % 8u;
    let ln = lane_of(w);
    let blocks = pr.k / 256u;
    let row0 = wg.x * 8u + sg * 2u;
    var s0 = vec3<f32>(0.0);
    var s1 = vec3<f32>(0.0);
    if row0 < pr.n {
        for (var rr = 0u; rr < 2u; rr++) {
            var s = vec3<f32>(0.0);
            for (var i = bsub; i < blocks; i += 4u) {
                let blk = (row0 + rr) * blocks + i;
                let base = blk * 14u;
                let d = unpack2x16float(b4[base].x).x;
                let sv = b4[base + 1u];
                let c0 = codes(b4[base + ln.ql_at], b4[base + ln.qh_at], 0u, ln.sh0);
                let c1 = codes(b4[base + ln.ql_at], b4[base + ln.qh_at], 4u, ln.sh1);

                plane[blk * 8u + w] = ((c0 >> vec4<u32>(2u)) & vec4<u32>(0x0f0f0f0fu))
                    | (((c1 >> vec4<u32>(2u)) & vec4<u32>(0x0f0f0f0fu)) << vec4<u32>(4u));
                let m0 = d * scale(sv, ln.sc0);
                let m1 = d * scale(sv, ln.sc1);
                for (var j = 0u; j < 4u; j++) {
                    s += sq3(c0[j], m0) + sq3(c1[j], m1);
                }
            }
            if rr == 0u {
                s0 = s;
            } else {
                s1 = s;
            }
        }
    }
    let t0 = vec3<f32>(subgroupAdd(s0.x), subgroupAdd(s0.y), subgroupAdd(s0.z));
    let t1 = vec3<f32>(subgroupAdd(s1.x), subgroupAdd(s1.y), subgroupAdd(s1.z));
    if l == 0u && row0 < pr.n {
        let up = 1.0 + exp2(-10.0);
        coef[row0] = (sqrt(t0.x) + exp2(-14.0) * (sqrt(t0.y) + sqrt(t0.z))) * up;
        coef[row0 + 1u] = (sqrt(t1.x) + exp2(-14.0) * (sqrt(t1.y) + sqrt(t1.z))) * up;
    }
}

fn hdot(hw: vec4<u32>, nib: u32, r: XRun) -> f32 {
    var acc = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let c = (hw[j] >> nib) & 0x0f0f0f0fu;
        var v: vec4<f32>;
        switch j {
            case 0u: { v = r.v0; }
            case 1u: { v = r.v1; }
            case 2u: { v = r.v2; }
            default: { v = r.v3; }
        }
        acc += f32(c & 15u) * v.x + f32((c >> 8u) & 15u) * v.y + f32((c >> 16u) & 15u) * v.z + f32(c >> 24u) * v.w;
    }
    return acc;
}

fn rsum(r: XRun) -> f32 {
    return (r.s.x + r.s.y) + (r.s.z + r.s.w);
}

fn rsq(r: XRun) -> f32 {
    return dot(r.v0, r.v0) + dot(r.v1, r.v1) + dot(r.v2, r.v2) + dot(r.v3, r.v3);
}

fn key(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}

fn unkey(k: u32) -> f32 {
    return bitcast<f32>(select(~k, k & 0x7fffffffu, (k & 0x80000000u) != 0u));
}

var<workgroup> wmax: array<u32, 8>;

@compute @workgroup_size(256)
fn screen(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let sg = t / 32u;
    let l = t % 32u;
    let bsub = l / 8u;
    let w = l % 8u;
    let ln = lane_of(w);
    let blocks = pr.k / 256u;
    let row0 = wg.x * 16u + sg * 2u;
    var a0 = 0.0;
    var a1 = 0.0;
    var xx = 0.0;
    if row0 < pr.n {
        let b0 = row0 * blocks;
        for (var i = bsub; i < blocks; i += 4u) {
            let c0 = i * 256u + ln.col;
            let r0 = xrun(c0 / 8u);
            let r1 = xrun((c0 + 64u) / 8u);
            let s0 = rsum(r0);
            let s1 = rsum(r1);
            xx += rsq(r0) + rsq(r1);
            for (var rr = 0u; rr < 2u; rr++) {
                let blk = b0 + rr * blocks + i;
                let base = blk * 14u;
                let d = unpack2x16float(b4[base].x).x;
                let sv = b4[base + 1u];
                let hw = plane[blk * 8u + w];
                let v = d * (scale(sv, ln.sc0) * (4.0 * hdot(hw, 0u, r0) - 30.5 * s0)
                    + scale(sv, ln.sc1) * (4.0 * hdot(hw, 4u, r1) - 30.5 * s1));
                if rr == 0u {
                    a0 += v;
                } else {
                    a1 += v;
                }
            }
        }
    }
    let a = vec2<f32>(subgroupAdd(a0), subgroupAdd(a1));
    let xn = sqrt(subgroupAdd(xx)) * (1.0 + exp2(-10.0));
    var best = 0u;
    if row0 < pr.n {
        let b0 = coef[row0] * xn;
        let b1 = coef[row0 + 1u] * xn;
        if l == 0u {
            hi[row0] = a.x + b0;
            hi[row0 + 1u] = a.y + b1;
        }

        let lo0 = a.x - b0;
        let lo1 = a.y - b1;
        best = max(select(0u, key(lo0), lo0 == lo0), select(0u, key(lo1), lo1 == lo1));
    }
    if l == 0u {
        wmax[sg] = best;
    }
    workgroupBarrier();
    if t == 0u {
        var m = 0u;
        for (var s = 0u; s < 8u; s++) {
            m = max(m, wmax[s]);
        }

        if m > atomicLoad(&tkey) {
            atomicMax(&tkey, m);
        }
    }
}

fn beats(v: f32, i: u32, bv: f32, bi: u32) -> bool {
    return v > bv || (v == bv && i < bi);
}

var<workgroup> kv: array<f32, 4>;
var<workgroup> ki: array<u32, 4>;

@compute @workgroup_size(128)
fn keep_exact(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let sg = t / 32u;
    let l = t % 32u;
    let bsub = l / 8u;
    let ln = lane_of(l % 8u);
    let blocks = pr.k / 256u;
    let tk = atomicLoad(&tkey);
    let tv = unkey(tk);

    let thr = select(tv - exp2(-6.0) * abs(tv) - exp2(-126.0), bitcast<f32>(0x7f800000u), tk == 0u);
    var bv = bitcast<f32>(0xff800000u);
    var bi = 0xffffffffu;
    let stride = pr.g * 4u * 32u;
    for (var c = (wg.x * 4u + sg) * 32u; c < pr.n; c += stride) {
        let r = c + l;
        var keep = false;
        if r < pr.n {
            keep = hi[r] >= thr;
        }
        var bits = subgroupBallot(keep).x;
        while bits != 0u {
            let row = c + firstTrailingBit(bits);
            bits &= bits - 1u;
            var acc = 0.0;
            let b0 = row * blocks;
            for (var i = bsub; i < blocks; i += 4u) {
                let c0 = i * 256u + ln.col;
                let r0 = xrun(c0 / 8u);
                let r1 = xrun((c0 + 64u) / 8u);
                acc += lane6(b0 + i, ln, r0, r1);
            }

            let v = bitcast<f32>(bf(subgroupAdd(acc)) << 16u);
            if beats(v, row, bv, bi) {
                bv = v;
                bi = row;
            }
        }
    }
    if l == 0u {
        kv[sg] = bv;
        ki[sg] = bi;
    }
    workgroupBarrier();
    if t == 0u {
        for (var s = 1u; s < 4u; s++) {
            if beats(kv[s], ki[s], bv, bi) {
                bv = kv[s];
                bi = ki[s];
            }
        }
        part[2u * wg.x] = bitcast<u32>(bv);
        part[2u * wg.x + 1u] = bi;
    }
}

var<workgroup> best_v: array<f32, 256>;
var<workgroup> best_i: array<u32, 256>;

@compute @workgroup_size(256)
fn pick(@builtin(local_invocation_index) t: u32) {
    var bv = bitcast<f32>(0xff800000u);
    var bi = 0xffffffffu;
    for (var s = t; s < pr.g; s += 256u) {
        let v = bitcast<f32>(part[2u * s]);
        let i = part[2u * s + 1u];
        if beats(v, i, bv, bi) {
            bv = v;
            bi = i;
        }
    }
    best_v[t] = bv;
    best_i[t] = bi;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if t < s && beats(best_v[t + s], best_i[t + s], best_v[t], best_i[t]) {
            best_v[t] = best_v[t + s];
            best_i[t] = best_i[t + s];
        }
        workgroupBarrier();
    }
    if t == 0u {
        out[0] = select(i32(best_i[0]), 0, best_i[0] == 0xffffffffu);

        atomicStore(&tkey, 0u);
    }
}
