fn head_stats(t: u32, g: u32, cnt: u32) {
    let sg = t / 32u;
    let lane = t % 32u;
    let live = sg < g;
    let hb = min(sg, 7u) * KMAX;
    var m = bitcast<f32>(0xff800000u);
    if live {
        for (var j = lane; j < cnt; j += 32u) {
            m = max(m, ss[hb + j]);
        }
    }
    m = subgroupMax(m);
    var l = 0.0;
    for (var j0 = 0u; j0 < cnt; j0 += 32u) {
        let j = j0 + lane;
        var p = 0.0;
        if live && j < cnt {
            p = exp(ss[hb + j] - m);
            ss[hb + j] = p;
        }
        let n = min(32u, cnt - j0);
        for (var jj = 0u; jj < n; jj++) {
            l += subgroupShuffle(p, jj);
        }
    }
    if live && lane == 0u {
        stat[sg] = m;
        stat[8u + sg] = l;
    }
    workgroupBarrier();
}
