fn head_stats(t: u32, g: u32, cnt: u32) {
    if t < g {
        var m = bitcast<f32>(0xff800000u);
        for (var j = 0u; j < cnt; j++) {
            m = max(m, ss[t * KMAX + j]);
        }
        stat[t] = m;
    }
    workgroupBarrier();
    for (var i = t; i < g * cnt; i += 256u) {
        let j = i / g;
        let hh = i % g;
        ss[hh * KMAX + j] = exp(ss[hh * KMAX + j] - stat[hh]);
    }
    workgroupBarrier();
    if t < g {
        var l = 0.0;
        for (var j = 0u; j < cnt; j++) {
            l += ss[t * KMAX + j];
        }
        stat[8u + t] = l;
    }
    workgroupBarrier();
}
