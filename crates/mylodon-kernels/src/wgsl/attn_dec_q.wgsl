
@group(0) @binding(0) var<storage, read> q: array<u32>;
@group(0) @binding(1) var<storage, read> k: array<u32>;
@group(0) @binding(6) var<uniform> pr: P;

fn prep(t: u32, tq: u32, kvh: u32, h0: u32, g: u32, last: bool) {
    let d = pr.d;
    let dw = d / 2u;
    for (var i = t; i < g * dw; i += 256u) {
        let hh = i / dw;
        let w = i % dw;
        let word = q[(tq * pr.heads + h0 + hh) * dw + w];
        qs[hh * d + 2u * w] = lo(word);
        qs[hh * d + 2u * w + 1u] = hi(word);
    }
}
