// Directional displacement and two-for-one real transforms after Wicked
// Engine 4323a33, WickedEngine/wiOcean.cpp and shaders/oceanSimulatorCS.hlsl
// (MIT, ../LICENSE-wicked.txt). Radix-2 inverse transform in workgroup
// memory. Four complex lanes carry all eight real fields, including exact
// spatial derivatives. The first axis writes transposed rows.
const SIDE = $SIDEu;
const MODES = $MODESu;
const STAGES = $STAGESu;
$SURFACE
struct Pair {
    real: vec4f,
    imag: vec4f,
}
@group(0) @binding(0) var<storage,read> modes: array<vec4f>;
@group(0) @binding(1) var<storage,read_write> rows: array<Pair>;
@group(0) @binding(2) var<storage,read_write> surface: OceanSurface;
var<workgroup> line: array<Pair,SIDE>;

fn spectrum(index: vec2u, band: u32) -> Pair {
    let signed = vec2i((index + SIDE/2u) % SIDE) - i32(SIDE/2u);
    if any(abs(signed) >= vec2i(i32(MODES/2u))) {
        return Pair();
    }
    let start = band * MODES * MODES;
    let a = vec2u(signed + i32(MODES)) % MODES;
    let b = (MODES - a) % MODES;
    let plus = modes[start + a.y*MODES + a.x];
    let minus = modes[start + b.y*MODES + b.x];
    let k = plus.zw - minus.zw;
    if all(k == vec2f()) {
        return Pair();
    }
    let h = 0.5 * (plus.xy + minus.xy * vec2f(1., -1.));
    let d = normalize(k);
    // h+iDx, Dz+iHx, Hz+iDxx, Dxz+iDzz. At -k the height
    // coefficient is conjugated, odd multipliers change sign.
    let re = vec4f(1.-d.x, -k.x, 0., -k.x*d.y);
    let im = vec4f(0., d.y, k.y-k.x*d.x, -k.y*d.y);
    return Pair(h.x*re - h.y*im, h.y*re + h.x*im);
}

fn transform(lane: u32, a: Pair, b: Pair) {
    line[reverseBits(lane) >> (32u-STAGES)] = a;
    line[reverseBits(lane+SIDE/2u) >> (32u-STAGES)] = b;
    // Exactly log2(SIDE) butterflies per lane. No data-dependent walk.
    for (var stage=0u; stage<STAGES; stage++) {
        workgroupBarrier();
        let half_span = 1u << stage;
        let offset = lane % half_span;
        let left = 2u*lane-offset;
        let right = left+half_span;
        let angle = 3.14159265359 * f32(offset)/f32(half_span);
        let even = line[left];
        let odd = line[right];
        let re = cos(angle)*odd.real - sin(angle)*odd.imag;
        let im = sin(angle)*odd.real + cos(angle)*odd.imag;
        line[left] = Pair(even.real+re, even.imag+im);
        line[right] = Pair(even.real-re, even.imag-im);
    }
    workgroupBarrier();
}

@compute @workgroup_size($LANES)
fn horizontal(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane:u32) {
    let other = lane + SIDE/2u;
    transform(lane, spectrum(vec2u(lane,group.x),group.y), spectrum(vec2u(other,group.x),group.y));
    let base = group.y*SIDE*SIDE+group.x;
    rows[base+lane*SIDE] = line[lane];
    rows[base+other*SIDE] = line[other];
}

fn publish(index:u32, v:Pair) {
    surface.cells[index] = OceanCell(vec4f(v.imag.x, v.real.x, v.real.y, v.imag.y),
                                     vec4f(v.real.z, v.imag.z, v.real.w, v.imag.w));
}

@compute @workgroup_size($LANES)
fn vertical(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane:u32) {
    let base = group.y*SIDE*SIDE;
    let row = base+group.x*SIDE+lane;
    let other = lane+SIDE/2u;
    transform(lane, rows[row], rows[row+SIDE/2u]);
    publish(base+lane*SIDE+group.x,line[lane]);
    publish(base+other*SIDE+group.x,line[other]);
}
