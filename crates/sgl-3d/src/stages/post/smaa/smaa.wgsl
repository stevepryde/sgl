// SMAA 1x, color edge detection, at the preset the pipeline constants set.
// Port of Three.js SMAANode.js (SMAA 1x Medium), with SMAA.hlsl's own search
// table addressing (SMAASearchLength), edge mask (usage note 9) and two-sided
// SMAANeighborhoodBlendingPS in place of Three's. The presets are SMAA.hlsl's
// (iryoku/smaa 27fad0b, SMAA_PRESET_*): each one's threshold and search
// steps, and for High and Ultra its diagonal and corner detection
// (SMAADecodeDiagBilinearAccess, SMAASearchDiag1 and 2, SMAAAreaDiag,
// SMAACalculateDiagWeights, SMAADetectHorizontalCornerPattern and
// SMAADetectVerticalCornerPattern), translated with Bevy 9d12036's WGSL port
// of them (crates/bevy_anti_alias/src/smaa/smaa.wesl, MIT OR Apache-2.0,
// src/LICENSE-bevy.txt) as a guide. Changes: SMAA 1x's zero subsample
// offsets are left out, and the corners take Three's search ends and
// distances, rounded as SMAA.hlsl rounds its own; the input is tone-mapped,
// display-linear colour, whose sRGB encoding edges are detected on
// (`encoded`) and which blending mixes linearly, as SMAA.hlsl asks of its
// colour input; and where SMAA's is the frame's last pass, blending
// writes the output, with its transfer and dither (`blend_direct`,
// dither.wgsl; D-175). Local contrast keeps SMAAColorEdgeDetectionPS's centre-to-
// left-left/top-top pairs (iryoku/smaa 27fad0b, SMAA.hlsl), as Three does.
// SMAALumaEdgeDetectionPS instead compares each neighbour with its next one;
// that luma-specific arithmetic does not belong in this colour detector.
// Copyright and permission notices: LICENSE-three.txt and LICENSE-smaa.txt.

// SMAA_THRESHOLD and SMAA_MAX_SEARCH_STEPS; diagonal and corner detection
// run where SMAA_DISABLE_DIAG_DETECTION and SMAA_DISABLE_CORNER_DETECTION
// are not defined, with SMAA_MAX_SEARCH_STEPS_DIAG and SMAA_CORNER_ROUNDING.
override SMAA_THRESHOLD: f32;
override SMAA_MAX_SEARCH_STEPS: i32;
override SMAA_DIAG_DETECTION: bool;
override SMAA_MAX_SEARCH_STEPS_DIAG: i32;
override SMAA_CORNER_DETECTION: bool;
override SMAA_CORNER_ROUNDING: f32;
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;
@group(0) @binding(2) var edges: texture_2d<f32>;
@group(0) @binding(3) var area: texture_2d<f32>;
@group(0) @binding(4) var search: texture_2d<f32>;
@group(0) @binding(5) var point_sampler: sampler;
@group(0) @binding(6) var weights: texture_2d<f32>;
@group(0) @binding(7) var<uniform> inverse_size: vec2<f32>;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) o0: vec4<f32>,
    @location(2) o1: vec4<f32>,
    @location(3) o2: vec4<f32>,
    @location(4) pixel: vec2<f32>,
}
fn fullscreen(index: u32) -> Varyings {
    // Same triangle and UVs as Three's QuadGeometry. Offsets must be computed
    // before interpolation: recomputing them per fragment changes searches at
    // discontinuous edges, even when the expressions are algebraically equal.
    let uv = array(vec2<f32>(0.0,-1.0),vec2<f32>(0.0,1.0),vec2<f32>(2.0,1.0))[index];
    var out: Varyings;
    out.position = vec4<f32>(uv * vec2<f32>(2.0,-2.0) + vec2<f32>(-1.0,1.0),0.0,1.0);
    out.uv = uv;
    out.pixel = uv / inverse_size;
    return out;
}
@vertex fn detect_vertex(@builtin(vertex_index) index: u32) -> Varyings {
    var out = fullscreen(index);
    out.o0 = out.uv.xyxy + inverse_size.xyxy * vec4<f32>(-1.0,0.0,0.0,-1.0);
    out.o1 = out.uv.xyxy + inverse_size.xyxy * vec4<f32>(1.0,0.0,0.0,1.0);
    out.o2 = out.uv.xyxy + inverse_size.xyxy * vec4<f32>(-2.0,0.0,0.0,-2.0);
    return out;
}
@vertex fn calculate_vertex(@builtin(vertex_index) index: u32) -> Varyings {
    var out = fullscreen(index);
    out.o0 = out.uv.xyxy + inverse_size.xyxy * vec4<f32>(-0.25,-0.125,1.25,-0.125);
    out.o1 = out.uv.xyxy + inverse_size.xyxy * vec4<f32>(-0.125,-0.25,-0.125,1.25);
    out.o2 = vec4<f32>(out.o0.xz,out.o1.yw) + (vec4<f32>(-2.0,2.0,-2.0,2.0)*inverse_size.xxyy)*f32(SMAA_MAX_SEARCH_STEPS);
    return out;
}
@vertex fn blend_vertex(@builtin(vertex_index) index: u32) -> Varyings {
    var out = fullscreen(index);
    out.o1 = out.uv.xyxy + inverse_size.xyxy * vec4<f32>(1.0,0.0,0.0,1.0);
    return out;
}
fn color(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(source, linear_sampler, uv, 0.0);
}
// The source is tone-mapped, display-linear colour, which blending mixes;
// edges are detected on its sRGB encoding, the gamma-space colour SMAA.hlsl's
// thresholds are for (SMAAColorEdgeDetectionPS), as Godot's SMAA detects on
// its tone mapper's sRGB output.
fn encoded(uv: vec2<f32>) -> vec3<f32> {
    return linear_to_srgb(max(color(uv).rgb, vec3<f32>(0.0)));
}
fn edge(uv: vec2<f32>) -> vec2<f32> {
    return textureSampleLevel(edges, linear_sampler, uv, 0.0).rg;
}
fn difference(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = abs(a-b);
    return max(d.r, max(d.g,d.b));
}
@fragment fn detect(v: Varyings) -> @location(0) vec2<f32> {
    let uv = v.uv;
    let c = encoded(uv);
    let d = vec2<f32>(difference(c, encoded(v.o0.xy)),
                      difference(c, encoded(v.o0.zw)));
    var e = step(vec2<f32>(SMAA_THRESHOLD), d);
    // A pixel without an edge keeps the cleared target and is left out of
    // the pass's stencil mark, so `calculate` does not run on it (SMAA.hlsl
    // usage note 9; its SMAAColorEdgeDetectionPS discards here).
    if dot(e,vec2<f32>(1.0)) == 0.0 { discard; }
    let right = difference(c,encoded(v.o1.xy));
    let bottom = difference(c,encoded(v.o1.zw));
    let left2 = difference(c,encoded(v.o2.xy));
    let top2 = difference(c,encoded(v.o2.zw));
    let largest = max(max(d.x,d.y),max(max(right,bottom),max(left2,top2)));
    e *= step(vec2<f32>(0.5*largest),d);
    return e;
}
// SMAASearchLength for the uncropped 66x33 table: how far a search's last
// step went (0, 1 or 2 pixels), from the edges `e` it fetched. The fetch
// takes 33 values each way, texel 32 * e; the left searches' table is the
// left half (`bias` 0) and the right searches' the right (`bias` 0.5). The
// texel's centre is addressed, as SMAA.hlsl's scale and bias do: Three's
// `bias + e.x * 0.5` puts a left search's `e.x` of 1, crossing edges at all
// four fetched texels, on the boundary with the right half, whose first
// texel a point sampler then returns.
const SEARCH_SIZE = vec2<f32>(66.0, 33.0);
fn search_length(e: vec2<f32>, bias: f32) -> f32 {
    let texel = vec2<f32>(bias * SEARCH_SIZE.x, 0.0) + 32.0 * e + 0.5;
    return 255.0 * textureSampleLevel(search,point_sampler,texel / SEARCH_SIZE,0.0).r;
}
// Keep upstream arithmetic sequencing; collecting these corrections changes
// subtexel lookup rounding and can flip the final neighborhood direction.
// Explicit fma preserves Three WebGPU's final correction and prevents the
// Metal compiler from reassociating px * 255 * the atlas sample differently.
fn search_left(start: vec2<f32>, end: f32, px: vec2<f32>) -> f32 {
    var coord = start;
    var e = vec2<f32>(0.0,1.0);
    for(var i=0; i<SMAA_MAX_SEARCH_STEPS; i++) {
        e = edge(coord);
        coord = coord - vec2<f32>(2.0,0.0) * px;
        if coord.x<=end || e.g<=0.8281 || e.r!=0.0 { break; }
    }
    coord.x += 0.25 * px.x;
    coord.x += px.x;
    coord.x += 2.0 * px.x;
    coord.x = fma(-px.x,search_length(e,0.0),coord.x);
    return coord.x;
}
fn search_right(start: vec2<f32>, end: f32, px: vec2<f32>) -> f32 {
    var coord = start;
    var e = vec2<f32>(0.0,1.0);
    for(var i=0; i<SMAA_MAX_SEARCH_STEPS; i++) {
        e = edge(coord);
        coord = coord + vec2<f32>(2.0,0.0) * px;
        if coord.x>=end || e.g<=0.8281 || e.r!=0.0 { break; }
    }
    coord.x -= 0.25 * px.x;
    coord.x -= px.x;
    coord.x -= 2.0 * px.x;
    coord.x = fma(px.x,search_length(e,0.5),coord.x);
    return coord.x;
}
fn search_up(start: vec2<f32>, end: f32, px: vec2<f32>) -> f32 {
    var coord = start;
    var e = vec2<f32>(1.0,0.0);
    for(var i=0; i<SMAA_MAX_SEARCH_STEPS; i++) {
        e = edge(coord);
        coord = coord + vec2<f32>(0.0,-2.0) * px;
        if coord.y<=end || e.r<=0.8281 || e.g!=0.0 { break; }
    }
    coord.y += 0.25 * px.y;
    coord.y += px.y;
    coord.y += 2.0 * px.y;
    coord.y = fma(-px.y,search_length(e.gr,0.0),coord.y);
    return coord.y;
}
fn search_down(start: vec2<f32>, end: f32, px: vec2<f32>) -> f32 {
    var coord = start;
    var e = vec2<f32>(1.0,0.0);
    for(var i=0; i<SMAA_MAX_SEARCH_STEPS; i++) {
        e = edge(coord);
        coord = coord - vec2<f32>(0.0,-2.0) * px;
        if coord.y>=end || e.r<=0.8281 || e.g!=0.0 { break; }
    }
    coord.y -= 0.25 * px.y;
    coord.y -= px.y;
    coord.y -= 2.0 * px.y;
    coord.y = fma(px.y,search_length(e.gr,0.5),coord.y);
    return coord.y;
}
fn area_weight(distance: vec2<f32>, e1: f32, e2: f32) -> vec2<f32> {
    // SMAA 1x uses subpixel index zero. The full upstream atlas is retained.
    let pixel = vec2<f32>(1.0/160.0,1.0/560.0);
    let coord = pixel*(16.0*round(4.0*vec2<f32>(e1,e2))+distance)+0.5*pixel;
    return textureSampleLevel(area,linear_sampler,coord,0.0).rg;
}
// SMAADecodeDiagBilinearAccess: the two edges a bilinear fetch at a 0.25
// offset blends, red to 0.25 or 1 and green to 0.75 or 1, as 0 or 1.
fn decode_diag_bilinear_access_2(blended: vec2<f32>) -> vec2<f32> {
    var e = blended;
    e.r = e.r * abs(5.0 * e.r - 5.0 * 0.75);
    return round(e);
}
fn decode_diag_bilinear_access_4(blended: vec4<f32>) -> vec4<f32> {
    var e = blended;
    let rb = e.rb * abs(5.0 * e.rb - 5.0 * 0.75);
    e.r = rb.x;
    e.b = rb.y;
    return round(e);
}
// SMAASearchDiag1: steps along `dir` while both edges continue the line;
// returns the steps taken and whether the last fetch held both, and the
// last fetch's edges in `e`.
fn search_diag_1(uv: vec2<f32>, dir: vec2<f32>, e: ptr<function, vec2<f32>>) -> vec2<f32> {
    var coord = vec4<f32>(uv, -1.0, 1.0);
    let t = vec3<f32>(inverse_size, 1.0);
    while coord.z < f32(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9 {
        coord = vec4<f32>(t * vec3<f32>(dir, 1.0) + coord.xyz, coord.w);
        *e = edge(coord.xy);
        coord.w = dot(*e, vec2<f32>(0.5));
    }
    return coord.zw;
}
// SMAASearchDiag2: as search_diag_1 for the other diagonal, fetching the
// pixel's top edge and its right neighbour's left edge in one bilinear
// access.
fn search_diag_2(uv: vec2<f32>, dir: vec2<f32>, e: ptr<function, vec2<f32>>) -> vec2<f32> {
    var coord = vec4<f32>(uv, -1.0, 1.0);
    coord.x += 0.25 * inverse_size.x;
    let t = vec3<f32>(inverse_size, 1.0);
    while coord.z < f32(SMAA_MAX_SEARCH_STEPS_DIAG - 1) && coord.w > 0.9 {
        coord = vec4<f32>(t * vec3<f32>(dir, 1.0) + coord.xyz, coord.w);
        *e = decode_diag_bilinear_access_2(edge(coord.xy));
        coord.w = dot(*e, vec2<f32>(0.5));
    }
    return coord.zw;
}
// SMAAAreaDiag: the areas for a diagonal of `distance` with crossing edges
// `e`, from the atlas's diagonal half (SMAA_AREATEX_MAX_DISTANCE_DIAG 20).
fn area_diag(distance: vec2<f32>, e: vec2<f32>) -> vec2<f32> {
    let pixel = vec2<f32>(1.0/160.0,1.0/560.0);
    var coord = pixel*(20.0*e+distance)+0.5*pixel;
    coord.x += 0.5;
    return textureSampleLevel(area,linear_sampler,coord,0.0).rg;
}
// SMAACalculateDiagWeights: the weights of the diagonal lines through a
// pixel with edge `e` at its north.
fn calculate_diag_weights(uv: vec2<f32>, e: vec2<f32>) -> vec2<f32> {
    let px = inverse_size;
    var weights = vec2<f32>(0.0);
    var d = vec4<f32>(0.0);
    var end = vec2<f32>(0.0);
    if e.r > 0.0 {
        let xz = search_diag_1(uv, vec2<f32>(-1.0, 1.0), &end);
        d.x = xz.x + f32(end.y > 0.9);
        d.z = xz.y;
    }
    let yw = search_diag_1(uv, vec2<f32>(1.0, -1.0), &end);
    d.y = yw.x;
    d.w = yw.y;
    if d.x + d.y > 2.0 {
        // The crossing edges, two at a time.
        let coords = vec4<f32>(-d.x + 0.25, d.x, d.y, -d.y - 0.25) * px.xyxy + uv.xyxy;
        let c = decode_diag_bilinear_access_4(vec4<f32>(
            textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(-1, 0)).rg,
            textureSampleLevel(edges, linear_sampler, coords.zw, 0.0, vec2<i32>(1, 0)).rg)).yxwz;
        // Each side's crossing edges as one value, none where the line's
        // end was not found.
        let cc = select(2.0 * c.xz + c.yw, vec2<f32>(0.0), d.zw >= vec2<f32>(0.9));
        weights += area_diag(d.xy, cc);
    }
    let xz = search_diag_2(uv, vec2<f32>(-1.0, -1.0), &end);
    d.x = xz.x;
    d.z = xz.y;
    if textureSampleLevel(edges, linear_sampler, uv, 0.0, vec2<i32>(1, 0)).r > 0.0 {
        let yw = search_diag_2(uv, vec2<f32>(1.0, 1.0), &end);
        d.y = yw.x + f32(end.y > 0.9);
        d.w = yw.y;
    } else {
        d.y = 0.0;
        d.w = 0.0;
    }
    if d.x + d.y > 2.0 {
        let coords = vec4<f32>(-d.x, -d.x, d.y, d.y) * px.xyxy + uv.xyxy;
        let c = vec4<f32>(
            textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(-1, 0)).g,
            textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(0, -1)).r,
            textureSampleLevel(edges, linear_sampler, coords.zw, 0.0, vec2<i32>(1, 0)).gr);
        let cc = select(2.0 * c.xz + c.yw, vec2<f32>(0.0), d.zw >= vec2<f32>(0.9));
        weights += area_diag(d.xy, cc).gr;
    }
    return weights;
}
// SMAADetectHorizontalCornerPattern: less blending at a horizontal line's
// sharp corners, at its ends `coords` (left in xy, right in zw), `d` pixels
// away.
fn detect_horizontal_corner_pattern(weights: vec2<f32>, coords: vec4<f32>, d: vec2<f32>) -> vec2<f32> {
    let left_right = step(d.xy, d.yx);
    // Less for pixels in the centre of a line.
    let rounding = (1.0 - SMAA_CORNER_ROUNDING / 100.0) * left_right / (left_right.x + left_right.y);
    var factor = vec2<f32>(1.0);
    factor.x -= rounding.x * textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(0, 1)).r;
    factor.x -= rounding.y * textureSampleLevel(edges, linear_sampler, coords.zw, 0.0, vec2<i32>(1, 1)).r;
    factor.y -= rounding.x * textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(0, -2)).r;
    factor.y -= rounding.y * textureSampleLevel(edges, linear_sampler, coords.zw, 0.0, vec2<i32>(1, -2)).r;
    return weights * saturate(factor);
}
// SMAADetectVerticalCornerPattern: as detect_horizontal_corner_pattern for
// a vertical line, top in xy and bottom in zw.
fn detect_vertical_corner_pattern(weights: vec2<f32>, coords: vec4<f32>, d: vec2<f32>) -> vec2<f32> {
    let left_right = step(d.xy, d.yx);
    let rounding = (1.0 - SMAA_CORNER_ROUNDING / 100.0) * left_right / (left_right.x + left_right.y);
    var factor = vec2<f32>(1.0);
    factor.x -= rounding.x * textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(1, 0)).g;
    factor.x -= rounding.y * textureSampleLevel(edges, linear_sampler, coords.zw, 0.0, vec2<i32>(1, 1)).g;
    factor.y -= rounding.x * textureSampleLevel(edges, linear_sampler, coords.xy, 0.0, vec2<i32>(-2, 0)).g;
    factor.y -= rounding.y * textureSampleLevel(edges, linear_sampler, coords.zw, 0.0, vec2<i32>(-2, 1)).g;
    return weights * saturate(factor);
}
@fragment fn calculate(v: Varyings) -> @location(0) vec4<f32> {
    let px = inverse_size;
    let uv = v.uv;
    let e = edge(uv);
    let o0 = v.o0;
    let o1 = v.o1;
    let ends = v.o2;
    var w = vec4<f32>(0.0);
    if e.g>0.0 {
        if SMAA_DIAG_DETECTION {
            // Diagonals have north and west edges, so the north finds them;
            // a diagonal takes priority over horizontal and vertical lines.
            let diagonal = calculate_diag_weights(uv, e);
            if diagonal.r + diagonal.g != 0.0 {
                return vec4<f32>(diagonal, 0.0, 0.0);
            }
        }
        let left = search_left(o0.xy,ends.x,px);
        let right = search_right(o0.zw,ends.y,px);
        let e1 = edge(vec2<f32>(left,o1.y)).r;
        let e2 = edge(vec2<f32>(right+px.x,o1.y)).r;
        let d = abs(vec2<f32>(left,right)/px.x-v.pixel.x);
        let a = area_weight(sqrt(d),e1,e2);
        w = vec4<f32>(a,w.ba);
        if SMAA_CORNER_DETECTION {
            w = vec4<f32>(detect_horizontal_corner_pattern(w.rg, vec4<f32>(left, uv.y, right, uv.y), round(d)), w.ba);
        }
    }
    if e.r>0.0 {
        let up = search_up(o1.xy,ends.z,px);
        let down = search_down(o1.zw,ends.w,px);
        let e1 = edge(vec2<f32>(o0.x,up)).g;
        let e2 = edge(vec2<f32>(o0.x,down+px.y)).g;
        let d = abs(vec2<f32>(up,down)/px.y-v.pixel.y);
        let a = area_weight(sqrt(d),e1,e2);
        w = vec4<f32>(w.rg,a);
        if SMAA_CORNER_DETECTION {
            w = vec4<f32>(w.rg, detect_vertical_corner_pattern(w.ba, vec4<f32>(uv.x, up, uv.x, down), round(d)));
        }
    }
    return w;
}
// SMAANeighborhoodBlendingPS (SMAA.hlsl, iryoku/smaa 27fad0b): a pixel
// crossed by a line on each of two opposite sides takes from both
// neighbours, each by its own weight and in proportion to it, where Three's
// blend (SMAA 2.7's) took from the heavier side alone. Each of the two
// fetches is offset from the pixel's centre by its weight, so the linear
// sampler mixes the pixel with that neighbour.
fn blended(v: Varyings) -> vec4<f32> {
    let px = inverse_size;
    let uv = v.uv;
    let center = textureSampleLevel(weights,linear_sampler,uv,0.0);
    // Toward the right, below, the left and above.
    let a = vec4<f32>(textureSampleLevel(weights,linear_sampler,v.o1.xy,0.0).a,
        textureSampleLevel(weights,linear_sampler,v.o1.zw,0.0).g,
        center.b,center.r);
    if dot(a,vec4<f32>(1.0))<0.00001 { return color(uv); }
    // The axis holding the heaviest weight.
    let horizontal = max(a.x,a.z)>max(a.y,a.w);
    let offset = select(vec4<f32>(0.0,a.y,0.0,a.w),vec4<f32>(a.x,0.0,a.z,0.0),horizontal);
    var share = select(a.yw,a.xz,horizontal);
    share /= dot(share,vec2<f32>(1.0));
    let coord = offset*vec4<f32>(px,-px)+uv.xyxy;
    return share.x*color(coord.xy)+share.y*color(coord.zw);
}
// Into SMAA's own target, which a later pass resamples, upscales or
// sharpens to the output.
@fragment fn blend(v: Varyings) -> @location(0) vec4<f32> {
    return blended(v);
}
// To the output, where the scene is at its size and nothing follows SMAA:
// as the tone map's resample of SMAA's own target wrote it there texel for
// texel (present_rounded), without that target or pass.
@fragment fn blend_direct(v: Varyings) -> @location(0) vec4<f32> {
    return present_rounded(blended(v).rgb, v.position.xy);
}
