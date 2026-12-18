// SGL native continuous TAA, grounded in Bevy's crates/bevy_anti_alias/src/taa/taa.wesl
// (revision 92a29e701a6b0bf8846484c3999c2ba97d90dd06, MIT OR Apache-2.0, LICENSE-bevy.txt)
// for feedback endpoints and Salvi variance statistics, with Playdead's YCoCg conversion
// (revision 4795aa0007d464371abe60b7b28a1cf893a4e349, MIT, LICENSE-playdead.txt) and
// SGL's sequential component-wise 1.5-sigma YCoCg + linear RGB clamping.
// See crates/sgl-post-fx/PROVENANCE.md and specs/sgl3d-history/taa.md.
#include "FullScreenTriangleVSOutput.fxh"

const MAX_HALF_FLOAT: f32 = 65504.0;
const DEFAULT_HISTORY_BLEND_RATE: f32 = 0.1;
const MIN_HISTORY_BLEND_RATE: f32 = 0.015;
const MOVING_CONFIDENCE: f32 = 1.0 / DEFAULT_HISTORY_BLEND_RATE; // 10.0
const MAX_HISTORY_CONFIDENCE: f32 = 1.0 / MIN_HISTORY_BLEND_RATE; // 66.666664
const STILL_MOTION_PIXELS: f32 = 0.01;
const MOTION_UNJITTER_END_PIXELS: f32 = 0.10;
const VARIANCE_GAMMA: f32 = 1.5; // A 3:6 footprint puts its minority endpoint sqrt(2) deviations away.
const DEPTH_REL_TOLERANCE: f32 = 0.005;
const DEPTH_DISOCCLUSION_RAMP: f32 = 0.02;

const FLAG_RESET: u32 = 1u;
const FLAG_RIGID_MOTION: u32 = 2u;
const FLAG_DEPTH_MOTION: u32 = 4u;
const FLAG_REVERSED_DEPTH: u32 = 8u;
const FLAG_BACKGROUND_CHANGED: u32 = 16u;
const FLAG_CAMERA_MOVED: u32 = 32u;

struct Params {
    motion_and_jitter: vec4f,      // xy: motion_to_pixels, zw: curr_jitter_px
    jitter_delta_and_size: vec4f,  // xy: prev_jitter_px - curr_jitter_px, zw: viewport_size
    projection: vec4f,             // [m[10], m[14], m[11], m[15]]
    previous_projection: vec4f,    // [m[10], m[14], m[11], m[15]]
    previous_z: vec4f,             // row 2 of curr_clip_to_prev_clip
    previous_w: vec4f,             // row 3 of curr_clip_to_prev_clip
    flags: vec4u,                  // x: FLAG_* bitfield
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var scene: texture_2d<f32>;
@group(0) @binding(2) var motion: texture_2d<f32>;
@group(0) @binding(3) var depth: texture_depth_2d;
@group(0) @binding(4) var previous_depth: texture_depth_2d;
@group(0) @binding(5) var history: texture_2d<f32>;
@group(0) @binding(6) var point_sampler: sampler;
#if MASKS > 0
@group(0) @binding(7) var mask_a: texture_2d<f32>;
#endif
#if MASKS > 1
@group(0) @binding(8) var mask_b: texture_2d<f32>;
#endif

fn max3(c: vec3f) -> f32 { return max(c.r, max(c.g, c.b)); }
fn max4(v: vec4f) -> f32 { return max(max(v.x, v.y), max(v.z, v.w)); }

// Bit-level finite sanitization (portable under WGSL finite-math assumptions):
// +Inf clamps to MAX_HALF_FLOAT (DFX-46); NaN, -Inf, and negative values clamp to 0.
fn read_scene(p: vec2i) -> vec3f {
    // Positive IEEE 754 bit patterns sort in numeric order, then +Inf,
    // then NaNs. Negative values have the high bit set.
    let bits = bitcast<vec3u>(textureLoad(scene, p, 0).rgb);
    let finite = min(bits, vec3u(bitcast<u32>(MAX_HALF_FLOAT)));
    return select(bitcast<vec3f>(finite), vec3f(0.0), bits > vec3u(0x7f800000u));
}

// Playdead MIT YCoCg transform (also credited by Bevy's taa.wesl).
fn rgb_to_ycocg(c: vec3f) -> vec3f {
    let y = 0.25 * c.r + 0.5 * c.g + 0.25 * c.b;
    let co = 0.5 * c.r - 0.5 * c.b;
    let cg = -0.25 * c.r + 0.5 * c.g - 0.25 * c.b;
    return vec3f(y, co, cg);
}

fn ycocg_to_rgb(c: vec3f) -> vec3f {
    return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

fn view_depth(z: f32, m: vec4f) -> f32 {
    let denom = m.z * z - m.x;
    if abs(denom) < 1e-30 { return 1e30; }
    return (m.y - z * m.w) / denom;
}

struct DepthFootprint {
    near: f32,
    far: f32,
    closest: vec2i,
    slope_z: f32,
}

// Device depth varies linearly across a plane. Only extend tolerance
// where a third sample corroborates the slope through the selected texel.
fn plane_slope(line: vec3f, near: f32, sky: f32) -> f32 {
    let m = params.projection;
    let residual = abs(line.x + line.z - 2.0 * line.y);
    let step = abs(line.z - line.x) * 0.5;
    if any(line == vec3f(sky)) || residual > step * DEPTH_REL_TOLERANCE { return 0.0; }
    return abs(view_depth(line.y, m) - view_depth(near, m));
}

// Four hardware gathers. Centre wins ties, then axes, then corners.
fn gather_depth_3x3(p: vec2i, size: vec2f, limit: vec2i, reversed: bool, sky: f32) -> DepthFootprint {
    let uv = vec2f(p) / size;
    let tl = textureGather(depth, point_sampler, uv);
    let tr = textureGather(depth, point_sampler, uv, vec2i(1, 0));
    let bl = textureGather(depth, point_sampler, uv, vec2i(0, 1));
    let br = textureGather(depth, point_sampler, uv, vec2i(1, 1));
    let sign_z = select(-1.0, 1.0, reversed);
    let z = tl.y * sign_z;
    let axis_raw = vec4f(tl.x, tr.y, tl.z, bl.y);    // L, R, U, D
    let axis = axis_raw * sign_z;
    let corners = vec4f(tl.w, tr.z, bl.x, br.y) * sign_z; // UL, UR, DL, DR
    let nearest = max(z, max4(max(axis, corners)));
    let farthest = min(z, -max4(max(-axis, -corners)));
    var offset = vec2i(1, 1);
    offset = select(offset, vec2i(-1, 1), nearest == corners.z);
    offset = select(offset, vec2i(1, -1), nearest == corners.y);
    offset = select(offset, vec2i(-1, -1), nearest == corners.x);
    offset = select(offset, vec2i(0, 1), nearest == axis.w);
    offset = select(offset, vec2i(0, -1), nearest == axis.z);
    offset = select(offset, vec2i(1, 0), nearest == axis.y);
    offset = select(offset, vec2i(-1, 0), nearest == axis.x);
    offset = select(offset, vec2i(0, 0), nearest == z);
    let near_raw = nearest * sign_z;
    let far_raw = farthest * sign_z;

    let row = select(select(vec3f(tl.x, tl.y, tr.y), vec3f(tl.w, tl.z, tr.z), offset.y < 0),
                     vec3f(bl.x, bl.y, br.y), offset.y > 0);
    let col = select(select(vec3f(tl.z, tl.y, bl.y), vec3f(tl.w, tl.x, bl.x), offset.x < 0),
                     vec3f(tr.z, tr.y, br.y), offset.x > 0);
    let slope_z = plane_slope(row, near_raw, sky) + plane_slope(col, near_raw, sky);
    return DepthFootprint(near_raw, far_raw, clamp(p + offset, vec2i(0), limit), slope_z);
}

fn depth_gaps(z: vec4f, sky: f32, expected: f32) -> vec4f {
    let m = params.previous_projection;
    let denominator = m.z * z - m.x;
    let invalid = (z == vec4f(sky)) | (abs(denominator) < vec4f(1e-30));
    let view = (m.y - z * m.w) / select(denominator, vec4f(1.0), invalid);
    return select(abs(view - expected), vec4f(1e30), invalid);
}

// Validate the same surface used for velocity dilation (#791).
fn compute_disocclusion(
    f: DepthFootprint,
    motion_px: vec2f,
    closest_motion: vec4f,
    size: vec2f,
    limit: vec2i,
    sky: f32,
    depth_weight: f32,
) -> f32 {
    let curr_all_sky = f.near == sky;
    let curr_has_sky = f.far == sky;

    // Consistent surface coordinates for both depth lookup and clip fallback.
    let base_px = vec2f(f.closest) + 0.5;
    let depth_prev_px = base_px - motion_px;
    let motion_speed_px = length(motion_px);
    let h = clamp(vec2i(floor(depth_prev_px + params.jitter_delta_and_size.xy)), vec2i(0), limit);

    var expected_prev_z = 0.0;
    if !curr_all_sky {
        let curr_z = view_depth(f.near, params.projection);
        if (params.flags.x & FLAG_DEPTH_MOTION) != 0u && closest_motion.w > 0.0 {
            expected_prev_z = curr_z + closest_motion.z;
            if expected_prev_z <= 0.0 { return 1.0; }
        } else {
            let ndc = vec2f(1.0, -1.0) * ((2.0 * base_px) / size - 1.0);
            let clip = vec4f(ndc, f.near, 1.0);
            let prev_w = dot(params.previous_w, clip);
            if prev_w <= 0.0 { return 1.0; }
            let prev_ndc_z = dot(params.previous_z, clip) / prev_w;
            expected_prev_z = view_depth(prev_ndc_z, params.previous_projection);
            if expected_prev_z <= 0.0 { return 1.0; }
        }
    }

    let slope_margin = f.slope_z * (1.0 - smoothstep(1.0, 2.0, motion_speed_px));
    let tol = expected_prev_z * DEPTH_REL_TOLERANCE + slope_margin;

    // Single-load interior fast path.
    let h0_raw = textureLoad(previous_depth, h, 0);
    let h0_is_sky = h0_raw == sky;
    if curr_all_sky && h0_is_sky {
        return 0.0;
    }
    if !curr_all_sky && !h0_is_sky {
        let h0_z = view_depth(h0_raw, params.previous_projection);
        if abs(h0_z - expected_prev_z) <= tol {
            return 0.0;
        }
    }

    // Full 3x3 previous_depth gather around h; check individual taps without bridging gaps.
    let huv = vec2f(h) / size;
    let g0 = textureGather(previous_depth, point_sampler, huv);
    let g1 = textureGather(previous_depth, point_sampler, huv, vec2i(1, 0));
    let g2 = textureGather(previous_depth, point_sampler, huv, vec2i(0, 1));
    let g3 = textureGather(previous_depth, point_sampler, huv, vec2i(1, 1));
    let axis = vec4f(g0.x, g0.z, g1.y, g2.y);
    let corners = vec4f(g0.w, g1.z, g2.x, g3.y);
    if curr_all_sky {
        return select(1.0, 0.0, any(axis == vec4f(sky)) || any(corners == vec4f(sky)));
    }
    let gaps = min(depth_gaps(axis, sky, expected_prev_z), depth_gaps(corners, sky, expected_prev_z));
    let centre_gap = select(abs(view_depth(h0_raw, params.previous_projection) - expected_prev_z), 1e30, h0_is_sky);
    let min_gap = min(centre_gap, -max4(-gaps));
    if min_gap == 1e30 {
        return select(1.0, smoothstep(0.05, 1.0, motion_speed_px), curr_has_sky);
    }
    return depth_weight * smoothstep(0.0, expected_prev_z * DEPTH_DISOCCLUSION_RAMP, min_gap - tol);
}

fn sample_history(prev_pos_px: vec2f, limit: vec2i, motion_t: f32) -> vec4f {
    let base = floor(prev_pos_px - 0.5);
    let t = prev_pos_px - (base + 0.5);
    let lo = max(vec2i(base), vec2i(0));
    let hi = min(vec2i(base) + 1, limit);
    let a = textureLoad(history, lo, 0);
    let b = textureLoad(history, vec2i(hi.x, lo.y), 0);
    let c = textureLoad(history, vec2i(lo.x, hi.y), 0);
    let d = textureLoad(history, hi, 0);
    // Ignore zero-weight taps for both confidence and mark propagation.
    let taps = select(vec4f(MAX_HISTORY_CONFIDENCE), vec4f(a.a, b.a, c.a, d.a),
                      vec4<bool>(true, t.x > 0.0, t.y > 0.0, all(t > vec2f(0.0))));
    let nearest = select(select(a.a, b.a, t.x >= 0.5), select(c.a, d.a, t.x >= 0.5), t.y >= 0.5);
    let conf = mix(abs(nearest), -max4(-abs(taps)), motion_t);
    let hdr = karis_bilinear(a.rgb, b.rgb, c.rgb, d.rgb, t);
    return vec4f(hdr, select(conf, -conf, any(taps < vec4f(0.0))));
}

// Four overlapping gathers cover the clamped 3x3. Repeats do not affect max.
fn mask_max(mask: texture_2d<f32>, uv: vec2f) -> f32 {
    let tl = textureGather(0, mask, point_sampler, uv);
    let tr = textureGather(0, mask, point_sampler, uv, vec2i(1, 0));
    let bl = textureGather(0, mask, point_sampler, uv, vec2i(0, 1));
    let br = textureGather(0, mask, point_sampler, uv, vec2i(1, 1));
    return max4(max(max(tl, tr), max(bl, br)));
}

fn sample_responsive_3x3(uv: vec2f) -> f32 {
    var response = 0.0;
#if MASKS > 0
    response = mask_max(mask_a, uv);
#endif
#if MASKS > 1
    response = max(response, mask_max(mask_b, uv));
#endif
    return clamp(response, 0.0, 1.0);
}

// Normalized Karis weights suppress bright emitters without changing constant channels.
fn karis_bilinear(c00: vec3f, c10: vec3f, c01: vec3f, c11: vec3f, t: vec2f) -> vec3f {
    let area = vec4f(1.0 - t.x, t.x, 1.0 - t.x, t.x)
             * vec4f(1.0 - t.y, 1.0 - t.y, t.y, t.y);
    let w = area / (vec4f(max3(c00), max3(c10), max3(c01), max3(c11)) + 1.0);
    let total = w.x + w.y + w.z + w.w;
    return (c00 * w.x + c10 * w.y + c01 * w.z + c11 * w.w) / max(total, 1e-30);
}

// The sign records coverage even on reset and off-screen writes. A fully
// responsive pixel needs a representable negative value distinct from -0.
fn signed_confidence(conf: f32, responsive: f32) -> f32 {
    return select(conf, -max(conf * (1.0 - responsive), 1.0 / 1024.0), responsive > 0.0);
}

@fragment
fn resolve(vertex: FullScreenTriangleVSOutput) -> @location(0) vec4f {
    let p = vec2i(vertex.f4PixelPos.xy);
    let size = params.jitter_delta_and_size.zw;
    let limit = vec2i(size) - 1;
    let center_hdr = read_scene(p);
    let responsive = sample_responsive_3x3(vec2f(p) / size);
    let fresh = vec4f(center_hdr, signed_confidence(1.0, responsive));

    if (params.flags.x & FLAG_RESET) != 0u {
        return fresh;
    }

    let reversed = (params.flags.x & FLAG_REVERSED_DEPTH) != 0u;
    let sky = select(1.0, 0.0, reversed);
    let f = gather_depth_3x3(p, size, limit, reversed, sky);

    // Pure-sky backdrop edit (M-10b): clears sky immediately without disturbing silhouettes.
    if (params.flags.x & FLAG_BACKGROUND_CHANGED) != 0u && f.near == sky {
        return fresh;
    }

    let closest_motion = textureLoad(motion, f.closest, 0);
    let motion_px = closest_motion.xy * params.motion_and_jitter.xy;
    let speed = max(abs(motion_px.x), abs(motion_px.y));
    let motion_t = smoothstep(STILL_MOTION_PIXELS, MOTION_UNJITTER_END_PIXELS, speed);
    let is_still = motion_t == 0.0;
    let prev_pos_px = select((vec2f(p) + 0.5) - motion_px, vec2f(p) + 0.5, is_still);

    // Strictly half-open [0, size) off-screen rejection before any integer conversion.
    if any(prev_pos_px < vec2f(0.0)) || any(prev_pos_px >= size) {
        return fresh;
    }

    // Integral displacement needs only one history texel.
    let frac = prev_pos_px - floor(prev_pos_px) - 0.5;
    var sampled: vec4f;
    if all(frac == vec2f(0.0)) {
        sampled = textureLoad(history, vec2i(prev_pos_px), 0);
    } else {
        sampled = sample_history(prev_pos_px, limit, motion_t);
    }
    let prev_hdr = sampled.rgb;
    let prev_conf = abs(sampled.a);

    // Interpolate the feedback rate itself. Interpolating its reciprocal
    // delays most of the response until the final part of the ramp.
    var conf_cap = 1.0 / mix(MIN_HISTORY_BLEND_RATE, DEFAULT_HISTORY_BLEND_RATE, motion_t);
    if (params.flags.x & FLAG_RIGID_MOTION) != 0u {
        conf_cap = min(conf_cap, MOVING_CONFIDENCE);
    }
    let next_conf = min(prev_conf + 1.0, conf_cap);
    let overlap_area = (1.0 - abs(frac.x)) * (1.0 - abs(frac.y));
    let base_alpha = max(1.0 / next_conf, motion_t * (1.0 - overlap_area));

    // A departed mark clears immediately. Fade transport of a persistent
    // mark over the same interval as the current reconstruction.
    var rejection = select(0.0, motion_t, sampled.a < 0.0);
    if responsive == 0.0 && sampled.a < 0.0 && motion_t < 1.0 {
        if is_still || textureLoad(history, p, 0).a < 0.0 { rejection = 1.0; }
    }
    let depth_change = (params.flags.x & FLAG_DEPTH_MOTION) != 0u
        && closest_motion.w > 0.0 && closest_motion.z != 0.0;
    let moved = depth_change || (params.flags.x & FLAG_CAMERA_MOVED) != 0u;
    // At rest skip depth validation except for a possible solid sky switch.
    if moved || !is_still || ((f.near == sky || f.far != sky)
        && (textureLoad(previous_depth, p, 0) == sky) != (f.near == sky)) {
        let disocclusion = compute_disocclusion(f, select(motion_px, vec2f(0.0), is_still),
            closest_motion, size, limit, sky, select(motion_t, 1.0, moved));
        rejection = max(rejection, disocclusion);
    }
    let alpha = mix(base_alpha, 1.0, max(rejection, responsive));
    let confidence = mix(next_conf, 1.0, rejection);
    let out_conf = signed_confidence(confidence, responsive);

    // Stationary rejected pixels output center_hdr directly without reading the 8 neighbors.
    if alpha >= 1.0 && is_still {
        return vec4f(center_hdr, out_conf);
    }

    // The nine scene loads also supply the current reconstruction.
    let lo = max(p - 1, vec2i(0));
    let hi = min(p + 1, limit);
    let c00 = read_scene(lo);
    let c10 = read_scene(vec2i(p.x, lo.y));
    let c20 = read_scene(vec2i(hi.x, lo.y));
    let c01 = read_scene(vec2i(lo.x, p.y));
    let c11 = center_hdr;
    let c21 = read_scene(vec2i(hi.x, p.y));
    let c02 = read_scene(vec2i(lo.x, hi.y));
    let c12 = read_scene(vec2i(p.x, hi.y));
    let c22 = read_scene(hi);
    let hdr_min = min(c11, min(min(min(c00, c10), min(c20, c01)), min(min(c21, c02), min(c12, c22))));
    let hdr_max = max(c11, max(max(max(c00, c10), max(c20, c01)), max(max(c21, c02), max(c12, c22))));

    // Current-frame Karis-weighted bilinear unjittering during motion (0 at rest).
    var current_hdr = center_hdr;
    if motion_t > 0.0 {
        let jitter_px = params.motion_and_jitter.zw;
        let right = jitter_px.x > 0.0;
        let down = jitter_px.y > 0.0;
        let corner = select(select(c00, c20, right), select(c02, c22, right), down);
        let unj = karis_bilinear(c11, select(c01, c21, right), select(c10, c12, down),
                                   corner, min(abs(jitter_px), vec2f(1.0)));
        let w0 = (1.0 - motion_t) / (1.0 + max3(center_hdr));
        let w1 = motion_t / (1.0 + max3(unj));
        current_hdr = clamp((center_hdr * w0 + unj * w1) / max(w0 + w1, 1e-30), hdr_min, hdr_max);
    }

    if alpha >= 1.0 {
        return vec4f(current_hdr, out_conf);
    }

    // SGL adaptation: sequential component-wise Salvi 1.5-sigma YCoCg clamp in
    // linear HDR about c11, followed by observed linear RGB bounds clamp (each
    // fixed-box clamp is 1-Lipschitz, avoiding zero-width binary16 flashes, and
    // keeping constant RGB channels exact; Karis weights handle HDR fireflies).
    let y00 = rgb_to_ycocg(c00 - c11);
    let y10 = rgb_to_ycocg(c10 - c11);
    let y20 = rgb_to_ycocg(c20 - c11);
    let y01 = rgb_to_ycocg(c01 - c11);
    let y21 = rgb_to_ycocg(c21 - c11);
    let y02 = rgb_to_ycocg(c02 - c11);
    let y12 = rgb_to_ycocg(c12 - c11);
    let y22 = rgb_to_ycocg(c22 - c11);
    let m1 = y00 + y10 + y20 + y01 + y21 + y02 + y12 + y22;
    let m2 = y00 * y00 + y10 * y10 + y20 * y20 + y01 * y01 + y21 * y21 + y02 * y02 + y12 * y12 + y22 * y22;
    let mean = m1 * (1.0 / 9.0);
    let std_dev = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, vec3f(0.0)));
    let ycocg_min = min(vec3f(0.0), min(min(min(y00, y10), min(y20, y01)), min(min(y21, y02), min(y12, y22))));
    let ycocg_max = max(vec3f(0.0), max(max(max(y00, y10), max(y20, y01)), max(max(y21, y02), max(y12, y22))));
    let aabb_min = clamp(mean - VARIANCE_GAMMA * std_dev, ycocg_min, vec3f(0.0));
    let aabb_max = clamp(mean + VARIANCE_GAMMA * std_dev, vec3f(0.0), ycocg_max);
    let clamped_ycocg = clamp(rgb_to_ycocg(prev_hdr - c11), aabb_min, aabb_max);
    let history_hdr = clamp(c11 + ycocg_to_rgb(clamped_ycocg), hdr_min, hdr_max);
    let resolved = karis_blend(history_hdr, current_hdr, alpha);
    return store_color(clamp(resolved, hdr_min, hdr_max), out_conf);
}

fn karis_blend(a: vec3f, b: vec3f, t: f32) -> vec3f {
    let wa = (1.0 - t) / (1.0 + max3(a));
    let wb = t / (1.0 + max3(b));
    // The difference form preserves constant channels up to the HDR ceiling.
    return a + (b - a) * (wb / (wa + wb));
}

// Round to nearest before Metal's attachment conversion (see PROVENANCE).
fn store_color(out: vec3f, out_conf: f32) -> vec4f {
    return vec4f(unpack2x16float(pack2x16float(out.xy)),
                 unpack2x16float(pack2x16float(vec2f(out.z, out_conf))));
}
