// Screen-space contact shadows for the directional light with the frame's
// cascades (the architecture's Contact shadows): one compute pass over the
// opaque depth at the render size, in waves of WAVE_SIZE (256) pixels along
// the light's direction on screen.
//
// Each 64-thread workgroup owns 4 consecutive pixels per thread, amortising
// the 64/128/192-pixel reach overhang across 256 shaded pixels while
// preserving the exact 63/127/191-pixel reach (READ_COUNT comes from
// contact_reads_*.wgsl). Aligned 128-bit loads from DepthData4 share each
// quad across all 4 pixels; interior rays bypass per-texel bounds checks;
// sky, out-of-bounds and superseded pixels exit before the march; hard-shadow
// occlusion exits before the soft march; Medium/Long build an exact sliding
// 16-sample min/max hierarchy (neutralising EDGE_SKIP) to skip non-occluding
// blocks; and the `light.z == 0` perspective path uses a uniform scalar
// threshold across the march loop to keep live VGPRs low.
//
// Ports Godot b130438 servers/rendering/renderer_rd/shaders/effects/
// screen_space_contact_shadows.glsl, MIT (src/LICENSE-godot.txt), derived
// from Bend Studio's screen-space shadows (bend_sss_gpu.h, bend_sss_cpu.h),
// Copyright 2023 Sony Interactive Entertainment, licensed under the Apache
// License, Version 2.0 (src/LICENSE-bend-screen-space-shadows.txt).
//
// Every loop's bound is a named compile-time constant no buffer's contents
// can raise (AR-12): the rare past-light overhang fallback runs
// PIXELS_PER_THREAD (4) iterations; Short's march runs FADE_QUADS - 2 (11)
// iterations; Medium/Long's hierarchy runs (BLOCK_END - 2) / SUB_BLOCK_QUADS
// (6 Medium, 10 Long) outer iterations of SUB_BLOCK_QUADS (4) inner
// iterations plus FADE_QUADS - BLOCK_END (3) tail iterations.

struct ContactParams {
    screen_size: vec2<i32>,
    // The first wave's offset from the light's screen position, in pixels.
    light_offset: vec2<i32>,
    // The light's pixel position, depth and w's sign, or its direction on
    // screen with w 0 where its rays are parallel there.
    light_coordinate: vec4<f32>,
}

@group(0) @binding(0) var depth_buffer: texture_depth_2d;
@group(0) @binding(1) var output_shadow: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: ContactParams;

const THREADS_PER_GROUP: i32 = 64;
const PIXELS_PER_THREAD: i32 = 4;
const WAVE_SIZE: i32 = THREADS_PER_GROUP * PIXELS_PER_THREAD;
// Godot's 64-pixel reach unit so Short/Medium/Long remain 63/127/191 pixels.
const REACH_UNIT: i32 = 64;
const SAMPLE_COUNT: i32 = (READ_COUNT - 1) * REACH_UNIT - 1;
const HARD_SHADOW_SAMPLES: i32 = 4;
const FADE_OUT_SAMPLES: i32 = 8;
// First test of the 4-test step that holds the first fading test
// (52 Short, 116 Medium, 180 Long; always SAMPLE_COUNT - 11).
const FADE_STEP: i32 = HARD_SHADOW_SAMPLES + (SAMPLE_COUNT - FADE_OUT_SAMPLES - HARD_SHADOW_SAMPLES) / 4 * 4;
const FADE_QUADS: i32 = FADE_STEP / 4;
// Extra quads past WAVE_SIZE needed for the reach overhang: 16/32/48 quads.
const EXTRA_QUADS: i32 = (READ_COUNT - 1) * (REACH_UNIT / PIXELS_PER_THREAD);
const TOTAL_QUADS: i32 = THREADS_PER_GROUP + EXTRA_QUADS;

// Sliding min/max hierarchy over 4-quad (16-sample) windows for Medium/Long.
// Short (11 interior quads) runs the direct branchless loop with one barrier.
const SUB_BLOCK_QUADS: i32 = 4;
const USE_HIERARCHY: bool = FADE_QUADS >= 20;
const MM_LEN: i32 = select(1, TOTAL_QUADS, USE_HIERARCHY);
const BLOCK_END: i32 = 2 + ((FADE_QUADS - 2) / SUB_BLOCK_QUADS) * SUB_BLOCK_QUADS;

// Reverse-Z
const DEPTH_NEAR: f32 = 1.0;
const DEPTH_FAR: f32 = 0.0;
const Z_SIGN: f32 = -1.0;

const BILINEAR_THRESHOLD: f32 = 0.02;
// Bend's `edge_skip` sentinel under `IgnoreEdgePixels`.
const EDGE_SKIP: f32 = 1e20;
// Godot's rendering/lights_and_shadows/contact_shadow/surface_thickness
// default.
const SURFACE_THICKNESS: f32 = 0.01;

// Compile-time constant fade weights for the 11 samples [FADE_STEP, SAMPLE_COUNT):
// SAMPLE_COUNT - FADE_OUT_SAMPLES == FADE_STEP + 3 for all three levels.
const FADE_SCALE: f32 = 0.75 / f32(FADE_OUT_SAMPLES + 1);
const FADE_W0: vec4<f32> = vec4(0.0, 0.0, 0.0, 1.0 * FADE_SCALE);
const FADE_W1: vec4<f32> = vec4(2.0 * FADE_SCALE, 3.0 * FADE_SCALE, 4.0 * FADE_SCALE, 5.0 * FADE_SCALE);
const FADE_W2: vec4<f32> = vec4(6.0 * FADE_SCALE, 7.0 * FADE_SCALE, 8.0 * FADE_SCALE, 0.0);

var<workgroup> DepthData4: array<vec4<f32>, TOTAL_QUADS>;
var<workgroup> QuadMM: array<vec2<f32>, MM_LEN>;
var<workgroup> BlockMM: array<vec2<f32>, MM_LEN>;

// The opaque depth at `pixel`; the far depth outside the target, as
// Godot's border sampler returns.
fn contact_depth(pixel: vec2<i32>) -> f32 {
    if any(pixel < vec2(0)) || any(pixel >= params.screen_size) {
        return DEPTH_FAR;
    }
    return textureLoad(depth_buffer, pixel, 0);
}

// Per-quad (min, max) over finite non-sentinel encoded depths so EDGE_SKIP
// and past-light sentinels never inflate the bounding interval.
fn quad_minmax(q: vec4<f32>) -> vec2<f32> {
    let valid = abs(q) < vec4(EDGE_SKIP * 0.5);
    let qlo = select(vec4(1e30), q, valid);
    let qhi = select(vec4(-1e30), q, valid);
    return vec2(
        min(min(qlo.x, qlo.y), min(qlo.z, qlo.w)),
        max(max(qhi.x, qhi.y), max(qhi.z, qhi.w)),
    );
}

struct RaySetup {
    x_major_axis: bool,
    group_start: vec2<f32>,
    group_end: vec2<f32>,
    dist_origin: f32,
    dist_step: f32,
    main_axis_ratio: f32,
}

fn ray_pos(start: vec2<f32>, end: vec2<f32>, k: i32, converging: f32) -> vec2<f32> {
    let step_k = select(f32(k), f32(WAVE_SIZE - 1 - k), converging > 0.0);
    return mix(start, end, step_k * (1.0 / f32(WAVE_SIZE)));
}

fn setup_converging_ray(light: vec4<f32>, converging: f32, group_id: i32, group_offset: vec2<i32>) -> RaySetup {
    let light_xy = floor(light.xy) + 0.5;
    let light_xy_fraction = light.xy - light_xy;

    var xy = group_offset * WAVE_SIZE + params.light_offset;
    let sign_xy = vec2<i32>(sign(vec2<f32>(xy)));
    let horizontal = abs(xy.y) > abs(xy.x) || xy.x == xy.y;
    let axis = select(vec2(0, sign_xy.x), vec2(-sign_xy.y, 0), horizontal);

    xy += axis * group_id;
    let xy_f = vec2<f32>(xy);

    let x_major_axis = abs(xy_f.x) > abs(xy_f.y);
    let main_axis = select(xy_f.y, xy_f.x, x_major_axis);

    var ma_light_frac = select(light_xy_fraction.y, light_xy_fraction.x, x_major_axis);
    ma_light_frac = select(ma_light_frac, -ma_light_frac, main_axis > 0.0);

    let main_axis_start = abs(main_axis) + ma_light_frac;
    let main_axis_end = max(main_axis_start - f32(WAVE_SIZE), 0.0);
    let ratio = main_axis_end / main_axis_start;

    let group_start = xy_f + light_xy;
    let group_end = mix(light.xy, group_start, ratio);

    var dist_origin: f32;
    var dist_step: f32;
    if converging > 0.0 {
        dist_origin = main_axis_start - f32(WAVE_SIZE - 1);
        dist_step = 1.0;
    } else {
        dist_origin = main_axis_start;
        dist_step = -1.0;
    }

    return RaySetup(x_major_axis, group_start, group_end, dist_origin, dist_step, ratio);
}

fn setup_orthogonal_ray(light: vec4<f32>, group_id: i32, group_offset: vec2<i32>) -> RaySetup {
    var xy = group_offset * WAVE_SIZE + params.light_offset;
    let horizontal = abs(light.x) > abs(light.y);
    let axis = select(vec2(1, 0), vec2(0, 1), horizontal);
    xy += axis * group_id;
    let group_start = vec2<f32>(xy);
    let group_end = group_start + f32(WAVE_SIZE) * light.xy;
    return RaySetup(horizontal, group_start, group_end, 0.0, 1.0, 0.0);
}

struct NextRay {
    valid: bool,
    group_start: vec2<f32>,
    group_end: vec2<f32>,
}

// Computes the adjacent converging ray that may supersede pixels on this ray
// (Bend/Godot deterministic tie-breaker). Inside a wave away from the
// diagonal seam, shifting `group_start` by `axis` and re-mixing with the
// unchanged `main_axis_ratio` matches `setup_converging_ray(group_id + 1)`.
fn setup_next_ray(
    light: vec4<f32>,
    converging: f32,
    group_id: i32,
    group_offset: vec2<i32>,
    num_waves: vec2<i32>,
    cur: RaySetup,
) -> NextRay {
    let xy0 = group_offset * WAVE_SIZE + params.light_offset;
    let sign_xy = vec2<i32>(sign(vec2<f32>(xy0)));
    let horizontal = abs(xy0.y) > abs(xy0.x) || xy0.x == xy0.y;
    let axis = select(vec2(0, sign_xy.x), vec2(-sign_xy.y, 0), horizontal);
    let at_edge = group_id == WAVE_SIZE - 1;

    var nstart: vec2<f32>;
    var nend: vec2<f32>;
    if !at_edge && !(xy0.x == -xy0.y && group_id == 0) {
        nstart = cur.group_start + vec2<f32>(axis);
        nend = mix(light.xy, nstart, cur.main_axis_ratio);
    } else {
        let next_id = select(group_id + 1, 0, at_edge);
        let next_offset = select(group_offset, group_offset + axis, at_edge);
        if any(next_offset < vec2(0)) || any(next_offset >= num_waves) {
            return NextRay(false, vec2(0.0), vec2(0.0));
        }
        if all(next_offset * WAVE_SIZE + params.light_offset == vec2(0)) {
            return NextRay(false, vec2(0.0), vec2(0.0));
        }
        let nr = setup_converging_ray(light, converging, next_id, next_offset);
        nstart = nr.group_start;
        nend = nr.group_end;
    }

    if any(max(nstart, nend) < vec2(0.0)) || any(min(nstart, nend) > vec2<f32>(params.screen_size)) {
        return NextRay(false, vec2(0.0), vec2(0.0));
    }
    return NextRay(true, nstart, nend);
}

fn encode_depth(d0: f32, d1: f32, step_distance: f32, converging: f32, light_z: f32) -> f32 {
    let thickness_scale = abs(DEPTH_FAR - d0);
    let use_point_filter = abs(d0 - d1) > thickness_scale * BILINEAR_THRESHOLD;
    if use_point_filter {
        return EDGE_SKIP;
    }
    let shadow_depth = d0 + abs(d0 - d1) * Z_SIGN;
    if converging != 0.0 {
        return (shadow_depth - light_z) / step_distance;
    }
    return shadow_depth - light_z * step_distance;
}

fn fetch_depths(read_i: vec2<i32>, bias: i32, x_major_axis: bool) -> vec2<f32> {
    let neighbor_offset = select(vec2(bias, 0), vec2(0, bias), x_major_axis);
    return vec2(contact_depth(read_i), contact_depth(read_i + neighbor_offset));
}

fn fetch_depths_in_bounds(read_i: vec2<i32>, bias: i32, x_major_axis: bool) -> vec2<f32> {
    let neighbor_offset = select(vec2(bias, 0), vec2(0, bias), x_major_axis);
    return vec2(
        textureLoad(depth_buffer, read_i, 0),
        textureLoad(depth_buffer, read_i + neighbor_offset, 0),
    );
}

fn read_pair(
    pos_a: vec2<f32>,
    dist_a: f32,
    pos_b: vec2<f32>,
    dist_b: f32,
    x_major_axis: bool,
    converging: f32,
    light_z: f32,
) -> vec4<f32> {
    let read_a = vec2<i32>(floor(pos_a));
    let read_b = vec2<i32>(floor(pos_b));
    let bias_a = select(-1, 1, fract(select(pos_a.x, pos_a.y, x_major_axis)) > 0.5);
    let bias_b = select(-1, 1, fract(select(pos_b.x, pos_b.y, x_major_axis)) > 0.5);
    let da = fetch_depths(read_a, bias_a, x_major_axis);
    let db = fetch_depths(read_b, bias_b, x_major_axis);
    return vec4(
        encode_depth(da.x, da.y, dist_a, converging, light_z),
        da.x,
        encode_depth(db.x, db.y, dist_b, converging, light_z),
        db.x,
    );
}

fn read_pair_in_bounds(
    pos_a: vec2<f32>,
    dist_a: f32,
    pos_b: vec2<f32>,
    dist_b: f32,
    x_major_axis: bool,
    converging: f32,
    light_z: f32,
) -> vec4<f32> {
    let read_a = vec2<i32>(floor(pos_a));
    let read_b = vec2<i32>(floor(pos_b));
    let bias_a = select(-1, 1, fract(select(pos_a.x, pos_a.y, x_major_axis)) > 0.5);
    let bias_b = select(-1, 1, fract(select(pos_b.x, pos_b.y, x_major_axis)) > 0.5);
    let da = fetch_depths_in_bounds(read_a, bias_a, x_major_axis);
    let db = fetch_depths_in_bounds(read_b, bias_b, x_major_axis);
    return vec4(
        encode_depth(da.x, da.y, dist_a, converging, light_z),
        da.x,
        encode_depth(db.x, db.y, dist_b, converging, light_z),
        db.x,
    );
}

fn write_zero_pixels(mask: u32, start: vec2<f32>, end: vec2<f32>, base_k: i32, converging: f32) {
    if (mask & 1u) != 0u {
        textureStore(output_shadow, vec2<i32>(floor(ray_pos(start, end, base_k, converging))), vec4(0.0, 0.0, 0.0, 1.0));
    }
    if (mask & 2u) != 0u {
        textureStore(output_shadow, vec2<i32>(floor(ray_pos(start, end, base_k + 1, converging))), vec4(0.0, 0.0, 0.0, 1.0));
    }
    if (mask & 4u) != 0u {
        textureStore(output_shadow, vec2<i32>(floor(ray_pos(start, end, base_k + 2, converging))), vec4(0.0, 0.0, 0.0, 1.0));
    }
    if (mask & 8u) != 0u {
        textureStore(output_shadow, vec2<i32>(floor(ray_pos(start, end, base_k + 3, converging))), vec4(0.0, 0.0, 0.0, 1.0));
    }
}

fn finish_pixel_fma(
    is_live: bool,
    write_xy: vec2<i32>,
    hard_shadow: f32,
    sv_rotated: vec4<f32>,
    s0: vec4<f32>,
    s1: vec4<f32>,
    s2: vec4<f32>,
    neg_ds: vec4<f32>,
    sd: vec4<f32>,
) {
    if !is_live {
        return;
    }
    var sv = sv_rotated;
    sv = min(sv, abs(fma(s0, neg_ds, sd)) + FADE_W0);
    sv = min(sv, abs(fma(s1, neg_ds, sd)) + FADE_W1);
    let d2 = abs(fma(s2, neg_ds, sd)) + FADE_W2;
    sv = min(sv, vec4(d2.xyz, 1.0));
    sv = clamp(sv * 2.0 - 1.0, vec4(0.0), vec4(1.0));
    let shadow = min(hard_shadow, dot(sv, vec4(0.25)));
    textureStore(output_shadow, write_xy, vec4(shadow, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(64, 1, 1)
fn contact_shadows(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_invocation_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let group_id = i32(workgroup_id.x);
    let thread_id = i32(local_invocation_id.x);
    let group_offset = vec2<i32>(workgroup_id.yz);
    let light = params.light_coordinate;
    let converging = -(light.w);

    // The wave at the light's own pixel has no march: write it lit once.
    if converging != 0.0 && all(group_offset * WAVE_SIZE + params.light_offset == vec2(0)) {
        let light_pixel = vec2<i32>(floor(light.xy));
        if group_id == 0 && thread_id == 0 && all(light_pixel >= vec2(0)) && all(light_pixel < params.screen_size) {
            textureStore(output_shadow, light_pixel, vec4(1.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    var ray: RaySetup;
    if converging != 0.0 {
        ray = setup_converging_ray(light, converging, group_id, group_offset);
    } else {
        ray = setup_orthogonal_ray(light, group_id, group_offset);
    }

    // Groups entirely offscreen exit early (uniform control flow).
    let ray_lo = min(ray.group_start, ray.group_end);
    let ray_hi = max(ray.group_start, ray.group_end);
    let screen_f = vec2<f32>(params.screen_size);
    if any(ray_hi < vec2(0.0)) || any(ray_lo > screen_f) {
        return;
    }

    // Phase 1: Each thread reads its 4 primary consecutive pixels into one
    // aligned vec4 in DepthData4. Interior rays skip per-texel bounds checks.
    let base_k = thread_id * PIXELS_PER_THREAD;
    let in_bounds = all(ray_lo >= vec2(1.0)) && all(ray_hi <= screen_f - vec2(2.0));
    var q0: vec4<f32>;
    var d_depths: vec4<f32>;
    {
        let pos0 = ray_pos(ray.group_start, ray.group_end, base_k, converging);
        let pos1 = ray_pos(ray.group_start, ray.group_end, base_k + 1, converging);
        let pos2 = ray_pos(ray.group_start, ray.group_end, base_k + 2, converging);
        let pos3 = ray_pos(ray.group_start, ray.group_end, base_k + 3, converging);
        let d0 = ray.dist_origin + f32(base_k) * ray.dist_step;
        var p01: vec4<f32>;
        var p23: vec4<f32>;
        if in_bounds {
            p01 = read_pair_in_bounds(pos0, d0, pos1, d0 + ray.dist_step, ray.x_major_axis, converging, light.z);
            p23 = read_pair_in_bounds(pos2, d0 + 2.0 * ray.dist_step, pos3, d0 + 3.0 * ray.dist_step, ray.x_major_axis, converging, light.z);
        } else {
            p01 = read_pair(pos0, d0, pos1, d0 + ray.dist_step, ray.x_major_axis, converging, light.z);
            p23 = read_pair(pos2, d0 + 2.0 * ray.dist_step, pos3, d0 + 3.0 * ray.dist_step, ray.x_major_axis, converging, light.z);
        }
        q0 = vec4(p01.x, p01.z, p23.x, p23.z);
        d_depths = vec4(p01.y, p01.w, p23.y, p23.w);
    }
    DepthData4[thread_id] = q0;
    if USE_HIERARCHY {
        QuadMM[thread_id] = quad_minmax(q0);
    }

    // Phase 2: First EXTRA_QUADS (16/32/48) threads read the reach overhang
    // past WAVE_SIZE into DepthData4[64 .. 64 + EXTRA_QUADS].
    if thread_id < EXTRA_QUADS {
        let ek = WAVE_SIZE + thread_id * PIXELS_PER_THREAD;
        let ep0 = ray_pos(ray.group_start, ray.group_end, ek, converging);
        let ep3 = ray_pos(ray.group_start, ray.group_end, ek + 3, converging);
        let ed0 = ray.dist_origin + f32(ek) * ray.dist_step;
        let ed3 = ray.dist_origin + f32(ek + 3) * ray.dist_step;
        let ov_lo = min(ep0, ep3);
        let ov_hi = max(ep0, ep3);
        var eq = vec4(EDGE_SKIP);
        if light.z == 0.0 && (any(ov_hi < vec2(-1.0)) || any(ov_lo > screen_f)) {
            eq = vec4(0.0);
        } else if ed0 > 0.0 && ed3 > 0.0 {
            let ep1 = ray_pos(ray.group_start, ray.group_end, ek + 1, converging);
            let ep2 = ray_pos(ray.group_start, ray.group_end, ek + 2, converging);
            var e01: vec4<f32>;
            var e23: vec4<f32>;
            if all(ov_lo >= vec2(1.0)) && all(ov_hi <= screen_f - vec2(2.0)) {
                e01 = read_pair_in_bounds(ep0, ed0, ep1, ed0 + ray.dist_step, ray.x_major_axis, converging, light.z);
                e23 = read_pair_in_bounds(ep2, ed0 + 2.0 * ray.dist_step, ep3, ed3, ray.x_major_axis, converging, light.z);
            } else {
                e01 = read_pair(ep0, ed0, ep1, ed0 + ray.dist_step, ray.x_major_axis, converging, light.z);
                e23 = read_pair(ep2, ed0 + 2.0 * ray.dist_step, ep3, ed3, ray.x_major_axis, converging, light.z);
            }
            eq = vec4(e01.x, e01.z, e23.x, e23.z);
        } else {
            // Rare tile straddling the light's own pixel: test each overhang sample individually.
            // AR-12: bounded by PIXELS_PER_THREAD (4).
            for (var j: i32 = 0; j < PIXELS_PER_THREAD; j++) {
                let ed = ray.dist_origin + f32(ek + j) * ray.dist_step;
                if ed > 0.0 {
                    let ep = ray_pos(ray.group_start, ray.group_end, ek + j, converging);
                    let ri = vec2<i32>(floor(ep));
                    let bias = select(-1, 1, fract(select(ep.x, ep.y, ray.x_major_axis)) > 0.5);
                    let d = fetch_depths(ri, bias, ray.x_major_axis);
                    let s = encode_depth(d.x, d.y, ed, converging, light.z);
                    if j == 0 {
                        eq.x = s;
                    } else if j == 1 {
                        eq.y = s;
                    } else if j == 2 {
                        eq.z = s;
                    } else {
                        eq.w = s;
                    }
                }
            }
        }
        DepthData4[THREADS_PER_GROUP + thread_id] = eq;
        if USE_HIERARCHY {
            QuadMM[THREADS_PER_GROUP + thread_id] = quad_minmax(eq);
        }
    }

    workgroupBarrier();

    // Sliding 4-quad (16-sample) min/max blocks for Medium/Long.
    if USE_HIERARCHY {
        let a = QuadMM[thread_id];
        let b = QuadMM[thread_id + 1];
        let c = QuadMM[thread_id + 2];
        let d = QuadMM[thread_id + 3];
        BlockMM[thread_id] = vec2(min(min(a.x, b.x), min(c.x, d.x)), max(max(a.y, b.y), max(c.y, d.y)));
        if thread_id < EXTRA_QUADS - 3 {
            let i = THREADS_PER_GROUP + thread_id;
            let a2 = QuadMM[i];
            let b2 = QuadMM[i + 1];
            let c2 = QuadMM[i + 2];
            let d2 = QuadMM[i + 3];
            BlockMM[i] = vec2(min(min(a2.x, b2.x), min(c2.x, d2.x)), max(max(a2.y, b2.y), max(c2.y, d2.y)));
        }
        workgroupBarrier();
    }

    // Phase 3: Compute compact 4-bit live mask (filtering sky, out-of-bounds,
    // and superseded pixels) before the march so wxy0..wxy3 stay out of
    // live registers across the loop.
    var live: u32 = 0u;
    {
        let wxy0 = vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k, converging)));
        let wxy1 = vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k + 1, converging)));
        let wxy2 = vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k + 2, converging)));
        let wxy3 = vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k + 3, converging)));
        var a0 = d_depths.x > DEPTH_FAR && all(wxy0 >= vec2(0)) && all(wxy0 < params.screen_size);
        var a1 = d_depths.y > DEPTH_FAR && all(wxy1 >= vec2(0)) && all(wxy1 < params.screen_size);
        var a2 = d_depths.z > DEPTH_FAR && all(wxy2 >= vec2(0)) && all(wxy2 < params.screen_size);
        var a3 = d_depths.w > DEPTH_FAR && all(wxy3 >= vec2(0)) && all(wxy3 < params.screen_size);
        if !(a0 || a1 || a2 || a3) {
            return;
        }
        if converging != 0.0 {
            let nr = setup_next_ray(light, converging, group_id, group_offset, vec2<i32>(num_workgroups.yz), ray);
            if nr.valid {
                if a0 && all(vec2<i32>(floor(ray_pos(nr.group_start, nr.group_end, base_k, converging))) == wxy0) {
                    a0 = false;
                }
                if a1 && all(vec2<i32>(floor(ray_pos(nr.group_start, nr.group_end, base_k + 1, converging))) == wxy1) {
                    a1 = false;
                }
                if a2 && all(vec2<i32>(floor(ray_pos(nr.group_start, nr.group_end, base_k + 2, converging))) == wxy2) {
                    a2 = false;
                }
                if a3 && all(vec2<i32>(floor(ray_pos(nr.group_start, nr.group_end, base_k + 3, converging))) == wxy3) {
                    a3 = false;
                }
            }
        }
        live = u32(a0) | (u32(a1) << 1u) | (u32(a2) << 2u) | (u32(a3) << 3u);
    }
    if live == 0u {
        return;
    }

    let d_dists = vec4(ray.dist_origin) + (vec4(f32(base_k)) + vec4(0.0, 1.0, 2.0, 3.0)) * ray.dist_step;
    let d_thick = max(abs(vec4(DEPTH_FAR) - d_depths), vec4(1e-30));
    var d_scales: vec4<f32>;
    var d_starts: vec4<f32>;
    if converging != 0.0 {
        d_scales = (1.0 / SURFACE_THICKNESS) * d_dists / d_thick;
        if light.z == 0.0 {
            d_starts = vec4(1.0 / SURFACE_THICKNESS - Z_SIGN);
        } else {
            d_starts = ((d_depths - vec4(light.z)) / d_dists) * d_scales - vec4(Z_SIGN);
        }
    } else {
        d_scales = (10.0 / SURFACE_THICKNESS) / d_thick;
        if light.z == 0.0 {
            d_starts = vec4(10.0 / SURFACE_THICKNESS - Z_SIGN);
        } else {
            d_starts = (d_depths - vec4(light.z) * d_dists) * d_scales - vec4(Z_SIGN);
        }
    }

    let neg_ds0 = vec4(-d_scales.x);
    let neg_ds1 = vec4(-d_scales.y);
    let neg_ds2 = vec4(-d_scales.z);
    let neg_ds3 = vec4(-d_scales.w);
    let sd_u = vec4(select(10.0 / SURFACE_THICKNESS - Z_SIGN, 1.0 / SURFACE_THICKNESS - Z_SIGN, converging != 0.0));
    let sd0 = select(vec4(d_starts.x), sd_u, light.z == 0.0);
    let sd1 = select(vec4(d_starts.y), sd_u, light.z == 0.0);
    let sd2 = select(vec4(d_starts.z), sd_u, light.z == 0.0);
    let sd3 = select(vec4(d_starts.w), sd_u, light.z == 0.0);

    // Phase 4: HARD_SHADOW_SAMPLES (4) from q0 (in registers) and q1.
    let q1 = DepthData4[thread_id + 1];
    let hd0 = abs(fma(vec4(q0.yzw, q1.x), neg_ds0, sd0));
    let hd1 = abs(fma(vec4(q0.zw, q1.xy), neg_ds1, sd1));
    let hd2 = abs(fma(vec4(q0.w, q1.xyz), neg_ds2, sd2));
    let hd3 = abs(fma(q1, neg_ds3, sd3));

    let h_vec = clamp(
        vec4(
            min(min(hd0.x, hd0.y), min(hd0.z, hd0.w)),
            min(min(hd1.x, hd1.y), min(hd1.z, hd1.w)),
            min(min(hd2.x, hd2.y), min(hd2.z, hd2.w)),
            min(min(hd3.x, hd3.y), min(hd3.z, hd3.w)),
        ) * 2.0 - 1.0,
        vec4(0.0),
        vec4(1.0),
    );
    // Exact early-out for pixels already fully shadowed by the 4 hard samples.
    let hz = h_vec == vec4(0.0);
    let hz_mask = live & (u32(hz.x) | (u32(hz.y) << 1u) | (u32(hz.z) << 2u) | (u32(hz.w) << 3u));
    if hz_mask != 0u {
        write_zero_pixels(hz_mask, ray.group_start, ray.group_end, base_k, converging);
        live &= ~hz_mask;
        if live == 0u {
            return;
        }
    }
    // Pack the 4 hard-shadow values (destined for 8-bit Rgba8Unorm) into one u32
    // to free 3 VGPRs across the march loop.
    let h_packed = pack4x8unorm(h_vec);

    // Phase 5: Unfaded averaged march in global (k & 3) buckets.
    let m1_0 = abs(fma(q1, neg_ds0, sd0));
    let m1_1 = abs(fma(q1, neg_ds1, sd1));
    let m1_2 = abs(fma(q1, neg_ds2, sd2));
    var sv0 = min(vec4(1.0), vec4(1.0, m1_0.yzw));
    var sv1 = min(vec4(1.0), vec4(1.0, 1.0, m1_1.zw));
    var sv2 = min(vec4(1.0), vec4(1.0, 1.0, 1.0, m1_2.w));
    var sv3 = vec4(1.0);

    if USE_HIERARCHY {
        let abs_s = max(abs(d_scales), vec4(1e-30));
        let ref_d = d_starts / d_scales;
        let inv_s = vec4(1.0) / abs_s;
        let live_v = vec4<bool>((live & 1u) != 0u, (live & 2u) != 0u, (live & 4u) != 0u, (live & 8u) != 0u);
        let lo_v = select(vec4(1e30), ref_d - inv_s, live_v);
        let hi_v = select(vec4(-1e30), ref_d + inv_s, live_v);
        let lo = min(min(lo_v.x, lo_v.y), min(lo_v.z, lo_v.w));
        let hi = max(max(hi_v.x, hi_v.y), max(hi_v.z, hi_v.w));

        if light.z == 0.0 {
            // AR-12: bounded by BLOCK_END (26 Medium, 42 Long) in steps of SUB_BLOCK_QUADS (4).
            for (var dq: i32 = 2; dq < BLOCK_END; dq += SUB_BLOCK_QUADS) {
                let bm = BlockMM[thread_id + dq];
                if bm.y >= lo && bm.x <= hi {
                    // AR-12: bounded by SUB_BLOCK_QUADS (4).
                    for (var j: i32 = 0; j < SUB_BLOCK_QUADS; j++) {
                        let s = DepthData4[thread_id + dq + j];
                        sv0 = min(sv0, abs(fma(s, neg_ds0, sd_u)));
                        sv1 = min(sv1, abs(fma(s, neg_ds1, sd_u)));
                        sv2 = min(sv2, abs(fma(s, neg_ds2, sd_u)));
                        sv3 = min(sv3, abs(fma(s, neg_ds3, sd_u)));
                    }
                }
            }
            // AR-12: bounded by FADE_QUADS (29 Medium, 45 Long).
            for (var dq: i32 = BLOCK_END; dq < FADE_QUADS; dq++) {
                let s = DepthData4[thread_id + dq];
                sv0 = min(sv0, abs(fma(s, neg_ds0, sd_u)));
                sv1 = min(sv1, abs(fma(s, neg_ds1, sd_u)));
                sv2 = min(sv2, abs(fma(s, neg_ds2, sd_u)));
                sv3 = min(sv3, abs(fma(s, neg_ds3, sd_u)));
            }
        } else {
            // AR-12: bounded by BLOCK_END (26 Medium, 42 Long) in steps of SUB_BLOCK_QUADS (4).
            for (var dq: i32 = 2; dq < BLOCK_END; dq += SUB_BLOCK_QUADS) {
                let bm = BlockMM[thread_id + dq];
                if bm.y >= lo && bm.x <= hi {
                    // AR-12: bounded by SUB_BLOCK_QUADS (4).
                    for (var j: i32 = 0; j < SUB_BLOCK_QUADS; j++) {
                        let s = DepthData4[thread_id + dq + j];
                        sv0 = min(sv0, abs(fma(s, neg_ds0, sd0)));
                        sv1 = min(sv1, abs(fma(s, neg_ds1, sd1)));
                        sv2 = min(sv2, abs(fma(s, neg_ds2, sd2)));
                        sv3 = min(sv3, abs(fma(s, neg_ds3, sd3)));
                    }
                }
            }
            // AR-12: bounded by FADE_QUADS (29 Medium, 45 Long).
            for (var dq: i32 = BLOCK_END; dq < FADE_QUADS; dq++) {
                let s = DepthData4[thread_id + dq];
                sv0 = min(sv0, abs(fma(s, neg_ds0, sd0)));
                sv1 = min(sv1, abs(fma(s, neg_ds1, sd1)));
                sv2 = min(sv2, abs(fma(s, neg_ds2, sd2)));
                sv3 = min(sv3, abs(fma(s, neg_ds3, sd3)));
            }
        }
    } else {
        // Short reach: 11 interior quads, direct branchless loop.
        // AR-12: bounded by FADE_QUADS (13 Short).
        for (var dq: i32 = 2; dq < FADE_QUADS; dq++) {
            let s = DepthData4[thread_id + dq];
            sv0 = min(sv0, abs(fma(s, neg_ds0, sd0)));
            sv1 = min(sv1, abs(fma(s, neg_ds1, sd1)));
            sv2 = min(sv2, abs(fma(s, neg_ds2, sd2)));
            sv3 = min(sv3, abs(fma(s, neg_ds3, sd3)));
        }
    }

    // Tail unfaded samples from fq0 = DepthData4[thread_id + FADE_QUADS].
    let fq0 = DepthData4[thread_id + FADE_QUADS];
    let mf0 = abs(fma(fq0, neg_ds0, sd0));
    let mf1 = abs(fma(fq0, neg_ds1, sd1));
    let mf2 = abs(fma(fq0, neg_ds2, sd2));
    let mf3 = abs(fma(fq0, neg_ds3, sd3));
    sv0 = min(sv0, vec4(mf0.x, 1.0, 1.0, 1.0));
    sv1 = min(sv1, vec4(mf1.xy, 1.0, 1.0));
    sv2 = min(sv2, vec4(mf2.xyz, 1.0));
    sv3 = min(sv3, mf3);

    // Phase 6: Fade-out samples [FADE_STEP, SAMPLE_COUNT) from fq0..fq3.
    let fq1 = DepthData4[thread_id + FADE_QUADS + 1];
    let fq2 = DepthData4[thread_id + FADE_QUADS + 2];
    let fq3 = DepthData4[thread_id + FADE_QUADS + 3];
    let hs = unpack4x8unorm(h_packed);

    finish_pixel_fma(
        (live & 1u) != 0u,
        vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k, converging))),
        hs.x,
        sv0.yzwx,
        vec4(fq0.yzw, fq1.x),
        vec4(fq1.yzw, fq2.x),
        vec4(fq2.yzw, 0.0),
        neg_ds0,
        sd0,
    );
    finish_pixel_fma(
        (live & 2u) != 0u,
        vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k + 1, converging))),
        hs.y,
        sv1.zwxy,
        vec4(fq0.zw, fq1.xy),
        vec4(fq1.zw, fq2.xy),
        vec4(fq2.zw, fq3.x, 0.0),
        neg_ds1,
        sd1,
    );
    finish_pixel_fma(
        (live & 4u) != 0u,
        vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k + 2, converging))),
        hs.z,
        sv2.wxyz,
        vec4(fq0.w, fq1.xyz),
        vec4(fq1.w, fq2.xyz),
        vec4(fq2.w, fq3.xy, 0.0),
        neg_ds2,
        sd2,
    );
    finish_pixel_fma(
        (live & 8u) != 0u,
        vec2<i32>(floor(ray_pos(ray.group_start, ray.group_end, base_k + 3, converging))),
        hs.w,
        sv3,
        fq1,
        fq2,
        vec4(fq3.xyz, 0.0),
        neg_ds3,
        sd3,
    );
}
