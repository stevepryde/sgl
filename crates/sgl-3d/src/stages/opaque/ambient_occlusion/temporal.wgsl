// DiligentFX SSAO_ComputeTemporalAccumulation.fx, f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b.
// Apache-2.0; see LICENSE-diligent.txt and ambient_occlusion/README.md.
// Modified: the ReBLUR-style fast-history anti-lag below is SGL3D's own
// (AO-11, D-106, simplified to packed R32Uint in D-156), and the history is
// two targets a half, its visibility the stage's output (D-110). The bent
// normal (XE_GTAO_COMPUTE_BENT_NORMALS) is reprojected and blended with the
// visibility's weights, as XeGTAO's denoise filters it with them; the
// visibility and bent normal share one R32Uint word
// (shading/ambient_visibility.wgsl, D-178, D-186).
struct Params {
    size: vec2<u32>,
    jitter_delta: vec2<f32>,
    depth_unpack: vec2<f32>,
    reset: u32,
    padding: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var current_ao: texture_2d<u32>;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var motion: texture_2d<f32>;
// What the last frame kept of a pixel and what this one keeps (`Kept`): the
// accumulated visibility and world-space unit bent normal in one ambient
// visibility word (`r32uint`, ambient_visibility.wgsl; also the stage's
// output) and the view depth and anti-lag statistics in another
// (`pack_depth_chart`).
@group(0) @binding(4) var previous_visibility: texture_2d<u32>;
@group(0) @binding(5) var previous_depth_chart: texture_2d<u32>;
@group(0) @binding(6) var kept_visibility: texture_storage_2d<r32uint, write>;
@group(0) @binding(7) var kept_depth_chart: texture_storage_2d<r32uint, write>;
// `main_pass`'s bent normals beside `current_ao` (`pack_bent`), one a
// checkerboard pair at the pair's coordinates.
@group(0) @binding(8) var current_bent: texture_2d<u32>;
// Point/clamp, for `textureGather` over the history's bilinear footprint.
@group(0) @binding(9) var point_sampler: sampler;

// Specialized per quality tier: true for Medium/High/Ultra >= 16x16 (packed
// checkerboard pairs in `current_ao`), false for Low and tiny targets.
override CHECKERBOARD: bool = false;

// DiligentFX's bilinear footprint and 3x3 variance neighborhood (AR-12).
const REPROJECTION_TAPS: u32 = 4u;
const MAX_HISTORY: f32 = 32.0;
const DEPTH_THRESHOLD: f32 = 0.01;
// ReBLUR-style fast-history anti-lag (Zhdan 2020; Ray Tracing Gems II Ch. 49):
// compares a short fast history (`FAST_RATE`) directly against the main
// accumulated visibility, normalized by the pixel's tracked temporal
// standard deviation, reducing history length without clamping visibility.
const FAST_RATE: f32 = 0.5;
const ANTILAG_WARNING_SIGMA: f32 = 2.0;
const ANTILAG_ACTION_SIGMA: f32 = 3.0;
const ANTILAG_MIN_FRAMES: f32 = 3.0;
// The visibility arrives in 8 bits: no variance is known below one step.
const VISIBILITY_STEP: f32 = 1.0 / 255.0;
// The bent normal's least weight a frame (SGL3D's own, D-178). Its
// running mean is kept in steps of AMBIENT_VISIBILITY_BENT_STEP, so a
// frame cannot move it by less than half a step, and at weight w it holds
// still up to step / (2 w) short of its input's mean: at 1 / count that
// is sixteen steps a full history (an eighth of the octahedron's half
// width, about 8 degrees), at 1 / 8 four (under 2 degrees about the
// normal), where the 8-bit working bent normal's own step lies.
const BENT_LEAST_WEIGHT: f32 = 1.0 / 8.0;

struct Kept {
    visibility: f32,
    bent: vec3<f32>,
    count: f32,
    depth: f32,
    fast: f32,
    deviation: f32,
}
// One `r32uint` word (#1077) of the view depth and the anti-lag statistics:
// - bits 0..12:  view depth, an unsigned half float less its two lowest
//                mantissa bits: 0 where the sky keeps nothing, within 0.25%
//                of any other depth from 2^-14 m to 65280 m, a quarter of
//                DEPTH_THRESHOLD
// - bits 13..19: fast, [0, 1] in 127 steps (half-step <= 1 visibility step)
// - bits 20..26: temporal deviation, [0, 0.25] in 127 linear steps
//                (~0.5 visibility step, avoiding low-bit EMA decay latching)
// - bits 27..31: accumulated frame count, [1, MAX_HISTORY] in 31 exact
//                one-frame steps (`count - 1`)
// The greatest depth code is the greatest finite one: the next is infinity.
const DEPTH_CODE_MASK: u32 = 0x1fffu;
const GREATEST_DEPTH_CODE: u32 = 0x1effu;
fn pack_depth_chart(depth: f32, fast: f32, deviation: f32, count: f32) -> u32 {
    var z = 0u;
    if depth > 0.0 {
        let h = pack2x16float(vec2(clamp(depth, 0.0, 65504.0), 0.0)) & 0x7fffu;
        z = clamp((h + 2u) >> 2u, 1u, GREATEST_DEPTH_CODE);
    }
    let f = u32(clamp(fast, 0.0, 1.0) * 127.0 + 0.5);
    let d = u32(clamp(deviation * 4.0, 0.0, 1.0) * 127.0 + 0.5);
    let c = u32(clamp(count - 1.0, 0.0, MAX_HISTORY - 1.0) + 0.5);
    return z | (f << 13u) | (d << 20u) | (c << 27u);
}
fn chart_depth(word: u32) -> f32 {
    let z = word & DEPTH_CODE_MASK;
    if z == 0u {
        return 0.0;
    }
    return unpack2x16float(z << 2u).x;
}
// (fast, deviation, count).
fn chart_state(word: u32) -> vec3<f32> {
    let f = f32((word >> 13u) & 127u) / 127.0;
    let d = f32((word >> 20u) & 127u) * (0.25 / 127.0);
    let c = 1.0 + f32(word >> 27u);
    return vec3(f, d, c);
}
fn keep(q: vec2<i32>, k: Kept) {
    textureStore(kept_visibility, q, vec4(ambient_visibility_encode(k.visibility, k.bent), 0u, 0u, 0u));
    textureStore(kept_depth_chart, q, vec4(pack_depth_chart(k.depth, k.fast, k.deviation, k.count), 0u, 0u, 0u));
}

fn current_at(q: vec2<i32>) -> f32 {
    return f32(textureLoad(current_ao, clamp(q, vec2(0), vec2<i32>(p.size) - 1), 0).x) * VISIBILITY_STEP;
}
fn working_at(q: vec2<i32>) -> u32 {
    return textureLoad(current_ao, clamp(q, vec2(0), vec2<i32>(p.size) - 1), 0).x;
}
fn bent_at(q: vec2<i32>) -> u32 {
    return textureLoad(current_bent, clamp(q, vec2(0), vec2<i32>(p.size) - 1), 0).x;
}
fn previous_at(q: vec2<i32>) -> vec4<f32> {
    return ambient_visibility_decode(textureLoad(previous_visibility, q, 0).x);
}
// A checkerboard pair's bent normal for `side`: the pair's own where `side`
// is its active pixel, none where it is skipped.
fn bent_side(pair: u32, bent: u32, side: u32) -> u32 {
    return select(0u, bent, side == ((pair >> 24u) & 1u));
}

// 10x10 tile of current-frame visibility for standalone `resolve` (8x8 wg, 400 B).
var<workgroup> current_tile: array<f32, 100>;
// 20x12 packed working-word tile (960 B) + 18x10 denoised tile (720 B) for
// fused `resolve_from_working` (16x8 workgroup = 4 SIMD groups, 3,360 B LDS
// with the bent normal tiles below).
var<workgroup> work_tile: array<u32, 240>;
var<workgroup> fused_tile: array<f32, 180>;
// The same tiles' bent normals (`pack_bent`): 960 B + 720 B.
var<workgroup> bent_tile: array<u32, 240>;
var<workgroup> fused_bent: array<u32, 180>;

// A denoised pixel: its visibility and its bent normals' sum under the same
// weights (XeGTAO_AddSample over `AOTermType`), not yet normalized.
struct Denoised {
    visibility: f32,
    bent: vec3<f32>,
}
fn tile_bent(c: u32) -> vec3<f32> {
    return unpack_bent(bent_tile[c]);
}

// Low-register single-pixel denoise from `work_tile` (stride 20) for evaluated
// pixels (`WORKING_UNSET == 0`). Exits immediately on sky pixels.
fn denoise_eval_at(c: u32) -> Denoised {
    let wc = work_tile[c];
    if (wc & WORKING_SKY) != 0u {
        return Denoised(1.0, vec3(0.0));
    }
    let wl = work_tile[c - 1u];
    let wr = work_tile[c + 1u];
    let wt = work_tile[c - 20u];
    let wb = work_tile[c + 20u];
    let center = unpack_edges(wc);
    let left = unpack_edges(wl);
    let right = unpack_edges(wr);
    let top = unpack_edges(wt);
    let bottom = unpack_edges(wb);
    let card_words = vec4(wl, wr, wt, wb);
    let corn_words = vec4(work_tile[c - 21u], work_tile[c - 19u], work_tile[c + 19u], work_tile[c + 21u]);
    let card_valid = vec4<f32>((card_words & vec4(WORKING_INVALID)) == vec4(0u));
    let corn_valid = vec4<f32>((corn_words & vec4(WORKING_INVALID)) == vec4(0u));
    let sym = center * vec4(left.y, right.x, top.w, bottom.z);
    let edginess = clamp(1.5 - dot(sym, vec4(1.0)), 0.0, 1.0) * (0.5 / 1.5);
    let eval_card = clamp(sym + edginess, vec4(0.0), vec4(1.0));
    let w_corn = 0.425 * vec4(
        eval_card.x * left.z + eval_card.z * top.x,
        eval_card.z * top.y + eval_card.y * right.z,
        eval_card.w * bottom.x + eval_card.x * left.w,
        eval_card.y * right.w + eval_card.w * bottom.y,
    ) * corn_valid;
    let w_card = eval_card * card_valid;
    let ao_c = f32(wc & 255u) / 255.0;
    let sum = ao_c * 1.2 + dot(w_card, unpack_visibility(card_words)) + dot(w_corn, unpack_visibility(corn_words));
    let weight = 1.2 + dot(w_card, vec4(1.0)) + dot(w_corn, vec4(1.0));
    let q8 = min(255u, u32((sum / weight) * 1.5 * 255.0 + 0.5));
    let bent = tile_bent(c) * 1.2
        + w_card.x * tile_bent(c - 1u) + w_card.y * tile_bent(c + 1u)
        + w_card.z * tile_bent(c - 20u) + w_card.w * tile_bent(c + 20u)
        + w_corn.x * tile_bent(c - 21u) + w_corn.y * tile_bent(c - 19u)
        + w_corn.z * tile_bent(c + 19u) + w_corn.w * tile_bent(c + 21u);
    return Denoised(f32(q8) * VISIBILITY_STEP, bent);
}
// Cardinal-only denoise for checkerboard-unset pixels (`WORKING_UNSET != 0`):
// skips all corner loads and full neighbor edge unpacks.
fn denoise_skip_at(c: u32) -> Denoised {
    let wc = work_tile[c];
    if (wc & WORKING_SKY) != 0u {
        return Denoised(1.0, vec3(0.0));
    }
    let card_words = vec4(work_tile[c - 1u], work_tile[c + 1u], work_tile[c - 20u], work_tile[c + 20u]);
    let w_card = denoise_cardinal_weights(wc, card_words.x, card_words.y, card_words.z, card_words.w);
    let weight = dot(w_card, vec4(1.0));
    let vis = select(1.0 / 1.5, dot(w_card, unpack_visibility(card_words)) / weight, weight > 1e-4);
    let bent = w_card.x * tile_bent(c - 1u) + w_card.y * tile_bent(c + 1u)
        + w_card.z * tile_bent(c - 20u) + w_card.w * tile_bent(c + 20u);
    return Denoised(f32(min(255u, u32(vis * 1.5 * 255.0 + 0.5))) * VISIBILITY_STEP, bent);
}

fn resolve_samples(
    id: vec3<u32>,
    curr: f32,
    curr_bent: vec3<f32>,
    s00: f32, s10: f32, s20: f32,
    s01: f32,           s21: f32,
    s02: f32, s12: f32, s22: f32,
    checker_mode: u32,
) {
    if any(id.xy >= p.size) { return; }
    let q = vec2<i32>(id.xy);
    let d = textureLoad(depth, q, 0);
    if d <= 0.0 {
        // The sky keeps nothing (AO-2).
        keep(q, Kept(curr, vec3(0.0), 1.0, 0.0, 0.0, 0.0));
        return;
    }
    let about_sum = s00 + s10 + s20 + s01 + s21 + s02 + s12 + s22;
    let about_sq = s00 * s00 + s10 * s10 + s20 * s20
        + s01 * s01 + s21 * s21
        + s02 * s02 + s12 * s12 + s22 * s22;
    let slope = vec2(
        (s20 + s21 + s22) - (s00 + s01 + s02),
        (s02 + s12 + s22) - (s00 + s10 + s20),
    );
    let about_x = about_sum * 0.125;
    let about_base = about_sq * 0.125 - dot(slope, slope) / 48.0;
    let moments = vec2(about_sum + curr, about_sq + curr * curr) * (1.0 / 9.0);
    // Under checkerboard evaluation, 4 of the 8 neighbors are interpolated from
    // the other 4, shrinking 8-neighbor spatial variance. Estimate noise
    // variance from the 4 directly-evaluated neighbors via a zero-curvature
    // contrast (`E[cross^2 / 4] = sigma^2`):
    // - mode 1 (corners): `(s00 + s22) - (s20 + s02)` vanishes identically for
    //   any separable profile `f(x) + g(y)` (linear ramps and straight box/wall
    //   contact-shadow edges of any curvature).
    // - mode 2 (cardinals): `(s21 + s01) - (s12 + s10)` vanishes for any linear
    //   ramp or isotropic curvature `d*(x^2 + y^2)`.
    var s4 = 0.0;
    if checker_mode == 1u {
        let cross = (s00 + s22) - (s20 + s02);
        s4 = cross * cross * 0.25;
    } else if checker_mode == 2u {
        let cross = (s21 + s01) - (s12 + s10);
        s4 = cross * cross * 0.25;
    }
    let linear_depth = p.depth_unpack.x / (d + p.depth_unpack.y);
    let size_f = vec2<f32>(p.size);
    let velocity = textureLoad(motion, q, 0);
    // Avoids the / size * size roundtrip so stationary pixels hit exact integer
    // coordinates (f == 0) and skip the three zero-weight bilinear taps.
    let position = vec2<f32>(id.xy) + (p.jitter_delta - velocity.xy) * size_f;
    let base = vec2<i32>(floor(position));
    let f = position - vec2<f32>(base);
    let expected_depth = linear_depth + velocity.z;
    var total = 0.0;
    var accumulated = vec2(0.0);
    var accumulated_bent = vec3(0.0);
    var state = vec2(0.0); // (fast, variance)
    if p.reset == 0u && velocity.w > 0.0 && expected_depth > 0.0 {
        let size_i = vec2<i32>(p.size);
        if f.x == 0.0 && f.y == 0.0 {
            if all(base >= vec2(0)) && all(base < size_i) {
                // Issue depth+chart and visibility reads back-to-back so both
                // DRAM fetches overlap instead of serializing on the depth test.
                let dc = textureLoad(previous_depth_chart, base, 0).x;
                let old = previous_at(base);
                let old_depth = chart_depth(dc);
                if old_depth > 0.0 && abs(old_depth - expected_depth) < DEPTH_THRESHOLD * old_depth {
                    let s = chart_state(dc);
                    accumulated = vec2(old.x, min(s.z + 1.0, MAX_HISTORY));
                    accumulated_bent = old.yzw;
                    state = vec2(s.x, s.y * s.y);
                    total = 1.0;
                }
            }
        } else {
            let weights = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
            let offsets = array<vec2<i32>, 4>(vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1));
            let max_coord = vec2(select(base.x + 1, base.x, f.x == 0.0), select(base.y + 1, base.y, f.y == 0.0));
            if all(base >= vec2(0)) && all(max_coord < size_i) {
                // Two gathers read the footprint's eight words. They sample
                // the corner its four texels share, half a texel from where
                // the choice of texels would change on either axis, so no
                // rounding of the coordinate moves them and it needs no bias.
                // Gather returns (0, 1), (1, 1), (1, 0), (0, 0): `.wzxy` is
                // the order of `offsets`.
                let corner = (vec2<f32>(base) + 1.0) / size_f;
                var dcs = textureGather(0, previous_depth_chart, point_sampler, corner).wzxy;
                var olds = textureGather(0, previous_visibility, point_sampler, corner).wzxy;
                // An axis that lands on a texel centre has no second tap: the
                // first stands in for it, so a texel of no weight (one past
                // the last, which the sampler clamps, too) has no say in the
                // plane test.
                if f.x == 0.0 {
                    dcs = dcs.xxzz;
                    olds = olds.xxzz;
                }
                if f.y == 0.0 {
                    dcs = dcs.xyxy;
                    olds = olds.xyxy;
                }
                let depths = vec4(
                    chart_depth(dcs.x),
                    chart_depth(dcs.y),
                    chart_depth(dcs.z),
                    chart_depth(dcs.w),
                );
                // Perspective 1/Z is affine in screen coordinates on any 3D plane
                // (D-152, D-189, AO-5): when all active taps are continuous
                // receivers (no sky tap and no silhouette cliff > 2x) and their
                // harmonic bilinear depth matches `expected_depth` within
                // DEPTH_THRESHOLD, keep the planar footprint instead of rejecting
                // grazing taps whose per-pixel perspective slope exceeds 1%.
                let min_d = min(min(depths.x, depths.y), min(depths.z, depths.w));
                let max_d = max(max(depths.x, depths.y), max(depths.z, depths.w));
                var plane_valid = false;
                if min_d > 0.0 && max_d <= min_d * 2.0 {
                    let plane_depth = 1.0 / dot(weights, vec4(1.0) / depths);
                    plane_valid = abs(plane_depth - expected_depth) < DEPTH_THRESHOLD * plane_depth;
                }
                for (var i = 0u; i < REPROJECTION_TAPS; i++) {
                    let w = weights[i];
                    if w <= 0.0 { continue; }
                    let old_depth = depths[i];
                    if plane_valid || (old_depth > 0.0 && abs(old_depth - expected_depth) < DEPTH_THRESHOLD * old_depth) {
                        let s = chart_state(dcs[i]);
                        let old = ambient_visibility_decode(olds[i]);
                        accumulated += vec2(old.x, min(s.z + 1.0, MAX_HISTORY)) * w;
                        accumulated_bent += old.yzw * w;
                        state += vec2(s.x, s.y * s.y) * w;
                        total += w;
                    }
                }
            } else {
                for (var i = 0u; i < REPROJECTION_TAPS; i++) {
                    let w = weights[i];
                    if w <= 0.0 { continue; }
                    let at = base + offsets[i];
                    if all(at >= vec2(0)) && all(at < size_i) {
                        let dc = textureLoad(previous_depth_chart, at, 0).x;
                        let old = previous_at(at);
                        let old_depth = chart_depth(dc);
                        if old_depth > 0.0 && abs(old_depth - expected_depth) < DEPTH_THRESHOLD * old_depth {
                            let s = chart_state(dc);
                            accumulated += vec2(old.x, min(s.z + 1.0, MAX_HISTORY)) * w;
                            accumulated_bent += old.yzw * w;
                            state += vec2(s.x, s.y * s.y) * w;
                            total += w;
                        }
                    }
                }
            }
        }
    }
    var value = curr;
    var bent = curr_bent;
    var count = 1.0;
    var fast = about_x;
    var stands = 0.0;
    if total > 0.01 {
        accumulated /= total;
        accumulated_bent /= total;
        state /= total;
        let deviation = sqrt(max(0.0, moments.y - moments.x * moments.x));
        let motion_factor = clamp(1.025 - length(velocity.xy * vec2(f32(p.size.x) / f32(p.size.y), 1.0)) * 128.0, 0.0, 1.0);
        let gamma = mix(0.5, 2.5, motion_factor * motion_factor);
        let inside = abs(accumulated.x - moments.x) < gamma * deviation;
        count = select(max(1.0, motion_factor * accumulated.y), accumulated.y, inside);
        // ReBLUR-style fast-history anti-lag (AO-11): compares the short fast
        // history directly against the main accumulated visibility (`accumulated.x`)
        // with no separate `slow` channel.
        let kept_frames = accumulated.y - 1.0;
        fast = mix(state.x, about_x, FAST_RATE);
        if kept_frames >= ANTILAG_MIN_FRAMES {
            let expected_var = (state.y + VISIBILITY_STEP * VISIBILITY_STEP) * (FAST_RATE / (2.0 - FAST_RATE) + 1.0 / kept_frames);
            let apart = abs(fast - accumulated.x) / sqrt(expected_var);
            let rejected = clamp((apart - ANTILAG_WARNING_SIGMA) / (ANTILAG_ACTION_SIGMA - ANTILAG_WARNING_SIGMA), 0.0, 1.0);
            count = 1.0 + (count - 1.0) * (1.0 - rejected);
            fast = mix(fast, about_x, rejected);
        }
        value = mix(accumulated.x, curr, 1.0 / count);
        bent = mix(accumulated_bent, curr_bent, max(1.0 / count, BENT_LEAST_WEIGHT));
        stands = (count - 1.0) / kept_frames;
    }
    let reference = mix(about_x, accumulated.x, stands);
    let scatter = max(max(0.0, about_base - 2.0 * about_x * reference + reference * reference), s4);
    let variance = mix(state.y, scatter, 1.0 / count);
    keep(q, Kept(value, unit_or_zero(bent), count, linear_depth, fast, sqrt(variance)));
}

@compute @workgroup_size(8, 8)
fn resolve(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tile_origin = vec2<i32>(wid.xy * 8u) - vec2(1, 1);
    let tid = lid.y * 8u + lid.x;
    let t0 = vec2<i32>(i32(tid % 10u), i32(tid / 10u));
    current_tile[tid] = current_at(tile_origin + t0);
    if tid < 36u {
        let idx2 = tid + 64u;
        let t1 = vec2<i32>(i32(idx2 % 10u), i32(idx2 / 10u));
        current_tile[idx2] = current_at(tile_origin + t1);
    }
    workgroupBarrier();
    let row0 = lid.y * 10u + lid.x;
    let row1 = row0 + 10u;
    let row2 = row1 + 10u;
    resolve_samples(
        id,
        current_tile[row1 + 1u],
        vec3(0.0),
        current_tile[row0], current_tile[row0 + 1u], current_tile[row0 + 2u],
        current_tile[row1],                          current_tile[row1 + 2u],
        current_tile[row2], current_tile[row2 + 1u], current_tile[row2 + 2u],
        0u,
    );
}

// Fused XeGTAO spatial denoise + DiligentFX/ReBLUR temporal accumulation:
// 16x8 workgroup (4 SIMD groups) loads a 20x12 tile of packed working words
// (960 B) into LDS, runs bilateral denoise over the inner 18x10 tile (720 B),
// then runs temporal accumulation without writing or re-reading an intermediate
// denoised texture.
@compute @workgroup_size(16, 8)
fn resolve_from_working(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tile_origin = vec2<i32>(i32(wid.x * 16u) - 2, i32(wid.y * 8u) - 2);
    let tid = lid.y * 16u + lid.x;
    if CHECKERBOARD {
        // 10x12 = 120 packed horizontal pairs cover the 20x12 tile in one
        // global load per thread (halving `working` read bandwidth).
        if tid < 120u {
            let px = tid % 10u;
            let py = tid / 10u;
            let max_x = i32(p.size.x) - 1;
            let y = clamp(tile_origin.y + i32(py), 0, i32(p.size.y) - 1);
            let x0 = tile_origin.x + i32(px * 2u);
            let x1 = x0 + 1;
            let dst = py * 20u + px * 2u;
            if x0 >= 0 && x1 <= max_x {
                let pair = textureLoad(current_ao, vec2(x0 >> 1, y), 0).x;
                let bent = textureLoad(current_bent, vec2(x0 >> 1, y), 0).x;
                work_tile[dst] = unpack_checker_side(pair, 0u);
                work_tile[dst + 1u] = unpack_checker_side(pair, 1u);
                bent_tile[dst] = bent_side(pair, bent, 0u);
                bent_tile[dst + 1u] = bent_side(pair, bent, 1u);
            } else {
                let cx0 = clamp(x0, 0, max_x);
                let cx1 = clamp(x1, 0, max_x);
                let p0 = textureLoad(current_ao, vec2(cx0 >> 1, y), 0).x;
                let p1 = textureLoad(current_ao, vec2(cx1 >> 1, y), 0).x;
                let b0 = textureLoad(current_bent, vec2(cx0 >> 1, y), 0).x;
                let b1 = textureLoad(current_bent, vec2(cx1 >> 1, y), 0).x;
                work_tile[dst] = unpack_checker_side(p0, u32(cx0 & 1));
                work_tile[dst + 1u] = unpack_checker_side(p1, u32(cx1 & 1));
                bent_tile[dst] = bent_side(p0, b0, u32(cx0 & 1));
                bent_tile[dst + 1u] = bent_side(p1, b1, u32(cx1 & 1));
            }
        }
        workgroupBarrier();
        // 9x10 = 90 horizontal pixel pairs in the 18x10 inner tile. On every
        // interior pair one pixel is evaluated and the other is unset, so all
        // lanes execute `denoise_eval_at` then `denoise_skip_at` in lockstep.
        if tid < 90u {
            let px = tid % 9u;
            let py = tid / 9u;
            let c0 = (py + 1u) * 20u + (px * 2u + 1u);
            let c1 = c0 + 1u;
            let p0_unset = (work_tile[c0] & WORKING_UNSET) != 0u;
            let c_eval = select(c0, c1, p0_unset);
            let c_other = select(c1, c0, p0_unset);
            var v_eval = Denoised(1.0, vec3(0.0));
            if (work_tile[c_eval] & WORKING_UNSET) != 0u {
                v_eval = denoise_skip_at(c_eval);
            } else {
                v_eval = denoise_eval_at(c_eval);
            }
            var v_other = Denoised(1.0, vec3(0.0));
            if (work_tile[c_other] & WORKING_UNSET) != 0u {
                v_other = denoise_skip_at(c_other);
            } else {
                v_other = denoise_eval_at(c_other);
            }
            let out_idx = py * 18u + px * 2u;
            fused_tile[out_idx] = select(v_eval.visibility, v_other.visibility, p0_unset);
            fused_tile[out_idx + 1u] = select(v_other.visibility, v_eval.visibility, p0_unset);
            let bent_eval = pack_bent(unit_or_zero(v_eval.bent));
            let bent_other = pack_bent(unit_or_zero(v_other.bent));
            fused_bent[out_idx] = select(bent_eval, bent_other, p0_unset);
            fused_bent[out_idx + 1u] = select(bent_other, bent_eval, p0_unset);
        }
    } else {
        let i0 = tid;
        let q0 = tile_origin + vec2<i32>(i32(i0 % 20u), i32(i0 / 20u));
        work_tile[i0] = working_at(q0);
        bent_tile[i0] = bent_at(q0);
        if tid < 112u {
            let i1 = tid + 128u;
            let q1 = tile_origin + vec2<i32>(i32(i1 % 20u), i32(i1 / 20u));
            work_tile[i1] = working_at(q1);
            bent_tile[i1] = bent_at(q1);
        }
        workgroupBarrier();
        if tid < 90u {
            let px = tid % 9u;
            let py = tid / 9u;
            let c0 = (py + 1u) * 20u + (px * 2u + 1u);
            let out_idx = py * 18u + px * 2u;
            let first = denoise_eval_at(c0);
            let second = denoise_eval_at(c0 + 1u);
            fused_tile[out_idx] = first.visibility;
            fused_tile[out_idx + 1u] = second.visibility;
            fused_bent[out_idx] = pack_bent(unit_or_zero(first.bent));
            fused_bent[out_idx + 1u] = pack_bent(unit_or_zero(second.bent));
        }
    }
    workgroupBarrier();
    let row0 = lid.y * 18u + lid.x;
    let row1 = row0 + 18u;
    let row2 = row1 + 18u;
    var checker_mode = 0u;
    if CHECKERBOARD {
        let wc_idx = (lid.y + 2u) * 20u + (lid.x + 2u);
        checker_mode = select(1u, 2u, (work_tile[wc_idx] & WORKING_UNSET) != 0u);
    }
    resolve_samples(
        id,
        fused_tile[row1 + 1u],
        unpack_bent(fused_bent[row1 + 1u]),
        fused_tile[row0], fused_tile[row0 + 1u], fused_tile[row0 + 2u],
        fused_tile[row1],                        fused_tile[row1 + 2u],
        fused_tile[row2], fused_tile[row2 + 1u], fused_tile[row2 + 2u],
        checker_mode,
    );
}
