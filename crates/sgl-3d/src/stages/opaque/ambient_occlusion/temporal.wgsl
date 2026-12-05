// DiligentFX SSAO_ComputeTemporalAccumulation.fx, f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b.
// Apache-2.0; see LICENSE-diligent.txt and ambient_occlusion/README.md.
// Modified: the ReBLUR-style fast-history anti-lag below is SGL3D's own
// (AO-11, D-106, simplified to packed R32Uint in D-156), and the history is
// three targets a half, its visibility the stage's output (D-110).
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
// What the last frame kept of a pixel and what this one keeps (`Kept`), a
// target each for the visibility, the depth and the chart. The visibility
// this frame keeps is the stage's output: no other target repeats it.
@group(0) @binding(4) var previous_visibility: texture_2d<f32>;
@group(0) @binding(5) var previous_depth: texture_2d<f32>;
@group(0) @binding(6) var previous_chart: texture_2d<u32>;
@group(0) @binding(7) var kept_visibility: texture_storage_2d<r32float, write>;
@group(0) @binding(8) var kept_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var kept_chart: texture_storage_2d<r32uint, write>;

// DiligentFX's bilinear footprint and 3x3 variance neighborhood (AR-12).
const REPROJECTION_TAPS: u32 = 4u;
const STATISTIC_TAPS: u32 = 9u;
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

// Packed 32-bit state (`r32uint`): fast (11 bits, [0, 1]), temporal
// deviation (10 bits, [0, 1]), and accumulated frame count (11 bits,
// [0, MAX_HISTORY]). Eliminates the redundant `slow` channel and halves
// state storage from 8 to 4 bytes/pixel.
struct Kept {
    visibility: f32,
    count: f32,
    depth: f32,
    fast: f32,
    deviation: f32,
}
fn pack_state(fast: f32, deviation: f32, count: f32) -> u32 {
    let f = u32(clamp(fast, 0.0, 1.0) * 2047.0 + 0.5);
    let d = u32(clamp(deviation, 0.0, 1.0) * 1023.0 + 0.5);
    let c = u32(clamp(count / MAX_HISTORY, 0.0, 1.0) * 2047.0 + 0.5);
    return f | (d << 11u) | (c << 21u);
}
fn unpack_state(packed: u32) -> vec3<f32> {
    let f = f32(packed & 2047u) / 2047.0;
    let d = f32((packed >> 11u) & 1023u) / 1023.0;
    let c = f32(packed >> 21u) * (MAX_HISTORY / 2047.0);
    return vec3(f, d, c);
}
fn keep(q: vec2<i32>, k: Kept) {
    textureStore(kept_visibility, q, vec4(k.visibility, 0.0, 0.0, 0.0));
    textureStore(kept_depth, q, vec4(k.depth, 0.0, 0.0, 0.0));
    textureStore(kept_chart, q, vec4(pack_state(k.fast, k.deviation, k.count), 0u, 0u, 0u));
}
// What the last frame kept at `q`, where it kept the depth `depth`.
fn kept_at(q: vec2<i32>, depth: f32) -> Kept {
    let s = unpack_state(textureLoad(previous_chart, q, 0).x);
    return Kept(textureLoad(previous_visibility, q, 0).x, s.z, depth, s.x, s.y);
}

fn current_at(q: vec2<i32>) -> f32 {
    return f32(textureLoad(current_ao, clamp(q, vec2(0), vec2<i32>(p.size)-1), 0).x)/255.0;
}

@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.size) { return; }
    let q = vec2<i32>(id.xy);
    let d = textureLoad(depth, q, 0);
    let curr = current_at(q);
    if d <= 0.0 {
        // The sky keeps nothing (AO-2).
        keep(q, Kept(curr, 1.0, 0.0, 0.0, 0.0));
        return;
    }
    var moments = vec2(0.0);
    var slope = vec2(0.0);
    for (var i = 0u; i < STATISTIC_TAPS; i++) {
        let offset = vec2(i32(i / 3u) - 1, i32(i % 3u) - 1);
        let sample = current_at(q + offset);
        moments += vec2(sample, sample * sample);
        slope += sample * vec2<f32>(offset);
    }
    let about = (moments - vec2(curr, curr * curr)) / 8.0;
    moments /= 9.0;
    let linear_depth = p.depth_unpack.x / (d + p.depth_unpack.y);
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(p.size);
    let velocity = textureLoad(motion, q, 0);
    let previous_uv = uv - velocity.xy + p.jitter_delta;
    let position = previous_uv * vec2<f32>(p.size) - 0.5;
    let base = vec2<i32>(floor(position));
    let f = fract(position);
    let weights = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    let offsets = array<vec2<i32>, 4>(vec2(0, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1));
    let expected_depth = linear_depth + velocity.z;
    var total = 0.0;
    var accumulated = vec2(0.0);
    var state = vec2(0.0); // (fast, variance)
    if p.reset == 0u && velocity.w > 0.0 && expected_depth > 0.0 {
        for (var i = 0u; i < REPROJECTION_TAPS; i++) {
            let at = base + offsets[i];
            if all(at >= vec2(0)) && all(at < vec2<i32>(p.size)) {
                let old_depth = textureLoad(previous_depth, at, 0).x;
                if old_depth > 0.0 && abs(1.0 - expected_depth / old_depth) < DEPTH_THRESHOLD {
                    let old = kept_at(at, old_depth);
                    accumulated += vec2(old.visibility, min(old.count + 1.0, MAX_HISTORY)) * weights[i];
                    state += vec2(old.fast, old.deviation * old.deviation) * weights[i];
                    total += weights[i];
                }
            }
        }
    }
    var value = curr;
    var count = 1.0;
    var fast = about.x;
    var stands = 0.0;
    if total > 0.01 {
        accumulated /= total;
        state /= total;
        let deviation = sqrt(max(0.0, moments.y - moments.x * moments.x));
        let motion_factor = clamp(1.025 - length(velocity.xy * vec2(f32(p.size.x) / f32(p.size.y), 1.0)) * 128.0, 0.0, 1.0);
        let gamma = mix(0.5, 2.5, motion_factor * motion_factor);
        let inside = abs(accumulated.x - moments.x) < gamma * deviation;
        count = select(max(1.0, motion_factor * accumulated.y), accumulated.y, inside);
        // ReBLUR-style fast-history anti-lag (AO-11): compares the short fast
        // history directly against the main accumulated visibility (`accumulated.x`)
        // with no separate `slow` channel, saving 8 B/px (40 -> 32 B/px).
        let kept_frames = accumulated.y - 1.0;
        fast = mix(state.x, about.x, FAST_RATE);
        if kept_frames >= ANTILAG_MIN_FRAMES {
            let expected_var = (state.y + VISIBILITY_STEP * VISIBILITY_STEP) * (FAST_RATE / (2.0 - FAST_RATE) + 1.0 / kept_frames);
            let apart = abs(fast - accumulated.x) / sqrt(expected_var);
            let rejected = clamp((apart - ANTILAG_WARNING_SIGMA) / (ANTILAG_ACTION_SIGMA - ANTILAG_WARNING_SIGMA), 0.0, 1.0);
            count = 1.0 + (count - 1.0) * (1.0 - rejected);
            fast = mix(fast, about.x, rejected);
        }
        value = mix(accumulated.x, curr, 1.0 / count);
        stands = (count - 1.0) / kept_frames;
    }
    let reference = mix(about.x, accumulated.x, stands);
    let scatter = max(0.0, about.y - 2.0 * about.x * reference + reference * reference - dot(slope, slope) / 48.0);
    let variance = mix(state.y, scatter, 1.0 / count);
    keep(q, Kept(value, count, linear_depth, fast, sqrt(variance)));
}
