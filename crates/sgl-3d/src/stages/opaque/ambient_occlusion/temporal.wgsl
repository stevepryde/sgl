// DiligentFX SSAO_ComputeTemporalAccumulation.fx, f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b.
// Apache-2.0; see LICENSE-diligent.txt and ambient_occlusion/README.md.
// Modified: the control chart below is SGL3D's own (AO-11, D-106), and the
// history is three targets a half, its visibility the stage's output (D-110).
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
@group(0) @binding(6) var previous_chart: texture_2d<f32>;
@group(0) @binding(7) var kept_visibility: texture_storage_2d<r32float, write>;
@group(0) @binding(8) var kept_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(9) var kept_chart: texture_storage_2d<rgba16float, write>;

// DiligentFX's bilinear footprint and 3x3 variance neighborhood (AR-12).
const REPROJECTION_TAPS: u32 = 4u;
const STATISTIC_TAPS: u32 = 9u;
const MAX_HISTORY: f32 = 16.0;
const DEPTH_THRESHOLD: f32 = 0.01;
// The control chart (AO-11), as screen-space indirect light's (SI-7, D-103).
// The share of the fast history a frame replaces (ReBLUR's fast history,
// Zhdan 2020; an EWMA control chart's lambda, Roberts 1959).
const CHART_FAST_RATE: f32 = 0.5;
// The chart's limits, in standard deviations: its warning limit, where the
// history starts to count for less, and its action limit, where it counts
// for nothing.
const CHART_WARNING_DEVIATIONS: f32 = 2.0;
const CHART_ACTION_DEVIATIONS: f32 = 3.0;
// The kept frames the chart needs before it reads: three hold the two
// differences between frames that a variance between frames takes.
const CHART_LEAST_FRAMES: f32 = 3.0;
// The visibility arrives in 8 bits: no variance is known below one step.
const VISIBILITY_STEP: f32 = 1.0 / 255.0;

// What a frame keeps of a pixel: the accumulated visibility, 0 to 1, and
// the receiver's positive view depth (0 at the sky, which keeps nothing),
// each a whole float in a target of its own, so a reader of the visibility
// loads four bytes and the depth test keeps the depth's 32 bits; and in the
// chart's target, as half floats, the chart's statistics of the eight
// pixels about it, their mean over the last few frames (`fast`) and over
// the accumulated ones (`slow`), one pixel's deviation about the
// accumulated mean, and the frames the visibility counts for.
struct Kept {
    visibility: f32,
    count: f32,
    depth: f32,
    fast: f32,
    slow: f32,
    deviation: f32,
}
fn keep(q: vec2<i32>, k: Kept) {
    textureStore(kept_visibility,q,vec4(k.visibility,0.0,0.0,0.0));
    textureStore(kept_depth,q,vec4(k.depth,0.0,0.0,0.0));
    textureStore(kept_chart,q,vec4(k.fast,k.slow,k.deviation,k.count));
}
// What the last frame kept at `q`, where it kept the depth `depth`.
fn kept_at(q: vec2<i32>, depth: f32) -> Kept {
    let chart = textureLoad(previous_chart,q,0);
    return Kept(textureLoad(previous_visibility,q,0).x,chart.w,depth,chart.x,chart.y,chart.z);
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
        keep(q,Kept(curr,1.0,0.0,0.0,0.0,0.0));
        return;
    }
    var moments = vec2(0.0);
    // The visibility's slope across the pixels about this one, as the sums
    // a least-squares plane takes: each offset is squared six times.
    var slope = vec2(0.0);
    for(var i=0u;i<STATISTIC_TAPS;i++) {
        let offset = vec2(i32(i/3u)-1,i32(i%3u)-1);
        let sample = current_at(q+offset);
        moments += vec2(sample,sample*sample);
        slope += sample*vec2<f32>(offset);
    }
    // The eight pixels about this one, the chart's sample: their mean and
    // their mean square. The pixel's own visibility is left out, so what
    // decides how much its history counts for holds nothing of that history.
    let about = (moments-vec2(curr,curr*curr))/8.0;
    moments /= 9.0;
    let linear_depth = p.depth_unpack.x/(d+p.depth_unpack.y);
    let uv = (vec2<f32>(id.xy)+0.5)/vec2<f32>(p.size);
    let velocity = textureLoad(motion, q, 0);
    let previous_uv = uv-velocity.xy+p.jitter_delta;
    let position = previous_uv*vec2<f32>(p.size)-0.5;
    let base = vec2<i32>(floor(position));
    let f = fract(position);
    let weights = vec4((1.0-f.x)*(1.0-f.y),f.x*(1.0-f.y),(1.0-f.x)*f.y,f.x*f.y);
    let offsets = array<vec2<i32>,4>(vec2(0,0),vec2(1,0),vec2(0,1),vec2(1,1));
    // The geometry's depth motion includes object movement, unlike
    // reconstructing the current world point in the previous camera.
    let expected_depth = linear_depth+velocity.z;
    var total = 0.0;
    // Visibility and count; the chart's fast and slow means and variance.
    var accumulated = vec2(0.0);
    var chart = vec3(0.0);
    if p.reset == 0u && velocity.w > 0.0 && expected_depth > 0.0 {
        for(var i=0u;i<REPROJECTION_TAPS;i++) {
            let at = base+offsets[i];
            if all(at>=vec2(0)) && all(at<vec2<i32>(p.size)) {
                // The depth alone decides whether a tap counts, so a tap
                // it rejects loads nothing else.
                let old_depth = textureLoad(previous_depth,at,0).x;
                if old_depth>0.0 && abs(1.0-expected_depth/old_depth)<DEPTH_THRESHOLD {
                    let old = kept_at(at,old_depth);
                    accumulated += vec2(old.visibility,min(old.count+1.0,MAX_HISTORY))*weights[i];
                    chart += vec3(old.fast,old.slow,old.deviation*old.deviation)*weights[i];
                    total += weights[i];
                }
            }
        }
    }
    // A pixel with no history starts its chart at the frame's own.
    var value = curr;
    var count = 1.0;
    var fast = about.x;
    // The share of the kept frames that still count.
    var stands = 0.0;
    if total>0.01 {
        accumulated /= total;
        chart /= total;
        let deviation = sqrt(max(0.0,moments.y-moments.x*moments.x));
        let motion_factor = clamp(1.025-length(velocity.xy*vec2(f32(p.size.x)/f32(p.size.y),1.0))*128.0,0.0,1.0);
        let gamma = mix(0.5,2.5,motion_factor*motion_factor);
        let inside = abs(accumulated.x-moments.x)<gamma*deviation;
        count = select(max(1.0,motion_factor*accumulated.y),accumulated.y,inside);
        // The chart (AO-11). DiligentFX's gate above reads motion: a pixel
        // at rest keeps its whole count there, so an occluder that came or
        // went beside a still receiver stayed in its history. The fast
        // history, an exponentially weighted mean of the pixels about this
        // one, is read against their accumulated mean as an EWMA control
        // chart reads a process against its target. An EWMA at rate r of
        // values of variance v has variance v * r / (2 - r), and the mean of
        // n of them v / n. The eight pixels pass through one spatial
        // denoise and are not independent, so their mean is taken to vary
        // as one of them does. Within the warning limit the history stands,
        // so a still scene's noise is averaged as before; past the action
        // limit the history counts for nothing, and takes its fast history
        // with it.
        let kept_frames = accumulated.y-1.0;
        fast = mix(chart.x,about.x,CHART_FAST_RATE);
        if kept_frames >= CHART_LEAST_FRAMES {
            let variance = (chart.z+VISIBILITY_STEP*VISIBILITY_STEP)*(CHART_FAST_RATE/(2.0-CHART_FAST_RATE)+1.0/kept_frames);
            let apart = abs(fast-chart.y)/sqrt(variance);
            let rejected = clamp((apart-CHART_WARNING_DEVIATIONS)/(CHART_ACTION_DEVIATIONS-CHART_WARNING_DEVIATIONS),0.0,1.0);
            count = 1.0+(count-1.0)*(1.0-rejected);
            fast = mix(fast,about.x,rejected);
        }
        value = mix(accumulated.x,curr,1.0/count);
        stands = (count-1.0)/kept_frames;
    }
    // The accumulated mean of the pixels about this one, counting the
    // frames the visibility does, and one pixel's squared distance from the
    // mean accumulated before this frame, which is how far the chart
    // expects the next frame's to lie from it; from the frame's own mean
    // where no history stands. Less what the plane through the eight
    // explains of it: a contact shadow's slope is not noise, and counted as
    // noise it hid an occluder's going from the chart where it matters.
    let slow = mix(chart.y,about.x,1.0/count);
    let reference = mix(about.x,chart.y,stands);
    let scatter = max(0.0,about.y-2.0*about.x*reference+reference*reference-dot(slope,slope)/48.0);
    let variance = mix(chart.z,scatter,1.0/count);
    keep(q,Kept(value,count,linear_depth,fast,slow,sqrt(variance)));
}
