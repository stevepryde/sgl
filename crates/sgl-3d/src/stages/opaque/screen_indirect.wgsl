// Screen-space indirect light (the architecture's Screen-space indirect
// light): the opaque stage's six dispatches at half the render size,
// rounded up, each texel's receiver the full-size pixel at its upper left,
// plus full-size post-lighting radiance capture for the next frame.
// Provenance and the port's departures: screen_indirect/README.md.
//
// prefilter_sources: the bounce sources, the lit colour, normal and depth of
// what a march sample stands for past the nearest steps, at half size and
// its mips (CDRIN SSRT3 b38d821 SSRTCS.compute's light and normal pyramids;
// MIT, Copyright (c) 2024 CDRIN, src/LICENSE-ssrt3.txt).
// gather: the visibility-bitmask horizon search (Therrien, Levesque and
// Gilet 2023, arXiv:2301.11376; SSRTCS.compute's CSMain slice loop,
// HorizonSampling and ComputeOccludedBitfield at SSRT_HDRP.cs's shipped
// steps, thickness and sectors) with Bevy 9d12036
// crates/bevy_pbr/src/ssao/ssao.wesl (updateSectors, processSample, the
// slice setup, the Hilbert and R2 noise; MIT, src/LICENSE-bevy.txt) as the
// WGSL model of the same search, at XeGTAO a5b1686's spacing
// (xegtao_kernels.wgsl; MIT, Intel) and step-width-matched mip selection
// (D-153). Its sectors are equal shares of the
// measure GTAO integrates in a slice (Jimenez et al. 2016), so each weighs
// the same and a sample's are counted, within the radius (D-65, D-103); an
// emitter facing away gives none (Godot b130438
// servers/rendering/renderer_rd/shaders/effects/ssil.glsl 214; MIT,
// src/LICENSE-godot.txt).
// temporal: SVGF's accumulation of the gather (Schied et al. 2017, section
// 4.1) by the G-buffer's motion into the last finished frame's, read as the
// kept result is (shading/screen_indirect.wgsl), at most
// SCREEN_INDIRECT_MOST_HISTORY frames (DiligentFX f26cfe5
// SSAO_MAX_HISTORY_LENGTH; Apache-2.0, src/LICENSE-diligent.txt), with a
// fast history (Zhdan 2020, ReBLUR) read against the accumulated one as a
// control chart, which restarts a history the scene has left behind (SI-7,
// D-103).
// filter_near, filter_mid, filter_far: SVGF's edge-avoiding à-trous wavelet
// (section 4.4), three passes 1, 2 and 4 texels apart, guided by depth,
// normal and the mean and deviation the accumulation keeps; the last packs
// the kept result.
struct Params {
    view: mat4x4<f32>,
    size: vec2<u32>,
    half_size: vec2<u32>,
    pixel_size: vec2<f32>,
    ndc_mul: vec2<f32>,
    ndc_add: vec2<f32>,
    jitter_delta: vec2<f32>,
    radius: f32,
    slices: u32,
    noise_index: u32,
    reset: u32,
}
// The most slices a pixel takes, the High level, and the steps a side of
// each (SSRT_HDRP.cs's stepCount), so its loops end whatever the parameters
// say: a pixel walks at most SCREEN_INDIRECT_MOST_SLICES *
// SCREEN_INDIRECT_SIDES * SCREEN_INDIRECT_STEPS = 48 samples (AR-12).
const SCREEN_INDIRECT_MOST_SLICES: u32 = 2u;
const SCREEN_INDIRECT_STEPS: u32 = 12u;
// The two sides of a slice's receiver.
const SCREEN_INDIRECT_SIDES: u32 = 2u;
// The sectors a slice's hemisphere is cut into: SSRTCS.compute's MAX_RAY,
// one bit each of a u32.
const SCREEN_INDIRECT_SECTORS: u32 = 32u;
// How deep in metres a sample's surface is taken to be behind it:
// SSRT_HDRP.cs's default thickness, constant (linearThickness off).
const SCREEN_INDIRECT_THICKNESS: f32 = 1.0;
// The bounce sources' mip levels and the coarsest level a sample reads:
// level 0 reads the full-size targets, levels 1..=SCREEN_INDIRECT_LAST_MIP
// read the bounce sources' SCREEN_INDIRECT_SOURCE_MIPS levels (2x2 through
// 128x128 full-size pixels).
const SCREEN_INDIRECT_SOURCE_MIPS: u32 = 7u;
const SCREEN_INDIRECT_LAST_MIP: u32 = SCREEN_INDIRECT_SOURCE_MIPS;
// The power a slice's sample spacing takes (xegtao_sample_s): XeGTAO's and
// Bevy's 2, which sets the samples densest by the receiver, where a
// surface's solid angle is largest (D-103).
const SCREEN_INDIRECT_SAMPLE_DISTRIBUTION_POWER: f32 = 2.0;
// A sample reads the source mip whose texel width tracks the radial gap to
// the next step (`step_width`), less `STEP_MIP_OFFSET`, so sparse steps read
// area-averaged bounce sources instead of aliasing over single-pixel HDR
// spikes while keeping thin occluders resolved (D-103 / #1029).
const SCREEN_INDIRECT_STEP_MIP_OFFSET: f32 = 1.0;
// Relative depth tolerance when validating reprojected previous-frame lit
// radiance against expected previous view depth: rejects foreground/
// background disocclusions while accommodating sub-pixel jitter on slopes.
const SCREEN_INDIRECT_RADIANCE_DEPTH_TOLERANCE: f32 = 0.05;
// Maximum luminance deviation above a texel's 5x5 same-plane accumulated
// mean allowed into the first à-trous filter pass, suppressing isolated
// single-texel HDR fireflies before the 3-pass wavelet spreads them into
// circular blobs while keeping history_out unbiased.
const SCREEN_INDIRECT_FIREFLY_DEVIATIONS: f32 = 2.0;
// The frames accumulated at most.
const SCREEN_INDIRECT_MOST_HISTORY: f32 = 32.0;
// The view depth ambient occlusion's pyramid gives the sky (view_depth's
// clamp, the largest half float).
const SCREEN_INDIRECT_SKY_DEPTH: f32 = 65504.0;
// The Hilbert curve's tile, texels across: ambient occlusion's table.
const SCREEN_INDIRECT_HILBERT_WIDTH: u32 = 64u;
const PI: f32 = 3.1415926535897932384626433832795;
const HALF_PI: f32 = 1.57079632679489661923;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var depth_pyramid: texture_2d<f32>;
@group(0) @binding(2) var normals: texture_2d<f32>;
@group(0) @binding(3) var lit_color: texture_2d<f32>;
@group(0) @binding(4) var hilbert_lut: texture_2d<u32>;
@group(0) @binding(5) var sources_out0: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(6) var sources_out1: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(7) var sources_out2: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(8) var sources_out3: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(9) var sources: texture_2d<u32>;
// The frame's gather, light in rgb and coverage in a.
@group(0) @binding(10) var gathered_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var gathered: texture_2d<f32>;
@group(0) @binding(12) var motion: texture_2d<f32>;
@group(0) @binding(13) var kept: texture_2d<u32>;
@group(0) @binding(14) var<uniform> kept_view: ScreenIndirectView;
// What the accumulation keeps beside the kept result, texel for texel (the
// kept result holds each texel's receiver and count): the accumulated
// gather, unfiltered, and the neighbourhood's moments (Moments).
@group(0) @binding(15) var history: texture_2d<f32>;
@group(0) @binding(16) var moments: texture_2d<u32>;
@group(0) @binding(17) var history_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(18) var moments_out: texture_storage_2d<rgba32uint, write>;
// What the filter's passes read beside the light: each texel's receiver,
// the mean that guides them and the frames accumulated (Guide).
@group(0) @binding(19) var guide_out: texture_storage_2d<rgba32uint, write>;
@group(0) @binding(20) var guide: texture_2d<u32>;
@group(0) @binding(21) var filter_light: texture_2d<f32>;
@group(0) @binding(22) var filtered_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(23) var kept_out: texture_storage_2d<rgba32uint, write>;
// Full-size packed lit radiance (rgb9e5 in x) and view depth (bitcast f32 in y)
// captured after opaque lighting and reprojected into the next frame's
// pre-lighting bounce sources.
@group(0) @binding(24) var radiance_out: texture_storage_2d<rg32uint, write>;
@group(0) @binding(25) var previous_radiance: texture_2d<u32>;

// Bevy 9d12036 crates/bevy_pbr/src/render/rgb9e5.wesl (MIT,
// src/LICENSE-bevy.txt): EXT_texture_shared_exponent's shared-exponent
// colour, in which the bounce sources hold lit colour.
const RGB9E5_EXP_BIAS: i32 = 15;
const RGB9E5_MANTISSA_BITS: i32 = 9;
const RGB9E5_MANTISSA_VALUES: i32 = 512;
const MAX_RGB9E5: f32 = 65408.0;
fn floor_log2(x: f32) -> i32 {
    return i32((bitcast<u32>(x) & 0x7F800000u) >> 23u) - 127;
}
fn vec3_to_rgb9e5(rgb_in: vec3<f32>) -> u32 {
    let finite = select(vec3(0.0), rgb_in, rgb_in > vec3(0.0));
    let rgb = min(finite, vec3(MAX_RGB9E5));
    let maxrgb = max(rgb.r, max(rgb.g, rgb.b));
    var exp_shared = max(-RGB9E5_EXP_BIAS - 1, floor_log2(maxrgb)) + 1 + RGB9E5_EXP_BIAS;
    var denom = exp2(f32(exp_shared - RGB9E5_EXP_BIAS - RGB9E5_MANTISSA_BITS));
    let maxm = i32(floor(maxrgb / denom + 0.5));
    if maxm == RGB9E5_MANTISSA_VALUES {
        denom *= 2.0;
        exp_shared += 1;
    }
    let n = vec3<u32>(floor(rgb / denom + 0.5));
    return (u32(exp_shared) << 27u) | (n.b << 18u) | (n.g << 9u) | n.r;
}
fn rgb9e5_to_vec3(v: u32) -> vec3<f32> {
    let scale = exp2(f32(i32(v >> 27u) - RGB9E5_EXP_BIAS - RGB9E5_MANTISSA_BITS));
    return vec3(f32(v & 511u), f32((v >> 9u) & 511u), f32((v >> 18u) & 511u)) * scale;
}

// The pyramid's view depth at full-size pixel `q`.
fn receiver_depth(q: vec2<i32>) -> f32 {
    return textureLoad(depth_pyramid, clamp(q, vec2(0), vec2<i32>(p.size) - 1), 0).x;
}
// The point at `uv` and view depth `z` in XeGTAO's view space (x right, y
// up, z forward), the raster jitter undone, as ambient occlusion's position.
fn position(uv: vec2<f32>, z: f32) -> vec3<f32> {
    return vec3((p.ndc_mul * uv + p.ndc_add) * z, z);
}
// A world normal in that view space.
fn view_normal(world: vec3<f32>) -> vec3<f32> {
    let rh = (p.view * vec4(world, 0.0)).xyz;
    return vec3(rh.xy, -rh.z);
}
// The full-size pixel half-size texel `id` stands for.
fn receiver_pixel(id: vec2<u32>) -> vec2<u32> {
    return min(id * 2u, p.size - 1u);
}
// The centre of half-size texel `texel`'s receiver, in UV.
fn receiver_uv(texel: vec2<i32>) -> vec2<f32> {
    return (vec2<f32>(receiver_pixel(vec2<u32>(texel))) + 0.5) * p.pixel_size;
}

// The bounce sources: what a march sample past its nearest steps stands
// for, at half the render size and SCREEN_INDIRECT_SOURCE_MIPS levels, each
// texel made of the four below it, as SSRTCS.compute reads its light and
// normal pyramids at the depth's mip (HorizonSampling, _LightPyramidTexture
// and _NormalPyramidTexture at mipLevelOffset) and Godot b130438 reads a
// mipmapped copy of the frame (ss_effects.cpp
// copy_internal_texture_to_last_frame, ssil.glsl 211). Packed in one
// Rgba32Uint texel, read with one load: the colour shared-exponent, the
// normal octahedral in two signed 16-bit coordinates, the view depth, and
// where in the texel the surface at that depth lies, in two unsigned 16-bit
// coordinates.
//
// The colour is the mean over the texel's area, so a level holds the light
// the frame does; the sky's share of it is black, since the sky is no
// surface a march can reach. The normal and the depth are those of what
// gives the texel its light: the normal the children's mean by luminance,
// and where a bright emitter stands out, the perspective-correct (1/z)
// luminance-weighted centroid and depth of the bright children (>= 0.5 *
// brightest), so an emitter smaller than the texel stays centred and a
// march sample of any sloped plane stays exact on the plane; otherwise
// XeGTAO's filter of the children's depths (xegtao_depth_filter_weights) at
// the texel's centre, which leans to the farthest and never brings a
// plane's texel in front of the plane.
// The texels a source texel is made of (AR-12).
const SCREEN_INDIRECT_SOURCE_CHILDREN: u32 = 4u;
// A child stands out where its luminance is more than this many times the
// dimmest child's, and above SCREEN_INDIRECT_LEAST_EMITTER.
const SCREEN_INDIRECT_EMITTER_CONTRAST: f32 = 2.0;
const SCREEN_INDIRECT_LEAST_EMITTER: f32 = 1e-4;
struct Source {
    color: vec3<f32>,
    // SCREEN_INDIRECT_SKY_DEPTH where every pixel the texel covers is sky.
    depth: f32,
    normal: vec3<f32>,
    // Where in the texel the surface at `depth` lies, each coordinate in
    // [0, 1].
    at: vec2<f32>,
}
// A texel with no surface in it.
fn sky_source() -> Source {
    return Source(vec3(0.0), SCREEN_INDIRECT_SKY_DEPTH, vec3(0.0, 0.0, -1.0), vec2(0.5));
}
fn pack_source(source: Source) -> vec4<u32> {
    return vec4(vec3_to_rgb9e5(source.color), pack2x16snorm(gbuffer_octahedral_encode(source.normal)), bitcast<u32>(source.depth), pack2x16unorm(source.at));
}
fn unpack_source(packed: vec4<u32>) -> Source {
    return Source(rgb9e5_to_vec3(packed.x), bitcast<f32>(packed.z), gbuffer_octahedral_decode(unpack2x16snorm(packed.y)), unpack2x16unorm(packed.w));
}
// Captures this frame's lit colour (shared-exponent RGB9E5) and view depth
// after opaque lighting so the next frame can gather same-frame SSIL before
// its lighting pass (as Godot SSIL, SSRT3 and Wicked SSGI read last frame's
// colour against current depth/normals).
@compute @workgroup_size(8, 8)
fn capture_radiance(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.size) {
        return;
    }
    let q = vec2<i32>(id.xy);
    let z = textureLoad(depth_pyramid, q, 0).x;
    if z >= SCREEN_INDIRECT_SKY_DEPTH {
        textureStore(radiance_out, q, vec4(0u, bitcast<u32>(SCREEN_INDIRECT_SKY_DEPTH), 0u, 0u));
        return;
    }
    let color = textureLoad(lit_color, q, 0).rgb;
    textureStore(radiance_out, q, vec4(vec3_to_rgb9e5(color), bitcast<u32>(z), 0u, 0u));
}

// Reprojects the previous finished frame's captured lit radiance onto
// full-size pixel `q` at current view depth `z` via the G-buffer's motion,
// using a depth-validated 2x2 bilinear footprint so sub-pixel TAA jitter or
// motion across thin emitters never flickers them to black, returning zero
// where the surface was off-screen or disoccluded.
fn reprojected_color(q: vec2<i32>, z: f32) -> vec3<f32> {
    let vel = textureLoad(motion, q, 0);
    let expected_depth = z + vel.z;
    let prev_uv = (vec2<f32>(q) + 0.5) * p.pixel_size - vel.xy + p.jitter_delta;
    if vel.w <= 0.0 || expected_depth <= 0.0 || any(prev_uv < vec2(0.0)) || any(prev_uv > vec2(1.0)) {
        return vec3(0.0);
    }
    let last = vec2<i32>(p.size) - 1;
    let tolerance = SCREEN_INDIRECT_RADIANCE_DEPTH_TOLERANCE * expected_depth;
    let pos = prev_uv * vec2<f32>(p.size) - 0.5;
    let base = vec2<i32>(floor(pos));
    let f = pos - floor(pos);
    if all(f == vec2(0.0)) {
        let prev = textureLoad(previous_radiance, clamp(base, vec2(0), last), 0);
        let prev_z = bitcast<f32>(prev.y);
        if prev_z >= SCREEN_INDIRECT_SKY_DEPTH || abs(prev_z - expected_depth) > tolerance {
            return vec3(0.0);
        }
        return rgb9e5_to_vec3(prev.x);
    }
    let weights = vec4((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
    var color = vec3(0.0);
    var weight = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let w = weights[i];
        if w <= 0.0 {
            continue;
        }
        let tap = clamp(base + vec2(i32(i & 1u), i32(i >> 1u)), vec2(0), last);
        let prev = textureLoad(previous_radiance, tap, 0);
        let prev_z = bitcast<f32>(prev.y);
        if prev_z < SCREEN_INDIRECT_SKY_DEPTH && abs(prev_z - expected_depth) <= tolerance {
            color += w * rgb9e5_to_vec3(prev.x);
            weight += w;
        }
    }
    if weight <= 0.0 {
        return vec3(0.0);
    }
    return color / weight;
}

// The source of full-size pixel `q`.
fn pixel_source(q: vec2<i32>) -> Source {
    let at = clamp(q, vec2(0), vec2<i32>(p.size) - 1);
    let z = textureLoad(depth_pyramid, at, 0).x;
    if z >= SCREEN_INDIRECT_SKY_DEPTH {
        return sky_source();
    }
    return Source(reprojected_color(at, z), z, view_normal(gbuffer_base_normal(textureLoad(normals, at, 0))), vec2(0.5));
}
// The source texel made of `children`: its upper left, upper right, lower
// left and lower right quarters.
fn merge_sources(children: array<Source, 4>) -> Source {
    var color = vec3(0.0);
    var lit_normal = vec3(0.0);
    var mean_normal = vec3(0.0);
    var depths = vec4(0.0);
    var surfaces = vec4(0.0);
    var lights = vec4(0.0);
    var farthest = 0.0;
    var brightest = -1.0;
    var dimmest = 3.4e38;
    for (var i = 0u; i < SCREEN_INDIRECT_SOURCE_CHILDREN; i++) {
        let child = children[i];
        if child.depth >= SCREEN_INDIRECT_SKY_DEPTH {
            continue;
        }
        let light = luminance(child.color);
        color += child.color;
        lit_normal += light * child.normal;
        mean_normal += child.normal;
        depths[i] = child.depth;
        surfaces[i] = 1.0;
        lights[i] = light;
        farthest = max(farthest, child.depth);
        brightest = max(brightest, light);
        dimmest = min(dimmest, light);
    }
    if farthest <= 0.0 {
        return sky_source();
    }
    var normal = lit_normal;
    if dot(normal, normal) <= 0.0 {
        normal = mean_normal;
    }
    normal = select(normalize(normal), vec3(0.0, 0.0, -1.0), dot(normal, normal) <= 0.0);
    var depth = farthest;
    var at = vec2(0.5);
    if brightest > SCREEN_INDIRECT_EMITTER_CONTRAST * dimmest && brightest > SCREEN_INDIRECT_LEAST_EMITTER {
        // Perspective-correct centroid over bright emitter children so symmetric
        // emitters center accurately while any sloped plane's (at, 1/z) remains
        // exact on the plane.
        let threshold = 0.5 * brightest;
        var lit_weight = 0.0;
        var lit_at = vec2(0.0);
        var lit_inv_z = 0.0;
        for (var i = 0u; i < SCREEN_INDIRECT_SOURCE_CHILDREN; i++) {
            if surfaces[i] > 0.0 && lights[i] >= threshold {
                let w = lights[i];
                let child_at = (vec2(f32(i & 1u), f32(i >> 1u)) + children[i].at) * 0.5;
                lit_weight += w;
                lit_at += w * child_at;
                lit_inv_z += w / depths[i];
            }
        }
        if lit_weight > 0.0 && lit_inv_z > 0.0 {
            at = lit_at / lit_weight;
            depth = lit_weight / lit_inv_z;
        }
    } else {
        let weights = surfaces * xegtao_depth_filter_weights(depths, farthest, p.radius);
        depth = dot(weights, depths) / dot(weights, vec4(1.0));
    }
    return Source(color * 0.25, depth, normal, at);
}
var<workgroup> source_tile: array<array<Source, 8>, 8>;
fn merge_tile(at: vec2<u32>, stride: u32) -> Source {
    return merge_sources(array(source_tile[at.x][at.y], source_tile[at.x + stride][at.y], source_tile[at.x][at.y + stride], source_tile[at.x + stride][at.y + stride]));
}
// Each 8x8 group builds an 8x8 tile of level 0 from the full-size targets
// and its 4x4, 2x2 and 1x1 above it, through workgroup memory, as XeGTAO's
// depth prefilter builds its mips.
@compute @workgroup_size(8, 8)
fn prefilter_sources(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let q = vec2<i32>(id.xy * 2u);
    var source = merge_sources(array(pixel_source(q), pixel_source(q + vec2(1, 0)), pixel_source(q + vec2(0, 1)), pixel_source(q + vec2(1, 1))));
    if all(id.xy < textureDimensions(sources_out0)) {
        textureStore(sources_out0, id.xy, pack_source(source));
    }
    source_tile[local.x][local.y] = source;
    workgroupBarrier();
    if all(local.xy % vec2(2u) == vec2(0u)) {
        source = merge_tile(local.xy, 1u);
        if all(id.xy / 2u < textureDimensions(sources_out1)) {
            textureStore(sources_out1, id.xy / 2u, pack_source(source));
        }
    }
    workgroupBarrier();
    if all(local.xy % vec2(2u) == vec2(0u)) {
        source_tile[local.x][local.y] = source;
    }
    workgroupBarrier();
    if all(local.xy % vec2(4u) == vec2(0u)) {
        source = merge_tile(local.xy, 2u);
        if all(id.xy / 4u < textureDimensions(sources_out2)) {
            textureStore(sources_out2, id.xy / 4u, pack_source(source));
        }
    }
    workgroupBarrier();
    if all(local.xy % vec2(4u) == vec2(0u)) {
        source_tile[local.x][local.y] = source;
    }
    workgroupBarrier();
    if all(local.xy == vec2(0u)) {
        source = merge_tile(local.xy, 4u);
        if all(id.xy / 8u < textureDimensions(sources_out3)) {
            textureStore(sources_out3, id.xy / 8u, pack_source(source));
        }
    }
}
fn coarse_child(q: vec2<i32>, last: vec2<i32>) -> Source {
    return unpack_source(textureLoad(sources, clamp(q, vec2(0), last), 0));
}
// Builds levels 4, 5 and 6 (32x32, 64x64 and 128x128 full-size pixels) from
// level 3 (bound at `sources`) through the same workgroup reduction.
@compute @workgroup_size(8, 8)
fn prefilter_sources_coarse(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    let last = vec2<i32>(textureDimensions(sources)) - 1;
    let q = vec2<i32>(id.xy * 2u);
    var source = merge_sources(array(
        coarse_child(q, last),
        coarse_child(q + vec2(1, 0), last),
        coarse_child(q + vec2(0, 1), last),
        coarse_child(q + vec2(1, 1), last),
    ));
    if all(id.xy < textureDimensions(sources_out0)) {
        textureStore(sources_out0, id.xy, pack_source(source));
    }
    source_tile[local.x][local.y] = source;
    workgroupBarrier();
    if all(local.xy % vec2(2u) == vec2(0u)) {
        source = merge_tile(local.xy, 1u);
        if all(id.xy / 2u < textureDimensions(sources_out1)) {
            textureStore(sources_out1, id.xy / 2u, pack_source(source));
        }
    }
    workgroupBarrier();
    if all(local.xy % vec2(2u) == vec2(0u)) {
        source_tile[local.x][local.y] = source;
    }
    workgroupBarrier();
    if all(local.xy % vec2(4u) == vec2(0u)) {
        source = merge_tile(local.xy, 2u);
        if all(id.xy / 4u < textureDimensions(sources_out2)) {
            textureStore(sources_out2, id.xy / 4u, pack_source(source));
        }
    }
}

// What a march sample `uv` stands for at level `mip`: its view-space point,
// where its depth was read (`Source.at`, not `uv` at that depth, so a
// plane's samples lie on the plane whatever its slope), and what the gather
// needs to read its light and normal only if the sample uncovers a sector.
struct SampleHit {
    position: vec3<f32>,
    depth: f32,
    // Full-size pixel at level 0; packed bounce source past it.
    pixel: vec2<i32>,
    packed: vec4<u32>,
}
fn sample_hit(uv: vec2<f32>, mip: u32) -> SampleHit {
    if mip == 0u {
        let q = clamp(vec2<i32>(uv * vec2<f32>(p.size)), vec2(0), vec2<i32>(p.size) - 1);
        let z = textureLoad(depth_pyramid, q, 0).x;
        return SampleHit(position((vec2<f32>(q) + 0.5) * p.pixel_size, z), z, q, vec4(0u));
    }
    let level = mip - 1u;
    // The texture owns every level's size (screen_indirect.rs Targets).
    let size = textureDimensions(sources, level);
    let across = f32(2u << level);
    let texel = clamp(vec2<i32>(uv * vec2<f32>(p.size) / across), vec2(0), vec2<i32>(size) - 1);
    let packed = textureLoad(sources, texel, i32(level));
    let z = bitcast<f32>(packed.z);
    let at = unpack2x16unorm(packed.w);
    return SampleHit(position((vec2<f32>(texel) + at) * across * p.pixel_size, z), z, vec2(0), packed);
}
fn sample_color(hit: SampleHit, mip: u32) -> vec3<f32> {
    if hit.depth >= SCREEN_INDIRECT_SKY_DEPTH {
        return vec3(0.0);
    }
    if mip == 0u {
        return reprojected_color(hit.pixel, hit.depth);
    }
    return rgb9e5_to_vec3(hit.packed.x);
}
fn sample_normal(hit: SampleHit, mip: u32) -> vec3<f32> {
    if mip == 0u {
        return view_normal(gbuffer_base_normal(textureLoad(normals, hit.pixel, 0)));
    }
    return gbuffer_octahedral_decode(unpack2x16snorm(hit.packed.y));
}

// A slice of a receiver's hemisphere: the half plane pair through its view
// vector at screen angle `phi` (Jimenez et al. 2016; XeGTAO.hlsli's slice
// setup, as ambient occlusion's). In it a direction is the angle alpha from
// the receiver's normal projected into the slice, and what GTAO integrates
// over the slice is `projected_length` times the integral of cos(alpha) *
// |sin(alpha + gamma)| over alpha in [-PI / 2, PI / 2], gamma the projected
// normal's signed angle from the view vector: `total`, gamma * sin(gamma) +
// cos(gamma). Over phi the mean of `projected_length * total` is 1, the
// cosine-weighted hemisphere over PI.
struct Slice {
    // A pixel's step along the slice, in UV (y down).
    omega: vec2<f32>,
    projected_length: f32,
    gamma: f32,
    sin_gamma: f32,
    total: f32,
    // Precomputed antiderivative constants for slice_measure_below:
    // lowest = F(-PI/2), turn = F(-PI/2) - 2*F(-gamma), inv_total = 1/total.
    lowest: f32,
    turn: f32,
    inv_total: f32,
}
fn slice_angles(gamma: f32) -> Slice {
    let s = sin(gamma);
    let c = cos(gamma);
    let total = gamma * s + c;
    let lowest = 0.25 * (-PI * s + c);
    let turn = 0.25 * ((4.0 * gamma - PI) * s + 3.0 * c);
    return Slice(vec2(0.0), 1.0, gamma, s, total, lowest, turn, 1.0 / total);
}
fn slice_of(view_vec: vec3<f32>, normal: vec3<f32>, phi: f32) -> Slice {
    let direction = vec3(cos(phi), sin(phi), 0.0);
    let ortho = direction - dot(direction, view_vec) * view_vec;
    let axis = normalize(cross(ortho, view_vec));
    let projected = normal - axis * dot(normal, axis);
    let projected_length = length(projected);
    // A normal across the slice projects to nothing and weighs nothing;
    // kept finite, as the accumulated light would keep a NaN.
    let cos_norm = clamp(dot(projected, view_vec) / max(projected_length, 1e-6), 0.0, 1.0);
    var slice = slice_angles(sign(dot(ortho, projected)) * acos(cos_norm));
    slice.omega = vec2(direction.x, -direction.y) * p.pixel_size;
    slice.projected_length = projected_length;
    return slice;
}
// An antiderivative of cos(alpha) * sin(alpha + gamma): XeGTAO's arcs
// (XeGTAO.hlsli, the iarc terms) before their limits are put in.
fn slice_antiderivative(alpha: f32, slice: Slice) -> f32 {
    return 0.25 * (2.0 * alpha * slice.sin_gamma - cos(2.0 * alpha + slice.gamma));
}
// The slice's measure below `alpha`: the integral of cos(t) * |sin(t +
// gamma)| from -PI / 2 to `alpha`, which rises from 0 to `slice.total`. The
// sine turns at t = -gamma, the view vector.
fn slice_measure_below(alpha: f32, slice: Slice) -> f32 {
    let here = slice_antiderivative(alpha, slice);
    if alpha <= -slice.gamma {
        return slice.lowest - here;
    }
    return slice.turn + here;
}
// The in-slice angles, from the receiver's `normal` projected into the
// slice toward +omega, of a sample `delta` from the receiver and of its
// surface SCREEN_INDIRECT_THICKNESS behind it, kept within the hemisphere;
// `toward` is 1 for a sample on the slice's +omega side and -1 on the other.
// Each is the direction's angle from the view vector less the projected
// normal's, as Bevy's and XeGTAO's horizons are, measured in the sample's
// own slice, the plane through the view vector and the sample: a sample
// stands where its depth was read (sample_hit), off the line the march
// steps along, and measured in the march's slice a surface in the receiver's
// tangent plane off that line would rise above the horizon or sink below
// it. In its own it lies on it, whatever the plane's slope. An angle from
// the view vector lies in [0, PI] on the sample's side, so what lies behind
// a sample never turns up on the receiver's other side.
fn slice_alphas(view_vec: vec3<f32>, normal: vec3<f32>, normal_dot_v: f32, delta: vec3<f32>, toward: f32) -> vec2<f32> {
    let along = dot(delta, view_vec);
    let out = delta - view_vec * along;
    let across = length(out);
    // The projected normal's angle from the view vector toward the sample,
    // within a right angle as slice_of's is. Guard (0, 0) against back-facing
    // or grazing receivers whose normal is orthogonal to `out`.
    let numer = dot(normal, out);
    let denom = normal_dot_v * across;
    let gamma = select(clamp(atan2(numer, denom), -HALF_PI, HALF_PI), 0.0, numer == 0.0 && denom == 0.0);
    let horizons = vec2(atan2(across, along), atan2(across, along - SCREEN_INDIRECT_THICKNESS));
    return toward * clamp(horizons - vec2(gamma), vec2(-HALF_PI), vec2(HALF_PI));
}
// The sectors of a slice between the in-slice angles `alphas`, one bit
// each. A sector is 1 / SCREEN_INDIRECT_SECTORS of the slice's measure, so
// every sector weighs the same; sector k is covered where the point (k + 1
// - `rounding`) / SCREEN_INDIRECT_SECTORS of the measure lies between the
// two, so with `rounding` uniform in [0, 1) the sectors covered are, on
// average, exactly the measure between them, however narrow, and those of
// several samples that of their union.
fn slice_sectors(alphas: vec2<f32>, slice: Slice, rounding: f32) -> u32 {
    let low = slice_measure_below(min(alphas.x, alphas.y), slice);
    let high = slice_measure_below(max(alphas.x, alphas.y), slice);
    let shares = clamp(vec2(low, high) * slice.inv_total, vec2(0.0), vec2(1.0));
    let bounds = min(vec2<u32>(shares * f32(SCREEN_INDIRECT_SECTORS) + rounding), vec2(SCREEN_INDIRECT_SECTORS));
    if bounds.y <= bounds.x {
        return 0u;
    }
    return insertBits(0u, 0xFFFFFFFFu, bounds.x, bounds.y - bounds.x);
}
// The rounding a texel's slices take (slice_sectors): a third dimension
// beside the two xegtao_noise gives its Hilbert index, by the golden ratio.
fn rounding_noise(hilbert_index: u32, frame: u32) -> f32 {
    return fract(0.5 + f32(hilbert_index + 288u * (frame % 64u)) * 0.6180339887498948482);
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.half_size) {
        return;
    }
    let texel = vec2<i32>(id.xy);
    let pixel = receiver_pixel(id.xy);
    let q = vec2<i32>(pixel);
    let z = receiver_depth(q);
    // The sky receives nothing.
    if z >= SCREEN_INDIRECT_SKY_DEPTH {
        textureStore(gathered_out, texel, vec4(0.0));
        return;
    }
    let uv = (vec2<f32>(pixel) + 0.5) * p.pixel_size;
    let center = position(uv, z);
    let view_vec = normalize(-center);
    let normal = view_normal(gbuffer_base_normal(textureLoad(normals, q, 0)));
    let normal_dot_v = max(dot(normal, view_vec), 0.0);
    let radius_sq = p.radius * p.radius;
    let hilbert_index = textureLoad(hilbert_lut, id.xy % vec2(SCREEN_INDIRECT_HILBERT_WIDTH), 0).x;
    let local_noise = xegtao_noise(hilbert_index, p.noise_index);
    let local_rounding = rounding_noise(hilbert_index, p.noise_index);
    let slices = min(p.slices, SCREEN_INDIRECT_MOST_SLICES);
    // The radius at the receiver's depth in full-size pixels, projected
    // whole, as Bevy's and XeGTAO's are, so the search spans the reach that
    // cuts its samples; SSRT_HDRP.cs's _HalfProjScale halves it, and its
    // search spans half its radius across the view (D-65).
    let radius_pixels = p.radius / (z * p.ndc_mul.x * p.pixel_size.x);
    // Light in rgb and coverage in a.
    var sum = vec4(0.0);
    for (var index = 0u; index < slices; index++) {
        let slice = slice_of(view_vec, normal, (f32(index) + local_noise.x) * PI / f32(slices));
        // What each sector of the slice weighs.
        let sector = slice.projected_length * slice.total / f32(SCREEN_INDIRECT_SECTORS);
        // The slice's spacing noise, shared by its steps (SSRT3's
        // initialRayStep), so its samples stay in order outward, and its
        // rounding, each advanced by the golden ratio a slice.
        let jitter = fract(local_noise.y + f32(index) * 0.6180339887498948482);
        let rounding = fract(local_rounding + f32(index) * 0.6180339887498948482);
        var bitmask = 0u;
        for (var side = 0u; side < SCREEN_INDIRECT_SIDES; side++) {
            // Bevy's sampling_direction: -1 toward +omega, 1 toward -omega.
            let sampling_direction = select(1.0, -1.0, side == 0u);
            for (var step = 0u; step < SCREEN_INDIRECT_STEPS; step++) {
                let offset = xegtao_sample_s(step, SCREEN_INDIRECT_STEPS, jitter, SCREEN_INDIRECT_SAMPLE_DISTRIBUTION_POWER, radius_pixels) * radius_pixels;
                let sample_uv = uv - slice.omega * offset * sampling_direction;
                // A sample off screen ends its side.
                if any(sample_uv <= vec2(0.0)) || any(sample_uv >= vec2(1.0)) {
                    break;
                }
                // Step-width-matched mip selection: tracks the radial gap to
                // the next step so sparse steps read prefiltered bounce sources
                // instead of aliasing over single-pixel HDR spikes.
                let step_width = (2.0 * (f32(step) + jitter) + 1.0) / f32(SCREEN_INDIRECT_STEPS * SCREEN_INDIRECT_STEPS) * radius_pixels;
                let mip = u32(clamp(log2(max(step_width, 1.0)) - SCREEN_INDIRECT_STEP_MIP_OFFSET, 0.0, f32(SCREEN_INDIRECT_LAST_MIP)));
                let hit = sample_hit(sample_uv, mip);
                if hit.depth >= SCREEN_INDIRECT_SKY_DEPTH {
                    continue;
                }
                let delta = hit.position - center;
                let distance_sq = dot(delta, delta);
                // Beyond the radius a sample covers nothing (D-65).
                if distance_sq > radius_sq || distance_sq <= 0.0 {
                    continue;
                }
                // The sample's surface from its front to
                // SCREEN_INDIRECT_THICKNESS behind it.
                let alphas = slice_alphas(view_vec, normal, normal_dot_v, delta, -sampling_direction);
                let newly = slice_sectors(alphas, slice, rounding) & ~bitmask;
                if newly == 0u {
                    continue;
                }
                bitmask |= newly;
                let source_color = sample_color(hit, mip);
                let source_normal = sample_normal(hit, mip);
                let facing = smoothstep(0.0, 0.1, -dot(source_normal, delta * inverseSqrt(distance_sq)));
                sum += f32(countOneBits(newly)) * sector * vec4(facing * source_color, 1.0);
            }
        }
    }
    // One slice may cover more than the hemisphere's measure, as much as
    // another covers less: the mean over slices is exact, so coverage is not
    // cut here (the kept result's coverage is, where it is packed). Clamp
    // radiance to finite binary16 range so extreme HDR emitters never store
    // +Inf into Rgba16Float and poison temporal variance with Inf - Inf.
    let mean_gather = sum / f32(slices);
    textureStore(gathered_out, texel, vec4(min(mean_gather.rgb, vec3(MAX_RGB9E5)), mean_gather.a));
}

// How alike two receivers are, for the neighbourhood's statistics and the
// filter: the first's distance from the second's tangent plane, over its
// view depth, against Bevy's pixel_dissimilar threshold
// (SCREEN_INDIRECT_PLANE_DISTANCE), which neither a silhouette nor a step
// passes and a plane does whatever its slope, and SVGF's normal weight
// (Schied et al. 2017, equation 4, sigma_n 128), which a crease does not.
struct Receiver {
    position: vec3<f32>,
    normal: vec3<f32>,
}
// The receiver of half-size texel `texel`, from its view-space normal and
// view depth packed in `packed`.
fn receiver_at(texel: vec2<i32>, packed: vec4<f32>) -> Receiver {
    return Receiver(position(receiver_uv(texel), packed.w), packed.xyz);
}
fn alike(center: Receiver, other: Receiver) -> f32 {
    let ndotn = dot(center.normal, other.normal);
    // 0.85^128 is under 1e-9: creases and opposing normals skip the plane
    // test and exp altogether.
    if ndotn <= 0.85 {
        return 0.0;
    }
    var n = ndotn * ndotn;
    n *= n;
    n *= n;
    n *= n;
    n *= n;
    n *= n;
    n *= n;
    let plane = abs(dot(center.normal, other.position - center.position));
    return exp(-plane / (SCREEN_INDIRECT_PLANE_DISTANCE * center.position.z + 1e-5)) * n;
}
// The luminance of a light and its coverage: what the moments are kept of.
fn pair(value: vec4<f32>) -> vec2<f32> {
    return vec2(luminance(value.rgb), value.a);
}

// The moments kept beside the accumulation, of the luminance and the
// coverage of the gathers about the receiver. Of its neighbourhood, the 5x5
// texels alike it: their mean over the accumulated frames (`mean`) and one
// gather's variance about that mean (`variance`), kept as its deviation. Of
// its surroundings, the 5x5 blocks alike it: their mean over the last few
// frames, the fast history (`fast`), and over the accumulated frames
// (`slow`), which the chart reads against each other. Four pairs of half
// floats.
struct Moments {
    mean: vec2<f32>,
    variance: vec2<f32>,
    fast: vec2<f32>,
    slow: vec2<f32>,
}
fn pack_moments(m: Moments) -> vec4<u32> {
    return vec4(pack2x16float(m.mean), pack2x16float(sqrt(m.variance)), pack2x16float(m.fast), pack2x16float(m.slow));
}
fn unpack_moments(packed: vec4<u32>) -> Moments {
    let deviation = unpack2x16float(packed.y);
    return Moments(unpack2x16float(packed.x), deviation * deviation, unpack2x16float(packed.z), unpack2x16float(packed.w));
}
// What the filter reads of a texel beside its light, in one load: its
// receiver (the view depth whole; the normal octahedral in two 12-bit
// coordinates), the frames accumulated, to a fifteenth, in 8 bits beside
// the normal, and of its neighbourhood's luminance and coverage the
// accumulated mean that guides the filter and the accumulated value's
// deviation, as pairs of half floats.
struct Guide {
    // The receiver's view-space normal and view depth.
    receiver: vec4<f32>,
    count: f32,
    mean: vec2<f32>,
    deviation: vec2<f32>,
}
// The frames a count's 8 bits hold a step of: SCREEN_INDIRECT_MOST_HISTORY
// times it fits them.
const SCREEN_INDIRECT_COUNT_STEPS: f32 = 255.0 / SCREEN_INDIRECT_MOST_HISTORY;
fn pack_guide(g: Guide) -> vec4<u32> {
    let normal = vec2<u32>(clamp(gbuffer_octahedral_encode(g.receiver.xyz) * 0.5 + 0.5, vec2(0.0), vec2(1.0)) * 4095.0 + 0.5);
    let count = u32(clamp(g.count, 0.0, SCREEN_INDIRECT_MOST_HISTORY) * SCREEN_INDIRECT_COUNT_STEPS + 0.5);
    return vec4(bitcast<u32>(g.receiver.w), normal.x | (normal.y << 12u) | (count << 24u), pack2x16float(g.mean), pack2x16float(g.deviation));
}
fn unpack_guide(packed: vec4<u32>) -> Guide {
    let normal = vec2<f32>(vec2(packed.y, packed.y >> 12u) & vec2(4095u)) / 4095.0 * 2.0 - 1.0;
    return Guide(vec4(gbuffer_octahedral_decode(normal), bitcast<f32>(packed.x)), f32(packed.y >> 24u) / SCREEN_INDIRECT_COUNT_STEPS, unpack2x16float(packed.z), unpack2x16float(packed.w));
}

// The group's texels and the four about it each way, the tile: what every
// texel of the group takes its statistics over, in blocks of 2x2 texels,
// one for each of the group's 64 invocations to load (AR-12).
const SCREEN_INDIRECT_GROUP: u32 = 8u;
const SCREEN_INDIRECT_APRON: u32 = 4u;
const SCREEN_INDIRECT_TILE: u32 = 16u;
const SCREEN_INDIRECT_BLOCK: u32 = 2u;
const SCREEN_INDIRECT_BLOCK_TEXELS: u32 = 4u;
// The texels across a neighbourhood, SVGF's 5x5 statistics, and the blocks
// across a receiver's surroundings (5x5 blocks of 2x2 texels).
const SCREEN_INDIRECT_NEIGHBOURHOOD: u32 = 5u;
// The share of the fast history a frame's neighbourhood replaces (Zhdan
// 2020, ReBLUR's fast history; a control chart's lambda). Of the rates, a
// half sets a change furthest past the chart's noise in its first three
// frames, which is when a history of SCREEN_INDIRECT_MOST_HISTORY frames
// must let go (D-103).
const SCREEN_INDIRECT_FAST_RATE: f32 = 0.5;
// The control limits of the fast history about the accumulated mean, in
// standard deviations: a control chart's warning limit, where the history
// starts to count for less, and its action limit, where it counts for
// nothing (SI-7).
const SCREEN_INDIRECT_WARNING_DEVIATIONS: f32 = 2.0;
const SCREEN_INDIRECT_ACTION_DEVIATIONS: f32 = 3.0;
// A half float's step, as a share of what it holds: two means that far
// apart are the same mean.
const SCREEN_INDIRECT_HALF_STEP: f32 = 0.001;
// Luminance and coverage of each tile texel (halving workgroup storage and
// computing luminance once per texel instead of per tap).
var<workgroup> tile_pairs: array<vec2<f32>, 256>;
var<workgroup> tile_receivers: array<vec4<f32>, 256>;
// Each block's first receiver and, of its texels alike that one, the sum
// of their gathers' luminance and coverage (xy), their number (z) and the
// sum of their weights' squares (w).
var<workgroup> block_receivers: array<Receiver, 64>;
var<workgroup> block_sums: array<vec4<f32>, 64>;

// How far the fast history `quick`, a mean worth `samples` gathers, lies
// from the accumulated mean `slow`, about which one gather's variance is
// `variance`, in standard deviations. A gather is a sum of sectors found or
// missed, a count, whose variance goes with its mean. Below the mean the
// deviation over the standard deviation says how rare a run of misses is
// (the chance of no find where n are expected is exp(-n), a normal tail's
// at root n deviations); above it, where a few bright finds of a small
// emitter set the fast history far out, that ratio overstates it and the
// root of the Poisson deviance does not. The lesser of the two is taken,
// which they are on those sides.
fn chart_deviations(quick_in: vec2<f32>, slow_in: vec2<f32>, variance: vec2<f32>, samples: f32) -> vec2<f32> {
    let quick = max(quick_in, vec2(0.0));
    let slow = max(slow_in, vec2(0.0));
    let step = SCREEN_INDIRECT_HALF_STEP * max(quick, slow) + 1e-6;
    let a = quick + step;
    let b = slow + step;
    let deviance = 2.0 * b * (a * log(a / b) - a + b);
    return sqrt(samples * max(min(deviance, (a - b) * (a - b)), vec2(0.0)) / (variance + step * step));
}

// The accumulation (SI-3 to SI-5, SI-7). Each texel's gather joins what the
// last finished frame accumulated where its surface was then, at most
// SCREEN_INDIRECT_MOST_HISTORY frames of it, as SVGF's does (Schied et al.
// 2017, section 4.1).
//
// One texel's gather of one frame is a few sectors of one or two slices: a
// small emitter or a thin occluder is found by one frame in many, so neither
// that gather nor the frame's neighbourhood says whether the scene changed.
// The mean of the receiver's surroundings over the last few frames does:
// the fast history, an exponentially weighted mean at
// SCREEN_INDIRECT_FAST_RATE of the gathers of the 5x5 blocks alike the
// receiver, about a hundred texels (ReBLUR's fast history, Zhdan 2020), read
// against the same mean over the accumulated frames as an EWMA control chart
// reads a process against its target (Roberts 1959). Within the chart's
// warning limit the history stands, so a still emitter keeps its light
// through the frames that miss it. Past the action limit the scene has
// changed and the history counts for nothing: the accumulation restarts from
// the frame's gather, as it does where a surface is revealed, so what an
// occluder or an emitter leaves behind goes with it. A history only ever
// counts for less: no gather is drawn toward a mean that the chart chose,
// and the chart holds nothing of the texel's own gather, so whatever it
// decides, the accumulated light is a mean of gathers weighed by nothing
// they hold.
@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    // The group's tile, through workgroup memory: every texel of it is read
    // once, by the invocation whose block it is in, which sums the block.
    let origin = vec2<i32>(id.xy - local.xy) - i32(SCREEN_INDIRECT_APRON);
    let block = local.y * SCREEN_INDIRECT_GROUP + local.x;
    var first = Receiver(vec3(0.0), vec3(0.0));
    var sums = vec4(0.0);
    for (var load = 0u; load < SCREEN_INDIRECT_BLOCK_TEXELS; load++) {
        let within = local.xy * SCREEN_INDIRECT_BLOCK + vec2(load % SCREEN_INDIRECT_BLOCK, load / SCREEN_INDIRECT_BLOCK);
        let at = origin + vec2<i32>(within);
        // Outside the frame there is no receiver: the sky's stands for it.
        var light = vec4(0.0);
        var receiver = vec4(0.0, 0.0, 0.0, SCREEN_INDIRECT_SKY_DEPTH);
        if all(at >= vec2(0)) && all(at < vec2<i32>(p.half_size)) {
            let q_at = vec2<i32>(receiver_pixel(vec2<u32>(at)));
            let z_at = textureLoad(depth_pyramid, q_at, 0).x;
            if z_at < SCREEN_INDIRECT_SKY_DEPTH {
                light = textureLoad(gathered, at, 0);
                receiver = vec4(view_normal(gbuffer_base_normal(textureLoad(normals, q_at, 0))), z_at);
            }
        }
        let entry = within.y * SCREEN_INDIRECT_TILE + within.x;
        let p_light = pair(light);
        tile_pairs[entry] = p_light;
        tile_receivers[entry] = receiver;
        if receiver.w < SCREEN_INDIRECT_SKY_DEPTH {
            let other = receiver_at(at, receiver);
            if sums.z <= 0.0 {
                first = other;
            }
            let w = alike(first, other);
            sums += vec4(w * p_light, w, w * w);
        }
    }
    block_receivers[block] = first;
    block_sums[block] = sums;
    workgroupBarrier();
    if any(id.xy >= p.half_size) {
        return;
    }
    let texel = vec2<i32>(id.xy);
    let within = local.xy + SCREEN_INDIRECT_APRON;
    let here = within.y * SCREEN_INDIRECT_TILE + within.x;
    let packed = tile_receivers[here];
    if packed.w >= SCREEN_INDIRECT_SKY_DEPTH {
        // Nothing to keep at the sky; store the sky depth directly without
        // passing a zero normal through octahedral encoding.
        textureStore(history_out, texel, vec4(0.0));
        textureStore(moments_out, texel, vec4(0u));
        textureStore(guide_out, texel, vec4(bitcast<u32>(SCREEN_INDIRECT_SKY_DEPTH), 0u, 0u, 0u));
        return;
    }
    let center = receiver_at(texel, packed);
    let current = textureLoad(gathered, texel, 0);
    let current_pair = tile_pairs[here];
    // The neighbourhood: the gather of the texels about this one and its
    // square, by how alike each receiver is to this one, so neither an edge
    // nor a crease enters them. The texel's own is left out, as below.
    var weight = 0.0;
    var sum = vec2(0.0);
    var squares = vec2(0.0);
    for (var tap = 0u; tap < SCREEN_INDIRECT_NEIGHBOURHOOD * SCREEN_INDIRECT_NEIGHBOURHOOD; tap++) {
        let offset = vec2<i32>(vec2(tap % SCREEN_INDIRECT_NEIGHBOURHOOD, tap / SCREEN_INDIRECT_NEIGHBOURHOOD)) - 2;
        if all(offset == vec2(0)) {
            continue;
        }
        let entry = u32(i32(here) + offset.y * i32(SCREEN_INDIRECT_TILE) + offset.x);
        let w = alike(center, receiver_at(texel + offset, tile_receivers[entry]));
        let value = tile_pairs[entry];
        weight += w;
        sum += w * value;
        squares += w * value * value;
    }
    // A texel with none alike about it stands for its own neighbourhood.
    let alone = weight <= 1e-6;
    let mean = select(sum / max(weight, 1e-6), current_pair, alone);
    let mean_squares = select(squares / max(weight, 1e-6), current_pair * current_pair, alone);
    // The surroundings: the blocks about this texel's, each by how alike its
    // first receiver is to this one, less this texel's own gather, so what
    // decides how much its history counts for (the chart) holds nothing of
    // that history and a history is never set aside for what it holds.
    let own = within / SCREEN_INDIRECT_BLOCK;
    var wide = vec4(0.0);
    for (var tap = 0u; tap < SCREEN_INDIRECT_NEIGHBOURHOOD * SCREEN_INDIRECT_NEIGHBOURHOOD; tap++) {
        let offset = vec2<i32>(vec2(tap % SCREEN_INDIRECT_NEIGHBOURHOOD, tap / SCREEN_INDIRECT_NEIGHBOURHOOD)) - 2;
        let entry = u32(i32(own.y * SCREEN_INDIRECT_GROUP + own.x) + offset.y * i32(SCREEN_INDIRECT_GROUP) + offset.x);
        var block_sum = block_sums[entry];
        if block_sum.z <= 0.0 {
            continue;
        }
        if all(offset == vec2(0)) {
            let mine = alike(block_receivers[entry], center);
            block_sum = max(block_sum - vec4(mine * current_pair, mine, mine * mine), vec4(0.0));
        }
        let w = alike(center, block_receivers[entry]);
        wide += vec4(w, w, w, w * w) * block_sum;
    }
    let apart_from_all = wide.z <= 1e-6;
    let wide_mean = select(wide.xy / max(wide.z, 1e-6), mean, apart_from_all);
    // The texels the surroundings' mean is worth.
    let worth = select(wide.z * wide.z / max(wide.w, 1e-12), 1.0, apart_from_all);

    var value = current;
    var kept_moments = Moments(mean, max(mean_squares - mean * mean, vec2(0.0)), wide_mean, wide_mean);
    var count = 1.0;
    let q = vec2<i32>(receiver_pixel(id.xy));
    let velocity = textureLoad(motion, q, 0);
    let expected_depth = packed.w + velocity.z;
    // Sample history on the unjittered motion grid so stationary pixels stay
    // locked 1:1 to their own half-res texel without TAA jitter smearing, while
    // unprojecting the current sample at `previous_uv + p.jitter_delta` against
    // `kept_view` (which undoes previous jitter) for exact plane similarity.
    let previous_uv = receiver_uv(texel) - velocity.xy;
    let on_screen = all(previous_uv >= vec2(0.0)) && all(previous_uv <= vec2(1.0));
    if p.reset == 0u && velocity.w > 0.0 && expected_depth > 0.0 && on_screen {
        let world_normal = gbuffer_base_normal(textureLoad(normals, q, 0));
        let previous_normal = kept_view.rotation * world_normal;
        let previous = screen_indirect_position(kept_view, previous_uv + p.jitter_delta, expected_depth);
        var taps = screen_indirect_taps(kept, kept_view, previous_uv, previous, previous_normal);
        // When stationary, `previous_uv` hits the exact 1:1 half-res texel
        // (weights = (1, 0, 0, 0)) with zero bilinear smearing; if TAA jitter
        // shifted a thin bevel or silhouette edge across `receiver_pixel(id)`,
        // fall back to the 2x2 bracket around the true previous jittered UV so
        // static edges keep their history instead of resetting to count = 1.
        if taps.weight <= 0.0 {
            let jittered_uv = previous_uv + p.jitter_delta;
            if all(jittered_uv >= vec2(0.0)) && all(jittered_uv <= vec2(1.0)) {
                taps = screen_indirect_taps(kept, kept_view, jittered_uv, previous, previous_normal);
            }
        }
        if taps.weight > 0.0 {
            // What was kept beside the result, from the texels its read
            // took, at their weights.
            var accumulated = vec4(0.0);
            var kept = Moments(vec2(0.0), vec2(0.0), vec2(0.0), vec2(0.0));
            for (var i = 0u; i < SCREEN_INDIRECT_TAPS; i++) {
                if taps.weights[i] > 0.0 {
                    let tap = screen_indirect_tap(taps.base, i);
                    accumulated += taps.weights[i] * textureLoad(history, tap, 0);
                    let tap_moments = unpack_moments(textureLoad(moments, tap, 0));
                    kept.mean += taps.weights[i] * tap_moments.mean;
                    kept.variance += taps.weights[i] * tap_moments.variance;
                    kept.fast += taps.weights[i] * tap_moments.fast;
                    kept.slow += taps.weights[i] * tap_moments.slow;
                }
            }
            var kept_count = taps.count;
            // The chart (SI-7): the fast history with the frame's
            // surroundings against their accumulated mean. An EWMA at rate r
            // of values of variance v has variance v * r / (2 - r), and the
            // mean of n of them v / n.
            var fast = mix(kept.fast, wide_mean, SCREEN_INDIRECT_FAST_RATE);
            if !apart_from_all && kept_count >= 2.0 {
                let samples = worth / (SCREEN_INDIRECT_FAST_RATE / (2.0 - SCREEN_INDIRECT_FAST_RATE) + 1.0 / max(kept_count, 1.0));
                let apart = chart_deviations(fast, kept.slow, kept.variance, samples);
                let rejected = clamp((max(apart.x, apart.y) - SCREEN_INDIRECT_WARNING_DEVIATIONS) / (SCREEN_INDIRECT_ACTION_DEVIATIONS - SCREEN_INDIRECT_WARNING_DEVIATIONS), 0.0, 1.0);
                kept_count *= 1.0 - rejected;
                fast = mix(fast, wide_mean, rejected);
            }
            count = min(kept_count + 1.0, SCREEN_INDIRECT_MOST_HISTORY);
            value = mix(accumulated, current, 1.0 / count);
            let slow = mix(kept.mean, mean, 1.0 / count);
            // One gather's squared distance from the accumulated mean, over
            // the neighbourhood.
            let scatter = max(mean_squares - 2.0 * mean * slow + slow * slow, vec2(0.0));
            kept_moments = Moments(slow, mix(kept.variance, scatter, 1.0 / count), fast, mix(kept.slow, wide_mean, 1.0 / count));
        }
    }
    textureStore(history_out, texel, value);
    textureStore(moments_out, texel, pack_moments(kept_moments));
    // The accumulated value's variance is one gather's over the frames it
    // counts for; in a first frame that is the neighbourhood's (Schied et
    // al. 2017, section 4.2).
    textureStore(guide_out, texel, pack_guide(Guide(packed, count, kept_moments.mean, sqrt(kept_moments.variance / count))));
}

// The filter: SVGF's edge-avoiding à-trous wavelet (Schied et al. 2017,
// section 4.4), three passes of the 3x3 kernel (1/4 at the texel, 1/8 beside
// it, 1/16 at its corners) with taps 1, 2 and 4 texels apart, each tap by
// how alike its receiver is to the texel's (alike) and by how far its light
// and coverage lie from the texel's against the accumulated value's
// deviation there (equation 5, sigma_l 4).
//
// What is compared is the accumulated mean of each texel's neighbourhood
// (Guide.mean), not the texel's own light as SVGF compares it: a gather's
// noise is skewed, a few bright finds among many misses, and a weight that
// falls with a tap's own distance from the texel keeps each find where it
// is and out of its neighbours, which loses a share of the light and leaves
// the find to flicker. By the means the weights hold nothing of the light
// they weigh, and by the larger of the two texels' deviations a pair weigh
// each other alike, so the filter is a mean of the light: what the
// accumulation holds, the kept result holds (D-103). Light and coverage take one weight, so the
// light a texel takes stays within its coverage times the brightest
// emitter's.
//
// The deviation is that of one gather over the frames accumulated, and a
// pass leaves SCREEN_INDIRECT_FILTER_REDUCTION of it: the root of the sum of
// the kernel's squares, 3/8, which is what a pass over taps that all pass
// leaves (equation 3). Where some do not, more is left than is assumed, and
// the next pass keeps more of an edge.
const SCREEN_INDIRECT_FILTER_TAPS: u32 = 9u;
const SCREEN_INDIRECT_FILTER_DEVIATIONS: f32 = 4.0;
const SCREEN_INDIRECT_FILTER_REDUCTION: f32 = 0.375;
struct Filtered {
    light: vec4<f32>,
    guide: Guide,
}
fn kernel(tap: u32) -> f32 {
    let weights = array(0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625);
    return weights[tap];
}
fn tap_offset(tap: u32) -> vec2<i32> {
    return vec2<i32>(vec2(tap % 3u, tap / 3u)) - 1;
}
fn inside(texel: vec2<i32>) -> bool {
    return all(texel >= vec2(0)) && all(texel < vec2<i32>(p.half_size));
}
fn clamp_firefly(tap_light: vec4<f32>, here: Guide, other: Guide) -> vec4<f32> {
    // Suppress isolated HDR fireflies before the 3-pass à-trous wavelet
    // spreads them into circular glowing orbs, preserving chromaticity and
    // leaving history_out unbiased. At fresh history (count < 8), taking the
    // larger of `here` and `other`'s 5x5 neighbourhood means avoids crushing
    // isolated 1-hit texels whose own self-excluded mean is zero, while
    // capping the allowed deviation term prevents heavy-tailed Bernoulli(p)
    // emitters (std/mean = 1/sqrt(p) >> 1) from blowing `mean + 2*dev` wide
    // open. Once settled (count >= 8), it blends back to `other.mean + 2*dev`
    // so small-emitter energy stays preserved.
    let tap_luma = luminance(tap_light.rgb);
    let settle = clamp((min(here.count, other.count) - 1.0) / 7.0, 0.0, 1.0);
    let fresh_mean = max(other.mean.x, here.mean.x);
    let fresh_max = fresh_mean + SCREEN_INDIRECT_FIREFLY_DEVIATIONS * min(other.deviation.x, 0.5 * fresh_mean) + SCREEN_INDIRECT_HALF_STEP * fresh_mean + 1e-4;
    let settled_max = other.mean.x + SCREEN_INDIRECT_FIREFLY_DEVIATIONS * other.deviation.x + SCREEN_INDIRECT_HALF_STEP * other.mean.x + 1e-4;
    let max_luma = mix(fresh_max, settled_max, settle);
    if tap_luma > max_luma {
        return vec4(tap_light.rgb * (max_luma / tap_luma), tap_light.a);
    }
    return tap_light;
}
fn weight_5(d: i32) -> f32 {
    let a = abs(d);
    if a == 0 {
        return 0.375;
    }
    if a == 1 {
        return 0.25;
    }
    return 0.0625;
}
// The filter's pass `index` at `texel`, its taps 1 << `index` texels apart
// once accumulated, widening smoothly when history is fresh (count < 4) on
// high-resolution views so post-flash and disoccluded texels distribute sparse
// bounce energy over their same-plane neighbourhood instead of blooming into
// circular dots.
fn filter_pass(texel: vec2<i32>, index: u32) -> Filtered {
    let here = unpack_guide(textureLoad(guide, texel, 0));
    if here.receiver.w >= SCREEN_INDIRECT_SKY_DEPTH {
        return Filtered(vec4(0.0), here);
    }
    let center = receiver_at(texel, here.receiver);
    let scale = SCREEN_INDIRECT_FILTER_DEVIATIONS * pow(SCREEN_INDIRECT_FILTER_REDUCTION, f32(index));
    let hd_view = max(p.half_size.x, p.half_size.y) >= 240u;
    let fresh = hd_view && here.count < 4.0;
    var light = vec4(0.0);
    var weight = 0.0;
    if index == 0u && fresh {
        for (var dy = -2; dy <= 2; dy++) {
            let wy = weight_5(dy);
            for (var dx = -2; dx <= 2; dx++) {
                let at = texel + vec2(dx, dy);
                if !inside(at) {
                    continue;
                }
                let other = unpack_guide(textureLoad(guide, at, 0));
                if other.receiver.w >= SCREEN_INDIRECT_SKY_DEPTH {
                    continue;
                }
                let tolerance = scale * max(here.deviation, other.deviation) + SCREEN_INDIRECT_HALF_STEP * max(here.mean, other.mean) + 1e-6;
                let apart = abs(other.mean - here.mean) / tolerance;
                let w = weight_5(dx) * wy * alike(center, receiver_at(at, other.receiver)) * exp(-apart.x - apart.y);
                let tap_light = clamp_firefly(textureLoad(filter_light, at, 0), here, other);
                light += w * tap_light;
                weight += w;
            }
        }
        return Filtered(light / weight, here);
    }
    var stride = i32(1u << index);
    if fresh {
        stride *= 2;
    } else if hd_view && here.count < 8.0 && index > 0u {
        stride = select(6, 3, index == 1u);
    }
    for (var tap = 0u; tap < SCREEN_INDIRECT_FILTER_TAPS; tap++) {
        let at = texel + tap_offset(tap) * stride;
        if !inside(at) {
            continue;
        }
        let other = unpack_guide(textureLoad(guide, at, 0));
        if other.receiver.w >= SCREEN_INDIRECT_SKY_DEPTH {
            continue;
        }
        // The larger of the two deviations, so two texels weigh each other
        // alike: a dark texel beside a lit one takes of it what it gives.
        let tolerance = scale * max(here.deviation, other.deviation) + SCREEN_INDIRECT_HALF_STEP * max(here.mean, other.mean) + 1e-6;
        let apart = abs(other.mean - here.mean) / tolerance;
        let w = kernel(tap) * alike(center, receiver_at(at, other.receiver)) * exp(-apart.x - apart.y);
        var tap_light = textureLoad(filter_light, at, 0);
        if index == 0u {
            tap_light = clamp_firefly(tap_light, here, other);
        }
        light += w * tap_light;
        weight += w;
    }
    // The texel itself weighs its kernel's share, so the weight is never 0.
    return Filtered(light / weight, here);
}
@compute @workgroup_size(8, 8)
fn filter_near(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.half_size) {
        return;
    }
    textureStore(filtered_out, vec2<i32>(id.xy), filter_pass(vec2<i32>(id.xy), 0u).light);
}
@compute @workgroup_size(8, 8)
fn filter_mid(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.half_size) {
        return;
    }
    textureStore(filtered_out, vec2<i32>(id.xy), filter_pass(vec2<i32>(id.xy), 1u).light);
}
// The last pass packs the kept result, which this frame's two-pass lighting
// reads same-frame and next frame's temporal pass reprojects. One slice may
// cover more than the hemisphere's measure, so a coverage above 1 is brought
// to 1 with its light, here alone: the accumulation keeps what was gathered.
@compute @workgroup_size(8, 8)
fn filter_far(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.half_size) {
        return;
    }
    let texel = vec2<i32>(id.xy);
    let filtered = filter_pass(texel, 2u);
    let receiver = filtered.guide.receiver;
    if receiver.w >= SCREEN_INDIRECT_SKY_DEPTH {
        textureStore(kept_out, texel, vec4(0u));
        return;
    }
    let light = max(filtered.light.rgb, vec3(0.0));
    let coverage = filtered.light.a;
    let shown = select(vec4(light, clamp(coverage, 0.0, 1.0)), vec4(light / coverage, 1.0), coverage > 1.0);
    // The normal in this frame's view space (x right, y up, -z forward),
    // the space both same-frame lighting and next frame's temporal pass find
    // the kept texels in.
    let normal = vec3(receiver.xy, -receiver.z);
    textureStore(kept_out, texel, screen_indirect_pack(ScreenIndirectKept(shown, receiver.w, filtered.guide.count, normal)));
}
