// WGSL port of DiligentFX Shaders/PostProcess/TemporalAntiAliasing/private/TAA_ComputeTemporalAccumulation.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// DFX-19 adds the still-pixel history of Bevy's TAA,
// crates/bevy_anti_alias/src/taa/taa.wesl (https://github.com/bevyengine/bevy,
// revision 92a29e701a6b0bf8846484c3999c2ba97d90dd06), MIT licensed
// (LICENSE-bevy.txt).
// DFX-14 adds the motion-difference rejection, speed-scaled variance box and
// history clip of Godot's TAA, servers/rendering/renderer_rd/shaders/effects/taa_resolve.glsl
// and servers/rendering/renderer_rd/effects/taa.cpp
// (https://github.com/godotengine/godot, revision
// b13043816a0f234985030ec035363a005bc86c32), MIT licensed (LICENSE-godot.txt);
// taa_resolve.glsl is based on Spartan Engine's TAA, Copyright (c) 2016-2022
// Panos Karabelas, MIT licensed (LICENSE-spartan.txt).
// DFX-13 finds the closest motion vectors in the resolve, as taa_resolve.glsl
// does (get_closest_pixel_velocity_3x3), with the search of DiligentFX's
// Shaders/Common/private/ComputeClosestMotion.fx.

// Motion-adaptive rectification/feedback and depth neighborhoods follow
// Filament 35db9f6597d2dfa337245129ee9b684dd03796d9, taa.mat/taa.md,
// Copyright The Android Open Source Project, Apache-2.0 (LICENSE-filament.txt).
// Camera and caller-reported rigid-object motion retain the reference's
// global hold. Surface/material deformation and disocclusion also transport
// local recovery, so animated material geometry does not hold the whole view.
// Disocclusion scales the weight history keeps, and so the confidence
// stored, as upstream's DepthFactor does (#972), where Filament, which keeps
// no confidence, blends the history towards the current colour.
// Under every flag, the history clip's variance box is intersected with
// Filament's min/max box (taa.mat, the box construction), so the resolve
// never leaves the neighbourhood's range (#792); Filament's deringing of the
// Catmull-Rom fetch is not ported (PROVENANCE.md, Motion-adaptive TAA).

#include "BasicStructures.fxh"
#include "FullScreenTriangleVSOutput.fxh"
#include "PostFX_Common.fxh"
#include "TemporalAntiAliasingStructures.fxh"

#define FLT_EPS 5.960464478e-8

#if POSTFX_OPTION_INVERTED_DEPTH
    #define DepthFarPlane  0.0
#else
    #define DepthFarPlane  1.0
#endif // POSTFX_OPTION_INVERTED_DEPTH

// Compile-time radius cap for every 3x3 neighborhood loop (AR-12).
const TAA_NEIGHBORHOOD_RADIUS: i32 = 1;

// PROVENANCE.md DFX-19: Bevy's still-pixel rule. A pixel whose closest motion is under
// TAA_STILL_MOTION_PIXELS on both axes keeps history up to TAA_STILL_HISTORY_FACTOR
// (1 - Bevy's MIN_HISTORY_BLEND_RATE) and is not rejected by depth disocclusion.
const TAA_STILL_MOTION_PIXELS = 0.01;
const TAA_STILL_HISTORY_FACTOR = 0.985;

// Filament's paired defaults (Options.h / taa.mat), not game tuning.
const TAA_ADAPTIVE_BOX_STRENGTH = 0.1;
// Outer 3x3 RGB neighborhood hull clamp strength: an exact no-op whenever
// history lies inside the 3x3 neighborhood (stationary edges, silhouettes and
// specular highlights keep Filament's 0.1 variance box), while history
// strictly outside the 3x3 hull (vacated pixels behind departed surfaces)
// decays by 0.45^12 within the 12-frame hold without a tile motion-reach pass.
const TAA_ADAPTIVE_HULL_STRENGTH = 0.50;
// Margin above the 3x3 neighborhood's own RGB span before outer-hull outlier
// rejection activates (SDR units): stationary edges, silhouettes and specular
// peaks stay inside or within 1.25x local contrast span of [RGBMin, RGBMax],
// while vacated flat pixels behind departed surfaces (local_span ~ 0) stay
// outside all the way down to the binary16 floor.
const TAA_ADAPTIVE_HULL_SPAN_SCALE = 1.25;
const TAA_ADAPTIVE_HULL_MARGIN_LOW = 0.00002;
const TAA_ADAPTIVE_HULL_MARGIN_HIGH = 0.0002;
const TAA_ADAPTIVE_ALPHA_STRENGTH = 0.3;
const TAA_ADAPTIVE_MOTION_THRESHOLD_PIXELS = 1.0;
const TAA_ADAPTIVE_DEPTH_THRESHOLD = 0.001;
const TAA_ADAPTIVE_HOLD_FRAMES = 12.0;
const TAA_ADAPTIVE_DEPTH_FADE_START_PIXELS = 1.0;
const TAA_ADAPTIVE_DEPTH_FADE_END_PIXELS = 2.0;
// Coherent 5-tap '+' cross SDR RGB envelope shift rejection (T-35): rejects
// stale history proportionally when both min and max of a pixel's 5-tap cross
// shift in the same direction (flickering lights, moving shadows) while leaving
// stationary silhouettes, sub-pixel wires/grout, and planar gradients untouched.
const TAA_SHADING_CHANGE_ABS_FLOOR = 0.004;
const TAA_SHADING_CHANGE_SCALE_FLOOR = 0.02;
const TAA_SHADING_CHANGE_REL_LOW = 0.10;
const TAA_SHADING_CHANGE_REL_HIGH = 0.40;
const TAA_SHADING_CHANGE_SURFACE_DEPTH_RATIO = 0.75;
const TAA_ADAPTIVE_SHADING_STRENGTH = 0.55;
const TAA_ADAPTIVE_SHADING_REJECTION = 0.50;

// Filament's minimum box half-width (taa.mat kMinBoxHalfWidth), applied to
// YCoCg chroma axes (Co, Cg) so flat-chroma neighborhoods do not trigger
// ClipToAABB ray-casting on rounding noise while keeping exact luma clipping.
const TAA_MIN_CHROMA_BOX_HALF_WIDTH = 0.002;

// Resolution-independent variance box gamma: 1.25 sigma at rest, tightening
// smoothly to 0.75 sigma with motion speed, intersected with Filament's soft
// min/max box.
const TAA_VARIANCE_GAMMA_REST = 1.25;
const TAA_VARIANCE_GAMMA_MOVING = 0.75;

// WGSL: one uniform holds the constant buffer's two cameras, so the upstream
// g_CurrCamera and g_PrevCamera read as cbCameraAttribs.g_CurrCamera and
// cbCameraAttribs.g_PrevCamera. PROVENANCE.md DFX-70: with the transform
// from the current camera's clip space to the previous one's
// (FrameCameraAttribs, src/structures.rs).
struct CameraAttribsPair
{
    g_CurrCamera: CameraAttribs,
    g_PrevCamera: CameraAttribs,
    mCurrClipToPrevClip: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> cbCameraAttribs: CameraAttribsPair;

// cbuffer cbTemporalAntiAliasingAttribs, with the frame's jitter weights
// (PROVENANCE.md DFX-70; TaaConstants, src/temporal_anti_aliasing.rs): the
// 3x3 current-frame reconstruction's normalized Blackman-Harris weights and
// the variance statistics' normalized Gaussian weights, row y in
// [y].xyz for x = -1, 0, 1, computed once a frame from the jitter, which is
// the same at every pixel.
struct TAAConstants
{
    Attribs: TemporalAntiAliasingAttribs,
    FilterWeights: array<vec4<f32>, 3>,
    VarianceWeights: array<vec4<f32>, 3>,
}
@group(0) @binding(1) var<uniform> g_TAA: TAAConstants;

@group(0) @binding(2) var g_TextureCurrColor: texture_2d<f32>;
@group(0) @binding(3) var g_TexturePrevColor: texture_2d<f32>;
// PROVENANCE.md DFX-13: the motion vectors, of which the resolve finds the
// closest, their XY scaled by MotionScale (DFX-70).
@group(0) @binding(4) var g_TextureMotion: texture_2d<f32>;
// PROVENANCE.md DFX-65: the caller's previous depth buffer, a depth texture.
@group(0) @binding(6) var g_TexturePrevDepth: texture_depth_2d;

@group(0) @binding(7) var g_TexturePrevColor_sampler: sampler;

// PROVENANCE.md DFX-14: the previous frame's closest motion vectors.
@group(0) @binding(8) var g_TexturePrevMotion: texture_2d<f32>;

// PROVENANCE.md DFX-13: the depth buffer, in which the closest motion is found.
// WGSL: the depth buffer binds as a depth texture.
@group(0) @binding(9) var g_TextureDepth: texture_depth_2d;

// Non-filtering clamp-to-edge sampler for 2x2 textureGather on depth and masks.
@group(0) @binding(10) var g_PointClampSampler: sampler;

// PROVENANCE.md, Motion-adaptive TAA: the responsive masks, bound only
// where the caller gives them (TAA_OPTION_RESPONSIVE_MASKS masks, 0..=2).
#if TAA_OPTION_RESPONSIVE_MASKS > 0
@group(0) @binding(11) var g_TextureResponsiveMask0: texture_2d<f32>;
#endif
#if TAA_OPTION_RESPONSIVE_MASKS > 1
@group(0) @binding(12) var g_TextureResponsiveMask1: texture_2d<f32>;
#endif

struct PixelStatistic
{
    CenterHDR: vec3<f32>,
    Mean:     vec3<f32>,
    StdDev:   vec3<f32>,
    // PROVENANCE.md, Motion-adaptive TAA (#792): Filament's min/max box,
    // halfway between the cross's (the pixel and its four edge neighbours)
    // and the whole 3x3's.
    Min:      vec3<f32>,
    Max:      vec3<f32>,
    // Jitter-aware 3x3 reconstructed current pixel in YCoCg SDR space
    // (equals the center sample when unjittered).
    Filtered: vec3<f32>,
    // 3x3 tonemapped RGB gamut bounds for deringing and YCoCg gamut clamping.
    RGBMin:      vec3<f32>,
    RGBMax:      vec3<f32>,
    // Jitter-compensated 5-tap '+' cross tonemapped RGB bounds for coherent
    // shading-change detection (T-35).
    CrossRGBMin: vec3<f32>,
    CrossRGBMax: vec3<f32>,
}

// PROVENANCE.md DFX-65: the depth buffer's 3x3 neighbourhood of a pixel,
// loaded once for the closest-motion search (DFX-13) and the adaptive depth
// test.
struct DepthNeighborhood
{
    // The pixel's own depth.
    Center:       f32,
    // The smallest and largest depths of the nine.
    Min:          f32,
    Max:          f32,
    // DFX-13: the texel of the depth closest to the camera, the pixel's own
    // where none is nearer than the far plane.
    ClosestCoord: vec2<i32>,
    // Maximum centre-depth error across the four diameters.
    PlaneError: f32,
}

fn RGBToYCoCg(RGB: vec3<f32>) -> vec3<f32>
{
#if TAA_OPTION_YCOCG_COLOR_SPACE
    let Co   = RGB.x - RGB.z;
    let Temp = RGB.z + 0.5 * Co;
    let Cg   = RGB.y - Temp;
    let Y    = Temp + 0.5 * Cg;
    return vec3<f32>(Y, Co, Cg);
#else
    return RGB;
#endif
}

fn YCoCgToRGB(YCoCg: vec3<f32>) -> vec3<f32>
{
#if TAA_OPTION_YCOCG_COLOR_SPACE
    let Tmp = YCoCg.x - 0.5 * YCoCg.z;
    let G   = YCoCg.z + Tmp;
    let B   = Tmp - 0.5 * YCoCg.y;
    let R   = B + YCoCg.y;
    return vec3<f32>(R, G, B);
#else
    return YCoCg;
#endif
}

// WGSL: rcp(x) is 1.0 / x.
fn HDRToSDR(Color: vec3<f32>) -> vec3<f32>
{
    return Color * (1.0 / (1.0 + Color));
}

// PROVENANCE.md DFX-46: at most HALF_MAX, which rounding past it near c = 1
// would carry to +infinity in the RGBA16F history. Clamps tonemapped RGB to
// [0, 1 - 1/HALF_MAX] so out-of-gamut YCoCg round-trips never produce
// negative HDR or hit the pole at 1.0 (Filament taa.mat untonemap).
fn SDRToHDR(Color: vec3<f32>) -> vec3<f32>
{
    let Eps = 1.0 / HALF_MAX;
    let Safe = clamp(Color, vec3<f32>(0.0), vec3<f32>(1.0 - Eps));
    return min(Safe * (1.0 / max(vec3<f32>(Eps), vec3<f32>(1.0) - Safe)), vec3<f32>(HALF_MAX));
}

// PROVENANCE.md DFX-46: +infinity reads as HALF_MAX, as FSR2's PrepareRgb
// clamps its input colour, so HDRToSDR makes no inf / inf.
fn SampleCurrColor(PixelCoord: vec2<i32>) -> vec3<f32>
{
    return clamp(textureLoad(g_TextureCurrColor, PixelCoord, 0).rgb, vec3<f32>(0.0), vec3<f32>(HALF_MAX));
}

// PROVENANCE.md DFX-70: the depth the previous camera gives the surface at
// the pixel whose centre is `Position`, its depth `Depth` (ReprojectDepth).
fn ReprojectPixelDepth(Position: vec2<f32>, Depth: f32) -> f32
{
    return ReprojectDepth(Position * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw, Depth,
                          cbCameraAttribs.mCurrClipToPrevClip, cbCameraAttribs.g_PrevCamera.fNearPlaneDepth);
}

fn SamplePrevDepth(PixelCoord: vec2<i32>) -> f32
{
    return textureLoad(g_TexturePrevDepth, PixelCoord, 0);
}

// PROVENANCE.md DFX-70: NDC motion, the caller's XY scaled by MotionScale.
fn SampleMotion(PixelCoord: vec2<i32>) -> vec2<f32>
{
    return textureLoad(g_TextureMotion, PixelCoord, 0).xy * g_TAA.Attribs.MotionScale;
}

// Helper for closest-depth update preserving exact (x outer, y inner) tie-breaking.
fn IsNearerDepth(Candidate: f32, Best: f32) -> bool
{
#if POSTFX_OPTION_INVERTED_DEPTH
    return Candidate > Best;
#else
    return Candidate < Best;
#endif
}

// ComputeClosestMotion.fx's 3x3 depth search via 4 hardware 2x2 textureGather
// operations (instead of 9 scalar textureLoads). Clamp-to-edge sampler matches
// ClampScreenCoord identically, and comparisons follow exact (x outer, y inner) order.
fn LoadDepthNeighborhood(PixelCoord: vec2<i32>, Dimension: vec2<i32>, InvSize: vec2<f32>) -> DepthNeighborhood
{
    let p = vec2<f32>(PixelCoord);
    let g0 = textureGather(g_TextureDepth, g_PointClampSampler, p * InvSize);
    let g1 = textureGather(g_TextureDepth, g_PointClampSampler, (p + vec2<f32>(1.0, 0.0)) * InvSize);
    let g2 = textureGather(g_TextureDepth, g_PointClampSampler, (p + vec2<f32>(0.0, 1.0)) * InvSize);
    let g3 = textureGather(g_TextureDepth, g_PointClampSampler, (p + vec2<f32>(1.0, 1.0)) * InvSize);

    // 2x2 gather component layout: w=(-1,-1), z=(0,-1), x=(-1,0), y=(0,0) relative to gather origin.
    let d_m1_m1 = g0.w;
    let d_m1_0  = g0.x;
    let d_m1_p1 = g2.x;
    let d_0_m1  = g0.z;
    let d_0_0   = g0.y;
    let d_0_p1  = g2.y;
    let d_p1_m1 = g1.z;
    let d_p1_0  = g1.y;
    let d_p1_p1 = g3.y;

    let vmin = min(min(g0, g1), min(g2, g3));
    let vmax = max(max(g0, g1), max(g2, g3));
    let MinDepth = min(min(vmin.x, vmin.y), min(vmin.z, vmin.w));
    let MaxDepth = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));

    var ClosestDepth: f32 = DepthFarPlane;
    var ClosestOffset = vec2<i32>(0, 0);
    if (IsNearerDepth(d_m1_m1, ClosestDepth)) { ClosestDepth = d_m1_m1; ClosestOffset = vec2<i32>(-1, -1); }
    if (IsNearerDepth(d_m1_0,  ClosestDepth)) { ClosestDepth = d_m1_0;  ClosestOffset = vec2<i32>(-1,  0); }
    if (IsNearerDepth(d_m1_p1, ClosestDepth)) { ClosestDepth = d_m1_p1; ClosestOffset = vec2<i32>(-1,  1); }
    if (IsNearerDepth(d_0_m1,  ClosestDepth)) { ClosestDepth = d_0_m1;  ClosestOffset = vec2<i32>( 0, -1); }
    if (IsNearerDepth(d_0_0,   ClosestDepth)) { ClosestDepth = d_0_0;   ClosestOffset = vec2<i32>( 0,  0); }
    if (IsNearerDepth(d_0_p1,  ClosestDepth)) { ClosestDepth = d_0_p1;  ClosestOffset = vec2<i32>( 0,  1); }
    if (IsNearerDepth(d_p1_m1, ClosestDepth)) { ClosestDepth = d_p1_m1; ClosestOffset = vec2<i32>( 1, -1); }
    if (IsNearerDepth(d_p1_0,  ClosestDepth)) { ClosestDepth = d_p1_0;  ClosestOffset = vec2<i32>( 1,  0); }
    if (IsNearerDepth(d_p1_p1, ClosestDepth)) { ClosestDepth = d_p1_p1; ClosestOffset = vec2<i32>( 1,  1); }

    let ClosestCoord = ClampScreenCoord(PixelCoord + ClosestOffset, Dimension);
    // Device depth is affine on a planar surface, even in perspective.
    // Opposite ends of each diameter must interpolate to the centre.
    let a = vec4f(d_m1_0, d_0_m1, d_m1_m1, d_m1_p1);
    let b = vec4f(d_p1_0, d_0_p1, d_p1_p1, d_p1_m1);
    let err = abs(0.5 * (a + b) - vec4f(d_0_0));
    let plane_error = max(max(err.x, err.y), max(err.z, err.w));
    return DepthNeighborhood(d_0_0, MinDepth, MaxDepth, ClosestCoord, plane_error);
}

// PROVENANCE.md DFX-14: the previous frame's closest motion, NDC, in XY; its
// holds in ZW under the adaptive history.
fn SamplePrevMotionAndHolds(PixelCoord: vec2<i32>) -> vec4<f32>
{
    return textureLoad(g_TexturePrevMotion, PixelCoord, 0);
}

// PROVENANCE.md DFX-14: Godot's clip_aabb (taa_resolve.glsl, after Playdead's
// temporal reprojection): ColorPrev moves towards P, the neighbourhood mean
// clamped to the box, until it lies in the box. Godot's FLT_MIN is the
// margin.
fn ClipToAABB(ColorPrev: vec3<f32>, P: vec3<f32>, AABBMin: vec3<f32>, AABBMax: vec3<f32>) -> vec3<f32>
{
    const Margin = 0.00000001;
    var R = ColorPrev - P;
    let RMax = AABBMax - P;
    let RMin = AABBMin - P;
    if (R.x > RMax.x + Margin) { R *= RMax.x / R.x; }
    if (R.y > RMax.y + Margin) { R *= RMax.y / R.y; }
    if (R.z > RMax.z + Margin) { R *= RMax.z / R.z; }
    if (R.x < RMin.x - Margin) { R *= RMin.x / R.x; }
    if (R.y < RMin.y - Margin) { R *= RMin.y / R.y; }
    if (R.z < RMin.z - Margin) { R *= RMin.z / R.z; }
    return P + R;
}

fn ComputeDepthDisocclusionWeight(CurrDepth: f32, PrevDepth: f32) -> f32
{
    // DFX-43: CurrDepth is the reprojected depth, the previous camera's.
    let pm22 = cbCameraAttribs.g_PrevCamera.mProj[2][2];
    let pm32 = cbCameraAttribs.g_PrevCamera.mProj[3][2];
    let pm23 = cbCameraAttribs.g_PrevCamera.mProj[2][3];
    let pm33 = cbCameraAttribs.g_PrevCamera.mProj[3][3];
    let CurrDenom = CurrDepth * pm23 - pm22;
    let PrevDenom = PrevDepth * pm23 - pm22;
    if (CurrDenom == 0.0 || PrevDenom == 0.0) {
        return select(exp(-1.0), 1.0, CurrDenom == PrevDenom);
    }
    let LinearDepthCurr  = abs((pm32 - CurrDepth * pm33) / CurrDenom);
    let LinearDepthPrev  = abs((pm32 - PrevDepth * pm33) / PrevDenom);
    let MaxLinearDepth   = max(LinearDepthCurr, LinearDepthPrev);
    let LinearDepthDelta = abs(LinearDepthCurr - LinearDepthPrev);
    return exp(-LinearDepthDelta / max(MaxLinearDepth, 1e-6));
}

// `Depth` is the pixel's own depth, which DFX-70 reprojects here.
fn ComputeDepthDisocclusion(Position: vec2<f32>, Depth: f32, PrevPosition: vec2<f32>) -> f32
{
    let PrevPositioni = vec2<i32>(PrevPosition);
    let CurrDepth = ReprojectPixelDepth(Position, Depth);
    // PROVENANCE.md DFX-32: a surface the previous camera could not see (its
    // reprojected depth at or nearer than that camera's near plane) is
    // disoccluded.
    if (IsAtOrNearerThanNearPlane(CurrDepth, cbCameraAttribs.g_PrevCamera.fNearPlaneDepth, cbCameraAttribs.g_PrevCamera.fFarPlaneDepth)) {
        return 0.0;
    }
    var Disocclusion = 0.0;
    // DFX-42: neighbours clamp to the screen, as the closest-motion search's do.
    let Dimension = vec2<i32>(textureDimensions(g_TexturePrevDepth));

    for (var y = -TAA_NEIGHBORHOOD_RADIUS; y <= TAA_NEIGHBORHOOD_RADIUS; y++)
    {
        for (var x = -TAA_NEIGHBORHOOD_RADIUS; x <= TAA_NEIGHBORHOOD_RADIUS; x++)
        {
            let Location = ClampScreenCoord(PrevPositioni + vec2<i32>(x, y), Dimension);
            let PrevDepth = SamplePrevDepth(Location);
            let Weight = ComputeDepthDisocclusionWeight(CurrDepth, PrevDepth);
            Disocclusion = max(Disocclusion, Weight);
        }
    }

    return select(0.0, 1.0, Disocclusion > TAA_DEPTH_DISOCCLUSION_THRESHOLD);
}

fn SamplePrevColorCatmullRom(Position: vec2<f32>) -> vec4<f32>
{
    // Source: https://advances.realtimerendering.com/s2016/Filmic%20SMAA%20v7.pptx Slide 77

    let TexelSize = cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
    let CenterPosition = floor(Position - 0.5) + 0.5;

    let F = Position - CenterPosition;
    let F2 = F * F;
    let F3 = F2 * F;

    let W0 = -0.5 * F3 + F2 - 0.5 * F;
    let W1 = 1.5 * F3 - 2.5 * F2 + 1.0;
    let W2 = -1.5 * F3 + 2.0 * F2 + 0.5 * F;
    let W3 = 0.5 * F3 - 0.5 * F2;
    let W12 = W1 + W2;

    let TexPos0  = (CenterPosition - 1.0) * TexelSize;
    let TexPos3  = (CenterPosition + 2.0) * TexelSize;
    let TexPos12 = (CenterPosition + W2 / W12) * TexelSize;

    let P0 = W12.x * W0.y;
    let P1 = W0.x * W12.y;
    let P2 = W12.x * W12.y;
    let P3 = W3.x * W12.y;
    let P4 = W12.x * W3.y;

    var Result = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    Result += textureSampleLevel(g_TexturePrevColor, g_TexturePrevColor_sampler, vec2<f32>(TexPos12.x, TexPos0.y),  0.0) * P0;
    Result += textureSampleLevel(g_TexturePrevColor, g_TexturePrevColor_sampler, vec2<f32>(TexPos0.x,  TexPos12.y), 0.0) * P1;
    Result += textureSampleLevel(g_TexturePrevColor, g_TexturePrevColor_sampler, vec2<f32>(TexPos12.x, TexPos12.y), 0.0) * P2;
    Result += textureSampleLevel(g_TexturePrevColor, g_TexturePrevColor_sampler, vec2<f32>(TexPos3.x,  TexPos12.y), 0.0) * P3;
    Result += textureSampleLevel(g_TexturePrevColor, g_TexturePrevColor_sampler, vec2<f32>(TexPos12.x, TexPos3.y),  0.0) * P4;

    return max(Result * (1.0 / (P0 + P1 + P2 + P3 + P4)), vec4<f32>(0.0));
}

fn SamplePrevColorBilinear(Position: vec2<f32>) -> vec4<f32>
{
    return max(textureSampleLevel(g_TexturePrevColor, g_TexturePrevColor_sampler, Position * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw, 0.0), vec4<f32>(0.0));
}

fn SamplePrevColor(Position: vec2<f32>) -> vec4<f32>
{
#if TAA_OPTION_BICUBIC_FILTER
    return SamplePrevColorCatmullRom(Position);
#else
    return SamplePrevColorBilinear(Position);
#endif
}

fn ComputePixelStatisticYCoCgSDR(PixelCoord: vec2<i32>, ViewportDim: vec2<i32>, JitterPx: vec2<f32>) -> PixelStatistic
{
    let x0 = max(PixelCoord.x - 1, 0);
    let x1 = PixelCoord.x;
    let x2 = min(PixelCoord.x + 1, ViewportDim.x - 1);
    let y0 = max(PixelCoord.y - 1, 0);
    let y1 = PixelCoord.y;
    let y2 = min(PixelCoord.y + 1, ViewportDim.y - 1);

    // Issue all 9 current-color loads up front to overlap texture latency with
    // the filter weight math below.
    let c00 = HDRToSDR(SampleCurrColor(vec2<i32>(x0, y0)));
    let c10 = HDRToSDR(SampleCurrColor(vec2<i32>(x1, y0)));
    let c20 = HDRToSDR(SampleCurrColor(vec2<i32>(x2, y0)));
    let c01 = HDRToSDR(SampleCurrColor(vec2<i32>(x0, y1)));
    let center_hdr = SampleCurrColor(vec2<i32>(x1, y1));
    let c11 = HDRToSDR(center_hdr);
    let c21 = HDRToSDR(SampleCurrColor(vec2<i32>(x2, y1)));
    let c02 = HDRToSDR(SampleCurrColor(vec2<i32>(x0, y2)));
    let c12 = HDRToSDR(SampleCurrColor(vec2<i32>(x1, y2)));
    let c22 = HDRToSDR(SampleCurrColor(vec2<i32>(x2, y2)));

    // PROVENANCE.md DFX-70: the jitter-aware reconstruction's normalized
    // 4-term Blackman-Harris weights of radius 1 px (MJP / Karis 2014) about
    // the sample position, the pixel's own sample alone where they sum to
    // nothing, computed once a frame (TaaConstants::filter_weights).
    let wf0 = g_TAA.FilterWeights[0].xyz;
    let wf1 = g_TAA.FilterWeights[1].xyz;
    let wf2 = g_TAA.FilterWeights[2].xyz;
    let ReconstructedRGB =
        c00 * wf0.x + c10 * wf0.y + c20 * wf0.z +
        c01 * wf1.x + c11 * wf1.y + c21 * wf1.z +
        c02 * wf2.x + c12 * wf2.y + c22 * wf2.z;

    let RGBMin = min(min(min(c00, c10), min(c20, c01)), min(min(c11, c21), min(min(c02, c12), c22)));
    let RGBMax = max(max(max(c00, c10), max(c20, c01)), max(max(c11, c21), max(max(c02, c12), c22)));

    let y00 = RGBToYCoCg(c00);
    let y10 = RGBToYCoCg(c10);
    let y20 = RGBToYCoCg(c20);
    let y01 = RGBToYCoCg(c01);
    let y11 = RGBToYCoCg(c11);
    let y21 = RGBToYCoCg(c21);
    let y02 = RGBToYCoCg(c02);
    let y12 = RGBToYCoCg(c12);
    let y22 = RGBToYCoCg(c22);

    let CrossMin = min(min(y10, y01), min(y11, min(y21, y12)));
    let CrossMax = max(max(y10, y01), max(y11, max(y21, y12)));
    let CornerMin = min(min(y00, y20), min(y02, y22));
    let CornerMax = max(max(y00, y20), max(y02, y22));
    let BoxMin = min(CrossMin, CornerMin);
    let BoxMax = max(CrossMax, CornerMax);

#if TAA_OPTION_GAUSSIAN_WEIGHTING
    // PROVENANCE.md DFX-70: normalized Gaussian weights
    // exp(-0.75 * ((x - jx)^2 + (y - jy)^2)), computed once a frame
    // (TaaConstants::variance_weights).
    let w00 = g_TAA.VarianceWeights[0].x; let w10 = g_TAA.VarianceWeights[0].y; let w20 = g_TAA.VarianceWeights[0].z;
    let w01 = g_TAA.VarianceWeights[1].x; let w11 = g_TAA.VarianceWeights[1].y; let w21 = g_TAA.VarianceWeights[1].z;
    let w02 = g_TAA.VarianceWeights[2].x; let w12 = g_TAA.VarianceWeights[2].y; let w22 = g_TAA.VarianceWeights[2].z;

    let M1 =
        y00 * w00 + y10 * w10 + y20 * w20 +
        y01 * w01 + y11 * w11 + y21 * w21 +
        y02 * w02 + y12 * w12 + y22 * w22;
    let M2 =
        y00 * y00 * w00 + y10 * y10 * w10 + y20 * y20 * w20 +
        y01 * y01 * w01 + y11 * y11 * w11 + y21 * y21 * w21 +
        y02 * y02 * w02 + y12 * y12 * w12 + y22 * y22 * w22;
    let invWeightSum = 1.0;
#else
    let M1 = y00 + y10 + y20 + y01 + y11 + y21 + y02 + y12 + y22;
    let M2 =
        y00 * y00 + y10 * y10 + y20 * y20 +
        y01 * y01 + y11 * y11 + y21 * y21 +
        y02 * y02 + y12 * y12 + y22 * y22;
    let invWeightSum = 1.0 / 9.0;
#endif

    let DeringedRGB = clamp(ReconstructedRGB, RGBMin, RGBMax);

    let RawCrossMin = min(c11, min(min(c10, c01), min(c21, c12)));
    let RawCrossMax = max(c11, max(max(c10, c01), max(c21, c12)));
    let CrossSpan = RawCrossMax - RawCrossMin;
    // Apply linear-ramp jitter compensation only where the 1D profile is
    // actually linear (small second derivative); on a step edge or ridge the
    // raw 5-tap min/max envelope is already jitter-invariant and shifting it
    // would introduce a false coherent drop/rise.
    let lin_x = saturate(vec3<f32>(1.0) - abs(2.0 * c11 - c01 - c21) / max(abs(c21 - c01), vec3<f32>(1e-4)));
    let lin_y = saturate(vec3<f32>(1.0) - abs(2.0 * c11 - c10 - c12) / max(abs(c12 - c10), vec3<f32>(1e-4)));
    let GradX = 0.5 * (c21 - c01) * lin_x;
    let GradY = 0.5 * (c12 - c10) * lin_y;
    let JitterShift = clamp(GradX * JitterPx.x + GradY * JitterPx.y, -0.5 * CrossSpan, 0.5 * CrossSpan);

    var Desc: PixelStatistic;
    Desc.CenterHDR = center_hdr;
    Desc.Filtered = RGBToYCoCg(DeringedRGB);
    Desc.RGBMin = RGBMin;
    Desc.RGBMax = RGBMax;
    Desc.CrossRGBMin = RawCrossMin + JitterShift;
    Desc.CrossRGBMax = RawCrossMax + JitterShift;
    Desc.Min = mix(CrossMin, BoxMin, 0.5);
    Desc.Max = mix(CrossMax, BoxMax, 0.5);
    Desc.Mean = M1 * invWeightSum;
    let Variance = M2 * invWeightSum - (Desc.Mean * Desc.Mean);
    Desc.StdDev = sqrt(max(Variance, vec3<f32>(0.0)));
    return Desc;
}

// Resolution-independent speed-scaled variance gamma: 1.25 sigma at rest,
// tightening smoothly to 0.75 sigma with closest motion speed (screen
// fractions per frame).
fn ComputeVarianceGamma(Speed: f32) -> f32
{
    return mix(TAA_VARIANCE_GAMMA_REST, TAA_VARIANCE_GAMMA_MOVING, smoothstep(0.0, TAA_VARIANCE_BOX_ZERO_SPEED, Speed));
}

fn ComputeMaxAlpha(IsStill: bool) -> f32
{
#if TAA_OPTION_MOTION_ADAPTIVE_HISTORY
    return 1.0 - (1.0 - g_TAA.Attribs.TemporalStabilityFactor) * TAA_ADAPTIVE_ALPHA_STRENGTH;
#else
    // PROVENANCE.md DFX-19: still pixels accumulate up to TAA_STILL_HISTORY_FACTOR.
    return select(g_TAA.Attribs.TemporalStabilityFactor, TAA_STILL_HISTORY_FACTOR, IsStill);
#endif
}

fn ComputeCorrectedAlpha(Alpha: f32, IsStill: bool) -> f32
{
    return min(ComputeMaxAlpha(IsStill), saturate(1.0 / (2.0 - Alpha)));
}

#if TAA_OPTION_MOTION_ADAPTIVE_HISTORY
// Normalize either depth convention into Filament's near=1, far=0 space
// without copying the 560-byte CameraAttribs struct by value.
fn AdaptiveDepth(depth: f32, far_depth: f32, inv_range: f32) -> f32 {
    return (depth - far_depth) * inv_range;
}

// The surface's own previous depth, normalized: its current view Z plus the
// depth motion it supplies (motion Z, previous minus current view Z, valid
// where W > 0), projected by the previous camera. At or beyond the near
// plane (1 or more) where the motion is invalid or the surface was on or
// behind the previous camera's plane (DFX-32), so it is never usable.
fn AdaptiveMotionExpectedDepth(depth_motion: vec2<f32>, depth: f32, prev_far: f32, prev_inv_range: f32) -> f32 {
    let cm22 = cbCameraAttribs.g_CurrCamera.mProj[2][2];
    let cm32 = cbCameraAttribs.g_CurrCamera.mProj[3][2];
    let cm23 = cbCameraAttribs.g_CurrCamera.mProj[2][3];
    let cm33 = cbCameraAttribs.g_CurrCamera.mProj[3][3];
    let curr_denom = depth * cm23 - cm22;
    if !(depth_motion.y > 0.0) || curr_denom == 0.0 {
        return 1.0;
    }
    let curr_z = (cm32 - depth * cm33) / curr_denom;
    let previous_z = curr_z + depth_motion.x;
    let pm22 = cbCameraAttribs.g_PrevCamera.mProj[2][2];
    let pm32 = cbCameraAttribs.g_PrevCamera.mProj[3][2];
    let pm23 = cbCameraAttribs.g_PrevCamera.mProj[2][3];
    let pm33 = cbCameraAttribs.g_PrevCamera.mProj[3][3];
    let previous_w = pm23 * previous_z + pm33;
    if !(previous_w > 0.0) {
        return 1.0;
    }
    let prev_depth = (pm22 * previous_z + pm32) / previous_w;
    return AdaptiveDepth(prev_depth, prev_far, prev_inv_range);
}

// Evidence that history belongs to a different surface than one expected at
// `expected`: Filament's two-sided jitter-explainable test.
fn AdaptiveEvidence(expected: f32, history: f32, history_min: f32, history_max: f32, jitter_explainable: f32) -> f32 {
    let evidence = abs(history - expected) - jitter_explainable;
    return min(evidence, max(expected - history_max, history_min - expected));
}

// Current raw depth and previous raw depth have different jittered grids.
// Both neighborhoods bound subpixel depth changes. Uses 4 hardware 2x2
// textureGather calls on g_TexturePrevDepth instead of 9 scalar textureLoads.
fn AdaptiveDisocclusion(
    p: vec2<i32>,
    previous_position: vec2<f32>,
    motion_pixels: f32,
    depths: DepthNeighborhood,
    closest_motion_zw: vec2<f32>,
    size: vec2<i32>,
    inv_size: vec2<f32>,
) -> f32 {
    let curr_far = cbCameraAttribs.g_CurrCamera.fFarPlaneDepth;
    let curr_inv_range = 1.0 / (cbCameraAttribs.g_CurrCamera.fNearPlaneDepth - curr_far);
    let prev_far = cbCameraAttribs.g_PrevCamera.fFarPlaneDepth;
    let prev_inv_range = 1.0 / (cbCameraAttribs.g_PrevCamera.fNearPlaneDepth - prev_far);

    let jitter_delta = (cbCameraAttribs.g_PrevCamera.f2Jitter - cbCameraAttribs.g_CurrCamera.f2Jitter) * F3NDC_XYZ_TO_UVD_SCALE.xy;
    let history_position = previous_position + jitter_delta * cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy;
    // The stable history coordinate was already viewport-checked. Jitter
    // alignment may move a border depth tap just outside its raw grid;
    // clamp it as Filament's depth sampler does, rather than declaring a
    // disocclusion and flashing the current border sample.
    let h = ClampScreenCoord(vec2<i32>(floor(history_position)), size);

    let current_bounds = vec2<f32>(
        AdaptiveDepth(depths.Min, curr_far, curr_inv_range),
        AdaptiveDepth(depths.Max, curr_far, curr_inv_range),
    );
    let current_min = min(1.0, min(current_bounds.x, current_bounds.y));
    let current_max = max(0.0, max(current_bounds.x, current_bounds.y));
    let jitter_explainable = (current_max - current_min) * (1.0 - smoothstep(TAA_ADAPTIVE_DEPTH_FADE_START_PIXELS, TAA_ADAPTIVE_DEPTH_FADE_END_PIXELS, motion_pixels));

    // Exact single-load fast path: if the center previous depth h0 already
    // satisfies both the categorical sky invariant (h0 is in the 3x3, so
    // h0 == 0 guarantees history_min == 0 and h0 > 0 guarantees history_max > 0)
    // and camera_expected is valid with |h0 - camera_expected| <= jitter_explainable,
    // then AdaptiveEvidence(camera_expected, ...) <= 0 and the result is
    // identically 0.0 regardless of history_min, history_max, or motion_expected.
    // DFX-70: the pixel's own depth reprojected (ReprojectDepth).
    let camera_expected = AdaptiveDepth(ReprojectPixelDepth(vec2<f32>(p) + 0.5, depths.Center), prev_far, prev_inv_range);
    let h0 = AdaptiveDepth(SamplePrevDepth(h), prev_far, prev_inv_range);
    let sky_ok = !(current_max == 0.0 && h0 > 0.0) && !(current_min > 0.0 && h0 <= 0.0);
    if (sky_ok && camera_expected < 1.0 && abs(h0 - camera_expected) <= jitter_explainable) {
        return 0.0;
    }

    var center_depth_motion = closest_motion_zw;
    if (any(depths.ClosestCoord != p)) {
        // Depth motion (ZW), which MotionScale does not scale.
        center_depth_motion = textureLoad(g_TextureMotion, p, 0).zw;
    }
    let motion_expected = AdaptiveMotionExpectedDepth(center_depth_motion, depths.Center, prev_far, prev_inv_range);
    if (camera_expected >= 1.0 && motion_expected >= 1.0) {
        return 1.0;
    }
    if (sky_ok && motion_expected < 1.0 && abs(h0 - motion_expected) <= jitter_explainable) {
        return 0.0;
    }

    // Slow path (disocclusions, silhouettes, high parallax): gather full 3x3
    // previous depth neighborhood with 4 hardware 2x2 textureGather calls.
    let hf = vec2<f32>(h);
    let g0 = textureGather(g_TexturePrevDepth, g_PointClampSampler, hf * inv_size);
    let g1 = textureGather(g_TexturePrevDepth, g_PointClampSampler, (hf + vec2<f32>(1.0, 0.0)) * inv_size);
    let g2 = textureGather(g_TexturePrevDepth, g_PointClampSampler, (hf + vec2<f32>(0.0, 1.0)) * inv_size);
    let g3 = textureGather(g_TexturePrevDepth, g_PointClampSampler, (hf + vec2<f32>(1.0, 1.0)) * inv_size);
    let vmin = min(min(g0, g1), min(g2, g3));
    let vmax = max(max(g0, g1), max(g2, g3));
    let raw_min = min(min(vmin.x, vmin.y), min(vmin.z, vmin.w));
    let raw_max = max(max(vmax.x, vmax.y), max(vmax.z, vmax.w));

    let history = h0;
    let history_bounds = vec2<f32>(
        AdaptiveDepth(raw_min, prev_far, prev_inv_range),
        AdaptiveDepth(raw_max, prev_far, prev_inv_range),
    );
    let history_min = min(1.0, min(history_bounds.x, history_bounds.y));
    let history_max = max(0.0, max(history_bounds.x, history_bounds.y));

    // The sky is categorical (#791): the caller writes the far plane's exact
    // depth for it, which normalizes to exactly 0 under either convention,
    // so sky where no texel of the previous neighbourhood was, or a
    // neighbourhood with no sky where every previous texel was sky, is a
    // disocclusion however little the depths differ. Requiring the whole
    // neighbourhood keeps jitter at a silhouette from flipping it.
    if (current_max == 0.0 && history_min > 0.0) || (current_min > 0.0 && history_max == 0.0) {
        return 1.0;
    }
    // Normalized depths lie in [0, 1]: an evidence of 1 rejects fully.
    var evidence = 1.0;
    if camera_expected < 1.0 {
        evidence = AdaptiveEvidence(camera_expected, history, history_min, history_max, jitter_explainable);
    }
    if motion_expected < 1.0 {
        evidence = min(evidence, AdaptiveEvidence(motion_expected, history, history_min, history_max, jitter_explainable));
    }
    return smoothstep(0.0, TAA_ADAPTIVE_DEPTH_THRESHOLD, max(0.0, evidence));
}

// PROVENANCE.md, Motion-adaptive TAA, responsive inputs: the largest value
// of the responsive masks over the pixel's 3x3 neighbourhood (clamped to the
// screen), 0 without one, evaluated via 4 hardware 2x2 textureGather calls per mask.
fn SampleResponsiveMask(PixelCoord: vec2<i32>, InvSize: vec2<f32>) -> f32 {
    var mask = 0.0;
#if TAA_OPTION_RESPONSIVE_MASKS > 0
    let p = vec2<f32>(PixelCoord);
    let uv00 = p * InvSize;
    let uv10 = (p + vec2<f32>(1.0, 0.0)) * InvSize;
    let uv01 = (p + vec2<f32>(0.0, 1.0)) * InvSize;
    let uv11 = (p + vec2<f32>(1.0, 1.0)) * InvSize;
    var m4 = max(
        max(
            textureGather(0, g_TextureResponsiveMask0, g_PointClampSampler, uv00),
            textureGather(0, g_TextureResponsiveMask0, g_PointClampSampler, uv10),
        ),
        max(
            textureGather(0, g_TextureResponsiveMask0, g_PointClampSampler, uv01),
            textureGather(0, g_TextureResponsiveMask0, g_PointClampSampler, uv11),
        ),
    );
#if TAA_OPTION_RESPONSIVE_MASKS > 1
    m4 = max(
        m4,
        max(
            max(
                textureGather(0, g_TextureResponsiveMask1, g_PointClampSampler, uv00),
                textureGather(0, g_TextureResponsiveMask1, g_PointClampSampler, uv10),
            ),
            max(
                textureGather(0, g_TextureResponsiveMask1, g_PointClampSampler, uv01),
                textureGather(0, g_TextureResponsiveMask1, g_PointClampSampler, uv11),
            ),
        ),
    );
#endif
    mask = max(max(m4.x, m4.y), max(m4.z, m4.w));
#endif
    return saturate(mask);
}
#endif // TAA_OPTION_MOTION_ADAPTIVE_HISTORY

struct PSOutput {
    @location(0) Color: vec4<f32>,
    // XY: NDC motion; Z: adaptive recovery hold (zero for legacy); W: the
    // responsive masks' recovery hold (zero for legacy).
    @location(1) ClosestMotion: vec4<f32>,
}

// PROVENANCE.md DFX-47: the placeholder (DFX-2) of a feature set's first frame is the
// input, as upstream's CopyTextureColor copies it, loaded and clamped as the resolve
// loads it (DFX-46). Alpha is history confidence, initialized as a reset sample
// rather than copied from the input colour.
@fragment
fn ComputePlaceholderPS(VSOut: FullScreenTriangleVSOutput) -> PSOutput
{
    let PixelCoord = vec2<i32>(VSOut.f4PixelPos.xy);
#if TAA_OPTION_MOTION_ADAPTIVE_HISTORY
    let hold = TAA_ADAPTIVE_HOLD_FRAMES;
#else
    let hold = 0.0;
#endif
    return PSOutput(vec4<f32>(SampleCurrColor(PixelCoord), 0.5), vec4<f32>(SampleMotion(PixelCoord), hold, 0.0));
}

@fragment
fn ComputeTemporalAccumulationPS(VSOut: FullScreenTriangleVSOutput) -> PSOutput
{
    let Position = VSOut.f4PixelPos.xy;
    let PixelCoord = vec2<i32>(Position);
    let ViewportSize = cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy;
    let InvSize = cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
    let ViewportDim = vec2<i32>(ViewportSize);

    // PROVENANCE.md DFX-13, DFX-65: the motion of the closest depth in the
    // pixel's 3x3 neighbourhood, which the adaptive depth test reads again.
    let Depths = LoadDepthNeighborhood(PixelCoord, ViewportDim, InvSize);
    let ClosestMotion4 = textureLoad(g_TextureMotion, Depths.ClosestCoord, 0);
    // DFX-70: NDC motion; the depth motion (ZW) is not scaled.
    let ClosestMotion = ClosestMotion4.xy * g_TAA.Attribs.MotionScale;
    let Motion = ClosestMotion * F3NDC_XYZ_TO_UVD_SCALE.xy;
#if TAA_OPTION_MOTION_ADAPTIVE_HISTORY
    let reset_motion = vec4<f32>(ClosestMotion, TAA_ADAPTIVE_HOLD_FRAMES, 0.0);
#else
    let reset_motion = vec4<f32>(ClosestMotion, 0.0, 0.0);
#endif
    // PROVENANCE.md DFX-19: a pixel whose closest motion is under
    // TAA_STILL_MOTION_PIXELS on both axes is still: that motion is
    // projection and interpolation residue, not movement, so the pixel reads
    // its own history. At the pixel's centre the Catmull-Rom / bilinear fetch
    // reduces identically to a single texel load.
    let MotionPx = Motion * ViewportSize;
    let MotionPixels = abs(MotionPx);
    let IsStill = MotionPixels.x < TAA_STILL_MOTION_PIXELS && MotionPixels.y < TAA_STILL_MOTION_PIXELS;
    let PrevPosition = select(Position - MotionPx, Position, IsStill);

    if (!IsInsideScreen_f2(PrevPosition, ViewportSize) || g_TAA.Attribs.ResetAccumulation != 0u) {
        return PSOutput(vec4<f32>(SampleCurrColor(PixelCoord), 0.5), reset_motion);
    }

    // PROVENANCE.md DFX-14: Godot's velocity disocclusion (taa_resolve.glsl
    // get_factor_disocclusion), the share of history rejected by the
    // difference in pixels between this pixel's motion and the previous
    // frame's motion where it was.
    // DFX-65: the previous frame's closest motion (XY) and, under the
    // adaptive history, its holds (ZW), in one load.
    let PrevMotionAndHolds = SamplePrevMotionAndHolds(vec2<i32>(PrevPosition));
    let MotionDiffPixels = (Motion - PrevMotionAndHolds.xy * F3NDC_XYZ_TO_UVD_SCALE.xy) * ViewportSize;
    let MotionDiffRejection = saturate((length(MotionDiffPixels) - TAA_MOTION_DIFF_THRESHOLD_PIXELS) * TAA_MOTION_DIFF_REJECTION_PER_PIXEL);

    var RGBHDRPrevColor: vec4<f32>;
    if (IsStill) {
        RGBHDRPrevColor = max(textureLoad(g_TexturePrevColor, PixelCoord, 0), vec4<f32>(0.0));
    } else {
        RGBHDRPrevColor = SamplePrevColor(PrevPosition);
    }
    let PrevRGB = HDRToSDR(RGBHDRPrevColor.xyz);
    let YCoCgSDRPrevColor = RGBToYCoCg(PrevRGB);

    if (g_TAA.Attribs.SkipRejection != 0u)
    {
        let YCoCgSDRColor = RGBToYCoCg(HDRToSDR(SampleCurrColor(PixelCoord)));
        let RGBHDROutput = SDRToHDR(YCoCgToRGB(mix(YCoCgSDRColor, YCoCgSDRPrevColor, RGBHDRPrevColor.a)));
        return PSOutput(vec4<f32>(RGBHDROutput, ComputeCorrectedAlpha(RGBHDRPrevColor.a, false)), reset_motion);
    }

    let VarianceGamma = ComputeVarianceGamma(length(Motion));
    // The jitter in pixels, which the cross's ramp compensation reads; the
    // reconstruction's weights already hold it (DFX-70).
    let JitterPx = cbCameraAttribs.g_CurrCamera.f2Jitter * F3NDC_XYZ_TO_UVD_SCALE.xy * ViewportSize;
    // DFX-65: the neighbourhood's loads include the pixel's own colour and
    // the jitter-aware 3x3 current-frame reconstruction.
    let PixelStat = ComputePixelStatisticYCoCgSDR(PixelCoord, ViewportDim, JitterPx);
    let YCoCgSDRCurrColor = PixelStat.Filtered;
    // PROVENANCE.md, Motion-adaptive TAA (#792): Filament intersects the
    // variance box with the min/max box, so the history the resolve blends
    // stays within the range of what the neighbourhood holds, which the
    // bicubic history fetch's negative lobes overshoot at an edge.
    var AABBMin = clamp(PixelStat.Mean - VarianceGamma * PixelStat.StdDev, PixelStat.Min, PixelStat.Max);
    var AABBMax = clamp(PixelStat.Mean + VarianceGamma * PixelStat.StdDev, PixelStat.Min, PixelStat.Max);
#if TAA_OPTION_YCOCG_COLOR_SPACE
    // Filament's kMinBoxHalfWidth on chroma axes (Co, Cg) prevents flat-chroma
    // collapse from triggering ClipToAABB ray-casts on rounding noise.
    let BoxCenter = (AABBMin + AABBMax) * 0.5;
    let MinChromaHalf = vec3<f32>(0.0, TAA_MIN_CHROMA_BOX_HALF_WIDTH, TAA_MIN_CHROMA_BOX_HALF_WIDTH);
    AABBMin = min(AABBMin, BoxCenter - MinChromaHalf);
    AABBMax = max(AABBMax, BoxCenter + MinChromaHalf);
#endif
    let RawClamped = ClipToAABB(YCoCgSDRPrevColor, clamp(PixelStat.Mean, AABBMin, AABBMax), AABBMin, AABBMax);
#if TAA_OPTION_YCOCG_COLOR_SPACE
    // Clamp clipped YCoCg history back to the 3x3 RGB neighborhood box before
    // any partial-strength mix so out-of-gamut YCoCg corners cannot leak past
    // the neighborhood's valid RGB range or into SDRToHDR's pole.
    let YCoCgSDRClampedColor = RGBToYCoCg(clamp(YCoCgToRGB(RawClamped), PixelStat.RGBMin, PixelStat.RGBMax));
#else
    let YCoCgSDRClampedColor = RawClamped;
#endif

#if TAA_OPTION_MOTION_ADAPTIVE_HISTORY
    let motion_px_sq = dot(MotionPx, MotionPx);
    let motion_pixels = sqrt(motion_px_sq);
    let disocclusion = AdaptiveDisocclusion(PixelCoord, PrevPosition, motion_pixels, Depths, ClosestMotion4.zw, ViewportDim, InvSize);
    let previous_holds = PrevMotionAndHolds.zw;
    let prev_hold = max(previous_holds.x, 0.0);
    // Negative motion-hold values encode the preceding lighting shift:
    // [-2,-1) darkening or [-3,-2) brightening. Keep this evidence
    // separate from the colour bounds, which can move the other way.
    let prev_shading_down = select(0.0, clamp(-(previous_holds.x + 1.0), 0.0, 1.0), previous_holds.x < -1.0 && previous_holds.x >= -2.0);
    let prev_shading_up = select(0.0, clamp(-(previous_holds.x + 2.0), 0.0, 1.0), previous_holds.x < -2.0);
    // Preserve continuous confidence: an arbitrarily small f32 depth
    // residual must not become a full twelve-frame recovery event.
    var hold = max(max(prev_hold - 1.0, 0.0), disocclusion * TAA_ADAPTIVE_HOLD_FRAMES);
    // The established still-pixel threshold distinguishes motion from
    // projection/interpolation residue (DFX-19), rather than exact != 0.
    // The caller decides camera motion on the host, from the cameras it
    // supplied (TemporalAntiAliasing::camera_moved, PROVENANCE.md).
    if g_TAA.Attribs.CameraMotion != 0u || g_TAA.Attribs.RigidObjectMotion != 0u || !IsStill {
        hold = TAA_ADAPTIVE_HOLD_FRAMES;
    }
    // PROVENANCE.md, Motion-adaptive TAA, responsive inputs: content that
    // changes here without a motion vector of its own. While a pixel is
    // marked its strength is the mask's, and the mask arms its own hold in
    // full. Once the pixel is no longer marked every frame left of that
    // hold is at full strength, so what the content left is rejected
    // however dim it was and however long its trailing edge lay in the
    // neighbourhood after the pixel was last marked.
    let responsive = SampleResponsiveMask(PixelCoord, InvSize);
    let marked = responsive > 0.0;
    let mask_hold = select(max(previous_holds.y - 1.0, 0.0), TAA_ADAPTIVE_HOLD_FRAMES, marked);
    let motion_amount = clamp(motion_px_sq / (TAA_ADAPTIVE_MOTION_THRESHOLD_PIXELS * TAA_ADAPTIVE_MOTION_THRESHOLD_PIXELS), 0.0, 1.0);
    let responsive_strength = select(select(0.0, 1.0, mask_hold > 0.0), responsive, marked);
    let strength = max(max(motion_amount, hold / TAA_ADAPTIVE_HOLD_FRAMES), responsive_strength);
    let box_strength = max(mix(TAA_ADAPTIVE_BOX_STRENGTH, 1.0, strength), disocclusion);
    let alpha_strength = max(mix(TAA_ADAPTIVE_ALPHA_STRENGTH, 1.0, strength), disocclusion);

    // Coherent SDR RGB envelope shift (T-35): detects lighting flickers and
    // moving shadows on a continuous textured/high-contrast surface (such as
    // dark tile grout whose 3x3 span suppresses hull_outlier) without falsely
    // tripping on geometric silhouettes across depth discontinuities, tilted
    // sub-pixel strips/wires present in the 3x3 box corners, or linear ramps.
    let curr_far = cbCameraAttribs.g_CurrCamera.fFarPlaneDepth;
    let curr_inv_range = 1.0 / (cbCameraAttribs.g_CurrCamera.fNearPlaneDepth - curr_far);
    let depth_bounds = vec2<f32>(
        AdaptiveDepth(Depths.Min, curr_far, curr_inv_range),
        AdaptiveDepth(Depths.Max, curr_far, curr_inv_range),
    );
    let depth_min = min(1.0, min(depth_bounds.x, depth_bounds.y));
    let depth_max = max(0.0, max(depth_bounds.x, depth_bounds.y));
    var shading_down = 0.0;
    var shading_up = 0.0;
    // The depth range alone admits a wire and its background at similar
    // distances. Allow rounding in the rasterised depths and their mean
    // (two endpoints, addition and comparison with the rounded centre).
    let same_surface = Depths.PlaneError <= 8.0 * FLT_EPS * abs(Depths.Center);
    if same_surface && depth_max > 0.0 && depth_min >= TAA_SHADING_CHANGE_SURFACE_DEPTH_RATIO * depth_max {
        // Exact algebraic necessary condition (T-35): since PrevCrossMin <= PrevRGB
        // and PrevCrossMax >= PrevRGB, rel_drop_min is bounded above at
        // PrevCrossMin = PrevRGB and rel_rise_max is bounded above at
        // PrevCrossMax = PrevRGB. Skip the 4 history neighbor loads whenever
        // neither bound can reach TAA_SHADING_CHANGE_REL_LOW.
        let rel_low_guard = TAA_SHADING_CHANGE_REL_LOW * 0.9999;
        let drop_bound_scale = max(PrevRGB, vec3<f32>(TAA_SHADING_CHANGE_SCALE_FLOOR));
        let rise_bound_scale = max(PixelStat.CrossRGBMax, vec3<f32>(TAA_SHADING_CHANGE_SCALE_FLOOR));
        let need_drop = any(PrevRGB - PixelStat.CrossRGBMin - vec3<f32>(TAA_SHADING_CHANGE_ABS_FLOOR) > drop_bound_scale * rel_low_guard);
        let need_rise = any(PixelStat.CrossRGBMax - PrevRGB - vec3<f32>(TAA_SHADING_CHANGE_ABS_FLOOR) > rise_bound_scale * rel_low_guard);
        if need_drop || need_rise {
            let HistCenter = select(ClampScreenCoord(vec2<i32>(PrevPosition), ViewportDim), PixelCoord, IsStill);
            let hx0 = max(HistCenter.x - 1, 0);
            let hx1 = HistCenter.x;
            let hx2 = min(HistCenter.x + 1, ViewportDim.x - 1);
            let hy0 = max(HistCenter.y - 1, 0);
            let hy1 = HistCenter.y;
            let hy2 = min(HistCenter.y + 1, ViewportDim.y - 1);
            let p10 = HDRToSDR(clamp(textureLoad(g_TexturePrevColor, vec2<i32>(hx1, hy0), 0).rgb, vec3<f32>(0.0), vec3<f32>(HALF_MAX)));
            let p01 = HDRToSDR(clamp(textureLoad(g_TexturePrevColor, vec2<i32>(hx0, hy1), 0).rgb, vec3<f32>(0.0), vec3<f32>(HALF_MAX)));
            let p21 = HDRToSDR(clamp(textureLoad(g_TexturePrevColor, vec2<i32>(hx2, hy1), 0).rgb, vec3<f32>(0.0), vec3<f32>(HALF_MAX)));
            let p12 = HDRToSDR(clamp(textureLoad(g_TexturePrevColor, vec2<i32>(hx1, hy2), 0).rgb, vec3<f32>(0.0), vec3<f32>(HALF_MAX)));
            let PrevCrossMin = min(PrevRGB, min(min(p10, p01), min(p21, p12)));
            let PrevCrossMax = max(PrevRGB, max(max(p10, p01), max(p21, p12)));
            if need_drop {
                let CurrDropMax = max(PixelStat.RGBMax, PixelStat.CrossRGBMax);
                let drop_min_scale = max(max(PrevCrossMin, PixelStat.CrossRGBMin), vec3<f32>(TAA_SHADING_CHANGE_SCALE_FLOOR));
                let drop_max_scale = max(max(PrevCrossMax, CurrDropMax), vec3<f32>(TAA_SHADING_CHANGE_SCALE_FLOOR));
                let rel_drop_min = max(vec3<f32>(0.0), PrevCrossMin - PixelStat.CrossRGBMin - vec3<f32>(TAA_SHADING_CHANGE_ABS_FLOOR)) / drop_min_scale;
                let rel_drop_max = max(vec3<f32>(0.0), PrevCrossMax - CurrDropMax - vec3<f32>(TAA_SHADING_CHANGE_ABS_FLOOR)) / drop_max_scale;
                let rel_drop_vec = min(rel_drop_min, rel_drop_max);
                let rel_drop = max(rel_drop_vec.r, max(rel_drop_vec.g, rel_drop_vec.b));
                shading_down = smoothstep(TAA_SHADING_CHANGE_REL_LOW, TAA_SHADING_CHANGE_REL_HIGH, rel_drop);
            }
            if need_rise {
                let CurrRiseMin = min(PixelStat.RGBMin, PixelStat.CrossRGBMin);
                let rise_min_scale = max(max(PrevCrossMin, CurrRiseMin), vec3<f32>(TAA_SHADING_CHANGE_SCALE_FLOOR));
                let rise_max_scale = max(max(PrevCrossMax, PixelStat.CrossRGBMax), vec3<f32>(TAA_SHADING_CHANGE_SCALE_FLOOR));
                let rel_rise_min = max(vec3<f32>(0.0), CurrRiseMin - PrevCrossMin - vec3<f32>(TAA_SHADING_CHANGE_ABS_FLOOR)) / rise_min_scale;
                let rel_rise_max = max(vec3<f32>(0.0), PixelStat.CrossRGBMax - PrevCrossMax - vec3<f32>(TAA_SHADING_CHANGE_ABS_FLOOR)) / rise_max_scale;
                let rel_rise_vec = min(rel_rise_min, rel_rise_max);
                let rel_rise = max(rel_rise_vec.r, max(rel_rise_vec.g, rel_rise_vec.b));
                shading_up = smoothstep(TAA_SHADING_CHANGE_REL_LOW, TAA_SHADING_CHANGE_REL_HIGH, rel_rise);
            }
        }
    }

    let HullRGB = clamp(PrevRGB, PixelStat.RGBMin, PixelStat.RGBMax);
    let hull_overshoot = length(PrevRGB - HullRGB);
    let local_span = length(PixelStat.RGBMax - PixelStat.RGBMin);
    let hull_span = local_span * TAA_ADAPTIVE_HULL_SPAN_SCALE;
    let hull_outlier = smoothstep(hull_span + TAA_ADAPTIVE_HULL_MARGIN_LOW, hull_span + TAA_ADAPTIVE_HULL_MARGIN_HIGH, hull_overshoot);
    // A thin object can miss the entire footprint on two successive
    // jitter phases. Confirm the third excursion in the same direction.
    // Use the dominant channel so an equal-luma hue change still counts.
    // Negative mask-hold values are exact in f16: -1/-2 for one fall/rise,
    // -3/-4 for two or more. A positive mask hold always wins.
    let delta = PrevRGB - HullRGB;
    let dominant = select(delta.g, delta.r, abs(delta.r) >= abs(delta.g));
    let falling = select(delta.b, dominant, abs(dominant) >= abs(delta.b)) > 0.;
    let prior = -previous_holds.y;
    let previous_fall = prior == 1.0 || prior == 3.0;
    let same_side = prior > 0.0 && previous_fall == falling;
    // A fractional disocclusion must not turn an unconfirmed miss
    // into full rejection. Retain fast response at full strength.
    let confirmed_outlier = hull_outlier * select(strength, 1.0, prior > 2.0 && same_side);
    // A partial result inside the rounding margin must not arm a
    // subsequent unrelated change on a flat binary16 surface.
    let pending_hull = select(0.0, select(-2.0, -1.0, falling) - select(0.0, 2.0, same_side), hull_outlier == 1.0);
    let stored_mask = select(pending_hull, mask_hold, mask_hold > 0.0);
    let confirmed_shading = mix(
        max(min(prev_shading_down, shading_down), min(prev_shading_up, shading_up)),
        max(shading_down, shading_up),
        select(strength, 1.0, marked),
    );
    // Apply coherent shading pull only where local contrast suppressed
    // hull_outlier so flat regions retain the outer clamp while dark
    // grout and textured edges track smooth tiles in lockstep.
    let shading_residual = max(confirmed_shading - confirmed_outlier, 0.0);
    let hull_history = mix(YCoCgSDRPrevColor, RGBToYCoCg(HullRGB), confirmed_outlier * TAA_ADAPTIVE_HULL_STRENGTH);
    let boxed_history = mix(hull_history, YCoCgSDRClampedColor, box_strength);
    let history = mix(boxed_history, YCoCgSDRCurrColor, shading_residual * TAA_ADAPTIVE_SHADING_STRENGTH);
    let current_weight = (1.0 - g_TAA.Attribs.TemporalStabilityFactor) * alpha_strength;
    let rejection = max(disocclusion, shading_residual * TAA_ADAPTIVE_SHADING_REJECTION);
    let Alpha = min(RGBHDRPrevColor.a, max(1.0 - current_weight - MotionDiffRejection, 0.0)) * (1.0 - rejection);
    // D-219: preserve a constant channel exactly. Near bounded one,
    // the inverse curve amplifies even one rounding step. Select the
    // current sample so this cannot restore rejected history.
    let constant = (PrevRGB == PixelStat.RGBMin) & (PrevRGB == PixelStat.RGBMax);
    let blended = SDRToHDR(YCoCgToRGB(mix(YCoCgSDRCurrColor, history, Alpha)));
    let output = select(blended, PixelStat.CenterHDR, constant);
    var pending_code = 0.0;
    if shading_down >= shading_up && shading_down > 0.0 {
        pending_code = -1.0 - shading_down;
    } else if shading_up > 0.0 {
        pending_code = -2.0 - shading_up;
    }
    let stored_hold = select(pending_code, hold, hold > 0.0);
    return PSOutput(vec4<f32>(output, ComputeCorrectedAlpha(Alpha, false)), vec4<f32>(ClosestMotion, stored_hold, stored_mask));
#else
    var DepthFactor = 1.0;
    if (!IsStill) {
        DepthFactor = ComputeDepthDisocclusion(Position, Depths.Center, PrevPosition);
    }
    let Alpha = min(RGBHDRPrevColor.a * DepthFactor, max(ComputeMaxAlpha(IsStill) - MotionDiffRejection, 0.0));
    let RGBHDROutput = SDRToHDR(YCoCgToRGB(mix(YCoCgSDRCurrColor, YCoCgSDRClampedColor, Alpha)));
    return PSOutput(vec4<f32>(RGBHDROutput, ComputeCorrectedAlpha(Alpha, IsStill)), reset_motion);
#endif
}
