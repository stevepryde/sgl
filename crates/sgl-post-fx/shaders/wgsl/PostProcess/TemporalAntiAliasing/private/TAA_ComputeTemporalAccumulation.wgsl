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
// cbCameraAttribs.g_PrevCamera.
struct CameraAttribsPair
{
    g_CurrCamera: CameraAttribs,
    g_PrevCamera: CameraAttribs,
}
@group(0) @binding(0) var<uniform> cbCameraAttribs: CameraAttribsPair;

// cbuffer cbTemporalAntiAliasingAttribs
@group(0) @binding(1) var<uniform> g_TAAAttribs: TemporalAntiAliasingAttribs;

@group(0) @binding(2) var g_TextureCurrColor: texture_2d<f32>;
@group(0) @binding(3) var g_TexturePrevColor: texture_2d<f32>;
// PROVENANCE.md DFX-13: the motion vectors, of which the resolve finds the closest.
@group(0) @binding(4) var g_TextureMotion: texture_2d<f32>;
@group(0) @binding(5) var g_TextureCurrDepth: texture_2d<f32>;
// PROVENANCE.md DFX-65: the caller's previous depth buffer, a depth texture.
@group(0) @binding(6) var g_TexturePrevDepth: texture_depth_2d;

@group(0) @binding(7) var g_TexturePrevColor_sampler: sampler;

// PROVENANCE.md DFX-14: the previous frame's closest motion vectors.
@group(0) @binding(8) var g_TexturePrevMotion: texture_2d<f32>;

// PROVENANCE.md DFX-13: the depth buffer, in which the closest motion is found.
// WGSL: the depth buffer binds as a depth texture.
@group(0) @binding(9) var g_TextureDepth: texture_depth_2d;

// PROVENANCE.md, Motion-adaptive TAA: the responsive masks, bound only
// where the caller gives them (TAA_OPTION_RESPONSIVE_MASKS masks, 0..=2).
#if TAA_OPTION_RESPONSIVE_MASKS > 0
@group(0) @binding(10) var g_TextureResponsiveMask0: texture_2d<f32>;
#endif
#if TAA_OPTION_RESPONSIVE_MASKS > 1
@group(0) @binding(11) var g_TextureResponsiveMask1: texture_2d<f32>;
#endif

struct PixelStatistic
{
    Mean:     vec3<f32>,
    Variance: vec3<f32>,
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
    RGBMin:   vec3<f32>,
    RGBMax:   vec3<f32>,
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
}

fn RGBToYCoCg(RGB: vec3<f32>) -> vec3<f32>
{
    // float Y  = dot(float3(+0.25, +0.50, +0.25), RGB);
    // float Co = dot(float3(+0.50, +0.00, -0.50), RGB);
    // float Cg = dot(float3(-0.25, +0.50, -0.25), RGB);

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
    // float R = dot(float3(+1.0, +1.0, -1.0), YCoCg);
    // float G = dot(float3(+1.0, +0.0, +1.0), YCoCg);
    // float B = dot(float3(+1.0, -1.0, -1.0), YCoCg);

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
    return clamp(HlslLoad(g_TextureCurrColor, PixelCoord, 0).rgb, vec3<f32>(0.0), vec3<f32>(HALF_MAX));
}

fn SampleCurrDepth(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoad(g_TextureCurrDepth, PixelCoord, 0).x;
}

fn SamplePrevDepth(PixelCoord: vec2<i32>) -> f32
{
    return LoadPreviousDepth(g_TexturePrevDepth, PixelCoord);
}

// PROVENANCE.md DFX-13: ComputeClosestMotion.fx's SampleDepth, SampleMotion and, in
// LoadDepthNeighborhood, SampleClosestMotion.
fn SampleDepth(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoadDepth(g_TextureDepth, PixelCoord, 0);
}

fn SampleMotion(PixelCoord: vec2<i32>) -> vec2<f32>
{
    return HlslLoad(g_TextureMotion, PixelCoord, 0).xy;
}

// ComputeClosestMotion.fx's search, which also keeps the pixel's own depth
// and the neighbourhood's range (DFX-65).
fn LoadDepthNeighborhood(PixelCoord: vec2<i32>) -> DepthNeighborhood
{
    var ClosestDepth: f32 = DepthFarPlane;
    var ClosestCoord = PixelCoord;
    var Center = 0.0;
    var MinDepth = 1.0;
    var MaxDepth = 0.0;
    // DFX-42: neighbours clamp to the screen, as the clamp-to-edge samplers of Godot's and Bevy's
    // closest-velocity searches do. An out-of-bounds load returns 0, the nearest conventional
    // depth, whose motion would load as 0 too.
    let Dimension = vec2<i32>(textureDimensions(g_TextureDepth));

    const SearchRadius = 1;
    for (var x = -SearchRadius; x <= SearchRadius; x++)
    {
        for (var y = -SearchRadius; y <= SearchRadius; y++)
        {
            let Coord = ClampScreenCoord(PixelCoord + vec2<i32>(x, y), Dimension);
            let NeighborDepth = SampleDepth(Coord);
            MinDepth = min(MinDepth, NeighborDepth);
            MaxDepth = max(MaxDepth, NeighborDepth);
            if (x == 0 && y == 0)
            {
                Center = NeighborDepth;
            }
#if POSTFX_OPTION_INVERTED_DEPTH
            if (NeighborDepth > ClosestDepth)
#else
            if (NeighborDepth < ClosestDepth)
#endif
            {
                ClosestCoord = Coord;
                ClosestDepth = NeighborDepth;
            }
        }
    }

    return DepthNeighborhood(Center, MinDepth, MaxDepth, ClosestCoord);
}

// PROVENANCE.md DFX-14: the previous frame's closest motion, NDC, in XY; its
// holds in ZW under the adaptive history.
fn SamplePrevMotionAndHolds(PixelCoord: vec2<i32>) -> vec4<f32>
{
    return HlslLoad(g_TexturePrevMotion, PixelCoord, 0);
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
    let LinearDepthCurr  = abs(DepthToCameraZ(CurrDepth, cbCameraAttribs.g_PrevCamera.mProj));
    let LinearDepthPrev  = abs(DepthToCameraZ(PrevDepth, cbCameraAttribs.g_PrevCamera.mProj));
    let MaxLinearDepth   = max(LinearDepthCurr, LinearDepthPrev);
    let LinearDepthDelta = abs(LinearDepthCurr - LinearDepthPrev);
    return exp(-LinearDepthDelta / max(MaxLinearDepth, 1e-6));
}

fn ComputeDepthDisocclusion(Position: vec2<f32>, PrevPosition: vec2<f32>) -> f32
{
    let PrevPositioni = vec2<i32>(PrevPosition);
    let CurrDepth = SampleCurrDepth(vec2<i32>(Position));
    // PROVENANCE.md DFX-32: a surface the previous camera could not see (its
    // reprojected depth at or nearer than that camera's near plane) is
    // disoccluded.
    if (IsAtOrNearerThanNearPlane(CurrDepth, cbCameraAttribs.g_PrevCamera.fNearPlaneDepth, cbCameraAttribs.g_PrevCamera.fFarPlaneDepth)) {
        return 0.0;
    }
    var Disocclusion = 0.0;
    // DFX-42: neighbours clamp to the screen, as the closest-motion search's do.
    let Dimension = vec2<i32>(textureDimensions(g_TexturePrevDepth));

    const SearchRadius = 1;
    for (var y = -SearchRadius; y <= SearchRadius; y++)
    {
        for (var x = -SearchRadius; x <= SearchRadius; x++)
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

// Exact 4-term Blackman-Harris window with radius 1.0 pixel (MJP / Karis 2014):
// w(0) = 1.0, w(r >= 1.0) = 0.0, so unjittered frames (J_px == 0) reconstruct
// the center sample identically with zero neighbor bleed, while jittered frames
// reconstruct the unjittered pixel center smoothly from the 3x3 taps.
fn BlackmanHarris1D(dist: f32) -> f32
{
    if (dist >= 1.0) {
        return 0.0;
    }
    let x = 1.0 - dist;
    return saturate(
        0.35875
        - 0.48829 * cos(M_PI * x)
        + 0.14128 * cos(2.0 * M_PI * x)
        - 0.01168 * cos(3.0 * M_PI * x)
    );
}

// Welford's online algorithm:
//  https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
// PixelCoord is on the screen, so its own texel is the neighbourhood's centre.
fn ComputePixelStatisticYCoCgSDR(PixelCoord: vec2<i32>) -> PixelStatistic
{
    var Desc: PixelStatistic;
    var WeightSum = 0.0;
    var M1 = vec3<f32>(0.0, 0.0, 0.0);
    var M2 = vec3<f32>(0.0, 0.0, 0.0);
    var CrossMin = vec3<f32>(HALF_MAX);
    var CrossMax = vec3<f32>(-HALF_MAX);
    var BoxMin = vec3<f32>(HALF_MAX);
    var BoxMax = vec3<f32>(-HALF_MAX);
    var RGBMin = vec3<f32>(HALF_MAX);
    var RGBMax = vec3<f32>(-HALF_MAX);
    var CenterRGBSDR = vec3<f32>(0.0);

    // Rasterized pixel offset caused by NDC jitter:
    // J_px = vec2(f2Jitter.x * 0.5, -f2Jitter.y * 0.5) * ViewportSize.xy.
    // Texel PixelCoord + offset therefore sampled the unjittered image at
    // offset - J_px relative to PixelCoord's center.
    let JitterPx = cbCameraAttribs.g_CurrCamera.f2Jitter
        * F3NDC_XYZ_TO_UVD_SCALE.xy
        * cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy;
    var FilteredSum = vec3<f32>(0.0);
    var FilterWeightSum = 0.0;
    let ViewportDim = vec2<i32>(cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);

    const StatisticRadius = 1;
    for (var x = -StatisticRadius; x <= StatisticRadius; x++)
    {
        for (var y = -StatisticRadius; y <= StatisticRadius; y++)
        {
            let Location = ClampScreenCoord(PixelCoord + vec2<i32>(x, y), ViewportDim);
            let HDRColor = SampleCurrColor(Location);
            let RGBSDR = HDRToSDR(HDRColor);
            let SDRColor = RGBToYCoCg(RGBSDR);
            if (x == 0 && y == 0) {
                CenterRGBSDR = RGBSDR;
            }
            RGBMin = min(RGBMin, RGBSDR);
            RGBMax = max(RGBMax, RGBSDR);
            let d = vec2<f32>(f32(x), f32(y)) - JitterPx;
            let Wf = BlackmanHarris1D(length(d));
            FilteredSum += RGBSDR * Wf;
            FilterWeightSum += Wf;
#if TAA_OPTION_GAUSSIAN_WEIGHTING
            let Weight = exp(-3.0 * dot(d, d) / ((f32(StatisticRadius) + 1.0) * (f32(StatisticRadius) + 1.0)));
#else
            let Weight = 1.0;
#endif

            M1 += SDRColor * Weight;
            M2 += SDRColor * SDRColor * Weight;
            WeightSum += Weight;
            BoxMin = min(BoxMin, SDRColor);
            BoxMax = max(BoxMax, SDRColor);
            if (x == 0 || y == 0) {
                CrossMin = min(CrossMin, SDRColor);
                CrossMax = max(CrossMax, SDRColor);
            }
        }
    }

    let ReconstructedRGB = select(CenterRGBSDR, FilteredSum / FilterWeightSum, FilterWeightSum > 1e-4);
    let DeringedRGB = clamp(ReconstructedRGB, RGBMin, RGBMax);
    Desc.Filtered = RGBToYCoCg(DeringedRGB);
    Desc.RGBMin = RGBMin;
    Desc.RGBMax = RGBMax;
    Desc.Min = mix(CrossMin, BoxMin, 0.5);
    Desc.Max = mix(CrossMax, BoxMax, 0.5);
    Desc.Mean = M1 / WeightSum;
    Desc.Variance = M2 / WeightSum - (Desc.Mean * Desc.Mean);
    Desc.StdDev = sqrt(max(Desc.Variance, vec3<f32>(0.0)));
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
    return 1.0 - (1.0 - g_TAAAttribs.TemporalStabilityFactor) * TAA_ADAPTIVE_ALPHA_STRENGTH;
#else
    // PROVENANCE.md DFX-19: still pixels accumulate up to TAA_STILL_HISTORY_FACTOR.
    return select(g_TAAAttribs.TemporalStabilityFactor, TAA_STILL_HISTORY_FACTOR, IsStill);
#endif
}

fn ComputeCorrectedAlpha(Alpha: f32, IsStill: bool) -> f32
{
    return min(ComputeMaxAlpha(IsStill), saturate(1.0 / (2.0 - Alpha)));
}


// Normalize either depth convention into Filament's near=1, far=0 space.
fn AdaptiveDepth(depth:f32, camera:CameraAttribs)->f32 {
    return (depth-camera.fFarPlaneDepth)/(camera.fNearPlaneDepth-camera.fFarPlaneDepth);
}
// The surface's own previous depth, normalized: its current view Z plus the
// depth motion it supplies (motion Z, previous minus current view Z, valid
// where W > 0), projected by the previous camera. At or beyond the near
// plane (1 or more) where the motion is invalid or the surface was on or
// behind the previous camera's plane (DFX-32), so it is never usable.
// `depth` is the pixel's own depth (DFX-65).
fn AdaptiveMotionExpectedDepth(p:vec2<i32>,depth:f32)->f32 {
    let depth_motion=HlslLoad(g_TextureMotion,p,0).zw;
    let previous_projection=cbCameraAttribs.g_PrevCamera.mProj;
    let previous_z=DepthToCameraZ(depth,cbCameraAttribs.g_CurrCamera.mProj)+depth_motion.x;
    let previous_w=previous_projection[2][3]*previous_z+previous_projection[3][3];
    if !(depth_motion.y>0.) || !(previous_w>0.) {
        return 1.;
    }
    return AdaptiveDepth(CameraZToDepth(previous_z,previous_projection),cbCameraAttribs.g_PrevCamera);
}
// Evidence that history belongs to a different surface than one expected at
// `expected`: Filament's two-sided jitter-explainable test.
fn AdaptiveEvidence(expected:f32,history:f32,history_min:f32,history_max:f32,jitter_explainable:f32)->f32 {
    let evidence=abs(history-expected)-jitter_explainable;
    return min(evidence,max(expected-history_max,history_min-expected));
}
// Current raw depth and previous raw depth have different jittered grids.
// Both neighborhoods bound subpixel depth changes. History is consistent when
// it matches either expected previous depth: the context's camera-only
// reprojection (exact in f32, for static surfaces) or the surface's own depth
// motion (for surfaces whose view depth changed otherwise). Filament instead
// skips the test on object motion (PROVENANCE.md, Motion-adaptive TAA).
// `depths` is the current depth's neighbourhood of the pixel (DFX-65), whose
// bounds normalize to the neighbourhood's: the normalization is monotonic.
fn AdaptiveDisocclusion(position:vec2<f32>,previous_position:vec2<f32>,motion_pixels:f32,depths:DepthNeighborhood)->f32 {
    let camera=cbCameraAttribs.g_CurrCamera;
    let previous_camera=cbCameraAttribs.g_PrevCamera;
    let size=vec2<i32>(camera.f4ViewportSize.xy);
    let jitter_delta=(previous_camera.f2Jitter-camera.f2Jitter)*F3NDC_XYZ_TO_UVD_SCALE.xy;
    let history_position=previous_position+jitter_delta*camera.f4ViewportSize.xy;
    // The stable history coordinate was already viewport-checked. Jitter
    // alignment may move a border depth tap just outside its raw grid;
    // clamp it as Filament's depth sampler does, rather than declaring a
    // disocclusion and flashing the current border sample.
    let p=vec2<i32>(position);
    let h=ClampScreenCoord(vec2<i32>(floor(history_position)),size);
    // The context's sentinel for a point on/behind the previous camera
    // is its near depth (DFX-32), never usable previous-frame history.
    let camera_expected=AdaptiveDepth(SampleCurrDepth(p),previous_camera);
    let motion_expected=AdaptiveMotionExpectedDepth(p,depths.Center);
    if camera_expected>=1. && motion_expected>=1. {
        return 1.;
    }
    let current_bounds=vec2(AdaptiveDepth(depths.Min,camera),AdaptiveDepth(depths.Max,camera));
    let current_min=min(1.,min(current_bounds.x,current_bounds.y));
    let current_max=max(0.,max(current_bounds.x,current_bounds.y));
    // The history's own texel, `h`, is its neighbourhood's centre.
    var history=0.;
    var history_min=1.;
    var history_max=0.;
    const DEPTH_RADIUS:i32=1;
    for (var y=-DEPTH_RADIUS;y<=DEPTH_RADIUS;y++) {
        for (var x=-DEPTH_RADIUS;x<=DEPTH_RADIUS;x++) {
            let previous=AdaptiveDepth(SamplePrevDepth(ClampScreenCoord(h+vec2(x,y),size)),previous_camera);
            if x==0 && y==0 {
                history=previous;
            }
            history_min=min(history_min,previous);
            history_max=max(history_max,previous);
        }
    }
    // The sky is categorical (#791): the caller writes the far plane's exact
    // depth for it, which normalizes to exactly 0 under either convention,
    // so sky where no texel of the previous neighbourhood was, or a
    // neighbourhood with no sky where every previous texel was sky, is a
    // disocclusion however little the depths differ. Requiring the whole
    // neighbourhood keeps jitter at a silhouette from flipping it.
    if (current_max==0. && history_min>0.) || (current_min>0. && history_max==0.) {
        return 1.;
    }
    let jitter_explainable=(current_max-current_min)*(1.-smoothstep(TAA_ADAPTIVE_DEPTH_FADE_START_PIXELS,TAA_ADAPTIVE_DEPTH_FADE_END_PIXELS,motion_pixels));
    // Normalized depths lie in [0, 1]: an evidence of 1 rejects fully.
    var evidence=1.;
    if camera_expected<1. {
        evidence=AdaptiveEvidence(camera_expected,history,history_min,history_max,jitter_explainable);
    }
    if motion_expected<1. {
        evidence=min(evidence,AdaptiveEvidence(motion_expected,history,history_min,history_max,jitter_explainable));
    }
    return smoothstep(0.,TAA_ADAPTIVE_DEPTH_THRESHOLD,max(0.,evidence));
}

// PROVENANCE.md, Motion-adaptive TAA, responsive inputs: the largest value
// of the responsive masks over the pixel's 3x3 neighbourhood (clamped to the
// screen), 0 without one: how much of the content within its neighbourhood
// changes without a motion vector of its own. AMD's FSR dilates its reactive
// and transparency-and-composition masks the same way before it uses them
// (FidelityFX SDK 1.1.4, ffx_fsr3upscaler_prepare_reactivity.h
// DilateReactiveMasks; ffx_fsr2_depth_clip.h PreProcessReactiveMasks), so a
// pixel at the jittered edge of still marked content, which its own sample
// hits on some phases only, sees the content on every phase through a
// neighbour.
fn SampleResponsiveMask(PixelCoord: vec2<i32>) -> f32 {
    var mask=0.;
#if TAA_OPTION_RESPONSIVE_MASKS > 0
    let Dimension=vec2<i32>(cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);
    // The 3x3 neighbourhood: nine loads of each mask.
    const DilationRadius=1;
    for (var y=-DilationRadius;y<=DilationRadius;y++) {
        for (var x=-DilationRadius;x<=DilationRadius;x++) {
            let Coord=ClampScreenCoord(PixelCoord+vec2<i32>(x,y),Dimension);
            mask=max(mask,HlslLoad(g_TextureResponsiveMask0,Coord,0).x);
#if TAA_OPTION_RESPONSIVE_MASKS > 1
            mask=max(mask,HlslLoad(g_TextureResponsiveMask1,Coord,0).x);
#endif
        }
    }
#endif
    return saturate(mask);
}
struct PSOutput {
    @location(0) Color:vec4<f32>,
    // XY: NDC motion; Z: adaptive recovery hold (zero for legacy); W: the
    // responsive masks' recovery hold (zero for legacy).
    @location(1) ClosestMotion:vec4<f32>,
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
    let hold=TAA_ADAPTIVE_HOLD_FRAMES;
#else
    let hold=0.;
#endif
    return PSOutput(vec4<f32>(SampleCurrColor(PixelCoord),0.5),vec4(SampleMotion(PixelCoord),hold,0.));
}

@fragment
fn ComputeTemporalAccumulationPS(VSOut: FullScreenTriangleVSOutput) -> PSOutput
{
    let Position = VSOut.f4PixelPos.xy;
    // PROVENANCE.md DFX-13, DFX-65: the motion of the closest depth in the
    // pixel's 3x3 neighbourhood, which the adaptive depth test reads again.
    let Depths = LoadDepthNeighborhood(vec2<i32>(Position.xy));
    let ClosestMotion = SampleMotion(Depths.ClosestCoord);
    let Motion = ClosestMotion * F3NDC_XYZ_TO_UVD_SCALE.xy;
#if TAA_OPTION_MOTION_ADAPTIVE_HISTORY
    let reset_motion=vec4(ClosestMotion,TAA_ADAPTIVE_HOLD_FRAMES,0.);
#else
    let reset_motion=vec4(ClosestMotion,0.,0.);
#endif
    // PROVENANCE.md DFX-19: a pixel whose closest motion is under
    // TAA_STILL_MOTION_PIXELS on both axes is still: that motion is
    // projection and interpolation residue, not movement, so the pixel reads
    // its own history. Reprojecting by it would put every history read a
    // fraction of a texel off, where the Catmull-Rom fetch over- and
    // undershoots a little each frame and the relaxed rectification at rest
    // lets the error accumulate. At the pixel's centre the fetch returns
    // the texel exactly.
    let MotionPixels = abs(Motion * cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);
    let IsStill = MotionPixels.x < TAA_STILL_MOTION_PIXELS && MotionPixels.y < TAA_STILL_MOTION_PIXELS;
    let PrevPosition = select(Position.xy - Motion * cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy, Position.xy, IsStill);

    if (!IsInsideScreen_f2(PrevPosition, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy) || g_TAAAttribs.ResetAccumulation != 0u) {
        return PSOutput(vec4<f32>(SampleCurrColor(vec2<i32>(Position)), 0.5), reset_motion);
    }

    // PROVENANCE.md DFX-14: Godot's velocity disocclusion (taa_resolve.glsl
    // get_factor_disocclusion), the share of history rejected by the
    // difference in pixels between this pixel's motion and the previous
    // frame's motion where it was.
    // DFX-65: the previous frame's closest motion (XY) and, under the
    // adaptive history, its holds (ZW), in one load.
    let PrevMotionAndHolds = SamplePrevMotionAndHolds(vec2<i32>(PrevPosition));
    let MotionDiffPixels = (Motion - PrevMotionAndHolds.xy * F3NDC_XYZ_TO_UVD_SCALE.xy) * cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy;
    let MotionDiffRejection = saturate((length(MotionDiffPixels) - TAA_MOTION_DIFF_THRESHOLD_PIXELS) * TAA_MOTION_DIFF_REJECTION_PER_PIXEL);

    let RGBHDRPrevColor = SamplePrevColor(PrevPosition);
    let YCoCgSDRPrevColor = RGBToYCoCg(HDRToSDR(RGBHDRPrevColor.xyz));

    if (g_TAAAttribs.SkipRejection != 0u)
    {
        let YCoCgSDRColor = RGBToYCoCg(HDRToSDR(SampleCurrColor(vec2<i32>(Position))));
        let RGBHDROutput = SDRToHDR(YCoCgToRGB(mix(YCoCgSDRColor, YCoCgSDRPrevColor, RGBHDRPrevColor.a)));
        return PSOutput(vec4<f32>(RGBHDROutput, ComputeCorrectedAlpha(RGBHDRPrevColor.a, false)), reset_motion);
    }

    let VarianceGamma = ComputeVarianceGamma(length(Motion));
    // DFX-65: the neighbourhood's loads include the pixel's own colour and
    // the jitter-aware 3x3 current-frame reconstruction.
    let PixelStat = ComputePixelStatisticYCoCgSDR(vec2<i32>(Position.xy));
    let YCoCgSDRCurrColor = PixelStat.Filtered;
    // PROVENANCE.md, Motion-adaptive TAA (#792): Filament intersects the
    // variance box with the min/max box, so the history the resolve blends
    // stays within the range of what the neighbourhood holds, which the
    // bicubic history fetch's negative lobes overshoot at an edge. Clamping
    // the variance box's corners into the min/max box is that intersection,
    // and the nearest point of the min/max box where they do not meet, so
    // the box never inverts.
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
    let motion_pixels=length(Motion*cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);
    let disocclusion=AdaptiveDisocclusion(Position,PrevPosition,motion_pixels,Depths);
    let previous_holds=PrevMotionAndHolds.zw;
    let prev_hold=max(previous_holds.x,0.);
    let prev_hull_outlier=max(-previous_holds.x,0.);
    // Preserve continuous confidence: an arbitrarily small f32 depth
    // residual must not become a full twelve-frame recovery event.
    var hold=max(max(prev_hold-1.,0.),disocclusion*TAA_ADAPTIVE_HOLD_FRAMES);
    // The established still-pixel threshold distinguishes motion from
    // projection/interpolation residue (DFX-19), rather than exact != 0.
    // The caller decides camera motion on the host, from the cameras it
    // supplied (TemporalAntiAliasing::camera_moved, PROVENANCE.md).
    if g_TAAAttribs.CameraMotion!=0u || g_TAAAttribs.RigidObjectMotion!=0u || !IsStill {
        hold=TAA_ADAPTIVE_HOLD_FRAMES;
    }
    // PROVENANCE.md, Motion-adaptive TAA, responsive inputs: content that
    // changes here without a motion vector of its own. While a pixel is
    // marked its strength is the mask's, and the mask arms its own hold in
    // full. Once the pixel is no longer marked every frame left of that
    // hold is at full strength, so what the content left is rejected
    // however dim it was and however long its trailing edge lay in the
    // neighbourhood after the pixel was last marked.
    let responsive=SampleResponsiveMask(vec2<i32>(Position));
    let marked=responsive>0.;
    let mask_hold=select(max(previous_holds.y-1.,0.),TAA_ADAPTIVE_HOLD_FRAMES,marked);
    // Filament's sky override (taa.mat farness) is not ported: depth's
    // magnitude does not select the strength (PROVENANCE.md, Motion-adaptive
    // TAA). The camera test, the rigid signal, the hold and disocclusion
    // restore rejection over the sky and far surfaces as elsewhere.
    let motion_amount=clamp(motion_pixels*motion_pixels/(TAA_ADAPTIVE_MOTION_THRESHOLD_PIXELS*TAA_ADAPTIVE_MOTION_THRESHOLD_PIXELS),0.,1.);
    let responsive_strength=select(select(0.,1.,mask_hold>0.),responsive,marked);
    let strength=max(max(motion_amount,hold/TAA_ADAPTIVE_HOLD_FRAMES),responsive_strength);
    let box_strength=max(mix(TAA_ADAPTIVE_BOX_STRENGTH,1.,strength),disocclusion);
    let alpha_strength=max(mix(TAA_ADAPTIVE_ALPHA_STRENGTH,1.,strength),disocclusion);
    let PrevRGB=YCoCgToRGB(YCoCgSDRPrevColor);
    let HullRGB=clamp(PrevRGB,PixelStat.RGBMin,PixelStat.RGBMax);
    let hull_overshoot=length(PrevRGB-HullRGB);
    let local_span=length(PixelStat.RGBMax-PixelStat.RGBMin);
    let hull_span=local_span*TAA_ADAPTIVE_HULL_SPAN_SCALE;
    let hull_outlier=smoothstep(hull_span+TAA_ADAPTIVE_HULL_MARGIN_LOW,hull_span+TAA_ADAPTIVE_HULL_MARGIN_HIGH,hull_overshoot);
    // Require two consecutive frames outside the 3x3 RGB hull at rest (hold == 0)
    // before applying the outer-hull pull: a stationary sub-pixel feature whose
    // 3x3 misses on one Halton phase keeps Filament's single 0.10 box instead
    // of dropping in half, while a departed surface stays outside every frame
    // and clears within the 12-frame hold. During an active hold (motion or
    // disocclusion), outlier rejection applies immediately.
    let confirmed_outlier=select(min(prev_hull_outlier,hull_outlier),hull_outlier,hold>0.);
    let hull_history=mix(YCoCgSDRPrevColor,RGBToYCoCg(HullRGB),confirmed_outlier*TAA_ADAPTIVE_HULL_STRENGTH);
    let history=mix(hull_history,YCoCgSDRClampedColor,box_strength);
    let current_weight=(1.-g_TAAAttribs.TemporalStabilityFactor)*alpha_strength;
    // PROVENANCE.md, Motion-adaptive TAA, disocclusion and confidence (#972):
    // disocclusion is the share of history that belongs to another surface,
    // so it scales the weight history keeps, as upstream's DepthFactor
    // scales its Alpha, and the confidence stored below counts only the
    // history kept: 0.5 after a whole disocclusion, a reset pixel's. It is
    // applied once, to the weight; pulling the history towards the current
    // colour as well would attenuate a partial disocclusion twice.
    let Alpha=min(RGBHDRPrevColor.a,max(1.-current_weight-MotionDiffRejection,0.))*(1.-disocclusion);
    let output=SDRToHDR(YCoCgToRGB(mix(YCoCgSDRCurrColor,history,Alpha)));
    let stored_hold=select(-hull_outlier,hold,hold>0.);
    return PSOutput(vec4(output,ComputeCorrectedAlpha(Alpha,false)),vec4(ClosestMotion,stored_hold,mask_hold));
#else
    // PROVENANCE.md DFX-14: Godot adds the rejection to its current weight
    // (blend_factor = RPC_16 + factor_disocclusion), so history keeps at most
    // the cap less the rejection. DiligentFX's confidence still ramps the
    // weight up after a reset, and the rejection does not compound with it.
    // PROVENANCE.md DFX-19: nothing moved at a still pixel, and the depth buffers differ only by
    // their jitter, which on sub-pixel geometry would reject its history every few frames.
    // The adaptive history has its own depth test (AdaptiveDisocclusion).
    let DepthFactor = select(ComputeDepthDisocclusion(Position, PrevPosition), 1.0, IsStill);
    let Alpha = min(RGBHDRPrevColor.a * DepthFactor, max(ComputeMaxAlpha(IsStill) - MotionDiffRejection, 0.0));
    let RGBHDROutput = SDRToHDR(YCoCgToRGB(mix(YCoCgSDRCurrColor, YCoCgSDRClampedColor, Alpha)));
    return PSOutput(vec4<f32>(RGBHDROutput, ComputeCorrectedAlpha(Alpha, IsStill)), reset_motion);
#endif
}
