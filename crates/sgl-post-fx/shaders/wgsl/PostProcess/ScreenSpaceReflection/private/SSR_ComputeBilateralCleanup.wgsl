// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeBilateralCleanup.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.

#include "ScreenSpaceReflectionStructures.fxh"
#include "BasicStructures.fxh"
#include "SSR_Common.fxh"
#include "SSR_DenoiserTiles.fxh"
#include "FullScreenTriangleVSOutput.fxh"

// cbuffer cbCameraAttribs
@group(0) @binding(0) var<uniform> g_Camera: CameraAttribs;

// cbuffer cbScreenSpaceReflectionAttribs, with the spatial weights (DFX-70).
@group(0) @binding(1) var<uniform> g_SSR: SSRConstants;

// WGSL: the depth buffer binds as a depth texture.
@group(0) @binding(2) var g_TextureDepth: texture_depth_2d;
@group(0) @binding(3) var g_TextureNormal: texture_2d<f32>;
@group(0) @binding(4) var g_TextureRoughness: texture_2d<f32>;

@group(0) @binding(5) var g_TextureRadiance: texture_2d<f32>;
@group(0) @binding(6) var g_TextureVariance: texture_2d<f32>;
// PROVENANCE.md DFX-29.
@group(0) @binding(7) var g_TextureDenoiserTiles: texture_2d<f32>;
// PROVENANCE.md DFX-62: the eligibility mask, also this pass's read-only
// depth attachment.
@group(0) @binding(8) var g_TextureMask: texture_depth_2d;

fn LoadDepth(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoadDepth(g_TextureDepth, PixelCoord, 0);
}

fn LoadRoughness(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoad(g_TextureRoughness, PixelCoord, 0).x;
}

fn LoadNormalWS(PixelCoord: vec2<i32>) -> vec3<f32>
{
    return HlslLoad(g_TextureNormal, PixelCoord, 0).xyz;
}

fn LoadRadiance(PixelCoord: vec2<i32>) -> vec4<f32>
{
    return HlslLoad(g_TextureRadiance, PixelCoord, 0);
}

fn LoadVariance(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoad(g_TextureVariance, PixelCoord, 0).x;
}

// PROVENANCE.md DFX-70: exp(-0.5 r^2 / Sigma^2) at a tap `Offset` away, which the host computed
// for each squared distance the kernel reaches (SSRConstants::BilateralSpatialWeights): 0, 1, 2,
// 4, 5 and 8 are its entries 0 to 5.
fn SpatialWeight(Offset: vec2<i32>) -> f32
{
    let DistanceSq = dot(Offset, Offset);
    let Entry = DistanceSq - select(0, 1, DistanceSq >= 4) - select(0, 2, DistanceSq >= 8);
    return g_SSR.BilateralSpatialWeights[Entry / 4][Entry % 4];
}

// PROVENANCE.md DFX-70: pow(x, SSR_BILATERAL_SIGMA_NORMAL) for x in [0, 1], the 128th power
// as seven squarings.
fn NormalWeight(CosAngle: f32) -> f32
{
    let W1 = max(0.0, CosAngle);
    let W2 = W1 * W1;
    let W4 = W2 * W2;
    let W8 = W4 * W4;
    let W16 = W8 * W8;
    let W32 = W16 * W16;
    let W64 = W32 * W32;
    return W64 * W64;
}

@fragment
fn ComputeBilateralCleanupPS(VSOut: FullScreenTriangleVSOutput) -> @location(0) vec4<f32>
{
    let PixelCoord = vec2<i32>(VSOut.f4PixelPos.xy);

    let CameraZ   = DepthToCameraZ(LoadDepth(PixelCoord), g_Camera.mProj);
    let GradCamZ  = vec2<f32>(dpdx(CameraZ), dpdy(CameraZ));

    // DFX-29: every radiance in reach is zero. After the derivatives, which
    // need uniform control flow; before the loads only an active tile reads
    // (DFX-70).
    if (!IsActiveDenoiserTile(g_TextureDenoiserTiles, PixelCoord)) {
        return vec4<f32>(0.0);
    }

    let Roughness = LoadRoughness(PixelCoord);
    let Variance  = LoadVariance(PixelCoord);
    let NormalWS  = LoadNormalWS(PixelCoord);

    let RoughnessTarget = saturate(f32(SSR_BILATERAL_ROUGHNESS_FACTOR) * Roughness);
    let Radius = mix(0.0, select(0.0, f32(SSR_BILATERAL_MAX_RADIUS), Variance > SSS_BILATERAL_VARIANCE_ESTIMATE_THRESHOLD), RoughnessTarget);
    let Sigma = g_SSR.Attribs.BilateralCleanupSpatialSigmaFactor;
    // DFX-30: at most SSR_BILATERAL_MAX_RADIUS, so the loops end whatever Sigma holds.
    let EffectiveRadius = clamp(i32(min(2.0 * Sigma, Radius)), 0, SSR_BILATERAL_MAX_RADIUS);
    var RadianceResult = LoadRadiance(PixelCoord);

    if (Variance > SSR_BILATERAL_VARIANCE_EXIT_THRESHOLD && EffectiveRadius > 0)
    {
        var ColorSum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var WeightSum = 0.0f;
        for (var x = -EffectiveRadius; x <= EffectiveRadius; x++)
        {
            for (var y = -EffectiveRadius; y <= EffectiveRadius; y++)
            {
                let Location = ClampScreenCoord(PixelCoord + vec2<i32>(x, y), vec2<i32>(g_Camera.f4ViewportSize.xy));

                // DFX-62: a neighbor counts where the mask traced it.
                if (IsMaskedReflectionSample(HlslLoadDepth(g_TextureMask, Location, 0)))
                {
                    let SampledDepth     = LoadDepth(Location);
                    let SampledRadiance  = LoadRadiance(Location);
                    let SampledNormalWS  = LoadNormalWS(Location);
                    let SampledCameraZ = DepthToCameraZ(SampledDepth, g_Camera.mProj);
                    let WeightS = SpatialWeight(vec2<i32>(x, y));
                    let WeightZ = exp(-abs(CameraZ - SampledCameraZ) / (SSR_BILATERAL_SIGMA_DEPTH * (abs(dot(vec2<f32>(f32(x), f32(y)), GradCamZ)) + 1e-6)));
                    let WeightN = NormalWeight(dot(NormalWS, SampledNormalWS));
                    let Weight = WeightS * WeightN * WeightZ;

                    WeightSum += Weight;
                    ColorSum  += Weight * SampledRadiance;
                }
            }
        }

        RadianceResult = ColorSum / max(WeightSum, 1.0e-6f);
    }

    // DFX-17: the transition fades premultiplied radiance with its confidence.
    return RadianceResult * g_SSR.Attribs.AlphaInterpolation;
}
