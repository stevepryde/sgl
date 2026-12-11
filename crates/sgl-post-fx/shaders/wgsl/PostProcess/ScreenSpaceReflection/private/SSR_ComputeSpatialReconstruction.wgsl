// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeSpatialReconstruction.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// DFX-25 places the reflection's virtual point as AMD's reflection denoiser
// does, ffx-reflection-dnsr/ffx_denoiser_reflections_reproject.h
// (https://github.com/GPUOpen-Effects/FidelityFX-Denoiser, revision
// d7dfecbabe7b9523b14e7b067216e06b86e8d189), MIT licensed
// (LICENSE-amd-fidelityfx-denoiser.txt).

#include "ScreenSpaceReflectionStructures.fxh"
#include "BasicStructures.fxh"
#include "PBR_Common.fxh"
#include "SSR_Common.fxh"
#include "SSR_TileLists.fxh"
#include "PostFX_Common.fxh"

// cbuffer cbCameraAttribs
@group(0) @binding(0) var<uniform> g_Camera: CameraAttribs;

// cbuffer cbScreenSpaceReflectionAttribs
@group(0) @binding(1) var<uniform> g_SSRAttribs: ScreenSpaceReflectionAttribs;

struct Reconstruction
{
    ResolvedRadiance: vec4<f32>,
    VarianceAndSourceDisagreement: vec2<f32>,
    ResolvedDepth:    f32,
}

// PROVENANCE.md DFX-62, DFX-72: the roughness and eligibility mask.
@group(0) @binding(2) var g_TextureMask: texture_2d<f32>;
@group(0) @binding(3) var g_TextureNormal: texture_2d<f32>;
// WGSL: the depth buffer binds as a depth texture.
@group(0) @binding(4) var g_TextureDepth: texture_depth_2d;
@group(0) @binding(5) var g_TextureRayDirectionPDF: texture_2d<f32>;
@group(0) @binding(6) var g_TextureIntersectSpecular: texture_2d<f32>;
// PROVENANCE.md DFX-29, DFX-73: the tiles the denoiser passes work on.
@group(0) @binding(7) var<storage, read> g_TileList: TileList;
@group(0) @binding(8) var g_SourceMotionDisagreement: texture_2d<f32>;

@group(0) @binding(9) var g_OutputResolvedRadiance: texture_storage_2d<rgba16float, write>;
// PROVENANCE.md DFX-72: the variance, the source's motion disagreement and
// the resolved depth in R, G and B, where upstream has a target for each.
// DFX-59: conventional device depths cluster near 1, where binary16 loses
// metres of precision.
#if SSR_OPTION_INVERTED_DEPTH
@group(0) @binding(10) var g_OutputResolvedVarianceDepth: texture_storage_2d<rgba16float, write>;
#else
@group(0) @binding(10) var g_OutputResolvedVarianceDepth: texture_storage_2d<rgba32float, write>;
#endif

struct PixelAreaStatistic
{
    Mean:      f32,
    Variance:  f32,
    WeightSum: f32,
    ColorSum:  vec4<f32>,
}

fn LoadNormalWS(PixelCoord: vec2<i32>) -> vec3<f32>
{
    return HlslLoad(g_TextureNormal, PixelCoord, 0).xyz;
}

fn LoadDepth(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoadDepth(g_TextureDepth, PixelCoord, 0);
}

fn ComputeBlurKernelRotation(PixelCoord: vec2<u32>, FrameIndex: u32) -> vec4<f32>
{
    let Angle = Bayer4x4(PixelCoord, FrameIndex);
    return GetRotator(2.0 * M_PI * Angle);
}

// Loop-invariant GGX terms shared across all spatial reconstruction taps,
// matching PBR_Common's SmithGGXVisibilityCorrelated and NormalDistribution_GGX.
struct SpatialGgxTerms
{
    AlphaSq: f32,
    OneMinusAlphaSq: f32,
    GgxVFactor: f32,
    NdfAlphaSq: f32,
}

fn PrepareSpatialGgx(Roughness: f32, NdotV: f32) -> SpatialGgxTerms
{
    let Alpha = Roughness * Roughness;
    let AlphaSq = Alpha * Alpha;
    let OneMinusAlphaSq = 1.0 - AlphaSq;
    let GgxVFactor = sqrt(max(NdotV * NdotV * OneMinusAlphaSq + AlphaSq, 1e-7));
    let NdfAlpha = max(Alpha, 1e-3);
    let NdfAlphaSq = NdfAlpha * NdfAlpha;
    return SpatialGgxTerms(AlphaSq, OneMinusAlphaSq, GgxVFactor, NdfAlphaSq);
}

fn ComputeWeightRayLengthPrepared(PixelCoord: vec2<i32>, V: vec3<f32>, N: vec3<f32>, Ggx: SpatialGgxTerms, NdotV: f32, Weight: f32) -> vec2<f32>
{
    let RayDirectionPDF = HlslLoad(g_TextureRayDirectionPDF, PixelCoord, 0);
    let RayLenSq = dot(RayDirectionPDF.xyz, RayDirectionPDF.xyz);
    if (RayLenSq < 1e-12)
    {
        return vec2<f32>(1e-6, 1e-6);
    }
    let InvRayLen = inverseSqrt(RayLenSq);
    let RayLength = RayLenSq * InvRayLen;
    let L = RayDirectionPDF.xyz * InvRayLen;
    let PDF = RayDirectionPDF.w;

    // PROVENANCE.md DFX-66: a ray straight along the view direction
    // (L == -V) has no half vector, and normalize(0) is NaN. pbrt-v4's
    // microfacet BxDFs reflect nothing there, so neither does this.
    let HalfSum = L + V;
    let HalfLenSq = dot(HalfSum, HalfSum);
    if (!(HalfLenSq > 0.0))
    {
        return vec2<f32>(1e-6, RayLength);
    }
    let H = HalfSum * inverseSqrt(HalfLenSq);

    let NdotH = saturate(dot(N, H));
    let NdotL = saturate(dot(N, L));

    let GgxV = NdotL * Ggx.GgxVFactor;
    let GgxL = NdotV * sqrt(max(NdotL * NdotL * Ggx.OneMinusAlphaSq + Ggx.AlphaSq, 1e-7));
    let Vis = 0.5 / (GgxV + GgxL);
    let nh2 = NdotH * NdotH;
    let f = nh2 * Ggx.NdfAlphaSq + (1.0 - nh2);
    let D = Ggx.NdfAlphaSq / max(PI * f * f, 1e-9);
    let LocalBRDF = Vis * D * NdotL * Weight;
    return vec2<f32>(max(LocalBRDF / max(PDF, 1e-5), 1e-6), RayLength);
}

fn ComputeWeightRayLength(PixelCoord: vec2<i32>, V: vec3<f32>, N: vec3<f32>, Roughness: f32, NdotV: f32, Weight: f32) -> vec2<f32>
{
    return ComputeWeightRayLengthPrepared(PixelCoord, V, N, PrepareSpatialGgx(Roughness, NdotV), NdotV, Weight);
}

// Weighted moments over tone-mapped luminance Value in [0, 1): avoids the
// per-sample division of online Welford while remaining numerically exact.
fn ComputeWeightedVariance(Stat: ptr<function, PixelAreaStatistic>, SampleColor: vec4<f32>, Weight: f32)
{
    (*Stat).ColorSum += Weight * SampleColor;
    (*Stat).WeightSum += Weight;

    let Value = Luminance(SampleColor.rgb);
    let WeightedValue = Weight * Value;
    (*Stat).Mean += WeightedValue;
    (*Stat).Variance += WeightedValue * Value;
}

// PROVENANCE.md DFX-25: the depth of the reflection's virtual point, the hit
// distance beyond the surface along the view ray, as AMD's reflection denoiser
// places it (FFX_DNSR_Reflections_GetHitPositionReprojection). Upstream took
// the whole distance for the camera-space Z, which places the point too far by
// the inverse cosine of the ray's angle from the view axis.
fn ComputeResolvedDepth(PositionWS: vec3<f32>, Depth: f32, SurfaceHitDistance: f32) -> f32
{
    // With no secondary distance, the reflected point is the receiver itself.
    // Preserve its depth exactly for temporal transport by the receiver's motion.
    if (SurfaceHitDistance == 0.0) { return Depth; }
    let CameraSurfaceDistance = distance(g_Camera.f4Position.xyz, PositionWS);
    let SurfaceCameraZ = DepthToCameraZ(Depth, g_Camera.mProj);
    return CameraZToDepth(SurfaceCameraZ * (CameraSurfaceDistance + SurfaceHitDistance) / max(CameraSurfaceDistance, 1e-6), g_Camera.mProj);
}

fn ScreenSpaceToWorldSpace(ScreenCoordUV: vec3<f32>) -> vec3<f32>
{
    return InvProjectPosition(ScreenCoordUV, g_Camera.mViewProjInv);
}

// The ray texel a tap `Offset` pixels from the pixel at `Position` reads.
fn ReconstructionTapCoord(Position: vec2<f32>, Offset: vec2<f32>) -> vec2<i32>
{
#if SSR_OPTION_HALF_RESOLUTION
    // DFX-55: the block containing the displaced pixel centre. Upstream
    // adds half a ray texel after scaling, advancing odd pixels a block.
    return ClampScreenCoord(vec2<i32>(floor(0.5 * (Position + Offset))), vec2<i32>(textureDimensions(g_TextureIntersectSpecular)));
#else
    return ClampScreenCoord(vec2<i32>(Position + Offset), vec2<i32>(g_Camera.f4ViewportSize.xy));
#endif
}

// PROVENANCE.md DFX-70: each Poisson tap's spatial weight,
// ComputeSpatialWeight(z * z, SSR_SPATIAL_RECONSTRUCTION_SIGMA) of its distance z (the
// third component of Poisson below), exp(-z^2 / (2 * 0.9^2)), evaluated in double precision
// and rounded to f32, in the order of the taps: constants, so no pixel evaluates them.
const SSR_SPATIAL_RECONSTRUCTION_WEIGHTS = array<f32, SSR_SPATIAL_RECONSTRUCTION_SAMPLES>(
    0.772831798, 0.570022464, 0.838854373, 0.769187391,
    0.758268833, 0.940613329, 0.613583684, 0.650469303,
);

const SSR_SPATIAL_RECONSTRUCTION_POISSON = array<vec2<f32>, SSR_SPATIAL_RECONSTRUCTION_SAMPLES>(
    vec2<f32>(-0.4706069, -0.4427112),
    vec2<f32>(-0.9057375,  0.3003471),
    vec2<f32>(-0.3487388,  0.4037880),
    vec2<f32>( 0.1023042,  0.6439373),
    vec2<f32>( 0.5699277,  0.3513750),
    vec2<f32>( 0.2939128, -0.1131226),
    vec2<f32>( 0.7836658, -0.4208784),
    vec2<f32>( 0.1564120, -0.8198990),
);

fn Reconstruct(PixelCoord: vec2<i32>, Roughness: f32) -> Reconstruction
{
    let Position = vec2<f32>(PixelCoord) + 0.5;
    let ScreenCoordUV = Position * g_Camera.f4ViewportSize.zw;
    let Depth = LoadDepth(PixelCoord);
    let PositionWS = ScreenSpaceToWorldSpace(vec3<f32>(ScreenCoordUV, Depth));
    let NormalWS = LoadNormalWS(PixelCoord);
    let ViewWS = normalize(g_Camera.f4Position.xyz - PositionWS);
    // DFX-40: clamped above 0 as Filament (MIN_N_DOT_V) and Bevy clamp it: at 0 a mirror's
    // visibility term is 0.5 / 0 and the weight NaN.
    let NdotV = clamp(dot(NormalWS, ViewWS), 1e-4, 1.0);
    let Ggx = PrepareSpatialGgx(Roughness, NdotV);

    // PROVENANCE.md DFX-66: a mirror's kernel radius is under 0.4 px (at
    // most SSR_SPATIAL_RECONSTRUCTION_MAX_RADIUS times saturate(5 * 0.01))
    // and its Poisson taps lie within 0.955 of its centre, so every tap
    // reads the pixel's own ray texel and their weighted mean is that
    // texel. Read it once.
    if (IsMirrorReflection(Roughness))
    {
        let CenterCoord = ReconstructionTapCoord(Position, vec2<f32>(0.0));
        let Center = HlslLoad(g_TextureIntersectSpecular, CenterCoord, 0);
        var CenterDisagreement = 0.0;
        var CenterHitDistance = 0.0;
        if (Center.a > 0.0)
        {
            CenterDisagreement = saturate(textureLoad(g_SourceMotionDisagreement, CenterCoord, 0).r);
            // The centre's spatial weight, at distance 0, is 1.
            let WeightLength = ComputeWeightRayLengthPrepared(CenterCoord, ViewWS, NormalWS, Ggx, NdotV, 1.0);
            if (WeightLength.x > 1.0e-6)
            {
                CenterHitDistance = WeightLength.y;
            }
        }
        return Reconstruction(min(Center, vec4<f32>(HALF_MAX)), vec2<f32>(0.0, CenterDisagreement), ComputeResolvedDepth(PositionWS, Depth, CenterHitDistance));
    }
    let RoughnessFactor = saturate(f32(SSR_SPATIAL_RECONSTRUCTION_ROUGHNESS_FACTOR) * Roughness);
    let Radius = mix(0.0, min(g_SSRAttribs.SpatialReconstructionRadius, f32(SSR_SPATIAL_RECONSTRUCTION_MAX_RADIUS)), RoughnessFactor);
    // When rays follow the deterministic mirror peak (GGXImportanceSampleBias >= 1.0,
    // DFX-20), keep the Bayer spatial kernel rotation static across frames so glossy
    // reflections do not shimmer on a stationary view (matching D-149).
    let RotationFrame = select(g_Camera.uiFrameIndex, 0u, g_SSRAttribs.GGXImportanceSampleBias >= 1.0);
    let Rotator = ComputeBlurKernelRotation(vec2<u32>(PixelCoord), RotationFrame);

    var PixelAreaStat: PixelAreaStatistic;
    PixelAreaStat.ColorSum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    PixelAreaStat.WeightSum = 0.0;
    PixelAreaStat.Variance = 0.0;
    PixelAreaStat.Mean = 0.0;

    var NearestSurfaceHitDistance = 0.0;
    var SourceDisagreement = 0.0;

    // TODO: Try to implement sampling from https://youtu.be/MyTOGHqyquU?t=1043
    for (var SampleIdx = 0; SampleIdx < SSR_SPATIAL_RECONSTRUCTION_SAMPLES; SampleIdx++)
    {
        let Xi = RotateVector(Rotator, SSR_SPATIAL_RECONSTRUCTION_POISSON[SampleIdx]);
        let SampleCoord = ReconstructionTapCoord(Position, Radius * Xi);
        let WeightS = SSR_SPATIAL_RECONSTRUCTION_WEIGHTS[SampleIdx];
        let WeightLength = ComputeWeightRayLengthPrepared(SampleCoord, ViewWS, NormalWS, Ggx, NdotV, WeightS);
        var SampleColor = HlslLoad(g_TextureIntersectSpecular, SampleCoord, 0);
        // DFX-16: tone-map before averaging so a single bright hit cannot dominate;
        // confidence shares the weight (DFX-17).
        SampleColor = SampleColor / (1.0 + Luminance(SampleColor.rgb));
        ComputeWeightedVariance(&PixelAreaStat, SampleColor, WeightLength.x);
        if (SampleColor.a > 0.0) {
            let Disagreement = textureLoad(g_SourceMotionDisagreement, SampleCoord, 0).r;
            SourceDisagreement += WeightLength.x * SampleColor.a * Disagreement;
        }

        // DFX-56: misses retain their endpoint length, including HALF_MAX
        // beyond the far plane. Only a confirmed hit supplies the virtual
        // point distance; an all-miss kernel keeps 0 and the surface depth.
        if (SampleColor.a > 0.0 && WeightLength.x > 1.0e-6) {
            NearestSurfaceHitDistance = max(WeightLength.y, NearestSurfaceHitDistance);
        }
    }

    var Output: Reconstruction;
    let InvWeightSum = 1.0 / max(PixelAreaStat.WeightSum, 1e-6f);
    Output.ResolvedRadiance = PixelAreaStat.ColorSum * InvWeightSum;
    // DFX-16: undo the tone mapping. DFX-46: at most HALF_MAX, which rounding
    // past it near luminance 1 would carry to +infinity in the RGBA16F target.
    Output.ResolvedRadiance = min(Output.ResolvedRadiance / (1.0 - Luminance(Output.ResolvedRadiance.rgb)), vec4<f32>(HALF_MAX));
    // The contributors are the same BRDF-, luminance- and confidence-weighted
    // taps as optical reconstruction. A black hit is measured; a miss adds no weight.
    var RelativeDisagreement = 0.0;
    if (PixelAreaStat.ColorSum.a > 0.0) {
        RelativeDisagreement = saturate(SourceDisagreement / PixelAreaStat.ColorSum.a);
    }
    let MeanLum = PixelAreaStat.Mean * InvWeightSum;
    let Variance = max(PixelAreaStat.Variance * InvWeightSum - MeanLum * MeanLum, 0.0);
    Output.VarianceAndSourceDisagreement = vec2<f32>(Variance, RelativeDisagreement);
    Output.ResolvedDepth = ComputeResolvedDepth(PositionWS, Depth, NearestSurfaceHitDistance);
    return Output;
}

// Dispatched over the tiles of the denoiser's list.
@compute @workgroup_size(SSR_TILE_SIZE, SSR_TILE_SIZE)
fn ComputeSpatialReconstructionCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                                  @builtin(local_invocation_id) Local: vec3<u32>)
{
    let Tile = LoadListedTile(WorkGroup);
    let PixelCoord = Tile.Origin + vec2<i32>(Local.xy);
    if (!(Tile.Active || Tile.Retired) || any(PixelCoord >= vec2<i32>(textureDimensions(g_OutputResolvedRadiance)))) {
        return;
    }
    // DFX-23: temporal neighbourhood statistics read pixels the mask leaves
    // out and the tiles beyond the active ones, so both hold zero, a retired
    // tile's written here once.
    var Output = Reconstruction(vec4<f32>(0.0), vec2<f32>(0.0), 0.0);
    if (Tile.Active) {
        let Mask = HlslLoad(g_TextureMask, PixelCoord, 0);
        if (IsMaskedReflectionSample(Mask)) {
            Output = Reconstruct(PixelCoord, Mask.r);
        }
    }
#if SSR_OPTION_INVERTED_DEPTH
    // Rounded here rather than by the store, so the temporal pass can round
    // a surface's depth alike and compare the two (preserving binary16
    // subnormals across Vulkan/Metal/DX12).
    Output.ResolvedDepth = RoundToBinary16(Output.ResolvedDepth);
#endif
    textureStore(g_OutputResolvedRadiance, PixelCoord, Output.ResolvedRadiance);
    textureStore(g_OutputResolvedVarianceDepth, PixelCoord, vec4<f32>(Output.VarianceAndSourceDisagreement, Output.ResolvedDepth, 0.0));
}
