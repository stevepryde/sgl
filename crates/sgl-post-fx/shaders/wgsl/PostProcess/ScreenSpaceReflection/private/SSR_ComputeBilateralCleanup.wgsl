// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeBilateralCleanup.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.

#include "ScreenSpaceReflectionStructures.fxh"
#include "BasicStructures.fxh"
#include "SSR_Common.fxh"
#include "SSR_TileLists.fxh"

// cbuffer cbCameraAttribs
@group(0) @binding(0) var<uniform> g_Camera: CameraAttribs;

// cbuffer cbScreenSpaceReflectionAttribs, with the spatial weights (DFX-70).
@group(0) @binding(1) var<uniform> g_SSR: SSRConstants;

// WGSL: the depth buffer binds as a depth texture.
@group(0) @binding(2) var g_TextureDepth: texture_depth_2d;
@group(0) @binding(3) var g_TextureNormal: texture_2d<f32>;
// PROVENANCE.md DFX-62, DFX-72: the roughness and eligibility mask.
@group(0) @binding(4) var g_TextureMask: texture_2d<f32>;

@group(0) @binding(5) var g_TextureRadiance: texture_2d<f32>;
@group(0) @binding(6) var g_TextureVariance: texture_2d<f32>;
// PROVENANCE.md DFX-29, DFX-73: the tiles the denoiser passes work on.
@group(0) @binding(7) var<storage, read> g_TileList: TileList;

@group(0) @binding(8) var g_OutputRadiance: texture_storage_2d<rgba16float, write>;

// A workgroup's tile and the SSR_BILATERAL_MAX_RADIUS pixels around it its
// kernels reach: their radiance, and their world normal and camera Z.
const SSR_BILATERAL_SIDE = SSR_TILE_SIZE + 2 * SSR_BILATERAL_MAX_RADIUS;
const SSR_BILATERAL_PIXELS = SSR_BILATERAL_SIDE * SSR_BILATERAL_SIDE;
var<workgroup> g_Radiances: array<vec4<f32>, SSR_BILATERAL_PIXELS>;
var<workgroup> g_Surfaces: array<vec4<f32>, SSR_BILATERAL_PIXELS>;
// PROVENANCE.md DFX-74: the change of camera Z, as a share of it, that is no
// evidence of another surface: far above a 32-bit depth's rounding.
const SSR_BILATERAL_DEPTH_TOLERANCE = 1e-4;
// Whether a pixel of the tile has a kernel.
var<workgroup> g_AnyFiltered: atomic<u32>;

// A pixel's depth, no farther than the far plane: a projection without one
// (DFX-71) has no camera Z to take a difference with at the depth buffer's
// own far plane.
fn LoadDepth(PixelCoord: vec2<i32>) -> f32
{
    let Depth = textureLoad(g_TextureDepth, PixelCoord, 0);
#if SSR_OPTION_INVERTED_DEPTH
    return max(Depth, max(g_SSR.Attribs.FarPlaneDepth, 1e-30));
#else
    return min(Depth, DepthFarPlane - g_SSR.Attribs.FarPlaneDepth);
#endif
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

// The kernel of a pixel: its radius, 0 where it keeps its own radiance.
fn KernelRadius(Roughness: f32, Variance: f32) -> i32
{
    let RoughnessTarget = saturate(f32(SSR_BILATERAL_ROUGHNESS_FACTOR) * Roughness);
    let Radius = mix(0.0, select(0.0, f32(SSR_BILATERAL_MAX_RADIUS), Variance > SSS_BILATERAL_VARIANCE_ESTIMATE_THRESHOLD), RoughnessTarget);
    let Sigma = g_SSR.Attribs.BilateralCleanupSpatialSigmaFactor;
    // DFX-30: at most SSR_BILATERAL_MAX_RADIUS, so the loops end whatever Sigma holds.
    let EffectiveRadius = clamp(i32(min(2.0 * Sigma, Radius)), 0, SSR_BILATERAL_MAX_RADIUS);
    return select(0, EffectiveRadius, Variance > SSR_BILATERAL_VARIANCE_EXIT_THRESHOLD);
}

fn CellIndex(Local: vec2<i32>) -> i32
{
    return (Local.y + SSR_BILATERAL_MAX_RADIUS) * SSR_BILATERAL_SIDE + Local.x + SSR_BILATERAL_MAX_RADIUS;
}

fn LoadCameraZ(Local: vec2<i32>) -> f32
{
    return g_Surfaces[CellIndex(Local)].w;
}

// The camera Z's change a pixel along X and Y: upstream's derivatives, the
// differences within the 2x2 quad of pixels the pixel lies in. Where an odd
// size cuts the quad, the last two pixels' difference.
fn GradCameraZ(Tile: ListedTile, Local: vec2<i32>, Size: vec2<i32>) -> vec2<f32>
{
    let Quad = min(Local & vec2<i32>(~1), Size - 2 - Tile.Origin);
    return vec2<f32>(LoadCameraZ(vec2<i32>(Quad.x + 1, Local.y)) - LoadCameraZ(vec2<i32>(Quad.x, Local.y)),
                     LoadCameraZ(vec2<i32>(Local.x, Quad.y + 1)) - LoadCameraZ(vec2<i32>(Local.x, Quad.y)));
}

fn Filter(Tile: ListedTile, Local: vec2<i32>, Size: vec2<i32>, EffectiveRadius: i32) -> vec4<f32>
{
    let GradCamZ = GradCameraZ(Tile, Local, Size);
    let Surface = g_Surfaces[CellIndex(Local)];
    let ToleranceZ = SSR_BILATERAL_DEPTH_TOLERANCE * abs(Surface.w);
    var ColorSum = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var WeightSum = 0.0f;
    for (var x = -EffectiveRadius; x <= EffectiveRadius; x++)
    {
        for (var y = -EffectiveRadius; y <= EffectiveRadius; y++)
        {
            let Cell = CellIndex(Local + vec2<i32>(x, y));
            let Sampled = g_Surfaces[Cell];
            let WeightS = SpatialWeight(vec2<i32>(x, y));
            let WeightZ = exp(-abs(Surface.w - Sampled.w) / (SSR_BILATERAL_SIGMA_DEPTH * (abs(dot(vec2<f32>(f32(x), f32(y)), GradCamZ)) + ToleranceZ)));
            let WeightN = NormalWeight(dot(Surface.xyz, Sampled.xyz));
            let Weight = WeightS * WeightN * WeightZ;

            WeightSum += Weight;
            ColorSum  += Weight * g_Radiances[Cell];
        }
    }
    return ColorSum / max(WeightSum, 1.0e-6f);
}

// Dispatched over the tiles of the denoiser's list.
@compute @workgroup_size(SSR_TILE_SIZE, SSR_TILE_SIZE)
fn ComputeBilateralCleanupCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                             @builtin(local_invocation_id) LocalId: vec3<u32>,
                             @builtin(local_invocation_index) LocalIndex: u32)
{
    let Tile = LoadListedTile(WorkGroup);
    let Size = vec2<i32>(textureDimensions(g_OutputRadiance));
    let Local = vec2<i32>(LocalId.xy);
    let Pixel = Tile.Origin + Local;
    let Inside = all(Pixel < Size);

    var Eligible = false;
    var EffectiveRadius = 0;
    if (Tile.Active && Inside) {
        let Mask = HlslLoad(g_TextureMask, Pixel, 0);
        Eligible = IsMaskedReflectionSample(Mask);
        if (Eligible) {
            EffectiveRadius = KernelRadius(Mask.r, HlslLoad(g_TextureVariance, Pixel, 0).x);
        }
        if (EffectiveRadius > 0) {
            atomicOr(&g_AnyFiltered, 1u);
        }
    }
    workgroupBarrier();

    // The surfaces and radiance the kernels reach, where the tile has one.
    if (atomicLoad(&g_AnyFiltered) != 0u) {
        // SSR_BILATERAL_PIXELS texels among the workgroup's 64 invocations.
        for (var Index = i32(LocalIndex); Index < SSR_BILATERAL_PIXELS; Index += SSR_TILE_SIZE * SSR_TILE_SIZE)
        {
            let Cell = vec2<i32>(Index % SSR_BILATERAL_SIDE, Index / SSR_BILATERAL_SIDE);
            let Location = ClampScreenCoord(Tile.Origin + Cell - SSR_BILATERAL_MAX_RADIUS, Size);
            // DFX-62: a neighbor counts where the mask traced it. One it did
            // not holds no normal, whose weight is zero.
            var NormalWS = vec3<f32>(0.0);
            if (IsMaskedReflectionSample(textureLoad(g_TextureMask, Location, 0))) {
                NormalWS = textureLoad(g_TextureNormal, Location, 0).xyz;
            }
            g_Surfaces[Index] = vec4<f32>(NormalWS, DepthToCameraZ(LoadDepth(Location), g_Camera.mProj));
            g_Radiances[Index] = textureLoad(g_TextureRadiance, Location, 0);
        }
    }
    workgroupBarrier();

    if ((Tile.Active || Tile.Retired) && Inside) {
        // DFX-29: every radiance in an inactive tile's reach is zero, and so
        // is the output of one, a retired tile's written here once.
        var RadianceResult = vec4<f32>(0.0);
        if (EffectiveRadius > 0) {
            RadianceResult = Filter(Tile, Local, Size, EffectiveRadius);
        } else if (Eligible) {
            RadianceResult = textureLoad(g_TextureRadiance, Pixel, 0);
        }
        // DFX-17: the transition fades premultiplied radiance with its confidence.
        textureStore(g_OutputRadiance, Pixel, RadianceResult * g_SSR.Attribs.AlphaInterpolation);
    }
}
