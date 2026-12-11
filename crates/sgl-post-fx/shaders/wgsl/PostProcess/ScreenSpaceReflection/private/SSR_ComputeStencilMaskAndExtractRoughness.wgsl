// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeStencilMaskAndExtractRoughness.fx
// and SSR_ComputeDownsampledStencilMask.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// PROVENANCE.md DFX-72: compute passes that write one mask texture in place
// of the roughness target and the depth attachment, and list the 8x8 tiles of
// rays that hold a pixel to trace (DFX-73), in the ray textures' resolution:
// the mask pass itself at full resolution, and a pass of its own
// (ListHalfResolutionRayTilesCS) at half resolution, in place of upstream's
// half-resolution mask.

#include "ScreenSpaceReflectionStructures.fxh"
#include "SSR_Common.fxh"
#define SSR_WRITES_TILE_LIST 1
#include "SSR_TileLists.fxh"

// The tiles of rays, and per tile whether the ray textures hold anything but
// zeros in it.
@group(0) @binding(4) var<storage, read_write> g_TileList: TileListWriter;
@group(0) @binding(5) var<storage, read_write> g_TileDispatch: TileDispatch;
@group(0) @binding(6) var<storage, read_write> g_RayTilesHeld: array<u32>;
@group(0) @binding(7) var g_OutputRadiance: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var g_OutputRayDirectionPDF: texture_storage_2d<rgba16float, write>;

var<workgroup> g_Eligible: atomic<u32>;

fn RayTileIndex(Tile: vec2<u32>) -> u32
{
    let TilesX = (textureDimensions(g_OutputRadiance).x + SSR_TILE_SIZE - 1u) / SSR_TILE_SIZE;
    return Tile.y * TilesX + Tile.x;
}

// Lists the workgroup's tile where an invocation found a pixel to trace;
// else its rays, which no pass then writes, are zero, as upstream's cleared
// targets hold where it traces none (DFX-23). `Held` is g_RayTilesHeld's
// word as it was before the pass.
fn ListRayTile(Tile: vec2<u32>, Ray: vec2<u32>, LocalIndex: u32, Held: u32)
{
    let Traced = atomicLoad(&g_Eligible) != 0u;
    if (LocalIndex == 0u) {
        if (Traced) {
            ListTile(Tile, 0u);
        }
        g_RayTilesHeld[RayTileIndex(Tile)] = select(0u, 1u, Traced);
    }
    if (!Traced && Held != 0u && all(Ray < textureDimensions(g_OutputRadiance))) {
        textureStore(g_OutputRadiance, Ray, vec4<f32>(0.0));
        textureStore(g_OutputRayDirectionPDF, Ray, vec4<f32>(0.0));
    }
}

#if SSR_LISTS_HALF_RESOLUTION
// PROVENANCE.md DFX-62: the full-resolution eligibility mask.
@group(0) @binding(0) var g_TextureMask: texture_2d<f32>;
@group(0) @binding(1) var g_LinearClamp: sampler;

// DFX-58: a ray's 2x2 block is traced where any of its pixels is eligible: a
// rough or background neighbour cannot veto a reflective surface. The
// intersection traces no pixel outside that block, so the row and column an
// odd size leaves over list no tile.
@compute @workgroup_size(SSR_TILE_SIZE, SSR_TILE_SIZE)
fn ListHalfResolutionRayTilesCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                                @builtin(global_invocation_id) Invocation: vec3<u32>,
                                @builtin(local_invocation_index) LocalIndex: u32)
{
    let Held = g_RayTilesHeld[RayTileIndex(WorkGroup.xy)];
    if (all(Invocation.xy < textureDimensions(g_OutputRadiance))) {
        let Corner = vec2<f32>(2u * Invocation.xy + 1u) / vec2<f32>(textureDimensions(g_TextureMask));
        if (any(textureGather(1, g_TextureMask, g_LinearClamp, Corner) > vec4<f32>(0.5))) {
            atomicOr(&g_Eligible, 1u);
        }
    }
    storageBarrier();
    workgroupBarrier();
    ListRayTile(WorkGroup.xy, Invocation.xy, LocalIndex, Held);
}
#else
// cbuffer cbScreenSpaceReflectionAttribs
@group(0) @binding(0) var<uniform> g_SSRAttribs: ScreenSpaceReflectionAttribs;

@group(0) @binding(1) var g_TextureMaterialParameters: texture_2d<f32>;
// WGSL: the depth buffer binds as a depth texture.
@group(0) @binding(2) var g_TextureDepth: texture_depth_2d;
#if SSR_OPTION_COMPACT_FORMATS
@group(0) @binding(3) var g_OutputMask: texture_storage_2d<rg8unorm, write>;
#else
@group(0) @binding(3) var g_OutputMask: texture_storage_2d<rgba8unorm, write>;
#endif

// The material's roughness as it is stored; negative where the caller has
// the pixel untraced (PROVENANCE.md DFX-71).
fn LoadStoredRoughness(PixelCoord: vec2<i32>) -> f32
{
    let MaterialParams = HlslLoad(g_TextureMaterialParameters, PixelCoord, 0);
    let RoughnessSelector = vec4<f32>(
        select(0.0, 1.0, g_SSRAttribs.RoughnessChannel == 0u),
        select(0.0, 1.0, g_SSRAttribs.RoughnessChannel == 1u),
        select(0.0, 1.0, g_SSRAttribs.RoughnessChannel == 2u),
        select(0.0, 1.0, g_SSRAttribs.RoughnessChannel == 3u));
    return dot(MaterialParams, RoughnessSelector);
}

fn LoadDepth(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoadDepth(g_TextureDepth, PixelCoord, 0);
}

@compute @workgroup_size(SSR_TILE_SIZE, SSR_TILE_SIZE)
fn ComputeStencilMaskAndExtractRoughnessCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                                           @builtin(global_invocation_id) Invocation: vec3<u32>,
                                           @builtin(local_invocation_index) LocalIndex: u32)
{
#if SSR_OPTION_HALF_RESOLUTION == 0
    let Held = g_RayTilesHeld[RayTileIndex(WorkGroup.xy)];
#endif
    let Pixel = vec2<i32>(Invocation.xy);
    if (all(Invocation.xy < textureDimensions(g_OutputMask))) {
        let Stored = LoadStoredRoughness(Pixel);
        var Roughness = max(Stored, 0.0);
        if (g_SSRAttribs.IsRoughnessPerceptual == 0u) {
            Roughness = sqrt(Roughness);
        }
        let Eligible = Stored >= 0.0
            && IsReflectionSample(Roughness, LoadDepth(Pixel), g_SSRAttribs.RoughnessThreshold, g_SSRAttribs.FarPlaneDepth);
        textureStore(g_OutputMask, Pixel, vec4<f32>(Roughness, select(0.0, 1.0, Eligible), 0.0, 1.0));
#if SSR_OPTION_HALF_RESOLUTION == 0
        if (Eligible) {
            atomicOr(&g_Eligible, 1u);
        }
#endif
    }
#if SSR_OPTION_HALF_RESOLUTION == 0
    storageBarrier();
    workgroupBarrier();
    ListRayTile(WorkGroup.xy, Invocation.xy, LocalIndex, Held);
#endif
}
#endif
