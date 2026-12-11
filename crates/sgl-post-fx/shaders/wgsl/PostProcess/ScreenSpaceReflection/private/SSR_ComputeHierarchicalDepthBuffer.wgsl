// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeHierarchicalDepthBuffer.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// PROVENANCE.md DFX-72: two compute dispatches in place of upstream's draw a
// mip. The first (SSR_HIERARCHY_FIRST) copies the depth buffer into mip 0 and
// reduces it to mips 1 to 3, the second reduces mip 3 to mips 4 to 6, each
// workgroup through workgroup memory, with upstream's footprint at every
// step. No more than WebGPU's four storage textures a stage, and no atomic
// counter (SGL D-181).

#include "ScreenSpaceReflectionStructures.fxh"
#include "SSR_Common.fxh"

@group(0) @binding(0) var<uniform> g_SSR: SSRConstants;
// Level K of a dispatch is the hierarchy's mip SSR_HIERARCHY_SOURCE_MIP + K.
#if SSR_HIERARCHY_FIRST
#define SSR_HIERARCHY_SOURCE_MIP 0
@group(0) @binding(1) var g_TextureSource: texture_depth_2d;
@group(0) @binding(2) var g_Level0: texture_storage_2d<r32float, write>;
#else
#define SSR_HIERARCHY_SOURCE_MIP 3
@group(0) @binding(1) var g_TextureSource: texture_2d<f32>;
#endif
@group(0) @binding(3) var g_Level1: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var g_Level2: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var g_Level3: texture_storage_2d<r32float, write>;

// A texel covers 2 texels a side of the level before it, 3 where that
// level's side is odd. So the texels of a workgroup's 8x8, 4x4, 2x2 and 1
// reach at most 15, 7 and 3 a side of the levels before.
var<workgroup> g_Depth0: array<f32, 225>;
var<workgroup> g_Depth1: array<f32, 49>;
var<workgroup> g_Depth2: array<f32, 9>;

fn LevelSize(Level: u32) -> vec2<i32>
{
    return vec2<i32>(g_SSR.DepthHierarchyMips[min(SSR_HIERARCHY_SOURCE_MIP + Level, g_SSR.DepthHierarchyTopMip)].xy);
}

// Whether the hierarchy has a texel `Texel` of level `Level`.
fn HasTexel(Texel: vec2<i32>, Level: u32) -> bool
{
    return SSR_HIERARCHY_SOURCE_MIP + Level <= g_SSR.DepthHierarchyTopMip && all(Texel < LevelSize(Level));
}

fn LoadSource(Texel: vec2<i32>) -> f32
{
#if SSR_HIERARCHY_FIRST
    return textureLoad(g_TextureSource, Texel, 0);
#else
    return textureLoad(g_TextureSource, Texel, 0).x;
#endif
}

fn LoadLevel(Level: u32, Local: vec2<i32>) -> f32
{
    if (Level == 0u) {
        return g_Depth0[Local.y * 15 + Local.x];
    }
    if (Level == 1u) {
        return g_Depth1[Local.y * 7 + Local.x];
    }
    return g_Depth2[Local.y * 3 + Local.x];
}

// Upstream's ComputeHierarchicalDepthBufferPS: the closest depth of the
// texels of level `Level` (of size `Size`, its texels from `Origin` held)
// that the next level's texel `Texel` covers.
fn ReduceLevel(Level: u32, Texel: vec2<i32>, Origin: vec2<i32>, Size: vec2<i32>) -> f32
{
    let RemappedPosition = 2 * Texel;
    let Footprint = vec2<i32>(2) + (Size & vec2<i32>(1));
    var MinDepth: f32 = DepthFarPlane;
    for (var y = 0; y < 3; y++)
    {
        for (var x = 0; x < 3; x++)
        {
            if (x < Footprint.x && y < Footprint.y) {
                let Position = ClampScreenCoord(RemappedPosition + vec2<i32>(x, y), Size);
                MinDepth = ClosestDepth(MinDepth, LoadLevel(Level, Position - Origin));
            }
        }
    }
    return MinDepth;
}

@compute @workgroup_size(8, 8)
fn ComputeHierarchicalDepthBufferCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                                    @builtin(local_invocation_index) LocalIndex: u32)
{
    let Group = vec2<i32>(WorkGroup.xy);
    let Size0 = LevelSize(0u);
    let Size1 = LevelSize(1u);
    let Size2 = LevelSize(2u);
    let Local = i32(LocalIndex);

    // The texels a side of each level the workgroup's texels reach.
    let Extent2 = vec2<i32>(2) + (Size2 & vec2<i32>(1));
    let Extent1 = 2 * Extent2 + (Size1 & vec2<i32>(1));
    let Extent0 = 2 * Extent1 + (Size0 & vec2<i32>(1));

    // 225 texels at most: four of them an invocation.
    let Origin0 = 8 * Group;
    for (var Pass = 0; Pass < 4; Pass++)
    {
        let Index = Local + 64 * Pass;
        if (Index < Extent0.x * Extent0.y) {
            let At = vec2<i32>(Index % Extent0.x, Index / Extent0.x);
            let Texel = Origin0 + At;
            let Depth = LoadSource(ClampScreenCoord(Texel, Size0));
            g_Depth0[At.y * 15 + At.x] = Depth;
#if SSR_HIERARCHY_FIRST
            if (all(At < vec2<i32>(8)) && all(Texel < Size0)) {
                textureStore(g_Level0, Texel, vec4<f32>(Depth));
            }
#endif
        }
    }
    workgroupBarrier();

    let Origin1 = 4 * Group;
    if (Local < Extent1.x * Extent1.y) {
        let At = vec2<i32>(Local % Extent1.x, Local / Extent1.x);
        let Texel = Origin1 + At;
        if (HasTexel(Texel, 1u)) {
            let Depth = ReduceLevel(0u, Texel, Origin0, Size0);
            g_Depth1[At.y * 7 + At.x] = Depth;
            if (all(At < vec2<i32>(4))) {
                textureStore(g_Level1, Texel, vec4<f32>(Depth));
            }
        }
    }
    workgroupBarrier();

    let Origin2 = 2 * Group;
    if (Local < Extent2.x * Extent2.y) {
        let At = vec2<i32>(Local % Extent2.x, Local / Extent2.x);
        let Texel = Origin2 + At;
        if (HasTexel(Texel, 2u)) {
            let Depth = ReduceLevel(1u, Texel, Origin1, Size1);
            g_Depth2[At.y * 3 + At.x] = Depth;
            if (all(At < vec2<i32>(2))) {
                textureStore(g_Level2, Texel, vec4<f32>(Depth));
            }
        }
    }
    workgroupBarrier();

    if (Local == 0 && HasTexel(Group, 3u)) {
        textureStore(g_Level3, Group, vec4<f32>(ReduceLevel(2u, Group, Origin2, Size2)));
    }
}
