// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeHierarchicalDepthBuffer.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// PROVENANCE.md DFX-72: two compute dispatches in place of upstream's draw a
// mip. The hierarchy stores mips 1..top_mip (mip 0 is read directly from the
// scene depth buffer), so the first dispatch (SSR_HIERARCHY_FIRST) reduces the
// depth buffer directly to mips 1 to 3 (8x8 workgroup over 16x16 source
// texels), and the second reduces mip 3 to mips 4 to 6. Each uses a zero-loop
// 2x2 fast path whenever its three source levels are even (e.g. 1080p, 720p,
// 1440p, 4K) and falls back to upstream's 2..3-wide odd footprint otherwise.
// No more than three storage textures a stage (WebGPU's limit is four), and no
// atomic counter (SGL D-181).

#include "ScreenSpaceReflectionStructures.fxh"
#include "SSR_Common.fxh"

@group(0) @binding(0) var<uniform> g_SSR: SSRConstants;
// Level K of a dispatch is the hierarchy's mip SSR_HIERARCHY_SOURCE_MIP + K.
#if SSR_HIERARCHY_FIRST
#define SSR_HIERARCHY_SOURCE_MIP 0
@group(0) @binding(1) var g_TextureSource: texture_depth_2d;
#else
#define SSR_HIERARCHY_SOURCE_MIP 3
@group(0) @binding(1) var g_TextureSource: texture_2d<f32>;
#endif
@group(0) @binding(3) var g_Level1: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var g_Level2: texture_storage_2d<r32float, write>;
@group(0) @binding(5) var g_Level3: texture_storage_2d<r32float, write>;

// Each workgroup outputs 8x8 texels of level 1, 4x4 of level 2 and 2x2 of
// level 3. On odd dimensions, level 3's 2x2 texels reach at most 5x5 of
// level 2 and 11x11 of level 1.
var<workgroup> g_Depth1: array<f32, 121>;
var<workgroup> g_Depth2: array<f32, 25>;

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

fn ReduceSourceOdd(Texel: vec2<i32>, Size0: vec2<i32>) -> f32
{
    let Remapped = 2 * Texel;
    let Footprint = vec2<i32>(2) + (Size0 & vec2<i32>(1));
    var MinDepth: f32 = DepthFarPlane;
    for (var y = 0; y < 3; y++)
    {
        for (var x = 0; x < 3; x++)
        {
            if (x < Footprint.x && y < Footprint.y) {
                MinDepth = ClosestDepth(MinDepth, LoadSource(ClampScreenCoord(Remapped + vec2<i32>(x, y), Size0)));
            }
        }
    }
    return MinDepth;
}

fn ReduceShared1Odd(Texel: vec2<i32>, Origin1: vec2<i32>, Size1: vec2<i32>) -> f32
{
    let Remapped = 2 * Texel;
    let Footprint = vec2<i32>(2) + (Size1 & vec2<i32>(1));
    var MinDepth: f32 = DepthFarPlane;
    for (var y = 0; y < 3; y++)
    {
        for (var x = 0; x < 3; x++)
        {
            if (x < Footprint.x && y < Footprint.y) {
                let Local = ClampScreenCoord(Remapped + vec2<i32>(x, y), Size1) - Origin1;
                MinDepth = ClosestDepth(MinDepth, g_Depth1[Local.y * 11 + Local.x]);
            }
        }
    }
    return MinDepth;
}

fn ReduceShared2Odd(Texel: vec2<i32>, Origin2: vec2<i32>, Size2: vec2<i32>) -> f32
{
    let Remapped = 2 * Texel;
    let Footprint = vec2<i32>(2) + (Size2 & vec2<i32>(1));
    var MinDepth: f32 = DepthFarPlane;
    for (var y = 0; y < 3; y++)
    {
        for (var x = 0; x < 3; x++)
        {
            if (x < Footprint.x && y < Footprint.y) {
                let Local = ClampScreenCoord(Remapped + vec2<i32>(x, y), Size2) - Origin2;
                MinDepth = ClosestDepth(MinDepth, g_Depth2[Local.y * 5 + Local.x]);
            }
        }
    }
    return MinDepth;
}

@compute @workgroup_size(8, 8)
fn ComputeHierarchicalDepthBufferCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                                    @builtin(local_invocation_id) LocalId: vec3<u32>,
                                    @builtin(local_invocation_index) LocalIndex: u32)
{
    let Group = vec2<i32>(WorkGroup.xy);
    let LocalXY = vec2<i32>(LocalId.xy);
    let Size0 = LevelSize(0u);
    let Size1 = LevelSize(1u);
    let Size2 = LevelSize(2u);
    let Origin1 = 8 * Group;
    let Origin2 = 4 * Group;
    let Origin3 = 2 * Group;

    // Uniform across the entire dispatch: when all three source levels have even
    // sides, every reduction is an exact 2x2 quad with no halo beyond 8x8.
    let AllEven = ((Size0.x | Size0.y | Size1.x | Size1.y | Size2.x | Size2.y) & 1) == 0;
    if (AllEven) {
        let Texel1 = Origin1 + LocalXY;
        if (HasTexel(Texel1, 1u)) {
            let Base0 = 2 * Texel1;
            let D00 = LoadSource(Base0);
            let D10 = LoadSource(Base0 + vec2<i32>(1, 0));
            let D01 = LoadSource(Base0 + vec2<i32>(0, 1));
            let D11 = LoadSource(Base0 + vec2<i32>(1, 1));
            let Depth1 = ClosestDepth(ClosestDepth(D00, D10), ClosestDepth(D01, D11));
            g_Depth1[LocalXY.y * 11 + LocalXY.x] = Depth1;
            textureStore(g_Level1, Texel1, vec4<f32>(Depth1));
        }
        workgroupBarrier();

        if (LocalXY.x < 4 && LocalXY.y < 4) {
            let Texel2 = Origin2 + LocalXY;
            if (HasTexel(Texel2, 2u)) {
                let Base1 = 2 * LocalXY;
                let Row0 = Base1.y * 11 + Base1.x;
                let Row1 = Row0 + 11;
                let Depth2 = ClosestDepth(
                    ClosestDepth(g_Depth1[Row0], g_Depth1[Row0 + 1]),
                    ClosestDepth(g_Depth1[Row1], g_Depth1[Row1 + 1]));
                g_Depth2[LocalXY.y * 5 + LocalXY.x] = Depth2;
                textureStore(g_Level2, Texel2, vec4<f32>(Depth2));
            }
        }
        workgroupBarrier();

        if (LocalXY.x < 2 && LocalXY.y < 2) {
            let Texel3 = Origin3 + LocalXY;
            if (HasTexel(Texel3, 3u)) {
                let Base2 = 2 * LocalXY;
                let Row0 = Base2.y * 5 + Base2.x;
                let Row1 = Row0 + 5;
                let Depth3 = ClosestDepth(
                    ClosestDepth(g_Depth2[Row0], g_Depth2[Row0 + 1]),
                    ClosestDepth(g_Depth2[Row1], g_Depth2[Row1 + 1]));
                textureStore(g_Level3, Texel3, vec4<f32>(Depth3));
            }
        }
        return;
    }

    let Local = i32(LocalIndex);
    let Extent2 = vec2<i32>(4) + (Size2 & vec2<i32>(1));
    let Extent1 = 2 * Extent2 + (Size1 & vec2<i32>(1));

    // At most 11x11 = 121 texels of level 1: two passes of 64 invocations.
    for (var Pass = 0; Pass < 2; Pass++)
    {
        let Index = Local + 64 * Pass;
        if (Index < Extent1.x * Extent1.y) {
            let At = vec2<i32>(Index % Extent1.x, Index / Extent1.x);
            let Texel1 = Origin1 + At;
            if (HasTexel(Texel1, 1u)) {
                let Depth1 = ReduceSourceOdd(Texel1, Size0);
                g_Depth1[At.y * 11 + At.x] = Depth1;
                if (all(At < vec2<i32>(8))) {
                    textureStore(g_Level1, Texel1, vec4<f32>(Depth1));
                }
            }
        }
    }
    workgroupBarrier();

    if (Local < Extent2.x * Extent2.y) {
        let At = vec2<i32>(Local % Extent2.x, Local / Extent2.x);
        let Texel2 = Origin2 + At;
        if (HasTexel(Texel2, 2u)) {
            let Depth2 = ReduceShared1Odd(Texel2, Origin1, Size1);
            g_Depth2[At.y * 5 + At.x] = Depth2;
            if (all(At < vec2<i32>(4))) {
                textureStore(g_Level2, Texel2, vec4<f32>(Depth2));
            }
        }
    }
    workgroupBarrier();

    if (LocalXY.x < 2 && LocalXY.y < 2) {
        let Texel3 = Origin3 + LocalXY;
        if (HasTexel(Texel3, 3u)) {
            textureStore(g_Level3, Texel3, vec4<f32>(ReduceShared2Odd(Texel3, Origin2, Size2)));
        }
    }
}
