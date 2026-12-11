// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_Common.fxh
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// VanDerCorputSequenceBase2, HammersleySequence, VogelDiskSample and
// MapSquareToDisk are unused by the passes and omitted.

#ifndef _SSR_COMMON_FXH_
#define _SSR_COMMON_FXH_

#include "PostFX_Common.fxh"

// WGSL: ClosestDepth is a function; WGSL has no function-like macros.
#if SSR_OPTION_INVERTED_DEPTH
    fn ClosestDepth(a: f32, b: f32) -> f32 { return max(a, b); }
    #define DepthFarPlane 0.0
#else
    fn ClosestDepth(a: f32, b: f32) -> f32 { return min(a, b); }
    #define DepthFarPlane 1.0
#endif // SSR_OPTION_INVERTED_DEPTH

// PROVENANCE.md DFX-61: background is the far plane's own depth, or beyond
// it, whatever the near plane. Upstream's 1e-6 margin is reached at a view
// depth the near plane sets (909 m with a 1 mm near plane and a 10 km far one).
// DFX-71: the far plane lies `FarPlaneDepth` (the attributes', or the
// constants' for a previous depth) short of the depth buffer's own, so a
// depth buffer whose projection has none still has one here.
fn IsBackground(Depth: f32, FarPlaneDepth: f32) -> bool
{
#if SSR_OPTION_INVERTED_DEPTH
    return Depth <= DepthFarPlane + FarPlaneDepth;
#else
    return Depth >= DepthFarPlane - FarPlaneDepth;
#endif // SSR_OPTION_INVERTED_DEPTH
}

fn IsReflectionSample(Roughness: f32, Depth: f32, RoughnessThreshold: f32, FarPlaneDepth: f32) -> bool
{
    return Roughness <= RoughnessThreshold && !IsBackground(Depth, FarPlaneDepth);
}

// PROVENANCE.md DFX-62, DFX-72: whether a texel of the mask
// (ComputeStencilMaskAndExtractRoughnessCS: the roughness in R, the 0/1
// eligibility in G) holds a pixel the effect traces. Passes after the mask
// take eligibility from it rather than re-testing the 8-bit roughness.
fn IsMaskedReflectionSample(MaskTexel: vec4<f32>) -> bool
{
    return MaskTexel.g > 0.5;
}

fn IsMirrorReflection(Roughness: f32) -> bool
{
    return Roughness < 0.01;
}

// IEEE binary16 quantizer that preserves subnormals down to 2^-24 across
// Metal, Vulkan (where SPIR-V OpQuantizeToF16 mandates subnormal FTZ), and DX12.
fn RoundToBinary16(x: f32) -> f32
{
    if (abs(x) < 6.103515625e-5) {
        return round(x * 16777216.0) * (1.0 / 16777216.0);
    }
    return quantizeToF16(x);
}

#endif // _SSR_COMMON_FXH_
