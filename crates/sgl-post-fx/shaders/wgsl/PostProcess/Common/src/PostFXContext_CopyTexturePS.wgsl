// WGSL port of the HLSL CopyTexturePS string in DiligentFX PostProcess/Common/src/PostFXContext.cpp
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// CopyTextureColor's: no effect copies a depth buffer (PROVENANCE.md DFX-72).

struct PSInput
{
    @builtin(position) Position: vec4<f32>,
    @location(0) Texcoord: vec2<f32>,
}

@group(0) @binding(0) var g_Texture: texture_2d<f32>;
@group(0) @binding(1) var g_Texture_sampler: sampler;

@fragment
fn main(PSIn: PSInput) -> @location(0) vec4<f32>
{
    return textureSample(g_Texture, g_Texture_sampler, PSIn.Texcoord);
}
