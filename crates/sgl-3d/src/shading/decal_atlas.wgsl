// A texel of an image in the decal atlas (scene/decal_atlas.rs), which
// decals and spot lights' cookies project. Reads `decal_atlas` and
// `decal_sampler`.

// The texel of the image at `rect` (offset in xy and size in zw, in atlas
// UV) at image UV `uv`, along the UV's screen gradients `ddx` and `ddy`;
// zero gradients sample level 0. The atlas UV is clamped half a level-0
// texel inside the image, so level 0's bilinear footprint stays on the
// image's texels; coarser levels' footprints reach into its gutter, which
// holds its edge texels.
fn decal_atlas_texel(rect:vec4<f32>,uv:vec2<f32>,ddx:vec2<f32>,ddy:vec2<f32>)->vec4<f32> {
 let half_texel=.5/vec2<f32>(textureDimensions(decal_atlas));
 let atlas_uv=clamp(uv*rect.zw+rect.xy,rect.xy+half_texel,rect.xy+rect.zw-half_texel);
 return textureSampleGrad(decal_atlas,decal_sampler,atlas_uv,ddx*rect.zw,ddy*rect.zw);
}
