enable wgpu_binding_array;
// Separate non-uniform view and sampler indices as in Bevy Solari
// (b56fc29, raytracing_scene_bindings.wgsl), explicit cone level as in
// Wicked Engine (2ff1d9e, surfaceHF.hlsli). The two chain words of a
// header with no software levels name the raster views instead.
@group(2) @binding(0) var ray_maps:binding_array<texture_2d<f32>>;
@group(2) @binding(1) var ray_samplers:binding_array<sampler>;

fn scene_sample_image(image:u32,uv:vec2<f32>,state:u32,srgb:bool,size:vec2<u32>,lod:f32)->vec4<f32> {
 if scene_source[image+SCENE_IMAGE_LEVELS]!=0u {
  return scene_sample_software(image,uv,state,srgb,size,lod);
 }
 let view=scene_source[image+select(SCENE_IMAGE_DATA_CHAIN,SCENE_IMAGE_COLOR_CHAIN,srgb)];
 let filter_bit=select(SAMPLER_MAG_LINEAR,SAMPLER_MIN_LINEAR,lod>0.);
 let index=sampler_wrap_mode(state,0u)+3u*sampler_wrap_mode(state,1u)+select(0u,9u,(state&filter_bit)!=0u);
 // Resolve nearest ties toward the finer level, as the software sampler
 // does. The hardware clamps to the view and blends fractional levels.
 var level=max(lod,0.);
 let mip=sampler_mip_filter(state);
 if mip==SAMPLER_MIP_NONE {
  level=0.;
 } else if mip==SAMPLER_MIP_NEAREST {
  level=ceil(level+.5)-1.;
 }
 return textureSampleLevel(ray_maps[view],ray_samplers[index],uv,level);
}
