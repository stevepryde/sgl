// Source completion's deferred dynamic GI light (D-169, D-178), where the
// view defers its dynamic GI sample (Effective::deferred_gi): at each lit
// opaque pixel whose lit pass left its open indirect light to completion
// (gbuffer_deferred), the dynamic GI cascades' irradiance / PI at the world
// point its depth reconstructs, in their share, and the frame's ambient
// (frame_ambient) in the share they leave, as surface_irradiance would have
// lit it inline (rgb); and its sky visibility, the cascades' by their share
// and 1 in the rest (a). Irradiance is gathered along its mapped base normal
// turned toward XeGTAO's bent normal as far as ambient occlusion occludes
// it (occlusion_bent_normal), so the light it takes is the light of the
// directions left open to it; with no ambient occlusion, along the normal.
// Sky visibility is gathered along the primary specular lobe's dominant
// reflection direction (specular_dominant_sky_direction, #1049).
// Completion multiplies the response the lit pass recorded by it
// (gbuffer_deferred_ambient) in f32, with no target between them. A view
// that defers none composes source_gi_none.wgsl.
//
// Group 1 of completion's pass alone: lit group 0's frame, dynamic GI
// probes and baked sampler, which the cascades' sample reads, and the
// targets the light is kept in for those that read it after completion.
@group(1) @binding(0) var<uniform> frame:Frame;
@group(1) @binding(1) var dynamic_gi_probes:texture_2d_array<f32>;
@group(1) @binding(2) var baked_sampler:sampler;
// The light, 0 at every other pixel, for DiagnosticTarget::DynamicGiLight
// while source_gi_light_enabled; a stand-in otherwise.
@group(1) @binding(3) var source_gi_light:texture_storage_2d<rgba32float,write>;
// The sky visibility, which composition's occlusion of the traced lobe's
// sky specular reads at a deferred pixel (source_sky_visibility), while
// source_gi_sky_enabled; a stand-in otherwise.
@group(1) @binding(4) var source_gi_sky:texture_storage_2d<r32float,write>;
// Lit group 0's irradiance volume (or stand-in), sampled under
// IrradianceVolumeRole::Baseline.
@group(1) @binding(5) var irradiance_volume:texture_3d<f32>;
override source_gi_light_enabled:bool=false;
override source_gi_sky_enabled:bool=false;

// The deferred light of the pixel `id` of `size` at device depth `z`, with
// G-buffer `normals` and `material`, its ambient visibility texel `occlusion`
// (ambient_visibility_decode) and anisotropy texel `anisotropy`, seen from
// `camera`.
fn source_deferred_light(id:vec2<u32>,size:vec2<u32>,z:f32,normals:vec4<f32>,material:GBufferMaterial,occlusion:vec4<f32>,anisotropy:vec4<f32>,camera:SourceCamera)->vec4<f32> {
 // The raster's own jittered inverse, so the point is the fragment's.
 let world=source_world(z,id,size,camera);
 let base=gbuffer_base_normal(normals);
 let geometry_normal=gbuffer_coat_normal(normals);
 let normal=occlusion_bent_normal(occlusion,base);
 let v=pbr_view(world,camera.eye.xyz,-camera.forward,(camera.flags&SOURCE_ORTHOGRAPHIC)==0u);
 let sky=specular_dominant_sky_direction(base,geometry_normal,geometry_normal,v,material.roughness,material.coat,material.coat_roughness,gbuffer_anisotropy(anisotropy));
 let gi=dynamic_gi_irradiance_sky(world,geometry_normal,normal,sky.xyz,sky.w,v,0.,false,false);
 if (frame.flags&FRAME_IRRADIANCE_VOLUME_BASELINE)!=0u {
  let field=irradiance_volume_light(world,geometry_normal,normal);
  let s_gi=gi.share;
  let after_gi=1.-s_gi;
  let s_field=after_gi*field.share;
  let fallback=after_gi*(1.-field.share);
  let gi_clamped=max(gi.light,field.light*field.share);
  let gi_sky=min(gi.sky_visibility,mix(1.,field.sky_visibility,field.share));
  let ambient_share=field.sky_visibility*s_field+fallback;
  var light=gi_clamped*s_gi+field.light*s_field;
  if ambient_share>0. {
   light+=frame_ambient(normal,gbuffer_environment_scale(anisotropy))*ambient_share;
  }
  let sky_vis=min(gi_sky*s_gi+field.sky_visibility*s_field+fallback,1.);
  light+=frame_ambient_floor(world,camera.eye.xyz,normal,sky_vis);
  return vec4(light,sky_vis);
 }
 let rest=1.-gi.share;
 var light=gi.light*gi.share;
 // Where the cascades take the whole of it, the frame's ambient takes none.
 if rest>0. {
  light+=frame_ambient(normal,gbuffer_environment_scale(anisotropy))*rest;
 }
 let sky_vis=min(gi.sky_visibility*gi.share+rest,1.);
 light+=frame_ambient_floor(world,camera.eye.xyz,normal,sky_vis);
 return vec4(light,sky_vis);
}
// Keeps pixel `p`'s deferred light `light` (0 where it has none) for those
// that read it after completion.
fn source_deferred_keep(p:vec2<i32>,light:vec4<f32>) {
 if source_gi_light_enabled {
  textureStore(source_gi_light,p,light);
 }
 if source_gi_sky_enabled {
  textureStore(source_gi_sky,p,vec4(light.a,0.,0.,0.));
 }
}
