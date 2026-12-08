// The deferred dynamic GI resolve (D-169): once each visible opaque pixel
// whose lit pass left its open indirect light to it (gbuffer_deferred), the
// dynamic GI cascades' irradiance / PI at the world point its depth
// reconstructs, in their share, and the frame's ambient (frame_ambient) in
// the share they leave, as surface_irradiance would have lit it inline
// (rgb); and its sky visibility, the cascades' by their share and 1 in the
// rest (a). Both are gathered along its mapped base normal turned toward
// XeGTAO's bent normal as far as ambient occlusion occludes it
// (occlusion_bent_normal), so the light it takes is the light of the
// directions left open to it; with no ambient occlusion, along the normal.
// Every other pixel holds 0. Source
// completion multiplies the response the lit pass recorded by it
// (gbuffer_deferred_ambient).
@group(1) @binding(0) var gi_depth:texture_depth_2d;
@group(1) @binding(1) var gi_normal:texture_2d<f32>;
@group(1) @binding(2) var gi_scene:texture_2d<f32>;
@group(1) @binding(3) var gi_anisotropy:texture_2d<f32>;
@group(1) @binding(4) var gi_output:texture_storage_2d<rgba32float,write>;
// The frame's ambient visibility and bent normal, or a 1×1 stand-in of
// (1, 0, 0, 0) without ambient occlusion.
@group(1) @binding(5) var gi_ambient_occlusion:texture_2d<f32>;

@compute @workgroup_size(8,8)
fn resolve(@builtin(global_invocation_id) id:vec3<u32>) {
 let size=textureDimensions(gi_output);
 if any(id.xy>=size) {
  return;
 }
 let p=vec2<i32>(id.xy);
 var light=vec4(0.);
 let z=textureLoad(gi_depth,p,0);
 if z>0. && gbuffer_deferred(textureLoad(gi_scene,p,0).a) {
  // The raster's own jittered inverse, so the point is the fragment's.
  let uv=(vec2<f32>(id.xy)+.5)/vec2<f32>(size);
  let h=view.inverse_view_projection*vec4(uv*vec2(2.,-2.)+vec2(-1.,1.),z,1.);
  let world=h.xyz/h.w;
  let packed_normal=textureLoad(gi_normal,p,0);
  let base=gbuffer_base_normal(packed_normal);
  let geometry_normal=gbuffer_coat_normal(packed_normal);
  let occlusion=textureLoad(gi_ambient_occlusion,min(p,vec2<i32>(textureDimensions(gi_ambient_occlusion))-1),0);
  let normal=occlusion_bent_normal(occlusion,base);
  let backward=vec3(view.view[0].z,view.view[1].z,view.view[2].z);
  let v=pbr_view(world,view.eye,backward,projection_perspective(view.projection));
  let gi=dynamic_gi_irradiance(world,geometry_normal,normal,v,0.,false,false);
  let rest=1.-gi.share;
  let scale=gbuffer_environment_scale(textureLoad(gi_anisotropy,p,0));
  light=vec4(gi.light*gi.share+frame_ambient(normal,scale)*rest,min(gi.sky_visibility*gi.share+rest,1.));
 }
 textureStore(gi_output,p,light);
}
