// World-space reflection rays for what screen-space reflections cannot see:
// moving objects, which baked probes cannot hold, or everything. Ported
// from Wicked Engine (revision 2ff1d9e7b36091d6edf9f823af77e6bc9af20e3b,
// MIT, see LICENSE-wicked.txt): shaders/rtreflectionCS.hlsl, traced through
// the scene ray function set (the portable scene BVH, as ddgi_raytraceCS.hlsl
// traces Wicked's software BVH, or the hardware path's TLAS), each ray's
// direction and density from stochasticSSRHF.hlsli
// (world_reflections_lobe.wgsl). Modified: translated to WGSL; hits
// are shaded as raster shades surfaces (surface_ray.wgsl); rays test all
// scene geometry and reach what `Settings::world_space_reflections` says:
// `Moving`, the closest moving hit, then static any-hit visibility to that
// hit; `All`, the closest hit of either kind, as Wicked's ray traces every
// instance in its reflection mask (rtreflectionCS.hlsl 74–81).
// Every sample reads the same full-resolution receiver pixel (Wicked samples
// depth at a differently offset UV); hashes replace the blue-noise texture.
// Under `Moving`, a miss or a static blocker stores no radiance, no coverage
// (a = 0) and a zero length, so composition keeps probe and sky specular
// there; under `All`, a ray that misses every scene triangle escaped to the
// sky, storing the sharp reflection environment along `direction` with full
// coverage (a = 1) and `world.range` as its length so rotational hit
// reprojection places the sky at far distance. Which tracing pixels
// trace is the classification's (world_reflections_classify.wgsl), which
// lists them and writes every pixel's unresolved zero first; the trace runs over its
// list, a ray a thread, as FidelityFX SSSR intersects its ray list and the
// AMD FidelityFX SDK 1.1.4 (revision
// c6efa6bf7f2027b3ec94f28578bb5965eabb9e55, MIT, see
// LICENSE-amd-fidelityfx.txt) Hybrid Reflections sample traces its hardware
// rays from theirs (samples/hybridreflections/shaders/Intersect.hlsl
// 273–300).
// The immediate second bounce follows Godot Engine (revision
// ed1daf0bf001b61586d9930840f2f1394092c079, MIT, see LICENSE-godot.txt),
// servers/rendering/renderer_rd/shaders/effects/screen_space_reflection.glsl
// 140–143. Use the receiver triangle because depth neighbours can cross
// silhouettes. Excluding that triangle already handles self-intersection.
// Raster identity of each receiver's triangle, excluded from its own ray,
// and its anisotropy/environment_scale texel (`gbuffer_environment_scale`).
@group(3) @binding(6) var world_source_id:texture_2d<u32>;
@group(3) @binding(8) var world_anisotropy:texture_2d<f32>;
// The classification's ray list (world_ray_texel) and the trace's targets.
@group(3) @binding(9) var world_rays:texture_2d<u32>;
@group(3) @binding(10) var world_indirect:texture_storage_2d<rgba16float,write>;
@group(3) @binding(11) var world_direction_pdf:texture_storage_2d<rgba16float,write>;
@group(3) @binding(12) var world_length:texture_storage_2d<r32float,write>;

// The rays reach static geometry too (`WorldSpaceReflections::All`), else
// moving objects alone.
override world_reach_all:bool;

struct WorldRay {
 indirect:vec4<f32>,
 direction_pdf:vec4<f32>,
 length:f32,
}
// The ray of the tracing pixel `tracing`, which the classification listed.
fn world_trace_ray(tracing:vec2<u32>,pixel:vec2<i32>)->WorldRay {
 var output=WorldRay(vec4(0.),vec4(0.),0.);
 let receiver=world_traced_receiver(pixel);
 let uv=(vec2<f32>(pixel)+.5)*world.full.zw;
 let p=world_position(uv,receiver.depth);
 let v=normalize(world.eye.xyz-p);
 let ggx=world_reflection_ggx(v,receiver.normal,receiver.roughness,world_random(tracing,world.ray_sequence));
 let receiver_id=textureLoad(world_source_id,pixel,0).xy;
 // Resolve weights the first bounce by its BRDF / PDF. Keep that draw
 // intact. The second bounce redirects the radiance lookup only.
 var direction=normalize(ggx.xyz);
 output.direction_pdf=vec4(direction,ggx.w);
 let plane=scene_receiver_plane(receiver_id);
 let face=faceForward(plane.normal,-v,plane.normal);
 let has_face=dot(face,face)>0.;
 // Project depth-rounded points onto the recovered triangle plane when they
 // sit below it within depth-rounding distance, then lift by a tight ULP
 // offset (16 ULPs, ~2 mm at 1 km) so grazing rays clear adjacent triangles
 // without jumping small nearby blockers (Falcor computeRayOrigin, Godot SSR).
 var origin=p;
 if has_face {
  let plane_delta=dot(plane.point-p,face);
  let snap_limit=max(.02,2e-3*length(world.eye.xyz-p));
  let on_plane=select(p,p+face*plane_delta,plane_delta>0. && plane_delta<=snap_limit);
  origin=scene_offset_ray_origin(on_plane,face,1./65536.,16.);
  if dot(direction,face)<0. {
   direction=normalize(reflect(direction,face));
  }
 }
 // Like DDGI, direct queries must reach distant geometry. Keep real hit
 // distances in R32Float for virtual depth, and world.range for sky alone.
 let limit=select(world.range,WORLD_FLT_MAX,world.direct!=0u);
 let ray=SceneRay(vec4(origin,.01),vec4(direction,limit));
 // One trace call site for both `All` (one nearest query) and `Moving`
 // (nearest moving hit followed by static any-hit visibility to that hit), so
 // the ray traversal and predicate are inlined once.
 var raw=RawSceneHit(vec4(0u),vec4(0.));
 let steps=select(2u,1u,world_reach_all);
 for (var step=0u;step<steps;step++) {
  var trace_ray=ray;
  var kinds=select(SCENE_KIND_MOVING,SCENE_KINDS_ALL,world_reach_all);
  var any_hit=false;
  var open_end=false;
  if step==1u {
   // Under `Moving`, a static blocker before the closest moving hit leaves
   // probes/sky in charge.
   trace_ray=SceneRay(ray.origin,vec4(direction,raw.coords.x));
   kinds=SCENE_KIND_STATIC;
   any_hit=true;
   open_end=true;
  }
  let traced=scene_trace(trace_ray,kinds,any_hit,receiver_id,SCENE_SIDES_AS_RASTER,open_end);
  if step==0u {
   raw=traced;
   if raw.intersection.x==0u {
    if world_reach_all {
     let env_scale=gbuffer_environment_scale(gbuffer_load_anisotropy(world_anisotropy,pixel));
     let sky=max(vec3(0.),collection_sky_radiance(environment_map,environment_sampler,direction,0.,frame.reflection_yaw,frame.reflection_intensity))*env_scale;
     output.indirect=vec4(sky,1.);
     output.length=world.range;
    }
    return output;
   }
  } else if traced.intersection.x!=0u {
   return output;
  }
 }
 let hit=scene_decode_hit(raw,origin,direction);
 let spread=world_reflection_spread(receiver.roughness);
 output.indirect=vec4(shade_ray_hit(hit,-direction,SHADOW_RECEIVER_CAPTURE,vec3(0.),spread),1.);
 output.length=hit.distance;
 return output;
}
fn world_trace_group(group:vec3<u32>,lane:u32) {
 let index=(group.y*WORLD_GROUP_ROW+group.x)*WORLD_TRACE_THREADS+lane;
 // A ray a tracing pixel at most, whatever the count holds (AR-12).
 if index>=min(world.rays,u32(world.reduced.x)*u32(world.reduced.y)) {
  return;
 }
 let pixel=world_unpack_ray(textureLoad(world_rays,world_ray_texel(index),0).x);
 let tracing=pixel/WORLD_DOWNSCALE;
 let ray=world_trace_ray(tracing,vec2<i32>(pixel));
 textureStore(world_indirect,tracing,ray.indirect);
 textureStore(world_direction_pdf,tracing,ray.direction_pdf);
 textureStore(world_length,tracing,vec4(ray.length));
}
@compute @workgroup_size(WORLD_TRACE_THREADS)
fn world_trace(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 world_trace_group(group,lane);
}
@compute @workgroup_size(WORLD_TRACE_THREADS)
fn world_trace_observed(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 world_trace_group(group,lane);
 scene_store_costs(group.y*WORLD_GROUP_ROW+group.x,lane,0u,scene_ray_work);
}
