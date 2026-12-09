// Source completion: each opaque receiver's ambient occlusion of its ambient
// light, and its environment and probe specular, which the forward pass
// excludes, as probe captures do; and the composition that blends a
// screen-space method's reflections over it. A program composes it with
// the deferred dynamic GI light's provider, source_gi.wgsl or
// source_gi_none.wgsl, exactly one.

// Source-completion camera. With SOURCE_FOG, the frame's fog volume fogs
// what completion and composition write; `fog` holds its slices (fog.wgsl's
// FogLayout, last) and `sky_affect` the share of its fog the sky takes.
// SOURCE_ORTHOGRAPHIC marks an orthographic projection
// (projection_perspective false).
struct SourceCamera {
 inverse:mat4x4<f32>,
 eye:vec4<f32>,
 forward:vec3<f32>,
 flags:u32,
 sky_affect:f32,
 @align(16) fog:FogLayout,
}
const SOURCE_FOG:u32=1u;
const SOURCE_ORTHOGRAPHIC:u32=2u;
// The frame's fog volume (stages/fog.wgsl) and its sampler.
@group(0) @binding(25) var source_fog_volume:texture_3d<f32>;
@group(0) @binding(26) var source_fog_sampler:sampler;
// False leaves out environment and probe specular (a diagnostics layer).
override application_environment_enabled:bool=true;

// The reflection environment: the prefiltered sky's yaw and intensity, the
// width of the screen-space method's fade in perceptual roughness, and the
// alpha roughness below which the method traces a lobe (reflections/mod.rs).
struct ReflectionEnvironment {
 yaw:f32,
 intensity:f32,
 fade:f32,
 traced:f32,
}
// The frame environment's PMREM atlas and its sampler, as lit group 0
// binds them (environment.wgsl reads them by these names).
@group(0) @binding(8) var environment_map:texture_2d_array<f32>;
@group(0) @binding(10) var environment_sampler:sampler;
@group(0) @binding(12) var<uniform> env:ReflectionEnvironment;
@group(0) @binding(13) var receiver_material:texture_2d<f32>;

// A receiver's specular lobes (specular_lobes.wgsl) from its G-buffer at
// `world`, seen from the camera; `anisotropy` is its anisotropy target's
// texel (gbuffer_anisotropy).
fn source_lobes(normals:vec4<f32>,material:GBufferMaterial,f0:vec4<f32>,anisotropy:vec4<f32>,world:vec3<f32>,camera:SourceCamera)->array<SpecularLobe,2> {
 let view=pbr_view(world,camera.eye.xyz,-camera.forward,(camera.flags&SOURCE_ORTHOGRAPHIC)==0u);
 let normal=gbuffer_base_normal(normals);
 let base_dfg=lookup_dfg(source_lookup_tables,environment_sampler,specular_nv(normal,view),material.roughness);
 return specular_lobes(normal,gbuffer_coat_normal(normals),view,f0.rgb,material.f90,material.roughness,base_dfg,material.coat,material.coat_roughness,gbuffer_anisotropy(anisotropy),source_lookup_tables,environment_sampler);
}
// A lobe's environment and probe specular at `world` along `lobe`, occluded
// (occlusion_environment_bent): the probes' by `material_occlusion` and the
// frame's `ambient_occlusion` bent-normal cone, the sky's by those with the
// volumes' directional `sky_visibility`.
fn source_occluded_environment(world:vec3<f32>,lobe:SpecularLobe,coat:bool,environment_scale:f32,tile:u32,material_occlusion:f32,ambient_occlusion:vec4<f32>,sky_visibility:f32,f0:vec3<f32>)->vec3<f32> {
 let environment=source_environment(world,lobe.direction,lobe.roughness,environment_scale,tile);
 return occlusion_environment_bent(lobe,coat,environment.probes,environment.sky,material_occlusion,ambient_occlusion,sky_visibility,f0);
}
fn source_world(z:f32,id:vec2<u32>,size:vec2<u32>,camera:SourceCamera)->vec3<f32> {
 let uv=(vec2<f32>(id)+vec2(0.5))/vec2<f32>(size);
 let h=camera.inverse*vec4(uv*vec2(2.,-2.)+vec2(-1.,1.),z,1.);
 return h.xyz/h.w;
}
// The fog between the camera and a receiver `view_depth` metres deep at
// pixel `id` of `size`: the light it scatters toward the camera (rgb) and its
// transmittance (a); none without SOURCE_FOG.
fn source_fog(view_depth:f32,id:vec2<u32>,size:vec2<u32>,camera:SourceCamera)->vec4<f32> {
 if (camera.flags&SOURCE_FOG)==0u {
  return vec4(0.,0.,0.,1.);
 }
 let uv=(vec2<f32>(id)+vec2(.5))/vec2<f32>(size);
 return fog_volume_sample(source_fog_volume,source_fog_sampler,uv,view_depth,camera.fog);
}
// The fog over the sky at pixel `id` of `size`: the volume's fog alone,
// never the air's aerial perspective, which the sky-view table already holds,
// taken by Fog::sky_affect: Godot b130438's mix(sky, fogged sky,
// volumetric_fog_sky_affect)
// (servers/rendering/renderer_rd/shaders/environment/sky.glsl), MIT
// (src/LICENSE-godot.txt), as one mix of the fog with no fog. None without
// SOURCE_FOG.
fn source_sky_fog(id:vec2<u32>,size:vec2<u32>,camera:SourceCamera)->vec4<f32> {
 if (camera.flags&SOURCE_FOG)==0u {
  return vec4(0.,0.,0.,1.);
 }
 let uv=(vec2<f32>(id)+vec2(.5))/vec2<f32>(size);
 let fog=textureSampleLevel(source_fog_volume,source_fog_sampler,fog_sky_coordinate(uv,camera.fog),0.);
 return mix(vec4(0.,0.,0.,1.),fog,camera.sky_affect);
}
// The view depth of a receiver at `world`.
fn source_view_depth(world:vec3<f32>,camera:SourceCamera)->f32 {
 return dot(world-camera.eye.xyz,camera.forward);
}
struct CompletedSource {
 color:vec4<f32>,
 incident:vec4<f32>,
}
// A lit receiver's ambient light (gbuffer_ambient) loses what its
// `visibility` (source_visibility) hides: of its diffuse share, what the
// visibility's multi-bounce on its albedo hides (occlusion_diffuse), or the
// visibility alone for a negative sentinel albedo; of its multiple scattering, what its base lobe's specular
// occlusion hides (occlusion_ambient). A screen-space method's traced lobe takes no
// environment specular here; the method's composition adds it by
// confidence. Incident radiance includes both lobes so another receiver
// sees the fully lit source, independently of tracing. The ambient light's
// `sky_visibility` is the volumes' a(n) at it. An opaque
// receiver's alpha is 1, as glTF's OPAQUE and MASK modes ignore its
// material's, where lit colour's alpha held its multiple scattering's share;
// the sky keeps `alpha`.
fn complete_source(scene:vec3<f32>,alpha:f32,ambient:GBufferAmbient,normals:vec4<f32>,material:GBufferMaterial,f0:vec4<f32>,anisotropy:vec4<f32>,z:f32,id:vec2<u32>,size:vec2<u32>,camera:SourceCamera,traced:f32,occlusion:vec4<f32>)->CompletedSource {
 var incoming=scene;
 var incident=scene;
 let sky_visibility=ambient.sky_visibility;
 var completed_alpha=alpha;
 var fog=source_sky_fog(id,size,camera);
 if z>0. {
  completed_alpha=1.;
  let world=source_world(z,id,size,camera);
  if gbuffer_lit(f0) {
   let material_occlusion=gbuffer_occlusion(f0);
   let visibility=occlusion_visibility(material_occlusion,occlusion.x);
   let lobes=source_lobes(normals,material,f0,anisotropy,world,camera);
   if visibility<1. {
    let base=lobes[SPECULAR_BASE];
    let multi_occlusion=occlusion_multiscatter(base.nv,base.roughness,visibility,f0.rgb);
    incoming=occlusion_ambient(incoming,ambient.diffuse,ambient.multi,occlusion_diffuse(visibility,vec3(ambient.albedo)),multi_occlusion);
    incident=incoming;
   }
   let traced_lobe=specular_traced_lobe(material.coat);
   for(var lobe=SPECULAR_BASE;lobe<=SPECULAR_COAT;lobe++) {
    if lobe==SPECULAR_COAT && material.coat<=0. {
     continue;
    }
    let environment=source_occluded_environment(world,lobes[lobe],lobe==SPECULAR_COAT,gbuffer_environment_scale(anisotropy),source_probes(id),material_occlusion,occlusion,sky_visibility,f0.rgb)*lobes[lobe].response;
    incident+=environment;
    if lobe!=traced_lobe || !specular_traces(lobes[lobe].roughness,traced) {
     incoming+=environment;
    }
   }
  }
  fog=source_fog(source_view_depth(world,camera),id,size,camera);
 }
 return CompletedSource(vec4(fog_composite(incoming,fog),completed_alpha),vec4(fog_composite(incident,fog),completed_alpha));
}

// Lit colour, read through finite_scene_color, as is the ambient light
// within it (source_ambient): a texel of either holds +infinity where a lit,
// emissive or ambient value passed binary16's range on a backend that rounds
// overflow to infinity, which an occlusion share, a fog transmittance of 0
// or infinity less infinity would make NaN (#801).
@group(0) @binding(0) var source_scene:texture_2d<f32>;
@group(0) @binding(2) var source_output:texture_storage_2d<rgba16float,write>;
@group(0) @binding(3) var source_normal:texture_2d<f32>;
@group(0) @binding(4) var source_f0:texture_2d<f32>;
@group(0) @binding(5) var source_depth:texture_depth_2d;
@group(0) @binding(6) var<uniform> source_camera:SourceCamera;
// Lit group 0's lookup tables, for the DFG table (lookup_tables.wgsl).
@group(0) @binding(7) var source_lookup_tables:texture_2d_array<f32>;
@group(0) @binding(17) var source_anisotropy:texture_2d<f32>;
@group(0) @binding(18) var baked:texture_cube_array<f32>;
@group(0) @binding(19) var<storage,read> collection:ProbeCollection;
// Each tile's probe buckets (probe_culling.wgsl), from its first.
@group(0) @binding(21) var<storage,read> probe_tiles:array<u32>;
fn source_probes(p:vec2<u32>)->u32 {
 let tiles_x=(textureDimensions(source_depth).x+PROBE_TILE_SIZE-1u)/PROBE_TILE_SIZE;
 return ((p.y/PROBE_TILE_SIZE)*tiles_x+p.x/PROBE_TILE_SIZE)*PROBE_BUCKETS;
}
// Wicked's TiledLighting loads each bucket of the tile as it walks it.
fn source_environment(world:vec3<f32>,direction:vec3<f32>,rough:f32,sky_scale:f32,tile:u32)->EnvironmentSpecular {
 if !application_environment_enabled {
  return EnvironmentSpecular(vec3(0.),vec3(0.));
 }
 var sum=ProbeSum(vec3(0.),0.);
 for(var bucket=0u;bucket<collection_buckets();bucket++) {
  sum=collection_bucket(sum,bucket,probe_tiles[tile+bucket],world,direction,rough,environment_sampler);
 }
 return collection_resolve(sum,direction,rough,sky_scale,environment_map,environment_sampler,env.yaw,env.intensity);
}
// The frame's accumulated XeGTAO visibility and bent normal
// (ambient_visibility.wgsl; the opaque stage's ambient occlusion keeps it
// whole, AO-6), or one word of AMBIENT_VISIBILITY_OPEN when ambient
// occlusion is off.
@group(0) @binding(22) var source_ambient_occlusion:texture_2d<u32>;
// Pixel `id`'s ambient visibility texel: its visibility in x, its bent
// normal in yzw.
fn source_ambient_texel(id:vec2<u32>)->vec4<f32> {
 let p=min(id,textureDimensions(source_ambient_occlusion)-vec2(1u));
 return ambient_visibility_decode(textureLoad(source_ambient_occlusion,p,0).x);
}
// A lit receiver's visibility with G-buffer F0 `f0` and ambient visibility
// texel `occlusion`: the lesser of its material's occlusion and the frame's
// ambient occlusion (occlusion_visibility).
fn source_visibility(f0:vec4<f32>,occlusion:vec4<f32>)->f32 {
 return occlusion_visibility(gbuffer_occlusion(f0),occlusion.x);
}
@group(0) @binding(14) var incident_output:texture_storage_2d<rgba16float,write>;
// The ambient light within source_scene before occlusion, and in alpha the
// volumes' sky visibility; source_scene's alpha holds its
// multiple scattering's share (shading/gbuffer.wgsl). Completion takes what
// each lit receiver's visibility hides out of the beauty
// (complete_source), before adding specular.
@group(0) @binding(24) var source_ambient:texture_2d<f32>;
// The sky visibility completion found at each deferred pixel
// (source_gi.wgsl's source_gi_sky), which composition reads; one texel
// while no pixel is deferred or no method's result is composed.
@group(0) @binding(28) var source_deferred_sky:texture_2d<f32>;
// A lit pixel's sky visibility from its ambient texel `ambient` and lit
// colour's alpha `split`: the texel's, or a deferred pixel's as completion
// found it.
fn source_sky_visibility(p:vec2<i32>,ambient:vec4<f32>,split:f32)->f32 {
 if gbuffer_deferred(split) {
  let at=min(vec2<u32>(p),textureDimensions(source_deferred_sky)-vec2(1u));
  return textureLoad(source_deferred_sky,at,0).r;
 }
 return gbuffer_sky_visibility(ambient);
}
// False writes only the composite: no screen-space method runs to read the
// incident radiance, and incident_output is a stand-in (reflections/source.rs).
override incident_radiance_enabled:bool=true;
// Keep fully lit incident radiance separate from the composition base, which
// excludes the traced lobe until compose_screen_space replaces it by confidence.
// Filament 0e1ad7d4 filament/src/details/Renderer.cpp exports
// colorPassOutput.linearColor for SSR history; Godot's screen_space_reflection.glsl samples
// source_last_frame. We complete current-frame environment lighting here instead
// of feeding back previous-frame SSR. No upstream code is copied in this split.
@compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3<u32>) {
 if any(id.xy>=textureDimensions(source_output)) {
  return;
 }
 let p=vec2<i32>(id.xy);
 let size=textureDimensions(source_output);
 let c=finite_scene_color(textureLoad(source_scene,p,0));
 let z=textureLoad(source_depth,p,0);
 let f0=textureLoad(source_f0,p,0);
 let anisotropy=textureLoad(source_anisotropy,p,0);
 var normals=vec4(0.);
 var material=gbuffer_material(vec4(0.));
 var ambient=GBufferAmbient(vec3(0.),vec3(0.),1.,-1.);
 var occlusion=vec4(1.,0.,0.,0.);
 var scene=max(vec3(0.),c.rgb);
 // The deferred dynamic GI light, 0 where the pixel has none.
 var deferred=vec4(0.);
 if z>0. && gbuffer_lit(f0) {
  normals=textureLoad(source_normal,p,0);
  material=gbuffer_material(textureLoad(receiver_material,p,0));
  let stored=finite_scene_color(textureLoad(source_ambient,p,0));
  occlusion=source_ambient_texel(id.xy);
  if gbuffer_deferred(c.a) {
   // The cascades' light the camera's lighting left here, times the
   // response it recorded, joins the beauty whole, before completion
   // occludes it with the rest.
   deferred=source_deferred_light(id.xy,size,z,normals,material,occlusion,anisotropy,source_camera);
   ambient=gbuffer_deferred_ambient(stored,c.a,deferred);
   scene+=ambient.diffuse+ambient.multi;
  } else {
   ambient=gbuffer_ambient(stored,c.a);
  }
 }
 source_deferred_keep(p,deferred);
 let completed=complete_source(scene,c.a,ambient,normals,material,f0,anisotropy,z,id.xy,size,source_camera,env.traced,occlusion);
 textureStore(source_output,p,completed.color);
 if incident_radiance_enabled {
  textureStore(incident_output,p,completed.incident);
 }
}

// Screen-space composition, after a screen-space method ran (vertex entry
// fullscreen_vs): the traced lobe's specular is its split-sum response times
// the method's radiance (rgb, premultiplied by its confidence a) plus this
// receiver's specular-occluded environment and probe specular for the rest,
// then fogged as source completion fogs: by the fog's transmittance alone,
// since completion added the light it scatters. The method fades out over the last
// env.fade of perceptual roughness below its cutoff (Bevy's SSR over 0.05,
// Godot's over 0.1), so no seam shows where a roughness crosses it. Under a
// blended receiver (the surface depth nearer than the opaque depth) the
// method traced the receiver, which composes its result itself, and world
// rays skipped the pixel: the opaque lobe takes its environment and probe
// specular alone. A pixel whose traced lobe the method does not trace (the
// sky, an unlit surface, a lobe at or above the cutoff) adds nothing and is
// discarded before anything else is read, as is the environment where the
// method's result and world rays leave the fallback no share.
@group(0) @binding(20) var screen_space:texture_2d<f32>;
// World-space reflection rays (world_reflections.wgsl): radiance premultiplied
// by the share of rays that hit what they reach (a); probes and sky fill the rest.
@group(0) @binding(23) var world_space:texture_2d<f32>;
// The surface depth (the Surface contract, specs/sgl3d-architecture.md).
@group(0) @binding(27) var source_surface_depth:texture_depth_2d;
@fragment fn compose_screen_space(@builtin(position) position:vec4<f32>)->@location(0) vec4<f32> {
 let p=vec2<i32>(position.xy);
 let z=textureLoad(source_depth,p,0);
 let f0=textureLoad(source_f0,p,0);
 if z<=0. || !gbuffer_lit(f0) {
  discard;
 }
 let material=gbuffer_material(textureLoad(receiver_material,p,0));
 // The traced lobe's roughness as source_lobes gives it.
 if !specular_traces(gbuffer_traced_roughness(material,true),env.traced) {
  discard;
 }
 let under_receiver=gbuffer_under_receiver(textureLoad(source_surface_depth,p,0),z);
 let id=vec2<u32>(p);
 let size=textureDimensions(source_depth);
 let world=source_world(z,id,size,source_camera);
 let anisotropy=textureLoad(source_anisotropy,p,0);
 let lobes=source_lobes(textureLoad(source_normal,p,0),material,f0,anisotropy,world,source_camera);
 var reflected=vec4(0.);
 var world_hit=vec4(0.);
 if !under_receiver {
  reflected=textureLoad(screen_space,p,0);
  if all(id<textureDimensions(world_space)) {
   world_hit=textureLoad(world_space,p,0);
  }
 }
 let traced_lobe=specular_traced_lobe(material.coat);
 let lobe=lobes[traced_lobe];
 let fade=specular_trace_fade(lobe.roughness,sqrt(env.traced),env.fade);
 var fallback=world_hit.rgb;
 // The environment's share of the lobe: none where the method's result
 // and the world rays hold all of it.
 if specular_fallback_share(reflected.a,fade)*(1.-world_hit.a)!=0. {
  let occlusion=source_ambient_texel(id);
  let sky_visibility=source_sky_visibility(p,textureLoad(source_ambient,p,0),textureLoad(source_scene,p,0).a);
  let environment=source_occluded_environment(world,lobe,traced_lobe==SPECULAR_COAT,gbuffer_environment_scale(anisotropy),source_probes(id),gbuffer_occlusion(f0),occlusion,sky_visibility,f0.rgb);
  fallback+=environment*(1.-world_hit.a);
 }
 let specular=specular_traced(lobe,reflected,fade,fallback);
 return vec4(specular*source_fog(source_view_depth(world,source_camera),id,size,source_camera).a,0.);
}
