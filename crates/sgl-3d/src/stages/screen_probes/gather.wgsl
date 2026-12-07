// The screen probes' gather: each lit opaque pixel's irradiance / PI over
// its mapped normal and the sky's visibility there, from the four probes
// about it, accumulated over the frames its surface stays in view.
//
// Ports FfxBrixelizerGIInterpolateScreenProbes (ffx_brixelizergi_main.h
// 1446–1577, see common.wgsl) and ReprojectGI 999–1051: a pixel's four
// probes weighed by their normals and by the distance from its tangent
// plane, the result blended into a reprojected history by its frame count.
// Changed: each probe's light is its irradiance map's at the pixel's
// normal, one filtered sample (project.wgsl), where Brixelizer GI evaluates
// nine harmonics' coefficients; the history is not
// clipped toward the frame's value (FfxBrixelizerGIClipAABB), which keeps
// the dim frames of a small bright source and loses the bright ones: a
// pixel's light is the mean of its last SCREEN_PROBE_MAX_HISTORY frames;
// the four probes are the lattice's about the pixel and
// weigh bilinearly too; where none shares the pixel's surface it keeps its
// history, or without one takes the four by their depth alone, where
// Brixelizer GI falls back to its world cache's harmonics
// (FfxBrixelizerGIInterpolateBrickSH); the history is rejected by the
// G-buffer's depth motion, as the ambient occlusion rejects its own (AO-5),
// within a threshold widened by the surface's slant, where Brixelizer GI
// reads a disocclusion mask.
@group(0) @binding(0) var<uniform> probes:ScreenProbeParams;
@group(0) @binding(1) var gather_depth:texture_depth_2d;
@group(0) @binding(2) var gather_normal:texture_2d<f32>;
@group(0) @binding(3) var gather_f0:texture_2d<f32>;
@group(0) @binding(4) var gather_motion:texture_2d<f32>;
@group(0) @binding(5) var probe_position:texture_2d<f32>;
@group(0) @binding(6) var probe_normal:texture_2d<f32>;
// The probes' irradiance maps (project.wgsl), read bilinearly.
@group(0) @binding(7) var probe_light:texture_2d<f32>;
// What the last frame kept of each pixel and what this one keeps: its
// irradiance / PI (rgb) and sky visibility (a), the stage's output, and its
// view depth and frame count (screen_probe_pack_state).
@group(0) @binding(8) var previous_light:texture_2d<f32>;
@group(0) @binding(9) var previous_state:texture_2d<u32>;
@group(0) @binding(10) var kept_light:texture_storage_2d<rgba16float,write>;
@group(0) @binding(11) var kept_state:texture_storage_2d<r32uint,write>;
@group(0) @binding(12) var probe_sampler:sampler;

// The least bilinear weight a probe of the four keeps, so that the one
// probe that shares a pixel's surface lights it from the far corner too.
const GATHER_LEAST_WEIGHT:f32=.01;
// The least share of its history's footprint a pixel accumulates onto (the
// ambient occlusion's, AO-6).
const GATHER_LEAST_HISTORY:f32=.01;

@compute @workgroup_size(8,8)
fn gather(@builtin(global_invocation_id) id:vec3<u32>) {
 let pixel=id.xy;
 if any(pixel>=probes.size) {
  return;
 }
 let device_depth=textureLoad(gather_depth,pixel,0);
 if device_depth<=0. || !gbuffer_lit(textureLoad(gather_f0,pixel,0)) {
  textureStore(kept_light,pixel,vec4(0.));
  textureStore(kept_state,pixel,vec4(0u));
  return;
 }
 let position=screen_probe_world(pixel,device_depth,probes);
 let depth=screen_probe_view_depth(device_depth,probes);
 let normals=textureLoad(gather_normal,pixel,0);
 let normal=gbuffer_coat_normal(normals);
 let base_normal=gbuffer_base_normal(normals);
 let maps=vec2<f32>(textureDimensions(probe_light));
 // The four probes: by the surface they share with the pixel, and by
 // their depth alone.
 let footprint=screen_probe_footprint(vec2<f32>(pixel),probes.lattice,probes.size);
 var lights:array<vec4<f32>,SCREEN_PROBE_TAPS>;
 var sharing:array<f32,SCREEN_PROBE_TAPS>;
 var near:array<f32,SCREEN_PROBE_TAPS>;
 var sharing_total=0.;
 var near_total=0.;
 for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
  let tile=vec2<u32>(clamp(footprint.base+SCREEN_PROBE_TAP_OFFSETS[tap],vec2(0),vec2<i32>(probes.tiles)-1));
  lights[tap]=vec4(0.);
  sharing[tap]=0.;
  near[tap]=0.;
  let probe=screen_probe_unpack(textureLoad(probe_position,tile,0),textureLoad(probe_normal,tile,0));
  if !probe.valid {
   continue;
  }
  // Its light over the pixel's normal: below zero where it holds none.
  let light=textureSampleLevel(probe_light,probe_sampler,screen_probe_map_at(tile,base_normal,probe.normal)/maps,0.);
  if light.a<0. {
   continue;
  }
  lights[tap]=vec4(min(light.rgb,vec3(SCREEN_PROBE_RADIANCE_MAX)),light.a);
  let weight=max(footprint.weights[tap],GATHER_LEAST_WEIGHT);
  // A probe shares the pixel's surface from SCREEN_PROBE_SHARED on: one
  // that weighs less, alone, would light the pixel whole once the weights
  // are made to sum to 1, as a probe of the floor under a wall's edge
  // whose normal a rounding leaves a hair under a right angle from it.
  let surface=screen_probe_weight(position,normal,depth,probe.position,probe.normal);
  if surface>=SCREEN_PROBE_SHARED {
   sharing[tap]=weight*surface;
  }
  let apart=(probe.depth-depth)/(SCREEN_PROBE_PLANE*depth);
  near[tap]=weight/(1.+apart*apart);
  sharing_total+=sharing[tap];
  near_total+=near[tap];
 }
 let found=sharing_total>0.;
 var value=vec4(0.);
 if found || near_total>0. {
  for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
   let weight=select(near[tap]/max(near_total,1e-30),sharing[tap]/max(sharing_total,1e-30),found);
   value+=lights[tap]*weight;
  }
 }
 // The pixel's history, where its surface was in the last frame's view.
 let motion=textureLoad(gather_motion,pixel,0);
 let previous=screen_probe_previous_pixel(pixel,motion,probes);
 let base=floor(previous);
 let f=previous-base;
 let weights=vec4((1.-f.x)*(1.-f.y),f.x*(1.-f.y),(1.-f.x)*f.y,f.x*f.y);
 let expected=depth+motion.z;
 // A surface seen at a slant changes depth from one pixel to the next by
 // the tangent of the slant, and a jittered frame samples it a pixel's part
 // aside: the threshold widens by the slant's secant, to ten times.
 let along=normalize(screen_probe_world(pixel,device_depth*.5,probes)-position);
 let threshold=SCREEN_PROBE_DEPTH_THRESHOLD/max(abs(dot(normal,along)),.1);
 var history=vec4(0.);
 var frames=0.;
 var total=0.;
 if probes.run>0u && motion.w>0. && expected>0. {
  for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
   let at=vec2<i32>(base)+SCREEN_PROBE_TAP_OFFSETS[tap];
   if weights[tap]<=0. || any(at<vec2(0)) || any(at>=vec2<i32>(probes.size)) {
    continue;
   }
   let state=textureLoad(previous_state,at,0).x;
   let count=screen_probe_state_count(state);
   let old=screen_probe_state_depth(state);
   if count>0. && abs(old-expected)<threshold*old {
    history+=textureLoad(previous_light,at,0)*weights[tap];
    frames+=count*weights[tap];
    total+=weights[tap];
   }
  }
 }
 var kept=vec4(0.);
 var count=0.;
 if total>GATHER_LEAST_HISTORY {
  history/=total;
  frames/=total;
  if found {
   count=min(frames+1.,SCREEN_PROBE_MAX_HISTORY);
   kept=mix(history,value,1./count);
  } else {
   // No probe shares its surface this frame: the lattice moves on, and a
   // later frame's will.
   kept=history;
   count=frames;
  }
 } else if found || near_total>0. {
  // Light from probes of another surface, by their depth alone, is shown
  // and never accumulated: a count of zero is no history to the next frame.
  kept=value;
  count=select(0.,1.,found);
 }
 textureStore(kept_light,pixel,kept);
 textureStore(kept_state,pixel,vec4(screen_probe_pack_state(depth,round(count)),0u,0u,0u));
}
