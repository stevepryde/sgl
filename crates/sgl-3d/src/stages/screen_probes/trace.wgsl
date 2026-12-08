// The screen probes' trace: each probe's rays of the frame, one through
// each of the texels its turn takes, from just off its surface through the
// scene's ray source, a hit shaded as the dynamic GI probes' hits are
// (surface_ray.wgsl's shade_ray_hit, the probe-hit receiver kind: the
// surface's direct light and emission, and the dynamic GI volume's light
// for every bounce past the first), a miss taking the environment and the
// hemisphere fill along the ray. Group 0 is the dynamic GI volume's lit
// group, whose probe texture the frame's update left, group 1 the scene's;
// the stage's own are at group 3.
//
// Ports FfxBrixelizerGIFillScreenProbes (ffx_brixelizergi_main.h 894–996,
// see common.wgsl): a probe's rays from its surface pushed off along its
// normal, a miss to the environment, a hit's radiance from the world cache
// with its distance. Changed: the rays trace the scene's ray source and a
// hit is shaded, where Brixelizer GI marches its distance field and reads
// its brick cache's radiance at the hit (FfxBrixelizerGISampleRadianceCacheSH);
// the dynamic GI volume stands for that cache in the hit's bounce. A probe
// with history traces the frame's budget's share (screen_probe_rays) of
// the texels that lie over its horizon, spread evenly over an order that
// spreads any run of them over the sphere, a place on each frame, where
// Brixelizer GI traces a sixteenth of the probes whole, by a checkerboard;
// a new probe traces every texel, as Brixelizer GI's does (910–916, `skip`:
// a probe is skipped only off the checkerboard and with a reprojection),
// where the budget holds them. Each probe also takes the light the dynamic
// GI volume and the frame's ambient give its surface
// (surface_screen_share_light), which stands for the texels it holds no
// ray for (project.wgsl), where Brixelizer GI's take the mean of those it
// does (1081–1083, the probe's `stat`). A ray's
// direction is jittered within its texel, and no clip toward the probe's
// mean removes bright rays (Brixelizer GI's "crude firefly removal", 994),
// which would darken a probe by what it removed. A ray that meets a
// single-sided material from behind brings no light, as the dynamic GI
// trace takes it (stages/dynamic_gi/trace.wgsl). Each ray's random numbers
// are seeded by its texel and the stage's frame count, so two renderers
// trace the same rays (D-85).
@group(3) @binding(0) var<uniform> probes:ScreenProbeParams;
@group(3) @binding(1) var probe_position:texture_2d<f32>;
@group(3) @binding(2) var probe_normal:texture_2d<f32>;
// Each texel's ray of the frame: its radiance's red and green as two
// halves (x), its blue and its hit distance, SCREEN_PROBE_SKY for a miss
// (y), and the encode's number (z), which names the texels this frame
// traced.
@group(3) @binding(3) var probe_rays:texture_storage_2d<rgba32uint,write>;
@group(3) @binding(4) var<uniform> basis:ScreenProbeBasis;
// Each probe's light from the dynamic GI volume and the frame's ambient
// along its normal: irradiance / PI (rgb) and sky visibility (a).
@group(3) @binding(5) var probe_fallback:texture_storage_2d<rgba16float,write>;

// The place of texel `texel` (0 to 63, row by row) in the order a probe
// takes its texels in: 29 is odd, so the order holds each once, and
// neighbours in it lie apart on the sphere.
const SCREEN_PROBE_ORDER_STEP:u32=29u;
fn screen_probe_ordered(index:u32)->vec2<u32> {
 let texel=(index*SCREEN_PROBE_ORDER_STEP)%SCREEN_PROBE_TEXELS;
 return vec2(texel%SCREEN_PROBE_SIDE,texel/SCREEN_PROBE_SIDE);
}
@compute @workgroup_size(SCREEN_PROBE_TEXELS)
fn trace(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let tile=group.xy;
 if any(tile>=probes.tiles) {
  return;
 }
 let probe=screen_probe_unpack(textureLoad(probe_position,tile,0),textureLoad(probe_normal,tile,0));
 if !probe.valid {
  if lane==0u {
   textureStore(probe_fallback,tile,vec4(0.));
  }
  return;
 }
 // Whatever rays the probe traces, none included.
 if lane==0u {
  let light=surface_screen_share_light(probe.position,probe.normal,normalize(probes.eye-probe.position));
  textureStore(probe_fallback,tile,clamp(light,vec4(0.),vec4(vec3(SCREEN_PROBE_RADIANCE_MAX),1.)));
 }
 let rays=screen_probe_rays(tile,probe.fresh,probes);
 if lane>=rays {
  return;
 }
 // The texels over its horizon, in the order; a ray a texel at most.
 var traced:array<vec2<u32>,SCREEN_PROBE_TEXELS>;
 var count=0u;
 for(var index=0u;index<SCREEN_PROBE_TEXELS;index++) {
  let texel=screen_probe_ordered(index);
  if screen_probe_traces(texel,probe.normal) {
   traced[count]=texel;
   count++;
  }
 }
 let lanes=min(rays,count);
 if lane>=lanes {
  return;
 }
 // The frame's rays lie evenly over the order, a lane `count` / `lanes` of
 // it past the one before, a whole place or more, so no two take one
 // texel; and they start a place past the last frame's. Every texel is
 // then traced again within ceil(count / lanes) frames while the probe's
 // rays stay as many, and within `count` frames however they change: the
 // first lane's place passes every texel.
 let first=(probes.run%count+base_hash(vec3(tile,0u))%count)%count;
 let texel=traced[(first+lane*count/lanes)%count];
 let at=screen_probe_atlas(tile,texel);
 // The ray's direction: in one of the texel's SCREEN_PROBE_COSINE_SAMPLES
 // cells, drawn by its cosine to the probe's normal, anywhere in the cell,
 // so the texel holds its radiance's mean by that cosine. No cell above
 // the probe's plane: the centre's mirror in it.
 let random=min(hash33_unit(vec3(at,probes.run)),vec3(.999));
 let index=texel.y*SCREEN_PROBE_SIDE+texel.x;
 var total=0.;
 for(var cell=0u;cell<SCREEN_PROBE_COSINE_SAMPLES;cell++) {
  total+=max(dot(basis.directions[index*SCREEN_PROBE_COSINE_SAMPLES+cell].xyz,probe.normal),0.);
 }
 var direction=screen_probe_texel_direction(texel,vec2(.5));
 if total>0. {
  let drawn=random.z*total;
  var below=0.;
  var chosen=0u;
  for(var cell=0u;cell<SCREEN_PROBE_COSINE_SAMPLES;cell++) {
   let cosine=max(dot(basis.directions[index*SCREEN_PROBE_COSINE_SAMPLES+cell].xyz,probe.normal),0.);
   // The last cell with a cosine, should rounding leave `drawn` above
   // the sum.
   if cosine>0. && below<=drawn {
    chosen=cell;
   }
   below+=cosine;
  }
  let within=(vec2(f32(chosen%SCREEN_PROBE_COSINE_SIDE),f32(chosen/SCREEN_PROBE_COSINE_SIDE))+random.xy)/f32(SCREEN_PROBE_COSINE_SIDE);
  direction=screen_probe_texel_direction(texel,within);
 }
 direction=screen_probe_seen(direction,probe.normal);
 let origin=probe.position+probe.normal*(probe.depth*SCREEN_PROBE_BIAS);
 var radiance=vec3(0.);
 var distance=SCREEN_PROBE_SKY;
 let raw=scene_trace_nearest(SceneRay(vec4(origin,0.),vec4(direction,3.402823466e+38)),SCENE_SIDES_BOTH);
 if raw.intersection.x==0u {
  radiance=sample_environment(direction,0.)+pbr_hemisphere_radiance(direction,frame.hemisphere_sky_color,frame.hemisphere_ground_color,frame.hemisphere_intensity);
 } else {
  let hit=scene_decode_hit(raw,origin,direction);
  distance=clamp(hit.distance,SCREEN_PROBE_NEAR,SCREEN_PROBE_FAR);
  let double_sided=(scene_material(hit.material_word).values.flags&MATERIAL_DOUBLE_SIDED)!=0u;
  if hit.front_face || double_sided {
   let random=hash33_unit(vec3(at,probes.run^0x9e3779b9u));
   radiance=shade_ray_hit(hit,-direction,SHADOW_RECEIVER_PROBE_HIT,random);
  }
 }
 // What a half float holds: the atlas keeps the radiance as one.
 radiance=clamp(radiance,vec3(0.),vec3(SCREEN_PROBE_RADIANCE_MAX));
 textureStore(probe_rays,at,vec4(pack2x16float(radiance.rg),pack2x16float(vec2(radiance.b,distance)),probes.serial,0u));
}
