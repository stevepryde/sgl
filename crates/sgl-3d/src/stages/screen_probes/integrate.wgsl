// The screen probes' integration: each probe's 8×8 radiance from what the
// last frame's probes about it hold, seen from its own position, with the
// frame's rays over the texels they traced. A workgroup is a probe, a
// thread a texel.
//
// Ports FfxBrixelizerGIReprojectScreenProbes (ffx_brixelizergi_main.h
// 607–854, see common.wgsl) and the blend of FillScreenProbes 981–988: a
// new probe's texels from the kept probes that share its surface, each kept
// texel's hit point scattered to the texel the new probe sees it in.
// Changed: a traced texel holds its ray whole, where Brixelizer GI blends a
// quarter of it into the texel's history (temporal_blend): a probe that
// stands elsewhere each frame sees a near surface under another direction
// and solid angle than the kept probes did, and the blend smeared an
// emitter's light over a tile or more and lost a third of it (D-167), so
// the kept probes stand only for the texels a frame does not trace, and a
// pixel's own history averages the rays; each kept probe gives a texel of
// the new probe the nearest of its hit points that fall in it, chosen by an
// atomic minimum, and the four kept probes' are then summed in one order,
// where Brixelizer GI adds every hit point's radiance into quantised atomic
// sums, whose integer range a bright radiance overflows and whose float sum
// would follow the threads' order (D-85); the kept probes are the four
// about the probe's place in the last frame's lattice, weighed bilinearly,
// where Brixelizer GI takes the 3×3 about the best match.
@group(0) @binding(0) var<uniform> probes:ScreenProbeParams;
@group(0) @binding(1) var probe_position:texture_2d<f32>;
@group(0) @binding(2) var probe_normal:texture_2d<f32>;
@group(0) @binding(3) var probe_source:texture_2d<f32>;
// The last frame's probes and their radiance.
@group(0) @binding(4) var previous_position:texture_2d<f32>;
@group(0) @binding(5) var previous_normal:texture_2d<f32>;
@group(0) @binding(6) var previous_radiance:texture_2d<f32>;
// The frame's rays (trace.wgsl's probe_rays).
@group(0) @binding(7) var probe_rays:texture_2d<u32>;
// Each texel's radiance (rgb) and hit distance (a: 0 where it holds
// nothing, SCREEN_PROBE_SKY for a miss).
@group(0) @binding(8) var probe_radiance:texture_storage_2d<rgba16float,write>;

// What each texel takes from each of the four kept probes: of the kept
// texels whose hit points the new probe sees in it, the nearest, as the
// bits of its distance from the new probe above the kept texel's index
// (INTEGRATE_NONE: none). The nearest hides the others from the new probe.
var<workgroup> integrate_seen:array<array<atomic<u32>,SCREEN_PROBE_TEXELS>,SCREEN_PROBE_TAPS>;
const INTEGRATE_NONE:u32=0xffffffffu;
const INTEGRATE_TEXEL_MASK:u32=0x3fu;

// Where the hit point of a kept probe at `kept`, `distance` along
// `direction`, lies from a probe at `position`: its direction (xyz) and
// distance (w). A miss lies along the same direction from both.
fn integrate_seen_from(kept:vec3<f32>,direction:vec3<f32>,distance:f32,position:vec3<f32>)->vec4<f32> {
 if distance>=SCREEN_PROBE_DISTANT {
  return vec4(direction,SCREEN_PROBE_SKY);
 }
 let to=kept+direction*distance-position;
 let range=length(to);
 if range<=0. {
  return vec4(direction,SCREEN_PROBE_NEAR);
 }
 return vec4(to/range,clamp(range,SCREEN_PROBE_NEAR,SCREEN_PROBE_FAR));
}
@compute @workgroup_size(SCREEN_PROBE_SIDE,SCREEN_PROBE_SIDE)
fn integrate(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) thread:vec3<u32>) {
 let tile=group.xy;
 let texel=thread.xy;
 let index=texel.y*SCREEN_PROBE_SIDE+texel.x;
 let inside=all(tile<probes.tiles);
 var probe=ScreenProbe(vec3(0.),0.,vec3(0.,0.,1.),true,false);
 if inside {
  probe=screen_probe_unpack(textureLoad(probe_position,tile,0),textureLoad(probe_normal,tile,0));
 }
 // The kept probes that share the probe's surface, and their weights.
 var kept_tiles:array<vec2<u32>,SCREEN_PROBE_TAPS>;
 var kept_positions:array<vec3<f32>,SCREEN_PROBE_TAPS>;
 var kept_normals:array<vec3<f32>,SCREEN_PROBE_TAPS>;
 var kept_apart:array<f32,SCREEN_PROBE_TAPS>;
 var kept_weights:array<f32,SCREEN_PROBE_TAPS>;
 var source=vec4(0.);
 if probe.valid {
  source=textureLoad(probe_source,tile,0);
 }
 let footprint=screen_probe_footprint(source.xy,probes.previous_lattice,probes.size);
 for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
  atomicStore(&integrate_seen[tap][index],INTEGRATE_NONE);
  kept_weights[tap]=0.;
  if source.w<=0. {
   continue;
  }
  let at=footprint.base+SCREEN_PROBE_TAP_OFFSETS[tap];
  if any(at<vec2(0)) || any(at>=vec2<i32>(probes.tiles)) {
   continue;
  }
  let kept=screen_probe_unpack(textureLoad(previous_position,at,0),textureLoad(previous_normal,at,0));
  if !kept.valid {
   continue;
  }
  kept_tiles[tap]=vec2<u32>(at);
  kept_positions[tap]=kept.position+probes.shift;
  kept_normals[tap]=kept.normal;
  kept_apart[tap]=length(kept_positions[tap]-probe.position);
  kept_weights[tap]=footprint.weights[tap]*screen_probe_weight(probe.position,probe.normal,probe.depth,kept_positions[tap],kept.normal);
 }
 workgroupBarrier();
 // Each kept probe's texel of this thread, to the texel the new probe sees
 // its hit point in.
 let centre=screen_probe_texel_direction(texel,vec2(.5));
 for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
  if kept_weights[tap]<=0. {
   continue;
  }
  let held=textureLoad(previous_radiance,screen_probe_atlas(kept_tiles[tap],texel),0);
  if held.a<=0. {
   continue;
  }
  let seen=integrate_seen_from(kept_positions[tap],screen_probe_seen(centre,kept_normals[tap]),held.a,probe.position);
  // A hit point far enough that both probes see it alike stays in its
  // texel: its place within the texel is not known, and its centre's hit
  // point would cross to a neighbour.
  var into=texel;
  if kept_apart[tap]>SCREEN_PROBE_PARALLAX*min(held.a,seen.w) {
   into=screen_probe_texel(seen.xyz);
  }
  atomicMin(&integrate_seen[tap][into.y*SCREEN_PROBE_SIDE+into.x],(bitcast<u32>(seen.w)&~INTEGRATE_TEXEL_MASK)|index);
 }
 workgroupBarrier();
 // The texel's radiance and distance.
 var value=vec4(0.);
 if probe.valid && screen_probe_traces(texel,probe.normal) {
  var sum=vec3(0.);
  var total=0.;
  var most=0.;
  var distance=0.;
  for(var tap=0u;tap<SCREEN_PROBE_TAPS;tap++) {
   if kept_weights[tap]<=0. {
    continue;
   }
   let seen=atomicLoad(&integrate_seen[tap][index]);
   if seen==INTEGRATE_NONE {
    continue;
   }
   let kept_index=seen&INTEGRATE_TEXEL_MASK;
   let kept_texel=vec2(kept_index%SCREEN_PROBE_SIDE,kept_index/SCREEN_PROBE_SIDE);
   let held=textureLoad(previous_radiance,screen_probe_atlas(kept_tiles[tap],kept_texel),0);
   sum+=held.rgb*kept_weights[tap];
   total+=kept_weights[tap];
   // The distance of the probe that weighs most: a mean of a hit's and a
   // miss's would be neither.
   if kept_weights[tap]>most {
    most=kept_weights[tap];
    distance=integrate_seen_from(kept_positions[tap],screen_probe_seen(screen_probe_texel_direction(kept_texel,vec2(.5)),kept_normals[tap]),held.a,probe.position).w;
   }
  }
  if total>0. {
   value=vec4(sum/total,distance);
  }
  let ray=textureLoad(probe_rays,screen_probe_atlas(tile,texel),0);
  if ray.z==probes.serial {
   let red_green=unpack2x16float(ray.x);
   let blue_distance=unpack2x16float(ray.y);
   // A traced texel holds its ray: what the kept probes saw from their
   // places stands only for the texels this frame did not trace.
   value=vec4(vec3(red_green,blue_distance.x),blue_distance.y);
  }
 }
 if inside {
  textureStore(probe_radiance,screen_probe_atlas(tile,texel),value);
 }
}
