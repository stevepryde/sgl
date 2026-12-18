// The dynamic GI stage's blends: each probe that traced rays this frame
// gathers them into its irradiance map through each texel's estimator, and
// into its depth map, moving the probe away from surfaces it nears. One
// workgroup per probe that traced; the others keep what they hold.
//
// Ports Wicked Engine df44c3db4c4927492bc9c791eac715d98d7ed091,
// WickedEngine/shaders/ddgi_updateCS.hlsl (the ray cache loop 107–165, the
// depth weight 144–147, the depth blend of 0.02 173–177 and its border copy
// 183–189, relocation 136–139 and 206–211; DDGI_DEPTH_BORDER_OFFSETS in
// ShaderInterop_DDGI.h) and ddgi_updateCS_depth.hlsl, with revision
// 95e357f73f28d24e70ce7a1ab8f9fb954de457e4's irradiance map (ddgi_updateCS
// 215–234: each 6x6 texel's estimator and the border copy by
// DDGI_COLOR_BORDER_OFFSETS), MIT (src/LICENSE-wicked.txt). Not taken: the
// voxel grid's nudge in relocation (195–204), as SGL3D has no voxel grid,
// and the colour map's BC6H compression (248), as the sample reads what the
// blend writes. Changed (G-5, D-197): a probe with no confirmed estimate
// at its sampled pose starts its irradiance estimator (with nonzero weight on observed texels,
// and re-seeding observations == 0 texels on their first non-backface observation) and
// depth moments afresh, where Wicked starts every probe on its first frame;
// each map's history is the stage's buffers, which the blend writes on into
// the probe texture. Changed (D-197): `update_irradiance` skips single-sided
// back-face rays in radiance accumulation (matching NVIDIA RTXGI
// `ProbeBlendingCS.hlsl`, practice only) while still counting them as
// sky-occluding in `sky_visibility` (D-59). Changed (#954, D-197): the
// relocation takes a single-sided back face at Wicked's 0.9 of its distance,
// not the fifth its ray holds for the depth map (ddgi_ray_keep_depth), and
// scales the first turn's relocation push (`!probe.blended`) by
// `4 / max(ray_count, 16)` before settling at 0.01 a turn (G-8). Changed (#713,
// RD-2): with only four rays a
// dormant probe can leave most depth texels unobserved. Such a texel keeps
// its depth and irradiance history without advancing its estimator; a fresh
// unobserved texel starts with max-distance moments and zero irradiance.
// Wicked and RTXGI blend zero when no ray contributes, appropriate for their
// denser ray sets, but that erodes the sparse probe's visibility here.
// Added (D-59): each irradiance texel's sky visibility, the share of its
// rays that met nothing by the weights its irradiance takes, in the texel's
// alpha, normally blended at the depth maps' rate from the estimator's
// spare half. Both maps adapt to observed changes during edits (G-8). A
// probe's first blend takes its turn's share whole, and a texel no ray
// contributes to keeps what it holds, 1 on a first blend.
// Added: the scroll pass, which clears the planes
// of probes that enter a scrolled volume, as NVIDIA RTXGI's probe blending
// clears the planes its scroll offsets bring in (DDGIClearScrolledPlane;
// practice only, its code not copied): each starts again as a probe not yet
// blended, which the sample skips and the allocation starts through its
// ramp. Added: the depth blend classifies each probe, as NVIDIA RTXGI's
// probe classification does (RTXGI-DDGI
// f33e496ca31b3f0eec1c4e2cbaa8bb620e337fa6, rtxgi-sdk/shaders/ddgi/
// ProbeClassificationCS.hlsl 133-161, its first phase; practice only): a
// probe more than probeBackfaceThreshold (0.25) of whose fixed rays meet
// single-sided surfaces from behind, one inside geometry or beyond a wall,
// is inactive. Changed: RTXGI traces all 32 fixed rays every update; here a
// probe's first turn is classified from the share of its rays that met
// back faces, its second traces all 32, which classify it, and its next 7
// none, then it traces 4 each turn and is classified again from all 32
// once a cycle of 8 turns, so they cost an eighth; as RTXGI's, they are not
// blended. The share of each frame's rotated rays, blended as
// the depths are, flickered: in a room whose probes beyond the walls see a
// quarter of back faces, 66 changes of class in 200 frames among 125
// probes; and a far probe's first turn traces as few as 32 rotated rays,
// whose class it kept for its whole first cycle where now for one turn.
// Its second phase (172-214) finds whether a fixed ray met a front face
// within the probe's cell, the spacing about it along each axis
// (ddgi_in_cell); RTXGI deactivates a probe where none did. Improved: such
// a probe is dormant, not inactive: static
// receivers skip it, so a probe diagonally beyond the edge or corner of a
// room's single-sided walls, which sees few of their backs and so passes
// the first phase, lights no wall; moving receivers keep it, so a moving
// instance in open space is lit from its first frame where RTXGI's probes
// about it wait for its fixed rays to find it (a box appearing in open air
// took 7 frames); and it traces the fewest rays but for a moving instance
// near it (allocate.wgsl). Added: RTXGI's probe variability, the mean
// coefficient of variation of the active probes' irradiance texels
// (ProbeBlendingCS.hlsl 552-562, averaged as ReductionCS.hlsl averages it),
// which `settle` takes over windows of 16 turns of every active probe, as
// RTXGI's sample waits 16 frames of it, each updating every probe, before
// pausing a volume (samples/test-harness/src/graphics/DDGI_VK.cpp
// 1629-1637 and DDGI_D3D12.cpp 1239-1246): a window closes after 16 times
// the longest period among all probes, so the slowest has taken 16
// turns, where a window of 16 frames closed before the slower probes'
// bounces had settled (a closed room's wall stopped at 0.298 of a bound
// between 0.300 and 0.381), and one of 16 turns of the average probe while
// far probes were still catching up. Each frame's average is weighed by the
// share of the probes that blended. Changed:
// RTXGI's sample pauses below a threshold each scene sets (0.03 to 0.4 in
// its configurations), where the variability settles; SGL3D has no scene to
// ask, so the volume has converged once a window's mean falls by less than
// a tenth from the last's, the plateau RTXGI describes the variability
// settling to (DDGIVolume.md 774-782). In a lit room it settled at 0.03 and
// in an open one at 0.004-0.014, so no one threshold would serve.
// Changed (#957): every lane of Wicked's depth blend sums the relocation's
// push over every ray, as every lane counted the class's rays here, for
// values the first lane alone keeps; here the first lane alone sums the
// push, in ray order, and each ray that classifies the probe is counted
// once, by the lane that loads it. The irradiance blend's 28 lanes about
// its 6×6 texels load rays and copy the border but walk none, where
// Wicked's walk them all and discard the result. Changed: a probe's rays
// are read from where the list placed them (DdgiTracedProbe), where
// Wicked's are at its probe's slot of DDGI_RAYCOUNT rays. Changed: the
// depth blend's weight, a ray's cosine to the texel raised to Wicked's
// sharpness of 64, is found by six squarings where Wicked calls pow, and
// only for a ray whose cosine passes DDGI_DEPTH_COSINE, below which the
// weight is under DDGI_WEIGHT_EPSILON and Wicked's blend takes nothing from
// it: about 93% of a sphere of rays about any texel.
@group(0) @binding(0) var<uniform> volume:DdgiVolume;
@group(0) @binding(1) var<storage,read> ray_counts:array<u32>;
@group(0) @binding(2) var ray_results:texture_2d<u32>;
@group(0) @binding(3) var<storage,read_write> variance:array<u32>;
@group(0) @binding(4) var<storage,read_write> depth_history:array<u32>;
@group(0) @binding(5) var<storage,read_write> probe_states:array<vec4<u32>>;
@group(0) @binding(6) var probes_out:texture_storage_2d<rgba16float,write>;
@group(0) @binding(7) var<storage,read> traced_probes:array<DdgiTracedProbe>;
@group(0) @binding(8) var<storage,read_write> convergence:DdgiConvergence;
// The allocation's buffer, its words as they stand after the allocation:
// the probes that trace (DDGI_ALLOCATION_TRACED).
@group(0) @binding(9) var<storage,read> ray_allocation:array<u32>;
// Per-probe maximum binary16-quantized inconsistency across the 36 irradiance
// texels, stored as bitcast<u32>(max_inconsistency) so `rank` reads 1 word
// per probe instead of 36 strided variance words.
@group(0) @binding(10) var<storage,read_write> probe_inconsistency:array<u32>;
// Fixed-point units of variability in the sums, and the most a texel adds,
// which keeps the sum of a lattice's worth within a word.
const DDGI_VARIABILITY_UNIT:f32=1024.;
const DDGI_MOST_VARIABILITY:f32=4.;
var<workgroup> probe_variability:atomic<u32>;
var<workgroup> probe_max_inconsistency:atomic<u32>;
// The probes that trace this frame.
fn ddgi_traced()->u32 {
 return ray_allocation[DDGI_ALLOCATION_TRACED];
}
// The probe a workgroup of the blends' dispatch over the probes that trace
// blends, or none past them (probe volume.probe_count).
fn traced_probe(group:vec3<u32>)->DdgiTracedProbe {
 let slot=ddgi_group_probe(group);
 if slot>=ddgi_traced() {
  return DdgiTracedProbe(volume.probe_count,0u);
 }
 return traced_probes[slot];
}
// A 6×6 interior needs 4×6 edge copies and four corner copies (AR-12).
const DDGI_COLOR_BORDER_COPIES:u32=28u;
const DDGI_COLOR_BORDER_OFFSETS=array<vec4<u32>,DDGI_COLOR_BORDER_COPIES>(
 vec4(6u,1u,1u,0u),
 vec4(5u,1u,2u,0u),
 vec4(4u,1u,3u,0u),
 vec4(3u,1u,4u,0u),
 vec4(2u,1u,5u,0u),
 vec4(1u,1u,6u,0u),
 vec4(6u,6u,1u,7u),
 vec4(5u,6u,2u,7u),
 vec4(4u,6u,3u,7u),
 vec4(3u,6u,4u,7u),
 vec4(2u,6u,5u,7u),
 vec4(1u,6u,6u,7u),
 vec4(1u,1u,0u,6u),
 vec4(1u,2u,0u,5u),
 vec4(1u,3u,0u,4u),
 vec4(1u,4u,0u,3u),
 vec4(1u,5u,0u,2u),
 vec4(1u,6u,0u,1u),
 vec4(6u,1u,7u,6u),
 vec4(6u,2u,7u,5u),
 vec4(6u,3u,7u,4u),
 vec4(6u,4u,7u,3u),
 vec4(6u,5u,7u,2u),
 vec4(6u,6u,7u,1u),
 vec4(1u,1u,7u,7u),
 vec4(6u,1u,0u,7u),
 vec4(1u,6u,7u,0u),
 vec4(6u,6u,0u,0u),
);
// A 16×16 interior needs 4×16 edge copies and four corner copies (AR-12).
const DDGI_DEPTH_BORDER_COPIES:u32=68u;
const DDGI_DEPTH_BORDER_OFFSETS=array<vec4<u32>,DDGI_DEPTH_BORDER_COPIES>(
 vec4(16u,1u,1u,0u),
 vec4(15u,1u,2u,0u),
 vec4(14u,1u,3u,0u),
 vec4(13u,1u,4u,0u),
 vec4(12u,1u,5u,0u),
 vec4(11u,1u,6u,0u),
 vec4(10u,1u,7u,0u),
 vec4(9u,1u,8u,0u),
 vec4(8u,1u,9u,0u),
 vec4(7u,1u,10u,0u),
 vec4(6u,1u,11u,0u),
 vec4(5u,1u,12u,0u),
 vec4(4u,1u,13u,0u),
 vec4(3u,1u,14u,0u),
 vec4(2u,1u,15u,0u),
 vec4(1u,1u,16u,0u),
 vec4(16u,16u,1u,17u),
 vec4(15u,16u,2u,17u),
 vec4(14u,16u,3u,17u),
 vec4(13u,16u,4u,17u),
 vec4(12u,16u,5u,17u),
 vec4(11u,16u,6u,17u),
 vec4(10u,16u,7u,17u),
 vec4(9u,16u,8u,17u),
 vec4(8u,16u,9u,17u),
 vec4(7u,16u,10u,17u),
 vec4(6u,16u,11u,17u),
 vec4(5u,16u,12u,17u),
 vec4(4u,16u,13u,17u),
 vec4(3u,16u,14u,17u),
 vec4(2u,16u,15u,17u),
 vec4(1u,16u,16u,17u),
 vec4(1u,16u,0u,1u),
 vec4(1u,15u,0u,2u),
 vec4(1u,14u,0u,3u),
 vec4(1u,13u,0u,4u),
 vec4(1u,12u,0u,5u),
 vec4(1u,11u,0u,6u),
 vec4(1u,10u,0u,7u),
 vec4(1u,9u,0u,8u),
 vec4(1u,8u,0u,9u),
 vec4(1u,7u,0u,10u),
 vec4(1u,6u,0u,11u),
 vec4(1u,5u,0u,12u),
 vec4(1u,4u,0u,13u),
 vec4(1u,3u,0u,14u),
 vec4(1u,2u,0u,15u),
 vec4(1u,1u,0u,16u),
 vec4(16u,16u,17u,1u),
 vec4(16u,15u,17u,2u),
 vec4(16u,14u,17u,3u),
 vec4(16u,13u,17u,4u),
 vec4(16u,12u,17u,5u),
 vec4(16u,11u,17u,6u),
 vec4(16u,10u,17u,7u),
 vec4(16u,9u,17u,8u),
 vec4(16u,8u,17u,9u),
 vec4(16u,7u,17u,10u),
 vec4(16u,6u,17u,11u),
 vec4(16u,5u,17u,12u),
 vec4(16u,4u,17u,13u),
 vec4(16u,3u,17u,14u),
 vec4(16u,2u,17u,15u),
 vec4(16u,1u,17u,16u),
 vec4(16u,16u,0u,0u),
 vec4(1u,16u,17u,0u),
 vec4(16u,1u,0u,17u),
 vec4(1u,1u,17u,17u),
);
// Ray `ray` of a probe whose rays start at `first` in the ray results.
fn ddgi_load_ray(first:u32,ray:u32)->DdgiRay {
 return ddgi_unpack_ray(textureLoad(ray_results,ddgi_ray_texel(first+ray),0));
}
fn ddgi_load_variance(index:u32)->DdgiVariance {
 let at=index*DDGI_VARIANCE_WORDS;
 return ddgi_unpack_variance(array<u32,8>(variance[at],variance[at+1u],variance[at+2u],variance[at+3u],variance[at+4u],variance[at+5u],variance[at+6u],variance[at+7u]));
}
fn ddgi_store_variance(index:u32,data:DdgiVariance)->f32 {
 let at=index*DDGI_VARIANCE_WORDS;
 let words=ddgi_pack_variance(data);
 for (var word=0u;word<DDGI_VARIANCE_WORDS;word++) {
  variance[at+word]=words[word];
 }
 return unpack2x16float(words[5]).x;
}
const IRRADIANCE_THREADS:u32=8u;
const IRRADIANCE_CACHE:u32=IRRADIANCE_THREADS*IRRADIANCE_THREADS;
// Seed sky and depth with the mean of the first cycle. Starting the
// slow blend at turn two lets one grazing miss dominate for seconds.
fn ddgi_visibility_gain(probe:DdgiProbe)->f32 {
 return select(DDGI_DEPTH_BLEND,1./f32(probe.cursor+1u),probe.cursor<DDGI_VISIBILITY_WARMUP);
}
var<workgroup> irradiance_ray_count:u32;
var<workgroup> irradiance_cache:array<DdgiRay,IRRADIANCE_CACHE>;
// Each texel's mean irradiance in rgb and its sky visibility in a.
var<workgroup> shared_texels:array<vec4<f32>,IRRADIANCE_CACHE>;
@compute @workgroup_size(IRRADIANCE_THREADS,IRRADIANCE_THREADS)
fn update_irradiance(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) thread:vec3<u32>,@builtin(local_invocation_index) group_index:u32) {
 let traced=traced_probe(group);
 let probe_index=traced.probe;
 if probe_index>=volume.probe_count {
  return;
 }
 if group_index==0u {
  irradiance_ray_count=min(ray_counts[probe_index],min(volume.max_rays,DDGI_MOST_RAYS));
  atomicStore(&probe_variability,0u);
  atomicStore(&probe_max_inconsistency,0u);
 }
 let ray_count=workgroupUniformLoad(&irradiance_ray_count);
 if ray_count==0u {
  return;
 }
 let probe_coord=ddgi_probe_coord(probe_index,volume.probes);
 let probe=ddgi_unpack_probe(probe_states[probe_index]);
 let had_light=probe.confirmed>0u;
 let warm=select(DDGI_DEPTH_BLEND,ddgi_visibility_gain(probe),ray_count>=DDGI_FIXED_RAYS);
 // The 6×6 lanes that blend a texel; the 28 about them load rays into the
 // cache and copy the border, but walk none.
 let interior=all(thread.xy<vec2(DDGI_COLOR_RESOLUTION));
 let texel_direction=ddgi_decode_oct(((vec2<f32>(thread.xy)+.5)/f32(DDGI_COLOR_RESOLUTION))*2.-1.);
 var result=vec3(0.);
 let sphere_count=ray_count-ddgi_area_count(ray_count,volume.emitter_info.x);
 var panel_hits=vec3(0.);
 var emitter_light=vec3(0.);
 var emitter_second=vec3(0.);
 var irradiance_weight=0.;
 var total_weight=0.;
 // The weight of the rays that met nothing.
 var sky_weight=0.;
 var sky_weight_sq=0.;
 var weighted_sum=vec3(0.);
 var contributors=0.;
 var second=vec3(0.);
 var squared_weight=0.;
 let confidence=select(0.,saturate(f32(ray_count)/f32(DDGI_FIXED_RAYS)),ddgi_edit_frames(probe)!=0u);
 var remaining_rays=ray_count;
 var offset=0u;
 while remaining_rays>0u {
  let num_rays=min(IRRADIANCE_CACHE,remaining_rays);
  if group_index<num_rays {
   irradiance_cache[group_index]=ddgi_load_ray(traced.first,group_index+offset);
  }
  workgroupBarrier();
  // Every lane reaches both barriers; only the interior's walk the cache.
  if interior {
   for (var r=0u;r<num_rays;r++) {
    let ray=irradiance_cache[r];
    let weight=saturate(dot(texel_direction,ray.direction));
    if offset+r>=sphere_count {
     let contribution=weight*ray.radiance;
     emitter_light+=contribution;
     emitter_second+=contribution*contribution;
    } else if weight>DDGI_WEIGHT_EPSILON {
     if ray.kind<=0. {
      let weighted=ray.radiance*weight;
      result+=weighted;
      if ray.kind<0. { panel_hits+=weighted; }
      weighted_sum+=weight*weighted;
      second+=weighted*weighted;
      contributors+=1.;
      squared_weight+=weight*weight;
      irradiance_weight+=weight;
     }
     total_weight+=weight;
     sky_weight_sq+=weight*weight;
     sky_weight+=select(weight,0.,ddgi_ray_hit(ray));
    }
   }
  }
  workgroupBarrier();
  remaining_rays-=num_rays;
  offset+=num_rays;
 }
 if irradiance_weight>DDGI_WEIGHT_EPSILON {
  result/=irradiance_weight;
 }
 if interior {
  let index=probe_index*DDGI_COLOR_RESOLUTION*DDGI_COLOR_RESOLUTION+thread.x+thread.y*DDGI_COLOR_RESOLUTION;
  var data=ddgi_load_variance(index);
  // G-5. A full estimate at the new pose supersedes the private seed,
  // even in texels with no facing rays at the new location.
  if !probe.blended || (!had_light && sphere_count>=DDGI_FIXED_RAYS) {
   data=DdgiVariance(vec3(0.),vec3(0.),0.,vec3(0.),1.,1.,0.,false);
  }
  var previous_mean=data.mean;
  if total_weight>DDGI_WEIGHT_EPSILON {
   let sky=sky_weight/max(total_weight,DDGI_WEIGHT_EPSILON);
   // Only an edited blocker large enough to change this probe's
   // visible sky opens the short response window. Give a sparse
   // observation four samples of prior weight. A partial opening
   // converges at the same rate as a whole one.
   let n=total_weight*total_weight/max(sky_weight_sq,DDGI_WEIGHT_EPSILON);
   let observed=select(0.,min(.5,n/(n+4.)),probe.sky_turns!=0u);
   let local=select(0.,confidence*abs(sky-data.sky_visibility),ddgi_geometry_edited(probe));
   let gain=max(warm,max(observed,local));
   data.sky_visibility=select(sky,mix(data.sky_visibility,sky,gain),had_light);
  }
  let area=f32(ray_count-sphere_count);
  // A directed sample cannot stand in for an unobserved hemisphere.
  // Commit both parts of the estimate together, or retain the last one.
  if irradiance_weight>DDGI_WEIGHT_EPSILON {
   var noise=ddgi_mean_variance(result,weighted_sum,second,irradiance_weight,squared_weight,contributors);
   // Both estimators must use the same solid angle. Do not extend
   // selected panel hits into the unobserved back-facing hemisphere.
   if area>0. {
    result=max(vec3(0.),result+panel_hits*(1./total_weight-1./irradiance_weight));
    let panel=emitter_light/area;
    noise+=max(vec3(0.),emitter_second/area-panel*panel)/(area-1.);
    result+=panel;
   }
   let seed=!had_light || data.observations<=0.;
   let effective=max(1.,irradiance_weight*irradiance_weight/max(squared_weight,DDGI_WEIGHT_EPSILON*DDGI_WEIGHT_EPSILON));
   multiscale_mean_estimator(result,noise,&data,confidence,effective,seed);
   if seed {
    previous_mean=data.mean;
   }
  }
  let packed_inconsistency=ddgi_store_variance(index,data);
  atomicMax(&probe_max_inconsistency,bitcast<u32>(max(packed_inconsistency,0.)));
  // RTXGI's coefficient of variation of the texel (ProbeBlendingCS.hlsl
  // 552-562): the sample's spread about the means before and after it, over
  // the mean.
  let spread=dot(ddgi_luminance_weights(),(result-previous_mean)*(result-data.mean));
  let luminance=dot(ddgi_luminance_weights(),data.mean);
  var variation=0.;
  if irradiance_weight>DDGI_WEIGHT_EPSILON && luminance>1./1024. {
   variation=sqrt(max(spread,0.))/luminance;
  }
  atomicAdd(&probe_variability,u32(min(variation,DDGI_MOST_VARIABILITY)*DDGI_VARIABILITY_UNIT));
  shared_texels[(1u+thread.x)+(1u+thread.y)*DDGI_COLOR_TEXELS]=vec4(data.mean,data.sky_visibility);
 }
 workgroupBarrier();
 // Copy the colour borders.
 for (var index=group_index;index<DDGI_COLOR_BORDER_COPIES;index+=IRRADIANCE_CACHE) {
  let border=DDGI_COLOR_BORDER_OFFSETS[index];
  shared_texels[border.z+border.w*DDGI_COLOR_TEXELS]=shared_texels[border.x+border.y*DDGI_COLOR_TEXELS];
 }
 workgroupBarrier();
 let tile=ddgi_probe_color_pixel(probe_coord,volume.probes)-vec2(1u);
 textureStore(probes_out,tile+thread.xy,shared_texels[group_index]);
 // An active probe's mean over its texels joins the volume's.
 if group_index==0u {
  probe_inconsistency[probe_index]=atomicLoad(&probe_max_inconsistency);
  if ddgi_probe_active(probe) && probe.surfaced {
   atomicAdd(&convergence.variability,atomicLoad(&probe_variability)/(DDGI_COLOR_RESOLUTION*DDGI_COLOR_RESOLUTION));
   atomicAdd(&convergence.probes,1u);
  }
 }
}
// Averages the frame's variability over the active probes that blended,
// none counting as none, and finds whether the volume has converged: once
// a window's mean falls by less than DDGI_CONVERGENCE_FALL from the last's,
// until what the probes' light follows changes. A window holds
// DDGI_CONVERGENCE_WINDOW turns of the probe whose period, the
// stride included, is longest (`rank` and `threshold`).
@compute @workgroup_size(1)
fn settle() {
 // A distant edit can change an indirect path. Reopen a paused
 // window, but do not continually reset a running one.
 if volume.changed==1u || (volume.changed==2u && convergence.converged!=0u) {
  convergence.window_sum=0.;
  convergence.window_updates=0.;
  convergence.window_turns=0.;
  convergence.previous=-1.;
  convergence.converged=0u;
 }
 // A distant edit can raise variability. Never compare that rise to
 // the old quiet window and mistake the transition for convergence.
 if volume.changed==2u {
  convergence.previous=-1.;
 }
 let longest=atomicLoad(&convergence.longest);
 if longest==0u {
  return;
 }
 let traced=ddgi_traced();
 let probes=atomicLoad(&convergence.probes);
 var average=0.;
 if probes>0u {
  average=f32(atomicLoad(&convergence.variability))/(f32(probes)*DDGI_VARIABILITY_UNIT);
 }
 if traced>0u {
  convergence.average=average;
 }
 let share=f32(traced)/f32(max(volume.probe_count,1u));
 convergence.window_sum+=average*share;
 convergence.window_updates+=share;
 convergence.window_turns+=1./f32(longest);
 // Even on the final frame of an existing window, a distant edit must
 // leave time for every scheduled probe to revisit its paths.
 if volume.changed==2u {
  convergence.window_turns=min(convergence.window_turns,DDGI_CONVERGENCE_WINDOW-1.);
 }
 if convergence.window_turns>=DDGI_CONVERGENCE_WINDOW && convergence.window_updates>0. {
  let mean=convergence.window_sum/convergence.window_updates;
  let previous=convergence.previous;
  convergence.converged=select(0u,1u,previous>=0. && mean>=previous*(1.-DDGI_CONVERGENCE_FALL));
  convergence.previous=mean;
  convergence.window_sum=0.;
  convergence.window_updates=0.;
  convergence.window_turns=0.;
 }
}
// Whether `ray` met a front face within its probe's cell, the spacing
// about it along each axis: RTXGI's second phase.
fn ddgi_in_cell(ray:DdgiRay)->bool {
 let reach_axes=volume.spacing/max(abs(ray.direction),vec3(.000001));
 let reach=min(reach_axes.x,min(reach_axes.y,reach_axes.z));
 return ray.kind<=0. && ddgi_ray_hit(ray) && ray.depth<=reach;
}
// The cosine at or below which a ray's depth weight, the cosine to the 64th
// power, is under DDGI_WEIGHT_EPSILON: 1e-4^(1/64) is 0.86596, and 0.865^64
// is 9.3e-5.
const DDGI_DEPTH_COSINE:f32=.865;
// A ray's weight in a depth texel at cosine `cosine` to it: Wicked's
// pow(saturate(cosine), 64), by six squarings, 0 at or below
// DDGI_DEPTH_COSINE.
fn ddgi_depth_weight(cosine:f32)->f32 {
 if cosine<=DDGI_DEPTH_COSINE {
  return 0.;
 }
 var weight=cosine*cosine;
 weight*=weight;
 weight*=weight;
 weight*=weight;
 weight*=weight;
 weight*=weight;
 return weight;
}
const DEPTH_THREADS:u32=16u;
const DEPTH_CACHE:u32=DEPTH_THREADS*DEPTH_THREADS;
var<workgroup> depth_ray_count:u32;
var<workgroup> depth_cache:array<vec4<f32>,DEPTH_CACHE>;
var<workgroup> relocation_push:array<f32,DEPTH_CACHE>;
var<workgroup> shared_depths:array<vec2<f32>,DEPTH_CACHE>;
// The rays that classify the probe this turn, which met single-sided
// surfaces from behind and front faces within its cell: on its first turn
// the rays it blends, after that its fixed rays (ddgi_turn_fixed_rays).
// Each is counted once, by the lane that loads it: the blend's DEPTH_CACHE
// lanes load the rays it blends (up to DDGI_MOST_RAYS) and every fixed ray
// (DDGI_FIXED_RAYS) in chunks of one ray a lane.
var<workgroup> class_backfaces:atomic<u32>;
var<workgroup> class_nearby:atomic<u32>;
fn ddgi_count_class(ray:DdgiRay) {
 if ray.kind>0. {
  atomicAdd(&class_backfaces,1u);
 }
 if ddgi_in_cell(ray) {
  atomicAdd(&class_nearby,1u);
 }
}
@compute @workgroup_size(DEPTH_THREADS,DEPTH_THREADS)
fn update_depth(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_id) thread:vec3<u32>,@builtin(local_invocation_index) group_index:u32) {
 let traced=traced_probe(group);
 let probe_index=traced.probe;
 if probe_index>=volume.probe_count {
  return;
 }
 if group_index==0u {
  depth_ray_count=min(ray_counts[probe_index],min(volume.max_rays,DDGI_MOST_RAYS));
  atomicStore(&class_backfaces,0u);
  atomicStore(&class_nearby,0u);
 }
 let ray_count=workgroupUniformLoad(&depth_ray_count);
 if ray_count==0u {
  return;
 }
 let probe_coord=ddgi_probe_coord(probe_index,volume.probes);
 let probe=ddgi_unpack_probe(probe_states[probe_index]);
 let had_light=probe.confirmed>0u;
 let warm=select(DDGI_DEPTH_BLEND,ddgi_visibility_gain(probe),ray_count>=DDGI_FIXED_RAYS);
 let max_distance=volume.max_distance;
 let probe_limit=volume.spacing*.5;
 var probe_offset_new=vec3(0.);
 let probe_offset_distance=max_distance*DDGI_KEEP_DISTANCE;
 let texel_direction=ddgi_decode_oct(((vec2<f32>(thread.xy)+.5)/f32(DDGI_DEPTH_RESOLUTION))*2.-1.);
 let depth_unit=ddgi_depth_unit(volume.spacing);
 var result=vec2(0.);
 var total_weight=0.;
 // Directed emitter samples have no part in geometry or classification.
 let sphere_count=ray_count-ddgi_area_count(ray_count,volume.emitter_info.x);
 var remaining_rays=sphere_count;
 var offset=0u;
 while remaining_rays>0u {
  let num_rays=min(DEPTH_CACHE,remaining_rays);
  if group_index<num_rays {
   let ray=ddgi_load_ray(traced.first,group_index+offset);
   var depth=max_distance;
   var push=0.;
   if ddgi_ray_hit(ray) {
    depth=clamp(ray.depth-.01,0.,max_distance);
    let keep_depth=max(ddgi_ray_keep_depth(ray)-.01,0.);
    push=max(probe_offset_distance-keep_depth,0.);
   }
   depth_cache[group_index]=vec4(ray.direction,depth/depth_unit);
   relocation_push[group_index]=push;
   if !probe.blended {
    ddgi_count_class(ray);
   }
  }
  workgroupBarrier();
  if group_index==0u {
   for (var index=0u;index<num_rays;index++) {
    probe_offset_new-=depth_cache[index].xyz*relocation_push[index];
   }
  }
  for (var index=0u;index<num_rays;index++) {
   let ray=depth_cache[index];
   let weight=ddgi_depth_weight(dot(texel_direction,ray.xyz));
   if weight>DDGI_WEIGHT_EPSILON {
    let moment=ray.w;
    result+=vec2(moment,moment*moment)*weight;
    total_weight+=weight;
   }
  }
  workgroupBarrier();
  remaining_rays-=num_rays;
  offset+=num_rays;
 }
 if total_weight>DDGI_WEIGHT_EPSILON {
  result/=total_weight;
 }
 let history=probe_index*DDGI_DEPTH_RESOLUTION*DDGI_DEPTH_RESOLUTION+thread.x+thread.y*DDGI_DEPTH_RESOLUTION;
 if total_weight>DDGI_WEIGHT_EPSILON {
  if had_light {
   let previous=unpack2x16float(depth_history[history]);
   let shift=abs(previous.x-result.x)*depth_unit/max_distance;
   let gain=select(warm,max(warm,saturate(shift)),ddgi_geometry_edited(probe));
   result=mix(previous,result,gain);
  }
 } else if probe.blended && (had_light || sphere_count<DDGI_FIXED_RAYS) {
  result=unpack2x16float(depth_history[history]);
 } else {
  let moment=max_distance/depth_unit;
  result=vec2(moment,moment*moment);
 }
 depth_history[history]=pack2x16float(result);
 shared_depths[group_index]=result;
 let pixel_topleft=ddgi_probe_depth_pixel(probe_coord,volume.probes);
 textureStore(probes_out,pixel_topleft+thread.xy,vec4(result,0.,1.));
 // The fixed rays the probe traced this turn, after the rays it blends.
 let fixed_rays=ddgi_turn_fixed_rays(probe);
 if group_index<fixed_rays {
  ddgi_count_class(ddgi_load_ray(traced.first,ray_count+group_index));
 }
 workgroupBarrier();
 // Copy the depth borders.
 let copy_coord=pixel_topleft-vec2(1u);
 for (var index=group_index;index<DDGI_DEPTH_BORDER_COPIES;index+=DEPTH_CACHE) {
  let border=DDGI_DEPTH_BORDER_OFFSETS[index];
  let source=(border.x-1u)+(border.y-1u)*DDGI_DEPTH_RESOLUTION;
  textureStore(probes_out,copy_coord+border.zw,vec4(shared_depths[source],0.,1.));
 }
 if group_index==0u {
  var probe_offset:vec3<f32>;
  if !probe.blended {
   probe_offset=probe_offset_new*(4./f32(max(sphere_count,16u)));
  } else {
   probe_offset=mix(probe.offset*probe_limit,probe_offset_new,.01);
  }
  probe_offset=clamp(probe_offset,-probe_limit,probe_limit)/probe_limit;
  var blended=probe;
  blended.offset=probe_offset;
  // Its class: on its first turn from the share of its rays that met back
  // faces, then from its fixed rays' share over each cycle of
  // DDGI_FIXED_CYCLE turns it traces, as RTXGI classifies from its fixed
  // rays: its second turn traced all of them, a whole cycle, its next
  // DDGI_FIXED_CYCLE - 1 none, and each turn since the next
  // DDGI_FIXED_RAYS_PER_FRAME, after the rays it blends
  // (ddgi_turn_fixed_rays).
  let backfaces=atomicLoad(&class_backfaces);
  let nearby=atomicLoad(&class_nearby);
  blended.fixed_rest=max(probe.fixed_rest,1u)-1u;
  if probe.blended {
   if fixed_rays==DDGI_FIXED_RAYS {
    blended.fixed_frames=0u;
    blended.fixed_backfaces=0u;
    blended.fixed_nearby=0u;
   }
   blended.fixed_backfaces+=backfaces;
   blended.fixed_nearby+=nearby;
  } else {
   blended=ddgi_fresh_probe();
   blended.offset=probe_offset;
   blended.backfaces=f32(backfaces)/f32(sphere_count);
   blended.surfaced=nearby>0u;
   blended.fixed_rest=DDGI_FIXED_CYCLE;
  }
  blended.blended=true;
  blended.buckets=ddgi_advance_buckets(probe.buckets,ray_count,volume.emitter_info.x);
  blended.fixed_frames+=fixed_rays/DDGI_FIXED_RAYS_PER_FRAME;
  if blended.fixed_frames>=DDGI_FIXED_CYCLE {
   blended.backfaces=f32(blended.fixed_backfaces)/f32(DDGI_FIXED_RAYS);
   blended.surfaced=blended.fixed_nearby>0u;
   blended.fixed_backfaces=0u;
   blended.fixed_nearby=0u;
   blended.fixed_frames=0u;
  }
  // Only confirmed observations can age visibility history. A full
  // sphere grant after relocation or a wake starts both counters afresh.
  // Keep established dormant probes warm for moving receivers.
  let eligible=ddgi_probe_active(blended);
  let full=sphere_count>=DDGI_FIXED_RAYS;
  let fresh=volume.frame==0u || any(vec3<u32>(abs(volume.scrolled))>=volume.probes);
  let together=fresh && ddgi_traced()==volume.probe_count;
  // With no backfaces or relocation, the sampled pose is already valid.
  // Start at partial readiness instead of sweeping a black ring over
  // unbacked open-air cells during staggered initialization.
  let settled_pose=backfaces==0u && all(probe_offset==vec3(0.));
  let ready=eligible && (had_light || (full && (probe.blended || together || settled_pose)));
  blended.cursor=select(0u,min(select(0u,probe.cursor,had_light)+1u,DDGI_VISIBILITY_WARMUP),ready);
  blended.confirmed=select(0u,min(probe.confirmed+1u,DDGI_CONFIRMED_TURNS),ready);
  if ready && together && !probe.blended {
   blended.confirmed=DDGI_CONFIRMED_TURNS;
  }
  // The allocation only stamps local work. Consume it on a real turn.
  blended.light_turns=max(1u,probe.light_turns)-1u;
  blended.geometry_turns=select(max(1u,probe.geometry_turns)-1u,0u,!eligible && fixed_rays==DDGI_FIXED_RAYS);
  blended.sky_turns=max(1u,probe.sky_turns)-1u;
  probe_states[probe_index]=ddgi_pack_probe(blended);
  let readiness=f32(blended.confirmed)/f32(DDGI_CONFIRMED_TURNS);
  let base=select(DDGI_READY_RANGE,DDGI_SURFACED,blended.surfaced);
  let lights=select(0.,base+DDGI_READY_RANGE*readiness,eligible);
  textureStore(probes_out,ddgi_probe_data_pixel(probe_coord,volume.probes),vec4(probe_offset,lights));
 }
}
// Whether the probe at lattice coordinate `coord` entered the volume with
// its move of `scrolled` whole spacings: on an axis it moved forward, the
// last planes, and on one it moved back, the first.
fn ddgi_entered(coord:vec3<u32>,scrolled:vec3<i32>)->bool {
 let at=vec3<i32>(coord);
 let count=vec3<i32>(volume.probes);
 return any(((scrolled>vec3(0))&(at>=count-scrolled))|((scrolled<vec3(0))&(at<-scrolled)));
}
// Clears the probes that entered with the frame's scroll: not blended, at
// rest, and so lighting nothing until they trace.
@compute @workgroup_size(64)
fn scroll(@builtin(global_invocation_id) id:vec3<u32>) {
 let probe_index=id.x;
 if probe_index>=volume.probe_count {
  return;
 }
 let stored=ddgi_probe_coord(probe_index,volume.probes);
 if !ddgi_entered(ddgi_probe_lattice(stored,volume.probes,volume.scroll),volume.scrolled) {
  return;
 }
 probe_states[probe_index]=ddgi_pack_probe(ddgi_fresh_probe());
 probe_inconsistency[probe_index]=0u;
 textureStore(probes_out,ddgi_probe_data_pixel(stored,volume.probes),vec4(0.));
}
