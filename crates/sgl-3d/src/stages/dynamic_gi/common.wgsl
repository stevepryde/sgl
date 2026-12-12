// What the dynamic GI stage's passes share: one cascade of the frame's, a
// volume (stages/dynamic_gi/buffers.rs's VolumeUniform), a traced ray's
// packing and each
// irradiance texel's estimator, Wicked's MultiscaleMeanEstimator.
//
// Ports Wicked Engine df44c3db4c4927492bc9c791eac715d98d7ed091,
// WickedEngine/shaders/ShaderInterop_DDGI.h (DDGI_KEEP_DISTANCE,
// DDGI_RAY_BUCKET_COUNT, DDGIRayData and DDGIRayDataPacked,
// DDGIVarianceData and DDGIVarianceDataPacked, MultiscaleMeanEstimator
// 390–443) and wiRenderer.cpp (DDGI_BLEND_SPEED 144), MIT
// (src/LICENSE-wicked.txt). Changed: f32 in place of half, a ray packed as
// halves into four words and an estimator into six, values clamped to the
// half range they are packed into. Added: each texel's sky visibility beside
// its estimator, in the sixth word's spare half (D-59).
// How far probes keep from surfaces, in their rays' greatest distance.
const DDGI_KEEP_DISTANCE:f32=.1;
// Each frame's share in a depth map: Wicked's 0.02.
const DDGI_DEPTH_BLEND:f32=.02;
// Rays a probe traces in buckets of this many.
const DDGI_RAY_BUCKET_COUNT:u32=4u;
// Wicked's default blend speed: the estimator's short window.
const DDGI_BLEND_SPEED:f32=.1;
// A ray's weight below which a texel takes nothing from it.
const DDGI_WEIGHT_EPSILON:f32=.0001;
// Workgroups to a row of a two-dimensional dispatch over probes or rays.
const DDGI_GROUP_ROW:u32=32768u;
// The rays each workgroup of the trace traces.
const DDGI_TRACE_THREADS:u32=32u;
// Half's largest finite value: Wicked's MEDIUMP_FLT_MAX.
const DDGI_HALF_MAX:f32=65504.;
// A ray's costs in the observed trace's ray costs (feature diagnostics):
// a word for its own query and one for the visibility query its hit cast,
// each the nodes the query's walks visited, whether it was made, whether
// its walks stopped at the cap (scene_rays_portable.wgsl's
// SceneRayWalks), and for the ray's own whether it hit and whether it is a
// fixed ray. A query visits at most SCENE_BVH_MOST_VISITS, which the low
// bits hold.
const DDGI_COST_VISITS:u32=0x1ffffu;
const DDGI_COST_QUERIED:u32=0x20000u;
const DDGI_COST_EXHAUSTED:u32=0x40000u;
const DDGI_COST_HIT:u32=0x80000u;
const DDGI_COST_FIXED:u32=0x100000u;
// A perspective frustum has six bounding planes; each is tested once (AR-12).
const DDGI_FRUSTUM_PLANES:u32=6u;
// One cascade of the frame's.
struct DdgiVolume {
 origin:vec3<f32>,
 // The longest distance a ray's depth counts: Wicked's max_distance, 1.5
 // spacings along the volume's longest.
 max_distance:f32,
 spacing:vec3<f32>,
 // The most rays a probe traces this frame.
 max_rays:u32,
 probes:vec3<u32>,
 probe_count:u32,
 // The camera's frustum, each plane normalised with the inside where
 // dot(xyz, p) + w >= 0, for Wicked's tenth of the rays outside it.
 frustum:array<vec4<f32>,DDGI_FRUSTUM_PLANES>,
 eye:vec3<f32>,
 // Frames since the volume restarted, for scheduling.
 frame:u32,
 // Its own part of the most rays the frame's cascades trace, fixed rays
 // included (buffers.rs's budget_part).
 budget:u32,
 // The moving instances' bounds in moving_bounds, at most
 // DDGI_MOST_MOVING_BOUNDS.
 moving_count:u32,
 // 1 where what the probes' light follows changed since the last frame
 // that ran them: the scene's content, the frame's lights and environment,
 // the cascades' placements or the rays a probe may trace.
 changed:u32,
 // Submitted frames left in the lighting edit window (G-12).
 edit_frames:u32,
 // Where the probes are stored (ddgi_probe_stored).
 scroll:vec3<u32>,
 // Its place among the frame's cascades: its layer of the probe texture,
 // and its word of the frame's ledger (allocate.wgsl).
 cascade:u32,
 // The whole spacings the volume has moved since the last frame that ran
 // it, at most its probes on each axis: the planes that enter, which the
 // scroll pass clears.
 scrolled:vec3<i32>,
 // Lighting alone (0), changed geometry (1), or continuing motion (2).
 edit_kind:u32,
 // For each of the frame's other cascades, whether it had settled in the
 // last frame (DdgiAllocation::settled), which copies bring here; 1 for
 // itself and where the frame has no cascade.
 settled:vec4<u32>,
}
// Whether the volume has converged: NVIDIA RTXGI's probe variability, the
// mean coefficient of variation of the active probes' irradiance texels,
// which the blends sum and the settle pass averages over windows of updates
// of the volume.
struct DdgiConvergence {
 // The frame's sum of the active probes' mean variability, in
 // DDGI_VARIABILITY_UNITs, and how many; cleared each frame.
 variability:atomic<u32>,
 probes:atomic<u32>,
 // The longest probe period including stride, zero during ramp-up and pause.
 longest:atomic<u32>,
 // The last average, of the frames whose blends ran.
 average:f32,
 // The window's sum of averages, each weighed by the share of the volume's
 // probes that blended, and the sum of those shares.
 window_sum:f32,
 window_updates:f32,
 // The turns of the slowest probe, including time between scheduled turns.
 window_turns:f32,
 // The last whole window's mean, or -1 before one since the last change.
 previous:f32,
 // 1 once a window's mean has stopped falling, until a change.
 converged:u32,
}
// The turns of every probe a convergence window holds: RTXGI's
// sample's least frames of variability before it pauses a volume, each of
// which updates every probe (RTXGI-DDGI f33e496,
// samples/test-harness/src/graphics/DDGI_VK.cpp 1629-1637 and
// DDGI_D3D12.cpp 1239-1246). Here a probe takes a turn once in its period,
// so a window closes after this many turns of the probe whose period
// is longest.
const DDGI_CONVERGENCE_WINDOW:f32=16.;
// The fall from one window's mean variability to the next below which the
// volume has converged.
const DDGI_CONVERGENCE_FALL:f32=.1;
// A moving instance's world bounds, about which every probe traces as an
// active one.
struct DdgiBounds {
 min:vec3<f32>,
 max:vec3<f32>,
}
// The most moving instances' bounds a frame takes.
const DDGI_MOST_MOVING_BOUNDS:u32=256u;
// Interleave a sphere over twelve actual turns of each probe (#1087).
// Independent of the frame, which may skip turns or repeat just one
// phase for a distant probe. Four bits of the ray entry carry the phase.
const DDGI_PHASES:u32=12u;
// A ray of the frame's ray list: its probe, its index among the probe's
// rays (past `rays`, its fixed rays), the rays the probe traces beside its
// fixed rays, and which of its cycle's fixed rays it traces (the probe's
// turns in its cycle so far, DdgiProbe::fixed_frames), or DDGI_FIXED_CYCLE
// where the turn traces all of them.
struct DdgiRayEntry {
 probe:u32,
 ray:u32,
 rays:u32,
 cycle:u32,
 phase:u32,
}
fn ddgi_pack_ray_entry(entry:DdgiRayEntry)->vec2<u32> {
 return vec2(entry.probe,entry.ray|(entry.cycle<<12u)|(entry.rays<<16u)|(entry.phase<<28u));
}
fn ddgi_unpack_ray_entry(words:vec2<u32>)->DdgiRayEntry {
 return DdgiRayEntry(words.x,words.y&0xfffu,(words.y>>16u)&0xfffu,(words.y>>12u)&0xfu,words.y>>28u);
}
// The words of the allocation's buffer (allocate.wgsl's DdgiAllocation)
// that hold the rays the frame traces and the probes that trace them, which
// the trace, the blends and the observation read from it as it stands
// after the allocation, bound read-only beside the dispatch it drives.
const DDGI_ALLOCATION_RAYS:u32=3u;
const DDGI_ALLOCATION_TRACED:u32=7u;
// A probe that traces this frame, as the blends gather it: its stored
// index and where its rays start in the frame's ray results, which hold
// each such probe's rays, the rays it blends and then its fixed rays, one
// after another in the frame's claim order (allocate.wgsl's list).
struct DdgiTracedProbe {
 probe:u32,
 first:u32,
}
// The probe a workgroup of a two-dimensional dispatch over probes serves.
fn ddgi_group_probe(group:vec3<u32>)->u32 {
 return group.x+group.y*DDGI_GROUP_ROW;
}
struct DdgiRay {
 direction:vec3<f32>,
 // To what it hit as the depth map takes it (a back face's pushed in,
 // DDGI_BACKFACE_DEPTH), or -1 where it missed.
 depth:f32,
 radiance:vec3<f32>,
 // It met a single-sided surface from behind, as RTXGI marks a back-face
 // hit by a negative distance.
 backface:bool,
}
// Whether `ray` met a surface: at any distance from 0, which a hit nearer
// than a half float's least value (6e-8) is stored as. Every reader of a
// ray's depth takes a hit by this, so a ray is the same to the depth map,
// the sky visibility, the relocation and the probe's class. Wicked's blend
// takes a hit by `ray.depth > 0` (ddgi_updateCS.hlsl 127), which took such
// a ray for a miss in the depth map, the relocation and the class while the
// sky visibility took it for a hit.
fn ddgi_ray_hit(ray:DdgiRay)->bool {
 return ray.depth>=0.;
}
// A back-face hit's share of its distance in a ray's depth. Wicked's trace
// pushes every back face in to 0.9 (ddgi_raytraceCS.hlsl 321), which a
// double-sided material's, a surface, takes; a single-sided material's
// takes RTXGI's 0.2 (trace.wgsl), which the depth map holds so receivers
// beyond it weigh the probe as occluded.
const DDGI_WICKED_BACKFACE_DEPTH:f32=.9;
const DDGI_BACKFACE_DEPTH:f32=.2;
// The depth of what `ray` met as Wicked's relocation takes it, which keeps
// a probe DDGI_KEEP_DISTANCE from surfaces: a single-sided back face's at
// Wicked's 0.9 of its distance, restored from the depth map's fifth, as
// RTXGI's relocation restores its own (RTXGI-DDGI f33e496,
// rtxgi-sdk/shaders/ddgi/ProbeRelocationCS.hlsl 161-167; practice only).
// At the fifth, a back face pushed a probe from 0.75 spacings away, where
// Wicked's reaches 0.17 (#954).
fn ddgi_ray_keep_depth(ray:DdgiRay)->f32 {
 return select(ray.depth,ray.depth*(DDGI_WICKED_BACKFACE_DEPTH/DDGI_BACKFACE_DEPTH),ray.backface);
}
// Keep GR together in this private format. On M5 Metal we observed
// entire groups of 32 rays lose a colour channel before the blend on
// a uniform unlit surface (#1087). Exercise this layout end to end
// with unequal RGB, including the channel order on unpack.
fn ddgi_pack_ray(ray:DdgiRay)->vec4<u32> {
 let depth=min(ray.depth,DDGI_HALF_MAX);
 let radiance=clamp(ray.radiance,vec3(0.),vec3(DDGI_HALF_MAX));
 return vec4(pack2x16float(ray.direction.xy),pack2x16float(vec2(ray.direction.z,depth)),pack2x16float(radiance.gr),pack2x16float(vec2(radiance.b,select(0.,1.,ray.backface))));
}
fn ddgi_unpack_ray(data:vec4<u32>)->DdgiRay {
 let direction_depth=vec4(unpack2x16float(data.x),unpack2x16float(data.y));
 let radiance=vec4(unpack2x16float(data.z),unpack2x16float(data.w));
 return DdgiRay(direction_depth.xyz,direction_depth.w,radiance.grb,radiance.w>0.);
}
// One irradiance texel's estimator: Wicked's DDGIVarianceData, and the
// texel's sky visibility, which the estimator leaves alone: the share of the
// probe's rays about the texel's direction that met nothing, by the weights
// its irradiance takes, blended at DDGI_DEPTH_BLEND (update_irradiance).
struct DdgiVariance {
 mean:vec3<f32>,
 short_mean:vec3<f32>,
 vbbr:f32,
 variance:vec3<f32>,
 inconsistency:f32,
 sky_visibility:f32,
}
// Its six words in the stage's estimator buffer.
const DDGI_VARIANCE_WORDS:u32=6u;
fn ddgi_pack_half2(a:f32,b:f32)->u32 {
 return pack2x16float(clamp(vec2(a,b),vec2(-DDGI_HALF_MAX),vec2(DDGI_HALF_MAX)));
}
fn ddgi_pack_variance(data:DdgiVariance)->array<u32,6> {
 return array<u32,6>(
  ddgi_pack_half2(data.mean.r,data.mean.g),
  ddgi_pack_half2(data.mean.b,data.short_mean.r),
  ddgi_pack_half2(data.short_mean.g,data.short_mean.b),
  ddgi_pack_half2(data.variance.r,data.variance.g),
  ddgi_pack_half2(data.variance.b,data.vbbr),
  ddgi_pack_half2(data.inconsistency,data.sky_visibility),
 );
}
fn ddgi_unpack_variance(words:array<u32,6>)->DdgiVariance {
 let a=unpack2x16float(words[0]);
 let b=unpack2x16float(words[1]);
 let c=unpack2x16float(words[2]);
 let d=unpack2x16float(words[3]);
 let e=unpack2x16float(words[4]);
 let f=unpack2x16float(words[5]);
 return DdgiVariance(vec3(a,b.x),vec3(b.y,c),e.y,vec3(d,e.x),f.x,f.y);
}
// A probe's state in the stage's probe buffer: its relocated offset in half
// spacings, whether it has been blended since the volume restarted, the
// share of its fixed rays that met single-sided surfaces from behind over
// its last whole cycle, which classifies it, the back faces its fixed rays
// have met over the turns of the cycle it has traced so far
// (fixed_frames), and where its first cycle stands (fixed_rest,
// ddgi_turn_fixed_rays).
struct DdgiProbe {
 offset:vec3<f32>,
 blended:bool,
 backfaces:f32,
 // A front face lay within its cell (RTXGI's second phase).
 surfaced:bool,
 fixed_backfaces:u32,
 fixed_nearby:u32,
 fixed_frames:u32,
 fixed_rest:u32,
 // Number of samples so far, wrapping into [PHASES,2*PHASES) after
 // the first cycle. Stored as 1 + cursor in the blended flag's half.
 cursor:u32,
}
fn ddgi_pack_probe(probe:DdgiProbe)->vec4<u32> {
 let counts=probe.fixed_backfaces|(probe.fixed_nearby<<8u)|(probe.fixed_frames<<16u)|(select(0u,1u,probe.surfaced)<<24u)|(probe.fixed_rest<<25u);
 return vec4(ddgi_pack_half2(probe.offset.x,probe.offset.y),ddgi_pack_half2(probe.offset.z,select(0.,1.+f32(probe.cursor),probe.blended)),bitcast<u32>(probe.backfaces),counts);
}
fn ddgi_unpack_probe(words:vec4<u32>)->DdgiProbe {
 let offset=vec4(unpack2x16float(words.x),unpack2x16float(words.y));
 return DdgiProbe(offset.xyz,offset.w>0.,bitcast<f32>(words.z),((words.w>>24u)&1u)!=0u,words.w&0xffu,(words.w>>8u)&0xffu,(words.w>>16u)&0xffu,(words.w>>25u)&0xfu,u32(max(0.,offset.w-1.)));
}
// A probe not yet blended, at rest, as a restart or a scroll starts one.
fn ddgi_fresh_probe()->DdgiProbe {
 return DdgiProbe(vec3(0.),false,0.,false,0u,0u,0u,0u,0u);
}
// The fixed rays a probe traces on its turn after its others: none on its
// first, which its other rays classify; all DDGI_FIXED_RAYS on its second
// (fixed_rest at DDGI_FIXED_CYCLE), a whole cycle's, which classify it;
// none on the DDGI_FIXED_CYCLE - 1 after, whose fixed rays that turn
// traced; then the next DDGI_FIXED_RAYS_PER_FRAME of its cycle.
fn ddgi_turn_fixed_rays(probe:DdgiProbe)->u32 {
 if !probe.blended {
  return 0u;
 }
 // An occluder may just have cleared an inactive probe. Recheck it
 // in one turn, as RTXGI does, instead of publishing a classification
 // assembled from poses on either side of a moving door.
 if probe.fixed_rest==DDGI_FIXED_CYCLE || (volume.edit_kind!=0u && probe.fixed_rest==0u && !ddgi_probe_active(probe)) {
  return DDGI_FIXED_RAYS;
 }
 return select(DDGI_FIXED_RAYS_PER_FRAME,0u,probe.fixed_rest>0u);
}
// RTXGI's RTXGI_DDGI_NUM_FIXED_RAYS: the fixed directions that classify a
// probe, spread evenly over the sphere and never rotated, so a probe's class
// holds still while what it sees does. A probe traces all of them on its
// second turn, as RTXGI traces them every update, and none on its next
// DDGI_FIXED_CYCLE - 1 turns, then DDGI_FIXED_RAYS_PER_FRAME of them each
// turn, all of them over a cycle of DDGI_FIXED_CYCLE turns
// (ddgi_turn_fixed_rays).
const DDGI_FIXED_RAYS:u32=32u;
const DDGI_FIXED_CYCLE:u32=DDGI_FIXED_RAYS/DDGI_FIXED_RAYS_PER_FRAME;
// RTXGI's probeBackfaceThreshold: a probe more than this share of whose rays
// meet single-sided surfaces from behind is inside geometry or beyond a
// wall, and inactive.
const DDGI_BACKFACE_THRESHOLD:f32=.25;
// Whether a probe lights receivers: RTXGI's probe classification's first
// phase. An inactive probe weighs nothing in the sample and traces the
// fewest rays; an active one without a surface in its cell (its second
// phase) is dormant, lighting moving receivers alone.
fn ddgi_probe_active(probe:DdgiProbe)->bool {
 return probe.backfaces<=DDGI_BACKFACE_THRESHOLD;
}
fn ddgi_luminance_weights()->vec3<f32> {
 return vec3(.299,.587,.114);
}
// The inconsistency below which Wicked's estimator takes a texel's samples
// as noise, catching its mean up at its least (MultiscaleMeanEstimator's
// 0.2): below it, a probe's light is not changing (allocate.wgsl).
const DDGI_INCONSISTENCY_NOISE:f32=.2;
// Wicked's MultiscaleMeanEstimator: the texel's mean follows its samples
// `y` quickly where they are inconsistent with it and slowly where they
// agree, with fireflies suppressed.
fn multiscale_mean_estimator(y_in:vec3<f32>,data:ptr<function,DdgiVariance>,confidence:f32,contributors:f32,edit_kind:u32)->vec3<f32> {
 var y=y_in;
 var mean=(*data).mean;
 var short_mean=(*data).short_mean;
 var vbbr=(*data).vbbr;
 var variance=(*data).variance;
 var inconsistency=(*data).inconsistency;
 // Large departures after an edit lower hysteresis (RTXGI practice).
 // Measure RGB distance so a colour swap counts too. Moving geometry
 // can hold the edit window open indefinitely, even on a static wall.
 let support=saturate(contributors-1.);
 var reaction=0.;
 var signal=0.;
 if confidence>0. {
  let delta=y-mean;
  let change=length(delta)/max(max(length(y),length(mean)),1e-5);
  let broad=smoothstep(f32(DDGI_RAY_BUCKET_COUNT),f32(DDGI_FIXED_RAYS),contributors);
  let switched=smoothstep(1.-DDGI_INCONSISTENCY_NOISE,1.,change);
  // A single bright ray still contributes to the ordinary mean. Only
  // energy supported by other rays can accelerate a rise.
  let corroboration=select(1.,support,length(y)>length(mean));
  let noise_sq=max(dot(variance,vec3(1.)),1e-5);
  let agreement=dot(short_mean-mean,delta);
  if edit_kind==0u {
   // A lighting edit cannot reveal a previously hidden surface. Project
   // the short mean's shift onto this observation and measure it in
   // standard deviations of that EMA, as in the catch-up below. A real
   // blackout has no bright rays to count, so test the lost signal itself.
   let noise=sqrt(noise_sq);
   let along=agreement/max(length(delta),1e-5);
   let sigma=along*sqrt((2.-DDGI_BLEND_SPEED)/DDGI_BLEND_SPEED)/noise;
   let loss=max(0.,length(mean)-length(y));
   signal=max(broad,max(switched*smoothstep(2.,3.,loss/noise),smoothstep(2.,3.,sigma)*corroboration));
  } else {
   // A moving occluder can cover an entire emitter. For continuing
   // motion discount a single switch until the short mean follows it.
   let trend=saturate(agreement/noise_sq);
   signal=max(broad,max(switched*select(1.,.5,edit_kind==2u),trend)*corroboration);
  }
  reaction=confidence*mix(smoothstep(DDGI_INCONSISTENCY_NOISE,1.,change),smoothstep(0.,.5,change),broad);
 }
 // For a corroborated switch retain only the usual short-window
 // sample weight as history. Keep more history for a possible miss.
 let fast=mix(.75,1.-DDGI_BLEND_SPEED,support);
 let response=mix(DDGI_BLEND_SPEED*confidence,fast,reaction)*signal;
 let short_window_blend=max(DDGI_BLEND_SPEED,response);
 // Suppress fireflies.
 {
  let dev=sqrt(max(vec3(1e-5),variance));
  let high_threshold=.1+short_mean+dev*8.;
  let overflow=max(vec3(0.),y-high_threshold);
  // A single bright sample is still a possible firefly. Only remove
  // the cap as independent contributions corroborate it.
  y-=overflow*(1.-reaction*signal*support);
 }
 let delta=y-short_mean;
 short_mean=mix(short_mean,y,short_window_blend);
 let delta2=y-short_mean;
 // A longer window than short_window_blend, to avoid bias from the
 // variance getting smaller when the short-term mean does.
 let variance_blend=short_window_blend*.5;
 variance=mix(variance,delta*delta2,variance_blend);
 let dev=sqrt(max(vec3(1e-5),variance));
 let short_diff=mean-short_mean;
 let relative_diff=dot(ddgi_luminance_weights(),abs(short_diff)/max(vec3(1e-5),dev));
 inconsistency=mix(inconsistency,relative_diff,.08);
 let variance_based_blend_reduction=clamp(dot(ddgi_luminance_weights(),.5*short_mean/max(vec3(1e-5),dev)),1./32.,1.);
 var catch_up_blend=clamp(vec3(smoothstep(0.,1.,relative_diff*max(.02,inconsistency-DDGI_INCONSISTENCY_NOISE))),vec3(1./256.),vec3(1.));
 catch_up_blend*=vbbr;
 vbbr=mix(vbbr,variance_based_blend_reduction,.1);
 // G-6: as light disappears vbbr shrinks with the short mean, so even
 // a large change can stall. An EMA of weight a has variance a/(2-a)
 // times the sample variance. Use AO-11's two-to-three sigma transition
 // to catch up to the filtered signal, never a single raw ray.
 let filtered=mix(mean,y,max(saturate(catch_up_blend),vec3(response)));
 let departure=saturate(relative_diff*sqrt((2.-short_window_blend)/short_window_blend)-2.);
 let lagging=(filtered-short_mean)*short_diff>vec3(0.);
 mean=select(filtered,mix(filtered,short_mean,departure),lagging);
 (*data).mean=mean;
 (*data).short_mean=short_mean;
 (*data).vbbr=vbbr;
 (*data).variance=variance;
 (*data).inconsistency=inconsistency;
 return y;
}
