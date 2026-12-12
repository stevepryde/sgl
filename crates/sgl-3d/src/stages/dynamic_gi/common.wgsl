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
// halves into four words and an estimator into eight, values clamped to the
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
const DDGI_EMITTER_LIMIT:u32=32u;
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
 // Visible moving receivers. Edit regions follow these in the same buffer.
 moving_count:u32,
 // 2 to recheck distant light on ordinary turns. 1 for a change here
 // in scene content, frame lighting and environment,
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
 geometry_frames:u32,
 // For each of the frame's other cascades, whether it had settled in the
 // last frame (DdgiAllocation::settled), which copies bring here; 1 for
 // itself and where the frame has no cascade.
 settled:vec4<u32>,
 // Low words of the lattice scroll, independent of the render origin and
 // toroidal storage, and a key for the spacing (stable across layer moves).
 sampling_origin:vec4<u32>,
 edit_count:u32,
 padding_edit_count:u32,
 padding_edits:vec2<u32>,
 emitter_info:vec4<u32>,
 emitters:array<vec4<u32>,DDGI_EMITTER_LIMIT>,
}
// Leave a whole number of four-ray low-discrepancy groups on the sphere.
// At least one complete group of each kind is needed to split the batch.
const DDGI_EMITTER_BATCH:u32=4u*DDGI_RAY_BUCKET_COUNT;
fn ddgi_area_count(grant:u32,emitters:u32)->u32 {
 return select(0u,max(1u,grant/DDGI_EMITTER_BATCH)*DDGI_RAY_BUCKET_COUNT,emitters>0u && grant>=2u*DDGI_RAY_BUCKET_COUNT);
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
 // 0 moving receiver, 1 light, 2 moving blocker.
 kind:u32,
 max:vec3<f32>,
 sky_reach:f32,
}
// The most moving instances' bounds a frame takes.
const DDGI_MOST_MOVING_BOUNDS:u32=256u;
// The age for ramping depth and sky saturates independently of sampling.
const DDGI_VISIBILITY_WARMUP:u32=12u;
const DDGI_CONFIRMED_TURNS:u32=4u;
// Sphere and emitter samples advance only when traced. Whole buckets
// permit 262,144 draws per stream before wrapping, even on short turns.
const DDGI_BUCKET_PERIOD:u32=1u<<16u;
fn ddgi_advance_buckets(previous:vec2<u32>,grant:u32,emitters:u32)->vec2<u32> {
 let area=ddgi_area_count(grant,emitters);
 return (previous+vec2(grant-area,area)/DDGI_RAY_BUCKET_COUNT)&vec2(DDGI_BUCKET_PERIOD-1u);
}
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
 bucket:u32,
}
fn ddgi_pack_ray_entry(entry:DdgiRayEntry)->vec2<u32> {
 // fits() bounds probe indices below 2^24. Ray index and count each
 // fit ten bits even with fixed rays. Two spare bytes carry the bucket.
 return vec2(entry.probe|(entry.bucket<<24u),entry.ray|(entry.cycle<<10u)|(entry.rays<<14u)|((entry.bucket>>8u)<<24u));
}
fn ddgi_unpack_ray_entry(words:vec2<u32>)->DdgiRayEntry {
 return DdgiRayEntry(words.x&0xffffffu,words.y&0x3ffu,(words.y>>14u)&0x3ffu,(words.y>>10u)&0xfu,(words.x>>24u)|((words.y>>24u)<<8u));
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
 // Positive for a back face, negative for a selected emitter.
 kind:f32,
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
 return select(ray.depth,ray.depth*(DDGI_WICKED_BACKFACE_DEPTH/DDGI_BACKFACE_DEPTH),ray.kind>0.);
}
// XY, Z/depth, GR, B/kind. Convert green and red separately. On M5 Metal
// packing them together in either order can lose the high half for a
// whole group of rays on a uniform unlit surface (#1087, #1099).
fn ddgi_pack_ray(ray:DdgiRay)->vec4<u32> {
 let depth=min(ray.depth,DDGI_HALF_MAX);
 let radiance=clamp(ray.radiance,vec3(0.),vec3(DDGI_HALF_MAX));
 let gr=pack2x16float(vec2(radiance.g,0.))|(pack2x16float(vec2(radiance.r,0.))<<16u);
 return vec4(pack2x16float(ray.direction.xy),pack2x16float(vec2(ray.direction.z,depth)),gr,pack2x16float(vec2(radiance.b,ray.kind)));
}
fn ddgi_unpack_ray(data:vec4<u32>)->DdgiRay {
 let direction_depth=vec4(unpack2x16float(data.x),unpack2x16float(data.y));
 let radiance=vec4(unpack2x16float(data.z),unpack2x16float(data.w));
 return DdgiRay(direction_depth.xyz,direction_depth.w,radiance.grb,radiance.w);
}
// One irradiance texel's estimator: adapted from Wicked's DDGIVarianceData
// with an observation count in the blend reduction lane. Also holds the
// texel's sky visibility, which the estimator leaves alone: the share of the
// probe's rays about the texel's direction that met nothing, by the weights
// its irradiance takes, blended at DDGI_DEPTH_BLEND (update_irradiance).
struct DdgiVariance {
 mean:vec3<f32>,
 short_mean:vec3<f32>,
 observations:f32,
 variance:vec3<f32>,
 inconsistency:f32,
 sky_visibility:f32,
 fast_variance_scale:f32,
 dark_batch:bool,
}
// Its eight words in the stage's estimator buffer.
const DDGI_VARIANCE_WORDS:u32=8u;
fn ddgi_pack_half2(a:f32,b:f32)->u32 {
 return pack2x16float(clamp(vec2(a,b),vec2(-DDGI_HALF_MAX),vec2(DDGI_HALF_MAX)));
}
fn ddgi_pack_variance(data:DdgiVariance)->array<u32,8> {
 // A 1/256 update can be smaller than half a binary16 step for hundreds
 // of consecutive turns. Keep every bit of the accumulated estimate.
 let deviation=sqrt(data.variance);
 return array<u32,8>(
  bitcast<u32>(data.mean.r),bitcast<u32>(data.mean.g),bitcast<u32>(data.mean.b),
  ddgi_pack_half2(data.short_mean.r,data.short_mean.g),
  ddgi_pack_half2(data.short_mean.b,data.observations),
  ddgi_pack_half2(data.inconsistency,data.sky_visibility),
  ddgi_pack_half2(deviation.r,deviation.g),
  // The positive variance multiplier leaves its sign for blackout evidence.
  ddgi_pack_half2(deviation.b,select(data.fast_variance_scale,-data.fast_variance_scale,data.dark_batch)),
 );
}
fn ddgi_unpack_variance(words:array<u32,8>)->DdgiVariance {
 let mean=bitcast<vec3<f32>>(vec3(words[0],words[1],words[2]));
 let a=unpack2x16float(words[3]);
 let b=unpack2x16float(words[4]);
 let c=unpack2x16float(words[5]);
 let d=unpack2x16float(words[6]);
 let e=unpack2x16float(words[7]);
 let deviation=vec3(d,e.x);
 return DdgiVariance(mean,vec3(a,b.x),b.y,deviation*deviation,c.x,c.y,abs(e.y),e.y<0.);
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
 // A partial cycle holds at most 28 nearby rays. Its unused high three
 // bits (13..15 of word W) carry the post-classification turn count.
 confirmed:u32,
 fixed_frames:u32,
 fixed_rest:u32,
 // Visibility warmup turns, and the next sphere and emitter buckets.
 cursor:u32,
 buckets:vec2<u32>,
 // Traced turns still owed for local changes.
 light_turns:u32,
 geometry_turns:u32,
 sky_turns:u32,
}
fn ddgi_pack_probe(probe:DdgiProbe)->vec4<u32> {
 // The fixed counters roll over before storage at 8 turns and 32 rays.
 // Keep the three edit windows in spare bits of the existing 16-byte record.
 let edits=(probe.light_turns<<19u)|(probe.sky_turns<<22u)|(probe.geometry_turns<<29u);
 let counts=edits|probe.fixed_backfaces|(probe.fixed_nearby<<8u)|(probe.confirmed<<13u)|(probe.fixed_frames<<16u)|(select(0u,1u,probe.surfaced)<<24u)|(probe.fixed_rest<<25u);
 // Sphere counts are multiples of four up to 512. A nonzero
 // distance to the 1/4 threshold is at least 1/512, so ten fractional
 // bits preserve the class. The full 32-ray fixed cycle is exact.
 let age=select(0u,probe.cursor+1u,probe.blended);
 let status=(age<<16u)|(u32(round(probe.backfaces*1024.))<<20u);
 let buckets=probe.buckets.x|(probe.buckets.y<<16u);
 return vec4(ddgi_pack_half2(probe.offset.x,probe.offset.y),ddgi_pack_half2(probe.offset.z,0.)|status,buckets,counts);
}
fn ddgi_unpack_probe(words:vec4<u32>)->DdgiProbe {
 let offset=vec3(unpack2x16float(words.x),unpack2x16float(words.y).x);
 let age=(words.y>>16u)&0xfu;
 let buckets=vec2(words.z&0xffffu,words.z>>16u);
 return DdgiProbe(offset,age!=0u,f32(words.y>>20u)/1024.,((words.w>>24u)&1u)!=0u,words.w&0xffu,(words.w>>8u)&0x1fu,(words.w>>13u)&7u,(words.w>>16u)&7u,(words.w>>25u)&0xfu,max(age,1u)-1u,buckets,
  (words.w>>19u)&7u,words.w>>29u,(words.w>>22u)&3u);
}
// A probe not yet blended, at rest, as a restart or a scroll starts one.
fn ddgi_fresh_probe()->DdgiProbe {
 return DdgiProbe(vec3(0.),false,0.,false,0u,0u,0u,0u,0u,0u,vec2(0u),0u,0u,0u);
}
fn ddgi_edit_frames(probe:DdgiProbe)->u32 {
 return max(volume.edit_frames,max(probe.light_turns,probe.geometry_turns));
}
fn ddgi_geometry_edited(probe:DdgiProbe)->bool {
 return volume.geometry_frames!=0u || probe.geometry_turns!=0u;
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
 if probe.fixed_rest==DDGI_FIXED_CYCLE || (ddgi_geometry_edited(probe) && !ddgi_probe_active(probe)) {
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
// The same inconsistency scale as Wicked's allocator.
const DDGI_INCONSISTENCY_NOISE:f32=.2;
// G-6. Keep up to 256 observations at full density. A sparse grant
// contributes proportionally less weight. A gap advances nothing.
const DDGI_MAX_OBSERVATIONS:f32=256.;
// Variance of the ratio sum(wL) / sum(w). Retain the actual cosine of
// each contribution in sum(w²(L-y)²), including a bright ray at the pole
// when every other sample lies just above the horizon.
fn ddgi_mean_variance(mean:vec3<f32>,weighted:vec3<f32>,second:vec3<f32>,weight:f32,weight_sq:f32,count:f32)->vec3<f32> {
 if count<2. {
  return vec3(0.);
 }
 let residual=second+mean*(mean*weight_sq-2.*weighted);
 return max(vec3(0.),residual)*(count/((count-1.)*weight*weight));
}
// Adapt Wicked's multiscale estimator. Keep noise in units of one
// effective ray so an allocator change also changes the expected error.
fn multiscale_mean_estimator(sample:vec3<f32>,noise:vec3<f32>,data:ptr<function,DdgiVariance>,confidence:f32,count:f32,seed:bool) {
 let mean=select((*data).mean,vec3(0.),seed);
 let short_mean=select((*data).short_mean,vec3(0.),seed);
 let variance=select((*data).variance,vec3(0.),seed);
 let prior=variance/count;
 let observed_error=sqrt(dot(noise,vec3(1.)));
 // A narrow emitter may contribute only one sample. Preserve its
 // energy and use measured uncertainty to control response instead.
 let support=smoothstep(1.2,2.,length(sample)/max(observed_error,1./16777216.));
 let y=sample;
 let dark=count>=4. && length(sample)+3.*observed_error<=length(mean);
 // A maintenance turn carries less information than a full grant.
 let mass=min(1.,count/32.);
 if seed {
  *data=DdgiVariance(y,y,mass,noise*count,1.,(*data).sky_visibility,1./count,dark);
  return;
 }
 let observations=min((*data).observations+mass,DDGI_MAX_OBSERVATIONS);
 let storage_floor=max(length(mean)/1024.,1./16777216.);
 let sigma=max(sqrt(dot(prior+noise,vec3(1.))),storage_floor);
 let lag=short_mean-mean;
 let offset=y-mean;
 let delta=length(offset);
 let innovation=delta/sigma;
 let level=max(length(max(y,mean)),storage_floor);
 let fraction=smoothstep(0.,1.,delta/level);
 let change=smoothstep(2.,3.,innovation);
 let paired=length(select(vec3(0.),min(abs(lag),abs(offset)),lag*offset>vec3(0.)));
 let scale=(*data).fast_variance_scale;
 let short_sigma=max(sqrt(dot(variance,vec3(1.))*scale),storage_floor);
 let joint=smoothstep(2.,3.,paired/short_sigma);
 let onset=select(0.,support,all(mean==vec3(0.)));
 // Test a coherent rise against the history's upper confidence
 // bound. Early measurements out of a dark room have no competing
 // signal or spread, unlike noisy directions on an already lit wall.
 let reference=max(length(mean)+3.*sqrt(dot(prior,vec3(1.))),storage_floor);
 let consistent=smoothstep(0.,1.,paired/reference);
 let confirmed=confidence*max(onset,max(change*fraction,joint*consistent));
 let blackout=dark && (*data).dark_batch && any(mean!=vec3(0.));
 // A grant can shrink to a handful of rays after an edit. A pair
 // of misses under such a grant is weak evidence against a noisy
 // old signal. A full classification set can confirm the loss even
 // when neither turn is within the edit bounds.
 // For w=max(0,cos(theta)) over a uniform sphere, E[w]^2/E[w^2]
 // is (1/4)^2/(1/6) = 3/8. Compare grants in effective texel samples.
 let dense=smoothstep(.375*f32(DDGI_EMITTER_BATCH),.375*f32(DDGI_FIXED_RAYS),count);
 let coverage=max(max(confidence,dense),smoothstep(1.2,2.,length(mean)/sigma));
 // A partial loss supported only by a pair of turns carries one
 // observation per two turns. A true blackout has no residual noise.
 let loss=coverage*select(.5*fraction,1.,all(sample==vec3(0.)));
 let response=(1.-DDGI_BLEND_SPEED)*select(select(0.,confirmed,count>=2.),loss,blackout);
 let fast=max(DDGI_BLEND_SPEED,.5*confidence);
 let fast_mean=mix(short_mean,y,fast);
 // Changing the current grant cannot change how many samples contributed
 // to yesterday's fast mean. Propagate its uncertainty across turns.
 (*data).fast_variance_scale=(1.-fast)*(1.-fast)*scale+fast*fast/count;
 // A reversal is not sustained, even if a sparse earlier batch gave
 // the fast mean a strong departure.
 let persistent=select(0.,smoothstep(2.,3.,length(lag)/short_sigma),dot(lag,y-mean)>0.);
 // Keep the precision of the new history consistent with its gain.
 // A large update displaces old observations. Give the next independent
 // sample its share instead of freezing the first bright observation.
 // Cap the influence per full observation. Capping the gain alone
 // gives a sparse, isolated hit the weight of a full batch after edits.
 let initial=mix(mass*DDGI_BLEND_SPEED/(2.-DDGI_BLEND_SPEED),1.,support);
 let gain=max(min(mass/observations,initial),max(response,DDGI_BLEND_SPEED*persistent));
 let immediate=max(min(mass/observations,initial),confidence*max(onset,change*fraction));
 // Gain earned by corroboration belongs to the pooled estimate.
 // Keep the current batch's independent share, including rare hits.
 let pooled=select(max(0.,gain-immediate),0.,blackout && all(sample==vec3(0.)));
 (*data).mean=mix(mean,y,gain)+pooled*(fast_mean-y);
 (*data).short_mean=fast_mean;
 // When only one effective ray samples a hemisphere, learn from
 // Wicked's cross-residual. Otherwise estimate variance directly from
 // the current samples, excluding any real change in illumination.
 let cross_residual=(y-short_mean)*(y-fast_mean);
 let spread=select(max(noise,cross_residual),noise,count>=2.);
 (*data).variance=mix(variance,spread*count,max(DDGI_BLEND_SPEED*.5,max(response,DDGI_BLEND_SPEED*persistent)));
 // Bound retained weight by the gain actually used. A sustained trend
 // also displaces old observations, even after an edit window ends.
 (*data).observations=min(observations,1./gain);
 (*data).dark_batch=dark;
 (*data).inconsistency=saturate(mix((*data).inconsistency,max(innovation-2.,0.),.08));
}
