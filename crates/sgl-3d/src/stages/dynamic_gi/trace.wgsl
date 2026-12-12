// The dynamic GI stage's trace: each allocated ray from its probe through
// the scene's ray source, a hit shaded as the probe-hit receiver kind
// (surface_ray.wgsl's shade_ray_hit), a miss taking the environment and the
// hemisphere fill along the ray. Group 0 is the volume's lit group, whose
// probe texture holds every cascade as the last frame left it, group 1 the
// scene's; the stage's own, one cascade's, are at group 3.
//
// Ports Wicked Engine df44c3db4c4927492bc9c791eac715d98d7ed091,
// WickedEngine/shaders/ddgi_raytraceCS.hlsl (spherical Fibonacci directions
// 22–31 under the frame's random rotation 51–52, the trace 228–251 culling
// no side, the miss to the sky 253–279, the hit 283–326 with its depth
// pushed inwards on a back face, its light 329–490 and bounce 492–500 in
// shade_ray_hit, the store 505–511) and globals.hlsli's RNG (1131–1190), MIT
// (src/LICENSE-wicked.txt). Not taken: the direct light Wicked gathers from
// one static light at the probe itself (54–226): SGL3D's baked lights reach
// every receiver without baked lighting in the forward pass, and a light
// enters the probes through the hits it lights. Changed: the miss takes the
// diffuse environment's radiance along the ray (its yaw and intensity) and
// the hemisphere fill as the radiance whose irradiance it is; a ray that
// meets a single-sided material from behind, the inside of closed geometry
// or the outside of a shell built to be seen from within, which Wicked
// shades as a back face, brings no light and shortens its depth to a fifth,
// as Majercik et al. 2021 (section 4.1) and NVIDIA RTXGI's probe trace (ProbeTraceRGS,
// practice only) treat back-face hits: the probe takes nothing from behind
// the surface, and the receivers beyond it weigh the probe as occluded. As in
// RTXGI's ProbeBlendingCS (practice only), `update_irradiance` skips back-face
// rays in the radiance blend while still counting them as sky-occluding in
// `sky_visibility` (D-59, D-197). A primary probe ray leaving the front side
// of a single-sided surface the probe coincides with (a `t = 0` back-face tie,
// where `-0.0 >= 0.0` while front-going rays hit `+0.0`) steps to the least
// normal distance (`scene_ray_after(0.)`, 2^-126) and re-traces up to
// `DDGI_MOST_COPLANAR_SKIPS` times (AR-12, D-197), keeping front-face hits at
// `t = 0`, positive-distance backfaces (`t > 0`, genuinely behind a surface),
// and adjacent walls intact. The fifth is the depth map's alone: the relocation takes
// such a hit at Wicked's 0.9 (common.wgsl's ddgi_ray_keep_depth, #954).
// Changed: each ray's random numbers are seeded by its probe and its index
// among the probe's rays (ddgi_ray_seed), where Wicked seeds them by the
// ray's place in the frame's list (`rng.init(DTid.xx, ...)`, 4323a33 47),
// which its atomic allocation orders differently on every run, so the same
// frames lit the probes differently (D-85). Changed: a ray's result is at
// its place in the frame's list, which holds each probe's rays one after
// another (allocate.wgsl's list), where Wicked's is at its probe's slot of
// DDGI_RAYCOUNT rays.
@group(3) @binding(0) var<uniform> volume:DdgiVolume;
@group(3) @binding(1) var ray_list:texture_2d<u32>;
@group(3) @binding(2) var ray_results:texture_storage_2d<rgba32uint,write>;
// The allocation's first four words as they stand after the allocation:
// the trace's indirect groups and the rays the frame traces
// (DDGI_ALLOCATION_RAYS = 3), bound as a uniform so the trace stays within
// S3D-1's eight storage buffers.
@group(3) @binding(3) var<uniform> ray_allocation:vec4<u32>;
// A number no other ray of the frame's shares, which seeds its random
// numbers: ray `ray` of probe `probe`, each probe's `max_rays` and its
// fixed rays apart, whatever its place in the frame's list.
fn ddgi_ray_seed(probe:u32,ray:u32,max_rays:u32)->u32 {
 return probe*(max_rays+DDGI_FIXED_RAYS_PER_FRAME)+ray;
}
// Wicked's RNG: xoroshiro64*, seeded through Thomas Wang's hash.
struct DdgiRng {
 s:vec2<u32>,
}
fn ddgi_rng_rotl(x:u32,k:u32)->u32 {
 return (x<<k)|(x>>(32u-k));
}
fn ddgi_rng_next(rng:ptr<function,DdgiRng>)->u32 {
 var s=(*rng).s;
 let result=s.x*0x9e3779bbu;
 s.y^=s.x;
 s.x=ddgi_rng_rotl(s.x,26u)^s.y^(s.y<<9u);
 s.y=ddgi_rng_rotl(s.y,13u);
 (*rng).s=s;
 return result;
}
fn ddgi_rng_hash(seed_in:u32)->u32 {
 var seed=(seed_in^61u)^(seed_in>>16u);
 seed*=9u;
 seed=seed^(seed>>4u);
 seed*=0x27d4eb2du;
 seed=seed^(seed>>15u);
 return seed;
}
fn ddgi_rng_init(id:vec2<u32>,frame_index:u32)->DdgiRng {
 var rng=DdgiRng(vec2(ddgi_rng_hash((id.x<<16u)|id.y),ddgi_rng_hash(frame_index)));
 ddgi_rng_next(&rng);
 return rng;
}
fn ddgi_rng_next_float(rng:ptr<function,DdgiRng>)->f32 {
 return bitcast<f32>(0x3f800000u|(ddgi_rng_next(rng)>>9u))-1.;
}
// Ray `i` of `n` spread evenly over the sphere.
fn ddgi_spherical_fibonacci(i:f32,n:f32)->vec3<f32> {
 let golden=sqrt(5.)*.5+.5;
 let phi=6.28318530718*fract(i*(golden-1.));
 let cos_theta=1.-(2.*i+1.)*(1./n);
 let sin_theta=sqrt(clamp(1.-cos_theta*cos_theta,0.,1.));
 return vec3(cos(phi)*sin_theta,sin(phi)*sin_theta,cos_theta);
}
// The angle a probe's ray spreads by, one of `rays` over the sphere: the
// side of the solid angle each covers, 4 pi / rays, so the cone's footprint
// at a hit is that share of the sphere seen from the probe, and the hit's
// textures are read at the level of detail the probe's whole set of rays
// resolves (surface_ray.wgsl, ray_cone), as Ray Tracing Gems ch. 20's ray
// cones (Akenine-Möller et al., 2019) give a ray its spread.
const DDGI_RAY_SPHERE:f32=12.566370614359172;
fn ddgi_ray_cone_spread(rays:u32)->f32 {
 return sqrt(DDGI_RAY_SPHERE/f32(max(rays,1u)));
}
// A traced ray: the result, and with ray observation what its walks cost
// (ddgi_trace_ray).
struct DdgiTraced {
 ray:DdgiRay,
 fixed:bool,
 // The probe ray's own query, and the visibility query its hit cast.
 nearest:SceneRayWalks,
 visibility:SceneRayWalks,
}
// At most two `t = 0` coplanar single-sided backface escapes per primary probe
// ray (enough for a quad diagonal seam or two-plane room edge; AR-12, D-197).
// Any strictly positive backface distance (`t > 0`) means the probe's model-space
// origin lies strictly behind the plane (so front-going rays have `t < 0` and
// miss it) and is never skipped, preventing exterior sky leaks on unbacked shells.
const DDGI_MOST_COPLANAR_SKIPS:u32=2u;
// Ray `id` of the frame's rays, traced.
fn ddgi_trace_ray(id:u32)->DdgiTraced {
 let entry=ddgi_unpack_ray_entry(textureLoad(ray_list,ddgi_ray_texel(id),0).xy);
 let probe_index=entry.probe;
 let phase=entry.phase;
 let ray_index=entry.ray;
 let ray_count=entry.rays;
 let stored=ddgi_probe_coord(probe_index,volume.probes);
 let probe_data=textureLoad(dynamic_gi_probes,ddgi_probe_data_pixel(stored,volume.probes),volume.cascade,0);
 let lattice=ddgi_probe_lattice(stored,volume.probes,volume.scroll);
 let probe_pos=ddgi_probe_position(lattice,volume.origin,volume.spacing,probe_data.rgb);
 // Past its rays, its fixed rays, unrotated, which classify it and bring
 // no light: this turn's of its cycle, or all of them where the turn
 // traces a whole cycle's (DDGI_FIXED_CYCLE).
 let fixed=ray_index>=ray_count;
 var direction:vec3<f32>;
 if fixed {
  let first=entry.cycle>=DDGI_FIXED_CYCLE;
  let ray=select(entry.cycle*DDGI_FIXED_RAYS_PER_FRAME,0u,first)+ray_index-ray_count;
  direction=ddgi_spherical_fibonacci(f32(ray),f32(DDGI_FIXED_RAYS));
 } else {
  // Godot b13043816a, shaders/environment/sdfgi_integrate.glsl
  // 180–192 (MIT, LICENSE-godot.txt): a probe-specific orientation
  // and interleaved directions. Split each equal-area latitude band
  // into phases along the Fibonacci spiral. A single turn still spans
  // the sphere, even when the probe gets only four rays.
  // Replay light selection and shadow samples with the phase too.
  let i=f32(ray_index)+(f32(phase)+.5)/f32(DDGI_PHASES)-.5;
  let d=ddgi_spherical_fibonacci(i,f32(ray_count));
  var seed=ddgi_rng_init(vec2(probe_index,volume.cascade),0u);
  // A unit quaternion sampled uniformly on S3 gives every probe an
  // unbiased orientation, including poles and rolls about the axis.
  let u=ddgi_rng_next_float(&seed);
  let a=ddgi_rng_next_float(&seed)*6.2831853;
  let b=ddgi_rng_next_float(&seed)*6.2831853;
  let q=vec4(sqrt(1.-u)*vec2(sin(a),cos(a)),sqrt(u)*vec2(sin(b),cos(b)));
  direction=normalize(d+2.*cross(q.xyz,cross(q.xyz,d)+q.w*d));
 }
 var ray=DdgiRay(direction,-1.,vec3(0.),false);
 var nearest=scene_ray_walks;
 // One `scene_trace` call site for both the primary probe ray (including up to
 // DDGI_MOST_COPLANAR_SKIPS coplanar outgoing backface escapes) and its hit's
 // direct-light visibility ray, so the traversal and predicate are inlined
 // once (AR-12).
 var trace_ray=SceneRay(vec4(probe_pos,0.),vec4(direction,3.402823466e+38));
 var any_hit=false;
 var sides=SCENE_SIDES_BOTH;
 var primary=true;
 var skips=0u;
 var plan:ProbeHitShaded;
 for (var step=0u;step<DDGI_MOST_COPLANAR_SKIPS+2u;step++) {
  let raw=scene_trace(trace_ray,SCENE_KINDS_ALL,any_hit,vec2(0u),sides,false);
  if primary {
   nearest=scene_ray_walks;
   if raw.intersection.x==0u {
    if !fixed {
     var miss=sample_environment(direction,0.)+pbr_hemisphere_radiance(direction,frame.hemisphere_sky_color,frame.hemisphere_ground_color,frame.hemisphere_intensity);
     if (frame.flags&FRAME_IRRADIANCE_VOLUME_BASELINE)!=0u {
      let probe_field=irradiance_volume_light(probe_pos,vec3(0.),direction);
      miss=miss*mix(1.,probe_field.sky_visibility,probe_field.share)+probe_field.light*probe_field.share;
     }
     ray.radiance=miss;
    }
    break;
   }
   let hit=scene_decode_hit(raw,probe_pos,direction);
   let double_sided=(scene_material(hit.material_word).values.flags&MATERIAL_DOUBLE_SIDED)!=0u;
   if !hit.front_face && !double_sided {
    if skips<DDGI_MOST_COPLANAR_SKIPS && hit.distance<=0. {
     skips+=1u;
     trace_ray.origin.w=scene_ray_after(hit.distance);
     continue;
    }
    ray.depth=hit.distance*DDGI_BACKFACE_DEPTH;
    ray.backface=true;
    break;
   }
   ray.depth=hit.distance;
   if !hit.front_face {
    // Pushed inwards, which helps keep light inside from leaking out.
    ray.depth*=DDGI_WICKED_BACKFACE_DEPTH;
   }
   if fixed {
    break;
   }
   var rng=ddgi_rng_init(vec2(0u,ddgi_ray_seed(probe_index,ray_index,volume.max_rays)),phase);
   let random=vec3(ddgi_rng_next_float(&rng),ddgi_rng_next_float(&rng),ddgi_rng_next_float(&rng));
   plan=shade_probe_hit_plan(hit,-direction,random,ddgi_ray_cone_spread(ray_count));
   if plan.needs_ray {
    trace_ray=plan.ray;
    any_hit=true;
    sides=plan.sides;
    primary=false;
   } else {
    ray.radiance=max(vec3(0.),plan.base_color+probe_hit_light_finish(plan,true));
    break;
   }
  } else {
   ray.radiance=max(vec3(0.),plan.base_color+probe_hit_light_finish(plan,raw.intersection.x==0u));
   break;
  }
 }
 let visibility=SceneRayWalks(scene_ray_walks.queries-nearest.queries,scene_ray_walks.visits-nearest.visits,scene_ray_walks.exhausted-nearest.exhausted);
 return DdgiTraced(ray,fixed,nearest,visibility);
}
@compute @workgroup_size(DDGI_TRACE_THREADS)
fn trace(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let id=ddgi_group_probe(group)*DDGI_TRACE_THREADS+lane;
 if id>=ray_allocation[DDGI_ALLOCATION_RAYS] {
  return;
 }
 let traced=ddgi_trace_ray(id);
 textureStore(ray_results,ddgi_ray_texel(id),ddgi_pack_ray(traced.ray));
}
// A query's cost in a word of ray_costs (DDGI_COST_*).
fn ddgi_pack_ray_cost(walks:SceneRayWalks,fixed:bool,hit:bool)->u32 {
 var word=min(walks.visits,DDGI_COST_VISITS);
 word|=select(0u,DDGI_COST_QUERIED,walks.queries>0u);
 word|=select(0u,DDGI_COST_EXHAUSTED,walks.exhausted>0u);
 word|=select(0u,DDGI_COST_HIT,hit);
 word|=select(0u,DDGI_COST_FIXED,fixed);
 return word;
}
// The trace observed (feature diagnostics), its pipeline with
// ray_observation_enabled: each ray's texel of the ray list's size in
// ray_costs also takes what its walks cost (ddgi_pack_ray_cost), which
// observe.wgsl sums.
@group(2) @binding(0) var ray_costs:texture_storage_2d<rg32uint,write>;
@compute @workgroup_size(DDGI_TRACE_THREADS)
fn trace_observed(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let id=ddgi_group_probe(group)*DDGI_TRACE_THREADS+lane;
 if id>=ray_allocation[DDGI_ALLOCATION_RAYS] {
  return;
 }
 let traced=ddgi_trace_ray(id);
 textureStore(ray_results,ddgi_ray_texel(id),ddgi_pack_ray(traced.ray));
 let hit=ddgi_ray_hit(traced.ray);
 textureStore(ray_costs,ddgi_ray_texel(id),vec4(ddgi_pack_ray_cost(traced.nearest,traced.fixed,hit),ddgi_pack_ray_cost(traced.visibility,false,false),0u,0u));
}
