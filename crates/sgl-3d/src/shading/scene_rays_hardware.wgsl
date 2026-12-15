// Both hardware query modules share the TLAS binding, re-trace and
// per-ray budget. Only the hybrid root continues into the portable walk.
// The query itself is the program's scene_hardware_query.
// It takes the ray from `t_min` over the kinds `mask` selects, the nearest
// hit or, with `first_hit`, the first the hardware finds, and may judge
// the candidates it meets by the shared predicate (scene_hardware_accepts)
// with the ray's `receiver`, `sides` and `open_end`, each a step of its
// `steps` (scene_hardware_step); it returns a miss, a committed hit for
// the re-trace to judge (SCENE_HARDWARE_COMMITTED), or one it already
// accepted (SCENE_HARDWARE_ACCEPTED).
// Each instance's custom index is its entry's index, and its mask selects
// mobility and purpose (`scene::rays::acceleration::instance_mask`), as Wicked
// Engine 2ff1d9e (`raytracingHF.hlsli`; `rtreflectionCS.hlsl` 74–147) and
// Bevy Solari b56fc29 (`raytracing_scene_bindings.wgsl` 96–104, 159–162)
// trace their scenes through one query and resolve a hit by instance and
// primitive.
enable wgpu_ray_query;
@group(3) @binding(16) var scene_tlas:acceleration_structure;
// The most hardware steps one ray takes (AR-12): the queries it starts,
// one for its first look and one for each re-trace past a hit the
// predicate rejects, and, under the candidate form, every candidate its
// queries examine. A ray re-traces past every rejected triangle in front
// of the one it stops at: a back face of a single-sided closed mesh the
// ray starts inside, a hidden group's
// triangle, a triangle of a material that casts no directional shadow
// (a directional light's shadow ray), its receiver's own triangle, the
// interval's open end and,
// under the baseline form, a cut-out texel of a masked deforming instance
// (masked models that do not deform are on the portable walk, with its own
// cap); a visibility ray whose first, any-hit look is rejected takes one
// more. Under the candidate form a masked mesh's triangles are candidates
// instead, one step each for every one a query crosses short of its
// nearest accepted hit. Counted on the GPU by an instrumented build of the
// baseline form (#23): every one of
// the dynamic GI example's 6.79 million probe and visibility rays took one
// query; of 6.9 million world-space reflection rays over a glossy floor
// among moving boxes the most took three, and of 6.6 million of the same
// floor's rays under WorldSpaceReflections::All, which reach static
// geometry too, the most took two; of ray-traced shadow rays, which reject
// a single-sided occluder's front face (SCENE_SIDES_SHADOW) and so take
// three queries where their any-hit look meets one, the most of 121
// million took four over a thousand props under eight shadowed lights and
// the sun, and the most of 95 million took five on the streaming
// example's walk; and among skinned characters
// each crowned with a swaying bundle of 24 masked, double-sided hair cards
// three quarters cut out, under a dynamic GI volume with world-space
// reflections, the most of 6.3 million rays took 36 in #211's run of #23's
// harness (29 of 7.8 million in #23's), each cut-out card it crossed a
// re-trace. The candidate form's, counted on Metal (#211): among the same
// hair cards the most of 6.3 million rays took 44 steps, each crossed card
// a candidate; and among 266 static hedges, each 24 crossed cards three
// quarters cut out, beside a glossy strip under world-space reflections
// that reach everything, ray-traced shadows and a dynamic GI volume, the
// most of 25.8 million nearest rays took 84 and of 39.1 million visibility
// rays 24, grazing rays along the hedges the most. The cap is three times
// that worst, about seven times the baseline's hair, for denser foliage,
// and still bounds every ray: a ray that reaches it reports a miss, or a
// visibility ray unoccluded, as the portable walk does at
// SCENE_BVH_MOST_VISITS.
const SCENE_MOST_HARDWARE_STEPS:u32=256u;
// Counts one more hardware step of a ray's `steps`, false once the ray has
// taken SCENE_MOST_HARDWARE_STEPS, after which it stays exhausted.
fn scene_hardware_step(steps:ptr<function,u32>)->bool {
 if *steps>=SCENE_MOST_HARDWARE_STEPS {
  *steps=SCENE_MOST_HARDWARE_STEPS+1u;
  return false;
 }
 *steps+=1u;
 return true;
}
fn scene_hardware_exhausted(steps:u32)->bool {
 return steps>SCENE_MOST_HARDWARE_STEPS;
}

// What a form's query reports in its hit's first word: a committed hit the
// shared predicate has yet to judge, or one the query's own predicate
// accepted (a confirmed candidate). Zero is a miss.
const SCENE_HARDWARE_COMMITTED:u32=1u;
const SCENE_HARDWARE_ACCEPTED:u32=2u;

// Compact BLAS geometries keep the mesh's primitive order. Restore the
// original mesh before confirmation, receiver exclusion and hit decoding.
fn scene_hardware_triangle(index:u32,geometry:u32,primitive:u32)->vec3<u32> {
 let table=scene_instances[scene_instance_word(index)+SCENE_INSTANCE_GEOMETRY_MAP];
 var mesh=geometry;
 if table!=0u {
  mesh=scene_source[table+geometry];
 }
 return vec3(index,mesh,primitive);
}

// Whether the shared predicate accepts a candidate or committed hit of a ray
// leaving `receiver`, accepting `sides`, over its whole interval, whose end
// `open_end` excludes. The side comes from the triangle's winding in its
// model's space, from the positions the instance shows (deformed where it
// deforms): the hardware's own front-face flag follows each backend's
// convention and is never read.
fn scene_hardware_accepts(ray:SceneRay,hit:RawSceneHit,receiver:vec2<u32>,sides:u32,open_end:bool,check_mask:bool)->bool {
 let index=hit.intersection.y;
 let mesh_id=hit.intersection.z;
 let primitive_id=hit.intersection.w;
 let mesh=scene_instance_mesh(index)+mesh_id*SCENE_MESH_WORDS;
 if !scene_accepts_triangle(index,mesh,primitive_id,receiver) {
  return false;
 }
 let candidate=SceneCandidate(index,mesh_id,primitive_id,hit.coords.x,hit.coords.yz,0.);
 return scene_accepts_hit(ray,candidate,mesh,ray.direction.w,sides,open_end,check_mask,true);
}

// The nearest hit of valid `ray` in the requested TLAS instance kinds
// (SCENE_KIND_*) that the predicate accepts, or with `any_hit` any one,
// leaving `receiver`, accepting `sides`, its interval's end excluded when
// `open_end`; a miss once `steps` is exhausted. The predicate judges each
// committed hit the query has not accepted already (a confirmed candidate,
// under the candidate form; opaque geometry yields none), and a rejected
// hit re-traces:
// the ray keeps its origin and direction and its interval starts past the
// rejected distance (scene_ray_after), so the start rises strictly
// and the ray ends once it passes the interval's end. A triangle at
// exactly a rejected one's distance is skipped, since one opaque query
// cannot list ties. A visibility ray (`any_hit`) asks for any hit first:
// an accepted one occludes whatever its order and a miss is unoccluded; a
// rejected one carries no order, so the ray then asks nearest queries from
// its interval's start, stepping past each rejected nearest hit, so that
// no nearer occluder is skipped.
fn scene_hardware_trace(ray:SceneRay,kinds:u32,any_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool,steps:ptr<function,u32>)->RawSceneHit {
 // Any bit in common admits an instance. Select only the caster pair
 // for directional rays. Mixed models still need the triangle predicate.
 let mask=select(kinds,kinds<<2u,sides==SCENE_SIDES_DIRECTIONAL_BOTH);
 var accepted=RawSceneHit(vec4(0u),vec4(0.));
 var t_min=ray.origin.w;
 var first_hit=any_hit;
 var queries=0u;
 loop {
  if t_min>ray.direction.w || !scene_hardware_step(steps) {
   break;
  }
  if ray_observation_enabled {
   queries+=1u;
  }
  let hit=scene_hardware_query(ray,t_min,mask,first_hit,receiver,sides,open_end,steps);
  if hit.intersection.x==0u {
   break;
  }
  if hit.intersection.x==SCENE_HARDWARE_ACCEPTED || scene_hardware_accepts(ray,hit,receiver,sides,open_end,SCENE_HARDWARE_COMMITTED_MASKED) {
   accepted=RawSceneHit(vec4(1u,hit.intersection.yzw),hit.coords);
   break;
  }
  if ray_observation_enabled {
   scene_ray_work.rejected_hits+=1u;
  }
  if first_hit {
   first_hit=false;
  } else {
   t_min=scene_ray_after(hit.coords.x);
  }
 }
 if ray_observation_enabled {
  scene_ray_work.hardware_queries+=queries;
  scene_ray_work.retries+=queries-1u;
  scene_ray_work.most_hardware_queries=max(scene_ray_work.most_hardware_queries,queries);
  scene_ray_work.hardware_exhausted+=u32(scene_hardware_exhausted(*steps));
 }
 return accepted;
}
