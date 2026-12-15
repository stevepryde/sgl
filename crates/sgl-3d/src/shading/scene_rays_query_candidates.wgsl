// The candidate query for a TLAS with masked geometry on a device
// that runs a candidate loop (`shading::scene_rays::METAL_FORM`: Metal, validated
// and measured on an Apple M5, #211). naga 30's MSL writer lowers it
// through Metal's `intersection_query` (`back/msl/ray.rs`: `reset`
// 363–368, each proceed one `next()` 386–417, a confirmation
// `commit_triangle_intersection()` 472–495, guarded by its ray-query
// initialisation tracking); its SPIR-V writer (Vulkan;
// `back/spv/ray/query.rs`, proceed 637–781, confirm 1081–1211, candidate
// and committed reads 15–500) and HLSL writer (DX12; `back/hlsl/ray.rs`,
// `Proceed` 424, `CommitNonOpaqueTriangleHit` 529, candidate reads
// 143–222) lower it too, where it is not yet the default
// (`LOWERED_FORM`). Every BLAS
// geometry is opaque but a masked mesh's, so the hardware reports each
// triangle of a masked mesh a query crosses as a candidate, and the loop
// runs the whole shared predicate on it, the cut-out test included,
// confirming an accepted one, as Wicked Engine 4323a33c confirms its
// alpha-tested candidates (`rtreflectionCS.hlsl` 82–109;
// `screenspaceshadowCS.hlsl` 232–256). Opaque geometry never yields a
// candidate: its committed hit goes to the shared predicate and the
// re-trace as the baseline's does (scene_hardware_trace), with the side
// rules, since the per-instance cull exemptions Wicked gives mirrored
// instances and double-sided materials are not available.
// The committed hit of one query of `ray` from `t_min` over kinds `mask`
// (SCENE_KIND_*, their instance masks), the nearest or, with `first_hit`,
// the first committed, each candidate on the way judged by the shared
// predicate (with `receiver`, `sides` and `open_end`) and confirmed where
// it accepts it. Each candidate is a step of `steps` (AR-12): at the cap
// the query stops by returning and the ray reports a miss, so its
// proceeds (on Metal, `next()` calls) pass the ray's remaining steps by
// one at most. A triangle reported twice is judged the same twice.
// Under the candidate form every masked mesh's BLAS geometry is non-opaque,
// so committed hits that did not come from the candidate loop are opaque and
// need no alpha-mask texel test.
const SCENE_HARDWARE_COMMITTED_MASKED:bool=false;
fn scene_hardware_query(ray:SceneRay,t_min:f32,mask:u32,first_hit:bool,receiver:vec2<u32>,sides:u32,open_end:bool,steps:ptr<function,u32>)->RawSceneHit {
 let miss=RawSceneHit(vec4(0u),vec4(0.));
 var query:ray_query;
 let flags=select(RAY_FLAG_NONE,RAY_FLAG_TERMINATE_ON_FIRST_HIT,first_hit);
 rayQueryInitialize(&query,scene_tlas,RayDesc(flags,mask,t_min,ray.direction.w,ray.origin.xyz,ray.direction.xyz));
 // The triangle (entry, mesh, primitive) last confirmed. The committed
 // hit is one the predicate accepted where it is still that triangle: an
 // opaque triangle the hardware commits after it is never a candidate. No
 // entry's index reaches 2^24, so at first it names no triangle.
 var confirmed=vec3(0xffffffffu);
 loop {
  if !rayQueryProceed(&query) {
   break;
  }
  if !scene_hardware_step(steps) {
   return miss;
  }
  let candidate=rayQueryGetCandidateIntersection(&query);
  if candidate.kind!=RAY_QUERY_INTERSECTION_TRIANGLE {
   continue;
  }
  if ray_observation_enabled {
   scene_ray_work.candidates+=1u;
  }
  let triangle=scene_hardware_triangle(candidate.instance_custom_data,candidate.geometry_index,candidate.primitive_index);
  let hit=RawSceneHit(vec4(SCENE_HARDWARE_COMMITTED,triangle),vec4(candidate.t,candidate.barycentrics,0.));
  if scene_hardware_accepts(ray,hit,receiver,sides,open_end,true) {
   rayQueryConfirmIntersection(&query);
   if ray_observation_enabled {
    scene_ray_work.confirmed+=1u;
   }
   confirmed=triangle;
  }
 }
 let committed=rayQueryGetCommittedIntersection(&query);
 if committed.kind!=RAY_QUERY_INTERSECTION_TRIANGLE {
  return miss;
 }
 let triangle=scene_hardware_triangle(committed.instance_custom_data,committed.geometry_index,committed.primitive_index);
 let judged=select(SCENE_HARDWARE_COMMITTED,SCENE_HARDWARE_ACCEPTED,all(triangle==confirmed));
 return RawSceneHit(vec4(judged,triangle),vec4(committed.t,committed.barycentrics,0.));
}
