// The trace's workgroup totals, plus probe statistics from the same
// allocation list and packed results that the blend consumes.
@group(0) @binding(2) var<uniform> volume:DdgiVolume;
@group(0) @binding(3) var ray_list:texture_2d<u32>;
@group(0) @binding(4) var ray_results:texture_2d<u32>;
@group(0) @binding(5) var<storage,read_write> observation:DdgiObservation;
@group(0) @binding(6) var<storage,read> ray_allocation:array<u32>;
// The probes' bins of rays traced beside their fixed rays: 4, 5-8, 9-16,
// 17-32, 33-64, 65-128, 129 to one fewer than DDGI_MOST_RAYS, and
// DDGI_MOST_RAYS.
const DDGI_OBSERVED_RAY_BINS:u32=8u;
struct DdgiObservation {
 rays:atomic<u32>,
 fixed_rays:atomic<u32>,
 hits:atomic<u32>,
 probes:array<atomic<u32>,DDGI_OBSERVED_RAY_BINS>,
}
@compute @workgroup_size(DDGI_TRACE_THREADS)
fn observe(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let id=ddgi_group_probe(group)*DDGI_TRACE_THREADS+lane;
 if id>=ray_allocation[DDGI_ALLOCATION_RAYS] {
  return;
 }
 let entry=ddgi_unpack_ray_entry(textureLoad(ray_list,ddgi_ray_texel(id),0).xy);
 let ray_index=entry.ray;
 let ray_count=entry.rays;
 if ray_index>=ray_count {
  atomicAdd(&observation.fixed_rays,1u);
 } else {
  atomicAdd(&observation.rays,1u);
 }
 let result=ddgi_unpack_ray(textureLoad(ray_results,ddgi_ray_texel(id),0));
 if ddgi_ray_hit(result) {
  atomicAdd(&observation.hits,1u);
 }
 if lane==0u {
  scene_sum_costs(ddgi_group_probe(group),0u);
  scene_sum_costs(ddgi_group_probe(group),1u);
 }
 // A probe's first ray counts the probe.
 if ray_index==0u {
  let bin=select(min(firstLeadingBit(max(ray_count,4u)-1u)-1u,DDGI_OBSERVED_RAY_BINS-2u),DDGI_OBSERVED_RAY_BINS-1u,ray_count>=DDGI_MOST_RAYS);
  atomicAdd(&observation.probes[bin],1u);
 }
}
