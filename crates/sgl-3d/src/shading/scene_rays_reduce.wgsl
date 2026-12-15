// One lane per workgroup of the original dispatch. Low-word atomic
// addition returns the previous value, so exactly one lane carries on wrap.
struct SceneRayTotals {
 rays:array<atomic<u32>,2>,
 hardware_queries:array<atomic<u32>,2>,
 rejected_hits:array<atomic<u32>,2>,
 retries:array<atomic<u32>,2>,
 candidates:array<atomic<u32>,2>,
 confirmed:array<atomic<u32>,2>,
 hardware_exhausted:array<atomic<u32>,2>,
 most_hardware_queries:atomic<u32>,
 portable_queries:array<atomic<u32>,2>,
 visits:array<atomic<u32>,2>,
 walk_exhausted:array<atomic<u32>,2>,
 most_visits:atomic<u32>,
}
@group(0) @binding(0) var group_costs:texture_2d_array<u32>;
@group(0) @binding(1) var<storage,read_write> totals:array<SceneRayTotals>;
fn scene_sum_costs(index:u32,slot:u32) {
 let width=textureDimensions(group_costs).x;
 let pixel=vec2(index%width,index/width);
 let a=textureLoad(group_costs,pixel,slot*3u+0u,0);
 let b=textureLoad(group_costs,pixel,slot*3u+1u,0);
 let c=textureLoad(group_costs,pixel,slot*3u+2u,0);
 if atomicAdd(&totals[slot].rays[0],a.x)>0xffffffffu-a.x {
  atomicAdd(&totals[slot].rays[1],1u);
 }
 if atomicAdd(&totals[slot].hardware_queries[0],a.y)>0xffffffffu-a.y {
  atomicAdd(&totals[slot].hardware_queries[1],1u);
 }
 if atomicAdd(&totals[slot].rejected_hits[0],a.z)>0xffffffffu-a.z {
  atomicAdd(&totals[slot].rejected_hits[1],1u);
 }
 if atomicAdd(&totals[slot].retries[0],a.w)>0xffffffffu-a.w {
  atomicAdd(&totals[slot].retries[1],1u);
 }
 if atomicAdd(&totals[slot].candidates[0],b.x)>0xffffffffu-b.x {
  atomicAdd(&totals[slot].candidates[1],1u);
 }
 if atomicAdd(&totals[slot].confirmed[0],b.y)>0xffffffffu-b.y {
  atomicAdd(&totals[slot].confirmed[1],1u);
 }
 if atomicAdd(&totals[slot].hardware_exhausted[0],b.z)>0xffffffffu-b.z {
  atomicAdd(&totals[slot].hardware_exhausted[1],1u);
 }
 atomicMax(&totals[slot].most_hardware_queries,b.w);
 if atomicAdd(&totals[slot].portable_queries[0],c.x)>0xffffffffu-c.x {
  atomicAdd(&totals[slot].portable_queries[1],1u);
 }
 if atomicAdd(&totals[slot].visits[0],c.y)>0xffffffffu-c.y {
  atomicAdd(&totals[slot].visits[1],1u);
 }
 if atomicAdd(&totals[slot].walk_exhausted[0],c.z)>0xffffffffu-c.z {
  atomicAdd(&totals[slot].walk_exhausted[1],1u);
 }
 atomicMax(&totals[slot].most_visits,c.w);
}
