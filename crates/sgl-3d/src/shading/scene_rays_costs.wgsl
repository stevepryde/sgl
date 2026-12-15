// The trace already uses all eight Basic storage buffers. Reduce locally
// into one array texture, three RGBA layers per record. Workgroup totals
// fit u32: even 32 shadow lanes each tracing 32 lights at the 65536-node
// cap visit only 2^26 nodes. No regular entry point uses these resources.
@group(3) @binding(17) var scene_costs:texture_storage_2d_array<rgba32uint,write>;
struct SceneGroupCosts {
 rays:atomic<u32>,
 hardware_queries:atomic<u32>,
 rejected_hits:atomic<u32>,
 retries:atomic<u32>,
 candidates:atomic<u32>,
 confirmed:atomic<u32>,
 hardware_exhausted:atomic<u32>,
 most_hardware_queries:atomic<u32>,
 portable_queries:atomic<u32>,
 visits:atomic<u32>,
 walk_exhausted:atomic<u32>,
 most_visits:atomic<u32>,
}
var<workgroup> scene_group_costs:array<SceneGroupCosts,2>;
fn scene_store_costs(index:u32,lane:u32,slot:u32,work:SceneRayWork) {
 atomicAdd(&scene_group_costs[slot].rays,work.rays);
 atomicAdd(&scene_group_costs[slot].hardware_queries,work.hardware_queries);
 atomicAdd(&scene_group_costs[slot].rejected_hits,work.rejected_hits);
 atomicAdd(&scene_group_costs[slot].retries,work.retries);
 atomicAdd(&scene_group_costs[slot].candidates,work.candidates);
 atomicAdd(&scene_group_costs[slot].confirmed,work.confirmed);
 atomicAdd(&scene_group_costs[slot].hardware_exhausted,work.hardware_exhausted);
 atomicMax(&scene_group_costs[slot].most_hardware_queries,work.most_hardware_queries);
 atomicAdd(&scene_group_costs[slot].portable_queries,work.portable_queries);
 atomicAdd(&scene_group_costs[slot].visits,work.visits);
 atomicAdd(&scene_group_costs[slot].walk_exhausted,work.walk_exhausted);
 atomicMax(&scene_group_costs[slot].most_visits,work.most_visits);
 workgroupBarrier();
 if lane==0u {
  let width=textureDimensions(scene_costs).x;
  let pixel=vec2(index%width,index/width);
  textureStore(scene_costs,pixel,slot*3u+0u,vec4(
   atomicLoad(&scene_group_costs[slot].rays),
   atomicLoad(&scene_group_costs[slot].hardware_queries),
   atomicLoad(&scene_group_costs[slot].rejected_hits),
   atomicLoad(&scene_group_costs[slot].retries),
  ));
  textureStore(scene_costs,pixel,slot*3u+1u,vec4(
   atomicLoad(&scene_group_costs[slot].candidates),
   atomicLoad(&scene_group_costs[slot].confirmed),
   atomicLoad(&scene_group_costs[slot].hardware_exhausted),
   atomicLoad(&scene_group_costs[slot].most_hardware_queries),
  ));
  textureStore(scene_costs,pixel,slot*3u+2u,vec4(
   atomicLoad(&scene_group_costs[slot].portable_queries),
   atomicLoad(&scene_group_costs[slot].visits),
   atomicLoad(&scene_group_costs[slot].walk_exhausted),
   atomicLoad(&scene_group_costs[slot].most_visits),
  ));
 }
}
