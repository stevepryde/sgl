// The trace already uses all eight Basic storage buffers. Reduce locally
// into one array texture, three RGBA layers per record. Workgroup totals
// fit u32: even 32 shadow lanes each tracing 32 lights at the 65536-node
// cap visit only 2^26 nodes. No regular entry point uses these resources.
// Use a non-atomic workgroup array rather than threadgroup atomics: Apple M5
// Metal drops occasional threadgroup atomicAdd updates on the first counter
// word after hardware ray-query passes.
@group(3) @binding(17) var scene_costs:texture_storage_2d_array<rgba32uint,write>;
// Maximum workgroup size across all observed ray passes (DDGI 32, traced
// shadows 32, world reflections 64; AR-12).
const SCENE_COST_LANES:u32=64u;
var<workgroup> scene_lane_costs:array<SceneRayWork,SCENE_COST_LANES>;
fn scene_store_costs(index:u32,lane:u32,slot:u32,work:SceneRayWork) {
 if lane<SCENE_COST_LANES {
  scene_lane_costs[lane]=work;
 }
 workgroupBarrier();
 if lane==0u {
  var total=SceneRayWork();
  for (var i=0u;i<SCENE_COST_LANES;i++) {
   let w=scene_lane_costs[i];
   total.rays+=w.rays;
   total.hardware_queries+=w.hardware_queries;
   total.rejected_hits+=w.rejected_hits;
   total.retries+=w.retries;
   total.candidates+=w.candidates;
   total.confirmed+=w.confirmed;
   total.hardware_exhausted+=w.hardware_exhausted;
   total.most_hardware_queries=max(total.most_hardware_queries,w.most_hardware_queries);
   total.portable_queries+=w.portable_queries;
   total.visits+=w.visits;
   total.walk_exhausted+=w.walk_exhausted;
   total.most_visits=max(total.most_visits,w.most_visits);
  }
  let width=textureDimensions(scene_costs).x;
  let pixel=vec2(index%width,index/width);
  textureStore(scene_costs,pixel,slot*3u+0u,vec4(
   total.rays,
   total.hardware_queries,
   total.rejected_hits,
   total.retries,
  ));
  textureStore(scene_costs,pixel,slot*3u+1u,vec4(
   total.candidates,
   total.confirmed,
   total.hardware_exhausted,
   total.most_hardware_queries,
  ));
  textureStore(scene_costs,pixel,slot*3u+2u,vec4(
   total.portable_queries,
   total.visits,
   total.walk_exhausted,
   total.most_visits,
  ));
 }
 workgroupBarrier();
}
