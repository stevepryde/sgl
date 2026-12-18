// Lists the rays of each probe that traces this frame, dispatched indirectly
// via `allocation.blend_groups` (one workgroup per traced probe, zero
// workgroups for untraced probes). Uses read-only storage bindings so
// `allocation` can simultaneously drive the indirect dispatch.
//
// Split from `allocate.wgsl` (ported from Wicked Engine
// df44c3db4c4927492bc9c791eac715d98d7ed091 `ddgi_rayallocationCS.hlsl`, MIT,
// `src/LICENSE-wicked.txt`).
@group(0) @binding(0) var<uniform> volume:DdgiVolume;
@group(0) @binding(1) var<storage,read> probe_states:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> ray_counts:array<u32>;
@group(0) @binding(3) var<storage,read> traced_probes:array<DdgiTracedProbe>;
@group(0) @binding(4) var<storage,read> ray_allocation:array<u32>;
@group(0) @binding(5) var ray_list:texture_storage_2d<rg32uint,write>;

// The lanes of a workgroup of `list_rays`, each listing every
// DDGI_LIST_LANES-th ray of its probe.
const DDGI_LIST_LANES:u32=32u;

@compute @workgroup_size(DDGI_LIST_LANES)
fn list_rays(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let place=ddgi_group_probe(group);
 if place>=min(ray_allocation[DDGI_ALLOCATION_TRACED],volume.probe_count) {
  return;
 }
 let traced=traced_probes[place];
 let blended=ray_counts[traced.probe];
 let probe=ddgi_unpack_probe(probe_states[traced.probe]);
 let listed=ddgi_listed_rays_for_probe(probe,blended);
 let sphere=blended-ddgi_area_count(blended,volume.emitter_info.x);
 // Which of its cycle's fixed rays it traces, a whole cycle's marked
 // DDGI_FIXED_CYCLE.
 let cycle=select(probe.fixed_frames,DDGI_FIXED_CYCLE,ddgi_turn_fixed_rays(probe)==DDGI_FIXED_RAYS);
 for (var step=0u;step<(DDGI_LIST_MOST_RAYS+DDGI_LIST_LANES-1u)/DDGI_LIST_LANES;step++) {
  let ray=lane+step*DDGI_LIST_LANES;
  if ray>=listed {
   break;
  }
  let bucket=select(probe.buckets.x,probe.buckets.y,ray>=sphere);
  textureStore(ray_list,ddgi_ray_texel(traced.first+ray),vec4(ddgi_pack_ray_entry(DdgiRayEntry(traced.probe,ray,blended,cycle,bucket)),0u,0u));
 }
}
