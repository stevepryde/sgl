// The cull stage's dispatches (stages/cull.rs): per GPU-built view, the
// instance cull, its finalize and the section cull, which build the view's
// draws from the scene's draw candidates, in the form of Bevy 9d12036's
// meshlet culling (crates/bevy_pbr/src/meshlet/, MIT OR Apache-2.0, see
// src/LICENSE-bevy.txt): `cull_instances.wesl`, one invocation a candidate,
// population, level of detail, frustum and occlusion, the occluded pushed
// to a second pass; `cull_clusters.wesl`, each section that passes
// appended to its set's draw by an atomic add on the draw's instance count
// (79-91), one the first pass finds occluded queued for the second
// (50-58); `remap_1d_to_2d_dispatch.wesl`, the dispatch remapped to two
// dimensions past the device's limit. For the camera while occlusion
// culling runs, two phases, as Bevy's two-phase culling: the early phase
// tests against the last submitted frame's depth pyramid at each object's
// previous pose (`cull_instances`, `cull_finalize`, `cull_sections`), the
// late phase against this frame's at its pose, over what the early phase
// found occluded (`cull_instances_late`, `cull_finalize_late`,
// `cull_sections_late`); the occlusion test is culling.wgsl's
// `cull_occluded`. Changed:
// Bevy's cull walks a cluster BVH of its own asset; here a workgroup per
// visible candidate of more than one section strides its chosen level's
// sections, the leaves of the mesh's range hierarchy, from the mesh's
// section table in the scene source, and a candidate of one takes a thread
// (D-123); a candidate's level of detail is chosen by SGL3D's projected
// error bound (lod.wgsl), where Bevy's meshlets choose by a sphere's error,
// after a frustum test of its chain's bounds, and the late phase takes the
// level the early phase chose (D-123); the
// frustum test is conservative in f32 (culling.wgsl's `cull_reaches`); an
// append past its set's region subtracts its add back, so the count ends
// at the region's capacity; and the finalize remaps in integers, and the
// section cull linearises its workgroup from what the finalize wrote, not
// from `num_workgroups`, which DX12 reports as zero for an indirect
// dispatch without wgpu's validation.
@group(0) @binding(0) var<uniform> cull_view:CullView;
@group(0) @binding(1) var<storage,read> cull_candidates:array<DrawCandidate>;
@group(0) @binding(2) var<storage,read> cull_chains:array<LodChain>;
@group(0) @binding(3) var<storage,read> cull_objects:array<Object>;
@group(0) @binding(4) var<storage,read> cull_sets:array<DrawSet>;
@group(0) @binding(5) var<storage,read_write> cull_lists:CullLists;
@group(0) @binding(6) var<storage,read> cull_source:array<u32>;
@group(0) @binding(7) var<storage,read_write> cull_regions:array<DrawInstance>;
@group(0) @binding(8) var<storage,read_write> cull_draws:array<atomic<u32>>;
@group(0) @binding(9) var<storage,read_write> cull_dispatch:array<u32,CULL_DISPATCH_WORDS>;
@group(0) @binding(10) var cull_pyramid:texture_2d<f32>;
@group(0) @binding(11) var<uniform> cull_occlusion:CullOcclusion;


// Whether the view's population holds an object with `flags` drawn in
// `set`: the camera's, a `visible` instance whose material's group the
// mask enables; a cascade's, a `capture_visible` instance whose material
// casts in an enabled group.
fn cull_population(flags:u32,draw_set:DrawSet)->bool {
 let group=draw_set.visibility_group;
 let enabled=(group&cull_view.visibility_mask)==group;
 if (cull_view.flags&CULL_CAMERA)!=0u {
  return (flags&OBJECT_VISIBLE)!=0u && enabled;
 }
 let casts=(draw_set.flags&SET_CASTS_DIRECTIONAL_SHADOW)!=0u;
 return (flags&OBJECT_CAPTURE_VISIBLE)!=0u && enabled && casts;
}

// Bounds `lo` to `hi` in a mesh's space, grown by its set's displacement
// bound (DrawSet.displacement_bound): where its material's shader may move
// its vertices, as Godot b130438 grows an instance's bounds by its
// extra_cull_margin (renderer_scene_cull.cpp 2010–2081). Every test of a
// candidate's or a section's bounds takes them grown.
struct CullBounds {
 reach:vec2<f32>,
 lo:vec3<f32>,
 hi:vec3<f32>,
}
fn cull_grown(lo:vec3<f32>,hi:vec3<f32>,draw_set:u32)->CullBounds {
 let bound=cull_sets[draw_set].displacement_bound;
 var reach=vec2(0.);
 if cull_material_outlines && (cull_view.flags&CULL_CAMERA)!=0u {
  let size=vec2<f32>(f32(cull_view.output_size&65535u),f32(cull_view.output_size>>16u));
  let pixels=cull_sets[draw_set].outline_pixels;
  // At a full image axis, keep the candidate instead of multiplying
  // an arbitrarily large authored clamp into the frustum planes.
  if pixels>=max(1.,min(size.x,size.y)) {
   reach=vec2(1.);
  } else {
   reach=pixels/max(size,vec2(1.));
  }
 }
 return CullBounds(reach,lo-vec3(bound),hi+vec3(bound));
}

// A candidate's chosen level: its index in its chain (NO_LEVEL, its own
// mesh), its mesh record word and its bounds in its model's space.
struct CullLevel {
 level:u32,
 mesh:u32,
 lo:vec3<f32>,
 hi:vec3<f32>,
}

// The level `level` of `candidate`: NO_LEVEL is its own mesh, otherwise
// that alternative of its chain.
fn cull_chosen(candidate:DrawCandidate,level:u32)->CullLevel {
 if level==NO_LEVEL {
  return CullLevel(NO_LEVEL,candidate.mesh,candidate.bounds_min,candidate.bounds_max);
 }
 let chosen=cull_chains[candidate.chain].levels[min(level,MAX_MESH_LODS-1u)];
 return CullLevel(level,chosen.mesh,chosen.bounds_min,chosen.bounds_max);
}

// Whether the view chooses `candidate`'s level from its chain.
fn cull_chained(candidate:DrawCandidate)->bool {
 return (cull_view.flags&CULL_LOD)!=0u && candidate.chain!=NO_CHAIN;
}

// The level `candidate` draws at pose `model`: the last admissible
// alternative of its chain where the view chooses one, else its own mesh.
fn cull_level(candidate:DrawCandidate,model:mat4x4<f32>)->CullLevel {
 if cull_chained(candidate) {
  let levels=min(cull_chains[candidate.chain].count,MAX_MESH_LODS);
  // Coarsest first: the first admissible is the last in the chain.
  for(var step=0u;step<MAX_MESH_LODS;step++) {
   if step>=levels {
    break;
   }
   let at=levels-1u-step;
   let level=cull_chains[candidate.chain].levels[at];
   let union_lo=min(candidate.bounds_min,level.bounds_min);
   let union_hi=max(candidate.bounds_max,level.bounds_max);
   let pixels=lod_projected_error(cull_view.lod_clip_from_world,cull_view.lod_magnitude,model,union_lo,union_hi,level.error,cull_view.lod_size);
   if pixels<=LOD_PIXELS {
    return CullLevel(at,level.mesh,level.bounds_min,level.bounds_max);
   }
  }
 }
 return cull_chosen(candidate,NO_LEVEL);
}

// Whether `candidate` at pose `model` may reach the view's clip volume at
// whichever level it draws: its chain's bounds (LodChain, the union of its
// alternatives') joined with its own, grown, tested once before its level
// is chosen, so a candidate outside the view walks no chain. Every level's
// bounds lie within the union, so one the union's test rejects, the level's
// would too.
fn cull_chain_reaches(candidate:DrawCandidate,model:mat4x4<f32>)->bool {
 if (cull_view.flags&CULL_FRUSTUM)==0u || !cull_chained(candidate) {
  return true;
 }
 let lo=min(candidate.bounds_min,cull_chains[candidate.chain].bounds_min);
 let hi=max(candidate.bounds_max,cull_chains[candidate.chain].bounds_max);
 let bounds=cull_grown(lo,hi,candidate.draw_set);
 return cull_reaches(model,bounds.lo,bounds.hi,bounds.reach);
}

// Appends candidate slot `index`, drawing the mesh record `mesh`, to the
// visible list whose N entries start at `first`, the late phase's where
// `late`: one whose level has more than one section from the list's front,
// to take a section cull workgroup, and one of at most one section from its
// back, to take a single invocation of one. Each candidate appends at most
// once a phase, so the two ends never meet.
fn cull_visible(first:u32,index:u32,mesh:u32,late:bool) {
 let single=cull_section_count(mesh)<=1u;
 var slot:u32;
 if late {
  if single {
   slot=atomicAdd(&cull_lists.late_single_count,1u);
  } else {
   slot=atomicAdd(&cull_lists.late_visible_count,1u);
  }
 } else {
  if single {
   slot=atomicAdd(&cull_lists.single_count,1u);
  } else {
   slot=atomicAdd(&cull_lists.visible_count,1u);
  }
 }
 if slot<cull_view.candidates {
  cull_lists.entries[first+select(slot,cull_view.candidates-1u-slot,single)]=vec2(index,mesh);
 }
}

// The early instance cull: one invocation a candidate slot, dispatched
// directly over the view's candidates (CullView.candidates, its workgroups
// along x CullView.candidate_side). A cascade leaves the indexed casters its
// CPU-built list draws. A candidate in the view's population whose chain's
// bounds reach the view's clip volume takes its level and is tested
// against the clip volume by that level's bounds; one that passes and,
// where the early phase tests occlusion, is not hidden behind the
// last submitted frame's depth at its previous pose joins the visible list
// with its level's mesh (cull_visible), and one that is joins the late
// list with its level's index in its chain. Each list holds a slot for
// every candidate.
@compute @workgroup_size(CULL_WORKGROUP)
fn cull_instances(@builtin(workgroup_id) workgroup:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let index=(workgroup.y*cull_view.candidate_side+workgroup.x)*CULL_WORKGROUP+lane;
 if index>=cull_view.candidates {
  return;
 }
 let candidate=cull_candidates[index];
 if candidate.draw_set==NO_SET {
  return;
 }
 if (cull_view.flags&CULL_INDEXED_CASTERS)!=0u && (candidate.flags&CANDIDATE_INDEXED_CASTER)!=0u {
  return;
 }
 let flags=cull_objects[candidate.object].flags;
 if !cull_population(flags,cull_sets[candidate.draw_set]) {
  return;
 }
 let model=cull_objects[candidate.object].model;
 if !cull_chain_reaches(candidate,model) {
  return;
 }
 let level=cull_level(candidate,model);
 let bounds=cull_grown(level.lo,level.hi,candidate.draw_set);
 if (cull_view.flags&CULL_FRUSTUM)!=0u && !cull_reaches(model,bounds.lo,bounds.hi,bounds.reach) {
  return;
 }
 if cull_occludes_early() && cull_occluded(cull_occlusion.previous,cull_objects[candidate.object].previous_model,bounds.lo,bounds.hi,bounds.reach) {
  let slot=atomicAdd(&cull_lists.late_count,1u);
  if slot<cull_view.candidates {
   cull_lists.entries[cull_view.candidates+slot]=vec2(index,level.level);
  }
  return;
 }
 cull_visible(0u,index,level.mesh,false);
}

// Whether the early phase tests occlusion: the view culls with its clip
// volume, and the last submitted frame built the pyramid it reads.
fn cull_occludes_early()->bool {
 return (cull_view.flags&CULL_FRUSTUM)!=0u && (cull_occlusion.flags&OCCLUSION_EARLY)!=0u;
}

// Writes the indirect dispatch at word `at` of `workgroups` workgroups,
// remapped to two dimensions past CULL_MAX_WORKGROUPS, and returns its
// workgroups along x, from which its invocations linearise their index.
fn cull_dispatch_of(at:u32,workgroups:u32)->u32 {
 let side=min(workgroups,CULL_MAX_WORKGROUPS);
 cull_dispatch[at]=side;
 cull_dispatch[at+1u]=workgroups/CULL_MAX_WORKGROUPS+select(0u,1u,workgroups%CULL_MAX_WORKGROUPS!=0u);
 cull_dispatch[at+2u]=1u;
 return side;
}

// Workgroups of a section cull over `multiple` candidates of more than one
// section, a workgroup each, then `single` of at most one, a thread each.
fn cull_section_workgroups(multiple:u32,single:u32)->u32 {
 return multiple+(single+CULL_WORKGROUP-1u)/CULL_WORKGROUP;
}

// The early finalize: one invocation, dispatched directly after the early
// instance cull. It clamps the visible list's two ends' and the late
// list's counts to their capacities and writes the early section cull's
// indirect dispatch (cull_section_workgroups) and the late instance
// cull's, an invocation a late candidate, the late list being final once
// the early instance cull has run.
@compute @workgroup_size(1)
fn cull_finalize() {
 let count=min(atomicLoad(&cull_lists.visible_count),cull_view.candidates);
 let single=min(atomicLoad(&cull_lists.single_count),cull_view.candidates);
 cull_lists.visible_dispatched=count;
 cull_lists.single_dispatched=single;
 cull_lists.visible_side=cull_dispatch_of(DISPATCH_EARLY_SECTIONS,cull_section_workgroups(count,single));
 let late=min(atomicLoad(&cull_lists.late_count),cull_view.candidates);
 cull_lists.late_dispatched=late;
 cull_lists.late_side=cull_dispatch_of(DISPATCH_LATE_INSTANCES,(late+CULL_WORKGROUP-1u)/CULL_WORKGROUP);
}

// A word of the scene source as f32, and three as a vector.
fn cull_source_v3(at:u32)->vec3<f32> {
 return vec3(bitcast<f32>(cull_source[at]),bitcast<f32>(cull_source[at+1u]),bitcast<f32>(cull_source[at+2u]));
}

// Appends section `section` (its words at `at` in the scene source) of
// candidate slot `index`'s level `mesh` to its set's region of the bound
// cluster list, the late one's where `late`: the next slot by an atomic add
// on the set's command's instance count, written as a draw instance while
// the slot is within the region; an append past it subtracts its add back,
// so the count ends at the region's capacity. Where the view pairs
// (CULL_PAIRED, a cascade), a section whose triangles pair of an opaque set
// (SET_PAIRS) goes to its set's paired region and command instead, which
// the view draws indexed. Its
// first vertex is the candidate's in its positions slab where it draws the
// candidate's own mesh (a cascade's always, at level 0), where a cascade's
// caster pulls its positions; the camera's pulled passes read none. The
// view's statistics count the sections appended and their triangles by
// mobility, and, with CULL_CANDIDATE_STATISTICS, by candidate (camera views
// only; cascades never read statistics).
fn cull_append(index:u32,candidate:DrawCandidate,mesh:u32,at:u32,flags:u32,late:bool) {
 let draw_set=cull_sets[candidate.draw_set];
 let word=cull_source[at+SCENE_SECTION_TRIANGLES];
 let triangles=word&~SCENE_SECTION_PAIRED;
 let paired=(cull_view.flags&CULL_PAIRED)!=0u && (draw_set.flags&SET_PAIRS)!=0u && (word&SCENE_SECTION_PAIRED)!=0u;
 var first_command=select(0u,cull_view.late_command,late);
 var region=draw_set.region;
 if paired {
  first_command=cull_view.paired_command;
  region+=cull_view.paired_region;
 }
 let command=CULL_STATISTICS_WORDS+(first_command+candidate.draw_set)*DRAW_COMMAND_WORDS+DRAW_COMMAND_INSTANCE_COUNT;
 let slot=atomicAdd(&cull_draws[command],1u);
 if slot>=draw_set.capacity {
  atomicSub(&cull_draws[command],1u);
  return;
 }
 let first_vertex=select(NO_POSITIONS,candidate.positions,mesh==candidate.mesh);
 cull_regions[region+slot]=DrawInstance(candidate.object,mesh,cull_source[at+SCENE_SECTION_FIRST_INDEX],triangles,first_vertex);
 if (cull_view.flags&CULL_CAMERA)!=0u {
  let moving=(flags&OBJECT_STATIC)==0u;
  atomicAdd(&cull_draws[select(CULL_STATIC_SECTIONS,CULL_MOVING_SECTIONS,moving)],1u);
  atomicAdd(&cull_draws[select(CULL_STATIC_TRIANGLES,CULL_MOVING_TRIANGLES,moving)],triangles);
  if (cull_view.flags&CULL_CANDIDATE_STATISTICS)!=0u {
   let candidate_word=cull_view.candidate_statistics+index*CANDIDATE_STATISTICS_WORDS;
   atomicAdd(&cull_draws[candidate_word],1u);
   atomicAdd(&cull_draws[candidate_word+1u],triangles);
  }
 }
}

// Section `section`'s words in the scene source, of the mesh record `mesh`.
fn cull_section_words(mesh:u32,section:u32)->u32 {
 return cull_source[mesh+SCENE_MESH_SECTIONS]+section*SCENE_SECTION_WORDS;
}

// A mesh record's sections, at most MAX_MESH_SECTIONS.
fn cull_section_count(mesh:u32)->u32 {
 return min(cull_source[mesh+SCENE_MESH_SECTION_COUNT],MAX_MESH_SECTIONS);
}

// A visible list entry as a section cull reads it: its position among the
// lists' entries, its candidate slot and record, its level's mesh record
// word, and its object's flags and pose.
struct CullEntry {
 at:u32,
 index:u32,
 candidate:DrawCandidate,
 mesh:u32,
 flags:u32,
 model:mat4x4<f32>,
}
fn cull_entry(at:u32)->CullEntry {
 let entry=cull_lists.entries[at];
 let candidate=cull_candidates[entry.x];
 let object=candidate.object;
 return CullEntry(at,entry.x,candidate,entry.y,cull_objects[object].flags,cull_objects[object].model);
}

// The early cull of section `section` of `entry`'s level. One that passes
// the view's clip volume (every one of a deforming candidate, whose
// sections' bounds are its rest pose's) is appended to its set's region,
// unless the early phase tests occlusion and finds it hidden behind the
// last submitted frame's depth at the object's previous pose: that one
// joins the late section queue, as its visible entry's position and its
// section, while the queue has a slot, and is appended otherwise.
fn cull_section_early(entry:CullEntry,section:u32) {
 let at=cull_section_words(entry.mesh,section);
 if (cull_view.flags&CULL_FRUSTUM)!=0u && (entry.flags&OBJECT_DEFORMING)==0u {
  let bounds=cull_section_bounds(at,entry.candidate.draw_set);
  if !cull_reaches(entry.model,bounds.lo,bounds.hi,bounds.reach) {
   return;
  }
  if cull_occludes_early() && cull_occluded(cull_occlusion.previous,cull_objects[entry.candidate.object].previous_model,bounds.lo,bounds.hi,bounds.reach) {
   let slot=atomicAdd(&cull_lists.queue_count,1u);
   if slot<cull_view.queue_capacity {
    cull_lists.entries[3u*cull_view.candidates+slot]=vec2(entry.at,section);
    return;
   }
  }
 }
 cull_append(entry.index,entry.candidate,entry.mesh,at,entry.flags,false);
}

// The late cull of section `section` of `entry`'s level: one that passes
// the view's clip volume and is not hidden behind this frame's depth
// pyramid at its object's pose (every one of a deforming candidate) is
// appended to its set's late region.
fn cull_section_late(entry:CullEntry,section:u32) {
 let at=cull_section_words(entry.mesh,section);
 if (entry.flags&OBJECT_DEFORMING)==0u && !cull_late_visible(entry.model,at,entry.candidate.draw_set) {
  return;
 }
 cull_append(entry.index,entry.candidate,entry.mesh,at,entry.flags,true);
}

// The early section cull, one dispatch over two kinds of workgroup
// (cull_section_workgroups): first a workgroup a visible candidate of more
// than one section, its invocations striding its level's sections, at most
// MAX_MESH_SECTIONS; then a workgroup per CULL_WORKGROUP visible candidates
// of at most one, an invocation each, so a single-section candidate holds
// one lane of a workgroup rather than a workgroup. Each section is culled
// by cull_section_early.
@compute @workgroup_size(CULL_WORKGROUP)
fn cull_sections(@builtin(workgroup_id) workgroup:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let index=workgroup.y*cull_lists.visible_side+workgroup.x;
 let visible=cull_lists.visible_dispatched;
 if index<visible {
  let entry=cull_entry(index);
  let count=cull_section_count(entry.mesh);
  for(var stride=0u;stride<MAX_MESH_SECTIONS/CULL_WORKGROUP;stride++) {
   let section=stride*CULL_WORKGROUP+lane;
   if section>=count {
    break;
   }
   cull_section_early(entry,section);
  }
  return;
 }
 let single=(index-visible)*CULL_WORKGROUP+lane;
 if single>=cull_lists.single_dispatched {
  return;
 }
 // A single-section mesh's root bounds equal its sole leaf's bounds
 // (scene/mesh_ranges.rs), so cull_instances already ran the exact frustum
 // and early occlusion tests on this section (deforming meshes skip section
 // bounds too). Append directly without re-testing or loading model matrices.
 let item=cull_lists.entries[cull_view.candidates-1u-single];
 let mesh=item.y;
 if cull_section_count(mesh)!=0u {
  let candidate=cull_candidates[item.x];
  var flags=0u;
  if (cull_view.flags&CULL_CAMERA)!=0u {
   flags=cull_objects[candidate.object].flags;
  }
  cull_append(item.x,candidate,mesh,cull_section_words(mesh,0u),flags,false);
 }
}

// The late instance cull: an invocation a late list entry, dispatched
// indirectly by the early finalize. A candidate the early phase found
// occluded takes the level the early phase chose, whose index in its
// chain its entry holds (the same level a choice now would make: the view
// and pose are this frame's), and is tested against this frame's depth
// pyramid at its pose; one that is not hidden joins the late visible list
// (cull_visible).
@compute @workgroup_size(CULL_WORKGROUP)
fn cull_instances_late(@builtin(workgroup_id) workgroup:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let index=(workgroup.y*cull_lists.late_side+workgroup.x)*CULL_WORKGROUP+lane;
 if index>=cull_lists.late_dispatched {
  return;
 }
 let entry=cull_lists.entries[cull_view.candidates+index];
 let candidate=cull_candidates[entry.x];
 let model=cull_objects[candidate.object].model;
 let level=cull_chosen(candidate,entry.y);
 let bounds=cull_grown(level.lo,level.hi,candidate.draw_set);
 if cull_occluded(cull_occlusion.current,model,bounds.lo,bounds.hi,bounds.reach) {
  return;
 }
 cull_visible(2u*cull_view.candidates,entry.x,level.mesh,true);
}

// The late finalize: one invocation, dispatched directly after the late
// instance cull. It clamps the late visible list's two ends' and the
// queue's counts to their capacities and writes the late section cull's
// indirect dispatch: the late visible list's workgroups
// (cull_section_workgroups), then one per CULL_WORKGROUP queue entries.
@compute @workgroup_size(1)
fn cull_finalize_late() {
 let visible=min(atomicLoad(&cull_lists.late_visible_count),cull_view.candidates);
 let single=min(atomicLoad(&cull_lists.late_single_count),cull_view.candidates);
 let queued=min(atomicLoad(&cull_lists.queue_count),cull_view.queue_capacity);
 cull_lists.late_visible_dispatched=visible;
 cull_lists.late_single_dispatched=single;
 cull_lists.queue_dispatched=queued;
 let workgroups=cull_section_workgroups(visible,single)+(queued+CULL_WORKGROUP-1u)/CULL_WORKGROUP;
 cull_lists.late_sections_side=cull_dispatch_of(DISPATCH_LATE_SECTIONS,workgroups);
}

// The late section cull, one dispatch over three kinds of workgroup: the
// late visible list's, as the early section cull's (a workgroup a
// candidate of more than one section, then one per CULL_WORKGROUP
// candidates of at most one); then a workgroup per CULL_WORKGROUP queue
// entries, an invocation a section the early phase found occluded within a
// candidate it found visible. Each section is culled by cull_section_late.
@compute @workgroup_size(CULL_WORKGROUP)
fn cull_sections_late(@builtin(workgroup_id) workgroup:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
 let index=workgroup.y*cull_lists.late_sections_side+workgroup.x;
 let first=2u*cull_view.candidates;
 let visible=cull_lists.late_visible_dispatched;
 if index<visible {
  let entry=cull_entry(first+index);
  let count=cull_section_count(entry.mesh);
  for(var stride=0u;stride<MAX_MESH_SECTIONS/CULL_WORKGROUP;stride++) {
   let section=stride*CULL_WORKGROUP+lane;
   if section>=count {
    break;
   }
   cull_section_late(entry,section);
  }
  return;
 }
 let queue_start=cull_section_workgroups(visible,cull_lists.late_single_dispatched);
 if index<queue_start {
  let single=(index-visible)*CULL_WORKGROUP+lane;
  if single>=cull_lists.late_single_dispatched {
   return;
  }
  // cull_instances and cull_instances_late already passed the sole section's
  // frustum and current-frame occlusion tests.
  let item=cull_lists.entries[first+cull_view.candidates-1u-single];
  let mesh=item.y;
  if cull_section_count(mesh)!=0u {
   let candidate=cull_candidates[item.x];
   var flags=0u;
   if (cull_view.flags&CULL_CAMERA)!=0u {
    flags=cull_objects[candidate.object].flags;
   }
   cull_append(item.x,candidate,mesh,cull_section_words(mesh,0u),flags,true);
  }
  return;
 }
 let queued=(index-queue_start)*CULL_WORKGROUP+lane;
 if queued>=cull_lists.queue_dispatched {
  return;
 }
 let queue_entry=cull_lists.entries[3u*cull_view.candidates+queued];
 cull_section_late(cull_entry(queue_entry.x),queue_entry.y);
}

// The bounds of the section whose words are at `at`, of a candidate drawn
// in set `draw_set`, grown (cull_grown).
fn cull_section_bounds(at:u32,draw_set:u32)->CullBounds {
 return cull_grown(cull_source_v3(at+SCENE_SECTION_MIN),cull_source_v3(at+SCENE_SECTION_MAX),draw_set);
}
// Whether the section whose words are at `at`, of a candidate drawn in set
// `draw_set`, passes the view's clip volume and is not hidden behind this
// frame's depth pyramid at pose `model`.
fn cull_late_visible(model:mat4x4<f32>,at:u32,draw_set:u32)->bool {
 let bounds=cull_section_bounds(at,draw_set);
 return cull_reaches(model,bounds.lo,bounds.hi,bounds.reach) && !cull_occluded(cull_occlusion.current,model,bounds.lo,bounds.hi,bounds.reach);
}
