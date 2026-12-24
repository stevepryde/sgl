// A lane owns a whole cell, including its two packed caster words.
// Empty cells overwrite old contents too, so removals need no inverse.
@group(0) @binding(5) var<storage,read_write> surfaces:array<VoxelSurface>;
@group(0) @binding(3) var<storage,read_write> counts:array<atomic<u32>>;
@group(0) @binding(8) var<storage,read_write> occupied:array<u32>;
@group(0) @binding(9) var<storage,read_write> dispatches:VoxelDispatches;
fn take(i:u32)->f32 {
 let lo=atomicExchange(&sums[i],0u);
 let hi=atomicExchange(&sums[i+1u],0u);
 return f32(hi)*4294967296.+f32(lo);
}
fn coverage(w:f32)->f32 {
 return select(0.,clamp(w/AREA_UNITS,1./255.,1.),w>0.);
}
fn clear_jobs(){
 atomicStore(&jobs.count,0u);
 atomicStore(&large_jobs.count,0u);
 dispatches.tri_x=0u;
 dispatches.tri_y=0u;
 dispatches.tri_z=0u;
 dispatches.large_x=0u;
 dispatches.large_y=0u;
 dispatches.large_z=0u;
}
// Reset job counters between section batches without clearing brick counts.
@compute @workgroup_size(1)
fn reset_section_jobs(){
 clear_jobs();
}
// Build the 2D-flattened indirect dispatch for triangle-parallel chunks.
@compute @workgroup_size(1)
fn prepare_tri_dispatch(){
 let count=atomicLoad(&jobs.count);
 if count==0u {
  dispatches.tri_x=0u;
  dispatches.tri_y=0u;
  dispatches.tri_z=0u;
 }else{
  dispatches.tri_x=min(count,VOXEL_ROWS);
  dispatches.tri_y=(count+VOXEL_ROWS-1u)/VOXEL_ROWS;
  dispatches.tri_z=1u;
 }
}
// Build the 2D-flattened indirect dispatch for large-triangle 8x8 workgroups.
@compute @workgroup_size(1)
fn prepare_large_dispatch(){
 let count=min(atomicLoad(&large_jobs.count),LARGE_JOB_CAPACITY);
 if count==0u {
  dispatches.large_x=0u;
  dispatches.large_y=0u;
  dispatches.large_z=0u;
 }else{
  dispatches.large_x=min(count,VOXEL_ROWS);
  dispatches.large_y=(count+VOXEL_ROWS-1u)/VOXEL_ROWS;
  dispatches.large_z=1u;
 }
}
// Reset intersection dispatch before resolve. The low 12 bits count up
// to 512 x 6 faces per brick. The upper bits count occupied cells.
@compute @workgroup_size(1)
fn reset_jobs(@builtin(workgroup_id) id:vec3<u32>){
 if id.y==0u { clear_jobs(); }
 let b=bricks[id.y];
 atomicStore(&counts[brick_index(grid,b.cascade,b.base)],0u);
}
@compute @workgroup_size(VOXEL_BRICK,VOXEL_BRICK)
fn resolve(@builtin(workgroup_id) id:vec3<u32>,@builtin(local_invocation_id) lane:vec3<u32>){
 let brick=bricks[id.y];
 let q=vec3(lane.xy,id.x);
 let base=scratch_base(id.y,q);
 var cell:VoxelSurface;
 var mask=0u;
 for(var f=0u;f<VOXEL_FACES;f++){
  let i=base+f*VOXEL_SUM_WORDS;
  let w=take(i);
  let caster_lo=atomicExchange(&sums[i+2u],0u);
  let caster_hi=atomicExchange(&sums[i+3u],0u);
  let lit=(caster_hi&0x80000000u)!=0u;
  let caster_sum=f32(caster_hi&0x7fffffffu)*4294967296.+f32(caster_lo);
  let caster=u32(round(coverage(caster_sum)*255.));
  cell.caster[f/4u]|=caster<<((f%4u)*8u);
  if lit { cell.caster[1u]|=1u<<(16u+f); }
  if w==0. { continue; }
  mask|=1u<<f;
  let a=vec3(take(i+4u),take(i+6u),take(i+8u))/(255.*w);
  // A luminous overlay on a dark backing retains its projected area.
  // Average overlapping emitters once their own coverage saturates.
  let emitting=take(i+16u);
  let area=max(min(w,AREA_UNITS),emitting);
  let e=vec3(take(i+10u),take(i+12u),take(i+14u))/(256.*area);
  cell.albedo_opacity[f]=pack4x8unorm(vec4(a,coverage(w)));
  // Keep depth order when a coarser grid merges a whole intervening
  // sheet with a light. Coincident or overlapping layers still share area.
  let source=bitcast<f32>(atomicExchange(&sums[i+18u],0u));
  let occluder=1.-bitcast<f32>(atomicExchange(&sums[i+19u],0u));
  let blocked=select(0.,saturate((w-emitting)/AREA_UNITS),source+VOXEL_EPS<occluder);
  cell.emission[f]=voxel_pack_hdr(e*(1.-blocked));
 }
 let index=voxel_index(grid,brick.cascade,brick.base+q);
 surfaces[index]=cell;
 if mask!=0u {
  let key=brick_index(grid,brick.cascade,brick.base);
  let offset=atomicAdd(&counts[key],4096u+countOneBits(mask))&4095u;
  let start=2u+face_start(grid,key)+offset;
  for(var i=0u;i<VOXEL_FACES;i++){
   if mask==0u {break;}
   let f=firstTrailingBit(mask);
   occupied[start+i]=pack_face(q+vec3(f*grid.n,0u,0u));
   mask&=mask-1u;
  }
 }
}
