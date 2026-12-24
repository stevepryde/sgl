// Each invocation emits one 64-triangle chunk (or two for >64 triangles)
// for this section and brick.
const VOXEL_CULL_WIDTH=64u;
@compute @workgroup_size(VOXEL_CULL_WIDTH)
fn cull_sections(@builtin(global_invocation_id) id:vec3<u32>){
 if id.x>=sections.count { return; }
 let s=sections.items[id.x];
 let obj=objects[s.object];
 if (obj.flags&OBJECT_GI_STRUCTURAL)==0u || !scene_accepts_triangle(s.object,s.mesh,0u,vec2(0u)) { return; }
 let section=scene_source[s.mesh+SCENE_MESH_SECTIONS]+s.section*SCENE_SECTION_WORDS;
 let tris=scene_source[section+SCENE_SECTION_TRIANGLES]&~SCENE_SECTION_PAIRED;
 if tris==0u { return; }
 // Rest bounds do not enclose animation. Cull those triangles against
 // the brick after reading the current deformation slot instead.
 if s.displaced==0u && (obj.flags&OBJECT_DEFORMING)==0u {
  let brick=bricks[id.y];
  let g=grid.cascades[brick.cascade];
  let lo=scene_v3(section+SCENE_SECTION_MIN);
  let hi=scene_v3(section+SCENE_SECTION_MAX);
  let model=obj.model;
  let centre=(model*vec4((lo+hi)*.5,1.)).xyz;
  let ext=mat3x3(abs(model[0].xyz),abs(model[1].xyz),abs(model[2].xyz))*((hi-lo)*.5);
  let delta=abs((centre-g.origin)/g.cell-vec3<f32>(brick.base)-.5*f32(VOXEL_BRICK));
  let reach=ext/g.cell+.5*f32(VOXEL_BRICK);
  if any(delta>reach+VOXEL_EPS*(reach+f32(grid.n))) { return; }
 }
 let chunks=select(1u,2u,tris>VOXEL_TRI_GROUP);
 let i=atomicAdd(&jobs.count,chunks);
 jobs.pairs[i]=vec2(id.x,id.y);
 if chunks>1u {
  jobs.pairs[i+1u]=vec2(id.x,id.y|(VOXEL_TRI_GROUP<<8u));
 }
}
