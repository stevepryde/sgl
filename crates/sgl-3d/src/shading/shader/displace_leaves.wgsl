@group(0) @binding(2) var<storage,read_write> sgl_tree:array<u32>;
fn sgl_corner(index:u32)->vec3f {
 return sgl_point(sgl_job.vertices+sgl_words[index]*PACKED_VERTEX_WORDS);
}
fn sgl_store(at:u32,v:vec3f) {
 sgl_tree[at]=bitcast<u32>(v.x);
 sgl_tree[at+1u]=bitcast<u32>(v.y);
 sgl_tree[at+2u]=bitcast<u32>(v.z);
}
@compute @workgroup_size(64)
fn sgl_leaves(@builtin(global_invocation_id) id:vec3u,@builtin(num_workgroups) grid:vec3u) {
 let i=id.x+id.y*grid.x*64u;
 if i>=sgl_job.triangles {
  return;
 }
 let at=sgl_tree[sgl_job.table+i];
 let index=sgl_words[sgl_job.mesh+SCENE_MESH_INDICES]+3u*i;
 let a=sgl_corner(index);
 sgl_store(at+SCENE_BVH_PRIMITIVE_V0,a);
 sgl_store(at+SCENE_BVH_PRIMITIVE_E1,sgl_corner(index+1u)-a);
 sgl_store(at+SCENE_BVH_PRIMITIVE_E2,sgl_corner(index+2u)-a);
}
