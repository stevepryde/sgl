// A GPU-built draw's vertex `vertex_index` of the mesh `drawn` names: its
// position in its positions slab, 12 bytes a vertex, as a CPU-built caster
// list's vertex buffer reads it, rather than from the scene source's 28-byte
// vertex records, which cost depth-only passes their bandwidth (#192); a
// deforming instance's deformed position, or a mesh's without slab positions
// (including LOD alternatives), falls back to the scene source.
fn pulled_caster_position(drawn:DrawInstance,vertex_index:u32)->vec3<f32> {
 if deformed_vertices || drawn.first_vertex==NO_POSITIONS {
  return scene_pulled_position(drawn.object,drawn.mesh,vertex_index);
 }
 let at=(drawn.first_vertex+vertex_index)*CASTER_VERTEX_WORDS;
 return vec3(caster_positions[at],caster_positions[at+1u],caster_positions[at+2u]);
}
