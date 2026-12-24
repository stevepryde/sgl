// The fused form's opaque depth prepass (stages/opaque), which the fused pass
// then shades at Equal depth without writing it, as Godot b130438's colour
// pass follows its depth prepass (servers/rendering/renderer_rd/
// forward_clustered/scene_shader_forward_clustered.cpp 451-457) and Wicked
// 4323a33's main pass its (DSSTYPE_DEPTHREADEQUAL,
// WickedEngine/wiRenderer.cpp 2055, 2495-2496): an opaque material's vertex
// by its position alone, with no varying, where source_vs pulls its whole
// vertex. Plain rigid meshes pull their 12-byte position from the positions
// slab bound at group 3 (`pulled_caster_position`, #192), falling back to
// `scene_pulled_position` for deforming instances and meshes without slab
// positions (including LODs). Its position is source_vs's, the same position
// placed by the same functions (`object_world_point`, `scene_raster_clip`),
// and @invariant, so the fused pass's depth equals it exactly in another
// program and pipeline (WGSL's invariant attribute; wgpu's Metal backend
// compiles with preserveInvariance). A material with a vertex function
// (`depth_has_shader`, a pipeline constant) pulls the vertex that function
// takes; one without passes its position through unchanged
// (shader_default.wgsl), so its depth needs the position alone.
override depth_has_shader:bool=false;
@vertex fn depth_vs(@builtin(vertex_index) draw_vertex:u32,drawn:DrawInstance)->@invariant @builtin(position) vec4<f32> {
 if drawn_dummy(drawn,draw_vertex) {
  return SCENE_DUMMY_CLIP;
 }
 let index=drawn_index(drawn,draw_vertex);
 var position:vec3<f32>;
 if depth_has_shader {
  let v=scene_source_vertex(drawn.object,drawn.mesh,index);
  let rest=MaterialVertex(v.position,v.normal,v.tangent,v.uv,v.color,v.shader_data,vec4(0.));
  position=material_shaded_vertex(drawn.object,rest,false).position;
 } else {
  position=pulled_caster_position(drawn,scene_pulled_vertex(drawn.mesh,index));
 }
 return scene_raster_clip(object_world_point(drawn.object,position));
}
