// Indexed positions are bound starting at the mesh's first vertex.
fn scatter_local(i:u32)->DrawInstance{
 return DrawInstance(i,scatter_eyes.mesh,0u,0u,0u);
}
@vertex fn scatter_local_vs(@location(0) p:vec3<f32>,@builtin(instance_index) i:u32,@builtin(vertex_index) v:u32)->@builtin(position) vec4<f32>{
 return indexed_caster_clip(p,scatter_local(i),v);
}
@vertex fn scatter_local_masked_vs(@location(0) p:vec3<f32>,@builtin(instance_index) i:u32,@builtin(vertex_index) v:u32)->MaskedCaster{
 return masked_caster_vertex(p,scatter_local(i),v);
}
@vertex fn scatter_local_shaded_vs(@location(0) p:vec3<f32>,@builtin(instance_index) i:u32,@builtin(vertex_index) v:u32)->ShadedMaskedCaster{
 return shaded_masked_caster_vertex(p,scatter_local(i),v);
}
