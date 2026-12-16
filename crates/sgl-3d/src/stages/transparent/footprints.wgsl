// Instance footprints (stages/transparent/footprints.rs, the register's
// M-23): a changed live instance's opaque and masked meshes where it stands,
// marking transparency and composition 1 in the temporal composition pass.
// Each draw instance names the instance's object record in group 1 and a mesh
// in the scene source, whose triangles the draw pulls whole, at the record's
// pose and, where it names deformed positions, at those (scene_shown_position):
// the base level of detail, without the material's vertex function or alpha
// test, so a masked mesh's cut-out texels are marked too.
@vertex fn footprint_vs(@builtin(vertex_index) vertex:u32,drawn:DrawInstance)->@builtin(position) vec4<f32> {
 let index=scene_pulled_vertex(drawn.mesh,drawn_index(drawn,vertex));
 let position=scene_shown_position(drawn.object,drawn.mesh,index);
 return view.view_projection*objects[drawn.object].model*vec4(position,1.);
}
// Transparency and composition 1; the reactive target is not written
// (view::targets::composition_targets).
@fragment fn footprint_fs()->@location(1) f32 {
 return 1.;
}

// A full triangle in the projected viewport. Its farthest viewport
// coordinate (z=1) maps to the vacated mesh's nearest reversed depth.
@vertex fn departed_vs(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32>{
 return vec4<f32>(select(-1.,3.,i==1u),select(-1.,3.,i==2u),1.,1.);
}
struct Departed { @location(0) reactive:vec4<f32>,@location(1) composition:f32 }
@fragment fn departed_fs()->Departed { return Departed(temporal_reactive(1.),1.); }
