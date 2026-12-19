// An instance's material override (Scene::set_instance_material_override;
// the architecture's Scene records): what
// its object record holds of it, for every reader of a material's base
// colour, coverage and emission, raster and ray alike, so the camera, the
// casters and the rays draw one instance one way. A record without the
// override bit reads as no override whatever its fields hold, so a zeroed
// record is a plain instance's. Reads the object records.
// The factor of the base colour and alpha of every mesh instance `object`
// draws: one without an override.
fn object_override_tint(object:u32)->vec4<f32> {
 return select(vec4(1.),raster_object(object).override_tint,(raster_object(object).flags&OBJECT_HAS_OVERRIDE)!=0u);
}
// The light added to what every mesh instance `object` draws emits: none
// without an override.
fn object_override_emission(object:u32)->vec3<f32> {
 return select(vec3(0.),raster_object(object).override_emission,(raster_object(object).flags&OBJECT_HAS_OVERRIDE)!=0u);
}
// Whether instance `object`'s override fades it: its meshes whose material
// is opaque are drawn blended, by their alpha (material_blends).
fn object_override_blends(object:u32)->bool {
 return (raster_object(object).flags&OBJECT_OVERRIDE_BLENDED)!=0u;
}
