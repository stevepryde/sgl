fn dynamic_gi_irradiance_sky(position:vec3<f32>,geometry_normal:vec3<f32>,normal:vec3<f32>,sky_direction:vec3<f32>,sky_alpha:f32,view:vec3<f32>,viewer:f32,probe_hit:bool,moving:bool)->VolumeLight {
 return VolumeLight(vec3(0.),1.,0.);
}
fn dynamic_gi_irradiance(position:vec3<f32>,geometry_normal:vec3<f32>,normal:vec3<f32>,view:vec3<f32>,viewer:f32,probe_hit:bool,moving:bool)->VolumeLight {
 return VolumeLight(vec3(0.),1.,0.);
}
