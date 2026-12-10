// Shared baked-lighting diagnostic switch and Valve's ambient cube blending,
// decoupled from `static_lightmap` and `static_irradiance_atlas` bindings so
// both `baked_lighting.wgsl` and `irradiance_volume.wgsl` (including deferred
// GI in `stages/reflections/source_gi.wgsl`) share one owner.
override baked_lighting_enabled:bool=true;
// Valve's ambient cube (Mitchell, "Shading in Valve's Source Engine",
// SIGGRAPH 2006, slide 28): `x`, `y` and `z` are the faces `normal` points
// to along each axis, the positive face where its component is at least 0,
// weighted by its squared components. A moving instance's cube and the
// irradiance volume's cells (irradiance_volume.wgsl) blend through it.
fn ambient_cube_blend(x:vec4<f32>,y:vec4<f32>,z:vec4<f32>,normal:vec3<f32>)->vec4<f32> {
 let n=normalize(normal);
 let weights=n*n;
 return x*weights.x+y*weights.y+z*weights.z;
}
// A cube of six faces in the order +X, -X, +Y, -Y, +Z, -Z.
fn ambient_cube_irradiance(cube:array<vec4<f32>,6>,normal:vec3<f32>)->vec3<f32> {
 let x=cube[select(1u,0u,normal.x>=0.)];
 let y=cube[select(3u,2u,normal.y>=0.)];
 let z=cube[select(5u,4u,normal.z>=0.)];
 return ambient_cube_blend(x,y,z,normal).rgb;
}
