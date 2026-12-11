// The inputs of a program that composes no game shader
// (shader_default.wgsl): a zero parameter block and zero instance data, which
// no binding holds, so its pipelines read neither parameter buffer nor the
// instances' shader data. A program composes it or shader_inputs_bound.wgsl,
// exactly one.
const MATERIAL_HAS_SHADER:bool=false;
// The parameters an evaluation at the last submitted frame (`previous`) or
// this frame takes.
fn material_shader_params(previous:bool)->ShaderParams {
 return ShaderParams(vec4(0.));
}
// The shader data of the instance whose object record is at index `object`,
// at the last submitted frame (`previous`) or this frame.
fn material_instance(object:u32,previous:bool)->vec4<f32> {
 return vec4(0.);
}
// The fragment a vertex of scene geometry interpolates (vertex.wgsl,
// material_shader.wgsl's vertex): its world point, normal, UV and colour;
// its unjittered clip positions this frame and the last submitted one as
// x, y and w, all that motion reads (fragment_velocity); its source
// identity; its lightmap UV and its chart's word in the scene source, zero
// where no baked map reads them (scene_vertex_takes_atlas), whose bounds a
// fragment reads only where the irradiance atlas lights it
// (raster_lightmap_bounds); its tangent; and its second UV set, which only
// the pipelines of a material with a map on it read and write
// (material_uv1_enabled), zero in the others.
// A program without a game's shader carries nothing of one, since a tiling
// GPU stores every varying of every vertex it bins (D-180);
// shader_inputs_bound.wgsl's adds what a game's functions pass.
struct Fragment {
 @invariant @builtin(position) clip:vec4<f32>,
 @location(0) world:vec3<f32>,
 @location(1) normal:vec3<f32>,
 @location(2) uv:vec2<f32>,
 @location(3) color:vec4<f32>,
 @location(4) current_clip:vec3<f32>,
 @location(5) previous_clip:vec3<f32>,
 @location(6) @interpolate(flat) source_id:vec2<u32>,
 @location(7) lightmap_uv:vec2<f32>,
 @location(8) @interpolate(flat) lightmap_chart:u32,
 @location(9) tangent:vec4<f32>,
 @location(10) uv1:vec2<f32>,
}
// What the material's vertex function passed its surface function
// (MaterialVertex.custom) and the fragment's instance shader data: zero, as
// the default provider passes and holds.
fn fragment_custom(i:Fragment)->vec4<f32> {
 return vec4(0.);
}
fn fragment_instance(i:Fragment)->vec4<f32> {
 return vec4(0.);
}
// Sets them on `o`: nothing to carry.
fn fragment_set_shader_inputs(o:ptr<function,Fragment>,custom:vec4<f32>,instance:vec4<f32>) {
}
