// The inputs of a program that composes a game's module, beside it. Group
// 2's parameter blocks of a material with a game's shader: this frame's and
// the last submitted frame's (Scene::set_shader_parameters), visible to the
// vertex and fragment stages. Rust layout: shading::bind::group2.
const MATERIAL_HAS_SHADER:bool=true;
@group(2) @binding(20) var<uniform> shader_params:ShaderParams;
@group(2) @binding(21) var<uniform> previous_shader_params:ShaderParams;
// The parameters an evaluation at the last submitted frame (`previous`) or
// this frame takes.
fn material_shader_params(previous:bool)->ShaderParams {
 if previous {
  return previous_shader_params;
 }
 return shader_params;
}
// The shader data of the instance whose object record is at index `object`,
// at the last submitted frame (`previous`) or this frame. Vertex stage only.
fn material_instance(object:u32,previous:bool)->vec4<f32> {
 return raster_data(object,previous);
}
// The fragment a vertex of scene geometry interpolates: shader_inputs_none.wgsl's
// fields, described there, then what a game's functions pass: the material's vertex function's `custom` for
// its surface function (shader_contract.wgsl's MaterialVertex.custom), and
// its instance's shader data, which only the vertex stage reads.
struct Fragment {
 @invariant @builtin(position) clip:vec4<f32>,
 @location(0) world:vec3<f32>,
 @location(1) normal:vec3<f32>,
 @location(2) uv:vec2<f32>,
 @location(3) color:vec4<f32>,
 @location(4) current_clip:vec3<f32>,
 @location(5) previous_clip:vec3<f32>,
 @location(6) @interpolate(flat) source_id:vec2<u32>,
 @location(7) tangent:vec4<f32>,
 @location(8) uv1:vec2<f32>,
 @location(9) custom:vec4<f32>,
 @location(10) @interpolate(flat) instance:vec4<f32>,
}
fn fragment_custom(i:Fragment)->vec4<f32> {
 return i.custom;
}
fn fragment_instance(i:Fragment)->vec4<f32> {
 return i.instance;
}
fn fragment_set_shader_inputs(o:ptr<function,Fragment>,custom:vec4<f32>,instance:vec4<f32>) {
 (*o).custom=custom;
 (*o).instance=instance;
}
