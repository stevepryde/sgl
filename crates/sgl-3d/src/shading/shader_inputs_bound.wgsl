// The inputs of a program that composes a game's module, beside it. Group
// 2's parameter blocks of a material with a game's shader: this frame's and
// the last submitted frame's (Scene::set_shader_parameters), visible to the
// vertex and fragment stages. Rust layout: shading::bind::group2.
const MATERIAL_HAS_SHADER:bool=true;
@group(2) @binding(20) var<uniform> shader_params:ShaderParams;
@group(2) @binding(21) var<uniform> previous_shader_params:ShaderParams;
// Group 1's instance shader data (Scene::set_instance_shader_data), beside
// the object records and not in them, so that a program without a game's
// shader reads records of the size it always did: each instance's this
// frame at twice its record's index and the last submitted frame's after
// it. Visible to the vertex stage alone, which passes a fragment its
// instance's (fragment_instance), so the fragment stage's storage buffers
// stay at S3D-1's floor. Rust layout: shading::bind::scene.
@group(1) @binding(3) var<storage,read> object_shader_data:array<vec4<f32>>;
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
 return object_shader_data[2u*object+select(0u,1u,previous)];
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
 @location(7) lightmap_uv:vec2<f32>,
 @location(8) @interpolate(flat) lightmap_chart:u32,
 @location(9) tangent:vec4<f32>,
 @location(10) uv1:vec2<f32>,
 @location(11) custom:vec4<f32>,
 @location(12) @interpolate(flat) instance:vec4<f32>,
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
