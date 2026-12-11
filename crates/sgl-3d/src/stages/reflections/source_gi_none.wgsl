// Source completion of a view that defers no dynamic GI sample
// (source_gi.wgsl's counterpart): no pixel is deferred, so nothing calls
// for the light and nothing keeps it.
fn source_deferred_light(world:vec3<f32>,base:vec3<f32>,geometry_normal:vec3<f32>,v:vec3<f32>,material:GBufferMaterial,occlusion:vec4<f32>,aniso:vec4<f32>,environment_scale:f32,camera:SourceCamera)->vec4<f32> {
 return vec4(0.,0.,0.,1.);
}
fn source_deferred_keep(p:vec2<i32>,light:vec4<f32>) {}
