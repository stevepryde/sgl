// Source completion of a view that defers no dynamic GI sample
// (source_gi.wgsl's counterpart): no pixel is deferred, so nothing calls
// for the light and nothing keeps it.
fn source_deferred_light(id:vec2<u32>,size:vec2<u32>,z:f32,normals:vec4<f32>,material:GBufferMaterial,occlusion:vec4<f32>,anisotropy:vec4<f32>,camera:SourceCamera)->vec4<f32> {
 return vec4(0.,0.,0.,1.);
}
fn source_deferred_keep(p:vec2<i32>,light:vec4<f32>) {}
