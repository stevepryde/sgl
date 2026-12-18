@group(0) @binding(0) var sgl_bake_target:texture_storage_2d<rgba16float,write>;
@group(0) @binding(1) var<uniform> sgl_bake_context:RayEmissionContext;
@group(0) @binding(2) var<uniform> sgl_bake_params:RayEmissionParams;

@compute @workgroup_size(8,8)
fn sgl_bake(@builtin(global_invocation_id) id:vec3u) {
 let extent=textureDimensions(sgl_bake_target);
 if any(id.xy>=extent) {
  return;
 }
 let uv=(vec2f(id.xy)+0.5)/vec2f(extent);
 let rgb=ray_emission(uv,sgl_bake_context,sgl_bake_params);
 let finite=(bitcast<vec3u>(rgb)&vec3u(0x7f800000u))!=vec3u(0x7f800000u);
 textureStore(sgl_bake_target,id.xy,vec4f(clamp(select(vec3f(0.),rgb,finite),vec3f(0.),vec3f(65504.)),1.));
}
