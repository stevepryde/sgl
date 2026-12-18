struct SkyLayerFrame {
 sun_dir:vec3f,
 time:f32,
 phase:f32,
}
@group(1) @binding(0) var<uniform> sgl_layer_frame:SkyLayerFrame;
@group(1) @binding(1) var<uniform> sgl_layer_params:SkyLayerParams;

fn sky_radiance(base:vec3f,direction:vec3f)->vec3f {
 let ctx=SkyLayerContext(direction,sgl_layer_frame.sun_dir,sgl_layer_frame.time,sgl_layer_frame.phase);
 let rgb=sky_layer(base,ctx,sgl_layer_params);
 let finite=(bitcast<vec3u>(rgb)&vec3u(0x7f800000u))!=vec3u(0x7f800000u);
 return clamp(select(vec3f(0.),rgb,finite),vec3f(0.),vec3f(SCENE_COLOR_MAX));
}
