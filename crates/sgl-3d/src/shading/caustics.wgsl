// Camera lighting group 3, alongside the optional shadow mask.
@group(3) @binding(13) var<uniform> caustic_basin:WaterProjection;
@group(3) @binding(14) var caustic_light:texture_3d<f32>;

fn water_radiance(index:u32,position:vec3f,radiance:vec3f)->vec3f {
 if index!=caustic_basin.light {
  return radiance;
 }
 let local=position-caustic_basin.origin;
 let uv=local.xz/caustic_basin.extent;
 let depth=-local.y;
 if any(uv<vec2f(0.)) || any(uv>vec2f(1.)) || depth<caustic_basin.depths.x || depth>caustic_basin.depths.y {
  return radiance;
 }
 let fraction=(depth-caustic_basin.depths.x)/(caustic_basin.depths.y-caustic_basin.depths.x);
 let layer=(fraction*f32(caustic_basin.layers-1u)+0.5)/f32(caustic_basin.layers);
 return radiance*textureSampleLevel(caustic_light,linear_sampler,vec3f(uv,layer),0.).rgb;
}
