// Live grid (D-211). Bias half a cell into the space in front of a
// surface, as in Godot ed1daf0's SDFGI normal_bias (gi.glsl 195).
// A probe miss has no surface, so it samples the unshifted probe.
// Return local irradiance / PI and sky occlusion, faded at the boundary.
fn grid_sample(position:vec3<f32>,geometry_normal:vec3<f32>)->vec4<f32> {
 if frame.grid_cell_size.x==0. { return vec4(0.); }
 let resolution=vec3<f32>(textureDimensions(light_grid,0));
 var cells=(position-frame.grid_origin)/frame.grid_cell_size;
 if dot(geometry_normal,geometry_normal)>0. {
  cells+=normalize(geometry_normal)*.5;
 }
 let share=volume_share(cells,resolution);
 if share<=0. { return vec4(0.); }
 var p=clamp(cells,vec3(.5),resolution-vec3(.5));
 let s=frame.grid_step;
 if s>0. {
  let u=p-vec3(.5);
  let f=fract(u);
  let w=.5*(1.-s);
  var edged=step(vec3(.5),f);
  if w>1e-4 { edged=smoothstep(vec3(.5-w),vec3(.5+w),f); }
  p=floor(u)+mix(f,edged,min(s*4.,1.))+vec3(.5);
 }
 return textureSampleLevel(light_grid,linear_sampler,p/resolution,0.)*share;
}
// The horizon of the former live baseline (D-188). Even a partially
// sky-lit surface keeps full sun once it clears the horizon.
fn grid_sun(position:vec3<f32>,geometry_normal:vec3<f32>)->f32 {
 return smoothstep(0.,.15,1.-grid_sample(position,geometry_normal).a);
}
// One rule for forward surfaces, ray hits and deferred completion. The
// game field supplies a floor under GI, never a second copy of its light.
fn grid_indirect(position:vec3<f32>,geometry_normal:vec3<f32>,normal:vec3<f32>,environment_scale:f32,gi:VolumeLight,bounce:f32)->vec4<f32> {
 let field=grid_sample(position,geometry_normal);
 let sky=1.-field.a;
 let rest=1.-gi.share;
 var light=max(gi.light*bounce,field.rgb)*gi.share;
 if rest>0. {
  light+=(field.rgb+frame_ambient(normal,environment_scale)*sky)*rest;
 }
 return vec4(light,min(gi.sky_visibility,sky)*gi.share+sky*rest);
}
