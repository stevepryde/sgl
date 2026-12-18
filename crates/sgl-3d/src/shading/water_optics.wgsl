struct Basin {
 low:vec3f,
 ior:f32,
 high:vec3f,
 side:u32,
 extinction:vec3f,
 sky_affect:f32,
 scatter:vec3f,
 flags:u32,
 bound:f32,
 spacing:f32,
 grid_origin:vec2f,
}
const CLEAR_AIR=vec4f(0.,0.,0.,1.);
fn air_to(uv:vec2f,depth:f32,sky_hit:bool)->vec4f {
 if (frame.flags&FRAME_FOG)==0u || depth<=0. {return CLEAR_AIR;}
 if sky_hit {
  return textureSampleLevel(fog_volume,fog_sampler,fog_sky_coordinate(uv,frame.fog),0.);
 }
 return fog_volume_sample(fog_volume,fog_sampler,uv,depth,frame.fog);
}
// Remove the cumulative prefix before applying the sky share to the
// remaining interval. Mixing the prefix first changes the denominator.
fn air_segment(uv:vec2f,start_depth:f32,stop_depth:f32,sky_hit:bool)->vec4f {
 if start_depth>=stop_depth || (frame.flags&FRAME_FOG)==0u {return CLEAR_AIR;}
 if sky_hit && start_depth>=fog_layout_length(frame.fog) {return CLEAR_AIR;}
 // Both air intervals take the sky share. Only the final interval
 // reaches the sky slice, the foreground ends at the basin.
 let end=air_to(uv,stop_depth,sky_hit && stop_depth==SCENE_DEPTH_FAR);
 let begin=air_to(uv,start_depth,false);
 if begin.a<=0. {return CLEAR_AIR;}
 let segment=clamp((end-begin*vec4f(1.,1.,1.,0.))/begin.a,vec4f(0.),vec4f(vec3f(SCENE_COLOR_MAX),1.));
 return mix(CLEAR_AIR,segment,select(1.,basin.sky_affect,sky_hit));
}
fn through_water(color:vec3f,alpha:vec3f,distance:f32)->vec3f {
 return mix(basin.scatter*alpha,color,volumeAttenuation(distance,basin.extinction));
}
