// The frame's environment: its panorama and prefiltered PMREM atlas. Programs
// bind them through bind_lit or bind_unlit.
fn panorama_uv(direction:vec3<f32>,rotation:f32)->vec2<f32> {
 // Inverse scene rotation, matching Three.js background/environmentRotation.
 let c=cos(rotation);
 let s=sin(rotation);
 let d=vec3(c*direction.x-s*direction.z,direction.y,s*direction.x+c*direction.z);
 return vec2(atan2(d.z,d.x)/6.2831853+0.5,acos(clamp(d.y,-1.,1.))/3.14159265);
}
fn sample_environment(direction:vec3<f32>,roughness:f32)->vec3<f32> {
 let d=pmrem_direction(direction,frame.diffuse_environment_yaw);
 return pmrem_sample(environment_map,environment_sampler,d,roughness)*frame.diffuse_environment_intensity;
}
fn diffuse_environment(normal:vec3<f32>)->vec3<f32> {
 // Procedural axes arrive with w=1 when the sky table is current.
 // Prepared maps keep sampling their full diffuse PMREM outside GI.
 if frame.diffuse_sky[0].w!=0. { return projected_sky(normal); }
 return sample_environment(normal,1.);
}
// The frame's ambient along `normal` as irradiance / PI: the environment's
// diffuse light, scaled by the receiver's `environment_scale`, and the
// hemisphere fill, which a receiver takes in the share the volumes leave it
// (surface_irradiance; source completion's deferred dynamic GI light).
fn frame_ambient(normal:vec3<f32>,environment_scale:f32)->vec3<f32> {
 return diffuse_environment(normal)*environment_scale+pbr_hemisphere(normal,frame.hemisphere_sky_color,frame.hemisphere_ground_color,frame.hemisphere_intensity)/3.14159265359;
}
// Viewer-distance-attenuated ambient fill for sky-occluded interiors
// (FrameInput::ambient_floor, D-190), in irradiance / PI: sky/ground
// hemisphere fill weighted by saturate(1 - sky_visibility) and attenuated
// smoothly from 1 at and within near_distance down to far_scale at and beyond
// far_distance. Camera views only; callers exclude probe hits and static
// reflection probe captures.
fn frame_ambient_floor(position:vec3<f32>,eye:vec3<f32>,normal:vec3<f32>,sky_visibility:f32)->vec3<f32> {
 if (frame.flags&FRAME_AMBIENT_FLOOR)==0u {
  return vec3(0.);
 }
 let occluded=saturate(1.-sky_visibility);
 if occluded<=0. {
  return vec3(0.);
 }
 let d=distance(position,eye);
 var reach=frame.ambient_floor_far_scale;
 if d<=frame.ambient_floor_near {
  reach=1.;
 } else if d<frame.ambient_floor_far {
  reach=mix(1.,frame.ambient_floor_far_scale,smoothstep(frame.ambient_floor_near,frame.ambient_floor_far,d));
 }
 return pbr_hemisphere(normal,frame.ambient_floor_sky,frame.ambient_floor_ground,occluded*reach);
}

// Six cosine-weighted axes. Static maps already supply a diffuse PMREM.
// A missing environment binds black. Hemisphere fill is irradiance.
fn projected_sky(n:vec3<f32>)->vec3<f32>{
 let w=n*n;
 let faces=vec3(0u,2u,4u)+select(vec3(0u),vec3(1u),n<vec3(0.));
 return (w.x*frame.diffuse_sky[faces.x].rgb+w.y*frame.diffuse_sky[faces.y].rgb+w.z*frame.diffuse_sky[faces.z].rgb)*frame.diffuse_environment_intensity;
}
fn gi_ambient(n:vec3<f32>,scale:f32)->vec3<f32>{
 return scale*projected_sky(n)+pbr_hemisphere(n,frame.hemisphere_sky_color,frame.hemisphere_ground_color,frame.hemisphere_intensity)/3.14159265359;
}
