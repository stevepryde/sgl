// Only transport crosses the half-resolution boundary. The receiver's
// environment scale and local illumination belong to its own pixel.
struct GiTransport {
 bounce:vec4<f32>,
 visibility:f32,
}
fn gi_coverage(p:vec3<f32>)->f32{
 let g=frame.dynamic_gi;
 if g.count==0u { return 0.; }
 return voxel_share(g,voxel_radius(g,p),g.cascades[g.count-1u].cell);
}
fn gi_sky_active()->bool{
 return (frame.flags&(FRAME_SKY_ENVIRONMENT|FRAME_AMBIENT_FLOOR))!=0u;
}
fn gi_transport_sky(p:vec3<f32>,geometry:vec3<f32>,normal:vec3<f32>,sky:vec4<f32>,trace_sky:bool)->GiTransport{
 if gi_coverage(p)==0. { return GiTransport(vec4(0.),1.); }
 let g=frame.dynamic_gi;
 let v=voxel_diffuse(dynamic_gi_atlas,linear_sampler,g,p,normal,geometry);
 if !trace_sky { return GiTransport(v,1.); }
 return GiTransport(v,voxel_sky(dynamic_gi_atlas,linear_sampler,g,p,geometry,sky));
}
fn gi_transport(p:vec3<f32>,geometry:vec3<f32>,normal:vec3<f32>,sky:vec4<f32>)->GiTransport{
 return gi_transport_sky(p,geometry,normal,sky,gi_sky_active());
}
fn gi_receiver(p:vec3<f32>,normal:vec3<f32>,scale:f32,sky_gate:f32,t:GiTransport)->VolumeLight{
 let escaped=gi_ambient(normal,scale)*(1.-saturate(t.bounce.a))*sky_gate;
 return VolumeLight(t.bounce.rgb+escaped,t.visibility,gi_coverage(p));
}
fn dynamic_gi_irradiance_sky(p:vec3<f32>,geometry:vec3<f32>,normal:vec3<f32>,sky:vec4<f32>,scale:f32,sky_gate:f32)->VolumeLight{
 return gi_receiver(p,normal,scale,sky_gate,gi_transport(p,geometry,normal,sky));
}
