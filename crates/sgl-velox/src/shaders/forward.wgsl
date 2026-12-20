// SPDX-License-Identifier: MIT OR Apache-2.0
@group(1) @binding(0) var<uniform> mat:vec4f;
@group(1) @binding(1) var albedo:texture_2d<f32>;
@group(1) @binding(2) var repeat_map:sampler;
@group(1) @binding(3) var bump:texture_2d<f32>;
@group(1) @binding(4) var orm:texture_2d<f32>;
struct SurfaceContext {
 position:vec3f,geometry_normal:vec3f,view:vec3f,color:vec4f,uv:vec2f,instance:vec4f,
 time:f32,view_depth:f32,world_pixel_size:f32,position_dx:vec3f,position_dy:vec3f
}
struct MaterialSurface {
 base_color:vec4f, normal:vec3f, emission:vec3f, roughness:f32, occlusion:f32,
 specular:f32, ior:f32, clearcoat:f32,coat_roughness:f32
}
override alpha_blend:bool=false;
struct Vertex {
 @location(0) p:vec3f,@location(1) n:vec3f,@location(2) uv:vec2f,
 @location(3) tangent:vec4f,@location(4) color:vec4f,
 @location(5) x:vec4f,@location(6) y:vec4f,@location(7) z:vec4f,
 @location(8) w:vec4f,@location(9) tint:vec4f
}
struct Vary {
 @builtin(position) clip:vec4f,@location(0) p:vec3f,@location(1) n:vec3f,
 @location(2) uv:vec2f,@location(3) tangent:vec4f,@location(4) color:vec4f,
 @location(5) tint:vec4f
}
@vertex fn vs(v:Vertex)->Vary{
 let rot=mat3x3f(v.x.xyz,v.y.xyz,v.z.xyz);
 var p=displace(v);
 p=rot*p+v.w.xyz;
 let scale2=vec3f(dot(v.x,v.x),dot(v.y,v.y),dot(v.z,v.z));
 // A reflection reverses the cross product used to recover the bitangent.
 let handedness=select(v.tangent.w,-v.tangent.w,determinant(rot)<0.);
 return Vary(project(p),p,normalize(rot*(v.n/scale2)),v.uv,vec4f(rot*v.tangent.xyz,handedness),v.color,v.tint);
}
struct Caster {@builtin(position) clip:vec4f,@location(0) uv:vec2f,@location(1) color:vec3f}
@vertex fn caster(v:Vertex)->Caster{
 let p=mat4x4f(v.x,v.y,v.z,v.w)*vec4f(v.p,1.);
 return Caster(shadow_pos(p.xyz,u32(cam.mode.x)),v.uv,v.color.rgb*v.tint.rgb);
}
@fragment fn shadow(v:Caster)->@location(0) vec4f{
 let c=textureSample(albedo,repeat_map,v.uv);
 if c.a<mat.y {discard;}
 return vec4f(c.rgb*v.color,1.);
}
fn surface(v:Vary,view:vec3f,d:f32)->MaterialSurface{
 let c=textureSample(albedo,repeat_map,v.uv);
 let packed=textureSample(orm,repeat_map,v.uv);
 let m=textureSample(bump,repeat_map,v.uv).xyz*2.-1.;
 let x=dpdx(v.p);let y=dpdy(v.p);
 if c.a<mat.y {discard;}
 let n=normalize(v.n)*select(-1.,1.,dot(view,v.n)>=0.);
 let tangent=v.tangent.xyz-n*dot(n,v.tangent.xyz);
 let b=tangent*inverseSqrt(max(1e-8,dot(tangent,tangent)));
 let mapped=normalize(n*max(.08,m.z)+b*m.x+cross(n,b)*v.tangent.w*m.y);
 let ctx=SurfaceContext(v.p,n,view,v.color,v.uv,v.tint,cam.eye.w,d,max(length(x),length(y)),x,y);
 var s=MaterialSurface(c*v.color,mapped,vec3f(0.),packed.g,packed.r,.48,1.51,0.,.24);
 return finish_surface(s,ctx);
}
fn specular(n:vec3f,v:vec3f,l:vec3f,r:f32,f:f32)->f32{
 let hv=l+v;
 let h=hv*inverseSqrt(max(1e-8,dot(hv,hv)));
 let nh=saturate(dot(n,h));let nl=saturate(dot(n,l));let nv=max(.03,dot(n,v));
 let a=max(.007,r*r);
 let a2=a*a;let den=nh*nh*(a2-1.)+1.;
 let fresnel=f+(1.-f)*pow(1.-saturate(dot(v,h)),5.);
 let g=2.*(nl*mix(nv,1.,a)+nv*mix(nl,1.,a));
 return min(6.,nl*a2*fresnel/(PI*den*den*max(.001,g)));
}
fn lighting(s:MaterialSurface,p:vec3f,view:vec3f,d:f32)->vec3f{
 let n=s.normal;
 let base=s.base_color.rgb;
 let hemi=mix(vec3f(.21,.32,.29),vec3f(.51,.74,1.),n.y*.5+.5)*1.07;
 let gi=indirect(p+n*.28);
 let ambient=(hemi*.89+gi)*s.occlusion*ambient_scale(p);
 let vis=visibility(p,n,d);
 let nl=dot(n,sun);
 let trans=transmission();
 let f=(s.ior-1.)/(s.ior+1.);
 let rough=max(.075,s.roughness);
 var diff=ambient+solar*vis*(saturate(nl)+trans*saturate(-nl));
 var gloss=solar*vis*(specular(n,view,sun,rough,f*f)*s.specular+s.clearcoat*specular(n,view,sun,s.coat_roughness,.04));
 for(var j=0u;j<min(MAX_LIGHTS,LIGHT_COUNT);j++){
  let lamp=lamps[j];let delta=lamp.pos.xyz-p;let r2=dot(delta,delta);
  let x=r2/(lamp.pos.w*lamp.pos.w);
  if x>=1.{continue;}
  // Keep the zero-distance case finite without changing which fragments
  // enter the lighting branch at the edge of a light volume.
  let l=delta*inverseSqrt(max(r2,1e-16));
  let power=lamp.energy.rgb*(lamp.energy.w*(1.-x*x)*(1.-x*x)/(r2+lamp.shape.x*lamp.shape.x));
  diff+=power*(saturate(dot(n,l))+trans*saturate(-dot(n,l)))*.72;
  if lamp.shape.y>0.{
   let blur=lamp.shape.x*inverseSqrt(r2+.01);
   gloss+=power*.42*lamp.shape.y*s.specular*specular(n,view,l,min(1.,sqrt(rough*rough+blur)),f*f);
  }
 }
 let delta=spot-p;
 let r=length(delta);
 if HAS_SPOT && r<spot_range && r>0. {
  let l=normalize(delta);
  let cone=smoothstep(cos(.31),cos(.10),dot(-l,axis));
  if cone>0.{
   let lit=pcf(shadow_pos(p+n*.006+l*.004,4u),4u,2.);
   let power=spot_color*(spot_power*cone*lit*pow(1.-pow(r/spot_range,4.),2.)/(r*r+.0072));
   diff+=power*(saturate(dot(n,l))+trans*saturate(-dot(n,l)))*.72;
   gloss+=power*s.specular*specular(n,view,l,max(.16,rough),f*f);
  }
 }
 var rgb=base*diff/PI+gloss+s.emission;
 return finish_light(rgb,s,p,view,rough);
}
@fragment fn reflected(v:Vary)->@location(0) vec4f{
 if v.p.y<cam.mode.y-.055 || (cam.mode.x==6. && mirrored_surface()){discard;}
 let view=normalize(cam.eye.xyz-v.p);
 let d=distance(cam.eye.xyz,v.p);
 let s=surface(v,view,d);
 return vec4f(fog(lighting(s,v.p,view,d),d,-view),select(1.,s.base_color.a,alpha_blend));
}
@fragment fn forward(v:Vary)->@location(0) vec4f{
 let view=normalize(cam.eye.xyz-v.p);
 let d=distance(cam.eye.xyz,v.p);
 let s=surface(v,view,d);
 var rgb=lighting(s,v.p,view,d);
 if HAS_WATER && mirrored_surface() {

  let uv=v.clip.xy*cam.viewport.zw;
  let bend=vec2f(s.normal.x,-s.normal.z)*.47;
  let plane=cam.mode.z;
  let shift=(plane-v.p.y)*2.*cam.up.w/max(1.,d+3.);
  let q=uv+bend+vec2f(0.,clamp(shift*.5,-.08,.08));
  let a=textureSampleLevel(secondary,linear,q,0.).rgb;
  let b=textureSampleLevel(planar,linear,q,0.).rgb;
  let pond=1.-smoothstep(.036,.2,s.roughness);
  let fres=.048+.92*pow(1.-saturate(dot(view,s.normal)),5.);
  let shine=mix(b,a,cam.mode.w);
  rgb+=shine*(fres+.068)*pond*1.13;
 }
 let depth=clamp(dot(v.p-cam.eye.xyz,cam.fwd.xyz),cam.fwd.w,3000.);
 return vec4f(fog(rgb,d,-view),select(depth,s.base_color.a,alpha_blend));
}
