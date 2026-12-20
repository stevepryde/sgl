// SPDX-License-Identifier: MIT OR Apache-2.0
struct Frame {
 eye:vec4f, right:vec4f, up:vec4f, fwd:vec4f, viewport:vec4f,
 // pass number, reflection height, second mirror, scene clock is in eye.w
 mode:vec4f, shadow:array<vec4f,4>, probe:vec4f
}
struct Lamp { pos:vec4f, energy:vec4f, shape:vec4f }
struct Emitter {pos:vec4f, color:vec4f}
@group(0) @binding(0) var<uniform> cam:Frame;
@group(0) @binding(1) var linear:sampler;
@group(0) @binding(2) var shadow_map:texture_depth_2d_array;
@group(0) @binding(3) var cmp:sampler_comparison;
@group(0) @binding(4) var<storage,read> lamps:array<Lamp>;
@group(0) @binding(5) var probes:texture_2d<f32>;
@group(0) @binding(6) var planar:texture_2d<f32>;
@group(0) @binding(7) var secondary:texture_2d<f32>;
@group(0) @binding(8) var scene:texture_2d<f32>;
@group(0) @binding(9) var coast:texture_2d<f32>;
@group(0) @binding(10) var flux:texture_2d_array<f32>;
@group(0) @binding(11) var<storage,read> emitters:array<Emitter>;
@group(0) @binding(12) var<storage,read> sprites:array<array<vec4f,3>>;
@group(0) @binding(13) var mist:texture_2d<f32>;
const PI=3.14159265;
// Four fixed cascades. The first covering cascade contributes 32 taps at most.
const CASCADES=4u;
const RSM_TAPS=32;
struct Screen {@builtin(position) pos:vec4f,@location(0) uv:vec2f}
@vertex fn screen(@builtin(vertex_index) i:u32)->Screen{
 let uv=vec2f(f32((i<<1u)&2u),f32(i&2u));
 return Screen(vec4f(uv*vec2f(2,-2)+vec2f(-1,1),1.,1.),uv);
}
fn project(p:vec3f)->vec4f{
 let v=p-cam.eye.xyz;
 let z=dot(v,cam.fwd.xyz);
 return vec4f(dot(v,cam.right.xyz)*cam.right.w,dot(v,cam.up.xyz)*cam.up.w,z-cam.fwd.w,z);
}
fn direction(uv:vec2f)->vec3f{
 let q=(uv*2.-1.)/vec2f(cam.right.w,-cam.up.w);
 return cam.fwd.xyz+q.x*cam.right.xyz+q.y*cam.up.xyz;
}
fn shadow_pos(p:vec3f,i:u32)->vec4f{
 if i==4u{
  let v=p-spot;
  let z=dot(v,axis);
  return vec4f(dot(v,side)/.33,dot(v,vertical)/.33,z-.1,z);
 }
 let h=cam.shadow[i];
 let v=p-h.xyz;
 return vec4f(dot(v,sx)/h.w,dot(v,sy)/h.w,.5-dot(v,sun)/360.,1.);
}
fn pcf(c:vec4f,i:u32,r:f32)->f32{
 let uv=c.xy/c.w*vec2f(.5,-.5)+.5;
 let depth=c.z/c.w;
 let a=vec2f(.37,.93)*r/f32(SHADOW_SIZE);
 let b=vec2f(a.y,-a.x);
 return .25*(textureSampleCompareLevel(shadow_map,cmp,uv+a,i,depth)
  +textureSampleCompareLevel(shadow_map,cmp,uv-a,i,depth)
  +textureSampleCompareLevel(shadow_map,cmp,uv+b,i,depth)
  +textureSampleCompareLevel(shadow_map,cmp,uv-b,i,depth));
}
fn visibility(p:vec3f,n:vec3f,d:f32)->f32{
 if d>146. {return 1.;}
 for(var i=0u;i<CASCADES;i++){
  let h=cam.shadow[i].w;
  let c=shadow_pos(p+(n*1.3+sun*.6)*h/(.5*f32(SHADOW_SIZE)),i);
  let edge=max(abs(c.x),abs(c.y));
  if edge<.997{
   let a=pcf(c,i,1.22);
   if edge<.87 {return a;}
   var b=1.;
   if i<3u {b=pcf(shadow_pos(p+(n*1.3+sun*.6)*cam.shadow[i+1u].w/(.5*f32(SHADOW_SIZE)),i+1u),i+1u,1.);}
   return mix(a,b,smoothstep(.87,.997,edge));
  }
 }
 return 1.;
}
fn fog(rgb:vec3f,d:f32,ray:vec3f)->vec3f{
 let forward=pow(max(0.,dot(ray,sun)),5.);
 let haze=vec3f(.43,.57,.70)+vec3f(1.,.71,.38)*forward*1.2;
 let air=exp(-.00165*d*exp(-.064*max(-1.,cam.eye.y+ray.y*d*.4-1.)));
 let far=.51*(1.-exp(-.0032*max(0.,d-29.)));
 return mix(mix(rgb,haze,1.-air),vec3f(.28,.433,.59),far);
}
fn sky_color(ray:vec3f)->vec3f{
 let mu=max(0.,dot(ray,sun));
 let air=1./max(.07,ray.y+.075);
 let tr=exp(-vec3f(.095,.175,.32)*air);
 let rayleigh=(1.-tr)*vec3f(.69,.95,1.4)*(.75+.35*mu*mu);
 let mie=.034*(1.-.82*.82)/pow(1.+.82*.82-1.64*mu,1.5);
 let disc=select(3.,180.,cam.mode.x==7.)*smoothstep(.999975,.999997,mu);
 let color=rayleigh+vec3f(1.,.81,.5)*(mie*air+disc)*tr;
 return sky_layer(mix(vec3f(.88,.96,1.),color,smoothstep(-.02,.15,ray.y)),ray);
}
@fragment fn sky(s:Screen)->@location(0) vec4f{
 return vec4f(sky_color(normalize(direction(s.uv))),3000.);
}

// Each slice occupies 32 rows. Gather sun-facing surface samples in light
// space, rejecting distant hits using their measured depth.
@fragment fn irradiance(s:Screen)->@location(0) vec4f{
 let cell=vec3f(floor(s.pos.x),floor(s.pos.y/32.),floor(s.pos.y)%32.);
 let p=cam.probe.xyz+cell*cam.probe.w;
 var energy=vec3f(0.);
 for(var i=0u;i<CASCADES;i++){
  let c=shadow_pos(p,i);
  if max(abs(c.x),abs(c.y))>.91 {continue;}
  for(var j=0;j<RSM_TAPS;j++){
   let a=f32(j)*2.39996;
   let r=.35+.135*f32(j);
   let xy=c.xy+vec2f(cos(a),sin(a))*r/cam.shadow[i].w;
   let q=vec2i((xy*vec2f(.5,-.5)+.5)*f32(SHADOW_SIZE));
   if all(q>=vec2i(0)) && all(q<vec2i(i32(SHADOW_SIZE))){
    let dz=(textureLoad(shadow_map,q,i,0)-c.z)*360.;
    energy+=textureLoad(flux,q,i,0).rgb*(1./(1.+.27*dz*dz+.12*r*r));
   }
  }
  break;
 }
 energy*=solar*.025;
 for(var j=0u;j<min(MAX_EMITTERS,EMITTER_COUNT);j++){
  let e=emitters[j];
  let v=p-e.pos.xyz;let d2=dot(v,v);
  if d2<9. {energy+=e.color.rgb*e.pos.w*pulse(e)*max(0.,1.-d2/9.)/(.32+d2);}
 }
 return vec4f(energy+extra_irradiance(p),1.);
}
fn indirect(p:vec3f)->vec3f{
 let v=(p-cam.probe.xyz)/cam.probe.w;
 let q=clamp(v,vec3f(0.),vec3f(31.,10.99,31.));
 let uv=(q.xz+.5+vec2f(0.,floor(q.y)*32.))/vec2f(32,384);
 let a=textureSampleLevel(probes,linear,uv,0.).rgb;
 let b=textureSampleLevel(probes,linear,uv+vec2f(0.,1./12.),0.).rgb;
 return mix(a,b,fract(q.y))*(1.-smoothstep(0.,3.,length(q-v)));
}
