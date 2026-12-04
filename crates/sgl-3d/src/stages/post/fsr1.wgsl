// AMD FidelityFX SDK 1.1.4, revision c6efa6bf7f2027b3ec94f28578bb5965eabb9e55.
// Port of gpu/fsr1/ffx_fsr1.h: fsrEasuSetFloat, fsrEasuTapFloat,
// ffxFsrEasuFloat and FsrRcasF. Copyright (C) 2024 Advanced Micro Devices, Inc.
// MIT, see ../../LICENSE-amd-fidelityfx.txt. Godot b130438's
// effects/fsr_upscale.glsl supplies the reference EASU -> RCAS schedule.
// Portable f32 fragment passes, no optional device features. Explicit
// clamped loads replace gathers. AMD's bit reciprocal approximations
// are retained; a zero gradient remains finite. EASU (fsr1_easu_at) returns
// gamma 2 as AMD requires perceptual colour; RCAS takes gamma-2 taps. Post's
// final pass (tone_map.wgsl) decodes EASU's colour where nothing sharpens
// it, and else loads, sharpens and decodes the gamma-2 image EASU wrote.
// Each fragment reads the scene's size once (`last`), not once a tap.
// ffx_core_gpu_common.h scalar approximation helpers, kept bit-for-bit.
fn fsr1_rcp(value:f32)->f32 {
 return bitcast<f32>(0x7ef07ebbu-bitcast<u32>(value));
}
fn fsr1_rcp_medium(value:f32)->f32 {
 let b=bitcast<f32>(0x7ef19fffu-bitcast<u32>(value));
 return b*(-b*value+2.);
}
fn fsr1_rsqrt(value:f32)->f32 {
 return bitcast<f32>(0x5f347d74u-(bitcast<u32>(value)>>1u));
}
// The scene's last texel, which loads clamp to.
fn fsr1_last()->vec2<i32> {
 return vec2<i32>(textureDimensions(scene))-vec2(1);
}
fn fsr1_load_linear(p:vec2<i32>,last:vec2<i32>)->vec3<f32> {
 return textureLoad(scene,clamp(p,vec2(0),last),0).rgb;
}
// Linear 0..1 colour in FSR1's gamma-2 form.
fn fsr1_encode(c:vec3<f32>)->vec3<f32> {
 return sqrt(clamp(c,vec3(0.),vec3(1.)));
}
fn fsr1_load(p:vec2<i32>,last:vec2<i32>)->vec3<f32> {
 return fsr1_encode(fsr1_load_linear(p,last));
}
fn fsr1_luma(c:vec3<f32>)->f32 {
 return c.b*.5+(c.r*.5+c.g);
}
// fsrEasuSetFloat, bilinear weight supplied by the caller.
fn fsr1_edge(w:f32,a:f32,b:f32,c:f32,d:f32,e:f32)->vec3<f32> {
 let dir=vec2(d-b,e-a);
 let magnitude=max(vec2(abs(d-c),abs(e-c)),vec2(abs(c-b),abs(c-a)));
 let len=clamp(abs(dir)*vec2(fsr1_rcp(magnitude.x),fsr1_rcp(magnitude.y)),vec2(0.),vec2(1.));
 return vec3(dir*w,dot(len,len)*w);
}
// fsrEasuTapFloat. RGB weighted colour and weight are accumulated together.
fn fsr1_tap(off:vec2<f32>,dir:vec2<f32>,len:vec2<f32>,lob:f32,clp:f32,c:vec3<f32>)->vec4<f32> {
 let v=vec2(dot(off,dir),dot(off,vec2(-dir.y,dir.x)))*len;
 let d2=min(dot(v,v),clp);
 let weight_b=(2./5.)*d2-1.;
 let weight_a=lob*d2-1.;
 let weight=((25./16.)*weight_b*weight_b-(25./16.-1.))*weight_a*weight_a;
 return vec4(c*weight,weight);
}
// EASU's gamma-2 colour at `uv`, an output pixel's centre over the output
// size. FsrEasuCon for a whole input texture.
fn fsr1_easu_at(uv:vec2<f32>)->vec3<f32> {
 let size=vec2<i32>(textureDimensions(scene));
 let last=size-vec2(1);
 let position=uv*vec2<f32>(size)-.5;
 let fp=vec2<i32>(floor(position));
 let pp=fract(position);
 let b=fsr1_load(fp+vec2(0,-1),last);
 let bL=fsr1_luma(b);
 let c=fsr1_load(fp+vec2(1,-1),last);
 let cL=fsr1_luma(c);
 let i=fsr1_load(fp+vec2(-1,1),last);
 let iL=fsr1_luma(i);
 let j=fsr1_load(fp+vec2(0,1),last);
 let jL=fsr1_luma(j);
 let f=fsr1_load(fp+vec2(0,0),last);
 let fL=fsr1_luma(f);
 let e=fsr1_load(fp+vec2(-1,0),last);
 let eL=fsr1_luma(e);
 let k=fsr1_load(fp+vec2(1,1),last);
 let kL=fsr1_luma(k);
 let l=fsr1_load(fp+vec2(2,1),last);
 let lL=fsr1_luma(l);
 let h=fsr1_load(fp+vec2(2,0),last);
 let hL=fsr1_luma(h);
 let g=fsr1_load(fp+vec2(1,0),last);
 let gL=fsr1_luma(g);
 let o=fsr1_load(fp+vec2(1,2),last);
 let oL=fsr1_luma(o);
 let n=fsr1_load(fp+vec2(0,2),last);
 let nL=fsr1_luma(n);
 let edge=fsr1_edge((1.-pp.x)*(1.-pp.y),bL,eL,fL,gL,jL)
          +fsr1_edge(pp.x*(1.-pp.y),cL,fL,gL,hL,kL)
          +fsr1_edge((1.-pp.x)*pp.y,fL,iL,jL,kL,nL)
          +fsr1_edge(pp.x*pp.y,gL,jL,kL,lL,oL);
 var dir=edge.xy;
 let dir_r=dot(dir,dir);
 if dir_r<1./32768. {
  dir=vec2(1.,dir.y);
 } else {
  dir*=fsr1_rsqrt(dir_r);
 }
 let len=(edge.z*.5)*(edge.z*.5);
 let stretch=dot(dir,dir)*fsr1_rcp(max(abs(dir.x),abs(dir.y)));
 let len2=vec2(1.+(stretch-1.)*len,1.-.5*len);
 let lob=.5+((1./4.-.04)-.5)*len;
 let clp=fsr1_rcp(lob);
 let min4=min(min(f,g),min(j,k));
 let max4=max(max(f,g),max(j,k));
 var accumulated=vec4(0.);
 accumulated+=fsr1_tap(vec2(0.,-1.)-pp,dir,len2,lob,clp,b);
 accumulated+=fsr1_tap(vec2(1.,-1.)-pp,dir,len2,lob,clp,c);
 accumulated+=fsr1_tap(vec2(-1.,1.)-pp,dir,len2,lob,clp,i);
 accumulated+=fsr1_tap(vec2(0.,1.)-pp,dir,len2,lob,clp,j);
 accumulated+=fsr1_tap(vec2(0.,0.)-pp,dir,len2,lob,clp,f);
 accumulated+=fsr1_tap(vec2(-1.,0.)-pp,dir,len2,lob,clp,e);
 accumulated+=fsr1_tap(vec2(1.,1.)-pp,dir,len2,lob,clp,k);
 accumulated+=fsr1_tap(vec2(2.,1.)-pp,dir,len2,lob,clp,l);
 accumulated+=fsr1_tap(vec2(2.,0.)-pp,dir,len2,lob,clp,h);
 accumulated+=fsr1_tap(vec2(1.,0.)-pp,dir,len2,lob,clp,g);
 accumulated+=fsr1_tap(vec2(1.,2.)-pp,dir,len2,lob,clp,o);
 accumulated+=fsr1_tap(vec2(0.,2.)-pp,dir,len2,lob,clp,n);
 return clamp(accumulated.rgb/accumulated.a,min4,max4);
}
// EASU into the gamma-2 target RCAS then sharpens.
@fragment fn fsr1_easu(vertex:Output)->@location(0) vec4<f32> {
 return vec4(fsr1_easu_at(vertex.uv),1.);
}
// FsrRcasF with FSR_RCAS_DENOISE, as AMD's FSR2 and FSR3 define it for the
// RCAS that post's replaces (D-61, D-127): the five taps b (above), d
// (left), e (centre), f (right) and h (below), in gamma 2 (perceptual 0..1,
// as FSR1 requires of its input), sharpened at `strength`, FsrRcasCon's
// exp2(-stops). The lobe is halved where the centre stands alone against its
// ring, a 1-pixel spike, and kept whole on an edge or a gradient. A ring
// and centre of one luma give 0 times AMD's medium reciprocal of 0, which
// is finite (about 3.2e38), so the lobe stays whole. The result is gamma 2.
fn fsr1_rcas(b:vec3<f32>,d:vec3<f32>,e:vec3<f32>,f:vec3<f32>,h:vec3<f32>,strength:f32)->vec3<f32> {
 // Luma times 2.
 let bL=fsr1_luma(b);
 let dL=fsr1_luma(d);
 let eL=fsr1_luma(e);
 let fL=fsr1_luma(f);
 let hL=fsr1_luma(h);
 // Noise detection.
 let range=max(max(max(bL,dL),max(eL,fL)),hL)-min(min(min(bL,dL),min(eL,fL)),hL);
 let nz=clamp(abs(.25*bL+.25*dL+.25*fL+.25*hL-eL)*fsr1_rcp_medium(range),0.,1.);
 let mn4=min(min(b,d),min(f,h));
 let mx4=max(max(b,d),max(f,h));
 // At a flat black/white channel the unconstrained limiter is zero.
 let hit_min=mn4/select(vec3(1.),4.*mx4,mx4>vec3(0.));
 let hit_max=(vec3(1.)-mx4)/select(vec3(-1.),4.*mn4-4.,mn4<vec3(1.));
 let lobes=max(-hit_min,hit_max);
 let lobe=max(-(.25-1./16.),min(max(max(lobes.r,lobes.g),lobes.b),0.))*strength*(-.5*nz+1.);
 return clamp((lobe*b+lobe*d+lobe*h+lobe*f+e)*fsr1_rcp_medium(4.*lobe+1.),vec3(0.),vec3(1.));
}
